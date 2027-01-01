//! Charon ULLBC schema (basic-block CFG form).
//!
//! Mirrors the subset of Charon 0.1.196's ULLBC the lowering driver
//! consumes. The layout is reverse-engineered from
//! `majit/charon-corpus/corpus.ullbc`; see
//! `majit/charon-corpus/README.md` for the schema findings.
//!
//! ## Schema-drift policy
//!
//! - Fields we **read** are typed (`Ty`, `StmtKind`, `TermKind`, …).
//! - Fields we do not yet read stay as [`serde_json::Value`]. This is
//!   forward-compatible: a new Charon release that adds fields here
//!   loads without code changes.
//! - Enum variants we know about are listed by name. Unknown variants
//!   are surfaced via `#[serde(other)]` arms named `Unknown` so the
//!   reader fails-loud at the lowering site instead of silently
//!   discarding work.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use serde_json::value::RawValue;
use std::sync::{Arc, OnceLock};

/// Shared JSON subtree. `TermKind` / `StmtKind` / `TyRef` clone this
/// without copying the `serde_json::Map` (`BTreeMap<String, Value>`).
#[derive(Debug, Clone)]
pub struct JsonVal(pub Arc<Value>);

impl<'de> Deserialize<'de> for JsonVal {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Ok(JsonVal(Arc::new(Value::deserialize(deserializer)?)))
    }
}

impl Serialize for JsonVal {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(serializer)
    }
}

impl std::ops::Deref for JsonVal {
    type Target = Value;
    fn deref(&self) -> &Value {
        &self.0
    }
}

impl std::ops::DerefMut for JsonVal {
    fn deref_mut(&mut self) -> &mut Value {
        Arc::make_mut(&mut self.0)
    }
}

impl From<Value> for JsonVal {
    fn from(value: Value) -> Self {
        JsonVal(Arc::new(value))
    }
}

impl std::fmt::Display for JsonVal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

impl PartialEq for JsonVal {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl Eq for JsonVal {}

impl PartialEq<Value> for JsonVal {
    fn eq(&self, other: &Value) -> bool {
        &*self.0 == other
    }
}

impl AsRef<Value> for JsonVal {
    fn as_ref(&self) -> &Value {
        &self.0
    }
}

// FunDecl + meta

#[derive(Debug, Deserialize)]
pub struct FunDecl {
    pub def_id: u64,
    pub item_meta: ItemMeta,
    pub signature: Signature,
    /// Generic-parameter context of the declaration. Keeps only the
    /// paths the translator reads: nonempty `types` / `const_generics`;
    /// `types` length (`types_len`);
    /// `trait_clauses[].trait_.skip_binder.id`,
    /// `trait_clauses[].trait_.skip_binder.generics.types`.
    /// `decl_is_generic` tests those nonempty flags;
    /// `generic_args_from_arg_ty` tests `types_len == 1`;
    /// `tyref_generic_trait_bound_root` projects the bound. A new reader
    /// of another path must add it to `FunGenericsRow`.
    #[serde(default, deserialize_with = "fun_generics")]
    pub generics: Option<FunGenerics>,
    /// Where the function comes from (`ItemSource`): string labels
    /// (`Normal`, `AdtConstructor`, `VTableShim`); `GlobalInitializer.id`;
    /// `TraitDefault` presence. [`FunDecl::is_global_initializer`],
    /// [`FunDecl::is_adt_constructor`], [`FunDecl::is_trait_default`],
    /// and `trait_default_call_segments` project these. A new reader of
    /// another path must add it to `FunSrcRow`.
    #[serde(default, deserialize_with = "fun_src")]
    pub src: Option<FunSrc>,
    /// `body` is `null` for opaque references and one of
    /// `{"Unstructured": {...}}`, `{"Structured": {...}}`, or
    /// `{"Error": {...}}` otherwise. Kept as the raw JSON text (not an
    /// exploded `Value` tree) so the whole-corpus retained footprint
    /// stays near the on-disk size; project to `Unstructured` on demand
    /// via [`FunDecl::unstructured`]. A schema change in the unused
    /// variants still does not break load. When loaded through
    /// [`crate::Llbc::load`] the text is a range into the artefact's
    /// file mapping.
    pub body: Option<crate::RawBody>,
    /// [`FunDecl::has_unstructured_body`], decided on first query.
    #[serde(skip)]
    has_unstructured_body: OnceLock<bool>,
    /// [`FunDecl::first_arg_local_name`], decided on first query.
    #[serde(skip)]
    first_arg_local_name: OnceLock<Option<String>>,
    /// Inlinable promoted-constant initializers for this artefact, indexed
    /// by global decl id. Charon 0.1.298 emits each promoted constant as
    /// its own item; [`FunDecl::unstructured`] splices the initializer at
    /// every read, the shape 0.1.273 emitted inline. `None` when this
    /// declaration was not loaded through [`crate::Llbc::from_slice`].
    #[serde(skip)]
    promoted_inits: Option<Arc<PromotedInitTable>>,
    /// Fun-decl ids of `core::intrinsics::{add,sub,mul}_with_overflow`, mapped
    /// to the MIR `*Checked` op name. [`FunDecl::unstructured`] rewrites those
    /// calls back to `BinaryOp`. `None` when this declaration was not loaded
    /// through [`crate::Llbc::from_slice`].
    #[serde(skip)]
    checked_binop_calls: Option<Arc<[(u64, &'static str)]>>,
    /// Whether [`FunDecl::unstructured`] splices promoted-constant reads: the artefact
    /// table has an inlinable initializer and the body names a `Global`. Decided on first
    /// query.
    #[serde(skip)]
    splices_promoted: OnceLock<bool>,
    /// [`FunDecl::unstructured_shared`], parsed on first query and dropped by
    /// [`FunDecl::release_unstructured_shared`]. `None`: not parsed (or released).
    #[serde(skip)]
    unstructured_cache: std::sync::Mutex<Option<Option<Arc<Unstructured>>>>,
    /// Set on a body-less foreign declaration whose signature, span, and
    /// impl owner match one constructor a defining crate analysed as
    /// returning an owned root-bracket guard. Read only when
    /// [`FunDecl::unstructured`] is `None`.
    #[serde(skip)]
    pub returns_owned_scope: std::sync::atomic::AtomicBool,
    /// Set on a body-less foreign declaration whose defining crate lowers
    /// it to a graph that returns the value its GC-root handle holds, so
    /// the call result is that value and no handle crosses the call. Read
    /// only when [`FunDecl::unstructured`] is `None`.
    #[serde(skip)]
    pub returns_rooted_value: std::sync::atomic::AtomicBool,
    /// Set on a declaration [`crate::Llbc::append_foreign_decls`] added: the
    /// body is in the artefact that owns the impl.
    #[serde(skip)]
    pub published_impl_method: bool,
    /// Shared `Instantiated` skip_binder, built once from [`ItemMeta::instantiation`].
    #[serde(skip)]
    instantiation: OnceLock<Option<Arc<Value>>>,
}

fn fun_generics<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<FunGenerics>, D::Error> {
    Ok(Option::<FunGenericsRow>::deserialize(d)?.map(FunGenericsRow::into_fun_generics))
}

fn fun_src<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<FunSrc>, D::Error> {
    Ok(Option::<FunSrcRow>::deserialize(d)?.and_then(FunSrcRow::into_src))
}

/// Generic-parameter context of a [`FunDecl`]: nonempty type / const
/// parameters, the `types` array length, and each trait-clause bound
/// the translator projects.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FunGenerics {
    pub has_types: bool,
    /// Length of Charon's `generics.types` array (`0` when absent).
    pub types_len: usize,
    pub has_const_generics: bool,
    pub trait_clauses: Vec<TraitClauseBound>,
}

/// One `trait_clauses[]` bound: the trait id and its type arguments.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TraitClauseBound {
    pub trait_id: Option<u64>,
    pub types: Vec<Value>,
}

/// Origin of a [`FunDecl`]: string labels, a global initializer's id, or
/// a provided trait-method body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FunSrc {
    Normal,
    AdtConstructor,
    VTableShim,
    GlobalInitializer { id: Option<u64> },
    TraitDefault,
    Other(String),
}

/// A `FunDecl.generics` object reduced to the paths the translator reads.
#[derive(Deserialize)]
struct FunGenericsRow {
    #[serde(default, deserialize_with = "json_array_len")]
    types: usize,
    #[serde(default, deserialize_with = "nonempty_json_array")]
    const_generics: bool,
    #[serde(default, deserialize_with = "crate::schema::present_nullable")]
    trait_clauses: Option<crate::schema::Nullable<Vec<Option<TraitClause>>>>,
}

impl FunGenericsRow {
    fn into_fun_generics(self) -> FunGenerics {
        let trait_clauses = match self.trait_clauses {
            Some(crate::schema::Nullable::Some(clauses)) => clauses
                .into_iter()
                .filter_map(|clause| clause.map(TraitClause::into_bound))
                .collect(),
            _ => Vec::new(),
        };
        FunGenerics {
            has_types: self.types > 0,
            types_len: self.types,
            has_const_generics: self.const_generics,
            trait_clauses,
        }
    }
}

fn json_array_len<'de, D: serde::Deserializer<'de>>(d: D) -> Result<usize, D::Error> {
    struct ArrayLen;
    impl<'de> serde::de::Visitor<'de> for ArrayLen {
        type Value = usize;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("an array")
        }

        fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<usize, A::Error> {
            let mut len = 0;
            while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {
                len += 1;
            }
            Ok(len)
        }

        fn visit_unit<E: serde::de::Error>(self) -> Result<usize, E> {
            Ok(0)
        }

        fn visit_none<E: serde::de::Error>(self) -> Result<usize, E> {
            Ok(0)
        }

        fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<usize, A::Error> {
            while map
                .next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?
                .is_some()
            {}
            Ok(0)
        }

        fn visit_str<E: serde::de::Error>(self, _: &str) -> Result<usize, E> {
            Ok(0)
        }

        fn visit_bool<E: serde::de::Error>(self, _: bool) -> Result<usize, E> {
            Ok(0)
        }

        fn visit_i64<E: serde::de::Error>(self, _: i64) -> Result<usize, E> {
            Ok(0)
        }

        fn visit_u64<E: serde::de::Error>(self, _: u64) -> Result<usize, E> {
            Ok(0)
        }

        fn visit_f64<E: serde::de::Error>(self, _: f64) -> Result<usize, E> {
            Ok(0)
        }
    }
    d.deserialize_any(ArrayLen)
}

fn nonempty_json_array<'de, D: serde::Deserializer<'de>>(d: D) -> Result<bool, D::Error> {
    struct NonemptyArray;
    impl<'de> serde::de::Visitor<'de> for NonemptyArray {
        type Value = bool;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("an array")
        }

        fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<bool, A::Error> {
            let mut nonempty = false;
            while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {
                nonempty = true;
            }
            Ok(nonempty)
        }

        fn visit_unit<E: serde::de::Error>(self) -> Result<bool, E> {
            Ok(false)
        }

        fn visit_none<E: serde::de::Error>(self) -> Result<bool, E> {
            Ok(false)
        }

        fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<bool, A::Error> {
            while map
                .next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?
                .is_some()
            {}
            Ok(false)
        }

        fn visit_str<E: serde::de::Error>(self, _: &str) -> Result<bool, E> {
            Ok(false)
        }

        fn visit_bool<E: serde::de::Error>(self, _: bool) -> Result<bool, E> {
            Ok(false)
        }

        fn visit_i64<E: serde::de::Error>(self, _: i64) -> Result<bool, E> {
            Ok(false)
        }

        fn visit_u64<E: serde::de::Error>(self, _: u64) -> Result<bool, E> {
            Ok(false)
        }

        fn visit_f64<E: serde::de::Error>(self, _: f64) -> Result<bool, E> {
            Ok(false)
        }
    }
    d.deserialize_any(NonemptyArray)
}

/// Type-parameter and const-parameter counts of a [`TypeDecl`], and the
/// positions of the two parameters `std` gives a default. Regions and trait
/// clauses are not stored.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TypeParamCounts {
    pub n_types: usize,
    pub n_const_generics: usize,
    /// Position of the parameter named `A`, the allocator of a `std`
    /// container (`Vec<T, A>`).
    pub allocator: Option<usize>,
    /// Position of the parameter named `S`, the hasher of a `std` map or set
    /// (`HashMap<K, V, S>`).
    pub hasher: Option<usize>,
}

fn type_param_counts<'de, D: serde::Deserializer<'de>>(d: D) -> Result<TypeParamCounts, D::Error> {
    Ok(Option::<TypeParamCountsRow>::deserialize(d)?
        .map(|row| {
            let named = |name| row.types.iter().position(|param| param.name == name);
            TypeParamCounts {
                n_types: row.types.len(),
                n_const_generics: row.const_generics.len(),
                allocator: named("A"),
                hasher: named("S"),
            }
        })
        .unwrap_or_default())
}

/// `TypeDecl.generics` reduced to the two array lengths the alias peel
/// compares with a use site, and the names of the type parameters. Trait
/// clauses stay unread. A missing array is empty.
#[derive(Deserialize)]
struct TypeParamCountsRow {
    #[serde(default)]
    types: Vec<TypeParamRow>,
    #[serde(default)]
    const_generics: Vec<serde::de::IgnoredAny>,
}

#[derive(Deserialize)]
struct TypeParamRow {
    #[serde(default)]
    name: String,
}

#[derive(Deserialize)]
struct TraitClause {
    #[serde(default, deserialize_with = "crate::schema::present_nullable")]
    trait_: Option<crate::schema::Nullable<TraitPred>>,
}

impl TraitClause {
    fn into_bound(self) -> TraitClauseBound {
        let Some(crate::schema::Nullable::Some(pred)) = self.trait_ else {
            return TraitClauseBound::default();
        };
        let Some(crate::schema::Nullable::Some(binder)) = pred.skip_binder else {
            return TraitClauseBound::default();
        };
        let trait_id = binder.id.and_then(|id| id.as_u64());
        let types = match binder.generics {
            Some(crate::schema::Nullable::Some(generics)) => match generics.types {
                Some(Value::Array(items)) => items,
                _ => Vec::new(),
            },
            _ => Vec::new(),
        };
        TraitClauseBound { trait_id, types }
    }
}

#[derive(Deserialize)]
struct TraitPred {
    #[serde(default, deserialize_with = "crate::schema::present_nullable")]
    skip_binder: Option<crate::schema::Nullable<TraitPredBinder>>,
}

#[derive(Deserialize)]
struct TraitPredBinder {
    #[serde(default, deserialize_with = "crate::schema::present")]
    id: Option<Value>,
    #[serde(default, deserialize_with = "crate::schema::present_nullable")]
    generics: Option<crate::schema::Nullable<TraitPredGenerics>>,
}

#[derive(Deserialize)]
struct TraitPredGenerics {
    #[serde(default, deserialize_with = "crate::schema::present")]
    types: Option<Value>,
}

/// A `FunDecl.src` value reduced to the paths the translator reads.
#[derive(Deserialize)]
#[serde(untagged)]
enum FunSrcRow {
    Str(String),
    Obj(FunSrcObj),
}

#[derive(Deserialize)]
struct FunSrcObj {
    #[serde(default, rename = "GlobalInitializer")]
    global_initializer: Option<GlobalInitSrc>,
    #[serde(default, rename = "TraitDefault")]
    trait_default: Option<serde::de::IgnoredAny>,
}

#[derive(Deserialize)]
struct GlobalInitSrc {
    #[serde(default)]
    id: Option<u64>,
}

impl FunSrcRow {
    fn into_src(self) -> Option<FunSrc> {
        match self {
            FunSrcRow::Str(s) => Some(match s.as_str() {
                "Normal" => FunSrc::Normal,
                "AdtConstructor" => FunSrc::AdtConstructor,
                "VTableShim" => FunSrc::VTableShim,
                _ => FunSrc::Other(s),
            }),
            FunSrcRow::Obj(obj) => {
                if let Some(gi) = obj.global_initializer {
                    Some(FunSrc::GlobalInitializer { id: gi.id })
                } else if obj.trait_default.is_some() {
                    Some(FunSrc::TraitDefault)
                } else {
                    None
                }
            }
        }
    }
}

impl FunDecl {
    /// A foreign ABI declaration, rather than an opaque Rust body.
    pub fn is_extern(&self) -> bool {
        self.body
            .as_ref()
            .is_some_and(|body| body.with_prefix(96, |s| raw_object_first_key_is(s, "Extern")))
    }

    /// The `GlobalDecl` id when the function is a compiler-synthesised
    /// static / const initialiser body (e.g. the body that constructs
    /// `static NONE_SINGLETON`'s value), read from
    /// `src: {"GlobalInitializer": {"id": ..}}`.  Production lowering
    /// treats these as values rather than call targets — they have no
    /// call sites in user code, and their unwind paths use orphan
    /// exception slots that the flowspace adapter cannot lift.  `None`
    /// for ordinary function bodies.
    pub fn is_global_initializer(&self) -> Option<u64> {
        match self.src {
            Some(FunSrc::GlobalInitializer { id }) => id,
            _ => None,
        }
    }

    /// `true` for the function Charon synthesises for a tuple-struct or
    /// tuple-variant constructor used as a value (`src: "AdtConstructor"`).
    /// Its output type is the ADT and its name ends in the variant (or
    /// struct) name.
    pub fn is_adt_constructor(&self) -> bool {
        matches!(self.src, Some(FunSrc::AdtConstructor))
    }

    /// `true` for a provided trait-method body (`src: {"TraitDefault": …}`).
    pub fn is_trait_default(&self) -> bool {
        matches!(self.src, Some(FunSrc::TraitDefault))
    }

    /// The callee's `Instantiated` skip_binder, shared across every call
    /// that copies those arguments into `RegularCall.generics`.
    pub fn instantiation_arc(&self) -> Option<Arc<Value>> {
        self.instantiation
            .get_or_init(|| self.item_meta.instantiation().map(|v| Arc::new(v.clone())))
            .clone()
    }

    /// Return the `Unstructured` (basic-block CFG) body if present.
    ///
    /// Charon 0.1.298 emits promoted constants as their own global items.
    /// When this declaration was loaded with the artefact table, each read
    /// of an inlinable promoted constant is replaced by the initializer's
    /// statements, the shape 0.1.273 emitted at the use site. A `&str`
    /// literal global is rewritten as an inline `const` operand, the shape
    /// 0.1.298 emitted. Charon 0.1.315 emits checked arithmetic as a call
    /// to `core::intrinsics::*_with_overflow`; those calls are rewritten
    /// back to `BinaryOp(*Checked, a, b)` and a consumed overflow Assert
    /// block is dropped, the block list Charon 0.1.301 emitted. Shared
    /// `Return` blocks are duplicated onto each predecessor `Goto`, the
    /// shape Charon's dropped `duplicate_return` pass produced.
    pub fn unstructured(&self) -> Option<Unstructured> {
        #[derive(Deserialize)]
        struct Proj {
            #[serde(rename = "Unstructured")]
            unstructured: Unstructured,
        }
        let body = self.body.as_ref()?;
        body.with_json(|raw| {
            let mut u = serde_json::from_str::<Proj>(raw)
                .ok()
                .map(|p| p.unstructured)?;
            let splices = *self.splices_promoted.get_or_init(|| {
                self.promoted_inits
                    .as_ref()
                    .is_some_and(|table| table.has_any)
                    && memchr::memmem::find(raw.as_bytes(), b"\"Global\"").is_some()
            });
            if splices && let Some(table) = &self.promoted_inits {
                splice_promoted_reads(&mut u, &table.entries, false);
            }
            self.rewrite_checked_binop_calls(&mut u);
            duplicate_return(&mut u);
            Some(u)
        })
    }

    /// Replace the body text, forgetting what was derived from the old one.
    pub(crate) fn replace_body(&mut self, body: crate::RawBody) {
        self.body = Some(body);
        self.has_unstructured_body.take();
        self.first_arg_local_name.take();
        self.splices_promoted.take();
        self.release_unstructured_shared();
    }

    /// [`FunDecl::unstructured`], parsed on first query and shared until
    /// [`FunDecl::release_unstructured_shared`]. For readers that do not modify the body.
    pub fn unstructured_shared(&self) -> Option<Arc<Unstructured>> {
        if let Some(cached) = self.unstructured_cache.lock().unwrap().as_ref() {
            return cached.clone();
        }
        let parsed = self.unstructured().map(Arc::new);
        self.unstructured_cache
            .lock()
            .unwrap()
            .get_or_insert(parsed)
            .clone()
    }

    /// The [`FunDecl::unstructured_shared`] body when that is already parsed, else a fresh
    /// parse that leaves the shared cache unset. For a reader that does not modify the body
    /// and does not query it again.
    pub fn unstructured_transient(&self) -> Option<Arc<Unstructured>> {
        let cached = self.unstructured_cache.lock().unwrap().clone();
        match cached {
            Some(shared) => shared,
            None => self.unstructured().map(Arc::new),
        }
    }

    /// An owned [`FunDecl::unstructured`] body for a caller that modifies it: a copy of the
    /// [`FunDecl::unstructured_shared`] body when that is already parsed, else a fresh parse
    /// that leaves the shared cache unset.
    pub fn unstructured_owned(&self) -> Option<Unstructured> {
        self.unstructured_transient().map(Arc::unwrap_or_clone)
    }

    /// Drop the body [`FunDecl::unstructured_shared`] parsed. A later query parses again.
    pub fn release_unstructured_shared(&self) {
        self.unstructured_cache.lock().unwrap().take();
    }

    /// Rewrite each shared borrow of a string-literal global in `body` to an inline `const`,
    /// as [`FunDecl::unstructured`] does. For a body parsed from [`FunDecl::body`] by another
    /// path; promoted-constant initializers are not spliced.
    pub fn rewrite_str_literal_reads(&self, body: &mut Unstructured) {
        let Some(table) = &self.promoted_inits else {
            return;
        };
        if !table.has_str_literal {
            return;
        }
        if !body.body().iter().any(block_raw_has_global) {
            return;
        }
        splice_promoted_reads(body, &table.entries, true);
    }

    /// Restore the MIR `BinaryOp(AddWithOverflow|SubWithOverflow|MulWithOverflow)`
    /// shape that Charon 0.1.315 emits as a call to the
    /// `core::intrinsics::*_with_overflow` intrinsic, so the front end keeps one
    /// shape for a checked operation. The target's terminator is copied only
    /// when that block has no statements and ends in the overflow `Assert`;
    /// otherwise the block jumps to it. The consumed Assert block, once
    /// nothing targets it, is removed and the blocks renumbered, so the body
    /// keeps the block list Charon 0.1.301 emitted; a target Assert block
    /// with another predecessor stays and still receives its edges.
    pub fn rewrite_checked_binop_calls(&self, body: &mut Unstructured) {
        let Some(table) = &self.checked_binop_calls else {
            return;
        };
        if table.is_empty() {
            return;
        }
        let mut consumed: Vec<usize> = Vec::new();
        let body_span = body.span.clone();
        {
            let blocks = body.body_mut();
            for i in 0..blocks.len() {
                let raw = blocks[i].terminator.kind.get();
                if raw_variant_name(raw) != Some("Call") {
                    continue;
                }
                if !raw_fun_ids(raw.as_bytes())
                    .any(|fun_id| table.iter().any(|&(id, _)| id == fun_id))
                {
                    continue;
                }
                let kind = blocks[i].terminator.kind_value().clone();
                let Some(call_term) = kind.get("Call") else {
                    continue;
                };
                let Some(inner) = call_term.get("call") else {
                    continue;
                };
                let Some(fun_id) = inner
                    .get("func")
                    .and_then(|f| f.get("Regular"))
                    .and_then(|r| r.get("kind"))
                    .and_then(|k| k.get("Fun"))
                    .and_then(Value::as_u64)
                else {
                    continue;
                };
                let Some((_, op)) = table.iter().copied().find(|(id, _)| *id == fun_id) else {
                    continue;
                };
                let Some(args) = inner.get("args").and_then(Value::as_array) else {
                    continue;
                };
                if args.len() != 2 {
                    continue;
                }
                let Some(dest) = call_term.get("dest") else {
                    continue;
                };
                let Some(target) = call_term.get("target").and_then(Value::as_u64) else {
                    continue;
                };
                let dest = dest.clone();
                let arg0 = args[0].clone();
                let arg1 = args[1].clone();
                let span = blocks[i]
                    .terminator
                    .span
                    .clone()
                    .unwrap_or_else(|| body_span.clone());
                let assign = serde_json::json!({
                    "Assign": [dest, {"BinaryOp": [op, arg0, arg1]}]
                });
                blocks[i]
                    .statements
                    .push(Statement::from_kind(assign, span));
                let target_idx = target as usize;
                let new_term = if target_idx < blocks.len()
                    && blocks[target_idx].statements.is_empty()
                    && raw_variant_name(blocks[target_idx].terminator.kind.get()) == Some("Assert")
                {
                    consumed.push(target_idx);
                    blocks[target_idx].terminator.kind_value().clone()
                } else {
                    serde_json::json!({"Goto": {"target": target}})
                };
                blocks[i].set_terminator_kind(new_term);
            }
        }
        if consumed.is_empty() {
            return;
        }
        let len = body.body().len();
        let mut preds = vec![0u32; len];
        for bb in body.body() {
            let raw = bb.terminator.kind.get();
            if raw_term_kind_is_targetless(raw) {
                continue;
            }
            if !visit_raw_term_kind_block_indices(raw, |idx| {
                let idx = idx as usize;
                if idx < len {
                    preds[idx] += 1;
                }
            }) {
                let mut kind: Value =
                    serde_json::from_str(raw).expect("raw kind is a parsed JSON value");
                for_each_term_kind_block_index(&mut kind, &mut |slot| {
                    if let Some(idx) = slot.as_u64() {
                        let idx = idx as usize;
                        if idx < len {
                            preds[idx] += 1;
                        }
                    }
                });
            }
        }
        let removed: Vec<bool> = (0..len)
            .map(|i| consumed.contains(&i) && preds[i] == 0)
            .collect();
        if !removed.iter().any(|&r| r) {
            return;
        }
        let mut old_to_new = vec![None; len];
        let mut kept = Vec::with_capacity(len);
        for (i, bb) in std::mem::take(body.body_mut()).into_iter().enumerate() {
            if removed[i] {
                continue;
            }
            old_to_new[i] = Some(kept.len() as u64);
            kept.push(bb);
        }
        for bb in &mut kept {
            let raw = bb.terminator.kind.get();
            if raw_term_kind_is_targetless(raw) {
                continue;
            }
            let mut needs_remap = false;
            let scanned = visit_raw_term_kind_block_indices(raw, |idx| {
                if remap_block_index(idx, &old_to_new, u64::MAX) != idx {
                    needs_remap = true;
                }
            });
            if scanned && !needs_remap {
                continue;
            }
            // No remaining edge targets a removed block (its in-degree is 0), so u64::MAX is never written.
            if scanned
                && let Some((rewritten, changed)) =
                    remap_raw_term_kind_block_indices(raw, &old_to_new, u64::MAX)
            {
                if changed {
                    bb.terminator.kind =
                        RawValue::from_string(rewritten).expect("remapped JSON is valid");
                    bb.terminator.value_cache = OnceLock::new();
                    bb.term_cache = OnceLock::new();
                }
                continue;
            }
            let mut kind: Value =
                serde_json::from_str(raw).expect("raw kind is a parsed JSON value");
            let mut changed = false;
            for_each_term_kind_block_index(&mut kind, &mut |slot| {
                let before = slot.as_u64();
                remap_u64_slot(slot, &old_to_new, u64::MAX);
                if slot.as_u64() != before {
                    changed = true;
                }
            });
            if changed {
                bb.set_terminator_kind_raw(&kind);
            }
        }
        *body.body_mut() = kept;
    }
}

/// Charon's dropped `charon_lib::transform::control_flow::duplicate_return`
/// pass. Every `Goto { target }` whose target is a `Return` block receives
/// that block's statements and its `Return`, the shape Charon's dropped
/// `duplicate_return` pass emitted. Block indices stay unchanged; the
/// original return block stays and may become unreachable.
pub fn duplicate_return(body: &mut Unstructured) {
    let return_stmts: Vec<Option<Vec<Statement>>> = body
        .body()
        .iter()
        .map(|bb| {
            if raw_variant_name(bb.terminator.kind.get()) == Some("Return") {
                Some(bb.statements.clone())
            } else {
                None
            }
        })
        .collect();
    if return_stmts.iter().all(Option::is_none) {
        return;
    }
    let blocks = body.body_mut();
    for i in 0..blocks.len() {
        let target = {
            let raw = blocks[i].terminator.kind.get();
            if raw_variant_name(raw) != Some("Goto") {
                continue;
            }
            let Ok(TermKind::Goto { target }) = serde_json::from_str::<TermKind>(raw) else {
                continue;
            };
            target
        };
        if target == i as u64 {
            continue;
        }
        let Some(stmts) = return_stmts.get(target as usize).and_then(|s| s.as_ref()) else {
            continue;
        };
        blocks[i].statements.extend_from_slice(stmts);
        blocks[i].set_terminator_kind(serde_json::Value::String("Return".into()));
    }
}

/// The variant name of a raw enum value: `"Return"` -> `Return`,
/// `{ "Call": ... }` -> `Call`. Whitespace between tokens is allowed.
pub fn raw_variant_name(raw: &str) -> Option<&str> {
    let raw = raw.trim_start();
    if let Some(rest) = raw.strip_prefix('"') {
        let end = rest.find('"')?;
        Some(&rest[..end])
    } else if let Some(rest) = raw.strip_prefix('{') {
        let rest = rest.trim_start().strip_prefix('"')?;
        let end = rest.find('"')?;
        Some(&rest[..end])
    } else {
        None
    }
}

/// Every integer that follows a `"Fun"` key in raw JSON, whitespace allowed around `:`.
fn raw_fun_ids(raw: &[u8]) -> impl Iterator<Item = u64> + '_ {
    memchr::memmem::find_iter(raw, b"\"Fun\"").filter_map(|pos| {
        let mut i = pos + b"\"Fun\"".len();
        while i < raw.len() && raw[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= raw.len() || raw[i] != b':' {
            return None;
        }
        i += 1;
        while i < raw.len() && raw[i].is_ascii_whitespace() {
            i += 1;
        }
        let start = i;
        while i < raw.len() && raw[i].is_ascii_digit() {
            i += 1;
        }
        if i == start {
            return None;
        }
        std::str::from_utf8(&raw[start..i])
            .ok()
            .and_then(|s| s.parse().ok())
    })
}

impl FunDecl {
    /// The `locals` table of the `Unstructured` body, without building its
    /// basic blocks: the parameters are what a declaration exposes before
    /// its body is lowered.
    pub fn unstructured_locals(&self) -> Option<Locals> {
        #[derive(Deserialize)]
        struct Body {
            locals: Locals,
        }
        #[derive(Deserialize)]
        struct Proj {
            #[serde(rename = "Unstructured")]
            unstructured: Body,
        }
        let body = self.body.as_ref()?;
        body.with_json(|raw| {
            serde_json::from_str::<Proj>(raw)
                .ok()
                .map(|p| p.unstructured.locals)
        })
    }

    /// The `locals` table and terminator-only basic blocks of the
    /// `Unstructured` body, skipping all `statements` deserialization. When
    /// the raw JSON contains no `"Call"` token, skips deserializing `body`
    /// completely and returns an empty block list.
    pub fn unstructured_locals_and_terms(&self) -> Option<UnstructuredLocalsAndTerms> {
        #[derive(Deserialize)]
        struct LocalsOnly {
            locals: Locals,
        }
        #[derive(Deserialize)]
        struct ProjLocalsOnly {
            #[serde(rename = "Unstructured")]
            unstructured: LocalsOnly,
        }
        #[derive(Deserialize)]
        struct Proj {
            #[serde(rename = "Unstructured")]
            unstructured: UnstructuredLocalsAndTerms,
        }
        let body = self.body.as_ref()?;
        body.with_json(|raw| {
            if memchr::memmem::find(raw.as_bytes(), b"\"Call\"").is_none() {
                return serde_json::from_str::<ProjLocalsOnly>(raw).ok().map(|p| {
                    UnstructuredLocalsAndTerms {
                        locals: p.unstructured.locals,
                        body: Vec::new(),
                    }
                });
            }
            serde_json::from_str::<Proj>(raw)
                .ok()
                .map(|p| p.unstructured)
        })
    }

    /// Whether the body is the `Unstructured` variant, the one
    /// [`Self::unstructured`] projects.
    ///
    /// Call lowering asks this of a callee at every call site; the answer is
    /// a property of the declaration, so it is decided once, from the
    /// first JSON key of the body (the externally tagged variant) alone:
    /// the payload is not scanned.
    pub fn has_unstructured_body(&self) -> bool {
        *self.has_unstructured_body.get_or_init(|| {
            self.body.as_ref().is_some_and(|body| {
                body.with_prefix(96, |s| raw_object_first_key_is(s, "Unstructured"))
            })
        })
    }

    /// Append one line per part of this body that does not decode.
    pub(crate) fn undecodable(&self, llbc: &crate::Llbc, errors: &mut Vec<String>) {
        let name = self.item_meta.name_path_str();
        for ty in self.signature.inputs.iter().chain([&self.signature.output]) {
            if let Some(error) = ty.shape_error() {
                errors.push(format!("fn {name}: signature: {error}"));
            }
        }
        let Some(raw) = self.body.as_ref() else {
            return;
        };
        if !self.has_unstructured_body() {
            // A block list without its `Unstructured` tag reads as opaque.
            if ["locals", "body", "span"]
                .iter()
                .any(|key| raw.with_prefix(96, |s| raw_object_first_key_is(s, key)))
            {
                errors.push(format!("fn {name}: body has no `Unstructured` tag"));
            }
            return;
        }
        #[derive(Deserialize)]
        struct Proj {
            #[serde(rename = "Unstructured")]
            unstructured: Unstructured,
        }
        let body = match raw.with_json(|s| serde_json::from_str::<Proj>(s)) {
            Ok(proj) => proj.unstructured,
            Err(err) => {
                errors.push(format!("fn {name}: body: {err}"));
                return;
            }
        };
        for local in &body.locals.locals {
            if let Some(error) = local.ty.shape_error() {
                errors.push(format!("fn {name}: local {}: {error}", local.index));
            }
        }
        for (block_index, block) in body.body().iter().enumerate() {
            for (index, stmt) in block.statements.iter().enumerate() {
                let error = match stmt.stmt_kind_ref() {
                    Ok(kind) => match kind.shape_error() {
                        Some(error) => error,
                        None => continue,
                    },
                    Err(err) => err.to_string(),
                };
                errors.push(format!("fn {name}: bb{block_index}[{index}]: {error}"));
            }
            let error = match block.term_ref(llbc) {
                Ok(kind) => match kind.shape_error() {
                    Some(error) => error,
                    None => continue,
                },
                Err(err) => err.to_string(),
            };
            errors.push(format!("fn {name}: bb{block_index} terminator: {error}"));
        }
    }

    /// Source name of the first argument local (local index 1; index 0 is the
    /// return slot).  `None` when the body is absent, the function has no
    /// arguments, or Charon dropped the name.
    ///
    /// Projects only the `locals` table — the basic-block CFG is skipped — so a
    /// caller can distinguish a `self` receiver from an associated
    /// constructor's `Self`-typed parameter without paying for a full body
    /// parse.  Rust forbids naming a parameter `self`, so a genuine receiver's
    /// local is the `self` keyword (named `"self"`, or unnamed for a
    /// monomorphised trait method), whereas `W_Range::allocate(payload: Self)`
    /// keeps its source name (`"payload"`).
    pub fn first_arg_local_name(&self) -> Option<String> {
        self.first_arg_local_name
            .get_or_init(|| self.project_first_arg_local_name())
            .clone()
    }

    /// Source names of the argument locals (local indices `1..=arg_count`;
    /// index 0 is the return slot). `None` when the body is absent, Charon
    /// dropped a name, or the locals table is shorter than `arg_count`.
    ///
    /// `support.py parse_oopspec` reads `ll_func.__code__.co_varnames[:nb_args]`
    /// to resolve identifier slots in `@oopspec("...(d, key, hash, 0)")`.
    pub fn arg_local_names(&self) -> Option<Vec<String>> {
        self.project_arg_local_names()
    }

    fn project_first_arg_local_name(&self) -> Option<String> {
        const EARLY_EXIT: &str = "\0first_arg_done";

        struct FirstLocalSeed<'a>(&'a mut Option<Option<String>>);

        impl<'de> serde::de::DeserializeSeed<'de> for FirstLocalSeed<'_> {
            type Value = ();

            fn deserialize<D>(self, deserializer: D) -> Result<(), D::Error>
            where
                D: serde::Deserializer<'de>,
            {
                deserializer.deserialize_map(self)
            }
        }

        impl<'de> serde::de::Visitor<'de> for FirstLocalSeed<'_> {
            type Value = ();

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("Unstructured body")
            }

            fn visit_map<M>(self, mut map: M) -> Result<(), M::Error>
            where
                M: serde::de::MapAccess<'de>,
            {
                while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                    if key == "Unstructured" {
                        map.next_value_seed(UnstructuredLocalsSeed(self.0))?;
                        return Err(serde::de::Error::custom(EARLY_EXIT));
                    }
                    map.next_value::<serde::de::IgnoredAny>()?;
                }
                Ok(())
            }
        }

        struct UnstructuredLocalsSeed<'a>(&'a mut Option<Option<String>>);

        impl<'de> serde::de::DeserializeSeed<'de> for UnstructuredLocalsSeed<'_> {
            type Value = ();

            fn deserialize<D>(self, deserializer: D) -> Result<(), D::Error>
            where
                D: serde::Deserializer<'de>,
            {
                deserializer.deserialize_map(self)
            }
        }

        impl<'de> serde::de::Visitor<'de> for UnstructuredLocalsSeed<'_> {
            type Value = ();

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("Unstructured body object")
            }

            fn visit_map<M>(self, mut map: M) -> Result<(), M::Error>
            where
                M: serde::de::MapAccess<'de>,
            {
                while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                    if key == "locals" {
                        let locals = map.next_value::<LocalsProj>()?;
                        let name = if locals.arg_count < 1 {
                            None
                        } else {
                            locals.first_arg_name
                        };
                        *self.0 = Some(name);
                        return Err(serde::de::Error::custom(EARLY_EXIT));
                    }
                    map.next_value::<serde::de::IgnoredAny>()?;
                }
                Ok(())
            }
        }

        struct LocalsProj {
            arg_count: u64,
            first_arg_name: Option<String>,
        }

        impl<'de> Deserialize<'de> for LocalsProj {
            fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
            where
                D: serde::Deserializer<'de>,
            {
                struct LocalsVisitor;

                impl<'de> serde::de::Visitor<'de> for LocalsVisitor {
                    type Value = LocalsProj;

                    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                        f.write_str("locals object")
                    }

                    fn visit_map<M>(self, mut map: M) -> Result<Self::Value, M::Error>
                    where
                        M: serde::de::MapAccess<'de>,
                    {
                        let mut arg_count = None;
                        let mut first_arg_name = None;
                        while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                            match key.as_ref() {
                                "arg_count" => {
                                    arg_count = Some(map.next_value::<u64>()?);
                                }
                                "locals" => {
                                    first_arg_name = map.next_value::<SecondLocalName>()?.0;
                                }
                                _ => {
                                    map.next_value::<serde::de::IgnoredAny>()?;
                                }
                            }
                        }
                        Ok(LocalsProj {
                            arg_count: arg_count
                                .ok_or_else(|| serde::de::Error::missing_field("arg_count"))?,
                            first_arg_name,
                        })
                    }
                }

                deserializer.deserialize_map(LocalsVisitor)
            }
        }

        struct SecondLocalName(Option<String>);

        impl<'de> Deserialize<'de> for SecondLocalName {
            fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
            where
                D: serde::Deserializer<'de>,
            {
                struct SeqVisitor;

                impl<'de> serde::de::Visitor<'de> for SeqVisitor {
                    type Value = SecondLocalName;

                    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                        f.write_str("locals sequence")
                    }

                    fn visit_seq<S>(self, mut seq: S) -> Result<Self::Value, S::Error>
                    where
                        S: serde::de::SeqAccess<'de>,
                    {
                        let mut idx = 0usize;
                        let mut out = None;
                        while idx < 2 {
                            if idx == 0 {
                                if seq.next_element::<serde::de::IgnoredAny>()?.is_none() {
                                    return Ok(SecondLocalName(None));
                                }
                            } else if let Some(local) = seq.next_element::<LocalNameProj>()? {
                                out = local.name;
                            }
                            idx += 1;
                        }
                        while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
                        Ok(SecondLocalName(out))
                    }
                }

                deserializer.deserialize_seq(SeqVisitor)
            }
        }

        #[derive(Deserialize)]
        struct LocalNameProj {
            #[serde(default)]
            name: Option<String>,
        }

        let body = self.body.as_ref()?;
        body.with_json(|raw| {
            let mut result: Option<Option<String>> = None;
            let mut de = serde_json::Deserializer::from_str(raw);
            let _ = serde::de::DeserializeSeed::deserialize(FirstLocalSeed(&mut result), &mut de);
            result.flatten()
        })
    }

    fn project_arg_local_names(&self) -> Option<Vec<String>> {
        #[derive(Deserialize)]
        struct Proj {
            #[serde(rename = "Unstructured")]
            u: BodyProj,
        }
        #[derive(Deserialize)]
        struct BodyProj {
            locals: LocalsProj,
        }
        #[derive(Deserialize)]
        struct LocalsProj {
            arg_count: u64,
            locals: Vec<LocalNameProj>,
        }
        #[derive(Deserialize)]
        struct LocalNameProj {
            #[serde(default)]
            name: Option<String>,
        }
        let body = self.body.as_ref()?;
        let proj = serde_json::from_str::<Proj>(&body.get()).ok()?;
        let n = proj.u.locals.arg_count as usize;
        if n == 0 {
            return Some(Vec::new());
        }
        let mut names = Vec::with_capacity(n);
        for i in 1..=n {
            names.push(proj.u.locals.locals.get(i)?.name.clone()?);
        }
        Some(names)
    }

    /// Returns `Some(msg)` if Charon recorded a translation error
    /// (e.g. `"charon does not support thread local references"`).
    pub fn error_message(&self) -> Option<String> {
        #[derive(Deserialize)]
        struct Proj {
            #[serde(rename = "Error")]
            error: ErrBody,
        }
        #[derive(Deserialize)]
        struct ErrBody {
            msg: String,
        }
        let body = self.body.as_ref()?;
        body.with_json(|raw| serde_json::from_str::<Proj>(raw).ok().map(|p| p.error.msg))
    }
}

/// Whether `raw` (valid JSON text) is an object whose first key is `key`.
/// An externally tagged enum value carries its variant as that single key,
/// so this answers the variant without scanning the payload.
fn raw_object_first_key_is(raw: &str, key: &str) -> bool {
    let Some(rest) = raw.trim_start().strip_prefix('{') else {
        return false;
    };
    let Some(rest) = rest.trim_start().strip_prefix('"') else {
        return false;
    };
    let Some(rest) = rest.strip_prefix(key) else {
        return false;
    };
    let Some(rest) = rest.strip_prefix('"') else {
        return false;
    };
    rest.trim_start().starts_with(':')
}

/// Static or const item referenced via [`PlaceKind::Global`].
///
/// Keeps `global_kind`, the projected `ty` (integer width, dedup id, or
/// ADT def id), and `value` projected to an init-fun id or a const-expr
/// the literal readers accept. serde skips `generics`, `size`, `align`,
/// `ptr_metadata`, `src`.
#[derive(Debug, Deserialize)]
#[serde(from = "GlobalDeclFields")]
pub struct GlobalDecl {
    pub def_id: u64,
    pub item_meta: ItemMeta,
    pub global_kind: GlobalKind,
    pub ty: Option<GlobalTy>,
    /// Declared type as a [`TyRef`], for walks that need the whole type
    /// (ADT generics, interior mutability).
    pub tyref: Option<TyRef>,
    pub value: Option<GlobalValue>,
}

/// `global_kind` string labels the translator compares, plus `Static`
/// objects that never match [`GlobalDecl::global_kind_str`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GlobalKind {
    NamedConst,
    AnonConst,
    ThreadLocal,
    /// Charon `Static { is_mut, is_thread_local }`.
    Static {
        is_mut: bool,
        is_thread_local: bool,
    },
    #[default]
    Other,
}

/// Primitive integer width of a global's `ty`, a dedup id, or an ADT
/// def id. Dedup ids are resolved at the MIN/MAX associated-const site
/// and by [`crate::Llbc::global_ty_adt_def_id`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GlobalTy {
    Dedup(u64),
    Adt(u64),
    Signed(String),
    Unsigned(String),
}

/// Projected `value`: an initializer FunDecl id, or a const-expr
/// [`crate::Llbc::const_expr_literal`] accepts (`Value` / `Deduplicated`
/// wrappers around Integer / Bool / Char / Float / Str / ByteStr).
#[derive(Clone, Debug, PartialEq)]
pub enum GlobalValue {
    InitFun(u64),
    ConstExpr(Value),
}

/// The `GlobalDecl` fields the translator reads; serde skips the others
/// (`generics`, `size`, `align`, `ptr_metadata`, `src`).
#[derive(Deserialize)]
struct GlobalDeclFields {
    def_id: u64,
    item_meta: ItemMeta,
    #[serde(default)]
    global_kind: Option<Value>,
    #[serde(default)]
    ty: Option<Value>,
    #[serde(default)]
    value: Option<Value>,
}

impl From<GlobalDeclFields> for GlobalDecl {
    fn from(fields: GlobalDeclFields) -> Self {
        GlobalDecl {
            def_id: fields.def_id,
            item_meta: fields.item_meta,
            global_kind: fields
                .global_kind
                .map(project_global_kind)
                .unwrap_or(GlobalKind::Other),
            ty: fields.ty.as_ref().and_then(project_global_ty),
            tyref: fields
                .ty
                .as_ref()
                .and_then(|ty| serde_json::from_value::<TyRef>(ty.clone()).ok()),
            value: fields.value.and_then(project_global_value),
        }
    }
}

fn project_global_kind(kind: Value) -> GlobalKind {
    if let Some(label) = kind.as_str() {
        return match label {
            "NamedConst" => GlobalKind::NamedConst,
            "AnonConst" => GlobalKind::AnonConst,
            "ThreadLocal" => GlobalKind::ThreadLocal,
            _ => GlobalKind::Other,
        };
    }
    let Some(st) = kind.get("Static") else {
        return GlobalKind::Other;
    };
    GlobalKind::Static {
        is_mut: st.get("is_mut").and_then(Value::as_bool).unwrap_or(false),
        is_thread_local: st
            .get("is_thread_local")
            .and_then(Value::as_bool)
            .unwrap_or(false),
    }
}

fn project_global_ty(ty: &Value) -> Option<GlobalTy> {
    if let Some(id) = ty.get("Deduplicated").and_then(Value::as_u64) {
        return Some(GlobalTy::Dedup(id));
    }
    let body = ty
        .get("Value")
        .and_then(Value::as_array)
        .and_then(|pair| pair.get(1))
        .unwrap_or(ty);
    if let Some(id) = body
        .get("Adt")
        .and_then(|adt| adt.get("id"))
        .and_then(Value::as_u64)
    {
        return Some(GlobalTy::Adt(id));
    }
    integer_width_ty(body)
}

fn integer_width_ty(ty: &Value) -> Option<GlobalTy> {
    let literal = ty.get("Scalar")?.as_object()?;
    let literal = literal
        .get("Integer")
        .and_then(Value::as_object)
        .unwrap_or(literal);
    if let Some(width) = literal.get("Signed").and_then(Value::as_str) {
        return Some(GlobalTy::Signed(width.to_string()));
    }
    if let Some(width) = literal.get("Unsigned").and_then(Value::as_str) {
        return Some(GlobalTy::Unsigned(width.to_string()));
    }
    None
}

fn project_global_value(value: Value) -> Option<GlobalValue> {
    if let Some(id) = init_fun_id_from_value(&value) {
        return Some(GlobalValue::InitFun(id));
    }
    const_expr_shape(&value).then_some(GlobalValue::ConstExpr(value))
}

fn const_expr_shape(value: &Value) -> bool {
    if value.get("Deduplicated").and_then(Value::as_u64).is_some() {
        return true;
    }
    let body = value
        .get("Value")
        .and_then(Value::as_array)
        .and_then(|pair| pair.get(1))
        .unwrap_or(value);
    let Some(kind) = body.as_array().and_then(|arr| arr.first()) else {
        return false;
    };
    ["Integer", "Bool", "Char", "Float", "Str", "ByteStr"]
        .iter()
        .any(|lit| kind.get(*lit).is_some())
}

/// Init fun id stored in a global `value` as `Value[1][0].Call[0].kind.Fun`.
fn init_fun_id_from_value(value: &Value) -> Option<u64> {
    let body = value
        .get("Value")
        .and_then(Value::as_array)
        .and_then(|arr| arr.get(1))
        .unwrap_or(value);
    let lit = body.as_array()?.first()?;
    lit.pointer("/Call/0/kind/Fun").and_then(Value::as_u64)
}

impl GlobalDecl {
    /// `"NamedConst"` / `"AnonConst"` / `"ThreadLocal"`, or `None` when
    /// `global_kind` is an object (`{"Static": {..}}`) or another label.
    pub fn global_kind_str(&self) -> Option<&str> {
        match self.global_kind {
            GlobalKind::NamedConst => Some("NamedConst"),
            GlobalKind::AnonConst => Some("AnonConst"),
            GlobalKind::ThreadLocal => Some("ThreadLocal"),
            GlobalKind::Static { .. } | GlobalKind::Other => None,
        }
    }

    /// A translation-time value: a named `const`, or rustc's promoted
    /// anonymous const (`AnonConst`, Charon `PathElem::Builtin(PromotedConst)`).
    /// The promoted form copies the named const and returns a shared
    /// reference to it; both kinds fold as the same host value.
    pub fn is_const_value(&self) -> bool {
        matches!(
            self.global_kind,
            GlobalKind::NamedConst | GlobalKind::AnonConst
        )
    }

    /// FunDecl id of the initializer `Call` in `value`, when that is how
    /// the const is stored.
    pub fn init_fun_id(&self) -> Option<u64> {
        match self.value {
            Some(GlobalValue::InitFun(id)) => Some(id),
            _ => None,
        }
    }

    /// Const-expr wrapper [`crate::Llbc::const_expr_literal`] accepts.
    pub fn const_expr(&self) -> Option<&Value> {
        match &self.value {
            Some(GlobalValue::ConstExpr(value)) => Some(value),
            _ => None,
        }
    }

    /// An immutable `static` (not `static mut`, not TLS).
    ///
    /// Charon records this as `global_kind: { Static: { is_mut: false,
    /// is_thread_local: false } }`. That object is the declaration
    /// RPython would read as a prebuilt constant
    /// (`bookkeeper.py immutablevalue`); the interpreter never assigns
    /// the binding after init.
    pub fn is_immutable_static(&self) -> bool {
        matches!(
            self.global_kind,
            GlobalKind::Static {
                is_mut: false,
                is_thread_local: false
            }
        )
    }
}

/// User-defined type (`struct` / `enum` / `type` alias / opaque
/// forward-decl) the program references. The `kind` field is consumed
/// to populate `SemanticProgram.{known_struct_names,
/// struct_fields, known_trait_names}` from the LLBC alone.
#[derive(Debug, Deserialize)]
pub struct TypeDecl {
    pub def_id: u64,
    pub item_meta: ItemMeta,
    pub kind: TypeDeclKind,
    /// Type and const parameter counts. Regions and trait clauses are
    /// not stored. A missing `generics` object is zero of each, so a
    /// non-generic alias stays the empty peel.
    #[serde(default, rename = "generics", deserialize_with = "type_param_counts")]
    pub param_counts: TypeParamCounts,
    /// Per-target memory layout Charon resolved for the concrete type:
    /// a list of `{key: <target-triple>, value: TypeLayout}` entries
    /// (one per extraction target — a single-target extraction carries
    /// one). Field byte offsets live in
    /// `value.variant_layouts[variant_idx].field_offsets` (a struct is a
    /// single variant); the discriminant tag position in
    /// `value.discriminator`. Kept as raw JSON text and projected on
    /// demand via [`TypeDecl::layout_for_target`] so an unmodelled or
    /// exotic layout shape can never break the whole-LLBC load (the
    /// schema-drift policy above). `None` when Charon emitted no layout.
    #[serde(default)]
    pub layout: Option<Box<RawValue>>,
    /// [`Self::layout`] parsed into its per-target entries on first use; `None` when the layout
    /// is absent or does not parse.
    #[serde(skip)]
    layout_entries: std::sync::OnceLock<Option<Vec<TargetLayout>>>,
    /// [`Self::layout`]'s unresolved expressions, parsed on first use; `None` when the layout
    /// is absent or does not parse.
    #[serde(skip)]
    layout_exprs: std::sync::OnceLock<Option<Vec<TargetLayoutExprs>>>,
    /// Origin Charon recorded for this declaration. A compiler-generated
    /// closure environment is `{"Closure": …}`; an ordinary ADT is the
    /// string `"Normal"`. Closure keeps `info.kind`, `info.closure_body.id`,
    /// and `info.fn_mut_impl.skip_binder.id`; a Builtin payload is kept only
    /// when it is a string. Other unread payloads are skipped so an
    /// unmodelled origin cannot fail the load.
    #[serde(default)]
    pub src: TypeDeclSrc,
    /// Thin vs fat pointer metadata for this type. Charon writes the
    /// string `"None"` when a pointer to the type is one address word;
    /// `"Length"`, `{"VTable": ..}`, or `{"InheritFrom": ..}` when the
    /// pointer is fat. A missing key deserializes as `Null`.
    #[serde(default)]
    pub ptr_metadata: Value,
    /// Set when a defining crate's struct fields were copied onto this
    /// import. Field projection and initialization read those fields. Call
    /// routing, spill, and metadata still treat the decl as the
    /// opaque import: the copy is not a second definition of the class.
    #[serde(skip)]
    pub published_struct_copy: bool,
}

/// Entry of Charon's `TypeSource::VTable.field_map` (Charon PR #1611,
/// `nightly-2026.11.30`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VTableFieldKind {
    Size,
    Align,
    Drop,
    Method(u64, Vec<u64>),
    SuperTrait(u64),
    Other,
}

impl VTableFieldKind {
    pub fn from_json(value: &Value) -> Option<Self> {
        if let Some(s) = value.as_str() {
            return Some(match s {
                "Size" => Self::Size,
                "Align" => Self::Align,
                "Drop" => Self::Drop,
                _ => Self::Other,
            });
        }
        let obj = value.as_object()?;
        if let Some(arr) = obj.get("Method").and_then(Value::as_array) {
            let method_idx = arr.first()?.as_u64()?;
            let path = arr
                .get(1)
                .and_then(Value::as_array)
                .map(|elems| elems.iter().filter_map(Value::as_u64).collect())
                .unwrap_or_default();
            return Some(Self::Method(method_idx, path));
        }
        if let Some(clause_id) = obj.get("SuperTrait").and_then(Value::as_u64) {
            return Some(Self::SuperTrait(clause_id));
        }
        Some(Self::Other)
    }
}

impl<'de> Deserialize<'de> for VTableFieldKind {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        Ok(Self::from_json(&value).unwrap_or(Self::Other))
    }
}

#[derive(Deserialize)]
struct VTableSrcRow {
    #[serde(default)]
    field_map: Vec<VTableFieldKind>,
}

/// Origin of a [`TypeDecl`]: the first JSON key or string label. A Closure
/// keeps `info.kind`, `info.closure_body.id`, and
/// `info.fn_mut_impl.skip_binder.id`; a Builtin payload is kept only when
/// it is a string (`"Box"`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum TypeDeclSrc {
    #[default]
    Normal,
    Closure(ClosureSrc),
    Builtin(Option<String>),
    VTable {
        field_map: Vec<VTableFieldKind>,
    },
    Other(String),
}

/// `TypeDecl.src.Closure.info` fields `array_from_fn_plan` reads to name
/// the `call_mut` / `call` FunDecl.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ClosureSrc {
    pub kind: Option<String>,
    pub closure_body_id: Option<u64>,
    pub fn_mut_impl_id: Option<u64>,
}

impl<'de> Deserialize<'de> for TypeDeclSrc {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(TypeDeclSrcVisitor)
    }
}

struct TypeDeclSrcVisitor;

impl<'de> serde::de::Visitor<'de> for TypeDeclSrcVisitor {
    type Value = TypeDeclSrc;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a TypeDecl src tag")
    }

    fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
        Ok(match v {
            "Normal" => TypeDeclSrc::Normal,
            other => TypeDeclSrc::Other(other.to_string()),
        })
    }

    fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Self::Value, E> {
        Ok(match v.as_str() {
            "Normal" => TypeDeclSrc::Normal,
            _ => TypeDeclSrc::Other(v),
        })
    }

    fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
        Ok(TypeDeclSrc::Normal)
    }

    fn visit_none<E: serde::de::Error>(self) -> Result<Self::Value, E> {
        Ok(TypeDeclSrc::Normal)
    }

    fn visit_some<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }

    fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let Some(key) = map.next_key::<String>()? else {
            return Ok(TypeDeclSrc::Normal);
        };
        let src = match key.as_str() {
            "Closure" => TypeDeclSrc::Closure(map.next_value::<ClosureSrcRow>()?.into_src()),
            "VTable" => {
                let row = map.next_value::<VTableSrcRow>()?;
                TypeDeclSrc::VTable {
                    field_map: row.field_map,
                }
            }
            "Builtin" => {
                #[derive(Deserialize)]
                #[serde(untagged)]
                enum BuiltinPayload {
                    Str(String),
                    Other(serde::de::IgnoredAny),
                }
                let payload = map.next_value::<BuiltinPayload>()?;
                TypeDeclSrc::Builtin(match payload {
                    BuiltinPayload::Str(s) => Some(s),
                    BuiltinPayload::Other(_) => None,
                })
            }
            _ => {
                let _ = map.next_value::<serde::de::IgnoredAny>()?;
                TypeDeclSrc::Other(key)
            }
        };
        while map
            .next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?
            .is_some()
        {}
        Ok(src)
    }

    fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
        Ok(TypeDeclSrc::Normal)
    }

    fn visit_bool<E: serde::de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Ok(TypeDeclSrc::Normal)
    }

    fn visit_i64<E: serde::de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Ok(TypeDeclSrc::Normal)
    }

    fn visit_u64<E: serde::de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Ok(TypeDeclSrc::Normal)
    }

    fn visit_f64<E: serde::de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Ok(TypeDeclSrc::Normal)
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ClosureSrcRow {
    Obj {
        #[serde(default)]
        info: Option<ClosureInfoRow>,
    },
    Other(serde::de::IgnoredAny),
}

impl ClosureSrcRow {
    fn into_src(self) -> ClosureSrc {
        let ClosureSrcRow::Obj { info: Some(info) } = self else {
            return ClosureSrc::default();
        };
        ClosureSrc {
            kind: info.kind.and_then(|kind| match kind {
                Value::String(s) => Some(s),
                _ => None,
            }),
            closure_body_id: match info.closure_body {
                Some(crate::schema::Nullable::Some(body)) => body.id.and_then(|id| id.as_u64()),
                _ => None,
            },
            fn_mut_impl_id: match info.fn_mut_impl {
                Some(crate::schema::Nullable::Some(impl_ref)) => match impl_ref.skip_binder {
                    Some(crate::schema::Nullable::Some(binder)) => {
                        binder.id.and_then(|id| id.as_u64())
                    }
                    _ => None,
                },
                _ => None,
            },
        }
    }
}

#[derive(Default, Deserialize)]
struct ClosureInfoRow {
    #[serde(default, deserialize_with = "crate::schema::present")]
    kind: Option<Value>,
    #[serde(default, deserialize_with = "crate::schema::present_nullable")]
    closure_body: Option<crate::schema::Nullable<ClosureIdRow>>,
    #[serde(default, deserialize_with = "crate::schema::present_nullable")]
    fn_mut_impl: Option<crate::schema::Nullable<ClosureImplRow>>,
}

#[derive(Deserialize)]
struct ClosureIdRow {
    #[serde(default, deserialize_with = "crate::schema::present")]
    id: Option<Value>,
}

#[derive(Deserialize)]
struct ClosureImplRow {
    #[serde(default, deserialize_with = "crate::schema::present_nullable")]
    skip_binder: Option<crate::schema::Nullable<ClosureIdRow>>,
}

/// One `{key, value}` entry of [`TypeDecl::layout`].
#[derive(Clone, Debug, Deserialize)]
pub struct TargetLayout {
    pub key: String,
    pub value: TypeLayout,
}

/// The layout expressions [`TargetLayout`] does not resolve: `size`, `align` and each variant's
/// `field_offsets`, kept as JSON for [`layout_u64_resolved`]. Every other layout key is skipped.
#[derive(Debug, Deserialize)]
struct TargetLayoutExprs {
    key: String,
    value: LayoutExprs,
}
#[derive(Debug, Deserialize)]
struct LayoutExprs {
    #[serde(default)]
    size: Option<Value>,
    #[serde(default)]
    align: Option<Value>,
    #[serde(default)]
    variant_layouts: Vec<VariantLayoutExprs>,
}
#[derive(Debug, Deserialize)]
struct VariantLayoutExprs {
    #[serde(default)]
    field_offsets: Option<Value>,
}

/// Resolved memory layout of a single concrete type for one target.
#[derive(Clone, Debug, Deserialize)]
pub struct TypeLayout {
    /// Byte size. Charon spells this as a bare integer or as
    /// `{"chosen": <u64 | const expr>}`; a `Deduplicated` chosen value is
    /// filled in by [`TypeDecl::layout_for_target`].
    #[serde(default, deserialize_with = "de_layout_opt_u64")]
    pub size: Option<u64>,
    #[serde(default, deserialize_with = "de_layout_opt_u64")]
    pub align: Option<u64>,
    /// One entry per variant (a struct has a single entry). Carries the
    /// per-variant field byte offsets.
    #[serde(default)]
    pub variant_layouts: Vec<VariantLayout>,
    /// Tag/niche decoder (`{"Branch": {"offset": ..., ...}}` for a
    /// niche/tag enum). Kept raw; read the tag byte position via
    /// [`TypeLayout::discriminant_offset`].
    #[serde(default)]
    pub discriminator: Option<Value>,
    #[serde(default)]
    pub repr: Option<TypeRepr>,
}

fn default_repr_algo() -> String {
    "Rust".to_string()
}

/// Representation properties that affect the low-level value shape.
#[derive(Clone, Debug, Deserialize)]
pub struct TypeRepr {
    #[serde(default)]
    pub transparent: bool,
    /// Charon `repr_algo`: `"Rust"` or `"C"` (`rffi.py` `CStruct` /
    /// `lltype.Struct`). Older fixtures omit the key; treat that as `"Rust"`.
    #[serde(default = "default_repr_algo")]
    pub repr_algo: String,
}

impl TypeRepr {
    /// `rffi.py` `CStruct` / `lltype.Struct._gckind = 'raw'`.
    pub fn is_c(&self) -> bool {
        self.repr_algo == "C"
    }
}

/// Per-variant field offsets within [`TypeLayout`].
#[derive(Clone, Debug, Deserialize)]
pub struct VariantLayout {
    /// Byte offset of each field, indexed by the variant's field
    /// declaration order (matches [`VariantDecl::fields`] / a struct's
    /// [`FieldDecl`] order). Each entry is a bare integer or
    /// `{"chosen": <u64>}`.
    #[serde(default, deserialize_with = "de_layout_offsets")]
    pub field_offsets: Vec<u64>,
    /// The writes that store this variant's tag, as
    /// `[[offset, {"Unsigned": ["U8", "<value>"]}], ...]`. Kept raw; read
    /// via [`VariantLayout::tag_i64`].
    #[serde(default)]
    pub tagger: Option<Value>,
}

impl VariantLayout {
    /// The tag value this variant stores, when the tagger is a single
    /// scalar write.
    pub fn tag_i64(&self) -> Option<i64> {
        let [write] = self.tagger.as_ref()?.as_array()?.as_slice() else {
            return None;
        };
        let scalar = write.as_array()?.get(1)?;
        let pair = scalar.get("Unsigned").or_else(|| scalar.get("Signed"))?;
        pair.get(1)?.as_str()?.parse::<i64>().ok()
    }
}

impl TypeDecl {
    /// Struct field index matching a Charon `VTableField` JSON value from
    /// `UnOp::VTableLookup(TypeDeclRef, VTableField)`.
    pub fn vtable_field_index(&self, target: &Value) -> Option<usize> {
        let TypeDeclSrc::VTable { field_map } = &self.src else {
            return None;
        };
        let needle = VTableFieldKind::from_json(target)?;
        if needle == VTableFieldKind::Other {
            return None;
        }
        field_map.iter().position(|entry| entry == &needle)
    }

    /// The parsed [`Self::layout`] entries, parsed once.
    fn layout_entries(&self) -> Option<&[TargetLayout]> {
        self.layout_entries
            .get_or_init(|| {
                let raw = self.layout.as_ref()?;
                parse_layout_json(raw.get())
            })
            .as_deref()
    }

    fn layout_exprs(&self) -> Option<&[TargetLayoutExprs]> {
        self.layout_exprs
            .get_or_init(|| {
                let raw = self.layout.as_ref()?;
                parse_layout_json(raw.get())
            })
            .as_deref()
    }

    /// Project the per-target layout.
    ///
    /// One class ([`Self::layout_class_for_target`]) decides the numbers:
    /// TargetResolved → `Ok(Some)`;
    /// UnresolvedEverywhere → `Ok(None)`, the native missing-layout path;
    /// PresentUnresolvedOnTarget → panic naming `crate::type`;
    /// AbsentOnTarget → `Err(LayoutUseError::AbsentOnTarget)`.
    /// Harvest enumeration maps that `Err` to no layout itself.
    /// Native (`target` empty or equal to `HOST`) is TargetResolved or
    /// UnresolvedEverywhere only and never returns `Err`.
    pub fn layout_for_target(
        &self,
        llbc: &crate::Llbc,
        target: &str,
    ) -> Result<Option<TypeLayout>, LayoutUseError> {
        finish_layout_use(
            llbc,
            self,
            target,
            classify_projected(self, llbc, target, project_type_layout),
        )
    }

    /// Whether Charon recorded a layout row whose key equals `target`.
    ///
    /// An empty `target` is the sole-extraction case (`TARGET` unset) and
    /// matches. A non-empty `target` matches only an explicit key on this
    /// TypeDecl's JSON (the paired sidecar is consulted by
    /// [`Self::layout_for_target`], not here).
    pub fn has_layout_entry_for(&self, target: &str) -> bool {
        let Some(raw) = self.layout.as_ref() else {
            return target.is_empty();
        };
        layout_json_has_target(raw.get(), target)
    }

    /// Byte size and alignment, even when a field offset is still a
    /// deduplicated expression. `size_of` / `align_of` only need these two
    /// words; [`Self::layout_for_target`] refuses the whole layout when an
    /// offset did not resolve. Same four-class lookup as
    /// [`Self::layout_for_target`].
    pub fn size_align_for_target(
        &self,
        llbc: &crate::Llbc,
        target: &str,
    ) -> Result<Option<(Option<u64>, Option<u64>)>, LayoutUseError> {
        finish_layout_use(
            llbc,
            self,
            target,
            classify_projected(self, llbc, target, project_size_align),
        )
    }

    /// Four-class layout lookup for `target` against this artefact's own
    /// sidecar. No numbers, no mode flag, no host fallback.
    pub fn layout_class_for_target(&self, llbc: &crate::Llbc, target: &str) -> LayoutClass {
        classify_projected(self, llbc, target, project_type_layout).0
    }

    /// Whether every emitted target layout records `#[repr(transparent)]`.
    pub fn is_repr_transparent(&self) -> bool {
        let Some(entries) = self.layout_entries() else {
            return false;
        };
        !entries.is_empty()
            && entries.iter().all(|entry| {
                entry
                    .value
                    .repr
                    .as_ref()
                    .is_some_and(|repr| repr.transparent)
            })
    }

    /// Whether some emitted target layout records a `repr`. Without one,
    /// a false [`Self::is_repr_transparent`] says nothing about the type.
    pub fn has_recorded_repr(&self) -> bool {
        self.layout_entries()
            .is_some_and(|entries| entries.iter().any(|entry| entry.value.repr.is_some()))
    }

    /// Whether every emitted target layout records `repr_algo == "C"`
    /// (`rffi.py` `CStruct` / `lltype.Struct`). Missing layout is Rust.
    pub fn is_repr_c(&self) -> bool {
        let Some(entries) = self.layout_entries() else {
            return false;
        };
        !entries.is_empty()
            && entries
                .iter()
                .all(|entry| entry.value.repr.as_ref().is_some_and(TypeRepr::is_c))
    }
}

/// Parse a TypeDecl `layout` array. Charon records a deep `inhabited`
/// proof next to size/align; serde's default recursion limit of 128
/// declines that tree and would drop the align `Deduplicated` chosen
/// value `layout_measure` still has to read.
fn parse_layout_json<'a, T: Deserialize<'a>>(raw: &'a str) -> Option<T> {
    let mut de = serde_json::Deserializer::from_str(raw);
    de.disable_recursion_limit();
    T::deserialize(&mut de).ok()
}

/// Build-script / cargo `HOST` triple. Native prepass has `TARGET == HOST`;
/// a cross prepass (wasm32 guest) has a distinct `TARGET`.
fn layout_request_host() -> &'static str {
    static HOST: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    HOST.get_or_init(|| std::env::var("HOST").unwrap_or_default())
        .as_str()
}

fn is_native_layout_request(target: &str, host: &str) -> bool {
    target.is_empty() || target == host
}

/// The entry keyed `target`, else the sole entry when `target` is empty or
/// equals `host`. A cross target with no matching key is missing.
fn select_by_target_key<'a, T>(
    entries: &'a [T],
    target: &str,
    host: &str,
    key_of: impl Fn(&T) -> &str,
) -> Option<&'a T> {
    if entries.is_empty() {
        return None;
    }
    if let Some(entry) = entries.iter().find(|entry| key_of(entry) == target) {
        return Some(entry);
    }
    (is_native_layout_request(target, host) && entries.len() == 1).then_some(&entries[0])
}

fn select_target_layout<'a>(
    entries: &'a [TargetLayout],
    target: &str,
    host: &str,
) -> Option<&'a TypeLayout> {
    select_by_target_key(entries, target, host, |entry| entry.key.as_str())
        .map(|entry| &entry.value)
}

/// Four-class layout lookup for a requested target versus this artefact's
/// own sidecar. Callers map the class; the predicate has no mode flag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutClass {
    TargetResolved,
    UnresolvedEverywhere,
    PresentUnresolvedOnTarget,
    AbsentOnTarget,
}

/// A use of a type that has no TypeDecl on the requested target.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LayoutUseError {
    AbsentOnTarget { type_name: String, target: String },
}

impl std::fmt::Display for LayoutUseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LayoutUseError::AbsentOnTarget { type_name, .. } => {
                write!(f, "absent on target: {type_name}")
            }
        }
    }
}

impl std::error::Error for LayoutUseError {}

enum EntryStatus<T> {
    Resolved(T),
    Unresolved,
    Missing,
}

fn qualified_type_name(llbc: &crate::Llbc, td: &TypeDecl) -> String {
    format!("{}::{}", llbc.crate_name(), td.item_meta.name_path_str())
}

fn finish_layout_use<T>(
    llbc: &crate::Llbc,
    td: &TypeDecl,
    target: &str,
    (class, value): (LayoutClass, Option<T>),
) -> Result<Option<T>, LayoutUseError> {
    match class {
        LayoutClass::TargetResolved => Ok(value),
        LayoutClass::UnresolvedEverywhere => Ok(None),
        LayoutClass::PresentUnresolvedOnTarget => panic!(
            "present-unresolved on target for {}",
            qualified_type_name(llbc, td)
        ),
        LayoutClass::AbsentOnTarget => Err(LayoutUseError::AbsentOnTarget {
            type_name: qualified_type_name(llbc, td),
            target: target.to_string(),
        }),
    }
}

fn name_path_in_sidecar(llbc: &crate::Llbc, td: &TypeDecl) -> bool {
    llbc.layout_sidecar().is_some_and(|side| {
        side.type_decls_named(td.item_meta.name_path_str())
            .next()
            .is_some()
    })
}

fn selected_layout_with_size_align(
    td: &TypeDecl,
    llbc: &crate::Llbc,
    target: &str,
    host: &str,
) -> Option<TypeLayout> {
    let entries = td.layout_entries()?;
    let layout = select_target_layout(entries, target, host)?;
    let mut layout = layout.clone();
    if layout.size.is_none() {
        layout.size = td
            .layout_exprs()
            .and_then(|v| layout_measure(llbc, v, target, "size"));
    }
    if layout.align.is_none() {
        layout.align = td
            .layout_exprs()
            .and_then(|v| layout_measure(llbc, v, target, "align"));
    }
    Some(layout)
}

fn project_type_layout(
    td: &TypeDecl,
    llbc: &crate::Llbc,
    target: &str,
    host: &str,
) -> EntryStatus<TypeLayout> {
    let Some(mut layout) = selected_layout_with_size_align(td, llbc, target, host) else {
        return EntryStatus::Missing;
    };
    if layout
        .variant_layouts
        .iter()
        .any(|variant| variant.field_offsets.contains(&UNRESOLVED_OFFSET))
        && let Some(rows) = td
            .layout_exprs()
            .and_then(|v| resolved_field_offset_rows(llbc, v, target))
        && rows.len() == layout.variant_layouts.len()
    {
        for (variant, row) in layout.variant_layouts.iter_mut().zip(rows) {
            variant.field_offsets = row;
        }
    }
    if layout
        .variant_layouts
        .iter()
        .any(|variant| variant.field_offsets.contains(&UNRESOLVED_OFFSET))
    {
        EntryStatus::Unresolved
    } else {
        EntryStatus::Resolved(layout)
    }
}

fn project_size_align(
    td: &TypeDecl,
    llbc: &crate::Llbc,
    target: &str,
    host: &str,
) -> EntryStatus<(Option<u64>, Option<u64>)> {
    let Some(layout) = selected_layout_with_size_align(td, llbc, target, host) else {
        return EntryStatus::Missing;
    };
    if layout.size.is_some() || layout.align.is_some() {
        EntryStatus::Resolved((layout.size, layout.align))
    } else {
        EntryStatus::Unresolved
    }
}

fn classify_projected<T>(
    td: &TypeDecl,
    llbc: &crate::Llbc,
    target: &str,
    project: impl Fn(&TypeDecl, &crate::Llbc, &str, &str) -> EntryStatus<T>,
) -> (LayoutClass, Option<T>) {
    let host = layout_request_host();
    let native = is_native_layout_request(target, host);
    let mut value = match project(td, llbc, target, host) {
        EntryStatus::Resolved(value) => Some(value),
        _ => None,
    };
    if value.is_none() && !native {
        if let Some(side_td) = llbc.sidecar_type_decl(td) {
            let side = llbc
                .layout_sidecar()
                .expect("sidecar TypeDecl implies sidecar");
            if let EntryStatus::Resolved(side_value) = project(side_td, side, target, host) {
                value = Some(side_value);
            }
        }
    }
    if let Some(value) = value {
        return (LayoutClass::TargetResolved, Some(value));
    }
    if native {
        return (LayoutClass::UnresolvedEverywhere, None);
    }
    if !host_layout_resolved(td, llbc, target, host, &project) {
        return (LayoutClass::UnresolvedEverywhere, None);
    }
    let present = td.has_layout_entry_for(target) || name_path_in_sidecar(llbc, td);
    if present {
        (LayoutClass::PresentUnresolvedOnTarget, None)
    } else {
        (LayoutClass::AbsentOnTarget, None)
    }
}

/// Whether a resolved layout exists for the host side of a cross request.
/// `HOST` names that key when set; with `HOST` unset, any resolved entry
/// whose key is not `target` is host evidence (unit tests, sole-extraction
/// fixtures).
fn host_layout_resolved<T>(
    td: &TypeDecl,
    llbc: &crate::Llbc,
    target: &str,
    host: &str,
    project: &impl Fn(&TypeDecl, &crate::Llbc, &str, &str) -> EntryStatus<T>,
) -> bool {
    if !host.is_empty() {
        return matches!(project(td, llbc, host, host), EntryStatus::Resolved(_));
    }
    let Some(entries) = td.layout_entries() else {
        return false;
    };
    entries.iter().any(|entry| {
        entry.key != target
            && matches!(
                project(td, llbc, &entry.key, &entry.key),
                EntryStatus::Resolved(_)
            )
    })
}

/// Whether `raw` layout JSON names `target`. Empty `target` is the
/// sole-extraction case and matches.
fn layout_json_has_target(raw: &str, target: &str) -> bool {
    if target.is_empty() {
        return true;
    }
    let Ok(entries) = serde_json::from_str::<Vec<TargetLayout>>(raw) else {
        return false;
    };
    entries.iter().any(|entry| entry.key == target)
}

/// A layout integer written inline: a bare `u64`, `{"chosen": <u64>}`, or a
/// constant expression whose literal is `{"Integer": {"Unsigned"|"Signed":
/// [width, decimal]}}`. A `Deduplicated` chosen value stays unresolved so
/// [`layout_measure`] can read it from the const table.
fn layout_u64_literal(v: &Value) -> Option<u64> {
    if let Some(n) = v.as_u64() {
        return Some(n);
    }
    if let Some(chosen) = v.get("chosen") {
        if chosen.get("Deduplicated").is_some() {
            return None;
        }
        return layout_u64_literal(chosen);
    }
    if let Some(body) = v
        .get("Value")
        .and_then(Value::as_array)
        .and_then(|a| a.get(1))
    {
        return layout_u64_literal(body);
    }
    if let Some(constant) = v.get("Constant") {
        return layout_u64_literal(constant);
    }
    if let Some(int) = v.get("Integer") {
        let pair = int.get("Unsigned").or_else(|| int.get("Signed"))?;
        return pair.get(1)?.as_str()?.parse().ok();
    }
    v.as_array()
        .and_then(|a| a.first())
        .and_then(layout_u64_literal)
}

fn de_layout_opt_u64<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<u64>, D::Error> {
    let value = Option::<Value>::deserialize(d)?;
    Ok(value.as_ref().and_then(layout_u64_literal))
}

/// Placeholder left by [`de_layout_offsets`] when an offset is a
/// `Deduplicated` layout expression. [`TypeDecl::layout_for_target`]
/// replaces it through the layout-scalar table. A real field offset is
/// never this wide.
const UNRESOLVED_OFFSET: u64 = u64::MAX;

fn de_layout_offsets<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<u64>, D::Error> {
    let values = Vec::<Value>::deserialize(d)?;
    Ok(values
        .iter()
        .map(|v| layout_u64_literal(v).unwrap_or(UNRESOLVED_OFFSET))
        .collect())
}

/// Per-variant field offsets, each entry resolved the same way
/// [`layout_measure`] resolves `size` / `align`.
fn resolved_field_offset_rows(
    llbc: &crate::Llbc,
    entries: &[TargetLayoutExprs],
    target: &str,
) -> Option<Vec<Vec<u64>>> {
    let host = layout_request_host();
    let entry = select_by_target_key(entries, target, host, |e| e.key.as_str())?;
    let mut rows = Vec::with_capacity(entry.value.variant_layouts.len());
    for variant in &entry.value.variant_layouts {
        let Some(offsets) = variant.field_offsets.as_ref().and_then(Value::as_array) else {
            rows.push(Vec::new());
            continue;
        };
        let mut row = Vec::with_capacity(offsets.len());
        for offset in offsets {
            row.push(layout_u64_resolved(llbc, offset, 0)?);
        }
        rows.push(row);
    }
    Some(rows)
}

fn layout_measure(
    llbc: &crate::Llbc,
    entries: &[TargetLayoutExprs],
    target: &str,
    field: &str,
) -> Option<u64> {
    let host = layout_request_host();
    let entry = select_by_target_key(entries, target, host, |e| e.key.as_str())?;
    let v = match field {
        "size" => entry.value.size.as_ref()?,
        "align" => entry.value.align.as_ref()?,
        _ => return None,
    };
    layout_u64_resolved(llbc, v, 0)
}

/// A layout expression (`size` / `align`). Its `Deduplicated` ids index the
/// layout-expression table; the payload of a `Constant` is a constant
/// expression, whose ids index the const table instead.
fn layout_u64_resolved(llbc: &crate::Llbc, v: &Value, depth: u8) -> Option<u64> {
    if depth > 24 {
        return None;
    }
    if let Some(n) = layout_u64_literal(v) {
        return Some(n);
    }
    if let Some(id) = v.get("Deduplicated").and_then(Value::as_u64) {
        return llbc
            .layout_scalar_body(id)
            .and_then(|body| layout_u64_resolved(llbc, body, depth + 1));
    }
    if let Some(chosen) = v.get("chosen") {
        return layout_u64_resolved(llbc, chosen, depth + 1);
    }
    if let Some(body) = v
        .get("Value")
        .and_then(Value::as_array)
        .and_then(|a| a.get(1))
    {
        return layout_u64_resolved(llbc, body, depth + 1);
    }
    if let Some(constant) = v.get("Constant") {
        return layout_const_u64(llbc, constant, depth + 1);
    }
    None
}

/// A constant expression `[kind, ty]`, inline, as `{"Value": [id, [kind,
/// ty]]}`, or as `{"Deduplicated": id}` in the const table.
fn layout_const_u64(llbc: &crate::Llbc, v: &Value, depth: u8) -> Option<u64> {
    if depth > 24 {
        return None;
    }
    if let Some(n) = layout_u64_literal(v) {
        return Some(n);
    }
    if let Some(id) = v.get("Deduplicated").and_then(Value::as_u64) {
        return llbc
            .dedup_const_body(id)
            .and_then(|body| layout_const_u64(llbc, body, depth + 1));
    }
    if let Some(body) = v
        .get("Value")
        .and_then(Value::as_array)
        .and_then(|a| a.get(1))
    {
        return layout_const_u64(llbc, body, depth + 1);
    }
    v.as_array()
        .and_then(|a| a.first())
        .and_then(|kind| layout_const_u64(llbc, kind, depth + 1))
}

impl TypeLayout {
    /// Byte offset of field `field_idx` within variant `variant_idx`.
    pub fn field_offset(&self, variant_idx: usize, field_idx: usize) -> Option<u64> {
        self.variant_layouts
            .get(variant_idx)?
            .field_offsets
            .get(field_idx)
            .copied()
    }

    /// Byte offset of field `field_idx` of a struct (the single variant).
    pub fn struct_field_offset(&self, field_idx: usize) -> Option<u64> {
        self.field_offset(0, field_idx)
    }

    /// The tag of every variant of a tagged enum none of whose variants
    /// has a field, in variant order; `None` for any other layout (a
    /// struct or single-variant type has no `Branch` discriminator).
    ///
    /// A dependency's enum reaches another crate's artefact as an `Opaque`
    /// declaration that keeps only this layout, and the tags are the only
    /// place that artefact spells the variants' values.
    pub fn fieldless_enum_tags(&self) -> Option<Vec<i64>> {
        self.discriminant_offset()?;
        if self.variant_layouts.is_empty() {
            return None;
        }
        self.variant_layouts
            .iter()
            .map(|variant| {
                if variant.field_offsets.is_empty() {
                    variant.tag_i64()
                } else {
                    None
                }
            })
            .collect()
    }

    /// Byte position of the discriminant tag (`discriminator.Branch.offset`).
    /// `None` for a single-variant type or a non-`Branch` discriminator.
    pub fn discriminant_offset(&self) -> Option<u64> {
        let offset = self.discriminator.as_ref()?.get("Branch")?.get("offset")?;
        offset
            .get("chosen")
            .and_then(Value::as_u64)
            .or_else(|| offset.as_u64())
    }

    /// Rust primitive spelling of a branching enum's physical tag.
    ///
    /// Charon records this beside the tag offset as
    /// `discriminator.Branch.int_ty`.  Consumers must use both: reading a
    /// 32-bit tag as an `i64` also reads the first four payload bytes and can
    /// turn a valid variant into a switch miss.
    ///
    /// `I128`/`U128` decline. The consumers spell a tag as a field type
    /// string, and no width above a machine word has an int-bank
    /// representation there: `get_type_flag` would route `i128` through its
    /// unknown-type fallback and describe a sixteen-byte integer as an
    /// eight-byte GC reference. Declining keeps the caller on its existing
    /// no-discriminator path instead. Pointer-width tags (`Isize`/`Usize`)
    /// spell as `isize`/`usize`, the same field-type bank as `i64`/`u64`.
    pub fn discriminant_int_type(&self) -> Option<&'static str> {
        let int_ty = self.discriminator.as_ref()?.get("Branch")?.get("int_ty")?;
        let (signed, width) = if let Some(width) = int_ty.get("Signed") {
            (true, width.as_str()?)
        } else {
            (false, int_ty.get("Unsigned")?.as_str()?)
        };
        match (signed, width) {
            (true, "I8") => Some("i8"),
            (true, "I16") => Some("i16"),
            (true, "I32") => Some("i32"),
            (true, "I64") => Some("i64"),
            (true, "Isize") => Some("isize"),
            (false, "U8") => Some("u8"),
            (false, "U16") => Some("u16"),
            (false, "U32") => Some("u32"),
            (false, "U64") => Some("u64"),
            (false, "Usize") => Some("usize"),
            _ => None,
        }
    }

    /// `true` when the branching tag is an unsigned width
    /// [`Self::discriminant_int_type`] spells (`U8`/`U16`/`U32`/`U64`/`Usize`).
    ///
    /// The JSON key is `Unsigned`, not the first letter of the spelling.
    /// `U128` is unsigned in the JSON and is not a spelled width, so it
    /// stays `false` — the same decline as `discriminant_int_type`.
    pub fn discriminant_tag_is_unsigned(&self) -> bool {
        let Some(width) = self
            .discriminator
            .as_ref()
            .and_then(|disc| disc.get("Branch"))
            .and_then(|branch| branch.get("int_ty"))
            .and_then(|int_ty| int_ty.get("Unsigned"))
            .and_then(Value::as_str)
        else {
            return false;
        };
        matches!(width, "U8" | "U16" | "U32" | "U64" | "Usize")
    }

    /// `true` iff a `Branch` discriminator is recorded, whatever its width.
    ///
    /// The question [`Self::discriminant_int_type`] cannot answer on its own:
    /// it returns `None` both for a layout that records no discriminator at
    /// all — a single-variant enum, or a `Known` discriminator — and for one
    /// whose width has no field-type spelling. A consumer that falls back to a
    /// default tag model owes those two cases different answers.
    pub fn has_branch_discriminant(&self) -> bool {
        self.discriminator
            .as_ref()
            .and_then(|discriminator| discriminator.get("Branch"))
            .is_some()
    }

    /// Host tag of a `Branch` discriminator: byte offset, integer width,
    /// and either a direct tag per variant or a niche encoding.
    ///
    /// `None` when the discriminator is absent, its offset does not
    /// resolve, or the child ranges are not a direct map or one niche.
    pub fn tag(&self) -> Option<TagLayout> {
        let branch = self.discriminator.as_ref()?.get("Branch")?;
        let offset = self.discriminant_offset()?;
        let (signed, bits) = tag_int_ty(branch.get("int_ty")?)?;
        let children = branch.get("children").and_then(Value::as_array)?;
        let encoding = tag_encoding(children, branch.get("fallback"), bits)?;
        Some(TagLayout {
            offset,
            signed,
            bits,
            encoding,
        })
    }
}

/// Physical tag of one concrete enum layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TagLayout {
    pub offset: u64,
    /// `true` when Charon recorded `Signed`.
    pub signed: bool,
    /// Bit width of the tag integer. `Isize` / `Usize` are the pointer
    /// width of the extracted target (64 on the layouts this reader sees).
    pub bits: u32,
    pub encoding: TagEncoding,
}

/// How a raw tag word names a variant. `Direct` stores one tag per
/// variant index. `Niche` is rustc's niche-filling rule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TagEncoding {
    Direct {
        tags: Vec<u128>,
    },
    Niche {
        untagged_variant: usize,
        niche_variants: std::ops::RangeInclusive<usize>,
        niche_start: u128,
    },
}

fn tag_int_ty(int_ty: &Value) -> Option<(bool, u32)> {
    let (signed, width) = if let Some(width) = int_ty.get("Signed").and_then(Value::as_str) {
        (true, width)
    } else {
        (false, int_ty.get("Unsigned")?.as_str()?)
    };
    let bits = match width {
        "I8" | "U8" => 8,
        "I16" | "U16" => 16,
        "I32" | "U32" => 32,
        "I64" | "U64" | "Isize" | "Usize" => 64,
        "I128" | "U128" => 128,
        _ => return None,
    };
    Some((signed, bits))
}

fn scalar_bits(value: &Value) -> Option<u128> {
    if let Some(n) = value.as_u64() {
        return Some(u128::from(n));
    }
    let signed = value.get("Signed");
    let pair = signed.or_else(|| value.get("Unsigned"))?.as_array()?;
    let text = pair.get(1)?.as_str()?;
    if signed.is_some() {
        text.parse::<i128>().ok().map(|n| n as u128)
    } else {
        text.parse::<u128>().ok()
    }
}

enum TagDest {
    Known(usize),
    Invalid,
}

fn tag_dest(value: &Value) -> Option<TagDest> {
    if value.as_str() == Some("Invalid") {
        return Some(TagDest::Invalid);
    }
    if let Some(id) = value.get("Known").and_then(Value::as_u64) {
        return Some(TagDest::Known(id as usize));
    }
    None
}

fn tag_width_mask(bits: u32, raw: u128) -> u128 {
    if bits >= 128 {
        raw
    } else {
        raw & ((1u128 << bits) - 1)
    }
}

/// `TagEncoding::Niche` (`rustc_abi`): a variant `i` other than
/// `untagged_variant` stores `niche_start + (i - niche_variants.start)`
/// in the tag width. `niche_variants` is the span of those variants and
/// may contain `untagged_variant` as a dead value. A raw word outside
/// the span is `untagged_variant`.
fn tag_encoding(children: &[Value], fallback: Option<&Value>, bits: u32) -> Option<TagEncoding> {
    let mut known: Vec<(u128, u128, usize)> = Vec::new();
    for child in children {
        let pair = child.as_array()?;
        let range = pair.first()?;
        let start = scalar_bits(range.get("start")?)?;
        let end = scalar_bits(range.get("end")?)?;
        match tag_dest(pair.get(1)?)? {
            TagDest::Known(variant) => known.push((start, end, variant)),
            TagDest::Invalid => {}
        }
    }
    let fallback = fallback.and_then(tag_dest);
    if let Some(TagDest::Known(untagged)) = fallback {
        let mut niche: Vec<(u128, usize)> = Vec::new();
        for (start, end, variant) in known {
            if variant == untagged {
                continue;
            }
            if end != start {
                return None;
            }
            niche.push((tag_width_mask(bits, start), variant));
        }
        if niche.is_empty() {
            return None;
        }
        let lo = niche.iter().map(|(_, variant)| *variant).min()?;
        let hi = niche.iter().map(|(_, variant)| *variant).max()?;
        let niche_start = niche.iter().find(|(_, variant)| *variant == lo)?.0;
        let mut seen = vec![false; hi - lo + 1];
        for (start, variant) in &niche {
            let slot = variant - lo;
            if seen[slot] {
                return None;
            }
            let expect = tag_width_mask(bits, niche_start.wrapping_add(slot as u128));
            if *start != expect {
                return None;
            }
            seen[slot] = true;
        }
        return Some(TagEncoding::Niche {
            untagged_variant: untagged,
            niche_variants: lo..=hi,
            niche_start,
        });
    }
    if known.is_empty() || known.iter().any(|(start, end, _)| start != end) {
        return None;
    }
    let max_variant = known.iter().map(|(_, _, variant)| *variant).max()?;
    let mut tags = vec![0u128; max_variant + 1];
    let mut seen = vec![false; max_variant + 1];
    for (start, _, variant) in known {
        if seen[variant] {
            return None;
        }
        tags[variant] = tag_width_mask(bits, start);
        seen[variant] = true;
    }
    if seen.iter().any(|present| !present) {
        return None;
    }
    Some(TagEncoding::Direct { tags })
}

#[derive(Debug, Deserialize)]
pub enum TypeDeclKind {
    /// Struct body — vector of field declarations.
    Struct(Vec<FieldDecl>),
    /// Enum body — vector of variant declarations. Each variant
    /// carries its own field list (zero-arg for unit variants, named
    /// for `Foo { a: ... }`, positional for `Bar(T)`).
    Enum(Vec<VariantDecl>),
    /// Union body — a field list shaped like `Struct`'s, but every field
    /// starts at offset 0 and only one is live at a time. Foreign C unions
    /// reach the table through the dependency closure (`windows-sys`'
    /// `IN_ADDR_0`), so the variant must parse even though no field-offset
    /// row can be projected from it.
    Union(Vec<FieldDecl>),
    /// Type alias (`type T = ...`). The aliased type lives in
    /// `rest["aliased_ty"]`; not currently consumed.
    Alias(Value),
    /// Forward declaration / opaque type (Charon couldn't see body).
    Opaque,
    #[serde(other)]
    Unknown,
}

/// Fallback name the front assigns when [`FieldDecl::name`] is `None`.
/// Charon spells a positional field `"_N"` with `is_positional: true`;
/// the reader drops that spelling so a positional field and a named `_0`
/// stay distinct, and the front numbers the slot as `{prefix}{index}`.
pub const POSITIONAL_FIELD_PREFIX: &str = "__pos_";

/// `{POSITIONAL_FIELD_PREFIX}{index}` — the front's name for positional
/// field `index`. Origin is [`FieldDecl::name`] being `None`, not this
/// spelling: a declared field called `__pos_0` is still named.
pub fn positional_field_name(index: usize) -> String {
    format!("{POSITIONAL_FIELD_PREFIX}{index}")
}

/// `name` is `None` for a positional field (tuple struct / tuple variant
/// payload). Charon spells such a field `"_N"` with `is_positional: true`;
/// the name is dropped here so a positional field and a named field that
/// happens to be called `_0` stay distinct. The front then assigns
/// [`positional_field_name`].
#[derive(Debug, Deserialize)]
#[serde(from = "RawFieldDecl")]
pub struct FieldDecl {
    pub name: Option<String>,
    pub ty: TyRef,
    pub attr_info: Option<AttrInfo>,
}

#[derive(Deserialize)]
struct RawFieldDecl {
    name: Option<String>,
    #[serde(default)]
    is_positional: bool,
    ty: TyRef,
    #[serde(default)]
    attr_info: Option<AttrInfo>,
}

impl From<RawFieldDecl> for FieldDecl {
    fn from(raw: RawFieldDecl) -> Self {
        FieldDecl {
            name: if raw.is_positional { None } else { raw.name },
            ty: raw.ty,
            attr_info: raw.attr_info,
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct VariantDecl {
    pub name: String,
    #[serde(default)]
    pub fields: Vec<FieldDecl>,
    /// Charon-assigned discriminant, kept raw because its scalar width
    /// varies by enum (`{"Unsigned":["U8","128"]}` for `Instruction`,
    /// `{"Signed":["Isize","0"]}` for others).
    /// Read via [`VariantDecl::discriminant_i64`]; staying [`Value`]
    /// keeps deserialization total under the schema-drift policy.
    #[serde(default)]
    pub discriminant: Option<Value>,
}

impl TypeDecl {
    /// Append one line per part of this declaration that does not decode.
    pub(crate) fn undecodable(&self, errors: &mut Vec<String>) {
        let name = self.item_meta.name_path_str();
        let fields: Vec<&FieldDecl> = match &self.kind {
            TypeDeclKind::Struct(fields) | TypeDeclKind::Union(fields) => fields.iter().collect(),
            TypeDeclKind::Enum(variants) => variants.iter().flat_map(|v| &v.fields).collect(),
            TypeDeclKind::Alias(_) | TypeDeclKind::Opaque => Vec::new(),
            TypeDeclKind::Unknown => {
                errors.push(format!("type {name}: unknown kind"));
                Vec::new()
            }
        };
        for (index, field) in fields.into_iter().enumerate() {
            if let Some(error) = field.ty.shape_error() {
                errors.push(format!("type {name}: field {index}: {error}"));
            }
        }
    }
}

impl VariantDecl {
    /// Parse the discriminant to `i64`.
    ///
    /// Charon emits `{"Signed"|"Unsigned":[width, decimal_string]}`.
    /// A bare integer is the same value. Returns `None` for an absent or
    /// unparseable discriminant rather than failing — callers that need
    /// the value for an enum known to carry integer discriminants assert
    /// presence at the use site.
    pub fn discriminant_i64(&self) -> Option<i64> {
        let value = self.discriminant.as_ref()?;
        if let Some(n) = value.as_i64() {
            return Some(n);
        }
        let scalar = value.get("Scalar").unwrap_or(value);
        let pair = scalar.get("Unsigned").or_else(|| scalar.get("Signed"))?;
        pair.get(1)?.as_str()?.parse::<i64>().ok()
    }
}

/// Trait declaration — referenced when populating
/// `SemanticProgram.known_trait_names`. `methods` carries the name a
/// `CallKind::Trait` payload indexes, the provided-body id, and whether
/// the signature lists a receiver. `has_consts` / `has_types` record
/// whether `consts` / `types` are nonempty. `concrete_clause_ref` reads
/// the three together (`BuiltinImplData`).
#[derive(Debug, Deserialize)]
pub struct TraitDecl {
    pub def_id: u64,
    pub item_meta: ItemMeta,
    /// `methods[i].skip_binder.name` is the method a `CallKind::Trait`
    /// payload names by index. The payload no longer carries a fun-decl id.
    /// Also `skip_binder.default.id` and whether `signature.inputs` is a
    /// nonempty array.
    #[serde(default, deserialize_with = "trait_methods")]
    pub methods: Vec<TraitMethod>,
    /// Whether `consts` is a nonempty array (`nonempty_json_array`).
    #[serde(default, rename = "consts", deserialize_with = "nonempty_json_array")]
    pub has_consts: bool,
    /// Whether `types` is a nonempty array (`nonempty_json_array`).
    #[serde(default, rename = "types", deserialize_with = "nonempty_json_array")]
    pub has_types: bool,
}

/// One `TraitDecl.methods[]` row: name, provided-body id, and whether
/// the signature lists a receiver.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TraitMethod {
    pub name: Option<String>,
    pub default_id: Option<u64>,
    pub has_inputs: bool,
}

fn trait_methods<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<TraitMethod>, D::Error> {
    Ok(Vec::<Option<TraitMethodRow>>::deserialize(d)?
        .into_iter()
        .map(|row| row.map(TraitMethodRow::into_method).unwrap_or_default())
        .collect())
}

#[derive(Deserialize)]
struct TraitMethodRow {
    #[serde(default, deserialize_with = "crate::schema::present_nullable")]
    skip_binder: Option<crate::schema::Nullable<TraitMethodBinder>>,
}

impl TraitMethodRow {
    fn into_method(self) -> TraitMethod {
        let Some(crate::schema::Nullable::Some(binder)) = self.skip_binder else {
            return TraitMethod::default();
        };
        TraitMethod {
            name: binder.name.and_then(|name| match name {
                Value::String(s) => Some(s),
                _ => None,
            }),
            default_id: match binder.default {
                Some(crate::schema::Nullable::Some(default)) => {
                    default.id.and_then(|id| id.as_u64())
                }
                _ => None,
            },
            has_inputs: match binder.signature {
                Some(crate::schema::Nullable::Some(sig)) => sig.inputs,
                _ => false,
            },
        }
    }
}

#[derive(Deserialize)]
struct TraitMethodBinder {
    #[serde(default, deserialize_with = "crate::schema::present")]
    name: Option<Value>,
    #[serde(default, deserialize_with = "crate::schema::present_nullable")]
    default: Option<crate::schema::Nullable<TraitMethodDefault>>,
    #[serde(default, deserialize_with = "crate::schema::present_nullable")]
    signature: Option<crate::schema::Nullable<TraitMethodSig>>,
}

#[derive(Deserialize)]
struct TraitMethodDefault {
    #[serde(default, deserialize_with = "crate::schema::present")]
    id: Option<Value>,
}

#[derive(Deserialize)]
struct TraitMethodSig {
    #[serde(default, deserialize_with = "nonempty_json_array")]
    inputs: bool,
}

#[derive(Debug, Deserialize)]
pub struct ItemMeta {
    pub name: Vec<NameSeg>,
    pub span: SpanRef,
    pub source_text: Option<String>,
    pub attr_info: AttrInfo,
    #[serde(default)]
    pub is_local: bool,
    /// `lang_item` string, when Charon recorded one (`"Sized"` is
    /// `BuiltinImplData::Sized`). JSON `null` and a missing key are
    /// `None`. `concrete_clause_ref` copies it onto
    /// `BuiltinOrAuto.builtin_data`; a missing name is
    /// `BuiltinImplData::Auto`. The string does not choose the obligation.
    #[serde(default)]
    pub lang_item: Option<String>,
    /// [`ItemMeta::name_path`], rendered on first query.
    #[serde(skip)]
    name_path: OnceLock<String>,
    /// [`ItemMeta::name_path_stripped`], rendered on first query.
    #[serde(skip)]
    name_path_stripped: OnceLock<String>,
}

impl ItemMeta {
    /// The `TraitImplId` of the trait impl block this item lives in, or
    /// `None` for an item that is not in one.
    ///
    /// [`Self::name_path`] renders that segment `"<Impl>"` and drops the
    /// id, so every trait impl in one module flattens onto a single
    /// spelling: `pyre_object::functional::<Impl>::DESCRIPTOR` is one path
    /// standing for ten distinct types' associated consts.  The id is what
    /// tells them apart, and it is the item's identity rather than a label
    /// for it — `rpython/annotator/bookkeeper.py` resolves a prebuilt
    /// through `Constant(pyobj)` (identity, per `rpython/tool/uid.py`
    /// `Hashable`) and never through a qualified name, and
    /// `rpython/rtyper/rclass.py` caches one prebuilt structure per object
    /// in an `identity_dict`.  A consumer that must distinguish siblings
    /// reads this; `name_path` stays the human-facing label.
    ///
    /// The last such segment wins: an item nested inside a trait impl
    /// belongs to the innermost one.
    pub fn trait_impl_id(&self) -> Option<u64> {
        self.name.iter().rev().find_map(NameSeg::impl_trait_id)
    }

    /// True when a name segment is a Charon `PathElem::Impl` (inherent or
    /// trait). The rendered `name_path` spells that segment `"<Impl>"`;
    /// consumers that must not scan the rendering read this instead.
    pub fn has_impl_path_elem(&self) -> bool {
        self.name.iter().any(NameSeg::is_impl)
    }

    /// `"crate::module::item"`-style flattened name. Trait-impl
    /// segments and other non-ident segments are rendered as
    /// `"<Variant>"` — a label, not an identity: the rendering is not
    /// injective, and [`Self::trait_impl_id`] is what recovers what it
    /// dropped.
    ///
    /// This is the template path: an `Instantiated` segment (a
    /// monomorphized copy's generic arguments) is left out, so every
    /// instance of one generic item spells the same path, the way every
    /// specialization of one `FunctionDesc` answers to `desc.name`
    /// (`rpython/annotator/description.py`).  [`Self::instantiation`]
    /// returns the arguments that tell the instances apart.
    pub fn name_path(&self) -> String {
        self.name_path_str().to_string()
    }

    /// [`Self::name_path`] without the copy.
    pub fn name_path_str(&self) -> &str {
        self.name_path.get_or_init(|| self.render_name_path())
    }

    /// [`Self::name_path_str`] without the leading crate segment
    /// (`crate::module::item` → `module::item`). A single-segment path
    /// is unchanged.
    pub fn name_path_stripped(&self) -> &str {
        self.name_path_stripped.get_or_init(|| {
            let full = self.name_path_str();
            match full.split_once("::") {
                Some((_, rest)) => rest.to_string(),
                None => full.to_string(),
            }
        })
    }

    fn render_name_path(&self) -> String {
        let mut out = String::new();
        for seg in self.template_name() {
            if !out.is_empty() {
                out.push_str("::");
            }
            match seg {
                NameSeg::Ident {
                    ident: (s, disambiguator),
                } => {
                    let is_crate = out.is_empty();
                    out.push_str(s);
                    // Items of one parent can share an ident: the closures
                    // of a function, the `const _: ()` modules `bitflags!`
                    // expands to, the `static OWNER` of each match arm of
                    // `method_owner`. Only the disambiguator tells them
                    // apart, and each is an item of its own (a ClassDef, a
                    // FunctionDesc), so the path keeps it as `ident#N`.
                    // The first segment is the crate, which callees are
                    // matched by: it stays the bare name.
                    if *disambiguator > 0 && !is_crate {
                        out.push('#');
                        out.push_str(&disambiguator.to_string());
                    }
                }
                other => {
                    if let Some(label) = builtin_path_label(other) {
                        out.push_str(&label);
                        continue;
                    }
                    out.push('<');
                    out.push_str(other.first_key_label());
                    out.push('>');
                }
            }
        }
        out
    }

    /// The name segments of the template path: [`Self::name`] without the
    /// `Instantiated` segment.  A leaf read takes `.last()` of this, not of
    /// `name`, whose last segment is the instantiation on a monomorphized
    /// item.
    pub fn template_name(&self) -> impl DoubleEndedIterator<Item = &NameSeg> {
        self.name
            .iter()
            .filter(|seg| !matches!(seg, NameSeg::Instantiated { .. }))
    }

    /// The generic arguments of a monomorphized item: the `skip_binder` of
    /// its `Instantiated` name segment, spelled like any `GenericArgs`
    /// (`regions`, `types`, `const_generics`, `trait_refs`).  `None` for an
    /// item Charon did not instantiate.
    ///
    /// This is the specialization key `FunctionDesc.cachedgraph(key)`
    /// indexes by; [`Self::name_path`] is the desc's name.
    pub fn instantiation(&self) -> Option<&Value> {
        self.name.iter().rev().find_map(|seg| match seg {
            NameSeg::Instantiated { skip_binder } => Some(skip_binder.as_ref()),
            _ => None,
        })
    }
}

/// Whether a struct-root leaf names a closure env — the bare `closure`
/// or a disambiguated `closure#N` (see [`ItemMeta::name_path`]).  Leaf
/// checks that special-case closures must accept both spellings.
pub fn is_closure_leaf(leaf: &str) -> bool {
    leaf == "closure" || leaf.starts_with("closure#")
}

/// Whether a path leaf is a Charon `PathElem::Builtin` const initializer
/// (`PromotedConst` / `AnonConst`), spelled `promoted` / `promoted#N` /
/// `anon_const` / `anon_const#N`.
///
/// Charon's default `--consts initializers` emits uses of these as
/// 0-arg calls to the synthesised FunDecl; they are values, not JIT
/// call targets.
pub fn is_const_initializer_leaf(leaf: &str) -> bool {
    leaf == "promoted"
        || leaf.starts_with("promoted#")
        || leaf == "anon_const"
        || leaf.starts_with("anon_const#")
}

/// Numbered Charon `PathElem::Builtin` leaf: `kind` at `n == 0`, `kind#n` else.
fn numbered_builtin_leaf(kind: &str, n: u64) -> String {
    if n == 0 {
        kind.to_string()
    } else {
        format!("{kind}#{n}")
    }
}

/// The segment label of a `PathElem::Builtin(kind, n)`, spelled
/// `{"Builtin": [kind, n]}`.
///
/// - `Closure` renders as `closure` / `closure#N`, the leaf the field
///   registry keys.
/// - `DropGlue` renders as `drop_in_place`, the method of the drop-glue
///   impl.
/// - `VTable` renders as `{vtable}`, the leaf of a trait's vtable struct.
/// - `PromotedConst` / `AnonConst` / `ClosureAsFn` / `VTableMethod` keep
///   distinct leaves so CallRegistry does not collapse them onto one
///   `<Builtin>` path.
///
/// Other builtins stay on the `<Builtin>` label.
pub fn builtin_path_label(seg: &NameSeg) -> Option<String> {
    match seg {
        NameSeg::Builtin { kind, n } => builtin_kind_path_label(kind, *n),
        _ => None,
    }
}

fn builtin_kind_path_label(kind: &str, n: u64) -> Option<String> {
    match kind {
        "Closure" => Some(numbered_builtin_leaf("closure", n)),
        "DropGlue" => Some("drop_in_place".to_string()),
        "VTable" => Some("{vtable}".to_string()),
        "PromotedConst" => Some(numbered_builtin_leaf("promoted", n)),
        "AnonConst" => Some(numbered_builtin_leaf("anon_const", n)),
        "ClosureAsFn" => Some(numbered_builtin_leaf("closure_as_fn", n)),
        "VTableMethod" => Some(numbered_builtin_leaf("{vtable_method}", n)),
        _ => None,
    }
}

/// One path element of [`ItemMeta::name`].
#[derive(Clone, Debug, PartialEq)]
pub enum NameSeg {
    Ident {
        ident: (String, u64),
    },
    /// `{"Impl": …}`. `Trait` and `Ty` may both be present; a kind-only
    /// inherent impl carries neither.
    Impl {
        trait_id: Option<u64>,
        skip_binder: Option<Box<Value>>,
    },
    Builtin {
        kind: String,
        n: u64,
    },
    Instantiated {
        skip_binder: Box<Value>,
    },
    Other {
        label: String,
    },
}

impl NameSeg {
    /// `{"Impl": {"Trait": id}}`.
    pub fn impl_trait_id(&self) -> Option<u64> {
        match self {
            NameSeg::Impl { trait_id, .. } => *trait_id,
            _ => None,
        }
    }

    /// `{"Impl": {"Ty": {"skip_binder": …}}}` (or `Ty.value` when
    /// `skip_binder` is absent).
    pub fn impl_ty_skip_binder(&self) -> Option<&Value> {
        match self {
            NameSeg::Impl { skip_binder, .. } => skip_binder.as_deref(),
            _ => None,
        }
    }

    /// Inherent or trait impl segment, including a kind-only `Impl`.
    pub fn is_impl(&self) -> bool {
        matches!(self, NameSeg::Impl { .. })
    }

    /// First JSON object key, the label [`ItemMeta::name_path`] wraps in
    /// `<…>` when [`builtin_path_label`] does not apply.
    pub fn first_key_label(&self) -> &str {
        match self {
            NameSeg::Ident { .. } => "Ident",
            NameSeg::Impl { .. } => "Impl",
            NameSeg::Builtin { .. } => "Builtin",
            NameSeg::Instantiated { .. } => "Instantiated",
            NameSeg::Other { label } => label,
        }
    }
}

impl<'de> Deserialize<'de> for NameSeg {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(NameSegVisitor)
    }
}

struct NameSegVisitor;

impl<'de> serde::de::Visitor<'de> for NameSegVisitor {
    type Value = NameSeg;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a name segment")
    }

    fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let Some(key) = map.next_key::<String>()? else {
            return Ok(NameSeg::Other {
                label: "?".to_string(),
            });
        };
        let seg = match key.as_str() {
            "Ident" => match map.next_value::<IdentPayload>()? {
                IdentPayload::Pair(ident) => NameSeg::Ident { ident },
                IdentPayload::Other(_) => NameSeg::Other {
                    label: "Ident".to_string(),
                },
            },
            "Impl" => {
                let payload = map.next_value::<ImplPayload>()?;
                let trait_id = payload.trait_.as_ref().and_then(Value::as_u64);
                let skip_binder = payload
                    .ty
                    .and_then(|ty| ty.skip_binder.or(ty.value))
                    .map(Box::new);
                NameSeg::Impl {
                    trait_id,
                    skip_binder,
                }
            }
            "Builtin" => match map.next_value::<BuiltinPayload>()? {
                BuiltinPayload::Pair((kind, n)) => NameSeg::Builtin { kind, n },
                BuiltinPayload::Arr(arr) => match arr.first().and_then(Value::as_str) {
                    Some(kind) => NameSeg::Builtin {
                        kind: kind.to_string(),
                        n: arr.get(1).and_then(Value::as_u64).unwrap_or(0),
                    },
                    None => NameSeg::Other {
                        label: "Builtin".to_string(),
                    },
                },
                BuiltinPayload::Other(_) => NameSeg::Other {
                    label: "Builtin".to_string(),
                },
            },
            "Instantiated" => {
                let payload = map.next_value::<InstantiatedPayload>()?;
                match payload.skip_binder {
                    Some(skip_binder) => NameSeg::Instantiated {
                        skip_binder: Box::new(skip_binder),
                    },
                    None => NameSeg::Other {
                        label: "Instantiated".to_string(),
                    },
                }
            }
            _ => {
                let _ = map.next_value::<serde::de::IgnoredAny>()?;
                NameSeg::Other { label: key }
            }
        };
        while map
            .next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?
            .is_some()
        {}
        Ok(seg)
    }

    fn visit_str<E: serde::de::Error>(self, _: &str) -> Result<Self::Value, E> {
        Ok(NameSeg::Other {
            label: "?".to_string(),
        })
    }

    fn visit_string<E: serde::de::Error>(self, _: String) -> Result<Self::Value, E> {
        Ok(NameSeg::Other {
            label: "?".to_string(),
        })
    }

    fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
        Ok(NameSeg::Other {
            label: "?".to_string(),
        })
    }

    fn visit_none<E: serde::de::Error>(self) -> Result<Self::Value, E> {
        Ok(NameSeg::Other {
            label: "?".to_string(),
        })
    }

    fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
        Ok(NameSeg::Other {
            label: "?".to_string(),
        })
    }

    fn visit_bool<E: serde::de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Ok(NameSeg::Other {
            label: "?".to_string(),
        })
    }

    fn visit_i64<E: serde::de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Ok(NameSeg::Other {
            label: "?".to_string(),
        })
    }

    fn visit_u64<E: serde::de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Ok(NameSeg::Other {
            label: "?".to_string(),
        })
    }

    fn visit_f64<E: serde::de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Ok(NameSeg::Other {
            label: "?".to_string(),
        })
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum IdentPayload {
    Pair((String, u64)),
    Other(serde::de::IgnoredAny),
}

#[derive(Deserialize)]
struct ImplPayload {
    #[serde(default, rename = "Trait", deserialize_with = "crate::schema::present")]
    trait_: Option<Value>,
    #[serde(default, rename = "Ty")]
    ty: Option<ImplTyPayload>,
}

#[derive(Deserialize)]
struct ImplTyPayload {
    #[serde(default)]
    skip_binder: Option<Value>,
    #[serde(default)]
    value: Option<Value>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum BuiltinPayload {
    Pair((String, u64)),
    Arr(Vec<Value>),
    Other(serde::de::IgnoredAny),
}

#[derive(Deserialize)]
struct InstantiatedPayload {
    #[serde(default)]
    skip_binder: Option<Value>,
}

#[derive(Debug, Deserialize)]
pub struct AttrInfo {
    /// Charon `attr_info.attributes`: `{"DocComment": "..."}`, plus
    /// Outer / Builtin / … variants kept as [`Value`] under the
    /// schema-drift policy.
    #[serde(default)]
    pub attributes: Vec<Value>,
    /// `"Hint"` / `"Always"` / `"Never"` for explicit `#[inline*]` ;
    /// `null` for functions without any inline attribute.
    pub inline: Option<String>,
    pub rename: Option<String>,
    pub public: bool,
}

impl AttrInfo {
    /// Doc comments Charon recorded (`{"DocComment": "..."}`).
    pub fn doc_comments(&self) -> impl Iterator<Item = &str> {
        self.attributes
            .iter()
            .filter_map(|attr| attr.get("DocComment")?.as_str())
    }

    /// Whether `text` is one of [`Self::doc_comments`].
    pub fn has_doc_comment(&self, text: &str) -> bool {
        self.doc_comments().any(|comment| comment == text)
    }
}

/// A span field. Inline bodies carry [`SpanData`]; `{"Deduplicated": id}`
/// names a row in [`crate::Llbc`]'s span table. A missing id stays unresolved.
#[derive(Debug, Clone)]
pub enum SpanRef {
    Inline(SpanData),
    Deduplicated(u64),
}

impl<'de> Deserialize<'de> for SpanRef {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_map(SpanRefVisitor)
    }
}

#[derive(Deserialize)]
#[serde(field_identifier)]
enum SpanRefKey {
    #[serde(rename = "data")]
    Data,
    Untagged,
    Value,
    Deduplicated,
    #[serde(other)]
    Other,
}

struct SpanRefVisitor;

impl<'de> serde::de::Visitor<'de> for SpanRefVisitor {
    type Value = SpanRef;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a span body")
    }

    fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<SpanRef, A::Error> {
        let (mut data, mut untagged, mut value, mut dedup) = (None, None, None, None);
        while let Some(key) = map.next_key::<SpanRefKey>()? {
            match key {
                SpanRefKey::Data => data = Some(map.next_value::<SpanData>()?),
                SpanRefKey::Untagged => untagged = Some(map.next_value::<SpanRef>()?),
                SpanRefKey::Value => {
                    value = Some(map.next_value::<(serde::de::IgnoredAny, SpanRef)>()?.1)
                }
                SpanRefKey::Deduplicated => dedup = Some(map.next_value::<u64>()?),
                SpanRefKey::Other => {
                    map.next_value::<serde::de::IgnoredAny>()?;
                }
            }
        }
        data.map(SpanRef::Inline)
            .or(untagged)
            .or(value)
            .or(dedup.map(SpanRef::Deduplicated))
            .ok_or_else(|| serde::de::Error::custom("span is not a span body"))
    }
}

/// `{"data": ...}` body of a hash-consed span. The id's other occurrences
/// are `{"Deduplicated": id}`.
pub(crate) fn span_data_from_body(raw: &RawValue) -> Option<SpanData> {
    #[derive(Deserialize)]
    struct Body {
        data: SpanData,
    }
    serde_json::from_str::<Body>(raw.get()).ok().map(|b| b.data)
}

/// Fast byte-level parser for the canonical span shape emitted by Charon:
/// `{"data":{"file_id":<u32>,"beg":{"line":<u32>,"col":<u32>},"end":{"line":<u32>,"col":<u32>}}...}]`
/// optionally followed by `,"generated_from_span":null` or
/// `,"generated_from_span":{"Deduplicated":<u64>}`.
///
/// Returns `None` on any unexpected token, key order, or overflow so the
/// caller falls back to `serde_json`.
pub(crate) fn parse_span_data_fast(bytes: &[u8]) -> Option<SpanData> {
    #[inline]
    fn skip_ws(bytes: &[u8], pos: &mut usize) {
        while *pos < bytes.len() {
            match bytes[*pos] {
                b' ' | b'\t' | b'\r' | b'\n' => *pos += 1,
                _ => break,
            }
        }
    }

    #[inline]
    fn expect_byte(bytes: &[u8], pos: &mut usize, expected: u8) -> Option<()> {
        skip_ws(bytes, pos);
        if bytes.get(*pos).copied() == Some(expected) {
            *pos += 1;
            Some(())
        } else {
            None
        }
    }

    #[inline]
    fn expect_bytes(bytes: &[u8], pos: &mut usize, expected: &[u8]) -> Option<()> {
        skip_ws(bytes, pos);
        if bytes[*pos..].starts_with(expected) {
            *pos += expected.len();
            Some(())
        } else {
            None
        }
    }

    #[inline]
    fn parse_u32(bytes: &[u8], pos: &mut usize) -> Option<u32> {
        skip_ws(bytes, pos);
        let start = *pos;
        let first = *bytes.get(*pos)?;
        if !first.is_ascii_digit() {
            return None;
        }
        let mut val: u32 = (first - b'0') as u32;
        *pos += 1;
        if first == b'0' {
            if bytes.get(*pos).is_some_and(u8::is_ascii_digit) {
                return None;
            }
            return Some(0);
        }
        while let Some(&b) = bytes.get(*pos) {
            if !b.is_ascii_digit() {
                break;
            }
            val = val.checked_mul(10)?.checked_add((b - b'0') as u32)?;
            *pos += 1;
        }
        if *pos == start { None } else { Some(val) }
    }

    #[inline]
    fn parse_u64(bytes: &[u8], pos: &mut usize) -> Option<u64> {
        skip_ws(bytes, pos);
        let first = *bytes.get(*pos)?;
        if !first.is_ascii_digit() {
            return None;
        }
        let mut val: u64 = (first - b'0') as u64;
        *pos += 1;
        if first == b'0' {
            if bytes.get(*pos).is_some_and(u8::is_ascii_digit) {
                return None;
            }
            return Some(0);
        }
        while let Some(&b) = bytes.get(*pos) {
            if !b.is_ascii_digit() {
                break;
            }
            val = val.checked_mul(10)?.checked_add((b - b'0') as u64)?;
            *pos += 1;
        }
        Some(val)
    }

    #[inline]
    fn parse_loc(bytes: &[u8], pos: &mut usize) -> Option<Loc> {
        expect_byte(bytes, pos, b'{')?;
        expect_bytes(bytes, pos, b"\"line\"")?;
        expect_byte(bytes, pos, b':')?;
        let line = parse_u32(bytes, pos)?;
        expect_byte(bytes, pos, b',')?;
        expect_bytes(bytes, pos, b"\"col\"")?;
        expect_byte(bytes, pos, b':')?;
        let col = parse_u32(bytes, pos)?;
        expect_byte(bytes, pos, b'}')?;
        Some(Loc { line, col })
    }

    let mut pos = 0usize;
    expect_byte(bytes, &mut pos, b'{')?;
    expect_bytes(bytes, &mut pos, b"\"data\"")?;
    expect_byte(bytes, &mut pos, b':')?;
    expect_byte(bytes, &mut pos, b'{')?;
    expect_bytes(bytes, &mut pos, b"\"file_id\"")?;
    expect_byte(bytes, &mut pos, b':')?;
    let file_id = parse_u32(bytes, &mut pos)?;
    expect_byte(bytes, &mut pos, b',')?;
    expect_bytes(bytes, &mut pos, b"\"beg\"")?;
    expect_byte(bytes, &mut pos, b':')?;
    let beg = parse_loc(bytes, &mut pos)?;
    expect_byte(bytes, &mut pos, b',')?;
    expect_bytes(bytes, &mut pos, b"\"end\"")?;
    expect_byte(bytes, &mut pos, b':')?;
    let end = parse_loc(bytes, &mut pos)?;
    expect_byte(bytes, &mut pos, b'}')?;

    skip_ws(bytes, &mut pos);
    match bytes.get(pos).copied()? {
        b'}' => pos += 1,
        b',' => {
            pos += 1;
            expect_bytes(bytes, &mut pos, b"\"generated_from_span\"")?;
            expect_byte(bytes, &mut pos, b':')?;
            skip_ws(bytes, &mut pos);
            if bytes[pos..].starts_with(b"null") {
                pos += 4;
            } else {
                expect_byte(bytes, &mut pos, b'{')?;
                expect_bytes(bytes, &mut pos, b"\"Deduplicated\"")?;
                expect_byte(bytes, &mut pos, b':')?;
                let _ = parse_u64(bytes, &mut pos)?;
                expect_byte(bytes, &mut pos, b'}')?;
            }
            expect_byte(bytes, &mut pos, b'}')?;
        }
        _ => return None,
    }
    expect_byte(bytes, &mut pos, b']')?;
    Some(SpanData { file_id, beg, end })
}

#[derive(Debug, Clone, Deserialize)]
pub struct SpanData {
    pub file_id: u32,
    pub beg: Loc,
    pub end: Loc,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Loc {
    pub line: u32,
    pub col: u32,
}

#[derive(Debug, Deserialize)]
pub struct Signature {
    pub is_unsafe: bool,
    pub inputs: Vec<TyRef>,
    pub output: TyRef,
}

// Types — kept thin. The lowering driver only needs to *label* types
// for diff output, not deeply reason about them, so the type table is
// not walked here.

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum TyRef {
    /// Pointer into the global type-dedup table.
    Dedup {
        #[serde(rename = "Deduplicated")]
        id: u64,
    },
    /// Inline value with hash-cons id.
    Inline {
        #[serde(rename = "Value")]
        value: (u64, JsonVal),
    },
    /// Anything else (e.g. literal-int short forms).
    Other(JsonVal),
}

/// What is wrong with a type node that no type view reads, if anything.
///
/// Checks the tag, the outer shape of its payload and every type nested in
/// it. A `Deduplicated` id is not resolved: a fixture may name a type it
/// does not declare. A key the views treat as optional is not required.
fn type_node_error(node: &Value) -> Option<String> {
    let bad = || Some(format!("no type view reads {node}"));
    if matches!(node.as_str(), Some("Never" | "Bool")) {
        return None;
    }
    let Some(map) = node.as_object() else {
        return bad();
    };
    let mut entries = map.iter();
    let (Some((tag, payload)), None) = (entries.next(), entries.next()) else {
        return bad();
    };
    let items = payload.as_array().map(Vec::as_slice);
    let ty = |node: &Value| type_node_error(node);
    match (tag.as_str(), items) {
        ("Deduplicated", _) if payload.is_u64() => None,
        ("Value" | "HashConsedValue", Some([id, body])) if id.is_u64() => ty(body),
        ("Ref", Some([_, pointee, kind])) if kind.is_string() => ty(pointee),
        ("RawPtr", Some([pointee, kind])) if kind.is_string() => ty(pointee),
        ("Array", Some([item, _len, ..])) => ty(item),
        ("Slice", Some([item, ..])) => ty(item),
        ("Tuple", Some(items)) => items.iter().find_map(ty),
        ("TraitType", Some(_)) => None,
        ("PtrMetadata" | "Pattern", _) => None,
        ("Scalar" | "Literal", _) if scalar_type_is_known(payload) => None,
        ("TypeVar", _) if payload.get("Bound").or(payload.get("Free")).is_some() => None,
        ("Adt", _) if payload.get("id").or(payload.get("builtin")).is_some() => payload
            .get("generics")
            .and_then(|generics| generics.get("types"))
            .and_then(Value::as_array)
            .and_then(|types| types.iter().find_map(ty)),
        ("FnPtr", _) => {
            let signature = payload.get("skip_binder").unwrap_or(payload);
            let Some(inputs) = signature.get("inputs").and_then(Value::as_array) else {
                return bad();
            };
            inputs.iter().chain(signature.get("output")).find_map(ty)
        }
        ("FnDef" | "DynTrait", _) if payload.is_object() => None,
        _ => bad(),
    }
}

/// `"Bool"`, `"Char"`, `{"Integer": {"Signed" | "Unsigned": width}}` or
/// `{"Float": width}`.
fn scalar_type_is_known(scalar: &Value) -> bool {
    let integer = scalar.get("Integer");
    matches!(scalar.as_str(), Some("Bool" | "Char"))
        || scalar.get("Float").is_some_and(Value::is_string)
        || integer
            .and_then(|integer| integer.get("Signed").or(integer.get("Unsigned")))
            .is_some_and(Value::is_string)
}

impl TyRef {
    /// [`type_node_error`] of this reference.
    fn shape_error(&self) -> Option<String> {
        match self {
            TyRef::Dedup { .. } => None,
            TyRef::Inline { value: (_, body) } | TyRef::Other(body) => type_node_error(body),
        }
    }

    /// Stable single-line label, e.g. `"ty#170"` or `"ty<Adt>"`.
    pub fn label(&self) -> String {
        match self {
            TyRef::Dedup { id } => format!("ty#{id}"),
            TyRef::Inline { value: (id, _) } => format!("ty#{id}*"),
            TyRef::Other(v) => v
                .as_object()
                .and_then(|m| m.keys().next().cloned())
                .map(|k| format!("ty<{k}>"))
                .unwrap_or_else(|| "ty<?>".into()),
        }
    }
}

// Bodies

/// Single forward-reachable producer of a MIR local inside an [`Unstructured`] body.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UniqueLocalDef {
    None,
    Assign { bb: u32, stmt: u32 },
    Call { bb: u32 },
    Multiple,
}

#[derive(Debug, Default)]
struct CfgCache {
    forward_reachable: OnceLock<Vec<bool>>,
    lowered_reachable: OnceLock<Vec<bool>>,
    unique_local_defs: OnceLock<Vec<UniqueLocalDef>>,
}

#[derive(Debug, Deserialize)]
pub struct Unstructured {
    pub locals: Locals,
    body: Vec<BasicBlock>,
    pub span: SpanRef,
    /// Forward / lowered reachability of this block list.
    /// A clone starts empty and `body_mut` drops it.
    #[serde(skip)]
    cfg: CfgCache,
}

impl Clone for Unstructured {
    /// Copies locals, blocks and span; CFG caches start empty, as after a parse.
    fn clone(&self) -> Self {
        Unstructured {
            locals: self.locals.clone(),
            body: self.body.clone(),
            span: self.span.clone(),
            cfg: CfgCache::default(),
        }
    }
}

impl Unstructured {
    /// The block list.
    pub fn body(&self) -> &[BasicBlock] {
        &self.body
    }

    /// The block list for rewriting. Cached reachability is dropped here:
    /// while the returned borrow lives no mask can be read, so the next
    /// scan always walks the rewritten CFG.
    pub fn body_mut(&mut self) -> &mut Vec<BasicBlock> {
        self.cfg = CfgCache::default();
        &mut self.body
    }

    /// Blocks reachable from bb0 along every normal edge, including a
    /// SwitchInt panic default.
    pub fn cached_forward_reachable(&self, compute: impl FnOnce() -> Vec<bool>) -> &[bool] {
        self.cfg.forward_reachable.get_or_init(compute)
    }

    /// Blocks reachable from bb0 along the edges lowering emits.
    pub fn cached_lowered_reachable(&self, compute: impl FnOnce() -> Vec<bool>) -> &[bool] {
        self.cfg.lowered_reachable.get_or_init(compute)
    }

    /// Per-local unique forward-reachable producer (`Assign` or `Call`),
    /// computed once per body and cleared by [`Self::body_mut`] / [`Clone`].
    pub fn cached_unique_local_defs(
        &self,
        compute: impl FnOnce() -> Vec<UniqueLocalDef>,
    ) -> &[UniqueLocalDef] {
        self.cfg.unique_local_defs.get_or_init(compute)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Locals {
    pub arg_count: u64,
    pub locals: Vec<Local>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Local {
    pub index: u64,
    pub name: Option<String>,
    pub span: SpanRef,
    pub ty: TyRef,
}

/// Where a block runs relative to unwinding (`UnwindKind` on the Charon block).
/// Cleanup and Terminate are both unwind blocks; Regular is not.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default, Deserialize)]
pub enum UnwindKind {
    #[default]
    Regular,
    Cleanup,
    Terminate,
}

impl UnwindKind {
    /// rustc unwind cleanup or terminating-unwind block.
    pub fn is_cleanup(self) -> bool {
        matches!(self, UnwindKind::Cleanup | UnwindKind::Terminate)
    }
}

#[derive(Debug, Deserialize)]
struct BasicBlockDe {
    statements: Vec<Statement>,
    terminator: Terminator,
    /// Charon 0.1.298 always emits this; handwritten fixtures that omit
    /// it are Regular, the same default `is_cleanup: false` had.
    #[serde(default)]
    kind: UnwindKind,
}

#[derive(Debug, Deserialize)]
#[serde(from = "BasicBlockDe")]
pub struct BasicBlock {
    pub statements: Vec<Statement>,
    pub terminator: Terminator,
    /// Charon `UnwindKind` (`Regular` / `Cleanup` / `Terminate`).
    pub kind: UnwindKind,
    /// rustc unwind cleanup or terminating-unwind block
    /// (`UnwindKind::Cleanup` / `Terminate` on the Charon block).
    pub is_cleanup: bool,
    /// First successful or failed projection of [`terminator`](Self::terminator).
    /// Later [`term`](Self::term) calls clone this value instead of parsing
    /// the raw JSON again.
    #[serde(skip)]
    term_cache: OnceLock<Box<Result<TermKind, String>>>,
}

impl Clone for BasicBlock {
    /// Copies the statements, terminator and unwind kind; the terminator projection cache
    /// starts empty, as after a parse.
    fn clone(&self) -> Self {
        BasicBlock {
            statements: self.statements.clone(),
            terminator: self.terminator.clone(),
            kind: self.kind,
            is_cleanup: self.is_cleanup,
            term_cache: OnceLock::new(),
        }
    }
}

impl From<BasicBlockDe> for BasicBlock {
    fn from(raw: BasicBlockDe) -> Self {
        let is_cleanup = raw.kind.is_cleanup();
        BasicBlock {
            statements: raw.statements,
            terminator: raw.terminator,
            kind: raw.kind,
            is_cleanup,
            term_cache: OnceLock::new(),
        }
    }
}

impl BasicBlock {
    /// Project the terminator into the typed [`TermKind`] enum.
    /// Returns the raw JSON in the error if a variant is unknown so
    /// callers can decide whether to fail-loud or fall back.
    ///
    /// The projection is stored on the block. Every later call returns
    /// the same `Ok` value or the same `Err` string.
    pub fn term(&self, llbc: &crate::Llbc) -> Result<TermKind, String> {
        self.term_cached(llbc).clone()
    }

    /// Borrow the cached [`term`](Self::term) projection.
    pub fn term_ref(&self, llbc: &crate::Llbc) -> Result<&TermKind, &str> {
        match self.term_cached(llbc) {
            Ok(kind) => Ok(kind),
            Err(err) => Err(err.as_str()),
        }
    }

    /// Replace the raw terminator kind, forgetting the projection of the
    /// old one so the next [`term`](Self::term) reads the new kind.
    pub fn set_terminator_kind(&mut self, kind: Value) {
        self.terminator.kind =
            serde_json::value::to_raw_value(&kind).expect("a JSON value serializes");
        self.terminator.value_cache = OnceLock::from(Box::new(kind));
        self.term_cache = OnceLock::new();
    }

    /// Point every edge of the terminator that enters block `from` at block
    /// `to` instead, the unwind edge included.
    pub fn redirect_edges(&mut self, from: u64, to: u64) {
        let mut kind = self.terminator.kind_value().clone();
        for_each_term_kind_block_index(&mut kind, &mut |slot| {
            if slot.as_u64() == Some(from) {
                *slot = Value::from(to);
            }
        });
        self.set_terminator_kind(kind);
    }

    /// Replace the terminator kind without keeping the parsed tree; `kind_value` parses it again
    /// on demand.
    fn set_terminator_kind_raw(&mut self, kind: &Value) {
        self.terminator.kind =
            serde_json::value::to_raw_value(kind).expect("a JSON value serializes");
        self.terminator.value_cache = OnceLock::new();
        self.term_cache = OnceLock::new();
    }

    fn term_cached(&self, llbc: &crate::Llbc) -> &Result<TermKind, String> {
        self.term_cache
            .get_or_init(|| Box::new(decode_term_kind(&self.terminator.kind, llbc)))
    }
}

#[derive(Debug, Deserialize)]
struct BasicBlockTerminatorDe {
    terminator: Terminator,
    #[serde(default)]
    kind: UnwindKind,
}

/// Minimal basic-block projection for passes that only need control-flow
/// reachability and terminator kinds (skipping all `statements` parsing).
#[derive(Debug, Deserialize)]
#[serde(from = "BasicBlockTerminatorDe")]
pub struct BasicBlockTerminator {
    pub terminator: Terminator,
    pub kind: UnwindKind,
    pub is_cleanup: bool,
    term_cache: OnceLock<Box<Result<TermKind, String>>>,
}

impl From<BasicBlockTerminatorDe> for BasicBlockTerminator {
    fn from(raw: BasicBlockTerminatorDe) -> Self {
        let is_cleanup = raw.kind.is_cleanup();
        BasicBlockTerminator {
            terminator: raw.terminator,
            kind: raw.kind,
            is_cleanup,
            term_cache: OnceLock::new(),
        }
    }
}

impl BasicBlockTerminator {
    /// Borrow the cached [`TermKind`] projection for this block terminator.
    pub fn term_ref(&self, llbc: &crate::Llbc) -> Result<&TermKind, &str> {
        match &**self
            .term_cache
            .get_or_init(|| Box::new(decode_term_kind(&self.terminator.kind, llbc)))
        {
            Ok(kind) => Ok(kind),
            Err(err) => Err(err.as_str()),
        }
    }

    /// Replace the raw terminator kind, forgetting the projection of the
    /// old one so the next [`term_ref`](Self::term_ref) reads the new kind.
    pub fn set_terminator_kind(&mut self, kind: Value) {
        self.terminator.kind =
            serde_json::value::to_raw_value(&kind).expect("a JSON value serializes");
        self.terminator.value_cache = OnceLock::from(Box::new(kind));
        self.term_cache = OnceLock::new();
    }
}

/// Locals table paired with terminator-only basic blocks (returned by
/// [`FunDecl::unstructured_locals_and_terms`]).
#[derive(Debug, Deserialize)]
pub struct UnstructuredLocalsAndTerms {
    pub locals: Locals,
    pub body: Vec<BasicBlockTerminator>,
}

/// Test oracle: drop cleanup blocks and remap `on_unwind` onto one
/// terminal `UnwindResume`. Production lowering keeps cleanup at its
/// original indices (`FunDecl::unstructured`) and walks
/// `forward_reachable_mask` instead.
pub fn strip_cleanup_blocks(mut body: Unstructured) -> Unstructured {
    if !body.body().iter().any(|bb| bb.is_cleanup) {
        return body;
    }
    // bb0 is the entry; a cleanup there would move another block to 0.
    if body.body().first().is_some_and(|bb| bb.is_cleanup)
        || kept_block_normal_successor_is_cleanup(body.body())
    {
        return body;
    }

    let blocks = std::mem::take(body.body_mut());
    let mut old_to_new = vec![None; blocks.len()];
    let mut kept = Vec::with_capacity(blocks.len());
    let mut first_cleanup_span = None;
    for (i, bb) in blocks.into_iter().enumerate() {
        if bb.is_cleanup {
            if first_cleanup_span.is_none() {
                first_cleanup_span = bb.terminator.span.clone();
            }
            continue;
        }
        old_to_new[i] = Some(kept.len() as u64);
        kept.push(bb);
    }

    let resume = kept.len() as u64;
    for bb in &mut kept {
        let mut kind = bb.terminator.kind_value().clone();
        remap_term_kind_block_indices(&mut kind, &old_to_new, resume);
        bb.set_terminator_kind(kind);
    }
    kept.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator {
            kind: serde_json::value::to_raw_value(&Value::String("UnwindResume".into()))
                .expect("a JSON value serializes"),
            span: first_cleanup_span,
            value_cache: OnceLock::new(),
        },
        kind: UnwindKind::Regular,
        is_cleanup: false,
        term_cache: OnceLock::new(),
    });
    *body.body_mut() = kept;
    body
}

/// `inline.py BaseInliner.inline_once` at ULLBC level: replace the Call
/// terminator of block `call_bb` in `caller` with the body of `callee`.
///
/// Call terminator JSON, the same slots `for_each_term_kind_block_index`
/// walks for `TermKind::Call`: `["Call"]["call"]["args"]`, `["Call"]["dest"]`,
/// normal successor `["Call"]["target"]`, unwind `["Call"]["on_unwind"]`.
pub fn splice_call_site(
    caller: &mut Unstructured,
    call_bb: usize,
    callee: &Unstructured,
) -> Result<(), &'static str> {
    let (args, dest, target, on_unwind, call_span) = {
        let bb = caller.body().get(call_bb).ok_or("no-call")?;
        let kind = bb.terminator.kind_value();
        let call_term = kind.get("Call").ok_or("no-call")?;
        let args = call_term
            .get("call")
            .and_then(|c| c.get("args"))
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let dest = call_term.get("dest").cloned().unwrap_or(Value::Null);
        let target = call_term
            .get("target")
            .and_then(Value::as_u64)
            .ok_or("diverging-call")?;
        let on_unwind = call_term.get("on_unwind").and_then(Value::as_u64);
        let call_span = bb
            .terminator
            .span
            .clone()
            .unwrap_or_else(|| caller.span.clone());
        (args, dest, target, on_unwind, call_span)
    };

    let lo = caller.locals.locals.len() as u64;
    let mut remap = vec![None; callee.locals.locals.len()];
    for (i, loc) in callee.locals.locals.iter().enumerate() {
        let mut new_loc = loc.clone();
        new_loc.index += lo;
        new_loc.name = None;
        caller.locals.locals.push(new_loc);
        remap[i] = Some(lo + i as u64);
    }

    let bo = caller.body().len() as u64;
    let mut old_to_new = vec![None; callee.body().len()];
    for i in 0..callee.body().len() {
        old_to_new[i] = Some(bo + i as u64);
    }

    let callee_ret_ty = callee
        .locals
        .locals
        .first()
        .map(ty_ref_to_json_of_local)
        .unwrap_or(Value::Null);

    let mut new_blocks = Vec::with_capacity(callee.body().len());
    for callee_bb in callee.body() {
        let mut bb = callee_bb.clone();
        let mut statements = Vec::with_capacity(bb.statements.len() + 1);
        for st in &bb.statements {
            let mut kind = st.kind_value().clone();
            remap_local_indices(&mut kind, &remap);
            statements.push(Statement::from_kind(kind, st.span.clone()));
        }
        let mut term_kind = bb.terminator.kind_value().clone();
        remap_local_indices(&mut term_kind, &remap);
        remap_term_kind_block_indices(&mut term_kind, &old_to_new, 0);
        if term_kind.as_str() == Some("Return") {
            let assign = serde_json::json!({
                "Assign": [
                    dest.clone(),
                    {"Use": [{"Move": {"kind": {"Local": lo}, "ty": callee_ret_ty.clone()}}, "No"]}
                ]
            });
            let span = bb
                .terminator
                .span
                .clone()
                .unwrap_or_else(|| call_span.clone());
            statements.push(Statement::from_kind(assign, span));
            term_kind = serde_json::json!({"Goto": {"target": target}});
        } else if term_kind.as_str() == Some("UnwindResume") {
            if let Some(uw) = on_unwind {
                term_kind = serde_json::json!({"Goto": {"target": uw}});
            }
        }
        bb.statements = statements;
        bb.set_terminator_kind(term_kind);
        new_blocks.push(bb);
    }

    let arg_assigns: Vec<Statement> = args
        .iter()
        .enumerate()
        .map(|(k, arg)| {
            let local_idx = lo + 1 + k as u64;
            let ty = caller
                .locals
                .locals
                .get(local_idx as usize)
                .map(ty_ref_to_json_of_local)
                .unwrap_or(Value::Null);
            let assign = serde_json::json!({
                "Assign": [
                    {"kind": {"Local": local_idx}, "ty": ty},
                    {"Use": [arg, "No"]}
                ]
            });
            Statement::from_kind(assign, call_span.clone())
        })
        .collect();
    {
        let caller_bb = &mut caller.body_mut()[call_bb];
        caller_bb.statements.extend(arg_assigns);
        caller_bb.set_terminator_kind(serde_json::json!({"Goto": {"target": bo}}));
    }
    caller.body_mut().extend(new_blocks);
    Ok(())
}

fn ty_ref_to_json_of_local(loc: &Local) -> Value {
    match &loc.ty {
        TyRef::Dedup { id } => serde_json::json!({ "Deduplicated": id }),
        TyRef::Inline { value: (id, body) } => {
            serde_json::json!({ "Value": [id, (*body.0).clone()] })
        }
        TyRef::Other(body) => (*body.0).clone(),
    }
}

/// Inlinable promoted-constant initializer, keyed by global decl id.
///
/// Charon 0.1.298 emits each promoted constant as its own `AnonConst`
/// item whose last name segment is `PromotedConst`. The reader splices
/// this initializer at every read so the body matches the inline shape
/// 0.1.273 emitted. A `&str` literal has no initializer body and is
/// [`PromotedRead::StrLiteral`] instead of this splice.
#[derive(Debug)]
struct PromotedInit {
    /// Init locals with index ≥ 1, in table order.
    locals: Vec<Local>,
    /// Statement kinds other than those that name `_0`.
    statements: Vec<Value>,
    /// Rvalue assigned to `_0`.
    ret_rvalue: Value,
}

/// What a read of a promoted constant global is replaced with.
#[derive(Debug)]
enum PromotedRead {
    /// Splice the initializer's statements (promoted constants with an initializer body).
    Init(PromotedInit),
    /// A string literal: Charon 0.1.301 emits each `&str` literal as a shared borrow of a
    /// `str`-typed `AnonConst` global. Holds the global's `value` const id and its `Str` kind.
    /// A temporary used once is forwarded into its use, which restores the inline operand
    /// 0.1.298 emitted. The string-literal `GlobalDecl` is dropped after its literal is recorded,
    /// so [`crate::Llbc::global_by_id`] returns `None` for it, as for an id
    /// Charon 0.1.298 never emitted.
    StrLiteral { const_id: u64, kind: Value },
}

/// Build the per-artefact promoted-initializer table and store a clone on
/// every [`FunDecl`]. Declarations deserialized any other way keep `None`.
/// The string-literal `GlobalDecl` is dropped after its literal is recorded, so
/// [`crate::Llbc::global_by_id`] returns `None` for it, as for an id
/// Charon 0.1.298 never emitted.
#[derive(Debug)]
struct PromotedInitTable {
    entries: Vec<Option<PromotedRead>>,
    has_any: bool,
    has_str_literal: bool,
}

impl PromotedInitTable {
    fn new(entries: Vec<Option<PromotedRead>>) -> Self {
        let has_any = entries.iter().any(Option::is_some);
        let has_str_literal = entries
            .iter()
            .any(|entry| matches!(entry, Some(PromotedRead::StrLiteral { .. })));
        Self {
            entries,
            has_any,
            has_str_literal,
        }
    }
}

pub(crate) fn attach_promoted_inits(
    file: &mut crate::schema::LlbcFile,
    dedup_const: &[(u64, crate::DedupBody)],
) {
    let table = collect_promoted_inits(file, dedup_const);
    for (i, entry) in table.iter().enumerate() {
        if matches!(entry, Some(PromotedRead::StrLiteral { .. })) {
            file.translated.global_decls[i] = None;
        }
    }
    let table = Arc::new(PromotedInitTable::new(table));
    let checked = collect_checked_binop_calls(file);
    for fd in file.translated.fun_decls.iter_mut().flatten() {
        fd.promoted_inits = Some(Arc::clone(&table));
        fd.checked_binop_calls = Some(Arc::clone(&checked));
        // `collect_promoted_inits` parsed the initializer bodies before any
        // table was attached; forget the splice decision made then.
        fd.splices_promoted.take();
    }
}

/// Read again the promoted initializers whose function is in `rewritten`,
/// after [`attach_promoted_inits`] recorded their previous bodies.
pub(crate) fn refresh_promoted_inits(
    file: &mut crate::schema::LlbcFile,
    dedup_const: &[(u64, crate::DedupBody)],
    rewritten: &[u64],
) {
    let stale: Vec<usize> = file
        .translated
        .global_decls
        .iter()
        .flatten()
        .filter(|gd| gd.init_fun_id().is_some_and(|id| rewritten.contains(&id)))
        .map(|gd| gd.def_id as usize)
        .collect();
    let Some(table) = file
        .translated
        .fun_decls
        .iter()
        .flatten()
        .find_map(|fd| fd.promoted_inits.clone())
        .filter(|table| {
            stale
                .iter()
                .any(|&at| table.entries.get(at).is_some_and(Option::is_some))
        })
    else {
        return;
    };
    // An initializer is recorded as it reads before any splice.
    for fd in file.translated.fun_decls.iter_mut().flatten() {
        fd.promoted_inits = None;
        fd.splices_promoted.take();
    }
    let mut table = Arc::into_inner(table).expect("every declaration dropped its table");
    for at in stale {
        if let Some(entry) = table.entries.get_mut(at)
            && entry.is_some()
            && let Some(gd) = file.translated.global_decls[at].as_ref()
        {
            *entry = promoted_init_from_global(file, gd, dedup_const);
        }
    }
    let table = Arc::new(PromotedInitTable::new(table.entries));
    for fd in file.translated.fun_decls.iter_mut().flatten() {
        fd.promoted_inits = Some(Arc::clone(&table));
        fd.splices_promoted.take();
    }
}

fn collect_checked_binop_calls(file: &crate::schema::LlbcFile) -> Arc<[(u64, &'static str)]> {
    const INTRINSICS: [(&str, &'static str); 3] = [
        ("core::intrinsics::add_with_overflow", "AddChecked"),
        ("core::intrinsics::sub_with_overflow", "SubChecked"),
        ("core::intrinsics::mul_with_overflow", "MulChecked"),
    ];
    let mut table = Vec::new();
    for fd in file.translated.fun_decls.iter().flatten() {
        let path = fd.item_meta.name_path_str();
        if let Some((_, op)) = INTRINSICS.iter().copied().find(|(name, _)| path == *name) {
            table.push((fd.def_id, op));
        }
    }
    Arc::from(table)
}

fn collect_promoted_inits(
    file: &crate::schema::LlbcFile,
    dedup_const: &[(u64, crate::DedupBody)],
) -> Vec<Option<PromotedRead>> {
    let n = file.translated.global_decls.len();
    let mut table: Vec<Option<PromotedRead>> = (0..n).map(|_| None).collect();
    for gd in file.translated.global_decls.iter().flatten() {
        let Some(init) = promoted_init_from_global(file, gd, dedup_const) else {
            continue;
        };
        let idx = gd.def_id as usize;
        if idx < table.len() {
            table[idx] = Some(init);
        }
    }
    table
}

fn promoted_init_from_global(
    file: &crate::schema::LlbcFile,
    gd: &GlobalDecl,
    dedup_const: &[(u64, crate::DedupBody)],
) -> Option<PromotedRead> {
    if gd.global_kind != GlobalKind::AnonConst {
        return None;
    }
    if !gd
        .item_meta
        .name
        .last()
        .is_some_and(is_promoted_const_segment)
    {
        return None;
    }
    if let Some(init_id) = gd.init_fun_id() {
        let init_fd = file
            .translated
            .fun_decls
            .get(init_id as usize)
            .and_then(Option::as_ref)?;
        return Some(PromotedRead::Init(promoted_init_from_body(
            &init_fd.unstructured()?,
        )?));
    }
    let value = gd.const_expr()?;
    let str_lit = |const_id: u64, body: &Value| -> Option<PromotedRead> {
        let kind = body.as_array()?.first()?;
        kind.get("Str").and_then(Value::as_str)?;
        Some(PromotedRead::StrLiteral {
            const_id,
            kind: kind.clone(),
        })
    };
    if let Some(pair) = value.get("Value").and_then(Value::as_array) {
        return str_lit(pair.first()?.as_u64()?, pair.get(1)?);
    }
    if let Some(id) = value.get("Deduplicated").and_then(Value::as_u64) {
        let i = dedup_const.binary_search_by_key(&id, |p| p.0).ok()?;
        return str_lit(id, dedup_const[i].1.get()?);
    }
    None
}

fn is_promoted_const_segment(seg: &NameSeg) -> bool {
    matches!(
        seg,
        NameSeg::Builtin { kind, .. } if kind == "PromotedConst"
    )
}

fn is_return_terminator(kind: &Value) -> bool {
    match kind {
        Value::String(s) => s == "Return",
        Value::Object(map) => map.contains_key("Return"),
        _ => false,
    }
}

fn promoted_init_from_body(u: &Unstructured) -> Option<PromotedInit> {
    if u.body().len() != 1 {
        return None;
    }
    let bb = &u.body()[0];
    if !is_return_terminator(bb.terminator.kind_value()) {
        return None;
    }
    let mut last_assign_to_0 = false;
    let mut n_assign_0 = 0;
    let mut ret_rvalue = None;
    let mut statements = Vec::new();
    for st in &bb.statements {
        let kind = st.kind_value();
        match st.stmt_kind().ok()? {
            StmtKind::StorageLive(0) | StmtKind::StorageDead(0) => {}
            StmtKind::StorageLive(_) | StmtKind::StorageDead(_) => {
                statements.push(kind.clone());
            }
            StmtKind::Assign(place, _) => {
                if matches!(place.kind, PlaceKind::Local(0)) {
                    last_assign_to_0 = true;
                    n_assign_0 += 1;
                    ret_rvalue = Some(kind.get("Assign")?.as_array()?.get(1)?.clone());
                } else {
                    last_assign_to_0 = false;
                    statements.push(kind.clone());
                }
            }
            _ => return None,
        }
    }
    if n_assign_0 != 1 || !last_assign_to_0 {
        return None;
    }
    Some(PromotedInit {
        locals: u
            .locals
            .locals
            .iter()
            .filter(|loc| loc.index != 0)
            .cloned()
            .collect(),
        statements,
        ret_rvalue: ret_rvalue?,
    })
}

struct SpliceCtx<'a> {
    table: &'a [Option<PromotedRead>],
    locals: &'a mut Locals,
    span: &'a SpanRef,
    inserts: &'a mut Vec<Statement>,
    str_only: bool,
    /// `(local n, {"Const": ...})` for each `_n = &Global(<str>)` rewrite
    /// whose destination is an unprojected `Local(n)`.
    str_rewrites: &'a mut Vec<(u64, Value)>,
}

/// `true` when a block's raw statement or terminator kind spells a
/// `Global` place. [`splice_promoted_reads`] only rewrites those places;
/// other blocks are unchanged.
fn block_raw_has_global(bb: &BasicBlock) -> bool {
    bb.statements
        .iter()
        .any(|st| memchr::memmem::find(st.kind.get().as_bytes(), b"\"Global\"").is_some())
        || memchr::memmem::find(bb.terminator.kind.get().as_bytes(), b"\"Global\"").is_some()
}

/// Replace each inlinable promoted `Global` read with the initializer
/// statements and a local holding the init's `_0`. A shared borrow of a
/// string-literal global becomes a `Use(Const)` of that string. A temporary
/// used once is forwarded into its use, which restores the inline operand
/// 0.1.298 emitted.
///
/// Blocks with no `Global` in their raw kinds are left untouched.
/// Statements and terminators without a `Global` are not parsed.
/// [`Terminator::kind_value`] caches the parsed tree on the terminator, so
/// walking every cleanup block of a body that merely mentions some other
/// `Global` would retain one tree per block.
fn splice_promoted_reads(body: &mut Unstructured, table: &[Option<PromotedRead>], str_only: bool) {
    let mut locals = Locals {
        arg_count: body.locals.arg_count,
        locals: std::mem::take(&mut body.locals.locals),
    };
    let body_span = body.span.clone();
    let mut str_rewrites = Vec::new();
    for bb in body.body_mut() {
        if !block_raw_has_global(bb) {
            continue;
        }
        let mut i = 0;
        while i < bb.statements.len() {
            if memchr::memmem::find(bb.statements[i].kind.get().as_bytes(), b"\"Global\"").is_none()
            {
                i += 1;
                continue;
            }
            let span = bb.statements[i].span.clone();
            let mut kind = bb.statements[i].kind_value().clone();
            let mut inserts = Vec::new();
            let mut ctx = SpliceCtx {
                table,
                locals: &mut locals,
                span: &span,
                inserts: &mut inserts,
                str_only,
                str_rewrites: &mut str_rewrites,
            };
            if rewrite_value(&mut kind, &mut ctx) {
                bb.statements[i].set_kind(kind);
                let n = inserts.len();
                bb.statements.splice(i..i, inserts);
                i += n;
            }
            i += 1;
        }
        if memchr::memmem::find(bb.terminator.kind.get().as_bytes(), b"\"Global\"").is_none() {
            continue;
        }
        let span = bb
            .terminator
            .span
            .clone()
            .unwrap_or_else(|| body_span.clone());
        let mut kind = bb.terminator.kind_value().clone();
        let mut inserts = Vec::new();
        let mut ctx = SpliceCtx {
            table,
            locals: &mut locals,
            span: &span,
            inserts: &mut inserts,
            str_only,
            str_rewrites: &mut str_rewrites,
        };
        if rewrite_value(&mut kind, &mut ctx) {
            bb.set_terminator_kind(kind);
            bb.statements.extend(inserts);
        }
    }
    body.locals.locals = locals.locals;
    if !str_rewrites.is_empty() {
        forward_str_literal_temps(body, &str_rewrites);
    }
}

fn rewrite_value(v: &mut Value, ctx: &mut SpliceCtx<'_>) -> bool {
    let mut changed = rewrite_str_literal_assign(v, ctx);
    if v.get("kind").is_some() && v.get("ty").is_some() {
        return changed | rewrite_place(v, ctx);
    }
    match v {
        Value::Array(arr) => {
            for item in arr {
                changed |= rewrite_value(item, ctx);
            }
            changed
        }
        Value::Object(map) => {
            for item in map.values_mut() {
                changed |= rewrite_value(item, ctx);
            }
            changed
        }
        _ => changed,
    }
}

/// Rewrite `_n = &Global(str-literal)` to `_n = const "..."`.
fn rewrite_str_literal_assign(v: &mut Value, ctx: &mut SpliceCtx<'_>) -> bool {
    let Some(arr) = v.get_mut("Assign").and_then(Value::as_array_mut) else {
        return false;
    };
    if arr.len() != 2 {
        return false;
    }
    let dest_ty = arr[0].get("ty").cloned().unwrap_or(Value::Null);
    let Some(rf) = arr[1].get("Ref") else {
        return false;
    };
    if rf.get("kind").and_then(Value::as_str) != Some("Shared") {
        return false;
    }
    let Some(id) = rf
        .get("place")
        .and_then(|p| p.get("kind"))
        .and_then(|k| k.get("Global"))
        .and_then(|g| g.get("id"))
        .and_then(Value::as_u64)
    else {
        return false;
    };
    let (const_id, kind) = match ctx.table.get(id as usize).and_then(Option::as_ref) {
        Some(PromotedRead::StrLiteral { const_id, kind }) => (*const_id, kind.clone()),
        _ => return false,
    };
    let const_operand = serde_json::json!({
        "Const": {"Value": [const_id, [kind, dest_ty]]}
    });
    if let Some(n) = arr[0]
        .get("kind")
        .and_then(|k| k.get("Local"))
        .and_then(Value::as_u64)
    {
        ctx.str_rewrites.push((n, const_operand.clone()));
    }
    arr[1] = serde_json::json!({
        "Use": [const_operand, "Yes"]
    });
    true
}

/// Compact JSON spelling of a place local: `{"Local":N}`.
const LOCAL_KEY: &[u8] = b"\"Local\":";

#[derive(Clone, Copy, PartialEq, Eq)]
struct KindLoc {
    block: usize,
    /// `None` is the block terminator.
    stmt: Option<usize>,
}

struct StrTempCand<'a> {
    n: u64,
    const_operand: &'a Value,
    count: usize,
    loc0: Option<KindLoc>,
    loc1: Option<KindLoc>,
}

struct StrTempRemoval {
    block: usize,
    def_stmt: usize,
    local: u64,
}

/// Forward a once-used string-literal temporary into its `Move`/`Copy` use.
///
/// One raw-text count pass records every compact `{"Local":N}` in statement
/// and terminator kinds. A candidate `n` is forwarded only when that count is
/// exactly two, one mention is `_n = Use(Const)`, and the other is a
/// `Move`/`Copy` of `_n`. Only those two kinds are parsed. The defining
/// assign and the matching `StorageLive`/`StorageDead` statements are then
/// dropped; locals are not renumbered.
fn forward_str_literal_temps(body: &mut Unstructured, rewrites: &[(u64, Value)]) {
    let mut items: Vec<(u64, &Value)> = rewrites
        .iter()
        .filter(|(n, _)| *n > body.locals.arg_count)
        .map(|(n, op)| (*n, op))
        .collect();
    if items.is_empty() {
        return;
    }
    items.sort_by_key(|(n, _)| *n);

    let mut candidates: Vec<StrTempCand<'_>> = Vec::new();
    let mut i = 0;
    while i < items.len() {
        let n = items[i].0;
        let mut j = i + 1;
        while j < items.len() && items[j].0 == n {
            j += 1;
        }
        if j == i + 1 {
            candidates.push(StrTempCand {
                n,
                const_operand: items[i].1,
                count: 0,
                loc0: None,
                loc1: None,
            });
        }
        i = j;
    }
    if candidates.is_empty() {
        return;
    }

    for (bi, bb) in body.body().iter().enumerate() {
        for (si, st) in bb.statements.iter().enumerate() {
            record_raw_local_mentions(
                st.kind.get(),
                &mut candidates,
                KindLoc {
                    block: bi,
                    stmt: Some(si),
                },
            );
        }
        record_raw_local_mentions(
            bb.terminator.kind.get(),
            &mut candidates,
            KindLoc {
                block: bi,
                stmt: None,
            },
        );
    }

    let mut removals: Vec<StrTempRemoval> = Vec::new();
    for cand in &candidates {
        if cand.count != 2 {
            continue;
        }
        let (Some(loc0), Some(loc1)) = (cand.loc0, cand.loc1) else {
            continue;
        };
        let def = if loc0.stmt.is_some() && is_str_temp_defining_assign(kind_at(body, loc0), cand.n)
        {
            loc0
        } else if loc1.stmt.is_some() && is_str_temp_defining_assign(kind_at(body, loc1), cand.n) {
            loc1
        } else {
            continue;
        };
        let use_loc = if def == loc0 { loc1 } else { loc0 };
        if !replace_str_temp_use_at(body, use_loc, cand.n, cand.const_operand) {
            continue;
        }
        let Some(def_stmt) = def.stmt else {
            continue;
        };
        removals.push(StrTempRemoval {
            block: def.block,
            def_stmt,
            local: cand.n,
        });
    }
    if removals.is_empty() {
        return;
    }

    let mut def_locs: Vec<(usize, usize)> =
        removals.iter().map(|r| (r.block, r.def_stmt)).collect();
    def_locs.sort_unstable();
    let mut removed_locals: Vec<u64> = removals.iter().map(|r| r.local).collect();
    removed_locals.sort_unstable();
    removed_locals.dedup();

    for (bi, bb) in body.body_mut().iter_mut().enumerate() {
        let mut i = 0;
        bb.statements.retain(|st| {
            let raw = st.kind.get();
            let remove = def_locs.binary_search(&(bi, i)).is_ok()
                || storage_stmt_local_id(raw)
                    .is_some_and(|n| removed_locals.binary_search(&n).is_ok());
            i += 1;
            !remove
        });
    }
}

fn storage_stmt_local_id(raw: &str) -> Option<u64> {
    if !raw.as_bytes().starts_with(b"{\"Storage") {
        return None;
    }
    let rest = raw
        .strip_prefix(r#"{"StorageLive":"#)
        .or_else(|| raw.strip_prefix(r#"{"StorageDead":"#))?;
    let digits = rest.strip_suffix('}')?;
    if digits.is_empty() || (digits.len() > 1 && digits.starts_with('0')) {
        return None;
    }
    if !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse::<u64>().ok()
}

fn record_raw_local_mentions(kind: &str, candidates: &mut [StrTempCand<'_>], loc: KindLoc) {
    let bytes = kind.as_bytes();
    for pos in memchr::memmem::find_iter(bytes, LOCAL_KEY) {
        let Some(n) = local_id_at(bytes, pos + LOCAL_KEY.len()) else {
            continue;
        };
        let Ok(idx) = candidates.binary_search_by_key(&n, |c| c.n) else {
            continue;
        };
        let cand = &mut candidates[idx];
        if cand.count == 0 {
            cand.loc0 = Some(loc);
        } else if cand.count == 1 {
            cand.loc1 = Some(loc);
        }
        cand.count += 1;
    }
}

fn local_id_at(bytes: &[u8], mut i: usize) -> Option<u64> {
    if i >= bytes.len() || !bytes[i].is_ascii_digit() {
        return None;
    }
    let mut n: u64 = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        n = n.checked_mul(10)?.checked_add(u64::from(bytes[i] - b'0'))?;
        i += 1;
    }
    if i < bytes.len() && bytes[i] == b'}' {
        Some(n)
    } else {
        None
    }
}

fn kind_at(body: &Unstructured, loc: KindLoc) -> &Value {
    match loc.stmt {
        Some(i) => body.body()[loc.block].statements[i].kind_value(),
        None => body.body()[loc.block].terminator.kind_value(),
    }
}

fn is_str_temp_defining_assign(kind: &Value, n: u64) -> bool {
    let Some(arr) = kind.get("Assign").and_then(Value::as_array) else {
        return false;
    };
    if arr.len() != 2 || !place_is_unprojected_local(&arr[0], n) {
        return false;
    }
    arr[1]
        .get("Use")
        .and_then(Value::as_array)
        .and_then(|use_arr| use_arr.first())
        .and_then(|op| op.get("Const"))
        .is_some()
}

fn replace_str_temp_use_at(
    body: &mut Unstructured,
    loc: KindLoc,
    n: u64,
    const_operand: &Value,
) -> bool {
    match loc.stmt {
        Some(i) => {
            let stmt = &mut body.body_mut()[loc.block].statements[i];
            let mut kind = stmt.kind_value().clone();
            if !replace_move_or_copy_operand(&mut kind, n, const_operand) {
                return false;
            }
            stmt.set_kind(kind);
            true
        }
        None => {
            let bb = &mut body.body_mut()[loc.block];
            let mut kind = bb.terminator.kind_value().clone();
            if !replace_move_or_copy_operand(&mut kind, n, const_operand) {
                return false;
            }
            bb.set_terminator_kind(kind);
            true
        }
    }
}

fn place_is_unprojected_local(place: &Value, n: u64) -> bool {
    let Some(Value::Object(kind)) = place.get("kind") else {
        return false;
    };
    kind.len() == 1 && kind.get("Local").and_then(Value::as_u64) == Some(n)
}

/// Replace `Move(p)`, `Read(p)` or `Copy([p, trait_ref])` of Local(n) with
/// `const_operand`. True if one was found.
fn replace_move_or_copy_operand(v: &mut Value, n: u64, const_operand: &Value) -> bool {
    let is_use = operand_json_place(v).is_some_and(|place| place_is_unprojected_local(place, n));
    if is_use {
        *v = const_operand.clone();
        return true;
    }
    match v {
        Value::Array(arr) => {
            let mut changed = false;
            for item in arr {
                changed |= replace_move_or_copy_operand(item, n, const_operand);
            }
            changed
        }
        Value::Object(map) => {
            let mut changed = false;
            for item in map.values_mut() {
                changed |= replace_move_or_copy_operand(item, n, const_operand);
            }
            changed
        }
        _ => false,
    }
}

fn rewrite_place(place: &mut Value, ctx: &mut SpliceCtx<'_>) -> bool {
    if ctx.str_only {
        return false;
    }
    let global_id = place
        .get("kind")
        .and_then(|k| k.get("Global"))
        .and_then(|g| g.get("id"))
        .and_then(Value::as_u64);
    if let Some(id) = global_id {
        let Some(PromotedRead::Init(init)) = ctx.table.get(id as usize).and_then(Option::as_ref)
        else {
            return false;
        };
        let ty = place.get("ty").cloned().unwrap_or(Value::Null);
        let t = materialize(init, ty, ctx);
        if let Some(obj) = place.as_object_mut() {
            obj.insert("kind".into(), serde_json::json!({"Local": t}));
        }
        return true;
    }
    let mut changed = false;
    if let Some(proj) = place
        .get_mut("kind")
        .and_then(|k| k.get_mut("Projection"))
        .and_then(Value::as_array_mut)
    {
        if let Some(inner) = proj.get_mut(0) {
            changed |= rewrite_place(inner, ctx);
        }
        if let Some(elem) = proj.get_mut(1) {
            changed |= rewrite_value(elem, ctx);
        }
    }
    changed
}

fn materialize(init: &PromotedInit, use_ty: Value, ctx: &mut SpliceCtx<'_>) -> u64 {
    let max_idx = init.locals.iter().map(|loc| loc.index).max().unwrap_or(0);
    let mut remap = vec![None; max_idx as usize + 1];
    for loc in &init.locals {
        let new_idx = ctx.locals.locals.len() as u64;
        if (loc.index as usize) < remap.len() {
            remap[loc.index as usize] = Some(new_idx);
        }
        let mut new_loc = loc.clone();
        new_loc.index = new_idx;
        new_loc.name = None;
        ctx.locals.locals.push(new_loc);
    }
    let t = ctx.locals.locals.len() as u64;
    remap[0] = Some(t);
    let ty = serde_json::from_value(use_ty.clone()).unwrap_or(TyRef::Other(use_ty.clone().into()));
    ctx.locals.locals.push(Local {
        index: t,
        name: None,
        span: ctx.span.clone(),
        ty,
    });
    for kind in &init.statements {
        let mut kind = kind.clone();
        remap_local_indices(&mut kind, &remap);
        ctx.inserts
            .push(Statement::from_kind(kind, ctx.span.clone()));
    }
    let mut rv = init.ret_rvalue.clone();
    remap_local_indices(&mut rv, &remap);
    let assign = serde_json::json!({
        "Assign": [
            {"kind": {"Local": t}, "ty": use_ty},
            rv
        ]
    });
    ctx.inserts
        .push(Statement::from_kind(assign, ctx.span.clone()));
    t
}

/// Remap `{"Local": n}` place kinds and `StorageLive` / `StorageDead`
/// payloads. Other integers (global ids, type ids, …) stay as they are.
fn remap_local_indices(v: &mut Value, remap: &[Option<u64>]) {
    match v {
        Value::Object(map) => {
            if map.len() == 1 {
                for key in ["Local", "StorageLive", "StorageDead"] {
                    if let Some(old) = map.get(key).and_then(Value::as_u64)
                        && let Some(new) = remap.get(old as usize).copied().flatten()
                    {
                        map.insert(key.to_string(), Value::from(new));
                        return;
                    }
                }
            }
            for val in map.values_mut() {
                remap_local_indices(val, remap);
            }
        }
        Value::Array(arr) => {
            for val in arr {
                remap_local_indices(val, remap);
            }
        }
        _ => {}
    }
}

fn kept_block_normal_successor_is_cleanup(blocks: &[BasicBlock]) -> bool {
    blocks.iter().any(|bb| {
        !bb.is_cleanup && term_normal_successor_is_cleanup(bb.terminator.kind_value(), blocks)
    })
}

fn is_cleanup_index(blocks: &[BasicBlock], idx: u64) -> bool {
    blocks.get(idx as usize).is_some_and(|bb| bb.is_cleanup)
}

fn term_normal_successor_is_cleanup(kind: &Value, blocks: &[BasicBlock]) -> bool {
    let Some(obj) = kind.as_object() else {
        return false;
    };
    if let Some(goto) = obj.get("Goto") {
        return goto
            .get("target")
            .and_then(Value::as_u64)
            .is_some_and(|idx| is_cleanup_index(blocks, idx));
    }
    if let Some(payload) = obj
        .get("Call")
        .or_else(|| obj.get("Drop"))
        .or_else(|| obj.get("Assert"))
    {
        return payload
            .get("target")
            .and_then(Value::as_u64)
            .is_some_and(|idx| is_cleanup_index(blocks, idx));
    }
    if let Some(switch) = obj.get("Switch") {
        return switch_normal_successor_is_cleanup(switch, blocks);
    }
    false
}

fn switch_normal_successor_is_cleanup(switch: &Value, blocks: &[BasicBlock]) -> bool {
    if let Some(branches) = switch.get("branches").and_then(Value::as_array)
        && branches
            .iter()
            .any(|v| v.as_u64().is_some_and(|idx| is_cleanup_index(blocks, idx)))
    {
        return true;
    }
    let Some(targets) = switch.get("targets") else {
        return false;
    };
    if let Some(if_arr) = targets.get("If").and_then(Value::as_array)
        && if_arr
            .iter()
            .any(|v| v.as_u64().is_some_and(|idx| is_cleanup_index(blocks, idx)))
    {
        return true;
    }
    let Some(swint) = targets.get("SwitchInt").and_then(Value::as_array) else {
        return false;
    };
    if let Some(arms) = swint.get(1).and_then(Value::as_array)
        && arms.iter().any(|arm| {
            arm.as_array()
                .and_then(|pair| pair.get(1))
                .and_then(Value::as_u64)
                .is_some_and(|idx| is_cleanup_index(blocks, idx))
        })
    {
        return true;
    }
    swint
        .get(2)
        .and_then(Value::as_u64)
        .is_some_and(|idx| is_cleanup_index(blocks, idx))
}

fn remap_block_index(old: u64, old_to_new: &[Option<u64>], resume: u64) -> u64 {
    old_to_new
        .get(old as usize)
        .copied()
        .flatten()
        .unwrap_or(resume)
}

fn remap_u64_slot(slot: &mut Value, old_to_new: &[Option<u64>], resume: u64) {
    let Some(old) = slot.as_u64() else {
        return;
    };
    *slot = Value::from(remap_block_index(old, old_to_new, resume));
}

fn raw_term_kind_is_targetless(raw: &str) -> bool {
    matches!(
        raw_variant_name(raw),
        Some("Return" | "UnwindResume" | "UnwindTerminate" | "Abort" | "UndefinedBehavior")
    )
}

/// Scan block-index slots of a raw terminator JSON without allocating a `serde_json::Value` tree.
/// Returns `false` when the JSON shape is outside what `for_each_term_kind_block_index` handles
/// (for example a non-u64 slot or unusual payload), so the caller can fall back to `Value`.
fn visit_raw_term_kind_block_indices(raw: &str, mut f: impl FnMut(u64)) -> bool {
    struct RootVisitor<'a, F>(&'a mut F);

    impl<'de, F: FnMut(u64)> serde::de::Visitor<'de> for RootVisitor<'_, F> {
        type Value = ();

        fn expecting(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            fmt.write_str("terminator kind")
        }

        fn visit_str<E>(self, _v: &str) -> Result<(), E> {
            Ok(())
        }

        fn visit_map<M>(self, mut map: M) -> Result<(), M::Error>
        where
            M: serde::de::MapAccess<'de>,
        {
            while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                match key.as_ref() {
                    "Goto" => {
                        map.next_value_seed(GotoSeed(self.0))?;
                    }
                    "Call" | "Drop" | "Assert" | "Panic" => {
                        map.next_value_seed(EdgePairSeed(self.0))?;
                    }
                    "Switch" => {
                        map.next_value_seed(SwitchSeed(self.0))?;
                    }
                    _ => {
                        map.next_value::<serde::de::IgnoredAny>()?;
                    }
                }
            }
            Ok(())
        }
    }

    struct GotoSeed<'a, F>(&'a mut F);
    impl<'de, F: FnMut(u64)> serde::de::DeserializeSeed<'de> for GotoSeed<'_, F> {
        type Value = ();
        fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
            d.deserialize_map(self)
        }
    }
    impl<'de, F: FnMut(u64)> serde::de::Visitor<'de> for GotoSeed<'_, F> {
        type Value = ();
        fn expecting(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            fmt.write_str("Goto payload")
        }
        fn visit_map<M: serde::de::MapAccess<'de>>(self, mut map: M) -> Result<(), M::Error> {
            while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                if key == "target" {
                    let target = map.next_value::<u64>()?;
                    (self.0)(target);
                } else {
                    map.next_value::<serde::de::IgnoredAny>()?;
                }
            }
            Ok(())
        }
    }

    struct EdgePairSeed<'a, F>(&'a mut F);
    impl<'de, F: FnMut(u64)> serde::de::DeserializeSeed<'de> for EdgePairSeed<'_, F> {
        type Value = ();
        fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
            d.deserialize_map(self)
        }
    }
    impl<'de, F: FnMut(u64)> serde::de::Visitor<'de> for EdgePairSeed<'_, F> {
        type Value = ();
        fn expecting(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            fmt.write_str("Call/Drop/Assert/Panic payload")
        }
        fn visit_map<M: serde::de::MapAccess<'de>>(self, mut map: M) -> Result<(), M::Error> {
            while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                match key.as_ref() {
                    "target" | "on_unwind" => {
                        if let Some(idx) = map.next_value::<Option<u64>>()? {
                            (self.0)(idx);
                        }
                    }
                    _ => {
                        map.next_value::<serde::de::IgnoredAny>()?;
                    }
                }
            }
            Ok(())
        }
    }

    struct U64SeqSeed<'a, F>(&'a mut F);
    impl<'de, F: FnMut(u64)> serde::de::DeserializeSeed<'de> for U64SeqSeed<'_, F> {
        type Value = ();
        fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
            d.deserialize_seq(self)
        }
    }
    impl<'de, F: FnMut(u64)> serde::de::Visitor<'de> for U64SeqSeed<'_, F> {
        type Value = ();
        fn expecting(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            fmt.write_str("block-index sequence")
        }
        fn visit_seq<S: serde::de::SeqAccess<'de>>(self, mut seq: S) -> Result<(), S::Error> {
            while let Some(idx) = seq.next_element::<u64>()? {
                (self.0)(idx);
            }
            Ok(())
        }
    }

    struct SwitchSeed<'a, F>(&'a mut F);
    impl<'de, F: FnMut(u64)> serde::de::DeserializeSeed<'de> for SwitchSeed<'_, F> {
        type Value = ();
        fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
            d.deserialize_map(self)
        }
    }
    impl<'de, F: FnMut(u64)> serde::de::Visitor<'de> for SwitchSeed<'_, F> {
        type Value = ();
        fn expecting(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            fmt.write_str("Switch payload")
        }
        fn visit_map<M: serde::de::MapAccess<'de>>(self, mut map: M) -> Result<(), M::Error> {
            while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                match key.as_ref() {
                    "branches" => {
                        map.next_value_seed(U64SeqSeed(self.0))?;
                    }
                    "targets" => {
                        map.next_value_seed(SwitchTargetsSeed(self.0))?;
                    }
                    _ => {
                        map.next_value::<serde::de::IgnoredAny>()?;
                    }
                }
            }
            Ok(())
        }
    }

    struct SwitchTargetsSeed<'a, F>(&'a mut F);
    impl<'de, F: FnMut(u64)> serde::de::DeserializeSeed<'de> for SwitchTargetsSeed<'_, F> {
        type Value = ();
        fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
            d.deserialize_map(self)
        }
    }
    impl<'de, F: FnMut(u64)> serde::de::Visitor<'de> for SwitchTargetsSeed<'_, F> {
        type Value = ();
        fn expecting(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            fmt.write_str("Switch targets")
        }
        fn visit_map<M: serde::de::MapAccess<'de>>(self, mut map: M) -> Result<(), M::Error> {
            while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                match key.as_ref() {
                    "If" => {
                        map.next_value_seed(U64SeqSeed(self.0))?;
                    }
                    "SwitchInt" => {
                        map.next_value_seed(SwitchIntSeed(self.0))?;
                    }
                    _ => {
                        map.next_value::<serde::de::IgnoredAny>()?;
                    }
                }
            }
            Ok(())
        }
    }

    struct SwitchIntSeed<'a, F>(&'a mut F);
    impl<'de, F: FnMut(u64)> serde::de::DeserializeSeed<'de> for SwitchIntSeed<'_, F> {
        type Value = ();
        fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
            d.deserialize_seq(self)
        }
    }
    impl<'de, F: FnMut(u64)> serde::de::Visitor<'de> for SwitchIntSeed<'_, F> {
        type Value = ();
        fn expecting(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            fmt.write_str("SwitchInt tuple")
        }
        fn visit_seq<S: serde::de::SeqAccess<'de>>(self, mut seq: S) -> Result<(), S::Error> {
            if seq.next_element::<serde::de::IgnoredAny>()?.is_none() {
                return Ok(());
            }
            if seq.next_element_seed(SwitchArmsSeed(self.0))?.is_none() {
                return Ok(());
            }
            if let Some(default) = seq.next_element::<u64>()? {
                (self.0)(default);
            }
            while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
            Ok(())
        }
    }

    struct SwitchArmsSeed<'a, F>(&'a mut F);
    impl<'de, F: FnMut(u64)> serde::de::DeserializeSeed<'de> for SwitchArmsSeed<'_, F> {
        type Value = ();
        fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
            d.deserialize_seq(self)
        }
    }
    impl<'de, F: FnMut(u64)> serde::de::Visitor<'de> for SwitchArmsSeed<'_, F> {
        type Value = ();
        fn expecting(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            fmt.write_str("SwitchInt arms")
        }
        fn visit_seq<S: serde::de::SeqAccess<'de>>(self, mut seq: S) -> Result<(), S::Error> {
            while seq.next_element_seed(SwitchArmPairSeed(self.0))?.is_some() {}
            Ok(())
        }
    }

    struct SwitchArmPairSeed<'a, F>(&'a mut F);
    impl<'de, F: FnMut(u64)> serde::de::DeserializeSeed<'de> for SwitchArmPairSeed<'_, F> {
        type Value = ();
        fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
            d.deserialize_seq(self)
        }
    }
    impl<'de, F: FnMut(u64)> serde::de::Visitor<'de> for SwitchArmPairSeed<'_, F> {
        type Value = ();
        fn expecting(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            fmt.write_str("SwitchInt arm pair")
        }
        fn visit_seq<S: serde::de::SeqAccess<'de>>(self, mut seq: S) -> Result<(), S::Error> {
            if seq.next_element::<serde::de::IgnoredAny>()?.is_none() {
                return Ok(());
            }
            if let Some(target) = seq.next_element::<u64>()? {
                (self.0)(target);
            }
            while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
            Ok(())
        }
    }

    struct RootSeed<'a, F>(&'a mut F);
    impl<'de, F: FnMut(u64)> serde::de::DeserializeSeed<'de> for RootSeed<'_, F> {
        type Value = ();
        fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
            d.deserialize_any(RootVisitor(self.0))
        }
    }

    let mut de = serde_json::Deserializer::from_str(raw);
    serde::de::DeserializeSeed::deserialize(RootSeed(&mut f), &mut de).is_ok() && de.end().is_ok()
}

/// Rewrite block-index slots of a raw terminator JSON while copying all opaque
/// fields verbatim via `&RawValue` (preserving key order and avoiding a
/// `serde_json::Value` tree). Returns `None` if an unexpected shape requires
/// falling back to `Value` + `for_each_term_kind_block_index`.
fn remap_raw_term_kind_block_indices(
    raw: &str,
    old_to_new: &[Option<u64>],
    resume: u64,
) -> Option<(String, bool)> {
    use std::fmt::Write as _;

    struct RemapState<'a> {
        old_to_new: &'a [Option<u64>],
        resume: u64,
        out: String,
        changed: bool,
    }

    impl RemapState<'_> {
        fn push_key(&mut self, first: &mut bool, key: &str) {
            if !*first {
                self.out.push(',');
            }
            *first = false;
            if key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                self.out.push('"');
                self.out.push_str(key);
                self.out.push('"');
            } else {
                self.out
                    .push_str(&serde_json::to_string(key).expect("string key serializes"));
            }
            self.out.push(':');
        }

        fn push_remapped_u64(&mut self, old: u64) {
            let new = remap_block_index(old, self.old_to_new, self.resume);
            if new != old {
                self.changed = true;
            }
            let _ = write!(&mut self.out, "{new}");
        }
    }

    struct RootRemapSeed<'a, 'b>(&'a mut RemapState<'b>);
    impl<'de> serde::de::DeserializeSeed<'de> for RootRemapSeed<'_, '_> {
        type Value = ();
        fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
            d.deserialize_map(self)
        }
    }
    impl<'de> serde::de::Visitor<'de> for RootRemapSeed<'_, '_> {
        type Value = ();
        fn expecting(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            fmt.write_str("terminator kind object")
        }
        fn visit_map<M: serde::de::MapAccess<'de>>(self, mut map: M) -> Result<(), M::Error> {
            self.0.out.push('{');
            let mut first = true;
            while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                self.0.push_key(&mut first, &key);
                match key.as_ref() {
                    "Goto" => map.next_value_seed(GotoRemapSeed(self.0))?,
                    "Call" | "Drop" | "Assert" | "Panic" => {
                        map.next_value_seed(EdgePairRemapSeed(self.0))?
                    }
                    "Switch" => map.next_value_seed(SwitchRemapSeed(self.0))?,
                    _ => {
                        let raw_val = map.next_value::<&'de RawValue>()?;
                        self.0.out.push_str(raw_val.get());
                    }
                }
            }
            self.0.out.push('}');
            Ok(())
        }
    }

    struct GotoRemapSeed<'a, 'b>(&'a mut RemapState<'b>);
    impl<'de> serde::de::DeserializeSeed<'de> for GotoRemapSeed<'_, '_> {
        type Value = ();
        fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
            d.deserialize_map(self)
        }
    }
    impl<'de> serde::de::Visitor<'de> for GotoRemapSeed<'_, '_> {
        type Value = ();
        fn expecting(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            fmt.write_str("Goto payload")
        }
        fn visit_map<M: serde::de::MapAccess<'de>>(self, mut map: M) -> Result<(), M::Error> {
            self.0.out.push('{');
            let mut first = true;
            while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                self.0.push_key(&mut first, &key);
                if key == "target" {
                    let old = map.next_value::<u64>()?;
                    self.0.push_remapped_u64(old);
                } else {
                    let raw_val = map.next_value::<&'de RawValue>()?;
                    self.0.out.push_str(raw_val.get());
                }
            }
            self.0.out.push('}');
            Ok(())
        }
    }

    struct EdgePairRemapSeed<'a, 'b>(&'a mut RemapState<'b>);
    impl<'de> serde::de::DeserializeSeed<'de> for EdgePairRemapSeed<'_, '_> {
        type Value = ();
        fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
            d.deserialize_map(self)
        }
    }
    impl<'de> serde::de::Visitor<'de> for EdgePairRemapSeed<'_, '_> {
        type Value = ();
        fn expecting(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            fmt.write_str("Call/Drop/Assert/Panic payload")
        }
        fn visit_map<M: serde::de::MapAccess<'de>>(self, mut map: M) -> Result<(), M::Error> {
            self.0.out.push('{');
            let mut first = true;
            while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                self.0.push_key(&mut first, &key);
                match key.as_ref() {
                    "target" | "on_unwind" => match map.next_value::<Option<u64>>()? {
                        Some(old) => self.0.push_remapped_u64(old),
                        None => self.0.out.push_str("null"),
                    },
                    _ => {
                        let raw_val = map.next_value::<&'de RawValue>()?;
                        self.0.out.push_str(raw_val.get());
                    }
                }
            }
            self.0.out.push('}');
            Ok(())
        }
    }

    struct U64SeqRemapSeed<'a, 'b>(&'a mut RemapState<'b>);
    impl<'de> serde::de::DeserializeSeed<'de> for U64SeqRemapSeed<'_, '_> {
        type Value = ();
        fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
            d.deserialize_seq(self)
        }
    }
    impl<'de> serde::de::Visitor<'de> for U64SeqRemapSeed<'_, '_> {
        type Value = ();
        fn expecting(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            fmt.write_str("block-index sequence")
        }
        fn visit_seq<S: serde::de::SeqAccess<'de>>(self, mut seq: S) -> Result<(), S::Error> {
            self.0.out.push('[');
            let mut first = true;
            while let Some(old) = seq.next_element::<u64>()? {
                if !first {
                    self.0.out.push(',');
                }
                first = false;
                self.0.push_remapped_u64(old);
            }
            self.0.out.push(']');
            Ok(())
        }
    }

    struct SwitchRemapSeed<'a, 'b>(&'a mut RemapState<'b>);
    impl<'de> serde::de::DeserializeSeed<'de> for SwitchRemapSeed<'_, '_> {
        type Value = ();
        fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
            d.deserialize_map(self)
        }
    }
    impl<'de> serde::de::Visitor<'de> for SwitchRemapSeed<'_, '_> {
        type Value = ();
        fn expecting(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            fmt.write_str("Switch payload")
        }
        fn visit_map<M: serde::de::MapAccess<'de>>(self, mut map: M) -> Result<(), M::Error> {
            self.0.out.push('{');
            let mut first = true;
            while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                self.0.push_key(&mut first, &key);
                match key.as_ref() {
                    "branches" => map.next_value_seed(U64SeqRemapSeed(self.0))?,
                    "targets" => map.next_value_seed(SwitchTargetsRemapSeed(self.0))?,
                    _ => {
                        let raw_val = map.next_value::<&'de RawValue>()?;
                        self.0.out.push_str(raw_val.get());
                    }
                }
            }
            self.0.out.push('}');
            Ok(())
        }
    }

    struct SwitchTargetsRemapSeed<'a, 'b>(&'a mut RemapState<'b>);
    impl<'de> serde::de::DeserializeSeed<'de> for SwitchTargetsRemapSeed<'_, '_> {
        type Value = ();
        fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
            d.deserialize_map(self)
        }
    }
    impl<'de> serde::de::Visitor<'de> for SwitchTargetsRemapSeed<'_, '_> {
        type Value = ();
        fn expecting(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            fmt.write_str("Switch targets")
        }
        fn visit_map<M: serde::de::MapAccess<'de>>(self, mut map: M) -> Result<(), M::Error> {
            self.0.out.push('{');
            let mut first = true;
            while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                self.0.push_key(&mut first, &key);
                match key.as_ref() {
                    "If" => map.next_value_seed(U64SeqRemapSeed(self.0))?,
                    "SwitchInt" => map.next_value_seed(SwitchIntRemapSeed(self.0))?,
                    _ => {
                        let raw_val = map.next_value::<&'de RawValue>()?;
                        self.0.out.push_str(raw_val.get());
                    }
                }
            }
            self.0.out.push('}');
            Ok(())
        }
    }

    struct SwitchIntRemapSeed<'a, 'b>(&'a mut RemapState<'b>);
    impl<'de> serde::de::DeserializeSeed<'de> for SwitchIntRemapSeed<'_, '_> {
        type Value = ();
        fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
            d.deserialize_seq(self)
        }
    }
    impl<'de> serde::de::Visitor<'de> for SwitchIntRemapSeed<'_, '_> {
        type Value = ();
        fn expecting(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            fmt.write_str("SwitchInt tuple")
        }
        fn visit_seq<S: serde::de::SeqAccess<'de>>(self, mut seq: S) -> Result<(), S::Error> {
            self.0.out.push('[');
            let Some(ty_raw) = seq.next_element::<&'de RawValue>()? else {
                self.0.out.push(']');
                return Ok(());
            };
            self.0.out.push_str(ty_raw.get());
            if seq.next_element_seed(CommaArmsRemapSeed(self.0))?.is_some() {
                if let Some(default) = seq.next_element::<u64>()? {
                    self.0.out.push(',');
                    self.0.push_remapped_u64(default);
                }
                while let Some(extra) = seq.next_element::<&'de RawValue>()? {
                    self.0.out.push(',');
                    self.0.out.push_str(extra.get());
                }
            }
            self.0.out.push(']');
            Ok(())
        }
    }

    struct CommaArmsRemapSeed<'a, 'b>(&'a mut RemapState<'b>);
    impl<'de> serde::de::DeserializeSeed<'de> for CommaArmsRemapSeed<'_, '_> {
        type Value = ();
        fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
            self.0.out.push(',');
            d.deserialize_seq(self)
        }
    }
    impl<'de> serde::de::Visitor<'de> for CommaArmsRemapSeed<'_, '_> {
        type Value = ();
        fn expecting(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            fmt.write_str("SwitchInt arms")
        }
        fn visit_seq<S: serde::de::SeqAccess<'de>>(self, mut seq: S) -> Result<(), S::Error> {
            self.0.out.push('[');
            let mut first = true;
            while seq
                .next_element_seed(SwitchArmPairRemapSeed {
                    state: self.0,
                    first: &mut first,
                })?
                .is_some()
            {}
            self.0.out.push(']');
            Ok(())
        }
    }

    struct SwitchArmPairRemapSeed<'a, 'b, 'c> {
        state: &'a mut RemapState<'b>,
        first: &'c mut bool,
    }
    impl<'de> serde::de::DeserializeSeed<'de> for SwitchArmPairRemapSeed<'_, '_, '_> {
        type Value = ();
        fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
            if !*self.first {
                self.state.out.push(',');
            }
            *self.first = false;
            d.deserialize_seq(self)
        }
    }
    impl<'de> serde::de::Visitor<'de> for SwitchArmPairRemapSeed<'_, '_, '_> {
        type Value = ();
        fn expecting(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            fmt.write_str("SwitchInt arm pair")
        }
        fn visit_seq<S: serde::de::SeqAccess<'de>>(self, mut seq: S) -> Result<(), S::Error> {
            self.state.out.push('[');
            if let Some(val_raw) = seq.next_element::<&'de RawValue>()? {
                self.state.out.push_str(val_raw.get());
                if let Some(target) = seq.next_element::<u64>()? {
                    self.state.out.push(',');
                    self.state.push_remapped_u64(target);
                }
                while let Some(extra) = seq.next_element::<&'de RawValue>()? {
                    self.state.out.push(',');
                    self.state.out.push_str(extra.get());
                }
            }
            self.state.out.push(']');
            Ok(())
        }
    }

    let mut state = RemapState {
        old_to_new,
        resume,
        out: String::with_capacity(raw.len()),
        changed: false,
    };
    let mut de = serde_json::Deserializer::from_str(raw);
    serde::de::DeserializeSeed::deserialize(RootRemapSeed(&mut state), &mut de).ok()?;
    de.end().ok()?;
    Some((state.out, state.changed))
}

fn for_each_term_kind_block_index(kind: &mut Value, f: &mut impl FnMut(&mut Value)) {
    let Some(obj) = kind.as_object_mut() else {
        return;
    };
    if let Some(goto) = obj.get_mut("Goto") {
        if let Some(slot) = goto.get_mut("target") {
            f(slot);
        }
        return;
    }
    for key in ["Call", "Drop", "Assert", "Panic"] {
        if let Some(payload) = obj.get_mut(key) {
            if let Some(slot) = payload.get_mut("target") {
                f(slot);
            }
            if let Some(slot) = payload.get_mut("on_unwind") {
                f(slot);
            }
            return;
        }
    }
    if let Some(switch) = obj.get_mut("Switch") {
        if let Some(branches) = switch.get_mut("branches") {
            if let Some(arr) = branches.as_array_mut() {
                for slot in arr {
                    f(slot);
                }
            }
        }
        let Some(targets) = switch.get_mut("targets") else {
            return;
        };
        if let Some(if_arr) = targets.get_mut("If") {
            if let Some(arr) = if_arr.as_array_mut() {
                for slot in arr {
                    f(slot);
                }
            }
        }
        let Some(swint) = targets.get_mut("SwitchInt").and_then(Value::as_array_mut) else {
            return;
        };
        if let Some(arms) = swint.get_mut(1).and_then(Value::as_array_mut) {
            for arm in arms {
                if let Some(slot) = arm.as_array_mut().and_then(|pair| pair.get_mut(1)) {
                    f(slot);
                }
            }
        }
        if let Some(default) = swint.get_mut(2) {
            f(default);
        }
    }
}

fn remap_term_kind_block_indices(kind: &mut Value, old_to_new: &[Option<u64>], resume: u64) {
    for_each_term_kind_block_index(kind, &mut |slot| remap_u64_slot(slot, old_to_new, resume));
}

/// A block's terminator, carrying its own span the way a [`Statement`]
/// does.  A call is a terminator rather than a statement, so the block's
/// last statement stands on a different line -- usually one that runs
/// after the call rather than at it.
#[derive(Debug, Deserialize)]
pub struct Terminator {
    /// Raw terminator-kind JSON text. Project to [`TermKind`] via
    /// [`BasicBlock::term`] so a parse error on a single terminator does
    /// not poison the whole function; [`Terminator::kind_value`] is the
    /// untyped tree.
    pub kind: Box<RawValue>,
    /// Optional for the same reason `kind` is projected rather than typed:
    /// a terminator missing its span costs the caller a fallback, and
    /// should not cost the body its parse. Charon writes one on every
    /// terminator, so this is `Some` for an artefact it produced.
    #[serde(default)]
    pub span: Option<SpanRef>,
    /// [`Terminator::kind_value`], parsed on first query.
    #[serde(skip)]
    value_cache: OnceLock<Box<Value>>,
}

impl Clone for Terminator {
    /// Copies the raw kind and span; the decoded-kind cache starts empty, as after a parse.
    fn clone(&self) -> Self {
        Terminator {
            kind: self.kind.clone(),
            span: self.span.clone(),
            value_cache: OnceLock::new(),
        }
    }
}

impl Terminator {
    /// The terminator kind as an untyped JSON tree, parsed on first query.
    pub fn kind_value(&self) -> &Value {
        self.value_cache.get_or_init(|| {
            Box::new(
                serde_json::from_str(self.kind.get()).expect("raw kind is a parsed JSON value"),
            )
        })
    }
}

#[derive(Debug, Deserialize)]
pub struct Statement {
    /// Raw statement-kind JSON text. [`Statement::stmt_kind`] parses the
    /// typed kind from it; [`Statement::kind_value`] is the untyped tree.
    pub kind: Box<RawValue>,
    pub span: SpanRef,
    /// First successful or failed projection of [`kind`](Self::kind).
    /// Later [`stmt_kind`](Self::stmt_kind) calls clone this value instead
    /// of parsing the raw JSON again.
    #[serde(skip)]
    stmt_cache: OnceLock<Box<Result<StmtKind, String>>>,
    /// [`Statement::kind_value`], parsed on first query.
    #[serde(skip)]
    value_cache: OnceLock<Box<Value>>,
}

impl Clone for Statement {
    /// Copies the raw kind and span; the decoded-kind caches start empty, as after a parse.
    fn clone(&self) -> Self {
        Statement {
            kind: self.kind.clone(),
            span: self.span.clone(),
            stmt_cache: OnceLock::new(),
            value_cache: OnceLock::new(),
        }
    }
}

impl Statement {
    /// A statement whose raw kind is `kind`, with the parsed tree cached.
    pub fn from_kind(kind: Value, span: SpanRef) -> Statement {
        Statement {
            kind: serde_json::value::to_raw_value(&kind).expect("a JSON value serializes"),
            span,
            stmt_cache: OnceLock::new(),
            value_cache: OnceLock::from(Box::new(kind)),
        }
    }

    /// The statement kind as an untyped JSON tree, parsed on first query.
    pub fn kind_value(&self) -> &Value {
        self.value_cache.get_or_init(|| {
            Box::new(
                serde_json::from_str(self.kind.get()).expect("raw kind is a parsed JSON value"),
            )
        })
    }

    /// Project to the typed [`StmtKind`] enum.
    ///
    /// The projection is stored on the statement. Every later call returns
    /// the same `Ok` value or the same `Err` string.
    pub fn stmt_kind(&self) -> Result<StmtKind, String> {
        self.stmt_cached().clone()
    }

    /// Borrow the cached [`stmt_kind`](Self::stmt_kind) projection.
    pub fn stmt_kind_ref(&self) -> Result<&StmtKind, &str> {
        match self.stmt_cached() {
            Ok(kind) => Ok(kind),
            Err(err) => Err(err.as_str()),
        }
    }

    fn stmt_cached(&self) -> &Result<StmtKind, String> {
        self.stmt_cache.get_or_init(|| {
            let kind = self.kind.get();
            Box::new(
                serde_json::from_str::<StmtKind>(kind)
                    .map_err(|e| format!("{e}; raw kind: {kind}")),
            )
        })
    }

    /// Replace the raw statement kind, forgetting the projection of the
    /// old one so the next [`stmt_kind`](Self::stmt_kind) reads the new kind.
    pub fn set_kind(&mut self, kind: Value) {
        self.kind = serde_json::value::to_raw_value(&kind).expect("a JSON value serializes");
        self.value_cache = OnceLock::from(Box::new(kind));
        self.stmt_cache = OnceLock::new();
    }
}

// Statements

#[derive(Debug, Clone, Deserialize)]
pub enum StmtKind {
    /// Local enters scope.
    StorageLive(u64),
    /// Local leaves scope.
    StorageDead(u64),
    /// `place := rvalue`
    Assign(Place, Rvalue),
    /// Borrow-checker fact. No runtime effect.
    Borrowck(JsonVal),
    /// `Assert { cond, expected, check_kind }` — inline assertion;
    /// failure terminator is the *terminator-level* `Assert` instead.
    Assert(AssertStmt),
    /// `let _ = place` style references (MIR `PlaceMention`).
    PlaceMention(Place),
    /// Anything else (e.g. `Deinit`, `SetDiscriminant`, …).
    #[serde(other)]
    Unknown,
}

impl StmtKind {
    /// The first part a `#[serde(other)]` arm absorbed, or the first type
    /// node of no known shape.
    fn shape_error(&self) -> Option<String> {
        match self {
            StmtKind::Unknown => Some("unknown statement tag".into()),
            StmtKind::Assign(place, rvalue) => place.shape_error().or_else(|| rvalue.shape_error()),
            StmtKind::Assert(assert) => assert.cond.shape_error(),
            StmtKind::PlaceMention(place) => place.shape_error(),
            StmtKind::StorageLive(_) | StmtKind::StorageDead(_) | StmtKind::Borrowck(_) => None,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct AssertStmt {
    pub cond: Operand,
    pub expected: bool,
    pub check_kind: JsonVal,
}

// Places, operands, rvalues

#[derive(Debug, Clone, Deserialize)]
pub struct Place {
    pub kind: PlaceKind,
    pub ty: TyRef,
}

#[derive(Debug, Clone, Deserialize)]
pub enum PlaceKind {
    Local(u64),
    Projection(Box<Place>, ProjectionElem),
    /// Reference to a static / const global item.
    /// `Global { generics, id }` — `id` indexes `global_decls`.
    Global {
        generics: JsonVal,
        id: u64,
    },
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum ProjectionElem {
    /// `"Deref"` and similar atom variants.
    Atom(String),
    Tagged(JsonVal),
}

impl ProjectionElem {
    pub fn label(&self) -> String {
        match self {
            ProjectionElem::Atom(s) => s.clone(),
            ProjectionElem::Tagged(v) => {
                if let Some(obj) = v.as_object()
                    && let Some(k) = obj.keys().next()
                {
                    return k.clone();
                }
                "?".into()
            }
        }
    }

    /// The `Field` payload of this projection element, if it is one.
    pub fn field_payload(&self) -> Option<&Value> {
        match self {
            ProjectionElem::Tagged(v) => v.as_object().and_then(|m| m.get("Field")),
            ProjectionElem::Atom(_) => None,
        }
    }
}

impl Place {
    fn shape_error(&self) -> Option<String> {
        let kind = match &self.kind {
            PlaceKind::Unknown => Some("unknown place tag".into()),
            PlaceKind::Projection(base, _) => base.shape_error(),
            PlaceKind::Local(_) | PlaceKind::Global { .. } => None,
        };
        kind.or_else(|| self.ty.shape_error())
    }

    /// Whether this place is a `Deref` projection.
    ///
    /// `front/mir.rs` records this as `FieldDescriptor::base_is_deref` on the
    /// inner of a field projection. `true` is `(*p).f`; `false` is a
    /// projection off a local aggregate (`local.f`).
    pub fn is_deref_projection(&self) -> bool {
        matches!(
            &self.kind,
            PlaceKind::Projection(_, ProjectionElem::Atom(s)) if s == "Deref"
        )
    }
}

#[derive(Debug, Clone, Deserialize)]
pub enum Rvalue {
    /// Second value is `WithRetag` (`"Yes"` / `"No"`).
    Use(Operand, JsonVal),
    /// `BinaryOp(op, lhs, rhs)`. `op` is a tagged variant — primitive
    /// ops are atom strings (`"Add"`, `"Eq"`, …), wrap/overflow forms
    /// are objects (`{"Shr": "Wrap"}`, `{"Add": "Wrap"}`).
    BinaryOp(JsonVal, Operand, Operand),
    UnaryOp(JsonVal, Operand),
    /// `Ref { place, kind, ptr_metadata }` — borrow / raw-ptr creation.
    Ref {
        place: Place,
        /// `"Shared" | "Mut" | "TwoPhaseMut" | …`
        kind: JsonVal,
        ptr_metadata: JsonVal,
    },
    /// `Aggregate(kind, operands)` — tuple / struct / enum-variant /
    /// array construction.
    Aggregate(JsonVal, Vec<Operand>),
    Discriminant(Place),
    /// `Cast(kind, operand, target_ty)`.
    Cast(JsonVal, Operand, TyRef),
    /// `Len(place)` for slice / array length.
    Len(Place),
    /// `[operand; count]`. `elem_is_copy` proves the element type is
    /// `Copy`; `elem_is_sized` is the optional `Sized` witness.
    Repeat {
        operand: Operand,
        count: JsonVal,
        elem_is_copy: JsonVal,
        elem_is_sized: JsonVal,
    },
    /// `ShallowInitBox(operand, target_ty)` — emitted by `Box::new_in`
    /// and friends to allocate the box and initialise its contents.
    ShallowInitBox(Operand, TyRef),
    /// `RawPtr { place, kind }` — raw-pointer construction (sibling of `Ref`).
    RawPtr {
        place: Place,
        kind: JsonVal,
        ptr_metadata: JsonVal,
    },
    /// `NullaryOp(op, type)` — `SizeOf(T)`, `AlignOf(T)`, etc.
    NullaryOp(JsonVal, TyRef),
    #[serde(other)]
    Unknown,
}

impl Rvalue {
    fn shape_error(&self) -> Option<String> {
        match self {
            Rvalue::Unknown => Some("unknown rvalue tag".into()),
            Rvalue::Use(operand, _)
            | Rvalue::UnaryOp(_, operand)
            | Rvalue::Repeat { operand, .. } => operand.shape_error(),
            Rvalue::Cast(_, operand, ty) | Rvalue::ShallowInitBox(operand, ty) => {
                operand.shape_error().or_else(|| ty.shape_error())
            }
            Rvalue::BinaryOp(_, lhs, rhs) => lhs.shape_error().or_else(|| rhs.shape_error()),
            Rvalue::Aggregate(_, operands) => operands.iter().find_map(Operand::shape_error),
            Rvalue::Ref { place, .. }
            | Rvalue::RawPtr { place, .. }
            | Rvalue::Discriminant(place)
            | Rvalue::Len(place) => place.shape_error(),
            Rvalue::NullaryOp(_, ty) => ty.shape_error(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(from = "RawOperand")]
pub enum Operand {
    Copy(Place),
    Move(Place),
    Const(JsonVal),
}

impl Operand {
    fn shape_error(&self) -> Option<String> {
        match self {
            Operand::Copy(place) | Operand::Move(place) => place.shape_error(),
            Operand::Const(_) => None,
        }
    }
}

/// The place an operand JSON value reads: `Move(p)`, `Read(p)` or
/// `Copy([p, trait_ref])`. `None` for a `Const` or a non-operand value.
pub fn operand_json_place(v: &Value) -> Option<&Value> {
    let map = v.as_object()?;
    if map.len() != 1 {
        return None;
    }
    map.get("Move").or_else(|| map.get("Read")).or_else(|| {
        map.get("Copy")
            .and_then(|c| c.as_array())
            .and_then(|a| a.first())
    })
}

/// Charon's `Operand`. `Copy` carries the trait ref proving the type is
/// `Copy`; `Read` reads a place whose type need not be `Copy` (MIR
/// `CopyForDeref`, a named constant, pointer metadata). Both read the place
/// without moving out of it, which is what [`Operand::Copy`] means here.
#[derive(Deserialize)]
enum RawOperand {
    Copy((Place, serde::de::IgnoredAny)),
    Read(Place),
    Move(Place),
    Const(Value),
}

impl From<RawOperand> for Operand {
    fn from(raw: RawOperand) -> Self {
        match raw {
            RawOperand::Copy((place, _)) | RawOperand::Read(place) => Operand::Copy(place),
            RawOperand::Move(place) => Operand::Move(place),
            RawOperand::Const(value) => Operand::Const(value.into()),
        }
    }
}

/// Regular `Fun` id carried by an `Operand::Const` whose kind is `FnDef`
/// (`[{"FnDef": {"kind": {"Fun": id}, ..}}, ty]`). Literals, `VTableRef`,
/// and `TraitConst` are not function items and return `None`.
pub fn const_fn_def_regular_id(llbc: &crate::Llbc, value: &Value) -> Option<u64> {
    llbc.const_expr_kind(value)?
        .get("FnDef")?
        .get("kind")?
        .get("Fun")?
        .as_u64()
}

// Terminators

#[derive(Debug, Clone)]
pub enum TermKind {
    Return,
    UnwindResume,
    Abort(JsonVal),
    /// Charon `TerminatorKind::Panic`: current Charon retains the whole
    /// panic call; older snapshots retained only its name. Neither payload
    /// changes the implicit exception edge emitted by the lowering.
    Panic {
        name: Option<JsonVal>,
        call: Option<JsonVal>,
        on_unwind: u64,
    },
    Goto {
        target: u64,
    },
    Switch {
        discr: Operand,
        targets: SwitchTargets,
    },
    Call {
        call: CallPayload,
        target: u64,
        on_unwind: u64,
    },
    Assert {
        assert: AssertStmt,
        target: u64,
        on_unwind: u64,
    },
    Drop {
        /// Value whose destructor runs.  The GC liveness pass needs the place
        /// so a RootScope drop can end the bracket it opened.
        place: Place,
        /// Drop glue resolved by Charon for `place`'s type.
        fn_ptr: RegularCall,
        target: u64,
        on_unwind: u64,
    },
    /// Charon `TerminatorKind::UnwindTerminate`.
    UnwindTerminate,
    /// Charon `TerminatorKind::UndefinedBehavior`.
    UndefinedBehavior,
    Unknown,
}

impl TermKind {
    fn shape_error(&self) -> Option<String> {
        match self {
            TermKind::Unknown => Some("unknown terminator tag".into()),
            TermKind::Switch { discr, .. } => discr.shape_error(),
            TermKind::Call { call, .. } => {
                let func = match &call.func {
                    CallFunc::Regular(regular) => regular.shape_error(),
                    CallFunc::Dynamic(operand, _) => operand.shape_error(),
                    CallFunc::Unknown => Some("unknown call function tag".into()),
                };
                func.or_else(|| call.dest.shape_error())
                    .or_else(|| call.args.iter().find_map(Operand::shape_error))
            }
            TermKind::Assert { assert, .. } => assert.cond.shape_error(),
            TermKind::Drop { place, fn_ptr, .. } => {
                place.shape_error().or_else(|| fn_ptr.shape_error())
            }
            TermKind::Return
            | TermKind::UnwindResume
            | TermKind::Abort(_)
            | TermKind::Panic { .. }
            | TermKind::Goto { .. }
            | TermKind::UnwindTerminate
            | TermKind::UndefinedBehavior => None,
        }
    }
}

fn decode_term_kind(kind: &RawValue, llbc: &crate::Llbc) -> Result<TermKind, String> {
    let raw = kind.get();
    // Only a `Switch` can carry `data`, whose arm constants are read off
    // the dedup tables; every other kind parses straight from the text.
    let is_switch = raw
        .trim_start()
        .strip_prefix('{')
        .is_some_and(|rest| rest.trim_start().starts_with("\"Switch\""));
    let mut term = if is_switch {
        let kind: Value = serde_json::from_str(raw).map_err(|e| format!("{e}; raw kind: {raw}"))?;
        if let Some(sw) = kind.get("Switch")
            && sw.get("data").is_some()
        {
            return decode_switch(sw, llbc).map_err(|e| format!("{e}; raw kind: {kind}"));
        }
        TermKind::deserialize(&kind).map_err(|e| format!("{e}; raw kind: {kind}"))?
    } else {
        serde_json::from_str(raw).map_err(|e| format!("{e}; raw kind: {raw}"))?
    };
    match &mut term {
        TermKind::Call {
            call:
                CallPayload {
                    func: CallFunc::Regular(reg),
                    ..
                },
            ..
        } => reg.take_instance_arguments(llbc),
        TermKind::Drop { fn_ptr, .. } => fn_ptr.take_instance_arguments(llbc),
        _ => {}
    }
    Ok(term)
}

/// `Switch { data: {scrutinee, branches, fallback}, branches }` decodes
/// straight into [`TermKind::Switch`]. Arm constants may be
/// `{"Deduplicated": id}` and are read from [`crate::Llbc::dedup_const_body`].
/// A scalar ConstantExpr folds through `const_expr_literal`. A
/// pointer/vtable arm is a bare `Ref`+`DynTrait` kind rather than
/// `[kind, ty]`; keep that JSON so the terminator decodes as
/// `SwitchInt` (`rptr.py`/`rclass.py` `ptr_nonzero` If via
/// `lower_niche_option_switch`). Any other non-scalar arm is dropped;
/// if none remain, take the fallback so the function stays in the program.
fn decode_switch(sw: &Value, llbc: &crate::Llbc) -> Result<TermKind, String> {
    let data = sw.get("data").ok_or("switch missing data")?;
    let bbs = sw
        .get("branches")
        .and_then(Value::as_array)
        .ok_or("switch missing block branches")?;
    let discr_v = data
        .get("scrutinee")
        .and_then(|s| s.get("Value"))
        .ok_or("switch missing scrutinee")?;
    let discr = Operand::deserialize(discr_v).map_err(|e| e.to_string())?;
    let arms = data
        .get("branches")
        .and_then(Value::as_array)
        .ok_or("switch missing arms")?;
    let fallback = data.get("fallback").and_then(Value::as_u64);
    let bb_of = |id: u64| bbs.get(id as usize).and_then(Value::as_u64);
    let mut decoded: Vec<(JsonVal, u64, Option<bool>)> = Vec::new();
    for arm in arms {
        let pair = arm.as_array().ok_or("switch arm is not a pair")?;
        let target = pair
            .get(1)
            .and_then(Value::as_u64)
            .and_then(bb_of)
            .ok_or("switch arm target")?;
        let const_v = pair.first().ok_or("switch arm const")?;
        // A scalar ConstantExpr folds through `const_expr_literal`. A
        // pointer/vtable arm is a bare `Ref`+`DynTrait` kind rather than
        // `[kind, ty]`; keep that JSON so the terminator decodes as
        // `SwitchInt`. Other non-scalars are dropped (fallback Goto if
        // nothing remains).
        let lit = match llbc.const_expr_literal(const_v) {
            Some(lit) => lit,
            None => {
                let kept = llbc
                    .const_expr_kind(const_v)
                    .unwrap_or_else(|| const_v.clone());
                if kept.get("Ref").is_some() || const_v.get("Ref").is_some() {
                    kept
                } else {
                    continue;
                }
            }
        };
        let flag = lit.get("Bool").and_then(Value::as_bool);
        decoded.push((JsonVal::from(lit), target, flag));
    }
    let default = fallback.and_then(bb_of).ok_or("switch missing fallback")?;
    if decoded.is_empty() {
        return Ok(TermKind::Goto { target: default });
    }
    let all_bool = decoded.iter().all(|(_, _, flag)| flag.is_some());
    let targets = if all_bool {
        let mut then_bb = Some(default);
        let mut else_bb = None;
        for (_, target, flag) in &decoded {
            if flag == &Some(true) {
                then_bb = Some(*target);
            } else {
                else_bb = Some(*target);
            }
        }
        let then_bb = then_bb.ok_or("bool switch missing then")?;
        let else_bb = else_bb.unwrap_or(default);
        SwitchTargets::If(then_bb, else_bb)
    } else {
        let arms = decoded
            .into_iter()
            .map(|(scalar, target, _)| (scalar, target))
            .collect();
        SwitchTargets::SwitchInt(Value::Null.into(), arms, default)
    };
    Ok(TermKind::Switch { discr, targets })
}

#[derive(Debug, Clone, Deserialize)]
pub enum SwitchTargets {
    /// Boolean switch: `[then_bb, else_bb]`.
    If(u64, u64),
    /// `SwitchInt(int_ty, [(scalar, bb)], default_bb)`.
    SwitchInt(JsonVal, Vec<(JsonVal, u64)>, u64),
}

#[derive(Debug, Clone)]
pub struct CallPayload {
    pub func: CallFunc,
    pub args: Vec<Operand>,
    pub dest: Place,
}

#[derive(Deserialize)]
struct RawCallPayload {
    func: CallFunc,
    args: Vec<Operand>,
}

// Charon's TerminatorKind::UnwindTerminate now carries a reason and
// FunDeclRef. Accept the old unit string without buffering every terminator
// into serde's untagged Content tree.
impl<'de> Deserialize<'de> for TermKind {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct TermVisitor;
        impl<'de> serde::de::Visitor<'de> for TermVisitor {
            type Value = TermKind;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a Charon terminator")
            }

            fn visit_str<E: serde::de::Error>(self, value: &str) -> Result<Self::Value, E> {
                if value == "UnwindTerminate" {
                    return Ok(TermKind::UnwindTerminate);
                }
                RawTermKind::deserialize(serde::de::value::StrDeserializer::<E>::new(value))
                    .map(Into::into)
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                map: A,
            ) -> Result<Self::Value, A::Error> {
                RawTermKind::deserialize(serde::de::value::MapAccessDeserializer::new(map))
                    .map(Into::into)
            }
        }
        deserializer.deserialize_any(TermVisitor)
    }
}

#[derive(Deserialize)]
enum RawTermKind {
    Return,
    UnwindResume,
    Abort(Value),
    Panic {
        name: Option<Value>,
        call: Option<Value>,
        on_unwind: u64,
    },
    Goto {
        target: u64,
    },
    Switch {
        discr: Operand,
        targets: SwitchTargets,
    },
    Call {
        call: RawCallPayload,
        dest: Place,
        target: u64,
        on_unwind: u64,
    },
    Assert {
        assert: AssertStmt,
        target: u64,
        on_unwind: u64,
    },
    Drop {
        place: Place,
        fn_ptr: RegularCall,
        target: u64,
        on_unwind: u64,
    },
    UnwindTerminate(serde::de::IgnoredAny),
    UndefinedBehavior,
    #[serde(other)]
    Unknown,
}

impl From<RawTermKind> for TermKind {
    fn from(raw: RawTermKind) -> Self {
        match raw {
            RawTermKind::Return => TermKind::Return,
            RawTermKind::UnwindResume => TermKind::UnwindResume,
            RawTermKind::Abort(v) => TermKind::Abort(v.into()),
            RawTermKind::Panic {
                name,
                call,
                on_unwind,
            } => TermKind::Panic {
                name: name.map(Into::into),
                call: call.map(Into::into),
                on_unwind,
            },
            RawTermKind::Goto { target } => TermKind::Goto { target },
            RawTermKind::Switch { discr, targets } => TermKind::Switch { discr, targets },
            RawTermKind::Call {
                call,
                dest,
                target,
                on_unwind,
            } => TermKind::Call {
                call: CallPayload {
                    func: call.func,
                    args: call.args,
                    dest,
                },
                target,
                on_unwind,
            },
            RawTermKind::Assert {
                assert,
                target,
                on_unwind,
            } => TermKind::Assert {
                assert,
                target,
                on_unwind,
            },
            RawTermKind::Drop {
                place,
                fn_ptr,
                target,
                on_unwind,
            } => TermKind::Drop {
                place,
                fn_ptr,
                target,
                on_unwind,
            },
            RawTermKind::UnwindTerminate(_) => TermKind::UnwindTerminate,
            RawTermKind::UndefinedBehavior => TermKind::UndefinedBehavior,
            RawTermKind::Unknown => TermKind::Unknown,
        }
    }
}

/// Charon's `Call.func` is one of two top-level variants:
///   - `Regular { kind, generics }`   — statically resolved
///   - `Dynamic(operand, RegionArgs)` — function-pointer / `dyn Trait`
///     call (`FnOperand::Dynamic`). The operand is the pointer; the
///     region args instantiate higher-kinded regions at the call.
///
/// The inner `kind` of `Regular` further distinguishes `Fun(Regular n)`
/// (monomorphized direct call), `Fun(Trait …)` (trait-bound generic
/// resolved at extraction time), or `Ptr` (function-pointer call).
#[derive(Debug, Clone, Deserialize)]
pub enum CallFunc {
    Regular(RegularCall),
    /// Function-pointer / `dyn Trait` call. First field is the pointer
    /// operand; second is Charon `RegionArgs`.
    Dynamic(Operand, Value),
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RegularCall {
    pub kind: CallKind,
    pub generics: JsonVal,
}

impl RegularCall {
    fn shape_error(&self) -> Option<String> {
        matches!(self.kind, CallKind::Unknown).then(|| "unknown callee tag".into())
    }

    /// Spell a call to a monomorphized copy the way a call to its generic
    /// item is spelled: the callee's instance arguments become the call's
    /// `generics`.  Charon's `--monomorphize` moves the call site's type,
    /// const and trait arguments into the callee's `Instantiated` name
    /// segment and leaves the call with its regions only, so a reader of
    /// `generics` would see an unparameterized call.  The call keeps its own
    /// regions; a call that already carries arguments is left alone.
    fn take_instance_arguments(&mut self, llbc: &crate::Llbc) {
        let CallKind::Fun(FunId::Regular { id }) = &self.kind else {
            return;
        };
        let Some(fd) = llbc.fn_by_id(*id) else {
            return;
        };
        let Some(generics) = self.generics.as_object() else {
            return;
        };
        const KEYS: [&str; 3] = ["types", "const_generics", "trait_refs"];
        let unparameterized = KEYS.iter().all(|key| {
            generics
                .get(*key)
                .and_then(Value::as_array)
                .is_none_or(Vec::is_empty)
        });
        if !unparameterized {
            return;
        }
        let Some(args) = fd.instantiation_arc() else {
            return;
        };
        let mut merged = (*self.generics.0).clone();
        let Some(obj) = merged.as_object_mut() else {
            return;
        };
        for key in KEYS {
            if let Some(v) = args.get(key) {
                obj.insert(key.to_string(), v.clone());
            }
        }
        self.generics = JsonVal::from(merged);
    }
}

#[derive(Debug, Clone, Deserialize)]
pub enum CallKind {
    /// Statically resolved function call: `Fun { Regular(fn_id) }` or
    /// `Fun { Trait(...) }`.
    Fun(FunId),
    /// Static trait method call (post-resolution).
    Trait(JsonVal),
    /// `Ptr` (function-pointer call).
    Ptr(JsonVal),
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Clone)]
pub enum FunId {
    /// `CallKind::Fun` carries the fun-decl id as a bare integer.
    Regular {
        id: u64,
    },
    Other(Value),
}

impl<'de> Deserialize<'de> for FunId {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        if let Some(id) = value.as_u64() {
            return Ok(FunId::Regular { id });
        }
        Ok(FunId::Other(value))
    }
}

impl CallFunc {
    /// Bucket the call into a `CallClass` for the lowering driver to
    /// dispatch on.
    pub fn classify(&self) -> CallClass {
        match self {
            CallFunc::Regular(r) => match &r.kind {
                CallKind::Fun(FunId::Regular { .. }) => CallClass::Direct,
                CallKind::Fun(FunId::Other(_)) | CallKind::Trait(_) => CallClass::Trait,
                CallKind::Ptr(_) => CallClass::Ptr,
                CallKind::Unknown => CallClass::Unknown,
            },
            CallFunc::Dynamic(..) => CallClass::Dynamic,
            CallFunc::Unknown => CallClass::Unknown,
        }
    }
}

/// Bucket the lowering driver dispatches on for call terminators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallClass {
    /// Monomorphized direct call — emit as `direct_call`.
    Direct,
    /// Trait-bound generic — also direct (Charon already resolved).
    Trait,
    /// `dyn Trait` virtual call — emit as indirect call through fat
    /// pointer; lowering may devirtualize on type-flow.
    Dynamic,
    /// Function-pointer call.
    Ptr,
    /// Unrecognised — fail-loud at lowering site.
    Unknown,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item_meta(name: Value) -> ItemMeta {
        serde_json::from_value(serde_json::json!({
            "name": name,
            "span": {"Deduplicated": 0},
            "source_text": null,
            "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
            "is_local": true
        }))
        .unwrap()
    }

    #[test]
    fn attr_info_reads_doc_comment() {
        let meta: ItemMeta = serde_json::from_value(serde_json::json!({
            "name": [{"Ident": ["f", 0]}],
            "span": {"Deduplicated": 0},
            "source_text": null,
            "attr_info": {
                "attributes": [
                    {"DocComment": " gc_roots raw_alloc 0"},
                    {"DocComment": " other"}
                ],
                "inline": null,
                "rename": null,
                "public": true
            },
            "is_local": true
        }))
        .unwrap();
        assert!(meta.attr_info.has_doc_comment(" gc_roots raw_alloc 0"));
        assert!(meta.attr_info.has_doc_comment(" other"));
        assert!(!meta.attr_info.has_doc_comment(" gc_roots"));
        assert!(!meta.attr_info.has_doc_comment("gc_roots raw_alloc 0"));
        let comments: Vec<&str> = meta.attr_info.doc_comments().collect();
        assert_eq!(comments, [" gc_roots raw_alloc 0", " other"]);
    }

    /// A monomorphized copy keeps its generic item's path; its arguments
    /// come from `instantiation`.
    #[test]
    fn instantiated_segment_is_left_out_of_the_template_path() {
        let args = serde_json::json!({
            "regions": [], "types": [{"Deduplicated": 3}],
            "const_generics": [], "trait_refs": []
        });
        let mono = item_meta(serde_json::json!([
            {"Ident": ["core", 0]},
            {"Ident": ["ptr", 0]},
            {"Ident": ["null", 0]},
            {"Instantiated": {"params": {}, "skip_binder": args.clone(), "kind": "Other"}}
        ]));
        assert_eq!(mono.name_path_str(), "core::ptr::null");
        let stripped = mono.name_path_stripped();
        assert_eq!(stripped, "ptr::null");
        assert!(std::ptr::eq(stripped, mono.name_path_stripped()));
        assert_eq!(mono.instantiation(), Some(&args));
        assert!(matches!(
            mono.template_name().last(),
            Some(NameSeg::Ident { ident: (leaf, _) }) if leaf == "null"
        ));

        let generic = item_meta(serde_json::json!([
            {"Ident": ["core", 0]},
            {"Ident": ["ptr", 0]},
            {"Ident": ["null", 0]}
        ]));
        assert_eq!(generic.name_path_str(), "core::ptr::null");
        assert_eq!(generic.instantiation(), None);
    }

    #[test]
    fn bitflags_anonymous_module_keeps_ident_disambiguator() {
        let member = item_meta(serde_json::json!([
            {"Ident": ["pyre_interpreter", 0]},
            {"Ident": ["cpyext", 0]},
            {"Ident": ["typeobject", 0]},
            {"Ident": ["_", 4]},
            {"Ident": ["InternalBitFlags", 0]}
        ]));
        let slot = item_meta(serde_json::json!([
            {"Ident": ["pyre_interpreter", 0]},
            {"Ident": ["cpyext", 0]},
            {"Ident": ["typeobject", 0]},
            {"Ident": ["_", 5]},
            {"Ident": ["InternalBitFlags", 0]}
        ]));
        assert_eq!(
            member.name_path_str(),
            "pyre_interpreter::cpyext::typeobject::_#4::InternalBitFlags"
        );
        assert_eq!(
            slot.name_path_str(),
            "pyre_interpreter::cpyext::typeobject::_#5::InternalBitFlags"
        );
        let first = item_meta(serde_json::json!([
            {"Ident": ["cpyext", 0]},
            {"Ident": ["buffer", 0]},
            {"Ident": ["_", 0]},
            {"Ident": ["InternalBitFlags", 0]}
        ]));
        assert_eq!(first.name_path_str(), "cpyext::buffer::_::InternalBitFlags");
    }

    /// The closures of two statics that share an ident are two items.
    #[test]
    fn closure_of_a_repeated_static_keeps_the_static_disambiguator() {
        let closure_of = |n: u64| {
            item_meta(serde_json::json!([
                {"Ident": ["typedef", 0]},
                {"Ident": ["method_owner", 0]},
                {"Ident": ["OWNER", n]},
                {"Builtin": ["Closure", 0]}
            ]))
        };
        assert_eq!(
            closure_of(0).name_path_str(),
            "typedef::method_owner::OWNER::closure"
        );
        assert_eq!(
            closure_of(7).name_path_str(),
            "typedef::method_owner::OWNER#7::closure"
        );
    }

    /// A dependency's crate segment is its name, whatever index the
    /// extracted crate gave it.
    #[test]
    fn crate_segment_has_no_disambiguator() {
        let promote = item_meta(serde_json::json!([
            {"Ident": ["majit_ir", 1]},
            {"Ident": ["jit", 0]},
            {"Ident": ["promote", 0]}
        ]));
        assert_eq!(promote.name_path_str(), "majit_ir::jit::promote");
    }

    #[test]
    fn builtin_path_kinds_keep_distinct_leaves() {
        let cases = [
            (r#"{"Builtin":["Closure",0]}"#, "closure"),
            (r#"{"Builtin":["Closure",2]}"#, "closure#2"),
            (r#"{"Builtin":["DropGlue",0]}"#, "drop_in_place"),
            (r#"{"Builtin":["VTable",0]}"#, "{vtable}"),
            (r#"{"Builtin":["PromotedConst",0]}"#, "promoted"),
            (r#"{"Builtin":["PromotedConst",3]}"#, "promoted#3"),
            (r#"{"Builtin":["AnonConst",0]}"#, "anon_const"),
            (r#"{"Builtin":["AnonConst",1]}"#, "anon_const#1"),
            (r#"{"Builtin":["ClosureAsFn",0]}"#, "closure_as_fn"),
            (r#"{"Builtin":["VTableMethod",0]}"#, "{vtable_method}"),
        ];
        for (json, want) in cases {
            let v: NameSeg = serde_json::from_str(json).unwrap();
            assert_eq!(builtin_path_label(&v).as_deref(), Some(want), "{json}");
        }
        let unknown: NameSeg = serde_json::from_str(r#"{"Builtin":["OtherKind",0]}"#).unwrap();
        assert_eq!(builtin_path_label(&unknown), None);

        let meta = item_meta(serde_json::json!([
            {"Ident": ["pyre_interpreter", 0]},
            {"Ident": ["baseobjspace", 0]},
            {"Ident": ["getattr_str_impl", 0]},
            {"Builtin": ["AnonConst", 0]}
        ]));
        assert_eq!(
            meta.name_path_str(),
            "pyre_interpreter::baseobjspace::getattr_str_impl::anon_const"
        );
        assert!(is_const_initializer_leaf("promoted"));
        assert!(is_const_initializer_leaf("promoted#11"));
        assert!(is_const_initializer_leaf("anon_const"));
        assert!(is_const_initializer_leaf("anon_const#1"));
        assert!(!is_const_initializer_leaf("closure"));
        assert!(!is_const_initializer_leaf("getindex_w_index"));
    }

    /// Charon's `Static { is_mut: false }` is the prebuilt-constant
    /// declaration (`bookkeeper.py immutablevalue`). `static mut` and
    /// TLS are not.
    #[test]
    fn immutable_static_kind_is_the_declaration() {
        let decl = |kind: Value| {
            serde_json::from_value::<GlobalDecl>(serde_json::json!({
                "def_id": 1,
                "item_meta": {
                    "name": [{"Ident": ["fixture", 0]}, {"Ident": ["TABLE", 0]}],
                    "span": {"Deduplicated": 0},
                    "source_text": null,
                    "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                    "is_local": true
                },
                "global_kind": kind
            }))
            .unwrap()
        };
        assert!(
            decl(serde_json::json!({
                "Static": {"is_mut": false, "is_safe": true, "is_thread_local": false}
            }))
            .is_immutable_static()
        );
        assert!(
            !decl(serde_json::json!({
                "Static": {"is_mut": true, "is_safe": true, "is_thread_local": false}
            }))
            .is_immutable_static()
        );
        assert!(
            !decl(serde_json::json!({
                "Static": {"is_mut": false, "is_safe": true, "is_thread_local": true}
            }))
            .is_immutable_static()
        );
        assert!(!decl(serde_json::json!("NamedConst")).is_immutable_static());
        assert!(!decl(serde_json::json!("Static")).is_immutable_static());
    }

    /// A call to a monomorphized copy reads the copy's instance arguments
    /// as its `generics`; a call that carries its own keeps them.
    #[test]
    fn a_call_to_an_instance_carries_the_instance_arguments() {
        let doc = r#"{"charon_version":"t","has_errors":false,
            "translated":{"crate_name":"c","fun_decls":[{
                "def_id":0,
                "item_meta":{"name":[{"Ident":["core",0]},{"Ident":["into",0]},
                    {"Instantiated":{"params":{},"kind":"Other","skip_binder":{
                        "regions":[],"types":[{"Deduplicated":3},{"Deduplicated":4}],
                        "const_generics":[],"trait_refs":[]}}}],
                    "span":{"Deduplicated":0},"source_text":null,
                    "attr_info":{"attributes":[],"inline":null,"rename":null,"public":true},
                    "is_local":false},
                "signature":{"is_unsafe":false,"inputs":[],"output":{"Deduplicated":3}},
                "body":null}]}}"#;
        let llbc = crate::Llbc::from_slice(doc.as_bytes()).expect("fixture parses");
        let call = |generics: Value| {
            serde_json::json!({"Call": {
                "call": {
                    "func": {"Regular": {"kind": {"Fun": 0}, "generics": generics}},
                    "args": []}, "dest": {"kind": {"Local": 0}, "ty": {"Deduplicated": 3}},
                "target": 1,
                "on_unwind": 2
            }})
        };
        let generics_of = |kind: &Value| match decode_term_kind(
            &serde_json::value::to_raw_value(kind).expect("a JSON value serializes"),
            &llbc,
        ) {
            Ok(TermKind::Call {
                call:
                    CallPayload {
                        func: CallFunc::Regular(reg),
                        ..
                    },
                ..
            }) => reg.generics,
            other => panic!("not a regular call: {other:?}"),
        };
        let mono = generics_of(&call(serde_json::json!({
            "regions": [{"Body": 9}], "types": [], "const_generics": [], "trait_refs": []
        })));
        assert_eq!(
            mono,
            serde_json::json!({
                "regions": [{"Body": 9}],
                "types": [{"Deduplicated": 3}, {"Deduplicated": 4}],
                "const_generics": [], "trait_refs": []
            })
        );
        let own = serde_json::json!({
            "regions": [], "types": [{"Deduplicated": 5}], "const_generics": [], "trait_refs": []
        });
        assert_eq!(generics_of(&call(own.clone())), own);
    }

    /// A positional field loses its `_N` spelling; a named `_0` keeps it.
    #[test]
    fn positional_field_has_no_name() {
        let ty = r#"{"Deduplicated": 0}"#;
        let positional: FieldDecl = serde_json::from_str(&format!(
            r#"{{"name": "_0", "is_positional": true, "ty": {ty}}}"#
        ))
        .unwrap();
        assert_eq!(positional.name, None);
        let named: FieldDecl = serde_json::from_str(&format!(
            r#"{{"name": "_0", "is_positional": false, "ty": {ty}}}"#
        ))
        .unwrap();
        assert_eq!(named.name.as_deref(), Some("_0"));
        assert_eq!(positional_field_name(0), "__pos_0");
    }

    /// A struct's field offsets are the single `variant_layouts[0]` entry.
    #[test]
    fn struct_layout_field_offsets() {
        let json = r#"{
            "size": 80, "align": 8,
            "discriminator": null, "uninhabited": false,
            "variant_layouts": [
                {"field_offsets": [0, 24, 48, 72, 73], "uninhabited": false, "tagger": []}
            ],
            "repr": {"repr_algo": "Rust"}
        }"#;
        let layout: TypeLayout = serde_json::from_str(json).unwrap();
        assert_eq!(layout.size, Some(80));
        assert_eq!(layout.align, Some(8));
        assert_eq!(layout.struct_field_offset(0), Some(0));
        assert_eq!(layout.struct_field_offset(3), Some(72));
        assert_eq!(layout.struct_field_offset(4), Some(73));
        assert_eq!(layout.struct_field_offset(5), None);
        assert!(!layout.repr.as_ref().unwrap().transparent);
        // single-variant type has no decodable discriminant tag
        assert_eq!(layout.discriminant_offset(), None);
    }

    #[test]
    fn transparent_repr_is_preserved() {
        let json = r#"{
            "size": 8, "align": 8,
            "variant_layouts": [{"field_offsets": [0]}],
            "repr": {"repr_algo": "Rust", "transparent": true}
        }"#;
        let layout: TypeLayout = serde_json::from_str(json).unwrap();
        let repr = layout.repr.unwrap();
        assert!(repr.transparent);
        assert_eq!(repr.repr_algo, "Rust");
        assert!(!repr.is_c());
    }

    #[test]
    fn repr_algo_defaults_to_rust_when_absent() {
        let json = r#"{
            "size": 8, "align": 8,
            "variant_layouts": [{"field_offsets": [0]}],
            "repr": {"transparent": true}
        }"#;
        let layout: TypeLayout = serde_json::from_str(json).unwrap();
        let repr = layout.repr.unwrap();
        assert!(repr.transparent);
        assert_eq!(repr.repr_algo, "Rust");
        assert!(!repr.is_c());
    }

    #[test]
    fn repr_algo_c_is_preserved() {
        let json = r#"{
            "size": 8, "align": 8,
            "variant_layouts": [{"field_offsets": [0]}],
            "repr": {"repr_algo": "C"}
        }"#;
        let layout: TypeLayout = serde_json::from_str(json).unwrap();
        let repr = layout.repr.unwrap();
        assert!(!repr.transparent);
        assert_eq!(repr.repr_algo, "C");
        assert!(repr.is_c());
    }

    /// An enum's per-variant field offsets, plus the niche tag position.
    #[test]
    fn enum_layout_per_variant_offsets_and_tag() {
        let json = r#"{
            "size": 104, "align": 8,
            "discriminator": {"Branch": {"offset": 0, "int_ty": {"Unsigned": "U8"}}},
            "uninhabited": false,
            "variant_layouts": [
                {"field_offsets": [0], "uninhabited": false, "tagger": []},
                {"field_offsets": [8], "uninhabited": false,
                 "tagger": [[0, {"Unsigned": ["U8", "6"]}]]}
            ],
            "repr": {"repr_algo": "Rust"}
        }"#;
        let layout: TypeLayout = serde_json::from_str(json).unwrap();
        assert_eq!(layout.field_offset(0, 0), Some(0));
        assert_eq!(layout.field_offset(1, 0), Some(8));
        assert_eq!(layout.field_offset(2, 0), None);
        assert_eq!(layout.discriminant_offset(), Some(0));
        assert_eq!(layout.discriminant_int_type(), Some("u8"));
        // No `children`: the offset is known, the encoding is not.
        assert!(layout.tag().is_none());
    }

    fn layout_from(discriminator: &str, variants: &str) -> TypeLayout {
        serde_json::from_str(&format!(
            r#"{{"discriminator":{discriminator},"variant_layouts":{variants}}}"#
        ))
        .unwrap()
    }

    /// Direct tags, a one-value niche, and a niche whose untagged variant
    /// sits in a hole of the span. Discriminator objects are copied from
    /// three concrete decls plus one niche whose `Invalid` child is the
    /// dead tag of the untagged index.
    #[test]
    fn branch_tag_is_direct_or_niche() {
        // Fieldless three-variant branch, fallback `Invalid`.
        let direct = layout_from(
            r#"{"Branch":{"offset":{"guarantee":null,"chosen":0},"int_ty":{"Unsigned":"U8"},"children":[[{"start":{"Unsigned":["U8","0"]},"end":{"Unsigned":["U8","0"]}},{"Known":0}],[{"start":{"Unsigned":["U8","1"]},"end":{"Unsigned":["U8","1"]}},{"Known":1}],[{"start":{"Unsigned":["U8","2"]},"end":{"Unsigned":["U8","2"]}},{"Known":2}]],"fallback":"Invalid"}}"#,
            r#"[{"field_offsets":[]},{"field_offsets":[]},{"field_offsets":[]}]"#,
        );
        assert_eq!(
            direct.tag(),
            Some(TagLayout {
                offset: 0,
                signed: false,
                bits: 8,
                encoding: TagEncoding::Direct {
                    tags: vec![0, 1, 2],
                },
            })
        );

        // Niche value 0 is variant 0; variant 1 is the untagged fallback.
        // Payload seats: variant 0 at 8, variant 1 at 0.
        let site = layout_from(
            r#"{"Branch":{"offset":{"guarantee":null,"chosen":0},"int_ty":{"Signed":"Isize"},"children":[[{"start":{"Signed":["Isize","0"]},"end":{"Signed":["Isize","0"]}},{"Known":0}]],"fallback":{"Known":1}}}"#,
            r#"[{"field_offsets":[{"guarantee":null,"chosen":8}]},{"field_offsets":[{"guarantee":null,"chosen":0}]}]"#,
        );
        assert_eq!(site.field_offset(0, 0), Some(8));
        assert_eq!(site.field_offset(1, 0), Some(0));
        assert_eq!(
            site.tag(),
            Some(TagLayout {
                offset: 0,
                signed: true,
                bits: 64,
                encoding: TagEncoding::Niche {
                    untagged_variant: 1,
                    niche_variants: 0..=0,
                    niche_start: 0,
                },
            })
        );

        // Variant 0 is tag 2 at byte 24; variant 1 is untagged. 3..=255 is
        // the unused hole. Field seats are 0/16 and 8/0.
        let range_case = layout_from(
            r#"{"Branch":{"offset":{"guarantee":null,"chosen":24},"int_ty":{"Unsigned":"U8"},"children":[[{"start":{"Unsigned":["U8","2"]},"end":{"Unsigned":["U8","2"]}},{"Known":0}],[{"start":{"Unsigned":["U8","3"]},"end":{"Unsigned":["U8","255"]}},"Invalid"]],"fallback":{"Known":1}}}"#,
            r#"[{"field_offsets":[{"guarantee":null,"chosen":0},{"guarantee":null,"chosen":16}]},{"field_offsets":[{"guarantee":null,"chosen":8},{"guarantee":null,"chosen":0}]}]"#,
        );
        assert_eq!(range_case.field_offset(0, 0), Some(0));
        assert_eq!(range_case.field_offset(0, 1), Some(16));
        assert_eq!(range_case.field_offset(1, 0), Some(8));
        assert_eq!(range_case.field_offset(1, 1), Some(0));
        assert_eq!(
            range_case.tag(),
            Some(TagLayout {
                offset: 24,
                signed: false,
                bits: 8,
                encoding: TagEncoding::Niche {
                    untagged_variant: 1,
                    niche_variants: 0..=0,
                    niche_start: 2,
                },
            })
        );

        // Generic `Option`: no concrete discriminator.
        let option = layout_from(
            "null",
            r#"[{"field_offsets":[]},{"field_offsets":[{"guarantee":{"GuaranteedAlignment":{"Deduplicated":720}},"chosen":null}]}]"#,
        );
        assert!(option.tag().is_none());

        // Untagged variant 7 sits inside 0..=8. The point `Invalid` child
        // is the dead tag `niche_start + 7`; variant 8 is `niche_start + 8`.
        let holed = layout_from(
            r#"{"Branch":{"offset":{"guarantee":null,"chosen":0},"int_ty":{"Unsigned":"U64"},"children":[[{"start":{"Unsigned":["U64","9223372036854775808"]},"end":{"Unsigned":["U64","9223372036854775808"]}},{"Known":0}],[{"start":{"Unsigned":["U64","9223372036854775809"]},"end":{"Unsigned":["U64","9223372036854775809"]}},{"Known":1}],[{"start":{"Unsigned":["U64","9223372036854775810"]},"end":{"Unsigned":["U64","9223372036854775810"]}},{"Known":2}],[{"start":{"Unsigned":["U64","9223372036854775811"]},"end":{"Unsigned":["U64","9223372036854775811"]}},{"Known":3}],[{"start":{"Unsigned":["U64","9223372036854775812"]},"end":{"Unsigned":["U64","9223372036854775812"]}},{"Known":4}],[{"start":{"Unsigned":["U64","9223372036854775813"]},"end":{"Unsigned":["U64","9223372036854775813"]}},{"Known":5}],[{"start":{"Unsigned":["U64","9223372036854775814"]},"end":{"Unsigned":["U64","9223372036854775814"]}},{"Known":6}],[{"start":{"Unsigned":["U64","9223372036854775815"]},"end":{"Unsigned":["U64","9223372036854775815"]}},"Invalid"],[{"start":{"Unsigned":["U64","9223372036854775816"]},"end":{"Unsigned":["U64","9223372036854775816"]}},{"Known":8}],[{"start":{"Unsigned":["U64","9223372036854775817"]},"end":{"Unsigned":["U64","18446744073709551615"]}},"Invalid"]],"fallback":{"Known":7}}}"#,
            r#"[{"field_offsets":[]},{"field_offsets":[]},{"field_offsets":[]},{"field_offsets":[]},{"field_offsets":[]},{"field_offsets":[]},{"field_offsets":[]},{"field_offsets":[]},{"field_offsets":[]}]"#,
        );
        assert_eq!(
            holed.tag(),
            Some(TagLayout {
                offset: 0,
                signed: false,
                bits: 64,
                encoding: TagEncoding::Niche {
                    untagged_variant: 7,
                    niche_variants: 0..=8,
                    niche_start: 9223372036854775808,
                },
            })
        );

        // An uninhabited index inside the span does not pull an untagged
        // variant that sits past the span into `niche_variants`.
        let outside = layout_from(
            r#"{"Branch":{"offset":{"chosen":0},"int_ty":{"Unsigned":"U8"},"children":[[{"start":{"Unsigned":["U8","10"]},"end":{"Unsigned":["U8","10"]}},{"Known":0}],[{"start":{"Unsigned":["U8","12"]},"end":{"Unsigned":["U8","12"]}},{"Known":2}]],"fallback":{"Known":5}}}"#,
            r#"[{"field_offsets":[]},{"field_offsets":[]},{"field_offsets":[]}]"#,
        );
        assert_eq!(
            outside.tag(),
            Some(TagLayout {
                offset: 0,
                signed: false,
                bits: 8,
                encoding: TagEncoding::Niche {
                    untagged_variant: 5,
                    niche_variants: 0..=2,
                    niche_start: 10,
                },
            })
        );
    }

    /// A fieldless enum's variant values are the tags its layout writes;
    /// a struct, or an enum with a field, has none.
    #[test]
    fn fieldless_enum_tags_come_from_the_taggers() {
        let json = r#"{
            "size": 1, "align": 1,
            "discriminator": {"Branch": {"offset": 0, "int_ty": {"Signed": "I8"}}},
            "variant_layouts": [
                {"field_offsets": [], "tagger": [[0, {"Signed": ["I8", "-1"]}]]},
                {"field_offsets": [], "tagger": [[0, {"Signed": ["I8", "4"]}]]}
            ]
        }"#;
        let layout: TypeLayout = serde_json::from_str(json).unwrap();
        assert_eq!(layout.fieldless_enum_tags(), Some(vec![-1, 4]));

        let unit_struct: TypeLayout =
            serde_json::from_str(r#"{"size": 0, "variant_layouts": [{"field_offsets": []}]}"#)
                .unwrap();
        assert_eq!(unit_struct.fieldless_enum_tags(), None);

        let payload = r#"{
            "size": 16,
            "discriminator": {"Branch": {"offset": 0, "int_ty": {"Unsigned": "U8"}}},
            "variant_layouts": [
                {"field_offsets": [], "tagger": [[0, {"Unsigned": ["U8", "0"]}]]},
                {"field_offsets": [8], "tagger": [[0, {"Unsigned": ["U8", "1"]}]]}
            ]
        }"#;
        let payload: TypeLayout = serde_json::from_str(payload).unwrap();
        assert_eq!(payload.fieldless_enum_tags(), None);
    }

    #[test]
    fn enum_discriminant_signedness_and_width_are_preserved() {
        for (int_ty, expected) in [
            (r#"{"Signed":"I16"}"#, Some("i16")),
            (r#"{"Signed":"I32"}"#, Some("i32")),
            (r#"{"Unsigned":"U64"}"#, Some("u64")),
            (r#"{"Signed":"Isize"}"#, Some("isize")),
            (r#"{"Unsigned":"Usize"}"#, Some("usize")),
            // Wider than a machine word: no int-bank field type spells it.
            (r#"{"Signed":"I128"}"#, None),
            (r#"{"Unsigned":"U128"}"#, None),
        ] {
            let json = format!(
                r#"{{
                    "discriminator": {{"Branch": {{"offset": 4, "int_ty": {int_ty}}}}},
                    "variant_layouts": [{{"field_offsets": []}}, {{"field_offsets": []}}]
                }}"#
            );
            let layout: TypeLayout = serde_json::from_str(&json).unwrap();
            assert_eq!(layout.discriminant_int_type(), expected);
            // A declined width is still a recorded tag: the two `None`s a
            // consumer sees from `discriminant_int_type` are distinguishable.
            assert!(layout.has_branch_discriminant());
        }
        let no_discriminator: TypeLayout =
            serde_json::from_str(r#"{"variant_layouts": [{"field_offsets": []}]}"#).unwrap();
        assert!(!no_discriminator.has_branch_discriminant());
        assert_eq!(no_discriminator.discriminant_int_type(), None);
    }

    /// Target selection: exact-match wins; empty target or a request equal
    /// to `host` may take the sole entry; a cross target with no matching
    /// key is missing.
    #[test]
    fn target_layout_selection() {
        let host = "x86_64-unknown-linux-gnu";
        let wasm = "wasm32-unknown-unknown";
        let sole = r#"[{"key": "x86_64-unknown-linux-gnu",
            "value": {"variant_layouts": [{"field_offsets": [0]}]}}]"#;
        let host_only: Vec<TargetLayout> = serde_json::from_str(sole).unwrap();
        assert_eq!(
            select_target_layout(&host_only, host, host).and_then(|l| l.struct_field_offset(0)),
            Some(0)
        );
        assert_eq!(
            select_target_layout(&host_only, "", host).and_then(|l| l.struct_field_offset(0)),
            Some(0)
        );
        assert!(select_target_layout(&host_only, wasm, host).is_none());

        let two = r#"[
            {"key": "x86_64-unknown-linux-gnu",
             "value": {"variant_layouts": [{"field_offsets": [0]}]}},
            {"key": "wasm32-unknown-unknown",
             "value": {"size": 16, "variant_layouts": [{"field_offsets": [8]}]}}
        ]"#;
        let entries: Vec<TargetLayout> = serde_json::from_str(two).unwrap();
        assert_eq!(
            select_target_layout(&entries, wasm, host).and_then(|l| l.struct_field_offset(0)),
            Some(8)
        );

        assert!(select_target_layout(&[], wasm, host).is_none());
        // Requested target equals the sole entry's key, even when that key
        // is not `host`.
        assert_eq!(
            select_target_layout(&host_only, host, wasm).and_then(|l| l.struct_field_offset(0)),
            Some(0)
        );
    }

    fn layout_decl_json(crate_name: &str, ident: &str, layout: &str) -> String {
        format!(
            r#"{{"charon_version":"t","has_errors":false,
            "translated":{{"crate_name":"{crate_name}","fun_decls":[],"type_decls":[{{
                "def_id":0,
                "item_meta":{{"name":[{{"Ident":["{ident}",0]}}],
                    "span":{{"data":{{"file_id":0,"beg":{{"line":1,"col":0}},"end":{{"line":1,"col":1}}}}}},
                    "source_text":null,
                    "attr_info":{{"attributes":[],"inline":null,"rename":null,"public":true}},
                    "is_local":true}},
                "kind":{{"Struct":[]}},
                "layout":{layout}
            }}]}}}}"#
        )
    }

    fn host_only_layout_decl() -> crate::Llbc {
        let host = layout_request_host();
        let key = if host.is_empty() {
            "aarch64-apple-darwin"
        } else {
            host
        };
        let doc = layout_decl_json(
            "pyre_jit",
            "CompilerDs",
            &format!(
                r#"[{{"key":"{key}","value":{{"size":16,"variant_layouts":[{{"field_offsets":[0,8]}}]}}}}]"#
            ),
        );
        crate::Llbc::from_slice(doc.as_bytes()).expect("fixture parses")
    }

    #[test]
    fn layout_for_target_host_only_asked_host_or_empty() {
        let llbc = host_only_layout_decl();
        let td = llbc.type_by_id(0).expect("decl");
        let host = layout_request_host();
        assert_eq!(
            td.layout_for_target(&llbc, host)
                .unwrap()
                .and_then(|l| l.struct_field_offset(1)),
            Some(8)
        );
        assert!(td.layout_for_target(&llbc, "").unwrap().is_some());
    }

    #[test]
    fn layout_class_host_only_asked_wasm32_is_absent_on_target() {
        let llbc = host_only_layout_decl();
        let td = llbc.type_by_id(0).expect("decl");
        assert_eq!(
            td.layout_class_for_target(&llbc, "wasm32-unknown-unknown"),
            LayoutClass::AbsentOnTarget
        );
    }

    #[test]
    fn layout_for_target_absent_on_target_is_error() {
        let llbc = host_only_layout_decl();
        let td = llbc.type_by_id(0).expect("decl");
        let err = td
            .layout_for_target(&llbc, "wasm32-unknown-unknown")
            .expect_err("AbsentOnTarget is Err");
        assert!(matches!(
            &err,
            LayoutUseError::AbsentOnTarget { type_name, target }
                if type_name == "pyre_jit::CompilerDs" && target == "wasm32-unknown-unknown"
        ));
        assert_eq!(err.to_string(), "absent on target: pyre_jit::CompilerDs");
    }

    #[test]
    fn layout_for_target_host_and_wasm32_asked_wasm32() {
        let host = layout_request_host();
        let key = if host.is_empty() {
            "aarch64-apple-darwin".to_string()
        } else {
            host.to_string()
        };
        let wasm = "wasm32-unknown-unknown";
        let doc = layout_decl_json(
            "c",
            "S",
            &format!(
                r#"[{{"key":"{key}","value":{{"size":16,"variant_layouts":[{{"field_offsets":[0]}}]}}}},{{"key":"{wasm}","value":{{"size":8,"variant_layouts":[{{"field_offsets":[4]}}]}}}}]"#
            ),
        );
        let llbc = crate::Llbc::from_slice(doc.as_bytes()).expect("fixture parses");
        let td = llbc.type_by_id(0).expect("decl");
        assert_eq!(
            td.layout_for_target(&llbc, wasm)
                .unwrap()
                .and_then(|l| l.struct_field_offset(0)),
            Some(4)
        );
        assert_eq!(
            td.layout_for_target(&llbc, wasm)
                .unwrap()
                .and_then(|l| l.size),
            Some(8)
        );
    }

    #[test]
    fn layout_class_host_resolved_wasm32_unresolved_is_present_unresolved() {
        let host = layout_request_host();
        let key = if host.is_empty() {
            "aarch64-apple-darwin".to_string()
        } else {
            host.to_string()
        };
        let wasm = "wasm32-unknown-unknown";
        let doc = layout_decl_json(
            "pyre_jit",
            "CompilerDs",
            &format!(
                r#"[{{"key":"{key}","value":{{"size":16,"variant_layouts":[{{"field_offsets":[0,8]}}]}}}},{{"key":"{wasm}","value":{{"variant_layouts":[{{"field_offsets":[{{"Deduplicated":1}}]}}]}}}}]"#
            ),
        );
        let llbc = crate::Llbc::from_slice(doc.as_bytes()).expect("fixture parses");
        let td = llbc.type_by_id(0).expect("decl");
        assert_eq!(
            td.layout_class_for_target(&llbc, wasm),
            LayoutClass::PresentUnresolvedOnTarget
        );
    }

    #[test]
    #[should_panic(expected = "present-unresolved on target for pyre_jit::CompilerDs")]
    fn layout_for_target_present_unresolved_on_target_is_error() {
        let host = layout_request_host();
        let key = if host.is_empty() {
            "aarch64-apple-darwin".to_string()
        } else {
            host.to_string()
        };
        let wasm = "wasm32-unknown-unknown";
        let doc = layout_decl_json(
            "pyre_jit",
            "CompilerDs",
            &format!(
                r#"[{{"key":"{key}","value":{{"size":16,"variant_layouts":[{{"field_offsets":[0,8]}}]}}}},{{"key":"{wasm}","value":{{"variant_layouts":[{{"field_offsets":[{{"Deduplicated":1}}]}}]}}}}]"#
            ),
        );
        let llbc = crate::Llbc::from_slice(doc.as_bytes()).expect("fixture parses");
        let td = llbc.type_by_id(0).expect("decl");
        let _ = td.layout_for_target(&llbc, wasm);
    }

    #[test]
    fn layout_class_four_outcomes_on_synthetic_entries() {
        let host = layout_request_host();
        let key = if host.is_empty() {
            "aarch64-apple-darwin".to_string()
        } else {
            host.to_string()
        };
        let wasm = "wasm32-unknown-unknown";
        let both = layout_decl_json(
            "c",
            "S",
            &format!(
                r#"[{{"key":"{key}","value":{{"size":16,"variant_layouts":[{{"field_offsets":[0]}}]}}}},{{"key":"{wasm}","value":{{"size":8,"variant_layouts":[{{"field_offsets":[4]}}]}}}}]"#
            ),
        );
        let both = crate::Llbc::from_slice(both.as_bytes()).expect("fixture parses");
        let td = both.type_by_id(0).expect("decl");
        assert_eq!(
            td.layout_class_for_target(&both, wasm),
            LayoutClass::TargetResolved
        );
        assert_eq!(
            td.layout_class_for_target(&both, &key),
            LayoutClass::TargetResolved
        );

        let generic = layout_decl_json(
            "c",
            "Generic",
            &format!(
                r#"[{{"key":"{key}","value":{{"variant_layouts":[{{"field_offsets":[{{"Deduplicated":1}}]}}]}}}}]"#
            ),
        );
        let generic = crate::Llbc::from_slice(generic.as_bytes()).expect("fixture parses");
        let td = generic.type_by_id(0).expect("decl");
        assert_eq!(
            td.layout_class_for_target(&generic, wasm),
            LayoutClass::UnresolvedEverywhere
        );
        assert_eq!(
            td.layout_class_for_target(&generic, &key),
            LayoutClass::UnresolvedEverywhere
        );
        assert_eq!(
            td.layout_class_for_target(&generic, ""),
            LayoutClass::UnresolvedEverywhere
        );

        let host_only = host_only_layout_decl();
        let td = host_only.type_by_id(0).expect("decl");
        assert_eq!(
            td.layout_class_for_target(&host_only, wasm),
            LayoutClass::AbsentOnTarget
        );
        assert_eq!(
            td.layout_class_for_target(&host_only, &key),
            LayoutClass::TargetResolved
        );
        assert_eq!(
            td.layout_class_for_target(&host_only, ""),
            LayoutClass::TargetResolved
        );
    }

    #[test]
    fn layout_for_target_host_unresolved_is_none_for_wasm32_and_host() {
        let host = layout_request_host();
        let key = if host.is_empty() {
            "aarch64-apple-darwin".to_string()
        } else {
            host.to_string()
        };
        let wasm = "wasm32-unknown-unknown";
        let doc = layout_decl_json(
            "c",
            "Generic",
            &format!(
                r#"[{{"key":"{key}","value":{{"variant_layouts":[{{"field_offsets":[{{"Deduplicated":1}}]}}]}}}}]"#
            ),
        );
        let llbc = crate::Llbc::from_slice(doc.as_bytes()).expect("fixture parses");
        let td = llbc.type_by_id(0).expect("decl");
        assert!(td.layout_for_target(&llbc, wasm).unwrap().is_none());
        assert!(td.layout_for_target(&llbc, &key).unwrap().is_none());
        assert!(td.layout_for_target(&llbc, "").unwrap().is_none());
    }

    /// Sidecar size is a `Deduplicated` layout-scalar id. Resolving it
    /// against the sidecar's own table, then answering the host TypeDecl's
    /// wasm32 lookup from that sidecar TypeDecl, is how a cross prepass
    /// reads wasm32 size without consulting the host table.
    #[test]
    fn sidecar_deduplicated_size_resolves_against_sidecar_tables() {
        let usize_ty = r#"{"Scalar":{"Integer":{"Unsigned":"Usize"}}}"#;
        let lit = |n: u32| format!(r#"[{{"Integer":{{"Unsigned":["Usize","{n}"]}}}},{usize_ty}]"#);
        let wasm = "wasm32-unknown-unknown";
        let sidecar = format!(
            r#"{{"charon_version":"t","has_errors":false,
            "translated":{{"crate_name":"pyre_jit","fun_decls":[],"type_decls":[{{
                "def_id":0,
                "item_meta":{{"name":[{{"Ident":["CompilerDs",0]}}],
                    "span":{{"data":{{"file_id":0,"beg":{{"line":1,"col":0}},"end":{{"line":1,"col":1}}}}}},
                    "source_text":null,
                    "attr_info":{{"attributes":[],"inline":null,"rename":null,"public":true}},
                    "is_local":true}},
                "kind":{{"Struct":[]}},
                "layout":[{{"key":"{wasm}","value":{{
                    "size":{{"chosen":{{"Deduplicated":7}}}},
                    "align":4,
                    "variant_layouts":[{{"field_offsets":[0,12,24,36,40]}}]}}}}]
            }}]}},
            "pad":[{{"Value":[7,{{"Constant":{{"Value":[1,{forty_four}]}}}}]}}]}}"#,
            forty_four = lit(44),
        );
        let sidecar_llbc = crate::Llbc::from_slice(sidecar.as_bytes()).expect("sidecar parses");
        let mut host = host_only_layout_decl();
        host.attach_layout_sidecar(sidecar_llbc);
        let td = host.type_by_id(0).expect("host decl");
        assert_eq!(
            td.layout_for_target(&host, wasm)
                .unwrap()
                .and_then(|layout| layout.size),
            Some(44)
        );
        assert_eq!(
            td.layout_for_target(&host, wasm)
                .unwrap()
                .and_then(|layout| layout.struct_field_offset(4)),
            Some(40)
        );
    }

    /// A host artefact whose promoted `_0 = const 8` initializer (function 1)
    /// is read by function 0, and whose function 2 switches on 17 and 8, with
    /// a wasm32 sidecar whose rows are `literals`.
    fn attach_target_literals(literals: Value) -> crate::Llbc {
        let span = serde_json::json!({"Deduplicated": 0});
        let usize_ty = serde_json::json!({"Deduplicated": 1});
        let int = |n: u32| serde_json::json!([usize_kind(n), usize_ty]);
        let assign = |local: u64, rvalue: Value| {
            serde_json::json!({"span": span, "kind": {"Assign": [
                {"kind": {"Local": local}, "ty": usize_ty}, rvalue
            ]}})
        };
        let fun = |def_id: u64, statements: Value, terminator: Value| {
            serde_json::json!({
                "def_id": def_id,
                "item_meta": {
                    "name": [{"Ident": [format!("f{def_id}"), 0]}],
                    "span": span,
                    "source_text": null,
                    "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                    "is_local": true
                },
                "signature": {"is_unsafe": false, "inputs": [], "output": usize_ty},
                "body": {"Unstructured": {
                    "span": span,
                    "locals": {"arg_count": 0, "locals": [
                        {"index": 0, "name": null, "span": span, "ty": usize_ty}
                    ]},
                    "body": [{
                        "statements": statements,
                        "terminator": {"span": span, "kind": terminator},
                        "kind": "Regular"
                    }]
                }}
            })
        };
        let read = serde_json::json!({"Use": [{"Copy": [{
            "kind": {"Global": {"generics": null, "id": 0}}, "ty": usize_ty
        }, null]}, null]});
        let host = serde_json::json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [
                    fun(0, serde_json::json!([assign(0, read)]), serde_json::json!("Return")),
                    fun(
                        1,
                        serde_json::json!([assign(
                            0,
                            serde_json::json!({"Use": [{"Const": {"Value": [5, int(8)]}}, null]})
                        )]),
                        serde_json::json!("Return")
                    ),
                    fun(2, serde_json::json!([]), serde_json::json!({"Switch": {
                        "data": {
                            "scrutinee": {"Value": {"Copy": [{
                                "kind": {"Local": 0}, "ty": usize_ty
                            }, null]}},
                            "branches": [
                                [{"Value": [6, int(17)]}, 0],
                                [{"Deduplicated": 5}, 0]
                            ],
                            "fallback": 0
                        },
                        "branches": [0]
                    }}))
                ],
                "global_decls": [{
                    "def_id": 0,
                    "item_meta": {
                        "name": [{"Builtin": ["PromotedConst", 0]}],
                        "span": span,
                        "source_text": null,
                        "attr_info": {
                            "attributes": [], "inline": null, "rename": null, "public": true
                        },
                        "is_local": true
                    },
                    "global_kind": "AnonConst",
                    "value": [{"Call": [{"kind": {"Fun": 1}}]}]
                }]
            }
        });
        let sidecar = serde_json::json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [],
                "target_integer_literals": literals
            }
        });
        let load = |doc: Value| {
            crate::Llbc::from_slice(doc.to_string().as_bytes()).expect("fixture parses")
        };
        let mut host = load(host);
        host.attach_layout_sidecar(load(sidecar));
        host
    }

    fn usize_kind(n: u32) -> Value {
        serde_json::json!({"Integer": {"Unsigned": ["Usize", n.to_string()]}})
    }

    const PROMOTED_LITERAL: &str = "/Unstructured/body/0/statements/0/kind/Assign/1/Use/0/Const";
    const FIRST_ARM: &str = "/Unstructured/body/0/terminator/kind/Switch/data/branches/0/0";
    const SECOND_ARM: &str = "/Unstructured/body/0/terminator/kind/Switch/data/branches/1/0";

    #[test]
    fn sidecar_integer_literals_replace_the_host_values() {
        let llbc = attach_target_literals(serde_json::json!([
            [1, [[PROMOTED_LITERAL, usize_kind(8), usize_kind(4)]]],
            [
                2,
                [
                    [FIRST_ARM, usize_kind(17), usize_kind(9)],
                    [SECOND_ARM, usize_kind(8), usize_kind(4)]
                ]
            ]
        ]));
        let kind_at = |fun: u64, path: &str| {
            let body = llbc.fn_by_id(fun).unwrap().body.as_ref().unwrap();
            let body: Value = serde_json::from_str(&body.get()).unwrap();
            llbc.const_expr_kind(body.pointer(path).unwrap()).unwrap()
        };
        assert_eq!(kind_at(1, PROMOTED_LITERAL), usize_kind(4));
        assert_eq!(kind_at(2, FIRST_ARM), usize_kind(9));
        assert_eq!(kind_at(2, SECOND_ARM), usize_kind(4));

        // The splice of the promoted initializer into its reader follows.
        let reader = llbc.fn_by_id(0).unwrap().unstructured().unwrap();
        let assigned = reader.body()[0]
            .statements
            .iter()
            .find_map(|st| st.kind_value().pointer("/Assign/1/Use/0/Const"))
            .expect("the promoted read is spliced");
        assert_eq!(llbc.const_expr_kind(assigned), Some(usize_kind(4)));
    }

    #[test]
    #[should_panic(expected = "holds another literal")]
    fn sidecar_integer_literals_reject_another_host_artefact() {
        attach_target_literals(serde_json::json!([[
            1,
            [[PROMOTED_LITERAL, usize_kind(16), usize_kind(8)]]
        ]]));
    }

    /// Host and sidecar number TypeDecls independently. A unique
    /// `name_path` still pairs them.
    #[test]
    fn sidecar_pairs_unique_name_path_across_def_ids() {
        let wasm = "wasm32-unknown-unknown";
        let sidecar = format!(
            r#"{{"charon_version":"t","has_errors":false,
            "translated":{{"crate_name":"pyre_jit","fun_decls":[],"type_decls":[
            {{"def_id":0,"item_meta":{{"name":[{{"Ident":["Pad",0]}}],
                "span":{{"data":{{"file_id":0,"beg":{{"line":1,"col":0}},"end":{{"line":1,"col":1}}}}}},
                "source_text":null,"attr_info":{{"attributes":[],"inline":null,"rename":null,"public":true}},
                "is_local":true}},"kind":{{"Struct":[]}}}},
            {{"def_id":9,"item_meta":{{"name":[{{"Ident":["CompilerDs",0]}}],
                "span":{{"data":{{"file_id":0,"beg":{{"line":1,"col":0}},"end":{{"line":1,"col":1}}}}}},
                "source_text":null,"attr_info":{{"attributes":[],"inline":null,"rename":null,"public":true}},
                "is_local":true}},"kind":{{"Struct":[]}},
                "layout":[{{"key":"{wasm}","value":{{"size":24,"align":4,
                    "variant_layouts":[{{"field_offsets":[0,8]}}]}}}}]}}
            ]}}}}"#
        );
        let sidecar_llbc = crate::Llbc::from_slice(sidecar.as_bytes()).expect("sidecar parses");
        let mut host = host_only_layout_decl();
        host.attach_layout_sidecar(sidecar_llbc);
        let td = host.type_by_id(0).expect("host decl");
        assert_eq!(
            td.layout_for_target(&host, wasm)
                .unwrap()
                .and_then(|layout| layout.size),
            Some(24)
        );
        assert_eq!(
            td.layout_class_for_target(&host, wasm),
            LayoutClass::TargetResolved
        );
    }

    /// Two instantiations share a template `name_path`. Pairing uses the
    /// rewritten Adt `name_path`, not host `def_id`.
    #[test]
    fn sidecar_pairs_instantiations_by_rewritten_adt_name() {
        let wasm = "wasm32-unknown-unknown";
        let span =
            r#""span":{"data":{"file_id":0,"beg":{"line":1,"col":0},"end":{"line":1,"col":1}}}"#;
        let attr = r#""attr_info":{"attributes":[],"inline":null,"rename":null,"public":true}"#;
        let ident = |name: &str| format!(r#"{{"Ident":["{name}",0]}}"#);
        let adt = |id: u64| {
            format!(
                r#"{{"Adt":{{"id":{id},"builtin":null,"generics":{{"regions":[],"types":[],"const_generics":[],"trait_refs":[]}}}}}}"#
            )
        };
        let option_name = |adt_json: &str| {
            format!(
                r#"[{},{},{},{{"Instantiated":{{"params":{{}},"kind":"Other","skip_binder":{{"types":[{adt_json}]}}}}}}]"#,
                ident("core"),
                ident("option"),
                ident("Option"),
            )
        };
        let sidecar = format!(
            r#"{{"charon_version":"t","has_errors":false,
            "translated":{{"crate_name":"c","fun_decls":[],"type_decls":[
            {{"def_id":0,"item_meta":{{"name":[{i32}],{span},"source_text":null,{attr},"is_local":true}},
                "kind":{{"Struct":[]}}}},
            {{"def_id":1,"item_meta":{{"name":[{i64}],{span},"source_text":null,{attr},"is_local":true}},
                "kind":{{"Struct":[]}}}},
            {{"def_id":2,"item_meta":{{"name":{opt_i32},{span},"source_text":null,{attr},"is_local":true}},
                "kind":{{"Enum":[]}},
                "layout":[{{"key":"{wasm}","value":{{"size":8,"align":4,"variant_layouts":[{{"field_offsets":[0]}}]}}}}]}},
            {{"def_id":3,"item_meta":{{"name":{opt_i64},{span},"source_text":null,{attr},"is_local":true}},
                "kind":{{"Enum":[]}},
                "layout":[{{"key":"{wasm}","value":{{"size":16,"align":8,"variant_layouts":[{{"field_offsets":[0]}}]}}}}]}}
            ]}}}}"#,
            i32 = ident("i32"),
            i64 = ident("i64"),
            opt_i32 = option_name(&adt(0)),
            opt_i64 = option_name(&adt(1)),
        );
        let sidecar_llbc = crate::Llbc::from_slice(sidecar.as_bytes()).expect("sidecar parses");
        let host_doc = format!(
            r#"{{"charon_version":"t","has_errors":false,
            "translated":{{"crate_name":"c","fun_decls":[],"type_decls":[
            {{"def_id":0,"item_meta":{{"name":{opt_i64},{span},"source_text":null,{attr},"is_local":true}},
                "kind":{{"Enum":[]}},
                "layout":[{{"key":"aarch64-apple-darwin","value":{{"size":16,"align":8,"variant_layouts":[{{"field_offsets":[0]}}]}}}}]}},
            {{"def_id":1,"item_meta":{{"name":[{i64}],{span},"source_text":null,{attr},"is_local":true}},
                "kind":{{"Struct":[]}}}}
            ]}}}}"#,
            i64 = ident("i64"),
            opt_i64 = option_name(&adt(1)),
        );
        let mut host = crate::Llbc::from_slice(host_doc.as_bytes()).expect("host parses");
        host.attach_layout_sidecar(sidecar_llbc);
        let td = host.type_by_id(0).expect("host Option");
        assert_eq!(
            td.layout_for_target(&host, wasm)
                .unwrap()
                .and_then(|layout| layout.size),
            Some(16)
        );
    }

    /// A host-only layout row is not a wasm32 offsetof. Instantiated
    /// STRUCTs (`RDict<…>` via an alias) must not publish that row as
    /// `num_live_items` (`rordereddict.rtype_len` / `llmemory.offsetof`).
    #[test]
    fn has_layout_entry_for_requires_the_named_triple() {
        let host = r#"[{"key":"aarch64-apple-darwin","value":{"variant_layouts":[{"field_offsets":[16]}]}}]"#;
        assert!(layout_json_has_target(host, ""));
        assert!(layout_json_has_target(host, "aarch64-apple-darwin"));
        assert!(!layout_json_has_target(host, "wasm32-unknown-unknown"));
    }

    /// A union body keeps its field list. `#[serde(other)]` turns any tag this
    /// enum does not name into `Unknown`, so a missing `Union` arm would lose
    /// the fields silently rather than fail to parse — the shape `IN_ADDR_0`
    /// arrives in through the `windows-sys` dependency closure.
    #[test]
    fn union_decl_kind_keeps_its_fields() {
        let json = r#"{"Union": [
            {"name": "S_un_b", "ty": {"Deduplicated": 170}, "attr_info": null},
            {"name": "S_addr", "ty": {"Deduplicated": 42}, "attr_info": null}
        ]}"#;
        let kind: TypeDeclKind = serde_json::from_str(json).unwrap();
        let TypeDeclKind::Union(fields) = kind else {
            panic!("union body parsed as {kind:?}");
        };
        assert_eq!(fields.len(), 2);
        assert_eq!(fields[0].name.as_deref(), Some("S_un_b"));
        assert_eq!(fields[1].ty.label(), "ty#42");
    }

    fn span(id: u64) -> Value {
        serde_json::json!({"Deduplicated": id})
    }

    fn fun_decl_from_blocks(blocks: Vec<Value>) -> FunDecl {
        let json = serde_json::json!({
            "def_id": 0,
            "item_meta": {
                "name": [{"Ident": ["f", 0]}],
                "span": span(0),
                "source_text": null,
                "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                "is_local": true
            },
            "signature": {"is_unsafe": false, "inputs": [], "output": {"Deduplicated": 0}},
            "body": {"Unstructured": {
                "span": span(0),
                "locals": {"arg_count": 0, "locals": []},
                "body": blocks
            }}
        });
        serde_json::from_str(&json.to_string()).expect("FunDecl fixture parses")
    }

    fn parse_fun_decl(extra: Value) -> FunDecl {
        let mut v = serde_json::json!({
            "def_id": 0,
            "item_meta": {
                "name": [{"Ident": ["f", 0]}],
                "span": span(0),
                "source_text": null,
                "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                "is_local": true
            },
            "signature": {"is_unsafe": false, "inputs": [], "output": {"Deduplicated": 0}},
            "body": null
        });
        let Value::Object(dst) = &mut v else {
            unreachable!()
        };
        let Value::Object(src) = extra else {
            panic!("extra must be an object")
        };
        dst.extend(src);
        serde_json::from_value(v).expect("FunDecl fixture parses")
    }

    #[test]
    fn fun_decl_generics_keep_bound_pred_and_drop_outlives() {
        let fd = parse_fun_decl(serde_json::json!({
            "generics": {
                "regions": [{"index": 0, "name": "'a"}],
                "types": [{"index": 0, "name": "T", "variance": "Covariant"}],
                "const_generics": [{"index": 0, "name": "N"}],
                "trait_clauses": [{
                    "clause_id": 0,
                    "span": {"Deduplicated": 0},
                    "origin": "WhereClause",
                    "trait_": {
                        "regions": [],
                        "regions_outlive": [],
                        "types_outlive": [],
                        "skip_binder": {
                            "id": 7,
                            "generics": {
                                "regions": [],
                                "types": [{"TypeVar": {"Bound": [0, 0]}}],
                                "const_generics": [],
                                "trait_refs": []
                            }
                        }
                    }
                }],
                "regions_outlive": [1],
                "types_outlive": [1],
                "trait_type_constraints": [1]
            },
            "src": "Normal"
        }));
        let g = fd.generics.as_ref().expect("generics");
        assert!(g.has_types);
        assert_eq!(g.types_len, 1);
        assert!(g.has_const_generics);
        assert_eq!(g.trait_clauses.len(), 1);
        assert_eq!(g.trait_clauses[0].trait_id, Some(7));
        assert_eq!(g.trait_clauses[0].types[0]["TypeVar"]["Bound"][0], 0);
        assert_eq!(fd.src, Some(FunSrc::Normal));
    }

    #[test]
    fn fun_decl_src_keeps_initializer_id_and_trait_default_presence() {
        let gi = parse_fun_decl(serde_json::json!({
            "src": {"GlobalInitializer": {"id": 9, "generics": {"types": [1]}}}
        }));
        assert_eq!(gi.is_global_initializer(), Some(9));
        assert_eq!(gi.src, Some(FunSrc::GlobalInitializer { id: Some(9) }));

        let td = parse_fun_decl(serde_json::json!({
            "src": {"TraitDefault": {"trait_ref": {"id": 1}, "item_id": 2}}
        }));
        assert!(td.is_trait_default());
        assert_eq!(td.src, Some(FunSrc::TraitDefault));

        let adt = parse_fun_decl(serde_json::json!({"src": "AdtConstructor"}));
        assert!(adt.is_adt_constructor());

        let shim = parse_fun_decl(serde_json::json!({"src": "VTableShim"}));
        assert_eq!(shim.src, Some(FunSrc::VTableShim));

        let impl_method = parse_fun_decl(serde_json::json!({
            "src": {
                "TraitImpl": {
                    "impl_ref": {"id": 1, "generics": {"types": [0]}},
                    "trait_ref": {"id": 2},
                    "item_id": 3,
                    "reuses_default": false
                }
            }
        }));
        assert!(impl_method.src.is_none());
    }

    #[test]
    fn type_decl_src_reads_first_key_and_skips_unread_payload() {
        let parse =
            |src: Value| serde_json::from_value::<TypeDeclSrc>(src).expect("TypeDeclSrc parses");
        assert_eq!(parse(Value::String("Normal".into())), TypeDeclSrc::Normal);
        assert_eq!(parse(Value::Null), TypeDeclSrc::Normal);
        assert_eq!(
            parse(serde_json::json!({"Closure": {"info": {"kind": "FnOnce"}}})),
            TypeDeclSrc::Closure(ClosureSrc {
                kind: Some("FnOnce".into()),
                ..ClosureSrc::default()
            })
        );
        assert_eq!(
            parse(serde_json::json!({"Builtin": "Box"})),
            TypeDeclSrc::Builtin(Some("Box".into()))
        );
        assert_eq!(
            parse(serde_json::json!({"Builtin": {"id": 1}})),
            TypeDeclSrc::Builtin(None)
        );
        assert_eq!(
            parse(serde_json::json!({"VTable": {"ty": 1}})),
            TypeDeclSrc::VTable {
                field_map: Vec::new()
            }
        );
        assert_eq!(
            parse(serde_json::json!({"VTable": {
                "field_map": ["Size", "Align", "Drop", {"Method": [0, []]}, {"SuperTrait": 2}, "Future"]
            }})),
            TypeDeclSrc::VTable {
                field_map: vec![
                    VTableFieldKind::Size,
                    VTableFieldKind::Align,
                    VTableFieldKind::Drop,
                    VTableFieldKind::Method(0, vec![]),
                    VTableFieldKind::SuperTrait(2),
                    VTableFieldKind::Other,
                ]
            }
        );
        assert_eq!(
            parse(Value::String("AdtConstructor".into())),
            TypeDeclSrc::Other("AdtConstructor".into())
        );
        assert_eq!(
            parse(serde_json::json!({"Mystery": {"keep": false}})),
            TypeDeclSrc::Other("Mystery".into())
        );
    }

    #[test]
    fn name_seg_classifies_impl_builtin_and_instantiated() {
        let parse = |v: Value| serde_json::from_value::<NameSeg>(v).expect("NameSeg parses");
        assert_eq!(
            parse(serde_json::json!({"Ident": ["foo", 1]})),
            NameSeg::Ident {
                ident: ("foo".into(), 1)
            }
        );
        assert_eq!(
            parse(serde_json::json!({"Impl": {"Trait": 7}})),
            NameSeg::Impl {
                trait_id: Some(7),
                skip_binder: None,
            }
        );
        let ty = parse(
            serde_json::json!({"Impl": {"Ty": {"skip_binder": {"Deduplicated": 3}, "kind": "InherentImplBlock"}}}),
        );
        match ty {
            NameSeg::Impl {
                trait_id: None,
                skip_binder: Some(skip_binder),
            } => assert_eq!(*skip_binder, serde_json::json!({"Deduplicated": 3})),
            other => panic!("expected Impl Ty, got {other:?}"),
        }
        let both = parse(serde_json::json!({
            "Impl": {
                "Ty": {"skip_binder": {"Deduplicated": 3}},
                "Trait": 7
            }
        }));
        match both {
            NameSeg::Impl {
                trait_id: Some(7),
                skip_binder: Some(skip_binder),
            } => assert_eq!(*skip_binder, serde_json::json!({"Deduplicated": 3})),
            other => panic!("expected Impl with Trait and Ty, got {other:?}"),
        }
        let kind_only = parse(serde_json::json!({"Impl": {"kind": "InherentImplBlock"}}));
        assert!(kind_only.is_impl());
        assert_eq!(kind_only.impl_trait_id(), None);
        assert_eq!(kind_only.impl_ty_skip_binder(), None);
        assert_eq!(
            parse(serde_json::json!({"Builtin": ["PromotedConst", 2]})),
            NameSeg::Builtin {
                kind: "PromotedConst".into(),
                n: 2
            }
        );
        let inst = parse(
            serde_json::json!({"Instantiated": {"params": {}, "skip_binder": {"types": [1]}, "kind": "Other"}}),
        );
        match inst {
            NameSeg::Instantiated { skip_binder } => {
                assert_eq!(*skip_binder, serde_json::json!({"types": [1]}))
            }
            other => panic!("expected Instantiated, got {other:?}"),
        }
        assert_eq!(
            parse(serde_json::json!({"Mystery": {"keep": false}})),
            NameSeg::Other {
                label: "Mystery".into()
            }
        );
        let meta = item_meta(serde_json::json!([
            {"Ident": ["core", 0]},
            {"Impl": {"Trait": 1}},
            {"Ident": ["f", 0]}
        ]));
        assert_eq!(meta.name_path_str(), "core::<Impl>::f");
        assert_eq!(meta.trait_impl_id(), Some(1));
    }

    #[test]
    fn global_decl_projects_kind_value_and_ty() {
        let parse = |v: Value| serde_json::from_value::<GlobalDecl>(v).expect("GlobalDecl parses");
        let named = parse(serde_json::json!({
            "def_id": 0,
            "item_meta": {
                "name": [{"Ident": ["c", 0]}],
                "span": {"Deduplicated": 0},
                "source_text": null,
                "attr_info": {"inline": null, "rename": null, "public": true}
            },
            "global_kind": "NamedConst",
            "ty": {"Scalar": {"Integer": {"Signed": "I64"}}},
            "value": {"Value": [1, [{"Call": [{"kind": {"Fun": 9}}]}, null]]}
        }));
        assert_eq!(named.global_kind_str(), Some("NamedConst"));
        assert_eq!(named.init_fun_id(), Some(9));
        assert!(named.const_expr().is_none());
        assert_eq!(named.ty, Some(GlobalTy::Signed("I64".into())));

        let static_gd = parse(serde_json::json!({
            "def_id": 1,
            "item_meta": {
                "name": [{"Ident": ["c", 0]}],
                "span": {"Deduplicated": 0},
                "source_text": null,
                "attr_info": {"inline": null, "rename": null, "public": true}
            },
            "global_kind": {"Static": {"mut": false}},
            "ty": {"Deduplicated": 4},
            "value": {"Deduplicated": 8}
        }));
        assert_eq!(static_gd.global_kind_str(), None);
        assert_eq!(
            static_gd.global_kind,
            GlobalKind::Static {
                is_mut: false,
                is_thread_local: false
            }
        );
        assert_eq!(static_gd.ty, Some(GlobalTy::Dedup(4)));
        assert_eq!(
            static_gd.const_expr(),
            Some(&serde_json::json!({"Deduplicated": 8}))
        );

        let adt = parse(serde_json::json!({
            "def_id": 2,
            "item_meta": {
                "name": [{"Ident": ["DynImplVtableDesc", 0]}],
                "span": {"Deduplicated": 0},
                "source_text": null,
                "attr_info": {"inline": null, "rename": null, "public": true}
            },
            "global_kind": {"Static": {"mut": false}},
            "ty": {"Adt": {"id": 7, "builtin": null}},
            "value": {"Value": [0, [{"Call": [{"kind": {"Fun": 1}}]}, null]]}
        }));
        assert_eq!(adt.ty, Some(GlobalTy::Adt(7)));
        assert_eq!(adt.init_fun_id(), Some(1));
    }

    #[test]
    fn trait_decl_methods_keep_name_default_and_inputs() {
        let td: TraitDecl = serde_json::from_value(serde_json::json!({
            "def_id": 0,
            "item_meta": {
                "name": [{"Ident": ["T", 0]}],
                "span": {"Deduplicated": 0},
                "source_text": null,
                "attr_info": {"inline": null, "rename": null, "public": true}
            },
            "methods": [
                null,
                {
                    "skip_binder": {
                        "name": "head",
                        "default": {"id": 3, "generics": {}},
                        "signature": {"inputs": [{"Adt": {"id": 0}}], "output": null}
                    }
                },
                {"skip_binder": {"name": "empty", "signature": {"inputs": []}}}
            ]
        }))
        .expect("TraitDecl parses");
        assert!(td.methods[0].name.is_none());
        assert_eq!(td.methods[1].name.as_deref(), Some("head"));
        assert_eq!(td.methods[1].default_id, Some(3));
        assert!(td.methods[1].has_inputs);
        assert_eq!(td.methods[2].name.as_deref(), Some("empty"));
        assert!(!td.methods[2].has_inputs);
        assert!(!td.has_consts);
        assert!(!td.has_types);
        assert_eq!(td.item_meta.lang_item, None);
    }

    #[test]
    fn trait_decl_keeps_item_presence_and_lang_item() {
        let meta = serde_json::json!({
            "name": [{"Ident": ["T", 0]}],
            "span": {"Deduplicated": 0},
            "source_text": null,
            "attr_info": {"inline": null, "rename": null, "public": true}
        });
        let sized: TraitDecl = serde_json::from_value(serde_json::json!({
            "def_id": 0,
            "item_meta": {
                "name": [{"Ident": ["Sized", 0]}],
                "span": {"Deduplicated": 0},
                "source_text": null,
                "attr_info": {"inline": null, "rename": null, "public": true},
                "lang_item": "Sized"
            },
            "methods": [],
            "consts": [],
            "types": []
        }))
        .expect("Sized TraitDecl parses");
        assert!(sized.methods.is_empty());
        assert!(!sized.has_consts);
        assert!(!sized.has_types);
        assert_eq!(sized.item_meta.lang_item.as_deref(), Some("Sized"));

        let mut pointee_meta = meta.clone();
        pointee_meta["lang_item"] = serde_json::Value::Null;
        let pointee: TraitDecl = serde_json::from_value(serde_json::json!({
            "def_id": 1,
            "item_meta": pointee_meta,
            "methods": [],
            "consts": [],
            "types": [{"skip_binder": {"name": "Metadata"}}]
        }))
        .expect("Pointee TraitDecl parses");
        assert!(!pointee.has_consts);
        assert!(pointee.has_types);
        assert_eq!(pointee.item_meta.lang_item, None);

        let with_const: TraitDecl = serde_json::from_value(serde_json::json!({
            "def_id": 2,
            "item_meta": meta,
            "methods": [],
            "consts": [null],
            "types": []
        }))
        .expect("const TraitDecl parses");
        assert!(with_const.has_consts);
        assert!(!with_const.has_types);
    }

    fn bb(kind: Value, is_cleanup: bool, term_span: u64) -> Value {
        let unwind = if is_cleanup { "Cleanup" } else { "Regular" };
        serde_json::json!({
            "statements": [],
            "terminator": {"span": span(term_span), "kind": kind},
            "kind": unwind
        })
    }

    fn call_term(target: u64, on_unwind: u64) -> Value {
        serde_json::json!({"Call": {
            "call": {
                "func": {"Regular": {"kind": {"Fun": 0}, "generics": {}}},
                "args": []}, "dest": {"kind": {"Local": 0}, "ty": {"Deduplicated": 0}},
            "target": target,
            "on_unwind": on_unwind
        }})
    }

    fn drop_term(target: u64, on_unwind: u64) -> Value {
        serde_json::json!({"Drop": {
            "place": {"kind": {"Local": 0}, "ty": {"Deduplicated": 0}},
            "fn_ptr": {"kind": {"Fun": 0}, "generics": {}},
            "target": target,
            "on_unwind": on_unwind
        }})
    }

    fn panic_term(on_unwind: u64) -> Value {
        serde_json::json!({"Panic": {
            "name": [
                {"Ident": ["core", 0]},
                {"Ident": ["panicking", 0]},
                {"Ident": ["panic_fmt", 0]}
            ],
            "on_unwind": on_unwind
        }})
    }

    fn call_edges(bb: &BasicBlock) -> (u64, u64) {
        let call = bb.terminator.kind_value().get("Call").unwrap();
        (
            call.get("target").and_then(Value::as_u64).unwrap(),
            call.get("on_unwind").and_then(Value::as_u64).unwrap(),
        )
    }

    fn drop_edges(bb: &BasicBlock) -> (u64, u64) {
        let drop = bb.terminator.kind_value().get("Drop").unwrap();
        (
            drop.get("target").and_then(Value::as_u64).unwrap(),
            drop.get("on_unwind").and_then(Value::as_u64).unwrap(),
        )
    }

    #[test]
    fn unstructured_keeps_cleanup_blocks_and_edges() {
        let decl = fun_decl_from_blocks(vec![
            bb(call_term(1, 3), false, 0),
            bb(drop_term(2, 4), false, 0),
            bb(serde_json::json!("Return"), false, 0),
            bb(drop_term(5, 6), true, 7),
            bb(serde_json::json!("UnwindResume"), true, 0),
            bb(serde_json::json!("UnwindResume"), true, 0),
            bb(serde_json::json!("UnwindTerminate"), true, 0),
        ]);
        let body = decl.unstructured().expect("Unstructured body");
        assert_eq!(body.body().len(), 7);
        assert_eq!(call_edges(&body.body()[0]), (1, 3));
        assert_eq!(drop_edges(&body.body()[1]), (2, 4));
        assert_eq!(
            body.body()[2].terminator.kind_value(),
            &serde_json::json!("Return")
        );
        assert!(body.body()[3].is_cleanup);
        assert_eq!(drop_edges(&body.body()[3]), (5, 6));
        assert!(matches!(
            body.body()[3].terminator.span,
            Some(SpanRef::Deduplicated(7))
        ));
        assert!(body.body()[4].is_cleanup);
        assert_eq!(
            body.body()[4].terminator.kind_value(),
            &serde_json::json!("UnwindResume")
        );
        assert!(body.body()[5].is_cleanup);
        assert_eq!(
            body.body()[6].terminator.kind_value(),
            &serde_json::json!("UnwindTerminate")
        );
    }

    /// Cleanup blocks that never name a `Global` stay as extracted, and a
    /// later block's promoted read is still spliced. Walking those cleanup
    /// terminators is not required to find the read.
    #[test]
    fn splice_skips_cleanup_blocks_without_a_global_read() {
        let span = serde_json::json!({"Deduplicated": 0});
        let meta = |name: serde_json::Value| {
            serde_json::json!({
                "name": name,
                "span": span,
                "source_text": null,
                "attr_info": {
                    "attributes": [],
                    "inline": null,
                    "rename": null,
                    "public": true
                },
                "is_local": true
            })
        };
        let local = |index: u64| {
            serde_json::json!({
                "index": index,
                "name": null,
                "span": span,
                "ty": {"Deduplicated": 0}
            })
        };
        let bb = |statements: serde_json::Value, kind: serde_json::Value, is_cleanup: bool| {
            let unwind = if is_cleanup { "Cleanup" } else { "Regular" };
            serde_json::json!({
                "statements": statements,
                "terminator": {"span": span, "kind": kind},
                "kind": unwind
            })
        };
        let assign_global = serde_json::json!({
            "span": span,
            "kind": {"Assign": [
                {"kind": {"Local": 1}, "ty": {"Deduplicated": 0}},
                {"Use": [
                    {"Read": {
                        "kind": {"Global": {"generics": null, "id": 0}},
                        "ty": {"Deduplicated": 0}
                    }},
                    null
                ]}
            ]}
        });
        let init_assign = serde_json::json!({
            "span": span,
            "kind": {"Assign": [
                {"kind": {"Local": 0}, "ty": {"Deduplicated": 0}},
                {"Use": [{"Const": null}, null]}
            ]}
        });
        let fun = |def_id: u64, name: serde_json::Value, body: serde_json::Value| {
            serde_json::json!({
                "def_id": def_id,
                "item_meta": meta(name),
                "signature": {
                    "is_unsafe": false,
                    "inputs": [],
                    "output": {"Deduplicated": 0}
                },
                "body": body
            })
        };
        let subject = serde_json::json!({
            "span": span,
            "locals": {"arg_count": 0, "locals": [local(0), local(1)]},
            "body": [
                bb(serde_json::json!([]), serde_json::json!({"Goto": {"target": 1}}), true),
                bb(serde_json::json!([]), serde_json::json!("UnwindResume"), true),
                bb(serde_json::json!([assign_global]), serde_json::json!("Return"), false),
                bb(serde_json::json!([]), serde_json::json!({"Goto": {"target": 1}}), true)
            ]
        });
        let init = serde_json::json!({
            "span": span,
            "locals": {"arg_count": 0, "locals": [local(0)]},
            "body": [
                bb(serde_json::json!([init_assign]), serde_json::json!("Return"), false)
            ]
        });
        let file = serde_json::json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [
                    fun(0, serde_json::json!([{"Ident": ["subject", 0]}]), serde_json::json!({"Unstructured": subject})),
                    fun(1, serde_json::json!([{"Ident": ["init", 0]}]), serde_json::json!({"Unstructured": init}))
                ],
                "global_decls": [{
                    "def_id": 0,
                    "item_meta": meta(serde_json::json!([{"Builtin": ["PromotedConst", 0]}])),
                    "global_kind": "AnonConst",
                    "value": [{"Call": [{"kind": {"Fun": 1}}]}]
                }, {
                    // Subject has 4 blocks so it is not inlinable, but collect_promoted_inits still parses it before the table is attached.
                    "def_id": 1,
                    "item_meta": meta(serde_json::json!([{"Builtin": ["PromotedConst", 1]}])),
                    "global_kind": "AnonConst",
                    "value": [{"Call": [{"kind": {"Fun": 0}}]}]
                }]
            }
        });
        let llbc = crate::Llbc::from_slice(file.to_string().as_bytes()).expect("fixture");
        let body = llbc
            .fn_by_id(0)
            .unwrap()
            .unstructured()
            .expect("subject body");
        assert_eq!(body.body().len(), 4);
        assert!(
            body.body()[0].is_cleanup && body.body()[1].is_cleanup && body.body()[3].is_cleanup
        );
        assert!(!body.body()[2].is_cleanup);
        assert_eq!(
            body.body()[0].terminator.kind_value(),
            &serde_json::json!({"Goto": {"target": 1}})
        );
        assert_eq!(
            body.body()[1].terminator.kind_value(),
            &serde_json::json!("UnwindResume")
        );
        assert_eq!(
            body.body()[3].terminator.kind_value(),
            &serde_json::json!({"Goto": {"target": 1}})
        );
        assert!(
            body.body()[2].statements.len() > 1,
            "promoted read should splice initializer statements"
        );
        assert!(
            body.body()[2]
                .statements
                .iter()
                .all(|st| !st.kind.get().contains("\"Global\"")),
            "promoted Global read should have been rewritten"
        );
    }

    fn str_literal_span() -> Value {
        serde_json::json!({"Deduplicated": 0})
    }

    fn str_literal_storage(live: bool, n: u64) -> Value {
        let span = str_literal_span();
        let kind = if live {
            serde_json::json!({"StorageLive": n})
        } else {
            serde_json::json!({"StorageDead": n})
        };
        serde_json::json!({"span": span, "kind": kind})
    }

    fn str_literal_assign_global_ref(local: u64) -> Value {
        let span = str_literal_span();
        serde_json::json!({
            "span": span,
            "kind": {"Assign": [
                {"kind": {"Local": local}, "ty": {"Deduplicated": 1269}},
                {"Ref": {
                    "place": {
                        "kind": {"Global": {"generics": null, "id": 0}},
                        "ty": {"Deduplicated": 30}
                    },
                    "kind": "Shared",
                    "ptr_metadata": {"Const": {"Deduplicated": 768}}
                }}
            ]}
        })
    }

    fn str_literal_assign_agg(agg_operands: Value) -> Value {
        let span = str_literal_span();
        serde_json::json!({
            "span": span,
            "kind": {"Assign": [
                {"kind": {"Local": 0}, "ty": {"Deduplicated": 1269}},
                {"Aggregate": ["Array", agg_operands]}
            ]}
        })
    }

    fn str_literal_llbc(n_locals: u64, statements: Vec<Value>) -> crate::Llbc {
        let span = str_literal_span();
        let meta = |name: serde_json::Value| {
            serde_json::json!({
                "name": name,
                "span": span,
                "source_text": null,
                "attr_info": {
                    "attributes": [],
                    "inline": null,
                    "rename": null,
                    "public": true
                },
                "is_local": true
            })
        };
        let local = |index: u64| {
            serde_json::json!({
                "index": index,
                "name": null,
                "span": span,
                "ty": {"Deduplicated": 1269}
            })
        };
        let locals: Vec<Value> = (0..n_locals).map(local).collect();
        let subject = serde_json::json!({
            "span": span,
            "locals": {"arg_count": 0, "locals": locals},
            "body": [{
                "statements": statements,
                "terminator": {"span": span, "kind": "Return"},
                "kind": "Regular"
            }]
        });
        let file = serde_json::json!({
            "charon_version": "t",
            "has_errors": false,
            "pad": [{"Value": [7, [{"Str": "abc"}, {"Deduplicated": 30}]]}],
            "translated": {
                "crate_name": "c",
                "fun_decls": [{
                    "def_id": 0,
                    "item_meta": meta(serde_json::json!([{"Ident": ["subject", 0]}])),
                    "signature": {
                        "is_unsafe": false,
                        "inputs": [],
                        "output": {"Deduplicated": 1269}
                    },
                    "body": {"Unstructured": subject}
                }],
                "global_decls": [{
                    "def_id": 0,
                    "item_meta": meta(serde_json::json!([{"Builtin": ["PromotedConst", 0]}])),
                    "global_kind": "AnonConst",
                    "value": {"Deduplicated": 7}
                }]
            }
        });
        crate::Llbc::from_slice(file.to_string().as_bytes()).expect("fixture")
    }

    fn str_literal_global_borrow_llbc(agg_operands: Value) -> crate::Llbc {
        str_literal_llbc(
            2,
            vec![
                str_literal_storage(true, 1),
                str_literal_assign_global_ref(1),
                str_literal_assign_agg(agg_operands),
                str_literal_storage(false, 1),
            ],
        )
    }

    fn str_literal_global_borrow_fixture() -> crate::Llbc {
        str_literal_global_borrow_llbc(serde_json::json!([{
            "Move": {"kind": {"Local": 1}, "ty": {"Deduplicated": 1269}}
        }]))
    }

    fn str_literal_copied_twice_fixture() -> crate::Llbc {
        let place = serde_json::json!({"kind": {"Local": 1}, "ty": {"Deduplicated": 1269}});
        str_literal_global_borrow_llbc(serde_json::json!([
            {"Read": place.clone()},
            {"Read": place}
        ]))
    }

    fn str_literal_two_once_used_temps_fixture() -> crate::Llbc {
        let place =
            |n: u64| serde_json::json!({"kind": {"Local": n}, "ty": {"Deduplicated": 1269}});
        str_literal_llbc(
            3,
            vec![
                str_literal_storage(true, 1),
                str_literal_assign_global_ref(1),
                str_literal_storage(true, 2),
                str_literal_assign_global_ref(2),
                str_literal_assign_agg(serde_json::json!([
                    {"Move": place(1)},
                    {"Move": place(2)}
                ])),
                str_literal_storage(false, 1),
                str_literal_storage(false, 2),
            ],
        )
    }

    fn assert_str_literal_const_assign(llbc: &crate::Llbc, body: &Unstructured) {
        assert!(llbc.global_by_id(0).is_none());
        assert_eq!(body.body()[0].statements.len(), 1);
        match body.body()[0].statements[0].stmt_kind().expect("typed") {
            StmtKind::Assign(place, Rvalue::Aggregate(_, operands)) => {
                assert!(matches!(place.kind, PlaceKind::Local(0)));
                assert_eq!(operands.len(), 1);
                match &operands[0] {
                    Operand::Const(c) => {
                        assert_eq!(
                            llbc.const_expr_literal(c),
                            Some(serde_json::json!({"Str": "abc"}))
                        );
                    }
                    other => panic!("expected Operand::Const, got {other:?}"),
                }
            }
            other => panic!("expected Assign(Local(0), Aggregate(_, [Const])), got {other:?}"),
        }
    }

    /// Charon 0.1.301 emits a `&str` literal as a shared borrow of an
    /// `AnonConst` `PromotedConst` global whose `value` is a deduplicated
    /// `Str` constant. The reader presents that as an inline `const`.
    #[test]
    fn str_literal_global_borrow_reads_as_const() {
        let llbc = str_literal_global_borrow_fixture();
        assert!(llbc.global_by_id(0).is_none());
        let body = llbc
            .fn_by_id(0)
            .unwrap()
            .unstructured()
            .expect("subject body");
        assert_str_literal_const_assign(&llbc, &body);
    }

    #[test]
    fn rewrite_str_literal_reads_on_a_separately_parsed_body() {
        let llbc = str_literal_global_borrow_fixture();
        let fd = llbc.fn_by_id(0).unwrap();
        let raw = fd
            .body
            .as_ref()
            .unwrap()
            .with_json(|s| serde_json::from_str::<serde_json::Value>(s).expect("raw body"));
        let mut u = serde_json::from_value::<Unstructured>(raw["Unstructured"].clone())
            .expect("unstructured");
        match u.body()[0].statements[1].stmt_kind().expect("typed") {
            StmtKind::Assign(_, Rvalue::Ref { .. }) => {}
            other => panic!("expected Assign(_, Ref {{ .. }}), got {other:?}"),
        }
        fd.rewrite_str_literal_reads(&mut u);
        assert_str_literal_const_assign(&llbc, &u);
    }

    #[test]
    fn str_literal_copied_twice_is_not_forwarded() {
        let llbc = str_literal_copied_twice_fixture();
        let body = llbc
            .fn_by_id(0)
            .unwrap()
            .unstructured()
            .expect("subject body");
        let mut saw_def = false;
        let mut saw_agg = false;
        for stmt in &body.body()[0].statements {
            match stmt.stmt_kind().expect("typed") {
                StmtKind::StorageLive(1) | StmtKind::StorageDead(1) => {}
                StmtKind::Assign(place, Rvalue::Use(Operand::Const(expr), _)) => {
                    assert!(matches!(place.kind, PlaceKind::Local(1)));
                    assert_eq!(
                        llbc.const_expr_literal(&expr),
                        Some(serde_json::json!({"Str": "abc"}))
                    );
                    saw_def = true;
                }
                StmtKind::Assign(place, Rvalue::Aggregate(_, operands)) => {
                    assert!(matches!(place.kind, PlaceKind::Local(0)));
                    assert_eq!(operands.len(), 2);
                    for op in &operands {
                        match op {
                            Operand::Copy(p) => {
                                assert!(matches!(p.kind, PlaceKind::Local(1)));
                            }
                            other => panic!("expected Copy(_1), got {other:?}"),
                        }
                    }
                    saw_agg = true;
                }
                other => panic!("unexpected statement {other:?}"),
            }
        }
        assert!(saw_def, "defining _1 = Use(Const(..)) should remain");
        assert!(saw_agg, "aggregate of Copy(_1) should remain");
    }

    #[test]
    fn str_literal_two_once_used_temps_same_block_are_forwarded() {
        let llbc = str_literal_two_once_used_temps_fixture();
        let body = llbc
            .fn_by_id(0)
            .unwrap()
            .unstructured()
            .expect("subject body");
        assert_eq!(body.body()[0].statements.len(), 1);
        match body.body()[0].statements[0].stmt_kind().expect("typed") {
            StmtKind::Assign(place, Rvalue::Aggregate(_, operands)) => {
                assert!(matches!(place.kind, PlaceKind::Local(0)));
                assert_eq!(operands.len(), 2);
                for op in &operands {
                    match op {
                        Operand::Const(c) => {
                            assert_eq!(
                                llbc.const_expr_literal(c),
                                Some(serde_json::json!({"Str": "abc"}))
                            );
                        }
                        other => panic!("expected Operand::Const, got {other:?}"),
                    }
                }
            }
            other => {
                panic!("expected Assign(Local(0), Aggregate(_, [Const, Const])), got {other:?}")
            }
        }
    }

    #[test]
    fn unstructured_body_without_cleanup_blocks_is_unchanged() {
        let decl = fun_decl_from_blocks(vec![
            serde_json::json!({
                "statements": [],
                "kind": "Regular",
                "terminator": {"span": span(0), "kind": call_term(1, 2)}
            }),
            serde_json::json!({
                "statements": [],
                "kind": "Regular",
                "terminator": {"span": span(0), "kind": drop_term(2, 2)}
            }),
            serde_json::json!({
                "statements": [],
                "kind": "Regular",
                "terminator": {"span": span(0), "kind": "Return"}
            }),
        ]);
        let body = decl.unstructured().expect("Unstructured body");
        assert_eq!(body.body().len(), 3);
        assert_eq!(call_edges(&body.body()[0]), (1, 2));
        assert_eq!(drop_edges(&body.body()[1]), (2, 2));
        assert_eq!(
            body.body()[2].terminator.kind_value(),
            &serde_json::json!("Return")
        );
    }

    /// Darwin Charon 0.1.298 emits a pointer-identity Switch arm as a
    /// `Ref` / `DynTrait` place, not a ConstantExpr literal. Keep that
    /// JSON as `SwitchInt` so `lower_niche_option_switch` can close it
    /// as a `ptr_nonzero` If (`rptr.py` `rtype_bool`); decode must not
    /// fail and drop the function.
    #[test]
    fn a_pointer_identity_switch_arm_decodes() {
        let doc = r#"{"charon_version":"t","has_errors":false,
            "translated":{"crate_name":"c","fun_decls":[]}}"#;
        let llbc = crate::Llbc::from_slice(doc.as_bytes()).expect("fixture parses");
        let kind = serde_json::json!({
            "Switch": {
                "data": {
                    "scrutinee": {
                        "Value": {"Read": {"kind": {"Local": 0}, "ty": {"Deduplicated": 3}}}
                    },
                    "branches": [[
                        {"Ref": [{"Body": 18}, {"DynTrait": {"id": 0}}, "Mut"]},
                        1
                    ]],
                    "fallback": 0
                },
                "branches": [2, 5]
            }
        });
        let term = decode_term_kind(
            &serde_json::value::to_raw_value(&kind).expect("a JSON value serializes"),
            &llbc,
        )
        .expect("Ref arm decodes");
        match term {
            TermKind::Switch {
                targets: SwitchTargets::SwitchInt(_, arms, default),
                ..
            } => {
                assert_eq!(default, 2, "fallback maps through branches[0]");
                assert_eq!(arms.len(), 1);
                assert!(arms[0].0.get("Ref").is_some(), "Ref arm is kept");
                assert_eq!(arms[0].1, 5, "arm target maps through branches[1]");
            }
            other => panic!("expected SwitchInt Ref arm: {other:?}"),
        }
    }

    #[test]
    fn panic_terminator_matches_charon_json() {
        let kind: TermKind = serde_json::from_value(panic_term(5)).expect("Panic JSON decodes");
        match kind {
            TermKind::Panic {
                name,
                call,
                on_unwind,
            } => {
                assert!(call.is_none());
                assert_eq!(on_unwind, 5);
                assert_eq!(
                    name.expect("legacy name"),
                    serde_json::json!([
                        {"Ident": ["core", 0]},
                        {"Ident": ["panicking", 0]},
                        {"Ident": ["panic_fmt", 0]}
                    ])
                );
            }
            other => panic!("expected Panic, got {other:?}"),
        }
    }

    #[test]
    fn panic_call_terminator_matches_charon_325_json() {
        // charon::ullbc_ast::TerminatorKind::Panic retains the Call, not
        // only the panic function's name (reconstruct_panic_calls::Transform).
        let call = serde_json::json!({
            "func": {"Regular": {"kind": {"Fun": 9}, "generics": {
                "regions": [], "types": [], "const_generics": [], "trait_refs": []
            }}},
            "args": [{"Move": {"kind": {"Local": 4}, "ty": {"Deduplicated": 11}}}],
            "safety": "Inherit"
        });
        let decl = fun_decl_from_blocks(vec![
            bb(
                serde_json::json!({"Panic": {"call": call, "on_unwind": 2}}),
                false,
                0,
            ),
            bb(serde_json::json!("Return"), false, 0),
            bb(serde_json::json!("UnwindResume"), true, 0),
        ]);
        let llbc = crate::Llbc::from_slice(
            br#"{"charon_version":"0.1.325","has_errors":false,
                "translated":{"crate_name":"c","fun_decls":[]}}"#,
        )
        .unwrap();
        let body = strip_cleanup_blocks(decl.unstructured().expect("Unstructured body"));
        match body.body()[0].term(&llbc).expect("Panic call decodes") {
            TermKind::Panic {
                name,
                call: decoded,
                on_unwind,
            } => {
                assert!(name.is_none());
                assert_eq!(decoded.expect("panic Call"), call);
                assert_eq!(on_unwind, 2);
            }
            other => panic!("expected Panic, got {other:?}"),
        }
    }

    #[test]
    fn unwind_terminate_reads_current_and_legacy_shapes() {
        // charon::ullbc_ast::TerminatorKind::UnwindTerminate now carries
        // UnwindTerminateReason and FunDeclRef. Lowering needs only the exit.
        for reason in ["Abi", "InCleanup"] {
            let term: TermKind = serde_json::from_value(serde_json::json!({
                "UnwindTerminate": [reason, {"id": 10, "generics": {
                    "regions": [], "types": [], "const_generics": [], "trait_refs": []
                }}]
            }))
            .expect("current terminating unwind decodes");
            assert!(matches!(term, TermKind::UnwindTerminate));
        }
        let term: TermKind =
            serde_json::from_str("\"UnwindTerminate\"").expect("legacy terminating unwind decodes");
        assert!(matches!(term, TermKind::UnwindTerminate));
    }

    #[test]
    fn strip_cleanup_blocks_rewrites_panic_unwind_edges() {
        let decl = fun_decl_from_blocks(vec![
            bb(panic_term(2), false, 0),
            bb(serde_json::json!("Return"), false, 0),
            bb(drop_term(3, 3), true, 7),
            bb(serde_json::json!("UnwindResume"), true, 0),
        ]);
        // FunDecl::unstructured keeps cleanup blocks. The public strip
        // still rewrites a Panic on_unwind onto the terminal resume.
        let body = strip_cleanup_blocks(decl.unstructured().expect("Unstructured body"));
        assert_eq!(body.body().len(), 3);
        let panic = body.body()[0].terminator.kind_value().get("Panic").unwrap();
        assert_eq!(panic.get("on_unwind").and_then(Value::as_u64).unwrap(), 2);
        assert_eq!(
            body.body()[1].terminator.kind_value(),
            &serde_json::json!("Return")
        );
        assert_eq!(
            body.body()[2].terminator.kind_value(),
            &serde_json::json!("UnwindResume")
        );
    }

    fn local_at(index: u64) -> Value {
        serde_json::json!({
            "index": index,
            "name": null,
            "span": span(0),
            "ty": {"Deduplicated": 0}
        })
    }

    fn parse_unstructured(arg_count: u64, locals: Vec<Value>, blocks: Vec<Value>) -> Unstructured {
        serde_json::from_value(serde_json::json!({
            "span": span(0),
            "locals": {"arg_count": arg_count, "locals": locals},
            "body": blocks
        }))
        .expect("Unstructured fixture parses")
    }

    fn stmt_assign(kind: Value) -> Value {
        serde_json::json!({
            "span": span(0),
            "kind": kind
        })
    }

    /// `BaseInliner.inline_once`: a 1-arg callee `_0 = move _1; Return`
    /// splices into a caller `[ret, a]` Call site.
    #[test]
    fn splice_call_site_inlines_callee_blocks_and_locals() {
        let place = |i: u64| serde_json::json!({"kind": {"Local": i}, "ty": {"Deduplicated": 0}});
        let mut caller = parse_unstructured(
            1,
            vec![local_at(0), local_at(1)],
            vec![
                bb(
                    serde_json::json!({"Call": {
                        "call": {
                            "func": {"Regular": {"kind": {"Fun": 0}, "generics": {}}},
                            "args": [{"Move": place(1)}]
                        },
                        "dest": place(0),
                        "target": 1,
                        "on_unwind": 2
                    }}),
                    false,
                    0,
                ),
                bb(serde_json::json!("Return"), false, 0),
            ],
        );
        let callee = parse_unstructured(
            1,
            vec![local_at(0), local_at(1)],
            vec![serde_json::json!({
                "statements": [stmt_assign(serde_json::json!({
                    "Assign": [
                        place(0),
                        {"Use": [{"Move": place(1)}, "No"]}
                    ]
                }))],
                "terminator": {"span": span(0), "kind": "Return"},
                "kind": "Regular"
            })],
        );
        splice_call_site(&mut caller, 0, &callee).expect("splice");
        assert_eq!(caller.locals.locals.len(), 4);
        assert_eq!(caller.locals.arg_count, 1);
        assert_eq!(
            caller.body()[0].terminator.kind_value(),
            &serde_json::json!({"Goto": {"target": 2}})
        );
        assert!(
            caller.body()[0].statements.iter().any(|st| {
                st.kind_value()
                    .get("Assign")
                    .and_then(|a| a.get(0))
                    .and_then(|p| p.get("kind"))
                    .and_then(|k| k.get("Local"))
                    == Some(&serde_json::json!(3))
            }),
            "argument assignment should target local 3"
        );
        let appended = &caller.body()[2];
        let ret_assign = appended
            .statements
            .iter()
            .map(|st| st.kind_value())
            .find(|kind| {
                kind.get("Assign")
                    .and_then(|a| a.get(0))
                    .and_then(|p| p.get("kind"))
                    .and_then(|k| k.get("Local"))
                    == Some(&serde_json::json!(0))
            })
            .expect("appended block assigns the caller dest");
        assert_eq!(
            ret_assign
                .get("Assign")
                .and_then(|a| a.get(1))
                .and_then(|u| u.get("Use"))
                .and_then(|u| u.get(0))
                .and_then(|op| op.get("Move"))
                .and_then(|p| p.get("kind"))
                .and_then(|k| k.get("Local")),
            Some(&serde_json::json!(2))
        );
        assert_eq!(
            appended.terminator.kind_value(),
            &serde_json::json!({"Goto": {"target": 1}})
        );
    }

    #[test]
    fn has_unstructured_body_matches_unstructured() {
        let with_body = fun_decl_from_blocks(vec![bb(serde_json::json!("Return"), false, 0)]);
        assert_eq!(
            with_body.has_unstructured_body(),
            with_body.unstructured().is_some()
        );
        assert!(with_body.has_unstructured_body());

        let no_body = parse_fun_decl(serde_json::json!({"body": null}));
        assert_eq!(
            no_body.has_unstructured_body(),
            no_body.unstructured().is_some()
        );
        assert!(!no_body.has_unstructured_body());

        let structured = parse_fun_decl(serde_json::json!({"body": {"Structured": {}}}));
        assert_eq!(
            structured.has_unstructured_body(),
            structured.unstructured().is_some()
        );
        assert!(!structured.has_unstructured_body());
    }

    #[test]
    fn raw_object_first_key_is_unstructured() {
        assert!(raw_object_first_key_is(
            r#"{"Unstructured":{}}"#,
            "Unstructured"
        ));
        assert!(raw_object_first_key_is(
            r#"{ "Unstructured" : {"a":1} }"#,
            "Unstructured"
        ));
        assert!(!raw_object_first_key_is(
            r#"{"Structured":{}}"#,
            "Unstructured"
        ));
        assert!(!raw_object_first_key_is(r#""Opaque""#, "Unstructured"));
        assert!(!raw_object_first_key_is(
            r#"{"UnstructuredX":{}}"#,
            "Unstructured"
        ));
        assert!(!raw_object_first_key_is(r#"{}"#, "Unstructured"));
    }

    #[test]
    fn body_structs_keep_decode_caches_out_of_line() {
        assert!(
            std::mem::size_of::<Statement>() <= 128,
            "{}",
            std::mem::size_of::<Statement>()
        );
        assert!(
            std::mem::size_of::<BasicBlock>() <= 192,
            "{}",
            std::mem::size_of::<BasicBlock>()
        );
    }

    #[test]
    fn raw_variant_name_and_fun_ids_ignore_whitespace() {
        assert_eq!(raw_variant_name("\"Return\""), Some("Return"));
        assert_eq!(raw_variant_name(" { \"Call\" : {} }"), Some("Call"));
        assert_eq!(raw_variant_name("12"), None);
        assert_eq!(
            raw_fun_ids(br#"{"Fun": 7, "x": {"Fun":12}}"#).collect::<Vec<_>>(),
            vec![7, 12]
        );
    }

    fn checked_binop_call_block(target: u64, on_unwind: u64) -> Value {
        serde_json::json!({
            "statements": [],
            "kind": "Regular",
            "terminator": {
                "span": span(0),
                "kind": {
                    "Call": {
                        "call": {
                            "func": {"Regular": {"kind": {"Fun": 7}, "generics": {}}},
                            "args": [
                                {"Read": {"kind": {"Local": 1}, "ty": {"Deduplicated": 0}}},
                                {"Read": {"kind": {"Local": 2}, "ty": {"Deduplicated": 0}}}
                            ]
                        },
                        "dest": {"kind": {"Local": 3}, "ty": {"Deduplicated": 1}},
                        "target": target,
                        "on_unwind": on_unwind
                    }
                }
            }
        })
    }

    fn overflow_assert_block(target: u64, on_unwind: u64) -> Value {
        serde_json::json!({
            "statements": [],
            "kind": "Regular",
            "terminator": {
                "span": span(0),
                "kind": {
                    "Assert": {
                        "assert": {
                            "cond": {"Read": {"kind": {"Local": 3}, "ty": {"Deduplicated": 1}}},
                            "expected": false,
                            "check_kind": null
                        },
                        "target": target,
                        "on_unwind": on_unwind
                    }
                }
            }
        })
    }

    #[test]
    fn rewrite_checked_binop_calls_restores_assign_and_assert() {
        let mut decl = fun_decl_from_blocks(vec![
            checked_binop_call_block(1, 3),
            overflow_assert_block(2, 3),
            bb(serde_json::json!("Return"), false, 0),
            bb(serde_json::json!("UnwindResume"), true, 0),
        ]);
        let mut body = decl.unstructured().expect("Unstructured body");
        decl.checked_binop_calls = Some(Arc::<[(u64, &'static str)]>::from([(7u64, "AddChecked")]));
        decl.rewrite_checked_binop_calls(&mut body);
        assert_eq!(body.body()[0].statements.len(), 1);
        match body.body()[0].statements[0].stmt_kind().expect("typed") {
            StmtKind::Assign(_, Rvalue::BinaryOp(op, _, _)) => {
                assert_eq!(op, serde_json::json!("AddChecked"));
            }
            other => panic!("expected Assign(_, BinaryOp(AddChecked, ..)), got {other:?}"),
        }
        assert!(
            body.body()[0]
                .terminator
                .kind_value()
                .get("Assert")
                .is_some(),
            "bb0 terminator should be the target Assert"
        );
        assert_eq!(body.body().len(), 3);
        let assert = body.body()[0]
            .terminator
            .kind_value()
            .get("Assert")
            .unwrap();
        assert_eq!(assert.get("target").and_then(Value::as_u64), Some(1));
        assert_eq!(assert.get("on_unwind").and_then(Value::as_u64), Some(2));
        assert_eq!(
            body.body()[1].terminator.kind_value(),
            &serde_json::json!("Return")
        );
        assert_eq!(
            body.body()[2].terminator.kind_value(),
            &serde_json::json!("UnwindResume")
        );
    }

    #[test]
    fn rewrite_checked_binop_calls_jumps_to_a_following_intrinsic_call() {
        let blocks = vec![
            checked_binop_call_block(1, 4),
            checked_binop_call_block(2, 4),
            overflow_assert_block(3, 4),
            bb(serde_json::json!("Return"), false, 0),
            bb(serde_json::json!("UnwindResume"), true, 0),
        ];
        let fixture_len = blocks.len();
        let mut decl = fun_decl_from_blocks(blocks);
        let mut body = decl.unstructured().expect("Unstructured body");
        decl.checked_binop_calls = Some(Arc::<[(u64, &'static str)]>::from([(7u64, "AddChecked")]));
        decl.rewrite_checked_binop_calls(&mut body);
        assert_eq!(body.body()[0].statements.len(), 1);
        match body.body()[0].statements[0].stmt_kind().expect("typed") {
            StmtKind::Assign(_, Rvalue::BinaryOp(op, _, _)) => {
                assert_eq!(op, serde_json::json!("AddChecked"));
            }
            other => panic!("expected Assign(_, BinaryOp(AddChecked, ..)), got {other:?}"),
        }
        assert_eq!(
            body.body()[0].terminator.kind_value(),
            &serde_json::json!({"Goto": {"target": 1}})
        );
        assert_eq!(body.body()[1].statements.len(), 1);
        match body.body()[1].statements[0].stmt_kind().expect("typed") {
            StmtKind::Assign(_, Rvalue::BinaryOp(op, _, _)) => {
                assert_eq!(op, serde_json::json!("AddChecked"));
            }
            other => panic!("expected Assign(_, BinaryOp(AddChecked, ..)), got {other:?}"),
        }
        assert!(
            body.body()[1]
                .terminator
                .kind_value()
                .get("Assert")
                .is_some(),
            "bb1 terminator should be the target Assert"
        );
        assert_eq!(body.body().len(), fixture_len - 1);
        let return_idx = body
            .body()
            .iter()
            .position(|bb| bb.terminator.kind_value() == &serde_json::json!("Return"))
            .expect("Return block");
        assert_eq!(
            body.body()[1]
                .terminator
                .kind_value()
                .get("Assert")
                .and_then(|a| a.get("target"))
                .and_then(Value::as_u64),
            Some(return_idx as u64)
        );
    }

    #[test]
    fn rewrite_checked_binop_calls_keeps_a_shared_assert_block() {
        let mut decl = fun_decl_from_blocks(vec![
            checked_binop_call_block(1, 4),
            overflow_assert_block(2, 4),
            bb(serde_json::json!("Return"), false, 0),
            bb(serde_json::json!({"Goto": {"target": 1}}), false, 0),
            bb(serde_json::json!("UnwindResume"), true, 0),
        ]);
        let mut body = decl.unstructured().expect("Unstructured body");
        let fixture_len = body.body().len();
        decl.checked_binop_calls = Some(Arc::<[(u64, &'static str)]>::from([(7u64, "AddChecked")]));
        decl.rewrite_checked_binop_calls(&mut body);
        assert_eq!(body.body()[0].statements.len(), 1);
        match body.body()[0].statements[0].stmt_kind().expect("typed") {
            StmtKind::Assign(_, Rvalue::BinaryOp(op, _, _)) => {
                assert_eq!(op, serde_json::json!("AddChecked"));
            }
            other => panic!("expected Assign(_, BinaryOp(AddChecked, ..)), got {other:?}"),
        }
        assert!(
            body.body()[0]
                .terminator
                .kind_value()
                .get("Assert")
                .is_some(),
            "bb0 terminator should be a copy of the target Assert"
        );
        assert_eq!(body.body().len(), fixture_len);
        assert_eq!(
            body.body()[3].terminator.kind_value(),
            &serde_json::json!({"Goto": {"target": 1}})
        );
    }

    #[test]
    fn rewrite_checked_binop_calls_looks_up_the_callee_id() {
        let call_block = serde_json::json!({
            "statements": [],
            "kind": "Regular",
            "terminator": {
                "span": span(0),
                "kind": {
                    "Call": {
                        "call": {
                            "func": {"Regular": {"kind": {"Fun": 9}, "generics": {}}},
                            "args": [
                                {"Const": [{"FnDef": {"kind": {"Fun": 7}, "generics": {}}}, {"Deduplicated": 0}]},
                                {"Read": {"kind": {"Local": 2}, "ty": {"Deduplicated": 0}}}
                            ]
                        },
                        "dest": {"kind": {"Local": 3}, "ty": {"Deduplicated": 1}},
                        "target": 1,
                        "on_unwind": 2
                    }
                }
            }
        });
        let mut decl = fun_decl_from_blocks(vec![
            call_block,
            overflow_assert_block(2, 3),
            bb(serde_json::json!("Return"), false, 0),
            bb(serde_json::json!("UnwindResume"), true, 0),
        ]);
        let mut body = decl.unstructured().expect("Unstructured body");
        decl.checked_binop_calls = Some(Arc::<[(u64, &'static str)]>::from([
            (7u64, "AddChecked"),
            (9u64, "MulChecked"),
        ]));
        decl.rewrite_checked_binop_calls(&mut body);
        assert_eq!(body.body()[0].statements.len(), 1);
        match body.body()[0].statements[0].stmt_kind().expect("typed") {
            StmtKind::Assign(_, Rvalue::BinaryOp(op, _, _)) => {
                assert_eq!(op, serde_json::json!("MulChecked"));
            }
            other => panic!("expected Assign(_, BinaryOp(MulChecked, ..)), got {other:?}"),
        }
    }

    #[test]
    fn project_first_arg_local_name_handles_key_orders_and_edges() {
        let with_body = |body: Value| {
            let mut decl = fun_decl_from_blocks(vec![]);
            decl.body = Some(crate::RawBody::from_value(&body));
            decl.first_arg_local_name()
        };
        assert_eq!(
            with_body(serde_json::json!({
                "Unstructured": {
                    "locals": {
                        "arg_count": 1,
                        "locals": [{"name": null}, {"name": "self"}]
                    },
                    "body": []
                }
            })),
            Some("self".to_string())
        );
        assert_eq!(
            with_body(serde_json::json!({
                "Unstructured": {
                    "body": [],
                    "locals": {
                        "locals": [{"name": null}, {"name": "payload"}, {"name": "tmp"}],
                        "arg_count": 1
                    }
                }
            })),
            Some("payload".to_string())
        );
        assert_eq!(
            with_body(serde_json::json!({
                "Unstructured": {
                    "locals": {
                        "arg_count": 0,
                        "locals": [{"name": null}, {"name": "self"}]
                    },
                    "body": []
                }
            })),
            None
        );
        assert_eq!(
            with_body(serde_json::json!({
                "Unstructured": {
                    "locals": {
                        "arg_count": 1,
                        "locals": [{"name": null}]
                    },
                    "body": []
                }
            })),
            None
        );
        assert_eq!(
            with_body(serde_json::json!({
                "Unstructured": {
                    "locals": {
                        "arg_count": 1,
                        "locals": [{"name": null}, {"name": null}]
                    },
                    "body": []
                }
            })),
            None
        );
    }

    #[test]
    fn storage_stmt_local_id_matches_canonical_compact_json() {
        assert_eq!(storage_stmt_local_id(r#"{"StorageLive":0}"#), Some(0));
        assert_eq!(storage_stmt_local_id(r#"{"StorageDead":42}"#), Some(42));
        assert_eq!(storage_stmt_local_id(r#"{"StorageLive":01}"#), None);
        assert_eq!(storage_stmt_local_id(r#"{"StorageLive": 1}"#), None);
        assert_eq!(storage_stmt_local_id(r#"{"Assign":[]}"#), None);
    }

    #[test]
    fn remap_raw_term_kind_block_indices_matches_value_fallback() {
        let old_to_new = vec![Some(0), None, Some(1), Some(2), Some(3)];
        let cases = [
            serde_json::json!({"Goto": {"target": 2}}),
            serde_json::json!({"Call": {"call": {"func": 7}, "target": 3, "on_unwind": 4}}),
            serde_json::json!({"Assert": {"cond": {"Copy": 1}, "expected": true, "target": 2, "on_unwind": 4}}),
            serde_json::json!({"Switch": {"discr": {"Copy": 1}, "targets": {"If": [2, 3]}}}),
            serde_json::json!({"Switch": {"discr": {"Copy": 1}, "branches": [2, 4], "targets": {"SwitchInt": ["U8", [["0", 2], ["1", 3]], 4]}}}),
            serde_json::json!("Return"),
        ];
        for case in cases {
            let raw = serde_json::to_string(&case).unwrap();
            let mut visited = Vec::new();
            assert!(visit_raw_term_kind_block_indices(&raw, |idx| visited.push(idx)));
            let mut expected = case.clone();
            let mut exp_visited = Vec::new();
            let mut exp_changed = false;
            for_each_term_kind_block_index(&mut expected, &mut |slot| {
                if let Some(idx) = slot.as_u64() {
                    exp_visited.push(idx);
                }
                let before = slot.as_u64();
                remap_u64_slot(slot, &old_to_new, u64::MAX);
                if slot.as_u64() != before {
                    exp_changed = true;
                }
            });
            visited.sort_unstable();
            exp_visited.sort_unstable();
            assert_eq!(visited, exp_visited, "visited mismatch for {raw}");
            if raw_term_kind_is_targetless(&raw) {
                assert!(!exp_changed);
                continue;
            }
            let (rewritten, changed) =
                remap_raw_term_kind_block_indices(&raw, &old_to_new, u64::MAX)
                    .expect("raw remap succeeds");
            assert_eq!(changed, exp_changed, "changed mismatch for {raw}");
            let got: Value = serde_json::from_str(&rewritten).unwrap();
            assert_eq!(got, expected, "remapped mismatch for {raw}");
        }
    }

    #[test]
    fn duplicate_return_copies_return_block_into_goto_predecessors() {
        let decl = fun_decl_from_blocks(vec![
            bb(serde_json::json!({"Goto": {"target": 3}}), false, 0),
            bb(serde_json::json!({"Goto": {"target": 5}}), false, 0),
            serde_json::json!({
                "statements": [{
                    "span": span(0),
                    "kind": {"StorageLive": 1}
                }],
                "kind": "Regular",
                "terminator": {
                    "span": span(0),
                    "kind": {"Goto": {"target": 4}}
                }
            }),
            bb(serde_json::json!("Return"), false, 0),
            serde_json::json!({
                "statements": [{
                    "span": span(0),
                    "kind": {"StorageLive": 0}
                }],
                "kind": "Regular",
                "terminator": {
                    "span": span(0),
                    "kind": "Return"
                }
            }),
            bb(serde_json::json!("UnwindResume"), false, 0),
        ]);
        let mut body = decl.unstructured().expect("Unstructured body");
        duplicate_return(&mut body);
        assert_eq!(
            body.body()[0].terminator.kind_value(),
            &serde_json::json!("Return")
        );
        assert_eq!(
            body.body()[1].terminator.kind_value(),
            &serde_json::json!({"Goto": {"target": 5}})
        );
        assert_eq!(
            body.body()[2].terminator.kind_value(),
            &serde_json::json!("Return")
        );
        match body.body()[2]
            .statements
            .last()
            .expect("copied statement")
            .stmt_kind()
            .expect("typed")
        {
            StmtKind::StorageLive(0) => {}
            other => panic!("expected copied StorageLive(0), got {other:?}"),
        }
        assert_eq!(
            body.body()[3].terminator.kind_value(),
            &serde_json::json!("Return")
        );
        assert_eq!(body.body().len(), 6);
    }

    #[test]
    fn cached_unique_local_defs_clears_on_clone_and_body_mut() {
        let decl = fun_decl_from_blocks(vec![bb(serde_json::json!("Return"), false, 0)]);
        let mut body = decl.unstructured().expect("Unstructured body");
        let calls = std::cell::Cell::new(0usize);
        let init = || {
            calls.set(calls.get() + 1);
            vec![UniqueLocalDef::Call { bb: 0 }]
        };
        assert_eq!(
            body.cached_unique_local_defs(init),
            &[UniqueLocalDef::Call { bb: 0 }]
        );
        assert_eq!(
            body.cached_unique_local_defs(init),
            &[UniqueLocalDef::Call { bb: 0 }]
        );
        assert_eq!(calls.get(), 1);

        let cloned = body.clone();
        assert_eq!(cloned.cached_unique_local_defs(init).len(), 1);
        assert_eq!(calls.get(), 2);

        let _ = body.body_mut();
        assert_eq!(body.cached_unique_local_defs(init).len(), 1);
        assert_eq!(calls.get(), 3);
    }

    #[test]
    fn unstructured_locals_and_terms_matches_full_and_skips_call_free_body() {
        let llbc = crate::Llbc::from_slice(
            br#"{"charon_version":"t","has_errors":false,"translated":{"crate_name":"c","fun_decls":[]}}"#,
        )
        .expect("llbc");
        let call_term = serde_json::json!({
            "Call": {
                "call": {
                    "func": {"Regular": {"kind": {"Fun": 7}, "generics": {}}},
                    "args": []
                },
                "dest": {"kind": {"Local": 0}, "ty": {"Deduplicated": 0}},
                "target": 1,
                "on_unwind": 1
            }
        });
        let mut with_call_bb = bb(call_term, false, 0);
        with_call_bb["statements"] = serde_json::json!([
            {"kind": {"StorageLive": 0}, "span": span(0)}
        ]);
        let with_call = fun_decl_from_blocks(vec![
            with_call_bb,
            bb(serde_json::json!("Return"), false, 0),
        ]);
        let full = with_call.unstructured().expect("full body");
        let slim = with_call
            .unstructured_locals_and_terms()
            .expect("slim body with call");
        assert_eq!(slim.locals.arg_count, full.locals.arg_count);
        assert_eq!(slim.locals.locals.len(), full.locals.locals.len());
        assert_eq!(slim.body.len(), full.body().len());
        for (a, b) in slim.body.iter().zip(full.body().iter()) {
            assert_eq!(a.kind, b.kind);
            assert_eq!(a.is_cleanup, b.is_cleanup);
            assert_eq!(a.term_ref(&llbc).is_ok(), b.term_ref(&llbc).is_ok());
            if let (Ok(ta), Ok(tb)) = (a.term_ref(&llbc), b.term_ref(&llbc)) {
                assert_eq!(std::mem::discriminant(ta), std::mem::discriminant(tb));
            }
        }

        let no_call = fun_decl_from_blocks(vec![bb(serde_json::json!("Return"), false, 0)]);
        let full_no_call = no_call.unstructured().expect("full no-call body");
        let slim_no_call = no_call
            .unstructured_locals_and_terms()
            .expect("slim body without call");
        assert_eq!(slim_no_call.locals.arg_count, full_no_call.locals.arg_count);
        assert_eq!(
            slim_no_call.locals.locals.len(),
            full_no_call.locals.locals.len()
        );
        assert!(slim_no_call.body.is_empty());
    }
}
