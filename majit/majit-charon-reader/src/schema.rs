//! Top-level Charon `.llbc` schema.
//!
//! Only the fields the lowering driver actually reads are typed;
//! the rest stay as `serde_json::Value` so that newer Charon versions
//! load without code changes.

use serde::Deserialize;
use serde_json::Value;
use std::fmt;

#[derive(Debug, Deserialize)]
pub struct LlbcFile {
    pub charon_version: String,
    pub has_errors: bool,
    pub translated: Translated,
}

#[derive(Debug)]
pub struct Translated {
    pub crate_name: String,
    /// Extraction target metadata. Charon serializes this as an ordered
    /// sequence because one artefact can in principle name several targets;
    /// preserving that shape lets consumers require one unambiguous pointer
    /// width instead of silently choosing a map winner.
    pub target_information: Vec<TargetInformationEntry>,
    pub fun_decls: Vec<Option<crate::ullbc::FunDecl>>,
    /// Body-free declarations from the extraction target, never lowered as graphs.
    pub target_fun_decls_version: Option<u32>,
    pub target_fun_decls: Option<Vec<Option<crate::ullbc::FunDecl>>>,
    /// Integer literals of the host artefact's bodies whose value differs
    /// on the extraction target. Read by
    /// [`crate::Llbc::attach_layout_sidecar`].
    pub(crate) target_integer_literals: Option<Vec<TargetBodyLiterals>>,
    /// Static / const items the MIR references via `Place::Global` and
    /// `Operand::Const(Global { ... })`. Indexed by `def_id` (the same
    /// invariant `fun_decls` upholds; verified against extracted
    /// corpora).
    pub global_decls: Vec<Option<crate::ullbc::GlobalDecl>>,
    /// User-defined types (`struct` / `enum` / alias / opaque).
    /// Indexed by `def_id`. Consumed to populate
    /// `SemanticProgram.{known_struct_names, struct_fields,
    /// immutable_fields}`.
    pub type_decls: Vec<Option<crate::ullbc::TypeDecl>>,
    /// Trait declarations. Indexed by `def_id`. Consumed for
    /// `SemanticProgram.known_trait_names`.
    pub trait_decls: Vec<Option<crate::ullbc::TraitDecl>>,
    /// Names of every trait's associated items, indexed by trait
    /// `def_id` and then by the item's id within the trait. Charon keeps
    /// this table for a trait whose declaration carries no items: a
    /// `--monomorphize` trait decl has an empty `methods`, so a
    /// `CallKind::Trait` payload's method index is named only here.
    pub assoc_item_names: Vec<Option<AssocItemNames>>,
    /// `impl Trait for T` table, indexed by trait-impl id. Kept as raw
    /// `Value` entries and projected on demand (see
    /// [`crate::Llbc::trait_impls_raw`]).  Read by the front-end's
    /// trait-associated-type resolution. Each row keeps only the paths
    /// the translator reads: `def_id`; `impl_trait.id`,
    /// `impl_trait.generics.types`, `impl_trait.generics.const_generics`;
    /// `generics.trait_clauses`; `implied_trait_refs`; `consts`. Method
    /// ids live on [`Translated::trait_impl_methods`]; row-generic
    /// lengths and `trait_clauses` on [`Translated::trait_impl_generics`];
    /// associated types on [`Translated::trait_impl_types`]. A new reader
    /// of another path must add it to `TraitImplRow`.
    ///
    /// Every other top-level surface Charon emits (`ordered_decls`,
    /// `options`, `item_names`, `short_names`, …) is intentionally not
    /// modelled: serde skips unknown fields without allocating, which
    /// both keeps the loader resilient to Charon's release-to-release
    /// renames *and* avoids materialising the whole document as a
    /// `serde(flatten)` catch-all (the latter forces serde to buffer
    /// the entire `translated` object into an in-memory `Content` tree).
    pub trait_impls: Vec<Value>,
    /// Per-row methods of [`Self::trait_impls`], same indices, holes
    /// `None`. A missing `methods` key is `None`; JSON `null` slots stay
    /// `None` inside the inner vec.
    pub(crate) trait_impl_methods: Vec<Option<Vec<Option<ImplMethod>>>>,
    /// Per-row `generics.types` / `const_generics` lengths, `trait_refs`,
    /// and `trait_clauses` of [`Self::trait_impls`], same indices.
    pub(crate) trait_impl_generics: Vec<Option<ImplGenericsLens>>,
    /// Per-row associated types of [`Self::trait_impls`], same indices.
    /// Holes stay `None`. A missing `types` key is `None`.
    pub(crate) trait_impl_types: Vec<Option<Vec<Option<AssocType>>>>,
    /// Source files, indexed by the `file_id` every
    /// [`crate::ullbc::SpanData`] carries.  Without it a span names a
    /// line in a file nothing can name.
    ///
    /// Each entry also carries the file's entire `contents`; that field
    /// is deliberately unmodelled, so serde walks past it without
    /// allocating.  The array was already being walked as an unknown
    /// field, so what this adds is the `id` and `name` of each entry and
    /// nothing else.
    pub files: Vec<SourceFile>,
}

#[derive(Deserialize)]
struct TranslatedDe {
    crate_name: String,
    #[serde(default)]
    target_information: Vec<TargetInformationEntry>,
    fun_decls: Vec<Option<crate::ullbc::FunDecl>>,
    #[serde(default)]
    target_fun_decls_version: Option<u32>,
    #[serde(default)]
    target_fun_decls: Option<Vec<Option<crate::ullbc::FunDecl>>>,
    #[serde(default)]
    target_integer_literals: Option<Vec<TargetBodyLiterals>>,
    #[serde(default)]
    global_decls: Vec<Option<crate::ullbc::GlobalDecl>>,
    #[serde(default)]
    type_decls: Vec<Option<crate::ullbc::TypeDecl>>,
    #[serde(default)]
    trait_decls: Vec<Option<crate::ullbc::TraitDecl>>,
    #[serde(default)]
    assoc_item_names: Vec<Option<AssocItemNames>>,
    #[serde(default, deserialize_with = "trait_impl_table")]
    trait_impls: TraitImplTable,
    #[serde(default)]
    files: Vec<SourceFile>,
}

#[derive(Default)]
struct TraitImplTable {
    rows: Vec<Value>,
    methods: Vec<Option<Vec<Option<ImplMethod>>>>,
    generics: Vec<Option<ImplGenericsLens>>,
    types: Vec<Option<Vec<Option<AssocType>>>>,
}

impl<'de> Deserialize<'de> for Translated {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let de = TranslatedDe::deserialize(deserializer)?;
        Ok(Self {
            crate_name: de.crate_name,
            target_information: de.target_information,
            fun_decls: de.fun_decls,
            target_fun_decls_version: de.target_fun_decls_version,
            target_fun_decls: de.target_fun_decls,
            target_integer_literals: de.target_integer_literals,
            global_decls: de.global_decls,
            type_decls: de.type_decls,
            trait_decls: de.trait_decls,
            assoc_item_names: de.assoc_item_names,
            trait_impls: de.trait_impls.rows,
            trait_impl_methods: de.trait_impls.methods,
            trait_impl_generics: de.trait_impls.generics,
            trait_impl_types: de.trait_impls.types,
            files: de.files,
        })
    }
}

/// One row of [`Translated::assoc_item_names`]: Charon's
/// `AssocItemNames`, each list indexed by the item's id in its trait.
#[derive(Debug, Default, Deserialize)]
pub struct AssocItemNames {
    #[serde(default)]
    pub types: Vec<String>,
    #[serde(default)]
    pub methods: Vec<String>,
    #[serde(default)]
    pub consts: Vec<String>,
}

/// One row of [`Translated::files`].
#[derive(Debug, Deserialize)]
pub struct SourceFile {
    pub id: u64,
    /// Charon's `FileName`, a single-variant object (`{"Local": path}`,
    /// `{"Virtual": path}`, …).  Held raw and projected by
    /// [`crate::Llbc::file_path`] so a variant this crate has never seen
    /// loads rather than failing the whole artefact.
    pub name: Value,
}

/// One row of [`Translated::target_integer_literals`]: a host `fun_decls`
/// id and the literals of its body the target spells differently.
#[derive(Debug, Deserialize)]
pub(crate) struct TargetBodyLiterals(pub(crate) u64, pub(crate) Vec<TargetLiteral>);

/// JSON pointer of a `ConstantExpr` in the body, then its host and its
/// target `ConstantExprKind`.
#[derive(Debug, Deserialize)]
pub(crate) struct TargetLiteral(pub(crate) String, pub(crate) Value, pub(crate) Value);

#[derive(Debug, Deserialize)]
pub struct TargetInformationEntry {
    pub key: String,
    pub value: TargetInformation,
}

#[derive(Debug, Deserialize)]
pub struct TargetInformation {
    pub target_pointer_size: u8,
    pub is_little_endian: bool,
}

pub(crate) fn present<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<Value>, D::Error> {
    Value::deserialize(d).map(Some)
}

pub(crate) enum Nullable<T> {
    Null,
    Some(T),
}

pub(crate) fn present_nullable<'de, D: serde::Deserializer<'de>, T: Deserialize<'de>>(
    d: D,
) -> Result<Option<Nullable<T>>, D::Error> {
    Ok(Some(match Option::<T>::deserialize(d)? {
        None => Nullable::Null,
        Some(t) => Nullable::Some(t),
    }))
}

impl<T> Nullable<T> {
    pub(crate) fn into_value(self, f: impl FnOnce(T) -> Value) -> Value {
        match self {
            Nullable::Null => Value::Null,
            Nullable::Some(t) => f(t),
        }
    }
}

pub(crate) fn insert_present(
    map: &mut serde_json::Map<String, Value>,
    key: &'static str,
    value: Option<Value>,
) {
    if let Some(value) = value {
        map.insert(key.to_string(), value);
    }
}

/// A `trait_impls` row reduced to the paths the translator reads.
#[derive(Deserialize)]
struct TraitImplRow {
    #[serde(default, deserialize_with = "present")]
    def_id: Option<Value>,
    #[serde(default, deserialize_with = "present_nullable")]
    impl_trait: Option<Nullable<ImplTraitRef>>,
    #[serde(default, deserialize_with = "present_nullable")]
    generics: Option<Nullable<RowGenerics>>,
    #[serde(default, deserialize_with = "present")]
    implied_trait_refs: Option<Value>,
    #[serde(default, deserialize_with = "present")]
    consts: Option<Value>,
    /// Indexed by item id; a hole is JSON `null`.
    #[serde(default, deserialize_with = "present_nullable")]
    types: Option<Nullable<Vec<Option<AssocTypeEntry>>>>,
    /// Indexed by item id; a hole is JSON `null`.
    #[serde(default, deserialize_with = "present_nullable")]
    methods: Option<Nullable<Vec<Option<MethodEntry>>>>,
}

impl TraitImplRow {
    fn into_parts(self) -> TraitImplParts {
        let methods = match self.methods {
            None => None,
            Some(Nullable::Null) => Some(Vec::new()),
            Some(Nullable::Some(entries)) => Some(
                entries
                    .into_iter()
                    .map(|entry| entry.map(MethodEntry::into_impl_method))
                    .collect(),
            ),
        };
        let generics = match self.generics {
            None => None,
            Some(Nullable::Null) => Some(ImplGenericsLens::default()),
            Some(Nullable::Some(row)) => Some(row.into_lens()),
        };
        let types = match self.types {
            None => None,
            Some(Nullable::Null) => Some(Vec::new()),
            Some(Nullable::Some(entries)) => Some(
                entries
                    .into_iter()
                    .map(|entry| entry.map(AssocTypeEntry::into_assoc_type))
                    .collect(),
            ),
        };
        let mut map = serde_json::Map::new();
        insert_present(&mut map, "def_id", self.def_id);
        insert_present(
            &mut map,
            "impl_trait",
            self.impl_trait
                .map(|n| n.into_value(ImplTraitRef::into_value)),
        );
        insert_present(&mut map, "implied_trait_refs", self.implied_trait_refs);
        insert_present(&mut map, "consts", self.consts);
        TraitImplParts {
            value: Value::Object(map),
            methods,
            generics,
            types,
        }
    }
}

struct TraitImplParts {
    value: Value,
    methods: Option<Vec<Option<ImplMethod>>>,
    generics: Option<ImplGenericsLens>,
    types: Option<Vec<Option<AssocType>>>,
}

#[derive(Deserialize)]
struct ImplTraitRef {
    #[serde(default, deserialize_with = "present")]
    id: Option<Value>,
    #[serde(default, deserialize_with = "present_nullable")]
    generics: Option<Nullable<TraitRefGenerics>>,
}

impl ImplTraitRef {
    fn into_value(self) -> Value {
        let mut map = serde_json::Map::new();
        insert_present(&mut map, "id", self.id);
        insert_present(
            &mut map,
            "generics",
            self.generics
                .map(|n| n.into_value(TraitRefGenerics::into_value)),
        );
        Value::Object(map)
    }
}

#[derive(Deserialize)]
struct TraitRefGenerics {
    #[serde(default, deserialize_with = "present")]
    types: Option<Value>,
    #[serde(default, deserialize_with = "present")]
    const_generics: Option<Value>,
}

impl TraitRefGenerics {
    fn into_value(self) -> Value {
        let mut map = serde_json::Map::new();
        insert_present(&mut map, "types", self.types);
        insert_present(&mut map, "const_generics", self.const_generics);
        Value::Object(map)
    }
}

/// Lengths of a `trait_impls` row's `generics.types` /
/// `generics.const_generics`, the `trait_refs` array when present, and
/// `generics.trait_clauses` when that key is present.
///
/// Extracted impls store parameter bounds as `trait_clauses`, not as a
/// resolved `trait_refs` array (`FunctionDesc.cachedgraph`). `None` for
/// `trait_clauses` means the key was absent.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ImplGenericsLens {
    pub types_len: Option<u32>,
    pub const_generics_len: Option<u32>,
    pub trait_refs: Option<Value>,
    pub trait_clauses: Option<Vec<ImplTraitClause>>,
}

/// One `generics.trait_clauses[]` bound: the trait id, its type and
/// const arguments, and the predicate's nested `trait_refs`
/// (`GenericArgs.trait_refs` under the same `skip_binder`).
/// `FunctionDesc.cachedgraph` keeps those refs. A missing or JSON
/// `null` list is empty.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ImplTraitClause {
    pub trait_id: Option<u64>,
    pub types: Vec<Value>,
    pub const_generics: Vec<Value>,
    pub trait_refs: Vec<Value>,
}

#[derive(Deserialize)]
struct RowGenerics {
    #[serde(default, deserialize_with = "json_array_len")]
    types: Option<u32>,
    #[serde(default, deserialize_with = "json_array_len")]
    const_generics: Option<u32>,
    #[serde(default, deserialize_with = "present")]
    trait_refs: Option<Value>,
    #[serde(default, deserialize_with = "present_nullable")]
    trait_clauses: Option<Nullable<Vec<Option<ImplClauseRow>>>>,
}

impl RowGenerics {
    fn into_lens(self) -> ImplGenericsLens {
        let trait_clauses = self.trait_clauses.map(|clauses| match clauses {
            Nullable::Null => Vec::new(),
            Nullable::Some(entries) => entries
                .into_iter()
                .map(|entry| entry.map(ImplClauseRow::into_clause).unwrap_or_default())
                .collect(),
        });
        ImplGenericsLens {
            types_len: self.types,
            const_generics_len: self.const_generics,
            trait_refs: self.trait_refs,
            trait_clauses,
        }
    }
}

#[derive(Deserialize)]
struct ImplClauseRow {
    #[serde(default, deserialize_with = "present_nullable")]
    trait_: Option<Nullable<ImplClausePred>>,
}

impl ImplClauseRow {
    fn into_clause(self) -> ImplTraitClause {
        let Some(Nullable::Some(pred)) = self.trait_ else {
            return ImplTraitClause::default();
        };
        let Some(Nullable::Some(binder)) = pred.skip_binder else {
            return ImplTraitClause::default();
        };
        let trait_id = binder.id.and_then(|id| id.as_u64());
        let Some(Nullable::Some(generics)) = binder.generics else {
            return ImplTraitClause {
                trait_id,
                ..ImplTraitClause::default()
            };
        };
        let Some(types) = optional_json_array(generics.types) else {
            return ImplTraitClause::default();
        };
        let Some(const_generics) = optional_json_array(generics.const_generics) else {
            return ImplTraitClause::default();
        };
        let Some(trait_refs) = optional_json_array(generics.trait_refs) else {
            return ImplTraitClause::default();
        };
        ImplTraitClause {
            trait_id,
            types,
            const_generics,
            trait_refs,
        }
    }
}

#[derive(Deserialize)]
struct ImplClausePred {
    #[serde(default, deserialize_with = "present_nullable")]
    skip_binder: Option<Nullable<ImplClauseBinder>>,
}

#[derive(Deserialize)]
struct ImplClauseBinder {
    #[serde(default, deserialize_with = "present")]
    id: Option<Value>,
    #[serde(default, deserialize_with = "present_nullable")]
    generics: Option<Nullable<ImplClauseGenerics>>,
}

#[derive(Deserialize)]
struct ImplClauseGenerics {
    #[serde(default, deserialize_with = "present")]
    types: Option<Value>,
    #[serde(default, deserialize_with = "present")]
    const_generics: Option<Value>,
    #[serde(default, deserialize_with = "present")]
    trait_refs: Option<Value>,
}

/// `None` when `value` is present and not an array. Missing and JSON
/// `null` are an empty list.
fn optional_json_array(value: Option<Value>) -> Option<Vec<Value>> {
    match value {
        None | Some(Value::Null) => Some(Vec::new()),
        Some(Value::Array(items)) => Some(items),
        Some(_) => None,
    }
}

fn json_array_len<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<u32>, D::Error> {
    struct ArrayLen;
    impl<'de> serde::de::Visitor<'de> for ArrayLen {
        type Value = Option<u32>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("an array")
        }

        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> Result<Self::Value, A::Error> {
            let mut n = 0u32;
            while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {
                n = n.saturating_add(1);
            }
            Ok(Some(n))
        }

        fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_none<E: serde::de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_map<A: serde::de::MapAccess<'de>>(
            self,
            mut map: A,
        ) -> Result<Self::Value, A::Error> {
            while map
                .next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?
                .is_some()
            {}
            Ok(None)
        }

        fn visit_str<E: serde::de::Error>(self, _: &str) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_bool<E: serde::de::Error>(self, _: bool) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_i64<E: serde::de::Error>(self, _: i64) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_u64<E: serde::de::Error>(self, _: u64) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_f64<E: serde::de::Error>(self, _: f64) -> Result<Self::Value, E> {
            Ok(None)
        }
    }
    d.deserialize_any(ArrayLen)
}

#[derive(Deserialize)]
struct AssocTypeEntry {
    #[serde(default, deserialize_with = "present")]
    kind: Option<Value>,
    #[serde(default, deserialize_with = "present_nullable")]
    skip_binder: Option<Nullable<AssocBinder>>,
}

/// One `trait_impls[].types[]` associated type: `kind.TraitType` ids and
/// `skip_binder.value`.
#[derive(Clone, Debug, PartialEq)]
pub struct AssocType {
    pub trait_id: Option<u64>,
    pub assoc: Option<Value>,
    pub value: Option<Value>,
}

impl AssocTypeEntry {
    fn into_assoc_type(self) -> AssocType {
        let (trait_id, assoc) = match self.kind {
            Some(Value::Object(map)) => match map.get("TraitType").and_then(Value::as_array) {
                Some(arr) if arr.len() == 2 => {
                    (arr.first().and_then(Value::as_u64), arr.get(1).cloned())
                }
                _ => (None, None),
            },
            _ => (None, None),
        };
        let value = match self.skip_binder {
            Some(Nullable::Some(binder)) => binder.value,
            _ => None,
        };
        AssocType {
            trait_id,
            assoc,
            value,
        }
    }
}

#[derive(Deserialize)]
struct AssocBinder {
    #[serde(default, deserialize_with = "present")]
    value: Option<Value>,
}

/// One impl method: `kind.TraitMethod` ids and `skip_binder.id`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImplMethod {
    pub trait_id: Option<u64>,
    pub method_idx: Option<u64>,
    pub fn_id: Option<u64>,
}

#[derive(Deserialize)]
struct MethodEntry {
    #[serde(default, deserialize_with = "trait_method_ids")]
    kind: Option<(Option<u64>, Option<u64>)>,
    #[serde(default, deserialize_with = "present_nullable")]
    skip_binder: Option<Nullable<MethodBinder>>,
}

impl MethodEntry {
    fn into_impl_method(self) -> ImplMethod {
        let (trait_id, method_idx) = self.kind.unwrap_or((None, None));
        let fn_id = match self.skip_binder {
            Some(Nullable::Some(binder)) => binder.id.and_then(|id| id.as_u64()),
            _ => None,
        };
        ImplMethod {
            trait_id,
            method_idx,
            fn_id,
        }
    }
}

#[derive(Deserialize)]
struct MethodBinder {
    #[serde(default, deserialize_with = "present")]
    id: Option<Value>,
}

fn trait_method_ids<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Option<(Option<u64>, Option<u64>)>, D::Error> {
    struct KindVisitor;
    impl<'de> serde::de::Visitor<'de> for KindVisitor {
        type Value = Option<(Option<u64>, Option<u64>)>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a method kind")
        }

        fn visit_map<A: serde::de::MapAccess<'de>>(
            self,
            mut map: A,
        ) -> Result<Self::Value, A::Error> {
            let mut ids = None;
            while let Some(key) = map.next_key::<String>()? {
                if key == "TraitMethod" {
                    #[derive(Deserialize)]
                    #[serde(untagged)]
                    enum TraitMethodPayload {
                        Arr(Vec<Value>),
                        Other(serde::de::IgnoredAny),
                    }
                    if let TraitMethodPayload::Arr(arr) = map.next_value()? {
                        ids = Some((
                            arr.first().and_then(Value::as_u64),
                            arr.get(1).and_then(Value::as_u64),
                        ));
                    }
                } else {
                    let _ = map.next_value::<serde::de::IgnoredAny>()?;
                }
            }
            Ok(ids)
        }

        fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_none<E: serde::de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_str<E: serde::de::Error>(self, _: &str) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> Result<Self::Value, A::Error> {
            while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
            Ok(None)
        }

        fn visit_bool<E: serde::de::Error>(self, _: bool) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_i64<E: serde::de::Error>(self, _: i64) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_u64<E: serde::de::Error>(self, _: u64) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_f64<E: serde::de::Error>(self, _: f64) -> Result<Self::Value, E> {
            Ok(None)
        }
    }
    d.deserialize_any(KindVisitor)
}

fn trait_impl_table<'de, D: serde::Deserializer<'de>>(d: D) -> Result<TraitImplTable, D::Error> {
    let rows = Vec::<Option<TraitImplRow>>::deserialize(d)?;
    let mut table = TraitImplTable {
        rows: Vec::with_capacity(rows.len()),
        methods: Vec::with_capacity(rows.len()),
        generics: Vec::with_capacity(rows.len()),
        types: Vec::with_capacity(rows.len()),
    };
    for row in rows {
        match row {
            None => {
                table.rows.push(Value::Null);
                table.methods.push(None);
                table.generics.push(None);
                table.types.push(None);
            }
            Some(row) => {
                let parts = row.into_parts();
                table.rows.push(parts.value);
                table.methods.push(parts.methods);
                table.generics.push(parts.generics);
                table.types.push(parts.types);
            }
        }
    }
    Ok(table)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    fn clause_with_trait_refs(trait_refs: serde_json::Value) -> serde_json::Value {
        json!({
            "clause_id": 0,
            "origin": "WhereClauseOnImpl",
            "trait_": {
                "regions": [],
                "outlives": [],
                "skip_binder": {
                    "id": 7,
                    "generics": {
                        "regions": [],
                        "types": [{"TypeVar": {"Bound": [1, 0]}}],
                        "const_generics": [],
                        "trait_refs": trait_refs
                    }
                }
            }
        })
    }

    fn impl_row(clauses: serde_json::Value) -> serde_json::Value {
        json!({
            "def_id": 0,
            "impl_trait": {"id": 1, "generics": {"types": [], "const_generics": []}},
            "generics": {
                "types": [{"index": 0, "name": "T"}],
                "const_generics": [],
                "trait_clauses": clauses
            }
        })
    }

    /// `GenericArgs.trait_refs` on an impl clause is kept as JSON.
    /// A missing list and an empty list are both `[]`.
    #[test]
    fn impl_clause_keeps_nested_trait_refs() {
        let nested = json!({
            "regions": [],
            "outlives": [],
            "skip_binder": {
                "kind": {"Clause": [{"Bound": [2, 0]}, {"regions": []}]},
                "trait_decl_ref": {
                    "id": 1,
                    "generics": {
                        "regions": [],
                        "types": [{"TypeVar": {"Bound": [2, 0]}}],
                        "const_generics": [],
                        "trait_refs": []
                    }
                }
            }
        });
        let doc = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [],
                "trait_impls": [
                    impl_row(json!([clause_with_trait_refs(json!([nested.clone()]))])),
                    impl_row(json!([clause_with_trait_refs(json!([]))])),
                    impl_row(json!([{
                        "clause_id": 0,
                        "origin": "WhereClauseOnImpl",
                        "trait_": {
                            "regions": [],
                            "skip_binder": {
                                "id": 7,
                                "generics": {
                                    "types": [{"TypeVar": {"Bound": [1, 0]}}],
                                    "const_generics": []
                                }
                            }
                        }
                    }]))
                ]
            }
        });
        let llbc = crate::Llbc::from_slice(doc.to_string().as_bytes()).expect("fixture parses");
        let nested_row = llbc.trait_impl_generics(0).expect("nested generics");
        let clauses = nested_row.trait_clauses.as_ref().expect("clauses");
        assert_eq!(clauses.len(), 1);
        assert_eq!(clauses[0].trait_id, Some(7));
        assert_eq!(
            clauses[0].types,
            vec![json!({"TypeVar": {"Bound": [1, 0]}})]
        );
        assert_eq!(clauses[0].trait_refs, vec![nested]);

        let empty = llbc.trait_impl_generics(1).expect("empty generics");
        let empty_clauses = empty.trait_clauses.as_ref().expect("empty clauses");
        assert!(empty_clauses[0].trait_refs.is_empty());

        let missing = llbc.trait_impl_generics(2).expect("missing generics");
        let missing_clauses = missing.trait_clauses.as_ref().expect("missing clauses");
        assert_eq!(missing_clauses[0].trait_id, Some(7));
        assert!(missing_clauses[0].trait_refs.is_empty());
    }
}
