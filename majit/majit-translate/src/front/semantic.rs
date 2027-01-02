//! Front-end shared types — the data shapes `front::mir` produces, and
//! that the rest of the pipeline (`analyze_pipeline_from_module_paths`,
//! `codewriter::*`, `parse::*`) consumes.
//!
//! These types do not depend on any graph builder, so they live in
//! their own module rather than inside `front::mir`.
//!
//! Nothing in this module performs lowering.  Graphs are built by
//! `front::mir`, the Charon ULLBC driver.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

use crate::model::{FunctionGraph, ImmutableRank, LazyGraph, UnknownKind};

/// Options carried through the semantic-program build.  A distinct unit
/// type so the build entry point can accept an explicit options
/// parameter while preserving the upstream `build_flow_graph` call
/// shape.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AstGraphOptions;

/// Signal that lowering was halted due to an unsupported construct.
///
/// RPython `rpython/flowspace/flowcontext.py` raises `FlowingError`
/// when the abstract interpreter hits a bytecode it cannot model; that
/// error propagates all the way out of `build_flow_graph`, aborting the
/// current graph rather than silently continuing with a synthetic value.
///
/// Pyre's `Option<Variable>` return conflates "expression legitimately
/// produced no value" (e.g. `return` / `break`) with "lowering halted"
/// — making the latter an explicit `Err` variant restores the RPython
/// invariant that unsupported constructs stop the walk at once.  The
/// `Unknown` op is still emitted at the failure site so downstream
/// passes see evidence of the drop; the `Err` just guarantees no
/// synthesised SSA value follows it.
#[derive(Debug, Clone)]
pub enum FlowingError {
    Unsupported { kind: UnknownKind },
}

/// Alias for `FlowingError`, used by callers that spell the abort
/// type as `LoweringAbort`.
pub type LoweringAbort = FlowingError;

#[derive(Debug, Clone)]
pub struct SemanticFunction {
    pub name: String,
    pub(in crate::front) graph: crate::model::LazyGraph,
    /// RPython: `op.result.concretetype` — full return type string.
    /// Used for array identity resolution on Call result values.
    pub return_type: Option<String>,
    /// Class key of a `ref` residual whose `_signature_` analog is
    /// `SomeInstance(classdef)`. Set for a by-value ADT and for a pointer
    /// to a registered GC struct.
    pub return_class_root: Option<String>,
    /// The residual instance may be null (`SomeInstance.can_be_None`).
    pub return_can_be_none: bool,
    /// Owner type for impl methods (e.g. "MyStruct" for `impl MyStruct { fn foo() }`).
    /// Used to construct the full CallPath for return_type registration.
    pub self_ty_root: Option<String>,
    /// Charon's concrete trait-impl identity when this function comes from an
    /// `Impl { Trait: id }` name segment. Intra-LLBC readers
    /// (`blanket_into_devirt`) keep the extraction-local id; cross-artifact
    /// keys use [`Self::trait_impl_identity`].
    pub trait_impl_id: Option<u64>,
    /// Trait-impl identity spelled from the impl's trait ref and Self type
    /// (`item_meta` / `impl_trait` + Self). `Bookkeeper.getdesc` keys by the
    /// callable; an extraction-local impl index is not that identity.
    pub trait_impl_identity: Option<String>,
    /// Charon `FunDecl.def_id` of the declaration this function was
    /// lowered from. Threaded onto `FunctionGraph` so `CallControl`
    /// resolves a call site by decl identity rather than a name suffix.
    pub fun_decl_id: Option<u64>,
    /// Occupancy key of the source function object (`scope_owner_identity`).
    /// `None` on synthetic test graphs.
    pub funcobj_identity: Option<String>,
    /// Call-path segments [`crate::front::mir::registered_path_for_fun_decl`]
    /// emits for this declaration. Empty on synthetic test graphs.
    pub call_segments: Vec<String>,
    /// Display harvest segments [`crate::front::mir::harvest_path_for_fun_decl`]
    /// / `spec_segments` emit. Call sites stamp this spelling; identity
    /// lives in [`Self::call_segments`]. Empty on synthetic test graphs.
    pub harvest_segments: Vec<String>,
    /// Extra DISPLAY harvest spellings of this same GraphKey from later
    /// artefacts (`FunctionDesc.cachedgraph` / `Bookkeeper.getdesc`).
    /// Primitive occupancy stamps Self only when a crate's LLBC shares
    /// `name_path`; a unique-primitive crate keeps Charon's `<Impl>`
    /// token. Call sites in an occupancy crate name the occupancy harvest;
    /// those segments land here when absorb keeps the earlier copy of the
    /// same function object and specialization key.
    pub harvest_aliases: Vec<Vec<String>>,
    /// Module path of the defining file, crate-stripped (e.g.
    /// `"pyframe"` for `pyre-interpreter/src/pyframe.rs`), populated by
    /// `front::mir` from the module portion of Charon's `name_path()`.
    /// Empty when the producer did not supply a module path — top-level
    /// items remain at simple-name registration.
    ///
    /// Used by `lib.rs` registration so a free function's call sites that
    /// were qualified by `canonical_call_target:7494-7502` (single-segment
    /// bare call inside a non-empty module) can resolve through the
    /// `[module_path, name]` path, in addition to the bare-name and
    /// `crate::` alias paths.  Without the extra path the
    /// `#[majit_macros::elidable*]` / oopspec / loop-invariant hints
    /// registered against the bare name are silently dropped at every
    /// in-module call site.
    pub module_path: String,
    /// RPython: function-level hints set by GC transformer / decorators.
    /// "close_stack" → _gctransformer_hint_close_stack_
    /// "cannot_collect" → _gctransformer_hint_cannot_collect_
    /// "gc_effects" → random_effects_on_gcobjs
    /// "no_gc_effects" → random_effects_on_gcobjs = False
    /// "elidable" → _elidable_function_
    /// "loopinvariant" → _jit_loop_invariant_
    pub hints: Vec<String>,
    /// Trait name when this function is an `impl Trait for Type {…}`
    /// method, the trait's name when this is a trait default-body
    /// method, otherwise `None` (free function or inherent impl).
    ///
    /// Lets the registration loop in `lib.rs` walk
    /// `program.functions` directly and distinguish trait-impl methods
    /// (which need `register_trait_method`) from inherent methods
    /// (which need `register_function_graph`).
    pub trait_root: Option<String>,
    /// Fully-qualified `name_path()` of the trait when this function
    /// is an `impl Trait for Type {…}` method, otherwise `None`.
    /// Distinguishes traits whose leaf names collide — the unique-impl
    /// map (`trait_unique_impls`) keys on this, not `trait_root`.
    /// Trait default bodies leave it `None`: Charon names them with
    /// only the trait leaf segment, and they never feed the
    /// unique-impl map.
    pub trait_qualified: Option<String>,
    /// `true` when the function returns `*mut PyObject` (a `PyObjectRef`),
    /// detected structurally by `front::mir::output_type_is_objectptr`.
    /// The MIR driver leaves every `return_type` `None`, so a
    /// `dont_look_inside` callee returning an object pointer would
    /// residualize as a `None`→`Void` stub (a miscompile — the caller
    /// needs the pointer).  `SemanticFunctionHeader::new` reads this flag and,
    /// for a `dont_look_inside` callee, stamps the object-pointer
    /// `return_type` marker so the residual prefill projects a `Ref`
    /// result.
    pub returns_objectptr: bool,
}

impl SemanticFunction {
    /// The function's flow graph (`description.py FunctionDesc.getuniquegraph`).
    pub fn graph(&self) -> &FunctionGraph {
        self.graph.get().expect("a SemanticFunction has a graph")
    }

    pub fn graph_mut(&mut self) -> &mut FunctionGraph {
        self.graph
            .get_mut()
            .expect("a SemanticFunction has a graph")
    }

    /// The funcobj's graph handle, shared with every holder and built on
    /// first demand (`FunctionDesc.cachedgraph`).
    pub fn lazy_graph(&self) -> &crate::model::LazyGraph {
        &self.graph
    }

    /// Empty-body funcobj for tests outside `front`.
    #[cfg(test)]
    pub(crate) fn with_empty_graph(
        name: impl Into<String>,
        graph_name: impl Into<String>,
        self_ty_root: Option<String>,
        trait_root: Option<String>,
        trait_qualified: Option<String>,
    ) -> Self {
        Self {
            name: name.into(),
            graph: crate::model::LazyGraph::built(crate::model::FunctionGraph::new(
                graph_name.into(),
            )),
            return_type: None,
            return_class_root: None,
            return_can_be_none: false,
            self_ty_root,
            trait_impl_id: None,
            trait_impl_identity: None,
            fun_decl_id: None,
            funcobj_identity: None,
            call_segments: Vec::new(),
            harvest_segments: Vec::new(),
            harvest_aliases: Vec::new(),
            module_path: String::new(),
            hints: Vec::new(),
            trait_root,
            trait_qualified,
            returns_objectptr: false,
        }
    }
}

/// Moved by-value raw-flavor struct stored as one `*mut T` word.
///
/// `type_path` is the TypeDecl `name_path` the class destructor names.
/// `size` and `align` are that decl's layout, the bytes the store copies
/// into the raw box.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RawOwnedField {
    pub type_path: String,
    pub size: u64,
    pub align: u64,
}

/// One harvested struct-field registry row: the published name, the field
/// type string, and whether Charon `FieldDecl::name` was `None`.
///
/// The front mints [`majit_charon_reader::ullbc::positional_field_name`]
/// when that name is missing. The flag is the origin, not the spelling:
/// a declared field called `__pos_0` stays `is_positional == false`.
/// `is_atomic` is the wrapper identity `tyref_atomic_arg` sees before
/// harvest spells the field as its inner scalar.
/// `raw_owned` is set only when a marked exception class boxes a by-value
/// raw-flavor struct into the `*mut T` word this row publishes. A field
/// declared as that pointer stays `None`.
///
/// `is_fieldless_enum` is the enum identity
/// `tyref_is_fieldless_enum_free` sees before harvest spells the field
/// as its discriminant scalar (`u8`). The layout row stays that
/// scalar; SomePtr setattr/getattr of the field is Signed (`s_int`).
/// `is_rustc_pointer_niche` is whether the declared field type is a rustc
/// pointer niche (`&T`, `NonNull<T>`, `Box<T>`, `Arc<T>`, `Rc<T>`) before
/// harvest re-spells it (a transparent GC handle's `NonNull<PyObject>` row
/// is `*mut {Deref::Target}`). `Option` of a one-field owner of such a
/// row is the null-niche word (`rclass.py` `InstanceRepr.convert_const(None)`
/// is `null_instance`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FieldRow {
    pub name: String,
    pub ty: String,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub is_positional: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub is_atomic: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_owned: Option<RawOwnedField>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub is_fieldless_enum: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub is_rustc_pointer_niche: bool,
    /// Native by-value Vec storage; true is Option<Vec>. The annotation
    /// spelling may be a header pointer, but the field contains three words.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_vec: Option<bool>,
    /// Rank the owner's `_immutable_fields_` declares for this field
    /// (`lltype.py` `Struct._immutable_field`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub immutable: Option<crate::model::ImmutableRank>,
}

impl FieldRow {
    pub fn named(name: impl Into<String>, ty: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ty: ty.into(),
            is_positional: false,
            is_atomic: false,
            raw_owned: None,
            is_fieldless_enum: false,
            is_rustc_pointer_niche: false,
            native_vec: None,
            immutable: None,
        }
    }

    pub fn positional(name: impl Into<String>, ty: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ty: ty.into(),
            is_positional: true,
            is_atomic: false,
            raw_owned: None,
            is_fieldless_enum: false,
            is_rustc_pointer_niche: false,
            native_vec: None,
            immutable: None,
        }
    }

    pub fn with_native_vec(mut self, optional: Option<bool>) -> Self {
        self.native_vec = optional;
        self
    }

    pub fn with_immutable(mut self, rank: Option<crate::model::ImmutableRank>) -> Self {
        self.immutable = rank;
        self
    }

    pub fn with_atomic(mut self, is_atomic: bool) -> Self {
        self.is_atomic = is_atomic;
        self
    }

    pub fn with_raw_owned(mut self, raw: RawOwnedField) -> Self {
        self.raw_owned = Some(raw);
        self
    }

    pub fn with_fieldless_enum(mut self, is_fieldless_enum: bool) -> Self {
        self.is_fieldless_enum = is_fieldless_enum;
        self
    }

    pub fn with_rustc_pointer_niche(mut self, v: bool) -> Self {
        self.is_rustc_pointer_niche = v;
        self
    }
}

impl From<(String, String)> for FieldRow {
    fn from((name, ty): (String, String)) -> Self {
        Self::named(name, ty)
    }
}

/// `ListRepr.items` payload: `_items: [PyObjectRef; N]` / `[*mut PyObject; N]`.
fn rows_have_object_ref_items_field(rows: &[FieldRow]) -> bool {
    rows.iter().any(|row| {
        if row.name != "_items" {
            return false;
        }
        let t = row.ty.trim();
        let Some(inner) = t.strip_prefix('[').and_then(|s| s.strip_suffix(']')) else {
            return false;
        };
        let elem = inner.split(';').next().unwrap_or(inner).trim();
        is_object_ref_item(elem)
    })
}

/// Source aliases and the expanded MIR spelling of the same object pointer.
pub(crate) fn is_object_ref_item(elem: &str) -> bool {
    elem == "PyObjectRef"
        || elem.ends_with("::PyObjectRef")
        || elem == "*mut PyObject"
        || (elem.starts_with("*mut ") && elem.ends_with("::PyObject"))
}

impl PartialEq<(String, String)> for FieldRow {
    fn eq(&self, other: &(String, String)) -> bool {
        self.name == other.0 && self.ty == other.1
    }
}

impl<'de> Deserialize<'de> for FieldRow {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum De {
            Pair(String, String),
            Full {
                name: String,
                ty: String,
                #[serde(default)]
                is_positional: bool,
                #[serde(default)]
                is_atomic: bool,
                #[serde(default)]
                raw_owned: Option<RawOwnedField>,
                #[serde(default)]
                is_fieldless_enum: bool,
                #[serde(default)]
                is_rustc_pointer_niche: bool,
                #[serde(default)]
                native_vec: Option<bool>,
                #[serde(default)]
                immutable: Option<crate::model::ImmutableRank>,
            },
        }
        match De::deserialize(deserializer)? {
            De::Pair(name, ty) => Ok(Self::named(name, ty)),
            De::Full {
                name,
                ty,
                is_positional,
                is_atomic,
                raw_owned,
                is_fieldless_enum,
                is_rustc_pointer_niche,
                native_vec,
                immutable,
            } => Ok(Self {
                name,
                ty,
                is_positional,
                is_atomic,
                raw_owned,
                is_fieldless_enum,
                is_rustc_pointer_niche,
                native_vec,
                immutable,
            }),
        }
    }
}

/// Drop a leading local or harvested foreign-body crate root so intern
/// spellings (`ops::range::RangeInclusive`) match harvested keys
/// (`core::ops::range::RangeInclusive`). `bookkeeper.py`
/// `getuniqueclassdef` keys by the class object, not the import prefix.
pub(crate) fn crate_relative_struct_path<'a>(path: &'a str, foreign_roots: &[String]) -> &'a str {
    match path.split_once("::") {
        Some((root, rest))
            if crate::local_crates::is_local_crate_root(root)
                || foreign_roots.iter().any(|r| r == root) =>
        {
            rest
        }
        _ => path,
    }
}

fn split_comma_args(inner: &str) -> Vec<&str> {
    let mut out: Vec<&str> = Vec::new();
    let mut depth: i32 = 0;
    let mut start: usize = 0;
    let bytes = inner.as_bytes();
    for (i, b) in bytes.iter().copied().enumerate() {
        match b {
            b'<' | b'(' | b'[' => depth += 1,
            // `>` of `->` in a fn type argument is not a closer
            // (`descr.rs` `is_generic_arg_close`).
            b'>' if i > 0 && bytes[i - 1] == b'-' => {}
            b'>' | b')' | b']' => depth -= 1,
            b',' if depth == 0 => {
                let segment = inner[start..i].trim();
                if !segment.is_empty() {
                    out.push(segment);
                }
                start = i + 1;
            }
            _ => {}
        }
    }
    let tail = inner[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

/// Type arguments of the first `<…>` group (`CodeObject<ConstantData>` →
/// `["ConstantData"]`, `RangeInclusive<u8>` → `["u8"]`).
pub(crate) fn instantiation_type_args(name: &str) -> Vec<&str> {
    let Some(span) = majit_ir::descr::generic_args_span(name) else {
        return Vec::new();
    };
    split_comma_args(&span[1..span.len() - 1])
}

/// True when `arg` is a scalar that changes a struct field's int/float
/// layout (`RangeInclusive<u8>` vs `<i64>`). Named ADTs (`ConstantData`)
/// are one class with the omitted-default spelling
/// (`bookkeeper.py` `getuniqueclassdef`).
pub(crate) fn type_arg_is_scalar_layout(arg: &str) -> bool {
    matches!(
        arg.trim().rsplit("::").next().unwrap_or(arg.trim()),
        "bool"
            | "char"
            | "i8"
            | "i16"
            | "i32"
            | "i64"
            | "i128"
            | "isize"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "u128"
            | "usize"
            | "f32"
            | "f64"
    )
}

/// True when any type argument of `name` is a scalar-layout primitive.
pub(crate) fn instantiation_has_scalar_layout_arg(name: &str) -> bool {
    instantiation_type_args(name)
        .iter()
        .any(|arg| type_arg_is_scalar_layout(arg))
}

/// Peel `&` / `&mut` / `*const` / `*mut` the same way
/// [`majit_ir::descr::is_list_container_spelling`] does.
fn peel_list_family_prefix(spelling: &str) -> &str {
    spelling
        .trim()
        .trim_start_matches('&')
        .trim_start_matches("mut ")
        .trim_start_matches("*const ")
        .trim_start_matches("*mut ")
        .trim()
}

/// True when `spelling` names the Vec list family (`rlist.py` `ListRepr`,
/// `listdef.py` `ListDef` / `SomeList`) rather than a class
/// (`bookkeeper.py` `Bookkeeper.getdesc` / `getuniqueclassdef`).
///
/// Template `Vec` / `vec::Vec` / `alloc::vec::Vec`, bare or with `<…>`
/// arguments, after the same `&` / `&mut` / `*const` / `*mut` peel
/// [`majit_ir::descr::is_list_container_spelling`] uses. That projector
/// still matches only uninterned `Vec<` / `VecDeque<` / `[` / `Slice<`
/// leaves; intern exclusion uses this predicate, and
/// [`list_family_bare_vec_spelling`] rewrites a qualified template onto
/// that existing `Vec<` projector.
pub(crate) fn is_list_family_spelling(spelling: &str) -> bool {
    if !spelling.contains("Vec") {
        return false;
    }
    if majit_ir::descr::is_shared_u8_slice_spelling(spelling) {
        return false;
    }
    let template = majit_ir::descr::strip_generic_args(peel_list_family_prefix(spelling));
    matches!(template.as_ref(), "Vec" | "vec::Vec" | "alloc::vec::Vec")
}

/// Rewrite `vec::Vec` / `alloc::vec::Vec` (bare or `<…>`) to the bare
/// `Vec` / `Vec<…>` spelling `Bookkeeper::project_struct_field_type`
/// already projects as `SomeList` (`listdef.py` `ListDef` /
/// `bookkeeper.py` `getlistdef` / `newlist`). `None` when `spelling` is
/// not that family, or is already the bare `Vec` template.
pub(crate) fn list_family_bare_vec_spelling(spelling: &str) -> Option<String> {
    if !is_list_family_spelling(spelling) {
        return None;
    }
    let original = spelling.trim();
    let stripped = peel_list_family_prefix(original);
    let template = majit_ir::descr::strip_generic_args(stripped);
    if template.as_ref() == "Vec" {
        return None;
    }
    debug_assert!(matches!(template.as_ref(), "vec::Vec" | "alloc::vec::Vec"));
    let prefix = match original.rfind(stripped) {
        Some(i) => &original[..i],
        None => "",
    };
    let args = &stripped[template.len()..];
    Some(format!("{prefix}Vec{args}"))
}

/// Host aggregate representation category carried by declaration identity.
///
/// This is the representation-selection input corresponding to
/// `rclass.getinstancerepr`: `ObjectHeaded` keeps `rclass.InstanceRepr`,
/// while a sum repr (at the same boundary as `rtagged.TaggedInstanceRepr`)
/// or a headerless record repr (the shape of `rtuple.TupleRepr`) will be
/// selected for the other kinds.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum LayoutKind {
    ObjectHeaded,
    Enum,
    #[default]
    Record,
}

/// Declaration identity for one harvested class spelling.
///
/// `id` is the `StructId` of the type declaration (`lltype.Struct` analog).
/// `spelling` is that declaration's class-identity string as harvest
/// defines it (`class_identity_spelling` / `enum_ctor_class_identity`) —
/// the crate-stripped `module::Type` harvest uses as the `struct_fields`
/// key. `Bookkeeper.getdesc` keys `descs` on `Constant(pyobj)`; a name is
/// never identity, so every alias of one declaration stores the same
/// `spelling` and `layout_kind`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ClassIdentity {
    pub id: majit_ir::descr::StructId,
    pub spelling: String,
    /// Rust declaration/layout category. `serde(default)` keeps old cached
    /// metadata readable; fresh Charon metadata always supplies the value.
    #[serde(default)]
    pub layout_kind: LayoutKind,
}

impl ClassIdentity {
    pub fn new(
        id: majit_ir::descr::StructId,
        spelling: impl Into<String>,
        layout_kind: LayoutKind,
    ) -> Self {
        Self {
            id,
            spelling: spelling.into(),
            layout_kind,
        }
    }
}

/// RPython: struct field type info for `heaptracker.all_interiorfielddescrs`.
/// Maps struct_name → vec of field rows.
/// `field_element_type` is the array element type when the field is an
/// array container (e.g. `Vec<Point>` → `"Point"`), or the full type
/// string for non-array fields.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct StructFieldRegistry {
    /// Function fields with a None source in the merged LLBC store graph.
    /// Keys are the same defining paths as CallControl's function families.
    #[serde(default, skip_serializing_if = "std::collections::BTreeSet::is_empty")]
    pub(crate) nullable_fnptr_fields: std::collections::BTreeSet<(String, String)>,
    /// struct_name → [FieldRow]
    pub fields: FieldRows,
    /// Spelling → declaration identity. Filled by the same harvest loop
    /// that fills `SemanticProgram.struct_ids` (`record_struct_id`).
    /// `Some` is one declaration; `None` is a spelling two ids share.
    /// Empty on a hand-built fixture that never published identities.
    #[serde(default, skip_serializing_if = "TrackedMap::is_empty")]
    pub class_identity: TrackedMap<Option<ClassIdentity>>,
    /// Declaration identities for which Charon supplied an exact layout.
    /// Sorted once at harvest completion; representation selection uses
    /// binary search and never keys policy by a type name.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) exact_layout_ids: Vec<majit_ir::descr::StructId>,
    /// Suffix buckets for the key set of `fields`. Built on the first query
    /// that needs them and reused while the key-set fingerprint still
    /// matches. Replacing the rows of an existing key does not change the
    /// key set; those queries read the rows from `fields` after the bucket
    /// narrows. Inserting or removing a key changes the fingerprint, so
    /// the next query rebuilds — including a remove followed by an insert
    /// that restores `len`.
    /// Crate-visible so a struct literal can fill it with `..Default::default()`;
    /// queries treat a missing or stale fingerprint as absent and rebuild.
    #[serde(skip)]
    pub(crate) field_path_index: std::cell::RefCell<Option<FieldPathIndex>>,
    /// Intern keys of non-GC `GcArray` ITEM structs (`rordereddict.py`
    /// `DICTENTRY`). Derived from `fields` + `gc_struct_ids` +
    /// Derived from `fields` + `gc_struct_ids` + `class_identity` the same way
    /// [`Self::field_path_index`] is derived from `fields`. Rebuilt when the
    /// key-set fingerprint, the declared-GC set length, or
    /// `class_identity.generation()` changes.
    #[serde(skip)]
    pub(crate) gcarray_item_index: std::cell::RefCell<Option<GcArrayItemIndex>>,
    /// Owners that are lltype raw storage (`rffi.py` `CStruct` /
    /// `adt_def_is_raw_storage`). Empty on a hand-built fixture, which
    /// keeps the `GcKind::Raw` gate. A harvested program lists every
    /// spelling of those owners; a Rust-repr class (`rclass.py`
    /// `getinstancerepr`) is absent, so a pointer to it stays an instance.
    #[serde(default, skip_serializing_if = "std::collections::HashSet::is_empty")]
    pub(crate) raw_word_owners: std::collections::HashSet<String>,
    /// `StructId`s whose declared `_gckind` is `Gc` (`GcType` impl,
    /// field-0 fixpoint). Harvest inserts every spelling of those
    /// owners (`note_declared_gc_owner`); a hand-built fixture is
    /// empty, so a two-field `{integer, [T; 0]}` stays a Struct with
    /// `_arrayfld` until a test seeds the declared fact.
    #[serde(default, skip_serializing_if = "std::collections::HashSet::is_empty")]
    pub(crate) gc_struct_ids: std::collections::HashSet<majit_ir::descr::StructId>,
    /// `#[repr(transparent)]` wrappers whose unique sized field is a
    /// scalar (`discover_transparent_scalar_kinds`). Keyed by the full
    /// path and, when it still names a module, the crate-stripped path
    /// (`eval::FrameAnchor`). Bare leaves stay off the map: they collide
    /// across crates (`InternalBitFlags`). The value is that inner word;
    /// the wrapper is not a C struct.
    #[serde(default, skip_serializing_if = "TrackedMap::is_empty")]
    pub(crate) transparent_scalar_kinds: TrackedMap<crate::model::ValueType>,
    /// Leaf-bucketed index over `transparent_scalar_kinds`, invalidated
    /// whenever `transparent_scalar_kinds.generation()` changes.
    #[serde(skip)]
    pub(crate) transparent_scalar_kinds_by_leaf: std::cell::RefCell<
        Option<(
            u64,
            rustc_hash::FxHashMap<String, Vec<(String, crate::model::ValueType)>>,
        )>,
    >,
    /// Inner field-row layout of a by-value `#[repr(transparent)]` ADT
    /// (`transparent_nonzst_field`). Keyed like
    /// [`Self::transparent_scalar_kinds`]: full path and crate-stripped
    /// path when it still names a module. `field_row_lltype` peels to
    /// this spelling before the nested inline Struct arm
    /// (`rordereddict.py` `get_ll_dict`; `lltype.py`
    /// `_interior_ptr._expose` of a Ptr field).
    #[serde(default, skip_serializing_if = "TrackedMap::is_empty")]
    pub(crate) transparent_inners: TrackedMap<String>,
    /// Leaf-bucketed index over `transparent_inners`, invalidated whenever
    /// `transparent_inners.generation()` changes.
    #[serde(skip)]
    pub(crate) transparent_inners_by_leaf:
        std::cell::RefCell<Option<(u64, rustc_hash::FxHashMap<String, Vec<(String, String)>>)>>,
    /// Crate roots of FunDecls that lowered a body and are not local
    /// alias roots. Intern and field lookup strip these prefixes
    /// (`bookkeeper.py` `getuniqueclassdef`). Owned by this harvested
    /// registry, not TLS.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) foreign_body_roots: Vec<String>,
    /// Derived O(1) lookup index for [`Self::owner_in_foreign_body_crate`].
    #[serde(skip)]
    pub(crate) foreign_body_owner_index: std::cell::RefCell<Option<ForeignBodyOwnerIndex>>,
    /// Harvested foreign FunDecls that lowered a body:
    /// `(crate_root, crate-stripped name_path)`. Lookup strips the crate
    /// prefix only for these callables (`bookkeeper.py` `Bookkeeper.getdesc`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) foreign_callables: Vec<(String, String)>,
    /// `StructId`s of the `core::option::Option` TypeDecl (`tyref_is_option`
    /// `adt_path_of`). Harvested from that TypeDecl's identity, not from an
    /// intern spelling. Empty on a hand-built fixture.
    #[serde(default, skip_serializing_if = "std::collections::HashSet::is_empty")]
    pub(crate) option_struct_ids: std::collections::HashSet<majit_ir::descr::StructId>,
    /// `StructId`s of the `core::result::Result` TypeDecl (`tyref_is_result`
    /// `adt_path_of`). Empty on a hand-built fixture.
    #[serde(default, skip_serializing_if = "std::collections::HashSet::is_empty")]
    pub(crate) result_struct_ids: std::collections::HashSet<majit_ir::descr::StructId>,
}

/// `struct_name → [FieldRow]`, with an O(1) key-set fingerprint. `insert` /
/// `remove` / `entry` update the xor of the keys' hashes; a lookup compares
/// that word and `len` and does not rescan the map. Reads deref to the inner
/// map. Serializes as the inner map; deserializing goes through `From` so
/// the fingerprint is recomputed. A `HashMap` of `(name, ty)` pairs becomes
/// named rows (`is_positional == false`).
#[derive(Debug, Clone, Deserialize)]
#[serde(from = "HashMap<String, Vec<FieldRow>>")]
pub struct FieldRows {
    map: HashMap<String, Vec<FieldRow>>,
    /// Xor of [`field_key_fp`] over the current keys. `0` when empty.
    key_fp: std::cell::Cell<u64>,
}

impl Default for FieldRows {
    fn default() -> Self {
        Self {
            map: HashMap::new(),
            key_fp: std::cell::Cell::new(0),
        }
    }
}

impl From<HashMap<String, Vec<FieldRow>>> for FieldRows {
    fn from(map: HashMap<String, Vec<FieldRow>>) -> Self {
        let key_fp = map.keys().fold(0u64, |acc, key| acc ^ field_key_fp(key));
        Self {
            map,
            key_fp: std::cell::Cell::new(key_fp),
        }
    }
}

impl From<HashMap<String, Vec<(String, String)>>> for FieldRows {
    fn from(map: HashMap<String, Vec<(String, String)>>) -> Self {
        let map: HashMap<String, Vec<FieldRow>> = map
            .into_iter()
            .map(|(key, rows)| (key, rows.into_iter().map(FieldRow::from).collect()))
            .collect();
        Self::from(map)
    }
}

impl From<FieldRows> for HashMap<String, Vec<(String, String)>> {
    fn from(rows: FieldRows) -> Self {
        rows.map
            .into_iter()
            .map(|(key, rows)| {
                (
                    key,
                    rows.into_iter().map(|row| (row.name, row.ty)).collect(),
                )
            })
            .collect()
    }
}

impl Serialize for FieldRows {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.map.serialize(serializer)
    }
}

impl std::ops::Deref for FieldRows {
    type Target = HashMap<String, Vec<FieldRow>>;

    fn deref(&self) -> &Self::Target {
        &self.map
    }
}

impl IntoIterator for FieldRows {
    type Item = (String, Vec<FieldRow>);
    type IntoIter = std::collections::hash_map::IntoIter<String, Vec<FieldRow>>;

    fn into_iter(self) -> Self::IntoIter {
        self.map.into_iter()
    }
}

impl<'a> IntoIterator for &'a FieldRows {
    type Item = (&'a String, &'a Vec<FieldRow>);
    type IntoIter = std::collections::hash_map::Iter<'a, String, Vec<FieldRow>>;

    fn into_iter(self) -> Self::IntoIter {
        self.map.iter()
    }
}

fn field_key_fp(key: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = rustc_hash::FxHasher::default();
    key.hash(&mut hasher);
    hasher.finish()
}

impl FieldRows {
    /// Xor of the current keys' hashes. Compared by the path index in O(1).
    pub(crate) fn key_fp(&self) -> u64 {
        self.key_fp.get()
    }

    /// The rows registered under `key`, or, for a positional aggregate
    /// spelling (`Tuple<A,B>` / `Array<T;N>`), the rows its spelling
    /// derives: `TupleRepr` builds `TUPLE_TYPE` from the items whenever the
    /// rtyper asks (`rtuple.py`), so a shape needs no prior registration.
    pub fn get(&self, key: &str) -> Option<&Vec<FieldRow>> {
        self.map
            .get(key)
            .or_else(|| crate::front::mir::positional_shape_rows(key))
    }

    pub fn contains_key(&self, key: &str) -> bool {
        self.get(key).is_some()
    }

    pub fn insert(
        &mut self,
        key: String,
        value: impl IntoIterator<Item = impl Into<FieldRow>>,
    ) -> Option<Vec<FieldRow>> {
        let rows: Vec<FieldRow> = value.into_iter().map(Into::into).collect();
        let piece = field_key_fp(&key);
        let replaced = self.map.insert(key, rows);
        if replaced.is_none() {
            self.key_fp.set(self.key_fp.get() ^ piece);
        }
        replaced
    }

    pub fn remove(&mut self, key: &str) -> Option<Vec<FieldRow>> {
        let removed = self.map.remove(key)?;
        self.key_fp.set(self.key_fp.get() ^ field_key_fp(key));
        Some(removed)
    }

    pub fn entry(&mut self, key: String) -> FieldRowsEntry<'_> {
        FieldRowsEntry {
            inner: self.map.entry(key),
            key_fp: &self.key_fp,
        }
    }
}

/// [`HashMap::entry`] for [`FieldRows`]. `or_insert` folds a new key into
/// the fingerprint; an occupied key leaves it unchanged.
pub struct FieldRowsEntry<'a> {
    inner: std::collections::hash_map::Entry<'a, String, Vec<FieldRow>>,
    key_fp: &'a std::cell::Cell<u64>,
}

impl<'a> FieldRowsEntry<'a> {
    pub fn or_insert(self, default: Vec<FieldRow>) -> &'a mut Vec<FieldRow> {
        self.or_insert_with(|| default)
    }

    pub fn or_insert_with<F>(self, default: F) -> &'a mut Vec<FieldRow>
    where
        F: FnOnce() -> Vec<FieldRow>,
    {
        match self.inner {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                self.key_fp
                    .set(self.key_fp.get() ^ field_key_fp(entry.key()));
                entry.insert(default())
            }
        }
    }
}

/// `HashMap<String, V>` paired with a monotonic mutation generation so
/// derived leaf/alias caches invalidate on in-place replacements and
/// same-length remove+insert sequences, not only on length changes.
/// Reads deref to the inner map; mutating methods bump `generation`.
/// Deliberately omits `DerefMut` so mutations cannot bypass tracking.
#[derive(Debug, Clone, Deserialize)]
#[serde(from = "HashMap<String, V>")]
pub struct TrackedMap<V> {
    map: HashMap<String, V>,
    generation: u64,
}

impl<V> Default for TrackedMap<V> {
    fn default() -> Self {
        Self {
            map: HashMap::new(),
            generation: 0,
        }
    }
}

impl<V> From<HashMap<String, V>> for TrackedMap<V> {
    fn from(map: HashMap<String, V>) -> Self {
        Self { map, generation: 0 }
    }
}

impl<V> From<TrackedMap<V>> for HashMap<String, V> {
    fn from(tracked: TrackedMap<V>) -> Self {
        tracked.map
    }
}

impl<V: Serialize> Serialize for TrackedMap<V> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.map.serialize(serializer)
    }
}

impl<V> std::ops::Deref for TrackedMap<V> {
    type Target = HashMap<String, V>;

    fn deref(&self) -> &Self::Target {
        &self.map
    }
}

impl<V> IntoIterator for TrackedMap<V> {
    type Item = (String, V);
    type IntoIter = std::collections::hash_map::IntoIter<String, V>;

    fn into_iter(self) -> Self::IntoIter {
        self.map.into_iter()
    }
}

impl<'a, V> IntoIterator for &'a TrackedMap<V> {
    type Item = (&'a String, &'a V);
    type IntoIter = std::collections::hash_map::Iter<'a, String, V>;

    fn into_iter(self) -> Self::IntoIter {
        self.map.iter()
    }
}

impl<V> TrackedMap<V> {
    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn insert(&mut self, key: String, value: V) -> Option<V> {
        self.generation = self.generation.wrapping_add(1);
        self.map.insert(key, value)
    }

    pub fn remove(&mut self, key: &str) -> Option<V> {
        let removed = self.map.remove(key);
        if removed.is_some() {
            self.generation = self.generation.wrapping_add(1);
        }
        removed
    }

    pub fn entry(&mut self, key: String) -> std::collections::hash_map::Entry<'_, String, V> {
        self.generation = self.generation.wrapping_add(1);
        self.map.entry(key)
    }

    pub fn values_mut(&mut self) -> std::collections::hash_map::ValuesMut<'_, String, V> {
        self.generation = self.generation.wrapping_add(1);
        self.map.values_mut()
    }
}

/// `get_ll_dict`'s `DICTENTRY` / `DICTENTRYARRAY` path, including the
/// crate-stripped spelling that drops the leading crate segment.
fn entry_family_path_spelling(path: &str) -> bool {
    crate::front::mir::entry_family_name_path(path)
        || crate::front::mir::entry_family_name_path(&format!("::{path}"))
}

/// One `*const ` / `*mut ` / `&` / `&mut ` / `Box` / `NonNull` layer.
/// Arrays, slices, `Arc`, and `Rc` stay put.
fn peel_one_row_indirection(spelling: &str) -> Option<&str> {
    if let Some(inner) = crate::front::typestr::peel_pointer_prefix(spelling) {
        return Some(inner);
    }
    let start = spelling.find('<')?;
    let span = majit_ir::descr::generic_args_span(spelling)?;
    let end = start + span.len();
    if !spelling[end..].trim().is_empty() {
        return None;
    }
    let head = spelling[..start].trim();
    if !is_box_or_nonnull_head(head) {
        return None;
    }
    let inner = span.strip_prefix('<')?.strip_suffix('>')?;
    crate::front::mir::split_top_level_type_args(inner)
        .into_iter()
        .next()
        .map(str::trim)
        .filter(|arg| !arg.is_empty())
}

fn is_box_or_nonnull_head(head: &str) -> bool {
    // Builtin `Box` is the same tag `type_node_box_pointee` checks.
    // `NonNull` is only the `core::ptr::non_null::NonNull` path
    // `one_level_pointer_pointee` peels.
    head == "Box" || head.ends_with("::boxed::Box") || head.ends_with("::non_null::NonNull")
}

fn peel_row_pointer_indirections(spelling: &str) -> &str {
    let mut cur = spelling.trim();
    for _ in 0..8 {
        let Some(inner) = peel_one_row_indirection(cur) else {
            break;
        };
        cur = inner.trim();
    }
    cur
}

impl StructFieldRegistry {
    /// Inner word of a harvested transparent scalar, or `None`.
    ///
    /// Harvest dual-publishes the full path and the crate-stripped path
    /// (`eval::FrameAnchor`). Charon's field spelling of a capture is the
    /// ADT leaf (`&FrameAnchor`); intern of that leaf is
    /// `Instance(eval::FrameAnchor)` while `live`'s `&self` is the depth
    /// word. Bare leaves stay off the map (`InternalBitFlags` collides);
    /// a unique kind across suffix keys is that word.
    pub(crate) fn transparent_scalar_kind(
        &self,
        class_root: &str,
    ) -> Option<crate::model::ValueType> {
        if self.transparent_scalar_kinds.is_empty() {
            return None;
        }
        let generation = self.transparent_scalar_kinds.generation();
        let stripped = class_root
            .trim()
            .trim_start_matches("&mut ")
            .trim_start_matches('&')
            .trim_start_matches("mut ")
            .trim();
        let lookup = stripped
            .split_once('<')
            .map(|(bare, _)| bare)
            .unwrap_or(stripped);
        let leaf = lookup.rsplit("::").next().unwrap_or(lookup);
        let mut cache = self.transparent_scalar_kinds_by_leaf.borrow_mut();
        if cache
            .as_ref()
            .is_none_or(|(cached_gen, _)| *cached_gen != generation)
        {
            *cache = Some((
                generation,
                build_transparent_leaf_index(&self.transparent_scalar_kinds),
            ));
        }
        let bucket = cache.as_ref()?.1.get(leaf)?;
        lookup_transparent_in_bucket(bucket, stripped, lookup, leaf)
    }

    /// Inner field-row layout of a harvested by-value
    /// `#[repr(transparent)]` ADT, or `None`.
    ///
    /// Dual-publish and unique-suffix lookup match
    /// [`Self::transparent_scalar_kind`]. A pointer inner is the
    /// pointer spelling (`*mut PyObject`); `field_row_lltype` of the
    /// wrapper is that inner's lltype (`rordereddict.py` `get_ll_dict`;
    /// `lltype.py` `_interior_ptr._expose` of a Ptr field).
    pub(crate) fn transparent_inner_field(&self, class_root: &str) -> Option<String> {
        if self.transparent_inners.is_empty() {
            return None;
        }
        let generation = self.transparent_inners.generation();
        let stripped = class_root
            .trim()
            .trim_start_matches("&mut ")
            .trim_start_matches('&')
            .trim_start_matches("mut ")
            .trim();
        let lookup = stripped
            .split_once('<')
            .map(|(bare, _)| bare)
            .unwrap_or(stripped);
        let leaf = lookup.rsplit("::").next().unwrap_or(lookup);
        let mut cache = self.transparent_inners_by_leaf.borrow_mut();
        if cache
            .as_ref()
            .is_none_or(|(cached_gen, _)| *cached_gen != generation)
        {
            *cache = Some((
                generation,
                build_transparent_leaf_index(&self.transparent_inners),
            ));
        }
        let bucket = cache.as_ref()?.1.get(leaf)?;
        lookup_transparent_in_bucket(bucket, stripped, lookup, leaf)
    }

    /// Record the unique non-ZST field layout of a
    /// `#[repr(transparent)]` wrapper. Skips a self-mapping and an
    /// empty inner.
    pub(crate) fn note_transparent_inner(
        &mut self,
        key: impl Into<String>,
        inner: impl Into<String>,
    ) {
        let key = key.into();
        let inner = inner.into();
        if key.is_empty() || inner.is_empty() || key == inner {
            return;
        }
        if !self.transparent_inners.contains_key(&key) {
            self.transparent_inners.insert(key, inner);
            self.transparent_inners_by_leaf.borrow_mut().take();
        }
    }

    /// Look up a field's type.  For array-typed fields like
    /// `Vec<Point>`, this returns the full type string `"Vec<Point>"`.
    /// Callers use `array_element_type_from_str` to extract `"Point"`.
    ///
    /// Resolution order: (1) exact registered key, then (2) canonical
    /// lexical resolution through `STRUCT_ORIGIN_REGISTRY` (PyPy
    /// `bookkeeper.getdesc(value)` analog) on the receiver leaf —
    /// registration dual-publishes bare + canonical so both spellings
    /// land at the same field list.  (3) crate-prefix-tolerant
    /// suffix-match shim absorbs `pyre_object::functional::W_X` vs
    /// `functional::W_X` divergence — orthogonal to lexical scope
    /// resolution, kept for test entries (`parse::parse_source`)
    /// that bypass `analyze_pipeline_from_module_paths`'s
    /// `register_struct_origins`.
    pub fn field_type(&self, owner: &str, field_name: &str) -> Option<&str> {
        self.lookup_fields(owner)?
            .iter()
            .find(|row| row.name == field_name)
            .map(|row| row.ty.as_str())
    }

    /// True when `class_root` or its generic-stripped lookup is in
    /// `raw_word_owners`. An empty set (unharvested fixture) is never a
    /// member, so the `GcKind::Raw` mint gate stays in force.
    /// Instantiation suffix is a class-root paint, not a TypeDecl
    /// (`type_decl_from_owner_index`).
    pub(crate) fn raw_word_owner_contains(&self, class_root: &str) -> bool {
        Self::owner_set_contains(&self.raw_word_owners, class_root)
    }

    /// True when `owner` is a Rust-repr instance with a field that points to
    /// a raw struct.
    ///
    /// `rclass.py` `InstanceRepr._setup_repr` picks `GcStruct` or `Struct`
    /// from the allocation flavor. The layouts here read that flavor off the
    /// owner's pointer fields, and a field spelled as an address word
    /// ([`Self::erase_raw_struct_pointer`]) no longer shows it. An owner in
    /// `raw_word_owners` is raw storage by its own declaration, and one in
    /// `raw_alloc_flavor_structs` declares `_alloc_flavor_ = 'raw'`
    /// (`rmodel.py` `getgcflavor`).
    pub(crate) fn instance_points_to_raw_struct(
        &self,
        owner: &str,
        raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    ) -> bool {
        !self.raw_word_owner_contains(owner)
            && !crate::front::llbc_hints::alloc_flavor_raw_contains(raw_alloc_flavor_structs, owner)
            && self.lookup_fields(owner).into_iter().flatten().any(|row| {
                let inner = self.transparent_inner_field(&row.ty);
                let ty = inner.as_deref().unwrap_or(&row.ty);
                self.erase_raw_struct_pointer(ty) != ty
            })
    }

    /// `_gckind` of the STRUCT `owner` names, whose layout is `layout`.
    ///
    /// A declared GC struct is `'gc'` and declared raw storage is `'raw'`,
    /// also with an immutable GC pointer field: `jtransform.py`
    /// `rewrite_op_getfield` reads such a field of a raw struct. Every other
    /// owner is read off its fields. A layout that holds a GC pointer,
    /// including one inside an inlined by-value struct
    /// (`StructLayout::from_type_strings`), is a `GcStruct`: `new` defaults
    /// its Size descr to GC, and `rewrite_op_setfield` aborts on a Ref store
    /// into a raw one.
    pub(crate) fn layout_gckind(
        &self,
        owner: &str,
        layout: &crate::codewriter::call::StructLayout,
        declared_gc: bool,
        raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    ) -> crate::translator::rtyper::lltypesystem::lltype::GcKind {
        use crate::translator::rtyper::lltypesystem::lltype::GcKind;
        if declared_gc {
            GcKind::Gc
        } else if self.names_raw_word_owner(owner) {
            GcKind::Raw
        } else if layout.holds_gc_pointer()
            || self.instance_points_to_raw_struct(owner, raw_alloc_flavor_structs)
        {
            GcKind::Gc
        } else {
            GcKind::Raw
        }
    }

    pub(crate) fn has_exact_layout(&self, id: majit_ir::descr::StructId) -> bool {
        self.exact_layout_ids.binary_search(&id).is_ok()
    }

    /// True when the harvested row for `owner.field_name` came from a
    /// `FieldDecl` whose `name` was `None`. False for a declared name,
    /// including a declared `__pos_N`, and when the owner has no such row.
    pub fn field_is_positional(&self, owner: &str, field_name: &str) -> bool {
        self.lookup_fields(owner)
            .into_iter()
            .flatten()
            .find(|row| row.name == field_name)
            .is_some_and(|row| row.is_positional)
    }

    /// Declared field name at `index` for `owner`, using this registry's
    /// own key convention ([`Self::lookup_fields`]). `None` when `owner`
    /// has no row, the index is past the harvested list, or that slot's
    /// name is empty.
    pub fn field_name_at(&self, owner: &str, index: usize) -> Option<&str> {
        let row = self.lookup_fields(owner)?.get(index)?;
        (!row.name.is_empty()).then_some(row.name.as_str())
    }

    /// True when `owner` is registered as an enum base class — its sole
    /// row is the synthetic `__discriminant` tag (`rclass.py:499-518`: the
    /// sum-type base carries only the discriminant, each variant subclass
    /// carries its own payload fields under `{enum}::{variant}` keys).  A
    /// struct or non-enum owner has its own field rows and returns false.
    ///
    /// The discriminator is the row shape, not a stored type-kind flag,
    /// because the registry erases `TypeDeclKind` once rows are projected.
    /// That is sound: `__discriminant` is a reserved key emitted only by
    /// the enum-base row builder in `front/mir.rs`; a `TypeDeclKind::Struct`
    /// projects its real Rust field names, none of which is `__discriminant`
    /// (`from_type_strings` skips synthetic `__pad`/typeptr rows and never
    /// mints that name).  So a real single-field struct cannot be
    /// misclassified as an enum base.
    /// Field rows for `owner`, after the same generic-argument strip and
    /// suffix resolution as [`Self::lookup_fields`]. `None` when the owner
    /// is not registered.
    pub(crate) fn field_rows(&self, owner: &str) -> Option<&[FieldRow]> {
        self.lookup_fields(owner)
    }

    /// Rows used to intern a struct-root ClassDef.
    ///
    /// Exact harvest key first, then a unique crate-prefixed key of a
    /// crate-stripped intern spelling (`celldict::ModuleDictStrategy` vs
    /// `pyre_object::celldict::ModuleDictStrategy` after
    /// `promote_cross_crate_stripped_keys` drops the stripped alias). A
    /// concrete instantiation's crate-prefixed key
    /// (`TryFromPrimitiveError<SreOpcode>` →
    /// `num_enum::TryFromPrimitiveError<SreOpcode>`) is preferred to its
    /// template. The bare leaf (`ModuleDictStrategy`) is a suffix of that
    /// intern spelling and would make [`Self::unique_suffix_owner_key`]
    /// ambiguous, so it is ignored here. [`Self::lookup_fields`] remains
    /// the template-row fallback (`RangeInclusive<i64>` → `RangeInclusive`).
    ///
    /// A template name whose class identity is its unique instantiation
    /// (`record_struct_id`) is that one class object (`bookkeeper.py`
    /// `getuniqueclassdef`), so its rows are the instantiation's resolved
    /// rows. The `??TypeVar` rows of the template are not its field list.
    pub(crate) fn intern_field_rows(&self, owner: &str) -> Option<&[FieldRow]> {
        let rows = if let Some(rows) = self.fields.get(owner) {
            rows.as_slice()
        } else if let Some(key) = self.unique_longer_owner_key(owner) {
            self.fields.get(key)?.as_slice()
        } else {
            self.lookup_fields(owner)?
        };
        if crate::front::mir::field_rows_are_unresolved_template(rows)
            && let Some(Some(ci)) = self.class_identity.get(owner)
            && let Some(resolved) = self.fields.get(&ci.spelling)
            && !crate::front::mir::field_rows_are_unresolved_template(resolved)
        {
            return Some(resolved.as_slice());
        }
        Some(rows)
    }

    /// Internable struct-root spelling: an unsuffixed harvest hit
    /// (exact or crate-prefixed), or the split-struct template set
    /// (`struct_instantiation_suffix`: the entry family, a struct whose
    /// template field names that family parametrized by its own type
    /// variables, a generic struct in a harvested foreign-body crate,
    /// plus a local generic with two or more concrete suffixes). A
    /// broad `field_rows` knownness seeds every suffixed closure /
    /// Option and union-fails their `call_once`.
    pub(crate) fn struct_root_rows_known(&self, root: &str) -> bool {
        if self.intern_field_rows(root).is_none() {
            return false;
        }
        if majit_ir::descr::strip_instantiation_suffix(root) == root {
            return true;
        }
        if self.owner_in_foreign_body_crate(root) {
            return true;
        }
        if self
            .class_identity
            .get(root)
            .is_some_and(|slot| slot.is_some())
        {
            return true;
        }
        let stripped = majit_ir::descr::strip_instantiation_suffix(root);
        crate::front::mir::entry_family_is_entry_path(stripped)
            || stripped == "Entry"
            || self.template_holds_split_entry_family(stripped)
    }

    /// Template field rows name the split entry family (`rordereddict.py`
    /// `get_ll_dict`'s `DICTENTRY` / `DICTENTRYARRAY`) with this struct's
    /// own type variables, or a by-value / pointer field whose resolved
    /// head's template does. That struct is one class per instantiation
    /// (`bookkeeper.py` `getuniqueclassdef`), the same rule as
    /// `entry_family_holder_struct_instantiation_suffix`. Rows stay on
    /// the bare template; `??TypeVar` is substituted later. A resolved
    /// key already on the path is not another class (`bookkeeper.py`
    /// `getdesc`).
    pub(crate) fn template_holds_split_entry_family(&self, root: &str) -> bool {
        self.template_holds_split_entry_family_along(root, &mut HashSet::new())
    }

    fn template_holds_split_entry_family_along(
        &self,
        root: &str,
        visited: &mut HashSet<String>,
    ) -> bool {
        let template = majit_ir::descr::strip_instantiation_suffix(root);
        if !visited.insert(template.to_string()) {
            return false;
        }
        let spellings: Vec<String> = {
            let Some(rows) = self.lookup_fields(template) else {
                return false;
            };
            rows.iter().map(|row| row.ty.clone()).collect()
        };
        let holds = spellings
            .iter()
            .any(|spelling| self.row_spelling_holds_split_entry_family(spelling, visited));
        holds
    }

    fn row_spelling_holds_split_entry_family(
        &self,
        spelling: &str,
        visited: &mut HashSet<String>,
    ) -> bool {
        let peeled = peel_row_pointer_indirections(spelling);
        if peeled.starts_with('[') || peeled.starts_with('(') {
            return false;
        }
        let Some(span) = majit_ir::descr::generic_args_span(peeled) else {
            return false;
        };
        if !span.contains("??TypeVar") {
            return false;
        }
        let Some(head_end) = peeled.find('<') else {
            return false;
        };
        let head = peeled[..head_end].trim();
        if head.is_empty() || head.contains('[') || head.contains('(') {
            return false;
        }
        // `Bookkeeper.getdesc` keys one descriptor per class object. The
        // row head resolves to that one registered identity; another type
        // that shares the last segment is not this head. A bare head
        // resolves only when its bare key is registered with one identity
        // (`harden_duplicate_leaf_metadata` withdraws an ambiguous leaf).
        // An unresolvable head is not the entry family.
        let Some(path) = self.resolved_row_head_path(head) else {
            return false;
        };
        if entry_family_path_spelling(&path) {
            return true;
        }
        // Nested holder: `PtrW<K,V> { inner: *mut H<K,V> }` where `H`
        // holds `Ptr(DICTENTRYARRAY)` (`rordereddict.py` `get_ll_dict`).
        // The arguments above name this struct's type variables, the
        // registry-side analog of `adt_node_type_subst` mentioning a
        // type variable. Arrays and slices were declined above.
        self.resolved_owner_key(head)
            .is_some_and(|key| self.template_holds_split_entry_family_along(&key, visited))
    }

    /// Qualified path of `head`'s one registered class identity.
    ///
    /// Exact key, then the same resolution as [`Self::resolved_owner_key`].
    /// `class_identity` supplies the declaration spelling when harvest
    /// wrote one (`Bookkeeper.getdesc`). `Some(None)` is two declarations
    /// sharing the spelling and does not resolve. A bare head with no
    /// registered bare key does not resolve, even when one qualified key
    /// ends in that leaf.
    fn resolved_row_head_path(&self, head: &str) -> Option<String> {
        let bare = !head.contains("::");
        if bare && !self.fields.contains_key(head) {
            return None;
        }
        let key = self.resolved_owner_key(head)?;
        match self.class_identity.get(&key) {
            Some(Some(identity)) => Some(identity.spelling.clone()),
            Some(None) => None,
            None if bare => None,
            None => Some(key),
        }
    }

    /// Harvest-set membership for a class root. Exact key, then the
    /// generic-args-stripped TypeDecl spelling (`strip_generic_args`),
    /// the same fallback `type_decl_from_owner_index` uses:
    /// Instantiation suffix is a class-root paint, not a TypeDecl.
    /// `Request<Utf8Drive>` shares the `Request` harvest key.
    fn owner_set_contains(set: &std::collections::HashSet<String>, root: &str) -> bool {
        if set.is_empty() {
            return false;
        }
        fn hit(set: &std::collections::HashSet<String>, key: &str) -> bool {
            if set.contains(key) {
                return true;
            }
            let canonical = majit_ir::descr::canonical_struct_name_cow(key);
            canonical.as_ref() != key && set.contains(canonical.as_ref())
        }
        if hit(set, root) {
            return true;
        }
        let stripped = majit_ir::descr::strip_generic_args(root);
        stripped.as_ref() != root && hit(set, stripped.as_ref())
    }

    /// `adt_def_is_raw_storage` (`_gckind == 'raw'` word-storage ADT).
    /// A closure env is raw storage but not a C struct
    /// (`raw_struct_ptr_from_layout` / `note_raw_word_owner`).
    pub(crate) fn is_raw_word_struct_owner(&self, root: &str) -> bool {
        let leaf = root.rsplit("::").next().unwrap_or(root);
        let leaf = majit_ir::descr::strip_generic_args(leaf);
        if majit_charon_reader::ullbc::is_closure_leaf(leaf.as_ref()) {
            return false;
        }
        Self::owner_set_contains(&self.raw_word_owners, root)
    }

    /// `descr.py` `get_type_flag` is FLAG_POINTER only when
    /// `TYPE.TO._gckind == 'gc'`. A `*mut T` / `*const T` whose `T` is
    /// declared raw storage answers as the erased raw word `*const u8`
    /// (`rffi.py` `VOIDP`). Every other spelling is returned unchanged,
    /// a `&T` field included: the front keeps that on the Ref bank. A
    /// `&*mut T` field holds the `*mut T` word and answers like it.
    pub(crate) fn erase_raw_struct_pointer<'t>(&self, type_str: &'t str) -> &'t str {
        let spelling = crate::front::typestr::borrowed_pointer_word(type_str);
        let pointee = spelling
            .strip_prefix("*mut ")
            .or_else(|| spelling.strip_prefix("*const "));
        match pointee {
            Some(pointee) if self.names_raw_word_owner(pointee) => "*const u8",
            _ => type_str,
        }
    }

    /// True when `name` is one owner and that owner is raw storage.
    ///
    /// `class_identity` records a bare leaf two modules share as `None`: the
    /// other may be a GC struct. A leaf with one identity is that
    /// declaration. A leaf without a record is a declaration that has no
    /// class, a fieldless enum for one.
    pub(crate) fn names_raw_word_owner(&self, name: &str) -> bool {
        // A path inside an argument (`S<a::Arg>`) does not qualify the owner.
        let owner = majit_ir::descr::strip_generic_args(name.trim());
        if !self.is_raw_word_struct_owner(&owner) {
            return false;
        }
        match self.class_identity.get(owner.as_ref()) {
            Some(None) => owner.contains("::"),
            Some(Some(identity)) => self.is_raw_word_struct_owner(&identity.spelling),
            None => true,
        }
    }

    /// `rlist.py` `ListRepr.items`: `_items` is an object-ref `GcArray`.
    pub(crate) fn is_list_items_gcarray_owner(&self, root: &str) -> bool {
        self.intern_field_rows(root)
            .is_some_and(rows_have_object_ref_items_field)
    }

    pub fn is_enum_base(&self, owner: &str) -> bool {
        self.lookup_fields(owner)
            .is_some_and(|rows| matches!(rows, [row] if row.name == "__discriminant"))
    }

    /// The registry key of the discriminant-only enum base `owner` names.
    ///
    /// `lookup_fields` accepts a crate-prefixed or generic spelling, but the
    /// class cache keys the string it is given.  Returning the registered
    /// key (`pyopcode::StepResult`) rather than the ctor's longer spelling
    /// (`pyre_interpreter::pyopcode::StepResult`) makes both intern to one
    /// `ClassDef`.
    pub fn enum_base_registry_key(&self, owner: &str) -> Option<String> {
        let stripped = majit_ir::descr::strip_generic_args(owner);
        let owner = stripped.as_ref();
        let is_disc = |rows: &[FieldRow]| matches!(rows, [row] if row.name == "__discriminant");
        if self.fields.get(owner).is_some_and(|rows| is_disc(rows)) {
            return Some(owner.to_string());
        }
        let receiver_leaf = owner.rsplit("::").next().unwrap_or(owner);
        let canonical = majit_ir::descr::canonical_struct_name_cow(receiver_leaf);
        if canonical.as_ref() != receiver_leaf
            && self
                .fields
                .get(canonical.as_ref())
                .is_some_and(|rows| is_disc(rows))
        {
            return Some(canonical.into_owned());
        }
        let key = self.unique_suffix_owner_key(owner)?.to_string();
        self.fields
            .get(&key)
            .filter(|rows| is_disc(rows))
            .map(|_| key)
    }

    /// A payload variant under this enum base. A fieldless enum has none,
    /// so its value stays an integer; a payload enum's address is a pointer
    /// (`rclass.py` variant subclass under the discriminant-only base).
    pub fn enum_base_has_payload(&self, owner: &str) -> bool {
        if !self.is_enum_base(owner) {
            return false;
        }
        let canonical_owner = majit_ir::descr::canonical_struct_name_cow(owner);
        let parent_leaf = canonical_owner
            .rsplit("::")
            .next()
            .unwrap_or(canonical_owner.as_ref());
        self.ensure_field_path_index();
        let index = self.field_path_index.borrow();
        let index = index.as_ref().expect("path index built");
        index.by_parent_last.get(parent_leaf).is_some_and(|bucket| {
            bucket.iter().any(|key| {
                key.rsplit_once("::").is_some_and(|(parent, _variant)| {
                    majit_ir::descr::canonical_struct_name_cow(parent).as_ref()
                        == canonical_owner.as_ref()
                        && self
                            .fields
                            .get(&**key)
                            .is_some_and(|rows| rows.iter().any(|row| row.name != "__discriminant"))
                })
            })
        })
    }

    /// Harvested type of `field_name` on `owner` itself, or on one of
    /// its enum variants (`rclass.py` variant subclass under the
    /// discriminant-only base).
    ///
    /// Rust keeps fields and methods in separate namespaces, while the
    /// RPython class model used by the annotator has one attribute namespace.
    /// A method on an enum base therefore also collides with a same-named
    /// payload field on a variant: seeding that method on the base would make
    /// the variant constructor inherit a function as the field's default.
    /// Variant keys group by the parent path's last segment, the same
    /// leaf `canonical_struct_name` keeps. The row check still reads
    /// `fields`, so a replaced field list is visible.
    pub fn owner_or_variant_field_type(&self, owner: &str, field_name: &str) -> Option<&str> {
        if let Some(ty) = self.field_type(owner, field_name) {
            return Some(ty);
        }
        if !self.is_enum_base(owner) {
            return None;
        }
        let canonical_owner = majit_ir::descr::canonical_struct_name_cow(owner);
        let parent_leaf = canonical_owner
            .rsplit("::")
            .next()
            .unwrap_or(canonical_owner.as_ref());
        self.ensure_field_path_index();
        let index = self.field_path_index.borrow();
        let index = index.as_ref().expect("path index built");
        let bucket = index.by_parent_last.get(parent_leaf)?;
        for key in bucket {
            let Some((parent, _variant)) = key.rsplit_once("::") else {
                continue;
            };
            if majit_ir::descr::canonical_struct_name_cow(parent).as_ref()
                != canonical_owner.as_ref()
            {
                continue;
            }
            if let Some(ty) = self.fields.get(&**key).and_then(|rows| {
                rows.iter()
                    .find(|row| row.name == field_name)
                    .map(|row| row.ty.as_str())
            }) {
                return Some(ty);
            }
        }
        None
    }

    /// Whether `owner` itself, or one of its enum variants, declares
    /// `field_name`.
    pub fn owner_or_variant_has_field(&self, owner: &str, field_name: &str) -> bool {
        self.owner_or_variant_field_type(owner, field_name)
            .is_some()
    }

    /// Drop the suffix buckets. [`FieldRows`] also records a key-set
    /// fingerprint, so a later lookup rebuilds after any key insert or
    /// remove; this drops the buckets immediately.
    pub(crate) fn invalidate_field_path_index(&self) {
        self.field_path_index.borrow_mut().take();
        self.gcarray_item_index.borrow_mut().take();
        self.foreign_body_owner_index.borrow_mut().take();
    }

    /// Remove one registered key and drop the suffix buckets.
    pub(crate) fn remove_field(&mut self, key: &str) -> Option<Vec<FieldRow>> {
        let removed = self.fields.remove(key);
        if removed.is_some() {
            self.invalidate_field_path_index();
        }
        removed
    }

    pub(crate) fn lookup_fields(&self, owner: &str) -> Option<&[FieldRow]> {
        // A per-instantiation enum spelling (`Result<Tuple>`,
        // `Result<Tuple>::Ok`) shares the bare template's rows: the
        // reference-payload split exists only to separate annotator attr
        // unification across instantiations, not to give each one its own
        // row layout.  Drop the `<…>` argument span (keeping any trailing
        // `::variant`) so the lookup resolves under the bare key the
        // template registered.
        let stripped = majit_ir::descr::strip_generic_args(owner);
        let owner = stripped.as_ref();
        if let Some(fields) = self.fields.get(owner) {
            return Some(fields.as_slice());
        }
        // Canonical lexical resolution: bare receiver leaves resolve
        // through `STRUCT_ORIGIN_REGISTRY` (PyPy `bookkeeper.getdesc`
        // analog).  Registration dual-publishes bare + canonical, so a
        // miss on the exact owner falls through canonical-leaf lookup
        // before the suffix-match shim below.
        let receiver_leaf = owner.rsplit("::").next().unwrap_or(owner);
        let canonical = majit_ir::descr::canonical_struct_name_cow(receiver_leaf);
        if canonical.as_ref() != receiver_leaf
            // A qualified miss must not bind a different module's class
            // merely because its leaf has a registered canonical origin.
            && (!owner.contains("::")
                || is_path_suffix(owner, canonical.as_ref())
                || is_path_suffix(canonical.as_ref(), owner))
            && let Some(fields) = self.fields.get(canonical.as_ref())
        {
            return Some(fields.as_slice());
        }
        self.unique_suffix_owner_entry(owner).map(|(_, rows)| rows)
    }

    /// Registry key [`Self::lookup_fields`] resolved `owner` to.
    pub(crate) fn resolved_owner_key(&self, owner: &str) -> Option<String> {
        let stripped = majit_ir::descr::strip_generic_args(owner);
        let owner = stripped.as_ref();
        if self.fields.contains_key(owner) {
            return Some(owner.to_string());
        }
        let receiver_leaf = owner.rsplit("::").next().unwrap_or(owner);
        let canonical = majit_ir::descr::canonical_struct_name_cow(receiver_leaf);
        if canonical.as_ref() != receiver_leaf && self.fields.contains_key(canonical.as_ref()) {
            return Some(canonical.into_owned());
        }
        self.unique_suffix_owner_key(owner).map(str::to_string)
    }

    pub(crate) fn promote_cross_crate_object_headed_layouts(&mut self) {
        use LayoutKind::{ObjectHeaded, Record};

        loop {
            let mut promoted_ids = Vec::new();

            let identities: Vec<ClassIdentity> = self
                .class_identity
                .values()
                .filter_map(Option::as_ref)
                .cloned()
                .collect();
            for identity in &identities {
                if identity.layout_kind != Record || promoted_ids.contains(&identity.id) {
                    continue;
                }
                let Some(field0) = self
                    .intern_field_rows(&identity.spelling)
                    .and_then(|rows| rows.first())
                else {
                    continue;
                };
                let field0_ty = field0.ty.trim().to_owned();
                if peel_one_row_indirection(&field0_ty).is_some() {
                    continue;
                }
                let Some(field0_key) = self.resolved_owner_key(&field0_ty) else {
                    continue;
                };
                let Some(field0_identity) = self
                    .class_identity
                    .get(&field0_key)
                    .and_then(Option::as_ref)
                else {
                    continue;
                };
                if field0_identity.layout_kind == ObjectHeaded {
                    promoted_ids.push(identity.id);
                }
            }

            if promoted_ids.is_empty() {
                break;
            }

            for identity in self.class_identity.values_mut().filter_map(Option::as_mut) {
                if promoted_ids.contains(&identity.id) {
                    identity.layout_kind = ObjectHeaded;
                }
            }
        }
    }

    /// Seed a declared-`Gc` identity from a harvested or fixture name.
    /// Inserts the spelling and its leaf so annotation lookup from either
    /// hits (`note_declared_gc_owner`).
    #[cfg(test)]
    pub(crate) fn note_declared_gc_name(&mut self, name: &str) {
        self.gc_struct_ids
            .insert(majit_ir::descr::StructId::from_canonical(name));
        let leaf = name.rsplit("::").next().unwrap_or(name);
        if leaf != name {
            self.gc_struct_ids
                .insert(majit_ir::descr::StructId::from_canonical(leaf));
        }
        self.gcarray_item_index.borrow_mut().take();
    }

    /// Seed the `core::option::Option` TypeDecl identity a harvest records
    /// (`note_core_option_or_result_struct`). The spelling is the crate-stripped
    /// declaration path, never a bare `Option` leaf.
    #[cfg(test)]
    pub(crate) fn note_core_option_struct(&mut self, spelling: &str) {
        self.option_struct_ids
            .insert(majit_ir::descr::StructId::from_canonical(spelling));
    }

    /// Seed the `core::result::Result` TypeDecl identity a harvest records.
    #[cfg(test)]
    pub(crate) fn note_core_result_struct(&mut self, spelling: &str) {
        self.result_struct_ids
            .insert(majit_ir::descr::StructId::from_canonical(spelling));
    }

    /// Record a FunDecl crate root when that FunDecl has a body and the
    /// crate is not already a local alias root.
    pub(crate) fn note_foreign_body_crate_root(&mut self, root: &str) {
        if root == "crate" || crate::local_crates::is_local_crate_root(root) {
            return;
        }
        if !self.foreign_body_roots.iter().any(|r| r == root) {
            self.foreign_body_roots.push(root.to_string());
            self.foreign_body_owner_index.borrow_mut().take();
        }
    }

    /// Record a foreign FunDecl that lowered a body, so lookup may strip
    /// `crate_root` from this callable's path only (`Bookkeeper.getdesc`).
    pub(crate) fn note_foreign_body_callable(&mut self, crate_root: &str, stripped_path: &str) {
        if crate_root == "crate"
            || crate::local_crates::is_local_crate_root(crate_root)
            || stripped_path.is_empty()
        {
            return;
        }
        if !self
            .foreign_callables
            .iter()
            .any(|(root, path)| path == stripped_path && root == crate_root)
        {
            self.foreign_callables
                .push((crate_root.to_string(), stripped_path.to_string()));
        }
    }

    /// True when a harvested TypeDecl path for `owner` starts with a
    /// foreign-body crate root recorded on this registry. A generic struct
    /// in that crate is its own class per instantiation
    /// (`bookkeeper.py` `getuniqueclassdef`); local-crate structs stay
    /// unsuffixed so closures are not seeded from template rows.
    ///
    /// Intern spellings are often crate-stripped (`ops::range::RangeInclusive`
    /// after `core::` is dropped). Those no longer start with the harvested
    /// crate root; match them against registry keys that still do.
    pub(crate) fn owner_in_foreign_body_crate(&self, owner: &str) -> bool {
        if self.foreign_body_roots.is_empty() {
            return false;
        }
        let stripped = majit_ir::descr::strip_generic_args(owner);
        let crate_root = stripped.split("::").next().unwrap_or(stripped.as_ref());
        if self.foreign_body_roots.iter().any(|r| r == crate_root) {
            return true;
        }
        let leaf = stripped.rsplit("::").next().unwrap_or(stripped.as_ref());
        self.ensure_foreign_body_owner_index();
        let index = self.foreign_body_owner_index.borrow();
        let Some(index) = index.as_ref() else {
            return false;
        };
        if leaf == crate_root {
            return index.foreign_raw_leaves.contains(leaf);
        }
        let tail = crate_relative_struct_path(stripped.as_ref(), &self.foreign_body_roots);
        index.foreign_relative_tails.contains(tail)
    }

    fn ensure_foreign_body_owner_index(&self) {
        let len = self.fields.len();
        let key_fp = self.fields.key_fp();
        if self
            .foreign_body_owner_index
            .borrow()
            .as_ref()
            .is_some_and(|index| {
                index.fields_len == len
                    && index.fields_key_fp == key_fp
                    && index.foreign_roots == self.foreign_body_roots
            })
        {
            return;
        }
        let built = ForeignBodyOwnerIndex::build(&self.fields, &self.foreign_body_roots);
        *self.foreign_body_owner_index.borrow_mut() = Some(built);
    }

    /// Registry key that is a strict path-prefix of `owner` (crate-prefixed
    /// harvest of a crate-stripped intern spelling). A generic suffix is
    /// kept on the first pass; the stripped spelling is the fallback when
    /// that finds no unique match. The bare leaf alias is a suffix of
    /// `owner` and is ignored.
    fn unique_longer_owner_key<'a>(&'a self, owner: &str) -> Option<&'a str> {
        let stripped = majit_ir::descr::strip_generic_args(owner);
        let matched = if stripped.as_ref() == owner {
            self.unique_longer_owner_key_for(owner)
        } else {
            self.unique_longer_owner_key_for(owner)
                .or_else(|| self.unique_longer_owner_key_for(stripped.as_ref()))
        }?;
        self.fields
            .get_key_value(&*matched)
            .map(|(key, _)| key.as_str())
    }

    fn unique_longer_owner_key_for(&self, owner: &str) -> Option<std::sync::Arc<str>> {
        let leaf = owner.rsplit("::").next().unwrap_or(owner);
        self.ensure_field_path_index();
        let index = self.field_path_index.borrow();
        let index = index.as_ref().expect("path index built");
        let mut found: Option<std::sync::Arc<str>> = None;
        let mut ambiguous = false;
        if let Some(bucket) = index.by_last.get(leaf) {
            for key in bucket {
                if !is_path_suffix(key, owner) {
                    continue;
                }
                if found.is_some() {
                    ambiguous = true;
                    break;
                }
                found = Some(std::sync::Arc::clone(key));
            }
        }
        if ambiguous { None } else { found }
    }

    fn unique_suffix_owner_entry<'a>(&'a self, owner: &str) -> Option<(&'a str, &'a [FieldRow])> {
        // Two path-suffix-related keys share their last `::` segment, so
        // the bucket is the full candidate set. More than one match is
        // still `None`.
        self.ensure_field_path_index();
        let matched = {
            let index = self.field_path_index.borrow();
            let index = index.as_ref().expect("path index built");
            if let Some(cached) = index.unique_suffix_cache.borrow().get(owner) {
                cached.clone()
            } else {
                let leaf = owner.rsplit("::").next().unwrap_or(owner);
                let mut found: Option<std::sync::Arc<str>> = None;
                let mut ambiguous = false;
                if let Some(bucket) = index.by_last.get(leaf) {
                    for key in bucket {
                        if !(is_path_suffix(owner, key) || is_path_suffix(key, owner)) {
                            continue;
                        }
                        if owner.contains("::") && !key.contains("::") {
                            let canonical = majit_ir::descr::canonical_struct_name_cow(key);
                            if !canonical.contains("::")
                                || !(is_path_suffix(owner, canonical.as_ref())
                                    || is_path_suffix(canonical.as_ref(), owner))
                            {
                                continue;
                            }
                        }
                        if found.is_some() {
                            ambiguous = true;
                            break;
                        }
                        found = Some(std::sync::Arc::clone(key));
                    }
                }
                let result = if ambiguous { None } else { found };
                index
                    .unique_suffix_cache
                    .borrow_mut()
                    .insert(owner.to_string(), result.clone());
                result
            }
        }?;
        self.fields
            .get_key_value(&*matched)
            .map(|(key, rows)| (key.as_str(), rows.as_slice()))
    }

    fn unique_suffix_owner_key<'a>(&'a self, owner: &str) -> Option<&'a str> {
        self.unique_suffix_owner_entry(owner).map(|(key, _)| key)
    }

    /// Run `f` over the registered keys whose last `::` segment is `leaf`.
    pub(crate) fn with_keys_by_last_segment<R>(
        &self,
        leaf: &str,
        f: impl FnOnce(&[std::sync::Arc<str>]) -> R,
    ) -> R {
        self.ensure_field_path_index();
        let index = self.field_path_index.borrow();
        let index = index.as_ref().expect("path index built");
        f(index.by_last.get(leaf).map_or(&[][..], Vec::as_slice))
    }

    fn ensure_field_path_index(&self) {
        let len = self.fields.len();
        let key_fp = self.fields.key_fp();
        let origin_gen = majit_ir::descr::struct_origin_generation();
        if self
            .field_path_index
            .borrow()
            .as_ref()
            .is_some_and(|index| {
                index.len == len && index.key_fp == key_fp && index.origin_gen == origin_gen
            })
        {
            return;
        }
        let built = FieldPathIndex::build(&self.fields, key_fp, origin_gen);
        *self.field_path_index.borrow_mut() = Some(built);
    }
}

/// Derived intern keys of non-GC `GcArray` ITEM Structs. Fingerprint
/// follows [`FieldPathIndex`], plus the declared-GC set length and
/// `class_identity` length: `note_declared_gc` / harvest identity can
/// land after a `fields` insert.
#[derive(Clone, Debug)]
pub(crate) struct GcArrayItemIndex {
    pub(crate) len: usize,
    pub(crate) key_fp: u64,
    pub(crate) gc_len: usize,
    pub(crate) identity_gen: u64,
    pub(crate) keys: rustc_hash::FxHashSet<String>,
    pub(crate) candidate_leaves: rustc_hash::FxHashSet<String>,
}

/// Precomputed lookup sets for [`StructFieldRegistry::owner_in_foreign_body_crate`].
#[derive(Clone, Debug)]
pub(crate) struct ForeignBodyOwnerIndex {
    fields_len: usize,
    fields_key_fp: u64,
    foreign_roots: Vec<String>,
    foreign_raw_leaves: rustc_hash::FxHashSet<String>,
    foreign_relative_tails: rustc_hash::FxHashSet<String>,
}

impl ForeignBodyOwnerIndex {
    fn build(fields: &FieldRows, foreign_roots: &[String]) -> Self {
        let mut foreign_raw_leaves = rustc_hash::FxHashSet::default();
        let mut foreign_relative_tails = rustc_hash::FxHashSet::default();
        for key in fields.keys() {
            let raw_root = key.split("::").next().unwrap_or(key.as_str());
            let raw_is_foreign = foreign_roots.iter().any(|r| r == raw_root);
            if raw_is_foreign {
                let raw_leaf = key.rsplit("::").next().unwrap_or(key.as_str());
                foreign_raw_leaves.insert(raw_leaf.to_string());
            }
            if !key.starts_with('<') && !raw_is_foreign {
                continue;
            }
            let ks = majit_ir::descr::strip_generic_args(key);
            let ks_root = ks.split("::").next().unwrap_or(ks.as_ref());
            if foreign_roots.iter().any(|r| r == ks_root) {
                let rel = crate_relative_struct_path(ks.as_ref(), foreign_roots);
                foreign_relative_tails.insert(rel.to_string());
            }
        }
        Self {
            fields_len: fields.len(),
            fields_key_fp: fields.key_fp(),
            foreign_roots: foreign_roots.to_vec(),
            foreign_raw_leaves,
            foreign_relative_tails,
        }
    }
}

/// Each key is allocated once and shared by the two bucket maps.
#[derive(Clone, Debug)]
pub(crate) struct FieldPathIndex {
    len: usize,
    /// [`FieldRows::key_fp`] at the time the buckets were built.
    key_fp: u64,
    /// [`majit_ir::descr::struct_origin_generation`] when the index was built.
    origin_gen: u64,
    /// Last `::` segment → keys ending with that segment.
    by_last: rustc_hash::FxHashMap<String, Vec<std::sync::Arc<str>>>,
    /// Last segment of the parent path → keys with that parent leaf.
    by_parent_last: rustc_hash::FxHashMap<String, Vec<std::sync::Arc<str>>>,
    /// Memoized [`StructFieldRegistry::unique_suffix_owner_entry`] results.
    unique_suffix_cache:
        std::cell::RefCell<rustc_hash::FxHashMap<String, Option<std::sync::Arc<str>>>>,
}

impl FieldPathIndex {
    fn build(fields: &HashMap<String, Vec<FieldRow>>, key_fp: u64, origin_gen: u64) -> Self {
        let mut by_last: rustc_hash::FxHashMap<String, Vec<std::sync::Arc<str>>> =
            rustc_hash::FxHashMap::default();
        let mut by_parent_last: rustc_hash::FxHashMap<String, Vec<std::sync::Arc<str>>> =
            rustc_hash::FxHashMap::default();
        for key in fields.keys() {
            let shared: std::sync::Arc<str> = std::sync::Arc::from(key.as_str());
            let leaf = key.rsplit("::").next().unwrap_or(key.as_str());
            by_last
                .entry(leaf.to_string())
                .or_default()
                .push(shared.clone());
            if let Some((parent, _variant)) = key.rsplit_once("::") {
                let parent_leaf = parent.rsplit("::").next().unwrap_or(parent);
                by_parent_last
                    .entry(parent_leaf.to_string())
                    .or_default()
                    .push(shared.clone());
            }
        }
        Self {
            len: fields.len(),
            key_fp,
            origin_gen,
            by_last,
            by_parent_last,
            unique_suffix_cache: std::cell::RefCell::new(rustc_hash::FxHashMap::default()),
        }
    }
}

pub(crate) fn is_path_suffix(longer: &str, shorter: &str) -> bool {
    if longer.len() <= shorter.len() || !longer.ends_with(shorter) {
        return false;
    }
    let prefix_len = longer.len() - shorter.len();
    longer[..prefix_len].ends_with("::")
}

fn build_transparent_leaf_index<T: Clone>(
    map: &HashMap<String, T>,
) -> rustc_hash::FxHashMap<String, Vec<(String, T)>> {
    let mut by_leaf: rustc_hash::FxHashMap<String, Vec<(String, T)>> =
        rustc_hash::FxHashMap::default();
    for (key, value) in map {
        let raw_leaf = key.rsplit("::").next().unwrap_or(key.as_str());
        by_leaf
            .entry(raw_leaf.to_string())
            .or_default()
            .push((key.clone(), value.clone()));
        if key.contains('<') {
            let bare = majit_ir::descr::strip_instantiation_suffix(key);
            let bare_leaf = bare.rsplit("::").next().unwrap_or(bare);
            if bare_leaf != raw_leaf {
                by_leaf
                    .entry(bare_leaf.to_string())
                    .or_default()
                    .push((key.clone(), value.clone()));
            }
        }
    }
    by_leaf
}

/// Exact, canonical, or unique path-suffix lookup within a single leaf bucket
/// of a `#[repr(transparent)]` registry table. Two crates' `InternalBitFlags`
/// disagree and stay `None`; `FrameAnchor` / `&FrameAnchor` agree on one value.
fn lookup_transparent_in_bucket<T: Clone + PartialEq>(
    bucket: &[(String, T)],
    stripped: &str,
    lookup: &str,
    leaf: &str,
) -> Option<T> {
    if let Some((_, value)) = bucket.iter().find(|(key, _)| key == stripped) {
        return Some(value.clone());
    }
    if lookup != stripped
        && let Some((_, value)) = bucket.iter().find(|(key, _)| key == lookup)
    {
        return Some(value.clone());
    }
    let canonical = majit_ir::descr::canonical_struct_name_cow(lookup);
    if canonical.as_ref() != lookup
        && let Some((_, value)) = bucket.iter().find(|(key, _)| key == canonical.as_ref())
    {
        return Some(value.clone());
    }
    let matches_bare_leaf = !lookup.contains("::");
    let mut found: Option<&T> = None;
    for (key, value) in bucket {
        let key_leaf = key.rsplit("::").next().unwrap_or(key.as_str());
        if key_leaf != leaf {
            continue;
        }
        let matches_lookup = key == lookup || is_path_suffix(key, lookup);
        let matches_leaf = matches_bare_leaf && is_path_suffix(key, leaf);
        if !matches_lookup && !matches_leaf {
            continue;
        }
        match found {
            None => found = Some(value),
            Some(prev) if prev != value => return None,
            Some(_) => {}
        }
    }
    found.cloned()
}

/// Field name → byte offset, plus the declared type's own byte size
/// when the layout table recorded it.
///
/// `symbolic.get_field_token` returns `(offset, size)` for the field
/// lltype. `descr.py` `get_field_descr` passes that size to
/// `get_type_flag`. The size is the type's, not the distance to the next
/// field. A missing size is unknown.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ExactFieldMap {
    offsets: HashMap<String, u64>,
    /// Absent when the declared type has no known size.
    #[serde(default)]
    type_sizes: HashMap<String, u64>,
}

impl ExactFieldMap {
    pub fn from_offsets(offsets: HashMap<String, u64>) -> Self {
        Self {
            offsets,
            type_sizes: HashMap::new(),
        }
    }

    pub fn set_type_size(&mut self, name: &str, size: u64) {
        self.type_sizes.insert(name.to_string(), size);
    }

    pub fn type_size(&self, name: &str) -> Option<u64> {
        self.type_sizes.get(name).copied()
    }
}

impl std::ops::Deref for ExactFieldMap {
    type Target = HashMap<String, u64>;

    fn deref(&self) -> &Self::Target {
        &self.offsets
    }
}

impl std::ops::DerefMut for ExactFieldMap {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.offsets
    }
}

impl<'a> IntoIterator for &'a ExactFieldMap {
    type Item = (&'a String, &'a u64);
    type IntoIter = std::collections::hash_map::Iter<'a, String, u64>;

    fn into_iter(self) -> Self::IntoIter {
        self.offsets.iter()
    }
}

/// Exact memory layout of a type, resolved from Charon's per-target
/// `variant_layouts.field_offsets` in the LLBC (not the `#[repr(C)]`-
/// approximating heuristic).  Keyed in [`SemanticProgram::exact_layouts`]
/// by owner root: a struct leaf / qualified name, or — for an enum
/// variant — `{leaf}::{variant}`.  `field_offsets` carries each field's
/// byte offset and, when known, the declared type's own size; the
/// heuristic provider is used only for roots without an entry here.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ExactLayout {
    /// Total byte size when Charon resolved it.
    pub size: Option<u64>,
    /// Byte alignment when Charon resolved it.
    pub align: Option<u64>,
    /// `field_name → byte offset within the type`, plus the field type's
    /// own size when the layout table recorded it.
    pub field_offsets: ExactFieldMap,
    /// Host Rust layout. Absent on a heuristic-only record. Skipped by
    /// serde: it is rebuilt from Charon whenever metadata is derived.
    #[serde(skip)]
    pub host: Option<crate::front::host_layout::HostLayout>,
}

#[derive(Debug, Clone, Default)]
pub struct SemanticProgram {
    pub functions: Vec<SemanticFunction>,
    /// JIT-hint markers harvested from LLBC, keyed by crate-stripped
    /// function path. Applied even when no `SemanticFunction` was
    /// lowered (a `dont_look_inside` residual has no graph).
    pub harvested_hints: HashMap<String, Vec<String>>,
    /// RPython: known struct types for `get_type_flag(ARRAY.OF)` → FLAG_STRUCT.
    pub known_struct_names: std::collections::HashSet<String>,
    /// Known trait names used to canonicalize local `dyn Trait` family keys.
    pub known_trait_names: std::collections::HashSet<String>,
    /// RPython: struct field types for resolving `op.args[0].concretetype`
    /// on FieldRead-produced array bases.
    pub struct_fields: StructFieldRegistry,
    /// RPython: `_immutable_fields_ = [...]` declared on a class body.
    /// Maps struct name → `(field_name, rank)` pairs whose value never
    /// mutates after construction (or is quasi-immutable).  Both bare and
    /// qualified struct keys are inserted (mirroring `struct_fields`) so
    /// the same lookup logic works across module-prefix variants.  Rank
    /// encoding follows `rpython/rtyper/rclass.py _parse_field_list`.
    pub immutable_fields: HashMap<String, Vec<(String, ImmutableRank)>>,
    /// Classes whose inherent `_freeze_` is a translation-time bool
    /// (`bookkeeper.py` `immutablevalue` `hasattr(x, '_freeze_')`).
    /// Harvested from FunDecls whose impl leaf is `_freeze_`.
    pub freeze_classes: std::collections::HashMap<String, bool>,
    /// Structs whose `_alloc_flavor_<Struct>` marker is `"raw"`.
    /// `rclass.py getgcflavor` / `getinstancerepr` build a raw
    /// `InstanceRepr` for those classdefs. Each key is the class intern
    /// key of the one struct the marker resolves to
    /// (`llbc_hints::harvest_alloc_flavor_raw_from_llbcs`).
    pub raw_alloc_flavor_structs: std::collections::HashSet<String>,
    /// `Tuple<...>` shapes an `@jit.elidable` function returns by value
    /// (`llbc_hints::harvest_elidable_result_tuples`). The call result is
    /// one shared `TUPLE_TYPE` object, so its items are immutable
    /// (`rtuple.py TUPLE_TYPE`).
    pub elidable_result_tuples: std::collections::HashSet<String>,
    /// `_exception_class_<Enum>` rows. Each is the enum intern key, the
    /// raw override list, and the `TypeDecl` variant names in declaration
    /// order (`llbc_hints::harvest_exception_class_hints_from_llbcs`).
    /// The codewriter mints the RPython exception classes from this vec.
    pub exception_class_hints: Vec<crate::front::llbc_hints::ExceptionClassHint>,
    /// Enum discriminant → variant name, keyed by enum type (both the
    /// qualified path and the bare leaf, mirroring `struct_fields`).
    /// The opcode-dispatch MIR extractor reads
    /// `enum_variant_by_discriminant["Instruction"]` to turn a switch
    /// case value (`ExitCase::Const(Int(K))`, the variant discriminant —
    /// which is *not* the variant index) back into the variant name.
    pub enum_variant_by_discriminant: HashMap<String, HashMap<i64, String>>,
    /// `bare_struct_name → defining crate-relative module path`,
    /// harvested from the LLBC `iter_type_decls()` name paths.
    /// Feeds `majit_ir::descr::STRUCT_ORIGIN_REGISTRY` so
    /// `canonical_struct_name` resolves a bare leaf to the qualified
    /// `module::Bare` key the runtime's
    /// `build_object_descr_group_with_def_path` dual-publishes (the
    /// crate prefix is stripped to match that def-path convention).
    pub struct_origins: HashMap<String, String>,
    /// `crate-relative qualified struct name → declaration-ordered
    /// `(field, ValueType)` register classes`, harvested from the LLBC
    /// `iter_type_decls()` struct field types.  Feeds
    /// `annotator::classdesc::register_struct_fields` →
    /// `FORCE_ATTRIBUTES_INTO_CLASSES` so `ClassDef::_init_classdef`
    /// pre-fills `ClassDef.attrs` before the annotator's
    /// `attrs_populated` narrowing gate.  Key drops the crate prefix to
    /// match the qualname `_init_classdef` reads; primitive fields carry
    /// `Int`/`Unsigned`/`Bool`/`Float`, every other shape `Ref(None)`.
    pub struct_field_attrs: HashMap<String, Vec<(String, crate::model::ValueType)>>,
    /// Exact per-type memory layout (byte offsets, size, align) harvested
    /// from Charon's LLBC `type_decl.layout`, keyed by the type's
    /// [`StructId`](majit_ir::descr::StructId) object identity (one entry
    /// per type definition, enum variants included).  Feeds the exact
    /// `LayoutProvider`, replacing the heuristic for types that have an
    /// entry; the heuristic remains the fallback.  Keying on the identity
    /// token rather than a name string makes two distinct definitions
    /// that share a leaf name structurally distinct, removing the
    /// last-writer-wins collision the bare-leaf string key had.
    pub exact_layouts: HashMap<majit_ir::descr::StructId, ExactLayout>,
    /// Resolves a struct / enum-variant name in any spelling (full-crate,
    /// crate-stripped, bare leaf, variant analogs) back to its canonical
    /// [`StructId`](majit_ir::descr::StructId), or `None` for a bare leaf
    /// two distinct modules share.  Registered into
    /// `majit_ir::descr::STRUCT_ID_BY_NAME` so the layout consumers that
    /// only hold a string (`llmemory::FieldOffset`'s `st._name`, a nested
    /// field's rendered type) can reach the identity-keyed layout maps.
    pub struct_ids: HashMap<String, Option<majit_ir::descr::StructId>>,
    /// Annotator-only residual declarations `(path-segments, Signature,
    /// return-lltype)`.  The historical field name covers three sources:
    /// unsafe path aliases, `dont_look_inside` functions whose bodies JitPolicy
    /// excludes, and marked allocation constructors.  All retain an RPython
    /// `FunctionDesc`-equivalent signature without becoming JitCode bodies.
    /// Feeds `CallControl.unsafe_fn_stubs` →
    /// `cutover::register_unsafe_fn_stubs`.
    pub unsafe_fn_stubs: Vec<crate::translator::rtyper::cutover::ResidualStubSpec>,
    /// FunDecl identity plus display spellings of the same callable.
    /// `populate_call_registry_from_call_graphs` aliases each identity
    /// onto a host-name / harvest entry already registered for *this*
    /// FunDecl (`Bookkeeper.getdesc`).
    pub fun_decl_identity_aliases: Vec<crate::translator::rtyper::cutover::FunDeclIdentityAlias>,
    /// Harvested foreign-opaque residual (`ForeignOpaqueMethodExternal`:
    /// display spelling, signature, result shell, FunDecl identity,
    /// whether a string result can be None) from
    /// `front::mir::collect_foreign_opaque_method_externals`.  Feeds
    /// `CallControl.foreign_opaque_method_externals` →
    /// `cutover::register_foreign_opaque_method_externals` so the
    /// `CallTarget::FunctionPath` form (which `impl_method_owner` falls
    /// back to for an opaque owner) resolves instead of panicking
    /// `SomeInstance.getattr` on the classdef-less receiver — the
    /// `register_external` / `@jit.dont_look_inside` analog.
    pub foreign_opaque_method_externals:
        Vec<crate::translator::rtyper::cutover::ForeignOpaqueMethodExternal>,
    /// Functions whose body the MIR loop declined for an ordered atomic
    /// load. The lowering records the declaration; callers do not walk
    /// the body again. `populate_call_registry_from_call_graphs` reads it.
    pub atomic_load_decls:
        Vec<crate::translator::rtyper::lltypesystem::module::ll_extaccessor::DeclinedFunDecl>,
    /// FunDecls stored in a struct FnPtr field by a static initializer.
    /// Each row is `(struct_path, field, callpath)` where `struct_path` is
    /// the crate-stripped defining type path. `FunctionReprBase.call`
    /// `c_graphs` for an indirect call through that slot. Empty until the
    /// first-pass harvest fills it.
    pub fnptr_field_families: Vec<(String, String, String)>,
    /// `(impl_key, trait_leaf, method)` whose rustc vtable slot is the
    /// trait default body (`TraitDecl` provided method, not an override).
    /// Frozen into `JitCodeIndex` so `bytecode_for_address` binds the
    /// base jitcode the way `getfunctionptr(graph)` shares the base
    /// funcptr.
    pub inherited_trait_defaults: Vec<(String, String, String)>,
    /// Live assembler layout table for this translation (`descr.py`
    /// `get_size_descr` cache[STRUCT]). One `Rc` per translation, shared
    /// with every crate's lowering and with `CallControl`.
    pub struct_layouts: crate::codewriter::call::StructLayoutTable,
    /// Local FunDecls harvested for residual-call shims (genc analogue).
    pub residual_fn_catalog: Vec<crate::residual_shim::LlbcFnCatalogEntry>,
}

/// Graph lookup table built from a `SemanticProgram` so registration and
/// codewriter graph discovery can fetch the MIR-built graph for a given
/// (impl_type or trait_root, method) pair by name.
///
/// Callers spell `self_ty_root` two ways: a qualified owner
/// ("pyframe::PyFrame"), or — for a top-level `impl Drop for PyFrame`
/// reached through `for_type` — the bare leaf "PyFrame".  The MIR
/// driver always stores the module-qualified spelling.  To bridge the
/// asymmetry without forcing callers to re-qualify, the lookup indexes
/// every impl method TWICE: once by qualified owner, once by the bare
/// leaf (rsplit on "::").  Bare-leaf collisions across distinct types
/// (e.g. `Drop::drop` on both `PyFrame` and `Other`) are tracked as
/// ambiguous and return None — the caller must then qualify.
pub struct MirGraphLookup<'a> {
    /// Impl methods (inherent + trait-impl): keyed by (self_ty_root, name).
    /// `Ok(&graph)` is a unique hit; `Err(())` marks the slot ambiguous
    /// (two or more graphs share the (owner-spelling, name) tuple).
    impl_methods: HashMap<(&'a str, &'a str), Result<&'a LazyGraph, ()>>,
    /// Trait-default bodies: keyed by (trait_root, name) with self_ty_root None.
    /// `Ok(&graph)` is a unique hit; `Err(())` marks the slot ambiguous
    /// (two distinct traits share a bare leaf + default-method name), so
    /// the caller falls back rather than registering an arbitrary body.
    trait_defaults: HashMap<(&'a str, &'a str), Result<&'a LazyGraph, ()>>,
    /// Free functions (no impl owner, no trait root): keyed by bare name.
    /// `Ok(&graph)` is a unique hit; `Err(())` marks the slot ambiguous
    /// (two or more free functions share a bare name across modules).
    /// Lets ordinary free-function registration and graph discovery resolve
    /// a unique MIR-built graph by its unqualified name.
    free_functions: HashMap<&'a str, Result<&'a LazyGraph, ()>>,
}

impl<'a> MirGraphLookup<'a> {
    /// Build the lookup by walking `program.functions` once.  The
    /// borrows are tied to `program`'s lifetime, so the caller must
    /// keep `program` alive for the duration of the lookup's use.
    pub fn from_program(program: &'a SemanticProgram) -> Self {
        let mut impl_methods: HashMap<(&'a str, &'a str), Result<&'a LazyGraph, ()>> =
            HashMap::new();
        let mut trait_defaults: HashMap<(&'a str, &'a str), Result<&'a LazyGraph, ()>> =
            HashMap::new();
        let mut free_functions: HashMap<&'a str, Result<&'a LazyGraph, ()>> = HashMap::new();
        for f in &program.functions {
            if let Some(owner) = f.self_ty_root.as_deref() {
                Self::insert_or_mark_ambiguous(
                    &mut impl_methods,
                    owner,
                    f.name.as_str(),
                    f.lazy_graph(),
                );
                // Also index by the bare leaf for callers that pass an
                // unqualified owner (e.g. top-level `impl Drop for
                // PyFrame` reached through `for_type`).  Bare leaf is the
                // last "::"-separated segment; identical to qualified
                // when self_ty_root has no module prefix.
                let leaf = owner.rsplit("::").next().unwrap_or(owner);
                if leaf != owner {
                    Self::insert_or_mark_ambiguous(
                        &mut impl_methods,
                        leaf,
                        f.name.as_str(),
                        f.lazy_graph(),
                    );
                }
            } else if let Some(tr) = f.trait_root.as_deref() {
                // Mark bare-leaf trait-name collisions ambiguous, mirroring
                // the impl_methods / free_functions tables, so two distinct
                // traits with a same-named default method do not last-win.
                Self::insert_or_mark_ambiguous(
                    &mut trait_defaults,
                    tr,
                    f.name.as_str(),
                    f.lazy_graph(),
                );
            } else {
                // Free function: index by bare name so the
                // opcode-dispatch extractor can resolve
                // `execute_opcode_step` and each `execute_<op>` handler.
                Self::insert_free_or_mark_ambiguous(
                    &mut free_functions,
                    f.name.as_str(),
                    f.lazy_graph(),
                );
            }
        }
        Self {
            impl_methods,
            trait_defaults,
            free_functions,
        }
    }

    fn insert_or_mark_ambiguous(
        map: &mut HashMap<(&'a str, &'a str), Result<&'a LazyGraph, ()>>,
        owner: &'a str,
        name: &'a str,
        graph: &'a LazyGraph,
    ) {
        use std::collections::hash_map::Entry;
        match map.entry((owner, name)) {
            Entry::Vacant(v) => {
                v.insert(Ok(graph));
            }
            Entry::Occupied(mut o) => {
                let existing = *o.get();
                if let Ok(g0) = existing {
                    // Same funcobj handle is fine (same entry
                    // visited via dual-key insert); only mark ambiguous
                    // when the pointer differs.
                    if !g0.ptr_eq(graph) {
                        let _ = o.insert(Err(()));
                    }
                }
                // already Err(()): stays ambiguous.
            }
        }
    }

    fn insert_free_or_mark_ambiguous(
        map: &mut HashMap<&'a str, Result<&'a LazyGraph, ()>>,
        name: &'a str,
        graph: &'a LazyGraph,
    ) {
        use std::collections::hash_map::Entry;
        match map.entry(name) {
            Entry::Vacant(v) => {
                v.insert(Ok(graph));
            }
            Entry::Occupied(mut o) => {
                if let Ok(g0) = *o.get()
                    && !g0.ptr_eq(graph)
                {
                    let _ = o.insert(Err(()));
                }
                // already Err(()): stays ambiguous.
            }
        }
    }

    /// Returns the MIR graph for a free function (no impl owner, no
    /// trait root) by bare name.  Returns None when the name does not
    /// resolve to a unique graph (no entry, or two modules share the
    /// bare name).
    pub fn lookup_free(&self, name: &str) -> Option<&'a LazyGraph> {
        self.free_functions.get(name).copied()?.ok()
    }

    /// Returns the MIR graph for an inherent or trait-impl method.
    /// Returns None when the (owner, name) tuple does not resolve to
    /// a unique graph (either no entry or ambiguous bare-leaf).
    pub fn lookup_impl_method(&self, impl_type: &str, name: &str) -> Option<&'a LazyGraph> {
        self.impl_methods.get(&(impl_type, name)).copied()?.ok()
    }

    /// Returns the MIR graph for a trait-default body.  Returns None
    /// when the (trait_root, name) tuple does not resolve to a unique
    /// graph (no entry or ambiguous bare-leaf trait name).
    pub fn lookup_trait_default(&self, trait_root: &str, name: &str) -> Option<&'a LazyGraph> {
        self.trait_defaults.get(&(trait_root, name)).copied()?.ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::FunctionGraph;

    #[test]
    fn list_family_bare_vec_spelling_rewrites_qualified_templates() {
        assert_eq!(list_family_bare_vec_spelling("Vec<u8>"), None);
        assert_eq!(list_family_bare_vec_spelling("Vec"), None);
        assert_eq!(
            list_family_bare_vec_spelling("vec::Vec<u8>").as_deref(),
            Some("Vec<u8>")
        );
        assert_eq!(
            list_family_bare_vec_spelling("alloc::vec::Vec<u8>").as_deref(),
            Some("Vec<u8>")
        );
        assert_eq!(
            list_family_bare_vec_spelling("&vec::Vec<u8>").as_deref(),
            Some("&Vec<u8>")
        );
        assert_eq!(
            list_family_bare_vec_spelling("&mut alloc::vec::Vec<u8>").as_deref(),
            Some("&mut Vec<u8>")
        );
        assert_eq!(
            list_family_bare_vec_spelling("vec::Vec").as_deref(),
            Some("Vec")
        );
        assert_eq!(
            list_family_bare_vec_spelling("rlist::TypedItemsBlock"),
            None
        );
    }

    #[test]
    fn transparent_scalar_kind_resolves_unique_leaf_and_refuses_collision() {
        let mut reg = StructFieldRegistry::default();
        reg.transparent_scalar_kinds.insert(
            "eval::ScalarWrapper".to_string(),
            crate::model::ValueType::Unsigned,
        );
        reg.transparent_scalar_kinds.insert(
            "pyre_interpreter::eval::ScalarWrapper".to_string(),
            crate::model::ValueType::Unsigned,
        );
        assert_eq!(
            reg.transparent_scalar_kind("&ScalarWrapper"),
            Some(crate::model::ValueType::Unsigned)
        );
        assert_eq!(
            reg.transparent_scalar_kind("ScalarWrapper"),
            Some(crate::model::ValueType::Unsigned)
        );
        reg.transparent_scalar_kinds.insert(
            "crate_a::InternalBitFlags".to_string(),
            crate::model::ValueType::Unsigned,
        );
        reg.transparent_scalar_kinds.insert(
            "crate_b::InternalBitFlags".to_string(),
            crate::model::ValueType::Int,
        );
        assert_eq!(reg.transparent_scalar_kind("InternalBitFlags"), None);
    }

    #[test]
    fn transparent_inner_field_resolves_unique_leaf_and_refuses_collision() {
        let mut reg = StructFieldRegistry::default();
        reg.note_transparent_inner(
            "identitydict::TransparentKey".to_string(),
            "*mut pyobject::PyObject".to_string(),
        );
        reg.note_transparent_inner(
            "pyre_object::identitydict::TransparentKey".to_string(),
            "*mut pyobject::PyObject".to_string(),
        );
        assert_eq!(
            reg.transparent_inner_field("TransparentKey").as_deref(),
            Some("*mut pyobject::PyObject")
        );
        assert_eq!(
            reg.transparent_inner_field("identitydict::TransparentKey")
                .as_deref(),
            Some("*mut pyobject::PyObject")
        );
        reg.note_transparent_inner(
            "crate_a::PackedKey".to_string(),
            "*mut pyobject::PyObject".to_string(),
        );
        reg.note_transparent_inner("crate_b::PackedKey".to_string(), "i64".to_string());
        assert_eq!(reg.transparent_inner_field("PackedKey"), None);

        // Cache invalidates when a colliding suffix is inserted after a warm lookup.
        reg.note_transparent_inner(
            "crate_a::SingleKey".to_string(),
            "*mut pyobject::PyObject".to_string(),
        );
        assert_eq!(
            reg.transparent_inner_field("SingleKey").as_deref(),
            Some("*mut pyobject::PyObject")
        );
        reg.note_transparent_inner("crate_b::SingleKey".to_string(), "i64".to_string());
        assert_eq!(reg.transparent_inner_field("SingleKey"), None);
    }

    #[test]
    fn owner_in_foreign_body_crate_checks_roots_and_strips_generic_args() {
        let mut reg = StructFieldRegistry::default();
        assert!(!reg.owner_in_foreign_body_crate("foreign_crate::sub::Widget"));
        reg.foreign_body_roots.push("foreign_crate".to_string());
        reg.fields.insert(
            "foreign_crate::sub::Widget<i64>".to_string(),
            vec![("x".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "local_crate::sub::LocalOnly<i64>".to_string(),
            vec![("y".to_string(), "i64".to_string())],
        );
        assert!(reg.owner_in_foreign_body_crate("foreign_crate::sub::Widget"));
        assert!(reg.owner_in_foreign_body_crate("sub::Widget"));
        assert!(!reg.owner_in_foreign_body_crate("sub::LocalOnly"));

        // Index invalidates when foreign_body_roots or fields changes after a warm lookup.
        assert!(!reg.owner_in_foreign_body_crate("sub::AddedLater"));
        reg.fields.insert(
            "foreign_crate::sub::AddedLater<u8>".to_string(),
            vec![("z".to_string(), "u8".to_string())],
        );
        assert!(reg.owner_in_foreign_body_crate("sub::AddedLater"));
        reg.note_foreign_body_crate_root("local_crate");
        assert!(reg.owner_in_foreign_body_crate("sub::LocalOnly"));
    }

    #[test]
    fn transparent_lookup_handles_generic_keys_and_misses() {
        let mut reg = StructFieldRegistry::default();
        assert_eq!(reg.transparent_inner_field("Missing"), None);
        assert_eq!(reg.transparent_scalar_kind("Missing"), None);
        reg.note_transparent_inner("mod_a::GenWrap<i64>".to_string(), "*mut u8".to_string());
        reg.transparent_scalar_kinds.insert(
            "mod_a::ScalarGen<i64>".to_string(),
            crate::model::ValueType::Unsigned,
        );
        assert_eq!(
            reg.transparent_inner_field("mod_a::GenWrap<i64>")
                .as_deref(),
            Some("*mut u8")
        );
        assert_eq!(
            reg.transparent_scalar_kind("mod_a::ScalarGen<i64>"),
            Some(crate::model::ValueType::Unsigned)
        );
        assert_eq!(reg.transparent_inner_field("mod_a::Unrelated"), None);
        assert_eq!(reg.transparent_scalar_kind("mod_a::Unrelated"), None);
    }

    #[test]
    fn transparent_lookup_invalidates_on_same_len_mutations() {
        let mut reg = StructFieldRegistry::default();
        // Scalar: in-place replacement (same len).
        reg.transparent_scalar_kinds
            .insert("m::Word".to_string(), crate::model::ValueType::Unsigned);
        assert_eq!(
            reg.transparent_scalar_kind("m::Word"),
            Some(crate::model::ValueType::Unsigned)
        );
        reg.transparent_scalar_kinds
            .insert("m::Word".to_string(), crate::model::ValueType::Int);
        assert_eq!(
            reg.transparent_scalar_kind("m::Word"),
            Some(crate::model::ValueType::Int)
        );
        // Scalar: remove + insert restoring len.
        reg.transparent_scalar_kinds.remove("m::Word");
        reg.transparent_scalar_kinds
            .insert("m::Other".to_string(), crate::model::ValueType::Unsigned);
        assert_eq!(reg.transparent_scalar_kind("m::Word"), None);
        assert_eq!(
            reg.transparent_scalar_kind("m::Other"),
            Some(crate::model::ValueType::Unsigned)
        );

        // Inner: in-place replacement (same len).
        reg.transparent_inners
            .insert("m::Wrap".to_string(), "*mut u8".to_string());
        assert_eq!(
            reg.transparent_inner_field("m::Wrap").as_deref(),
            Some("*mut u8")
        );
        reg.transparent_inners
            .insert("m::Wrap".to_string(), "i64".to_string());
        assert_eq!(
            reg.transparent_inner_field("m::Wrap").as_deref(),
            Some("i64")
        );
        // Inner: remove + insert restoring len.
        reg.transparent_inners.remove("m::Wrap");
        reg.transparent_inners
            .insert("m::OtherWrap".to_string(), "*mut u8".to_string());
        assert_eq!(reg.transparent_inner_field("m::Wrap"), None);
        assert_eq!(
            reg.transparent_inner_field("m::OtherWrap").as_deref(),
            Some("*mut u8")
        );
    }

    /// `remove` then `insert` of a different key restores `len`. The suffix
    /// lookup has to observe the new row.
    #[test]
    fn named_adt_instantiation_does_not_split_and_scalar_does() {
        assert_eq!(
            instantiation_type_args("bytecode::CodeObject<ConstantData>"),
            ["ConstantData"]
        );
        assert_eq!(
            instantiation_type_args("ops::range::RangeInclusive<u8>"),
            ["u8"]
        );
        assert!(!instantiation_has_scalar_layout_arg(
            "bytecode::CodeObject<ConstantData>"
        ));
        assert!(instantiation_has_scalar_layout_arg(
            "ops::range::RangeInclusive<u8>"
        ));
        assert!(type_arg_is_scalar_layout("i64"));
        assert!(!type_arg_is_scalar_layout("ConstantData"));
        assert_eq!(
            instantiation_type_args("option::Option<fn(*mut u8) -> Result<*mut u8,E>>::Some"),
            ["fn(*mut u8) -> Result<*mut u8,E>"]
        );
        // `>` of `->` is not a generic closer (`descr.rs` `generic_args_span`).
        assert_eq!(
            instantiation_type_args(
                "ops::control_flow::ControlFlow<Option<Never>,fn(u32,usize) -> *mut T>"
            ),
            ["Option<Never>", "fn(u32,usize) -> *mut T"]
        );
        assert!(!instantiation_has_scalar_layout_arg(
            "ops::control_flow::ControlFlow<Option<Never>,fn(u32,usize) -> *mut T>"
        ));
    }

    #[test]
    fn field_path_index_rebuilds_after_same_len_key_replacement() {
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "a::Foo".to_string(),
            vec![("x".to_string(), "i64".to_string())],
        );
        assert_eq!(reg.field_type("Foo", "x"), Some("i64"));
        reg.fields.remove("a::Foo");
        reg.fields.insert(
            "b::Foo".to_string(),
            vec![("x".to_string(), "u8".to_string())],
        );
        assert_eq!(reg.field_type("Foo", "x"), Some("u8"));
    }

    #[test]
    fn unique_suffix_owner_cache_memoizes_and_invalidates_on_origin_change() {
        let _origins = crate::test_support::register_struct_origins_serialized(HashMap::from([(
            "OriginCacheProbe".to_string(),
            "alpha".to_string(),
        )]));
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "OriginCacheProbe".to_string(),
            vec![("v".to_string(), "i64".to_string())],
        );
        assert_eq!(
            reg.unique_suffix_owner_key("crate_a::alpha::OriginCacheProbe"),
            Some("OriginCacheProbe")
        );
        assert_eq!(
            reg.unique_suffix_owner_key("crate_b::beta::OriginCacheProbe"),
            None
        );
        {
            let index = reg.field_path_index.borrow();
            let cache = index
                .as_ref()
                .expect("path index built")
                .unique_suffix_cache
                .borrow();
            assert_eq!(cache.len(), 2);
            assert_eq!(
                cache
                    .get("crate_a::alpha::OriginCacheProbe")
                    .and_then(|v| v.as_deref()),
                Some("OriginCacheProbe")
            );
            assert_eq!(cache.get("crate_b::beta::OriginCacheProbe"), Some(&None));
        }
        // Replacing struct origins bumps the generation and invalidates the cache.
        let _updated = majit_ir::descr::replace_struct_origins(HashMap::from([(
            "OriginCacheProbe".to_string(),
            "beta".to_string(),
        )]));
        assert_eq!(
            reg.unique_suffix_owner_key("crate_a::alpha::OriginCacheProbe"),
            None
        );
        assert_eq!(
            reg.unique_suffix_owner_key("crate_b::beta::OriginCacheProbe"),
            Some("OriginCacheProbe")
        );
    }

    /// Dual-publish keys are the full path, the crate-stripped path, and
    /// the leaf; `lookup_fields` resolves all three. A missing owner has
    /// no row, so lowering keeps `__pos_N`.
    #[test]
    fn field_name_at_uses_registry_key_convention() {
        let mut reg = StructFieldRegistry::default();
        let rows = vec![("kind".to_string(), "i32".to_string())];
        reg.fields
            .insert("pyre_interpreter::error::PyError".to_string(), rows.clone());
        reg.fields
            .insert("error::PyError".to_string(), rows.clone());
        reg.fields.insert("PyError".to_string(), rows);
        assert_eq!(
            reg.field_name_at("pyre_interpreter::error::PyError", 0),
            Some("kind")
        );
        assert_eq!(reg.field_name_at("error::PyError", 0), Some("kind"));
        assert_eq!(reg.field_name_at("PyError", 0), Some("kind"));
        let mut stripped_only = StructFieldRegistry::default();
        stripped_only.fields.insert(
            "error::PyError".to_string(),
            vec![("kind".to_string(), "i32".to_string())],
        );
        assert_eq!(
            stripped_only.field_name_at("pyre_interpreter::error::PyError", 0),
            Some("kind")
        );
        assert_eq!(reg.field_name_at("UnknownOwner", 0), None);
        assert_eq!(reg.field_name_at("PyError", 1), None);
    }

    /// Crate-stripped intern vs crate-prefixed harvest plus the bare leaf
    /// alias: unique-suffix lookup already resolves the crate-prefixed harvest,
    /// and `intern_field_rows` still finds the longer key.
    #[test]
    fn intern_field_rows_prefers_crate_prefixed_over_bare_leaf() {
        let mut reg = StructFieldRegistry::default();
        let rows = vec![("owner".to_string(), "i64".to_string())];
        reg.fields.insert(
            "pyre_object::celldict::ModuleDictStrategy".to_string(),
            rows.clone(),
        );
        reg.fields.insert("ModuleDictStrategy".to_string(), rows);
        // A bare leaf alias does not compete with a qualified owner, so the
        // unique-suffix lookup already resolves the crate-prefixed harvest.
        assert_eq!(
            reg.field_rows("celldict::ModuleDictStrategy")
                .map(|rows| rows[0].name.as_str()),
            Some("owner")
        );
        let interned = reg
            .intern_field_rows("celldict::ModuleDictStrategy")
            .expect("crate-prefixed harvest of the crate-stripped intern spelling");
        assert_eq!(interned[0].name, "owner");
        assert!(reg.struct_root_rows_known("celldict::ModuleDictStrategy"));
        reg.fields.insert(
            "Foo".to_string(),
            vec![("x".to_string(), "i64".to_string())],
        );
        assert!(
            !reg.struct_root_rows_known("Foo<i64>"),
            "nonsplit template rows must not intern a suffixed local struct"
        );
    }

    /// A unique instantiation's class identity answers its resolved rows
    /// for every alias of that one class; a template without one stays unresolved.
    #[test]
    fn intern_field_rows_of_a_unique_instantiation_are_its_resolved_rows() {
        let mut reg = StructFieldRegistry::default();
        let template_rows = vec![("__pos_0".to_string(), "Box<[??TypeVar#0]>".to_string())];
        reg.fields
            .insert("Names".to_string(), template_rows.clone());
        reg.fields
            .insert("bytecode::Names".to_string(), template_rows);
        reg.fields.insert(
            "bytecode::Names<String>".to_string(),
            vec![("__pos_0".to_string(), "Box<[String]>".to_string())],
        );
        let identity = ClassIdentity::new(
            majit_ir::descr::StructId::from_canonical("bytecode::Names"),
            "bytecode::Names<String>",
            LayoutKind::default(),
        );
        for name in ["Names", "bytecode::Names", "bytecode::Names<String>"] {
            reg.class_identity
                .insert(name.to_string(), Some(identity.clone()));
        }
        for name in ["Names", "bytecode::Names", "bytecode::Names<String>"] {
            let rows = reg
                .intern_field_rows(name)
                .expect("unique instantiation rows");
            assert_eq!(rows[0].ty, "Box<[String]>");
        }
        reg.fields.insert(
            "m::Pair".to_string(),
            vec![("item".to_string(), "??TypeVar#0".to_string())],
        );
        reg.class_identity.insert(
            "m::Pair".to_string(),
            Some(ClassIdentity::new(
                majit_ir::descr::StructId::from_canonical("m::Pair"),
                "m::Pair",
                LayoutKind::default(),
            )),
        );
        assert_eq!(
            reg.intern_field_rows("m::Pair")
                .map(|rows| rows[0].ty.as_str()),
            Some("??TypeVar#0")
        );
    }

    /// A struct whose template field names the split entry family with
    /// its own type variables is one class per instantiation
    /// (`get_ll_dict`, `bookkeeper.py` `getuniqueclassdef`). A local
    /// generic without that field stays unknown when suffixed.
    #[test]
    fn entry_family_holder_suffixed_root_is_known() {
        let mut reg = StructFieldRegistry::default();
        let gc_rows = vec![(
            "items".to_string(),
            "[rordereddict_entries::Entry<??TypeVar#0,??TypeVar#1>;0]".to_string(),
        )];
        // Row head is one registered identity (`Bookkeeper.getdesc`).
        // The bare leaf qualifies only with that key and one
        // `class_identity` spelling of the family.
        reg.fields.insert(
            "pyre_object::rordereddict_entries::GcEntries".to_string(),
            gc_rows.clone(),
        );
        reg.fields.insert("GcEntries".to_string(), gc_rows);
        reg.class_identity.insert(
            "GcEntries".to_string(),
            Some(ClassIdentity {
                id: majit_ir::descr::StructId::from_canonical("rordereddict_entries::GcEntries"),
                spelling: "rordereddict_entries::GcEntries".to_string(),
                layout_kind: crate::front::semantic::LayoutKind::ObjectHeaded,
            }),
        );
        reg.fields.insert(
            "fixture::QualTable".to_string(),
            vec![(
                "entries".to_string(),
                "*mut pyre_object::rordereddict_entries::GcEntries<??TypeVar#0,??TypeVar#1>"
                    .to_string(),
            )],
        );
        assert!(
            reg.struct_root_rows_known("fixture::QualTable<u64,i64>"),
            "a qualified entry-family field splits the holder"
        );
        reg.fields.insert(
            "pyre_object::rordereddict_entries::Entry".to_string(),
            vec![
                ("key".to_string(), "??TypeVar#0".to_string()),
                ("value".to_string(), "??TypeVar#1".to_string()),
            ],
        );
        reg.fields.insert(
            "fixture::LeafTable".to_string(),
            vec![(
                "entries".to_string(),
                "*mut GcEntries<??TypeVar#0,??TypeVar#1>".to_string(),
            )],
        );
        assert!(reg.struct_root_rows_known("fixture::LeafTable<u64,i64>"));
        for (owner, ty) in [
            (
                "fixture::BoxTable",
                "Box<pyre_object::rordereddict_entries::GcEntries<??TypeVar#0,??TypeVar#1>>",
            ),
            (
                "fixture::NonNullTable",
                "core::ptr::non_null::NonNull<GcEntries<??TypeVar#0,??TypeVar#1>>",
            ),
            (
                "fixture::RefTable",
                "&mut GcEntries<??TypeVar#0,??TypeVar#1>",
            ),
            ("fixture::ValueTable", "GcEntries<??TypeVar#0,??TypeVar#1>"),
        ] {
            reg.fields.insert(
                owner.to_string(),
                vec![("entries".to_string(), ty.to_string())],
            );
            assert!(
                reg.struct_root_rows_known(&format!("{owner}<u64,i64>")),
                "{owner} must be known"
            );
        }
        assert!(
            !reg.struct_root_rows_known("pyre_object::rordereddict_entries::GcEntries<u64,i64>"),
            "an array of the entry family is not a holder field"
        );
        assert!(reg.struct_root_rows_known("pyre_object::rordereddict_entries::Entry<u64,i64>"));
        reg.fields.insert(
            "Foo".to_string(),
            vec![("x".to_string(), "??TypeVar#0".to_string())],
        );
        assert!(!reg.struct_root_rows_known("Foo<i64>"));
        reg.fields.insert(
            "fixture::Fixed".to_string(),
            vec![("entries".to_string(), "*mut GcEntries<u64,i64>".to_string())],
        );
        assert!(!reg.struct_root_rows_known("fixture::Fixed<u64,i64>"));
        reg.fields.insert(
            "fixture::ArrayTable".to_string(),
            vec![(
                "entries".to_string(),
                "[GcEntries<??TypeVar#0,??TypeVar#1>;0]".to_string(),
            )],
        );
        assert!(!reg.struct_root_rows_known("fixture::ArrayTable<u64,i64>"));
        reg.fields.insert(
            "fixture::PtrArrayTable".to_string(),
            vec![(
                "entries".to_string(),
                "*mut [GcEntries<??TypeVar#0,??TypeVar#1>;0]".to_string(),
            )],
        );
        assert!(!reg.struct_root_rows_known("fixture::PtrArrayTable<u64,i64>"));

        let mut other = StructFieldRegistry::default();
        other.fields.insert(
            "counter::Entry".to_string(),
            vec![("n".to_string(), "i64".to_string())],
        );
        other.fields.insert(
            "fixture::Bucket".to_string(),
            vec![("slot".to_string(), "*mut Entry<??TypeVar#0>".to_string())],
        );
        assert!(
            !other.struct_root_rows_known("fixture::Bucket<i64>"),
            "a leaf that only shares the entry family's last segment is not that family"
        );
        assert!(!other.struct_root_rows_known("counter::Entry<i64>"));
    }

    /// `Bookkeeper.getdesc`: a row head is one registered class, not every
    /// key that shares its last segment. `other::GcEntries` is not the
    /// entry family when `rordereddict_entries::GcEntries` is also
    /// registered. A bare `GcEntries` whose key was withdrawn is not either.
    #[test]
    fn entry_family_row_head_is_one_registered_identity() {
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "other::GcEntries".to_string(),
            vec![("n".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "rordereddict_entries::GcEntries".to_string(),
            vec![(
                "items".to_string(),
                "[rordereddict_entries::Entry<??TypeVar#0,??TypeVar#1>;0]".to_string(),
            )],
        );
        reg.fields.insert(
            "fixture::OtherHolder".to_string(),
            vec![(
                "entries".to_string(),
                "*mut other::GcEntries<??TypeVar#0>".to_string(),
            )],
        );
        reg.fields.insert(
            "fixture::FamilyHolder".to_string(),
            vec![(
                "entries".to_string(),
                "*mut rordereddict_entries::GcEntries<??TypeVar#0,??TypeVar#1>".to_string(),
            )],
        );
        reg.fields.insert(
            "fixture::BareHolder".to_string(),
            vec![(
                "entries".to_string(),
                "GcEntries<??TypeVar#0,??TypeVar#1>".to_string(),
            )],
        );
        assert!(
            !reg.struct_root_rows_known("fixture::OtherHolder<i64>"),
            "a qualified non-family head does not split its holder"
        );
        assert!(
            reg.struct_root_rows_known("fixture::FamilyHolder<u64,i64>"),
            "the registered family path splits its holder"
        );
        assert!(
            !reg.struct_root_rows_known("fixture::BareHolder<u64,i64>"),
            "an ambiguous bare head with the bare key withdrawn does not qualify"
        );
        assert!(!reg.template_holds_split_entry_family("fixture::OtherHolder"));
        assert!(reg.template_holds_split_entry_family("fixture::FamilyHolder"));
        assert!(!reg.template_holds_split_entry_family("fixture::BareHolder"));
    }

    #[test]
    fn qualified_field_owner_does_not_bind_an_unrelated_same_leaf() {
        let _origins = crate::test_support::register_struct_origins_serialized(HashMap::from([(
            "Layout".to_string(),
            "typeobject".to_string(),
        )]));
        let mut reg = StructFieldRegistry::default();
        let fields = vec![("typedef".to_string(), "usize".to_string())];
        reg.fields
            .insert("typeobject::Layout".to_string(), fields.clone());
        reg.fields.insert("Layout".to_string(), fields);
        assert_eq!(reg.field_type("alloc::layout::Layout", "typedef"), None);
        assert_eq!(
            reg.field_type("pyre_object::typeobject::Layout", "typedef"),
            Some("usize")
        );
    }

    fn free_fn(name: &str) -> SemanticFunction {
        SemanticFunction {
            name: name.into(),
            graph: crate::model::LazyGraph::built(FunctionGraph::new(name)),
            return_type: None,
            return_class_root: None,
            return_can_be_none: false,
            self_ty_root: None,
            trait_impl_id: None,
            trait_impl_identity: None,
            fun_decl_id: None,
            funcobj_identity: None,
            call_segments: Vec::new(),
            harvest_segments: Vec::new(),
            harvest_aliases: Vec::new(),
            module_path: String::new(),
            hints: Vec::new(),
            trait_root: None,
            trait_qualified: None,
            returns_objectptr: false,
        }
    }

    fn impl_method(owner: &str, name: &str) -> SemanticFunction {
        SemanticFunction {
            self_ty_root: Some(owner.into()),
            ..free_fn(name)
        }
    }

    fn program(functions: Vec<SemanticFunction>) -> SemanticProgram {
        SemanticProgram {
            functions,
            ..Default::default()
        }
    }

    #[test]
    fn lookup_free_resolves_unique_free_function() {
        let prog = program(vec![
            free_fn("execute_opcode_step"),
            free_fn("execute_pop_top"),
            impl_method("PyFrame", "push"),
        ]);
        let lookup = MirGraphLookup::from_program(&prog);
        assert!(lookup.lookup_free("execute_opcode_step").is_some());
        assert!(lookup.lookup_free("execute_pop_top").is_some());
        // An impl method is not a free function.
        assert!(lookup.lookup_free("push").is_none());
        // An unknown name resolves to nothing.
        assert!(lookup.lookup_free("execute_nope").is_none());
    }

    #[test]
    fn lookup_free_returns_none_on_ambiguous_bare_name() {
        // Two free functions sharing a bare name (e.g. the same helper
        // name in two modules) must not bind either graph.
        let prog = program(vec![free_fn("helper"), free_fn("helper")]);
        let lookup = MirGraphLookup::from_program(&prog);
        assert!(lookup.lookup_free("helper").is_none());
    }

    /// finding 2a: the enum variant-ctor discrimination probes the
    /// qualified enum-base spelling before the bare leaf, so a ctor of an
    /// enum whose leaf collides across modules — where the bare alias was
    /// withdrawn and `lookup_fields`'s suffix shim is ambiguous — still
    /// classifies as a variant ctor instead of misrouting to the
    /// struct-ctor branch.
    #[test]
    fn enum_variant_ctor_discriminates_via_qualified_spelling_after_leaf_collision() {
        // Two distinct enums share the leaf `E`.  `harden_duplicate_leaf_
        // metadata` withdrew the bare `E` alias on the collision; both
        // qualified spellings — the full `name_path`s — survive.
        let mut reg = StructFieldRegistry::default();
        let disc = vec![("__discriminant".to_string(), "i64".to_string())];
        reg.fields.insert("crate::m1::E".to_string(), disc.clone());
        reg.fields.insert("crate::m2::E".to_string(), disc);

        // The bare `E` misses: no exact key, and the suffix shim is
        // ambiguous across the two qualified spellings.
        assert!(
            !reg.is_enum_base("E"),
            "ambiguous bare leaf does not resolve to an enum base"
        );
        // Each qualified spelling resolves exactly.
        assert!(reg.is_enum_base("crate::m1::E"));
        assert!(reg.is_enum_base("crate::m2::E"));

        // The discrimination the variant ctor performs for `m1::E::V`:
        // probe the qualified `owner_path.join("::")` first, then the bare
        // tail.  The qualified probe routes correctly where the bare-only
        // probe (prior behaviour) would misroute to the struct-ctor branch.
        let owner_path = ["crate".to_string(), "m1".to_string(), "E".to_string()];
        let owner_tail = owner_path.last();
        let owner_qual = owner_path.join("::");
        assert!(
            reg.is_enum_base(&owner_qual) || owner_tail.is_some_and(|t| reg.is_enum_base(t)),
            "qualified probe routes the ctor to the variant path"
        );
        assert!(
            !owner_tail.is_some_and(|t| reg.is_enum_base(t)),
            "bare-tail-only probe misses under collision"
        );
    }

    #[test]
    fn enum_base_method_collides_with_variant_payload_field() {
        let mut reg = StructFieldRegistry::default();
        let base = vec![("__discriminant".to_string(), "i64".to_string())];
        let variant = vec![("w_obj".to_string(), "PyObjectRef".to_string())];
        reg.fields
            .insert("buffer::Buffer".to_string(), base.clone());
        reg.fields.insert("Buffer".to_string(), base);
        reg.fields
            .insert("buffer::Buffer::Array".to_string(), variant.clone());
        reg.fields.insert("Buffer::Array".to_string(), variant);

        assert!(reg.owner_or_variant_has_field("buffer::Buffer", "w_obj"));
        assert!(reg.owner_or_variant_has_field("Buffer", "w_obj"));
        assert_eq!(
            reg.owner_or_variant_field_type("buffer::Buffer", "w_obj"),
            Some("PyObjectRef")
        );
        assert_eq!(
            reg.owner_or_variant_field_type("Buffer", "w_obj"),
            Some("PyObjectRef")
        );
        assert!(!reg.owner_or_variant_has_field("buffer::Buffer", "readonly"));
        assert!(
            reg.owner_or_variant_field_type("buffer::Buffer", "readonly")
                .is_none()
        );
        assert!(reg.enum_base_has_payload("buffer::Buffer"));
        assert!(reg.enum_base_has_payload("Buffer"));
        reg.fields.insert(
            "plain::Color".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        assert!(!reg.enum_base_has_payload("plain::Color"));
    }

    #[test]
    fn enum_base_variant_field_type_is_harvested_from_variant_keys() {
        let mut reg = StructFieldRegistry::default();
        let disc = vec![("__discriminant".to_string(), "i64".to_string())];
        let payload = vec![("payload".to_string(), "*const Kind".to_string())];
        reg.fields.insert("shape::Kind".to_string(), disc.clone());
        reg.fields.insert("Kind".to_string(), disc);
        for key in [
            "shape::Kind::Circle",
            "Kind::Circle",
            "shape::Kind::Square",
            "Kind::Square",
        ] {
            reg.fields.insert(key.to_string(), payload.clone());
        }
        assert_eq!(
            reg.owner_or_variant_field_type("shape::Kind", "payload"),
            Some("*const Kind")
        );
        assert_eq!(
            reg.owner_or_variant_field_type("Kind", "payload"),
            Some("*const Kind")
        );
        assert!(reg.owner_or_variant_field_type("Kind", "no_such").is_none());
    }

    #[test]
    fn suffix_index_follows_remove_then_insert_that_restores_len() {
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "a::Foo".to_string(),
            vec![("x".to_string(), "i64".to_string())],
        );
        assert_eq!(reg.field_type("Foo", "x"), Some("i64"));
        reg.remove_field("a::Foo");
        reg.fields.insert(
            "b::Foo".to_string(),
            vec![("x".to_string(), "u8".to_string())],
        );
        assert_eq!(reg.field_type("Foo", "x"), Some("u8"));
        assert_eq!(reg.field_type("Foo", "missing"), None);
    }

    #[test]
    fn field_registry_serialized_shape_is_only_the_field_map() {
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "a::Foo".to_string(),
            vec![("x".to_string(), "i64".to_string())],
        );
        assert_eq!(reg.field_type("Foo", "x"), Some("i64"));
        let json = serde_json::to_value(&reg).expect("registry serializes");
        let keys: Vec<_> = json.as_object().expect("object").keys().cloned().collect();
        assert_eq!(keys, vec!["fields".to_string()]);
        let restored: StructFieldRegistry =
            serde_json::from_value(json).expect("registry deserializes");
        assert_eq!(restored.field_type("Foo", "x"), Some("i64"));
        assert!(restored.owner_or_variant_has_field("a::Foo", "x"));
    }

    #[test]
    fn absorb_semantic_program_merges_foreign_registry_tables() {
        let mut first = SemanticProgram::default();
        first.struct_fields.note_foreign_body_crate_root("core");
        first
            .struct_fields
            .note_foreign_body_callable("core", "num::<Impl>::div_ceil");
        first.struct_fields.fields.insert(
            "core::A".to_string(),
            vec![("x".to_string(), "i64".to_string())],
        );

        let mut second = SemanticProgram::default();
        second.struct_fields.note_foreign_body_crate_root("alloc");
        second
            .struct_fields
            .note_foreign_body_callable("alloc", "vec::<Impl>::push");
        second.struct_fields.fields.insert(
            "alloc::B".to_string(),
            vec![("y".to_string(), "u8".to_string())],
        );

        let mut merged = None;
        let mut seen_function_keys = std::collections::HashSet::new();
        let mut seen_struct_names = std::collections::HashSet::new();
        let mut seen_trait_names = std::collections::HashSet::new();
        let dedup = |f: &SemanticFunction| f.name.clone();
        crate::front::mir::absorb_semantic_program(
            &mut merged,
            first,
            &mut seen_function_keys,
            &mut seen_struct_names,
            &mut seen_trait_names,
            &dedup,
        );
        crate::front::mir::absorb_semantic_program(
            &mut merged,
            second,
            &mut seen_function_keys,
            &mut seen_struct_names,
            &mut seen_trait_names,
            &dedup,
        );
        let acc = merged.expect("merged program");
        assert!(
            acc.struct_fields
                .foreign_body_roots
                .iter()
                .any(|root| root == "core"),
            "first program's foreign_body_roots survive: {:?}",
            acc.struct_fields.foreign_body_roots
        );
        assert!(
            acc.struct_fields
                .foreign_body_roots
                .iter()
                .any(|root| root == "alloc"),
            "second program's foreign_body_roots merge in: {:?}",
            acc.struct_fields.foreign_body_roots
        );
        assert!(
            acc.struct_fields
                .foreign_callables
                .iter()
                .any(|(root, path)| { root == "core" && path == "num::<Impl>::div_ceil" }),
            "first program's foreign_callables survive: {:?}",
            acc.struct_fields.foreign_callables
        );
        assert!(
            acc.struct_fields
                .foreign_callables
                .iter()
                .any(|(root, path)| { root == "alloc" && path == "vec::<Impl>::push" }),
            "second program's foreign_callables merge in: {:?}",
            acc.struct_fields.foreign_callables
        );
        assert!(acc.struct_fields.fields.contains_key("core::A"));
        assert!(acc.struct_fields.fields.contains_key("alloc::B"));
    }

    /// Occupancy harvest of a later artefact is another DISPLAY spelling
    /// of the same funcobj (`Bookkeeper.getdesc`). Identity-dedup keeps
    /// the first copy; the occupancy path must stay reachable.
    #[test]
    fn absorb_keeps_occupancy_harvest_as_alias() {
        let unique_primitive = {
            let mut func = free_fn("saturating_sub");
            func.funcobj_identity = Some("core::num::usize::saturating_sub".into());
            func.harvest_segments = vec!["num".into(), "<Impl>".into(), "saturating_sub".into()];
            func
        };
        let occupancy = {
            let mut func = free_fn("saturating_sub");
            func.funcobj_identity = Some("core::num::usize::saturating_sub".into());
            func.harvest_segments = vec![
                "num".into(),
                "<Impl>".into(),
                "<impl usize>".into(),
                "saturating_sub".into(),
            ];
            func
        };
        let mut first = SemanticProgram::default();
        first.functions.push(unique_primitive);
        let mut second = SemanticProgram::default();
        second.functions.push(occupancy);
        let mut merged = None;
        let mut seen_function_keys = std::collections::HashSet::new();
        let mut seen_struct_names = std::collections::HashSet::new();
        let mut seen_trait_names = std::collections::HashSet::new();
        let dedup = crate::front::mir::semantic_function_dedup_key;
        crate::front::mir::absorb_semantic_program(
            &mut merged,
            first,
            &mut seen_function_keys,
            &mut seen_struct_names,
            &mut seen_trait_names,
            &dedup,
        );
        crate::front::mir::absorb_semantic_program(
            &mut merged,
            second,
            &mut seen_function_keys,
            &mut seen_struct_names,
            &mut seen_trait_names,
            &dedup,
        );
        let acc = merged.expect("merged program");
        assert_eq!(acc.functions.len(), 1);
        let func = &acc.functions[0];
        assert_eq!(func.harvest_segments, ["num", "<Impl>", "saturating_sub"]);
        assert!(
            func.harvest_aliases.iter().any(
                |alias| alias.as_slice() == ["num", "<Impl>", "<impl usize>", "saturating_sub"]
            ),
            "occupancy harvest must land on harvest_aliases: {:?}",
            func.harvest_aliases
        );
    }

    fn absorb_with_semantic_dedup(
        first: SemanticProgram,
        second: SemanticProgram,
    ) -> SemanticProgram {
        let mut merged = None;
        let mut seen_function_keys = std::collections::HashSet::new();
        let mut seen_struct_names = std::collections::HashSet::new();
        let mut seen_trait_names = std::collections::HashSet::new();
        let dedup = crate::front::mir::semantic_function_dedup_key;
        crate::front::mir::absorb_semantic_program(
            &mut merged,
            first,
            &mut seen_function_keys,
            &mut seen_struct_names,
            &mut seen_trait_names,
            &dedup,
        );
        crate::front::mir::absorb_semantic_program(
            &mut merged,
            second,
            &mut seen_function_keys,
            &mut seen_struct_names,
            &mut seen_trait_names,
            &dedup,
        );
        merged.expect("merged program")
    }

    /// `FunctionDesc.cachedgraph` keeps one graph per specialization key.
    /// `f`, `f__spec_A`, and `f__spec_B` share a FunDecl identity
    /// (`Bookkeeper.getdesc`) and must all survive absorb of a later
    /// artefact.
    #[test]
    fn absorb_keeps_distinct_specializations_of_one_funcobj() {
        let identity = "core::num::usize::f";
        let first = {
            let mut func = free_fn("f");
            func.funcobj_identity = Some(identity.into());
            let mut prog = SemanticProgram::default();
            prog.functions.push(func);
            prog
        };
        let second = {
            let mut prog = SemanticProgram::default();
            for name in ["f", "f__spec_A", "f__spec_B"] {
                let mut func = free_fn(name);
                func.funcobj_identity = Some(identity.into());
                prog.functions.push(func);
            }
            prog
        };
        let acc = absorb_with_semantic_dedup(first, second);
        let names: Vec<&str> = acc
            .functions
            .iter()
            .map(|func| func.name.as_str())
            .collect();
        assert_eq!(
            acc.functions.len(),
            3,
            "spec copies of one FunDecl must survive absorb: {names:?}"
        );
        assert!(names.contains(&"f"));
        assert!(names.contains(&"f__spec_A"));
        assert!(names.contains(&"f__spec_B"));
    }

    /// The same spec copy in two artefacts, differing only by harvest
    /// prefix, is one `FunctionDesc.cachedgraph` key. Absorb merges them
    /// and keeps the later harvest on `harvest_aliases`.
    #[test]
    fn absorb_merges_same_spec_copy_with_different_display_prefix() {
        let identity = "core::num::usize::f";
        let first = {
            let mut func = free_fn("num::<Impl>::f__spec_A");
            func.funcobj_identity = Some(identity.into());
            func.harvest_segments = vec!["num".into(), "<Impl>".into(), "f__spec_A".into()];
            let mut prog = SemanticProgram::default();
            prog.functions.push(func);
            prog
        };
        let second = {
            let mut func = free_fn("num::<Impl>::<impl usize>::f__spec_A");
            func.funcobj_identity = Some(identity.into());
            func.harvest_segments = vec![
                "num".into(),
                "<Impl>".into(),
                "<impl usize>".into(),
                "f__spec_A".into(),
            ];
            let mut prog = SemanticProgram::default();
            prog.functions.push(func);
            prog
        };
        let acc = absorb_with_semantic_dedup(first, second);
        assert_eq!(acc.functions.len(), 1);
        let func = &acc.functions[0];
        assert_eq!(
            func.harvest_segments.as_slice(),
            ["num", "<Impl>", "f__spec_A"]
        );
        assert!(
            func.harvest_aliases.iter().any(|alias| {
                alias.as_slice() == ["num", "<Impl>", "<impl usize>", "f__spec_A"]
            }),
            "occupancy harvest of the same spec copy must land on harvest_aliases: {:?}",
            func.harvest_aliases
        );
    }

    /// `specialize.py default_specialize` builds a distinct graph under
    /// the `(AccessDirect, None)` `FunctionDesc.cachedgraph` key. Absorb
    /// keeps that copy beside the Regular graph of the same funcobj.
    #[test]
    fn absorb_keeps_access_direct_copy_distinct() {
        let identity = "core::num::usize::f";
        let first = {
            let mut func = free_fn("f");
            func.funcobj_identity = Some(identity.into());
            let mut prog = SemanticProgram::default();
            prog.functions.push(func);
            prog
        };
        let second = {
            let mut func = free_fn("f");
            func.funcobj_identity = Some(identity.into());
            func.graph_mut().specialization = crate::parse::GraphSpecialization::AccessDirect;
            let mut prog = SemanticProgram::default();
            prog.functions.push(func);
            prog
        };
        let acc = absorb_with_semantic_dedup(first, second);
        assert_eq!(acc.functions.len(), 2);
        let specs: Vec<_> = acc
            .functions
            .iter()
            .map(|func| func.lazy_graph().header().specialization)
            .collect();
        assert!(specs.contains(&crate::parse::GraphSpecialization::Regular));
        assert!(specs.contains(&crate::parse::GraphSpecialization::AccessDirect));
    }

    fn exception_hint(enum_path: &str) -> crate::front::llbc_hints::ExceptionClassHint {
        crate::front::llbc_hints::ExceptionClassHint::new(enum_path, "", vec!["A".to_string()])
    }

    fn absorb_hints(
        first: SemanticProgram,
        second: SemanticProgram,
    ) -> crate::front::semantic::SemanticProgram {
        let mut merged = None;
        let mut seen_function_keys = std::collections::HashSet::new();
        let mut seen_struct_names = std::collections::HashSet::new();
        let mut seen_trait_names = std::collections::HashSet::new();
        let dedup = |func: &SemanticFunction| func.name.clone();
        crate::front::mir::absorb_semantic_program(
            &mut merged,
            first,
            &mut seen_function_keys,
            &mut seen_struct_names,
            &mut seen_trait_names,
            &dedup,
        );
        crate::front::mir::absorb_semantic_program(
            &mut merged,
            second,
            &mut seen_function_keys,
            &mut seen_struct_names,
            &mut seen_trait_names,
            &dedup,
        );
        merged.expect("merged program")
    }

    #[test]
    fn absorb_appends_exception_class_hints() {
        let mut first = SemanticProgram::default();
        first.exception_class_hints.push(exception_hint("synth::E"));
        let mut second = SemanticProgram::default();
        second
            .exception_class_hints
            .push(exception_hint("argument::ArgErr"));
        let acc = absorb_hints(first, second);
        assert_eq!(
            acc.exception_class_hints
                .iter()
                .map(|hint| hint.enum_path.as_str())
                .collect::<Vec<_>>(),
            vec!["synth::E", "argument::ArgErr"]
        );
    }

    #[test]
    #[should_panic(expected = "_exception_class_ E: duplicate hierarchy `E`")]
    fn absorb_duplicate_exception_class_hint_panics() {
        let mut first = SemanticProgram::default();
        first.exception_class_hints.push(exception_hint("E"));
        let mut second = SemanticProgram::default();
        second.exception_class_hints.push(exception_hint("E"));
        let _ = absorb_hints(first, second);
    }
}
