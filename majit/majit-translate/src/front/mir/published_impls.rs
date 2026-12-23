//! Trait impls of one artefact, imported into the artefact that owns the
//! trait.
//!
//! `classdesc.py ClassDesc.lookup` finds an inherited method on the base
//! class, whichever module defined the subclass. A provided trait method is
//! that base-class function: its body is in the crate that declares the
//! trait, and it is specialized per receiver class
//! (`description.py FunctionDesc.cachedgraph`). Charon writes the trait
//! crate's artefact without the impls of the crates that depend on it, so
//! that artefact cannot name such a receiver, nor the overrides the body
//! calls through `self`. [`harvest_published_trait_impls`] collects those
//! impls and [`apply_published_trait_impls`] adds them to the trait's
//! artefact as body-less imports.

use majit_charon_reader::Llbc;
use majit_charon_reader::ullbc::{NameSeg, TraitDecl, TypeDecl};
use serde_json::{Value, json};

use super::gcroot::{
    expand_portable_type, expand_portable_tyref, remap_portable_type_ids, type_decl_identity,
    type_ids_by_identity,
};
use super::lltype::json_ty_adt_def_id;
use super::views::{impl_method_is_inherited_default, inherited_trait_method_name};

/// One impl of a trait another artefact declares. Type nodes are the
/// portable ones of [`super::PublishedStructBody`].
#[derive(Clone, Debug)]
pub struct PublishedTraitImpl {
    trait_path: String,
    self_path: String,
    /// `ItemMeta.name` of `Self`: plain idents.
    self_name: Vec<(String, u64)>,
    /// `impl_trait.generics.types`, `Self` first.
    trait_types: Vec<Value>,
    /// Trait method name and the impl's override. An inherited method is
    /// `None`.
    methods: Vec<(String, Option<PublishedMethod>)>,
}

/// Declaration of one override.
#[derive(Clone, Debug)]
struct PublishedMethod {
    /// The idents before the `Impl` name segment.
    module: Vec<(String, u64)>,
    leaf: (String, u64),
    is_unsafe: bool,
    inputs: Vec<Value>,
    output: Value,
}

/// Impls in `llbc` that inherit a provided method of a trait `llbc` does not
/// declare.
///
/// Only an impl whose whole row can be written in the trait's artefact is
/// published: a local non-generic nominal `Self`, no associated items or
/// supertrait refs, and no generic override.
pub fn harvest_published_trait_impls(llbc: &Llbc) -> Vec<PublishedTraitImpl> {
    let mut out = Vec::new();
    for td in llbc.iter_trait_decls() {
        if td.item_meta.is_local || !td.methods.iter().any(|method| method.default_id.is_some()) {
            continue;
        }
        for (row_index, row) in llbc.trait_impl_rows_of(td.def_id) {
            out.extend(published_trait_impl(llbc, td, row_index, row));
        }
    }
    out
}

fn published_trait_impl(
    llbc: &Llbc,
    td: &TraitDecl,
    row_index: usize,
    row: &Value,
) -> Option<PublishedTraitImpl> {
    let generics = row.pointer("/impl_trait/generics")?;
    let types = generics.get("types")?.as_array()?;
    let self_decl = llbc.type_by_id(json_ty_adt_def_id(llbc, types.first()?)?)?;
    if !self_decl.item_meta.is_local || type_decl_is_generic(self_decl) {
        return None;
    }
    let is_empty = |list: Option<&Value>| {
        list.and_then(Value::as_array)
            .is_none_or(|items| items.is_empty())
    };
    if td.has_consts
        || td.has_types
        || !is_empty(generics.get("const_generics"))
        || !is_empty(generics.get("trait_refs"))
        || !is_empty(row.get("implied_trait_refs"))
        || llbc.trait_impl_generics(row_index).is_some_and(|lens| {
            lens.types_len.unwrap_or(0) != 0 || lens.const_generics_len.unwrap_or(0) != 0
        })
    {
        return None;
    }
    let rows = llbc.trait_impl_methods(row_index);
    let mut methods = Vec::with_capacity(td.methods.len());
    let mut inherits = false;
    for i in 0..td.methods.len() {
        let name = inherited_trait_method_name(llbc, td, i)?;
        let inherited = impl_method_is_inherited_default(llbc, td, rows, i, &name);
        inherits |= inherited;
        let overridden = if inherited {
            None
        } else {
            Some(published_method(
                llbc,
                crate::front::clause_spec::impl_method_fn_id(llbc, row_index as u64, i as u64)?,
            )?)
        };
        methods.push((name, overridden));
    }
    inherits.then_some(())?;
    Some(PublishedTraitImpl {
        trait_path: td.item_meta.name_path(),
        self_path: self_decl.item_meta.name_path(),
        self_name: plain_idents(&self_decl.item_meta.name)?,
        trait_types: types
            .iter()
            .map(|ty| expand_portable_type(llbc, ty, 0))
            .collect(),
        methods,
    })
}

fn published_method(llbc: &Llbc, fn_id: u64) -> Option<PublishedMethod> {
    let fd = llbc.fn_by_id(fn_id)?;
    if crate::front::clause_spec::decl_is_generic(fd) {
        return None;
    }
    let [module @ .., impl_seg, NameSeg::Ident { ident: leaf }] = fd.item_meta.name.as_slice()
    else {
        return None;
    };
    impl_seg.impl_trait_id()?;
    Some(PublishedMethod {
        module: plain_idents(module)?,
        leaf: leaf.clone(),
        is_unsafe: fd.signature.is_unsafe,
        inputs: fd
            .signature
            .inputs
            .iter()
            .map(|ty| expand_portable_tyref(llbc, ty))
            .collect(),
        output: expand_portable_tyref(llbc, &fd.signature.output),
    })
}

fn type_decl_is_generic(td: &TypeDecl) -> bool {
    td.param_counts.n_types != 0 || td.param_counts.n_const_generics != 0
}

fn plain_idents(name: &[NameSeg]) -> Option<Vec<(String, u64)>> {
    name.iter()
        .map(|seg| match seg {
            NameSeg::Ident { ident } => Some(ident.clone()),
            _ => None,
        })
        .collect()
}

/// Add to `llbc` the impls in `impls` of the traits it declares: an opaque
/// `Self` declaration, the overrides as body-less functions, and the
/// `trait_impls` row. An inherited method's row names the provided body.
///
/// A `Self` that `llbc` already declares is left alone.
pub fn apply_published_trait_impls(llbc: &mut Llbc, impls: &[PublishedTraitImpl]) {
    let mut type_decls: Vec<Value> = Vec::new();
    let mut fun_decls: Vec<Value> = Vec::new();
    let mut trait_impls: Vec<Value> = Vec::new();
    let mut identities: Vec<(u64, String)> = Vec::new();
    let first_type_id = llbc.file.translated.type_decls.len();
    let first_fun_id = llbc.file.translated.fun_decls.len();
    let first_impl_id = llbc.trait_impls_raw().len();
    let mut imported: Vec<(&PublishedTraitImpl, u64)> = Vec::new();
    for published in impls {
        let mut decls = llbc
            .trait_decls_named(&published.trait_path)
            .filter(|td| td.item_meta.is_local);
        let (Some(td), None) = (decls.next(), decls.next()) else {
            continue;
        };
        if llbc.type_decls_named(&published.self_path).next().is_some() {
            continue;
        }
        if !identities
            .iter()
            .any(|(_, path)| *path == published.self_path)
        {
            let def_id = first_type_id + type_decls.len();
            type_decls.push(json!({
                "def_id": def_id,
                "item_meta": foreign_item_meta(ident_segs(&published.self_name)),
                "kind": "Opaque",
                "src": "Normal",
                "ptr_metadata": "None",
            }));
            identities.push((def_id as u64, published.self_path.clone()));
        }
        imported.push((published, td.def_id));
    }
    if imported.is_empty() {
        return;
    }
    identities.splice(
        0..0,
        llbc.iter_type_decls()
            .map(|td| (td.def_id, type_decl_identity(llbc, td))),
    );
    let (exact, stripped_unique) = type_ids_by_identity(&identities);
    let resolve = |ty: &Value| {
        let mut ty = ty.clone();
        remap_portable_type_ids(&mut ty, llbc, &exact, &stripped_unique);
        ty
    };
    for (published, trait_id) in imported {
        let impl_id = first_impl_id + trait_impls.len();
        let td = llbc
            .trait_by_id(trait_id)
            .expect("the trait selected above");
        let mut methods = Vec::with_capacity(published.methods.len());
        for i in 0..td.methods.len() {
            let name = inherited_trait_method_name(llbc, td, i);
            let row = published
                .methods
                .iter()
                .find(|(published_name, _)| Some(published_name) == name.as_ref());
            let fn_id = match row {
                Some((_, Some(method))) => {
                    let def_id = first_fun_id + fun_decls.len();
                    let mut segs = ident_segs(&method.module);
                    segs.push(json!({"Impl": {"Trait": impl_id}}));
                    segs.push(json!({"Ident": method.leaf}));
                    fun_decls.push(json!({
                        "def_id": def_id,
                        "item_meta": foreign_item_meta(segs),
                        "signature": {
                            "is_unsafe": method.is_unsafe,
                            "inputs": method.inputs.iter().map(&resolve).collect::<Vec<_>>(),
                            "output": resolve(&method.output),
                        },
                        "src": "Normal",
                        "body": null,
                    }));
                    Some(def_id as u64)
                }
                Some((_, None)) => td.methods[i].default_id,
                None => None,
            };
            methods.push(fn_id.map(|fn_id| {
                json!({
                    "kind": {"TraitMethod": [trait_id, i]},
                    "skip_binder": {"id": fn_id},
                })
            }));
        }
        trait_impls.push(json!({
            "def_id": impl_id,
            "impl_trait": {
                "id": trait_id,
                "generics": {
                    "regions": [],
                    "types": published.trait_types.iter().map(&resolve).collect::<Vec<_>>(),
                    "const_generics": [],
                    "trait_refs": [],
                },
            },
            "generics": {"types": [], "const_generics": [], "trait_clauses": []},
            "implied_trait_refs": [],
            "consts": [],
            "types": [],
            "methods": methods,
        }));
    }
    let extra = json!({
        "crate_name": llbc.crate_name(),
        "type_decls": type_decls,
        "fun_decls": fun_decls,
        "trait_impls": trait_impls,
    });
    llbc.append_foreign_decls(&extra.to_string())
        .unwrap_or_else(|error| panic!("import trait impls into {}: {error}", llbc.crate_name()));
}

fn ident_segs(name: &[(String, u64)]) -> Vec<Value> {
    name.iter().map(|ident| json!({"Ident": ident})).collect()
}

/// Metadata of an imported declaration. It has no span in this artefact.
fn foreign_item_meta(name: Vec<Value>) -> Value {
    json!({
        "name": name,
        "span": {"Deduplicated": u64::MAX},
        "source_text": null,
        "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
        "is_local": false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{CallTarget, FunctionGraph, OpKind};

    fn no_generics() -> Value {
        json!({"regions": [], "types": [], "const_generics": [], "trait_refs": []})
    }

    fn span() -> Value {
        json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}})
    }

    fn meta(name: Vec<Value>, is_local: bool) -> Value {
        json!({
            "name": name,
            "span": span(),
            "source_text": null,
            "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
            "is_local": is_local
        })
    }

    fn idents(path: &[&str]) -> Vec<Value> {
        path.iter().map(|seg| json!({"Ident": [seg, 0]})).collect()
    }

    fn self_var() -> Value {
        json!({"TypeVar": {"Bound": [0, 0]}})
    }

    fn sub_ty() -> Value {
        json!({"Adt": {"id": 0, "generics": no_generics(), "builtin": null}})
    }

    fn signature(input: &Value) -> Value {
        json!({"is_unsafe": false, "inputs": [input], "output": {"Scalar": "Bool"}})
    }

    fn return_block() -> Value {
        json!({
            "statements": [],
            "kind": "Regular",
            "terminator": {"span": span(), "kind": "Return"}
        })
    }

    /// `|arg| <T as Trait>::methods[method](arg)` through `trait_ref`.
    fn trait_call_body(arg_ty: &Value, trait_ref: Value, method: u64) -> Value {
        let place = |id: u64, ty: &Value| json!({"kind": {"Local": id}, "ty": ty});
        let call = json!({
            "statements": [],
            "kind": "Regular",
            "terminator": {"span": span(), "kind": {"Call": {
                "call": {
                    "func": {"Regular": {
                        "kind": {"Trait": [trait_ref, method]},
                        "generics": no_generics()
                    }},
                    "args": [{"Move": place(1, arg_ty)}]
                },
                "dest": place(0, &json!({"Scalar": "Bool"})),
                "target": 1,
                "on_unwind": 1
            }}}
        });
        body(arg_ty, vec![call, return_block()])
    }

    fn body(arg_ty: &Value, blocks: Vec<Value>) -> Value {
        let local = |index: u64, ty: &Value| json!({"index": index, "name": null, "span": span(), "ty": ty});
        json!({"Unstructured": {
            "span": span(),
            "locals": {
                "arg_count": 1,
                "locals": [local(0, &json!({"Scalar": "Bool"})), local(1, arg_ty)]
            },
            "body": blocks
        }})
    }

    fn trait_pred(ty: &Value) -> Value {
        json!({"id": 0, "generics": {
            "regions": [], "types": [ty], "const_generics": [], "trait_refs": []
        }})
    }

    /// `base::Base::copy`, the provided method. Its body is `self.items()`.
    fn provided_copy(body: Value, is_local: bool) -> Value {
        json!({
            "def_id": 0,
            "item_meta": meta(idents(&["base", "Base", "copy"]), is_local),
            "src": {"TraitDefault": {"trait_ref": {"id": 0}, "item_id": 0}},
            "generics": {
                "regions": [],
                "types": [{"index": 0, "name": "Self", "variance": "Unknown"}],
                "const_generics": [],
                "trait_clauses": [{
                    "clause_id": 0,
                    "span": span(),
                    "origin": "TraitSelf",
                    "trait_": {"regions": [], "skip_binder": trait_pred(&self_var())}
                }]
            },
            "signature": signature(&self_var()),
            "body": body
        })
    }

    fn trait_decl(is_local: bool) -> Value {
        json!({
            "def_id": 0,
            "item_meta": meta(idents(&["base", "Base"]), is_local),
            "methods": [
                {"skip_binder": {"name": "copy", "default": {"id": 0}}},
                {"skip_binder": {"name": "items", "default": null}}
            ]
        })
    }

    fn llbc(crate_name: &str, tables: Value) -> Llbc {
        let mut translated = tables;
        translated["crate_name"] = json!(crate_name);
        translated["files"] = json!([]);
        let file = json!({"charon_version": "t", "has_errors": false, "translated": translated});
        Llbc::from_slice(file.to_string().as_bytes()).expect("fixture")
    }

    fn base_llbc() -> Llbc {
        let clause_self = json!({
            "kind": {"Clause": {"Bound": [0, 0]}},
            "trait_decl_ref": trait_pred(&self_var())
        });
        llbc(
            "base",
            json!({
                "type_decls": [],
                "fun_decls": [
                    provided_copy(trait_call_body(&self_var(), clause_self, 1), true)
                ],
                "trait_decls": [trait_decl(true)],
                "trait_impls": []
            }),
        )
    }

    /// `impl base::Base for Sub` overrides `items` and inherits `copy`;
    /// `call_copy` calls the inherited method.
    fn sub_llbc() -> Llbc {
        let impl_ref = json!({
            "kind": {"TraitImpl": {"id": 0, "generics": no_generics()}},
            "trait_decl_ref": trait_pred(&sub_ty())
        });
        let mut items_name = idents(&["sub"]);
        items_name.push(json!({"Impl": {"Trait": 0}}));
        items_name.extend(idents(&["items"]));
        let method = |idx: u64, fn_id: u64| {
            json!({
                "kind": {"TraitMethod": [0, idx]},
                "skip_binder": {"id": fn_id, "generics": no_generics()}
            })
        };
        llbc(
            "sub",
            json!({
                "type_decls": [{
                    "def_id": 0,
                    "item_meta": meta(idents(&["sub", "Sub"]), true),
                    "kind": {"Struct": []}
                }],
                "fun_decls": [
                    provided_copy(Value::Null, false),
                    {
                        "def_id": 1,
                        "item_meta": meta(items_name, true),
                        "src": "Normal",
                        "signature": signature(&sub_ty()),
                        "body": body(&sub_ty(), vec![return_block()])
                    },
                    {
                        "def_id": 2,
                        "item_meta": meta(idents(&["sub", "call_copy"]), true),
                        "src": "Normal",
                        "signature": signature(&sub_ty()),
                        "body": trait_call_body(&sub_ty(), impl_ref, 0)
                    }
                ],
                "trait_decls": [trait_decl(false)],
                "trait_impls": [{
                    "def_id": 0,
                    "impl_trait": trait_pred(&json!({"Value": [0, sub_ty()]})),
                    "implied_trait_refs": [],
                    "methods": [method(0, 0), method(1, 1)]
                }]
            }),
        )
    }

    fn call_paths(graph: &FunctionGraph) -> Vec<String> {
        graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .filter_map(|op| match &op.kind {
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } => Some(segments.join("::")),
                _ => None,
            })
            .collect()
    }

    /// The subclass call names a graph of the base crate's `copy`, and that
    /// graph calls the subclass override under the path its crate registers.
    #[test]
    fn inherited_method_of_a_dependent_crate_impl_is_specialized_in_the_trait_crate() {
        let mut base = base_llbc();
        let sub = sub_llbc();
        let items = sub.fn_by_id(1).expect("Sub::items");
        let items_path = super::super::spec_segments(&sub, items, "items").join("::");
        assert_eq!(items_path, "Sub::<impl base::Base<sub::Sub>>::items");
        apply_published_trait_impls(&mut base, &harvest_published_trait_impls(&sub));
        // The residual shim of that copy spells `Self` as UFCS.
        let trait_type_argc = crate::residual_shim::catalog_from_llbc(&base)
            .iter()
            .find(|entry| entry.path == "base::Base::copy")
            .map(|entry| entry.trait_type_argc);
        assert_eq!(trait_type_argc, Some(1));

        let mut provider = crate::front::graph_body::GraphBodyProvider::new(
            crate::HostStaticAddrs::default(),
            &[],
            std::collections::HashMap::new(),
            Default::default(),
            Default::default(),
        );
        provider.lower_named_for_test(base, &[]);
        let program = provider.lower_named_for_test(sub, &["call_copy"]);
        let caller = program
            .functions
            .iter()
            .find(|function| function.name == "call_copy")
            .expect("call_copy");
        let calls = call_paths(caller.graph());
        let [copy_path] = calls.as_slice() else {
            panic!("one call: {calls:?}");
        };
        assert!(copy_path.contains("copy__spec_Sub"), "{copy_path}");
        let declared = provider.declared_funcobjs();
        let copy = declared
            .iter()
            .find(|declared| declared.path.segments.join("::") == *copy_path)
            .unwrap_or_else(|| panic!("no graph for {copy_path}"));
        assert_eq!(
            call_paths(copy.graph.get().expect("the copy graph")),
            [items_path]
        );
    }

    /// An impl in the trait's own crate, and one that overrides every
    /// provided method, publish nothing.
    #[test]
    fn only_impls_that_inherit_a_foreign_provided_method_are_published() {
        assert!(harvest_published_trait_impls(&base_llbc()).is_empty());
        let rows = harvest_published_trait_impls(&sub_llbc());
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].self_path, "sub::Sub");
        let overrides: Vec<(&str, bool)> = rows[0]
            .methods
            .iter()
            .map(|(name, method)| (name.as_str(), method.is_some()))
            .collect();
        assert_eq!(overrides, [("copy", false), ("items", true)]);
    }
}
