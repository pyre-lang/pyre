//! A bracket in a crate that only imports the root-stack API can be erased
//! once the effects of the crates it links against are published.
//!
//! Without them every body-less callee in `pyre-interpreter` -- `core`'s
//! `ptr::is_null` as much as `pyre_object`'s `is_tagged_int` -- is an unknown
//! that may leave the stack changed, so no bracket there whose body calls
//! anything foreign is ever proved balanced.  The harvest publishes
//! `pyre-object`'s own answers; `core` and the other crates outside the
//! translation input cannot name the API at all.

use crate::common;

use common::{
    INTERPRETER_LLBC, MODULE_LLBC, OBJECT_LLBC, load_llbc, own_context, with_llbc_link_state,
};
use majit_charon_reader::Llbc;
use majit_charon_reader::ullbc::{CallFunc, CallKind, FunId, TermKind};
use majit_translate::front::llbc_hints::fun_decl_for_name;
use majit_translate::front::mir::{
    LowerContext, PublishedStructBody, RootStackState, apply_published_structs,
    erased_root_bracket_guards, fn_returns_owned_scope, harvest_published_structs,
    harvest_root_stack_touching_paths, harvest_scope_owning_identities, lower_fun_decl,
    mark_foreign_scope_owners, scope_owner_identity,
};
use majit_translate::model::OpKind;

/// Bodies that open a bracket, sampled: every `erased_root_bracket_guards`
/// call starts a fresh root-stack analysis, so the whole population costs
/// minutes.
const SAMPLE: usize = 200;

fn callee_name_paths<'a>(
    llbc: &'a Llbc,
    body: &'a majit_charon_reader::ullbc::Unstructured,
) -> impl Iterator<Item = String> + 'a {
    body.body().iter().filter_map(move |bb| {
        let Ok(TermKind::Call { call, .. }) = bb.term(llbc) else {
            return None;
        };
        let CallFunc::Regular(reg) = &call.func else {
            return None;
        };
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return None;
        };
        llbc.fn_by_id(*id).map(|f| f.item_meta.name_path())
    })
}

fn path_is_gc_roots_leaf(path: &str, leaf: &str) -> bool {
    path.rsplit("::").next() == Some(leaf) && path.split("::").any(|s| s == "gc_roots")
}

/// Bodies holding at least one erased bracket, over the first [`SAMPLE`]
/// bodies that open one. Interpreter-local helpers have their own graphs;
/// publishing `pyre-object` still answers the remaining body-less
/// `pyre_object` callees (`call_codec` / `iobase_close`).
fn erased_bodies(llbc: &'static Llbc) -> (usize, usize) {
    let context = own_context(llbc);
    let (mut opening, mut erased) = (0, 0);
    let root_stack_state = RootStackState::new(llbc);
    for fd in llbc.iter_local_fns() {
        let Some(body) = fd.unstructured() else {
            continue;
        };
        let paths: Vec<String> = callee_name_paths(llbc, &body).collect();
        if !paths.iter().any(|p| path_is_gc_roots_leaf(p, "push_roots")) {
            continue;
        }
        if opening == SAMPLE {
            break;
        }
        opening += 1;
        if !erased_root_bracket_guards(&context, fd, &body, &root_stack_state).is_empty() {
            erased += 1;
        }
    }
    (opening, erased)
}

/// Interpreter bodies whose foreign `pyre_object` callees become known
/// non-touching only after the object crate's effects are published.
/// `iter_local_fns` order is not stable across hosts, so the population
/// sample above is diagnostic; these names are the product of that publish.
const NEWLY_ERASING_WITNESSES: &[&str] = &[
    "pyre_interpreter::module::_codecs::call_codec",
    "pyre_interpreter::module::_io::iobase_close",
];

fn named_body_erases(llbc: &'static Llbc, suffix: &str) -> Option<bool> {
    let context = own_context(llbc);
    let root_stack_state = RootStackState::new(llbc);
    for fd in llbc.iter_local_fns() {
        let path = fd.item_meta.name_path_str();
        if !path.contains(suffix) {
            continue;
        }
        let Some(body) = fd.unstructured() else {
            continue;
        };
        return Some(
            !erased_root_bracket_guards(&context, fd, &body, &root_stack_state).is_empty(),
        );
    }
    None
}

#[test]
fn published_dependency_effects_let_an_importing_crate_erase_its_brackets() {
    let object = load_llbc(OBJECT_LLBC);
    let touching = harvest_root_stack_touching_paths(object);
    assert!(
        touching
            .iter()
            .any(|p| p == "pyre_object::gc_roots::<Impl>::pin_roots"),
        "the root-stack API itself must stay a touching body"
    );
    assert!(
        !touching
            .iter()
            .any(|p| p == "pyre_object::intobject::w_int_new"),
        "an allocation leaves the root stack as it found it"
    );
    let crate_name = object.crate_name().to_string();

    let interpreter = load_llbc(INTERPRETER_LLBC);
    with_llbc_link_state(interpreter, || {
        let (opening, before) = erased_bodies(interpreter);
        let before_witnesses: Vec<(&str, bool)> = NEWLY_ERASING_WITNESSES
            .iter()
            .filter_map(|name| named_body_erases(interpreter, name).map(|erased| (*name, erased)))
            .collect();
        interpreter.set_root_stack_effects(vec![crate_name], touching);
        let (_, after) = erased_bodies(interpreter);
        eprintln!("bodies opening a bracket: {opening}; erased before {before}, after {after}");
        let newly: Vec<&str> = before_witnesses
            .iter()
            .filter(|(name, erased_before)| {
                !*erased_before && named_body_erases(interpreter, name).unwrap_or(false)
            })
            .map(|(name, _)| *name)
            .collect();
        assert!(
            !newly.is_empty() || after > before,
            "publishing pyre-object's effects must erase a named interpreter bracket ({NEWLY_ERASING_WITNESSES:?}) or raise the sampled count; witnesses={before_witnesses:?} after={after} before={before}"
        );
    });
}

#[test]
fn a_bodyless_rooted_items_new_returns_the_scope_its_defining_crate_published() {
    let object = load_llbc(OBJECT_LLBC);
    let owning = harvest_scope_owning_identities(object);
    assert!(
        owning
            .iter()
            .any(|p| p.contains("RootedItems") && p.contains("::new")),
        "RootedItems::new opens push_roots and returns that guard: {owning:?}"
    );
    assert!(
        owning
            .iter()
            .any(|p| p.contains("RootedItems") && p.contains("::default")),
        "RootedItems::default forwards new and returns that guard: {owning:?}"
    );
    assert!(
        owning.iter().any(|p| p.contains("DictOperationGuard")),
        "DictOperationGuard::new returns the bracket it opened: {owning:?}"
    );
    let mut interpreter = Llbc::load(INTERPRETER_LLBC).unwrap_or_else(|err| {
        panic!(
            "{INTERPRETER_LLBC} is missing or unreadable; run `python3 scripts/extract-llbc.py`: {err}"
        )
    });
    let external_id = interpreter
        .iter_fun_decls()
        .find(|fd| {
            !fd.item_meta.is_local
                && fd.item_meta.name_path_str().ends_with("::new")
                && scope_owner_identity(&interpreter, fd).contains("RootedItems")
        })
        .expect("interpreter names RootedItems::new")
        .def_id;
    for fd in interpreter.file.translated.fun_decls.iter_mut().flatten() {
        if fd.def_id == external_id {
            fd.body = None;
        }
    }
    assert!(
        interpreter
            .fn_by_id(external_id)
            .is_some_and(|fd| fd.body.is_none()),
        "the declaration under test has no body"
    );
    assert!(
        !fn_returns_owned_scope(&interpreter, external_id),
        "without the published constructors the opaque new is not a guard"
    );
    mark_foreign_scope_owners(&interpreter, &owning);
    assert!(
        fn_returns_owned_scope(&interpreter, external_id),
        "the published RootedItems::new is the guard its caller holds"
    );
}

/// pyre-module with the struct fields of the crates it imports published,
/// in link order. One loaded artefact and one context serve both checks.
#[test]
fn an_importing_crate_reads_the_published_struct_fields() {
    let mut published = harvest_published_structs(load_llbc(OBJECT_LLBC));
    let interpreter_structs = harvest_published_structs(load_llbc(INTERPRETER_LLBC));
    check_pyerror_object_publishes_its_kind_field(&interpreter_structs);
    published.extend(interpreter_structs);
    let mut module = Llbc::load(MODULE_LLBC).expect("load pyre-module");
    let opaque = module.iter_type_decls().any(|td| {
        td.item_meta.name_path_str().ends_with("::PyErrorObject")
            && matches!(td.kind, majit_charon_reader::ullbc::TypeDeclKind::Opaque)
    });
    assert!(opaque, "pyre-module sees PyErrorObject as an opaque struct");
    apply_published_structs(&mut module, &published);
    let context = LowerContext::new(&module);
    check_an_opaque_pyerror_object_field_reads_the_defining_crates_field(&module, &context);
    check_imported_class_header_construction_keeps_the_defining_fields(&module, &context);
}

fn check_pyerror_object_publishes_its_kind_field(fields: &[PublishedStructBody]) {
    let pyerror_object = fields
        .iter()
        .find(|body| body.path.ends_with("::PyErrorObject"))
        .expect("interpreter publishes PyErrorObject's fields");
    assert!(
        pyerror_object
            .fields
            .iter()
            .any(|field| field.name.as_deref() == Some("kind")),
        "PyErrorObject publishes a named kind field: {:?}",
        pyerror_object
            .fields
            .iter()
            .map(|field| field.name.as_deref())
            .collect::<Vec<_>>()
    );
}

/// `PyError` is a one-field tuple over the raised value. The named
/// fields live on `PyErrorObject`, which `Deref` exposes. `parse_filter_spec`
/// reads `error.kind` as that struct's field.
fn check_an_opaque_pyerror_object_field_reads_the_defining_crates_field(
    module: &Llbc,
    context: &LowerContext<'_>,
) {
    assert!(
        module.iter_type_decls().any(|td| {
            td.item_meta.name_path_str().ends_with("::PyErrorObject") && td.published_struct_copy
        }),
        "PyErrorObject's copied fields stay an import, not a second class"
    );
    let fd = fun_decl_for_name(module, "parse_filter_spec").expect("parse_filter_spec declaration");
    let graph = lower_fun_decl(context, fd)
        .expect("parse_filter_spec lowers once PyErrorObject.kind is a field");
    let saw = graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| {
            matches!(
                &op.kind,
                OpKind::FieldRead { field, .. }
                    if field.name == "kind"
                        && field
                            .owner_root
                            .as_deref()
                            .is_some_and(|root| root.contains("PyErrorObject"))
            )
        })
    });
    assert!(
        saw,
        "error.kind must be a FieldRead of PyErrorObject.kind, not the error value"
    );
}

/// `rclass.py InstanceRepr.new_instance` / `setfield`: an imported class
/// keeps the defining owner's fields when constructing an inline header.
fn check_imported_class_header_construction_keeps_the_defining_fields(
    module: &Llbc,
    context: &LowerContext<'_>,
) {
    assert!(module.iter_type_decls().any(|td| {
        td.item_meta.name_path_str() == "pyre_object::pyobject::PyObject"
            && td.published_struct_copy
    }));
    let fd = module
        .iter_fun_decls()
        .find(|fd| {
            let path = fd.item_meta.name_path_str();
            path.contains("::_ssl::memory_bio_methods::") && path.ends_with("::__new__")
        })
        .expect("MemoryBIO.__new__ declaration");
    let graph = lower_fun_decl(context, fd)
        .expect("lower MemoryBIO.__new__ with published PyObject fields");
    for op in graph.blocks.iter().flat_map(|block| &block.operations) {
        if let OpKind::FieldWrite { field, .. } | OpKind::FieldRead { field, .. } = &op.kind {
            assert_ne!(
                field.owner_root.as_deref(),
                Some("Adt"),
                "imported PyObject header must not mint an anonymous positional field: {op:?}"
            );
        }
    }
}
