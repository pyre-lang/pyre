//! The Charon JSON shapes that hand-written MIR fixtures share.

use serde::Serialize;
use serde_json::{Value, json};

/// A crate whose declaration lists are empty unless `translated` names them.
pub(crate) fn krate(name: impl Serialize, mut translated: Value) -> Value {
    let fields = translated
        .as_object_mut()
        .expect("declaration lists are an object");
    fields.insert("crate_name".to_owned(), json!(name));
    for list in [
        "type_decls",
        "fun_decls",
        "global_decls",
        "trait_decls",
        "trait_impls",
    ] {
        fields.entry(list).or_insert_with(|| json!([]));
    }
    json!({"charon_version": "0.1.201", "has_errors": false, "translated": translated})
}

/// The metadata of a public item without a source text.
pub(crate) fn item_meta(span: impl Serialize, name: impl Serialize, is_local: bool) -> Value {
    json!({
        "name": name,
        "span": span,
        "source_text": null,
        "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
        "is_local": is_local,
    })
}

/// A path of plain identifiers.
pub(crate) fn idents(path: &[&str]) -> Value {
    path.iter()
        .map(|name| json!({"Ident": [name, 0]}))
        .collect()
}

/// The arguments of an item without generic parameters.
pub(crate) fn no_generics() -> Value {
    json!({"regions": [], "types": [], "const_generics": [], "trait_refs": []})
}

/// The signature of a safe function.
pub(crate) fn signature(inputs: impl Serialize, output: impl Serialize) -> Value {
    json!({"is_unsafe": false, "inputs": inputs, "output": output})
}

/// A body: `locals` counts the return slot, `arg_count` does not.
pub(crate) fn unstructured(
    span: impl Serialize,
    arg_count: impl Serialize,
    locals: impl Serialize,
    blocks: impl Serialize,
) -> Value {
    json!({"Unstructured": {
        "span": span,
        "locals": {"arg_count": arg_count, "locals": locals},
        "body": blocks,
    }})
}

/// A block outside the cleanup path.
pub(crate) fn block(
    span: impl Serialize,
    statements: impl Serialize,
    terminator: impl Serialize,
) -> Value {
    json!({
        "statements": statements,
        "kind": "Regular",
        "terminator": {"span": span, "kind": terminator},
    })
}

/// A call terminator.
pub(crate) fn call(
    func: impl Serialize,
    args: impl Serialize,
    dest: impl Serialize,
    target: impl Serialize,
    on_unwind: impl Serialize,
) -> Value {
    json!({"Call": {
        "call": {"func": func, "args": args},
        "dest": dest,
        "target": target,
        "on_unwind": on_unwind,
    }})
}

/// A callee named by its function declaration.
pub(crate) fn fun(id: impl Serialize, generics: impl Serialize) -> Value {
    json!({"Regular": {"kind": {"Fun": id}, "generics": generics}})
}
