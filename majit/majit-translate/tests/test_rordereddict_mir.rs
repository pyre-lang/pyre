//! Native-source JIT hints for rpython/rtyper/lltypesystem/rordereddict.py.

mod common;

use common::{
    OBJECT_LLBC, build_semantic_program_from_llbcs_with_static_addrs_and_function_names, load_llbc,
};
use majit_charon_reader::Llbc;
use majit_translate::HostStaticAddrs;
use majit_translate::front::llbc_hints::harvest_hints_from_llbcs;
use majit_translate::model::{OpKind, ValueType};

#[test]
#[ignore = "requires pre-extracted pyre-object.ullbc"]
fn dict_compaction_keeps_upstream_opaque_boundary() {
    let llbc = Llbc::load(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../target/llbc/pyre-object.ullbc"
    ))
    .expect("extract pyre-object before testing its JIT hints");
    let functions: Vec<_> = llbc
        .iter_local_fns()
        .filter(|function| {
            let path = function.item_meta.name_path_str();
            path.contains("::rordereddict::") && path.ends_with("::remove_deleted_items")
        })
        .collect();
    assert_eq!(
        functions.len(),
        1,
        "test must reach the native compaction body"
    );
    let hints = harvest_hints_from_llbcs(std::slice::from_ref(&llbc));
    let compaction: Vec<_> = hints
        .iter()
        .filter(|(path, _)| {
            path.starts_with("rordereddict::") && path.ends_with("::remove_deleted_items")
        })
        .collect();
    assert_eq!(
        compaction.len(),
        1,
        "ll_dict_remove_deleted_items is @jit.dont_look_inside upstream"
    );
    assert!(
        compaction[0]
            .1
            .iter()
            .any(|hint| hint == "dont_look_inside")
    );
    assert!(
        !compaction[0].1.iter().any(|hint| hint == "not_rpython"),
        "opaque to the JIT is not excluded from translation"
    );
}

#[test]
#[ignore = "requires pre-extracted pyre-object.ullbc"]
fn dict_keys_equal_closure_captures_vec_as_one_ref() {
    let llbc = load_llbc(OBJECT_LLBC);
    let program = build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        std::slice::from_ref(llbc),
        HostStaticAddrs::default(),
        &["dictmultiobject"],
        &["dict_keys_equal"],
    )
    .expect("lower dict_keys_equal");

    let mut closure_attr_keys: Vec<_> = program
        .struct_field_attrs
        .iter()
        .filter(|(key, _)| key.contains("dict_keys_equal") && key.contains("closure"))
        .map(|(key, rows)| (key.clone(), rows.clone()))
        .collect();
    closure_attr_keys.sort_by(|a, b| a.0.cmp(&b.0));

    let closure_key = closure_attr_keys
        .iter()
        .find(|(key, _)| {
            key == "dictmultiobject::dict_keys_equal::closure"
                || key.ends_with("dictmultiobject::dict_keys_equal::closure")
        })
        .map(|(key, _)| key.as_str())
        .unwrap_or_else(|| {
            panic!("dict_keys_equal closure attr key not found; rows={closure_attr_keys:?}")
        });
    let attrs = program
        .struct_field_attrs
        .get(closure_key)
        .unwrap_or_else(|| panic!("missing struct_field_attrs[{closure_key:?}]"));
    assert_eq!(
        attrs.as_slice(),
        [("__pos_0".to_string(), ValueType::Ref(None))].as_slice(),
        "outer closure capture is one Ref word; key={closure_key} rows={closure_attr_keys:?}"
    );

    let function = program
        .functions
        .iter()
        .find(|function| function.name.rsplit("::").next() == Some("dict_keys_equal"))
        .unwrap_or_else(|| {
            panic!(
                "no dict_keys_equal graph; names={:?}",
                program
                    .functions
                    .iter()
                    .map(|function| function.name.as_str())
                    .collect::<Vec<_>>()
            )
        });
    let writes: Vec<_> = function
        .graph()
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter())
        .filter_map(|op| match &op.kind {
            OpKind::FieldWrite { field, ty, .. }
                if field.name == "__pos_0"
                    && field.owner_root.as_deref().is_some_and(|owner| {
                        owner == closure_key || owner.ends_with(closure_key)
                    }) =>
            {
                Some((field.clone(), ty.clone()))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        writes.len(),
        1,
        "exactly one FieldWrite of the outer closure __pos_0; writes={writes:#?}"
    );
    let (field, ty) = &writes[0];
    assert_eq!(
        *ty,
        ValueType::Ref(None),
        "capture ty={ty:?} field={field:?}"
    );
    assert_eq!(
        field.vec_part, None,
        "capture is not a header split; field={field:?}"
    );
    assert!(
        !field.inline_vec,
        "borrowed Vec capture is not inline; field={field:?}"
    );
}
