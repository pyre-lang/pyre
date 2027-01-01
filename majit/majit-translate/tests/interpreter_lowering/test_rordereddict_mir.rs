//! Native-source JIT hints for rpython/rtyper/lltypesystem/rordereddict.py.

use crate::common::object_llbc;
use majit_translate::front::llbc_hints::harvest_hints_from_llbcs;

#[test]
fn dict_compaction_keeps_upstream_opaque_boundary() {
    const COMPACTION: &str = "rordereddict::ll_dict_remove_deleted_items";
    let llbc = object_llbc();
    assert_eq!(
        llbc.iter_local_fns()
            .filter(|function| function.item_meta.name_path_stripped() == COMPACTION)
            .count(),
        1,
        "test must reach the native compaction body"
    );
    let hints = harvest_hints_from_llbcs(std::slice::from_ref(llbc));
    let compaction = hints.get(COMPACTION).expect("compaction hints");
    assert!(
        compaction.iter().any(|hint| hint == "dont_look_inside"),
        "ll_dict_remove_deleted_items is @jit.dont_look_inside upstream"
    );
    assert!(
        !compaction.iter().any(|hint| hint == "not_rpython"),
        "opaque to the JIT is not excluded from translation"
    );
}
