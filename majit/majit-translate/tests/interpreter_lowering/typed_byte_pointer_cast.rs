//! A byte pointer whose value is `rffi.CCHARP` (or the `STR` an `as_ptr`
//! returned) is annotated `SomePtr`. `rbuiltin.py` `gen_cast` turns it into
//! an integer with `cast_ptr_to_int` before `r_uint` / `intmask` /
//! `cast_int_to_ptr`, and `raw_store` takes that address, not a GC pointer.

use crate::common::{INTERPRETER_LLBC, MODULE_LLBC, OBJECT_LLBC, load_llbc, lower_named};
use majit_translate::{
    flowspace::model::Variable,
    model::{CallTarget, FunctionGraph, OpKind},
    translator::rtyper::lltypesystem::lltype::{LowLevelType, PtrTarget},
};

fn is_pointer(var: &Variable) -> bool {
    matches!(var.concretetype(), Some(LowLevelType::Ptr(_)))
}

fn is_gc_struct_pointer(var: &Variable) -> bool {
    matches!(
        var.concretetype(),
        Some(LowLevelType::Ptr(ptr)) if matches!(ptr.TO, PtrTarget::Struct(_))
    )
}

fn path_calls<'g>(
    graph: &'g FunctionGraph,
    leaf: &str,
) -> Vec<&'g [majit_translate::model::LinkArg]> {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                args,
                ..
            } if segments.last().is_some_and(|last| last == leaf) => Some(args.as_slice()),
            _ => None,
        })
        .collect()
}

fn assert_integer_casts_take_integers(graph: &FunctionGraph) {
    for leaf in ["r_uint", "intmask", "cast_int_to_ptr"] {
        for args in path_calls(graph, leaf) {
            // The two-argument `cast_int_to_ptr(PTRTYPE, addr)` ends in the
            // address too.
            let word = args.last().and_then(|arg| arg.as_variable());
            assert!(
                !word.is_some_and(is_pointer),
                "{leaf} takes a pointer in {}:\n{}",
                graph.name,
                graph.dump()
            );
        }
    }
}

#[test]
fn byte_pointer_parameter_as_usize_is_cast_ptr_to_int_first() {
    let llbc = load_llbc(MODULE_LLBC);
    for name in [
        "_cffi_backend::cdataobj::new_cdata_copy",
        "_cffi_backend::ctypeprim::read_bool_0_or_1",
        "_cffi_backend::ctypeptr::pointer_convert_from_object",
        "_cffi_backend::ctypeptr::accept_movable_str",
    ] {
        let graph = lower_named(llbc, name).expect(name);
        assert!(
            !path_calls(&graph, "cast_ptr_to_int").is_empty(),
            "{name}:\n{}",
            graph.dump()
        );
        assert_integer_casts_take_integers(&graph);
    }
}

#[test]
fn zeroed_byte_allocation_as_struct_pointer_is_cast_ptr_to_int_first() {
    let graph = lower_named(load_llbc(OBJECT_LLBC), "gc_storage::malloc_raw_zeroed")
        .expect("lower malloc_raw_zeroed");
    assert_eq!(path_calls(&graph, "cast_int_to_ptr").len(), 1);
    assert_integer_casts_take_integers(&graph);
}

#[test]
fn items_base_accessor_returns_its_block_pointer() {
    let llbc = load_llbc(OBJECT_LLBC);
    for name in [
        "object_array::items_block_items_base",
        "tupleobject::tuple_items_base",
    ] {
        let graph = lower_named(llbc, name).expect(name);
        for leaf in ["cast_ptr_to_int", "cast_int_to_ptr"] {
            assert!(
                path_calls(&graph, leaf).is_empty(),
                "{name} takes the block through an integer:\n{}",
                graph.dump()
            );
        }
    }
}

#[test]
fn word_store_through_a_byte_pointer_takes_the_address() {
    let graph = lower_named(
        load_llbc(OBJECT_LLBC),
        "unicodeobject::alloc_raw_utf8_payload",
    )
    .expect("lower alloc_raw_utf8_payload");
    let bases: Vec<&Variable> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match &op.kind {
            OpKind::RawStore { base, .. } => Some(base),
            _ => None,
        })
        .collect();
    assert_eq!(bases.len(), 3, "{}", graph.dump());
    assert!(
        !bases.into_iter().any(is_gc_struct_pointer),
        "raw_store through a GC pointer:\n{}",
        graph.dump()
    );
}

/// `mapdict.py` `UnboxedPlainAttribute._direct_write` stores with
/// `setarrayitem_gc`. An integer address of the list goes stale when the
/// tracer collects before the store, and the update is lost.
#[test]
fn unboxed_attribute_store_keeps_the_gc_array_as_its_base() {
    let graph = lower_named(load_llbc(INTERPRETER_LLBC), "mapdict::unboxed_setitem")
        .expect("lower unboxed_setitem");
    let ops = || graph.blocks.iter().flat_map(|block| &block.operations);
    assert_eq!(
        ops()
            .filter(|op| matches!(op.kind, OpKind::ArrayWrite { .. }))
            .count(),
        1,
        "{}",
        graph.dump()
    );
    assert!(
        !ops().any(|op| matches!(op.kind, OpKind::RawStore { .. }))
            && path_calls(&graph, "cast_ptr_to_int").is_empty(),
        "the list is written through an integer address:\n{}",
        graph.dump()
    );
}

/// `message[1..close]` on a `&str` is `getslice(message, 1, close)`
/// (`rstr.py` `ll_stringslice_startstop`), as it is on a `String`.
#[test]
fn str_range_index_is_getslice() {
    let graph = lower_named(load_llbc(MODULE_LLBC), "_ssl::split_library_reason").expect("lower");
    assert_eq!(
        path_calls(&graph, "__getslice_range").len(),
        1,
        "{}",
        graph.dump()
    );
    assert!(path_calls(&graph, "index").is_empty(), "{}", graph.dump());
}
