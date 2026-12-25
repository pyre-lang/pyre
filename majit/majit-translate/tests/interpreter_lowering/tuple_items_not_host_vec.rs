//! Looked-inside helpers that walk a GC tuple or publish a livevar run
//! must not snapshot those references into a host `Vec`. A `Vec` of GC
//! pointers is a raw `{ptr,len,cap}` header whose buffer the collector
//! does not trace (`rrustvec.rs`).
//!
//! `w_tuple_items_copy_as_vec` and `ll_vec_*_r` are that snapshot.
//! `match_class_value` builds the result through `wraptuple` of an
//! in-place items block.

use crate::common;

use common::{INTERPRETER_LLBC, OBJECT_LLBC, load_llbc, lower_function};
use majit_charon_reader::Llbc;
use majit_ir::rvec::{VecItemKind, vec_helper_for_path};
use majit_translate::model::{CallTarget, FunctionGraph, OpKind};

fn interpreter_llbc() -> &'static Llbc {
    load_llbc(INTERPRETER_LLBC)
}

fn object_llbc() -> &'static Llbc {
    load_llbc(OBJECT_LLBC)
}

fn call_leaf(target: &CallTarget) -> Option<&str> {
    match target {
        CallTarget::FunctionPath { segments, .. } => segments.last().map(String::as_str),
        _ => None,
    }
}

fn call_path(target: &CallTarget) -> Option<String> {
    match target {
        CallTarget::FunctionPath { segments, .. } => Some(segments.join("::")),
        _ => None,
    }
}

fn graph_calls_named(graph: &FunctionGraph, leaf: &str) -> bool {
    graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| match &op.kind {
            OpKind::Call { target, .. } => call_leaf(target) == Some(leaf),
            _ => false,
        })
    })
}

fn ll_vec_item_is_gc_ref(target: &CallTarget) -> bool {
    let Some(leaf) = call_leaf(target) else {
        return false;
    };
    if !leaf.starts_with("ll_vec_") {
        return false;
    }
    if let Some(path) = call_path(target) {
        if let Some((_, kind)) = vec_helper_for_path(&path) {
            return kind == VecItemKind::Ref;
        }
    }
    let prefixed = format!("majit_rlib::lltypesystem::rvec::{leaf}");
    if let Some((_, kind)) = vec_helper_for_path(&prefixed) {
        return kind == VecItemKind::Ref;
    }
    leaf.ends_with("_r") || leaf.contains("GCREF")
}

fn graph_calls_ll_vec_gc_ref(graph: &FunctionGraph) -> bool {
    graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| match &op.kind {
            OpKind::Call { target, .. } => ll_vec_item_is_gc_ref(target),
            _ => false,
        })
    })
}

fn assert_no_host_vec_of_refs(graph: &FunctionGraph, path: &str) {
    assert!(
        !graph_calls_named(graph, "w_tuple_items_copy_as_vec"),
        "{path} must not call w_tuple_items_copy_as_vec\n{}",
        graph.dump()
    );
    assert!(
        !graph_calls_ll_vec_gc_ref(graph),
        "{path} must not call an ll_vec_* helper whose item is a GC ref\n{}",
        graph.dump()
    );
}

fn lower_named(llbc: &'static Llbc, name: &str) -> FunctionGraph {
    lower_function(llbc, name).unwrap_or_else(|e| panic!("lower {name}: {e:?}"))
}

#[test]
fn match_class_value_indexes_the_tuple() {
    let graph = lower_named(interpreter_llbc(), "match_class_value");
    assert_no_host_vec_of_refs(&graph, "match_class_value");
    assert!(
        graph_calls_named(&graph, "wraptuple"),
        "match_class_value must call wraptuple\n{}",
        graph.dump()
    );
}

#[test]
fn match_keys_value_indexes_the_tuple() {
    let graph = lower_named(interpreter_llbc(), "match_keys_value");
    assert_no_host_vec_of_refs(&graph, "match_keys_value");
}

#[test]
fn str_join_many_items_publishes_without_a_host_vec() {
    let graph = lower_named(interpreter_llbc(), "str_join_many_items");
    assert_no_host_vec_of_refs(&graph, "str_join_many_items");
}

#[test]
fn ascii_storage_from_unwrapped_publishes_without_a_host_vec() {
    let graph = lower_named(object_llbc(), "ascii_storage_from_unwrapped");
    assert_no_host_vec_of_refs(&graph, "ascii_storage_from_unwrapped");
}
