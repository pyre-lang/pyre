//! `shared_opcode::pop_n` `values.reverse()` of a whole-list object-Vec
//! header is `ll_vec_reverse_r` (`rlist.py` `ll_reverse`).

use crate::common;

use common::{
    build_semantic_program_from_llbcs_with_static_addrs_and_function_names, interpreter_llbc,
};
use majit_translate::HostStaticAddrs;
use majit_translate::model::{CallTarget, FunctionGraph, OpKind};

fn call_paths(graph: &FunctionGraph) -> Vec<String> {
    graph
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter())
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => Some(segments.join("::")),
            _ => None,
        })
        .collect()
}

fn is_pop_n_pyframe(name: &str) -> bool {
    let leaf = name.rsplit("::").next().unwrap_or(name);
    leaf.starts_with("pop_n") && name.contains("PyFrame")
}

#[test]
fn pop_n_reverse_lowers_to_ll_vec_reverse_r() {
    let llbc = interpreter_llbc();
    let program = build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        std::slice::from_ref(llbc),
        HostStaticAddrs::default(),
        &["shared_opcode", "eval", "pyopcode"],
        &[
            "pop_n",
            "opcode_build_list",
            "opcode_build_tuple",
            "opcode_build_map",
            "eval_loop",
        ],
    )
    .expect("lower shared_opcode pop_n and its PyFrame callers");
    let names: Vec<&str> = program.functions.iter().map(|f| f.name.as_str()).collect();
    let function = program
        .functions
        .iter()
        .find(|f| is_pop_n_pyframe(&f.name))
        .unwrap_or_else(|| {
            panic!("PyFrame specialization of pop_n in the shipped LLBC; names={names:?}")
        });
    let graph = function.graph();
    let paths = call_paths(graph);
    assert!(
        paths.iter().any(|path| path.ends_with("ll_vec_reverse_r")),
        "pop_n reverse is ll_vec_reverse_r; name={} calls={paths:?}\n{}",
        function.name,
        graph.dump()
    );
    assert!(
        paths
            .iter()
            .all(|path| !(path.contains("slice") && path.ends_with("reverse"))),
        "pop_n reverse must not remain core slice reverse; name={} calls={paths:?}\n{}",
        function.name,
        graph.dump()
    );
}
