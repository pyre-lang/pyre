//! The hybrid consumer's helper roots use the public codewriter API.
use majit_translate::codewriter::{CodeWriter, call::CallControl, policy::DefaultJitPolicy};
use majit_translate::model::{FunctionGraph, OpKind, ValueType};
use majit_translate::{CallPath, CallTarget, GraphTransformConfig};

fn return_graph(name: &str) -> FunctionGraph {
    let mut graph = FunctionGraph::new(name);
    graph.set_return(graph.startblock, None);
    graph
}

#[test]
fn helper_roots_compile_their_callees_without_a_portal_or_unrelated_graphs() {
    let mut call_control = CallControl::new();
    let helper = CallPath::from_segments(["fixture", "helper"]);
    let callee = CallPath::from_segments(["fixture", "callee"]);
    let unrelated = CallPath::from_segments(["fixture", "engine_setup"]);
    // The helper returns the callee's result, so the call is live:
    // `simplify.transform_dead_op_vars` removes a dead call to a graph
    // without side effects before jtransform asks for its jitcode.
    let mut graph = FunctionGraph::new("helper");
    let result = graph
        .push_op_var(
            graph.startblock,
            OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: callee.segments.clone(),
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: majit_translate::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: Vec::new(),
                result_ty: ValueType::Int,
            },
            true,
        )
        .expect("the call has a result");
    graph.set_return(graph.startblock, Some(result));
    let mut callee_graph = FunctionGraph::new("callee");
    let one = callee_graph
        .push_op_var(callee_graph.startblock, OpKind::ConstInt(1), true)
        .expect("the constant has a result");
    callee_graph.set_return(callee_graph.startblock, Some(one));
    call_control.register_function_graph(helper.clone(), graph);
    call_control.register_function_graph(callee.clone(), callee_graph);
    call_control.register_function_graph(unrelated.clone(), return_graph("engine_setup"));
    let wrapper = CallPath::from_segments(["fixture", "__majit_wrap_unrelated"]);
    call_control.register_function_graph(wrapper.clone(), return_graph("wrapper"));
    call_control.register_function_fnaddr(wrapper.clone(), 0x1234);
    assert!(
        call_control
            .builtin_wrapper_indirect_graphs()
            .contains(&wrapper)
    );
    call_control.find_helper_graphs(&mut DefaultJitPolicy::new(), std::slice::from_ref(&helper));
    let jitcodes =
        CodeWriter::new().make_jitcodes(&mut call_control, &GraphTransformConfig::default());
    assert_eq!(jitcodes.in_order.len(), 2);
    assert!(call_control.jitdrivers_sd().is_empty());
    assert!(jitcodes.by_path.contains_key(&helper));
    assert!(jitcodes.by_path.contains_key(&callee));
    assert!(!jitcodes.by_path.contains_key(&unrelated));
    assert!(!jitcodes.by_path.contains_key(&wrapper));
}

#[test]
#[should_panic(expected = "missing helper graph")]
fn helper_roots_reject_missing_graphs() {
    CallControl::new().find_helper_graphs(
        &mut DefaultJitPolicy::new(),
        &[CallPath::from_segments(["missing"])],
    );
}
