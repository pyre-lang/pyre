//! `MethodsPBCRepr.redispatch_call` through an `rclass.OBJECT` prefix.

use majit_charon_reader::Llbc;
use majit_translate::codewriter::call::CallControl;
use majit_translate::codewriter::codewriter::CodeWriter;
use majit_translate::codewriter::jtransform::Transformer;
use majit_translate::front::llbc_hints::harvest_immutable_fields_from_llbcs;
use majit_translate::front::mir::build_semantic_program_from_llbcs;
use majit_translate::front::mir::{discover_fnptr_field_families, lower_function};
use majit_translate::model::{IndirectFamilyKey, OpKind};
use majit_translate::{CallPath, GraphTransformConfig};

#[test]
fn headered_strategy_retains_both_typed_method_targets() {
    let llbc = Llbc::from_slice(include_bytes!("../fixtures/headered_strategy.ullbc"))
        .expect("extracted headered strategy fixture");
    let members = discover_fnptr_field_families(&llbc);
    let methods: Vec<_> = members
        .iter()
        .filter(|(_, field, _)| field == "method_value")
        .collect();
    assert_eq!(methods.len(), 2, "two concrete method targets: {methods:?}");
    let graph = lower_function(&llbc, "dispatch").expect("typed dispatch lowers");
    let stateful = lower_function(&llbc, "stateful_value").expect("stateful method lowers");
    assert!(
        graph
            .blocks
            .iter()
            .any(|block| block.operations.iter().any(|op| {
                matches!(&op.kind, OpKind::IndirectCall {
            family_key: Some(IndirectFamilyKey::FnPtrField { field_name, .. }), ..
        } if field_name == "method_value")
            })),
        "typed method call keeps its PBC family: {}",
        graph.dump()
    );

    let immutable_fields = harvest_immutable_fields_from_llbcs(std::slice::from_ref(&llbc));
    let program =
        build_semantic_program_from_llbcs(&[llbc]).expect("headered strategy semantic program");
    // `rclass.OBJECT_VTABLE` hints: the whole class table is immutable.
    let vtable: Vec<_> = immutable_fields["StrategyVTable"]
        .iter()
        .map(|(field, _)| field.as_str())
        .collect();
    assert_eq!(
        vtable,
        ["subclassrange_min", "subclassrange_max", "method_value"]
    );
    let mut cc = CallControl::new();
    cc.set_known_struct_names(program.struct_fields.fields.keys().cloned().collect());
    cc.set_struct_fields(program.struct_fields);
    cc.immutable_fields_by_struct = immutable_fields;
    let transformed = Transformer::new(&GraphTransformConfig::default())
        .with_callcontrol(&mut cc)
        .transform(&graph);
    let classes = transformed
        .graph
        .blocks
        .iter()
        .flat_map(|b| &b.operations)
        .filter(|op| matches!(op.kind, OpKind::GuardClass { .. }))
        .count();
    assert_eq!(classes, 1, "one class read: {}", transformed.graph.dump());
    let transformed = Transformer::new(&GraphTransformConfig::default())
        .with_callcontrol(&mut cc)
        .transform(&stateful);
    let promotions = transformed
        .graph
        .blocks
        .iter()
        .flat_map(|b| &b.operations)
        .filter(|op| matches!(op.kind, OpKind::GuardValue { .. }))
        .count();
    assert_eq!(
        promotions,
        1,
        "one instance promotion: {}",
        transformed.graph.dump()
    );
    for function in &program.functions {
        cc.register_function_graph(
            CallPath::from_segments(function.call_segments.clone()),
            function.graph().clone(),
        );
    }
    for (owner, field, member) in &program.fnptr_field_families {
        cc.register_fnptr_field_family_path(
            owner,
            field,
            CallPath::from_segments(member.split("::")),
        );
    }
    let path = CallPath::from_segments(["headered_strategy", "dispatch"]);
    let jitcode = cc.get_jitcode(&path);
    let mut writer = CodeWriter::new();
    assert_eq!(writer.dual_gate_skip_reason(&graph, &cc), Ok(None));
    writer.transform_graph_to_jitcode(
        &graph,
        &path,
        &mut cc,
        &GraphTransformConfig::default(),
        &jitcode,
        false,
        0,
    );
    let dump = jitcode.dump();
    assert_eq!(dump.matches("guard_class").count(), 1, "{dump}");
}
