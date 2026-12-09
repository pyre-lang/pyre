//! Cross-crate translator integration tests moved out of `pyre-jit-trace`'s
//! inline unit tests so `pyre-jit-trace` has no `[dev-dependencies]` edge on
//! `majit-translate`.

use majit_translate::codewriter::{call::CallControl, codewriter::CodeWriter};
use majit_translate::front::llbc_hints::{
    ExceptionClassHint, MintedExceptionClassEmit, MintedRawOwnedDrop, minted_exception_class_rows,
    render_minted_exception_classes_rs,
};
use majit_translate::{
    CallPath, ConcreteType, FunctionGraph, GraphTransformConfig, OpKind, ValueType,
};
use pyre_jit_trace::jitcode_dispatch::{DispatchError, dispatch_decoded_op_for_test};
use pyre_jit_trace::jitcode_runtime::DecodedOp;

#[test]
fn renders_three_class_hierarchy_parent_before_child() {
    let hint = ExceptionClassHint::new("synth::E", "B(A)", vec!["A".into(), "B".into()]);
    let rows = minted_exception_class_rows(std::slice::from_ref(&hint));
    assert_eq!(
        rows.iter()
            .map(|row| (row.name.as_str(), row.parent))
            .collect::<Vec<_>>(),
        vec![
            ("synth::E", None),
            ("synth::E::A", Some(0)),
            ("synth::E::B", Some(1)),
        ]
    );
    let src = render_minted_exception_classes_rs(&rows);
    // Each non-alphanumeric character is one `_`, so `::` is `__`.
    let base_at = src.find("static MINTED_EXC_synth__E:").expect("base ident");
    let a_at = src.find("static MINTED_EXC_synth__E__A:").expect("A ident");
    let b_at = src.find("static MINTED_EXC_synth__E__B:").expect("B ident");
    assert!(base_at < a_at && a_at < b_at);
    assert!(src.contains(
        "MintedExceptionClass { name: \"synth::E\", pytype: &MINTED_EXC_synth__E, parent: None, size: 0, gc_ptr_offsets: &[], destructor: None, alloc_with_del: None }"
    ));
    assert!(src.contains(
        "MintedExceptionClass { name: \"synth::E::A\", pytype: &MINTED_EXC_synth__E__A, parent: Some(0), size: 0, gc_ptr_offsets: &[], destructor: None, alloc_with_del: None }"
    ));
    assert!(src.contains(
        "MintedExceptionClass { name: \"synth::E::B\", pytype: &MINTED_EXC_synth__E__B, parent: Some(1), size: 0, gc_ptr_offsets: &[], destructor: None, alloc_with_del: None }"
    ));
    assert!(src.contains("pyre_object::pyobject::new_pytype(\"synth::E\")"));
    assert!(src.contains("pyre_object::pyobject::new_pytype(\"synth::E::A\")"));
    assert!(src.contains("pyre_object::pyobject::new_pytype(\"synth::E::B\")"));
}

#[test]
fn renders_raw_owned_destructor_and_leaves_a_class_without_one() {
    let rows = vec![
        MintedExceptionClassEmit {
            name: "Arg".into(),
            parent: None,
            size: 0,
            gc_ptr_offsets: Vec::new(),
            raw_owned: Vec::new(),
        },
        MintedExceptionClassEmit {
            name: "Arg::TooMany".into(),
            parent: Some(0),
            size: 0,
            gc_ptr_offsets: Vec::new(),
            raw_owned: vec![MintedRawOwnedDrop {
                offset: 8,
                type_path: "fixture::Signature".into(),
            }],
        },
    ];
    let src = render_minted_exception_classes_rs(&rows);
    assert!(src.contains("unsafe fn MINTED_EXC_Arg__TooMany_destructor"));
    assert!(src.contains("drop_raw_owned_attr::<fixture::Signature>(obj_addr, 8)"));
    assert!(src.contains("destructor: Some(MINTED_EXC_Arg__TooMany_destructor)"));
    assert!(src.contains("unsafe extern \"C\" fn MINTED_EXC_Arg__TooMany_alloc_with_del"));
    assert!(
        src.contains("alloc_with_del_for_index(1, &MINTED_EXC_Arg__TooMany as *const _ as usize)")
    );
    assert!(src.contains("build_ll_0_alloc_with_del::Arg::TooMany"));
    assert!(src.contains("#[linkme(crate = ::majit_ir::linkme)]"));
    assert!(src.contains("alloc_with_del: Some(MINTED_EXC_Arg__TooMany_alloc_with_del)"));
    assert!(src.contains(
        "MintedExceptionClass { name: \"Arg\", pytype: &MINTED_EXC_Arg, parent: None, size: 0, gc_ptr_offsets: &[], destructor: None, alloc_with_del: None }"
    ));
    assert!(
        !src.contains("fn MINTED_EXC_Arg_destructor"),
        "a class with no raw-owned attr has no destructor; src={src}"
    );
    assert!(
        !src.contains("fn MINTED_EXC_Arg_alloc_with_del"),
        "a class with no raw-owned attr has no alloc_with_del; src={src}"
    );
}

#[test]
fn empty_str_concat_helper_aborts_before_the_unwired_op_is_dispatched() {
    let mut graph = FunctionGraph::new("empty_str_concat_helper");
    let lhs = graph
        .push_op_var(
            graph.startblock,
            OpKind::Input {
                name: "lhs".into(),
                ty: ValueType::Ref(None),
                class_root: None,
                param: None,
            },
            true,
        )
        .unwrap();
    let rhs = graph
        .push_op_var(
            graph.startblock,
            OpKind::Input {
                name: "rhs".into(),
                ty: ValueType::Ref(None),
                class_root: None,
                param: None,
            },
            true,
        )
        .unwrap();
    let result = graph
        .push_op_var(
            graph.startblock,
            OpKind::BinOp {
                op: "add".into(),
                lhs: lhs.clone(),
                rhs: rhs.clone(),
                result_ty: ValueType::Ref(None),
            },
            true,
        )
        .unwrap();
    graph.set_return(graph.startblock, Some(result.clone()));
    FunctionGraph::set_concretetype_of_inline(&lhs, ConcreteType::GcRef);
    FunctionGraph::set_concretetype_of_inline(&rhs, ConcreteType::GcRef);
    FunctionGraph::set_concretetype_of_inline(&result, ConcreteType::GcRef);

    let config = GraphTransformConfig {
        str_concat_helper: String::new(),
        ..Default::default()
    };
    let path = CallPath::from_segments(["empty_str_concat_helper"]);
    let mut callcontrol = CallControl::new();
    callcontrol.register_function_graph(path.clone(), graph);
    let jitcode = callcontrol.get_jitcode(&path);
    let mut codewriter = CodeWriter::new();
    codewriter.drain_pending_graphs(&mut callcontrol, &config);
    let body = jitcode
        .try_body()
        .expect("the public codewriter pipeline commits the concat graph");

    let original_opname = "int_add/rr>r";
    let original_byte = *codewriter
        .assembler
        .insns()
        .get(original_opname)
        .expect("the original Ref + Ref add remains after the refusal marker");
    let original_pc = body
        .code
        .iter()
        .enumerate()
        .find_map(|(pc, candidate)| {
            (*candidate == original_byte && jitcode.is_valid_startpoint(pc)).then_some(pc)
        })
        .expect("assembled body contains the Ref + Ref add byte");
    let abort_byte = *codewriter
        .assembler
        .insns()
        .get("abort/")
        .expect("the empty helper emits the explicit abort opname");
    let abort_pc = body
        .code
        .iter()
        .enumerate()
        .find_map(|(pc, candidate)| {
            (*candidate == abort_byte && jitcode.is_valid_startpoint(pc)).then_some(pc)
        })
        .expect("assembled body contains the explicit abort byte");
    assert!(
        abort_pc < original_pc,
        "the refusal must be reached before the handler-less original op",
    );
    let decoded = DecodedOp {
        key: "abort/",
        opname: "abort",
        argcodes: "",
        pc: abort_pc,
        next_pc: abort_pc + 1,
    };

    let trace_error =
        dispatch_decoded_op_for_test(&decoded, &body.code, body.c_num_regs_r as usize)
            .expect_err("the walker stops at the explicit refusal marker");
    assert_eq!(
        trace_error,
        DispatchError::AbortMarkerReached { pc: abort_pc },
    );

    let mut builder = majit_metainterp::blackhole::BlackholeInterpBuilder::new();
    builder.setup_insns(codewriter.assembler.insns());
    majit_metainterp::blackhole::wire_bhimpl_handlers(&mut builder);
    assert_eq!(builder.unwired_opnames(), vec![original_opname]);
    let mut bh = builder.acquire_interp();
    assert!(
        matches!(
            builder.dispatch_loop(&mut bh, &body.code, abort_pc),
            Err(majit_metainterp::blackhole::DispatchError::LeaveFrame)
        ),
        "the blackhole exits at the refusal marker before the unwired add",
    );
    assert!(bh.aborted);
}
