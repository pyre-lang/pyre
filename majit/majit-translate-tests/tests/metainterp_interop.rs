//! Cross-crate integration tests between `majit-translate` and
//! `majit-metainterp`.
//!
//! Moved out of `majit-metainterp`'s unit tests so `majit-metainterp` has no
//! `[dev-dependencies]` edge on `majit-translate` (~1M LOC at `opt-level = 2`).

use majit_ir::Type;
use majit_ir::descr::CallResultErasedKey;
use majit_ir::effectinfo::{EffectInfo, ExtraEffect, OopSpecIndex};
use majit_metainterp::blackhole::{BhRunOutcome, BlackholeInterpBuilder, wire_bhimpl_handlers};
use majit_metainterp::call_descr::call_descr_from_bh;
use majit_metainterp::{MetaInterp, MetaInterpStaticData};
use majit_translate::codewriter::call::CallControl;
use majit_translate::codewriter::codewriter::CodeWriter;

#[test]
fn finish_setup_copies_assembler_liveness_and_insns() {
    // pyjitpl.py — MetaInterpStaticData.finish_setup(codewriter)
    // pulls `asm.insns` and `asm.all_liveness` into the staticdata
    // mirror. Build a small CodeWriter, register two liveness
    // entries on its assembler, and make sure finish_setup mirrors
    // both halves.
    let mut codewriter = CodeWriter::new();
    let mut scratch = Vec::<u8>::new();
    // assembler.py _encode_liveness — first entry pos = 0.
    codewriter
        .assembler
        ._encode_liveness(&[0, 1], &[2], &[], &mut scratch);
    // Second call with the same key should reuse pos = 0 (dedup).
    codewriter
        .assembler
        ._encode_liveness(&[0, 1], &[2], &[], &mut scratch);
    // Third call with a different key advances pos.
    codewriter
        .assembler
        ._encode_liveness(&[3], &[], &[5], &mut scratch);
    let expected_liveness = codewriter.assembler.all_liveness().to_vec();
    let expected_liveness_len = expected_liveness.len();
    assert!(
        expected_liveness_len > 0,
        "scaffolding sanity: assembler must have emitted liveness bytes"
    );

    let callcontrol = CallControl::new();
    let mut sd = MetaInterpStaticData::new();
    sd.finish_setup(&codewriter.with_callcontrol(&callcontrol));

    // pyjitpl.py `self.liveness_info = "".join(asm.all_liveness)`
    assert_eq!(sd.liveness_info, expected_liveness);
    // pyjitpl.py `self.setup_insns(asm.insns)` — the assembler
    // was driven only through `_encode_liveness`, so no opcode
    // names were registered yet; the staticdata mirror must reflect
    // that empty state.
    assert!(sd.opcode_names.is_empty());
}

#[test]
fn finish_setup_copies_has_libffi_call() {
    let mut callcontrol = CallControl::new();
    callcontrol.has_libffi_call = true;
    let mut sd = MetaInterpStaticData::new();
    sd.finish_setup(&CodeWriter::new().with_callcontrol(&callcontrol));

    assert!(sd.has_libffi_call);
}

#[test]
fn metainterp_finish_setup_publishes_canonical_liveness() {
    // warmspot.py `self.metainterp_sd.finish_setup(self.codewriter)`
    // — the orthodox lifecycle ports as `Arc::get_mut` while the
    // staticdata Arc still has refcount 1 (immediately after
    // `MetaInterp::new`). Verify the wrapper drives the bytes all
    // the way to `staticdata.liveness_info` without panicking.
    let mut codewriter = CodeWriter::new();
    let mut scratch = Vec::<u8>::new();
    codewriter
        .assembler
        ._encode_liveness(&[0, 1, 2], &[3], &[], &mut scratch);
    let expected = codewriter.assembler.all_liveness().to_vec();

    let callcontrol = CallControl::new();
    let meta = MetaInterp::<()>::new(0);
    // warmspot.py hands one `cpu` object around. Boxing `MetaInterp.backend`
    // keeps that heap address across the `JitDriver { meta }` move.
    let cpu_ptr = meta.blackhole_cpu() as *const dyn majit_backend::Backend as *const ();
    let mut meta = meta;
    assert_eq!(
        meta.blackhole_cpu() as *const dyn majit_backend::Backend as *const (),
        cpu_ptr,
        "MetaInterp.backend heap address is stable across a move",
    );
    meta.finish_setup_descrs_for_jitdrivers();
    meta.finish_setup(&codewriter.with_callcontrol(&callcontrol));

    assert_eq!(meta.staticdata.liveness_info, expected);
    assert!(
        meta.staticdata
            .blackholeinterpbuilder
            .borrow_mut()
            .has_cpu(),
        "finish_setup install_wired rebinds BlackholeInterpBuilder.cpu"
    );
}

#[test]
#[should_panic(expected = "called after `staticdata` was cloned")]
fn metainterp_finish_setup_panics_after_staticdata_clone() {
    // The Rust `Arc::get_mut` adaptation only matches RPython's
    // single-owner invariant while the refcount is 1; once
    // anything has cloned `self.staticdata`, the wrapper must fail
    // loudly so the convergence violation surfaces at the call
    // site.
    let mut meta = MetaInterp::<()>::new(0);
    meta.finish_setup_descrs_for_jitdrivers();
    let _share: std::sync::Arc<MetaInterpStaticData> = meta.staticdata.clone();
    meta.finish_setup(&CodeWriter::new().with_callcontrol(&CallControl::new()));
}

mod struct_type_id_fixture {
    pub struct X;
}

#[test]
fn struct_type_id_matches_codewriter_definition_path_type_id() {
    for gc in [true, false] {
        let id = majit_metainterp::__majit_struct_type_id::<struct_type_id_fixture::X>(gc);
        let type_name = core::any::type_name::<struct_type_id_fixture::X>();
        let definition = type_name.split_once("::").map(|(_, rest)| rest).unwrap();
        assert_eq!(
            id,
            majit_translate::codewriter::assembler::definition_path_type_id(definition, gc),
            "codewriter hasher gc={gc}"
        );
    }
}

/// The metainterp intern (`call_descr_from_bh`) and the codewriter intern
/// (`CallDescriptor::to_descr_ref`) share `_cache_call` for one Address
/// RESULT.
#[test]
fn metainterp_and_codewriter_share_an_address_result_descr() {
    let extra = EffectInfo::new(ExtraEffect::CannotRaise, OopSpecIndex::None);
    let mut descriptor =
        majit_translate::CallDescriptor::from_signature(&[Type::Int], Type::Int, extra);
    descriptor.result_signed = false;
    descriptor.result_erased = CallResultErasedKey::Address;
    let from_codewriter = descriptor.to_descr_ref();
    let from_metainterp = call_descr_from_bh(&descriptor.to_bh_calldescr());
    assert_eq!(
        from_codewriter.as_call_descr().unwrap().result_erased(),
        CallResultErasedKey::Address
    );
    assert!(
        std::sync::Arc::ptr_eq(&from_codewriter, &from_metainterp),
        "one RESULT_ERASED Address signature is one CallDescr"
    );
}

/// `p = malloc(T, flavor='raw'); setfield; getfield; free` returns
/// the stored word. The helpers are the real `ll_raw_*` addresses.
#[test]
fn blackhole_raw_malloc_fixedsize_roundtrip_returns_x() {
    use majit_translate::assembler::AssemblerExt;
    use majit_translate::call::{StructFieldLayout, StructLayout};
    use majit_translate::jtransform::{GraphTransformConfig, Transformer};
    use majit_translate::model::{FieldDescriptor, FunctionGraph, LinkArg, OpKind, ValueType};
    use majit_translate::{CallPath, ConcreteType, RegKind};
    use std::collections::HashMap;

    let owner = "Tuple<i64>";
    let mut cc = CallControl::new();
    let sid = majit_ir::descr::struct_id_for_name(owner).expect("Tuple<i64> shape id");
    cc.set_struct_layout(
        sid,
        StructLayout {
            size: 8,
            align: 8,
            gckind: majit_translate::translator::rtyper::lltypesystem::lltype::GcKind::Raw,
            repr_transparent: false,
            fields: vec![StructFieldLayout {
                name: "f".into(),
                offset: 0,
                size: 8,
                flag: majit_ir::descr::ArrayFlag::Signed,
                field_type: majit_ir::value::Type::Int,
                rank: None,
            }],
            host: None,
            ll_struct: std::cell::RefCell::new(None),
            ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
        },
    );
    cc.register_function_fnaddr(
        CallPath::from_segments(["majit_rlib", "rffi", "ll_raw_malloc_fixedsize"]),
        majit_rlib::rffi::ll_raw_malloc_fixedsize as *const () as usize as i64,
    );
    cc.register_function_fnaddr(
        CallPath::from_segments(["majit_rlib", "rffi", "ll_raw_malloc_varsize"]),
        majit_rlib::rffi::ll_raw_malloc_varsize as *const () as usize as i64,
    );
    cc.register_function_fnaddr(
        CallPath::from_segments(["majit_rlib", "rffi", "ll_raw_malloc_varsize_zero"]),
        majit_rlib::rffi::ll_raw_malloc_varsize_zero as *const () as usize as i64,
    );
    cc.register_function_fnaddr(
        CallPath::from_segments(["majit_rlib", "rffi", "ll_raw_free"]),
        majit_rlib::rffi::ll_raw_free as *const () as usize as i64,
    );

    let mut graph = FunctionGraph::new("raw_fixedsize_bh");
    let x = graph
        .push_op_var(
            graph.startblock,
            OpKind::Input {
                name: "x".into(),
                ty: ValueType::Int,
                class_root: None,
                param: None,
            },
            true,
        )
        .expect("input");
    graph.push_inputarg_var(graph.startblock, x.clone());
    FunctionGraph::set_concretetype_of_inline(&x, ConcreteType::Signed);
    let field = FieldDescriptor::new("f", Some(owner.into()));
    let p = graph
        .push_op_var(
            graph.startblock,
            OpKind::raw_malloc(owner, false, None),
            true,
        )
        .expect("raw malloc result");
    let _ = graph.push_op_var(
        graph.startblock,
        OpKind::FieldWrite {
            base: p.clone(),
            field: field.clone(),
            value: LinkArg::Value(x.clone()),
            ty: ValueType::Int,
        },
        false,
    );
    let y = graph
        .push_op_var(
            graph.startblock,
            OpKind::FieldRead {
                base: p.clone(),
                field,
                ty: ValueType::Int,
                pure: false,
            },
            true,
        )
        .expect("field read result");
    let _ = graph.push_op_var(graph.startblock, OpKind::RawFree { ptr: p }, false);
    graph.set_return(graph.startblock, Some(y.clone()));
    FunctionGraph::set_concretetype_of_inline(&y, ConcreteType::Signed);

    let config = GraphTransformConfig::default();
    let rewritten = {
        let mut transformer = Transformer::new(&config).with_callcontrol(&mut cc);
        transformer.transform(&graph).graph
    };
    let except_args = rewritten.block(rewritten.exceptblock).inputargs.clone();
    FunctionGraph::set_concretetype_of_inline(&except_args[0], ConcreteType::Signed);
    FunctionGraph::set_concretetype_of_inline(&except_args[1], ConcreteType::GcRef);
    let mut regallocs = HashMap::new();
    for kind in [RegKind::Int, RegKind::Ref, RegKind::Float] {
        regallocs.insert(
            kind,
            majit_translate::regalloc::perform_register_allocation(&rewritten, kind),
        );
    }
    let flat = majit_translate::flatten_graph(&rewritten, &mut regallocs);
    let mut asm = majit_jitcode::codewriter::assembler::Assembler::new();
    let body = asm.assemble_with_callcontrol(flat, &regallocs, Some(&cc));
    let x_color = regallocs
        .get(&RegKind::Int)
        .and_then(|alloc| alloc.color_for_variable(&x))
        .expect("x has an int color");

    let core = majit_jitcode::jitcode::JitCode::new("raw_fixedsize_bh");
    core.set_body(body);
    let mut runtime = majit_metainterp::jitcode::JitCode::from_canonical(core);
    runtime.exec.descrs = asm
        .snapshot_descrs()
        .into_iter()
        .map(|descr| {
            majit_metainterp::jitcode::RuntimeBhDescr::Descr(Box::new(descr)).into_resolved()
        })
        .collect();

    let meta = MetaInterp::<()>::new(0);
    let mut builder = BlackholeInterpBuilder::new();
    builder.set_cpu(meta.blackhole_cpu());
    builder.setup_insns(&asm.insns);
    wire_bhimpl_handlers(&mut builder);
    let mut bh = builder.acquire_interp();
    bh.setposition(std::sync::Arc::new(runtime), 0);
    let x_value = 0x1357_9BDF;
    bh.setarg_i(x_color, x_value);
    match bh.run() {
        BhRunOutcome::LeaveFrame => {}
        other => panic!("expected LeaveFrame, got {other:?}"),
    }
    assert_eq!(bh.get_tmpreg_i(), x_value);
}
