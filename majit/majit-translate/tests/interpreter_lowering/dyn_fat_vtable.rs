//! `w_dict_lookup`'s `DictStrategy::getitem` reads `method_getitem` from
//! the vtable word of `DictStrategyRef.imp`, not from the data pointer.

use crate::common;

use std::collections::HashSet;

use common::{
    OBJECT_LLBC, build_semantic_program_from_llbcs_with_static_addrs_and_function_names, load_llbc,
    lower_function, with_shared_lowering,
};
use majit_charon_reader::Llbc;
use majit_translate::HostStaticAddrs;
use majit_translate::call::CallControl;
use majit_translate::codewriter::jtransform::{GraphTransformConfig, Transformer};
use majit_translate::flowspace::model::Variable;
use majit_translate::model::{
    BlockId, CallFuncPtr, CallTarget, ConcreteType, FunctionGraph, IndirectFamilyKey, OpKind,
    SpaceOperation, ValueType, VecFieldPart,
};

fn object_llbc() -> &'static Llbc {
    load_llbc(OBJECT_LLBC)
}

fn assert_vtable_reads(graph: &FunctionGraph, method_name: &str) {
    let mut reads = 0usize;
    for block in &graph.blocks {
        for op in &block.operations {
            let OpKind::FieldRead { base, field, .. } = &op.kind else {
                continue;
            };
            if field.name != method_name {
                continue;
            }
            reads += 1;
            let mut seen = HashSet::new();
            assert!(
                reaches_dyn_metadata_word(graph, block.id, base, &mut seen),
                "{method_name} base does not reach dyn metadata word\n{}",
                graph.dump()
            );
            assert!(
                vtable_word_is_signed_int(graph, block.id, base),
                "vtable word must be an int so getfield_raw_r loads it\n{}",
                graph.dump()
            );
        }
    }
    assert!(reads > 0, "lowered no {method_name} read\n{}", graph.dump());
    let fat_vtable_left = graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| match &op.kind {
            OpKind::FieldRead { field, .. } => {
                field.name == "imp" && field.vec_part == Some(VecFieldPart::FatVtable)
            }
            _ => false,
        })
    });
    assert!(
        !fat_vtable_left,
        "imp.vtable GetfieldGcR next to imp.len GetfieldGcI trips make_equal_to Box.type\n{}",
        graph.dump()
    );
    // The IndirectCall receiver is the fat DATA word (`keep_dyn_call_receiver`),
    // not a cast of the vtable word. Unused `cast_int_to_ptr` of FatLen
    // is dropped by `drop_unused_fat_len_casts`.
}

fn is_cast_int_to_ptr(kind: &OpKind) -> bool {
    match kind {
        OpKind::UnaryOp { op, .. } if op == "cast_int_to_ptr" => true,
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            ..
        } if segments.last().map(|s| s.as_str()) == Some("cast_int_to_ptr") => true,
        _ => false,
    }
}

#[test]
fn w_dict_lookup_reads_getitem_from_the_vtable_word() {
    let llbc = object_llbc();
    let graph = lower_function(llbc, "w_dict_lookup").expect("lower w_dict_lookup");
    assert_vtable_reads(&graph, "method_getitem");
}

fn call_leaf_name(target: &CallTarget) -> Option<&str> {
    match target {
        CallTarget::FunctionPath { segments, .. } => segments.last().map(String::as_str),
        CallTarget::Method { name, .. } => Some(name.as_str()),
        _ => None,
    }
}

fn is_pair_slot_helper(leaf: &str) -> bool {
    matches!(
        leaf,
        "ll_slice_len_slot_new"
            | "ll_slice_len_slot_take"
            | "ll_slice_len_slot_store"
            | "ll_dyn_meta_slot_take"
            | "ll_dyn_meta_slot_store"
    )
}

fn unwrap_same_as<'a>(graph: &'a FunctionGraph, var: &'a Variable) -> &'a Variable {
    if let Some((_, op)) = producer(graph, var.id()) {
        match &op.kind {
            OpKind::UnaryOp { op, operand, .. } if op == "same_as" => {
                return unwrap_same_as(graph, operand);
            }
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                args,
                ..
            } if segments.last().map(String::as_str) == Some("same_as") => {
                if let Some(src) = args.first().and_then(|arg| arg.as_variable()) {
                    return unwrap_same_as(graph, src);
                }
            }
            _ => {}
        }
    }
    var
}

/// The take's slot was also passed to the pair-return call that produced
/// the dyn data word (`w_dict_get_strategy(..., slot)` then
/// `ll_dyn_meta_slot_take(slot)`).
fn slot_passed_to_dyn_data_call(graph: &FunctionGraph, slot: &Variable) -> bool {
    let slot_id = unwrap_same_as(graph, slot).id();
    graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| {
            let OpKind::Call { target, args, .. } = &op.kind else {
                return false;
            };
            let Some(leaf) = call_leaf_name(target) else {
                return false;
            };
            if is_pair_slot_helper(leaf) {
                return false;
            }
            args.iter().any(|arg| {
                arg.as_variable()
                    .is_some_and(|var| unwrap_same_as(graph, var).id() == slot_id)
            })
        })
    })
}

fn dyn_meta_take_is_int(kind: &OpKind) -> Option<&Variable> {
    match kind {
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            result_ty,
            ..
        } if segments.last().map(String::as_str) == Some("ll_dyn_meta_slot_take")
            && *result_ty == ValueType::Int =>
        {
            args.first().and_then(|arg| arg.as_variable())
        }
        _ => None,
    }
}

fn vtable_word_is_signed_int(graph: &FunctionGraph, block: BlockId, var: &Variable) -> bool {
    vtable_word_is_signed_int_from(graph, block, var, &mut HashSet::new())
}

fn vtable_word_is_signed_int_from(
    graph: &FunctionGraph,
    block: BlockId,
    var: &Variable,
    seen: &mut HashSet<(usize, u64)>,
) -> bool {
    if !seen.insert((block.0, var.id())) {
        return false;
    }
    if FunctionGraph::concretetype_of(var) == ConcreteType::Signed {
        return true;
    }
    if let Some((def_block, op)) = producer(graph, var.id()) {
        return match &op.kind {
            OpKind::Call { result_ty, .. } if dyn_meta_take_is_int(&op.kind).is_some() => {
                *result_ty == ValueType::Int
            }
            OpKind::UnaryOp { op, operand, .. } if op == "same_as" => {
                vtable_word_is_signed_int_from(graph, def_block, operand, seen)
            }
            _ => false,
        };
    }
    walk_phi_preds(graph, block, var, |pred, src| {
        vtable_word_is_signed_int_from(graph, pred, src, seen)
    })
}

fn walk_phi_preds(
    graph: &FunctionGraph,
    block: BlockId,
    var: &Variable,
    mut each: impl FnMut(BlockId, &Variable) -> bool,
) -> bool {
    let Some(block_ref) = graph.blocks.get(block.0) else {
        return false;
    };
    let preds = graph.predecessors(block);
    if preds.is_empty() {
        return false;
    }
    let index = block_ref.inputargs.iter().position(|arg| arg == var);
    preds.iter().all(|pred| {
        let Some(pred_block) = graph.blocks.get(pred.0) else {
            return false;
        };
        let incoming: Vec<_> = pred_block
            .exits
            .iter()
            .filter(|link| link.target == block)
            .collect();
        if incoming.is_empty() {
            return false;
        }
        incoming.iter().all(|link| {
            let src = if let Some(index) = index {
                link.args.get(index).and_then(|arg| arg.as_variable())
            } else {
                // Dominating use: the method_* block reads the metadata
                // word without taking it as an inputarg.
                Some(var)
            };
            src.is_some_and(|src| each(*pred, src))
        })
    })
}

fn reaches_dyn_metadata_word(
    graph: &FunctionGraph,
    block: BlockId,
    var: &Variable,
    seen: &mut HashSet<(usize, u64)>,
) -> bool {
    if !seen.insert((block.0, var.id())) {
        return false;
    }
    if let Some((def_block, op)) = producer(graph, var.id()) {
        return match &op.kind {
            OpKind::FieldRead { field, ty, .. }
                if field.name == "imp"
                    && matches!(
                        field.vec_part,
                        Some(VecFieldPart::FatLen | VecFieldPart::FatMeta)
                    )
                    && *ty == ValueType::Int
                    && FunctionGraph::concretetype_of(var) == ConcreteType::Signed =>
            {
                true
            }
            OpKind::Call { .. } => dyn_meta_take_is_int(&op.kind)
                .is_some_and(|slot| slot_passed_to_dyn_data_call(graph, slot)),
            OpKind::UnaryOp { op, operand, .. } if op == "same_as" => {
                reaches_dyn_metadata_word(graph, def_block, operand, seen)
            }
            _ => false,
        };
    }
    walk_phi_preds(graph, block, var, |pred, src| {
        reaches_dyn_metadata_word(graph, pred, src, seen)
    })
}

#[test]
fn w_dict_getitem_str_hashed_assembles_with_vtable_word() {
    let llbc = object_llbc();
    let graph =
        lower_function(llbc, "w_dict_getitem_str_hashed").expect("lower w_dict_getitem_str_hashed");
    assert_vtable_reads(&graph, "method_getitem_str_hashed");
    // `join_blocks` renames the indirect call's `hash_` onto the link arg.
    // That arg has to stay defined after the fat-dyn splice, or liveness
    // panics while assembling this graph.
    let segments: Vec<String> = graph.name.split("::").map(str::to_string).collect();
    let path = majit_translate::CallPath::from_segments(segments);
    let mut callcontrol = majit_translate::codewriter::call::CallControl::new();
    callcontrol.set_struct_fields(with_shared_lowering(llbc, |ctx| {
        ctx.struct_field_registry()
    }));
    callcontrol.register_function_graph(path.clone(), graph.clone());
    let mut codewriter = majit_translate::codewriter::codewriter::CodeWriter::new();
    let jitcode = std::sync::Arc::new(majit_translate::codewriter::jitcode::JitCode::new(
        "w_dict_getitem_str_hashed",
    ));
    let cfg = majit_translate::GraphTransformConfig::default();
    codewriter.transform_graph_to_jitcode(
        &graph,
        &path,
        &mut callcontrol,
        &cfg,
        &jitcode,
        false,
        0,
    );
}

fn has_cast_int_to_ptr(graph: &FunctionGraph) -> bool {
    graph.blocks.iter().any(|block| {
        block
            .operations
            .iter()
            .any(|op| is_cast_int_to_ptr(&op.kind))
    })
}

#[test]
fn w_dict_store_has_no_cast_int_to_ptr_of_vtable_word() {
    let llbc = object_llbc();
    let graph = lower_function(llbc, "w_dict_store").expect("lower w_dict_store");
    assert_vtable_reads(&graph, "method_setitem");
    assert!(
        !has_cast_int_to_ptr(&graph),
        "leftover FatVtable users are the DATA word (Ref), not CastIntToPtr of FatMeta\n{}",
        graph.dump()
    );
}

fn call_leaf_is(target: &CallTarget, leaf: &str) -> bool {
    match target {
        CallTarget::FunctionPath { segments, .. } => {
            segments.last().is_some_and(|name| name == leaf)
        }
        _ => false,
    }
}

#[test]
fn eq_w_compares_utf8_fields_with_ll_streq() {
    let llbc = object_llbc();
    let graph = lower_function(llbc, "eq_w").expect("lower eq_w");
    assert!(
        graph.blocks.iter().any(|block| {
            block.operations.iter().any(|op| {
                matches!(&op.kind, OpKind::Call { target, .. } if call_leaf_is(target, "jit_ll_streq"))
            })
        }),
        "eq_w must call ll_streq on the two `_utf8` STRs \
         (unicodeobject.py eq_w: self._utf8 == w_other._utf8)\n{}",
        graph.dump()
    );
    let residual_payload = graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| {
            let OpKind::Call { target, .. } = &op.kind else {
                return false;
            };
            call_leaf_is(target, "utf8_payload_bytes")
        })
    });
    assert!(
        !residual_payload,
        "eq_w must not go through utf8_payload_bytes; the compare is ll_streq \
         of the two value fields\n{}",
        graph.dump()
    );
}

fn value_type_kind(ty: &ValueType) -> Option<char> {
    match ty {
        ValueType::Int
        | ValueType::Unsigned
        | ValueType::Int128
        | ValueType::UInt128
        | ValueType::SingleFloat
        | ValueType::Bool => Some('i'),
        ValueType::Ref(_) | ValueType::Str | ValueType::StringBuilder => Some('r'),
        ValueType::Float => Some('f'),
        ValueType::Void | ValueType::State | ValueType::Unknown => None,
    }
}

fn concrete_kind(ty: ConcreteType) -> Option<char> {
    match ty {
        ConcreteType::Signed => Some('i'),
        ConcreteType::GcRef => Some('r'),
        ConcreteType::Float => Some('f'),
        ConcreteType::Void => None,
        ConcreteType::Unknown => None,
    }
}

fn var_kind(graph: &FunctionGraph, block: BlockId, var: &Variable) -> Option<char> {
    var_kind_from(graph, block, var, &mut HashSet::new())
}

fn var_kind_from(
    graph: &FunctionGraph,
    block: BlockId,
    var: &Variable,
    seen: &mut HashSet<(usize, u64)>,
) -> Option<char> {
    if !seen.insert((block.0, var.id())) {
        return None;
    }
    if let Some(kind) = concrete_kind(FunctionGraph::concretetype_of(var)) {
        return Some(kind);
    }
    if let Some((def_block, op)) = producer(graph, var.id()) {
        return match &op.kind {
            OpKind::FieldRead { ty, field, .. } => {
                if field.vec_part == Some(VecFieldPart::FatData) && *ty == ValueType::Int {
                    Some('i')
                } else {
                    value_type_kind(ty)
                }
            }
            OpKind::ConstInt(_) | OpKind::ConstUInt(_) => Some('i'),
            OpKind::ConstRefAddr(_) => Some('r'),
            OpKind::Input { ty, .. } => value_type_kind(ty),
            OpKind::UnaryOp { operand, .. } => var_kind_from(graph, def_block, operand, seen),
            OpKind::Call {
                target,
                args,
                result_ty,
                ..
            } => {
                let leaf = call_leaf_name(target);
                if leaf == Some("cast_int_to_ptr") || leaf == Some("same_as") {
                    args.first()
                        .and_then(|arg| arg.as_variable())
                        .and_then(|src| var_kind_from(graph, def_block, src, seen))
                } else {
                    // Pair-ABI data word: the IndirectCall receiver is a
                    // phi of `w_dict_get_strategy`'s Ref result. Kind lives
                    // on `result_ty` until rtyper stamps concretetype.
                    value_type_kind(result_ty)
                }
            }
            _ => None,
        };
    }
    let block_ref = graph.blocks.get(block.0)?;
    let index = block_ref.inputargs.iter().position(|arg| arg == var)?;
    let mut kinds = Vec::new();
    for pred in graph.predecessors(block) {
        let pred_block = graph.blocks.get(pred.0)?;
        for link in pred_block.exits.iter().filter(|link| link.target == block) {
            let src = link.args.get(index)?.as_variable()?;
            kinds.push(var_kind_from(graph, pred, src, seen)?);
        }
    }
    let first = *kinds.first()?;
    kinds.iter().all(|kind| *kind == first).then_some(first)
}

fn first_input_kind(graph: &FunctionGraph) -> Option<(char, ValueType)> {
    let block = graph.blocks.get(graph.startblock.0)?;
    for op in &block.operations {
        let OpKind::Input { ty, .. } = &op.kind else {
            continue;
        };
        if matches!(ty, ValueType::Void) {
            continue;
        }
        let kind = value_type_kind(ty).or_else(|| {
            op.result
                .as_ref()
                .and_then(|var| var_kind(graph, graph.startblock, var))
        })?;
        return Some((kind, ty.clone()));
    }
    None
}

fn first_indirect_call<'a>(
    graph: &'a FunctionGraph,
) -> Option<(BlockId, &'a [Variable], Option<&'a IndirectFamilyKey>)> {
    for block in &graph.blocks {
        for op in &block.operations {
            if let OpKind::IndirectCall {
                args, family_key, ..
            } = &op.kind
            {
                return Some((block.id, args.as_slice(), family_key.as_ref()));
            }
        }
    }
    None
}

/// Dyn `DictStrategy::length` passes the fat DATA word as Ref
/// (RPython `DictStrategy` instance). The ZST impl keeps that same
/// first inputarg so the `indirect_call` family is one FUNC type.
#[test]
fn w_dict_len_indirect_call_receiver_kind_matches_zst_length_self() {
    let llbc = object_llbc();
    let caller = lower_function(llbc, "w_dict_len").expect("lower w_dict_len");
    let callee = lower_function(llbc, "kwargsdict::<Impl>::length")
        .expect("lower kwargsdict::<Impl>::length");
    if let Ok(path) = std::env::var("DUMP_W_DICT_LEN") {
        std::fs::write(format!("{path}.caller"), caller.dump()).expect("write w_dict_len dump");
        std::fs::write(format!("{path}.callee"), callee.dump())
            .expect("write kwargsdict length dump");
    }
    let (call_block, call_args, family) = first_indirect_call(&caller).unwrap_or_else(|| {
        panic!(
            "w_dict_len must emit IndirectCall for DictStrategy::length\n{}",
            caller.dump()
        )
    });
    assert!(
        !has_cast_int_to_ptr(&caller),
        "leftover FatVtable users are the DATA word (Ref), not CastIntToPtr of FatMeta\n{}",
        caller.dump()
    );
    assert!(
        family.is_some_and(|key| {
            matches!(
                key,
                IndirectFamilyKey::DynTrait {
                    trait_root,
                    method_name
                } if trait_root.contains("DictStrategy") && method_name == "length"
            )
        }),
        "IndirectCall family must be DictStrategy::length, got {family:?}\n{}",
        caller.dump()
    );
    let recv = call_args
        .first()
        .unwrap_or_else(|| panic!("dyn length call must pass a receiver\n{}", caller.dump()));
    assert_ne!(
        FunctionGraph::concretetype_of(recv),
        ConcreteType::Void,
        "dyn call receiver must not be Void\n{}",
        caller.dump()
    );
    let recv_kind = var_kind(&caller, call_block, recv).unwrap_or_else(|| {
        panic!(
            "dyn call receiver has no kind (var={recv:?})\n{}",
            caller.dump()
        )
    });
    let (callee_kind, callee_ty) = first_input_kind(&callee).unwrap_or_else(|| {
        panic!(
            "kwargsdict::<Impl>::length must keep a non-Void self input\n{}",
            callee.dump()
        )
    });
    assert_eq!(
        recv_kind,
        callee_kind,
        "caller receiver kind {recv_kind} != callee first inputarg kind {callee_kind} ({callee_ty:?})\ncaller:\n{}\ncallee:\n{}",
        caller.dump(),
        callee.dump()
    );
    assert_eq!(
        recv_kind, 'r',
        "DictStrategy self is a GC instance (Ref); mixed ZST+GC family follows that kind, got {recv_kind}"
    );

    let caller_segments: Vec<String> = caller.name.split("::").map(str::to_string).collect();
    let callee_segments: Vec<String> = callee.name.split("::").map(str::to_string).collect();
    let caller_path = majit_translate::CallPath::from_segments(caller_segments);
    let callee_path = majit_translate::CallPath::from_segments(callee_segments);
    let mut callcontrol = majit_translate::codewriter::call::CallControl::new();
    callcontrol.set_struct_fields(with_shared_lowering(llbc, |ctx| {
        ctx.struct_field_registry()
    }));
    callcontrol.register_function_graph(caller_path.clone(), caller.clone());
    callcontrol.register_function_graph(callee_path.clone(), callee.clone());
    let cfg = majit_translate::GraphTransformConfig::default();
    let mut codewriter = majit_translate::codewriter::codewriter::CodeWriter::new();
    let caller_jit = std::sync::Arc::new(majit_translate::codewriter::jitcode::JitCode::new(
        "w_dict_len",
    ));
    let callee_jit = std::sync::Arc::new(majit_translate::codewriter::jitcode::JitCode::new(
        "kwargsdict_length",
    ));
    codewriter.transform_graph_to_jitcode(
        &caller,
        &caller_path,
        &mut callcontrol,
        &cfg,
        &caller_jit,
        false,
        0,
    );
    codewriter.transform_graph_to_jitcode(
        &callee,
        &callee_path,
        &mut callcontrol,
        &cfg,
        &callee_jit,
        false,
        0,
    );
    let callee_args = &callee_jit.calldescr().arg_classes;
    assert!(
        callee_args.starts_with('r'),
        "ZST length impl arg_classes must start with r (DictStrategy instance self), got {callee_args:?}\n{}",
        callee.dump()
    );
    if let Ok(path) = std::env::var("DUMP_W_DICT_LEN") {
        std::fs::write(
            format!("{path}.arg_classes"),
            format!(
                "w_dict_len recv_kind={recv_kind}\nkwargsdict::<Impl>::length arg_classes={callee_args}\n"
            ),
        )
        .expect("write arg_classes dump");
    }
}

/// `w_dict_get_strategy` is a field read of stored fat `DictStrategyRef.imp`
/// (`W_DictMultiObject.get_strategy`). The return is the pair ABI
/// (`rtuple.py` `TupleRepr`; `rclass.py` `ClassRepr.getvtable`).
#[test]
fn w_dict_get_strategy_returns_fat_pair_from_imp_field() {
    let llbc = object_llbc();
    let graph = lower_function(llbc, "w_dict_get_strategy")
        .unwrap_or_else(|err| panic!("lower w_dict_get_strategy: {err}"));
    let inputs: Vec<_> = graph
        .block(graph.startblock)
        .operations
        .iter()
        .filter_map(|op| match &op.kind {
            OpKind::Input { name, param, .. } => Some((name.as_str(), *param)),
            _ => None,
        })
        .collect();
    assert!(
        inputs.iter().any(|(name, _)| *name == "ret_len_slot"),
        "fat-dyn return takes a trailing metadata slot; inputs={inputs:?}\n{}",
        graph.dump()
    );
    let mut saw_fat_data = false;
    let mut saw_fat_meta = false;
    let mut saw_meta_store = false;
    for block in &graph.blocks {
        for op in &block.operations {
            match &op.kind {
                OpKind::FieldRead { field, .. }
                    if field.name == "imp" && field.vec_part == Some(VecFieldPart::FatData) =>
                {
                    saw_fat_data = true;
                }
                OpKind::FieldRead { field, ty, .. }
                    if field.name == "imp"
                        && field.vec_part == Some(VecFieldPart::FatMeta)
                        && *ty == ValueType::Int =>
                {
                    saw_fat_meta = true;
                }
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if segments.last().map(String::as_str) == Some("ll_dyn_meta_slot_store") => {
                    saw_meta_store = true;
                }
                _ => {}
            }
        }
    }
    assert!(
        saw_fat_data && saw_fat_meta && saw_meta_store,
        "getter must load imp as {{FatData, FatMeta}} and store the vtable word; \
         data={saw_fat_data} meta={saw_fat_meta} store={saw_meta_store}\n{}",
        graph.dump()
    );
    let segments: Vec<String> = graph.name.split("::").map(str::to_string).collect();
    let path = majit_translate::CallPath::from_segments(segments);
    let mut callcontrol = majit_translate::codewriter::call::CallControl::new();
    callcontrol.set_struct_fields(with_shared_lowering(llbc, |ctx| {
        ctx.struct_field_registry()
    }));
    callcontrol.register_function_graph(path.clone(), graph.clone());
    let mut codewriter = majit_translate::codewriter::codewriter::CodeWriter::new();
    let jitcode = std::sync::Arc::new(majit_translate::codewriter::jitcode::JitCode::new(
        "w_dict_get_strategy",
    ));
    let cfg = majit_translate::GraphTransformConfig::default();
    codewriter.transform_graph_to_jitcode(
        &graph,
        &path,
        &mut callcontrol,
        &cfg,
        &jitcode,
        false,
        0,
    );
}

fn producer(graph: &FunctionGraph, var_id: u64) -> Option<(BlockId, &SpaceOperation)> {
    graph.blocks.iter().find_map(|block| {
        block
            .operations
            .iter()
            .find(|op| {
                op.result
                    .as_ref()
                    .is_some_and(|result| result.id() == var_id)
            })
            .map(|op| (block.id, op))
    })
}

/// Trait-impl graph whose `FUNC.RESULT` is `return_type`, with a Ref
/// receiver plus `extra_args` Ref formals.
fn trait_method_graph(name: &str, extra_args: usize, return_type: &str) -> FunctionGraph {
    let mut graph = FunctionGraph::new(name);
    graph
        .push_op_var(
            graph.startblock,
            OpKind::Input {
                name: "self".into(),
                ty: ValueType::Ref(None),
                class_root: None,
                param: None,
            },
            true,
        )
        .unwrap();
    for i in 0..extra_args {
        graph
            .push_op_var(
                graph.startblock,
                OpKind::Input {
                    name: format!("a{i}"),
                    ty: ValueType::Ref(None),
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
    }
    graph.set_return(graph.startblock, None);
    graph.with_return_type(return_type)
}

/// Dyn-vtable residual of a trait method whose caller still carries the
/// front-end unit/GC-reference `Ref` shell. `family_key` is cleared the
/// way `lower_indirect_calls` leaves it; `graphs` is the family witness.
fn transform_indirect_vtable_residual_graph(
    trait_root: &str,
    method: &str,
    impl_type: &str,
    extra_args: usize,
    callee: FunctionGraph,
) -> (char, char, usize) {
    let mut cc = CallControl::new();
    cc.register_trait_method(method, Some(trait_root), impl_type, callee);
    let family = cc.all_impls_for_indirect(trait_root, method);
    assert_eq!(family.len(), 1);

    let mut graph = FunctionGraph::new("caller");
    let bb = graph.startblock;
    let funcptr = graph.alloc_value_var_with_type(ConcreteType::Signed);
    let args: Vec<_> = (0..=extra_args)
        .map(|_| graph.alloc_value_var_with_type(ConcreteType::GcRef))
        .collect();
    let result = graph.alloc_value_var_with_type(ConcreteType::GcRef);
    graph.block_mut(bb).operations.push(SpaceOperation {
        result: Some(result),
        kind: OpKind::IndirectCall {
            funcptr,
            args,
            graphs: Some(family),
            family_key: None,
            result_ty: ValueType::Ref(None),
        },
    });
    graph.set_return(bb, None);

    let config = GraphTransformConfig::default();
    let mut transformer = Transformer::new(&config).with_callcontrol(&mut cc);
    let transformed = transformer.transform(&graph);
    transformed
        .graph
        .block(bb)
        .operations
        .iter()
        .find_map(|op| match &op.kind {
            OpKind::CallResidual {
                funcptr: CallFuncPtr::Value(_),
                descriptor,
                result_kind,
                indirect_targets: None,
                ..
            } => Some((*result_kind, descriptor.result_type, descriptor.result_size)),
            _ => None,
        })
        .expect("indirect call lowered to a residual")
}

fn transform_indirect_vtable_residual(
    method: &str,
    extra_args: usize,
    return_type: &str,
) -> (char, char, usize) {
    transform_indirect_vtable_residual_graph(
        "Store",
        method,
        "IdentityStore",
        extra_args,
        trait_method_graph("IdentityStore::method", extra_args, return_type),
    )
}

/// `fn(&self, ...) -> ()` trait method: the unit `()` shell is Ref on the
/// call, `FUNC.RESULT` is Void, residual is `_v` with `result_size` 0.
#[test]
fn indirect_unit_trait_method_residual_is_void() {
    let (result_kind, result_type, result_size) =
        transform_indirect_vtable_residual("store", 3, "()");
    assert_eq!(result_kind, 'v');
    assert_eq!(result_type, 'v');
    assert_eq!(result_size, 0);
}

/// A trait method returning a GC reference (`ref` token) stays a Ref
/// residual.
#[test]
fn indirect_gcref_trait_method_residual_stays_ref() {
    let (result_kind, result_type, result_size) =
        transform_indirect_vtable_residual("load", 2, "ref");
    assert_eq!(result_kind, 'r');
    assert_eq!(result_type, 'r');
    assert_eq!(result_size, 8);
}

/// MIR-built `IdentityDictStrategy::setitem(&self, ...) -> ()` declares
/// Void `FUNC.RESULT`; an indirect vtable residual through that graph is
/// `_v` with `result_size` 0.
#[test]
fn mir_identity_dict_setitem_declares_void_and_indirect_residual_is_void() {
    let llbc = object_llbc();
    let program = build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        std::slice::from_ref(llbc),
        HostStaticAddrs::default(),
        &["identitydict"],
        &["setitem"],
    )
    .expect("build DictStrategy::setitem graphs");
    let setitems: Vec<_> = program
        .functions
        .iter()
        .map(|function| {
            (
                function.name.as_str(),
                function.self_ty_root.as_deref(),
                function.trait_root.as_deref(),
                function.return_type.clone(),
            )
        })
        .collect();
    let func = program
        .functions
        .iter()
        .find(|function| {
            function.name == "setitem"
                && function.trait_root.as_deref() == Some("DictStrategy")
                && function
                    .self_ty_root
                    .as_deref()
                    .is_some_and(|owner| owner.ends_with("IdentityDictStrategy"))
        })
        .unwrap_or_else(|| panic!("IdentityDictStrategy::setitem not in {setitems:?}"));
    assert_eq!(
        func.return_type.as_deref(),
        Some("()"),
        "header FUNC.RESULT: {:?}",
        func.return_type
    );
    assert_eq!(
        func.graph().return_type.as_deref(),
        Some("()"),
        "graph FUNC.RESULT: {:?}",
        func.graph().return_type
    );
    let (result_kind, result_type, result_size) = transform_indirect_vtable_residual_graph(
        "DictStrategy",
        "setitem",
        "IdentityDictStrategy",
        3,
        func.graph().clone(),
    );
    assert_eq!(result_kind, 'v');
    assert_eq!(result_type, 'v');
    assert_eq!(result_size, 0);
}
