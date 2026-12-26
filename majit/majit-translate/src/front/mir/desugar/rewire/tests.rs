use super::is_core_result_map_err_path;

use crate::flowspace::model::Variable;

use crate::model::{CallTarget, ExitCase, ExitSwitch, FunctionGraph, LinkArg, OpKind, ValueType};

use crate::front::mir::tests::{
    OptionRecvRepr, assert_option_recv_repr, build_two_arg_combinator, count_branch_calls,
    count_method_calls, disc_site, ok_ctor_shape, option_disc_site, option_ok_or_else_site,
    push_fn_const, some_ctor_ops, some_ctor_shape,
};

fn branch_layout(disc_off: u64, payload_off: u64) -> majit_charon_reader::ullbc::TypeLayout {
    majit_charon_reader::ullbc::TypeLayout {
        size: Some(16),
        align: Some(8),
        variant_layouts: vec![
            majit_charon_reader::ullbc::VariantLayout {
                field_offsets: vec![payload_off],
                tagger: None,
            },
            majit_charon_reader::ullbc::VariantLayout {
                field_offsets: vec![payload_off],
                tagger: None,
            },
        ],
        discriminator: Some(serde_json::json!({
            "Branch": {"offset": disc_off, "int_ty": {"Signed": "I64"}}
        })),
        repr: None,
    }
}

fn graph_with_result_branch() -> (FunctionGraph, Variable) {
    let mut graph = FunctionGraph::new("result_branch");
    let entry = graph.startblock;
    let operand = graph
        .push_op_var(entry, OpKind::ConstInt(1), true)
        .expect("operand");
    let result = graph
        .push_op_var(
            entry,
            OpKind::Call {
                target: CallTarget::method("branch", Some("core::result::Result".into())),
                args: vec![LinkArg::Value(operand)],
                result_ty: ValueType::Ref(Some("core::ops::control_flow::ControlFlow".into())),
            },
            true,
        )
        .expect("branch");
    graph.set_return(entry, Some(result.clone()));
    (graph, result)
}

#[test]
fn equal_result_and_control_flow_layouts_lower_branch_to_same_as() {
    let same = branch_layout(0, 8);
    let (mut graph, _result) = graph_with_result_branch();
    let entry = graph.startblock;
    let call_idx = graph.block(entry).operations.iter().position(|op| {
        matches!(
            &op.kind,
            OpKind::Call {
                target: CallTarget::Method { name, .. },
                ..
            } if name == "branch"
        )
    });
    let call_idx = call_idx.expect("branch call");
    let kind = std::mem::replace(
        &mut graph.block_mut(entry).operations[call_idx].kind,
        OpKind::ConstInt(0),
    );
    graph.block_mut(entry).operations[call_idx].kind =
        super::rewrite_result_branch_for_layouts(kind, Some(&same), Some(&same));
    assert_eq!(count_branch_calls(&graph), 0);
    assert!(
        graph
            .blocks
            .iter()
            .flat_map(|block| block.operations.iter())
            .any(|op| { matches!(&op.kind, OpKind::UnaryOp { op, .. } if op == "same_as") }),
        "equal layouts keep the bits with same_as"
    );
}

#[test]
fn niche_result_layout_lowers_branch_as_a_discriminant_match() {
    let explicit = branch_layout(0, 8);
    let niche = branch_layout(8, 0);
    assert!(!super::type_layouts_equal(&explicit, &niche));
    let (mut graph, _result) = graph_with_result_branch();
    let entry = graph.startblock;
    let call_idx = graph
        .block(entry)
        .operations
        .iter()
        .position(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::Method { name, .. },
                    ..
                } if name == "branch"
            )
        })
        .expect("branch call");
    let kind = graph.block(entry).operations[call_idx].kind.clone();
    let kept = super::rewrite_result_branch_for_layouts(kind, Some(&explicit), Some(&niche));
    assert!(
        matches!(
            kept,
            OpKind::Call {
                target: CallTarget::Method { name, .. },
                ..
            } if name == "branch"
        ),
        "unequal layouts stay a branch call"
    );
    super::lower_result_branch_to_control_flow(&mut graph);
    assert_eq!(count_branch_calls(&graph), 0, "branch must not stay a call");
    let reads_disc = graph
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter())
        .any(|op| {
            matches!(
                &op.kind,
                OpKind::FieldRead { field, .. } if field.name == "__discriminant"
            )
        });
    assert!(reads_disc, "the match reads the Result discriminant");
    let mut ctors = Vec::new();
    for block in &graph.blocks {
        for op in &block.operations {
            if let OpKind::Call {
                target: CallTarget::SyntheticTransparentCtor { name, .. },
                ..
            } = &op.kind
            {
                ctors.push(name.clone());
            }
        }
    }
    assert!(ctors.iter().any(|name| name == "Continue"), "{ctors:?}");
    assert!(ctors.iter().any(|name| name == "Break"), "{ctors:?}");
}

#[test]
fn map_err_capture_requires_the_core_result_callee() {
    for path in [
        "core::result::<Impl>::map_err",
        "std::result::<Impl>::map_err",
        "core::result::Result::map_err",
        "std::result::Result::map_err",
    ] {
        assert!(is_core_result_map_err_path(path), "{path}");
        assert!(super::is_core_result_method(path, "map_err"), "{path}");
    }
    for path in ["result::Result::map_err", "result::<Impl>::map_err"] {
        assert!(is_core_result_map_err_path(path), "{path}");
    }
    for path in [
        "result::Result::map_err__spec____TryReserveError_PyError_closure_d34b494764821c2f",
        "core::result::<Impl>::map_err__spec_u32_TryFromIntError_fn",
    ] {
        assert!(is_core_result_map_err_path(path), "{path}");
    }
    for path in [
        "map_err",
        "Result::map_err",
        "mycrate::result::<Impl>::map_err",
        "core::result::ResultExt::<Impl>::map_err",
        "foo::bar::map_err",
    ] {
        assert!(!is_core_result_map_err_path(path), "{path}");
    }
}

#[test]
fn std_extern_path_predicates_match_exact_full_paths_only() {
    assert!(super::is_core_clone_impls_clone_path(
        "core::clone::impls::<Impl>::clone"
    ));
    assert!(!super::is_core_clone_impls_clone_path(
        "core::clone::<Impl>::clone"
    ));
    assert!(!super::is_core_clone_impls_clone_path(
        "alloc::vec::<Impl>::clone"
    ));

    assert!(super::is_core_default_path(
        "core::default::<Impl>::default"
    ));
    assert!(super::is_core_default_path(
        "core::ptr::mut_ptr::<Impl>::default"
    ));
    assert!(!super::is_core_default_path(
        "core::ptr::const_ptr::<Impl>::default"
    ));
    assert!(!super::is_core_default_path(
        "core::default::Default::default"
    ));
    assert!(!super::is_core_default_path("core::tuple::<Impl>::default"));

    assert!(super::is_core_hash_hash_path("core::hash::<Impl>::hash"));
    assert!(super::is_core_hash_hash_path(
        "core::hash::impls::<Impl>::hash"
    ));
    assert!(super::is_core_hash_hash_path("core::hash::Hash::hash"));
    assert!(!super::is_core_hash_hash_path(
        "pyre_object::rordereddict::ll_dict_hash_of"
    ));

    assert!(super::is_core_build_hasher_build_hasher_path(
        "core::hash::<Impl>::build_hasher"
    ));
    assert!(super::is_core_build_hasher_build_hasher_path(
        "core::hash::BuildHasherDefault::<Impl>::build_hasher"
    ));
    assert!(!super::is_core_build_hasher_build_hasher_path(
        "std::collections::hash::map::<Impl>::build_hasher"
    ));

    assert!(super::is_core_hasher_finish_path(
        "core::hash::<Impl>::finish"
    ));
    assert!(super::is_core_hasher_finish_path(
        "core::hash::Hasher::finish"
    ));
    assert!(!super::is_core_hasher_finish_path(
        "core::hash::<Impl>::hash"
    ));

    assert!(super::is_alloc_string_default_path(
        "alloc::string::<Impl>::default"
    ));
    assert!(super::is_alloc_string_default_path(
        "alloc::string::String::default"
    ));
    assert!(!super::is_alloc_string_default_path(
        "alloc::string::<Impl>::new"
    ));
    assert!(super::is_alloc_string_new_path(
        "alloc::string::<Impl>::new"
    ));
    assert!(super::is_alloc_string_new_path(
        "alloc::string::String::new"
    ));
    assert!(!super::is_alloc_string_new_path(
        "alloc::string::<Impl>::from"
    ));
    assert!(!super::is_alloc_string_new_path("alloc::vec::<Impl>::new"));

    assert!(super::is_core_tuple_default_path(
        "core::tuple::<Impl>::default"
    ));
    assert!(!super::is_core_tuple_default_path(
        "core::default::<Impl>::default"
    ));
    assert!(!super::is_core_tuple_default_path(
        "core::tuple::Tuple::default"
    ));

    assert!(super::is_core_ptr_add_path(
        "core::ptr::mut_ptr::<Impl>::add"
    ));
    assert!(super::is_core_ptr_add_path(
        "core::ptr::const_ptr::<Impl>::add"
    ));
    assert!(super::is_core_ptr_add_path(
        "core::ptr::mut_ptr::{impl#0}::add"
    ));
    assert!(super::is_core_ptr_add_path(
        "std::ptr::mut_ptr::<Impl>::add"
    ));
    assert!(!super::is_core_ptr_add_path(
        "core::ptr::mut_ptr::<Impl>::wrapping_add"
    ));
    assert!(!super::is_core_ptr_add_path(
        "core::ptr::mut_ptr::<Impl>::offset"
    ));
    assert!(!super::is_core_ptr_add_path(
        "pyre_interpreter::objspace::descroperation::add"
    ));
    assert!(!super::is_core_ptr_add_path(
        "core::ops::arith::<Impl>::add"
    ));
    assert!(!super::is_core_ptr_add_path(
        "foo::ptr::mut_ptr::<Impl>::add"
    ));
    assert!(super::is_core_ptr_sub_path(
        "core::ptr::mut_ptr::<Impl>::sub"
    ));
    assert!(super::is_core_ptr_sub_path(
        "core::ptr::const_ptr::<Impl>::sub"
    ));
    assert!(!super::is_core_ptr_sub_path(
        "core::ptr::mut_ptr::<Impl>::add"
    ));

    assert!(super::is_core_ptr_offset_from_path(
        "core::ptr::mut_ptr::<Impl>::offset_from"
    ));
    assert!(super::is_core_ptr_offset_from_path(
        "core::ptr::const_ptr::<Impl>::offset_from"
    ));
    assert!(super::is_core_ptr_offset_from_path(
        "core::ptr::mut_ptr::<Impl>::offset_from::<*mut u8>"
    ));
    assert!(!super::is_core_ptr_offset_from_path(
        "core::ptr::mut_ptr::<Impl>::offset"
    ));
    assert!(!super::is_core_ptr_add_path(
        "core::ptr::mut_ptr::<Impl>::offset_from"
    ));

    assert!(super::is_core_ptr_write_path("core::ptr::write"));
    assert!(super::is_core_ptr_write_path("core::ptr::write::<usize>"));
    assert!(super::is_core_ptr_write_path(
        "core::ptr::mut_ptr::<Impl>::write"
    ));
    assert!(super::is_core_ptr_write_path(
        "core::ptr::mut_ptr::<Impl>::write::<usize>"
    ));
    assert!(!super::is_core_ptr_write_path("core::ptr::write_unaligned"));
    assert!(!super::is_core_ptr_write_path("core::ptr::write_bytes"));

    assert!(super::is_alloc_vec_new_segments(&[
        "alloc".into(),
        "vec".into(),
        "<Impl>".into(),
        "new".into(),
    ]));
    assert!(super::is_alloc_vec_new_segments(&[
        "alloc".into(),
        "vec".into(),
        "Vec".into(),
        "new".into(),
    ]));
    assert!(!super::is_alloc_vec_new_segments(&[
        "alloc".into(),
        "vec".into(),
        "<Impl>".into(),
        "with_capacity".into(),
    ]));
}

#[test]
fn result_map_lowers_to_discriminant_switch() {
    let (mut graph, result) = build_two_arg_combinator("map");
    let rewritten = super::rewire_disc_combinator_sites(
        &mut graph,
        &[disc_site(super::DiscCombinator::ResultMap, result)],
        crate::ErrorCarrierSpec::default(),
    );
    assert_eq!(rewritten, 1);
    assert_eq!(count_method_calls(&graph, "map"), 0);
    assert_eq!(count_method_calls(&graph, "call_once"), 1);
    assert_eq!(graph.blocks[graph.startblock.0].exits.len(), 2);
}

#[test]
fn option_filter_lowers_to_discriminant_and_predicate_switch() {
    let mut graph = FunctionGraph::new("test_filter");
    let a = graph.startblock;
    let recv = graph.push_op_var(a, OpKind::ConstInt(0), true).unwrap();
    let env = graph.push_op_var(a, OpKind::ConstInt(7), true).unwrap();
    let result = graph
        .push_op_var(
            a,
            OpKind::Call {
                target: CallTarget::method("filter", Some("Option".into())),
                args: crate::model::call_args(vec![recv, env]),
                result_ty: ValueType::Ref(None),
            },
            true,
        )
        .unwrap();
    let (b, _) = graph.create_block_with_arg_vars(1);
    graph.set_return(b, None);
    graph.set_goto(a, b, vec![result.clone()]);
    let rewritten = super::rewire_disc_combinator_sites(
        &mut graph,
        &[option_disc_site(
            super::DiscCombinator::OptionFilter,
            result,
        )],
        crate::ErrorCarrierSpec::default(),
    );
    assert_eq!(rewritten, 1);
    assert_eq!(count_method_calls(&graph, "filter"), 0);
    assert_eq!(count_method_calls(&graph, "call_once"), 1);
    assert_eq!(graph.blocks[graph.startblock.0].exits.len(), 2);
    let pred_branches = graph
        .blocks
        .iter()
        .filter(|block| block.exits.len() == 2 && block.id != graph.startblock)
        .count();
    assert_eq!(pred_branches, 1, "the Some arm switches on the predicate");
}

/// `Option::map(opt, named_fn)`: switch on the option tag, call `f` on
/// the payload, wrap `Some`. A function item is a direct `FunctionPath`,
/// not `call_once`.
#[test]
fn option_map_fn_item_lowers_to_discriminant_and_direct_call() {
    let (mut graph, result) = build_two_arg_combinator("map");
    let mut site = option_disc_site(super::DiscCombinator::OptionMap, result);
    site.call_once_owner = String::new();
    site.fn_item_segments = Some(["test", "copy"].map(str::to_string).to_vec());
    site.call_result_ty = ValueType::Int;
    site.result_payload1_ty = ValueType::Int;
    let rewritten = super::rewire_disc_combinator_sites(
        &mut graph,
        &[site],
        crate::ErrorCarrierSpec::default(),
    );
    assert_eq!(rewritten, 1);
    assert_eq!(count_method_calls(&graph, "map"), 0);
    assert_eq!(count_method_calls(&graph, "call_once"), 0);
    let fn_calls = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if segments.last().map(String::as_str) == Some("copy")
            )
        })
        .count();
    assert_eq!(fn_calls, 1);
    assert_eq!(graph.blocks[graph.startblock.0].exits.len(), 2);
    let some_ctors = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::SyntheticTransparentCtor { name, .. },
                    ..
                } if name == "Some"
            )
        })
        .count();
    assert_eq!(some_ctors, 1, "Some arm rebuilds Some(f(x))");
    let (_, called) = some_ctor_ops(&graph);
    assert_eq!(called, 0, "Some is not a residual constructor call");
}

/// Scoped `Result<T, carrier>` a combinator arm keeps as data.
///
/// The suffix keys the shells `catch_and_rewrap` rebuilds
/// (`exceptiontransform.py` `transform_completely`). `payload_ty` is `T`.
fn stored_scoped_result(payload_ty: ValueType) -> super::StoredScopedResult {
    super::StoredScopedResult {
        suffix: "<*mut PyObject,PyError>".to_string(),
        payload_ty,
        ok_vsid: None,
        err_vsid: None,
    }
}

fn rewire_one_site(graph: &mut FunctionGraph, site: super::DiscCombinatorSite) {
    super::rewire_one_disc_combinator(
        graph,
        &site,
        crate::ErrorCarrierSpec::default(),
        &mut Vec::new(),
    )
    .unwrap_or_else(|err| panic!("{err}"));
    crate::front::result_exc::split_trailing_ops_off_canraise_blocks(graph);
}

fn transparent_ctor_count(graph: &FunctionGraph, name: &str) -> usize {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::SyntheticTransparentCtor { name: ctor, .. },
                    ..
                } if ctor == name
            )
        })
        .count()
}

fn block_builds(graph: &FunctionGraph, block: crate::model::BlockId, name: &str) -> bool {
    graph.blocks[block.0].operations.iter().any(|op| {
        matches!(
            &op.kind,
            OpKind::Call {
                target: CallTarget::SyntheticTransparentCtor { name: ctor, .. },
                ..
            } if ctor == name
        )
    })
}

fn assert_no_live_marker(graph: &FunctionGraph) {
    let live = graph.blocks.iter().any(|block| {
        block
            .operations
            .iter()
            .any(|op| matches!(op.kind, OpKind::Live { .. }))
    });
    assert!(
        !live,
        "the liveness marker that keeps Err.__pos_0 (liveness.py compute_liveness) must not remain"
    );
}

fn pos0_owner(op: &crate::model::SpaceOperation) -> Option<&str> {
    match &op.kind {
        OpKind::FieldWrite { field, .. } if field.name == "__pos_0" => field.owner_root.as_deref(),
        _ => None,
    }
}

/// `call` sits on `LastException`. Its normal successor rebuilds `Ok(T)`
/// and its exception successor rebuilds `Err` (`flowcontext.py`
/// `guessexception`). Both shells meet at `join_variant`.
fn assert_catch_and_rewrap(
    graph: &FunctionGraph,
    leaf: &str,
    payload_ty: &ValueType,
    join_variant: &str,
) {
    let call_block = graph
        .blocks
        .iter()
        .find(|block| {
            block
                .operations
                .iter()
                .any(|op| call_leaf_is(&op.kind, leaf))
        })
        .unwrap_or_else(|| panic!("missing {leaf}"));
    assert!(
        matches!(call_block.exitswitch, Some(ExitSwitch::LastException)),
        "{leaf} must expose normal and exception successors"
    );
    let result_ty = call_block
        .operations
        .iter()
        .find_map(|op| match &op.kind {
            OpKind::Call { result_ty, .. } if call_leaf_is(&op.kind, leaf) => Some(result_ty),
            _ => None,
        })
        .expect("call result type");
    assert_eq!(
        result_ty, payload_ty,
        "{leaf} result is T after transform_completely"
    );
    let normal = call_block
        .exits
        .iter()
        .find(|link| link.exitcase.is_none())
        .expect("normal exit");
    let raising = call_block
        .exits
        .iter()
        .find(|link| link.exitcase.is_some())
        .expect("exception exit");
    assert!(
        block_builds(graph, normal.target, "Ok"),
        "normal arm rebuilds Ok"
    );
    assert!(
        block_builds(graph, raising.target, "Err"),
        "exception arm rebuilds Err"
    );
    let join = graph.blocks[normal.target.0].exits[0].target;
    assert_eq!(graph.blocks[raising.target.0].exits[0].target, join);
    assert!(
        block_builds(graph, join, join_variant),
        "the join stores the rebuilt Result inside {join_variant}"
    );
    let shell_owner = "core::result::Result<*mut PyObject,PyError>";
    let owners: Vec<&str> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(pos0_owner)
        .collect();
    assert!(
        owners
            .iter()
            .any(|owner| *owner == format!("{shell_owner}::Ok")),
        "Ok.__pos_0 keeps T: {owners:?}"
    );
    assert!(
        owners
            .iter()
            .any(|owner| *owner == format!("{shell_owner}::Err")),
        "Err.__pos_0 keeps the caught carrier: {owners:?}"
    );
    assert_no_live_marker(graph);
}

fn call_leaf_is(kind: &OpKind, leaf: &str) -> bool {
    match kind {
        OpKind::Call {
            target: CallTarget::Method { name, .. },
            ..
        } => name == leaf,
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            ..
        } => segments.last().map(String::as_str) == Some(leaf),
        _ => false,
    }
}

/// `Option::map` over a closure whose value is `Result<T, carrier>`.
/// The call is synthesized after `rewire_result_exc_call_sites`, so the
/// caller rule is this catch-and-rewrap, and `Some` stores the shell.
#[test]
fn stored_scoped_result_option_map_closure_rewraps() {
    let (mut graph, result) = build_two_arg_combinator("map");
    let payload_ty = ValueType::Ref(None);
    let mut site = option_disc_site(super::DiscCombinator::OptionMap, result);
    site.call_result_ty = ValueType::Ref(Some(
        "core::result::Result<*mut PyObject,PyError>".to_string(),
    ));
    site.result_payload1_ty = site.call_result_ty.clone();
    site.stored_scoped_result = Some(stored_scoped_result(payload_ty.clone()));
    rewire_one_site(&mut graph, site);
    assert_eq!(count_method_calls(&graph, "map"), 0);
    assert_eq!(count_method_calls(&graph, "call_once"), 1);
    assert_eq!(transparent_ctor_count(&graph, "Ok"), 1);
    assert_eq!(transparent_ctor_count(&graph, "Err"), 1);
    assert_eq!(transparent_ctor_count(&graph, "Some"), 1);
    assert_catch_and_rewrap(&graph, "call_once", &payload_ty, "Some");
}

/// Same store, function item: the decision is the scoped-Result value,
/// not the `call_once` spelling (`description.py` `FunctionDesc`).
#[test]
fn stored_scoped_result_option_map_fn_item_rewraps() {
    let (mut graph, result) = build_two_arg_combinator("map");
    let payload_ty = ValueType::Ref(None);
    let mut site = option_disc_site(super::DiscCombinator::OptionMap, result);
    site.call_once_owner = String::new();
    site.fn_item_segments = Some(["test", "copy"].map(str::to_string).to_vec());
    site.call_result_ty = ValueType::Ref(Some(
        "core::result::Result<*mut PyObject,PyError>".to_string(),
    ));
    site.result_payload1_ty = site.call_result_ty.clone();
    site.stored_scoped_result = Some(stored_scoped_result(payload_ty.clone()));
    rewire_one_site(&mut graph, site);
    assert_eq!(count_method_calls(&graph, "call_once"), 0);
    assert_eq!(transparent_ctor_count(&graph, "Ok"), 1);
    assert_eq!(transparent_ctor_count(&graph, "Err"), 1);
    assert_eq!(transparent_ctor_count(&graph, "Some"), 1);
    assert_catch_and_rewrap(&graph, "copy", &payload_ty, "Some");
}

/// No stored scoped Result: `Option::map` stays a plain call inside `Some`.
#[test]
fn stored_scoped_result_option_map_plain_call_is_not_rewrapped() {
    let (mut graph, result) = build_two_arg_combinator("map");
    let mut site = option_disc_site(super::DiscCombinator::OptionMap, result);
    let shell_ty = ValueType::Ref(Some(
        "core::result::Result<*mut PyObject,PyError>".to_string(),
    ));
    site.call_result_ty = shell_ty.clone();
    site.result_payload1_ty = shell_ty.clone();
    rewire_one_site(&mut graph, site);
    assert!(
        graph
            .blocks
            .iter()
            .all(|block| !matches!(block.exitswitch, Some(ExitSwitch::LastException))),
        "a value call has no exception edge"
    );
    assert_eq!(transparent_ctor_count(&graph, "Ok"), 0);
    assert_eq!(transparent_ctor_count(&graph, "Err"), 0);
    assert_eq!(transparent_ctor_count(&graph, "Some"), 1);
    let call_block = graph
        .blocks
        .iter()
        .find(|block| {
            block
                .operations
                .iter()
                .any(|op| call_leaf_is(&op.kind, "call_once"))
        })
        .expect("call_once");
    let result_ty = call_block.operations.iter().find_map(|op| match &op.kind {
        OpKind::Call { result_ty, .. } if call_leaf_is(&op.kind, "call_once") => Some(result_ty),
        _ => None,
    });
    assert_eq!(result_ty, Some(&shell_ty));
}

/// `Result::map` whose `Ok` payload is itself a scoped Result. The outer
/// `Ok` stores the rebuilt shell; the receiver's `Err` arm is unchanged.
#[test]
fn stored_scoped_result_result_map_rewraps() {
    let (mut graph, result) = build_two_arg_combinator("map");
    let payload_ty = ValueType::Ref(None);
    let mut site = disc_site(super::DiscCombinator::ResultMap, result);
    site.call_result_ty = ValueType::Ref(Some(
        "core::result::Result<*mut PyObject,PyError>".to_string(),
    ));
    site.result_payload0_ty = site.call_result_ty.clone();
    site.stored_scoped_result = Some(stored_scoped_result(payload_ty.clone()));
    rewire_one_site(&mut graph, site);
    assert_eq!(transparent_ctor_count(&graph, "Ok"), 2);
    assert_eq!(transparent_ctor_count(&graph, "Err"), 2);
    assert_catch_and_rewrap(&graph, "call_once", &payload_ty, "Ok");
}

/// `Option::ok_or_else` whose error closure returns a scoped Result.
/// `Some` is the outer `Ok`; the `None` arm catch-and-rewraps into `Err`.
#[test]
fn stored_scoped_result_ok_or_else_rewraps() {
    let (mut graph, result) = build_two_arg_combinator("ok_or_else");
    let payload_ty = ValueType::Ref(None);
    let mut site = option_ok_or_else_site(result);
    site.call_result_ty = ValueType::Ref(Some(
        "core::result::Result<*mut PyObject,PyError>".to_string(),
    ));
    site.result_payload1_ty = site.call_result_ty.clone();
    site.stored_scoped_result = Some(stored_scoped_result(payload_ty.clone()));
    rewire_one_site(&mut graph, site);
    assert_eq!(transparent_ctor_count(&graph, "Ok"), 2);
    assert_eq!(transparent_ctor_count(&graph, "Err"), 2);
    assert_catch_and_rewrap(&graph, "call_once", &payload_ty, "Err");
}

/// A constructor builds the shell. It does not raise, so the stored-result
/// flag must not install `LastException` (`exceptiontransform.py`
/// `transform_completely` is for a call).
#[test]
fn stored_scoped_result_constructor_is_not_rewrapped() {
    let (mut graph, result) = build_two_arg_combinator("map");
    let mut site = option_disc_site(super::DiscCombinator::OptionMap, result);
    site.call_once_owner = String::new();
    site.fn_item_segments = Some(
        ["core", "option", "Option", "Some"]
            .map(str::to_string)
            .to_vec(),
    );
    site.fn_item_ctor = Some(some_ctor_shape());
    site.stored_scoped_result = Some(stored_scoped_result(ValueType::Ref(None)));
    rewire_one_site(&mut graph, site);
    assert!(
        graph
            .blocks
            .iter()
            .all(|block| !matches!(block.exitswitch, Some(ExitSwitch::LastException))),
        "a constructor arm does not raise"
    );
    // The mapped payload and the result of `map`.
    assert_eq!(transparent_ctor_count(&graph, "Some"), 2);
    assert_eq!(transparent_ctor_count(&graph, "Ok"), 0);
    assert_eq!(transparent_ctor_count(&graph, "Err"), 0);
}

fn path_call_count(graph: &FunctionGraph, leaf: &str) -> usize {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter(|op| {
            matches!(&op.kind, OpKind::Call { target, .. }
                if target.path_segments().is_some_and(|path| path.last() == Some(&leaf)))
        })
        .count()
}

/// `Option<Vec<usize>>` result: `RustVecRepr.lowleveltype` and its null.
fn set_rust_vec_result(site: &mut super::DiscCombinatorSite) {
    site.result_niche = true;
    site.result_int_null = Some(crate::model::NicheIntNull::RawAddress(Some(
        "Vec<usize>".into(),
    )));
    site.result_rust_vec_lltype = Some(super::rust_vec_header_lltype(
        majit_ir::rvec::VecItemKind::Int,
        Some("usize"),
        None,
        &Default::default(),
    ));
}

/// `Option<Vec<T>>::map` dest is the nullable header: Some is the mapped
/// header itself, None its typed null.
#[test]
fn option_map_option_of_rust_vec_dest_is_nullable_header() {
    let (mut graph, result) = build_two_arg_combinator("map");
    let mut site = option_disc_site(super::DiscCombinator::OptionMap, result);
    site.call_once_owner = String::new();
    site.fn_item_segments = Some(["test", "copy"].map(str::to_string).to_vec());
    site.call_result_ty = ValueType::Ref(None);
    set_rust_vec_result(&mut site);
    let rewritten = super::rewire_disc_combinator_sites(
        &mut graph,
        &[site],
        crate::ErrorCarrierSpec::default(),
    );
    assert_eq!(rewritten, 1);
    let (built, _) = some_ctor_ops(&graph);
    assert_eq!(built, 0, "overlay dest must not rebuild a GC Some");
    assert_eq!(path_call_count(&graph, "cast_ptr_to_int"), 0);
    assert_eq!(path_call_count(&graph, "null_raw"), 1, "typed null of None");
    // FunctionGraph::new already has returnblock with one inputarg.
    // The map dest joins at the continuation that is not start/return/except.
    let join_phi = graph
        .blocks
        .iter()
        .find(|block| {
            block.id != graph.startblock
                && block.id != graph.returnblock
                && block.id != graph.exceptblock
                && block.inputargs.len() == 1
        })
        .map(|block| &block.inputargs[0])
        .expect("map dest joins at the original continuation");
    assert_eq!(
        crate::model::FunctionGraph::concretetype_of(join_phi),
        crate::model::ConcreteType::Signed,
        "Option<Vec> map join is the overlay word, not a GC Option"
    );
}

/// `FunctionDesc.cachedgraph` gives the looked-inside combinator a
/// `map__spec_*` leaf. It is still the source `Option::map`, so its
/// `Option<Vec<T>>` result, `None` arm, and continuation stay in the int bank.
#[test]
fn specialized_option_map_fn_item_result_is_int_banked() {
    let (mut graph, result) = build_two_arg_combinator("map");
    let start = graph.startblock;
    let call = graph
        .block(start)
        .operations
        .iter()
        .position(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::Method { .. },
                    ..
                }
            )
        })
        .expect("map call");
    let (args, result_ty) = match &graph.block(start).operations[call].kind {
        OpKind::Call {
            args, result_ty, ..
        } => (args.clone(), result_ty.clone()),
        other => panic!("expected map call, got {other:?}"),
    };
    let leaf = "map__spec_PyObject__Global__copy_object_slice";
    graph.block_mut(start).operations[call].kind = OpKind::Call {
        target: CallTarget::function_path(["core", "option", "<Impl>", leaf]),
        args,
        result_ty,
    };
    assert_eq!(
        super::DiscCombinator::from_method(
            leaf,
            2,
            Some("core::option::<Impl>::map__spec_PyObject__Global__copy_object_slice"),
        ),
        Some(super::DiscCombinator::OptionMap)
    );

    let mut site = option_disc_site(super::DiscCombinator::OptionMap, result);
    site.call_once_owner = String::new();
    site.fn_item_segments = Some(["test", "copy"].map(str::to_string).to_vec());
    site.call_result_ty = ValueType::Ref(None);
    set_rust_vec_result(&mut site);
    assert_eq!(
        super::rewire_disc_combinator_sites(
            &mut graph,
            &[site],
            crate::ErrorCarrierSpec::default(),
        ),
        1
    );

    assert_eq!(path_call_count(&graph, "cast_ptr_to_int"), 0);
    assert_eq!(path_call_count(&graph, "null_raw"), 1, "typed null of None");
    let join_phi = graph
        .blocks
        .iter()
        .find(|block| {
            block.id != graph.startblock
                && block.id != graph.returnblock
                && block.id != graph.exceptblock
                && block.inputargs.len() == 1
        })
        .map(|block| &block.inputargs[0])
        .expect("map result continuation");
    assert_eq!(
        crate::model::FunctionGraph::concretetype_of(join_phi),
        crate::model::ConcreteType::Signed
    );
}

#[test]
fn option_and_then_fn_result_none_uses_result_pointer_type() {
    let mut graph = FunctionGraph::new("change_option_payload_type");
    let result = graph.alloc_value_var();
    let mut site = option_disc_site(super::DiscCombinator::OptionAndThen, result);
    site.recv_niche = true;
    site.niche_null_cast = Some(("Receiver".into(), ValueType::Ref(None)));
    site.result_niche = true;
    site.result_int_null = Some(crate::model::NicheIntNull::FnPtr(Some(
        "Option<fn() -> i64>".into(),
    )));
    let start = graph.startblock;
    let none = super::emit_option_result_none(&mut graph, start, &site);
    let bk = std::rc::Rc::new(crate::annotator::bookkeeper::Bookkeeper::new());
    crate::translator::rtyper::legacy_annotator::annotate_with_bookkeeper(&graph, Some(&bk));
    crate::translator::rtyper::legacy_resolve::resolve_types(&graph, &Default::default());
    assert!(matches!(
        none.annotation.borrow().as_deref(),
        Some(crate::annotator::model::SomeValue::Ptr(_))
    ));
    assert_eq!(
        FunctionGraph::concretetype_of(&none),
        crate::model::ConcreteType::Signed
    );
    assert!(graph.block(start).operations.iter().any(|op| {
        matches!(&op.kind, OpKind::Call { target, .. }
            if target.path_segments().as_deref() == Some(&["core", "ptr", "null_fn"][..]))
    }));
    assert!(!graph.block(start).operations.iter().any(|op| {
        matches!(&op.kind, OpKind::Call { target, .. }
            if target.path_segments().is_some_and(|path| path.last() == Some(&"null_mut")))
    }));
}

#[test]
fn option_and_then_fn_arms_share_one_annotation() {
    let (mut graph, result) = build_two_arg_combinator("and_then");
    let mut site = option_disc_site(super::DiscCombinator::OptionAndThen, result);
    site.call_once_owner = String::new();
    site.fn_item_segments = Some(vec!["test".into(), "lookup".into()]);
    site.call_result_ty = ValueType::Int;
    site.result_niche = true;
    site.result_int_null = Some(crate::model::NicheIntNull::FnPtr(Some(
        "Option<fn() -> i64>".into(),
    )));
    assert_eq!(
        super::rewire_disc_combinator_sites(
            &mut graph,
            &[site],
            crate::ErrorCarrierSpec::default()
        ),
        1
    );
    let bk = std::rc::Rc::new(crate::annotator::bookkeeper::Bookkeeper::new());
    crate::translator::rtyper::legacy_annotator::annotate_with_bookkeeper(&graph, Some(&bk));
    crate::translator::rtyper::legacy_resolve::resolve_types(&graph, &Default::default());
    let mut checked = 0;
    for block in &graph.blocks {
        for link in &block.exits {
            for (arg, input) in link.args.iter().zip(&graph.block(link.target).inputargs) {
                if input
                    .concretetype()
                    .as_ref()
                    .is_some_and(FunctionGraph::lltype_is_fn_ptr)
                {
                    let source = arg.as_variable().expect("pointer arm");
                    assert_eq!(source.concretetype(), input.concretetype());
                    assert!(matches!(
                        source.annotation.borrow().as_deref(),
                        Some(crate::annotator::model::SomeValue::Ptr(_))
                    ));
                    checked += 1;
                }
            }
        }
    }
    assert_eq!(checked, 2, "{}", graph.dump());
}

/// `Option<*mut PyObject>::filter` is a nullable pointer. The tag is
/// `is_` against null, and `Some` is that pointer — not `__discriminant`
/// / `__pos_0` of the object.
#[test]
fn niche_option_filter_is_a_null_test() {
    let mut graph = FunctionGraph::new("test_niche_filter");
    let a = graph.startblock;
    let recv = graph.push_op_var(a, OpKind::ConstInt(0), true).unwrap();
    let env = graph.push_op_var(a, OpKind::ConstInt(7), true).unwrap();
    let result = graph
        .push_op_var(
            a,
            OpKind::Call {
                target: CallTarget::method("filter", Some("Option".into())),
                args: crate::model::call_args(vec![recv, env]),
                result_ty: ValueType::Ref(None),
            },
            true,
        )
        .unwrap();
    let (b, _) = graph.create_block_with_arg_vars(1);
    graph.set_return(b, None);
    graph.set_goto(a, b, vec![result.clone()]);
    let mut site = option_disc_site(super::DiscCombinator::OptionFilter, result);
    site.recv_niche = true;
    site.result_niche = true;
    site.niche_null_cast = Some(("pyobject::PyObject".into(), ValueType::Ref(None)));
    site.result_niche_null_cast = site.niche_null_cast.clone();
    let rewritten = super::rewire_disc_combinator_sites(
        &mut graph,
        &[site],
        crate::ErrorCarrierSpec::default(),
    );
    assert_eq!(rewritten, 1);
    assert_eq!(count_method_calls(&graph, "filter"), 0);
    let mut saw_disc = false;
    let mut saw_pos0 = false;
    let mut saw_is = false;
    for block in &graph.blocks {
        for op in &block.operations {
            match &op.kind {
                OpKind::FieldRead { field, .. } if field.name == "__discriminant" => {
                    saw_disc = true;
                }
                OpKind::FieldRead { field, .. } if field.name == "__pos_0" => {
                    saw_pos0 = true;
                }
                OpKind::BinOp { op, .. } if op == "is_" => saw_is = true,
                _ => {}
            }
        }
    }
    assert!(!saw_disc, "niche filter read __discriminant");
    assert!(!saw_pos0, "niche filter read __pos_0");
    assert!(saw_is, "niche filter did not null-test the pointer");
}

#[test]
fn option_ok_or_else_lowers_to_discriminant_switch() {
    let (mut graph, result) = build_two_arg_combinator("ok_or_else");
    let rewritten = super::rewire_disc_combinator_sites(
        &mut graph,
        &[option_ok_or_else_site(result)],
        crate::ErrorCarrierSpec::default(),
    );
    assert_eq!(rewritten, 1);
    assert_eq!(count_method_calls(&graph, "ok_or_else"), 0);
    assert_eq!(count_method_calls(&graph, "call_once"), 1);
    assert_eq!(graph.blocks[graph.startblock.0].exits.len(), 2);
}

/// Every `Link.args` Value must still be an op result or a block
/// inputarg after a rewrite that deletes ops (`FreshMallocs`).
fn assert_link_args_are_op_result_or_inputarg(graph: &FunctionGraph) {
    use std::collections::HashSet;
    let mut defined = HashSet::new();
    for block in &graph.blocks {
        for var in &block.inputargs {
            defined.insert(var.clone());
        }
        for op in &block.operations {
            if let Some(var) = &op.result {
                defined.insert(var.clone());
            }
        }
    }
    for block in &graph.blocks {
        for (ei, link) in block.exits.iter().enumerate() {
            for (ai, arg) in link.args.iter().enumerate() {
                let LinkArg::Value(var) = arg else {
                    continue;
                };
                assert!(
                    defined.contains(var),
                    "block {} exit[{ei}] args[{ai}] -> {} is not an op result or inputarg ({})",
                    block.id.0,
                    link.target.0,
                    var.name()
                );
            }
        }
    }
}

/// Combinator call + trailing `cast_instance`, with the original goto
/// carrying the call's own result as well as the cast. The rewrite
/// deletes both ops; the call result must not stay on `Link.args`.
#[test]
fn option_ok_or_else_trailing_cast_does_not_carry_deleted_call_result() {
    let mut graph = FunctionGraph::new("ok_or_else_trailing_cast");
    let a = graph.startblock;
    let live0 = graph.push_op_var(a, OpKind::ConstInt(1), true).unwrap();
    let live1 = graph.push_op_var(a, OpKind::ConstInt(2), true).unwrap();
    let recv = graph.push_op_var(a, OpKind::ConstInt(0), true).unwrap();
    let extra = graph.push_op_var(a, OpKind::ConstInt(7), true).unwrap();
    let call_result = graph
        .push_op_var(
            a,
            OpKind::Call {
                target: CallTarget::method("ok_or_else", Some("Option".into())),
                args: crate::model::call_args(vec![recv.clone(), extra.clone()]),
                result_ty: ValueType::Ref(None),
            },
            true,
        )
        .unwrap();
    let flow_result = graph
        .push_op_var(
            a,
            crate::model::cast_instance_call("core::result::Result", call_result.clone()),
            true,
        )
        .unwrap();
    let (b, _) = graph.create_block_with_arg_vars(6);
    graph.set_return(b, None);
    graph.set_goto(
        a,
        b,
        vec![live0, live1, recv, extra, call_result.clone(), flow_result],
    );
    let rewritten = super::rewire_disc_combinator_sites(
        &mut graph,
        &[option_ok_or_else_site(call_result)],
        crate::ErrorCarrierSpec::default(),
    );
    assert_eq!(rewritten, 1);
    assert_eq!(count_method_calls(&graph, "ok_or_else"), 0);
    assert_link_args_are_op_result_or_inputarg(&graph);
}

/// Same trailing-cast hole in `rewire_option_filter_diamond`.
#[test]
fn option_filter_trailing_cast_does_not_carry_deleted_call_result() {
    let mut graph = FunctionGraph::new("filter_trailing_cast");
    let a = graph.startblock;
    let live0 = graph.push_op_var(a, OpKind::ConstInt(1), true).unwrap();
    let recv = graph.push_op_var(a, OpKind::ConstInt(0), true).unwrap();
    let env = graph.push_op_var(a, OpKind::ConstInt(7), true).unwrap();
    let call_result = graph
        .push_op_var(
            a,
            OpKind::Call {
                target: CallTarget::method("filter", Some("Option".into())),
                args: crate::model::call_args(vec![recv.clone(), env.clone()]),
                result_ty: ValueType::Ref(None),
            },
            true,
        )
        .unwrap();
    let flow_result = graph
        .push_op_var(
            a,
            crate::model::cast_instance_call("core::option::Option", call_result.clone()),
            true,
        )
        .unwrap();
    let (b, _) = graph.create_block_with_arg_vars(5);
    graph.set_return(b, None);
    graph.set_goto(
        a,
        b,
        vec![live0, recv, env, call_result.clone(), flow_result],
    );
    let rewritten = super::rewire_disc_combinator_sites(
        &mut graph,
        &[option_disc_site(
            super::DiscCombinator::OptionFilter,
            call_result,
        )],
        crate::ErrorCarrierSpec::default(),
    );
    assert_eq!(rewritten, 1);
    assert_eq!(count_method_calls(&graph, "filter"), 0);
    assert_link_args_are_op_result_or_inputarg(&graph);
}

/// `remint_call_as_payload` replaces the call's result with a copy and
/// leaves the old identity on the goto. That identity is not a removed
/// op result; rewriting it to `flow_result` would hide a front defect.
#[test]
fn option_ok_or_else_does_not_carry_reminted_call_identity() {
    let mut graph = FunctionGraph::new("ok_or_else_reminted_identity");
    let a = graph.startblock;
    let live0 = graph.push_op_var(a, OpKind::ConstInt(1), true).unwrap();
    let recv = graph.push_op_var(a, OpKind::ConstInt(0), true).unwrap();
    let extra = graph.push_op_var(a, OpKind::ConstInt(7), true).unwrap();
    let old_identity = graph
        .push_op_var(
            a,
            OpKind::Call {
                target: CallTarget::method("ok_or_else", Some("Option".into())),
                args: crate::model::call_args(vec![recv.clone(), extra.clone()]),
                result_ty: ValueType::Ref(None),
            },
            true,
        )
        .unwrap();
    let payload = old_identity.copy();
    let op = graph.blocks[a.0]
        .operations
        .last_mut()
        .expect("ok_or_else call");
    op.result = Some(payload.clone());
    let (b, _) = graph.create_block_with_arg_vars(4);
    graph.set_return(b, None);
    graph.set_goto(a, b, vec![live0, recv, extra, old_identity.clone()]);
    let err = super::rewire_one_disc_combinator(
        &mut graph,
        &option_ok_or_else_site(payload),
        crate::ErrorCarrierSpec::default(),
        &mut Vec::new(),
    )
    .expect_err("reminted-away identity is a dangling non-removed exit arg");
    assert!(
        err.contains("undefined"),
        "decline must name the dangling var, got {err}"
    );
    assert_eq!(count_method_calls(&graph, "ok_or_else"), 1);
    let still_old = graph.blocks[a.0].exits.iter().any(|link| {
        link.args
            .iter()
            .any(|arg| matches!(arg, LinkArg::Value(v) if *v == old_identity))
    });
    assert!(
        still_old,
        "dangling remint identity must not be rewritten to flow_result"
    );
}

/// An exit arg that is not the removed combinator call (or its trailing
/// `cast_instance`) and has no def is a front defect: decline, do not
/// rewrite it to `flow_result`.
#[test]
fn option_ok_or_else_declines_dangling_non_removed_exit_arg() {
    let mut graph = FunctionGraph::new("ok_or_else_dangling_non_removed");
    let a = graph.startblock;
    let recv = graph.push_op_var(a, OpKind::ConstInt(0), true).unwrap();
    let extra = graph.push_op_var(a, OpKind::ConstInt(7), true).unwrap();
    let call_result = graph
        .push_op_var(
            a,
            OpKind::Call {
                target: CallTarget::method("ok_or_else", Some("Option".into())),
                args: crate::model::call_args(vec![recv.clone(), extra.clone()]),
                result_ty: ValueType::Ref(None),
            },
            true,
        )
        .unwrap();
    let dangling = graph.alloc_value_var();
    let (b, _) = graph.create_block_with_arg_vars(2);
    graph.set_return(b, None);
    graph.set_goto(a, b, vec![call_result.clone(), dangling.clone()]);
    let err = super::rewire_one_disc_combinator(
        &mut graph,
        &option_ok_or_else_site(call_result),
        crate::ErrorCarrierSpec::default(),
        &mut Vec::new(),
    )
    .expect_err("dangling non-removed exit arg must decline");
    assert!(
        err.contains("undefined"),
        "decline must name the dangling var, got {err}"
    );
    assert_eq!(count_method_calls(&graph, "ok_or_else"), 1);
    let still_dangling = graph.blocks[a.0].exits.iter().any(|link| {
        link.args
            .iter()
            .any(|arg| matches!(arg, LinkArg::Value(v) if *v == dangling))
    });
    assert!(
        still_dangling,
        "dangling non-removed arg must not be rewritten to flow_result"
    );
}

/// Extra-live can name a Variable defined in another block. The rewrite
/// must keep that def on `carried`; remapping it to `flow_result` unions
/// the dest phi with the combinator payload.
#[test]
fn option_ok_or_else_keeps_def_from_other_block() {
    let mut graph = FunctionGraph::new("ok_or_else_foreign_def");
    let entry = graph.startblock;
    let foreign = graph
        .push_op_var(entry, OpKind::ConstInt(99), true)
        .unwrap();
    let (a, _) = graph.create_block_with_arg_vars(0);
    graph.set_goto(entry, a, Vec::<Variable>::new());
    let recv = graph.push_op_var(a, OpKind::ConstInt(0), true).unwrap();
    let extra = graph.push_op_var(a, OpKind::ConstInt(7), true).unwrap();
    let call_result = graph
        .push_op_var(
            a,
            OpKind::Call {
                target: CallTarget::method("ok_or_else", Some("Option".into())),
                args: crate::model::call_args(vec![recv.clone(), extra.clone()]),
                result_ty: ValueType::Ref(None),
            },
            true,
        )
        .unwrap();
    let (b, _) = graph.create_block_with_arg_vars(2);
    graph.set_return(b, None);
    graph.set_goto(a, b, vec![foreign.clone(), call_result.clone()]);
    let rewritten = super::rewire_disc_combinator_sites(
        &mut graph,
        &[option_ok_or_else_site(call_result)],
        crate::ErrorCarrierSpec::default(),
    );
    assert_eq!(rewritten, 1);
    assert_eq!(count_method_calls(&graph, "ok_or_else"), 0);
    assert_link_args_are_op_result_or_inputarg(&graph);
    let still_carries_foreign = graph.blocks.iter().any(|block| {
        block.exits.iter().any(|link| {
            link.args
                .iter()
                .any(|arg| matches!(arg, LinkArg::Value(v) if *v == foreign))
        })
    });
    assert!(
        still_carries_foreign,
        "def from another block must stay on Link.args"
    );
}

/// Production `get_attr` / `simplequeue_get`: tail-return `ok_or_else` joins
/// a merged returnblock with another Result tail. After the combinator
/// rewrite every Link.args Value still has a def (`FreshMallocs`).
#[test]
fn option_ok_or_else_merged_return_has_no_undefined_link_args() {
    let mut graph = FunctionGraph::new("ok_or_else_merged_return");
    let entry = graph.startblock;
    let flag = graph
        .push_op_var(entry, OpKind::ConstBool(true), true)
        .unwrap();
    let (a, _) = graph.create_block_with_arg_vars(0);
    let (b, _) = graph.create_block_with_arg_vars(0);
    let (merge, _) = graph.create_block_with_arg_vars(1);
    graph.set_return(merge, None);
    graph.set_branch(
        entry,
        flag,
        a,
        Vec::<Variable>::new(),
        b,
        Vec::<Variable>::new(),
    );
    let recv = graph.push_op_var(a, OpKind::ConstInt(0), true).unwrap();
    let env = graph.push_op_var(a, OpKind::ConstInt(7), true).unwrap();
    let call_result = graph
        .push_op_var(
            a,
            OpKind::Call {
                target: CallTarget::method("ok_or_else", Some("Option".into())),
                args: crate::model::call_args(vec![recv, env]),
                result_ty: ValueType::Ref(Some("result::Result<*mut PyObject,PyError>".into())),
            },
            true,
        )
        .unwrap();
    graph.set_goto(a, merge, vec![call_result.clone()]);
    let sibling = graph
        .push_op_var(
            b,
            OpKind::Call {
                target: CallTarget::function_path(["sibling"]),
                args: vec![],
                result_ty: ValueType::Ref(Some("result::Result<*mut PyObject,PyError>".into())),
            },
            true,
        )
        .unwrap();
    graph.set_goto(b, merge, vec![sibling]);
    let rewritten = super::rewire_disc_combinator_sites(
        &mut graph,
        &[option_ok_or_else_site(call_result)],
        crate::ErrorCarrierSpec::default(),
    );
    assert_eq!(rewritten, 1);
    assert_eq!(count_method_calls(&graph, "ok_or_else"), 0);
    assert_link_args_are_op_result_or_inputarg(&graph);
}

/// Production `_orig_parse_format` body: combinator rewrite must not
/// leave a deleted op result on `Link.args` (`FreshMallocs`).
#[test]
fn orig_parse_format_link_args_are_defined() {
    let llbc = crate::test_support::load_ullbc(crate::runtime_names::artifacts::INTERPRETER_ULLBC);
    let spec = crate::ErrorCarrierSpec {
        carrier_path: "pyre_interpreter::error::PyError",
        carrier_class: "",
        carrier_wrappers: &[],
        to_exc_object: Some(&["pyre_interpreter", "error", "pyerror_to_exc_object"]),
        from_exc_object: Some(("PyError", "from_exc_object")),
    };
    let name = if llbc.local_fn("_orig_parse_format").is_some() {
        "_orig_parse_format"
    } else {
        "parse_format"
    };
    let graph = crate::test_support::lower_function_with_static_addrs(
        llbc,
        name,
        crate::HostStaticAddrs {
            error_carrier: spec,
            ..Default::default()
        },
    )
    .unwrap_or_else(|err| panic!("lower {name}: {err:?}"));
    assert_link_args_are_op_result_or_inputarg(&graph);
    crate::translator::rtyper::legacy_annotator::annotate(&graph);
}

fn option_ok_or_family_site(
    kind: super::DiscCombinator,
    result_var: Variable,
) -> super::DiscCombinatorSite {
    let mut site = option_disc_site(kind, result_var);
    site.result_owner = "core::result::Result".into();
    site.result_tag0_owner = "core::result::Result::Ok".into();
    site.result_tag1_owner = "core::result::Result::Err".into();
    site.result_payload0_ty = ValueType::Ref(None);
    site.result_payload1_ty = ValueType::Ref(None);
    if kind == super::DiscCombinator::OptionOkOrElse {
        site.call_result_ty = ValueType::Ref(None);
    }
    site
}

fn check_option_ok_or_family_repr(kind: super::DiscCombinator, method: &str, repr: OptionRecvRepr) {
    let (mut graph, result) = build_two_arg_combinator(method);
    let mut site = option_ok_or_family_site(kind, result);
    match repr {
        OptionRecvRepr::PointerNiche => {
            site.recv_niche = true;
            site.niche_null_cast = Some(("pyobject::PyObject".into(), ValueType::Ref(None)));
        }
        OptionRecvRepr::ScalarNiche => {
            site.scalar_niche = true;
            site.recv_owner = "core::option::Option<NonZeroUsize>".into();
            site.payload1_ty = ValueType::Unsigned;
        }
        OptionRecvRepr::Aggregate => {}
    }
    let rewritten = super::rewire_disc_combinator_sites(
        &mut graph,
        &[site],
        crate::ErrorCarrierSpec::default(),
    );
    assert_eq!(rewritten, 1, "{method} {repr:?} must rewrite");
    assert_eq!(
        count_method_calls(&graph, method),
        0,
        "{method} {repr:?} left a residual call"
    );
    assert_eq!(graph.blocks[graph.startblock.0].exits.len(), 2);
    assert_option_recv_repr(&graph, repr, method);
}

/// Six shapes: `ok_or` / `ok_or_else` × pointer niche / scalar niche /
/// aggregate Option.
#[test]
fn option_ok_or_family_repr_switch() {
    let kinds = [
        (super::DiscCombinator::OptionOkOr, "ok_or"),
        (super::DiscCombinator::OptionOkOrElse, "ok_or_else"),
    ];
    let reprs = [
        OptionRecvRepr::PointerNiche,
        OptionRecvRepr::ScalarNiche,
        OptionRecvRepr::Aggregate,
    ];
    for (kind, method) in kinds {
        for repr in reprs {
            check_option_ok_or_family_repr(kind, method, repr);
        }
    }
}

/// `ok_or(e)?`: the `?` reads the discriminant and switches on it in the
/// block of the call. The switch moves to the join of the two arms.
#[test]
fn option_ok_or_before_a_discriminant_switch_is_rewritten() {
    for (kind, method) in [
        (super::DiscCombinator::OptionOkOr, "ok_or"),
        (super::DiscCombinator::OptionOkOrElse, "ok_or_else"),
    ] {
        let mut graph = FunctionGraph::new("test_ok_or_question");
        let a = graph.startblock;
        let recv = graph.push_op_var(a, OpKind::ConstInt(0), true).unwrap();
        let extra = graph.push_op_var(a, OpKind::ConstInt(7), true).unwrap();
        let result = graph
            .push_op_var(
                a,
                OpKind::Call {
                    target: CallTarget::method(method, Some("Option".into())),
                    args: crate::model::call_args(vec![recv, extra]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let disc =
            super::emit_enum_disc_read(&mut graph, a, result.clone(), "core::result::Result", None);
        let (ok, _) = graph.create_block_with_arg_vars(1);
        graph.set_return(ok, None);
        let (err, _) = graph.create_block_with_arg_vars(1);
        graph.set_return(err, None);
        graph.set_branch(a, disc, err, vec![result.clone()], ok, vec![result.clone()]);

        let rewritten = super::rewire_disc_combinator_sites(
            &mut graph,
            &[option_ok_or_family_site(kind, result)],
            crate::ErrorCarrierSpec::default(),
        );
        assert_eq!(rewritten, 1, "{method} must rewrite");
        assert_eq!(count_method_calls(&graph, method), 0);
        let arms: Vec<_> = graph.blocks[a.0].exits.iter().map(|l| l.target).collect();
        assert_eq!(arms.len(), 2);
        let joins: Vec<_> = arms
            .iter()
            .map(|arm| graph.blocks[arm.0].exits[0].target)
            .collect();
        assert_eq!(joins[0], joins[1]);
        let join = &graph.blocks[joins[0].0];
        assert!(join.operations.iter().any(|op| matches!(
            &op.kind,
            OpKind::FieldRead { base, field, .. }
                if field.name == "__discriminant" && join.inputargs.contains(base)
        )));
        let targets: Vec<_> = join.exits.iter().map(|l| l.target).collect();
        assert!(targets.contains(&ok) && targets.contains(&err));
    }
}

/// Pointer-niche `ok_or_else` of `Option<PyObjectRef>`: the None test is
/// `rnone.py` `rtype_is_None`. That `ConstNone` is the comparison RHS
/// only; it must not flow as a payload value.
/// `pairtype(NoneRepr, Repr).convert_from_to` is `inputconst(r_to, None)`,
/// the same null `option_try` `return_niche` emits.
#[test]
fn option_ok_or_else_pointer_niche_none_is_not_a_void_value() {
    let (mut graph, result) = build_two_arg_combinator("ok_or_else");
    let mut site = option_ok_or_family_site(super::DiscCombinator::OptionOkOrElse, result);
    site.recv_niche = true;
    site.niche_null_cast = Some(("pyobject::PyObject".into(), ValueType::Ref(None)));
    let rewritten = super::rewire_disc_combinator_sites(
        &mut graph,
        &[site],
        crate::ErrorCarrierSpec::default(),
    );
    assert_eq!(rewritten, 1);
    let mut const_none_vars = Vec::new();
    for block in &graph.blocks {
        for op in &block.operations {
            if matches!(op.kind, OpKind::ConstNone)
                && let Some(v) = &op.result
            {
                const_none_vars.push(v.clone());
            }
        }
    }
    assert!(!const_none_vars.is_empty(), "the None test has a ConstNone");
    for block in &graph.blocks {
        for link in &block.exits {
            for arg in &link.args {
                if let LinkArg::Value(v) = arg {
                    assert!(
                        !const_none_vars.iter().any(|c| c == v),
                        "ConstNone must not be a link value on pointer-niche ok_or_else"
                    );
                }
            }
        }
    }
}

#[test]
fn result_ok_lowers_to_some_none_switch() {
    let mut graph = FunctionGraph::new("test_result_ok");
    let a = graph.startblock;
    let recv = graph.push_op_var(a, OpKind::ConstInt(0), true).unwrap();
    let result = graph
        .push_op_var(
            a,
            OpKind::Call {
                target: CallTarget::method("ok", Some("Result".into())),
                args: crate::model::call_args(vec![recv]),
                result_ty: ValueType::Ref(None),
            },
            true,
        )
        .unwrap();
    let (b, _) = graph.create_block_with_arg_vars(1);
    graph.set_return(b, None);
    graph.set_goto(a, b, vec![result.clone()]);
    let mut site = disc_site(super::DiscCombinator::ResultOk, result);
    site.result_owner = "core::option::Option".into();
    site.result_tag1_owner = "core::option::Option::Some".into();
    let rewritten = super::rewire_disc_combinator_sites(
        &mut graph,
        &[site],
        crate::ErrorCarrierSpec::default(),
    );
    assert_eq!(rewritten, 1);
    assert_eq!(count_method_calls(&graph, "ok"), 0);
    assert_eq!(graph.blocks[graph.startblock.0].exits.len(), 2);
}

#[test]
fn result_is_ok_replaces_the_call_with_a_tag_compare() {
    let mut graph = FunctionGraph::new("test_is_ok");
    let a = graph.startblock;
    let recv = graph.push_op_var(a, OpKind::ConstInt(0), true).unwrap();
    let result = graph
        .push_op_var(
            a,
            OpKind::Call {
                target: CallTarget::method("is_ok", Some("Result".into())),
                args: crate::model::call_args(vec![recv]),
                result_ty: ValueType::Bool,
            },
            true,
        )
        .unwrap();
    let (b, _) = graph.create_block_with_arg_vars(1);
    graph.set_return(b, None);
    graph.set_goto(a, b, vec![result.clone()]);
    let rewritten = super::rewire_disc_combinator_sites(
        &mut graph,
        &[disc_site(super::DiscCombinator::ResultIsOk, result)],
        crate::ErrorCarrierSpec::default(),
    );
    assert_eq!(rewritten, 1);
    assert_eq!(count_method_calls(&graph, "is_ok"), 0);
    assert!(
        graph.blocks[a.0]
            .operations
            .iter()
            .any(|op| { matches!(&op.kind, OpKind::BinOp { op, .. } if op == "eq") })
    );
}

#[test]
fn result_and_then_lowers_to_discriminant_switch() {
    let (mut graph, result) = build_two_arg_combinator("and_then");
    let rewritten = super::rewire_disc_combinator_sites(
        &mut graph,
        &[disc_site(super::DiscCombinator::ResultAndThen, result)],
        crate::ErrorCarrierSpec::default(),
    );
    assert_eq!(rewritten, 1);
    assert_eq!(count_method_calls(&graph, "and_then"), 0);
    assert_eq!(count_method_calls(&graph, "call_once"), 1);
    assert_eq!(graph.blocks[graph.startblock.0].exits.len(), 2);
}

fn variant_ctor_name(op: &crate::model::SpaceOperation) -> Option<&str> {
    match &op.kind {
        OpKind::Call {
            target: CallTarget::SyntheticTransparentCtor { name, .. },
            ..
        } => Some(name.as_str()),
        _ => None,
    }
}

fn producer_variant_ctor<'g>(graph: &'g FunctionGraph, v: &Variable) -> Option<&'g str> {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .find_map(|op| {
            (op.result.as_ref() == Some(v))
                .then(|| variant_ctor_name(op))
                .flatten()
        })
}

/// Merge of a carrier `and_then(fn_item)`: incoming values are Result
/// shells (`Ok`/`Err` from `catch_and_rewrap`, plus `Err` rebuilt from
/// the receiver).
fn merge_slot0_variant_ctors(graph: &FunctionGraph) -> Vec<&str> {
    let merge = graph
        .blocks
        .iter()
        .find(|block| {
            block.inputargs.len() == 1
                && graph
                    .blocks
                    .iter()
                    .filter(|pred| pred.exits.iter().any(|link| link.target == block.id))
                    .count()
                    >= 2
        })
        .expect("and_then diamond merge");
    let mut names = Vec::new();
    for pred in &graph.blocks {
        for link in &pred.exits {
            if link.target != merge.id {
                continue;
            }
            let Some(arg) = link.args.first().and_then(LinkArg::as_variable) else {
                continue;
            };
            if let Some(name) = producer_variant_ctor(graph, arg) {
                names.push(name);
            }
        }
    }
    names.sort_unstable();
    names.dedup();
    names
}

fn fn_item_call_block<'g>(graph: &'g FunctionGraph, leaf: &str) -> &'g crate::model::Block {
    graph
        .blocks
        .iter()
        .find(|block| {
            block.operations.iter().any(|op| {
                matches!(
                    &op.kind,
                    OpKind::Call {
                        target: CallTarget::FunctionPath { segments, .. },
                        ..
                    } if segments.last().map(String::as_str) == Some(leaf)
                )
            })
        })
        .expect("fn-item call block")
}

fn last_exception_catch_target(block: &crate::model::Block) -> crate::model::BlockId {
    assert!(
        matches!(block.exitswitch, Some(ExitSwitch::LastException)),
        "fn-item call block must have ExitSwitch::LastException"
    );
    let catch = block
        .exits
        .iter()
        .find(|link| link.exitcase.is_some())
        .expect("LastException catch link");
    assert!(
        matches!(catch.exitcase, Some(ExitCase::ErrorCarrier)),
        "catch link is except OperationError as e (`error_carrier_exitcase`)"
    );
    catch.target
}

fn graph_reaches(
    graph: &FunctionGraph,
    start: crate::model::BlockId,
    pred: impl Fn(usize) -> bool,
) -> bool {
    let mut seen = vec![false; graph.blocks.len()];
    let mut stack = vec![start.0];
    while let Some(i) = stack.pop() {
        if seen.get(i).copied().unwrap_or(true) {
            continue;
        }
        seen[i] = true;
        if pred(i) {
            return true;
        }
        for link in &graph.blocks[i].exits {
            stack.push(link.target.0);
        }
    }
    false
}

fn block_has_err_ctor(graph: &FunctionGraph, i: usize) -> bool {
    graph.blocks[i]
        .operations
        .iter()
        .any(|op| variant_ctor_name(op) == Some("Err"))
}

fn block_has_question_const(graph: &FunctionGraph, i: usize) -> bool {
    graph.blocks[i].operations.iter().any(|op| {
        matches!(
            &op.kind,
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if segments.len() == 2 && segments[0] == "__str_const" && segments[1] == "?"
        )
    })
}

/// Carrier `Result::and_then` of a function item: the Ok arm's fn-item
/// call has `LastException` (`catch_and_rewrap`), so both the normal
/// `Ok(raw)` and the catch `Err(last_exc_value)` join as Result
/// (`annrpython.py` `unionof`). A closure `and_then` still forwards
/// `call_once`.
#[test]
fn result_and_then_carrier_fn_item_ok_arm_rebuilds_ok() {
    let (mut graph, result) = build_two_arg_combinator("and_then");
    let mut site = disc_site(super::DiscCombinator::ResultAndThen, result);
    site.call_once_owner = String::new();
    site.fn_item_segments = Some(["test", "step"].map(str::to_string).to_vec());
    site.call_result_ty = ValueType::Ref(Some("core::result::Result".into()));
    site.carrier_recv = true;
    let rewritten = super::rewire_disc_combinator_sites(
        &mut graph,
        &[site],
        crate::ErrorCarrierSpec::default(),
    );
    assert_eq!(rewritten, 1);
    assert_eq!(count_method_calls(&graph, "and_then"), 0);
    assert_eq!(count_method_calls(&graph, "call_once"), 0);
    let fn_calls = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if segments.last().map(String::as_str) == Some("step")
            )
        })
        .count();
    assert_eq!(fn_calls, 1);
    assert_eq!(merge_slot0_variant_ctors(&graph), ["Err", "Ok"]);
    let call_block = fn_item_call_block(&graph, "step");
    let catch = last_exception_catch_target(call_block);
    assert!(
        graph_reaches(&graph, catch, |i| block_has_err_ctor(&graph, i)),
        "catch link must reach the Err arm"
    );
}

/// A combinator call `result_exc` made can-raise (its result renamed to
/// the `Ok` payload), whose receiver is the `Ok`/`Err` shell pair
/// `catch_and_rewrap` rebuilt around a raising producer.
struct RaisingCombinator {
    graph: FunctionGraph,
    /// The `Ok` shell block.
    n: crate::model::BlockId,
    /// The `Err` shell block.
    e: crate::model::BlockId,
    /// The caught exception value `e` receives.
    caught_value: Variable,
    /// The combinator's normal target.
    b: crate::model::BlockId,
    /// The combinator's exception target.
    handler: crate::model::BlockId,
    call_args: Vec<LinkArg>,
}

/// `callable` is `None` for a closure env threaded as a block input, or
/// the path of a function item.  `rewrapped` builds the receiver as the
/// rebuilt shell pair; otherwise it is a plain input.  `to_exceptblock`
/// sends the exception exit to the graph's exceptblock instead of a
/// local handler.
fn raising_combinator(
    method: &str,
    callable: Option<&[&str]>,
    rewrapped: bool,
    to_exceptblock: bool,
) -> RaisingCombinator {
    use crate::model::{ExitSwitch, Link};
    let mut graph = FunctionGraph::new("test_raising_combinator");
    let p = graph.startblock;
    let env = graph.push_op_var(p, OpKind::ConstInt(7), true).unwrap();
    let (a, a_inputs) = graph.create_block_with_arg_vars(2);
    let (n, e, caught_value) = if rewrapped {
        let x = graph.alloc_value_var();
        let (n, n_inputs) = graph.create_block_with_arg_vars(2);
        let (e, e_inputs) = graph.create_block_with_arg_vars(3);
        graph.blocks[p.0]
            .operations
            .push(crate::model::SpaceOperation {
                result: Some(x.clone()),
                kind: OpKind::Call {
                    target: CallTarget::function_path(["test", "produce"]),
                    args: Vec::new(),
                    result_ty: ValueType::Int,
                },
            });
        let va = graph.alloc_value_var();
        let vb = graph.alloc_value_var();
        let mut exc = Link::new_mixed(
            vec![
                LinkArg::Value(env.clone()),
                LinkArg::Value(va.clone()),
                LinkArg::Value(vb.clone()),
            ],
            e,
            Some(crate::model::exception_exitcase()),
        );
        exc.last_exception = Some(LinkArg::Value(va));
        exc.last_exc_value = Some(LinkArg::Value(vb));
        graph.set_control_flow_metadata(
            p,
            Some(ExitSwitch::LastException),
            vec![
                Link::new_mixed(
                    vec![LinkArg::Value(x), LinkArg::Value(env.clone())],
                    n,
                    None,
                ),
                exc,
            ],
        );
        let ok = crate::front::result_exc::build_shell(
            &mut graph,
            n,
            "Ok",
            n_inputs[0].clone(),
            ValueType::Int,
            "",
            None,
            None,
        )
        .expect("Ok shell");
        graph.set_goto(n, a, vec![ok, n_inputs[1].clone()]);
        let error = graph
            .push_op_var(
                e,
                OpKind::Call {
                    target: CallTarget::function_path(["test", "from_exc_object"]),
                    args: crate::model::call_args(vec![e_inputs[2].clone()]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let err = crate::front::result_exc::build_shell(
            &mut graph,
            e,
            "Err",
            error,
            ValueType::Ref(None),
            "",
            None,
            None,
        )
        .expect("Err shell");
        graph.set_goto(e, a, vec![err, e_inputs[0].clone()]);
        (n, e, e_inputs[2].clone())
    } else {
        let recv = graph.push_op_var(p, OpKind::ConstInt(0), true).unwrap();
        graph.set_goto(p, a, vec![recv, env]);
        (p, p, graph.alloc_value_var())
    };
    let callable_var = match callable {
        Some(path) => push_fn_const(&mut graph, a, path),
        None => a_inputs[1].clone(),
    };
    let call_args = crate::model::call_args(vec![a_inputs[0].clone(), callable_var]);
    let payload = graph
        .push_op_var(
            a,
            OpKind::Call {
                target: CallTarget::method(method, Some("Result".into())),
                args: call_args.clone(),
                result_ty: ValueType::Ref(None),
            },
            true,
        )
        .unwrap();
    let (b, _) = graph.create_block_with_arg_vars(1);
    graph.set_return(b, None);
    let etype = graph.alloc_value_var();
    let evalue = graph.alloc_value_var();
    let (handler, raise_args) = if to_exceptblock {
        (
            graph.exceptblock,
            vec![
                LinkArg::Value(etype.clone()),
                LinkArg::Value(evalue.clone()),
            ],
        )
    } else {
        let (handler, _) = graph.create_block_with_arg_vars(1);
        graph.set_return(handler, None);
        (handler, vec![LinkArg::Value(evalue.clone())])
    };
    let mut raise = Link::new_mixed(
        raise_args,
        handler,
        Some(crate::model::exception_exitcase()),
    );
    raise.last_exception = Some(LinkArg::Value(etype));
    raise.last_exc_value = Some(LinkArg::Value(evalue));
    graph.set_control_flow_metadata(
        a,
        Some(ExitSwitch::LastException),
        vec![
            Link::new_mixed(vec![LinkArg::Value(payload)], b, None),
            raise,
        ],
    );
    RaisingCombinator {
        graph,
        n,
        e,
        caught_value,
        b,
        handler,
        call_args,
    }
}

/// The site of a [`raising_combinator`]: its recorded result is the
/// pre-rename shell.
fn raising_site(
    kind: super::DiscCombinator,
    fixture: &mut RaisingCombinator,
    callable: Option<&[&str]>,
    ctor: Option<super::AggregateShape>,
) -> super::DiscCombinatorSite {
    let mut site = disc_site(kind, fixture.graph.alloc_value_var());
    site.call_args = fixture.call_args.clone();
    if let Some(path) = callable {
        site.call_once_owner = String::new();
        site.fn_item_segments = Some(path.iter().map(|s| s.to_string()).collect());
    }
    if ctor.is_some() {
        site.call_result_ty = ValueType::Ref(None);
        site.result_payload0_ty = ValueType::Ref(None);
    }
    site.fn_item_ctor = ctor;
    site
}

fn rewire_raising(fixture: &mut RaisingCombinator, site: super::DiscCombinatorSite) -> usize {
    let to_exc: &[&str] = &["test", "to_exc_object"];
    super::rewire_disc_combinator_sites(
        &mut fixture.graph,
        &[site],
        crate::ErrorCarrierSpec {
            to_exc_object: Some(to_exc),
            ..Default::default()
        },
    )
}

/// Operations of the blocks reachable from the start block.
fn live_ops(graph: &FunctionGraph) -> Vec<&crate::model::SpaceOperation> {
    graph
        .iterblocks_order()
        .into_iter()
        .flat_map(|id| &graph.blocks[id.0].operations)
        .collect()
}

fn live_calls_to(graph: &FunctionGraph, leaf: &str) -> usize {
    live_ops(graph)
        .into_iter()
        .filter(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::Method { name, .. },
                ..
            } => name == leaf,
            OpKind::Call {
                target: target @ CallTarget::FunctionPath { segments, .. },
                ..
            } => {
                segments.last().map(String::as_str) == Some(leaf)
                    && crate::model::fn_const_segments(target).is_none()
            }
            OpKind::Call {
                target: CallTarget::SyntheticTransparentCtor { name, .. },
                ..
            } => name == leaf,
            _ => false,
        })
        .count()
}

/// The rebuilt shells are gone: the `Ok` block calls `callable` on the
/// payload and the `Err` block forwards the caught exception pair to the
/// combinator's exception target.
fn assert_receiver_shells_dropped(fixture: &RaisingCombinator, method: &str) {
    let graph = &fixture.graph;
    assert_eq!(live_calls_to(graph, method), 0);
    assert_eq!(live_calls_to(graph, "Err"), 0);
    assert_eq!(live_calls_to(graph, "from_exc_object"), 0);
    assert_eq!(live_calls_to(graph, "to_exc_object"), 0);
    let e = &graph.blocks[fixture.e.0];
    assert!(e.operations.is_empty());
    let [exit] = e.exits.as_slice() else {
        panic!("Err block has one exit");
    };
    assert_eq!(exit.target, fixture.handler);
    assert!(exit.exitcase.is_none());
    assert_eq!(
        exit.args,
        vec![LinkArg::Value(fixture.caught_value.clone())]
    );
}

#[test]
fn raising_result_map_drops_the_rebuilt_receiver_shells() {
    let mut fixture = raising_combinator("map", None, true, false);
    let site = raising_site(super::DiscCombinator::ResultMap, &mut fixture, None, None);
    assert_eq!(rewire_raising(&mut fixture, site), 1);
    assert_receiver_shells_dropped(&fixture, "map");
    assert_eq!(live_calls_to(&fixture.graph, "Ok"), 0);
    let n = &fixture.graph.blocks[fixture.n.0];
    assert!(n.exitswitch.is_none());
    assert_eq!(n.exits[0].target, fixture.b);
    assert_eq!(count_method_calls(&fixture.graph, "call_once"), 1);
}

#[test]
fn raising_result_map_of_a_constructor_drops_the_rebuilt_receiver_shells() {
    // `r.map(Some)` on a rebuilt receiver: `Some(x)` on the producer's
    // normal edge, the producer's exception straight to the handler.
    let path: &[&str] = &["core", "option", "Option", "Some"];
    let mut fixture = raising_combinator("map", Some(path), true, false);
    let site = raising_site(
        super::DiscCombinator::ResultMap,
        &mut fixture,
        Some(path),
        Some(some_ctor_shape()),
    );
    assert_eq!(rewire_raising(&mut fixture, site), 1);
    assert_receiver_shells_dropped(&fixture, "map");
    assert_eq!(some_ctor_ops(&fixture.graph), (1, 0));
    let n = &fixture.graph.blocks[fixture.n.0];
    assert_eq!(n.exits[0].target, fixture.b);
    assert_eq!(count_method_calls(&fixture.graph, "call_once"), 0);
}

/// The `Ok` block ends in the callable as a raising call: normal exit to
/// the combinator's normal target, exception exit to its handler.
fn assert_ok_block_raises_through_callable(fixture: &RaisingCombinator, callee: &str) {
    use crate::model::ExitSwitch;
    let n = &fixture.graph.blocks[fixture.n.0];
    assert!(matches!(n.exitswitch, Some(ExitSwitch::LastException)));
    let last = n.operations.last().expect("raising call");
    let called = match &last.kind {
        OpKind::Call {
            target: CallTarget::Method { name, .. },
            ..
        } => name.as_str(),
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            ..
        } => segments.last().map_or("", String::as_str),
        _ => "",
    };
    assert_eq!(called, callee);
    let [normal, raise] = n.exits.as_slice() else {
        panic!("raising call has two exits");
    };
    assert_eq!(normal.target, fixture.b);
    assert_eq!(
        normal.args,
        vec![LinkArg::Value(last.result.clone().unwrap())]
    );
    assert_eq!(raise.target, fixture.handler);
    assert!(raise.exitcase.is_some());
    assert_eq!(raise.args.first(), raise.last_exc_value.as_ref());
}

#[test]
fn raising_result_and_then_calls_the_closure_as_a_raising_call() {
    let mut fixture = raising_combinator("and_then", None, true, false);
    let site = raising_site(
        super::DiscCombinator::ResultAndThen,
        &mut fixture,
        None,
        None,
    );
    assert_eq!(rewire_raising(&mut fixture, site), 1);
    assert_receiver_shells_dropped(&fixture, "and_then");
    assert_ok_block_raises_through_callable(&fixture, "call_once");
}

#[test]
fn raising_and_then_copies_constant_last_exception() {
    let mut fixture = raising_combinator("and_then", None, true, false);
    let overflow = crate::model::overflowerror_exitcase();
    let last_exception = crate::model::last_exception_for_exitcase(&overflow, || {
        panic!("OverflowError last_exception is Constant(case)")
    });
    let combinator = fixture
        .graph
        .blocks
        .iter_mut()
        .find(|b| {
            b.operations.iter().any(|op| {
                matches!(
                    &op.kind,
                    OpKind::Call { target: CallTarget::Method { name, .. }, .. } if name == "and_then"
                )
            })
        })
        .expect("and_then");
    let raise = combinator
        .exits
        .iter_mut()
        .find(|link| link.last_exception.is_some())
        .expect("raise");
    let old_exc = raise.last_exception.clone();
    let old_evalue = raise.last_exc_value.clone();
    for arg in &mut raise.args {
        if Some(&*arg) == old_exc.as_ref() {
            *arg = last_exception.clone();
        }
    }
    raise.last_exception = Some(last_exception.clone());
    raise.exitcase = Some(overflow);
    let site = raising_site(
        super::DiscCombinator::ResultAndThen,
        &mut fixture,
        None,
        None,
    );
    assert_eq!(rewire_raising(&mut fixture, site), 1);
    let raise = fixture.graph.blocks[fixture.n.0]
        .exits
        .iter()
        .find(|link| link.last_exception.is_some())
        .expect("copied raise");
    assert_eq!(raise.last_exception.as_ref(), Some(&last_exception));
    assert!(matches!(raise.last_exc_value, Some(LinkArg::Value(_))));
    assert_ne!(raise.last_exc_value.as_ref(), old_evalue.as_ref());
    if let Some(evalue) = raise.last_exc_value.as_ref() {
        assert!(
            raise.args.iter().any(|arg| arg == evalue),
            "copied args carry the reminted last_exc_value"
        );
    }
    let ExitCase::Const(cv) = raise.exitcase.as_ref().expect("copied exitcase") else {
        panic!("copied raise exitcase is Const");
    };
    match raise.last_exception.as_ref() {
        Some(LinkArg::Const(c)) => assert_eq!(&c.value, cv),
        other => panic!("copied last_exception is Constant(case), got {other:?}"),
    }
}

#[test]
fn raising_result_and_then_calls_the_function_item_as_a_raising_call() {
    let path: &[&str] = &["test", "step"];
    let mut fixture = raising_combinator("and_then", Some(path), true, false);
    let site = raising_site(
        super::DiscCombinator::ResultAndThen,
        &mut fixture,
        Some(path),
        None,
    );
    assert_eq!(rewire_raising(&mut fixture, site), 1);
    assert_receiver_shells_dropped(&fixture, "and_then");
    assert_ok_block_raises_through_callable(&fixture, "step");
}

#[test]
fn raising_result_and_then_of_a_constructor_keeps_the_residual() {
    let path: &[&str] = &["core", "result", "Result", "Ok"];
    let mut fixture = raising_combinator("and_then", Some(path), true, false);
    let site = raising_site(
        super::DiscCombinator::ResultAndThen,
        &mut fixture,
        Some(path),
        Some(ok_ctor_shape()),
    );
    assert_eq!(rewire_raising(&mut fixture, site), 0);
    assert_eq!(count_method_calls(&fixture.graph, "and_then"), 1);
    assert_eq!(live_calls_to(&fixture.graph, "Err"), 1);
}

#[test]
fn raising_result_map_with_a_local_handler_keeps_the_residual() {
    // A receiver that is not a rebuilt shell pair stays a value; its
    // `Err` would reach a local handler expecting a shell.
    let mut fixture = raising_combinator("map", None, false, false);
    let site = raising_site(super::DiscCombinator::ResultMap, &mut fixture, None, None);
    assert_eq!(rewire_raising(&mut fixture, site), 0);
    assert_eq!(count_method_calls(&fixture.graph, "map"), 1);
}

/// The receiver branches on its discriminant; the `Err` arm raises the
/// carrier with `type(carrier)` and an exceptblock link. The codewriter
/// rewrites that raise to `to_exc_object`. Returns the `Ok` arm.
fn assert_err_arm_raises_to_the_exceptblock(fixture: &RaisingCombinator) -> crate::model::BlockId {
    let graph = &fixture.graph;
    let start = &graph.blocks[graph.startblock.0];
    let entry = &graph.blocks[start.exits[0].target.0];
    let arms: Vec<_> = entry.exits.iter().map(|link| link.target).collect();
    assert_eq!(arms.len(), 2);
    let err_arm = arms
        .iter()
        .map(|id| &graph.blocks[id.0])
        .find(|arm| matches!(arm.exits.as_slice(), [exit] if exit.target == graph.exceptblock))
        .expect("Err arm");
    let type_of = err_arm
        .operations
        .iter()
        .find(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if segments == &["type".to_string()]
            )
        })
        .expect("Err arm records type(carrier)");
    let OpKind::Call { args, .. } = &type_of.kind else {
        unreachable!("matched a type() call");
    };
    let carrier = args[0].as_variable().expect("type() reads the carrier");
    assert_eq!(
        err_arm.exits[0].args[0].as_variable(),
        type_of.result.as_ref()
    );
    assert_eq!(err_arm.exits[0].args[1].as_variable(), Some(carrier));
    assert!(err_arm.exits[0].exitcase.is_none());
    *arms.iter().find(|id| **id != err_arm.id).unwrap()
}

#[test]
fn raising_result_map_of_a_constructor_raises_err_to_the_exceptblock() {
    let path: &[&str] = &["core", "option", "Option", "Some"];
    let mut fixture = raising_combinator("map", Some(path), false, true);
    let site = raising_site(
        super::DiscCombinator::ResultMap,
        &mut fixture,
        Some(path),
        Some(some_ctor_shape()),
    );
    assert_eq!(rewire_raising(&mut fixture, site), 1);
    assert_eq!(count_method_calls(&fixture.graph, "map"), 0);
    assert_eq!(some_ctor_ops(&fixture.graph), (1, 0));
    let ok_arm = assert_err_arm_raises_to_the_exceptblock(&fixture);
    let ok_arm = &fixture.graph.blocks[ok_arm.0];
    assert!(ok_arm.exitswitch.is_none());
    assert_eq!(ok_arm.exits[0].target, fixture.b);
}

#[test]
fn raising_result_and_then_raises_err_to_the_exceptblock() {
    use crate::model::ExitSwitch;
    let mut fixture = raising_combinator("and_then", None, false, true);
    let site = raising_site(
        super::DiscCombinator::ResultAndThen,
        &mut fixture,
        None,
        None,
    );
    assert_eq!(rewire_raising(&mut fixture, site), 1);
    assert_eq!(count_method_calls(&fixture.graph, "and_then"), 0);
    let ok_arm = assert_err_arm_raises_to_the_exceptblock(&fixture);
    let ok_arm = &fixture.graph.blocks[ok_arm.0];
    assert!(matches!(ok_arm.exitswitch, Some(ExitSwitch::LastException)));
    let [normal, raise] = ok_arm.exits.as_slice() else {
        panic!("raising call has two exits");
    };
    assert_eq!(normal.target, fixture.b);
    assert_eq!(raise.target, fixture.graph.exceptblock);
    assert_eq!(
        raise.args,
        vec![
            raise.last_exception.clone().unwrap(),
            raise.last_exc_value.clone().unwrap()
        ]
    );
}

#[test]
fn result_unwrap_or_else_calls_on_err() {
    let (mut graph, result) = build_two_arg_combinator("unwrap_or_else");
    let rewritten = super::rewire_disc_combinator_sites(
        &mut graph,
        &[disc_site(super::DiscCombinator::ResultUnwrapOrElse, result)],
        crate::ErrorCarrierSpec::default(),
    );
    assert_eq!(rewritten, 1);
    assert_eq!(count_method_calls(&graph, "unwrap_or_else"), 0);
    assert_eq!(count_method_calls(&graph, "call_once"), 1);
}

#[test]
fn core_option_result_method_paths() {
    assert!(super::is_core_option_method(
        "core::option::<Impl>::filter",
        "filter"
    ));
    assert!(super::is_core_result_method(
        "core::result::Result::map",
        "map"
    ));
    assert!(!super::is_core_result_method(
        "core::option::<Impl>::map",
        "map"
    ));
    assert!(!super::is_core_option_method(
        "mycrate::option::<Impl>::filter",
        "filter"
    ));
    assert!(
        super::is_core_option_method("option::<Impl>::ok_or", "ok_or"),
        "crate-stripped harvest `option::<Impl>::ok_or`"
    );
    assert!(
        super::is_core_option_method(
            "core::option::<Impl>::<impl core::option::Option<v0>>::ok_or",
            "ok_or"
        ),
        "impl-identity segment between owner and leaf"
    );
    assert!(super::is_core_option_method(
        "option::Option::<impl core::option::Option<v0>>::ok_or",
        "ok_or"
    ));
    assert!(
        super::is_core_option_method("core::option::Option::<Impl>::ok_or", "ok_or"),
        "name_path `core::option::Option::<Impl>::ok_or`"
    );
    assert!(super::is_core_option_method(
        "option::Option::<Impl>::ok_or",
        "ok_or"
    ));
}

#[test]
fn disc_combinator_requires_core_option_result_callee() {
    use super::DiscCombinator;
    assert_eq!(
        DiscCombinator::from_method("is_ok", 1, Some("core::result::<Impl>::is_ok")),
        Some(DiscCombinator::ResultIsOk)
    );
    assert_eq!(
        DiscCombinator::from_method("is_ok", 1, Some("core::result::Result::<Impl>::is_ok")),
        Some(DiscCombinator::ResultIsOk)
    );
    assert_eq!(
        DiscCombinator::from_method("is_ok", 1, None),
        None,
        "a user fn is_ok(r) is not Result::is_ok"
    );
    assert_eq!(
        DiscCombinator::from_method("is_ok", 1, Some("mycrate::is_ok")),
        None
    );
}

#[test]
fn classed_result_enum_owner_is_core_result_path() {
    use crate::front::result_exc::owner_is_core_result;
    use crate::model::ValueType;

    assert!(owner_is_core_result("core::result::Result"));
    assert!(owner_is_core_result("core::result::Result<Infallible, E>"));
    assert!(owner_is_core_result(
        "core::result::Result<Infallible, E>::Err"
    ));
    assert!(owner_is_core_result("result::Result<??scalar, i64>"));
    assert!(owner_is_core_result("std::result::Result"));
    assert!(
        !owner_is_core_result("mymod::Result<Infallible, E>"),
        "a same-leaf user enum is not core::result::Result"
    );
    assert!(
        !owner_is_core_result("Result<Infallible, E>"),
        "a bare Result leaf is not the std item"
    );

    let core = ValueType::Ref(Some("core::result::Result<Infallible, E>".to_string()));
    assert_eq!(
        super::classed_result_enum_owner(&core),
        Some("core::result::Result<Infallible, E>")
    );
    let stripped = ValueType::Ref(Some("result::Result<??scalar, i64>".to_string()));
    assert_eq!(
        super::classed_result_enum_owner(&stripped),
        Some("result::Result<??scalar, i64>")
    );
    let user = ValueType::Ref(Some("mymod::Result<Infallible, E>".to_string()));
    assert_eq!(
        super::classed_result_enum_owner(&user),
        None,
        "user Result must not intern as the std Result wrap"
    );
    let leaf = ValueType::Ref(Some("Result<Infallible, E>".to_string()));
    assert_eq!(super::classed_result_enum_owner(&leaf), None);
}

fn producer_is_bare_fn_path(graph: &FunctionGraph, v: &Variable) -> bool {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .any(|op| {
            op.result.as_ref() == Some(v)
                && matches!(
                    &op.kind,
                    OpKind::Call {
                        target,
                        ..
                    } if matches!(target, CallTarget::FunctionPath { .. })
                        && crate::model::fn_const_segments(target).is_none()
                )
        })
}

/// Production `and_then` of a function item on a carrier Result: a
/// two-predecessor merge must not join a bare function-item call with a
/// rebuilt `Err` (`annrpython.py` `mergeinputargs` / `unionof`).
#[test]
fn format_obj_name_and_then_join_is_a_result() {
    let Some(llbc) = crate::test_support::load_ullbc_if_present(
        crate::runtime_names::artifacts::INTERPRETER_ULLBC,
    ) else {
        return;
    };
    let spec = crate::ErrorCarrierSpec {
        carrier_path: "pyre_interpreter::error::PyError",
        carrier_class: "",
        carrier_wrappers: &[],
        to_exc_object: Some(&["pyre_interpreter", "error", "pyerror_to_exc_object"]),
        from_exc_object: Some(("PyError", "from_exc_object")),
    };
    let name = "pyre_interpreter::error::format_obj_name";
    let graph = crate::test_support::lower_function_with_static_addrs(
        llbc,
        name,
        crate::HostStaticAddrs {
            error_carrier: spec,
            ..Default::default()
        },
    )
    .unwrap_or_else(|err| panic!("lower {name}: {err:?}"));
    for block in &graph.blocks {
        if block.inputargs.is_empty() {
            continue;
        }
        let preds: Vec<_> = graph
            .blocks
            .iter()
            .flat_map(|pred| {
                pred.exits
                    .iter()
                    .filter(|link| link.target == block.id && !link.args.is_empty())
                    .map(move |link| link)
            })
            .collect();
        if preds.len() < 2 {
            continue;
        }
        let mut saw_fn_path = false;
        let mut saw_ctor = false;
        for link in preds {
            let Some(arg) = link.args[0].as_variable() else {
                continue;
            };
            saw_fn_path |= producer_is_bare_fn_path(&graph, arg);
            saw_ctor |= producer_variant_ctor(&graph, arg).is_some();
        }
        assert!(
            !(saw_fn_path && saw_ctor),
            "{name}: merge of {} joins a function-item call with a Result ctor",
            block.id.0
        );
    }
    let call_block = fn_item_call_block(&graph, "text_wtf8_w");
    let catch = last_exception_catch_target(call_block);
    assert!(
        graph_reaches(&graph, catch, |i| block_has_question_const(&graph, i)),
        "{name}: text_wtf8_w catch link must reach the \"?\" path"
    );
}

fn scalar_aggregate_field(name: &str) -> super::AggregateField {
    super::AggregateField {
        name: name.to_string(),
        void: false,
        harvested_llptr: None,
        narrow_root: None,
        window: false,
        dyn_fat: false,
        pair_slice: false,
        fat_struct: false,
        list_ref: false,
        tagged_raw_option: false,
        tagged_int_option: None,
        raw_u8: false,
        str_value: false,
        list_of_str: false,
        raw_owned_root: None,
        owner_root: None,
        cell_address: false,
        peeled_shared_primitive: false,
        by_value_struct: None,
        rust_vec_null: None,
        declared_value_type: None,
        ty: ValueType::Int,
        skip_signed_paint: false,
    }
}

#[test]
fn emit_aggregate_ctor_splits_tagged_raw_option_field() {
    use crate::model::{CallTarget, OpKind, ValueType};

    let mut graph = FunctionGraph::new("tagged_raw_option_ctor");
    let block = graph.startblock;
    let w_type = graph
        .push_op_var(block, OpKind::ConstNone, true)
        .expect("w_type");
    let w_value = graph
        .push_op_var(block, OpKind::ConstNone, true)
        .expect("w_value");
    let none = graph
        .push_op_var(block, OpKind::ConstNone, true)
        .expect("none");
    let mut traceback = scalar_aggregate_field("_application_traceback");
    traceback.tagged_raw_option = true;
    let ctor = super::AggregateCtor {
        target: CallTarget::synthetic_transparent_struct_ctor(
            vec!["error".into()],
            "ExceptionNormalization",
        ),
        result_owner: "error::ExceptionNormalization".into(),
        owner_id: None,
        owner_path: vec!["error".into()],
        ctor_name: "ExceptionNormalization".into(),
        fields: vec![
            scalar_aggregate_field("w_type"),
            scalar_aggregate_field("w_value"),
            traceback,
        ],
        raw: false,
    };
    super::emit_aggregate_ctor(&mut graph, block, &ctor, &[w_type, w_value, none]).expect("ctor");
    let writes: Vec<_> = graph.blocks[block.0]
        .operations
        .iter()
        .filter_map(|op| match &op.kind {
            OpKind::FieldWrite { field, ty, .. } => Some((field.name.as_str(), ty.clone())),
            _ => None,
        })
        .collect();
    assert!(
        writes.iter().any(
            |(name, ty)| *name == "_application_traceback.__discriminant" && *ty == ValueType::Int
        ),
        "discriminant write: {writes:?}"
    );
    assert!(
        writes
            .iter()
            .any(|(name, ty)| *name == "_application_traceback" && matches!(ty, ValueType::Ref(_))),
        "payload write: {writes:?}"
    );
    assert_eq!(
        writes
            .iter()
            .filter(|(name, _)| name.contains("application_traceback"))
            .count(),
        2
    );
}

/// Tagged `Option<usize>` is two int stores (`{field}.__discriminant` and
/// `{field}`), never a Ref store of the Option object. `None` is disc 0
/// plus payload 0 so `rewrite_op_setfield` sees `'i'` and does not emit
/// `setfield_raw_r`.
#[test]
fn emit_aggregate_ctor_splits_tagged_int_option_field() {
    use crate::model::{CallTarget, OpKind, ValueType};

    let mut graph = FunctionGraph::new("tagged_int_option_ctor");
    let block = graph.startblock;
    let roots = graph
        .push_op_var(block, OpKind::ConstInt(0), true)
        .expect("roots");
    let none = graph
        .push_op_var(block, OpKind::ConstNone, true)
        .expect("none");
    let mut arg_slot = scalar_aggregate_field("arg_slot");
    arg_slot.tagged_int_option = Some(ValueType::Unsigned);
    let ctor = super::AggregateCtor {
        target: CallTarget::synthetic_transparent_struct_ctor(vec!["eval".into()], "ResumePins"),
        result_owner: "eval::ResumePins".into(),
        owner_id: None,
        owner_path: vec!["eval".into()],
        ctor_name: "ResumePins".into(),
        fields: vec![scalar_aggregate_field("roots"), arg_slot],
        raw: false,
    };
    super::emit_aggregate_ctor(&mut graph, block, &ctor, &[roots, none]).expect("ctor");
    let writes: Vec<_> = graph.blocks[block.0]
        .operations
        .iter()
        .filter_map(|op| match &op.kind {
            OpKind::FieldWrite { field, ty, .. } => Some((field.name.as_str(), ty.clone())),
            _ => None,
        })
        .collect();
    assert!(
        writes
            .iter()
            .any(|(name, ty)| *name == "arg_slot.__discriminant" && *ty == ValueType::Int),
        "discriminant write: {writes:?}"
    );
    assert!(
        writes
            .iter()
            .any(|(name, ty)| *name == "arg_slot" && *ty == ValueType::Unsigned),
        "payload write: {writes:?}"
    );
    assert_eq!(
        writes
            .iter()
            .filter(|(name, _)| name.contains("arg_slot"))
            .count(),
        2
    );
    assert!(
        graph.blocks[block.0]
            .operations
            .iter()
            .all(|op| !matches!(op.kind, OpKind::Abort { .. })),
        "tagged int Option ctor must not abort"
    );
}

/// `getitem(newtuple(x, instantiate(Option<usize>::None)), 1)` is the
/// stored None (`rtuple.py` `getitem_internal`). Tagged field copy
/// sees disc 0 / payload 0; it does not getfield `__pos_0`.
#[test]
fn tagged_int_option_field_from_tuple_item_none_is_tag_zero() {
    use crate::flowspace::model::{ConstValue, Constant};
    use crate::model::{CallTarget, LinkArg, OpKind, ValueType};

    let mut graph = FunctionGraph::new("tagged_int_option_tuple_getitem");
    let block = graph.startblock;
    let roots = graph
        .push_op_var(block, OpKind::ConstInt(0), true)
        .expect("roots");
    let x = graph
        .push_op_var(block, OpKind::ConstInt(0), true)
        .expect("x");
    let none = crate::front::option_variant::emit_option_variant(
        &mut graph,
        block,
        "core::option::Option<usize>",
        0,
        None,
        None,
    );
    let tup = graph
        .push_op_var(
            block,
            OpKind::NewTuple {
                args: vec![x, none],
            },
            true,
        )
        .expect("newtuple");
    let item = graph
        .push_op_var(
            block,
            OpKind::Call {
                target: CallTarget::method("getitem", None),
                args: vec![
                    LinkArg::Value(tup),
                    LinkArg::Const(Constant::new(ConstValue::Int(1))),
                ],
                result_ty: ValueType::Ref(Some("core::option::Option<usize>".into())),
            },
            true,
        )
        .expect("getitem");
    let mut arg_slot = scalar_aggregate_field("arg_slot");
    arg_slot.tagged_int_option = Some(ValueType::Unsigned);
    let ctor = super::AggregateCtor {
        target: CallTarget::synthetic_transparent_struct_ctor(vec!["eval".into()], "ResumePins"),
        result_owner: "eval::ResumePins".into(),
        owner_id: None,
        owner_path: vec!["eval".into()],
        ctor_name: "ResumePins".into(),
        fields: vec![scalar_aggregate_field("roots"), arg_slot],
        raw: false,
    };
    super::emit_aggregate_ctor(&mut graph, block, &ctor, &[roots, item]).expect("ctor");
    let ops = &graph.blocks[block.0].operations;
    for (name, field_ty) in [
        ("arg_slot.__discriminant", ValueType::Int),
        ("arg_slot", ValueType::Unsigned),
    ] {
        let stored = ops.iter().find_map(|op| match &op.kind {
            OpKind::FieldWrite {
                field,
                ty,
                value: LinkArg::Value(stored),
                ..
            } if field.name == name && *ty == field_ty => Some(stored),
            _ => None,
        });
        assert!(
            ops.iter().any(|op| stored.is_some()
                && op.result.as_ref() == stored
                && matches!(op.kind, OpKind::ConstInt(0))),
            "{name} write is ConstInt(0): {ops:?}"
        );
    }
    assert!(
        !ops.iter().any(
            |op| matches!(&op.kind, OpKind::FieldRead { field, .. } if field.name == "__pos_0")
        ),
        "tuple-unpacked None must not FieldRead __pos_0"
    );
}

/// Tagged `Option<isize>` payload leaf is `ValueType::Int`
/// (`descr.py get_type_flag` of a Signed TYPE).
#[test]
fn emit_aggregate_ctor_splits_tagged_signed_int_option_field() {
    use crate::model::{CallTarget, OpKind, ValueType};

    let mut graph = FunctionGraph::new("tagged_signed_int_option_ctor");
    let block = graph.startblock;
    let roots = graph
        .push_op_var(block, OpKind::ConstInt(0), true)
        .expect("roots");
    let none = graph
        .push_op_var(block, OpKind::ConstNone, true)
        .expect("none");
    let mut arg_slot = scalar_aggregate_field("arg_slot");
    arg_slot.tagged_int_option = Some(ValueType::Int);
    let ctor = super::AggregateCtor {
        target: CallTarget::synthetic_transparent_struct_ctor(vec!["eval".into()], "ResumePins"),
        result_owner: "eval::ResumePins".into(),
        owner_id: None,
        owner_path: vec!["eval".into()],
        ctor_name: "ResumePins".into(),
        fields: vec![scalar_aggregate_field("roots"), arg_slot],
        raw: false,
    };
    super::emit_aggregate_ctor(&mut graph, block, &ctor, &[roots, none]).expect("ctor");
    let writes: Vec<_> = graph.blocks[block.0]
        .operations
        .iter()
        .filter_map(|op| match &op.kind {
            OpKind::FieldWrite { field, ty, .. } => Some((field.name.as_str(), ty.clone())),
            _ => None,
        })
        .collect();
    assert!(
        writes
            .iter()
            .any(|(name, ty)| *name == "arg_slot.__discriminant" && *ty == ValueType::Int),
        "discriminant write: {writes:?}"
    );
    assert!(
        writes
            .iter()
            .any(|(name, ty)| *name == "arg_slot" && *ty == ValueType::Int),
        "signed payload write: {writes:?}"
    );
}

/// `Option<usize>` Some object: copy `__discriminant` and `__pos_0` as
/// two int stores of the same SSA the constructor wrote.
/// `InstanceRepr.setfield` / `heaptracker.all_fielddescrs` flatten;
/// a Ref store of that object is `setfield_raw_r`.
#[test]
fn emit_aggregate_ctor_copies_tagged_int_option_leaves_from_value() {
    use crate::model::{CallTarget, LinkArg, OpKind, ValueType};

    let mut graph = FunctionGraph::new("tagged_int_option_some_ctor");
    let block = graph.startblock;
    let roots = graph
        .push_op_var(block, OpKind::ConstInt(0), true)
        .expect("roots");
    let payload = graph
        .push_op_var(block, OpKind::ConstInt(21), true)
        .expect("payload");
    let some = crate::front::option_variant::emit_option_variant(
        &mut graph,
        block,
        "core::option::Option<usize>",
        1,
        Some((
            "core::option::Option<usize>::Some",
            payload.clone(),
            ValueType::Unsigned,
        )),
        None,
    );
    let mut option_disc = None;
    let mut option_payload = None;
    for op in &graph.blocks[block.0].operations {
        let OpKind::FieldWrite {
            base,
            field,
            value: LinkArg::Value(stored),
            ..
        } = &op.kind
        else {
            continue;
        };
        if base != &some {
            continue;
        }
        if field.name == "__discriminant" {
            option_disc = Some(stored.clone());
        } else if field.name == "__pos_0" {
            option_payload = Some(stored.clone());
        }
    }
    let option_disc = option_disc.expect("Some disc write");
    let option_payload = option_payload.expect("Some payload write");
    assert_eq!(option_payload, payload);
    let mut arg_slot = scalar_aggregate_field("arg_slot");
    arg_slot.tagged_int_option = Some(ValueType::Unsigned);
    let ctor = super::AggregateCtor {
        target: CallTarget::synthetic_transparent_struct_ctor(vec!["eval".into()], "ResumePins"),
        result_owner: "eval::ResumePins".into(),
        owner_id: None,
        owner_path: vec!["eval".into()],
        ctor_name: "ResumePins".into(),
        fields: vec![scalar_aggregate_field("roots"), arg_slot],
        raw: false,
    };
    super::emit_aggregate_ctor(&mut graph, block, &ctor, &[roots, some]).expect("ctor");
    let writes: Vec<_> = graph.blocks[block.0]
        .operations
        .iter()
        .filter_map(|op| match &op.kind {
            OpKind::FieldWrite {
                field,
                ty,
                value: LinkArg::Value(stored),
                ..
            } => Some((field.name.clone(), ty.clone(), stored.clone())),
            _ => None,
        })
        .collect();
    assert!(
        writes.iter().any(|(name, ty, stored)| {
            name == "arg_slot.__discriminant" && *ty == ValueType::Int && *stored == option_disc
        }),
        "discriminant write reuses Some disc SSA: {writes:?}"
    );
    assert!(
        writes.iter().any(|(name, ty, stored)| {
            name == "arg_slot" && *ty == ValueType::Unsigned && *stored == option_payload
        }),
        "payload write reuses Some payload SSA: {writes:?}"
    );
    assert!(
        graph.blocks[block.0]
            .operations
            .iter()
            .all(|op| !matches!(op.kind, OpKind::FieldRead { .. })),
        "constructed Some must not round-trip through getfield"
    );
    assert!(
        graph.blocks[block.0]
            .operations
            .iter()
            .all(|op| !matches!(op.kind, OpKind::Abort { .. })),
        "tagged int Option Some ctor must not abort"
    );
}

/// Charon `AggregateKind::Adt` `Some` names the variant on the ctor leaf
/// (`option_variant_ctor_tag`) and writes only `__pos_0`. The container
/// field copies that tag plus the payload SSA; it does not getfield the
/// Option object (`sum_variant_ctor` / `heaptracker.all_fielddescrs`).
#[test]
fn emit_aggregate_ctor_copies_enum_variant_ctor_tagged_int_option_leaves() {
    use crate::model::{CallTarget, LinkArg, OpKind, ValueType};

    let mut graph = FunctionGraph::new("tagged_int_option_enum_variant_ctor");
    let block = graph.startblock;
    let roots = graph
        .push_op_var(block, OpKind::ConstInt(0), true)
        .expect("roots");
    let payload = graph
        .push_op_var(block, OpKind::ConstInt(21), true)
        .expect("payload");
    let some = super::emit_aggregate_ctor(
        &mut graph,
        block,
        &super::AggregateCtor {
            target: CallTarget::synthetic_transparent_enum_variant_ctor(
                vec!["core::option::Option<usize>".into()],
                "Some",
                1,
            ),
            result_owner: "core::option::Option<usize>::Some".into(),
            owner_id: None,
            owner_path: vec!["core::option::Option<usize>".into()],
            ctor_name: "Some".into(),
            fields: vec![scalar_aggregate_field("__pos_0")],
            raw: false,
        },
        &[payload.clone()],
    )
    .expect("Some");
    let mut arg_slot = scalar_aggregate_field("arg_slot");
    arg_slot.tagged_int_option = Some(ValueType::Unsigned);
    let ctor = super::AggregateCtor {
        target: CallTarget::synthetic_transparent_struct_ctor(vec!["eval".into()], "ResumePins"),
        result_owner: "eval::ResumePins".into(),
        owner_id: None,
        owner_path: vec!["eval".into()],
        ctor_name: "ResumePins".into(),
        fields: vec![scalar_aggregate_field("roots"), arg_slot],
        raw: false,
    };
    super::emit_aggregate_ctor(&mut graph, block, &ctor, &[roots, some]).expect("ctor");
    let writes: Vec<_> = graph.blocks[block.0]
        .operations
        .iter()
        .filter_map(|op| match &op.kind {
            OpKind::FieldWrite {
                field,
                ty,
                value: LinkArg::Value(stored),
                ..
            } => Some((field.name.clone(), ty.clone(), stored.clone())),
            _ => None,
        })
        .collect();
    let disc_write = writes
        .iter()
        .find(|(name, ty, _)| name == "arg_slot.__discriminant" && *ty == ValueType::Int);
    assert!(disc_write.is_some(), "discriminant write: {writes:?}");
    let disc_var = &disc_write.unwrap().2;
    let disc_is_one = graph.blocks[block.0]
        .operations
        .iter()
        .any(|op| op.result.as_ref() == Some(disc_var) && matches!(op.kind, OpKind::ConstInt(1)));
    assert!(disc_is_one, "Some tag is ConstInt(1), disc={disc_var:?}");
    assert!(
        writes.iter().any(|(name, ty, stored)| {
            name == "arg_slot" && *ty == ValueType::Unsigned && *stored == payload
        }),
        "payload write reuses Some __pos_0 SSA: {writes:?}"
    );
    assert!(
        graph.blocks[block.0]
            .operations
            .iter()
            .all(|op| !matches!(op.kind, OpKind::FieldRead { .. })),
        "Charon Some ctor must not round-trip through getfield"
    );
    assert!(
        graph.blocks[block.0]
            .operations
            .iter()
            .all(|op| !matches!(op.kind, OpKind::Abort { .. })),
        "tagged int Option Charon Some ctor must not abort"
    );
}

/// FieldRead of a tagged `Option<usize>` field loads the two int leaves
/// and rebuilds the Option object. A Ref getfield of `{field}` would be
/// the payload word (`rewrite_op_getfield` `'r'` of that usize).
#[test]
fn emit_tagged_int_option_field_read_rebuilds_from_int_leaves() {
    use crate::model::{CallTarget, FieldDescriptor, LinkArg, OpKind, ValueType};

    let mut graph = FunctionGraph::new("tagged_int_option_field_read");
    let block = graph.startblock;
    let pins = graph
        .push_op_var(block, OpKind::ConstNone, true)
        .expect("pins");
    let field = FieldDescriptor::new("arg_slot", Some("eval::ResumePins".into()));
    let opt = super::emit_tagged_int_option_field_read(
        &mut graph,
        block,
        pins.clone(),
        field,
        "core::option::Option<usize>",
        ValueType::Unsigned,
    );
    let reads: Vec<_> = graph.blocks[block.0]
        .operations
        .iter()
        .filter_map(|op| match &op.kind {
            OpKind::FieldRead {
                base, field, ty, ..
            } if *base == pins => Some((field.name.clone(), ty.clone())),
            _ => None,
        })
        .collect();
    assert!(
        reads
            .iter()
            .any(|(name, ty)| name == "arg_slot.__discriminant" && *ty == ValueType::Int),
        "disc leaf read: {reads:?}"
    );
    assert!(
        reads
            .iter()
            .any(|(name, ty)| name == "arg_slot" && *ty == ValueType::Unsigned),
        "payload leaf read: {reads:?}"
    );
    assert!(
        !reads.iter().any(|(_, ty)| matches!(ty, ValueType::Ref(_))),
        "must not load the payload word as a Ref: {reads:?}"
    );
    let rebuilt = graph.blocks[block.0].operations.iter().any(|op| {
        op.result.as_ref() == Some(&opt)
            && matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::SyntheticTransparentCtor { name, .. },
                    ..
                } if name == "Some"
            )
    });
    assert!(rebuilt, "rebuilds an Option object from the leaves");
    let disc_written = graph.blocks[block.0].operations.iter().any(|op| {
        matches!(
            &op.kind,
            OpKind::FieldWrite {
                base,
                field,
                value: LinkArg::Value(_),
                ty: ValueType::Int,
                ..
            } if *base == opt && field.name == "__discriminant"
        )
    });
    assert!(disc_written, "copied disc leaf onto the rebuilt object");
}

/// FieldRead of a tagged `Option<isize>` field loads the payload as
/// `ValueType::Int` (`descr.py get_type_flag` of a Signed TYPE).
#[test]
fn emit_tagged_signed_int_option_field_read_rebuilds_from_int_leaves() {
    use crate::model::{FieldDescriptor, OpKind, ValueType};

    let mut graph = FunctionGraph::new("tagged_signed_int_option_field_read");
    let block = graph.startblock;
    let pins = graph
        .push_op_var(block, OpKind::ConstNone, true)
        .expect("pins");
    let field = FieldDescriptor::new("arg_slot", Some("eval::ResumePins".into()));
    let _opt = super::emit_tagged_int_option_field_read(
        &mut graph,
        block,
        pins.clone(),
        field,
        "core::option::Option<isize>",
        ValueType::Int,
    );
    let reads: Vec<_> = graph.blocks[block.0]
        .operations
        .iter()
        .filter_map(|op| match &op.kind {
            OpKind::FieldRead {
                base, field, ty, ..
            } if *base == pins => Some((field.name.clone(), ty.clone())),
            _ => None,
        })
        .collect();
    assert!(
        reads
            .iter()
            .any(|(name, ty)| name == "arg_slot.__discriminant" && *ty == ValueType::Int),
        "disc leaf read: {reads:?}"
    );
    assert!(
        reads
            .iter()
            .any(|(name, ty)| name == "arg_slot" && *ty == ValueType::Int),
        "signed payload leaf read: {reads:?}"
    );
}

/// An Option value that is not constructed in this block still copies
/// `__discriminant` / `__pos_0` as two int FieldReads, never a Ref store.
#[test]
fn emit_aggregate_ctor_fieldreads_opaque_tagged_int_option() {
    use crate::model::{CallTarget, OpKind, ValueType};

    let mut graph = FunctionGraph::new("tagged_int_option_opaque");
    let block = graph.startblock;
    let roots = graph
        .push_op_var(block, OpKind::ConstInt(0), true)
        .expect("roots");
    let some = graph
        .push_op_var(
            block,
            OpKind::input(
                "opt",
                ValueType::Ref(Some("core::option::Option<usize>".into())),
            ),
            true,
        )
        .expect("some");
    let mut arg_slot = scalar_aggregate_field("arg_slot");
    arg_slot.tagged_int_option = Some(ValueType::Unsigned);
    let ctor = super::AggregateCtor {
        target: CallTarget::synthetic_transparent_struct_ctor(vec!["eval".into()], "ResumePins"),
        result_owner: "eval::ResumePins".into(),
        owner_id: None,
        owner_path: vec!["eval".into()],
        ctor_name: "ResumePins".into(),
        fields: vec![scalar_aggregate_field("roots"), arg_slot],
        raw: false,
    };
    super::emit_aggregate_ctor(&mut graph, block, &ctor, &[roots, some]).expect("ctor");
    let reads: Vec<_> = graph.blocks[block.0]
        .operations
        .iter()
        .filter_map(|op| match &op.kind {
            OpKind::FieldRead { field, ty, .. } => Some((field.clone(), ty.clone())),
            _ => None,
        })
        .collect();
    let word = crate::layout::target_word_size();
    let disc_read = reads
        .iter()
        .find(|(field, ty)| field.name == "__discriminant" && *ty == ValueType::Int);
    assert!(disc_read.is_some(), "source disc read: {reads:?}");
    assert_eq!(
        disc_read.unwrap().0.scalar_word.map(|w| w.offset),
        Some(0),
        "disc leaf offset"
    );
    let payload_read = reads
        .iter()
        .find(|(field, ty)| field.name == "__pos_0" && *ty == ValueType::Unsigned);
    assert!(payload_read.is_some(), "source payload read: {reads:?}");
    assert_eq!(
        payload_read.unwrap().0.scalar_word.map(|w| w.offset),
        Some(word),
        "payload leaf offset"
    );
    assert!(
        graph.blocks[block.0]
            .operations
            .iter()
            .all(|op| !matches!(op.kind, OpKind::Abort { .. })),
        "tagged int Option opaque ctor must not abort"
    );
}

fn pair_slice_aggregate_field(name: &str) -> super::AggregateField {
    let mut field = scalar_aggregate_field(name);
    field.pair_slice = true;
    field
}

fn fat_struct_aggregate_field(name: &str) -> super::AggregateField {
    let mut field = scalar_aggregate_field(name);
    field.fat_struct = true;
    field
}

fn list_ref_fat_struct_aggregate_field(name: &str) -> super::AggregateField {
    let mut field = fat_struct_aggregate_field(name);
    field.list_ref = true;
    field
}

fn ctor_with_fields(fields: Vec<super::AggregateField>) -> super::AggregateCtor {
    super::AggregateCtor {
        target: CallTarget::synthetic_transparent_struct_ctor(vec!["fixture".into()], "Holder"),
        result_owner: "fixture::Holder".into(),
        owner_id: None,
        owner_path: vec!["fixture".into()],
        ctor_name: "Holder".into(),
        fields,
        raw: false,
    }
}

/// Harvested pair-slice data is FLAG_UNSIGNED (`descr.py` `get_type_flag`).
/// The with-pairs entry stores the supplied length (`rtuple.py` `newtuple`).
#[test]
fn emit_aggregate_ctor_with_pairs_pair_slice_data_is_unsigned() {
    use crate::model::{LinkArg, OpKind, ValueType};

    let mut graph = FunctionGraph::new("pair_slice_ctor_pairs");
    let block = graph.startblock;
    let data = graph
        .push_op_var(block, OpKind::ConstInt(1), true)
        .expect("data");
    let len = graph
        .push_op_var(block, OpKind::ConstInt(4), true)
        .expect("len");
    let ctor = ctor_with_fields(vec![pair_slice_aggregate_field("items")]);
    super::emit_aggregate_ctor_with_pairs(
        &mut graph,
        block,
        &ctor,
        &[data.clone()],
        &[Some(len.clone())],
        false,
    )
    .expect("pair ctor with length");
    let writes: Vec<_> = graph.blocks[block.0]
        .operations
        .iter()
        .filter_map(|op| match &op.kind {
            OpKind::FieldWrite {
                field, ty, value, ..
            } if field.vec_part == Some(crate::model::VecFieldPart::FatData)
                || field.name.ends_with(".len") =>
            {
                Some((
                    field.name.clone(),
                    field.vec_part,
                    ty.clone(),
                    value.clone(),
                ))
            }
            _ => None,
        })
        .collect();
    assert!(
        writes.iter().any(|(name, part, ty, _)| {
            *part == Some(crate::model::VecFieldPart::FatData)
                && *ty == ValueType::Unsigned
                && name == "items"
        }),
        "pair-slice data is Unsigned; writes={writes:?}"
    );
    assert!(
        writes.iter().any(|(name, _, ty, value)| {
            name.ends_with(".len")
                && *ty == ValueType::Int
                && matches!(value, LinkArg::Value(v) if v == &len)
        }),
        "supplied length is stored; writes={writes:?}"
    );
}

/// Harvested pair-slice data is FLAG_UNSIGNED (`descr.py` `get_type_flag`).
#[test]
fn emit_aggregate_ctor_pair_slice_data_is_unsigned() {
    use crate::model::{OpKind, ValueType};

    let mut graph = FunctionGraph::new("pair_slice_ctor");
    let block = graph.startblock;
    let data = graph
        .push_op_var(block, OpKind::ConstInt(0), true)
        .expect("data");
    let ctor = ctor_with_fields(vec![pair_slice_aggregate_field("items")]);
    super::emit_aggregate_ctor(&mut graph, block, &ctor, &[data]).expect("empty pair ctor");
    let writes: Vec<_> = graph.blocks[block.0]
        .operations
        .iter()
        .filter_map(|op| match &op.kind {
            OpKind::FieldWrite { field, ty, .. }
                if field.vec_part == Some(crate::model::VecFieldPart::FatData) =>
            {
                Some(ty.clone())
            }
            _ => None,
        })
        .collect();
    assert_eq!(writes.as_slice(), [ValueType::Unsigned]);
}

/// List-interned fat_struct (`Box<[String]>`, `rlist.py`
/// `FixedSizeListRepr`) writes the list word and does not demand a
/// separate length.
#[test]
fn emit_aggregate_ctor_list_ref_fat_struct_writes_one_field() {
    use crate::model::{OpKind, VecFieldPart};

    let mut graph = FunctionGraph::new("list_ref_f1_ctor");
    let block = graph.startblock;
    let data = graph
        .push_op_var(block, OpKind::ConstInt(1), true)
        .expect("data");
    let ctor = ctor_with_fields(vec![list_ref_fat_struct_aggregate_field("items")]);
    super::emit_aggregate_ctor(&mut graph, block, &ctor, &[data]).expect("list-ref ctor");
    let writes: Vec<_> = graph.blocks[block.0]
        .operations
        .iter()
        .filter_map(|op| match &op.kind {
            OpKind::FieldWrite { field, .. } => Some(field.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(
        writes.len(),
        1,
        "one list-word write; graph={}",
        graph.dump()
    );
    assert_eq!(writes[0].name, "items");
    assert_eq!(
        writes[0].vec_part,
        Some(VecFieldPart::FatData),
        "list word is FatData of two_word_fat_struct; graph={}",
        graph.dump()
    );
    assert!(
        writes
            .iter()
            .all(|f| f.vec_part != Some(VecFieldPart::FatLen)),
        "list-ref has no FatLen; graph={}",
        graph.dump()
    );
}

#[test]
fn list_ref_fat_struct_does_not_store_ptr_len_pair() {
    let mut field = fat_struct_aggregate_field("items");
    assert!(field.stores_ptr_len_pair());
    field.list_ref = true;
    assert!(!field.stores_ptr_len_pair());
}

/// A nonempty F1 operand without a length fails rather than inventing
/// `FatLen = 0` (`rtuple.py` `TupleRepr.newtuple`).
#[test]
fn emit_aggregate_ctor_nonempty_f1_without_len_errors() {
    use crate::model::OpKind;

    let mut graph = FunctionGraph::new("nonempty_f1_ctor");
    let block = graph.startblock;
    let data = graph
        .push_op_var(block, OpKind::ConstInt(1), true)
        .expect("data");
    let ctor = ctor_with_fields(vec![fat_struct_aggregate_field("buf")]);
    let err = super::emit_aggregate_ctor(&mut graph, block, &ctor, &[data])
        .expect_err("nonempty F1 without length");
    assert!(err.to_string().contains("missing length"), "error={err}");
}

/// Null/empty data may take `FatLen = 0`.
#[test]
fn emit_aggregate_ctor_const_zero_f1_writes_zero_len() {
    use crate::model::{LinkArg, OpKind};

    let mut graph = FunctionGraph::new("empty_f1_ctor");
    let block = graph.startblock;
    let data = graph
        .push_op_var(block, OpKind::ConstInt(0), true)
        .expect("data");
    let ctor = ctor_with_fields(vec![fat_struct_aggregate_field("buf")]);
    super::emit_aggregate_ctor(&mut graph, block, &ctor, &[data]).expect("empty F1 ctor");
    let len_is_zero = graph.blocks[block.0]
        .operations
        .iter()
        .any(|op| match &op.kind {
            OpKind::FieldWrite {
                field,
                value: LinkArg::Const(constant),
                ..
            } if field.vec_part == Some(crate::model::VecFieldPart::FatLen) => {
                matches!(constant.value, crate::flowspace::model::ConstValue::Int(0))
            }
            _ => false,
        });
    assert!(
        len_is_zero,
        "empty F1 writes FatLen 0; graph={}",
        graph.dump()
    );
}

#[test]
fn f1_len_or_null_zero_data_is_zero_len() {
    use crate::model::{LinkArg, OpKind};

    let mut graph = FunctionGraph::new("f1_len_or_null_zero");
    let block = graph.startblock;
    let data = graph
        .push_op_var(block, OpKind::ConstInt(0), true)
        .expect("data");
    let len = super::f1_len_or_null(&graph, &LinkArg::Value(data), None).expect("null data");
    assert!(super::link_arg_is_zero_word(&len));
}

#[test]
fn f1_len_or_null_nonempty_without_supplied_errors() {
    use crate::model::{LinkArg, OpKind};

    let mut graph = FunctionGraph::new("f1_len_or_null_nonempty");
    let block = graph.startblock;
    let data = graph
        .push_op_var(block, OpKind::ConstInt(1), true)
        .expect("data");
    assert!(
        super::f1_len_or_null(&graph, &LinkArg::Value(data), None).is_err(),
        "nonempty data without length"
    );
}

/// Field-store of a nonempty F1 pair never invents FatLen 0
/// (`operation.rs` uses `f1_len_or_null`; `rtuple.py` `TupleRepr.newtuple`).
#[test]
fn f1_field_store_nonempty_without_supplied_length_errors() {
    use crate::model::{LinkArg, OpKind};

    let mut graph = FunctionGraph::new("f1_field_store_nonempty");
    let block = graph.startblock;
    let data = graph
        .push_op_var(block, OpKind::ConstInt(1), true)
        .expect("data");
    let err = super::f1_len_or_null(&graph, &LinkArg::Value(data), None)
        .expect_err("nonempty field store without length");
    assert!(err.to_string().contains("missing length"), "error={err}");
}

/// `Option<Vec<T>>` of a one-word item is the nullable `RustVec` header
/// address (`rrustvec.rs rust_vec_lltype`). `None` is its null so
/// `rewrite_op_setfield` sees `'i'` and does not emit `setfield_raw_r`.
#[test]
fn emit_aggregate_ctor_stores_option_of_rust_vec_as_unsigned() {
    use crate::model::{CallTarget, OpKind, ValueType};

    let mut graph = FunctionGraph::new("option_of_rust_vec_ctor");
    let block = graph.startblock;
    let args_w = graph
        .push_op_var(block, OpKind::ConstNone, true)
        .expect("arguments_w");
    let none = graph.push_const_none(block);
    let mut names = scalar_aggregate_field("keyword_names_w");
    names.rust_vec_null = Some(crate::model::NicheIntNull::RawAddress(Some(
        "Vec<*mut PyObject>".into(),
    )));
    let ctor = super::AggregateCtor {
        target: CallTarget::synthetic_transparent_struct_ctor(vec!["argument".into()], "Arguments"),
        result_owner: "argument::Arguments".into(),
        owner_id: None,
        owner_path: vec!["argument".into()],
        ctor_name: "Arguments".into(),
        fields: vec![scalar_aggregate_field("arguments_w"), names],
        raw: false,
    };
    let none_id = none.id();
    super::emit_aggregate_ctor(&mut graph, block, &ctor, &[args_w, none]).expect("ctor");
    let writes: Vec<_> = graph.blocks[block.0]
        .operations
        .iter()
        .filter_map(|op| match &op.kind {
            OpKind::FieldWrite {
                field, ty, value, ..
            } if field.name == "keyword_names_w" => Some((ty.clone(), value.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(writes.len(), 1, "one Option<Vec> FieldWrite: {writes:?}");
    assert_eq!(writes[0].0, ValueType::Unsigned);
    match &writes[0].1 {
        crate::model::LinkArg::Value(stored) => {
            assert_ne!(
                stored.id(),
                none_id,
                "None must leave the ref bank before setfield"
            );
        }
        other => panic!("Option<Vec> store must be a Variable, got {other:?}"),
    }
    assert!(
        graph.blocks[block.0]
            .operations
            .iter()
            .all(|op| !matches!(op.kind, OpKind::Abort { .. })),
        "Option<Vec> ctor must not abort"
    );
}

#[test]
fn raw_pointer_word_casts_raw_rustvec_ptr_to_int() {
    use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, Ptr, PtrTarget, Struct};
    let mut graph = FunctionGraph::new("option_rust_vec_cast_ptr");
    let block = graph.startblock;
    let rust_vec_ty = LowLevelType::Ptr(Box::new(Ptr {
        TO: PtrTarget::Struct(Struct::new("RustVec", Vec::new())),
    }));
    let ptr_var = graph
        .push_op_var(block, OpKind::ConstInt(0x1234), true)
        .expect("ptr_var");
    ptr_var.set_concretetype(Some(rust_vec_ty));
    let casted = super::raw_pointer_word(&mut graph, block, &ptr_var);
    assert_ne!(
        casted.id(),
        ptr_var.id(),
        "a word cell holds the cast_ptr_to_int of a raw Ptr"
    );
    assert!(
        graph.blocks[block.0].operations.iter().any(|op| matches!(
            &op.kind,
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if segments.last().map(String::as_str) == Some("cast_ptr_to_int")
        )),
        "expected cast_ptr_to_int op for Ptr(RustVec)"
    );

    let int_var = graph
        .push_op_var(block, OpKind::ConstInt(42), true)
        .expect("int_var");
    int_var.set_concretetype(Some(LowLevelType::Signed));
    let kept = super::raw_pointer_word(&mut graph, block, &int_var);
    assert_eq!(kept.id(), int_var.id());
}

fn named_struct_ctor_field(name: &str, ty: ValueType) -> super::AggregateField {
    super::AggregateField {
        name: name.to_string(),
        void: false,
        harvested_llptr: None,
        narrow_root: None,
        window: false,
        dyn_fat: false,
        pair_slice: false,
        tagged_raw_option: false,
        tagged_int_option: None,
        raw_u8: false,
        str_value: false,
        list_of_str: false,
        raw_owned_root: None,
        owner_root: None,
        cell_address: false,
        peeled_shared_primitive: false,
        by_value_struct: None,
        rust_vec_null: None,
        fat_struct: false,
        list_ref: false,
        declared_value_type: Some(ty.clone()),
        ty,
        skip_signed_paint: false,
    }
}

/// A named-struct literal's `FieldWrite.ty` is the declared field type
/// (`emit_resolved_adt_field_write` / `value_type_of`), not the tuple-only
/// `Ref(None)` fallback.
#[test]
fn named_struct_ctor_field_write_uses_declared_field_types() {
    let mut graph = FunctionGraph::new("named_struct_ctor_field_types");
    let entry = graph.startblock;
    let ratio = graph
        .push_op_var(entry, OpKind::ConstFloat(0f64.to_bits()), true)
        .expect("f64");
    let flag = graph
        .push_op_var(entry, OpKind::ConstBool(false), true)
        .expect("bool");
    let obj = graph
        .push_op_var(entry, OpKind::ConstRefNull, true)
        .expect("ptr");
    let ctor = super::AggregateCtor {
        target: CallTarget::synthetic_transparent_struct_ctor(
            vec!["module".into()],
            "Named".to_string(),
        ),
        result_owner: "module::Named".into(),
        owner_id: None,
        owner_path: vec!["module".into()],
        ctor_name: "Named".into(),
        fields: vec![
            named_struct_ctor_field("b2cratio", ValueType::Float),
            named_struct_ctor_field("line_buffering", ValueType::Bool),
            named_struct_ctor_field(
                "w_buffer",
                ValueType::Ref(Some("pyobject::PyObject".into())),
            ),
        ],
        raw: false,
    };
    super::emit_aggregate_ctor(&mut graph, entry, &ctor, &[ratio, flag, obj])
        .expect("named struct ctor");
    let writes: Vec<(String, ValueType)> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match &op.kind {
            OpKind::FieldWrite { field, ty, .. } => Some((field.name.clone(), ty.clone())),
            _ => None,
        })
        .collect();
    assert!(
        writes
            .iter()
            .any(|(name, ty)| name == "b2cratio" && *ty == ValueType::Float),
        "f64 field write is Float; writes={writes:?}"
    );
    assert!(
        writes.iter().any(|(name, ty)| {
            name == "line_buffering" && matches!(ty, ValueType::Bool | ValueType::Int)
        }),
        "bool field write is Bool/Int; writes={writes:?}"
    );
    assert!(
        writes
            .iter()
            .any(|(name, ty)| name == "w_buffer" && matches!(ty, ValueType::Ref(_))),
        "pointer field write is Ref; writes={writes:?}"
    );
}

/// Nested `(ptr, len)` items of a shaped tuple allocate and field-write
/// through the inner 2-tuple owner (`rtuple.py` `TupleRepr.newtuple`).
#[test]
fn nested_pair_items_use_the_inner_tuple_owner() {
    let mut graph = FunctionGraph::new("nested_pair_ctor");
    let block = graph.startblock;
    let ptr = graph
        .push_op_var(block, OpKind::ConstUInt(0), true)
        .expect("ptr");
    let chunks_len = graph
        .push_op_var(block, OpKind::ConstUInt(1), true)
        .expect("chunks_len");
    let rest_ptr = graph
        .push_op_var(block, OpKind::ConstUInt(2), true)
        .expect("rest_ptr");
    let rest_len = graph
        .push_op_var(block, OpKind::ConstUInt(3), true)
        .expect("rest_len");
    let outer = "Tuple<&[[u8; 8]],&[u8]>";
    let inner = super::nested_ptr_len_tuple_owner();
    let ctor = super::AggregateCtor {
        target: CallTarget::synthetic_transparent_ctor(outer),
        result_owner: outer.into(),
        owner_id: None,
        owner_path: Vec::new(),
        ctor_name: outer.into(),
        fields: vec![
            scalar_aggregate_field("__pos_0"),
            scalar_aggregate_field("__pos_1"),
        ],
        raw: false,
    };
    super::emit_aggregate_ctor_with_pairs(
        &mut graph,
        block,
        &ctor,
        &[ptr, rest_ptr],
        &[Some(chunks_len), Some(rest_len)],
        true,
    )
    .expect("nested pair ctor");

    let mut inner_allocs = 0usize;
    let mut outer_allocs = 0usize;
    let mut inner_writes = 0usize;
    let mut parent_writes = Vec::new();
    for op in graph.blocks.iter().flat_map(|block| &block.operations) {
        match &op.kind {
            OpKind::Call {
                target: CallTarget::SyntheticTransparentCtor { name, .. },
                result_ty,
                ..
            } => {
                if name == &inner {
                    assert_eq!(result_ty, &ValueType::Ref(Some(inner.clone())));
                    inner_allocs += 1;
                } else if name == outer {
                    assert_eq!(result_ty, &ValueType::Ref(Some(outer.to_string())));
                    outer_allocs += 1;
                }
            }
            OpKind::FieldWrite { field, ty, .. } => {
                let owner = field.owner_root.as_deref();
                if owner == Some(inner.as_str()) {
                    assert!(
                        field.name == "__pos_0" || field.name == "__pos_1",
                        "inner field {}; graph={}",
                        field.name,
                        graph.dump()
                    );
                    inner_writes += 1;
                } else if owner == Some(outer) {
                    parent_writes.push((field.name.clone(), ty.clone()));
                } else {
                    panic!(
                        "unexpected FieldWrite owner {owner:?} field {}; graph={}",
                        field.name,
                        graph.dump()
                    );
                }
            }
            _ => {}
        }
    }
    assert_eq!(
        inner_allocs,
        2,
        "two inner 2-tuples; graph={}",
        graph.dump()
    );
    assert_eq!(outer_allocs, 1, "one outer tuple; graph={}", graph.dump());
    assert_eq!(
        inner_writes,
        4,
        "inner __pos_0/__pos_1 writes; graph={}",
        graph.dump()
    );
    assert_eq!(
        parent_writes.len(),
        2,
        "parent field writes; graph={}",
        graph.dump()
    );
    for (name, ty) in &parent_writes {
        assert!(
            name == "__pos_0" || name == "__pos_1",
            "parent field {name}; graph={}",
            graph.dump()
        );
        assert_eq!(
            ty,
            &ValueType::Ref(Some(inner.clone())),
            "parent field {name} value type; graph={}",
            graph.dump()
        );
    }
}

/// `(if cond { Err(e) } else { Ok(7) })?`, with one more value that differs
/// per arm carried past the `?`. Returns the graph and the `Ok` / `Err` /
/// join / continue blocks.
fn literal_result_question(result_owner: &str) -> (FunctionGraph, [crate::model::BlockId; 4]) {
    use crate::flowspace::model::{ConstValue, Constant};
    use crate::model::{BlockId, FieldDescriptor, Link};

    const CONTROL_FLOW: &str = "core::ops::control_flow::ControlFlow";
    let read = |graph: &mut FunctionGraph, block: BlockId, base: &Variable, name: &str, owner| {
        graph
            .push_op_var(
                block,
                OpKind::FieldRead {
                    base: base.clone(),
                    field: FieldDescriptor::new(name, Some(owner)),
                    ty: ValueType::Int,
                    pure: true,
                },
                true,
            )
            .expect("field read")
    };
    let mut graph = FunctionGraph::new("literal_result_question");
    let start = graph.startblock;
    let (join, join_in) = graph.create_block_with_arg_vars(2);
    let mut arms = Vec::new();
    for variant in ["Ok", "Err"] {
        let (arm, _) = graph.create_block_with_arg_vars(0);
        let carried = graph
            .push_op_var(arm, OpKind::ConstStr(variant.as_bytes().to_vec()), true)
            .expect("carried");
        let shell = graph
            .push_op_var(
                arm,
                OpKind::Call {
                    target: CallTarget::synthetic_transparent_ctor_with_owner(
                        vec![result_owner.into()],
                        variant,
                    ),
                    args: Vec::new(),
                    result_ty: ValueType::Ref(Some(format!("{result_owner}::{variant}"))),
                },
                true,
            )
            .expect("shell");
        let (value, ty) = if variant == "Ok" {
            (
                LinkArg::Const(Constant::new(ConstValue::Int(7))),
                ValueType::Int,
            )
        } else {
            (LinkArg::Value(carried.clone()), ValueType::Ref(None))
        };
        graph.push_op_var(
            arm,
            OpKind::FieldWrite {
                base: shell.clone(),
                field: FieldDescriptor::new("__pos_0", Some(format!("{result_owner}::{variant}"))),
                value,
                ty,
            },
            false,
        );
        graph.set_goto(arm, join, vec![carried, shell]);
        arms.push(arm);
    }
    let cond = graph
        .push_op_var(start, OpKind::ConstBool(true), true)
        .expect("cond");
    graph.block_mut(start).exitswitch = Some(ExitSwitch::Value(cond));
    graph.block_mut(start).exits = vec![
        Link::new_mixed(
            Vec::new(),
            arms[0],
            Some(ExitCase::Const(ConstValue::Int(0))),
        ),
        Link::new_mixed(
            Vec::new(),
            arms[1],
            Some(ExitCase::Const(ConstValue::Int(1))),
        ),
    ];

    let cf = graph
        .push_op_var(
            join,
            OpKind::Call {
                target: CallTarget::method("branch", Some("core::result::Result".into())),
                args: vec![LinkArg::Value(join_in[1].clone())],
                result_ty: ValueType::Ref(None),
            },
            true,
        )
        .expect("branch");
    let (disc_block, disc_in) = graph.create_block_with_arg_vars(2);
    graph.set_goto(join, disc_block, vec![join_in[0].clone(), cf]);
    let disc = read(
        &mut graph,
        disc_block,
        &disc_in[1],
        "__discriminant",
        CONTROL_FLOW.into(),
    );
    let (cont, cont_in) = graph.create_block_with_arg_vars(2);
    let (brk, brk_in) = graph.create_block_with_arg_vars(1);
    graph.block_mut(disc_block).exitswitch = Some(ExitSwitch::Value(disc));
    graph.block_mut(disc_block).exits = vec![
        Link::new_mixed(
            disc_in.iter().cloned().map(LinkArg::Value).collect(),
            cont,
            Some(ExitCase::Const(ConstValue::Int(0))),
        ),
        Link::new_mixed(
            vec![LinkArg::Value(disc_in[1].clone())],
            brk,
            Some(ExitCase::Const(ConstValue::Int(1))),
        ),
    ];
    let payload = read(
        &mut graph,
        cont,
        &cont_in[1],
        "__pos_0",
        format!("{CONTROL_FLOW}::Continue"),
    );
    graph.set_return(cont, Some(payload));
    let error = read(
        &mut graph,
        brk,
        &brk_in[0],
        "__pos_0",
        format!("{CONTROL_FLOW}::Break"),
    );
    let residual = graph
        .push_op_var(
            brk,
            OpKind::Call {
                target: CallTarget::method("from_residual", Some("core::ops::FromResidual".into())),
                args: vec![LinkArg::Value(error)],
                result_ty: ValueType::Ref(None),
            },
            true,
        )
        .expect("from_residual");
    graph.set_return(brk, Some(residual));
    (graph, [arms[0], arms[1], join, cont])
}

fn literal_question_carrier() -> crate::ErrorCarrierSpec<'static> {
    crate::ErrorCarrierSpec {
        carrier_path: "pyre_interpreter::error::PyError",
        ..Default::default()
    }
}

/// `flowcontext.py` `RAISE_VARARGS`: the raising arm leaves, the other arm
/// falls through. `Ok` enters the continue block with the payload, `Err`
/// keeps its shell as a plain `return Err`.
#[test]
fn literal_result_question_threads_each_arm() {
    use crate::flowspace::model::ConstValue;
    use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;

    let (mut graph, [ok, err, join, cont]) =
        literal_result_question("core::result::Result<i64,PyError>");
    let ok_carried = graph.block(ok).operations[0].result.clone().unwrap();
    let err_shell = graph.block(err).operations[1].result.clone().unwrap();
    // The `Ok` payload is a constant, so only the `__pos_0` read has a type.
    let read = graph.block(cont).operations[0].result.clone().unwrap();
    read.set_concretetype(Some(LowLevelType::Signed));
    let rewritten = super::rewire_literal_result_questions(&mut graph, literal_question_carrier());
    assert_eq!(rewritten, 1, "{}", graph.dump());
    assert_eq!(
        graph.block(cont).inputargs[1].concretetype(),
        Some(LowLevelType::Signed)
    );

    let [ok_link] = graph.block(ok).exits.as_slice() else {
        panic!("Ok arm exits: {}", graph.dump());
    };
    assert_eq!(ok_link.target, cont);
    assert_eq!(ok_link.args[0], LinkArg::Value(ok_carried));
    let LinkArg::Const(payload) = &ok_link.args[1] else {
        panic!("Ok arm passes {:?}", ok_link.args[1]);
    };
    assert_eq!(payload.value, ConstValue::Int(7));
    assert_eq!(graph.block(ok).operations.len(), 1, "the Ok shell is gone");
    assert!(graph.block(cont).operations.is_empty(), "no __pos_0 read");
    assert_eq!(
        graph.block(cont).exits[0].args[0],
        LinkArg::Value(graph.block(cont).inputargs[1].clone())
    );

    let [err_link] = graph.block(err).exits.as_slice() else {
        panic!("Err arm exits: {}", graph.dump());
    };
    assert_eq!(err_link.target, graph.returnblock);
    assert_eq!(err_link.args, vec![LinkArg::Value(err_shell)]);
    assert!(graph.block(join).operations.is_empty(), "join unreachable");
}

/// `from_residual` of another error type calls `From::from`; the arm is not
/// a plain raise and the site keeps its `branch`.
#[test]
fn literal_result_question_of_another_error_is_left_alone() {
    let (mut graph, [_, _, join, _]) =
        literal_result_question("core::result::Result<i64,OtherError>");
    let before = graph.dump();
    let rewritten = super::rewire_literal_result_questions(&mut graph, literal_question_carrier());
    assert_eq!(rewritten, 0);
    assert_eq!(graph.dump(), before);
    assert_eq!(graph.block(join).operations.len(), 1);
}

/// `producer()?` under a root scope. The `from_residual` block passes every
/// local to the block that closes the scope, which reads only the residual and
/// the scope word. The unread ones (`simplify.py` `transform_dead_op_vars`) do
/// not decline the site, and the error path still closes the scope.
#[test]
fn result_question_ignores_unread_locals_on_the_error_path() {
    use crate::flowspace::model::ConstValue;
    use crate::model::{FieldDescriptor, Link};

    const CONTROL_FLOW: &str = "core::ops::control_flow::ControlFlow";
    const RESULT: &str = "core::result::Result<i64,KeyError>";
    let read = |base: &Variable, name: &str, owner: String| OpKind::FieldRead {
        base: base.clone(),
        field: FieldDescriptor::new(name, Some(owner)),
        ty: ValueType::Int,
        pure: true,
    };
    let call = |target: CallTarget, args: &[&Variable], result_ty: ValueType| OpKind::Call {
        target,
        args: args.iter().map(|v| LinkArg::Value((*v).clone())).collect(),
        result_ty,
    };
    let values = |vars: &[&Variable]| -> Vec<LinkArg> {
        vars.iter().map(|v| LinkArg::Value((*v).clone())).collect()
    };

    let mut graph = FunctionGraph::new("result_question_error_path");
    let start = graph.startblock;
    let scope = graph
        .push_op_var(
            start,
            call(
                CallTarget::function_path(["push_scope"]),
                &[],
                ValueType::Int,
            ),
            true,
        )
        .expect("scope");
    let result = graph
        .push_op_var(
            start,
            call(
                CallTarget::function_path(["producer"]),
                &[],
                ValueType::Ref(Some(RESULT.into())),
            ),
            true,
        )
        .expect("result");
    let (branch, b_in) = graph.create_block_with_arg_vars(2);
    graph.set_goto(start, branch, vec![scope, result]);
    let cf = graph
        .push_op_var(
            branch,
            call(
                CallTarget::method("branch", Some("core::result::Result".into())),
                &[&b_in[1]],
                ValueType::Ref(None),
            ),
            true,
        )
        .expect("branch");
    let (switch, c_in) = graph.create_block_with_arg_vars(3);
    graph.set_goto(
        branch,
        switch,
        vec![b_in[0].clone(), b_in[1].clone(), cf.clone()],
    );
    let disc = graph
        .push_op_var(
            switch,
            read(&c_in[2], "__discriminant", CONTROL_FLOW.into()),
            true,
        )
        .expect("disc");
    let (cont, cont_in) = graph.create_block_with_arg_vars(4);
    let (brk, brk_in) = graph.create_block_with_arg_vars(4);
    let locals = values(&[&c_in[0], &c_in[1], &c_in[2], &disc]);
    graph.block_mut(switch).exitswitch = Some(ExitSwitch::Value(disc));
    graph.block_mut(switch).exits = vec![
        Link::new_mixed(
            locals.clone(),
            cont,
            Some(ExitCase::Const(ConstValue::Int(0))),
        ),
        Link::new_mixed(locals, brk, Some(ExitCase::Const(ConstValue::Int(1)))),
    ];
    graph.set_return(cont, Some(cont_in[0].clone()));

    let error = graph
        .push_op_var(
            brk,
            read(&brk_in[2], "__pos_0", format!("{CONTROL_FLOW}::Break")),
            true,
        )
        .expect("error");
    let residual = graph
        .push_op_var(
            brk,
            call(
                CallTarget::method("from_residual", Some("core::ops::FromResidual".into())),
                &[&error],
                ValueType::Ref(None),
            ),
            true,
        )
        .expect("from_residual");
    let (close, close_in) = graph.create_block_with_arg_vars(6);
    let mut forwarded = vec![residual];
    forwarded.extend(brk_in);
    forwarded.push(error);
    graph.set_goto(brk, close, forwarded);
    graph.push_op_var(
        close,
        call(
            CallTarget::function_path(["close_scope"]),
            &[&close_in[1]],
            ValueType::Void,
        ),
        false,
    );
    graph.set_return(close, Some(close_in[0].clone()));

    let site = super::ResultTrySite {
        branch_result_var: cf,
        result_owner: RESULT.into(),
        ok_owner: format!("{RESULT}::Ok"),
        err_owner: format!("{RESULT}::Err"),
        ok_ty: ValueType::Int,
        err_ty: ValueType::Int,
        ok_is_raw_u8: false,
        err_is_raw_u8: false,
        err_class: None,
        recv_err_ast: "KeyError".into(),
        ok_vsid: None,
        err_vsid: None,
    };
    let owners = super::ResultTryReturnOwners {
        result_owner: RESULT.into(),
        err_owner: format!("{RESULT}::Err"),
        err_ty: ValueType::Int,
        err_ast: "KeyError".into(),
        err_vsid: None,
    };
    let stats = super::rewire_result_try_call_sites(&mut graph, &[site], Some(owners));
    assert_eq!(stats.rewritten, 1, "{}", graph.dump());

    let [ok_link, err_link] = graph.block(start).exits.as_slice() else {
        panic!("producer exits: {}", graph.dump());
    };
    assert_eq!(graph.block(ok_link.target).exits[0].target, cont);
    let [to_close] = graph.block(err_link.target).exits.as_slice() else {
        panic!("Err arm exits: {}", graph.dump());
    };
    assert_eq!(to_close.target, close);
    assert_eq!(to_close.args.len(), 2, "residual and scope word");
}

fn steal_branch_behind_hop(
    graph: &mut FunctionGraph,
    join: crate::model::BlockId,
) -> (crate::model::BlockId, Vec<Variable>) {
    let join_in = graph.block(join).inputargs.clone();
    let ops = std::mem::take(&mut graph.block_mut(join).operations);
    let exits = std::mem::take(&mut graph.block_mut(join).exits);
    assert_eq!(ops.len(), 1, "join holds the branch");
    assert_eq!(exits.len(), 1, "join has one exit");
    let disc = exits[0].target;
    let cf = ops[0].result.clone().expect("branch result");
    let (hop, hop_in) = graph.create_block_with_arg_vars(2);
    let (branch_b, branch_in) = graph.create_block_with_arg_vars(2);
    graph.set_goto(join, hop, join_in);
    graph.push_op_var(
        hop,
        OpKind::Call {
            target: CallTarget::function_path(["cleanup"]),
            args: vec![LinkArg::Value(hop_in[0].clone())],
            result_ty: ValueType::Void,
        },
        false,
    );
    graph.set_goto(hop, branch_b, hop_in.clone());
    let mut branch_op = ops.into_iter().next().expect("branch op");
    if let OpKind::Call { args, .. } = &mut branch_op.kind {
        *args = vec![LinkArg::Value(branch_in[1].clone())];
    }
    graph.block_mut(branch_b).operations.push(branch_op);
    graph.set_goto(branch_b, disc, vec![branch_in[0].clone(), cf]);
    (hop, hop_in)
}

fn literal_result_question_with_hop(
    result_owner: &str,
) -> (FunctionGraph, [crate::model::BlockId; 5]) {
    let (mut graph, [ok, err, join, cont]) = literal_result_question(result_owner);
    let (hop, _) = steal_branch_behind_hop(&mut graph, join);
    (graph, [ok, err, join, cont, hop])
}

fn is_cleanup_call(op: &crate::model::SpaceOperation) -> bool {
    matches!(
        &op.kind,
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            ..
        } if segments.as_slice() == ["cleanup"]
    )
}

fn reachable_cleanup_blocks(graph: &FunctionGraph) -> Vec<crate::model::BlockId> {
    graph
        .iterblocks_order()
        .into_iter()
        .filter(|&id| graph.block(id).operations.iter().any(is_cleanup_call))
        .collect()
}

fn reachable_method_call(graph: &FunctionGraph, method: &str) -> bool {
    graph.iterblocks().iter().any(|block| {
        block.operations.iter().any(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::Method { name, .. },
                    ..
                } if name == method
            )
        })
    })
}

fn unique_path(
    graph: &FunctionGraph,
    from: crate::model::BlockId,
    to: crate::model::BlockId,
) -> Vec<crate::model::BlockId> {
    let mut path = vec![from];
    let mut cur = from;
    while cur != to {
        let exits = &graph.block(cur).exits;
        assert_eq!(
            exits.len(),
            1,
            "block {} should have one exit; graph={}",
            cur.0,
            graph.dump()
        );
        let next = exits[0].target;
        assert!(
            !path.contains(&next),
            "cycle at {}; graph={}",
            next.0,
            graph.dump()
        );
        path.push(next);
        cur = next;
    }
    path
}

fn cleanups_on_path(graph: &FunctionGraph, path: &[crate::model::BlockId]) -> usize {
    path.iter()
        .filter(|id| graph.block(**id).operations.iter().any(is_cleanup_call))
        .count()
}

fn resolve_arg(graph: &FunctionGraph, arg: &LinkArg) -> LinkArg {
    match arg {
        LinkArg::Const(_) => arg.clone(),
        LinkArg::Value(var) => {
            for block in graph.iterblocks() {
                if let Some(pos) = block.inputargs.iter().position(|v| v == var) {
                    let preds =
                        crate::front::result_exc::reachable_predecessor_exits(graph, block.id.0);
                    if preds.len() != 1 {
                        continue;
                    }
                    let (pred, exit) = preds[0];
                    return resolve_arg(graph, &graph.blocks[pred].exits[exit].args[pos]);
                }
            }
            arg.clone()
        }
    }
}

fn shell_pos0(graph: &FunctionGraph, shell: &Variable) -> Option<LinkArg> {
    for block in graph.iterblocks() {
        for op in &block.operations {
            if let OpKind::FieldWrite {
                base, field, value, ..
            } = &op.kind
                && *base == *shell
                && field.name == "__pos_0"
            {
                return Some(value.clone());
            }
        }
    }
    None
}

fn assert_hop_rewritten_on_both_paths(
    graph: &FunctionGraph,
    ok: crate::model::BlockId,
    err: crate::model::BlockId,
    cont: crate::model::BlockId,
) {
    use crate::flowspace::model::ConstValue;

    assert_eq!(
        reachable_cleanup_blocks(graph).len(),
        2,
        "cleanup on both copies; graph={}",
        graph.dump()
    );
    assert!(
        !reachable_method_call(graph, "branch"),
        "branch still reachable; graph={}",
        graph.dump()
    );
    assert!(
        !reachable_method_call(graph, "from_residual"),
        "from_residual still reachable; graph={}",
        graph.dump()
    );

    let ok_path = unique_path(graph, ok, cont);
    assert_eq!(
        cleanups_on_path(graph, &ok_path),
        1,
        "Ok path cleanups; graph={}",
        graph.dump()
    );
    let ok_preds = crate::front::result_exc::reachable_predecessor_exits(graph, cont.0);
    assert_eq!(ok_preds.len(), 1, "continue preds; graph={}", graph.dump());
    let (pred, exit) = ok_preds[0];
    let payload = resolve_arg(graph, &graph.blocks[pred].exits[exit].args[1]);
    let LinkArg::Const(constant) = payload else {
        panic!("Ok payload {payload:?}; graph={}", graph.dump());
    };
    assert_eq!(constant.value, ConstValue::Int(7));

    let err_path = unique_path(graph, err, graph.returnblock);
    assert_eq!(
        cleanups_on_path(graph, &err_path),
        1,
        "Err path cleanups; graph={}",
        graph.dump()
    );
    let pred = err_path[err_path.len() - 2];
    let err_link = &graph.block(pred).exits[0];
    assert_eq!(err_link.target, graph.returnblock);
    let LinkArg::Value(shell) = &err_link.args[0] else {
        panic!("Err return {:?}; graph={}", err_link.args, graph.dump());
    };
    let pos0 = shell_pos0(graph, shell).expect("Err __pos_0");
    let err_carried = graph.block(err).operations[0].result.clone().unwrap();
    assert_eq!(resolve_arg(graph, &pos0), LinkArg::Value(err_carried));
}

#[test]
fn literal_result_question_runs_the_hop_on_both_paths() {
    let (mut graph, [ok, err, _, cont, _]) =
        literal_result_question_with_hop("core::result::Result<i64,PyError>");
    let rewritten = super::rewire_literal_result_questions(&mut graph, literal_question_carrier());
    assert_eq!(rewritten, 1, "{}", graph.dump());
    assert_hop_rewritten_on_both_paths(&graph, ok, err, cont);
}

#[test]
fn literal_result_question_splits_work_in_the_branch_block() {
    let (mut graph, [ok, err, join, cont]) =
        literal_result_question("core::result::Result<i64,PyError>");
    let carried = graph.block(join).inputargs[0].clone();
    graph.block_mut(join).operations.insert(
        0,
        crate::model::SpaceOperation {
            result: None,
            kind: OpKind::Call {
                target: CallTarget::function_path(["cleanup"]),
                args: vec![LinkArg::Value(carried)],
                result_ty: ValueType::Void,
            },
        },
    );
    let rewritten = super::rewire_literal_result_questions(&mut graph, literal_question_carrier());
    assert_eq!(rewritten, 1, "{}", graph.dump());
    assert_hop_rewritten_on_both_paths(&graph, ok, err, cont);
}

#[test]
fn literal_result_question_with_two_err_arms() {
    use crate::flowspace::model::ConstValue;
    use crate::model::{FieldDescriptor, Link};

    let owner = "core::result::Result<i64,PyError>";
    let (mut graph, [ok, err, join, _, _]) = literal_result_question_with_hop(owner);
    let (err2, _) = graph.create_block_with_arg_vars(0);
    let carried = graph
        .push_op_var(err2, OpKind::ConstStr(b"Err2".to_vec()), true)
        .expect("carried");
    let shell = graph
        .push_op_var(
            err2,
            OpKind::Call {
                target: CallTarget::synthetic_transparent_ctor_with_owner(
                    vec![owner.into()],
                    "Err",
                ),
                args: Vec::new(),
                result_ty: ValueType::Ref(Some(format!("{owner}::Err"))),
            },
            true,
        )
        .expect("shell");
    graph.push_op_var(
        err2,
        OpKind::FieldWrite {
            base: shell.clone(),
            field: FieldDescriptor::new("__pos_0", Some(format!("{owner}::Err"))),
            value: LinkArg::Value(carried.clone()),
            ty: ValueType::Ref(None),
        },
        false,
    );
    graph.set_goto(err2, join, vec![carried, shell]);
    let start = graph.startblock;
    let n = graph.block(start).exits.len();
    graph.block_mut(start).exits.push(Link::new_mixed(
        Vec::new(),
        err2,
        Some(ExitCase::Const(ConstValue::Int(n as i64))),
    ));

    let rewritten = super::rewire_literal_result_questions(&mut graph, literal_question_carrier());
    assert_eq!(rewritten, 1, "{}", graph.dump());
    assert!(
        !reachable_method_call(&graph, "branch"),
        "branch still reachable; graph={}",
        graph.dump()
    );
    let err_first = graph.block(err).exits[0].target;
    let err2_first = graph.block(err2).exits[0].target;
    assert_eq!(
        err_first,
        err2_first,
        "one exceptional copy; graph={}",
        graph.dump()
    );
    let ok_first = graph.block(ok).exits[0].target;
    assert_ne!(
        ok_first,
        err_first,
        "Ok copy is distinct; graph={}",
        graph.dump()
    );
    let preds = crate::front::result_exc::reachable_predecessor_exits(&graph, err_first.0);
    assert_eq!(
        preds.len(),
        2,
        "exceptional copy preds; graph={}",
        graph.dump()
    );
}

#[test]
fn literal_result_question_with_second_consumer_is_left_alone() {
    use crate::model::FieldDescriptor;

    let (mut graph, [_, _, _, _, hop]) =
        literal_result_question_with_hop("core::result::Result<i64,PyError>");
    let shell = graph.block(hop).inputargs[1].clone();
    graph.push_op_var(
        hop,
        OpKind::FieldRead {
            base: shell,
            field: FieldDescriptor::new(
                "__discriminant",
                Some("core::result::Result<i64,PyError>".into()),
            ),
            ty: ValueType::Int,
            pure: true,
        },
        true,
    );
    let before = graph.dump();
    let rewritten = super::rewire_literal_result_questions(&mut graph, literal_question_carrier());
    assert_eq!(rewritten, 0);
    assert_eq!(graph.dump(), before);
}

#[test]
fn literal_result_question_with_conditional_hop_is_left_alone() {
    use crate::flowspace::model::ConstValue;
    use crate::model::Link;

    let (mut graph, [_, _, _, _, hop]) =
        literal_result_question_with_hop("core::result::Result<i64,PyError>");
    let hop_in = graph.block(hop).inputargs.clone();
    let (sink, _) = graph.create_block_with_arg_vars(2);
    graph.set_return(sink, None);
    let flag = graph
        .push_op_var(hop, OpKind::ConstBool(true), true)
        .expect("flag");
    let first = graph.block(hop).exits[0].clone();
    graph.block_mut(hop).exitswitch = Some(ExitSwitch::Value(flag));
    graph.block_mut(hop).exits = vec![
        first,
        Link::new_mixed(
            hop_in.iter().cloned().map(LinkArg::Value).collect(),
            sink,
            Some(ExitCase::Const(ConstValue::Int(1))),
        ),
    ];
    let before = graph.dump();
    let rewritten = super::rewire_literal_result_questions(&mut graph, literal_question_carrier());
    assert_eq!(rewritten, 0);
    assert_eq!(graph.dump(), before);
}

#[test]
fn literal_result_question_with_a_doubled_shell_slot_is_left_alone() {
    let (mut graph, [_, _, _, _, hop]) =
        literal_result_question_with_hop("core::result::Result<i64,PyError>");
    let branch = graph.block(hop).exits[0].target;
    let extra = graph.alloc_value_var();
    graph.push_inputarg_var(branch, extra);
    let shell = graph.block(hop).inputargs[1].clone();
    graph.block_mut(hop).exits[0]
        .args
        .push(LinkArg::Value(shell));
    let before = graph.dump();
    let rewritten = super::rewire_literal_result_questions(&mut graph, literal_question_carrier());
    assert_eq!(rewritten, 0);
    assert_eq!(graph.dump(), before);
}

#[test]
fn unit_ok_question_drops_the_payload_slot() {
    let owner = "core::result::Result<(),PyError>";
    let (mut graph, [ok, err, join, _]) = literal_result_question(owner);
    {
        let ops = &mut graph.block_mut(ok).operations;
        if let OpKind::Call {
            target, result_ty, ..
        } = &mut ops[1].kind
        {
            *target = CallTarget::synthetic_transparent_ctor_with_owner(vec![owner.into()], "Ok")
                .with_payload_void();
            *result_ty = ValueType::Ref(Some(format!("{owner}::Ok")));
        }
        ops.retain(|op| {
            !matches!(
                &op.kind,
                OpKind::FieldWrite { field, .. } if field.name == "__pos_0"
            )
        });
    }
    steal_branch_behind_hop(&mut graph, join);
    let rewritten = super::rewire_literal_result_questions(&mut graph, literal_question_carrier());
    assert_eq!(rewritten, 1, "{}", graph.dump());
    let ok_first = graph.block(ok).exits[0].target;
    let err_first = graph.block(err).exits[0].target;
    assert_eq!(
        graph.block(ok_first).inputargs.len() + 1,
        graph.block(err_first).inputargs.len(),
        "normal copy drops the payload slot; graph={}",
        graph.dump()
    );
}

#[test]
fn joined_call_arms_question_has_no_reachable_branch() {
    let owner = "core::result::Result<i64,PyError>";
    let (mut graph, [ok, err, join, _]) = literal_result_question(owner);
    steal_branch_behind_hop(&mut graph, join);
    let mut calls = Vec::new();
    for (arm, name) in [(ok, "call_one"), (err, "call_two")] {
        graph.block_mut(arm).operations.clear();
        let carried = graph
            .push_op_var(arm, OpKind::ConstStr(name.as_bytes().to_vec()), true)
            .expect("carried");
        let result = graph
            .push_op_var(
                arm,
                OpKind::Call {
                    target: CallTarget::function_path([name]),
                    args: Vec::new(),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .expect("call");
        graph.set_goto(arm, join, vec![carried, result.clone()]);
        calls.push(crate::front::result_exc::ResultExcCall::new(
            result,
            Some("<i64,PyError>".into()),
            ValueType::Int,
        ));
    }
    let outcome = crate::front::result_exc::rewire_result_exc_call_sites(
        &mut graph,
        &calls,
        true,
        literal_question_carrier(),
        &mut [],
    )
    .expect("rewire_result_exc_call_sites");
    assert!(
        outcome.rewrapped >= 2,
        "both calls rewrapped; graph={}",
        graph.dump()
    );
    let rewritten = super::rewire_literal_result_questions(&mut graph, literal_question_carrier());
    assert_eq!(rewritten, 1, "{}", graph.dump());
    assert!(
        !reachable_method_call(&graph, "branch"),
        "branch still reachable; graph={}",
        graph.dump()
    );
}

/// `Result<Wtf8Buf, E>::Ok.__pos_0` has no tuple intern. The write's
/// type is the declared field kind (`InstanceRepr.rtype_setattr` /
/// `Struct._flds`), not `Ref(None)`.
#[test]
fn result_exc_ok_payload_write_uses_declared_str() {
    let mut graph = FunctionGraph::new("ok_wtf8buf");
    let block = graph.startblock;
    let payload = graph
        .push_op_var(block, OpKind::ConstStr(Vec::new()), true)
        .expect("payload");
    let ctor = super::AggregateCtor {
        target: CallTarget::synthetic_transparent_enum_variant_ctor(
            vec![
                "core".into(),
                "result".into(),
                "Result<Wtf8Buf,PyError>".into(),
            ],
            "Ok".to_string(),
            0,
        ),
        result_owner: "core::result::Result<Wtf8Buf,PyError>::Ok".into(),
        owner_id: None,
        owner_path: vec![
            "core".into(),
            "result".into(),
            "Result<Wtf8Buf,PyError>".into(),
        ],
        ctor_name: "Ok".into(),
        fields: vec![super::AggregateField {
            name: "__pos_0".into(),
            void: false,
            harvested_llptr: None,
            narrow_root: None,
            window: false,
            dyn_fat: false,
            pair_slice: false,
            fat_struct: false,
            list_ref: false,
            tagged_raw_option: false,
            tagged_int_option: None,
            raw_u8: false,
            str_value: false,
            list_of_str: false,
            raw_owned_root: None,
            owner_root: None,
            cell_address: false,
            peeled_shared_primitive: false,
            by_value_struct: None,
            rust_vec_null: None,
            declared_value_type: Some(ValueType::Str),
            ty: ValueType::Str,
            skip_signed_paint: false,
        }],
        raw: false,
    };
    super::emit_aggregate_ctor(&mut graph, block, &ctor, &[payload]).expect("ctor");
    let ty = graph
        .blocks
        .iter()
        .flat_map(|b| &b.operations)
        .find_map(|op| match &op.kind {
            OpKind::FieldWrite { field, ty, .. } if field.name == "__pos_0" => Some(ty.clone()),
            _ => None,
        });
    assert_eq!(ty.as_ref(), Some(&ValueType::Str));
}
