//! Carrier `map_err` after `result_exc` hung LastException on the call.
//!
//! A plain Result dest is a regular call of the extracted
//! `core::result::<Impl>::map_err` helper
//! (`match self { Ok(t) => Ok(t), Err(e) => Err(op(e)) }`). This adapter is
//! the exceptiontransform half
//! (`translator/exceptiontransform.py::ExceptionTransformer.transform_block`):
//! Ok forwards T; Err calls the mapper and raises.

use crate::flowspace::model::Variable;
use crate::front::option_variant::{
    close_goto_mixed, emit_narrow, emit_sum_variant, map_source, reproduce_exit_args,
    struct_id_from_enum_owner_spelling,
};
use crate::front::result_exc::emit_callable;
use crate::model::{
    CallTarget, FieldDescriptor, FunctionGraph, LinkArg, OpKind, SpaceOperation, ValueType,
};

#[derive(Clone)]
pub(crate) struct ResultMapErrSite {
    pub result_var: Variable,
    pub receiver_owner: String,
    pub receiver_ok_owner: String,
    pub receiver_err_owner: String,
    pub result_owner: String,
    pub result_err_owner: String,
    pub call_once_owner: String,
    pub ok_ty: ValueType,
    pub ok_class_root: Option<String>,
    pub err_ty: ValueType,
    pub err_class_root: Option<String>,
    pub mapped_err_ty: ValueType,
    pub mapped_err_class_root: Option<String>,
    pub args_tuple_suffix: String,
    /// Set when the mapper is a function item (`map_err(named_fn)`), not a
    /// closure. The Err arm is then a direct call, the same shape as
    /// `Option::map(opt, named_fn)`.
    pub fn_item_segments: Option<Vec<String>>,
    /// True only when every captured field recursively needs no destructor.
    /// Other closure environments stay on the fail-closed path until MIR Drop
    /// lowering can preserve their conditional destruction on the Ok arm.
    pub closure_env_is_trivially_dropless: bool,
    pub receiver_ok_vsid: Option<majit_ir::descr::StructId>,
    pub receiver_err_vsid: Option<majit_ir::descr::StructId>,
    pub result_err_vsid: Option<majit_ir::descr::StructId>,
}

fn is_map_err_call(kind: &OpKind) -> bool {
    match kind {
        OpKind::Call {
            target: CallTarget::Method { name, .. },
            args,
            ..
        } if args.len() == 2 && name == "map_err" => true,
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } if args.len() == 2 && segments.last().map(String::as_str) == Some("map_err") => true,
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } if args.len() == 2
            && segments
                .last()
                .is_some_and(|leaf| leaf.starts_with("map_err__spec_")) =>
        {
            true
        }
        _ => false,
    }
}

/// A recorded site with the operands of its call.
///
/// `result_exc` gives the call a fresh result once the shell becomes an
/// exception edge (`remint_call_as_payload`), so `result_var` stops naming
/// it. The operands stay: `(receiver, mapper)` finds the call afterwards.
pub(crate) struct BoundMapErrSite {
    site: ResultMapErrSite,
    args: Vec<LinkArg>,
}

/// Bind each recorded site to its call while `result_var` still names it. A
/// site with no call left was on an arm simplify dropped.
pub(crate) fn bind_result_map_err_sites(
    graph: &FunctionGraph,
    sites: Vec<ResultMapErrSite>,
) -> Vec<BoundMapErrSite> {
    sites
        .into_iter()
        .filter_map(|site| {
            let args = map_err_calls(graph)
                .find_map(|(result, args)| (result == &site.result_var).then(|| args.to_vec()))?;
            Some(BoundMapErrSite { site, args })
        })
        .collect()
}

/// `(result, operands)` of every `map_err` call.
fn map_err_calls(graph: &FunctionGraph) -> impl Iterator<Item = (&Variable, &[LinkArg])> {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter(|op| is_map_err_call(&op.kind))
        .filter_map(|op| match &op.kind {
            OpKind::Call { args, .. } => Some((op.result.as_ref()?, args.as_slice())),
            _ => None,
        })
}

pub(crate) fn rewire_result_map_err_sites(
    graph: &mut FunctionGraph,
    sites: Vec<BoundMapErrSite>,
) -> usize {
    let mut rewritten = 0;
    for BoundMapErrSite { mut site, args } in sites {
        let Some(result) = map_err_calls(graph).find_map(|(result, call_args)| {
            (result == &site.result_var || call_args == args).then(|| result.clone())
        }) else {
            continue;
        };
        site.result_var = result;
        rewritten += usize::from(rewire_one(graph, &site).is_ok());
    }
    rewritten
}

fn rewire_one(graph: &mut FunctionGraph, site: &ResultMapErrSite) -> Result<(), String> {
    let name = graph.name.clone();
    if !site.closure_env_is_trivially_dropless {
        return Err(format!(
            "{name}: Result::map_err closure captures values whose Ok-arm destruction is not lowered"
        ));
    }
    let a = graph
        .blocks
        .iter()
        .position(|block| {
            block
                .operations
                .iter()
                .any(|op| op.result.as_ref() == Some(&site.result_var))
        })
        .ok_or_else(|| format!("{name}: Result::map_err result has no producer block"))?;
    let call_idx = graph.blocks[a]
        .operations
        .iter()
        .position(|op| op.result.as_ref() == Some(&site.result_var))
        .ok_or_else(|| format!("{name}: Result::map_err producer vanished"))?;
    if call_idx + 1 != graph.blocks[a].operations.len() {
        return Err(format!(
            "{name}: Result::map_err is not the block's last op"
        ));
    }
    let (receiver, env) = match &graph.blocks[a].operations[call_idx].kind {
        OpKind::Call {
            target: CallTarget::Method { name, .. },
            args,
            ..
        } if name == "map_err" && args.len() == 2 => (args[0].clone(), args[1].clone()),
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } if args.len() == 2 && segments.last().map(String::as_str) == Some("map_err") => {
            (args[0].clone(), args[1].clone())
        }
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } if args.len() == 2
            && segments
                .last()
                .is_some_and(|leaf| leaf.starts_with("map_err__spec_")) =>
        {
            (args[0].clone(), args[1].clone())
        }
        other => return Err(format!("{name}: recorded map_err site changed: {other:?}")),
    };
    // result_exc hangs LastException on a dest-is-carrier call. This
    // rewrite then completes that decision: receiver Ok forwards T to
    // the normal edge, receiver Err calls the mapper and raises. A
    // value dest stays the extracted helper graph.
    let exception_lowered = matches!(
        graph.blocks[a].exitswitch,
        Some(crate::model::ExitSwitch::LastException)
    );
    if !exception_lowered {
        return Err(format!(
            "{name}: Result::map_err is not a LastException site"
        ));
    }
    if graph.blocks[a].exits.len() != 2 {
        return Err(format!(
            "{name}: Result::map_err LastException block does not have two exits"
        ));
    }
    let saved_exit = graph.blocks[a]
        .exits
        .iter()
        .find(|exit| exit.exitcase.is_none())
        .cloned()
        .ok_or_else(|| format!("{name}: Result::map_err has no normal exception edge"))?;
    let saved_exception_exit = graph.blocks[a]
        .exits
        .iter()
        .find(|exit| exit.exitcase.is_some())
        .cloned()
        .ok_or_else(|| format!("{name}: Result::map_err has no exceptional edge"))?;
    let target = saved_exit.target;
    let mut carried = Vec::new();
    for arg in &saved_exit.args {
        if let LinkArg::Value(value) = arg
            && *value != site.result_var
            && !carried.contains(value)
        {
            carried.push(value.clone());
        }
    }

    let mut ok_sources = carried.clone();
    if !ok_sources.contains(&receiver) {
        ok_sources.push(receiver.clone().into_variable());
    }
    let mut err_sources = ok_sources.clone();
    if site.fn_item_segments.is_none() && !err_sources.contains(&env) {
        err_sources.push(env.clone().into_variable());
    }
    // Validate the complete exception destination before adding any blocks.
    // Like ExceptionTransformer.transform_block / insert_matching, a rejected
    // transformation must leave the original exception graph intact. Identity
    // inputs let the rewrap validator check the same mappings without issuing
    // fresh SSA variables or populating orphan call_once operations.
    let last_exception = saved_exception_exit
        .last_exception
        .as_ref()
        .and_then(LinkArg::as_variable)
        .ok_or_else(|| format!("{name}: exceptional map_err edge lacks last_exception"))?;
    let last_exc_value = saved_exception_exit
        .last_exc_value
        .as_ref()
        .and_then(LinkArg::as_variable)
        .ok_or_else(|| format!("{name}: exceptional map_err edge lacks last_exc_value"))?;
    for arg in &saved_exception_exit.args {
        if let LinkArg::Value(value) = arg
            && value != last_exception
            && value != last_exc_value
            && !err_sources.contains(value)
        {
            return Err(format!(
                "{name}: exceptional map_err edge carries an unthreaded value"
            ));
        }
    }
    if saved_exception_exit.target != graph.exceptblock {
        bypass_rewrap_handler_args(
            graph,
            &saved_exception_exit,
            &site.result_var,
            &err_sources,
            &err_sources,
            &site.result_err_owner,
            &name,
        )?;
    }
    let (ok_block, ok_inputs) = graph.create_block_with_arg_vars(ok_sources.len());
    let (err_block, err_inputs) = graph.create_block_with_arg_vars(err_sources.len());

    // `Ok(())`: no `__pos_0` field (`result_exc` `unit_ok`,
    // `pairtype(Repr, VoidRepr).convert_from_to` Constant(None, Void)).
    let ok_is_void = matches!(site.ok_ty, ValueType::Void);
    let ok_payload = if ok_is_void {
        emit_void_unit(graph, ok_block)
    } else {
        let receiver_ok = map_source(&ok_sources, &ok_inputs, &receiver)
            .ok_or_else(|| format!("{name}: Result receiver not threaded into Ok arm"))?;
        read_payload(
            graph,
            ok_block,
            receiver_ok,
            &site.receiver_ok_owner,
            site.receiver_ok_vsid,
            site.ok_ty.clone(),
        )
    };
    let ok_payload = emit_narrow(graph, ok_block, ok_payload, &site.ok_class_root);
    let ok_args = reproduce_exit_args(
        &saved_exit,
        &site.result_var,
        &ok_payload,
        &ok_sources,
        &ok_inputs,
        &name,
    )?;
    close_goto_mixed(graph, ok_block, target, ok_args);

    let receiver_err = map_source(&err_sources, &err_inputs, &receiver)
        .ok_or_else(|| format!("{name}: Result receiver not threaded into Err arm"))?;
    let err_payload = read_payload(
        graph,
        err_block,
        receiver_err,
        &site.receiver_err_owner,
        site.receiver_err_vsid,
        site.err_ty.clone(),
    );
    let err_payload = emit_narrow(graph, err_block, err_payload, &site.err_class_root);
    let env_err = if site.fn_item_segments.is_some() {
        None
    } else {
        Some(
            map_source(&err_sources, &err_inputs, &env)
                .ok_or_else(|| format!("{name}: closure env not threaded into Err arm"))?,
        )
    };
    let mapped = emit_callable(
        graph,
        err_block,
        env_err,
        &site.call_once_owner,
        site.fn_item_segments.as_deref(),
        None,
        None,
        Some(crate::front::result_exc::ClosureArgsItem {
            value: err_payload,
            value_ty: site.err_ty.clone(),
            class_root: site.err_class_root.clone(),
            gc_mut_ref_root: None,
        }),
        site.mapped_err_ty.clone(),
        &site.args_tuple_suffix,
    )?;
    let mapped = emit_narrow(graph, err_block, mapped, &site.mapped_err_class_root);
    // result_exc has already made the map_err call a can-raise site. Keep
    // that exact exceptional destination: a `?` site targets exceptblock,
    // while catch_and_rewrap targets its local Err-shell rebuilding arm.
    if saved_exception_exit.target != graph.exceptblock {
        // `catch_and_rewrap` only converted the old call into an exception
        // edge so its local handler could recreate the value-encoded
        // Result.  The mapper has already produced the carrier that handler
        // would reconstruct; build the Err shell here and bypass the
        // carrier -> exception object -> carrier round trip.  Besides an
        // avoidable allocation, PyError::from_exc_object cannot preserve
        // carrier-only state such as attach_tb or reraise_lasti.
        let err_result = emit_sum_variant(
            graph,
            err_block,
            &site.result_owner,
            "Err",
            1,
            Some((&site.result_err_owner, mapped, site.mapped_err_ty.clone())),
            site.result_err_vsid,
        );
        let (rewrap_target, rewrap_args) = bypass_rewrap_handler_args(
            graph,
            &saved_exception_exit,
            &err_result,
            &err_sources,
            &err_inputs,
            &site.result_err_owner,
            &name,
        )?;
        close_goto_mixed(graph, err_block, rewrap_target, rewrap_args);
    } else {
        // `raise mapped`. `exc_from_raise` records `etype = type(mapped)`
        // and the exceptblock link. `codewriter::error_carrier_edges`
        // rewrites that raise to `to_exc_object(mapped)`.
        crate::front::exc_from_raise::set_raise_from_instance(graph, err_block, mapped);
    }

    let a_id = graph.blocks[a].id;
    graph.blocks[a].operations.truncate(call_idx);
    let disc = graph.alloc_value_var();
    graph.block_mut(a_id).operations.push(SpaceOperation {
        result: Some(disc.clone()),
        kind: OpKind::FieldRead {
            base: receiver.into_variable(),
            field: FieldDescriptor {
                name: "__discriminant".to_string(),
                owner_root: Some(site.receiver_owner.clone()),
                owner_id: site
                    .receiver_ok_vsid
                    .or_else(|| struct_id_from_enum_owner_spelling(&site.receiver_owner)),
                base_is_deref: None,
                taken_by_address: false,
                inline_vec: false,
                vec_part: None,
                owner_declared_gc: None,
                owner_typeptr_hint: false,
                host_index: None,
                scalar_word: None,
                declared_fn_ptr: false,
            },
            ty: ValueType::Int,
            pure: true,
        },
    });
    graph.set_branch(a_id, disc, err_block, err_sources, ok_block, ok_sources);
    Ok(())
}

/// Close `block` with `raise carrier`.
///
/// `exc_from_raise` records `etype = type(carrier)` and the `(etype, evalue)`
/// link to `exceptblock`. `codewriter::error_carrier_edges` rewrites a raise
/// of that shape to `to_exc_object(carrier)`. Copying `carrier` into both
/// exception slots leaves no `type(evalue)` producer, so that pass treats the
/// link as an already-materialised propagation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn raise_carrier_on_exception_edge(
    graph: &mut FunctionGraph,
    block: crate::model::BlockId,
    carrier: Variable,
    exceptional: &crate::model::Link,
    _sources: &[Variable],
    _inputs: &[Variable],
    _spec: crate::ErrorCarrierSpec<'_>,
    name: &str,
) -> Result<(), String> {
    if exceptional.target != graph.exceptblock {
        return Err(format!("{name}: carrier raise does not target exceptblock"));
    }
    if exceptional
        .last_exception
        .as_ref()
        .and_then(LinkArg::as_variable)
        .is_none()
        || exceptional
            .last_exc_value
            .as_ref()
            .and_then(LinkArg::as_variable)
            .is_none()
    {
        return Err(format!("{name}: exceptional edge lacks its exception pair"));
    }
    crate::front::exc_from_raise::set_raise_from_instance(graph, block, carrier);
    Ok(())
}

/// Bypass the local handler installed by `result_exc::catch_and_rewrap`.
///
/// That handler receives the original non-result live values followed by the
/// exception pair, converts `last_exc_value` back into the error carrier, and
/// builds the Err shell consumed by the untouched custom match.  A lowered
/// `map_err` Err arm already owns the mapped carrier, so route a shell built
/// from that exact value to the handler's successor and remap the other live
/// values through this arm's inputargs.
fn bypass_rewrap_handler_args(
    graph: &FunctionGraph,
    exceptional: &crate::model::Link,
    err_result: &Variable,
    err_sources: &[Variable],
    err_inputs: &[Variable],
    result_err_owner: &str,
    name: &str,
) -> Result<(crate::model::BlockId, Vec<LinkArg>), String> {
    let handler = &graph.blocks[exceptional.target.0];
    if handler.exitswitch.is_some() || handler.exits.len() != 1 {
        return Err(format!(
            "{name}: map_err rewrap handler is not a single plain forwarding block"
        ));
    }
    let exit = &handler.exits[0];
    if exit.exitcase.is_some() || exit.last_exception.is_some() || exit.last_exc_value.is_some() {
        return Err(format!(
            "{name}: map_err rewrap handler exit is not a plain goto"
        ));
    }
    let shell = handler
        .operations
        .iter()
        .find_map(|op| match &op.kind {
            OpKind::Call { target, .. }
                if crate::front::result_exc::result_ctor_kind(target) == Some(true)
                    && op.result.as_ref().is_some_and(|result| {
                        handler.operations.iter().any(|write| {
                            matches!(
                                &write.kind,
                                OpKind::FieldWrite { base, field, .. }
                                    if base == result
                                        && field.name == "__pos_0"
                                        && field.owner_root.as_deref() == Some(result_err_owner)
                            )
                        })
                    }) =>
            {
                op.result.clone()
            }
            _ => None,
        })
        .ok_or_else(|| format!("{name}: map_err rewrap handler lacks its Err shell"))?;
    if exceptional.args.len() != handler.inputargs.len() {
        return Err(format!(
            "{name}: map_err rewrap handler input arity does not match its exceptional edge"
        ));
    }
    let mut args = Vec::with_capacity(exit.args.len());
    for arg in &exit.args {
        match arg {
            LinkArg::Const(value) => args.push(LinkArg::Const(value.clone())),
            LinkArg::Value(value) if *value == shell => {
                args.push(LinkArg::Value(err_result.clone()))
            }
            LinkArg::Value(value) => {
                let pos = handler
                    .inputargs
                    .iter()
                    .position(|input| input == value)
                    .ok_or_else(|| {
                        format!("{name}: map_err rewrap handler forwards an unknown value")
                    })?;
                let LinkArg::Value(source) = &exceptional.args[pos] else {
                    return Err(format!(
                        "{name}: map_err rewrap handler input is sourced from a constant"
                    ));
                };
                let remapped = map_source(err_sources, err_inputs, source).ok_or_else(|| {
                    format!("{name}: map_err rewrap handler carries an unthreaded value")
                })?;
                args.push(LinkArg::Value(remapped));
            }
        }
    }
    Ok((exit.target, args))
}

fn emit_void_unit(graph: &mut FunctionGraph, block: crate::model::BlockId) -> Variable {
    let unit = graph.alloc_value_var_with_type(crate::model::ConcreteType::Void);
    graph.block_mut(block).operations.push(SpaceOperation {
        result: Some(unit.clone()),
        kind: OpKind::ConstNone,
    });
    unit
}

fn read_payload(
    graph: &mut FunctionGraph,
    block: crate::model::BlockId,
    receiver: Variable,
    owner: &str,
    owner_id: Option<majit_ir::descr::StructId>,
    ty: ValueType,
) -> Variable {
    let payload = graph.alloc_value_var();
    graph.block_mut(block).operations.push(SpaceOperation {
        result: Some(payload.clone()),
        kind: OpKind::FieldRead {
            base: receiver,
            field: FieldDescriptor {
                name: "__pos_0".to_string(),
                owner_root: Some(owner.to_string()),
                owner_id: owner_id.or_else(|| struct_id_from_enum_owner_spelling(owner)),
                base_is_deref: None,
                taken_by_address: false,
                inline_vec: false,
                vec_part: None,
                owner_declared_gc: None,
                owner_typeptr_hint: false,
                host_index: None,
                scalar_word: None,
                declared_fn_ptr: false,
            },
            ty,
            pure: true,
        },
    });
    payload
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_exception_edges_leave_the_graph_unchanged() {
        for defect in [
            "none",
            "last_exception",
            "last_exc_value",
            "unthreaded",
            "rewrap",
        ] {
            let mut graph = FunctionGraph::new("map_err_invalid_exception");
            let entry = graph.startblock;
            let receiver = graph.push_op_var(entry, OpKind::ConstInt(1), true).unwrap();
            let env = graph.push_op_var(entry, OpKind::ConstInt(2), true).unwrap();
            let result = graph
                .push_op_var(
                    entry,
                    OpKind::Call {
                        target: CallTarget::method("map_err", Some("Result".into())),
                        args: crate::model::call_args(vec![receiver, env]),
                        result_ty: ValueType::Ref(None),
                    },
                    true,
                )
                .unwrap();
            let (normal, _) = graph.create_block_with_arg_vars(1);
            graph.set_return(normal, None);
            let etype = graph.alloc_value_var();
            let evalue = graph.alloc_value_var();
            let mut exceptional = crate::model::Link::new_mixed(
                vec![
                    LinkArg::Value(etype.clone()),
                    LinkArg::Value(evalue.clone()),
                ],
                graph.exceptblock,
                Some(crate::model::exception_exitcase()),
            );
            exceptional.last_exception = Some(LinkArg::Value(etype));
            exceptional.last_exc_value = Some(LinkArg::Value(evalue));
            match defect {
                "none" => {}
                "last_exception" => exceptional.last_exception = None,
                "last_exc_value" => exceptional.last_exc_value = None,
                "unthreaded" => exceptional
                    .args
                    .push(LinkArg::Value(graph.alloc_value_var())),
                "rewrap" => exceptional.target = normal,
                _ => unreachable!(),
            }
            graph.set_control_flow_metadata(
                entry,
                Some(crate::model::ExitSwitch::LastException),
                vec![
                    crate::model::Link::new_mixed(
                        vec![LinkArg::Value(result.clone())],
                        normal,
                        None,
                    ),
                    exceptional,
                ],
            );
            let mut site = fixture_site(result);
            site.closure_env_is_trivially_dropless = true;
            let before = format!("{graph:?}");
            let rewritten = rewire_sites(&mut graph, vec![site]);
            assert_eq!(rewritten, usize::from(defect == "none"), "{defect}");
            let unchanged = format!("{graph:?}") == before;
            assert_eq!(unchanged, defect != "none", "{defect}");
        }
    }

    fn rewire_sites(graph: &mut FunctionGraph, sites: Vec<ResultMapErrSite>) -> usize {
        let bound = bind_result_map_err_sites(graph, sites);
        rewire_result_map_err_sites(graph, bound)
    }

    /// `parse(a).map_err(f)?; parse(b).map_err(g)?`: the sites are recorded
    /// in lowering order, which is not block order, and `result_exc` has
    /// given both calls a fresh result. Each Err arm calls its own mapper.
    #[test]
    fn reminted_sites_keep_their_own_mapper_whatever_the_recording_order() {
        let mut graph = FunctionGraph::new("map_err_two_sites_fixture");
        let mut block = graph.startblock;
        let mut sites = Vec::new();
        for mapper in ["fixture::first", "fixture::second"] {
            let receiver = graph.push_op_var(block, OpKind::ConstInt(1), true).unwrap();
            let env = graph
                .push_op_var(
                    block,
                    OpKind::New {
                        owner: mapper.into(),
                        owner_id: None,
                    },
                    true,
                )
                .unwrap();
            let result = graph
                .push_op_var(
                    block,
                    OpKind::Call {
                        target: CallTarget::method("map_err", Some("Result".into())),
                        args: crate::model::call_args(vec![receiver, env]),
                        result_ty: ValueType::Ref(None),
                    },
                    true,
                )
                .unwrap();
            let (normal, _) = graph.create_block_with_arg_vars(1);
            let etype = graph.alloc_value_var();
            let evalue = graph.alloc_value_var();
            let mut exceptional = crate::model::Link::new_mixed(
                vec![
                    LinkArg::Value(etype.clone()),
                    LinkArg::Value(evalue.clone()),
                ],
                graph.exceptblock,
                Some(crate::model::exception_exitcase()),
            );
            exceptional.last_exception = Some(LinkArg::Value(etype));
            exceptional.last_exc_value = Some(LinkArg::Value(evalue));
            graph.set_control_flow_metadata(
                block,
                Some(crate::model::ExitSwitch::LastException),
                vec![
                    crate::model::Link::new_mixed(
                        vec![LinkArg::Value(result.clone())],
                        normal,
                        None,
                    ),
                    exceptional,
                ],
            );
            let mut site = fixture_site(result);
            site.closure_env_is_trivially_dropless = true;
            site.call_once_owner = mapper.into();
            sites.push(site);
            block = normal;
        }
        graph.set_return(block, None);
        sites.reverse();
        let shells: Vec<Variable> = sites.iter().map(|site| site.result_var.clone()).collect();
        let bound = bind_result_map_err_sites(&graph, sites);
        for shell in &shells {
            let payload = shell.copy();
            for block in &mut graph.blocks {
                for op in &mut block.operations {
                    if op.result.as_ref() == Some(shell) {
                        op.result = Some(payload.clone());
                    }
                }
                for arg in block.exits.iter_mut().flat_map(|link| &mut link.args) {
                    if arg.as_variable() == Some(shell) {
                        *arg = LinkArg::Value(payload.clone());
                    }
                }
            }
        }

        assert_eq!(rewire_result_map_err_sites(&mut graph, bound), 2);

        let mut checked = Vec::new();
        for block in &graph.blocks {
            let Some(env) = block.operations.iter().find_map(|op| match &op.kind {
                OpKind::New { owner, .. } => Some(owner.clone()),
                _ => None,
            }) else {
                continue;
            };
            let called: Vec<String> = block
                .exits
                .iter()
                .flat_map(|link| &graph.blocks[link.target.0].operations)
                .filter_map(|op| match &op.kind {
                    OpKind::Call {
                        target:
                            CallTarget::Method {
                                name,
                                receiver_root: Some(root),
                                ..
                            },
                        ..
                    } if name == "call_once" => Some(root.clone()),
                    _ => None,
                })
                .collect();
            assert_eq!(called, std::slice::from_ref(&env));
            checked.push(env);
        }
        assert_eq!(checked, ["fixture::first", "fixture::second"]);
    }

    fn fixture_site(result_var: Variable) -> ResultMapErrSite {
        ResultMapErrSite {
            result_var,
            receiver_owner: "core::result::Result<i64,str>".into(),
            receiver_ok_owner: "core::result::Result<i64,str>::Ok".into(),
            receiver_err_owner: "core::result::Result<i64,str>::Err".into(),
            result_owner: "core::result::Result<i64,Error>".into(),
            result_err_owner: "core::result::Result<i64,Error>::Err".into(),
            call_once_owner: "fixture::closure".into(),
            ok_ty: ValueType::Int,
            ok_class_root: None,
            err_ty: ValueType::Str,
            err_class_root: None,
            mapped_err_ty: ValueType::Ref(Some("Error".into())),
            mapped_err_class_root: Some("Error".into()),
            args_tuple_suffix: "<str>".into(),
            fn_item_segments: None,
            closure_env_is_trivially_dropless: false,
            receiver_ok_vsid: None,
            receiver_err_vsid: None,
            result_err_vsid: None,
        }
    }

    #[test]
    fn exception_lowered_map_err_bypasses_rewrap_without_carrier_round_trip() {
        let mut graph = FunctionGraph::new("map_err_catch_fixture");
        let entry = graph.startblock;
        let receiver = graph.push_op_var(entry, OpKind::ConstInt(1), true).unwrap();
        let env = graph.push_op_var(entry, OpKind::ConstInt(2), true).unwrap();
        let carried = graph.push_op_var(entry, OpKind::ConstInt(3), true).unwrap();
        let result = graph
            .push_op_var(
                entry,
                OpKind::Call {
                    target: CallTarget::method("map_err", Some("Result".into())),
                    args: crate::model::call_args(vec![receiver, env]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let (normal, _) = graph.create_block_with_arg_vars(2);
        graph.set_return(normal, None);
        let (catch, catch_inputs) = graph.create_block_with_arg_vars(3);
        let reconstructed = graph
            .push_op_var(
                catch,
                OpKind::Call {
                    target: CallTarget::method("from_exc_object", Some("Error".into())),
                    args: crate::model::call_args(vec![catch_inputs[2].clone()]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let old_shell = crate::front::result_exc::build_shell(
            &mut graph,
            catch,
            "Err",
            reconstructed,
            ValueType::Ref(None),
            "<i64,Error>",
            None,
            None,
        )
        .expect("i64 Err shell");
        let (downstream, _) = graph.create_block_with_arg_vars(2);
        graph.set_return(downstream, None);
        graph.set_goto(catch, downstream, vec![catch_inputs[0].clone(), old_shell]);
        let etype = graph.alloc_value_var();
        let evalue = graph.alloc_value_var();
        let mut exceptional = crate::model::Link::new_mixed(
            vec![
                LinkArg::Value(carried.clone()),
                LinkArg::Value(etype.clone()),
                LinkArg::Value(evalue.clone()),
            ],
            catch,
            Some(crate::model::exception_exitcase()),
        );
        exceptional.last_exception = Some(LinkArg::Value(etype));
        exceptional.last_exc_value = Some(LinkArg::Value(evalue));
        graph.set_control_flow_metadata(
            entry,
            Some(crate::model::ExitSwitch::LastException),
            vec![
                crate::model::Link::new_mixed(
                    vec![
                        LinkArg::Value(result.clone()),
                        LinkArg::Value(carried.clone()),
                    ],
                    normal,
                    None,
                ),
                exceptional,
            ],
        );

        let mut site = fixture_site(result);
        site.closure_env_is_trivially_dropless = true;
        assert_eq!(rewire_sites(&mut graph, vec![site]), 1);

        let err_arm = graph
            .blocks
            .iter()
            .find(|block| {
                block.operations.iter().any(|op| {
                    matches!(
                        &op.kind,
                        OpKind::Call { target: CallTarget::Method { name, .. }, .. }
                            if name == "call_once"
                    )
                })
            })
            .expect("Err arm must call the mapper");
        assert!(!err_arm.operations.iter().any(|op| {
            matches!(
                &op.kind,
                OpKind::Call { target: CallTarget::FunctionPath { segments, .. }, .. }
                    if segments == &["fixture".to_string(), "to_exc_object".to_string()]
            )
        }));
        assert_eq!(err_arm.exits.len(), 1);
        assert_eq!(err_arm.exits[0].target, downstream);
        assert_ne!(err_arm.exits[0].target, catch);
        assert_eq!(err_arm.exits[0].args.len(), 2);
        let carried_alias = err_arm.exits[0].args[0]
            .as_variable()
            .expect("carried value stays a Variable");
        assert!(err_arm.inputargs.contains(carried_alias));
        assert!(err_arm.operations.iter().any(|op| {
            matches!(
                &op.kind,
                OpKind::FieldWrite { field, value: LinkArg::Value(_), .. }
                    if field.owner_root.as_deref()
                        == Some("core::result::Result<i64,Error>::Err")
            )
        }));
    }

    #[test]
    fn exception_lowered_map_err_raises_the_mapped_carrier() {
        let mut graph = FunctionGraph::new("map_err_propagate_fixture");
        let entry = graph.startblock;
        let receiver = graph.push_op_var(entry, OpKind::ConstInt(1), true).unwrap();
        let env = graph.push_op_var(entry, OpKind::ConstInt(2), true).unwrap();
        let result = graph
            .push_op_var(
                entry,
                OpKind::Call {
                    target: CallTarget::method("map_err", Some("Result".into())),
                    args: crate::model::call_args(vec![receiver, env]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let (normal, _) = graph.create_block_with_arg_vars(1);
        graph.set_return(normal, None);
        let etype = graph.alloc_value_var();
        let evalue = graph.alloc_value_var();
        let mut exceptional = crate::model::Link::new_mixed(
            vec![
                LinkArg::Value(etype.clone()),
                LinkArg::Value(evalue.clone()),
            ],
            graph.exceptblock,
            Some(crate::model::exception_exitcase()),
        );
        exceptional.last_exception = Some(LinkArg::Value(etype));
        exceptional.last_exc_value = Some(LinkArg::Value(evalue));
        graph.set_control_flow_metadata(
            entry,
            Some(crate::model::ExitSwitch::LastException),
            vec![
                crate::model::Link::new_mixed(vec![LinkArg::Value(result.clone())], normal, None),
                exceptional,
            ],
        );

        let mut site = fixture_site(result);
        site.closure_env_is_trivially_dropless = true;
        assert_eq!(rewire_sites(&mut graph, vec![site]), 1);

        let err_arm = graph
            .blocks
            .iter()
            .find(|block| {
                block.operations.iter().any(|op| {
                    matches!(
                        &op.kind,
                        OpKind::Call { target: CallTarget::Method { name, .. }, .. }
                            if name == "call_once"
                    )
                })
            })
            .expect("Err arm must call the mapper");
        // `raise mapped`: `etype = type(mapped)`, then the exceptblock link.
        // The codewriter rewrites that raise to `to_exc_object(mapped)`.
        let type_of = err_arm
            .operations
            .last()
            .expect("type(mapped) closes the raise");
        let OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } = &type_of.kind
        else {
            panic!("raise records type(mapped)");
        };
        assert_eq!(segments.as_slice(), ["type".to_string()]);
        let mapped = args[0].as_variable().expect("type() reads the carrier");
        assert_eq!(err_arm.exits.len(), 1);
        assert_eq!(err_arm.exits[0].target, graph.exceptblock);
        assert_eq!(
            err_arm.exits[0].args[0].as_variable(),
            type_of.result.as_ref()
        );
        assert_eq!(err_arm.exits[0].args[1].as_variable(), Some(mapped));
    }
}
