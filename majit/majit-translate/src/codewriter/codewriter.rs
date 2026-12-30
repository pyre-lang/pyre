//! Code generation pipeline — majit's equivalent of `rpython/jit/codewriter/`.
//!
//! ```text
//! rpython/jit/codewriter/          majit-translate/src/codewriter/
//! ├── codewriter.py          →     ├── mod.rs (CodeWriter struct)
//! ├── jtransform.py          →     ├── jtransform.rs
//! ├── flatten.py + assembler.py →  ├── codegen.rs
//! └── call.py                →     └── (call.rs)
//! ```

use std::sync::Arc;

use crate::assembler::{Assembler, AssemblerExt};
use crate::call::CallControl;
use crate::jitcode::JitCode;
use crate::jtransform::GraphTransformConfig;
use crate::model::FunctionGraph;
use crate::parse::CallPath;

/// Output of `CodeWriter::make_jitcodes` — the populated JitCode registry
/// paired with its alloc-order index view.
///
/// Parity shape: RPython `rpython/jit/codewriter/call.py:87-88` holds two
/// fields on `CallControl` itself — `self.jitcodes = {}` (graph-keyed dict)
/// and `self.all_jitcodes = []` (alloc-order list). Pyre preserves both
/// fields on `CallControl` and additionally returns them as a single value
/// from `make_jitcodes`. TODO: upstream
/// callers (`warmspot.py:281-282`) read `self.all_jitcodes` off the
/// CallControl directly; pyre pairs the two views so that downstream
/// consumers (e.g. `crate::generated::all_jitcodes`) receive one value and
/// do not need to pass `CallControl` around to perform later lookups.
pub struct AllJitCodes {
    /// RPython `call.py CallControl.__init__ self.jitcodes = {}` (graph-keyed dict). Pyre's
    /// graph identity at this boundary is `CallPath`.
    pub by_path: indexmap::IndexMap<CallPath, Arc<JitCode>>,
    /// RPython `call.py:88 self.all_jitcodes = []` (alloc-order list). The
    /// `jitcode.index == i` invariant from `codewriter.py:80` is enforced
    /// by `CallControl::collect_jitcodes_in_alloc_order`.
    pub in_order: Vec<Arc<JitCode>>,
}

impl AllJitCodes {
    pub fn len(&self) -> usize {
        self.in_order.len()
    }

    pub fn is_empty(&self) -> bool {
        self.in_order.is_empty()
    }

    pub fn get(&self, path: &CallPath) -> Option<&Arc<JitCode>> {
        self.by_path.get(path)
    }
}

/// RPython: `codewriter.py::CodeWriter`.
///
/// Orchestrates the full JitCode generation pipeline:
///   annotate → rtype → jtransform → regalloc → flatten → liveness → assemble
///
/// RPython's CodeWriter owns both the Assembler and CallControl.
/// In majit, CallControl is passed by `&mut` reference to avoid
/// lifetime entanglement with the Transformer's borrows.
pub struct CodeWriter {
    /// RPython: `self.assembler = Assembler()` (codewriter.py).
    pub assembler: Assembler,
    /// RPython: `self.debug = True` (codewriter.py:18).
    pub debug: bool,
    /// Lazy program-wide `CallRegistry` for the
    /// MAJIT_RTYPER dual-gate (cf. `transform_graph_to_jitcode`).
    /// Built on first use from `callcontrol.function_graphs()` and
    /// reused across every dual-gated graph in the same CodeWriter
    /// run, mirroring upstream `Bookkeeper.descs` lifecycle (one
    /// descs map per `Translator` driving an `RPythonAnnotator`).
    real_rtyper_registry: std::cell::RefCell<
        Option<std::rc::Rc<crate::translator::rtyper::call_registry::CallRegistry>>,
    >,
}

/// `codewriter` as `MetaInterpStaticData.finish_setup` sees it: this
/// `CodeWriter` does not own its `CallControl`, so the pair stands in for
/// `codewriter.callcontrol`.
pub struct CodeWriterWithCallControl<'a> {
    pub codewriter: &'a CodeWriter,
    pub callcontrol: &'a CallControl,
}

impl majit_jitcode::codewriter::codewriter::CodeWriterSetup for CodeWriterWithCallControl<'_> {
    fn assembler(&self) -> &Assembler {
        &self.codewriter.assembler
    }

    fn virtualref_info(&self) -> Option<&std::sync::Arc<dyn crate::call::VirtualRefInfoHandle>> {
        self.callcontrol.virtualref_info.as_ref()
    }

    fn callinfocollection(&self) -> &majit_ir::CallInfoCollection {
        &self.callcontrol.callinfocollection
    }

    fn has_libffi_call(&self) -> bool {
        self.callcontrol.has_libffi_call
    }
}

/// The `translator` that `simplify.py transform_dead_op_vars` hands to
/// `has_no_side_effects`: callee graphs come from `callcontrol`, and
/// `translator.rtyper.already_seen` from the prepass session in `registry`.
/// Without a registry nothing was specialized.
struct DeadCallLookup<'a> {
    callcontrol: &'a CallControl,
    registry: Option<&'a crate::translator::rtyper::call_registry::CallRegistry>,
}

impl crate::model::ModelGraphLookup for DeadCallLookup<'_> {
    fn direct_graph(
        &self,
        target: &crate::model::CallTarget,
    ) -> Option<(crate::parse::CallPath, std::rc::Rc<FunctionGraph>)> {
        self.callcontrol.target_to_path_and_graph(target)
    }

    fn indirect_graph(&self, path: &crate::parse::CallPath) -> Option<std::rc::Rc<FunctionGraph>> {
        self.callcontrol.function_graphs().get(path)
    }

    fn rtyper_already_seen(&self, path: &crate::parse::CallPath) -> bool {
        self.registry.is_some_and(|registry| {
            registry.rtyper_already_seen(&self.callcontrol.function_graphs().canonical_path(path))
        })
    }
}

/// Name `path` in the census row that ratchets assembled `abort` markers.
fn record_abort_markers(ssarepr: &crate::flatten::SSARepr, path: &crate::parse::CallPath) {
    use crate::model::{OpKind, UnknownKind, UnsupportedExprKind};

    if !crate::decline::enabled() {
        return;
    }
    let markers = ssarepr.insns.iter().filter_map(|insn| match insn {
        crate::flatten::FlatOp::Op(op) => match &op.kind {
            OpKind::Abort { kind } => Some(kind),
            _ => None,
        },
        _ => None,
    });
    let subject = path.display_name();
    let mut marked = false;
    for kind in markers {
        marked = true;
        let class = match kind {
            UnknownKind::MacroStmt => "macro-statement",
            UnknownKind::UnsupportedLiteral { .. } => "unsupported-literal",
            UnknownKind::UnsupportedExpr { variant } => match variant {
                UnsupportedExprKind::RawAddr => "raw-address",
                UnsupportedExprKind::HostHelperRefused => "host-helper-refused",
                UnsupportedExprKind::OtherExpr => "unwired-ref-result",
                _ => "unsupported-expression",
            },
        };
        crate::decline::record_reason(
            crate::decline::gate::ABORT_MARKER,
            class,
            &format!("{kind:?}"),
            &subject,
        );
    }
    if !marked {
        crate::decline::observe_accept(
            crate::decline::gate::ABORT_MARKER,
            "no-marker (ACCEPT, not a decline)",
            &subject,
        );
    }
}

/// The `remove_obvious_noops` nested helper of `all.py backend_optimizations`.
/// `prejit_backend_optimizations` already runs constfold, remove_asserts,
/// merge_if_blocks and this cleanup on the candidate set. This function
/// serves only a graph that is not in that set.
fn prejit_remove_obvious_noops(
    graph: &crate::flowspace::model::FunctionGraph,
    translator: &crate::translator::translator::TranslationContext,
) {
    crate::translator::backendopt::removenoops::remove_same_as(graph);
    crate::translator::simplify::eliminate_empty_blocks(graph);
    crate::translator::simplify::transform_dead_op_vars(graph, Some(translator));
    crate::translator::backendopt::removenoops::remove_duplicate_casts(graph, translator);
}

/// Point every `direct_call` of `graph` whose callee graph is a key of
/// `replacement` at the graph it maps to. Builds a new function pointer
/// (`lltype.py _func.__setattr__` forbids mutating the existing object).
fn retarget_direct_calls(
    graph: &crate::flowspace::model::FunctionGraph,
    replacement: &std::collections::HashMap<
        crate::flowspace::model::GraphKey,
        crate::flowspace::model::GraphRef,
    >,
) {
    use crate::flowspace::model::{ConstValue, GraphKey, Hlvalue};
    use crate::translator::rtyper::lltypesystem::lltype::{
        _ptr_obj, PtrObj, functionptr_with_attrs,
    };

    for block in graph.iterblocks() {
        for op in &mut block.borrow_mut().operations {
            if op.opname != "direct_call" {
                continue;
            }
            let Some(Hlvalue::Constant(c)) = op.args.first_mut() else {
                continue;
            };
            let (TYPE, name, callable, attrs, target) = {
                let ConstValue::LLPtr(ptr) = &c.value else {
                    continue;
                };
                let PtrObj::Strong(_ptr_obj::Func(func)) = &ptr._obj0 else {
                    continue;
                };
                let Some(id) = func.graph else {
                    continue;
                };
                let Some(target) = replacement.get(&GraphKey::from_usize(id)) else {
                    continue;
                };
                (
                    func.TYPE.clone(),
                    func._name.clone(),
                    func._callable.clone(),
                    func.attrs.clone(),
                    target.clone(),
                )
            };
            c.value = ConstValue::LLPtr(Box::new(functionptr_with_attrs(
                TYPE,
                &name,
                Some(GraphKey::of(&target).as_usize()),
                Some(target),
                callable,
                attrs,
            )));
        }
    }
}

/// `warmspot.py WarmRunnerDesc.prejit_optimizations`:
/// `backend_optimizations(self.translator, graphs=graphs, …)`.
///
/// `copies` pairs each shared rtyped graph with the private copy that is
/// optimized; `own` holds the graphs nothing else reads, optimized in place.
/// Calls between members meet on the copies while the pipeline runs. The
/// calls it leaves name the shared graphs again, the identity every later
/// lookup uses.
fn prejit_backend_optimizations(
    copies: &[(
        crate::flowspace::model::GraphRef,
        crate::flowspace::model::GraphRef,
    )],
    own: &[crate::flowspace::model::GraphRef],
    translator: std::rc::Rc<crate::translator::translator::TranslationContext>,
) -> Result<(), crate::translator::tool::taskengine::TaskError> {
    use crate::config::config::OptionValue;
    use crate::flowspace::model::GraphKey;

    let graphs: Vec<_> = copies
        .iter()
        .map(|(_, copy)| copy)
        .chain(own)
        .cloned()
        .collect();
    let to_copy = copies
        .iter()
        .map(|(shared, copy)| (GraphKey::of(shared), copy.clone()))
        .collect();
    let to_shared = copies
        .iter()
        .map(|(shared, copy)| (GraphKey::of(copy), shared.clone()))
        .collect();
    for graph in &graphs {
        retarget_direct_calls(&graph.borrow(), &to_copy);
    }
    crate::translator::backendopt::all::backend_optimizations(
        translator,
        Some(graphs.clone()),
        false,
        false,
        vec![
            ("merge_if_blocks".to_string(), OptionValue::Bool(true)),
            ("constfold".to_string(), OptionValue::Bool(true)),
            ("remove_asserts".to_string(), OptionValue::Bool(true)),
            ("really_remove_asserts".to_string(), OptionValue::Bool(true)),
            (
                "replace_we_are_jitted".to_string(),
                OptionValue::Bool(false),
            ),
            // `remove_mallocs` (`backendopt/malloc.rs`) is not ported and returns an error.
            ("mallocs".to_string(), OptionValue::Bool(false)),
        ],
        None,
    )?;
    for graph in &graphs {
        retarget_direct_calls(&graph.borrow(), &to_shared);
    }
    Ok(())
}

/// Skip-arm type publish: `rtyper.py specialize` runs
/// `annotator.simplify` (`transform.py transform_dead_code`) before
/// specializing blocks (`legacy_resolve::resolve_types`).
fn skip_arm_tdc_then_resolve(
    graph: &mut FunctionGraph,
    followed: &mut crate::translator::rtyper::legacy_annotator::LinksFollowed,
    bookkeeper: &std::rc::Rc<crate::annotator::bookkeeper::Bookkeeper>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) {
    crate::translator::rtyper::legacy_annotator::transform_dead_code_after_annotate(
        graph, followed, bookkeeper,
    );
    crate::translator::rtyper::legacy_resolve::resolve_types(graph, raw_alloc_flavor_structs);
}

/// `rnone.py` `pairtype(NoneRepr, Repr).convert_from_to` is
/// `inputconst(r_to, None)`. A value the annotator narrowed to `s_None`
/// (`follow_link` improving by an `is_` / `bool` `knowntypedata`) has
/// `NoneRepr`, lowleveltype Void. Every consumer converts it into its own
/// repr: a call argument into the callee parameter (`rpbc.py`
/// `FunctionReprBase.call`, `hop.inputargs`, for a direct call and an
/// indirect-call family alike), a stored value into the field / item repr
/// (`rclass.py InstanceRepr.rtype_setattr`, `rlist.py rtype_setitem`), a
/// link arg into the target inputarg's repr (`rtyper.py
/// insert_link_conversions`). The converted constant sits at the block
/// start, where it cannot follow the block's `raising_op`.
fn convert_none_operands(graph: &mut FunctionGraph, callcontrol: &CallControl) {
    use crate::flowspace::model::Variable;
    use crate::model::{ConcreteType, LinkArg, OpKind, SpaceOperation, ValueType};
    use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
    use majit_ir::value::Type;

    fn is_none_repr(v: &Variable) -> bool {
        FunctionGraph::concretetype_of(v) == ConcreteType::Void
            && matches!(
                v.annotation.borrow().as_deref(),
                Some(crate::annotator::model::SomeValue::None_(_))
            )
    }
    fn is_none_arg(arg: &LinkArg) -> bool {
        matches!(arg, LinkArg::Value(v) if is_none_repr(v))
    }
    /// The reprs whose `convert_const` takes `None` to a null pointer:
    /// `rpbc.py` function and frozen PBC reprs, `rnone.py NoneRepr`,
    /// `rclass.py InstanceRepr`, `rstr.py` string reprs,
    /// `rbytearray.py ByteArrayRepr`, `rlist.py` / `rdict.py` reprs and
    /// `rweakref.py BaseWeakRefRepr`. Every other repr falls back to
    /// `rmodel.py Repr.convert_const`, whose `typeOf(None)` check raises
    /// `TyperError` (numbers, characters, `PtrRepr`, `AddressRepr`,
    /// `TupleRepr`, `ClassRepr`, ...).
    fn accepts_none(s: &crate::annotator::model::SomeValue) -> bool {
        use crate::annotator::model::SomeValue;
        matches!(
            s,
            SomeValue::PBC(_)
                | SomeValue::None_(_)
                | SomeValue::Instance(_)
                | SomeValue::Exception(_)
                | SomeValue::String(_)
                | SomeValue::UnicodeString(_)
                | SomeValue::ByteArray(_)
                | SomeValue::List(_)
                | SomeValue::Dict(_)
                | SomeValue::WeakRef(_)
        )
    }

    /// `inputconst(r_to, None)` for a call parameter or stored field / item
    /// of type `ty`, i.e. `r_to.convert_const(None)`.
    ///
    /// `annotation` is the consumer's own annotation where it has one (a
    /// callee parameter, an instance field's `attrdef.s_value`); one outside
    /// `accepts_none` names a repr that refuses `None`. `dest` is the
    /// committed formal's lowleveltype where the consumer has one (the
    /// direct callee's, or an indirect call family's witness graph's): a
    /// primitive (`rmodel.py Repr.convert_const` of a number, a character,
    /// an address) refuses `None`, except the `Char` of a nullable `SomePBC`
    /// function set (`SmallFunctionSetPBCRepr`) and the `Address` of a
    /// `SomePBC` of unrelated frozen PBCs (`MultipleUnrelatedFrozenPBCRepr`).
    ///
    /// Otherwise the type decides: an instance or string repr (null GC
    /// pointer), a raw instance pointer word (`rclass.py
    /// InstanceRepr.convert_const`: `null_instance()`), or a
    /// `FunctionsPBCRepr` (`rpbc.py convert_const`: `nullptr(FUNCTYPE)`).
    /// `ValueType` spells the last two `Int`, the same tag as a `Signed`
    /// number (`rint.py IntegerRepr.convert_const` raises) and as a
    /// `PtrRepr` word (`rptr.py PtrRepr.convert_const` defers to
    /// `Repr.convert_const`, which raises), and a `Ptr` lowleveltype is
    /// shared by the raw instance and the `PtrRepr`. So an `Int`
    /// destination takes the null word only when an annotation accepting
    /// `None` names the repr: a callee parameter's, or an instance field's
    /// `attrdef.s_value`. A store with neither refuses it.
    /// A type that only a number repr spells refuses `None`; a Void or
    /// `Unknown` type names no repr to convert into.
    fn none_constant(
        graph: &mut FunctionGraph,
        callcontrol: &CallControl,
        ty: &ValueType,
        annotation: Option<&crate::annotator::model::SomeValue>,
        dest: Option<&LowLevelType>,
        nulls: &mut Vec<SpaceOperation>,
    ) -> Option<Variable> {
        if let Some(s) = annotation.filter(|s| !accepts_none(s)) {
            panic!(
                "TyperError: convert_const(None) into a {ty:?} repr of {s:?} ({})",
                graph.name
            );
        }
        // Two `SomePBC` reprs have a primitive lowleveltype and still take
        // `None`:
        // - `rpbc.py SmallFunctionSetPBCRepr.convert_const(None)` is
        //   `chr(0)`: a function set whose lowleveltype is `Char`, and whose
        //   slot 0 is `None` (`descriptions.insert(0, None)` when
        //   `s_pbc.can_be_None`; otherwise `chr(0)` names a real function).
        // - `rpbc.py MultipleFrozenPBCReprBase.convert_const(None)` is
        //   `null_instance()`; `MultipleUnrelatedFrozenPBCRepr`'s
        //   lowleveltype is `llmemory.Address`, whose null is `NULL`.
        let pbc_null = match (dest, annotation) {
            (Some(LowLevelType::Char), Some(crate::annotator::model::SomeValue::PBC(pbc))) => {
                pbc.can_be_none
            }
            (Some(LowLevelType::Address), Some(crate::annotator::model::SomeValue::PBC(_))) => true,
            _ => false,
        };
        if let Some(t) = dest.filter(|t| !pbc_null && t.is_primitive() && **t != LowLevelType::Void)
        {
            panic!(
                "TyperError: convert_const(None) into a {t:?} destination ({})",
                graph.name
            );
        }
        if matches!(
            ty,
            ValueType::Unsigned
                | ValueType::Bool
                | ValueType::Float
                | ValueType::SingleFloat
                | ValueType::Int128
                | ValueType::UInt128
        ) {
            panic!(
                "TyperError: convert_const(None) into a {ty:?} repr ({})",
                graph.name
            );
        }
        let (kind, op) = match callcontrol.value_type_kind(ty)? {
            Type::Ref => (ConcreteType::GcRef, OpKind::ConstRefNull),
            // A raw pointer or function pointer word (`history.getkind`
            // of a raw / `FuncType` `Ptr` is int).
            Type::Int => {
                if annotation.is_none() {
                    panic!(
                        "TyperError: convert_const(None) into an Int destination no annotation names ({})",
                        graph.name
                    );
                }
                (ConcreteType::Signed, OpKind::ConstInt(0))
            }
            _ => return None,
        };
        let var = graph.alloc_value_var_with_type(kind);
        nulls.push(SpaceOperation {
            result: Some(var.clone()),
            kind: op,
        });
        Some(var)
    }

    for idx in 0..graph.blocks.len() {
        let mut nulls: Vec<SpaceOperation> = Vec::new();
        for i in 0..graph.blocks[idx].operations.len() {
            match &graph.blocks[idx].operations[i].kind {
                OpKind::Call { target, args, .. } => {
                    if !args.iter().any(is_none_arg) {
                        continue;
                    }
                    let Some((params, callee)) = callcontrol.callee_arg_types(target) else {
                        continue;
                    };
                    let positions: Vec<usize> =
                        (0..args.len()).filter(|&j| is_none_arg(&args[j])).collect();
                    for j in positions {
                        let Some((ty, annotation)) = params.get(j) else {
                            continue;
                        };
                        // `rnone.py` `convert_from_to` / `rpbc.py`
                        // `FunctionsPBCRepr.convert_const(None)`: a None
                        // argument into a function-pointer destination is
                        // the typed null word (`nullptr(FUNC)`), the same
                        // encoding `insert_link_conversions` uses.
                        if matches!(ty, ValueType::Int) {
                            let start = callee.block(callee.startblock);
                            if let Some(v) = start.inputargs.get(j).cloned() {
                                let root = start.operations.iter().find_map(|op| match &op.kind {
                                    OpKind::Input { class_root, .. }
                                        if op.result.as_ref() == Some(&v) =>
                                    {
                                        class_root.clone()
                                    }
                                    _ => None,
                                });
                                if v.concretetype()
                                    .as_ref()
                                    .is_some_and(FunctionGraph::lltype_is_fn_ptr)
                                    || root.as_deref().is_some_and(
                                        crate::profilefunc_family::spelling_is_profilefunc,
                                    )
                                {
                                    let var = graph.alloc_value_var_with_type(ConcreteType::Signed);
                                    FunctionGraph::copy_fn_ptr_concretetype(&v, &var);
                                    nulls.push(SpaceOperation {
                                        result: Some(var.clone()),
                                        kind: OpKind::ConstInt(0),
                                    });
                                    if let OpKind::Call { args, .. } =
                                        &mut graph.blocks[idx].operations[i].kind
                                    {
                                        args[j] = LinkArg::Value(var);
                                    }
                                    continue;
                                }
                            }
                        }
                        let formal = callee
                            .block(callee.startblock)
                            .inputargs
                            .get(j)
                            .and_then(|v| v.concretetype());
                        let Some(var) = none_constant(
                            graph,
                            callcontrol,
                            ty,
                            annotation.as_deref(),
                            formal.as_ref(),
                            &mut nulls,
                        ) else {
                            continue;
                        };
                        if let OpKind::Call { args, .. } = &mut graph.blocks[idx].operations[i].kind
                        {
                            args[j] = LinkArg::Value(var);
                        }
                    }
                }
                OpKind::IndirectCall { args, graphs, .. } => {
                    if !args.iter().any(is_none_repr) {
                        continue;
                    }
                    let Some((params, anygraph)) = graphs
                        .as_deref()
                        .and_then(|graphs| callcontrol.family_arg_types(graphs))
                    else {
                        continue;
                    };
                    let positions: Vec<usize> = (0..args.len())
                        .filter(|&j| is_none_repr(&args[j]))
                        .collect();
                    for j in positions {
                        let Some((ty, annotation)) = params.get(j) else {
                            continue;
                        };
                        let formal = anygraph
                            .block(anygraph.startblock)
                            .inputargs
                            .get(j)
                            .and_then(|v| v.concretetype());
                        let Some(var) = none_constant(
                            graph,
                            callcontrol,
                            ty,
                            annotation.as_deref(),
                            formal.as_ref(),
                            &mut nulls,
                        ) else {
                            continue;
                        };
                        if let OpKind::IndirectCall { args, .. } =
                            &mut graph.blocks[idx].operations[i].kind
                        {
                            args[j] = var;
                        }
                    }
                }
                OpKind::FieldWrite { value, ty, .. }
                | OpKind::VableFieldWrite { value, ty, .. }
                | OpKind::ArrayWrite {
                    value, item_ty: ty, ..
                }
                | OpKind::InteriorFieldWrite {
                    value, item_ty: ty, ..
                }
                | OpKind::VableArrayWrite {
                    value, item_ty: ty, ..
                } => {
                    if !is_none_arg(value) {
                        continue;
                    }
                    let ty = ty.clone();
                    // `rclass.py InstanceRepr.rtype_setattr`:
                    // `hop.inputargs(self, Void, r_value)` with `r_value` the
                    // repr of the attribute's `attrdef.s_value`, so the
                    // instance field's annotation names the repr `None`
                    // converts into.
                    let field_annotation = match &graph.blocks[idx].operations[i].kind {
                        OpKind::FieldWrite { base, field, .. } => {
                            match base.annotation.borrow().as_deref() {
                                Some(crate::annotator::model::SomeValue::Instance(inst)) => {
                                    inst.classdef.as_ref().and_then(|classdef| {
                                        crate::annotator::classdesc::ClassDef::about_attribute(
                                            classdef,
                                            &field.name,
                                        )
                                    })
                                }
                                _ => None,
                            }
                        }
                        _ => None,
                    };
                    let Some(var) = none_constant(
                        graph,
                        callcontrol,
                        &ty,
                        field_annotation.as_ref(),
                        None,
                        &mut nulls,
                    ) else {
                        continue;
                    };
                    match &mut graph.blocks[idx].operations[i].kind {
                        OpKind::FieldWrite { value, .. }
                        | OpKind::VableFieldWrite { value, .. }
                        | OpKind::ArrayWrite { value, .. }
                        | OpKind::InteriorFieldWrite { value, .. }
                        | OpKind::VableArrayWrite { value, .. } => *value = LinkArg::Value(var),
                        _ => unreachable!(),
                    }
                }
                _ => {}
            }
        }
        // `insert_link_conversions`: the target inputarg's repr is the one
        // its committed concretetype names, refused by an annotation outside
        // `accepts_none`.
        for ei in 0..graph.blocks[idx].exits.len() {
            let link = &graph.blocks[idx].exits[ei];
            let positions: Vec<(usize, ConcreteType, bool)> = link
                .args
                .iter()
                .zip(graph.block(link.target).inputargs.iter())
                .enumerate()
                .filter(|(_, (src, _))| is_none_arg(src))
                .map(|(j, (_, dst))| {
                    let refuses = dst
                        .annotation
                        .borrow()
                        .as_deref()
                        .is_some_and(|s| !accepts_none(s));
                    (j, FunctionGraph::concretetype_of(dst), refuses)
                })
                .collect();
            for (j, kind, refuses) in positions {
                if refuses {
                    panic!(
                        "TyperError: convert_const(None) into a {kind:?} repr that refuses it ({})",
                        graph.name
                    );
                }
                let op = match kind {
                    ConcreteType::GcRef => OpKind::ConstRefNull,
                    ConcreteType::Signed => OpKind::ConstInt(0),
                    _ => continue,
                };
                let var = graph.alloc_value_var_with_type(kind);
                nulls.push(SpaceOperation {
                    result: Some(var.clone()),
                    kind: op,
                });
                graph.blocks[idx].exits[ei].args[j] = LinkArg::Value(var);
            }
        }
        if !nulls.is_empty() {
            graph.blocks[idx].operations.splice(0..0, nulls);
        }
    }
}

impl CodeWriter {
    /// Pair this codewriter with the `CallControl` it drove, for
    /// `MetaInterpStaticData.finish_setup(codewriter)`.
    pub fn with_callcontrol<'a>(
        &'a self,
        callcontrol: &'a CallControl,
    ) -> CodeWriterWithCallControl<'a> {
        CodeWriterWithCallControl {
            codewriter: self,
            callcontrol,
        }
    }

    /// RPython: `CodeWriter.__init__(cpu, jitdrivers_sd)` (codewriter.py).
    ///
    /// `debug` mirrors the class-level default `debug = True`
    /// (`codewriter.py`). Upstream always produces per-jitcode
    /// diagnostic output (`log.dot()` in `print_ssa_repr`), so pyre
    /// matches by defaulting `debug: true`. Tests that want silent
    /// operation may flip the field after construction.
    pub fn new() -> Self {
        Self {
            assembler: Assembler::new(),
            debug: true,
            real_rtyper_registry: std::cell::RefCell::new(None),
        }
    }

    /// `codewriter.py CodeWriter.setup_vrefinfo(self, vrefinfo)`.
    ///
    /// ```python
    /// def setup_vrefinfo(self, vrefinfo):
    ///     # must be called at most once
    ///     assert self.callcontrol.virtualref_info is None
    ///     self.callcontrol.virtualref_info = vrefinfo
    /// ```
    ///
    /// RPython's `CodeWriter` owns `self.callcontrol`; pyre keeps
    /// `CallControl` outside the `CodeWriter` (passed by `&mut` to
    /// `transform_graph_to_jitcode`), so the wrapper takes
    /// `callcontrol` as an explicit parameter and delegates to
    /// [`CallControl::setup_vrefinfo`].  The at-most-once assertion
    /// lives in the delegate.
    pub fn setup_vrefinfo(
        &self,
        callcontrol: &mut CallControl,
        vrefinfo: Arc<dyn crate::call::VirtualRefInfoHandle>,
    ) {
        callcontrol.setup_vrefinfo(vrefinfo);
    }

    /// Drop the two-phase annotator/rtyper session once every pending graph
    /// has been drained into JitCodes.
    pub fn release_real_rtyper_registry(&self) {
        *self.real_rtyper_registry.borrow_mut() = None;
    }

    /// Leftover fn-pointer families whose failed members were typed from
    /// the pointer signature. Empty when this CodeWriter has no registry.
    pub(crate) fn open_fnptr_field_families(&self) -> std::collections::HashSet<(String, String)> {
        self.real_rtyper_registry
            .borrow()
            .as_ref()
            .map(|registry| registry.open_fnptr_field_families())
            .unwrap_or_default()
    }

    /// Get-or-build the program-wide `CallRegistry` for the
    /// MAJIT_RTYPER dual-gate.  Builds once per CodeWriter run and
    /// caches; subsequent calls reuse the same `Rc`.  The registry
    /// is populated from `callcontrol.function_graphs()` — pyre's
    /// program-wide graph map, the production analog of
    /// `SemanticProgram.functions`.
    fn dual_gate_registry(
        &self,
        callcontrol: &CallControl,
    ) -> std::rc::Rc<crate::translator::rtyper::call_registry::CallRegistry> {
        if let Some((registry, bk)) = self
            .real_rtyper_registry
            .borrow()
            .as_ref()
            .map(|existing| (existing.clone(), existing.bookkeeper().clone()))
        {
            callcontrol.set_bookkeeper(bk.clone());
            for (parent, field, child) in callcontrol.prebuilt_ptr_fields() {
                bk.note_prebuilt_ptr_field(*parent, field, *child);
            }
            return registry;
        }
        // One bookkeeper per translation (`rtyper.annotator.bookkeeper`).
        // Reuse a bookkeeper already threaded onto this CallControl so
        // `InstanceRepr.convert_const` / `getuniqueclassdef(value.__class__)`
        // see the interned class; mint only when this session has none.
        let bk = match callcontrol.bookkeeper() {
            Some(existing) => existing,
            None => {
                let minted = std::rc::Rc::new(crate::annotator::bookkeeper::Bookkeeper::new());
                callcontrol.set_bookkeeper(minted.clone());
                minted
            }
        };
        let registry = std::rc::Rc::new(
            crate::translator::rtyper::call_registry::CallRegistry::new(bk),
        );
        registry.set_look_inside_function(callcontrol.look_inside_function().cloned());
        // Driver `specialize:memo` evaluator (`specialize.py memo`
        // `func(*args)`). Attach before populate so
        // `get_or_register_with_func` copies it onto memo GraphFuncs.
        registry.set_memo_host_call(
            callcontrol
                .memo_host_call_keys()
                .iter()
                .map(|path| {
                    crate::translator::rtyper::call_registry::FunctionPathKey::from_segments(
                        path.segments.clone(),
                    )
                })
                .collect(),
            callcontrol.memo_host_call().cloned(),
        );
        // Thread the program-wide struct field shapes into the shared
        // bookkeeper so
        // `getuniqueclassdef_for_struct_root` / `project_struct_field_type`
        // can project a struct's fields onto its classdef when the
        // real-rtyper seed path resolves a `Ref(type_root)` to a class.
        registry.set_struct_fields(std::rc::Rc::new(callcontrol.struct_fields().clone()));
        registry
            .bookkeeper()
            .set_raw_alloc_flavor_structs(callcontrol.raw_alloc_flavor_structs.clone());
        registry
            .bookkeeper()
            .set_immutable_fields_structs(callcontrol.immutable_fields_by_struct.clone());
        registry
            .bookkeeper()
            .set_field0_parents(callcontrol.field0_parents.clone());
        registry
            .bookkeeper()
            .set_freeze_classes(callcontrol.freeze_classes.clone());
        for (parent, field, child) in callcontrol.prebuilt_ptr_fields() {
            registry
                .bookkeeper()
                .note_prebuilt_ptr_field(*parent, field, *child);
        }

        // The carrier class is the program's `OperationError`: it subclasses
        // `Exception` (see `Bookkeeper::set_exception_carrier`). Mint it
        // before the struct-root prologue so first mint wins the base.
        let spec = callcontrol.error_carrier();
        let classdef_path = if spec.carrier_class.is_empty() {
            spec.carrier_path.as_str()
        } else {
            spec.carrier_class.as_str()
        };
        registry.set_exception_carrier(classdef_path);
        if !spec.carrier_class.is_empty() {
            registry.alias_exception_carrier_handle(&spec.carrier_path);
        } else {
            let _ = registry.bookkeeper().exception_carrier_class();
        }
        // `_exception_class_<Enum>` (`argument.py` `class ArgErr(Exception)`).
        // Mint after the carrier so the carrier's first base stays
        // `Exception`, and before struct layouts. `getuniqueclassdef`
        // wires `basedef` here. `assign_inheritance_ids` runs later, in
        // `run_two_phase_prepass`'s inheritance-id barrier (after phase A,
        // before phase B) and in `RPythonTyper::convert_helper_links`
        // after `finish_exceptiondata` and before `_convert_link`.
        // `getclassrepr` (`rclass::getclassrepr`) is demand-driven and
        // must follow those ids before `exception_class_llexitcase`.
        registry
            .bookkeeper()
            .mint_exception_class_hierarchies(&callcontrol.exception_class_hints);
        // Before populate: a `raw:<owner>` stub result asks the bookkeeper
        // for `SomePtr` while the unsafe-fn stubs are registered.
        registry.set_struct_layouts(callcontrol.struct_layouts_handle());
        // Enum `discriminant → variant` tables for the `__discriminant`
        // getattr's narrowing knowntypedata producer.
        registry.set_enum_variant_by_discriminant(std::rc::Rc::new(
            callcontrol.enum_variant_by_discriminant().clone(),
        ));
        // Trait → unique-impl owner map for the generic-receiver seed
        // path (`derive_subject_inputcells` resolves a bound-trait
        // `class_root` through it before the struct-root lookup).
        registry.set_trait_unique_impls(callcontrol.trait_unique_impls().clone());
        // Opt-in receiver-driven dispatch families (issue #346): mint
        // each registered trait's base ClassDef + impl subclasses BEFORE
        // populate's `seed_struct_root_method_members`, so the method
        // seeding attaches the impl methods onto the base-linked subclass
        // and a `dyn Trait` receiver getattr resolves the impl MethodDesc
        // family (attrfamily merge).  Empty for pyre production.
        registry.register_trait_families(callcontrol.trait_family_registrations());
        // PyPy's `Bookkeeper.compute_at_fixpoint` raises through to
        // the caller (`bookkeeper.py`); pyre's dual-gate
        // mirrors that propagation by routing the populate `TyperError`
        // through `is_known_unported`.  Known-unported categories
        // leave a partial registry (the per-graph dual-gate will
        // Skip-classify the affected callsites via the cascade
        // `"not registered in CallRegistry"`).  Unknown errors
        // panic immediately so parity bugs surface here rather than
        // silently shifting downstream behind a Skip mask.
        // Metadata-only stubs for the call-site spellings
        // `populate_call_registry_from_call_graphs` does not register: a
        // stub key is the crate-included `name_path()` verbatim, where the
        // `function_graphs` pass keys on the crate-stripped
        // `{module_path, name}` plus its alias fan-out (see
        // `CallControl::unsafe_fn_stubs`).  The specs are registered
        // INSIDE populate, between its Pass 1 (alias explosion) and Pass 2
        // (callee lift), so a safe-fn body lifted in Pass 2 that references
        // an unsafe callee (`is_cell`, `is_exception`, …) resolves it
        // instead of recording a "not registered" lift error.
        let populate_result =
            crate::translator::rtyper::cutover::populate_call_registry_from_call_graphs(
                callcontrol.function_graphs(),
                &callcontrol.unsafe_fn_stubs,
                &callcontrol.foreign_opaque_method_externals,
                &callcontrol.atomic_load_decls,
                &callcontrol.fun_decl_identity_aliases,
                &registry,
            );
        if let Err(err) = populate_result {
            let msg = format!("{err}");
            if !crate::translator::rtyper::cutover::is_known_unported(&msg) {
                panic!("populate_call_registry_from_call_graphs failed: {msg}");
            }
        }
        // Issue #346: register the just-seeded impl-subclass methods into
        // their ClassDef attr sources (`classdesc.py ClassDesc.find_source_for`)
        // so a family-base / `dyn Trait` receiver getattr resolves the impl
        // MethodDesc family via the attrfamily merge.  No-op for pyre
        // production (no families).
        registry.populate_trait_family_base_attrs(callcontrol.trait_family_registrations());
        // Harvested struct FnPtr fields (`MapdictMixinAccess.getclass`):
        // `FunctionDesc` sources (`ClassRepr.getclsfield` /
        // `ClassDef.add_source_for_attribute`). The map is FnPtr-field
        // families only (`register_fnptr_field_family_path`).
        crate::translator::rtyper::cutover::stamp_fnptr_family_results(
            &registry,
            callcontrol.function_graphs(),
            callcontrol.fnptr_field_family_impls(),
        );
        registry.seed_fnptr_field_pbc_attrs(callcontrol.fnptr_field_family_impls());
        // RPython parity: `Translator.buildannotator()` /
        // `Translator.buildrtyper()` (`translator.py`) construct
        // exactly one annotator and one rtyper per Translator and assert
        // on re-entry.  Pyre mirrors that contract through
        // [`CallRegistry::ensure_session`]
        // (in `call_registry.rs`), which lazily builds a single
        // `(RPythonAnnotator, RPythonTyper)` pair on first use and
        // returns the cached pair on every subsequent
        // `specialize_legacy_graph_with_registry_returning_value_to_var`
        // call.  The
        // registry itself is cached on the `CodeWriter`
        // (`real_rtyper_registry`), so all per-graph subjects of one
        // CodeWriter share the same annotator + rtyper, matching
        // upstream's "one annotator + one rtyper per Translator"
        // semantics.
        *self.real_rtyper_registry.borrow_mut() = Some(registry.clone());
        registry
    }

    /// Two-phase rtyper prepass entry. Annotates the whole portal closure,
    /// THEN rtypes it, populating the shared registry's `two_phase()` cache so
    /// the subsequent per-graph drain reads cached types instead of re-running
    /// the fused per-graph path. The whole
    /// portal closure is annotated to a fixpoint before any block is rtyped,
    /// matching upstream `translator.annotate()` → `rtyper.specialize()` →
    /// `codewriter.make_jitcodes()` rather than the
    /// fused per-graph annotate+rtype.
    /// Must run AFTER `grab_initial_jitcodes` (so `candidate_graphs` is the
    /// portal closure) and BEFORE any `drain_pending_graphs` that publishes a
    /// covered graph — the production pipeline (`lib.rs`) calls this between the
    /// two.
    pub fn run_two_phase_prepass(&self, callcontrol: &CallControl) {
        let registry = self.dual_gate_registry(callcontrol);
        // Upstream `translator.graphs` is the annotate/rtype closure
        // (`driver.py` task_annotate / task_rtype_lltype) the codewriter
        // later consumes.  Builtin wrappers join `candidate_graphs` in
        // `find_all_graphs_bfs` when `helper_roots` is empty; union them
        // here so the two-phase subject set cannot close without the
        // PBC family `builtin_wrapper_indirect_graphs` names, even if a
        // caller ran the prepass against a narrower candidate set.
        let mut subjects = callcontrol.candidate_graphs().clone();
        for path in callcontrol.builtin_wrapper_indirect_graphs() {
            if callcontrol.has_function_graph(path) {
                subjects.insert(callcontrol.function_graphs().canonical_path(path));
            }
        }
        // ProfileFunc family members join `candidate_graphs` in
        // `find_all_graphs_bfs` when `helper_roots` is empty; union them
        // here so the two-phase subject set cannot close without that
        // PBC family, even if a caller ran the prepass against a
        // narrower candidate set. Each AccessDirect path is a subject
        // too (`warmspot.py check_access_directly_sanity`): Phase A
        // `default_specialize` mints those copies after BFS.
        for path in callcontrol.profilefunc_indirect_graphs() {
            let path = callcontrol.function_graphs().canonical_path(&path);
            subjects.insert(path.clone());
            subjects.insert(
                callcontrol
                    .function_graphs()
                    .canonical_path(&crate::call::access_directly_path(&path)),
            );
        }
        let portals: Vec<_> = callcontrol
            .jitdrivers_sd()
            .iter()
            .map(|jd| (jd.portal_graph.clone(), jd.jit_merge_point_in.clone()))
            .collect();
        crate::translator::rtyper::cutover::run_two_phase_prepass_with_wrappers(
            &registry,
            &subjects,
            callcontrol.function_graphs(),
            callcontrol.builtin_wrapper_indirect_graphs(),
            callcontrol.builtin_fastfunc_2_indirect_graphs(),
            &portals,
            callcontrol.bfs_entry_roots(),
        );
        // The annotator is complete and no graph is built after it. The
        // pending bodies share their graphs with `function_graphs`, which
        // the codewriter mutates from here on.
        registry.release_source_graphs();
    }

    /// Dual-gate skip reason for one graph, the same annotation
    /// [`Self::dual_gate_publish_concretetypes`] / the two-phase prepass run.
    /// `Ok(None)` is Match; `Ok(Some(reason))` is Skip. Does not fall back
    /// to the legacy walker, so a test can see `"Cannot find attribute"`.
    pub fn dual_gate_skip_reason(
        &self,
        graph: &FunctionGraph,
        callcontrol: &CallControl,
    ) -> Result<Option<String>, String> {
        let registry = self.dual_gate_registry(callcontrol);
        match crate::translator::rtyper::cutover::dual_gate_check_with_registry(
            graph,
            &registry,
            callcontrol.function_graphs(),
        ) {
            Ok(crate::translator::rtyper::cutover::DualGateOutcome::Match { .. }) => Ok(None),
            Ok(crate::translator::rtyper::cutover::DualGateOutcome::Skip(reason)) => {
                Ok(Some(reason))
            }
            Err(diff) => Err(diff),
        }
    }

    /// Run the dual-gate type resolver against the program-wide
    /// `CallRegistry` and commit every resolved kind to the graph's backing
    /// `Variable.concretetype` cells. A Match returns the `LegacyToTyped` map
    /// plus hops `specialize_block` rewrote to a Constant, so publication can
    /// replace the surviving FunctionGraph op. A Skip runs the legacy
    /// annotator and returns its `LinksFollowed`; the caller cuts unfollowed
    /// links then `resolve_types` (`rtyper.py specialize` after
    /// `annotator.simplify`). `path` identifies either outcome in diagnostics.
    pub fn dual_gate_publish_concretetypes(
        &mut self,
        graph: &FunctionGraph,
        callcontrol: &mut CallControl,
        path: &crate::parse::CallPath,
    ) -> (
        Option<(
            crate::translator::rtyper::flowspace_adapter::LegacyToTyped,
            std::collections::HashMap<
                crate::flowspace::model::Variable,
                crate::flowspace::model::Constant,
            >,
            crate::translator::rtyper::cutover::RtypedDirectCalls,
        )>,
        Option<crate::translator::rtyper::legacy_annotator::LinksFollowed>,
    ) {
        let diag_label = path.display_name();
        let dual_gate_outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let registry = self.dual_gate_registry(callcontrol);
            // When the two-phase prepass populated the cache, read the cached
            // real types instead of re-running the fused per-graph real path
            // (which would re-rtype shared callees and re-trip the late-stage
            // Skip). The legacy-baseline comparison + fallback stay per-graph.
            if registry.two_phase_prepass_done() {
                crate::translator::rtyper::cutover::dual_gate_outcome_from_cache(
                    graph,
                    &registry,
                    callcontrol.function_graphs(),
                    path,
                )
            } else {
                crate::translator::rtyper::cutover::dual_gate_check_with_registry(
                    graph,
                    &registry,
                    callcontrol.function_graphs(),
                )
            }
        }));
        let outcome = match dual_gate_outcome {
            Ok(result) => result,
            Err(payload) => {
                let msg = crate::annotator::model::panic_payload_text(&*payload)
                    .unwrap_or_else(|| "<unrecognised panic payload>".to_string());
                if crate::translator::rtyper::cutover::is_known_unported(&msg) {
                    Ok(crate::translator::rtyper::cutover::DualGateOutcome::Skip(
                        format!("registry build panicked: {msg}"),
                    ))
                } else {
                    Err(format!("registry build panicked: {msg}"))
                }
            }
        };
        match outcome {
            Ok(crate::translator::rtyper::cutover::DualGateOutcome::Match {
                real_value_to_var,
                real_constants,
                const_results,
                direct_calls,
            }) => {
                // The accept arm, recorded so this gate's rows sum to a
                // denominator.  "N graphs Skipped" is not a finding on its
                // own — "N of M" is, and M has to come from the same run
                // rather than from a figure written down elsewhere.
                crate::decline::observe_accept(
                    crate::decline::gate::DUAL_GATE,
                    "match-real-rtyper (ACCEPT, not a decline)",
                    &graph.name,
                );
                // Commit each real-rtyper Variable's `concretetype`
                // (LowLevelType) onto its placeholder on the graph's
                // value table.  Mirrors RPython `rtyper.py setconcretetype v.concretetype = ...`
                // attribute aliasing; reads via `FunctionGraph::concretetype_of(&v)`
                // then match upstream `getkind(v.concretetype)`.
                for var in real_value_to_var.values() {
                    if let Some(lltype) = var.concretetype().as_ref() {
                        crate::model::FunctionGraph::set_concretetype_of_inline(
                            var,
                            crate::model::getkind(lltype),
                        );
                    }
                }
                // Hydrate the *legacy* Variables (the map keys) jtransform
                // reads through `FunctionGraph::concretetype_of` with the
                // real path's resolved kinds now, before jtransform's
                // `make_three_lists_from_vars` partitions residual-call args
                // by kind.  The commit loop above stamps the typed flowspace
                // Variables (the `.values()`), but a residual `dont_look_inside`
                // decode helper's argument list is partitioned off the legacy
                // key Variable's cell, so it has to carry the real kind
                // before jtransform partitions it.  This is the only copy:
                // jtransform's own retypes stand after it. Annotation
                // (`SomeInteriorPtr.offsets`) is copied too, so
                // `rewrite_store_through_ptr` can read the field name.
                crate::codewriter::type_state::apply_from_flowspace_variables(&real_value_to_var);
                crate::codewriter::type_state::apply_from_flowspace_constants(&real_constants);
                (Some((real_value_to_var, const_results, direct_calls)), None)
            }
            Ok(crate::translator::rtyper::cutover::DualGateOutcome::Skip(reason)) => {
                // A Skip is a decline: the real rtyper refused this graph
                // and the legacy walker types it instead.  This is the fork
                // that decides whether a host gets the real rtyper or the
                // flattening fallback, and it is keyed on substring-matching
                // a diagnostic string (`cutover::unported_category`) — so
                // WHICH arm matched is the finding, not that one did.  A
                // single "Skip" count cannot say whether a host is dominated
                // by registry misses or by unimplemented operations, and
                // those imply completely different work.
                //
                // The classification already exists at this point and was
                // being discarded; the outcome was visible only behind
                // `MAJIT_RTYPER_VERBOSE=1`.  Record the arm as the count key
                // and the graph as the subject, so the row carries both an
                // event count and a distinct-graph count.
                //
                // WHICH ROUTE the Skip took is decidable here, and the two
                // must not share a bucket.  `unported_category` classifies
                // a CAUGHT PANIC PAYLOAD; the arm above is the only
                // producer of that shape and it stamps a
                // `registry build panicked: ` prefix.  Every other Skip
                // arrives as a direct `Ok(DualGateOutcome::Skip(..))` and
                // never reaches that predicate at all — the two
                // populations are disjoint by construction, not
                // overlapping.
                //
                // So an unmatched direct Skip is NOT "unknown shape, the
                // arm list is incomplete".  It is "this route never
                // consults the arm list".  Those prescribe opposite next
                // actions — extend the arms, versus instrument a route
                // nobody had drawn — so the row is labelled for its
                // mechanism.  Same defect as a zero that two causes can
                // produce.
                const PANIC_PREFIX: &str = "registry build panicked: ";
                let class = if reason.starts_with(PANIC_PREFIX) {
                    crate::translator::rtyper::cutover::unported_category(&reason)
                        // Unreachable while the arm above is the sole
                        // producer (it only builds this shape when
                        // `is_known_unported` said yes), so a row here
                        // means that invariant broke.
                        .unwrap_or("panic-route-unmatched-by-any-arm")
                } else {
                    crate::translator::rtyper::cutover::non_arm_skip_category(&reason)
                        .unwrap_or("direct-skip (never reaches unported_category)")
                };
                crate::decline::record_reason(
                    crate::decline::gate::DUAL_GATE,
                    class,
                    &reason,
                    &graph.name,
                );
                if std::env::var_os("MAJIT_RTYPER_VERBOSE").is_some_and(|v| v == "1") {
                    eprintln!(
                        "[MAJIT_RTYPER skip] graph {diag_label:?} ({:?}): {reason}",
                        graph.name,
                    );
                }
                // Reset all annotation cells before re-running the
                // legacy walker.  The real-path attempt inside
                // `dual_gate_check_with_registry` may have partially
                // populated cells before panicking on a known-unported
                // shape (`SomeInstance.getattr` on classdef-less
                // instance, `Cannot find attribute`, etc.) — those
                // residue annotations propagate here and trip the
                // monotonicity assert at `legacy_annotator::setbinding
                // :158` (new value Integer does not contain previous
                // value Instance(classdef=None)).  PyPy parity:
                // `RPythonAnnotator.__init__` starts with `bindings =
                // {}`, equivalent to clearing every cell to `None`
                // before the iterative fixpoint loop.
                for var in graph.iter_variables() {
                    *var.annotation.borrow_mut() = None;
                }
                let bookkeeper = callcontrol.bookkeeper();
                let followed =
                    crate::translator::rtyper::legacy_annotator::annotate_with_bookkeeper(
                        graph,
                        bookkeeper.as_ref(),
                    );
                // `rtyper.py specialize` runs `annotator.simplify`
                // (`transform_dead_code`) before specializing blocks.
                // Keep the annotation cells and `LinksFollowed` so the
                // caller can cut unfollowed links on the jtransform
                // graph, then `resolve_types`.
                (None, Some(followed))
            }
            Err(diff) => panic!(
                "MAJIT_RTYPER real-path failure on graph {diag_label:?} ({:?}): {diff}",
                graph.name,
            ),
        }
    }

    /// Port of `CodeWriter.transform_graph_to_jitcode`.
    ///
    /// Transforms a `FunctionGraph` into a `JitCode` through the upstream
    /// transform, register-allocation, flattening, liveness, and assembly
    /// pipeline.
    /// Upstream signature `(self, graph, jitcode, verbose, index)`. Pyre adds
    /// `path` / `callcontrol` / `config` as pyre-specific additions:
    ///   - `path`: graph identity surrogate (upstream uses `graph` object
    ///     identity; pyre uses `CallPath`).
    ///   - `callcontrol`: upstream has `self.callcontrol`; pyre passes
    ///     `&mut` due to Rust borrow-checker constraints (the Transformer
    ///     borrows callcontrol during `transform()`).
    ///   - `config`: pyre's `GraphTransformConfig` carries options that
    ///     upstream keeps in globals / command-line flags.
    ///
    /// Pyre performs annotation and rtyping before the upstream stages, calls
    /// `compute_liveness` from its assembler, and fills the call descriptors
    /// before committing the assembled body. The resulting stage order remains
    /// the one implemented by `CodeWriter.transform_graph_to_jitcode`.
    ///
    /// **Type-source contract (post graph-side concretetype migration)**
    ///
    /// `regalloc`/`flatten`/`assemble`/`liveness`/`format` all read
    /// kinds via `FunctionGraph::concretetype_of(&v)`, which routes
    /// straight to the backing `Variable.concretetype` cell carried
    /// inline by the `Variable` objects the IR references. RPython's
    /// `flowspace.model.Variable.concretetype` is the
    /// single source of truth for every value.  No type side-table
    /// parameter survives across stages: the post-rtyper merge
    /// `merge_synth_kinds_into_graph` stamps each synthetic
    /// Variable's `.concretetype` cell via
    /// `set_concretetype_of_inline`; before jtransform,
    /// `apply_from_flowspace_variables` copies lltypes from typed Variables
    /// in the `value_to_var` map so the rtyper's `Variable.concretetype` is
    /// what jtransform starts from.  Slots without a rtyper-bound Variable
    /// keep the synthetic canonical type the merge wrote.
    ///
    /// **Remaining structural divergence** — pyre's codewriter still
    /// consumes [`crate::model::FunctionGraph`] (a slot-indexed legacy
    /// IR) instead of [`crate::flowspace::model::FunctionGraph`] (the
    /// upstream `Variable`-based shape).  Operand identity in
    /// `SpaceOperation` payloads is already `Variable`;
    /// `FlatOp` operands are `Register` (regalloc color +
    /// kind).  What still ties the codewriter to the legacy IR is that
    /// it consumes [`crate::model::FunctionGraph`] and bridges to the
    /// rtyper's typed Variables through the identity-keyed
    /// `value_to_var` map. A graph-native typed IR would remove that bridge and
    /// let the codewriter consume the rtyper's `Variable` graph directly.
    #[expect(
        clippy::mutable_key_type,
        reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "The parameter order mirrors the corresponding RPython translation routine; grouping arguments into a Rust-only context object would obscure line-by-line parity and ownership"
    )]
    pub fn transform_graph_to_jitcode(
        &mut self,
        graph: &FunctionGraph,
        path: &crate::parse::CallPath,
        callcontrol: &mut CallControl,
        config: &GraphTransformConfig,
        jitcode: &std::sync::Arc<JitCode>,
        verbose: bool,
        index: usize,
    ) {
        // RPython: graph = copygraph(graph, shallowvars=True) (codewriter.py:38)
        // In Rust, Transformer.transform() already clones the graph.

        let mut graph_owned = self.prepare_legacy_graph(graph, path, callcontrol);
        // `WarmRunnerDesc.prejit_optimizations_minimal_inline`: the legacy
        // projection needs the same marked-graph expansion as the opname
        // projection. Prepare each callee through the existing rtyper bridge
        // before `Variable.copy` carries its types into the caller. Shared
        // graphs and their operation-index bindings remain unchanged.
        crate::inline::inline_marked_graph(
            &mut graph_owned,
            callcontrol,
            &mut |callee, path, cc| self.prepare_legacy_graph(callee, path, cc),
        )
        .unwrap_or_else(|e| panic!("CannotInline: {}", e.0));

        // RPython codewriter.py:37 `portal_jd =
        // self.callcontrol.jitdriver_sd_from_portal_graph(graph)` — look
        // up the JitDriverStaticData keyed by portal graph identity. In
        // pyre `CallPath` is the surrogate, so resolve via `path`. Store
        // only the index to avoid a second borrow against
        // `callcontrol` during Transformer construction; the
        // Transformer can re-dereference `jitdrivers_sd[portal_jd_index]`
        // on demand if it needs the full record.
        let portal_jd_index = callcontrol
            .jitdriver_sd_from_portal_graph(path)
            .map(|jd| jd.index);

        // Step 1: jtransform (codewriter.py:42)
        // RPython: transform_graph(graph, cpu, callcontrol, portal_jd)
        //
        // No `with_type_state(&type_state)` — `dual_gate_type_state`
        // already committed every kind to each backing Variable's
        // `concretetype` cell. `copygraph` shares that `Rc`, and
        // `Transformer::transform_owned` rewrites this graph in place
        // (`jtransform.py` `Transformer.transform`).
        //
        // `cpu.rtyper.exceptiondata.fn_exception_match` is cloned out
        // of the dual-gate session before the `&mut CallControl`
        // borrow, matching `transform_graph(graph, cpu, ...)`.
        let excmatch = self
            .dual_gate_registry(callcontrol)
            .session_if_started()
            .and_then(|(_, rt)| rt.exceptiondata().ok())
            .and_then(|ed| ed.fn_exception_match.borrow().clone());
        let mut rewritten = {
            let mut transformer = crate::jtransform::Transformer::new(config)
                .with_callcontrol(callcontrol)
                .with_portal_jd(portal_jd_index)
                .with_excmatch(excmatch.as_ref());
            transformer.transform_owned(graph_owned)
        };
        // Transformer is dropped here, releasing the &mut CallControl borrow.

        // RPython stores `.concretetype` on each Variable. Pyre merges
        // the pre-jtransform rtyper table with explicit result kinds
        // introduced by jtransform (`CallResidual.result_kind`, etc.)
        // without letting stale pre-rewrite entries override them.
        //
        // The merge precedence is `stamped > post_result > original`:
        //   - `original` = pre-jtransform `type_state` from the real
        //     RPythonTyper (already typed every pre-rewrite Variable).
        //   - `post_result` = `authoritative_result_types(rewritten)`
        //     reads the rewritten ops' declared `result_ty`/`result_
        //     kind` fields (per-op ground-truth).
        //   - `stamped` = `synth_kinds` jtransform produced for
        //     freshly-synthesised values.
        //
        // The legacy `resolve_types(rewritten_graph, annotations)`
        // walker that previously fed `merge_synth_kinds`'s `post_
        // resolve` lane is no longer called: every post-rewrite
        // Variable either reuses a pre-rewrite identity (covered by
        // `original`), is an op.result with declared kind (covered by
        // `post_result`), or is a synth jtransform value (covered by
        // `stamped`).  Block inputargs introduced by jtransform pick
        // up types via `original` (jtransform reuses the pre-rewrite
        // inputarg Variables when splicing new control flow).
        // Merge the four post-rtyper kind sources directly into
        // each backing `Variable.concretetype` (via
        // `FunctionGraph::set_concretetype_of_inline`) — pyre's
        // analogue of RPython's "rtyper finishes, every Variable
        // has `.concretetype` inline" handoff (`rtyper.py`).
        // Precedence stack
        // `stamped > post_result > post_resolve > original` is
        // preserved; the graph IS the merge target, no intermediate
        // type side-table survives the call.
        let post_result_types = crate::codewriter::type_state::authoritative_result_types(
            &rewritten.graph,
            &callcontrol.raw_alloc_flavor_structs,
        );
        // `post_resolve` is intentionally empty here: jtransform now
        // writes resolved kinds straight to each backing
        // `Variable.concretetype` (see `Transformer::transform` →
        // `apply_to_graph`), so the legacy `resolve_rewritten_types`
        // walk is structurally dead in the production path.
        //
        // The rtyper's types were copied onto the legacy Variables once,
        // before jtransform (`dual_gate_publish_concretetypes`), the point
        // where `rtyper.py` leaves `v.concretetype` set.  They are not
        // copied again here: jtransform may retype a Variable it reuses
        // (`iter_lower` turns a range iterator's loop slot into the range's
        // integer stop), and a second copy would restore the pre-jtransform
        // type onto a slot that now holds a different kind of value.
        // Commit jtransform-induced op-result kinds (`result_ty` /
        // `result_kind` declarations) to each backing
        // `Variable.concretetype` cell.  Pre-jtransform kinds are
        // already on the graph cells (rtyper boundary via
        // `apply_to_graph` / `resolve_types`); this overlay handles the
        // post-jtransform op-result deltas.  It runs after the hydration
        // above because a rewritten declaration outranks the
        // pre-jtransform cell: an inlined `Result<bool, PyError>` call is
        // the post-exception `Bool` value even though the Rust aggregate
        // typed it as a `Ref` shell.  Precedence stack
        // `post_result > pre-jtransform` falls out of
        // `set_concretetype_of_inline`'s "preserve richer existing
        // iff getkind matches" semantic.
        for (var, kind) in &post_result_types {
            if !matches!(kind, crate::model::ConcreteType::Unknown) {
                crate::model::FunctionGraph::set_concretetype_of_inline(var, *kind);
            }
        }

        // Steps 2-4 (regalloc → flatten → liveness/assemble → calldescr →
        // commit) operate on the rewritten `crate::model::FunctionGraph` and
        // are shared verbatim with the opname-dispatch spine, so they live in
        // `finalize_rewritten_graph_to_jitcode`.
        self.finalize_rewritten_graph_to_jitcode(
            &mut rewritten.graph,
            path,
            callcontrol,
            jitcode,
            verbose,
            index,
        );
    }

    /// Shared assembler tail for both codewriter spines.
    ///
    /// Spine A (`transform_graph_to_jitcode`) reaches here after the rtyper
    /// dual-gate + `Transformer::transform` produced a rewritten rich-`OpKind`
    /// graph; Spine B (`transform_opname_graph_to_jitcode`) reaches here after
    /// `jtransform_opname::lower_graph` plus `Transformer::transform` classified
    /// leftover `Call` from `direct_call` (`rewrite_op_direct_call`).  From
    /// this point the pipeline is identical — Steps 2-4 (codewriter.py):
    /// regalloc → flatten → liveness/assemble → `get_jitcode_calldescr` →
    /// commit body → assign `jitcode.index`.  Each Variable's `.concretetype`
    /// cell is the kind source (the upstream `getkind(v.concretetype)` access).
    fn finalize_rewritten_graph_to_jitcode(
        &mut self,
        rewritten_graph: &mut crate::model::FunctionGraph,
        path: &crate::parse::CallPath,
        callcontrol: &mut CallControl,
        jitcode: &std::sync::Arc<JitCode>,
        verbose: bool,
        index: usize,
    ) {
        // Step 2: regalloc (codewriter.py:45-47)
        // RPython: for kind in KINDS: regallocs[kind] = perform_register_allocation(graph, kind)
        // Pyre reads each per-value kind via
        // `FunctionGraph::concretetype_of(&v)` (set up by `apply_to_graph`
        // / `apply_from_flowspace_variables` before jtransform), matching upstream's
        // `getkind(v.concretetype)` access.
        // Stamp canonical exceptblock kinds first so the rtyper-skip
        // path still gets `(etype=Int, evalue=Ref)`.
        crate::regalloc::augment_canonical_exceptblock_on_graph(rewritten_graph);
        // Void-widening (exceptiontransform parity).  A scoped
        // `Result<(), PyError>` callee declares `FUNC.RESULT = void`
        // (`return_type = "()"`, stamped in `front::mir`), but its CFG
        // still returns the unit `()` as a `Ref`-typed value because
        // every aggregate lowers to `Ref`.  Collapse the returnblock to a
        // genuine void return now — after the whole-program annotation
        // fixpoint, the same ordering `rpython/translator/exceptiontransform.py`
        // uses by running after rtyping — so flatten emits a void return
        // and `graph_result_kind` agrees with the declared `v`.  The
        // `declared==v && cfg==r` gate is exactly the unit-shell case; a
        // genuinely void CFG (`cfg==v`) needs no rewrite.
        if callcontrol.declared_return_kind(path) == Some('v')
            && graph_result_kind(rewritten_graph) == 'r'
        {
            crate::front::result_exc::widen_unit_return_to_void(rewritten_graph);
        }
        // Sweep the orphaned unit producers of any void-returning graph.
        // A void function's `()` value is built (a pure `ConstRefNull`
        // after `fold_unit_variant_ctors`) but the void return never
        // consumes it; without a dead-op pass it survives into flatten as
        // a value regalloc must colour, colliding a register with a live
        // parameter.  Run on every graph whose result kind is now void —
        // both the just-widened `declared='v' && cfg='r'` case and graphs
        // whose CFG already returns void (`cfg='v'`, e.g. `w_list_append`).
        // `rpython/translator/simplify.py remove_dead_links_and_setattrs`
        // runs after exceptiontransform for the same reason; `prune_dead_phis`
        // keeps raising/impure producers and only drops genuinely pure dead
        // shells.
        if graph_result_kind(rewritten_graph) == 'v' {
            crate::model::prune_dead_phis(rewritten_graph);
        }
        crate::model::remove_duplicate_inputargs(rewritten_graph);
        // `history.getkind(Ptr(GC))` is `"ref"`.  Stamp GC field and array
        // bases that still carry Signed so regalloc colours them in the Ref
        // bank.  `SSA_to_SSI` copies `concretetype` by value (`Variable::copy`),
        // so the stamp has to land on the single pre-SSI variable.  Stamping
        // afterwards updates only the copy that is the field base and leaves
        // the threaded copies in the other bank.
        super::type_state::promote_gc_field_bases(rewritten_graph, Some(callcontrol));
        // Re-establish SSI before register allocation.  RPython runs the
        // codewriter on graphs the translator already converted to SSI via
        // `SSA_to_SSI` (`simplify.py:1067`); `perform_register_allocation`
        // (`regalloc.rs`, ported from `rpython/jit/codewriter/regalloc.py`)
        // therefore derives cross-block liveness purely from link-threading
        // — a value lives across a block boundary only when it is passed
        // through an exit link's args into the successor's inputargs.  pyre's
        // rtyper/front-end produces these model graphs in global-SSA form:
        // a value defined in one block is referenced directly in a later
        // block (one block per former call) without being threaded along the
        // linear chain between them.  Without threading the colourer sees no
        // interference between two values simultaneously live across such a
        // chain (e.g. `w_list_append`'s `length` from `W_ListObject.length` and
        // `capacity` from the backing block's `capacity` header, both live
        // into the `int_lt` capacity check) and aliases them to one register
        // — the body miscompiles to `int_lt(cap, cap)` and always takes the resize
        // path.  Run `SSA_to_SSI` (`model_ssa.rs`) here, after the dead-phi
        // / duplicate-inputarg cleanups and immediately before regalloc, so
        // every graph reaching the colourer is SSI.  Idempotent on graphs
        // already in SSI form (empty pending set), so non-split graphs are
        // unaffected.
        crate::model_ssa::ssa_to_ssi(rewritten_graph);
        // history.py getkind(Ptr(GC)) is "ref". Stamp GC field bases, then
        // align SSI phis and rebucket kind lists, then cast a GcRef link
        // that still feeds a Signed inputarg.
        super::type_state::promote_gc_field_bases(rewritten_graph, Some(callcontrol));
        super::type_state::stamp_unknown_call_args(rewritten_graph);
        super::type_state::align_gc_link_args(rewritten_graph);
        // `call.py` `FUNC.RESULT` of `llmemory.GCREF` is Ref. A look-inside
        // `createframe` can still colour that pointer Signed; stamp the
        // returnblock before coerce so `flatten.py` `make_return` `ref_return`s.
        super::type_state::promote_gcref_returnblock(rewritten_graph);
        // Stamp address results before kind lists are split, so a cell
        // that moves to the int bank is not left inside a ref list.
        super::type_state::force_int_bank_cells(rewritten_graph);
        super::type_state::rebucket_kind_lists(rewritten_graph);
        super::type_state::coerce_cross_bank_links(rewritten_graph);
        // A fused `int_*` exit is int-bank only (`jtransform.py`
        // `optimize_goto_if_not`; GC ptr compares stay `ptr_*` via
        // `_rewrite_cmp_ptrs`).
        super::type_state::assert_fused_int_operands_are_int(rewritten_graph);
        let mut regallocs = crate::regalloc::perform_all_register_allocations(rewritten_graph);

        // Flatten the graph after register allocation.
        // Each Variable's `.concretetype` cell is the kind source
        // after type merge and hydration; flatten reads it via
        // `FunctionGraph::concretetype_of(&var)`.  `flatten_graph`
        // itself runs `enforce_input_args` so the
        // startblock inputarg colors land in the dense `0..N` prefix
        // of each kind, and the rotation persists into the assembler
        // assembly, matching the upstream invocation order.
        let ssarepr = crate::flatten::flatten_graph(rewritten_graph, &mut regallocs);

        record_abort_markers(&ssarepr, path);

        // `assemble_with_callcontrol` computes liveness internally and returns
        // the body so call descriptors can be filled before `set_body` commits
        // the JitCode shell.
        let body = self
            .assembler
            .assemble_with_callcontrol(ssarepr, &regallocs, Some(callcontrol));

        // call.py `get_jitcode_calldescr`:
        //   FUNC = lltype.typeOf(fnptr).TO
        //   NON_VOID_ARGS = [ARG for ARG in FUNC.ARGS if ARG is not lltype.Void]
        //   calldescr = cpu.calldescrof(FUNC, NON_VOID_ARGS, FUNC.RESULT,
        //                               EffectInfo.MOST_GENERAL)
        // Arg kinds and the result kind come from the function type
        // (`call.py get_jitcode_calldescr` reads FUNC.RESULT). A live
        // CFG colour that disagrees is a hard error; a Void CFG return
        // is `s_ImpossibleValue` / `impossible_repr`, not FUNC.RESULT.
        {
            // `FUNC.ARGS` is `[v.concretetype for v in graph.getargs()]`
            // (`lltype.py` `getfunctionptr`), so the registers the callers fill
            // are the ones this body reads. `getkind(SingleFloat)` is
            // `'int'`.
            let cfg_classes = cfg_non_void_arg_classes(rewritten_graph);
            let arg_classes = match callcontrol.declared_non_void_arg_classes(path) {
                Some(classes) => {
                    assert_eq!(
                        classes.replace('S', "i"),
                        cfg_classes,
                        "graph {} ({path}) declared FUNC.ARGS disagree with its input kinds",
                        rewritten_graph.name
                    );
                    classes
                }
                None => cfg_classes,
            };
            let cfg_kind = graph_result_kind(rewritten_graph);
            let declared_kind = callcontrol.declared_return_kind(path);
            // A body that only aborts never assigns the return place
            // (`|| missing_hash_hook()`, `FnOnce::call_once` → `i64`).
            // `annrpython.py` `complete` binds that return var to
            // `s_ImpossibleValue`; unfollowed return vars stay Void
            // even when a dead link still targets `returnblock`.
            // That Void is not `FUNC.RESULT`. The call descriptor
            // still reads the function type
            // (`call.py` `get_jitcode_calldescr`).
            let cfg_kind = reconcile_impossible_return(
                declared_kind,
                cfg_kind,
                returnblock_predecessor_count(rewritten_graph),
            );
            if declared_kind.is_some_and(|kind| kind != cfg_kind) {
                eprintln!(
                    "FUNC.RESULT mismatch after jtransform:\n{}",
                    rewritten_graph.dump()
                );
                for var in rewritten_graph.iter_variables() {
                    eprintln!("  {var:?}: {:?}", var.concretetype());
                }
            }
            let result_type =
                func_result_kind(rewritten_graph.name.as_str(), declared_kind, cfg_kind);
            // `map_type_to_argclass(SingleFloat) == 'S'` while `getkind` is
            // `'int'`. The call descr keeps `'S'`; the bank check above
            // already required the int kind.
            let result_type = match callcontrol.declared_result_argclass(path) {
                Some('S') if result_type == 'i' => 'S',
                Some('S') => panic!(
                    "graph {} declared FUNC.RESULT=S but CFG return kind is {result_type}",
                    rewritten_graph.name
                ),
                _ => result_type,
            };
            // `call.py` `JitCode(name, fnaddr, calldescr)` writes this
            // header field in `get_jitcode`. Pyre allocates shells before
            // the rtyper-equivalent publishes `FUNC.ARGS` / `FUNC.RESULT`,
            // so the shell's `OnceLock` gets its one write here, after
            // typing.
            jitcode.set_calldescr(crate::jitcode::BhCallDescr::from_arg_classes(
                arg_classes,
                result_type,
                majit_ir::descr::EffectInfo::MOST_GENERAL,
            ));
        }

        // Commit the body to the pre-allocated `Arc<JitCode>` shell.
        // RPython mutates the JitCode in place; pyre uses `OnceLock`
        // so that shells handed out earlier (e.g. into
        // `JitDriverStaticData.mainjitcode` by `grab_initial_jitcodes`)
        // see the same body without locking.
        jitcode.set_body(body);

        // RPython `codewriter.py jitcode.index = index` — assign the
        // dense position in `all_jitcodes[]` immediately after
        // `assembler.assemble(...)` (upstream line 67). The
        // `in_order[i].index == i` invariant asserted by
        // `CallControl::collect_jitcodes_in_alloc_order` (and mirrored in
        // `test_phase_f_all_jitcodes::all_jitcodes_indices_match_alloc_order`)
        // depends on the caller having passed `index = finished_jitcodes.len()`
        // BEFORE appending.
        jitcode.set_index(index);

        if self.debug {
            // RPython `codewriter.py` → `print_ssa_repr(ssarepr,
            // portal_jd, verbose)` → `log.dot()` (default, verbose=False)
            // or `print(format_assembler(ssarepr))` (verbose=True). Pyre
            // currently mirrors only the low-noise branch: one line per
            // jitcode with the name, analogous to upstream's udir
            // filename (`codewriter.py
            // dir.join(name+extra).write(format_assembler(ssarepr))`).
            // The `verbose` parameter is plumbed to match the upstream
            // signature; the high-verbosity branch lands when
            // `format_assembler` is ported.
            let _ = verbose;
            // RPython `codewriter.py log.dot()` is unconditional —
            // the only gate is the `CodeWriter.debug` instance flag
            // (`codewriter.py CodeWriter debug = True`).  Keep that semantics:
            // a single `self.debug` gate, no additional `MAJIT_LOG`
            // dependency.
            eprintln!("[CodeWriter] {}", jitcode.name);
        }
    }

    /// Materialise the legacy projection of the rtyped graph before graph
    /// rewriting. Both codewriting and `BaseInliner.copy_block` consume this
    /// projection, so inlined operations keep the same exception and type
    /// lowering as a separately codewritten callee.
    fn prepare_legacy_graph(
        &mut self,
        graph: &FunctionGraph,
        path: &crate::parse::CallPath,
        callcontrol: &mut CallControl,
    ) -> FunctionGraph {
        // Step 0: annotate + rtype (majit-specific)
        // RPython: types are already on Variable.concretetype from the rtyper.
        //
        // The legacy walker was narrowed to the Skip arm; the dual-gate
        // logic was lifted into the shared
        // [`Self::dual_gate_type_state`] helper so the parser-level
        // debug snapshot in `make_jitcodes`
        // (in `lib.rs`) can route through the same path.
        // `dual_gate_publish_concretetypes` Match commits kinds; Skip
        // annotates and returns `LinksFollowed` so this clone can cut
        // unfollowed links then `resolve_types`.
        let (published, skip_followed) =
            self.dual_gate_publish_concretetypes(graph, callcontrol, path);

        // Indirect calls were lowered in place on the graphs `CallControl`
        // owns (`CallControl::lower_registered_indirect_calls`), before this
        // clone. A family with no registered impl stays `OpKind::IndirectCall`
        // with `graphs=None` (the unknown family).
        // Match may have cut the GraphStore graph (`transform_dead_code`);
        // the drain clone was taken before publish, so re-read after accept.
        let mut graph_owned = if published.is_some() {
            callcontrol
                .function_graphs()
                .get(path)
                .map(|g| FunctionGraph::clone(&g))
                .unwrap_or_else(|| graph.clone())
        } else {
            graph.clone()
        };
        if let Some(mut followed) = skip_followed {
            // Skip path: dual-gate already annotated this graph (shared
            // Variable cells). `rtyper.py specialize` runs
            // `annotator.simplify` (`transform_dead_code`) then
            // specializes blocks (`resolve_types`) on the same object
            // jtransform reads.
            let bookkeeper = callcontrol.bookkeeper().unwrap_or_else(|| {
                std::rc::Rc::new(crate::annotator::bookkeeper::Bookkeeper::new())
            });
            skip_arm_tdc_then_resolve(
                &mut graph_owned,
                &mut followed,
                &bookkeeper,
                &callcontrol.raw_alloc_flavor_structs,
            );
            convert_none_operands(&mut graph_owned, callcontrol);
            if let Ok((_, rtyper)) = self.dual_gate_registry(callcontrol).ensure_session() {
                crate::translator::rtyper::cutover::stamp_named_ref_call_dests(
                    &graph_owned,
                    &rtyper,
                );
            }
            for var in graph_owned.iter_variables() {
                *var.annotation.borrow_mut() = None;
            }
            crate::translator::rtyper::cutover::stamp_rootscope_int_bank(&graph_owned);
        }
        // `rtyper.py specialize_block` rewrote hops to Constants on the
        // PyGraph (`translate_hl_to_ll` `same_as(Constant, op.result)`).
        // Copy that rewrite onto this clone so jtransform sees a `Const*`
        // the way `jtransform.py` reads the rtyper's one graph.
        if let Some((_, const_results, _)) = published.as_ref() {
            crate::translator::rtyper::cutover::apply_rtyper_const_results(
                &mut graph_owned,
                const_results,
                Some(callcontrol.function_graphs()),
                Some(self.dual_gate_registry(callcontrol).as_ref()),
            );
        }
        let (real_value_to_var, direct_calls) = match published {
            Some((value_to_var, _, direct_calls)) => (Some(value_to_var), direct_calls),
            None => Default::default(),
        };
        // The error carrier's `except OperationError as e` edges become
        // catch-all landings on `from_exc_object(last_exc_value)` before
        // jtransform reads them. A raise stays in the carrier domain.
        let registry = self.dual_gate_registry(callcontrol);
        crate::codewriter::error_carrier_edges::lower_error_carrier_edges(
            &mut graph_owned,
            &callcontrol.error_carrier().clone(),
        );
        crate::translator::rtyper::rpbc::lower_indirect_calls(&mut graph_owned, callcontrol);
        crate::translator::rtyper::cutover::apply_rtyped_direct_calls(
            &mut graph_owned,
            &direct_calls,
        );
        if let Err(err) = registry.bind_prebuilt_variants(&mut graph_owned) {
            panic!("{}: {err}", graph_owned.name);
        }
        // Pre-jtransform rtyper fold of unit-variant ctors to singleton
        // instance constants (`rtyper/rpbc.py::SingleFrozenPBCRepr`).
        // Catches both the Match-arm and Skip-arm graphs; the
        // companion fold in `flowspace_adapter::
        // legacy_const_define_hlvalue` only reaches Match-arm graphs.
        crate::translator::rtyper::unit_variant_fold::fold_unit_variant_ctors(
            &mut graph_owned,
            Some(registry.bookkeeper()),
        );
        // `resolve_types` (called upstream by the rtyper) already
        // commits each backing Variable's `concretetype` cell as it
        // resolves, so jtransform reads kinds via
        // `FunctionGraph::concretetype_of(&v)` (the upstream
        // `getkind(v.concretetype)` path) without a separate publish
        // step here.
        // Annotator monomorphization producer — for every Call(Method)
        // op in the graph, look up the receiver's annotated flowspace
        // Variable via `real_value_to_var`, resolve its concrete impl
        // type from `SomeInstance.classdef` → `MethodDesc.selfclassdef`,
        // and stamp the synthesized `CallPath` onto
        // `CallTarget::Method.resolved_path`. The resolver fast path in
        // `CallControl::resolve_method` / `resolve_method_impl_type`
        // then does `function_graphs.get(&path)` directly instead of
        // the receiver-root heuristic (mirrors `bookkeeper.py getmethoddesc
        // getmethoddesc` classdef-keyed dispatch). Ops whose receiver
        // carries no SomeInstance annotation are left untouched.
        if let Some(value_to_var) = real_value_to_var.as_ref() {
            stamp_classdef_hints_on_graph(&mut graph_owned, value_to_var);
        }
        // `ll_copy` (`rlist.py`) of a fixed GcArray into a raw `Vec`.
        // The rich graph still names `<[T]>::to_vec`; retarget a
        // `FixedSizeListRepr` self to `ll_vec_copy_from_fixed_list_{segment}`.
        let empty_value_to_var = crate::translator::rtyper::flowspace_adapter::LegacyToTyped::new();
        let value_to_var_or_empty = real_value_to_var.as_ref().unwrap_or(&empty_value_to_var);
        crate::codewriter::interior_ptr::rewrite_interior_getitem_producers(
            &mut graph_owned,
            value_to_var_or_empty,
        );
        if let Some(value_to_var) = real_value_to_var.as_ref() {
            crate::codewriter::list_to_raw::rewrite_fixed_list_to_vec(
                &mut graph_owned,
                value_to_var,
                callcontrol,
            );
            crate::codewriter::interior_ptr::rewrite_store_through_ptr(
                &mut graph_owned,
                value_to_var,
                &|name| struct_is_repr_transparent(callcontrol, name),
                &|name| interior_struct_layout(callcontrol, name),
                &|name| struct_is_raw_flavor(callcontrol, name),
            );
        } else {
            crate::codewriter::interior_ptr::lower_unannotated_interior_accesses(
                &mut graph_owned,
                &|name| struct_is_repr_transparent(callcontrol, name),
                &|name| interior_struct_layout(callcontrol, name),
                &|name| struct_is_raw_flavor(callcontrol, name),
                &|target| {
                    callcontrol
                        .target_to_path_and_graph(target)
                        .and_then(|(_, callee)| {
                            crate::codewriter::interior_ptr::graph_interior_return_type(&callee)
                        })
                },
            );
        }
        // rstr.py `StringRepr.convert_const` resolves string literals into
        // prebuilt `Ptr(STR)` constants before the codewriter sees the
        // graph. Fold the synthetic `__str_const` calls the front lowers
        // literals to, so jtransform sees a constant rather than a call.
        crate::translator::rtyper::str_const_fold::fold_str_consts(&mut graph_owned);
        // String view construction is an identity in the model graph. When a
        // box call receives a proven literal, the interned `W_UnicodeObject`
        // is one Ref constant — not an rstr `Ptr(STR)`.
        crate::translator::rtyper::box_str_const_fold::fold_box_str_constants(&mut graph_owned);

        // `all.py backend_optimizations` runs
        // `simplify.transform_dead_op_vars(graph, translator)` before
        // `CodeWriter.transform_graph_to_jitcode` reaches jtransform.
        let registry = self.real_rtyper_registry.borrow().clone();
        crate::model::transform_dead_op_vars(
            &mut graph_owned,
            &DeadCallLookup {
                callcontrol,
                registry: registry.as_deref(),
            },
        );

        graph_owned
    }

    /// Spine B entry: lower an rtyper opname helper graph and finalize it.
    ///
    /// The drain loop routes a path here (instead of through
    /// `transform_graph_to_jitcode`) when `CallControl::take_opname_graph`
    /// yields the registered `crate::flowspace::model::FunctionGraph`.
    /// `jtransform_opname::lower_graph` transduces it to an equivalent
    /// rich-`OpKind` `crate::model::FunctionGraph`. Leftover `Call` from
    /// `direct_call` (this transducer has no CallControl) is then classified
    /// by `Transformer.rewrite_op_direct_call` (`jtransform.py`):
    /// `guess_call_kind` → `handle_regular_call` / `handle_residual_call`.
    /// The same leftover path is what `int_floordiv` / `int_mod` take into
    /// `_do_builtin_call`. None of the Spine-A front steps (dual-gate
    /// concretetype publish, `lower_indirect_calls`, unit-variant fold,
    /// classdef-hint stamping) run: the helper graph is already low-level
    /// and fully typed on each `Variable.concretetype` cell.
    #[expect(
        clippy::too_many_arguments,
        reason = "The parameter order mirrors transform_graph_to_jitcode; grouping arguments into a Rust-only context object would obscure line-by-line parity and ownership"
    )]
    fn transform_opname_graph_to_jitcode(
        &mut self,
        flow_graph: &crate::flowspace::model::FunctionGraph,
        path: &crate::parse::CallPath,
        callcontrol: &mut CallControl,
        config: &GraphTransformConfig,
        jitcode: &std::sync::Arc<JitCode>,
        verbose: bool,
        index: usize,
    ) {
        // `warmspot.py WarmRunnerDesc.__init__` → `prejit_optimizations` →
        // `all.py backend_optimizations` `remove_obvious_noops` before
        // jtransform sees the graph. No dual-gate session (unit fixtures)
        // skips the pass. Drop the registry before the rest of Spine B.
        {
            let translator = self
                .dual_gate_registry(callcontrol)
                .session_if_started()
                .map(|(ann, _rt)| std::rc::Rc::clone(&ann.translator));
            if let Some(translator) = translator {
                prejit_remove_obvious_noops(flow_graph, &translator);
            }
        }
        // `call.py CallControl.find_all_graphs` walks regular `direct_call`
        // callees. Spine B restricts that walk to rtyper low-level helper
        // graphs so leftover `_name`s become specialized leaves before
        // oopspec publication and `lower_graph_with_callees` read them.
        // Clone the rtyper `Rc` out so the registry borrow ends before
        // `callcontrol` is passed `&mut`.
        {
            let rtyper = self
                .dual_gate_registry(callcontrol)
                .session_if_started()
                .map(|(_ann, rt)| std::rc::Rc::clone(&rt));
            if let Some(rt) = rtyper {
                crate::codewriter::strfind::register_lowlevel_helper_callees(
                    callcontrol,
                    &rt,
                    flow_graph,
                );
            }
        }
        // jtransform.py transform_graph starts with
        // constant_fold_ll_issubclass(graph, cpu) on the flowspace
        // graph. Spine B is the remaining entry that still holds
        // `direct_call` Constants.
        if let Some((_, rt)) = self.dual_gate_registry(callcontrol).session_if_started()
            && let Ok(ed) = rt.exceptiondata()
        {
            let matcher = ed.fn_exception_match.borrow();
            crate::jtransform::constant_fold_ll_issubclass_flowgraph(flow_graph, matcher.as_ref());
        }
        // `call.py guess_call_kind` reads `funcobj.graph.func.oopspec`.
        // Stamp leftover `direct_call` CallPaths before
        // `lower_graph_with_callees` so the Call keys the same
        // `_name`-split path the leftover arm falls back to.
        {
            let oopspec_marks = {
                let registry = self.dual_gate_registry(callcontrol);
                let tp = registry.two_phase();
                let mut marks = Vec::new();
                for block in flow_graph.iterblocks() {
                    for op in &block.borrow().operations {
                        if op.opname != "direct_call" {
                            continue;
                        }
                        let Some(callee) = op.args.first() else {
                            continue;
                        };
                        let func =
                            crate::codewriter::jtransform_opname::callee_func_from_funcptr(callee);
                        let Some(callee_graph) = func.graph_ref() else {
                            // No name table: a helper whose funcptr has no
                            // `graph` cannot expose `graph.func.oopspec`.
                            continue;
                        };
                        if tp
                            .subject_paths
                            .contains_key(&crate::flowspace::model::GraphKey::of(&callee_graph))
                        {
                            continue;
                        }
                        let callee_graph_b = callee_graph.borrow();
                        let Some(spec) = callee_graph_b
                            .func
                            .as_ref()
                            .and_then(|func| func.oopspec.clone())
                        else {
                            continue;
                        };
                        let path = crate::codewriter::jtransform_opname::callpath_from_func_name(
                            &func._name,
                        );
                        let argnames =
                            crate::codewriter::jtransform_opname::startblock_oopspec_argnames(
                                &callee_graph_b,
                            );
                        let native_src = oopspec_native_fnaddr_src(&spec, &callee_graph_b);
                        marks.push((path, spec, argnames, native_src));
                    }
                }
                marks
            };
            for (path, spec, argnames, native_src) in oopspec_marks {
                callcontrol.mark_oopspec(path.clone(), spec);
                callcontrol.mark_oopspec_argnames(path.clone(), argnames);
                if let Some(src) = native_src
                    && callcontrol.lookup_function_fnaddr(&path).is_none()
                    && callcontrol.lookup_function_fnaddr(&src).is_some()
                {
                    callcontrol.alias_function_fnaddr(path, &src);
                }
            }
        }
        let (mut lowered, belongs_bk, excmatch) = {
            let registry = self.dual_gate_registry(callcontrol);
            let tp = registry.two_phase();
            let carrier = registry.bookkeeper().exception_carrier_class();
            let belongs_bk = registry.bookkeeper().clone();
            let excmatch = registry
                .session_if_started()
                .and_then(|(_, rt)| rt.exceptiondata().ok())
                .and_then(|ed| ed.fn_exception_match.borrow().clone());
            let lowered = crate::codewriter::jtransform_opname::lower_graph_with_callees(
                flow_graph,
                &|g| {
                    tp.subject_paths
                        .get(&crate::flowspace::model::GraphKey::of(g))
                        .cloned()
                },
                &|id| {
                    tp.subject_paths
                        .get(&crate::flowspace::model::GraphKey::from_usize(id))
                        .cloned()
                },
                &|s| belongs_bk.is_core_option_struct(&s._name),
                true,
                carrier.as_ref(),
            );
            (lowered, belongs_bk, excmatch)
        };
        // Spine B `direct_call` fallback uses `_func._name` when a callee is
        // not a `TwoPhaseSubject` (e.g. a graphless `@dont_look_inside`
        // residual registered in `CallControl` without its local crate prefix).
        // Normalize crate-prefixed `CallTarget::FunctionPath` onto the
        // crate-stripped path when `CallControl` owns that spelling, so
        // `fnaddr_binding_for_target` binds the real fnaddr instead of a
        // symbolic hash.
        for block in &mut lowered.blocks {
            for op in &mut block.operations {
                if let crate::model::OpKind::Call {
                    target:
                        crate::model::CallTarget::FunctionPath {
                            segments,
                            resolved_path,
                            ..
                        },
                    ..
                } = &mut op.kind
                    && resolved_path.is_none()
                {
                    let raw = crate::parse::CallPath::from_segments(segments.iter().cloned());
                    let raw_target = crate::model::CallTarget::from_call_path(&raw);
                    if !callcontrol.has_function_graph(&raw)
                        && callcontrol.lookup_function_fnaddr(&raw).is_none()
                        && callcontrol.get_oopspec(&raw_target).is_none()
                        && let Some(stripped) =
                            crate::local_crates::strip_alias_crate_prefix(segments)
                    {
                        let stripped_path = crate::parse::CallPath::from_segments(stripped.clone());
                        let stripped_target =
                            crate::model::CallTarget::from_call_path(&stripped_path);
                        if callcontrol.has_function_graph(&stripped_path)
                            || callcontrol.lookup_function_fnaddr(&stripped_path).is_some()
                            || callcontrol.get_oopspec(&stripped_target).is_some()
                        {
                            *segments = stripped;
                        }
                    }
                }
            }
        }
        // Spine A (`transform_graph_to_jitcode`) rewrites `except <carrier>`
        // into a catch-all landing on `from_exc_object(last_exc_value)`
        // before jtransform. After `lower_graph`.
        crate::codewriter::error_carrier_edges::lower_error_carrier_edges(
            &mut lowered,
            &callcontrol.error_carrier().clone(),
        );
        crate::translator::rtyper::box_str_const_fold::fold_box_str_constants(&mut lowered);
        let dead_registry = self.real_rtyper_registry.borrow().clone();
        crate::model::transform_dead_op_vars(
            &mut lowered,
            &DeadCallLookup {
                callcontrol,
                registry: dead_registry.as_deref(),
            },
        );
        // Spine B runs `Transformer` with `rtyped_hooks_emitted(true)`, so every
        // store to a `?` field must already carry a preceding
        // `jit_force_quasi_immutable` in its block (`InstanceRepr::hook_setfield` /
        // `RecordRepr::hook_setfield`, `rclass.py InstanceRepr.hook_setfield`).
        verify_spine_b_quasi_immutable_hooks(&lowered, flow_graph, &belongs_bk, path, callcontrol);
        let portal_jd_index = callcontrol
            .jitdriver_sd_from_portal_graph(path)
            .map(|jd| jd.index);
        // `lower_graph` leaves `direct_call` as `OpKind::Call`. Assembler
        // encodes a leftover Call as `direct_call_*`; there is no such
        // opcode in a jitcode (`jtransform.py rewrite_op_direct_call`).
        let mut rewritten = {
            let mut transformer = crate::jtransform::Transformer::new(config)
                .with_callcontrol(callcontrol)
                .with_portal_jd(portal_jd_index)
                .with_excmatch(excmatch.as_ref())
                .with_rtyped_hooks_emitted(true);
            transformer.transform_owned(lowered)
        };
        let post_result_types = crate::codewriter::type_state::authoritative_result_types(
            &rewritten.graph,
            &callcontrol.raw_alloc_flavor_structs,
        );
        for (var, kind) in &post_result_types {
            if !matches!(kind, crate::model::ConcreteType::Unknown) {
                crate::model::FunctionGraph::set_concretetype_of_inline(var, *kind);
            }
        }
        self.finalize_rewritten_graph_to_jitcode(
            &mut rewritten.graph,
            path,
            callcontrol,
            jitcode,
            verbose,
            index,
        );
    }

    /// #2646 instrument: assemble `path`'s rtyper-lowered two-phase graph through the opname spine into a
    /// detached JitCode, so it can be compared with the production spine's JitCode for the same graph.
    /// Returns None when the path has no two-phase subject or the subject was annotate/rtype skipped.
    #[cfg(test)]
    pub(crate) fn opname_spine_jitcode_for_two_phase_subject(
        &mut self,
        path: &crate::parse::CallPath,
        callcontrol: &mut CallControl,
        config: &GraphTransformConfig,
        index: usize,
    ) -> Option<std::sync::Arc<JitCode>> {
        let copy = {
            let registry = self.dual_gate_registry(callcontrol);
            let tp = registry.two_phase();
            let subject = tp.subjects.get(path)?;
            if tp.rtype_skipped.contains(&subject.graph_key)
                || tp.annotate_skipped.contains_key(path)
            {
                return None;
            }
            crate::flowspace::model::copygraph(
                &subject.graph.borrow(),
                false,
                &std::collections::HashMap::new(),
                false,
            )
        };
        // Shell name mirrors `CallControl::get_jitcode` / Spine A for this path.
        let leaf = path
            .last_segment()
            .map(str::to_string)
            .unwrap_or_else(|| format!("{path:?}"));
        let name = match path.specialization {
            crate::parse::GraphSpecialization::Regular => leaf,
            crate::parse::GraphSpecialization::AccessDirect => {
                format!("{leaf}{}", crate::parse::ACCESS_DIRECT_ALT_SUFFIX)
            }
        };
        let jit = std::sync::Arc::new(JitCode::new(name));
        self.transform_opname_graph_to_jitcode(
            &copy,
            path,
            callcontrol,
            config,
            &jit,
            false,
            index,
        );
        Some(jit)
    }

    /// Byte-level comparison of two assembled JitCodes: the bincode serialisation of the body
    /// (`JitCodeBody`: code, constant pools, reloc pools, register counts, labels, result types)
    /// and the bincode of `calldescr()`. The shell header (`fnaddr`) is excluded because
    /// `get_jitcode` writes it independently of the spine. Returns None when identical, else a
    /// report naming the first differing component followed by both `dump()` texts.
    #[cfg(test)]
    pub(crate) fn jitcode_byte_diff(a: &JitCode, b: &JitCode) -> Option<String> {
        let dumps = || format!("--- a dump ---\n{}\n--- b dump ---\n{}", a.dump(), b.dump());
        if a.body().code != b.body().code {
            return Some(format!("body code bytes\n{}", dumps()));
        }
        let a_body = bincode::serialize(a.body()).expect("JitCodeBody bincode (a)");
        let b_body = bincode::serialize(b.body()).expect("JitCodeBody bincode (b)");
        if a_body != b_body {
            return Some(format!("whole-body bincode\n{}", dumps()));
        }
        let a_calldescr = bincode::serialize(a.calldescr()).expect("calldescr bincode (a)");
        let b_calldescr = bincode::serialize(b.calldescr()).expect("calldescr bincode (b)");
        if a_calldescr != b_calldescr {
            return Some(format!("calldescr bincode\n{}", dumps()));
        }
        None
    }

    /// RPython: `CodeWriter.make_jitcodes(verbose)` (codewriter.py).
    ///
    /// Full pipeline: grab_initial_jitcodes → enum_pending_graphs loop → finished.
    pub fn make_jitcodes(
        &mut self,
        callcontrol: &mut CallControl,
        config: &GraphTransformConfig,
    ) -> AllJitCodes {
        // RPython: self.callcontrol.grab_initial_jitcodes() (codewriter.py:76)
        callcontrol.grab_initial_jitcodes();
        // Two-phase rtyper prepass: annotate the whole portal closure, THEN
        // rtype it, BEFORE
        // the per-graph drain — mirroring upstream `translator.annotate()` →
        // `rtyper.specialize()` → `make_jitcodes()`. This unions every caller of
        // a shared callee (e.g. `type_error`) before any callee is rtyped,
        // removing the `fixed_graphs` late-stage-modify Skip the fused per-graph
        // path suffers. The per-graph `dual_gate_publish_concretetypes` then
        // reads the cached result.
        self.run_two_phase_prepass(callcontrol);
        // `warmspot.py WarmRunnerDesc.rewrite_jit_merge_points` after rtyping
        // and before the drain. Same seam as `lib.rs` `make_jitcodes`.
        super::support::rewrite_jit_merge_points(callcontrol, &config.jitdriver_receiver_roots);
        callcontrol.lower_registered_indirect_calls(self.open_fnptr_field_families());
        self.prejit_optimizations(callcontrol, config);
        self.make_jitcodes_pending(callcontrol, config)
    }

    /// `warmspot.py WarmRunnerDesc.prejit_optimizations`: optimize the graphs
    /// `make_jitcodes` reads, as one set. Runs after the prepass and
    /// `rewrite_jit_merge_points`, before the drain.
    ///
    /// The set is `find_all_graphs`'s candidates that the opname spine can
    /// write, plus the low-level helpers they reach. A candidate the legacy
    /// spine writes keeps its calls and is not a callee here either: its shape
    /// has no opname lowering yet, so its body cannot move into a caller.
    pub fn prejit_optimizations(
        &self,
        callcontrol: &mut CallControl,
        config: &GraphTransformConfig,
    ) {
        use crate::codewriter::strfind::{
            LowlevelHelperRegistration, classify_lowlevel_helper_registration,
            will_register_lowlevel_helper_callee,
        };
        use crate::translator::rtyper::lltypesystem::rstr::{
            direct_call_funcobjs, graph_ref_for_funcptr_id,
        };

        let Some(registry) = self.real_rtyper_registry.borrow().clone() else {
            return;
        };
        let Some((annotator, rtyper)) = registry.session_if_started() else {
            return;
        };
        let mut paths = Vec::new();
        let mut copies = Vec::new();
        let mut seen = std::collections::HashSet::new();
        {
            let tp = registry.two_phase();
            for (key, path) in &tp.subject_paths {
                let Some(subject) = tp.subjects.get(path) else {
                    continue;
                };
                if !callcontrol.is_candidate(path)
                    || tp.rtype_skipped.contains(key)
                    || tp.annotate_skipped.contains_key(path)
                {
                    continue;
                }
                let graph = subject.graph.borrow();
                if opname_spine_defer_reason(
                    &graph,
                    path,
                    callcontrol,
                    config,
                    Some(&rtyper),
                    &tp.subject_paths,
                )
                .is_some()
                {
                    continue;
                }
                let copy = crate::flowspace::model::copygraph(
                    &graph,
                    false,
                    &std::collections::HashMap::new(),
                    false,
                );
                seen.insert(key.as_usize());
                paths.push(path.clone());
                copies.push((
                    subject.graph.clone(),
                    std::rc::Rc::new(std::cell::RefCell::new(copy)),
                ));
            }
        }
        let helper_ids = rtyper.lowlevel_helper_graph_ids();
        let mut helpers: Vec<crate::flowspace::model::GraphRef> = Vec::new();
        let mut at = 0;
        while at < copies.len() + helpers.len() {
            let graph = match copies.get(at) {
                Some((_, copy)) => copy.clone(),
                None => helpers[at - copies.len()].clone(),
            };
            at += 1;
            for func in direct_call_funcobjs(&graph.borrow()) {
                let Some(id) = func.graph else { continue };
                if !helper_ids.contains(&id)
                    || !will_register_lowlevel_helper_callee(callcontrol, &func)
                    || !seen.insert(id)
                {
                    continue;
                }
                let helper = func
                    .graph_ref()
                    .or_else(|| graph_ref_for_funcptr_id(&rtyper, id))
                    .expect("funcobj.graph lives on translator.graphs");
                if classify_lowlevel_helper_registration(callcontrol, &func, &helper.borrow())
                    == LowlevelHelperRegistration::LookInside
                {
                    helpers.push(helper);
                }
            }
        }
        // `RPythonTyper.specialize` ends with every repr set up. The inliner
        // reads `lltype_to_classdef_mapping`, whose keys are their types.
        rtyper
            .call_all_setups()
            .expect("a repr of a specialized graph has a setup");
        prejit_backend_optimizations(&copies, &helpers, annotator.translator.clone())
            .unwrap_or_else(|e| panic!("{}", e.message));
        if std::env::var_os("MAJIT_RTYPER_VERBOSE").is_some_and(|v| v == "1") {
            eprintln!("[PREJIT] graphs={} helpers={}", copies.len(), helpers.len());
        }
        callcontrol.grab_bound_entry_jitcodes(&paths);
        registry.two_phase().prejit_graphs = paths
            .into_iter()
            .zip(copies)
            .map(|(path, (_, copy))| (path, copy))
            .collect();
    }

    /// Drop the prepass types of a graph whose JitCode is written.
    ///
    /// A marked graph keeps them: `inline_marked_graph` splices it into each
    /// caller the legacy spine writes, and a caller drained later still reads
    /// its rtyped types.
    fn release_written_subject(&self, callcontrol: &CallControl, path: &crate::parse::CallPath) {
        let registry = self.real_rtyper_registry.borrow();
        let Some(registry) = registry.as_ref() else {
            return;
        };
        let graphs = callcontrol.function_graphs();
        if !graphs
            .get(path)
            .is_some_and(|graph| crate::inline::marked_for_inlining(&graph))
        {
            registry
                .two_phase()
                .subjects
                .remove(&graphs.canonical_path(path));
        }
    }

    /// Drain pending graphs and fill each `Arc<JitCode>` shell's body.
    ///
    /// RPython codewriter.py:79-84: the enum_pending_graphs loop. Pyre
    /// stores the allocated `Arc<JitCode>` shells inside
    /// `CallControl::jitcodes`; this loop pops one path at a time and
    /// commits its body via `JitCode::set_body`. The
    /// `all_jitcodes[i].index == i` invariant (RPython codewriter.py:80)
    /// is guaranteed by `CallControl::collect_jitcodes_in_alloc_order`.
    ///
    /// `verbose` threads through to `transform_graph_to_jitcode`'s debug
    /// branch; upstream `codewriter.py make_jitcodes(verbose=False)`
    /// treats `False` as the default, matching pyre's call site in
    /// `make_jitcodes` which does not expose the knob to callers yet.
    pub fn drain_pending_graphs(
        &mut self,
        callcontrol: &mut CallControl,
        config: &GraphTransformConfig,
    ) {
        // RPython: for graph, jitcode in self.callcontrol.enum_pending_graphs():
        //            self.transform_graph_to_jitcode(graph, jitcode, verbose, len(all_jitcodes))
        //
        // RPython's enum_pending_graphs() pops from unfinished_graphs (LIFO).
        // During transform, new graphs may be discovered and added via
        // get_jitcode(). We pop one at a time to match RPython's yield semantics.
        let mut spine_b_general_routed = 0usize;
        let mut spine_b_deferred: std::collections::BTreeMap<&'static str, usize> =
            std::collections::BTreeMap::new();
        let log_spine_b_defers =
            std::env::var_os("MAJIT_SPINE_B_DEFER_LOG").is_some_and(|v| v == "1");
        loop {
            let Some((path, jitcode)) = callcontrol.enum_pending_graphs() else {
                break;
            };
            // Spine B (opname-dispatch convergence): rtyper low-level helper
            // graphs are registered as opname `SpaceOperation`s and have no
            // rich-`OpKind` twin in `function_graphs`, so they are routed here
            // before the lookup below (which they intentionally miss).
            if let Some(flow_graph) = callcontrol.take_opname_graph(&path) {
                // RPython `codewriter.py:80` index = len(all_jitcodes).
                let index = callcontrol.finished_jitcodes_len();
                self.transform_opname_graph_to_jitcode(
                    &flow_graph,
                    &path,
                    callcontrol,
                    config,
                    &jitcode,
                    /* verbose = */ false,
                    index,
                );
                callcontrol.finish_jitcode(jitcode.clone());
                for jd in callcontrol.jitdrivers_sd() {
                    if jd.portal_graph == path {
                        jitcode.set_jitdriver_sd(jd.index);
                    }
                }
                continue;
            }
            // Spine B widening onto Match'd general `TwoPhaseSubject` graphs
            // (`codewriter.py CodeWriter.make_jitcodes` consumes the rtyper's
            // lowered flowspace graphs directly rather than discarding them
            // for Spine A's pre-rtyping `OpKind` graph). Only the small,
            // explicitly enumerated set of still-unported shapes defers to
            // Spine A (`opname_spine_defer_reason`).
            let two_phase_flow_graph =
                self.real_rtyper_registry
                    .borrow()
                    .as_ref()
                    .and_then(|registry| {
                        let mut tp = registry.two_phase();
                        if let Some(graph) = tp.prejit_graphs.remove(&path) {
                            return Some(graph);
                        }
                        let subject = tp.subjects.get(&path)?;
                        if tp.rtype_skipped.contains(&subject.graph_key)
                            || tp.annotate_skipped.contains_key(&path)
                        {
                            return None;
                        }
                        let rtyper = registry.session_if_started().map(|(_, rt)| rt);
                        let fg = subject.graph.borrow();
                        if let Some(reason) = opname_spine_defer_reason(
                            &fg,
                            &path,
                            callcontrol,
                            config,
                            rtyper.as_deref(),
                            &tp.subject_paths,
                        ) {
                            *spine_b_deferred.entry(reason).or_default() += 1;
                            if log_spine_b_defers {
                                eprintln!("[SPINE_B_DEFER] {reason}\t{}", path.display_name());
                            }
                            return None;
                        }
                        Some(std::rc::Rc::new(std::cell::RefCell::new(
                            crate::flowspace::model::copygraph(
                                &fg,
                                false,
                                &std::collections::HashMap::new(),
                                false,
                            ),
                        )))
                    });
            if let Some(flow_graph) = two_phase_flow_graph {
                let index = callcontrol.finished_jitcodes_len();
                self.transform_opname_graph_to_jitcode(
                    &flow_graph.borrow(),
                    &path,
                    callcontrol,
                    config,
                    &jitcode,
                    /* verbose = */ false,
                    index,
                );
                callcontrol.finish_jitcode(jitcode.clone());
                for jd in callcontrol.jitdrivers_sd() {
                    if jd.portal_graph == path {
                        jitcode.set_jitdriver_sd(jd.index);
                    }
                }
                spine_b_general_routed += 1;
                self.release_written_subject(callcontrol, &path);
                continue;
            }
            let Some(graph) = callcontrol
                .function_graphs()
                .get(&path)
                .map(|g| FunctionGraph::clone(&g))
            else {
                // RPython `enum_pending_graphs` (codewriter.py)
                // never yields a jitcode whose graph is missing —
                // `get_jitcode()` only allocates shells for paths that
                // already live in `function_graphs`. Pyre keeps that
                // invariant by routing
                // `handle_regular_call` through the qualified
                // `CallControl::target_to_path` (in `jtransform.rs`).
                // If this branch fires, a new producer has been added
                // that bypasses `target_to_path` or inserts under an
                // alias key. Producer-side bug, not an expected
                // runtime condition.
                panic!(
                    "drain_pending_graphs: jitcode shell has no matching graph — \
                     path={:?} idx={:?} name={:?}. Producer allocated a jitcode \
                     under a path that `function_graphs` does not contain. \
                     Fix the producer (prefer `CallControl::target_to_path`) \
                     instead of silently skipping.",
                    path.segments,
                    jitcode.try_index(),
                    jitcode.name,
                );
            };
            // RPython `codewriter.py:80` passes `index = len(all_jitcodes)`,
            // i.e. the slot this jitcode will occupy AFTER the append on
            // line 81. `finished_jitcodes_len()` is pyre's equivalent read.
            let index = callcontrol.finished_jitcodes_len();
            self.transform_graph_to_jitcode(
                &graph,
                &path,
                callcontrol,
                config,
                &jitcode,
                /* verbose = */ false,
                index,
            );
            // RPython `codewriter.py CodeWriter.make_jitcodes all_jitcodes.append(jitcode)`.
            // `transform_graph_to_jitcode` already set `jitcode.index`.
            callcontrol.finish_jitcode(jitcode.clone());

            // RPython call.py:148: jd.mainjitcode.jitdriver_sd = jd
            for jd in callcontrol.jitdrivers_sd() {
                if jd.portal_graph == path {
                    jitcode.set_jitdriver_sd(jd.index);
                }
            }
            self.release_written_subject(callcontrol, &path);
        }
        if let Some(registry) = self.real_rtyper_registry.borrow().as_ref() {
            crate::translator::rtyper::cutover::emit_graphstore_tdc_cut_summary(registry);
        }
        if std::env::var_os("MAJIT_RTYPER_VERBOSE").is_some_and(|v| v == "1") {
            let total_deferred: usize = spine_b_deferred.values().sum();
            eprintln!(
                "[SPINE_B] general_routed={spine_b_general_routed} \
                 general_deferred={total_deferred} reasons={spine_b_deferred:?}"
            );
        }
    }

    /// Process all pending graphs and finalize.
    ///
    /// RPython codewriter.py:79-85: enum_pending_graphs loop + finished.
    pub fn make_jitcodes_pending(
        &mut self,
        callcontrol: &mut CallControl,
        config: &GraphTransformConfig,
    ) -> AllJitCodes {
        self.drain_pending_graphs(callcontrol, config);
        self.assembler.finished(&callcontrol.callinfocollection);
        let in_order = callcontrol.collect_jitcodes_in_alloc_order();
        let by_path = callcontrol.jitcodes().clone();
        AllJitCodes { by_path, in_order }
    }
}

/// Explicit structural deferral gate for widening Spine B onto Match'd
/// general `TwoPhaseSubject` graphs. Returns `None` when the rtyped flowspace
/// graph can assemble directly through `transform_opname_graph_to_jitcode`,
/// or `Some(reason)` naming the specific unported Spine B shape.
fn opname_spine_defer_reason(
    flow_graph: &crate::flowspace::model::FunctionGraph,
    path: &crate::parse::CallPath,
    callcontrol: &CallControl,
    config: &GraphTransformConfig,
    rtyper: Option<&crate::translator::rtyper::rtyper::RPythonTyper>,
    subject_paths: &indexmap::IndexMap<crate::flowspace::model::GraphKey, crate::parse::CallPath>,
) -> Option<&'static str> {
    let mut seen_helpers = std::collections::HashSet::new();
    subject_defer_reason(
        flow_graph,
        path,
        callcontrol,
        config,
        rtyper,
        subject_paths,
        &mut seen_helpers,
    )
}

/// [`opname_spine_defer_reason`] with the graphs already looked at.
fn subject_defer_reason(
    flow_graph: &crate::flowspace::model::FunctionGraph,
    path: &crate::parse::CallPath,
    callcontrol: &CallControl,
    config: &GraphTransformConfig,
    rtyper: Option<&crate::translator::rtyper::rtyper::RPythonTyper>,
    subject_paths: &indexmap::IndexMap<crate::flowspace::model::GraphKey, crate::parse::CallPath>,
    seen_helpers: &mut std::collections::HashSet<usize>,
) -> Option<&'static str> {
    // 1. Graphs mutated in `callcontrol.function_graphs_mut()` AFTER
    // `run_two_phase_prepass` (`support.rs rewrite_jit_merge_points` /
    // `rewrite_eval_override_graphs`).
    if callcontrol
        .jitdrivers_sd()
        .iter()
        .any(|jd| jd.portal_graph == *path || jd.jit_merge_point_in == *path)
        || callcontrol.eval_override_graphs().contains(path)
    {
        return Some("post-prepass-mutated");
    }

    // 2. Shapes that `flowspace_adapter::function_graph_to_flowspace` rewrote
    // into synthetic RPython containers for the kind-oracle prepass whose
    // runtime memory layout does not yet match Rust's inline ABI, plus
    // over-specialized constant inputargs / Void ABI drift between a partial
    // annotated caller set and Spine A / skipped callers.
    if let Some(legacy_graph) = callcontrol.function_graphs().get(path) {
        if let Some(reason) = legacy_adapter_layout_defer_reason(&legacy_graph, callcontrol) {
            return Some(reason);
        }
        if let Some(reason) =
            subject_abi_or_const_input_defer_reason(flow_graph, &legacy_graph, callcontrol)
        {
            return Some(reason);
        }
    }
    opname_spine_defer_reason_in_graph(
        flow_graph,
        callcontrol,
        config,
        rtyper,
        subject_paths,
        seen_helpers,
    )
}

/// Why Spine B cannot write `callee`, when `callee` is an
/// `_always_inline_ = True` subject. `None` when it is not one, or when it can.
fn strict_callee_defer_reason(
    callee: &crate::flowspace::model::GraphRef,
    callcontrol: &CallControl,
    config: &GraphTransformConfig,
    rtyper: Option<&crate::translator::rtyper::rtyper::RPythonTyper>,
    subject_paths: &indexmap::IndexMap<crate::flowspace::model::GraphKey, crate::parse::CallPath>,
    seen_helpers: &mut std::collections::HashSet<usize>,
) -> Option<&'static str> {
    let key = crate::flowspace::model::GraphKey::of(callee);
    let path = subject_paths.get(&key)?;
    let callee = callee.borrow();
    let func = callee.func.as_ref()?;
    if !func._always_inline_.is_strict()
        || func._dont_inline_
        || func.oopspec.is_some()
        || !seen_helpers.insert(key.as_usize())
    {
        return None;
    }
    let reason = subject_defer_reason(
        &callee,
        path,
        callcontrol,
        config,
        rtyper,
        subject_paths,
        seen_helpers,
    )?;
    if spine_b_defer_detail_enabled() {
        eprintln!(
            "[SPINE_B_DEFER_DETAIL] always_inline_callee\t{}\t{reason}",
            path.display_name()
        );
    }
    Some(reason)
}

fn spine_b_defer_detail_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("MAJIT_SPINE_B_DEFER_LOG").is_some_and(|v| v == "1"))
}

fn flow_returnblock_has_predecessor(flow_graph: &crate::flowspace::model::FunctionGraph) -> bool {
    flow_graph.iterblocks().into_iter().any(|block| {
        block.borrow().exits.iter().any(|link| {
            link.borrow()
                .target
                .as_ref()
                .is_some_and(|target| std::rc::Rc::ptr_eq(target, &flow_graph.returnblock))
        })
    })
}

/// Bind native `pyre_object::lowlevel_string` residual implementations for
/// synthesized `STRPTR` `stroruni.*` oopspecs (`stroruni.{concat,equal,cmp,slice}`).
fn oopspec_native_fnaddr_src(
    spec: &str,
    callee_graph: &crate::flowspace::model::FunctionGraph,
) -> Option<crate::parse::CallPath> {
    use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
    let base = spec.split('(').next().unwrap_or(spec);
    let non_void_args: Vec<LowLevelType> = callee_graph
        .startblock
        .borrow()
        .inputargs
        .iter()
        .filter_map(hlv_lltype)
        .filter(|ty| *ty != LowLevelType::Void)
        .collect();
    let first = non_void_args.first()?;
    if *first != *crate::translator::rtyper::lltypesystem::rstr::STRPTR {
        return None;
    }
    match (base, non_void_args.len()) {
        ("stroruni.concat", 2) => Some(crate::parse::CallPath::from_segments([
            "pyre_object",
            "lowlevel_string",
            "jit_ll_strconcat",
        ])),
        ("stroruni.equal", 2) => Some(crate::parse::CallPath::from_segments([
            "pyre_object",
            "lowlevel_string",
            "jit_ll_streq",
        ])),
        ("stroruni.cmp", 2) => Some(crate::parse::CallPath::from_segments([
            "pyre_object",
            "lowlevel_string",
            "jit_ll_strcmp",
        ])),
        ("stroruni.slice", 3) => Some(crate::parse::CallPath::from_segments([
            "pyre_object",
            "lowlevel_string",
            "_ll_stringslice",
        ])),
        _ => None,
    }
}

/// Defer a `TwoPhaseSubject` when the hybrid prepass specialized its shared
/// `None`-key graph to a subset of callers (constant-folding an inputarg into
/// the body, e.g. `oefmt_noargs(ZeroDivisionError, "division by zero")`, or
/// erasing an inputarg / return slot to `Void` while Spine A / annotate-skipped
/// callers still pass or expect the declared Rust ABI).
fn subject_abi_or_const_input_defer_reason(
    flow_graph: &crate::flowspace::model::FunctionGraph,
    legacy_graph: &FunctionGraph,
    callcontrol: &CallControl,
) -> Option<&'static str> {
    use crate::annotator::model::SomeObjectTrait;
    use crate::flowspace::model::Hlvalue;
    use crate::model::ConcreteType;

    let flow_start = flow_graph.startblock.borrow();
    for arg in &flow_start.inputargs {
        if let Hlvalue::Variable(v) = arg
            && v.annotation
                .borrow()
                .as_ref()
                .is_some_and(|s| s.is_constant())
        {
            return Some("constant_inputarg_folded");
        }
    }
    // jtransform.py Transformer.rewrite_call splits the caller's operands
    // by getkind, and flatten.py make_return uses the same register bank.
    // An opaque GC pointer and a raw address both occupy one slot, but
    // cannot share an ABI (e.g. a raw array base cast to OBJECTPTR).
    use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
    let mut flow_inputs = flow_start
        .inputargs
        .iter()
        .filter(|arg| hlv_ir_type(arg) != majit_ir::value::Type::Void);
    for (idx, (kind, requires_bool)) in callcontrol
        .expected_non_void_arg_types(legacy_graph)
        .enumerate()
    {
        let Some(arg) = flow_inputs.next() else {
            if spine_b_defer_detail_enabled() {
                eprintln!(
                    "[SPINE_B_DEFER_DETAIL] input_or_return_abi_mismatch\t{} missing_flow_arg={idx} expected=({kind:?}, bool={requires_bool})",
                    legacy_graph.name,
                );
            }
            return Some("input_or_return_abi_mismatch");
        };
        if hlv_ir_type(arg) != kind
            || (requires_bool && hlv_lltype(arg) != Some(LowLevelType::Bool))
        {
            if spine_b_defer_detail_enabled() {
                eprintln!(
                    "[SPINE_B_DEFER_DETAIL] input_or_return_abi_mismatch\t{} arg[{idx}] flow={:?} ll={:?} expected=({kind:?}, bool={requires_bool})",
                    legacy_graph.name,
                    hlv_ir_type(arg),
                    hlv_lltype(arg),
                );
            }
            return Some("input_or_return_abi_mismatch");
        }
    }
    if let Some(extra) = flow_inputs.next() {
        if spine_b_defer_detail_enabled() {
            eprintln!(
                "[SPINE_B_DEFER_DETAIL] input_or_return_abi_mismatch\t{} extra_flow_arg={:?} ll={:?}",
                legacy_graph.name,
                hlv_ir_type(extra),
                hlv_lltype(extra),
            );
        }
        return Some("input_or_return_abi_mismatch");
    }
    let flow_result = flow_graph
        .returnblock
        .borrow()
        .inputargs
        .first()
        .map(hlv_ir_type)
        .unwrap_or(majit_ir::value::Type::Void);
    if let Some(expected) = callcontrol.declared_graph_result_type(legacy_graph) {
        if flow_result != expected
            && !(flow_result == majit_ir::value::Type::Void
                && !flow_returnblock_has_predecessor(flow_graph))
        {
            if spine_b_defer_detail_enabled() {
                eprintln!(
                    "[SPINE_B_DEFER_DETAIL] input_or_return_abi_mismatch\t{} return flow={flow_result:?} expected={expected:?}",
                    legacy_graph.name,
                );
            }
            return Some("input_or_return_abi_mismatch");
        }
    } else if let Some(ret_var) = legacy_graph
        .block(legacy_graph.returnblock)
        .inputargs
        .first()
    {
        let legacy_ct = FunctionGraph::concretetype_of(ret_var);
        if legacy_ct != ConcreteType::Unknown
            && (flow_result != majit_ir::value::Type::Void) != (legacy_ct != ConcreteType::Void)
        {
            if spine_b_defer_detail_enabled() {
                eprintln!(
                    "[SPINE_B_DEFER_DETAIL] input_or_return_abi_mismatch\t{} return flow={flow_result:?} legacy_ct={legacy_ct:?}",
                    legacy_graph.name,
                );
            }
            return Some("input_or_return_abi_mismatch");
        }
    }
    None
}

fn verify_spine_b_quasi_immutable_hooks(
    lowered: &FunctionGraph,
    flow_graph: &crate::flowspace::model::FunctionGraph,
    belongs_bk: &std::rc::Rc<crate::annotator::bookkeeper::Bookkeeper>,
    path: &crate::parse::CallPath,
    callcontrol: &CallControl,
) {
    use crate::flowspace::model::ConstValue;
    use crate::model::{LinkArg, OpKind};
    use crate::translator::rtyper::lltypesystem::lltype::_ptr_obj;
    use std::collections::{HashMap, HashSet};

    #[derive(Debug, Clone, PartialEq, Eq, Hash)]
    enum QuasiReceiver {
        Var(u64),
        ConstRefAddr(i64),
        Const(ConstValue),
    }

    fn receiver_from_const(value: &ConstValue) -> QuasiReceiver {
        match value {
            ConstValue::LLPtr(ptr)
                if ptr.nonzero()
                    && let Ok(Some(_ptr_obj::IntCast(addr))) = ptr._obj0_value() =>
            {
                QuasiReceiver::ConstRefAddr(addr)
            }
            ConstValue::LLAddress(
                crate::translator::rtyper::lltypesystem::lltype::_address::IntCast(addr),
            ) => QuasiReceiver::ConstRefAddr(*addr),
            other => QuasiReceiver::Const(other.clone()),
        }
    }

    fn resolve_var(
        mut id: u64,
        var_alias: &HashMap<u64, u64>,
        var_const: &HashMap<u64, QuasiReceiver>,
    ) -> QuasiReceiver {
        for _ in 0..=var_alias.len() {
            if let Some(receiver) = var_const.get(&id) {
                return receiver.clone();
            }
            let Some(&next) = var_alias.get(&id) else {
                break;
            };
            if next == id {
                break;
            }
            id = next;
        }
        var_const
            .get(&id)
            .cloned()
            .unwrap_or(QuasiReceiver::Var(id))
    }

    fn resolve_linkarg(
        arg: &LinkArg,
        var_alias: &HashMap<u64, u64>,
        var_const: &HashMap<u64, QuasiReceiver>,
    ) -> QuasiReceiver {
        match arg {
            LinkArg::Value(v) => resolve_var(v.id(), var_alias, var_const),
            LinkArg::Const(c) => receiver_from_const(&c.value),
        }
    }

    for block in &lowered.blocks {
        let mut var_alias: HashMap<u64, u64> = HashMap::new();
        let mut var_const: HashMap<u64, QuasiReceiver> = HashMap::new();
        let mut forced_hooks: HashSet<(QuasiReceiver, Option<String>, String)> = HashSet::new();
        for op in &block.operations {
            match &op.kind {
                OpKind::ConstRefAddr(addr) => {
                    if let Some(res) = &op.result {
                        var_const.insert(res.id(), QuasiReceiver::ConstRefAddr(*addr));
                    }
                }
                OpKind::UnaryOp {
                    op: unop, operand, ..
                } if unop == "same_as" => {
                    if let Some(res) = &op.result {
                        var_alias.insert(res.id(), operand.id());
                    }
                }
                OpKind::LoweredBlackholeOp { opname, args }
                    if matches!(opname.as_str(), "ref_copy" | "int_copy") && args.len() == 1 =>
                {
                    if let Some(res) = &op.result {
                        match &args[0] {
                            LinkArg::Value(src) => {
                                var_alias.insert(res.id(), src.id());
                            }
                            LinkArg::Const(c) => {
                                var_const.insert(res.id(), receiver_from_const(&c.value));
                            }
                        }
                    }
                }
                OpKind::JitForceQuasiImmutable { base, mutate_field } => {
                    let receiver = resolve_linkarg(base, &var_alias, &var_const);
                    forced_hooks.insert((
                        receiver,
                        mutate_field.owner_root.clone(),
                        mutate_field.name.clone(),
                    ));
                }
                OpKind::Call { target, args, .. }
                    if crate::codewriter::jtransform::is_jit_force_quasi_immutable_target(
                        callcontrol,
                        target,
                    ) =>
                {
                    if let (Some(base), Some(LinkArg::Const(c))) = (args.first(), args.get(1))
                        && let Some(name) = c.value.as_pystr()
                    {
                        let receiver = resolve_linkarg(base, &var_alias, &var_const);
                        forced_hooks.insert((receiver, None, name.to_string()));
                    }
                }
                OpKind::Call { .. } | OpKind::IndirectCall { .. } => {
                    forced_hooks.clear();
                }
                OpKind::FieldWrite { base, field, .. } => {
                    if callcontrol
                        .field_immutability(field.owner_root.as_deref(), &field.name)
                        .is_some_and(|rank| rank.is_quasi_immutable())
                    {
                        let receiver = resolve_var(base.id(), &var_alias, &var_const);
                        let expected_mutate = format!("mutate_{}", field.name);
                        let has_matching_hook =
                            forced_hooks.remove(&(
                                receiver.clone(),
                                field.owner_root.clone(),
                                expected_mutate.clone(),
                            )) || forced_hooks.remove(&(receiver, None, expected_mutate));
                        if !has_matching_hook {
                            let owner = field.owner_root.as_deref().unwrap_or("<?>");
                            let lowered_ops: Vec<String> = block
                                .operations
                                .iter()
                                .map(|o| format!("{:?}", o.kind))
                                .collect();
                            let mut flow_blocks = Vec::new();
                            for fb in flow_graph.iterblocks() {
                                let b = fb.borrow();
                                let fops: Vec<String> = b
                                    .operations
                                    .iter()
                                    .map(|fo| {
                                        format!("{}({:?}) -> {:?}", fo.opname, fo.args, fo.result)
                                    })
                                    .collect();
                                flow_blocks.push(format!(
                                    "block({:?}): [{}]",
                                    crate::flowspace::model::BlockKey::of(&fb),
                                    fops.join("; ")
                                ));
                            }
                            let bk_info = belongs_bk
                                .classdef_for_known_struct_root(owner)
                                .map(|cd| {
                                    let cd_b = cd.borrow();
                                    let desc = cd_b.classdesc.borrow();
                                    format!(
                                        "cd={:?}, classdesc.immutable_fields={:?}, host._immutable_fields_={:?}",
                                        cd_b.name,
                                        desc.immutable_fields,
                                        desc.pyobj.class_get("_immutable_fields_"),
                                    )
                                })
                                .unwrap_or_else(|| format!("no classdef for {owner:?}"));
                            panic!(
                                "Spine B missing jit_force_quasi_immutable hook before store to \
                                 quasi-immutable field {owner}.{} in graph {path}\n\
                                 bookkeeper: {bk_info}\n\
                                 lowered block {:?} ops:\n  {}\n\
                                 flow_graph blocks:\n  {}",
                                field.name,
                                block.id,
                                lowered_ops.join("\n  "),
                                flow_blocks.join("\n  "),
                            );
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

/// Whether `op` allocates a block and copies a whole value into it.
///
/// Of a gc block, the rtyped form (`malloc` plus field stores) keeps neither
/// the destructor of the STRUCT, for which `rewrite_op_malloc` takes
/// `alloc_with_del`, nor `nonmovable`, which it refuses. Of a raw block it
/// changes the allocator: `ll_raw_malloc_fixedsize` is C `malloc`, and the
/// interpreter frees the block with `Box::from_raw`. Spine A's residual call
/// of the native function keeps all three.
fn is_malloc_with_initializer(op: &crate::model::OpKind) -> bool {
    matches!(
        op,
        crate::model::OpKind::Call { target, args, .. }
            if !args.is_empty()
                && (crate::model::lltype_fixed_malloc_flavor(target).is_some()
                    || crate::model::is_raw_malloc_of_value(target))
    )
}

fn legacy_adapter_layout_defer_reason(
    graph: &FunctionGraph,
    callcontrol: &CallControl,
) -> Option<&'static str> {
    use crate::model::OpKind;
    for block in &graph.blocks {
        for op in &block.operations {
            match &op.kind {
                OpKind::FieldRead { field, .. } | OpKind::FieldWrite { field, .. } => {
                    if field.vec_part.is_some() || field.inline_vec {
                        return Some("adapter_erased_vec_part");
                    }
                    // jtransform.py Transformer.rewrite_op_getsubstruct takes
                    // the field address on raw owners and refuses GC interiors.
                    // The adapter's getattr loses the borrow on inline structs.
                    // Keep the original projection: getfield_gc_r would pass
                    // the first word of the struct as the method receiver.
                    if field.taken_by_address
                        && crate::assembler::inline_substruct_field_layout(callcontrol, field)
                            .is_some()
                    {
                        return Some("adapter_erased_substruct_borrow");
                    }
                    if field.is_vtable_method_slot() {
                        return Some("adapter_erased_indirect_call");
                    }
                    if field
                        .owner_root
                        .as_deref()
                        .is_some_and(majit_ir::descr::is_shaped_tuple_name)
                    {
                        return Some("adapter_erased_shaped_tuple");
                    }
                }
                OpKind::IndirectCall { .. } => {
                    return Some("adapter_erased_indirect_call");
                }
                OpKind::Call {
                    target: crate::model::CallTarget::FunctionPath { segments, .. },
                    ..
                } if segments.as_slice() == [crate::model::UNKNOWN_INDIRECT_CALL] => {
                    return Some("adapter_erased_indirect_call");
                }
                kind if is_malloc_with_initializer(kind) => {
                    return Some("adapter_erased_malloc_initializer");
                }
                OpKind::Call {
                    target:
                        crate::model::CallTarget::SyntheticTransparentCtor {
                            name, owner_path, ..
                        },
                    ..
                } if owner_path.is_empty() && majit_ir::descr::is_shaped_tuple_name(name) => {
                    return Some("adapter_erased_shaped_tuple");
                }
                OpKind::RawLoad {
                    item_ty, itemsize, ..
                }
                | OpKind::RawStore {
                    item_ty, itemsize, ..
                }
                | OpKind::GcLoadIndexed {
                    item_ty, itemsize, ..
                } => {
                    // `flowspace_adapter::raw_item_lltype` widens narrow integer
                    // items (`u8`/`i8`/`u16`/`i16`/`u32`/`i32`) to word-sized
                    // `Signed`/`Unsigned`; defer until `raw_item_lltype` preserves
                    // narrow `rffi` integer `LowLevelType`s so Spine B never
                    // emits a word-sized load/store for a narrow item.
                    if matches!(
                        item_ty,
                        crate::model::ValueType::Int | crate::model::ValueType::Unsigned
                    ) && crate::translator::rtyper::lltypesystem::rffi::size_and_sign(
                        &crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Signed,
                    )
                    .is_ok_and(|(word_size, _)| *itemsize != word_size)
                    {
                        return Some("adapter_erased_narrow_item_width");
                    }
                }
                OpKind::ConstFnAddr { .. }
                | OpKind::ConstSymbolic { .. }
                | OpKind::GuardTrue { .. }
                | OpKind::GuardFalse { .. }
                | OpKind::GuardValue { .. }
                | OpKind::VableForce { .. } => {
                    return Some("adapter_erased_legacy_op");
                }
                _ => {}
            }
        }
    }
    None
}

fn has_unspellable_tuple_owner(hlv: &crate::flowspace::model::Hlvalue) -> bool {
    let Some(ty) = hlv_lltype(hlv) else {
        return false;
    };
    let Some(st) = crate::codewriter::jtransform_opname::owner_struct_of_lltype(&ty) else {
        return false;
    };
    crate::translator::rtyper::rtuple::tuple_struct_items(&st).is_some()
        && crate::codewriter::call::ll_tuple_owner_spelling(&st).is_none()
}

fn hlv_lltype(
    hlv: &crate::flowspace::model::Hlvalue,
) -> Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType> {
    use crate::flowspace::model::Hlvalue;
    match hlv {
        Hlvalue::Variable(v) => v.concretetype(),
        Hlvalue::Constant(c) => c.concretetype.clone(),
    }
}

fn hlv_ir_type(hlv: &crate::flowspace::model::Hlvalue) -> majit_ir::value::Type {
    match hlv_lltype(hlv).as_ref().map(crate::model::getkind) {
        Some(crate::model::ConcreteType::Signed) => majit_ir::value::Type::Int,
        Some(crate::model::ConcreteType::GcRef) => majit_ir::value::Type::Ref,
        Some(crate::model::ConcreteType::Float) => majit_ir::value::Type::Float,
        Some(crate::model::ConcreteType::Void) => majit_ir::value::Type::Void,
        Some(crate::model::ConcreteType::Unknown) | None => majit_ir::value::Type::Ref,
    }
}

fn opname_spine_defer_reason_in_graph(
    flow_graph: &crate::flowspace::model::FunctionGraph,
    callcontrol: &CallControl,
    config: &GraphTransformConfig,
    rtyper: Option<&crate::translator::rtyper::rtyper::RPythonTyper>,
    subject_paths: &indexmap::IndexMap<crate::flowspace::model::GraphKey, crate::parse::CallPath>,
    seen_helpers: &mut std::collections::HashSet<usize>,
) -> Option<&'static str> {
    use crate::flowspace::model::{ConstValue, Hlvalue};
    use crate::translator::rtyper::lltypesystem::lltype::{GcKind, LowLevelType};

    let hlv_is_void =
        |hlv: &Hlvalue| -> bool { matches!(hlv_lltype(hlv), Some(LowLevelType::Void)) };
    let has_unsupported_prebuilt_llptr = |hlv: &Hlvalue| -> bool {
        let Hlvalue::Constant(c) = hlv else {
            return false;
        };
        crate::codewriter::assembler::is_unsupported_const_for_emit(
            &c.value,
            c.concretetype.as_ref(),
        )
    };

    let mut has_vable_array_setfield = false;

    for block_rc in flow_graph.iterblocks() {
        let block = block_rc.borrow();
        for op in &block.operations {
            match op.opname.as_str() {
                "raw_memcopy" => return Some("raw_memcopy"),
                "raw_load" | "gc_load_indexed" => {
                    if !hlv_is_void(&op.result)
                        && hlv_ir_type(&op.result) == majit_ir::value::Type::Ref
                    {
                        return Some("raw_load_r");
                    }
                }
                "raw_store" => {
                    if let Some(val) = op.args.get(2)
                        && !hlv_is_void(val)
                        && hlv_ir_type(val) == majit_ir::value::Type::Ref
                    {
                        return Some("raw_store_r");
                    }
                }
                "getarrayitem" => {
                    if let Some(arr) = op.args.first()
                        && hlv_ir_type(arr) == majit_ir::value::Type::Int
                        && !hlv_is_void(&op.result)
                        && hlv_ir_type(&op.result) == majit_ir::value::Type::Ref
                    {
                        return Some("getarrayitem_raw_r");
                    }
                }
                "setarrayitem" => {
                    if let (Some(arr), Some(val)) = (op.args.first(), op.args.get(2))
                        && hlv_ir_type(arr) == majit_ir::value::Type::Int
                        && !hlv_is_void(val)
                        && hlv_ir_type(val) == majit_ir::value::Type::Ref
                    {
                        return Some("setarrayitem_raw_r");
                    }
                }
                "getinteriorfield" | "setinteriorfield" => {
                    if let Some(base) = op.args.first() {
                        let ty = hlv_lltype(base);
                        let is_string_like = ty.as_ref().is_some_and(|t| {
                            use crate::translator::rtyper::lltypesystem::{rbytearray, rstr};
                            *t == *rstr::STRPTR
                                || *t == *rstr::UNICODEPTR
                                || *t == *rbytearray::BYTEARRAYPTR
                        });
                        let is_gc_array = matches!(
                            ty,
                            Some(LowLevelType::Ptr(p))
                                if p._gckind() == GcKind::Gc
                                    && matches!(
                                        p.TO,
                                        crate::translator::rtyper::lltypesystem::lltype::PtrTarget::Array(_)
                                    )
                        );
                        if !is_string_like && !is_gc_array {
                            return Some("unsupported_interiorfield");
                        }
                    }
                }
                "getsubstruct" => {
                    if let (Some(base), Some(fname_hlv)) = (op.args.first(), op.args.get(1)) {
                        let ll_fname =
                            crate::codewriter::jtransform_opname::field_name_of(fname_hlv);
                        let is_raw = matches!(
                            hlv_lltype(base),
                            Some(LowLevelType::Ptr(p)) if p._gckind() == GcKind::Raw
                        );
                        if !is_raw {
                            return Some("gc_getsubstruct");
                        }
                        if has_unspellable_tuple_owner(base) {
                            return Some("unmapped_struct_field");
                        }
                        let field =
                            crate::codewriter::jtransform_opname::field_descriptor_of_hlvalue(
                                base,
                                &ll_fname,
                                "getsubstruct",
                            );
                        if !crate::codewriter::assembler::has_resolved_field_layout(
                            callcontrol,
                            &field,
                        ) {
                            return Some("unmapped_struct_field");
                        }
                    }
                }
                "getfield" | "setfield" => {
                    let is_void = if op.opname == "getfield" {
                        hlv_is_void(&op.result)
                    } else {
                        op.args.get(2).is_some_and(&hlv_is_void)
                    };
                    if !is_void
                        && !crate::codewriter::jtransform_opname::is_typeptr_getset(op)
                        && let (Some(base), Some(fname_hlv)) = (op.args.first(), op.args.get(1))
                    {
                        if has_unspellable_tuple_owner(base) {
                            return Some("unmapped_struct_field");
                        }
                        let ll_fname =
                            crate::codewriter::jtransform_opname::field_name_of(fname_hlv);
                        let field =
                            crate::codewriter::jtransform_opname::field_descriptor_of_hlvalue(
                                base, &ll_fname, &op.opname,
                            );
                        let is_str_hash = field.name == "hash"
                            && matches!(
                                field.owner_root.as_deref(),
                                Some("rpy_string" | "rpy_unicode")
                            );
                        let is_typeptr =
                            crate::codewriter::heaptracker::is_typeptr_field(callcontrol, &field);
                        if !is_str_hash
                            && !is_typeptr
                            && hlv_ir_type(base) == majit_ir::value::Type::Int
                        {
                            if op.opname == "getfield"
                                && hlv_ir_type(&op.result) == majit_ir::value::Type::Ref
                            {
                                // `rewrite_op_getfield` computes `pure` from `if immut:` (`ImmutableRanking.__nonzero__`);
                                // a quasi raw-r read raises `getfield_raw_r (without _pure) not supported` before `record_quasiimmut_field`.
                                let is_pure = matches!(
                                    hlv_lltype(base),
                                    Some(LowLevelType::Ptr(p))
                                        if matches!(
                                            &p.TO,
                                            crate::translator::rtyper::lltypesystem::lltype::PtrTarget::Struct(st)
                                                if st._immutable_field(&ll_fname).is_truthy()
                                        )
                                );
                                if !is_pure {
                                    return Some("getfield_raw_r");
                                }
                            } else if op.opname == "setfield"
                                && op
                                    .args
                                    .get(2)
                                    .is_some_and(|v| hlv_ir_type(v) == majit_ir::value::Type::Ref)
                            {
                                return Some("setfield_raw_r");
                            }
                        }
                        if !is_str_hash
                            && !is_typeptr
                            && !crate::codewriter::assembler::has_resolved_field_layout(
                                callcontrol,
                                &field,
                            )
                        {
                            if field
                                .owner_root
                                .as_deref()
                                .is_some_and(|o| o.ends_with("_vtable"))
                            {
                                return Some("synthesized_vtable_field");
                            }
                            return Some("unmapped_struct_field");
                        }
                        if op.opname == "setfield"
                            && config.vable_arrays.iter().any(|va| {
                                va.name == field.name
                                    && va.owner_root.as_deref().is_some_and(|o| {
                                        field.owner_root.as_deref().is_some_and(|fo| {
                                            majit_ir::descr::canonical_struct_name(o)
                                                == majit_ir::descr::canonical_struct_name(fo)
                                        })
                                    })
                            })
                        {
                            has_vable_array_setfield = true;
                        }
                    }
                }
                "malloc" => {
                    if let Some(Hlvalue::Constant(c)) = op.args.first()
                        && let ConstValue::LowLevelType(ty) = &c.value
                        && let LowLevelType::Struct(st) = ty.as_ref()
                        && st._gckind == GcKind::Gc
                    {
                        if crate::translator::rtyper::rtuple::tuple_struct_items(st).is_some() {
                            let Some(sp) = crate::codewriter::call::ll_tuple_owner_spelling(st)
                            else {
                                return Some("unmapped_struct_malloc");
                            };
                            if crate::codewriter::assembler::bh_size_spec_for(
                                callcontrol,
                                &sp,
                                majit_ir::descr::struct_id_for_name(&sp),
                            )
                            .is_none()
                            {
                                return Some("unmapped_struct_malloc");
                            }
                        } else {
                            let owner = st._name.as_str();
                            let owner_id = majit_ir::descr::struct_id_for_name(owner);
                            if crate::codewriter::assembler::bh_size_spec_for(
                                callcontrol,
                                owner,
                                owner_id,
                            )
                            .is_none()
                            {
                                return Some("unmapped_struct_malloc");
                            }
                        }
                    }
                }
                "direct_call" => {
                    if let Some(Hlvalue::Constant(c)) = op.args.first()
                        && let ConstValue::LLPtr(ptr) = &c.value
                        && let Ok(Some(
                            crate::translator::rtyper::lltypesystem::lltype::_ptr_obj::Func(func),
                        )) = ptr._obj0_value()
                    {
                        if func._name.ends_with("make_pyerror_from_exc_object") && op.args.len() > 5
                        {
                            return Some("make_pyerror_from_exc_object_arity");
                        }
                        let resolved_callee_rc = func.graph_ref().or_else(|| {
                            rtyper.and_then(|rt| {
                                func.graph.and_then(|id| {
                                    crate::translator::rtyper::lltypesystem::rstr::graph_ref_for_funcptr_id(rt, id)
                                })
                            })
                        });
                        // Mirror `jtransform_opname`'s `direct_call` target
                        // resolution and `call.rs::getcalldescr`'s exact
                        // signature check (`FUNC.ARGS` kinds + declared
                        // `FUNC.RESULT`), skipping inline-expanded oopspecs
                        // that never reach `getcalldescr`.
                        let target = if let Some(jit_path) =
                            crate::codewriter::strfind::host_env_jit_builtin_path(&func)
                        {
                            crate::model::CallTarget::from_call_path(&jit_path)
                        } else {
                            match func.graph_ref().and_then(|g| {
                                subject_paths.get(&crate::flowspace::model::GraphKey::of(&g))
                            }) {
                                Some(path) => crate::model::CallTarget::from_call_path(path),
                                None => crate::model::CallTarget::from_call_path(
                                    &crate::codewriter::jtransform_opname::callpath_from_func_name(
                                        &func._name,
                                    ),
                                ),
                            }
                        };
                        let callee_is_oopspec = resolved_callee_rc.as_ref().is_some_and(|rc| {
                            rc.borrow()
                                .func
                                .as_ref()
                                .is_some_and(|f| f.oopspec.is_some())
                        });
                        let callee_inline_oopspec = callcontrol
                            .get_oopspec(&target)
                            .as_deref()
                            .is_some_and(is_inline_expanded_oopspec)
                            || resolved_callee_rc.as_ref().is_some_and(|rc| {
                                rc.borrow()
                                    .func
                                    .as_ref()
                                    .and_then(|f| f.oopspec.as_deref())
                                    .is_some_and(is_inline_expanded_oopspec)
                            });
                        // Before `strfind::register_lowlevel_helper_callees` runs,
                        // synthesized rtyper helper funcptrs still carry an
                        // unspecialized `func._name` (e.g. `ll_inst_type`,
                        // `ll_new`) that can collide with unrelated legacy Rust
                        // functions in `CallControl::function_graphs` (such as
                        // `pyre_object::pyobject::ll_inst_type`). Those helpers
                        // are registered under their own specialized `callee_path`
                        // and validated immediately below.
                        let is_registered_lowlevel_helper = rtyper.is_some_and(|rt| {
                            func.graph.is_some_and(|id| rt.is_lowlevel_helper_graph(id))
                        }) && !callee_is_oopspec
                            && crate::codewriter::strfind::will_register_lowlevel_helper_callee(
                                callcontrol,
                                &func,
                            );
                        if !callee_inline_oopspec && !is_registered_lowlevel_helper {
                            let actual_arg_types: Vec<majit_ir::value::Type> = op
                                .args
                                .get(1..)
                                .unwrap_or(&[])
                                .iter()
                                .filter(|a| !hlv_is_void(a))
                                .map(&hlv_ir_type)
                                .collect();
                            let actual_result_type = hlv_ir_type(&op.result);
                            if !callcontrol.direct_call_signature_matches(
                                &target,
                                &actual_arg_types,
                                actual_result_type,
                            ) {
                                if spine_b_defer_detail_enabled() {
                                    eprintln!(
                                        "[SPINE_B_DEFER_DETAIL] callee_signature_mismatch\t{target}\tactual_args={actual_arg_types:?}\tactual_ret={actual_result_type:?}",
                                    );
                                }
                                return Some("callee_signature_mismatch");
                            }
                        }
                        // Synthesized oopspec helpers that lower to a residual
                        // `CallResidual` (`stroruni.concat`, `stroruni.slice`,
                        // `stroruni.equal`, `stroruni.cmp`, `int.py_div`,
                        // `list.delslice_*`, `*dict.lookup`, ...) need a bound
                        // native `fnaddr` in `CallControl`; otherwise
                        // `fnaddr_binding_for_target` mints a symbolic
                        // `0x7add...` address that faults if called at runtime.
                        if let Some(callee_rc) = resolved_callee_rc.as_ref()
                            && !subject_paths
                                .contains_key(&crate::flowspace::model::GraphKey::of(callee_rc))
                        {
                            let callee_graph = callee_rc.borrow();
                            if let Some(spec) = callee_graph
                                .func
                                .as_ref()
                                .and_then(|f| f.oopspec.as_deref())
                                && !is_inline_expanded_oopspec(spec)
                                && !has_bound_native_fnaddr(&func._name, callcontrol)
                                && !oopspec_native_fnaddr_src(spec, &callee_graph).is_some_and(
                                    |src| callcontrol.lookup_function_fnaddr(&src).is_some(),
                                )
                            {
                                if spine_b_defer_detail_enabled() {
                                    eprintln!(
                                        "[SPINE_B_DEFER_DETAIL] oopspec_residual_no_fnaddr\t{}\tspec={spec}",
                                        func._name,
                                    );
                                }
                                return Some("oopspec_residual_no_fnaddr");
                            }
                        }
                        // `inline.py auto_inlining` raises `CannotInline` when a
                        // call of an `_always_inline_ = True` graph stays. A
                        // callee outside `prejit_optimizations`' set would
                        // stay a call here; `inline_marked_graph` on Spine A
                        // still expands it.
                        if let Some(callee_rc) = resolved_callee_rc.as_ref()
                            && let Some(reason) = strict_callee_defer_reason(
                                callee_rc,
                                callcontrol,
                                config,
                                rtyper,
                                subject_paths,
                                seen_helpers,
                            )
                        {
                            return Some(reason);
                        }
                        // Transitive lowlevel helper callees registered by
                        // `strfind::register_lowlevel_helper_callees` will also
                        // assemble through Spine B during drain.
                        if let Some(rt) = rtyper
                            && let Some(callee_id) = func.graph
                            && rt.is_lowlevel_helper_graph(callee_id)
                        {
                            if seen_helpers.insert(callee_id)
                                && let Some(callee_rc) = resolved_callee_rc.as_ref()
                            {
                                let callee_graph = callee_rc.borrow();
                                let is_oopspec = callee_graph
                                    .func
                                    .as_ref()
                                    .is_some_and(|f| f.oopspec.is_some());
                                if !is_oopspec {
                                    match crate::codewriter::strfind::classify_lowlevel_helper_registration(
                                        callcontrol,
                                        &func,
                                        &callee_graph,
                                    ) {
                                        crate::codewriter::strfind::LowlevelHelperRegistration::UnboundResidual => {
                                            return Some("residual_helper_no_fnaddr");
                                        }
                                        crate::codewriter::strfind::LowlevelHelperRegistration::BoundResidual => {}
                                        crate::codewriter::strfind::LowlevelHelperRegistration::LookInside => {
                                            if let Some(reason) =
                                                opname_spine_defer_reason_in_graph(
                                                    &callee_graph,
                                                    callcontrol,
                                                    config,
                                                    rtyper,
                                                    subject_paths,
                                                    seen_helpers,
                                                )
                                            {
                                                return Some(reason);
                                            }
                                        }
                                    }
                                }
                            }
                        } else if crate::codewriter::strfind::host_env_jit_builtin_path(&func)
                            .is_none()
                            && let Some(callee_rc) = func.graph_ref()
                            && !subject_paths
                                .contains_key(&crate::flowspace::model::GraphKey::of(&callee_rc))
                        {
                            let callee_graph = callee_rc.borrow();
                            let is_oopspec = callee_graph
                                .func
                                .as_ref()
                                .is_some_and(|f| f.oopspec.is_some());
                            if !is_oopspec {
                                let p =
                                    crate::codewriter::jtransform_opname::callpath_from_func_name(
                                        &func._name,
                                    );
                                let stripped_path =
                                    crate::local_crates::strip_alias_crate_prefix(&p.segments)
                                        .map(crate::parse::CallPath::from_segments);
                                let ad_only_candidate =
                                    |candidate: &crate::parse::CallPath| -> bool {
                                        !callcontrol.is_candidate(candidate)
                                            && callcontrol.is_candidate(
                                                &crate::codewriter::call::access_directly_path(
                                                    candidate,
                                                ),
                                            )
                                    };
                                if ad_only_candidate(&p)
                                    || stripped_path.as_ref().is_some_and(ad_only_candidate)
                                {
                                    if spine_b_defer_detail_enabled() {
                                        eprintln!(
                                            "[SPINE_B_DEFER_DETAIL] access_directly_callee_not_specialized\t{}",
                                            func._name,
                                        );
                                    }
                                    return Some("access_directly_callee_not_specialized");
                                }
                                let p_target = crate::model::CallTarget::from_call_path(&p);
                                let stripped_known = stripped_path.is_some_and(|sp| {
                                    let st = crate::model::CallTarget::from_call_path(&sp);
                                    callcontrol.has_function_graph(&sp)
                                        || callcontrol.lookup_function_fnaddr(&sp).is_some()
                                        || callcontrol.get_oopspec(&st).is_some()
                                });
                                if !callcontrol.has_function_graph(&p)
                                    && callcontrol.lookup_function_fnaddr(&p).is_none()
                                    && callcontrol.get_oopspec(&p_target).is_none()
                                    && !stripped_known
                                {
                                    if spine_b_defer_detail_enabled() {
                                        eprintln!(
                                            "[SPINE_B_DEFER_DETAIL] unmapped_cachedgraph_callee\t{}",
                                            func._name,
                                        );
                                    }
                                    return Some("unmapped_cachedgraph_callee");
                                }
                            }
                        }
                    }
                }
                "indirect_call" => {
                    // Match `call.py CallControl.graphs_from` and
                    // `jtransform.py Transformer.handle_residual_indirect_call`:
                    // when `ConstValue::None` (or no candidate graph in
                    // `subject_paths`) leaves targets unknown, keep the graph
                    // on Spine B as a residual indirect call instead of
                    // deferring it to Spine A.
                    if let Some(graphs) = op.args.last().and_then(|arg| match arg {
                        Hlvalue::Constant(c)
                            if matches!(c.concretetype, Some(LowLevelType::Void)) =>
                        {
                            match &c.value {
                                ConstValue::Graphs(ids) => {
                                    let paths: Vec<crate::parse::CallPath> =
                                        ids.iter()
                                            .filter_map(|id| {
                                                subject_paths
                                                .get(&crate::flowspace::model::GraphKey::from_usize(
                                                    *id,
                                                ))
                                                .cloned()
                                            })
                                            .collect();
                                    (!paths.is_empty()).then_some(paths)
                                }
                                _ => None,
                            }
                        }
                        _ => None,
                    }) {
                        let actual_arg_types: Vec<majit_ir::value::Type> = op
                            .args
                            .get(1..)
                            .unwrap_or(&[])
                            .iter()
                            .filter(|a| !hlv_is_void(a))
                            .map(&hlv_ir_type)
                            .collect();
                        let actual_result_type = hlv_ir_type(&op.result);
                        if !callcontrol.indirect_call_signature_matches(
                            &graphs,
                            &actual_arg_types,
                            actual_result_type,
                        ) {
                            if spine_b_defer_detail_enabled() {
                                eprintln!(
                                    "[SPINE_B_DEFER_DETAIL] callee_signature_mismatch\tindirect({:?})\tactual_args={actual_arg_types:?}\tactual_ret={actual_result_type:?}",
                                    graphs.first().map(|p| p.display_name()),
                                );
                            }
                            return Some("callee_signature_mismatch");
                        }
                    }
                }
                _ => {}
            }
            let arg_slice = match op.opname.as_str() {
                // `direct_call` / `indirect_call` args[0] is a Func ptr (not pooled via emit_const_r);
                // `getfield(const, 'typeptr')` folds to a constant class ptr.
                "direct_call" | "indirect_call" => op.args.get(1..).unwrap_or(&[]),
                "getfield" if crate::codewriter::jtransform_opname::is_typeptr_getset(op) => &[],
                _ => op.args.as_slice(),
            };
            if arg_slice.iter().any(&has_unsupported_prebuilt_llptr) {
                return Some("prebuilt_llptr_const");
            }
        }
        for link in &block.exits {
            if link
                .borrow()
                .args
                .iter()
                .flatten()
                .any(&has_unsupported_prebuilt_llptr)
            {
                return Some("prebuilt_llptr_const");
            }
        }
    }

    if has_vable_array_setfield {
        return Some("local_vable_array_write");
    }

    None
}

/// Whether `jtransform.rs::handle_builtin_call` expands this oopspec inline
/// into blackhole/JIT instructions without emitting a residual `Call` to the
/// callee's `fnaddr`. Any other oopspec lowers to a residual call and therefore
/// requires a bound native `fnaddr` in `CallControl`.
fn is_inline_expanded_oopspec(spec: &str) -> bool {
    let base = spec.split('(').next().unwrap_or(spec);
    base.starts_with("virtual_ref")
        || matches!(
            base,
            // `jtransform.rs::_handle_jit_call`: `jit.force_virtual` and
            // `jit.not_in_trace` lower to residual `_handle_oopspec_call`s
            // and require a bound native `fnaddr`.
            "jit.debug"
                | "jit.assert_green"
                | "jit.current_trace_length"
                | "jit.isconstant"
                | "jit.isvirtual"
                | "jit.conditional_call"
                | "jit.conditional_call_value"
                | "list.len"
                | "list.len_foldable"
                | "list.getitem"
                | "list.getitem_foldable"
                | "list.setitem"
                | "newlist"
                | "newlist_hint"
                | "newlist_clear"
                | "stroruni.copy_contents"
                | "raw_ptradd"
        )
}

fn has_bound_native_fnaddr(func_name: &str, callcontrol: &CallControl) -> bool {
    let p = crate::codewriter::jtransform_opname::callpath_from_func_name(func_name);
    if callcontrol.lookup_function_fnaddr(&p).is_some() {
        return true;
    }
    crate::local_crates::strip_alias_crate_prefix(&p.segments)
        .map(crate::parse::CallPath::from_segments)
        .is_some_and(|sp| callcontrol.lookup_function_fnaddr(&sp).is_some())
}

impl Default for CodeWriter {
    fn default() -> Self {
        Self::new()
    }
}

fn struct_is_raw_flavor(callcontrol: &CallControl, name: &str) -> bool {
    crate::front::llbc_hints::alloc_flavor_raw_contains(&callcontrol.raw_alloc_flavor_structs, name)
}

fn struct_is_repr_transparent(callcontrol: &CallControl, name: &str) -> bool {
    callcontrol
        .struct_layout_for(name)
        .is_some_and(|layout| layout.repr_transparent)
}

fn interior_struct_layout(
    callcontrol: &CallControl,
    name: &str,
) -> Option<crate::translator::backendopt::malloc::MallocStructLayout> {
    let layout = callcontrol.struct_layout_for(name)?;
    Some(
        crate::translator::backendopt::malloc::MallocStructLayout::from_fields(
            layout.fields.iter().map(|f| {
                (
                    f.name.clone(),
                    match f.field_type {
                        majit_ir::value::Type::Int => crate::model::ValueType::Int,
                        majit_ir::value::Type::Ref => crate::model::ValueType::Ref(None),
                        majit_ir::value::Type::Float => crate::model::ValueType::Float,
                        majit_ir::value::Type::Void => crate::model::ValueType::Void,
                    },
                )
            }),
            crate::codewriter::assembler::minted_exception_has_destructor(callcontrol, name),
        ),
    )
}

/// Codewriter-time producer for `CallTarget::Method.resolved_path`.
///
/// Walks every unstamped Method op in `graph`, looks up the receiver's
/// annotated Variable via `value_to_var`, extracts
/// `SomeInstance.classdef` when present, resolves the impl_type name
/// from the MethodDesc's selfclassdef, builds
/// `CallPath::for_impl_method` and stamps it as `resolved_path`.
/// call.py `getfunctionptr(graph)` — consumer does
/// `function_graphs.get(&path)` directly.
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn stamp_classdef_hints_on_graph(
    graph: &mut FunctionGraph,
    value_to_var: &crate::translator::rtyper::flowspace_adapter::LegacyToTyped,
) {
    use crate::annotator::model::SomeValue;
    use crate::model::{CallTarget, OpKind};
    let mut stamps: Vec<(usize, usize, String, String)> = Vec::new();
    for (b_idx, block) in graph.blocks.iter().enumerate() {
        for (o_idx, op) in block.operations.iter().enumerate() {
            let OpKind::Call {
                target:
                    CallTarget::Method {
                        resolved_path: None,
                        fun_decl_id: None,
                        name: method_name,
                        ..
                    },
                args,
                ..
            } = &op.kind
            else {
                continue;
            };
            let Some(receiver) = args.first() else {
                continue;
            };
            let Some(annotated_var) = value_to_var.get(receiver) else {
                continue;
            };
            let annotation = annotated_var.annotation.borrow();
            let Some(rc_someval) = annotation.as_ref() else {
                continue;
            };
            let SomeValue::Instance(inst) = &**rc_someval else {
                continue;
            };
            let Some(classdef_rc) = &inst.classdef else {
                continue;
            };
            // Resolve impl_type from the MethodDesc selfclassdef.
            // `getmethoddesc_for_attribute` returns the filtered desc
            // set (classdesc.py lookup_filter); in pyre's
            // closed world the receiver SomeInstance carries a single
            // concrete classdef, so the set binds to one selfclassdef
            // and `.next()` selects it. A multi-desc PBC set has no
            // representation in `CallTarget::Method` (carries one path)
            // — that polymorphic case is the §M3 annotator
            // monomorphization boundary, not reachable here.
            // Fallback to receiver classdef.name when:
            //   1. Bookkeeper weak-ref upgrade fails (fixture).
            //   2. getmethoddesc_for_attribute returns empty Vec.
            //   3. lookup_classdef cannot resolve selfclassdef key.
            let impl_type = if let Some(bk) = classdef_rc.borrow().bookkeeper.upgrade() {
                match bk
                    .getmethoddesc_for_attribute(classdef_rc, method_name)
                    .into_iter()
                    .next()
                {
                    Some(md) => {
                        let selfclassdef = md.borrow().selfclassdef;
                        match selfclassdef.and_then(|sc| bk.lookup_classdef(sc)) {
                            Some(cd) => cd.borrow().name.clone(),
                            None => classdef_rc.borrow().name.clone(),
                        }
                    }
                    None => classdef_rc.borrow().name.clone(),
                }
            } else {
                classdef_rc.borrow().name.clone()
            };
            stamps.push((b_idx, o_idx, method_name.clone(), impl_type));
        }
    }
    for (b_idx, o_idx, method_name, impl_type) in stamps {
        let normalized = impl_type.replace('.', "::");
        let path = crate::parse::CallPath::for_impl_method(&normalized, &method_name);
        let op = &mut graph.blocks[b_idx].operations[o_idx];
        if let OpKind::Call {
            target: CallTarget::Method { resolved_path, .. },
            ..
        } = &mut op.kind
        {
            *resolved_path = Some(path);
        }
    }
}

/// Non-void start-block inputarg kinds. Used only when the path has no
/// registered function type; `get_jitcode_calldescr` otherwise reads
/// `FUNC.ARGS`.
fn cfg_non_void_arg_classes(graph: &FunctionGraph) -> String {
    let start_block = graph.block(graph.startblock);
    let mut arg_classes = String::new();
    // `graph_arg_types` reads the leading `Input` operations of a graph that
    // carries no `inputargs`; both sides list the same parameters.
    let args: Vec<_> = if start_block.inputargs.is_empty() {
        start_block
            .operations
            .iter()
            .take_while(|op| matches!(op.kind, crate::model::OpKind::Input { .. }))
            .filter_map(|op| op.result.as_ref())
            .collect()
    } else {
        start_block.inputargs.iter().collect()
    };
    for (index, arg) in args.into_iter().enumerate() {
        use crate::model::ConcreteType;
        let class = match FunctionGraph::concretetype_of(arg) {
            ConcreteType::Signed => 'i',
            ConcreteType::GcRef => 'r',
            ConcreteType::Float => 'f',
            ConcreteType::Void => continue,
            ConcreteType::Unknown => panic!(
                "{}: start-block inputarg {index} has no concrete type, \
                 so `getkind` has no kind to project",
                graph.name
            ),
        };
        arg_classes.push(class);
    }
    arg_classes
}

/// `s_ImpossibleValue.rtyper_makerepr` is `impossible_repr` (Void).
/// `get_jitcode_calldescr` still stamps FUNC.RESULT. A Void CFG return
/// (or a returnblock with no predecessor) is not a live kind disagreement.
fn reconcile_impossible_return(declared: Option<char>, cfg_kind: char, pred_count: usize) -> char {
    match declared {
        Some(declared) if declared != cfg_kind && (cfg_kind == 'v' || pred_count == 0) => declared,
        _ => cfg_kind,
    }
}

/// `call.py` `get_jitcode_calldescr` result kind is `FUNC.RESULT`.
/// When the declaration is present it must equal the CFG return colour.
fn func_result_kind(graph_name: &str, declared: Option<char>, cfg_kind: char) -> char {
    match declared {
        Some(declared) if declared == cfg_kind => declared,
        Some(declared) => panic!(
            "graph {graph_name} declared FUNC.RESULT={declared} but CFG return kind is {cfg_kind}"
        ),
        None => cfg_kind,
    }
}

/// Mirror of `FUNC.RESULT` in `rpython/jit/codewriter/call.py` `CallControl.get_jitcode_calldescr`.
///
/// Upstream reads `lltype.typeOf(fnptr).TO.RESULT` from the function
/// pointer type; the graph-level surface is
/// `flowspace/model.py` `graph.returnblock = Block([return_var])`,
/// where `return_var.concretetype` carries the same information.
/// Pyre reads `graph.concretetype(returnblock.inputargs[0])`,
/// which routes straight to the backing
/// [`crate::flowspace::model::Variable::concretetype`] cell carried
/// inline on the returnblock inputarg Variable.  The Variable IS the type source.
/// Links whose target is `returnblock`. Zero means the body never
/// returns: every path raises or aborts.
fn returnblock_predecessor_count(graph: &FunctionGraph) -> usize {
    let ret = graph.returnblock;
    // `flowspace/model.py iterblocks` / `annrpython.py flowin`: a
    // folded-None Some arm is not a predecessor of the return var.
    graph
        .iterblocks()
        .iter()
        .map(|block| block.exits.iter().filter(|link| link.target == ret).count())
        .sum()
}

fn graph_result_kind(graph: &FunctionGraph) -> char {
    let returnblock = graph.block(graph.returnblock);
    let Some(arg) = returnblock.inputargs.first() else {
        return 'v';
    };
    use crate::model::ConcreteType;
    match FunctionGraph::concretetype_of(arg) {
        ConcreteType::Signed => 'i',
        ConcreteType::GcRef => 'r',
        ConcreteType::Float => 'f',
        ConcreteType::Void => 'v',
        // Same reason as the inputarg projection above: `'v'` is the kind of
        // a function that returns nothing, so answering it for an unresolved
        // type tells every caller to discard a result the callee does
        // produce.  Never taken over the image — the four classified arms
        // answer 4096 `r`, 906 `i`, 552 `v` and 30 `f`.
        ConcreteType::Unknown => panic!(
            "{}: returnblock inputarg has no concrete type, so `getkind` has \
             no kind to project",
            graph.name
        ),
    }
}

#[cfg(test)]
mod result_kind_tests {
    use super::*;
    use crate::model::ConcreteType;

    /// The refusal above is never taken over the built image, so this is what
    /// keeps it armed: a graph still carrying the pre-rtyper `returnvar` has
    /// no `concretetype` cell set, which is the same `Unknown` an unresolved
    /// front-end type would present.
    #[test]
    #[should_panic(expected = "returnblock inputarg has no concrete type")]
    fn an_unresolved_return_type_is_refused() {
        let graph = FunctionGraph::new("unresolved_return");
        let _ = graph_result_kind(&graph);
    }

    /// Control for the above: the same shape with the cell set projects the
    /// kind rather than refusing, so the test pair separates "no kind" from
    /// "this graph shape".
    #[test]
    fn a_resolved_return_type_is_projected() {
        let mut graph = FunctionGraph::new("resolved_return");
        let var = graph.alloc_value_var_with_type(ConcreteType::Signed);
        let returnblock = graph.returnblock;
        graph.block_mut(returnblock).inputargs = vec![var];
        assert_eq!(graph_result_kind(&graph), 'i');
    }

    #[test]
    #[should_panic(expected = "declared FUNC.RESULT=r but CFG return kind is i")]
    fn func_result_kind_disagreement_is_a_hard_error() {
        let _ = func_result_kind("unwrap_cell", Some('r'), 'i');
    }

    #[test]
    fn func_result_kind_uses_the_function_type_when_it_matches() {
        assert_eq!(func_result_kind("g", Some('r'), 'r'), 'r');
        assert_eq!(func_result_kind("g", None, 'i'), 'i');
    }

    /// Unfollowed / impossible return vars stay Void; the calldescr is
    /// still FUNC.RESULT (`get_jitcode_calldescr`).
    #[test]
    fn void_cfg_return_uses_declared_func_result() {
        assert_eq!(reconcile_impossible_return(Some('i'), 'v', 2), 'i');
        assert_eq!(reconcile_impossible_return(Some('i'), 'v', 0), 'i');
        assert_eq!(reconcile_impossible_return(Some('r'), 'i', 1), 'i');
        assert_eq!(
            func_result_kind(
                "w_dict_delitem_object_strategy",
                Some('i'),
                reconcile_impossible_return(Some('i'), 'v', 2)
            ),
            'i'
        );
    }

    /// `|| missing_hash_hook()` aborts. Nothing links to `returnblock`,
    /// so the synthetic return var is not `FUNC.RESULT`.
    #[test]
    fn an_aborting_body_has_no_return_predecessor() {
        let mut graph = FunctionGraph::new("call_once");
        let entry = graph.startblock;
        graph.set_raise_implicit(entry, "AssertionError");
        assert_eq!(returnblock_predecessor_count(&graph), 0);
        let ret = graph.alloc_value_var_with_type(ConcreteType::Signed);
        graph.set_return(entry, Some(ret));
        assert_eq!(returnblock_predecessor_count(&graph), 1);
    }
}

#[cfg(test)]
mod stamp_classdef_hints_tests {
    use super::*;
    use crate::annotator::bookkeeper::Bookkeeper;
    use crate::annotator::classdesc::{ClassDef, ClassDesc};
    use crate::annotator::description::ClassDefKey;
    use crate::annotator::model::{SomeInstance, SomeValue};
    use crate::flowspace::model::{HostObject, Variable};
    use crate::model::{CallTarget, OpKind, ValueType};
    use std::cell::RefCell;
    use std::rc::Rc;

    fn make_classdef(name: &str) -> Rc<RefCell<ClassDef>> {
        let bk = Rc::new(Bookkeeper::new());
        let pyobj = HostObject::new_class(name, vec![]);
        let desc = Rc::new(RefCell::new(ClassDesc::new_shell(&bk, pyobj, name.into())));
        ClassDef::new(&bk, &desc)
    }

    /// End-to-end producer test: a Call(Method) op whose receiver
    /// carries an annotated `SomeInstance(classdef=PyFrame)` gets a
    /// Producer stamps `resolved_path` on the Method op.
    #[test]
    fn stamp_classdef_hints_on_graph_stamps_resolved_path() {
        let classdef = make_classdef("PyFrame");

        // Synthetic flowspace Variable annotated SomeInstance(PyFrame).
        let recv_var = Variable::new();
        *recv_var.annotation.borrow_mut() = Some(Rc::new(SomeValue::Instance(SomeInstance::new(
            Some(classdef.clone()),
            false,
            Default::default(),
        ))));

        let mut graph = FunctionGraph::new("producer_test");
        let _result_var = graph
            .push_op_var(
                graph.startblock,
                OpKind::Call {
                    target: CallTarget::method("push_value", Some("H".to_string())),
                    args: crate::model::call_args(vec![recv_var.clone()]),
                    result_ty: ValueType::Unknown,
                },
                true,
            )
            .expect("push_op_var should succeed");
        let mut value_to_var = std::collections::HashMap::new();
        value_to_var.insert(recv_var.clone(), recv_var.clone());

        stamp_classdef_hints_on_graph(&mut graph, &value_to_var);

        let op = &graph.blocks[graph.startblock.0].operations[0];
        let OpKind::Call { target, .. } = &op.kind else {
            panic!("expected Call op");
        };
        let expected_path = crate::parse::CallPath::for_impl_method("PyFrame", "push_value");
        assert_eq!(target.resolved_path(), Some(&expected_path));
    }

    /// Receivers whose annotation is `None` (annotator did not bind
    /// them) leave the hint untouched and do not poison the
    /// side-table. The string-keyed heuristic still runs for those
    /// sites until slices C4-C6 retire it.
    #[test]
    fn stamp_classdef_hints_on_graph_skips_unannotated_receiver() {
        let recv_var = Variable::new();
        // No annotation bound.
        let mut graph = FunctionGraph::new("producer_test");
        graph
            .push_op_var(
                graph.startblock,
                OpKind::Call {
                    target: CallTarget::method("push_value", Some("H".to_string())),
                    args: crate::model::call_args(vec![recv_var.clone()]),
                    result_ty: ValueType::Unknown,
                },
                true,
            )
            .expect("push_op_var should succeed");
        let mut value_to_var = std::collections::HashMap::new();
        value_to_var.insert(recv_var.clone(), recv_var.clone());

        stamp_classdef_hints_on_graph(&mut graph, &value_to_var);

        let op = &graph.blocks[graph.startblock.0].operations[0];
        let OpKind::Call { target, .. } = &op.kind else {
            panic!("expected Call op");
        };
        assert_eq!(target.resolved_path(), None);
    }

    /// When the receiver classdef's `attrs[method_name].s_value` carries
    /// a `SomePBC` with a `MethodDesc`, the producer routes the receiver
    /// classdef + method name through `Bookkeeper.getmethoddesc_for_attribute`
    /// so the upstream-orthodox `bookkeeper.methoddescs` cache (per
    /// `bookkeeper.py getmethoddesc`) is populated. The cache
    /// is the real PyPy structure; pyre stores no separate
    /// MethodDescKey side-table on CallControl.
    #[test]
    fn stamp_classdef_hints_on_graph_primes_bookkeeper_methoddescs() {
        use crate::annotator::bookkeeper::MethodDescKey;
        use crate::annotator::classdesc::Attribute;
        use crate::annotator::description::{DescEntry, FunctionDesc};
        use crate::annotator::model::SomePBC;
        use crate::flowspace::argument::Signature;

        let bk = Rc::new(Bookkeeper::new());
        let pyobj = HostObject::new_class("PyFrame", vec![]);
        let desc = Rc::new(RefCell::new(ClassDesc::new_shell(
            &bk,
            pyobj,
            "PyFrame".into(),
        )));
        let classdef = ClassDef::new(&bk, &desc);
        bk.register_classdef(classdef.clone());
        let classdef_key = ClassDefKey::from_classdef(&classdef);

        // Seed the realistic upstream pattern: `attrs[push_value]`
        // carries an *unbound* MethodDesc (selfclassdef = None). PyPy
        // attaches the unbound carrier to the class dict at class-
        // definition time, then `bookkeeper.py` getdesc binds it
        // to the receiver on every access. The producer must perform
        // the same bind via `getmethoddesc_for_attribute`.
        let funcdesc = crate::annotator::description::FuncDescEntry::plain(Rc::new(RefCell::new(
            FunctionDesc::new(
                bk.clone(),
                None,
                "push_value",
                Signature::new(vec!["self".into(), "v".into()], None, None),
                None,
                None,
            ),
        )));
        let unbound = bk.getmethoddesc(
            &funcdesc,
            classdef_key,
            None,
            "push_value",
            std::collections::BTreeMap::new(),
        );
        assert_eq!(
            unbound.borrow().selfclassdef,
            None,
            "test fixture seeds an unbound MethodDesc",
        );
        let pbc = SomePBC::new([DescEntry::Method(unbound.clone())], false);
        let mut attr = Attribute::new("push_value");
        attr.s_value = SomeValue::PBC(pbc);
        classdef
            .borrow_mut()
            .attrs
            .insert("push_value".into(), attr);

        // Receiver Variable annotated SomeInstance(PyFrame).
        let recv_var = Variable::new();
        *recv_var.annotation.borrow_mut() = Some(Rc::new(SomeValue::Instance(SomeInstance::new(
            Some(classdef.clone()),
            false,
            Default::default(),
        ))));

        let mut graph = FunctionGraph::new("producer_test");
        graph
            .push_op_var(
                graph.startblock,
                OpKind::Call {
                    target: CallTarget::method("push_value", Some("H".to_string())),
                    args: crate::model::call_args(vec![recv_var.clone()]),
                    result_ty: ValueType::Unknown,
                },
                true,
            )
            .expect("push_op_var should succeed");
        let mut value_to_var = std::collections::HashMap::new();
        value_to_var.insert(recv_var.clone(), recv_var.clone());

        stamp_classdef_hints_on_graph(&mut graph, &value_to_var);

        // Producer routed the receiver classdef + method name through
        // `getmethoddesc_for_attribute`, which executed the upstream
        // bind path: `getmethoddesc(funcdesc, originclassdef,
        // selfclassdef=receiver_classdef, name)`. The cache now
        // contains the *bound* entry (selfclassdef = Some(receiver_key)).
        let bound_key = MethodDescKey {
            funcdesc_id: funcdesc.desc_key(),
            originclassdef: classdef_key,
            selfclassdef: Some(classdef_key),
            name: "push_value".into(),
            flags: Vec::new(),
        };
        let cached_bound = bk
            .methoddescs
            .borrow()
            .get(&bound_key)
            .cloned()
            .expect("producer should prime bookkeeper.methoddescs with the bound entry");
        assert_eq!(
            cached_bound.borrow().selfclassdef,
            Some(classdef_key),
            "primed entry must be bound to the receiver classdef",
        );
        assert!(
            !Rc::ptr_eq(&cached_bound, &unbound),
            "bound entry is a distinct MethodDesc rc from the seeded unbound carrier",
        );

        // resolved_path stamped directly on the op.
        let op = &graph.blocks[graph.startblock.0].operations[0];
        let OpKind::Call { target, .. } = &op.kind else {
            panic!("expected Call op");
        };
        let expected_path = crate::parse::CallPath::for_impl_method("PyFrame", "push_value");
        assert_eq!(target.resolved_path(), Some(&expected_path));
    }
}

#[cfg(test)]
mod exception_class_hierarchy_tests {
    use super::CodeWriter;
    use crate::front::llbc_hints::ExceptionClassHint;
    use std::rc::Rc;

    #[test]
    fn dual_gate_registry_mints_declared_exception_hierarchy_once() {
        let mut callcontrol = crate::call::CallControl::new();
        callcontrol.exception_class_hints = vec![ExceptionClassHint::new(
            "E",
            "C(B)",
            vec!["A".to_string(), "B".to_string(), "C".to_string()],
        )];
        callcontrol.set_error_carrier(crate::OwnedErrorCarrierSpec {
            carrier_path: "error::PyErrorObject".to_string(),
            ..Default::default()
        });
        let writer = CodeWriter::new();
        let registry = writer.dual_gate_registry(&callcontrol);
        let base = registry
            .bookkeeper()
            .exception_class_base("E")
            .expect("minted base");
        let child = registry
            .bookkeeper()
            .exception_class_variant("E", "C")
            .expect("minted EC");
        assert!(child.borrow().issubclass(&base));
        let again = writer.dual_gate_registry(&callcontrol);
        assert!(Rc::ptr_eq(registry.bookkeeper(), again.bookkeeper()));
        assert!(Rc::ptr_eq(
            &again
                .bookkeeper()
                .exception_class_base("E")
                .expect("cached base"),
            &base
        ));
    }
}

#[cfg(test)]
mod release_written_subject_tests {
    use super::CodeWriter;
    use crate::flowspace::model::{Block, GraphKey};
    use crate::model::FunctionGraph;
    use crate::parse::CallPath;
    use crate::translator::rtyper::call_registry::TwoPhaseSubject;
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::rc::Rc;

    #[test]
    fn a_marked_graph_keeps_its_types_for_callers_written_later() {
        let mut callcontrol = crate::call::CallControl::new();
        let writer = CodeWriter::new();
        let registry = writer.dual_gate_registry(&callcontrol);
        let mut kept = Vec::new();
        for (name, hint, dont_inline) in [
            ("plain", None, false),
            ("marked", Some("always_inline"), false),
            ("marked_try", Some("always_inline_try"), false),
            ("refused", Some("always_inline"), true),
        ] {
            let path = CallPath::from_segments([name]);
            let mut graph = FunctionGraph::new(name);
            graph.hints.extend(hint.map(String::from));
            graph.func.dont_inline = dont_inline;
            callcontrol.register_function_graph(path.clone(), graph);
            let typed = Rc::new(RefCell::new(crate::flowspace::model::FunctionGraph::new(
                name,
                Block::shared(vec![]),
            )));
            registry.two_phase().insert_subject(
                path.clone(),
                TwoPhaseSubject {
                    graph_key: GraphKey::of(&typed),
                    graph: typed,
                    pygraph: None,
                    value_to_var: HashMap::new(),
                    value_to_var_candidates: HashMap::new(),
                    constant_concretetypes: HashMap::new(),
                    constant_hlvalues: HashMap::new(),
                    block_map: HashMap::new(),
                },
            );
            writer.release_written_subject(&callcontrol, &path);
            if registry.two_phase().subjects.contains_key(&path) {
                kept.push(name);
            }
        }
        assert_eq!(kept, ["marked", "marked_try"]);
    }
}

#[cfg(test)]
mod call_registry_policy_tests {
    use super::CodeWriter;
    use crate::call::CallControl;
    use crate::parse::CallPath;
    use crate::policy::DefaultJitPolicy;

    fn callcontrol() -> CallControl {
        let mut graph = crate::model::FunctionGraph::new("root");
        let entry = graph.startblock;
        graph.set_return(entry, None);
        let mut callcontrol = CallControl::new();
        callcontrol.register_function_graph_with_hints(root(), graph, Vec::new());
        callcontrol
    }

    fn root() -> CallPath {
        CallPath::from_segments(["root"])
    }

    /// Discover from `root`, as `call.py find_all_graphs` does from a portal.
    fn find_graphs(callcontrol: &mut CallControl) {
        callcontrol.find_helper_graphs(&mut DefaultJitPolicy::new(), &[root()]);
        assert!(callcontrol.look_inside_function().is_some());
    }

    /// The registry of the first discovery serves a repeated one.
    #[test]
    fn call_registry_outlives_a_repeated_discovery() {
        let mut callcontrol = callcontrol();
        let writer = CodeWriter::new();
        find_graphs(&mut callcontrol);
        let registry = writer.dual_gate_registry(&callcontrol);
        find_graphs(&mut callcontrol);
        assert!(std::rc::Rc::ptr_eq(
            &registry,
            &writer.dual_gate_registry(&callcontrol)
        ));
    }
}

#[cfg(test)]
mod skip_arm_tdc_order_tests {
    use super::skip_arm_tdc_then_resolve;
    use crate::annotator::bookkeeper::Bookkeeper;
    use crate::model::{ConcreteType, ExitCase, ExitSwitch, FunctionGraph, Link, OpKind};
    use crate::translator::rtyper::legacy_annotator::annotate_with_bookkeeper;
    use std::collections::HashSet;
    use std::rc::Rc;

    fn none_repr_var(graph: &mut FunctionGraph) -> crate::flowspace::model::Variable {
        let v = graph.alloc_value_var_with_type(crate::model::ConcreteType::Void);
        *v.annotation.borrow_mut() = Some(Rc::new(crate::annotator::model::s_none()));
        v
    }

    #[test]
    fn none_repr_store_becomes_the_typed_null_of_the_field() {
        // `rclass.py InstanceRepr.rtype_setattr`: `hop.inputargs(self, Void,
        // r_value)` converts a `NoneRepr` value through `rnone.py
        // pairtype(NoneRepr, Repr).convert_from_to`, `inputconst(r_to, None)`.
        let mut graph = FunctionGraph::new("none_store");
        let entry = graph.startblock;
        let base = graph.alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
        graph.push_inputarg_var(entry, base.clone());
        let x = none_repr_var(&mut graph);
        graph.push_inputarg_var(entry, x.clone());
        let _ = graph.push_op_var(
            entry,
            OpKind::FieldWrite {
                base,
                field: crate::model::FieldDescriptor::new("f", Some("Owner".to_string())),
                value: crate::model::LinkArg::Value(x),
                ty: crate::model::ValueType::Ref(None),
            },
            false,
        );
        graph.set_return(entry, None);
        super::convert_none_operands(&mut graph, &crate::codewriter::call::CallControl::new());
        let ops = &graph.block(entry).operations;
        let Some(OpKind::FieldWrite {
            value: crate::model::LinkArg::Value(stored),
            ..
        }) = ops
            .iter()
            .map(|op| &op.kind)
            .find(|k| matches!(k, OpKind::FieldWrite { .. }))
        else {
            panic!("FieldWrite survives");
        };
        assert!(ops.iter().any(|op| {
            matches!(op.kind, OpKind::ConstRefNull) && op.result.as_ref() == Some(stored)
        }));
    }

    #[test]
    #[should_panic(expected = "TyperError: convert_const(None)")]
    fn none_repr_store_into_an_int_word_is_refused() {
        // `Int` is the word of a `Signed` number (`rint.py
        // IntegerRepr.convert_const` raises), of a `PtrRepr` (`rptr.py`
        // defers to `Repr.convert_const`, which raises) and of a raw
        // instance; a store carries no annotation naming which.
        let mut graph = FunctionGraph::new("none_int_store");
        let entry = graph.startblock;
        let base = graph.alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
        graph.push_inputarg_var(entry, base.clone());
        let x = none_repr_var(&mut graph);
        graph.push_inputarg_var(entry, x.clone());
        let _ = graph.push_op_var(
            entry,
            OpKind::FieldWrite {
                base,
                field: crate::model::FieldDescriptor::new("f", Some("Owner".to_string())),
                value: crate::model::LinkArg::Value(x),
                ty: crate::model::ValueType::Int,
            },
            false,
        );
        graph.set_return(entry, None);
        super::convert_none_operands(&mut graph, &crate::codewriter::call::CallControl::new());
    }

    /// A `None` stored into the `Int` field `f` of a `SomeInstance` base whose
    /// classdef annotates `f` as `attr`.
    fn none_store_into_an_instance_attribute(
        attr: crate::annotator::model::SomeValue,
    ) -> FunctionGraph {
        use crate::annotator::classdesc::{Attribute, ClassDef, ClassDesc};
        use crate::annotator::model::{SomeInstance, SomeValue};
        use crate::flowspace::model::HostObject;
        use std::cell::RefCell;
        let bk = Rc::new(Bookkeeper::new());
        let desc = Rc::new(RefCell::new(ClassDesc::new_shell(
            &bk,
            HostObject::new_class("Owner", vec![]),
            "Owner".into(),
        )));
        let classdef = ClassDef::new(&bk, &desc);
        let mut attrdef = Attribute::new("f");
        attrdef.s_value = attr;
        classdef.borrow_mut().attrs.insert("f".into(), attrdef);

        let mut graph = FunctionGraph::new("none_attr_store");
        let entry = graph.startblock;
        let base = graph.alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
        *base.annotation.borrow_mut() = Some(Rc::new(SomeValue::Instance(SomeInstance::new(
            Some(classdef),
            false,
            Default::default(),
        ))));
        graph.push_inputarg_var(entry, base.clone());
        let x = none_repr_var(&mut graph);
        graph.push_inputarg_var(entry, x.clone());
        let _ = graph.push_op_var(
            entry,
            OpKind::FieldWrite {
                base,
                field: crate::model::FieldDescriptor::new("f", Some("Owner".to_string())),
                value: crate::model::LinkArg::Value(x),
                ty: crate::model::ValueType::Int,
            },
            false,
        );
        graph.set_return(entry, None);
        super::convert_none_operands(&mut graph, &crate::codewriter::call::CallControl::new());
        graph
    }

    #[test]
    fn none_repr_store_into_a_function_pointer_attribute_is_a_null_word() {
        // `rclass.py InstanceRepr.rtype_setattr` converts into the repr of
        // the attribute's `s_value`; a `SomePBC` attribute is a
        // `FunctionsPBCRepr`, whose `convert_const(None)` is
        // `nullptr(FUNCTYPE)`.
        let graph = none_store_into_an_instance_attribute(crate::annotator::model::s_none());
        let ops = &graph.block(graph.startblock).operations;
        let Some(OpKind::FieldWrite {
            value: crate::model::LinkArg::Value(stored),
            ..
        }) = ops
            .iter()
            .map(|op| &op.kind)
            .find(|k| matches!(k, OpKind::FieldWrite { .. }))
        else {
            panic!("FieldWrite survives");
        };
        assert!(
            ops.iter()
                .any(|op| matches!(op.kind, OpKind::ConstInt(0))
                    && op.result.as_ref() == Some(stored))
        );
    }

    #[test]
    #[should_panic(expected = "TyperError: convert_const(None)")]
    fn none_repr_store_into_an_integer_attribute_is_refused() {
        // `rint.py IntegerRepr.convert_const` raises for `None`.
        none_store_into_an_instance_attribute(crate::annotator::model::SomeValue::Integer(
            crate::annotator::model::SomeInteger::new(false, false),
        ));
    }

    #[test]
    #[should_panic(expected = "TyperError: convert_const(None)")]
    fn none_repr_into_an_integer_repr_is_refused() {
        // `rint.py IntegerRepr.convert_const` raises for `None`.
        let mut graph = FunctionGraph::new("none_into_int");
        let entry = graph.startblock;
        let x = none_repr_var(&mut graph);
        graph.push_inputarg_var(entry, x.clone());
        let (target, args) = graph.create_block_with_arg_vars(1);
        *args[0].annotation.borrow_mut() =
            Some(Rc::new(crate::annotator::model::SomeValue::Integer(
                crate::annotator::model::SomeInteger::new(false, false),
            )));
        graph.set_goto(entry, target, vec![x]);
        graph.set_return(target, None);
        super::convert_none_operands(&mut graph, &crate::codewriter::call::CallControl::new());
    }

    fn store_profilefunc_callee(
        stamp: bool,
        class_root: Option<&str>,
    ) -> crate::model::FunctionGraph {
        use crate::model::{OpKind, ValueType};
        let mut callee = FunctionGraph::new("store_profilefunc");
        let entry = callee.startblock;
        let p0 = callee.alloc_value_var_with_type(ConcreteType::GcRef);
        let p1 = callee.alloc_value_var_with_type(ConcreteType::Signed);
        let p2 = callee.alloc_value_var_with_type(ConcreteType::GcRef);
        callee.push_inputarg_var(entry, p0.clone());
        callee.push_inputarg_var(entry, p1.clone());
        callee.push_inputarg_var(entry, p2.clone());
        callee.push_op_with_result_var(entry, OpKind::input("self", ValueType::Ref(None)), p0);
        callee.push_op_with_result_var(
            entry,
            OpKind::Input {
                name: "func".into(),
                ty: ValueType::Int,
                class_root: class_root.map(str::to_string),
                param: None,
            },
            p1.clone(),
        );
        callee.push_op_with_result_var(entry, OpKind::input("w_arg", ValueType::Ref(None)), p2);
        if stamp {
            crate::front::mir::stamp_fn_ptr_spelling(
                &p1,
                "fn(i64) -> i64",
                crate::ErrorCarrierSpec::default(),
            );
        }
        callee.set_return(entry, None);
        callee
    }

    fn caller_none_in_slot1() -> (
        FunctionGraph,
        crate::flowspace::model::Variable,
        crate::flowspace::model::Variable,
    ) {
        use crate::model::{CallTarget, LinkArg, OpKind, ValueType};
        let mut graph = FunctionGraph::new("trace_clear");
        let entry = graph.startblock;
        let a0 = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        let none = none_repr_var(&mut graph);
        let a2 = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        graph.push_inputarg_var(entry, a0.clone());
        graph.push_inputarg_var(entry, none.clone());
        graph.push_inputarg_var(entry, a2.clone());
        let _ = graph.push_op_var(
            entry,
            OpKind::Call {
                target: CallTarget::function_path(["store_profilefunc"]),
                args: vec![
                    LinkArg::Value(a0.clone()),
                    LinkArg::Value(none),
                    LinkArg::Value(a2.clone()),
                ],
                result_ty: ValueType::Void,
            },
            false,
        );
        graph.set_return(entry, None);
        (graph, a0, a2)
    }

    fn assert_slot1_is_zero_word(
        graph: &FunctionGraph,
        neighbor0: &crate::flowspace::model::Variable,
        neighbor2: &crate::flowspace::model::Variable,
        expect_fn_ptr_stamp: bool,
    ) {
        use crate::model::OpKind;
        let ops = &graph.block(graph.startblock).operations;
        let Some(OpKind::Call { args, .. }) = ops
            .iter()
            .map(|op| &op.kind)
            .find(|k| matches!(k, OpKind::Call { .. }))
        else {
            panic!("direct Call survives");
        };
        assert_eq!(args[0].as_variable(), Some(neighbor0));
        assert_eq!(args[2].as_variable(), Some(neighbor2));
        let Some(stored) = args[1].as_variable() else {
            panic!("slot 1 is a Value after convert_none_operands");
        };
        assert!(
            ops.iter()
                .any(|op| matches!(op.kind, OpKind::ConstInt(0))
                    && op.result.as_ref() == Some(stored)),
            "fn-ptr formal converts None to ConstInt(0)"
        );
        let stamped = stored
            .concretetype()
            .as_ref()
            .is_some_and(FunctionGraph::lltype_is_fn_ptr);
        assert_eq!(
            stamped, expect_fn_ptr_stamp,
            "stamp preserved when available"
        );
    }

    #[test]
    fn convert_none_operands_fn_ptr_formal_is_a_zero_word() {
        use crate::parse::CallPath;

        struct RestoreFamily;
        impl Drop for RestoreFamily {
            fn drop(&mut self) {
                crate::profilefunc_family::register_profilefunc_family(Vec::new(), Vec::new());
            }
        }
        let _restore = RestoreFamily;
        crate::profilefunc_family::register_profilefunc_family(
            vec!["hook_a".into()],
            vec!["Option<fn(i64) -> i64>".into(), "fn(i64) -> i64".into()],
        );

        let mut cc = crate::codewriter::call::CallControl::new();
        cc.register_function_graph(
            CallPath::from_segments(["store_profilefunc"]),
            store_profilefunc_callee(true, None),
        );
        let (mut graph, a0, a2) = caller_none_in_slot1();
        super::convert_none_operands(&mut graph, &cc);
        assert_slot1_is_zero_word(&graph, &a0, &a2, true);

        let mut cc = crate::codewriter::call::CallControl::new();
        cc.register_function_graph(
            CallPath::from_segments(["store_profilefunc"]),
            store_profilefunc_callee(false, Some("option::Option<fn(i64) -> i64>")),
        );
        let (mut graph, a0, a2) = caller_none_in_slot1();
        super::convert_none_operands(&mut graph, &cc);
        assert_slot1_is_zero_word(&graph, &a0, &a2, false);
    }

    #[test]
    #[should_panic(expected = "TyperError: convert_const(None)")]
    fn none_repr_into_a_numeric_direct_call_formal_is_refused() {
        use crate::parse::CallPath;
        let mut cc = crate::codewriter::call::CallControl::new();
        cc.register_function_graph(
            CallPath::from_segments(["store_profilefunc"]),
            store_profilefunc_callee(false, None),
        );
        let (mut graph, _, _) = caller_none_in_slot1();
        super::convert_none_operands(&mut graph, &cc);
    }

    /// A caller passing a `NoneRepr` value to `callee(x)`, whose one
    /// parameter is an `Int` word annotated `annotation` with the committed
    /// lowleveltype `formal`.
    fn none_call_into(
        annotation: Option<crate::annotator::model::SomeValue>,
        formal: Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType>,
    ) -> FunctionGraph {
        let mut callee = FunctionGraph::new("callee");
        let entry = callee.startblock;
        let p = callee.alloc_value_var();
        *p.annotation.borrow_mut() = annotation.map(Rc::new);
        if formal.is_some() {
            p.set_concretetype(formal);
        }
        callee.push_inputarg_var(entry, p.clone());
        callee.push_op_with_result_var(entry, OpKind::input("x", crate::model::ValueType::Int), p);
        callee.set_return(entry, None);
        let mut cc = crate::codewriter::call::CallControl::new();
        cc.register_function_graph(crate::parse::CallPath::from_segments(["callee"]), callee);

        let mut graph = FunctionGraph::new("none_call");
        let entry = graph.startblock;
        let x = none_repr_var(&mut graph);
        graph.push_inputarg_var(entry, x.clone());
        let _ = graph.push_op_var(
            entry,
            OpKind::Call {
                target: crate::model::CallTarget::function_path(["callee"]),
                args: vec![crate::model::LinkArg::Value(x)],
                result_ty: crate::model::ValueType::Void,
            },
            false,
        );
        graph.set_return(entry, None);
        super::convert_none_operands(&mut graph, &cc);
        graph
    }

    /// Whether `graph`'s call passes a `ConstInt(0)` word.
    fn passes_a_null_word(graph: &FunctionGraph) -> bool {
        let ops = &graph.block(graph.startblock).operations;
        let Some(OpKind::Call { args, .. }) = ops
            .iter()
            .map(|op| &op.kind)
            .find(|k| matches!(k, OpKind::Call { .. }))
        else {
            panic!("Call survives");
        };
        let crate::model::LinkArg::Value(passed) = &args[0] else {
            panic!("variable argument");
        };
        ops.iter()
            .any(|op| matches!(op.kind, OpKind::ConstInt(0)) && op.result.as_ref() == Some(passed))
    }

    #[test]
    fn none_repr_call_into_a_function_pointer_parameter_is_a_null_word() {
        // `rpbc.py FunctionsPBCRepr.convert_const(None)`: the parameter's
        // `SomePBC` annotation names a function-pointer repr.
        assert!(passes_a_null_word(&none_call_into(
            Some(crate::annotator::model::s_none()),
            None
        )));
    }

    #[test]
    #[should_panic(expected = "TyperError: convert_const(None)")]
    fn none_repr_call_into_an_unannotated_pointer_parameter_is_refused() {
        // A `Ptr` lowleveltype is shared by a raw instance and a `PtrRepr`,
        // whose `convert_const` (`rptr.py`, `rmodel.py Repr.convert_const`)
        // raises for `None`; only an annotation names the repr.
        use crate::translator::rtyper::lltypesystem::lltype::{
            LowLevelType, Ptr, PtrTarget, Struct,
        };
        let raw = LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Struct(Struct::new("Raw", vec![("a".into(), LowLevelType::Signed)])),
        }));
        none_call_into(None, Some(raw));
    }

    #[test]
    #[should_panic(expected = "TyperError: convert_const(None)")]
    fn none_repr_call_into_an_unannotated_int_parameter_is_refused() {
        // `Int` is also the `Signed` number; neither an annotation nor a
        // lowleveltype names a repr whose `convert_const` takes `None`.
        none_call_into(None, None);
    }

    #[test]
    #[should_panic(expected = "TyperError: convert_const(None)")]
    fn none_repr_call_into_an_integer_parameter_is_refused() {
        // `rint.py IntegerRepr.convert_const` raises for `None`; the callee
        // parameter's `SomeInteger` annotation names that repr although its
        // type is the same `Int` word as a function pointer.
        none_call_into(
            Some(crate::annotator::model::SomeValue::Integer(
                crate::annotator::model::SomeInteger::new(false, false),
            )),
            None,
        );
    }

    /// A caller passing `None` to a `Char` formal annotated as the
    /// `SomePBC` function set `{f, g}`, nullable when `can_be_none`.
    fn none_call_into_a_small_function_set(can_be_none: bool) -> FunctionGraph {
        use crate::annotator::description::{DescEntry, FunctionDesc};
        use crate::flowspace::argument::Signature;
        use std::cell::RefCell;
        let bk = Rc::new(Bookkeeper::new());
        let desc = |name: &str| {
            DescEntry::function(Rc::new(RefCell::new(FunctionDesc::new(
                bk.clone(),
                None,
                name,
                Signature::new(vec![], None, None),
                None,
                None,
            ))))
        };
        let funcset = crate::annotator::model::SomeValue::PBC(
            crate::annotator::model::SomePBC::new(vec![desc("f"), desc("g")], can_be_none),
        );
        none_call_into(
            Some(funcset),
            Some(crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Char),
        )
    }

    #[test]
    fn none_repr_call_into_a_small_function_set_parameter_is_a_null_word() {
        // `rpbc.py SmallFunctionSetPBCRepr.convert_const(None)` is `chr(0)`:
        // the formal's lowleveltype is `Char`, its annotation a nullable
        // `SomePBC`, whose slot 0 is `None`.
        assert!(passes_a_null_word(&none_call_into_a_small_function_set(
            true
        )));
    }

    #[test]
    #[should_panic(expected = "TyperError: convert_const(None)")]
    fn none_repr_call_into_a_non_nullable_small_function_set_is_refused() {
        // Without `can_be_None` slot 0 is a real function, and
        // `SmallFunctionSetPBCRepr.convert_const` asserts
        // `self.descriptions[0] is None`.
        none_call_into_a_small_function_set(false);
    }

    /// A caller passing `None` to an `Address` formal annotated `annotation`.
    fn none_call_into_an_address(
        annotation: Option<crate::annotator::model::SomeValue>,
    ) -> FunctionGraph {
        none_call_into(
            annotation,
            Some(crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Address),
        )
    }

    #[test]
    fn none_repr_call_into_an_unrelated_frozen_pbc_set_parameter_is_a_null_word() {
        // `rpbc.py MultipleFrozenPBCReprBase.convert_const(None)` is
        // `null_instance()`; `MultipleUnrelatedFrozenPBCRepr` spells the set
        // `{a, b}` as an `llmemory.Address`.
        use crate::annotator::description::{DescEntry, FrozenDesc};
        use crate::flowspace::model::HostObject;
        use std::cell::RefCell;
        let bk = Rc::new(Bookkeeper::new());
        let desc = |name: &str| {
            DescEntry::Frozen(Rc::new(RefCell::new(
                FrozenDesc::new(bk.clone(), HostObject::new_module(name)).unwrap(),
            )))
        };
        let frozen_set = crate::annotator::model::SomeValue::PBC(
            crate::annotator::model::SomePBC::new(vec![desc("a"), desc("b")], true),
        );
        assert!(passes_a_null_word(&none_call_into_an_address(Some(
            frozen_set
        ))));
    }

    #[test]
    #[should_panic(expected = "TyperError: convert_const(None)")]
    fn none_repr_call_into_an_unannotated_address_parameter_is_refused() {
        // Only a `SomePBC` annotation names `MultipleUnrelatedFrozenPBCRepr`;
        // an `Address` alone is `llmemory.Address`'s own repr.
        none_call_into_an_address(None);
    }

    #[test]
    #[should_panic(expected = "TyperError: convert_const(None)")]
    fn none_repr_call_into_a_char_parameter_is_refused() {
        // `rstr.py BaseCharReprMixin.convert_const` raises for `None`: a
        // character repr is not one whose `convert_const` takes `None`.
        none_call_into(
            Some(crate::annotator::model::SomeValue::Char(
                crate::annotator::model::SomeChar::new(false),
            )),
            None,
        );
    }

    #[test]
    #[should_panic(expected = "TyperError: convert_const(None)")]
    fn none_repr_store_into_a_float_field_is_refused() {
        // `rfloat.py FloatRepr.convert_const` raises for `None`.
        let mut graph = FunctionGraph::new("none_float_store");
        let entry = graph.startblock;
        let base = graph.alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
        graph.push_inputarg_var(entry, base.clone());
        let x = none_repr_var(&mut graph);
        graph.push_inputarg_var(entry, x.clone());
        let _ = graph.push_op_var(
            entry,
            OpKind::FieldWrite {
                base,
                field: crate::model::FieldDescriptor::new("ratio", Some("Owner".to_string())),
                value: crate::model::LinkArg::Value(x),
                ty: crate::model::ValueType::Float,
            },
            false,
        );
        graph.set_return(entry, None);
        super::convert_none_operands(&mut graph, &crate::codewriter::call::CallControl::new());
    }

    #[test]
    fn skip_arm_tdc_then_resolve_cuts_dead_switch_arm_before_resolve() {
        // Constant-true boolean switch: the False arm returns Void None
        // (`set_return(_, None)`). `convert_link` would
        // `inputconst(signed_repr, None)` if that link still existed
        // (`legacy_resolve.rs convert_link_mixed_int_value_and_void_none_return`).
        // `rtyper.py specialize` cuts it in `transform_dead_code` first.
        let bk = Rc::new(Bookkeeper::new());
        let mut graph = FunctionGraph::new("skip_arm_tdc_order");
        let entry = graph.startblock;
        let int_arm = graph.create_block();
        let void_arm = graph.create_block();
        let sw = graph
            .push_op_var(entry, OpKind::ConstBool(true), true)
            .unwrap();
        graph.block_mut(entry).exitswitch = Some(ExitSwitch::Value(sw));
        let false_link =
            Link::from_variables(&graph, vec![], void_arm, Some(ExitCase::Bool(false)))
                .with_llexitcase_from_exitcase();
        let true_link = Link::from_variables(&graph, vec![], int_arm, Some(ExitCase::Bool(true)))
            .with_llexitcase_from_exitcase();
        graph.closeblock(entry, vec![false_link, true_link]);
        let v = graph
            .push_op_var(int_arm, OpKind::ConstInt(1), true)
            .unwrap();
        graph.set_return(int_arm, Some(v));
        graph.set_return(void_arm, None);

        let mut followed = annotate_with_bookkeeper(&graph, Some(&bk));
        skip_arm_tdc_then_resolve(&mut graph, &mut followed, &bk, &HashSet::new());

        assert_eq!(
            graph.block(entry).exits.len(),
            1,
            "unfollowed False arm is cut before resolve"
        );
        assert_eq!(graph.block(entry).exits[0].target, int_arm);
        assert!(
            graph.block(void_arm).dead || graph.block(void_arm).exits.is_empty(),
            "dead Void-None arm is not converted"
        );
        assert_eq!(
            FunctionGraph::concretetype_of(&graph.block(graph.returnblock).inputargs[0]),
            ConcreteType::Signed
        );
    }
}

#[cfg(test)]
mod opname_spine_prejit_tests {
    use super::{prejit_backend_optimizations, prejit_remove_obvious_noops};
    use crate::annotator::annrpython::RPythonAnnotator;
    use crate::codewriter::call::CallControl;
    use crate::codewriter::codewriter::CodeWriter;
    use crate::codewriter::jtransform::GraphTransformConfig;
    use crate::codewriter::jtransform_opname::{callpath_from_func_name, lower_graph_with_callees};
    use crate::codewriter::strfind::{register_lowlevel_helper_callees, specialized_helper_leaf};
    use crate::flatten::{FlatOp, SSARepr};
    use crate::flowspace::model::{
        Block, BlockRefExt, ConstValue, Constant, FunctionGraph, Hlvalue, Link, SpaceOperation,
        Variable, c_last_exception,
    };
    use crate::model::{CallTarget, ExitSwitch, OpKind};
    use crate::parse::CallPath;
    use crate::test_support::rtyping::initialized_rtyper;
    use crate::translator::rtyper::lltypesystem::lltype::{
        _ptr, _ptr_obj, FuncType, GCREF, LowLevelType, Ptr, PtrObj, PtrTarget, functionptr,
        functionptr_for_graph_with_type,
    };
    use crate::translator::rtyper::lltypesystem::rbuilder::{
        STRINGBUILDERPTR, STRINGPIECE, STRINGPIECEPTR, build_ll_append_char_helper_graph,
        build_ll_grow_by_helper_graph,
    };
    use crate::translator::rtyper::lltypesystem::rstr::{
        STRPTR, build_ll_mallocstr_helper_graph, build_ll_strconcat_helper_graph,
        direct_call_funcobjs,
    };
    use crate::translator::rtyper::rclass::{CLASSTYPE, OBJECTPTR};
    use crate::translator::rtyper::rlist::{
        build_ll_fixed_length_helper_graph, items_array_ptr_lltype,
    };
    use crate::translator::rtyper::rmodel::{gc_flavor_const, lowlevel_type_const};
    use crate::translator::rtyper::rtuple::TUPLE_TYPE;
    use crate::translator::rtyper::rtyper::{
        RPythonTyper, constant_with_lltype, functionptr_const, variable_with_lltype,
    };
    use crate::translator::translator::TranslationContext;
    use majit_ir::descr::{ExtraEffect, OopSpecIndex};
    use std::rc::Rc;

    fn marked_int_graph(name: &str, marked: bool) -> crate::flowspace::model::GraphRef {
        let x = variable_with_lltype("x", LowLevelType::Signed);
        let start = Block::shared(vec![Hlvalue::Variable(x.clone())]);
        let result = variable_with_lltype("return_value", LowLevelType::Signed);
        let mut graph =
            FunctionGraph::with_return_var(name, start.clone(), Hlvalue::Variable(result));
        let mut func =
            crate::flowspace::model::GraphFunc::new(name, Constant::new(ConstValue::None));
        if marked {
            func._always_inline_ = crate::flowspace::model::AlwaysInline::True;
        }
        graph.func = Some(func);
        close_return(&start, &graph, x);
        Rc::new(std::cell::RefCell::new(graph))
    }

    fn replace_int_body_with_calls(
        graph: &crate::flowspace::model::GraphRef,
        callees: &[crate::flowspace::model::GraphRef],
    ) {
        let graph = graph.borrow();
        let start = graph.startblock.clone();
        let mut value = start.borrow().inputargs[0].clone();
        let mut ops = Vec::new();
        for callee in callees {
            let funcptr = functionptr_for_graph_with_type(
                callee,
                FuncType {
                    args: vec![LowLevelType::Signed],
                    result: LowLevelType::Signed,
                    _id: Default::default(),
                },
            );
            let result = variable_with_lltype("call_result", LowLevelType::Signed);
            ops.push(SpaceOperation::new(
                "direct_call",
                vec![
                    constant_with_lltype(ConstValue::LLPtr(Box::new(funcptr)), LowLevelType::Void),
                    value,
                ],
                Hlvalue::Variable(result.clone()),
            ));
            value = Hlvalue::Variable(result);
        }
        start.borrow_mut().operations = ops;
        start.recloseblock(vec![
            Link::new(vec![value], Some(graph.returnblock.clone()), None).into_ref(),
        ]);
    }

    /// `count` additions of 1, then the calls the graph already has.
    fn prepend_int_adds(graph: &crate::flowspace::model::GraphRef, count: usize) {
        let start = graph.borrow().startblock.clone();
        let mut last = start.borrow().inputargs[0].clone();
        let mut prefix = Vec::new();
        for _ in 0..count {
            let result = variable_with_lltype("sum", LowLevelType::Signed);
            prefix.push(SpaceOperation::new(
                "int_add",
                vec![
                    last,
                    constant_with_lltype(ConstValue::Int(1), LowLevelType::Signed),
                ],
                Hlvalue::Variable(result.clone()),
            ));
            last = Hlvalue::Variable(result);
        }
        // The first call reads the sum, so none of the additions is dead.
        start.borrow_mut().operations[0].args[1] = last;
        start.borrow_mut().operations.splice(0..0, prefix);
    }

    /// Annotator whose translator has an rtyper with exception data.
    /// `remove_asserts` (`removeassert.py`) reads `translator.rtyper()`,
    /// `translator.annotator()` and `rtyper.exceptiondata()`.
    fn prejit_ann() -> Rc<RPythonAnnotator> {
        let ann = RPythonAnnotator::new(None, None, None, false);
        crate::annotator::exception::standard_exception_classdefs(&ann.bookkeeper)
            .expect("standard exceptions");
        crate::translator::rtyper::normalizecalls::assign_inheritance_ids(&ann);
        let translator = Rc::clone(&ann.translator);
        translator.set_annotator(Rc::downgrade(&ann));
        translator
            .buildrtyper()
            .finish_exceptiondata()
            .expect("finish_exceptiondata");
        ann
    }

    /// `prejit_backend_optimizations` over `graphs`; the optimized copy of the last.
    fn prejit_last(
        graphs: &[&crate::flowspace::model::GraphRef],
        ann: &RPythonAnnotator,
    ) -> Result<crate::flowspace::model::GraphRef, crate::translator::tool::taskengine::TaskError>
    {
        let copies: Vec<_> = graphs
            .iter()
            .map(|&graph| {
                let copy = crate::flowspace::model::copygraph(
                    &graph.borrow(),
                    false,
                    &std::collections::HashMap::new(),
                    false,
                );
                (graph.clone(), Rc::new(std::cell::RefCell::new(copy)))
            })
            .collect();
        prejit_backend_optimizations(&copies, &[], ann.translator.clone())?;
        Ok(copies.last().unwrap().1.clone())
    }

    fn clone_first_direct_call_funcptr(
        graph: &crate::flowspace::model::GraphRef,
    ) -> crate::translator::rtyper::lltypesystem::lltype::_ptr {
        let g = graph.borrow();
        for block in g.iterblocks() {
            for op in &block.borrow().operations {
                if op.opname == "direct_call"
                    && let Some(Hlvalue::Constant(c)) = op.args.first()
                    && let ConstValue::LLPtr(ptr) = &c.value
                {
                    return (**ptr).clone();
                }
            }
        }
        panic!("no direct_call function pointer");
    }

    fn funcptr_graph_id(ptr: &_ptr) -> Option<usize> {
        match &ptr._obj0 {
            PtrObj::Strong(_ptr_obj::Func(func)) => func.graph,
            other => panic!("expected Func, got {other:?}"),
        }
    }

    fn called_graphs(
        graph: &crate::flowspace::model::GraphRef,
        ann: &RPythonAnnotator,
    ) -> Vec<crate::flowspace::model::GraphRef> {
        crate::translator::backendopt::inline::iter_callsites(
            graph,
            crate::translator::backendopt::inline::CalleeMatcher::Any,
            &ann.translator,
        )
        .into_iter()
        .map(|site| site.graph.unwrap())
        .collect()
    }

    #[test]
    fn prejit_inlines_nested_members_and_leaves_shared_graphs_alone() {
        let ann = prejit_ann();
        let leaf = marked_int_graph("marked_leaf", true);
        let wrapper = marked_int_graph("marked_wrapper", true);
        let outside = marked_int_graph("outside", false);
        let caller = marked_int_graph("caller", false);
        // Marked, so its weight is zero whatever its size.
        replace_int_body_with_calls(&wrapper, &[leaf.clone(), outside.clone()]);
        prepend_int_adds(&wrapper, 80);
        replace_int_body_with_calls(&caller, std::slice::from_ref(&wrapper));
        let original = graph_opnames(&wrapper.borrow());
        let copy = prejit_last(&[&leaf, &wrapper, &caller], &ann).unwrap();
        assert_eq!(graph_opnames(&wrapper.borrow()), original);
        assert_eq!(graph_opnames(&caller.borrow()), ["direct_call"]);
        // `inlinable_static_callers`: only a member of the set is inlined.
        let calls = called_graphs(&copy, &ann);
        assert_eq!(calls.len(), 1);
        assert!(Rc::ptr_eq(&calls[0], &outside));
    }

    #[test]
    fn prejit_inlines_below_the_threshold_and_names_shared_graphs_after() {
        let ann = prejit_ann();
        let blocked = marked_int_graph("blocked", true);
        blocked.borrow_mut().func.as_mut().unwrap()._dont_inline_ = true;
        let builtin = marked_int_graph("builtin", true);
        builtin.borrow_mut().func.as_mut().unwrap().oopspec = Some("int.py_div(x, y)".into());
        let tiny = marked_int_graph("tiny", false);
        let outside = marked_int_graph("outside", false);
        let large = marked_int_graph("large", false);
        replace_int_body_with_calls(&large, std::slice::from_ref(&outside));
        prepend_int_adds(&large, 80);
        let caller = marked_int_graph("caller", false);
        replace_int_body_with_calls(&caller, &[blocked.clone(), tiny.clone(), large.clone()]);
        let copy = prejit_last(&[&blocked, &tiny, &large, &caller], &ann).unwrap();
        let calls = called_graphs(&copy, &ann);
        assert_eq!(calls.len(), 2);
        assert!(Rc::ptr_eq(&calls[0], &blocked));
        assert!(Rc::ptr_eq(&calls[1], &large));
    }

    #[test]
    fn prejit_retarget_does_not_mutate_cloned_functionptr() {
        use crate::flowspace::model::GraphKey;

        let ann = prejit_ann();
        let tiny = marked_int_graph("tiny", false);
        let caller = marked_int_graph("caller", false);
        replace_int_body_with_calls(&caller, std::slice::from_ref(&tiny));
        let copies: Vec<_> = [&tiny, &caller]
            .iter()
            .map(|&graph| {
                let copy = crate::flowspace::model::copygraph(
                    &graph.borrow(),
                    false,
                    &std::collections::HashMap::new(),
                    false,
                );
                (graph.clone(), Rc::new(std::cell::RefCell::new(copy)))
            })
            .collect();
        let cloned = clone_first_direct_call_funcptr(&copies[1].1);
        let original_id = GraphKey::of(&tiny).as_usize();
        prejit_backend_optimizations(&copies, &[], ann.translator.clone()).unwrap();
        assert_eq!(funcptr_graph_id(&cloned), Some(original_id));
    }

    #[test]
    fn prejit_recursive_marked_graphs_remain_calls() {
        use crate::flowspace::model::AlwaysInline;
        for mutual in [false, true] {
            for mark in [AlwaysInline::Try, AlwaysInline::True] {
                let ann = prejit_ann();
                let a = marked_int_graph("a", true);
                let b = marked_int_graph("b", true);
                for graph in [&a, &b] {
                    graph.borrow_mut().func.as_mut().unwrap()._always_inline_ = mark;
                }
                let caller = marked_int_graph("caller", false);
                replace_int_body_with_calls(&a, &[if mutual { b.clone() } else { a.clone() }]);
                replace_int_body_with_calls(&b, std::slice::from_ref(&a));
                replace_int_body_with_calls(&caller, std::slice::from_ref(&a));
                let result = prejit_last(&[&a, &b, &caller], &ann);
                match mark {
                    AlwaysInline::True => {
                        let err = result.unwrap_err();
                        assert!(err.message.starts_with("CannotInline"), "{}", err.message);
                        assert!(
                            err.message.contains("_always_inline_=True"),
                            "{}",
                            err.message
                        );
                    }
                    _ => assert_eq!(graph_opnames(&result.unwrap().borrow()), ["direct_call"]),
                }
            }
        }
    }

    /// The caller's call is guarded by `c_last_exception`; its exception exit
    /// raises the caught pair again, or returns when `handled`.
    fn guard_call(graph: &crate::flowspace::model::GraphRef, handled: bool) {
        let g = graph.borrow();
        let start = g.startblock.clone();
        let normal = start.borrow().exits[0].clone();
        let etype = Variable::named("etype");
        let evalue = Variable::named("evalue");
        let (args, target) = if handled {
            (
                vec![constant_with_lltype(
                    ConstValue::Int(0),
                    LowLevelType::Signed,
                )],
                g.returnblock.clone(),
            )
        } else {
            (
                vec![
                    Hlvalue::Variable(etype.clone()),
                    Hlvalue::Variable(evalue.clone()),
                ],
                g.exceptblock.clone(),
            )
        };
        let mut link = Link::new(
            args,
            Some(target),
            Some(Hlvalue::Constant(Constant::new(ConstValue::builtin(
                "Exception",
            )))),
        );
        link.last_exception = Some(Hlvalue::Variable(etype));
        link.last_exc_value = Some(Hlvalue::Variable(evalue));
        start.borrow_mut().exitswitch = Some(Hlvalue::Constant(c_last_exception()));
        start.recloseblock(vec![normal, link.into_ref()]);
    }

    #[test]
    fn prejit_keeps_a_handled_call_only_of_a_graph_that_raises() {
        for (handled, raises) in [(false, false), (true, false), (true, true)] {
            let ann = prejit_ann();
            let outside = marked_int_graph("outside", false);
            let callee = marked_int_graph("callee", false);
            replace_int_body_with_calls(&callee, std::slice::from_ref(&outside));
            if raises {
                let start = callee.borrow().startblock.clone();
                let x = start.borrow().inputargs[0].clone();
                let sum = Hlvalue::Variable(variable_with_lltype("sum", LowLevelType::Signed));
                let mut start = start.borrow_mut();
                start.operations[0].args[1] = sum.clone();
                start.operations.insert(
                    0,
                    SpaceOperation::new("int_add_ovf", vec![x.clone(), x], sum),
                );
            }
            let caller = marked_int_graph("caller", false);
            replace_int_body_with_calls(&caller, std::slice::from_ref(&callee));
            guard_call(&caller, handled);
            let copy = prejit_last(&[&callee, &caller], &ann).unwrap();
            let calls = called_graphs(&copy, &ann);
            assert_eq!(calls.len(), 1);
            assert!(
                Rc::ptr_eq(&calls[0], if raises { &callee } else { &outside }),
                "handled {handled}, raises {raises}"
            );
        }
    }

    fn graph_opnames(graph: &FunctionGraph) -> Vec<String> {
        graph
            .iterblocks()
            .into_iter()
            .flat_map(|block| {
                block
                    .borrow()
                    .operations
                    .iter()
                    .map(|op| op.opname.clone())
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    fn has_getfield_named(graph: &FunctionGraph, field: &str) -> bool {
        graph.iterblocks().into_iter().any(|block| {
            block.borrow().operations.iter().any(|op| {
                op.opname == "getfield"
                    && op.args.get(1).is_some_and(|arg| match arg {
                        Hlvalue::Constant(c) => c.value.as_byte_str() == Some(field.as_bytes()),
                        _ => false,
                    })
            })
        })
    }

    fn field_name_const(name: &str) -> Hlvalue {
        constant_with_lltype(ConstValue::byte_str(name), LowLevelType::Void)
    }

    fn method_fnptr_type() -> LowLevelType {
        LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Func(FuncType {
                args: vec![OBJECTPTR.clone()],
                result: LowLevelType::Signed,
                _id: Default::default(),
            }),
        }))
    }

    fn close_return(
        start: &crate::flowspace::model::BlockRef,
        graph: &FunctionGraph,
        value: Variable,
    ) {
        start.closeblock(vec![
            Link::new(
                vec![Hlvalue::Variable(value)],
                Some(graph.returnblock.clone()),
                None,
            )
            .into_ref(),
        ]);
    }

    /// `MethodsPBCRepr.redispatch_call` for a single-function family:
    /// `getfield(v, typeptr)` → `cast_pointer` → Void `getfield(cls_m)`
    /// → unused, plus `direct_call(c_fn, v)`.
    fn dead_method_class_lookup_graph() -> FunctionGraph {
        let v = variable_with_lltype("v", OBJECTPTR.clone());
        let cls = variable_with_lltype("cls", CLASSTYPE.clone());
        let vtable = variable_with_lltype("vtable", CLASSTYPE.clone());
        let v_func = variable_with_lltype("v_func", LowLevelType::Void);
        let result = variable_with_lltype("result", LowLevelType::Signed);
        let start = Block::shared(vec![Hlvalue::Variable(v.clone())]);
        let graph = FunctionGraph::with_return_var(
            "w_bytearray_len",
            start.clone(),
            Hlvalue::Variable(result.clone()),
        );
        let ft = FuncType {
            args: vec![OBJECTPTR.clone()],
            result: LowLevelType::Signed,
            _id: Default::default(),
        };
        let funcptr = functionptr(ft, "c_fn", None, Some("c_fn".to_string()));
        let c_fn = constant_with_lltype(ConstValue::LLPtr(Box::new(funcptr)), LowLevelType::Void);
        start.borrow_mut().operations.extend([
            SpaceOperation::new(
                "getfield",
                vec![Hlvalue::Variable(v.clone()), field_name_const("typeptr")],
                Hlvalue::Variable(cls.clone()),
            ),
            SpaceOperation::new(
                "cast_pointer",
                vec![Hlvalue::Variable(cls)],
                Hlvalue::Variable(vtable.clone()),
            ),
            SpaceOperation::new(
                "getfield",
                vec![Hlvalue::Variable(vtable), field_name_const("cls_m")],
                Hlvalue::Variable(v_func),
            ),
            SpaceOperation::new(
                "direct_call",
                vec![c_fn, Hlvalue::Variable(v)],
                Hlvalue::Variable(result.clone()),
            ),
        ]);
        close_return(&start, &graph, result);
        graph
    }

    /// Same class-lookup chain, but `cls_m` is a live funcptr consumed by
    /// `indirect_call`.
    fn live_method_class_lookup_graph() -> FunctionGraph {
        let v = variable_with_lltype("v", OBJECTPTR.clone());
        let cls = variable_with_lltype("cls", CLASSTYPE.clone());
        let vtable = variable_with_lltype("vtable", CLASSTYPE.clone());
        let v_func = variable_with_lltype("v_func", method_fnptr_type());
        let result = variable_with_lltype("result", LowLevelType::Signed);
        let start = Block::shared(vec![Hlvalue::Variable(v.clone())]);
        let graph = FunctionGraph::with_return_var(
            "method_indirect",
            start.clone(),
            Hlvalue::Variable(result.clone()),
        );
        start.borrow_mut().operations.extend([
            SpaceOperation::new(
                "getfield",
                vec![Hlvalue::Variable(v.clone()), field_name_const("typeptr")],
                Hlvalue::Variable(cls.clone()),
            ),
            SpaceOperation::new(
                "cast_pointer",
                vec![Hlvalue::Variable(cls)],
                Hlvalue::Variable(vtable.clone()),
            ),
            SpaceOperation::new(
                "getfield",
                vec![Hlvalue::Variable(vtable), field_name_const("cls_m")],
                Hlvalue::Variable(v_func.clone()),
            ),
            SpaceOperation::new(
                "indirect_call",
                vec![
                    Hlvalue::Variable(v_func),
                    Hlvalue::Variable(v),
                    Hlvalue::Constant(Constant::new(ConstValue::None)),
                ],
                Hlvalue::Variable(result.clone()),
            ),
        ]);
        close_return(&start, &graph, result);
        graph
    }

    #[test]
    fn opname_spine_drops_dead_method_class_lookup() {
        let graph = dead_method_class_lookup_graph();
        let translator = TranslationContext::new();
        prejit_remove_obvious_noops(&graph, &translator);
        let opnames = graph_opnames(&graph);
        assert!(
            !opnames
                .iter()
                .any(|name| name == "getfield" || name == "cast_pointer"),
            "dead typeptr/cls_m lookup must drop; ops={opnames:?}"
        );
        assert_eq!(opnames, vec!["direct_call"]);

        let lowered = crate::codewriter::jtransform_opname::lower_graph(&graph);
        let saw_guard = lowered.blocks.iter().any(|block| {
            block
                .operations
                .iter()
                .any(|op| matches!(op.kind, OpKind::GuardClass { .. }))
        });
        assert!(!saw_guard, "lowered graph must not emit guard_class");

        let path = CallPath::from_segments(["w_bytearray_len"]);
        let mut callcontrol = CallControl::new();
        let jitcode = callcontrol.register_opname_helper_graph(path, graph);
        let mut codewriter = CodeWriter::new();
        codewriter.debug = false;
        codewriter.drain_pending_graphs(&mut callcontrol, &GraphTransformConfig::default());
        let dump = jitcode.dump();
        assert!(
            !dump.contains("guard_class"),
            "assembled jitcode must not contain guard_class; dump:\n{dump}"
        );
    }

    #[test]
    fn opname_spine_keeps_class_lookup_feeding_indirect_call() {
        let graph = live_method_class_lookup_graph();
        let translator = TranslationContext::new();
        prejit_remove_obvious_noops(&graph, &translator);
        assert!(
            has_getfield_named(&graph, "typeptr"),
            "typeptr getfield feeding indirect_call must survive; ops={:?}",
            graph_opnames(&graph)
        );
    }

    /// Spine B `direct_call` of `ll_fixed_length` is `arraylen_gc`, not a
    /// leftover `residual_call` (`do_fixed_list_len`, `jtransform.py`).
    #[test]
    fn opname_spine_direct_call_to_fixed_list_length_helper_is_arraylen() {
        let helper = build_ll_fixed_length_helper_graph(
            "ll_fixed_length",
            items_array_ptr_lltype(&LowLevelType::Signed),
        )
        .expect("build_ll_fixed_length_helper_graph");
        let ft = FuncType {
            args: vec![items_array_ptr_lltype(&LowLevelType::Signed)],
            result: LowLevelType::Signed,
            _id: Default::default(),
        };
        let funcptr = functionptr_for_graph_with_type(&helper.graph, ft);
        let l = variable_with_lltype("l", items_array_ptr_lltype(&LowLevelType::Signed));
        let result = variable_with_lltype("result", LowLevelType::Signed);
        let start = Block::shared(vec![Hlvalue::Variable(l.clone())]);
        let graph = FunctionGraph::with_return_var(
            "caller_fixed_len",
            start.clone(),
            Hlvalue::Variable(result.clone()),
        );
        let c_fn = constant_with_lltype(ConstValue::LLPtr(Box::new(funcptr)), LowLevelType::Void);
        start.borrow_mut().operations.push(SpaceOperation::new(
            "direct_call",
            vec![c_fn, Hlvalue::Variable(l)],
            Hlvalue::Variable(result.clone()),
        ));
        close_return(&start, &graph, result);

        let path = CallPath::from_segments(["caller_fixed_len"]);
        let mut callcontrol = CallControl::new();
        let jitcode = callcontrol.register_opname_helper_graph(path, graph);
        let mut codewriter = CodeWriter::new();
        codewriter.debug = false;
        codewriter.drain_pending_graphs(&mut callcontrol, &GraphTransformConfig::default());
        let dump = jitcode.dump();
        assert!(
            dump.contains("arraylen"),
            "assembled jitcode must contain arraylen; dump:\n{dump}"
        );
        assert!(
            !dump.contains("residual_call"),
            "assembled jitcode must not contain residual_call; dump:\n{dump}"
        );
        let _keep_helper = helper;
    }

    /// Spine B `direct_call` of `ll_strconcat` is a residual call with
    /// `OopSpecIndex::StrConcat` / `ExtraEffect::ElidableOrMemoryError`
    /// (`_handle_stroruni_call`, `jtransform.py`).
    #[test]
    fn opname_spine_direct_call_to_strconcat_helper_is_str_concat_residual() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = RPythonTyper::new(&ann);
        let helper = build_ll_strconcat_helper_graph(&rtyper, "ll_strconcat", STRPTR.clone())
            .expect("build_ll_strconcat_helper_graph");
        let ft = FuncType {
            args: vec![STRPTR.clone(), STRPTR.clone()],
            result: STRPTR.clone(),
            _id: Default::default(),
        };
        let funcptr = functionptr_for_graph_with_type(&helper.graph, ft);
        let s1 = variable_with_lltype("s1", STRPTR.clone());
        let s2 = variable_with_lltype("s2", STRPTR.clone());
        let result = variable_with_lltype("result", STRPTR.clone());
        let start = Block::shared(vec![
            Hlvalue::Variable(s1.clone()),
            Hlvalue::Variable(s2.clone()),
        ]);
        let graph = FunctionGraph::with_return_var(
            "caller_strconcat",
            start.clone(),
            Hlvalue::Variable(result.clone()),
        );
        let c_fn = constant_with_lltype(ConstValue::LLPtr(Box::new(funcptr)), LowLevelType::Void);
        start.borrow_mut().operations.push(SpaceOperation::new(
            "direct_call",
            vec![c_fn, Hlvalue::Variable(s1), Hlvalue::Variable(s2)],
            Hlvalue::Variable(result.clone()),
        ));
        close_return(&start, &graph, result);

        let path = CallPath::from_segments(["caller_strconcat"]);
        let mut callcontrol = CallControl::new();
        let jitcode = callcontrol.register_opname_helper_graph(path, graph);
        let mut codewriter = CodeWriter::new();
        codewriter.debug = false;
        codewriter.drain_pending_graphs(&mut callcontrol, &GraphTransformConfig::default());
        let dump = jitcode.dump();
        assert!(
            dump.contains("residual_call"),
            "assembled jitcode must contain residual_call; dump:\n{dump}"
        );
        let ssarepr = jitcode
            ._ssarepr
            .as_ref()
            .expect("assembled jitcode has _ssarepr")
            .as_any()
            .downcast_ref::<SSARepr>()
            .expect("SSARepr");
        let residuals: Vec<_> = ssarepr
            .insns
            .iter()
            .filter_map(|insn| match insn {
                FlatOp::Op(op) => match &op.kind {
                    OpKind::CallResidual { descriptor, .. } => Some(&descriptor.extra_info),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        assert_eq!(
            residuals.len(),
            1,
            "exactly one residual_call; dump:\n{dump}"
        );
        assert_eq!(residuals[0].oopspecindex, OopSpecIndex::StrConcat);
        assert_eq!(residuals[0].extraeffect, ExtraEffect::ElidableOrMemoryError);
        let _keep_helper = helper;
    }

    #[test]
    fn opname_spine_prejit_removes_same_as() {
        let x = Variable::named("x");
        let y = Variable::named("y");
        let start = Block::shared(vec![Hlvalue::Variable(x.clone())]);
        let graph = FunctionGraph::new("f", start.clone());
        start.borrow_mut().operations.push(SpaceOperation::new(
            "same_as",
            vec![Hlvalue::Variable(x.clone())],
            Hlvalue::Variable(y.clone()),
        ));
        start.closeblock(vec![
            Link::new(
                vec![Hlvalue::Variable(y)],
                Some(graph.returnblock.clone()),
                None,
            )
            .into_ref(),
        ]);
        let translator = TranslationContext::new();
        prejit_remove_obvious_noops(&graph, &translator);
        assert!(
            start.borrow().operations.is_empty(),
            "same_as must be removed"
        );
        let link_arg = start.borrow().exits[0].borrow().args[0]
            .clone()
            .expect("link arg");
        assert_eq!(link_arg, Hlvalue::Variable(x));
    }

    /// A `w_none`-shaped rtyped graph: refs-row `OnceLock<usize>` GCREF
    /// constant, `__cast_instance_intrinsic` as `cast_pointer` onto
    /// `OBJECTPTR`, then return. Spine B must flatten to
    /// `constrefaddr` + `ref_return` with no kind panic
    /// (`assert_rtyped_link_constant_kind` sees ref == ref), the same
    /// opcodes Spine A emits for `w_none`.
    #[test]
    fn singleton_accessor_returns_a_ref_constant_on_the_opname_spine() {
        let addr = 0x1234_5678i64;
        let LowLevelType::Ptr(gcref_t) = GCREF.clone() else {
            panic!("GCREF must be a Ptr lowleveltype");
        };
        let p = _ptr::new_with_solid(*gcref_t, Ok(Some(_ptr_obj::IntCast(addr))), true);
        let gcref_const = constant_with_lltype(ConstValue::LLPtr(Box::new(p)), GCREF.clone());
        let result = variable_with_lltype("w_none", OBJECTPTR.clone());
        let start = Block::shared(vec![]);
        let graph = FunctionGraph::with_return_var(
            "w_none",
            start.clone(),
            Hlvalue::Variable(result.clone()),
        );
        start.borrow_mut().operations.push(SpaceOperation::new(
            "cast_pointer",
            vec![gcref_const],
            Hlvalue::Variable(result.clone()),
        ));
        close_return(&start, &graph, result);

        let path = CallPath::from_segments(["w_none"]);
        let mut callcontrol = CallControl::new();
        let jitcode = callcontrol.register_opname_helper_graph(path, graph);
        let mut codewriter = CodeWriter::new();
        codewriter.debug = false;
        codewriter.drain_pending_graphs(&mut callcontrol, &GraphTransformConfig::default());
        let dump = jitcode.dump();
        assert!(
            dump.contains("constrefaddr"),
            "singleton accessor must emit constrefaddr; dump:\n{dump}"
        );
        assert!(
            dump.contains("ref_return"),
            "singleton accessor must flatten to ref_return of that constant; dump:\n{dump}"
        );
        assert!(
            !dump.contains("int_return"),
            "must not int_return the refs-row word; dump:\n{dump}"
        );
        let ssarepr = jitcode
            ._ssarepr
            .as_ref()
            .expect("assembled jitcode has _ssarepr")
            .as_any()
            .downcast_ref::<SSARepr>()
            .expect("SSARepr");
        let ref_returns: Vec<_> = ssarepr
            .insns
            .iter()
            .filter_map(|insn| match insn {
                FlatOp::RefReturn(_) => Some(()),
                _ => None,
            })
            .collect();
        assert_eq!(
            ref_returns.len(),
            1,
            "exactly one ref_return; dump:\n{dump}"
        );
    }

    /// Spine B `direct_call` of a stringbuilder helper resolves by the
    /// specialized `cachedgraph` leaf (`call.py CallControl.find_all_graphs`
    /// restricted to `rtyper.lowlevel_helper_graphs`).
    #[test]
    fn opname_spine_stringbuilder_helpers_resolve_by_specialized_graph_path() {
        let (ann, rtyper) = initialized_rtyper();

        let helper = rtyper
            .lowlevel_helper_function_with_builder(
                "ll_append_char".to_string(),
                vec![STRINGBUILDERPTR.clone(), LowLevelType::Char],
                LowLevelType::Void,
                move |rtyper, _args, _result| {
                    let malloc = rtyper.lowlevel_helper_function_with_builder(
                        "mallocstr".to_string(),
                        vec![LowLevelType::Signed],
                        STRPTR.clone(),
                        move |_r, _a, _res| {
                            build_ll_mallocstr_helper_graph("mallocstr", STRPTR.clone())
                        },
                    )?;
                    let mallocfn = functionptr_const(rtyper, &malloc)?;
                    let grow_by = rtyper.lowlevel_helper_function_with_builder(
                        "ll_grow_by".to_string(),
                        vec![STRINGBUILDERPTR.clone(), LowLevelType::Signed],
                        LowLevelType::Void,
                        move |_r, _a, _res| {
                            build_ll_grow_by_helper_graph(
                                "ll_grow_by",
                                STRINGBUILDERPTR.clone(),
                                STRINGPIECEPTR.clone(),
                                STRINGPIECE.clone(),
                                STRPTR.clone(),
                                mallocfn,
                            )
                        },
                    )?;
                    let grow_by_fn = functionptr_const(rtyper, &grow_by)?;
                    build_ll_append_char_helper_graph(
                        "ll_append_char",
                        STRINGBUILDERPTR.clone(),
                        LowLevelType::Char,
                        STRPTR.clone(),
                        grow_by_fn,
                    )
                },
            )
            .expect("ll_append_char helper");

        let c_fn = functionptr_const(&rtyper, &helper).expect("ll_append_char funcptr");
        let builder = variable_with_lltype("ll_builder", STRINGBUILDERPTR.clone());
        let ch = variable_with_lltype("ch", LowLevelType::Char);
        let result = variable_with_lltype("result", LowLevelType::Void);
        let start = Block::shared(vec![
            Hlvalue::Variable(builder.clone()),
            Hlvalue::Variable(ch.clone()),
        ]);
        let graph = FunctionGraph::with_return_var(
            "caller_append_char",
            start.clone(),
            Hlvalue::Variable(result.clone()),
        );
        start.borrow_mut().operations.push(SpaceOperation::new(
            "direct_call",
            vec![
                Hlvalue::Constant(c_fn),
                Hlvalue::Variable(builder),
                Hlvalue::Variable(ch),
            ],
            Hlvalue::Variable(result.clone()),
        ));
        close_return(&start, &graph, result);

        let mut cc = CallControl::new();
        register_lowlevel_helper_callees(&mut cc, &rtyper, &graph);

        let funcs = direct_call_funcobjs(&graph);
        assert_eq!(funcs.len(), 1, "caller has one direct_call");
        let expected_leaf = specialized_helper_leaf(
            "ll_append_char",
            &[STRINGBUILDERPTR.clone(), LowLevelType::Char],
        );
        assert_eq!(funcs[0]._name, expected_leaf);
        let path = callpath_from_func_name(&funcs[0]._name);
        assert!(
            cc.has_function_graph(&path),
            "missing {path}; registered {:?}",
            cc.function_graphs().keys()
        );
        if cc.is_candidate(&path) {
            assert!(
                cc.jitcode_handle(&path).is_some(),
                "look-inside helper has a jitcode handle"
            );
        }

        let concat = rtyper
            .lowlevel_helper_function_with_builder(
                "ll_strconcat".to_string(),
                vec![STRPTR.clone(), STRPTR.clone()],
                STRPTR.clone(),
                move |rtyper, _a, _res| {
                    build_ll_strconcat_helper_graph(rtyper, "ll_strconcat", STRPTR.clone())
                },
            )
            .expect("ll_strconcat helper");
        let concat_fn = functionptr_const(&rtyper, &concat).expect("ll_strconcat funcptr");
        let s1 = variable_with_lltype("s1", STRPTR.clone());
        let s2 = variable_with_lltype("s2", STRPTR.clone());
        let concat_result = variable_with_lltype("result", STRPTR.clone());
        let concat_start = Block::shared(vec![
            Hlvalue::Variable(s1.clone()),
            Hlvalue::Variable(s2.clone()),
        ]);
        let concat_caller = FunctionGraph::with_return_var(
            "caller_strconcat",
            concat_start.clone(),
            Hlvalue::Variable(concat_result.clone()),
        );
        concat_start
            .borrow_mut()
            .operations
            .push(SpaceOperation::new(
                "direct_call",
                vec![
                    Hlvalue::Constant(concat_fn),
                    Hlvalue::Variable(s1),
                    Hlvalue::Variable(s2),
                ],
                Hlvalue::Variable(concat_result.clone()),
            ));
        close_return(&concat_start, &concat_caller, concat_result);

        register_lowlevel_helper_callees(&mut cc, &rtyper, &concat_caller);
        let concat_funcs = direct_call_funcobjs(&concat_caller);
        assert_eq!(concat_funcs.len(), 1);
        let published = callpath_from_func_name(&concat_funcs[0]._name);
        let lowered =
            lower_graph_with_callees(&concat_caller, &|_| None, &|_| None, &|_| false, true, None);
        let call_targets: Vec<_> = lowered
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .filter_map(|op| match &op.kind {
                OpKind::Call { target, .. } => Some(target.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(
            call_targets,
            vec![CallTarget::from_call_path(&published)],
            "oopspec publication path equals the lowered Call path"
        );
        let _keep = ann;
    }

    /// `TUPLE_TYPE([Ptr(gc), Signed])` malloc / setfield / getfield
    /// assembles: `new` of `tuple2<GCREF,isize>`, then a pure item1 read
    /// (`rewrite_op_getfield` / `STRUCT._immutable_field`).
    #[test]
    fn opname_spine_tuple_malloc_and_item_read_assemble() {
        let tuple_ty = TUPLE_TYPE(&[GCREF.clone(), LowLevelType::Signed]);
        let p = variable_with_lltype("p", GCREF.clone());
        let t = variable_with_lltype("t", tuple_ty.clone());
        let item1 = variable_with_lltype("item1", LowLevelType::Signed);
        let start = Block::shared(vec![Hlvalue::Variable(p.clone())]);
        let graph = FunctionGraph::with_return_var(
            "tuple_malloc_item_read",
            start.clone(),
            Hlvalue::Variable(item1.clone()),
        );
        let void0 = variable_with_lltype("set0", LowLevelType::Void);
        let void1 = variable_with_lltype("set1", LowLevelType::Void);
        start.borrow_mut().operations.extend([
            SpaceOperation::new(
                "malloc",
                vec![
                    lowlevel_type_const(tuple_ty),
                    gc_flavor_const().expect("gc flavor const"),
                ],
                Hlvalue::Variable(t.clone()),
            ),
            SpaceOperation::new(
                "setfield",
                vec![
                    Hlvalue::Variable(t.clone()),
                    field_name_const("item0"),
                    Hlvalue::Variable(p),
                ],
                Hlvalue::Variable(void0),
            ),
            SpaceOperation::new(
                "setfield",
                vec![
                    Hlvalue::Variable(t.clone()),
                    field_name_const("item1"),
                    constant_with_lltype(ConstValue::Int(7), LowLevelType::Signed),
                ],
                Hlvalue::Variable(void1),
            ),
            SpaceOperation::new(
                "getfield",
                vec![Hlvalue::Variable(t), field_name_const("item1")],
                Hlvalue::Variable(item1.clone()),
            ),
        ]);
        close_return(&start, &graph, item1);

        let path = CallPath::from_segments(["tuple_malloc_item_read"]);
        let mut callcontrol = CallControl::new();
        let jitcode = callcontrol.register_opname_helper_graph(path, graph);
        let mut codewriter = CodeWriter::new();
        codewriter.debug = false;
        codewriter.drain_pending_graphs(&mut callcontrol, &GraphTransformConfig::default());
        let dump = jitcode.dump();
        assert!(
            dump.contains("new"),
            "assembled jitcode must contain new; dump:\n{dump}"
        );
        let ssarepr = jitcode
            ._ssarepr
            .as_ref()
            .expect("assembled jitcode has _ssarepr")
            .as_any()
            .downcast_ref::<SSARepr>()
            .expect("SSARepr");
        let news: Vec<_> = ssarepr
            .insns
            .iter()
            .filter_map(|insn| match insn {
                FlatOp::Op(op) => match &op.kind {
                    OpKind::New { owner, .. } => Some(owner.as_str()),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        assert_eq!(news, vec!["tuple2<GCREF,isize>"], "dump:\n{dump}");
        let item1_reads: Vec<_> = ssarepr
            .insns
            .iter()
            .filter_map(|insn| match insn {
                FlatOp::Op(op) => match &op.kind {
                    OpKind::FieldRead { field, pure, .. } if field.name == "item1" => Some(*pure),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        assert_eq!(
            item1_reads,
            vec![true],
            "tuple item1 read is getfield_gc_*_pure (`rewrite_op_getfield` / `_immutable_field`); dump:\n{dump}"
        );
    }

    /// Spine B `float_add` + `float_lt` + bool exitswitch assembles to
    /// the same `float_add` / `float_lt` blackhole names the front spine
    /// Transformer emits for Float operands.
    #[test]
    fn opname_spine_float_arith_assembles() {
        let a = variable_with_lltype("a", LowLevelType::Float);
        let b = variable_with_lltype("b", LowLevelType::Float);
        let sum = variable_with_lltype("sum", LowLevelType::Float);
        let cmp = variable_with_lltype("cmp", LowLevelType::Bool);
        let start = Block::shared(vec![
            Hlvalue::Variable(a.clone()),
            Hlvalue::Variable(b.clone()),
        ]);
        let graph = FunctionGraph::with_return_var(
            "float_arith",
            start.clone(),
            Hlvalue::Variable(sum.clone()),
        );
        start.borrow_mut().operations.extend([
            SpaceOperation::new(
                "float_add",
                vec![Hlvalue::Variable(a.clone()), Hlvalue::Variable(b)],
                Hlvalue::Variable(sum.clone()),
            ),
            SpaceOperation::new(
                "float_lt",
                vec![Hlvalue::Variable(sum.clone()), Hlvalue::Variable(a.clone())],
                Hlvalue::Variable(cmp.clone()),
            ),
        ]);
        start.borrow_mut().exitswitch = Some(Hlvalue::Variable(cmp));
        start.closeblock(vec![
            Link::new(
                vec![Hlvalue::Variable(sum.clone())],
                Some(graph.returnblock.clone()),
                Some(constant_with_lltype(
                    ConstValue::Bool(true),
                    LowLevelType::Bool,
                )),
            )
            .into_ref(),
            Link::new(
                vec![Hlvalue::Variable(a)],
                Some(graph.returnblock.clone()),
                Some(constant_with_lltype(
                    ConstValue::Bool(false),
                    LowLevelType::Bool,
                )),
            )
            .into_ref(),
        ]);

        let path = CallPath::from_segments(["float_arith"]);
        let mut callcontrol = CallControl::new();
        let jitcode = callcontrol.register_opname_helper_graph(path, graph);
        let mut codewriter = CodeWriter::new();
        codewriter.debug = false;
        codewriter.drain_pending_graphs(&mut callcontrol, &GraphTransformConfig::default());
        let dump = jitcode.dump();
        assert!(
            dump.contains("float_lt"),
            "assembled jitcode must contain float_lt; dump:\n{dump}"
        );
        let ssarepr = jitcode
            ._ssarepr
            .as_ref()
            .expect("assembled jitcode has _ssarepr")
            .as_any()
            .downcast_ref::<SSARepr>()
            .expect("SSARepr");
        let binops: Vec<_> = ssarepr
            .insns
            .iter()
            .filter_map(|insn| match insn {
                FlatOp::Op(op) => match &op.kind {
                    OpKind::BinOp { op, .. } => Some(op.as_str()),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        assert!(
            binops.contains(&"float_add"),
            "assembled SSA must contain float_add; binops={binops:?} dump:\n{dump}"
        );
        assert!(
            dump.contains("float_add") || binops.contains(&"float_add"),
            "assembled jitcode must contain float_add; dump:\n{dump}"
        );
    }

    /// Spine B `cast_ptr_to_int` of a GC pointer assembles as the same
    /// `cast_ptr_to_int` UnaryOp the front spine Transformer keeps.
    #[test]
    fn opname_spine_cast_ptr_to_int_assembles() {
        let p = variable_with_lltype("p", STRPTR.clone());
        let n = variable_with_lltype("n", LowLevelType::Signed);
        let start = Block::shared(vec![Hlvalue::Variable(p.clone())]);
        let graph = FunctionGraph::with_return_var(
            "cast_ptr_to_int",
            start.clone(),
            Hlvalue::Variable(n.clone()),
        );
        start.borrow_mut().operations.push(SpaceOperation::new(
            "cast_ptr_to_int",
            vec![Hlvalue::Variable(p)],
            Hlvalue::Variable(n.clone()),
        ));
        start.closeblock(vec![
            Link::new(
                vec![Hlvalue::Variable(n)],
                Some(graph.returnblock.clone()),
                None,
            )
            .into_ref(),
        ]);

        let path = CallPath::from_segments(["cast_ptr_to_int"]);
        let mut callcontrol = CallControl::new();
        let jitcode = callcontrol.register_opname_helper_graph(path, graph);
        let mut codewriter = CodeWriter::new();
        codewriter.debug = false;
        codewriter.drain_pending_graphs(&mut callcontrol, &GraphTransformConfig::default());
        let dump = jitcode.dump();
        let ssarepr = jitcode
            ._ssarepr
            .as_ref()
            .expect("assembled jitcode has _ssarepr")
            .as_any()
            .downcast_ref::<SSARepr>()
            .expect("SSARepr");
        let unaries: Vec<_> = ssarepr
            .insns
            .iter()
            .filter_map(|insn| match insn {
                FlatOp::Op(op) => match &op.kind {
                    OpKind::UnaryOp { op, .. } => Some(op.as_str()),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        assert!(
            unaries.contains(&"cast_ptr_to_int"),
            "assembled SSA must contain cast_ptr_to_int; unaries={unaries:?} dump:\n{dump}"
        );
        assert!(
            dump.contains("unaryop") || dump.contains("cast_ptr_to_int"),
            "assembled jitcode dumps UnaryOp as unaryop; dump:\n{dump}"
        );
    }

    /// Spine B `transform_opname_graph_to_jitcode` runs `lower_error_carrier_edges`
    /// after `lower_graph`, with the same arguments Spine A passes: a carrier
    /// catch becomes catch-all landing on `from_exc_object(last_exc_value)`.
    #[test]
    fn opname_spine_carrier_catch_becomes_catch_all_with_from_exc_object() {
        let mut callcontrol = CallControl::new();
        callcontrol.set_error_carrier(crate::OwnedErrorCarrierSpec {
            carrier_path: "pyre_interpreter::error::PyError".into(),
            carrier_class: String::new(),
            carrier_wrappers: Vec::new(),
            to_exc_object: Some(vec![
                "pyre_interpreter".into(),
                "error".into(),
                "pyerror_to_exc_object".into(),
            ]),
            from_exc_object: Some(("PyError".into(), "from_exc_object".into())),
        });
        let writer = CodeWriter::new();
        let registry = writer.dual_gate_registry(&callcontrol);
        let carrier = registry
            .bookkeeper()
            .exception_carrier_class()
            .expect("carrier class");
        let etype = variable_with_lltype("etype", CLASSTYPE.clone());
        let evalue = variable_with_lltype("evalue", OBJECTPTR.clone());
        let out = variable_with_lltype("out", OBJECTPTR.clone());
        let start = Block::shared(vec![]);
        let graph = FunctionGraph::with_return_var(
            "carrier_catch",
            start.clone(),
            Hlvalue::Variable(out.clone()),
        );
        let handler = Block::shared(vec![
            Hlvalue::Variable(etype.clone()),
            Hlvalue::Variable(evalue.clone()),
        ]);
        handler.closeblock(vec![
            Link::new(
                vec![Hlvalue::Variable(evalue.clone())],
                Some(graph.returnblock.clone()),
                None,
            )
            .into_ref(),
        ]);
        start.borrow_mut().exitswitch = Some(Hlvalue::Constant(c_last_exception()));
        let mut exc = Link::new(
            vec![
                Hlvalue::Variable(etype.clone()),
                Hlvalue::Variable(evalue.clone()),
            ],
            Some(handler),
            Some(Hlvalue::Constant(Constant::new(ConstValue::HostObject(
                carrier.clone(),
            )))),
        );
        exc.extravars(
            Some(Hlvalue::Variable(etype)),
            Some(Hlvalue::Variable(evalue)),
        );
        start.closeblock(vec![
            Link::new(
                vec![Hlvalue::Variable(out)],
                Some(graph.returnblock.clone()),
                None,
            )
            .into_ref(),
            exc.into_ref(),
        ]);

        let mut lowered = lower_graph_with_callees(
            &graph,
            &|_| None,
            &|_| None,
            &|_| false,
            true,
            Some(&carrier),
        );
        crate::codewriter::error_carrier_edges::lower_error_carrier_edges(
            &mut lowered,
            &callcontrol.error_carrier().clone(),
        );

        let start = lowered.block(lowered.startblock);
        assert!(matches!(start.exitswitch, Some(ExitSwitch::LastException)));
        let link = start
            .exits
            .iter()
            .find(|l| l.exitcase.is_some())
            .expect("carrier exception exit");
        assert!(link.catches_all_exceptions());
        let landing = lowered.block(link.target);
        assert_eq!(landing.operations.len(), 1);
        let OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            ..
        } = &landing.operations[0].kind
        else {
            panic!(
                "carrier landing must call from_exc_object, got {:?}",
                landing.operations[0].kind
            );
        };
        assert_eq!(
            segments.join("::"),
            "error::PyError::from_exc_object",
            "except carrier lands on from_exc_object(last_exc_value)"
        );
    }

    #[test]
    fn inline_expanded_oopspec_classification_distinguishes_residual_oopspecs() {
        use super::is_inline_expanded_oopspec;
        assert!(is_inline_expanded_oopspec("list.len(l)"));
        assert!(is_inline_expanded_oopspec(
            "list.getitem_foldable(l, index)"
        ));
        assert!(is_inline_expanded_oopspec(
            "stroruni.copy_contents(src, dst, a, b, n)"
        ));
        assert!(is_inline_expanded_oopspec("jit.isconstant(x)"));
        assert!(is_inline_expanded_oopspec("jit.debug(x)"));
        assert!(is_inline_expanded_oopspec("jit.conditional_call(c, f)"));
        assert!(is_inline_expanded_oopspec("virtual_ref(x)"));
        assert!(!is_inline_expanded_oopspec("jit.not_in_trace()"));
        assert!(!is_inline_expanded_oopspec("jit.force_virtual(inst)"));
        assert!(!is_inline_expanded_oopspec("stroruni.concat(s1, s2)"));
        assert!(!is_inline_expanded_oopspec(
            "stroruni.slice(s1, start, stop)"
        ));
        assert!(!is_inline_expanded_oopspec("stroruni.equal(s1, s2)"));
        assert!(!is_inline_expanded_oopspec("int.py_div(x, y)"));
        assert!(!is_inline_expanded_oopspec(
            "list.delslice_startonly(l, start)"
        ));
    }

    #[test]
    fn bh_descr_get_vtable_resolves_zero_vtable_from_gc_cache() {
        use majit_ir::descr::{SimpleSizeDescr, gc_cache, path_hash};

        let key = path_hash("codewriter_test::BhDescrZeroVtableFixture");
        let vtable = 0x1234_5678usize;
        {
            let mut gc = gc_cache().lock();
            let sd = std::sync::Arc::new(SimpleSizeDescr::with_vtable(u32::MAX, 24, 99, vtable))
                as majit_ir::DescrRef;
            gc._cache_size
                .insert(majit_ir::descr::LLType::Struct(key), sd);
        }
        let descr = crate::jitcode::BhDescr::Size {
            size: 24,
            type_id: key,
            vtable: 0,
            owner: String::new(),
            all_fielddescrs: Vec::new(),
            is_gc_managed: true,
        };
        assert_eq!(descr.get_vtable(), vtable);

        let wrong_size = crate::jitcode::BhDescr::Size {
            size: 32,
            type_id: key,
            vtable: 0,
            owner: String::new(),
            all_fielddescrs: Vec::new(),
            is_gc_managed: true,
        };
        assert_eq!(
            wrong_size.get_vtable(),
            0,
            "mismatched size must not adopt a cached SizeDescr's vtable"
        );
    }

    #[test]
    fn opname_spine_checks_register_kinds_even_when_slot_counts_match() {
        use crate::flowspace::model::{Block, FunctionGraph as FlowGraph, Hlvalue, Variable};
        use crate::model::{ConcreteType, OpKind, ValueType};
        use crate::translator::rtyper::lltypesystem::lltype::{GCREF, LowLevelType};

        let cc = CallControl::new();
        let mut legacy = crate::model::FunctionGraph::new("base");
        legacy.return_type = Some("usize".into());
        let arg = legacy.alloc_value_var_with_type(ConcreteType::GcRef);
        legacy.push_op_with_result_var(
            legacy.startblock,
            OpKind::input("array", ValueType::Ref(None)),
            arg,
        );
        let ret = legacy.alloc_value_var_with_type(ConcreteType::Signed);
        legacy.block_mut(legacy.returnblock).inputargs = vec![ret];

        let check = |input, output| {
            let arg = Variable::named("array");
            arg.set_concretetype(Some(input));
            let ret = Variable::named("base");
            ret.set_concretetype(Some(output));
            let start = Block::shared(vec![Hlvalue::Variable(arg)]);
            let fg = FlowGraph::with_return_var("base", start, Hlvalue::Variable(ret));
            super::subject_abi_or_const_input_defer_reason(&fg, &legacy, &cc)
        };
        let mismatch = Some("input_or_return_abi_mismatch");
        assert_eq!(check(GCREF.clone(), LowLevelType::Signed), None);
        assert_eq!(check(GCREF.clone(), GCREF.clone()), mismatch);
        assert_eq!(check(LowLevelType::Signed, LowLevelType::Signed), mismatch);
    }

    #[test]
    fn opname_spine_defers_direct_call_signature_mismatch_with_opkind_input_callee() {
        use crate::flowspace::model::{
            Block as FBlock, ConstValue, Constant, FunctionGraph as FlowGraph, Hlvalue, Link,
            SpaceOperation as FOp, Variable as FVar,
        };
        use crate::model::{OpKind, ValueType};
        use crate::parse::CallPath;
        use crate::translator::rtyper::lltypesystem::lltype::{FuncType, GCREF, LowLevelType};

        // Callee uses the `front::mir` convention: `block.inputargs` is empty
        // and parameters are carried by startblock `OpKind::Input` ops `[Int, Ref]`.
        let mut callee = crate::model::FunctionGraph::new("push");
        let p0 = callee.alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        let p1 = callee.alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
        callee.push_op_with_result_var(
            callee.startblock,
            OpKind::input("self", ValueType::Int),
            p0,
        );
        callee.push_op_with_result_var(
            callee.startblock,
            OpKind::input("item", ValueType::Ref(None)),
            p1,
        );

        let mut cc = CallControl::new();
        cc.register_function_graph(CallPath::from_segments(["push"]), callee);

        // Caller passes only `[Ref]` to `push` (not in `subject_paths`).
        let fptr = crate::translator::rtyper::lltypesystem::lltype::functionptr(
            FuncType {
                args: vec![GCREF.clone()],
                result: LowLevelType::Void,
                _id: Default::default(),
            },
            "push",
            None,
            None::<String>,
        );
        let fptr_ty = LowLevelType::Ptr(Box::new(fptr._TYPE.clone()));
        let c_fn = Hlvalue::Constant(Constant::with_concretetype(
            ConstValue::LLPtr(Box::new(fptr)),
            fptr_ty,
        ));
        let arg = FVar::named("frame");
        arg.set_concretetype(Some(GCREF.clone()));
        let res = FVar::named("v_void");
        res.set_concretetype(Some(LowLevelType::Void));

        let start = FBlock::shared(vec![Hlvalue::Variable(arg.clone())]);
        start.borrow_mut().operations.push(FOp::new(
            "direct_call",
            vec![c_fn, Hlvalue::Variable(arg)],
            Hlvalue::Variable(res.clone()),
        ));
        let fg =
            FlowGraph::with_return_var("caller", start.clone(), Hlvalue::Variable(res.clone()));
        start.borrow_mut().exits.push(
            Link::new(
                vec![Hlvalue::Variable(res)],
                Some(fg.returnblock.clone()),
                None,
            )
            .into_ref(),
        );

        let config = GraphTransformConfig::default();
        let subject_paths = indexmap::IndexMap::new();
        let mut seen_helpers = std::collections::HashSet::new();
        assert_eq!(
            super::opname_spine_defer_reason_in_graph(
                &fg,
                &cc,
                &config,
                None,
                &subject_paths,
                &mut seen_helpers,
            ),
            Some("callee_signature_mismatch"),
        );
    }

    #[test]
    fn opname_spine_defers_unmapped_raw_getsubstruct_field() {
        use crate::flowspace::model::{
            Block as FBlock, ConstValue, Constant, FunctionGraph as FlowGraph, Hlvalue, Link,
            SpaceOperation as FOp, Variable as FVar,
        };
        use crate::translator::rtyper::lltypesystem::lltype::{
            LowLevelType, Ptr, PtrTarget, Struct,
        };

        let raw_st = Struct::new(
            "unmapped_raw_substruct_fixture",
            vec![
                ("a".into(), LowLevelType::Signed),
                ("b".into(), LowLevelType::Signed),
            ],
        );
        let ptr_ty = LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Struct(raw_st),
        }));
        let base = FVar::named("p");
        base.set_concretetype(Some(ptr_ty.clone()));
        let sub = FVar::named("sub");
        sub.set_concretetype(Some(ptr_ty));

        let start = FBlock::shared(vec![Hlvalue::Variable(base.clone())]);
        start.borrow_mut().operations.push(FOp::new(
            "getsubstruct",
            vec![
                Hlvalue::Variable(base),
                Hlvalue::Constant(Constant::with_concretetype(
                    ConstValue::byte_str("b"),
                    LowLevelType::Void,
                )),
            ],
            Hlvalue::Variable(sub.clone()),
        ));
        let fg =
            FlowGraph::with_return_var("raw_sub", start.clone(), Hlvalue::Variable(sub.clone()));
        start.borrow_mut().exits.push(
            Link::new(
                vec![Hlvalue::Variable(sub)],
                Some(fg.returnblock.clone()),
                None,
            )
            .into_ref(),
        );

        let cc = CallControl::new();
        let config = GraphTransformConfig::default();
        let subject_paths = indexmap::IndexMap::new();
        let mut seen_helpers = std::collections::HashSet::new();
        assert_eq!(
            super::opname_spine_defer_reason_in_graph(
                &fg,
                &cc,
                &config,
                None,
                &subject_paths,
                &mut seen_helpers,
            ),
            Some("unmapped_struct_field"),
        );
    }

    #[test]
    fn legacy_adapter_keeps_an_inline_array_borrow_distinct_from_a_load() {
        use crate::call::{StructFieldLayout, StructLayout};
        use crate::model::{ConcreteType, FieldDescriptor, FunctionGraph, OpKind, ValueType};
        use crate::translator::rtyper::lltypesystem::lltype::GcKind;

        // listobject::strategy_capacity borrows an embedded array. Its
        // first word is a block pointer, not the receiver of heap_capacity.
        let owner = "test::ListWithArray";
        let id = majit_ir::descr::StructId::from_canonical(owner);
        let word = crate::layout::target_word_size();
        let mut cc = CallControl::new();
        cc.set_struct_layout(
            id,
            StructLayout {
                size: 3 * word,
                align: word,
                gckind: GcKind::Gc,
                repr_transparent: false,
                fields: vec![StructFieldLayout {
                    name: "items".into(),
                    offset: word,
                    size: 2 * word,
                    flag: majit_ir::descr::ArrayFlag::Struct,
                    field_type: majit_ir::value::Type::Ref,
                    rank: None,
                }],
                host: None,
                ll_struct: Default::default(),
                ll_struct_by_args: Default::default(),
            },
        );
        let check = |borrow| {
            let mut graph = FunctionGraph::new("capacity");
            let base = graph.alloc_value_var_with_type(ConcreteType::GcRef);
            graph.push_op_var(
                graph.startblock,
                OpKind::FieldRead {
                    base,
                    field: FieldDescriptor::new("items", Some(owner.into()))
                        .with_owner_id(Some(id))
                        .with_taken_by_address(borrow),
                    ty: ValueType::Ref(None),
                    pure: false,
                },
                true,
            );
            super::legacy_adapter_layout_defer_reason(&graph, &cc)
        };
        assert_eq!(check(false), None);
        assert_eq!(check(true), Some("adapter_erased_substruct_borrow"));
    }

    #[test]
    fn legacy_adapter_defers_narrow_gc_load_indexed_width() {
        use crate::model::{OpKind, ValueType};

        let mut g = crate::model::FunctionGraph::new("u8_gc_load");
        let base = g.alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
        let idx = g.alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        let res = g.alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        g.push_op_with_result_var(
            g.startblock,
            OpKind::GcLoadIndexed {
                base,
                index: idx,
                scale: 1,
                base_ofs: 16,
                item_ty: ValueType::Unsigned,
                itemsize: 1,
                is_item_signed: false,
            },
            res,
        );
        assert_eq!(
            super::legacy_adapter_layout_defer_reason(&g, &CallControl::new()),
            Some("adapter_erased_narrow_item_width"),
        );
    }

    #[test]
    fn subject_abi_accepts_void_return_when_legacy_returnvar_is_unknown() {
        use crate::flowspace::model::{Block, FunctionGraph as FlowGraph, Hlvalue, Link, Variable};
        use crate::translator::rtyper::lltypesystem::lltype::{GCREF, LowLevelType};

        let cc = CallControl::new();
        let mut legacy = crate::model::FunctionGraph::new("mark_as_escaped");
        legacy.return_type = Some("()".into());
        let arg = legacy.alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
        legacy.block_mut(legacy.startblock).inputargs = vec![arg];
        // Legacy returnvar remains ConcreteType::Unknown while declared return_type is `()`.
        let flow_arg = Variable::named("self");
        flow_arg.set_concretetype(Some(GCREF.clone()));
        let flow_ret = Variable::named("ret");
        flow_ret.set_concretetype(Some(LowLevelType::Void));
        let start = Block::shared(vec![Hlvalue::Variable(flow_arg)]);
        let fg = FlowGraph::with_return_var(
            "mark_as_escaped",
            start.clone(),
            Hlvalue::Variable(flow_ret.clone()),
        );
        start.closeblock(vec![
            Link::new(
                vec![Hlvalue::Variable(flow_ret)],
                Some(fg.returnblock.clone()),
                None,
            )
            .into_ref(),
        ]);

        assert_eq!(
            super::subject_abi_or_const_input_defer_reason(&fg, &legacy, &cc),
            None,
        );
    }

    #[test]
    fn subject_abi_accepts_impossible_void_return_for_always_raising_graph() {
        use crate::flowspace::model::{Block, FunctionGraph as FlowGraph, Hlvalue, Link, Variable};
        use crate::translator::rtyper::lltypesystem::lltype::{GCREF, LowLevelType};

        let cc = CallControl::new();
        let mut legacy = crate::model::FunctionGraph::new("always_raises");
        legacy.return_type = Some("*mut PyObject".into());
        let arg = legacy.alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
        legacy.block_mut(legacy.startblock).inputargs = vec![arg];

        let make_fg = |with_return_link: bool| {
            let flow_arg = Variable::named("self");
            flow_arg.set_concretetype(Some(GCREF.clone()));
            let flow_ret = Variable::named("ret");
            flow_ret.set_concretetype(Some(LowLevelType::Void));
            let start = Block::shared(vec![Hlvalue::Variable(flow_arg)]);
            let fg = FlowGraph::with_return_var(
                "always_raises",
                start.clone(),
                Hlvalue::Variable(flow_ret.clone()),
            );
            if with_return_link {
                start.closeblock(vec![
                    Link::new(
                        vec![Hlvalue::Variable(flow_ret)],
                        Some(fg.returnblock.clone()),
                        None,
                    )
                    .into_ref(),
                ]);
            }
            fg
        };

        assert_eq!(
            super::subject_abi_or_const_input_defer_reason(&make_fg(false), &legacy, &cc),
            None,
        );
        assert_eq!(
            super::subject_abi_or_const_input_defer_reason(&make_fg(true), &legacy, &cc),
            Some("input_or_return_abi_mismatch"),
        );
    }

    #[test]
    fn oopspec_native_fnaddr_src_binds_str_residuals_and_skips_unicode_or_wrong_arity() {
        use crate::flowspace::model::{Block, FunctionGraph as FlowGraph, Hlvalue, Variable};
        use crate::parse::CallPath;
        use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
        use crate::translator::rtyper::lltypesystem::rstr::{STRPTR, UNICODEPTR};

        let make_graph = |arg_tys: &[LowLevelType]| {
            let mut vars = Vec::with_capacity(arg_tys.len());
            for (i, ty) in arg_tys.iter().enumerate() {
                let v = Variable::named(format!("a{i}"));
                v.set_concretetype(Some(ty.clone()));
                vars.push(Hlvalue::Variable(v));
            }
            let start = Block::shared(vars);
            let out = Variable::named("out");
            FlowGraph::with_return_var("oopspec_helper", start, Hlvalue::Variable(out))
        };

        let str2 = make_graph(&[STRPTR.clone(), STRPTR.clone()]);
        let str3 = make_graph(&[STRPTR.clone(), LowLevelType::Signed, LowLevelType::Signed]);
        let uni2 = make_graph(&[UNICODEPTR.clone(), UNICODEPTR.clone()]);

        assert_eq!(
            super::oopspec_native_fnaddr_src("stroruni.concat(s1, s2)", &str2),
            Some(CallPath::from_segments([
                "pyre_object",
                "lowlevel_string",
                "jit_ll_strconcat"
            ])),
        );
        assert_eq!(
            super::oopspec_native_fnaddr_src("stroruni.equal(s1, s2)", &str2),
            Some(CallPath::from_segments([
                "pyre_object",
                "lowlevel_string",
                "jit_ll_streq"
            ])),
        );
        assert_eq!(
            super::oopspec_native_fnaddr_src("stroruni.cmp(s1, s2)", &str2),
            Some(CallPath::from_segments([
                "pyre_object",
                "lowlevel_string",
                "jit_ll_strcmp"
            ])),
        );
        assert_eq!(
            super::oopspec_native_fnaddr_src("stroruni.slice(s1, start, stop)", &str3),
            Some(CallPath::from_segments([
                "pyre_object",
                "lowlevel_string",
                "_ll_stringslice"
            ])),
        );
        assert_eq!(
            super::oopspec_native_fnaddr_src("stroruni.concat(s1, s2)", &uni2),
            None
        );
        assert_eq!(
            super::oopspec_native_fnaddr_src("stroruni.slice(s1, start, stop)", &str2),
            None
        );
    }

    #[test]
    fn opname_spine_checks_tuple_malloc_spelling_and_defers_unspellable_items() {
        use crate::flowspace::model::{
            Block as FBlock, Constant, FunctionGraph as FlowGraph, Hlvalue, Link,
            SpaceOperation as FOp,
        };
        use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, PtrTarget};

        let check_malloc = |items: &[LowLevelType]| {
            let tup_ptr = crate::translator::rtyper::rtuple::TUPLE_TYPE(items);
            let LowLevelType::Ptr(ref p) = tup_ptr else {
                panic!("TUPLE_TYPE must return Ptr");
            };
            let PtrTarget::Struct(ref st) = p.TO else {
                panic!("TUPLE_TYPE Ptr target must be Struct");
            };
            let out = variable_with_lltype("tup", tup_ptr.clone());
            let ty_const = Constant::with_concretetype(
                ConstValue::LowLevelType(Box::new(LowLevelType::Struct(Box::new(st.clone())))),
                LowLevelType::Void,
            );
            let flavor_const = Constant::with_concretetype(
                ConstValue::Dict(std::sync::Arc::new(indexmap::IndexMap::from([(
                    ConstValue::byte_str("flavor"),
                    ConstValue::byte_str("gc"),
                )]))),
                LowLevelType::Void,
            );
            let start = FBlock::shared(vec![]);
            start.borrow_mut().operations.push(FOp::new(
                "malloc",
                vec![Hlvalue::Constant(ty_const), Hlvalue::Constant(flavor_const)],
                Hlvalue::Variable(out.clone()),
            ));
            let fg = FlowGraph::with_return_var(
                "tup_malloc",
                start.clone(),
                Hlvalue::Variable(out.clone()),
            );
            start.borrow_mut().exits.push(
                Link::new(
                    vec![Hlvalue::Variable(out)],
                    Some(fg.returnblock.clone()),
                    None,
                )
                .into_ref(),
            );
            let cc = CallControl::new();
            let config = GraphTransformConfig::default();
            let subject_paths = indexmap::IndexMap::new();
            let mut seen_helpers = std::collections::HashSet::new();
            super::opname_spine_defer_reason_in_graph(
                &fg,
                &cc,
                &config,
                None,
                &subject_paths,
                &mut seen_helpers,
            )
        };

        assert_eq!(
            check_malloc(&[LowLevelType::Signed, LowLevelType::Signed]),
            None
        );
        assert_eq!(
            check_malloc(&[LowLevelType::Signed, LowLevelType::SignedLongLongLong]),
            Some("unmapped_struct_malloc"),
        );
    }

    #[test]
    fn opname_spine_skips_legacy_name_collision_for_lowlevel_helper_graphs() {
        use crate::annotator::annrpython::RPythonAnnotator;
        use crate::flowspace::model::{
            Block as FBlock, ConstValue, Constant, FunctionGraph as FlowGraph, Hlvalue, Link,
            SpaceOperation as FOp, Variable as FVar,
        };
        use crate::model::{ConcreteType, OpKind, ValueType};
        use crate::parse::CallPath;
        use crate::translator::rtyper::lltypesystem::lltype::{
            FuncType, GCREF, LowLevelType, functionptr_for_graph_with_type,
        };
        use crate::translator::rtyper::rclass::{CLASSTYPE, OBJECTPTR};
        use crate::translator::rtyper::rtyper::RPythonTyper;

        // Colliding legacy `["ll_inst_type"]` graph returning `Ref`, whereas the
        // synthesized rtyper helper `ll_inst_type(OBJECTPTR) -> CLASSTYPE` returns `Int`.
        let mut legacy = crate::model::FunctionGraph::new("ll_inst_type");
        let p0 = legacy.alloc_value_var_with_type(ConcreteType::GcRef);
        legacy.push_op_with_result_var(
            legacy.startblock,
            OpKind::input("obj", ValueType::Ref(None)),
            p0,
        );
        legacy.return_type = Some("PyObjectRef".into());

        let mut cc = CallControl::new();
        cc.register_function_graph(CallPath::from_segments(["ll_inst_type"]), legacy);

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = RPythonTyper::new(&ann);
        let helper = rtyper
            .lowlevel_helper_function("ll_inst_type", vec![OBJECTPTR.clone()], CLASSTYPE.clone())
            .expect("ll_inst_type helper");
        let ft = FuncType {
            args: vec![OBJECTPTR.clone()],
            result: CLASSTYPE.clone(),
            _id: Default::default(),
        };
        let helper_graph = &helper.graph.as_ref().expect("ll_inst_type pygraph").graph;
        let fptr = functionptr_for_graph_with_type(helper_graph, ft);
        let fptr_ty = LowLevelType::Ptr(Box::new(fptr._TYPE.clone()));
        let c_fn = Hlvalue::Constant(Constant::with_concretetype(
            ConstValue::LLPtr(Box::new(fptr)),
            fptr_ty,
        ));

        let arg = FVar::named("obj");
        arg.set_concretetype(Some(GCREF.clone()));
        let res = FVar::named("cls");
        res.set_concretetype(Some(CLASSTYPE.clone()));

        let start = FBlock::shared(vec![Hlvalue::Variable(arg.clone())]);
        start.borrow_mut().operations.push(FOp::new(
            "direct_call",
            vec![c_fn, Hlvalue::Variable(arg)],
            Hlvalue::Variable(res.clone()),
        ));
        let fg =
            FlowGraph::with_return_var("caller", start.clone(), Hlvalue::Variable(res.clone()));
        start.borrow_mut().exits.push(
            Link::new(
                vec![Hlvalue::Variable(res)],
                Some(fg.returnblock.clone()),
                None,
            )
            .into_ref(),
        );

        let config = GraphTransformConfig::default();
        let subject_paths = indexmap::IndexMap::new();
        let mut seen_helpers = std::collections::HashSet::new();
        assert_eq!(
            super::opname_spine_defer_reason_in_graph(
                &fg,
                &cc,
                &config,
                Some(&rtyper),
                &subject_paths,
                &mut seen_helpers,
            ),
            None,
        );
    }

    #[test]
    fn legacy_adapter_defers_unknown_dyn_call_placeholder() {
        use crate::model::{CallTarget, OpKind, ValueType};

        let mut g = crate::model::FunctionGraph::new("string_iter_descr_next");
        let fnptr = g.alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        let seq = g.alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
        let idx = g.alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        let res = g.alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
        g.push_op_with_result_var(
            g.startblock,
            OpKind::Call {
                target: CallTarget::function_path([crate::model::UNKNOWN_INDIRECT_CALL]),
                args: crate::model::call_args(vec![fnptr, seq, idx]),
                result_ty: ValueType::Ref(None),
            },
            res,
        );
        assert_eq!(
            super::legacy_adapter_layout_defer_reason(&g, &CallControl::new()),
            Some("adapter_erased_indirect_call"),
        );
    }

    #[test]
    fn opname_spine_allows_graphless_indirect_call_none_targets() {
        use crate::flowspace::model::{
            Block as FBlock, ConstValue, Constant, FunctionGraph as FlowGraph, Hlvalue, Link,
            SpaceOperation as FOp, Variable as FVar,
        };
        use crate::translator::rtyper::lltypesystem::lltype::{FuncType, GCREF, LowLevelType};

        let fptr_ty = LowLevelType::Ptr(Box::new(
            crate::translator::rtyper::lltypesystem::lltype::Ptr {
                TO: crate::translator::rtyper::lltypesystem::lltype::PtrTarget::Func(FuncType {
                    args: vec![GCREF.clone(), LowLevelType::Signed],
                    result: GCREF.clone(),
                    _id: Default::default(),
                }),
            },
        ));
        let fnptr = FVar::named("getitem_fn");
        fnptr.set_concretetype(Some(fptr_ty));
        let seq = FVar::named("seq");
        seq.set_concretetype(Some(GCREF.clone()));
        let idx = FVar::named("index");
        idx.set_concretetype(Some(LowLevelType::Signed));
        let res = FVar::named("item");
        res.set_concretetype(Some(GCREF.clone()));
        let none_graphs = Constant::with_concretetype(ConstValue::None, LowLevelType::Void);

        let start = FBlock::shared(vec![
            Hlvalue::Variable(fnptr.clone()),
            Hlvalue::Variable(seq.clone()),
            Hlvalue::Variable(idx.clone()),
        ]);
        start.borrow_mut().operations.push(FOp::new(
            "indirect_call",
            vec![
                Hlvalue::Variable(fnptr),
                Hlvalue::Variable(seq),
                Hlvalue::Variable(idx),
                Hlvalue::Constant(none_graphs),
            ],
            Hlvalue::Variable(res.clone()),
        ));
        let fg =
            FlowGraph::with_return_var("caller", start.clone(), Hlvalue::Variable(res.clone()));
        start.borrow_mut().exits.push(
            Link::new(
                vec![Hlvalue::Variable(res)],
                Some(fg.returnblock.clone()),
                None,
            )
            .into_ref(),
        );

        let cc = CallControl::new();
        let config = GraphTransformConfig::default();
        let subject_paths = indexmap::IndexMap::new();
        let mut seen_helpers = std::collections::HashSet::new();
        assert_eq!(
            super::opname_spine_defer_reason_in_graph(
                &fg,
                &cc,
                &config,
                None,
                &subject_paths,
                &mut seen_helpers,
            ),
            None,
        );
    }

    fn setup_quasi_hook_verifier_fixture(
        owners: &[&str],
    ) -> (
        CallControl,
        std::rc::Rc<crate::annotator::bookkeeper::Bookkeeper>,
        crate::flowspace::model::FunctionGraph,
    ) {
        use crate::call::{StructFieldLayout, StructLayout};
        use crate::flowspace::model::{Block as FBlock, FunctionGraph as FlowGraph};
        use crate::translator::rtyper::lltypesystem::lltype::GcKind;

        let word = crate::layout::target_word_size();
        let mut cc = CallControl::new();
        for owner in owners {
            let id = majit_ir::descr::StructId::from_canonical(owner);
            cc.set_struct_layout(
                id,
                StructLayout {
                    size: 2 * word,
                    align: word,
                    gckind: GcKind::Gc,
                    repr_transparent: false,
                    fields: vec![
                        StructFieldLayout {
                            name: "version".into(),
                            offset: 0,
                            size: word,
                            flag: majit_ir::descr::ArrayFlag::Struct,
                            field_type: majit_ir::value::Type::Int,
                            rank: Some(crate::model::ImmutableRank::QuasiImmutable),
                        },
                        StructFieldLayout {
                            name: "mutate_version".into(),
                            offset: word,
                            size: word,
                            flag: majit_ir::descr::ArrayFlag::Struct,
                            field_type: majit_ir::value::Type::Ref,
                            rank: None,
                        },
                    ],
                    host: None,
                    ll_struct: Default::default(),
                    ll_struct_by_args: Default::default(),
                },
            );
        }
        let bk = std::rc::Rc::new(crate::annotator::bookkeeper::Bookkeeper::new());
        let fg = FlowGraph::new("quasi_hook_test", FBlock::shared(vec![]));
        (cc, bk, fg)
    }

    #[test]
    fn verify_quasi_immutable_hook_accepts_matching_receiver_and_owner() {
        use crate::model::{
            ConcreteType, FieldDescriptor, FunctionGraph, LinkArg, OpKind, ValueType,
        };
        use crate::parse::CallPath;

        let (cc, bk, fg) = setup_quasi_hook_verifier_fixture(&["test::OwnerA"]);
        let mut lowered = FunctionGraph::new("quasi_ok");
        let a = lowered.alloc_value_var_with_type(ConcreteType::GcRef);
        let v = lowered.alloc_value_var_with_type(ConcreteType::Signed);
        lowered.push_op_var(
            lowered.startblock,
            OpKind::JitForceQuasiImmutable {
                base: LinkArg::Value(a.clone()),
                mutate_field: Box::new(FieldDescriptor::new(
                    "mutate_version",
                    Some("test::OwnerA".into()),
                )),
            },
            false,
        );
        lowered.push_op_var(
            lowered.startblock,
            OpKind::FieldWrite {
                base: a,
                field: FieldDescriptor::new("version", Some("test::OwnerA".into())),
                value: LinkArg::Value(v),
                ty: ValueType::Int,
            },
            false,
        );

        super::verify_spine_b_quasi_immutable_hooks(
            &lowered,
            &fg,
            &bk,
            &CallPath::from_segments(["test", "quasi_ok"]),
            &cc,
        );
    }

    #[test]
    #[should_panic(expected = "Spine B missing jit_force_quasi_immutable hook")]
    fn verify_quasi_immutable_hook_rejects_different_receiver() {
        use crate::model::{
            ConcreteType, FieldDescriptor, FunctionGraph, LinkArg, OpKind, ValueType,
        };
        use crate::parse::CallPath;

        let (cc, bk, fg) = setup_quasi_hook_verifier_fixture(&["test::OwnerA"]);
        let mut lowered = FunctionGraph::new("quasi_wrong_recv");
        let a = lowered.alloc_value_var_with_type(ConcreteType::GcRef);
        let b = lowered.alloc_value_var_with_type(ConcreteType::GcRef);
        let v = lowered.alloc_value_var_with_type(ConcreteType::Signed);
        lowered.push_op_var(
            lowered.startblock,
            OpKind::JitForceQuasiImmutable {
                base: LinkArg::Value(a),
                mutate_field: Box::new(FieldDescriptor::new(
                    "mutate_version",
                    Some("test::OwnerA".into()),
                )),
            },
            false,
        );
        lowered.push_op_var(
            lowered.startblock,
            OpKind::FieldWrite {
                base: b,
                field: FieldDescriptor::new("version", Some("test::OwnerA".into())),
                value: LinkArg::Value(v),
                ty: ValueType::Int,
            },
            false,
        );

        super::verify_spine_b_quasi_immutable_hooks(
            &lowered,
            &fg,
            &bk,
            &CallPath::from_segments(["test", "quasi_wrong_recv"]),
            &cc,
        );
    }

    #[test]
    #[should_panic(expected = "Spine B missing jit_force_quasi_immutable hook")]
    fn verify_quasi_immutable_hook_rejects_different_owner() {
        use crate::model::{
            ConcreteType, FieldDescriptor, FunctionGraph, LinkArg, OpKind, ValueType,
        };
        use crate::parse::CallPath;

        let (cc, bk, fg) = setup_quasi_hook_verifier_fixture(&["test::OwnerA", "test::OwnerB"]);
        let mut lowered = FunctionGraph::new("quasi_wrong_owner");
        let a = lowered.alloc_value_var_with_type(ConcreteType::GcRef);
        let v = lowered.alloc_value_var_with_type(ConcreteType::Signed);
        lowered.push_op_var(
            lowered.startblock,
            OpKind::JitForceQuasiImmutable {
                base: LinkArg::Value(a.clone()),
                mutate_field: Box::new(FieldDescriptor::new(
                    "mutate_version",
                    Some("test::OwnerA".into()),
                )),
            },
            false,
        );
        lowered.push_op_var(
            lowered.startblock,
            OpKind::FieldWrite {
                base: a,
                field: FieldDescriptor::new("version", Some("test::OwnerB".into())),
                value: LinkArg::Value(v),
                ty: ValueType::Int,
            },
            false,
        );

        super::verify_spine_b_quasi_immutable_hooks(
            &lowered,
            &fg,
            &bk,
            &CallPath::from_segments(["test", "quasi_wrong_owner"]),
            &cc,
        );
    }

    #[test]
    #[should_panic(expected = "Spine B missing jit_force_quasi_immutable hook")]
    fn verify_quasi_immutable_hook_rejects_second_store_without_second_force() {
        use crate::model::{
            ConcreteType, FieldDescriptor, FunctionGraph, LinkArg, OpKind, ValueType,
        };
        use crate::parse::CallPath;

        let (cc, bk, fg) = setup_quasi_hook_verifier_fixture(&["test::OwnerA"]);
        let mut lowered = FunctionGraph::new("quasi_second_store");
        let a = lowered.alloc_value_var_with_type(ConcreteType::GcRef);
        let v = lowered.alloc_value_var_with_type(ConcreteType::Signed);
        lowered.push_op_var(
            lowered.startblock,
            OpKind::JitForceQuasiImmutable {
                base: LinkArg::Value(a.clone()),
                mutate_field: Box::new(FieldDescriptor::new(
                    "mutate_version",
                    Some("test::OwnerA".into()),
                )),
            },
            false,
        );
        for _ in 0..2 {
            lowered.push_op_var(
                lowered.startblock,
                OpKind::FieldWrite {
                    base: a.clone(),
                    field: FieldDescriptor::new("version", Some("test::OwnerA".into())),
                    value: LinkArg::Value(v.clone()),
                    ty: ValueType::Int,
                },
                false,
            );
        }

        super::verify_spine_b_quasi_immutable_hooks(
            &lowered,
            &fg,
            &bk,
            &CallPath::from_segments(["test", "quasi_second_store"]),
            &cc,
        );
    }

    #[test]
    #[should_panic(expected = "Spine B missing jit_force_quasi_immutable hook")]
    fn verify_quasi_immutable_hook_rejects_intervening_call_before_store() {
        use crate::model::{
            CallTarget, ConcreteType, FieldDescriptor, FunctionGraph, LinkArg, OpKind, ValueType,
        };
        use crate::parse::CallPath;

        let (cc, bk, fg) = setup_quasi_hook_verifier_fixture(&["test::OwnerA"]);
        let mut lowered = FunctionGraph::new("quasi_intervening_call");
        let a = lowered.alloc_value_var_with_type(ConcreteType::GcRef);
        let v = lowered.alloc_value_var_with_type(ConcreteType::Signed);
        lowered.push_op_var(
            lowered.startblock,
            OpKind::JitForceQuasiImmutable {
                base: LinkArg::Value(a.clone()),
                mutate_field: Box::new(FieldDescriptor::new(
                    "mutate_version",
                    Some("test::OwnerA".into()),
                )),
            },
            false,
        );
        lowered.push_op_var(
            lowered.startblock,
            OpKind::Call {
                target: CallTarget::function_path(["test", "opaque_callee"]),
                args: vec![],
                result_ty: ValueType::Void,
            },
            false,
        );
        lowered.push_op_var(
            lowered.startblock,
            OpKind::FieldWrite {
                base: a,
                field: FieldDescriptor::new("version", Some("test::OwnerA".into())),
                value: LinkArg::Value(v),
                ty: ValueType::Int,
            },
            false,
        );

        super::verify_spine_b_quasi_immutable_hooks(
            &lowered,
            &fg,
            &bk,
            &CallPath::from_segments(["test", "quasi_intervening_call"]),
            &cc,
        );
    }

    #[test]
    fn opname_spine_defers_access_directly_callee_not_specialized() {
        use crate::flowspace::model::{
            Block as FBlock, ConstValue, Constant, FunctionGraph as FlowGraph, Hlvalue, Link,
            SpaceOperation as FOp, Variable as FVar,
        };
        use crate::model::{ConcreteType, FunctionGraph as LegacyGraph, OpKind, ValueType};
        use crate::translator::rtyper::lltypesystem::lltype::{
            FuncType, LowLevelType, functionptr_for_graph_with_type,
        };

        let mut cc = CallControl::new();
        let regular_path =
            crate::parse::CallPath::from_segments(["pyframe", "PyFrame", "getname_u"]);
        let ad_path = crate::codewriter::call::access_directly_path(&regular_path);
        let mk_legacy = |name: &str| {
            let mut g = LegacyGraph::new(name);
            let p0 = g.alloc_value_var_with_type(ConcreteType::Signed);
            g.push_op_with_result_var(g.startblock, OpKind::input("x", ValueType::Int), p0);
            g.return_type = Some("i64".into());
            g
        };
        cc.register_function_graph(regular_path, mk_legacy("getname_u"));
        cc.register_function_graph(ad_path.clone(), mk_legacy("getname_u__AccessDirect_None"));
        // Only the AccessDirect specialization is a BFS candidate, mirroring
        // PyFrame::getname_u when called by load_global_value__AccessDirect_None.
        let mut policy = crate::policy::DefaultJitPolicy::new();
        cc.find_helper_graphs(&mut policy, &[ad_path]);

        let callee_start = FBlock::shared(vec![]);
        let callee_fg = FlowGraph::new("pyframe::PyFrame::getname_u", callee_start);
        let callee_fg_rc = std::rc::Rc::new(std::cell::RefCell::new(callee_fg));
        let fptr = functionptr_for_graph_with_type(
            &callee_fg_rc,
            FuncType {
                args: vec![LowLevelType::Signed],
                result: LowLevelType::Signed,
                _id: Default::default(),
            },
        );
        let fptr_ty = LowLevelType::Ptr(Box::new(fptr._TYPE.clone()));
        let fn_const = Constant::with_concretetype(ConstValue::LLPtr(Box::new(fptr)), fptr_ty);
        let arg = FVar::named("idx");
        arg.set_concretetype(Some(LowLevelType::Signed));
        let res = FVar::named("res");
        res.set_concretetype(Some(LowLevelType::Signed));

        let start = FBlock::shared(vec![Hlvalue::Variable(arg.clone())]);
        start.borrow_mut().operations.push(FOp::new(
            "direct_call",
            vec![Hlvalue::Constant(fn_const), Hlvalue::Variable(arg)],
            Hlvalue::Variable(res.clone()),
        ));
        let caller_fg =
            FlowGraph::with_return_var("caller", start.clone(), Hlvalue::Variable(res.clone()));
        start.borrow_mut().exits.push(
            Link::new(
                vec![Hlvalue::Variable(res)],
                Some(caller_fg.returnblock.clone()),
                None,
            )
            .into_ref(),
        );

        let config = GraphTransformConfig::default();
        let subject_paths = indexmap::IndexMap::new();
        let mut seen_helpers = std::collections::HashSet::new();
        assert_eq!(
            super::opname_spine_defer_reason_in_graph(
                &caller_fg,
                &cc,
                &config,
                None,
                &subject_paths,
                &mut seen_helpers,
            ),
            Some("access_directly_callee_not_specialized"),
        );
    }

    /// `prejit_optimizations` leaves a callee of Spine A out of the set, so its
    /// call stays. Only an `_always_inline_ = True` callee takes its callers to
    /// Spine A, where `inline_marked_graph` expands it.
    #[test]
    fn spine_b_keeps_the_call_of_a_callee_on_spine_a_unless_it_is_strict() {
        use crate::codewriter::call::CallControl;
        use crate::flowspace::model::{AlwaysInline, GraphKey};
        use crate::model::{FieldDescriptor, ValueType, VecFieldPart};

        let check = |hint: AlwaysInline, part: Option<VecFieldPart>, nested: bool| {
            let callee = marked_int_graph("reads_a_field", true);
            callee.borrow_mut().func.as_mut().unwrap()._always_inline_ = hint;
            let wrapper = marked_int_graph("wrapper", true);
            replace_int_body_with_calls(&wrapper, std::slice::from_ref(&callee));
            let caller = marked_int_graph("caller", false);
            replace_int_body_with_calls(
                &caller,
                std::slice::from_ref(if nested { &wrapper } else { &callee }),
            );

            let mut cc = CallControl::new();
            let mut subject_paths = indexmap::IndexMap::new();
            for (graph, reads) in [(&callee, true), (&wrapper, false)] {
                let name = graph.borrow().name.clone();
                let path = CallPath::from_segments(["m", name.as_str()]);
                let mut legacy = crate::model::FunctionGraph::new(name.as_str());
                let entry = legacy.startblock;
                let base = crate::flowspace::model::Variable::named("x");
                base.set_concretetype(Some(LowLevelType::Signed));
                legacy.push_inputarg_var(entry, base.clone());
                let mut result = base.clone();
                if reads {
                    let mut field = FieldDescriptor::new("names", Some("m::Code".to_string()));
                    if let Some(part) = part {
                        field = field.with_vec_part(part);
                    }
                    result = legacy
                        .push_op_var(
                            entry,
                            OpKind::FieldRead {
                                base,
                                field,
                                ty: ValueType::Int,
                                pure: false,
                            },
                            true,
                        )
                        .unwrap();
                    result.set_concretetype(Some(LowLevelType::Signed));
                }
                legacy.set_return(entry, Some(result));
                cc.register_function_graph(path.clone(), legacy);
                subject_paths.insert(GraphKey::of(graph), path);
            }
            let caller_path = CallPath::from_segments(["m", "caller"]);
            subject_paths.insert(GraphKey::of(&caller), caller_path);
            let defer = |graph: &crate::flowspace::model::GraphRef| {
                super::opname_spine_defer_reason(
                    &graph.borrow(),
                    &subject_paths[&GraphKey::of(graph)],
                    &cc,
                    &GraphTransformConfig::default(),
                    None,
                    &subject_paths,
                )
            };
            let ann = prejit_ann();
            let reason = defer(&callee);
            if reason.is_some() && hint.is_strict() {
                // The wrapper is an `_always_inline_ = True` callee too.
                assert_eq!(defer(&wrapper), reason);
                assert_eq!(defer(&caller), reason);
                return (reason, None);
            }
            assert_eq!(defer(&wrapper), None);
            assert_eq!(defer(&caller), None);
            let copy = if reason.is_some() {
                prejit_last(&[&wrapper, &caller], &ann)
            } else {
                prejit_last(&[&callee, &wrapper, &caller], &ann)
            }
            .unwrap();
            let calls = called_graphs(&copy, &ann);
            assert!(calls.iter().all(|graph| Rc::ptr_eq(graph, &callee)));
            (reason, Some(calls.len()))
        };
        let len = Some(VecFieldPart::FatLen);
        let erased = Some("adapter_erased_vec_part");
        for nested in [false, true] {
            for (hint, calls) in [
                (AlwaysInline::True, None),
                (AlwaysInline::Try, Some(1)),
                (AlwaysInline::Absent, Some(1)),
            ] {
                assert_eq!(
                    check(hint, len, nested),
                    (erased, calls),
                    "{hint:?} {nested}"
                );
                assert_eq!(
                    check(hint, None, nested),
                    (None, Some(0)),
                    "{hint:?} {nested}"
                );
            }
        }
    }

    /// A `lltype::malloc*` that takes the value to store stays on Spine A;
    /// one with no initializer does not defer.
    #[test]
    fn spine_b_defers_a_malloc_with_an_initializer() {
        use crate::codewriter::call::CallControl;
        use crate::model::{CallTarget, FunctionGraph, OpKind, ValueType};

        let defer = |path: [&str; 3], with_value: bool| {
            let mut graph = FunctionGraph::new("new_node");
            let entry = graph.startblock;
            let args = with_value
                .then(|| graph.push_op_var(entry, OpKind::ConstInt(0), true).unwrap())
                .into_iter()
                .map(Into::into)
                .collect();
            graph.push_op_var(
                entry,
                OpKind::Call {
                    target: CallTarget::function_path(path),
                    args,
                    result_ty: ValueType::Ref(Some("mapdict::Node".to_string())),
                },
                true,
            );
            super::legacy_adapter_layout_defer_reason(&graph, &CallControl::new())
        };
        for path in [
            ["pyre_object", "lltype", "malloc"],
            ["pyre_object", "lltype", "malloc_typed"],
            ["pyre_object", "lltype", "malloc_typed_managed"],
            ["pyre_object", "lltype", "malloc_typed_stable"],
            ["pyre_object", "lltype", "malloc_typed_young_nonmoving"],
            ["pyre_object", "lltype", "malloc_raw"],
            ["boxed", "Box", "new"],
        ] {
            assert_eq!(
                defer(path, true),
                Some("adapter_erased_malloc_initializer"),
                "{path:?}"
            );
            assert_eq!(defer(path, false), None, "{path:?}");
        }
    }
}
