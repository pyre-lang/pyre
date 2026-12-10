//! `model::FunctionGraph` (pyre surface DSL) →
//! `flowspace::FunctionGraph` (RPython-orthodox) adapter.
//!
//! TODO(retire-this-adapter): this file has no upstream RPython
//! counterpart. RPython's pipeline has only one graph model — the
//! annotator builds its `FunctionGraph` (`rpython/flowspace/model.py`)
//! directly and the rtyper consumes it in place.  Pyre carries two
//! graph models in parallel: `crate::model::FunctionGraph` for the
//! surface DSL emitted by `parse → front → SemanticProgram`, and
//! `crate::flowspace::model::FunctionGraph` for the real
//! `translator/rtyper/` pipeline.  This adapter bridges the gap.
//! Retire when the surface DSL is replaced with `flowspace`-native
//! producers; until then the adapter remains the per-graph entry
//! into `RPythonAnnotator` / `RPythonTyper::specialize`.
//!
//! ## Why not `PyGraph`?
//!
//! `PyGraph` (`flowspace::pygraph::PyGraph`) wraps a `FunctionGraph`
//! with `GraphFunc` / `HostCode` / `Signature` / `defaults` —
//! Python-runtime function metadata that pyre's surface DSL does not
//! produce (`parse → front → SemanticProgram` operates on Rust source,
//! not CPython callables). `RPythonTyper::specialize`
//! (`rtyper.rs`) does NOT consume `PyGraph` directly — it iterates
//! `RPythonAnnotator.annotated` / `all_blocks`, which
//! `specialize_legacy_graph` will populate with the
//! [`FlowspaceAdapterOutput`] this adapter returns. Skipping the PyGraph
//! wrapping avoids fabricating fake `GraphFunc` / `HostCode` instances.
//!
//! ## Layout
//!
//! The adapter performs three responsibilities, all line-by-line at
//! `function_graph_to_flowspace`:
//!
//! 1. **Annotation lift** — clone each legacy `Variable.annotation`
//!    cell (`Rc<RefCell<Option<Rc<SomeValue>>>>`) onto a
//!    freshly-allocated `flowspace::Variable`. Variable identity is
//!    block-local per `flowspace/model.py:checkgraph`; the adapter
//!    keeps a `legacy Variable → typed Variable` representative map
//!    (keyed on Variable object identity) for post-specialize readback.
//! 2. **Per-OpKind translation** — `translate_op` maps each pyre
//!    `model::SpaceOperation` to a `flowspace::SpaceOperation` over
//!    `Hlvalue` operands.  Pre-rtyper variants (`Input`, `ConstInt`,
//!    `ConstFloat`, `BinOp`, `Call`, `FieldRead`, `ArrayRead`, ...)
//!    have explicit arms; post-rtyper jtransform variants are
//!    classified by [`post_rtyper_jtransform_variant_name`] and
//!    fail-loud with a stage-mismatch message.
//! 3. **Block topology** — wires `flowspace::Block` per legacy
//!    `Block`, translates `exits` / `exitcase` / `exitswitch`,
//!    designates `startblock` / `returnblock` / `exceptblock`, and
//!    assembles a `flowspace::FunctionGraph`.  `getreturnvar`
//!    (`rtyper.rs`) is non-degenerate because the
//!    returnblock's inputarg is materialised as the canonical
//!    flowspace return `Variable`.
//!
//! [`crate::translator::rtyper::cutover::specialize_legacy_graph_with_registry_returning_value_to_var`]
//! drives this adapter, runs `RPythonTyper::specialize`, and returns
//! the legacy-`Variable`-keyed typed-`Variable` map + the per-`Variable`
//! `Constant.concretetype` `LowLevelType` table that consumers project to
//! `ConcreteType` on demand.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use crate::flowspace::model::{
    self as flowspace_model, Block as FlowspaceBlock, BlockRef, ConstValue, Constant,
    FunctionGraph as FlowspaceGraph, HOST_ENV, Hlvalue, HostObject, Link as FlowspaceLink,
    SpaceOperation as FlowspaceOp, Variable, c_last_exception,
};
use crate::front::slice_index::{vec_inherent_index_mut_segments, vec_inherent_index_segments};
use crate::model::{BlockId, ExitCase, ExitSwitch, FunctionGraph, LinkArg, OpKind, SpaceOperation};
use crate::translator::rtyper::error::TyperError;
use crate::translator::rtyper::llannotation::{ann_malloc_result_annotation, lltype_to_annotation};
use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;

/// Map from a legacy graph `Variable` to the representative typed
/// `flowspace::Variable` the adapter created for readback.
///
/// This is not the graph's identity model. RPython `checkgraph` requires
/// block inputargs and operation results to be defined in exactly one
/// block, so [`function_graph_to_flowspace`] uses block-local Variables
/// while translating the actual graph. The map is keyed by the **legacy
/// graph Variable's object identity** (RPython keys cross-graph dicts on
/// Variable objects, never on an integer slot): `legacy_var -> typed_var`
/// lets consumers read `typed_var.concretetype` / `.annotation` back onto
/// the legacy Variable they already hold, with no slot-index round-trip.
pub type LegacyToTyped = HashMap<Variable, Variable>;
/// Every block-local flowspace Variable derived from one legacy MIR
/// Variable. The legacy MIR can reuse one Variable identity as an op result
/// and as inputargs of several successor blocks; orthodox RPython flowspace
/// requires each block inputarg to be a distinct definition. `LegacyToTyped`
/// retains the preferred projection representative, while this multimap lets
/// the cutover replace an untyped representative removed by simplify with a
/// typed block-local peer after rtyping.
pub type LegacyToTypedCandidates = HashMap<Variable, Vec<Variable>>;

pub use crate::codewriter::annotation_state::valuetype_to_someshell;

/// `__getslice_*` markers may carry an item-kind suffix as a second segment.
/// The rtyper expands the marker to `getslice` and learns the element from
/// the annotated list, so the suffix is ignored here.
fn is_getslice_marker(segments: &[String], name: &str) -> bool {
    segments.first().map(String::as_str) == Some(name) && segments.len() <= 2
}

/// Allocate a fresh `flowspace::Variable` and attach the projected
/// `SomeValue` shell to its `annotation` slot.
///
/// The legacy `Variable.id` does NOT carry over to the fresh
/// Variable's id — `Variable::new` allocates a fresh process-wide
/// identity (`flowspace/model.rs`). Identity correspondence is
/// preserved out-of-band by [`LegacyToTyped`].
/// The high-level operations one `ll_vec_*` helper call stands for:
/// `newrustvec(ITEM[, hint])`, `newrustvec_fixed(ITEM, n)`, `len`,
/// `getitem`, `setitem`, or a `getattr` + `simple_call` of the `append` /
/// `reverse` / `free` / `items` / `extend_from_slice` / `extend` / `insert` method.
/// `ITEM` is a constant item lowleveltype (`lltype.py` `malloc` /
/// `ann_malloc`). `newrustvec_fixed` is `rlist.py` `rtype_newlist` /
/// `ll_newlist(N)`: len=N and cap=N. `newrustvec(ITEM, n)` stays
/// `ll_newlist_hint` (len=0, cap=n).
fn rust_vec_helper_ops(
    op: majit_ir::rvec::VecOp,
    kind: majit_ir::rvec::VecItemKind,
    arg_hls: Vec<Hlvalue>,
    result: Hlvalue,
    legacy_result: Option<&Variable>,
) -> Result<Vec<FlowspaceOp>, TyperError> {
    use majit_ir::rvec::VecOp;
    let path = majit_ir::rvec::vec_helper_path(op, kind);
    let arity = match op {
        VecOp::NewEmpty => 0,
        VecOp::NewHint
        | VecOp::NewFixed
        | VecOp::Length
        | VecOp::Reverse
        | VecOp::Free
        | VecOp::Items
        | VecOp::PopZero => 1,
        VecOp::GetItem
        | VecOp::Append
        | VecOp::AllocAndSet
        | VecOp::Extend
        | VecOp::Prepend
        | VecOp::PopNonneg
        | VecOp::CloneFrom => 2,
        VecOp::SetItem | VecOp::ExtendFromSlice | VecOp::InsertNonneg | VecOp::Resize => 3,
    };
    if arg_hls.len() != arity {
        return Err(TyperError::message(format!(
            "{path} takes {arity} args, got {}",
            arg_hls.len()
        )));
    }
    let (opname, method) = match op {
        VecOp::NewEmpty | VecOp::NewHint | VecOp::AllocAndSet | VecOp::NewFixed => {
            let item = newrustvec_item_lltype(kind, legacy_result);
            let item_const =
                Hlvalue::Constant(Constant::new(ConstValue::LowLevelType(Box::new(item))));
            let mut args = Vec::with_capacity(arg_hls.len() + 1);
            args.push(item_const);
            args.extend(arg_hls);
            let opname = if matches!(op, VecOp::NewFixed) {
                "newrustvec_fixed"
            } else {
                "newrustvec"
            };
            return Ok(vec![FlowspaceOp::new(opname, args, result)]);
        }
        VecOp::Length => ("len", None),
        VecOp::GetItem => ("getitem", None),
        VecOp::SetItem => ("setitem", None),
        VecOp::Append => ("simple_call", Some("append")),
        VecOp::Reverse => ("simple_call", Some("reverse")),
        VecOp::Free => ("simple_call", Some("free")),
        VecOp::Items => ("simple_call", Some("items")),
        VecOp::ExtendFromSlice => ("simple_call", Some("extend_from_slice")),
        VecOp::Extend => ("simple_call", Some("extend")),
        VecOp::InsertNonneg | VecOp::Prepend => ("simple_call", Some("insert")),
        VecOp::PopZero | VecOp::PopNonneg => ("simple_call", Some("pop")),
        VecOp::Resize => ("simple_call", Some("resize")),
        VecOp::CloneFrom => ("simple_call", Some("clone_from")),
    };
    let Some(method) = method else {
        return Ok(vec![FlowspaceOp::new(opname, arg_hls, result)]);
    };
    let mut args = arg_hls.into_iter();
    let receiver = args.next().expect("arity checked");
    let bound_method = Hlvalue::Variable(Variable::new());
    let mut call_args = vec![bound_method.clone()];
    if op == VecOp::Prepend || op == VecOp::PopZero {
        call_args.push(Hlvalue::Constant(Constant::new(ConstValue::Int(0))));
    }
    call_args.extend(args);
    Ok(vec![
        FlowspaceOp::new(
            "getattr",
            vec![
                receiver,
                Hlvalue::Constant(Constant::new(ConstValue::byte_str(method))),
            ],
            bound_method,
        ),
        FlowspaceOp::new(opname, call_args, result),
    ])
}

/// Item lowleveltype passed to `newrustvec`.
///
/// `lltype.py` `malloc` takes the type as a constant. The legacy result's
/// stamped header (`rust_vec_item_lltype` of its concretetype) is that
/// type when the front has written one. Otherwise the helper kind's
/// default is `Signed`, `Float`, or `GCREF`.
fn newrustvec_item_lltype(
    kind: majit_ir::rvec::VecItemKind,
    legacy_result: Option<&Variable>,
) -> LowLevelType {
    use crate::translator::rtyper::rrustvec::rust_vec_item_lltype;
    use majit_ir::rvec::VecItemKind;
    if let Some(header) = legacy_result.and_then(|var| var.concretetype())
        && let Some(item) = rust_vec_item_lltype(&header)
    {
        return item.clone();
    }
    match kind {
        VecItemKind::Int => LowLevelType::Signed,
        VecItemKind::Float => LowLevelType::Float,
        VecItemKind::Ref => crate::translator::rtyper::lltypesystem::lltype::GCREF.clone(),
    }
}

fn seed_variable(legacy_var: &Variable) -> Variable {
    let var = Variable::new();
    // `buildflowgraph` Variables start unbound;
    // `annrpython.py` `bindinputargs` is the first `setbinding`.
    // `MixLevelHelperAnnotator.getgraph` / `finish_annotate` bind
    // helper graphs; `lltype.getfunctionptr` reads `concretetype`
    // (`_getconcretetype`). Copying `legacy_var.annotation` onto the
    // twin left a first-visit leftover for `bindinputargs`.
    // Live fn dests carry `Ptr(FuncType)` (`FunctionsPBCRepr.lowleveltype`);
    // copy that stamp onto the twin. A spelled `null_fn` dest is
    // `NoneRepr` Void (`fn_null_constant`) and is not a fn-ptr, so this
    // copy is a no-op (`copy_fn_ptr_concretetype`).
    crate::model::FunctionGraph::copy_fn_ptr_concretetype(legacy_var, &var);
    // The annotator holds `SomeInteriorPtr` (`llannotation.py`);
    // `InteriorPtrRepr.lowleveltype` is the carrier (`rptr.py`
    // `InteriorPtrRepr.__init__`). Copy the carrier as concretetype.
    copy_interior_ptr_concretetype(legacy_var, &var);
    var
}

/// Carry an already-lowered interior reference across the adapter boundary.
/// `rptr.py InteriorPtrRepr.__init__` / `llannotation.py annotation_to_lltype`
/// use Ptr(Interior {ptr: Ptr(PARENTTYPE), index: Signed}) for indexed
/// references, or Ptr(PARENTTYPE) without an index. Copy only
/// `concretetype`; `bindinputargs` / `flowin` bind the twin.
fn copy_interior_ptr_concretetype(src: &Variable, dst: &Variable) {
    use crate::annotator::model::SomeValue;
    use crate::translator::rtyper::lltypesystem::lltype::PtrTarget;

    let Some(carrier) = src.concretetype() else {
        return;
    };
    let ty = match carrier {
        LowLevelType::Ptr(ref ptr)
            if matches!(&ptr.TO, PtrTarget::Struct(st)
                if st._hints.get("interior_ptr_type") == Some(&ConstValue::Bool(true))) =>
        {
            carrier
        }
        LowLevelType::Ptr(_) => {
            let annotation = src.annotation.borrow();
            let Some(SomeValue::InteriorPtr(interior)) = annotation.as_deref() else {
                return;
            };
            if interior.ll_ptrtype.repr_lowleveltype().as_ref() != Some(&carrier) {
                return;
            }
            carrier
        }
        _ => return,
    };
    dst.set_concretetype(Some(ty));
}

/// Input seed for a function-pointer spelling (`llannotation.py`
/// `SomePtr`; `lltype.py` `ann_nullptr`; `rpbc.py`
/// `FunctionsPBCRepr.lowleveltype` `Ptr(FuncType)`).
///
/// `Option<fn>` is a nullable low-level pointer: `SomePtr`. A
/// Python-level function set that can be None is
/// `SomePBC(can_be_None=True)` (`store_profilefunc` /
/// `profilefunc_pbc_or_none`). A bare `fn` stays
/// Impossible so callers' `pycall` unions the family
/// (`description.py` `FunctionDesc.pycall`). A stored `Ptr(FuncType)`
/// SomePtr (`lltype.py` `lltype_to_annotation`) is kept. Field attrs
/// stay Impossible until setattr (`classdesc.py`
/// `ClassDef.generalize_attr`) so a field does not union
/// `SomePtr ∪ SomePBC` (`llannotation.py`
/// `pairtype(SomePtr, SomeObject).union`).
pub(crate) fn fn_ptr_input_seed(
    root: &str,
    existing: Option<&crate::annotator::model::SomeValue>,
    bk: Option<&crate::annotator::bookkeeper::Bookkeeper>,
) -> Option<crate::annotator::model::SomeValue> {
    use crate::annotator::model::SomeValue;
    // `executioncontext.py` stores a function or None in `profilefunc`: a
    // nullable `SomePBC` of the family's FunctionDescs (`SomePBC.noneify`),
    // lowered by `rpbc.py FunctionsPBCRepr` to a nullable function pointer.
    if let Some(bk) = bk
        && bk.is_profilefunc_type_spelling(root)
    {
        return Some(bk.profilefunc_pbc_or_none());
    }
    let s_fn = crate::annotator::bookkeeper::fn_ptr_somevalue_for_spelling_in(root, bk)?;
    if majit_ir::descr::option_payload_spelling(root)
        .is_some_and(crate::annotator::bookkeeper::is_fn_type_spelling)
    {
        Some(s_fn)
    } else if matches!(existing, Some(SomeValue::Ptr(_))) {
        existing.cloned()
    } else {
        Some(SomeValue::Impossible)
    }
}

/// `stamp_fn_ptr` on fn-typed Inputs and untyped `null_fn` dests
/// (`FunctionsPBCRepr.lowleveltype` / `ann_nullptr` `SomePtr`).
///
/// A fn-spelled `OpKind::Input` stamps `Ptr(FuncType)` for both a
/// bare `fn` and `Option<fn>` (`FunctionsPBCRepr.lowleveltype`;
/// `history.getkind` `'int'`). A bare-fn `null_fn` dest is
/// `NoneRepr` Void; an `Option<fn>` null keeps `Ptr(FuncType)`.
/// Copy `Ptr(FuncType)` onto
/// phi dests that receive a live fn (`propagate_fn_ptr_stamps`).
/// Twins inherit the stamp through [`seed_variable`].
fn stamp_fn_ptr_legacy_dests(legacy: &FunctionGraph) {
    use crate::model::ValueType;
    for block in &legacy.blocks {
        for op in &block.operations {
            let Some(dest) = op.result.as_ref() else {
                continue;
            };
            match &op.kind {
                OpKind::Input {
                    ty: ValueType::Int,
                    class_root: Some(root),
                    ..
                } if crate::annotator::bookkeeper::fn_ptr_somevalue_for_spelling_in(root, None)
                    .is_some() =>
                {
                    crate::front::mir::stamp_fn_ptr_spelling(
                        dest,
                        root,
                        crate::ErrorCarrierSpec::default(),
                    );
                }
                OpKind::Call {
                    target,
                    args,
                    result_ty: ValueType::Int,
                    ..
                } if matches!(
                    target.path_segments().as_deref(),
                    Some(["core", "ptr", "null_fn"])
                ) =>
                {
                    // A bare fn spelling noneifies a function set.
                    // A nullable pointer spelling keeps `ann_nullptr`.
                    if let Some(spelling) = args.first().and_then(|a| match a {
                        LinkArg::Const(c) => c.value.as_pystr(),
                        _ => None,
                    }) {
                        if crate::annotator::bookkeeper::is_option_fn_type_spelling(spelling) {
                            if !dest
                                .concretetype()
                                .as_ref()
                                .is_some_and(FunctionGraph::lltype_is_fn_ptr)
                            {
                                crate::front::mir::stamp_fn_ptr_spelling(
                                    dest,
                                    spelling,
                                    crate::ErrorCarrierSpec::default(),
                                );
                            }
                        } else {
                            dest.set_concretetype(Some(LowLevelType::Void));
                        }
                    } else {
                        crate::front::mir::stamp_fn_ptr_spelling(
                            dest,
                            "fn",
                            crate::ErrorCarrierSpec::default(),
                        );
                    }
                }
                _ => {}
            }
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for block in &legacy.blocks {
            for link in &block.exits {
                // Ids need not be `blocks[id.0]` (`derive_subject_inputcells`).
                let Some(target) = legacy.blocks.iter().find(|b| b.id == link.target) else {
                    continue;
                };
                for (dst, src) in target.inputargs.iter().zip(link.args.iter()) {
                    let Some(v) = src.as_variable() else {
                        continue;
                    };
                    let had = dst
                        .concretetype()
                        .as_ref()
                        .is_some_and(crate::model::FunctionGraph::lltype_is_fn_ptr);
                    crate::model::FunctionGraph::copy_fn_ptr_concretetype(v, dst);
                    if !had
                        && dst
                            .concretetype()
                            .as_ref()
                            .is_some_and(crate::model::FunctionGraph::lltype_is_fn_ptr)
                    {
                        changed = true;
                    }
                }
            }
        }
    }
}

/// Build the `legacy Variable → typed flowspace::Variable` map for every
/// value reachable from `legacy.blocks`.
///
/// Three reference-site classes seed the map:
///
/// 1. **Definitions** — `block.inputargs` (RPython-orthodox phi nodes)
///    and `op.result`. Every operand referenced via `op.args` /
///    `link.args` / `exitswitch` resolves to a definition site in the
///    same graph (legacy `FunctionGraph` is mostly SSA), so seeding
///    definitions covers most of the value set.
///
/// 2. **Link-side sentinels** — `link.args` / `link.last_exception` /
///    `link.last_exc_value`. RPython `flowspace/model.py` and
///    pyre's front (`front::mir`) allow a `Link.args` slot
///    to carry a *fresh* prevblock-side `Variable` whose only "defining
///    site" is the link itself — the value flows into the target
///    block's inputarg via this synthetic Variable. The adapter must
///    seed a `Variable` for each such slot so the link
///    translation can resolve the operand without tripping the
///    "undefined operand" invariant in `lookup_operand`.
///
/// 3. **Exitswitch values** — `block.exitswitch = Some(ExitSwitch::Value(vid))`
///    sometimes references a slot defined in a successor block's
///    inputarg context (rarely but legitimately in legacy graphs).
///    Seeded for the same reason.
///
/// Each legacy Variable is seeded exactly once via
/// `entry().or_insert_with`, preserving operand identity across
/// multiple readers — the op translator looks up the same Variable
/// instance for every reader of a given operand, matching upstream
/// Python's reference semantics where `op.args[i]` and `op2.args[j]`
/// may be the same `Variable` object.
///
/// **Restricted to the adapter / its tests.**  `function_graph_to_flowspace`
/// builds a *block-local* `legacy Variable -> typed Variable` map per
/// block in the topology assembly pass, mirroring `RPython` `checkgraph`'s
/// per-block Variable invariant
/// (`rpython/flowspace/model.py`: a Variable must be defined in
/// exactly one block).  Using this whole-graph helper as the source of
/// truth for the adapter's main path would violate that invariant by
/// reusing a single `Variable` across blocks.  The helper stays in the
/// crate solely to back the adapter's regression tests
/// (`build_value_to_variable_map_*`); production cutover code must use
/// the per-block maps owned by `function_graph_to_flowspace`.
#[cfg(test)]
pub(crate) fn build_value_to_variable_map(legacy: &FunctionGraph) -> LegacyToTyped {
    // Callers that hand-seed test fixtures must write directly to
    // `legacy.variable(vid).annotation` via
    // `legacy_annotator::setbinding(&var, ty)` before invoking this so
    // downstream `seed_variable` reads through the orthodox
    // `Variable.annotation` carrier.
    let mut map: LegacyToTyped = HashMap::new();
    for block in &legacy.blocks {
        // Class 1a — block-inputarg definitions.
        for var in &block.inputargs {
            map.entry(var.clone()).or_insert_with(|| seed_variable(var));
        }

        // Per-block name → inputarg-Variable lookup for `OpKind::Input`
        // rebind-aliasing. Pyre's surface front (`front::mir`) emits a
        // *leading* `Input{name, ty}` op for each named parameter whose
        // `op.result` matches a `block.inputargs` entry, and may emit
        // *additional* `Input{same name}` ops with fresh `op.result`
        // slots for body-side rebinds. RPython's flowspace has no
        // such Input op machinery — the parameter Variable IS the
        // inputarg. Without aliasing the rebind result to the
        // canonical inputarg Variable, `setup_block_entry` writes
        // `concretetype` only on the inputarg's Rc<RefCell> and the
        // body's BinOp lookup hits a fresh Variable with `None`
        // concretetype, tripping `genop`'s "wrong level!" assertion.
        let mut name_to_inputarg_var: HashMap<&str, Variable> = HashMap::new();
        for op in &block.operations {
            if let OpKind::Input { name, .. } = &op.kind
                && let Some(result_var) = op.result.as_ref()
                && block.inputargs.contains(result_var)
                && let Some(var) = map.get(result_var)
            {
                name_to_inputarg_var
                    .entry(name.as_str())
                    .or_insert_with(|| var.clone());
            }
        }

        // Class 1b — op-result definitions, with Input rebind aliasing.
        //
        // `OpKind::Abort` (pyre-only front-end marker for unsupported
        // expression forms) is intentionally NOT seeded into
        // `value_to_var`.  `translate_op`'s Abort arm emits no
        // flowspace op (`OpKind::Abort { .. }
        // => Ok(Vec::new())`), so seeding the result_var here would
        // hand consumer ops a `Hlvalue::Variable` that never gets
        // *defined* by any emitted flowspace op — `checkgraph`
        // (`flowspace/model.rs::checkgraph`) then panics with
        // "variable used before definition" at the consumer's arg
        // slot, NOT at the missing-operand site.  Skipping the seed
        // here forces the first consumer's `lookup_operand` to fail
        // with "undefined operand" instead (`is_known_unported`
        // already matches that substring; the dual gate Skip-classifies
        // the graph cleanly at the producer-adjacent site).
        for op in &block.operations {
            let Some(result_var) = op.result.as_ref() else {
                continue;
            };
            if matches!(op.kind, OpKind::Abort { .. }) {
                continue;
            }
            if map.contains_key(result_var) {
                continue;
            }
            let var = if let OpKind::Input { name, .. } = &op.kind {
                name_to_inputarg_var
                    .get(name.as_str())
                    .cloned()
                    .unwrap_or_else(|| seed_variable(result_var))
            } else {
                seed_variable(result_var)
            };
            map.insert(result_var.clone(), var);
        }
        // Class 3 — exitswitch-referenced values.
        if let Some(crate::model::ExitSwitch::Value(var)) = &block.exitswitch {
            map.entry(var.clone()).or_insert_with(|| seed_variable(var));
        }
        // Class 2 — link-side sentinels.
        for link in &block.exits {
            for arg in &link.args {
                if let Some(var) = arg.as_variable() {
                    map.entry(var.clone()).or_insert_with(|| seed_variable(var));
                }
            }
            if let Some(arg) = link.last_exception.as_ref()
                && let Some(var) = arg.as_variable()
            {
                map.entry(var.clone()).or_insert_with(|| seed_variable(var));
            }
            if let Some(arg) = link.last_exc_value.as_ref()
                && let Some(var) = arg.as_variable()
            {
                map.entry(var.clone()).or_insert_with(|| seed_variable(var));
            }
        }
    }
    map
}

/// result-`Variable` → `Hlvalue` map combining the [`LegacyToTyped`]
/// map with constant-inlining of `OpKind::ConstInt` / `ConstFloat`
/// define-ops.
///
/// RPython's flowspace inlines constants natively as `Hlvalue::Constant`
/// in `op.args` (`flowspace/operation.py` `simple_call(target,
/// *args)` — `target` and each `arg` is either a `Variable` or
/// `Constant`). Pyre's legacy graph splits constants into define-ops
/// (`OpKind::ConstInt(n)` produces a fresh result consumed
/// elsewhere). The adapter must recombine: every result defined as a
/// const becomes a `Hlvalue::Constant`; every other defined result
/// remains a `Hlvalue::Variable` from the variable map.
///
/// Constants are wrapped with their low-level concretetype attached,
/// matching RPython's `Constant.concretetype` shape.
///
/// Test-only: production const-inlining is carried by the `value_map`
/// / `value_to_var` Variable-keyed path; this result-Variable-keyed
/// builder survives solely as the mirror the
/// `build_value_to_hlvalue_map_inlines_const_defines` fixture diffs
/// against, so it is gated `#[cfg(test)]`.
#[cfg(test)]
pub fn build_value_to_hlvalue_map(
    legacy: &FunctionGraph,
    value_to_var: &LegacyToTyped,
) -> HashMap<crate::flowspace::model::Variable, Hlvalue> {
    let mut map: HashMap<crate::flowspace::model::Variable, Hlvalue> = value_to_var
        .iter()
        .map(|(legacy_var, var)| (legacy_var.clone(), Hlvalue::Variable(var.clone())))
        .collect();

    for block in &legacy.blocks {
        for op in &block.operations {
            let Some(result) = op.result.clone() else {
                continue;
            };
            match &op.kind {
                OpKind::ConstInt(n) => {
                    map.insert(
                        result,
                        Hlvalue::Constant(Constant::with_concretetype(
                            ConstValue::Int(*n),
                            LowLevelType::Signed,
                        )),
                    );
                }
                OpKind::ConstFnAddr { value, .. } => {
                    map.insert(
                        result,
                        Hlvalue::Constant(Constant::with_concretetype(
                            ConstValue::Int(*value),
                            LowLevelType::Signed,
                        )),
                    );
                }
                OpKind::ConstVtable {
                    impl_key,
                    trait_leaf,
                } => {
                    map.insert(
                        result,
                        Hlvalue::Constant(Constant::with_concretetype(
                            ConstValue::Vtable {
                                impl_key: impl_key.clone(),
                                trait_leaf: trait_leaf.clone(),
                            },
                            LowLevelType::Signed,
                        )),
                    );
                }
                OpKind::ConstUInt(n) => {
                    map.insert(
                        result,
                        Hlvalue::Constant(Constant::with_concretetype(
                            ConstValue::UInt(*n),
                            LowLevelType::Unsigned,
                        )),
                    );
                }
                OpKind::ConstBool(b) => {
                    map.insert(
                        result,
                        Hlvalue::Constant(Constant::with_concretetype(
                            ConstValue::Bool(*b),
                            LowLevelType::Bool,
                        )),
                    );
                }
                OpKind::ConstFloat(bits) => {
                    map.insert(
                        result,
                        Hlvalue::Constant(Constant::with_concretetype(
                            ConstValue::Float(*bits),
                            LowLevelType::Float,
                        )),
                    );
                }
                OpKind::ConstInt128(n) => {
                    map.insert(
                        result,
                        Hlvalue::Constant(Constant::with_concretetype(
                            ConstValue::Int128(*n),
                            LowLevelType::SignedLongLongLong,
                        )),
                    );
                }
                OpKind::ConstUInt128(n) => {
                    map.insert(
                        result,
                        Hlvalue::Constant(Constant::with_concretetype(
                            ConstValue::UInt128(*n),
                            LowLevelType::UnsignedLongLongLong,
                        )),
                    );
                }
                OpKind::ConstRefNull => {
                    map.insert(result, Hlvalue::Constant(const_ref_gcref_constant(None)));
                }
                OpKind::ConstNone => {
                    map.insert(
                        result,
                        Hlvalue::Constant(Constant::with_concretetype(
                            ConstValue::None,
                            LowLevelType::Void,
                        )),
                    );
                }
                OpKind::ConstRefAddr(addr) => {
                    map.insert(
                        result.clone(),
                        const_ref_addr_define_hlvalue(*addr, &result),
                    );
                }
                _ => {}
            }
        }
    }
    map
}

/// Fold a `ConstRefAddr` / `ConstRefNull` opkind to its constant.
///
/// Both opkinds carry a `PyObjectRef` (object-space singleton address
/// from `static_addrs.refs`, or the `PY_NULL` null reference) — a GC
/// reference in the walker's kind system.  The constant is a
/// `GCREF`-typed `_ptr` (`Ptr(GcOpaque("GCREF"))`, the lltype of
/// erased GC references) carrying the raw address as
/// `_ptr_obj::IntCast`, so `SomePtr(GCREF)` annotation and `PtrRepr`
/// rtyping give the slot its GcRef kind.  Folding to
/// `LLAddress`/`Address` instead made every graph returning such a
/// constant diverge at the dual-gate (`legacy=GcRef, real=Signed`):
/// `llmemory.Address` is int-kinded.  `cast_int_to_ptr` is not usable
/// here — it asserts odd (tagged) integers (lltype.py) and
/// host addresses are even — so the `_ptr` is built directly.
pub(crate) fn const_ref_gcref_constant(addr: Option<i64>) -> Constant {
    use crate::translator::rtyper::lltypesystem::lltype::{_ptr, _ptr_obj, GCREF, LowLevelType};
    let LowLevelType::Ptr(gcref_t) = GCREF.clone() else {
        panic!("GCREF must be a Ptr lowleveltype");
    };
    let p = match addr {
        None | Some(0) => _ptr::new(*gcref_t, Ok(None)),
        Some(a) => _ptr::new_with_solid(*gcref_t, Ok(Some(_ptr_obj::IntCast(a))), true),
    };
    Constant::with_concretetype(ConstValue::LLPtr(Box::new(p)), GCREF.clone())
}

/// A JitDriver NamedConst is a frozen PBC with no attributes:
/// `rpbc.py SingleFrozenPBCRepr.lowleveltype = Void`. The frontend
/// stamps that on the producer (`front/mir.rs`); honour it here so
/// the rtyper does not rewrite the graph-only `ConstRefAddr` token
/// into a GCREF.
fn const_ref_addr_define_hlvalue(addr: i64, result: &Variable) -> Hlvalue {
    if FunctionGraph::concretetype_of(result) == crate::model::ConcreteType::Void {
        Hlvalue::Constant(Constant::with_concretetype(
            ConstValue::None,
            LowLevelType::Void,
        ))
    } else if matches!(result.concretetype(), Some(LowLevelType::Address)) {
        // A `FnPtrCell` / `OnceLock<fn>` static, or a harvested
        // `_alloc_flavor_ = "raw"` static, is a raw host address
        // (`llmemory.Address`), not a GCREF singleton. `raw_load`
        // keeps an int-kinded addr (`inputarg_llop_intkind_or_signed`).
        use crate::translator::rtyper::lltypesystem::lltype::_address;
        Hlvalue::Constant(Constant::with_concretetype(
            ConstValue::LLAddress(_address::IntCast(addr)),
            LowLevelType::Address,
        ))
    } else {
        Hlvalue::Constant(const_ref_gcref_constant(Some(addr)))
    }
}

/// A Void-typed operand is spelled as a Void `Constant`, never as a
/// `Variable`: `do_rename` inside `Transformer.optimize_block`
/// (jtransform.py) renames every Void var to
/// `Constant(None, lltype.Void)` before it can be read, and
/// `pairtype(Repr, VoidRepr).convert_from_to` (rmodel.py)
/// converts into Void as `inputconst(lltype.Void, None)`.
///
/// PRE-EXISTING-ADAPTATION: tolerate legacy graphs with undefined Void
/// operands. MIR's erased-call results and fieldless-enum projections now
/// emit actual ConstNone definitions: this fallback must not replace those
/// producers, because it runs after framestate and loses their provenance.
/// Remove it once the other input-graph producers and their fixtures enforce
/// the upstream defined-operand invariant, not by treating Unknown as Void.
///
/// Only Void is treated this way. A missing operand of any other kind
/// still fails loud: it names a value some op was supposed to define.
fn void_constant_for(v: &Variable) -> Option<Hlvalue> {
    matches!(
        v.concretetype.borrow().as_ref(),
        Some(crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Void)
    )
    .then(|| {
        Hlvalue::Constant(Constant::with_concretetype(
            ConstValue::None,
            crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Void,
        ))
    })
}

/// Look up the `Hlvalue` for an operand `Variable`. Surfaces a
/// fail-loud `TyperError` when the operand is undefined (every
/// referenced operand `Variable` must have been seeded by
/// [`build_value_to_variable_map`] or shadowed by
/// `build_value_to_hlvalue_map`'s const inlining).
///
/// The error message embeds the enclosing `SpaceOperation` (variant
/// name + result `Variable`) and the role of the failing argument (e.g.
/// `"lhs"`, `"rhs"`, `"base"`, `"index"`, `"value"`, `"operand"`,
/// `"args[i]"`, `"result"`) so per-graph diagnosis can locate the
/// broken op without re-traversing the graph. The required substring
/// `"undefined operand"` is preserved verbatim so the dual
/// gate's `is_known_unported` predicate (`cutover.rs`) keeps
/// matching this category.
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn lookup_operand(
    value_map: &HashMap<Variable, Hlvalue>,
    operand: &Variable,
    op: &SpaceOperation,
    arg_role: &str,
) -> Result<Hlvalue, TyperError> {
    value_map
        .get(operand)
        .cloned()
        .or_else(|| void_constant_for(operand))
        .ok_or_else(|| {
            let result_label = match op.result.as_ref() {
                Some(var) => format!("Some({var:?})"),
                None => "None".to_string(),
            };
            TyperError::message(format!(
                "translate_op: undefined operand {operand:?} as {arg_role} of {opkind} \
             (result {result_label}) — adapter invariant broken (every referenced \
             operand must be defined as a block inputarg or op result)",
                opkind = opkind_variant_name(&op.kind),
            ))
        })
}

/// RPython `SpaceOperation.args` is a mixed `Variable | Constant` list
/// (`flowspace/model.py`).  `LinkArg::Const` is already the flowspace
/// Constant — lift it as `Hlvalue::Constant` with no SSA lookup.
fn lookup_link_arg(
    value_map: &HashMap<Variable, Hlvalue>,
    operand: &LinkArg,
    op: &SpaceOperation,
    arg_role: &str,
) -> Result<Hlvalue, TyperError> {
    match operand {
        LinkArg::Value(var) => lookup_operand(value_map, var, op, arg_role),
        LinkArg::Const(c) => Ok(Hlvalue::Constant(c.clone())),
    }
}

/// `rarithmetic.intmask`: an unsigned constant stored into a signed
/// field is the signed word. Charon records unsuffixed `0` as
/// `ConstUInt`; `W_ListObject.allocated` is `isize` (`rlist.py`
/// `ll_newlist`). `positional_ctor_field_value_type` only knows tuple
/// shapes, so the fused boxing `FieldWrite` can carry `Ref(None)` even
/// when the destination is that signed field — the field name still
/// intmasks.
fn intmask_unsigned_store(
    dest_ty: &crate::model::ValueType,
    field_name: &str,
    value: Hlvalue,
) -> Hlvalue {
    let signed_dest = matches!(dest_ty, crate::model::ValueType::Int) || field_name == "allocated";
    if !signed_dest {
        return value;
    }
    let Hlvalue::Constant(c) = &value else {
        return value;
    };
    // Charon records unsuffixed `0` as `ConstUInt` and may leave
    // `concretetype` unset until a later stamp. `intmask` is the signed
    // word either way (`ll_newlist` `allocated` is Signed).
    let already_signed = matches!(
        c.concretetype,
        Some(LowLevelType::Signed)
            | Some(LowLevelType::SignedLongLong)
            | Some(LowLevelType::SignedLongLongLong)
    );
    if already_signed {
        return value;
    }
    match &c.value {
        ConstValue::Int(n) => Hlvalue::Constant(Constant::with_concretetype(
            ConstValue::Int(*n),
            LowLevelType::Signed,
        )),
        ConstValue::UInt(n) => Hlvalue::Constant(Constant::with_concretetype(
            ConstValue::Int(*n as i64),
            LowLevelType::Signed,
        )),
        ConstValue::Int128(v) if *v >= i64::MIN as i128 && *v <= i64::MAX as i128 => {
            Hlvalue::Constant(Constant::with_concretetype(
                ConstValue::Int(*v as i64),
                LowLevelType::Signed,
            ))
        }
        _ => value,
    }
}

/// Resolve the `Hlvalue` result slot for a legacy op. When the op has
/// no result (`Option::None`), allocate a fresh anonymous Variable per
/// RPython convention (every `SpaceOperation.result` slot is non-None
/// upstream — model.py:432-438; void-result ops use a throwaway
/// `Variable()`).
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn resolve_result_hlvalue(
    op: &SpaceOperation,
    value_map: &HashMap<Variable, Hlvalue>,
) -> Result<Hlvalue, TyperError> {
    match op.result.as_ref() {
        Some(var) => lookup_operand(value_map, var, op, "result"),
        None => Ok(Hlvalue::Variable(Variable::new())),
    }
}

/// Reconstruct the item `LowLevelType` from an [`OpKind::RawLoad`] /
/// [`OpKind::RawStore`] descr.  `ValueType` collapses integer widths;
/// signedness selects `Signed` vs `Unsigned`.  A Rust `u8` is
/// `rffi.UCHAR` (an unsigned `lltype.Number`), not `lltype.Char`
/// (`SomeChar`); width stays on the original `OpKind` (`itemsize`)
/// for `jtransform` `rewrite_op_raw_load` / `rewrite_op_raw_store`.
/// `_LLOpEntry.compute_result_annotation` then binds
/// `lltype_to_annotation` of this type.
fn raw_item_lltype(
    item_ty: &crate::model::ValueType,
    _itemsize: usize,
    is_item_signed: bool,
) -> Result<LowLevelType, TyperError> {
    use crate::model::ValueType;
    Ok(match item_ty {
        ValueType::Float => LowLevelType::Float,
        ValueType::SingleFloat => LowLevelType::SingleFloat,
        ValueType::Bool => LowLevelType::Bool,
        ValueType::Int128 => LowLevelType::SignedLongLongLong,
        ValueType::UInt128 => LowLevelType::UnsignedLongLongLong,
        ValueType::Unsigned => LowLevelType::Unsigned,
        ValueType::Int if is_item_signed => LowLevelType::Signed,
        ValueType::Int => LowLevelType::Unsigned,
        ValueType::Ref(_) => crate::translator::rtyper::lltypesystem::lltype::GCREF.clone(),
        ValueType::Void => LowLevelType::Void,
        ValueType::Str | ValueType::StringBuilder | ValueType::State | ValueType::Unknown => {
            return Err(TyperError::message(format!(
                "translate_op: RawLoad/RawStore item_ty {item_ty:?} has no \
                 lltype_to_annotation mapping from the descr"
            )));
        }
    })
}

/// `raw_load` TYPE. A dest stamped `Ptr(FuncType)` (`FnPtrCell::get` /
/// `OnceLock<fn>::get`) keeps that lltype so
/// `_LLOpEntry.compute_result_annotation` binds `SomePtr` while the
/// machine descr stays a signed word (`history.getkind` `'int'`).
fn raw_load_item_lltype(
    item_ty: &crate::model::ValueType,
    itemsize: usize,
    is_item_signed: bool,
    result: Option<&Variable>,
) -> Result<LowLevelType, TyperError> {
    use crate::translator::rtyper::lltypesystem::lltype::PtrTarget;
    if let Some(existing) = result.and_then(|var| var.concretetype())
        && matches!(&existing, LowLevelType::Ptr(p) if matches!(p.TO, PtrTarget::Func(_)))
    {
        return Ok(existing);
    }
    raw_item_lltype(item_ty, itemsize, is_item_signed)
}

/// Destination `PTRTYPE` for `lltype.cast_int_to_ptr(PTRTYPE, oddint)`
/// (`lltype.py`). Prefer a `Ptr` already stamped on the result Variable;
/// otherwise `valuetype_to_lltype` — `Str` → `STRPTR`,
/// `Ref` → `OBJECTPTR`, the same mapping residual results use.
fn ptrtype_from_mir_result(
    op: &SpaceOperation,
    result_ty: &crate::model::ValueType,
) -> Result<LowLevelType, TyperError> {
    if let Some(var) = op.result.as_ref()
        && let Some(LowLevelType::Ptr(_)) = var.concretetype()
    {
        return Ok(var.concretetype().expect("Ptr concretetype"));
    }
    match crate::translator::rtyper::cutover::valuetype_to_lltype(result_ty) {
        Some(ll @ LowLevelType::Ptr(_)) => Ok(ll),
        Some(other) => Err(TyperError::message(format!(
            "cast_int_to_ptr: result type {result_ty:?} maps to {other:?}, not a Ptr"
        ))),
        None => Err(TyperError::message(format!(
            "cast_int_to_ptr: result type {result_ty:?} is not a pointer"
        ))),
    }
}

/// Void-typed `Constant(PTRTYPE)` marker for `cast_int_to_ptr`.
/// `rtype_cast_int_to_ptr` takes it as `hop.inputargs(lltype.Void, …)`
/// (`rbuiltin.py`).
fn ptrtype_constant_from_result_ty(
    op: &SpaceOperation,
    result_ty: &crate::model::ValueType,
) -> Result<Hlvalue, TyperError> {
    let ptrtype = ptrtype_from_mir_result(op, result_ty)?;
    Ok(Hlvalue::Constant(Constant::with_concretetype(
        ConstValue::LowLevelType(Box::new(ptrtype)),
        LowLevelType::Void,
    )))
}

fn is_lltype_cast_int_to_ptr_path(segments: &[String]) -> bool {
    segments.last().map(String::as_str) == Some("cast_int_to_ptr")
        && segments.iter().any(|s| s == "lltype")
}

/// `_LLOpEntry.compute_result_annotation` writes
/// `lltype_to_annotation(RESULTTYPE)` onto the result Variable.  `raw_load`
/// carries RESULTTYPE as args[0] (`llop.raw_load(TYPE, addr, ofs)`), so
/// flowin re-derives it. `raw_store` is Void (`s_None`); seed that here.
fn seed_raw_item_annotation(result: &Hlvalue, lltype: LowLevelType) {
    if let Hlvalue::Variable(v) = result {
        *v.annotation.borrow_mut() = Some(Rc::new(lltype_to_annotation(lltype)));
    }
}

/// `lltype.py` `ann_malloc`: seed `SomePtr(Ptr(TYPE))` so flowin
/// `setbinding` contains the same typed pointer. TYPE is the allocated
/// container (`Array(Char)` / spill `Struct`); wrap it in `Ptr`.
#[allow(non_snake_case)]
fn seed_malloc_result_annotation(result: &Hlvalue, TYPE: LowLevelType) {
    if let Hlvalue::Variable(v) = result {
        *v.annotation.borrow_mut() = Some(Rc::new(ann_malloc_result_annotation(TYPE)));
    }
}

/// `op.args[0].value` of the rtyped `malloc` / `malloc_varsize` llop
/// (`jtransform.py _rewrite_raw_malloc`). A typed frontend emit already
/// carries `TYPE`; the scalar spill (`address.rs`
/// `raw_scalar_borrow_spills`) has none, and `CallControl::struct_layout_for`
/// sizes it from the owner string (`Tuple<i64>`).
#[allow(non_snake_case)]
fn raw_malloc_type_const(owner: &str, TYPE: &Option<LowLevelType>) -> LowLevelType {
    match TYPE {
        Some(ty) => ty.clone(),
        None => LowLevelType::Struct(Box::new(
            crate::translator::rtyper::lltypesystem::lltype::Struct::new(
                owner,
                vec![("item0".to_string(), LowLevelType::Signed)],
            ),
        )),
    }
}

/// `op.args[1].value` flags dict `_rewrite_raw_malloc` pops. Flavor is
/// always `raw` on [`OpKind::RawMalloc`]. Default `zero` / `track_allocation`
/// / `add_memory_pressure` are omitted the way `rtype_malloc` only stores
/// kwargs that were passed; leftovers stay so `UnsupportedMallocFlags` still
/// fires.
fn raw_malloc_flags_const(
    zero: bool,
    track_allocation: bool,
    add_memory_pressure: bool,
    extra_flags: &[String],
) -> ConstValue {
    let mut flags_map = indexmap::IndexMap::new();
    flags_map.insert(ConstValue::byte_str("flavor"), ConstValue::byte_str("raw"));
    if zero {
        flags_map.insert(ConstValue::byte_str("zero"), ConstValue::Bool(true));
    }
    if !track_allocation {
        flags_map.insert(
            ConstValue::byte_str("track_allocation"),
            ConstValue::Bool(false),
        );
    }
    if add_memory_pressure {
        flags_map.insert(
            ConstValue::byte_str("add_memory_pressure"),
            ConstValue::Bool(true),
        );
    }
    for name in extra_flags {
        flags_map.insert(ConstValue::byte_str(name.as_str()), ConstValue::Bool(true));
    }
    ConstValue::Dict(Arc::new(flags_map))
}

/// Map a pyre-frontend unary op name (`front::mir::unary_op_label`)
/// onto the RPython flowspace operator name
/// (`rpython/flowspace/operation.py`).
///
/// `neg` and `bool` pass through (registered upstream as
/// `add_operator('neg', 1, ..)` at line 466 and `add_operator('bool',
/// 1, ..)` at line 467).
///
/// Typed numeric / ptr / Unsigned casts have no `OpKind::UnaryOp`
/// route — the frontend routes typed casts through
/// `simple_call(<host_callable>, v)` per
/// upstream `__builtin__.int/float/bool` /
/// `lltype.cast_ptr_to_int` / `lltype.cast_int_to_ptr` /
/// `rarithmetic.intmask` / `rarithmetic.r_uint`.  Only `same_as`
/// remains on the `OpKind::UnaryOp` route, emitted by the
/// identity / source-type-unknown cast fallback and
/// dispatched by `RPythonTyper::translate_operation` to
/// `rbuiltin::rtype_same_as` (verbatim port of `rtyper.py`).
/// `same_as` is also generated by `unsimplify::split_block` Void-
/// variable recreation and the backendopt pipeline.
///
/// `not` and `deref` are the only fail-loud arms: pyre's frontend
/// eliminates both at the source (`UnOp::Not` desugar / `Deref`
/// pass-through).  Reaching either arm means a synthetic graph
/// injected the op directly.  RPython distinguishes logical `not`
/// (UNARY_NOT, lowered as `bool(operand)` + branch —
/// `flowcontext.py`) from bitwise `invert` (UNARY_INVERT —
/// `flowcontext.py` → `op.invert`); without static type info,
/// the adapter cannot discriminate, so fail-loud is the only safe
/// choice.
fn normalize_unary_op_name(source_name: &str) -> Result<String, TyperError> {
    match source_name {
        "neg" => Ok("neg".to_string()),
        // RPython `bool` is registered as a unary op at
        // `operation.py add_operator('bool', 1, ..)` and emitted
        // by `flowcontext.py UNARY_NOT` /
        // `:766-777 JUMP_IF_*_OR_POP` as the discriminator before a
        // `guessbool` fork.  Pyre emits it from
        // `model::FunctionGraph::set_branch`, which wraps every branch
        // condition in `OpKind::UnaryOp { op: "bool", .. }` before
        // installing it as the exitswitch.  Pass through unchanged.
        "bool" => Ok("bool".to_string()),
        // `invert` — PyPy `add_operator('invert', 1, .., pure=True)` at
        // `operation.py:474`, emitted by `flowcontext.py:188-191
        // UNARY_INVERT` and dispatched through
        // `RPythonTyper::translate_op`'s `"invert"` arm
        // (`rtyper.rs`) into `IntegerRepr::rtype_invert`
        // (`rint.py` → `rint.rs`). Pyre's frontend
        // emits `OpKind::UnaryOp { op: "invert", .. }` directly for the
        // integer bitwise-complement form (the case Rust's `!42_i64`
        // denotes).  Without this arm the
        // literal-int parity path Skip-classifies in the real rtyper.
        "invert" => Ok("invert".to_string()),
        // `same_as` — RPython's internal rtyper renaming op
        // (`rtyper.py:478-481`).  Defensively kept on the unary-op
        // dispatch path so the rtyper can re-enter `translate_operation`
        // on graphs that carry `same_as` from any source: identity /
        // source-type-unknown cast lowering in the frontend,
        // `unsimplify::split_block`'s
        // Void-variable recreation (`unsimplify.rs`), and the
        // backendopt pipeline's block-prefix `same_as` insertion
        // (`backendopt/constfold.rs`, `backendopt/all.rs`,
        // `removenoops.rs`, `storesink.rs`).  All other typed
        // `(source, target)` casts have no unary-op route — they
        // route through `simple_call(<host_callable>, v)` per upstream
        // `__builtin__.int/float/bool` / `lltype.cast_*` /
        // `rarithmetic.intmask` / `rarithmetic.r_uint`.
        "same_as" => Ok("same_as".to_string()),
        // `str` — RPython `add_operator('str', 1, ..)` (`operation.py`),
        // dispatched at `rtyper.rs "str" => rtype_str` into the per-repr
        // `ll_str` lowering and annotated `SomeString` (`unaryop.rs str =>
        // SomeString()`).  `front::mir`'s `format!`-chain expansion
        // (`collapse_fmt_chains`) renders each `{}` placeholder argument
        // with `OpKind::UnaryOp { op: "str", .. }` — the orthodox
        // string-build lowering (`str(arg)` ++ `ll_strconcat`) in place of
        // the graph-less `fmt::rt::Argument::new_display` chain.
        "str" => Ok("str".to_string()),
        // `abs` — `operation.py add_operator('abs', 1, dispatch=1,
        // pyfunc=abs, pure=True)`, dispatched at `rtyper.rs "abs"` into
        // `FloatRepr.rtype_abs` (`float_abs`) / `IntegerRepr.rtype_abs`.
        // The front lowers `f64::abs` to this unary op.
        "abs" => Ok("abs".to_string()),
        // `cast_float_to_int` is what `rfloat.py FloatRepr.rtype_int`
        // emits for `int(x)` on a float, so the flowspace op it stands for
        // is `int` (`operation.py add_operator('int', 1, dispatch=1,
        // pyfunc=int)`).  The front emits it for
        // `f64::to_int_unchecked::<i64>` and the float-to-int scalar cast.
        "cast_float_to_int" => Ok("int".to_string()),
        // `ord` — `operation.py add_operator('ord', 1, …)`, dispatched at
        // `rtyper.rs "ord"` into `AbstractUniCharRepr.rtype_ord` /
        // `BaseCharReprMixin.rtype_ord` (`rstr.py` `cast_unichar_to_int`
        // / `cast_char_to_int`). The front emits it for a char-source
        // integer `as` (`c as u32`).
        "ord" => Ok("ord".to_string()),
        other => Err(TyperError::missing_rtype_operation(format!(
            "normalize_unary_op_name: pyre UnaryOp `{other}` has no \
             flowspace counterpart (operation.py registers \
             `pos` / `neg` / `invert` / `bool` / `abs` / `ord` and the ported \
             `str` as unary ops, and `cast_float_to_int` stands for `int`; \
             `same_as` is rtyper's internal renaming op per \
             rtyper.py:478-481; all 13 typed cast names retired \
             across Slices A.3 / B.1 / A.4a / A.4b / A.4c — frontend \
             routes typed casts through \
             `simple_call(<host_callable>, v)` per upstream \
             `__builtin__.int/float/bool` / `lltype.cast_*` / \
             `rarithmetic.intmask` / `rarithmetic.r_uint`).  Frontend \
             must distinguish bitwise `invert` from logical `not` \
             and remove `deref` before reaching the rtyper."
        ))),
    }
}

/// Map a pyre-frontend binary op name (`front::mir::binop_label`)
/// onto the RPython flowspace operator name
/// (`rpython/flowspace/operation.py add_operator(...)`).
///
/// Rust-side identifiers (`bitand`, `bitor`, `bitxor`, `add_assign`,
/// ...) become the trailing-underscore / `inplace_*` forms RPython
/// registers and `RPythonTyper::translate_op_with_map`
/// (`rtyper.rs`) dispatches on.  Names already matching
/// RPython (`add`, `sub`, `mul`, `mod`, `lshift`, `rshift`, `lt`, ...)
/// pass through unchanged.
///
/// A bare `and` / `or` arriving here is always the *bitwise* operator:
/// `front::mir::binop_label` maps Charon `BitAnd` / `BitOr` to
/// `"and"` / `"or"` (matching the trace pipeline's blackhole handler
/// vocabulary), and rustc lowers the short-circuit `&&` / `||` forms
/// into MIR branch forks before Charon ever sees them — Python's
/// short-circuit `and`/`or` are likewise control flow upstream
/// (`operation.py:475-510` registers no such binary operator), so the
/// keyword-suffixed `and_` / `or_` names below are unambiguously the
/// bitwise registrations.
fn normalize_binop_name(source_name: &str) -> Result<String, TyperError> {
    let normalized = match source_name {
        "and" | "bitand" => "and_",
        "or" | "bitor" => "or_",
        "bitxor" => "xor",
        "add_assign" => "inplace_add",
        "sub_assign" => "inplace_sub",
        "mul_assign" => "inplace_mul",
        "div_assign" => "inplace_div",
        "mod_assign" => "inplace_mod",
        "bitand_assign" => "inplace_and",
        "bitor_assign" => "inplace_or",
        "bitxor_assign" => "inplace_xor",
        "lshift_assign" => "inplace_lshift",
        "rshift_assign" => "inplace_rshift",
        other => other,
    };
    Ok(normalized.to_string())
}

/// Translate a single legacy `model::SpaceOperation` into zero or more
/// `flowspace::SpaceOperation`s.
///
/// Returns `Ok(Vec::new())` when the op is **fully consumed by other
/// adapter infrastructure** — `OpKind::Input` (handled by block
/// topology assembly, where the result `Variable` becomes a
/// `block.inputargs` entry) and `OpKind::ConstInt` / `ConstFloat`
/// (inlined by the `value_map` const-folding path at every consuming
/// op's args site, mirrored in tests by `build_value_to_hlvalue_map`).
///
/// Returns `Err(TyperError)` for variants that are not yet lowered.
/// The error message names the specific variant so the dual-gate
/// failure cleanly identifies which unported variant it hit.
/// Format `op.result` for diagnostic messages.  Renders the result
/// `Variable`'s identity name directly through its `Display`
/// (`Variable.__repr__`, the `{_name}{_nr}` shape) so fail-loud
/// output stays readable without a backing-slot projection.
fn fmt_op_result(op: &SpaceOperation) -> String {
    match op.result.as_ref() {
        Some(var) => format!("Some({var})"),
        None => "None".to_string(),
    }
}

/// `true` iff `kind` is a 0-arg unit-variant transparent ctor
/// (`StepResult::Continue`, `LoopResult::Done`, …) that [`translate_op`]
/// pre-folds to a `Constant` and emits no `FlowspaceOp` (the unit-variant
/// guard at the top of `translate_op`).
///
/// [`op_canraise`] and [`translate_op`] consult the SAME predicate —
/// `op_canraise` is false exactly when `translate_op` emits no op.
fn is_elided_unit_variant_ctor(kind: &OpKind) -> bool {
    if let OpKind::Call {
        target:
            crate::model::CallTarget::SyntheticTransparentCtor {
                name, owner_path, ..
            },
        args,
        ..
    } = kind
        && args.is_empty()
    {
        let mut segments = owner_path.clone();
        segments.push(name.clone());
        return crate::translator::rtyper::unit_variant_fold::is_synthetic_unit_variant_path(
            &segments,
        );
    }
    false
}

/// A fixed-size Rust array aggregate emitted by `front::mir`.
///
/// The semantic/legacy graph keeps the exact `Array` transparent-ctor plus
/// `__pos_i` field writes required by legacy code generation and format-array
/// recognizers.  The RPython annotator has no distinct Rust array class:
/// arrays, slices, and Vec values are list-shaped.  The block adapter therefore
/// reconstructs this source aggregate as one `newlist(items...)` operation
/// while leaving the original model graph untouched.
fn is_array_aggregate_ctor(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::Call {
            target: crate::model::CallTarget::SyntheticTransparentCtor {
                name,
                owner_path,
                ..
            },
            ..
        } if owner_path.is_empty()
            && majit_ir::descr::strip_instantiation_suffix(name) == "Array"
    )
}

/// An array aggregate rebuilt as `newlist`: its items in position order,
/// and the index of the block operation the `newlist` replaces.
struct ArrayAggregate {
    items: Vec<Variable>,
    at: usize,
}

/// The items of the array built by the ctor at `ctor_at`, whose result
/// is `array`.  The front may compute an item after the ctor and before
/// its `__pos_i` write (`ctor_ccharp_field_store` `narrow_root` emits
/// `cast_instance` there; `rclass.py` `InstanceRepr.rtype_setattr`
/// `convertvar`), so `newlist` takes the place of the last write.  A
/// missing or repeated position declines.
fn array_aggregate_items(
    operations: &[SpaceOperation],
    ctor_at: usize,
    array: &Variable,
) -> Option<ArrayAggregate> {
    let mut by_index = Vec::new();
    let mut at = ctor_at;
    for (op_index, op) in operations.iter().enumerate() {
        if let OpKind::FieldWrite {
            base, field, value, ..
        } = &op.kind
            && base.id() == array.id()
        {
            let index = field.name.strip_prefix("__pos_")?.parse::<usize>().ok()?;
            by_index.push((index, value.as_variable()?.clone()));
            at = at.max(op_index);
        }
    }
    by_index.sort_by_key(|(index, _)| *index);
    for (expected, (actual, _)) in by_index.iter().enumerate() {
        if *actual != expected {
            return None;
        }
    }
    Some(ArrayAggregate {
        items: by_index.into_iter().map(|(_, value)| value).collect(),
        at,
    })
}

/// A shaped Rust tuple aggregate emitted by `front::mir`: the
/// `Tuple<A,B,..>` transparent ctor followed by its `__pos_i` writes.
///
/// A Rust tuple is an RPython tuple: `newtuple(items...)` builds a
/// `SomeTuple` (`annotator/unaryop.py`), `t[i]` reads an item and the
/// rtyper lowers both through `TupleRepr` (`rtyper/rtuple.py`).  As with
/// [`is_array_aggregate_ctor`], only this flowspace view is rebuilt; the
/// semantic graph keeps the ctor and writes for legacy code generation.
fn tuple_aggregate_shape(kind: &OpKind) -> Option<&str> {
    match kind {
        OpKind::Call {
            target:
                crate::model::CallTarget::SyntheticTransparentCtor {
                    name, owner_path, ..
                },
            args,
            ..
        } if owner_path.is_empty()
            && args.is_empty()
            && majit_ir::descr::is_shaped_tuple_name(name) =>
        {
            Some(name.as_str())
        }
        _ => None,
    }
}

/// A tuple aggregate rebuilt as `newtuple`: its items in position order,
/// and the index of the block operation the `newtuple` replaces.
struct TupleAggregate {
    items: Vec<crate::model::LinkArg>,
    at: usize,
}

/// The items of the tuple `shape` built by the ctor at `ctor_at`, whose
/// result is `tuple`.  The front computes an item after the ctor and
/// before its `__pos_i` write, so `newtuple` takes the place of the last
/// write.  The front skips the write of a zero-sized `()` item, whose value
/// is `None`; any other missing or repeated position declines.
fn tuple_aggregate_items(
    operations: &[SpaceOperation],
    ctor_at: usize,
    tuple: &Variable,
    shape: &str,
) -> Option<TupleAggregate> {
    let inner = shape.strip_prefix("Tuple<")?.strip_suffix('>')?;
    let spellings = crate::front::mir::split_top_level_type_args(inner);
    let mut items: Vec<Option<crate::model::LinkArg>> = vec![None; spellings.len()];
    let mut at = ctor_at;
    for (op_index, op) in operations.iter().enumerate() {
        if let OpKind::FieldWrite {
            base, field, value, ..
        } = &op.kind
            && base.id() == tuple.id()
        {
            let index = field.name.strip_prefix("__pos_")?.parse::<usize>().ok()?;
            let slot = items.get_mut(index)?;
            if slot.is_some() {
                return None;
            }
            *slot = Some(value.clone());
            at = at.max(op_index);
        }
    }
    let items = items
        .into_iter()
        .zip(spellings)
        .map(|(item, spelling)| {
            item.or_else(|| {
                (spelling == "()")
                    .then(|| crate::model::LinkArg::Const(Constant::new(ConstValue::None)))
            })
        })
        .collect::<Option<Vec<_>>>()?;
    Some(TupleAggregate { items, at })
}

/// FatData+FatLen/FatMeta FieldWrite pairs formed in order between
/// adjacent halves on one `(base, field.name)` whose layout spelling is
/// a `&[u8]` window or a fat `&dyn Trait`. Rebuilt as `newtuple(data,
/// metadata)` then `setattr` (`rtuple.py` `TupleRepr.newtuple`,
/// `rclass.py` `InstanceRepr.setfield`). A `FieldRead` or ordinary write
/// of the same field name, or any side-effecting op, drops open halves;
/// the caller rejects a half left without its partner.
struct WindowFieldWritePair {
    at: usize,
    data_at: usize,
    len_at: usize,
    base: Variable,
    field: crate::model::FieldDescriptor,
    data: crate::model::LinkArg,
    data_ty: crate::model::ValueType,
    len: crate::model::LinkArg,
    len_ty: crate::model::ValueType,
}

fn window_field_write_pairs(
    operations: &[SpaceOperation],
    is_window_field: &dyn Fn(&crate::model::FieldDescriptor) -> bool,
) -> Vec<WindowFieldWritePair> {
    type StoredHalf = (
        usize,
        Variable,
        crate::model::FieldDescriptor,
        crate::model::LinkArg,
        crate::model::ValueType,
    );
    struct Partial {
        base_id: u64,
        name: String,
        data: Option<StoredHalf>,
        len: Option<StoredHalf>,
    }
    fn start_partial(base_id: u64, name: String, is_data: bool, stored: StoredHalf) -> Partial {
        let mut entry = Partial {
            base_id,
            name,
            data: None,
            len: None,
        };
        if is_data {
            entry.data = Some(stored);
        } else {
            entry.len = Some(stored);
        }
        entry
    }
    fn complete_pair(partial: Partial) -> WindowFieldWritePair {
        let (data_at, data_base, data_field, data, data_ty) =
            partial.data.expect("complete_pair requires both halves");
        let (len_at, _, _, len, len_ty) = partial.len.expect("complete_pair requires both halves");
        WindowFieldWritePair {
            at: data_at.max(len_at),
            data_at,
            len_at,
            base: data_base,
            field: data_field,
            data,
            data_ty,
            len,
            len_ty,
        }
    }
    let mut open: Vec<Partial> = Vec::new();
    let mut completed: Vec<WindowFieldWritePair> = Vec::new();
    for (op_index, op) in operations.iter().enumerate() {
        match &op.kind {
            OpKind::FieldWrite {
                base,
                field,
                value,
                ty,
            } => {
                let same_key = |p: &Partial| p.base_id == base.id() && p.name == field.name;
                match field.vec_part {
                    Some(crate::model::VecFieldPart::FatData)
                    | Some(crate::model::VecFieldPart::FatLen)
                    | Some(crate::model::VecFieldPart::FatMeta)
                        if is_window_field(field) =>
                    {
                        let is_data =
                            matches!(field.vec_part, Some(crate::model::VecFieldPart::FatData));
                        let stored = (
                            op_index,
                            base.clone(),
                            field.clone(),
                            value.clone(),
                            ty.clone(),
                        );
                        if let Some(idx) = open.iter().position(same_key) {
                            let half_filled = if is_data {
                                open[idx].data.is_some()
                            } else {
                                open[idx].len.is_some()
                            };
                            if half_filled {
                                open.remove(idx);
                                open.push(start_partial(
                                    base.id(),
                                    field.name.clone(),
                                    is_data,
                                    stored,
                                ));
                            } else if is_data {
                                open[idx].data = Some(stored);
                                if open[idx].len.is_some() {
                                    completed.push(complete_pair(open.remove(idx)));
                                }
                            } else {
                                open[idx].len = Some(stored);
                                if open[idx].data.is_some() {
                                    completed.push(complete_pair(open.remove(idx)));
                                }
                            }
                        } else {
                            open.push(start_partial(
                                base.id(),
                                field.name.clone(),
                                is_data,
                                stored,
                            ));
                        }
                    }
                    _ => {
                        open.retain(|p| p.name != field.name);
                    }
                }
            }
            OpKind::FieldRead { field, .. } => {
                open.retain(|p| p.name != field.name);
            }
            _ => {
                if !crate::inline::can_remove_op(&op.kind) {
                    open.clear();
                }
            }
        }
    }
    completed
}

/// `rclass.py` `InstanceRepr.setfield`: setattr of `field` on `base`,
/// narrowing to the variant class when `owner_root`'s parent is an enum
/// base.
fn setattr_instance_field(
    base_hl: Hlvalue,
    field: &crate::model::FieldDescriptor,
    value_hl: Hlvalue,
    result: Hlvalue,
    call_registry: &crate::translator::rtyper::call_registry::CallRegistry,
) -> Result<Vec<FlowspaceOp>, TyperError> {
    let name = Hlvalue::Constant(Constant::new(ConstValue::byte_str(&field.name)));
    let variant_owner = field.owner_root.as_deref().filter(|root| {
        let Some((parent, _)) = root.rsplit_once("::") else {
            return false;
        };
        call_registry
            .bookkeeper()
            .struct_fields
            .borrow()
            .as_ref()
            .is_some_and(|reg| reg.is_enum_base(parent))
    });
    if let Some(owner) = variant_owner {
        // First mint through [`Bookkeeper::getuniqueclassdef_for_enum_variant`]
        // (`intern_enum_variant_host`), the same order
        // [`enum_payload_getattr_ops`] uses: intern_class_by_qualname
        // first-mint-wins would otherwise freeze Continue/Break without
        // the enum parent (`classdesc.py` `ClassDef.commonbase`).
        let parts = crate::model::split_qualified_path(owner);
        if let Some((variant, root_parts)) = parts.split_last()
            && !root_parts.is_empty()
        {
            let enum_root = root_parts.join("::");
            call_registry
                .bookkeeper()
                .getuniqueclassdef_for_enum_variant(&enum_root, variant)
                .map_err(|err| {
                    TyperError::message(format!(
                        "enum payload {owner}.{}: {}",
                        field.name,
                        err.msg.unwrap_or_default()
                    ))
                })?;
        }
        let callable_host = HOST_ENV
            .lookup_builtin(crate::runtime_names::shims::CAST_INSTANCE)
            .ok_or_else(|| {
                TyperError::message(
                    "__cast_instance_intrinsic missing from HOST_ENV bootstrap".to_string(),
                )
            })?;
        let narrowed = Hlvalue::Variable(Variable::new());
        return Ok(vec![
            FlowspaceOp::new(
                "simple_call",
                vec![
                    Hlvalue::Constant(Constant::new(ConstValue::HostObject(callable_host))),
                    base_hl,
                    Hlvalue::Constant(Constant::new(ConstValue::byte_str(owner))),
                ],
                narrowed.clone(),
            ),
            FlowspaceOp::new("setattr", vec![narrowed, name, value_hl], result),
        ]);
    }
    if let Some(owner) = header_owner_for_projected_header_field(field, call_registry) {
        let callable_host = HOST_ENV
            .lookup_builtin(crate::runtime_names::shims::CAST_INSTANCE)
            .ok_or_else(|| {
                TyperError::message(
                    "__cast_instance_intrinsic missing from HOST_ENV bootstrap".to_string(),
                )
            })?;
        let narrowed = Hlvalue::Variable(Variable::new());
        return Ok(vec![
            FlowspaceOp::new(
                "simple_call",
                vec![
                    Hlvalue::Constant(Constant::new(ConstValue::HostObject(callable_host))),
                    base_hl,
                    Hlvalue::Constant(Constant::new(ConstValue::byte_str(owner))),
                ],
                narrowed.clone(),
            ),
            FlowspaceOp::new("setattr", vec![narrowed, name, value_hl], result),
        ]);
    }
    Ok(vec![FlowspaceOp::new(
        "setattr",
        vec![base_hl, name, value_hl],
        result,
    )])
}

/// `model.rs nest_inline_leaf` / `fuse_boxing_alloc` keep the offset-0
/// `PyObject` header owner on `ob_type` / `w_class` leaf stores and reads
/// (`heaptracker.all_fielddescrs` / `Struct._first_struct`). Cast the
/// subclass instance to that header owner before `getattr` / `setattr` so
/// `rclass` emits `getfield` / `setfield` against `PyObject` rather than
/// minting a bare `ob_type` / `w_class` field on the subclass STRUCT.
fn header_owner_for_projected_header_field<'a>(
    field: &'a crate::model::FieldDescriptor,
    call_registry: &crate::translator::rtyper::call_registry::CallRegistry,
) -> Option<&'a str> {
    if !matches!(field.name.as_str(), "ob_type" | "w_class") {
        return None;
    }
    let owner = field.owner_root.as_deref()?;
    let leaf = owner.rsplit("::").next().unwrap_or(owner);
    if leaf != "PyObject" {
        return None;
    }
    let known = call_registry
        .bookkeeper()
        .struct_fields
        .borrow()
        .as_ref()
        .is_some_and(|reg| reg.fields.contains_key(owner) || reg.fields.contains_key(leaf));
    known.then_some(owner)
}

/// `true` iff `kind` is `front::mir`'s synthetic function-item constant
/// define-op (`Call(["__fn_const", <real path>...])`).  Like
/// [`crate::model::is_str_const_define`], this is a constant carrier rather than a
/// flowspace call operation.
fn is_fn_const_define(kind: &OpKind) -> bool {
    match kind {
        OpKind::Call { target, args, .. } if args.is_empty() => {
            crate::model::fn_const_segments(target).is_some()
        }
        _ => false,
    }
}

/// `true` iff `kind` is `front::mir`'s synthetic prebuilt-constant-array
/// define-op (`Call(["__const_int_array", <i0>, <i1>, …])`,
/// `fold_named_const_int_array_global`).  A module-level constant array
/// is carried as a bare `Constant(list)` SSA value, so the pre-pass
/// ([`legacy_const_define_hlvalue`]) folds the op to that Constant and
/// [`translate_op`] emits nothing — same contract as
/// [`crate::model::is_str_const_define`].
fn is_const_int_array_define(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::Call {
            target: crate::model::CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } if args.is_empty() && segments.len() >= 2 && segments[0] == "__const_int_array"
    )
}

/// Decode the baked integers of a `__const_int_array` define-op's
/// segments (`["__const_int_array", "0", "2", …]`) into the
/// `ConstValue::Int` element list.  `None` if any segment past the tag
/// fails to parse (a malformed synthesis) or the op is not the
/// define-op shape.
fn const_int_array_items(kind: &OpKind) -> Option<Vec<ConstValue>> {
    let OpKind::Call {
        target: crate::model::CallTarget::FunctionPath { segments, .. },
        ..
    } = kind
    else {
        return None;
    };
    segments
        .get(1..)?
        .iter()
        .map(|s| s.parse::<i64>().ok().map(ConstValue::Int))
        .collect()
}

/// `true` iff `kind` is `front::mir`'s synthetic prebuilt-string-array
/// define-op (`Call(["__const_str_array", <s0>, <s1>, …])`,
/// `fold_named_const_str_array_global`). Same Constant(list) contract as
/// [`is_const_int_array_define`].
fn is_const_str_array_define(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::Call {
            target: crate::model::CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } if args.is_empty() && segments.len() >= 2 && segments[0] == "__const_str_array"
    )
}

fn const_str_array_items(kind: &OpKind) -> Option<Vec<ConstValue>> {
    let OpKind::Call {
        target: crate::model::CallTarget::FunctionPath { segments, .. },
        ..
    } = kind
    else {
        return None;
    };
    Some(
        segments
            .get(1..)?
            .iter()
            .map(|s| ConstValue::ByteStr(s.clone().into_bytes()))
            .collect(),
    )
}

fn is_const_prebuilt_array_define(kind: &OpKind) -> bool {
    is_const_int_array_define(kind) || is_const_str_array_define(kind)
}

fn const_prebuilt_array_items(kind: &OpKind) -> Option<Vec<ConstValue>> {
    const_int_array_items(kind).or_else(|| const_str_array_items(kind))
}

/// The pure, non-raising flowspace opname a `core::<family>::<leaf>`
/// method-call bridge lowers to in [`translate_op`], or `None` when the
/// path is not such a bridge.  The single source of truth shared by
/// [`translate_op`] (which emits the op) and [`op_canraise`] (which must
/// agree the emitted op closes no exception edge), so the two tables
/// cannot drift.  `core::cmp::{min,max}` is deliberately excluded: it
/// lowers to a `simple_call(<builtin>)` that keeps the ordinary raising
/// `CallOp` classification.
fn nonraising_core_bridge_opname(segments: &[String], arg_count: usize) -> Option<&str> {
    if segments.len() < 3 || segments[0] != "core" {
        return None;
    }
    let family = segments[1].as_str();
    let leaf = segments[segments.len() - 1].as_str();
    match (family, leaf) {
        // Rich comparisons map to the like-named flowspace op; plain
        // comparisons carry an empty `canraise` (operation.py).
        ("cmp", "eq" | "ne" | "lt" | "le" | "gt" | "ge") if arg_count == 2 => Some(leaf),
        ("slice", "len") if arg_count == 1 => Some("len"),
        ("slice", "iter") if arg_count == 1 => Some("iter"),
        // `wrapping_mul` / `wrapping_sub` are the Rust spelling of
        // upstream's plain `*` / `-` (lltype `int_mul` / `int_sub`
        // wrap); the plain `mul` / `sub` ops raise nothing.
        ("num", "wrapping_mul") if arg_count == 2 => Some("mul"),
        ("num", "wrapping_sub") if arg_count == 2 => Some("sub"),
        _ => None,
    }
}

/// `true` iff `segments` is the `core::slice::<Impl>::reverse` FunctionPath
/// that `front::mir` emits for a Rust `slice.reverse()` call (which has no
/// source body to register).  Unlike the bridge ops above, `reverse` has no
/// rtyper *operator* arm, so it is routed in [`translate_op`] to the
/// `getattr` + `simple_call` *method* shape that reaches
/// `FixedSizeListRepr.rtype_method("reverse")` (`rlist.py`
/// `rtype_method_reverse` → `ll_reverse`).  Shared with [`op_canraise`],
/// which classifies the originating Call non-raising
/// (`rlist.py hop.exception_cannot_occur()`).
fn is_slice_reverse_segments(segments: &[String]) -> bool {
    segments.len() == 4
        && segments[0] == "core"
        && segments[1] == "slice"
        && segments[2] == "<Impl>"
        && segments[3] == "reverse"
}

/// Residual `MutexGuard::deref` / `deref_mut`. Looking inside lifts
/// lock_api internals as FunctionPaths with no CallRegistry entry.
/// Identity of the guard (`same_as`): intern of the guard is the
/// locked payload (`unaryop.py` `SomeInstance.getattr` of a
/// transparent wrapper).
fn is_mutex_guard_deref_segments(segments: &[String]) -> bool {
    let segs: Vec<&str> = segments
        .iter()
        .map(String::as_str)
        .filter(|seg| !crate::front::mir::is_trait_impl_identity_segment(seg))
        .collect();
    let n = segs.len();
    n >= 2
        && (segs[n - 1] == "deref" || segs[n - 1] == "deref_mut")
        && segs.iter().any(|s| *s == "MutexGuard")
}

/// `Vec::with_capacity(n)` / `Vec::new()` (Rust MIR `vec::Vec::{with_capacity,
/// new}`) — the resizable-list constructor. Routed in [`translate_op`] to the
/// `newlist` operation with no element args, the shape `rtype_newlist`
/// (`rlist.py`) lowers through `newlist(llops, r_list, [])`.
///
/// The capacity operand is dropped: upstream keeps a size hint only through
/// `objectmodel.newlist_hint` (`objectmodel.py`), whose
/// `rtype_newlist(hop, v_sizehint)` path our `rtype_newlist` does not take —
/// the hint is an allocation optimization, not a semantic difference, so an
/// empty `newlist` is the faithful lowering of both constructors.
///
/// Recognizing the constructor is what lets [`is_vec_push_segments`] and
/// [`is_slice_reverse_segments`] work at all: they emit `getattr(recv, ...)`
/// method shapes that require the receiver to annotate as a `SomeList`. While
/// the constructor stayed a residual host call its result was the
/// classdef-less opaque `SomeInstance` that `foreign_container_ctor` types,
/// and the `getattr` against it aborted annotation.
///
/// Like [`is_vec_push_segments`], this recognizer fires only on the
/// `CallTarget::FunctionPath` shape, which is complete for the foreign `vec`
/// crate: `front::mir::impl_method_owner` cannot resolve `vec::Vec` to a
/// classdef-bound owner, so every constructor call arrives as these segments.
fn is_vec_ctor_segments(segments: &[String]) -> bool {
    segments.len() == 3
        && segments[0] == "vec"
        && segments[1] == "Vec"
        && (segments[2] == "with_capacity" || segments[2] == "new")
}

/// `pyre_interpreter::builtins::try_pyobject_vec_with_capacity(sizehint)` is
/// the Rust source spelling of RPython's `objectmodel.newlist_hint(sizehint)`.
///
/// The helper is deliberately an opaque source-translation boundary, just as
/// upstream's function is handled by an ExtRegistryEntry instead of tracing
/// its Python body.  Its ordinary interpreter body still performs the
/// fallible Rust reservation; translated callers take this exact path into
/// `rtype_newlist_hint` and therefore retain both the capacity hint and the
/// MemoryError edge.
fn is_runtime_newlist_hint_segments(segments: &[String]) -> bool {
    segments.len() >= 2
        && segments[segments.len() - 2] == "builtins"
        && segments[segments.len() - 1] == "try_pyobject_vec_with_capacity"
}

/// `alloc::vec::from_elem(elem, count)` (Rust MIR `vec![elem; count]`) —
/// the repeated resizable-list constructor.  Routed in [`translate_op`] to
/// `newlist(elem)` + `mul(list, count)`, the same `[a] * b` shape that
/// `transform_allocate` (`transform.py`) collapses to
/// `alloc_and_set` and `rtype_alloc_and_set` (`rlist.py`) lowers
/// through `ll_alloc_and_set` (`rlist.py`).
///
/// Charon emits this call as `alloc::vec::from_elem`, while the constructor
/// recognizer above omits the foreign crate prefix. Match the trailing
/// `vec::from_elem` spelling defensively, but require the exact two-argument
/// `(elem, count)` shape.
fn is_vec_from_elem_segments(segments: &[String], arg_count: usize) -> bool {
    segments.len() >= 2
        && segments[segments.len() - 2] == "vec"
        && segments[segments.len() - 1] == "from_elem"
        && arg_count == 2
}

/// `Vec::push(l, item)` (Rust MIR `vec::Vec::push`) — the resizable-list
/// append. Routed to the resized `ListRepr.rtype_method("append")`
/// (`rlist.py:185`) via the `getattr(recv, "append") + simple_call` method
/// shape, exactly like [`is_slice_reverse_segments`]; the Rust method name
/// `push` maps to the RPython list method `append`.
///
/// This recognizer fires only on the `CallTarget::FunctionPath` shape, and
/// that is complete: `vec::Vec` is a foreign type with no extracted LLBC ADT,
/// so `front::mir::impl_method_owner` cannot resolve it to a classdef-bound
/// owner and returns `None`, which forces every `Vec::push` call to the
/// `[vec, Vec, push]` FunctionPath segments rather than `CallTarget::Method`.
/// The generic Method arm (which would `getattr(recv, "push")` against a list
/// that has no `push`) is therefore unreachable for it — only user-defined
/// classdef-bound receivers route through Method.
fn is_vec_push_segments(segments: &[String]) -> bool {
    segments.len() == 3 && segments[0] == "vec" && segments[1] == "Vec" && segments[2] == "push"
}

/// `Vec::deref` / `as_slice` (Rust MIR `vec::Vec::deref`) — a view of
/// the same header. `same_as` keeps the receiver's list / RustVec
/// annotation so a following `<[T]>::to_vec` sees that lattice value.
fn is_vec_deref_segments(segments: &[String]) -> bool {
    (segments.len() == 3 && segments[0] == "vec" && segments[1] == "Vec" && segments[2] == "deref")
        || (segments.len() == 2 && segments[0] == "Vec" && segments[1] == "deref")
}

/// `RDict::insert` / `RDict::get` / `RDict::get_value` (`rordereddict.py`
/// `ll_dict_setitem_with_hash` / `ll_dict_get`). `get_value` is the Copy
/// spelling of `.get(key, None)` (`AbstractTypedStrategy.getitem`);
/// `rtype_method_get` still emits `ll_dict_get`. The owner segment is the
/// type; `unspecialized_leaf` sees through the monomorphized copy. The
/// hash in the leaf is not part of the match (`get_value_with_hash` stays
/// a body).
pub(crate) fn rdict_type_leaf(seg: &str) -> bool {
    let leaf = seg.rsplit("::").next().unwrap_or(seg);
    leaf == "RDict" || leaf.starts_with("RDict<")
}

fn rdict_insert_or_get_leaf(segments: &[String]) -> Option<&str> {
    if segments.len() < 3 || !rdict_type_leaf(&segments[segments.len() - 2]) {
        return None;
    }
    let leaf = crate::front::clause_spec::unspecialized_leaf(segments.last()?);
    match leaf {
        "insert" => Some("insert"),
        // `rordereddict.py rtype_method_get` → `ll_dict_get`.
        "get" | "get_value" => Some("get"),
        _ => None,
    }
}

fn rdict_insert_or_get_method(
    name: &str,
    receiver_root: Option<&str>,
    resolved_path: Option<&crate::parse::CallPath>,
) -> Option<&'static str> {
    let leaf = match name {
        "insert" => "insert",
        "get" | "get_value" => "get",
        _ => return None,
    };
    let root_is_rdict = receiver_root.is_some_and(rdict_type_leaf);
    let path_is_rdict = resolved_path.is_some_and(|path| {
        path.segments
            .len()
            .checked_sub(2)
            .is_some_and(|i| rdict_type_leaf(&path.segments[i]))
    });
    (root_is_rdict || path_is_rdict).then_some(leaf)
}

fn emit_rdict_insert_or_get(
    leaf: &str,
    arg_hls: Vec<Hlvalue>,
    result: Hlvalue,
) -> Result<Vec<FlowspaceOp>, TyperError> {
    if leaf == "get" {
        if arg_hls.len() != 2 {
            return Err(TyperError::message(format!(
                "RDict::get requires exactly two args (receiver, key), got {}",
                arg_hls.len()
            )));
        }
        let mut iter = arg_hls.into_iter();
        let receiver = iter
            .next()
            .ok_or_else(|| TyperError::message("RDict::get requires a receiver arg".to_string()))?;
        let key = iter
            .next()
            .ok_or_else(|| TyperError::message("RDict::get requires a key arg".to_string()))?;
        let bound_method = Hlvalue::Variable(Variable::new());
        return Ok(vec![
            FlowspaceOp::new(
                "getattr",
                vec![
                    receiver,
                    Hlvalue::Constant(Constant::new(ConstValue::byte_str("get"))),
                ],
                bound_method.clone(),
            ),
            FlowspaceOp::new("simple_call", vec![bound_method, key], result),
        ]);
    }
    if arg_hls.len() != 3 {
        return Err(TyperError::message(format!(
            "RDict::insert requires exactly three args \
             (receiver, key, value), got {}",
            arg_hls.len()
        )));
    }
    let mut iter = arg_hls.into_iter();
    let receiver = iter
        .next()
        .ok_or_else(|| TyperError::message("RDict::insert requires a receiver arg".to_string()))?;
    let key = iter
        .next()
        .ok_or_else(|| TyperError::message("RDict::insert requires a key arg".to_string()))?;
    let value = iter
        .next()
        .ok_or_else(|| TyperError::message("RDict::insert requires a value arg".to_string()))?;
    let bound_method = Hlvalue::Variable(Variable::new());
    Ok(vec![
        FlowspaceOp::new(
            "getattr",
            vec![
                receiver,
                Hlvalue::Constant(Constant::new(ConstValue::byte_str("insert"))),
            ],
            bound_method.clone(),
        ),
        FlowspaceOp::new("simple_call", vec![bound_method, key, value], result),
    ])
}

/// `Vec::extend_from_slice(l, slice)` (Rust MIR `vec::Vec::extend_from_slice`)
/// — appends every element of `slice` to the resizable list. Routed to the
/// resized `ListRepr.rtype_method("extend")` (`rlist.py`) via the
/// `getattr(recv, "extend") + simple_call` method shape, exactly like
/// [`is_vec_push_segments`]; the Rust method name `extend_from_slice` maps to
/// the RPython list method `extend` (whose argument is the slice, a
/// non-resized list — `list_method_extend` takes the list-list path).
fn is_vec_extend_from_slice_segments(segments: &[String]) -> bool {
    segments.len() == 3
        && segments[0] == "vec"
        && segments[1] == "Vec"
        && segments[2] == "extend_from_slice"
}

/// `Vec::set_len(l, n)` (Rust MIR `vec::Vec::set_len` /
/// `alloc::vec::<Impl>::set_len`) — write the list length.
///
/// Routed to `setattr(l, "len", n)`, the same `l.length = n` store
/// `_ll_list_resize_really` (`rlist.py`) performs on the header. The
/// raw `RustVec` field is `len`; `RustVecRepr.rtype_setattr` lowers
/// that setattr to `setfield`. `op_canraise` is false: the store
/// raises nothing (`setattr` in `operation.py`).
fn is_vec_set_len_segments(segments: &[String]) -> bool {
    match segments {
        [a, b, c, leaf]
            if a == "alloc" && b == "vec" && (c == "<Impl>" || c == "Vec") && leaf == "set_len" =>
        {
            true
        }
        [a, b, leaf] if a == "vec" && b == "Vec" && leaf == "set_len" => true,
        _ => false,
    }
}

/// `Vec::truncate(l, n)` is `del l[min(n, len(l)):]`. Rust is a no-op when
/// `n > len`; startonly `ll_listdelslice_startonly` would grow via
/// `_ll_list_resize_le` once the debug `ll_assert(start <= len)` is gone.
fn is_vec_truncate_segments(segments: &[String]) -> bool {
    match segments {
        [a, b, c, leaf]
            if a == "alloc"
                && b == "vec"
                && (c == "<Impl>" || c == "Vec")
                && leaf == "truncate" =>
        {
            true
        }
        [a, b, leaf] if a == "vec" && b == "Vec" && leaf == "truncate" => true,
        _ => false,
    }
}

/// `Vec::clear(l)` is `Vec::truncate(l, 0)` (`ll_listdelslice_startonly`).
fn is_vec_clear_segments(segments: &[String]) -> bool {
    match segments {
        [a, b, c, leaf]
            if a == "alloc" && b == "vec" && (c == "<Impl>" || c == "Vec") && leaf == "clear" =>
        {
            true
        }
        [a, b, leaf] if a == "vec" && b == "Vec" && leaf == "clear" => true,
        _ => false,
    }
}

/// Synthetic marker the MIR drain rewrite plants for a dropped
/// `Vec::drain(v, a..b)` (`__delslice_range`, same channel as `__getslice_range`).
fn is_delslice_range_marker(segments: &[String]) -> bool {
    is_getslice_marker(segments, "__delslice_range")
}

/// `del l[min(n, len(l)):]` (`decompose_slice_args` `"startonly"` when
/// stop is constant `None`). `len` then builtin `min` (`builtin_min` /
/// `rtype_builtin_min` / `ll_min`, same `simple_call` as `core::cmp::min`)
/// then `delslice`.
fn vec_truncate_delslice(
    receiver: Hlvalue,
    new_len: Hlvalue,
    result: Hlvalue,
) -> Result<Vec<FlowspaceOp>, TyperError> {
    let builtin = HOST_ENV
        .lookup_builtin("min")
        .ok_or_else(|| TyperError::message("builtin `min` missing from HOST_ENV".to_string()))?;
    let cur_len = Hlvalue::Variable(Variable::new());
    let start = Hlvalue::Variable(Variable::new());
    Ok(vec![
        FlowspaceOp::new("len", vec![receiver.clone()], cur_len.clone()),
        FlowspaceOp::new(
            "simple_call",
            vec![
                Hlvalue::Constant(Constant::new(ConstValue::HostObject(builtin))),
                new_len,
                cur_len,
            ],
            start.clone(),
        ),
        FlowspaceOp::new(
            "delslice",
            vec![
                receiver,
                start,
                Hlvalue::Constant(Constant::new(ConstValue::None)),
            ],
            result,
        ),
    ])
}

// `<Vec<T> as Index<usize>>::index` (Rust MIR `v[i]` / `vec::Vec::index`).
//
// RPython writes the same operation as `lst[i]`:
// `pairtype(AbstractBaseListRepr, IntegerRepr).rtype_getitem` (`rlist.py`)
// → `ll_getitem_nonneg` / `ll_getitem`. A Rust `Vec` is the raw header
// `RustVecRepr`; `rtype_getitem` calls `ll_vec_getitem_fast` and
// `exception_cannot_occur` (out-of-bounds is a panic, not a raised
// `IndexError`). Routed to the same flowspace `getitem` that
// [`OpKind::ArrayRead`] and [`rust_vec_helper_ops`] `VecOp::GetItem`
// already emit, so pairtype dispatch (`RustVecRepr`, `IntegerRepr`,
// `"getitem"`) is the one lowering.
//
// The foreign `vec` crate has no classdef, so the call arrives as
// `CallTarget::FunctionPath` (`front::mir::impl_method_owner` returns
// `None`). Every `Index<I>` shares this path; a Range index is rewritten
// by `front::slice_index` into `__getslice_*` markers before it reaches
// here. Residual `index_mut` that survived the write-lift is the same
// `lst[i]` read (`vec_inherent_index_mut_segments`). This arm is `lst[i]`.
// The callee-spelling predicate lives in
// `front::slice_index::vec_inherent_index_segments`.

/// Test-only mirror of whether the flowspace op(s) this `OpKind`
/// lowers to carry a non-empty `canraise` (`operation.py`).
///
/// The production path is `translate_op`, which emits real flowspace
/// operations and lets their upstream-modeled `canraise` metadata drive
/// exception edges.  This predicate is retained only for tests that keep
/// the local lowering table honest: a non-raising tail op (a transparent
/// ctor, `same_as`, a pure cast / binop, getattr / setattr, a const)
/// must not be classified as canraise.
///
/// KEEP IN SYNC with [`translate_op`]'s `OpKind` -> flowspace-opname arms.
#[cfg(test)]
pub(crate) fn op_canraise(kind: &OpKind) -> bool {
    match kind {
        // getitem / setitem -> `[IndexError, KeyError, Exception]`
        // (operation.py:727-730).
        OpKind::ArrayRead { .. } | OpKind::ArrayWrite { .. } => true,
        // `len` is a pure flowspace operation; the rtyper routes it through
        // the receiver repr (`rtype_len`) without an exception edge.
        OpKind::ArrayLen { .. } => false,
        // `InteriorField*` unfolds in `translate_op` into a chained
        // `getitem(base, index)` followed by `getattr` / `setattr`, so it
        // carries the getitem's `[IndexError, KeyError, Exception]`
        // (operation.py).  The getattr / setattr step is itself
        // non-raising, but the getitem makes the op raise.
        OpKind::InteriorFieldRead { .. } | OpKind::InteriorFieldWrite { .. } => true,
        // A transparent `Ok(x)` / `Some(x)` / `Err(e)` ctor lowers to
        // `simple_call(HostClass(qualname), x…)` (the
        // `SyntheticTransparentCtor` arm in `translate_op`).  The `?` /
        // Result / Option transparent-ctor elision is a Rust-specific
        // adaptation with no RPython counterpart, but the simple_call it
        // emits is classified by the ordinary `CallOp.canraise` rule: a
        // Constant class callable outside `__builtin__` / `exceptions`
        // raises `[Exception]` (operation.py:648-661), so a non-unit ctor
        // raises like any non-builtin call.  The sole non-raising case is
        // the 0-arg unit-variant ctor, which `translate_op` pre-folds to a
        // `Constant` and emits no op — `op_canraise` is false exactly when
        // that happens.  Matched before the general `Call` arm.
        kind @ OpKind::Call {
            target: crate::model::CallTarget::SyntheticTransparentCtor { .. },
            ..
        } => !is_elided_unit_variant_ctor(kind),
        // A string-literal define-op pre-folds to `Constant('text')`
        // and emits no op — a Constant raises nothing.  Matched before
        // the general `Call` arm, same as the unit-variant elision.
        kind if crate::model::is_str_const_define(kind) => false,
        // A function-item constant define-op is a bare constant carrier,
        // not a callee invocation, so it raises nothing.
        kind if is_fn_const_define(kind) => false,
        // A prebuilt-constant-array define-op pre-folds to `Constant(list)`
        // and emits no op — a Constant raises nothing.  Matched before the
        // general `Call` arm, same as the string-literal elision.
        kind if is_const_prebuilt_array_define(kind) => false,
        // A ConstPrebuilt define-op pre-folds to `Constant` and emits no op.
        OpKind::ConstPrebuilt { .. } => false,
        // `rlib/jit.py Entry.specialize_call` is
        // `exception_cannot_occur`; promote kinds lower to `same_as`.
        OpKind::Hint { .. } => false,
        // `raw_load` / `raw_store` / `gc_load_indexed` are llops with empty
        // `canraise` (`LL_OPERATIONS['raw_load']` / `['raw_store']` /
        // `['gc_load_indexed']`).
        OpKind::RawLoad { .. }
        | OpKind::RawStore { .. }
        | OpKind::GcLoadIndexed { .. }
        | OpKind::LoadThroughPtr { .. } => false,
        // `rlist.py` `ll_extend_with_str_slice_startonly`: ovfcheck and
        // `_ll_resize_ge` malloc raise MemoryError.
        OpKind::ExtendWithCharp { .. } => true,
        // `core::cmp::{eq..ge}` / `core::slice::{len,iter}` /
        // `core::num::wrapping_mul` lower to pure, non-raising flowspace
        // ops (see `nonraising_core_bridge_opname`); classify the
        // originating Call the same way so a `?` tail op does not install
        // an exception edge the lowered op cannot take.  Matched before
        // the general `Call` arm.
        OpKind::Call {
            target: crate::model::CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } if nonraising_core_bridge_opname(segments, args.len()).is_some() => false,
        // `__strlen` rewrites to the rtyper `len` op (`is_len_op`);
        // `StringRepr.rtype_len` → `ll_strlen` raises nothing.
        OpKind::Call {
            target: crate::model::CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } if segments.as_slice() == ["__strlen"] && args.len() == 1 => false,
        // `core::slice::<Impl>::reverse` lowers (in `translate_op`) to a
        // `getattr` + `simple_call` method shape whose `rtype_method_reverse`
        // does `hop.exception_cannot_occur()` (`rlist.py`); classify the
        // originating Call non-raising so a `?` tail op installs no exception
        // edge the lowered op cannot take.  (`reverse` returns `()`, so it is
        // never actually a `?` operand — this keeps the table faithful.)
        // Matched before the general `Call` arm.
        OpKind::Call {
            target: crate::model::CallTarget::FunctionPath { segments, .. },
            ..
        } if is_slice_reverse_segments(segments) => false,
        // `MutexGuard::deref` / `deref_mut` lowers to `same_as`.
        OpKind::Call {
            target: crate::model::CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } if args.len() == 1 && is_mutex_guard_deref_segments(segments) => false,
        // `vec::Vec::{with_capacity,new}` lowers (in `translate_op`) to the
        // `newlist` operation, whose `canraise` is `[]` (operation.py
        // `class NewList`); classify the originating Call non-raising so a `?`
        // tail op installs no exception edge the lowered op cannot take.
        // Matched before the general `Call` arm.
        OpKind::Call {
            target: crate::model::CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } if is_vec_ctor_segments(segments)
            || is_vec_deref_segments(segments)
            || is_vec_from_elem_segments(segments, args.len()) =>
        {
            false
        }
        // `Vec::set_len` lowers (in `translate_op`) to `setattr`, whose
        // `canraise` is `[]` (`operation.py`). Matched before the general
        // `Call` arm.
        OpKind::Call {
            target: crate::model::CallTarget::FunctionPath { segments, .. },
            ..
        } if is_vec_set_len_segments(segments) => false,
        // `Vec::truncate` lowers to `len` + `simple_call(min)` +
        // `delslice`; `rtype_builtin_min` is `exception_cannot_occur` and
        // `DelSlice.canraise` is `[]`. Dropped `Vec::drain(a..b)` is
        // `delslice` only.
        OpKind::Call {
            target: crate::model::CallTarget::FunctionPath { segments, .. },
            ..
        } if is_vec_truncate_segments(segments)
            || is_vec_clear_segments(segments)
            || is_delslice_range_marker(segments) =>
        {
            false
        }
        // `Vec::index` / residual `Vec::index_mut` lower (in `translate_op`)
        // to `getitem`, whose `canraise` is `[IndexError, KeyError, Exception]`
        // (`operation.py`). `RustVecRepr.rtype_getitem` then
        // `exception_cannot_occur`. Matched before the general `Call` arm.
        OpKind::Call {
            target: crate::model::CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } if args.len() == 2
            && (vec_inherent_index_segments(segments)
                || vec_inherent_index_mut_segments(segments)
                || core_array_index_segments(segments)) =>
        {
            true
        }
        // `[__iter_next]` (`front::iter_next`) lowers to the raising
        // flowspace `next` op (`operation.rs` `OpKind::Next.can_only_throw
        // = [StopIteration, RuntimeError]`).  Matched before the general
        // `Call` arm, mirroring [`translate_op`]'s `[__iter_next]` arm.
        OpKind::Call {
            target: crate::model::CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } if args.len() == 1 && crate::front::iter_next::is_iter_next_segments(segments) => true,
        // simple_call -> `CallOp.canraise` is `[Exception]` for a
        // non-builtin callable (operation.py).  Constant builtin
        // callables (int / float / chr / unicode) carry the narrower
        // `builtins_exceptions` set, but a `?` operand is Result/Option-
        // typed so over-approximating those few builtins is inert.  The
        // jtransform-generated call variants cannot appear as a front-end
        // `Expr::Try` tail op (they are produced by a later pass); listing
        // them only keeps the predicate faithful to `CallOp`.
        OpKind::Call { .. }
        | OpKind::IndirectCall { .. }
        | OpKind::CallElidable { .. }
        | OpKind::CallResidual { .. }
        | OpKind::CallMayForce { .. } => true,
        // Plain binops: div / mod / divmod / truediv / floordiv / pow carry
        // ZeroDivisionError, and pow / lshift / rshift carry ValueError,
        // even without the `_ovf` suffix (operation.py:751-756); plain
        // add / sub / mul / cmp / bitops are `[]`.  Compound-assign names
        // (`*_assign`) are seen here BEFORE `normalize_binop_name` maps
        // them to `inplace_*`, so they are classified by their `inplace_*`
        // canraise: `inplace_div/mod/lshift/rshift` keep the plain
        // ZeroDivisionError/ValueError, and `inplace_add/sub/mul` carry
        // OverflowError (they have no `_ovf` variant) (operation.py:751-756);
        // `inplace_and/or/xor` are `[]`.  The Rust front end emits the
        // plain div / mod / lshift / rshift and the `*_assign` family; the
        // other plain names are faithful but never produced.
        OpKind::BinOp { op, .. } => matches!(
            op.as_str(),
            "div"
                | "mod"
                | "divmod"
                | "truediv"
                | "floordiv"
                | "pow"
                | "lshift"
                | "rshift"
                // The `_ovf` arithmetic twins carry `[OverflowError]`
                // (operation.py `_add_except_ovf`;
                // `OpKind::{Add,Sub,Mul}Ovf.canraise()`).  The front-end
                // emits them only at a `LastException` block whose
                // `raising_op` is the `_ovf` op (`front::checked_arith`),
                // so they must classify as raising.
                | "add_ovf"
                | "sub_ovf"
                | "mul_ovf"
                | "add_assign"
                | "sub_assign"
                | "mul_assign"
                | "div_assign"
                | "mod_assign"
                | "lshift_assign"
                | "rshift_assign"
        ),
        // getattr / setattr / neg / not / type / same_as / Const* /
        // Guard* / VableForce / Input / Abort (JIT-abort marker) -> all
        // `canraise = []`.
        _ => false,
    }
}

/// Census-only accumulation of a graph's *whole* unresolvable-callee set.
///
/// The adapter is first-fail: [`function_graph_to_flowspace`] returns on the
/// first op it cannot translate, so `MAJIT_RTYPER_VERBOSE`'s
/// `[PREPASS phaseA fail]` row names one wall per graph even when the graph
/// stands behind several.  Ranking walls by that row therefore ranks *first*
/// walls, and closing the top one relocates its graphs to their next wall
/// instead of lifting them — measured on `Wtf8Buf::push_str`, where the wall
/// fell 15 → 5 and the census total did not move.
///
/// `MAJIT_RTYPER_FRONTIER` keeps the scan going past a failed **call** op so
/// the row can name the whole set.  Upstream spells the same distinction
/// `keepgoing` (`annrpython.py`): its `flowin` records the error in
/// `self.errors`, adds the block to `self.failed_blocks` and returns instead of
/// raising, and `complete` reports every recorded error together.  Pyre's
/// annotator ports that flag (`RPythonAnnotator::keepgoing`), but the walls
/// counted here are raised one layer earlier — in this adapter, before the
/// annotator sees the graph — so the same behaviour is spelled here.
///
/// **Only call ops resume.**  A call's resolution failure is a function of the
/// callee path and the registry alone, so skipping it invents no wall; any
/// other op's failure may be a consequence of an operand this scan skipped,
/// and resuming past it would manufacture walls that do not exist.  The
/// skipped call's result is bound to a placeholder so later ops still resolve
/// their operands — a census-only graph that is discarded, since the adapter
/// still returns the first error and the subject still fails exactly as it
/// does with the gate off.
mod frontier {
    use super::TyperError;
    use std::cell::RefCell;

    #[derive(Default)]
    struct Frame {
        /// Every distinct wall seen in this adapter run, in discovery order.
        walls: Vec<String>,
        /// The wall the gate-off run would have stopped at.
        first: Option<TyperError>,
    }

    thread_local! {
        /// One frame per active adapter run.  A run is re-entrant: resolving a
        /// call can lift the callee's source, which runs the adapter again, and
        /// a flat slot would let the inner run adopt the outer run's `first`.
        static STACK: RefCell<Vec<Frame>> = const { RefCell::new(Vec::new()) };
        /// Walls of the last outermost run, awaiting [`super::take_frontier_walls`].
        static LAST: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    }

    /// Whether `MAJIT_RTYPER_FRONTIER` is on.  Same `== "1"` contract as
    /// `MAJIT_RTYPER_VERBOSE`, so a literal `0` stays off.
    pub(super) fn enabled() -> bool {
        std::env::var_os("MAJIT_RTYPER_FRONTIER").is_some_and(|v| v == "1")
    }

    /// Guard for one adapter run.  Collecting is scoped to its lifetime.
    pub(super) struct Guard {
        active: bool,
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            if !self.active {
                return;
            }
            let frame = STACK.with(|s| s.borrow_mut().pop()).unwrap_or_default();
            STACK.with(|s| {
                let mut stack = s.borrow_mut();
                match stack.last_mut() {
                    // An inner run's walls block the outer run too — its
                    // failure is what the outer call reports — so they join the
                    // caller's set rather than being dropped.
                    Some(outer) => {
                        for wall in frame.walls {
                            if !outer.walls.contains(&wall) {
                                outer.walls.push(wall);
                            }
                        }
                    }
                    None => LAST.with(|l| *l.borrow_mut() = frame.walls),
                }
            });
        }
    }

    /// Begin collecting for one adapter run.
    pub(super) fn enter() -> Guard {
        let active = enabled();
        if active {
            STACK.with(|s| {
                let mut stack = s.borrow_mut();
                // An outermost run owns the next census row: drop the previous
                // run's set now, so a subject whose adapter is never reached
                // reports nothing rather than its predecessor's walls.
                if stack.is_empty() {
                    LAST.with(|l| l.borrow_mut().clear());
                }
                stack.push(Frame::default());
            });
        }
        Guard { active }
    }

    /// Whether `err`, raised on `op`, may be skipped and the run resumed.
    /// Records the wall as a side effect when it may.
    pub(super) fn resume(op: &super::SpaceOperation, err: &TyperError) -> bool {
        if !matches!(op.kind, super::OpKind::Call { .. }) {
            return false;
        }
        STACK.with(|s| {
            let mut stack = s.borrow_mut();
            let Some(frame) = stack.last_mut() else {
                return false;
            };
            // One line per wall: the registry message is a paragraph, and a
            // multi-line census record is unparseable without a banner to split
            // on.
            let text = err
                .to_string()
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            if !frame.walls.contains(&text) {
                frame.walls.push(text);
            }
            frame.first.get_or_insert_with(|| err.clone());
            true
        })
    }

    /// The error the gate-off run would have returned, if this run skipped a
    /// wall.
    pub(super) fn pending_error() -> Option<TyperError> {
        STACK.with(|s| s.borrow().last().and_then(|f| f.first.clone()))
    }

    /// Take the wall set of the last completed outermost run.
    pub(super) fn take_last() -> Vec<String> {
        LAST.with(|l| std::mem::take(&mut *l.borrow_mut()))
    }
}

/// Read the wall set [`frontier`] collected for the subject just translated.
/// Empty unless `MAJIT_RTYPER_FRONTIER` is on.
pub fn take_frontier_walls() -> Vec<String> {
    frontier::take_last()
}

/// [`legacy_const_define_hlvalue`], resuming past a skippable call wall under
/// [`frontier`].
///
/// The unresolvable fn-const is stood in for by a
/// [`ConstValue::Placeholder`] constant rather than reported as "not a const
/// define": the const-define pass is graph-wide, so demoting the value to a
/// block-local Variable would leave every other block using it undefined.
fn legacy_const_define_hlvalue_or_frontier(
    op: &SpaceOperation,
    call_registry: Option<&crate::translator::rtyper::call_registry::CallRegistry>,
) -> Result<Option<Hlvalue>, TyperError> {
    match legacy_const_define_hlvalue(op, call_registry) {
        Err(err) if frontier::resume(op, &err) => Ok(Some(Hlvalue::Constant(
            constant_from_constvalue(ConstValue::Placeholder),
        ))),
        other => other,
    }
}

/// [`translate_op`], resuming past a skippable call wall under [`frontier`].
///
/// The skipped call is replaced by a `direct_call` on a
/// [`ConstValue::Placeholder`] callee, not dropped.  Both halves are forced by
/// [`crate::flowspace::model`]'s structural check: the caller has already
/// seeded the call's result Variable and a later block reads it through a
/// Link, so some op must define it; and a `canraise` block's last op may not
/// be `same_as`, so the stand-in has to stay a call.  It is census-only —
/// this graph is discarded, since [`function_graph_to_flowspace`] reports the
/// wall.
fn translate_op_or_frontier(
    op: &SpaceOperation,
    value_map: &HashMap<Variable, Hlvalue>,
    call_registry: &crate::translator::rtyper::call_registry::CallRegistry,
) -> Result<Vec<FlowspaceOp>, TyperError> {
    match translate_op(op, value_map, call_registry) {
        Err(err) if frontier::resume(op, &err) => {
            let Some(result) = op.result.as_ref() else {
                return Ok(Vec::new());
            };
            let result = lookup_operand(value_map, result, op, "result")?;
            // Already stood in for by
            // [`legacy_const_define_hlvalue_or_frontier`] — the constant needs
            // no defining op.
            if matches!(result, Hlvalue::Constant(_)) {
                return Ok(Vec::new());
            }
            let placeholder = Hlvalue::Constant(constant_from_constvalue(ConstValue::Placeholder));
            Ok(vec![FlowspaceOp::new(
                "direct_call",
                vec![placeholder],
                result,
            )])
        }
        other => other,
    }
}

/// Lower a `dyn Trait` virtual call to the pre-rtyper shape:
/// `getattr(receiver, method_name)` then `simple_call(bound_method, args[1..])`,
/// with the receiver narrowed to the trait family's base `ClassDef` first when
/// the trait is a registered dispatch family.
///
/// `args[0]` is the receiver; the rationale for this shape is on the
/// `OpKind::IndirectCall { family_key: Some }` arm of [`translate_op`].
/// An `indirect_call` op has no pre-rtyper spelling upstream — `rpbc.py`
/// mints it inside `rtype_simple_call`, so everything the annotator sees is
/// still a `simple_call` — and the adapter is the entry into annotation.
fn dyn_trait_dispatch_ops(
    arg_hls: Vec<Hlvalue>,
    trait_root: &str,
    method_name: &str,
    result: Hlvalue,
    call_registry: &crate::translator::rtyper::call_registry::CallRegistry,
) -> Result<Vec<FlowspaceOp>, TyperError> {
    let mut iter = arg_hls.into_iter();
    let receiver = iter.next().ok_or_else(|| {
        TyperError::message(
            "Call::Indirect has empty args: dyn-Trait receiver must be args[0]".to_string(),
        )
    })?;
    let base_root = call_registry
        .bookkeeper()
        .registered_trait_family_base_root(trait_root);
    let mut ops = Vec::with_capacity(3);
    // Narrow the receiver to the family base classdef when the
    // trait is a registered dispatch family.
    let getattr_receiver = if let Some(base_root) = base_root {
        let callable_host = HOST_ENV
            .lookup_builtin(crate::runtime_names::shims::CAST_INSTANCE)
            .ok_or_else(|| {
                TyperError::message(
                    "__cast_instance_intrinsic missing from HOST_ENV bootstrap".to_string(),
                )
            })?;
        let narrowed = Hlvalue::Variable(Variable::new());
        ops.push(FlowspaceOp::new(
            "simple_call",
            vec![
                Hlvalue::Constant(Constant::new(ConstValue::HostObject(callable_host))),
                receiver,
                Hlvalue::Constant(Constant::new(ConstValue::byte_str(&base_root))),
            ],
            narrowed.clone(),
        ));
        narrowed
    } else {
        receiver
    };
    let bound_method = Hlvalue::Variable(Variable::new());
    let mut call_args = Vec::with_capacity(iter.size_hint().0 + 1);
    call_args.push(bound_method.clone());
    call_args.extend(iter);
    ops.push(FlowspaceOp::new(
        "getattr",
        vec![
            getattr_receiver,
            Hlvalue::Constant(Constant::new(ConstValue::byte_str(method_name))),
        ],
        bound_method,
    ));
    ops.push(FlowspaceOp::new("simple_call", call_args, result));
    Ok(ops)
}

/// Pre-rtyper spelling of a call through a loaded function pointer:
/// `simple_call(funcptr, *args)`. A harvested struct FnPtr field
/// (`IndirectFamilyKey::FnPtrField`) annotates the loaded value as the
/// family's function `SomePBC` (`ClassRepr.getclsfield`); `SomePBC.call`
/// / `FunctionReprBase.call` emit `indirect_call` with the family graphs.
/// A stored pointer with no family (`family_key: None`) stays
/// `SomePtr.call` / `PtrRepr.rtype_simple_call`.
fn stored_fnptr_simple_call(
    funcptr: &crate::flowspace::model::Variable,
    args: &[crate::flowspace::model::Variable],
    op: &SpaceOperation,
    value_map: &HashMap<Variable, Hlvalue>,
) -> Result<Vec<FlowspaceOp>, TyperError> {
    let funcptr_hl = lookup_operand(value_map, funcptr, op, "funcptr")?;
    let mut call_args = Vec::with_capacity(args.len() + 1);
    call_args.push(funcptr_hl);
    for (i, v) in args.iter().enumerate() {
        call_args.push(lookup_operand(value_map, v, op, &format!("args[{i}]"))?);
    }
    let result = resolve_result_hlvalue(op, value_map)?;
    Ok(vec![FlowspaceOp::new("simple_call", call_args, result)])
}

/// `rlib/jit.py` `hint` ExtRegistryEntry analyser name for every `HintKind`.
/// Promote kinds are annotation identities (`jit_hint_identity`) and lower in
/// `rbuiltin::rtype_hint_*` to `hint(v, {'promote': True})` so Spine B preserves
/// `guard_value` / `promote_string` instead of dropping them to `same_as`.
fn virtualizable_hint_analyser_name(kind: crate::hints::HintKind) -> Option<&'static str> {
    match kind {
        crate::hints::HintKind::AccessDirectly => Some("majit_metainterp.jit.hint_access_directly"),
        crate::hints::HintKind::FreshVirtualizable => {
            Some("majit_metainterp.jit.hint_fresh_virtualizable")
        }
        crate::hints::HintKind::NoAccessDirectly => {
            Some("majit_metainterp.jit.hint_no_access_directly")
        }
        crate::hints::HintKind::ForceVirtualizable => {
            Some("majit_metainterp.jit.hint_force_virtualizable")
        }
        crate::hints::HintKind::Promote => Some("majit_metainterp.jit.hint_promote"),
        crate::hints::HintKind::PromoteString => Some("majit_metainterp.jit.hint_promote_string"),
        crate::hints::HintKind::PromoteUnicode => Some("majit_metainterp.jit.hint_promote_unicode"),
        crate::hints::HintKind::PromoteOrString => {
            Some("majit_metainterp.jit.hint_promote_or_string")
        }
    }
}

fn builtin_simple_call(analyser: &str, args: Vec<Hlvalue>, result: Hlvalue) -> Vec<FlowspaceOp> {
    let callable = Hlvalue::Constant(Constant::new(ConstValue::HostObject(
        HostObject::new_builtin_callable(analyser),
    )));
    let mut call_args = Vec::with_capacity(args.len() + 1);
    call_args.push(callable);
    call_args.extend(args);
    vec![FlowspaceOp::new("simple_call", call_args, result)]
}

fn virtualizable_hint_ops(
    kind: crate::hints::HintKind,
    value: Hlvalue,
    result: Hlvalue,
) -> Vec<FlowspaceOp> {
    match virtualizable_hint_analyser_name(kind) {
        Some(analyser) => builtin_simple_call(analyser, vec![value], result),
        None => vec![FlowspaceOp::new("same_as", vec![value], result)],
    }
}

/// `objectmodel.instantiate(cls)`: allocate an instance of the constant
/// class `cls` without calling its `__init__` (`robjmodel_instantiate`,
/// `rtype_instantiate`).
fn instantiate_op(class_host: HostObject, result: Hlvalue) -> Result<FlowspaceOp, TyperError> {
    let instantiate = HOST_ENV
        .import_module("rpython.rlib.objectmodel")
        .and_then(|module| module.module_get("instantiate"))
        .ok_or_else(|| {
            TyperError::message("objectmodel.instantiate missing from HOST_ENV bootstrap")
        })?;
    Ok(FlowspaceOp::new(
        "simple_call",
        vec![
            Hlvalue::Constant(Constant::new(ConstValue::HostObject(instantiate))),
            Hlvalue::Constant(Constant::new(ConstValue::HostObject(class_host))),
        ],
        result,
    ))
}

/// Recast an RDict `entries` FieldRead onto the concrete `RDict<K, V[, S]>`
/// owner before `getattr`. `__cast_instance_intrinsic` of that root is
/// `SomeDict` (`project_ordered_dict_root`); `getrepr` builds
/// `OrderedDictRepr` and `get_ll_dict` (`rordereddict.py`) puts
/// `Ptr(DICTENTRYARRAY)` on `DICT.entries`.
fn concrete_rdict_entries_getattr_ops(
    base_hl: Hlvalue,
    field: &crate::model::FieldDescriptor,
    result: Hlvalue,
) -> Result<Option<Vec<FlowspaceOp>>, TyperError> {
    if field.name != "entries" {
        return Ok(None);
    }
    let Some(owner) = field.owner_root.as_deref() else {
        return Ok(None);
    };
    if !crate::annotator::bookkeeper::is_ordered_dict_root(owner) {
        return Ok(None);
    }
    let callable_host = HOST_ENV
        .lookup_builtin(crate::runtime_names::shims::CAST_INSTANCE)
        .ok_or_else(|| {
            TyperError::message(
                "__cast_instance_intrinsic missing from HOST_ENV bootstrap".to_string(),
            )
        })?;
    let narrowed = Hlvalue::Variable(Variable::new());
    Ok(Some(vec![
        FlowspaceOp::new(
            "simple_call",
            vec![
                Hlvalue::Constant(Constant::new(ConstValue::HostObject(callable_host))),
                base_hl,
                Hlvalue::Constant(Constant::new(ConstValue::byte_str(owner))),
            ],
            narrowed.clone(),
        ),
        FlowspaceOp::new(
            "getattr",
            vec![
                narrowed,
                Hlvalue::Constant(Constant::new(ConstValue::byte_str("entries"))),
            ],
            result,
        ),
    ]))
}

/// Recast a `__discriminant` FieldRead receiver onto the FieldRead owner
/// before `getattr`, so `getuniqueclassdef` of that tagged instantiation
/// (`rclass.py`) supplies the tag field. Variant payload reads use
/// [`enum_payload_getattr_ops`].
fn enum_discriminant_getattr_ops(
    base_hl: Hlvalue,
    field: &crate::model::FieldDescriptor,
    result: Hlvalue,
    call_registry: &crate::translator::rtyper::call_registry::CallRegistry,
) -> Result<Option<Vec<FlowspaceOp>>, TyperError> {
    if field.name != "__discriminant" {
        return Ok(None);
    }
    let Some(owner) = field.owner_root.as_deref() else {
        return Ok(None);
    };
    let is_enum = {
        let fields = call_registry.bookkeeper().struct_fields.borrow();
        fields.as_ref().is_some_and(|reg| {
            reg.is_enum_base(owner) || reg.enum_base_registry_key(owner).is_some()
        })
    };
    if !is_enum {
        return Ok(None);
    }
    // A generic core enum receiver (`option::Option`) intern's through
    // `getuniqueclassdef_for_core_enum_decl_receiver` (`ClassRepr.getclsfield`
    // of the harvested TypeDecl). `getuniqueclassdef_for_struct_root` of
    // that template path refuses (`struct_root_refuses_classdef_new`).
    let bk = call_registry.bookkeeper();
    if let Err(err) = bk.getuniqueclassdef_for_struct_root(owner)
        && bk
            .getuniqueclassdef_for_core_enum_decl_receiver(owner)
            .is_none()
    {
        return Err(TyperError::message(format!(
            "enum discriminant {owner}.__discriminant: {}",
            err.msg.unwrap_or_default()
        )));
    }
    let callable_host = HOST_ENV
        .lookup_builtin(crate::runtime_names::shims::CAST_INSTANCE)
        .ok_or_else(|| {
            TyperError::message(
                "__cast_instance_intrinsic missing from HOST_ENV bootstrap".to_string(),
            )
        })?;
    let narrowed = Hlvalue::Variable(Variable::new());
    Ok(Some(vec![
        FlowspaceOp::new(
            "simple_call",
            vec![
                Hlvalue::Constant(Constant::new(ConstValue::HostObject(callable_host))),
                base_hl,
                Hlvalue::Constant(Constant::new(ConstValue::byte_str(owner))),
            ],
            narrowed.clone(),
        ),
        FlowspaceOp::new(
            "getattr",
            vec![
                narrowed,
                Hlvalue::Constant(Constant::new(ConstValue::byte_str(&field.name))),
            ],
            result,
        ),
    ]))
}

/// A per-instantiation enum payload read (`Option<T>::Some.__pos_0`).
///
/// The annotated receiver is often the bare `Option::Some` template: a
/// suffixed `Some` joined with another instantiation commonbases to the
/// discriminant-only leaf, and narrowing mints that template, whose
/// `__pos_0` was never projected. The `FieldRead` owner is the
/// instantiation the producer wrote. Cast the receiver to that variant
/// before `getattr`, after [`Bookkeeper::getuniqueclassdef_for_enum_variant`]
/// has interned it with the enum base. `getuniqueclassdef_for_struct_root`
/// interns by qualname and the first mint wins; a cast that minted the
/// variant first would freeze it without bases.
///
/// Returns `None` when the owner is not an enum-payload `__pos_` read.
/// A registered per-instantiation variant row CAST+getattr's. An
/// unregistered niche Option interned as `Ptr(T)` (and a discriminant-only
/// enum-base owner with no `<…>`) is identity of the receiver. A path
/// that only contains `<Impl>` is not an enum instantiation
/// (`bufferview::<Impl>::stride0::closure#1`): the parent has to be a
/// registered discriminant-only enum base
/// (`StructFieldRegistry::is_enum_base`). Other `__pos_` reads stay a
/// plain `getattr`.
fn enum_payload_getattr_ops(
    base_hl: Hlvalue,
    field: &crate::model::FieldDescriptor,
    result: Hlvalue,
    call_registry: &crate::translator::rtyper::call_registry::CallRegistry,
) -> Result<Option<Vec<FlowspaceOp>>, TyperError> {
    let Some(owner) = field.owner_root.as_deref() else {
        return Ok(None);
    };
    if !field.name.starts_with("__pos_") {
        return Ok(None);
    }
    let enum_payload_owner = |name: &str| {
        call_registry
            .bookkeeper()
            .struct_fields
            .borrow()
            .as_ref()
            .is_some_and(|reg| reg.is_enum_base(name) || reg.enum_base_registry_key(name).is_some())
    };
    // Discriminant-only Option interned as SomePtr: `__pos_N` is the
    // payload word, which is the receiver (`llannotation.py`
    // `SomePtr.getattr` of `as_ref` is identity). Result and other
    // payload enums keep CAST+getattr / plain getattr. A tuple-struct
    // or closure path with no enum base stays a plain getattr.
    if !owner.contains('<') {
        if enum_payload_owner(owner) && enum_base_leaf_is_option(owner) {
            return Ok(Some(vec![FlowspaceOp::new(
                "same_as",
                vec![base_hl],
                result,
            )]));
        }
        return Ok(None);
    }
    let registered = call_registry
        .bookkeeper()
        .struct_fields
        .borrow()
        .as_ref()
        .is_some_and(|reg| {
            reg.fields
                .get(owner)
                .is_some_and(|rows| rows.iter().any(|row| row.name == field.name))
        });
    let parts = crate::model::split_qualified_path(owner);
    let Some((variant, root_parts)) = parts.split_last() else {
        return Ok(None);
    };
    if root_parts.is_empty() {
        return Ok(None);
    }
    let enum_root = root_parts.join("::");
    // `getuniqueclassdef_for_enum_variant` interns the variant under
    // `enum_root`. A closure capture is not a variant of that path, and
    // the first mint would freeze the closure without its own fields.
    // Borrow of `struct_fields` ends before the intern call, which borrows
    // the same registry.
    let enum_payload = enum_payload_owner(&enum_root);
    if !registered {
        // Niche Option interned as `Ptr(T)`: the payload FieldRead is
        // the receiver. A registered instantiation variant keeps
        // CAST+getattr below. Result `Ok`/`Err` is a tagged payload
        // enum even when the variant row is not yet interned.
        if enum_payload && enum_base_leaf_is_option(&enum_root) {
            return Ok(Some(vec![FlowspaceOp::new(
                "same_as",
                vec![base_hl],
                result,
            )]));
        }
        return Ok(None);
    }
    if !enum_payload {
        return Ok(None);
    }
    call_registry
        .bookkeeper()
        .getuniqueclassdef_for_enum_variant(&enum_root, variant)
        .map_err(|err| {
            TyperError::message(format!(
                "enum payload {owner}.{}: {}",
                field.name,
                err.msg.unwrap_or_default()
            ))
        })?;
    let callable_host = HOST_ENV
        .lookup_builtin(crate::runtime_names::shims::CAST_INSTANCE)
        .ok_or_else(|| {
            TyperError::message(
                "__cast_instance_intrinsic missing from HOST_ENV bootstrap".to_string(),
            )
        })?;
    let narrowed = Hlvalue::Variable(Variable::new());
    Ok(Some(vec![
        FlowspaceOp::new(
            "simple_call",
            vec![
                Hlvalue::Constant(Constant::new(ConstValue::HostObject(callable_host))),
                base_hl,
                Hlvalue::Constant(Constant::new(ConstValue::byte_str(owner))),
            ],
            narrowed.clone(),
        ),
        FlowspaceOp::new(
            "getattr",
            vec![
                narrowed,
                Hlvalue::Constant(Constant::new(ConstValue::byte_str(&field.name))),
            ],
            result,
        ),
    ]))
}

/// True when `owner` names the `Option` enum (bare, crate-prefixed, or
/// instantiated). Identity of an unregistered `__pos_N` is only sound
/// for that intern (`Ptr(T)` niche); `Result` and other payload enums
/// keep CAST+getattr.
fn enum_base_leaf_is_option(owner: &str) -> bool {
    let stripped = majit_ir::descr::strip_generic_args(owner);
    stripped.rsplit("::").next() == Some("Option")
}

/// The `#[jit_llop]` opname declared on the callee of `target`, read off
/// the CallRegistry funcobj (`GraphFunc._jit_llop_`).
///
/// FunctionPath keys are the spelled segments, the same lookup
/// `translate_op` uses for ordinary registry calls. Method keys are the
/// inherent-method registration path (`resolved_path`, else
/// `CallPath::for_impl_method(receiver_root, name)`).
///
/// The registry probe is `CallRegistry::lookup_existing`: a pure
/// identity test (`extregistry.is_registered`), never a materializing
/// lookup.
fn callee_registry_entry(
    target: &crate::model::CallTarget,
    call_registry: &crate::translator::rtyper::call_registry::CallRegistry,
) -> Option<Rc<crate::translator::rtyper::call_registry::FunctionEntry>> {
    use crate::model::CallTarget;
    use crate::translator::rtyper::call_registry::FunctionPathKey;
    let key = match target {
        CallTarget::FunctionPath { .. } => FunctionPathKey::from(target.function_call_path()?),
        CallTarget::Method {
            name,
            receiver_root,
            resolved_path,
            ..
        } => {
            if let Some(path) = resolved_path {
                FunctionPathKey::from(path)
            } else if let Some(receiver) = receiver_root.as_deref() {
                let path = crate::parse::CallPath::for_impl_method(receiver, name);
                FunctionPathKey::from(&path)
            } else {
                return None;
            }
        }
        _ => return None,
    };
    call_registry.lookup_existing(&key)
}

fn declared_llop(
    target: &crate::model::CallTarget,
    call_registry: &crate::translator::rtyper::call_registry::CallRegistry,
) -> Option<String> {
    callee_registry_entry(target, call_registry)?
        .function_desc
        .borrow()
        .base
        .pyobj
        .as_ref()
        .and_then(HostObject::user_function)
        .and_then(|func| func._jit_llop_.clone())
}

/// `lloperation.py` `_LLOpEntry`: `simple_call(llop.<opname>, RESULTTYPE, *args)`.
///
/// `GraphFunc` carries `_jit_llop_` only; it has no declared result type.
/// `FunctionEntry.declared_funcptr_type` is the callee `FuncType` when
/// populate could project one. `Entry.compute_result_annotation` asserts
/// `RESULTTYPE.is_constant()`; a missing projection is an error, matching
/// `rtype_llop` `"RESULTTYPE missing"`.
fn translate_catalogued_llop_call(
    opname: &str,
    target: &crate::model::CallTarget,
    call_registry: &crate::translator::rtyper::call_registry::CallRegistry,
    arg_hls: Vec<Hlvalue>,
    result: Hlvalue,
) -> Result<Vec<FlowspaceOp>, TyperError> {
    use crate::translator::rtyper::lltypesystem::lloperation::ll_operations;
    if !ll_operations().contains_key(opname) {
        return Err(TyperError::message(format!(
            "jit_llop {opname}: not in LL_OPERATIONS"
        )));
    }
    let result_lltype = callee_registry_entry(target, call_registry)
        .and_then(|entry| {
            entry
                .declared_funcptr_type
                .borrow()
                .as_ref()
                .map(|ft| ft.result.clone())
        })
        .ok_or_else(|| TyperError::message(format!("jit_llop {opname}: RESULTTYPE missing")))?;
    let callable = Hlvalue::Constant(Constant::new(ConstValue::HostObject(
        HostObject::new_builtin_callable(format!(
            "rpython.rtyper.lltypesystem.lloperation.llop.{opname}"
        )),
    )));
    let resulttype = Hlvalue::Constant(Constant::new(ConstValue::LowLevelType(Box::new(
        result_lltype,
    ))));
    let mut call_args = Vec::with_capacity(arg_hls.len() + 2);
    call_args.push(callable);
    call_args.push(resulttype);
    call_args.extend(arg_hls);
    Ok(vec![FlowspaceOp::new("simple_call", call_args, result)])
}

/// A `CallTarget::FunctionPath` [`translate_op`] rewrites to a high-level
/// op instead of `simple_call` of the path's graph.
///
/// `annrpython.py consider_op` never `recursivecall`s into that graph:
/// the flow graph holds `newlist` / `getitem` / `next` / …, and
/// `rlist.py rtype_newlist` `gendirectcall`s the helper at rtyping.
enum FunctionPathHighLevel<'a> {
    VecHelper(majit_ir::rvec::VecOp, majit_ir::rvec::VecItemKind),
    VirtualizableHint(crate::hints::HintKind),
    GcRootReload(&'static str),
    Type,
    DynCall,
    JitForceVirtualizable,
    CoreBridge(&'a str),
    GetsliceMinusOne,
    GetsliceRangeTo,
    GetsliceRangeFrom,
    GetsliceRange,
    StringByteGetitem,
    ArrayRepeat,
    IterNext,
    CoreMinMax(&'static str),
    CastPointer,
    CastInstance,
    CastAddress,
    BuiltinShim(&'static str),
    StringBuilderNew,
    StringBuilderAppend,
    StringBuilderBuild,
    Len,
    SliceReverse,
    VecCtor,
    VecDeref,
    NewlistHint,
    VecFromElem,
    VecPush,
    VecPop,
    VecSetLen,
    VecTruncate,
    VecClear,
    DelsliceRange,
    VecIndex,
    VecExtendFromSlice,
    SliceIterEnumerate,
    RdictInsertOrGet(&'static str),
    MutexGuardDeref,
}

/// True when this `CallTarget::FunctionPath` is rewritten by [`translate_op`]
/// to a high-level op (`newrustvec`, `getitem`, `next`, `len`, …) rather
/// than a call of the path's graph. `annrpython.py consider_op` never
/// `recursivecall`s into that graph.
pub(crate) fn function_path_is_high_level_op(
    target: &crate::model::CallTarget,
    nargs: usize,
) -> bool {
    match target {
        crate::model::CallTarget::FunctionPath { segments, .. } => {
            function_path_high_level_kind(segments, nargs).is_some()
        }
        _ => false,
    }
}

fn gc_root_reload_analyser(segments: &[String]) -> Option<&'static str> {
    if crate::front::result_exc::is_try_gc_current_object_address_path(segments) {
        return Some("pyre_object.gc_hook.try_gc_current_object_address");
    }
    if !segments.iter().any(|segment| segment == "gc_roots") {
        return None;
    }
    match segments.last().map(String::as_str) {
        Some("reload_top_root_at") => Some("pyre_object.gc_roots.reload_top_root_at"),
        Some("reload_top_root") => Some("pyre_object.gc_roots.reload_top_root"),
        _ => None,
    }
}

fn is_single_segment(segments: &[String], name: &str) -> bool {
    segments.len() == 1 && segments[0] == name
}

fn is_jit_force_virtualizable_segments(segments: &[String]) -> bool {
    segments.len() == 3
        && segments[0] == "pyre_interpreter"
        && segments[1] == "executioncontext"
        && segments[2] == "jit_force_virtualizable"
}

fn is_len_op_segments(segments: &[String]) -> bool {
    (segments.len() == 1 && (segments[0] == "__len" || segments[0] == "__strlen"))
        || (segments.len() == 4
            && segments[0] == "core"
            && segments[1] == "slice"
            && segments[2] == "<Impl>"
            && segments[3] == "len")
        || (segments.len() >= 3
            && segments[segments.len() - 3] == "str"
            && segments[segments.len() - 2] == "<Impl>"
            && segments[segments.len() - 1] == "len")
}

fn function_path_builtin_shim(segments: &[String]) -> Option<&'static str> {
    use crate::runtime_names::shims;
    if segments.len() != 1 {
        return None;
    }
    let leaf = segments[0].as_str();
    if leaf == shims::RANGE {
        Some("range")
    } else if leaf == shims::UNICHR {
        Some("unichr")
    } else if leaf == shims::ENUMERATE {
        Some("enumerate")
    } else if leaf == shims::CHR {
        Some("chr")
    } else if leaf == shims::UTF8_ITER {
        Some("utf8iter")
    } else if leaf == shims::UNICHAR_AS_UTF8 {
        Some("unichr_as_utf8")
    } else if leaf == shims::GET_RAW_ADDRESS_OF_STRING {
        Some("get_raw_address_of_string")
    } else if leaf == shims::CHARP2STR {
        Some("charp2str")
    } else if leaf == shims::CHARPSIZE2STR {
        Some("charpsize2str")
    } else if leaf == shims::NONMOVING_RAW_PTR_FOR_RESIZABLE_LIST {
        Some("nonmoving_raw_ptr_for_resizable_list")
    } else {
        None
    }
}

fn core_minmax_leaf(segments: &[String], nargs: usize) -> Option<&'static str> {
    if segments.len() >= 3 && segments[0] == "core" && segments[1] == "cmp" && nargs == 2 {
        match segments[segments.len() - 1].as_str() {
            "min" => Some("min"),
            "max" => Some("max"),
            _ => None,
        }
    } else {
        None
    }
}

/// Residual `core::array::<Impl>::index` / `index_mut` (`arr[i]` of a
/// fixed-size array). The write-lift may leave the call; leftover
/// source lift then hits CallRegistry. Same `lst[i]` as
/// [`vec_inherent_index_mut_segments`] (`rlist.py`
/// `pairtype(AbstractBaseListRepr, IntegerRepr).rtype_getitem`).
fn core_array_index_segments(segments: &[String]) -> bool {
    let segs: Vec<&str> = segments
        .iter()
        .map(String::as_str)
        .filter(|seg| !crate::front::mir::is_trait_impl_identity_segment(seg))
        .collect();
    let n = segs.len();
    n >= 3
        && segs[n - 3] == "array"
        && segs[n - 2] == "<Impl>"
        && (segs[n - 1] == "index" || segs[n - 1] == "index_mut")
}

/// The high-level op [`translate_op`] emits for this FunctionPath, if any.
/// Arms match [`translate_op`]'s FunctionPath early returns in order, so
/// the predicate and the emitter cannot drift.
fn function_path_high_level_kind<'a>(
    segments: &'a [String],
    nargs: usize,
) -> Option<FunctionPathHighLevel<'a>> {
    use crate::runtime_names::shims;
    if let Some((vec_op, kind)) = majit_ir::rvec::vec_helper_for_path(&segments.join("::")) {
        return Some(FunctionPathHighLevel::VecHelper(vec_op, kind));
    }
    if let Some(kind) = crate::hints::classify_hint_segments(segments.iter().map(String::as_str))
        && virtualizable_hint_analyser_name(kind).is_some()
    {
        return Some(FunctionPathHighLevel::VirtualizableHint(kind));
    }
    if let Some(analyser) = gc_root_reload_analyser(segments) {
        return Some(FunctionPathHighLevel::GcRootReload(analyser));
    }
    if is_single_segment(segments, "type") {
        return Some(FunctionPathHighLevel::Type);
    }
    if is_single_segment(segments, "simple_call") || is_single_segment(segments, "__dyn_call") {
        return Some(FunctionPathHighLevel::DynCall);
    }
    if is_jit_force_virtualizable_segments(segments) {
        return Some(FunctionPathHighLevel::JitForceVirtualizable);
    }
    if let Some(opname) = nonraising_core_bridge_opname(segments, nargs) {
        return Some(FunctionPathHighLevel::CoreBridge(opname));
    }
    if is_getslice_marker(segments, "__getslice_minusone") && nargs == 1 {
        return Some(FunctionPathHighLevel::GetsliceMinusOne);
    }
    if is_getslice_marker(segments, "__getslice_rangeto") && nargs == 2 {
        return Some(FunctionPathHighLevel::GetsliceRangeTo);
    }
    if is_getslice_marker(segments, "__getslice_rangefrom") && nargs == 2 {
        return Some(FunctionPathHighLevel::GetsliceRangeFrom);
    }
    if is_getslice_marker(segments, "__getslice_range") && nargs == 3 {
        return Some(FunctionPathHighLevel::GetsliceRange);
    }
    if is_single_segment(segments, "__string_byte_getitem") && nargs == 2 {
        return Some(FunctionPathHighLevel::StringByteGetitem);
    }
    if is_single_segment(segments, "__array_repeat") && nargs == 2 {
        return Some(FunctionPathHighLevel::ArrayRepeat);
    }
    if crate::front::iter_next::is_iter_next_segments(segments) && nargs == 1 {
        return Some(FunctionPathHighLevel::IterNext);
    }
    if crate::front::iter_next::is_enumerate_adapter_next_segments(segments) && nargs == 1 {
        return Some(FunctionPathHighLevel::IterNext);
    }
    if let Some(leaf) = core_minmax_leaf(segments, nargs) {
        return Some(FunctionPathHighLevel::CoreMinMax(leaf));
    }
    if is_single_segment(segments, "__cast_pointer") {
        return Some(FunctionPathHighLevel::CastPointer);
    }
    if is_single_segment(segments, shims::CAST_INSTANCE) {
        return Some(FunctionPathHighLevel::CastInstance);
    }
    if is_single_segment(segments, shims::CAST_ADDRESS) {
        return Some(FunctionPathHighLevel::CastAddress);
    }
    if let Some(builtin) = function_path_builtin_shim(segments) {
        return Some(FunctionPathHighLevel::BuiltinShim(builtin));
    }
    if segments.len() == 1 && segments[0] == shims::STRINGBUILDER_NEW {
        return Some(FunctionPathHighLevel::StringBuilderNew);
    }
    if segments.len() == 1 && segments[0] == shims::STRINGBUILDER_APPEND {
        return Some(FunctionPathHighLevel::StringBuilderAppend);
    }
    if segments.len() == 1 && segments[0] == shims::STRINGBUILDER_BUILD {
        return Some(FunctionPathHighLevel::StringBuilderBuild);
    }
    if is_len_op_segments(segments) {
        return Some(FunctionPathHighLevel::Len);
    }
    if is_slice_reverse_segments(segments) {
        return Some(FunctionPathHighLevel::SliceReverse);
    }
    if is_vec_ctor_segments(segments) {
        return Some(FunctionPathHighLevel::VecCtor);
    }
    if is_vec_deref_segments(segments) {
        return Some(FunctionPathHighLevel::VecDeref);
    }
    if is_runtime_newlist_hint_segments(segments) {
        return Some(FunctionPathHighLevel::NewlistHint);
    }
    if is_vec_from_elem_segments(segments, nargs) {
        return Some(FunctionPathHighLevel::VecFromElem);
    }
    if is_vec_push_segments(segments) {
        return Some(FunctionPathHighLevel::VecPush);
    }
    if crate::front::vec_pop::is_vec_pop_segments(segments) && nargs == 1 {
        return Some(FunctionPathHighLevel::VecPop);
    }
    if is_vec_set_len_segments(segments) {
        return Some(FunctionPathHighLevel::VecSetLen);
    }
    if is_vec_truncate_segments(segments) && nargs == 2 {
        return Some(FunctionPathHighLevel::VecTruncate);
    }
    if is_vec_clear_segments(segments) && nargs == 1 {
        return Some(FunctionPathHighLevel::VecClear);
    }
    if is_delslice_range_marker(segments) && nargs == 3 {
        return Some(FunctionPathHighLevel::DelsliceRange);
    }
    if vec_inherent_index_segments(segments)
        || vec_inherent_index_mut_segments(segments)
        || core_array_index_segments(segments)
    {
        return Some(FunctionPathHighLevel::VecIndex);
    }
    if is_vec_extend_from_slice_segments(segments) {
        return Some(FunctionPathHighLevel::VecExtendFromSlice);
    }
    if is_mutex_guard_deref_segments(segments) && nargs == 1 {
        return Some(FunctionPathHighLevel::MutexGuardDeref);
    }
    if crate::front::iter_next::is_slice_iter_enumerate_segments(segments) && nargs == 1 {
        return Some(FunctionPathHighLevel::SliceIterEnumerate);
    }
    if let Some(leaf) = rdict_insert_or_get_leaf(segments) {
        return Some(FunctionPathHighLevel::RdictInsertOrGet(
            if leaf == "insert" { "insert" } else { "get" },
        ));
    }
    None
}

fn emit_function_path_high_level_op(
    kind: FunctionPathHighLevel<'_>,
    arg_hls: Vec<Hlvalue>,
    result: Hlvalue,
    op: &SpaceOperation,
    call_registry: &crate::translator::rtyper::call_registry::CallRegistry,
) -> Result<Vec<FlowspaceOp>, TyperError> {
    use crate::runtime_names::shims;
    match kind {
        FunctionPathHighLevel::VecHelper(vec_op, kind) => {
            rust_vec_helper_ops(vec_op, kind, arg_hls, result, op.result.as_ref())
        }
        FunctionPathHighLevel::VirtualizableHint(kind) => {
            let source = arg_hls.first().cloned().ok_or_else(|| {
                TyperError::message("virtualizable hint call requires a value argument".to_string())
            })?;
            Ok(virtualizable_hint_ops(kind, source, result))
        }
        FunctionPathHighLevel::GcRootReload(analyser) => {
            Ok(builtin_simple_call(analyser, arg_hls, result))
        }
        FunctionPathHighLevel::Type => {
            if arg_hls.len() != 1 {
                return Err(TyperError::message(
                    "translate_op: FunctionPath [\"type\"] requires \
                     one operand (flowspace/operation.py Type)"
                        .to_string(),
                ));
            }
            Ok(vec![FlowspaceOp::new("type", arg_hls, result)])
        }
        FunctionPathHighLevel::DynCall => {
            if arg_hls.is_empty() {
                return Err(TyperError::message(
                    "translate_op: FunctionPath [\"simple_call\"] / \
                     [\"__dyn_call\"] requires args[0] as the callable \
                     (flowspace/operation.py SimpleCall.eval)"
                        .to_string(),
                ));
            }
            Ok(vec![FlowspaceOp::new("simple_call", arg_hls, result)])
        }
        FunctionPathHighLevel::JitForceVirtualizable => {
            let callable = Hlvalue::Constant(Constant::new(ConstValue::HostObject(
                HostObject::new_builtin_callable(
                    "pyre_interpreter.executioncontext.jit_force_virtualizable",
                ),
            )));
            let mut call_args = Vec::with_capacity(arg_hls.len() + 1);
            call_args.push(callable);
            call_args.extend(arg_hls);
            Ok(vec![FlowspaceOp::new("simple_call", call_args, result)])
        }
        FunctionPathHighLevel::CoreBridge(opname) => {
            Ok(vec![FlowspaceOp::new(opname, arg_hls, result)])
        }
        FunctionPathHighLevel::GetsliceMinusOne => {
            let slice = arg_hls.into_iter().next().expect("slice arg");
            Ok(vec![FlowspaceOp::new(
                "getslice",
                vec![
                    slice,
                    Hlvalue::Constant(Constant::new(ConstValue::Int(0))),
                    Hlvalue::Constant(Constant::new(ConstValue::Int(-1))),
                ],
                result,
            )])
        }
        FunctionPathHighLevel::GetsliceRangeTo => {
            let mut args = arg_hls.into_iter();
            let slice = args.next().expect("slice arg");
            let end = args.next().expect("RangeTo end arg");
            Ok(vec![FlowspaceOp::new(
                "getslice",
                vec![
                    slice,
                    Hlvalue::Constant(Constant::new(ConstValue::Int(0))),
                    end,
                ],
                result,
            )])
        }
        FunctionPathHighLevel::GetsliceRangeFrom => {
            let mut args = arg_hls.into_iter();
            let slice = args.next().expect("slice arg");
            let start = args.next().expect("RangeFrom start arg");
            Ok(vec![FlowspaceOp::new(
                "getslice",
                vec![
                    slice,
                    start,
                    Hlvalue::Constant(Constant::new(ConstValue::None)),
                ],
                result,
            )])
        }
        FunctionPathHighLevel::GetsliceRange => {
            Ok(vec![FlowspaceOp::new("getslice", arg_hls, result)])
        }
        FunctionPathHighLevel::StringByteGetitem => {
            let mut args = arg_hls.into_iter();
            let string = args.next().expect("string byte-view arg");
            let index = args.next().expect("string byte index arg");
            let byte = Hlvalue::Variable(Variable::new());
            Ok(vec![
                FlowspaceOp::new("getitem", vec![string, index], byte.clone()),
                FlowspaceOp::new("ord", vec![byte], result),
            ])
        }
        FunctionPathHighLevel::ArrayRepeat | FunctionPathHighLevel::VecFromElem => {
            let mut iter = arg_hls.into_iter();
            let fill = iter.next().expect("repeat fill arg");
            let count = iter.next().expect("repeat count arg");
            let list = Hlvalue::Variable(Variable::new());
            Ok(vec![
                FlowspaceOp::new("newlist", vec![fill], list.clone()),
                FlowspaceOp::new("mul", vec![list, count], result),
            ])
        }
        FunctionPathHighLevel::IterNext => Ok(vec![FlowspaceOp::new("next", arg_hls, result)]),
        FunctionPathHighLevel::CoreMinMax(leaf) => {
            let builtin = HOST_ENV.lookup_builtin(leaf).ok_or_else(|| {
                TyperError::message(format!("builtin `{leaf}` missing from HOST_ENV"))
            })?;
            let callable = Hlvalue::Constant(Constant::new(ConstValue::HostObject(builtin)));
            let mut call_args = Vec::with_capacity(arg_hls.len() + 1);
            call_args.push(callable);
            call_args.extend(arg_hls);
            Ok(vec![FlowspaceOp::new("simple_call", call_args, result)])
        }
        FunctionPathHighLevel::CastPointer => {
            if arg_hls.len() != 2 {
                return Err(TyperError::message(format!(
                    "__cast_pointer requires (operand, constant_root), got {}",
                    arg_hls.len()
                )));
            }
            let callable_host = HOST_ENV
                .import_module("rpython.rtyper.lltypesystem.lltype")
                .and_then(|m| m.module_get("cast_pointer"))
                .ok_or_else(|| {
                    TyperError::message(
                        "HOST_ENV lltype module must expose cast_pointer".to_string(),
                    )
                })?;
            let root = match &arg_hls[1] {
                Hlvalue::Constant(c) => c.value.as_pystr().ok_or_else(|| {
                    TyperError::message("__cast_pointer root must be a constant string".to_string())
                })?,
                _ => {
                    return Err(TyperError::message(
                        "__cast_pointer root must be a Constant".to_string(),
                    ));
                }
            };
            let class_host = call_registry.bookkeeper().intern_class_by_qualname(root);
            let mut call_args = Vec::with_capacity(3);
            call_args.push(Hlvalue::Constant(Constant::new(ConstValue::HostObject(
                callable_host,
            ))));
            call_args.push(Hlvalue::Constant(Constant::new(ConstValue::HostObject(
                class_host,
            ))));
            call_args.push(arg_hls[0].clone());
            Ok(vec![FlowspaceOp::new("simple_call", call_args, result)])
        }
        FunctionPathHighLevel::CastInstance => {
            if arg_hls.len() != 2 {
                return Err(TyperError::message(format!(
                    "__cast_instance_intrinsic requires (operand, constant_root), got {}",
                    arg_hls.len()
                )));
            }
            let callable_host = HOST_ENV
                .lookup_builtin(shims::CAST_INSTANCE)
                .ok_or_else(|| {
                    TyperError::message(
                        "__cast_instance_intrinsic missing from HOST_ENV bootstrap".to_string(),
                    )
                })?;
            let callable = Hlvalue::Constant(Constant::new(ConstValue::HostObject(callable_host)));
            let mut call_args = Vec::with_capacity(arg_hls.len() + 1);
            call_args.push(callable);
            call_args.extend(arg_hls);
            Ok(vec![FlowspaceOp::new("simple_call", call_args, result)])
        }
        FunctionPathHighLevel::CastAddress => {
            if arg_hls.len() != 1 {
                return Err(TyperError::message(format!(
                    "__cast_address_intrinsic requires exactly one operand, got {}",
                    arg_hls.len()
                )));
            }
            let callable_host = HOST_ENV
                .lookup_builtin(shims::CAST_ADDRESS)
                .ok_or_else(|| {
                    TyperError::message(
                        "__cast_address_intrinsic missing from HOST_ENV bootstrap".to_string(),
                    )
                })?;
            let mut call_args = Vec::with_capacity(arg_hls.len() + 1);
            call_args.push(Hlvalue::Constant(Constant::new(ConstValue::HostObject(
                callable_host,
            ))));
            call_args.extend(arg_hls);
            Ok(vec![FlowspaceOp::new("simple_call", call_args, result)])
        }
        FunctionPathHighLevel::BuiltinShim(builtin) => {
            let callable_host = HOST_ENV.lookup_builtin(builtin).ok_or_else(|| {
                TyperError::message(format!("{builtin} missing from HOST_ENV bootstrap"))
            })?;
            let callable = Hlvalue::Constant(Constant::new(ConstValue::HostObject(callable_host)));
            let mut call_args = Vec::with_capacity(arg_hls.len() + 1);
            call_args.push(callable);
            call_args.extend(arg_hls);
            Ok(vec![FlowspaceOp::new("simple_call", call_args, result)])
        }
        FunctionPathHighLevel::StringBuilderNew => {
            Ok(vec![FlowspaceOp::new("newstringbuilder", arg_hls, result)])
        }
        FunctionPathHighLevel::StringBuilderAppend => {
            if arg_hls.len() != 2 {
                return Err(TyperError::message(format!(
                    "__majit_stringbuilder_append requires exactly two args \
                     (receiver, piece), got {}",
                    arg_hls.len()
                )));
            }
            let mut iter = arg_hls.into_iter();
            let receiver = iter.next().ok_or_else(|| {
                TyperError::message(
                    "__majit_stringbuilder_append requires a receiver arg".to_string(),
                )
            })?;
            let piece = iter.next().ok_or_else(|| {
                TyperError::message("__majit_stringbuilder_append requires a piece arg".to_string())
            })?;
            let bound_method = Hlvalue::Variable(Variable::new());
            Ok(vec![
                FlowspaceOp::new(
                    "getattr",
                    vec![
                        receiver,
                        Hlvalue::Constant(Constant::new(ConstValue::byte_str("append"))),
                    ],
                    bound_method.clone(),
                ),
                FlowspaceOp::new("simple_call", vec![bound_method, piece], result),
            ])
        }
        FunctionPathHighLevel::StringBuilderBuild => {
            if arg_hls.len() != 1 {
                return Err(TyperError::message(format!(
                    "__majit_stringbuilder_build requires exactly one receiver arg, \
                     got {}",
                    arg_hls.len()
                )));
            }
            let mut iter = arg_hls.into_iter();
            let receiver = iter.next().ok_or_else(|| {
                TyperError::message(
                    "__majit_stringbuilder_build requires a receiver arg".to_string(),
                )
            })?;
            let bound_method = Hlvalue::Variable(Variable::new());
            Ok(vec![
                FlowspaceOp::new(
                    "getattr",
                    vec![
                        receiver,
                        Hlvalue::Constant(Constant::new(ConstValue::byte_str("build"))),
                    ],
                    bound_method.clone(),
                ),
                FlowspaceOp::new("simple_call", vec![bound_method], result),
            ])
        }
        FunctionPathHighLevel::Len => {
            if arg_hls.len() != 1 {
                return Err(TyperError::message(format!(
                    "len operation requires exactly one receiver arg, got {}",
                    arg_hls.len()
                )));
            }
            let mut iter = arg_hls.into_iter();
            let arg = iter.next().ok_or_else(|| {
                TyperError::message("len operation requires a receiver arg".to_string())
            })?;
            Ok(vec![FlowspaceOp::new("len", vec![arg], result)])
        }
        FunctionPathHighLevel::SliceReverse => {
            if arg_hls.len() != 1 {
                return Err(TyperError::message(format!(
                    "slice.reverse requires exactly one receiver arg, got {}",
                    arg_hls.len()
                )));
            }
            let mut iter = arg_hls.into_iter();
            let receiver = iter.next().ok_or_else(|| {
                TyperError::message("slice.reverse requires a receiver arg".to_string())
            })?;
            let bound_method = Hlvalue::Variable(Variable::new());
            Ok(vec![
                FlowspaceOp::new(
                    "getattr",
                    vec![
                        receiver,
                        Hlvalue::Constant(Constant::new(ConstValue::byte_str("reverse"))),
                    ],
                    bound_method.clone(),
                ),
                FlowspaceOp::new("simple_call", vec![bound_method], result),
            ])
        }
        FunctionPathHighLevel::VecCtor => {
            // One-word `Vec::new` is the RustVec header (`emit_vec_new`
            // already rewrites to `ll_vec_newemptylist_*`). A residual
            // `vec::Vec::new` whose result is that stamped header must
            // annotate as `SomeRustVec`: kwargs storage is a Tuple of
            // those headers, and `List ∪ RustVec` has no union arm
            // (`llannotation.py`).
            if let Some(header) = op.result.as_ref().and_then(|var| var.concretetype())
                && let Some(item) =
                    crate::translator::rtyper::rrustvec::rust_vec_item_lltype(&header)
            {
                let kind = crate::translator::rtyper::rrustvec::rust_vec_item_kind(&header)
                    .ok_or_else(|| {
                        crate::translator::rtyper::rrustvec::rust_vec_no_leaf_error(
                            "newemptylist",
                            item,
                        )
                    })?;
                return rust_vec_helper_ops(
                    majit_ir::rvec::VecOp::NewEmpty,
                    kind,
                    arg_hls,
                    result,
                    op.result.as_ref(),
                );
            }
            Ok(vec![FlowspaceOp::new("newlist", vec![], result)])
        }
        // `Vec::deref(&v)` is `v.as_slice()`: a view of the same header, so
        // the result is `same_as` the receiver (`rtyper.py` internal
        // renaming op).
        FunctionPathHighLevel::VecDeref => {
            if arg_hls.len() != 1 {
                return Err(TyperError::message(format!(
                    "Vec::deref requires exactly one arg (receiver), got {}",
                    arg_hls.len()
                )));
            }
            Ok(vec![FlowspaceOp::new("same_as", arg_hls, result)])
        }
        FunctionPathHighLevel::NewlistHint => {
            if arg_hls.len() != 1 {
                return Err(TyperError::message(format!(
                    "try_pyobject_vec_with_capacity requires exactly one size hint, got {}",
                    arg_hls.len()
                )));
            }
            Ok(vec![FlowspaceOp::new("newlist_hint", arg_hls, result)])
        }
        FunctionPathHighLevel::VecPush => {
            if arg_hls.len() != 2 {
                return Err(TyperError::message(format!(
                    "Vec::push requires exactly two args (receiver, item), got {}",
                    arg_hls.len()
                )));
            }
            let mut iter = arg_hls.into_iter();
            let receiver = iter.next().ok_or_else(|| {
                TyperError::message("Vec::push requires a receiver arg".to_string())
            })?;
            let item = iter
                .next()
                .ok_or_else(|| TyperError::message("Vec::push requires an item arg".to_string()))?;
            let bound_method = Hlvalue::Variable(Variable::new());
            Ok(vec![
                FlowspaceOp::new(
                    "getattr",
                    vec![
                        receiver,
                        Hlvalue::Constant(Constant::new(ConstValue::byte_str("append"))),
                    ],
                    bound_method.clone(),
                ),
                FlowspaceOp::new("simple_call", vec![bound_method, item], result),
            ])
        }
        FunctionPathHighLevel::VecPop => {
            if arg_hls.len() != 1 {
                return Err(TyperError::message(format!(
                    "Vec::pop requires exactly one arg (receiver), got {}",
                    arg_hls.len()
                )));
            }
            let mut iter = arg_hls.into_iter();
            let receiver = iter.next().ok_or_else(|| {
                TyperError::message("Vec::pop requires a receiver arg".to_string())
            })?;
            let bound_method = Hlvalue::Variable(Variable::new());
            Ok(vec![
                FlowspaceOp::new(
                    "getattr",
                    vec![
                        receiver,
                        Hlvalue::Constant(Constant::new(ConstValue::byte_str("pop"))),
                    ],
                    bound_method.clone(),
                ),
                FlowspaceOp::new("simple_call", vec![bound_method], result),
            ])
        }
        FunctionPathHighLevel::VecSetLen => {
            if arg_hls.len() != 2 {
                return Err(TyperError::message(format!(
                    "Vec::set_len requires exactly two args (receiver, new_len), got {}",
                    arg_hls.len()
                )));
            }
            let mut iter = arg_hls.into_iter();
            let receiver = iter.next().ok_or_else(|| {
                TyperError::message("Vec::set_len requires a receiver arg".to_string())
            })?;
            let new_len = iter.next().ok_or_else(|| {
                TyperError::message("Vec::set_len requires a new_len arg".to_string())
            })?;
            Ok(vec![FlowspaceOp::new(
                "setattr",
                vec![
                    receiver,
                    Hlvalue::Constant(Constant::new(ConstValue::byte_str("len"))),
                    new_len,
                ],
                result,
            )])
        }
        FunctionPathHighLevel::VecTruncate => {
            if arg_hls.len() != 2 {
                return Err(TyperError::message(format!(
                    "Vec::truncate requires exactly two args (receiver, new_len), got {}",
                    arg_hls.len()
                )));
            }
            let mut iter = arg_hls.into_iter();
            let receiver = iter.next().ok_or_else(|| {
                TyperError::message("Vec::truncate requires a receiver arg".to_string())
            })?;
            let new_len = iter.next().ok_or_else(|| {
                TyperError::message("Vec::truncate requires a new_len arg".to_string())
            })?;
            vec_truncate_delslice(receiver, new_len, result)
        }
        FunctionPathHighLevel::VecClear => {
            if arg_hls.len() != 1 {
                return Err(TyperError::message(format!(
                    "Vec::clear requires exactly one arg (receiver), got {}",
                    arg_hls.len()
                )));
            }
            let receiver = arg_hls.into_iter().next().ok_or_else(|| {
                TyperError::message("Vec::clear requires a receiver arg".to_string())
            })?;
            vec_truncate_delslice(
                receiver,
                Hlvalue::Constant(Constant::new(ConstValue::Int(0))),
                result,
            )
        }
        FunctionPathHighLevel::DelsliceRange => {
            if arg_hls.len() != 3 {
                return Err(TyperError::message(format!(
                    "__delslice_range requires exactly three args (receiver, start, stop), got {}",
                    arg_hls.len()
                )));
            }
            Ok(vec![FlowspaceOp::new("delslice", arg_hls, result)])
        }
        FunctionPathHighLevel::VecIndex => {
            if arg_hls.len() != 2 {
                return Err(TyperError::message(format!(
                    "Vec::index / index_mut require exactly two args (receiver, index), got {}",
                    arg_hls.len()
                )));
            }
            Ok(vec![FlowspaceOp::new("getitem", arg_hls, result)])
        }
        FunctionPathHighLevel::MutexGuardDeref => {
            if arg_hls.len() != 1 {
                return Err(TyperError::message(format!(
                    "MutexGuard::deref / deref_mut require exactly one arg, got {}",
                    arg_hls.len()
                )));
            }
            Ok(vec![FlowspaceOp::new("same_as", arg_hls, result)])
        }
        FunctionPathHighLevel::SliceIterEnumerate => {
            if arg_hls.len() != 1 {
                return Err(TyperError::message(format!(
                    "IterMut::enumerate requires exactly one receiver arg, got {}",
                    arg_hls.len()
                )));
            }
            let builtin = HOST_ENV.lookup_builtin("enumerate").ok_or_else(|| {
                TyperError::message("builtin `enumerate` missing from HOST_ENV".to_string())
            })?;
            let callable = Hlvalue::Constant(Constant::new(ConstValue::HostObject(builtin)));
            let mut call_args = Vec::with_capacity(2);
            call_args.push(callable);
            call_args.extend(arg_hls);
            Ok(vec![FlowspaceOp::new("simple_call", call_args, result)])
        }
        FunctionPathHighLevel::VecExtendFromSlice => {
            if arg_hls.len() != 2 {
                return Err(TyperError::message(format!(
                    "Vec::extend_from_slice requires exactly two args \
                     (receiver, slice), got {}",
                    arg_hls.len()
                )));
            }
            let mut iter = arg_hls.into_iter();
            let receiver = iter.next().ok_or_else(|| {
                TyperError::message("Vec::extend_from_slice requires a receiver arg".to_string())
            })?;
            let source = iter.next().ok_or_else(|| {
                TyperError::message(
                    "Vec::extend_from_slice requires a source-slice arg".to_string(),
                )
            })?;
            let bound_method = Hlvalue::Variable(Variable::new());
            Ok(vec![
                FlowspaceOp::new(
                    "getattr",
                    vec![
                        receiver,
                        Hlvalue::Constant(Constant::new(ConstValue::byte_str("extend"))),
                    ],
                    bound_method.clone(),
                ),
                FlowspaceOp::new("simple_call", vec![bound_method, source], result),
            ])
        }
        FunctionPathHighLevel::RdictInsertOrGet(leaf) => {
            emit_rdict_insert_or_get(leaf, arg_hls, result)
        }
    }
}

pub fn translate_op(
    op: &SpaceOperation,
    value_map: &HashMap<Variable, Hlvalue>,
    // The call registry is consulted by the `OpKind::Call::FunctionPath`
    // arm to resolve a registered `(HostObject, FunctionDesc)` pair
    // and emit a flowspace `simple_call` (`operation.py`,
    // `rpbc.rs`'s `FunctionRepr::rtype_simple_call`).  Empty registry
    // callsites surface a distinct fail-loud message; producers
    // must pre-register every reachable FunctionPath.
    call_registry: &crate::translator::rtyper::call_registry::CallRegistry,
) -> Result<Vec<FlowspaceOp>, TyperError> {
    // Unit-variant ctors (`StepResult::Continue`, `LoopResult::Done`, …)
    // pre-fold to `Hlvalue::Constant(HostObject(prebuilt_instance))` in the
    // pre-pass (see `legacy_const_define_hlvalue`).  Skip translation here
    // so they do not double-emit as `simple_call(HostClass(qualname))` —
    // matches the `ConstInt`/`ConstBool`/`ConstFloat` pattern below (the
    // pre-pass owns the slot's `Hlvalue::Constant`, translate_op emits no
    // FlowspaceOp).  `op_canraise` consults the same predicate, so it
    // reports these — and only these — transparent ctors as non-raising.
    if is_elided_unit_variant_ctor(&op.kind) {
        return Ok(Vec::new());
    }
    // String-literal define-ops pre-fold to `Constant('text')` the same
    // way (see `is_str_const_define`); the pre-pass owns the slot's
    // `Hlvalue::Constant`, translate_op emits no FlowspaceOp.
    if crate::model::is_str_const_define(&op.kind) {
        return Ok(Vec::new());
    }
    // Function-item define-ops pre-fold to a constant carrier the same
    // way (see `is_fn_const_define`); consumers that need the address
    // recover the real path by stripping the synthetic head.
    if is_fn_const_define(&op.kind) {
        return Ok(Vec::new());
    }
    // Prebuilt-constant-array define-ops pre-fold to `Constant(list)` the
    // same way (see `is_const_int_array_define`); the pre-pass owns the
    // slot's `Hlvalue::Constant`, translate_op emits no FlowspaceOp.
    if is_const_prebuilt_array_define(&op.kind) {
        return Ok(Vec::new());
    }
    match &op.kind {
        // ─── Skipped: fully consumed by other adapter infrastructure ───
        OpKind::Input { .. } => Ok(Vec::new()),
        // `rarithmetic.r_longlonglong` / `r_ulonglonglong` define-ops
        // (`bookkeeper.py immutablevalue`) fold in
        // `legacy_const_define_hlvalue` the same way `ConstInt` does.
        OpKind::ConstInt(_)
        | OpKind::ConstFnAddr { .. }
        | OpKind::ConstVtable { .. }
        | OpKind::ConstUInt(_)
        | OpKind::ConstInt128(_)
        | OpKind::ConstUInt128(_)
        | OpKind::ConstBool(_)
        | OpKind::ConstFloat(_)
        | OpKind::ConstStr(_)
        | OpKind::ConstInternedStr(_)
        | OpKind::ConstRefNull
        | OpKind::ConstNone
        | OpKind::ConstRefAddr(_)
        | OpKind::ConstPrebuilt { .. } => Ok(Vec::new()),
        // Class tokens are constants (`legacy_const_define_hlvalue`).
        // Emitting them again would look up a result the define already owns.
        OpKind::ConstRef(obj) if obj.is_class() => Ok(Vec::new()),
        // ─── Skipped: pyre JIT trace markers without a flowspace peer ───
        // `GuardTrue` / `GuardFalse` / `GuardValue` are JIT-side
        // assertions emitted by pyre's tracer — they constrain the
        // runtime value of an existing SSA operand and produce no new
        // SSA result.  `VableForce` is a virtualizable-flush hint
        // (`hint_force_virtualizable`, no operands, no result).
        // RPython's flowspace abstract interpreter does not have any
        // of these at the high-level rtyper input
        // (`rpython/flowspace/operation.py:475-510`); the equivalent
        // checks appear later in `pyjitpl` / `codewriter` after the
        // rtyper has already lowered to lltype.  For the type
        // resolution pass driven by `specialize_legacy_graph` they
        // are pure no-ops: skipping them preserves the SSA chain
        // (any operand they read is defined elsewhere; the absence
        // of a result means no consumer is left unsatisfied).
        OpKind::GuardTrue { .. }
        | OpKind::GuardFalse { .. }
        | OpKind::GuardValue { .. }
        | OpKind::VableForce { .. } => Ok(Vec::new()),

        // `hint(x, **kwds)` (`OpKind::Hint`): promote kinds are an
        // annotation identity (`rtyper.py` internal renaming / genc no-op).
        // `access_directly` / `fresh_virtualizable` / `access_directly=False`
        // are `rlib/jit.py` `hint` ExtRegistryEntry — they mint or strip
        // flags. The front lowered the call to `OpKind::Hint`; reify the
        // Entry as `simple_call` so `default_specialize` sees the flag.
        OpKind::Hint { value, kind } => {
            let value_hl = lookup_operand(value_map, value, op, "value")?;
            let result = resolve_result_hlvalue(op, value_map)?;
            Ok(virtualizable_hint_ops(*kind, value_hl, result))
        }

        // ─── pyre-only `OpKind::Abort` marker ───
        // Front-end `lower_expr::stop_unsupported` / `continue_with_unknown`
        // emit this when the surface Rust DSL hits an unsupported
        // expression form (unsupported lit, ForLoop, Closure, Macro,
        // …).  RPython upstream raises `FlowingError`
        // (`flowspace/flowcontext.py`) and drops the function
        // before annotator/rtyper see it, so there is no upstream
        // analogue.  A `SomeInstance(None) -> Ptr -> GcRef`
        // synthesis is not used because the `classdef=None` result
        // trips downstream `find_attribute` lookups.
        //
        // Post-`FORCE_ATTRIBUTES_INTO_CLASSES` pre-population (struct
        // field projection by `register_struct_fields`) impl-method
        // `self` narrows to a populated
        // ClassDef, so the original classdef:None cascade is no longer
        // triggered by the receiver projection.  Abort's own
        // result_var is still un-narrowed, but every front-end
        // emit-site falls into one of two shapes:
        //
        //   (a) `stop_unsupported` — pushes Abort and returns
        //       `Err(FlowingError::Unsupported)`; the parent `?`
        //       ladder aborts the body before any operand reads the
        //       result_var.  No downstream consumer ⇒ skipping is
        //       safe.
        //
        //   (b) `continue_with_unknown` — pushes Abort and returns
        //       the result_var as a `Lowered.value`.  Callers may
        //       consume it; for those, the absent translate output
        //       leaves the result_var unmapped in `value_to_var`,
        //       and the first consumer surfaces a fail-loud
        //       "undefined operand" message that
        //       `is_known_unported` classifies as Skip — same
        //       outcome as the prior "post-rtyper jtransform
        //       variant" Skip, just at a more localised site.
        //
        // Each emit-site is retired by lowering the
        // specific expression form properly (`ConstStr`, `Range`,
        // `Closure`, etc.); until each is lowered, this
        // arm absorbs the placeholder silently so the dual-gate
        // doesn't have to round-trip through a TyperError just to
        // re-classify as Skip.
        OpKind::Abort { .. } => Ok(Vec::new()),

        // ─── `newtuple` — RPython `BUILD_TUPLE` / `space.newtuple` ───
        // `PureOperation` (`operation.py`).  Each `args[i]`
        // Variable is routed through `value_map` so the legacy
        // flowspace SpaceOperation references the same Hlvalue
        // identities the graph validator (`checkgraph`) tracks; using
        // raw model-side Variables here would trip
        // "variable used before definition" when an earlier op
        // remapped its result to a different legacy Variable.
        OpKind::NewTuple { args } => {
            let mut hl_args: Vec<Hlvalue> = Vec::with_capacity(args.len());
            for (i, var) in args.iter().enumerate() {
                let role = format!("arg{i}");
                hl_args.push(lookup_operand(value_map, var, op, &role)?);
            }
            let result = resolve_result_hlvalue(op, value_map)?;
            Ok(vec![FlowspaceOp::new("newtuple", hl_args, result)])
        }

        // ─── `newlist` — RPython `BUILD_LIST` / `space.newlist` ───
        // `PureOperation`.  Same operand-routing discipline as
        // `newtuple`: each `args[i]` Variable goes through `value_map`
        // so the legacy SpaceOperation references the Hlvalue identities
        // `checkgraph` tracks.
        OpKind::NewList { args } => {
            let mut hl_args: Vec<Hlvalue> = Vec::with_capacity(args.len());
            for (i, var) in args.iter().enumerate() {
                let role = format!("arg{i}");
                hl_args.push(lookup_operand(value_map, var, op, &role)?);
            }
            let result = resolve_result_hlvalue(op, value_map)?;
            Ok(vec![FlowspaceOp::new("newlist", hl_args, result)])
        }

        // ─── `getslice` — RPython `l[start:stop]` / `space.getslice` ───
        // `PureOperation` (`operation.py`).  The three operands are
        // `(list, start, stop)`, each routed through `value_map` so the
        // legacy SpaceOperation references the Hlvalue identities
        // `checkgraph` tracks.  The annotator's `getslice` handler
        // (`unaryop.py`) builds a fresh `listdef.offspring`, and the
        // rtyper's `rtype_getslice` (`rlist.py`) lowers it to a
        // `gendirectcall` of the per-kind `ll_listslice_*` helper.
        OpKind::GetSlice { args } => {
            let mut hl_args: Vec<Hlvalue> = Vec::with_capacity(args.len());
            for (i, var) in args.iter().enumerate() {
                let role = format!("arg{i}");
                hl_args.push(lookup_operand(value_map, var, op, &role)?);
            }
            let result = resolve_result_hlvalue(op, value_map)?;
            Ok(vec![FlowspaceOp::new("getslice", hl_args, result)])
        }

        // `rlist.py` `ll_extend_with_str_slice_startonly` as
        // `extend_with_charp(lst, cp, count)`.
        OpKind::ExtendWithCharp { lst, cp, count } => {
            let hl_args = vec![
                lookup_operand(value_map, lst, op, "lst")?,
                lookup_operand(value_map, cp, op, "cp")?,
                lookup_operand(value_map, count, op, "count")?,
            ];
            let result = resolve_result_hlvalue(op, value_map)?;
            Ok(vec![FlowspaceOp::new("extend_with_charp", hl_args, result)])
        }

        // ─── `New` / `NewWithVtable` — boxing GC allocation ───
        // The model-graph op carries the boxing struct leaf `owner` and flows
        // straight to the codewriter/assembler (`new_with_vtable`).  For the
        // ephemeral annotation / rtype type-oracle it mirrors the
        // `SyntheticTransparentCtor` struct path: `instantiate(cls)` against
        // the interned class host annotates the result as a fresh
        // `SomeInstance(owner)`.  `getuniqueclassdef_for_struct_root` first
        // forces the struct's field rows to be projected so the trailing
        // payload `FieldWrite(result, …)` resolves.
        // A leftover `GcArray` ITEM ctor (`rordereddict.py` `DICTENTRY`)
        // is not an rtyped shape: `get_ll_dict` builds `GcArray(DICTENTRY)`
        // and `_ll_malloc_entries` allocates the array. A ClassDef intern
        // would make mix-level `cast_instance_to_base_ptr` / `llstr` stores
        // setattr through `SomeInstance` and union `Ptr ∪ Instance`.
        OpKind::New { owner, .. } | OpKind::NewWithVtable { owner, .. } => {
            // `rptr.py` `InteriorPtrRepr.rtype_getitem` allocates a low-level
            // GcStruct, not an instance of a shared class named Interior.
            // Its parent pointer is part of the TYPE (`lltype.py`
            // `Ptr._interior_ptr_type_with_index`). Keep ann_malloc's
            // SomePtr so unrelated entry arrays cannot union at `ptr`.
            if let Some(LowLevelType::Ptr(ptr)) = op.result.as_ref().and_then(|v| v.concretetype())
                && let crate::translator::rtyper::lltypesystem::lltype::PtrTarget::Struct(st) =
                    ptr.TO
                && st._hints.get("interior_ptr_type") == Some(&ConstValue::Bool(true))
            {
                let ty = LowLevelType::Struct(Box::new(st));
                let result = resolve_result_hlvalue(op, value_map)?;
                seed_malloc_result_annotation(&result, ty.clone());
                let mut flags = indexmap::IndexMap::new();
                flags.insert(ConstValue::byte_str("flavor"), ConstValue::byte_str("gc"));
                return Ok(vec![FlowspaceOp::new(
                    "malloc",
                    vec![
                        Hlvalue::Constant(Constant::new(ConstValue::LowLevelType(Box::new(ty)))),
                        Hlvalue::Constant(Constant::new(ConstValue::Dict(flags.into()))),
                    ],
                    result,
                )]);
            }
            let bk = call_registry.bookkeeper();
            let result = resolve_result_hlvalue(op, value_map)?;
            if bk.struct_fields.borrow().as_ref().is_some_and(|reg| {
                crate::annotator::bookkeeper::struct_root_template_is_gcarray_item(reg, owner)
            }) {
                return Err(TyperError::message(format!(
                    "translate_op: allocation owner {owner:?} is a GcArray ITEM Struct \
                     (rordereddict.py DICTENTRY). get_ll_dict builds GcArray(DICTENTRY); \
                     _ll_malloc_entries allocates the array; a standalone ITEM malloc \
                     is not an rtyped shape"
                )));
            }
            bk.getuniqueclassdef_for_struct_root(owner).map_err(|e| {
                TyperError::message(format!(
                    "translate_op: allocation owner {owner:?} is not a known struct root: {e}"
                ))
            })?;
            Ok(vec![instantiate_op(
                bk.intern_class_by_qualname(owner),
                result,
            )?])
        }

        // ─── `LoadStatic` — single-segment static lookup ─
        // Pyre-only marker emitted by the frontend when a path
        // expression resolves to a crate-level `static` declaration
        // (SHOUTY_CASE constant like `GC_WEAKREF_BOX_TYPE`).  RPython
        // peer: `LOAD_GLOBAL` (`flowspace/flowcontext.py`)
        // resolves the name lookup to a `Constant(value)` directly
        // — no SpaceOperation is emitted, and the bound `Variable`
        // *is* the graph-level definition.  Pyre always emits an op
        // here so cross-block reads have a defined producer (the
        // `checkgraph` defining-var set requires every operand to
        // trace to an op result or `Block.inputargs`).
        //
        // When `extract_static_decls` could fold the static's
        // RHS to a `ConstValue` (`bool` / integer / float / string
        // literals + `const { LIT }` block wrapper), the adapter emits
        // `same_as(Constant(value))` — the concrete `Constant` shape PyPy
        // `LOAD_GLOBAL` pushes.  Unresolved RHS values are rejected here:
        // allowing a path-string sentinel to survive would create a
        // `same_as/*` JitCode opcode, but RPython's blackhole only has
        // `int_same_as/i>i` for test hints.
        OpKind::LoadStatic {
            segments, value, ..
        } => {
            let Some(v) = value else {
                return Err(TyperError::message(format!(
                    "translate_op: unresolved LoadStatic {segments:?} has no RPython \
                     JitCode counterpart; fold the static to a Constant before rtyper"
                )));
            };
            let constant = Hlvalue::Constant(Constant::new(v.clone()));
            let result = resolve_result_hlvalue(op, value_map)?;
            Ok(vec![FlowspaceOp::new("same_as", vec![constant], result)])
        }

        // ─── Pre-rtyper opname normalization ───
        // `front::mir::binop_label` emits Rust-side
        // names (`bitand`, `bitor`, `bitxor`, `add_assign`, ...).
        // RPython flowspace registers operators via
        // `add_operator('and_', 2, ...)` etc.
        // (`rpython/flowspace/operation.py`): `and_`, `or_`,
        // `xor`, `inplace_add`, `inplace_sub`, ...  Translate the
        // pyre-side name to its RPython counterpart so the rtyper's
        // `translate_op` arm matching (`rtyper.rs`) finds
        // the proper `pair_rtype_*` dispatch.
        OpKind::BinOp {
            op: opname,
            lhs,
            rhs,
            result_ty,
        } => {
            let l = lookup_operand(value_map, lhs, op, "lhs")?;
            let r = lookup_operand(value_map, rhs, op, "rhs")?;
            let result = resolve_result_hlvalue(op, value_map)?;
            let normalized = normalize_binop_name(opname)?;
            if result_ty == &crate::model::ValueType::Unsigned && !opname.ends_with("_ovf") {
                // The model graph retains the Rust result type, while the
                // RPython annotator derives arithmetic signedness solely from
                // operand annotations. This matters for checked Rust MIR:
                // `(usize, bool)` is scalarized to its `.0` value, but `len`
                // and an integer literal otherwise make `sub` infer a signed
                // SomeInteger. Re-express the result's Rust `usize` type as
                // the orthodox RPython `r_uint(value)` conversion. Its
                // extregistry annotation is
                // `SomeInteger(unsigned=True, knowntype=Ruint)`, which also
                // carries non-negativity by type (`unsigned or nonneg`).
                let module = HOST_ENV
                    .import_module("rpython.rlib.rarithmetic")
                    .ok_or_else(|| {
                        TyperError::message(
                            "rpython.rlib.rarithmetic missing from HOST_ENV bootstrap".to_string(),
                        )
                    })?;
                let callable_host = module.module_get("r_uint").ok_or_else(|| {
                    TyperError::message(
                        "rarithmetic.r_uint missing from HOST_ENV bootstrap".to_string(),
                    )
                })?;
                let scalar = Variable::new();
                Ok(vec![
                    FlowspaceOp::new(normalized, vec![l, r], Hlvalue::Variable(scalar.clone())),
                    FlowspaceOp::new(
                        "simple_call",
                        vec![
                            Hlvalue::Constant(Constant::new(ConstValue::HostObject(callable_host))),
                            Hlvalue::Variable(scalar),
                        ],
                        result,
                    ),
                ])
            } else {
                Ok(vec![FlowspaceOp::new(normalized, vec![l, r], result)])
            }
        }

        // ─── Pre-rtyper opname normalization for unary ops ───
        // `front::mir::unary_op_label` emits Rust-side
        // names (`neg`, `not`, `deref`).  RPython flowspace registers
        // unary operators via `add_operator('neg', 1, ..)` /
        // `add_operator('invert', 1, ..)` /
        // `add_operator('pos', 1, ..)` etc.
        // (`rpython/flowspace/operation.py`).  Translate the
        // pyre-side name to its RPython counterpart so the rtyper's
        // unary dispatch (`rtyper.rs` `translate_op_*`) finds
        // the proper `unary_rtype_*` arm.
        OpKind::UnaryOp {
            op: opname,
            operand,
            result_ty,
        } => {
            let v = lookup_operand(value_map, operand, op, "operand")?;
            let result = resolve_result_hlvalue(op, value_map)?;
            // Remaining frontend sites still emit these as UnaryOp
            // (`emit_host_cast_llop`, `dyn_fat`, the
            // `pyobject_from_constant_addr` rewrite). Typed ptr casts
            // have no flowspace unary (`normalize_unary_op_name`);
            // `cast_int_to_ptr(PTRTYPE, oddint)` (`lltype.py`);
            // `cast_ptr_to_int` stays unary.
            // Same-width Signed↔Unsigned is `rint.py`
            // `IntegerRepr.convert_from_to`. The front emits
            // `cast_int_to_uint` / `cast_uint_to_int`; rtype those as
            // `simple_call(rarithmetic.r_uint)` / `simple_call(intmask)`
            // (`rbuiltin.py` `rtype_r_uint` / `rtype_intmask`).
            // `jtransform.py` `Transformer.rewrite_op_cast_int_to_uint` /
            // `rewrite_op_cast_uint_to_int` (`pass`) drop the convert.
            if opname == "cast_int_to_uint" || opname == "cast_uint_to_int" {
                let host_name = if opname == "cast_int_to_uint" {
                    "r_uint"
                } else {
                    "intmask"
                };
                let callable_host = HOST_ENV
                    .import_module("rpython.rlib.rarithmetic")
                    .and_then(|m| m.module_get(host_name))
                    .ok_or_else(|| {
                        TyperError::message(format!(
                            "rarithmetic.{host_name} missing from HOST_ENV bootstrap"
                        ))
                    })?;
                return Ok(vec![FlowspaceOp::new(
                    "simple_call",
                    vec![
                        Hlvalue::Constant(Constant::new(ConstValue::HostObject(callable_host))),
                        v,
                    ],
                    result,
                )]);
            }
            if opname == "cast_int_to_ptr" || opname == "cast_ptr_to_int" {
                let callable_host = HOST_ENV
                    .import_module("rpython.rtyper.lltypesystem.lltype")
                    .and_then(|m| m.module_get(opname))
                    .ok_or_else(|| {
                        TyperError::message(format!("HOST_ENV lltype module must expose {opname}"))
                    })?;
                let callable =
                    Hlvalue::Constant(Constant::new(ConstValue::HostObject(callable_host)));
                let args = if opname == "cast_int_to_ptr" {
                    vec![callable, ptrtype_constant_from_result_ty(op, result_ty)?, v]
                } else {
                    vec![callable, v]
                };
                return Ok(vec![FlowspaceOp::new("simple_call", args, result)]);
            }
            Ok(vec![FlowspaceOp::new(
                normalize_unary_op_name(opname)?,
                vec![v],
                result,
            )])
        }

        // ─── `isinstance` — RPython `space.isinstance(obj, cls)` ───
        // `flowspace/operation.py:259 isinstance → OpKind::IsInstance`.
        // Emitted pre-rtyper by `front/ast.rs` at `TupleStruct` /
        // composite match-cascade payload sites where a unit-variant
        // ptr_eq does not suffice. The rtyper dispatches `"isinstance"`
        // at `rtyper.rs`'s `translate_unary_operation` →
        // `InstanceRepr::rtype_isinstance`, which mints either a
        // per-class `ll_isinstance_const_*` helper (Constant
        // `class_carrier`) or the generic `ll_isinstance` helper
        // (Variable `class_carrier`).
        OpKind::IsInstance {
            obj, class_carrier, ..
        } => {
            let obj_hl = lookup_operand(value_map, obj, op, "obj")?;
            let cls_hl = lookup_operand(value_map, class_carrier, op, "class_carrier")?;
            let result = resolve_result_hlvalue(op, value_map)?;
            Ok(vec![FlowspaceOp::new(
                "isinstance",
                vec![obj_hl, cls_hl],
                result,
            )])
        }

        // ─── FieldRead / FieldWrite ports ───
        // RPython `flowspace/operation.py GetAttr.opname = 'getattr'`
        // and `setattr` (operation.py: same module). The high-level
        // attribute-access op carries the field name as a
        // `ConstValue::ByteStr` (Python 2 `str`), matching the rtyper's
        // `rtype_getattr` / `rtype_setattr` dispatch
        // (`rtyper.rs`'s `translate_operation`). InstanceRepr later lowers the
        // `getattr`/`setattr` op into a `getfield_*` / `setfield_*`
        // bytecode keyed on the field's lltype kind.
        OpKind::FieldRead { base, field, .. }
            if field.name == "length"
                && field
                    .owner_root
                    .as_deref()
                    .is_some_and(crate::front::mir::is_str_length_field_class_root) =>
        {
            // `Utf8Str` / `LowlevelStringHeader` carry the `rstr.py STR`
            // layout, which the bookkeeper annotates as `SomeString`: the
            // length word is `len(s)` (`LLHelpers.ll_strlen`), not a
            // `getattr` the string repr has no attribute for.
            let base_hl = lookup_operand(value_map, base, op, "base")?;
            let result = resolve_result_hlvalue(op, value_map)?;
            Ok(vec![FlowspaceOp::new("len", vec![base_hl], result)])
        }
        OpKind::FieldRead {
            base, field, ty, ..
        } => {
            let base_hl = lookup_operand(value_map, base, op, "base")?;
            let result = resolve_result_hlvalue(op, value_map)?;
            if field.taken_by_address
                && field.owner_declared_gc == Some(false)
                && *ty == crate::model::ValueType::Int
            {
                // `llmemory.cast_ptr_to_adr` plus `offsetof`: a raw slot
                // borrow names storage, not the current field value.
                // The byte offset comes from the same layout as codewriter
                // `rewrite_op_getsubstruct`, including a GC owner's raw cell.
                let owner = field
                    .owner_root
                    .as_deref()
                    .ok_or_else(|| TyperError::message("field address without an owner"))?;
                let sid = field
                    .owner_id
                    .unwrap_or_else(|| majit_ir::descr::StructId::from_canonical(owner));
                let offset = call_registry
                    .bookkeeper()
                    .struct_layouts
                    .borrow()
                    .as_ref()
                    .and_then(|layouts| layouts.borrow().get(&sid).cloned())
                    .and_then(|layout| {
                        layout
                            .fields
                            .iter()
                            .find(|f| f.name == field.name)
                            .map(|f| f.offset)
                    })
                    .ok_or_else(|| {
                        TyperError::message(format!(
                            "field address missing layout: {owner}.{}",
                            field.name
                        ))
                    })?;
                let mut ops = Vec::new();
                let address = if base
                    .concretetype()
                    .as_ref()
                    .map(crate::model::getkind)
                    .unwrap_or(crate::model::ConcreteType::GcRef)
                    == crate::model::ConcreteType::GcRef
                {
                    let callable = HOST_ENV
                        .import_module("rpython.rtyper.lltypesystem.lltype")
                        .and_then(|m| m.module_get("cast_ptr_to_int"))
                        .ok_or_else(|| TyperError::message("lltype.cast_ptr_to_int missing"))?;
                    let address = Hlvalue::Variable(Variable::new());
                    ops.push(FlowspaceOp::new(
                        "simple_call",
                        vec![
                            Hlvalue::Constant(Constant::new(ConstValue::HostObject(callable))),
                            base_hl,
                        ],
                        address.clone(),
                    ));
                    address
                } else {
                    base_hl
                };
                seed_raw_item_annotation(&result, LowLevelType::Signed);
                ops.push(FlowspaceOp::new(
                    "add",
                    vec![
                        address,
                        Hlvalue::Constant(Constant::new(ConstValue::Int(offset as i64))),
                    ],
                    result,
                ));
                return Ok(ops);
            }
            // `retarget_vec_operand` reuses this FieldRead's result as the
            // length word (`ValueType::Int`). A bare `getattr` of the Vec
            // field is the list pointer (`SomeList` → `Ptr(GcStruct)` →
            // GcRef). RPython `ll_length` (`lltypesystem/rlist.py`) is
            // `return l.length`, a Signed, via `ListRepr.rtype_len`.
            // `Box<[T]>` length is the metadata word. The result is that
            // count (`ll_length` / `rtype_len`), typed by `len` of the
            // field, not by `getattr` of the slice itself.
            //
            // A shaped-tuple `__pos_N` is `getitem(t, N)` first
            // (`rtuple.py` `TupleRepr.getitem_internal`). FatData /
            // FatMeta of a fat-dyn *item* then take one word of that
            // selected value (`rtuple.py` `rtype_getitem`); a slice or
            // list item stays the `getitem` itself. A struct field is
            // `getattr` then the same word `getitem`
            // (`rclass.py` `InstanceRepr.getfield`).
            let dyn_fat_or_raw_slice = field_spelling_is_dyn_fat(call_registry, field)
                || field_is_raw_owner_boxed_slice(call_registry, field);
            let extract_fat_word = match field.vec_part {
                Some(crate::model::VecFieldPart::FatMeta) => Some(true),
                Some(crate::model::VecFieldPart::FatLen)
                    if dyn_fat_or_raw_slice || field.owner_root.is_none() =>
                {
                    Some(true)
                }
                Some(crate::model::VecFieldPart::FatData)
                    if dyn_fat_or_raw_slice || field.owner_root.is_none() =>
                {
                    Some(false)
                }
                _ => None,
            };
            if let Some(metadata) = extract_fat_word {
                let ownerless = field.owner_root.is_none()
                    && matches!(
                        field.vec_part,
                        Some(crate::model::VecFieldPart::FatData)
                            | Some(crate::model::VecFieldPart::FatLen)
                    );
                let mut ops = Vec::new();
                let pair = if ownerless {
                    base_hl
                } else {
                    let selected = Hlvalue::Variable(Variable::new());
                    ops.extend(select_owner_field_ops(base_hl, field, selected.clone()));
                    selected
                };
                ops.push(FlowspaceOp::new(
                    "getitem",
                    vec![
                        pair,
                        Hlvalue::Constant(Constant::new(ConstValue::Int(fat_dyn_word_index(
                            metadata,
                        )))),
                    ],
                    result,
                ));
                return Ok(ops);
            }
            if field.vec_part == Some(crate::model::VecFieldPart::FatLen) {
                // A GC owner's slice FatLen is `len` of the selected
                // field (`ListRepr.rtype_len`). Dyn FatLen already
                // returned above as `getitem` of `two_word_fat_struct`
                // (`rtuple.py` `rtype_getitem`).
                let list = Hlvalue::Variable(Variable::new());
                let mut ops = select_owner_field_ops(base_hl, field, list.clone());
                ops.push(FlowspaceOp::new("len", vec![list], result));
                return Ok(ops);
            }
            if field.vec_part == Some(crate::model::VecFieldPart::Len) {
                // Inline: the read's base is the parent struct, so the list
                // is `getattr(parent, field)` and `len` is `ll_length`.
                // A pointer to the Vec is already the list (`ll_length(l)`).
                // A tuple item is `getitem(t, N)` (`rtuple.py`
                // `rtype_getitem`); SomeTuple has no `__pos_N` attribute.
                //
                // A one-word-item Vec field stays an Int header
                // (`field_ty_is_inline_vec` is false). Its Len component
                // is `rlist.py` `ll_length` = `return l.length`, a Signed
                // word of the parent (`assembler` suffixes `.len`). getattr
                // of the Vec field itself would annotate that field as
                // RustVec and union with Integer at `ll_vec_alloc_and_set_*`.
                if shaped_tuple_item_index(field).is_some() || field.inline_vec {
                    let list = Hlvalue::Variable(Variable::new());
                    let mut ops = select_owner_field_ops(base_hl, field, list.clone());
                    ops.push(FlowspaceOp::new("len", vec![list], result));
                    return Ok(ops);
                }
                if field.owner_root.as_deref() != Some("alloc::vec::Vec") {
                    let name = format!("{}.len", field.name);
                    return Ok(vec![FlowspaceOp::new(
                        "getattr",
                        vec![
                            base_hl,
                            Hlvalue::Constant(Constant::new(ConstValue::byte_str(&name))),
                        ],
                        result,
                    )]);
                }
                return Ok(vec![FlowspaceOp::new("len", vec![base_hl], result)]);
            }
            // `t.N` of a Rust tuple is `getitem(t, N)` on the `SomeTuple`
            // that `newtuple` built (`rtuple.py` `rtype_getitem`).
            if shaped_tuple_item_index(field).is_some() {
                return Ok(select_owner_field_ops(base_hl, field, result));
            }
            // `__discriminant` on a tagged Option/Result intern's the
            // FieldRead owner (`rclass.py` `getuniqueclassdef`) before
            // getattr, so a classdef-less GCREF residual still resolves
            // the tag (`lltype.py` `_nofield`).
            if let Some(ops) = enum_discriminant_getattr_ops(
                base_hl.clone(),
                field,
                result.clone(),
                call_registry,
            )? {
                return Ok(ops);
            }
            // Registered per-instantiation `__pos_` rows
            // (`Option<T>::Some.__pos_0`) intern the variant first
            // (`Bookkeeper.getuniqueclassdef` via
            // `getuniqueclassdef_for_enum_variant`): the first mint of a
            // qualname wins, so the cast must not be that mint. Other
            // enum-base owners fall through to the parent narrowing.
            if let Some(ops) =
                enum_payload_getattr_ops(base_hl.clone(), field, result.clone(), call_registry)?
            {
                return Ok(ops);
            }
            // A variant payload is not a field of the enum base. Narrow to
            // the variant class before `getattr`, so `__pos_0` keeps that
            // variant's type when another variant uses the same name.
            // Only an owner whose parent is an enum base; a struct path
            // also contains `::`.
            let variant_owner = field.owner_root.as_deref().filter(|root| {
                let Some((parent, _)) = root.rsplit_once("::") else {
                    return false;
                };
                call_registry
                    .bookkeeper()
                    .struct_fields
                    .borrow()
                    .as_ref()
                    .is_some_and(|reg| reg.is_enum_base(parent))
            });
            if let Some(owner) = variant_owner {
                let callable_host = HOST_ENV
                    .lookup_builtin(crate::runtime_names::shims::CAST_INSTANCE)
                    .ok_or_else(|| {
                        TyperError::message(
                            "__cast_instance_intrinsic missing from HOST_ENV bootstrap".to_string(),
                        )
                    })?;
                let narrowed = Hlvalue::Variable(Variable::new());
                return Ok(vec![
                    FlowspaceOp::new(
                        "simple_call",
                        vec![
                            Hlvalue::Constant(Constant::new(ConstValue::HostObject(callable_host))),
                            base_hl,
                            Hlvalue::Constant(Constant::new(ConstValue::byte_str(owner))),
                        ],
                        narrowed.clone(),
                    ),
                    FlowspaceOp::new(
                        "getattr",
                        vec![
                            narrowed,
                            Hlvalue::Constant(Constant::new(ConstValue::byte_str(&field.name))),
                        ],
                        result,
                    ),
                ]);
            }
            if let Some(owner) = header_owner_for_projected_header_field(field, call_registry) {
                let callable_host = HOST_ENV
                    .lookup_builtin(crate::runtime_names::shims::CAST_INSTANCE)
                    .ok_or_else(|| {
                        TyperError::message(
                            "__cast_instance_intrinsic missing from HOST_ENV bootstrap".to_string(),
                        )
                    })?;
                let narrowed = Hlvalue::Variable(Variable::new());
                return Ok(vec![
                    FlowspaceOp::new(
                        "simple_call",
                        vec![
                            Hlvalue::Constant(Constant::new(ConstValue::HostObject(callable_host))),
                            base_hl,
                            Hlvalue::Constant(Constant::new(ConstValue::byte_str(owner))),
                        ],
                        narrowed.clone(),
                    ),
                    FlowspaceOp::new(
                        "getattr",
                        vec![
                            narrowed,
                            Hlvalue::Constant(Constant::new(ConstValue::byte_str(&field.name))),
                        ],
                        result,
                    ),
                ]);
            }
            // `W_BytesObject.data` as `rstr.py` STR (`BytesKey` is
            // `SomeString`). The classdef field is `[u8]` (`Array(Char)`);
            // `cast_instance_intrinsic` of a string root recasts that list
            // to `SomeString` (`AbstractBaseListRepr.recast` /
            // `pairtype(GCRefRepr, Repr).convert_from_to`). Only this
            // bytes payload: a ty:Str FieldRead of `Utf8Str.chars` is
            // already the STR chars array.
            if *ty == crate::model::ValueType::Str
                && field.name == "data"
                && field
                    .owner_root
                    .as_deref()
                    .is_some_and(|o| o.rsplit("::").next() == Some("W_BytesObject"))
            {
                let callable_host = HOST_ENV
                    .lookup_builtin(crate::runtime_names::shims::CAST_INSTANCE)
                    .ok_or_else(|| {
                        TyperError::message(
                            "__cast_instance_intrinsic missing from HOST_ENV bootstrap".to_string(),
                        )
                    })?;
                let list = Hlvalue::Variable(Variable::new());
                return Ok(vec![
                    FlowspaceOp::new(
                        "getattr",
                        vec![
                            base_hl,
                            Hlvalue::Constant(Constant::new(ConstValue::byte_str(&field.name))),
                        ],
                        list.clone(),
                    ),
                    FlowspaceOp::new(
                        "simple_call",
                        vec![
                            Hlvalue::Constant(Constant::new(ConstValue::HostObject(callable_host))),
                            list,
                            Hlvalue::Constant(Constant::new(ConstValue::byte_str("Utf8Str"))),
                        ],
                        result,
                    ),
                ]);
            }
            if let Some(ops) =
                concrete_rdict_entries_getattr_ops(base_hl.clone(), field, result.clone())?
            {
                return Ok(ops);
            }
            Ok(vec![FlowspaceOp::new(
                "getattr",
                vec![
                    base_hl,
                    Hlvalue::Constant(Constant::new(ConstValue::byte_str(&field.name))),
                ],
                result,
            )])
        }
        OpKind::FieldWrite {
            base,
            field,
            value,
            ty,
        } => {
            let base_hl = lookup_operand(value_map, base, op, "base")?;
            // The stored value is an `AbstractValue` — a `Variable`
            // (resolve through the SSA map) or an inline `Constant`
            // (carries its own value), mirroring `Hlvalue` directly.
            let value_hl = match value {
                crate::model::LinkArg::Value(var) => lookup_operand(value_map, var, op, "value")?,
                crate::model::LinkArg::Const(c) => Hlvalue::Constant(c.clone()),
            };
            let value_hl = intmask_unsigned_store(ty, &field.name, value_hl);
            let result = resolve_result_hlvalue(op, value_map)?;
            setattr_instance_field(base_hl, field, value_hl, result, call_registry)
        }

        // ─── ArrayRead / ArrayLen / ArrayWrite ports ───
        // RPython `flowspace/operation.py: GetItem.opname = 'getitem'`
        // and `setitem`. The base[index] form maps directly to
        // `getitem(base, index)` / `setitem(base, index, value)`; the
        // rtyper's `rtype_getitem` / `rtype_setitem` later route through
        // ListRepr / TupleRepr / Fixed-array repr based on the receiver's
        // resolved type, lowering to `getarrayitem_gc_*` /
        // `setarrayitem_gc_*` bytecodes.
        OpKind::ArrayRead { base, index, .. } => {
            let base_hl = lookup_operand(value_map, base, op, "base")?;
            let index_hl = lookup_operand(value_map, index, op, "index")?;
            let result = resolve_result_hlvalue(op, value_map)?;
            Ok(vec![FlowspaceOp::new(
                "getitem",
                vec![base_hl, index_hl],
                result,
            )])
        }
        OpKind::ArrayLen { base, .. } => {
            let base_hl = lookup_operand(value_map, base, op, "base")?;
            let result = resolve_result_hlvalue(op, value_map)?;
            Ok(vec![FlowspaceOp::new("len", vec![base_hl], result)])
        }
        OpKind::ArrayWrite {
            base, index, value, ..
        } => {
            let base_hl = lookup_operand(value_map, base, op, "base")?;
            let index_hl = lookup_operand(value_map, index, op, "index")?;
            // The stored value is an `AbstractValue` — a `Variable`
            // (resolve through the SSA map) or an inline `Constant`.
            let value_hl = match value {
                crate::model::LinkArg::Value(var) => lookup_operand(value_map, var, op, "value")?,
                crate::model::LinkArg::Const(c) => Hlvalue::Constant(c.clone()),
            };
            let result = resolve_result_hlvalue(op, value_map)?;
            Ok(vec![FlowspaceOp::new(
                "setitem",
                vec![base_hl, index_hl, value_hl],
                result,
            )])
        }

        // ─── InteriorFieldRead / InteriorFieldWrite ports ───
        // RPython `effectinfo.py add_interiorfield` notes that `getinteriorfield_gc`
        // implicitly carries both a `readarray` and a `readinteriorfield`
        // effect — the array-of-structs pattern is fundamentally a
        // chained `getitem(base, index) -> elem` followed by
        // `getattr(elem, field_name)` (or `setattr` for writes). Pyre's
        // legacy IR collapses these into a single `InteriorField*` op
        // for direct lowering convenience, but the rtyper sees the
        // chained form, so unfold here into two flowspace ops with an
        // intermediate `Variable` carrying the array element.
        OpKind::InteriorFieldRead {
            base, index, field, ..
        } => {
            let base_hl = lookup_operand(value_map, base, op, "base")?;
            let index_hl = lookup_operand(value_map, index, op, "index")?;
            let result = resolve_result_hlvalue(op, value_map)?;
            let elem_var = Hlvalue::Variable(Variable::new());
            Ok(vec![
                FlowspaceOp::new("getitem", vec![base_hl, index_hl], elem_var.clone()),
                FlowspaceOp::new(
                    "getattr",
                    vec![
                        elem_var,
                        Hlvalue::Constant(Constant::new(ConstValue::byte_str(&field.name))),
                    ],
                    result,
                ),
            ])
        }
        OpKind::InteriorFieldWrite {
            base,
            index,
            field,
            value,
            ..
        } => {
            let base_hl = lookup_operand(value_map, base, op, "base")?;
            let index_hl = lookup_operand(value_map, index, op, "index")?;
            // The stored value is an `AbstractValue` — a `Variable`
            // (resolve through the SSA map) or an inline `Constant`
            // (carries its own value), mirroring `Hlvalue` directly.
            let value_hl = match value {
                crate::model::LinkArg::Value(var) => lookup_operand(value_map, var, op, "value")?,
                crate::model::LinkArg::Const(c) => Hlvalue::Constant(c.clone()),
            };
            let result = resolve_result_hlvalue(op, value_map)?;
            let elem_var = Hlvalue::Variable(Variable::new());
            Ok(vec![
                FlowspaceOp::new("getitem", vec![base_hl, index_hl], elem_var.clone()),
                FlowspaceOp::new(
                    "setattr",
                    vec![
                        elem_var,
                        Hlvalue::Constant(Constant::new(ConstValue::byte_str(&field.name))),
                        value_hl,
                    ],
                    result,
                ),
            ])
        }
        // `_interior_ptr._expose` applied to a field address.
        // Rust takes the address of a GCREF/primitive field; offsets
        // carry Field(name) and TO is the field type. Distinct from
        // getattr-as-load (`FieldRead` → `getattr`).
        OpKind::InteriorPtrExpose { base, field, .. } => {
            let base_hl = lookup_operand(value_map, base, op, "base")?;
            let result = resolve_result_hlvalue(op, value_map)?;
            Ok(vec![FlowspaceOp::new(
                "interior_ptr_expose",
                vec![
                    base_hl,
                    Hlvalue::Constant(Constant::new(ConstValue::byte_str(&field.name))),
                ],
                result,
            )])
        }
        // setattr-shaped store through a pointer: operands ptr + value,
        // no field name. Annotator/rtyper form is leaf-TO
        // `SomeInteriorPtr` / `InteriorPtrRepr` `setinteriorfield`.
        OpKind::StoreThroughPtr { ptr, value, .. } => {
            let ptr_hl = lookup_operand(value_map, ptr, op, "ptr")?;
            let value_hl = lookup_operand(value_map, value, op, "value")?;
            let result = resolve_result_hlvalue(op, value_map)?;
            Ok(vec![FlowspaceOp::new(
                "store_through_ptr",
                vec![ptr_hl, value_hl],
                result,
            )])
        }
        OpKind::LoadThroughPtr { ptr, raw } => {
            let ptr_hl = lookup_operand(value_map, ptr, op, "ptr")?;
            let result = resolve_result_hlvalue(op, value_map)?;
            let mut args = vec![ptr_hl];
            if let Some(raw) = raw {
                let item_ll = raw_load_item_lltype(
                    &raw.item_ty,
                    raw.itemsize,
                    raw.is_item_signed,
                    op.result.as_ref(),
                )?;
                args.push(Hlvalue::Constant(Constant::new(ConstValue::LowLevelType(
                    Box::new(item_ll),
                ))));
            }
            Ok(vec![FlowspaceOp::new("load_through_ptr", args, result)])
        }

        // ─── Call port (CallTarget per variant) ───
        // RPython `flowspace/operation.py SimpleCall.opname =
        // 'simple_call'`. The first arg is a Constant wrapping the
        // callable (or a Variable carrying a runtime function pointer).
        // Each `CallTarget` variant maps to a different shape:
        //
        //   FunctionPath { segments, .. }     — direct call to `path::func`.
        //                                    Wrap the joined qualname in
        //                                    a `HostObject::new_opaque(...)`
        //                                    Constant; rtyper's
        //                                    `rtype_simple_call` dispatches
        //                                    on the callable's resolved
        //                                    repr (PBCRepr / etc.).
        //   SyntheticTransparentCtor      — Rust struct ctor `Class { .. }`.
        //                                    Same shape as FunctionPath:
        //                                    opaque host wrapping the type
        //                                    qualname; the rtyper-equivalent
        //                                    layer routes the ctor to its
        //                                    InstanceRepr.
        //   Method { name, .. }           — `obj.method(args)` — chains
        //                                    `getattr(args[0], name) → meth`
        //                                    into `simple_call(meth, args[1..])`,
        //                                    mirroring `flowspace/
        //                                    flowcontext.py:LOAD_ATTR +
        //                                    CALL_FUNCTION` shape.
        //   UnsupportedExpr               — frontend coverage gap; fail-loud
        //                                    surfaces the missing
        //                                    `front::mir` arm.
        OpKind::Call {
            target,
            args,
            result_ty,
            ..
        } => {
            use crate::model::CallTarget;
            let arg_hls: Result<Vec<_>, _> = args
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    let role = format!("args[{i}]");
                    lookup_link_arg(value_map, v, op, &role)
                })
                .collect();
            let arg_hls = arg_hls?;
            let result = resolve_result_hlvalue(op, value_map)?;
            match target {
                // `FunctionPath` resolves through
                // `CallRegistry`, returning the registry entry's
                // `HostObject::UserFunction` instead of an opaque
                // wrapper. The rtyper's `pair_simple_call` then
                // short-circuits on `bookkeeper.descs` (pre-populated
                // by the registry) and routes through
                // `FunctionRepr::call(hop)` (`rpbc.py`).
                CallTarget::FunctionPath { segments, .. } => {
                    // RPython `SimpleCall.opname = 'simple_call'`
                    // (`flowspace/operation.py`); `SimpleCall.eval`
                    // reads `w_callable, args_w = self.args[0],
                    // self.args[1:]`.  `front::exc_from_raise` emits
                    // that mixed list directly (`const(exc_class)` at
                    // args[0]).  The path names the op, not a second
                    // callable — do not wrap it again.
                    //
                    // A FunctionPath rewritten to a high-level op is not
                    // `simple_call` of that path's graph
                    // (`annrpython.py consider_op`; `rlist.py rtype_newlist`
                    // `gendirectcall`s the helper at rtyping).
                    if let Some(kind) = function_path_high_level_kind(segments, arg_hls.len()) {
                        return emit_function_path_high_level_op(
                            kind,
                            arg_hls,
                            result,
                            op,
                            call_registry,
                        );
                    }
                    // The interpreter's source spelling of the llop
                    // `rclass.py InstanceRepr.hook_setfield` genops during
                    // rtyping; `lloperation.py LLOp` ExtRegistry
                    // `specialize_call` genops the opname.  The annotator
                    // must not lift the native invalidation body
                    // (`warmspot.py rewrite_force_quasi_immutable` is the
                    // native half). Identity is the declared `#[jit_llop]`
                    // on the CallRegistry funcobj.
                    if declared_llop(target, call_registry).as_deref()
                        == Some("jit_force_quasi_immutable")
                    {
                        let callable = Hlvalue::Constant(Constant::new(ConstValue::HostObject(
                            HostObject::new_builtin_callable(
                                "rpython.rtyper.lltypesystem.lloperation.llop.jit_force_quasi_immutable",
                            ),
                        )));
                        let mut call_args = Vec::with_capacity(arg_hls.len() + 1);
                        call_args.push(callable);
                        call_args.extend(arg_hls);
                        return Ok(vec![FlowspaceOp::new("simple_call", call_args, result)]);
                    }
                    // `#[jit_llop("malloc")]` on native runtime allocators
                    // (`gc_hook::try_gc_alloc_young_nonmoving*_raw(type_id, size)`)
                    // is an effect/allocation tag for `model.rs`, not a call to
                    // `lltype.malloc(TYPE, flags)`. Keep it an ordinary
                    // residual `simple_call` so rtyping does not emit a
                    // malformed `malloc(type_id, size)` llop.
                    if let Some(opname) = declared_llop(target, call_registry)
                        && opname != "malloc"
                    {
                        return translate_catalogued_llop_call(
                            &opname,
                            target,
                            call_registry,
                            arg_hls,
                            result,
                        );
                    }
                    // Fail-closed on an UNFUSED
                    // `lltype::malloc[_typed/_managed/_stable]`. A GC
                    // struct gets its `NewWithVtable` lowering before the rtyper
                    // runs only where `fuse_boxing_alloc` (`model.rs`) could
                    // resolve the cluster's header: a constant `ob_type`
                    // type-pointer whose `w_class` is `get_instantiate` of that
                    // same type.  A cluster it declined — no `ob_header` field at
                    // all, a type-pointer that is not a constant, or a `w_class`
                    // naming a different type, which is a subclass construction
                    // (`w_long_from_raw` pairs `&LONG_TYPE` with `&INT_TYPE`) —
                    // survives to here as a call, with no ported
                    // `jtransform.rewrite_op_malloc` general path
                    // (`jtransform.py`).  Layer-1 misses it (cutover skips
                    // registering `malloc_typed`), so it would resolve to the
                    // HOST_ENV builtin at Layer-3b and match a residual `simple_call`
                    // carrying a symbolic fnaddr the executor cannot run.  Reject it
                    // with a `TyperError` classified in `is_known_unported` so the
                    // graph census-Skips to the legacy walker instead of silently
                    // matching a wrong residual call.  See the companion note at
                    // `cutover::populate_call_registry_from_call_graphs` (the
                    // `malloc_typed` registration skip).
                    if segments.len() >= 2
                        && segments[segments.len() - 2] == "lltype"
                        && matches!(
                            segments[segments.len() - 1].as_str(),
                            "malloc"
                                | "malloc_typed"
                                | "malloc_typed_managed"
                                | "malloc_typed_stable"
                        )
                    {
                        return Err(TyperError::message(
                            "`lltype::malloc[_typed/_managed/_stable]` survived fuse_boxing_alloc unfused; \
                             the cluster's header did not resolve to a constant type \
                             pointer standing for its own `w_class`, so no safe \
                             malloc->new lowering could be proven"
                                .to_string(),
                        ));
                    }
                    // A one-word `<[T]>::to_vec` is `ll_copy` (`rlist.py`).
                    // The rtyper emits `ll_vec_copy_from_slice`. A
                    // `FixedSizeListRepr` self `gendirectcall`s
                    // `ll_vec_copy_from_fixed_list_{segment}`; any other
                    // self stays a `direct_call` of `to_vec`.
                    // `lltype_to_annotation` keeps `Signed` and `Unsigned`
                    // distinct. A stamp with no segment, and an unstamped
                    // result, still resolve through `to_vec_registry_key`
                    // and the untyped `GCREF` row.
                    let stamped_to_vec =
                        if crate::translator::rtyper::call_registry::is_alloc_slice_to_vec(segments)
                        {
                            op.result.as_ref().and_then(|var| var.concretetype())
                        } else {
                            None
                        };
                    if let Some(header) = stamped_to_vec.as_ref()
                        && let Some(item) =
                            crate::translator::rtyper::rrustvec::rust_vec_item_lltype(header)
                        && crate::translator::rtyper::rrustvec::rust_vec_item_key_segment(item)
                            .is_some()
                    {
                        let item_const = Hlvalue::Constant(Constant::new(
                            ConstValue::LowLevelType(Box::new(item.clone())),
                        ));
                        let mut args = Vec::with_capacity(arg_hls.len() + 1);
                        args.push(item_const);
                        args.extend(arg_hls);
                        return Ok(vec![FlowspaceOp::new(
                            "ll_vec_copy_from_slice",
                            args,
                            result,
                        )]);
                    }
                    let key = crate::translator::rtyper::call_registry::saturating_arith_registry_key(
                        segments,
                        result_ty,
                    )
                    .or_else(|| {
                        crate::translator::rtyper::call_registry::to_vec_registry_key(
                            segments,
                            stamped_to_vec.as_ref(),
                        )
                    })
                    .unwrap_or_else(|| {
                        crate::translator::rtyper::call_registry::FunctionPathKey::from_segments(
                            segments.iter().cloned(),
                        )
                    });
                    // Method-routing for a registered dispatch family
                    // (issue #346).  `front::mir`'s `CallKind::Trait` arm
                    // lowers `<Trait>::method(receiver, …)` to a
                    // `FunctionPath [<trait leaf>, method]`.  The
                    // direct-path binder (`lib.rs`) registers only trait
                    // default bodies and single-impl devirtualizations; a
                    // REQUIRED method with `>=2` impls is intentionally
                    // left unregistered ("keep failing loud until
                    // receiver-driven resolution lands").  When the trait
                    // is an opted-in family and the receiver carries the
                    // family base `ClassDef` (seeded by
                    // `derive_subject_inputcells`), lower the call as a
                    // `getattr` + `simple_call` so the attrfamily merge
                    // resolves the impl `MethodDesc` family — exactly as
                    // `CallTarget::Method`.  Gated on an exact registry
                    // miss so default bodies and single-impl devirt (both
                    // registered) keep their direct FunctionPath.
                    if segments.len() == 2
                        && call_registry.lookup(&key).is_none()
                        && call_registry
                            .bookkeeper()
                            .is_registered_trait_family_leaf(&segments[0])
                    {
                        let mut iter = arg_hls.into_iter();
                        let receiver = iter.next().ok_or_else(|| {
                            TyperError::message(format!(
                                "translate_op: family method call {segments:?} \
                                 has no receiver arg (receiver must be args[0])"
                            ))
                        })?;
                        let bound_method = Hlvalue::Variable(Variable::new());
                        let mut call_args = Vec::with_capacity(iter.size_hint().0 + 1);
                        call_args.push(bound_method.clone());
                        call_args.extend(iter);
                        return Ok(vec![
                            FlowspaceOp::new(
                                "getattr",
                                vec![
                                    receiver,
                                    Hlvalue::Constant(Constant::new(ConstValue::byte_str(
                                        &segments[1],
                                    ))),
                                ],
                                bound_method,
                            ),
                            FlowspaceOp::new("simple_call", call_args, result),
                        ]);
                    }
                    // Three resolution layers, matching upstream's three
                    // dispatch shapes for a dotted call site:
                    //
                    // 1. `CallRegistry` — user functions registered
                    //    by the production builder.  Analogous to
                    //    `flowspace/flowcontext.py:LOAD_GLOBAL` reading
                    //    `frame.globals` (user globals) first.
                    //
                    // 2. Single-segment HOST_ENV builtin
                    //    (`HOST_ENV.lookup_builtin(name)`) — analogous
                    //    to `flowcontext.py getattr(__builtin__,
                    //    varname)`, the second stage of
                    //    `find_global` (`flowcontext.py`).
                    //
                    // 3. Multi-segment HOST_ENV module attribute
                    //    (`HOST_ENV.import_module(prefix).module_get(\
                    //    attr)`) — analogous to the bytecode chain
                    //    `LOAD_GLOBAL <module>` (resolving via
                    //    `find_global`) followed by `LOAD_ATTR <attr>`
                    //    (`flowcontext.py`).  Pyre folds the
                    //    chain into a single `FunctionPath` carrier
                    //    because the frontend already records the
                    //    fully-qualified dotted path; the host
                    //    resolution still respects the same scope
                    //    boundary.
                    //
                    // Layer 3 — host module attribute lookup.  Upstream
                    // `LOAD_GLOBAL <module>` + `LOAD_ATTR <attr>` chain
                    // (`flowcontext.py`) consults the caller's
                    // per-function `frame.globals` first, falling back
                    // to `builtins` if absent.  Resolution order:
                    //
                    // 3b. `segments` already
                    //     spell out the fully-qualified Rust path
                    //     (`rpython::rtyper::lltypesystem::lltype::
                    //     cast_ptr_to_int`) without a matching `use`
                    //     statement — Rust compiles such paths
                    //     directly, so pyre source frequently writes
                    //     them inline.  Upstream has no exact analog
                    //     (Python source uniformly imports before
                    //     calling), so the HOST_ENV fallback
                    //     stays in place for existing pyre callsites.
                    //     A production callsite relies on this branch
                    //     (a tracing-time `OpKind::Call::FunctionPath`
                    //     with segments spelling a curated HOST_ENV
                    //     module), so removing the branch fails the
                    //     strict gate (cranelift fib_recursive +
                    //     fannkuch TIMEOUT).
                    //
                    // 3c. Unknown prefix — `TyperError` (caller must
                    //     register the path or import the prefix).
                    let callable_host =
                        if crate::translator::rtyper::cutover::registration_decline(segments)
                            .is_some()
                            && let Some(host) = flowspace_model::host_env_callable(segments)
                        {
                            // ExtRegistry residual (`rlib/jit.py`
                            // `ConditionalCallEntry`, `copy_nonoverlapping`,
                            // `malloc_raw`, `rgc.py` `ll_arraycopy`, …). A leftover `FunctionEntry` must
                            // not beat Layer-3b: `FunctionDesc.pycall` would
                            // walk the harvested body. `allocate` ctor stubs
                            // are declined and have no HOST_ENV callable, so
                            // they still resolve through the registry.
                            host
                        } else if let Some(entry) = call_registry.lookup(&key) {
                            entry.host_object.clone()
                        } else if let Some(host) = flowspace_model::host_env_callable(segments) {
                            // Branch 3b — builtin leaf or fully-qualified inline
                            // path. The PRE-EXISTING-ADAPTATION is item `3b.` of
                            // this arm's Layer 3 resolution-order list.
                            host
                        } else if let Some(entry) = call_registry.lookup_with_leaf_match(&key) {
                            // Fuzzy leaf-match is the last registry fallback.
                            // Exact registry entries and HOST_ENV
                            // module paths must win first so external
                            // stubs such as `BigInt::from`, `Vec::new`, and
                            // `Box::new` cannot be captured by an unrelated
                            // user function with the same leaf.
                            //
                            // This is the resting point for the former
                            // caller-scoped `use`-import resolution: MIR callsites
                            // carry the fully-qualified crate-relative path, so the
                            // exact `lookup(&key)` above is the primary binder and
                            // no per-caller import scope is needed to disambiguate.
                            // The leaf-scan itself is wrong-bind-safe —
                            // `lookup_with_leaf_match` returns `Some` only when the
                            // same-leaf matches converge on a single `host_object`
                            // identity, otherwise `None` falls through to the hard
                            // error below.
                            entry.host_object.clone()
                        } else {
                            return Err(TyperError::message(format!(
                                "translate_op: OpKind::Call::FunctionPath {{ segments: {:?} }} \
                             not registered in CallRegistry, not in HOST_ENV \
                             `__builtin__`, and not a known module-qualified host attribute — \
                             the production builder (a SemanticProgram walker, or a test \
                             fixture building the registry directly) must register the path \
                             with its parameter Signature before specialize_legacy_graph \
                             consults the rtyper. Result slot = {}",
                                segments,
                                fmt_op_result(op),
                            )));
                        };
                    let callable =
                        Hlvalue::Constant(Constant::new(ConstValue::HostObject(callable_host)));
                    let mut call_args = Vec::with_capacity(arg_hls.len() + 2);
                    call_args.push(callable);
                    // Unary leftover `cast_int_to_ptr(v)` is
                    // `simple_call(cast_int_to_ptr, PTRTYPE, v)` (`lltype.py`).
                    if is_lltype_cast_int_to_ptr_path(segments) && arg_hls.len() == 1 {
                        call_args.push(ptrtype_constant_from_result_ty(op, result_ty)?);
                    }
                    call_args.extend(arg_hls);
                    Ok(vec![FlowspaceOp::new("simple_call", call_args, result)])
                }
                CallTarget::SyntheticTransparentCtor {
                    name,
                    owner_path,
                    is_struct,
                    ..
                } => {
                    // RPython parity: tagged-union ctor `Foo(x)` annotates as
                    // `SomePBC([ClassDesc(Foo)])` then `pair_simple_call`
                    // constructs `SomeInstance(classdef)` (`bookkeeper.py:
                    // 315-316`).  Wrapping the ctor name as
                    // `HostObject::new_class(qualname, [])` routes through
                    // the existing `is_class()` arm in
                    // [`crate::annotator::bookkeeper::Bookkeeper::immutablevalue_hostobject`]
                    // (`bookkeeper.rs`) → `getdesc` → `ClassDesc::new`
                    // (`classdesc.rs`) → `SomePBC([ClassDesc])`, instead
                    // of falling through to the "Don't know how to represent"
                    // error that `HostObject::new_opaque` produces.  The
                    // resulting `SomeInstance(classdef)` projects to
                    // `ConcreteType::GcRef`, matching legacy
                    // `resolve_types(Unknown) → GcRef`.  Post-jtransform
                    // [`crate::codewriter::jtransform`] still unwraps
                    // the simple_call to its inner value (the transparent
                    // semantics survive at the codewriter layer).
                    //
                    // `owner_path` qualifies the ctor identity so two
                    // distinct enums sharing a leaf (e.g.
                    // `StepResult::Continue` vs `JitAction::Continue`)
                    // produce different ClassDescs.  Falls back to the
                    // bare leaf when no owner was recorded (Ok/Err/Some).
                    // Intern the ctor class by its qualified qualname so
                    // every site shares one `HostObject` Arc — the
                    // singleton-class identity `getdesc` dedups on
                    // (`bookkeeper.rs`, keyed by `Arc::ptr_eq`).
                    // Without interning each site mints a fresh Arc → a
                    // fresh `ClassDesc` per occurrence, so a class can
                    // never be numbered once (its `minid` would differ per
                    // site) nor instantiated consistently across graphs.
                    // The bare-leaf fallback (`owner_path` empty, only
                    // reached when the type failed to resolve) is NOT
                    // interned: a bare variant name like `Ok` is ambiguous
                    // across enums, so interning it would conflate distinct
                    // classes onto one `ClassDesc`.  Exception: the fixed
                    // aggregate-kind placeholder tags named by id atom
                    // (`Tuple` for tuples / unresolved ADTs, `Array`,
                    // `Closure` — see `front::mir::aggregate_ctor_name` —
                    // and `MutRef`, the one-field GC cell for a `&mut` GC
                    // reference) are not variant names; they name ONE
                    // universal placeholder each (no enum ambiguity), and the
                    // construction-side FieldWrite chain shares the same tag
                    // as `owner_root`
                    // with the field-projection side (which resolves it
                    // through `getuniqueclassdef_for_struct_root` →
                    // `intern_class_by_qualname`).  Minting a fresh Arc per
                    // site here splits the placeholder into one `ClassDef`
                    // per occurrence, so the value's classdef can never match
                    // the field repr's interned classdef (rtyper
                    // convert_from_to has no common base → typer error), and
                    // two `()` values meeting at a join can never union.
                    let class_host = if owner_path.is_empty() {
                        // Match the aggregate-kind placeholder tag by its
                        // instantiation-stripped root so a per-shape tuple
                        // (`Tuple<f64,f64>`, `Tuple<BigInt,BigInt>`) interns
                        // by its full suffixed qualname exactly as bare
                        // `Tuple` does — `canonical_struct_name` keys the
                        // cache by the whole `Tuple<…>` string, so every
                        // construction site of one shape shares one Arc and
                        // matches the field-projection side's interned class.
                        // Without this a suffixed tuple falls to the fresh-Arc
                        // branch below and mints a distinct `Tuple<f64,f64>`
                        // per site → `commonbase` None → UnionError at a join.
                        // `MutRef<T>` is the one-field GC cell for a `&mut`
                        // GC reference: one universal placeholder per pointee
                        // shape, interned under that same suffixed qualname.
                        let bk = call_registry.bookkeeper();
                        if matches!(
                            majit_ir::descr::strip_instantiation_suffix(name),
                            "Tuple" | "Array" | "Closure" | "MutRef"
                        ) || (*is_struct && bk.is_known_struct_root(name))
                        {
                            // A struct payload intern's under
                            // `class_identity_spelling` /
                            // `intern_adt_type_decl_identity` (FORCE
                            // `__pos_0`). Empty `owner_path` is that
                            // identity: intern it so `getuniqueclassdef`
                            // shares the row (`bookkeeper.py`).
                            bk.intern_class_by_qualname(name)
                        } else {
                            HostObject::new_class(name.clone(), Vec::new())
                        }
                    } else {
                        let bk = call_registry.bookkeeper();
                        // A variant ctor's owner tail is the enum type
                        // itself (`resolve_aggregate_adt` pushes the
                        // enum leaf onto the variant's owner path); a
                        // struct ctor's owner tail is its module.  The
                        // enum base registers as a flat class whose only
                        // row is the synthetic `__discriminant` tag
                        // (`front::mir` metadata collection) — no struct
                        // carries one — so `is_enum_base` discriminates an
                        // enum variant ctor from a struct ctor.
                        //
                        // An enum variant interns through the SAME
                        // primitive the discriminant-narrowing path uses
                        // ([`Bookkeeper::intern_enum_variant_host`]), keyed
                        // by `canonical_struct_name(enum_leaf)::variant`.
                        // A constructed `Some(x)` and a matched `Some(x)`
                        // then resolve to ONE class object (`rclass.py:
                        // 82-88` single-class-per-variant), so they union
                        // to that variant (not the base) and agree on the
                        // payload attr / field owner.  The variant is a
                        // subclass of the discriminant-only enum base, so
                        // sibling variants still union to
                        // `SomeInstance(enum)` through `ClassDef::commonbase`
                        // (classdesc.py) instead of failing
                        // `mergeinputargs` with "no common base class".
                        // `canonical_struct_name` keeps two enums sharing a
                        // leaf (`StepResult::Continue` vs
                        // `JitAction::Continue`) distinct.
                        //
                        // A struct ctor keeps its dotted qualname: the
                        // FORCE-attr projection in `_init_classdef`
                        // (`struct_force_key_from_dotted_qualname`) strips
                        // the crate to the `module::Type` key the
                        // struct-field FORCE table uses.  The bare-leaf
                        // case above (`owner_path` empty) is unchanged: a
                        // bare variant name like `Ok` is ambiguous across
                        // enums, so it is not interned.
                        // Probe the enum-base spelling (`owner_path.join("::")`
                        // = [`enum_ctor_class_identity`], the harvested
                        // crate-stripped identity) before the bare tail.  The
                        // qualified key survives `harden_duplicate_leaf_metadata`'s
                        // bare-leaf withdrawal, so a variant ctor of an enum
                        // whose leaf collides across modules
                        // (`StepResult::Continue` vs `JitAction::Continue`)
                        // still routes through `intern_enum_variant_host`
                        // instead of falling through to the dotted struct-ctor
                        // branch — which would mint a class unrelated to the
                        // matched variant's, breaking enum base/variant class
                        // identity (RPython keys identity on the live class
                        // object, never a name, so this cannot arise upstream).
                        // Keep the qualified owner when interning too. A
                        // withdrawn or absent bare-leaf alias must not split
                        // the constructor from the class used by field reads
                        // and the common-base join (Bookkeeper.getuniqueclassdef).
                        let owner_tail = owner_path.last();
                        let owner_qual = owner_path.join("::");
                        // A duplicate leaf (`StepResult` vs `JitAction`) makes
                        // the fully qualified generic spelling ambiguous, so
                        // `is_enum_base` is false and the ctor used to mint a
                        // dotted class.  Walk path suffixes until one is the
                        // registered discriminant-only key
                        // (`pyopcode::StepResult`) and intern the variant
                        // under that class.
                        let enum_key = bk.struct_fields.borrow().as_ref().and_then(|reg| {
                            let mut candidate = owner_qual.as_str();
                            loop {
                                if let Some(key) = reg.enum_base_registry_key(candidate) {
                                    return Some(key);
                                }
                                if reg.is_enum_base(candidate) {
                                    return Some(candidate.to_string());
                                }
                                match candidate.split_once("::") {
                                    Some((_, rest)) => candidate = rest,
                                    None => break,
                                }
                            }
                            owner_tail.and_then(|tail| {
                                reg.enum_base_registry_key(tail)
                                    .or_else(|| reg.is_enum_base(tail).then(|| tail.clone()))
                            })
                        });
                        let in_variant_table = enum_key.is_some() || {
                            let map = bk.enum_variant_by_discriminant.borrow();
                            map.as_ref().is_some_and(|map| {
                                let bare = owner_qual.split('<').next().unwrap_or(&owner_qual);
                                let mut candidate = bare;
                                loop {
                                    let stripped = crate::front::mir::strip_crate_prefix(candidate);
                                    if map.contains_key(candidate)
                                        || map.contains_key(stripped.as_str())
                                    {
                                        return true;
                                    }
                                    match candidate.split_once("::") {
                                        Some((_, rest)) => candidate = rest,
                                        None => return false,
                                    }
                                }
                            })
                        };
                        let exception_host = bk
                            .exception_class_variant(&owner_qual, name)
                            .or_else(|| {
                                owner_tail.and_then(|tail| bk.exception_class_variant(tail, name))
                            })
                            .map(|classdef| classdef.borrow().classdesc.borrow().pyobj.clone());
                        if let Some(host) = exception_host {
                            host
                        } else if in_variant_table {
                            // Keep `owner_qual`, generics included.  Interning
                            // under the bare registry key collapses every
                            // `Result<T, E>::Ok` onto one class and their
                            // `__pos_0` payloads union.
                            bk.intern_enum_variant_host(&owner_qual, name)
                        } else {
                            // Struct ctor: intern under the dotted
                            // constructor qualname. `intern_class_by_qualname`
                            // / `normalize_class_qualname` reduce it to the
                            // crate-relative STRUCT path
                            // `synthetic_transparent_ctor_owner` /
                            // `rewrite_op_malloc` uses (`ClassDesc` /
                            // `getuniqueclassdef` identity, `rclass.py`
                            // `getinstancerepr`). A zero-capture closure
                            // env keeps that unique path: the shared leaf
                            // is not a ClassDesc. Project registered
                            // fields onto the interned classdef
                            // (`getuniqueclassdef_for_struct_root`); a
                            // fieldless env stays empty.
                            let qualname = format!("{}.{}", owner_path.join("."), name);
                            let class_host = bk.intern_class_by_qualname(&qualname);
                            if bk.is_known_struct_root(class_host.qualname()) {
                                let _ = bk.getuniqueclassdef_for_struct_root(class_host.qualname());
                            }
                            class_host
                        }
                    };
                    // A `#[repr(transparent)]` struct is the field value
                    // (`TypeDecl::is_repr_transparent`); `same_as` is the
                    // rtyper spelling of that alias. A unit-like zero-arg
                    // ctor still instantiates.
                    if target.is_repr_transparent_struct()
                        && let [arg] = arg_hls.as_slice()
                    {
                        return Ok(vec![FlowspaceOp::new("same_as", vec![arg.clone()], result)]);
                    }
                    // Rust `T { fields }` allocates without running any
                    // `__init__`; the field initializers are the FieldWrite
                    // chain that follows.
                    if !arg_hls.is_empty() {
                        return Err(TyperError::message(format!(
                            "translate_op: SyntheticTransparentCtor {name:?} carries {} \
                             operands; a Rust aggregate is an allocation followed by \
                             its field writes. Result slot = {}",
                            arg_hls.len(),
                            fmt_op_result(op),
                        )));
                    }
                    if call_registry
                        .bookkeeper()
                        .struct_fields
                        .borrow()
                        .as_ref()
                        .is_some_and(|reg| {
                            crate::annotator::bookkeeper::struct_root_template_is_gcarray_item(
                                reg,
                                class_host.qualname(),
                            )
                        })
                    {
                        return Err(TyperError::message(format!(
                            "translate_op: SyntheticTransparentCtor {name:?} owner {:?} is a \
                             GcArray ITEM Struct (rordereddict.py DICTENTRY). get_ll_dict \
                             builds GcArray(DICTENTRY); _ll_malloc_entries allocates the \
                             array; a standalone ITEM malloc is not an rtyped shape",
                            class_host.qualname(),
                        )));
                    }
                    // A storage-raw aggregate is an lltype Struct, not an
                    // RPython class. `lltype.py ann_malloc` must see its
                    // container type so the result stays SomePtr through
                    // rtyping (`history.py getkind` then reports int).
                    if let Some(crate::annotator::model::SomeValue::Ptr(ptr)) = call_registry
                        .bookkeeper()
                        .raw_struct_ptr_annotation(class_host.qualname())
                        && let crate::translator::rtyper::lltypesystem::lltype::PtrTarget::Struct(
                            st,
                        ) = ptr.ll_ptrtype.TO
                    {
                        let malloc = HOST_ENV
                            .import_module("rpython.rtyper.lltypesystem.lltype")
                            .and_then(|module| module.module_get("malloc"))
                            .ok_or_else(|| {
                                TyperError::message("lltype.malloc missing from HOST_ENV")
                            })?;
                        let shape = ConstValue::Tuple(vec![
                            ConstValue::Int(1),
                            ConstValue::Tuple(vec![ConstValue::byte_str("flavor")]),
                            ConstValue::Bool(false),
                        ]);
                        return Ok(vec![FlowspaceOp::new(
                            "call_args",
                            vec![
                                Hlvalue::Constant(Constant::new(ConstValue::HostObject(malloc))),
                                Hlvalue::Constant(Constant::new(shape)),
                                Hlvalue::Constant(Constant::new(ConstValue::LowLevelType(
                                    Box::new(LowLevelType::Struct(Box::new(st))),
                                ))),
                                Hlvalue::Constant(Constant::new(ConstValue::byte_str("raw"))),
                            ],
                            result,
                        )]);
                    }
                    Ok(vec![instantiate_op(class_host, result)?])
                }
                // The untranslated marker body is a no-op. The codewriter
                // reads the legacy call; annotating it as getattr on the
                // driver sentinel (a GCREF ConstRefAddr) panics.
                CallTarget::Method { name, .. }
                    if name == "jit_merge_point" || name == "can_enter_jit" =>
                {
                    let result = resolve_result_hlvalue(op, value_map)?;
                    let constant = Hlvalue::Constant(Constant::with_concretetype(
                        ConstValue::None,
                        LowLevelType::Void,
                    ));
                    Ok(vec![FlowspaceOp::new("same_as", vec![constant], result)])
                }
                // The interpreter's source spelling of the llop
                // `rclass.py InstanceRepr.hook_setfield` genops during
                // rtyping; `lloperation.py LLOp` ExtRegistry
                // `specialize_call` genops the opname.  The annotator
                // must not lift the native invalidation body
                // (`warmspot.py rewrite_force_quasi_immutable` is the
                // native half). Identity is the declared `#[jit_llop]`
                // on the CallRegistry funcobj.
                CallTarget::Method { .. }
                    if declared_llop(target, call_registry).as_deref()
                        == Some("jit_force_quasi_immutable") =>
                {
                    let callable = Hlvalue::Constant(Constant::new(ConstValue::HostObject(
                        HostObject::new_builtin_callable(
                            "rpython.rtyper.lltypesystem.lloperation.llop.jit_force_quasi_immutable",
                        ),
                    )));
                    let mut call_args = Vec::with_capacity(arg_hls.len() + 1);
                    call_args.push(callable);
                    call_args.extend(arg_hls);
                    Ok(vec![FlowspaceOp::new("simple_call", call_args, result)])
                }
                CallTarget::Method { .. } if declared_llop(target, call_registry).is_some() => {
                    let opname = declared_llop(target, call_registry).ok_or_else(|| {
                        TyperError::message("declared llop missing after translate_op Method guard")
                    })?;
                    translate_catalogued_llop_call(&opname, target, call_registry, arg_hls, result)
                }
                CallTarget::Method {
                    name,
                    receiver_root,
                    resolved_path,
                    ..
                } => {
                    if let Some(leaf) = rdict_insert_or_get_method(
                        name,
                        receiver_root.as_deref(),
                        resolved_path.as_ref(),
                    ) {
                        return emit_rdict_insert_or_get(leaf, arg_hls, result);
                    }
                    let mut iter = arg_hls.into_iter();
                    let receiver = iter.next().ok_or_else(|| {
                        TyperError::message(
                            "Call::Method has empty args: receiver must be args[0]".to_string(),
                        )
                    })?;
                    let bound_method = Hlvalue::Variable(Variable::new());
                    let mut call_args = Vec::with_capacity(iter.size_hint().0 + 1);
                    call_args.push(bound_method.clone());
                    call_args.extend(iter);
                    Ok(vec![
                        FlowspaceOp::new(
                            "getattr",
                            vec![
                                receiver,
                                Hlvalue::Constant(Constant::new(ConstValue::byte_str(name))),
                            ],
                            bound_method,
                        ),
                        FlowspaceOp::new("simple_call", call_args, result),
                    ])
                }
                // `dyn Trait` virtual calls arrive as `OpKind::IndirectCall`
                // with `family_key` (the `{vtable}.method_*` FieldRead plus
                // `FunctionReprBase.call`). That arm is below.
                CallTarget::UnsupportedExpr => Err(TyperError::message(format!(
                    "translate_op: Call with CallTarget::UnsupportedExpr at \
                     result={} — frontend coverage gap; the `front::mir` \
                     arm that emitted this Call must classify the call shape \
                     before the rtyper sees it",
                    fmt_op_result(op),
                ))),
            }
        }

        // ─── Pyre-internal: IndirectCall ───
        // An `indirect_call` op has no pre-rtyper spelling. Upstream mints it
        // inside the rtyper — `rpbc.py` `FunctionReprBase.call` for a PBC
        // family (`inputconst(Void, row_of_graphs.values())`), or
        // `rptr.py` `PtrRepr.rtype_simple_call` for a `Ptr(FuncType)`
        // value (`inputconst(Void, None)`). Everything the annotator
        // sees is still a `simple_call` (`SimpleCall` in
        // `flowspace/operation.py`, `simple_call_SomeObject` in
        // `annotator/unaryop.py` / `SomePtr.call` in `lltype.py`), and
        // this adapter is the entry into annotation. So the op cannot be
        // lowered to a flowspace `indirect_call` before arriving here: the
        // trailing `c_graphs` Constant that `GraphAnalyzer.analyze`
        // (`graphanalyze.py`) reads out of `op.args[-1]` is a product of
        // rtyping, which has not run yet.
        //
        // `family_key` carries the pre-rtyper identity of the call family.
        // A dyn-trait vtable slot lowers to the same `getattr` + `simple_call`
        // shape as its `CallTarget::Indirect` twin; `funcptr` is dropped
        // because `getattr` re-derives the bound method from the receiver.
        // A harvested struct FnPtr field keeps the already-loaded `funcptr`
        // (`SomePBC.call` / `FunctionReprBase.call` once the slot intern is
        // the family's function PBC); dropping it and getattr'ing the slot
        // name off `args[0]` is the dyn-trait shape and blocks on
        // `SomeInstance(PyObject)`.
        OpKind::IndirectCall {
            funcptr,
            args,
            family_key,
            ..
        } => match family_key {
            Some(crate::model::IndirectFamilyKey::DynTrait {
                trait_root,
                method_name,
            }) => {
                let arg_hls = args
                    .iter()
                    .enumerate()
                    .map(|(i, v)| lookup_operand(value_map, v, op, &format!("args[{i}]")))
                    .collect::<Result<Vec<_>, _>>()?;
                let result = resolve_result_hlvalue(op, value_map)?;
                dyn_trait_dispatch_ops(arg_hls, trait_root, method_name, result, call_registry)
            }
            Some(crate::model::IndirectFamilyKey::FnPtrField { .. }) | None => {
                stored_fnptr_simple_call(funcptr, args, op, value_map)
            }
        },

        // `int_between(n, m, p)` is the llop `n <= m < p`
        // (`rarithmetic.int_between`).  It is not a flowspace operator, so
        // it is carried through under its llop name; `flowin` binds the
        // bool result and `translate_operation` emits the same llop.
        OpKind::LoweredBlackholeOp { opname, args }
            if opname == "int_between" && args.len() == 3 =>
        {
            let mut hl_args = Vec::with_capacity(args.len());
            for (i, arg) in args.iter().enumerate() {
                let var = arg.as_variable().ok_or_else(|| {
                    TyperError::message(format!(
                        "int_between arg{i} is a Constant; expected a Variable"
                    ))
                })?;
                hl_args.push(lookup_operand(value_map, var, op, &format!("arg{i}"))?);
            }
            let result = resolve_result_hlvalue(op, value_map)?;
            Ok(vec![FlowspaceOp::new("int_between", hl_args, result)])
        }

        // `llop.threadlocalref_addr` (`lloperation.py`). Zero operands
        // after `_LLOpEntry.specialize_call` skips RESULTTYPE. It is not
        // a flowspace operator; carry it under the llop name.
        OpKind::LoweredBlackholeOp { opname, args }
            if opname == "threadlocalref_addr" && args.is_empty() =>
        {
            let result = resolve_result_hlvalue(op, value_map)?;
            Ok(vec![FlowspaceOp::new(
                "threadlocalref_addr",
                vec![],
                result,
            )])
        }

        // `ptr::write` / `*p = v` / `*p` on raw memory.  Upstream the
        // high-level form is an llop call (`llop.raw_load(TYPE, addr,
        // offset)` / `llop.raw_store(addr, offset, value)`);
        // `_LLOpEntry.compute_result_annotation` binds
        // `lltype_to_annotation(RESULTTYPE.const)` and
        // `_LLOpEntry.specialize_call` skips TYPE (`hop.args_s[1:]`) then
        // re-emits the same-named llop.  RESULTTYPE travels as
        // `ConstValue::LowLevelType` (`Bookkeeper.immutablevalue` →
        // `SomeType`); flowin re-derives the result from it.
        OpKind::RawLoad {
            base,
            offset,
            item_ty,
            itemsize,
            is_item_signed,
        } => {
            let item_ll =
                raw_load_item_lltype(item_ty, *itemsize, *is_item_signed, op.result.as_ref())?;
            let type_hl =
                Hlvalue::Constant(Constant::new(ConstValue::LowLevelType(Box::new(item_ll))));
            let base_hl = lookup_operand(value_map, base, op, "base")?;
            let offset_hl = lookup_operand(value_map, offset, op, "offset")?;
            let result = resolve_result_hlvalue(op, value_map)?;
            Ok(vec![FlowspaceOp::new(
                "raw_load",
                vec![type_hl, base_hl, offset_hl],
                result,
            )])
        }
        OpKind::RawStore {
            base,
            offset,
            value,
            ..
        } => {
            let base_hl = lookup_operand(value_map, base, op, "base")?;
            let offset_hl = lookup_operand(value_map, offset, op, "offset")?;
            let value_hl = lookup_operand(value_map, value, op, "value")?;
            let result = resolve_result_hlvalue(op, value_map)?;
            seed_raw_item_annotation(&result, LowLevelType::Void);
            Ok(vec![FlowspaceOp::new(
                "raw_store",
                vec![base_hl, offset_hl, value_hl],
                result,
            )])
        }
        // `llop.gc_load_indexed(TYPE, base, index, scale, base_ofs)`:
        // RESULTTYPE travels first as for `raw_load`; `scale` and
        // `base_ofs` are the constants `rewrite_op_gc_load_indexed` asks for.
        OpKind::GcLoadIndexed {
            base,
            index,
            scale,
            base_ofs,
            item_ty,
            itemsize,
            is_item_signed,
        } => {
            let item_ll = raw_item_lltype(item_ty, *itemsize, *is_item_signed)?;
            let type_hl =
                Hlvalue::Constant(Constant::new(ConstValue::LowLevelType(Box::new(item_ll))));
            let base_hl = lookup_operand(value_map, base, op, "base")?;
            let index_hl = lookup_operand(value_map, index, op, "index")?;
            let scale_hl = Hlvalue::Constant(Constant::new(ConstValue::Int(*scale)));
            let base_ofs_hl = Hlvalue::Constant(Constant::new(ConstValue::Int(*base_ofs)));
            let result = resolve_result_hlvalue(op, value_map)?;
            Ok(vec![FlowspaceOp::new(
                "gc_load_indexed",
                vec![type_hl, base_hl, index_hl, scale_hl, base_ofs_hl],
                result,
            )])
        }

        // `lltype.malloc(T, flavor='raw')` / `lltype.free(p, flavor='raw')`.
        // The frontend emits `OpKind::RawMalloc` for a typed raw struct and
        // for the scalar `&mut i64` spill (`address.rs`
        // `install_raw_scalar_address_call`). Upstream the high-level form
        // is `simple_call(lltype.malloc, TYPE, flavor='raw')`; `rtype_malloc`
        // genops the llop `malloc(TYPE, flags)` that
        // `jtransform.py _rewrite_raw_malloc` residualizes. Emit that rtyped
        // shape here, the way `RawLoad` emits `raw_load(TYPE, addr, ofs)`.
        // `ann_malloc` annotates `SomePtr(Ptr(TYPE))`; `history.py`
        // `getkind` of a raw pointer is `'int'` at the codewriter.
        OpKind::RawMalloc {
            owner,
            TYPE,
            zero,
            track_allocation,
            add_memory_pressure,
            extra_flags,
            length,
        } => {
            let malloc_type = raw_malloc_type_const(owner, TYPE);
            let type_hl = Hlvalue::Constant(Constant::new(ConstValue::LowLevelType(Box::new(
                malloc_type.clone(),
            ))));
            let flags_hl = Hlvalue::Constant(Constant::new(raw_malloc_flags_const(
                *zero,
                *track_allocation,
                *add_memory_pressure,
                extra_flags,
            )));
            let result = resolve_result_hlvalue(op, value_map)?;
            seed_malloc_result_annotation(&result, malloc_type);
            if let Some(n) = length {
                let n_hl = lookup_operand(value_map, n, op, "length")?;
                Ok(vec![FlowspaceOp::new(
                    "malloc_varsize",
                    vec![type_hl, flags_hl, n_hl],
                    result,
                )])
            } else {
                Ok(vec![FlowspaceOp::new(
                    "malloc",
                    vec![type_hl, flags_hl],
                    result,
                )])
            }
        }
        OpKind::RawFree { ptr } => {
            let ptr_hl = lookup_operand(value_map, ptr, op, "ptr")?;
            let flags_hl = Hlvalue::Constant(Constant::new(raw_malloc_flags_const(
                false,
                true,
                false,
                &[],
            )));
            let result = resolve_result_hlvalue(op, value_map)?;
            seed_raw_item_annotation(&result, LowLevelType::Void);
            Ok(vec![FlowspaceOp::new(
                "free",
                vec![ptr_hl, flags_hl],
                result,
            )])
        }

        // ─── Stage-invariant fail-loud catch-all ───
        // No remaining variants reach here legitimately: every legitimate
        // pre-rtyper input shape has an explicit arm above, every
        // post-rtyper jtransform-emitted variant is enumerated in
        // `post_rtyper_jtransform_variant_name` and short-circuits with
        // a stage-mismatch message before this fall-through, and every
        // pyre-internal rtyper-cutover variant (`IndirectCall`) has its
        // own targeted fail-loud arm.  Hitting
        // this catch-all means a brand-new `OpKind` was added without
        // updating either the explicit translate arm OR the variant-name
        // table — fail-loud with a clear pointer at where the missing
        // arm should land.
        other => {
            let variant = opkind_variant_name(other);
            if let Some(stage_msg) = post_rtyper_jtransform_variant_name(other) {
                Err(TyperError::message(format!(
                    "translate_op: post-rtyper jtransform variant `{stage_msg}` \
                     reached the flowspace adapter at result={}.  RPython \
                     `rpython/jit/codewriter/jtransform.py` runs *after* the \
                     rtyper has lowered every high-level op, so this variant \
                     must NEVER appear at the rtyper input.  Source of the \
                     leak is upstream — check `rpbc.rs` / `rclass.rs` / the \
                     pre-rtyper graph builder for an emit site that should \
                     have produced a pre-rtyper shape (e.g. `FieldRead` / \
                     `ArrayRead` / `Call`) instead of `{variant}`.",
                    fmt_op_result(op),
                )))
            } else {
                Err(TyperError::message(format!(
                    "translate_op: OpKind variant `{variant}` has no \
                     translate arm and no stage-invariant classification.  \
                     A new pyre-internal variant was added to \
                     `model::OpKind` without updating \
                     `flowspace_adapter::translate_op` or \
                     `opkind_variant_name`.  Add an explicit translate arm \
                     above (lower to flowspace) or, if the variant is \
                     post-rtyper-only, list it in \
                     `post_rtyper_jtransform_variant_name` so the \
                     stage-mismatch message fires.  result={}",
                    fmt_op_result(op),
                )))
            }
        }
    }
}

/// Stable variant name for fail-loud messages. Matches the RPython
/// convention of identifying ops by their opname stem so dual-gate
/// failures are immediately greppable.
fn opkind_variant_name(kind: &OpKind) -> &'static str {
    #[allow(unreachable_patterns)]
    match kind {
        OpKind::Input { .. } => "Input",
        OpKind::ConstInt(_) => "ConstInt",
        OpKind::ConstFnAddr { .. } => "ConstFnAddr",
        OpKind::ConstVtable { .. } => "ConstVtable",
        OpKind::ConstUInt(_) => "ConstUInt",
        OpKind::ConstBool(_) => "ConstBool",
        OpKind::ConstSymbolic { .. } => "ConstSymbolic",
        OpKind::ConstFloat(_) => "ConstFloat",
        OpKind::ConstInt128(_) => "ConstInt128",
        OpKind::ConstUInt128(_) => "ConstUInt128",
        OpKind::ConstSingleFloat(_) => "ConstSingleFloat",
        OpKind::ConstStr(_) => "ConstStr",
        OpKind::ConstRef(_) => "ConstRef",
        OpKind::ConstPrebuilt { .. } => "ConstPrebuilt",
        OpKind::ConstRefNull => "ConstRefNull",
        OpKind::ConstNone => "ConstNone",
        OpKind::ConstRefAddr(_) => "ConstRefAddr",
        OpKind::FieldRead { .. } => "FieldRead",
        OpKind::FieldWrite { .. } => "FieldWrite",
        OpKind::ArrayRead { .. } => "ArrayRead",
        OpKind::ArrayLen { .. } => "ArrayLen",
        OpKind::ArrayWrite { .. } => "ArrayWrite",
        OpKind::InteriorFieldRead { .. } => "InteriorFieldRead",
        OpKind::InteriorFieldWrite { .. } => "InteriorFieldWrite",
        OpKind::InteriorPtrExpose { .. } => "InteriorPtrExpose",
        OpKind::StoreThroughPtr { .. } => "StoreThroughPtr",
        OpKind::LoadThroughPtr { .. } => "LoadThroughPtr",
        OpKind::Call { .. } => "Call",
        OpKind::GuardTrue { .. } => "GuardTrue",
        OpKind::GuardFalse { .. } => "GuardFalse",
        OpKind::GuardValue { .. } => "GuardValue",
        OpKind::IndirectCall { .. } => "IndirectCall",
        OpKind::BinOp { .. } => "BinOp",
        OpKind::UnaryOp { .. } => "UnaryOp",
        OpKind::VableForce { .. } => "VableForce",
        OpKind::VableFieldRead { .. } => "VableFieldRead",
        OpKind::VableFieldWrite { .. } => "VableFieldWrite",
        OpKind::VableArrayRead { .. } => "VableArrayRead",
        OpKind::VableArrayWrite { .. } => "VableArrayWrite",
        OpKind::VableArrayLen { .. } => "VableArrayLen",
        OpKind::CallElidable { .. } => "CallElidable",
        OpKind::CallResidual { .. } => "CallResidual",
        OpKind::CallMayForce { .. } => "CallMayForce",
        OpKind::InlineCall { .. } => "InlineCall",
        OpKind::RecursiveCall { .. } => "RecursiveCall",
        OpKind::JitDebug { .. } => "JitDebug",
        OpKind::AssertGreen { .. } => "AssertGreen",
        OpKind::CurrentTraceLength => "CurrentTraceLength",
        OpKind::IsConstant { .. } => "IsConstant",
        OpKind::IsVirtual { .. } => "IsVirtual",
        OpKind::GuardClass { .. } => "GuardClass",
        OpKind::IsInstance { .. } => "IsInstance",
        OpKind::ConditionalCall { .. } => "ConditionalCall",
        OpKind::ConditionalCallValue { .. } => "ConditionalCallValue",
        OpKind::RecordKnownResult { .. } => "RecordKnownResult",
        OpKind::RecordQuasiImmutField { .. } => "RecordQuasiImmutField",
        OpKind::JitForceQuasiImmutable { .. } => "JitForceQuasiImmutable",
        OpKind::Live { .. } => "Live",
        OpKind::JitMergePoint { .. } => "JitMergePoint",
        OpKind::LoopHeader { .. } => "LoopHeader",
        OpKind::Abort { .. } => "Abort",
        OpKind::NewArrayClear { .. } => "NewArrayClear",
        OpKind::NewListClear { .. } => "NewListClear",
        OpKind::New { .. } => "New",
        OpKind::RawMalloc { .. } => "RawMalloc",
        OpKind::RawFree { .. } => "RawFree",
        OpKind::NewWithVtable { .. } => "NewWithVtable",
        OpKind::NewArray { .. } => "NewArray",
        OpKind::NewTuple { .. } => "NewTuple",
        OpKind::NewList { .. } => "NewList",
        OpKind::GetSlice { .. } => "GetSlice",
        OpKind::ExtendWithCharp { .. } => "ExtendWithCharp",
        OpKind::RawLoad { .. } => "RawLoad",
        OpKind::RawStore { .. } => "RawStore",
        OpKind::GcLoadIndexed { .. } => "GcLoadIndexed",
        OpKind::Hint { .. } => "Hint",
        OpKind::LoweredBlackholeOp { .. } => "LoweredBlackholeOp",
        OpKind::LoadStatic { .. } => "LoadStatic",
        // Catch-all for variants pyre may add without bumping this
        // table — surfaces as `<unknown>` in the fail-loud message
        // rather than a misleading variant tag.  The catch-all message
        // (above) instructs the reader to extend this table.
        _ => "<unknown OpKind variant>",
    }
}

/// Identify whether `kind` is a post-rtyper jtransform-emitted variant
/// (i.e., emitted by `rpython/jit/codewriter/jtransform.py` AFTER the
/// rtyper has lowered every high-level op).  These variants must NEVER
/// reach the flowspace adapter — a leak indicates the upstream pre-
/// rtyper graph builder (or pyre's `rpbc.rs` / `rclass.rs`) emitted the
/// post-rtyper shape directly instead of routing through the rtyper-
/// equivalent lowering step.  Returns `Some(name)` for fail-loud messages.
fn post_rtyper_jtransform_variant_name(kind: &OpKind) -> Option<&'static str> {
    Some(match kind {
        OpKind::VableFieldRead { .. } => "VableFieldRead (jtransform.py:651-927)",
        OpKind::VableFieldWrite { .. } => "VableFieldWrite (jtransform.py:651-927)",
        OpKind::VableArrayRead { .. } => "VableArrayRead (jtransform.py:651-927)",
        OpKind::VableArrayWrite { .. } => "VableArrayWrite (jtransform.py:651-927)",
        OpKind::VableArrayLen { .. } => "VableArrayLen (jtransform.py:808-817)",
        OpKind::CallElidable { .. } => "CallElidable (jtransform.py:414-435 rewrite_call)",
        OpKind::CallResidual { .. } => "CallResidual (jtransform.py:414-435 rewrite_call)",
        OpKind::CallMayForce { .. } => "CallMayForce (jtransform.py:414-435 rewrite_call)",
        OpKind::InlineCall { .. } => "InlineCall (jtransform.py:473-482)",
        OpKind::RecursiveCall { .. } => "RecursiveCall (jtransform.py:522-534)",
        OpKind::JitDebug { .. } => "JitDebug (jtransform.py:1731-1743)",
        OpKind::AssertGreen { .. } => "AssertGreen (jtransform.py:1731-1743)",
        OpKind::CurrentTraceLength => "CurrentTraceLength (jtransform.py:1731-1743)",
        OpKind::IsConstant { .. } => "IsConstant (jtransform.py:1731-1743)",
        OpKind::IsVirtual { .. } => "IsVirtual (jtransform.py:1731-1743)",
        OpKind::GuardClass { .. } => "GuardClass (jtransform.py:1004-1010)",
        OpKind::ConditionalCall { .. } => "ConditionalCall (jtransform.py:1665-1688)",
        OpKind::ConditionalCallValue { .. } => "ConditionalCallValue (jtransform.py:1665-1688)",
        OpKind::RecordKnownResult { .. } => "RecordKnownResult (jtransform.py:292-313)",
        OpKind::RecordQuasiImmutField { .. } => "RecordQuasiImmutField (jtransform.py:901-903)",
        OpKind::JitForceQuasiImmutable { .. } => "JitForceQuasiImmutable (jtransform.py:2242)",
        OpKind::Live { .. } => "Live (jtransform.py:469,481,533)",
        OpKind::JitMergePoint { .. } => "JitMergePoint (jtransform.py:1690-1718)",
        OpKind::LoopHeader { .. } => "LoopHeader (jtransform.py:1690-1718)",
        OpKind::NewArray { .. } => "NewArray (jtransform.py do_fixed_newlist)",
        OpKind::NewArrayClear { .. } => "NewArrayClear (jtransform.py do_fixed_newlist_clear)",
        OpKind::NewListClear { .. } => {
            "NewListClear (jtransform.py:1938-1943 do_resizable_newlist_clear)"
        }
        // `OpKind::Abort` is pyre-only — RPython raises `FlowingError`
        // (`flowspace/flowcontext.py`) and drops the function
        // before reaching the rtyper.  Now handled by an explicit
        // `Ok(Vec::new())` arm in `translate_op`, but the diagnostic
        // name is retained here so the post-rtyper variant table can
        // still surface the marker if a leak ever reaches it.
        // Each front-end `stop_unsupported` / `continue_with_unknown`
        // emit-site is retired by lowering its specific expression
        // form (`ConstStr`, `Range`, `Closure`, etc.).
        OpKind::Abort { .. } => "Abort (runtime extension marker)",
        _ => return None,
    })
}

/// Output of [`function_graph_to_flowspace`] — the assembled
/// `flowspace::FunctionGraph` plus enough side tables for
/// `specialize_legacy_graph` to drive `RPythonTyper::specialize`
/// against pyre's annotator surface and read back per-`Variable`
/// concretetypes.
#[derive(Debug)]
pub struct FlowspaceAdapterOutput {
    /// Assembled `flowspace::FunctionGraph` carrying every legacy block
    /// translated to a `flowspace::Block` over `Hlvalue` operands.
    /// Wrapped in `Rc<RefCell<_>>` to match RPython's
    /// `FunctionDesc.cache` ownership shape — handed to
    /// `RPythonAnnotator` directly.
    pub graph: Rc<RefCell<FlowspaceGraph>>,
    /// Legacy graph `Variable` → typed flowspace `Variable`; each typed
    /// Variable's `concretetype` is read after `specialize` returns.
    pub value_to_var: LegacyToTyped,
    /// All block-local typed representatives for each legacy Variable.
    /// See [`LegacyToTypedCandidates`].
    pub value_to_var_candidates: LegacyToTypedCandidates,
    /// Const-define result `Variable` -> `Constant.concretetype`.
    /// Materialised at lift time from `OpKind::ConstInt` / `ConstFloat`
    /// via `Constant::with_concretetype`,
    /// matching RPython's `Constant.concretetype` ground truth.  The
    /// per-`Variable` `LowLevelType` is read directly so the projector
    /// does not have to reconstruct the kind from the reduced legacy
    /// `ValueType` view.
    pub constant_concretetypes: HashMap<Variable, LowLevelType>,
    /// Actual constant representatives, retained for the Constant arm of
    /// simplify.py::remove_identical_vars_SSA's phi renaming. Type equality
    /// alone is not evidence that two incoming constants are equal.
    pub constant_hlvalues: HashMap<Variable, Hlvalue>,
    /// `BlockId → flowspace::BlockRef` mapping built by
    /// `function_graph_to_flowspace_inner`. Includes the canonical
    /// `returnblock` and `exceptblock` (mapped to the
    /// `FunctionGraph::with_return_var`-allocated final blocks) so any
    /// legacy Link targeting them resolves correctly. Phase B copies
    /// `transform_dead_code` / `cutoff_alwaysraising_block` onto the
    /// GraphStore graph through this 1:1 map.
    pub block_map: HashMap<BlockId, BlockRef>,
}

/// Translate a legacy `ExitCase` into the `Hlvalue` slot expected by
/// `flowspace::Link.exitcase`. RPython encodes the discriminating value
/// as a `Hlvalue::Constant` carrying the matched bool / Python value
/// (`flowspace/model.py`).
fn exitcase_to_hlvalue(
    exitcase: Option<&ExitCase>,
    call_registry: &crate::translator::rtyper::call_registry::CallRegistry,
) -> Result<Option<Hlvalue>, TyperError> {
    Ok(match exitcase {
        None => None,
        Some(ExitCase::Bool(b)) => Some(Hlvalue::Constant(constant_from_constvalue(
            ConstValue::Bool(*b),
        ))),
        Some(ExitCase::Const(cv)) => Some(Hlvalue::Constant(constant_from_constvalue(cv.clone()))),
        // `except OperationError`: the carrier's class object, the one the
        // bookkeeper mints as an `Exception` subclass.
        Some(ExitCase::ErrorCarrier) => {
            let class = call_registry
                .bookkeeper()
                .exception_carrier_class()
                .ok_or_else(|| {
                    TyperError::message(
                        "ExitCase::ErrorCarrier on a pipeline that named no error carrier",
                    )
                })?;
            Some(Hlvalue::Constant(Constant::new(ConstValue::HostObject(
                class,
            ))))
        }
        // The class object, not the vtable. `flowin` on a canraise link
        // calls `getuniqueclassdef` on this constant. No CLASSTYPE
        // concretetype: same stamp as the carrier class constant.
        Some(ExitCase::ExceptionClass(class)) => Some(Hlvalue::Constant(Constant::new(
            ConstValue::HostObject(class.host_object()),
        ))),
    })
}

fn constant_from_constvalue(value: ConstValue) -> Constant {
    match value {
        ConstValue::Int(n) => Constant::with_concretetype(ConstValue::Int(n), LowLevelType::Signed),
        ConstValue::UInt(n) => {
            Constant::with_concretetype(ConstValue::UInt(n), LowLevelType::Unsigned)
        }
        ConstValue::Int128(n) => {
            Constant::with_concretetype(ConstValue::Int128(n), LowLevelType::SignedLongLongLong)
        }
        ConstValue::UInt128(n) => {
            Constant::with_concretetype(ConstValue::UInt128(n), LowLevelType::UnsignedLongLongLong)
        }
        ConstValue::Bool(b) => Constant::with_concretetype(ConstValue::Bool(b), LowLevelType::Bool),
        ConstValue::Float(bits) => {
            Constant::with_concretetype(ConstValue::Float(bits), LowLevelType::Float)
        }
        other => Constant::new(other),
    }
}

pub(crate) fn legacy_const_define_hlvalue(
    op: &SpaceOperation,
    call_registry: Option<&crate::translator::rtyper::call_registry::CallRegistry>,
) -> Result<Option<Hlvalue>, TyperError> {
    // Const-define ops always carry a result Variable; bail on the
    // (malformed) result-less op so the caller can key the const
    // concretetype by `op.result` identity.
    if op.result.is_none() {
        return Ok(None);
    }
    match &op.kind {
        OpKind::ConstInt(n) => Ok(Some(Hlvalue::Constant(Constant::with_concretetype(
            ConstValue::Int(*n),
            LowLevelType::Signed,
        )))),
        OpKind::ConstFnAddr { value, .. } => Ok(Some(Hlvalue::Constant(
            Constant::with_concretetype(ConstValue::Int(*value), LowLevelType::Signed),
        ))),
        OpKind::ConstVtable {
            impl_key,
            trait_leaf,
        } => Ok(Some(Hlvalue::Constant(Constant::with_concretetype(
            ConstValue::Vtable {
                impl_key: impl_key.clone(),
                trait_leaf: trait_leaf.clone(),
            },
            LowLevelType::Signed,
        )))),
        OpKind::ConstUInt(n) => Ok(Some(Hlvalue::Constant(Constant::with_concretetype(
            ConstValue::UInt(*n),
            LowLevelType::Unsigned,
        )))),
        OpKind::ConstInt128(n) => Ok(Some(Hlvalue::Constant(Constant::with_concretetype(
            ConstValue::Int128(*n),
            LowLevelType::SignedLongLongLong,
        )))),
        OpKind::ConstUInt128(n) => Ok(Some(Hlvalue::Constant(Constant::with_concretetype(
            ConstValue::UInt128(*n),
            LowLevelType::UnsignedLongLongLong,
        )))),
        OpKind::ConstBool(b) => Ok(Some(Hlvalue::Constant(Constant::with_concretetype(
            ConstValue::Bool(*b),
            LowLevelType::Bool,
        )))),
        OpKind::ConstFloat(bits) => Ok(Some(Hlvalue::Constant(Constant::with_concretetype(
            ConstValue::Float(*bits),
            LowLevelType::Float,
        )))),
        OpKind::ConstRefNull => Ok(Some(Hlvalue::Constant(const_ref_gcref_constant(None)))),
        // The annotator `None` constant — `Constant(NoneType)`,
        // `concretetype = Void`.  `immutableconstant` annotates it
        // `SomeValue::None_` (bookkeeper `immutablevalue(&ConstValue::None)`
        // → `s_none()`), the shape `decompose_slice_args`'s `stop_is_none`
        // selection reads for a `[start:]` getslice.  Same `(None, Void)`
        // carrier `set_return` uses for a void return.
        OpKind::ConstNone => Ok(Some(Hlvalue::Constant(Constant::with_concretetype(
            ConstValue::None,
            LowLevelType::Void,
        )))),
        OpKind::ConstRefAddr(addr) => {
            let result = op
                .result
                .as_ref()
                .expect("const-define result present after the result.is_none() guard");
            Ok(Some(const_ref_addr_define_hlvalue(*addr, result)))
        }
        // Prebuilt-constant-array define-op.  A module-level constant
        // array (`OP_STACKDEL: [i32; N]`) is carried as a bare immutable
        // `Constant(list)`; `immutableconstant` annotates it `SomeList`
        // and its `arr[i]` read is a foldable getarrayitem.  `front::mir`
        // has no ConstList opkind and synthesises a 0-arg
        // `Call(["__const_int_array", <i0>, …])` instead
        // (`fold_named_const_int_array_global`); re-fold that define-op to
        // the upstream Constant shape here, the same way the
        // `__str_const` arm below re-folds a string literal.
        kind if is_const_prebuilt_array_define(kind) => Ok(const_prebuilt_array_items(kind)
            .map(|items| Hlvalue::Constant(Constant::new(ConstValue::List(Arc::new(items)))))),
        // String-literal constant.  Upstream flowspace carries a string
        // literal as a bare `Constant('text')` SSA value (annotated
        // `SomeString` by `immutablevalue`); `front::mir` has no
        // ConstStr opkind and synthesises a 0-arg
        // `Call(["__str_const", <text>])` instead (`mir.rs`).
        // Re-fold that define-op to the upstream Constant shape here.
        // The stamped lltype is `Ptr(STR)` — fixed for every string
        // constant, same as the primitive arms above (the rtyper's
        // `StringRepr.convert_const` re-derives the same `Ptr(STR)`
        // per use; `inputconst` always converts from `c.value`, so
        // the ByteStr payload is never read through this stamp).
        // Without the stamp the define-result Variable has no kind,
        // and the dual-gate projection reports the slot as a
        // `legacy=GcRef, real=Unknown` divergence on every graph
        // containing a string literal.
        OpKind::Call {
            target: crate::model::CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } if args.is_empty() && segments.len() == 2 && segments[0] == "__str_const" => {
            Ok(Some(Hlvalue::Constant(Constant::with_concretetype(
                ConstValue::ByteStr(segments[1].clone().into_bytes()),
                crate::translator::rtyper::lltypesystem::rstr::STRPTR.clone(),
            ))))
        }
        OpKind::Call { target, args, .. }
            if args.is_empty() && crate::model::fn_const_segments(target).is_some() =>
        {
            let segments = crate::model::fn_const_segments(target).expect("guard checked");
            let resolved = crate::model::fn_const_resolved_path(target).expect("guard checked");
            let call_registry = call_registry.ok_or_else(|| {
                TyperError::message(format!(
                    "fn const {:?} requires a CallRegistry to materialise getfunctionptr",
                    segments
                ))
            })?;
            let key = crate::translator::rtyper::call_registry::FunctionPathKey::for_call_registry(
                &resolved,
            );
            let entry = call_registry.lookup(&key).ok_or_else(|| {
                TyperError::message(format!(
                    "fn const {:?} did not resolve to a registered callee",
                    key.segments()
                ))
            })?;
            // `executioncontext.py` `setllprofile`: a `ProfileFunc` family
            // member is a `FunctionDesc` PBC (`bookkeeper.py` `getdesc`),
            // not `getfunctionptr` / `SomePtr`. Both the field annotation
            // and this constant must be `SomePBC` or the store unions
            // `SomePtr` with `SomePBC`.
            if call_registry
                .bookkeeper()
                .is_profilefunc_graph_path(segments)
            {
                return Ok(Some(Hlvalue::Constant(Constant::new(
                    ConstValue::HostObject(entry.host_object.clone()),
                ))));
            }
            // A fn-const is a reified `FnDef`: the annotator constant is
            // `CallRegistry.entry.host_object` (`SomePBC([FunctionDesc])`),
            // the same pyobj direct calls already use. Do not mint a second
            // `HostObject` / `ConstValue::Function`. The LL type is still
            // `Ptr(FuncType)` (`getfunctionptr` / `declared_funcptr_type`);
            // the legacy/codewriter dual-gate stamps Signed
            // (`is_fn_const_define`). Taking the address does NOT need the
            // callee's body — only its declared signature.  Three
            // populate-time realities block the precise `getfunctionptr`,
            // and all three fall back to the callee's DECLARED LLBC
            // signature (projected at the populate pre-pass; same fidelity
            // class as `FOREIGN_STDLIB_EXTERNALS`) so the caller's lift
            // succeeds instead of recording a lazy-failure that poisons
            // every attr-lookup caller:
            //   1. no graph is rtyped yet (every arg `concretetype` is `None`);
            //   2. the callee's graph is still being built (a fn-const
            //      cycle), so its pygraph is not cached;
            //   3. the callee's BODY does not lift — e.g. an unregistered
            //      iterator/container adapter, a separate front-lowering gap
            //      (#65).  The address is still valid; only JIT-compiling the
            //      body is blocked, and this entry is never JIT-called.
            // A callee whose signature is not fully projectable leaves the slot
            // `None`; the site then fails closed with the most specific
            // diagnosis, exactly as before.
            use crate::translator::rtyper::lltypesystem::lltype;
            let fd = entry.function_desc.borrow();
            // `FunctionDesc.getgraphs` is requested graphs only. A fn-const
            // may take the address before any specializer requests a
            // graph; the code-object template is that backlink
            // (`translator.buildflowgraph`).
            let maybe_graph = fd
                .getgraphs()
                .into_iter()
                .next()
                .or_else(|| fd.source_template());
            drop(fd);
            let lift_error = entry.lift_error();
            // The declared LLBC signature is the one `FuncType` for this
            // Rust `fn` type (`getfunctionptr` / `FuncType` from the
            // graph's declared args). Prefer it over a rtyped
            // `getfunctionptr`: after rtyping, a slice arg's
            // concretetype is a list pointer, which is a different
            // `ll_ptrtype` from the parameter-seed spelling of the same
            // `fn(&[PyObjectRef]) -> …`. Keep the graph backlink when a
            // pygraph is cached.
            let func_ptr = match entry.declared_funcptr_type() {
                Some(ft) => match &maybe_graph {
                    Some(graph) => lltype::functionptr_for_graph_with_type(&graph.graph, ft),
                    None => {
                        lltype::functionptr(ft, &key.segments().join("::"), None, None::<String>)
                    }
                },
                None => {
                    let precise = match (&maybe_graph, &lift_error) {
                        (Some(graph), None) => {
                            lltype::getfunctionptr(&graph.graph, lltype::_getconcretetype).ok()
                        }
                        _ => None,
                    };
                    match precise {
                        Some(func_ptr) => func_ptr,
                        None => {
                            return Err(TyperError::message(match lift_error {
                                Some(err) => format!(
                                    "fn const {:?} resolved to an unbuildable callee: {err}",
                                    key.segments()
                                ),
                                None => format!(
                                    "fn const {:?} resolved to a registry entry without a cached graph",
                                    key.segments()
                                ),
                            }));
                        }
                    }
                }
            };
            let func_ptr_type = crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Ptr(
                Box::new(func_ptr._TYPE.clone()),
            );
            Ok(Some(Hlvalue::Constant(Constant::with_concretetype(
                ConstValue::HostObject(entry.host_object.clone()),
                func_ptr_type,
            ))))
        }
        // RPython parity: unit-variant ctors (`StepResult::Continue`,
        // `LoopResult::Done`, …) are pre-built singleton instances at
        // the rtyper layer (`rclass.InstanceRepr.
        // get_reusable_prebuilt_instance`), so the codewriter never
        // sees a call op for them — the rtyper folds them to
        // `Constant(prebuilt_ptr)` before `jtransform` runs.
        //
        // Pyre's frontend (`front::mir`) lowers a unit-variant
        // path expression to `OpKind::Call { target:
        // SyntheticTransparentCtor, args: [], result_ty: Unknown }`;
        // without this pre-fold the args=[] call falls through to
        // `handle_residual_call` and leaves a `residual_call_r/d>r`
        // op in the walker arm body that breaks the walker's arm
        // dispatch.
        //
        // The `is_synthetic_unit_variant_path` allowlist
        // (StepResult, LoopResult, JitAction, CompareOp variants) is
        // the same set consulted here — both layers agree on which
        // paths are unit-variant singletons.
        OpKind::Call {
            target:
                crate::model::CallTarget::SyntheticTransparentCtor {
                    name,
                    owner_path,
                    variant_tag,
                    ..
                },
            args,
            ..
        } if args.is_empty() => {
            let mut segments = owner_path.clone();
            segments.push(name.clone());
            if !crate::translator::rtyper::unit_variant_fold::is_synthetic_unit_variant_path(
                &segments,
            ) {
                return Ok(None);
            }
            // PyPy rtyper folds unit-variant PBC constructors into a
            // singleton instance pointer before jtransform sees them
            // (`rtyper/rpbc.py::SingleFrozenPBCRepr`).  The
            // pre-fold here materialises the same shape inside the
            // flowspace graph so the per-graph annotator surfaces a
            // `Hlvalue::Constant(HostObject(prebuilt_instance))` to
            // downstream rtyper passes.  This only
            // affects graphs that go through the rtyper Match arm
            // (`dual_gate_publish_concretetypes`).  Graphs registered
            // directly through `register_function_graph` can take the
            // Skip arm and bypass this pre-fold;
            // the residual `OpKind::Call` survives into jtransform
            // and is emitted as a `residual_call_r_r` wrapper there.
            // Closing that gap requires either an early-pass on
            // `FunctionGraph` ahead of jtransform or extending
            // `is_synthetic_result_option_ctor` to handle the args=0
            // case.
            let qualname = segments.join(".");
            // Reuse the bookkeeper's interned-class prebuilt instance so this
            // legacy fold path produces the same `HostObject` Arc as the
            // pre-jtransform `fold_unit_variant_ctors` pass — mirrors
            // `InstanceRepr.get_reusable_prebuilt_instance` caching on
            // the per-rtyper `instance_reprs` map
            // (`rpython/rtyper/rclass.py`).  Without this, two
            // graphs that reach the same unit variant via different
            // gate arms would resolve to distinct singletons.
            let Some(registry) = call_registry else {
                return Ok(None);
            };
            let instance =
                crate::translator::rtyper::unit_variant_fold::intern_unit_variant_prebuilt_instance(
                    registry.bookkeeper(),
                    &qualname,
                    *variant_tag,
                );
            let Some(instance) = instance else {
                return Ok(None);
            };
            Ok(Some(Hlvalue::Constant(Constant::with_concretetype(
                ConstValue::HostObject(instance),
                crate::translator::rtyper::rclass::OBJECTPTR.clone(),
            ))))
        }
        OpKind::ConstRef(obj) if obj.is_class() => {
            let registry = call_registry.unwrap_or_else(|| {
                panic!(
                    "class ConstRef `{}` requires a CallRegistry",
                    obj.qualname()
                )
            });
            let name = obj.qualname();
            let host = registry
                .bookkeeper()
                .struct_root_classes()
                .get(name)
                .cloned()
                .unwrap_or_else(|| panic!("class ConstRef `{name}` is not an interned class"));
            Ok(Some(Hlvalue::Constant(Constant::new(
                ConstValue::HostObject(host),
            ))))
        }
        OpKind::ConstPrebuilt { key, value } => {
            let call_registry = call_registry.ok_or_else(|| {
                TyperError::message(format!(
                    "ConstPrebuilt global key crate={} def_id={} requires a CallRegistry",
                    key.crate_name, key.def_id
                ))
            })?;
            let v = call_registry.materialize_prebuilt_global(key, value)?;
            Ok(Some(Hlvalue::Constant(Constant::new(v))))
        }
        _ => Ok(None),
    }
}

/// Translate a single legacy `LinkArg` into a `Hlvalue`. `LinkArg::Value`
/// resolves through `value_map` (which carries Variable identities for
/// regular operands and inlined constants for `OpKind::ConstInt` /
/// `ConstFloat` defines, mirrored in tests by
/// `build_value_to_hlvalue_map`). `LinkArg::Const` materialises a
/// fresh `Hlvalue::Constant`.
///
/// `source_block_id` / `target_block_id` / `arg_index` carry the
/// surrounding context for fail-loud diagnostics — when the lookup
/// misses, the message embeds the predecessor and successor block ids
/// plus the `arg_index` into `Link.args`, so per-graph diagnosis can
/// locate the broken link without re-traversing the graph.  Mirrors
/// the role-bearing enrichment of `lookup_operand` (variant name +
/// arg role).  The required substring `"undefined operand"`
/// is preserved verbatim for `is_known_unported`
/// (`cutover.rs`).
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn link_arg_to_hlvalue(
    arg: &LinkArg,
    value_map: &HashMap<Variable, Hlvalue>,
    source_block_id: BlockId,
    target_block_id: BlockId,
    arg_index: usize,
) -> Result<Hlvalue, TyperError> {
    match arg {
        // `LinkArg::Const` now carries the full upstream-orthodox
        // `Constant` (id + value + concretetype) directly — no need
        // to round-trip through `constant_from_constvalue` and
        // mint a fresh id.
        LinkArg::Const(cv) => Ok(Hlvalue::Constant(cv.clone())),
        LinkArg::Value(var) => value_map
            .get(var)
            .cloned()
            .or_else(|| void_constant_for(var))
            .ok_or_else(|| {
                TyperError::message(format!(
                    "translate_op: undefined operand {var:?} as Link.args[{arg_index}] entry \
                 (source block {source_block_id:?} -> target block {target_block_id:?}) — \
                 adapter invariant broken (every referenced operand must be \
                 defined as a block inputarg or op result)",
                ))
            }),
    }
}

/// Translate an exception-link extra variable.
///
/// `BlockRecorder.guessexception` mints link-local `last_exception` /
/// `last_exc_value` Variables for `Link.args` and `Link.extravars`; the
/// target `EggBlock` gets different Variables. `checkgraph` `definevar`
/// (`only_in_link=link`) rejects an extra that is also a block inputarg
/// or op result. The legacy graph may reuse a source-defined Variable as
/// the extra; always mint a named twin into the per-link map so args of
/// the same legacy var become that extra.
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn link_extravar_to_hlvalue(
    arg: &LinkArg,
    name: &str,
    value_map: &mut HashMap<Variable, Hlvalue>,
    value_to_var: &mut LegacyToTyped,
) -> Result<Hlvalue, TyperError> {
    match arg {
        LinkArg::Value(legacy_var) => {
            let mut var = seed_variable(legacy_var);
            // flowcontext.py BlockRecorder.guessexception gives these
            // link-scoped definitions their last_exception/last_exc_value
            // names. SSA_to_SSI excludes those prefixes from ordinary
            // cross-block uses; anonymous variables would be threaded back
            // before the raising operation that actually defines them.
            var.rename(name);
            value_to_var
                .entry(legacy_var.clone())
                .or_insert_with(|| var.clone());
            let hlvalue = Hlvalue::Variable(var);
            value_map.insert(legacy_var.clone(), hlvalue.clone());
            Ok(hlvalue)
        }
        // `LinkArg::Const` now carries the full upstream-orthodox
        // `Constant` (id + value + concretetype) directly — no need
        // to round-trip through `constant_from_constvalue` and
        // mint a fresh id.
        LinkArg::Const(cv) => Ok(Hlvalue::Constant(cv.clone())),
    }
}

fn is_type_of_evalue(kind: &OpKind, evalue: &Variable) -> bool {
    matches!(
        kind,
        OpKind::Call {
            target: crate::model::CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } if segments.as_slice() == ["type"]
            && args.len() == 1
            && args[0].as_variable() == Some(evalue)
    )
}

fn translated_type_of_evalue(ops: &[FlowspaceOp], etype: &Hlvalue, evalue: &Hlvalue) -> bool {
    ops.iter().any(|op| {
        op.opname == "type"
            && op.args.as_slice() == std::slice::from_ref(evalue)
            && op.result == *etype
    })
}

/// Restore the exceptblock link shape `flowcontext.py` produces.
///
/// `BlockRecorder.guessexception` puts the same `last_exception` /
/// `last_exc_value` on `Link.args` and `Link.extravars`. `exc_from_raise`
/// and `tweak_generator_body_graph` compute `w_type = op.type(w_value)`
/// before the `(w_type, w_value)` link. `RaiseImplicit.nomoreblocks`
/// keeps class Constants unwrapped.
fn restore_exceptblock_link_shape(
    legacy: &FunctionGraph,
    legacy_block: &crate::model::Block,
    legacy_link: &crate::model::Link,
    translated_ops: &mut Vec<FlowspaceOp>,
    last_exception: &Option<Hlvalue>,
    last_exc_value: &Option<Hlvalue>,
    args: &mut Vec<Hlvalue>,
) {
    if legacy_link.target != legacy.exceptblock {
        return;
    }
    if let (Some(last_exc), Some(last_val)) = (last_exception, last_exc_value) {
        if args.len() == 2 && (&args[0] != last_exc || &args[1] != last_val) {
            args[0] = last_exc.clone();
            args[1] = last_val.clone();
        }
        return;
    }
    if last_exception.is_some() || last_exc_value.is_some() {
        return;
    }
    let [LinkArg::Value(etype_legacy), LinkArg::Value(evalue_legacy)] = legacy_link.args.as_slice()
    else {
        return;
    };
    let (Some(etype), Some(evalue)) = (args.first(), args.get(1)) else {
        return;
    };
    if translated_type_of_evalue(translated_ops, etype, evalue)
        || legacy_block.operations.iter().any(|op| {
            op.result.as_ref() == Some(etype_legacy) && is_type_of_evalue(&op.kind, evalue_legacy)
        })
    {
        return;
    }
    let duplicated = etype_legacy == evalue_legacy;
    let produced_non_type = legacy_block.operations.iter().any(|op| {
        op.result.as_ref() == Some(etype_legacy) && !is_type_of_evalue(&op.kind, evalue_legacy)
    });
    // `exc_from_raise` types the raised instance even when that instance
    // is a block inputarg (`(evalue, evalue)`). A distinct inputarg in
    // slot 0 may already be class-shaped from a predecessor.
    if !duplicated && legacy_block.inputargs.iter().any(|v| v == etype_legacy) {
        return;
    }
    if !(duplicated || produced_non_type) {
        return;
    }
    let evalue = evalue.clone();
    let etype = Hlvalue::Variable(Variable::new());
    translated_ops.push(FlowspaceOp::new("type", vec![evalue], etype.clone()));
    args[0] = etype;
}

/// Derive per-inputarg `SomeValue` cells for a subject's startblock,
/// preferring an explicit `Variable.annotation` seed (test-fixture
/// hand-built graphs without front-end Input ops) and falling through
/// to the `OpKind::Input { name, ty }` ops the front-end (`front::mir`)
/// emits for the receiver `self` and each typed param.
///
/// Returns one `SomeValue` per `startblock.inputargs` entry, in
/// position order.
///
/// Resolution order per inputarg `vid`:
/// 1. Matching `OpKind::Input { ty, class_root }` op result == `vid` at the
///    startblock — the source-typed production graph from `front::mir`.
/// 2. `legacy.variable(vid).annotation` — fallback for minimal fixtures that
///    have no production-shape Input op and explicitly seed the Variable via
///    `legacy_annotator::setbinding(&var, ty)`.
///
/// Errors:
///
/// - Both sources miss for an inputarg — front-end producer
///   divergence (every typed param emits the Input op alongside the
///   inputargs registration in the front pass; a missing Input op
///   means the producer wired the inputarg without declaring its
///   type and no `Variable.annotation` shell was supplied either).
/// - `valuetype_to_someshell(ty)` returns `None` for the resolved
///   `ValueType` (only `ValueType::Unknown`) — the inputarg's type
///   is an annotation gap; the helper surfaces it the same way
///   `seed_variable` does.
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
pub(crate) fn derive_subject_inputcells(
    legacy: &FunctionGraph,
    // Used to seed a `Ref` receiver with its cached, identity-stable
    // struct-root `ClassDef` via `getuniqueclassdef_for_struct_root`
    // (see the `OpKind::Input` arm below).  `None` (test fixtures) keeps
    // every `Ref` classdef-less, narrowed later by annotation.
    bookkeeper: Option<&Rc<crate::annotator::bookkeeper::Bookkeeper>>,
) -> Result<Vec<crate::annotator::model::SomeValue>, TyperError> {
    // Id-keyed lookup, not the dense `blocks[id.0]` projection — block
    // ids need not be index-aligned (see `reachable_block_ids`).
    let startblock = legacy
        .blocks
        .iter()
        .find(|b| b.id == legacy.startblock)
        .ok_or_else(|| {
            TyperError::message(format!(
                "derive_subject_inputcells: startblock {:?} not present in graph blocks",
                legacy.startblock
            ))
        })?;
    let mut input_by_result: HashMap<
        crate::flowspace::model::Variable,
        (&crate::model::ValueType, &Option<String>),
    > = HashMap::new();
    for op in &startblock.operations {
        if let (Some(result), OpKind::Input { ty, class_root, .. }) = (op.result.as_ref(), &op.kind)
        {
            input_by_result.insert(result.clone(), (ty, class_root));
        }
    }
    let mut cells = Vec::with_capacity(startblock.inputargs.len());
    for (idx, var) in startblock.inputargs.iter().enumerate() {
        // MixLevelHelperAnnotator.getgraph binds supplied argument values.
        // An actual PBC is evidence; a class-wide singleton census is not.
        if let Some(s) = var.annotation.borrow().as_ref()
            && matches!(s.as_ref(), crate::annotator::model::SomeValue::PBC(_))
        {
            cells.push(s.as_ref().clone());
            continue;
        }
        // 1. Front-end Input op at the startblock.  This is the source-type
        // authority, just as RPython seeds a function from its signature and
        // then lets call propagation widen that cell.  In particular, do not
        // let a classdef-less annotation left on the legacy graph erase a
        // richer `PyObjectRef`/W_Root class_root: that stale slot is an input
        // from the transitional walker, not an RPython annotation source.
        if let Some(&(ty, class_root)) = input_by_result.get(var) {
            // The frontend has already lowered this source reference using
            // rptr.py InteriorPtrRepr. Its per-parent TYPE is authoritative.
            if let Some(LowLevelType::Ptr(ptr)) = var.concretetype()
                && let crate::translator::rtyper::lltypesystem::lltype::PtrTarget::Struct(st) =
                    &ptr.TO
                && st._hints.get("interior_ptr_type") == Some(&ConstValue::Bool(true))
            {
                cells.push(
                    crate::translator::rtyper::llannotation::lltype_to_annotation(
                        LowLevelType::Ptr(ptr),
                    ),
                );
                continue;
            }
            let shell = valuetype_to_someshell(ty).ok_or_else(|| {
                TyperError::message(format!(
                    "derive_subject_inputcells: startblock.inputargs[{idx}] \
                     ({var:?}) has `ValueType::{ty:?}` (from Input op) whose \
                     `valuetype_to_someshell` projection is `None` (annotation gap — \
                     only `ValueType::Unknown` lacks a SomeValue shell)"
                ))
            })?;
            // A `Ref` inputarg projects to the abstract `SomeInstance(None)`
            // shell from `valuetype_to_someshell`.  When the front-end
            // resolved the param's struct root (`OpKind::Input.class_root`,
            // populated from `type_root_ident` at front/ast.rs)
            // and the struct-field registry knows that root, seed the
            // receiver with the *cached* `ClassDef` from
            // `getuniqueclassdef_for_struct_root` (bookkeeper.rs). The
            // cache makes the classdef identity-stable across repeated
            // lookups (`Rc::ptr_eq`), so the annotation fixpoint stays
            // independent of graph-processing order — unlike the earlier
            // eager seed that minted a fresh struct-root ClassDef per site
            // (identity divergence → order-dependent fixpoint).  Host structs
            // with no RPython classdef (e.g. `PyFrame::locals_cells_stack_w:
            // *mut FixedObjectArray`) are never a call argument, so
            // call-propagation never narrows them; the seed is the only path
            // that gives them a populated receiver.  Other `Ref` variants
            // (no `class_root`, unknown root, or no bookkeeper) keep the
            // classdef-less shell, narrowed by call-propagation as before
            // (`description.py FunctionDesc.pycall`).
            // A `Vec` of one-word items is the raw `{ptr, len, cap}` header
            // `RustVecRepr` lowers; the front end types it `Int` and names it
            // by its spelling.
            if let (Some(bk), Some(root)) = (bookkeeper, class_root.as_deref())
                && let Some(s_vec) = bk.project_rust_vec(root)
            {
                cells.push(s_vec);
                continue;
            }
            // A function pointer is the same Int bank (`history.getkind` of
            // `Ptr(FuncType)`) named `fn(inputs) -> output` /
            // `Option<fn(inputs) -> output>`. `valuetype_to_someshell` would
            // seed `SomeInteger`. [`fn_ptr_input_seed`]: `Option<ProfileFunc>`
            // is a nullable SomePBC (`executioncontext.py` `setllprofile`,
            // `rpbc.py` `FunctionsPBCRepr`); generic `Option<fn>` is
            // `SomePtr` (`ann_nullptr`); a bare `fn` is Impossible so
            // callers' `pycall` unions the family (`description.py`
            // `FunctionDesc.pycall`).
            if let Some(root) = class_root.as_deref()
                && let Some(s_fn) = fn_ptr_input_seed(
                    root,
                    var.annotation.borrow().as_deref(),
                    bookkeeper.map(|bk| bk.as_ref()),
                )
            {
                cells.push(s_fn);
                continue;
            }
            // A `#[repr(transparent)]` scalar wrapper is the inner word
            // (`discover_transparent_scalar_kinds`). Seeding SomePtr of
            // the wrapper unioned Integer ∪ Ptr at `FrameAnchor::live`
            // (`mergeinputargs`): live's `&self` peels to Unsigned, a
            // caller that kept the class_root minted Ptr of the raw
            // layout. The depth word is that unsigned integer.
            if let (Some(bk), Some(root)) = (bookkeeper, class_root.as_deref())
                && let Some(cell) = bk.transparent_scalar_annotation(root)
            {
                cells.push(cell);
                continue;
            }
            // By-value `#[repr(transparent)]` is the unique non-ZST field
            // (`transparent_nonzst_field`). Seed the inner intern so a
            // pointer wrapper does not mint a sibling ClassDef
            // (`rordereddict.py` `get_ll_dict`; `lltype.py`
            // `_interior_ptr._expose` of a Ptr field is that pointer).
            if let (Some(bk), Some(root)) = (bookkeeper, class_root.as_deref())
                && let Some(inner) = bk.transparent_inner_field(root)
                && inner != root
            {
                cells.push(bk.project_struct_field_type(root));
                continue;
            }
            // Rust `char` is a Unicode scalar (`SomeUnicodeCodePoint`,
            // `rstr.py` UniChar). `getkind` of that repr is still `'int'`.
            if class_root.as_deref().map(majit_ir::descr::class_root_leaf) == Some("char") {
                cells.push(crate::annotator::model::SomeValue::UnicodeCodePoint(
                    crate::annotator::model::SomeUnicodeCodePoint::new(false),
                ));
                continue;
            }
            // Window pair data is Unsigned (`getcalldescr` Int-kind) named
            // `CCHARP`. `valuetype_to_someshell` would seed `SomeInteger`
            // (`r_uint`); seed `SomePtr(CCHARP)` so a `direct_ptradd`
            // result (`ann_direct_ptradd` returns `s_p`) unions.
            if class_root.as_deref().map(majit_ir::descr::class_root_leaf) == Some("CCHARP") {
                cells.push(lltype_to_annotation(
                    crate::translator::rtyper::lltypesystem::rffi::CCHARP.clone(),
                ));
                continue;
            }
            // One-level `*mut bool` / `&mut bool` / `*mut GCREF` is
            // `rffi.CArrayPtr(T)` (`fn_ptr_cell_pointer_lltype`). Before
            // `undeclared_raw_ptr_nullable_annotation`, which would
            // claim a `*mut ` spelling, and before the GCREF-word seed
            // (`is_gcref_type_spelling` peels prefixes).
            if let Some(root) = class_root.as_deref()
                && let Some(llty) = crate::annotator::bookkeeper::fn_ptr_cell_pointer_lltype(root)
            {
                cells.push(lltype_to_annotation(llty));
                continue;
            }
            // A list-typed param (`Vec<T>`, `&[T]`, Charon `Slice<T>`) is
            // the annotator's list model regardless of the Input's
            // register bank: a one-word item slice can arrive as `Int`
            // (fat-pointer address) and still needs `SomeList` so
            // `args.len()` is `len` of a list, not `getattr("__len__")`
            // on a classdef-less `SomeInstance`.
            if let (Some(bk), Some(root)) = (bookkeeper, class_root.as_deref())
                && majit_ir::descr::is_list_container_spelling(root)
            {
                cells.push(bk.project_struct_field_type(root));
                continue;
            }
            if class_root
                .as_deref()
                .is_some_and(crate::front::mir::is_raw_ptr_to_str_family_spelling)
            {
                cells.push(
                    crate::annotator::bookkeeper::Bookkeeper::nullable_raw_ptr_annotation(
                        crate::annotator::model::s_str0(),
                    ),
                );
                continue;
            }
            // `*mut T` / `*const T` onto a harvested owner is a raw
            // pointer (`llannotation.py` `lltype_to_annotation` of
            // `lltype.Ptr`). A two-field declared-Gc `{integer, [T; 0]}`
            // wrapper is `GcArray` (`rptr.py` `PtrRepr.rtype_len`,
            // `rlist.py` `ll_length`) even when ArrayLen never installed
            // a Struct row. gckind follows `lltype.py`
            // `Struct._first_struct`. A peeled `pyobject::PyObject`
            // Input is a non-null instance.
            if let (Some(bk), Some(root)) = (bookkeeper, class_root.as_deref())
                && bk.raw_ptr_declared_owner_pointee(root).is_some()
            {
                cells.push(bk.project_struct_field_type(root));
                continue;
            }
            // A raw pointer whose pointee has no harvested layout is
            // still nullable. `llannotation.py` `lltype_to_annotation`
            // of `lltype.Ptr(lltype.OpaqueType(T))` (`rffi.py`
            // `COpaquePtr`) is `SomePtr`. Seeding that SomePtr here
            // mismatches the frontend Ref bank (`history.getkind` of a
            // raw Opaque is `'int'`) and cannot union with `s_None`
            // (`lltype.py` `SomePtr.can_be_none` is False), so
            // `is_(p, None)` and a None-arm return fail convert. Field
            // projection of the same undeclared spelling is the
            // classdef-less `SomeInstance(can_be_None=True)` intern
            // (`project_struct_field_type` Impossible pointee). Seed
            // that shell so `unaryop.py` `SomeInstance.bool_behavior`
            // and `binaryop.py` `is__default` stay non-constant.
            if let Some(root) = class_root.as_deref() {
                let s = match bookkeeper {
                    Some(bk) => bk.undeclared_raw_ptr_nullable_annotation(root),
                    None => {
                        crate::annotator::bookkeeper::undeclared_raw_ptr_nullable_annotation(root)
                    }
                };
                if let Some(s) = s {
                    cells.push(s);
                    continue;
                }
            }
            if class_root.as_deref().is_some_and(|root| match bookkeeper {
                Some(bk) => bk.is_niche_option_gc_payload_spelling(root),
                // No Bookkeeper: string-family still noneifies; GC
                // instance-ness is the pointee's layout, never the name.
                None => crate::front::mir::is_niche_option_gc_payload_spelling(root, None),
            }) {
                let root = class_root.as_deref().unwrap();
                cells.push(
                    crate::annotator::bookkeeper::Bookkeeper::niche_option_gc_payload_annotation(
                        bookkeeper, root,
                    ),
                );
                continue;
            }
            if matches!(ty, crate::model::ValueType::Ref(_)) {
                // Rust's `gc_roots::pin_root(PyObjectRef)` parameter is the
                // source spelling of RPython GC-transformer's opaque root
                // slot.  The front peels the `GCREF` alias to the pointee
                // (`header::GCREFOpaque`).  `llmemory.py` `GCREF` is
                // `lltype.Ptr(lltype.GcOpaqueType('GCREF'))`;
                // `llannotation.py` `lltype_to_annotation` of that Ptr is
                // `SomePtr`.  Seed that, not a ClassDef instance, so
                // StringRepr / InstanceRepr livevars meet only after
                // `cast_opaque_ptr`.
                if class_root.as_deref().is_some_and(|root| {
                    crate::annotator::bookkeeper::is_gcref_type_spelling(root)
                        || crate::annotator::bookkeeper::is_gcref_type_spelling(
                            majit_ir::descr::class_root_leaf(root),
                        )
                }) {
                    cells.push(crate::annotator::bookkeeper::gcref_ptr_annotation());
                    continue;
                }
                // A tuple param carries its `Tuple<A,B>` shape; its `.N`
                // reads are `getitem`s on the RPython tuple (`rtuple.py`),
                // so seed the `SomeTuple`, not the shape's nominal classdef.
                if let (Some(bk), Some(root)) = (bookkeeper, class_root.as_deref())
                    && majit_ir::descr::is_shaped_tuple_name(root)
                {
                    cells.push(bk.project_shaped_tuple(root));
                    continue;
                }
                // String-typed params are string values, not class
                // instances: `String` and `str` both map to the byte
                // string type (`s_str0` = `SomeString(no_nul=True)`,
                // matching `project_struct_field_type`).  String literals
                // lower through `__str_const` to `ConstValue::ByteStr`
                // (flowspace_adapter, stamped `Ptr(STR)`/`StringRepr`),
                // so a literal flowing into a `&str`/`String` param must
                // meet the same byte `SomeString` — seeding `s_unicode0`
                // here instead raised `str ∪ unicode` at `mergeinputargs`.
                // The foreign `alloc::string::String` TypeDecl also
                // registers struct-field rows, so the registry path below
                // would otherwise seed a `SomeInstance(String)` shell whose
                // field writes poison classdef attr cells with
                // instance-annotated strings.
                // `BytesBlock` is the low-level owner of Python bytes'
                // RPython-shaped `STR` storage. The MIR front folds
                // `bytes_block_chars`'s exact `(chars, length)` raw-slice
                // view back to this header, so seed the header with the same
                // `SomeString` cell that `project_struct_field_type` assigns it.
                if class_root.as_deref().is_some_and(|root| {
                    crate::annotator::bookkeeper::struct_root_is_string_family(root)
                        || crate::front::mir::is_cow_str_family_class_root(root)
                }) {
                    cells.push(crate::annotator::model::s_str0());
                    continue;
                }
                if let (Some(root), Some(bk)) = (class_root.as_ref(), bookkeeper) {
                    // A `MutRef<T>` cell is a synthetic one-field class.
                    // Seed it before `exception_class_base`:
                    // `exception_class_enum_path_matches` takes
                    // `strip_crate_prefix("MutRef<error::PyError>")` as
                    // `"PyError"` and would seed the payload. getattr of
                    // `.value` then lands on the handle
                    // (`alias_exception_carrier_handle`).
                    // `Option<MutRef<T>>` is the nullable formal of
                    // `Option<&mut T>` (`SomeInstance.__init__(can_be_None)`,
                    // `model.py`).
                    let mutref_seed =
                        if majit_ir::descr::strip_instantiation_suffix(root) == "MutRef" {
                            Some((root.as_str(), false))
                        } else if let Some(inner) = majit_ir::descr::option_payload_spelling(root) {
                            (majit_ir::descr::strip_instantiation_suffix(inner) == "MutRef")
                                .then_some((inner, true))
                        } else {
                            None
                        };
                    if let Some((cell, can_be_none)) = mutref_seed {
                        let cd = bk.getuniqueclassdef_for_struct_root(cell).map_err(|e| {
                            TyperError::message(format!(
                                "derive_subject_inputcells: startblock.inputargs[{idx}] \
                                 ({var:?}) `Ref` receiver root {root:?} failed struct-root \
                                 ClassDef registration: {e:?}"
                            ))
                        })?;
                        cells.push(crate::annotator::model::SomeValue::Instance(
                            crate::annotator::model::SomeInstance::new(
                                Some(cd),
                                can_be_none,
                                std::collections::BTreeMap::new(),
                            ),
                        ));
                        continue;
                    }
                    // A marked enum parameter is the minted base class.
                    // `getuniqueclassdef_for_struct_root` canonicalises the
                    // leaf through `struct_origins` and would miss the
                    // literal intern key.
                    if let Some(classdef) =
                        bk.exception_class_base(root.as_str()).or_else(|| match ty {
                            crate::model::ValueType::Ref(Some(payload)) => {
                                bk.exception_class_base(payload)
                            }
                            _ => None,
                        })
                    {
                        cells.push(crate::annotator::model::SomeValue::Instance(
                            crate::annotator::model::SomeInstance::new(
                                Some(classdef),
                                false,
                                std::collections::BTreeMap::new(),
                            ),
                        ));
                        continue;
                    }
                    // A registered receiver-driven dispatch family (issue
                    // #346): a `dyn Trait` receiver whose bound-trait
                    // `class_root` names a family opted in through
                    // `register_trait_families` seeds the family base
                    // `ClassDef`.  Its impl subclasses carry the methods
                    // (attrfamily merge), so a method getattr on the
                    // receiver resolves the impl `MethodDesc` family
                    // instead of blocking on the classdef-less shell.
                    // Checked before the unique-impl substitution below —
                    // a multi-impl family has no unique impl to fold to.
                    let family_base = bk.trait_family_bases.borrow().get(root.as_str()).cloned();
                    if let Some(base_host) = family_base {
                        let cd = bk.getuniqueclassdef(&base_host).map_err(|e| {
                            TyperError::message(format!(
                                "derive_subject_inputcells: startblock.inputargs[{idx}] \
                                 ({var:?}) trait-family base for {root:?} failed \
                                 ClassDef registration: {e:?}"
                            ))
                        })?;
                        cells.push(crate::annotator::model::SomeValue::Instance(
                            crate::annotator::model::SomeInstance::new(
                                Some(cd),
                                false,
                                std::collections::BTreeMap::new(),
                            ),
                        ));
                        continue;
                    }
                    // A generic param (`&T` where `T: Trait`, incl. a
                    // trait default body's `&Self`) carries the bound
                    // trait's qualified path as `class_root`
                    // (`tyref_generic_trait_bound_root`).  When the
                    // analyzed world has exactly one concrete impl of
                    // that trait, the receiver's only possible shape is
                    // that impl type — substitute its struct root and
                    // seed below as if the param were typed concretely.
                    let root = bk
                        .trait_unique_impls
                        .borrow()
                        .get(root)
                        .cloned()
                        .unwrap_or_else(|| root.clone());
                    // A `GcStruct._arrayfld` block (`lltype.py`) is
                    // `SomePtr(GcArray)` or `FixedSizeListRepr`
                    // (`SomeList`), not the wrapping ClassDef.
                    // `split_struct_template_rows_known` is exact-key
                    // (plus Entry / foreign-body templates). A leaf
                    // class_root or a suffixed `GcEntries<K,V>` still
                    // has `_arrayfld` rows via `field_rows`; seed that
                    // projection even when `known` is false so `len`
                    // is `getarraysize` / `SomeList.len`, not
                    // `getattr("__len__")` on `SomeInstance`
                    // (`unaryop.py` `len_SomeInstance`).
                    let projected = bk.project_struct_field_type(&root);
                    if matches!(
                        projected,
                        crate::annotator::model::SomeValue::Ptr(_)
                            | crate::annotator::model::SomeValue::List(_)
                    ) {
                        cells.push(projected);
                        continue;
                    }
                    // Instantiated `ArcInner<T>` / thin `Arc<T>` intern as
                    // `SomePtr` above. The unsuffixed template has no `T`
                    // (`Impossible`); do not mint a ClassDef for getattr.
                    if crate::front::mir::is_refcount_header_or_thin_handle_path(&root) {
                        cells.push(projected);
                        continue;
                    }
                    // `lookup_fields` drops a `<…>` suffix and reads the
                    // harvested template rows. A `RangeInclusive<i64>`
                    // receiver is that instantiation's class
                    // (`bookkeeper.py` `getuniqueclassdef`); exact-key
                    // `fields.contains_key` misses every split struct
                    // whose harvest registered only the unsuffixed decl.
                    // `instantiate_field_spelling` then fills `??TypeVar`.
                    // Template-row fallback is the same split-struct set
                    // as `struct_instantiation_suffix` (Entry, plus a
                    // generic struct in a harvested foreign-body crate).
                    // A broad `field_rows` knownness seeds every suffixed
                    // closure / Option and union-fails their `call_once`.
                    // Bare red-type names (`PyFrame`) miss the registry when the
                    // leaf alias was withdrawn; `registered_struct_root_key`
                    // recovers the qualified key `getuniqueclassdef_for_struct_root`
                    // already projects (`redirect_withdrawn_struct_leaf`).
                    let interned = bk.classdef_for_known_struct_root(&root);
                    // A generic core enum method receives the declaration
                    // class object so `ClassRepr.getclsfield` can read its
                    // discriminant. The frontend resolved that declaration
                    // from Charon's TypeDecl; preserve the harvested identity
                    // here instead of deciding from the displayed path.
                    if interned.is_none()
                        && let Some(cd) = bk.getuniqueclassdef_for_core_enum_decl_receiver(&root)
                    {
                        cells.push(crate::annotator::model::SomeValue::Instance(
                            crate::annotator::model::SomeInstance::new(
                                Some(cd),
                                false,
                                std::collections::BTreeMap::new(),
                            ),
                        ));
                        continue;
                    }
                    let known = interned.is_some()
                        || bk
                            .struct_fields
                            .borrow()
                            .as_ref()
                            .is_some_and(|reg| split_struct_template_rows_known(reg, &root))
                        // A graph that getattr/setattr's this owner FORCE's those
                        // attrs (`SomeInstance.getattr`). Template rows are the
                        // harvest; a standalone CodeWriter still has the FieldRead
                        // owner on the op.
                        || graph_accesses_struct_fields(legacy, &root);
                    let resolved_root = if known {
                        Some(root)
                    } else {
                        bk.registered_struct_root_key(&root)
                    };
                    if let Some(root) = resolved_root.as_deref() {
                        // A declared-Gc MiniMark container is `Ptr` of that
                        // layout (`rptr.py` `PtrRepr`), the same producer
                        // `lltype_for_named_ref` uses. After `_arrayfld`
                        // so a declared-Gc `TypedItemsBlock` stays
                        // `SomePtr(GcArray)` (`rlist.py` `ll_fixed_items`).
                        // Layout-Gc without `note_declared_gc_name` still
                        // seeds `Ptr(GcStruct)` when the tail is varsize.
                        if let Some(cell) = bk.gc_struct_ptr_annotation(root) {
                            cells.push(cell);
                            continue;
                        }
                        // A `&CStruct` is the address of that struct
                        // (`rffi.py` `CStruct` / `Ptr` of a raw `Struct`,
                        // `history.getkind`). FieldRead of the same owner
                        // already seeds SomePtr (`project_struct_field_type`).
                        // A Rust-repr aggregate is `rclass.py`
                        // `getinstancerepr` (SomeInstance).
                        if let Some(cell) = bk.raw_struct_ptr_annotation(root) {
                            cells.push(cell);
                            continue;
                        }
                        // `RootScope` is the save_point int word. SomeInstance
                        // here stamped GcRef onto `&self` while FUNC.ARGS of
                        // `pin_roots` is Int (`history.py` `getkind` of a raw
                        // `Ptr` / `llmemory.Address`).
                        if crate::front::mir::is_root_scope_class_root(root) {
                            cells.push(crate::annotator::model::s_int());
                            continue;
                        }
                        let cd = match interned {
                            Some(cd) => cd,
                            None if crate::annotator::bookkeeper::struct_root_is_string_family(
                                root,
                            ) =>
                            {
                                cells.push(crate::annotator::model::s_str0());
                                continue;
                            }
                            None => bk.getuniqueclassdef_for_struct_root(root).map_err(|e| {
                                TyperError::message(format!(
                                    "derive_subject_inputcells: startblock.inputargs[{idx}] \
                                     ({var:?}) `Ref` receiver root {root:?} failed struct-root \
                                     ClassDef registration: {e:?}"
                                ))
                            })?,
                        };
                        cells.push(crate::annotator::model::SomeValue::Instance(
                            crate::annotator::model::SomeInstance::new(
                                Some(cd),
                                false,
                                std::collections::BTreeMap::new(),
                            ),
                        ));
                        continue;
                    }
                }
            }
            if crate::translator::rtyper::cutover::rtyper_verbose_enabled()
                && matches!(ty, crate::model::ValueType::Ref(_))
            {
                let payload = match ty {
                    crate::model::ValueType::Ref(p) => p.as_deref(),
                    _ => None,
                };
                let canon = class_root
                    .as_deref()
                    .map(majit_ir::descr::canonical_struct_name);
                let (raw_known, canon_known) = match (bookkeeper, class_root.as_deref()) {
                    (Some(bk), Some(root)) => {
                        let guard = bk.struct_fields.borrow();
                        let raw_known = guard
                            .as_ref()
                            .is_some_and(|reg| split_struct_template_rows_known(reg, root));
                        let canon_known = canon.as_ref().is_some_and(|c| {
                            guard
                                .as_ref()
                                .is_some_and(|reg| split_struct_template_rows_known(reg, c))
                        });
                        (raw_known, canon_known)
                    }
                    _ => (false, false),
                };
                crate::codewriter::annotation_state::record_classdef_less_input(
                    &legacy.name,
                    &var.name_prefix(),
                    payload,
                    class_root.as_deref(),
                    canon.as_deref(),
                    raw_known,
                    canon_known,
                    bookkeeper.is_some(),
                );
            }
            // An `Int` input whose `class_root` names a storage-raw owner
            // is the address of that struct (`Ptr` of a raw `Struct`,
            // `history.getkind`). Seed `SomePtr`. Flavor-raw pointers stay
            // `Ref` at the front and take the `Ref` arm above
            // (`rclass.py getgcflavor`). Fieldless enums are also `Int`
            // and carry a class root; the storage-raw predicate does not
            // match, so they stay the integer shell. An `_arrayfld`
            // block that arrived as Int still seeds Ptr/List.
            if matches!(ty, crate::model::ValueType::Int)
                && let Some(root) = class_root.as_deref()
                && let Some(bk) = bookkeeper
            {
                let projected = bk.project_struct_field_type(root);
                if matches!(
                    projected,
                    crate::annotator::model::SomeValue::Ptr(_)
                        | crate::annotator::model::SomeValue::List(_)
                ) {
                    cells.push(projected);
                    continue;
                }
                if let Some(cell) = bk.raw_struct_ptr_annotation(root) {
                    cells.push(cell);
                    continue;
                }
                if crate::front::mir::is_root_scope_class_root(root) {
                    cells.push(crate::annotator::model::s_int());
                    continue;
                }
            }
            cells.push(shell);
            continue;
        }
        // 2. Explicit SomeValue fallback published onto `var.annotation`.
        // Production front graphs always took the Input arm above; only
        // hand-built fixtures without Input ops rely on this path.
        if let Some(rc) = var.annotation.borrow().as_ref() {
            cells.push((**rc).clone());
            continue;
        }
        // No further fallback: every typed parameter emits the Input
        // op alongside the inputargs registration; reaching here implies
        // the inputarg has neither a published `Variable.annotation`
        // shell nor a startblock Input op.
        return Err(TyperError::message(format!(
            "derive_subject_inputcells: startblock.inputargs[{idx}] \
             ({var:?}) has no matching `OpKind::Input {{ ty }}` op at \
             the startblock and no `Variable.annotation` shell — \
             front-end producer divergence (every typed parameter emits \
             the Input op alongside the inputargs registration; see \
             `front::mir`)"
        )));
    }
    // `annrpython.py bindinputargs` binds each actual's annotation onto
    // the matching startblock formal; `mergeinputargs` / `unionof`
    // intersects flags on later callers. `specialize.py default_specialize`
    // uses one `(AccessDirect, key)` graph when any argument is flagged,
    // but the per-formal flags stay those of each actual.
    // `FunctionGraph.access_directly_inputs` / `fresh_virtualizable_inputs`
    // are that converged set — including on the regular split portal
    // (`warmspot.py _portal_args_s`). Seed those formals only; the
    // reconstructed Input-op cells start with empty flags.
    let ad_ids = legacy.access_directly_inputs.as_deref().unwrap_or(&[]);
    let fresh_ids = legacy.fresh_virtualizable_inputs.as_deref().unwrap_or(&[]);
    if !ad_ids.is_empty() || !fresh_ids.is_empty() {
        for (idx, var) in startblock.inputargs.iter().enumerate() {
            let id = var.id();
            let fresh = fresh_ids.contains(&id);
            if fresh || ad_ids.contains(&id) {
                crate::annotator::builtin::stamp_bound_virtualizable_flags(&mut cells[idx], fresh);
                // `annrpython.py bindinputargs` writes the actual's
                // `SomeInstance` onto this formal. `seed_variable` already
                // copied the empty slot onto the flowspace twin; this is the
                // legacy Variable `VableFlags::from_annotation` reads.
                if let crate::annotator::model::SomeValue::Instance(inst) = &cells[idx]
                    && inst.classdef.is_some()
                {
                    *var.annotation.borrow_mut() = Some(std::rc::Rc::new(cells[idx].clone()));
                }
            }
        }
    }
    Ok(cells)
}

/// True when this graph getattr/setattr's `root`. Those ops FORCE the
/// attr onto the classdef (`SomeInstance.getattr`); intern the class
/// even when harvest has not yet published template rows.
fn graph_accesses_struct_fields(legacy: &FunctionGraph, root: &str) -> bool {
    for block in &legacy.blocks {
        for op in &block.operations {
            let owner = match &op.kind {
                OpKind::FieldRead { field, .. } | OpKind::FieldWrite { field, .. } => {
                    field.owner_root.as_deref()
                }
                _ => None,
            };
            if owner == Some(root) {
                return true;
            }
        }
    }
    false
}

/// Exact registry key, or template rows of a split struct whose harvest
/// registered only the unsuffixed decl (the same set as
/// `struct_root_rows_known` / `struct_instantiation_suffix`).
fn split_struct_template_rows_known(reg: &crate::front::StructFieldRegistry, root: &str) -> bool {
    // A generic enum instantiation whose arguments are type parameters
    // (`option::Option<v0>`) is the template declaration
    // (`bookkeeper.py` `getuniqueclassdef`). Concrete suffixed Option
    // stays out: seeding every Option instantiation as SomeInstance
    // union-fails closure `call_once`.
    if enum_type_parameter_instantiation(reg, root) {
        return true;
    }
    reg.struct_root_rows_known(root)
}

/// True when `root` is `Enum<template><type-param, …>` of a harvested
/// discriminant-only enum. Charon FunDecl parameters are `v0`/`v1`;
/// field rows spell `??TypeVar` / `??TypeVar#N`.
fn enum_type_parameter_instantiation(reg: &crate::front::StructFieldRegistry, root: &str) -> bool {
    if !instantiation_args_are_type_parameters(root) {
        return false;
    }
    let stripped = majit_ir::descr::strip_generic_args(root);
    reg.is_enum_base(stripped.as_ref())
        || reg.is_enum_base(&majit_ir::descr::canonical_struct_name(stripped.as_ref()))
        || reg.enum_base_registry_key(stripped.as_ref()).is_some()
}

fn instantiation_args_are_type_parameters(root: &str) -> bool {
    let Some(span) = majit_ir::descr::generic_args_span(root) else {
        return false;
    };
    let inner = span.trim_start_matches('<').trim_end_matches('>');
    if inner.is_empty() {
        return false;
    }
    crate::front::mir::split_top_level_type_args(inner)
        .into_iter()
        .all(type_arg_is_parameter)
}

fn type_arg_is_parameter(arg: &str) -> bool {
    let t = arg.trim();
    if t == "??TypeVar" || t == "??scalar" || t.starts_with("??TypeVar#") {
        return true;
    }
    let Some(rest) = t.strip_prefix('v') else {
        return false;
    };
    !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit())
}

/// `remove_dead_blocks` (`translator/simplify.py`) — the set of blocks
/// reachable from `startblock` by following `Block.exits`.  The rtyper
/// only annotates reachable blocks, so the flowspace adapter must drop
/// everything else.  The monotonic front-end leaves model-unreachable
/// `on_unwind` cleanup blocks in the graph: `lower_call` / `Drop` /
/// `Assert` forward past the Rust panic-table unwind edge
/// (`front::mir`), and the orphan cleanup block is closed by `set_raise`
/// (`model.rs::set_raise`).  `remove_dead_blocks` drops it before rtyping,
/// exactly as RPython annotates only the startblock-reachable closure;
/// without this prune the orphan block would be rtyped even though it can
/// never execute.  The `Block.dead`
/// flag covers only the framestate path's explicit marking
/// (`mir.rs::lower_framestate`); startblock reachability is the general
/// case the `dead` skip sites below also honour.
/// `__strlen` on a `Wtf8`/`Str` cast reads the wrapper. `W_UnicodeObject._utf8`
/// is the rstr (`unicodeobject.py`); the length is `len` of that one
/// string-typed field. A layout with any other count of string fields
/// declines — `ll_strlen` on the wrapper reads `PyObject.w_class`.
///
/// A block inputarg is that cast when every predecessor `Link` resolves to
/// the same Wtf8 source. `Ok(None)` when this call is not that cast, so a
/// real string receiver still lowers as `len`.
fn rewrite_wtf8_view_strlen(
    legacy: &FunctionGraph,
    op: &SpaceOperation,
    value_map: &HashMap<Variable, Hlvalue>,
    call_registry: &crate::translator::rtyper::call_registry::CallRegistry,
) -> Result<Option<Vec<FlowspaceOp>>, TyperError> {
    let Some(view) = strlen_call_arg(&op.kind) else {
        return Ok(None);
    };
    let reachable = reachable_block_ids(legacy);
    let obj = match resolve_strlen_view(legacy, view, 0, &mut Vec::new(), &reachable)? {
        StrlenView::Cast(obj) => obj,
        StrlenView::NotCast | StrlenView::Cycle => return Ok(None),
    };
    let Some(class_name) =
        op_defining(legacy, &obj).and_then(|producer| input_class_name(&producer.kind))
    else {
        return Err(TyperError::message(
            "__strlen on a Wtf8 view: receiver class unresolved \
             (wtf8-strlen-unknown-receiver)",
        ));
    };
    let field_name = unique_string_field(call_registry, class_name).map_err(|why| {
        TyperError::message(format!(
            "__strlen on a Wtf8 view of {class_name} has no unique string field ({why})"
        ))
    })?;
    let receiver = lookup_operand(value_map, &obj, op, "strlen receiver")?;
    let field = Hlvalue::Variable(Variable::new());
    let result = resolve_result_hlvalue(op, value_map)?;
    Ok(Some(vec![
        FlowspaceOp::new(
            "getattr",
            vec![
                receiver,
                Hlvalue::Constant(Constant::new(ConstValue::byte_str(field_name))),
            ],
            field.clone(),
        ),
        FlowspaceOp::new("len", vec![field], result),
    ]))
}

fn strlen_call_arg(kind: &OpKind) -> Option<&Variable> {
    let OpKind::Call {
        target: crate::model::CallTarget::FunctionPath { segments, .. },
        args,
        ..
    } = kind
    else {
        return None;
    };
    if segments.as_slice() != ["__strlen"] || args.len() != 1 {
        return None;
    }
    args.first().and_then(LinkArg::as_variable)
}

enum StrlenView {
    Cast(Variable),
    NotCast,
    /// Re-entered phi. It adds no producer of its own.
    Cycle,
}

fn strlen_unresolved() -> TyperError {
    TyperError::message(
        "__strlen on a Wtf8 view: receiver class unresolved \
         (wtf8-strlen-unknown-receiver)",
    )
}

/// Operation result, or the one Wtf8 cast every predecessor link carries.
/// A phi that is not a Wtf8 cast stays `NotCast` so a real string `len`
/// still lowers. A cast that does not unify across incoming edges declines.
fn resolve_strlen_view(
    legacy: &FunctionGraph,
    var: &Variable,
    depth: usize,
    stack: &mut Vec<Variable>,
    reachable: &std::collections::HashSet<BlockId>,
) -> Result<StrlenView, TyperError> {
    if depth > 32 {
        return Err(strlen_unresolved());
    }
    if stack.iter().any(|seen| seen == var) {
        return Ok(StrlenView::Cycle);
    }
    if let Some(op) = op_defining(legacy, var) {
        return Ok(match wtf8_str_cast_source(&op.kind) {
            Some(obj) => StrlenView::Cast(obj.clone()),
            None => StrlenView::NotCast,
        });
    }
    let mut incoming: Vec<crate::model::LinkArg> = Vec::new();
    let mut saw_input = false;
    for block in &legacy.blocks {
        // `function_graph_to_flowspace_inner` drops the same blocks:
        // `dead` or not in `reachable_block_ids`. A dead predecessor
        // must not feed the phi.
        if block.dead || !reachable.contains(&block.id) {
            continue;
        }
        let Some(idx) = block.inputargs.iter().position(|input| input == var) else {
            continue;
        };
        saw_input = true;
        for pred in &legacy.blocks {
            if pred.dead || !reachable.contains(&pred.id) {
                continue;
            }
            for link in &pred.exits {
                if link.target != block.id {
                    continue;
                }
                match link.args.get(idx) {
                    Some(arg) => incoming.push(arg.clone()),
                    None => return Err(strlen_unresolved()),
                }
            }
        }
    }
    if !saw_input || incoming.is_empty() {
        return Ok(StrlenView::NotCast);
    }
    stack.push(var.clone());
    let mut cast_src: Option<Variable> = None;
    let mut saw_not = false;
    for arg in &incoming {
        let view = match arg {
            crate::model::LinkArg::Value(value) => {
                resolve_strlen_view(legacy, value, depth + 1, stack, reachable)?
            }
            crate::model::LinkArg::Const(_) => StrlenView::NotCast,
        };
        match view {
            StrlenView::Cast(obj) => {
                if saw_not {
                    return Err(strlen_unresolved());
                }
                if let Some(prev) = &cast_src {
                    if prev != &obj {
                        return Err(strlen_unresolved());
                    }
                } else {
                    cast_src = Some(obj);
                }
            }
            StrlenView::NotCast => {
                if cast_src.is_some() {
                    return Err(strlen_unresolved());
                }
                saw_not = true;
            }
            StrlenView::Cycle => {}
        }
    }
    stack.pop();
    if let Some(obj) = cast_src {
        Ok(StrlenView::Cast(obj))
    } else {
        Ok(StrlenView::NotCast)
    }
}

fn op_defining<'a>(legacy: &'a FunctionGraph, var: &Variable) -> Option<&'a SpaceOperation> {
    legacy.blocks.iter().find_map(|block| {
        block
            .operations
            .iter()
            .find(|op| op.result.as_ref() == Some(var))
    })
}

fn wtf8_str_cast_source(kind: &OpKind) -> Option<&Variable> {
    // Crate-root `class_identity_spelling` of `rustpython_wtf8::Wtf8`.
    if crate::model::cast_instance_root(kind) != Some("Wtf8") {
        return None;
    }
    let OpKind::Call {
        result_ty, args, ..
    } = kind
    else {
        return None;
    };
    if *result_ty != crate::model::ValueType::Str {
        return None;
    }
    args.first().and_then(LinkArg::as_variable)
}

fn input_class_name(kind: &OpKind) -> Option<&str> {
    let OpKind::Input { class_root, ty, .. } = kind else {
        return None;
    };
    if let Some(name) = class_root.as_deref().filter(|name| !name.is_empty()) {
        return Some(name);
    }
    match ty {
        crate::model::ValueType::Ref(Some(name)) => Some(name.as_str()),
        _ => None,
    }
}

/// Declared layout spelling of `field`, after the same exact-key /
/// `??TypeVar#N` substitution [`Bookkeeper::project_struct_rows`] applies
/// before [`Bookkeeper::project_struct_field_type`].
fn projected_owner_field_spelling(
    call_registry: &crate::translator::rtyper::call_registry::CallRegistry,
    field: &crate::model::FieldDescriptor,
) -> Option<String> {
    let owner = field.owner_root.as_deref()?;
    let borrowed = call_registry.bookkeeper().struct_fields.borrow();
    crate::annotator::bookkeeper::projected_field_layout_spelling(
        borrowed.as_ref()?,
        owner,
        &field.name,
    )
}

/// Field type spelling is a fat-dyn field value (`spelling_is_dyn_fat_field`):
/// `&dyn Trait` / `Box<dyn Trait>` and a raw `*const dyn Trait` /
/// `*mut dyn Trait`. Looked up on the owner through the projected layout
/// spelling — the type of the field, not its name.
fn field_spelling_is_dyn_fat(
    call_registry: &crate::translator::rtyper::call_registry::CallRegistry,
    field: &crate::model::FieldDescriptor,
) -> bool {
    let Some(ty) = projected_owner_field_spelling(call_registry, field) else {
        return false;
    };
    crate::fat_ptr_layout::spelling_is_dyn_fat_field(&ty)
        || majit_ir::descr::is_shared_u8_slice_spelling(&ty)
        || majit_ir::descr::is_option_of_u8_window_spelling(&ty)
}

/// A `Box<[T]>` field of an `_alloc_flavor_ = "raw"` owner: the bookkeeper
/// annotates it as the raw two-word pair
/// (`bookkeeper::raw_owner_boxed_slice_annotation`), so its FatData /
/// FatLen words are `getitem` of that pair, as for a fat `&dyn` field,
/// not `getattr` / `len(getattr)` of a list.
fn field_is_raw_owner_boxed_slice(
    call_registry: &crate::translator::rtyper::call_registry::CallRegistry,
    field: &crate::model::FieldDescriptor,
) -> bool {
    let Some(owner) = field.owner_root.as_deref() else {
        return false;
    };
    if !call_registry.bookkeeper().is_raw_alloc_flavor(owner) {
        return false;
    }
    projected_owner_field_spelling(call_registry, field).is_some_and(|ty| {
        crate::annotator::bookkeeper::raw_owner_boxed_slice_annotation(&ty).is_some()
    })
}

/// Index of the metadata (`true`) or data (`false`) word in
/// `two_word_fat_struct` / `dyn_fat_field_annotation`.
fn fat_dyn_word_index(metadata: bool) -> i64 {
    crate::fat_ptr_layout::probe().word_index(metadata)
}

/// Index of a shaped-tuple `__pos_N` field (`rtuple.py`
/// `TupleRepr.getitem_internal`). `None` when the owner is not a
/// shaped tuple or the name is not positional.
fn shaped_tuple_item_index(field: &crate::model::FieldDescriptor) -> Option<i64> {
    if !field
        .owner_root
        .as_deref()
        .is_some_and(majit_ir::descr::is_shaped_tuple_name)
    {
        return None;
    }
    field
        .name
        .strip_prefix("__pos_")
        .and_then(|n| n.parse::<i64>().ok())
}

/// Select one field of `base_hl`: `getitem(t, N)` for a shaped-tuple
/// `__pos_N` (`rtuple.py` `rtype_getitem`), otherwise `getattr` of the
/// field name (`rclass.py` `InstanceRepr.getfield`).
fn select_owner_field_ops(
    base_hl: Hlvalue,
    field: &crate::model::FieldDescriptor,
    dest: Hlvalue,
) -> Vec<FlowspaceOp> {
    if let Some(index) = shaped_tuple_item_index(field) {
        vec![FlowspaceOp::new(
            "getitem",
            vec![
                base_hl,
                Hlvalue::Constant(Constant::new(ConstValue::Int(index))),
            ],
            dest,
        )]
    } else {
        vec![FlowspaceOp::new(
            "getattr",
            vec![
                base_hl,
                Hlvalue::Constant(Constant::new(ConstValue::byte_str(&field.name))),
            ],
            dest,
        )]
    }
}

fn unique_string_field(
    call_registry: &crate::translator::rtyper::call_registry::CallRegistry,
    class_name: &str,
) -> Result<String, &'static str> {
    let bk = call_registry.bookkeeper();
    let rows = {
        let borrowed = bk.struct_fields.borrow();
        let Some(reg) = borrowed.as_ref() else {
            return Err("no struct field layout");
        };
        let Some(rows) = layout_rows(reg, class_name) else {
            return Err("class has no registered fields");
        };
        rows.to_vec()
    };
    let mut found: Option<String> = None;
    for row in &rows {
        if !matches!(
            bk.project_struct_field_type(&row.ty),
            crate::annotator::model::SomeValue::String(_)
        ) {
            continue;
        }
        if found.is_some() {
            return Err("more than one string field");
        }
        found = Some(row.name.clone());
    }
    found.ok_or("no string field")
}

fn layout_rows<'a>(
    reg: &'a crate::front::StructFieldRegistry,
    class_name: &str,
) -> Option<&'a [crate::front::semantic::FieldRow]> {
    if class_name.is_empty() {
        return None;
    }
    if let Some(rows) = reg.fields.get(class_name) {
        return Some(rows.as_slice());
    }
    let leaf = class_name.rsplit("::").next().unwrap_or(class_name);
    let canonical = majit_ir::descr::canonical_struct_name(leaf);
    if let Some(rows) = reg.fields.get(&canonical) {
        return Some(rows.as_slice());
    }
    let mut found: Option<&[crate::front::semantic::FieldRow]> = None;
    for (key, rows) in &reg.fields {
        let suffix = key.ends_with(&format!("::{class_name}"))
            || class_name.ends_with(&format!("::{key}"))
            || key == leaf;
        if !suffix {
            continue;
        }
        if found.is_some() {
            return None;
        }
        found = Some(rows.as_slice());
    }
    found
}

fn reachable_block_ids(legacy: &FunctionGraph) -> std::collections::HashSet<BlockId> {
    // Index lookup instead of `FunctionGraph::block` (a dense
    // `blocks[id.0]` projection): final blocks reached as link targets
    // need no `Block` entry of their own (test fixtures omit them), and
    // a final block contributes no exits anyway.  Mirrors `iterblocks`'
    // `exits[::-1]` stack order.
    let by_id: HashMap<BlockId, &crate::model::Block> =
        legacy.blocks.iter().map(|b| (b.id, b)).collect();
    let mut seen = std::collections::HashSet::new();
    let mut stack = vec![legacy.startblock];
    while let Some(id) = stack.pop() {
        if seen.insert(id)
            && let Some(block) = by_id.get(&id)
        {
            stack.extend(block.exits.iter().rev().map(|e| e.target));
        }
    }
    seen
}

/// Value ids of `{vtable}` `method_*` FieldRead results that must not
/// become flowspace ops.
///
/// The annotator never sees a vtable-slot projection: a method call is
/// `getattr(instance, name)` then `simple_call` (`unaryop.py`
/// `SomeInstance.getattr`; `rclass.py` / `rpbc.py` mint the vtable read
/// during rtyping). The family-keyed `IndirectCall` arm already drops
/// `funcptr` and re-derives the method from the receiver, so a slot
/// FieldRead whose only uses are those `funcptr` operands is dead at
/// this level. Any other use (another op operand, a `Link.arg`, an
/// `exitswitch`) keeps the current FieldRead translation.
fn vtable_method_slot_reads_dropped_at_annotator(legacy: &FunctionGraph) -> HashSet<u64> {
    let mut candidates: HashSet<u64> = HashSet::new();
    for block in &legacy.blocks {
        for op in &block.operations {
            if let (Some(result), OpKind::FieldRead { field, .. }) = (op.result.as_ref(), &op.kind)
                && field.is_vtable_method_slot()
            {
                candidates.insert(result.id());
            }
        }
    }
    if candidates.is_empty() {
        return candidates;
    }
    let mut other_use: HashSet<u64> = HashSet::new();
    let mut mark = |var: &Variable| {
        let id = var.id();
        if candidates.contains(&id) {
            other_use.insert(id);
        }
    };
    for block in &legacy.blocks {
        for op in &block.operations {
            match &op.kind {
                OpKind::IndirectCall {
                    args,
                    family_key: Some(_),
                    ..
                } => {
                    for arg in args {
                        mark(arg);
                    }
                }
                kind => {
                    for var in crate::inline::op_variable_refs(kind) {
                        mark(&var);
                    }
                }
            }
        }
        match &block.exitswitch {
            Some(ExitSwitch::Value(var)) => mark(var),
            Some(ExitSwitch::Fused { args, .. }) => {
                for arg in args {
                    mark(arg);
                }
            }
            Some(ExitSwitch::LastException) | None => {}
        }
        for link in &block.exits {
            for arg in &link.args {
                if let Some(var) = arg.as_variable() {
                    mark(var);
                }
            }
            for extra in [&link.last_exception, &link.last_exc_value] {
                if let Some(var) = extra.as_ref().and_then(LinkArg::as_variable) {
                    mark(var);
                }
            }
        }
    }
    candidates.retain(|id| !other_use.contains(id));
    candidates
}

/// `RPythonTyper.specialize`'s per-graph entry: build the flowspace view of one
/// legacy graph.
///
/// Under `MAJIT_RTYPER_FRONTIER` the run resumes past every unresolvable call
/// instead of stopping at the first, so [`take_frontier_walls`] can report the
/// subject's whole call-wall set.  Resuming is census-only: the graph it builds
/// is discarded, and the error reported here is the one the gate-off run would
/// have returned, so the subject fails identically either way.
///
/// **Only call ops resume.**  A call's resolution failure is a function of the
/// callee path and the registry alone, so skipping it invents no wall; any
/// other op's failure may be a consequence of an operand the run skipped, and
/// resuming past it would manufacture walls that do not exist.  Such an op
/// still stops the run — its error is then replaced by the recorded first wall,
/// which is where the gate-off run stopped.
///
/// Measured on the `pyre-jit-trace` prepass census: the gate-off phase-A
/// failure set is reproducible (1681 subjects, twice, byte-identical), and the
/// gate moves exactly one of them — `_io::stringio::W_StringIO::default` stops
/// panicking in annotate and reaches phase B instead.  Read the ranking as
/// carrying that one-subject error bar.
pub fn function_graph_to_flowspace(
    legacy: &FunctionGraph,
    call_registry: &crate::translator::rtyper::call_registry::CallRegistry,
) -> Result<FlowspaceAdapterOutput, TyperError> {
    let _guard = frontier::enter();
    let result = function_graph_to_flowspace_inner(legacy, call_registry);
    match frontier::pending_error() {
        Some(first) => Err(first),
        None => result,
    }
}

/// Translate one legacy graph, reporting the first wall it hits.
///
/// Under [`frontier`] the run resumes past a skippable call wall, so the error
/// this returns need not be the one it stopped at —
/// [`function_graph_to_flowspace`] restores it.
///
/// One-way conversion from the legacy `crate::model::FunctionGraph`
/// into a `flowspace::FunctionGraph` whose blocks carry `Hlvalue`
/// operands and per-value `SomeValue` annotations on its `Variable`s.
///
/// Two-pass topology assembly:
///
/// 1. **Pass 1** — allocate one `flowspace::BlockRef` per legacy
///    non-final block, allocating fresh `Variable`s for each block's
///    inputargs. Assemble the `flowspace::FunctionGraph` via
///    `FunctionGraph::with_return_var`, supplying the canonical
///    returnblock inputarg so the rtyper's `getreturnvar`
///    (`rtyper.rs`) finds a real return `Variable`.
/// 2. **Pass 2** — for each non-final block, translate `operations` via
///    [`translate_op`], translate `exits` (link args + targets +
///    exitcase) via [`link_arg_to_hlvalue`] / [`exitcase_to_hlvalue`],
///    and translate `exitswitch` via the `value_map`.
///
/// Topology assembly delegates per-OpKind operation translation to
/// [`translate_op`], which means any
/// legacy graph carrying an
/// unported OpKind variant surfaces a fail-loud `TyperError` from this
/// function. Trivial graphs (only `Input` / `ConstInt` / `ConstFloat`
/// op definitions) flow through cleanly.
///
/// Addpendingblock conversion — production path no longer
/// pre-seeds `Variable.annotation` from `legacy_annotator::annotate`.
/// Once the cutover entry queues the subject's startblock onto the
/// orthodox `addpendingblock` queue
/// (`cutover.rs:specialize_legacy_graph_with_registry_returning_value_to_var`),
/// `complete_pending_blocks` drives `flowin` which writes
/// `Variable.annotation` for every reachable inputarg and op result.
/// Carrying the legacy pre-seed alongside flowin caused
/// `setbinding: new value does not contain old` panics at
/// `annrpython.rs` whenever flowin's `follow_link` computed a
/// narrower annotation (e.g., constant-tracking `SomeInteger{const,
/// nonneg}`) than legacy_annotator's wider lift.
///
/// Test fixtures that hand-roll minimal SSA graphs without
/// production-shape `OpKind::Input { ty }` ops must seed
/// `legacy.variable(vid).annotation` directly via
/// `legacy_annotator::setbinding(&var, ValueType::…)` before calling
/// this function so `seed_variable` reads the right shell.
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn function_graph_to_flowspace_inner(
    legacy: &FunctionGraph,
    // Call resolution plumbing — see [`translate_op`].
    call_registry: &crate::translator::rtyper::call_registry::CallRegistry,
) -> Result<FlowspaceAdapterOutput, TyperError> {
    let mut value_to_var: LegacyToTyped = HashMap::new();
    let mut value_to_var_candidates: LegacyToTypedCandidates = HashMap::new();
    let mut constant_hlvalues: HashMap<Variable, Hlvalue> = HashMap::new();
    let mut constant_concretetypes: HashMap<Variable, LowLevelType> = HashMap::new();

    // Skip-path Input / `null_fn` dests have no MIR `stamp_fn_ptr`.
    // Stamp the seed's repr before twins are allocated
    // (`FunctionsPBCRepr.lowleveltype` / spelled `null_fn` `NoneRepr`).
    stamp_fn_ptr_legacy_dests(legacy);

    // `{vtable}` `method_*` FieldReads that only feed a family-keyed
    // `IndirectCall.funcptr` have no annotator-level spelling.
    let dropped_vtable_method_reads = vtable_method_slot_reads_dropped_at_annotator(legacy);

    // `remove_dead_blocks` reachable set — blocks not reachable from
    // `startblock` are dropped from every pass below alongside the
    // explicit `dead` flag.  See [`reachable_block_ids`].
    let reachable = reachable_block_ids(legacy);

    for legacy_block in &legacy.blocks {
        // Dead / unreachable blocks are pruned from the flowspace
        // (`remove_dead_blocks` parity), so their const-defines are never
        // referenced — skip them here too rather than stamp concretetypes
        // onto orphan cells.
        if legacy_block.dead || !reachable.contains(&legacy_block.id) {
            continue;
        }
        for legacy_op in &legacy_block.operations {
            if let Some(hlvalue) =
                legacy_const_define_hlvalue_or_frontier(legacy_op, Some(call_registry))?
            {
                // `legacy_const_define_hlvalue` only returns `Some` for ops
                // with a result Variable, so this is always present here.
                let Some(result_var) = legacy_op.result.as_ref() else {
                    continue;
                };
                if let Hlvalue::Constant(c) = &hlvalue
                    && let Some(ct) = &c.concretetype
                {
                    let legacy_ct = if is_fn_const_define(&legacy_op.kind) {
                        // The rtyper-side carrier is a real LLPtr so
                        // direct-call resolution can materialise
                        // `getfunctionptr` from the function graph.  The
                        // legacy/codewriter side must still see the
                        // synthetic define's declared Int slot: later
                        // jtransform materialises funcptr values as
                        // `ConstFnAddr` and the assembler encodes
                        // them through the `i` argcode.
                        LowLevelType::Signed
                    } else {
                        ct.clone()
                    };
                    constant_concretetypes.insert(result_var.clone(), legacy_ct.clone());
                    // Also stamp the lltype onto the legacy graph's
                    // orphan Variable cell for this const-define
                    // result.  The rtyper consumes `Hlvalue::Constant`
                    // surfaces for const-defines and never reads the
                    // legacy Variable cell directly, so the write is
                    // additive — `RPythonTyper.specialize` won't
                    // overwrite this slot.  Downstream consumers
                    // reading `FunctionGraph::concretetype_of(&v)`
                    // (RPython parity for `getkind(v.concretetype)`)
                    // then see the const kind inline, without
                    // depending on the post-rtyper
                    // `apply_to_graph(constant_concretetypes, …)`
                    // bridge.
                    result_var.set_concretetype(Some(legacy_ct));
                }
                constant_hlvalues.insert(result_var.clone(), hlvalue);
            }
        }
    }

    // A flowspace graph contains only blocks reachable from
    // `startblock`: upstream builds graphs by abstract interpretation,
    // so an unreachable block cannot exist, and every downstream
    // consumer (checkgraph / annotator / rtyper) walks `iterblocks()`
    // — a reachability DFS (`flowspace/model.rs`, model.py).  The
    // legacy MIR graph, by contrast, keeps lowered-but-unreachable
    // blocks: every `on_unwind` edge is dropped at lowering while the
    // `UnwindResume`/`Abort` terminator still lowers via `set_raise`,
    // leaving a predecessor-less block whose orphan `[etype, evalue]`
    // Link.args are defined by no inputarg and no op result.  Convert
    // only the reachable closure — the same `reachable` set the const
    // prepass above filtered on, so a block is translated iff its
    // const-defines were seeded.  A *reachable* block with the same
    // orphan shape still fails the operand-definedness check in
    // `link_arg_to_hlvalue` — SSA-definedness is not relaxed.

    // ──────────────────────────────────────────────────────────────
    // Pass 1 — allocate fresh `flowspace::BlockRef` for every legacy
    // reachable non-final block. The legacy `returnblock` and
    // `exceptblock` are skipped here; `FunctionGraph::with_return_var`
    // allocates the canonical flowspace finals, and the block_map is
    // populated with those after graph construction.
    // ──────────────────────────────────────────────────────────────

    let mut block_map: HashMap<BlockId, BlockRef> = HashMap::new();
    let mut block_inputarg_vars: HashMap<BlockId, Vec<(Variable, Variable)>> = HashMap::new();

    for legacy_block in &legacy.blocks {
        // `dead` / unreachable blocks are removed before annotation
        // (`remove_dead_blocks` parity).  The framestate path marks
        // model-unreachable orphan `on_unwind` blocks `dead`; the
        // monotonic path leaves them unmarked but startblock-unreachable,
        // so `reachable` is what prunes them there.  Skipping Pass 1 alloc
        // keeps them out of `block_map`, which Pass 2 must mirror (it
        // indexes `block_map`).  No reachable block can target a pruned
        // block — a target is reachable by construction — so the mirror
        // stays consistent.
        if legacy_block.dead
            || !reachable.contains(&legacy_block.id)
            || legacy_block.id == legacy.returnblock
            || legacy_block.id == legacy.exceptblock
        {
            continue;
        }
        let mut local_inputs: Vec<(Variable, Variable)> =
            Vec::with_capacity(legacy_block.inputargs.len());
        let mut inputargs: Vec<Hlvalue> = Vec::with_capacity(legacy_block.inputargs.len());
        for legacy_var in legacy_block.inputargs.iter() {
            let var = seed_variable(legacy_var);
            value_to_var_candidates
                .entry(legacy_var.clone())
                .or_default()
                .push(var.clone());
            value_to_var
                .entry(legacy_var.clone())
                .or_insert_with(|| var.clone());
            local_inputs.push((legacy_var.clone(), var.clone()));
            inputargs.push(Hlvalue::Variable(var));
        }
        block_inputarg_vars.insert(legacy_block.id, local_inputs);
        block_map.insert(legacy_block.id, FlowspaceBlock::shared(inputargs));
    }

    let startblock = block_map.get(&legacy.startblock).cloned().ok_or_else(|| {
        TyperError::message(format!(
            "function_graph_to_flowspace: legacy.startblock {:?} not in legacy.blocks",
            legacy.startblock
        ))
    })?;

    // Resolve the returnblock's inputarg as a fresh final-block
    // Variable. Even when the legacy graph reuses the source slot
    // here, RPython's checkgraph treats target inputargs as definitions
    // in the target block, not as the predecessor's Variable object.
    //
    // RPython `model.py` `FunctionGraph.getreturnvar`
    // returns `self.returnblock.inputargs[0]` unconditionally — there
    // is no fallback for an empty `inputargs` list, and a malformed
    // graph raises `IndexError` at this site rather than fabricating a
    // fresh Variable.  Pyre's `model::FunctionGraph::with_return_var`
    // builds the returnblock with `inputargs:
    // vec![return_value]` by invariant, so the lookup is guaranteed to
    // succeed; surface the violation as a `TyperError` instead of
    // silently producing a `Variable::new()` placeholder.
    let return_var = legacy
        .blocks
        .iter()
        .find(|b| b.id == legacy.returnblock)
        .and_then(|b| {
            let legacy_var = b.inputargs.first()?;
            Some(legacy_var.clone())
        })
        .map(|legacy_var| {
            let var = seed_variable(&legacy_var);
            value_to_var_candidates
                .entry(legacy_var.clone())
                .or_default()
                .push(var.clone());
            value_to_var
                .entry(legacy_var)
                .or_insert_with(|| var.clone());
            Hlvalue::Variable(var)
        })
        .ok_or_else(|| {
            TyperError::message(format!(
                "function_graph_to_flowspace: legacy graph {:?} has no \
                 returnblock {:?} with at least one inputarg — \
                 `model::FunctionGraph::with_return_var` \
                 builds the returnblock with `inputargs: vec![return_value]` \
                 by invariant; matches RPython `model.py` `getreturnvar` \
                 which indexes `returnblock.inputargs[0]` \
                 without a fallback",
                legacy.name, legacy.returnblock,
            ))
        })?;

    let graph = FlowspaceGraph::with_return_var(legacy.name.clone(), startblock, return_var);
    let returnblock_ref = graph.returnblock.clone();
    let exceptblock_ref = graph.exceptblock.clone();

    if let Some(legacy_exceptblock) = legacy.blocks.iter().find(|b| b.id == legacy.exceptblock)
        && legacy_exceptblock.inputargs.len() == 2
    {
        let mut except_inputargs = Vec::with_capacity(2);
        for legacy_var in legacy_exceptblock.inputargs.iter() {
            let var = seed_variable(legacy_var);
            value_to_var_candidates
                .entry(legacy_var.clone())
                .or_default()
                .push(var.clone());
            value_to_var
                .entry(legacy_var.clone())
                .or_insert_with(|| var.clone());
            except_inputargs.push(Hlvalue::Variable(var));
        }
        exceptblock_ref.borrow_mut().inputargs = except_inputargs;
    }

    let graph_ref = graph.into_ref();

    // Map the canonical finals so any legacy Link targeting them
    // resolves to the flowspace finals constructed above.
    block_map.insert(legacy.returnblock, returnblock_ref);
    block_map.insert(legacy.exceptblock, exceptblock_ref);

    // ──────────────────────────────────────────────────────────────
    // Pass 2 — fill operations + exits + exitswitch for each reachable
    // non-final legacy block. Final blocks (returnblock / exceptblock)
    // are already terminal in flowspace — `mark_final()` was set by
    // `FunctionGraph::with_return_var`.
    // ──────────────────────────────────────────────────────────────

    for legacy_block in &legacy.blocks {
        // Mirror Pass 1's skip set exactly — a `dead` / unreachable block
        // has no `block_map` entry, so translating it would panic at the
        // index below.  See the Pass 1 comment for the `remove_dead_blocks`
        // rationale.
        if legacy_block.dead
            || !reachable.contains(&legacy_block.id)
            || legacy_block.id == legacy.returnblock
            || legacy_block.id == legacy.exceptblock
        {
            continue;
        }
        let block_ref = block_map[&legacy_block.id].clone();
        let mut value_map = constant_hlvalues.clone();
        let mut name_to_value: HashMap<String, Hlvalue> = HashMap::new();

        if let Some(inputs) = block_inputarg_vars.get(&legacy_block.id) {
            for (legacy_var, var) in inputs {
                let hlvalue = Hlvalue::Variable(var.clone());
                value_map.insert(legacy_var.clone(), hlvalue.clone());
                if let Some(name) = legacy.value_name_for(legacy_var) {
                    name_to_value.entry(name.to_string()).or_insert(hlvalue);
                }
            }
        }
        for legacy_op in &legacy_block.operations {
            if let (
                Some(result_var),
                OpKind::Input {
                    name,
                    ty: _,
                    class_root: _,
                    param: None,
                },
            ) = (legacy_op.result.as_ref(), &legacy_op.kind)
                && legacy_block.inputargs.contains(result_var)
                && let Some(existing) = value_map.get(result_var).cloned()
            {
                name_to_value.entry(name.clone()).or_insert(existing);
            }
        }

        // Translate operations.
        let mut translated_ops: Vec<FlowspaceOp> = Vec::new();
        let tuple_aggregates: HashMap<Variable, TupleAggregate> = legacy_block
            .operations
            .iter()
            .enumerate()
            .filter_map(|(index, op)| {
                let shape = tuple_aggregate_shape(&op.kind)?;
                let result = op.result.as_ref()?.clone();
                let aggregate =
                    tuple_aggregate_items(&legacy_block.operations, index, &result, shape)?;
                Some((result, aggregate))
            })
            .collect();
        let array_list_elements: HashMap<Variable, ArrayAggregate> = legacy_block
            .operations
            .iter()
            .enumerate()
            .filter_map(|(index, op)| {
                if !is_array_aggregate_ctor(&op.kind) {
                    return None;
                }
                let result = op.result.as_ref()?.clone();
                let aggregate = array_aggregate_items(&legacy_block.operations, index, &result)?;
                Some((result, aggregate))
            })
            .collect();
        let is_window_field = |field: &crate::model::FieldDescriptor| -> bool {
            field_spelling_is_dyn_fat(call_registry, field)
        };
        let window_pairs = window_field_write_pairs(&legacy_block.operations, &is_window_field);
        for (op_index, legacy_op) in legacy_block.operations.iter().enumerate() {
            if let Some(hlvalue) =
                legacy_const_define_hlvalue_or_frontier(legacy_op, Some(call_registry))?
            {
                if let Some(result_var) = legacy_op.result.as_ref() {
                    value_map.insert(result_var.clone(), hlvalue.clone());
                    if let Some(name) = legacy.value_name_for(result_var) {
                        name_to_value.insert(name.to_string(), hlvalue);
                    }
                }
                translated_ops.extend(translate_op_or_frontier(
                    legacy_op,
                    &value_map,
                    call_registry,
                )?);
                continue;
            }

            if let (
                Some(result_var),
                OpKind::Input {
                    name,
                    ty: _,
                    class_root: _,
                    param: None,
                },
            ) = (legacy_op.result.as_ref(), &legacy_op.kind)
            {
                if !value_map.contains_key(result_var) {
                    if let Some(alias) = name_to_value.get(name).cloned() {
                        // Same-block name match: alias the body `Input`
                        // result to the prior `Hlvalue` for `name`.
                        // Mirrors `front::mir`'s same-block
                        // LOAD_FAST dedup that the front already
                        // enforces (no SSA divergence at this site).
                        if let Hlvalue::Variable(var) = &alias {
                            value_to_var
                                .entry(result_var.clone())
                                .or_insert_with(|| var.clone());
                        }
                        value_map.insert(result_var.clone(), alias);
                    } else {
                        // Cross-block body `Input`: name not in the
                        // current block's `name_to_value`.  RPython
                        // flowspace has no analogue for this — every
                        // local cross-block reference is threaded via
                        // the predecessor `Link.args` and the target
                        // block's `inputargs` (`flowcontext.py
                        // LOAD_FAST` writes the local into
                        // `self.locals_w`; cross-block reads always go
                        // through the target block's pre-allocated
                        // `inputargs[]`, never via a fresh Variable).
                        //
                        // Fail-loud here surfaces the producer-side
                        // gap: either the target block's inputargs were
                        // not extended to carry `name`, or the
                        // predecessor link's args do not include the
                        // slot producer.  The dual-gate at
                        // `cutover.rs`'s `is_known_unported` matches
                        // the substring `"adapter cross-block body
                        // Input"` and Skip-classifies the graph,
                        // routing it through `legacy_state` until
                        // cross-block locals threading covers
                        // every shape.
                        return Err(TyperError::message(format!(
                            "translate_op: adapter cross-block body Input — \
                             name {name:?} (result {result_var:?}) was not threaded \
                             through Link.args / target inputargs by the \
                             predecessor block.  RPython has no body-`Input` \
                             op (`flowcontext.py` `LOAD_FAST` writes locals \
                             into self.locals_w; cross-block reads go via the \
                             target block's pre-allocated inputargs).  Producer \
                             gap — either Cat 2.1 cross-block locals threading \
                             missed this shape, or the front-end's body-`Input` \
                             emission needs to be extended to predeclare the \
                             name in the predecessor link."
                        )));
                    }
                }
                translated_ops.extend(translate_op_or_frontier(
                    legacy_op,
                    &value_map,
                    call_registry,
                )?);
                continue;
            }

            // Skip Abort here for the same reason
            // `build_value_to_variable_map` skips it — `translate_op`
            // emits no flowspace op for Abort, so seeding its result
            // would leave the consumer's flowspace arg referencing a
            // never-defined Variable.  Letting `lookup_operand` fail
            // at the first consumer surfaces the orthodox
            // "undefined operand" message that
            // `is_known_unported` classifies as Skip at the
            // producer-adjacent site.
            if let Some(result_var) = legacy_op.result.as_ref()
                && !value_map.contains_key(result_var)
                && !matches!(legacy_op.kind, OpKind::Abort { .. })
                && !dropped_vtable_method_reads.contains(&result_var.id())
            {
                // The op result is `result_var`'s sole definition site, so
                // its freshly-seeded flowspace Variable is the authority for
                // `value_to_var` — `insert`, not `or_insert_with`. A use of
                // `result_var` reached earlier in block-storage order (e.g.
                // a `*_ovf` raising op whose result the `checked_arith` front
                // rewrite also threads through a link) may already have
                // seeded a *different*, block-local typed Variable under the
                // same legacy key. Keeping that earlier entry splits the
                // identity: `specialize_block` writes the `concretetype` onto
                // this op-result Variable (the one `value_map` carries and
                // `translate_op` emits), while the dual gate reads the stale
                // earlier entry — a spurious `real=Unknown` divergence. The
                // per-block-Variable invariant still holds: this seed stays
                // local to the defining block; only the legacy→typed map is
                // repointed to the definition.
                let var = seed_variable(result_var);
                value_to_var_candidates
                    .entry(result_var.clone())
                    .or_default()
                    .push(var.clone());
                value_to_var.insert(result_var.clone(), var.clone());
                value_map.insert(result_var.clone(), Hlvalue::Variable(var));
            }
            // The family-keyed IndirectCall arm drops `funcptr`; do not
            // emit `getattr(FatMeta, "method_*")` for that dead slot.
            if let (Some(result_var), OpKind::FieldRead { field, .. }) =
                (legacy_op.result.as_ref(), &legacy_op.kind)
                && field.is_vtable_method_slot()
                && dropped_vtable_method_reads.contains(&result_var.id())
            {
                continue;
            }
            // RPython has one list model for Rust fixed arrays, slices, and
            // Vec values.  Rebuild the front-end's exact Array ctor +
            // positional writes as `newlist(items...)` only in this
            // flowspace view, placed where its last item is written; the
            // semantic graph stays intact for legacy fallback/code
            // generation.
            let array_var = match &legacy_op.kind {
                OpKind::FieldWrite { base, .. } if array_list_elements.contains_key(base) => {
                    Some(base)
                }
                _ => legacy_op
                    .result
                    .as_ref()
                    .filter(|result| array_list_elements.contains_key(*result)),
            };
            if let Some(array_var) = array_var {
                let aggregate = &array_list_elements[array_var];
                if aggregate.at == op_index {
                    let mut args = Vec::with_capacity(aggregate.items.len());
                    for (index, element) in aggregate.items.iter().enumerate() {
                        args.push(lookup_operand(
                            &value_map,
                            element,
                            legacy_op,
                            &format!("array_item_{index}"),
                        )?);
                    }
                    let result = lookup_operand(&value_map, array_var, legacy_op, "array")?;
                    translated_ops.push(FlowspaceOp::new("newlist", args, result));
                }
                continue;
            }
            // A Rust tuple aggregate is `newtuple(items...)` in this view,
            // placed where its last item is written.
            let tuple_var = match &legacy_op.kind {
                OpKind::FieldWrite { base, .. } if tuple_aggregates.contains_key(base) => {
                    Some(base)
                }
                _ => legacy_op
                    .result
                    .as_ref()
                    .filter(|result| tuple_aggregates.contains_key(*result)),
            };
            if let Some(tuple_var) = tuple_var {
                let aggregate = &tuple_aggregates[tuple_var];
                if aggregate.at == op_index {
                    let mut args = Vec::with_capacity(aggregate.items.len());
                    for (index, item) in aggregate.items.iter().enumerate() {
                        args.push(match item {
                            crate::model::LinkArg::Value(var) => lookup_operand(
                                &value_map,
                                var,
                                legacy_op,
                                &format!("tuple_item_{index}"),
                            )?,
                            crate::model::LinkArg::Const(c) => Hlvalue::Constant(c.clone()),
                        });
                    }
                    let result = lookup_operand(&value_map, tuple_var, legacy_op, "tuple")?;
                    translated_ops.push(FlowspaceOp::new("newtuple", args, result));
                }
                continue;
            }
            if let OpKind::FieldWrite { .. } = &legacy_op.kind
                && let Some(pair) = window_pairs
                    .iter()
                    .find(|p| p.data_at == op_index || p.len_at == op_index)
            {
                if op_index == pair.at {
                    let base_hl = lookup_operand(&value_map, &pair.base, legacy_op, "base")?;
                    let data_hl =
                        lookup_link_arg(&value_map, &pair.data, legacy_op, "window_data")?;
                    let data_hl = intmask_unsigned_store(&pair.data_ty, &pair.field.name, data_hl);
                    let len_hl = lookup_link_arg(&value_map, &pair.len, legacy_op, "window_len")?;
                    let len_hl = intmask_unsigned_store(&pair.len_ty, &pair.field.name, len_hl);
                    let layout = crate::fat_ptr_layout::probe();
                    let tuple_args = if layout.len_offset < layout.data_offset {
                        vec![len_hl, data_hl]
                    } else {
                        vec![data_hl, len_hl]
                    };
                    let tuple = Hlvalue::Variable(Variable::new());
                    translated_ops.push(FlowspaceOp::new("newtuple", tuple_args, tuple.clone()));
                    let result = resolve_result_hlvalue(legacy_op, &value_map)?;
                    translated_ops.extend(setattr_instance_field(
                        base_hl,
                        &pair.field,
                        tuple,
                        result,
                        call_registry,
                    )?);
                }
                continue;
            }
            if let OpKind::FieldWrite { field, .. } = &legacy_op.kind
                && matches!(
                    field.vec_part,
                    Some(crate::model::VecFieldPart::FatData)
                        | Some(crate::model::VecFieldPart::FatLen)
                        | Some(crate::model::VecFieldPart::FatMeta)
                )
                && is_window_field(field)
            {
                return Err(TyperError::message(format!(
                    "flowspace_adapter: fat-pair half-store `{}` has no partner half in its block; \
                     a lone half cannot be stored as the `(data, metadata)` tuple (`rclass.py` `InstanceRepr.setfield`)",
                    field.name
                )));
            }
            if let Some(ops) =
                rewrite_wtf8_view_strlen(legacy, legacy_op, &value_map, call_registry)?
            {
                translated_ops.extend(ops);
                if let Some(result_var) = legacy_op.result.as_ref()
                    && let Some(name) = legacy.value_name_for(result_var)
                    && let Some(value) = value_map.get(result_var).cloned()
                {
                    name_to_value.insert(name.to_string(), value);
                }
                continue;
            }
            translated_ops.extend(translate_op_or_frontier(
                legacy_op,
                &value_map,
                call_registry,
            )?);
            if let Some(result_var) = legacy_op.result.as_ref()
                && let Some(name) = legacy.value_name_for(result_var)
                && let Some(value) = value_map.get(result_var).cloned()
            {
                name_to_value.insert(name.to_string(), value);
            }
        }

        // Translate exits. One flowspace `Link` per GraphStore `Link`,
        // in `legacy_block.exits` order. Stamp GraphStore origin
        // `(block, i)` on each; `transform_dead_code` later drops by
        // that origin after `remove_trivial_links` / `join_blocks`
        // move the successor's exits up. A length mismatch here is a
        // lift bug: stop rather than guess.
        let mut translated_exits: Vec<flowspace_model::LinkRef> =
            Vec::with_capacity(legacy_block.exits.len());
        for (exit_index, legacy_link) in legacy_block.exits.iter().enumerate() {
            let mut link_value_map = value_map.clone();
            let last_exception = legacy_link
                .last_exception
                .as_ref()
                .map(|arg| {
                    link_extravar_to_hlvalue(
                        arg,
                        "last_exception",
                        &mut link_value_map,
                        &mut value_to_var,
                    )
                })
                .transpose()?;
            let last_exc_value = legacy_link
                .last_exc_value
                .as_ref()
                .map(|arg| {
                    link_extravar_to_hlvalue(
                        arg,
                        "last_exc_value",
                        &mut link_value_map,
                        &mut value_to_var,
                    )
                })
                .transpose()?;
            let target = block_map.get(&legacy_link.target).cloned().ok_or_else(|| {
                TyperError::message(format!(
                    "function_graph_to_flowspace: legacy link target {:?} not found in \
                     legacy.blocks (block id={:?})",
                    legacy_link.target, legacy_block.id,
                ))
            })?;
            let mut args: Vec<Hlvalue> = legacy_link
                .args
                .iter()
                .enumerate()
                .map(|(idx, arg)| {
                    link_arg_to_hlvalue(
                        arg,
                        &link_value_map,
                        legacy_block.id,
                        legacy_link.target,
                        idx,
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;
            restore_exceptblock_link_shape(
                legacy,
                legacy_block,
                legacy_link,
                &mut translated_ops,
                &last_exception,
                &last_exc_value,
                &mut args,
            );
            let exitcase = exitcase_to_hlvalue(legacy_link.exitcase.as_ref(), call_registry)?;
            let mut link = FlowspaceLink::new(args, Some(target), exitcase);
            // RPython `Link.__init__` (`flowspace/model.rs:Link::new`) leaves
            // `llexitcase` unset; `RPythonTyper._convert_link`
            // (`rpython/rtyper/rtyper.py`) populates it during
            // specialization via `r_case.convert_const(link.exitcase)`.
            // Pre-seeding `llexitcase` here would diverge from upstream
            // `pre-rtyper` graph shape; the rtyper overwrites it anyway.
            link.extravars(last_exception, last_exc_value);
            link.prevblock = Some(Rc::downgrade(&block_ref));
            link.origin = Some((legacy_block.id, exit_index));
            translated_exits.push(link.into_ref());
        }
        if translated_exits.len() != legacy_block.exits.len() {
            return Err(TyperError::message(format!(
                "function_graph_to_flowspace_inner: exit lift is not 1:1 \
                 for {} block={:?}: GraphStore exits={} flowspace exits={}",
                legacy.name,
                legacy_block.id,
                legacy_block.exits.len(),
                translated_exits.len(),
            )));
        }

        // Translate exitswitch.
        let translated_exitswitch = match &legacy_block.exitswitch {
            None => None,
            Some(ExitSwitch::Value(var)) => {
                Some(value_map.get(var).cloned().ok_or_else(|| {
                    // Inline counterpart of `lookup_operand` for the
                    // block.exitswitch path (no enclosing
                    // SpaceOperation). Required substring
                    // `"undefined operand"` is preserved
                    // verbatim for `is_known_unported`
                    // (`cutover.rs`).
                    TyperError::message(format!(
                        "translate_op: undefined operand {var:?} as block.exitswitch — \
                         adapter invariant broken (every referenced operand must be \
                         defined as a block inputarg or op result)",
                    ))
                })?)
            }
            Some(ExitSwitch::LastException) => Some(Hlvalue::Constant(c_last_exception())),
            // `ExitSwitch::Fused` is produced only by the JIT codewriter's
            // `jtransform::optimize_goto_if_not` (post-rtyper); the
            // pre-rtyper legacy graph this adapter translates never carries
            // a fused exitswitch.
            Some(ExitSwitch::Fused { .. }) => {
                unreachable!("fused exitswitch cannot reach the pre-rtyper flowspace adapter")
            }
        };

        // Commit to the flowspace::Block. Borrow scope is tight to
        // avoid alias-clash with link.prevblock's Weak above.
        {
            let mut block = block_ref.borrow_mut();
            block.operations = translated_ops;
            block.exits = translated_exits;
            block.exitswitch = translated_exitswitch;
        }
    }

    flowspace_model::checkgraph(&graph_ref.borrow());

    Ok(FlowspaceAdapterOutput {
        graph: graph_ref,
        value_to_var,
        value_to_var_candidates,
        constant_concretetypes,
        constant_hlvalues,
        block_map,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::annotator::bookkeeper::Bookkeeper;
    use crate::annotator::model::{KnownType, SomeObjectTrait, SomeValue};
    use crate::model::{
        Block, BlockId, FunctionGraph as LegacyGraph, OpKind, PrebuiltConst, PrebuiltGlobalKey,
        SpaceOperation, ValueType,
    };
    use crate::translator::rtyper::call_registry::CallRegistry;
    use crate::translator::rtyper::legacy_annotator::setbinding;

    /// Mint `n` fresh values on `graph`, returned indexed `0..n` so
    /// fixtures can refer to operands / results / inputargs positionally.
    fn mint_vars(graph: &mut LegacyGraph, n: usize) -> Vec<crate::flowspace::model::Variable> {
        (0..n).map(|_| graph.alloc_value_var()).collect()
    }

    /// Project positional indices to held Variables for
    /// `Block { inputargs, .. }` literals.
    fn block_inputargs(
        vars: &[crate::flowspace::model::Variable],
        vids: &[usize],
    ) -> Vec<crate::flowspace::model::Variable> {
        vids.iter().map(|&i| vars[i].clone()).collect()
    }

    /// Helper: empty `CallRegistry` for tests that don't exercise
    /// the Call resolution path.  The registry's
    /// bookkeeper is freshly minted because translate_op tests don't
    /// share state with an enclosing annotator.
    fn empty_call_registry() -> CallRegistry {
        CallRegistry::new(Rc::new(Bookkeeper::new()))
    }

    #[test]
    fn rdict_get_value_leaf_rewrites_like_get() {
        let segs = |leaf: &str| {
            vec![
                "pyre_object".to_string(),
                "rordereddict".to_string(),
                "RDict".to_string(),
                leaf.to_string(),
            ]
        };
        assert_eq!(rdict_insert_or_get_leaf(&segs("get")), Some("get"));
        assert_eq!(rdict_insert_or_get_leaf(&segs("get_value")), Some("get"));
        assert_eq!(rdict_insert_or_get_leaf(&segs("insert")), Some("insert"));
        assert_eq!(rdict_insert_or_get_leaf(&segs("get_value_with_hash")), None);
        assert_eq!(
            rdict_insert_or_get_method("get_value", Some("RDict"), None),
            Some("get")
        );
        assert_eq!(
            rdict_insert_or_get_method("get_value_with_hash", Some("RDict"), None),
            None
        );
    }

    #[test]
    fn exception_class_exitcase_maps_to_host_class_constant() {
        use crate::annotator::annrpython::RPythonAnnotator;
        use crate::flowspace::model::{ConstValue, HOST_ENV, Hlvalue, HostObject};
        use crate::model::{ExitCase, RPythonExceptionClass};

        let ann = RPythonAnnotator::new(None, None, None, false);
        let base = HOST_ENV.lookup_builtin("Exception").expect("Exception");
        let class = HostObject::new_class("synth.ExcBase", vec![base]);
        let classdef = ann.bookkeeper.getuniqueclassdef(&class).expect("classdef");
        let exitcase = ExitCase::ExceptionClass(RPythonExceptionClass::from_classdef(classdef));
        let hl = exitcase_to_hlvalue(Some(&exitcase), &empty_call_registry())
            .expect("adapter maps the class");
        let Some(Hlvalue::Constant(constant)) = hl else {
            panic!("exitcase must be a class constant, got {hl:?}");
        };
        assert!(
            constant.concretetype.is_none(),
            "class constant carries no CLASSTYPE concretetype"
        );
        let ConstValue::HostObject(mapped) = &constant.value else {
            panic!("expected HostObject class, got {:?}", constant.value);
        };
        assert_eq!(mapped, &class);
    }

    fn call_registry_with_struct_field(owner: &str, field: &str, ty: &str) -> CallRegistry {
        let bk = Rc::new(Bookkeeper::new());
        let mut fields = crate::front::StructFieldRegistry::default();
        fields
            .fields
            .insert(owner.to_string(), vec![(field.to_string(), ty.to_string())]);
        bk.set_struct_fields(Rc::new(fields));
        CallRegistry::new(bk)
    }

    /// Harvest of a fixture with no `TypeDecl` rows: `FieldRows::get`
    /// still derives `Tuple<…>` `__pos_N` from `positional_shape_rows`.
    fn call_registry_with_live_struct_fields() -> CallRegistry {
        let bk = Rc::new(Bookkeeper::new());
        bk.set_struct_fields(Rc::new(crate::front::StructFieldRegistry::default()));
        CallRegistry::new(bk)
    }

    #[test]
    fn valuetype_int_lifts_to_someinteger_default() {
        let s = valuetype_to_someshell(&ValueType::Int).expect("Int must project");
        match s {
            SomeValue::Integer(i) => {
                assert_eq!(i.knowntype(), KnownType::Int);
                assert!(!i.nonneg, "default SomeInteger.nonneg must be false");
                assert!(!i.unsigned, "default SomeInteger.unsigned must be false");
            }
            other => panic!("ValueType::Int must lift to SomeInteger, got {other:?}"),
        }
    }

    #[test]
    fn wide_valuetypes_and_constants_keep_exact_rpython_lowlevel_types() {
        for (value_type, expected_known) in [
            (ValueType::Int128, KnownType::LongLongLong),
            (ValueType::UInt128, KnownType::ULongLongLong),
        ] {
            let s = valuetype_to_someshell(&value_type).expect("wide ValueType must project");
            let SomeValue::Integer(integer) = s else {
                panic!("wide ValueType must lift to SomeInteger")
            };
            assert_eq!(integer.knowntype(), expected_known);
        }

        for (value, expected_lltype) in [
            (
                ConstValue::Int128(i128::MIN),
                LowLevelType::SignedLongLongLong,
            ),
            (
                ConstValue::UInt128(u128::MAX),
                LowLevelType::UnsignedLongLongLong,
            ),
        ] {
            let constant = constant_from_constvalue(value.clone());
            assert_eq!(constant.value, value);
            assert_eq!(constant.concretetype, Some(expected_lltype));
        }
    }

    #[test]
    fn valuetype_float_lifts_to_somefloat_default() {
        let s = valuetype_to_someshell(&ValueType::Float).expect("Float must project");
        match s {
            SomeValue::Float(f) => {
                assert_eq!(f.knowntype(), KnownType::Float);
                assert!(f.immutable(), "SomeFloat is immutable per model.py:164-183");
            }
            other => panic!("ValueType::Float must lift to SomeFloat, got {other:?}"),
        }
    }

    #[test]
    fn valuetype_ref_lifts_to_someinstance_classdef_none() {
        let s = valuetype_to_someshell(&ValueType::Ref(None)).expect("Ref must project");
        match s {
            SomeValue::Instance(inst) => {
                assert!(
                    inst.classdef.is_none(),
                    "Ref placeholder must carry classdef=None (model.py:438 default)"
                );
                assert!(
                    !inst.can_be_none,
                    "SomeInstance.__init__ default `can_be_None=False` (model.py:438)"
                );
                assert!(
                    inst.flags.is_empty(),
                    "SomeInstance.__init__ default `flags={{}}` (model.py:438)"
                );
            }
            other => panic!(
                "ValueType::Ref must lift to SomeValue::Instance(classdef=None), got {other:?}"
            ),
        }
    }

    #[test]
    fn valuetype_void_lifts_to_impossible_lattice_bottom() {
        let s = valuetype_to_someshell(&ValueType::Void).expect("Void must project");
        assert!(
            matches!(s, SomeValue::Impossible),
            "ValueType::Void must lift to SomeValue::Impossible, got {s:?}"
        );
    }

    #[test]
    fn valuetype_state_lifts_to_someinstance_classdef_none() {
        // TODO(state-shell): pyre-only `State` (JIT state pointer)
        // — temporary fallback shell.
        let s = valuetype_to_someshell(&ValueType::State).expect("State must project");
        match s {
            SomeValue::Instance(inst) => {
                assert!(
                    inst.classdef.is_none(),
                    "State placeholder must carry classdef=None"
                );
            }
            other => panic!(
                "ValueType::State must lift to SomeValue::Instance(classdef=None), got {other:?}"
            ),
        }
    }

    #[test]
    fn valuetype_unknown_returns_none_for_failloud_at_bindingrepr() {
        // `Unknown` is an annotation gap with no
        // annotation-stage shell.  Returning `None` leaves
        // `Variable.annotation` empty so `bindingrepr` panics with
        // `KeyError: no binding for arg`
        // (`annotator/annrpython.rs`), surfacing the producer-side
        // gap instead of silently bridging it to `GcRef` via a
        // fabricated `SomeInstance(None)` shell — that bridging
        // conflated the annotation-stage lattice node with the
        // **legacy** `resolve_types(Unknown) -> ConcreteType::Unknown
        // -> GcRef` resolver-stage backfill.
        assert!(
            valuetype_to_someshell(&ValueType::Unknown).is_none(),
            "ValueType::Unknown must return None — annotation gap, no \
             annotation-stage shell"
        );
    }

    #[test]
    fn seed_variable_leaves_annotation_unbound_for_bindinputargs() {
        // `buildflowgraph` Variables start unbound;
        // `annrpython.py` `bindinputargs` is the first `setbinding`.
        let mut graph = LegacyGraph::new("seed_test");
        let vars = mint_vars(&mut graph, 8); // vars[0..8]
        let legacy_var = vars[7].clone();
        setbinding(&legacy_var, ValueType::Int);
        let var = seed_variable(&legacy_var);
        assert!(
            var.annotation.borrow().is_none(),
            "lift twin must start unbound so bindinputargs is the first binding"
        );
        let clone = var.clone();
        assert!(clone.annotation.borrow().is_none());
    }

    #[test]
    fn seeded_interior_null_joins_its_lowered_allocation() {
        use crate::annotator::model::{SomeValue, unionof};
        use crate::translator::rtyper::llannotation::{SomeInteriorPtr, lltype_to_annotation};
        use crate::translator::rtyper::lltypesystem::lltype::{
            Array, InteriorOffset, InteriorPtr, Struct,
        };

        let mut carriers = Vec::new();
        for name in ["EntryA", "EntryB"] {
            let item = LowLevelType::Struct(Box::new(Struct::new(
                name,
                vec![("value".into(), LowLevelType::Signed)],
            )));
            let interior = InteriorPtr {
                PARENTTYPE: Box::new(LowLevelType::Array(Box::new(Array::gc(item)))),
                TO: Box::new(LowLevelType::Signed),
                offsets: vec![
                    InteriorOffset::Index(0),
                    InteriorOffset::Field("value".into()),
                ],
            };
            let carrier = interior.repr_lowleveltype().unwrap();
            let null = Variable::new();
            null.set_concretetype(Some(carrier.clone()));
            let null_twin = seed_variable(&null);
            let s_null = lltype_to_annotation(null_twin.concretetype().unwrap());
            let s_allocated = lltype_to_annotation(carrier.clone());
            assert_eq!(unionof([&s_null, &s_allocated]).unwrap(), s_allocated);
            assert_eq!(null_twin.concretetype(), Some(carrier.clone()));
            assert_eq!(null.concretetype(), Some(carrier.clone()));

            let allocated = Variable::new();
            allocated.set_concretetype(Some(carrier.clone()));
            *allocated.annotation.borrow_mut() = Some(Rc::new(SomeValue::InteriorPtr(
                SomeInteriorPtr::new(interior),
            )));
            let allocated_twin = seed_variable(&allocated);
            assert!(
                allocated_twin.annotation.borrow().is_none(),
                "lift twin starts unbound; InteriorPtr is a concretetype carrier"
            );
            assert_eq!(allocated_twin.concretetype(), Some(carrier.clone()));
            carriers.push(carrier);
        }
        assert_ne!(
            carriers[0], carriers[1],
            "the carrier retains its parent array TYPE"
        );

        let parent = LowLevelType::Struct(Box::new(Struct::new(
            "Owner",
            vec![("value".into(), LowLevelType::Signed)],
        )));
        let field = InteriorPtr {
            PARENTTYPE: Box::new(parent),
            TO: Box::new(LowLevelType::Signed),
            offsets: vec![InteriorOffset::Field("value".into())],
        };
        // Field-only `InteriorPtrRepr.lowleveltype` is parentptrtype
        // (`rptr.py` `InteriorPtrRepr.__init__`). The adapter copies
        // that already-lowered `Ptr(PARENTTYPE)` when the source
        // carries `SomeInteriorPtr` (`ll_to_annotation` of `_interior_ptr`).
        let expected = field.repr_lowleveltype().unwrap();
        let source = Variable::new();
        source.set_concretetype(Some(expected.clone()));
        *source.annotation.borrow_mut() =
            Some(Rc::new(SomeValue::InteriorPtr(SomeInteriorPtr::new(field))));
        assert_eq!(seed_variable(&source).concretetype(), Some(expected));
    }

    #[test]
    fn seeded_enumerate_tuple_operands_agree_with_newtuple_consider() {
        // `NewTuple.consider` / `TupleRepr.newtuple`: the twin of each
        // operand keeps the producer's annotation, so consider of the
        // twins matches consider of the sources.
        use crate::annotator::model::{SomeInteger, SomeTuple, SomeValue};
        use crate::translator::rtyper::llannotation::SomeInteriorPtr;
        use crate::translator::rtyper::lltypesystem::lltype::{
            Array, InteriorOffset, InteriorPtr, Struct,
        };

        let item = LowLevelType::Struct(Box::new(Struct::new(
            "Entry",
            vec![("n".into(), LowLevelType::Signed)],
        )));
        let interior = InteriorPtr {
            PARENTTYPE: Box::new(LowLevelType::Array(Box::new(Array::gc(item)))),
            TO: Box::new(LowLevelType::Signed),
            offsets: vec![InteriorOffset::Index(0)],
        };
        let carrier = interior.repr_lowleveltype().unwrap();
        let index = Variable::new();
        *index.annotation.borrow_mut() =
            Some(Rc::new(SomeValue::Integer(SomeInteger::new(false, true))));
        let item_var = Variable::new();
        item_var.set_concretetype(Some(carrier.clone()));
        *item_var.annotation.borrow_mut() = Some(Rc::new(SomeValue::InteriorPtr(
            SomeInteriorPtr::new(interior),
        )));

        let source_tuple = SomeTuple::new(vec![
            index.annotation.borrow().as_deref().unwrap().clone(),
            item_var.annotation.borrow().as_deref().unwrap().clone(),
        ]);
        assert!(matches!(source_tuple.items[0], SomeValue::Integer(_)));
        assert!(matches!(source_tuple.items[1], SomeValue::InteriorPtr(_)));
        assert!(
            source_tuple
                .items
                .iter()
                .all(|item| !matches!(item, SomeValue::Object(_)))
        );

        let twin_index = seed_variable(&index);
        let twin_item = seed_variable(&item_var);
        assert!(twin_index.annotation.borrow().is_none());
        assert!(twin_item.annotation.borrow().is_none());
        assert_eq!(twin_item.concretetype(), Some(carrier));
    }

    #[test]
    fn seed_variable_unannotated_input_leaves_annotation_empty_for_failloud() {
        // When the legacy Variable carries no published
        // SomeValue shell, the seed MUST NOT fabricate a
        // SomeInstance(classdef=None) — that would silently bridge an
        // annotation gap to GcRef via the resolver-stage backfill at
        // the wrong layer. Instead, leave Variable.annotation empty so
        // `bindingrepr` panics with `KeyError: no binding for arg`
        // (annotator/annrpython.rs), surfacing the producer-side
        // gap as a fail-loud signal.
        let legacy_var = Variable::new();
        let var = seed_variable(&legacy_var);
        let ann = var.annotation.borrow();
        assert!(
            ann.is_none(),
            "Unannotated input must leave annotation empty (Cat 2.4 fail-loud), \
             got {:?}",
            ann.as_ref()
        );
    }

    fn legacy_graph_with_inputarg_and_result(
        input: usize,
        result: usize,
    ) -> (LegacyGraph, Vec<crate::flowspace::model::Variable>) {
        let mut graph = LegacyGraph::new("test");
        let vars = mint_vars(&mut graph, input.max(result) + 1);
        let inputargs = block_inputargs(&vars, &[input]);
        let result_var = vars[result].clone();
        let mut block = Block {
            id: BlockId(0),
            inputargs,
            operations: vec![SpaceOperation {
                result: Some(result_var),
                kind: OpKind::ConstInt(0),
            }],
            exitswitch: None,
            exits: Vec::new(),
            framestate: None,
            dead: false,
        };
        block.id = graph.startblock;
        graph.blocks = vec![block];
        (graph, vars)
    }

    #[test]
    fn build_value_to_variable_map_seeds_inputargs_and_op_results() {
        let (graph, vars) = legacy_graph_with_inputarg_and_result(1, 2);

        setbinding(&vars[1], ValueType::Int);
        setbinding(&vars[2], ValueType::Ref(None));
        let map = build_value_to_variable_map(&graph);

        assert_eq!(
            map.len(),
            2,
            "map must seed both the inputarg and the op result"
        );
        assert!(
            map[&vars[1]].annotation.borrow().is_none(),
            "inputarg twin starts unbound; bindinputargs is the first binding"
        );
        assert!(
            map[&vars[2]].annotation.borrow().is_none(),
            "op-result twin starts unbound; flowin setbinding is the first binding"
        );
    }

    #[test]
    fn build_value_to_variable_map_dedupes_by_value_id() {
        // Two ops both reading the same inputarg (legacy graphs are SSA
        // — every slot has one definition, but multiple readers).
        // Must produce one Variable identity per slot.
        let mut graph = LegacyGraph::new("dedup_test");
        let vars = mint_vars(&mut graph, 4); // vars[0..4]
        let inputargs = block_inputargs(&vars, &[1]);
        let result2_var = vars[2].clone();
        let result3_var = vars[3].clone();
        let mut block = Block {
            id: BlockId(0),
            inputargs,
            operations: vec![
                SpaceOperation {
                    result: Some(result2_var),
                    kind: OpKind::ConstInt(7),
                },
                SpaceOperation {
                    result: Some(result3_var),
                    kind: OpKind::ConstInt(11),
                },
            ],
            exitswitch: None,
            exits: Vec::new(),
            framestate: None,
            dead: false,
        };
        block.id = graph.startblock;
        graph.blocks = vec![block];

        setbinding(&vars[1], ValueType::Int);
        setbinding(&vars[2], ValueType::Int);
        setbinding(&vars[3], ValueType::Int);
        let map = build_value_to_variable_map(&graph);

        assert_eq!(map.len(), 3, "three distinct slots → three Variables");
        // The identity invariant: the inputarg's Variable is one fresh
        // identity, the two op results are two more fresh identities, and
        // they don't collide.
        assert_ne!(map[&vars[1]], map[&vars[2]]);
        assert_ne!(map[&vars[1]], map[&vars[3]]);
        assert_ne!(map[&vars[2]], map[&vars[3]]);
    }

    #[test]
    fn build_value_to_variable_map_aliases_input_rebind_to_inputarg() {
        // Pyre's surface front emits a leading `Input{name}` op whose
        // result IS a block.inputarg, plus follow-up `Input{same name}`
        // ops with FRESH result slots for body-side rebinds. The
        // adapter must alias the rebind result to the canonical
        // inputarg Variable so `setup_block_entry`'s
        // `concretetype` write reaches both — otherwise the body's
        // BinOp lookup hits a fresh Variable with no concretetype and
        // trips genop's "wrong level!" assertion.
        let mut graph = LegacyGraph::new("rebind_alias");
        let vars = mint_vars(&mut graph, 3); // vars[0..3]
        let mut block = Block {
            id: BlockId(0),
            inputargs: block_inputargs(&vars, &[1]),
            operations: vec![
                // Leading definition: result IS the inputarg.
                SpaceOperation {
                    result: Some(vars[1].clone()),
                    kind: OpKind::Input {
                        name: "x".to_string(),
                        ty: ValueType::Int,
                        class_root: None,
                        param: None,
                    },
                },
                // Rebind: result is fresh; same name → alias to vars[1]'s Variable.
                SpaceOperation {
                    result: Some(vars[2].clone()),
                    kind: OpKind::Input {
                        name: "x".to_string(),
                        ty: ValueType::Int,
                        class_root: None,
                        param: None,
                    },
                },
            ],
            exitswitch: None,
            exits: Vec::new(),
            framestate: None,
            dead: false,
        };
        block.id = graph.startblock;
        graph.blocks = vec![block];

        setbinding(&vars[1], ValueType::Int);
        setbinding(&vars[2], ValueType::Int);
        let map = build_value_to_variable_map(&graph);
        assert_eq!(
            map[&vars[1]], map[&vars[2]],
            "Input rebind result must alias to inputarg Variable identity"
        );
    }

    // ───── dispatcher + skip arms + fail-loud ─────

    #[test]
    fn build_value_to_hlvalue_map_inlines_const_defines() {
        let mut graph = LegacyGraph::new("const_inline");
        let vars = mint_vars(&mut graph, 4); // vars[0..4]
        let inputargs = block_inputargs(&vars, &[1]);
        let result2_var = vars[2].clone();
        let result3_var = vars[3].clone();
        let mut block = Block {
            id: BlockId(0),
            inputargs,
            operations: vec![
                SpaceOperation {
                    result: Some(result2_var),
                    kind: OpKind::ConstInt(42),
                },
                SpaceOperation {
                    result: Some(result3_var),
                    kind: OpKind::ConstFloat(0xC000_0000_0000_0000), // f64::from_bits → -2.0
                },
            ],
            exitswitch: None,
            exits: Vec::new(),
            framestate: None,
            dead: false,
        };
        block.id = graph.startblock;
        graph.blocks = vec![block];

        setbinding(&vars[1], ValueType::Int);
        setbinding(&vars[2], ValueType::Int);
        setbinding(&vars[3], ValueType::Float);
        let var_map = build_value_to_variable_map(&graph);
        let hl_map = build_value_to_hlvalue_map(&graph, &var_map);

        // Inputarg keeps its Variable identity.
        assert!(matches!(hl_map[&vars[1]], Hlvalue::Variable(_)));

        // ConstInt define is inlined as Hlvalue::Constant(Int).
        match &hl_map[&vars[2]] {
            Hlvalue::Constant(c) => match &c.value {
                ConstValue::Int(n) => assert_eq!(*n, 42),
                other => panic!("result 2 must be ConstValue::Int, got {other:?}"),
            },
            other => panic!("result 2 must be inlined as Hlvalue::Constant, got {other:?}"),
        }

        // ConstFloat define is inlined as Hlvalue::Constant(Float).
        match &hl_map[&vars[3]] {
            Hlvalue::Constant(c) => match &c.value {
                ConstValue::Float(bits) => assert_eq!(*bits, 0xC000_0000_0000_0000),
                other => panic!("result 3 must be ConstValue::Float, got {other:?}"),
            },
            other => panic!("result 3 must be inlined as Hlvalue::Constant, got {other:?}"),
        }
    }

    #[test]
    fn translate_op_skips_input_define() {
        let value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 11); // vars[0..11]
        let op = SpaceOperation {
            result: Some(vars[1].clone()),
            kind: OpKind::Input {
                name: "x".to_string(),
                ty: ValueType::Int,
                class_root: None,
                param: None,
            },
        };
        let result = translate_op(&op, &value_map, &empty_call_registry())
            .expect("Input must translate to skip");
        assert!(
            result.is_empty(),
            "Input define has no SpaceOperation analogue (handled by block \
             topology via block.inputargs); translate_op must yield empty Vec"
        );
    }

    #[test]
    fn derive_subject_inputcells_seeds_gcrefopaque_input_as_someptr() {
        let mut graph = LegacyGraph::new("try_gc_write_barrier_managed");
        let entry = graph.startblock;
        let obj = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "obj".to_string(),
                    ty: ValueType::Ref(None),
                    class_root: Some("header::GCREFOpaque".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, obj);

        let bk = Rc::new(Bookkeeper::new());
        let mut fields = crate::front::StructFieldRegistry::default();
        fields.fields.insert(
            "header::GCREFOpaque".to_string(),
            Vec::<(String, String)>::new(),
        );
        bk.set_struct_fields(Rc::new(fields));

        let cells = derive_subject_inputcells(&graph, Some(&bk))
            .expect("GCREFOpaque Input must project to a definite SomeValue cell");
        assert_eq!(cells.len(), 1);
        assert!(
            matches!(cells[0], SomeValue::Ptr(_)),
            "header::GCREFOpaque Input must seed SomePtr(GCREF), got {:?}",
            cells[0],
        );
    }

    #[test]
    fn derive_subject_inputcells_seeds_str_family_ref_as_somestring() {
        // `is_str_family_class_root`: a `&str` / `String` Input is
        // `SomeString`. When only the `Ref` payload names the family,
        // `valuetype_to_someshell` uses `SomeString.__init__` default
        // `no_nul=False`; `no_nul` needs `rlib/rstring.py` `assert_str0`.
        // `String::new()` is the same shell (`string_constructor`).
        use crate::annotator::model::{SomeString, union};
        let s_new = SomeValue::String(SomeString::new(false, false));
        for (name, ty, class_root) in [
            (
                "named",
                ValueType::Ref(Some("string::String".to_string())),
                Some("string::String".to_string()),
            ),
            (
                "payload_only",
                ValueType::Ref(Some("str".to_string())),
                None,
            ),
        ] {
            let mut graph = LegacyGraph::new(name);
            let entry = graph.startblock;
            let var = graph
                .push_op_var(
                    entry,
                    OpKind::Input {
                        name: "s".to_string(),
                        ty,
                        class_root,
                        param: None,
                    },
                    true,
                )
                .unwrap();
            graph.push_inputarg_var(entry, var);
            let cells = derive_subject_inputcells(&graph, None)
                .expect("str-family Input must project to a definite SomeValue cell");
            assert_eq!(cells.len(), 1);
            let SomeValue::String(s) = &cells[0] else {
                panic!(
                    "{name}: str-family Input must seed SomeString, got {:?}",
                    cells[0],
                );
            };
            if name == "payload_only" {
                assert!(
                    !s.inner.no_nul,
                    "{name}: str-family Input is SomeString(no_nul=False) (SomeString.__init__ default)"
                );
            }
            let joined = union(&cells[0], &s_new).unwrap_or_else(|e| {
                panic!("{name}: str-family Input must union with String::new(): {e}")
            });
            assert!(
                matches!(joined, SomeValue::String(_)),
                "{name}: str-family Input ∪ String::new() must stay SomeString, got {joined:?}"
            );
        }
    }

    #[test]
    fn derive_subject_inputcells_seeds_cow_str_class_root_as_somestring() {
        // `Option::map` mergeinputargs slot 0 is the Cow payload. A
        // `from_utf8_lossy` dest is already SomeString (`stamp_as_rstr_str`);
        // the classdef instance of `borrow::Cow<str>` must seed the same
        // shell (`unicodehelper.py str_decode_utf8`).
        use crate::annotator::model::{SomeString, union};
        let s_new = SomeValue::String(SomeString::new(false, false));
        for (name, ty, class_root) in [
            (
                "class_root",
                ValueType::Ref(Some("borrow::Cow<str>".to_string())),
                Some("borrow::Cow<str>".to_string()),
            ),
            (
                "payload_only",
                ValueType::Ref(Some("borrow::Cow<str>".to_string())),
                None,
            ),
            (
                "bytes_stays_instance",
                ValueType::Ref(Some("borrow::Cow<[u8]>".to_string())),
                Some("borrow::Cow<[u8]>".to_string()),
            ),
        ] {
            let mut graph = LegacyGraph::new(name);
            let entry = graph.startblock;
            let var = graph
                .push_op_var(
                    entry,
                    OpKind::Input {
                        name: "s".to_string(),
                        ty,
                        class_root,
                        param: None,
                    },
                    true,
                )
                .unwrap();
            graph.push_inputarg_var(entry, var);
            let cells = derive_subject_inputcells(&graph, None)
                .expect("Cow Input must project to a definite SomeValue cell");
            assert_eq!(cells.len(), 1);
            if name == "bytes_stays_instance" {
                assert!(
                    matches!(cells[0], SomeValue::Instance(_)),
                    "{name}: Cow<[u8]> stays Instance, got {:?}",
                    cells[0]
                );
                continue;
            }
            let SomeValue::String(_) = &cells[0] else {
                panic!(
                    "{name}: Cow<str> Input must seed SomeString, got {:?}",
                    cells[0]
                );
            };
            let joined = union(&cells[0], &s_new).unwrap_or_else(|e| {
                panic!("{name}: Cow<str> Input must union with String::new(): {e}")
            });
            assert!(
                matches!(joined, SomeValue::String(_)),
                "{name}: Cow<str> Input ∪ String::new() must stay SomeString, got {joined:?}"
            );
        }
    }

    #[test]
    fn derive_subject_inputcells_seeds_raw_ptr_to_str_as_nullable_somestring() {
        for (name, ty, class_root, expect_none) in [
            (
                "raw_utf8str",
                ValueType::Str,
                Some("*mut unicodeobject::Utf8Str".to_string()),
                true,
            ),
            (
                "raw_string",
                ValueType::Ref(Some("string::String".to_string())),
                Some("*mut string::String".to_string()),
                true,
            ),
            (
                "owned_string",
                ValueType::Ref(Some("string::String".to_string())),
                Some("string::String".to_string()),
                false,
            ),
            ("borrowed_str", ValueType::Str, None, false),
        ] {
            let mut graph = LegacyGraph::new(name);
            let entry = graph.startblock;
            let var = graph
                .push_op_var(
                    entry,
                    OpKind::Input {
                        name: "s".to_string(),
                        ty,
                        class_root,
                        param: None,
                    },
                    true,
                )
                .unwrap();
            graph.push_inputarg_var(entry, var);
            let cells = derive_subject_inputcells(&graph, None)
                .expect("str-family Input must project to a definite SomeValue cell");
            assert_eq!(cells.len(), 1);
            let SomeValue::String(s) = &cells[0] else {
                panic!("{name}: must seed SomeString, got {:?}", cells[0]);
            };
            assert_eq!(
                s.inner.can_be_none, expect_none,
                "{name}: can_be_None={expect_none}"
            );
        }
    }

    #[test]
    fn derive_subject_inputcells_seeds_niche_option_instance_as_nullable() {
        let (layouts, _ids) = crate::test_support::gc_layout_table_for(&["pyobject::PyObject"]);
        let bk = Rc::new(Bookkeeper::new());
        bk.set_struct_layouts(layouts);
        let mut graph = LegacyGraph::new("takes_opt_instance");
        let entry = graph.startblock;
        let var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "opt".to_string(),
                    ty: ValueType::Ref(None),
                    class_root: Some("Option<&pyobject::PyObject>".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, var);
        let cells = derive_subject_inputcells(&graph, Some(&bk))
            .expect("niche Option of a GC instance must project");
        assert_eq!(cells.len(), 1);
        let SomeValue::Instance(s) = &cells[0] else {
            panic!("must seed SomeInstance, got {:?}", cells[0]);
        };
        assert!(
            s.can_be_none,
            "niche Option of a GC instance is SomeInstance(can_be_None=True)"
        );
    }

    #[test]
    fn derive_subject_inputcells_seeds_niche_option_string_as_nullable() {
        for (name, ty, class_root) in [
            (
                "opt_heap_string",
                ValueType::Ref(Some("string::String".to_string())),
                Some("Option<string::String>".to_string()),
            ),
            (
                "opt_rstr",
                ValueType::Str,
                Some("Option<unicodeobject::Utf8Str>".to_string()),
            ),
            (
                "opt_cow_str",
                ValueType::Str,
                Some("Option<borrow::Cow<str>>".to_string()),
            ),
            (
                "opt_cow_static",
                ValueType::Str,
                Some("option::Option<Cow<'static, str>>".to_string()),
            ),
        ] {
            let mut graph = LegacyGraph::new(name);
            let entry = graph.startblock;
            let var = graph
                .push_op_var(
                    entry,
                    OpKind::Input {
                        name: "opt".to_string(),
                        ty,
                        class_root,
                        param: None,
                    },
                    true,
                )
                .unwrap();
            graph.push_inputarg_var(entry, var);
            let cells = derive_subject_inputcells(&graph, None)
                .expect("niche Option of a GC string must project");
            assert_eq!(cells.len(), 1);
            let SomeValue::String(s) = &cells[0] else {
                panic!("{name}: must seed SomeString, got {:?}", cells[0]);
            };
            assert!(
                s.inner.can_be_none,
                "{name}: niche Option of a GC string is SomeString(can_be_None=True)"
            );
        }
    }

    #[test]
    fn derive_subject_inputcells_seeds_raw_ptr_to_instance_as_nullable() {
        let (layouts, _ids) = crate::test_support::gc_layout_table_for(&[
            "pyobject::PyObject",
            "PyObject",
            "foo::bar_state",
            "bar_state",
        ]);
        let bk = Rc::new(Bookkeeper::new());
        bk.set_struct_layouts(layouts);
        for (name, class_root, expect_none) in [
            (
                "raw_pyobject",
                Some("*mut pyobject::PyObject".to_string()),
                true,
            ),
            (
                "lowercase_declared",
                Some("*mut foo::bar_state".to_string()),
                true,
            ),
            (
                "owned_pyobject",
                Some("pyobject::PyObject".to_string()),
                false,
            ),
        ] {
            let mut graph = LegacyGraph::new(name);
            let entry = graph.startblock;
            let var = graph
                .push_op_var(
                    entry,
                    OpKind::Input {
                        name: "obj".to_string(),
                        ty: ValueType::Ref(None),
                        class_root,
                        param: None,
                    },
                    true,
                )
                .unwrap();
            graph.push_inputarg_var(entry, var);
            let cells = derive_subject_inputcells(&graph, Some(&bk))
                .expect("instance Input must project to a definite SomeValue cell");
            assert_eq!(cells.len(), 1);
            let crate::annotator::model::SomeValue::Instance(s) = &cells[0] else {
                panic!("{name}: must seed SomeInstance, got {:?}", cells[0]);
            };
            assert_eq!(
                s.can_be_none, expect_none,
                "{name}: can_be_None={expect_none}"
            );
        }
    }

    #[test]
    fn runtime_self_is_not_inferred_from_registered_frozen_instances() {
        use std::collections::HashMap;

        let (layouts, _ids) = crate::test_support::gc_layout_table_for(&["Q2ExecCtx"]);
        let bk = Rc::new(Bookkeeper::new());
        bk.set_struct_layouts(layouts);
        let interned = bk.intern_class_by_qualname("Q2ExecCtx");
        bk.set_freeze_classes(HashMap::from([("Q2ExecCtx".to_string(), true)]));
        let mut fields = crate::front::StructFieldRegistry::default();
        fields.fields.insert(
            "Q2ExecCtx".into(),
            vec![("topframeref".into(), "i64".into())],
        );
        bk.set_struct_fields(Rc::new(fields));
        let classdef = bk.getuniqueclassdef(&interned).unwrap();
        let mut supplied = None;
        for count in 0..=2 {
            if count > 0 {
                let s = bk
                    .intern_prebuilt_instance(0x4000 + count * 0x100, &classdef)
                    .unwrap();
                supplied.get_or_insert(s);
            }
            for (name, root) in [
                ("self", "*mut Q2ExecCtx"),
                ("self", "Q2ExecCtx"),
                ("ec", "Q2ExecCtx"),
            ] {
                let mut graph = LegacyGraph::new("force_all_frames");
                let entry = graph.startblock;
                let var = graph
                    .push_op_var(
                        entry,
                        OpKind::Input {
                            name: name.into(),
                            ty: ValueType::Ref(Some(root.into())),
                            class_root: Some(root.into()),
                            param: None,
                        },
                        true,
                    )
                    .unwrap();
                graph.push_inputarg_var(entry, var.clone());
                let cells = derive_subject_inputcells(&graph, Some(&bk)).unwrap();
                assert!(
                    matches!(&cells[0], crate::annotator::model::SomeValue::Instance(_)),
                    "{count} prebuilts, {name}: live argument stays an instance: {:?}",
                    cells[0]
                );
                if let Some(s) = &supplied {
                    *var.annotation.borrow_mut() = Some(Rc::new(s.clone()));
                    let actual = derive_subject_inputcells(&graph, Some(&bk)).unwrap();
                    assert_eq!(actual[0], *s, "the supplied PBC remains authoritative");
                }
            }
        }
    }

    #[test]
    fn derive_subject_inputcells_undeclared_raw_ptr_is_nullable() {
        let bk = Rc::new(Bookkeeper::new());
        for (name, class_root) in [
            ("mut_undeclared", "*mut SomeUndeclared"),
            ("const_undeclared", "*const SomeUndeclared"),
        ] {
            let mut graph = LegacyGraph::new(name);
            let entry = graph.startblock;
            let var = graph
                .push_op_var(
                    entry,
                    OpKind::Input {
                        name: "obj".to_string(),
                        ty: ValueType::Ref(None),
                        class_root: Some(class_root.to_string()),
                        param: None,
                    },
                    true,
                )
                .unwrap();
            graph.push_inputarg_var(entry, var);
            let cells = derive_subject_inputcells(&graph, Some(&bk))
                .expect("undeclared raw pointer still seeds a Ref shell");
            let SomeValue::Instance(s) = &cells[0] else {
                panic!("{name}: must seed SomeInstance, got {:?}", cells[0]);
            };
            assert!(
                s.classdef.is_none(),
                "{name}: undeclared pointee is not classed"
            );
            assert!(
                s.can_be_none,
                "{name}: a raw pointer with no harvested layout stays nullable"
            );
        }
    }

    #[test]
    fn derive_subject_inputcells_keeps_non_option_instance_non_none() {
        let mut graph = LegacyGraph::new("takes_instance");
        let entry = graph.startblock;
        let var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "obj".to_string(),
                    ty: ValueType::Ref(None),
                    class_root: Some("pyobject::PyObject".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, var);
        let cells = derive_subject_inputcells(&graph, None)
            .expect("non-Option instance Input must project");
        let SomeValue::Instance(s) = &cells[0] else {
            panic!("must seed SomeInstance, got {:?}", cells[0]);
        };
        assert!(
            !s.can_be_none,
            "a peeled pyobject::PyObject Input stays can_be_None=False"
        );
    }

    #[test]
    fn derive_subject_inputcells_projects_each_typed_input_op() {
        let mut graph = LegacyGraph::new("subject");
        let entry = graph.startblock;
        let x_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "x".to_string(),
                    ty: ValueType::Int,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        let y_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "y".to_string(),
                    ty: ValueType::Float,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        let z_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "z".to_string(),
                    ty: ValueType::Ref(None),
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, x_var);
        graph.push_inputarg_var(entry, y_var);
        graph.push_inputarg_var(entry, z_var);

        let cells = derive_subject_inputcells(&graph, None)
            .expect("typed Input ops must project to definite SomeValue cells");
        assert_eq!(cells.len(), 3);
        assert!(
            matches!(cells[0], SomeValue::Integer(_)),
            "x: Int -> SomeInteger, got {:?}",
            cells[0],
        );
        assert!(
            matches!(cells[1], SomeValue::Float(_)),
            "y: Float -> SomeFloat, got {:?}",
            cells[1],
        );
        assert!(
            matches!(cells[2], SomeValue::Instance(_)),
            "z: Ref -> SomeInstance(classdef=None), got {:?}",
            cells[2],
        );
    }

    #[test]
    fn derive_subject_inputcells_seeds_fn_ptr_int_input_as_impossible() {
        let mut graph = LegacyGraph::new("takes_fn");
        let entry = graph.startblock;
        let f_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "func".to_string(),
                    ty: ValueType::Int,
                    class_root: Some("fn".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, f_var);

        let cells = derive_subject_inputcells(&graph, None)
            .expect("fn-pointer Input must project to a definite SomeValue cell");
        assert_eq!(cells.len(), 1);
        assert!(
            matches!(cells[0], SomeValue::Impossible),
            "Int + class_root fn must seed Impossible, got {:?}",
            cells[0],
        );
    }

    #[test]
    fn derive_subject_inputcells_seeds_fn_def_ref_input_as_impossible() {
        let mut graph = LegacyGraph::new("takes_fn_item");
        let entry = graph.startblock;
        let f_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "f".to_string(),
                    ty: ValueType::Ref(None),
                    class_root: Some("fn".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, f_var);

        let cells = derive_subject_inputcells(&graph, None)
            .expect("FnDef Ref Input must project to a definite SomeValue cell");
        assert_eq!(cells.len(), 1);
        assert!(
            matches!(cells[0], SomeValue::Impossible),
            "Ref + class_root fn must seed Impossible, got {:?}",
            cells[0],
        );
    }

    #[test]
    fn derive_subject_inputcells_seeds_ccharp_unsigned_input_as_someptr() {
        let mut graph = LegacyGraph::new("takes_window");
        let entry = graph.startblock;
        let p_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "data".to_string(),
                    ty: ValueType::Unsigned,
                    class_root: Some("CCHARP".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, p_var);

        let cells = derive_subject_inputcells(&graph, None)
            .expect("CCHARP window-data Input must project to a definite SomeValue cell");
        assert_eq!(cells.len(), 1);
        assert!(
            matches!(cells[0], SomeValue::Ptr(_)),
            "Unsigned + class_root CCHARP must seed SomePtr(CCHARP), got {:?}",
            cells[0],
        );
    }

    #[test]
    fn derive_subject_inputcells_seeds_mut_bool_cell_ptr_as_carrayptr() {
        use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
        use crate::translator::rtyper::lltypesystem::rffi::CArrayPtr;

        let mut graph = LegacyGraph::new("takes_bool_cell");
        let entry = graph.startblock;
        let p_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "p".to_string(),
                    ty: ValueType::Int,
                    class_root: Some("*mut bool".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, p_var);

        let cells = derive_subject_inputcells(&graph, None)
            .expect("*mut bool Input must project to a definite SomeValue cell");
        assert_eq!(cells.len(), 1);
        let SomeValue::Ptr(ptr) = &cells[0] else {
            panic!(
                "Int + class_root *mut bool must seed SomePtr(CArrayPtr(Bool)), got {:?}",
                cells[0]
            );
        };
        assert_eq!(
            LowLevelType::Ptr(Box::new(ptr.ll_ptrtype.clone())),
            CArrayPtr(LowLevelType::Bool),
        );
    }

    #[test]
    fn derive_subject_inputcells_seeds_gcrefopaque_ref_input_as_someptr() {
        let mut graph = LegacyGraph::new("takes_gcref");
        let entry = graph.startblock;
        let p_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "root".to_string(),
                    ty: ValueType::Ref(None),
                    class_root: Some("header::GCREFOpaque".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, p_var);

        let cells = derive_subject_inputcells(&graph, None)
            .expect("GCREFOpaque argument Input must project to a definite SomeValue cell");
        assert_eq!(cells.len(), 1);
        assert!(
            matches!(cells[0], SomeValue::Ptr(_)),
            "Ref + class_root GCREFOpaque must seed SomePtr(GCREF), got {:?}",
            cells[0],
        );
    }

    #[test]
    fn derive_subject_inputcells_seeds_ccharp_ref_input_as_someptr() {
        let mut graph = LegacyGraph::new("takes_ccharp");
        let entry = graph.startblock;
        let p_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "cp".to_string(),
                    ty: ValueType::Ref(None),
                    class_root: Some("CCHARP".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, p_var);

        let cells = derive_subject_inputcells(&graph, None)
            .expect("CCHARP argument Input must project to a definite SomeValue cell");
        assert_eq!(cells.len(), 1);
        assert!(
            matches!(cells[0], SomeValue::Ptr(_)),
            "Ref + class_root CCHARP must seed SomePtr(CCHARP), got {:?}",
            cells[0],
        );
    }

    #[test]
    fn derive_subject_inputcells_seeds_transparent_scalar_ref_as_unsigned() {
        use crate::translator::rtyper::lltypesystem::lltype::GcKind;

        let owner = "eval::ScalarWrapper";
        let owner_id = majit_ir::descr::StructId::from_canonical(owner);
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (owner.to_string(), Some(owner_id)),
            ]));

        let mut graph = LegacyGraph::new("live");
        let entry = graph.startblock;
        let receiver = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "self".to_string(),
                    ty: ValueType::Ref(None),
                    class_root: Some(owner.to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, receiver);

        let bk = Rc::new(Bookkeeper::new());
        let mut fields = crate::front::StructFieldRegistry::default();
        fields.fields.insert(
            owner.to_string(),
            vec![("depth".to_string(), "usize".to_string())],
        );
        fields.raw_word_owners.insert(owner.to_string());
        fields
            .transparent_scalar_kinds
            .insert(owner.to_string(), ValueType::Unsigned);
        bk.set_struct_fields(Rc::new(fields));

        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            owner_id,
            crate::call::StructLayout {
                size: 8,
                align: 8,
                gckind: GcKind::Raw,
                repr_transparent: false,
                fields: vec![crate::call::StructFieldLayout {
                    name: "depth".into(),
                    offset: 0,
                    size: 8,
                    flag: majit_ir::descr::ArrayFlag::Unsigned,
                    field_type: majit_ir::value::Type::Int,
                    rank: None,
                }],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        bk.set_struct_layouts(cc.struct_layouts_handle());

        let cells = derive_subject_inputcells(&graph, Some(&bk))
            .expect("transparent-scalar Ref input must seed");
        let SomeValue::Integer(i) = &cells[0] else {
            panic!(
                "Ref + transparent scalar class_root must seed the inner word, got {:?}",
                cells[0]
            );
        };
        assert!(i.unsigned, "ScalarWrapper.depth is usize");
        assert!(
            bk.raw_struct_ptr_annotation(owner).is_none(),
            "a transparent scalar must not mint SomePtr of the wrapper"
        );
    }

    #[test]
    fn derive_subject_inputcells_seeds_transparent_scalar_int_as_unsigned() {
        let owner = "eval::ScalarWrapper";
        let mut graph = LegacyGraph::new("from_raw_user");
        let entry = graph.startblock;
        let anchor = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "anchor".to_string(),
                    ty: ValueType::Int,
                    class_root: Some(owner.to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, anchor);

        let bk = Rc::new(Bookkeeper::new());
        let mut fields = crate::front::StructFieldRegistry::default();
        fields
            .transparent_scalar_kinds
            .insert(owner.to_string(), ValueType::Unsigned);
        bk.set_struct_fields(Rc::new(fields));

        let cells = derive_subject_inputcells(&graph, Some(&bk))
            .expect("transparent-scalar Int input must seed");
        let SomeValue::Integer(i) = &cells[0] else {
            panic!(
                "Int + transparent scalar class_root must seed the inner word, got {:?}",
                cells[0]
            );
        };
        assert!(i.unsigned, "ScalarWrapper.depth is usize");
    }

    #[test]
    fn derive_subject_inputcells_seeds_option_fn_int_input_as_someptr() {
        use crate::translator::rtyper::lltypesystem::lltype::PtrTarget;
        let mut graph = LegacyGraph::new("takes_option_fn");
        let entry = graph.startblock;
        let f_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "func".to_string(),
                    ty: ValueType::Int,
                    class_root: Some("Option<fn>".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, f_var);

        let cells = derive_subject_inputcells(&graph, None)
            .expect("Option<fn> Input must project to a definite SomeValue cell");
        assert_eq!(cells.len(), 1);
        match &cells[0] {
            SomeValue::Ptr(p) => assert!(
                matches!(p.ll_ptrtype.TO, PtrTarget::Func(_)),
                "Int + class_root Option<fn> must seed SomePtr(FuncType), got {:?}",
                cells[0],
            ),
            other => {
                panic!("Int + class_root Option<fn> must seed SomePtr(FuncType), got {other:?}")
            }
        }
    }

    #[test]
    fn fn_ptr_input_seed_profilefunc_family_is_nullable_pbc() {
        use crate::annotator::description::{DescEntry, FunctionDesc};
        use crate::flowspace::argument::Signature;
        use crate::translator::rtyper::lltypesystem::lltype::PtrTarget;

        let bk = Rc::new(Bookkeeper::new());
        let desc = Rc::new(RefCell::new(FunctionDesc::new(
            bk.clone(),
            None,
            "hook_a",
            Signature::new(Vec::<String>::new(), None, None),
            None,
            None,
        )));
        bk.set_profilefunc_family(
            vec![DescEntry::function(desc)],
            vec!["hook_a".into()],
            vec!["Option<fn(i64) -> i64>".into(), "fn(i64) -> i64".into()],
        );

        let seeded = fn_ptr_input_seed("option::Option<fn(i64) -> i64>", None, Some(bk.as_ref()))
            .expect("expanded ProfileFunc Option<fn> spelling seeds");
        let SomeValue::PBC(pbc) = seeded else {
            panic!("ProfileFunc Option<fn> seeds SomePBC, got {seeded:?}");
        };
        assert!(
            pbc.can_be_none,
            "executioncontext.py profilefunc is SomePBC.noneify"
        );
        assert_eq!(pbc.descriptions.len(), 1);

        let generic = fn_ptr_input_seed("Option<fn()>", None, Some(bk.as_ref()))
            .expect("unrelated Option<fn> still seeds");
        match generic {
            SomeValue::Ptr(p) => assert!(
                matches!(p.ll_ptrtype.TO, PtrTarget::Func(_)),
                "unrelated Option<fn> stays SomePtr(FuncType), got {p:?}"
            ),
            other => panic!("unrelated Option<fn> stays SomePtr, got {other:?}"),
        }
    }

    #[test]
    fn stamp_fn_ptr_legacy_dests_option_fn_input_is_ptr_functype() {
        use crate::translator::rtyper::lltypesystem::lltype::PtrTarget;
        for class_root in ["Option<fn>", "Option<fn() -> i64>"] {
            let mut graph = LegacyGraph::new("takes_option_fn");
            let entry = graph.startblock;
            let f_var = graph
                .push_op_var(
                    entry,
                    OpKind::Input {
                        name: "func".to_string(),
                        ty: ValueType::Int,
                        class_root: Some(class_root.to_string()),
                        param: None,
                    },
                    true,
                )
                .unwrap();
            graph.push_inputarg_var(entry, f_var.clone());
            stamp_fn_ptr_legacy_dests(&graph);
            match f_var.concretetype() {
                Some(LowLevelType::Ptr(ref p)) if matches!(p.TO, PtrTarget::Func(_)) => {}
                other => panic!("{class_root} Input stamps Ptr(FuncType), got {other:?}"),
            }
        }
    }

    #[test]
    fn derive_subject_inputcells_prefers_source_root_over_legacy_shell() {
        let mut graph = LegacyGraph::new("set_locals_w");
        let entry = graph.startblock;
        let value = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "value".to_string(),
                    ty: ValueType::Ref(None),
                    class_root: Some("PyObject".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, value.clone());

        // Transitional legacy annotation loses the pointee class.  The
        // source Input still says PyObjectRef, corresponding to W_Root in
        // PyPy, and must be the authoritative initial cell.
        setbinding(&value, ValueType::Ref(None));
        let bk = Rc::new(Bookkeeper::new());
        let mut fields = crate::front::StructFieldRegistry::default();
        fields.fields.insert(
            "PyObject".to_string(),
            vec![("type_ptr".to_string(), "usize".to_string())],
        );
        bk.set_struct_fields(Rc::new(fields));

        let cells = derive_subject_inputcells(&graph, Some(&bk))
            .expect("source-typed PyObject input must seed a concrete class");
        let SomeValue::Instance(value) = &cells[0] else {
            panic!("PyObjectRef must seed SomeInstance, got {:?}", cells[0])
        };
        let classdef = value
            .classdef
            .as_ref()
            .expect("source class_root must replace the classdef-less legacy shell");
        assert_eq!(classdef.borrow().name, "PyObject");
    }

    /// `PYPYJIT_RED_TYPES` spells the bare leaf `PyFrame`. When
    /// `harden_duplicate_leaf_metadata` withdraws that alias, the
    /// registry keeps only `pyframe::PyFrame`. `bindinputargs` must still
    /// seed the ClassDef so portal `setattr("last_instr")` is not
    /// classdef-less (`unaryop.py`).
    #[test]
    fn derive_subject_inputcells_seeds_bare_pypyjit_red_type_from_qualified_key() {
        crate::local_crates::with_local_crate_root("pyre_interpreter", || {
            let mut graph = LegacyGraph::new("pypyjit_red_type");
            let entry = graph.startblock;
            let frame = graph
                .push_op_var(
                    entry,
                    OpKind::Input {
                        name: "frame".to_string(),
                        ty: ValueType::Ref(None),
                        class_root: Some("PyFrame".to_string()),
                        param: None,
                    },
                    true,
                )
                .unwrap();
            graph.push_inputarg_var(entry, frame);
            graph.access_directly_inputs = Some(vec![graph.block(entry).inputargs[0].id()]);

            let bk = Rc::new(Bookkeeper::new());
            let mut fields = crate::front::StructFieldRegistry::default();
            let rows = vec![
                ("last_instr".to_string(), "i64".to_string()),
                ("pycode".to_string(), "usize".to_string()),
            ];
            fields
                .fields
                .insert("pyframe::PyFrame".to_string(), rows.clone());
            fields
                .fields
                .insert("pyre_interpreter::pyframe::PyFrame".to_string(), rows);
            bk.set_struct_fields(Rc::new(fields));

            let cells = derive_subject_inputcells(&graph, Some(&bk))
                .expect("bare PyFrame red-type must resolve the qualified registry key");
            let SomeValue::Instance(value) = &cells[0] else {
                panic!("portal red must seed SomeInstance, got {:?}", cells[0])
            };
            let classdef = value
                .classdef
                .as_ref()
                .expect("withdrawn-leaf PyFrame must not stay classdef-less");
            assert!(
                classdef.borrow().attrs.contains_key("last_instr"),
                "PyFrame.last_instr must be projected so setattr can locate it"
            );
            assert_eq!(value.flags.get("access_directly"), Some(&true));
        });
    }

    #[test]
    fn derive_subject_inputcells_seeds_suffixed_range_from_template_rows() {
        // Harvest registers the extracted `RangeInclusive` decl. A spec
        // graph paints `RangeInclusive<i64>` (`getuniqueclassdef`). The
        // template rows plus `instantiate_field_spelling` are that class.
        let mut graph = LegacyGraph::new("start_bound");
        let entry = graph.startblock;
        let recv = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "self".to_string(),
                    ty: ValueType::Ref(None),
                    class_root: Some("RangeInclusive<i64>".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, recv);

        let bk = Rc::new(Bookkeeper::new());
        let mut fields = crate::front::StructFieldRegistry::default();
        let rows = vec![
            ("start".to_string(), "??TypeVar#0".to_string()),
            ("end".to_string(), "??TypeVar#0".to_string()),
            ("exhausted".to_string(), "bool".to_string()),
        ];
        fields
            .fields
            .insert("core::ops::range::RangeInclusive".to_string(), rows.clone());
        fields.fields.insert("RangeInclusive".to_string(), rows);
        fields.note_foreign_body_crate_root("core");
        bk.set_struct_fields(Rc::new(fields));

        let cells = derive_subject_inputcells(&graph, Some(&bk))
            .expect("suffixed RangeInclusive must seed from template rows");
        let SomeValue::Instance(value) = &cells[0] else {
            panic!(
                "RangeInclusive<i64> must seed SomeInstance, got {:?}",
                cells[0]
            )
        };
        let classdef = value
            .classdef
            .as_ref()
            .expect("template field_rows must intern RangeInclusive<i64>");
        let start = classdef
            .borrow()
            .attrs
            .get("start")
            .expect("start attr projected")
            .s_value
            .clone();
        assert!(
            matches!(start, SomeValue::Integer(_)),
            "??TypeVar#0 on RangeInclusive<i64> must become i64, got {start:?}"
        );
    }

    #[test]
    fn derive_subject_inputcells_seeds_char_int_input_as_somechar() {
        let mut graph = LegacyGraph::new("new");
        let entry = graph.startblock;
        let start = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "start".to_string(),
                    ty: ValueType::Int,
                    class_root: Some("char".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, start);

        let cells = derive_subject_inputcells(&graph, None)
            .expect("char Int input must seed SomeUnicodeCodePoint");
        assert!(
            matches!(cells[0], SomeValue::UnicodeCodePoint(_)),
            "char class_root on Int must seed SomeUnicodeCodePoint, got {:?}",
            cells[0]
        );
    }

    #[test]
    fn derive_subject_inputcells_does_not_seed_suffixed_nonsplit_from_template_rows() {
        // Broad `field_rows` knownness seeded every suffixed root whose
        // template had rows (closures, Option) and union-failed their
        // `call_once`. Only the split-struct set reads template rows.
        let mut graph = LegacyGraph::new("call_once");
        let entry = graph.startblock;
        let recv = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "self".to_string(),
                    ty: ValueType::Ref(None),
                    class_root: Some("Foo<i64>".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, recv);

        let bk = Rc::new(Bookkeeper::new());
        let mut fields = crate::front::StructFieldRegistry::default();
        fields.fields.insert(
            "Foo".to_string(),
            vec![("x".to_string(), "i64".to_string())],
        );
        bk.set_struct_fields(Rc::new(fields));

        let cells =
            derive_subject_inputcells(&graph, Some(&bk)).expect("Foo<i64> still seeds a Ref shell");
        let SomeValue::Instance(value) = &cells[0] else {
            panic!("Foo<i64> must seed SomeInstance, got {:?}", cells[0])
        };
        assert!(
            value.classdef.is_none(),
            "nonsplit template rows must not intern Foo<i64>"
        );
    }

    /// Crate-stripped Input intern spelling after promote dropped the
    /// stripped harvest key and left the crate-prefixed key plus the
    /// bare leaf. `lookup_fields` unique-suffix is ambiguous; intern
    /// still seeds the ClassDef.
    #[test]
    fn derive_subject_inputcells_seeds_crate_prefixed_utf8str_as_somestring() {
        let mut graph = LegacyGraph::new("ll_stringslice_startstop");
        let entry = graph.startblock;
        let recv = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "s".to_string(),
                    ty: ValueType::Ref(None),
                    class_root: Some("pyre_object::unicodeobject::Utf8Str".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, recv);

        let bk = Rc::new(Bookkeeper::new());
        let mut fields = crate::front::StructFieldRegistry::default();
        fields.fields.insert(
            "pyre_object::unicodeobject::Utf8Str".to_string(),
            vec![
                ("hash".to_string(), "i64".to_string()),
                ("length".to_string(), "i64".to_string()),
            ],
        );
        bk.set_struct_fields(Rc::new(fields));

        let cells = derive_subject_inputcells(&graph, Some(&bk))
            .expect("crate-prefixed Utf8Str must seed a definite cell");
        assert!(
            matches!(cells[0], SomeValue::String(_)),
            "Utf8Str harvest rows must seed SomeString, got {:?}",
            cells[0]
        );
    }

    #[test]
    fn derive_subject_inputcells_interns_crate_stripped_against_crate_prefixed_harvest() {
        let mut graph = LegacyGraph::new("getitem_str");
        let entry = graph.startblock;
        let recv = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "self".to_string(),
                    ty: ValueType::Ref(None),
                    class_root: Some("celldict::ModuleDictStrategy".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, recv);

        let bk = Rc::new(Bookkeeper::new());
        let mut fields = crate::front::StructFieldRegistry::default();
        let rows = vec![
            ("storage".to_string(), "ModuleDictStorage".to_string()),
            ("owner".to_string(), "i64".to_string()),
        ];
        fields.fields.insert(
            "pyre_object::celldict::ModuleDictStrategy".to_string(),
            rows.clone(),
        );
        fields.fields.insert("ModuleDictStrategy".to_string(), rows);
        bk.set_struct_fields(Rc::new(fields));

        let cells = derive_subject_inputcells(&graph, Some(&bk))
            .expect("crate-stripped ModuleDictStrategy must intern");
        let SomeValue::Instance(value) = &cells[0] else {
            panic!(
                "ModuleDictStrategy must seed SomeInstance, got {:?}",
                cells[0]
            )
        };
        let classdef = value
            .classdef
            .as_ref()
            .expect("crate-prefixed harvest must intern ModuleDictStrategy");
        assert!(
            classdef.borrow().attrs.contains_key("storage"),
            "intern must project crate-prefixed rows onto the crate-stripped ClassDef"
        );
    }

    #[test]
    fn derive_subject_inputcells_seeds_a_tuple_input_as_sometuple() {
        let mut graph = LegacyGraph::new("closure::call_once");
        let entry = graph.startblock;
        let args = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "args".to_string(),
                    ty: ValueType::Ref(None),
                    class_root: Some("Tuple<i64,f64>".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, args);
        let bk = Rc::new(Bookkeeper::new());
        // The shape is also a registered positional class; the tuple arm
        // must win over its nominal classdef.
        let mut fields = crate::front::StructFieldRegistry::default();
        fields.fields.insert(
            "Tuple<i64,f64>".to_string(),
            vec![
                ("__pos_0".to_string(), "i64".to_string()),
                ("__pos_1".to_string(), "f64".to_string()),
            ],
        );
        bk.set_struct_fields(Rc::new(fields));

        let cells =
            derive_subject_inputcells(&graph, Some(&bk)).expect("a tuple-shaped input must seed");
        let SomeValue::Tuple(tuple) = &cells[0] else {
            panic!("a Tuple<..> input must seed SomeTuple, got {:?}", cells[0])
        };
        assert_eq!(tuple.items.len(), 2);
        assert!(matches!(tuple.items[0], SomeValue::Integer(_)));
        assert!(matches!(tuple.items[1], SomeValue::Float(_)));
    }

    #[test]
    fn derive_subject_inputcells_seeds_ref_of_raw_struct_as_someptr() {
        use crate::translator::rtyper::lltypesystem::lltype::{GcKind, PtrTarget};

        let owner = "rawref::Scope";
        let owner_id = majit_ir::descr::StructId::from_canonical(owner);
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (owner.to_string(), Some(owner_id)),
            ]));

        let mut graph = LegacyGraph::new("scope_get");
        let entry = graph.startblock;
        let receiver = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "scope".to_string(),
                    ty: ValueType::Ref(None),
                    class_root: Some(owner.to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, receiver);

        let bk = Rc::new(Bookkeeper::new());
        let mut fields = crate::front::StructFieldRegistry::default();
        fields.fields.insert(
            owner.to_string(),
            vec![("save_point".to_string(), "usize".to_string())],
        );
        fields.raw_word_owners.insert(owner.to_string());
        bk.set_struct_fields(Rc::new(fields));

        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            owner_id,
            crate::call::StructLayout {
                size: 8,
                align: 8,
                gckind: GcKind::Raw,
                repr_transparent: false,
                fields: vec![crate::call::StructFieldLayout {
                    name: "save_point".into(),
                    offset: 0,
                    size: 8,
                    flag: majit_ir::descr::ArrayFlag::Unsigned,
                    field_type: majit_ir::value::Type::Int,
                    rank: None,
                }],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        bk.set_struct_layouts(cc.struct_layouts_handle());

        let cells =
            derive_subject_inputcells(&graph, Some(&bk)).expect("&RawStruct input must seed");
        let SomeValue::Ptr(ptr) = &cells[0] else {
            panic!("&RawStruct must seed SomePtr, got {:?}", cells[0]);
        };
        let PtrTarget::Struct(st) = &ptr.ll_ptrtype.TO else {
            panic!("raw Ref input must point at a Struct");
        };
        assert_eq!(st._name, owner);
        assert_eq!(st._gckind, GcKind::Raw);

        // The same struct constructed inside a graph must select PtrRepr,
        // just like a caller-supplied pointer (`lltype.py ann_malloc`).
        let mut ctor_graph = LegacyGraph::new("scope_new");
        let value = ctor_graph
            .push_op_var(
                ctor_graph.startblock,
                OpKind::Call {
                    target: crate::model::CallTarget::synthetic_transparent_ctor(owner),
                    args: Vec::new(),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        ctor_graph.set_return(ctor_graph.startblock, Some(value.clone()));
        let registry = CallRegistry::new(bk);
        let (typed, _) = crate::translator::rtyper::cutover::specialize_legacy_graph_with_registry_returning_value_to_var(
            &ctor_graph, &registry,
        ).expect("raw struct constructor must annotate and rtype");
        let lltype = typed[&value].concretetype().expect("typed constructor");
        assert_eq!(
            crate::model::getkind(&lltype),
            crate::model::ConcreteType::Signed
        );
        assert!(matches!(lltype, LowLevelType::Ptr(ref ptr) if ptr.TO._gckind() == GcKind::Raw));
    }

    #[test]
    fn derive_subject_inputcells_seeds_typed_items_block_as_gcarray_ptr() {
        use crate::translator::rtyper::lltypesystem::lltype::PtrTarget;

        let owner = "lltypesystem::rlist::TypedItemsBlock";
        let mut graph = LegacyGraph::new("typed_items_block_capacity");
        let entry = graph.startblock;
        let receiver = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "block".to_string(),
                    ty: ValueType::Ref(None),
                    class_root: Some(owner.to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, receiver);

        let bk = Rc::new(Bookkeeper::new());
        let mut fields = crate::front::StructFieldRegistry::default();
        fields.fields.insert(
            owner.to_string(),
            vec![
                ("capacity".to_string(), "usize".to_string()),
                ("items".to_string(), "[u64; 0]".to_string()),
            ],
        );
        fields.note_declared_gc_name(owner);
        bk.set_struct_fields(Rc::new(fields));

        let cells =
            derive_subject_inputcells(&graph, Some(&bk)).expect("TypedItemsBlock input must seed");
        let SomeValue::Ptr(ptr) = &cells[0] else {
            panic!(
                "TypedItemsBlock must seed SomePtr(GcArray), got {:?}",
                cells[0]
            );
        };
        assert!(
            matches!(ptr.ll_ptrtype.TO, PtrTarget::Array(_)),
            "TypedItemsBlock input must be Ptr(GcArray), got {:?}",
            ptr.ll_ptrtype.TO
        );
    }

    #[test]
    fn derive_subject_inputcells_seeds_typed_items_block_leaf_as_gcarray_ptr() {
        // Registry key is the crate-stripped path; Input class_root is
        // the leaf. `split_struct_template_rows_known` is exact-key, so
        // `known` is false; `_arrayfld` projection still seeds Ptr.
        use crate::translator::rtyper::lltypesystem::lltype::PtrTarget;

        let registry_key = "lltypesystem::rlist::TypedItemsBlock";
        let class_root = "TypedItemsBlock";
        let mut graph = LegacyGraph::new("typed_items_block_capacity");
        let entry = graph.startblock;
        let receiver = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "block".to_string(),
                    ty: ValueType::Ref(None),
                    class_root: Some(class_root.to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, receiver);

        let bk = Rc::new(Bookkeeper::new());
        let mut fields = crate::front::StructFieldRegistry::default();
        fields.fields.insert(
            registry_key.to_string(),
            vec![
                ("capacity".to_string(), "usize".to_string()),
                ("items".to_string(), "[u64; 0]".to_string()),
            ],
        );
        fields.note_declared_gc_name(registry_key);
        bk.set_struct_fields(Rc::new(fields));

        let cells = derive_subject_inputcells(&graph, Some(&bk))
            .expect("leaf TypedItemsBlock input must seed");
        let SomeValue::Ptr(ptr) = &cells[0] else {
            panic!(
                "leaf TypedItemsBlock must seed SomePtr(GcArray), got {:?}",
                cells[0]
            );
        };
        assert!(
            matches!(ptr.ll_ptrtype.TO, PtrTarget::Array(_)),
            "leaf TypedItemsBlock input must be Ptr(GcArray), got {:?}",
            ptr.ll_ptrtype.TO
        );
    }

    #[test]
    fn derive_subject_inputcells_seeds_raw_ptr_typed_items_block_as_gcarray_ptr() {
        // Production Input of `typed_items_block_capacity` is `*mut T`
        // (`tyref_raw_ptr_to_classed_instance_spelling`). ArrayLen of
        // the two-field wrapper does not install a Struct row, so the
        // harvested declared-Gc `{integer, [T; 0]}` still has to seed
        // `SomePtr(GcArray)` (`rptr.py` `PtrRepr.rtype_len`,
        // `rlist.py` `ll_length`).
        use crate::translator::rtyper::lltypesystem::lltype::{GcKind, PtrTarget};

        let owner = "lltypesystem::rlist::TypedItemsBlock";
        let owner_id = majit_ir::descr::StructId::from_canonical(owner);
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (owner.to_string(), Some(owner_id)),
                ("TypedItemsBlock".to_string(), Some(owner_id)),
            ]));

        let mut fields = crate::front::StructFieldRegistry::default();
        fields.fields.insert(
            owner.to_string(),
            vec![
                ("capacity".to_string(), "usize".to_string()),
                ("items".to_string(), "[u64; 0]".to_string()),
            ],
        );
        fields.note_declared_gc_name(owner);
        fields.note_declared_gc_name("TypedItemsBlock");

        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            owner_id,
            crate::call::StructLayout {
                size: 8,
                align: 8,
                gckind: GcKind::Gc,
                repr_transparent: false,
                fields: vec![],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );

        for with_layout in [true, false] {
            for class_root in [
                "*mut TypedItemsBlock",
                "*mut lltypesystem::rlist::TypedItemsBlock",
            ] {
                let mut graph = LegacyGraph::new("typed_items_block_capacity");
                let entry = graph.startblock;
                let receiver = graph
                    .push_op_var(
                        entry,
                        OpKind::Input {
                            name: "block".to_string(),
                            ty: ValueType::Ref(None),
                            class_root: Some(class_root.to_string()),
                            param: None,
                        },
                        true,
                    )
                    .unwrap();
                graph.push_inputarg_var(entry, receiver);

                let bk = Rc::new(Bookkeeper::new());
                bk.set_struct_fields(Rc::new(fields.clone()));
                if with_layout {
                    bk.set_struct_layouts(cc.struct_layouts_handle());
                }

                let cells = derive_subject_inputcells(&graph, Some(&bk)).unwrap_or_else(|e| {
                    panic!("{class_root} layout={with_layout} input must seed: {e}")
                });
                let SomeValue::Ptr(ptr) = &cells[0] else {
                    panic!(
                        "{class_root} layout={with_layout} must seed SomePtr(GcArray), got {:?}",
                        cells[0]
                    );
                };
                assert!(
                    matches!(ptr.ll_ptrtype.TO, PtrTarget::Array(_)),
                    "{class_root} layout={with_layout} input must be Ptr(GcArray), got {:?}",
                    ptr.ll_ptrtype.TO
                );
            }
        }
    }

    #[test]
    fn derive_subject_inputcells_seeds_raw_ptr_for_gcarray_wrapper_rows() {
        // `rptr.py` `PtrRepr.rtype_len` / `rlist.py` `ll_length`.
        use crate::translator::rtyper::lltypesystem::lltype::PtrTarget;

        let identity = "lltypesystem::rlist::TypedItemsBlock";
        let full = "majit_rlib::lltypesystem::rlist::TypedItemsBlock";
        let leaf = "TypedItemsBlock";
        let mut fields = crate::front::StructFieldRegistry::default();
        let wrapper_rows = vec![
            ("capacity".to_string(), "usize".to_string()),
            ("items".to_string(), "[u64;0]".to_string()),
        ];
        fields
            .fields
            .insert(identity.to_string(), wrapper_rows.clone());
        fields.fields.insert(full.to_string(), wrapper_rows.clone());
        fields.fields.insert(leaf.to_string(), wrapper_rows);
        let sid = majit_ir::descr::StructId::from_canonical(identity);
        for alias in [full, identity, leaf] {
            fields.class_identity.insert(
                alias.to_string(),
                Some(crate::front::semantic::ClassIdentity::new(
                    sid,
                    identity,
                    crate::front::semantic::LayoutKind::Record,
                )),
            );
            fields.note_declared_gc_name(alias);
        }

        let mut graph = LegacyGraph::new("typed_items_block_capacity");
        let entry = graph.startblock;
        let receiver = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "block".to_string(),
                    ty: ValueType::Ref(None),
                    class_root: Some("*mut TypedItemsBlock".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, receiver);

        let bk = Rc::new(Bookkeeper::new());
        bk.set_struct_fields(Rc::new(fields));
        let cells = derive_subject_inputcells(&graph, Some(&bk))
            .expect("*mut TypedItemsBlock with empty identity rows must seed");
        let SomeValue::Ptr(ptr) = &cells[0] else {
            panic!(
                "empty identity rows must still seed SomePtr(GcArray), got {:?}",
                cells[0]
            );
        };
        assert!(
            matches!(ptr.ll_ptrtype.TO, PtrTarget::Array(_)),
            "empty identity rows must seed Ptr(GcArray), got {:?}",
            ptr.ll_ptrtype.TO
        );
    }

    #[test]
    fn harvested_typed_items_block_capacity_seeds_gcarray_ptr() {
        // Joined-program `typed_items_block_capacity` must keep `len` as
        // `getarraysize` (`rptr.py` `PtrRepr.rtype_len`, `rlist.py`
        // `ll_length`). `unaryop.py` `len_SomeInstance` rewrites `len` to
        // getattr `__len__` when the Input intern's as ClassDef.
        use crate::annotator::annrpython::RPythonAnnotator;
        use crate::translator::rtyper::lltypesystem::lltype::PtrTarget;

        let path = crate::runtime_names::artifacts::MAJIT_RLIB_ULLBC;
        let llbc = crate::test_support::load_ullbc(path);
        let program = crate::test_support::build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
            std::slice::from_ref(&llbc),
            crate::HostStaticAddrs::default(),
            &[],
            &["typed_items_block_capacity"],
        )
        .expect("lower typed_items_block_capacity");
        let _regs = crate::test_support::register_struct_registries_serialized(
            program.struct_ids.clone(),
            program.struct_origins.clone(),
        );

        let harvest: Vec<String> = program
            .struct_fields
            .fields
            .iter()
            .filter(|(key, _)| key.contains("TypedItemsBlock"))
            .map(|(key, rows)| {
                format!(
                    "{key} gc={} rows={rows:?}",
                    crate::front::mir::spelling_is_declared_gc(
                        &program.struct_fields.gc_struct_ids,
                        key
                    )
                )
            })
            .collect();
        let func = program
            .functions
            .iter()
            .find(|func| {
                func.name.contains("typed_items_block_capacity")
                    || func.graph().name.contains("typed_items_block_capacity")
                    || func
                        .harvest_segments
                        .iter()
                        .any(|seg| seg.contains("typed_items_block_capacity"))
            })
            .unwrap_or_else(|| {
                panic!(
                    "typed_items_block_capacity not lowered; harvest={}",
                    harvest.join(" | ")
                )
            });
        let graph = func.graph();
        let mut inputs = Vec::new();
        for block in &graph.blocks {
            for op in &block.operations {
                if let OpKind::Input {
                    name,
                    ty,
                    class_root,
                    ..
                } = &op.kind
                {
                    inputs.push(format!("{name} ty={ty:?} class_root={class_root:?}"));
                }
            }
        }
        let has_arraylen = graph.blocks.iter().any(|block| {
            block
                .operations
                .iter()
                .any(|op| matches!(op.kind, OpKind::ArrayLen { .. }))
        });

        let cc = crate::call::CallControl::with_struct_layouts(program.struct_layouts.clone());
        let ann = RPythonAnnotator::new(None, None, None, false);
        let registry = CallRegistry::new(ann.bookkeeper.clone());
        registry.set_struct_fields(Rc::new(program.struct_fields.clone()));
        registry.set_struct_layouts(cc.struct_layouts_handle());

        let projected: Vec<String> = [
            "TypedItemsBlock",
            "*mut TypedItemsBlock",
            "lltypesystem::rlist::TypedItemsBlock",
            "*mut lltypesystem::rlist::TypedItemsBlock",
            "majit_rlib::lltypesystem::rlist::TypedItemsBlock",
            "*mut majit_rlib::lltypesystem::rlist::TypedItemsBlock",
        ]
        .into_iter()
        .map(|spelling| {
            format!(
                "{spelling} => {:?}",
                ann.bookkeeper.project_struct_field_type(spelling)
            )
        })
        .collect();

        let cells = derive_subject_inputcells(&graph, Some(&ann.bookkeeper)).unwrap_or_else(|e| {
            panic!(
                "typed_items_block_capacity Input must seed: {e}; harvest={}; inputs={}; arraylen={has_arraylen}; projected={}",
                harvest.join(" | "),
                inputs.join(" | "),
                projected.join(" | ")
            )
        });
        let SomeValue::Ptr(ptr) = &cells[0] else {
            panic!(
                "typed_items_block_capacity must seed SomePtr(GcArray), got {:?}; harvest={}; inputs={}; arraylen={has_arraylen}; projected={}",
                cells[0],
                harvest.join(" | "),
                inputs.join(" | "),
                projected.join(" | ")
            );
        };
        assert!(
            matches!(ptr.ll_ptrtype.TO, PtrTarget::Array(_)),
            "typed_items_block_capacity Input must be Ptr(GcArray), got {:?}; harvest={}; inputs={}; arraylen={has_arraylen}; projected={}",
            ptr.ll_ptrtype.TO,
            harvest.join(" | "),
            inputs.join(" | "),
            projected.join(" | ")
        );
        assert!(
            has_arraylen,
            "typed_items_block_capacity must emit ArrayLen; graph={}",
            graph.dump()
        );

        let lifted = function_graph_to_flowspace(&graph, &registry)
            .expect("lift typed_items_block_capacity");
        crate::translator::simplify::simplify_graph(&lifted.graph.borrow(), None);
        let start = lifted.graph.borrow().startblock.clone();
        let opt_cells: Vec<Option<SomeValue>> = cells.into_iter().map(Some).collect();
        ann.addpendingblock(&lifted.graph, &start, &opt_cells);
        ann.complete_pending_blocks()
            .expect("typed_items_block_capacity length must annotate as getarraysize");
        let has_getattr_len = lifted.graph.borrow().iterblocks().iter().any(|block| {
            block.borrow().operations.iter().any(|op| {
                op.opname == "getattr"
                    && op.args.iter().any(|arg| match arg {
                        crate::flowspace::model::Hlvalue::Constant(c) => {
                            matches!(
                                &c.value,
                                crate::flowspace::model::ConstValue::ByteStr(bytes)
                                    if bytes.as_slice() == b"__len__"
                            )
                        }
                        _ => false,
                    })
            })
        });
        assert!(
            !has_getattr_len,
            "typed_items_block_capacity must not getattr __len__; graph={}",
            graph.dump()
        );
    }

    #[test]
    fn derive_subject_inputcells_seeds_suffixed_gc_entries_as_gcarray_ptr() {
        // Harvest registers the unsuffixed template; Input class_root
        // is `GcEntries<K,V>`. `known` is false (only Entry is the
        // split-struct exception). A struct ITEM is
        // `DICTENTRYARRAY = GcArray(DICTENTRY)` (`rordereddict.py`),
        // so Input seeds SomePtr like TypedItemsBlock.
        use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, PtrTarget};

        let registry_key = "rordereddict_entries::GcEntries";
        let class_root = "rordereddict_entries::GcEntries<StrKey, PyObject>";
        let mut graph = LegacyGraph::new("entries_allocated_len");
        let entry = graph.startblock;
        let receiver = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "entries".to_string(),
                    ty: ValueType::Ref(None),
                    class_root: Some(class_root.to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, receiver);

        let bk = Rc::new(Bookkeeper::new());
        let mut fields = crate::front::StructFieldRegistry::default();
        fields.fields.insert(
            registry_key.to_string(),
            vec![
                ("length".to_string(), "usize".to_string()),
                (
                    "items".to_string(),
                    "[rordereddict_entries::Entry<StrKey, PyObject>; 0]".to_string(),
                ),
            ],
        );
        fields.fields.insert(
            "rordereddict_entries::Entry".to_string(),
            vec![
                ("key".to_string(), "StrKey".to_string()),
                ("f_valid".to_string(), "bool".to_string()),
                ("value".to_string(), "*mut PyObject".to_string()),
                ("f_hash".to_string(), "u64".to_string()),
            ],
        );
        fields.note_declared_gc_name(registry_key);
        fields.class_identity.insert(
            "PyObject".to_string(),
            Some(crate::front::semantic::ClassIdentity::new(
                majit_ir::descr::StructId::from_canonical("PyObject"),
                "PyObject",
                crate::front::semantic::LayoutKind::ObjectHeaded,
            )),
        );
        bk.set_struct_fields(Rc::new(fields));

        let cells = derive_subject_inputcells(&graph, Some(&bk))
            .expect("suffixed GcEntries input must seed");
        let SomeValue::Ptr(ptr) = &cells[0] else {
            panic!(
                "suffixed GcEntries must seed SomePtr(GcArray(ENTRY)), got {:?}",
                cells[0]
            );
        };
        match &ptr.ll_ptrtype.TO {
            PtrTarget::Array(arr) => match &arr.OF {
                LowLevelType::Struct(st) => assert!(
                    st.getattr_field_type("f_valid").is_some(),
                    "suffixed GcEntries ITEM STRUCT must have f_valid"
                ),
                other => panic!("suffixed GcEntries ITEM must be STRUCT, got {other:?}"),
            },
            other => panic!("suffixed GcEntries must be Ptr(GcArray), got {other:?}"),
        }
    }

    #[test]
    fn derive_subject_inputcells_seeds_ref_of_items_block_as_someptr() {
        use crate::translator::rtyper::lltypesystem::lltype::{GcKind, PtrTarget};

        let owner = "TypedItemsBlock";
        let owner_id = majit_ir::descr::StructId::from_canonical(owner);
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (owner.to_string(), Some(owner_id)),
            ]));

        let mut graph = LegacyGraph::new("dealloc_typed_items_block");
        let entry = graph.startblock;
        let receiver = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "block".to_string(),
                    ty: ValueType::Ref(Some(owner.to_string())),
                    class_root: Some(owner.to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, receiver);

        let bk = Rc::new(Bookkeeper::new());
        let mut fields = crate::front::StructFieldRegistry::default();
        fields.fields.insert(
            owner.to_string(),
            vec![
                ("capacity".to_string(), "usize".to_string()),
                ("items".to_string(), "[u64; 0]".to_string()),
            ],
        );
        bk.set_struct_fields(Rc::new(fields));

        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            owner_id,
            crate::call::StructLayout {
                size: 8,
                align: 8,
                gckind: GcKind::Gc,
                repr_transparent: false,
                fields: vec![
                    crate::call::StructFieldLayout {
                        name: "capacity".into(),
                        offset: 0,
                        size: 8,
                        flag: majit_ir::descr::ArrayFlag::Unsigned,
                        field_type: majit_ir::value::Type::Int,
                        rank: None,
                    },
                    crate::call::StructFieldLayout {
                        name: "items".into(),
                        offset: 8,
                        size: 0,
                        flag: majit_ir::descr::ArrayFlag::Unsigned,
                        field_type: majit_ir::value::Type::Int,
                        rank: None,
                    },
                ],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        bk.set_struct_layouts(cc.struct_layouts_handle());

        let cells =
            derive_subject_inputcells(&graph, Some(&bk)).expect("items-block Ref input must seed");
        let SomeValue::Ptr(ptr) = &cells[0] else {
            panic!("items-block Ref must seed SomePtr, got {:?}", cells[0]);
        };
        let PtrTarget::Struct(st) = &ptr.ll_ptrtype.TO else {
            panic!("items-block Ref input must point at a Struct");
        };
        assert_eq!(st._name, owner);
        assert_eq!(st._gckind, GcKind::Gc);
    }

    #[test]
    fn derive_subject_inputcells_seeds_ref_of_gc_class_as_someinstance() {
        use crate::translator::rtyper::lltypesystem::lltype::GcKind;

        let owner = "executioncontext::ExecutionContext";
        let owner_id = majit_ir::descr::StructId::from_canonical(owner);
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (owner.to_string(), Some(owner_id)),
            ]));

        let mut graph = LegacyGraph::new("call_trace");
        let entry = graph.startblock;
        let receiver = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "ec".to_string(),
                    ty: ValueType::Ref(Some(owner.to_string())),
                    class_root: Some(owner.to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, receiver);

        let bk = Rc::new(Bookkeeper::new());
        let mut fields = crate::front::StructFieldRegistry::default();
        fields.fields.insert(
            owner.to_string(),
            vec![
                ("w_trace".to_string(), "*mut pyobject::PyObject".to_string()),
                ("root_stack_slot".to_string(), "usize".to_string()),
            ],
        );
        bk.set_struct_fields(Rc::new(fields));

        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            owner_id,
            crate::call::StructLayout {
                size: 16,
                align: 8,
                gckind: GcKind::Gc,
                repr_transparent: false,
                fields: vec![
                    crate::call::StructFieldLayout {
                        name: "w_trace".into(),
                        offset: 0,
                        size: 8,
                        flag: majit_ir::descr::ArrayFlag::Signed,
                        field_type: majit_ir::value::Type::Int,
                        rank: None,
                    },
                    crate::call::StructFieldLayout {
                        name: "root_stack_slot".into(),
                        offset: 8,
                        size: 8,
                        flag: majit_ir::descr::ArrayFlag::Unsigned,
                        field_type: majit_ir::value::Type::Int,
                        rank: None,
                    },
                ],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        bk.set_struct_layouts(cc.struct_layouts_handle());

        let cells =
            derive_subject_inputcells(&graph, Some(&bk)).expect("GC class Ref input must seed");
        assert!(
            matches!(cells[0], SomeValue::Instance(_)),
            "GC class Ref must seed SomeInstance, got {:?}",
            cells[0]
        );
    }

    #[test]
    fn derive_subject_inputcells_seeds_a_slice_of_gc_refs_as_somelist() {
        let mut graph = LegacyGraph::new("ctypefunc::call");
        let entry = graph.startblock;
        let args = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "args_w".to_string(),
                    ty: ValueType::Ref(None),
                    class_root: Some("[PyObjectRef]".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, args);
        let bk = Rc::new(Bookkeeper::new());
        let cells =
            derive_subject_inputcells(&graph, Some(&bk)).expect("a [PyObjectRef] input must seed");
        assert!(
            matches!(cells[0], SomeValue::List(_)),
            "args_w: &[PyObjectRef] must seed SomeList, got {:?}",
            cells[0]
        );
    }

    #[test]
    fn derive_subject_inputcells_seeds_charon_slice_class_root_as_somelist() {
        let mut graph = LegacyGraph::new("wrapper_args");
        let entry = graph.startblock;
        let args = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "args".to_string(),
                    ty: ValueType::Int,
                    class_root: Some("Slice<PyObjectRef>".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, args);
        let bk = Rc::new(Bookkeeper::new());
        let cells = derive_subject_inputcells(&graph, Some(&bk))
            .expect("a Slice<PyObjectRef> input must seed");
        assert!(
            matches!(cells[0], SomeValue::List(_)),
            "Charon Slice<T> must seed SomeList even on an Int-colored input, got {:?}",
            cells[0]
        );
    }

    #[test]
    fn derive_subject_inputcells_records_no_fallthrough_when_verbose_off() {
        assert!(
            !crate::translator::rtyper::cutover::rtyper_verbose_enabled(),
            "this pin requires MAJIT_RTYPER_VERBOSE to be unset or not \"1\""
        );
        let mut graph = LegacyGraph::new("verbose_off_fallthrough");
        let entry = graph.startblock;
        let value = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "value".to_string(),
                    ty: ValueType::Ref(Some("UnregisteredRoot".to_string())),
                    class_root: Some("UnregisteredRoot".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, value);
        let bk = Rc::new(Bookkeeper::new());
        bk.set_struct_fields(Rc::new(crate::front::StructFieldRegistry::default()));

        let cells = derive_subject_inputcells(&graph, Some(&bk))
            .expect("unregistered Ref input keeps the classdef-less shell");
        assert!(
            matches!(&cells[0], SomeValue::Instance(inst) if inst.classdef.is_none()),
            "unregistered root must keep the classdef-less shell, got {:?}",
            cells[0],
        );
    }

    #[test]
    fn derive_subject_inputcells_fails_loud_on_inputarg_without_input_op() {
        let mut graph = LegacyGraph::new("subject");
        let entry = graph.startblock;
        let orphan = graph.alloc_value_var();
        graph.push_inputarg_var(entry, orphan);
        let err = derive_subject_inputcells(&graph, None)
            .expect_err("inputarg without matching Input op must surface as TyperError");
        let msg = format!("{err}");
        assert!(
            msg.contains("no matching `OpKind::Input"),
            "error must name the missing Input op invariant, got: {msg}"
        );
    }

    #[test]
    fn derive_subject_inputcells_fails_loud_on_unknown_valuetype() {
        let mut graph = LegacyGraph::new("subject");
        let entry = graph.startblock;
        let var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "u".to_string(),
                    ty: ValueType::Unknown,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, var);
        let err = derive_subject_inputcells(&graph, None)
            .expect_err("ValueType::Unknown has no SomeValue projection");
        let msg = format!("{err}");
        assert!(
            msg.contains("Unknown") && msg.contains("None"),
            "error must mention Unknown + missing projection, got: {msg}"
        );
    }

    fn input_ref_formals(
        name: &str,
        n: usize,
    ) -> (LegacyGraph, Vec<crate::flowspace::model::Variable>) {
        let mut graph = LegacyGraph::new(name);
        let entry = graph.startblock;
        let mut vars = Vec::new();
        for i in 0..n {
            let var = graph
                .push_op_var(
                    entry,
                    OpKind::Input {
                        name: format!("a{i}"),
                        ty: ValueType::Ref(None),
                        class_root: None,
                        param: None,
                    },
                    true,
                )
                .unwrap();
            graph.push_inputarg_var(entry, var.clone());
            vars.push(var);
        }
        (graph, vars)
    }

    fn instance_flag_names(cell: &SomeValue) -> Vec<String> {
        let SomeValue::Instance(inst) = cell else {
            panic!("expected SomeInstance, got {cell:?}");
        };
        inst.flags.keys().cloned().collect()
    }

    /// `specialize.py default_specialize` uses one `(AccessDirect, key)`
    /// graph when any actual is flagged, but `bindinputargs` copies each
    /// actual's own annotation. `f(flagged, ordinary)` flags only formal 0.
    #[test]
    fn derive_subject_inputcells_seeds_only_recorded_access_directly_formals() {
        let (mut graph, vars) = input_ref_formals("f", 2);
        graph.access_directly = true;
        graph.access_directly_inputs = Some(vec![vars[0].id()]);
        let cells = derive_subject_inputcells(&graph, None)
            .expect("typed Input ops must project to definite SomeValue cells");
        assert_eq!(instance_flag_names(&cells[0]), ["access_directly"]);
        assert!(instance_flag_names(&cells[1]).is_empty());
    }

    /// `rlib/jit.py` hint `fresh_virtualizable=True` sets both flags on
    /// the actual; `bindinputargs` copies them onto that formal.
    #[test]
    fn derive_subject_inputcells_keeps_fresh_virtualizable_with_access_directly() {
        let (mut graph, vars) = input_ref_formals("f", 1);
        graph.access_directly = true;
        graph.access_directly_inputs = Some(vec![vars[0].id()]);
        graph.fresh_virtualizable_inputs = Some(vec![vars[0].id()]);
        let cells = derive_subject_inputcells(&graph, None)
            .expect("typed Input ops must project to definite SomeValue cells");
        assert_eq!(
            instance_flag_names(&cells[0]),
            ["access_directly", "fresh_virtualizable"]
        );
    }

    /// `warmspot.py _portal_args_s`: the regular split portal is not an
    /// AccessDirect graph, but its recorded red formal still carries the
    /// flag (`inherit_split_portal_access_directly`).
    #[test]
    fn derive_subject_inputcells_seeds_split_portal_red_from_recorded_ids() {
        let (mut graph, vars) = input_ref_formals("eval_loop_jit_portal", 2);
        graph.access_directly_inputs = Some(vec![vars[0].id()]);
        let cells = derive_subject_inputcells(&graph, None)
            .expect("typed Input ops must project to definite SomeValue cells");
        assert!(!graph.access_directly);
        assert_eq!(instance_flag_names(&cells[0]), ["access_directly"]);
        assert!(instance_flag_names(&cells[1]).is_empty());
    }

    #[test]
    fn strlen_on_w_str_get_wtf8_identity_alias_receiver_is_instance_not_string() {
        // This fixture is the OLD identity-alias graph: `__strlen` on a
        // PyObject Input.  Real `w_str_get_wtf8` sites no longer produce
        // it — dest is the `W_UnicodeObject.value` read (see
        // `strlen_arg_at_real_w_str_get_wtf8_sites_is_the_utf8_field`).
        // Pin the annotation / repr at this argument: it is still
        // SomeInstance / InstanceRepr, which has no `rtype_len` and whose
        // annotator `len_SomeInstance` is `getattr(__len__)`.
        use crate::annotator::annrpython::RPythonAnnotator;
        use crate::translator::rtyper::pairtype::ReprClassId;
        use crate::translator::rtyper::rmodel::Repr;
        use crate::translator::rtyper::rtyper::{HighLevelOp, LowLevelOpList, RPythonTyper};

        let mut graph = LegacyGraph::new("strlen_wtf8_identity_alias");
        let vars = mint_vars(&mut graph, 4);
        let obj = vars[1].clone();
        let len_result = vars[2].clone();
        let startblock = Block {
            id: graph.startblock,
            inputargs: block_inputargs(&vars, &[1]),
            operations: vec![
                SpaceOperation {
                    result: Some(obj.clone()),
                    kind: OpKind::Input {
                        name: "obj".to_string(),
                        ty: ValueType::Ref(None),
                        class_root: Some("PyObject".to_string()),
                        param: None,
                    },
                },
                SpaceOperation {
                    result: Some(len_result.clone()),
                    kind: OpKind::Call {
                        target: crate::model::CallTarget::FunctionPath {
                            segments: vec!["__strlen".to_string()],
                            resolved_path: None,
                            fun_decl_id: None,
                            generic_rust_args: Vec::new(),
                            specialization: crate::parse::GraphSpecialization::Regular,
                            is_closure_body: false,
                        },
                        args: crate::model::call_args(vec![obj.clone()]),
                        result_ty: ValueType::Int,
                    },
                },
            ],
            exitswitch: None,
            exits: vec![link_to_returnblock(
                vec![LinkArg::Value(len_result.clone())],
                graph.returnblock,
            )],
            framestate: None,
            dead: false,
        };
        let returnblock = Block {
            id: graph.returnblock,
            inputargs: block_inputargs(&vars, &[2]),
            operations: vec![],
            exitswitch: None,
            exits: vec![],
            framestate: None,
            dead: false,
        };
        graph.blocks = vec![startblock, returnblock];

        let bk = Rc::new(Bookkeeper::new());
        let mut fields = crate::front::StructFieldRegistry::default();
        let pyobj = "pyobject::PyObject";
        let pyobj_id = majit_ir::descr::StructId::from_canonical(pyobj);
        let pyobj_identity = crate::front::semantic::ClassIdentity::new(
            pyobj_id,
            pyobj,
            crate::front::semantic::LayoutKind::ObjectHeaded,
        );
        fields.fields.insert(
            "PyObject".to_string(),
            vec![("type_ptr".to_string(), "usize".to_string())],
        );
        fields.fields.insert(
            pyobj.to_string(),
            vec![("type_ptr".to_string(), "usize".to_string())],
        );
        // Harvest crate-prefix requalification writes the leaf as an
        // alias of the qualified declaration (`class_identity[leaf]`).
        fields
            .class_identity
            .insert(pyobj.to_string(), Some(pyobj_identity.clone()));
        fields
            .class_identity
            .insert("PyObject".to_string(), Some(pyobj_identity));
        bk.set_struct_fields(Rc::new(fields));

        let cells = derive_subject_inputcells(&graph, Some(&bk))
            .expect("PyObject Input must seed a SomeValue cell");
        let SomeValue::Instance(inst) = &cells[0] else {
            panic!(
                "w_str_get_wtf8 identity-alias receiver must be SomeInstance, got {:?}",
                cells[0]
            );
        };
        assert!(
            !matches!(cells[0], SomeValue::String(_)),
            "identity-alias of w_str_get_wtf8(obj) must not seed SomeString"
        );
        let classdef = inst
            .classdef
            .as_ref()
            .expect("PyObject class_root must populate classdef");
        // Dual-publish leaf `PyObject` is a lookup spelling of one class: it
        // interns as its declaration `pyobject::PyObject` (`Bookkeeper.getdesc`
        // keys on the class object). The instance-not-string contract is the
        // assertion below.
        assert_eq!(classdef.borrow().name, "pyobject::PyObject");

        let projected_root_instance = bk.project_struct_field_type("PyObjectRef");
        assert!(
            matches!(projected_root_instance, SomeValue::Instance(_)),
            "PyObjectRef projects to SomeInstance(pyobject::PyObject), got {projected_root_instance:?}"
        );
        assert!(
            !matches!(projected_root_instance, SomeValue::String(_)),
            "PyObjectRef must not project to SomeString"
        );

        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        value_map.insert(obj.clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(len_result.clone(), Hlvalue::Variable(Variable::new()));
        let strlen_op = SpaceOperation {
            result: Some(len_result.clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: vec!["__strlen".to_string()],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![obj.clone()]),
                result_ty: ValueType::Int,
            },
        };
        // `__strlen` now rewrites to `len` (the real-site dest is
        // SomeString).  This fixture is still an Instance receiver, so
        // the rewrite is the same spelling — honesty is the later
        // `rtype_len` dispatch below, which still fails.
        let translated_strlen = translate_op(&strlen_op, &value_map, &empty_call_registry())
            .expect("__strlen is a len spelling");
        assert_eq!(translated_strlen.len(), 1);
        assert_eq!(translated_strlen[0].opname, "len");

        // Contrast: the existing `__len` spelling is the rtyper `len` op.
        let len_op = SpaceOperation {
            result: Some(len_result.clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: vec!["__len".to_string()],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![obj.clone()]),
                result_ty: ValueType::Int,
            },
        };
        let translated = translate_op(&len_op, &value_map, &empty_call_registry())
            .expect("__len is the existing len spelling");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "len");

        let ann = RPythonAnnotator::new(None, None, Some(bk.clone()), false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("exceptiondata for getinstancerepr");
        let repr = rtyper
            .getrepr(&cells[0])
            .expect("SomeInstance(PyObject) must make InstanceRepr");
        assert_eq!(Repr::class_name(repr.as_ref()), "InstanceRepr");
        assert_eq!(
            Repr::repr_class_id(repr.as_ref()),
            ReprClassId::InstanceRepr
        );
        assert_ne!(Repr::repr_class_id(repr.as_ref()), ReprClassId::StringRepr);

        let spaceop = crate::flowspace::model::SpaceOperation::new(
            crate::flowspace::operation::OpKind::Len.opname(),
            vec![],
            Hlvalue::Variable(Variable::new()),
        );
        let llops = Rc::new(RefCell::new(LowLevelOpList::new(rtyper.clone(), None)));
        let hop = HighLevelOp::new(rtyper.clone(), spaceop, Vec::new(), llops);
        let err = Repr::rtype_len(repr.as_ref(), &hop).expect_err("InstanceRepr has no rtype_len");
        assert!(err.is_missing_rtype_operation());
        let msg = err.to_string();
        assert!(
            msg.contains("unimplemented operation: 'len'"),
            "InstanceRepr.rtype_len must be the Repr default, got: {msg}"
        );
    }

    #[test]
    fn w_str_get_wtf8_cast_projects_dest_as_somestring() {
        // The `Wtf8` string-root cast
        // `cast_instance_call_result("Wtf8", obj, ValueType::Str)`: dest
        // is a new Variable whose annotation is SomeString; obj stays
        // SomeInstance(PyObject).  StringRepr.rtype_len → ll_strlen is
        // then the honest length of that dest.
        use crate::annotator::annrpython::RPythonAnnotator;
        use crate::annotator::classdesc::ClassDef;
        use crate::annotator::model::SomeInstance;
        use crate::flowspace::model::ConstValue;
        use crate::translator::rtyper::pairtype::ReprClassId;
        use crate::translator::rtyper::rmodel::Repr;
        use crate::translator::rtyper::rtyper::RPythonTyper;

        let mut graph = LegacyGraph::new("w_str_get_wtf8_str_projection");
        let vars = mint_vars(&mut graph, 4);
        let obj = vars[1].clone();
        let dest = vars[2].clone();
        let cast = crate::model::cast_instance_call_result("Wtf8", obj.clone(), ValueType::Str);
        assert_eq!(
            crate::model::cast_instance_root(&cast),
            Some("Wtf8"),
            "the producer root is the Wtf8 string root"
        );
        let OpKind::Call { result_ty, .. } = &cast else {
            panic!("cast_instance_call_result must be a Call");
        };
        assert_eq!(
            result_ty,
            &ValueType::Str,
            "dest must be painted ValueType::Str, not the receiver Ref"
        );

        let startblock = Block {
            id: graph.startblock,
            inputargs: block_inputargs(&vars, &[1]),
            operations: vec![
                SpaceOperation {
                    result: Some(obj.clone()),
                    kind: OpKind::Input {
                        name: "obj".to_string(),
                        ty: ValueType::Ref(None),
                        class_root: Some("PyObject".to_string()),
                        param: None,
                    },
                },
                SpaceOperation {
                    result: Some(dest.clone()),
                    kind: cast,
                },
            ],
            exitswitch: None,
            exits: vec![link_to_returnblock(
                vec![LinkArg::Value(dest.clone())],
                graph.returnblock,
            )],
            framestate: None,
            dead: false,
        };
        let returnblock = Block {
            id: graph.returnblock,
            inputargs: block_inputargs(&vars, &[2]),
            operations: vec![],
            exitswitch: None,
            exits: vec![],
            framestate: None,
            dead: false,
        };
        graph.blocks = vec![startblock, returnblock];

        let bk = Rc::new(Bookkeeper::new());
        let mut fields = crate::front::StructFieldRegistry::default();
        fields.fields.insert(
            "PyObject".to_string(),
            vec![("type_ptr".to_string(), "usize".to_string())],
        );
        bk.set_struct_fields(Rc::new(fields));

        let cells = derive_subject_inputcells(&graph, Some(&bk))
            .expect("PyObject Input must seed a SomeValue cell");
        assert!(
            matches!(&cells[0], SomeValue::Instance(_)),
            "the receiver stays SomeInstance, got {:?}",
            cells[0]
        );

        let s_obj = SomeValue::Instance(SomeInstance::new(
            Some(ClassDef::new_standalone("pyobject::PyObject", None)),
            false,
            Default::default(),
        ));
        let s_root = bk
            .immutablevalue(&ConstValue::byte_str("Wtf8"))
            .expect("Wtf8 root constant");
        let s_dest = crate::annotator::builtin::call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(s_obj), Some(s_root)],
            &std::collections::HashMap::new(),
        )
        .expect("string-root cast must accept a PyObject instance")
        .expect("cast analyser returns a cell");
        assert!(
            matches!(s_dest, SomeValue::String(_)),
            "w_str_get_wtf8 dest must annotate SomeString, got {s_dest:?}"
        );

        let shell = valuetype_to_someshell(&ValueType::Str).expect("Str projects");
        assert!(
            matches!(shell, SomeValue::String(_)),
            "ValueType::Str seeds SomeString, got {shell:?}"
        );

        let ann = RPythonAnnotator::new(None, None, Some(bk.clone()), false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("exceptiondata for getrepr");
        let repr = rtyper
            .getrepr(&s_dest)
            .expect("SomeString must make StringRepr");
        assert_eq!(Repr::class_name(repr.as_ref()), "StringRepr");
        assert_eq!(Repr::repr_class_id(repr.as_ref()), ReprClassId::StringRepr);
        assert_ne!(
            Repr::repr_class_id(repr.as_ref()),
            ReprClassId::InstanceRepr
        );
    }

    fn wtf8_strlen_fixture(
        rows: Vec<(String, String)>,
    ) -> (LegacyGraph, CallRegistry, crate::flowspace::model::Variable) {
        let registry = empty_call_registry();
        let mut fields = crate::front::StructFieldRegistry::default();
        fields.fields.insert("W_UnicodeObject".to_string(), rows);
        registry.bookkeeper().set_struct_fields(Rc::new(fields));

        let mut graph = LegacyGraph::new("strlen_wtf8_dest");
        let vars = mint_vars(&mut graph, 4);
        let obj = vars[1].clone();
        let dest = vars[2].clone();
        let len_result = vars[3].clone();
        let startblock = Block {
            id: graph.startblock,
            inputargs: block_inputargs(&vars, &[1]),
            operations: vec![
                SpaceOperation {
                    result: Some(obj.clone()),
                    kind: OpKind::Input {
                        name: "obj".to_string(),
                        ty: ValueType::Ref(Some("W_UnicodeObject".to_string())),
                        class_root: Some("W_UnicodeObject".to_string()),
                        param: None,
                    },
                },
                SpaceOperation {
                    result: Some(dest.clone()),
                    kind: crate::model::cast_instance_call_result("Wtf8", obj, ValueType::Str),
                },
                SpaceOperation {
                    result: Some(len_result.clone()),
                    kind: OpKind::Call {
                        target: crate::model::CallTarget::FunctionPath {
                            segments: vec!["__strlen".to_string()],
                            resolved_path: None,
                            fun_decl_id: None,
                            generic_rust_args: Vec::new(),
                            specialization: crate::parse::GraphSpecialization::Regular,
                            is_closure_body: false,
                        },
                        args: crate::model::call_args(vec![dest.clone()]),
                        result_ty: ValueType::Int,
                    },
                },
            ],
            exitswitch: None,
            exits: vec![link_to_returnblock(
                vec![LinkArg::Value(len_result)],
                graph.returnblock,
            )],
            framestate: None,
            dead: false,
        };
        let returnblock = Block {
            id: graph.returnblock,
            inputargs: block_inputargs(&vars, &[3]),
            operations: vec![],
            exitswitch: None,
            exits: vec![],
            framestate: None,
            dead: false,
        };
        graph.blocks = vec![startblock, returnblock];
        (graph, registry, dest)
    }

    fn flow_ops(output: &FlowspaceAdapterOutput) -> Vec<crate::flowspace::model::SpaceOperation> {
        let graph = output.graph.borrow();
        graph
            .iterblocks()
            .into_iter()
            .flat_map(|block| block.borrow().operations.clone())
            .collect()
    }

    fn hl_var_id(value: &Hlvalue) -> Option<u64> {
        match value {
            Hlvalue::Variable(var) => Some(var.id()),
            _ => None,
        }
    }

    /// `w_str_get_wtf8` paints its dest `ValueType::Str`, but the pointer
    /// is still the `W_UnicodeObject`. `Wtf8::len` is the byte length of
    /// `_utf8` (`W_UnicodeObject.value`, an rstr `STR`), so `__strlen`
    /// must `getattr` that string field and `len` the field — `ll_strlen`
    /// on the wrapper reads `PyObject.w_class`.
    #[test]
    fn strlen_on_wtf8_cast_reads_the_string_field_not_the_wrapper() {
        use crate::flowspace::model::ConstValue;

        let (graph, registry, dest) = wtf8_strlen_fixture(vec![
            ("ob_header".to_string(), "PyObject".to_string()),
            ("value".to_string(), "*mut Utf8Str".to_string()),
            ("byte_len".to_string(), "usize".to_string()),
            ("len".to_string(), "usize".to_string()),
        ]);
        let output =
            function_graph_to_flowspace(&graph, &registry).expect("proven string field must lower");
        let ops = flow_ops(&output);
        let getattr = ops
            .iter()
            .find(|op| op.opname == "getattr")
            .expect("length must getattr the string field, not len the wrapper");
        let Hlvalue::Constant(field) = &getattr.args[1] else {
            panic!("getattr field must be a constant, got {:?}", getattr.args);
        };
        assert!(
            matches!(&field.value, ConstValue::ByteStr(bytes) if bytes == b"value"),
            "the unique string-typed field is `value` (_utf8), not byte_len/len, got {:?}",
            field.value
        );
        let field_id = hl_var_id(&getattr.result).expect("getattr result");
        let len_ops: Vec<_> = ops.iter().filter(|op| op.opname == "len").collect();
        assert_eq!(len_ops.len(), 1, "one len, of the string field: {ops:?}");
        assert_eq!(hl_var_id(&len_ops[0].args[0]), Some(field_id));
        let wrapper = output
            .value_to_var
            .get(&dest)
            .expect("cast dest representative");
        assert_ne!(
            hl_var_id(&len_ops[0].args[0]),
            Some(wrapper.id()),
            "len must not read the W_UnicodeObject wrapper"
        );
        assert!(
            !ops.iter().any(|op| {
                matches!(op.opname.as_str(), "int_add" | "direct_ptradd" | "adr_add")
            }),
            "the length is a field then ll_strlen, not an address: {ops:?}"
        );
    }

    /// The cast result reaches `__strlen` as the successor block's inputarg.
    /// Resolving only operation results would `len` the wrapper.
    #[test]
    fn strlen_on_wtf8_cast_phi_reads_the_string_field() {
        use crate::flowspace::model::ConstValue;

        let registry = empty_call_registry();
        let mut fields = crate::front::StructFieldRegistry::default();
        fields.fields.insert(
            "W_UnicodeObject".to_string(),
            vec![
                ("ob_header".to_string(), "PyObject".to_string()),
                ("value".to_string(), "*mut Utf8Str".to_string()),
                ("byte_len".to_string(), "usize".to_string()),
                ("len".to_string(), "usize".to_string()),
            ],
        );
        registry.bookkeeper().set_struct_fields(Rc::new(fields));

        let mut graph = LegacyGraph::new("strlen_wtf8_phi");
        let vars = mint_vars(&mut graph, 5);
        let obj = vars[1].clone();
        let dest = vars[2].clone();
        let view = vars[3].clone();
        let len_result = vars[4].clone();
        let phi = BlockId(2);
        let ret = graph.returnblock;
        graph.exceptblock = BlockId(3);
        graph.blocks = vec![
            Block {
                id: graph.startblock,
                inputargs: block_inputargs(&vars, &[1]),
                operations: vec![
                    SpaceOperation {
                        result: Some(obj.clone()),
                        kind: OpKind::Input {
                            name: "obj".to_string(),
                            ty: ValueType::Ref(Some("W_UnicodeObject".to_string())),
                            class_root: Some("W_UnicodeObject".to_string()),
                            param: None,
                        },
                    },
                    SpaceOperation {
                        result: Some(dest.clone()),
                        kind: crate::model::cast_instance_call_result(
                            "Wtf8",
                            obj.clone(),
                            ValueType::Str,
                        ),
                    },
                ],
                exitswitch: None,
                exits: vec![link_to_returnblock(
                    vec![LinkArg::Value(obj.clone()), LinkArg::Value(dest)],
                    phi,
                )],
                framestate: None,
                dead: false,
            },
            Block {
                id: ret,
                inputargs: vec![len_result.clone()],
                operations: vec![],
                exitswitch: None,
                exits: vec![],
                framestate: None,
                dead: false,
            },
            Block {
                id: phi,
                inputargs: vec![obj, view.clone()],
                operations: vec![SpaceOperation {
                    result: Some(len_result.clone()),
                    kind: OpKind::Call {
                        target: crate::model::CallTarget::FunctionPath {
                            segments: vec!["__strlen".to_string()],
                            resolved_path: None,
                            fun_decl_id: None,
                            generic_rust_args: Vec::new(),
                            specialization: crate::parse::GraphSpecialization::Regular,
                            is_closure_body: false,
                        },
                        args: crate::model::call_args(vec![view]),
                        result_ty: ValueType::Int,
                    },
                }],
                exitswitch: None,
                exits: vec![link_to_returnblock(vec![LinkArg::Value(len_result)], ret)],
                framestate: None,
                dead: false,
            },
        ];
        let output = function_graph_to_flowspace(&graph, &registry)
            .expect("a phi of one Wtf8 cast must lower");
        let ops = flow_ops(&output);
        let getattr = ops
            .iter()
            .find(|op| op.opname == "getattr")
            .expect("phi strlen must getattr the string field");
        let Hlvalue::Constant(field) = &getattr.args[1] else {
            panic!("getattr field must be a constant, got {:?}", getattr.args);
        };
        assert!(
            matches!(&field.value, ConstValue::ByteStr(bytes) if bytes == b"value"),
            "got {:?}",
            field.value
        );
    }

    /// A dead predecessor that feeds a non-cast into the phi is not an
    /// incoming edge. The live cast still resolves to the string field.
    #[test]
    fn strlen_on_wtf8_cast_phi_ignores_dead_predecessor() {
        use crate::flowspace::model::ConstValue;

        let registry = empty_call_registry();
        let mut fields = crate::front::StructFieldRegistry::default();
        fields.fields.insert(
            "W_UnicodeObject".to_string(),
            vec![
                ("ob_header".to_string(), "PyObject".to_string()),
                ("value".to_string(), "*mut Utf8Str".to_string()),
                ("byte_len".to_string(), "usize".to_string()),
                ("len".to_string(), "usize".to_string()),
            ],
        );
        registry.bookkeeper().set_struct_fields(Rc::new(fields));

        let mut graph = LegacyGraph::new("strlen_wtf8_phi_dead_pred");
        let vars = mint_vars(&mut graph, 6);
        let obj = vars[1].clone();
        let dest = vars[2].clone();
        let view = vars[3].clone();
        let len_result = vars[4].clone();
        let not_cast = vars[5].clone();
        let phi = BlockId(2);
        let dead_id = BlockId(4);
        let ret = graph.returnblock;
        graph.exceptblock = BlockId(3);
        graph.blocks = vec![
            Block {
                id: graph.startblock,
                inputargs: block_inputargs(&vars, &[1]),
                operations: vec![
                    SpaceOperation {
                        result: Some(obj.clone()),
                        kind: OpKind::Input {
                            name: "obj".to_string(),
                            ty: ValueType::Ref(Some("W_UnicodeObject".to_string())),
                            class_root: Some("W_UnicodeObject".to_string()),
                            param: None,
                        },
                    },
                    SpaceOperation {
                        result: Some(dest.clone()),
                        kind: crate::model::cast_instance_call_result(
                            "Wtf8",
                            obj.clone(),
                            ValueType::Str,
                        ),
                    },
                ],
                exitswitch: None,
                exits: vec![link_to_returnblock(
                    vec![LinkArg::Value(obj.clone()), LinkArg::Value(dest)],
                    phi,
                )],
                framestate: None,
                dead: false,
            },
            Block {
                id: ret,
                inputargs: vec![len_result.clone()],
                operations: vec![],
                exitswitch: None,
                exits: vec![],
                framestate: None,
                dead: false,
            },
            Block {
                id: phi,
                inputargs: vec![obj.clone(), view.clone()],
                operations: vec![SpaceOperation {
                    result: Some(len_result.clone()),
                    kind: OpKind::Call {
                        target: crate::model::CallTarget::FunctionPath {
                            segments: vec!["__strlen".to_string()],
                            resolved_path: None,
                            fun_decl_id: None,
                            generic_rust_args: Vec::new(),
                            specialization: crate::parse::GraphSpecialization::Regular,
                            is_closure_body: false,
                        },
                        args: crate::model::call_args(vec![view]),
                        result_ty: ValueType::Int,
                    },
                }],
                exitswitch: None,
                exits: vec![link_to_returnblock(vec![LinkArg::Value(len_result)], ret)],
                framestate: None,
                dead: false,
            },
            Block {
                id: dead_id,
                inputargs: vec![],
                operations: vec![SpaceOperation {
                    result: Some(not_cast.clone()),
                    kind: OpKind::Input {
                        name: "other".to_string(),
                        ty: ValueType::Int,
                        class_root: None,
                        param: None,
                    },
                }],
                exitswitch: None,
                exits: vec![link_to_returnblock(
                    vec![LinkArg::Value(obj), LinkArg::Value(not_cast)],
                    phi,
                )],
                framestate: None,
                dead: true,
            },
        ];
        let output = function_graph_to_flowspace(&graph, &registry)
            .expect("a dead non-cast predecessor must not block the live Wtf8 cast");
        let ops = flow_ops(&output);
        let getattr = ops
            .iter()
            .find(|op| op.opname == "getattr")
            .expect("phi strlen must still getattr the string field");
        let Hlvalue::Constant(field) = &getattr.args[1] else {
            panic!("getattr field must be a constant, got {:?}", getattr.args);
        };
        assert!(
            matches!(&field.value, ConstValue::ByteStr(bytes) if bytes == b"value"),
            "got {:?}",
            field.value
        );
    }

    /// No string-typed field in the registered layout: do not accept
    /// `len` of the wrapper. That answer is `ll_strlen` at offset 8,
    /// which is `PyObject.w_class`.
    #[test]
    fn strlen_on_wtf8_cast_without_string_field_declines() {
        let (graph, registry, _dest) = wtf8_strlen_fixture(vec![
            ("ob_header".to_string(), "PyObject".to_string()),
            ("byte_len".to_string(), "usize".to_string()),
            ("len".to_string(), "usize".to_string()),
        ]);
        let err = function_graph_to_flowspace(&graph, &registry)
            .expect_err("unproven Wtf8 view must not become len of the wrapper");
        let msg = err.to_string();
        assert!(
            msg.contains("string field") || msg.contains("__strlen"),
            "decline must name the unproven strlen, got {msg}"
        );
        assert!(
            !msg.contains("wtf8-strlen-unknown-receiver"),
            "a known class with no string field is not an unresolved receiver"
        );
    }

    #[test]
    fn unresolved_wtf8_strlen_receiver_is_classified_for_the_legacy_walker() {
        let msg = "__strlen on a Wtf8 view: receiver class unresolved \
                   (wtf8-strlen-unknown-receiver)";
        assert_eq!(
            crate::translator::rtyper::cutover::unported_category(msg),
            Some("wtf8-strlen-unknown-receiver")
        );
    }

    fn describe_op_kind(kind: &OpKind) -> String {
        if let OpKind::Input { ty, class_root, .. } = kind {
            return format!("Input ty={ty:?} class_root={class_root:?}");
        }
        if let OpKind::FieldRead { field, ty, .. } = kind {
            return format!(
                "FieldRead {}.{} ty={ty:?}",
                field.owner_root.as_deref().unwrap_or("?"),
                field.name
            );
        }
        if let OpKind::Call {
            target: crate::model::CallTarget::FunctionPath { segments, .. },
            result_ty,
            ..
        } = kind
        {
            let leaf = segments.last().map(String::as_str).unwrap_or("?");
            return format!("FunctionPath {leaf} ty={result_ty:?}");
        }
        if let Some(root) = crate::model::cast_instance_root(kind) {
            let result_ty = match kind {
                OpKind::Call { result_ty, .. } => format!("{result_ty:?}"),
                _ => "?".to_string(),
            };
            return format!("cast_instance root={root} result_ty={result_ty}");
        }
        format!("{kind:?}")
    }

    fn describe_strlen_arg_producer(
        graph: &LegacyGraph,
        arg: &crate::flowspace::model::Variable,
    ) -> String {
        fn walk(
            graph: &LegacyGraph,
            arg: &crate::flowspace::model::Variable,
            depth: usize,
        ) -> String {
            if depth > 32 {
                return "phi-walk-too-deep".to_string();
            }
            for block in &graph.blocks {
                for op in &block.operations {
                    if op.result.as_ref() == Some(arg) {
                        if let OpKind::UnaryOp { op, operand, .. } = &op.kind
                            && op == "str"
                        {
                            return format!("str({})", walk(graph, operand, depth + 1));
                        }
                        return describe_op_kind(&op.kind);
                    }
                }
            }
            let mut incoming = Vec::new();
            for block in &graph.blocks {
                let Some(idx) = block.inputargs.iter().position(|v| v == arg) else {
                    continue;
                };
                for pred in &graph.blocks {
                    for link in &pred.exits {
                        if link.target != block.id {
                            continue;
                        }
                        match link.args.get(idx) {
                            Some(crate::model::LinkArg::Value(v)) => {
                                incoming.push(walk(graph, v, depth + 1));
                            }
                            Some(crate::model::LinkArg::Const(c)) => {
                                incoming.push(format!("const {:?}", c.value));
                            }
                            None => incoming.push("missing-link-arg".to_string()),
                        }
                    }
                }
            }
            incoming.sort();
            incoming.dedup();
            match incoming.as_slice() {
                [] => "no-producer".to_string(),
                [one] => one.clone(),
                many => format!("phi{{{}}}", many.join(" | ")),
            }
        }
        walk(graph, arg, 0)
    }

    fn collect_strlen_sites(graph: &LegacyGraph) -> Vec<(String, bool, bool)> {
        let mut sites = Vec::new();
        for block in &graph.blocks {
            for op in &block.operations {
                let OpKind::Call {
                    target: crate::model::CallTarget::FunctionPath { segments, .. },
                    args,
                    ..
                } = &op.kind
                else {
                    continue;
                };
                if segments.as_slice() != ["__strlen"] {
                    continue;
                }
                let Some(arg) = args.first().and_then(|a| a.as_variable()) else {
                    sites.push(("const-or-missing-arg".to_string(), false, false));
                    continue;
                };
                let desc = describe_strlen_arg_producer(graph, arg);
                let is_utf8_read = matches!(
                    desc.as_str(),
                    "FunctionPath w_str_get_wtf8 ty=Str"
                        | "str(FunctionPath w_str_get_wtf8 ty=Str)"
                );
                let is_instance_input = desc.contains("Input ") && desc.contains("class_root=Some");
                sites.push((desc, is_utf8_read, is_instance_input));
            }
        }
        sites
    }

    /// Real-site measurement: the `__strlen` argument at a
    /// `w_str_get_wtf8` site.  The identity-alias fixture
    /// (`strlen_on_w_str_get_wtf8_identity_alias_receiver_is_instance_not_string`)
    /// does not exercise the frontend, so this lowers the object LLBC.
    /// The helper is flowed as a `FunctionPath` whose last segment is
    /// `w_str_get_wtf8` (`result_ty: Str`), so `strlen` reads that call
    /// result and not the wrapper.
    ///
    /// `w_str_cut`'s `piece: &Wtf8` is already a one-word STR
    /// (`rtype_len` / `ll_strlen`). That parameter stays a STR view at
    /// its definition; an implicit string-formal conversion may restamp it
    /// through `Repr.rtype_str`, but must not turn it into an Instance.
    #[test]
    fn strlen_arg_at_real_w_str_get_wtf8_sites_is_the_utf8_field() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../target/llbc/pyre-object.ullbc"
        );
        let llbc = crate::test_support::load_ullbc(path);
        let mut all_sites = Vec::new();
        for name in ["w_str_cut", "str_byte_window"] {
            let graph = crate::test_support::lower_function(llbc, name)
                .unwrap_or_else(|err| panic!("lower {name}: {err}"));
            let sites = collect_strlen_sites(&graph);
            assert!(
                !sites.is_empty(),
                "{name} must plant at least one __strlen (w_str_get_wtf8 dest is a byte view)"
            );
            for (desc, is_utf8_read, is_instance) in &sites {
                all_sites.push((name, desc.clone(), *is_utf8_read, *is_instance));
            }
        }

        let instance_sites: Vec<_> = all_sites
            .iter()
            .filter(|(_, _, _, is_instance)| *is_instance)
            .collect();
        assert!(
            instance_sites.is_empty(),
            "__strlen still sees an Instance Input at real sites: {instance_sites:?}"
        );
        let not_str_owner: Vec<_> = all_sites
            .iter()
            .filter(|(_, desc, is_utf8_read, _)| {
                !*is_utf8_read
                    && desc.as_str() != "Input ty=Str class_root=None"
                    && desc.as_str() != "str(Input ty=Str class_root=None)"
            })
            .collect();
        assert!(
            not_str_owner.is_empty(),
            "__strlen argument is not a StringRepr producer at: {not_str_owner:?}"
        );
        for name in ["w_str_cut", "str_byte_window"] {
            assert!(
                all_sites
                    .iter()
                    .any(|(n, _, is_utf8_read, _)| *n == name && *is_utf8_read),
                "{name} must still strlen the w_str_get_wtf8 FunctionPath"
            );
        }
    }

    #[test]
    fn translate_op_skips_const_int_define() {
        let value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 11); // vars[0..11]
        let op = SpaceOperation {
            result: Some(vars[1].clone()),
            kind: OpKind::ConstInt(7),
        };
        let result = translate_op(&op, &value_map, &empty_call_registry())
            .expect("ConstInt must translate to skip");
        assert!(
            result.is_empty(),
            "ConstInt define is inlined by build_value_to_hlvalue_map; \
             translate_op must yield empty Vec"
        );
    }

    #[test]
    fn translate_op_skips_const_int128_define() {
        let value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 11);
        let op = SpaceOperation {
            result: Some(vars[1].clone()),
            kind: OpKind::ConstInt128(7),
        };
        let result = translate_op(&op, &value_map, &empty_call_registry())
            .expect("ConstInt128 must translate to skip");
        assert!(
            result.is_empty(),
            "ConstInt128 define is inlined by legacy_const_define_hlvalue \
             as r_longlonglong; translate_op must yield empty Vec"
        );
    }

    #[test]
    fn translate_op_skips_const_float_define() {
        let value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 11); // vars[0..11]
        let op = SpaceOperation {
            result: Some(vars[1].clone()),
            kind: OpKind::ConstFloat(0),
        };
        let result = translate_op(&op, &value_map, &empty_call_registry())
            .expect("ConstFloat must translate to skip");
        assert!(result.is_empty());
    }

    #[test]
    fn translate_op_raw_load_lowers_to_raw_load_spaceop() {
        // RawLoad carries through as `llop.raw_load(TYPE, addr, ofs)`.
        // RESULTTYPE is args[0]; flowin binds `lltype_to_annotation` of it.
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_raw_load_fixture");
        let vars = mint_vars(&mut graph, 4);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[3].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[3].clone()),
            kind: OpKind::RawLoad {
                base: vars[1].clone(),
                offset: vars[2].clone(),
                item_ty: ValueType::Int,
                itemsize: 8,
                is_item_signed: true,
            },
        };
        let translated =
            translate_op(&op, &value_map, &empty_call_registry()).expect("RawLoad arm must lower");
        assert_eq!(translated.len(), 1);
        let lowered = &translated[0];
        assert_eq!(lowered.opname, "raw_load");
        assert_eq!(lowered.args.len(), 3);
        match &lowered.args[0] {
            Hlvalue::Constant(c) => match &c.value {
                ConstValue::LowLevelType(ll) => {
                    assert!(
                        matches!(**ll, LowLevelType::Signed),
                        "i64 raw_load TYPE is Signed, got {ll:?}"
                    );
                }
                other => panic!("raw_load TYPE must be LowLevelType, got {other:?}"),
            },
            other => panic!("raw_load TYPE must be Constant, got {other:?}"),
        }
        let Hlvalue::Variable(result) = &lowered.result else {
            panic!("RawLoad result must be a Variable");
        };
        assert!(
            result.annotation.borrow().is_none(),
            "TYPE travels on the op; flowin binds the result"
        );
    }

    #[test]
    fn translate_op_gc_load_indexed_keeps_constant_scale_and_offset() {
        // `llop.gc_load_indexed(TYPE, base, index, scale, base_ofs)`.
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_gc_load_indexed_fixture");
        let vars = mint_vars(&mut graph, 4);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[3].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[3].clone()),
            kind: OpKind::GcLoadIndexed {
                base: vars[1].clone(),
                index: vars[2].clone(),
                scale: 1,
                base_ofs: 72,
                item_ty: ValueType::Unsigned,
                itemsize: 8,
                is_item_signed: false,
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("GcLoadIndexed arm must lower");
        let [lowered] = translated.as_slice() else {
            panic!("expected one op, got {translated:?}");
        };
        assert_eq!(lowered.opname, "gc_load_indexed");
        assert_eq!(lowered.args.len(), 5);
        match &lowered.args[0] {
            Hlvalue::Constant(c) => assert!(
                matches!(&c.value, ConstValue::LowLevelType(ll) if matches!(**ll, LowLevelType::Unsigned)),
                "TYPE must be Unsigned, got {:?}",
                c.value
            ),
            other => panic!("TYPE must be Constant, got {other:?}"),
        }
        for (arg, want) in lowered.args[3..].iter().zip([1, 72]) {
            match arg {
                Hlvalue::Constant(c) => assert_eq!(c.value, ConstValue::Int(want)),
                other => panic!("scale/base_ofs must be Constant, got {other:?}"),
            }
        }
    }

    #[test]
    fn translate_op_raw_store_lowers_to_raw_store_spaceop() {
        // RawStore carries through as the `raw_store` llop; the result is
        // the Void annotation (`lltype_to_annotation(Void)`).
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_raw_store_fixture");
        let vars = mint_vars(&mut graph, 4);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[3].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: None,
            kind: OpKind::RawStore {
                base: vars[1].clone(),
                offset: vars[2].clone(),
                value: vars[3].clone(),
                item_ty: ValueType::Int,
                itemsize: 8,
                is_item_signed: true,
            },
        };
        let translated =
            translate_op(&op, &value_map, &empty_call_registry()).expect("RawStore arm must lower");
        assert_eq!(translated.len(), 1);
        let lowered = &translated[0];
        assert_eq!(lowered.opname, "raw_store");
        assert_eq!(lowered.args.len(), 3);
        let Hlvalue::Variable(result) = &lowered.result else {
            panic!("RawStore result must be a Variable");
        };
        match result.annotation.borrow().as_ref().map(|rc| (**rc).clone()) {
            Some(SomeValue::None_(_)) => {}
            other => panic!("RawStore must seed s_None, got {other:?}"),
        }
    }

    #[test]
    fn translate_op_raw_field_borrow_uses_native_slot_offset() {
        use crate::translator::rtyper::lltypesystem::lltype::{GCREF, GcKind};
        let registry = empty_call_registry();
        let owner = "BorrowedCell";
        let sid = majit_ir::descr::StructId::from_canonical(owner);
        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            sid,
            crate::call::StructLayout {
                size: 16,
                align: 8,
                gckind: GcKind::Gc,
                repr_transparent: false,
                fields: vec![crate::call::StructFieldLayout {
                    name: "slot".into(),
                    offset: 8,
                    size: 8,
                    flag: majit_ir::descr::ArrayFlag::Pointer,
                    field_type: majit_ir::value::Type::Ref,
                    rank: None,
                }],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(HashMap::new()),
            },
        );
        registry
            .bookkeeper()
            .set_struct_layouts(cc.struct_layouts_handle());
        let mut graph = LegacyGraph::new("borrow_slot");
        let vars = mint_vars(&mut graph, 2);
        vars[0].set_concretetype(Some(GCREF.clone()));
        let mut value_map = HashMap::new();
        for var in &vars {
            value_map.insert(var.clone(), Hlvalue::Variable(Variable::new()));
        }
        let op = SpaceOperation {
            result: Some(vars[1].clone()),
            kind: OpKind::FieldRead {
                base: vars[0].clone(),
                field: crate::model::FieldDescriptor::new("slot", Some(owner.into()))
                    .with_owner_id(Some(sid))
                    .with_owner_declared_gc(Some(false))
                    .with_taken_by_address(true),
                ty: ValueType::Int,
                pure: false,
            },
        };
        let lowered = translate_op(&op, &value_map, &registry).expect("slot address");
        assert_eq!(
            lowered
                .iter()
                .map(|o| o.opname.as_str())
                .collect::<Vec<_>>(),
            ["simple_call", "add"]
        );
        assert!(
            matches!(&lowered[1].args[1], Hlvalue::Constant(c) if c.value == ConstValue::Int(8))
        );
        let Hlvalue::Variable(result) = &lowered[1].result else {
            panic!("address result")
        };
        assert!(matches!(
            result.annotation.borrow().as_deref(),
            Some(SomeValue::Integer(_))
        ));
    }

    #[test]
    fn translate_op_interior_malloc_keeps_each_parent_array_type() {
        use crate::translator::rtyper::lltypesystem::lltype::{Array, Ptr, PtrTarget, Struct};
        let registry = empty_call_registry();
        let mut graph = LegacyGraph::new("interior_parents");
        let vars = mint_vars(&mut graph, 2);
        let mut value_map = HashMap::new();
        let mut pointers = Vec::new();
        for (var, name) in vars.iter().zip(["EntryA", "EntryB"]) {
            let item = LowLevelType::Struct(Box::new(Struct::new(
                name,
                vec![("value".to_string(), LowLevelType::Signed)],
            )));
            let parent = Ptr {
                TO: PtrTarget::Array(Array::gc(item.clone())),
            };
            let interior = parent._interior_ptr_type_with_index(&item);
            var.set_concretetype(Some(LowLevelType::Ptr(Box::new(Ptr {
                TO: PtrTarget::Struct(interior.clone()),
            }))));
            value_map.insert(var.clone(), Hlvalue::Variable(Variable::new()));
            let op = SpaceOperation {
                result: Some(var.clone()),
                kind: OpKind::New {
                    owner: "Interior".to_string(),
                    owner_id: None,
                },
            };
            let lowered = translate_op(&op, &value_map, &registry).expect("Interior malloc");
            assert_eq!(lowered[0].opname, "malloc");
            let Hlvalue::Variable(result) = &lowered[0].result else {
                panic!("malloc result")
            };
            let Some(SomeValue::Ptr(ptr)) =
                result.annotation.borrow().as_ref().map(|s| (**s).clone())
            else {
                panic!("Interior must be SomePtr, not a shared SomeInstance");
            };
            assert_eq!(ptr.ll_ptrtype.TO, PtrTarget::Struct(interior));
            let mut signature = LegacyGraph::new("interior_input");
            let start = signature.startblock;
            signature.block_mut(start).inputargs.push(var.clone());
            signature.block_mut(start).operations.push(SpaceOperation {
                result: Some(var.clone()),
                kind: OpKind::Input {
                    name: "item".into(),
                    ty: crate::model::ValueType::Ref(None),
                    class_root: None,
                    param: None,
                },
            });
            let cells = derive_subject_inputcells(&signature, None).expect("typed input");
            assert_eq!(cells, vec![SomeValue::Ptr(ptr.clone())]);
            pointers.push(ptr.ll_ptrtype);
        }
        assert_ne!(
            pointers[0], pointers[1],
            "each parent array owns its Interior type"
        );
    }

    #[test]
    fn translate_op_raw_malloc_lowers_to_malloc_spaceop() {
        // Scalar spill: TYPE=None, owner `Tuple<i64>`. The rtyped shape is
        // `malloc(TYPE, flags)` with flavor `raw`; `ann_malloc` seeds
        // `SomePtr(Ptr(Struct))`. `history.py` `getkind` of that raw
        // pointer is `'int'`.
        use crate::translator::rtyper::lltypesystem::lltype::{Ptr, PtrTarget};

        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_raw_malloc_fixture");
        let vars = mint_vars(&mut graph, 2);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[1].clone()),
            kind: OpKind::raw_malloc("Tuple<i64>", false, None),
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("RawMalloc arm must lower");
        assert_eq!(translated.len(), 1);
        let lowered = &translated[0];
        assert_eq!(lowered.opname, "malloc");
        assert_eq!(lowered.args.len(), 2);
        match &lowered.args[0] {
            Hlvalue::Constant(c) => match &c.value {
                ConstValue::LowLevelType(ll) => match &**ll {
                    LowLevelType::Struct(s) => assert_eq!(s._name, "Tuple<i64>"),
                    other => panic!("scalar-spill TYPE must be Struct Tuple<i64>, got {other:?}"),
                },
                other => panic!("malloc TYPE must be LowLevelType, got {other:?}"),
            },
            other => panic!("malloc TYPE must be Constant, got {other:?}"),
        }
        match &lowered.args[1] {
            Hlvalue::Constant(c) => match &c.value {
                ConstValue::Dict(map) => {
                    assert_eq!(
                        map.get(&ConstValue::byte_str("flavor")),
                        Some(&ConstValue::byte_str("raw"))
                    );
                    assert!(map.get(&ConstValue::byte_str("zero")).is_none());
                    assert!(map.get(&ConstValue::byte_str("track_allocation")).is_none());
                }
                other => panic!("malloc flags must be Dict, got {other:?}"),
            },
            other => panic!("malloc flags must be Constant, got {other:?}"),
        }
        let Hlvalue::Variable(result) = &lowered.result else {
            panic!("RawMalloc result must be a Variable");
        };
        match result.annotation.borrow().as_ref().map(|rc| (**rc).clone()) {
            Some(SomeValue::Ptr(p)) => {
                assert!(
                    matches!(&p.ll_ptrtype.TO, PtrTarget::Struct(s) if s._name == "Tuple<i64>"),
                    "ann_malloc seeds Ptr(Struct Tuple<i64>), got {:?}",
                    p.ll_ptrtype
                );
                let ptr_ll = LowLevelType::Ptr(Box::new(p.ll_ptrtype.clone()));
                assert_eq!(
                    crate::model::getkind(&ptr_ll),
                    crate::model::ConcreteType::Signed,
                    "getkind of a raw Ptr is int"
                );
                let expected = Ptr::from_container_type(raw_malloc_type_const("Tuple<i64>", &None))
                    .expect("spill Struct");
                assert_eq!(p.ll_ptrtype, expected);
            }
            other => panic!("RawMalloc must seed SomePtr(Ptr(TYPE)), got {other:?}"),
        }
    }

    #[allow(non_snake_case)]
    fn flowin_raw_malloc_result(
        owner: &str,
        TYPE: Option<LowLevelType>,
        length: Option<Variable>,
    ) -> (
        SomeValue,
        crate::translator::rtyper::lltypesystem::lltype::Ptr,
    ) {
        use crate::annotator::annrpython::RPythonAnnotator;
        use crate::flowspace::model::Block as FlowspaceBlock;
        use crate::flowspace::model::FunctionGraph as FlowspaceGraph;
        use crate::translator::rtyper::lltypesystem::lltype::Ptr;

        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("raw_malloc_ann_fixture");
        let nvars = if length.is_some() { 3 } else { 2 };
        let vars = mint_vars(&mut graph, nvars);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        if let Some(n) = length.as_ref() {
            value_map.insert(n.clone(), Hlvalue::Variable(Variable::new()));
        }
        let op = SpaceOperation {
            result: Some(vars[1].clone()),
            kind: OpKind::raw_malloc_with_flags(
                owner,
                TYPE.clone(),
                false,
                true,
                false,
                Vec::new(),
                length,
            ),
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("RawMalloc arm must lower");
        let ann = RPythonAnnotator::new(None, None, None, false);
        let startblock = FlowspaceBlock::shared(Vec::new());
        startblock.borrow_mut().operations = translated;
        let fs_graph = Rc::new(std::cell::RefCell::new(FlowspaceGraph::new(
            "raw_malloc_ann_fixture",
            startblock.clone(),
        )));
        ann.processblock(&fs_graph, &startblock)
            .expect("flowin of malloc must succeed");
        let blk = startblock.borrow();
        let Hlvalue::Variable(result) = &blk.operations[0].result else {
            panic!("malloc result must be a Variable");
        };
        let sv = result
            .annotation
            .borrow()
            .as_ref()
            .map(|rc| (**rc).clone())
            .expect("flowin must bind the malloc result");
        let expected = Ptr::from_container_type(raw_malloc_type_const(owner, &TYPE))
            .expect("malloc TYPE is a container");
        (sv, expected)
    }

    #[test]
    fn raw_malloc_spill_struct_flowin_binds_someptr_of_ptr_type() {
        use crate::translator::rtyper::lltypesystem::lltype::PtrTarget;

        let (sv, expected) = flowin_raw_malloc_result("Tuple<i64>", None, None);
        let SomeValue::Ptr(p) = sv else {
            panic!("ann_malloc of the spill Struct is SomePtr, got {sv:?}");
        };
        assert_eq!(p.ll_ptrtype, expected);
        assert!(
            matches!(&p.ll_ptrtype.TO, PtrTarget::Struct(s) if s._name == "Tuple<i64>"),
            "TYPE is the spill Struct, got {:?}",
            p.ll_ptrtype
        );
        assert_eq!(
            crate::model::getkind(
                &crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Ptr(Box::new(
                    p.ll_ptrtype.clone()
                ))
            ),
            crate::model::ConcreteType::Signed
        );
    }

    #[test]
    fn raw_malloc_varsize_char_flowin_binds_someptr_of_ptr_array() {
        use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, PtrTarget};
        use crate::translator::rtyper::lltypesystem::rffi::CArray;

        let mut graph = LegacyGraph::new("raw_malloc_varsize_ann_fixture");
        let n = graph.alloc_value_var();
        let array_ll = LowLevelType::Array(Box::new(CArray(LowLevelType::Char)));
        let (sv, expected) = flowin_raw_malloc_result("Array(Char)", Some(array_ll), Some(n));
        let SomeValue::Ptr(p) = sv else {
            panic!("ann_malloc of Array(Char) is SomePtr, got {sv:?}");
        };
        assert_eq!(p.ll_ptrtype, expected);
        assert!(
            matches!(&p.ll_ptrtype.TO, PtrTarget::Array(a) if matches!(a.OF, LowLevelType::Char)),
            "TYPE is Array(Char), got {:?}",
            p.ll_ptrtype
        );
        assert_eq!(
            crate::model::getkind(&LowLevelType::Ptr(Box::new(p.ll_ptrtype.clone()))),
            crate::model::ConcreteType::Signed
        );
    }

    #[test]
    fn translate_op_raw_free_lowers_to_free_spaceop() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_raw_free_fixture");
        let vars = mint_vars(&mut graph, 2);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: None,
            kind: OpKind::RawFree {
                ptr: vars[1].clone(),
            },
        };
        let translated =
            translate_op(&op, &value_map, &empty_call_registry()).expect("RawFree arm must lower");
        assert_eq!(translated.len(), 1);
        let lowered = &translated[0];
        assert_eq!(lowered.opname, "free");
        assert_eq!(lowered.args.len(), 2);
        let Hlvalue::Variable(result) = &lowered.result else {
            panic!("RawFree result must be a Variable");
        };
        match result.annotation.borrow().as_ref().map(|rc| (**rc).clone()) {
            Some(SomeValue::None_(_)) => {}
            other => panic!("RawFree must seed s_None, got {other:?}"),
        }
    }

    fn flowin_raw_load_item_annotation(
        item_ty: ValueType,
        itemsize: usize,
        is_item_signed: bool,
    ) -> SomeValue {
        use crate::annotator::annrpython::RPythonAnnotator;
        use crate::flowspace::model::Block as FlowspaceBlock;
        use crate::flowspace::model::FunctionGraph as FlowspaceGraph;

        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("raw_load_ann_fixture");
        let vars = mint_vars(&mut graph, 4);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[3].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[3].clone()),
            kind: OpKind::RawLoad {
                base: vars[1].clone(),
                offset: vars[2].clone(),
                item_ty,
                itemsize,
                is_item_signed,
            },
        };
        let translated =
            translate_op(&op, &value_map, &empty_call_registry()).expect("RawLoad arm must lower");
        let ann = RPythonAnnotator::new(None, None, None, false);
        let startblock = FlowspaceBlock::shared(Vec::new());
        startblock.borrow_mut().operations = translated;
        let fs_graph = Rc::new(std::cell::RefCell::new(FlowspaceGraph::new(
            "raw_load_ann_fixture",
            startblock.clone(),
        )));
        ann.processblock(&fs_graph, &startblock)
            .expect("flowin of raw_load must succeed");
        let blk = startblock.borrow();
        let Hlvalue::Variable(result) = &blk.operations[0].result else {
            panic!("raw_load result must be a Variable");
        };
        result
            .annotation
            .borrow()
            .as_ref()
            .map(|rc| (**rc).clone())
            .expect("flowin must bind the raw_load result")
    }

    #[test]
    fn raw_load_i64_u8_f64_flowin_binds_lltype_to_annotation() {
        match flowin_raw_load_item_annotation(ValueType::Int, 8, true) {
            SomeValue::Integer(i) => {
                assert!(!i.unsigned, "i64 is signed");
                assert_eq!(i.knowntype(), KnownType::Int);
            }
            other => panic!("i64 raw_load must bind SomeInteger, got {other:?}"),
        }
        match flowin_raw_load_item_annotation(ValueType::Unsigned, 1, false) {
            SomeValue::Integer(i) => {
                assert!(i.unsigned, "u8 is unsigned");
                assert_eq!(i.knowntype(), KnownType::Ruint);
            }
            other => panic!("u8 raw_load must bind SomeInteger unsigned, got {other:?}"),
        }
        match flowin_raw_load_item_annotation(ValueType::Int, 1, false) {
            SomeValue::Integer(i) => {
                assert!(
                    i.unsigned,
                    "1-byte unsigned Int is rffi.UCHAR, not lltype.Char"
                );
                assert_eq!(i.knowntype(), KnownType::Ruint);
            }
            other => {
                panic!("1-byte unsigned Int raw_load must bind SomeInteger unsigned, got {other:?}")
            }
        }
        match flowin_raw_load_item_annotation(ValueType::Float, 8, false) {
            SomeValue::Float(_) => {}
            other => panic!("f64 raw_load must bind SomeFloat, got {other:?}"),
        }
    }

    #[test]
    fn translate_op_binop_lowers_to_passthrough_spaceop() {
        // BinOp arm: `add` / `sub` / `lt` / ... pass through to a
        // flowspace SpaceOperation with the same opname; lhs/rhs args
        // get resolved via lookup_operand and the result Hlvalue via
        // resolve_result_hlvalue.
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let lhs_var = Hlvalue::Variable(Variable::new());
        let rhs_var = Hlvalue::Variable(Variable::new());
        let result_var = Hlvalue::Variable(Variable::new());
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 11); // vars[0..11]
        value_map.insert(vars[1].clone(), lhs_var.clone());
        value_map.insert(vars[2].clone(), rhs_var.clone());
        value_map.insert(vars[3].clone(), result_var.clone());

        let op = SpaceOperation {
            result: Some(vars[3].clone()),
            kind: OpKind::BinOp {
                op: "add".to_string(),
                lhs: vars[1].clone(),
                rhs: vars[2].clone(),
                result_ty: ValueType::Int,
            },
        };
        let translated =
            translate_op(&op, &value_map, &empty_call_registry()).expect("BinOp arm must lower");
        assert_eq!(translated.len(), 1, "BinOp lowers to exactly one SpaceOp");
        let lowered = &translated[0];
        assert_eq!(lowered.opname, "add", "opname passes through unchanged");
        assert_eq!(lowered.args.len(), 2);
    }

    #[test]
    fn translate_op_getslice_lowers_to_getslice_spaceop() {
        // GetSlice arm: the three `(list, start, stop)` operands route
        // through lookup_operand and the result via resolve_result_hlvalue,
        // producing a flowspace `getslice` SpaceOperation the annotator's
        // list handler (unaryop.rs) consumes.
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_getslice_fixture");
        let vars = mint_vars(&mut graph, 11); // vars[0..11]
        for slot in [1, 2, 3, 4] {
            value_map.insert(vars[slot].clone(), Hlvalue::Variable(Variable::new()));
        }

        let op = SpaceOperation {
            result: Some(vars[4].clone()),
            kind: OpKind::GetSlice {
                args: vec![vars[1].clone(), vars[2].clone(), vars[3].clone()],
            },
        };
        let translated =
            translate_op(&op, &value_map, &empty_call_registry()).expect("GetSlice arm must lower");
        assert_eq!(
            translated.len(),
            1,
            "GetSlice lowers to exactly one SpaceOp"
        );
        let lowered = &translated[0];
        assert_eq!(lowered.opname, "getslice", "opname is getslice");
        assert_eq!(
            lowered.args.len(),
            3,
            "getslice carries (list, start, stop)"
        );
    }

    #[test]
    fn translate_op_binop_undefined_lhs_surfaces_invariant_break() {
        // BinOp arm threads operand lookups through lookup_operand, so a
        // missing lhs surfaces the "adapter invariant broken" message
        // rather than a silent panic.
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 100); // vars[0..100]
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[3].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[3].clone()),
            kind: OpKind::BinOp {
                op: "add".to_string(),
                lhs: vars[99].clone(), // not in value_map
                rhs: vars[2].clone(),
                result_ty: ValueType::Int,
            },
        };
        let err = translate_op(&op, &value_map, &empty_call_registry())
            .expect_err("undefined BinOp operand must surface invariant break");
        let msg = format!("{err}");
        assert!(msg.contains("undefined operand"));
    }

    #[test]
    fn translate_op_call_function_path_lowers_to_simple_call() {
        // Call::FunctionPath → `simple_call(callable_host, args...)` per
        // `flowspace/operation.py SimpleCall.opname = 'simple_call'`.
        // The callable Constant wraps the `CallRegistry` entry's
        // synthetic `HostObject::UserFunction` so the rtyper's
        // `bookkeeper.getdesc` short-circuits onto the registered
        // FunctionDesc.
        use crate::flowspace::argument::Signature;
        use crate::translator::rtyper::call_registry::FunctionPathKey;
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 11); // vars[0..11]
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        let registry = empty_call_registry();
        registry.get_or_register(
            FunctionPathKey::from_segments(["a", "b"]),
            Signature::new(vec!["x".into()], None, None),
        );
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: vec!["a".into(), "b".into()],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![vars[1].clone()]),
                result_ty: ValueType::Int,
            },
        };
        let translated =
            translate_op(&op, &value_map, &registry).expect("Call::FunctionPath must lower");
        assert_eq!(translated.len(), 1);
        let lowered = &translated[0];
        assert_eq!(lowered.opname, "simple_call");
        assert_eq!(lowered.args.len(), 2, "callable + 1 arg");
        let Hlvalue::Constant(ref callable) = lowered.args[0] else {
            panic!("simple_call callable must be a Constant");
        };
        let ConstValue::HostObject(ref host) = callable.value else {
            panic!("FunctionPath callable must be ConstValue::HostObject");
        };
        // Synthetic GraphFunc takes the last path segment as its
        // `__name__`, mirroring upstream `func.__name__` (the leaf
        // identifier, not the dotted module path).
        assert_eq!(host.qualname(), "b");
    }

    #[test]
    fn translate_op_jit_force_virtualizable_bypasses_runtime_helper_graph() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_force_virtualizable_fixture");
        let vars = mint_vars(&mut graph, 3);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: vec![
                        "pyre_interpreter".into(),
                        "executioncontext".into(),
                        "jit_force_virtualizable".into(),
                    ],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![vars[1].clone()]),
                result_ty: ValueType::Void,
            },
        };

        // No CallRegistry entry is intentional: upstream rtyping emits this
        // force as an LLOp and does not annotate its runtime implementation.
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("jit_force_virtualizable must lower through ExtRegistry");
        assert_eq!(translated.len(), 1);
        let lowered = &translated[0];
        assert_eq!(lowered.opname, "simple_call");
        let Hlvalue::Constant(callable) = &lowered.args[0] else {
            panic!("marker callable must be constant");
        };
        let ConstValue::HostObject(host) = &callable.value else {
            panic!("marker callable must be a HostObject");
        };
        assert_eq!(
            host.qualname(),
            "pyre_interpreter.executioncontext.jit_force_virtualizable"
        );
        assert!(crate::translator::rtyper::extregistry::is_registered(
            &callable.value
        ));
    }

    #[test]
    fn translate_op_jit_force_quasi_immutable_method_bypasses_invalidation_body() {
        use crate::flowspace::argument::Signature;
        use crate::flowspace::model::GraphFunc;
        use crate::translator::rtyper::call_registry::FunctionPathKey;

        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_force_quasi_immutable_fixture");
        let vars = mint_vars(&mut graph, 4);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[3].clone(), Hlvalue::Variable(Variable::new()));
        let path = crate::parse::CallPath::for_impl_method("Function", "jit_force_quasi_immutable");
        let mut func = GraphFunc::new(
            "jit_force_quasi_immutable",
            Constant::new(ConstValue::Dict(Default::default())),
        );
        func._jit_llop_ = Some("jit_force_quasi_immutable".into());
        let registry = empty_call_registry();
        registry.get_or_register_with_func(
            FunctionPathKey::from(&path),
            Signature::new(vec!["self".into(), "mutatefieldname".into()], None, None),
            func,
        );
        let op = SpaceOperation {
            result: Some(vars[3].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::Method {
                    name: "jit_force_quasi_immutable".to_string(),
                    receiver_root: Some("Function".to_string()),
                    resolved_path: Some(path),
                    fun_decl_id: None,
                    branch_payloads: None,
                },
                args: crate::model::call_args(vec![vars[1].clone(), vars[2].clone()]),
                result_ty: ValueType::Void,
            },
        };

        let translated = translate_op(&op, &value_map, &registry)
            .expect("jit_force_quasi_immutable must lower through ExtRegistry");
        assert_eq!(translated.len(), 1);
        let lowered = &translated[0];
        assert_eq!(lowered.opname, "simple_call");
        let Hlvalue::Constant(callable) = &lowered.args[0] else {
            panic!("marker callable must be constant");
        };
        let ConstValue::HostObject(host) = &callable.value else {
            panic!("marker callable must be a HostObject");
        };
        assert_eq!(
            host.qualname(),
            "rpython.rtyper.lltypesystem.lloperation.llop.jit_force_quasi_immutable"
        );
        assert!(crate::translator::rtyper::extregistry::is_registered(
            &callable.value
        ));
    }

    #[test]
    fn translate_catalogued_llop_call_uses_declared_bool_resulttype() {
        use crate::flowspace::argument::Signature;
        use crate::flowspace::model::GraphFunc;
        use crate::translator::rtyper::call_registry::FunctionPathKey;
        use crate::translator::rtyper::lltypesystem::lltype::FuncType;

        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_catalogued_llop_bool_fixture");
        let vars = mint_vars(&mut graph, 7);
        let mapped_operands: Vec<Hlvalue> = (1..6)
            .map(|i| {
                let mapped = Hlvalue::Variable(Variable::new());
                value_map.insert(vars[i].clone(), mapped.clone());
                mapped
            })
            .collect();
        let mapped_result = Hlvalue::Variable(Variable::new());
        value_map.insert(vars[6].clone(), mapped_result.clone());
        let registry = empty_call_registry();
        let mut func = GraphFunc::new(
            "gc_writebarrier_before_copy",
            Constant::new(ConstValue::Dict(Default::default())),
        );
        func._jit_llop_ = Some("gc_writebarrier_before_copy".into());
        let entry = registry.get_or_register_with_func(
            FunctionPathKey::from_segments(["gc_hook", "gc_writebarrier_before_copy"]),
            Signature::new(
                vec![
                    "source".into(),
                    "dest".into(),
                    "source_start".into(),
                    "dest_start".into(),
                    "length".into(),
                ],
                None,
                None,
            ),
            func,
        );
        entry.set_declared_funcptr_type(FuncType {
            args: vec![
                LowLevelType::Signed,
                LowLevelType::Signed,
                LowLevelType::Signed,
                LowLevelType::Signed,
                LowLevelType::Signed,
            ],
            result: LowLevelType::Bool,
        });
        let op = SpaceOperation {
            result: Some(vars[6].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: vec!["gc_hook".into(), "gc_writebarrier_before_copy".into()],
                    resolved_path: None,
                    fun_decl_id: None,
                    specialization: crate::parse::GraphSpecialization::Regular,
                    generic_rust_args: Vec::new(),
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![
                    vars[1].clone(),
                    vars[2].clone(),
                    vars[3].clone(),
                    vars[4].clone(),
                    vars[5].clone(),
                ]),
                result_ty: ValueType::Bool,
            },
        };

        let translated = translate_op(&op, &value_map, &registry)
            .expect("catalogued Bool-result llop must lower");
        assert_eq!(translated.len(), 1);
        let lowered = &translated[0];
        assert_eq!(lowered.opname, "simple_call");
        assert_eq!(lowered.args.len(), 7);
        let Hlvalue::Constant(callable) = &lowered.args[0] else {
            panic!("llop callable must be constant");
        };
        let ConstValue::HostObject(host) = &callable.value else {
            panic!("llop callable must be a HostObject");
        };
        assert_eq!(
            host.qualname(),
            "rpython.rtyper.lltypesystem.lloperation.llop.gc_writebarrier_before_copy"
        );
        let Hlvalue::Constant(resulttype) = &lowered.args[1] else {
            panic!("RESULTTYPE must be constant");
        };
        match &resulttype.value {
            ConstValue::LowLevelType(ll) => assert_eq!(**ll, LowLevelType::Bool),
            other => panic!("RESULTTYPE must be LowLevelType(Bool), got {other:?}"),
        }
        assert_eq!(lowered.args[2..].len(), 5);
        assert_eq!(&lowered.args[2..], mapped_operands.as_slice());
        assert_eq!(lowered.result, mapped_result);
    }

    #[test]
    fn translate_catalogued_llop_call_missing_funcptr_type_is_err() {
        use crate::flowspace::argument::Signature;
        use crate::flowspace::model::GraphFunc;
        use crate::translator::rtyper::call_registry::FunctionPathKey;

        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_catalogued_llop_missing_resulttype_fixture");
        let vars = mint_vars(&mut graph, 7);
        for i in 1..6 {
            value_map.insert(vars[i].clone(), Hlvalue::Variable(Variable::new()));
        }
        value_map.insert(vars[6].clone(), Hlvalue::Variable(Variable::new()));
        let registry = empty_call_registry();
        let mut func = GraphFunc::new(
            "gc_writebarrier_before_copy",
            Constant::new(ConstValue::Dict(Default::default())),
        );
        func._jit_llop_ = Some("gc_writebarrier_before_copy".into());
        registry.get_or_register_with_func(
            FunctionPathKey::from_segments(["gc_hook", "gc_writebarrier_before_copy"]),
            Signature::new(
                vec![
                    "source".into(),
                    "dest".into(),
                    "source_start".into(),
                    "dest_start".into(),
                    "length".into(),
                ],
                None,
                None,
            ),
            func,
        );
        let op = SpaceOperation {
            result: Some(vars[6].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: vec!["gc_hook".into(), "gc_writebarrier_before_copy".into()],
                    resolved_path: None,
                    fun_decl_id: None,
                    specialization: crate::parse::GraphSpecialization::Regular,
                    generic_rust_args: Vec::new(),
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![
                    vars[1].clone(),
                    vars[2].clone(),
                    vars[3].clone(),
                    vars[4].clone(),
                    vars[5].clone(),
                ]),
                result_ty: ValueType::Bool,
            },
        };

        let translated = translate_op(&op, &value_map, &registry);
        let err = translated.expect_err("missing FuncType is RESULTTYPE missing");
        assert!(err.to_string().contains("RESULTTYPE missing"), "got {err}");
    }

    #[test]
    fn translate_op_same_named_method_without_jit_llop_is_ordinary_getattr() {
        use crate::flowspace::argument::Signature;
        use crate::flowspace::model::GraphFunc;
        use crate::translator::rtyper::call_registry::FunctionPathKey;

        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_force_quasi_immutable_unmarked_fixture");
        let vars = mint_vars(&mut graph, 4);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[3].clone(), Hlvalue::Variable(Variable::new()));
        let path = crate::parse::CallPath::for_impl_method("Function", "jit_force_quasi_immutable");
        let func = GraphFunc::new(
            "jit_force_quasi_immutable",
            Constant::new(ConstValue::Dict(Default::default())),
        );
        let registry = empty_call_registry();
        registry.get_or_register_with_func(
            FunctionPathKey::from(&path),
            Signature::new(vec!["self".into(), "mutatefieldname".into()], None, None),
            func,
        );
        let op = SpaceOperation {
            result: Some(vars[3].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::Method {
                    name: "jit_force_quasi_immutable".to_string(),
                    receiver_root: Some("Function".to_string()),
                    resolved_path: Some(path),
                    fun_decl_id: None,
                    branch_payloads: None,
                },
                args: crate::model::call_args(vec![vars[1].clone(), vars[2].clone()]),
                result_ty: ValueType::Void,
            },
        };

        let translated = translate_op(&op, &value_map, &registry)
            .expect("unmarked same-named method lowers as getattr + simple_call");
        assert_eq!(translated.len(), 2);
        assert_eq!(translated[0].opname, "getattr");
        assert_eq!(translated[1].opname, "simple_call");
        let Hlvalue::Constant(name_const) = &translated[0].args[1] else {
            panic!("getattr name must be constant");
        };
        assert_eq!(
            name_const.value,
            ConstValue::byte_str("jit_force_quasi_immutable")
        );
        assert!(
            matches!(translated[1].args[0], Hlvalue::Variable(_)),
            "ordinary method call args[0] is the bound method, not the ExtRegistry llop"
        );
    }

    #[test]
    fn translate_op_hint_access_directly_is_the_hint_entry_simple_call() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_hint_access_directly_fixture");
        let vars = mint_vars(&mut graph, 3);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::Hint {
                value: vars[1].clone(),
                kind: crate::hints::HintKind::AccessDirectly,
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("access_directly hint must reify the rlib/jit.py Entry");
        assert_eq!(translated.len(), 1);
        let lowered = &translated[0];
        assert_eq!(lowered.opname, "simple_call");
        let Hlvalue::Constant(callable) = &lowered.args[0] else {
            panic!("hint callable must be constant");
        };
        let ConstValue::HostObject(host) = &callable.value else {
            panic!("hint callable must be a HostObject");
        };
        assert_eq!(host.qualname(), "majit_metainterp.jit.hint_access_directly");
        assert!(crate::annotator::builtin::is_registered(host.qualname()));
    }

    #[test]
    fn translate_op_hint_promote_reifies_hint_promote_entry() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_hint_promote_fixture");
        let vars = mint_vars(&mut graph, 3);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::Hint {
                value: vars[1].clone(),
                kind: crate::hints::HintKind::Promote,
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("promote hint reifies to hint_promote simple_call");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "simple_call");
        let Hlvalue::Constant(callable) = &translated[0].args[0] else {
            panic!("hint callable must be constant");
        };
        let ConstValue::HostObject(host) = &callable.value else {
            panic!("hint callable must be a HostObject");
        };
        assert_eq!(host.qualname(), "majit_metainterp.jit.hint_promote");
        assert!(crate::annotator::builtin::is_registered(host.qualname()));
    }

    #[test]
    fn translate_op_reload_top_root_is_the_annotator_identity() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_reload_top_root_fixture");
        let vars = mint_vars(&mut graph, 3);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: vec![
                        "pyre_object".into(),
                        "gc_roots".into(),
                        "reload_top_root".into(),
                    ],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![vars[1].clone()]),
                result_ty: ValueType::Ref(None),
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("reload_top_root must not walk the residual body");
        assert_eq!(translated.len(), 1);
        let lowered = &translated[0];
        assert_eq!(lowered.opname, "simple_call");
        let Hlvalue::Constant(callable) = &lowered.args[0] else {
            panic!("reload callable must be constant");
        };
        let ConstValue::HostObject(host) = &callable.value else {
            panic!("reload callable must be a HostObject");
        };
        assert_eq!(host.qualname(), "pyre_object.gc_roots.reload_top_root");
        assert!(crate::annotator::builtin::is_registered(host.qualname()));
    }

    #[test]
    fn translate_op_try_gc_current_object_address_is_the_annotator_identity() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_try_gc_current_object_address_fixture");
        let vars = mint_vars(&mut graph, 3);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::function_path([
                    "pyre_object",
                    "gc_hook",
                    "try_gc_current_object_address",
                ]),
                args: crate::model::call_args(vec![vars[1].clone()]),
                result_ty: ValueType::Ref(None),
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("try_gc_current_object_address must not walk the residual body");
        assert_eq!(translated.len(), 1);
        let lowered = &translated[0];
        assert_eq!(lowered.opname, "simple_call");
        let Hlvalue::Constant(callable) = &lowered.args[0] else {
            panic!("try_gc callable must be constant");
        };
        let ConstValue::HostObject(host) = &callable.value else {
            panic!("try_gc callable must be a HostObject");
        };
        assert_eq!(
            host.qualname(),
            "pyre_object.gc_hook.try_gc_current_object_address"
        );
        assert!(crate::annotator::builtin::is_registered(host.qualname()));
    }

    #[test]
    fn translate_op_user_gc_hook_try_gc_current_object_address_stays_ordinary() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_user_try_gc_current_object_address_fixture");
        let vars = mint_vars(&mut graph, 3);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::function_path([
                    "user",
                    "gc_hook",
                    "try_gc_current_object_address",
                ]),
                args: crate::model::call_args(vec![vars[1].clone()]),
                result_ty: ValueType::Ref(None),
            },
        };
        let err = translate_op(&op, &value_map, &empty_call_registry())
            .expect_err("user::gc_hook::try_gc_current_object_address must stay an ordinary call");
        let msg = format!("{err}");
        assert!(
            msg.contains("not registered in CallRegistry"),
            "ordinary user call must not become the GC identity builtin, got: {msg}"
        );
    }

    #[test]
    fn translate_op_try_gc_current_object_address_reexport_is_the_annotator_identity() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_try_gc_reexport_fixture");
        let vars = mint_vars(&mut graph, 3);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::function_path([
                    "pyre_object",
                    "try_gc_current_object_address",
                ]),
                args: crate::model::call_args(vec![vars[1].clone()]),
                result_ty: ValueType::Ref(None),
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("crate-root re-export is the same identity");
        let Hlvalue::Constant(callable) = &translated[0].args[0] else {
            panic!("try_gc re-export callable must be constant");
        };
        let ConstValue::HostObject(host) = &callable.value else {
            panic!("try_gc re-export callable must be a HostObject");
        };
        assert_eq!(
            host.qualname(),
            "pyre_object.gc_hook.try_gc_current_object_address"
        );
    }

    #[test]
    fn translate_op_array_repeat_expands_to_newlist_then_mul() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_array_repeat_fixture");
        let vars = mint_vars(&mut graph, 4);
        let fill = Hlvalue::Variable(Variable::new());
        let count = Hlvalue::Variable(Variable::new());
        let result = Hlvalue::Variable(Variable::new());
        value_map.insert(vars[1].clone(), fill.clone());
        value_map.insert(vars[2].clone(), count.clone());
        value_map.insert(vars[3].clone(), result.clone());

        let op = SpaceOperation {
            result: Some(vars[3].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: vec!["__array_repeat".into()],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![vars[1].clone(), vars[2].clone()]),
                result_ty: ValueType::Int,
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("two-arg __array_repeat must lower");
        assert_eq!(translated.len(), 2);
        assert_eq!(translated[0].opname, "newlist");
        assert_eq!(translated[0].args, vec![fill.clone()]);
        assert_eq!(translated[1].opname, "mul");
        assert_eq!(translated[1].args[0], translated[0].result);
        assert_eq!(translated[1].args[1], count);
        assert_eq!(translated[1].result, result);
    }

    #[test]
    fn translate_runtime_capacity_helper_becomes_newlist_hint() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_newlist_hint_fixture");
        let vars = mint_vars(&mut graph, 2);
        let hint = Hlvalue::Variable(Variable::new());
        let result = Hlvalue::Variable(Variable::new());
        value_map.insert(vars[0].clone(), hint.clone());
        value_map.insert(vars[1].clone(), result.clone());
        let op = SpaceOperation {
            result: Some(vars[1].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: vec![
                        "pyre_interpreter".into(),
                        "builtins".into(),
                        "try_pyobject_vec_with_capacity".into(),
                    ],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![vars[0].clone()]),
                result_ty: ValueType::Ref(None),
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("try_pyobject_vec_with_capacity must lower as the newlist_hint intrinsic");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "newlist_hint");
        assert_eq!(translated[0].args, vec![hint]);
        assert_eq!(translated[0].result, result);
        assert!(op_canraise(&op.kind));
    }

    #[test]
    fn translate_extend_with_charp_becomes_extend_with_charp() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_extend_with_charp_fixture");
        let vars = mint_vars(&mut graph, 3);
        let lst = Hlvalue::Variable(Variable::new());
        let cp = Hlvalue::Variable(Variable::new());
        let count = Hlvalue::Variable(Variable::new());
        value_map.insert(vars[0].clone(), lst.clone());
        value_map.insert(vars[1].clone(), cp.clone());
        value_map.insert(vars[2].clone(), count.clone());
        let op = SpaceOperation {
            result: None,
            kind: OpKind::ExtendWithCharp {
                lst: vars[0].clone(),
                cp: vars[1].clone(),
                count: vars[2].clone(),
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("ExtendWithCharp must lower as extend_with_charp");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "extend_with_charp");
        assert_eq!(translated[0].args, vec![lst, cp, count]);
        assert!(op_canraise(&op.kind));
    }

    fn assert_truncate_len_min_delslice(
        translated: &[crate::flowspace::model::SpaceOperation],
        receiver: &Hlvalue,
        new_len: &Hlvalue,
        result: &Hlvalue,
    ) {
        assert_eq!(translated.len(), 3);
        assert_eq!(translated[0].opname, "len");
        assert_eq!(translated[0].args, vec![receiver.clone()]);
        let cur_len = &translated[0].result;
        assert_eq!(translated[1].opname, "simple_call");
        assert_eq!(translated[1].args.len(), 3);
        let Hlvalue::Constant(ref min_const) = translated[1].args[0] else {
            panic!("truncate min callable must be a Constant");
        };
        let ConstValue::HostObject(ref host) = min_const.value else {
            panic!("truncate min callable must be a HostObject");
        };
        assert_eq!(host.qualname(), "min");
        assert_eq!(translated[1].args[1], *new_len);
        assert_eq!(translated[1].args[2], *cur_len);
        let start = &translated[1].result;
        assert_eq!(translated[2].opname, "delslice");
        assert_eq!(translated[2].args.len(), 3);
        assert_eq!(translated[2].args[0], *receiver);
        assert_eq!(translated[2].args[1], *start);
        let Hlvalue::Constant(ref stop) = translated[2].args[2] else {
            panic!("delslice stop must be Constant None");
        };
        assert!(
            matches!(stop.value, ConstValue::None),
            "del l[min(n, len(l)):] stop is None, got {:?}",
            stop.value
        );
        assert_eq!(translated[2].result, *result);
    }

    #[test]
    fn translate_op_vec_set_len_lowers_to_setattr_len() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_vec_set_len_fixture");
        let vars = mint_vars(&mut graph, 3);
        let receiver = Hlvalue::Variable(Variable::new());
        let new_len = Hlvalue::Variable(Variable::new());
        let result = Hlvalue::Variable(Variable::new());
        value_map.insert(vars[0].clone(), receiver.clone());
        value_map.insert(vars[1].clone(), new_len.clone());
        value_map.insert(vars[2].clone(), result.clone());
        for segments in [
            vec!["vec".into(), "Vec".into(), "set_len".into()],
            vec![
                "alloc".into(),
                "vec".into(),
                "<Impl>".into(),
                "set_len".into(),
            ],
        ] {
            let op = SpaceOperation {
                result: Some(vars[2].clone()),
                kind: OpKind::Call {
                    target: crate::model::CallTarget::FunctionPath {
                        segments,
                        resolved_path: None,
                        fun_decl_id: None,
                        generic_rust_args: Vec::new(),
                        specialization: crate::parse::GraphSpecialization::Regular,
                        is_closure_body: false,
                    },
                    args: crate::model::call_args(vec![vars[0].clone(), vars[1].clone()]),
                    result_ty: ValueType::Void,
                },
            };
            assert!(
                !op_canraise(&op.kind),
                "Vec::set_len lowers to setattr, which does not raise"
            );
            let translated = translate_op(&op, &value_map, &empty_call_registry())
                .expect("Vec::set_len must lower to setattr of len");
            assert_eq!(translated.len(), 1);
            assert_eq!(translated[0].opname, "setattr");
            assert_eq!(translated[0].args.len(), 3);
            assert_eq!(translated[0].args[0], receiver);
            let Hlvalue::Constant(ref name_const) = translated[0].args[1] else {
                panic!("set_len field name must be a Constant");
            };
            assert!(matches!(
                &name_const.value,
                ConstValue::ByteStr(bytes) if bytes == b"len"
            ));
            assert_eq!(translated[0].args[2], new_len);
            assert_eq!(translated[0].result, result);
        }
    }

    #[test]
    fn translate_op_vec_pop_marker_chains_getattr_simple_call() {
        // `[__vec_pop](recv)` → `getattr(recv, "pop") + simple_call(bound)`,
        // the same method shape as `Vec::push`; reaches
        // `ListRepr::rtype_method("pop")` (`rlist.py` `rtype_method_pop`).
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_vec_pop_fixture");
        let vars = mint_vars(&mut graph, 2);
        let recv = Hlvalue::Variable(Variable::new());
        let result_var = Hlvalue::Variable(Variable::new());
        value_map.insert(vars[0].clone(), recv.clone());
        value_map.insert(vars[1].clone(), result_var.clone());
        let op = SpaceOperation {
            result: Some(vars[1].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: crate::front::vec_pop::vec_pop_op_segments(),
                    resolved_path: None,
                    fun_decl_id: None,
                    specialization: crate::parse::GraphSpecialization::Regular,
                    generic_rust_args: Vec::new(),
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![vars[0].clone()]),
                result_ty: ValueType::Ref(None),
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("[__vec_pop] marker must lower");
        assert_eq!(translated.len(), 2);
        assert_eq!(translated[0].opname, "getattr");
        assert_eq!(translated[0].args.len(), 2);
        assert_eq!(translated[0].args[0], recv);
        let Hlvalue::Constant(ref name_const) = translated[0].args[1] else {
            panic!("pop getattr name must be a Constant");
        };
        assert!(matches!(
            name_const.value,
            ConstValue::ByteStr(ref bytes) if bytes == b"pop"
        ));
        let bound = &translated[0].result;
        assert_eq!(translated[1].opname, "simple_call");
        assert_eq!(translated[1].args.len(), 1);
        assert_eq!(&translated[1].args[0], bound);
        assert_eq!(translated[1].result, result_var);
    }

    #[test]
    fn translate_op_vec_truncate_lowers_to_delslice_startonly() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_vec_truncate_fixture");
        let vars = mint_vars(&mut graph, 3);
        let receiver = Hlvalue::Variable(Variable::new());
        let new_len = Hlvalue::Variable(Variable::new());
        let result = Hlvalue::Variable(Variable::new());
        value_map.insert(vars[0].clone(), receiver.clone());
        value_map.insert(vars[1].clone(), new_len.clone());
        value_map.insert(vars[2].clone(), result.clone());
        for segments in [
            vec!["vec".into(), "Vec".into(), "truncate".into()],
            vec![
                "alloc".into(),
                "vec".into(),
                "<Impl>".into(),
                "truncate".into(),
            ],
        ] {
            let op = SpaceOperation {
                result: Some(vars[2].clone()),
                kind: OpKind::Call {
                    target: crate::model::CallTarget::FunctionPath {
                        segments,
                        resolved_path: None,
                        is_closure_body: false,
                        fun_decl_id: None,
                        generic_rust_args: Vec::new(),
                        specialization: crate::parse::GraphSpecialization::Regular,
                    },
                    args: crate::model::call_args(vec![vars[0].clone(), vars[1].clone()]),
                    result_ty: ValueType::Void,
                },
            };
            assert!(
                !op_canraise(&op.kind),
                "Vec::truncate lowers to len + min + delslice, which do not raise"
            );
            let translated = translate_op(&op, &value_map, &empty_call_registry())
                .expect("Vec::truncate must lower to len + min + delslice");
            assert_truncate_len_min_delslice(&translated, &receiver, &new_len, &result);
        }
    }

    #[test]
    fn translate_op_dropped_vec_drain_range_lowers_to_delslice_startstop() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_vec_drain_fixture");
        let vars = mint_vars(&mut graph, 4);
        let receiver = Hlvalue::Variable(Variable::new());
        let start = Hlvalue::Variable(Variable::new());
        let stop = Hlvalue::Variable(Variable::new());
        let result = Hlvalue::Variable(Variable::new());
        value_map.insert(vars[0].clone(), receiver.clone());
        value_map.insert(vars[1].clone(), start.clone());
        value_map.insert(vars[2].clone(), stop.clone());
        value_map.insert(vars[3].clone(), result.clone());
        let op = SpaceOperation {
            result: Some(vars[3].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: vec!["__delslice_range".into()],
                    resolved_path: None,
                    is_closure_body: false,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                },
                args: crate::model::call_args(vec![
                    vars[0].clone(),
                    vars[1].clone(),
                    vars[2].clone(),
                ]),
                result_ty: ValueType::Void,
            },
        };
        assert!(
            !op_canraise(&op.kind),
            "dropped Vec::drain(a..b) lowers to delslice, which does not raise"
        );
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("dropped Vec::drain(a..b) must lower to delslice startstop");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "delslice");
        assert_eq!(translated[0].args, vec![receiver, start, stop]);
        assert_eq!(translated[0].result, result);
    }

    #[test]
    fn vec_drain_function_path_is_not_high_level_without_marker() {
        for segments in [
            vec!["vec".into(), "Vec".into(), "drain".into()],
            vec![
                "alloc".into(),
                "vec".into(),
                "<Impl>".into(),
                "drain".into(),
            ],
        ] {
            assert!(
                function_path_high_level_kind(&segments, 2).is_none(),
                "Vec::drain is not delslice without the dropped-Drain marker, {segments:?}"
            );
            assert!(
                function_path_high_level_kind(&segments, 3).is_none(),
                "Vec::drain is not delslice without the dropped-Drain marker, {segments:?}"
            );
        }
    }

    #[test]
    fn translate_op_vec_index_lowers_to_getitem() {
        // `v[i]` → flowspace `getitem(recv, index)`, the same op ArrayRead
        // emits. `RustVecRepr.rtype_getitem` then `ll_vec_getitem_fast`.
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_vec_index_fixture");
        let vars = mint_vars(&mut graph, 3);
        let receiver = Hlvalue::Variable(Variable::new());
        let index = Hlvalue::Variable(Variable::new());
        let result = Hlvalue::Variable(Variable::new());
        value_map.insert(vars[0].clone(), receiver.clone());
        value_map.insert(vars[1].clone(), index.clone());
        value_map.insert(vars[2].clone(), result.clone());
        for segments in [
            vec!["vec".into(), "Vec".into(), "index".into()],
            vec![
                "alloc".into(),
                "vec".into(),
                "<Impl>".into(),
                "index".into(),
            ],
        ] {
            let op = SpaceOperation {
                result: Some(vars[2].clone()),
                kind: OpKind::Call {
                    target: crate::model::CallTarget::FunctionPath {
                        segments,
                        resolved_path: None,
                        fun_decl_id: None,
                        generic_rust_args: Vec::new(),
                        specialization: crate::parse::GraphSpecialization::Regular,
                        is_closure_body: false,
                    },
                    args: crate::model::call_args(vec![vars[0].clone(), vars[1].clone()]),
                    result_ty: ValueType::Int,
                },
            };
            assert!(
                op_canraise(&op.kind),
                "Vec::index lowers to getitem, which can raise"
            );
            let translated = translate_op(&op, &value_map, &empty_call_registry())
                .expect("Vec::index must lower to getitem");
            assert_eq!(translated.len(), 1);
            assert_eq!(translated[0].opname, "getitem");
            assert_eq!(translated[0].args, vec![receiver.clone(), index.clone()]);
            assert_eq!(translated[0].result, result);
        }
    }

    #[test]
    fn leftover_copy_from_slice_stays_residual_call() {
        // Leftover `core::slice::<Impl>::copy_from_slice` after the MIR
        // write-lift (`ll_slice_arraycopy_*`) is an ordinary residual
        // FunctionPath. `unaryop.py` `SomeList.setslice` always
        // `listdef.resize()`, so lowering it to `setslice` would mark a
        // Rust `&mut [T]` dest as `ListRepr`.
        let segments = vec![
            "core".into(),
            "slice".into(),
            "<Impl>".into(),
            "copy_from_slice".into(),
        ];
        assert!(
            function_path_high_level_kind(&segments, 2).is_none(),
            "leftover copy_from_slice is not a high-level rewrite"
        );
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("leftover_copy_from_slice_fixture");
        let vars = mint_vars(&mut graph, 3);
        let dest = Hlvalue::Variable(Variable::new());
        let src = Hlvalue::Variable(Variable::new());
        let result = Hlvalue::Variable(Variable::new());
        value_map.insert(vars[0].clone(), dest);
        value_map.insert(vars[1].clone(), src);
        value_map.insert(vars[2].clone(), result);
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments,
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![vars[0].clone(), vars[1].clone()]),
                result_ty: ValueType::Void,
            },
        };
        assert!(
            op_canraise(&op.kind),
            "leftover copy_from_slice keeps CallOp.canraise [Exception] (operation.py)"
        );
        let err = translate_op(&op, &value_map, &empty_call_registry())
            .expect_err("leftover copy_from_slice is not rewritten to setslice");
        let msg = format!("{err}");
        assert!(
            msg.contains("not registered in CallRegistry"),
            "leftover copy_from_slice must stay a residual FunctionPath, got: {msg}"
        );
        assert!(
            !msg.contains("setslice"),
            "leftover copy_from_slice must not lower to setslice, got: {msg}"
        );
    }

    fn leftover_try_from_call(
        segments: Vec<String>,
        result_ty: ValueType,
    ) -> (HashMap<Variable, Hlvalue>, SpaceOperation, Hlvalue) {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("leftover_try_from_fixture");
        let vars = mint_vars(&mut graph, 2);
        let src = Hlvalue::Variable(Variable::new());
        let result = Hlvalue::Variable(Variable::new());
        value_map.insert(vars[0].clone(), src);
        value_map.insert(vars[1].clone(), result.clone());
        let op = SpaceOperation {
            result: Some(vars[1].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments,
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![vars[0].clone()]),
                result_ty,
            },
        };
        (value_map, op, result)
    }

    #[test]
    fn leftover_core_convert_num_try_from_stays_residual_result() {
        // Leftover `T::try_from(x)` returns `Result<T, TryFromIntError>`.
        // `rint.py` `IntegerRepr.convert_from_to` is destination-typed;
        // leftover source lift must not collapse every target to `usize`.
        let segments = vec![
            "core".into(),
            "convert".into(),
            "num".into(),
            "<Impl>".into(),
            "try_from".into(),
        ];
        assert!(
            function_path_high_level_kind(&segments, 1).is_none(),
            "leftover numeric try_from is not a high-level rewrite"
        );
        let (value_map, op, _) = leftover_try_from_call(segments, ValueType::Int);
        assert!(
            op_canraise(&op.kind),
            "leftover try_from keeps CallOp.canraise [Exception] (operation.py); the Err arm is live"
        );
        let err = translate_op(&op, &value_map, &empty_call_registry())
            .expect_err("leftover try_from is not rewritten to usize.try_from");
        let msg = format!("{err}");
        assert!(
            msg.contains("not registered in CallRegistry"),
            "leftover try_from must stay a residual FunctionPath, got: {msg}"
        );
        assert!(
            !msg.contains("usize.try_from"),
            "leftover try_from must not collapse to usize.try_from, got: {msg}"
        );
    }

    #[test]
    fn leftover_i64_to_u8_try_from_keeps_registered_result_call() {
        use crate::flowspace::argument::Signature;
        use crate::translator::rtyper::call_registry::FunctionPathKey;
        let segments = vec![
            "core".into(),
            "convert".into(),
            "num".into(),
            "<Impl>".into(),
            "try_from".into(),
        ];
        let (value_map, op, result) =
            leftover_try_from_call(segments.clone(), ValueType::Ref(None));
        assert!(
            op_canraise(&op.kind),
            "i64 -> u8 try_from keeps the Result Err path"
        );
        let registry = empty_call_registry();
        registry.get_or_register(
            FunctionPathKey::from_segments(segments.iter().cloned()),
            Signature::new(vec!["x".into()], None, None),
        );
        let translated = translate_op(&op, &value_map, &registry)
            .expect("registered leftover try_from is a residual simple_call");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "simple_call");
        assert_eq!(translated[0].result, result);
        let Hlvalue::Constant(ref callable) = translated[0].args[0] else {
            panic!("simple_call callable must be a Constant");
        };
        let ConstValue::HostObject(ref host) = callable.value else {
            panic!("FunctionPath callable must be ConstValue::HostObject");
        };
        assert_eq!(host.qualname(), "try_from");
        assert_ne!(
            host.qualname(),
            "usize.try_from",
            "i64 -> u8 must not collapse to usize.try_from"
        );
    }

    #[test]
    fn translate_op_mutex_guard_deref_mut_lowers_to_same_as() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_mutex_guard_fixture");
        let vars = mint_vars(&mut graph, 2);
        let guard = Hlvalue::Variable(Variable::new());
        let result = Hlvalue::Variable(Variable::new());
        value_map.insert(vars[0].clone(), guard.clone());
        value_map.insert(vars[1].clone(), result.clone());
        let segments = vec![
            "mutex".into(),
            "MutexGuard".into(),
            "<impl core::ops::deref::DerefMut<lock_api::mutex::MutexGuard<v0,v1>>>".into(),
            "deref_mut".into(),
        ];
        let op = SpaceOperation {
            result: Some(vars[1].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments,
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![vars[0].clone()]),
                result_ty: ValueType::Ref(None),
            },
        };
        assert!(
            !op_canraise(&op.kind),
            "MutexGuard::deref_mut lowers to same_as"
        );
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("MutexGuard::deref_mut must lower to same_as");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "same_as");
        assert_eq!(translated[0].args[0], guard);
        assert_eq!(translated[0].result, result);
    }

    #[test]
    fn translate_op_itermut_enumerate_lowers_to_enumerate_call() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_itermut_enumerate_fixture");
        let vars = mint_vars(&mut graph, 2);
        let receiver = Hlvalue::Variable(Variable::new());
        let result = Hlvalue::Variable(Variable::new());
        value_map.insert(vars[0].clone(), receiver.clone());
        value_map.insert(vars[1].clone(), result.clone());
        let segments = vec![
            "slice".into(),
            "iter".into(),
            "IterMut".into(),
            "enumerate".into(),
        ];
        let op = SpaceOperation {
            result: Some(vars[1].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments,
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![vars[0].clone()]),
                result_ty: ValueType::Ref(None),
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("IterMut::enumerate must lower to simple_call(enumerate)");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "simple_call");
        assert_eq!(translated[0].args.len(), 2);
        assert_eq!(translated[0].args[1], receiver);
        assert_eq!(translated[0].result, result);
    }

    #[test]
    fn translate_op_enumerate_adapter_next_lowers_to_next() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_enumerate_next_fixture");
        let vars = mint_vars(&mut graph, 2);
        let receiver = Hlvalue::Variable(Variable::new());
        let result = Hlvalue::Variable(Variable::new());
        value_map.insert(vars[0].clone(), receiver.clone());
        value_map.insert(vars[1].clone(), result.clone());
        let segments = vec![
            "iter".into(),
            "adapters".into(),
            "enumerate".into(),
            "Enumerate".into(),
            "<impl core::iter::traits::iterator::Iterator<core::iter::adapters::enumerate::Enumerate<v0>>>".into(),
            "next".into(),
        ];
        let op = SpaceOperation {
            result: Some(vars[1].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments,
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![vars[0].clone()]),
                result_ty: ValueType::Ref(None),
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("Enumerate::next must lower to next");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "next");
        assert_eq!(translated[0].args, vec![receiver]);
        assert_eq!(translated[0].result, result);
    }

    /// A graph `fn f(v: Vec<i64>, i: usize) -> i64 { v[i] }` annotates the
    /// receiver as `SomeRustVec` and rtypes `getitem` through
    /// `RustVecRepr.rtype_getitem` → `ll_vec_getitem_fast_i`.
    #[test]
    fn vec_index_graph_rtypes_through_rustvec_getitem() {
        use crate::translator::rtyper::cutover::specialize_legacy_graph_with_registry_returning_value_to_var;
        use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;

        let mut graph = LegacyGraph::new("vec_index");
        let entry = graph.startblock;
        let v_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "v".to_string(),
                    ty: ValueType::Int,
                    class_root: Some("Vec<i64>".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        let i_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "i".to_string(),
                    ty: ValueType::Unsigned,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, v_var.clone());
        graph.push_inputarg_var(entry, i_var.clone());
        let r_var = graph
            .push_op_var(
                entry,
                OpKind::Call {
                    target: crate::model::CallTarget::function_path(["vec", "Vec", "index"]),
                    args: crate::model::call_args(vec![v_var, i_var]),
                    result_ty: ValueType::Int,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(r_var.clone()));

        let registry = empty_call_registry();
        let lifted = function_graph_to_flowspace(&graph, &registry)
            .expect("Vec::index FunctionPath must lift to getitem");
        let start = lifted.graph.borrow().startblock.clone();
        let lifted_ops = start.borrow().operations.clone();
        let getitem = lifted_ops
            .iter()
            .find(|op| op.opname == "getitem")
            .expect("adapter lowers Vec::index to getitem");
        assert_eq!(getitem.args.len(), 2);

        let (value_to_var, _) = specialize_legacy_graph_with_registry_returning_value_to_var(
            &graph, &registry,
        )
        .expect("Vec::index graph must annotate and rtype through RustVecRepr.rtype_getitem");
        let result_var = value_to_var
            .get(&r_var)
            .expect("getitem result must project");
        {
            let cell = result_var.annotation.borrow();
            match cell.as_ref().map(|rc| rc.as_ref()) {
                Some(SomeValue::Integer(_)) => {}
                other => panic!("rustvec_integer_getitem returns s_item, got {other:?}"),
            }
        }
        assert_eq!(result_var.concretetype(), Some(LowLevelType::Signed));

        let (ann, _) = registry.ensure_session().expect("session after specialize");
        let graph_ref = ann
            .annotated
            .borrow()
            .values()
            .find_map(|g| g.clone())
            .expect("specialized subject graph");
        let start = graph_ref.borrow().startblock.clone();
        let rtyped = start.borrow().operations.clone();
        let helper = rtyped
            .iter()
            .find(|op| op.opname == "direct_call")
            .expect("RustVecRepr.rtype_getitem emits direct_call of ll_vec_getitem_fast");
        let Hlvalue::Constant(c_func) = &helper.args[0] else {
            panic!("expected Constant funcptr, got {:?}", helper.args[0]);
        };
        let dbg = format!("{:?}", c_func.value);
        assert!(
            dbg.contains("ll_vec_getitem_fast_i"),
            "expected ll_vec_getitem_fast_i in {dbg}"
        );
    }

    /// A nullable `PyObjectRef` field (`p is None`) must keep the True
    /// arm live so CAST + `jit_force_quasi_immutable` rtype.  When the
    /// field projects `can_be_None=False`, `binaryop.py is__default`
    /// const-folds the compare and `annrpython.py flowin` never follows
    /// that arm (`rtyper.py specialize_block` then never types the CAST).
    #[test]
    fn nullable_raw_ptr_field_is_null_path_rtypes_cast_and_force() {
        use crate::flowspace::argument::Signature;
        use crate::flowspace::model::{BlockKey, ConstValue, Constant, GraphFunc};
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::call_registry::FunctionPathKey;
        use crate::translator::rtyper::cutover::specialize_legacy_graph_with_registry_returning_value_to_var;
        use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;

        let bk = Rc::new(Bookkeeper::new());
        let mut fields = StructFieldRegistry::default();
        fields.fields.insert(
            "pyobject::PyObject".to_string(),
            vec![("type_ptr".to_string(), "usize".to_string())],
        );
        fields.fields.insert(
            "PyObject".to_string(),
            fields.fields["pyobject::PyObject"].clone(),
        );
        fields.fields.insert(
            "Function".to_string(),
            vec![
                ("ob".to_string(), "pyobject::PyObject".to_string()),
                ("w_qualname".to_string(), "PyObjectRef".to_string()),
            ],
        );
        bk.set_struct_fields(Rc::new(fields));
        let registry = CallRegistry::new(bk);

        let path = crate::parse::CallPath::for_impl_method("Function", "jit_force_quasi_immutable");
        let mut func = GraphFunc::new(
            "jit_force_quasi_immutable",
            Constant::new(ConstValue::Dict(Default::default())),
        );
        func._jit_llop_ = Some("jit_force_quasi_immutable".into());
        registry.get_or_register_with_func(
            FunctionPathKey::from_segments(path.segments.iter().cloned()),
            Signature::new(vec!["self".into(), "mutatefieldname".into()], None, None),
            func,
        );

        let mut graph = LegacyGraph::new("nullable_field_is_null_then_cast_force");
        let entry = graph.startblock;
        let obj = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "obj".to_string(),
                    ty: ValueType::Ref(Some("Function".to_string())),
                    class_root: Some("Function".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, obj.clone());
        let field = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: obj.clone(),
                    field: crate::model::FieldDescriptor::new(
                        "w_qualname",
                        Some("Function".into()),
                    ),
                    ty: ValueType::Ref(Some("pyobject::PyObject".into())),
                    pure: true,
                },
                true,
            )
            .unwrap();
        let none = graph.push_op_var(entry, OpKind::ConstNone, true).unwrap();
        let is_null = graph
            .push_op_var(
                entry,
                OpKind::BinOp {
                    op: "is_".to_string(),
                    lhs: field.clone(),
                    rhs: none,
                    result_ty: ValueType::Bool,
                },
                true,
            )
            .unwrap();

        let (b_hit, hit_args) = graph.create_block_with_arg_vars(1);
        let (b_pin, pin_args) = graph.create_block_with_arg_vars(1);
        graph.set_branch(
            entry,
            is_null,
            b_pin,
            vec![obj.clone()],
            b_hit,
            vec![obj.clone()],
        );
        graph.set_return(b_hit, Some(hit_args[0].clone()));

        let cast_dest = graph
            .push_op_var(
                b_pin,
                crate::model::cast_instance_call("Function", pin_args[0].clone()),
                true,
            )
            .unwrap();
        graph
            .push_op_var(
                b_pin,
                OpKind::Call {
                    target: crate::model::CallTarget::Method {
                        name: "jit_force_quasi_immutable".to_string(),
                        receiver_root: Some("Function".to_string()),
                        resolved_path: Some(path),
                        fun_decl_id: None,
                        branch_payloads: None,
                    },
                    args: vec![
                        crate::model::LinkArg::from(cast_dest.clone()),
                        crate::model::LinkArg::from(ConstValue::byte_str("mutate_w_qualname")),
                    ],
                    result_ty: ValueType::Void,
                },
                true,
            )
            .unwrap();
        graph.set_return(b_pin, Some(cast_dest.clone()));

        let (value_to_var, _) =
            specialize_legacy_graph_with_registry_returning_value_to_var(&graph, &registry)
                .expect("nullable is-None arm must annotate and rtype CAST + force");
        let cast_twin = value_to_var
            .get(&cast_dest)
            .expect("CAST dest must project");
        let ct = cast_twin
            .concretetype()
            .expect("rtype_cast_instance_intrinsic must type the CAST dest");
        let dbg = format!("{ct:?}");
        assert!(
            matches!(&ct, LowLevelType::Ptr(_)),
            "CAST dest must be Ptr, got {dbg}"
        );
        assert!(
            dbg.contains("Function"),
            "CAST dest must name Function, got {dbg}"
        );
        assert!(
            !dbg.contains("GCREF") && !dbg.contains("Opaque"),
            "CAST dest must not be GCREF, got {dbg}"
        );

        let (ann, rtyper) = registry.ensure_session().expect("session after specialize");
        let graph_ref = ann
            .annotated
            .borrow()
            .values()
            .find_map(|g| g.clone())
            .expect("specialized subject graph");
        let already_seen = rtyper.already_seen.borrow();
        let mut saw_force = false;
        for block in graph_ref.borrow().iterblocks() {
            if !already_seen.contains_key(&BlockKey::of(&block)) {
                continue;
            }
            let block_b = block.borrow();
            if block_b
                .operations
                .iter()
                .any(|op| op.opname == "jit_force_quasi_immutable")
            {
                saw_force = true;
            }
        }
        assert!(
            saw_force,
            "rtype_jit_force_quasi_immutable must dispatch on the is-None arm"
        );
    }

    fn raw_ptr_str_is_none_graph() -> LegacyGraph {
        let mut graph = LegacyGraph::new("raw_ptr_str_is_none");
        let entry = graph.startblock;
        let p = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "p".to_string(),
                    ty: ValueType::Str,
                    class_root: Some("*mut unicodeobject::Utf8Str".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, p.clone());
        let none = graph.push_op_var(entry, OpKind::ConstNone, true).unwrap();
        let is_null = graph
            .push_op_var(
                entry,
                OpKind::BinOp {
                    op: "is_".to_string(),
                    lhs: p.clone(),
                    rhs: none,
                    result_ty: ValueType::Bool,
                },
                true,
            )
            .unwrap();
        let (b_null, _) = graph.create_block_with_arg_vars(0);
        let (b_str, str_args) = graph.create_block_with_arg_vars(1);
        graph.set_branch(entry, is_null, b_null, vec![], b_str, vec![p]);
        let none_ret = graph.push_op_var(b_null, OpKind::ConstNone, true).unwrap();
        graph.set_return(b_null, Some(none_ret));
        graph.set_return(b_str, Some(str_args[0].clone()));
        graph
    }

    /// A raw-pointer-to-str parameter reaches `is_(p, None)` and both
    /// exits stay live (`binaryop.py` `is__default` is non-constant when
    /// `can_be_None`).
    #[test]
    fn raw_ptr_to_str_param_is_none_follows_both_exits() {
        use crate::flowspace::model::BlockKey;
        use crate::translator::rtyper::cutover::specialize_legacy_graph_with_registry_returning_value_to_var;

        let registry = empty_call_registry();
        let graph = raw_ptr_str_is_none_graph();
        specialize_legacy_graph_with_registry_returning_value_to_var(&graph, &registry)
            .expect("nullable str pointer is_(p, None) must annotate both arms");
        let (ann, _) = registry.ensure_session().expect("session after specialize");
        let graph_ref = ann
            .annotated
            .borrow()
            .values()
            .find_map(|g| g.clone())
            .expect("specialized subject graph");
        let blocks = graph_ref.borrow().iterblocks();
        let annotated = ann.annotated.borrow();
        let mut switch_blocks = 0usize;
        for block in &blocks {
            let b = block.borrow();
            if b.exits.len() != 2 {
                continue;
            }
            switch_blocks += 1;
            for link in &b.exits {
                let target = link
                    .borrow()
                    .target
                    .clone()
                    .expect("switch exit has a target");
                assert!(
                    annotated.contains_key(&BlockKey::of(&target)),
                    "both is_(p, None) exits must be annotated"
                );
            }
        }
        assert!(
            switch_blocks >= 1,
            "is_(p, None) must remain a two-exit switch"
        );
    }

    fn raw_ptr_instance_null_test_graph(use_is_none: bool) -> LegacyGraph {
        let mut graph = LegacyGraph::new(if use_is_none {
            "raw_ptr_instance_is_none"
        } else {
            "raw_ptr_instance_bool"
        });
        let entry = graph.startblock;
        let p = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "obj".to_string(),
                    ty: ValueType::Ref(None),
                    class_root: Some("*mut pyobject::PyObject".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, p.clone());
        let cond = if use_is_none {
            let none = graph.push_op_var(entry, OpKind::ConstNone, true).unwrap();
            graph
                .push_op_var(
                    entry,
                    OpKind::BinOp {
                        op: "is_".to_string(),
                        lhs: p.clone(),
                        rhs: none,
                        result_ty: ValueType::Bool,
                    },
                    true,
                )
                .unwrap()
        } else {
            graph
                .push_op_var(
                    entry,
                    OpKind::UnaryOp {
                        op: "bool".to_string(),
                        operand: p.clone(),
                        result_ty: ValueType::Bool,
                    },
                    true,
                )
                .unwrap()
        };
        let (b_null, _) = graph.create_block_with_arg_vars(0);
        let (b_obj, obj_args) = graph.create_block_with_arg_vars(1);
        graph.set_branch(entry, cond, b_null, vec![], b_obj, vec![p]);
        let none_ret = graph.push_op_var(b_null, OpKind::ConstNone, true).unwrap();
        graph.set_return(b_null, Some(none_ret));
        graph.set_return(b_obj, Some(obj_args[0].clone()));
        graph
    }

    fn assert_null_test_follows_both_exits(graph: LegacyGraph, what: &str) {
        use crate::flowspace::model::BlockKey;
        use crate::translator::rtyper::cutover::specialize_legacy_graph_with_registry_returning_value_to_var;

        let registry = empty_call_registry();
        specialize_legacy_graph_with_registry_returning_value_to_var(&graph, &registry)
            .unwrap_or_else(|e| panic!("{what} must annotate both arms: {e}"));
        let (ann, _) = registry.ensure_session().expect("session after specialize");
        let graph_ref = ann
            .annotated
            .borrow()
            .values()
            .find_map(|g| g.clone())
            .expect("specialized subject graph");
        let blocks = graph_ref.borrow().iterblocks();
        let annotated = ann.annotated.borrow();
        let mut switch_blocks = 0usize;
        for block in &blocks {
            let b = block.borrow();
            if b.exits.len() != 2 {
                continue;
            }
            switch_blocks += 1;
            for link in &b.exits {
                let target = link
                    .borrow()
                    .target
                    .clone()
                    .expect("switch exit has a target");
                assert!(
                    annotated.contains_key(&BlockKey::of(&target)),
                    "{what}: both exits must be annotated"
                );
            }
        }
        assert!(switch_blocks >= 1, "{what}: must remain a two-exit switch");
    }

    /// `obj_or_memory_error` takes `PyObjectRef` (`*mut PyObject`).
    /// `binaryop.py` `is__default` and `unaryop.py` `SomeInstance.bool_behavior`
    /// stay non-constant when `can_be_None`.
    #[test]
    fn raw_ptr_to_instance_param_null_tests_follow_both_exits() {
        assert_null_test_follows_both_exits(
            raw_ptr_instance_null_test_graph(true),
            "is_(p, None) on *mut PyObject",
        );
        assert_null_test_follows_both_exits(
            raw_ptr_instance_null_test_graph(false),
            "bool(p) on *mut PyObject",
        );
    }

    /// A NULL return on one arm and a string on the other merge as
    /// `SomeString(can_be_None=True)` without `UnionError`.
    #[test]
    fn raw_ptr_to_str_null_and_string_merge_is_nullable_somestring() {
        use crate::translator::rtyper::cutover::specialize_legacy_graph_with_registry_returning_value_to_var;

        let registry = empty_call_registry();
        let graph = raw_ptr_str_is_none_graph();
        specialize_legacy_graph_with_registry_returning_value_to_var(&graph, &registry)
            .expect("str ∪ None at the return must annotate");
        let (ann, _) = registry.ensure_session().expect("session after specialize");
        let graph_ref = ann
            .annotated
            .borrow()
            .values()
            .find_map(|g| g.clone())
            .expect("specialized subject graph");
        let ret = graph_ref.borrow().getreturnvar();
        let s = ann
            .annotation(&ret)
            .expect("return variable must be annotated");
        let SomeValue::String(st) = s else {
            panic!("str ∪ None must be SomeString, got {s:?}");
        };
        assert!(
            st.inner.can_be_none,
            "NULL ∪ string is SomeString(can_be_None=True)"
        );
    }

    /// Product `return std::ptr::null_mut()` of `*mut Utf8Str`: the front
    /// recasts dest-Str `null_mut` onto the str-family pointee, and the
    /// merge with the string arm is `SomeString(can_be_None=True)`.
    #[test]
    fn raw_ptr_to_str_null_mut_recast_merge_is_nullable_somestring() {
        use crate::translator::rtyper::cutover::specialize_legacy_graph_with_registry_returning_value_to_var;

        let mut graph = LegacyGraph::new("raw_ptr_str_null_mut");
        let entry = graph.startblock;
        let p = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "p".to_string(),
                    ty: ValueType::Str,
                    class_root: Some("*mut unicodeobject::Utf8Str".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, p.clone());
        let none = graph.push_op_var(entry, OpKind::ConstNone, true).unwrap();
        let is_null = graph
            .push_op_var(
                entry,
                OpKind::BinOp {
                    op: "is_".to_string(),
                    lhs: p.clone(),
                    rhs: none,
                    result_ty: ValueType::Bool,
                },
                true,
            )
            .unwrap();
        let (b_null, _) = graph.create_block_with_arg_vars(0);
        let (b_str, str_args) = graph.create_block_with_arg_vars(1);
        graph.set_branch(entry, is_null, b_null, vec![], b_str, vec![p]);
        let null = graph.push_null_mut_ptr(b_null);
        let recast = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        graph.block_mut(b_null).operations.push(SpaceOperation {
            result: Some(recast.clone()),
            kind: crate::model::cast_instance_call_result(
                "unicodeobject::Utf8Str",
                null,
                ValueType::Str,
            ),
        });
        graph.set_return(b_null, Some(recast));
        graph.set_return(b_str, Some(str_args[0].clone()));

        let registry = empty_call_registry();
        specialize_legacy_graph_with_registry_returning_value_to_var(&graph, &registry)
            .expect("dest-Str null_mut recast ∪ string must annotate");
        let (ann, _) = registry.ensure_session().expect("session after specialize");
        let graph_ref = ann
            .annotated
            .borrow()
            .values()
            .find_map(|g| g.clone())
            .expect("specialized subject graph");
        let ret = graph_ref.borrow().getreturnvar();
        let s = ann
            .annotation(&ret)
            .expect("return variable must be annotated");
        let SomeValue::String(st) = s else {
            panic!("null_mut recast ∪ string must be SomeString, got {s:?}");
        };
        assert!(
            st.inner.can_be_none,
            "null_mut recast ∪ string is SomeString(can_be_None=True)"
        );
    }

    fn ptr_to_has_mutate_w_qualname(
        ct: &crate::translator::rtyper::lltypesystem::lltype::LowLevelType,
    ) -> bool {
        use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, PtrTarget};
        let LowLevelType::Ptr(ptr) = ct else {
            return false;
        };
        let resolved;
        let body = match &ptr.TO {
            PtrTarget::Struct(s) => s,
            PtrTarget::ForwardReference(fwd) => {
                resolved = fwd.resolved().expect("ForwardReference resolved");
                match &resolved {
                    LowLevelType::Struct(s) => s.as_ref(),
                    other => panic!("expected Struct, got {other:?}"),
                }
            }
            other => panic!("expected Struct TO, got {other:?}"),
        };
        body._flds.get("mutate_w_qualname").is_some()
    }

    /// Two Function-receiver graphs share `getinstancerepr(Function)`:
    /// a `function_set_qualname`-shaped force on the input, and a
    /// `function_get_qualname_obj`-shaped CAST from a `PyObjectRef`.
    /// `rtyper.py RPythonTyper.setconcretetype` types both from
    /// `rclass.py getinstancerepr`, cached in `rtyper.instance_reprs`.
    #[test]
    fn function_force_receivers_share_instancerepr_including_mutate_w_qualname() {
        use crate::annotator::classdesc::Attribute;
        use crate::annotator::model::SomeInteger;
        use crate::flowspace::argument::Signature;
        use crate::flowspace::model::{ConstValue, Constant, GraphFunc};
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::call_registry::FunctionPathKey;
        use crate::translator::rtyper::cutover::specialize_legacy_graph_with_registry_returning_value_to_var;
        use crate::translator::rtyper::rclass::{Flavor, getinstancerepr};
        use crate::translator::rtyper::rmodel::Repr;

        let bk = Rc::new(Bookkeeper::new());
        let mut fields = StructFieldRegistry::default();
        fields.fields.insert(
            "pyobject::PyObject".to_string(),
            vec![("type_ptr".to_string(), "usize".to_string())],
        );
        fields.fields.insert(
            "PyObject".to_string(),
            fields.fields["pyobject::PyObject"].clone(),
        );
        fields.fields.insert(
            "Function".to_string(),
            vec![
                ("ob".to_string(), "pyobject::PyObject".to_string()),
                ("w_qualname".to_string(), "PyObjectRef".to_string()),
            ],
        );
        bk.set_struct_fields(Rc::new(fields));
        let registry = CallRegistry::new(bk.clone());

        let function_cd = bk
            .getuniqueclassdef_for_struct_root("Function")
            .expect("Function classdef");
        {
            let mut cdef = function_cd.borrow_mut();
            let attr = cdef
                .attrs
                .entry("w_qualname".to_string())
                .or_insert_with(|| {
                    let mut attr = Attribute::new("w_qualname");
                    attr.s_value = SomeValue::Integer(SomeInteger::new(false, false));
                    attr
                });
            attr.readonly = false;
            if matches!(&attr.s_value, SomeValue::Impossible) {
                attr.s_value = SomeValue::Integer(SomeInteger::new(false, false));
            }
            cdef.classdesc
                .borrow_mut()
                .immutable_fields
                .insert("w_qualname?".to_string());
        }

        let path = crate::parse::CallPath::for_impl_method("Function", "jit_force_quasi_immutable");
        let mut func = GraphFunc::new(
            "jit_force_quasi_immutable",
            Constant::new(ConstValue::Dict(Default::default())),
        );
        func._jit_llop_ = Some("jit_force_quasi_immutable".into());
        registry.get_or_register_with_func(
            FunctionPathKey::from_segments(path.segments.iter().cloned()),
            Signature::new(vec!["self".into(), "mutatefieldname".into()], None, None),
            func,
        );

        let force_call = |receiver: crate::flowspace::model::Variable| OpKind::Call {
            target: crate::model::CallTarget::Method {
                name: "jit_force_quasi_immutable".to_string(),
                receiver_root: Some("Function".to_string()),
                resolved_path: Some(path.clone()),
                fun_decl_id: None,
                branch_payloads: None,
            },
            args: vec![
                crate::model::LinkArg::from(receiver),
                crate::model::LinkArg::from(ConstValue::byte_str("mutate_w_qualname")),
            ],
            result_ty: ValueType::Void,
        };

        let mut set_graph = LegacyGraph::new("function_set_qualname_shaped");
        let set_entry = set_graph.startblock;
        let set_obj = set_graph
            .push_op_var(
                set_entry,
                OpKind::Input {
                    name: "func".to_string(),
                    ty: ValueType::Ref(Some("Function".to_string())),
                    class_root: Some("Function".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        set_graph.push_inputarg_var(set_entry, set_obj.clone());
        set_graph
            .push_op_var(set_entry, force_call(set_obj.clone()), true)
            .unwrap();
        set_graph.set_return(set_entry, Some(set_obj.clone()));

        let mut get_graph = LegacyGraph::new("function_get_qualname_obj_shaped");
        let get_entry = get_graph.startblock;
        let get_obj = get_graph
            .push_op_var(
                get_entry,
                OpKind::Input {
                    name: "obj".to_string(),
                    ty: ValueType::Ref(Some("PyObject".to_string())),
                    class_root: Some("PyObject".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        get_graph.push_inputarg_var(get_entry, get_obj.clone());
        let cast_dest = get_graph
            .push_op_var(
                get_entry,
                crate::model::cast_instance_call("Function", get_obj),
                true,
            )
            .unwrap();
        get_graph
            .push_op_var(get_entry, force_call(cast_dest.clone()), true)
            .unwrap();
        get_graph.set_return(get_entry, Some(cast_dest.clone()));

        let (set_map, _) =
            specialize_legacy_graph_with_registry_returning_value_to_var(&set_graph, &registry)
                .expect("function_set_qualname-shaped graph must rtype");
        let (get_map, _) =
            specialize_legacy_graph_with_registry_returning_value_to_var(&get_graph, &registry)
                .expect("function_get_qualname_obj-shaped graph must rtype");

        let (_, rtyper) = registry.ensure_session().expect("session after specialize");
        let expected =
            getinstancerepr(&rtyper, Some(&function_cd), Flavor::Gc).expect("getinstancerepr");
        Repr::setup(expected.as_ref()).expect("setup");
        let expected_ll = expected.lowleveltype().clone();

        let set_ct = set_map
            .get(&set_obj)
            .expect("set v_inst twin")
            .concretetype()
            .expect("set v_inst typed");
        let get_ct = get_map
            .get(&cast_dest)
            .expect("CAST dest twin")
            .concretetype()
            .expect("CAST dest typed");
        assert_eq!(
            set_ct, get_ct,
            "both Function receivers share one InstanceRepr lowleveltype"
        );
        assert_eq!(
            set_ct, expected_ll,
            "v_inst.concretetype is getinstancerepr(Function, Gc).lowleveltype"
        );
        assert!(
            ptr_to_has_mutate_w_qualname(&set_ct),
            "InstanceRepr TO must carry mutate_w_qualname; ct={set_ct:?}"
        );
        assert!(
            ptr_to_has_mutate_w_qualname(&expected_ll),
            "getinstancerepr(Function) TO must carry mutate_w_qualname; ct={expected_ll:?}"
        );
    }

    /// The frontend cannot see the adapter's expansion: `lower_function`
    /// still contains the raw `alloc::vec::from_elem` call, while the
    /// flowspace graph must carry `newlist` + `mul` instead.  This real-LLBC
    /// anchor therefore runs both stages and checks the adapter output.
    #[test]
    #[ignore]
    fn parse_builtin_signature_has_no_residual_vec_from_elem_after_adaptation() {
        let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
        let llbc = crate::test_support::load_ullbc(path);
        let legacy = crate::test_support::lower_function(llbc, "parse_builtin_signature")
            .expect("lower parse_builtin_signature");
        let raw_from_elem = legacy
            .blocks
            .iter()
            .flat_map(|b| &b.operations)
            .filter(|op| {
                matches!(
                    &op.kind,
                    OpKind::Call {
                        target: crate::model::CallTarget::FunctionPath { segments, .. },
                        ..
                    } if is_vec_from_elem_segments(segments, 2)
                )
            })
            .count();
        assert!(raw_from_elem > 0, "fixture must contain vec::from_elem");

        let var_map = build_value_to_variable_map(&legacy);
        let value_map = build_value_to_hlvalue_map(&legacy, &var_map);
        let registry = empty_call_registry();
        let expansions = legacy
            .blocks
            .iter()
            .flat_map(|b| &b.operations)
            .filter(|op| {
                matches!(
                    &op.kind,
                    OpKind::Call {
                        target: crate::model::CallTarget::FunctionPath { segments, .. },
                        ..
                    } if is_vec_from_elem_segments(segments, 2)
                )
            })
            .map(|op| translate_op(op, &value_map, &registry).expect("adapt from_elem"))
            .collect::<Vec<_>>();
        assert!(!expansions.is_empty());
        for translated in expansions {
            assert_eq!(translated.len(), 2);
            assert_eq!(translated[0].opname, "newlist");
            assert_eq!(translated[1].opname, "mul");
        }
    }

    #[test]
    fn translate_op_getslice_minusone_expands_after_annotation() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_getslice_minusone_fixture");
        let vars = mint_vars(&mut graph, 2);
        let slice = Hlvalue::Variable(Variable::new());
        let result = Hlvalue::Variable(Variable::new());
        value_map.insert(vars[0].clone(), slice.clone());
        value_map.insert(vars[1].clone(), result.clone());
        let op = SpaceOperation {
            result: Some(vars[1].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: vec!["__getslice_minusone".into()],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![vars[0].clone()]),
                result_ty: ValueType::Ref(None),
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("minus-one marker must lower");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "getslice");
        assert_eq!(translated[0].args[0], slice);
        assert_eq!(
            translated[0].args[1],
            Hlvalue::Constant(Constant::new(ConstValue::Int(0)))
        );
        assert_eq!(
            translated[0].args[2],
            Hlvalue::Constant(Constant::new(ConstValue::Int(-1)))
        );
        assert_eq!(translated[0].result, result);
    }

    #[test]
    fn translate_op_getslice_rangeto_expands_after_annotation() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_getslice_rangeto_fixture");
        let vars = mint_vars(&mut graph, 3);
        let slice = Hlvalue::Variable(Variable::new());
        let end = Hlvalue::Variable(Variable::new());
        let result = Hlvalue::Variable(Variable::new());
        value_map.insert(vars[0].clone(), slice.clone());
        value_map.insert(vars[1].clone(), end.clone());
        value_map.insert(vars[2].clone(), result.clone());
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: vec!["__getslice_rangeto".into()],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![vars[0].clone(), vars[1].clone()]),
                result_ty: ValueType::Ref(None),
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("RangeTo marker must lower");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "getslice");
        assert_eq!(translated[0].args[0], slice);
        assert_eq!(
            translated[0].args[1],
            Hlvalue::Constant(Constant::new(ConstValue::Int(0)))
        );
        assert_eq!(translated[0].args[2], end);
        assert_eq!(translated[0].result, result);
    }

    #[test]
    fn translate_op_getslice_rangefrom_expands_after_annotation() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_getslice_rangefrom_fixture");
        let vars = mint_vars(&mut graph, 3);
        let slice = Hlvalue::Variable(Variable::new());
        let start = Hlvalue::Variable(Variable::new());
        let result = Hlvalue::Variable(Variable::new());
        value_map.insert(vars[0].clone(), slice.clone());
        value_map.insert(vars[1].clone(), start.clone());
        value_map.insert(vars[2].clone(), result.clone());
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: vec!["__getslice_rangefrom".into()],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![vars[0].clone(), vars[1].clone()]),
                result_ty: ValueType::Ref(None),
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("RangeFrom marker must lower");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "getslice");
        assert_eq!(translated[0].args[0], slice);
        assert_eq!(translated[0].args[1], start);
        assert_eq!(
            translated[0].args[2],
            Hlvalue::Constant(Constant::new(ConstValue::None))
        );
        assert_eq!(translated[0].result, result);
    }

    #[test]
    fn translate_op_call_function_path_exact_registry_wins_over_leaf_collision() {
        // Two user fns share the bare leaf `shared_leaf` under different
        // module paths, so `lookup_with_leaf_match` is ambiguous (distinct
        // HostObjects → it returns None).  The exact `call_registry.lookup`
        // runs first in the resolution order, so a FunctionPath spelling
        // the full `othermod::shared_leaf` path resolves to that exact
        // entry; were resolution to fall through to the leaf-match
        // fallback it would error instead.  Locks in the
        // exact-before-leaf-match precedence the resolver depends on.
        use crate::flowspace::argument::Signature;
        use crate::translator::rtyper::call_registry::FunctionPathKey;
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 11); // vars[0..11]
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        let registry = empty_call_registry();
        let other_entry = registry.get_or_register(
            FunctionPathKey::from_segments(["othermod", "shared_leaf"]),
            Signature::new(vec!["x".into()], None, None),
        );
        let mymod_entry = registry.get_or_register(
            FunctionPathKey::from_segments(["mymod", "shared_leaf"]),
            Signature::new(vec!["x".into()], None, None),
        );
        assert_ne!(
            other_entry.host_object, mymod_entry.host_object,
            "colliding-leaf entries must be distinct HostObjects"
        );
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: vec!["othermod".into(), "shared_leaf".into()],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![vars[1].clone()]),
                result_ty: ValueType::Int,
            },
        };
        let translated =
            translate_op(&op, &value_map, &registry).expect("exact FunctionPath must lower");
        let lowered = &translated[0];
        assert_eq!(lowered.opname, "simple_call");
        let Hlvalue::Constant(ref callable) = lowered.args[0] else {
            panic!("simple_call callable must be a Constant");
        };
        let ConstValue::HostObject(ref host) = callable.value else {
            panic!("FunctionPath callable must be ConstValue::HostObject");
        };
        assert_eq!(
            host, &other_entry.host_object,
            "exact registry lookup must win over the leaf-match fallback"
        );
        assert_ne!(
            host, &mymod_entry.host_object,
            "must not resolve to the colliding-leaf sibling"
        );
    }

    /// Residual-only nested FunDecl: `register_unsafe_fn_stubs` registers
    /// the identity and aliases the harvest display onto the same
    /// FunctionDesc (`Bookkeeper.getdesc`). A `__fn_const` that names the
    /// identity must resolve (`FunctionsPBCRepr.convert_const`).
    #[test]
    fn legacy_const_define_hlvalue_resolves_residual_nested_identity() {
        use crate::flowspace::argument::Signature;
        use crate::model::CallTarget;
        use crate::translator::rtyper::call_registry::FunctionPathKey;
        use crate::translator::rtyper::cutover::register_unsafe_fn_stubs;

        let registry = empty_call_registry();
        let identity = crate::parse::CallPath::from_segments(["c", "parent#2", "f"]);
        let harvest_path = crate::parse::CallPath::from_segments(["parent", "f"]);
        let harvest = harvest_path.segments.clone();
        let sig = Signature::new(vec!["x".to_string()], None, None);
        let specs = vec![
            (
                identity.segments.clone(),
                sig.clone(),
                Some("i64".to_string()),
                None,
                None,
                Some((identity.clone(), harvest_path.clone())),
                Some(vec![LowLevelType::Signed]),
            ),
            (
                harvest.clone(),
                sig,
                Some("i64".to_string()),
                None,
                None,
                Some((identity.clone(), harvest_path.clone())),
                Some(vec![LowLevelType::Signed]),
            ),
        ];
        register_unsafe_fn_stubs(
            &registry,
            &specs,
            None,
            &[(identity.clone(), harvest_path, vec![harvest], None)],
        );
        let ident_key = FunctionPathKey::from(&identity);
        let harvest_key = FunctionPathKey::from_segments(["parent", "f"]);
        let ident_entry = registry
            .lookup(&ident_key)
            .expect("identity must be registered");
        let harvest_entry = registry
            .lookup(&harvest_key)
            .expect("harvest display is an alias of the same funcobj");
        assert!(
            Rc::ptr_eq(&ident_entry, &harvest_entry),
            "harvest must alias the identity entry, not mint a second funcobj"
        );

        let op = SpaceOperation {
            result: Some(Variable::new()),
            kind: OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: vec![
                        crate::model::FN_CONST_HEAD.to_string(),
                        "parent".to_string(),
                        "f".to_string(),
                    ],
                    resolved_path: Some(identity),
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: Vec::new(),
                result_ty: ValueType::Int,
            },
        };
        match legacy_const_define_hlvalue(&op, Some(&registry))
            .expect("residual nested fn_const must resolve")
        {
            Some(Hlvalue::Constant(c)) => {
                let ConstValue::HostObject(ref host) = c.value else {
                    panic!(
                        "fn const folds to CallRegistry host_object, got {:?}",
                        c.value
                    );
                };
                assert_eq!(
                    host, &ident_entry.host_object,
                    "__fn_const HostObject is the identity-registered pyobj"
                );
            }
            other => panic!("expected Constant(HostObject), got {other:?}"),
        }
    }

    #[test]
    fn translate_op_call_type_lowers_to_type_spaceop() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 4);
        let operand = Variable::new();
        value_map.insert(vars[1].clone(), Hlvalue::Variable(operand.clone()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::function_path(["type"]),
                args: crate::model::call_args(vec![vars[1].clone()]),
                result_ty: ValueType::Ref(None),
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("FunctionPath [type] must lower to the type op");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "type");
        assert_eq!(translated[0].args.len(), 1);
        assert!(matches!(&translated[0].args[0], Hlvalue::Variable(v) if *v == operand));
    }

    #[test]
    fn translate_op_call_simple_call_uses_const_callable_at_args_0() {
        // RPython `flowcontext.py exc_from_raise` emits
        // `op.simple_call(const(exc_class), *args)`.  The frontend
        // now carries that Constant at `Call.args[0]`; FunctionPath
        // `["simple_call"]` is the op name, not a second callable.
        // A colliding registry leaf must not be prepended.
        use crate::flowspace::argument::Signature;
        use crate::translator::rtyper::call_registry::FunctionPathKey;
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 11); // vars[0..11]
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        let registry = empty_call_registry();
        registry.get_or_register(
            FunctionPathKey::from_segments(["mymod", "simple_call"]),
            Signature::new(vec!["msg".into()], None, None),
        );
        let expected = HOST_ENV
            .lookup_builtin("ValueError")
            .expect("bootstrap_builtin_exceptions must register ValueError");
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: vec!["simple_call".into()],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: vec![
                    LinkArg::from(ConstValue::HostObject(expected.clone())),
                    LinkArg::from(vars[1].clone()),
                ],
                result_ty: ValueType::Ref(None),
            },
        };
        let translated =
            translate_op(&op, &value_map, &registry).expect("simple_call(const(class)) must lower");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "simple_call");
        assert_eq!(translated[0].args.len(), 2);
        let Hlvalue::Constant(ref callable) = translated[0].args[0] else {
            panic!("simple_call callable must be a Constant");
        };
        let ConstValue::HostObject(ref host) = callable.value else {
            panic!("callable must be ConstValue::HostObject");
        };
        assert_eq!(
            host, &expected,
            "callable must be the args[0] class Constant, not a wrapped path"
        );
        assert!(
            matches!(&translated[0].args[1], Hlvalue::Variable(_)),
            "message arg must stay a Variable"
        );
    }

    #[test]
    fn translate_op_dyn_call_lowers_to_simple_call() {
        // `front::mir` mints `Call(["__dyn_call"], [funcptr, *args])` for
        // a Dynamic call whose operand is not a recovered vtable slot.
        // That is a call through a function pointer: the pre-rtyper
        // shape is `simple_call(funcptr, *args)`, the same op
        // `PtrRepr.rtype_simple_call` later emits `indirect_call` for.
        // args[0] is the callable Variable, not a wrapped HostObject.
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 4);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[3].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[3].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: vec!["__dyn_call".into()],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![vars[1].clone(), vars[2].clone()]),
                result_ty: ValueType::Int,
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("__dyn_call marker must lower to simple_call");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "simple_call");
        assert_eq!(translated[0].args.len(), 2);
        assert!(
            matches!(&translated[0].args[0], Hlvalue::Variable(_)),
            "callable must be the funcptr Variable, not a wrapped path"
        );
        assert!(
            matches!(&translated[0].args[1], Hlvalue::Variable(_)),
            "call argument must stay a Variable"
        );
    }

    #[test]
    fn translate_op_call_function_path_falls_back_to_host_env_builtin() {
        // Single-segment FunctionPath unregistered in CallRegistry
        // falls back to HOST_ENV.lookup_builtin(name), letting frontend
        // `Expr::Cast` lowering emit
        // `Call { target: FunctionPath { segments: vec!["int"], fun_decl_id: None }, args }`
        // and route through `BuiltinFunctionRepr.rtype_simple_call →
        // BUILTIN_TYPER["int"] → rtype_builtin_int`.  Mirrors upstream
        // `flowspace/flowcontext.py:LOAD_GLOBAL` resolving against
        // `__builtin__.__dict__` after `frame.globals` misses.
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 11); // vars[0..11]
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: vec!["int".into()],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![vars[1].clone()]),
                result_ty: ValueType::Int,
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("Call::FunctionPath single-segment must fall back to HOST_ENV");
        assert_eq!(translated.len(), 1);
        let lowered = &translated[0];
        assert_eq!(lowered.opname, "simple_call");
        assert_eq!(lowered.args.len(), 2);
        let Hlvalue::Constant(ref callable) = lowered.args[0] else {
            panic!("simple_call callable must be a Constant");
        };
        let ConstValue::HostObject(ref host) = callable.value else {
            panic!("FunctionPath callable must be ConstValue::HostObject");
        };
        // HOST_ENV.lookup_builtin("int") returns the shared `int` class
        // HostObject — the same identity BUILTIN_TYPER keys its
        // `rtype_builtin_int` entry on.
        let expected = HOST_ENV
            .lookup_builtin("int")
            .expect("HOST_ENV bootstrap must register __builtin__.int");
        assert_eq!(host, &expected);
    }

    #[test]
    fn qualified_builtin_cast_ignores_a_same_leaf_registry_function() {
        // RPython carries the actual `float` object in the flowspace
        // Constant, so `BUILTIN_TYPER[float]` cannot be captured by an
        // unrelated function with the same `__name__`.  Pyre's MIR carrier
        // is a path; the explicit `__builtin__` owner is how the cast path
        // preserves that object identity across the flat CallRegistry.
        use crate::flowspace::argument::Signature;
        use crate::translator::rtyper::call_registry::FunctionPathKey;

        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("qualified_builtin_cast_fixture");
        let vars = mint_vars(&mut graph, 3);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));

        let registry = empty_call_registry();
        registry.get_or_register(
            FunctionPathKey::from_segments(["float"]),
            Signature::new(vec!["value".into()], None, None),
        );
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: vec!["__builtin__".into(), "float".into()],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![vars[1].clone()]),
                result_ty: ValueType::Float,
            },
        };

        let translated = translate_op(&op, &value_map, &registry)
            .expect("qualified builtin cast must resolve through HOST_ENV");
        let Hlvalue::Constant(ref callable) = translated[0].args[0] else {
            panic!("simple_call callable must be a Constant");
        };
        let ConstValue::HostObject(ref host) = callable.value else {
            panic!("FunctionPath callable must be ConstValue::HostObject");
        };
        let expected = HOST_ENV
            .lookup_builtin("float")
            .expect("HOST_ENV bootstrap must register __builtin__.float");
        assert_eq!(host, &expected);
        assert!(
            !host.is_user_function(),
            "the same-leaf registry function must not capture the builtin cast"
        );
    }

    #[test]
    fn translate_op_call_function_path_resolves_host_module_attr_for_lltype_cast() {
        // Multi-segment FunctionPath unregistered in CallRegistry
        // falls back to Layer 3 (HOST_ENV.import_module + module_get).
        // Mirrors upstream `LOAD_GLOBAL lltype` → `LOAD_ATTR cast_ptr_\
        // to_int` chain (`flowcontext.py`).  The resolved
        // HostObject is the same shared identity that BUILTIN_TYPER
        // keys its `rtype_cast_ptr_to_int` typer on
        // (`rbuiltin.py`).
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 11); // vars[0..11]
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: vec![
                        "rpython".into(),
                        "rtyper".into(),
                        "lltypesystem".into(),
                        "lltype".into(),
                        "cast_ptr_to_int".into(),
                    ],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![vars[1].clone()]),
                result_ty: ValueType::Int,
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("Layer 3 host-module attr lookup must resolve lltype.cast_ptr_to_int");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "simple_call");
        let Hlvalue::Constant(ref callable) = translated[0].args[0] else {
            panic!("simple_call callable must be a Constant");
        };
        let ConstValue::HostObject(ref host) = callable.value else {
            panic!("FunctionPath callable must be ConstValue::HostObject");
        };
        let expected = HOST_ENV
            .import_module("rpython.rtyper.lltypesystem.lltype")
            .and_then(|m| m.module_get("cast_ptr_to_int"))
            .expect("populate_host_env must register lltype.cast_ptr_to_int");
        assert_eq!(host, &expected);
    }

    #[test]
    fn translate_op_unary_ptr_cast_lowers_to_lltype_simple_call() {
        // Frontend leftovers still emit UnaryOp `cast_int_to_ptr` /
        // `cast_ptr_to_int`. `cast_int_to_ptr(PTRTYPE, oddint)`
        // (`lltype.py`); `cast_ptr_to_int` stays unary.
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_unary_ptr_cast");
        let vars = mint_vars(&mut graph, 3);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::UnaryOp {
                op: "cast_int_to_ptr".into(),
                operand: vars[1].clone(),
                result_ty: ValueType::Ref(None),
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("UnaryOp cast_int_to_ptr must lower to simple_call");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "simple_call");
        assert_eq!(
            translated[0].args.len(),
            3,
            "simple_call(cast_int_to_ptr, PTRTYPE, value)"
        );
        let Hlvalue::Constant(ref callable) = translated[0].args[0] else {
            panic!("simple_call callable must be a Constant");
        };
        let ConstValue::HostObject(ref host) = callable.value else {
            panic!("FunctionPath callable must be ConstValue::HostObject");
        };
        let expected = HOST_ENV
            .import_module("rpython.rtyper.lltypesystem.lltype")
            .and_then(|m| m.module_get("cast_int_to_ptr"))
            .expect("populate_host_env must register lltype.cast_int_to_ptr");
        assert_eq!(host, &expected);
        let Hlvalue::Constant(ref ptrt) = translated[0].args[1] else {
            panic!("PTRTYPE must be a Constant");
        };
        let ConstValue::LowLevelType(ref ll) = ptrt.value else {
            panic!(
                "PTRTYPE must be ConstValue::LowLevelType, got {:?}",
                ptrt.value
            );
        };
        assert!(
            matches!(ll.as_ref(), LowLevelType::Ptr(_)),
            "PTRTYPE must be a Ptr, got {ll:?}"
        );
        assert_eq!(ptrt.concretetype, Some(LowLevelType::Void));
    }

    #[test]
    fn translate_op_unary_cast_int_to_ptr_str_result_uses_strptr() {
        // `alloc_utf8_payload` leftovers paint the dest `ValueType::Str`;
        // PTRTYPE is `STRPTR` (`valuetype_to_lltype`).
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_unary_cast_int_to_ptr_str");
        let vars = mint_vars(&mut graph, 3);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::UnaryOp {
                op: "cast_int_to_ptr".into(),
                operand: vars[1].clone(),
                result_ty: ValueType::Str,
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("UnaryOp cast_int_to_ptr of Str must insert STRPTR");
        let Hlvalue::Constant(ref ptrt) = translated[0].args[1] else {
            panic!("PTRTYPE must be a Constant");
        };
        let ConstValue::LowLevelType(ref ll) = ptrt.value else {
            panic!(
                "PTRTYPE must be ConstValue::LowLevelType, got {:?}",
                ptrt.value
            );
        };
        assert_eq!(
            ll.as_ref(),
            &*crate::translator::rtyper::lltypesystem::rstr::STRPTR
        );
    }

    #[test]
    fn translate_op_unary_cast_ptr_to_int_stays_unary_simple_call() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_unary_cast_ptr_to_int");
        let vars = mint_vars(&mut graph, 3);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::UnaryOp {
                op: "cast_ptr_to_int".into(),
                operand: vars[1].clone(),
                result_ty: ValueType::Int,
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("UnaryOp cast_ptr_to_int must lower to simple_call");
        assert_eq!(translated[0].opname, "simple_call");
        assert_eq!(translated[0].args.len(), 2, "cast_ptr_to_int stays unary");
    }

    #[test]
    fn translate_op_call_cast_int_to_ptr_one_arg_inserts_ptrtype() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_call_cast_int_to_ptr");
        let vars = mint_vars(&mut graph, 3);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: vec![
                        "rpython".into(),
                        "rtyper".into(),
                        "lltypesystem".into(),
                        "lltype".into(),
                        "cast_int_to_ptr".into(),
                    ],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![vars[1].clone()]),
                result_ty: ValueType::Ref(None),
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("1-arg cast_int_to_ptr Call must insert PTRTYPE");
        assert_eq!(translated[0].opname, "simple_call");
        assert_eq!(translated[0].args.len(), 3);
        assert!(
            matches!(
                &translated[0].args[1],
                Hlvalue::Constant(c)
                    if matches!(c.value, ConstValue::LowLevelType(_))
            ),
            "PTRTYPE is the type marker, got {:?}",
            translated[0].args[1]
        );
    }

    #[test]
    fn translate_op_vec_deref_is_same_as() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_vec_deref");
        let vars = mint_vars(&mut graph, 3);
        let recv = Hlvalue::Variable(Variable::new());
        let result = Hlvalue::Variable(Variable::new());
        value_map.insert(vars[1].clone(), recv.clone());
        value_map.insert(vars[2].clone(), result.clone());
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: vec!["vec".into(), "Vec".into(), "deref".into()],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![vars[1].clone()]),
                result_ty: ValueType::Ref(None),
            },
        };
        let translated =
            translate_op(&op, &value_map, &empty_call_registry()).expect("Vec::deref must lower");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "same_as");
        assert_eq!(translated[0].args, vec![recv]);
        assert_eq!(translated[0].result, result);
    }

    #[test]
    fn translate_op_call_function_path_rejects_unregistered_multi_segment_path() {
        // Defense-in-depth: an arbitrary multi-segment user path
        // (`some.unknown.module.path`) that misses every layer —
        // CallRegistry, HOST_ENV single-segment builtin, and
        // HOST_ENV module attr (because `some.unknown.module` is not
        // curated in `populate_host_env`) — surfaces a `TyperError`
        // rather than a silent host-attribute resolution.  This pins
        // the implicit HOST_ENV-curation bound that the Layer 3
        // fallback relies on.
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 11); // vars[0..11]
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: vec![
                        "some".into(),
                        "unknown".into(),
                        "module".into(),
                        "path".into(),
                    ],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![]),
                result_ty: ValueType::Int,
            },
        };
        let err = translate_op(&op, &value_map, &empty_call_registry())
            .expect_err("Unregistered FunctionPath must surface TyperError, not silently resolve");
        let msg = format!("{err}");
        assert!(
            msg.contains("not registered in CallRegistry"),
            "error must name the missing-registration invariant, got: {msg}"
        );
    }

    #[test]
    fn translate_op_cast_pointer_marker_rebuilds_two_arg_upstream_call() {
        // `__cast_pointer` marker reconstructs the upstream 2-arg
        // `cast_pointer(PTRTYPE, ptr)` shape (lltype.py):
        // constant callable + interned target class, then the
        // pointer operand.  The frontend carries the root as a
        // trailing ByteStr Constant.
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 10);
        let operand = Variable::new();
        value_map.insert(vars[1].clone(), Hlvalue::Variable(operand.clone()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: crate::model::cast_pointer_call("W_CastTarget", vars[1].clone()),
        };
        let registry = empty_call_registry();
        let translated = translate_op(&op, &value_map, &registry)
            .expect("__cast_pointer marker must lower to simple_call");
        assert_eq!(translated.len(), 1);
        let lowered = &translated[0];
        assert_eq!(lowered.opname, "simple_call");
        assert_eq!(lowered.args.len(), 3);
        let Hlvalue::Constant(ref callable) = lowered.args[0] else {
            panic!("simple_call callable must be a Constant");
        };
        let ConstValue::HostObject(ref host) = callable.value else {
            panic!("cast_pointer callable must be ConstValue::HostObject");
        };
        let expected = HOST_ENV
            .import_module("rpython.rtyper.lltypesystem.lltype")
            .and_then(|m| m.module_get("cast_pointer"))
            .expect("populate_host_env must register lltype.cast_pointer");
        assert_eq!(host, &expected);
        let Hlvalue::Constant(ref class_const) = lowered.args[1] else {
            panic!("target class must be a Constant");
        };
        let ConstValue::HostObject(ref class_host) = class_const.value else {
            panic!("target class must be ConstValue::HostObject");
        };
        // Interned by qualname — every cast site shares one HostObject
        // identity, so `getdesc` resolves them to one ClassDesc.
        let interned = registry
            .bookkeeper()
            .intern_class_by_qualname("W_CastTarget");
        assert_eq!(class_host, &interned);
        assert!(matches!(lowered.args[2], Hlvalue::Variable(ref v) if *v == operand));
    }

    #[test]
    fn translate_op_cast_instance_uses_trailing_root_constant() {
        // `cast_instance_call` puts the target root at args[1] as a
        // ByteStr Constant.  The adapter prepends the HOST_ENV
        // callable and leaves that mixed list intact.
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 10);
        let operand = Variable::new();
        value_map.insert(vars[1].clone(), Hlvalue::Variable(operand.clone()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: crate::model::cast_instance_call("W_CastTarget", vars[1].clone()),
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("cast_instance_call must lower to simple_call");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "simple_call");
        assert_eq!(translated[0].args.len(), 3);
        let Hlvalue::Constant(ref callable) = translated[0].args[0] else {
            panic!("simple_call callable must be a Constant");
        };
        let ConstValue::HostObject(ref host) = callable.value else {
            panic!("callable must be HostObject");
        };
        let expected = HOST_ENV
            .lookup_builtin(crate::runtime_names::shims::CAST_INSTANCE)
            .expect("HOST_ENV must register __cast_instance_intrinsic");
        assert_eq!(host, &expected);
        assert!(
            matches!(&translated[0].args[1], Hlvalue::Variable(v) if *v == operand),
            "operand stays args[1] of simple_call"
        );
        let Hlvalue::Constant(ref root) = translated[0].args[2] else {
            panic!("root must stay a trailing Constant");
        };
        assert_eq!(root.value.as_pystr(), Some("W_CastTarget"));
    }

    #[test]
    fn translate_op_call_synthetic_transparent_ctor_lowers_to_instantiate() {
        // Call::SyntheticTransparentCtor mirrors Rust's `Class { fields }`
        // ctor: an allocation without `__init__`, i.e.
        // `objectmodel.instantiate(Class)`; the field writes follow it.
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 11); // vars[0..11]
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        let ctor = |args: Vec<Variable>| SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::synthetic_transparent_ctor("Point"),
                args: crate::model::call_args(args),
                result_ty: ValueType::Ref(None),
            },
        };
        let translated = translate_op(&ctor(Vec::new()), &value_map, &empty_call_registry())
            .expect("Call::SyntheticTransparentCtor must lower");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "simple_call");
        let [
            Hlvalue::Constant(Constant {
                value: ConstValue::HostObject(ref callable),
                ..
            }),
            Hlvalue::Constant(Constant {
                value: ConstValue::HostObject(ref class),
                ..
            }),
        ] = translated[0].args[..]
        else {
            panic!("expected simple_call(instantiate, class)");
        };
        assert_eq!(callable.qualname(), "rpython.rlib.objectmodel.instantiate");
        assert!(class.is_class());
        assert_eq!(class.qualname(), "Point");

        translate_op(
            &ctor(vec![vars[1].clone()]),
            &value_map,
            &empty_call_registry(),
        )
        .expect_err("a Rust aggregate ctor carries no call operands");
    }

    /// Two graphs that construct the same `MutRef<T>` cell share one class
    /// host. The cell is one placeholder per pointee shape, so a callee's
    /// field read and every caller's constructor resolve the same classdef.
    #[test]
    fn mut_ref_cell_graphs_share_one_class_host() {
        let name = "MutRef<*mut PyObject>";
        let registry = empty_call_registry();
        let host_of = |label: &str| {
            let mut graph = LegacyGraph::new(label);
            let vars = mint_vars(&mut graph, 4);
            let startblock = Block {
                id: graph.startblock,
                inputargs: block_inputargs(&vars, &[1]),
                operations: vec![SpaceOperation {
                    result: Some(vars[2].clone()),
                    kind: OpKind::Call {
                        target: crate::model::CallTarget::synthetic_transparent_struct_ctor(
                            Vec::new(),
                            name,
                        ),
                        args: crate::model::call_args(vec![]),
                        result_ty: ValueType::Ref(Some(name.to_string())),
                    },
                }],
                exitswitch: None,
                exits: vec![link_to_returnblock(
                    vec![LinkArg::Value(vars[2].clone())],
                    graph.returnblock,
                )],
                framestate: None,
                dead: false,
            };
            let returnblock = Block {
                id: graph.returnblock,
                inputargs: block_inputargs(&vars, &[3]),
                operations: vec![],
                exitswitch: None,
                exits: vec![],
                framestate: None,
                dead: false,
            };
            graph.blocks = vec![startblock, returnblock];
            let output = function_graph_to_flowspace(&graph, &registry)
                .expect("MutRef construction must adapt");
            let flowspace_graph = output.graph.borrow();
            let startblock = flowspace_graph.startblock.borrow();
            let op = startblock
                .operations
                .iter()
                .find(|op| op.opname == "simple_call")
                .expect("MutRef ctor lowers to instantiate");
            let Hlvalue::Constant(Constant {
                value: ConstValue::HostObject(class),
                ..
            }) = &op.args[1]
            else {
                panic!("instantiate's class argument must be a HostObject");
            };
            assert_eq!(class.qualname(), name);
            class.clone()
        };
        assert_eq!(host_of("mut_ref_caller_a"), host_of("mut_ref_caller_b"));
    }

    /// A `MutRef<T>` parameter has no struct-field rows, but its input cell
    /// must still be the constructor's interned class — the same host
    /// `SyntheticTransparentCtor` registers through `intern_class_by_qualname`.
    #[test]
    fn mut_ref_input_cell_seeds_constructor_class_host() {
        let name = "MutRef<*mut PyObject>";
        let registry = empty_call_registry();
        let bk = registry.bookkeeper().clone();
        bk.set_struct_fields(Rc::new(crate::front::StructFieldRegistry::default()));

        let mut graph = LegacyGraph::new("mut_ref_callee");
        let entry = graph.startblock;
        let cell = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "cell".to_string(),
                    ty: ValueType::Ref(Some(name.to_string())),
                    class_root: Some(name.to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, cell);

        let cells = derive_subject_inputcells(&graph, Some(&bk))
            .expect("MutRef input must seed a classdef");
        let SomeValue::Instance(inst) = &cells[0] else {
            panic!("MutRef input must be SomeInstance, got {:?}", cells[0]);
        };
        let classdef = inst
            .classdef
            .as_ref()
            .expect("MutRef input cell must carry a classdef");
        let seeded = classdef.borrow().classdesc.borrow().pyobj.clone();

        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut ctor_graph = LegacyGraph::new("mut_ref_ctor");
        let vars = mint_vars(&mut ctor_graph, 2);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[1].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::synthetic_transparent_struct_ctor(
                    Vec::new(),
                    name,
                ),
                args: crate::model::call_args(vec![]),
                result_ty: ValueType::Ref(Some(name.to_string())),
            },
        };
        let translated = translate_op(&op, &value_map, &registry).expect("MutRef ctor must lower");
        let Hlvalue::Constant(Constant {
            value: ConstValue::HostObject(ctor_host),
            ..
        }) = &translated[0].args[1]
        else {
            panic!("instantiate's class argument must be a HostObject");
        };
        assert_eq!(ctor_host.qualname(), name);
        assert_eq!(&seeded, ctor_host);
    }

    /// `exception_class_enum_path_matches` would seed `PyError` for a
    /// `MutRef<error::PyError>` input (`strip_crate_prefix` of the cell
    /// is `PyError`). The cell stays the constructor class.
    #[test]
    fn mut_ref_error_input_seeds_cell_not_exception_class() {
        let name = "MutRef<error::PyError>";
        let registry = empty_call_registry();
        let bk = registry.bookkeeper().clone();
        bk.set_struct_fields(Rc::new(crate::front::StructFieldRegistry::default()));
        let _ = bk.intern_class_by_qualname("pyre_interpreter::error::PyError");
        bk.mint_exception_class_hierarchies(&[crate::front::llbc_hints::ExceptionClassHint::new(
            "PyError",
            "",
            vec!["X".to_string()],
        )]);
        assert!(bk.exception_class_base("PyError").is_some());

        let mut graph = LegacyGraph::new("mut_ref_error_callee");
        let entry = graph.startblock;
        let cell = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "cell".to_string(),
                    ty: ValueType::Ref(Some(name.to_string())),
                    class_root: Some(name.to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, cell);

        let cells = derive_subject_inputcells(&graph, Some(&bk))
            .expect("MutRef input must seed a classdef");
        let SomeValue::Instance(inst) = &cells[0] else {
            panic!("MutRef input must be SomeInstance, got {:?}", cells[0]);
        };
        assert_eq!(
            inst.classdef.as_ref().expect("classdef").borrow().name,
            name
        );
    }

    /// Production `PyError::normalize_exception` stamps `MutRef<PyError>`.
    /// The minted `_exception_class_` leaf is `PyError`; the cell keeps
    /// its own ClassDef and the `value` attr (`mut_ref_shape_rows`).
    #[test]
    fn mut_ref_pyerror_input_seeds_cell_with_value_attr() {
        let name = "MutRef<PyError>";
        let registry = empty_call_registry();
        let bk = registry.bookkeeper().clone();
        bk.set_struct_fields(Rc::new(crate::front::StructFieldRegistry::default()));
        let _ = bk.intern_class_by_qualname("pyre_interpreter::error::PyError");
        bk.mint_exception_class_hierarchies(&[crate::front::llbc_hints::ExceptionClassHint::new(
            "PyError",
            "",
            vec!["X".to_string()],
        )]);
        assert!(bk.exception_class_base("PyError").is_some());

        let mut graph = LegacyGraph::new("normalize_exception");
        let entry = graph.startblock;
        let cell = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "self".to_string(),
                    ty: ValueType::Ref(Some(name.to_string())),
                    class_root: Some(name.to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, cell);

        let cells = derive_subject_inputcells(&graph, Some(&bk))
            .expect("MutRef<PyError> input must seed a classdef");
        let SomeValue::Instance(inst) = &cells[0] else {
            panic!("MutRef input must be SomeInstance, got {:?}", cells[0]);
        };
        let cd = inst.classdef.as_ref().expect("classdef").clone();
        assert_eq!(cd.borrow().name, name);
        assert!(
            cd.borrow().attrs.contains_key("value"),
            "MutRef<PyError> must project value, attrs={:?}",
            cd.borrow().attrs.keys().collect::<Vec<_>>()
        );
    }

    /// `Option<&mut PyError>` stamps `Option<MutRef<PyError>>`. The seed
    /// peels to the cell and noneifies (`SomeInstance.__init__(can_be_None)`).
    #[test]
    fn option_mut_ref_pyerror_input_seeds_nullable_cell() {
        let name = "MutRef<PyError>";
        let registry = empty_call_registry();
        let bk = registry.bookkeeper().clone();
        bk.set_struct_fields(Rc::new(crate::front::StructFieldRegistry::default()));
        let _ = bk.intern_class_by_qualname("pyre_interpreter::error::PyError");
        bk.mint_exception_class_hierarchies(&[crate::front::llbc_hints::ExceptionClassHint::new(
            "PyError",
            "",
            vec!["X".to_string()],
        )]);
        assert!(bk.exception_class_base("PyError").is_some());

        let mut graph = LegacyGraph::new("_trace");
        let entry = graph.startblock;
        let cell = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "operr".to_string(),
                    ty: ValueType::Ref(Some(name.to_string())),
                    class_root: Some(format!("Option<{name}>")),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, cell);

        let cells = derive_subject_inputcells(&graph, Some(&bk))
            .expect("Option<MutRef<PyError>> input must seed a classdef");
        let SomeValue::Instance(inst) = &cells[0] else {
            panic!(
                "Option<MutRef> input must be SomeInstance, got {:?}",
                cells[0]
            );
        };
        let cd = inst.classdef.as_ref().expect("classdef").clone();
        assert_eq!(cd.borrow().name, name);
        assert!(
            inst.can_be_none,
            "Option<&mut T> is SomeInstance(MutRef, can_be_None)"
        );
        assert!(
            cd.borrow().attrs.contains_key("value"),
            "MutRef<PyError> must project value, attrs={:?}",
            cd.borrow().attrs.keys().collect::<Vec<_>>()
        );
    }

    /// A call of each `ll_vec_*` helper lowers to the high-level `Vec`
    /// operation it implements.
    #[test]
    fn translate_op_ll_vec_helper_calls_lower_to_high_level_ops() {
        use majit_ir::rvec::{VecItemKind, VecOp, vec_helper_path};
        for kind in VecItemKind::ALL {
            for op in VecOp::ALL {
                let nargs = match op {
                    VecOp::NewEmpty => 0,
                    VecOp::NewHint
                    | VecOp::NewFixed
                    | VecOp::Length
                    | VecOp::Reverse
                    | VecOp::Free
                    | VecOp::Items
                    | VecOp::PopZero => 1,
                    VecOp::GetItem
                    | VecOp::Append
                    | VecOp::AllocAndSet
                    | VecOp::Extend
                    | VecOp::Prepend
                    | VecOp::PopNonneg
                    | VecOp::CloneFrom => 2,
                    VecOp::SetItem
                    | VecOp::ExtendFromSlice
                    | VecOp::InsertNonneg
                    | VecOp::Resize => 3,
                };
                let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
                let mut graph = LegacyGraph::new("translate_op_fixture");
                let vars = mint_vars(&mut graph, 11);
                let result_var = Hlvalue::Variable(Variable::new());
                value_map.insert(vars[1].clone(), result_var.clone());
                let mut arg_hls = Vec::new();
                for var in &vars[2..2 + nargs] {
                    let hl = Hlvalue::Variable(Variable::new());
                    value_map.insert(var.clone(), hl.clone());
                    arg_hls.push(hl);
                }
                let path = vec_helper_path(op, kind);
                let spaceop = SpaceOperation {
                    result: Some(vars[1].clone()),
                    kind: OpKind::Call {
                        target: crate::model::CallTarget::FunctionPath {
                            segments: path.split("::").map(String::from).collect(),
                            resolved_path: None,
                            fun_decl_id: None,
                            generic_rust_args: Vec::new(),
                            specialization: crate::parse::GraphSpecialization::Regular,
                            is_closure_body: false,
                        },
                        args: crate::model::call_args(vars[2..2 + nargs].to_vec()),
                        result_ty: ValueType::Int,
                    },
                };
                let OpKind::Call { target, args, .. } = &spaceop.kind else {
                    panic!("{path}: expected Call");
                };
                assert!(
                    function_path_is_high_level_op(target, args.len()),
                    "{path} must classify as a high-level op"
                );
                let translated = translate_op(&spaceop, &value_map, &empty_call_registry())
                    .unwrap_or_else(|err| panic!("{path} must lower: {err:?}"));
                let last = translated.last().expect("at least one op");
                assert_eq!(last.result, result_var, "{path}");
                match op {
                    VecOp::NewEmpty | VecOp::NewHint | VecOp::AllocAndSet | VecOp::NewFixed => {
                        assert_eq!(translated.len(), 1);
                        let expected_opname = if matches!(op, VecOp::NewFixed) {
                            "newrustvec_fixed"
                        } else {
                            "newrustvec"
                        };
                        assert_eq!(last.opname, expected_opname);
                        let Hlvalue::Constant(item) = &last.args[0] else {
                            panic!("{path}: item lowleveltype must be a Constant");
                        };
                        let ConstValue::LowLevelType(ll) = &item.value else {
                            panic!(
                                "{path}: item must be a constant lowleveltype, got {:?}",
                                item.value
                            );
                        };
                        let expected = match kind {
                            VecItemKind::Int => LowLevelType::Signed,
                            VecItemKind::Float => LowLevelType::Float,
                            VecItemKind::Ref => {
                                crate::translator::rtyper::lltypesystem::lltype::GCREF.clone()
                            }
                        };
                        assert_eq!(ll.as_ref(), &expected, "{path}");
                        assert_eq!(&last.args[1..], arg_hls.as_slice());
                    }
                    VecOp::Length | VecOp::GetItem | VecOp::SetItem => {
                        assert_eq!(translated.len(), 1);
                        let opname = match op {
                            VecOp::Length => "len",
                            VecOp::GetItem => "getitem",
                            _ => "setitem",
                        };
                        assert_eq!(last.opname, opname);
                        assert_eq!(last.args, arg_hls);
                    }
                    VecOp::Append
                    | VecOp::Reverse
                    | VecOp::Free
                    | VecOp::Items
                    | VecOp::ExtendFromSlice
                    | VecOp::Extend
                    | VecOp::InsertNonneg
                    | VecOp::Prepend
                    | VecOp::PopZero
                    | VecOp::PopNonneg
                    | VecOp::Resize
                    | VecOp::CloneFrom => {
                        let method = match op {
                            VecOp::Append => "append",
                            VecOp::Reverse => "reverse",
                            VecOp::Items => "items",
                            VecOp::ExtendFromSlice => "extend_from_slice",
                            VecOp::Extend => "extend",
                            VecOp::InsertNonneg | VecOp::Prepend => "insert",
                            VecOp::PopZero | VecOp::PopNonneg => "pop",
                            VecOp::Resize => "resize",
                            VecOp::CloneFrom => "clone_from",
                            _ => "free",
                        };
                        assert_eq!(translated.len(), 2);
                        assert_eq!(translated[0].opname, "getattr");
                        assert_eq!(translated[0].args[0], arg_hls[0]);
                        let Hlvalue::Constant(name) = &translated[0].args[1] else {
                            panic!("{path}: method name must be a Constant");
                        };
                        assert_eq!(name.value.as_text(), Some(method));
                        assert_eq!(last.opname, "simple_call");
                        assert_eq!(last.args[0], translated[0].result);
                        if op == VecOp::Prepend || op == VecOp::PopZero {
                            let expected_len = if op == VecOp::Prepend { 3 } else { 2 };
                            assert_eq!(last.args.len(), expected_len, "{path}");
                            let Hlvalue::Constant(index) = &last.args[1] else {
                                panic!("{path}: injected index must be a Constant");
                            };
                            assert!(
                                matches!(index.value, ConstValue::Int(0)),
                                "{path}: injected index must be signed 0, got {:?}",
                                index.value
                            );
                            if op == VecOp::Prepend {
                                assert_eq!(last.args[2], arg_hls[1]);
                            }
                        } else {
                            assert_eq!(&last.args[1..], &arg_hls[1..]);
                        }
                    }
                }
            }
        }
    }

    /// A stamped `RustVec` header on the legacy result is the `newrustvec`
    /// item constant. The flow result keeps an empty concretetype: the
    /// adapter reads the stamp and does not copy it.
    #[test]
    fn translate_op_newrustvec_reads_the_stamped_item_lltype() {
        use crate::translator::rtyper::rrustvec::rust_vec_lltype;
        use majit_ir::rvec::{VecItemKind, VecOp, vec_helper_path};

        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 2);
        let legacy_result = vars[1].clone();
        legacy_result.set_concretetype(Some(rust_vec_lltype(&LowLevelType::Unsigned)));
        let flow_result = Variable::new();
        let result_var = Hlvalue::Variable(flow_result.clone());
        value_map.insert(legacy_result.clone(), result_var.clone());
        let path = vec_helper_path(VecOp::NewEmpty, VecItemKind::Int);
        let spaceop = SpaceOperation {
            result: Some(legacy_result),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: path.split("::").map(String::from).collect(),
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![]),
                result_ty: ValueType::Int,
            },
        };
        let translated = translate_op(&spaceop, &value_map, &empty_call_registry())
            .unwrap_or_else(|err| panic!("{path} must lower: {err:?}"));
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "newrustvec");
        let Hlvalue::Constant(item) = &translated[0].args[0] else {
            panic!("item lowleveltype must be a Constant");
        };
        let ConstValue::LowLevelType(ll) = &item.value else {
            panic!("item must be a constant lowleveltype, got {:?}", item.value);
        };
        assert_eq!(ll.as_ref(), &LowLevelType::Unsigned);
        assert_eq!(flow_result.concretetype(), None);
        assert_eq!(translated[0].result, result_var);
    }

    /// `ll_vec_newlist_*` (`VecOp::NewFixed`) is `newrustvec_fixed`, which
    /// annotates as `SomeRustVec`. Distinct from `newrustvec(ITEM, n)`
    /// (`NewHint` / `ll_newlist_hint`).
    #[test]
    fn translate_op_ll_vec_newlist_annotates_as_somerustvec() {
        use crate::annotator::annrpython::RPythonAnnotator;
        use crate::annotator::model::SomeValue;
        use crate::flowspace::operation::{HLOperation, OpKind as HlOpKind};
        use majit_ir::rvec::{VecItemKind, VecOp, vec_helper_path};

        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 3);
        let result_var = Hlvalue::Variable(Variable::new());
        let n_hl = Hlvalue::Constant(crate::flowspace::model::Constant::new(
            crate::flowspace::model::ConstValue::Int(2),
        ));
        value_map.insert(vars[1].clone(), result_var.clone());
        value_map.insert(vars[2].clone(), n_hl.clone());
        let path = vec_helper_path(VecOp::NewFixed, VecItemKind::Ref);
        let spaceop = SpaceOperation {
            result: Some(vars[1].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: path.split("::").map(String::from).collect(),
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![vars[2].clone()]),
                result_ty: ValueType::Int,
            },
        };
        let translated = translate_op(&spaceop, &value_map, &empty_call_registry())
            .unwrap_or_else(|err| panic!("{path} must lower: {err:?}"));
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "newrustvec_fixed");
        assert_eq!(translated[0].result, result_var);
        assert_eq!(translated[0].args.len(), 2);
        let Hlvalue::Constant(item) = &translated[0].args[0] else {
            panic!("item lowleveltype must be a Constant");
        };
        let ConstValue::LowLevelType(ll) = &item.value else {
            panic!("item must be a constant lowleveltype, got {:?}", item.value);
        };
        assert_eq!(
            ll.as_ref(),
            &crate::translator::rtyper::lltypesystem::lltype::GCREF.clone()
        );
        assert_eq!(translated[0].args[1], n_hl);
        let ann = RPythonAnnotator::new(None, None, None, false);
        let hl = HLOperation::new(HlOpKind::NewRustVecFixed, translated[0].args.clone());
        let Some(SomeValue::RustVec(s_vec)) = hl.consider(&ann).unwrap() else {
            panic!("newrustvec_fixed must type as SomeRustVec");
        };
        assert_eq!(s_vec.item_kind(), Some(VecItemKind::Ref));
    }

    #[test]
    fn translate_op_enumerate_marker_calls_the_enumerate_builtin() {
        // `__majit_enumerate(lst)` (the front's spelling of
        // `lst.iter().enumerate()`) → `simple_call(enumerate, lst)`, so
        // `builtin_enumerate` types it `SomeIterator(s_list, "enumerate")`.
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 2);
        let lst = Hlvalue::Variable(Variable::new());
        let result_var = Hlvalue::Variable(Variable::new());
        value_map.insert(vars[0].clone(), lst.clone());
        value_map.insert(vars[1].clone(), result_var.clone());
        let op = SpaceOperation {
            result: Some(vars[1].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: vec![crate::runtime_names::shims::ENUMERATE.into()],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![vars[0].clone()]),
                result_ty: ValueType::Ref(None),
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("__majit_enumerate marker must lower");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "simple_call");
        let Hlvalue::Constant(ref callable) = translated[0].args[0] else {
            panic!("simple_call callable must be a Constant");
        };
        let ConstValue::HostObject(ref host) = callable.value else {
            panic!("callable must be ConstValue::HostObject");
        };
        assert_eq!(
            *host,
            HOST_ENV
                .lookup_builtin("enumerate")
                .expect("enumerate builtin")
        );
        assert_eq!(translated[0].args[1..], [lst]);
        assert_eq!(translated[0].result, result_var);
    }

    #[test]
    fn translate_op_utf8iter_marker_calls_the_utf8iter_builtin() {
        // `__majit_utf8iter(s)` (the front's spelling of `s.chars()`) →
        // `simple_call(utf8iter, s)`, so `builtin_utf8iter` types it
        // `SomeIterator(s_str, "utf8")`.
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 2);
        let s = Hlvalue::Variable(Variable::new());
        let result_var = Hlvalue::Variable(Variable::new());
        value_map.insert(vars[0].clone(), s.clone());
        value_map.insert(vars[1].clone(), result_var.clone());
        let op = SpaceOperation {
            result: Some(vars[1].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: vec![crate::runtime_names::shims::UTF8_ITER.into()],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![vars[0].clone()]),
                result_ty: ValueType::Ref(None),
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("__majit_utf8iter marker must lower");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "simple_call");
        let Hlvalue::Constant(ref callable) = translated[0].args[0] else {
            panic!("simple_call callable must be a Constant");
        };
        let ConstValue::HostObject(ref host) = callable.value else {
            panic!("callable must be ConstValue::HostObject");
        };
        assert_eq!(
            *host,
            HOST_ENV
                .lookup_builtin("utf8iter")
                .expect("utf8iter builtin")
        );
        assert_eq!(translated[0].args[1..], [s]);
        assert_eq!(translated[0].result, result_var);
    }

    #[test]
    fn translate_op_unichr_as_utf8_marker_calls_the_unichr_as_utf8_builtin() {
        // `__majit_unichr_as_utf8(code)` (the front's spelling of
        // `rutf8.unichr_as_utf8`) → `simple_call(unichr_as_utf8, code)`.
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 2);
        let code = Hlvalue::Variable(Variable::new());
        let result_var = Hlvalue::Variable(Variable::new());
        value_map.insert(vars[0].clone(), code.clone());
        value_map.insert(vars[1].clone(), result_var.clone());
        let op = SpaceOperation {
            result: Some(vars[1].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: vec![crate::runtime_names::shims::UNICHAR_AS_UTF8.into()],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![vars[0].clone()]),
                result_ty: ValueType::Str,
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("__majit_unichr_as_utf8 marker must lower");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "simple_call");
        let Hlvalue::Constant(ref callable) = translated[0].args[0] else {
            panic!("simple_call callable must be a Constant");
        };
        let ConstValue::HostObject(ref host) = callable.value else {
            panic!("callable must be ConstValue::HostObject");
        };
        assert_eq!(
            *host,
            HOST_ENV
                .lookup_builtin("unichr_as_utf8")
                .expect("unichr_as_utf8 builtin")
        );
        assert_eq!(translated[0].args[1..], [code]);
        assert_eq!(translated[0].result, result_var);
    }

    #[test]
    fn translate_op_get_raw_address_of_string_marker_calls_the_builtin() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 2);
        let s = Hlvalue::Variable(Variable::new());
        let result_var = Hlvalue::Variable(Variable::new());
        value_map.insert(vars[0].clone(), s.clone());
        value_map.insert(vars[1].clone(), result_var.clone());
        let op = SpaceOperation {
            result: Some(vars[1].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: vec![crate::runtime_names::shims::GET_RAW_ADDRESS_OF_STRING.into()],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![vars[0].clone()]),
                result_ty: ValueType::Int,
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("__majit_get_raw_address_of_string marker must lower");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "simple_call");
        let Hlvalue::Constant(ref callable) = translated[0].args[0] else {
            panic!("simple_call callable must be a Constant");
        };
        let ConstValue::HostObject(ref host) = callable.value else {
            panic!("callable must be ConstValue::HostObject");
        };
        assert_eq!(
            *host,
            HOST_ENV
                .lookup_builtin("get_raw_address_of_string")
                .expect("get_raw_address_of_string builtin")
        );
        assert_eq!(translated[0].args[1..], [s]);
        assert_eq!(translated[0].result, result_var);
    }

    #[test]
    fn translate_op_charp2str_marker_calls_the_builtin() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 2);
        let cp = Hlvalue::Variable(Variable::new());
        let result_var = Hlvalue::Variable(Variable::new());
        value_map.insert(vars[0].clone(), cp.clone());
        value_map.insert(vars[1].clone(), result_var.clone());
        let op = SpaceOperation {
            result: Some(vars[1].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: vec![crate::runtime_names::shims::CHARP2STR.into()],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![vars[0].clone()]),
                result_ty: ValueType::Str,
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("__majit_charp2str marker must lower");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "simple_call");
        let Hlvalue::Constant(ref callable) = translated[0].args[0] else {
            panic!("simple_call callable must be a Constant");
        };
        let ConstValue::HostObject(ref host) = callable.value else {
            panic!("callable must be ConstValue::HostObject");
        };
        assert_eq!(
            *host,
            HOST_ENV
                .lookup_builtin("charp2str")
                .expect("charp2str builtin")
        );
        assert_eq!(translated[0].args[1..], [cp]);
        assert_eq!(translated[0].result, result_var);
    }

    #[test]
    fn translate_op_charpsize2str_marker_calls_the_builtin() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 3);
        let cp = Hlvalue::Variable(Variable::new());
        let size = Hlvalue::Variable(Variable::new());
        let result_var = Hlvalue::Variable(Variable::new());
        value_map.insert(vars[0].clone(), cp.clone());
        value_map.insert(vars[1].clone(), size.clone());
        value_map.insert(vars[2].clone(), result_var.clone());
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: vec![crate::runtime_names::shims::CHARPSIZE2STR.into()],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![vars[0].clone(), vars[1].clone()]),
                result_ty: ValueType::Str,
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("__majit_charpsize2str marker must lower");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "simple_call");
        let Hlvalue::Constant(ref callable) = translated[0].args[0] else {
            panic!("simple_call callable must be a Constant");
        };
        let ConstValue::HostObject(ref host) = callable.value else {
            panic!("callable must be ConstValue::HostObject");
        };
        assert_eq!(
            *host,
            HOST_ENV
                .lookup_builtin("charpsize2str")
                .expect("charpsize2str builtin")
        );
        assert_eq!(translated[0].args[1..], [cp, size]);
        assert_eq!(translated[0].result, result_var);
    }

    #[test]
    fn translate_op_nonmoving_raw_ptr_for_resizable_list_marker_calls_the_builtin() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 2);
        let lst = Hlvalue::Variable(Variable::new());
        let result_var = Hlvalue::Variable(Variable::new());
        value_map.insert(vars[0].clone(), lst.clone());
        value_map.insert(vars[1].clone(), result_var.clone());
        let op = SpaceOperation {
            result: Some(vars[1].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: vec![
                        crate::runtime_names::shims::NONMOVING_RAW_PTR_FOR_RESIZABLE_LIST.into(),
                    ],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![vars[0].clone()]),
                result_ty: ValueType::Int,
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("__majit_nonmoving_raw_ptr_for_resizable_list marker must lower");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "simple_call");
        let Hlvalue::Constant(ref callable) = translated[0].args[0] else {
            panic!("simple_call callable must be a Constant");
        };
        let ConstValue::HostObject(ref host) = callable.value else {
            panic!("callable must be ConstValue::HostObject");
        };
        assert_eq!(
            *host,
            HOST_ENV
                .lookup_builtin("nonmoving_raw_ptr_for_resizable_list")
                .expect("nonmoving_raw_ptr_for_resizable_list builtin")
        );
        assert_eq!(translated[0].args[1..], [lst]);
        assert_eq!(translated[0].result, result_var);
    }

    #[test]
    fn translate_op_stringbuilder_new_marker_lowers_to_newstringbuilder() {
        // Bare `new()` `__majit_stringbuilder_new` (front builder-mode ctor
        // rewrite) → one `newstringbuilder` op with no operands; the annotator
        // types its result `SomeStringBuilder` and `rtype_newstringbuilder`
        // picks `ll_new(INIT_SIZE)` (`len(hop.args_v) == 0`).
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 11);
        let result_var = Hlvalue::Variable(Variable::new());
        value_map.insert(vars[1].clone(), result_var.clone());
        let op = SpaceOperation {
            result: Some(vars[1].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: vec![crate::runtime_names::shims::STRINGBUILDER_NEW.into()],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![]),
                result_ty: ValueType::Ref(None),
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("__majit_stringbuilder_new marker must lower");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "newstringbuilder");
        assert!(translated[0].args.is_empty());
        assert_eq!(translated[0].result, result_var);
    }

    #[test]
    fn translate_op_stringbuilder_new_marker_forwards_with_capacity_size() {
        // `with_capacity(n)` `__majit_stringbuilder_new` → `newstringbuilder`
        // carrying the size operand `n`.  `rtype_newstringbuilder` then takes
        // the `len(hop.args_v) != 0` branch and threads `ll_new(n)`
        // (rtyper/rbuilder.py) instead of the `INIT_SIZE` default.
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 11);
        let result_var = Hlvalue::Variable(Variable::new());
        value_map.insert(vars[1].clone(), result_var.clone());
        let size = Hlvalue::Variable(Variable::new());
        value_map.insert(vars[2].clone(), size.clone());
        let op = SpaceOperation {
            result: Some(vars[1].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: vec!["__majit_stringbuilder_new".into()],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![vars[2].clone()]),
                result_ty: ValueType::Ref(None),
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("__majit_stringbuilder_new marker must lower");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "newstringbuilder");
        assert_eq!(translated[0].args.len(), 1);
        assert_eq!(translated[0].args[0], size);
        assert_eq!(translated[0].result, result_var);
    }

    #[test]
    fn translate_op_stringbuilder_append_marker_chains_getattr_simple_call() {
        // `__majit_stringbuilder_append(recv, piece)` → `getattr(recv,
        // "append") + simple_call(bound, piece)`, the same method shape as
        // `Vec::push`; reaches `StringBuilderRepr::rtype_method("append")`.
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 11);
        let recv = Hlvalue::Variable(Variable::new());
        let piece = Hlvalue::Variable(Variable::new());
        value_map.insert(vars[1].clone(), recv.clone());
        value_map.insert(vars[2].clone(), piece.clone());
        value_map.insert(vars[3].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[3].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: vec![crate::runtime_names::shims::STRINGBUILDER_APPEND.into()],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![vars[1].clone(), vars[2].clone()]),
                result_ty: ValueType::Void,
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("__majit_stringbuilder_append marker must lower");
        assert_eq!(translated.len(), 2);
        assert_eq!(translated[0].opname, "getattr");
        assert_eq!(translated[0].args.len(), 2);
        assert_eq!(translated[0].args[0], recv);
        let Hlvalue::Constant(ref name_const) = translated[0].args[1] else {
            panic!("append getattr name must be a Constant");
        };
        assert!(matches!(
            name_const.value,
            ConstValue::ByteStr(ref bytes) if bytes == b"append"
        ));
        let bound = &translated[0].result;
        assert_eq!(translated[1].opname, "simple_call");
        assert_eq!(translated[1].args.len(), 2);
        assert_eq!(&translated[1].args[0], bound);
        assert_eq!(translated[1].args[1], piece);
    }

    #[test]
    fn translate_op_rdict_insert_lowers_to_one_insert_method_call() {
        // `RDict::insert(recv, key, value)` → `getattr(recv, "insert") +
        // simple_call(bound, key, value)`. One method call: no `get`
        // probe and no `setitem` (`ll_dict_lookup(FLAG_STORE)` +
        // `_ll_dict_setitem_lookup_done`).
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 11);
        let recv = Hlvalue::Variable(Variable::new());
        let key = Hlvalue::Variable(Variable::new());
        let value = Hlvalue::Variable(Variable::new());
        let result_var = Hlvalue::Variable(Variable::new());
        value_map.insert(vars[1].clone(), recv.clone());
        value_map.insert(vars[2].clone(), key.clone());
        value_map.insert(vars[3].clone(), value.clone());
        value_map.insert(vars[4].clone(), result_var.clone());
        let op = SpaceOperation {
            result: Some(vars[4].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::function_path([
                    "pyre_object",
                    "rordereddict",
                    "RDict",
                    "insert",
                ]),
                args: crate::model::call_args(vec![
                    vars[1].clone(),
                    vars[2].clone(),
                    vars[3].clone(),
                ]),
                result_ty: ValueType::Ref(None),
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("RDict::insert must lower");
        assert_eq!(translated.len(), 2, "getattr + simple_call");
        assert!(
            translated.iter().all(|op| op.opname != "setitem"),
            "insert must not emit setitem"
        );
        assert_eq!(translated[0].opname, "getattr");
        assert_eq!(translated[0].args[0], recv);
        let Hlvalue::Constant(ref name_const) = translated[0].args[1] else {
            panic!("insert getattr name must be a Constant");
        };
        assert!(matches!(
            name_const.value,
            ConstValue::ByteStr(ref bytes) if bytes == b"insert"
        ));
        assert!(
            !matches!(
                name_const.value,
                ConstValue::ByteStr(ref bytes) if bytes == b"get"
            ),
            "insert must not getattr get"
        );
        let bound = &translated[0].result;
        assert_eq!(translated[1].opname, "simple_call");
        assert_eq!(translated[1].args.len(), 3);
        assert_eq!(&translated[1].args[0], bound);
        assert_eq!(translated[1].args[1], key);
        assert_eq!(translated[1].args[2], value);
        assert_eq!(translated[1].result, result_var);
        assert!(
            translated.iter().all(|op| {
                !op.args.iter().any(|arg| {
                    matches!(
                        arg,
                        Hlvalue::Constant(c) if matches!(
                            &c.value,
                            ConstValue::ByteStr(bytes) if bytes == b"get"
                        )
                    )
                })
            }),
            "insert lowering must not mention get"
        );
    }

    #[test]
    fn translate_op_stringbuilder_build_marker_chains_getattr_simple_call() {
        // `__majit_stringbuilder_build(recv)` → `getattr(recv, "build") +
        // simple_call(bound)`, the same shape as `slice.reverse` (no extra
        // arg); reaches `StringBuilderRepr::rtype_method("build")` →
        // `SomeString`.
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 11);
        let recv = Hlvalue::Variable(Variable::new());
        let result_var = Hlvalue::Variable(Variable::new());
        value_map.insert(vars[1].clone(), recv.clone());
        value_map.insert(vars[2].clone(), result_var.clone());
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: vec![crate::runtime_names::shims::STRINGBUILDER_BUILD.into()],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![vars[1].clone()]),
                result_ty: ValueType::Ref(None),
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("__majit_stringbuilder_build marker must lower");
        assert_eq!(translated.len(), 2);
        assert_eq!(translated[0].opname, "getattr");
        assert_eq!(translated[0].args[0], recv);
        let Hlvalue::Constant(ref name_const) = translated[0].args[1] else {
            panic!("build getattr name must be a Constant");
        };
        assert!(matches!(
            name_const.value,
            ConstValue::ByteStr(ref bytes) if bytes == b"build"
        ));
        let bound = &translated[0].result;
        assert_eq!(translated[1].opname, "simple_call");
        assert_eq!(translated[1].args.len(), 1);
        assert_eq!(&translated[1].args[0], bound);
        assert_eq!(translated[1].result, result_var);
    }

    #[test]
    fn translate_op_isinstance_lowers_to_flowspace_isinstance() {
        // OpKind::IsInstance arrives from the tuple-struct match
        // cascade (`front/ast.rs`).  Emit a single
        // `isinstance(obj, cls)` flowspace op so the rtyper dispatches
        // to `InstanceRepr::rtype_isinstance`.
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 4); // vars[0..4]
        let obj_hl_var = Variable::new();
        let cls_hl_var = Variable::new();
        let result_hl_var = Variable::new();
        value_map.insert(vars[1].clone(), Hlvalue::Variable(obj_hl_var.clone()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(cls_hl_var.clone()));
        value_map.insert(vars[3].clone(), Hlvalue::Variable(result_hl_var.clone()));
        let op = SpaceOperation {
            result: Some(vars[3].clone()),
            kind: OpKind::IsInstance {
                obj: vars[1].clone(),
                class_carrier: vars[2].clone(),
                result_ty: ValueType::Bool,
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("OpKind::IsInstance must lower");
        assert_eq!(translated.len(), 1);
        assert_eq!(
            translated[0].opname, "isinstance",
            "IsInstance must emit the flowspace `isinstance` opname",
        );
        assert_eq!(translated[0].args.len(), 2, "isinstance args: [obj, cls]");
        match &translated[0].args[0] {
            Hlvalue::Variable(v) => assert_eq!(v, &obj_hl_var, "args[0] must be obj"),
            other => panic!("args[0] must be Variable, got {other:?}"),
        }
        match &translated[0].args[1] {
            Hlvalue::Variable(v) => {
                assert_eq!(v, &cls_hl_var, "args[1] must be class_carrier")
            }
            other => panic!("args[1] must be Variable, got {other:?}"),
        }
        match &translated[0].result {
            Hlvalue::Variable(v) => {
                assert_eq!(v, &result_hl_var, "result must follow value_map mapping")
            }
            other => panic!("result must be Variable, got {other:?}"),
        }
    }

    #[test]
    fn class_helper_calls_use_registered_bodies_not_high_level_rewrites() {
        use crate::codewriter::call::GraphStore;
        use crate::parse::CallPath;
        use crate::translator::rtyper::call_registry::FunctionPathKey;
        use crate::translator::rtyper::cutover::populate_call_registry_from_call_graphs;

        for (name, arity) in [
            ("ll_issubclass", 2),
            ("ll_isinstance", 2),
            ("ll_issubclass_const", 3),
        ] {
            let segments = vec![
                crate::runtime_names::crates::OBJECT.to_string(),
                "pyobject".to_string(),
                name.to_string(),
            ];
            let mut caller = LegacyGraph::new("caller");
            let vars = mint_vars(&mut caller, arity + 1);
            let value_map: HashMap<Variable, Hlvalue> = vars
                .iter()
                .map(|v| (v.clone(), Hlvalue::Variable(Variable::new())))
                .collect();
            let op = SpaceOperation {
                result: Some(vars[arity].clone()),
                kind: OpKind::Call {
                    target: crate::model::CallTarget::FunctionPath {
                        segments: segments.clone(),
                        resolved_path: None,
                        fun_decl_id: None,
                        generic_rust_args: Vec::new(),
                        specialization: crate::parse::GraphSpecialization::Regular,
                        is_closure_body: false,
                    },
                    args: crate::model::call_args(vars[..arity].iter().cloned()),
                    result_ty: ValueType::Bool,
                },
            };

            // With no body, fail as any unregistered call does: never turn a
            // helper name into isinstance/issubtype to conceal missing input.
            let missing = translate_op(&op, &value_map, &empty_call_registry())
                .expect_err("an absent class helper must not become a high-level operation");
            assert!(
                missing
                    .to_string()
                    .contains("not registered in CallRegistry"),
                "{missing}"
            );

            // Deliberately simple fixture body: this test pins registration
            // and exact callable identity, not subclass arithmetic. Use the
            // PRODUCTION population path so restoring its name-based skip
            // would fail even if manually registered calls still worked.
            let mut body = LegacyGraph::new(name);
            let inputs = mint_vars(&mut body, arity);
            body.block_mut(body.startblock).inputargs = inputs.clone();
            body.set_return(body.startblock, Some(inputs[0].clone()));
            let mut graphs = GraphStore::default();
            graphs.insert(CallPath::from_segments(segments.clone()), body);
            let registry = std::rc::Rc::new(empty_call_registry());
            populate_call_registry_from_call_graphs(&graphs, &[], &[], &[], &[], &registry)
                .expect("register ordinary helper body");
            let entry = registry
                .lookup(&FunctionPathKey::from_segments(segments))
                .expect("helper must not be excluded by name");
            assert!(entry.lift_error().is_none(), "{:?}", entry.lift_error());
            let translated =
                translate_op(&op, &value_map, &registry).expect("registered class helper call");
            assert_eq!(translated.len(), 1);
            assert_eq!(translated[0].opname, "simple_call");
            assert_eq!(translated[0].args.len(), arity + 1);
            let Hlvalue::Constant(callable) = &translated[0].args[0] else {
                panic!("registered callable constant required");
            };
            assert_eq!(
                callable.value,
                ConstValue::HostObject(entry.host_object.clone())
            );
            for (actual, source) in translated[0].args[1..].iter().zip(&vars[..arity]) {
                assert_eq!(actual, &value_map[source]);
            }
            assert_eq!(translated[0].result, value_map[&vars[arity]]);
        }
    }

    /// ExtRegistry residual: populate declines the harvested body so
    /// Layer-3b `HOST_ENV` is the callable (`rlib/jit.py`
    /// `ConditionalCallEntry`). A leftover `FunctionEntry` must not beat
    /// that builtin.
    #[test]
    fn conditional_call_registered_body_beats_host_env() {
        use crate::codewriter::call::GraphStore;
        use crate::parse::CallPath;
        use crate::translator::rtyper::call_registry::FunctionPathKey;
        use crate::translator::rtyper::cutover::populate_call_registry_from_call_graphs;

        let segments = vec![
            "majit_rlib".to_string(),
            "jit".to_string(),
            "conditional_call_elidable1".to_string(),
        ];
        let mut caller = LegacyGraph::new("caller");
        let vars = mint_vars(&mut caller, 4);
        let value_map: HashMap<Variable, Hlvalue> = vars
            .iter()
            .map(|v| (v.clone(), Hlvalue::Variable(Variable::new())))
            .collect();
        let op = SpaceOperation {
            result: Some(vars[3].clone()),
            kind: OpKind::Call {
                // HOST_ENV builtin fixture: no FunDecl/generics.types.
                // Production constructs this path with `function_path`.
                target: crate::model::CallTarget::function_path(segments.clone()),
                args: crate::model::call_args(vars[..3].iter().cloned()),
                result_ty: ValueType::Ref(None),
            },
        };

        let missing = translate_op(&op, &value_map, &empty_call_registry())
            .expect("HOST_ENV Layer-3b resolves the helper when the registry is empty");
        assert_eq!(missing[0].opname, "simple_call");
        let Hlvalue::Constant(host_callable) = &missing[0].args[0] else {
            panic!("HOST_ENV callable constant required");
        };
        let host = crate::flowspace::model::host_env_callable(&segments)
            .expect("majit_rlib.jit.conditional_call_elidable1 is a HOST_ENV builtin");
        assert_eq!(host_callable.value, ConstValue::HostObject(host.clone()));

        // An LLBC body in GraphStore is declined, so populate still
        // leaves Layer-3b as the resolver.
        let mut body = LegacyGraph::new("conditional_call_elidable1");
        let inputs = mint_vars(&mut body, 3);
        body.block_mut(body.startblock).inputargs = inputs.clone();
        body.set_return(body.startblock, Some(inputs[0].clone()));
        let mut graphs = GraphStore::default();
        graphs.insert(CallPath::from_segments(segments.clone()), body);
        let registry = std::rc::Rc::new(empty_call_registry());
        populate_call_registry_from_call_graphs(&graphs, &[], &[], &[], &[], &registry)
            .expect("populate");
        assert!(
            registry
                .lookup(&FunctionPathKey::from_segments(segments.clone()))
                .is_none(),
            "populate must decline the residual body so HOST_ENV wins"
        );
        let translated =
            translate_op(&op, &value_map, &registry).expect("declined helper uses HOST_ENV");
        let Hlvalue::Constant(callable) = &translated[0].args[0] else {
            panic!("callable constant required");
        };
        assert_eq!(callable.value, ConstValue::HostObject(host));
    }

    /// A leftover `FunctionEntry` (Layer-1 would otherwise win) must not
    /// beat `ConditionalCallEntry`. `allocate` ctor stubs stay on the
    /// registry: they are declined and have no HOST_ENV callable.
    #[test]
    fn conditional_call_leftover_function_entry_loses_to_host_env() {
        use crate::flowspace::argument::Signature;
        use crate::translator::rtyper::call_registry::FunctionPathKey;

        let segments = vec![
            "majit_rlib".to_string(),
            "jit".to_string(),
            "conditional_call3".to_string(),
        ];
        let mut caller = LegacyGraph::new("caller");
        let vars = mint_vars(&mut caller, 6);
        let value_map: HashMap<Variable, Hlvalue> = vars
            .iter()
            .map(|v| (v.clone(), Hlvalue::Variable(Variable::new())))
            .collect();
        let op = SpaceOperation {
            result: Some(vars[5].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: segments.clone(),
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vars[..5].iter().cloned()),
                result_ty: ValueType::Void,
            },
        };
        let registry = empty_call_registry();
        registry.get_or_register(
            FunctionPathKey::from_segments(segments.clone()),
            Signature::new(
                vec![
                    "cond".to_string(),
                    "function".to_string(),
                    "a".to_string(),
                    "b".to_string(),
                    "c".to_string(),
                ],
                None,
                None,
            ),
        );
        assert!(
            registry
                .lookup(&FunctionPathKey::from_segments(segments.clone()))
                .is_some(),
            "fixture plants a leftover FunctionEntry"
        );
        let host = crate::flowspace::model::host_env_callable(&segments)
            .expect("majit_rlib.jit.conditional_call3 is a HOST_ENV builtin");
        let translated =
            translate_op(&op, &value_map, &registry).expect("leftover FunctionEntry loses");
        let Hlvalue::Constant(callable) = &translated[0].args[0] else {
            panic!("callable constant required");
        };
        assert_eq!(callable.value, ConstValue::HostObject(host));
    }

    #[test]
    fn translate_op_call_method_chains_getattr_simple_call() {
        // Call::Method `obj.method(args)` → 2-op chain `[getattr(obj,
        // "method") -> meth, simple_call(meth, args[1..])]`, mirroring
        // `flowspace/flowcontext.py: LOAD_ATTR + CALL_FUNCTION` shape.
        // args[0] is the receiver (matches Rust method-call lowering).
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 11); // vars[0..11]
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new())); // receiver
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new())); // arg
        value_map.insert(vars[3].clone(), Hlvalue::Variable(Variable::new())); // result
        let op = SpaceOperation {
            result: Some(vars[3].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::method("push", Some("Vec".into())),
                args: crate::model::call_args(vec![vars[1].clone(), vars[2].clone()]),
                result_ty: ValueType::Int,
            },
        };
        let translated =
            translate_op(&op, &value_map, &empty_call_registry()).expect("Call::Method must lower");
        assert_eq!(translated.len(), 2);
        assert_eq!(translated[0].opname, "getattr");
        assert_eq!(translated[1].opname, "simple_call");
        // getattr's name arg is the method name as a byte string.
        let Hlvalue::Constant(ref name_const) = translated[0].args[1] else {
            panic!("getattr method-name arg must be a Constant");
        };
        assert!(matches!(
            name_const.value,
            ConstValue::ByteStr(ref bytes) if bytes == b"push"
        ));
        // Bound-method Variable identity threads from getattr.result into
        // simple_call.args[0].
        let Hlvalue::Variable(ref m1) = translated[0].result else {
            panic!("getattr result must be Variable");
        };
        let Hlvalue::Variable(ref m2) = translated[1].args[0] else {
            panic!("simple_call's first arg must be Variable (bound method)");
        };
        assert_eq!(
            m1.id(),
            m2.id(),
            "bound method Variable identity must thread"
        );
        // simple_call args = [bound_method, args[1..]]
        assert_eq!(translated[1].args.len(), 2);
    }

    #[test]
    fn translate_op_indirect_call_without_family_key_lowers_to_simple_call() {
        // An IndirectCall carrying no `family_key` is a stored function
        // pointer. The annotator sees `simple_call(funcptr, *args)`
        // (`SomePtr.call`); `PtrRepr.rtype_simple_call` later emits
        // `indirect_call` with `inputconst(Void, None)`.
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 11); // vars[0..11]
        let funcptr_hl = Hlvalue::Variable(Variable::new());
        let arg_hl = Hlvalue::Variable(Variable::new());
        let result_hl = Hlvalue::Variable(Variable::new());
        value_map.insert(vars[1].clone(), funcptr_hl.clone());
        value_map.insert(vars[2].clone(), arg_hl.clone());
        value_map.insert(vars[3].clone(), result_hl.clone());
        let op = SpaceOperation {
            result: Some(vars[3].clone()),
            kind: OpKind::IndirectCall {
                funcptr: vars[1].clone(),
                args: vec![vars[2].clone()],
                graphs: None,
                family_key: None,
                result_ty: ValueType::Int,
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("a stored function-pointer IndirectCall lowers to simple_call");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "simple_call");
        assert_eq!(translated[0].args.len(), 2);
        assert_eq!(translated[0].args[0], funcptr_hl);
        assert_eq!(translated[0].args[1], arg_hl);
        assert_eq!(translated[0].result, result_hl);
    }

    /// An IndirectCall carrying eval-hook graphs is `get_eval_fn()`: a stored
    /// function pointer whose family is the registered evaluators. The
    /// annotator sees `simple_call` of that pointer (`PtrRepr.rtype_simple_call`
    /// later emits `indirect_call` with `c_graphs`).
    #[test]
    fn translate_op_indirect_call_with_eval_hook_graphs_lowers_to_simple_call() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 11);
        for v in &vars[1..4] {
            value_map.insert(v.clone(), Hlvalue::Variable(Variable::new()));
        }
        let op = SpaceOperation {
            result: Some(vars[3].clone()),
            kind: OpKind::IndirectCall {
                funcptr: vars[1].clone(),
                args: vec![vars[2].clone()],
                graphs: Some(vec![crate::parse::CallPath::from_segments([
                    "eval_with_jit",
                ])]),
                family_key: None,
                result_ty: ValueType::Int,
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("an eval-hook IndirectCall lowers to simple_call of the pointer");
        let names: Vec<&str> = translated.iter().map(|o| o.opname.as_str()).collect();
        assert_eq!(names, vec!["simple_call"]);
        assert_eq!(translated[0].args.len(), 2);
    }

    /// `IndirectFamilyKey::DynTrait` names a dyn-trait vtable slot and
    /// lowers to the same pre-rtyper shape as its `CallTarget::Indirect`
    /// twin: `getattr(receiver, method)` then `simple_call`. The annotator
    /// never sees an `indirect_call` — `rpbc.py` mints that inside
    /// `rtype_simple_call`, downstream of here.
    #[test]
    fn translate_op_indirect_call_with_family_key_lowers_to_getattr_simple_call() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 11);
        for v in &vars[1..4] {
            value_map.insert(v.clone(), Hlvalue::Variable(Variable::new()));
        }
        let op = SpaceOperation {
            result: Some(vars[3].clone()),
            kind: OpKind::IndirectCall {
                funcptr: vars[1].clone(),
                args: vec![vars[2].clone()],
                graphs: None,
                family_key: Some(crate::model::IndirectFamilyKey::dyn_trait("Handler", "run")),
                result_ty: ValueType::Int,
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("a family-keyed IndirectCall lowers to the dyn-dispatch shape");
        let names: Vec<&str> = translated.iter().map(|o| o.opname.as_str()).collect();
        assert_eq!(names, vec!["getattr", "simple_call"]);
        let Hlvalue::Constant(ref name_const) = translated[0].args[1] else {
            panic!("getattr's second arg must be the method-name Constant");
        };
        assert!(matches!(
            name_const.value,
            ConstValue::ByteStr(ref bytes) if bytes == b"run"
        ));
        // The bound method threads from getattr.result into simple_call.args[0],
        // and args[0] of the op — the receiver — is consumed by the getattr.
        let Hlvalue::Variable(ref m1) = translated[0].result else {
            panic!("getattr result must be Variable");
        };
        let Hlvalue::Variable(ref m2) = translated[1].args[0] else {
            panic!("simple_call's first arg must be the bound method Variable");
        };
        assert_eq!(m1.id(), m2.id());
        assert_eq!(translated[1].args.len(), 1, "the receiver is not re-passed");
    }

    /// A harvested struct FnPtr field (`instance_getclass`'s
    /// `(access.getclass)(obj)`) keeps the already-loaded `funcptr` and
    /// spells `simple_call(funcptr, *args)`. The dyn-trait getattr of the
    /// slot name off `args[0]` is the wrong shape for this family.
    #[test]
    fn translate_op_indirect_call_fnptr_field_family_lowers_to_simple_call() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 11);
        let funcptr_hl = Hlvalue::Variable(Variable::new());
        let arg_hl = Hlvalue::Variable(Variable::new());
        let result_hl = Hlvalue::Variable(Variable::new());
        value_map.insert(vars[1].clone(), funcptr_hl.clone());
        value_map.insert(vars[2].clone(), arg_hl.clone());
        value_map.insert(vars[3].clone(), result_hl.clone());
        let op = SpaceOperation {
            result: Some(vars[3].clone()),
            kind: OpKind::IndirectCall {
                funcptr: vars[1].clone(),
                args: vec![vars[2].clone()],
                graphs: None,
                family_key: Some(crate::model::IndirectFamilyKey::fnptr_field(
                    "mapdict::MapdictMixinAccess",
                    "getclass",
                )),
                result_ty: ValueType::Int,
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("a FnPtr-field IndirectCall lowers to simple_call of the loaded funcptr");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "simple_call");
        assert_eq!(translated[0].args.len(), 2);
        assert_eq!(translated[0].args[0], funcptr_hl);
        assert_eq!(translated[0].args[1], arg_hl);
        assert_eq!(translated[0].result, result_hl);
    }

    /// `mapdict::instance_getclass` shape: a loaded FnPtr field called with
    /// the object. Adapter spells `simple_call(funcptr, *args)` — not the
    /// dyn-trait `getattr` of the slot name off `args[0]`.
    ///
    /// A subject-root `fn` Input seeds `Impossible` so a caller `pycall`
    /// can union the family (`description.py` `FunctionDesc.pycall`).
    /// `consider_op` then blocks that `simple_call` (`annrpython.py`
    /// Impossible arg); rtype of a harvested function PBC is
    /// `functions_pbc_repr_simple_call_emits_indirect_call_op`, and
    /// family fill is `fnptr_field_family_key_fills_graphs_and_clears_key`.
    #[test]
    fn instance_getclass_fnptr_field_annotates_and_rtypes_indirect_call_with_family() {
        let mut graph = LegacyGraph::new("instance_getclass");
        let entry = graph.startblock;
        let f_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "getclass".to_string(),
                    ty: ValueType::Int,
                    class_root: Some("fn(i64) -> bool".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        let x_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "obj".to_string(),
                    ty: ValueType::Int,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, f_var.clone());
        graph.push_inputarg_var(entry, x_var.clone());
        let r_var = graph
            .push_op_var(
                entry,
                OpKind::IndirectCall {
                    funcptr: f_var,
                    args: vec![x_var],
                    graphs: None,
                    family_key: Some(crate::model::IndirectFamilyKey::fnptr_field(
                        "mapdict::MapdictMixinAccess",
                        "getclass",
                    )),
                    result_ty: ValueType::Bool,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(r_var.clone()));

        let registry = CallRegistry::new(Rc::new(Bookkeeper::new()));
        let lifted = function_graph_to_flowspace(&graph, &registry)
            .expect("FnPtr-field IndirectCall must lift to simple_call");
        let start = lifted.graph.borrow().startblock.clone();
        let lifted_ops = start.borrow().operations.clone();
        let simple = lifted_ops
            .iter()
            .find(|op| op.opname == "simple_call")
            .expect("adapter lowers FnPtr-field IndirectCall to simple_call");
        assert_eq!(simple.args.len(), 2);
        assert!(
            lifted_ops.iter().all(|op| op.opname != "getattr"),
            "FnPtr-field dispatch must not getattr the slot name off the receiver"
        );

        let cells = derive_subject_inputcells(&graph, Some(&registry.bookkeeper()))
            .expect("fn Input must project a cell");
        assert_eq!(cells.len(), 2);
        assert!(
            matches!(cells[0], SomeValue::Impossible),
            "subject-root fn Input seeds Impossible, got {:?}",
            cells[0]
        );
        let _ = r_var;
    }

    #[test]
    fn translate_op_vec_len_word_lowers_to_len() {
        // `VecFieldPart::Len` is `rtype_len`: the result is the count, not
        // the list. An inline field is `len(getattr(owner, field))`; a
        // pointer to the Vec is `len(vec)`.
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 4);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        let inline = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::FieldRead {
                base: vars[1].clone(),
                field: crate::model::FieldDescriptor::new("entries", Some("RDict".into()))
                    .with_inline_vec(true)
                    .with_vec_part(crate::model::VecFieldPart::Len),
                ty: ValueType::Int,
                pure: false,
            },
        };
        let translated =
            translate_op(&inline, &value_map, &empty_call_registry()).expect("inline Vec len read");
        let names: Vec<&str> = translated.iter().map(|op| op.opname.as_str()).collect();
        assert_eq!(names, vec!["getattr", "len"]);
        let Hlvalue::Variable(ref list_v) = translated[0].result else {
            panic!("getattr result must be the list");
        };
        let Hlvalue::Variable(ref len_arg) = translated[1].args[0] else {
            panic!("len argument must be the list");
        };
        assert_eq!(list_v.id(), len_arg.id());
        let Hlvalue::Variable(ref len_res) = translated[1].result else {
            panic!("len result must be a variable");
        };
        let Hlvalue::Variable(mapped) = value_map.get(&vars[2]).unwrap() else {
            panic!("field-read result must map to a variable");
        };
        assert_eq!(len_res.id(), mapped.id());

        let word = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::FieldRead {
                base: vars[1].clone(),
                field: crate::model::FieldDescriptor::new("len", Some("alloc::vec::Vec".into()))
                    .with_vec_part(crate::model::VecFieldPart::Len),
                ty: ValueType::Int,
                pure: false,
            },
        };
        let translated =
            translate_op(&word, &value_map, &empty_call_registry()).expect("Vec len word");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "len");
    }

    #[test]
    fn translate_op_one_word_vec_field_len_is_signed_length_word() {
        // One-word-item Vec field: `rlist.py` `ll_length` is `return l.length`.
        // getattr of the Vec field would annotate it as RustVec.
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 4);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::FieldRead {
                base: vars[1].clone(),
                field: crate::model::FieldDescriptor::new("items", Some("W_ListObject".into()))
                    .with_vec_part(crate::model::VecFieldPart::Len),
                ty: ValueType::Int,
                pure: false,
            },
        };
        let translated =
            translate_op(&op, &value_map, &empty_call_registry()).expect("one-word Vec len word");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "getattr");
        let Hlvalue::Constant(ref name) = translated[0].args[1] else {
            panic!("getattr name");
        };
        assert!(matches!(&name.value, ConstValue::ByteStr(s) if s == b"items.len"));
    }

    #[test]
    fn translate_op_tuple_vec_len_word_lowers_to_getitem_len() {
        // `t.0.len()` of a shaped tuple is `len(getitem(t, 0))`
        // (`rtuple.py` `rtype_getitem` + `rlist.py` `rtype_len`). SomeTuple
        // has no `__pos_0` attribute. One-word item fields do not stamp
        // `inline_vec`; the tuple arm does not require it.
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 4);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::FieldRead {
                base: vars[1].clone(),
                field: crate::model::FieldDescriptor::new(
                    "__pos_0",
                    Some("Tuple<Vec<*mut PyObject>,Vec<*mut PyObject>>".into()),
                )
                .with_vec_part(crate::model::VecFieldPart::Len),
                ty: ValueType::Int,
                pure: false,
            },
        };
        let translated =
            translate_op(&op, &value_map, &empty_call_registry()).expect("tuple Vec len read");
        let names: Vec<&str> = translated.iter().map(|op| op.opname.as_str()).collect();
        assert_eq!(names, vec!["getitem", "len"]);
        let Hlvalue::Constant(ref idx) = translated[0].args[1] else {
            panic!("getitem index");
        };
        assert!(matches!(idx.value, ConstValue::Int(0)));
    }

    #[test]
    fn translate_op_fat_len_lowers_to_getattr_len() {
        // FatLen is the inline-vec shape: `len(getattr(owner, field))`.
        // The field-read result is the `len` result, an int. FatData stays
        // `getattr` of the field (the data pointer).
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 5);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[3].clone(), Hlvalue::Variable(Variable::new()));
        let len_op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::FieldRead {
                base: vars[1].clone(),
                field: crate::model::FieldDescriptor::new(
                    "varnames",
                    Some("bytecode::CodeObject".into()),
                )
                .with_vec_part(crate::model::VecFieldPart::FatLen),
                ty: ValueType::Int,
                pure: false,
            },
        };
        let translated =
            translate_op(&len_op, &value_map, &empty_call_registry()).expect("fat len");
        let names: Vec<&str> = translated.iter().map(|op| op.opname.as_str()).collect();
        assert_eq!(names, vec!["getattr", "len"]);
        let Hlvalue::Constant(ref name_const) = translated[0].args[1] else {
            panic!("getattr name");
        };
        assert!(matches!(
            name_const.value,
            ConstValue::ByteStr(ref bytes) if bytes == b"varnames"
        ));
        let Hlvalue::Variable(ref len_res) = translated[1].result else {
            panic!("len result");
        };
        let Hlvalue::Variable(mapped) = value_map.get(&vars[2]).unwrap() else {
            panic!("mapped result");
        };
        assert_eq!(len_res.id(), mapped.id());
        let Hlvalue::Variable(ref getattr_res) = translated[0].result else {
            panic!("getattr result");
        };
        assert_ne!(getattr_res.id(), mapped.id());

        let data_op = SpaceOperation {
            result: Some(vars[3].clone()),
            kind: OpKind::FieldRead {
                base: vars[1].clone(),
                field: crate::model::FieldDescriptor::new(
                    "localspluskinds",
                    Some("bytecode::CodeObject".into()),
                )
                .with_vec_part(crate::model::VecFieldPart::FatData),
                ty: ValueType::Ref(None),
                pure: false,
            },
        };
        let translated =
            translate_op(&data_op, &value_map, &empty_call_registry()).expect("fat data");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "getattr");
        let Hlvalue::Variable(ref data_res) = translated[0].result else {
            panic!("data result");
        };
        let Hlvalue::Variable(mapped) = value_map.get(&vars[3]).unwrap() else {
            panic!("mapped data");
        };
        assert_eq!(data_res.id(), mapped.id());
    }

    #[test]
    fn translate_op_ownerless_fat_window_lowers_to_getitem() {
        // A split window value is already the `SomeTuple`; FatData / FatLen
        // are `getitem` (`rtuple.py` `TupleRepr.getitem`). `CodeObject.varnames`
        // keeps an owner_root and stays `len(getattr)` above.
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 5);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[3].clone(), Hlvalue::Variable(Variable::new()));
        let data_op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::FieldRead {
                base: vars[1].clone(),
                field: crate::model::FieldDescriptor::new("__pos_0", None)
                    .with_vec_part(crate::model::VecFieldPart::FatData),
                ty: ValueType::Unsigned,
                pure: false,
            },
        };
        let translated =
            translate_op(&data_op, &value_map, &empty_call_registry()).expect("ownerless fat data");
        assert_eq!(
            translated
                .iter()
                .map(|op| op.opname.as_str())
                .collect::<Vec<_>>(),
            vec!["getitem"]
        );
        let Hlvalue::Constant(ref idx) = translated[0].args[1] else {
            panic!("getitem index");
        };
        let expected_data = fat_dyn_word_index(false);
        assert!(matches!(idx.value, ConstValue::Int(n) if n == expected_data));

        let len_op = SpaceOperation {
            result: Some(vars[3].clone()),
            kind: OpKind::FieldRead {
                base: vars[1].clone(),
                field: crate::model::FieldDescriptor::new("__pos_0", None)
                    .with_vec_part(crate::model::VecFieldPart::FatLen),
                ty: ValueType::Int,
                pure: false,
            },
        };
        let translated =
            translate_op(&len_op, &value_map, &empty_call_registry()).expect("ownerless fat len");
        assert_eq!(
            translated
                .iter()
                .map(|op| op.opname.as_str())
                .collect::<Vec<_>>(),
            vec!["getitem"]
        );
        let Hlvalue::Constant(ref idx) = translated[0].args[1] else {
            panic!("getitem index");
        };
        let expected_len = fat_dyn_word_index(true);
        assert!(matches!(idx.value, ConstValue::Int(n) if n == expected_len));
    }

    #[test]
    fn translate_op_fat_len_dyn_fat_lowers_to_getattr_getitem() {
        // DictStrategyRef.imp is `&'static dyn DictStrategy` (`two_word_fat_struct`).
        // FatLen is getitem of that pair, not len() → getattr("__len__").
        let bk = Rc::new(Bookkeeper::new());
        let mut fields = crate::front::StructFieldRegistry::default();
        fields.fields.insert(
            "DictStrategyRef".to_string(),
            vec![("imp".to_string(), "&'static dyn DictStrategy".to_string())],
        );
        bk.set_struct_fields(Rc::new(fields));
        let registry = CallRegistry::new(bk);
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 5);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        let len_op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::FieldRead {
                base: vars[1].clone(),
                field: crate::model::FieldDescriptor::new("imp", Some("DictStrategyRef".into()))
                    .with_vec_part(crate::model::VecFieldPart::FatLen),
                ty: ValueType::Int,
                pure: false,
            },
        };
        let translated = translate_op(&len_op, &value_map, &registry).expect("dyn-fat len");
        let names: Vec<&str> = translated.iter().map(|op| op.opname.as_str()).collect();
        assert_eq!(names, vec!["getattr", "getitem"]);
        let Hlvalue::Constant(ref name_const) = translated[0].args[1] else {
            panic!("getattr name");
        };
        assert!(matches!(
            name_const.value,
            ConstValue::ByteStr(ref bytes) if bytes == b"imp"
        ));
        let Hlvalue::Constant(ref idx) = translated[1].args[1] else {
            panic!("getitem index");
        };
        let expected = fat_dyn_word_index(true);
        assert!(matches!(idx.value, ConstValue::Int(n) if n == expected));
    }

    #[test]
    fn translate_op_raw_owner_boxed_slice_lowers_to_getattr_getitem() {
        let fields = {
            let mut fields = crate::front::StructFieldRegistry::default();
            fields.fields.insert(
                "CodeObject".to_string(),
                vec![("localspluskinds".to_string(), "Box<[u8]>".to_string())],
            );
            Rc::new(fields)
        };
        let bk = Rc::new(Bookkeeper::new());
        bk.set_struct_fields(fields.clone());
        bk.set_raw_alloc_flavor_structs(std::collections::HashSet::from(
            ["CodeObject".to_string()],
        ));
        let registry = CallRegistry::new(bk);
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 5);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[3].clone(), Hlvalue::Variable(Variable::new()));
        let len_op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::FieldRead {
                base: vars[1].clone(),
                field: crate::model::FieldDescriptor::new(
                    "localspluskinds",
                    Some("CodeObject".into()),
                )
                .with_vec_part(crate::model::VecFieldPart::FatLen),
                ty: ValueType::Int,
                pure: false,
            },
        };
        let translated = translate_op(&len_op, &value_map, &registry).expect("raw boxed slice len");
        let names: Vec<&str> = translated.iter().map(|op| op.opname.as_str()).collect();
        assert_eq!(names, vec!["getattr", "getitem"]);
        let Hlvalue::Constant(ref idx) = translated[1].args[1] else {
            panic!("getitem index");
        };
        let expected_len = fat_dyn_word_index(true);
        assert!(matches!(idx.value, ConstValue::Int(n) if n == expected_len));

        let data_op = SpaceOperation {
            result: Some(vars[3].clone()),
            kind: OpKind::FieldRead {
                base: vars[1].clone(),
                field: crate::model::FieldDescriptor::new(
                    "localspluskinds",
                    Some("CodeObject".into()),
                )
                .with_vec_part(crate::model::VecFieldPart::FatData),
                ty: ValueType::Int,
                pure: false,
            },
        };
        let translated =
            translate_op(&data_op, &value_map, &registry).expect("raw boxed slice data");
        let names: Vec<&str> = translated.iter().map(|op| op.opname.as_str()).collect();
        assert_eq!(names, vec!["getattr", "getitem"]);
        let Hlvalue::Constant(ref idx) = translated[1].args[1] else {
            panic!("getitem index");
        };
        let expected_data = fat_dyn_word_index(false);
        assert!(matches!(idx.value, ConstValue::Int(n) if n == expected_data));

        let bk_gc = Rc::new(Bookkeeper::new());
        bk_gc.set_struct_fields(fields);
        let registry_gc = CallRegistry::new(bk_gc);
        let translated =
            translate_op(&len_op, &value_map, &registry_gc).expect("gc boxed slice len");
        let names: Vec<&str> = translated.iter().map(|op| op.opname.as_str()).collect();
        assert_eq!(names, vec!["getattr", "len"]);
    }

    #[test]
    fn translate_op_fat_meta_lowers_to_getattr_getitem_without_struct_fields() {
        // `dyn_fat::emit_fat_len` tags the vtable Int as `FatMeta`. The
        // adapter keys that tag, not a struct-field spelling lookup.
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 5);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        let meta_op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::FieldRead {
                base: vars[1].clone(),
                field: crate::model::FieldDescriptor::new("imp", Some("DictStrategyRef".into()))
                    .with_vec_part(crate::model::VecFieldPart::FatMeta),
                ty: ValueType::Int,
                pure: false,
            },
        };
        let translated =
            translate_op(&meta_op, &value_map, &empty_call_registry()).expect("dyn-fat meta");
        let names: Vec<&str> = translated.iter().map(|op| op.opname.as_str()).collect();
        assert_eq!(names, vec!["getattr", "getitem"]);
    }

    fn translate_field_read(
        field: crate::model::FieldDescriptor,
        ty: ValueType,
        registry: &CallRegistry,
    ) -> Vec<crate::flowspace::model::SpaceOperation> {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 3);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::FieldRead {
                base: vars[1].clone(),
                field,
                ty,
                pure: false,
            },
        };
        translate_op(&op, &value_map, registry).expect("FieldRead must lower")
    }

    fn getitem_index(op: &crate::flowspace::model::SpaceOperation) -> i64 {
        assert_eq!(op.opname, "getitem");
        let Hlvalue::Constant(ref idx) = op.args[1] else {
            panic!("getitem index constant, got {:?}", op.args[1]);
        };
        match &idx.value {
            ConstValue::Int(n) => *n,
            other => panic!("getitem index Int, got {other:?}"),
        }
    }

    #[test]
    fn translate_op_tuple_item_fat_dyn_parts_are_getitem_then_word() {
        // `pair.1` of a shaped tuple is `getitem(t, 1)`
        // (`rtuple.py` `TupleRepr.getitem_internal`). FatData / FatMeta
        // of that item then take the data / metadata word of the same
        // selected value (`rtuple.py` `rtype_getitem`). SomeTuple has
        // no `__pos_1` attribute.
        //
        // Owner string is the one `dyn_fat_field_parts` puts on
        // `dyn_trait_tuple_item_copy_passed_to_pair_abi_formal_reads_item_parts`
        // (`Tuple` + `tyref_tuple_suffix`; unresolved `DynTrait` is
        // `charon_dyn_trait_to_ast_string` `"dyn"`). The live empty
        // registry is that fixture's harvest: no `TypeDecl` rows,
        // `positional_shape_rows` still answers `__pos_1`.
        let owner = "Tuple<u64,dyn>";
        let field = |part: crate::model::VecFieldPart| {
            crate::model::FieldDescriptor::new("__pos_1", Some(owner.into())).with_vec_part(part)
        };
        let registry = call_registry_with_live_struct_fields();
        assert!(
            field_spelling_is_dyn_fat(&registry, &field(crate::model::VecFieldPart::FatData)),
            "item 1 is fat dyn so FatData extracts a word"
        );
        let data = translate_field_read(
            field(crate::model::VecFieldPart::FatData),
            ValueType::Ref(None),
            &registry,
        );
        let meta = translate_field_read(
            field(crate::model::VecFieldPart::FatMeta),
            ValueType::Int,
            &registry,
        );
        for (translated, metadata) in [(&data, false), (&meta, true)] {
            let names: Vec<&str> = translated.iter().map(|op| op.opname.as_str()).collect();
            assert_eq!(
                names,
                vec!["getitem", "getitem"],
                "tuple item then fat word, metadata={metadata}: {translated:?}"
            );
            assert_eq!(getitem_index(&translated[0]), 1);
            assert_eq!(getitem_index(&translated[1]), fat_dyn_word_index(metadata));
            assert!(
                translated
                    .iter()
                    .all(|op| getattr_attr_bytes(op) != Some(b"__pos_1".as_slice())),
                "SomeTuple has no __pos_1 attribute: {translated:?}"
            );
        }
    }

    #[test]
    fn translate_op_tuple_item_slice_fat_data_is_getitem() {
        // FatData of a shaped-tuple `&[i64]` item is the list itself
        // (`rtuple.py` `rtype_getitem`), not word 0 of that list.
        // `&[i64]` is not `field_spelling_is_dyn_fat` (`is_shared_u8_slice_spelling`
        // is only `&[u8]`).
        let owner = "Tuple<u64,&[i64]>";
        let field = crate::model::FieldDescriptor::new("__pos_1", Some(owner.into()))
            .with_vec_part(crate::model::VecFieldPart::FatData);
        let registry = call_registry_with_live_struct_fields();
        assert!(
            !field_spelling_is_dyn_fat(&registry, &field),
            "slice item is not a fat dyn value: {:?}",
            projected_owner_field_spelling(&registry, &field)
        );
        let translated = translate_field_read(field, ValueType::Ref(None), &registry);
        let names: Vec<&str> = translated.iter().map(|op| op.opname.as_str()).collect();
        assert_eq!(
            names,
            vec!["getitem"],
            "slice tuple item FatData is the list: {translated:?}"
        );
        assert_eq!(getitem_index(&translated[0]), 1);
    }

    #[test]
    fn translate_op_tuple_item_slice_fat_len_is_getitem_then_len() {
        // FatLen of a non-dyn tuple item is `len` of the selected list
        // (`ListRepr.rtype_len`), after `getitem(t, N)`.
        let owner = "Tuple<u64,&[i64]>";
        let field = crate::model::FieldDescriptor::new("__pos_1", Some(owner.into()))
            .with_vec_part(crate::model::VecFieldPart::FatLen);
        let registry = call_registry_with_live_struct_fields();
        assert!(
            !field_spelling_is_dyn_fat(&registry, &field),
            "slice item is not a fat dyn value: {:?}",
            projected_owner_field_spelling(&registry, &field)
        );
        let translated = translate_field_read(field, ValueType::Int, &registry);
        let names: Vec<&str> = translated.iter().map(|op| op.opname.as_str()).collect();
        assert_eq!(
            names,
            vec!["getitem", "len"],
            "slice tuple item FatLen: {translated:?}"
        );
        assert_eq!(getitem_index(&translated[0]), 1);
    }

    #[test]
    fn translate_op_struct_field_fat_dyn_parts_are_getattr_then_word() {
        // `Holder.slot: &dyn Trait` stays `getattr(holder, "slot")`
        // then `getitem` of the data / metadata word
        // (`rclass.py` `InstanceRepr.getfield`; `rtuple.py` `rtype_getitem`).
        let registry = call_registry_with_struct_field("Holder", "slot", "&dyn Trait");
        let field = |part: crate::model::VecFieldPart| {
            crate::model::FieldDescriptor::new("slot", Some("Holder".into())).with_vec_part(part)
        };
        let data = translate_field_read(
            field(crate::model::VecFieldPart::FatData),
            ValueType::Ref(None),
            &registry,
        );
        let meta = translate_field_read(
            field(crate::model::VecFieldPart::FatMeta),
            ValueType::Int,
            &registry,
        );
        for (translated, metadata) in [(&data, false), (&meta, true)] {
            let names: Vec<&str> = translated.iter().map(|op| op.opname.as_str()).collect();
            assert_eq!(
                names,
                vec!["getattr", "getitem"],
                "struct field then fat word, metadata={metadata}: {translated:?}"
            );
            assert_eq!(getattr_attr_bytes(&translated[0]), Some(b"slot".as_slice()));
            assert_eq!(getitem_index(&translated[1]), fat_dyn_word_index(metadata));
        }
    }

    #[test]
    fn translate_op_raw_dyn_ptr_field_fat_parts_are_getattr_then_word() {
        // A raw `*const dyn Trait` field is the same two-word pair as
        // `&dyn Trait` (`llannotation.py` `lltype_to_annotation`;
        // `rptr.py` `PtrRepr.rtype_getattr`). FatData / FatMeta take
        // `getattr` then `getitem` of that pair.
        let registry = call_registry_with_struct_field("Holder", "slot", "*const dyn Trait");
        let field = |part: crate::model::VecFieldPart| {
            crate::model::FieldDescriptor::new("slot", Some("Holder".into())).with_vec_part(part)
        };
        assert!(
            field_spelling_is_dyn_fat(&registry, &field(crate::model::VecFieldPart::FatData)),
            "raw dyn field is a fat-dyn field value"
        );
        let data = translate_field_read(
            field(crate::model::VecFieldPart::FatData),
            ValueType::Ref(None),
            &registry,
        );
        let meta = translate_field_read(
            field(crate::model::VecFieldPart::FatMeta),
            ValueType::Int,
            &registry,
        );
        for (translated, metadata) in [(&data, false), (&meta, true)] {
            let names: Vec<&str> = translated.iter().map(|op| op.opname.as_str()).collect();
            assert_eq!(
                names,
                vec!["getattr", "getitem"],
                "raw dyn field then fat word, metadata={metadata}: {translated:?}"
            );
            assert_eq!(getattr_attr_bytes(&translated[0]), Some(b"slot".as_slice()));
            assert_eq!(getitem_index(&translated[1]), fat_dyn_word_index(metadata));
        }
    }

    fn getattr_attr_bytes(op: &crate::flowspace::model::SpaceOperation) -> Option<&[u8]> {
        if op.opname != "getattr" {
            return None;
        }
        match op.args.get(1) {
            Some(Hlvalue::Constant(c)) => match &c.value {
                ConstValue::ByteStr(bytes) => Some(bytes.as_slice()),
                _ => None,
            },
            _ => None,
        }
    }

    /// A `{vtable}` `method_x` FieldRead that only feeds a family-keyed
    /// `IndirectCall.funcptr` is dead at the annotator: `unaryop.py`
    /// `SomeInstance.getattr` never sees the slot. The IndirectCall arm
    /// already drops `funcptr` and emits `getattr(receiver, "x")`.
    #[test]
    fn function_graph_to_flowspace_drops_vtable_method_fieldread_used_only_as_family_keyed_funcptr()
    {
        let mut graph = LegacyGraph::new("vtable_method_fieldread_funcptr_only");
        let vars = mint_vars(&mut graph, 5);
        let receiver = vars[1].clone();
        let vtable_word = vars[2].clone();
        let method_ptr = vars[3].clone();
        let call_result = vars[4].clone();
        let startblock = Block {
            id: graph.startblock,
            inputargs: block_inputargs(&vars, &[1, 2]),
            operations: vec![
                SpaceOperation {
                    result: Some(method_ptr.clone()),
                    kind: OpKind::FieldRead {
                        base: vtable_word,
                        field: crate::model::FieldDescriptor::new(
                            "method_x",
                            Some("Handler::{vtable}".into()),
                        ),
                        ty: ValueType::Int,
                        pure: false,
                    },
                },
                SpaceOperation {
                    result: Some(call_result.clone()),
                    kind: OpKind::IndirectCall {
                        funcptr: method_ptr,
                        args: vec![receiver],
                        graphs: None,
                        family_key: Some(crate::model::IndirectFamilyKey::dyn_trait(
                            "Handler", "x",
                        )),
                        result_ty: ValueType::Int,
                    },
                },
            ],
            exitswitch: None,
            exits: vec![link_to_returnblock(
                vec![LinkArg::Value(call_result.clone())],
                graph.returnblock,
            )],
            framestate: None,
            dead: false,
        };
        let returnblock = Block {
            id: graph.returnblock,
            inputargs: vec![call_result],
            operations: vec![],
            exitswitch: None,
            exits: vec![],
            framestate: None,
            dead: false,
        };
        graph.blocks = vec![startblock, returnblock];

        let output = function_graph_to_flowspace(&graph, &empty_call_registry())
            .expect("family-keyed dyn dispatch must adapt");
        let ops = flow_ops(&output);
        assert!(
            !ops.iter()
                .any(|op| getattr_attr_bytes(op) == Some(b"method_x")),
            "vtable slot FieldRead must not reach the annotator as getattr(method_x): {ops:?}"
        );
        let getattr = ops
            .iter()
            .find(|op| op.opname == "getattr")
            .expect("dyn dispatch getattr(receiver, \"x\")");
        assert_eq!(getattr_attr_bytes(getattr), Some(&b"x"[..]));
        let graph = output.graph.borrow();
        let start = graph.startblock.borrow();
        assert_eq!(
            getattr.args[0], start.inputargs[0],
            "getattr receiver must be the IndirectCall args[0] instance"
        );
        let names: Vec<&str> = ops.iter().map(|op| op.opname.as_str()).collect();
        assert_eq!(names, vec!["getattr", "simple_call"]);
    }

    /// The same vtable-slot FieldRead stays translated when its result
    /// also leaves the block as a `Link.arg`.
    #[test]
    fn function_graph_to_flowspace_keeps_vtable_method_fieldread_used_as_link_arg() {
        let mut graph = LegacyGraph::new("vtable_method_fieldread_link_arg");
        let vars = mint_vars(&mut graph, 5);
        let receiver = vars[1].clone();
        let vtable_word = vars[2].clone();
        let method_ptr = vars[3].clone();
        let call_result = vars[4].clone();
        let startblock = Block {
            id: graph.startblock,
            inputargs: block_inputargs(&vars, &[1, 2]),
            operations: vec![
                SpaceOperation {
                    result: Some(method_ptr.clone()),
                    kind: OpKind::FieldRead {
                        base: vtable_word,
                        field: crate::model::FieldDescriptor::new(
                            "method_x",
                            Some("Handler::{vtable}".into()),
                        ),
                        ty: ValueType::Int,
                        pure: false,
                    },
                },
                SpaceOperation {
                    result: Some(call_result),
                    kind: OpKind::IndirectCall {
                        funcptr: method_ptr.clone(),
                        args: vec![receiver],
                        graphs: None,
                        family_key: Some(crate::model::IndirectFamilyKey::dyn_trait(
                            "Handler", "x",
                        )),
                        result_ty: ValueType::Int,
                    },
                },
            ],
            exitswitch: None,
            exits: vec![link_to_returnblock(
                vec![LinkArg::Value(method_ptr.clone())],
                graph.returnblock,
            )],
            framestate: None,
            dead: false,
        };
        let returnblock = Block {
            id: graph.returnblock,
            inputargs: vec![method_ptr],
            operations: vec![],
            exitswitch: None,
            exits: vec![],
            framestate: None,
            dead: false,
        };
        graph.blocks = vec![startblock, returnblock];

        let output = function_graph_to_flowspace(&graph, &empty_call_registry())
            .expect("link-arg use keeps the FieldRead translation");
        let ops = flow_ops(&output);
        assert!(
            ops.iter()
                .any(|op| getattr_attr_bytes(op) == Some(b"method_x")),
            "FieldRead used as a link arg must still lower to getattr(method_x): {ops:?}"
        );
    }

    #[test]
    fn translate_op_field_read_lowers_to_getattr() {
        // FieldRead → flowspace `getattr(base, ConstValue::ByteStr(name))`
        // mirroring `flowspace/operation.py GetAttr.opname = 'getattr'`.
        // The rtyper later dispatches via `rtype_getattr` based on the
        // base operand's resolved repr (InstanceRepr / etc.).
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let base_var = Hlvalue::Variable(Variable::new());
        let result_var = Hlvalue::Variable(Variable::new());
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 11); // vars[0..11]
        value_map.insert(vars[1].clone(), base_var.clone());
        value_map.insert(vars[2].clone(), result_var.clone());

        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::FieldRead {
                base: vars[1].clone(),
                field: crate::model::FieldDescriptor::new("f", Some("Owner".into())),
                ty: ValueType::Int,
                pure: false,
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("FieldRead arm must lower");
        assert_eq!(translated.len(), 1);
        let lowered = &translated[0];
        assert_eq!(lowered.opname, "getattr");
        assert_eq!(lowered.args.len(), 2);
        let Hlvalue::Constant(ref name_const) = lowered.args[1] else {
            panic!("FieldRead lowering must pass field name as Hlvalue::Constant");
        };
        assert!(matches!(
            name_const.value,
            ConstValue::ByteStr(ref bytes) if bytes == b"f"
        ));
    }

    #[test]
    fn translate_op_enum_payload_field_narrows_before_getattr() {
        let owner = "core::option::Option<i64>::Some";
        let bk = Rc::new(Bookkeeper::new());
        let mut fields = crate::front::StructFieldRegistry::default();
        // The variant row is what `enum_payload_getattr_ops` matches
        // exactly. The discriminant-only base is what decides the cast:
        // `is_enum_base` after `strip_generic_args`.
        fields.fields.insert(
            "core::option::Option".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        fields.fields.insert(
            owner.to_string(),
            vec![("__pos_0".to_string(), "i64".to_string())],
        );
        bk.set_struct_fields(Rc::new(fields));
        let registry = CallRegistry::new(bk);

        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 4);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::FieldRead {
                base: vars[1].clone(),
                field: crate::model::FieldDescriptor::new("__pos_0", Some(owner.into())),
                ty: ValueType::Int,
                pure: true,
            },
        };
        let translated =
            translate_op(&op, &value_map, &registry).expect("payload field must narrow");
        assert_eq!(
            translated
                .iter()
                .map(|op| op.opname.as_str())
                .collect::<Vec<_>>(),
            vec!["simple_call", "getattr"]
        );
        let Hlvalue::Constant(ref root) = translated[0].args[2] else {
            panic!("cast root");
        };
        assert!(matches!(
            root.value,
            ConstValue::ByteStr(ref bytes) if bytes == owner.as_bytes()
        ));
        let Hlvalue::Variable(ref narrowed) = translated[0].result else {
            panic!("narrowed receiver");
        };
        let Hlvalue::Variable(ref getattr_base) = translated[1].args[0] else {
            panic!("getattr base");
        };
        assert_eq!(narrowed.id(), getattr_base.id());

        // No registered row: the same owner stays a single getattr.
        let bare = CallRegistry::new(Rc::new(Bookkeeper::new()));
        let translated = translate_op(&op, &value_map, &bare).expect("unregistered payload");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "getattr");
    }

    #[test]
    fn translate_op_unregistered_niche_option_payload_is_identity() {
        let owner = "option::Option<&rawopt::RawCell>::Some";
        let bk = Rc::new(Bookkeeper::new());
        let mut fields = crate::front::StructFieldRegistry::default();
        fields.fields.insert(
            "option::Option".to_string(),
            vec![("__discriminant".to_string(), "u8".to_string())],
        );
        bk.set_struct_fields(Rc::new(fields));
        let registry = CallRegistry::new(bk);

        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 4);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::FieldRead {
                base: vars[1].clone(),
                field: crate::model::FieldDescriptor::new("__pos_0", Some(owner.into())),
                ty: ValueType::Int,
                pure: true,
            },
        };
        let translated =
            translate_op(&op, &value_map, &registry).expect("niche payload is identity");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "same_as");
        assert_eq!(translated[0].args.len(), 1);

        let unsuffixed = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::FieldRead {
                base: vars[1].clone(),
                field: crate::model::FieldDescriptor::new("__pos_0", Some("option::Option".into())),
                ty: ValueType::Int,
                pure: true,
            },
        };
        let translated = translate_op(&unsuffixed, &value_map, &registry)
            .expect("unsuffixed enum-base payload is identity");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "same_as");

        let result_bk = Rc::new(Bookkeeper::new());
        let mut result_fields = crate::front::StructFieldRegistry::default();
        result_fields.fields.insert(
            "result::Result".to_string(),
            vec![("__discriminant".to_string(), "u8".to_string())],
        );
        result_bk.set_struct_fields(Rc::new(result_fields));
        let result_registry = CallRegistry::new(result_bk);
        let result_op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::FieldRead {
                base: vars[1].clone(),
                field: crate::model::FieldDescriptor::new(
                    "__pos_0",
                    Some("result::Result<(), i64>::Ok".into()),
                ),
                ty: ValueType::Int,
                pure: true,
            },
        };
        let translated = translate_op(&result_op, &value_map, &result_registry)
            .expect("unregistered Result payload is not identity");
        assert_ne!(
            translated[0].opname, "same_as",
            "Result Ok payload must not alias the receiver"
        );
    }

    #[test]
    fn translate_op_enum_discriminant_field_narrows_before_getattr() {
        for owner in [
            "core::option::Option<usize>",
            "core::result::Result<(),PyError>",
        ] {
            let template = majit_ir::descr::strip_generic_args(owner);
            let bk = Rc::new(Bookkeeper::new());
            let mut fields = crate::front::StructFieldRegistry::default();
            fields.fields.insert(
                template.to_string(),
                vec![("__discriminant".to_string(), "i64".to_string())],
            );
            bk.set_struct_fields(Rc::new(fields));
            let registry = CallRegistry::new(bk);

            let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
            let mut graph = LegacyGraph::new("translate_op_fixture");
            let vars = mint_vars(&mut graph, 4);
            value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
            value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
            let op = SpaceOperation {
                result: Some(vars[2].clone()),
                kind: OpKind::FieldRead {
                    base: vars[1].clone(),
                    field: crate::model::FieldDescriptor::new(
                        "__discriminant",
                        Some(owner.to_string()),
                    ),
                    ty: ValueType::Int,
                    pure: true,
                },
            };
            let translated =
                translate_op(&op, &value_map, &registry).expect("discriminant field must narrow");
            assert_eq!(
                translated
                    .iter()
                    .map(|op| op.opname.as_str())
                    .collect::<Vec<_>>(),
                vec!["simple_call", "getattr"],
                "{owner}"
            );
            let Hlvalue::Constant(ref root) = translated[0].args[2] else {
                panic!("{owner}: cast root");
            };
            assert!(
                matches!(
                    root.value,
                    ConstValue::ByteStr(ref bytes) if bytes == owner.as_bytes()
                ),
                "{owner}: recast owner"
            );
        }

        let bare = CallRegistry::new(Rc::new(Bookkeeper::new()));
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 4);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::FieldRead {
                base: vars[1].clone(),
                field: crate::model::FieldDescriptor::new(
                    "__discriminant",
                    Some("core::result::Result<(),PyError>".into()),
                ),
                ty: ValueType::Int,
                pure: true,
            },
        };
        let translated = translate_op(&op, &value_map, &bare).expect("unregistered discriminant");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "getattr");
    }

    #[test]
    fn translate_op_bytes_data_str_field_casts_to_string() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 4);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::FieldRead {
                base: vars[1].clone(),
                field: crate::model::FieldDescriptor::new("data", Some("W_BytesObject".into())),
                ty: ValueType::Str,
                pure: false,
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("Str FieldRead must recast");
        assert_eq!(
            translated
                .iter()
                .map(|op| op.opname.as_str())
                .collect::<Vec<_>>(),
            vec!["getattr", "simple_call"]
        );
        let Hlvalue::Constant(ref root) = translated[1].args[2] else {
            panic!("string root");
        };
        assert!(matches!(
            root.value,
            ConstValue::ByteStr(ref bytes) if bytes == b"Utf8Str"
        ));
    }

    #[test]
    fn translate_op_closure_pos_field_stays_getattr() {
        // `<Impl>` is not a type-argument instantiation. A registered
        // `__pos_0` on the closure must stay `getattr`; interning it as a
        // variant of `bufferview::<Impl>::stride0` freezes the closure.
        let owner = "bufferview::<Impl>::stride0::closure#1";
        let bk = Rc::new(Bookkeeper::new());
        let mut fields = crate::front::StructFieldRegistry::default();
        fields.fields.insert(
            owner.to_string(),
            vec![("__pos_0".to_string(), "i64".to_string())],
        );
        bk.set_struct_fields(Rc::new(fields));
        let registry = CallRegistry::new(bk);

        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 4);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::FieldRead {
                base: vars[1].clone(),
                field: crate::model::FieldDescriptor::new("__pos_0", Some(owner.into())),
                ty: ValueType::Int,
                pure: true,
            },
        };
        let translated =
            translate_op(&op, &value_map, &registry).expect("closure payload stays getattr");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "getattr");
    }

    #[test]
    fn translate_op_inline_vec_len_lowers_to_ll_length() {
        // `self.entries.len()` retargets the field read in place
        // (`retarget_vec_operand`). The result must be `len` of that
        // list — `ListRepr.rtype_len` / `ll_length` → Signed — not
        // `getattr` of the Vec field (the list pointer, GcRef).
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let base_var = Hlvalue::Variable(Variable::new());
        let result_var = Hlvalue::Variable(Variable::new());
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 11);
        value_map.insert(vars[1].clone(), base_var);
        value_map.insert(vars[2].clone(), result_var.clone());
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::FieldRead {
                base: vars[1].clone(),
                field: crate::model::FieldDescriptor::new("entries", Some("RDict".into()))
                    .with_inline_vec(true)
                    .with_vec_part(crate::model::VecFieldPart::Len),
                ty: ValueType::Int,
                pure: false,
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("inline Vec length field read must lower");
        assert_eq!(translated.len(), 2);
        assert_eq!(translated[0].opname, "getattr");
        assert_eq!(translated[1].opname, "len");
        let Hlvalue::Variable(ref list) = translated[0].result else {
            panic!("getattr result must be the list");
        };
        let Hlvalue::Variable(ref len_arg) = translated[1].args[0] else {
            panic!("len receiver must be the list");
        };
        assert_eq!(list.id(), len_arg.id());
        let Hlvalue::Variable(ref len_res) = translated[1].result else {
            panic!("len result must be a Variable");
        };
        let Hlvalue::Variable(ref expect) = result_var else {
            panic!("fixture result must be a Variable");
        };
        assert_eq!(len_res.id(), expect.id());
    }

    #[test]
    fn translate_op_str_length_read_lowers_to_len() {
        // `LLHelpers.ll_strlen`: the length word of an rstr `STR` is `len(s)`.
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 3);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        for owner in [
            "unicodeobject::Utf8Str",
            "unicodeobject::UnicodeValueStorage",
            "lowlevel_string::LowlevelStringHeader",
            "bytesobject::BytesBlock",
        ] {
            let op = SpaceOperation {
                result: Some(vars[2].clone()),
                kind: OpKind::FieldRead {
                    base: vars[1].clone(),
                    field: crate::model::FieldDescriptor::new("length", Some(owner.into())),
                    ty: ValueType::Int,
                    pure: false,
                },
            };
            let translated = translate_op(&op, &value_map, &empty_call_registry())
                .unwrap_or_else(|_| panic!("{owner} length must lower"));
            assert_eq!(translated.len(), 1, "{owner}");
            assert_eq!(translated[0].opname, "len", "{owner}");
            assert_eq!(translated[0].args.len(), 1, "{owner}");
        }
        let lookalike = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::FieldRead {
                base: vars[1].clone(),
                field: crate::model::FieldDescriptor::new("length", Some("other::Utf8Str".into())),
                ty: ValueType::Int,
                pure: false,
            },
        };
        let translated = translate_op(&lookalike, &value_map, &empty_call_registry())
            .expect("unrelated Utf8Str length still lowers");
        assert_eq!(
            translated[0].opname, "getattr",
            "an unrelated Utf8Str owner is not ll_strlen"
        );
    }

    #[test]
    fn translate_op_field_write_lowers_to_setattr() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 11); // vars[0..11]
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: None,
            kind: OpKind::FieldWrite {
                base: vars[1].clone(),
                field: crate::model::FieldDescriptor::new("g", Some("Owner".into())),
                value: crate::model::LinkArg::Value(vars[2].clone()),
                ty: ValueType::Int,
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("FieldWrite arm must lower");
        assert_eq!(translated.len(), 1);
        let lowered = &translated[0];
        assert_eq!(lowered.opname, "setattr");
        assert_eq!(lowered.args.len(), 3);
        let Hlvalue::Constant(ref name_const) = lowered.args[1] else {
            panic!("FieldWrite lowering must pass field name as Hlvalue::Constant");
        };
        assert!(matches!(
            name_const.value,
            ConstValue::ByteStr(ref bytes) if bytes == b"g"
        ));
    }

    #[test]
    fn translate_op_signed_field_write_intmasks_unsigned_zero() {
        // Charon `ConstUInt` 0 into `isize` (`rarithmetic.intmask`;
        // `W_ListObject.allocated` / `rlist.py` `ll_newlist`).
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 4);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(
            vars[2].clone(),
            Hlvalue::Constant(Constant::with_concretetype(
                ConstValue::UInt(0),
                LowLevelType::Unsigned,
            )),
        );
        let op = SpaceOperation {
            result: None,
            kind: OpKind::FieldWrite {
                base: vars[1].clone(),
                field: crate::model::FieldDescriptor::new("allocated", Some("W_ListObject".into())),
                value: crate::model::LinkArg::Value(vars[2].clone()),
                ty: ValueType::Ref(None),
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("signed field store must intmask");
        let Hlvalue::Constant(ref stored) = translated[0].args[2] else {
            panic!("stored value");
        };
        assert!(matches!(stored.value, ConstValue::Int(0)));
        assert_eq!(stored.concretetype.as_ref(), Some(&LowLevelType::Signed));
    }

    #[test]
    fn translate_op_signed_field_write_intmasks_untyped_zero() {
        // Charon may leave `concretetype` unset until a later stamp.
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 4);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(
            vars[2].clone(),
            Hlvalue::Constant(Constant::new(ConstValue::Int(0))),
        );
        let op = SpaceOperation {
            result: None,
            kind: OpKind::FieldWrite {
                base: vars[1].clone(),
                field: crate::model::FieldDescriptor::new("allocated", Some("W_ListObject".into())),
                value: crate::model::LinkArg::Value(vars[2].clone()),
                ty: ValueType::Ref(None),
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("untyped allocated store must intmask");
        let Hlvalue::Constant(ref stored) = translated[0].args[2] else {
            panic!("stored value");
        };
        assert!(matches!(stored.value, ConstValue::Int(0)));
        assert_eq!(stored.concretetype.as_ref(), Some(&LowLevelType::Signed));
    }

    #[test]
    fn translate_op_array_read_lowers_to_getitem() {
        // ArrayRead → flowspace `getitem(base, index)` mirroring
        // `flowspace/operation.py: GetItem.opname = 'getitem'`. RTyper's
        // `rtype_getitem` dispatches via the receiver's resolved repr
        // (ListRepr / TupleRepr / FixedSizeArrayRepr) and lowers to
        // `getarrayitem_gc_*`.
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 11); // vars[0..11]
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[3].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[3].clone()),
            kind: OpKind::ArrayRead {
                base: vars[1].clone(),
                index: vars[2].clone(),
                item_ty: ValueType::Int,
                array_type_id: None,
                array: None,
                nolength: false,
                gckind: crate::model::ArrayGcKind::Gc,
                pure: false,
                taken_by_address: false,
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("ArrayRead arm must lower");
        assert_eq!(translated.len(), 1);
        let lowered = &translated[0];
        assert_eq!(lowered.opname, "getitem");
        assert_eq!(lowered.args.len(), 2);
    }

    #[test]
    fn translate_op_array_len_lowers_to_len() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 4);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::ArrayLen {
                base: vars[1].clone(),
                array_type_id: Some("[PyObjectRef]".to_string()),
                array: None,
                nolength: false,
                gckind: crate::model::ArrayGcKind::Gc,
            },
        };
        let translated =
            translate_op(&op, &value_map, &empty_call_registry()).expect("ArrayLen arm must lower");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "len");
        assert_eq!(translated[0].args.len(), 1);
        assert!(!op_canraise(&op.kind));
    }

    #[test]
    fn translate_op_strlen_lowers_to_len() {
        // `front::mir` rewrites `Rvalue::Len` / `<[u8]>::len` on a string
        // byte-view to `Call(["__strlen"])`.  Real-site receivers are the
        // Wtf8/`Str` dest (`SomeString` / `StringRepr`), so this is the
        // rtyper `len` op — `StringRepr.rtype_len` → `ll_strlen`.
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 3);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::FunctionPath {
                    segments: vec!["__strlen".into()],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![vars[1].clone()]),
                result_ty: ValueType::Int,
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("__strlen is a len spelling");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "len");
        assert_eq!(translated[0].args.len(), 1);
        assert!(!op_canraise(&op.kind));
    }

    #[test]
    fn translate_op_array_write_lowers_to_setitem() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 11); // vars[0..11]
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[3].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: None,
            kind: OpKind::ArrayWrite {
                base: vars[1].clone(),
                index: vars[2].clone(),
                value: crate::model::LinkArg::Value(vars[3].clone()),
                item_ty: ValueType::Int,
                array_type_id: None,
                array: None,
                nolength: false,
                gckind: crate::model::ArrayGcKind::Gc,
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("ArrayWrite arm must lower");
        assert_eq!(translated.len(), 1);
        let lowered = &translated[0];
        assert_eq!(lowered.opname, "setitem");
        assert_eq!(lowered.args.len(), 3);
    }

    #[test]
    fn translate_op_interior_field_read_unfolds_to_getitem_getattr_chain() {
        // InteriorFieldRead → `getitem(base, index)` chained into
        // `getattr(elem, field_name)`, mirroring `effectinfo.py add_interiorfield`'s
        // implicit `readarray + readinteriorfield` effects. Two flowspace
        // ops surface from one legacy op; the rtyper sees the chain.
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 11); // vars[0..11]
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[3].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[3].clone()),
            kind: OpKind::InteriorFieldRead {
                base: vars[1].clone(),
                index: vars[2].clone(),
                field: crate::model::FieldDescriptor::new("x", Some("Point".into())),
                item_ty: ValueType::Int,
                array_type_id: None,
                array: None,
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("InteriorFieldRead arm must lower");
        assert_eq!(translated.len(), 2);
        assert_eq!(translated[0].opname, "getitem");
        assert_eq!(translated[0].args.len(), 2);
        assert_eq!(translated[1].opname, "getattr");
        assert_eq!(translated[1].args.len(), 2);
        // The second op's first arg must be the element variable
        // produced by the first op.
        let Hlvalue::Variable(ref elem_v1) = translated[0].result else {
            panic!("getitem result must be a Variable");
        };
        let Hlvalue::Variable(ref elem_v2) = translated[1].args[0] else {
            panic!("getattr base arg must be the chained element Variable");
        };
        assert_eq!(
            elem_v1.id(),
            elem_v2.id(),
            "elem Variable identity must thread"
        );
    }

    /// FieldRead of `RDict<K, V>.entries` recasts onto that root so
    /// `getrepr` builds `OrderedDictRepr` (`rordereddict.py`
    /// `get_ll_dict`) and the typed base is `Ptr(DICTENTRYARRAY)`, equal
    /// to the front stamp.
    #[test]
    fn entries_interior_base_keeps_ordered_dict_repr_entryarray() {
        use crate::annotator::annrpython::RPythonAnnotator;
        use crate::annotator::dictdef::DictDef;
        use crate::annotator::model::{SomeInteger, SomeString, SomeValue};
        use crate::flowspace::model::{ConstValue, HOST_ENV};
        use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, Ptr, PtrTarget};
        use crate::translator::rtyper::lltypesystem::rordereddict::OrderedDictRepr;
        use crate::translator::rtyper::rint::signed_repr;
        use crate::translator::rtyper::rstr::string_repr;
        use crate::translator::rtyper::rtyper::RPythonTyper;
        use std::sync::Arc;

        let ann = Rc::new(RPythonAnnotator::new(None, None, None, false));
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper.initialize_exceptiondata().expect("rtyper init");
        let signed_dict = DictDef::new(
            None,
            SomeValue::Integer(SomeInteger::default()),
            SomeValue::String(SomeString::new(false, false)),
            false,
            false,
            false,
        );
        let str_dict = DictDef::new(
            None,
            SomeValue::String(SomeString::new(false, false)),
            SomeValue::String(SomeString::new(false, false)),
            false,
            false,
            false,
        );
        let r_signed = OrderedDictRepr::new(
            rtyper.clone(),
            signed_repr() as Arc<dyn crate::translator::rtyper::rmodel::Repr>,
            string_repr() as Arc<dyn crate::translator::rtyper::rmodel::Repr>,
            signed_dict,
            None,
            false,
            false,
        )
        .expect("signed-key OrderedDictRepr");
        let r_str = OrderedDictRepr::new(
            rtyper,
            string_repr() as Arc<dyn crate::translator::rtyper::rmodel::Repr>,
            string_repr() as Arc<dyn crate::translator::rtyper::rmodel::Repr>,
            str_dict,
            None,
            false,
            false,
        )
        .expect("string-key OrderedDictRepr");
        assert_ne!(
            r_signed.DICTKEY, r_str.DICTKEY,
            "key layouts differ so DICTENTRYARRAY differs (get_ll_dict)"
        );
        assert_ne!(r_signed.DICTENTRYARRAY, r_str.DICTENTRYARRAY);

        let owner = "RDict<ObjectKey, PyObjectRef>";
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("entries_interior_base");
        let vars = mint_vars(&mut graph, 6);
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[3].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[4].clone(), Hlvalue::Variable(Variable::new()));
        let field_read = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::FieldRead {
                base: vars[1].clone(),
                field: crate::model::FieldDescriptor::new("entries", Some(owner.into())),
                ty: ValueType::Ref(None),
                pure: false,
            },
        };
        let translated = translate_op(&field_read, &value_map, &empty_call_registry())
            .expect("entries FieldRead must CAST then getattr");
        assert_eq!(
            translated
                .iter()
                .map(|op| op.opname.as_str())
                .collect::<Vec<_>>(),
            vec!["simple_call", "getattr"]
        );
        let cast = HOST_ENV
            .lookup_builtin(crate::runtime_names::shims::CAST_INSTANCE)
            .expect("CAST_INSTANCE");
        let Hlvalue::Constant(ref callee) = translated[0].args[0] else {
            panic!("cast callee");
        };
        assert!(
            matches!(&callee.value, ConstValue::HostObject(h) if h == &cast),
            "entries FieldRead recasts via __cast_instance_intrinsic"
        );
        let Hlvalue::Constant(ref root) = translated[0].args[2] else {
            panic!("cast root");
        };
        assert!(
            matches!(&root.value, ConstValue::ByteStr(b) if b == owner.as_bytes()),
            "cast root is the RDict instantiation, got {:?}",
            root.value
        );
        let Hlvalue::Constant(ref attr) = translated[1].args[1] else {
            panic!("getattr name");
        };
        assert!(matches!(&attr.value, ConstValue::ByteStr(b) if b == b"entries"));

        let interior = SpaceOperation {
            result: Some(vars[3].clone()),
            kind: OpKind::InteriorFieldRead {
                base: vars[2].clone(),
                index: vars[4].clone(),
                field: crate::model::FieldDescriptor::new("f_valid", Some("odictentry".into())),
                item_ty: ValueType::Int,
                array_type_id: None,
                array: None,
            },
        };
        let unfolded = translate_op(&interior, &value_map, &empty_call_registry())
            .expect("InteriorFieldRead unfolds");
        assert_eq!(
            unfolded
                .iter()
                .map(|op| op.opname.as_str())
                .collect::<Vec<_>>(),
            vec!["getitem", "getattr"]
        );

        let expected = LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Array(r_signed.DICTENTRYARRAY.clone()),
        }));
        vars[2].set_concretetype(Some(expected.clone()));
        assert_eq!(
            vars[2].concretetype().as_ref(),
            Some(&expected),
            "front stamp is Ptr(DICTENTRYARRAY) from OrderedDictRepr"
        );
        assert!(
            !matches!(
                vars[2].concretetype().as_ref(),
                Some(LowLevelType::Ptr(ptr))
                    if matches!(&ptr.TO, PtrTarget::Array(arr)
                        if matches!(&arr.OF, LowLevelType::Struct(s) if s._name == "GcEntries"
                            || s._name.starts_with("GcEntries<??")))
            ),
            "front stamp must not be the unsuffixed GcEntries template"
        );
    }

    #[test]
    fn op_canraise_covers_getitem_bearing_and_inplace_binops() {
        // `InteriorField*` unfolds to a getitem (raising) + getattr/setattr,
        // so as a `?` tail it carries the getitem's `[IndexError, KeyError,
        // Exception]` (operation.py:727-730).
        let interior = OpKind::InteriorFieldRead {
            base: Variable::new(),
            index: Variable::new(),
            field: crate::model::FieldDescriptor::new("x", Some("Point".into())),
            item_ty: ValueType::Int,
            array_type_id: None,
            array: None,
        };
        assert!(
            op_canraise(&interior),
            "InteriorFieldRead carries the unfolded getitem's canraise"
        );

        // Compound-assign names reach `op_canraise` BEFORE
        // `normalize_binop_name` maps them to `inplace_*`.
        // `inplace_div`/`inplace_add`/`inplace_lshift` carry
        // ZeroDivisionError/OverflowError/ValueError; `inplace_and` and
        // plain `add` are `[]` (operation.py:751-756).
        let binop = |name: &str| OpKind::BinOp {
            op: name.to_string(),
            lhs: Variable::new(),
            rhs: Variable::new(),
            result_ty: ValueType::Int,
        };
        assert!(op_canraise(&binop("div_assign")));
        assert!(op_canraise(&binop("add_assign")));
        assert!(op_canraise(&binop("lshift_assign")));
        assert!(op_canraise(&binop("div")));
        assert!(!op_canraise(&binop("bitand_assign")));
        assert!(!op_canraise(&binop("add")));

        // `core::*` method bridges that `translate_op` lowers to pure
        // flowspace ops must classify as non-raising, so a `?` tail does
        // not install an unreachable exception edge.  Drift here is what
        // `nonraising_core_bridge_opname` exists to prevent.
        let core_call = |segs: &[&str], argc: usize| OpKind::Call {
            target: crate::model::CallTarget::FunctionPath {
                segments: segs.iter().map(|s| s.to_string()).collect(),
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: crate::model::call_args((0..argc).map(|_| Variable::new())),
            result_ty: ValueType::Int,
        };
        assert!(!op_canraise(&core_call(
            &["core", "cmp", "PartialEq", "eq"],
            2
        )));
        assert!(!op_canraise(&core_call(
            &["core", "cmp", "PartialOrd", "lt"],
            2
        )));
        assert!(!op_canraise(&core_call(&["core", "slice", "len"], 1)));
        assert!(!op_canraise(&core_call(&["core", "slice", "iter"], 1)));
        assert!(!op_canraise(&core_call(
            &["core", "num", "wrapping_mul"],
            2
        )));
        // `min`/`max` lower to a raising `simple_call`, and a wrong arg
        // count falls through to the general raising `Call` arm.
        assert!(op_canraise(&core_call(&["core", "cmp", "min"], 2)));
        assert!(op_canraise(&core_call(&["core", "cmp", "max"], 2)));
        assert!(op_canraise(&core_call(&["core", "slice", "len"], 2)));
    }

    #[test]
    fn translate_op_interior_field_write_unfolds_to_getitem_setattr_chain() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 11); // vars[0..11]
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[3].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: None,
            kind: OpKind::InteriorFieldWrite {
                base: vars[1].clone(),
                index: vars[2].clone(),
                field: crate::model::FieldDescriptor::new("y", Some("Point".into())),
                value: crate::model::LinkArg::Value(vars[3].clone()),
                item_ty: ValueType::Int,
                array_type_id: None,
                array: None,
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("InteriorFieldWrite arm must lower");
        assert_eq!(translated.len(), 2);
        assert_eq!(translated[0].opname, "getitem");
        assert_eq!(translated[1].opname, "setattr");
        assert_eq!(translated[1].args.len(), 3);
    }

    #[test]
    fn translate_op_interior_ptr_expose_emits_interior_ptr_expose() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 3);
        value_map.insert(vars[0].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[1].clone()),
            kind: OpKind::InteriorPtrExpose {
                base: vars[0].clone(),
                field: crate::model::FieldDescriptor::new("value", Some("Entry".into())),
                ty: ValueType::Ref(None),
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("InteriorPtrExpose arm must lower");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "interior_ptr_expose");
        assert_eq!(translated[0].args.len(), 2);
    }

    #[test]
    fn translate_op_store_through_ptr_emits_store_through_ptr() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 2);
        value_map.insert(vars[0].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: None,
            kind: OpKind::StoreThroughPtr {
                ptr: vars[0].clone(),
                value: vars[1].clone(),
                raw: None,
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("StoreThroughPtr arm must lower");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "store_through_ptr");
        assert_eq!(translated[0].args.len(), 2);
    }

    #[test]
    fn translate_op_gc_load_through_ptr_has_one_arg() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 2);
        value_map.insert(vars[0].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[1].clone()),
            kind: OpKind::LoadThroughPtr {
                ptr: vars[0].clone(),
                raw: None,
            },
        };
        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("LoadThroughPtr arm must lower");
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].opname, "load_through_ptr");
        assert_eq!(translated[0].args.len(), 1);
    }

    #[test]
    fn translate_op_undefined_operand_surfaces_invariant_break() {
        // The lookup_operand helper is shared across every arm with
        // operands. Validate it surfaces a clear "adapter
        // invariant broken" message and embeds the enriched diagnostic
        // context (op variant + arg role).
        let value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_op_fixture");
        let vars = mint_vars(&mut graph, 101); // vars[0..101]
        let op = SpaceOperation {
            result: Some(vars[100].clone()),
            kind: OpKind::BinOp {
                op: "add".to_string(),
                lhs: vars[99].clone(),
                rhs: vars[0].clone(),
                result_ty: ValueType::Int,
            },
        };
        let err = lookup_operand(&value_map, &vars[99], &op, "lhs")
            .expect_err("undefined operand lookup must error");
        let msg = format!("{err}");
        assert!(
            msg.contains("undefined operand") && msg.contains("invariant"),
            "fail-loud message must explain the invariant, got: {msg}"
        );
        assert!(
            msg.contains("as lhs of BinOp") && msg.contains("result Some(Variable("),
            "verbose diagnostic must include arg role + op variant + result variable, got: {msg}"
        );
    }

    #[test]
    fn translate_unsigned_binop_carries_rust_type_through_r_uint() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("translate_unsigned_binop");
        let vars = mint_vars(&mut graph, 3);
        let lhs = Variable::new();
        let rhs = Variable::new();
        let result = Variable::new();
        value_map.insert(vars[0].clone(), Hlvalue::Variable(lhs));
        value_map.insert(vars[1].clone(), Hlvalue::Variable(rhs));
        value_map.insert(vars[2].clone(), Hlvalue::Variable(result.clone()));
        let op = SpaceOperation {
            result: Some(vars[2].clone()),
            kind: OpKind::BinOp {
                op: "sub".to_string(),
                lhs: vars[0].clone(),
                rhs: vars[1].clone(),
                result_ty: ValueType::Unsigned,
            },
        };

        let translated = translate_op(&op, &value_map, &empty_call_registry())
            .expect("unsigned BinOp must lower");
        assert_eq!(translated.len(), 2);
        assert_eq!(translated[0].opname, "sub");
        assert_eq!(translated[1].opname, "simple_call");
        let Hlvalue::Variable(ref scalar_result) = translated[0].result else {
            panic!("sub result must be a temporary Variable");
        };
        let Hlvalue::Variable(ref cast_arg) = translated[1].args[1] else {
            panic!("r_uint operand must be the sub result Variable");
        };
        assert_eq!(scalar_result.id(), cast_arg.id());
        let Hlvalue::Variable(ref cast_result) = translated[1].result else {
            panic!("r_uint result must be the model result Variable");
        };
        assert_eq!(cast_result.id(), result.id());
        let Hlvalue::Constant(callable) = &translated[1].args[0] else {
            panic!("r_uint callable must be a Constant");
        };
        let ConstValue::HostObject(host) = &callable.value else {
            panic!("r_uint callable must be a HostObject");
        };
        let expected = HOST_ENV
            .import_module("rpython.rlib.rarithmetic")
            .expect("HOST_ENV bootstrap must register rpython.rlib.rarithmetic")
            .module_get("r_uint")
            .expect("rarithmetic module must expose r_uint");
        assert_eq!(
            host, &expected,
            "callable must be the registered r_uint object"
        );
    }

    // ───── topology assembly ─────

    fn link_to_returnblock(args: Vec<LinkArg>, returnblock_id: BlockId) -> crate::model::Link {
        let mut link = crate::model::Link::new_mixed(args, returnblock_id, None);
        link.prevblock = None;
        link
    }

    fn legacy_minimal_identity_return_graph()
    -> (LegacyGraph, Vec<crate::flowspace::model::Variable>) {
        // Smallest valid legacy graph: one inputarg, returns it
        // directly. Must produce a flowspace::FunctionGraph
        // whose startblock has the single inputarg Variable,
        // exits→returnblock, and the returnblock's inputarg is the same
        // Variable identity (so RPythonTyper.getreturnvar resolves
        // correctly).
        //
        // RPython convention: returnblock canonically has one inputarg
        // (`flowspace/model.py`). True void returns use a
        // `SomeNone` / `Void`-typed argument; pyre's legacy graph
        // mirrors that by always emitting a single slot in the
        // returnblock's inputargs.
        let mut graph = LegacyGraph::new("identity_return");
        let vars = mint_vars(&mut graph, 2); // vars[0..2]
        let startblock = Block {
            id: graph.startblock,
            inputargs: block_inputargs(&vars, &[1]),
            operations: vec![],
            exitswitch: None,
            exits: vec![link_to_returnblock(
                vec![LinkArg::Value(vars[1].clone())],
                graph.returnblock,
            )],
            framestate: None,
            dead: false,
        };
        let returnblock = Block {
            id: graph.returnblock,
            inputargs: block_inputargs(&vars, &[1]),
            operations: vec![],
            exitswitch: None,
            exits: vec![],
            framestate: None,
            dead: false,
        };
        graph.blocks = vec![startblock, returnblock];
        (graph, vars)
    }

    #[test]
    fn function_graph_to_flowspace_minimal_identity_return_assembles_graph() {
        let (legacy, vars) = legacy_minimal_identity_return_graph();

        let output = function_graph_to_flowspace(&legacy, &empty_call_registry())
            .expect("minimal graph must assemble");

        // value_to_var must contain the inputarg.
        assert!(
            output.value_to_var.contains_key(&vars[1]),
            "value_to_var must seed the legacy inputarg"
        );

        // block_map must contain startblock + returnblock + exceptblock.
        assert!(output.block_map.contains_key(&legacy.startblock));
        assert!(output.block_map.contains_key(&legacy.returnblock));
        assert!(output.block_map.contains_key(&legacy.exceptblock));

        // The flowspace graph's startblock is the same BlockRef as the
        // mapped legacy.startblock.
        let graph = output.graph.borrow();
        assert!(Rc::ptr_eq(
            &graph.startblock,
            &output.block_map[&legacy.startblock],
        ));

        // The flowspace graph's returnblock is the mapped legacy.returnblock.
        assert!(Rc::ptr_eq(
            &graph.returnblock,
            &output.block_map[&legacy.returnblock],
        ));

        // The startblock has exactly one exit, targeting the returnblock.
        let startblock = graph.startblock.borrow();
        assert_eq!(startblock.exits.len(), 1);
        let exit = startblock.exits[0].borrow();
        assert!(Rc::ptr_eq(
            exit.target.as_ref().expect("link must have target"),
            &graph.returnblock,
        ));
    }

    /// A shaped array ctor whose item is computed after the ctor becomes one
    /// `newlist` at its last item write (`ctor_ccharp_field_store` may
    /// emit `cast_instance` between the ctor and `__pos_i`).
    #[test]
    fn function_graph_to_flowspace_rebuilds_array_aggregate_as_rpython_list() {
        let mut graph = LegacyGraph::new("array_to_list");
        let vars = mint_vars(&mut graph, 6);
        let startblock = Block {
            id: graph.startblock,
            inputargs: block_inputargs(&vars, &[1]),
            operations: vec![
                SpaceOperation {
                    result: Some(vars[2].clone()),
                    kind: OpKind::ConstInt(10),
                },
                SpaceOperation {
                    result: Some(vars[4].clone()),
                    kind: OpKind::Call {
                        target: crate::model::CallTarget::synthetic_transparent_ctor("Array"),
                        args: crate::model::call_args(vec![]),
                        result_ty: ValueType::Ref(Some("Array".to_string())),
                    },
                },
                SpaceOperation {
                    result: None,
                    kind: OpKind::FieldWrite {
                        base: vars[4].clone(),
                        field: crate::model::FieldDescriptor::new(
                            "__pos_0",
                            Some("Array".to_string()),
                        ),
                        value: LinkArg::Value(vars[2].clone()),
                        ty: ValueType::Int,
                    },
                },
                SpaceOperation {
                    result: Some(vars[3].clone()),
                    kind: OpKind::ConstInt(20),
                },
                SpaceOperation {
                    result: None,
                    kind: OpKind::FieldWrite {
                        base: vars[4].clone(),
                        field: crate::model::FieldDescriptor::new(
                            "__pos_1",
                            Some("Array".to_string()),
                        ),
                        value: LinkArg::Value(vars[3].clone()),
                        ty: ValueType::Int,
                    },
                },
            ],
            exitswitch: None,
            exits: vec![link_to_returnblock(
                vec![LinkArg::Value(vars[4].clone())],
                graph.returnblock,
            )],
            framestate: None,
            dead: false,
        };
        let returnblock = Block {
            id: graph.returnblock,
            inputargs: block_inputargs(&vars, &[5]),
            operations: vec![],
            exitswitch: None,
            exits: vec![],
            framestate: None,
            dead: false,
        };
        graph.blocks = vec![startblock, returnblock];

        let output = function_graph_to_flowspace(&graph, &empty_call_registry())
            .expect("array aggregate must adapt");
        let graph = output.graph.borrow();
        let startblock = graph.startblock.borrow();
        assert_eq!(startblock.operations.len(), 1);
        let op = &startblock.operations[0];
        assert_eq!(op.opname, "newlist");
        assert_eq!(op.args.len(), 2);
    }

    /// A shaped tuple ctor whose item is computed after the ctor becomes one
    /// `newtuple` at its last item write, and a `__pos_N` read becomes
    /// `getitem(t, N)`.
    #[test]
    fn function_graph_to_flowspace_rebuilds_tuple_aggregate_as_rpython_tuple() {
        let mut graph = LegacyGraph::new("tuple_to_newtuple");
        let vars = mint_vars(&mut graph, 7);
        let owner = "Tuple<i64,i64>".to_string();
        let pos = |index: usize| {
            crate::model::FieldDescriptor::new(format!("__pos_{index}"), Some(owner.clone()))
        };
        let startblock = Block {
            id: graph.startblock,
            inputargs: block_inputargs(&vars, &[1]),
            operations: vec![
                SpaceOperation {
                    result: Some(vars[2].clone()),
                    kind: OpKind::ConstInt(10),
                },
                SpaceOperation {
                    result: Some(vars[4].clone()),
                    kind: OpKind::Call {
                        target: crate::model::CallTarget::synthetic_transparent_ctor(&owner),
                        args: crate::model::call_args(vec![]),
                        result_ty: ValueType::Ref(Some(owner.clone())),
                    },
                },
                SpaceOperation {
                    result: None,
                    kind: OpKind::FieldWrite {
                        base: vars[4].clone(),
                        field: pos(0),
                        value: LinkArg::Value(vars[2].clone()),
                        ty: ValueType::Int,
                    },
                },
                SpaceOperation {
                    result: Some(vars[3].clone()),
                    kind: OpKind::ConstInt(20),
                },
                SpaceOperation {
                    result: None,
                    kind: OpKind::FieldWrite {
                        base: vars[4].clone(),
                        field: pos(1),
                        value: LinkArg::Value(vars[3].clone()),
                        ty: ValueType::Int,
                    },
                },
                SpaceOperation {
                    result: Some(vars[5].clone()),
                    kind: OpKind::FieldRead {
                        base: vars[4].clone(),
                        field: pos(1),
                        ty: ValueType::Int,
                        pure: false,
                    },
                },
            ],
            exitswitch: None,
            exits: vec![link_to_returnblock(
                vec![LinkArg::Value(vars[5].clone())],
                graph.returnblock,
            )],
            framestate: None,
            dead: false,
        };
        let returnblock = Block {
            id: graph.returnblock,
            inputargs: block_inputargs(&vars, &[6]),
            operations: vec![],
            exitswitch: None,
            exits: vec![],
            framestate: None,
            dead: false,
        };
        graph.blocks = vec![startblock, returnblock];

        let output = function_graph_to_flowspace(&graph, &empty_call_registry())
            .expect("tuple aggregate must adapt");
        let graph = output.graph.borrow();
        let startblock = graph.startblock.borrow();
        let opnames: Vec<&str> = startblock
            .operations
            .iter()
            .map(|op| op.opname.as_str())
            .collect();
        assert_eq!(opnames, vec!["newtuple", "getitem"]);
        assert_eq!(startblock.operations[0].args.len(), 2);
        assert!(matches!(
            &startblock.operations[1].args[1],
            Hlvalue::Constant(c) if c.value == ConstValue::Int(1)
        ));
    }

    #[test]
    fn function_graph_to_flowspace_rebuilds_window_field_writes_as_tuple_setattr() {
        // FatData+FatLen writes of one attribute become `newtuple` then
        // `setattr` (`rtuple.py` `TupleRepr.newtuple`, `rclass.py`
        // `InstanceRepr.setfield`).
        let mut graph = LegacyGraph::new("window_to_tuple_setattr");
        let vars = mint_vars(&mut graph, 6);
        let field = crate::model::FieldDescriptor::new("__pos_0", Some("FmtArg::Bytes".into()));
        let startblock = Block {
            id: graph.startblock,
            inputargs: block_inputargs(&vars, &[1]),
            operations: vec![
                SpaceOperation {
                    result: Some(vars[1].clone()),
                    kind: OpKind::Input {
                        name: "base".to_string(),
                        ty: ValueType::Ref(Some("FmtArg::Bytes".to_string())),
                        class_root: Some("FmtArg::Bytes".to_string()),
                        param: None,
                    },
                },
                SpaceOperation {
                    result: Some(vars[2].clone()),
                    kind: OpKind::ConstInt(10),
                },
                SpaceOperation {
                    result: Some(vars[3].clone()),
                    kind: OpKind::ConstInt(20),
                },
                SpaceOperation {
                    result: None,
                    kind: OpKind::FieldWrite {
                        base: vars[1].clone(),
                        field: field
                            .clone()
                            .with_vec_part(crate::model::VecFieldPart::FatData),
                        value: LinkArg::Value(vars[2].clone()),
                        ty: ValueType::Unsigned,
                    },
                },
                SpaceOperation {
                    result: None,
                    kind: OpKind::FieldWrite {
                        base: vars[1].clone(),
                        field: field
                            .clone()
                            .with_vec_part(crate::model::VecFieldPart::FatLen),
                        value: LinkArg::Value(vars[3].clone()),
                        ty: ValueType::Int,
                    },
                },
            ],
            exitswitch: None,
            exits: vec![link_to_returnblock(
                vec![LinkArg::Value(vars[1].clone())],
                graph.returnblock,
            )],
            framestate: None,
            dead: false,
        };
        let returnblock = Block {
            id: graph.returnblock,
            inputargs: block_inputargs(&vars, &[4]),
            operations: vec![],
            exitswitch: None,
            exits: vec![],
            framestate: None,
            dead: false,
        };
        graph.blocks = vec![startblock, returnblock];

        let output = function_graph_to_flowspace(
            &graph,
            &call_registry_with_struct_field("FmtArg::Bytes", "__pos_0", "&[u8]"),
        )
        .expect("window pair must adapt");
        let graph = output.graph.borrow();
        let startblock = graph.startblock.borrow();
        let opnames: Vec<&str> = startblock
            .operations
            .iter()
            .map(|op| op.opname.as_str())
            .collect();
        assert_eq!(opnames, vec!["newtuple", "setattr"], "got {opnames:?}");
        assert_eq!(startblock.operations[0].args.len(), 2);
        let layout = crate::fat_ptr_layout::probe();
        let data_idx = layout.word_index(false) as usize;
        let len_idx = layout.word_index(true) as usize;
        assert!(matches!(
            &startblock.operations[0].args[data_idx],
            Hlvalue::Constant(c) if c.value == ConstValue::Int(10)
        ));
        assert!(matches!(
            &startblock.operations[0].args[len_idx],
            Hlvalue::Constant(c) if c.value == ConstValue::Int(20)
        ));
        let Hlvalue::Constant(ref name) = startblock.operations[1].args[1] else {
            panic!("setattr name");
        };
        assert!(matches!(
            &name.value,
            ConstValue::ByteStr(bytes) if bytes == b"__pos_0"
        ));
    }

    #[test]
    fn window_field_writes_instantiate_typevar_slice_as_tuple_setattr() {
        // A generic `&B` payload intern's `&??TypeVar#0` on the template
        // (`lookup_fields` strips `<…>`). `project_struct_field_type`
        // substitutes `&[u8]` (`PtrRepr.rtype_getattr`); the adapter must
        // rebuild the same Tuple (`rtuple.py` `TupleRepr.newtuple`).
        let mut graph = LegacyGraph::new("window_typevar_slice_setattr");
        let vars = mint_vars(&mut graph, 6);
        let field = crate::model::FieldDescriptor::new(
            "__pos_0",
            Some("borrow::Cow<[u8]>::Borrowed".into()),
        );
        let startblock = Block {
            id: graph.startblock,
            inputargs: block_inputargs(&vars, &[1]),
            operations: vec![
                SpaceOperation {
                    result: Some(vars[1].clone()),
                    kind: OpKind::Input {
                        name: "base".to_string(),
                        ty: ValueType::Ref(Some("borrow::Cow<[u8]>::Borrowed".to_string())),
                        class_root: Some("borrow::Cow<[u8]>::Borrowed".to_string()),
                        param: None,
                    },
                },
                SpaceOperation {
                    result: Some(vars[2].clone()),
                    kind: OpKind::ConstInt(10),
                },
                SpaceOperation {
                    result: Some(vars[3].clone()),
                    kind: OpKind::ConstInt(20),
                },
                SpaceOperation {
                    result: None,
                    kind: OpKind::FieldWrite {
                        base: vars[1].clone(),
                        field: field
                            .clone()
                            .with_vec_part(crate::model::VecFieldPart::FatData),
                        value: LinkArg::Value(vars[2].clone()),
                        ty: ValueType::Unsigned,
                    },
                },
                SpaceOperation {
                    result: None,
                    kind: OpKind::FieldWrite {
                        base: vars[1].clone(),
                        field: field
                            .clone()
                            .with_vec_part(crate::model::VecFieldPart::FatLen),
                        value: LinkArg::Value(vars[3].clone()),
                        ty: ValueType::Int,
                    },
                },
            ],
            exitswitch: None,
            exits: vec![link_to_returnblock(
                vec![LinkArg::Value(vars[1].clone())],
                graph.returnblock,
            )],
            framestate: None,
            dead: false,
        };
        let returnblock = Block {
            id: graph.returnblock,
            inputargs: block_inputargs(&vars, &[4]),
            operations: vec![],
            exitswitch: None,
            exits: vec![],
            framestate: None,
            dead: false,
        };
        graph.blocks = vec![startblock, returnblock];

        let output = function_graph_to_flowspace(
            &graph,
            &call_registry_with_struct_field("borrow::Cow::Borrowed", "__pos_0", "&??TypeVar#0"),
        )
        .expect("instantiated &[u8] window pair must adapt");
        let graph = output.graph.borrow();
        let startblock = graph.startblock.borrow();
        let opnames: Vec<&str> = startblock
            .operations
            .iter()
            .map(|op| op.opname.as_str())
            .collect();
        assert_eq!(opnames, vec!["newtuple", "setattr"], "got {opnames:?}");
        let Hlvalue::Constant(ref name) = startblock.operations[1].args[1] else {
            panic!("setattr name");
        };
        assert!(matches!(
            &name.value,
            ConstValue::ByteStr(bytes) if bytes == b"__pos_0"
        ));
    }

    #[test]
    fn function_graph_to_flowspace_rebuilds_dyn_fat_field_writes_as_tuple_setattr() {
        // FatData+FatMeta writes of a dyn-fat attribute become `newtuple`
        // then `setattr`, the same shape as a `&[u8]` window
        // (`rtuple.py` `TupleRepr.newtuple`, `rclass.py`
        // `InstanceRepr.setfield`). FatMeta is the Unsize vtable
        // `ConstVtable` of `(impl_key, trait_leaf)`.
        let mut graph = LegacyGraph::new("dyn_fat_to_tuple_setattr");
        let vars = mint_vars(&mut graph, 6);
        let field = crate::model::FieldDescriptor::new("slot", Some("Holder".into()));
        let startblock = Block {
            id: graph.startblock,
            inputargs: block_inputargs(&vars, &[1]),
            operations: vec![
                SpaceOperation {
                    result: Some(vars[1].clone()),
                    kind: OpKind::Input {
                        name: "base".to_string(),
                        ty: ValueType::Ref(Some("Holder".to_string())),
                        class_root: Some("Holder".to_string()),
                        param: None,
                    },
                },
                SpaceOperation {
                    result: Some(vars[2].clone()),
                    kind: OpKind::ConstInt(10),
                },
                SpaceOperation {
                    result: Some(vars[3].clone()),
                    kind: OpKind::ConstVtable {
                        impl_key: "fixture::Concrete".to_string(),
                        trait_leaf: "Storage".to_string(),
                    },
                },
                SpaceOperation {
                    result: None,
                    kind: OpKind::FieldWrite {
                        base: vars[1].clone(),
                        field: field
                            .clone()
                            .with_vec_part(crate::model::VecFieldPart::FatData),
                        value: LinkArg::Value(vars[2].clone()),
                        ty: ValueType::Ref(None),
                    },
                },
                SpaceOperation {
                    result: None,
                    kind: OpKind::FieldWrite {
                        base: vars[1].clone(),
                        field: field
                            .clone()
                            .with_vec_part(crate::model::VecFieldPart::FatMeta),
                        value: LinkArg::Value(vars[3].clone()),
                        ty: ValueType::Int,
                    },
                },
            ],
            exitswitch: None,
            exits: vec![link_to_returnblock(
                vec![LinkArg::Value(vars[1].clone())],
                graph.returnblock,
            )],
            framestate: None,
            dead: false,
        };
        let returnblock = Block {
            id: graph.returnblock,
            inputargs: block_inputargs(&vars, &[4]),
            operations: vec![],
            exitswitch: None,
            exits: vec![],
            framestate: None,
            dead: false,
        };
        graph.blocks = vec![startblock, returnblock];

        let output = function_graph_to_flowspace(
            &graph,
            &call_registry_with_struct_field("Holder", "slot", "&'static dyn Trait"),
        )
        .expect("dyn-fat pair must adapt");
        let graph = output.graph.borrow();
        let startblock = graph.startblock.borrow();
        let opnames: Vec<&str> = startblock
            .operations
            .iter()
            .map(|op| op.opname.as_str())
            .collect();
        assert_eq!(opnames, vec!["newtuple", "setattr"], "got {opnames:?}");
        assert_eq!(startblock.operations[0].args.len(), 2);
        let layout = crate::fat_ptr_layout::probe();
        let data_idx = layout.word_index(false) as usize;
        let meta_idx = layout.word_index(true) as usize;
        assert!(matches!(
            &startblock.operations[0].args[data_idx],
            Hlvalue::Constant(c) if c.value == ConstValue::Int(10)
        ));
        assert!(matches!(
            &startblock.operations[0].args[meta_idx],
            Hlvalue::Constant(c) if matches!(
                &c.value,
                ConstValue::Vtable { impl_key, trait_leaf }
                    if impl_key == "fixture::Concrete" && trait_leaf == "Storage"
            )
        ));
        let Hlvalue::Constant(ref name) = startblock.operations[1].args[1] else {
            panic!("setattr name");
        };
        assert!(matches!(
            &name.value,
            ConstValue::ByteStr(bytes) if bytes == b"slot"
        ));
    }

    #[test]
    fn window_field_writes_pair_in_order_around_a_read() {
        // Adjacent halves pair in order: a FieldRead of the same field
        // between two complete windows yields two `newtuple`/`setattr`
        // pairs with the read in between (`rclass.py`
        // `InstanceRepr.setfield`).
        let mut graph = LegacyGraph::new("window_pairs_around_read");
        let vars = mint_vars(&mut graph, 8);
        let field = crate::model::FieldDescriptor::new("__pos_0", Some("FmtArg::Bytes".into()));
        let startblock = Block {
            id: graph.startblock,
            inputargs: block_inputargs(&vars, &[1]),
            operations: vec![
                SpaceOperation {
                    result: Some(vars[1].clone()),
                    kind: OpKind::Input {
                        name: "base".to_string(),
                        ty: ValueType::Ref(Some("FmtArg::Bytes".to_string())),
                        class_root: Some("FmtArg::Bytes".to_string()),
                        param: None,
                    },
                },
                SpaceOperation {
                    result: Some(vars[2].clone()),
                    kind: OpKind::ConstInt(10),
                },
                SpaceOperation {
                    result: Some(vars[3].clone()),
                    kind: OpKind::ConstInt(20),
                },
                SpaceOperation {
                    result: None,
                    kind: OpKind::FieldWrite {
                        base: vars[1].clone(),
                        field: field
                            .clone()
                            .with_vec_part(crate::model::VecFieldPart::FatData),
                        value: LinkArg::Value(vars[2].clone()),
                        ty: ValueType::Unsigned,
                    },
                },
                SpaceOperation {
                    result: None,
                    kind: OpKind::FieldWrite {
                        base: vars[1].clone(),
                        field: field
                            .clone()
                            .with_vec_part(crate::model::VecFieldPart::FatLen),
                        value: LinkArg::Value(vars[3].clone()),
                        ty: ValueType::Int,
                    },
                },
                SpaceOperation {
                    result: Some(vars[4].clone()),
                    kind: OpKind::FieldRead {
                        base: vars[1].clone(),
                        field: field.clone(),
                        ty: ValueType::Ref(None),
                        pure: false,
                    },
                },
                SpaceOperation {
                    result: Some(vars[5].clone()),
                    kind: OpKind::ConstInt(30),
                },
                SpaceOperation {
                    result: Some(vars[6].clone()),
                    kind: OpKind::ConstInt(40),
                },
                SpaceOperation {
                    result: None,
                    kind: OpKind::FieldWrite {
                        base: vars[1].clone(),
                        field: field
                            .clone()
                            .with_vec_part(crate::model::VecFieldPart::FatData),
                        value: LinkArg::Value(vars[5].clone()),
                        ty: ValueType::Unsigned,
                    },
                },
                SpaceOperation {
                    result: None,
                    kind: OpKind::FieldWrite {
                        base: vars[1].clone(),
                        field: field
                            .clone()
                            .with_vec_part(crate::model::VecFieldPart::FatLen),
                        value: LinkArg::Value(vars[6].clone()),
                        ty: ValueType::Int,
                    },
                },
            ],
            exitswitch: None,
            exits: vec![link_to_returnblock(
                vec![LinkArg::Value(vars[1].clone())],
                graph.returnblock,
            )],
            framestate: None,
            dead: false,
        };
        let returnblock = Block {
            id: graph.returnblock,
            inputargs: block_inputargs(&vars, &[7]),
            operations: vec![],
            exitswitch: None,
            exits: vec![],
            framestate: None,
            dead: false,
        };
        graph.blocks = vec![startblock, returnblock];

        let output = function_graph_to_flowspace(
            &graph,
            &call_registry_with_struct_field("FmtArg::Bytes", "__pos_0", "&[u8]"),
        )
        .expect("two window pairs around a read must adapt");
        let graph = output.graph.borrow();
        let startblock = graph.startblock.borrow();
        let opnames: Vec<&str> = startblock
            .operations
            .iter()
            .map(|op| op.opname.as_str())
            .collect();
        assert_eq!(
            opnames,
            vec!["newtuple", "setattr", "getattr", "newtuple", "setattr"],
            "got {opnames:?}"
        );
        let layout = crate::fat_ptr_layout::probe();
        let data_idx = layout.word_index(false) as usize;
        let len_idx = layout.word_index(true) as usize;
        assert!(matches!(
            &startblock.operations[0].args[data_idx],
            Hlvalue::Constant(c) if c.value == ConstValue::Int(10)
        ));
        assert!(matches!(
            &startblock.operations[0].args[len_idx],
            Hlvalue::Constant(c) if c.value == ConstValue::Int(20)
        ));
        assert!(matches!(
            &startblock.operations[3].args[data_idx],
            Hlvalue::Constant(c) if c.value == ConstValue::Int(30)
        ));
        assert!(matches!(
            &startblock.operations[3].args[len_idx],
            Hlvalue::Constant(c) if c.value == ConstValue::Int(40)
        ));
    }

    #[test]
    fn ordinary_field_write_after_window_pair_is_kept() {
        // An ordinary whole-field write (`vec_part` None) after a
        // completed window pair is not coalesced away.
        let mut graph = LegacyGraph::new("ordinary_write_after_window");
        let vars = mint_vars(&mut graph, 6);
        let field = crate::model::FieldDescriptor::new("__pos_0", Some("FmtArg::Bytes".into()));
        let startblock = Block {
            id: graph.startblock,
            inputargs: block_inputargs(&vars, &[1]),
            operations: vec![
                SpaceOperation {
                    result: Some(vars[1].clone()),
                    kind: OpKind::Input {
                        name: "base".to_string(),
                        ty: ValueType::Ref(Some("FmtArg::Bytes".to_string())),
                        class_root: Some("FmtArg::Bytes".to_string()),
                        param: None,
                    },
                },
                SpaceOperation {
                    result: Some(vars[2].clone()),
                    kind: OpKind::ConstInt(10),
                },
                SpaceOperation {
                    result: Some(vars[3].clone()),
                    kind: OpKind::ConstInt(20),
                },
                SpaceOperation {
                    result: None,
                    kind: OpKind::FieldWrite {
                        base: vars[1].clone(),
                        field: field
                            .clone()
                            .with_vec_part(crate::model::VecFieldPart::FatData),
                        value: LinkArg::Value(vars[2].clone()),
                        ty: ValueType::Unsigned,
                    },
                },
                SpaceOperation {
                    result: None,
                    kind: OpKind::FieldWrite {
                        base: vars[1].clone(),
                        field: field
                            .clone()
                            .with_vec_part(crate::model::VecFieldPart::FatLen),
                        value: LinkArg::Value(vars[3].clone()),
                        ty: ValueType::Int,
                    },
                },
                SpaceOperation {
                    result: Some(vars[4].clone()),
                    kind: OpKind::ConstInt(30),
                },
                SpaceOperation {
                    result: None,
                    kind: OpKind::FieldWrite {
                        base: vars[1].clone(),
                        field: field.clone(),
                        value: LinkArg::Value(vars[4].clone()),
                        ty: ValueType::Int,
                    },
                },
            ],
            exitswitch: None,
            exits: vec![link_to_returnblock(
                vec![LinkArg::Value(vars[1].clone())],
                graph.returnblock,
            )],
            framestate: None,
            dead: false,
        };
        let returnblock = Block {
            id: graph.returnblock,
            inputargs: block_inputargs(&vars, &[5]),
            operations: vec![],
            exitswitch: None,
            exits: vec![],
            framestate: None,
            dead: false,
        };
        graph.blocks = vec![startblock, returnblock];

        let output = function_graph_to_flowspace(
            &graph,
            &call_registry_with_struct_field("FmtArg::Bytes", "__pos_0", "&[u8]"),
        )
        .expect("ordinary write after window pair must adapt");
        let graph = output.graph.borrow();
        let startblock = graph.startblock.borrow();
        let opnames: Vec<&str> = startblock
            .operations
            .iter()
            .map(|op| op.opname.as_str())
            .collect();
        assert_eq!(
            opnames,
            vec!["newtuple", "setattr", "setattr"],
            "ordinary write must stay after the pair, got {opnames:?}"
        );
        assert!(matches!(
            &startblock.operations[2].args[2],
            Hlvalue::Constant(c) if c.value == ConstValue::Int(30)
        ));
    }

    #[test]
    fn fat_pair_on_non_byte_slice_field_is_not_paired() {
        let mut graph = LegacyGraph::new("fat_pair_i64_slice");
        let vars = mint_vars(&mut graph, 6);
        let field = crate::model::FieldDescriptor::new("__pos_0", Some("FmtArg::Bytes".into()));
        let startblock = Block {
            id: graph.startblock,
            inputargs: block_inputargs(&vars, &[1]),
            operations: vec![
                SpaceOperation {
                    result: Some(vars[1].clone()),
                    kind: OpKind::Input {
                        name: "base".to_string(),
                        ty: ValueType::Ref(Some("FmtArg::Bytes".to_string())),
                        class_root: Some("FmtArg::Bytes".to_string()),
                        param: None,
                    },
                },
                SpaceOperation {
                    result: Some(vars[2].clone()),
                    kind: OpKind::ConstInt(10),
                },
                SpaceOperation {
                    result: Some(vars[3].clone()),
                    kind: OpKind::ConstInt(20),
                },
                SpaceOperation {
                    result: None,
                    kind: OpKind::FieldWrite {
                        base: vars[1].clone(),
                        field: field
                            .clone()
                            .with_vec_part(crate::model::VecFieldPart::FatData),
                        value: LinkArg::Value(vars[2].clone()),
                        ty: ValueType::Unsigned,
                    },
                },
                SpaceOperation {
                    result: None,
                    kind: OpKind::FieldWrite {
                        base: vars[1].clone(),
                        field: field
                            .clone()
                            .with_vec_part(crate::model::VecFieldPart::FatLen),
                        value: LinkArg::Value(vars[3].clone()),
                        ty: ValueType::Int,
                    },
                },
            ],
            exitswitch: None,
            exits: vec![link_to_returnblock(
                vec![LinkArg::Value(vars[1].clone())],
                graph.returnblock,
            )],
            framestate: None,
            dead: false,
        };
        let returnblock = Block {
            id: graph.returnblock,
            inputargs: block_inputargs(&vars, &[4]),
            operations: vec![],
            exitswitch: None,
            exits: vec![],
            framestate: None,
            dead: false,
        };
        graph.blocks = vec![startblock, returnblock];

        let output = function_graph_to_flowspace(
            &graph,
            &call_registry_with_struct_field("FmtArg::Bytes", "__pos_0", "&[i64]"),
        )
        .expect("non-byte fat pair must adapt unpaired");
        let graph = output.graph.borrow();
        let startblock = graph.startblock.borrow();
        let opnames: Vec<&str> = startblock
            .operations
            .iter()
            .map(|op| op.opname.as_str())
            .collect();
        assert_eq!(opnames, vec!["setattr", "setattr"], "got {opnames:?}");
    }

    #[test]
    fn window_half_stores_split_by_a_call_are_not_paired() {
        let mut graph = LegacyGraph::new("window_split_by_call");
        let vars = mint_vars(&mut graph, 6);
        let field = crate::model::FieldDescriptor::new("__pos_0", Some("FmtArg::Bytes".into()));
        let operations = vec![
            SpaceOperation {
                result: None,
                kind: OpKind::FieldWrite {
                    base: vars[1].clone(),
                    field: field
                        .clone()
                        .with_vec_part(crate::model::VecFieldPart::FatData),
                    value: LinkArg::Value(vars[2].clone()),
                    ty: ValueType::Unsigned,
                },
            },
            SpaceOperation {
                result: Some(vars[3].clone()),
                kind: OpKind::Call {
                    target: crate::model::CallTarget::function_path(["side_effect"]),
                    args: crate::model::call_args(vec![vars[1].clone()]),
                    result_ty: ValueType::Int,
                },
            },
            SpaceOperation {
                result: None,
                kind: OpKind::FieldWrite {
                    base: vars[1].clone(),
                    field: field.with_vec_part(crate::model::VecFieldPart::FatLen),
                    value: LinkArg::Value(vars[2].clone()),
                    ty: ValueType::Int,
                },
            },
        ];
        let pairs = window_field_write_pairs(&operations, &|_| true);
        assert!(pairs.is_empty(), "halves split by a call must not pair");

        let startblock = Block {
            id: graph.startblock,
            inputargs: block_inputargs(&vars, &[1]),
            operations: {
                let mut ops = vec![
                    SpaceOperation {
                        result: Some(vars[1].clone()),
                        kind: OpKind::Input {
                            name: "base".to_string(),
                            ty: ValueType::Ref(Some("FmtArg::Bytes".to_string())),
                            class_root: Some("FmtArg::Bytes".to_string()),
                            param: None,
                        },
                    },
                    SpaceOperation {
                        result: Some(vars[2].clone()),
                        kind: OpKind::ConstInt(10),
                    },
                ];
                ops.extend(operations);
                ops
            },
            exitswitch: None,
            exits: vec![link_to_returnblock(
                vec![LinkArg::Value(vars[1].clone())],
                graph.returnblock,
            )],
            framestate: None,
            dead: false,
        };
        let returnblock = Block {
            id: graph.returnblock,
            inputargs: block_inputargs(&vars, &[4]),
            operations: vec![],
            exitswitch: None,
            exits: vec![],
            framestate: None,
            dead: false,
        };
        graph.blocks = vec![startblock, returnblock];

        let err = function_graph_to_flowspace(
            &graph,
            &call_registry_with_struct_field("FmtArg::Bytes", "__pos_0", "&[u8]"),
        )
        .expect_err("lone window half-store must be rejected");
        assert!(err.to_string().contains("no partner half"), "got {err}");
    }

    #[test]
    fn function_graph_to_flowspace_unmatched_fat_data_write_stays_setattr() {
        // A FatData write with no FatLen in the same block is not dropped.
        let mut graph = LegacyGraph::new("unmatched_fat_data");
        let vars = mint_vars(&mut graph, 5);
        let startblock = Block {
            id: graph.startblock,
            inputargs: block_inputargs(&vars, &[1]),
            operations: vec![
                SpaceOperation {
                    result: Some(vars[1].clone()),
                    kind: OpKind::Input {
                        name: "base".to_string(),
                        ty: ValueType::Ref(None),
                        class_root: None,
                        param: None,
                    },
                },
                SpaceOperation {
                    result: Some(vars[2].clone()),
                    kind: OpKind::ConstInt(10),
                },
                SpaceOperation {
                    result: None,
                    kind: OpKind::FieldWrite {
                        base: vars[1].clone(),
                        field: crate::model::FieldDescriptor::new("__pos_0", None)
                            .with_vec_part(crate::model::VecFieldPart::FatData),
                        value: LinkArg::Value(vars[2].clone()),
                        ty: ValueType::Unsigned,
                    },
                },
            ],
            exitswitch: None,
            exits: vec![link_to_returnblock(
                vec![LinkArg::Value(vars[1].clone())],
                graph.returnblock,
            )],
            framestate: None,
            dead: false,
        };
        let returnblock = Block {
            id: graph.returnblock,
            inputargs: block_inputargs(&vars, &[3]),
            operations: vec![],
            exitswitch: None,
            exits: vec![],
            framestate: None,
            dead: false,
        };
        graph.blocks = vec![startblock, returnblock];

        let output = function_graph_to_flowspace(&graph, &empty_call_registry())
            .expect("unmatched FatData must adapt");
        let graph = output.graph.borrow();
        let startblock = graph.startblock.borrow();
        let opnames: Vec<&str> = startblock
            .operations
            .iter()
            .map(|op| op.opname.as_str())
            .collect();
        assert_eq!(
            opnames,
            vec!["setattr"],
            "unmatched FatData must setattr, got {opnames:?}"
        );
    }

    #[test]
    fn function_graph_to_flowspace_returnvar_identity_preserved() {
        // When the returnblock has an inputarg slot, the flowspace
        // graph's returnblock must use the SAME Variable identity (so
        // RPythonTyper.getreturnvar finds the right Variable —
        // rtyper.rs).
        let mut graph = LegacyGraph::new("with_return_var");
        let vars = mint_vars(&mut graph, 3); // vars[0..3]
        let startblock = Block {
            id: graph.startblock,
            inputargs: block_inputargs(&vars, &[1]),
            operations: vec![],
            exitswitch: None,
            exits: vec![link_to_returnblock(
                vec![LinkArg::Value(vars[1].clone())],
                graph.returnblock,
            )],
            framestate: None,
            dead: false,
        };
        let returnblock = Block {
            id: graph.returnblock,
            inputargs: block_inputargs(&vars, &[2]),
            operations: vec![],
            exitswitch: None,
            exits: vec![],
            framestate: None,
            dead: false,
        };
        graph.blocks = vec![startblock, returnblock];

        let output = function_graph_to_flowspace(&graph, &empty_call_registry())
            .expect("graph must assemble");

        // The flowspace returnblock's single inputarg must be the
        // Variable we seeded for slot 2.
        let flowspace_graph = output.graph.borrow();
        let returnblock_ref = &flowspace_graph.returnblock;
        let returnblock = returnblock_ref.borrow();
        assert_eq!(
            returnblock.inputargs.len(),
            1,
            "returnblock must carry the single return-value inputarg"
        );
        match &returnblock.inputargs[0] {
            Hlvalue::Variable(v) => {
                let expected = &output.value_to_var[&vars[2]];
                assert_eq!(
                    v, expected,
                    "returnblock inputarg must preserve Variable identity from value_to_var"
                );
            }
            other => panic!("returnblock inputarg must be a Variable, got {other:?}"),
        }
    }

    #[test]
    fn function_graph_to_flowspace_const_define_op_inlined_in_link_args() {
        // ConstInt(7) defines vars[2]. build_value_to_hlvalue_map
        // inlines it into Link.args as Hlvalue::Constant — link
        // translation must use that
        // mapping rather than wrapping the unused Variable.
        let mut graph = LegacyGraph::new("const_link_arg");
        let vars = mint_vars(&mut graph, 4); // vars[0..4]
        let startblock = Block {
            id: graph.startblock,
            inputargs: block_inputargs(&vars, &[1]),
            operations: vec![SpaceOperation {
                result: Some(vars[2].clone()),
                kind: OpKind::ConstInt(7),
            }],
            exitswitch: None,
            // Return vars[2], the ConstInt define.
            exits: vec![link_to_returnblock(
                vec![LinkArg::Value(vars[2].clone())],
                graph.returnblock,
            )],
            framestate: None,
            dead: false,
        };
        let returnblock = Block {
            id: graph.returnblock,
            inputargs: block_inputargs(&vars, &[3]),
            operations: vec![],
            exitswitch: None,
            exits: vec![],
            framestate: None,
            dead: false,
        };
        graph.blocks = vec![startblock, returnblock];

        let output = function_graph_to_flowspace(&graph, &empty_call_registry())
            .expect("graph must assemble");

        let flowspace_graph = output.graph.borrow();
        let startblock = flowspace_graph.startblock.borrow();
        // ConstInt define is a skip arm — operations must be empty.
        assert!(
            startblock.operations.is_empty(),
            "ConstInt define has no flowspace::SpaceOperation analogue"
        );
        // The exit's link arg must be the inlined Constant.
        let exit = startblock.exits[0].borrow();
        assert_eq!(exit.args.len(), 1);
        match exit.args[0].as_ref().expect("link arg is Some") {
            Hlvalue::Constant(c) => match &c.value {
                ConstValue::Int(n) => assert_eq!(*n, 7),
                other => panic!("link arg constant must be Int, got {other:?}"),
            },
            other => panic!("link arg must be Hlvalue::Constant, got {other:?}"),
        }
    }

    #[test]
    fn function_graph_to_flowspace_exception_link_materialises_extravars_before_args() {
        // RPython checkgraph defines exception-link extravars before
        // validating link.args. Pyre's legacy graph represents those
        // as fresh slots whose only definition site is the link.
        let mut graph = LegacyGraph::new("canraise_with_extravars");
        let vars = mint_vars(&mut graph, 12); // vars[0..12], extravars live at 10/11
        let startblock = Block {
            id: graph.startblock,
            inputargs: block_inputargs(&vars, &[1, 2]),
            operations: vec![SpaceOperation {
                result: Some(vars[3].clone()),
                kind: OpKind::BinOp {
                    op: "add".to_string(),
                    lhs: vars[1].clone(),
                    rhs: vars[2].clone(),
                    result_ty: ValueType::Int,
                },
            }],
            exitswitch: Some(crate::model::ExitSwitch::LastException),
            exits: vec![
                link_to_returnblock(vec![LinkArg::Value(vars[3].clone())], graph.returnblock),
                crate::model::Link::new_mixed(
                    vec![
                        LinkArg::Value(vars[10].clone()),
                        LinkArg::Value(vars[11].clone()),
                    ],
                    graph.exceptblock,
                    Some(crate::model::exception_exitcase()),
                )
                .extravars(
                    Some(LinkArg::Value(vars[10].clone())),
                    Some(LinkArg::Value(vars[11].clone())),
                ),
            ],
            framestate: None,
            dead: false,
        };
        let returnblock = Block {
            id: graph.returnblock,
            inputargs: block_inputargs(&vars, &[4]),
            operations: vec![],
            exitswitch: None,
            exits: vec![],
            framestate: None,
            dead: false,
        };
        let exceptblock = Block {
            id: graph.exceptblock,
            inputargs: block_inputargs(&vars, &[10, 11]),
            operations: vec![],
            exitswitch: None,
            exits: vec![],
            framestate: None,
            dead: false,
        };
        graph.blocks = vec![startblock, returnblock, exceptblock];

        let output = function_graph_to_flowspace(&graph, &empty_call_registry())
            .expect("exception graph assembles");
        let flowspace_graph = output.graph.borrow();
        let startblock = flowspace_graph.startblock.borrow();
        let exc_link = startblock.exits[1].borrow();
        assert!(exc_link.last_exception.is_some());
        assert!(exc_link.last_exc_value.is_some());
        assert_eq!(
            exc_link.args[0].as_ref(),
            exc_link.last_exception.as_ref(),
            "exception type arg must reuse link.last_exception Variable"
        );
        assert_eq!(
            exc_link.args[1].as_ref(),
            exc_link.last_exc_value.as_ref(),
            "exception value arg must reuse link.last_exc_value Variable"
        );
        drop(exc_link);
        drop(startblock);
        drop(flowspace_graph);

        // SSA_to_SSI deliberately ignores the startblock when collecting
        // cross-block uses. Put the raising operation in a successor so this
        // test actually reaches its exception-extravar handling.
        let entry_args = vec![
            Hlvalue::Variable(Variable::new()),
            Hlvalue::Variable(Variable::new()),
        ];
        let entry = flowspace_model::Block::shared(entry_args.clone());
        let old_start = output.graph.borrow().startblock.clone();
        let mut link = FlowspaceLink::new(entry_args, Some(old_start), None);
        link.prevblock = Some(Rc::downgrade(&entry));
        entry.borrow_mut().closeblock(vec![link.into_ref()]);
        output.graph.borrow_mut().startblock = entry;
        let graph = output.graph.borrow();
        flowspace_model::checkgraph(&graph);
        crate::translator::backendopt::ssa::ssa_to_ssi(&graph, None);
        flowspace_model::checkgraph(&graph);
    }

    /// `link_extravar_to_hlvalue` reused a source-block Variable from
    /// `value_map` as `last_exception` / `last_exc_value`. `checkgraph`
    /// `definevar(..., only_in_link=link)` then sees that Variable as a
    /// block inputarg and as a link extra (`duplicate variable`).
    /// `BlockRecorder.guessexception` mints link-local extras instead.
    #[test]
    fn function_graph_to_flowspace_extravars_are_link_local_not_source_inputargs() {
        let mut graph = LegacyGraph::new("canraise_source_extravars");
        let vars = mint_vars(&mut graph, 12);
        let startblock = Block {
            id: graph.startblock,
            inputargs: block_inputargs(&vars, &[1, 2]),
            operations: vec![SpaceOperation {
                result: Some(vars[3].clone()),
                kind: OpKind::BinOp {
                    op: "add".to_string(),
                    lhs: vars[1].clone(),
                    rhs: vars[2].clone(),
                    result_ty: ValueType::Int,
                },
            }],
            exitswitch: Some(crate::model::ExitSwitch::LastException),
            exits: vec![
                link_to_returnblock(vec![LinkArg::Value(vars[3].clone())], graph.returnblock),
                crate::model::Link::new_mixed(
                    vec![
                        LinkArg::Value(vars[1].clone()),
                        LinkArg::Value(vars[2].clone()),
                    ],
                    graph.exceptblock,
                    Some(crate::model::exception_exitcase()),
                )
                .extravars(
                    Some(LinkArg::Value(vars[1].clone())),
                    Some(LinkArg::Value(vars[2].clone())),
                ),
            ],
            framestate: None,
            dead: false,
        };
        let returnblock = Block {
            id: graph.returnblock,
            inputargs: block_inputargs(&vars, &[4]),
            operations: vec![],
            exitswitch: None,
            exits: vec![],
            framestate: None,
            dead: false,
        };
        let exceptblock = Block {
            id: graph.exceptblock,
            inputargs: block_inputargs(&vars, &[1, 2]),
            operations: vec![],
            exitswitch: None,
            exits: vec![],
            framestate: None,
            dead: false,
        };
        graph.blocks = vec![startblock, returnblock, exceptblock];

        let output = function_graph_to_flowspace(&graph, &empty_call_registry())
            .expect("exception graph assembles");
        let flowspace_graph = output.graph.borrow();
        let start_inputargs = flowspace_graph.startblock.borrow().inputargs.clone();
        let except_inputargs = flowspace_graph.exceptblock.borrow().inputargs.clone();
        let startblock = flowspace_graph.startblock.borrow();
        let exc_link = startblock.exits[1].borrow();
        let last_exception = exc_link
            .last_exception
            .as_ref()
            .expect("last_exception extra");
        let last_exc_value = exc_link
            .last_exc_value
            .as_ref()
            .expect("last_exc_value extra");
        assert_eq!(exc_link.args[0].as_ref(), Some(last_exception));
        assert_eq!(exc_link.args[1].as_ref(), Some(last_exc_value));
        assert_ne!(
            Some(last_exception),
            start_inputargs.first(),
            "last_exception must not be the source inputarg"
        );
        assert_ne!(
            Some(last_exc_value),
            start_inputargs.get(1),
            "last_exc_value must not be the source inputarg"
        );
        assert_ne!(
            Some(last_exception),
            except_inputargs.first(),
            "last_exception must not be the exceptblock inputarg"
        );
        assert_ne!(
            Some(last_exc_value),
            except_inputargs.get(1),
            "last_exc_value must not be the exceptblock inputarg"
        );
        drop(exc_link);
        drop(startblock);
        drop(flowspace_graph);
        flowspace_model::checkgraph(&output.graph.borrow());
    }

    #[test]
    fn function_graph_to_flowspace_restores_type_op_for_duplicated_direct_raise() {
        // `front::exc_from_raise` / `front::result_exc` historically encode a
        // direct raise as `(evalue, evalue)` because the final `raise`
        // bytecode reads only slot 1.  RPython's rtyper sees this graph before
        // flattening and requires slot 0 to be the result of `type(evalue)`.
        let mut graph = LegacyGraph::new("direct_raise");
        let vars = mint_vars(&mut graph, 5);
        setbinding(&vars[1], ValueType::Ref(None));

        let startblock = Block {
            id: graph.startblock,
            inputargs: block_inputargs(&vars, &[1]),
            operations: vec![],
            exitswitch: None,
            exits: vec![crate::model::Link::new_mixed(
                vec![
                    LinkArg::Value(vars[1].clone()),
                    LinkArg::Value(vars[1].clone()),
                ],
                graph.exceptblock,
                None,
            )],
            framestate: None,
            dead: false,
        };
        let returnblock = Block {
            id: graph.returnblock,
            inputargs: block_inputargs(&vars, &[2]),
            operations: vec![],
            exitswitch: None,
            exits: vec![],
            framestate: None,
            dead: false,
        };
        let exceptblock = Block {
            id: graph.exceptblock,
            inputargs: block_inputargs(&vars, &[3, 4]),
            operations: vec![],
            exitswitch: None,
            exits: vec![],
            framestate: None,
            dead: false,
        };
        graph.blocks = vec![startblock, returnblock, exceptblock];

        let output = function_graph_to_flowspace(&graph, &empty_call_registry())
            .expect("direct raise graph assembles");
        let flowspace_graph = output.graph.borrow();
        let startblock = flowspace_graph.startblock.borrow();
        let [type_op] = startblock.operations.as_slice() else {
            panic!("direct raise must gain exactly one type operation");
        };
        assert_eq!(type_op.opname, "type");
        let exc_link = startblock.exits[0].borrow();
        assert_eq!(type_op.args, vec![exc_link.args[1].clone().unwrap()]);
        assert_eq!(exc_link.args[0].as_ref(), Some(&type_op.result));
        assert_ne!(exc_link.args[0], exc_link.args[1]);
    }

    #[test]
    fn function_graph_to_flowspace_types_same_block_instance_direct_raise() {
        // `tweak_generator_body_graph` / `exc_from_raise`: slot 0 is
        // `op.type(evalue)` even when the pre-flowspace graph put a
        // different same-block instance Variable there.
        let mut graph = LegacyGraph::new("direct_raise_distinct");
        let vars = mint_vars(&mut graph, 5);
        setbinding(&vars[1], ValueType::Ref(None));

        let startblock = Block {
            id: graph.startblock,
            inputargs: block_inputargs(&vars, &[1]),
            operations: vec![SpaceOperation {
                result: Some(vars[2].clone()),
                kind: OpKind::BinOp {
                    op: "add".to_string(),
                    lhs: vars[1].clone(),
                    rhs: vars[1].clone(),
                    result_ty: ValueType::Ref(None),
                },
            }],
            exitswitch: None,
            exits: vec![crate::model::Link::new_mixed(
                vec![
                    LinkArg::Value(vars[2].clone()),
                    LinkArg::Value(vars[1].clone()),
                ],
                graph.exceptblock,
                None,
            )],
            framestate: None,
            dead: false,
        };
        let returnblock = Block {
            id: graph.returnblock,
            inputargs: block_inputargs(&vars, &[3]),
            operations: vec![],
            exitswitch: None,
            exits: vec![],
            framestate: None,
            dead: false,
        };
        let exceptblock = Block {
            id: graph.exceptblock,
            inputargs: block_inputargs(&vars, &[3, 4]),
            operations: vec![],
            exitswitch: None,
            exits: vec![],
            framestate: None,
            dead: false,
        };
        graph.blocks = vec![startblock, returnblock, exceptblock];

        let output = function_graph_to_flowspace(&graph, &empty_call_registry())
            .expect("direct raise graph assembles");
        let flowspace_graph = output.graph.borrow();
        let startblock = flowspace_graph.startblock.borrow();
        let type_op = startblock
            .operations
            .iter()
            .find(|op| op.opname == "type")
            .expect("direct raise must gain a type operation");
        let exc_link = startblock.exits[0].borrow();
        assert_eq!(type_op.args, vec![exc_link.args[1].clone().unwrap()]);
        assert_eq!(exc_link.args[0].as_ref(), Some(&type_op.result));
        assert_ne!(exc_link.args[0], exc_link.args[1]);
    }

    #[test]
    fn function_graph_to_flowspace_keeps_existing_type_of_evalue() {
        let mut graph = LegacyGraph::new("direct_raise_typed");
        let vars = mint_vars(&mut graph, 5);
        setbinding(&vars[1], ValueType::Ref(None));

        let startblock = Block {
            id: graph.startblock,
            inputargs: block_inputargs(&vars, &[1]),
            operations: vec![SpaceOperation {
                result: Some(vars[2].clone()),
                kind: OpKind::Call {
                    target: crate::model::CallTarget::function_path(["type"]),
                    args: crate::model::call_args(vec![vars[1].clone()]),
                    result_ty: ValueType::Ref(None),
                },
            }],
            exitswitch: None,
            exits: vec![crate::model::Link::new_mixed(
                vec![
                    LinkArg::Value(vars[2].clone()),
                    LinkArg::Value(vars[1].clone()),
                ],
                graph.exceptblock,
                None,
            )],
            framestate: None,
            dead: false,
        };
        let returnblock = Block {
            id: graph.returnblock,
            inputargs: block_inputargs(&vars, &[3]),
            operations: vec![],
            exitswitch: None,
            exits: vec![],
            framestate: None,
            dead: false,
        };
        let exceptblock = Block {
            id: graph.exceptblock,
            inputargs: block_inputargs(&vars, &[3, 4]),
            operations: vec![],
            exitswitch: None,
            exits: vec![],
            framestate: None,
            dead: false,
        };
        graph.blocks = vec![startblock, returnblock, exceptblock];

        let output = function_graph_to_flowspace(&graph, &empty_call_registry())
            .expect("typed direct raise graph assembles");
        let flowspace_graph = output.graph.borrow();
        let startblock = flowspace_graph.startblock.borrow();
        let type_ops: Vec<_> = startblock
            .operations
            .iter()
            .filter(|op| op.opname == "type")
            .collect();
        assert_eq!(
            type_ops.len(),
            1,
            "existing type(evalue) must not be wrapped again"
        );
        let exc_link = startblock.exits[0].borrow();
        assert_eq!(type_ops[0].args, vec![exc_link.args[1].clone().unwrap()]);
        assert_eq!(exc_link.args[0].as_ref(), Some(&type_ops[0].result));
    }

    #[test]
    fn function_graph_to_flowspace_guessexception_rewrites_exceptblock_args() {
        // `BlockRecorder.guessexception`: when extras exist, exceptblock
        // args are those Variables, even if the pre-flowspace link
        // forwarded a different pair.
        let mut graph = LegacyGraph::new("canraise_exceptblock_mismatch");
        let vars = mint_vars(&mut graph, 12);
        setbinding(&vars[1], ValueType::Int);
        setbinding(&vars[2], ValueType::Int);
        let startblock = Block {
            id: graph.startblock,
            inputargs: block_inputargs(&vars, &[1, 2]),
            operations: vec![SpaceOperation {
                result: Some(vars[3].clone()),
                kind: OpKind::BinOp {
                    op: "add".to_string(),
                    lhs: vars[1].clone(),
                    rhs: vars[2].clone(),
                    result_ty: ValueType::Int,
                },
            }],
            exitswitch: Some(crate::model::ExitSwitch::LastException),
            exits: vec![
                link_to_returnblock(vec![LinkArg::Value(vars[3].clone())], graph.returnblock),
                crate::model::Link::new_mixed(
                    vec![
                        LinkArg::Value(vars[1].clone()),
                        LinkArg::Value(vars[2].clone()),
                    ],
                    graph.exceptblock,
                    Some(crate::model::exception_exitcase()),
                )
                .extravars(
                    Some(LinkArg::Value(vars[10].clone())),
                    Some(LinkArg::Value(vars[11].clone())),
                ),
            ],
            framestate: None,
            dead: false,
        };
        let returnblock = Block {
            id: graph.returnblock,
            inputargs: block_inputargs(&vars, &[4]),
            operations: vec![],
            exitswitch: None,
            exits: vec![],
            framestate: None,
            dead: false,
        };
        let exceptblock = Block {
            id: graph.exceptblock,
            inputargs: block_inputargs(&vars, &[10, 11]),
            operations: vec![],
            exitswitch: None,
            exits: vec![],
            framestate: None,
            dead: false,
        };
        graph.blocks = vec![startblock, returnblock, exceptblock];

        let output = function_graph_to_flowspace(&graph, &empty_call_registry())
            .expect("guessexception graph assembles");
        let flowspace_graph = output.graph.borrow();
        let startblock = flowspace_graph.startblock.borrow();
        let exc_link = startblock.exits[1].borrow();
        assert_eq!(
            exc_link.args[0].as_ref(),
            exc_link.last_exception.as_ref(),
            "guessexception args[0] is last_exception"
        );
        assert_eq!(
            exc_link.args[1].as_ref(),
            exc_link.last_exc_value.as_ref(),
            "guessexception args[1] is last_exc_value"
        );
    }

    #[test]
    fn function_graph_to_flowspace_raise_implicit_constants_stay_unwrapped() {
        let mut graph = LegacyGraph::new("raise_implicit");
        graph.set_raise_implicit(graph.startblock, "Exception");
        let output = function_graph_to_flowspace(&graph, &empty_call_registry())
            .expect("RaiseImplicit graph assembles");
        let flowspace_graph = output.graph.borrow();
        let startblock = flowspace_graph.startblock.borrow();
        assert!(
            startblock.operations.iter().all(|op| op.opname != "type"),
            "RaiseImplicit.nomoreblocks keeps class Constants"
        );
        let exc_link = startblock.exits[0].borrow();
        assert!(exc_link.last_exception.is_none());
        assert!(matches!(exc_link.args[0], Some(Hlvalue::Constant(_))));
        assert!(matches!(exc_link.args[1], Some(Hlvalue::Constant(_))));
    }

    #[test]
    fn function_graph_to_flowspace_unported_opkind_surfaces_failloud() {
        // A graph carrying a still-fail-loud OpKind
        // (Call::UnsupportedExpr — a frontend coverage gap that
        // `front::mir` must classify before the rtyper sees it) must
        // surface that op's translate_op error from inside Pass 2, not
        // silently emit a partial graph.
        let mut graph = LegacyGraph::new("unported_op");
        let vars = mint_vars(&mut graph, 4); // vars[0..4]
        let inputargs = block_inputargs(&vars, &[1]);
        let arg_var = vars[1].clone();
        let startblock = Block {
            id: graph.startblock,
            inputargs,
            operations: vec![SpaceOperation {
                result: Some(vars[2].clone()),
                kind: OpKind::Call {
                    target: crate::model::CallTarget::UnsupportedExpr,
                    args: crate::model::call_args(vec![arg_var]),
                    result_ty: ValueType::Int,
                },
            }],
            exitswitch: None,
            exits: vec![link_to_returnblock(
                vec![LinkArg::Value(vars[2].clone())],
                graph.returnblock,
            )],
            framestate: None,
            dead: false,
        };
        let returnblock = Block {
            id: graph.returnblock,
            inputargs: block_inputargs(&vars, &[3]),
            operations: vec![],
            exitswitch: None,
            exits: vec![],
            framestate: None,
            dead: false,
        };
        graph.blocks = vec![startblock, returnblock];

        let err = function_graph_to_flowspace(&graph, &empty_call_registry())
            .expect_err("unported OpKind must surface as TyperError");
        let msg = format!("{err}");
        assert!(
            msg.contains("UnsupportedExpr") && msg.contains("front::mir"),
            "unported-op error must propagate translate_op's fail-loud message, got: {msg}"
        );
    }

    #[test]
    fn function_graph_to_flowspace_skips_unreachable_raise_block() {
        // A predecessor-less unwind block carrying `set_raise`'s orphan
        // `[etype, evalue]` Link.args — the MIR lowering shape left
        // behind when every inbound `on_unwind` edge is dropped — must
        // not reject the graph: only the reachable closure is
        // converted, mirroring upstream `iterblocks` (a flowspace
        // graph cannot contain unreachable blocks at all).
        let (mut legacy, _vars) = legacy_minimal_identity_return_graph();
        let orphan_etype = legacy.alloc_value_var();
        let orphan_evalue = legacy.alloc_value_var();
        let exceptblock = legacy.exceptblock;
        legacy.blocks.push(Block {
            id: BlockId(3),
            inputargs: vec![],
            operations: vec![],
            exitswitch: None,
            exits: vec![crate::model::Link::new_mixed(
                vec![LinkArg::Value(orphan_etype), LinkArg::Value(orphan_evalue)],
                exceptblock,
                None,
            )],
            framestate: None,
            dead: false,
        });

        let output = function_graph_to_flowspace(&legacy, &empty_call_registry())
            .expect("unreachable raise block must not reject the graph");
        // start → return only; the orphan block was never converted.
        assert_eq!(
            output.graph.borrow().iterblocks().len(),
            2,
            "converted graph must contain exactly the reachable closure"
        );
    }

    #[test]
    fn function_graph_to_flowspace_rejects_reachable_orphan_raise_args() {
        // A *reachable* block whose exception-link args are defined by
        // no inputarg and no op result must still fail loud — the
        // reachable-closure conversion does not relax SSA-definedness.
        let mut legacy = LegacyGraph::new("reachable_orphan_raise");
        let vars = mint_vars(&mut legacy, 9);
        let orphan_etype = vars[7].clone();
        let orphan_evalue = vars[8].clone();
        let exceptblock = legacy.exceptblock;
        let startblock = Block {
            id: legacy.startblock,
            inputargs: block_inputargs(&vars, &[1]),
            operations: vec![],
            exitswitch: None,
            exits: vec![crate::model::Link::new_mixed(
                vec![LinkArg::Value(orphan_etype), LinkArg::Value(orphan_evalue)],
                exceptblock,
                None,
            )],
            framestate: None,
            dead: false,
        };
        let returnblock = Block {
            id: legacy.returnblock,
            inputargs: block_inputargs(&vars, &[1]),
            operations: vec![],
            exitswitch: None,
            exits: vec![],
            framestate: None,
            dead: false,
        };
        legacy.blocks = vec![startblock, returnblock];

        let err = function_graph_to_flowspace(&legacy, &empty_call_registry())
            .expect_err("reachable orphan raise args must stay fail-loud");
        let msg = format!("{err}");
        assert!(
            msg.contains("undefined operand"),
            "reachable orphan must keep the operand-definedness error, got: {msg}"
        );
    }

    #[test]
    fn opkind_variant_name_covers_core_variants() {
        // Sanity: variant_name maps each core OpKind to a stable string.
        // Any new OpKind variant added without a corresponding arm here
        // surfaces as "<unknown OpKind variant>" in fail-loud messages,
        // which prompts the developer to extend this table.
        assert_eq!(opkind_variant_name(&OpKind::ConstInt(0)), "ConstInt");
        assert_eq!(opkind_variant_name(&OpKind::ConstFloat(0)), "ConstFloat");
        assert_eq!(
            opkind_variant_name(&OpKind::Input {
                name: "x".into(),
                ty: ValueType::Int,
                class_root: None,
                param: None,
            }),
            "Input"
        );
        assert_eq!(
            opkind_variant_name(&OpKind::New {
                owner: "PlainObject".into(),
                owner_id: None,
            }),
            "New"
        );
        assert_eq!(
            opkind_variant_name(&OpKind::NewWithVtable {
                owner: "TypedObject".into(),
                vtable: 1,
            }),
            "NewWithVtable"
        );
    }

    #[test]
    fn translate_op_accepts_both_boxing_allocation_variants() {
        let registry = empty_call_registry();
        registry
            .bookkeeper()
            .set_struct_fields(Rc::new(crate::front::StructFieldRegistry {
                fields: HashMap::<String, Vec<crate::front::semantic::FieldRow>>::from([
                    ("PlainObject".to_string(), vec![]),
                    ("TypedObject".to_string(), vec![]),
                ])
                .into(),
                ..crate::front::StructFieldRegistry::default()
            }));
        let mut graph = LegacyGraph::new("allocation_variants_fixture");

        for kind in [
            OpKind::New {
                owner: "PlainObject".into(),
                owner_id: None,
            },
            OpKind::NewWithVtable {
                owner: "TypedObject".into(),
                vtable: 1,
            },
        ] {
            let result = graph.alloc_value_var();
            let value_map = HashMap::from([(result.clone(), Hlvalue::Variable(Variable::new()))]);
            let translated = translate_op(
                &SpaceOperation {
                    result: Some(result),
                    kind,
                },
                &value_map,
                &registry,
            )
            .expect("both allocation variants must reach the rtyper as a typed constructor");
            assert_eq!(translated.len(), 1);
            assert_eq!(translated[0].opname, "simple_call");
            let crate::flowspace::model::Hlvalue::Constant(ref callable) = translated[0].args[0]
            else {
                panic!("allocation callable must be a Constant");
            };
            let crate::flowspace::model::ConstValue::HostObject(ref host) = callable.value else {
                panic!("allocation callable must be a HostObject");
            };
            assert_eq!(
                host.qualname(),
                "rpython.rlib.objectmodel.instantiate",
                "New/NewWithVtable allocate through objectmodel.instantiate"
            );
        }
    }

    /// The prebuilt-constant-array define-op (`front::mir`'s
    /// `__const_int_array` synthetic Call) is recognized, decodes to its
    /// baked integer list, and pre-folds to a `Constant(List)` the same
    /// way `__str_const` folds to `Constant(ByteStr)` — so `translate_op`
    /// emits nothing and the slot carries the prebuilt list constant.
    #[test]
    fn const_int_array_define_folds_to_list_constant() {
        use crate::model::CallTarget;

        let define = OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: vec![
                    "__const_int_array".to_string(),
                    "0".to_string(),
                    "2".to_string(),
                    "-3".to_string(),
                ],
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: Vec::new(),
            result_ty: ValueType::Ref(None),
        };
        assert!(is_const_int_array_define(&define));
        assert_eq!(
            const_int_array_items(&define),
            Some(vec![
                ConstValue::Int(0),
                ConstValue::Int(2),
                ConstValue::Int(-3),
            ])
        );

        let op = SpaceOperation {
            result: Some(Variable::new()),
            kind: define,
        };
        // `translate_op` emits no FlowspaceOp — the pre-pass owns the slot.
        assert!(
            translate_op(&op, &HashMap::new(), &empty_call_registry())
                .expect("const-array define translates")
                .is_empty()
        );
        // The pre-pass folds the define to the prebuilt list constant.
        match legacy_const_define_hlvalue(&op, None).expect("const-array define folds") {
            Some(Hlvalue::Constant(c)) => assert_eq!(
                c.value,
                ConstValue::List(Arc::new(vec![
                    ConstValue::Int(0),
                    ConstValue::Int(2),
                    ConstValue::Int(-3),
                ]))
            ),
            other => panic!("expected Constant(List), got {other:?}"),
        }

        // A `__str_const` call and an ordinary path are not mistaken for it.
        let str_const = OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: vec!["__str_const".to_string(), "hi".to_string()],
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: Vec::new(),
            result_ty: ValueType::Ref(None),
        };
        assert!(!is_const_int_array_define(&str_const));
    }

    #[test]
    fn const_str_array_define_folds_to_list_constant() {
        use crate::model::CallTarget;

        let define = OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: vec![
                    "__const_str_array".to_string(),
                    "re.TEMPLATE".to_string(),
                    "re.IGNORECASE".to_string(),
                ],
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: Vec::new(),
            result_ty: ValueType::Ref(None),
        };
        assert!(is_const_str_array_define(&define));
        assert!(is_const_prebuilt_array_define(&define));
        assert!(!is_const_int_array_define(&define));
        assert_eq!(
            const_str_array_items(&define),
            Some(vec![
                ConstValue::ByteStr(b"re.TEMPLATE".to_vec()),
                ConstValue::ByteStr(b"re.IGNORECASE".to_vec()),
            ])
        );

        let op = SpaceOperation {
            result: Some(Variable::new()),
            kind: define,
        };
        assert!(
            translate_op(&op, &HashMap::new(), &empty_call_registry())
                .expect("const-str-array define translates")
                .is_empty()
        );
        match legacy_const_define_hlvalue(&op, None).expect("const-str-array define folds") {
            Some(Hlvalue::Constant(c)) => assert_eq!(
                c.value,
                ConstValue::List(Arc::new(vec![
                    ConstValue::ByteStr(b"re.TEMPLATE".to_vec()),
                    ConstValue::ByteStr(b"re.IGNORECASE".to_vec()),
                ]))
            ),
            other => panic!("expected Constant(List), got {other:?}"),
        }
    }

    #[test]
    fn fn_const_define_is_constant_carrier() {
        use crate::model::CallTarget;

        let registry = empty_call_registry();
        let key = crate::translator::rtyper::call_registry::FunctionPathKey::from_segments([
            "module", "function",
        ]);
        let func = crate::flowspace::model::GraphFunc::new(
            "function",
            Constant::new(ConstValue::Dict(Default::default())),
        );
        let ret = Variable::new();
        ret.annotation.replace(Some(Rc::new(
            crate::annotator::model::SomeValue::Impossible,
        )));
        ret.set_concretetype(Some(
            crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Void,
        ));
        let startblock = crate::flowspace::model::Block::shared(vec![]);
        let pygraph = Rc::new(crate::flowspace::pygraph::PyGraph {
            graph: Rc::new(RefCell::new(
                crate::flowspace::model::FunctionGraph::with_return_var(
                    "function",
                    startblock,
                    Hlvalue::Variable(ret),
                ),
            )),
            func,
            signature: RefCell::new(crate::flowspace::argument::Signature::new(
                Vec::<String>::new(),
                None,
                None,
            )),
            defaults: RefCell::new(Some(Vec::new())),
            access_directly: std::cell::Cell::new(false),
        });
        registry.register_callee(
            key.clone(),
            crate::flowspace::argument::Signature::new(Vec::<String>::new(), None, None),
            pygraph,
        );

        let define = OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: vec![
                    crate::model::FN_CONST_HEAD.to_string(),
                    "module".to_string(),
                    "function".to_string(),
                ],
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: Vec::new(),
            result_ty: ValueType::Int,
        };
        assert!(is_fn_const_define(&define));
        assert!(!crate::model::is_str_const_define(&define));
        assert!(!is_const_int_array_define(&define));

        let op = SpaceOperation {
            result: Some(Variable::new()),
            kind: define.clone(),
        };
        assert!(
            translate_op(&op, &HashMap::new(), &empty_call_registry())
                .expect("fn const define translates")
                .is_empty()
        );
        match legacy_const_define_hlvalue(&op, Some(&registry)).expect("fn const define folds") {
            Some(Hlvalue::Constant(c)) => {
                let entry = registry
                    .lookup_with_leaf_match(&key)
                    .expect("registered callee");
                let ConstValue::HostObject(ref host) = c.value else {
                    panic!(
                        "fn const folds to CallRegistry host_object, got {:?}",
                        c.value
                    );
                };
                assert_eq!(
                    host, &entry.host_object,
                    "__fn_const HostObject is the registry pyobj"
                );
                assert!(matches!(
                    c.concretetype,
                    Some(crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Ptr(_))
                ));
                let s = registry
                    .bookkeeper()
                    .immutablevalue(&c.value)
                    .expect("host_object annotates");
                match s {
                    crate::annotator::model::SomeValue::PBC(pbc) => {
                        assert_eq!(pbc.descriptions.len(), 1);
                        assert_eq!(
                            pbc.descriptions.values().next().unwrap().kind(),
                            crate::annotator::model::DescKind::Function
                        );
                        assert_eq!(
                            pbc.descriptions.keys().next().copied(),
                            Some(
                                crate::annotator::description::DescEntry::function(
                                    entry.function_desc.clone()
                                )
                                .desc_key()
                            )
                        );
                    }
                    other => panic!("expected function SomePBC, got {other:?}"),
                }
            }
            other => panic!("expected HostObject function-PBC Constant, got {other:?}"),
        }

        let mut legacy = LegacyGraph::new("fn_const_carrier");
        let carrier = legacy.alloc_value_var();
        let startblock = Block {
            id: legacy.startblock,
            inputargs: vec![],
            operations: vec![SpaceOperation {
                result: Some(carrier.clone()),
                kind: define,
            }],
            exitswitch: None,
            exits: vec![link_to_returnblock(
                vec![LinkArg::Value(carrier.clone())],
                legacy.returnblock,
            )],
            framestate: None,
            dead: false,
        };
        let returnblock = Block {
            id: legacy.returnblock,
            inputargs: vec![carrier.clone()],
            operations: vec![],
            exitswitch: None,
            exits: vec![],
            framestate: None,
            dead: false,
        };
        legacy.blocks = vec![startblock, returnblock];

        let output = function_graph_to_flowspace(&legacy, &registry)
            .expect("fn const carrier graph converts");
        assert_eq!(
            output.constant_concretetypes.get(&carrier),
            Some(&crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Signed),
            "legacy/codewriter carrier type must stay Int/Signed"
        );
        assert_eq!(
            carrier.concretetype(),
            Some(crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Signed),
            "legacy Variable cell must stay Int/Signed"
        );
    }

    #[test]
    fn profilefunc_family_fn_const_folds_to_hostobject_not_llptr() {
        use crate::flowspace::argument::Signature;
        use crate::flowspace::model::GraphFunc;
        use crate::model::CallTarget;

        struct RestoreFamily;
        impl Drop for RestoreFamily {
            fn drop(&mut self) {
                crate::profilefunc_family::register_profilefunc_family(Vec::new(), Vec::new());
            }
        }
        let _restore = RestoreFamily;

        let registry = Rc::new(empty_call_registry());
        let family_key =
            crate::translator::rtyper::call_registry::FunctionPathKey::from_segments(["hook_a"]);
        let empty_sig = Signature::new(Vec::<String>::new(), None, None);
        let family_entry = registry.get_or_register(family_key, empty_sig.clone());
        crate::profilefunc_family::register_profilefunc_family(
            vec!["hook_a".into(), "hook_b".into()],
            vec!["ProfileFunc".into()],
        );
        let globals = Rc::downgrade(&registry);
        registry.set_getdesc(Rc::new(move |key| {
            let registry = globals.upgrade()?;
            let [name] = key.segments() else {
                return None;
            };
            if name != "hook_b" {
                return None;
            }
            let graph_func = GraphFunc::new(
                key.name().to_string(),
                Constant::new(ConstValue::Dict(std::sync::Arc::new(
                    indexmap::IndexMap::new(),
                ))),
            );
            Some(registry.get_or_register_with_func(key.clone(), empty_sig.clone(), graph_func))
        }));
        registry.intern_profilefunc_family();
        let SomeValue::PBC(pbc) = registry.bookkeeper().profilefunc_pbc_or_none() else {
            panic!("interned family must be a PBC of FunctionDescs");
        };
        assert_eq!(
            pbc.descriptions.len(),
            2,
            "declared family member is interned on first lookup"
        );

        let family_define = OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: vec![
                    crate::model::FN_CONST_HEAD.to_string(),
                    "hook_a".to_string(),
                ],
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: Vec::new(),
            result_ty: ValueType::Int,
        };
        let family_op = SpaceOperation {
            result: Some(Variable::new()),
            kind: family_define,
        };
        match legacy_const_define_hlvalue(&family_op, Some(registry.as_ref()))
            .expect("family fn const folds")
        {
            Some(Hlvalue::Constant(c)) => {
                assert_eq!(
                    c.value,
                    ConstValue::HostObject(family_entry.host_object.clone()),
                    "setllprofile stores a FunctionDesc, not getfunctionptr"
                );
            }
            other => panic!("expected HostObject FunctionDesc, got {other:?}"),
        }
    }

    #[test]
    fn type_parameter_enum_instantiation_is_known_for_discriminant() {
        // Generic `Option<v0>::branch` seeds the Option template so
        // getattr `__discriminant` is a class field (`rclass.py`
        // `ClassRepr.getclsfield`). Concrete `Option<PyObject>` stays
        // unknown here: that seed union-fails closure `call_once`.
        let mut reg = crate::front::StructFieldRegistry::default();
        reg.fields.insert(
            "option::Option".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        assert!(reg.is_enum_base("option::Option"));
        assert!(split_struct_template_rows_known(&reg, "option::Option<v0>"));
        assert!(split_struct_template_rows_known(
            &reg,
            "core::option::Option<v0>"
        ));
        assert!(!split_struct_template_rows_known(
            &reg,
            "option::Option<PyObject>"
        ));
        assert!(!split_struct_template_rows_known(
            &reg,
            "option::Option<fn() -> ()>"
        ));
    }

    fn synth_e_hint() -> crate::front::llbc_hints::ExceptionClassHint {
        crate::front::llbc_hints::ExceptionClassHint::new(
            "synth::E",
            "C(B)",
            ["A", "B", "C", "D"]
                .into_iter()
                .map(str::to_string)
                .collect(),
        )
    }

    fn unwind_panic_text(payload: Box<dyn std::any::Any + Send>) -> String {
        match payload.downcast::<String>() {
            Ok(text) => *text,
            Err(payload) => match payload.downcast::<&str>() {
                Ok(text) => (*text).to_string(),
                Err(_) => panic!("panic payload was not a string"),
            },
        }
    }

    struct ClearStructOrigins;

    impl Drop for ClearStructOrigins {
        fn drop(&mut self) {
            majit_ir::descr::register_struct_origins(HashMap::new());
        }
    }

    #[test]
    fn marked_exception_variant_ctor_instantiates_the_minted_class() {
        let bk = Rc::new(Bookkeeper::new());
        bk.mint_exception_class_hierarchies(&[synth_e_hint()]);
        let registry = CallRegistry::new(Rc::clone(&bk));
        for (name, tag, class_name) in [
            ("A", 0i64, "synth::E::A"),
            ("B", 1, "synth::E::B"),
            ("C", 2, "synth::E::C"),
            ("D", 3, "synth::E::D"),
        ] {
            let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
            let mut graph = LegacyGraph::new("marked_ctor");
            let vars = mint_vars(&mut graph, 2);
            value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
            let op = SpaceOperation {
                result: Some(vars[1].clone()),
                kind: OpKind::Call {
                    target: crate::model::CallTarget::synthetic_transparent_enum_variant_ctor(
                        vec!["synth::E".to_string()],
                        name,
                        tag,
                    ),
                    args: crate::model::call_args(Vec::new()),
                    result_ty: ValueType::Ref(Some(format!("synth::E::{name}"))),
                },
            };
            let translated =
                translate_op(&op, &value_map, &registry).expect("marked ctor instantiates");
            assert_eq!(translated.len(), 1, "{name}");
            assert_eq!(translated[0].opname, "simple_call", "{name}");
            let [
                Hlvalue::Constant(Constant {
                    value: ConstValue::HostObject(ref callable),
                    ..
                }),
                Hlvalue::Constant(Constant {
                    value: ConstValue::HostObject(ref class),
                    ..
                }),
            ] = translated[0].args[..]
            else {
                panic!("{name}: expected simple_call(instantiate, class)");
            };
            assert_eq!(callable.qualname(), "rpython.rlib.objectmodel.instantiate");
            assert!(class.is_class(), "{name}");
            assert_eq!(class.qualname(), class_name);
            let expected = bk
                .exception_class_variant("synth::E", name)
                .unwrap_or_else(|| panic!("{name} class"));
            let pbc = bk
                .immutablevalue(&ConstValue::HostObject(class.clone()))
                .unwrap_or_else(|err| panic!("{name} class annotation: {err}"));
            let kwds: HashMap<String, Option<SomeValue>> = HashMap::new();
            let annotated =
                crate::annotator::builtin::robjmodel_instantiate(&bk, &[Some(pbc)], &kwds)
                    .unwrap_or_else(|err| panic!("{name} instantiate: {err}"));
            let SomeValue::Instance(inst) = annotated else {
                panic!("{name} instantiate is SomeInstance, got {annotated:?}");
            };
            let got = inst
                .classdef
                .as_ref()
                .unwrap_or_else(|| panic!("{name} instance classdef"));
            assert!(
                Rc::ptr_eq(got, &expected),
                "{name} instance is the minted variant class"
            );
        }
    }

    #[test]
    fn class_constref_resolves_the_interned_exception_class() {
        let bk = Rc::new(Bookkeeper::new());
        bk.mint_exception_class_hierarchies(&[synth_e_hint()]);
        let registry = CallRegistry::new(Rc::clone(&bk));
        let interned = {
            let classdef = bk.exception_class_variant("synth::E", "A").expect("EA");
            let borrowed = classdef.borrow();
            borrowed.classdesc.borrow().pyobj.clone()
        };
        let operand = HostObject::new_class("synth::E::A", Vec::new());
        let op = SpaceOperation {
            result: Some(Variable::new()),
            kind: OpKind::ConstRef(operand.clone()),
        };
        let hl = super::legacy_const_define_hlvalue(&op, Some(&registry))
            .expect("const define")
            .expect("class ConstRef");
        let Hlvalue::Constant(constant) = hl else {
            panic!("class ConstRef is a constant, got {hl:?}");
        };
        let ConstValue::HostObject(host) = constant.value else {
            panic!("expected host, got {:?}", constant.value);
        };
        assert_eq!(host, interned);
        assert_ne!(host, operand);

        let missing = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = super::legacy_const_define_hlvalue(&op, None);
        }));
        let message = unwind_panic_text(missing.expect_err("missing registry panics"));
        assert!(
            message.contains("class ConstRef `synth::E::A` requires a CallRegistry"),
            "{message}"
        );

        let unknown = SpaceOperation {
            result: Some(Variable::new()),
            kind: OpKind::ConstRef(HostObject::new_class("NotMinted", Vec::new())),
        };
        let missing = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = super::legacy_const_define_hlvalue(&unknown, Some(&registry));
        }));
        let message = unwind_panic_text(missing.expect_err("unknown class panics"));
        assert!(
            message.contains("class ConstRef `NotMinted` is not an interned class"),
            "{message}"
        );

        let instance = SpaceOperation {
            result: Some(Variable::new()),
            kind: OpKind::ConstRef(HostObject::new_instance(interned, Vec::new())),
        };
        let none = super::legacy_const_define_hlvalue(&instance, Some(&registry))
            .expect("instance ConstRef");
        assert!(none.is_none());
    }

    fn flag_item(name: &[u8], bits: u64) -> PrebuiltConst {
        PrebuiltConst::Struct {
            class_root: "bitflags::traits::Flag".to_string(),
            fields: vec![
                ("name".to_string(), PrebuiltConst::ByteStr(name.to_vec())),
                ("value".to_string(), PrebuiltConst::UInt(bits)),
            ],
        }
    }

    fn flag_list_value() -> PrebuiltConst {
        PrebuiltConst::List(vec![
            flag_item(b"PREFIX", 1),
            flag_item(b"LITERAL", 2),
            flag_item(b"CHARSET", 4),
        ])
    }

    fn const_prebuilt_op(key: PrebuiltGlobalKey, value: PrebuiltConst) -> SpaceOperation {
        SpaceOperation {
            result: Some(Variable::new()),
            kind: OpKind::ConstPrebuilt {
                key,
                value: Arc::new(value),
            },
        }
    }

    fn hlvalue_const(hl: Option<Hlvalue>) -> Constant {
        match hl {
            Some(Hlvalue::Constant(c)) => c,
            other => panic!("expected Constant, got {other:?}"),
        }
    }

    fn list_arc(value: &ConstValue) -> &Arc<Vec<ConstValue>> {
        match value {
            ConstValue::List(items) => items,
            other => panic!("expected List, got {other:?}"),
        }
    }

    fn host_object(value: &ConstValue) -> &HostObject {
        match value {
            ConstValue::HostObject(host) => host,
            other => panic!("expected HostObject, got {other:?}"),
        }
    }

    #[test]
    fn prebuilt_global_materializes_once_per_key() {
        let registry = empty_call_registry();
        let key = PrebuiltGlobalKey {
            crate_name: "sre_engine".to_string(),
            def_id: 24413,
        };
        let other_key = PrebuiltGlobalKey {
            crate_name: "sre_engine".to_string(),
            def_id: 24414,
        };
        let op_a = const_prebuilt_op(key.clone(), flag_list_value());
        let op_b = const_prebuilt_op(key.clone(), flag_list_value());
        let op_c = const_prebuilt_op(other_key, flag_list_value());

        assert_eq!(opkind_variant_name(&op_a.kind), "ConstPrebuilt");
        assert!(!op_canraise(&op_a.kind));
        assert!(
            translate_op(&op_a, &HashMap::new(), &registry)
                .expect("ConstPrebuilt define translates")
                .is_empty()
        );

        let missing = legacy_const_define_hlvalue(&op_a, None).expect_err("registry required");
        let missing_msg = format!("{missing}");
        assert!(
            missing_msg.contains("sre_engine") && missing_msg.contains("24413"),
            "missing registry names the global key, got: {missing_msg}"
        );

        let a = hlvalue_const(
            legacy_const_define_hlvalue(&op_a, Some(&registry)).expect("first materialize"),
        );
        let b = hlvalue_const(
            legacy_const_define_hlvalue(&op_b, Some(&registry)).expect("second materialize"),
        );
        let c = hlvalue_const(
            legacy_const_define_hlvalue(&op_c, Some(&registry)).expect("other-key materialize"),
        );
        let list_a = list_arc(&a.value);
        let list_b = list_arc(&b.value);
        let list_c = list_arc(&c.value);
        assert!(
            Arc::ptr_eq(list_a, list_b),
            "same key keeps the List Arc identity"
        );
        assert!(
            !Arc::ptr_eq(list_a, list_c),
            "a different key allocates a distinct List Arc"
        );
        assert_eq!(list_a.len(), 3);
        assert_eq!(
            host_object(&list_a[0]),
            host_object(&list_b[0]),
            "same key keeps element HostObject identity"
        );
        assert_ne!(
            host_object(&list_a[0]),
            host_object(&list_c[0]),
            "a different key allocates distinct element HostObjects"
        );
    }

    #[test]
    fn prebuilt_struct_list_annotates_as_list_of_instances() {
        let registry = empty_call_registry();
        let key = PrebuiltGlobalKey {
            crate_name: "sre_engine".to_string(),
            def_id: 24413,
        };
        let op = const_prebuilt_op(key, flag_list_value());
        let constant =
            hlvalue_const(legacy_const_define_hlvalue(&op, Some(&registry)).expect("materialize"));
        let s = registry
            .bookkeeper()
            .immutableconstant(&constant)
            .expect("immutableconstant");
        let SomeValue::List(list) = s else {
            panic!("expected SomeList, got {s:?}");
        };
        let item = list.listdef.s_value();
        let SomeValue::Instance(inst) = &item else {
            panic!("list item is SomeInstance, got {item:?}");
        };
        let classdef = inst
            .classdef
            .as_ref()
            .unwrap_or_else(|| panic!("SomeInstance classdef"));
        let interned = registry
            .bookkeeper()
            .intern_class_by_qualname("bitflags::traits::Flag");
        assert_eq!(
            classdef.borrow().classdesc.borrow().pyobj,
            interned,
            "struct class is intern_class_by_qualname of the class root"
        );
        // `see_instance` records instance fields in `attr_sources`;
        // `find_attribute` (`locate_attribute`) generalizes them into
        // `ClassDef.attrs` — the same path InstanceRepr later reads.
        let name_s = crate::annotator::classdesc::ClassDef::find_attribute(classdef, "name")
            .expect("name field");
        let value_s = crate::annotator::classdesc::ClassDef::find_attribute(classdef, "value")
            .expect("value field");
        assert!(
            matches!(name_s, SomeValue::String(_)),
            "name annotates as SomeString, got {name_s:?}"
        );
        assert!(
            matches!(value_s, SomeValue::Integer(_)),
            "value annotates as SomeInteger, got {value_s:?}"
        );
        let attrs = classdef.borrow();
        assert!(
            attrs.attrs.contains_key("name"),
            "classdef has name: {:?}",
            attrs.attrs.keys().collect::<Vec<_>>()
        );
        assert!(
            attrs.attrs.contains_key("value"),
            "classdef has value: {:?}",
            attrs.attrs.keys().collect::<Vec<_>>()
        );
    }

    #[test]
    fn prebuilt_scalar_fields_convert() {
        use crate::annotator::annrpython::RPythonAnnotator;
        use crate::translator::rtyper::rclass::{Flavor, getinstancerepr};
        use crate::translator::rtyper::rlist::FixedSizeListRepr;
        use crate::translator::rtyper::rmodel::Repr;
        use crate::translator::rtyper::rtyper::RPythonTyper;

        let registry = empty_call_registry();
        let key = PrebuiltGlobalKey {
            crate_name: "sre_engine".to_string(),
            def_id: 1,
        };
        let op = const_prebuilt_op(
            key,
            PrebuiltConst::List(vec![flag_item(b"PREFIX", 1), flag_item(b"LITERAL", 2)]),
        );
        let constant =
            hlvalue_const(legacy_const_define_hlvalue(&op, Some(&registry)).expect("materialize"));
        let s = registry
            .bookkeeper()
            .immutableconstant(&constant)
            .expect("immutableconstant");
        let SomeValue::List(list) = s else {
            panic!("expected SomeList, got {s:?}");
        };
        let item = list.listdef.s_value();
        let SomeValue::Instance(inst) = &item else {
            panic!("list item is SomeInstance, got {item:?}");
        };
        let classdef = inst
            .classdef
            .as_ref()
            .unwrap_or_else(|| panic!("SomeInstance classdef"))
            .clone();

        let ann = RPythonAnnotator::new(None, None, Some(registry.bookkeeper().clone()), false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata");
        let inst_repr =
            getinstancerepr(&rtyper, Some(&classdef), Flavor::Gc).expect("getinstancerepr");
        Repr::setup(inst_repr.as_ref() as &dyn Repr).expect("setup InstanceRepr");
        rtyper.call_all_setups().expect("call_all_setups");
        crate::translator::rtyper::normalizecalls::assign_inheritance_ids(&ann);

        let items = list_arc(&constant.value);
        let converted = (inst_repr.as_ref() as &dyn Repr)
            .convert_const(&items[0])
            .expect("instance convert_const");
        let ConstValue::LLPtr(p) = &converted.value else {
            panic!("instance convert_const is LLPtr, got {:?}", converted.value);
        };
        assert!(p.nonzero(), "instance convert_const is a non-null pointer");

        let item_repr: Arc<dyn Repr> = inst_repr.clone();
        let list_repr = FixedSizeListRepr::new(&rtyper, item_repr).expect("FixedSizeListRepr");
        let list_c = list_repr
            .convert_const(&constant.value)
            .expect("FixedSizeListRepr::convert_const");
        let ConstValue::LLPtr(arr) = &list_c.value else {
            panic!("list convert_const is LLPtr, got {:?}", list_c.value);
        };
        assert!(arr.nonzero(), "list convert_const is a non-null array");
        assert_eq!(arr.len().expect("array length"), items.len());
        let _keep = ann;
    }

    #[test]
    fn derive_subject_inputcells_seeds_marked_enum_as_the_base_class() {
        let _origins = crate::test_support::register_struct_origins_serialized(HashMap::new());
        let _clear = ClearStructOrigins;
        let bk = Rc::new(Bookkeeper::new());
        bk.mint_exception_class_hierarchies(&[synth_e_hint()]);
        let mut origins = HashMap::new();
        origins.insert("E".to_string(), "synth".to_string());
        majit_ir::descr::register_struct_origins(origins);

        let mut graph = LegacyGraph::new("take_e");
        let entry = graph.startblock;
        let cell = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "e".to_string(),
                    ty: ValueType::Ref(Some("E".to_string())),
                    class_root: Some("E".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, cell);
        let cells = derive_subject_inputcells(&graph, Some(&bk))
            .expect("marked enum input seeds the base class");
        let SomeValue::Instance(inst) = &cells[0] else {
            panic!("input is SomeInstance, got {:?}", cells[0]);
        };
        let classdef = inst.classdef.as_ref().expect("base classdef");
        let by_leaf = bk.exception_class_base("E").expect("origin leaf");
        let by_path = bk.exception_class_base("synth::E").expect("stored path");
        assert!(Rc::ptr_eq(classdef, &by_leaf));
        assert!(Rc::ptr_eq(classdef, &by_path));
    }

    #[test]
    fn translate_op_method_lowers_to_getattr_and_simple_call() {
        let mut value_map: HashMap<Variable, Hlvalue> = HashMap::new();
        let mut graph = LegacyGraph::new("call_classify");
        let vars = mint_vars(&mut graph, 3);
        value_map.insert(vars[0].clone(), Hlvalue::Variable(Variable::new()));
        value_map.insert(vars[1].clone(), Hlvalue::Variable(Variable::new()));
        let op = SpaceOperation {
            result: Some(vars[1].clone()),
            kind: OpKind::Call {
                target: crate::model::CallTarget::method("classify", Some("E".to_string())),
                args: crate::model::call_args(vec![vars[0].clone()]),
                result_ty: ValueType::Unsigned,
            },
        };
        let translated =
            translate_op(&op, &value_map, &empty_call_registry()).expect("method call lowers");
        let names: Vec<_> = translated.iter().map(|op| op.opname.as_str()).collect();
        assert_eq!(names, ["getattr", "simple_call"]);
    }
}
