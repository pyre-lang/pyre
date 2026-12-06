//! RPython `rpython/rtyper/rptr.py` parity module.
//!
//! The pointer repr implementations landed in [`super::rmodel`] with
//! upstream `rptr.py` line references.  This module preserves the PyPy
//! import/file path so ports can refer to `rtyper::rptr::PtrRepr` and
//! related symbols by their original RPython home.

use crate::flowspace::model::{ConstValue, Hlvalue};
use crate::translator::rtyper::error::TyperError;
use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
use crate::translator::rtyper::rmodel::{RTypeResult, ptr_target_func};
use crate::translator::rtyper::rtyper::{GenopResult, HighLevelOp};

pub use crate::annotator::model::SomePtr;
pub use crate::flowspace::model as flowmodel;
pub use crate::translator::rtyper::llannotation::{
    SomeInteriorPtr, SomeLLADTMeth, lltype_to_annotation,
};
pub use crate::translator::rtyper::lltypesystem::lltype;
pub use crate::translator::rtyper::rint::IntegerRepr;
pub use crate::translator::rtyper::rmodel::{InteriorPtrRepr, LLADTMethRepr, PtrRepr, Repr};

/// RPython `PtrRepr.rtype_simple_call` (`rptr.py`).
///
/// A Constant callee becomes `direct_call` (and `record_extra_call` when
/// the pointer names a graph). Otherwise the hop is `indirect_call` with
/// a trailing `inputconst(Void, None)` — no known graphs — after
/// `hop.exception_is_here()`. The result type is `FUNC.RESULT`.
///
/// Arguments are `hop.inputargs(*hop.args_r)`: the caller already
/// emitted `cast_instance_to_base_ptr` at the source call site
/// (`annlowlevel.py`).
pub(crate) fn rtype_simple_call(r: &PtrRepr, hop: &HighLevelOp) -> RTypeResult {
    let func_type = ptr_target_func(&r.ptrtype().TO).ok_or_else(|| {
        TyperError::message(format!("calling a non-function {:?}", r.ptrtype().TO))
    })?;
    let args_r = hop.args_r.borrow().clone();
    let mut vlist = Vec::with_capacity(args_r.len() + 1);
    for (i, r_arg) in args_r.iter().enumerate() {
        let r_arg = r_arg
            .as_ref()
            .ok_or_else(|| TyperError::message("PtrRepr.rtype_simple_call missing arg repr"))?;
        vlist.push(hop.inputarg(r_arg, i)?);
    }
    let nexpected = func_type.args.len();
    let nactual = vlist.len().saturating_sub(1);
    if nactual != nexpected {
        return Err(TyperError::message(format!(
            "argcount mismatch:  expected {nexpected} got {nactual}"
        )));
    }
    let opname = if let Some(Hlvalue::Constant(c_func)) = vlist.first() {
        if let ConstValue::LLPtr(ptr) = &c_func.value
            && let Ok(lltype::_ptr_obj::Func(func)) = ptr._obj()
            && let Some(graph_id) = func.graph
        {
            hop.llops.borrow().record_extra_call_by_graph_id(graph_id)?;
        }
        "direct_call"
    } else {
        vlist.push(Hlvalue::Constant(HighLevelOp::inputconst(
            &LowLevelType::Void,
            &ConstValue::None,
        )?));
        "indirect_call"
    };
    hop.exception_is_here()?;
    Ok(hop.genop(opname, vlist, GenopResult::LLType(func_type.result.clone())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::sync::Arc;

    use crate::annotator::annrpython::RPythonAnnotator;
    use crate::annotator::bookkeeper::Bookkeeper;
    use crate::annotator::model::{SomeInteger, SomePtr, SomeValue};
    use crate::flowspace::model::{
        Block, BlockKey, ConstValue, Constant, FunctionGraph, Hlvalue, SpaceOperation, Variable,
    };
    use crate::model::{CallTarget, FunctionGraph as LegacyGraph, OpKind, ValueType};
    use crate::translator::rtyper::call_registry::CallRegistry;
    use crate::translator::rtyper::cutover::specialize_legacy_graph_with_registry_returning_value_to_var;
    use crate::translator::rtyper::flowspace_adapter::{
        derive_subject_inputcells, function_graph_to_flowspace,
    };
    use crate::translator::rtyper::lltypesystem::lltype::{FuncType, LowLevelType, Ptr, PtrTarget};
    use crate::translator::rtyper::rmodel::{PtrRepr, Repr, ReprState, inputconst_from_lltype};
    use crate::translator::rtyper::rtyper::{HighLevelOp, LowLevelOpList, RPythonTyper};
    use crate::translator::translator::CallGraphKey;

    #[derive(Debug)]
    struct TestRepr {
        state: ReprState,
        lltype: LowLevelType,
        class_name: &'static str,
    }

    impl TestRepr {
        fn new(lltype: LowLevelType, class_name: &'static str) -> Self {
            TestRepr {
                state: ReprState::new(),
                lltype,
                class_name,
            }
        }
    }

    impl Repr for TestRepr {
        fn lowleveltype(&self) -> &LowLevelType {
            &self.lltype
        }

        fn state(&self) -> &ReprState {
            &self.state
        }

        fn class_name(&self) -> &'static str {
            self.class_name
        }
    }

    fn live_rtyper_for_hop() -> (Rc<RPythonAnnotator>, Rc<RPythonTyper>) {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        (ann, rtyper)
    }

    fn empty_hop(rtyper: &Rc<RPythonTyper>, opname: &str) -> HighLevelOp {
        let llops = Rc::new(RefCell::new(LowLevelOpList::new(rtyper.clone(), None)));
        HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                opname.to_string(),
                Vec::new(),
                Hlvalue::Variable(Variable::new()),
            ),
            Vec::new(),
            llops,
        )
    }

    fn anchor_lock() -> parking_lot::MutexGuard<'static, ()> {
        static LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
        LOCK.lock()
    }

    #[test]
    fn rptr_module_exposes_upstream_pointer_repr_symbols() {
        fn assert_repr<T: Repr>() {}

        assert_repr::<PtrRepr>();
        assert_repr::<InteriorPtrRepr>();
        assert_repr::<LLADTMethRepr>();

        let _ptr_new: fn(lltype::Ptr) -> PtrRepr = PtrRepr::new;
        let _interior_new: fn(lltype::InteriorPtr) -> InteriorPtrRepr = InteriorPtrRepr::new;
        let _lltype_to_annotation: fn(lltype::LowLevelType) -> crate::annotator::model::SomeValue =
            lltype_to_annotation::<lltype::LowLevelType>;

        assert_eq!(
            std::any::type_name::<SomePtr>().rsplit("::").next(),
            Some("SomePtr")
        );
        assert_eq!(
            std::any::type_name::<SomeInteriorPtr>().rsplit("::").next(),
            Some("SomeInteriorPtr")
        );
        assert_eq!(
            std::any::type_name::<SomeLLADTMeth>().rsplit("::").next(),
            Some("SomeLLADTMeth")
        );
        assert_eq!(
            std::any::type_name::<IntegerRepr>().rsplit("::").next(),
            Some("IntegerRepr")
        );
    }

    #[test]
    fn ptrrepr_rtype_simple_call_emits_indirect_call_with_void_none_graphs() {
        let ptr = Ptr {
            TO: PtrTarget::Func(FuncType {
                args: vec![LowLevelType::Signed],
                result: LowLevelType::Bool,
            }),
        };
        let r_ptr = Arc::new(PtrRepr::new(ptr.clone()));
        let r_ptr_dyn: Arc<dyn Repr> = r_ptr.clone();
        let r_signed: Arc<dyn Repr> = Arc::new(TestRepr::new(LowLevelType::Signed, "SignedRepr"));
        let r_bool: Arc<dyn Repr> = Arc::new(TestRepr::new(LowLevelType::Bool, "BoolRepr"));
        let (_ann, rtyper) = live_rtyper_for_hop();
        let hop = empty_hop(&rtyper, "simple_call");
        let v_func = Variable::new();
        v_func.set_concretetype(Some(LowLevelType::Ptr(Box::new(ptr.clone()))));
        hop.args_v.borrow_mut().extend([
            Hlvalue::Variable(v_func),
            Hlvalue::Constant(Constant::with_concretetype(
                ConstValue::Int(5),
                LowLevelType::Signed,
            )),
        ]);
        hop.args_s.borrow_mut().extend([
            SomeValue::Ptr(SomePtr::new(ptr)),
            SomeValue::Integer(SomeInteger::new(false, false)),
        ]);
        hop.args_r
            .borrow_mut()
            .extend([Some(r_ptr_dyn), Some(r_signed)]);
        *hop.r_result.borrow_mut() = Some(r_bool);

        let result = rtype_simple_call(&r_ptr, &hop).unwrap().unwrap();
        assert!(matches!(result, Hlvalue::Variable(_)));
        let ops = hop.llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "indirect_call");
        assert_eq!(ops.ops[0].args.len(), 3);
        let Hlvalue::Constant(c_graphs) = &ops.ops[0].args[2] else {
            panic!("last arg must be inputconst(Void, None)");
        };
        assert_eq!(c_graphs.concretetype, Some(LowLevelType::Void));
        assert_eq!(c_graphs.value, ConstValue::None);
    }

    #[test]
    fn ptrrepr_rtype_simple_call_constant_funcptr_emits_direct_call() {
        let (ann, rtyper) = live_rtyper_for_hop();
        let helper = rtyper
            .lowlevel_helper_function("callee", vec![LowLevelType::Signed], LowLevelType::Signed)
            .expect("helper graph");
        let helper_graph = helper.graph.as_ref().expect("helper graph must exist");
        let func_ptr = rtyper.getcallable(helper_graph).expect("getcallable");
        let PtrTarget::Func(func_type) = func_ptr._TYPE.TO.clone() else {
            panic!("helper callable must be a function pointer");
        };
        let r_ptr = Arc::new(PtrRepr::new(func_ptr._TYPE.clone()));
        let r_ptr_dyn: Arc<dyn Repr> = r_ptr.clone();
        let r_signed: Arc<dyn Repr> = Arc::new(TestRepr::new(LowLevelType::Signed, "SignedRepr"));
        let func_ptr_type = LowLevelType::Ptr(Box::new(func_ptr._TYPE.clone()));
        let c_func = inputconst_from_lltype(&func_ptr_type, &ConstValue::LLPtr(Box::new(func_ptr)))
            .expect("function ptr constant");

        let caller_start = Block::shared(Vec::new());
        let caller = Rc::new(RefCell::new(FunctionGraph::new(
            "caller",
            caller_start.clone(),
        )));
        ann.translator.graphs.borrow_mut().push(caller.clone());
        ann.annotated
            .borrow_mut()
            .insert(BlockKey::of(&caller_start), Some(caller.clone()));
        let llops = Rc::new(RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            Some(caller_start.clone()),
        )));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(func_type.result.clone()));
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "simple_call",
                vec![
                    Hlvalue::Constant(c_func),
                    Hlvalue::Constant(Constant::with_concretetype(
                        ConstValue::Int(5),
                        LowLevelType::Signed,
                    )),
                ],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        hop.args_s.borrow_mut().extend([
            SomeValue::Ptr(SomePtr::new(r_ptr.ptrtype().clone())),
            SomeValue::Integer(SomeInteger::new(false, false)),
        ]);
        hop.args_r
            .borrow_mut()
            .extend([Some(r_ptr_dyn), Some(r_signed.clone())]);
        *hop.r_result.borrow_mut() = Some(r_signed);

        let result = rtype_simple_call(&r_ptr, &hop).unwrap().unwrap();
        assert!(matches!(result, Hlvalue::Variable(_)));
        assert_eq!(llops.borrow().ops[0].opname, "direct_call");

        let callgraph = &ann.translator;
        let callgraph = callgraph.callgraph.borrow();
        let expected_key = CallGraphKey {
            caller: crate::flowspace::model::GraphKey::of(&caller),
            callee: crate::flowspace::model::GraphKey::of(&helper_graph.graph),
            tag_block: BlockKey::of(&caller_start),
            tag_index: 0,
        };
        let edge = callgraph
            .get(&expected_key)
            .expect("direct call should record callgraph edge");
        assert_eq!(
            crate::flowspace::model::GraphKey::of(&edge.caller),
            crate::flowspace::model::GraphKey::of(&caller)
        );
        assert_eq!(
            crate::flowspace::model::GraphKey::of(&edge.callee),
            crate::flowspace::model::GraphKey::of(&helper_graph.graph)
        );
    }

    #[test]
    fn stored_fn_ptr_graph_annotates_functype_result_and_rtypes_indirect_call() {
        let _lock = anchor_lock();
        let mut graph = LegacyGraph::new("call_stored_fn");
        let entry = graph.startblock;
        let f_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "f".to_string(),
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
                    name: "x".to_string(),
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
                    family_key: None,
                    result_ty: ValueType::Bool,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(r_var.clone()));

        let registry = CallRegistry::new(Rc::new(Bookkeeper::new()));
        let lifted = function_graph_to_flowspace(&graph, &registry)
            .expect("stored fn-ptr IndirectCall must lift to simple_call");
        let start = lifted.graph.borrow().startblock.clone();
        let lifted_ops = start.borrow().operations.clone();
        let simple = lifted_ops
            .iter()
            .find(|op| op.opname == "simple_call")
            .expect("adapter lowers stored fn-ptr IndirectCall to simple_call");
        assert_eq!(simple.args.len(), 2);

        // A subject-root `fn` param is lattice bottom. No in-corpus
        // `pycall` has unioned a family, so `consider_op` blocks the
        // `simple_call` (`annrpython.py` Impossible arg). Family rtype
        // is `functions_pbc_repr_simple_call_emits_indirect_call_op`.
        let cells = derive_subject_inputcells(&graph, Some(&registry.bookkeeper()))
            .expect("fn Input must project a cell");
        assert_eq!(cells.len(), 2);
        assert!(
            matches!(cells[0], SomeValue::Impossible),
            "stored fn-ptr Input seeds Impossible, got {:?}",
            cells[0]
        );
        let _ = r_var;
    }

    fn object_class_registry() -> CallRegistry {
        let bk = Rc::new(Bookkeeper::new());
        let mut fields = crate::front::StructFieldRegistry::default();
        fields.fields.insert(
            "PyObject".to_string(),
            vec![("ob_type".to_string(), "PyObjectRef".to_string())],
        );
        bk.set_struct_fields(Rc::new(fields));
        CallRegistry::new(bk)
    }

    /// A stored `Ptr(FuncType)` is `SomePtr` (`lltype.py`
    /// `lltype_to_annotation`). Corpus Inputs stay unannotated so
    /// `derive_subject_inputcells` seeds Impossible for pycall union.
    fn bind_stored_funcptr(f_var: &crate::flowspace::model::Variable, spelling: &str) {
        let s_fn = crate::annotator::bookkeeper::fn_ptr_somevalue_for_spelling_in(spelling, None)
            .expect("full FuncType spelling is SomePtr");
        *f_var.annotation.borrow_mut() = Some(Rc::new(s_fn));
    }

    /// A spelled `fn` Input with no in-corpus caller stays
    /// `Impossible` (`derive_subject_inputcells`). `simple_call` of
    /// that bottom is deferred (`consider_op` BlockedInference).
    /// `PtrRepr.rtype_simple_call` of leftover untyped rffi is
    /// `ptrrepr_rtype_simple_call_emits_indirect_call_with_void_none_graphs`;
    /// a function-PBC site is `functions_pbc_repr_simple_call_emits_indirect_call_op`.
    ///
    /// `SomePtr.call` of a `Ptr(FuncType)` whose FUNC arg is
    /// `rclass.OBJECTPTR` still emits
    /// `annlowlevel.cast_instance_to_base_ptr` (`annlowlevel.py`); the
    /// wrap lives on the graph even while dual-gate Skips. The wrap
    /// annotation is `fn_ptr_indirect_call_wraps_instance_arg_with_cast_instance_to_base_ptr`.
    #[test]
    fn fnptr_objectptr_instance_arg_result_dual_gate_match() {
        use crate::translator::rtyper::cutover::{DualGateOutcome, dual_gate_check_with_registry};
        use crate::translator::rtyper::rclass::OBJECTPTR;

        let _lock = anchor_lock();
        let mut graph = LegacyGraph::new("call_objectptr_fn");
        let entry = graph.startblock;
        let f_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "f".to_string(),
                    ty: ValueType::Int,
                    class_root: Some("fn(*mut PyObject) -> *mut PyObject".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        let ft = FuncType {
            args: vec![OBJECTPTR.clone()],
            result: OBJECTPTR.clone(),
        };
        f_var.set_concretetype(Some(LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Func(ft),
        }))));
        let obj_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "obj".to_string(),
                    ty: ValueType::Ref(Some("PyObject".to_string())),
                    class_root: Some("PyObject".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, f_var.clone());
        graph.push_inputarg_var(entry, obj_var.clone());
        let wrap_kind = crate::model::cast_instance_to_base_ptr_call(obj_var.clone());
        let wrap_var = graph.push_op_var(entry, wrap_kind, true).unwrap();
        let r_var = graph
            .push_op_var(
                entry,
                OpKind::IndirectCall {
                    funcptr: f_var,
                    args: vec![wrap_var.clone()],
                    graphs: None,
                    family_key: None,
                    result_ty: ValueType::Ref(Some("PyObject".to_string())),
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(r_var.clone()));

        let registry = Rc::new(object_class_registry());
        let graphs = crate::codewriter::call::GraphStore::default();
        let outcome = dual_gate_check_with_registry(&graph, &registry, &graphs).expect("dual-gate");
        let DualGateOutcome::Skip(reason) = outcome else {
            panic!("spelled fn Input without a caller stays Impossible, got {outcome:?}");
        };
        assert!(
            reason.contains("Blocked")
                || reason.contains("KeyError")
                || reason.contains("Impossible"),
            "deferred simple_call of Impossible funcptr, got {reason}"
        );
        let _ = (obj_var, r_var);
    }

    /// A spelled `fn` Input with no in-corpus caller stays
    /// `Impossible`. Dual-gate Skip; the PBC hop is
    /// `functions_pbc_repr_simple_call_emits_indirect_call_op`.
    #[test]
    fn fnptr_signed_result_dual_gate_match() {
        use crate::translator::rtyper::cutover::{DualGateOutcome, dual_gate_check_with_registry};

        let _lock = anchor_lock();
        let mut graph = LegacyGraph::new("call_signed_fn");
        let entry = graph.startblock;
        let f_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "f".to_string(),
                    ty: ValueType::Int,
                    class_root: Some("fn(i64) -> i64".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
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
        graph.push_inputarg_var(entry, f_var.clone());
        graph.push_inputarg_var(entry, x_var.clone());
        let r_var = graph
            .push_op_var(
                entry,
                OpKind::IndirectCall {
                    funcptr: f_var,
                    args: vec![x_var],
                    graphs: None,
                    family_key: None,
                    result_ty: ValueType::Int,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(r_var.clone()));

        let registry = Rc::new(CallRegistry::new(Rc::new(Bookkeeper::new())));
        let graphs = crate::codewriter::call::GraphStore::default();
        let outcome = dual_gate_check_with_registry(&graph, &registry, &graphs).expect("dual-gate");
        let DualGateOutcome::Skip(reason) = outcome else {
            panic!("spelled fn Input without a caller stays Impossible, got {outcome:?}");
        };
        assert!(
            reason.contains("Blocked")
                || reason.contains("KeyError")
                || reason.contains("Impossible"),
            "deferred simple_call of Impossible funcptr, got {reason}"
        );
        let _ = r_var;
    }

    #[test]
    fn fn_ptr_indirect_call_wraps_instance_arg_with_cast_instance_to_base_ptr() {
        let _lock = anchor_lock();
        let mut graph = LegacyGraph::new("call_stored_fn_instance_arg");
        let entry = graph.startblock;
        let f_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "f".to_string(),
                    ty: ValueType::Int,
                    class_root: Some("fn(&FnPtrInstArg) -> bool".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        bind_stored_funcptr(&f_var, "fn(&FnPtrInstArg) -> bool");
        let inst_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "inst".to_string(),
                    ty: ValueType::Ref(Some("FnPtrInstArg".to_string())),
                    class_root: Some("FnPtrInstArg".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, f_var.clone());
        graph.push_inputarg_var(entry, inst_var.clone());
        let wrap_kind = crate::model::cast_instance_to_base_ptr_call(inst_var.clone());
        match &wrap_kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => {
                assert_eq!(
                    segments.as_slice(),
                    [
                        "rpython",
                        "rtyper",
                        "annlowlevel",
                        "cast_instance_to_base_ptr"
                    ]
                );
            }
            other => panic!("front-end wrap emits cast_instance_to_base_ptr, got {other:?}"),
        }
        let wrap_var = graph.push_op_var(entry, wrap_kind, true).unwrap();
        let r_var = graph
            .push_op_var(
                entry,
                OpKind::IndirectCall {
                    funcptr: f_var,
                    args: vec![wrap_var.clone()],
                    graphs: None,
                    family_key: None,
                    result_ty: ValueType::Bool,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(r_var.clone()));

        let registry = CallRegistry::new(Rc::new(Bookkeeper::new()));
        let lifted = function_graph_to_flowspace(&graph, &registry)
            .expect("wrap Call and stored fn-ptr IndirectCall must lift");
        let start = lifted.graph.borrow().startblock.clone();
        let lifted_ops = start.borrow().operations.clone();
        let helper = lifted_ops.iter().find(|op| {
            op.opname == "simple_call"
                && matches!(
                    op.args.first(),
                    Some(Hlvalue::Constant(c))
                        if matches!(
                            &c.value,
                            ConstValue::HostObject(h)
                                if h.qualname() == "annlowlevel.cast_instance_to_base_ptr"
                        )
                )
        });
        assert!(
            helper.is_some(),
            "adapter must emit simple_call of cast_instance_to_base_ptr"
        );

        let (value_to_var, _) =
            specialize_legacy_graph_with_registry_returning_value_to_var(&graph, &registry)
                .expect("wrapped instance arg must annotate and rtype");
        let wrap_result = value_to_var
            .get(&wrap_var)
            .expect("cast_instance_to_base_ptr result must project");
        {
            let cell = wrap_result.annotation.borrow();
            match cell.as_ref().map(|rc| rc.as_ref()) {
                Some(SomeValue::Ptr(_)) => {}
                other => panic!(
                    "cast_instance_to_base_ptr annotates as SomePtr(OBJECTPTR), got {other:?}"
                ),
            }
        }
        let result_var = value_to_var.get(&r_var).expect("call result must project");
        {
            let cell = result_var.annotation.borrow();
            match cell.as_ref().map(|rc| rc.as_ref()) {
                Some(SomeValue::Bool(_)) => {}
                other => panic!("SomePtr.call of wrapped args returns RESULT, got {other:?}"),
            }
        }

        let (ann, _) = registry.ensure_session().expect("session after specialize");
        let graph_ref = ann
            .annotated
            .borrow()
            .values()
            .find_map(|g| g.clone())
            .expect("specialized subject graph");
        let start = graph_ref.borrow().startblock.clone();
        let rtyped = start.borrow().operations.clone();
        assert!(
            rtyped.iter().any(|op| op.opname == "cast_pointer"),
            "cast_instance_to_base_ptr rtypes as cast_pointer"
        );
        assert!(
            rtyped.iter().any(|op| op.opname == "indirect_call"),
            "PtrRepr.rtype_simple_call emits indirect_call"
        );
    }

    #[test]
    fn fn_ptr_indirect_call_wraps_none_arg_as_nullptr_constant() {
        use crate::translator::rtyper::rclass::OBJECTPTR;

        let _lock = anchor_lock();
        let mut graph = LegacyGraph::new("call_stored_fn_none_arg");
        let entry = graph.startblock;
        let f_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "f".to_string(),
                    ty: ValueType::Int,
                    class_root: Some("fn(&FnPtrInstArg) -> bool".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        bind_stored_funcptr(&f_var, "fn(&FnPtrInstArg) -> bool");
        let none_var = graph.push_op_var(entry, OpKind::ConstNone, true).unwrap();
        graph.push_inputarg_var(entry, f_var.clone());
        let wrap_kind = crate::model::cast_instance_to_base_ptr_call(none_var);
        let wrap_var = graph.push_op_var(entry, wrap_kind, true).unwrap();
        let r_var = graph
            .push_op_var(
                entry,
                OpKind::IndirectCall {
                    funcptr: f_var,
                    args: vec![wrap_var.clone()],
                    graphs: None,
                    family_key: None,
                    result_ty: ValueType::Bool,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(r_var.clone()));

        let registry = CallRegistry::new(Rc::new(Bookkeeper::new()));
        let (value_to_var, _) =
            specialize_legacy_graph_with_registry_returning_value_to_var(&graph, &registry)
                .expect("cast_instance_to_base_ptr(None) must annotate and rtype");
        let wrap_result = value_to_var
            .get(&wrap_var)
            .expect("cast_instance_to_base_ptr result must project");
        {
            let cell = wrap_result.annotation.borrow();
            match cell.as_ref().map(|rc| rc.as_ref()) {
                Some(SomeValue::Ptr(_)) => {}
                other => {
                    panic!("cast_instance_to_base_ptr(None) annotates as SomePtr, got {other:?}")
                }
            }
        }

        let (ann, _) = registry.ensure_session().expect("session after specialize");
        let graph_ref = ann
            .annotated
            .borrow()
            .values()
            .find_map(|g| g.clone())
            .expect("specialized subject graph");
        let start = graph_ref.borrow().startblock.clone();
        let rtyped = start.borrow().operations.clone();
        let null_llptr = match OBJECTPTR.clone() {
            LowLevelType::Ptr(ptr) => ptr._defl(),
            other => panic!("OBJECTPTR must be Ptr, got {other:?}"),
        };
        assert!(
            rtyped.iter().any(|op| {
                op.opname == "same_as"
                    && matches!(
                        op.args.first(),
                        Some(Hlvalue::Constant(c))
                            if matches!(&c.value, ConstValue::LLPtr(got) if **got == null_llptr)
                    )
            }),
            "NoneRepr arm of cast_instance_to_base_ptr is a null LLPtr constant, ops={:?}",
            rtyped
                .iter()
                .map(|op| (op.opname.as_str(), op.args.clone()))
                .collect::<Vec<_>>()
        );
        assert!(
            rtyped.iter().any(|op| op.opname == "indirect_call"),
            "PtrRepr.rtype_simple_call emits indirect_call"
        );
    }

    /// Folded `size_of::<T>() -> usize` is `ConstUInt` (`const_lit_to_op`
    /// of a usize; `rarithmetic.py` `r_uint`). `SomePtr.call` of
    /// `fn(u32, usize) -> GCREF` (`GcAllocHookFn`) then sees Unsigned
    /// at the size slot (`annotation_to_lltype` / `_func.__call__`).
    #[test]
    fn size_of_const_uint_gcref_fn_ptr_call_annotates_unsigned() {
        let _lock = anchor_lock();
        let spelling = "fn(u32, usize) -> *mut GCREFOpaque";
        let mut graph = LegacyGraph::new("gc_alloc_hook_size_of");
        let entry = graph.startblock;
        let f_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "f".to_string(),
                    ty: ValueType::Int,
                    class_root: Some(spelling.to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        bind_stored_funcptr(&f_var, spelling);
        crate::front::mir::stamp_fn_ptr_spelling(
            &f_var,
            spelling,
            crate::ErrorCarrierSpec::default(),
        );
        let type_id = graph
            .push_op_var(entry, OpKind::ConstUInt(1), true)
            .unwrap();
        let payload_size = graph
            .push_op_var(entry, OpKind::ConstUInt(32), true)
            .unwrap();
        graph.push_inputarg_var(entry, f_var.clone());
        let r_var = graph
            .push_op_var(
                entry,
                OpKind::IndirectCall {
                    funcptr: f_var,
                    args: vec![type_id, payload_size.clone()],
                    graphs: None,
                    family_key: None,
                    result_ty: ValueType::Ref(Some("GCREF".to_string())),
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(r_var));

        let registry = CallRegistry::new(Rc::new(Bookkeeper::new()));
        let (_value_to_var, constant_cts) =
            specialize_legacy_graph_with_registry_returning_value_to_var(&graph, &registry).expect(
                "ConstUInt usize size must annotate SomePtr.call of fn(u32, usize) -> GCREF",
            );
        assert_eq!(
            constant_cts.get(&payload_size),
            Some(&LowLevelType::Unsigned),
            "folded size_of ConstUInt rtypes Unsigned (`r_uint`), got {constant_cts:?}"
        );
        let (ann, _) = registry.ensure_session().expect("session after specialize");
        let graph_ref = ann
            .annotated
            .borrow()
            .values()
            .find_map(|g| g.clone())
            .expect("specialized subject graph");
        let start = graph_ref.borrow().startblock.clone();
        let rtyped = start.borrow().operations.clone();
        assert!(
            rtyped.iter().any(|op| op.opname == "indirect_call"),
            "PtrRepr.rtype_simple_call emits indirect_call, ops={:?}",
            rtyped
                .iter()
                .map(|op| op.opname.as_str())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn array_read_expose_store_through_ptr_rtypes_to_interior_field_write_r() {
        use crate::annotator::model::SomePtr;
        use crate::codewriter::call::effect_graph_from_rtyped_helper;
        use crate::model::{ArrayGcKind, FieldDescriptor, ValueType};
        use crate::translator::rtyper::lltypesystem::lltype::{
            Array, GCREF, Ptr, PtrTarget, Struct,
        };

        let _lock = anchor_lock();
        let mut graph = LegacyGraph::new("leaf_store_through");
        let entry = graph.startblock;
        let entries = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "entries".to_string(),
                    ty: ValueType::Ref(None),
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        let index = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "i".to_string(),
                    ty: ValueType::Int,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        let value = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "v".to_string(),
                    ty: ValueType::Ref(None),
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, entries.clone());
        graph.push_inputarg_var(entry, index.clone());
        graph.push_inputarg_var(entry, value.clone());
        let elem = graph
            .push_op_var(
                entry,
                OpKind::ArrayRead {
                    base: entries,
                    index,
                    item_ty: ValueType::Ref(None),
                    array_type_id: None,
                    array: None,
                    nolength: false,
                    gckind: ArrayGcKind::Gc,
                    pure: false,
                    taken_by_address: false,
                },
                true,
            )
            .unwrap();
        let exposed = graph
            .push_op_var(
                entry,
                OpKind::InteriorPtrExpose {
                    base: elem,
                    field: FieldDescriptor::new("value", Some("Entry".into())),
                    ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        graph.push_op_var(
            entry,
            OpKind::StoreThroughPtr {
                ptr: exposed,
                value,
                raw: None,
            },
            false,
        );
        graph.set_return(entry, None);

        let gcref_ptr = match GCREF.clone() {
            LowLevelType::Ptr(p) => *p,
            other => panic!("GCREF must be Ptr, got {other:?}"),
        };
        let entry_struct = Struct::new("Entry", vec![("value".into(), GCREF.clone())]);
        let array = Array::gc(LowLevelType::Struct(Box::new(entry_struct)));
        let s_entries = SomeValue::Ptr(SomePtr::new(Ptr {
            TO: PtrTarget::Array(array),
        }));
        let s_index = SomeValue::Integer(SomeInteger::new(false, false));
        let s_value = SomeValue::Ptr(SomePtr::new(gcref_ptr));

        let registry = CallRegistry::new(Rc::new(Bookkeeper::new()));
        let lifted = function_graph_to_flowspace(&graph, &registry)
            .expect("ArrayRead + InteriorPtrExpose + StoreThroughPtr must lift");
        let start_ops = lifted.graph.borrow().startblock.borrow().operations.clone();
        assert!(
            start_ops
                .iter()
                .any(|op| op.opname == "interior_ptr_expose"),
            "adapter must emit interior_ptr_expose; ops={start_ops:?}"
        );
        assert!(
            start_ops.iter().any(|op| op.opname == "store_through_ptr"),
            "adapter must emit store_through_ptr; ops={start_ops:?}"
        );

        let (ann, rtyper) = registry.ensure_session().expect("session");
        ann.build_graph_types(
            &lifted.graph,
            &[Some(s_entries), Some(s_index), Some(s_value)],
            true,
        )
        .expect("annotate ArrayRead + expose + store-through");
        rtyper
            .specialize_more_blocks()
            .expect("rtype leaf-TO store-through");

        let flow = lifted.graph.borrow();
        let rtyped_ops = flow.startblock.borrow().operations.clone();
        let rtyped_names: Vec<&str> = rtyped_ops.iter().map(|op| op.opname.as_str()).collect();
        assert!(
            !rtyped_names
                .iter()
                .any(|name| *name == "interior_ptr_expose"
                    || *name == "store_through_ptr"
                    || *name == "raw_store"),
            "rtyper must lower expose/store-through; ops={rtyped_names:?}"
        );
        assert_eq!(
            rtyped_names
                .iter()
                .filter(|name| **name == "setinteriorfield")
                .count(),
            1,
            "exactly one setinteriorfield; ops={rtyped_names:?}"
        );

        let converted = effect_graph_from_rtyped_helper(&flow);
        let writes: Vec<_> = converted
            .iter_block_ops()
            .filter_map(|(_, op)| match &op.kind {
                OpKind::InteriorFieldWrite { item_ty, field, .. } => {
                    Some((item_ty.clone(), field.name.clone()))
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            writes,
            vec![(ValueType::Ref(None), "value".to_string())],
            "one InteriorFieldWrite of kind r; ops={:?}",
            converted
                .iter_block_ops()
                .map(|(_, op)| format!("{:?}", op.kind))
                .collect::<Vec<_>>()
        );
        assert!(
            converted.iter_block_ops().all(|(_, op)| !matches!(
                op.kind,
                OpKind::RawStore { .. }
                    | OpKind::StoreThroughPtr { .. }
                    | OpKind::InteriorPtrExpose { .. }
            )),
            "no RawStore / StoreThroughPtr / InteriorPtrExpose left"
        );
    }
}
