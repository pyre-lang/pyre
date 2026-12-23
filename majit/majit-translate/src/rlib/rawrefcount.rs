//! Port of `rpython/rlib/rawrefcount.py`'s `ExtRegistryEntry` classes.
//!
//! Upstream owns `_unspec_p` / `_unspec_ob` / `_spec_p` / `_spec_ob` and
//! the seven `Entry` subclasses (`init`, `from_obj`, `to_obj`,
//! `create_link_pypy`, `create_link_pyobj`, `mark_deallocating`,
//! `next_dead`) in that one module. The `ExtRegistryEntry::GcRawrefcount*`
//! variants stay on [`crate::translator::rtyper::extregistry`] so `lookup` /
//! `makekey` / `_about_` host matching go through the same registry as every
//! other subclass; `compute_result_annotation` and `specialize_call` live
//! here.

use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use crate::annotator::bookkeeper::Bookkeeper;
use crate::annotator::classdesc::ClassDesc;
use crate::annotator::description::DescEntry;
use crate::annotator::model::{AnnotatorError, SomeInstance, SomeObjectTrait, SomeValue, s_none};
use crate::flowspace::model::{ConstValue, Hlvalue};
use crate::translator::rtyper::error::TyperError;
use crate::translator::rtyper::llannotation::lltype_to_annotation;
use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
use crate::translator::rtyper::rbuiltin::{arg_repr, hlvalue_concretetype_for_gen_cast};
use crate::translator::rtyper::rmodel::{RTypeResult, Repr};
use crate::translator::rtyper::rtyper::{ConvertedTo, GenopResult, HighLevelOp};

/// `rawrefcount.py _unspec_p` — GC-object operand to `GCREF`.
fn _unspec_p(hop: &HighLevelOp, v_p: Hlvalue) -> Result<Hlvalue, TyperError> {
    use crate::translator::rtyper::lltypesystem::lltype::{GCREF, GcKind};

    let orig = hlvalue_concretetype_for_gen_cast(&v_p)?;
    match &orig {
        LowLevelType::Ptr(ptr) if ptr._gckind() == GcKind::Gc => hop
            .genop(
                "cast_opaque_ptr",
                vec![v_p],
                GenopResult::LLType((*GCREF).clone()),
            )
            .ok_or_else(|| {
                TyperError::message("_unspec_p: cast_opaque_ptr returned void".to_string())
            }),
        other => Err(TyperError::message(format!(
            "_unspec_p: expected gc Ptr, got {other:?}"
        ))),
    }
}

/// `rawrefcount.py _unspec_ob` — mirror operand to `Address` by
/// `cast_ptr_to_adr`.
fn _unspec_ob(hop: &HighLevelOp, v_ob: Hlvalue) -> Result<Hlvalue, TyperError> {
    use crate::translator::rtyper::lltypesystem::lltype::GcKind;

    let orig = hlvalue_concretetype_for_gen_cast(&v_ob)?;
    match &orig {
        LowLevelType::Ptr(ptr) if ptr._gckind() == GcKind::Raw => hop
            .genop(
                "cast_ptr_to_adr",
                vec![v_ob],
                GenopResult::LLType(LowLevelType::Address),
            )
            .ok_or_else(|| {
                TyperError::message("_unspec_ob: cast_ptr_to_adr returned void".to_string())
            }),
        other => Err(TyperError::message(format!(
            "_unspec_ob: expected raw Ptr, got {other:?}"
        ))),
    }
}

/// `rawrefcount.py _spec_p` — `GCREF` result to the caller's lowleveltype.
fn _spec_p(hop: &HighLevelOp, v_p: Hlvalue) -> Result<Hlvalue, TyperError> {
    let result_lltype = {
        let r_result_borrow = hop.r_result.borrow();
        r_result_borrow
            .as_ref()
            .ok_or_else(|| TyperError::message("_spec_p: r_result missing".to_string()))?
            .lowleveltype()
            .clone()
    };
    hop.genop(
        "cast_opaque_ptr",
        vec![v_p],
        GenopResult::LLType(result_lltype),
    )
    .ok_or_else(|| TyperError::message("_spec_p: cast_opaque_ptr returned void".to_string()))
}

/// `rawrefcount.py _spec_ob` — `Address` result to `hop.r_result.lowleveltype`
/// by `cast_adr_to_ptr`.
fn _spec_ob(hop: &HighLevelOp, v_ob: Hlvalue) -> Result<Hlvalue, TyperError> {
    let result_lltype = {
        let r_result_borrow = hop.r_result.borrow();
        r_result_borrow
            .as_ref()
            .ok_or_else(|| TyperError::message("_spec_ob: r_result missing".to_string()))?
            .lowleveltype()
            .clone()
    };
    hop.genop(
        "cast_adr_to_ptr",
        vec![v_ob],
        GenopResult::LLType(result_lltype),
    )
    .ok_or_else(|| TyperError::message("_spec_ob: cast_adr_to_ptr returned void".to_string()))
}

/// `rawrefcount.py Entry(create_link_pypy, create_link_pyobj, mark_deallocating).compute_result_annotation`
/// — `pass` / `s_None`.
pub fn link_entry_compute_result_annotation(
    _bk: &Rc<Bookkeeper>,
    _args_s: &[Option<SomeValue>],
    _kwds_s: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    Ok(s_none())
}

/// `rawrefcount.py Entry(create_link_pypy, create_link_pyobj, mark_deallocating).specialize_call`:
/// `hop.inputargs(*hop.args_r)`, `hop.exception_cannot_occur()`,
/// `hop.genop(name, [_unspec_p(p), _unspec_ob(ob)])`.
fn link_entry_specialize_call(hop: &HighLevelOp, opname: &'static str) -> RTypeResult {
    let reprs: Vec<Arc<dyn Repr>> = hop
        .args_r
        .borrow()
        .iter()
        .enumerate()
        .map(|(i, slot)| {
            slot.clone().ok_or_else(|| {
                TyperError::message(format!(
                    "{opname}: missing args_r[{i}] (rawrefcount.py Entry.specialize_call \
                     hop.inputargs)"
                ))
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let converted: Vec<ConvertedTo> = reprs
        .iter()
        .map(|r| ConvertedTo::Repr(r.as_ref()))
        .collect();
    let args = hop.inputargs(converted)?;
    hop.exception_cannot_occur()?;
    let v_p = args
        .first()
        .cloned()
        .ok_or_else(|| TyperError::message(format!("{opname}: missing GC/marker operand")))?;
    let v_ob = args
        .get(1)
        .cloned()
        .ok_or_else(|| TyperError::message(format!("{opname}: missing mirror operand")))?;
    Ok(hop.genop(
        opname,
        vec![_unspec_p(hop, v_p)?, _unspec_ob(hop, v_ob)?],
        GenopResult::LLType(LowLevelType::Void),
    ))
}

/// `rawrefcount.py Entry(create_link_pypy).specialize_call` —
/// `gc_rawrefcount_create_link_pypy`.
pub fn create_link_pypy_specialize_call(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    link_entry_specialize_call(hop, "gc_rawrefcount_create_link_pypy")
}

/// `rawrefcount.py Entry(create_link_pyobj).specialize_call` —
/// `gc_rawrefcount_create_link_pyobj`.
pub fn create_link_pyobj_specialize_call(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    link_entry_specialize_call(hop, "gc_rawrefcount_create_link_pyobj")
}

/// `rawrefcount.py Entry(mark_deallocating).specialize_call` —
/// `gc_rawrefcount_mark_deallocating`.
pub fn mark_deallocating_specialize_call(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    link_entry_specialize_call(hop, "gc_rawrefcount_mark_deallocating")
}

/// `rawrefcount.py Entry(from_obj).compute_result_annotation` —
/// `lltype_to_annotation(s_OB_PTR_TYPE.const)`.
pub fn from_obj_compute_result_annotation(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds_s: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if !kwds_s.is_empty() || args_s.len() != 2 {
        return Err(AnnotatorError::new(
            "from_obj() expects (OB_PTR_TYPE, p) positional arguments",
        ));
    }
    let s_ob_ptr_type = args_s[0]
        .as_ref()
        .ok_or_else(|| AnnotatorError::new("from_obj: missing OB_PTR_TYPE"))?;
    let s_p = args_s[1]
        .as_ref()
        .ok_or_else(|| AnnotatorError::new("from_obj: missing p"))?;
    if !matches!(s_p, SomeValue::Instance(_)) && !s_none().contains(s_p) {
        return Err(AnnotatorError::new(
            "from_obj: s_p must be SomeInstance or None",
        ));
    }
    if !s_ob_ptr_type.is_constant() {
        return Err(AnnotatorError::new("from_obj: OB_PTR_TYPE is not constant"));
    }
    let Some(ConstValue::LowLevelType(ll)) = s_ob_ptr_type.const_() else {
        return Err(AnnotatorError::new(
            "from_obj: OB_PTR_TYPE.const is not a LowLevelType",
        ));
    };
    Ok(lltype_to_annotation((**ll).clone()))
}

/// `rawrefcount.py Entry(from_obj).specialize_call` — `gc_rawrefcount_from_obj`.
pub fn from_obj_specialize_call(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    hop.exception_cannot_occur()?;
    let r_p = arg_repr(hop, 1)?;
    let v_p = hop.inputarg(&r_p, 1)?;
    let v_ob = hop
        .genop(
            "gc_rawrefcount_from_obj",
            vec![_unspec_p(hop, v_p)?],
            GenopResult::LLType(LowLevelType::Address),
        )
        .ok_or_else(|| TyperError::message("gc_rawrefcount_from_obj returned void".to_string()))?;
    Ok(Some(_spec_ob(hop, v_ob)?))
}

/// `rawrefcount.py Entry(to_obj).compute_result_annotation` —
/// `SomeInstance(getuniqueclassdef(Class), can_be_None=True)`.
pub fn to_obj_compute_result_annotation(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds_s: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if !kwds_s.is_empty() || args_s.len() != 2 {
        return Err(AnnotatorError::new(
            "to_obj() expects (Class, ob) positional arguments",
        ));
    }
    let s_class = args_s[0]
        .as_ref()
        .ok_or_else(|| AnnotatorError::new("to_obj: missing Class"))?;
    let s_ob = args_s[1]
        .as_ref()
        .ok_or_else(|| AnnotatorError::new("to_obj: missing ob"))?;
    if !matches!(s_ob, SomeValue::Ptr(_)) {
        return Err(AnnotatorError::new("to_obj: s_ob must be SomePtr"));
    }
    if !s_class.is_constant() {
        return Err(AnnotatorError::new("to_obj: Class is not constant"));
    }
    let SomeValue::PBC(s_clspbc) = s_class else {
        return Err(AnnotatorError::new(
            "to_obj: Class must be a constant class PBC",
        ));
    };
    let mut descs = s_clspbc.descriptions.values();
    let (Some(DescEntry::Class(class_desc)), None) = (descs.next(), descs.next()) else {
        return Err(AnnotatorError::new(
            "to_obj: Class must be a single constant class",
        ));
    };
    let cdef = ClassDesc::getuniqueclassdef(class_desc)?;
    Ok(SomeValue::Instance(SomeInstance::new(
        Some(cdef),
        true,
        Default::default(),
    )))
}

/// `rawrefcount.py Entry(to_obj).specialize_call` — `gc_rawrefcount_to_obj`.
pub fn to_obj_specialize_call(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::translator::rtyper::lltypesystem::lltype::GCREF;

    hop.exception_cannot_occur()?;
    let r_ob = arg_repr(hop, 1)?;
    let v_ob = hop.inputarg(&r_ob, 1)?;
    let v_p = hop
        .genop(
            "gc_rawrefcount_to_obj",
            vec![_unspec_ob(hop, v_ob)?],
            GenopResult::LLType((*GCREF).clone()),
        )
        .ok_or_else(|| TyperError::message("gc_rawrefcount_to_obj returned void".to_string()))?;
    Ok(Some(_spec_p(hop, v_p)?))
}

/// `rawrefcount.py Entry(next_dead).compute_result_annotation` —
/// `lltype_to_annotation(s_OB_PTR_TYPE.const)`.
pub fn next_dead_compute_result_annotation(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds_s: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if !kwds_s.is_empty() || args_s.len() != 1 {
        return Err(AnnotatorError::new(
            "next_dead() expects (OB_PTR_TYPE,) positional arguments",
        ));
    }
    let s_ob_ptr_type = args_s[0]
        .as_ref()
        .ok_or_else(|| AnnotatorError::new("next_dead: missing OB_PTR_TYPE"))?;
    if !s_ob_ptr_type.is_constant() {
        return Err(AnnotatorError::new(
            "next_dead: OB_PTR_TYPE is not constant",
        ));
    }
    let Some(ConstValue::LowLevelType(ll)) = s_ob_ptr_type.const_() else {
        return Err(AnnotatorError::new(
            "next_dead: OB_PTR_TYPE.const is not a LowLevelType",
        ));
    };
    Ok(lltype_to_annotation((**ll).clone()))
}

/// `rawrefcount.py Entry(next_dead).specialize_call` — `gc_rawrefcount_next_dead`.
pub fn next_dead_specialize_call(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    hop.exception_cannot_occur()?;
    let v_ob = hop
        .genop(
            "gc_rawrefcount_next_dead",
            vec![],
            GenopResult::LLType(LowLevelType::Address),
        )
        .ok_or_else(|| TyperError::message("gc_rawrefcount_next_dead returned void".to_string()))?;
    Ok(Some(_spec_ob(hop, v_ob)?))
}

/// `rawrefcount.py Entry(init).compute_result_annotation` — SomePtr callback.
pub fn init_compute_result_annotation(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds_s: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if !kwds_s.is_empty() || args_s.len() != 1 {
        return Err(AnnotatorError::new(
            "init() expects (dealloc_callback,) positional arguments",
        ));
    }
    let s_cb = args_s[0]
        .as_ref()
        .ok_or_else(|| AnnotatorError::new("init: missing dealloc_callback"))?;
    if !matches!(s_cb, SomeValue::Ptr(_)) {
        return Err(AnnotatorError::new(
            "init: dealloc_callback must be SomePtr",
        ));
    }
    Ok(s_none())
}

/// `rawrefcount.py Entry(init).specialize_call` — `gc_rawrefcount_init`.
pub fn init_specialize_call(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    hop.exception_cannot_occur()?;
    let r_cb = arg_repr(hop, 0)?;
    let v = hop.inputarg(&r_cb, 0)?;
    Ok(hop.genop(
        "gc_rawrefcount_init",
        vec![v],
        GenopResult::LLType(LowLevelType::Void),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flowspace::model::{HOST_ENV, Hlvalue};
    use crate::translator::rtyper::lltypesystem::lltype::{
        FuncType, LowLevelType, Ptr, PtrTarget, Struct,
    };
    use crate::translator::rtyper::rbuiltin::BuiltinTyperFn;
    use crate::translator::rtyper::rbuiltin::tests::{assert_findbltintyper, dummy_hop};
    use crate::translator::rtyper::rmodel::Repr;
    use crate::translator::rtyper::rtyper::HighLevelOp;
    use std::collections::HashMap;
    use std::sync::Arc;

    fn gcref_lltype() -> LowLevelType {
        use crate::translator::rtyper::lltypesystem::lltype::GCREF;
        (*GCREF).clone()
    }

    fn raw_ob_ptr() -> LowLevelType {
        LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Struct(Struct::new(
                "PyObjectS",
                vec![
                    ("c_ob_refcnt".into(), LowLevelType::Signed),
                    ("c_ob_pypy_link".into(), LowLevelType::Signed),
                ],
            )),
        }))
    }

    fn dealloc_trigger_ptr() -> LowLevelType {
        LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Func(FuncType {
                args: vec![],
                result: LowLevelType::Void,
            }),
        }))
    }

    fn hop_rawrefcount(arg_lltypes: &[LowLevelType], result_lltype: LowLevelType) -> HighLevelOp {
        use crate::flowspace::model::Variable;
        use crate::translator::rtyper::llannotation::lltype_to_annotation;
        use crate::translator::rtyper::rint::{signed_repr, unsigned_repr};
        use crate::translator::rtyper::rmodel::PtrRepr;
        use crate::translator::rtyper::rnone::none_repr;

        fn repr_of(ll: &LowLevelType) -> Arc<dyn Repr> {
            match ll {
                LowLevelType::Unsigned => unsigned_repr(),
                LowLevelType::Signed => signed_repr(),
                LowLevelType::Void => none_repr(),
                LowLevelType::Ptr(p) => Arc::new(PtrRepr::new(*p.clone())),
                other => panic!("rawrefcount hop fixture: no repr for {other:?}"),
            }
        }

        let hop = dummy_hop();
        for (i, ll) in arg_lltypes.iter().enumerate() {
            let v = Variable::named(&format!("v{i}"));
            v.set_concretetype(Some(ll.clone()));
            hop.args_v.borrow_mut().push(Hlvalue::Variable(v));
            hop.args_s
                .borrow_mut()
                .push(lltype_to_annotation(ll.clone()));
            hop.args_r.borrow_mut().push(Some(repr_of(ll)));
        }
        *hop.s_result.borrow_mut() = Some(lltype_to_annotation(result_lltype.clone()));
        *hop.r_result.borrow_mut() = Some(repr_of(&result_lltype));
        hop
    }

    fn assert_gc_rawrefcount_llop(
        hop: &HighLevelOp,
        result: Option<Hlvalue>,
        expected: &[(&str, Vec<LowLevelType>, LowLevelType)],
    ) {
        let result = result.expect("specialize_call returns a Variable");
        let llops = hop.llops.borrow();
        assert_eq!(
            llops.ops.len(),
            expected.len(),
            "ops={:?}",
            llops
                .ops
                .iter()
                .map(|op| op.opname.as_str())
                .collect::<Vec<_>>()
        );
        for (i, (op, (name, arg_ts, res_t))) in llops.ops.iter().zip(expected.iter()).enumerate() {
            assert_eq!(op.opname, *name, "op[{i}]");
            assert_eq!(op.args.len(), arg_ts.len(), "op[{i}] argc");
            for (j, (arg, t)) in op.args.iter().zip(arg_ts.iter()).enumerate() {
                let got = match arg {
                    Hlvalue::Variable(v) => v.concretetype(),
                    Hlvalue::Constant(c) => c.concretetype.clone(),
                };
                assert_eq!(got.as_ref(), Some(t), "op[{i}] arg[{j}]");
            }
            match &op.result {
                Hlvalue::Variable(v) => {
                    assert_eq!(v.concretetype().as_ref(), Some(res_t), "op[{i}] result");
                }
                other => panic!("op[{i}] result must be a Variable, got {other:?}"),
            }
        }
        let last = llops.ops.last().expect("llop is emitted");
        assert_eq!(result, last.result);
        assert!(
            llops._called_exception_is_here_or_cannot_occur,
            "the typer must declare that the rawrefcount llop cannot raise",
        );
    }

    /// `rawrefcount.py Entry(from_obj).specialize_call` genops
    /// `gc_rawrefcount_from_obj` (Address) then `_spec_ob`.
    #[test]
    fn rtype_gc_rawrefcount_from_obj_emits_llop() {
        let gcref = gcref_lltype();
        let ob = raw_ob_ptr();
        let hop = hop_rawrefcount(&[LowLevelType::Void, gcref.clone()], ob.clone());
        let result = from_obj_specialize_call(&hop, &HashMap::new()).unwrap();
        assert_gc_rawrefcount_llop(
            &hop,
            result,
            &[
                ("cast_opaque_ptr", vec![gcref.clone()], gcref.clone()),
                (
                    "gc_rawrefcount_from_obj",
                    vec![gcref],
                    LowLevelType::Address,
                ),
                ("cast_adr_to_ptr", vec![LowLevelType::Address], ob),
            ],
        );
    }

    /// `rawrefcount.py Entry(to_obj).specialize_call` genops
    /// `_unspec_ob`, `gc_rawrefcount_to_obj` (GCREF), then `_spec_p`.
    #[test]
    fn rtype_gc_rawrefcount_to_obj_emits_llop() {
        let gcref = gcref_lltype();
        let ob = raw_ob_ptr();
        let hop = hop_rawrefcount(&[LowLevelType::Void, ob.clone()], gcref.clone());
        let result = to_obj_specialize_call(&hop, &HashMap::new()).unwrap();
        assert_gc_rawrefcount_llop(
            &hop,
            result,
            &[
                ("cast_ptr_to_adr", vec![ob], LowLevelType::Address),
                (
                    "gc_rawrefcount_to_obj",
                    vec![LowLevelType::Address],
                    gcref.clone(),
                ),
                ("cast_opaque_ptr", vec![gcref.clone()], gcref),
            ],
        );
    }

    /// `rawrefcount.py Entry(create_link_pypy).specialize_call` genops
    /// `_unspec_p`/`_unspec_ob` then `gc_rawrefcount_create_link_pypy`.
    #[test]
    fn rtype_gc_rawrefcount_create_link_pypy_emits_llop() {
        let gcref = gcref_lltype();
        let ob = raw_ob_ptr();
        let hop = hop_rawrefcount(&[gcref.clone(), ob.clone()], LowLevelType::Void);
        let result = create_link_pypy_specialize_call(&hop, &HashMap::new()).unwrap();
        assert_gc_rawrefcount_llop(
            &hop,
            result,
            &[
                ("cast_opaque_ptr", vec![gcref.clone()], gcref.clone()),
                ("cast_ptr_to_adr", vec![ob], LowLevelType::Address),
                (
                    "gc_rawrefcount_create_link_pypy",
                    vec![gcref, LowLevelType::Address],
                    LowLevelType::Void,
                ),
            ],
        );
    }

    /// `rawrefcount.py Entry(create_link_pyobj).specialize_call` genops
    /// `_unspec_p`/`_unspec_ob` then `gc_rawrefcount_create_link_pyobj`.
    #[test]
    fn rtype_gc_rawrefcount_create_link_pyobj_emits_llop() {
        let gcref = gcref_lltype();
        let ob = raw_ob_ptr();
        let hop = hop_rawrefcount(&[gcref.clone(), ob.clone()], LowLevelType::Void);
        let result = create_link_pyobj_specialize_call(&hop, &HashMap::new()).unwrap();
        assert_gc_rawrefcount_llop(
            &hop,
            result,
            &[
                ("cast_opaque_ptr", vec![gcref.clone()], gcref.clone()),
                ("cast_ptr_to_adr", vec![ob], LowLevelType::Address),
                (
                    "gc_rawrefcount_create_link_pyobj",
                    vec![gcref, LowLevelType::Address],
                    LowLevelType::Void,
                ),
            ],
        );
    }

    /// `rawrefcount.py Entry(mark_deallocating).specialize_call` genops
    /// `_unspec_p` of the marker, `_unspec_ob`, then the llop.
    #[test]
    fn rtype_gc_rawrefcount_mark_deallocating_emits_llop() {
        let gcref = gcref_lltype();
        let ob = raw_ob_ptr();
        let hop = hop_rawrefcount(&[gcref.clone(), ob.clone()], LowLevelType::Void);
        let result = mark_deallocating_specialize_call(&hop, &HashMap::new()).unwrap();
        assert_gc_rawrefcount_llop(
            &hop,
            result,
            &[
                ("cast_opaque_ptr", vec![gcref.clone()], gcref.clone()),
                ("cast_ptr_to_adr", vec![ob], LowLevelType::Address),
                (
                    "gc_rawrefcount_mark_deallocating",
                    vec![gcref, LowLevelType::Address],
                    LowLevelType::Void,
                ),
            ],
        );
    }

    /// `rawrefcount.py Entry(next_dead).specialize_call` genops
    /// `gc_rawrefcount_next_dead` (Address) then `_spec_ob`.
    #[test]
    fn rtype_gc_rawrefcount_next_dead_emits_llop() {
        let ob = raw_ob_ptr();
        let hop = hop_rawrefcount(&[LowLevelType::Void], ob.clone());
        let result = next_dead_specialize_call(&hop, &HashMap::new()).unwrap();
        assert_gc_rawrefcount_llop(
            &hop,
            result,
            &[
                ("gc_rawrefcount_next_dead", vec![], LowLevelType::Address),
                ("cast_adr_to_ptr", vec![LowLevelType::Address], ob),
            ],
        );
    }

    /// `rawrefcount.py Entry(init).specialize_call` genops `gc_rawrefcount_init`.
    #[test]
    fn rtype_gc_rawrefcount_init_emits_llop() {
        let cb = dealloc_trigger_ptr();
        let hop = hop_rawrefcount(&[cb.clone()], LowLevelType::Void);
        let result = init_specialize_call(&hop, &HashMap::new()).unwrap();
        assert_gc_rawrefcount_llop(
            &hop,
            result,
            &[("gc_rawrefcount_init", vec![cb], LowLevelType::Void)],
        );
    }

    #[test]
    fn unspec_p_refuses_signed() {
        use crate::flowspace::model::Variable;
        let hop = dummy_hop();
        let v = Variable::named("v");
        v.set_concretetype(Some(LowLevelType::Signed));
        let err = _unspec_p(&hop, Hlvalue::Variable(v)).unwrap_err();
        assert!(err.to_string().contains("expected gc Ptr"), "err={err}");
    }

    #[test]
    fn unspec_p_refuses_raw_ptr() {
        use crate::flowspace::model::Variable;
        let hop = dummy_hop();
        let v = Variable::named("v");
        v.set_concretetype(Some(raw_ob_ptr()));
        let err = _unspec_p(&hop, Hlvalue::Variable(v)).unwrap_err();
        assert!(err.to_string().contains("expected gc Ptr"), "err={err}");
    }

    #[test]
    fn unspec_ob_refuses_signed() {
        use crate::flowspace::model::Variable;
        let hop = dummy_hop();
        let v = Variable::named("v");
        v.set_concretetype(Some(LowLevelType::Signed));
        let err = _unspec_ob(&hop, Hlvalue::Variable(v)).unwrap_err();
        assert!(err.to_string().contains("expected raw Ptr"), "err={err}");
    }

    #[test]
    fn unspec_ob_refuses_gc_ptr() {
        use crate::flowspace::model::Variable;
        let hop = dummy_hop();
        let v = Variable::named("v");
        v.set_concretetype(Some(gcref_lltype()));
        let err = _unspec_ob(&hop, Hlvalue::Variable(v)).unwrap_err();
        assert!(err.to_string().contains("expected raw Ptr"), "err={err}");
    }

    #[test]
    fn findbltintyper_resolves_gc_rawrefcount_from_extregistry() {
        let cases: &[(&str, &str, BuiltinTyperFn)] = &[
            (
                crate::runtime_names::modules::GC_RAWREFCOUNT_FROM_OBJ,
                "gc_rawrefcount_from_obj",
                from_obj_specialize_call,
            ),
            (
                crate::runtime_names::modules::GC_RAWREFCOUNT_TO_OBJ,
                "gc_rawrefcount_to_obj",
                to_obj_specialize_call,
            ),
            (
                crate::runtime_names::modules::GC_RAWREFCOUNT_CREATE_LINK_PYPY,
                "gc_rawrefcount_create_link_pypy",
                create_link_pypy_specialize_call,
            ),
            (
                crate::runtime_names::modules::GC_RAWREFCOUNT_CREATE_LINK_PYOBJ,
                "gc_rawrefcount_create_link_pyobj",
                create_link_pyobj_specialize_call,
            ),
            (
                crate::runtime_names::modules::GC_RAWREFCOUNT_MARK_DEALLOCATING,
                "gc_rawrefcount_mark_deallocating",
                mark_deallocating_specialize_call,
            ),
            (
                crate::runtime_names::modules::GC_RAWREFCOUNT_NEXT_DEAD,
                "gc_rawrefcount_next_dead",
                next_dead_specialize_call,
            ),
            (
                crate::runtime_names::modules::GC_RAWREFCOUNT_INIT,
                "gc_rawrefcount_init",
                init_specialize_call,
            ),
        ];
        for &(qualname, leaf, typer) in cases {
            let host = HOST_ENV
                .import_module(crate::runtime_names::modules::GC)
                .and_then(|m| m.module_get(leaf))
                .unwrap_or_else(|| panic!("HOST_ENV missing {qualname}"));
            assert_findbltintyper(host, typer, qualname);
        }
    }

    /// `extregistry.py` hands `SomeBuiltin.call` the bound
    /// `Entry.compute_result_annotation`, which receives the call's
    /// positional annotations.
    #[test]
    fn registry_entries_annotate_from_positional_args() {
        use crate::flowspace::model::HostObject;
        use crate::runtime_names::modules;
        use crate::translator::rtyper::extregistry::lookup;

        let bk = Rc::new(Bookkeeper::new());
        let annotate = |qualname: &str, args_s: &[Option<SomeValue>]| {
            let host = HostObject::new_builtin_callable(qualname);
            lookup(&ConstValue::HostObject(host))
                .unwrap_or_else(|| panic!("{qualname} must surface an entry"))
                .compute_result_annotation(&bk, args_s, &HashMap::new())
        };
        let s_ob_ptr_type = bk
            .immutablevalue(&ConstValue::LowLevelType(Box::new(raw_ob_ptr())))
            .expect("OB_PTR_TYPE constant");
        let s_class = bk
            .immutablevalue(&ConstValue::HostObject(HostObject::new_class(
                "W_Root",
                vec![],
            )))
            .expect("Class constant");
        let s_ob = lltype_to_annotation(raw_ob_ptr());

        let s_from = annotate(
            modules::GC_RAWREFCOUNT_FROM_OBJ,
            &[Some(s_ob_ptr_type.clone()), Some(s_none())],
        )
        .expect("from_obj");
        assert_eq!(s_from, s_ob);
        let s_dead =
            annotate(modules::GC_RAWREFCOUNT_NEXT_DEAD, &[Some(s_ob_ptr_type)]).expect("next_dead");
        assert_eq!(s_dead, s_ob);
        let s_to = annotate(
            modules::GC_RAWREFCOUNT_TO_OBJ,
            &[Some(s_class), Some(s_ob.clone())],
        )
        .expect("to_obj");
        assert!(
            matches!(s_to, SomeValue::Instance(ref i) if i.can_be_none && i.classdef.is_some())
        );
        let s_init = annotate(
            modules::GC_RAWREFCOUNT_INIT,
            &[Some(lltype_to_annotation(dealloc_trigger_ptr()))],
        )
        .expect("init");
        assert!(matches!(s_init, SomeValue::None_(_)));
        assert!(annotate(modules::GC_RAWREFCOUNT_INIT, &[Some(s_none())]).is_err());
    }
}
