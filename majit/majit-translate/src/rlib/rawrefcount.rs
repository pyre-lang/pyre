//! Port of `rpython/rlib/rawrefcount.py`'s `ExtRegistryEntry` classes.
//!
//! Upstream owns `_unspec_p` / `_unspec_ob` / `_spec_p` / `_spec_ob` and
//! the six `Entry` subclasses (`from_obj`, `to_obj`, `create_link_pypy`,
//! `create_link_pyobj`, `mark_deallocating`, `next_dead`) in that one
//! module. The `ExtRegistryEntry::GcRawrefcount*` variants stay on
//! [`crate::translator::rtyper::extregistry`] so `lookup` / `makekey` /
//! `_about_` host matching go through the same registry as every other
//! subclass; `compute_result_annotation` and `specialize_call` live here.

use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use crate::annotator::bookkeeper::Bookkeeper;
use crate::annotator::model::{AnnotatorError, SomeValue, s_none, s_uint};
use crate::flowspace::model::{ConstValue, Constant, Hlvalue};
use crate::translator::rtyper::error::TyperError;
use crate::translator::rtyper::llannotation::lltype_to_annotation;
use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
use crate::translator::rtyper::rbuiltin::{arg_repr, gen_cast, hlvalue_concretetype_for_gen_cast};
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
        LowLevelType::Signed | LowLevelType::Unsigned => {
            let mut llops = hop.llops.borrow_mut();
            gen_cast(&mut llops, &GCREF, v_p)
        }
        other => Err(TyperError::message(format!(
            "_unspec_p: expected gc Ptr or integer word, got {other:?}"
        ))),
    }
}

/// `rawrefcount.py _unspec_ob` — mirror operand to `Address`: a raw
/// pointer by `cast_ptr_to_adr`, or the native word the Rust wrapper
/// carries the mirror as by `cast_int_to_adr`.
fn _unspec_ob(hop: &HighLevelOp, v_ob: Hlvalue) -> Result<Hlvalue, TyperError> {
    use crate::translator::rtyper::lltypesystem::lltype::GcKind;

    let orig = hlvalue_concretetype_for_gen_cast(&v_ob)?;
    let v_int = match &orig {
        LowLevelType::Ptr(ptr) if ptr._gckind() == GcKind::Raw => {
            return hop
                .genop(
                    "cast_ptr_to_adr",
                    vec![v_ob],
                    GenopResult::LLType(LowLevelType::Address),
                )
                .ok_or_else(|| {
                    TyperError::message("_unspec_ob: cast_ptr_to_adr returned void".to_string())
                });
        }
        LowLevelType::Signed => v_ob,
        LowLevelType::Unsigned => {
            let mut llops = hop.llops.borrow_mut();
            gen_cast(&mut llops, &LowLevelType::Signed, v_ob)?
        }
        other => {
            return Err(TyperError::message(format!(
                "_unspec_ob: expected raw Ptr or integer word, got {other:?}"
            )));
        }
    };
    hop.genop(
        "cast_int_to_adr",
        vec![v_int],
        GenopResult::LLType(LowLevelType::Address),
    )
    .ok_or_else(|| TyperError::message("_unspec_ob: cast_int_to_adr returned void".to_string()))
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

/// `rawrefcount.py _spec_ob` — `Address` result to the caller's integer lowleveltype.
fn _spec_ob(hop: &HighLevelOp, v_ob: Hlvalue) -> Result<Hlvalue, TyperError> {
    let c_mode = Hlvalue::Constant(Constant::with_concretetype(
        ConstValue::ByteStr(b"emulated".to_vec()),
        LowLevelType::Void,
    ));
    let v_signed = hop
        .genop(
            "cast_adr_to_int",
            vec![v_ob, c_mode],
            GenopResult::LLType(LowLevelType::Signed),
        )
        .ok_or_else(|| {
            TyperError::message("_spec_ob: cast_adr_to_int returned void".to_string())
        })?;
    let result_lltype = {
        let r_result_borrow = hop.r_result.borrow();
        r_result_borrow
            .as_ref()
            .ok_or_else(|| TyperError::message("_spec_ob: r_result missing".to_string()))?
            .lowleveltype()
            .clone()
    };
    if result_lltype == LowLevelType::Signed {
        return Ok(v_signed);
    }
    let mut llops = hop.llops.borrow_mut();
    gen_cast(&mut llops, &result_lltype, v_signed)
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

/// `rawrefcount.py Entry(from_obj).compute_result_annotation` — unsigned word
/// the `"u64"` stub token produced.
pub fn from_obj_compute_result_annotation(
    _bk: &Rc<Bookkeeper>,
    _args_s: &[Option<SomeValue>],
    _kwds_s: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    Ok(s_uint())
}

/// `rawrefcount.py Entry(from_obj).specialize_call` — `gc_rawrefcount_from_obj`.
pub fn from_obj_specialize_call(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    let r_p = arg_repr(hop, 0)?;
    let v_p = hop.inputarg(&r_p, 0)?;
    hop.exception_cannot_occur()?;
    let v_ob = hop
        .genop(
            "gc_rawrefcount_from_obj",
            vec![_unspec_p(hop, v_p)?],
            GenopResult::LLType(LowLevelType::Address),
        )
        .ok_or_else(|| TyperError::message("gc_rawrefcount_from_obj returned void".to_string()))?;
    Ok(Some(_spec_ob(hop, v_ob)?))
}

/// `rawrefcount.py Entry(to_obj).compute_result_annotation` — `"gcref"` stub
/// token (`llmemory.GCREF`).
pub fn to_obj_compute_result_annotation(
    _bk: &Rc<Bookkeeper>,
    _args_s: &[Option<SomeValue>],
    _kwds_s: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    Ok(lltype_to_annotation(
        crate::translator::rtyper::lltypesystem::lltype::GCREF.clone(),
    ))
}

/// `rawrefcount.py Entry(to_obj).specialize_call` — `gc_rawrefcount_to_obj`.
pub fn to_obj_specialize_call(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::translator::rtyper::lltypesystem::lltype::GCREF;

    let r_ob = arg_repr(hop, 0)?;
    let v_ob = hop.inputarg(&r_ob, 0)?;
    hop.exception_cannot_occur()?;
    let v_p = hop
        .genop(
            "gc_rawrefcount_to_obj",
            vec![_unspec_ob(hop, v_ob)?],
            GenopResult::LLType((*GCREF).clone()),
        )
        .ok_or_else(|| TyperError::message("gc_rawrefcount_to_obj returned void".to_string()))?;
    Ok(Some(_spec_p(hop, v_p)?))
}

/// `rawrefcount.py Entry(next_dead).compute_result_annotation` — unsigned word
/// the `"u64"` stub token produced.
pub fn next_dead_compute_result_annotation(
    _bk: &Rc<Bookkeeper>,
    _args_s: &[Option<SomeValue>],
    _kwds_s: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    Ok(s_uint())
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flowspace::model::{ConstValue, HOST_ENV, Hlvalue};
    use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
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
            if op.opname == "cast_adr_to_int" {
                match &op.args[1] {
                    Hlvalue::Constant(c) => {
                        assert_eq!(c.value, ConstValue::ByteStr(b"emulated".to_vec()));
                    }
                    other => panic!("cast_adr_to_int mode must be a Void constant, got {other:?}"),
                }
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
        let hop = hop_rawrefcount(&[gcref.clone()], LowLevelType::Unsigned);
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
                (
                    "cast_adr_to_int",
                    vec![LowLevelType::Address, LowLevelType::Void],
                    LowLevelType::Signed,
                ),
                (
                    "cast_int_to_uint",
                    vec![LowLevelType::Signed],
                    LowLevelType::Unsigned,
                ),
            ],
        );
    }

    /// `rawrefcount.py Entry(to_obj).specialize_call` genops
    /// `_unspec_ob`, `gc_rawrefcount_to_obj` (GCREF), then `_spec_p`.
    #[test]
    fn rtype_gc_rawrefcount_to_obj_emits_llop() {
        let gcref = gcref_lltype();
        let hop = hop_rawrefcount(&[LowLevelType::Unsigned], gcref.clone());
        let result = to_obj_specialize_call(&hop, &HashMap::new()).unwrap();
        assert_gc_rawrefcount_llop(
            &hop,
            result,
            &[
                (
                    "cast_uint_to_int",
                    vec![LowLevelType::Unsigned],
                    LowLevelType::Signed,
                ),
                (
                    "cast_int_to_adr",
                    vec![LowLevelType::Signed],
                    LowLevelType::Address,
                ),
                (
                    "gc_rawrefcount_to_obj",
                    vec![LowLevelType::Address],
                    gcref.clone(),
                ),
                ("cast_opaque_ptr", vec![gcref.clone()], gcref.clone()),
            ],
        );
    }

    /// `rawrefcount.py Entry(create_link_pypy).specialize_call` genops
    /// `_unspec_p`/`_unspec_ob` then `gc_rawrefcount_create_link_pypy`.
    #[test]
    fn rtype_gc_rawrefcount_create_link_pypy_emits_llop() {
        let gcref = gcref_lltype();
        let hop = hop_rawrefcount(&[gcref.clone(), LowLevelType::Unsigned], LowLevelType::Void);
        let result = create_link_pypy_specialize_call(&hop, &HashMap::new()).unwrap();
        assert_gc_rawrefcount_llop(
            &hop,
            result,
            &[
                ("cast_opaque_ptr", vec![gcref.clone()], gcref.clone()),
                (
                    "cast_uint_to_int",
                    vec![LowLevelType::Unsigned],
                    LowLevelType::Signed,
                ),
                (
                    "cast_int_to_adr",
                    vec![LowLevelType::Signed],
                    LowLevelType::Address,
                ),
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
        let hop = hop_rawrefcount(&[gcref.clone(), LowLevelType::Unsigned], LowLevelType::Void);
        let result = create_link_pyobj_specialize_call(&hop, &HashMap::new()).unwrap();
        assert_gc_rawrefcount_llop(
            &hop,
            result,
            &[
                ("cast_opaque_ptr", vec![gcref.clone()], gcref.clone()),
                (
                    "cast_uint_to_int",
                    vec![LowLevelType::Unsigned],
                    LowLevelType::Signed,
                ),
                (
                    "cast_int_to_adr",
                    vec![LowLevelType::Signed],
                    LowLevelType::Address,
                ),
                (
                    "gc_rawrefcount_create_link_pyobj",
                    vec![gcref, LowLevelType::Address],
                    LowLevelType::Void,
                ),
            ],
        );
    }

    /// `rawrefcount.py Entry(mark_deallocating).specialize_call` genops
    /// `_unspec_p` of the integer marker, `_unspec_ob`, then the llop.
    #[test]
    fn rtype_gc_rawrefcount_mark_deallocating_emits_llop() {
        let gcref = gcref_lltype();
        let hop = hop_rawrefcount(
            &[LowLevelType::Unsigned, LowLevelType::Unsigned],
            LowLevelType::Void,
        );
        let result = mark_deallocating_specialize_call(&hop, &HashMap::new()).unwrap();
        assert_gc_rawrefcount_llop(
            &hop,
            result,
            &[
                (
                    "cast_uint_to_int",
                    vec![LowLevelType::Unsigned],
                    LowLevelType::Signed,
                ),
                ("cast_int_to_ptr", vec![LowLevelType::Signed], gcref.clone()),
                (
                    "cast_uint_to_int",
                    vec![LowLevelType::Unsigned],
                    LowLevelType::Signed,
                ),
                (
                    "cast_int_to_adr",
                    vec![LowLevelType::Signed],
                    LowLevelType::Address,
                ),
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
        let hop = hop_rawrefcount(&[], LowLevelType::Unsigned);
        let result = next_dead_specialize_call(&hop, &HashMap::new()).unwrap();
        assert_gc_rawrefcount_llop(
            &hop,
            result,
            &[
                ("gc_rawrefcount_next_dead", vec![], LowLevelType::Address),
                (
                    "cast_adr_to_int",
                    vec![LowLevelType::Address, LowLevelType::Void],
                    LowLevelType::Signed,
                ),
                (
                    "cast_int_to_uint",
                    vec![LowLevelType::Signed],
                    LowLevelType::Unsigned,
                ),
            ],
        );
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
        ];
        for &(qualname, leaf, typer) in cases {
            let host = HOST_ENV
                .import_module(crate::runtime_names::modules::GC)
                .and_then(|m| m.module_get(leaf))
                .unwrap_or_else(|| panic!("HOST_ENV missing {qualname}"));
            assert_findbltintyper(host, typer, qualname);
        }
    }
}
