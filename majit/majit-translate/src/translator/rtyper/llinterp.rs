//! Port of `rpython/rtyper/llinterp.py`.
//!
//! Upstream is 1477 LOC of two top-level types — `LLException` /
//! `LLFatalError` exceptions, plus the `LLInterpreter` and its
//! `LLFrame` opcode-dispatch loop. Driver task `task_llinterpret_lltype`
//! (`driver.py`) is the only consumer of `LLInterpreter` and
//! uses only:
//!
//! * Constructor: `LLInterpreter(translator.rtyper)` (`:67-82`).
//! * `eval_graph(graph, args)` (`:84-…`): walks a `FunctionGraph`,
//!   running each `SpaceOperation` through `op_<opname>` handlers.
//!
//! The full interpreter requires `rpython.rtyper.lltypesystem.{lltype,
//! llmemory, lloperation, llheap}` plus the full `LLFrame` opcode table.
//! This file starts the real leaf port with the upstream `LLFrame`
//! execution skeleton and a small straight-line operation subset.

#![allow(non_camel_case_types, non_snake_case, non_upper_case_globals)]

use std::any::Any;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::{Rc, Weak};
use std::sync::{Arc, LazyLock};

use crate::annotator::annrpython::RPythonAnnotator;
use crate::annotator::model::{KnownType, RIntClass};
use crate::flowspace::model::{
    BlockKey, BlockRef, ConstValue, Constant, FunctionGraph, GraphRef, HOST_ENV, Hlvalue,
    HostObject, LinkRef, SpaceOperation, Variable,
};
use crate::rlib::rarithmetic::{
    RIntPayload, RIntValue, rint_new, rint_value, signed_int_overflow_message,
};
use crate::tool::ansi_print::AnsiLogger;
use crate::translator::backendopt::constfold::{MALLOC_ZERO_FILLED_TAG_ID, WE_ARE_JITTED_TAG_ID};
use crate::translator::rtyper::error::TyperError;
use crate::translator::rtyper::lltypesystem::llheap::{Heap, LLHeap};
use crate::translator::rtyper::lltypesystem::llmemory;
use crate::translator::rtyper::lltypesystem::lloperation::ll_operations;
use crate::translator::rtyper::lltypesystem::lltype::{
    _address, _func, _interior_ptr, _ptr, _ptr_obj, CastWhateverError, InteriorOffset,
    LowLevelType, LowLevelValue, MallocFlavor, Ptr, PtrTarget, Struct, TruncatedInt, build_number,
    cast_opaque_ptr, cast_pointer, f64_trunc_toward_zero, identityhash, isCompatibleType,
    length_of_simple_gcarray_from_opaque, malloc, nullptr, signed_int_overflow_from_truncated,
    try_typeOf_value, typeOf,
};
use crate::translator::rtyper::lltypesystem::opimpl;
use crate::translator::rtyper::lltypesystem::rffi;
use crate::translator::rtyper::rtyper::RPythonTyper;
use crate::translator::tool::taskengine::TaskError;

/// Upstream `log = AnsiLogger('llinterp')`; tests usually leave output disabled.
pub static log: LazyLock<AnsiLogger> = LazyLock::new(|| {
    let logger = AnsiLogger::new("llinterp");
    logger.set_output_disabled(true);
    logger
});

/// Port of upstream `class LLException(Exception)` at `:28-54`.
///
/// `error_value` defaults to upstream's `UNDEFINED_ERROR_VALUE`
/// sentinel — the local port encodes the sentinel as `None`.
#[derive(Debug, Clone)]
pub struct LLException {
    pub args: Vec<Rc<dyn Any>>,
    pub error_value: Option<Rc<dyn Any>>,
}

impl LLException {
    /// Upstream `__init__(*args, error_value=UNDEFINED_ERROR_VALUE)` at
    /// `:35-40`.
    pub fn new(args: Vec<Rc<dyn Any>>, error_value: Option<Rc<dyn Any>>) -> Self {
        Self { args, error_value }
    }
}

impl std::fmt::Display for LLException {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "<LLException>")
    }
}

impl std::error::Error for LLException {}

/// What escapes `LLFrame.eval`: upstream raises `LLException(etype, evalue)`,
/// which the caller's `eval_block` catches, or `LLInterpreter.eval_graph`
/// re-raises the typed pair to the public caller.
#[derive(Debug)]
pub enum FrameError {
    /// `LLException.args == (etype, evalue)`.
    LLException {
        etype: LLValue,
        evalue: LLValue,
    },
    Task(TaskError),
}

impl From<TaskError> for FrameError {
    fn from(err: TaskError) -> Self {
        FrameError::Task(err)
    }
}

impl FrameError {
    pub(crate) fn into_task_error(self) -> TaskError {
        match self {
            FrameError::LLException { etype, .. } => TaskError {
                message: format!(
                    "llinterp.py LLInterpreter.eval_graph: unhandled LLException: etype={etype:?}"
                ),
            },
            FrameError::Task(e) => e,
        }
    }
}

/// Port of upstream `class LLFatalError(Exception)` at `:56-58`.
#[derive(Debug, Clone)]
pub struct LLFatalError(pub Vec<String>);

impl std::fmt::Display for LLFatalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0.join(": "))
    }
}

impl std::error::Error for LLFatalError {}

/// Port of upstream `class LLAssertFailure(Exception)` at `:60-61`.
#[derive(Debug, Clone)]
pub struct LLAssertFailure;

impl std::fmt::Display for LLAssertFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("LLAssertFailure")
    }
}

impl std::error::Error for LLAssertFailure {}

/// Port of upstream `class PleaseOverwriteStoreException(Exception)`.
#[derive(Debug, Clone)]
pub struct PleaseOverwriteStoreException(pub String);

impl std::fmt::Display for PleaseOverwriteStoreException {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for PleaseOverwriteStoreException {}

/// RPython `checkptr(ptr)` (`llinterp.py`).
pub fn checkptr(ptr: &LowLevelValue) -> Result<(), TyperError> {
    match ptr {
        LowLevelValue::Ptr(_) => Ok(()),
        other => Err(TyperError::message(format!(
            "llinterp.checkptr: expected Ptr, got {other:?}"
        ))),
    }
}

/// RPython `checkadr(addr)` (`llinterp.py`).
pub fn checkadr(addr: &LowLevelValue) -> Result<(), TyperError> {
    match addr {
        LowLevelValue::Address(_) => Ok(()),
        other => Err(TyperError::message(format!(
            "llinterp.checkadr: expected Address, got {other:?}"
        ))),
    }
}

/// Concrete low-level value used by the local `LLFrame` port.
///
/// Upstream `LLFrame.bindings` stores arbitrary concrete Python objects.
/// Rust does not have that object model, so this enum carries
/// the primitive shapes currently produced by local lltyped graphs.
#[derive(Clone, Debug, PartialEq)]
pub enum LLValue {
    Void,
    Int(i64),
    /// `SignedLongLongLong` (`r_longlonglong`).
    Int128(i128),
    /// `UnsignedLongLongLong` (`r_ulonglonglong`).
    UInt128(u128),
    /// `lltype.Number` value: a `build_int` instance (`r_uchar`, …).
    /// The i128 is the stored `ConstValue::RInt` / `LowLevelValue::Number`
    /// payload (`unsigned_int.__new__` masks to a non-negative integer).
    Number(RIntClass, i128),
    Bool(bool),
    Float(u64),
    Str(String),
    Ptr(Box<_ptr>),
    InteriorPtr(Arc<_interior_ptr>),
    Address(_address),
    Const(ConstValue),
}

impl LLValue {
    fn into_any(self) -> Rc<dyn Any> {
        match self {
            LLValue::Void => Rc::new(()) as Rc<dyn Any>,
            LLValue::Int(n) => Rc::new(n) as Rc<dyn Any>,
            LLValue::Int128(n) => Rc::new(n) as Rc<dyn Any>,
            LLValue::UInt128(u) => Rc::new(u) as Rc<dyn Any>,
            LLValue::Number(c, v) => Rc::new(ConstValue::rint(c, v)) as Rc<dyn Any>,
            LLValue::Bool(b) => Rc::new(b) as Rc<dyn Any>,
            LLValue::Float(bits) => Rc::new(f64::from_bits(bits)) as Rc<dyn Any>,
            LLValue::Str(s) => Rc::new(s) as Rc<dyn Any>,
            LLValue::Ptr(p) => Rc::new(LowLevelValue::Ptr(p)) as Rc<dyn Any>,
            LLValue::InteriorPtr(p) => Rc::new(LowLevelValue::InteriorPtr(p)) as Rc<dyn Any>,
            LLValue::Address(a) => Rc::new(LowLevelValue::Address(a)) as Rc<dyn Any>,
            LLValue::Const(c) => Rc::new(c) as Rc<dyn Any>,
        }
    }

    fn as_i64(&self, opname: &str) -> Result<i64, TaskError> {
        match self {
            LLValue::Int(n) => Ok(*n),
            other => Err(TaskError {
                message: format!("llinterp.py:405 {opname}: expected Signed, got {other:?}"),
            }),
        }
    }

    fn as_bool(&self, opname: &str) -> Result<bool, TaskError> {
        match self {
            LLValue::Bool(b) => Ok(*b),
            other => Err(TaskError {
                message: format!("llinterp.py:405 {opname}: expected Bool, got {other:?}"),
            }),
        }
    }

    fn as_f64(&self, opname: &str) -> Result<f64, TaskError> {
        match self {
            LLValue::Float(bits) => Ok(f64::from_bits(*bits)),
            other => Err(TaskError {
                message: format!(
                    "llinterp.py LLFrame.getval {opname}: expected Float, got {other:?}"
                ),
            }),
        }
    }

    fn as_ptr(&self, opname: &str) -> Result<&_ptr, TaskError> {
        match self {
            LLValue::Ptr(p) => Ok(p.as_ref()),
            other => Err(TaskError {
                message: format!(
                    "llinterp.py LLFrame.getval {opname}: expected Ptr, got {other:?}"
                ),
            }),
        }
    }

    /// The pointer whose `typeOf(obj).TO` an operation reads.
    fn as_typed_ptr(&self, opname: &str) -> Result<&_ptr, TaskError> {
        match self {
            LLValue::InteriorPtr(_) => Err(TaskError {
                message: format!("{opname}: TypeError: typeOf('_interior_ptr' object)"),
            }),
            other => other.as_ptr(opname),
        }
    }

    fn as_address(&self, opname: &str) -> Result<&_address, TaskError> {
        match self {
            LLValue::Address(a) => Ok(a),
            other => Err(TaskError {
                message: format!(
                    "llinterp.py LLFrame.getval {opname}: expected Address, got {other:?}"
                ),
            }),
        }
    }

    fn truth(&self) -> bool {
        match self {
            LLValue::Void => false,
            LLValue::Int(n) => *n != 0,
            LLValue::Int128(n) => *n != 0,
            LLValue::UInt128(u) => *u != 0,
            LLValue::Number(c, v) => !rint_value(*c, &RIntPayload::Small(*v)).is_zero(),
            LLValue::Bool(b) => *b,
            LLValue::Float(bits) => f64::from_bits(*bits) != 0.0,
            LLValue::Str(s) => !s.is_empty(),
            LLValue::Ptr(p) => p.nonzero(),
            LLValue::InteriorPtr(p) => p.nonzero(),
            LLValue::Address(a) => a.nonzero(),
            LLValue::Const(ConstValue::None) => false,
            LLValue::Const(_) => true,
        }
    }
}

/// Number carrier for a `build_int` instance (`r_uchar`, `r_uint`, …).
/// `LowLevelType._enforce` requires `typeOf(value) == concretetype`, so
/// the class lives on the value (`LLValue::Number`), matching
/// `ConstValue::RInt` / `LowLevelValue::Number`.
fn rint_to_llvalue(class: RIntClass, v: i128) -> LLValue {
    LLValue::Number(class, v)
}

fn singlefloat_to_llvalue(bits: u32) -> LLValue {
    LLValue::Float((f32::from_bits(bits) as f64).to_bits())
}

fn longfloat_to_llvalue(bits: u64) -> LLValue {
    LLValue::Float(bits)
}

/// Map a `ConstValue` onto the `LLValue` carrier `LowLevelType._enforce`
/// accepts for that value's type (`typeOf`). Shared by Constants,
/// `any_to_llvalue`, and [`constvalue_to_llvalue_of_type`].
fn llvalue_from_constvalue(v: &ConstValue) -> LLValue {
    match v {
        ConstValue::Int(n) => LLValue::Int(*n),
        ConstValue::UInt(n) => LLValue::Int(*n as i64),
        ConstValue::Int128(n) => LLValue::Int128(*n),
        ConstValue::UInt128(u) => LLValue::UInt128(*u),
        ConstValue::RInt(class, v, _) => rint_to_llvalue(*class, v.small_or_unreachable()),
        ConstValue::Bool(b) => LLValue::Bool(*b),
        ConstValue::Float(bits) => LLValue::Float(*bits),
        ConstValue::SingleFloat(bits) => singlefloat_to_llvalue(*bits),
        ConstValue::LongFloat(bits) => longfloat_to_llvalue(*bits),
        ConstValue::UniChar(cp) => unichr_from_i128(i128::from(*cp))
            .unwrap_or_else(|_| LLValue::Const(ConstValue::UniChar(*cp))),
        // Item 2 string split: ByteStr is the Python 2 `str` shape and
        // is the only string carrier upstream `LLInterpreter` produces
        // here. Each byte maps to the char with the same code (0..=255),
        // the same carrier `chr` produces. UniStr falls through to the
        // Const carrier so callers see the type-mismatch shape rather
        // than a silent rewrap.
        ConstValue::ByteStr(s) => LLValue::Str(s.iter().map(|&b| b as char).collect()),
        ConstValue::None => LLValue::Void,
        ConstValue::LLPtr(p) => LLValue::Ptr(p.clone()),
        ConstValue::LLInteriorPtr(p) => LLValue::InteriorPtr(p.clone()),
        ConstValue::LLAddress(a) => LLValue::Address(a.clone()),
        other => LLValue::Const(other.clone()),
    }
}

fn const_to_llvalue(c: &Constant) -> LLValue {
    match &c.value {
        // `_we_are_jitted` is `CDefinedIntSymbolic(default=0)`;
        // the llinterp runs the non-jitted arm.
        ConstValue::SpecTag(tag) if *tag == WE_ARE_JITTED_TAG_ID => match &c.concretetype {
            Some(LowLevelType::Bool) => LLValue::Bool(false),
            _ => LLValue::Int(0),
        },
        // `malloc_zero_filled` is `CDefinedIntSymbolic('MALLOC_ZERO_FILLED', default=0)`.
        // `new_malloc` passes it to `int_is_true` at Signed. Default 0
        // makes `int_is_true` false, so the llinterp takes the false
        // link and stores `hash = 0`.
        ConstValue::SpecTag(tag) if *tag == MALLOC_ZERO_FILLED_TAG_ID => LLValue::Int(0),
        // `LLFrame.getval`: `if isinstance(val, ComputedIntSymbolic):
        // val = val.compute_fn()`.
        ConstValue::InheritanceId { value, .. } => LLValue::Int(*value),
        other => llvalue_from_constvalue(other),
    }
}

/// Map a ConstValue result of `RESTYPE` onto the `LLValue` carrier
/// `LowLevelType._enforce` accepts (`LLFrame.setvar` / `getval`).
/// Used by `LLFrame.op_force_cast` for Number, SingleFloat, LongFloat
/// and UniChar (`ll2ctypes.force_cast` / `cast_primitive` results).
fn constvalue_to_llvalue_of_type(
    RESTYPE: &LowLevelType,
    cv: ConstValue,
) -> Result<LLValue, TaskError> {
    match (RESTYPE, cv) {
        (_, ConstValue::RInt(n, v, _)) => Ok(rint_to_llvalue(n, v.small_or_unreachable())),
        (LowLevelType::SingleFloat, ConstValue::SingleFloat(bits)) => {
            Ok(singlefloat_to_llvalue(bits))
        }
        (LowLevelType::LongFloat, ConstValue::LongFloat(bits)) => Ok(longfloat_to_llvalue(bits)),
        (LowLevelType::UniChar, ConstValue::UniChar(cp)) => unichr_from_i128(i128::from(cp)),
        (_, other) => Ok(llvalue_from_constvalue(&other)),
    }
}

/// HostObject class carried on an etype / `llexitcase` Constant.
fn host_class_object(value: &ConstValue) -> Option<&HostObject> {
    match value {
        ConstValue::HostObject(obj) if obj.is_class() => Some(obj),
        _ => None,
    }
}

/// `LLInterpreter.find_exception`: resolve an `LLException` etype to a
/// host exception class. Flow-level exceptions carry the host class as
/// `LLValue::Const`; rtyped exceptions carry an `OBJECT_VTABLE` pointer
/// whose `name.chars` equal `cls.__name__`. A subclass vtable inlines the
/// parent as `super` (`cast_vtable_to_typeptr`).
fn find_exception(etype: &LLValue) -> Result<HostObject, TaskError> {
    match etype {
        LLValue::Const(c) => host_class_object(c).cloned().ok_or_else(|| TaskError {
            message: "LLInterpreter.find_exception: etype is not a class".to_string(),
        }),
        LLValue::Ptr(p) => {
            let name = vtable_exception_name(p).ok_or_else(unmatched_ll_exception)?;
            enumerate_exceptions_top_down()
                .into_iter()
                .find(|cls| cls.simple_name() == name)
                .ok_or_else(unmatched_ll_exception)
        }
        _ => Err(TaskError {
            message: "LLInterpreter.find_exception: etype is not a class".to_string(),
        }),
    }
}

fn unmatched_ll_exception() -> TaskError {
    TaskError {
        message: "LLInterpreter.find_exception: couldn't match exception, maybe it has RPython attributes like OSError?".to_string(),
    }
}

/// `"".join(klass.name.chars)` over an `OBJECT_VTABLE` pointer. Follow
/// `super` until a struct with a `name` field is found
/// (`cast_vtable_to_typeptr`).
fn vtable_exception_name(p: &_ptr) -> Option<String> {
    let mut current = LowLevelValue::Ptr(Box::new(p.clone()));
    loop {
        if let Ok(name_lv) = ll_getattr(&current, "name") {
            return join_str_chars(&name_lv);
        }
        current = ll_getattr(&current, "super").ok()?;
    }
}

/// Field read used by `LLFrame.op_getfield` / `op_getinteriorfield`.
fn ll_getattr(value: &LowLevelValue, field: &str) -> Result<LowLevelValue, String> {
    match value {
        LowLevelValue::Ptr(p) => p.getattr(field),
        LowLevelValue::InteriorPtr(ip) => ip.getattr(field),
        other => Err(format!("getattr {field}: not a struct: {other:?}")),
    }
}

/// `"".join(name.chars)` — `name` is `Ptr(rstr.STR)`; `chars` is the
/// inlined `Array(Char)` read the same way as `op_getarrayitem`.
fn join_str_chars(name_lv: &LowLevelValue) -> Option<String> {
    let str_ptr = match name_lv {
        LowLevelValue::Ptr(p) if p.nonzero() => p.as_ref(),
        _ => return None,
    };
    let chars_lv = str_ptr.getattr("chars").ok()?;
    let mut s = String::new();
    let mut i = 0i64;
    loop {
        let item = match &chars_lv {
            LowLevelValue::Ptr(p) => p.getitem(i).ok(),
            LowLevelValue::InteriorPtr(ip) => ip.getitem(i).ok(),
            _ => return None,
        };
        match item {
            Some(LowLevelValue::Char(c)) => {
                s.push(c);
                i += 1;
            }
            _ => break,
        }
    }
    Some(s)
}

/// Inverse of the `LowLevelValue` arm of [`any_to_llvalue`]: convert an
/// `LLValue` into the `lltype::LowLevelValue` a heap cell stores. A Char is
/// carried as a one-char `Str` (see the `LowLevelValue::Char` arm below).
fn llvalue_to_lowlevel(value: &LLValue, opname: &str) -> Result<LowLevelValue, TaskError> {
    match value {
        LLValue::Void => Ok(LowLevelValue::Void),
        LLValue::Int(n) => Ok(LowLevelValue::Signed(*n)),
        LLValue::Int128(n) => Ok(LowLevelValue::SignedLongLongLong(*n)),
        LLValue::UInt128(u) => Ok(LowLevelValue::UnsignedLongLongLong(*u)),
        LLValue::Bool(b) => Ok(LowLevelValue::Bool(*b)),
        LLValue::Float(bits) => Ok(LowLevelValue::Float(*bits)),
        LLValue::Ptr(p) => Ok(LowLevelValue::Ptr(p.clone())),
        LLValue::InteriorPtr(p) => Ok(LowLevelValue::InteriorPtr(p.clone())),
        LLValue::Address(a) => Ok(LowLevelValue::Address(a.clone())),
        LLValue::Str(s) if s.chars().count() == 1 => {
            Ok(LowLevelValue::Char(s.chars().next().expect("one char")))
        }
        other => Err(TaskError {
            message: format!("llinterp.py:405 {opname}: cannot store {other:?} into a heap cell"),
        }),
    }
}

/// Convert `value` to a `LowLevelValue` of the function's `RESULT` type
/// (`llinterp.py` `perform_call` returns the graph's own typed value).
/// Int→Char / Int→UniChar are casts (`chr`); stores use
/// [`llvalue_to_lowlevel_for_store`] instead.
fn llvalue_to_lowlevel_of_type(
    value: &LLValue,
    RESULT: &LowLevelType,
    opname: &str,
) -> Result<LowLevelValue, TaskError> {
    match (RESULT, value) {
        (LowLevelType::UniChar, LLValue::Int(n)) => {
            if !(0..=0x10_FFFF).contains(n) {
                return Err(TaskError {
                    message: format!("{opname}: {n} is not a valid UniChar"),
                });
            }
            Ok(LowLevelValue::UniChar(*n as u32))
        }
        (LowLevelType::Char, LLValue::Int(n)) => {
            let c = char::from_u32(*n as u32).ok_or_else(|| TaskError {
                message: format!("{opname}: {n} is not a valid Char"),
            })?;
            Ok(LowLevelValue::Char(c))
        }
        _ => llvalue_to_lowlevel_matching_carrier(value, RESULT, opname),
    }
}

/// Carrier re-spelling of the same lltype: Number class, word Int into
/// Signed/Unsigned, 128-bit, Char/UniChar one-char Str, float-width Float.
fn llvalue_to_lowlevel_matching_carrier(
    value: &LLValue,
    TYPE: &LowLevelType,
    opname: &str,
) -> Result<LowLevelValue, TaskError> {
    match (TYPE, value) {
        (LowLevelType::Unsigned, LLValue::Int(n)) => Ok(LowLevelValue::Unsigned(*n as u64)),
        (LowLevelType::Number(n), LLValue::Number(c, v)) if *c == n._type => {
            Ok(LowLevelValue::Number(n.clone(), *v))
        }
        (LowLevelType::SignedLongLongLong, LLValue::Int128(n)) => {
            Ok(LowLevelValue::SignedLongLongLong(*n))
        }
        (LowLevelType::UnsignedLongLongLong, LLValue::UInt128(u)) => {
            Ok(LowLevelValue::UnsignedLongLongLong(*u))
        }
        (
            LowLevelType::Number(_)
            | LowLevelType::SignedLongLongLong
            | LowLevelType::UnsignedLongLongLong,
            other,
        ) => Err(TaskError {
            message: format!("{opname}: {other:?} is not a {TYPE:?} value"),
        }),
        // `cast_int_to_unichar` gives a one-char unicode, like the
        // `UniChar` constant `LLFrame.getval` accepts.
        (LowLevelType::UniChar, LLValue::Str(s) | LLValue::Const(ConstValue::UniStr(s)))
            if s.chars().count() == 1 =>
        {
            let c = s.chars().next().expect("one char");
            Ok(LowLevelValue::UniChar(u32::from(c)))
        }
        (LowLevelType::UniChar, LLValue::Const(ConstValue::UniChar(cp))) => {
            Ok(LowLevelValue::UniChar(*cp))
        }
        (LowLevelType::Char, LLValue::Str(s)) if s.chars().count() == 1 => {
            Ok(LowLevelValue::Char(s.chars().next().expect("one char")))
        }
        (LowLevelType::SingleFloat, LLValue::Float(bits)) => Ok(LowLevelValue::SingleFloat(
            (f64::from_bits(*bits) as f32).to_bits(),
        )),
        (LowLevelType::LongFloat, LLValue::Float(bits)) => Ok(LowLevelValue::LongFloat(*bits)),
        _ => llvalue_to_lowlevel(value, opname),
    }
}

/// `_ptr.__setattr__` / `_ptr.__setitem__`: a store checks
/// `typeOf(val) == T` and raises TypeError on mismatch — it never
/// converts. Re-spell the carrier for the same lltype; reject a value
/// whose lltype differs from the cell.
fn llvalue_to_lowlevel_for_store(
    value: &LLValue,
    cell_ty: &LowLevelType,
    opname: &str,
) -> Result<LowLevelValue, TaskError> {
    let stored = llvalue_to_lowlevel_matching_carrier(value, cell_ty, opname)?;
    let stored_ty = try_typeOf_value(&stored).map_err(|e| TaskError {
        message: format!("{opname}: {e}"),
    })?;
    if stored_ty != *cell_ty {
        return Err(TaskError {
            message: format!("{opname}: {value:?} is not a {cell_ty:?} value"),
        });
    }
    Ok(stored)
}

fn any_to_llvalue(value: &Rc<dyn Any>) -> Result<LLValue, TaskError> {
    if let Some(v) = value.downcast_ref::<LLValue>() {
        return Ok(v.clone());
    }
    if let Some(v) = value.downcast_ref::<ConstValue>() {
        return Ok(llvalue_from_constvalue(v));
    }
    if let Some(v) = value.downcast_ref::<LowLevelValue>() {
        return match v {
            LowLevelValue::Void => Ok(LLValue::Void),
            LowLevelValue::Signed(n) => Ok(LLValue::Int(*n)),
            LowLevelValue::Unsigned(n) => Ok(LLValue::Int(*n as i64)),
            LowLevelValue::Number(n, v) => Ok(rint_to_llvalue(n._type, *v)),
            LowLevelValue::SignedLongLongLong(n) => Ok(LLValue::Int128(*n)),
            LowLevelValue::UnsignedLongLongLong(u) => Ok(LLValue::UInt128(*u)),
            LowLevelValue::Bool(b) => Ok(LLValue::Bool(*b)),
            LowLevelValue::Float(bits) => Ok(LLValue::Float(*bits)),
            // `r_singlefloat.__float__` / `LLInterpreter.eval_graph`: the
            // host value is an f64; `LLValue::Float` stores those bits.
            // f32→f64 widening is exact, so the SingleFloat result arm
            // (`llvalue_to_lowlevel_of_type`) narrows back to the same bits.
            LowLevelValue::SingleFloat(bits) => Ok(singlefloat_to_llvalue(*bits)),
            LowLevelValue::LongFloat(bits) => Ok(longfloat_to_llvalue(*bits)),
            LowLevelValue::Char(c) => Ok(LLValue::Str(c.to_string())),
            LowLevelValue::UniChar(c) => unichr_from_i128(i128::from(*c)),
            LowLevelValue::Address(a) => Ok(LLValue::Address(a.clone())),
            LowLevelValue::Ptr(p) => Ok(LLValue::Ptr(p.clone())),
            LowLevelValue::InteriorPtr(p) => Ok(LLValue::InteriorPtr(p.clone())),
            other => Err(TaskError {
                message: format!(
                    "llinterp.py:84 LLInterpreter.eval_graph — unsupported LowLevelValue {other:?}"
                ),
            }),
        };
    }
    if let Some(v) = value.downcast_ref::<i64>() {
        return Ok(LLValue::Int(*v));
    }
    if let Some(v) = value.downcast_ref::<i128>() {
        return Ok(LLValue::Int128(*v));
    }
    if let Some(v) = value.downcast_ref::<u128>() {
        return Ok(LLValue::UInt128(*v));
    }
    if let Some(v) = value.downcast_ref::<bool>() {
        return Ok(LLValue::Bool(*v));
    }
    if let Some(v) = value.downcast_ref::<f64>() {
        return Ok(LLValue::Float(v.to_bits()));
    }
    if let Some(v) = value.downcast_ref::<String>() {
        return Ok(LLValue::Str(v.clone()));
    }
    if value.downcast_ref::<()>().is_some() {
        return Ok(LLValue::Void);
    }
    Err(TaskError {
        message: "llinterp.py:84 LLInterpreter.eval_graph — unsupported concrete argument type"
            .to_string(),
    })
}

/// The field name is the Constant's byte string (`llinterp.py` `op_getfield`
/// `getattr(obj, field)`); the lltype layer spells the same name as its UTF-8
/// `String`.
fn field_name(val: &LLValue, opname: &str) -> Result<String, TaskError> {
    let no_field = |s: &str| TaskError {
        message: format!("{opname}: field name {s:?} names no field"),
    };
    match val {
        LLValue::Str(s) => {
            let mut bytes = Vec::with_capacity(s.len());
            for c in s.chars() {
                if c > '\u{ff}' {
                    return Err(no_field(s));
                }
                bytes.push(c as u8);
            }
            String::from_utf8(bytes).map_err(|_| no_field(s))
        }
        LLValue::Const(ConstValue::ByteStr(b)) => String::from_utf8(b.clone()).map_err(|_| {
            let s: String = b.iter().map(|&c| c as char).collect();
            no_field(&s)
        }),
        LLValue::Const(ConstValue::UniStr(s)) => Ok(s.clone()),
        other => Err(TaskError {
            message: format!("{opname}: expected a field name, got {other:?}"),
        }),
    }
}

/// Host Python shifts (`opimpl.py` `get_primitive_op_src` `int_lshift` /
/// `op_int_rshift` / `op_uint_lshift` / `op_uint_rshift`): `y < 0` raises
/// `ValueError("negative shift count")`. For `y >= 64`, lshift is 0 (low 64
/// bits of a big int); signed rshift is `-1` if `x < 0` else `0`; unsigned
/// rshift is 0.
fn signed_lshift(x: i64, y: i64) -> Result<i64, TaskError> {
    if y < 0 {
        Err(TaskError {
            message: "ValueError: negative shift count".to_string(),
        })
    } else if y >= 64 {
        Ok(0)
    } else {
        Ok(x.wrapping_shl(y as u32))
    }
}

fn signed_rshift(x: i64, y: i64) -> Result<i64, TaskError> {
    if y < 0 {
        Err(TaskError {
            message: "ValueError: negative shift count".to_string(),
        })
    } else if y >= 64 {
        Ok(if x < 0 { -1 } else { 0 })
    } else {
        Ok(x >> y)
    }
}

fn unsigned_lshift(x: u64, y: i64) -> Result<u64, TaskError> {
    if y < 0 {
        Err(TaskError {
            message: "ValueError: negative shift count".to_string(),
        })
    } else if y >= 64 {
        Ok(0)
    } else {
        Ok(x.wrapping_shl(y as u32))
    }
}

fn unsigned_rshift(x: u64, y: i64) -> Result<u64, TaskError> {
    if y < 0 {
        Err(TaskError {
            message: "ValueError: negative shift count".to_string(),
        })
    } else if y >= 64 {
        Ok(0)
    } else {
        Ok(x >> y)
    }
}

/// `chr` / Char carrier: one Latin-1 byte per code point, the 1-byte
/// [`ConstValue::ByteStr`] `op_char_*` / `op_cast_char_to_int` match on.
/// UTF-8 would turn a non-ASCII Char into two bytes.
fn str_as_char_bytes(s: &str) -> ConstValue {
    ConstValue::ByteStr(s.chars().map(|c| c as u8).collect())
}

/// Convert an `LLValue` operand for `LLOp.fold`. `ty` is the op
/// argument's concretetype (`LLFrame.getval` / `lltype.enforce`):
/// Unsigned → [`ConstValue::UInt`], Char → 1-byte [`ConstValue::ByteStr`],
/// UniChar → [`ConstValue::UniStr`], Number → [`ConstValue::RInt`].
fn llvalue_to_constvalue(v: &LLValue, ty: Option<&LowLevelType>) -> ConstValue {
    match (ty, v) {
        (
            Some(&LowLevelType::Unsigned) | Some(&LowLevelType::UnsignedLongLong),
            LLValue::Int(n),
        ) => ConstValue::UInt(*n as u64),
        (Some(&LowLevelType::Char), LLValue::Str(s)) => str_as_char_bytes(s),
        (Some(&LowLevelType::Char), LLValue::Const(ConstValue::ByteStr(b))) => {
            ConstValue::ByteStr(b.clone())
        }
        (Some(&LowLevelType::UniChar), LLValue::Str(s)) => ConstValue::uni_str(s),
        (Some(&LowLevelType::UniChar), LLValue::Const(ConstValue::UniStr(s))) => {
            ConstValue::UniStr(s.clone())
        }
        (Some(&LowLevelType::UniChar), LLValue::Const(ConstValue::UniChar(cp))) => {
            LowLevelValue::unichar_constvalue(*cp)
        }
        (Some(&LowLevelType::Number(_)), LLValue::Number(c, n)) => ConstValue::rint(*c, *n),
        _ => match v {
            LLValue::Int(n) => ConstValue::Int(*n),
            LLValue::Int128(n) => ConstValue::Int128(*n),
            LLValue::UInt128(n) => ConstValue::UInt128(*n),
            LLValue::Number(c, n) => ConstValue::rint(*c, *n),
            LLValue::Bool(b) => ConstValue::Bool(*b),
            LLValue::Float(bits) => ConstValue::Float(*bits),
            LLValue::Void => ConstValue::None,
            LLValue::Str(s) => str_as_char_bytes(s),
            LLValue::Ptr(p) => ConstValue::LLPtr(p.clone()),
            LLValue::InteriorPtr(p) => ConstValue::LLInteriorPtr(p.clone()),
            LLValue::Address(a) => ConstValue::LLAddress(a.clone()),
            LLValue::Const(ConstValue::UniStr(s)) => ConstValue::UniStr(s.clone()),
            LLValue::Const(ConstValue::ByteStr(b)) => ConstValue::ByteStr(b.clone()),
            LLValue::Const(_) => ConstValue::Placeholder,
        },
    }
}

fn constvalue_to_llvalue(v: ConstValue) -> Result<LLValue, TaskError> {
    match v {
        ConstValue::Int128(n) => Ok(LLValue::Int128(n)),
        ConstValue::UInt128(n) => Ok(LLValue::UInt128(n)),
        ConstValue::Bool(b) => Ok(LLValue::Bool(b)),
        ConstValue::Int(n) => Ok(LLValue::Int(n)),
        other => Err(TaskError {
            message: format!(
                "llinterp.py:273 LLFrame.getoperationhandler — unexpected opimpl result {other:?}"
            ),
        }),
    }
}

fn call_wide_int_opimpl(opname: &str, vals: &[LLValue]) -> Result<LLValue, TaskError> {
    let args: Vec<ConstValue> = vals
        .iter()
        .map(|v| llvalue_to_constvalue(v, None))
        .collect();
    let f = opimpl::raising_op_impl(opname).ok_or_else(|| TaskError {
        message: format!(
            "llinterp.py:273 LLFrame.getoperationhandler — op_{opname} not yet ported"
        ),
    })?;
    match f(&args) {
        Ok(v) => constvalue_to_llvalue(v),
        Err(e) => Err(TaskError { message: e.message }),
    }
}

/// `LLFrame.getoperationhandler` fallback (`llinterp.py`):
/// `getattr(self, 'op_'+opname, None)` then
/// `lloperation.LL_OPERATIONS[opname].fold`. `LLOp.fold` calls the
/// opimpl body (`opimpl.get_op_impl` when `canrun`) with the typed
/// operand values and lets its exception propagate.
fn call_opimpl_fold(
    opname: &str,
    vals: &[LLValue],
    arg_tys: &[Option<LowLevelType>],
) -> Result<LLValue, TaskError> {
    let args: Vec<ConstValue> = vals
        .iter()
        .enumerate()
        .map(|(i, v)| llvalue_to_constvalue(v, arg_tys.get(i).and_then(|t| t.as_ref())))
        .collect();
    match opimpl::eval_op_impl(opname, &args) {
        Ok(Some(v)) => Ok(llvalue_from_constvalue(&v)),
        Ok(None) => Err(TaskError {
            message: format!(
                "llinterp.py:273 LLFrame.getoperationhandler — op_{opname} not yet ported"
            ),
        }),
        Err(e) => Err(TaskError { message: e.message }),
    }
}

/// `opimpl.py` `op_cast_float_to_int(f)`: `intmask(int(f))`. `int(inf)`
/// raises `OverflowError`, `int(nan)` raises `ValueError`; finite values
/// truncate toward zero then wrap to the low 64 bits.
fn op_cast_float_to_int(f: f64) -> Result<i64, TaskError> {
    if f.is_infinite() {
        return Err(TaskError {
            message: "OverflowError: cannot convert float infinity to integer".to_string(),
        });
    }
    if f.is_nan() {
        return Err(TaskError {
            message: "ValueError: cannot convert float NaN to integer".to_string(),
        });
    }
    let t = f.trunc();
    if t.abs() < 2f64.powi(127) {
        Ok((t as i128) as i64)
    } else {
        Ok(0)
    }
}

fn lowlevel_to_llvalue(value: LowLevelValue, opname: &str) -> Result<LLValue, TaskError> {
    any_to_llvalue(&(Rc::new(value) as Rc<dyn Any>)).map_err(|e| TaskError {
        message: format!("{opname}: {}", e.message),
    })
}

fn dummy_interpreter() -> Rc<LLInterpreter> {
    let ann = RPythonAnnotator::new(None, None, None, false);
    let typer = Rc::new(RPythonTyper::new(&ann));
    Rc::new(LLInterpreter::new(typer, false, None))
}

/// `LLFrame.perform_call` starts `fobj = f._obj` (`_ptr._obj` →
/// `_getobj(check=True)`). Map a delayed-pointer error into `TaskError`.
fn func_from_ptr(p: &_ptr, opname: &str) -> Result<_func, TaskError> {
    match p._obj() {
        Ok(_ptr_obj::Func(f)) => Ok(f),
        Ok(other) => Err(TaskError {
            message: format!("{opname}: expected a function pointer, got {other:?}"),
        }),
        Err(_) => Err(TaskError {
            message: format!("{opname}: DelayedPointer"),
        }),
    }
}

/// `ll_math.py ll_math_frexp`: `if not isfinite(x) or not x: return (x, 0)`,
/// otherwise mantissa in `[0.5, 1)` (or `(-1, -0.5]`) with
/// `f == mant * 2**exp`. Subnormals start the unbiased exponent at
/// `-1021` so the smallest positive subnormal is `(0.5, -1073)`.
pub(crate) fn python_frexp(f: f64) -> (f64, i32) {
    if !f.is_finite() || f == 0.0 {
        return (f, 0);
    }
    let bits = f.to_bits();
    let sign = bits & (1u64 << 63);
    let exp_raw = ((bits >> 52) & 0x7ff) as i32;
    let mut frac = bits & ((1u64 << 52) - 1);
    if exp_raw == 0 {
        let mut e = -1021;
        while frac < (1u64 << 52) {
            frac <<= 1;
            e -= 1;
        }
        frac &= (1u64 << 52) - 1;
        let mant = f64::from_bits(sign | (1022u64 << 52) | frac);
        (mant, e)
    } else {
        let mant = f64::from_bits(sign | (1022u64 << 52) | frac);
        (mant, exp_raw - 1022)
    }
}

#[cfg(test)]
const TAKE_NEXT: f64 = 2147483648.0; // 2**31

/// `objectmodel._hash_float`.
#[cfg(test)]
pub(crate) fn hash_float_value(f: f64) -> i64 {
    if !f.is_finite() {
        if f.is_infinite() {
            if f < 0.0 { -271828 } else { 314159 }
        } else {
            0
        }
    } else if f == 0.0 {
        0
    } else {
        let (mut v, expo) = python_frexp(f);
        v *= TAKE_NEXT;
        let hipart = v as i64;
        v = (v - hipart as f64) * TAKE_NEXT;
        hipart + (v as i64) + ((expo as i64) << 15)
    }
}

/// `_hash_string` over UniChar ords, then `_ll_strhash`'s `0 → 29872897`
/// fixup (`LLHelpers.ll_strhash` / `objectmodel._hash_string`).
#[cfg(test)]
pub(crate) fn hash_unichar_ords(chars: &[char]) -> i64 {
    let Some(&first) = chars.first() else {
        return -1;
    };
    let mut x = (first as i64) << 7;
    for &c in chars {
        x = 1000003i64.wrapping_mul(x) ^ (c as i64);
    }
    x ^= chars.len() as i64;
    if x == 0 { 29872897 } else { x }
}

/// RPython `TUPLE_TYPE([Float, Signed])` (`rtuple.py`): `Ptr(GcStruct(
/// 'tuple2', ('item0', Float), ('item1', Signed), hints={immutable, noidentity}))`.
fn malloc_frexp_tuple(mant: f64, exp: i32) -> Result<_ptr, TaskError> {
    let body = Struct::gc_with_hints(
        "tuple2",
        vec![
            ("item0".into(), LowLevelType::Float),
            ("item1".into(), LowLevelType::Signed),
        ],
        vec![
            ("immutable".into(), ConstValue::Bool(true)),
            ("noidentity".into(), ConstValue::Bool(true)),
        ],
    );
    let mut p = malloc(
        LowLevelType::Struct(Box::new(body)),
        None,
        MallocFlavor::Gc,
        true,
    )
    .map_err(|e| TaskError { message: e })?;
    p.setattr("item0", LowLevelValue::Float(mant.to_bits()))
        .map_err(|e| TaskError { message: e })?;
    p.setattr("item1", LowLevelValue::Signed(exp as i64))
        .map_err(|e| TaskError { message: e })?;
    Ok(p)
}

fn hlvalue_concretetype(v: &Hlvalue) -> Option<LowLevelType> {
    match v {
        Hlvalue::Variable(var) => var.concretetype(),
        Hlvalue::Constant(c) => c.concretetype.clone(),
    }
}

/// The ophandlers with `need_result_type = True`
/// (`opimpl.py` `op_cast_pointer` / `op_cast_opaque_ptr` /
/// `op_cast_primitive`; `llinterp.py` `LLFrame.op_force_cast`).
fn need_result_type(opname: &str) -> bool {
    matches!(
        opname,
        "cast_pointer" | "cast_opaque_ptr" | "cast_primitive" | "force_cast"
    )
}

/// `LLFrame.perform_call` (`llinterp.py`): `ARGS = typeOf(f).TO.ARGS`
/// must match `graph.getargs()` arity and `isCompatibleType` per slot.
fn validate_graph_funcptr_type(graph: &GraphRef, ARGS: &[LowLevelType]) -> Result<(), TaskError> {
    let graph_b = graph.borrow();
    let args_v = graph_b.getargs();
    if ARGS.len() != args_v.len() {
        return Err(TaskError {
            message: format!(
                "graph with {} args called with wrong func ptr type: {:?}",
                args_v.len(),
                ARGS
            ),
        });
    }
    for (T, v) in ARGS.iter().zip(args_v.iter()) {
        let Some(ct) = hlvalue_concretetype(v) else {
            let expected: Vec<_> = args_v.iter().map(hlvalue_concretetype).collect();
            return Err(TaskError {
                message: format!(
                    "graph with {:?} args called with wrong func ptr type: {:?}",
                    expected, ARGS
                ),
            });
        };
        if !isCompatibleType(T, &ct) {
            let expected: Vec<_> = args_v.iter().map(hlvalue_concretetype).collect();
            return Err(TaskError {
                message: format!(
                    "graph with {:?} args called with wrong func ptr type: {:?}",
                    expected, ARGS
                ),
            });
        }
    }
    Ok(())
}

fn funcptr_ARGS(p: &_ptr) -> Result<Vec<LowLevelType>, TaskError> {
    match &typeOf(p).TO {
        PtrTarget::Func(ft) => Ok(ft.args.clone()),
        other => Err(TaskError {
            message: format!("direct_call: expected a function pointer type, got {other:?}"),
        }),
    }
}

fn funcptr_RESULT(p: &_ptr) -> Result<LowLevelType, TaskError> {
    match &typeOf(p).TO {
        PtrTarget::Func(ft) => Ok(ft.result.clone()),
        other => Err(TaskError {
            message: format!("direct_call: expected a function pointer type, got {other:?}"),
        }),
    }
}

/// `fobj._callable(*args)` for a graphless external (`llexternal` /
/// external function with an `llimpl`). A low-level helper always carries
/// its graph and runs through `perform_call`'s graph arm.
fn invoke_callable(name: &str, args: &[LLValue]) -> Result<LLValue, TaskError> {
    let ll_args: Vec<LowLevelValue> = args
        .iter()
        .map(|a| llvalue_to_lowlevel(a, name))
        .collect::<Result<_, _>>()?;
    match name {
        "math.frexp" => {
            let LowLevelValue::Float(bits) = ll_args.first().ok_or_else(|| TaskError {
                message: "math.frexp: missing argument".to_string(),
            })?
            else {
                return Err(TaskError {
                    message: "math.frexp: expected a Float".to_string(),
                });
            };
            let (mant, exp) = python_frexp(f64::from_bits(*bits));
            Ok(LLValue::Ptr(Box::new(malloc_frexp_tuple(mant, exp)?)))
        }
        "frexp" => {
            // C `math_frexp(x, exp_p)` (`ll_math.py`): write the exponent
            // through the INTP raw array and return the mantissa.
            let LowLevelValue::Float(bits) = ll_args.first().ok_or_else(|| TaskError {
                message: "frexp: missing argument".to_string(),
            })?
            else {
                return Err(TaskError {
                    message: "frexp: expected a Float".to_string(),
                });
            };
            let LowLevelValue::Ptr(exp_p) = ll_args.get(1).ok_or_else(|| TaskError {
                message: "frexp: missing exponent pointer".to_string(),
            })?
            else {
                return Err(TaskError {
                    message: "frexp: expected an INTP exponent pointer".to_string(),
                });
            };
            let (mant, exp) = python_frexp(f64::from_bits(*bits));
            let mut exp_p = (**exp_p).clone();
            exp_p
                .setitem(0, LowLevelValue::Signed(exp as i64))
                .map_err(|e| TaskError { message: e })?;
            Ok(LLValue::Float(mant.to_bits()))
        }
        other => Err(TaskError {
            message: format!(
                "llinterp.py LLFrame.perform_call — graphless funcptr {other} has no _callable table entry"
            ),
        }),
    }
}

fn eval_graph_on_funcptr(
    graph: GraphRef,
    args: &[LowLevelValue],
    RESULT: &LowLevelType,
) -> Result<LowLevelValue, FrameError> {
    let ll_args: Vec<LLValue> = args
        .iter()
        .cloned()
        .map(|v| lowlevel_to_llvalue(v, "eval_funcptr"))
        .collect::<Result<_, _>>()?;
    if let Some(interp) = LLInterpreter::current_interpreter() {
        let frame = Rc::new(RefCell::new(LLFrame::new(graph, ll_args, interp.clone())));
        let result = frame.borrow_mut().eval(&interp, frame.clone())?;
        Ok(llvalue_to_lowlevel_of_type(
            &result,
            RESULT,
            "eval_funcptr",
        )?)
    } else {
        let interp = dummy_interpreter();
        let any_args: Vec<Rc<dyn Any>> = args
            .iter()
            .cloned()
            .map(|v| Rc::new(v) as Rc<dyn Any>)
            .collect();
        let result = interp.eval_graph(graph as Rc<dyn Any>, any_args, false)?;
        let ll = any_to_llvalue(&result)?;
        Ok(llvalue_to_lowlevel_of_type(&ll, RESULT, "eval_funcptr")?)
    }
}

/// Run a stored adtmeth funcptr (`llinterp.py` `op_direct_call` /
/// `perform_call`): a graph goes through `LLInterpreter.eval_graph` (or
/// a subframe when already interpreting); a graphless funcptr goes
/// through its `_callable` name. An `LLException` from the callee
/// graph propagates unchanged (`LLFrame.perform_call`).
pub fn eval_funcptr(funcptr: &_ptr, args: &[LowLevelValue]) -> Result<LowLevelValue, FrameError> {
    let func = func_from_ptr(funcptr, "eval_funcptr")?;
    let RESULT = funcptr_RESULT(funcptr)?;
    if let Some(graph) = func.graph_ref() {
        let ARGS = funcptr_ARGS(funcptr)?;
        validate_graph_funcptr_type(&graph, &ARGS)?;
        eval_graph_on_funcptr(graph, args, &RESULT)
    } else if let Some(name) = &func._callable {
        let ll_args: Vec<LLValue> = args
            .iter()
            .cloned()
            .map(|v| lowlevel_to_llvalue(v, name))
            .collect::<Result<_, _>>()?;
        let result = invoke_callable(name, &ll_args)?;
        Ok(llvalue_to_lowlevel_of_type(&result, &RESULT, name)?)
    } else {
        Err(FrameError::from(TaskError {
            message: format!(
                "llinterp.py LLFrame.perform_call — don't know how to execute {}",
                func._name
            ),
        }))
    }
}

/// Port of upstream `class LLInterpreter(object)` at `:67-…`.
///
/// Slot layout matches upstream's `__init__` (`:72-82`). The first
/// executable slice covers `eval_graph` (`:84-126`) and the straight-line
/// parts of `LLFrame` (`:214-309`, `:405-525`).
pub struct LLInterpreter {
    /// Upstream `self.bindings = {}` at `:73`. Maps each Variable to
    /// its concrete value during a frame's `eval()`. Stored as
    /// `Vec<(Rc<dyn Any>, Rc<dyn Any>)>` because the bindings carry
    /// heterogeneous (Variable, [`LLValue`]) pairs that callers
    /// downcast at the read site. lltype is now ported under
    /// [`crate::translator::rtyper::lltypesystem::lltype`]; a
    /// follow-up could narrow the value slot to
    /// `lltype::LowLevelValue` once every read site is migrated
    /// off `Rc<dyn Any>::downcast_ref`.
    #[expect(
        clippy::type_complexity,
        reason = "This is the literal nested tuple/list/dict/callable shape at an RPython parity boundary; a wrapper would change structural ownership, while a one-use alias would conceal the audited upstream shape"
    )]
    pub bindings: RefCell<Vec<(Rc<dyn Any>, Rc<dyn Any>)>>,
    /// Upstream `self.typer = typer` at `:74`.
    pub typer: Rc<RPythonTyper>,
    /// `LLInterpreter.__init__`: `self.heap = llheap`.
    pub heap: Rc<dyn Heap>,
    /// Upstream `self.exc_data_ptr = exc_data_ptr` at `:77`.
    pub exc_data_ptr: Option<Rc<dyn Any>>,
    /// Upstream `self.frame_stack = []` at `:78`.
    pub frame_stack: RefCell<Vec<Rc<RefCell<LLFrame>>>>,
    /// Upstream `self.tracer = None` (or `Tracer()`) at `:79-82`.
    pub tracer: Option<Rc<dyn Any>>,
    /// Upstream `self.frame_class = LLFrame` at `:80`. Upstream stores
    /// the class so subclasses can override; the Rust port has only
    /// the one [`LLFrame`] type, so the slot is documented but unused.
    pub frame_class: std::marker::PhantomData<LLFrame>,
    /// `LLInterpreter.eval_graph` resets this to `[]` on entry;
    /// `LLFrame.eval` appends the frame when any error leaves it
    /// (innermost first, matching upstream unwind order).
    pub traceback_frames: RefCell<Vec<Rc<RefCell<LLFrame>>>>,
}

// Upstream module-level `LLInterpreter.current_interpreter = None`
// (`llinterp.py`) plus its mutation in `eval_graph` (`:99`):
// `LLInterpreter.current_interpreter = self`. Carried as a thread-local
// `Weak` pointer so the LLFrame can `current_interpreter()` without
// receiver plumbing, matching upstream's class-attribute lookup.
thread_local! {
    static CURRENT_INTERPRETER: std::cell::RefCell<std::rc::Weak<LLInterpreter>>
        = const { std::cell::RefCell::new(std::rc::Weak::new()) };
}

impl LLInterpreter {
    /// Upstream `LLInterpreter.current_interpreter` class-level slot
    /// (`llinterp.py`) read by `LLFrame` opcode handlers via
    /// `LLInterpreter.current_interpreter`.
    pub fn current_interpreter() -> Option<Rc<LLInterpreter>> {
        CURRENT_INTERPRETER.with(|cell| cell.borrow().upgrade())
    }

    /// Upstream `__init__(self, typer, tracing=True, exc_data_ptr=None)`
    /// at `:72-82`.
    pub fn new(typer: Rc<RPythonTyper>, tracing: bool, exc_data_ptr: Option<Rc<dyn Any>>) -> Self {
        // Upstream `:80-82`: `if tracing: self.tracer = Tracer()` else
        // `self.tracer = None`. The local `Tracer` port is not landed,
        // so the slot stays `None` regardless. The `tracing` arg is
        // accepted for signature parity but not yet observable —
        // documented TODO until `Tracer` lands.
        let _ = tracing;
        Self {
            bindings: RefCell::new(Vec::new()),
            typer,
            heap: Rc::new(LLHeap),
            exc_data_ptr,
            frame_stack: RefCell::new(Vec::new()),
            tracer: None,
            frame_class: std::marker::PhantomData,
            traceback_frames: RefCell::new(Vec::new()),
        }
    }

    /// `LLInterpreter.eval_graph`. An `LLException` that escapes the
    /// entry frame is returned as `FrameError::LLException { etype, evalue }`
    /// with both values kept. Restores `CURRENT_INTERPRETER` and pops
    /// `frame_stack` (depth `debug_assert_eq!`) on every exit.
    ///
    /// Takes `self: &Rc<Self>` because installing a `Weak<Self>` into
    /// the thread-local requires upgrading from a `Rc`, matching
    /// upstream's Python-object identity.
    pub fn eval_graph(
        self: &Rc<Self>,
        graph: Rc<dyn Any>,
        args: Vec<Rc<dyn Any>>,
        _recursive: bool,
    ) -> Result<Rc<dyn Any>, FrameError> {
        // `LLInterpreter.eval_graph`: `llframe = self.frame_class(graph, args, self)`.
        // The local public API still accepts `Rc<dyn Any>` because driver
        // plumbing is not typed yet; the executable leaf accepts the
        // orthodox `GraphRef`.
        let graph = graph
            .downcast::<RefCell<FunctionGraph>>()
            .map_err(|_| TaskError {
                message:
                    "llinterp.py:84 LLInterpreter.eval_graph — expected flowspace::model::GraphRef"
                        .to_string(),
            })?;
        let args: Vec<LLValue> = args.iter().map(any_to_llvalue).collect::<Result<_, _>>()?;
        let llframe = Rc::new(RefCell::new(LLFrame::new(graph, args, self.clone())));
        // `LLInterpreter.eval_graph`: `self.traceback_frames = []`.
        self.traceback_frames.borrow_mut().clear();
        // `LLInterpreter.eval_graph`: `LLInterpreter.current_interpreter = self`.
        // Save the prior value so re-entrant `eval_graph` restores it on return.
        let prior = CURRENT_INTERPRETER.with(|cell| {
            let old = cell.borrow().clone();
            *cell.borrow_mut() = Rc::downgrade(self);
            old
        });
        let old_depth = self.frame_stack.borrow().len();
        let result = llframe.borrow_mut().eval(self, llframe.clone());
        debug_assert_eq!(self.frame_stack.borrow().len(), old_depth);
        if let Err(ref err) = result {
            match err {
                FrameError::LLException { etype, evalue } => {
                    log.method("error", &format!("LLEXCEPTION: {etype:?} {evalue:?}"));
                }
                FrameError::Task(task_err) => {
                    log.method("error", &format!("AN ERROR OCCURED: {task_err}"));
                }
            }
            self.print_traceback();
        }
        CURRENT_INTERPRETER.with(|cell| {
            *cell.borrow_mut() = prior;
        });
        result.map(LLValue::into_any)
    }

    /// `LLInterpreter.print_traceback`: take `traceback_frames`, reverse
    /// (innermost-first → outer first), clear the list, format one header
    /// per frame plus each op of `curr_block`, mark `curr_operation_index`
    /// with `"E  "`, write each line to stderr, return the lines.
    pub fn print_traceback(&self) -> Vec<String> {
        let mut frames = self.traceback_frames.replace(Vec::new());
        frames.reverse();
        let mut lines = Vec::new();
        for frame_rc in frames {
            let frame = frame_rc.borrow();
            let mut logline = format!("{}()", frame.graph.borrow().name);
            let Some(block) = frame.curr_block.clone() else {
                logline.push_str(" <not running yet>");
                lines.push(logline);
                continue;
            };
            // `self.typer.annotator.annotated[block].func.__module__`;
            // KeyError / AttributeError / TypeError → " <unknown module>".
            let module = self.typer.annotator.upgrade().and_then(|ann| {
                let graph = ann
                    .annotated
                    .borrow()
                    .get(&BlockKey::of(&block))
                    .cloned()
                    .flatten()?;
                graph.borrow().func.as_ref()?.module.clone()
            });
            match module {
                Some(module) => {
                    logline.push(' ');
                    logline.push_str(&module);
                }
                None => logline.push_str(" <unknown module>"),
            }
            lines.push(logline);
            let operations = block.borrow().operations.clone();
            for (i, operation) in operations.iter().enumerate() {
                let prefix = if i == frame.curr_operation_index {
                    "E  "
                } else {
                    "   "
                };
                lines.push(format!("{prefix}{operation}"));
            }
        }
        for line in &lines {
            log.method("traceback", line);
        }
        lines
    }
}

/// Port of upstream `class LLFrame(object)` at `llinterp.py-…`.
pub struct LLFrame {
    pub graph: GraphRef,
    args: Vec<LLValue>,
    /// `LLFrame.__init__`: `self.llinterpreter = llinterpreter`.
    /// Weak because `LLInterpreter.traceback_frames` holds frames; an
    /// owning `Rc` would cycle when a caller catches the exception and
    /// `eval_graph` never calls `print_traceback`.
    llinterpreter: Weak<LLInterpreter>,
    /// `LLFrame.__init__`: `self.heap = llinterpreter.heap`.
    heap: Rc<dyn Heap>,
    /// Upstream `self.bindings = {}` at `:221`.
    bindings: HashMap<Variable, LLValue>,
    pub curr_block: Option<BlockRef>,
    pub curr_operation_index: usize,
    pub alloca_objects: Vec<_ptr>,
    /// `(etype, evalue)` pair of a pending `LLException`.
    /// `LLFrame.make_llexception` and a raising `LLFrame.perform_call`
    /// store it here; `LLFrame.eval_block` consumes it on a `canraise`
    /// block or re-raises it out of the frame.
    pending_exception: Option<(LLValue, LLValue)>,
    /// Concretetypes of the current `eval_operation` args. Upstream
    /// `LLFrame.getval` runs `lltype.enforce`, so `LLOp.fold` receives
    /// typed host values (`r_uint`, `chr`, `unichr`, `build_int`).
    /// `LLValue::Int` / `Str` collapse those, and the fold fallback
    /// reapplies this list when building `ConstValue`.
    op_arg_concretetypes: Vec<Option<LowLevelType>>,
}

impl LLFrame {
    /// Upstream `LLFrame.__init__(graph, args, llinterpreter)` at
    /// `llinterp.py`.
    fn new(graph: GraphRef, args: Vec<LLValue>, llinterpreter: Rc<LLInterpreter>) -> Self {
        Self {
            graph,
            args,
            llinterpreter: Rc::downgrade(&llinterpreter),
            heap: llinterpreter.heap.clone(),
            bindings: HashMap::new(),
            curr_block: None,
            curr_operation_index: 0,
            alloca_objects: Vec::new(),
            pending_exception: None,
            op_arg_concretetypes: Vec::new(),
        }
    }

    fn llinterpreter(&self) -> Rc<LLInterpreter> {
        self.llinterpreter
            .upgrade()
            .expect("LLFrame.llinterpreter: interpreter dropped while a frame is running")
    }

    /// Upstream `LLFrame.newsubframe`.
    fn newsubframe(&self, graph: GraphRef, args: Vec<LLValue>) -> LLFrame {
        LLFrame::new(graph, args, self.llinterpreter())
    }

    /// Upstream `clear` at `:233-234`.
    fn clear(&mut self) {
        self.bindings.clear();
    }

    /// Upstream `fillvars` at `:236-244`.
    fn fillvars(&mut self, block: &BlockRef, values: &[LLValue]) -> Result<(), TaskError> {
        let vars = block.borrow().inputargs.clone();
        if vars.len() != values.len() {
            return Err(TaskError {
                message: format!(
                    "llinterp.py:236 block received {} args, expected {}",
                    values.len(),
                    vars.len()
                ),
            });
        }
        for (var, val) in vars.iter().zip(values.iter()) {
            self.setvar(var, val.clone())?;
        }
        Ok(())
    }

    /// Upstream `setvar` at `:246-253`.
    fn setvar(&mut self, var: &Hlvalue, val: LLValue) -> Result<(), TaskError> {
        let Hlvalue::Variable(v) = var else {
            return Ok(());
        };
        let val = self.enforce_value(v.concretetype(), val)?;
        self.bindings.insert(v.clone(), val);
        Ok(())
    }

    /// Upstream `getval` at `:256-268`.
    fn getval(&self, varorconst: &Hlvalue) -> Result<LLValue, TaskError> {
        let val = match varorconst {
            Hlvalue::Constant(c) => const_to_llvalue(c),
            Hlvalue::Variable(v) => self.bindings.get(v).cloned().ok_or_else(|| TaskError {
                message: format!("llinterp.py:256 unbound variable {v}"),
            })?,
        };
        match varorconst {
            Hlvalue::Variable(v) => self.enforce_value(v.concretetype(), val),
            Hlvalue::Constant(c) => self.enforce_value(c.concretetype.clone(), val),
        }
    }

    fn enforce_value(
        &self,
        concretetype: Option<LowLevelType>,
        val: LLValue,
    ) -> Result<LLValue, TaskError> {
        match concretetype {
            None | Some(LowLevelType::Void) => Ok(val),
            Some(
                t @ (LowLevelType::Signed
                | LowLevelType::Unsigned
                | LowLevelType::SignedLongLong
                | LowLevelType::UnsignedLongLong),
            ) => match val {
                LLValue::Int(_) => Ok(val),
                LLValue::Bool(b) => Ok(LLValue::Int(i64::from(b))),
                // `Signed._contains_value` accepts a Symbolic whose
                // `lltype()` is Signed (`AddressOffset.lltype`).
                LLValue::Const(ConstValue::AddressOffset(_))
                    if matches!(t, LowLevelType::Signed) =>
                {
                    Ok(val)
                }
                other => Err(TaskError {
                    message: format!(
                        "llinterp.py:246 type error: expected {}, got {other:?}",
                        t.short_name()
                    ),
                }),
            },
            // `lltype.enforce` / `LowLevelType._enforce`: `typeOf(value)`
            // must equal the Variable's concretetype (`LLFrame.setvar` /
            // `getval`). `typeOf(r_uchar(5))` is UCHAR; a plain int is
            // Signed.
            Some(LowLevelType::Number(n)) => match &val {
                LLValue::Number(c, _) if *c == n._type => Ok(val),
                other => Err(TaskError {
                    message: format!(
                        "llinterp.py:246 type error: expected {}, got {other:?}",
                        n._name
                    ),
                }),
            },
            // `lltype.enforce` / `LowLevelType._enforce`: `typeOf(value)` must
            // equal the Variable's concretetype (`LLFrame.setvar` / `getval`).
            // `typeOf(r_longlonglong)` is `SignedLongLongLong`; `typeOf(int)`
            // is `Signed`; `typeOf(bool)` is `Bool`.
            Some(LowLevelType::SignedLongLongLong) => match val {
                LLValue::Int128(_) => Ok(val),
                other => Err(TaskError {
                    message: format!(
                        "llinterp.py:246 type error: expected SignedLongLongLong, got {other:?}"
                    ),
                }),
            },
            // `typeOf(r_ulonglonglong)` is `UnsignedLongLongLong`.
            Some(LowLevelType::UnsignedLongLongLong) => match val {
                LLValue::UInt128(_) => Ok(val),
                other => Err(TaskError {
                    message: format!(
                        "llinterp.py:246 type error: expected UnsignedLongLongLong, got {other:?}"
                    ),
                }),
            },
            Some(LowLevelType::Bool) => match val {
                LLValue::Bool(_) => Ok(val),
                other => Err(TaskError {
                    message: format!("llinterp.py:246 type error: expected Bool, got {other:?}"),
                }),
            },
            Some(LowLevelType::Float)
            | Some(LowLevelType::SingleFloat)
            | Some(LowLevelType::LongFloat) => match val {
                LLValue::Float(_) => Ok(val),
                other => Err(TaskError {
                    message: format!("llinterp.py:246 type error: expected Float, got {other:?}"),
                }),
            },
            // `typeOf(u"x")` is UniChar: a one-char unicode Constant.
            // A surrogate is the bare code point.
            Some(LowLevelType::UniChar)
                if matches!(&val, LLValue::Const(ConstValue::UniChar(_)))
                    || matches!(&val, LLValue::Const(ConstValue::UniStr(s)) if s.chars().count() == 1) =>
            {
                Ok(val)
            }
            Some(LowLevelType::Char) | Some(LowLevelType::UniChar) => match val {
                LLValue::Str(_) => Ok(val),
                other => Err(TaskError {
                    message: format!("llinterp.py:246 type error: expected Char, got {other:?}"),
                }),
            },
            Some(LowLevelType::Address) => match val {
                LLValue::Address(_) => Ok(val),
                other => Err(TaskError {
                    message: format!("llinterp.py:246 type error: expected Address, got {other:?}"),
                }),
            },
            Some(LowLevelType::Ptr(_)) => match val {
                LLValue::Ptr(_) => Ok(val),
                other => Err(TaskError {
                    message: format!("llinterp.py:246 type error: expected Ptr, got {other:?}"),
                }),
            },
            Some(_) => Ok(val),
        }
    }

    /// `LLFrame.eval`: walk blocks until a returnblock; an `LLException`
    /// that is not handled in this graph escapes as `FrameError::LLException`.
    /// Any `Err` leaving the frame is pushed onto
    /// `LLInterpreter.traceback_frames` before returning (innermost first).
    fn eval(
        &mut self,
        llinterpreter: &LLInterpreter,
        self_ref: Rc<RefCell<LLFrame>>,
    ) -> Result<LLValue, FrameError> {
        llinterpreter
            .frame_stack
            .borrow_mut()
            .push(self_ref.clone());
        let mut nextblock = self.graph.borrow().startblock.clone();
        let mut args = self.args.clone();
        let result = loop {
            self.clear();
            if let Err(e) = self.fillvars(&nextblock, &args) {
                break Err(e.into());
            }
            let (block, values) = match self.eval_block(nextblock.clone()) {
                Ok(next) => next,
                Err(e) => break Err(e),
            };
            match block {
                Some(b) => {
                    nextblock = b;
                    args = values;
                }
                None => {
                    if let Err(message) = self.free_alloca_objects() {
                        break Err(TaskError { message }.into());
                    }
                    break match values.into_iter().next() {
                        Some(v) => Ok(v),
                        None => Err(TaskError {
                            message: "llinterp.py:282 return block produced no value".to_string(),
                        }
                        .into()),
                    };
                }
            }
        };
        if result.is_err() {
            llinterpreter
                .traceback_frames
                .borrow_mut()
                .push(self_ref.clone());
        }
        let leavingframe = llinterpreter.frame_stack.borrow_mut().pop();
        debug_assert!(
            leavingframe
                .as_ref()
                .is_some_and(|frame| Rc::ptr_eq(frame, &self_ref))
        );
        result
    }

    /// `for obj in self.alloca_objects: obj._obj._free()` (`LLFrame.eval`).
    fn free_alloca_objects(&mut self) -> Result<(), String> {
        for ptr in std::mem::take(&mut self.alloca_objects) {
            ptr._obj()
                .map_err(|_| "stack allocation is a delayed pointer".to_string())?
                ._free()?;
        }
        Ok(())
    }

    /// `LLFrame.eval_block`: run ops, then pick the next block. An
    /// `LLException` at a non-raising op, at the exceptblock, or with no
    /// matching handler, re-raises out of the frame.
    fn eval_block(
        &mut self,
        block: BlockRef,
    ) -> Result<(Option<BlockRef>, Vec<LLValue>), FrameError> {
        self.curr_block = Some(block.clone());
        let operations = block.borrow().operations.clone();
        // `LLFrame.eval_block`: only `block.raising_op` (last op of a
        // `canraise` block) may raise in-frame; any other raise
        // re-raises `LLException` out of the frame.
        let canraise = block.borrow().canraise();
        let last_index = operations.len().saturating_sub(1);
        for (i, op) in operations.iter().enumerate() {
            self.curr_operation_index = i;
            self.eval_operation(op)?;
            if self.pending_exception.is_some() && (!canraise || i != last_index) {
                let (etype, evalue) = self.pending_exception.take().unwrap();
                return Err(FrameError::LLException { etype, evalue });
            }
        }

        let exits = block.borrow().exits.clone();
        if exits.is_empty() {
            let variables = block.borrow().getvariables();
            if variables.len() == 2 {
                // Graph exceptblock: `raise LLException(etype, evalue)`.
                let etype = self.getval(&Hlvalue::Variable(variables[0].clone()))?;
                let evalue = self.getval(&Hlvalue::Variable(variables[1].clone()))?;
                return Err(FrameError::LLException { etype, evalue });
            }
            if variables.len() != 1 {
                return Err(TaskError {
                    message: format!(
                        "llinterp.py:338 return block expected one result variable, got {}",
                        variables.len()
                    ),
                }
                .into());
            }
            let result = self.getval(&Hlvalue::Variable(variables[0].clone()))?;
            return Ok((None, vec![result]));
        }

        let link = if block.borrow().exitswitch.is_none() {
            // `LLFrame.eval_block`: single-exit block.
            if exits.len() != 1 {
                return Err(TaskError {
                    message: format!(
                        "llinterp.py:350 single-exit block expected one exit, got {}",
                        exits.len()
                    ),
                }
                .into());
            }
            exits[0].clone()
        } else if canraise {
            // `LLFrame.eval_block`: a `canraise` block has its normal
            // flow on `block.exits[0]` and exception handlers on
            // `block.exits[1:]`. When the op did not raise, take
            // `exits[0]`. Otherwise walk the handler links, dispatching
            // to the first one whose `llexitcase` matches; populate the
            // link's `last_exception` / `last_exc_value` Variables so
            // the target block sees them.
            match self.pending_exception.take() {
                None => exits[0].clone(),
                Some((etype, evalue)) => self.dispatch_exception(&exits[1..], &etype, &evalue)?,
            }
        } else {
            self.choose_switch_link(&block, &exits)?
        };
        let target = link.borrow().target.clone().ok_or_else(|| TaskError {
            message: "llinterp.py:397 link target is unset".to_string(),
        })?;
        let mut values = Vec::with_capacity(link.borrow().args.len());
        for arg in &link.borrow().args {
            let arg = arg.as_ref().ok_or_else(|| TaskError {
                message: "llinterp.py:397 merge link carried undefined local".to_string(),
            })?;
            values.push(self.getval(arg)?);
        }
        Ok((Some(target), values))
    }

    /// `LLFrame.eval_block` exception-handler dispatch loop.
    /// Walks `block.exits[1:]`, returns the first link whose
    /// `llexitcase` is a (super)class of `etype`, populating the
    /// link's `last_exception` / `last_exc_value` Variables. If no
    /// handler matches, re-raise `LLException` out of the frame.
    fn dispatch_exception(
        &mut self,
        handler_links: &[LinkRef],
        etype: &LLValue,
        evalue: &LLValue,
    ) -> Result<LinkRef, FrameError> {
        for link in handler_links {
            let exitcase = {
                let l = link.borrow();
                debug_assert!(
                    l.exitcase.is_some(),
                    "llinterp.py:376 exception handler link must have an exitcase"
                );
                l.llexitcase.clone().or_else(|| l.exitcase.clone())
            };
            if !self.exception_link_matches(exitcase.as_ref(), etype)? {
                continue;
            }
            let (last_exception, last_exc_value) = {
                let l = link.borrow();
                (l.last_exception.clone(), l.last_exc_value.clone())
            };
            if let Some(var) = last_exception {
                self.setvar(&var, etype.clone())?;
            }
            if let Some(var) = last_exc_value {
                self.setvar(&var, evalue.clone())?;
            }
            return Ok(link.clone());
        }
        Err(FrameError::LLException {
            etype: etype.clone(),
            evalue: evalue.clone(),
        })
    }

    /// Upstream `LLFrame.eval_block` calls
    /// `exdata.fn_exception_match(cls, link.llexitcase)` =
    /// `rclass.ll_issubclass` on rtyped class vtable pointers.
    /// Pre-rtyper graphs whose handler link still carries a host-class
    /// exitcase match two host classes with `fn_exception_match`.
    /// Mixed vtable/host pairs are a representation error;
    /// `LLInterpreter.find_exception` is diagnostic only.
    fn exception_link_matches(
        &self,
        llexitcase: Option<&Hlvalue>,
        etype: &LLValue,
    ) -> Result<bool, FrameError> {
        let Some(llexitcase) = llexitcase else {
            return Ok(false);
        };
        let exit_const = match llexitcase {
            Hlvalue::Constant(c) => &c.value,
            _ => return Ok(false),
        };
        let etype_ptr = match etype {
            LLValue::Ptr(p) => Some(p.as_ref()),
            _ => None,
        };
        let exit_ptr = match exit_const {
            ConstValue::LLPtr(q) => Some(q.as_ref()),
            _ => None,
        };
        match (etype_ptr, exit_ptr) {
            (Some(p), Some(q)) => crate::translator::rtyper::rclass::ll_issubclass(p, q)
                .map_err(|e| TaskError {
                    message: e.to_string(),
                })
                .map_err(FrameError::from),
            (Some(_), None) | (None, Some(_)) => Err(FrameError::from(TaskError {
                message: "LLFrame.eval_block: raised etype and link.llexitcase have different representations (low-level vtable vs host class)".into(),
            })),
            (None, None) => {
                let cls = match etype {
                    LLValue::Const(c) => host_class_object(c),
                    _ => None,
                };
                let exitcase = host_class_object(exit_const);
                match (cls, exitcase) {
                    (Some(cls), Some(exitcase)) => Ok(self.fn_exception_match(cls, exitcase)),
                    _ => Ok(false),
                }
            }
        }
    }

    /// `exceptiondata.fn_exception_match` / `rclass.py ll_issubclass`.
    /// True when `cls` is a subclass of `exitcase` (a superclass handler
    /// catches a subclass).
    fn fn_exception_match(&self, cls: &HostObject, exitcase: &HostObject) -> bool {
        cls.is_subclass_of(exitcase)
    }

    /// `LLFrame.eval_operation` canraise check using
    /// `LLInterpreter.find_exception`.
    ///
    /// If `opname` is absent from `LL_OPERATIONS`, or its `canraise`
    /// list contains `Exception`, the raise is allowed. Otherwise the
    /// raised class must be a subclass of one of the listed classes.
    fn check_operation_canraise(&self, opname: &str, etype: &LLValue) -> Result<(), TaskError> {
        let Some(opdesc) = ll_operations().get(opname) else {
            return Ok(());
        };
        if opdesc.canraise.contains(&"Exception") {
            return Ok(());
        }
        let exc = find_exception(etype)?;
        for canraise_name in &opdesc.canraise {
            let args =
                crate::translator::rtyper::rtyper::exception_args(canraise_name).map_err(|e| {
                    TaskError {
                        message: format!("LLInterpreter.find_exception: {e}"),
                    }
                })?;
            let canraise_cls = match args.first() {
                Some(Hlvalue::Constant(c)) => host_class_object(&c.value),
                _ => None,
            };
            if let Some(canraise_cls) = canraise_cls
                && self.fn_exception_match(&exc, canraise_cls)
            {
                return Ok(());
            }
        }
        Err(TaskError {
            message: format!(
                "the operation {opname} is not expected to raise {}",
                exc.simple_name()
            ),
        })
    }

    /// `LLFrame.make_llexception`: materialise the standard exception
    /// instance via `ExceptionData.get_standard_ll_exc_instance_by_class`
    /// and take its type pointer with `rclass.ll_type`. Store the pair
    /// as `pending_exception` so `eval_block` routes it through
    /// `dispatch_exception`. `opname` is the raising op, used for the
    /// `LLFrame.eval_operation` canraise check.
    fn make_llexception(&mut self, opname: &str, name: &str) -> Result<(), TaskError> {
        let looked_up = HOST_ENV
            .lookup_exception_class(name)
            .ok_or_else(|| TaskError {
                message: format!("LLFrame.make_llexception: missing host {name} exception class"),
            })?;
        let standard = crate::annotator::exception::standard_exception_classes();
        let cls = if standard.iter().any(|c| c == &looked_up) {
            looked_up
        } else {
            standard
                .into_iter()
                .find(|c| c.qualname() == name)
                .ok_or_else(|| TaskError {
                    message: format!(
                        "LLFrame.make_llexception: {name} is not a standard exception"
                    ),
                })?
        };
        let llinterpreter = self.llinterpreter();
        let typer = &llinterpreter.typer;
        let exdata = typer.exceptiondata().map_err(|e| TaskError {
            message: format!("LLFrame.make_llexception: {e}"),
        })?;
        let evalue = exdata
            .get_standard_ll_exc_instance_by_class(typer, &cls)
            .map_err(|e| TaskError {
                message: format!("LLFrame.make_llexception: {e}"),
            })?;
        let p = match evalue.value {
            ConstValue::LLPtr(p) => p,
            other => {
                return Err(TaskError {
                    message: format!(
                        "LLFrame.make_llexception: expected LLPtr instance, got {other:?}"
                    ),
                });
            }
        };
        let etype = crate::translator::rtyper::rclass::ll_type(&p).map_err(|e| TaskError {
            message: format!("LLFrame.make_llexception: {e}"),
        })?;
        let etype_llvalue = LLValue::Ptr(Box::new(etype.clone()));
        self.check_operation_canraise(opname, &etype_llvalue)?;
        self.pending_exception = Some((LLValue::Ptr(Box::new(etype)), LLValue::Ptr(p)));
        Ok(())
    }

    /// `LLFrame.op_int_add_ovf` / `op_int_sub_ovf` / `op_int_mul_ovf`:
    /// `ovfcheck` then `make_llexception` on overflow. The result is
    /// `exceptiontransform.default_error_value` for Signed (0).
    fn op_int_ovf(
        &mut self,
        opname: &str,
        vals: &[LLValue],
        op: fn(i64, i64) -> Option<i64>,
    ) -> Result<LLValue, TaskError> {
        match op(vals[0].as_i64(opname)?, vals[1].as_i64(opname)?) {
            Some(n) => Ok(LLValue::Int(n)),
            None => {
                self.make_llexception(opname, "OverflowError")?;
                Ok(LLValue::Int(0))
            }
        }
    }

    fn choose_switch_link(
        &self,
        block: &BlockRef,
        exits: &[LinkRef],
    ) -> Result<LinkRef, TaskError> {
        let switch = block.borrow().exitswitch.clone().ok_or_else(|| TaskError {
            message: "llinterp.py:359 exitswitch is unset".to_string(),
        })?;
        let llexitvalue = self.getval(&switch)?;
        // Upstream `llinterp.py`: separate the `"default"`
        // exitcase (if any) from the regular cases, search regular
        // cases first, fall back to the default link if no match.
        let (defaultexit, nondefaultexits) = match exits.last() {
            Some(last) if exitcase_is_default(&last.borrow().exitcase) => {
                (Some(last.clone()), &exits[..exits.len() - 1])
            }
            _ => (None, exits),
        };
        for link in nondefaultexits {
            let llexitcase = {
                let link = link.borrow();
                link.llexitcase
                    .as_ref()
                    .and_then(exitcase_value)
                    .or_else(|| link.exitcase.as_ref().and_then(exitcase_value))
            };
            if llexitcase.is_some_and(|case| llvalue_matches_const(&llexitvalue, &case)) {
                return Ok(link.clone());
            }
        }
        if let Some(link) = defaultexit {
            return Ok(link);
        }
        Err(TaskError {
            message: format!("llinterp.py:399 exit case {llexitvalue:?} not found"),
        })
    }

    /// `LLFrame.eval_operation`. An `LLException` from the handler is
    /// canraise-checked then stored on `pending_exception` and does not
    /// bind `operation.result`.
    fn eval_operation(&mut self, operation: &SpaceOperation) -> Result<(), TaskError> {
        let mut vals = operation
            .args
            .iter()
            .map(|arg| self.getval(arg))
            .collect::<Result<Vec<_>, _>>()?;
        let mut arg_tys: Vec<Option<LowLevelType>> =
            operation.args.iter().map(hlvalue_concretetype).collect();
        if need_result_type(&operation.opname) {
            let concretetype =
                hlvalue_concretetype(&operation.result).ok_or_else(|| TaskError {
                    message: format!(
                        "LLFrame.eval_operation: {} missing result concretetype",
                        operation.opname
                    ),
                })?;
            vals.insert(
                0,
                LLValue::Const(ConstValue::LowLevelType(Box::new(concretetype))),
            );
            arg_tys.insert(0, None);
        }
        // `LLFrame.getval` does not `lltype.enforce` when concretetype is
        // Void, so a Void-typed operand can hold any value (e.g.
        // `Constant(7, Void)` holds the int 7). `lltype.cast_primitive`
        // takes `ORIG = typeOf(value)` — the runtime type — so pass None
        // when the operand's concretetype is Void (or absent) and let
        // `cast_primitive` infer ORIG from the carrier. `force_cast`
        // uses the same concretetype as `ll2ctypes.force_cast`'s
        // `TYPE1 = typeOf(value)`. For every other operand, concretetype
        // equals `typeOf(value)` and is the only record of Unsigned vs
        // Signed for the untyped `LLValue::Int` carrier.
        let orig_ty = if operation.opname == "cast_primitive" || operation.opname == "force_cast" {
            match operation.args.first().and_then(hlvalue_concretetype) {
                None | Some(LowLevelType::Void) => None,
                some => some,
            }
        } else {
            None
        };
        self.op_arg_concretetypes = arg_tys;
        let retval = self.getoperationhandler(&operation.opname, &vals, orig_ty.as_ref());
        self.op_arg_concretetypes.clear();
        let retval = match retval {
            Ok(v) => v,
            Err(FrameError::LLException { etype, evalue }) => {
                self.check_operation_canraise(&operation.opname, &etype)?;
                self.pending_exception = Some((etype, evalue));
                return Ok(());
            }
            Err(FrameError::Task(e)) => return Err(e),
        };
        self.setvar(&operation.result, retval)
    }

    /// Upstream `LLFrame.getoperationhandler` (`llinterp.py`).
    /// Missing `op_*` methods fall back to `LL_OPERATIONS[opname].fold`
    /// (`LLOp.fold` / `opimpl.get_op_impl` when `canrun`).
    fn getoperationhandler(
        &mut self,
        opname: &str,
        vals: &[LLValue],
        orig: Option<&LowLevelType>,
    ) -> Result<LLValue, FrameError> {
        match opname {
            "same_as" => vals.first().cloned().ok_or_else(|| TaskError {
                message: "llinterp.py:405 same_as expected one argument".to_string(),
            }),
            "int_add" => Ok(LLValue::Int(
                vals[0]
                    .as_i64(opname)?
                    .wrapping_add(vals[1].as_i64(opname)?),
            )),
            "int_add_ovf" => self.op_int_ovf(opname, vals, i64::checked_add),
            "int_add_nonneg_ovf" => {
                let y = vals[1].as_i64(opname)?;
                debug_assert!(
                    y >= 0,
                    "LLFrame.op_int_add_nonneg_ovf: y must be nonnegative"
                );
                let _ = y;
                self.op_int_ovf(opname, vals, i64::checked_add)
            }
            "int_sub_ovf" => self.op_int_ovf(opname, vals, i64::checked_sub),
            "int_mul_ovf" => self.op_int_ovf(opname, vals, i64::checked_mul),
            "int_sub" => Ok(LLValue::Int(
                vals[0]
                    .as_i64(opname)?
                    .wrapping_sub(vals[1].as_i64(opname)?),
            )),
            "int_mul" => self.op_int_mul(vals),
            "int_neg" => Ok(LLValue::Int(vals[0].as_i64(opname)?.wrapping_neg())),
            "int_is_true" => Ok(LLValue::Bool(vals[0].truth())),
            "int_eq" => Ok(LLValue::Bool(
                vals[0].as_i64(opname)? == vals[1].as_i64(opname)?,
            )),
            "int_ne" => Ok(LLValue::Bool(
                vals[0].as_i64(opname)? != vals[1].as_i64(opname)?,
            )),
            "int_lt" => Ok(LLValue::Bool(
                vals[0].as_i64(opname)? < vals[1].as_i64(opname)?,
            )),
            "int_le" => Ok(LLValue::Bool(
                vals[0].as_i64(opname)? <= vals[1].as_i64(opname)?,
            )),
            "int_gt" => Ok(LLValue::Bool(
                vals[0].as_i64(opname)? > vals[1].as_i64(opname)?,
            )),
            "int_ge" => Ok(LLValue::Bool(
                vals[0].as_i64(opname)? >= vals[1].as_i64(opname)?,
            )),
            "bool_not" => Ok(LLValue::Bool(!vals[0].as_bool(opname)?)),
            "cast_bool_to_int" => Ok(LLValue::Int(i64::from(vals[0].as_bool(opname)?))),
            // `op_uint_*` (opimpl.py, generated from the `r_uint` template):
            // the Signed carrier holds the machine word; reinterpret its
            // bits as `u64` for the unsigned operation, then store the
            // result word back as `i64`.
            "uint_floordiv" => {
                let divisor = vals[1].as_i64(opname)? as u64;
                if divisor == 0 {
                    return Err(TaskError {
                        message: "opimpl.py op_uint_floordiv: unsigned division by zero"
                            .to_string(),
                    }
                    .into());
                }
                Ok(LLValue::Int(
                    ((vals[0].as_i64(opname)? as u64) / divisor) as i64,
                ))
            }
            "uint_mod" => {
                let divisor = vals[1].as_i64(opname)? as u64;
                if divisor == 0 {
                    return Err(TaskError {
                        message: "opimpl.py op_uint_mod: unsigned modulo by zero".to_string(),
                    }
                    .into());
                }
                Ok(LLValue::Int(
                    ((vals[0].as_i64(opname)? as u64) % divisor) as i64,
                ))
            }
            // `op_uint_is_true` (opimpl.py, `is_true` template): the word is
            // true iff nonzero — sign-interpretation-independent.
            "uint_is_true" => Ok(LLValue::Bool(vals[0].truth())),
            // `op_cast_uint_to_int(b) = intmask(b)` (opimpl.py):
            // reinterpret the unsigned word's bits as Signed. The carrier
            // already stores the word as `i64`, so this is the identity.
            "cast_uint_to_int" => Ok(LLValue::Int(vals[0].as_i64(opname)?)),
            // `opimpl.py op_cast_primitive(TYPE, value)`:
            // `need_result_type` inserts TYPE as `vals[0]`.
            "cast_primitive" => self.op_cast_primitive(vals, orig),
            // `llinterp.py LLFrame.op_force_cast(RESTYPE, obj)`:
            // `need_result_type` inserts RESTYPE as `vals[0]`; body is
            // `ll2ctypes.force_cast(RESTYPE, obj)` (`rffi.cast`).
            "force_cast" => self.op_force_cast(vals, orig),
            // `op_cast_int_to_char(b) = chr(b)` (opimpl.py): the char
            // carrier is the one-char `Str`.
            "cast_int_to_char" => {
                let code = vals[0].as_i64(opname)?;
                let ch = u8::try_from(code).map_err(|_| TaskError {
                    message: format!("opimpl.py op_cast_int_to_char: {code} out of char range"),
                })? as char;
                Ok(LLValue::Str(ch.to_string()))
            }
            // Heap ops: `_struct`/`_array` are Arc-shared with interior
            // mutability, so writes through the cloned `_ptr` carrier persist
            // on the original allocation (pointer semantics).
            "malloc" | "malloc_varsize" => {
                let LLValue::Const(ConstValue::LowLevelType(t)) = &vals[0] else {
                    return Err(TaskError {
                        message: format!("{opname}: arg0 must be a LowLevelType constant"),
                    }
                    .into());
                };
                let LLValue::Const(ConstValue::Dict(flags)) = &vals[1] else {
                    return Err(TaskError {
                        message: format!("{opname}: arg1 must be the flags dict"),
                    }
                    .into());
                };
                let size = if opname == "malloc" {
                    None
                } else {
                    let n_signed = vals[2].as_i64(opname)?;
                    Some(usize::try_from(n_signed).map_err(|_| TaskError {
                        message: format!("{opname}: negative varsize length {n_signed}"),
                    })?)
                };
                let flag = |name: &str, default: bool| {
                    flags
                        .get(&ConstValue::byte_str(name))
                        .map_or(default, |value| value.truthy() == Some(true))
                };
                let zero = flag("zero", false);
                let mut track_allocation = flag("track_allocation", true);
                let flavor = flags
                    .get(&ConstValue::byte_str("flavor"))
                    .and_then(ConstValue::as_byte_str);
                let (flavor, on_stack) = match flavor {
                    Some(b"gc") => (MallocFlavor::Gc, false),
                    Some(b"raw") => (MallocFlavor::Raw, false),
                    // `op_malloc` alone has a `'stack'` flavor: raw memory
                    // freed when the frame returns.
                    Some(b"stack") if size.is_none() => (MallocFlavor::Raw, true),
                    other => {
                        return Err(TaskError {
                            message: format!("{opname}: unknown flavor {other:?}"),
                        }
                        .into());
                    }
                };
                // The `'stack'` allocation passes no `track_allocation`.
                track_allocation |= on_stack;
                let ptr =
                    match self
                        .heap
                        .malloc((**t).clone(), size, flavor, zero, track_allocation)
                    {
                        Ok(ptr) => ptr,
                        // `op_malloc_varsize`: `except MemoryError:
                        // self.make_llexception()`.
                        Err(e) if size.is_some() && e.starts_with("MemoryError") => {
                            self.make_llexception(opname, "MemoryError")?;
                            nullptr((**t).clone()).map_err(|message| TaskError { message })?
                        }
                        Err(e) => {
                            return Err(TaskError {
                                message: format!("{opname}: {e}"),
                            }
                            .into());
                        }
                    };
                if on_stack {
                    self.alloca_objects.push(ptr.clone());
                }
                Ok(LLValue::Ptr(Box::new(ptr)))
            }
            "free" => {
                let [LLValue::Ptr(p), LLValue::Const(ConstValue::Dict(flags))] = vals else {
                    return Err(TaskError {
                        message: "free: expected a pointer and the flags dict".to_string(),
                    }
                    .into());
                };
                let flavor = flags
                    .get(&ConstValue::byte_str("flavor"))
                    .and_then(ConstValue::as_byte_str);
                if flavor != Some(b"raw") {
                    return Err(TaskError {
                        message: format!("free: the flavor must be raw, not {flavor:?}"),
                    }
                    .into());
                }
                let track_allocation = flags
                    .get(&ConstValue::byte_str("track_allocation"))
                    .is_none_or(|value| value.truthy() == Some(true));
                self.heap
                    .free(p, MallocFlavor::Raw, track_allocation)
                    .map_err(|message| TaskError { message })?;
                Ok(LLValue::Void)
            }
            "setfield" => {
                let mut obj = vals[0].as_typed_ptr(opname)?.clone();
                let field = field_name(&vals[1], opname)?;
                let field_t = LowLevelType::from(obj._TYPE.TO.clone()).struct_field_type(&field);
                if field_t == Some(LowLevelType::Void) {
                    return Ok(LLValue::Void);
                }
                let stored = match &field_t {
                    Some(ty) => llvalue_to_lowlevel_for_store(&vals[2], ty, opname)?,
                    None => llvalue_to_lowlevel(&vals[2], opname)?,
                };
                self.heap
                    .setfield(&mut obj, &field, stored)
                    .map_err(|e| TaskError {
                        message: format!("{opname}: {e}"),
                    })?;
                Ok(LLValue::Void)
            }
            "setarrayitem" => {
                let mut array = vals[0].as_typed_ptr(opname)?.clone();
                let index = vals[1].as_i64(opname)?;
                let ARRAY = resolved_type(array._TYPE.TO.clone().into());
                let ITEMTYPE = match &ARRAY {
                    LowLevelType::Array(array) => &array.OF,
                    LowLevelType::FixedSizeArray(array) => &array.OF,
                    _ => {
                        return Err(TaskError {
                            message: format!("{opname}: not an array pointer"),
                        }
                        .into());
                    }
                };
                if *ITEMTYPE == LowLevelType::Void {
                    return Ok(LLValue::Void);
                }
                let stored = llvalue_to_lowlevel_for_store(&vals[2], ITEMTYPE, opname)?;
                self.heap
                    .setarrayitem(&mut array, index, stored)
                    .map_err(|e| TaskError {
                        message: format!("{opname}: {e}"),
                    })?;
                Ok(LLValue::Void)
            }
            "getfield" => self.op_getfield(vals),
            // `getarrayitem_pure` is `ll_getitem_foldable_nonneg` inlined: the
            // same read, foldable.
            "getarrayitem" | "getarrayitem_pure" => self.op_getarrayitem(vals),
            "getarraysize" => self.op_getarraysize(vals),
            "length_of_simple_gcarray_from_opaque" => {
                self.op_length_of_simple_gcarray_from_opaque(vals)
            }
            "cast_pointer" => return self.op_cast_pointer(vals),
            "cast_opaque_ptr" => return self.op_cast_opaque_ptr(vals),
            "getinteriorarraysize" => self.op_getinteriorarraysize(vals),
            "getinteriorfield" => self.op_getinteriorfield(vals),
            "setinteriorfield" => self.op_setinteriorfield(vals),
            "bare_setinteriorfield" => self.op_bare_setinteriorfield(vals),
            "direct_call" => return self.op_direct_call(vals),
            "int_xor" => Ok(LLValue::Int(
                vals[0].as_i64(opname)? ^ vals[1].as_i64(opname)?,
            )),
            "int_and" => Ok(LLValue::Int(
                vals[0].as_i64(opname)? & vals[1].as_i64(opname)?,
            )),
            "int_or" => Ok(LLValue::Int(
                vals[0].as_i64(opname)? | vals[1].as_i64(opname)?,
            )),
            "int_lshift" => Ok(LLValue::Int(signed_lshift(
                vals[0].as_i64(opname)?,
                vals[1].as_i64(opname)?,
            )?)),
            "int_rshift" => Ok(LLValue::Int(signed_rshift(
                vals[0].as_i64(opname)?,
                vals[1].as_i64(opname)?,
            )?)),
            "uint_eq" => Ok(LLValue::Bool(
                (vals[0].as_i64(opname)? as u64) == (vals[1].as_i64(opname)? as u64),
            )),
            "uint_ne" => Ok(LLValue::Bool(
                (vals[0].as_i64(opname)? as u64) != (vals[1].as_i64(opname)? as u64),
            )),
            "uint_and" => Ok(LLValue::Int(
                ((vals[0].as_i64(opname)? as u64) & (vals[1].as_i64(opname)? as u64)) as i64,
            )),
            "uint_or" => Ok(LLValue::Int(
                ((vals[0].as_i64(opname)? as u64) | (vals[1].as_i64(opname)? as u64)) as i64,
            )),
            "uint_xor" => Ok(LLValue::Int(
                ((vals[0].as_i64(opname)? as u64) ^ (vals[1].as_i64(opname)? as u64)) as i64,
            )),
            "uint_lshift" => Ok(LLValue::Int(unsigned_lshift(
                vals[0].as_i64(opname)? as u64,
                vals[1].as_i64(opname)?,
            )? as i64)),
            "uint_rshift" => Ok(LLValue::Int(unsigned_rshift(
                vals[0].as_i64(opname)? as u64,
                vals[1].as_i64(opname)?,
            )? as i64)),
            "llong_eq" | "ullong_eq" => Ok(LLValue::Bool(
                vals[0].as_i64(opname)? == vals[1].as_i64(opname)?,
            )),
            "llong_and" | "ullong_and" => Ok(LLValue::Int(
                vals[0].as_i64(opname)? & vals[1].as_i64(opname)?,
            )),
            "llong_or" | "ullong_or" => Ok(LLValue::Int(
                vals[0].as_i64(opname)? | vals[1].as_i64(opname)?,
            )),
            "llong_xor" | "ullong_xor" => Ok(LLValue::Int(
                vals[0].as_i64(opname)? ^ vals[1].as_i64(opname)?,
            )),
            "llong_sub" => Ok(LLValue::Int(
                vals[0]
                    .as_i64(opname)?
                    .wrapping_sub(vals[1].as_i64(opname)?),
            )),
            "llong_add" => Ok(LLValue::Int(
                vals[0]
                    .as_i64(opname)?
                    .wrapping_add(vals[1].as_i64(opname)?),
            )),
            "llong_lshift" | "ullong_lshift" => Ok(LLValue::Int(signed_lshift(
                vals[0].as_i64(opname)?,
                vals[1].as_i64(opname)?,
            )?)),
            "llong_rshift" => Ok(LLValue::Int(signed_rshift(
                vals[0].as_i64(opname)?,
                vals[1].as_i64(opname)?,
            )?)),
            "ullong_rshift" => Ok(LLValue::Int(unsigned_rshift(
                vals[0].as_i64(opname)? as u64,
                vals[1].as_i64(opname)?,
            )? as i64)),
            "lllong_is_true" | "lllong_neg" | "lllong_abs" | "lllong_invert" | "lllong_add"
            | "lllong_sub" | "lllong_mul" | "lllong_floordiv" | "lllong_mod" | "lllong_lt"
            | "lllong_le" | "lllong_eq" | "lllong_ne" | "lllong_gt" | "lllong_ge"
            | "lllong_and" | "lllong_or" | "lllong_lshift" | "lllong_rshift" | "lllong_xor"
            | "ulllong_is_true" | "ulllong_invert" | "ulllong_add" | "ulllong_sub"
            | "ulllong_mul" | "ulllong_floordiv" | "ulllong_mod" | "ulllong_lt" | "ulllong_le"
            | "ulllong_eq" | "ulllong_ne" | "ulllong_gt" | "ulllong_ge" | "ulllong_and"
            | "ulllong_or" | "ulllong_lshift" | "ulllong_rshift" | "ulllong_xor" => {
                call_wide_int_opimpl(opname, vals)
            }
            "float_sub" => Ok(LLValue::Float(
                (vals[0].as_f64(opname)? - vals[1].as_f64(opname)?).to_bits(),
            )),
            "float_mul" => Ok(LLValue::Float(
                (vals[0].as_f64(opname)? * vals[1].as_f64(opname)?).to_bits(),
            )),
            "float_eq" => Ok(LLValue::Bool(
                vals[0].as_f64(opname)? == vals[1].as_f64(opname)?,
            )),
            "float_lt" => Ok(LLValue::Bool(
                vals[0].as_f64(opname)? < vals[1].as_f64(opname)?,
            )),
            "float_is_true" => Ok(LLValue::Bool(vals[0].as_f64(opname)? != 0.0)),
            // `get_primitive_op_src` `op_unichar_eq` requires two length-1
            // unicode values.
            "unichar_eq" => match (unichar_ord(&vals[0]), unichar_ord(&vals[1])) {
                (Some(a), Some(b)) => Ok(LLValue::Bool(a == b)),
                _ => Err(TaskError {
                    message: format!("TypeError: {opname} expects two characters"),
                }),
            },
            "char_eq" => {
                // `get_primitive_op_src` `op_char_eq` raises `TypeError` unless
                // both args are length-1 `str`.
                match (&vals[0], &vals[1]) {
                    (LLValue::Str(a), LLValue::Str(b))
                        if a.chars().count() == 1 && b.chars().count() == 1 =>
                    {
                        Ok(LLValue::Bool(a == b))
                    }
                    _ => Err(TaskError {
                        message: format!("TypeError: {opname} expects two characters"),
                    }),
                }
            }
            "cast_unichar_to_int" => match unichar_ord(&vals[0]) {
                Some(cp) => Ok(LLValue::Int(i64::from(cp))),
                None => Err(TaskError {
                    message: format!("{opname}: expected UniChar, got {:?}", vals[0]),
                }),
            },
            "cast_char_to_int" => {
                let LLValue::Str(s) = &vals[0] else {
                    return Err(TaskError {
                        message: format!("{opname}: expected Char, got {:?}", vals[0]),
                    }
                    .into());
                };
                let ch = s.chars().next().ok_or_else(|| TaskError {
                    message: format!("{opname}: empty char"),
                })?;
                Ok(LLValue::Int(ch as i64))
            }
            "cast_int_to_float" => Ok(LLValue::Float((vals[0].as_i64(opname)? as f64).to_bits())),
            "cast_float_to_int" => Ok(LLValue::Int(op_cast_float_to_int(vals[0].as_f64(opname)?)?)),
            "cast_longlong_to_float" => {
                Ok(LLValue::Float((vals[0].as_i64(opname)? as f64).to_bits()))
            }
            "truncate_longlong_to_int" => Ok(LLValue::Int(vals[0].as_i64(opname)?)),
            "convert_float_bytes_to_longlong" => {
                Ok(LLValue::Int(vals[0].as_f64(opname)?.to_bits() as i64))
            }
            "convert_longlong_bytes_to_float" => Ok(LLValue::Float(
                f64::from_bits(vals[0].as_i64(opname)? as u64).to_bits(),
            )),
            "ptr_nonzero" => {
                checkptr_ll(&vals[0], opname)?;
                Ok(LLValue::Bool(vals[0].as_ptr(opname)?.nonzero()))
            }
            "ptr_iszero" => {
                checkptr_ll(&vals[0], opname)?;
                Ok(LLValue::Bool(!vals[0].as_ptr(opname)?.nonzero()))
            }
            "ptr_eq" => {
                checkptr_ll(&vals[0], opname)?;
                checkptr_ll(&vals[1], opname)?;
                Ok(LLValue::Bool(
                    vals[0].as_ptr(opname)? == vals[1].as_ptr(opname)?,
                ))
            }
            "ptr_ne" => {
                checkptr_ll(&vals[0], opname)?;
                checkptr_ll(&vals[1], opname)?;
                Ok(LLValue::Bool(
                    vals[0].as_ptr(opname)? != vals[1].as_ptr(opname)?,
                ))
            }
            "gc_identityhash" | "identityhash" => {
                checkptr_ll(&vals[0], opname)?;
                let p = vals[0].as_ptr(opname)?;
                if !p.nonzero() {
                    return Err(TaskError {
                        message: format!("{opname}: null pointer"),
                    }
                    .into());
                }
                Ok(LLValue::Int(identityhash(p)))
            }
            "cast_adr_to_int" => {
                let addr = vals[0].as_address(opname)?;
                let mode = match vals.get(1) {
                    Some(v) => Some(field_name(v, opname)?),
                    None => None,
                };
                let n =
                    llmemory::cast_adr_to_int(addr, mode.as_deref()).map_err(|e| TaskError {
                        message: format!("{opname}: {e}"),
                    })?;
                Ok(LLValue::Int(n))
            }
            "cast_ptr_to_adr" => self.op_cast_ptr_to_adr(vals),
            "adr_add" => self.op_adr_add(vals),
            "raw_memclear" => self.op_raw_memclear(vals),
            "raw_memcopy" => self.op_raw_memcopy(vals),
            "shrink_array" => self.op_shrink_array(vals),
            "debug_assert" => {
                if !vals[0].truth() {
                    let msg = vals
                        .get(1)
                        .and_then(|v| match v {
                            LLValue::Str(s) => Some(s.as_str()),
                            _ => None,
                        })
                        .unwrap_or("debug_assert failed");
                    return Err(TaskError {
                        message: format!(
                            "llinterp.py LLFrame.op_debug_assert LLAssertFailure: {msg}"
                        ),
                    }
                    .into());
                }
                Ok(LLValue::Void)
            }
            "keepalive" => Ok(LLValue::Void),
            "jit_marker"
            | "jit_record_exact_class"
            | "jit_record_exact_value"
            | "gc_stack_bottom" => Ok(LLValue::Void),
            "hint" => vals.first().cloned().ok_or_else(|| TaskError {
                message: "llinterp.py LLFrame.op_hint expected a value".to_string(),
            }),
            "jit_conditional_call" => self.op_jit_conditional_call(vals),
            "jit_conditional_call_value" => self.op_jit_conditional_call_value(vals),
            _ => call_opimpl_fold(opname, vals, &self.op_arg_concretetypes),
        }
        .map_err(FrameError::from)
    }

    /// `LLFrame.op_direct_call` → `perform_call`.
    fn op_direct_call(&self, vals: &[LLValue]) -> Result<LLValue, FrameError> {
        if vals.is_empty() {
            return Err(TaskError {
                message: "llinterp.py LLFrame.op_direct_call expected a funcptr".to_string(),
            }
            .into());
        }
        let p = vals[0].as_ptr("direct_call")?;
        let ARGS = funcptr_ARGS(p)?;
        self.perform_call(&vals[0], &ARGS, &vals[1..])
    }

    /// `LLFrame.perform_call`: graph → `newsubframe.eval`; otherwise
    /// `_callable`. `ARGS` is `lltype.typeOf(f).TO.ARGS`. An
    /// `LLException` from the subframe propagates to the caller.
    fn perform_call(
        &self,
        f: &LLValue,
        ARGS: &[LowLevelType],
        args: &[LLValue],
    ) -> Result<LLValue, FrameError> {
        let p = f.as_ptr("direct_call")?;
        let func = func_from_ptr(p, "direct_call")?;
        if let Some(graph) = func.graph_ref() {
            validate_graph_funcptr_type(&graph, ARGS)?;
            let frame = Rc::new(RefCell::new(self.newsubframe(graph, args.to_vec())));
            frame
                .borrow_mut()
                .eval(&self.llinterpreter(), frame.clone())
        } else if let Some(name) = &func._callable {
            Ok(invoke_callable(name, args)?)
        } else {
            Err(TaskError {
                message: format!(
                    "llinterp.py LLFrame.perform_call — don't know how to execute {}",
                    func._name
                ),
            }
            .into())
        }
    }

    /// `LLFrame.op_getfield`: `checkptr`; assert the field on
    /// `typeOf(obj).TO` is not a `ContainerType`; then `getattr(obj, field)`.
    fn op_getfield(&self, vals: &[LLValue]) -> Result<LLValue, TaskError> {
        checkptr_ll(&vals[0], "getfield")?;
        let p = vals[0].as_ptr("getfield")?;
        let field = field_name(&vals[1], "getfield")?;
        let field_t = LowLevelType::from(p._TYPE.TO.clone()).struct_field_type(&field);
        if field_t.is_some_and(|ftyp| ftyp.is_container_type()) {
            return Err(TaskError {
                message: format!("AssertionError: getfield of container field {field}"),
            });
        }
        let value = p.getattr(&field).map_err(|e| TaskError {
            message: format!("getfield: {e}"),
        })?;
        lowlevel_to_llvalue(value, "getfield")
    }

    /// `op_getarrayitem` (`opimpl.py`): `array[index]`.
    fn op_getarrayitem(&self, vals: &[LLValue]) -> Result<LLValue, TaskError> {
        let index = vals[1].as_i64("getarrayitem")?;
        let item = match &vals[0] {
            LLValue::InteriorPtr(array) => array.getitem(index),
            array => array.as_ptr("getarrayitem")?.getitem(index),
        };
        let value = item.map_err(|e| TaskError {
            message: format!("getarrayitem: {e}"),
        })?;
        lowlevel_to_llvalue(value, "getarrayitem")
    }

    /// `opimpl.py op_int_mul`: `intmask(x * y)` for ints;
    /// `ItemOffset.__mul__` (`llmemory.py`) for a symbolic size.
    fn op_int_mul(&self, vals: &[LLValue]) -> Result<LLValue, TaskError> {
        match (&vals[0], &vals[1]) {
            (LLValue::Const(ConstValue::AddressOffset(off)), LLValue::Int(n))
            | (LLValue::Int(n), LLValue::Const(ConstValue::AddressOffset(off))) => {
                let scaled = (**off).clone().mul(*n).ok_or_else(|| TaskError {
                    message: format!(
                        "opimpl.py op_int_mul: ItemOffset.__mul__ declined for {off:?} * {n}"
                    ),
                })?;
                Ok(LLValue::Const(ConstValue::address_offset(scaled)))
            }
            (a, b) => Ok(LLValue::Int(
                a.as_i64("int_mul")?.wrapping_mul(b.as_i64("int_mul")?),
            )),
        }
    }

    /// `LLFrame.op_cast_ptr_to_adr` (`llinterp.py`): `checkptr` then
    /// `llmemory.cast_ptr_to_adr`.
    fn op_cast_ptr_to_adr(&self, vals: &[LLValue]) -> Result<LLValue, TaskError> {
        const OP: &str = "cast_ptr_to_adr";
        checkptr_ll(&vals[0], OP)?;
        Ok(LLValue::Address(llmemory::cast_ptr_to_adr(
            vals[0].as_ptr(OP)?,
        )))
    }

    /// `opimpl.py op_adr_add`: `checkadr(addr)` then `fakeaddress.__add__`.
    fn op_adr_add(&self, vals: &[LLValue]) -> Result<LLValue, TaskError> {
        const OP: &str = "adr_add";
        checkadr_ll(&vals[0], OP)?;
        let addr = vals[0].as_address(OP)?;
        match &vals[1] {
            LLValue::Const(ConstValue::AddressOffset(off)) => {
                let added =
                    llmemory::fakeaddress_add(addr, off).map_err(|e| TaskError { message: e })?;
                Ok(LLValue::Address(added))
            }
            LLValue::Int(0) => Ok(LLValue::Address(addr.clone())),
            other => Err(TaskError {
                message: format!("opimpl.py op_adr_add: unsupported offset {other:?}"),
            }),
        }
    }

    /// `LLFrame.op_raw_memclear` (`llinterp.py`): `checkadr` then
    /// `llmemory.raw_memclear(addr, size)`.
    fn op_raw_memclear(&self, vals: &[LLValue]) -> Result<LLValue, TaskError> {
        const OP: &str = "raw_memclear";
        checkadr_ll(&vals[0], OP)?;
        let addr = vals[0].as_address(OP)?;
        let size = match &vals[1] {
            LLValue::Const(ConstValue::AddressOffset(off)) => off,
            other => {
                return Err(TaskError {
                    message: format!("llmemory.raw_memclear: NotImplementedError({other:?})"),
                });
            }
        };
        llmemory::raw_memclear(addr, size).map_err(|e| TaskError { message: e })?;
        Ok(LLValue::Void)
    }

    /// `LLFrame.op_raw_memcopy` (`llinterp.py`): `checkadr` of both addresses,
    /// then `llmemory.raw_memcopy(fromaddr, toaddr, size)`.
    fn op_raw_memcopy(&self, vals: &[LLValue]) -> Result<LLValue, TaskError> {
        const OP: &str = "raw_memcopy";
        let [fromaddr, toaddr, size] = vals else {
            return Err(TaskError {
                message: format!("{OP}: expected 3 arguments, got {}", vals.len()),
            });
        };
        checkadr_ll(fromaddr, OP)?;
        checkadr_ll(toaddr, OP)?;
        let LLValue::Const(ConstValue::AddressOffset(size)) = size else {
            return Err(TaskError {
                message: format!("llmemory.raw_memcopy: {size:?} has no raw_memcopy"),
            });
        };
        llmemory::raw_memcopy(fromaddr.as_address(OP)?, toaddr.as_address(OP)?, size)
            .map_err(|message| TaskError { message })?;
        Ok(LLValue::Void)
    }

    /// `LLFrame.op_shrink_array` (`llinterp.py`):
    /// `self.heap.shrink_array(obj, smallersize)`.
    fn op_shrink_array(&self, vals: &[LLValue]) -> Result<LLValue, TaskError> {
        const OP: &str = "shrink_array";
        let [obj, smallersize] = vals else {
            return Err(TaskError {
                message: format!("{OP}: expected 2 arguments, got {}", vals.len()),
            });
        };
        let smallersize = smallersize.as_i64(OP)?;
        Ok(LLValue::Bool(
            self.heap.shrink_array(obj.as_ptr(OP)?, smallersize),
        ))
    }

    /// `op_getarraysize` (`opimpl.py`): `checkptr(array)` then `len(array)`.
    fn op_getarraysize(&self, vals: &[LLValue]) -> Result<LLValue, TaskError> {
        checkptr_ll(&vals[0], "getarraysize")?;
        let p = vals[0].as_ptr("getarraysize")?;
        let n = p.len().map_err(|e| TaskError {
            message: format!("getarraysize: {e}"),
        })?;
        Ok(LLValue::Int(n as i64))
    }

    /// `LLFrame.op_length_of_simple_gcarray_from_opaque` (`llinterp.py`):
    /// `checkptr` then `lltype.length_of_simple_gcarray_from_opaque`.
    fn op_length_of_simple_gcarray_from_opaque(
        &self,
        vals: &[LLValue],
    ) -> Result<LLValue, TaskError> {
        checkptr_ll(&vals[0], "length_of_simple_gcarray_from_opaque")?;
        let p = vals[0].as_ptr("length_of_simple_gcarray_from_opaque")?;
        let n = length_of_simple_gcarray_from_opaque(p).map_err(|e| TaskError {
            message: format!("length_of_simple_gcarray_from_opaque: {e}"),
        })?;
        Ok(LLValue::Int(n))
    }

    /// `opimpl.py op_cast_primitive(TYPE, value)`:
    /// `return lltype.cast_primitive(TYPE, value)`.
    fn op_cast_primitive(
        &self,
        vals: &[LLValue],
        orig: Option<&LowLevelType>,
    ) -> Result<LLValue, TaskError> {
        let TYPE = match vals.first() {
            Some(LLValue::Const(ConstValue::LowLevelType(t))) => t.as_ref(),
            _ => {
                return Err(TaskError {
                    message: "LLFrame.op_cast_primitive: TYPE must be a LowLevelType".to_string(),
                });
            }
        };
        let value = vals.get(1).ok_or_else(|| TaskError {
            message: "LLFrame.op_cast_primitive: missing value".to_string(),
        })?;
        cast_primitive(TYPE, orig, value, "cast_primitive")
    }

    /// `llinterp.py LLFrame.op_force_cast(RESTYPE, obj)`:
    /// `return ll2ctypes.force_cast(RESTYPE, obj)` (`rffi.cast`).
    /// `need_result_type` inserts RESTYPE as `vals[0]`. `orig` is the
    /// operand's `concretetype` (`TYPE1 = typeOf(value)`).
    fn op_force_cast(
        &self,
        vals: &[LLValue],
        orig: Option<&LowLevelType>,
    ) -> Result<LLValue, TaskError> {
        let RESTYPE = match vals.first() {
            Some(LLValue::Const(ConstValue::LowLevelType(t))) => t.as_ref(),
            _ => {
                return Err(TaskError {
                    message: "LLFrame.op_force_cast: RESTYPE must be a LowLevelType".to_string(),
                });
            }
        };
        let obj = vals.get(1).ok_or_else(|| TaskError {
            message: "LLFrame.op_force_cast: missing value".to_string(),
        })?;
        let cv = if let Some(TYPE1) = orig {
            let llv = llvalue_to_lowlevel_of_type(obj, TYPE1, "force_cast")?;
            llv.to_constvalue().map_err(|e| TaskError {
                message: format!("force_cast: {e}"),
            })?
        } else {
            llvalue_to_constvalue(obj, None)
        };
        let out = rffi::cast_value(RESTYPE, &cv).map_err(|e| TaskError {
            message: format!("LLFrame.op_force_cast: {e}"),
        })?;
        constvalue_to_llvalue_of_type(RESTYPE, out)
    }

    /// `opimpl.py op_cast_pointer`: `checkptr(obj); return lltype.cast_pointer(RESTYPE, obj)`.
    fn op_cast_pointer(&mut self, vals: &[LLValue]) -> Result<LLValue, FrameError> {
        let RESTYPE = restype_ptr(vals, "cast_pointer")?;
        checkptr_ll(&vals[1], "cast_pointer")?;
        let p = vals[1].as_ptr("cast_pointer")?;
        let result = cast_pointer(&RESTYPE, p).map_err(|e| TaskError {
            message: format!("LLFrame.op_cast_pointer: {e}"),
        })?;
        Ok(LLValue::Ptr(Box::new(result)))
    }

    /// `LLFrame.op_cast_opaque_ptr`: `checkptr(obj); return lltype.cast_opaque_ptr(RESTYPE, obj)`.
    fn op_cast_opaque_ptr(&mut self, vals: &[LLValue]) -> Result<LLValue, FrameError> {
        let RESTYPE = restype_ptr(vals, "cast_opaque_ptr")?;
        checkptr_ll(&vals[1], "cast_opaque_ptr")?;
        let p = vals[1].as_ptr("cast_opaque_ptr")?;
        let result = cast_opaque_ptr(&RESTYPE, p).map_err(|e| TaskError {
            message: format!("LLFrame.op_cast_opaque_ptr: {e}"),
        })?;
        Ok(LLValue::Ptr(Box::new(result)))
    }

    /// Walk field names / indices from the pointer `vals[0]`: the loop
    /// `op_getinteriorfield` (`llinterp.py`) and `op_getinteriorarraysize`
    /// (`opimpl.py`) share.
    fn walk_interior(vals: &[LLValue], opname: &str) -> Result<LowLevelValue, TaskError> {
        checkptr_ll(&vals[0], opname)?;
        let mut current = llvalue_to_lowlevel(&vals[0], opname)?;
        for offset in &vals[1..] {
            current = match offset {
                LLValue::Int(i) => match current {
                    LowLevelValue::Ptr(p) => p.getitem(*i).map_err(|e| TaskError {
                        message: format!("{opname}: {e}"),
                    })?,
                    LowLevelValue::InteriorPtr(ip) => ip.getitem(*i).map_err(|e| TaskError {
                        message: format!("{opname}: {e}"),
                    })?,
                    other => {
                        return Err(TaskError {
                            message: format!("{opname}: not an array at index: {other:?}"),
                        });
                    }
                },
                other => {
                    let field = field_name(other, opname)?;
                    match current {
                        LowLevelValue::Ptr(p) => p.getattr(&field).map_err(|e| TaskError {
                            message: format!("{opname}: {e}"),
                        })?,
                        LowLevelValue::InteriorPtr(ip) => {
                            ip.getattr(&field).map_err(|e| TaskError {
                                message: format!("{opname}: {e}"),
                            })?
                        }
                        other => {
                            return Err(TaskError {
                                message: format!(
                                    "{opname}: not a struct at field {field}: {other:?}"
                                ),
                            });
                        }
                    }
                }
            };
        }
        Ok(current)
    }

    /// `op_getinteriorarraysize` (`opimpl.py`): `len(ob)`.
    fn op_getinteriorarraysize(&self, vals: &[LLValue]) -> Result<LLValue, TaskError> {
        let opname = "getinteriorarraysize";
        let len = match Self::walk_interior(vals, opname)? {
            LowLevelValue::Ptr(p) => p.len(),
            LowLevelValue::InteriorPtr(ip) => ip.len(),
            other => Err(format!("not an array: {other:?}")),
        };
        let n = len.map_err(|e| TaskError {
            message: format!("{opname}: {e}"),
        })?;
        Ok(LLValue::Int(n as i64))
    }

    /// `op_getinteriorfield` (`llinterp.py`).
    fn op_getinteriorfield(&self, vals: &[LLValue]) -> Result<LLValue, TaskError> {
        let current = Self::walk_interior(vals, "getinteriorfield")?;
        // `LLFrame.op_getinteriorfield`: `assert not isinstance(ob, _interior_ptr)`
        // after walking offsets, before materialising the value.
        if matches!(current, LowLevelValue::InteriorPtr(_)) {
            return Err(TaskError {
                message: "AssertionError: getinteriorfield landed on an interior pointer"
                    .to_string(),
            });
        }
        lowlevel_to_llvalue(current, "getinteriorfield")
    }

    /// `LLFrame.getinneraddr` (`llinterp.py`): the address of
    /// `obj.offsets[0]...` and the type there. The offsets are returned too,
    /// in the form `heap.setinterior` takes.
    #[allow(non_snake_case)]
    fn getinneraddr(
        obj: &_ptr,
        offsets: &[LLValue],
        opname: &str,
    ) -> Result<(_address, LowLevelType, Vec<InteriorOffset>), TaskError> {
        let error = |e: String| TaskError {
            message: format!("{opname}: {e}"),
        };
        let mut TYPE: LowLevelType = obj._TYPE.TO.clone().into();
        let mut addr = llmemory::cast_ptr_to_adr(obj);
        let mut path = Vec::with_capacity(offsets.len());
        for o in offsets {
            TYPE = resolved_type(TYPE);
            let (offset, inner) = if let LLValue::Int(i) = o {
                let of = match &TYPE {
                    LowLevelType::Array(array) => array.OF.clone(),
                    LowLevelType::FixedSizeArray(array) => array.OF.clone(),
                    _ => return Err(error(format!("not an array: {TYPE:?}"))),
                };
                path.push(InteriorOffset::Index(*i));
                (llmemory::itemoffsetof(&TYPE, *i), of)
            } else {
                let name = field_name(o, opname)?;
                let field = TYPE
                    .struct_field_type(&name)
                    .ok_or_else(|| error(format!("{TYPE:?} has no field {name:?}")))?;
                let offset = llmemory::offsetof(&TYPE, &name);
                path.push(InteriorOffset::Field(name));
                (offset, field)
            };
            addr = offset
                .and_then(|offset| llmemory::fakeaddress_add(&addr, &offset))
                .map_err(error)?;
            TYPE = inner;
        }
        Ok((addr, TYPE, path))
    }

    /// `op_setinteriorfield(self, obj, *fieldnamesval)` (`llinterp.py`).
    fn op_setinteriorfield(&self, vals: &[LLValue]) -> Result<LLValue, TaskError> {
        self.setinterior(vals, "setinteriorfield", &*self.heap)
    }

    /// `op_bare_setinteriorfield` (`llinterp.py`): not through `self.heap`.
    fn op_bare_setinteriorfield(&self, vals: &[LLValue]) -> Result<LLValue, TaskError> {
        self.setinterior(vals, "bare_setinteriorfield", &LLHeap)
    }

    #[allow(non_snake_case)]
    fn setinterior(
        &self,
        vals: &[LLValue],
        opname: &str,
        heap: &dyn Heap,
    ) -> Result<LLValue, TaskError> {
        let [obj, offsets @ .., fieldvalue] = vals else {
            return Err(TaskError {
                message: format!("{opname}: expected an object and a value"),
            });
        };
        let obj = obj.as_ptr(opname)?;
        let (inneraddr, FIELD, offsets) = Self::getinneraddr(obj, offsets, opname)?;
        if FIELD != LowLevelType::Void {
            let fieldvalue = llvalue_to_lowlevel_for_store(fieldvalue, &FIELD, opname)?;
            heap.setinterior(obj, &inneraddr, &FIELD, fieldvalue, &offsets)
                .map_err(|e| TaskError {
                    message: format!("{opname}: {e}"),
                })?;
        }
        Ok(LLValue::Void)
    }

    /// `LLFrame.op_jit_conditional_call` (`llinterp.py`): the jitted
    /// arm of inlined `conditional_call`. llinterp takes the
    /// non-jitted arm.
    fn op_jit_conditional_call(&self, _vals: &[LLValue]) -> Result<LLValue, TaskError> {
        Err(TaskError {
            message: "NotImplementedError: should not be called while not jitted".to_string(),
        })
    }

    /// `LLFrame.op_jit_conditional_call_value` (`llinterp.py`): the
    /// jitted arm of inlined `conditional_call_elidable`. llinterp
    /// takes the non-jitted arm.
    fn op_jit_conditional_call_value(&self, _vals: &[LLValue]) -> Result<LLValue, TaskError> {
        Err(TaskError {
            message: "NotImplementedError: should not be called while not jitted".to_string(),
        })
    }
}

/// The type a `ForwardReference` became; an unresolved one stays.
#[allow(non_snake_case)]
fn resolved_type(TYPE: LowLevelType) -> LowLevelType {
    match &TYPE {
        LowLevelType::ForwardReference(fwd) => fwd.resolved().unwrap_or(TYPE),
        _ => TYPE,
    }
}

fn checkptr_ll(val: &LLValue, opname: &str) -> Result<(), TaskError> {
    match val {
        LLValue::Ptr(_) => Ok(()),
        other => Err(TaskError {
            message: format!("llinterp.checkptr: {opname} expected Ptr, got {other:?}"),
        }),
    }
}

fn checkadr_ll(val: &LLValue, opname: &str) -> Result<(), TaskError> {
    match val {
        LLValue::Address(_) => Ok(()),
        other => Err(TaskError {
            message: format!("llinterp.checkadr: {opname} expected Address, got {other:?}"),
        }),
    }
}

/// `lltype.py Number` — the integer Primitive subclasses.
fn is_number_type(t: &LowLevelType) -> bool {
    matches!(
        t,
        LowLevelType::Signed
            | LowLevelType::Unsigned
            | LowLevelType::SignedLongLong
            | LowLevelType::SignedLongLongLong
            | LowLevelType::UnsignedLongLong
            | LowLevelType::UnsignedLongLongLong
            | LowLevelType::Number(_)
    )
}

/// `lltype.typeOf(value)` inferred from an `LLValue` primitive carrier.
///
/// Fallback used when the operand's `concretetype` is unavailable
/// (`lltype.cast_primitive` ORIG). `Int` is `Signed` (`typeOf` of a
/// Python `int`); `Number(c, _)` is `build_number(None, type(c))`.
/// `Int128` is `SignedLongLongLong`; `UInt128` is `UnsignedLongLongLong`.
/// A one-char `Str` is `Char`, or
/// `UniChar` when `TGT` is `UniChar`, so `ORIG == TGT` identity holds
/// for both character primitives that share the carrier.
fn primitive_type_of_llvalue(
    value: &LLValue,
    TGT: &LowLevelType,
) -> Result<LowLevelType, TaskError> {
    match value {
        LLValue::Int(_) => Ok(LowLevelType::Signed),
        LLValue::Int128(_) => Ok(LowLevelType::SignedLongLongLong),
        LLValue::UInt128(_) => Ok(LowLevelType::UnsignedLongLongLong),
        LLValue::Number(c, _) => {
            build_number(None, KnownType::RInt(*c)).map_err(|e| TaskError { message: e })
        }
        LLValue::Bool(_) => Ok(LowLevelType::Bool),
        LLValue::Float(_) => Ok(LowLevelType::Float),
        LLValue::Str(s) if s.chars().count() == 1 => {
            if matches!(TGT, LowLevelType::UniChar) {
                Ok(LowLevelType::UniChar)
            } else {
                Ok(LowLevelType::Char)
            }
        }
        LLValue::Address(_) => Ok(LowLevelType::Address),
        LLValue::Void => Ok(LowLevelType::Void),
        _ => Err(TaskError {
            message: "lltype.cast_primitive: can only primitive to primitive".to_string(),
        }),
    }
}

/// Exact host integer used by `Number._cast` / `_to_primitive`.
///
/// Signed sources (and Bool / Char / UniChar code points) are `I`;
/// `Unsigned` / `UnsignedLongLong` / `UnsignedLongLongLong` are `U`.
#[derive(Clone, Copy)]
enum ExactInt {
    I(i128),
    U(u128),
}

impl ExactInt {
    fn low128(self) -> u128 {
        match self {
            ExactInt::I(n) => n as u128,
            ExactInt::U(u) => u,
        }
    }

    fn wrapping_i128(self) -> i128 {
        match self {
            ExactInt::I(n) => n,
            ExactInt::U(u) => u as i128,
        }
    }

    fn is_nonzero(self) -> bool {
        match self {
            ExactInt::I(n) => n != 0,
            ExactInt::U(u) => u != 0,
        }
    }

    fn to_f64(self) -> f64 {
        match self {
            ExactInt::I(n) => n as f64,
            ExactInt::U(u) => u as f64,
        }
    }

    /// Python integer equality of the stored magnitudes (`I(1) == U(1)`).
    fn int_eq(self, other: Self) -> bool {
        match (self, other) {
            (ExactInt::I(a), ExactInt::I(b)) => a == b,
            (ExactInt::U(a), ExactInt::U(b)) => a == b,
            (ExactInt::I(a), ExactInt::U(b)) => a >= 0 && a as u128 == b,
            (ExactInt::U(a), ExactInt::I(b)) => b >= 0 && a == b as u128,
        }
    }
}

fn exact_int_from_rint(class: RIntClass, v: i128) -> ExactInt {
    match rint_value(class, &RIntPayload::Small(v)) {
        RIntValue::Signed(n) => ExactInt::I(n),
        RIntValue::Unsigned(u) => ExactInt::U(u),
        RIntValue::SignedBig(_) | RIntValue::UnsignedBig(_) => {
            unreachable!("wider than 128 bits never reaches the rtyper")
        }
    }
}

/// Primitive-cast source classification (`cast_primitive` / `Number._cast`)
/// for a switch value. `None` when `value` is not an integer-like carrier.
fn exact_int_of_llvalue(value: &LLValue) -> Option<ExactInt> {
    Some(match value {
        LLValue::Number(c, v) => exact_int_from_rint(*c, *v),
        LLValue::Int(n) => ExactInt::I(*n as i128),
        LLValue::Int128(n) => ExactInt::I(*n),
        LLValue::UInt128(u) => ExactInt::U(*u),
        LLValue::Bool(b) => ExactInt::I(i128::from(*b)),
        _ => return None,
    })
}

/// Primitive-cast source classification for a switch `llexitcase`.
fn exact_int_of_const(case: &ConstValue) -> Option<ExactInt> {
    Some(match case {
        ConstValue::RInt(c, v, _) => exact_int_from_rint(*c, v.small_or_unreachable()),
        ConstValue::Int(n) => ExactInt::I(*n as i128),
        ConstValue::UInt(n) => ExactInt::U(*n as u128),
        ConstValue::Int128(n) => ExactInt::I(*n),
        ConstValue::UInt128(u) => ExactInt::U(*u),
        ConstValue::Bool(b) => ExactInt::I(i128::from(*b)),
        _ => return None,
    })
}

/// `intmask` (signed) / `unsigned_int.__new__` (unsigned) down to `LONG_BIT`.
///
/// `word` is `layout::target_signed_size` (`rffi.sizeof(lltype.Signed)`).
/// Word 8 keeps the low 64 bits; any other word sign-extends (signed) or
/// zero-extends (unsigned) the low 32 bits, matching `rarithmetic.intmask`
/// when `LONG_BIT` is 32.
pub(crate) fn mask_to_i64(low128: u128, word: usize, signed: bool) -> i64 {
    if word == 8 {
        if signed {
            low128 as i64
        } else {
            (low128 as u64) as i64
        }
    } else if signed {
        low128 as u32 as i32 as i64
    } else {
        (low128 as u32) as i64
    }
}

/// `lltype.py Number._cast` over an exact integer.
///
/// * `Signed` → `intmask` (wrap to `LONG_BIT` via `layout::target_signed_size`)
/// * `Unsigned` → `unsigned_int.__new__` / `r_uint` (mask to `LONG_BIT`)
/// * `SignedLongLong` → `longlongmask` (wrap 64); on a 64-bit host this IS `Signed`
/// * `UnsignedLongLong` → `unsigned_int.__new__` / `r_ulonglong` (mask 64)
/// * `SignedLongLongLong` → `longlonglongmask` = `r_longlonglong` =
///   `signed_int.__new__` (value must fit i128, else OverflowError)
/// * `UnsignedLongLongLong` → `unsigned_int.__new__` / `r_ulonglonglong`
///   (mask 128)
///
/// Word-sized and 64-bit results stay in `LLValue::Int`; signed 128-bit
/// results use `LLValue::Int128`; unsigned 128-bit results use
/// `LLValue::UInt128`. A `LowLevelType::Number` dest is `LLValue::Number`.
fn number_cast(TGT: &LowLevelType, v: ExactInt) -> Result<LLValue, TaskError> {
    let low128 = v.low128();
    match TGT {
        LowLevelType::Signed | LowLevelType::Unsigned => {
            let signed = matches!(TGT, LowLevelType::Signed);
            Ok(LLValue::Int(mask_to_i64(
                low128,
                crate::layout::target_signed_size(),
                signed,
            )))
        }
        LowLevelType::SignedLongLong | LowLevelType::UnsignedLongLong => {
            Ok(LLValue::Int(low128 as i64))
        }
        LowLevelType::SignedLongLongLong => {
            let n = match v {
                ExactInt::I(n) => n,
                ExactInt::U(u) => {
                    if u > i128::MAX as u128 {
                        return Err(TaskError {
                            message: format!(
                                "OverflowError: {u} does not fit in signed 128-bit integer"
                            ),
                        });
                    }
                    u as i128
                }
            };
            Ok(LLValue::Int128(n))
        }
        LowLevelType::UnsignedLongLongLong => Ok(LLValue::UInt128(low128)),
        // `Number._cast` → `signed_int.__new__` / `unsigned_int.__new__`.
        // Signed uses the original integer; wrapping `ExactInt::U` via
        // `wrapping_i128` first would turn `u128::MAX` into `-1` and
        // pass SIGNEDCHAR.
        LowLevelType::Number(n) => {
            let value = if n._type.sign {
                match v {
                    ExactInt::I(i) => i,
                    ExactInt::U(u) => {
                        if u > i128::MAX as u128 {
                            return Err(TaskError {
                                message: format!(
                                    "OverflowError: {}",
                                    signed_int_overflow_message(u, n._type.bits)
                                ),
                            });
                        }
                        u as i128
                    }
                }
            } else {
                v.wrapping_i128()
            };
            match rint_new(n._type, value).map_err(|e| TaskError {
                message: format!("OverflowError: {e}"),
            })? {
                ConstValue::RInt(_, payload, _) => {
                    Ok(rint_to_llvalue(n._type, payload.small_or_unreachable()))
                }
                other => unreachable!("rint_new returns RInt, got {other:?}"),
            }
        }
        other => Err(TaskError {
            message: format!(
                "lltype.cast_primitive: unsupported cast -> {}",
                other.short_name()
            ),
        }),
    }
}

fn truncated_int_from_float(f: f64) -> Result<TruncatedInt, TaskError> {
    f64_trunc_toward_zero(f).map_err(|e| TaskError {
        message: match e {
            CastWhateverError::ValueError(m) => format!("ValueError: {m}"),
            CastWhateverError::OverflowError(m) => format!("OverflowError: {m}"),
            other => other.to_string(),
        },
    })
}

/// `lltype.cast_primitive` Float → Number. Signed Number /
/// `SignedLongLongLong` (`signed_int.__new__`) need the exact `long`;
/// unsigned dests mask (`unsigned_int.__new__`).
fn number_cast_from_float(TGT: &LowLevelType, f: f64) -> Result<LLValue, TaskError> {
    let truncated = truncated_int_from_float(f)?;
    let signed_bits = match TGT {
        LowLevelType::SignedLongLongLong => Some(128u16),
        LowLevelType::Number(n) if n._type.sign => Some(n._type.bits),
        _ => None,
    };
    if let Some(bits) = signed_bits {
        let n = truncated.as_i128().ok_or_else(|| TaskError {
            message: format!(
                "OverflowError: {}",
                signed_int_overflow_from_truncated(&truncated, bits)
            ),
        })?;
        number_cast(TGT, ExactInt::I(n))
    } else {
        number_cast(TGT, ExactInt::I(truncated.low as i128))
    }
}

fn chr_from_i128(v: i128) -> Result<LLValue, TaskError> {
    if !(0..=255).contains(&v) {
        return Err(TaskError {
            message: "ValueError: chr() arg not in range(256)".to_string(),
        });
    }
    Ok(LLValue::Str((v as u8 as char).to_string()))
}

/// `ord` of a one-character unicode value.
fn unichar_ord(value: &LLValue) -> Option<u32> {
    match value {
        LLValue::Str(s) | LLValue::Const(ConstValue::UniStr(s)) => {
            let mut chars = s.chars();
            let c = chars.next()?;
            chars.next().is_none().then_some(u32::from(c))
        }
        LLValue::Const(ConstValue::UniChar(cp)) => Some(*cp),
        _ => None,
    }
}

/// `unichr`. A surrogate has no one-character `String`, so it stays a
/// `ConstValue::UniChar`.
fn unichr_from_i128(v: i128) -> Result<LLValue, TaskError> {
    if !(0..=0x10_FFFF).contains(&v) {
        return Err(TaskError {
            message: "ValueError: unichr() arg not in range".to_string(),
        });
    }
    let cp = v as u32;
    match char::from_u32(cp) {
        Some(ch) => Ok(LLValue::Str(ch.to_string())),
        None => Ok(LLValue::Const(ConstValue::UniChar(cp))),
    }
}

fn chr_from_float_trunc(f: f64) -> Result<LLValue, TaskError> {
    let t = f.trunc();
    if !(0.0..=255.0).contains(&t) {
        return Err(TaskError {
            message: "ValueError: chr() arg not in range(256)".to_string(),
        });
    }
    Ok(LLValue::Str((t as u8 as char).to_string()))
}

fn unichr_from_float_trunc(f: f64) -> Result<LLValue, TaskError> {
    let t = f.trunc();
    if !(0.0..=(0x10_FFFF as f64)).contains(&t) {
        return Err(TaskError {
            message: "ValueError: unichr() arg not in range".to_string(),
        });
    }
    unichr_from_i128(t as i128)
}

fn apply_primitive_target(
    ORIG: &LowLevelType,
    TGT: &LowLevelType,
    v: ExactInt,
) -> Result<LLValue, TaskError> {
    match TGT {
        LowLevelType::Char => chr_from_i128(v.wrapping_i128()),
        LowLevelType::UniChar => unichr_from_i128(v.wrapping_i128()),
        LowLevelType::Float => Ok(LLValue::Float(v.to_f64().to_bits())),
        LowLevelType::Bool => Ok(LLValue::Bool(v.is_nonzero())),
        t if is_number_type(t) => number_cast(t, v),
        _ => Err(TaskError {
            message: format!(
                "lltype.cast_primitive: unsupported cast {} -> {}",
                ORIG.short_name(),
                TGT.short_name()
            ),
        }),
    }
}

/// `lltype.typeOf` (`str`/`unicode` length-1) and `ord` require a
/// single character. Shared by the `ORIG == TGT` identity return and
/// the Char/UniChar `ord` branch of [`cast_primitive`].
fn require_single_character(value: &LLValue) -> Result<(), TaskError> {
    let n = match value {
        LLValue::Str(s) => s.chars().count(),
        LLValue::Const(ConstValue::UniStr(s)) => s.chars().count(),
        LLValue::Const(ConstValue::ByteStr(b)) => b.len(),
        _ => return Ok(()),
    };
    if n == 1 {
        Ok(())
    } else {
        Err(TaskError {
            message: format!(
                "TypeError: ord() expected a character, but string of length {n} found"
            ),
        })
    }
}

/// `lltype.cast_primitive(TGT, value)`.
///
/// `ORIG` is the operand's `concretetype` (`lltype.typeOf`). When
/// `None`, fall back to [`primitive_type_of_llvalue`]. Integer targets
/// use [`number_cast`] (`intmask` / `longlongmask` / `longlonglongmask`
/// / `signed_int.__new__` / `unsigned_int.__new__`).
fn cast_primitive(
    TGT: &LowLevelType,
    ORIG: Option<&LowLevelType>,
    value: &LLValue,
    opname: &str,
) -> Result<LLValue, TaskError> {
    let inferred;
    let ORIG: &LowLevelType = match ORIG {
        Some(t) => t,
        None => {
            inferred = primitive_type_of_llvalue(value, TGT)?;
            &inferred
        }
    };
    if !TGT.is_primitive() || !ORIG.is_primitive() {
        return Err(TaskError {
            message: "lltype.cast_primitive: can only primitive to primitive".to_string(),
        });
    }
    if ORIG == TGT {
        if *ORIG == LowLevelType::Char || *ORIG == LowLevelType::UniChar {
            require_single_character(value)?;
        }
        return Ok(value.clone());
    }
    if *ORIG == LowLevelType::Void {
        if *TGT == LowLevelType::Bool {
            return Ok(LLValue::Bool(false));
        }
        return Err(TaskError {
            message: format!("TypeError: cannot cast None to {}", TGT.short_name()),
        });
    }
    if *ORIG == LowLevelType::Char || *ORIG == LowLevelType::UniChar {
        require_single_character(value)?;
        let code = match value {
            LLValue::Str(s) => {
                let ch = s.chars().next().ok_or_else(|| TaskError {
                    message: format!("{opname}: empty char"),
                })?;
                u32::from(ch) as i128
            }
            LLValue::Const(ConstValue::UniStr(s)) if *ORIG == LowLevelType::UniChar => {
                let ch = s.chars().next().ok_or_else(|| TaskError {
                    message: format!("{opname}: empty char"),
                })?;
                u32::from(ch) as i128
            }
            LLValue::Const(ConstValue::UniChar(cp)) if *ORIG == LowLevelType::UniChar => {
                i128::from(*cp)
            }
            LLValue::Const(ConstValue::ByteStr(b)) if *ORIG == LowLevelType::Char => {
                let byte = b.first().copied().ok_or_else(|| TaskError {
                    message: format!("{opname}: empty char"),
                })?;
                i128::from(byte)
            }
            _ => {
                return Err(TaskError {
                    message: format!("{opname}: expected Char, got {value:?}"),
                });
            }
        };
        return apply_primitive_target(ORIG, TGT, ExactInt::I(code));
    }
    if *ORIG == LowLevelType::Float {
        let f = value.as_f64(opname)?;
        if *TGT == LowLevelType::SingleFloat {
            return Ok(LLValue::Float(((f as f32) as f64).to_bits()));
        } else if *TGT == LowLevelType::LongFloat {
            return Ok(LLValue::Float(f.to_bits()));
        }
        if f.is_nan() {
            return Err(TaskError {
                message: "ValueError: cannot convert float NaN to integer".to_string(),
            });
        }
        if f.is_infinite() {
            return Err(TaskError {
                message: "OverflowError: cannot convert float infinity to integer".to_string(),
            });
        }
        return match TGT {
            LowLevelType::Bool => Ok(LLValue::Bool(f.trunc() != 0.0)),
            LowLevelType::Char => chr_from_float_trunc(f),
            LowLevelType::UniChar => unichr_from_float_trunc(f),
            LowLevelType::Float => unreachable!("ORIG == TGT"),
            t if is_number_type(t) => number_cast_from_float(t, f),
            _ => Err(TaskError {
                message: format!(
                    "lltype.cast_primitive: unsupported cast {} -> {}",
                    ORIG.short_name(),
                    TGT.short_name()
                ),
            }),
        };
    }
    if *ORIG == LowLevelType::SingleFloat || *ORIG == LowLevelType::LongFloat {
        if *TGT == LowLevelType::Float {
            return Ok(LLValue::Float(value.as_f64(opname)?.to_bits()));
        }
        let inst = if *ORIG == LowLevelType::SingleFloat {
            "r_singlefloat"
        } else {
            "r_longfloat"
        };
        return Err(TaskError {
            message: format!("TypeError: not supported on {inst} instances"),
        });
    }
    // `lltype.cast_primitive`: Address is a Primitive;
    // `_to_primitive[Bool]` is `bool`, i.e. `fakeaddress.__nonzero__`
    // (non-null). Other Address targets keep the unsupported-cast error.
    if *ORIG == LowLevelType::Address && *TGT == LowLevelType::Bool {
        return Ok(LLValue::Bool(value.as_address(opname)?.nonzero()));
    }
    let v = match (ORIG, value) {
        (_, LLValue::Number(c, v)) => exact_int_from_rint(*c, *v),
        (
            LowLevelType::Unsigned
            | LowLevelType::UnsignedLongLong
            | LowLevelType::UnsignedLongLongLong,
            LLValue::Int(n),
        ) => ExactInt::U(*n as u64 as u128),
        (_, LLValue::Int(n)) => ExactInt::I(*n as i128),
        (_, LLValue::Int128(n)) => ExactInt::I(*n),
        (_, LLValue::UInt128(u)) => ExactInt::U(*u),
        (_, LLValue::Bool(b)) => ExactInt::I(i128::from(*b)),
        _ => {
            return Err(TaskError {
                message: format!(
                    "lltype.cast_primitive: unsupported cast {} -> {}",
                    ORIG.short_name(),
                    TGT.short_name()
                ),
            });
        }
    };
    apply_primitive_target(ORIG, TGT, v)
}

fn restype_ptr(vals: &[LLValue], opname: &str) -> Result<Ptr, TaskError> {
    let LLValue::Const(ConstValue::LowLevelType(t)) = &vals[0] else {
        return Err(TaskError {
            message: format!("LLFrame.op_{opname}: RESTYPE must be a LowLevelType"),
        });
    };
    match t.as_ref() {
        LowLevelType::Ptr(p) => Ok((**p).clone()),
        other => Err(TaskError {
            message: format!("LLFrame.op_{opname}: RESTYPE must be a Ptr, got {other:?}"),
        }),
    }
}

fn exitcase_value(value: &Hlvalue) -> Option<ConstValue> {
    match value {
        Hlvalue::Constant(c) => Some(c.value.clone()),
        Hlvalue::Variable(_) => None,
    }
}

/// Upstream `llinterp.py:387` reads `block.exits[-1].exitcase ==
/// "default"` directly.  In the Rust port the exitcase carrier is
/// `Hlvalue`; the model encodes the default sentinel as
/// `Constant(Str("default"))` (see `flowspace::model::Block` rendering).
fn exitcase_is_default(exitcase: &Option<Hlvalue>) -> bool {
    matches!(
        exitcase,
        Some(Hlvalue::Constant(Constant { value, .. })) if value.string_eq("default")
    )
}

/// Integer / Number / RInt / Bool switch-case match for `llvalue_matches_const`.
///
/// `rint_value` supplies the exact integer of a `Number`/`RInt`; other
/// carriers reuse the primitive-cast `ExactInt` reading. Mixed Bool vs
/// integer stays unmatched (previous chain). Word-sized Unsigned is
/// stored as `LLValue::Int` bits (`any_to_llvalue`), so `Int` vs `UInt`
/// also compares those bits.
fn switch_integer_case_matches(value: &LLValue, case: &ConstValue) -> bool {
    if matches!(value, LLValue::Bool(_)) != matches!(case, ConstValue::Bool(_)) {
        return false;
    }
    let (Some(left), Some(right)) = (exact_int_of_llvalue(value), exact_int_of_const(case)) else {
        return false;
    };
    left.int_eq(right)
        || matches!((value, case), (LLValue::Int(i), ConstValue::UInt(u)) if *i == *u as i64)
}

fn llvalue_matches_const(value: &LLValue, case: &ConstValue) -> bool {
    // `LLFrame.eval_block` picks the link whose `llexitcase` equals the
    // switch value (`link.llexitcase == llexitvalue`). Python integer
    // equality holds across `Number` types (`r_uchar(1) == 1`).
    if switch_integer_case_matches(value, case)
        || matches!((value, case), (LLValue::Void, ConstValue::None))
    {
        return true;
    }
    // Item 2 string split: LLValue::Str canonicalises to a Rust
    // `String`. Both ByteStr (utf8-lossy) and UniStr compare against
    // it; the comparison itself stays Python 2-bytes-shaped.
    if let LLValue::Str(a) = value {
        match case {
            ConstValue::ByteStr(b) => {
                return a.chars().map(|c| c as u32).eq(b.iter().map(|&x| x as u32));
            }
            ConstValue::UniStr(b) => return a == b,
            _ => {}
        }
    }
    false
}

/// Rust carrier for `wrap_graph()`'s returned callable.
#[derive(Clone)]
pub struct WrappedGraph {
    pub llinterpreter: Rc<LLInterpreter>,
    pub graph: GraphRef,
    pub self_arg: Vec<Rc<dyn Any>>,
}

impl WrappedGraph {
    /// `wrap_graph`'s `interp_func` (`llinterp.py`): call
    /// `llinterpreter.eval_graph`. An `LLException` from the graph
    /// propagates unchanged (`LLFrame.perform_call`).
    pub fn call(&self, args: Vec<Rc<dyn Any>>) -> Result<Rc<dyn Any>, FrameError> {
        let mut graph_args = self.self_arg.clone();
        graph_args.extend(args);
        self.llinterpreter
            .eval_graph(self.graph.clone() as Rc<dyn Any>, graph_args, false)
    }
}

/// RPython `wrap_callable(llinterpreter, fn, obj, method_name)`.
pub fn wrap_callable(
    llinterpreter: Rc<LLInterpreter>,
    fn_graph: Option<GraphRef>,
    obj: Option<Rc<dyn Any>>,
    method_name: Option<&str>,
) -> Result<(String, WrappedGraph), TaskError> {
    if let Some(method_name) = method_name {
        return Err(TaskError {
            message: format!(
                "llinterp.py:1392 wrap_callable method lookup for {method_name:?} is not ported"
            ),
        });
    }
    let graph = fn_graph.ok_or_else(|| TaskError {
        message: "llinterp.py:1392 wrap_callable expected a staticmethod graph".to_string(),
    })?;
    let self_arg = obj.into_iter().collect();
    Ok(wrap_graph(llinterpreter, graph, self_arg))
}

/// RPython `wrap_graph(llinterpreter, graph, self_arg)`.
pub fn wrap_graph(
    llinterpreter: Rc<LLInterpreter>,
    graph: GraphRef,
    self_arg: Vec<Rc<dyn Any>>,
) -> (String, WrappedGraph) {
    let name = graph.borrow().name.clone();
    (
        name,
        WrappedGraph {
            llinterpreter,
            graph,
            self_arg,
        },
    )
}

/// RPython `enumerate_exceptions_top_down()`: walk
/// `exceptions.__dict__.values()`, adding each class that is a
/// subclass of `BaseException`, bases first.
pub fn enumerate_exceptions_top_down() -> Vec<HostObject> {
    let base_exc = HOST_ENV
        .lookup_builtin("BaseException")
        .expect("HOST_ENV BaseException");
    let mut result = Vec::new();
    let mut seen: HashSet<HostObject> = HashSet::new();
    fn addcls(
        cls: &HostObject,
        base_exc: &HostObject,
        result: &mut Vec<HostObject>,
        seen: &mut HashSet<HostObject>,
    ) {
        if !cls.is_class() || !cls.is_subclass_of(base_exc) {
            return;
        }
        if seen.contains(cls) {
            return;
        }
        if let Some(bases) = cls.class_bases() {
            for base in bases {
                addcls(base, base_exc, result, seen);
            }
        }
        result.push(cls.clone());
        seen.insert(cls.clone());
    }
    let classes = HOST_ENV
        .import_module("exceptions")
        .expect("HOST_ENV exceptions module")
        .module_values();
    for cls in &classes {
        addcls(cls, &base_exc, &mut result, &mut seen);
    }
    result
}

/// RPython `_address_of_local_var`.
#[derive(Clone)]
pub struct _address_of_local_var {
    pub frame: Rc<RefCell<LLFrame>>,
    pub v: Variable,
}

impl _address_of_local_var {
    pub const _TYPE: LowLevelType = LowLevelType::Address;

    pub fn new(frame: Rc<RefCell<LLFrame>>, v: Variable) -> Self {
        Self { frame, v }
    }

    pub fn _getaddress(&self) -> _address_of_local_var_accessor {
        _address_of_local_var_accessor::new(self.frame.clone(), self.v.clone())
    }

    pub fn address(&self) -> _address_of_local_var_accessor {
        self._getaddress()
    }
}

/// RPython `_address_of_local_var_accessor`.
#[derive(Clone)]
pub struct _address_of_local_var_accessor {
    pub frame: Rc<RefCell<LLFrame>>,
    pub v: Variable,
}

impl _address_of_local_var_accessor {
    pub fn new(frame: Rc<RefCell<LLFrame>>, v: Variable) -> Self {
        Self { frame, v }
    }

    /// RPython `__getitem__(0)`.
    pub fn __getitem__(&self, index: usize) -> Result<_address, TaskError> {
        if index != 0 {
            return Err(TaskError {
                message: "address of local vars only support [0] indexing".to_string(),
            });
        }
        match self
            .frame
            .borrow()
            .getval(&Hlvalue::Variable(self.v.clone()))?
        {
            LLValue::Ptr(p) => Ok(self.unwrap_possible_weakref(llmemory::cast_ptr_to_adr(&p))),
            other => Err(TaskError {
                message: format!(
                    "_address_of_local_var_accessor.__getitem__: expected local Ptr, got {other:?}"
                ),
            }),
        }
    }

    /// RPython `__setitem__(0, newvalue)`.
    pub fn __setitem__(&self, index: usize, newvalue: _address) -> Result<(), TaskError> {
        if index != 0 {
            return Err(TaskError {
                message: "address of local vars only support [0] indexing".to_string(),
            });
        }
        let ptr_type = match self.v.concretetype() {
            Some(LowLevelType::Ptr(ptr_type)) => ptr_type,
            other => {
                return Err(TaskError {
                    message: format!("llinterp.py:1456 expected Ptr concretetype, got {other:?}"),
                });
            }
        };
        let p = llmemory::cast_adr_to_ptr(&newvalue, &ptr_type).map_err(|message| TaskError {
            message: format!("llinterp.py:1456 cast_adr_to_ptr failed: {message}"),
        })?;
        self.frame.borrow_mut().setvar(
            &Hlvalue::Variable(self.v.clone()),
            LLValue::Ptr(Box::new(p)),
        )
    }

    pub fn unwrap_possible_weakref(&self, addr: _address) -> _address {
        addr
    }
}

/// RPython `_address_of_thread_local`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct _address_of_thread_local;

impl _address_of_thread_local {
    pub const _TYPE: LowLevelType = LowLevelType::Address;
    pub const is_fake_thread_local_addr: bool = true;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::annotator::annrpython::RPythonAnnotator;
    use crate::flowspace::model::{Block, BlockRefExt, HOST_ENV, LAST_EXCEPTION, Link};
    use crate::test_support::rtyping::{empty_llops, initialized_rtyper, operation, typed_var};
    use crate::translator::rtyper::lltypesystem::lltype::{
        _getconcretetype, Array, FuncType, GCREF, LowLevelType, Ptr, cast_opaque_ptr, functionptr,
        functionptr_for_graph_with_type, getfunctionptr, nullptr,
    };
    use crate::translator::rtyper::rclass::{Flavor, InstanceRepr, OBJECT};
    use crate::translator::rtyper::rmodel::{Repr, address_repr};
    use crate::translator::rtyper::rtyper::{LowLevelFunction, RPythonTyper};

    fn fixture_typer() -> Rc<RPythonTyper> {
        let ann = RPythonAnnotator::new(None, None, None, false);
        Rc::new(RPythonTyper::new(&ann))
    }

    #[test]
    fn mask_to_i64_follows_signed_width() {
        // wasm32 Signed is 8; a native 4-byte Signed truncates.
        assert_eq!(mask_to_i64(0xffff_ffff, 8, true), 0xffff_ffff);
        assert_eq!(mask_to_i64(0xffff_ffff, 4, true), -1);
        assert_eq!(mask_to_i64(0x1_0000_0000, 8, false), 0x1_0000_0000);
        assert_eq!(mask_to_i64(0x1_0000_0000, 4, false), 0);
    }

    #[test]
    fn llinterpreter_init_mirrors_upstream_slots() {
        // Upstream `:72-82`: `__init__(typer, tracing=True,
        // exc_data_ptr=None)` writes `bindings = {}`, `typer = typer`,
        // `exc_data_ptr = exc_data_ptr`, `frame_stack = []`, `tracer
        // = None or Tracer()`.
        let typer = fixture_typer();
        let interp = LLInterpreter::new(typer, true, None);
        assert!(interp.bindings.borrow().is_empty());
        assert!(interp.exc_data_ptr.is_none());
        assert!(interp.frame_stack.borrow().is_empty());
    }

    #[test]
    fn top_level_helper_parity_surface() {
        use crate::translator::rtyper::lltypesystem::lltype::{
            MallocFlavor, Struct, malloc, typeOf,
        };

        assert_eq!(log.name, "llinterp");
        let err = PleaseOverwriteStoreException("overwrite me".to_string());
        assert_eq!(err.to_string(), "overwrite me");

        let struct_t = LowLevelType::Struct(Box::new(Struct::gc("pkg.C", vec![])));
        let ptr = malloc(struct_t, None, MallocFlavor::Gc, true).expect("malloc instance");
        checkptr(&LowLevelValue::Ptr(Box::new(ptr.clone()))).expect("checkptr accepts Ptr");
        checkadr(&LowLevelValue::Address(llmemory::cast_ptr_to_adr(&ptr)))
            .expect("checkadr accepts Address");
        assert!(checkptr(&LowLevelValue::Bool(true)).is_err());
        assert!(checkadr(&LowLevelValue::Bool(true)).is_err());

        let graph = Rc::new(RefCell::new(FunctionGraph::new(
            "addr_frame",
            Block::shared(vec![]),
        )));
        let frame = Rc::new(RefCell::new(LLFrame::new(
            graph,
            Vec::new(),
            dummy_interpreter(),
        )));
        let v = Variable::named("p");
        v.set_concretetype(Some(LowLevelType::Ptr(Box::new(typeOf(&ptr)))));
        frame
            .borrow_mut()
            .setvar(
                &Hlvalue::Variable(v.clone()),
                LLValue::Ptr(Box::new(ptr.clone())),
            )
            .expect("seed local ptr");
        let local_addr = _address_of_local_var::new(frame.clone(), v.clone());
        let accessor = local_addr.address();
        assert_eq!(
            accessor.__getitem__(0).expect("local address"),
            llmemory::cast_ptr_to_adr(&ptr)
        );
        assert!(accessor.__getitem__(1).is_err());
        accessor
            .__setitem__(0, llmemory::cast_ptr_to_adr(&ptr))
            .expect("write local address");

        assert_eq!(_address_of_local_var::_TYPE, LowLevelType::Address);
        assert_eq!(_address_of_thread_local::_TYPE, LowLevelType::Address);
        let classes = enumerate_exceptions_top_down();
        assert_eq!(
            classes.first().map(|c| c.simple_name()),
            Some("BaseException")
        );
        let exception_pos = classes
            .iter()
            .position(|c| c.simple_name() == "Exception")
            .expect("Exception");
        let valueerror_pos = classes
            .iter()
            .position(|c| c.simple_name() == "ValueError")
            .expect("ValueError");
        assert!(exception_pos < valueerror_pos);
        for (i, cls) in classes.iter().enumerate() {
            assert!(
                classes[..i].iter().all(|prev| prev != cls),
                "duplicate identity {}",
                cls.simple_name()
            );
        }
    }

    #[test]
    fn eval_graph_rejects_non_graph_until_driver_passes_real_entry_graph() {
        let interp = Rc::new(LLInterpreter::new(fixture_typer(), false, None));
        let err = interp
            .eval_graph(Rc::new(()) as Rc<dyn Any>, Vec::new(), false)
            .expect_err("non-graph inputs still fail at the typed leaf")
            .into_task_error();
        assert!(err.message.contains("llinterp.py:84"), "{}", err.message);
    }

    #[test]
    fn eval_graph_runs_straight_line_int_add_to_returnblock() {
        // Covers upstream `eval_graph` (`llinterp.py`),
        // `LLFrame.eval` (`:282-307`), `fillvars/getval/setvar`
        // (`:236-268`), single-exit `eval_block` (`:309-403`), and
        // primitive `eval_operation` dispatch (`:405-525`).
        let x = Variable::named("x");
        x.set_concretetype(Some(LowLevelType::Signed));
        let y = Variable::named("y");
        y.set_concretetype(Some(LowLevelType::Signed));
        let z = Variable::named("z");
        z.set_concretetype(Some(LowLevelType::Signed));

        let start = Block::shared(vec![x.clone().into(), y.clone().into()]);
        start.borrow_mut().operations.push(SpaceOperation::new(
            "int_add",
            vec![x.into(), y.into()],
            z.clone().into(),
        ));
        let retvar = Hlvalue::Variable(Variable::named("ret"));
        if let Hlvalue::Variable(v) = &retvar {
            v.set_concretetype(Some(LowLevelType::Signed));
        }
        let graph = Rc::new(RefCell::new(FunctionGraph::with_return_var(
            "add",
            start.clone(),
            retvar,
        )));
        let returnblock = graph.borrow().returnblock.clone();
        start.closeblock(vec![
            Link::new(vec![z.into()], Some(returnblock), None).into_ref(),
        ]);

        let interp = Rc::new(LLInterpreter::new(fixture_typer(), false, None));
        let out = interp
            .eval_graph(
                graph as Rc<dyn Any>,
                vec![
                    Rc::new(40_i64) as Rc<dyn Any>,
                    Rc::new(2_i64) as Rc<dyn Any>,
                ],
                false,
            )
            .expect("straight-line int_add graph should run");
        assert_eq!(*out.downcast::<i64>().expect("Signed return"), 42);
        assert!(interp.frame_stack.borrow().is_empty());
        // Upstream `:99` `LLInterpreter.current_interpreter = self`:
        // every public eval_graph entry must have published the
        // thread-local pointer while running. After return the local
        // mirror is restored to the prior (empty) Weak.
        assert!(LLInterpreter::current_interpreter().is_none());
    }

    #[test]
    fn eval_graph_length_of_simple_gcarray_from_opaque_returns_array_len() {
        // `LLFrame.op_length_of_simple_gcarray_from_opaque` (`llinterp.py`):
        // `checkptr` then `lltype.length_of_simple_gcarray_from_opaque`.
        let opaque = Variable::named("opaque_ptr");
        opaque.set_concretetype(Some(GCREF.clone()));
        let n = Variable::named("n");
        n.set_concretetype(Some(LowLevelType::Signed));

        let start = Block::shared(vec![opaque.clone().into()]);
        start.borrow_mut().operations.push(SpaceOperation::new(
            "length_of_simple_gcarray_from_opaque",
            vec![opaque.into()],
            n.clone().into(),
        ));
        let retvar = Hlvalue::Variable(Variable::named("ret"));
        if let Hlvalue::Variable(v) = &retvar {
            v.set_concretetype(Some(LowLevelType::Signed));
        }
        let graph = Rc::new(RefCell::new(FunctionGraph::with_return_var(
            "len_opaque",
            start.clone(),
            retvar,
        )));
        let returnblock = graph.borrow().returnblock.clone();
        start.closeblock(vec![
            Link::new(vec![n.into()], Some(returnblock), None).into_ref(),
        ]);

        let array_ty = LowLevelType::Array(Box::new(Array::gc(LowLevelType::Signed)));
        let arrayptr = malloc(array_ty, Some(5), MallocFlavor::Gc, true).expect("malloc GcArray");
        let LowLevelType::Ptr(gcref_t) = &*GCREF else {
            panic!("GCREF must be a Ptr");
        };
        let gcref = cast_opaque_ptr(gcref_t, &arrayptr).expect("hide array behind GCREF");

        let interp = Rc::new(LLInterpreter::new(fixture_typer(), false, None));
        let out = interp
            .eval_graph(
                graph as Rc<dyn Any>,
                vec![Rc::new(LowLevelValue::Ptr(Box::new(gcref))) as Rc<dyn Any>],
                false,
            )
            .expect("length_of_simple_gcarray_from_opaque graph should run");
        assert_eq!(*out.downcast::<i64>().expect("Signed return"), 5);
    }

    #[test]
    fn eval_graph_cast_opaque_ptr_round_trips_a_gc_array() {
        // malloc_varsize a GcArray(Signed) of length 3, hide it behind
        // GCREF, recover the array pointer, and read the length both as
        // `length_of_simple_gcarray_from_opaque` and `getarraysize`.
        use crate::flowspace::model::Constant as FlowConstant;
        use crate::translator::rtyper::lltypesystem::lltype::Array;

        let array_ty = LowLevelType::Array(Box::new(Array::gc(LowLevelType::Signed)));
        let array_ptr_ty = LowLevelType::Ptr(Box::new(
            Ptr::from_container_type(array_ty.clone()).expect("array ptr type"),
        ));
        let type_c = || {
            Hlvalue::Constant(FlowConstant::new(ConstValue::LowLevelType(Box::new(
                array_ty.clone(),
            ))))
        };
        let flavor_c = || {
            let mut flags = indexmap::IndexMap::new();
            flags.insert(ConstValue::byte_str("flavor"), ConstValue::byte_str("gc"));
            Hlvalue::Constant(FlowConstant::new(ConstValue::Dict(std::sync::Arc::new(
                flags,
            ))))
        };
        let int_c = |n: i64| Hlvalue::Constant(FlowConstant::new(ConstValue::Int(n)));

        let p = Variable::named("p");
        p.set_concretetype(Some(array_ptr_ty.clone()));
        let g = Variable::named("g");
        g.set_concretetype(Some(GCREF.clone()));
        let q = Variable::named("q");
        q.set_concretetype(Some(array_ptr_ty));
        let n = Variable::named("n");
        n.set_concretetype(Some(LowLevelType::Signed));
        let s = Variable::named("s");
        s.set_concretetype(Some(LowLevelType::Signed));

        let start = Block::shared(vec![]);
        start.borrow_mut().operations.push(SpaceOperation::new(
            "malloc_varsize",
            vec![type_c(), flavor_c(), int_c(3)],
            p.clone().into(),
        ));
        start.borrow_mut().operations.push(SpaceOperation::new(
            "cast_opaque_ptr",
            vec![p.into()],
            g.clone().into(),
        ));
        start.borrow_mut().operations.push(SpaceOperation::new(
            "cast_opaque_ptr",
            vec![g.clone().into()],
            q.clone().into(),
        ));
        start.borrow_mut().operations.push(SpaceOperation::new(
            "length_of_simple_gcarray_from_opaque",
            vec![g.into()],
            n.clone().into(),
        ));
        start.borrow_mut().operations.push(SpaceOperation::new(
            "getarraysize",
            vec![q.into()],
            s.into(),
        ));

        let retvar = Hlvalue::Variable(Variable::named("ret"));
        if let Hlvalue::Variable(v) = &retvar {
            v.set_concretetype(Some(LowLevelType::Signed));
        }
        let graph = Rc::new(RefCell::new(FunctionGraph::with_return_var(
            "cast_opaque_roundtrip",
            start.clone(),
            retvar,
        )));
        let returnblock = graph.borrow().returnblock.clone();
        start.closeblock(vec![
            Link::new(vec![n.into()], Some(returnblock), None).into_ref(),
        ]);

        let interp = Rc::new(LLInterpreter::new(fixture_typer(), false, None));
        let out = interp
            .eval_graph(graph as Rc<dyn Any>, Vec::new(), false)
            .expect("cast_opaque_ptr round-trip graph should run");
        assert_eq!(*out.downcast::<i64>().expect("Signed return"), 3);
    }

    #[test]
    fn eval_graph_cast_pointer_between_struct_and_parent() {
        // rclass inheritance: child's first inlined field is the parent
        // GcStruct. `cast_pointer` up-casts the child ptr to the parent
        // ptr type; `getfield` then reads a parent field.
        use crate::flowspace::model::Constant as FlowConstant;

        let object_t = Struct::gc("object", vec![("typeptr".into(), LowLevelType::Signed)]);
        let sub_t = Struct::gc(
            "subclass",
            vec![
                (
                    "super".into(),
                    LowLevelType::Struct(Box::new(object_t.clone())),
                ),
                ("x".into(), LowLevelType::Signed),
            ],
        );
        let object_ptr_ty = LowLevelType::Ptr(Box::new(
            Ptr::from_container_type(LowLevelType::Struct(Box::new(object_t)))
                .expect("parent ptr type"),
        ));
        let sub_ptr_ty = LowLevelType::Ptr(Box::new(
            Ptr::from_container_type(LowLevelType::Struct(Box::new(sub_t.clone())))
                .expect("child ptr type"),
        ));

        let child = Variable::named("child");
        child.set_concretetype(Some(sub_ptr_ty));
        let parent = Variable::named("parent");
        parent.set_concretetype(Some(object_ptr_ty));
        let set = Variable::named("set");
        set.set_concretetype(Some(LowLevelType::Void));
        let n = Variable::named("n");
        n.set_concretetype(Some(LowLevelType::Signed));

        let field = || Hlvalue::Constant(FlowConstant::new(ConstValue::byte_str("typeptr")));
        let forty_two = || Hlvalue::Constant(FlowConstant::new(ConstValue::Int(42)));

        let start = Block::shared(vec![child.clone().into()]);
        start.borrow_mut().operations.push(SpaceOperation::new(
            "cast_pointer",
            vec![child.into()],
            parent.clone().into(),
        ));
        start.borrow_mut().operations.push(SpaceOperation::new(
            "setfield",
            vec![parent.clone().into(), field(), forty_two()],
            set.into(),
        ));
        start.borrow_mut().operations.push(SpaceOperation::new(
            "getfield",
            vec![parent.into(), field()],
            n.clone().into(),
        ));

        let retvar = Hlvalue::Variable(Variable::named("ret"));
        if let Hlvalue::Variable(v) = &retvar {
            v.set_concretetype(Some(LowLevelType::Signed));
        }
        let graph = Rc::new(RefCell::new(FunctionGraph::with_return_var(
            "cast_parent",
            start.clone(),
            retvar,
        )));
        let returnblock = graph.borrow().returnblock.clone();
        start.closeblock(vec![
            Link::new(vec![n.into()], Some(returnblock), None).into_ref(),
        ]);

        let subptr = malloc(
            LowLevelType::Struct(Box::new(sub_t)),
            None,
            MallocFlavor::Gc,
            true,
        )
        .expect("malloc subclass");

        let interp = Rc::new(LLInterpreter::new(fixture_typer(), false, None));
        let out = interp
            .eval_graph(
                graph as Rc<dyn Any>,
                vec![Rc::new(LowLevelValue::Ptr(Box::new(subptr))) as Rc<dyn Any>],
                false,
            )
            .expect("cast_pointer parent-field graph should run");
        assert_eq!(*out.downcast::<i64>().expect("Signed return"), 42);
    }

    #[test]
    fn getoperationhandler_folds_uint_div_mod_and_casts() {
        // Covers the `op_uint_floordiv` / `op_uint_mod` / `op_uint_is_true`
        // / `op_cast_uint_to_int` folds (opimpl.py, `r_uint` templates +
        // :465-467), chained straight-line so one eval_graph run exercises
        // all four: 12345 //u 10 = 1234; 1234 %u 10 = 4; intmask(4) = 4;
        // is_true(4) = True; cast_bool_to_int(True) = 1. The result folds the
        // `cast_uint_to_int` value `s` back in (`int_add(s, c) = 4 + 1 = 5`)
        // so a broken `uint_floordiv`/`uint_mod` — which `uint_is_true` alone
        // would collapse to 1 for any nonzero result — changes the return.
        use crate::flowspace::model::Constant as FlowConstant;
        let ten = || Hlvalue::Constant(FlowConstant::new(ConstValue::Int(10)));

        let x = Variable::named("x");
        x.set_concretetype(Some(LowLevelType::Signed));
        let a = Variable::named("a");
        a.set_concretetype(Some(LowLevelType::Unsigned));
        let b = Variable::named("b");
        b.set_concretetype(Some(LowLevelType::Unsigned));
        let s = Variable::named("s");
        s.set_concretetype(Some(LowLevelType::Signed));
        let t = Variable::named("t");
        t.set_concretetype(Some(LowLevelType::Bool));
        let c = Variable::named("c");
        c.set_concretetype(Some(LowLevelType::Signed));
        let d = Variable::named("d");
        d.set_concretetype(Some(LowLevelType::Signed));

        let start = Block::shared(vec![x.clone().into()]);
        start.borrow_mut().operations.push(SpaceOperation::new(
            "uint_floordiv",
            vec![x.into(), ten()],
            a.clone().into(),
        ));
        start.borrow_mut().operations.push(SpaceOperation::new(
            "uint_mod",
            vec![a.into(), ten()],
            b.clone().into(),
        ));
        start.borrow_mut().operations.push(SpaceOperation::new(
            "cast_uint_to_int",
            vec![b.into()],
            s.clone().into(),
        ));
        start.borrow_mut().operations.push(SpaceOperation::new(
            "uint_is_true",
            vec![s.clone().into()],
            t.clone().into(),
        ));
        start.borrow_mut().operations.push(SpaceOperation::new(
            "cast_bool_to_int",
            vec![t.into()],
            c.clone().into(),
        ));
        start.borrow_mut().operations.push(SpaceOperation::new(
            "int_add",
            vec![s.into(), c.clone().into()],
            d.clone().into(),
        ));

        let retvar = Hlvalue::Variable(Variable::named("ret"));
        if let Hlvalue::Variable(v) = &retvar {
            v.set_concretetype(Some(LowLevelType::Signed));
        }
        let graph = Rc::new(RefCell::new(FunctionGraph::with_return_var(
            "uint_chain",
            start.clone(),
            retvar,
        )));
        let returnblock = graph.borrow().returnblock.clone();
        start.closeblock(vec![
            Link::new(vec![d.into()], Some(returnblock), None).into_ref(),
        ]);

        let interp = Rc::new(LLInterpreter::new(fixture_typer(), false, None));
        let out = interp
            .eval_graph(
                graph as Rc<dyn Any>,
                vec![Rc::new(12345_i64) as Rc<dyn Any>],
                false,
            )
            .expect("uint fold chain should run");
        // 4 (cast_uint_to_int of 1234 %u 10) + 1 (cast_bool_to_int of is_true) = 5.
        assert_eq!(*out.downcast::<i64>().expect("Signed return"), 5);
    }

    #[test]
    fn getoperationhandler_mallocs_char_array_and_writes_through_pointer() {
        // Covers malloc_varsize (bare GcArray path), cast_int_to_char (char =
        // one-char Str), and setarrayitem writing through the Arc-shared
        // `_ptr` carrier: allocate a 3-char array, write 'a'/'b'/'c', return
        // the pointer, and confirm the writes persisted on the allocation.
        use crate::flowspace::model::Constant as FlowConstant;
        use crate::translator::rtyper::lltypesystem::lltype::Array;

        let char_array = LowLevelType::Array(Box::new(Array::gc(LowLevelType::Char)));
        let type_c = || {
            Hlvalue::Constant(FlowConstant::new(ConstValue::LowLevelType(Box::new(
                char_array.clone(),
            ))))
        };
        let flavor_c = || crate::translator::rtyper::rmodel::gc_flavor_const().expect("gc flavor");
        let int_c = |n: i64| Hlvalue::Constant(FlowConstant::new(ConstValue::Int(n)));

        let arr = Variable::named("arr");
        let start = Block::shared(vec![]);
        start.borrow_mut().operations.push(SpaceOperation::new(
            "malloc_varsize",
            vec![type_c(), flavor_c(), int_c(3)],
            arr.clone().into(),
        ));
        for (idx, code) in [(0_i64, 97_i64), (1, 98), (2, 99)] {
            let ch = Variable::named("ch");
            ch.set_concretetype(Some(LowLevelType::Char));
            start.borrow_mut().operations.push(SpaceOperation::new(
                "cast_int_to_char",
                vec![int_c(code)],
                ch.clone().into(),
            ));
            let set = Variable::named("set");
            set.set_concretetype(Some(LowLevelType::Void));
            start.borrow_mut().operations.push(SpaceOperation::new(
                "setarrayitem",
                vec![arr.clone().into(), int_c(idx), ch.into()],
                set.into(),
            ));
        }

        let retvar = Hlvalue::Variable(Variable::named("ret"));
        let graph = Rc::new(RefCell::new(FunctionGraph::with_return_var(
            "malloc_write",
            start.clone(),
            retvar,
        )));
        let returnblock = graph.borrow().returnblock.clone();
        start.closeblock(vec![
            Link::new(vec![arr.into()], Some(returnblock), None).into_ref(),
        ]);

        let interp = Rc::new(LLInterpreter::new(fixture_typer(), false, None));
        let out = interp
            .eval_graph(graph as Rc<dyn Any>, Vec::new(), false)
            .expect("malloc + write-through graph should run");
        let LowLevelValue::Ptr(ptr) = &*out.downcast::<LowLevelValue>().expect("Ptr return") else {
            panic!("expected an array pointer return");
        };
        for (idx, expected) in [(0_usize, 'a'), (1, 'b'), (2, 'c')] {
            match ptr.getitem(idx as i64).expect("in-bounds read") {
                LowLevelValue::Char(c) => assert_eq!(c, expected, "char at {idx}"),
                other => panic!("expected Char at {idx}, got {other:?}"),
            }
        }
    }

    #[test]
    fn allocations_and_writes_go_through_the_interpreter_heap() {
        struct RecordingHeap(RefCell<Vec<&'static str>>);
        #[allow(non_snake_case)]
        impl Heap for RecordingHeap {
            fn malloc(
                &self,
                T: LowLevelType,
                n: Option<usize>,
                flavor: MallocFlavor,
                zero: bool,
                track_allocation: bool,
            ) -> Result<_ptr, String> {
                self.0.borrow_mut().push("malloc");
                LLHeap.malloc(T, n, flavor, zero, track_allocation)
            }
            fn free(
                &self,
                p: &_ptr,
                flavor: MallocFlavor,
                track_allocation: bool,
            ) -> Result<(), String> {
                self.0.borrow_mut().push("free");
                LLHeap.free(p, flavor, track_allocation)
            }
            fn setfield(
                &self,
                p: &mut _ptr,
                field_name: &str,
                newvalue: LowLevelValue,
            ) -> Result<(), String> {
                self.0.borrow_mut().push("setfield");
                LLHeap.setfield(p, field_name, newvalue)
            }
            fn setarrayitem(
                &self,
                p: &mut _ptr,
                index: i64,
                newvalue: LowLevelValue,
            ) -> Result<(), String> {
                self.0.borrow_mut().push("setarrayitem");
                LLHeap.setarrayitem(p, index, newvalue)
            }
            fn setinterior(
                &self,
                toplevelcontainer: &_ptr,
                inneraddr: &_address,
                INNERTYPE: &LowLevelType,
                newvalue: LowLevelValue,
                offsets: &[InteriorOffset],
            ) -> Result<(), String> {
                self.0.borrow_mut().push("setinterior");
                LLHeap.setinterior(toplevelcontainer, inneraddr, INNERTYPE, newvalue, offsets)
            }
            fn shrink_array(&self, p: &_ptr, smallersize: i64) -> bool {
                self.0.borrow_mut().push("shrink_array");
                LLHeap.shrink_array(p, smallersize)
            }
        }

        let heap = Rc::new(RecordingHeap(RefCell::new(Vec::new())));
        let mut interp = LLInterpreter::new(fixture_typer(), false, None);
        interp.heap = heap.clone();
        let interp = Rc::new(interp);
        let graph = Rc::new(RefCell::new(FunctionGraph::new(
            "heap",
            Block::shared(vec![]),
        )));
        let mut frame = LLFrame::new(graph, Vec::new(), interp);
        let type_c = |t| LLValue::Const(ConstValue::LowLevelType(Box::new(t)));
        let flags = |flavor| {
            let flags = indexmap::IndexMap::from([(
                ConstValue::byte_str("flavor"),
                ConstValue::byte_str(flavor),
            )]);
            LLValue::Const(ConstValue::Dict(std::sync::Arc::new(flags)))
        };
        let struct_t = LowLevelType::Struct(Box::new(Struct::new(
            "S",
            vec![
                ("x".into(), LowLevelType::Signed),
                ("v".into(), LowLevelType::Void),
            ],
        )));
        let array_t = LowLevelType::Array(Box::new(
            crate::translator::rtyper::lltypesystem::lltype::Array::gc(LowLevelType::Signed),
        ));

        let p = frame
            .getoperationhandler("malloc", &[type_c(struct_t.clone()), flags("stack")], None)
            .expect("malloc");
        let field = LLValue::Const(ConstValue::byte_str("x"));
        frame
            .getoperationhandler("setfield", &[p.clone(), field, LLValue::Int(1)], None)
            .expect("setfield");
        // A store into a `Void` field does not reach the heap.
        let field = LLValue::Const(ConstValue::byte_str("v"));
        frame
            .getoperationhandler("setfield", &[p, field, LLValue::Int(1)], None)
            .expect("setfield of a Void field");
        let a = frame
            .getoperationhandler(
                "malloc_varsize",
                &[type_c(array_t), flags("gc"), LLValue::Int(2)],
                None,
            )
            .expect("malloc_varsize");
        frame
            .getoperationhandler(
                "setarrayitem",
                &[a.clone(), LLValue::Int(0), LLValue::Int(1)],
                None,
            )
            .expect("setarrayitem");
        // `s.chars[1] = c`: only the one that is not bare reaches the heap.
        let string = frame
            .getoperationhandler(
                "malloc_varsize",
                &[
                    type_c(crate::translator::rtyper::lltypesystem::rstr::STR.clone()),
                    flags("gc"),
                    LLValue::Int(2),
                ],
                None,
            )
            .expect("malloc_varsize");
        let chars = LLValue::Const(ConstValue::byte_str("chars"));
        let char_ = |c: &str| LLValue::Str(c.to_string());
        for (opname, index, c) in [
            ("setinteriorfield", 1, "y"),
            ("bare_setinteriorfield", 0, "x"),
        ] {
            let args = [string.clone(), chars.clone(), LLValue::Int(index), char_(c)];
            frame
                .getoperationhandler(opname, &args, None)
                .expect(opname);
        }
        for (index, c) in [(0, 'x'), (1, 'y')] {
            let args = [string.clone(), chars.clone(), LLValue::Int(index)];
            let read = frame.getoperationhandler("getinteriorfield", &args, None);
            let read = read.expect("getinteriorfield");
            let read = llvalue_to_lowlevel_for_store(&read, &LowLevelType::Char, "read");
            assert_eq!(read.expect("a Char"), LowLevelValue::Char(c));
        }
        // An offset can go backward from a pointer into the array.
        let LLValue::Ptr(array) = &a else {
            panic!("not a pointer: {a:?}");
        };
        use crate::translator::rtyper::lltypesystem::lltype::{direct_arrayitems, direct_ptradd};
        let second = direct_arrayitems(array).and_then(|p| direct_ptradd(&p, 1));
        let second = LLValue::Ptr(Box::new(second.expect("a pointer to the second item")));
        frame
            .getoperationhandler(
                "bare_setinteriorfield",
                &[second, LLValue::Int(-1), LLValue::Int(7)],
                None,
            )
            .expect("bare_setinteriorfield");
        let first = array.getitem(0).expect("the first item");
        assert_eq!(first, LowLevelValue::Signed(7));
        let raw = frame
            .getoperationhandler("malloc", &[type_c(struct_t), flags("raw")], None)
            .expect("malloc");
        let free = |frame: &mut LLFrame, p: &LLValue, flavor| {
            frame.getoperationhandler("free", &[p.clone(), flags(flavor)], None)
        };
        assert!(free(&mut frame, &raw, "gc").is_err());
        free(&mut frame, &raw, "raw").expect("free");
        let LLValue::Ptr(raw) = &raw else {
            panic!("malloc returns a pointer");
        };
        assert_eq!(raw._was_freed(), Ok(true));
        assert_eq!(
            *heap.0.borrow(),
            [
                "malloc",
                "setfield",
                "malloc",
                "setarrayitem",
                "malloc",
                "setinterior",
                "malloc",
                "free"
            ]
        );
        frame.free_alloca_objects().expect("free");
    }

    #[test]
    fn getoperationhandler_malloc_varsize_rejects_negative_length() {
        // A `malloc_varsize` whose length is negative must fail before any
        // allocation: the `usize::try_from(n_signed)` guard turns a `-1` length
        // into a `TaskError` ("negative varsize length") rather than allocating
        // a wrapped-huge array. Same graph shape as the write-through test,
        // stopped at the single failing malloc.
        use crate::flowspace::model::Constant as FlowConstant;
        use crate::translator::rtyper::lltypesystem::lltype::Array;

        let char_array = LowLevelType::Array(Box::new(Array::gc(LowLevelType::Char)));
        let type_c = Hlvalue::Constant(FlowConstant::new(ConstValue::LowLevelType(Box::new(
            char_array,
        ))));
        let flavor_c = Hlvalue::Constant(FlowConstant::new(ConstValue::Dict(std::sync::Arc::new(
            indexmap::IndexMap::new(),
        ))));
        let neg_len = Hlvalue::Constant(FlowConstant::new(ConstValue::Int(-1)));

        let arr = Variable::named("arr");
        let start = Block::shared(vec![]);
        start.borrow_mut().operations.push(SpaceOperation::new(
            "malloc_varsize",
            vec![type_c, flavor_c, neg_len],
            arr.clone().into(),
        ));

        let graph = Rc::new(RefCell::new(FunctionGraph::with_return_var(
            "malloc_neg",
            start.clone(),
            arr.clone().into(),
        )));
        let returnblock = graph.borrow().returnblock.clone();
        start.closeblock(vec![
            Link::new(vec![arr.into()], Some(returnblock), None).into_ref(),
        ]);

        let interp = Rc::new(LLInterpreter::new(fixture_typer(), false, None));
        let err = interp
            .eval_graph(graph as Rc<dyn Any>, Vec::new(), false)
            .expect_err("negative varsize length must abort evaluation before allocating")
            .into_task_error();
        let msg = err.message;
        assert!(
            msg.contains("negative varsize length"),
            "expected a negative-length rejection, got {msg:?}"
        );
    }

    #[test]
    fn build_ll_int2dec_executes_to_decimal_strings() {
        // Run the synthesised `ll_int2dec` helper graph
        // (`lltypesystem/rstr.rs`) end-to-end through the interpreter and read
        // the decimal string back out of the returned STR pointer. This is the
        // executing correctness gate the hex builder's shape-only test lacks —
        // it catches an off-by-one in the reversed `total_len - j - 1` slot or a
        // swapped link argument that a BFS-of-opnames assertion cannot.
        use crate::translator::rtyper::lltypesystem::rstr::build_ll_int2dec_helper_graph;

        fn read_rpy_string(strptr: &_ptr) -> String {
            let LowLevelValue::InteriorPtr(chars) = strptr.getattr("chars").expect("chars field")
            else {
                panic!("chars is not an interior pointer");
            };
            let mut s = String::new();
            let mut i = 0usize;
            while let Ok(LowLevelValue::Char(c)) = chars.getitem(i as i64) {
                s.push(c);
                i += 1;
            }
            s
        }

        let interp = Rc::new(LLInterpreter::new(fixture_typer(), false, None));
        let run = |helper: &crate::flowspace::pygraph::PyGraph, input: i64| -> String {
            let out = interp
                .eval_graph(
                    helper.graph.clone() as Rc<dyn Any>,
                    vec![Rc::new(input) as Rc<dyn Any>],
                    false,
                )
                .expect("int2dec helper graph should run");
            let LowLevelValue::Ptr(p) = &*out.downcast::<LowLevelValue>().expect("Ptr return")
            else {
                panic!("expected a STR pointer return");
            };
            read_rpy_string(p)
        };

        // Unsigned specialisation: -1 arrives as the full u64 word.
        let unsigned = build_ll_int2dec_helper_graph("ll_int2dec", false).expect("build unsigned");
        for (input, expected) in [
            (0_i64, "0"),
            (7, "7"),
            (12345, "12345"),
            (-1, "18446744073709551615"),
        ] {
            assert_eq!(run(&unsigned, input), expected, "uint2dec({input})");
        }

        // Signed specialisation: the `val < 0` branch takes the magnitude.
        let signed =
            build_ll_int2dec_helper_graph("ll_int2dec_signed", true).expect("build signed");
        for (input, expected) in [
            (0_i64, "0"),
            (7, "7"),
            (-42, "-42"),
            (12345, "12345"),
            (-12345, "-12345"),
        ] {
            assert_eq!(run(&signed, input), expected, "int2dec({input})");
        }
    }

    #[test]
    fn llexception_carries_upstream_argument_layout() {
        // Upstream `:28-54`: `LLException(*args, error_value=...)`. The
        // local port preserves `args` and `error_value` slots so tests
        // tracking `e.error_value` (e.g. test_exceptiontransform per
        // `:30-32`) can land verbatim later.
        let exc = LLException::new(vec![Rc::new("etype".to_string()) as Rc<dyn Any>], None);
        assert_eq!(exc.args.len(), 1);
        assert!(exc.error_value.is_none());
    }

    #[test]
    fn llfatalerror_renders_args_separated_by_colons() {
        // Upstream `:56-58`: `__str__ = ': '.join([str(x) for x in
        // self.args])`.
        let err = LLFatalError(vec!["one".to_string(), "two".to_string()]);
        assert_eq!(err.to_string(), "one: two");
    }

    #[test]
    fn eval_block_switch_default_falls_through_when_no_case_matches() {
        // Upstream `llinterp.py:387-402`: the last exit's exitcase
        // `"default"` is consulted only when no non-default case
        // matches. Build a 3-exit switch: case 1, case 2, default.
        // The exitswitch value is 99 (no match) → must take default.
        use crate::flowspace::model::Constant as FlowConstant;
        let switch_var = Variable::named("s");
        switch_var.set_concretetype(Some(LowLevelType::Signed));
        let start = Block::shared(vec![switch_var.clone().into()]);
        start.borrow_mut().exitswitch = Some(switch_var.clone().into());

        let retvar = Hlvalue::Variable(Variable::named("ret"));
        if let Hlvalue::Variable(v) = &retvar {
            v.set_concretetype(Some(LowLevelType::Signed));
        }
        let graph = Rc::new(RefCell::new(FunctionGraph::with_return_var(
            "switch_default",
            start.clone(),
            retvar,
        )));
        let returnblock = graph.borrow().returnblock.clone();

        // Cases produce distinct return constants so we can tell which arm fired.
        let case1 = Hlvalue::Constant(FlowConstant::new(ConstValue::Int(1)));
        let case2 = Hlvalue::Constant(FlowConstant::new(ConstValue::Int(2)));
        let default_case = Hlvalue::Constant(FlowConstant::new(ConstValue::byte_str("default")));

        let v100 = Hlvalue::Constant(FlowConstant::new(ConstValue::Int(100)));
        let v200 = Hlvalue::Constant(FlowConstant::new(ConstValue::Int(200)));
        let v999 = Hlvalue::Constant(FlowConstant::new(ConstValue::Int(999)));

        let mut link1 = Link::new(vec![v100], Some(returnblock.clone()), Some(case1.clone()));
        link1.llexitcase = Some(case1);
        let mut link2 = Link::new(vec![v200], Some(returnblock.clone()), Some(case2.clone()));
        link2.llexitcase = Some(case2);
        // Upstream `:390`: `assert defaultexit.llexitcase is None`.
        let link_default = Link::new(vec![v999], Some(returnblock), Some(default_case));
        start.closeblock(vec![
            link1.into_ref(),
            link2.into_ref(),
            link_default.into_ref(),
        ]);

        let interp = Rc::new(LLInterpreter::new(fixture_typer(), false, None));
        let out = interp
            .eval_graph(
                graph as Rc<dyn Any>,
                vec![Rc::new(99_i64) as Rc<dyn Any>],
                false,
            )
            .expect("switch with default arm runs");
        assert_eq!(*out.downcast::<i64>().expect("Signed return"), 999);

        // Unsigned switch: `llexitcase` is `ConstValue::UInt`; the
        // switch value is the same bit pattern (`LLValue::Int`).
        // Matching 0 takes the UInt(0) arm; 99 falls through to default.
        let uswitch = Variable::named("us");
        uswitch.set_concretetype(Some(LowLevelType::Unsigned));
        let ustart = Block::shared(vec![uswitch.clone().into()]);
        ustart.borrow_mut().exitswitch = Some(uswitch.clone().into());
        let uretvar = Hlvalue::Variable(Variable::named("uret"));
        if let Hlvalue::Variable(v) = &uretvar {
            v.set_concretetype(Some(LowLevelType::Signed));
        }
        let ugraph = Rc::new(RefCell::new(FunctionGraph::with_return_var(
            "switch_uint",
            ustart.clone(),
            uretvar,
        )));
        let ureturnblock = ugraph.borrow().returnblock.clone();
        let ucase0 = Hlvalue::Constant(FlowConstant::new(ConstValue::UInt(0)));
        let ucase1 = Hlvalue::Constant(FlowConstant::new(ConstValue::UInt(1)));
        let udefault = Hlvalue::Constant(FlowConstant::new(ConstValue::byte_str("default")));
        let mut ulink0 = Link::new(
            vec![Hlvalue::Constant(FlowConstant::new(ConstValue::Int(10)))],
            Some(ureturnblock.clone()),
            Some(ucase0.clone()),
        );
        ulink0.llexitcase = Some(ucase0);
        let mut ulink1 = Link::new(
            vec![Hlvalue::Constant(FlowConstant::new(ConstValue::Int(20)))],
            Some(ureturnblock.clone()),
            Some(ucase1.clone()),
        );
        ulink1.llexitcase = Some(ucase1);
        let ulink_default = Link::new(
            vec![Hlvalue::Constant(FlowConstant::new(ConstValue::Int(999)))],
            Some(ureturnblock),
            Some(udefault),
        );
        ustart.closeblock(vec![
            ulink0.into_ref(),
            ulink1.into_ref(),
            ulink_default.into_ref(),
        ]);
        let uout0 = interp
            .eval_graph(
                ugraph.clone() as Rc<dyn Any>,
                vec![Rc::new(0_i64) as Rc<dyn Any>],
                false,
            )
            .expect("unsigned switch matches UInt(0)");
        assert_eq!(*uout0.downcast::<i64>().expect("Signed return"), 10);
        let uout_default = interp
            .eval_graph(
                ugraph as Rc<dyn Any>,
                vec![Rc::new(99_i64) as Rc<dyn Any>],
                false,
            )
            .expect("unsigned switch default arm runs");
        assert_eq!(*uout_default.downcast::<i64>().expect("Signed return"), 999);
    }

    #[test]
    fn eval_block_canraise_takes_normal_exit_when_no_exception() {
        // Upstream `llinterp.py:369-384`: a `canraise` block has its
        // normal flow on `block.exits[0]`, with exception handlers on
        // `block.exits[1:]`.  Without `LLException` propagation in the
        // local port, every `eval_operation` either succeeds or returns
        // a `TaskError` (= upstream `LLFatalError`); the no-exception
        // arm must fire.
        use crate::flowspace::model::{Constant as FlowConstant, LAST_EXCEPTION};
        let x = Variable::named("x");
        x.set_concretetype(Some(LowLevelType::Signed));
        let y = Variable::named("y");
        y.set_concretetype(Some(LowLevelType::Signed));

        let start = Block::shared(vec![x.clone().into(), y.clone().into()]);
        // A raising op must be the last operation per
        // `flowspace::model::Block::canraise()`.
        let z = Variable::named("z");
        z.set_concretetype(Some(LowLevelType::Signed));
        start.borrow_mut().operations.push(SpaceOperation::new(
            "int_add",
            vec![x.clone().into(), y.clone().into()],
            z.clone().into(),
        ));
        start.borrow_mut().exitswitch = Some(Hlvalue::Constant(FlowConstant::new(
            ConstValue::Atom(LAST_EXCEPTION.clone()),
        )));
        assert!(start.borrow().canraise());

        let retvar = Hlvalue::Variable(Variable::named("ret"));
        if let Hlvalue::Variable(v) = &retvar {
            v.set_concretetype(Some(LowLevelType::Signed));
        }
        let graph = Rc::new(RefCell::new(FunctionGraph::with_return_var(
            "canraise_no_exc",
            start.clone(),
            retvar,
        )));
        let returnblock = graph.borrow().returnblock.clone();

        // exits[0] = normal flow, exits[1] = exception handler.
        let normal_link = Link::new(vec![z.clone().into()], Some(returnblock.clone()), None);
        let raised_const = Hlvalue::Constant(FlowConstant::new(ConstValue::Int(-1)));
        let exc_link = Link::new(
            vec![raised_const],
            Some(returnblock),
            Some(Hlvalue::Constant(FlowConstant::new(ConstValue::byte_str(
                "BaseException",
            )))),
        );
        start.closeblock(vec![normal_link.into_ref(), exc_link.into_ref()]);

        let interp = Rc::new(LLInterpreter::new(fixture_typer(), false, None));
        let out = interp
            .eval_graph(
                graph as Rc<dyn Any>,
                vec![
                    Rc::new(40_i64) as Rc<dyn Any>,
                    Rc::new(2_i64) as Rc<dyn Any>,
                ],
                false,
            )
            .expect("canraise block with successful op takes exits[0]");
        assert_eq!(*out.downcast::<i64>().expect("Signed return"), 42);
    }

    fn overflow_exception_pair() -> Vec<Hlvalue> {
        crate::translator::rtyper::rtyper::exception_args("OverflowError").expect("OverflowError")
    }

    fn exception_class_const(name: &str) -> Hlvalue {
        crate::translator::rtyper::rtyper::exception_args(name)
            .expect("exception class")
            .into_iter()
            .next()
            .expect("class")
    }

    fn graph_raising_overflow() -> GraphRef {
        let start = Block::shared(vec![]);
        let retvar = Hlvalue::Variable(Variable::named("ret"));
        if let Hlvalue::Variable(v) = &retvar {
            v.set_concretetype(Some(LowLevelType::Signed));
        }
        let graph = Rc::new(RefCell::new(FunctionGraph::with_return_var(
            "raise_overflow",
            start.clone(),
            retvar,
        )));
        let exceptblock = graph.borrow().exceptblock.clone();
        start.closeblock(vec![
            Link::new(overflow_exception_pair(), Some(exceptblock), None).into_ref(),
        ]);
        graph
    }

    fn signed_nullary_funcptr(graph: &GraphRef) -> _ptr {
        functionptr_for_graph_with_type(
            graph,
            FuncType {
                args: vec![],
                result: LowLevelType::Signed,
                _id: Default::default(),
            },
        )
    }

    fn canraise_direct_call_graph(
        name: &str,
        callee: &GraphRef,
        handler_exc: &str,
        normal_ret: i64,
        handler_ret: i64,
    ) -> GraphRef {
        let fptr_c = Hlvalue::Constant(Constant::new(ConstValue::LLPtr(Box::new(
            signed_nullary_funcptr(callee),
        ))));
        let call_result = Variable::named("call_result");
        call_result.set_concretetype(Some(LowLevelType::Signed));
        let start = Block::shared(vec![]);
        start.borrow_mut().operations.push(SpaceOperation::new(
            "direct_call",
            vec![fptr_c],
            call_result.into(),
        ));
        start.borrow_mut().exitswitch = Some(Hlvalue::Constant(Constant::new(ConstValue::Atom(
            LAST_EXCEPTION.clone(),
        ))));
        let retvar = Hlvalue::Variable(Variable::named("ret"));
        if let Hlvalue::Variable(v) = &retvar {
            v.set_concretetype(Some(LowLevelType::Signed));
        }
        let graph = Rc::new(RefCell::new(FunctionGraph::with_return_var(
            name,
            start.clone(),
            retvar,
        )));
        let returnblock = graph.borrow().returnblock.clone();
        let normal = Link::new(
            vec![Hlvalue::Constant(Constant::new(ConstValue::Int(
                normal_ret,
            )))],
            Some(returnblock.clone()),
            None,
        );
        let handler_cls = exception_class_const(handler_exc);
        let mut handler = Link::new(
            vec![Hlvalue::Constant(Constant::new(ConstValue::Int(
                handler_ret,
            )))],
            Some(returnblock),
            Some(handler_cls.clone()),
        );
        handler.llexitcase = Some(handler_cls);
        start.closeblock(vec![normal.into_ref(), handler.into_ref()]);
        assert!(start.borrow().canraise());
        graph
    }

    /// `test_lltype.py test_direct_arrayitems` and `test_direct_fieldptr`
    /// through the operations.
    #[test]
    fn direct_pointers_read_and_write_through_their_parent() {
        let mut frame = dummy_frame();
        let mut op = |opname: &str, vals: &[LLValue]| {
            let result = frame.getoperationhandler(opname, vals, None);
            result.map_err(|e| format!("{e:?}"))
        };
        let int = |result: Result<LLValue, String>| result.unwrap().as_i64("test").unwrap();
        let a = LowLevelType::Array(Box::new(Array::gc(LowLevelType::Signed)));
        let a = malloc(a, Some(5), MallocFlavor::Gc, true).unwrap();
        let a = LLValue::Ptr(Box::new(a));
        for i in 0..5 {
            op(
                "setarrayitem",
                &[a.clone(), LLValue::Int(i), LLValue::Int(i * 10)],
            )
            .unwrap();
        }
        let b0 = op("direct_arrayitems", std::slice::from_ref(&a)).unwrap();
        let b1 = op("direct_ptradd", &[b0.clone(), LLValue::Int(1)]).unwrap();
        let b2 = op("direct_ptradd", &[b1.clone(), LLValue::Int(1)]).unwrap();
        let b3 = op("direct_ptradd", &[b0.clone(), LLValue::Int(3)]).unwrap();
        for (p, i, value) in [
            (&b0, 0, 0),
            (&b0, 4, 40),
            (&b1, 1, 20),
            (&b2, 0, 20),
            (&b3, -2, 10),
            (&b3, 1, 40),
            (&b2, -2, 0),
            (&b1, 3, 40),
        ] {
            assert_eq!(
                int(op("getarrayitem", &[p.clone(), LLValue::Int(i)])),
                value
            );
        }
        op(
            "setarrayitem",
            &[b3.clone(), LLValue::Int(-1), LLValue::Int(23)],
        )
        .unwrap();
        assert_eq!(int(op("getarrayitem", &[a.clone(), LLValue::Int(2)])), 23);
        for (p, i) in [(&b0, -1), (&b3, 2), (&b1, 4), (&a, -1)] {
            let error = op("getarrayitem", &[p.clone(), LLValue::Int(i)]).unwrap_err();
            assert!(error.contains("array index out of bounds"), "{error}");
        }

        let s = Struct::gc(
            "S",
            vec![
                ("x".into(), LowLevelType::Signed),
                ("y".into(), LowLevelType::Signed),
            ],
        );
        let s = LowLevelType::Struct(Box::new(s));
        let s = LLValue::Ptr(Box::new(malloc(s, None, MallocFlavor::Gc, true).unwrap()));
        let y = LLValue::Str("y".into());
        let p = op("direct_fieldptr", &[s.clone(), y.clone()]).unwrap();
        op(
            "setarrayitem",
            &[p.clone(), LLValue::Int(0), LLValue::Int(34)],
        )
        .unwrap();
        assert_eq!(int(op("getfield", &[s.clone(), y])), 34);
        assert!(op("getarrayitem", &[p.clone(), LLValue::Int(1)]).is_err());

        let LLValue::Ptr(p) = p else { unreachable!() };
        let null = LLValue::Ptr(Box::new(p._TYPE._defl()));
        let error = op("direct_ptradd", &[null, LLValue::Int(1)]).unwrap_err();
        assert!(error.contains("direct_ptradd on null pointer"), "{error}");

        // `is_valid_int` takes every integer class.
        use crate::translator::rtyper::lltypesystem::opimpl::raising_op_impl;
        let ptradd = raising_op_impl("direct_ptradd").unwrap();
        let LLValue::Ptr(b0) = b0 else { unreachable!() };
        let b0 = ConstValue::LLPtr(b0);
        for index in [
            ConstValue::UInt(1),
            ConstValue::Long(1.into()),
            ConstValue::Bool(true),
            ConstValue::rint(number_class_of(&rffi::UCHAR), 1),
        ] {
            let ConstValue::LLPtr(b1) = ptradd(&[b0.clone(), index]).unwrap() else {
                panic!("direct_ptradd gives a pointer");
            };
            assert_eq!(b1.getitem(0), Ok(LowLevelValue::Signed(10)));
        }
        let error = ptradd(&[b0, ConstValue::UInt(u64::MAX)]).unwrap_err();
        assert!(error.message.contains("is_valid_int(index)"), "{error:?}");
        let error = ptradd(&[ConstValue::Int(1), ConstValue::Int(1)]).unwrap_err();
        assert_eq!(
            error.message,
            "TypeError: arg must be a pointer, got <Signed> instead"
        );
    }

    /// `_ptr._expose` (`lltype.py`): a raw container inlined in a gc one is an
    /// `_interior_ptr`, which `getsubstruct` and `getarraysubstruct` hand out.
    #[test]
    fn substruct_operations_keep_an_interior_pointer() {
        use crate::translator::rtyper::lltypesystem::lltype::FixedSizeArray;
        use crate::translator::rtyper::lltypesystem::rstr;
        let mut frame = dummy_frame();
        let mut op = |opname: &str, vals: &[LLValue]| {
            let result = frame.getoperationhandler(opname, vals, None);
            result.map_err(|e| format!("{e:?}"))
        };
        let name = |s: &str| LLValue::Str(s.into());
        let inner = Struct::new("inner", vec![("x".into(), LowLevelType::Signed)]);
        let inner = LowLevelType::Struct(Box::new(inner));
        let pair = FixedSizeArray::new(inner.clone(), 2);
        let pair = LowLevelType::FixedSizeArray(Box::new(pair));
        let new = |t: LowLevelType, n: Option<usize>, flavor: MallocFlavor| {
            LLValue::Ptr(Box::new(malloc(t, n, flavor, true).unwrap()))
        };

        let array = LowLevelType::Array(Box::new(Array::gc(inner.clone())));
        let array = new(array, Some(2), MallocFlavor::Gc);
        let item = op("getarraysubstruct", &[array.clone(), LLValue::Int(1)]).unwrap();
        assert!(matches!(item, LLValue::InteriorPtr(_)), "{item:?}");
        // The interior pointer holds its parent.
        drop(array);
        // `typeOf` of `setfield` refuses it, and `checkptr` of `getfield`.
        let refused = op("setfield", &[item.clone(), name("x"), LLValue::Int(7)]).unwrap_err();
        assert!(
            refused.contains("typeOf('_interior_ptr' object)"),
            "{refused}"
        );
        assert!(op("getfield", &[item.clone(), name("x")]).is_err());
        let LLValue::InteriorPtr(item) = item else {
            unreachable!()
        };
        item.setattr("x", LowLevelValue::Signed(7)).unwrap();
        assert_eq!(item.getattr("x"), Ok(LowLevelValue::Signed(7)));

        // `chars` of a string: `checkptr` of `getarraysize` refuses it, and
        // `getinteriorarraysize` takes the string.
        let text = new(rstr::STR.clone(), Some(3), MallocFlavor::Gc);
        let chars = op("getsubstruct", &[text.clone(), name("chars")]).unwrap();
        assert!(matches!(chars, LLValue::InteriorPtr(_)), "{chars:?}");
        assert!(op("getarraysize", &[chars]).is_err());
        assert_eq!(
            op("getinteriorarraysize", &[text, name("chars")]),
            Ok(LLValue::Int(3))
        );

        // `array[index]` of a scalar is the scalar.
        let ints = LowLevelType::Array(Box::new(Array::gc(LowLevelType::Signed)));
        let ints = new(ints, Some(2), MallocFlavor::Gc);
        op(
            "setarrayitem",
            &[ints.clone(), LLValue::Int(1), LLValue::Int(5)],
        )
        .unwrap();
        assert_eq!(
            op("getarraysubstruct", &[ints, LLValue::Int(1)]),
            Ok(LLValue::Int(5))
        );

        // A `FixedSizeArray` is a `Struct` with the fields `item0`, `item1`, ...
        let raw = new(pair.clone(), None, MallocFlavor::Raw);
        let second = op("getsubstruct", &[raw.clone(), name("item1")]).unwrap();
        assert!(matches!(second, LLValue::Ptr(_)), "{second:?}");
        assert!(op("getsubstruct", &[raw.clone(), name("item2")]).is_err());
        let gc = Struct::gc("holder", vec![("pair".into(), pair)]);
        let gc = new(LowLevelType::Struct(Box::new(gc)), None, MallocFlavor::Gc);
        for (obj, path) in [
            (&raw, vec![name("item1")]),
            (&gc, vec![name("pair"), name("item1")]),
        ] {
            let field: Vec<LLValue> = std::iter::once(obj.clone())
                .chain(path)
                .chain([name("x")])
                .collect();
            let mut store = field.clone();
            store.push(LLValue::Int(9));
            op("setinteriorfield", &store).unwrap();
            assert_eq!(op("getinteriorfield", &field), Ok(LLValue::Int(9)));
        }
        assert_eq!(op("getfield", &[second, name("x")]), Ok(LLValue::Int(9)));

        // `direct_fieldptr` too.
        let words = FixedSizeArray::new(LowLevelType::Signed, 2);
        let words = LowLevelType::FixedSizeArray(Box::new(words));
        let words = new(words, None, MallocFlavor::Raw);
        let item1 = op("direct_fieldptr", &[words.clone(), name("item1")]).unwrap();
        op("setarrayitem", &[item1, LLValue::Int(0), LLValue::Int(4)]).unwrap();
        assert_eq!(op("getfield", &[words, name("item1")]), Ok(LLValue::Int(4)));
    }

    #[test]
    fn eval_graph_catches_exception_raised_by_a_direct_call_callee() {
        // `LLFrame.perform_call` → subframe `eval`; the callee exceptblock
        // raises `LLException`, and the caller's `eval_block` dispatches
        // it onto the OverflowError handler.
        let callee = graph_raising_overflow();
        let caller = canraise_direct_call_graph("catch_ovf", &callee, "OverflowError", 0, 1);
        let interp = Rc::new(LLInterpreter::new(fixture_typer(), false, None));
        let out = interp
            .eval_graph(caller as Rc<dyn Any>, Vec::new(), false)
            .expect("caller catches OverflowError from direct_call");
        assert_eq!(*out.downcast::<i64>().expect("Signed return"), 1);
        assert!(interp.frame_stack.borrow().is_empty());
    }

    #[test]
    fn eval_graph_propagates_unhandled_exception_through_two_frames() {
        // Middle's only handler is KeyError; OverflowError re-raises
        // (`LLFrame.eval_block` `else: raise e`) and the top frame's
        // OverflowError handler catches it.
        let callee = graph_raising_overflow();
        let middle = canraise_direct_call_graph("middle_keyerror", &callee, "KeyError", 0, 99);
        let top = canraise_direct_call_graph("top_ovf", &middle, "OverflowError", 0, 7);
        let interp = Rc::new(LLInterpreter::new(fixture_typer(), false, None));
        let out = interp
            .eval_graph(top as Rc<dyn Any>, Vec::new(), false)
            .expect("top catches OverflowError through the middle frame");
        assert_eq!(*out.downcast::<i64>().expect("Signed return"), 7);
        assert!(interp.frame_stack.borrow().is_empty());
    }

    fn graph_unhandled_direct_call_to_overflow() -> GraphRef {
        let callee = graph_raising_overflow();
        let fptr_c = Hlvalue::Constant(Constant::new(ConstValue::LLPtr(Box::new(
            signed_nullary_funcptr(&callee),
        ))));
        let call_result = Variable::named("call_result");
        call_result.set_concretetype(Some(LowLevelType::Signed));
        let start = Block::shared(vec![]);
        start.borrow_mut().operations.push(SpaceOperation::new(
            "direct_call",
            vec![fptr_c],
            call_result.clone().into(),
        ));
        let retvar = Hlvalue::Variable(Variable::named("ret"));
        if let Hlvalue::Variable(v) = &retvar {
            v.set_concretetype(Some(LowLevelType::Signed));
        }
        let graph = Rc::new(RefCell::new(FunctionGraph::with_return_var(
            "unhandled_raise",
            start.clone(),
            retvar,
        )));
        let returnblock = graph.borrow().returnblock.clone();
        start.closeblock(vec![
            Link::new(vec![call_result.into()], Some(returnblock), None).into_ref(),
        ]);
        graph
    }

    fn exception_etype_evalue(name: &str) -> (LLValue, LLValue) {
        match crate::translator::rtyper::rtyper::exception_args(name)
            .expect(name)
            .as_slice()
        {
            [Hlvalue::Constant(cls), Hlvalue::Constant(inst)] => {
                (const_to_llvalue(cls), const_to_llvalue(inst))
            }
            other => panic!("{name} did not yield class/instance: {other:?}"),
        }
    }

    #[test]
    fn eval_graph_reports_exception_escaping_the_entry_graph() {
        let graph = graph_unhandled_direct_call_to_overflow();
        let (expected_etype, expected_evalue) = exception_etype_evalue("OverflowError");
        let interp = Rc::new(LLInterpreter::new(fixture_typer(), false, None));
        match interp
            .eval_graph(graph as Rc<dyn Any>, Vec::new(), false)
            .expect_err("exception escaping the entry graph")
        {
            FrameError::LLException { etype, evalue } => {
                assert_eq!(etype, expected_etype);
                assert_eq!(evalue, expected_evalue);
            }
            other => panic!("expected FrameError::LLException, got {other:?}"),
        }
        assert!(interp.frame_stack.borrow().is_empty());
    }

    #[test]
    fn eval_graph_caught_exception_does_not_cycle_interpreter() {
        // Callee raises OverflowError; the caller catches it and
        // returns. `eval_graph` does not call `print_traceback`, so
        // `traceback_frames` still holds the raising frame. The frame's
        // back-reference is `Weak`, so dropping the interpreter `Rc`
        // frees it.
        let callee = graph_raising_overflow();
        let caller = canraise_direct_call_graph("catch_ovf", &callee, "OverflowError", 0, 1);
        let interp = Rc::new(LLInterpreter::new(fixture_typer(), false, None));
        let weak = Rc::downgrade(&interp);
        interp
            .eval_graph(caller as Rc<dyn Any>, Vec::new(), false)
            .expect("caller catches OverflowError from direct_call");
        drop(interp);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn print_traceback_reverses_frames_and_marks_the_raising_op() {
        // Bypass `eval_graph` so `traceback_frames` is not cleared;
        // `LLFrame.eval` still appends (innermost first). Reverse order
        // puts the outer graph first.
        let graph = graph_unhandled_direct_call_to_overflow();
        let interp = Rc::new(LLInterpreter::new(fixture_typer(), false, None));
        let prior = CURRENT_INTERPRETER.with(|cell| {
            let old = cell.borrow().clone();
            *cell.borrow_mut() = Rc::downgrade(&interp);
            old
        });
        let frame = Rc::new(RefCell::new(LLFrame::new(
            graph,
            Vec::new(),
            interp.clone(),
        )));
        frame
            .borrow_mut()
            .eval(&interp, frame.clone())
            .expect_err("exception escaping nested eval");
        CURRENT_INTERPRETER.with(|cell| {
            *cell.borrow_mut() = prior;
        });
        assert_eq!(interp.traceback_frames.borrow().len(), 2);
        let lines = interp.print_traceback();
        assert!(
            lines
                .first()
                .is_some_and(|line| line.starts_with("unhandled_raise()")),
            "{lines:?}"
        );
        assert_eq!(
            lines.iter().filter(|line| line.starts_with("E  ")).count(),
            1,
            "{lines:?}"
        );
        assert!(interp.traceback_frames.borrow().is_empty());
    }

    #[test]
    fn eval_operation_rejects_an_exception_the_op_cannot_raise() {
        let frame = dummy_frame();
        let (zdiv_etype, _) = exception_etype_evalue("ZeroDivisionError");
        let (ovf_etype, _) = exception_etype_evalue("OverflowError");
        let err = frame
            .check_operation_canraise("int_add_ovf", &zdiv_etype)
            .expect_err("int_add_ovf cannot raise ZeroDivisionError");
        assert!(
            err.message.contains("is not expected to raise"),
            "{}",
            err.message
        );
        frame
            .check_operation_canraise("int_add_ovf", &ovf_etype)
            .expect("int_add_ovf may raise OverflowError");
        frame
            .check_operation_canraise("direct_call", &zdiv_etype)
            .expect("direct_call canraise includes Exception");
    }

    fn vtable_with_exception_name(name: &str) -> LLValue {
        use crate::translator::rtyper::lltypesystem::lltype::{
            MallocFlavor, Struct, malloc, typeOf,
        };
        use crate::translator::rtyper::lltypesystem::rstr::llstr;

        let name_str = llstr(name.as_bytes()).expect("llstr");
        let name_ty = LowLevelType::Ptr(Box::new(typeOf(&name_str)));
        let vtable_t = Struct::new("object_vtable", vec![("name".into(), name_ty)]);
        let mut vtable = malloc(
            LowLevelType::Struct(Box::new(vtable_t)),
            None,
            MallocFlavor::Raw,
            true,
        )
        .expect("malloc vtable");
        vtable
            .setattr("name", LowLevelValue::Ptr(Box::new(name_str)))
            .expect("setattr name");
        LLValue::Ptr(Box::new(vtable))
    }

    fn vtable_with_subclassrange(name: &str, min: i64, max: i64, super_vt: Option<&_ptr>) -> _ptr {
        use crate::translator::rtyper::lltypesystem::lltype::{
            MallocFlavor, Struct, malloc, typeOf,
        };
        use crate::translator::rtyper::lltypesystem::rstr::llstr;

        let name_str = llstr(name.as_bytes()).expect("llstr");
        let name_ty = LowLevelType::Ptr(Box::new(typeOf(&name_str)));
        let mut fields = vec![
            ("subclassrange_min".into(), LowLevelType::Signed),
            ("subclassrange_max".into(), LowLevelType::Signed),
            ("name".into(), name_ty),
        ];
        if let Some(s) = super_vt {
            fields.push(("super".into(), LowLevelType::Ptr(Box::new(typeOf(s)))));
        }
        let vtable_t = Struct::new("object_vtable", fields);
        let mut vtable = malloc(
            LowLevelType::Struct(Box::new(vtable_t)),
            None,
            MallocFlavor::Raw,
            true,
        )
        .expect("malloc vtable");
        vtable
            .setattr("subclassrange_min", LowLevelValue::Signed(min))
            .expect("set subclassrange_min");
        vtable
            .setattr("subclassrange_max", LowLevelValue::Signed(max))
            .expect("set subclassrange_max");
        vtable
            .setattr("name", LowLevelValue::Ptr(Box::new(name_str)))
            .expect("setattr name");
        if let Some(s) = super_vt {
            vtable
                .setattr("super", LowLevelValue::Ptr(Box::new(s.clone())))
                .expect("setattr super");
        }
        vtable
    }

    #[test]
    fn find_exception_resolves_vtable_name_chars_to_host_class() {
        let etype = vtable_with_exception_name("ValueError");
        let cls = find_exception(&etype).expect("ValueError");
        let expected = HOST_ENV
            .lookup_builtin("ValueError")
            .expect("HOST_ENV ValueError");
        assert_eq!(cls, expected);
    }

    #[test]
    fn find_exception_rejects_unknown_vtable_name() {
        let etype = vtable_with_exception_name("NoSuchError");
        let err = find_exception(&etype).expect_err("unknown vtable name");
        assert!(
            err.message.contains(
                "couldn't match exception, maybe it has RPython attributes like OSError?"
            ),
            "{}",
            err.message
        );
    }

    #[test]
    fn enumerate_exceptions_top_down_walks_the_exceptions_module() {
        let classes = enumerate_exceptions_top_down();
        let names: Vec<&str> = classes.iter().map(|c| c.simple_name()).collect();
        assert!(
            names.contains(&"MemoryError"),
            "MemoryError missing: {names:?}"
        );
        assert!(
            names.contains(&"ArithmeticError"),
            "ArithmeticError missing: {names:?}"
        );
        assert!(
            !names.contains(&"StackOverflow"),
            "StackOverflow must stay off the exceptions module"
        );
        for (i, cls) in classes.iter().enumerate() {
            for base in cls.class_bases().unwrap_or(&[]) {
                let base_pos = classes.iter().position(|c| c == base).unwrap_or_else(|| {
                    panic!("{} missing base {}", cls.simple_name(), base.simple_name())
                });
                assert!(
                    base_pos < i,
                    "{} appears before its base {}",
                    cls.simple_name(),
                    base.simple_name()
                );
            }
        }
    }

    #[test]
    fn exception_link_matches_a_superclass_handler() {
        // `exceptiondata.fn_exception_match` / `rclass.py ll_issubclass`:
        // a superclass handler catches a subclass.
        let frame = dummy_frame();
        let zdiv = HOST_ENV
            .lookup_exception_class("ZeroDivisionError")
            .expect("ZeroDivisionError");
        let exception = HOST_ENV
            .lookup_exception_class("Exception")
            .expect("Exception");
        let type_error = HOST_ENV
            .lookup_exception_class("TypeError")
            .expect("TypeError");

        let etype = LLValue::Const(ConstValue::HostObject(zdiv));
        let super_case = Hlvalue::Constant(Constant::new(ConstValue::HostObject(exception)));
        let unrelated = Hlvalue::Constant(Constant::new(ConstValue::HostObject(type_error)));

        assert!(
            frame
                .exception_link_matches(Some(&super_case), &etype)
                .unwrap()
        );
        assert!(
            !frame
                .exception_link_matches(Some(&unrelated), &etype)
                .unwrap()
        );
    }

    #[test]
    fn exception_link_matches_vtable_pointers_via_ll_issubclass() {
        // `rclass.ll_issubclass`: child etype matches a parent exitcase;
        // parent etype does not match a child exitcase.
        let frame = dummy_frame();
        let parent = vtable_with_subclassrange("Exception", 0, 10, None);
        let child = vtable_with_subclassrange("ValueError", 1, 5, Some(&parent));
        let etype_child = LLValue::Ptr(Box::new(child.clone()));
        let etype_parent = LLValue::Ptr(Box::new(parent.clone()));
        let parent_case =
            Hlvalue::Constant(Constant::new(ConstValue::LLPtr(Box::new(parent.clone()))));
        let child_case =
            Hlvalue::Constant(Constant::new(ConstValue::LLPtr(Box::new(child.clone()))));
        assert!(
            frame
                .exception_link_matches(Some(&parent_case), &etype_child)
                .unwrap()
        );
        assert!(
            !frame
                .exception_link_matches(Some(&child_case), &etype_parent)
                .unwrap()
        );
    }

    #[test]
    fn exception_link_matches_rejects_mixed_representations() {
        let frame = dummy_frame();
        let parent = vtable_with_subclassrange("Exception", 0, 10, None);
        let etype_vtable = LLValue::Ptr(Box::new(parent.clone()));
        let host_exception = HOST_ENV
            .lookup_exception_class("Exception")
            .expect("Exception");
        let host_case = Hlvalue::Constant(Constant::new(ConstValue::HostObject(
            host_exception.clone(),
        )));
        let vtable_case =
            Hlvalue::Constant(Constant::new(ConstValue::LLPtr(Box::new(parent.clone()))));
        let etype_host = LLValue::Const(ConstValue::HostObject(host_exception));
        let mixed_msg = "LLFrame.eval_block: raised etype and link.llexitcase have different representations (low-level vtable vs host class)";

        match frame
            .exception_link_matches(Some(&host_case), &etype_vtable)
            .expect_err("vtable etype vs host llexitcase")
        {
            FrameError::Task(e) => assert_eq!(e.message, mixed_msg),
            other => panic!("expected FrameError::Task, got {other:?}"),
        }
        match frame
            .exception_link_matches(Some(&vtable_case), &etype_host)
            .expect_err("host etype vs vtable llexitcase")
        {
            FrameError::Task(e) => assert_eq!(e.message, mixed_msg),
            other => panic!("expected FrameError::Task, got {other:?}"),
        }
    }

    fn pending_exception_name(frame: &LLFrame) -> Option<String> {
        match &frame.pending_exception {
            Some((etype, _)) => find_exception(etype)
                .ok()
                .map(|cls| cls.simple_name().to_owned()),
            None => None,
        }
    }

    fn assert_pending_overflowerror_ptrs(frame: &LLFrame) {
        match &frame.pending_exception {
            Some((LLValue::Ptr(_), LLValue::Ptr(_))) => {}
            other => panic!("expected Ptr/Ptr pending_exception, got {other:?}"),
        }
        assert_eq!(
            pending_exception_name(frame).as_deref(),
            Some("OverflowError")
        );
    }

    #[test]
    fn ovf_and_malloc_varsize_operations_raise_ll_exceptions() {
        // `LLFrame.op_int_add_ovf`: ovfcheck(x + y); OverflowError becomes
        // pending_exception via `make_llexception`. Keep the annotator
        // alive: `RPythonTyper` holds only a Weak to it.
        let (ann, rtyper) = initialized_rtyper();
        rtyper.finish_exceptiondata().expect("finish_exceptiondata");
        crate::translator::rtyper::normalizecalls::assign_inheritance_ids(&ann);
        let interp = Rc::new(LLInterpreter::new(rtyper, false, None));
        let prior = CURRENT_INTERPRETER.with(|cell| {
            let old = cell.borrow().clone();
            *cell.borrow_mut() = Rc::downgrade(&interp);
            old
        });

        let mut frame = LLFrame::new(
            Rc::new(RefCell::new(FunctionGraph::new(
                "op_frame",
                Block::shared(vec![]),
            ))),
            Vec::new(),
            interp.clone(),
        );
        let sum = frame
            .getoperationhandler("int_add_ovf", &[LLValue::Int(40), LLValue::Int(2)], None)
            .expect("int_add_ovf sum");
        assert_eq!(sum, LLValue::Int(42));
        assert!(frame.pending_exception.is_none());

        let overflowed = frame
            .getoperationhandler(
                "int_add_ovf",
                &[LLValue::Int(i64::MAX), LLValue::Int(1)],
                None,
            )
            .expect("int_add_ovf overflow returns default_error_value");
        assert_eq!(overflowed, LLValue::Int(0));
        assert_pending_overflowerror_ptrs(&frame);

        frame.pending_exception = None;
        let nonneg = frame
            .getoperationhandler(
                "int_add_nonneg_ovf",
                &[LLValue::Int(3), LLValue::Int(4)],
                None,
            )
            .expect("int_add_nonneg_ovf sum");
        assert_eq!(nonneg, LLValue::Int(7));
        assert!(frame.pending_exception.is_none());

        let sub = frame
            .getoperationhandler(
                "int_sub_ovf",
                &[LLValue::Int(i64::MIN), LLValue::Int(1)],
                None,
            )
            .expect("int_sub_ovf overflow");
        assert_eq!(sub, LLValue::Int(0));
        assert_pending_overflowerror_ptrs(&frame);

        frame.pending_exception = None;
        let mul = frame
            .getoperationhandler(
                "int_mul_ovf",
                &[LLValue::Int(i64::MAX), LLValue::Int(2)],
                None,
            )
            .expect("int_mul_ovf overflow");
        assert_eq!(mul, LLValue::Int(0));
        assert_pending_overflowerror_ptrs(&frame);

        // `LLFrame.op_malloc_varsize`: `except MemoryError:
        // self.make_llexception()`.
        frame.pending_exception = None;
        let array = LowLevelType::Array(Box::new(
            crate::translator::rtyper::lltypesystem::lltype::Array::gc(LowLevelType::Char),
        ));
        let Ok(Hlvalue::Constant(flags)) = crate::translator::rtyper::rmodel::gc_flavor_const()
        else {
            panic!("the flags of a gc malloc");
        };
        frame
            .getoperationhandler(
                "malloc_varsize",
                &[
                    LLValue::Const(ConstValue::LowLevelType(Box::new(array))),
                    LLValue::Const(flags.value),
                    LLValue::Int((1 << 30) + 1),
                ],
                None,
            )
            .expect("malloc_varsize raises MemoryError");
        assert_eq!(
            pending_exception_name(&frame).as_deref(),
            Some("MemoryError")
        );

        CURRENT_INTERPRETER.with(|cell| {
            *cell.borrow_mut() = prior;
        });
    }

    #[test]
    fn make_llexception_uses_frame_llinterpreter_without_current_interpreter() {
        // `LLFrame.make_llexception` reads `self.llinterpreter`
        // (`typer = self.llinterpreter.typer`). CURRENT_INTERPRETER stays
        // empty for the calling code.
        assert!(LLInterpreter::current_interpreter().is_none());
        let (ann, rtyper) = initialized_rtyper();
        rtyper.finish_exceptiondata().expect("finish_exceptiondata");
        crate::translator::rtyper::normalizecalls::assign_inheritance_ids(&ann);
        let interp = Rc::new(LLInterpreter::new(rtyper, false, None));
        let graph = Rc::new(RefCell::new(FunctionGraph::new(
            "op_frame",
            Block::shared(vec![]),
        )));
        let mut frame = LLFrame::new(graph.clone(), Vec::new(), interp.clone());
        let overflowed = frame
            .getoperationhandler(
                "int_add_ovf",
                &[LLValue::Int(i64::MAX), LLValue::Int(1)],
                None,
            )
            .expect("int_add_ovf overflow uses frame.llinterpreter");
        assert_eq!(overflowed, LLValue::Int(0));
        assert_pending_overflowerror_ptrs(&frame);
        assert!(LLInterpreter::current_interpreter().is_none());
        let child = frame.newsubframe(graph, Vec::new());
        assert!(Rc::ptr_eq(&frame.llinterpreter(), &child.llinterpreter()));
        assert!(Rc::ptr_eq(&frame.llinterpreter(), &interp));
    }

    fn malloc_resized_signed_list(list_lltype: &LowLevelType, items: &[i64]) -> _ptr {
        let LowLevelType::Ptr(ptr) = list_lltype else {
            panic!("ListRepr lltype is Ptr");
        };
        let PtrTarget::Struct(body) = &ptr.TO else {
            panic!("ListRepr Ptr target is Struct");
        };
        let items_t = body._flds.get("items").expect("items field").clone();
        let LowLevelType::Ptr(items_ptr) = &items_t else {
            panic!("items field is Ptr");
        };
        let PtrTarget::Array(arr_t) = &items_ptr.TO else {
            panic!("items TO is Array");
        };
        let mut header = malloc(
            LowLevelType::Struct(Box::new(body.clone())),
            None,
            MallocFlavor::Gc,
            true,
        )
        .expect("list header");
        let mut arr = malloc(
            LowLevelType::Array(Box::new(arr_t.clone())),
            Some(items.len()),
            MallocFlavor::Gc,
            true,
        )
        .expect("list items");
        for (i, v) in items.iter().enumerate() {
            arr.setitem(i as i64, LowLevelValue::Signed(*v))
                .expect("setitem");
        }
        header
            .setattr("length", LowLevelValue::Signed(items.len() as i64))
            .expect("length");
        header
            .setattr("items", LowLevelValue::Ptr(Box::new(arr)))
            .expect("items field");
        header
    }

    fn list_signed_contents(list: &_ptr) -> Vec<i64> {
        let length = match list.getattr("length").expect("length") {
            LowLevelValue::Signed(n) => n as usize,
            other => panic!("length is Signed, got {other:?}"),
        };
        let items = match list.getattr("items").expect("items") {
            LowLevelValue::Ptr(p) => p,
            other => panic!("items is Ptr, got {other:?}"),
        };
        (0..length)
            .map(|i| match items.getitem(i as i64).expect("getitem") {
                LowLevelValue::Signed(n) => n,
                other => panic!("item is Signed, got {other:?}"),
            })
            .collect()
    }

    #[test]
    fn ll_extend_runs_in_llinterp() {
        // Mint `ll_extend` the way `rlist` tests mint `rtype_method("append")`,
        // then `eval_funcptr` two small Signed lists.
        use std::sync::Arc;

        use crate::annotator::listdef::ListDef;
        use crate::annotator::model::{SomeInteger, SomeList, SomeValue};
        use crate::translator::rtyper::rint::IntegerRepr;
        use crate::translator::rtyper::rlist::ListRepr;

        let (ann, rtyper) = initialized_rtyper();
        let r_int: Arc<dyn Repr> = Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int_")));
        let list_repr: Arc<ListRepr> =
            Arc::new(ListRepr::new(&rtyper, r_int).expect("ListRepr::new"));
        let list_lltype = list_repr.lowleveltype().clone();
        let llops = empty_llops(&rtyper);
        let v_l1 = typed_var(list_lltype.clone());
        let v_l2 = typed_var(list_lltype.clone());
        let v_result = typed_var(LowLevelType::Void);
        let hop = operation(
            &rtyper,
            &llops,
            "simple_call",
            vec![Hlvalue::Variable(v_l1), Hlvalue::Variable(v_l2)],
            Hlvalue::Variable(v_result),
        );
        hop.args_s.borrow_mut().extend([
            SomeValue::List(SomeList::new(ListDef::new(
                None,
                SomeValue::Integer(SomeInteger::new(false, false)),
                true,
                true,
            ))),
            SomeValue::List(SomeList::new(ListDef::new(
                None,
                SomeValue::Integer(SomeInteger::new(false, false)),
                true,
                true,
            ))),
        ]);
        hop.args_r.borrow_mut().extend([
            Some(list_repr.clone() as Arc<dyn Repr>),
            Some(list_repr.clone() as Arc<dyn Repr>),
        ]);

        list_repr
            .rtype_method("extend", &hop)
            .unwrap_or_else(|err| panic!("list extend: {err:?}"));
        let fptr = {
            let ops = llops.borrow();
            assert_eq!(ops.ops[0].opname, "direct_call");
            let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
                panic!("expected Constant funcptr as direct_call arg 0");
            };
            match &c.value {
                ConstValue::LLPtr(p) => (**p).clone(),
                other => panic!("expected LLPtr funcptr, got {other:?}"),
            }
        };

        let l1 = malloc_resized_signed_list(&list_lltype, &[1, 2]);
        let l2 = malloc_resized_signed_list(&list_lltype, &[3, 4]);
        eval_funcptr(
            &fptr,
            &[
                LowLevelValue::Ptr(Box::new(l1.clone())),
                LowLevelValue::Ptr(Box::new(l2)),
            ],
        )
        .expect("ll_extend eval_funcptr");
        assert_eq!(list_signed_contents(&l1), vec![1, 2, 3, 4]);
        let _keep = ann;
    }

    #[test]
    fn jit_intrinsic_funcptr_runs_its_false_body() {
        // `rlib/jit.py isconstant`: GRAPH is `return NonConstant(False)`;
        // `LLFrame.perform_call` runs `_ptr._obj.graph`.
        use crate::translator::rtyper::lltypesystem::rstr::jit_isconstant_intrinsic_funcptr;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        let c = jit_isconstant_intrinsic_funcptr(&rtyper, LowLevelType::Signed)
            .expect("jit_isconstant_intrinsic_funcptr");
        let fptr = match &c.value {
            ConstValue::LLPtr(p) => (**p).clone(),
            other => panic!("expected LLPtr funcptr, got {other:?}"),
        };
        let out = eval_funcptr(&fptr, &[LowLevelValue::Signed(0)]).expect("eval_funcptr");
        assert_eq!(out, LowLevelValue::Bool(false));
        let _keep = ann;
    }

    fn add_graph() -> GraphRef {
        let x = Variable::named("x");
        x.set_concretetype(Some(LowLevelType::Signed));
        let y = Variable::named("y");
        y.set_concretetype(Some(LowLevelType::Signed));
        let z = Variable::named("z");
        z.set_concretetype(Some(LowLevelType::Signed));
        let start = Block::shared(vec![x.clone().into(), y.clone().into()]);
        start.borrow_mut().operations.push(SpaceOperation::new(
            "int_add",
            vec![x.into(), y.into()],
            z.clone().into(),
        ));
        let retvar = Hlvalue::Variable(Variable::named("ret"));
        if let Hlvalue::Variable(v) = &retvar {
            v.set_concretetype(Some(LowLevelType::Signed));
        }
        let graph = Rc::new(RefCell::new(FunctionGraph::with_return_var(
            "add",
            start.clone(),
            retvar,
        )));
        let returnblock = graph.borrow().returnblock.clone();
        start.closeblock(vec![
            Link::new(vec![z.into()], Some(returnblock), None).into_ref(),
        ]);
        graph
    }

    fn graphless(name: &str, args: Vec<LowLevelType>, result: LowLevelType) -> _ptr {
        functionptr(
            FuncType {
                args,
                result,
                _id: Default::default(),
            },
            name,
            None,
            Some(name.to_string()),
        )
    }

    #[test]
    fn python_frexp_matches_ll_math_frexp_specials_and_normals() {
        // `ll_math.py ll_math_frexp`: non-finite / ±0 keep the input and
        // exponent 0; finite non-zero uses mantissa in [0.5, 1).
        assert_eq!(python_frexp(8.0), (0.5, 4));
        assert_eq!(python_frexp(f64::INFINITY), (f64::INFINITY, 0));
        assert_eq!(python_frexp(f64::NEG_INFINITY), (f64::NEG_INFINITY, 0));
        let (nan_m, nan_e) = python_frexp(f64::NAN);
        assert!(nan_m.is_nan());
        assert_eq!(nan_e, 0);
        let (m0, e0) = python_frexp(-0.0);
        assert_eq!(m0.to_bits(), (-0.0f64).to_bits());
        assert_eq!(e0, 0);
        let (mant, exp) = python_frexp(f64::from_bits(1));
        assert_eq!(mant, 0.5);
        assert_eq!(exp, -1073);
    }

    #[test]
    fn math_frexp_callable_returns_mantissa_exponent_tuple() {
        let fptr = graphless("math.frexp", vec![LowLevelType::Float], LowLevelType::Void);
        let LowLevelValue::Ptr(p) =
            eval_funcptr(&fptr, &[LowLevelValue::Float(8.0f64.to_bits())]).expect("math.frexp")
        else {
            panic!("math.frexp returns a tuple2 pointer");
        };
        assert_eq!(
            p.getattr("item0").expect("item0"),
            LowLevelValue::Float(0.5f64.to_bits())
        );
        assert_eq!(p.getattr("item1").expect("item1"), LowLevelValue::Signed(4));

        let LowLevelValue::Ptr(inf_p) =
            eval_funcptr(&fptr, &[LowLevelValue::Float(f64::INFINITY.to_bits())])
                .expect("math.frexp inf")
        else {
            panic!("math.frexp inf returns a tuple2 pointer");
        };
        assert_eq!(
            inf_p.getattr("item0").expect("item0"),
            LowLevelValue::Float(f64::INFINITY.to_bits())
        );
        assert_eq!(
            inf_p.getattr("item1").expect("item1"),
            LowLevelValue::Signed(0)
        );
    }

    #[test]
    fn c_frexp_callable_writes_exponent_through_intp() {
        let exp_p = malloc(
            LowLevelType::Array(Box::new(Array::new(LowLevelType::Signed))),
            Some(1),
            MallocFlavor::Raw,
            false,
        )
        .expect("INTP");
        let fptr = graphless(
            "frexp",
            vec![
                LowLevelType::Float,
                LowLevelType::Ptr(Box::new(Ptr {
                    TO: PtrTarget::Array(Array::new(LowLevelType::Signed)),
                })),
            ],
            LowLevelType::Float,
        );
        let mant = eval_funcptr(
            &fptr,
            &[
                LowLevelValue::Float(8.0f64.to_bits()),
                LowLevelValue::Ptr(Box::new(exp_p.clone())),
            ],
        )
        .expect("C frexp");
        assert_eq!(mant, LowLevelValue::Float(0.5f64.to_bits()));
        assert_eq!(
            exp_p.getitem(0).expect("exp_p[0]"),
            LowLevelValue::Signed(4)
        );
    }

    fn funcptr_for_hash_helper(llfn: LowLevelFunction) -> _ptr {
        let graph = llfn
            .graph
            .expect("hash helper carries a graph")
            .graph
            .clone();
        getfunctionptr(&graph, _getconcretetype).expect("hash helper funcptr")
    }

    #[test]
    fn ll_inst_hash_hashes_container_not_ptr_wrapper() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        let repr = InstanceRepr::new_rootinstance(&rtyper, Flavor::Gc);
        let llfn = repr
            .get_ll_hash_function(&rtyper)
            .expect("ll_inst_hash helper")
            .expect("Some");
        let fptr = funcptr_for_hash_helper(llfn);
        let p = malloc(OBJECT.clone(), None, MallocFlavor::Gc, true).expect("instance");
        let p2 = _ptr::new_with_solid(p._TYPE.clone(), p._obj0_value(), p._solid);
        assert_ne!(p._hashable_identity(), p2._hashable_identity());
        let h1 = eval_funcptr(&fptr, &[LowLevelValue::Ptr(Box::new(p.clone()))])
            .expect("ll_inst_hash p");
        let h2 = eval_funcptr(&fptr, &[LowLevelValue::Ptr(Box::new(p2))]).expect("ll_inst_hash p2");
        assert_eq!(h1, h2);
        let q = malloc(OBJECT.clone(), None, MallocFlavor::Gc, true).expect("other instance");
        let h3 = eval_funcptr(&fptr, &[LowLevelValue::Ptr(Box::new(q))]).expect("ll_inst_hash q");
        assert_ne!(h1, h3);

        let null = nullptr(OBJECT.clone()).expect("null instance");
        assert_eq!(
            eval_funcptr(&fptr, &[LowLevelValue::Ptr(Box::new(null))]).expect("null hash"),
            LowLevelValue::Signed(0)
        );
    }

    #[test]
    fn ll_addrhash_uses_forced_cast_adr_to_int() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = RPythonTyper::new(&ann);
        let llfn = address_repr()
            .get_ll_hash_function(&rtyper)
            .expect("ll_addrhash helper")
            .expect("Some");
        let fptr = funcptr_for_hash_helper(llfn);
        assert_eq!(
            eval_funcptr(&fptr, &[LowLevelValue::Address(_address::Null)]).expect("null addr hash"),
            LowLevelValue::Signed(0)
        );
        let live = malloc(
            LowLevelType::Struct(Box::new(Struct::new(
                "thing",
                vec![("x".into(), LowLevelType::Signed)],
            ))),
            None,
            MallocFlavor::Raw,
            false,
        )
        .expect("live");
        let live2 = _ptr::new_with_solid(live._TYPE.clone(), live._obj0_value(), live._solid);
        let h1 = eval_funcptr(
            &fptr,
            &[LowLevelValue::Address(llmemory::cast_ptr_to_adr(&live))],
        )
        .expect("addr hash");
        let h2 = eval_funcptr(
            &fptr,
            &[LowLevelValue::Address(llmemory::cast_ptr_to_adr(&live2))],
        )
        .expect("addr hash wrapper");
        assert_eq!(h1, h2);
    }

    #[test]
    fn ll_strhash_llinterp_takes_non_jitted_arm() {
        use crate::translator::rtyper::lltypesystem::rstr::{ll_strhash_value, llstr};
        use crate::translator::rtyper::rstr::string_repr;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = RPythonTyper::new(&ann);
        let llfn = string_repr()
            .get_ll_hash_function(&rtyper)
            .expect("ll_strhash helper")
            .expect("Some");
        let fptr = funcptr_for_hash_helper(llfn);

        let bytes = b"hello";
        let s = llstr(bytes).expect("llstr hash=0");
        assert_eq!(
            s.getattr("hash").expect("hash field"),
            LowLevelValue::Signed(0)
        );
        let expected = ll_strhash_value(bytes);
        let h = eval_funcptr(&fptr, &[LowLevelValue::Ptr(Box::new(s.clone()))])
            .expect("ll_strhash miss");
        assert_eq!(h, LowLevelValue::Signed(expected));
        assert_eq!(
            s.getattr("hash").expect("hash field after miss"),
            LowLevelValue::Signed(expected)
        );

        let mut cached = llstr(bytes).expect("llstr cached");
        cached
            .setattr("hash", LowLevelValue::Signed(12345))
            .expect("set hash");
        let h_cached = eval_funcptr(&fptr, &[LowLevelValue::Ptr(Box::new(cached.clone()))])
            .expect("ll_strhash hit");
        assert_eq!(h_cached, LowLevelValue::Signed(12345));
        assert_eq!(
            cached.getattr("hash").expect("hash field after hit"),
            LowLevelValue::Signed(12345)
        );
    }

    #[test]
    fn jit_conditional_call_value_raises_while_not_jitted() {
        let x = Variable::named("x");
        x.set_concretetype(Some(LowLevelType::Signed));
        let f = Variable::named("f");
        f.set_concretetype(Some(LowLevelType::Signed));
        let result = Variable::named("result");
        result.set_concretetype(Some(LowLevelType::Signed));

        let start = Block::shared(vec![x.clone().into(), f.clone().into()]);
        start.borrow_mut().operations.push(SpaceOperation::new(
            "jit_conditional_call_value",
            vec![x.into(), f.into()],
            result.clone().into(),
        ));
        let retvar = Hlvalue::Variable(Variable::named("ret"));
        if let Hlvalue::Variable(v) = &retvar {
            v.set_concretetype(Some(LowLevelType::Signed));
        }
        let graph = Rc::new(RefCell::new(FunctionGraph::with_return_var(
            "bare_jit_conditional_call_value",
            start.clone(),
            retvar,
        )));
        let returnblock = graph.borrow().returnblock.clone();
        start.closeblock(vec![
            Link::new(vec![result.into()], Some(returnblock), None).into_ref(),
        ]);

        let interp = Rc::new(LLInterpreter::new(fixture_typer(), false, None));
        let err = interp
            .eval_graph(
                graph as Rc<dyn Any>,
                vec![Rc::new(0_i64) as Rc<dyn Any>, Rc::new(0_i64) as Rc<dyn Any>],
                false,
            )
            .expect_err("jit_conditional_call_value is refused while not jitted")
            .into_task_error();
        assert!(
            err.message.contains("NotImplementedError"),
            "{}",
            err.message
        );
        assert!(
            err.message
                .contains("should not be called while not jitted"),
            "{}",
            err.message
        );
    }

    #[test]
    fn eval_funcptr_rejects_arity_and_type_mismatch_then_runs_matching_call() {
        let graph = add_graph();
        let arity_ft = FuncType {
            args: vec![],
            result: LowLevelType::Signed,
            _id: Default::default(),
        };
        let arity_ptr = functionptr_for_graph_with_type(&graph, arity_ft);
        let arity_err = eval_funcptr(&arity_ptr, &[]).expect_err("arity mismatch");
        let FrameError::Task(arity_err) = arity_err else {
            panic!("expected FrameError::Task, got {arity_err:?}");
        };
        assert!(
            arity_err
                .message
                .contains("graph with 2 args called with wrong func ptr type"),
            "{}",
            arity_err.message
        );

        let type_ft = FuncType {
            args: vec![LowLevelType::Float, LowLevelType::Float],
            result: LowLevelType::Signed,
            _id: Default::default(),
        };
        let type_ptr = functionptr_for_graph_with_type(&graph, type_ft);
        let type_err = eval_funcptr(
            &type_ptr,
            &[
                LowLevelValue::Float(0.0f64.to_bits()),
                LowLevelValue::Float(0.0f64.to_bits()),
            ],
        )
        .expect_err("type mismatch");
        let FrameError::Task(type_err) = type_err else {
            panic!("expected FrameError::Task, got {type_err:?}");
        };
        assert!(
            type_err.message.contains("called with wrong func ptr type"),
            "{}",
            type_err.message
        );

        let ok_ptr = getfunctionptr(&graph, _getconcretetype).expect("matching funcptr");
        let out = eval_funcptr(
            &ok_ptr,
            &[LowLevelValue::Signed(40), LowLevelValue::Signed(2)],
        )
        .expect("matching call runs");
        assert_eq!(out, LowLevelValue::Signed(42));
    }

    #[test]
    fn eval_funcptr_keeps_unsigned_result_type() {
        let x = Variable::named("x");
        x.set_concretetype(Some(LowLevelType::Unsigned));
        let start = Block::shared(vec![x.clone().into()]);
        let retvar = Hlvalue::Variable(Variable::named("ret"));
        if let Hlvalue::Variable(v) = &retvar {
            v.set_concretetype(Some(LowLevelType::Unsigned));
        }
        let graph = Rc::new(RefCell::new(FunctionGraph::with_return_var(
            "id_unsigned",
            start.clone(),
            retvar,
        )));
        let returnblock = graph.borrow().returnblock.clone();
        start.closeblock(vec![
            Link::new(vec![x.into()], Some(returnblock), None).into_ref(),
        ]);
        let ft = FuncType {
            args: vec![LowLevelType::Unsigned],
            result: LowLevelType::Unsigned,
            _id: Default::default(),
        };
        let ptr = functionptr_for_graph_with_type(&graph, ft);
        let out = eval_funcptr(&ptr, &[LowLevelValue::Unsigned(7)]).expect("unsigned identity");
        assert_eq!(out, LowLevelValue::Unsigned(7));
    }

    #[test]
    fn eval_funcptr_propagates_llexception_from_raising_graph() {
        // `LLFrame.perform_call` returns the subframe's `LLException`
        // unchanged; `eval_funcptr` does the same for a graph call.
        let graph = graph_unhandled_direct_call_to_overflow();
        let (expected_etype, _) = exception_etype_evalue("OverflowError");
        let fptr = signed_nullary_funcptr(&graph);
        match eval_funcptr(&fptr, &[]).expect_err("raising graph") {
            FrameError::LLException { etype, .. } => {
                assert_eq!(etype, expected_etype);
            }
            other => panic!("expected FrameError::LLException, got {other:?}"),
        }
    }

    #[test]
    fn eval_graph_singlefloat_roundtrips_argument() {
        // `llinterp.py` `LLInterpreter.eval_graph` keeps an `r_singlefloat`
        // argument unchanged through an identity graph. `LLValue::Float`
        // is the f64-bits carrier: `any_to_llvalue` widens f32→f64, and
        // `llvalue_to_lowlevel_of_type` narrows back to the same f32 bits.
        let x = Variable::named("x");
        x.set_concretetype(Some(LowLevelType::SingleFloat));
        let start = Block::shared(vec![x.clone().into()]);
        let retvar = Hlvalue::Variable(Variable::named("ret"));
        if let Hlvalue::Variable(v) = &retvar {
            v.set_concretetype(Some(LowLevelType::SingleFloat));
        }
        let graph = Rc::new(RefCell::new(FunctionGraph::with_return_var(
            "id_singlefloat",
            start.clone(),
            retvar,
        )));
        let returnblock = graph.borrow().returnblock.clone();
        start.closeblock(vec![
            Link::new(vec![x.into()], Some(returnblock), None).into_ref(),
        ]);
        let ft = FuncType {
            args: vec![LowLevelType::SingleFloat],
            result: LowLevelType::SingleFloat,
            _id: Default::default(),
        };
        let ptr = functionptr_for_graph_with_type(&graph, ft);
        let interp = Rc::new(LLInterpreter::new(fixture_typer(), false, None));
        for bits in [1.0f32.to_bits(), 1.5f32.to_bits()] {
            let arg = LowLevelValue::SingleFloat(bits);
            let out = eval_funcptr(&ptr, &[arg.clone()]).expect("SingleFloat identity");
            assert_eq!(out, arg);
            let any_out = interp
                .eval_graph(
                    graph.clone() as Rc<dyn Any>,
                    vec![Rc::new(arg.clone()) as Rc<dyn Any>],
                    false,
                )
                .expect("eval_graph SingleFloat identity");
            let ll = any_to_llvalue(&any_out).expect("result to LLValue");
            let typed = llvalue_to_lowlevel_of_type(&ll, &LowLevelType::SingleFloat, "id")
                .expect("SingleFloat result");
            assert_eq!(typed, arg);
        }
    }

    fn dummy_frame() -> LLFrame {
        let graph = Rc::new(RefCell::new(FunctionGraph::new(
            "op_frame",
            Block::shared(vec![]),
        )));
        LLFrame::new(graph, Vec::new(), dummy_interpreter())
    }

    fn run_llop(opname: &str, args: &[LLValue]) -> Result<LLValue, TaskError> {
        dummy_frame()
            .getoperationhandler(opname, args, None)
            .map_err(FrameError::into_task_error)
    }

    fn run_typed_op(
        opname: &str,
        args: &[(LowLevelType, LLValue)],
        result_ty: LowLevelType,
    ) -> Result<LLValue, TaskError> {
        let mut frame = dummy_frame();
        let names = ["a0", "a1", "a2", "a3"];
        let mut arg_hl = Vec::new();
        for (i, (ty, value)) in args.iter().enumerate() {
            let v = Variable::named(names[i]);
            v.set_concretetype(Some(ty.clone()));
            frame.setvar(&Hlvalue::Variable(v.clone()), value.clone())?;
            arg_hl.push(v.into());
        }
        let result = Variable::named("dst");
        result.set_concretetype(Some(result_ty));
        let op = SpaceOperation::new(opname, arg_hl, result.clone().into());
        frame.eval_operation(&op)?;
        frame.getval(&Hlvalue::Variable(result))
    }

    fn run_cast_primitive(
        src_ty: LowLevelType,
        tgt: LowLevelType,
        value: LLValue,
    ) -> Result<LLValue, TaskError> {
        let mut frame = dummy_frame();
        let src = Variable::named("src");
        src.set_concretetype(Some(src_ty));
        frame.setvar(&Hlvalue::Variable(src.clone()), value)?;
        let result = Variable::named("dst");
        result.set_concretetype(Some(tgt));
        let op = SpaceOperation::new("cast_primitive", vec![src.into()], result.clone().into());
        frame.eval_operation(&op)?;
        frame.getval(&Hlvalue::Variable(result))
    }

    fn run_cast_primitive_const(src: Constant, tgt: LowLevelType) -> Result<LLValue, TaskError> {
        let mut frame = dummy_frame();
        let result = Variable::named("dst");
        result.set_concretetype(Some(tgt));
        let op = SpaceOperation::new("cast_primitive", vec![src.into()], result.clone().into());
        frame.eval_operation(&op)?;
        frame.getval(&Hlvalue::Variable(result))
    }

    fn run_force_cast(
        src_ty: LowLevelType,
        tgt: LowLevelType,
        value: LLValue,
    ) -> Result<LLValue, TaskError> {
        let mut frame = dummy_frame();
        let src = Variable::named("src");
        src.set_concretetype(Some(src_ty));
        frame.setvar(&Hlvalue::Variable(src.clone()), value)?;
        let result = Variable::named("dst");
        result.set_concretetype(Some(tgt));
        let op = SpaceOperation::new("force_cast", vec![src.into()], result.clone().into());
        frame.eval_operation(&op)?;
        frame.getval(&Hlvalue::Variable(result))
    }

    /// `LLFrame.op_force_cast`: `need_result_type` inserts RESTYPE;
    /// body is `ll2ctypes.force_cast(RESTYPE, obj)` (`rffi.cast`).
    #[test]
    fn eval_operation_force_cast_ports_ll2ctypes_force_cast() {
        let uchar = (*crate::translator::rtyper::lltypesystem::rffi::UCHAR).clone();
        let signedchar = (*crate::translator::rtyper::lltypesystem::rffi::SIGNEDCHAR).clone();
        let uchar_c = number_class_of(&uchar);
        let signedchar_c = number_class_of(&signedchar);
        assert_eq!(
            run_force_cast(LowLevelType::Signed, uchar.clone(), LLValue::Int(300)).unwrap(),
            LLValue::Number(uchar_c, 44)
        );
        assert_eq!(
            run_force_cast(
                uchar.clone(),
                LowLevelType::Signed,
                LLValue::Number(uchar_c, 200)
            )
            .unwrap(),
            LLValue::Int(200)
        );
        let out = run_force_cast(
            LowLevelType::Signed,
            LowLevelType::Unsigned,
            LLValue::Int(-1),
        )
        .unwrap();
        let LLValue::Int(n) = out else {
            panic!("Signed -1 -> Unsigned must be an Int carrier, got {out:?}");
        };
        assert_eq!(n as u64, u64::MAX);
        let out = run_force_cast(
            LowLevelType::Unsigned,
            LowLevelType::Float,
            LLValue::Int(-1),
        )
        .unwrap();
        let LLValue::Float(bits) = out else {
            panic!("Unsigned MAX -> Float must be a Float carrier, got {out:?}");
        };
        assert_eq!(f64::from_bits(bits), 18446744073709551615.0);
        assert_eq!(
            run_force_cast(LowLevelType::Signed, signedchar, LLValue::Int(255)).unwrap(),
            LLValue::Number(signedchar_c, -1)
        );
        let f15 = LLValue::Float(1.5f64.to_bits());
        assert_eq!(
            run_force_cast(LowLevelType::Float, LowLevelType::SingleFloat, f15.clone()).unwrap(),
            LLValue::Float(((1.5f64 as f32) as f64).to_bits())
        );
        assert_eq!(
            run_force_cast(LowLevelType::Float, LowLevelType::LongFloat, f15).unwrap(),
            LLValue::Float(1.5f64.to_bits())
        );
        assert_eq!(
            run_force_cast(
                LowLevelType::Signed,
                LowLevelType::UniChar,
                LLValue::Int(65)
            )
            .unwrap(),
            LLValue::Str("A".into())
        );
    }

    #[test]
    fn setfield_uchar_stores_number() {
        let uchar = (*crate::translator::rtyper::lltypesystem::rffi::UCHAR).clone();
        let LowLevelType::Number(number) = &uchar else {
            panic!("UCHAR is a Number, got {uchar:?}");
        };
        let body = Struct::gc("uchar_s", vec![("f".into(), uchar.clone())]);
        let p = malloc(
            LowLevelType::Struct(Box::new(body)),
            None,
            MallocFlavor::Gc,
            true,
        )
        .expect("UCHAR struct");
        let mut frame = dummy_frame();
        frame
            .getoperationhandler(
                "setfield",
                &[
                    LLValue::Ptr(Box::new(p.clone())),
                    LLValue::Str("f".into()),
                    LLValue::Number(number._type, 44),
                ],
                None,
            )
            .expect("setfield UCHAR");
        match p.getattr("f").expect("getattr f") {
            LowLevelValue::Number(n, v) => {
                assert_eq!(n._type, number._type);
                assert_eq!(v, 44);
            }
            other => panic!("expected Number, got {other:?}"),
        }
    }

    #[test]
    fn setfield_int_into_char_is_type_error() {
        // `_ptr.__setattr__`: `typeOf(val) == T`; Int is Signed, not Char.
        let body = Struct::gc("char_s", vec![("f".into(), LowLevelType::Char)]);
        let p = malloc(
            LowLevelType::Struct(Box::new(body)),
            None,
            MallocFlavor::Gc,
            true,
        )
        .expect("Char struct");
        let mut frame = dummy_frame();
        let err = frame
            .getoperationhandler(
                "setfield",
                &[
                    LLValue::Ptr(Box::new(p)),
                    LLValue::Str("f".into()),
                    LLValue::Int(65),
                ],
                None,
            )
            .expect_err("setfield Int into Char")
            .into_task_error();
        assert!(err.message.contains("is not a"), "{}", err.message);
    }

    #[test]
    fn setfield_char_into_char_stores() {
        let body = Struct::gc("char_s", vec![("f".into(), LowLevelType::Char)]);
        let p = malloc(
            LowLevelType::Struct(Box::new(body)),
            None,
            MallocFlavor::Gc,
            true,
        )
        .expect("Char struct");
        let mut frame = dummy_frame();
        frame
            .getoperationhandler(
                "setfield",
                &[
                    LLValue::Ptr(Box::new(p.clone())),
                    LLValue::Str("f".into()),
                    LLValue::Str("A".into()),
                ],
                None,
            )
            .expect("setfield Char");
        match p.getattr("f").expect("getattr f") {
            LowLevelValue::Char(c) => assert_eq!(c, 'A'),
            other => panic!("expected Char, got {other:?}"),
        }
    }

    #[test]
    fn setarrayitem_uchar_stores_number() {
        let uchar = (*crate::translator::rtyper::lltypesystem::rffi::UCHAR).clone();
        let LowLevelType::Number(number) = &uchar else {
            panic!("UCHAR is a Number, got {uchar:?}");
        };
        let arrayptr = malloc(
            LowLevelType::Array(Box::new(Array::gc(uchar.clone()))),
            Some(1),
            MallocFlavor::Gc,
            true,
        )
        .expect("UCHAR array");
        let mut frame = dummy_frame();
        frame
            .getoperationhandler(
                "setarrayitem",
                &[
                    LLValue::Ptr(Box::new(arrayptr.clone())),
                    LLValue::Int(0),
                    LLValue::Number(number._type, 44),
                ],
                None,
            )
            .expect("setarrayitem UCHAR");
        match arrayptr.getitem(0).expect("getitem 0") {
            LowLevelValue::Number(n, v) => {
                assert_eq!(n._type, number._type);
                assert_eq!(v, 44);
            }
            other => panic!("expected Number, got {other:?}"),
        }
    }

    #[test]
    fn negative_shift_raises_value_error() {
        // Host Python shifts (`get_primitive_op_src` / `op_int_rshift` /
        // `op_uint_lshift` / `op_uint_rshift`): `y < 0` is ValueError.
        for err in [
            super::signed_lshift(1, -1).expect_err("signed_lshift"),
            super::signed_rshift(1, -1).expect_err("signed_rshift"),
            super::unsigned_lshift(1, -1).expect_err("unsigned_lshift"),
            super::unsigned_rshift(1, -1).expect_err("unsigned_rshift"),
        ] {
            assert!(err.message.contains("ValueError"), "{}", err.message);
        }
        assert_eq!(super::signed_rshift(-8, 70).unwrap(), -1);
        assert_eq!(super::signed_lshift(1, 64).unwrap(), 0);
    }

    #[test]
    fn cast_float_to_int_raises_on_nonfinite_and_wraps() {
        // `opimpl.py` `op_cast_float_to_int`.
        assert_eq!(
            super::op_cast_float_to_int(1e19).unwrap(),
            10000000000000000000i128 as i64
        );
        assert_eq!(super::op_cast_float_to_int(-2.9).unwrap(), -2);
        let inf = super::op_cast_float_to_int(f64::INFINITY).expect_err("inf");
        assert!(inf.message.contains("OverflowError"), "{}", inf.message);
        let nan = super::op_cast_float_to_int(f64::NAN).expect_err("nan");
        assert!(nan.message.contains("ValueError"), "{}", nan.message);
    }

    #[test]
    fn char_eq_rejects_non_char() {
        let mut frame = dummy_frame();
        let err = frame
            .getoperationhandler(
                "char_eq",
                &[LLValue::Int(1), LLValue::Str("a".into())],
                None,
            )
            .expect_err("non-char")
            .into_task_error();
        assert!(err.message.contains("TypeError"), "{}", err.message);
        let err = frame
            .getoperationhandler(
                "unichar_eq",
                &[LLValue::Str("ab".into()), LLValue::Str("a".into())],
                None,
            )
            .expect_err("multi-char")
            .into_task_error();
        assert!(err.message.contains("TypeError"), "{}", err.message);
        assert_eq!(
            frame
                .getoperationhandler(
                    "char_eq",
                    &[LLValue::Str("a".into()), LLValue::Str("a".into())],
                    None,
                )
                .unwrap(),
            LLValue::Bool(true)
        );
        assert_eq!(
            frame
                .getoperationhandler(
                    "char_eq",
                    &[LLValue::Str("a".into()), LLValue::Str("b".into())],
                    None,
                )
                .unwrap(),
            LLValue::Bool(false)
        );
    }

    #[test]
    fn getoperationhandler_falls_back_to_opimpl_likely_unlikely() {
        // `LLFrame.getoperationhandler` → `LL_OPERATIONS[opname].fold`
        // (`opimpl.op_likely` / `op_unlikely`): identity on Bool.
        assert_eq!(
            run_llop("likely", &[LLValue::Bool(true)]).unwrap(),
            LLValue::Bool(true)
        );
        assert_eq!(
            run_llop("likely", &[LLValue::Bool(false)]).unwrap(),
            LLValue::Bool(false)
        );
        assert_eq!(
            run_llop("unlikely", &[LLValue::Bool(true)]).unwrap(),
            LLValue::Bool(true)
        );
        assert_eq!(
            run_llop("unlikely", &[LLValue::Bool(false)]).unwrap(),
            LLValue::Bool(false)
        );
        assert_eq!(
            run_llop("int_abs", &[LLValue::Int(-3)]).unwrap(),
            LLValue::Int(3)
        );
        let err = run_llop("no_such_llop", &[LLValue::Bool(true)]).expect_err("unknown op");
        assert!(err.message.contains("not yet ported"), "{}", err.message);

        // Tiny graph: `likely(int_eq(x, y))` then `cast_bool_to_int`, the
        // `likely(fun == FUNC_BYTE)` shape `ll_call_lookup_function` emits.
        let x = Variable::named("x");
        x.set_concretetype(Some(LowLevelType::Signed));
        let y = Variable::named("y");
        y.set_concretetype(Some(LowLevelType::Signed));
        let eq = Variable::named("eq");
        eq.set_concretetype(Some(LowLevelType::Bool));
        let hint = Variable::named("hint");
        hint.set_concretetype(Some(LowLevelType::Bool));
        let ret = Variable::named("ret");
        ret.set_concretetype(Some(LowLevelType::Signed));

        let start = Block::shared(vec![x.clone().into(), y.clone().into()]);
        start.borrow_mut().operations.push(SpaceOperation::new(
            "int_eq",
            vec![x.into(), y.into()],
            eq.clone().into(),
        ));
        start.borrow_mut().operations.push(SpaceOperation::new(
            "likely",
            vec![eq.into()],
            hint.clone().into(),
        ));
        start.borrow_mut().operations.push(SpaceOperation::new(
            "cast_bool_to_int",
            vec![hint.into()],
            ret.clone().into(),
        ));
        let retvar = Hlvalue::Variable(Variable::named("out"));
        if let Hlvalue::Variable(v) = &retvar {
            v.set_concretetype(Some(LowLevelType::Signed));
        }
        let graph = Rc::new(RefCell::new(FunctionGraph::with_return_var(
            "likely_eq",
            start.clone(),
            retvar,
        )));
        let returnblock = graph.borrow().returnblock.clone();
        start.closeblock(vec![
            Link::new(vec![ret.into()], Some(returnblock), None).into_ref(),
        ]);

        let interp = Rc::new(LLInterpreter::new(fixture_typer(), false, None));
        let out = interp
            .eval_graph(
                graph.clone() as Rc<dyn Any>,
                vec![Rc::new(1_i64) as Rc<dyn Any>, Rc::new(1_i64) as Rc<dyn Any>],
                false,
            )
            .expect("likely(int_eq) graph should run");
        assert_eq!(*out.downcast::<i64>().expect("Signed return"), 1);
        let out = interp
            .eval_graph(
                graph as Rc<dyn Any>,
                vec![Rc::new(1_i64) as Rc<dyn Any>, Rc::new(0_i64) as Rc<dyn Any>],
                false,
            )
            .expect("likely(int_eq) mismatch should run");
        assert_eq!(*out.downcast::<i64>().expect("Signed return"), 0);
    }

    #[test]
    fn getoperationhandler_falls_back_to_opimpl_uint_add() {
        // `LLOp.fold` / `op_uint_add`: Unsigned operands are `r_uint`
        // ([`ConstValue::UInt`]), not the signed `Int` carrier.
        assert_eq!(
            run_typed_op(
                "uint_add",
                &[
                    (LowLevelType::Unsigned, LLValue::Int(1)),
                    (LowLevelType::Unsigned, LLValue::Int(2)),
                ],
                LowLevelType::Unsigned,
            )
            .unwrap(),
            LLValue::Int(3)
        );
        assert_eq!(
            run_typed_op(
                "uint_add",
                &[
                    (LowLevelType::Unsigned, LLValue::Int(-1)),
                    (LowLevelType::Unsigned, LLValue::Int(1)),
                ],
                LowLevelType::Unsigned,
            )
            .unwrap(),
            LLValue::Int(0)
        );
    }

    #[test]
    fn getoperationhandler_float_truediv_by_zero_is_zero_division_error() {
        // `LLOp.fold` calls `op_float_truediv`; a zero divisor raises
        // `ZeroDivisionError`, it is not "op_float_truediv not yet ported".
        let err = run_llop(
            "float_truediv",
            &[
                LLValue::Float(1.0f64.to_bits()),
                LLValue::Float(0.0f64.to_bits()),
            ],
        )
        .expect_err("float_truediv by zero");
        assert!(err.message.contains("ZeroDivisionError"), "{}", err.message);
        assert!(!err.message.contains("not yet ported"), "{}", err.message);
    }

    #[test]
    fn getoperationhandler_non_ascii_char_fold_is_one_byte() {
        // Char 'é' (U+00E9) is one Latin-1 byte in the `ByteStr` carrier
        // `op_char_*` matches; UTF-8 would be two bytes and refuse to fold.
        let eacute = LLValue::Str("é".into());
        assert_eq!(
            run_typed_op(
                "char_ne",
                &[
                    (LowLevelType::Char, eacute.clone()),
                    (LowLevelType::Char, eacute),
                ],
                LowLevelType::Bool,
            )
            .unwrap(),
            LLValue::Bool(false)
        );
        assert_eq!(
            run_typed_op(
                "char_lt",
                &[
                    (LowLevelType::Char, LLValue::Str("é".into())),
                    (LowLevelType::Char, LLValue::Str("ÿ".into())),
                ],
                LowLevelType::Bool,
            )
            .unwrap(),
            LLValue::Bool(true)
        );
    }

    #[test]
    fn lllong_ulllong_primitive_ops() {
        let err = run_llop(
            "lllong_add",
            &[LLValue::Int128(i128::MAX), LLValue::Int128(1)],
        )
        .expect_err("lllong_add overflow");
        assert!(err.message.contains("OverflowError"), "{}", err.message);

        assert_eq!(
            run_llop(
                "ulllong_add",
                &[LLValue::UInt128(u128::MAX), LLValue::UInt128(1)],
            )
            .unwrap(),
            LLValue::UInt128(0)
        );

        assert_eq!(
            run_llop(
                "lllong_floordiv",
                &[LLValue::Int128(-7), LLValue::Int128(2)],
            )
            .unwrap(),
            LLValue::Int128(-3)
        );
        assert_eq!(
            run_llop("lllong_mod", &[LLValue::Int128(-7), LLValue::Int128(2)]).unwrap(),
            LLValue::Int128(-1)
        );

        assert_eq!(
            run_llop(
                "lllong_eq",
                &[LLValue::Int128(1i128 << 100), LLValue::Int128(1i128 << 100)],
            )
            .unwrap(),
            LLValue::Bool(true)
        );

        assert_eq!(
            run_llop("ulllong_lshift", &[LLValue::UInt128(1), LLValue::Int(127)],).unwrap(),
            LLValue::UInt128(1u128 << 127)
        );
        let err = run_llop("lllong_lshift", &[LLValue::Int128(1), LLValue::Int(127)])
            .expect_err("lllong_lshift overflow");
        assert!(err.message.contains("OverflowError"), "{}", err.message);

        let err = run_llop("lllong_add", &[LLValue::Int(1), LLValue::Int128(1)])
            .expect_err("lllong_add TypeError");
        assert_eq!(
            err.message,
            "TypeError: 'lllong_add' arg 1 must be lllong, got 'int' instead"
        );

        let err = run_llop("ulllong_invert", &[LLValue::Int128(1)])
            .expect_err("ulllong_invert TypeError");
        assert_eq!(
            err.message,
            "TypeError: 'ulllong_invert' arg must be ulllong, got 'r_longlonglong' instead"
        );

        let err = run_llop("lllong_floordiv", &[LLValue::Int(1), LLValue::Int128(1)])
            .expect_err("lllong_floordiv AssertionError");
        assert!(
            err.message.starts_with("AssertionError:"),
            "{}",
            err.message
        );
    }

    #[test]
    fn ll_hash_int_helper_intmasks_128bit() {
        use crate::translator::rtyper::rint::{signedlonglonglong_repr, unsignedlonglonglong_repr};

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = RPythonTyper::new(&ann);
        let signed_fn = signedlonglonglong_repr()
            .get_ll_hash_function(&rtyper)
            .expect("get_ll_hash_function SignedLongLongLong")
            .expect("Some");
        assert_eq!(
            signed_fn
                .graph
                .as_ref()
                .unwrap()
                .graph
                .borrow()
                .startblock
                .borrow()
                .operations[0]
                .opname,
            "cast_primitive"
        );
        let signed_ptr = funcptr_for_hash_helper(signed_fn);
        assert_eq!(
            eval_funcptr(&signed_ptr, &[LowLevelValue::SignedLongLongLong(1)]).unwrap(),
            LowLevelValue::Signed(1)
        );
        assert_eq!(
            eval_funcptr(
                &signed_ptr,
                &[LowLevelValue::SignedLongLongLong(1i128 << 64 | 5)],
            )
            .unwrap(),
            LowLevelValue::Signed(5)
        );

        let unsigned_fn = unsignedlonglonglong_repr()
            .get_ll_hash_function(&rtyper)
            .expect("get_ll_hash_function UnsignedLongLongLong")
            .expect("Some");
        assert_eq!(
            unsigned_fn
                .graph
                .as_ref()
                .unwrap()
                .graph
                .borrow()
                .startblock
                .borrow()
                .operations[0]
                .opname,
            "cast_primitive"
        );
        let unsigned_ptr = funcptr_for_hash_helper(unsigned_fn);
        assert_eq!(
            eval_funcptr(
                &unsigned_ptr,
                &[LowLevelValue::UnsignedLongLongLong(u128::MAX)],
            )
            .unwrap(),
            LowLevelValue::Signed(-1)
        );

        assert_eq!(
            run_cast_primitive(
                LowLevelType::SignedLongLongLong,
                LowLevelType::Signed,
                LLValue::Int128(1),
            )
            .unwrap(),
            LLValue::Int(1)
        );
        assert_eq!(
            run_cast_primitive(
                LowLevelType::UnsignedLongLongLong,
                LowLevelType::Signed,
                LLValue::UInt128(u128::MAX),
            )
            .unwrap(),
            LLValue::Int(-1)
        );
        assert_eq!(
            run_cast_primitive(
                LowLevelType::SignedLongLongLong,
                LowLevelType::Signed,
                LLValue::Int128(1i128 << 64 | 5),
            )
            .unwrap(),
            LLValue::Int(5)
        );
    }

    #[test]
    fn lllong_shift_counts_follow_is_valid_int() {
        assert_eq!(
            run_llop("lllong_lshift", &[LLValue::Int128(1), LLValue::Bool(true)]).unwrap(),
            LLValue::Int128(2)
        );
        assert_eq!(
            run_llop("lllong_rshift", &[LLValue::Int128(8), LLValue::Int128(1)]).unwrap(),
            LLValue::Int128(4)
        );
        assert_eq!(
            run_llop(
                "ulllong_rshift",
                &[LLValue::UInt128(8), LLValue::UInt128(1)],
            )
            .unwrap(),
            LLValue::UInt128(4)
        );
        assert_eq!(
            run_llop(
                "ulllong_lshift",
                &[LLValue::UInt128(1), LLValue::Bool(true)],
            )
            .unwrap(),
            LLValue::UInt128(2)
        );
        let err = run_llop("ulllong_lshift", &[LLValue::UInt128(1), LLValue::Int128(1)])
            .expect_err("ulllong_lshift Int128 count");
        assert!(
            err.message.starts_with("AssertionError:"),
            "{}",
            err.message
        );
        let err = run_llop(
            "lllong_lshift",
            &[LLValue::Int128(1), LLValue::Float(1.0f64.to_bits())],
        )
        .expect_err("lllong_lshift Float count");
        assert!(
            err.message.starts_with("AssertionError:"),
            "{}",
            err.message
        );
    }

    #[test]
    fn lllong_overflow_prints_exact_result() {
        let err = run_llop(
            "lllong_add",
            &[LLValue::Int128(i128::MIN), LLValue::Int128(-1)],
        )
        .expect_err("lllong_add negative overflow");
        assert!(
            err.message
                .contains("-170141183460469231731687303715884105729"),
            "{}",
            err.message
        );
        let err = run_llop(
            "lllong_mul",
            &[LLValue::Int128(i128::MAX), LLValue::Int128(2)],
        )
        .expect_err("lllong_mul overflow");
        assert!(
            err.message
                .contains("340282366920938463463374607431768211454"),
            "{}",
            err.message
        );
        let err = run_llop(
            "lllong_lshift",
            &[LLValue::Int128(i128::MAX), LLValue::Int(2)],
        )
        .expect_err("lllong_lshift overflow");
        assert!(
            err.message
                .contains("680564733841876926926749214863536422908"),
            "{}",
            err.message
        );
        let err = run_llop("lllong_lshift", &[LLValue::Int128(1), LLValue::Int(200)])
            .expect_err("lllong_lshift y>=128");
        assert!(
            err.message
                .contains("1606938044258990275541962092341162602522202993782792835301376"),
            "{}",
            err.message
        );
        assert_eq!(
            crate::translator::rtyper::lltypesystem::opimpl::exact_int_decimal(false, &[0]),
            "0"
        );
    }

    #[test]
    fn eval_operation_cast_primitive_ports_lltype_cast_primitive() {
        // Drive `op_cast_primitive` through `LLFrame.eval_operation` so
        // `need_result_type` inserts the result Variable's concretetype
        // as TYPE (`opimpl.py` `op_cast_primitive.need_result_type`).
        let run = run_cast_primitive;

        assert_eq!(
            run(LowLevelType::Signed, LowLevelType::Char, LLValue::Int(65)).unwrap(),
            LLValue::Str("A".into())
        );
        assert_eq!(
            run(
                LowLevelType::Char,
                LowLevelType::Signed,
                LLValue::Str("A".into())
            )
            .unwrap(),
            LLValue::Int(65)
        );
        assert_eq!(
            run(
                LowLevelType::Float,
                LowLevelType::Signed,
                LLValue::Float((-2.7f64).to_bits())
            )
            .unwrap(),
            LLValue::Int(-2)
        );
        assert_eq!(
            run(LowLevelType::Signed, LowLevelType::Float, LLValue::Int(3)).unwrap(),
            LLValue::Float(3.0f64.to_bits())
        );
        assert_eq!(
            run(LowLevelType::Signed, LowLevelType::Bool, LLValue::Int(0)).unwrap(),
            LLValue::Bool(false)
        );
        assert_eq!(
            run(LowLevelType::Signed, LowLevelType::Bool, LLValue::Int(5)).unwrap(),
            LLValue::Bool(true)
        );
        assert_eq!(
            run(
                LowLevelType::Unsigned,
                LowLevelType::Signed,
                LLValue::Int(-1)
            )
            .unwrap(),
            LLValue::Int(-1)
        );
        // No dedicated SingleFloat carrier: f32 round trip on `LLValue::Float`.
        let f = 2.1f64;
        assert_eq!(
            run(
                LowLevelType::Float,
                LowLevelType::SingleFloat,
                LLValue::Float(f.to_bits()),
            )
            .unwrap(),
            LLValue::Float(((f as f32) as f64).to_bits())
        );
        let err = run(LowLevelType::Signed, LowLevelType::Char, LLValue::Int(300))
            .expect_err("Signed→Char 300");
        assert!(
            err.message
                .contains("ValueError: chr() arg not in range(256)"),
            "{}",
            err.message
        );
        let tgt = LowLevelType::Func(Box::new(FuncType {
            args: vec![],
            result: LowLevelType::Void,
            _id: Default::default(),
        }));
        let err = super::cast_primitive(&tgt, None, &LLValue::Int(1), "cast_primitive")
            .expect_err("non-Primitive TGT");
        assert!(
            err.message.contains("can only primitive to primitive"),
            "{}",
            err.message
        );

        assert_eq!(
            run(
                LowLevelType::Unsigned,
                LowLevelType::Float,
                LLValue::Int(-1)
            )
            .unwrap(),
            LLValue::Float((1.8446744073709552e19f64).to_bits())
        );
        assert_eq!(
            run(
                LowLevelType::Unsigned,
                LowLevelType::Signed,
                LLValue::Int(-1)
            )
            .unwrap(),
            LLValue::Int(-1)
        );
        assert_eq!(
            run(
                LowLevelType::Signed,
                LowLevelType::Unsigned,
                LLValue::Int(-1)
            )
            .unwrap(),
            LLValue::Int(-1)
        );

        let f64_pow64 = LLValue::Float((2.0f64).powi(64).to_bits());
        assert_eq!(
            run(LowLevelType::Float, LowLevelType::Bool, f64_pow64.clone()).unwrap(),
            LLValue::Bool(true)
        );
        let err = run(LowLevelType::Float, LowLevelType::Char, f64_pow64)
            .expect_err("Float 2**64 → Char");
        assert!(
            err.message
                .contains("ValueError: chr() arg not in range(256)"),
            "{}",
            err.message
        );
        let err = run(
            LowLevelType::Float,
            LowLevelType::Char,
            LLValue::Float(300.0f64.to_bits()),
        )
        .expect_err("Float 300 → Char");
        assert!(
            err.message
                .contains("ValueError: chr() arg not in range(256)"),
            "{}",
            err.message
        );
        assert_eq!(
            run(
                LowLevelType::Float,
                LowLevelType::Char,
                LLValue::Float(65.7f64.to_bits()),
            )
            .unwrap(),
            LLValue::Str("A".into())
        );

        assert_eq!(
            run(
                LowLevelType::Float,
                LowLevelType::Signed,
                LLValue::Float((2.0f64).powi(80).to_bits()),
            )
            .unwrap(),
            LLValue::Int(0)
        );
        assert_eq!(
            run(
                LowLevelType::Float,
                LowLevelType::Signed,
                LLValue::Float((-(2.0f64).powi(63)).to_bits()),
            )
            .unwrap(),
            LLValue::Int(i64::MIN)
        );
        assert_eq!(
            run(
                LowLevelType::Float,
                LowLevelType::Unsigned,
                LLValue::Float(((2.0f64).powi(64) + (2.0f64).powi(12)).to_bits()),
            )
            .unwrap(),
            LLValue::Int(4096)
        );

        let sf = LLValue::Float(1.5f64.to_bits());
        let err = run(LowLevelType::SingleFloat, LowLevelType::Bool, sf.clone())
            .expect_err("SingleFloat → Bool");
        assert!(err.message.contains("TypeError"), "{}", err.message);
        assert_eq!(
            run(LowLevelType::SingleFloat, LowLevelType::Float, sf.clone()).unwrap(),
            sf.clone()
        );
        let err = run(LowLevelType::SingleFloat, LowLevelType::Signed, sf)
            .expect_err("SingleFloat → Signed");
        assert!(err.message.contains("TypeError"), "{}", err.message);

        assert_eq!(
            run(
                LowLevelType::Signed,
                LowLevelType::SignedLongLongLong,
                LLValue::Int(1),
            )
            .unwrap(),
            LLValue::Int128(1)
        );
        assert_eq!(
            run(
                LowLevelType::Signed,
                LowLevelType::UnsignedLongLongLong,
                LLValue::Int(1),
            )
            .unwrap(),
            LLValue::UInt128(1)
        );
        assert_eq!(
            run(
                LowLevelType::Signed,
                LowLevelType::UnsignedLongLongLong,
                LLValue::Int(-1),
            )
            .unwrap(),
            LLValue::UInt128(u128::MAX)
        );
        assert_eq!(
            run(
                LowLevelType::UnsignedLongLongLong,
                LowLevelType::Signed,
                LLValue::UInt128(u128::MAX),
            )
            .unwrap(),
            LLValue::Int(-1)
        );
        assert_eq!(
            run(
                LowLevelType::UnsignedLongLongLong,
                LowLevelType::Float,
                LLValue::UInt128(u128::MAX),
            )
            .unwrap(),
            LLValue::Float(3.402823669209385e38f64.to_bits())
        );
        assert_eq!(
            run(
                LowLevelType::UnsignedLongLong,
                LowLevelType::SignedLongLongLong,
                LLValue::Int(-1),
            )
            .unwrap(),
            LLValue::Int128(18446744073709551615)
        );
        let err = run(
            LowLevelType::UnsignedLongLongLong,
            LowLevelType::SignedLongLongLong,
            LLValue::UInt128(u128::MAX),
        )
        .expect_err("UnsignedLongLongLong 2**128-1 → SignedLongLongLong");
        assert!(err.message.contains("OverflowError"), "{}", err.message);
        let f_pow128 = LLValue::Float(2f64.powi(128).to_bits());
        let err = run(
            LowLevelType::Float,
            LowLevelType::SignedLongLongLong,
            f_pow128.clone(),
        )
        .expect_err("Float 2**128 → SignedLongLongLong");
        assert!(err.message.contains("OverflowError"), "{}", err.message);
        assert_eq!(
            run(
                LowLevelType::Float,
                LowLevelType::UnsignedLongLongLong,
                f_pow128,
            )
            .unwrap(),
            LLValue::UInt128(0)
        );
        assert_eq!(
            run(
                LowLevelType::Float,
                LowLevelType::UnsignedLongLongLong,
                LLValue::Float((-1.0f64).to_bits()),
            )
            .unwrap(),
            LLValue::UInt128(u128::MAX)
        );

        // A surrogate is a valid UniChar, and `ord` reads it back.
        let surrogate = run(
            LowLevelType::Signed,
            LowLevelType::UniChar,
            LLValue::Int(0xD800),
        )
        .unwrap();
        assert_eq!(surrogate, LLValue::Const(ConstValue::UniChar(0xD800)));
        assert_eq!(
            run(LowLevelType::UniChar, LowLevelType::Signed, surrogate).unwrap(),
            LLValue::Int(0xD800)
        );
    }

    #[test]
    fn eval_operation_cast_primitive_unichar_const_to_unsigned() {
        // `const_to_llvalue` keeps `ConstValue::UniStr` as
        // `LLValue::Const`; `LowLevelType._enforce` for UniChar must
        // accept a one-character UniStr (`typeOf(u"x")` is UniChar).
        assert_eq!(
            run_cast_primitive_const(
                Constant::with_concretetype(ConstValue::UniStr("x".into()), LowLevelType::UniChar),
                LowLevelType::Unsigned,
            )
            .unwrap(),
            LLValue::Int(0x78)
        );
        run_cast_primitive_const(
            Constant::with_concretetype(ConstValue::UniStr("xy".into()), LowLevelType::UniChar),
            LowLevelType::Unsigned,
        )
        .expect_err("two-char UniStr");
    }

    #[test]
    fn eval_operation_cast_primitive_void_operand_and_address_to_bool() {
        // `LLFrame.getval` does not enforce Void; `cast_primitive` ORIG
        // is `typeOf(value)`. `Constant(7, Void)` is Signed at runtime.
        assert_eq!(
            run_cast_primitive_const(
                Constant::with_concretetype(ConstValue::Int(7), LowLevelType::Void),
                LowLevelType::Bool,
            )
            .unwrap(),
            LLValue::Bool(true)
        );
        assert_eq!(
            run_cast_primitive_const(
                Constant::with_concretetype(ConstValue::Int(0), LowLevelType::Void),
                LowLevelType::Bool,
            )
            .unwrap(),
            LLValue::Bool(false)
        );
        // Real `None`: inferred ORIG stays Void; Void -> Bool is
        // `bool(None)` = False.
        assert_eq!(
            run_cast_primitive_const(
                Constant::with_concretetype(ConstValue::None, LowLevelType::Void),
                LowLevelType::Bool,
            )
            .unwrap(),
            LLValue::Bool(false)
        );
        // No `_to_primitive` entry, Void is not a Number, not a float pair.
        let err = run_cast_primitive_const(
            Constant::with_concretetype(ConstValue::Int(7), LowLevelType::Void),
            LowLevelType::Void,
        )
        .expect_err("Signed → Void");
        assert!(
            err.message.contains("unsupported cast") || err.message.contains("TypeError"),
            "{}",
            err.message
        );

        // Address -> Bool: `_to_primitive[Bool] = bool` =
        // `fakeaddress.__nonzero__`.
        assert_eq!(
            run_cast_primitive(
                LowLevelType::Address,
                LowLevelType::Bool,
                LLValue::Address(_address::Null),
            )
            .unwrap(),
            LLValue::Bool(false)
        );
        let live = malloc(
            LowLevelType::Struct(Box::new(Struct::new(
                "thing",
                vec![("x".into(), LowLevelType::Signed)],
            ))),
            None,
            MallocFlavor::Raw,
            false,
        )
        .expect("live");
        assert_eq!(
            run_cast_primitive(
                LowLevelType::Address,
                LowLevelType::Bool,
                LLValue::Address(llmemory::cast_ptr_to_adr(&live)),
            )
            .unwrap(),
            LLValue::Bool(true)
        );
    }

    #[test]
    fn cast_primitive_bytestr_unichar_void_and_128bit() {
        assert_eq!(
            super::cast_primitive(
                &LowLevelType::SignedLongLongLong,
                Some(&LowLevelType::Signed),
                &LLValue::Int(1),
                "cast_primitive",
            )
            .unwrap(),
            LLValue::Int128(1)
        );
        assert_eq!(
            super::cast_primitive(
                &LowLevelType::UnsignedLongLongLong,
                Some(&LowLevelType::Signed),
                &LLValue::Int(1),
                "cast_primitive",
            )
            .unwrap(),
            LLValue::UInt128(1)
        );
        assert_eq!(
            super::cast_primitive(
                &LowLevelType::UnsignedLongLongLong,
                Some(&LowLevelType::Signed),
                &LLValue::Int(-1),
                "cast_primitive",
            )
            .unwrap(),
            LLValue::UInt128(u128::MAX)
        );
        assert_eq!(
            super::cast_primitive(
                &LowLevelType::Signed,
                Some(&LowLevelType::UnsignedLongLongLong),
                &LLValue::UInt128(u128::MAX),
                "cast_primitive",
            )
            .unwrap(),
            LLValue::Int(-1)
        );
        assert_eq!(
            super::cast_primitive(
                &LowLevelType::Float,
                Some(&LowLevelType::UnsignedLongLongLong),
                &LLValue::UInt128(u128::MAX),
                "cast_primitive",
            )
            .unwrap(),
            LLValue::Float(3.402823669209385e38f64.to_bits())
        );
        assert_eq!(
            super::cast_primitive(
                &LowLevelType::SignedLongLongLong,
                Some(&LowLevelType::UnsignedLongLong),
                &LLValue::Int(-1),
                "cast_primitive",
            )
            .unwrap(),
            LLValue::Int128(18446744073709551615)
        );
        let err = super::cast_primitive(
            &LowLevelType::SignedLongLongLong,
            Some(&LowLevelType::UnsignedLongLongLong),
            &LLValue::UInt128(u128::MAX),
            "cast_primitive",
        )
        .expect_err("UnsignedLongLongLong 2**128-1 → SignedLongLongLong");
        assert!(err.message.contains("OverflowError"), "{}", err.message);
        let f_pow128 = LLValue::Float(2f64.powi(128).to_bits());
        let err = super::cast_primitive(
            &LowLevelType::SignedLongLongLong,
            Some(&LowLevelType::Float),
            &f_pow128,
            "cast_primitive",
        )
        .expect_err("Float 2**128 → SignedLongLongLong");
        assert!(err.message.contains("OverflowError"), "{}", err.message);
        assert_eq!(
            super::cast_primitive(
                &LowLevelType::UnsignedLongLongLong,
                Some(&LowLevelType::Float),
                &f_pow128,
                "cast_primitive",
            )
            .unwrap(),
            LLValue::UInt128(0)
        );
        assert_eq!(
            super::cast_primitive(
                &LowLevelType::UnsignedLongLongLong,
                Some(&LowLevelType::Float),
                &LLValue::Float((-1.0f64).to_bits()),
                "cast_primitive",
            )
            .unwrap(),
            LLValue::UInt128(u128::MAX)
        );

        let bytestr = Constant::new(ConstValue::ByteStr(b"\xff".to_vec()));
        let ll = super::const_to_llvalue(&bytestr);
        assert_eq!(
            super::cast_primitive(
                &LowLevelType::Signed,
                Some(&LowLevelType::Char),
                &ll,
                "cast_primitive",
            )
            .unwrap(),
            LLValue::Int(255)
        );
        let any_bytestr: Rc<dyn Any> = Rc::new(ConstValue::ByteStr(b"\xff".to_vec()));
        let ll = super::any_to_llvalue(&any_bytestr).unwrap();
        assert_eq!(
            super::cast_primitive(
                &LowLevelType::Signed,
                Some(&LowLevelType::Char),
                &ll,
                "cast_primitive",
            )
            .unwrap(),
            LLValue::Int(255)
        );

        assert_eq!(
            super::cast_primitive(
                &LowLevelType::Signed,
                Some(&LowLevelType::UniChar),
                &LLValue::Const(ConstValue::UniStr("A".into())),
                "cast_primitive",
            )
            .unwrap(),
            LLValue::Int(65)
        );

        assert_eq!(
            super::cast_primitive(
                &LowLevelType::Bool,
                Some(&LowLevelType::Void),
                &LLValue::Void,
                "cast_primitive",
            )
            .unwrap(),
            LLValue::Bool(false)
        );
        let err = super::cast_primitive(
            &LowLevelType::Signed,
            Some(&LowLevelType::Void),
            &LLValue::Void,
            "cast_primitive",
        )
        .expect_err("Void → Signed");
        assert!(
            err.message
                .contains("TypeError: cannot cast None to Signed"),
            "{}",
            err.message
        );
    }

    #[test]
    fn llvalue_to_lowlevel_of_type_keeps_128bit_variants() {
        let signed = super::cast_primitive(
            &LowLevelType::SignedLongLongLong,
            Some(&LowLevelType::Signed),
            &LLValue::Int(1),
            "cast_primitive",
        )
        .unwrap();
        let stored = super::llvalue_to_lowlevel_of_type(
            &signed,
            &LowLevelType::SignedLongLongLong,
            "eval_funcptr",
        )
        .unwrap();
        assert_eq!(stored, LowLevelValue::SignedLongLongLong(1));
        assert_eq!(
            super::lowlevel_to_llvalue(stored, "eval_funcptr").unwrap(),
            LLValue::Int128(1)
        );

        let unsigned = super::cast_primitive(
            &LowLevelType::UnsignedLongLongLong,
            Some(&LowLevelType::Signed),
            &LLValue::Int(-1),
            "cast_primitive",
        )
        .unwrap();
        let stored = super::llvalue_to_lowlevel_of_type(
            &unsigned,
            &LowLevelType::UnsignedLongLongLong,
            "eval_funcptr",
        )
        .unwrap();
        assert_eq!(stored, LowLevelValue::UnsignedLongLongLong(u128::MAX));
        assert_eq!(
            super::lowlevel_to_llvalue(stored, "eval_funcptr").unwrap(),
            LLValue::UInt128(u128::MAX)
        );
    }

    #[test]
    fn llvalue_to_lowlevel_of_type_rejects_word_int_for_128bit() {
        assert!(
            super::llvalue_to_lowlevel_of_type(
                &LLValue::Int(1),
                &LowLevelType::SignedLongLongLong,
                "t",
            )
            .is_err()
        );
        assert!(
            super::llvalue_to_lowlevel_of_type(
                &LLValue::Int(1),
                &LowLevelType::UnsignedLongLongLong,
                "t",
            )
            .is_err()
        );
    }

    #[test]
    fn eval_funcptr_returns_signedlonglonglong_cast() {
        let x = Variable::named("x");
        x.set_concretetype(Some(LowLevelType::Signed));
        let y = Variable::named("y");
        y.set_concretetype(Some(LowLevelType::SignedLongLongLong));
        let start = Block::shared(vec![x.clone().into()]);
        start.borrow_mut().operations.push(SpaceOperation::new(
            "cast_primitive",
            vec![x.into()],
            y.clone().into(),
        ));
        let retvar = Hlvalue::Variable(Variable::named("ret"));
        if let Hlvalue::Variable(v) = &retvar {
            v.set_concretetype(Some(LowLevelType::SignedLongLongLong));
        }
        let graph = Rc::new(RefCell::new(FunctionGraph::with_return_var(
            "cast_to_lllong",
            start.clone(),
            retvar,
        )));
        let returnblock = graph.borrow().returnblock.clone();
        start.closeblock(vec![
            Link::new(vec![y.into()], Some(returnblock), None).into_ref(),
        ]);
        let ft = FuncType {
            args: vec![LowLevelType::Signed],
            result: LowLevelType::SignedLongLongLong,
            _id: Default::default(),
        };
        let ptr = functionptr_for_graph_with_type(&graph, ft);
        let out = eval_funcptr(&ptr, &[LowLevelValue::Signed(1)]).expect("cast to 128-bit");
        assert_eq!(out, LowLevelValue::SignedLongLongLong(1));
    }

    #[test]
    fn const_to_llvalue_maps_int128_carriers() {
        assert_eq!(
            super::const_to_llvalue(&Constant::new(ConstValue::Int128(-5))),
            LLValue::Int128(-5)
        );
        assert_eq!(
            super::const_to_llvalue(&Constant::new(ConstValue::UInt128(u128::MAX))),
            LLValue::UInt128(u128::MAX)
        );
    }

    /// `malloc_zero_filled` is `CDefinedIntSymbolic('MALLOC_ZERO_FILLED', default=0)`.
    /// At Signed that default is 0, so `int_is_true` is false and the
    /// false link stores `hash = 0`.
    #[test]
    fn const_to_llvalue_maps_malloc_zero_filled_to_default_zero() {
        let signed_c = Constant::with_concretetype(
            ConstValue::SpecTag(MALLOC_ZERO_FILLED_TAG_ID),
            LowLevelType::Signed,
        );
        assert_eq!(super::const_to_llvalue(&signed_c), LLValue::Int(0));
    }

    #[test]
    fn eval_mallocstr_helper_stores_hash_zero() {
        use crate::translator::rtyper::lltypesystem::rstr::{
            STRPTR, build_ll_mallocstr_helper_graph,
        };

        let helper = build_ll_mallocstr_helper_graph("mallocstr", STRPTR.clone())
            .expect("build_ll_mallocstr_helper_graph");
        let interp = Rc::new(LLInterpreter::new(fixture_typer(), false, None));
        let out = interp
            .eval_graph(
                helper.graph.clone() as Rc<dyn Any>,
                vec![Rc::new(4_i64) as Rc<dyn Any>],
                false,
            )
            .expect("mallocstr helper");
        let LowLevelValue::Ptr(ptr) = &*out.downcast::<LowLevelValue>().expect("Ptr return") else {
            panic!("expected a STR pointer return");
        };
        match ptr.getattr("hash").expect("hash field") {
            LowLevelValue::Signed(0) => {}
            other => panic!("mallocstr hash must be 0, got {other:?}"),
        }
    }

    #[test]
    fn eval_ll_join_chars_helper_stores_hash_zero() {
        use crate::translator::rtyper::lltypesystem::lltype::MallocFlavor;
        use crate::translator::rtyper::lltypesystem::rstr::{
            STRPTR, build_ll_join_chars_helper_graph_for,
        };

        let items_ll = LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Array(Array::gc(LowLevelType::Char)),
        }));
        let helper =
            build_ll_join_chars_helper_graph_for("ll_join_chars", items_ll, STRPTR.clone())
                .expect("ll_join_chars");
        let mut chars = malloc(
            LowLevelType::Array(Box::new(Array::gc(LowLevelType::Char))),
            Some(3),
            MallocFlavor::Gc,
            true,
        )
        .expect("chars");
        for (index, ch) in ['a', 'b', 'c'].into_iter().enumerate() {
            chars
                .setitem(index as i64, LowLevelValue::Char(ch))
                .expect("fill chars");
        }
        let interp = Rc::new(LLInterpreter::new(fixture_typer(), false, None));
        let out = interp
            .eval_graph(
                helper.graph.clone() as Rc<dyn Any>,
                vec![
                    Rc::new(3_i64) as Rc<dyn Any>,
                    Rc::new(LowLevelValue::Ptr(Box::new(chars))) as Rc<dyn Any>,
                ],
                false,
            )
            .expect("ll_join_chars helper");
        let LowLevelValue::Ptr(ptr) = &*out.downcast::<LowLevelValue>().expect("Ptr return") else {
            panic!("expected a STR pointer return");
        };
        match ptr.getattr("hash").expect("hash field") {
            LowLevelValue::Signed(0) => {}
            other => panic!("ll_join_chars hash must be 0, got {other:?}"),
        }
    }

    fn number_class_of(ty: &LowLevelType) -> crate::annotator::model::RIntClass {
        match ty {
            LowLevelType::Number(n) => n._type,
            other => panic!("expected Number, got {other:?}"),
        }
    }

    fn uchar_rint_class() -> crate::annotator::model::RIntClass {
        number_class_of(&*crate::translator::rtyper::lltypesystem::rffi::UCHAR)
    }

    #[test]
    fn const_to_llvalue_maps_rint_carriers() {
        let uchar = uchar_rint_class();
        assert_eq!(
            super::const_to_llvalue(&Constant::new(ConstValue::rint(uchar, 0))),
            LLValue::Number(uchar, 0)
        );
    }

    /// `rgc.ll_arrayclear` else-branch (`raw_memclear`) on a `rffi.UCHAR`
    /// array of length 3: items set to 7 are 0 after the helper runs.
    #[test]
    fn eval_graph_arrayclear_uchar_clears_items() {
        use crate::translator::rtyper::lltypesystem::lltype::{MallocFlavor, malloc};
        use crate::translator::rtyper::lltypesystem::rbuilder::build_ll_arrayclear_helper_graph;

        let uchar = (*crate::translator::rtyper::lltypesystem::rffi::UCHAR).clone();
        let LowLevelType::Number(number) = &uchar else {
            panic!("UCHAR is a Number, got {uchar:?}");
        };
        let array_ty = LowLevelType::Array(Box::new(Array::gc(uchar.clone())));
        let mut arrayptr =
            malloc(array_ty, Some(3), MallocFlavor::Gc, true).expect("malloc UCHAR array");
        for i in 0..3 {
            arrayptr
                .setitem(i, LowLevelValue::Number(number.clone(), 7))
                .expect("fill");
        }

        let helper = build_ll_arrayclear_helper_graph("ll_arrayclear", uchar)
            .expect("build_ll_arrayclear_helper_graph");
        let interp = Rc::new(LLInterpreter::new(fixture_typer(), false, None));
        interp
            .eval_graph(
                helper.graph.clone() as Rc<dyn Any>,
                vec![Rc::new(LowLevelValue::Ptr(Box::new(arrayptr.clone()))) as Rc<dyn Any>],
                false,
            )
            .expect("arrayclear UCHAR graph clears items");
        for i in 0..3 {
            match arrayptr.getitem(i).expect("in-bounds read") {
                LowLevelValue::Number(_, 0) => {}
                other => panic!("expected Number(_, 0) at {i}, got {other:?}"),
            }
        }
    }

    #[test]
    fn eval_graph_arrayclear_signed_clears_items() {
        use crate::translator::rtyper::lltypesystem::lltype::{MallocFlavor, malloc};
        use crate::translator::rtyper::lltypesystem::rbuilder::build_ll_arrayclear_helper_graph;

        let array_ty = LowLevelType::Array(Box::new(Array::gc(LowLevelType::Signed)));
        let mut arrayptr =
            malloc(array_ty, Some(4), MallocFlavor::Gc, true).expect("malloc Signed array");
        for i in 0..4 {
            arrayptr.setitem(i, LowLevelValue::Signed(7)).expect("fill");
        }

        let helper = build_ll_arrayclear_helper_graph("ll_arrayclear", LowLevelType::Signed)
            .expect("build_ll_arrayclear_helper_graph");
        let interp = Rc::new(LLInterpreter::new(fixture_typer(), false, None));
        interp
            .eval_graph(
                helper.graph.clone() as Rc<dyn Any>,
                vec![Rc::new(LowLevelValue::Ptr(Box::new(arrayptr.clone()))) as Rc<dyn Any>],
                false,
            )
            .expect("arrayclear Signed graph clears items");
        for i in 0..4 {
            match arrayptr.getitem(i).expect("in-bounds read") {
                LowLevelValue::Signed(0) => {}
                other => panic!("expected Signed(0) at {i}, got {other:?}"),
            }
        }
    }

    #[test]
    fn cast_primitive_char_requires_exactly_one_character() {
        let err = super::cast_primitive(
            &LowLevelType::Signed,
            Some(&LowLevelType::Char),
            &LLValue::Str("ab".into()),
            "cast_primitive",
        )
        .expect_err("Char \"ab\" → Signed");
        assert!(err.message.contains("TypeError"), "{}", err.message);
        let err = super::cast_primitive(
            &LowLevelType::Char,
            Some(&LowLevelType::Char),
            &LLValue::Str("ab".into()),
            "cast_primitive",
        )
        .expect_err("Char \"ab\" → Char");
        assert!(err.message.contains("TypeError"), "{}", err.message);
    }

    #[test]
    fn llvalue_matches_const_compares_bytestr_as_latin1() {
        assert!(super::llvalue_matches_const(
            &LLValue::Str("\u{ff}".into()),
            &ConstValue::ByteStr(vec![0xff]),
        ));
    }

    #[test]
    fn enforce_value_rejects_int128_for_signed() {
        let mut frame = dummy_frame();
        let v = Variable::named("x");
        v.set_concretetype(Some(LowLevelType::Signed));
        let err = frame
            .setvar(&Hlvalue::Variable(v.clone()), LLValue::Int128(1i128 << 100))
            .expect_err("Signed Variable + Int128");
        assert!(err.message.contains("type error"), "{}", err.message);

        let c =
            Constant::with_concretetype(ConstValue::UInt128(1u128 << 100), LowLevelType::Signed);
        let err = frame
            .getval(&Hlvalue::Constant(c))
            .expect_err("Signed Constant + UInt128");
        assert!(err.message.contains("type error"), "{}", err.message);
    }

    #[test]
    fn enforce_value_unsignedlonglonglong_accepts_uint128_only() {
        let frame = dummy_frame();
        let err = frame
            .enforce_value(Some(LowLevelType::UnsignedLongLongLong), LLValue::Int128(5))
            .expect_err("UnsignedLongLongLong + Int128");
        assert!(err.message.contains("type error"), "{}", err.message);
        let err = frame
            .enforce_value(Some(LowLevelType::UnsignedLongLongLong), LLValue::Int(5))
            .expect_err("UnsignedLongLongLong + Int");
        assert!(err.message.contains("type error"), "{}", err.message);
        let err = frame
            .enforce_value(
                Some(LowLevelType::UnsignedLongLongLong),
                LLValue::Bool(true),
            )
            .expect_err("UnsignedLongLongLong + Bool");
        assert!(err.message.contains("type error"), "{}", err.message);
        assert_eq!(
            frame
                .enforce_value(
                    Some(LowLevelType::UnsignedLongLongLong),
                    LLValue::UInt128(5),
                )
                .unwrap(),
            LLValue::UInt128(5)
        );
    }

    #[test]
    fn enforce_value_signedlonglonglong_accepts_int128_only() {
        let frame = dummy_frame();
        let err = frame
            .enforce_value(Some(LowLevelType::SignedLongLongLong), LLValue::Int(5))
            .expect_err("SignedLongLongLong + Int");
        assert!(err.message.contains("type error"), "{}", err.message);
        let err = frame
            .enforce_value(Some(LowLevelType::SignedLongLongLong), LLValue::Bool(true))
            .expect_err("SignedLongLongLong + Bool");
        assert!(err.message.contains("type error"), "{}", err.message);
        assert_eq!(
            frame
                .enforce_value(Some(LowLevelType::SignedLongLongLong), LLValue::Int128(5))
                .unwrap(),
            LLValue::Int128(5)
        );
    }

    #[test]
    fn cast_primitive_signed_minus_one_to_unsignedlonglonglong() {
        assert_eq!(
            super::cast_primitive(
                &LowLevelType::UnsignedLongLongLong,
                Some(&LowLevelType::Signed),
                &LLValue::Int(-1),
                "cast_primitive",
            )
            .unwrap(),
            LLValue::UInt128(u128::MAX)
        );
    }

    #[test]
    fn number_cast_signed_number_keeps_uint128_magnitude() {
        // `Number._cast` → `signed_int.__new__`: `ExactInt::U` above
        // `i128::MAX` is OverflowError; wrapping would pass SIGNEDCHAR.
        let err = super::number_cast(&*rffi::SIGNEDCHAR, ExactInt::U(u128::MAX))
            .expect_err("u128::MAX does not fit in SIGNEDCHAR");
        assert!(err.message.contains("OverflowError"), "{}", err.message);
        assert_eq!(
            super::number_cast(&*rffi::SIGNEDCHAR, ExactInt::I(-1)).unwrap(),
            LLValue::Number(number_class_of(&*rffi::SIGNEDCHAR), -1)
        );
        assert_eq!(
            super::number_cast(&*rffi::UCHAR, ExactInt::I(-1)).unwrap(),
            LLValue::Number(number_class_of(&*rffi::UCHAR), 255)
        );
    }

    fn forced_u64_number() -> (crate::annotator::model::RIntClass, LowLevelType) {
        let class = match crate::rlib::rarithmetic::build_int(Some("r_u64_forced"), false, 64, true)
            .unwrap_or_else(|e| panic!("{e}"))
        {
            crate::annotator::model::KnownType::RInt(c) => c,
            other => panic!("expected RInt, got {other:?}"),
        };
        let ty = crate::translator::rtyper::lltypesystem::lltype::build_number(
            Some("U64FORCED"),
            crate::annotator::model::KnownType::RInt(class),
        )
        .unwrap_or_else(|e| panic!("{e}"));
        (class, ty)
    }

    #[test]
    fn unsigned_64_forced_number_keeps_magnitude_through_llinterp() {
        let (class, ty) = forced_u64_number();
        let v = LLValue::Number(class, u64::MAX as i128);
        let stored = super::llvalue_to_lowlevel_of_type(&v, &ty, "t").unwrap();
        match &stored {
            LowLevelValue::Number(n, mag) => {
                assert_eq!(n._type, class);
                assert_eq!(*mag, u64::MAX as i128);
            }
            other => panic!("expected Number, got {other:?}"),
        }
        let back = super::lowlevel_to_llvalue(stored.clone(), "t").unwrap();
        assert_eq!(back, v);
        assert_eq!(
            super::llvalue_to_lowlevel_of_type(&back, &ty, "t").unwrap(),
            stored
        );
        assert_eq!(
            super::cast_primitive(&LowLevelType::Float, Some(&ty), &v, "cast_primitive").unwrap(),
            LLValue::Float(18446744073709551615.0f64.to_bits())
        );
    }

    #[test]
    fn float_pow128_to_signedchar_is_overflow() {
        let err = super::cast_primitive(
            &*rffi::SIGNEDCHAR,
            Some(&LowLevelType::Float),
            &LLValue::Float(2f64.powi(128).to_bits()),
            "cast_primitive",
        )
        .expect_err("Float 2**128 → SIGNEDCHAR");
        assert!(err.message.contains("OverflowError"), "{}", err.message);
    }

    #[test]
    fn enforce_value_uchar_rejects_int_out_of_range() {
        let mut frame = dummy_frame();
        let uchar = (*rffi::UCHAR).clone();
        let ushort = (*rffi::USHORT).clone();
        let uchar_c = number_class_of(&uchar);
        let ushort_c = number_class_of(&ushort);
        let v = Variable::named("x");
        v.set_concretetype(Some(uchar.clone()));
        let err = frame
            .setvar(&Hlvalue::Variable(v.clone()), LLValue::Int(300))
            .expect_err("UCHAR Variable + Int(300)");
        assert!(err.message.contains("type error"), "{}", err.message);
        let err = frame
            .setvar(&Hlvalue::Variable(v.clone()), LLValue::Int(5))
            .expect_err("UCHAR Variable + Int(5)");
        assert!(err.message.contains("type error"), "{}", err.message);
        frame
            .setvar(&Hlvalue::Variable(v.clone()), LLValue::Number(uchar_c, 5))
            .expect("UCHAR Variable + Number(uchar, 5)");
        assert_eq!(
            frame.getval(&Hlvalue::Variable(v.clone())).unwrap(),
            LLValue::Number(uchar_c, 5)
        );
        let err = frame
            .setvar(&Hlvalue::Variable(v), LLValue::Number(ushort_c, 5))
            .expect_err("UCHAR Variable + USHORT Number");
        assert!(err.message.contains("type error"), "{}", err.message);
    }

    #[test]
    fn setfield_getfield_roundtrips_uint128() {
        let body = Struct::gc(
            "u128s",
            vec![("f".into(), LowLevelType::UnsignedLongLongLong)],
        );
        let p = malloc(
            LowLevelType::Struct(Box::new(body)),
            None,
            MallocFlavor::Gc,
            true,
        )
        .expect("u128 struct");
        let mut frame = dummy_frame();
        frame
            .getoperationhandler(
                "setfield",
                &[
                    LLValue::Ptr(Box::new(p.clone())),
                    LLValue::Str("f".into()),
                    LLValue::UInt128(u128::MAX),
                ],
                None,
            )
            .expect("setfield UInt128");
        let got = frame
            .getoperationhandler(
                "getfield",
                &[LLValue::Ptr(Box::new(p)), LLValue::Str("f".into())],
                None,
            )
            .expect("getfield UInt128");
        assert_eq!(got, LLValue::UInt128(u128::MAX));
    }

    fn accented_field_ptr() -> _ptr {
        let body = Struct::gc("accented", vec![("é".into(), LowLevelType::Signed)]);
        malloc(
            LowLevelType::Struct(Box::new(body)),
            None,
            MallocFlavor::Gc,
            true,
        )
        .expect("accented struct")
    }

    fn accented_field_bytestr() -> LLValue {
        LLValue::Const(ConstValue::ByteStr("é".as_bytes().to_vec()))
    }

    fn accented_field_latin1() -> LLValue {
        LLValue::Str("é".bytes().map(|b| b as char).collect())
    }

    #[test]
    fn getfield_setfield_non_ascii_name_from_bytestr() {
        let p = accented_field_ptr();
        let mut frame = dummy_frame();
        let name = accented_field_bytestr();
        frame
            .getoperationhandler(
                "setfield",
                &[
                    LLValue::Ptr(Box::new(p.clone())),
                    name.clone(),
                    LLValue::Int(42),
                ],
                None,
            )
            .expect("setfield ByteStr é");
        let got = frame
            .getoperationhandler(
                "getfield",
                &[LLValue::Ptr(Box::new(p.clone())), name.clone()],
                None,
            )
            .expect("getfield ByteStr é");
        assert_eq!(got, LLValue::Int(42));
        let interior = frame
            .getoperationhandler("getinteriorfield", &[LLValue::Ptr(Box::new(p)), name], None)
            .expect("getinteriorfield ByteStr é");
        assert_eq!(interior, LLValue::Int(42));
    }

    #[test]
    fn getfield_setfield_non_ascii_name_from_latin1_str() {
        let p = accented_field_ptr();
        let mut frame = dummy_frame();
        let name = accented_field_latin1();
        frame
            .getoperationhandler(
                "setfield",
                &[
                    LLValue::Ptr(Box::new(p.clone())),
                    name.clone(),
                    LLValue::Int(7),
                ],
                None,
            )
            .expect("setfield latin-1 é");
        let got = frame
            .getoperationhandler("getfield", &[LLValue::Ptr(Box::new(p)), name], None)
            .expect("getfield latin-1 é");
        assert_eq!(got, LLValue::Int(7));
    }

    #[test]
    fn field_name_rejects_char_above_u00ff() {
        let err = super::field_name(&LLValue::Str("\u{100}".into()), "getfield")
            .expect_err("char above U+00FF");
        assert!(err.message.contains("names no field"), "{}", err.message);
    }

    #[test]
    fn llvalue_matches_const_compares_128bit_integers() {
        assert!(super::llvalue_matches_const(
            &LLValue::Int128(-3),
            &ConstValue::Int128(-3),
        ));
        assert!(super::llvalue_matches_const(
            &LLValue::UInt128(7),
            &ConstValue::UInt(7),
        ));
        assert!(!super::llvalue_matches_const(
            &LLValue::UInt128(7),
            &ConstValue::Int(-1),
        ));
        // Word-sized Unsigned is `LLValue::Int` of the u64 bits.
        assert!(super::llvalue_matches_const(
            &LLValue::Int(-1),
            &ConstValue::UInt(u64::MAX),
        ));
        assert!(super::llvalue_matches_const(
            &LLValue::Bool(true),
            &ConstValue::Bool(true),
        ));
        assert!(!super::llvalue_matches_const(
            &LLValue::Bool(true),
            &ConstValue::Int(1),
        ));
    }

    #[test]
    fn llvalue_matches_const_number_uses_numeric_equality() {
        let uchar = number_class_of(&*rffi::UCHAR);
        let ushort = number_class_of(&*rffi::USHORT);
        assert!(super::llvalue_matches_const(
            &LLValue::Number(uchar, 1),
            &ConstValue::Int(1),
        ));
        assert!(super::llvalue_matches_const(
            &LLValue::Number(uchar, 1),
            &ConstValue::rint(ushort, 1),
        ));
        assert!(super::llvalue_matches_const(
            &LLValue::Number(uchar, 1),
            &ConstValue::UInt(1),
        ));
        assert!(!super::llvalue_matches_const(
            &LLValue::Number(uchar, 1),
            &ConstValue::Int(2),
        ));
    }

    fn nested_struct_ptr() -> _ptr {
        let inner = Struct::new("inner", vec![("x".into(), LowLevelType::Signed)]);
        let outer = Struct::gc(
            "outer",
            vec![
                ("sub".into(), LowLevelType::Struct(Box::new(inner))),
                ("n".into(), LowLevelType::Signed),
            ],
        );
        malloc(
            LowLevelType::Struct(Box::new(outer)),
            None,
            MallocFlavor::Gc,
            true,
        )
        .expect("nested struct")
    }

    /// `LLFrame.op_getfield` / `op_getinteriorfield`: a container field or
    /// interior pointer raises AssertionError.
    #[test]
    fn getfield_and_getinteriorfield_of_container_raise() {
        for (op, expect) in [
            ("getfield", "container field"),
            ("getinteriorfield", "interior pointer"),
        ] {
            let mut frame = dummy_frame();
            let p = nested_struct_ptr();
            let err = frame
                .getoperationhandler(
                    op,
                    &[LLValue::Ptr(Box::new(p)), LLValue::Str("sub".into())],
                    None,
                )
                .expect_err(expect)
                .into_task_error();
            assert!(
                err.message.contains("AssertionError"),
                "{op}: {}",
                err.message
            );
        }
    }
}
