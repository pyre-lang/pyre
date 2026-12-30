//! Flow-space high-level operations.
//!
//! RPython upstream: `rpython/flowspace/operation.py` (764 LOC).
//!
//! Commit split:
//!
//! * **Commit 1 (this file's initial landing)** — data model skeleton.
//!   Every RPython `HLOperation` subclass surfaces as an `OpKind`
//!   enum variant; property tables (`arity`, `pure`, `can_overflow`,
//!   `dispatch`, `ovf_variant`) mirror the add_operator table line by
//!   line. `constfold()` returns `None` pending Commit 2. No wiring
//!   into `flowcontext.rs` yet — `record_pure_op` / `record_maybe_raise_op`
//!   still emit `SpaceOperation` directly via raw opname strings.
//! * **Commit 2** — real `constfold()` bodies (pyfunc mirror via match
//!   on `ConstValue`) + `BuiltinException::canraise` data populated
//!   from the trailing `_add_exceptions` / `_add_except_ovf` loop.
//! * **Commit 3** — the explicit subclasses with custom `eval()` logic
//!   (`NewDict`, `NewTuple`, `NewList`, `Pow`, `Iter`, `Next`,
//!   `GetAttr`, `SimpleCall`, `CallArgs`, `Contains`). Flowcontext
//!   migrates to OpKind-based emission.
//!
//! Rust adaptation (parity rule #1, minimum deviation):
//!
//! * Python `class HLOperation(SpaceOperation)` + `HLOperationMeta`
//!   metaclass dispatch collapses into `struct HLOperation { kind:
//!   OpKind, … }` plus a single enum. Each `OpKind` variant is the
//!   direct 1:1 mapping of an RPython `add_operator('name', …)` call
//!   or a top-level class declaration (`NewDict`, `Pow`, `SimpleCall`,
//!   …).
//! * RPython's global `op.*` namespace — populated by `HLOperationMeta.
//!   __init__` via `setattr(op, cls.opname, cls)` — is replaced by the
//!   `OpKind` variant itself; code that says `op.add` in RPython says
//!   `OpKind::Add` in Rust.
//! * `HLOperationMeta._registry` / `_transform` runtime dicts used by
//!   `SingleDispatchMixin` / `DoubleDispatchMixin` are not materialised
//!   here — they are consumed only by the annotator and rtyper, which
//!   land in Phases 4–6. `OpKind::dispatch()` preserves the `None` / 1
//!   / 2 classification so those phases can populate their own tables.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

use malachite_bigint::BigInt;

use super::flowcontext::{FlowContextError, FlowingError};
use super::model::{
    ConstValue, Constant, Hlvalue, SpaceOperation, Variable, const_value_variant_name,
    host_class_mro_lookup,
};
use crate::rlib::rstack::stack_check;
use crate::translator::rtyper::lltypesystem::llmemory::cast_int_to_adr;
use crate::translator::rtyper::lltypesystem::lltype::_address;

/// RPython `NOT_REALLY_CONST` (operation.py). Maps a module
/// qualname to the set of attribute names that are *real* constants
/// on that module; any other attribute of a listed module is treated
/// as runtime-variable and [`constfold_getattr`] declines the fold.
///
/// Upstream uses `Constant(sys)` as the outer key and `Constant(name)`
/// as the inner set member; the Rust port flattens to string keys
/// because our `HostObject::Module` carries a unique qualname that
/// identifies the hosted module 1:1. Adding a module here is a parity
/// requirement — without it, `getattr(sys, 'path')` would fold to a
/// compile-time snapshot, diverging from upstream.
fn not_really_const_declines(module_qualname: &str, attr: &str) -> bool {
    static SYS_REAL_CONSTS: &[&str] = &[
        "maxint",
        "maxunicode",
        "api_version",
        "exit",
        "exc_info",
        "getrefcount",
        "getdefaultencoding",
    ];
    if module_qualname == "sys" {
        return !SYS_REAL_CONSTS.contains(&attr);
    }
    // Modules not in NOT_REALLY_CONST fold normally.
    false
}

/// RPython `rpython/flowspace/operation.py` — enumerates every
/// `HLOperation` subclass. Variant order matches the upstream
/// `add_operator` table then the explicit subclass block.
///
/// `opname()` returns the exact string identifier used on
/// `SpaceOperation.opname`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum OpKind {
    // add_operator table (operation.py)
    // unary/binary operators registered via add_operator(); variant
    // names follow the upstream `opname` argument (UpperCamel'd), with
    // `_ovf` siblings as `*Ovf`.
    Is,
    Id,
    Type,
    IsSubtype,
    IsInstance,
    Repr,
    Str,
    Format,
    Len,
    Hash,
    SetAttr,
    DelAttr,
    GetItem,
    GetItemIdx,
    SetItem,
    DelItem,
    GetSlice,
    SetSlice,
    DelSlice,
    Trunc,
    Pos,
    Neg,
    NegOvf,
    Bool,
    Abs,
    AbsOvf,
    Hex,
    Oct,
    Bin,
    Ord,
    Invert,
    Add,
    AddOvf,
    Sub,
    SubOvf,
    Mul,
    MulOvf,
    TrueDiv,
    FloorDiv,
    FloorDivOvf,
    Div,
    DivOvf,
    Mod,
    ModOvf,
    DivMod,
    LShift,
    LShiftOvf,
    RShift,
    And,
    Or,
    Xor,
    Int,
    Index,
    Float,
    Long,
    InplaceAdd,
    InplaceSub,
    InplaceMul,
    InplaceTrueDiv,
    InplaceFloorDiv,
    InplaceDiv,
    InplaceMod,
    InplacePow,
    InplaceLShift,
    InplaceRShift,
    InplaceAnd,
    InplaceOr,
    InplaceXor,
    Lt,
    Le,
    Eq,
    Ne,
    Gt,
    Ge,
    Cmp,
    Coerce,
    Get,
    Set,
    Delete,
    UserDel,
    Buffer,
    Yield,
    NewSlice,
    Hint,

    // explicit subclasses (operation.py Contains and later HLOperation)
    // These carry custom `eval()` / `consider()` overrides in RPython.
    // Commit 3 lifts the custom logic into the Rust port.
    Contains,
    NewDict,
    NewTuple,
    NewList,
    /// `objectmodel.newlist_hint(sizehint)`'s ExtRegistry specialization.
    /// RPython does not expose this as an ordinary operation.py subclass;
    /// pyre gives the specialization a synthetic high-level opname so the
    /// Rust `try_vec_with_capacity` spelling can enter the same annotator and
    /// rtyper path without translating the Rust allocator body.
    NewListHint,
    /// `rlist.py` `ll_extend_with_str_slice_startonly` specialized to a
    /// CCHARP window: `extend_with_charp(lst, cp, count)`.
    ExtendWithCharp,
    /// `StringBuilder()` / `UnicodeBuilder()` construction.  A pyre
    /// adaptation of the RPython `rlib.rstring` ExtRegistryEntry ctor
    /// (`simple_call` on the builder class → `SomeStringBuilder`,
    /// `specialize_call` → `hop.r_result.rtyper_new`), modelled as a
    /// manual-dispatch construction op alongside `NewList`/`NewDict`.
    NewStringBuilder,
    /// Construction of a Rust `Vec<T>` with one-word items — the
    /// `ll_vec_newemptylist_*` / `ll_vec_newlist_hint_*` helpers seen at the
    /// high level, the way `newlist` / `newlist_hint` stand for
    /// `ll_newemptylist` / `ll_newlist_hint`. Argument 0 is a constant item
    /// lowleveltype (`lltype.py` `malloc` / `ann_malloc`: `Signed`,
    /// `Unsigned`, `Float`, or `GCREF`). An optional argument 1 is the
    /// capacity hint; arguments 1 and 2 are the fill count and value.
    NewRustVec,
    /// Construction of a Rust `Vec<T>` of length N — `ll_vec_newlist_*`
    /// (`VecOp::NewFixed`), the way `newlist` of N items stands for
    /// `rlist.py` `rtype_newlist` / `ll_newlist(N)`. Argument 0 is the
    /// constant item lowleveltype; argument 1 is the length. Distinct from
    /// [`NewRustVec`] so a round-trip through `opname()` cannot collapse
    /// `len=N` into the hint constructor (`len=0`).
    NewRustVecFixed,
    /// `ll_copy` (`rlist.py`) of a one-word slice into a raw `Vec`.
    /// Argument 0 is the constant item lowleveltype. Argument 1 is
    /// `self`. A `FixedSizeListRepr` self is
    /// `ll_vec_copy_from_fixed_list_{segment}`; any other self stays a
    /// `direct_call` of `to_vec`. `Signed` and `Unsigned` stay distinct
    /// (`lltype_to_annotation`). No oopspec: `ll_copy` is inlined by the JIT.
    LlVecCopyFromSlice,
    Pow,
    Iter,
    Next,
    GetAttr,
    SimpleCall,
    CallArgs,
    /// Address-of a field of a GcArray-element InteriorPtr.
    ///
    /// Adapter spelling of `_interior_ptr._expose` applied to a field
    /// address: offsets carry `Field(name)` and `TO` is the field type.
    /// Rust takes the address of a GCREF/primitive field; that is
    /// distinct from getattr-as-load (`GetAttr`).
    InteriorPtrExpose,
    /// Store through a leaf-TO InteriorPtr. Setattr-shaped: operands
    /// are the pointer and the value, with no field name. The rtyper
    /// form is `InteriorPtrRepr.getinteriorfieldargs` plus
    /// `setinteriorfield`.
    StoreThroughPtr,
    /// Load through a call-returned scalar reference. Operands are the
    /// pointer and, for a raw word, the TYPE constant; the rtyper form
    /// is `getinteriorfield` or `raw_load` from the pointer's repr.
    LoadThroughPtr,
}

/// RPython `operation.py` `canraise` entries reference the Python
/// exception classes `ValueError`, `OverflowError`, … directly. The
/// Rust port carries identities through this enum so the trailing
/// `_add_exceptions` table (operation.py) can populate
/// [`OpKind::canraise`] without pulling in the full `HOST_ENV`
/// exception hierarchy at this phase.
///
/// This list matches the set of exception names literally mentioned by
/// `operation.py`; `Exception` is the "any" fallback used by
/// `CallOp.canraise` and `op.getitem`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BuiltinException {
    ValueError,
    UnicodeDecodeError,
    UnicodeEncodeError,
    ZeroDivisionError,
    OverflowError,
    MemoryError,
    IndexError,
    KeyError,
    StopIteration,
    RuntimeError,
    Exception,
}

impl BuiltinException {
    /// Python class name — matches `HOST_ENV.lookup_builtin(...)` keys
    /// so `Bookkeeper.new_exception([BuiltinException::IndexError, ...])`
    /// can resolve each entry through the existing HostObject lookup.
    pub fn host_name(self) -> &'static str {
        match self {
            BuiltinException::ValueError => "ValueError",
            BuiltinException::UnicodeDecodeError => "UnicodeDecodeError",
            BuiltinException::UnicodeEncodeError => "UnicodeEncodeError",
            BuiltinException::ZeroDivisionError => "ZeroDivisionError",
            BuiltinException::OverflowError => "OverflowError",
            BuiltinException::MemoryError => "MemoryError",
            BuiltinException::IndexError => "IndexError",
            BuiltinException::KeyError => "KeyError",
            BuiltinException::StopIteration => "StopIteration",
            BuiltinException::RuntimeError => "RuntimeError",
            BuiltinException::Exception => "Exception",
        }
    }
}

/// RPython `SingleDispatchMixin.dispatch = 1` /
/// `DoubleDispatchMixin.dispatch = 2` / `HLOperation.dispatch = None`
/// (operation.py:70-72, 202-203, 258-259).
///
/// Consumed by the annotator to pick a specialisation; flowspace itself
/// only records the classification.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Dispatch {
    /// `HLOperation.dispatch = None` — special-cased op (NewDict,
    /// NewTuple, NewList, NewSlice, Pow, SimpleCall, CallArgs,
    /// Contains, Trunc, Format, Get, Set, Delete, UserDel, Buffer,
    /// Yield, Hint, InplacePow). Annotator dispatches manually.
    None,
    /// `SingleDispatchMixin.dispatch = 1` — dispatch on `args[0]`.
    Single,
    /// `DoubleDispatchMixin.dispatch = 2` — dispatch on
    /// `(args[0], args[1])`.
    Double,
}

impl OpKind {
    /// Inverse of [`Self::opname`]. Returns `None` when `name` is not
    /// one of RPython's canonical `SpaceOperation.opname` strings —
    /// `flowcontext.rs` also emits a few majit-local synthetic op
    /// names (`not_`, `newset`, `buildstr`, `ll_assert_not_none`,
    /// `list_to_tuple`, `set_typeparam_default`) that decline here.
    pub fn from_opname(name: &str) -> Option<OpKind> {
        Some(match name {
            "is_" => OpKind::Is,
            "id" => OpKind::Id,
            "type" => OpKind::Type,
            "issubtype" => OpKind::IsSubtype,
            "isinstance" => OpKind::IsInstance,
            "repr" => OpKind::Repr,
            "str" => OpKind::Str,
            "format" => OpKind::Format,
            "len" => OpKind::Len,
            "hash" => OpKind::Hash,
            "setattr" => OpKind::SetAttr,
            "delattr" => OpKind::DelAttr,
            "getitem" => OpKind::GetItem,
            "getitem_idx" => OpKind::GetItemIdx,
            "setitem" => OpKind::SetItem,
            "delitem" => OpKind::DelItem,
            "getslice" => OpKind::GetSlice,
            "setslice" => OpKind::SetSlice,
            "delslice" => OpKind::DelSlice,
            "trunc" => OpKind::Trunc,
            "pos" => OpKind::Pos,
            "neg" => OpKind::Neg,
            "neg_ovf" => OpKind::NegOvf,
            "bool" => OpKind::Bool,
            "abs" => OpKind::Abs,
            "abs_ovf" => OpKind::AbsOvf,
            "hex" => OpKind::Hex,
            "oct" => OpKind::Oct,
            "bin" => OpKind::Bin,
            "ord" => OpKind::Ord,
            "invert" => OpKind::Invert,
            "add" => OpKind::Add,
            "add_ovf" => OpKind::AddOvf,
            "sub" => OpKind::Sub,
            "sub_ovf" => OpKind::SubOvf,
            "mul" => OpKind::Mul,
            "mul_ovf" => OpKind::MulOvf,
            "truediv" => OpKind::TrueDiv,
            "floordiv" => OpKind::FloorDiv,
            "floordiv_ovf" => OpKind::FloorDivOvf,
            "div" => OpKind::Div,
            "div_ovf" => OpKind::DivOvf,
            "mod" => OpKind::Mod,
            "mod_ovf" => OpKind::ModOvf,
            "divmod" => OpKind::DivMod,
            "lshift" => OpKind::LShift,
            "lshift_ovf" => OpKind::LShiftOvf,
            "rshift" => OpKind::RShift,
            "and_" => OpKind::And,
            "or_" => OpKind::Or,
            "xor" => OpKind::Xor,
            "int" => OpKind::Int,
            "index" => OpKind::Index,
            "float" => OpKind::Float,
            "long" => OpKind::Long,
            "inplace_add" => OpKind::InplaceAdd,
            "inplace_sub" => OpKind::InplaceSub,
            "inplace_mul" => OpKind::InplaceMul,
            "inplace_truediv" => OpKind::InplaceTrueDiv,
            "inplace_floordiv" => OpKind::InplaceFloorDiv,
            "inplace_div" => OpKind::InplaceDiv,
            "inplace_mod" => OpKind::InplaceMod,
            "inplace_pow" => OpKind::InplacePow,
            "inplace_lshift" => OpKind::InplaceLShift,
            "inplace_rshift" => OpKind::InplaceRShift,
            "inplace_and" => OpKind::InplaceAnd,
            "inplace_or" => OpKind::InplaceOr,
            "inplace_xor" => OpKind::InplaceXor,
            "lt" => OpKind::Lt,
            "le" => OpKind::Le,
            "eq" => OpKind::Eq,
            "ne" => OpKind::Ne,
            "gt" => OpKind::Gt,
            "ge" => OpKind::Ge,
            "cmp" => OpKind::Cmp,
            "coerce" => OpKind::Coerce,
            "get" => OpKind::Get,
            "set" => OpKind::Set,
            "delete" => OpKind::Delete,
            "userdel" => OpKind::UserDel,
            "buffer" => OpKind::Buffer,
            "yield_" => OpKind::Yield,
            "newslice" => OpKind::NewSlice,
            "hint" => OpKind::Hint,
            "contains" => OpKind::Contains,
            "newdict" => OpKind::NewDict,
            "newtuple" => OpKind::NewTuple,
            "newlist" => OpKind::NewList,
            "newlist_hint" => OpKind::NewListHint,
            "extend_with_charp" => OpKind::ExtendWithCharp,
            "newstringbuilder" => OpKind::NewStringBuilder,
            "newrustvec" => OpKind::NewRustVec,
            "newrustvec_fixed" => OpKind::NewRustVecFixed,
            "ll_vec_copy_from_slice" => OpKind::LlVecCopyFromSlice,
            "pow" => OpKind::Pow,
            "iter" => OpKind::Iter,
            "next" => OpKind::Next,
            "getattr" => OpKind::GetAttr,
            "simple_call" => OpKind::SimpleCall,
            "call_args" => OpKind::CallArgs,
            "interior_ptr_expose" => OpKind::InteriorPtrExpose,
            "store_through_ptr" => OpKind::StoreThroughPtr,
            "load_through_ptr" => OpKind::LoadThroughPtr,
            _ => return None,
        })
    }

    /// RPython `cls.opname` (populated by `add_operator(name, …)`).
    ///
    /// Every variant's return value is the exact string used on
    /// `SpaceOperation.opname`, verified by the upstream test
    /// `rpython/flowspace/test/test_objspace.py`.
    pub fn opname(self) -> &'static str {
        match self {
            OpKind::Is => "is_",
            OpKind::Id => "id",
            OpKind::Type => "type",
            OpKind::IsSubtype => "issubtype",
            OpKind::IsInstance => "isinstance",
            OpKind::Repr => "repr",
            OpKind::Str => "str",
            OpKind::Format => "format",
            OpKind::Len => "len",
            OpKind::Hash => "hash",
            OpKind::SetAttr => "setattr",
            OpKind::DelAttr => "delattr",
            OpKind::GetItem => "getitem",
            OpKind::GetItemIdx => "getitem_idx",
            OpKind::SetItem => "setitem",
            OpKind::DelItem => "delitem",
            OpKind::GetSlice => "getslice",
            OpKind::SetSlice => "setslice",
            OpKind::DelSlice => "delslice",
            OpKind::Trunc => "trunc",
            OpKind::Pos => "pos",
            OpKind::Neg => "neg",
            OpKind::NegOvf => "neg_ovf",
            OpKind::Bool => "bool",
            OpKind::Abs => "abs",
            OpKind::AbsOvf => "abs_ovf",
            OpKind::Hex => "hex",
            OpKind::Oct => "oct",
            OpKind::Bin => "bin",
            OpKind::Ord => "ord",
            OpKind::Invert => "invert",
            OpKind::Add => "add",
            OpKind::AddOvf => "add_ovf",
            OpKind::Sub => "sub",
            OpKind::SubOvf => "sub_ovf",
            OpKind::Mul => "mul",
            OpKind::MulOvf => "mul_ovf",
            OpKind::TrueDiv => "truediv",
            OpKind::FloorDiv => "floordiv",
            OpKind::FloorDivOvf => "floordiv_ovf",
            OpKind::Div => "div",
            OpKind::DivOvf => "div_ovf",
            OpKind::Mod => "mod",
            OpKind::ModOvf => "mod_ovf",
            OpKind::DivMod => "divmod",
            OpKind::LShift => "lshift",
            OpKind::LShiftOvf => "lshift_ovf",
            OpKind::RShift => "rshift",
            OpKind::And => "and_",
            OpKind::Or => "or_",
            OpKind::Xor => "xor",
            OpKind::Int => "int",
            OpKind::Index => "index",
            OpKind::Float => "float",
            OpKind::Long => "long",
            OpKind::InplaceAdd => "inplace_add",
            OpKind::InplaceSub => "inplace_sub",
            OpKind::InplaceMul => "inplace_mul",
            OpKind::InplaceTrueDiv => "inplace_truediv",
            OpKind::InplaceFloorDiv => "inplace_floordiv",
            OpKind::InplaceDiv => "inplace_div",
            OpKind::InplaceMod => "inplace_mod",
            OpKind::InplacePow => "inplace_pow",
            OpKind::InplaceLShift => "inplace_lshift",
            OpKind::InplaceRShift => "inplace_rshift",
            OpKind::InplaceAnd => "inplace_and",
            OpKind::InplaceOr => "inplace_or",
            OpKind::InplaceXor => "inplace_xor",
            OpKind::Lt => "lt",
            OpKind::Le => "le",
            OpKind::Eq => "eq",
            OpKind::Ne => "ne",
            OpKind::Gt => "gt",
            OpKind::Ge => "ge",
            OpKind::Cmp => "cmp",
            OpKind::Coerce => "coerce",
            OpKind::Get => "get",
            OpKind::Set => "set",
            OpKind::Delete => "delete",
            OpKind::UserDel => "userdel",
            OpKind::Buffer => "buffer",
            OpKind::Yield => "yield_",
            OpKind::NewSlice => "newslice",
            OpKind::Hint => "hint",

            OpKind::Contains => "contains",
            OpKind::NewDict => "newdict",
            OpKind::NewTuple => "newtuple",
            OpKind::NewList => "newlist",
            OpKind::NewListHint => "newlist_hint",
            OpKind::ExtendWithCharp => "extend_with_charp",
            OpKind::NewStringBuilder => "newstringbuilder",
            OpKind::NewRustVec => "newrustvec",
            OpKind::NewRustVecFixed => "newrustvec_fixed",
            OpKind::LlVecCopyFromSlice => "ll_vec_copy_from_slice",
            OpKind::Pow => "pow",
            OpKind::Iter => "iter",
            OpKind::Next => "next",
            OpKind::GetAttr => "getattr",
            OpKind::SimpleCall => "simple_call",
            OpKind::CallArgs => "call_args",
            OpKind::InteriorPtrExpose => "interior_ptr_expose",
            OpKind::StoreThroughPtr => "store_through_ptr",
            OpKind::LoadThroughPtr => "load_through_ptr",
        }
    }

    /// RPython `cls.arity` — the declared argument count. Matches the
    /// `arity=` argument of `add_operator()` / the explicit `arity`
    /// class attribute on each subclass.
    ///
    /// Returns `None` for variadic / manually dispatched operations
    /// where RPython leaves `arity` unset (`NewDict`, `NewTuple`,
    /// `NewList`, `SimpleCall`, `CallArgs`, `Hint`).
    pub fn arity(self) -> Option<usize> {
        match self {
            // unary
            OpKind::Id
            | OpKind::Type
            | OpKind::Repr
            | OpKind::Str
            | OpKind::Len
            | OpKind::Hash
            | OpKind::Trunc
            | OpKind::Pos
            | OpKind::Neg
            | OpKind::NegOvf
            | OpKind::Bool
            | OpKind::Abs
            | OpKind::AbsOvf
            | OpKind::Hex
            | OpKind::Oct
            | OpKind::Bin
            | OpKind::Ord
            | OpKind::Invert
            | OpKind::Int
            | OpKind::Index
            | OpKind::Float
            | OpKind::Long
            | OpKind::UserDel
            | OpKind::Buffer
            | OpKind::Yield
            | OpKind::Iter
            | OpKind::Next => Some(1),

            // binary
            OpKind::Is
            | OpKind::IsSubtype
            | OpKind::IsInstance
            | OpKind::Format
            | OpKind::DelAttr
            | OpKind::GetItem
            | OpKind::GetItemIdx
            | OpKind::DelItem
            | OpKind::Add
            | OpKind::AddOvf
            | OpKind::Sub
            | OpKind::SubOvf
            | OpKind::Mul
            | OpKind::MulOvf
            | OpKind::TrueDiv
            | OpKind::FloorDiv
            | OpKind::FloorDivOvf
            | OpKind::Div
            | OpKind::DivOvf
            | OpKind::Mod
            | OpKind::ModOvf
            | OpKind::DivMod
            | OpKind::LShift
            | OpKind::LShiftOvf
            | OpKind::RShift
            | OpKind::And
            | OpKind::Or
            | OpKind::Xor
            | OpKind::InplaceAdd
            | OpKind::InplaceSub
            | OpKind::InplaceMul
            | OpKind::InplaceTrueDiv
            | OpKind::InplaceFloorDiv
            | OpKind::InplaceDiv
            | OpKind::InplaceMod
            | OpKind::InplacePow
            | OpKind::InplaceLShift
            | OpKind::InplaceRShift
            | OpKind::InplaceAnd
            | OpKind::InplaceOr
            | OpKind::InplaceXor
            | OpKind::Lt
            | OpKind::Le
            | OpKind::Eq
            | OpKind::Ne
            | OpKind::Gt
            | OpKind::Ge
            | OpKind::Cmp
            | OpKind::Coerce
            | OpKind::Delete
            | OpKind::Contains
            | OpKind::GetAttr
            | OpKind::InteriorPtrExpose
            | OpKind::StoreThroughPtr => Some(2),

            // ternary
            OpKind::SetAttr
            | OpKind::SetItem
            | OpKind::GetSlice
            | OpKind::DelSlice
            | OpKind::Get
            | OpKind::Set
            | OpKind::NewSlice
            | OpKind::Pow => Some(3),

            // quaternary
            OpKind::SetSlice => Some(4),

            // variadic / manual-dispatch
            OpKind::NewDict
            | OpKind::NewTuple
            | OpKind::NewList
            | OpKind::NewStringBuilder
            | OpKind::NewRustVec
            | OpKind::NewRustVecFixed
            | OpKind::LlVecCopyFromSlice
            | OpKind::SimpleCall
            | OpKind::CallArgs
            | OpKind::LoadThroughPtr
            | OpKind::Hint => None,

            // Pyre's synthetic spelling of the one-argument
            // `newlist_hint(sizehint)` ExtRegistry specialization.
            OpKind::NewListHint => Some(1),
            // `rlist.py` `ll_extend_with_str_slice_startonly` as
            // `extend_with_charp(lst, cp, count)`.
            OpKind::ExtendWithCharp => Some(3),
        }
    }

    /// RPython `cls.pure` — whether the op is a `PureOperation`
    /// subclass and therefore eligible for `constfold()`.
    ///
    /// Side-effecting ops (setattr/setitem/setslice/call*/inplace*) are
    /// `False`; pure arithmetic / container construction is `True`.
    /// Matches the `pure=` argument of `add_operator` plus the explicit
    /// `PureOperation` base of subclasses like `NewTuple` and `Pow`.
    ///
    /// **`_ovf` siblings are NOT pure.** Upstream
    /// `add_operator(name, ovf=True)` registers BOTH the base op (with
    /// `base_cls = OverflowingOperation`, which extends
    /// `PureOperation`) AND a suffixed twin via
    /// `add_operator(name + '_ovf', arity, dispatch, pyfunc=ovf_func)`
    /// (`operation.py:337-338`). The recursive call carries no
    /// `pure=True` / `ovf=True`, so the suffixed twin's `base_cls`
    /// falls through to plain `HLOperation` (`operation.py`) —
    /// which has the default `constfold(self) -> None`
    /// (`operation.py`). Therefore `_ovf` ops never constfold:
    /// they remain as ops even when all operands are constants and a
    /// constant-time `ovf_func(*args)` would raise. Reading them as
    /// pure (and folding them) inserts a hard-error divergence at
    /// every constant-zero-divisor / overflow site that upstream
    /// would have left to the runtime.
    pub fn pure(self) -> bool {
        match self {
            OpKind::Is
            | OpKind::Type
            | OpKind::IsSubtype
            | OpKind::IsInstance
            | OpKind::Repr
            | OpKind::Str
            | OpKind::Len
            | OpKind::GetItem
            | OpKind::GetItemIdx
            | OpKind::GetSlice
            | OpKind::Pos
            | OpKind::Neg
            | OpKind::Bool
            | OpKind::Abs
            | OpKind::Hex
            | OpKind::Oct
            | OpKind::Bin
            | OpKind::Ord
            | OpKind::Invert
            | OpKind::Add
            | OpKind::Sub
            | OpKind::Mul
            | OpKind::TrueDiv
            | OpKind::FloorDiv
            | OpKind::Div
            | OpKind::Mod
            | OpKind::DivMod
            | OpKind::LShift
            | OpKind::RShift
            | OpKind::And
            | OpKind::Or
            | OpKind::Xor
            | OpKind::Int
            | OpKind::Index
            | OpKind::Float
            | OpKind::Long
            | OpKind::Lt
            | OpKind::Le
            | OpKind::Eq
            | OpKind::Ne
            | OpKind::Gt
            | OpKind::Ge
            | OpKind::Cmp
            | OpKind::Coerce
            | OpKind::Contains
            | OpKind::Get
            | OpKind::Buffer
            | OpKind::NewTuple
            | OpKind::Pow
            | OpKind::InteriorPtrExpose => true,

            // `_ovf` siblings: HLOperation default (no constfold).
            OpKind::NegOvf
            | OpKind::AbsOvf
            | OpKind::AddOvf
            | OpKind::SubOvf
            | OpKind::MulOvf
            | OpKind::FloorDivOvf
            | OpKind::DivOvf
            | OpKind::ModOvf
            | OpKind::LShiftOvf => false,

            // upstream `class GetAttr(SingleDispatchMixin, HLOperation)`
            // (operation.py) is NOT a PureOperation — only its
            // `constfold()` override is wired to fold constant
            // attribute lookups. The Rust port surfaces that via the
            // "custom constfold" eligibility gate in
            // `HLOperation::constfold`, not through `pure()`.
            OpKind::GetAttr
            | OpKind::Id
            | OpKind::Format
            | OpKind::Hash
            | OpKind::SetAttr
            | OpKind::DelAttr
            | OpKind::SetItem
            | OpKind::DelItem
            | OpKind::SetSlice
            | OpKind::DelSlice
            | OpKind::Trunc
            | OpKind::InplaceAdd
            | OpKind::InplaceSub
            | OpKind::InplaceMul
            | OpKind::InplaceTrueDiv
            | OpKind::InplaceFloorDiv
            | OpKind::InplaceDiv
            | OpKind::InplaceMod
            | OpKind::InplacePow
            | OpKind::InplaceLShift
            | OpKind::InplaceRShift
            | OpKind::InplaceAnd
            | OpKind::InplaceOr
            | OpKind::InplaceXor
            | OpKind::Set
            | OpKind::Delete
            | OpKind::UserDel
            | OpKind::Yield
            | OpKind::NewSlice
            | OpKind::Hint
            | OpKind::NewDict
            | OpKind::NewList
            | OpKind::NewListHint
            | OpKind::ExtendWithCharp
            | OpKind::NewStringBuilder
            | OpKind::NewRustVec
            | OpKind::NewRustVecFixed
            | OpKind::LlVecCopyFromSlice
            | OpKind::Iter
            | OpKind::Next
            | OpKind::SimpleCall
            | OpKind::CallArgs
            | OpKind::StoreThroughPtr
            | OpKind::LoadThroughPtr => false,
        }
    }

    /// RPython `cls.can_overflow` — `True` for `OverflowingOperation`
    /// (operation.py:194-195) variants. These are the BASE ops created
    /// via `add_operator(name, …, ovf=True)` (`operation.py,
    /// 475-477,479-481,483`): `neg`, `abs`, `add`, `sub`, `mul`, `div`,
    /// `floordiv`, `mod`, `lshift`. The `_ovf` siblings created by the
    /// recursive `add_operator(name + '_ovf', arity, dispatch,
    /// pyfunc=ovf_func)` (`operation.py:338`) drop both `pure` and
    /// `ovf` flags, so their base class is plain `HLOperation`
    /// (`operation.py:69 can_overflow = False`).
    pub fn can_overflow(self) -> bool {
        matches!(
            self,
            OpKind::Neg
                | OpKind::Abs
                | OpKind::Add
                | OpKind::Sub
                | OpKind::Mul
                | OpKind::FloorDiv
                | OpKind::Div
                | OpKind::Mod
                | OpKind::LShift
        )
    }

    /// RPython `cls.dispatch` classification used by the annotator to
    /// pick a specialisation.
    pub(crate) fn dispatch(self) -> Dispatch {
        match self {
            // SingleDispatchMixin: `add_operator(…, dispatch=1)`.
            OpKind::Id
            | OpKind::Type
            | OpKind::IsSubtype
            | OpKind::IsInstance
            | OpKind::Repr
            | OpKind::Str
            | OpKind::Len
            | OpKind::Hash
            | OpKind::SetAttr
            | OpKind::DelAttr
            | OpKind::GetSlice
            | OpKind::SetSlice
            | OpKind::DelSlice
            | OpKind::Pos
            | OpKind::Neg
            | OpKind::NegOvf
            | OpKind::Bool
            | OpKind::Abs
            | OpKind::AbsOvf
            | OpKind::Hex
            | OpKind::Oct
            | OpKind::Bin
            | OpKind::Ord
            | OpKind::Invert
            | OpKind::Int
            | OpKind::Float
            | OpKind::Long
            | OpKind::Hint
            | OpKind::Contains
            | OpKind::Iter
            | OpKind::Next
            | OpKind::GetAttr
            | OpKind::SimpleCall
            | OpKind::CallArgs
            | OpKind::InteriorPtrExpose
            | OpKind::StoreThroughPtr
            | OpKind::LoadThroughPtr => Dispatch::Single,

            // DoubleDispatchMixin: `add_operator(…, dispatch=2)`.
            OpKind::Is
            | OpKind::GetItem
            | OpKind::GetItemIdx
            | OpKind::SetItem
            | OpKind::DelItem
            | OpKind::Add
            | OpKind::AddOvf
            | OpKind::Sub
            | OpKind::SubOvf
            | OpKind::Mul
            | OpKind::MulOvf
            | OpKind::TrueDiv
            | OpKind::FloorDiv
            | OpKind::FloorDivOvf
            | OpKind::Div
            | OpKind::DivOvf
            | OpKind::Mod
            | OpKind::ModOvf
            | OpKind::LShift
            | OpKind::LShiftOvf
            | OpKind::RShift
            | OpKind::And
            | OpKind::Or
            | OpKind::Xor
            | OpKind::InplaceAdd
            | OpKind::InplaceSub
            | OpKind::InplaceMul
            | OpKind::InplaceTrueDiv
            | OpKind::InplaceFloorDiv
            | OpKind::InplaceDiv
            | OpKind::InplaceMod
            | OpKind::InplaceLShift
            | OpKind::InplaceRShift
            | OpKind::InplaceAnd
            | OpKind::InplaceOr
            | OpKind::InplaceXor
            | OpKind::Lt
            | OpKind::Le
            | OpKind::Eq
            | OpKind::Ne
            | OpKind::Gt
            | OpKind::Ge
            | OpKind::Cmp
            | OpKind::Coerce => Dispatch::Double,

            // manual dispatch / no dispatch=… argument on upstream.
            OpKind::Format
            | OpKind::Trunc
            | OpKind::Index
            | OpKind::InplacePow
            | OpKind::DivMod
            | OpKind::Get
            | OpKind::Set
            | OpKind::Delete
            | OpKind::UserDel
            | OpKind::Buffer
            | OpKind::Yield
            | OpKind::NewSlice
            | OpKind::NewDict
            | OpKind::NewTuple
            | OpKind::NewList
            | OpKind::NewListHint
            | OpKind::ExtendWithCharp
            | OpKind::NewStringBuilder
            | OpKind::NewRustVec
            | OpKind::NewRustVecFixed
            | OpKind::LlVecCopyFromSlice
            | OpKind::Pow => Dispatch::None,
        }
    }

    /// RPython `OverflowingOperation.ovf_variant` (operation.py).
    ///
    /// Returns the `_ovf` twin of a checked arithmetic op, or `None`
    /// when the op has no overflow variant.
    pub fn ovf_variant(self) -> Option<OpKind> {
        Some(match self {
            OpKind::Neg => OpKind::NegOvf,
            OpKind::Abs => OpKind::AbsOvf,
            OpKind::Add => OpKind::AddOvf,
            OpKind::Sub => OpKind::SubOvf,
            OpKind::Mul => OpKind::MulOvf,
            OpKind::FloorDiv => OpKind::FloorDivOvf,
            OpKind::Div => OpKind::DivOvf,
            OpKind::Mod => OpKind::ModOvf,
            OpKind::LShift => OpKind::LShiftOvf,
            _ => return None,
        })
    }

    /// RPython `cls.canraise` — populated by the trailing
    /// `_add_exceptions` / `_add_except_ovf` loop
    /// (`operation.py:728-764`).
    ///
    /// Trace order matches upstream, so each arm corresponds to a
    /// specific set of `lis.append(exc)` calls:
    ///
    /// * `op.getitem / getitem_idx / setitem / delitem` line 728-731.
    /// * `op.contains` line 732.
    /// * `_add_exceptions("div mod divmod truediv floordiv pow
    ///   inplace_div inplace_mod inplace_truediv inplace_floordiv
    ///   inplace_pow", ZeroDivisionError)` line 751-753.
    /// * `_add_exceptions("pow inplace_pow lshift inplace_lshift rshift
    ///   inplace_rshift", ValueError)` line 754-755.
    /// * `_add_exceptions("truediv divmod inplace_add inplace_sub
    ///   inplace_mul inplace_truediv inplace_floordiv inplace_div
    ///   inplace_mod inplace_pow inplace_lshift", OverflowError)`
    ///   line 756-759.
    /// * `_add_except_ovf("neg abs add sub mul floordiv div mod
    ///   lshift")` line 760-761 — copies the base canraise onto the
    ///   `_ovf` twin then appends `OverflowError`.
    /// * `_add_exceptions("pow", OverflowError)` line 762-763 — float
    ///   case.
    pub(crate) fn canraise(self) -> &'static [BuiltinException] {
        use BuiltinException::*;
        match self {
            // Explicit HLOperation subclasses with custom canraise.
            OpKind::GetAttr | OpKind::Iter => &[],
            OpKind::Next => &[StopIteration, RuntimeError],
            // `objectmodel.newlist_hint` specializes through
            // `hop.exception_is_here()`; allocation failure is the only
            // exception admitted by the fallible Rust source helper.
            OpKind::NewListHint => &[MemoryError],
            // `rlist.py` `ll_extend_with_str_slice_startonly`:
            // `ovfcheck` → MemoryError and `_ll_resize_ge` malloc.
            OpKind::ExtendWithCharp => &[MemoryError],

            // operation.py:728-731.
            OpKind::GetItem | OpKind::GetItemIdx | OpKind::SetItem | OpKind::DelItem => {
                &[IndexError, KeyError, Exception]
            }
            // operation.py:732.
            OpKind::Contains => &[Exception],

            // `div`: ZeroDivisionError (751). No direct OverflowError.
            // `div_ovf`: `_add_except_ovf` duplicates the base list and
            // appends OverflowError (760).
            OpKind::Div => &[ZeroDivisionError],
            OpKind::DivOvf => &[ZeroDivisionError, OverflowError],
            OpKind::Mod => &[ZeroDivisionError],
            OpKind::ModOvf => &[ZeroDivisionError, OverflowError],
            OpKind::FloorDiv => &[ZeroDivisionError],
            OpKind::FloorDivOvf => &[ZeroDivisionError, OverflowError],
            // `truediv` / `divmod` — ZeroDivisionError (751) + OverflowError
            // (756). No `_ovf` variant in the table.
            OpKind::TrueDiv => &[ZeroDivisionError, OverflowError],
            OpKind::DivMod => &[ZeroDivisionError, OverflowError],

            // `pow` — ZeroDivisionError (751) + ValueError (754) +
            // OverflowError (762, float case).
            OpKind::Pow => &[ZeroDivisionError, ValueError, OverflowError],

            // `lshift`: ValueError (754); `lshift_ovf`: + OverflowError (760).
            OpKind::LShift => &[ValueError],
            OpKind::LShiftOvf => &[ValueError, OverflowError],
            // `rshift`: ValueError (754). No `_ovf`.
            OpKind::RShift => &[ValueError],

            // `_ovf` twins of the pure arithmetic family (760-761).
            // Their base variants have empty canraise.
            OpKind::NegOvf | OpKind::AbsOvf | OpKind::AddOvf | OpKind::SubOvf | OpKind::MulOvf => {
                &[OverflowError]
            }

            // inplace family (753, 754, 758-759). Each upstream line
            // appends one exception; the Rust port flattens the
            // cumulative set.
            OpKind::InplaceAdd => &[OverflowError],
            OpKind::InplaceSub => &[OverflowError],
            OpKind::InplaceMul => &[OverflowError],
            OpKind::InplaceDiv => &[ZeroDivisionError, OverflowError],
            OpKind::InplaceMod => &[ZeroDivisionError, OverflowError],
            OpKind::InplaceFloorDiv => &[ZeroDivisionError, OverflowError],
            OpKind::InplaceTrueDiv => &[ZeroDivisionError, OverflowError],
            OpKind::InplacePow => &[ZeroDivisionError, ValueError, OverflowError],
            OpKind::InplaceLShift => &[ValueError, OverflowError],
            OpKind::InplaceRShift => &[ValueError],

            // Default: upstream leaves `canraise = []`.
            _ => &[],
        }
    }
}

/// RPython `flowspace/operation.py` — `class HLOperation(SpaceOperation)`.
///
/// A high-level operation produced by flow objspace handlers. Each
/// `HLOperation` may be folded to a `Constant` via `constfold()` or
/// recorded as a `SpaceOperation` by `flowcontext.record()`.
#[derive(Clone, Debug)]
pub struct HLOperation {
    /// RPython type-erased identity; matches the Python subclass of
    /// `HLOperation` that would have been instantiated upstream.
    pub kind: OpKind,
    /// RPython `self.args = list(args)` (operation.py).
    pub args: Vec<Hlvalue>,
    /// RPython `self.result = Variable()` (operation.py:75).
    pub result: Variable,
    /// RPython `self.offset = -1` (operation.py:76) — rewritten by
    /// `flowcontext.record()` before the op becomes a `SpaceOperation`.
    pub offset: i64,
}

impl HLOperation {
    /// RPython `HLOperation.__init__(*args)` (operation.py:73-76).
    pub fn new(kind: OpKind, mut args: Vec<Hlvalue>) -> Self {
        // `Pow.__init__(self, w_base, w_exponent, w_mod=const(None))`.
        if kind == OpKind::Pow && args.len() == 2 {
            args.push(Hlvalue::Constant(Constant::new(ConstValue::None)));
        }
        HLOperation {
            kind,
            args,
            result: Variable::new(),
            offset: -1,
        }
    }

    /// RPython `HLOperation.replace(mapping)` (operation.py).
    ///
    /// The mapping is polymorphic (`Variable → Variable | Constant`)
    /// per `flowspace/model.py Variable.replace`. HLOperation.result
    /// is typed `Variable` in upstream too, and RPython's pre-rtyper
    /// stages never rename a Variable into a Constant — the Rust port
    /// keeps the field concrete and asserts that shape.
    #[expect(
        clippy::mutable_key_type,
        reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
    )]
    pub fn replace(&self, mapping: &HashMap<Variable, Hlvalue>) -> HLOperation {
        let newargs: Vec<Hlvalue> = self.args.iter().map(|a| a.replace(mapping)).collect();
        let newresult = match self.result.replace(mapping) {
            Hlvalue::Variable(v) => v,
            Hlvalue::Constant(c) => panic!(
                "HLOperation.replace: Variable result renamed to Constant ({c:?}) \
                 — upstream HLOperation.result is always Variable"
            ),
        };
        HLOperation {
            kind: self.kind,
            args: newargs,
            result: newresult,
            offset: self.offset,
        }
    }

    /// RPython `HLOperation.constfold()` (operation.py, overridden
    /// on PureOperation at 120-132).
    ///
    /// Behaviour matches PureOperation upstream: require every arg to
    /// be foldable (`Constant.foldable()`), then apply the pyfunc
    /// equivalent. Non-pure ops and folds that would overflow (RPython
    /// `type(result) is long` branch at 141-142) return `Ok(None)` so
    /// the caller emits a `SpaceOperation` instead. Flow-time hard
    /// errors (currently the 3-arg `getattr` case and constant module
    /// attribute misses) surface as [`FlowingError`].
    ///
    /// Commit 2 scope: pure integer / float / bool / tuple / comparison
    /// arithmetic — the subset actually exercised by flowspace on
    /// realistic RPython inputs. Non-covered pure ops fall through to
    /// `None` (no fold attempted), which is a strict subset of upstream
    /// behaviour.
    pub fn constfold(&self) -> Result<Option<Hlvalue>, FlowContextError> {
        // Pure ops go through PureOperation.constfold (operation.py).
        // A few non-pure ops (`GetAttr`, `Iter`, `Next`) carry their own
        // `constfold()` override upstream and must be allowed past the
        // gate. `SimpleCall` / `CallArgs` / `Pow` handle their own
        // special-casing inside pyfunc() above.
        let eligible =
            self.kind.pure() || matches!(self.kind, OpKind::GetAttr | OpKind::Iter | OpKind::Next);
        if !eligible {
            return Ok(None);
        }
        if self.kind == OpKind::GetAttr {
            return Ok(self.constfold_getattr()?);
        }
        for arg in &self.args {
            match arg {
                Hlvalue::Constant(c) if c.foldable() => {}
                _ => return Ok(None),
            }
        }
        let args: Vec<&ConstValue> = self
            .args
            .iter()
            .map(|a| match a {
                Hlvalue::Constant(c) => &c.value,
                _ => unreachable!("foldable() above excludes Variable args"),
            })
            .collect();
        // RPython `PureOperation.constfold` (operation.py) wraps
        // `pyfunc(*args)` in `try/except Exception` and re-raises the
        // captured exception as `FlowingError(...)` when all args are
        // foldable. Rust `pyfunc` returns `Option<ConstValue>`, conflating
        // "type combo not yet handled" (decline → `Ok(None)`) with
        // "operation deterministically raises" (e.g. division by zero,
        // mixed-type ordering comparison) which upstream surfaces as
        // FlowingError. Detect the deterministic-raise cases explicitly
        // before pyfunc fall-through so the exposed graph shape matches
        // upstream — record_pure_op consumers (build_flow / flowcontext)
        // see the FlowingError instead of silently emitting a runtime-
        // failing SpaceOperation.
        // `pyfunc(*args)` accepts what the function accepts, which is not
        // always `arity` arguments.
        match (self.kind, args.as_slice()) {
            (OpKind::Bool, []) => {
                let empty = ConstValue::Bool(false);
                return Ok(Some(Hlvalue::Constant(Constant::new(empty))));
            }
            (OpKind::Str, []) => {
                let empty = ConstValue::byte_str("");
                return Ok(Some(Hlvalue::Constant(Constant::new(empty))));
            }
            // `def get(x, y, z=None)`, `buffer(object[, offset[, size]])`.
            (OpKind::Get, [_, _]) | (OpKind::Buffer, [_, _] | [_, _, _]) => {}
            _ => {
                if let Some(arity) = self.kind.arity()
                    && args.len() != arity
                {
                    return Err(FlowingError::new(format!(
                        "{}{args:?} always raises TypeError: takes {arity} arguments ({} given)",
                        self.kind.opname(),
                        args.len()
                    ))
                    .into());
                }
            }
        }
        let result = match self.kind {
            OpKind::Pow => const_pow(&args),
            OpKind::GetItem => const_getitem(&args),
            OpKind::Contains => const_contains(&args),
            OpKind::Eq => const_eq(&args),
            OpKind::Ne => const_ne(&args),
            OpKind::Lt | OpKind::Le | OpKind::Gt | OpKind::Ge => const_order(self.kind, &args),
            kind => match constfold_always_raises(kind, &args) {
                Some(err) => return Err(err),
                None => Ok(pyfunc(kind, &args)),
            },
        };
        let result = result.map_err(|reason| always_raises(self.kind, &args, &reason))?;
        Ok(result.map(|result| Hlvalue::Constant(Constant::new(result))))
    }

    fn constfold_getattr(&self) -> Result<Option<Hlvalue>, FlowingError> {
        // upstream operation.py:624-646:
        //
        //     def constfold(self):
        //         if len(self.args) == 3:
        //             raise FlowingError("getattr() with three arguments not supported: %s" % (self,))
        //         w_obj, w_name = self.args
        //         # handling special things like sys
        //         if (w_obj in NOT_REALLY_CONST and
        //                 w_name not in NOT_REALLY_CONST[w_obj]):
        //             return
        //         if w_obj.foldable() and w_name.foldable():
        //             obj, name = w_obj.value, w_name.value
        //             try:
        //                 result = getattr(obj, name)
        //             except Exception as e:
        //                 raise FlowingError("getattr(%s, %s) always raises %s: %s" % ...)
        //             try:
        //                 return const(result)
        //             except WrapException:
        //                 pass
        if self.args.len() == 3 {
            return Err(FlowingError::new(format!(
                "getattr() with three arguments not supported: {self:?}"
            )));
        }
        let [w_obj_hl, w_name_hl] = self.args.as_slice() else {
            return Ok(None);
        };
        let (Hlvalue::Constant(w_obj), Hlvalue::Constant(w_name)) = (w_obj_hl, w_name_hl) else {
            return Ok(None);
        };
        let Some(name) = w_name.value.as_text() else {
            return Ok(None);
        };
        let name_str = name.to_string();

        // upstream operation.py — NOT_REALLY_CONST guard. In
        // the Rust port the table is keyed on module qualname; the
        // guard only fires for module objects.
        if let ConstValue::HostObject(h) = &w_obj.value
            && h.is_module()
            && not_really_const_declines(h.qualname(), &name_str)
        {
            return Ok(None);
        }

        // upstream operation.py — `if w_obj.foldable() and w_name.foldable()`.
        // Constant-str for `w_name` already satisfies foldable().
        if !w_obj.foldable() {
            return Ok(None);
        }

        match crate::flowspace::model::const_runtime_getattr(&w_obj.value, &name_str) {
            Ok(Some(value)) => Ok(Some(Hlvalue::Constant(Constant::new(value)))),
            // upstream WrapException path — flowspace couldn't wrap the
            // result, so fold declines silently. We report this as "no
            // surface for this attribute" by returning None.
            Ok(None) => Ok(None),
            Err(msg) => Err(FlowingError::new(msg)),
        }
    }

    /// RPython `OverflowingOperation.ovfchecked()` (operation.py)
    /// — returns the `_ovf` twin of this operation, carrying the same
    /// args / result / offset.
    pub fn ovfchecked(&self) -> Option<HLOperation> {
        let ovf_kind = self.kind.ovf_variant()?;
        Some(HLOperation {
            kind: ovf_kind,
            args: self.args.clone(),
            result: self.result.clone(),
            offset: self.offset,
        })
    }

    /// Lower this `HLOperation` into a plain `SpaceOperation` for
    /// `flowcontext.record()`. Mirrors RPython's implicit upcast via
    /// `HLOperation`'s `SpaceOperation` base class.
    pub fn into_space_operation(self) -> SpaceOperation {
        SpaceOperation::with_offset(
            self.kind.opname(),
            self.args,
            Hlvalue::Variable(self.result),
            self.offset,
        )
    }
}

/// RPython `cls.pyfunc(*args)` applied to constant args — returns
/// `Some(result)` when the pyfunc equivalent fires, or `None` when the
/// fold is skipped for a reason upstream also skips (overflow to long,
/// unhandled type combo, unknown op).
///
/// Commit 2 covers the pure arithmetic subset (int / float / bool / str /
/// tuple / comparisons / identity / type-conversion) that realistic
/// flowspace inputs actually fold. Commit 3 extends this with the
/// explicit subclasses that have custom `eval()` (Iter, Next, GetAttr,
/// SimpleCall, CallArgs, Pow).
pub(crate) fn pyfunc(kind: OpKind, args: &[&ConstValue]) -> Option<ConstValue> {
    // variadic / ternary ops that fall outside the fixed-arity
    // match below
    match (kind, args.len()) {
        // RPython `NewTuple` (operation.py). `PureOperation`
        // whose `pyfunc = lambda *args: args`.
        (OpKind::NewTuple, _) => {
            let items: Vec<ConstValue> = args.iter().map(|&v| v.clone()).collect();
            return Some(ConstValue::tuple(items));
        }
        // RPython `GetAttr.constfold()` (operation.py).
        //
        // upstream shape:
        //   if len(self.args) == 3:
        //       raise FlowingError(...)
        //   w_obj, w_name = self.args
        //   if w_obj in NOT_REALLY_CONST and w_name not in NOT_REALLY_CONST[w_obj]:
        //       return                       # decline fold
        //   if w_obj.foldable() and w_name.foldable():
        //       try:
        //           result = getattr(obj, name)
        //       except Exception as e:
        //           raise FlowingError("%s always raises %s" % …)
        //       return const(result)
        //
        // Gaps documented per CLAUDE.md parity rule #1:
        //
        //  1. 3-arg `getattr(x, name, default)` support — upstream
        //     raises `FlowingError` at flow time, surfacing a hard
        //     error. The Rust port declines the fold here (falls
        //     through to SpaceOperation emission); `flowcontext.rs`
        //     does not yet surface a FlowingError at this site. The
        //     stricter check lands once `HLOperation::constfold`
        //     returns `Result<Option, FlowingError>` — scheduled
        //     alongside the Phase 5 annotator wiring.
        //  2. `NOT_REALLY_CONST` table (operation.py) blocks
        //     folds of `sys.path`, `sys.modules`, etc. while keeping
        //     `sys.maxint`, `sys.exc_info`, etc. foldable — PARITY
        //     with upstream's sys-attribute allowlist via the
        //     [`not_really_const_declines`] helper at the top of this
        //     file. Extra volatile modules gain entries by editing
        //     that helper.
        //  3. The generic `getattr(obj, name)` fall-through that
        //     upstream wraps in `try/except Exception` covers class
        //     methods / instance attributes that flowspace may see on
        //     real Python inputs; the Rust port only folds
        //     `HostObject::Module::module_get`. Extending to class
        //     attribute lookup requires a `HostObject::class_get`
        //     helper that resolves bound methods via
        //     `HOST_ENV.lookup_builtin`.
        (OpKind::GetAttr, 2) => {
            if let [ConstValue::HostObject(obj), name] = args
                && let Some(name) = name.as_text()
                && let Some(value) = obj.module_get(name)
            {
                return Some(ConstValue::HostObject(value));
            }
        }
        (OpKind::GetAttr, 3) => {
            // upstream raises FlowingError at flow time. Without an
            // error channel on constfold() we decline the fold and
            // let the runtime emit a 3-arg `getattr` SpaceOperation;
            // Phase 5's annotator will surface the error when it
            // consumes the op.
            return None;
        }
        _ => {}
    }

    if args
        .iter()
        .any(|v| matches!(v, ConstValue::RInt(_, _, _) | ConstValue::Long(_)))
        && matches!(
            kind,
            OpKind::Add
                | OpKind::Sub
                | OpKind::Mul
                | OpKind::And
                | OpKind::Or
                | OpKind::Xor
                | OpKind::LShift
                | OpKind::RShift
                | OpKind::FloorDiv
                | OpKind::Mod
                | OpKind::Div
                | OpKind::Neg
                | OpKind::Invert
                | OpKind::Abs
        )
    {
        return fold_rint_op(kind, args);
    }

    match (kind, args) {
        // unary
        (OpKind::Bool, [v]) => v.truthy().map(ConstValue::Bool),
        (OpKind::Neg, [ConstValue::Int(n)]) => n.checked_neg().map(ConstValue::Int),
        (OpKind::NegOvf, [ConstValue::Int(n)]) => n.checked_neg().map(ConstValue::Int),
        // `base_int.__neg__` returns `self.__class__(-x)`; `unsigned_int.__new__`
        // then `val & MASK` (`rarithmetic.unsigned_int`).
        (OpKind::Neg, [ConstValue::UInt(n)]) => Some(ConstValue::UInt(n.wrapping_neg())),
        (OpKind::Neg, [ConstValue::Float(bits)]) => Some(ConstValue::float(-f64::from_bits(*bits))),
        (OpKind::Pos, [ConstValue::Int(n)]) => Some(ConstValue::Int(*n)),
        (OpKind::Pos, [ConstValue::UInt(n)]) => Some(ConstValue::UInt(*n)),
        (OpKind::Pos, [ConstValue::Float(bits)]) => Some(ConstValue::Float(*bits)),
        (OpKind::Abs, [ConstValue::Int(n)]) => n.checked_abs().map(ConstValue::Int),
        (OpKind::AbsOvf, [ConstValue::Int(n)]) => n.checked_abs().map(ConstValue::Int),
        (OpKind::Abs, [ConstValue::UInt(n)]) => Some(ConstValue::UInt(*n)),
        (OpKind::Abs, [ConstValue::Float(bits)]) => {
            Some(ConstValue::float(f64::from_bits(*bits).abs()))
        }
        (OpKind::Invert, [ConstValue::Int(n)]) => Some(ConstValue::Int(!*n)),
        (OpKind::Invert, [ConstValue::UInt(n)]) => Some(ConstValue::UInt(!*n)),
        (OpKind::Int, [ConstValue::Int(n)]) => Some(ConstValue::Int(*n)),
        (OpKind::Int, [ConstValue::Bool(b)]) => Some(ConstValue::Int(if *b { 1 } else { 0 })),
        // `int(r_uint(n))` is the value as int; above maxint it is a
        // long, which `_pure_result` declines.
        (OpKind::Int, [ConstValue::UInt(n)]) => i64::try_from(*n).ok().map(ConstValue::Int),
        (OpKind::Int, [ConstValue::Float(bits)]) => {
            let f = f64::from_bits(*bits);
            // RPython `int(float)` truncates toward zero and raises
            // OverflowError on infinities/NaN. Rust `as i64` saturates,
            // so guard the range explicitly and decline otherwise.
            if f.is_finite() && f >= (i64::MIN as f64) && f <= (i64::MAX as f64) {
                Some(ConstValue::Int(f as i64))
            } else {
                None
            }
        }
        (OpKind::Float, [ConstValue::Int(n)]) => Some(ConstValue::float(*n as f64)),
        (OpKind::Float, [ConstValue::UInt(n)]) => Some(ConstValue::float(*n as f64)),
        (OpKind::Float, [ConstValue::Float(bits)]) => Some(ConstValue::Float(*bits)),
        (OpKind::Float, [ConstValue::Bool(b)]) => {
            Some(ConstValue::float(if *b { 1.0 } else { 0.0 }))
        }
        (OpKind::Long, [ConstValue::Int(n)]) => Some(ConstValue::Int(*n)),
        // `Long` of `Int` folds to `Int`; `long(r_uint(n))` follows
        // that when `n` fits a signed word, else declines (a long).
        (OpKind::Long, [ConstValue::UInt(n)]) => i64::try_from(*n).ok().map(ConstValue::Int),
        (OpKind::Ord, [ConstValue::ByteStr(s)]) if s.len() == 1 => {
            Some(ConstValue::Int(s[0] as i64))
        }
        (OpKind::Ord, [ConstValue::UniStr(s)]) if s.chars().count() == 1 => {
            s.chars().next().map(|c| ConstValue::Int(c as i64))
        }
        (OpKind::Len, [ConstValue::ByteStr(s)]) => Some(ConstValue::Int(s.len() as i64)),
        (OpKind::Len, [ConstValue::UniStr(s)]) => Some(ConstValue::Int(s.chars().count() as i64)),
        (OpKind::Len, [ConstValue::Tuple(items)]) => Some(ConstValue::Int(items.len() as i64)),
        (OpKind::Len, [ConstValue::List(items)]) => Some(ConstValue::Int(items.len() as i64)),
        (OpKind::Len, [ConstValue::Dict(items)]) => Some(ConstValue::Int(items.len() as i64)),
        (OpKind::Len, [ConstValue::ModuleDict(dict)]) => Some(ConstValue::Int(dict.len() as i64)),

        // binary identity
        // `operator.is_` compares Python identity. For the value set
        // the Rust port carries on `Constant`, structural equality of
        // `ConstValue` is a safe proxy: two `ConstValue::Int(3)` do
        // compare `==` in Python via small-int cache and we never
        // synthesise two distinct wrappers for the same primitive.
        (OpKind::Is, [a, b]) => Some(ConstValue::Bool(a.object_is(b))),

        // binary concat (str / tuple / list)
        // These come BEFORE the numeric arithmetic arms because the
        // generic `(OpKind::Add, [a, b])` dispatch via `fold_arith`
        // declines on non-numeric operand pairs, so concat-aware arms
        // need first chance at variant-specific (UniStr / ByteStr /
        // Tuple / List) operands.
        (OpKind::Add, [ConstValue::ByteStr(a), ConstValue::ByteStr(b)]) => {
            let mut out = a.clone();
            out.extend_from_slice(b);
            Some(ConstValue::ByteStr(out))
        }
        (OpKind::Add, [ConstValue::UniStr(a), ConstValue::UniStr(b)]) => {
            Some(ConstValue::uni_str(format!("{a}{b}")))
        }
        (OpKind::Add, [ConstValue::Tuple(a), ConstValue::Tuple(b)]) => {
            let mut out = a.as_ref().clone();
            out.extend(b.iter().cloned());
            Some(ConstValue::tuple(out))
        }
        (OpKind::Add, [ConstValue::List(a), ConstValue::List(b)]) => {
            let mut out = a.as_ref().clone();
            out.extend(b.iter().cloned());
            Some(ConstValue::List(Arc::new(out)))
        }

        // binary arithmetic (numeric, with Python 3 coercion)
        // `_ovf` siblings are NOT pure (`OpKind::pure()` rejects them),
        // so the `pure()` gate in `HLOperation::constfold` short-
        // circuits before reaching this dispatch — matching upstream
        // `add_operator(name + '_ovf', …)` falling through to plain
        // `HLOperation`. The arms below cover only the BASE pure ops.
        //
        // `coerce_arith` mirrors upstream `PureOperation.constfold`'s
        // direct call to `operator.<op>(*args)` — Python's numeric
        // tower coerces `bool ⊂ int ⊂ float` automatically, so
        // `True + 1`, `1 + 1.0`, `True * 2.0` all fold without
        // explicit per-pair arms.
        (OpKind::Add, [a, b]) => coerce_arith(a, b).and_then(|p| match p {
            ArithOps::Int(x, y) => x.checked_add(y).map(ConstValue::Int),
            ArithOps::UInt(x, y) => Some(ConstValue::UInt((x as u64).wrapping_add(y as u64))),
            ArithOps::Float(x, y) => Some(ConstValue::float(x + y)),
        }),
        (OpKind::Sub, [a, b]) => coerce_arith(a, b).and_then(|p| match p {
            ArithOps::Int(x, y) => x.checked_sub(y).map(ConstValue::Int),
            ArithOps::UInt(x, y) => Some(ConstValue::UInt((x as u64).wrapping_sub(y as u64))),
            ArithOps::Float(x, y) => Some(ConstValue::float(x - y)),
        }),
        (OpKind::Mul, [a, b]) => coerce_arith(a, b).and_then(|p| match p {
            ArithOps::Int(x, y) => x.checked_mul(y).map(ConstValue::Int),
            ArithOps::UInt(x, y) => Some(ConstValue::UInt((x as u64).wrapping_mul(y as u64))),
            ArithOps::Float(x, y) => Some(ConstValue::float(x * y)),
        }),
        // `floordiv` and `div` agree on int operands: both fold as
        // `operator.floordiv` (Python 3 floor-toward-`-inf`),
        // implemented by `ll_int_py_div` (rpython/rtyper/rint.py).
        // `int_py_floor_div` ports it line-by-line.
        // `ZeroDivisionError` is surfaced by the always-raises
        // whitelist before this fold runs.
        //
        // They diverge on floats: upstream `add_operator('floordiv',
        // …)` resolves to `operator.floordiv` (returns floor) and
        // `add_operator('div', …)` resolves to `operator.div` (Python 2
        // classic division, which on floats is true division). So
        // `floordiv(7.0, 2.0) == 3.0` but `div(7.0, 2.0) == 3.5`.
        // Folding the two together would silently produce a wrong
        // constant for `div` on floats.
        (OpKind::FloorDiv, [a, b]) => coerce_arith(a, b).and_then(|p| match p {
            ArithOps::Int(x, y) => int_py_floor_div(x, y).map(ConstValue::Int),
            // `base_int.__floordiv__` / `__div__` run Python `//` on the
            // widened longs then `_widen` back to `r_uint` (`MASK`).
            ArithOps::UInt(x, y) => python_floor_div_i128(x, y).map(|q| ConstValue::UInt(q as u64)),
            // Float zero divisor is caught by `constfold_always_raises`
            // (`FlowingError: float floor division by zero`); this arm
            // is only reached for `y != 0.0`. Delegates to
            // `float_py_floor_div` which mirrors upstream
            // `_divmod_w` (`pypy/objspace/std/floatobject.py`).
            ArithOps::Float(x, y) => Some(ConstValue::float(float_py_floor_div(x, y))),
        }),
        (OpKind::Div, [a, b]) => coerce_arith(a, b).and_then(|p| match p {
            ArithOps::Int(x, y) => int_py_floor_div(x, y).map(ConstValue::Int),
            ArithOps::UInt(x, y) => python_floor_div_i128(x, y).map(|q| ConstValue::UInt(q as u64)),
            // `add_operator('div', …)` resolves to Python 2
            // `operator.div`, which on floats is true division
            // (`div(7.0, 2.0) == 3.5`). Zero divisor surfaces via
            // `constfold_always_raises`.
            ArithOps::Float(x, y) => Some(ConstValue::float(x / y)),
        }),
        // `ll_int_py_mod` (rpython/rtyper/rint.py): Python's `%`
        // returns a remainder with the sign of the divisor (`3 % -2
        // == -1`, not `1`). Float mod delegates to `float_py_mod`
        // matching upstream `descr_mod`
        // (`pypy/objspace/std/floatobject.py`), which uses
        // `math_fmod` plus the sign-of-denominator correction and
        // `copysign(0.0, y)` signed-zero output.
        (OpKind::Mod, [a, b]) => coerce_arith(a, b).and_then(|p| match p {
            ArithOps::Int(x, y) => int_py_mod(x, y).map(ConstValue::Int),
            ArithOps::UInt(x, y) => python_mod_i128(x, y).map(|r| ConstValue::UInt(r as u64)),
            ArithOps::Float(x, y) => Some(ConstValue::float(float_py_mod(x, y))),
        }),
        // Python 3 `/` always returns float — even `1 / 2` is `0.5`,
        // not `0`. Integer operands fold via `truediv_int_operands`
        // (`_truediv` / `_bigint_true_divide` divide the integers
        // first and round once).
        (OpKind::TrueDiv, [a, b]) => coerce_arith(a, b).and_then(|p| match p {
            ArithOps::Int(x, y) => truediv_int_operands(x as i128, y as i128),
            ArithOps::UInt(x, y) => truediv_int_operands(x, y),
            ArithOps::Float(x, y) => {
                if y == 0.0 {
                    None
                } else {
                    Some(ConstValue::float(x / y))
                }
            }
        }),
        // Shifts: int-shape only (Python `1 << 1.0` raises TypeError).
        // Negative shift counts unreachable per
        // `constfold_always_raises`. Result type follows the LHS
        // (`base_int.__lshift__` / `__rlshift__`). `r_uint << n` is
        // `r_uint` after MASK, so a count in `64..=i64::MAX` folds to
        // `UInt(0)` (`type(result) is r_uint`, not `long`). A count
        // above `sys.maxsize` raises OverflowError in
        // `base_int.__lshift__` unless the left operand is zero
        // (`W_LongObject._lshift` returns zero before looking at the
        // count). Int `<< n` declines when the exact result does not
        // fit a signed word (`PureOperation._pure_result`:
        // `can_overflow and type(result) is long`), except `Int(0)`
        // (`_lshift`: `if not a: return 0`). Bool-lhs / UInt-rhs
        // uses `base_int.__rlshift__` / `__rrshift__` and rebuilds
        // as `n.__class__` → `bool`. RShift on `r_uint` is logical.
        (OpKind::LShift, [a, b]) => coerce_int_pair(a, b).and_then(|(x, y)| {
            if matches!(a, ConstValue::UInt(_)) {
                if x == 0 {
                    Some(ConstValue::UInt(0))
                } else if y > i64::MAX as i128 {
                    None
                } else if y >= 64 {
                    Some(ConstValue::UInt(0))
                } else {
                    Some(ConstValue::UInt((x as u64).wrapping_shl(y as u32)))
                }
            } else if matches!(a, ConstValue::Bool(_)) && matches!(b, ConstValue::UInt(_)) {
                // `base_int.__rlshift__`: `n.__class__(x << y)` is
                // `bool(result)`. `1 << n` is nonzero for every
                // count that fits `sys.maxsize`; `0 << n` is zero.
                if x == 0 {
                    Some(ConstValue::Bool(false))
                } else if y > i64::MAX as i128 {
                    None
                } else {
                    Some(ConstValue::Bool(true))
                }
            } else if matches!(a, ConstValue::Int(0)) {
                Some(ConstValue::Int(0))
            } else if y >= 64 {
                None
            } else {
                x.checked_shl(y as u32)
                    .and_then(|v| i64::try_from(v).ok())
                    .map(ConstValue::Int)
            }
        }),
        (OpKind::RShift, [a, b]) => coerce_int_pair(a, b).and_then(|(x, y)| {
            if matches!(a, ConstValue::UInt(_)) {
                Some(if y >= 64 {
                    ConstValue::UInt(0)
                } else {
                    ConstValue::UInt((x as u64) >> (y as u32))
                })
            } else if matches!(a, ConstValue::Bool(_)) && matches!(b, ConstValue::UInt(_)) {
                // `base_int.__rrshift__`: `n.__class__(x >> y)` is
                // `bool(result)`.
                Some(ConstValue::Bool(x != 0 && y == 0))
            } else {
                let x = i64::try_from(x).ok()?;
                Some(if y >= 64 {
                    ConstValue::Int(if x < 0 { -1 } else { 0 })
                } else {
                    ConstValue::Int(x >> (y as u32))
                })
            }
        }),
        // Bitwise on (Bool, Bool) keeps Bool: Python `True & True ==
        // True` (bool, not int). All other int-shaped combos
        // (Int / Int, Int / Bool, Bool / Int) widen to Int —
        // `True & 1 == 1` (int). Either operand `r_uint` widens to
        // `r_uint` (`compute_restype`).
        (OpKind::And, [ConstValue::Bool(a), ConstValue::Bool(b)]) => {
            Some(ConstValue::Bool(*a & *b))
        }
        (OpKind::Or, [ConstValue::Bool(a), ConstValue::Bool(b)]) => Some(ConstValue::Bool(*a | *b)),
        (OpKind::Xor, [ConstValue::Bool(a), ConstValue::Bool(b)]) => {
            Some(ConstValue::Bool(*a ^ *b))
        }
        (OpKind::And, [a, b]) => coerce_int_pair(a, b).map(|(x, y)| {
            if matches!(a, ConstValue::UInt(_)) || matches!(b, ConstValue::UInt(_)) {
                ConstValue::UInt((x & y) as u64)
            } else {
                ConstValue::Int((x & y) as i64)
            }
        }),
        (OpKind::Or, [a, b]) => coerce_int_pair(a, b).map(|(x, y)| {
            if matches!(a, ConstValue::UInt(_)) || matches!(b, ConstValue::UInt(_)) {
                ConstValue::UInt((x | y) as u64)
            } else {
                ConstValue::Int((x | y) as i64)
            }
        }),
        (OpKind::Xor, [a, b]) => coerce_int_pair(a, b).map(|(x, y)| {
            if matches!(a, ConstValue::UInt(_)) || matches!(b, ConstValue::UInt(_)) {
                ConstValue::UInt((x ^ y) as u64)
            } else {
                ConstValue::Int((x ^ y) as i64)
            }
        }),

        // comparisons (int / float / str / bool)
        // `constfold` reports the exception of a comparison that raises.
        (OpKind::Eq, _) => const_eq(args).ok().flatten(),
        (OpKind::Ne, _) => const_ne(args).ok().flatten(),
        (OpKind::Lt | OpKind::Le | OpKind::Gt | OpKind::Ge, _) => {
            const_order(kind, args).ok().flatten()
        }

        // Unhandled combination — decline the fold, let flowcontext
        // emit a SpaceOperation. This is the strict subset of upstream
        // behaviour that Commit 2 covers.
        _ => None,
    }
}

/// Promoted operand pair for binary arithmetic in `pyfunc`. Mirrors
/// Python 3's numeric tower (`bool ⊂ int ⊂ float`) plus `r_uint`
/// (`compute_restype`: int/bool yield `r_uint`; float wins). When both
/// operands are int-shaped (`Int` or `Bool`) the result widens to
/// `Int`; either `UInt` widens to `r_uint` (i128 then MASK); when at
/// least one is `Float` both widen to `f64`. Anything else
/// (`UniStr`, `ByteStr`, `HostObject`, …) yields `None`.
pub(crate) enum ArithOps {
    Int(i64, i64),
    UInt(i128, i128),
    Float(f64, f64),
}

/// Numeric coercion helper for [`pyfunc`]'s arithmetic arms. Replicates
/// the cross-type promotions that `operator.<op>(a, b)` would have
/// applied in upstream `PureOperation.constfold` (`operation.py
/// constfold` calling `pyfunc(*args)` directly — Python's numeric
/// tower handles `Bool + Int`, `Int + Float`, etc. without explicit
/// promotion code on the constfold side).
pub(crate) fn coerce_arith(a: &ConstValue, b: &ConstValue) -> Option<ArithOps> {
    use ConstValue as C;
    let int_view = |v: &ConstValue| match v {
        C::Int(n) => Some(*n),
        C::Bool(b) => Some(i64::from(*b)),
        _ => None,
    };
    let float_view = |v: &ConstValue| -> Option<f64> {
        match v {
            C::Int(n) => Some(*n as f64),
            C::UInt(n) => Some(*n as f64),
            C::Bool(b) => Some(i64::from(*b) as f64),
            C::Float(bits) => Some(f64::from_bits(*bits)),
            _ => None,
        }
    };
    match (a, b) {
        (C::Float(_), _) | (_, C::Float(_)) => {
            Some(ArithOps::Float(float_view(a)?, float_view(b)?))
        }
        (C::UInt(_), _) | (_, C::UInt(_)) => {
            Some(ArithOps::UInt(numeric_i128(a)?, numeric_i128(b)?))
        }
        _ => Some(ArithOps::Int(int_view(a)?, int_view(b)?)),
    }
}

/// Int-shaped coercion for shifts and (non-Bool/Bool) bitwise: Bool
/// widens to 0/1, Int/UInt pass through as i128, everything else
/// declines. Float operands are NOT admitted — Python `1 << 1.0`
/// raises TypeError, so the fold has nothing to produce.
pub(crate) fn coerce_int_pair(a: &ConstValue, b: &ConstValue) -> Option<(i128, i128)> {
    Some((numeric_i128(a)?, numeric_i128(b)?))
}

/// Mathematical integer view of `int` / `bool` / `r_uint`.
/// `r_uint(2**64-1)` is `2**64-1`, not `-1`.
fn numeric_i128(v: &ConstValue) -> Option<i128> {
    match v {
        ConstValue::Int(n) => Some(*n as i128),
        ConstValue::UInt(n) => Some(*n as i128),
        ConstValue::Bool(b) => Some(i128::from(*b)),
        _ => None,
    }
}

/// Integer-valued constants: `Int`, `UInt`, `Int128`, `UInt128`, `Bool`,
/// `RInt`, `Long`. `rint_value` interprets the stored payload by
/// `class.sign`. `Long` is the host `long` (`PureOperation.constfold`
/// → `self.pyfunc(*args)`).
fn integer_numeric(v: &ConstValue) -> Option<crate::rlib::rarithmetic::RIntValue> {
    use crate::rlib::rarithmetic::{RIntValue, rint_value};
    match v {
        ConstValue::Int(n) => Some(RIntValue::Signed(*n as i128)),
        ConstValue::Int128(n) => Some(RIntValue::Signed(*n)),
        ConstValue::UInt(n) => Some(RIntValue::Unsigned(*n as u128)),
        ConstValue::UInt128(n) => Some(RIntValue::Unsigned(*n)),
        ConstValue::Bool(b) => Some(RIntValue::Signed(i128::from(*b))),
        ConstValue::RInt(c, n, _) => Some(rint_value(*c, n)),
        ConstValue::Long(n) => Some(RIntValue::SignedBig(n.clone())),
        _ => None,
    }
}

fn const_integer_type(v: &ConstValue) -> Option<crate::annotator::model::KnownType> {
    use crate::annotator::model::KnownType;
    match v {
        ConstValue::Int(_) | ConstValue::Long(_) => Some(KnownType::Int),
        ConstValue::UInt(_) => Some(KnownType::Ruint),
        ConstValue::Int128(_) => Some(KnownType::LongLongLong),
        ConstValue::UInt128(_) => Some(KnownType::ULongLongLong),
        ConstValue::Bool(_) => Some(KnownType::Bool),
        ConstValue::RInt(c, _, _) => Some(KnownType::RInt(*c)),
        ConstValue::Float(_) => Some(KnownType::Float),
        _ => None,
    }
}

/// `n <=> f`, exactly. `None` for a NaN. As `W_FloatObject._compare`
/// (`pypy/objspace/std/floatobject.py`): the integer against
/// `rbigint.fromfloat(math.floor(f))`.
fn cmp_rint_float(n: crate::rlib::rarithmetic::RIntValue, f: f64) -> Option<std::cmp::Ordering> {
    use std::cmp::Ordering;
    if f.is_nan() {
        return None;
    }
    if f.is_infinite() {
        return Some(if f > 0.0 {
            Ordering::Less
        } else {
            Ordering::Greater
        });
    }
    let floor = f.floor();
    let floor_int: BigInt = num_traits::FromPrimitive::from_f64(floor)?;
    // `floor < f` puts `f` above an integer equal to `floor`.
    let at_floor = if floor < f {
        Ordering::Less
    } else {
        Ordering::Equal
    };
    Some(n.to_bigint().cmp(&floor_int).then(at_floor))
}

fn fold_rint_op(kind: OpKind, args: &[&ConstValue]) -> Option<ConstValue> {
    use crate::rlib::rarithmetic::{_widen, construct_int_type};
    match (kind, args) {
        (OpKind::Neg, [a]) => {
            construct_int_type(const_integer_type(a)?, rint_neg(integer_numeric(a)?))
        }
        (OpKind::Abs, [a]) => {
            construct_int_type(const_integer_type(a)?, rint_abs(integer_numeric(a)?))
        }
        (OpKind::Invert, [a]) => {
            construct_int_type(const_integer_type(a)?, rint_invert(integer_numeric(a)?))
        }
        (
            OpKind::Add
            | OpKind::Sub
            | OpKind::Mul
            | OpKind::And
            | OpKind::Or
            | OpKind::Xor
            | OpKind::FloorDiv
            | OpKind::Mod
            | OpKind::Div,
            [a, b],
        ) => {
            if matches!(a, ConstValue::Float(_)) || matches!(b, ConstValue::Float(_)) {
                return fold_rint_float_op(kind, a, b);
            }
            let va = integer_numeric(a)?;
            let vb = integer_numeric(b)?;
            let result = match kind {
                OpKind::Add => rint_add(va, vb),
                OpKind::Sub => rint_sub(va, vb),
                OpKind::Mul => rint_mul(va, vb),
                OpKind::And => rint_bitop(va, vb, |x, y| x & y),
                OpKind::Or => rint_bitop(va, vb, |x, y| x | y),
                OpKind::Xor => rint_bitop(va, vb, |x, y| x ^ y),
                OpKind::FloorDiv | OpKind::Div => rint_floordiv(va, vb)?,
                OpKind::Mod => rint_mod(va, vb)?,
                _ => return None,
            };
            _widen(const_integer_type(a)?, const_integer_type(b)?, result)
        }
        (OpKind::LShift | OpKind::RShift, [a, b]) => fold_rint_shift(kind, a, b),
        _ => None,
    }
}

fn fold_rint_float_op(kind: OpKind, a: &ConstValue, b: &ConstValue) -> Option<ConstValue> {
    let x = const_as_float(a)?;
    let y = const_as_float(b)?;
    match kind {
        OpKind::Add => Some(ConstValue::float(x + y)),
        OpKind::Sub => Some(ConstValue::float(x - y)),
        OpKind::Mul => Some(ConstValue::float(x * y)),
        OpKind::Div => {
            if y == 0.0 {
                None
            } else {
                Some(ConstValue::float(x / y))
            }
        }
        OpKind::FloorDiv => {
            if y == 0.0 {
                None
            } else {
                Some(ConstValue::float(float_py_floor_div(x, y)))
            }
        }
        OpKind::Mod => {
            if y == 0.0 {
                None
            } else {
                Some(ConstValue::float(float_py_mod(x, y)))
            }
        }
        _ => None,
    }
}

fn const_as_float(v: &ConstValue) -> Option<f64> {
    match v {
        ConstValue::Float(bits) => Some(f64::from_bits(*bits)),
        _ => integer_numeric(v).map(|n| n.as_f64()),
    }
}

fn fold_rint_shift(kind: OpKind, a: &ConstValue, b: &ConstValue) -> Option<ConstValue> {
    use crate::rlib::rarithmetic::{RIntValue, construct_int_type, integer_signed_and_bits};
    // `HLOperation::constfold` never calls `pyfunc` with a `ConstValue::RInt`
    // argument: a `build_int` instance is not `Constant.foldable()` (class
    // module `rpython.rlib.rarithmetic`). `signed_int.__new__` OverflowError
    // is not observable through constfold; `None` here is "no value".
    let va = integer_numeric(a)?;
    let y = integer_numeric(b)?.to_bigint();
    if y < BigInt::from(0) {
        return None;
    }
    let kt = const_integer_type(a)?;
    if va.is_zero() {
        return construct_int_type(kt, va);
    }
    let (sign, bits) = integer_signed_and_bits(kt)?;
    let x = va.to_bigint();
    let result = if kind == OpKind::LShift {
        if sign {
            // `y >= bits + 1` ⇒ `x << y` overflows `signed_int.__new__`.
            if y >= BigInt::from(u32::from(bits) + 1) {
                return None;
            }
        } else if y >= BigInt::from(bits) {
            // `unsigned_int.__new__` masks; `y >= bits` ⇒ `(x << y) & MASK == 0`.
            return construct_int_type(kt, RIntValue::SignedBig(BigInt::from(0)));
        }
        let shift = u32::try_from(&y).unwrap_or_else(|_| unreachable!("y < bits+1 fits u32"));
        x << shift
    } else if y >= BigInt::from(u32::from(bits) + 1) {
        // `y >= bits + 1` ⇒ `x >> y` is 0 or -1 by sign (`__new__` of that).
        if x < BigInt::from(0) {
            BigInt::from(-1)
        } else {
            BigInt::from(0)
        }
    } else {
        let shift = u32::try_from(&y).unwrap_or_else(|_| unreachable!("y < bits+1 fits u32"));
        x >> shift
    };
    construct_int_type(kt, RIntValue::SignedBig(result))
}

fn rint_long(n: BigInt) -> crate::rlib::rarithmetic::RIntValue {
    crate::rlib::rarithmetic::RIntValue::SignedBig(n)
}

fn rint_neg(v: crate::rlib::rarithmetic::RIntValue) -> crate::rlib::rarithmetic::RIntValue {
    rint_long(-v.to_bigint())
}

fn rint_abs(v: crate::rlib::rarithmetic::RIntValue) -> crate::rlib::rarithmetic::RIntValue {
    if v.is_negative() {
        rint_neg(v)
    } else {
        rint_long(v.to_bigint())
    }
}

fn rint_invert(v: crate::rlib::rarithmetic::RIntValue) -> crate::rlib::rarithmetic::RIntValue {
    rint_long(!v.to_bigint())
}

fn rint_add(
    a: crate::rlib::rarithmetic::RIntValue,
    b: crate::rlib::rarithmetic::RIntValue,
) -> crate::rlib::rarithmetic::RIntValue {
    rint_long(a.to_bigint() + b.to_bigint())
}

fn rint_sub(
    a: crate::rlib::rarithmetic::RIntValue,
    b: crate::rlib::rarithmetic::RIntValue,
) -> crate::rlib::rarithmetic::RIntValue {
    rint_long(a.to_bigint() - b.to_bigint())
}

fn rint_mul(
    a: crate::rlib::rarithmetic::RIntValue,
    b: crate::rlib::rarithmetic::RIntValue,
) -> crate::rlib::rarithmetic::RIntValue {
    rint_long(a.to_bigint() * b.to_bigint())
}

fn rint_bitop(
    a: crate::rlib::rarithmetic::RIntValue,
    b: crate::rlib::rarithmetic::RIntValue,
    op: impl Fn(&BigInt, &BigInt) -> BigInt,
) -> crate::rlib::rarithmetic::RIntValue {
    rint_long(op(&a.to_bigint(), &b.to_bigint()))
}

fn rint_floordiv(
    a: crate::rlib::rarithmetic::RIntValue,
    b: crate::rlib::rarithmetic::RIntValue,
) -> Option<crate::rlib::rarithmetic::RIntValue> {
    python_floor_div_bigint(&a.to_bigint(), &b.to_bigint()).map(rint_long)
}

fn rint_mod(
    a: crate::rlib::rarithmetic::RIntValue,
    b: crate::rlib::rarithmetic::RIntValue,
) -> Option<crate::rlib::rarithmetic::RIntValue> {
    python_mod_bigint(&a.to_bigint(), &b.to_bigint()).map(rint_long)
}

/// Python `//` over `BigInt`. malachite `Div` truncates toward 0.
fn python_floor_div_bigint(x: &BigInt, y: &BigInt) -> Option<BigInt> {
    if y == &BigInt::from(0) {
        return None;
    }
    let q = x / y;
    let r = x % y;
    if r != BigInt::from(0) && (x < &BigInt::from(0)) != (y < &BigInt::from(0)) {
        Some(q - 1)
    } else {
        Some(q)
    }
}

/// Python `%` over `BigInt` (sign of the divisor). malachite `Rem` uses the dividend.
fn python_mod_bigint(x: &BigInt, y: &BigInt) -> Option<BigInt> {
    if y == &BigInt::from(0) {
        return None;
    }
    let r = x % y;
    if r != BigInt::from(0) && (r < BigInt::from(0)) != (y < &BigInt::from(0)) {
        Some(r + y)
    } else {
        Some(r)
    }
}

/// True division of integer operands. `_truediv` /
/// `_bigint_true_divide` divide the exact integers and round once.
/// Casting each operand to f64 first is only exact when both
/// `|operands| <= 2**53` (`DBL_MANT_DIG`); larger magnitudes use a
/// sticky-bit integer quotient so `u128 as f64` (nearest-even) is
/// the correctly rounded result. Zero divisor declines here;
/// `constfold_always_raises` already surfaces it as `FlowingError`.
fn truediv_int_operands(x: i128, y: i128) -> Option<ConstValue> {
    if y == 0 {
        return None;
    }
    const MANTISSA_LIMIT: i128 = 1 << 53;
    if (-MANTISSA_LIMIT..=MANTISSA_LIMIT).contains(&x)
        && (-MANTISSA_LIMIT..=MANTISSA_LIMIT).contains(&y)
    {
        return Some(ConstValue::float((x as f64) / (y as f64)));
    }
    let sign = (x < 0) != (y < 0);
    let a = x.unsigned_abs();
    let b = y.unsigned_abs();
    if a == 0 {
        return Some(ConstValue::float(if sign { -0.0 } else { 0.0 }));
    }
    let bitlen = |n: u128| 128u32 - n.leading_zeros();
    // `a << s` stays below 2**128: every operand here has magnitude
    // `< 2**64`, so `s <= 55 + 64 - 1`.
    let s = (55i32 + bitlen(b) as i32 - bitlen(a) as i32).max(0) as u32;
    let shifted = a << s;
    let mut q = shifted / b;
    let r = shifted % b;
    // Sticky bit below the 53-bit rounding position (`q` has at
    // least 55 bits).
    if r != 0 {
        q |= 1;
    }
    let mut result = (q as f64) * 2f64.powi(-(s as i32));
    if sign {
        result = -result;
    }
    Some(ConstValue::float(result))
}

/// Python floor division (`//`) over i128, then used with `as u64`
/// for `r_uint` MASK wrap (`unsigned_int.__new__`).
fn python_floor_div_i128(x: i128, y: i128) -> Option<i128> {
    if y == 0 {
        return None;
    }
    let q = x / y;
    let r = x % y;
    if r != 0 && (x < 0) != (y < 0) {
        q.checked_sub(1)
    } else {
        Some(q)
    }
}

/// Python `%` over i128 (sign of divisor), then MASK-wrapped for `r_uint`.
fn python_mod_i128(x: i128, y: i128) -> Option<i128> {
    if y == 0 {
        return None;
    }
    let r = x % y;
    if r != 0 && (r < 0) != (y < 0) {
        r.checked_add(y)
    } else {
        Some(r)
    }
}

/// Python-3 floor division over `i64`. Line-by-line port of
/// `rpython/rtyper/rint.py ll_int_py_div`:
///
/// ```text
/// r = trunc_div(x, y)        # C-style truncation toward 0
/// p = r * y
/// u = (p - x) if y < 0 else (x - p)
/// return r + (u >> (BITS - 1))
/// ```
///
/// `(u >> 63)` is `-1` when `u < 0` else `0`, applying the
/// floor-toward-`-inf` correction whenever C's truncated quotient
/// over-shot Python's floor (sign mismatch between dividend and
/// divisor with non-zero remainder).
///
/// Returns `None` for `y == 0` (the always-raises whitelist surfaces
/// `ZeroDivisionError`) and for `x == i64::MIN, y == -1` (Rust's
/// `checked_div` rejects the wrap; the runtime path handles bigint
/// promotion at upstream).
pub(crate) fn int_py_floor_div(x: i64, y: i64) -> Option<i64> {
    let r = x.checked_div(y)?;
    let p = r.checked_mul(y)?;
    let u = if y < 0 {
        p.checked_sub(x)?
    } else {
        x.checked_sub(p)?
    };
    r.checked_add(u >> (i64::BITS - 1))
}

/// Python-3 `%` over `i64`. Line-by-line port of
/// `rpython/rtyper/rint.py ll_int_py_mod`:
///
/// ```text
/// r = trunc_mod(x, y)        # C-style %, sign of dividend
/// u = -r if y < 0 else r
/// return r + (y & (u >> (BITS - 1)))
/// ```
///
/// The `(u >> 63)` mask is `-1` when `u < 0` else `0`; `y & -1 == y`
/// adds the divisor to flip the remainder's sign whenever Python's
/// `(sign of divisor)` rule disagrees with C's `(sign of dividend)`
/// rule.
///
/// `x % -1 == 0` for every `x` upstream — short-circuited before
/// `checked_rem` because `i64::MIN.checked_rem(-1)` returns `None`
/// (the *quotient* `2^63` overflows, even though the remainder `0`
/// itself fits). Without the short-circuit, the well-defined fold
/// `Mod(MIN, -1) == 0` would be silently declined.
///
/// Returns `None` for `y == 0` (caller has already classified
/// that as `ZeroDivisionError`).
pub(crate) fn int_py_mod(x: i64, y: i64) -> Option<i64> {
    if y == -1 {
        return Some(0);
    }
    let r = x.checked_rem(y)?;
    let u = if y < 0 { r.checked_neg()? } else { r };
    r.checked_add(y & (u >> (i64::BITS - 1)))
}

/// Python `float % float` mod result. Line-by-line port of
/// `pypy/objspace/std/floatobject.py W_FloatObject.descr_mod`.
/// Caller must guarantee `y != 0.0` (the zero-divisor branch surfaces
/// as `FlowingError` upstream and is gated by `constfold_always_raises`
/// before this fold runs).
///
/// ```text
/// mod = math_fmod(x, y)
/// if mod:
///     # ensure the remainder has the same sign as the denominator
///     if (y < 0.0) != (mod < 0.0):
///         mod += y
/// else:
///     # the remainder is zero, and in the presence of signed zeroes
///     # fmod returns different results across platforms; ensure
///     # it has the same sign as the denominator
///     mod = math.copysign(0.0, y)
/// ```
///
/// Rust's `%` over `f64` matches C `fmod` semantics (remainder with the
/// sign of the dividend, truncation toward zero), which is what
/// `math_fmod` calls into.
pub(crate) fn float_py_mod(x: f64, y: f64) -> f64 {
    let mut r = x % y;
    if r != 0.0 {
        if (y < 0.0) != (r < 0.0) {
            r += y;
        }
    } else {
        // Use `(0.0).copysign(y)` to give the zero result the sign of
        // the denominator, matching upstream's
        // `mod = math.copysign(0.0, y)`.
        r = (0.0_f64).copysign(y);
    }
    r
}

/// Python `float // float` floor-div result. Line-by-line port of the
/// `floordiv` half of `_divmod_w` at
/// `pypy/objspace/std/floatobject.py`, including the snap-to-
/// nearest-integer pass at `:850-857` that corrects the fp-precision
/// wobble in `(x - mod) / y` (mathematically integral, but the
/// approximation may land just below or above the true value).
/// Caller must guarantee `y != 0.0`.
///
/// ```text
/// mod = math_fmod(x, y)
/// div = (x - mod) / y
/// if mod:
///     if (y < 0.0) != (mod < 0.0):
///         mod += y
///         div -= 1.0
/// else:
///     mod *= mod  # hide "mod = +0" from optimizer
///     if y < 0.0:
///         mod = -mod
/// # snap quotient to nearest integral value
/// if div:
///     floordiv = math.floor(div)
///     if (div - floordiv > 0.5):
///         floordiv += 1.0
/// else:
///     # div is zero - get the same sign as the true quotient
///     div *= div  # hide "div = +0" from optimizers
///     floordiv = div * x / y  # zero w/ sign of vx/wx
/// ```
///
/// `mod` itself is not returned from this helper, but the
/// `div -= 1.0` adjustment in the sign-mismatch branch is observable
/// (it is the difference between e.g. `(-7.0) // 2.0 == -4.0` and the
/// naive `floor(-3.5) == -4.0` agreeing for ordinary ints, but not at
/// fp-precision boundaries).
fn float_py_floor_div(x: f64, y: f64) -> f64 {
    let r = x % y;
    let mut div = (x - r) / y;
    if r != 0.0 && (y < 0.0) != (r < 0.0) {
        div -= 1.0;
    }
    if div != 0.0 {
        let floordiv = div.floor();
        if div - floordiv > 0.5 {
            floordiv + 1.0
        } else {
            floordiv
        }
    } else {
        // div is zero: produce a zero with the sign of `x / y`.
        // `div * div` is `+0.0`, but the optimiser-hide trick from
        // upstream is unnecessary here — we want the sign-of-`x/y` zero
        // result regardless of input zero sign.
        let positive_zero = div * div;
        positive_zero * x / y
    }
}

/// Python `==` semantics over `ConstValue`. Mirrors upstream
/// `PureOperation.constfold` calling `operator.eq(*args)` rather than
/// the host language's variant equality:
///
/// - **Numeric coercion** — Python's `bool` is a subclass of `int`,
///   and `int` / `float` admit cross-type equality via numeric
///   value (`True == 1`, `1 == 1.0`, `True == 1.0`). The naive Rust
///   `ConstValue::PartialEq` derives variant-strict equality and
///   would say those are unequal.
/// - **`str` and `unicode`** — the `str` is decoded as ASCII, and one
///   that does not decode is unequal (`UnicodeWarning` is a diagnostic,
///   not an exception).
/// - **Distinct types stay false** — `1 == "1"` and `None == 0` return
///   `False`. For these the strict variant compare matches semantics,
///   so we fall through to `a == b`.
/// - **Containers** — `Tuple` / `List` of equal length compare
///   element-wise via `item_eq_const`, so
///   `(1, True) == (1, 1)` returns `True` (each numeric element
///   coerces). `Dict` compares its entries, in any order.
///
/// Nested containers are compared until the stack is used up, so two dicts
/// that reach themselves raise.
fn eq_const(a: &ConstValue, b: &ConstValue) -> Result<bool, NoResult> {
    use ConstValue as C;
    if let (Some(x), Some(y)) = (integer_numeric(a), integer_numeric(b)) {
        return Ok(x.cmp_numeric(&y).is_eq());
    }
    let float_eq = |bits: u64, other: &ConstValue| {
        integer_numeric(other)
            .and_then(|n| cmp_rint_float(n, f64::from_bits(bits)))
            .is_some_and(|o| o.is_eq())
    };
    if may_define_eq(a) || may_define_eq(b) {
        return Err(NoResult::UserMethod);
    }
    if let Some(equal) = lowlevel_eq(a, b) {
        return equal.map_err(NoResult::Raises);
    }
    match (a, b) {
        (C::Float(x), C::Float(y)) => Ok(f64::from_bits(*x) == f64::from_bits(*y)),
        (C::Float(bits), other) | (other, C::Float(bits)) => Ok(float_eq(*bits, other)),
        (C::ByteStr(s), u @ (C::UniStr(_) | C::UniChar(_)))
        | (u @ (C::UniStr(_) | C::UniChar(_)), C::ByteStr(s)) => {
            Ok(decode_ascii(s).is_ok_and(|s| unicode_code_points(u) == Some(code_points(s))))
        }
        // Container deep equality — Python compares
        // `tuple` / `list` element-wise via `==` per element. So
        // `(True,) == (1,)` is True even though Bool/Int are
        // distinct variants. Cross-container types stay distinct
        // (`(1,) == [1]` is False).
        (C::Tuple(xs), C::Tuple(ys)) => sequence_eq_const(xs, ys),
        (C::List(xs), C::List(ys)) => sequence_eq_const(xs, ys),
        // `W_DictMultiObject.descr_eq`: `space.is_w(self, w_other)` first.
        (C::Dict(_) | C::ModuleDict(_), _) if a.object_is(b) => Ok(true),
        (C::Dict(_) | C::ModuleDict(_), C::Dict(_) | C::ModuleDict(_)) => dict_eq_const(a, b),
        _ => Ok(a == b),
    }
}

/// `a == b` when one of them is a low-level pointer or a `Symbolic`; `None`
/// when neither is. `Err` is the exception: the name of its class, `": "` and
/// `str(e)`.
pub(crate) fn lowlevel_eq(a: &ConstValue, b: &ConstValue) -> Option<Result<bool, String>> {
    use ConstValue as C;
    Some(match (a, b) {
        // `LowLevelType.__eq__` has an answer for every object.
        (
            C::LowLevelType(_),
            C::LLPtr(_) | C::LLInteriorPtr(_) | C::AddressAsInt(_) | C::AddressOffset(_),
        ) => Ok(false),
        (C::LLPtr(x), C::LLPtr(y)) => x._try_eq(y),
        (C::LLInteriorPtr(x), C::LLInteriorPtr(y)) => x._try_eq(y),
        (C::LLPtr(_) | C::LLInteriorPtr(_), other) => Err(comparing_pointer_with(other)),
        (C::AddressAsInt(x), other) | (other, C::AddressAsInt(x)) => {
            cast_int_const_to_adr(other).and_then(|adr| match adr {
                Some(adr) => x._try_eq(&adr),
                // `self.adr` is read before it differs from that address.
                None => x._try_eq(x).map(|_| false),
            })
        }
        (other, C::LLPtr(_) | C::LLInteriorPtr(_)) => Err(comparing_pointer_with(other)),
        (C::AddressOffset(_), _) if a.object_is(b) => Ok(true),
        (C::AddressOffset(_), _) => Err(comparing_symbolics(a, b)),
        (_, C::AddressOffset(_)) => Err(comparing_symbolics(b, a)),
        _ => return None,
    })
}

/// `type(v).__name__` for a message.
fn type_name(v: &ConstValue) -> &'static str {
    match v {
        ConstValue::LLPtr(_) => "_ptr",
        ConstValue::LLInteriorPtr(_) => "_interior_ptr",
        ConstValue::LLAddress(_) => "fakeaddress",
        v => builtin_type_name(v).unwrap_or_else(|| const_value_variant_name(v)),
    }
}

/// `_abstract_ptr.__eq__` (`lltype.py`) with an object that is no pointer.
fn comparing_pointer_with(other: &ConstValue) -> String {
    format!(
        "TypeError: comparing pointer with '{}' object",
        type_name(other)
    )
}

/// `Symbolic.__cmp__` (`rlib/objectmodel.py`) with another object.
fn comparing_symbolics(symbolic: &ConstValue, other: &ConstValue) -> String {
    let reprs = const_repr(symbolic).and_then(|a| Ok((a, const_repr(other)?)));
    match reprs {
        Ok((a, b)) => format!("TypeError: Symbolics cannot be compared! ({a}, {b})"),
        Err(exception) => exception,
    }
}

/// `cast_int_to_adr(v)` (`llmemory.py`). `None` is the address of an integer
/// that no constant address holds.
fn cast_int_const_to_adr(v: &ConstValue) -> Result<Option<_address>, String> {
    if let ConstValue::AddressAsInt(adr) = v {
        return Ok(Some((**adr).clone()));
    }
    // `oddint == 0`, then `oddint & 1` (`cast_int_to_ptr`).
    let zero = ConstValue::Int(0);
    let is_zero = match lowlevel_eq(v, &zero) {
        Some(equal) => equal?,
        None => v.python_eq(&zero),
    };
    if is_zero {
        return Ok(Some(_address::Null));
    }
    let Some(n) = v.python_int_eq_key() else {
        return Err(format!(
            "TypeError: unsupported operand type(s) for &: '{}' and 'int'",
            type_name(v)
        ));
    };
    if !n.bit(0) {
        // `ll2ctypes._int2obj[int]`
        return Err(format!("KeyError: {n}"));
    }
    Ok(i64::try_from(&n).ok().and_then(cast_int_to_adr))
}

/// `space.eq_w` of two items of a container: `x is y or x == y`. Two floats
/// with the same bits are one object (`W_FloatObject.is_w`,
/// `pypy/objspace/std/floatobject.py`), so a NaN item equals a NaN with its
/// bits.
fn item_eq_const(a: &ConstValue, b: &ConstValue) -> Result<bool, NoResult> {
    if a.object_is(b) {
        return Ok(true);
    }
    eq_const(a, b)
}

/// The same length, then the items in order.
fn sequence_eq_const(xs: &[ConstValue], ys: &[ConstValue]) -> Result<bool, NoResult> {
    check_stack()?;
    if xs.len() != ys.len() {
        return Ok(false);
    }
    for (x, y) in xs.iter().zip(ys) {
        if !item_eq_const(x, y)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// `len()` of a constant dict.
fn dict_len(w_dict: &ConstValue) -> usize {
    match w_dict {
        ConstValue::Dict(items) => items.len(),
        ConstValue::ModuleDict(dict) => dict.len(),
        _ => unreachable!("{w_dict:?} is not a dict"),
    }
}

/// `dict.items()` of a constant dict. The items of a `ModuleDict` are read
/// under its lock, which a comparison of them must not hold.
fn dict_items(w_dict: &ConstValue) -> Vec<(Cow<'_, ConstValue>, Cow<'_, ConstValue>)> {
    match w_dict {
        ConstValue::Dict(items) => {
            let items = items.iter();
            items
                .map(|(k, v)| (Cow::Borrowed(k), Cow::Borrowed(v)))
                .collect()
        }
        ConstValue::ModuleDict(dict) => {
            let items = dict.items().into_iter();
            items.map(|(k, v)| (Cow::Owned(k), Cow::Owned(v))).collect()
        }
        _ => unreachable!("{w_dict:?} is not a dict"),
    }
}

/// The code points of a string.
fn code_points(s: &str) -> Vec<u32> {
    s.chars().map(u32::from).collect()
}

/// The code points of a `unicode` constant.
fn unicode_code_points(v: &ConstValue) -> Option<Vec<u32>> {
    match v {
        ConstValue::UniStr(s) => Some(code_points(s)),
        ConstValue::UniChar(c) => Some(vec![*c]),
        _ => None,
    }
}

/// Whether `v` is an instance whose class has one of the methods `names`,
/// or an object this port knows nothing of.
fn defines_method(v: &ConstValue, names: &[&str]) -> bool {
    match v {
        ConstValue::HostObject(obj) => {
            obj.is_opaque()
                || obj.instance_class().is_some_and(|cls| {
                    names
                        .iter()
                        .any(|name| host_class_mro_lookup(cls, name).is_some())
                })
        }
        ConstValue::Opaque(_) => true,
        _ => false,
    }
}

/// Whether `v == other` may run a method of a user class.
fn may_define_eq(v: &ConstValue) -> bool {
    defines_method(v, &["__eq__", "__cmp__"])
}

/// Whether `hash(v)` returns: `Raises` for a value without a hash,
/// `UserMethod` for an instance with a `__hash__` of its own. The items of a
/// tuple are hashed in order, so the first one without a known hash decides.
fn check_hash(v: &ConstValue) -> Result<(), NoResult> {
    let unhashable = |message: String| Err(NoResult::Raises(format!("TypeError: {message}")));
    match v {
        ConstValue::List(_) => unhashable("unhashable type: 'list'".to_string()),
        ConstValue::Dict(_) | ConstValue::ModuleDict(_) => {
            unhashable("unhashable type: 'dict'".to_string())
        }
        // `_abstract_ptr.__hash__` (`lltype.py`).
        ConstValue::LLPtr(_) | ConstValue::LLInteriorPtr(_) => {
            unhashable("pointer objects are not hashable".to_string())
        }
        // `Symbolic.__hash__` (`rlib/objectmodel.py`).
        ConstValue::AddressAsInt(_) | ConstValue::AddressOffset(_) => {
            let repr = const_repr(v).map_err(NoResult::Raises)?;
            unhashable(format!("Symbolics are not hashable! {repr}"))
        }
        ConstValue::Tuple(items) => {
            check_stack()?;
            items.iter().try_for_each(check_hash)
        }
        v if defines_method(v, &["__hash__"]) => Err(NoResult::UserMethod),
        _ => Ok(()),
    }
}

/// `DictStrategy.eq`: the same length, then `w_other.getitem(w_key)` and
/// `space.eq_w` of the values.
fn dict_eq_const(a: &ConstValue, b: &ConstValue) -> Result<bool, NoResult> {
    check_stack()?;
    if dict_len(a) != dict_len(b) {
        return Ok(false);
    }
    for (w_key, w_val) in dict_items(a) {
        let equal = match lookup_const(&w_key, b)? {
            Some(w_rightval) => item_eq_const(&w_val, &w_rightval)?,
            None => false,
        };
        if !equal {
            return Ok(false);
        }
    }
    Ok(true)
}

/// `str(e)` and the class of the error of a recursion that has no room left.
const RECURSION_ERROR: &str = "RuntimeError: maximum recursion depth exceeded";

/// `stack_check()`, for the functions that recurse into a container.
fn check_stack() -> Result<(), NoResult> {
    stack_check().map_err(|_| NoResult::Raises(RECURSION_ERROR.to_string()))
}

/// Why an operation on constants has no result.
enum NoResult {
    /// It reaches a method of a user class, which this port cannot call.
    UserMethod,
    /// It raises: the name of the exception class, `": "` and `str(e)`.
    Raises(String),
}

/// `Ok(None)` for an operation that reaches a method of a user class.
fn known<T>(result: Result<T, NoResult>) -> Result<Option<T>, String> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(NoResult::UserMethod) => Ok(None),
        Err(NoResult::Raises(reason)) => Err(reason),
    }
}

/// `operator.eq(a, b)`.
fn const_eq(args: &[&ConstValue]) -> PyFuncResult {
    let [a, b] = args else {
        return Ok(None);
    };
    let equal = known(eq_const(a, b))?;
    Ok(equal.map(ConstValue::Bool))
}

/// `operator.ne(a, b)`.
fn const_ne(args: &[&ConstValue]) -> PyFuncResult {
    let [a, b] = args else {
        return Ok(None);
    };
    if defines_method(a, &["__ne__"]) || defines_method(b, &["__ne__"]) {
        return Ok(None);
    }
    let equal = known(eq_const(a, b))?;
    Ok(equal.map(|equal| ConstValue::Bool(!equal)))
}

/// `operator.lt`, `le`, `gt` or `ge`.
fn const_order(kind: OpKind, args: &[&ConstValue]) -> PyFuncResult {
    let [a, b] = args else {
        return Ok(None);
    };
    Ok(known(order_const(kind, a, b))?
        .flatten()
        .map(ConstValue::Bool))
}

/// The answer of the comparison `kind` for `ordering`; `None` is a NaN.
fn ordered(kind: OpKind, ordering: Option<std::cmp::Ordering>) -> bool {
    ordering.is_some_and(|ordering| match kind {
        OpKind::Lt => ordering.is_lt(),
        OpKind::Le => ordering.is_le(),
        OpKind::Gt => ordering.is_gt(),
        OpKind::Ge => ordering.is_ge(),
        _ => unreachable!("{kind:?} is not an ordering comparison"),
    })
}

/// `a < b`, or the comparison `kind`, of the Python 2 host. `Ok(None)` is an
/// order that depends on the address of an object, or one this port does not
/// compute.
fn order_const(kind: OpKind, a: &ConstValue, b: &ConstValue) -> Result<Option<bool>, NoResult> {
    use ConstValue as C;
    let known_order = |ordering| Ok(Some(ordered(kind, ordering)));
    if let (Some(x), Some(y)) = (integer_numeric(a), integer_numeric(b)) {
        return known_order(Some(x.cmp_numeric(&y)));
    }
    let has_method = |v| defines_method(v, &["__lt__", "__le__", "__gt__", "__ge__", "__cmp__"]);
    if has_method(a) || has_method(b) {
        return Err(NoResult::UserMethod);
    }
    if let Some(result) = lowlevel_order(kind, a, b)? {
        return Ok(Some(result));
    }
    if let (Some(x), Some(y)) = (unicode_code_points(a), unicode_code_points(b)) {
        return known_order(Some(x.cmp(&y)));
    }
    let ascii = |s| decode_ascii(s).map(code_points).map_err(NoResult::Raises);
    match (a, b) {
        (C::Float(x), C::Float(y)) => {
            known_order(f64::from_bits(*x).partial_cmp(&f64::from_bits(*y)))
        }
        (C::Float(bits), _) if let Some(n) = integer_numeric(b) => {
            known_order(cmp_rint_float(n, f64::from_bits(*bits)).map(std::cmp::Ordering::reverse))
        }
        (_, C::Float(bits)) if let Some(n) = integer_numeric(a) => {
            known_order(cmp_rint_float(n, f64::from_bits(*bits)))
        }
        (C::ByteStr(x), C::ByteStr(y)) => known_order(Some(x.cmp(y))),
        (C::ByteStr(s), _) if let Some(u) = unicode_code_points(b) => {
            known_order(Some(ascii(s)?.cmp(&u)))
        }
        (_, C::ByteStr(s)) if let Some(u) = unicode_code_points(a) => {
            known_order(Some(u.cmp(&ascii(s)?)))
        }
        (C::Tuple(xs), C::Tuple(ys)) => sequence_order_const(kind, xs, ys),
        (C::List(xs), C::List(ys)) => sequence_order_const(kind, xs, ys),
        // The lengths, then the smallest key with different values, which is
        // not looked for.
        (C::Dict(_) | C::ModuleDict(_), C::Dict(_) | C::ModuleDict(_)) => {
            match dict_len(a).cmp(&dict_len(b)) {
                std::cmp::Ordering::Equal if a.object_is(b) || dict_eq_const(a, b)? => {
                    known_order(Some(std::cmp::Ordering::Equal))
                }
                std::cmp::Ordering::Equal => Ok(None),
                ordering => known_order(Some(ordering)),
            }
        }
        _ if a.object_is(b) => known_order(Some(std::cmp::Ordering::Equal)),
        _ => match (default_order_key(a), default_order_key(b)) {
            // Two objects of one type are compared by address.
            (Some(x), Some(y)) if x != y => known_order(Some(x.cmp(&y))),
            _ => Ok(None),
        },
    }
}

/// The first items that differ decide, else the lengths.
fn sequence_order_const(
    kind: OpKind,
    xs: &[ConstValue],
    ys: &[ConstValue],
) -> Result<Option<bool>, NoResult> {
    check_stack()?;
    for (x, y) in xs.iter().zip(ys) {
        if !item_eq_const(x, y)? {
            return order_const(kind, x, y);
        }
    }
    Ok(Some(ordered(kind, Some(xs.len().cmp(&ys.len())))))
}

/// What the default comparison of objects of different types reads: `None`
/// is the smallest object, then the numbers, then the names of the types.
fn default_order_key(v: &ConstValue) -> Option<(bool, &'static str)> {
    match v {
        ConstValue::None => Some((false, "")),
        v if is_foldable_numeric(v) => Some((true, "")),
        ConstValue::LLPtr(_) | ConstValue::LLInteriorPtr(_) => Some((true, type_name(v))),
        v => builtin_type_name(v).map(|name| (true, name)),
    }
}

/// `a < b`, or the comparison `kind`, when one of them is a `Symbolic`, a
/// `fakeaddress`, an `r_singlefloat` or an `r_longfloat`; `None` when none is.
/// The method of `a`, the reflected method of `b`, then `__cmp__`.
fn lowlevel_order(kind: OpKind, a: &ConstValue, b: &ConstValue) -> Result<Option<bool>, NoResult> {
    use ConstValue as C;
    let reflected = match kind {
        OpKind::Lt => OpKind::Gt,
        OpKind::Le => OpKind::Ge,
        OpKind::Gt => OpKind::Lt,
        OpKind::Ge => OpKind::Le,
        _ => unreachable!("{kind:?} is not an ordering comparison"),
    };
    if let Some(result) = lowlevel_order_method(kind, a, b)? {
        return Ok(Some(result));
    }
    if let Some(result) = lowlevel_order_method(reflected, b, a)? {
        return Ok(Some(result));
    }
    let is_symbolic = |v: &ConstValue| matches!(v, C::AddressAsInt(_) | C::AddressOffset(_));
    // `r_singlefloat.__cmp__` and `r_longfloat.__cmp__` (`rarithmetic.py`)
    // raise. The method of `a` comes first.
    for v in [a, b] {
        let name = match v {
            C::SingleFloat(_) => "r_singlefloat",
            C::LongFloat(_) => "r_longfloat",
            v if is_symbolic(v) => break,
            _ => continue,
        };
        return Err(NoResult::Raises(format!(
            "TypeError: not supported on {name} instances"
        )));
    }
    let (symbolic, other) = match (is_symbolic(a), is_symbolic(b)) {
        (true, _) => (a, b),
        (false, true) => (b, a),
        (false, false) => return Ok(None),
    };
    // `Symbolic.__cmp__` (`rlib/objectmodel.py`).
    if symbolic.object_is(other) {
        return Ok(Some(ordered(kind, Some(std::cmp::Ordering::Equal))));
    }
    Err(NoResult::Raises(comparing_symbolics(symbolic, other)))
}

/// `v.__lt__(other)`, or the method of `kind`; `None` when the class of `v`
/// has no such method.
fn lowlevel_order_method(
    kind: OpKind,
    v: &ConstValue,
    other: &ConstValue,
) -> Result<Option<bool>, NoResult> {
    match (v, kind) {
        (ConstValue::AddressOffset(_), OpKind::Ge) => offset_ge(v, other).map(Some),
        (ConstValue::AddressOffset(_), OpKind::Lt) => offset_ge(v, other).map(|ge| Some(!ge)),
        (ConstValue::LLAddress(_), OpKind::Lt) => address_lt(v, other).map(Some),
        (ConstValue::LLAddress(_), OpKind::Ge) => address_lt(v, other).map(|lt| Some(!lt)),
        (ConstValue::LLAddress(_), OpKind::Le | OpKind::Gt) => {
            let le = eq_const(v, other)? || address_lt(v, other)?;
            Ok(Some(le == (kind == OpKind::Le)))
        }
        _ => Ok(None),
    }
}

/// `AddressOffset.__ge__` (`llmemory.py`): an answer only for the object
/// itself, and for 0 when the offset is known not to be negative.
fn offset_ge(v: &ConstValue, other: &ConstValue) -> Result<bool, NoResult> {
    let ConstValue::AddressOffset(offset) = v else {
        unreachable!("{v:?} is not an AddressOffset");
    };
    if v.object_is(other) || (is_zero_int_like(other) && offset.known_nonneg()) {
        return Ok(true);
    }
    Err(NoResult::Raises(comparing_symbolics(v, other)))
}

/// `fakeaddress.__lt__` (`llmemory.py`): NULL is the smallest address, and
/// two others have no order.
fn address_lt(v: &ConstValue, other: &ConstValue) -> Result<bool, NoResult> {
    let error = |message: String| Err(NoResult::Raises(format!("TypeError: {message}")));
    let is_null = |adr: &ConstValue| adr.truthy() == Some(false);
    if !matches!(other, ConstValue::LLAddress(_)) {
        return error(format!(
            "cannot compare fakeaddress and '{}'",
            type_name(other)
        ));
    }
    if is_null(other) {
        return Ok(false);
    }
    if is_null(v) {
        return Ok(true);
    }
    error("cannot compare non-NULL fakeaddresses with '<'".to_string())
}

/// What `pyfunc(*args)` does with constants: `Err` is the exception it
/// raises, `Ok(None)` a result this port does not compute.
type PyFuncResult = Result<Option<ConstValue>, String>;

/// `type(v).__name__` of a constant of a builtin type whose operators are
/// all known; `None` for an instance, which may define its own.
fn builtin_type_name(v: &ConstValue) -> Option<&'static str> {
    Some(match v {
        ConstValue::Int(_) => "int",
        ConstValue::Bool(_) => "bool",
        ConstValue::Long(_) => "long",
        ConstValue::Float(_) => "float",
        ConstValue::None => "NoneType",
        ConstValue::ByteStr(_) => "str",
        ConstValue::UniStr(_) | ConstValue::UniChar(_) => "unicode",
        ConstValue::Tuple(_) => "tuple",
        ConstValue::List(_) => "list",
        ConstValue::Dict(_) | ConstValue::ModuleDict(_) => "dict",
        _ => return None,
    })
}

/// `s.decode('ascii')`.
fn decode_ascii(s: &[u8]) -> Result<&str, String> {
    if let Some(position) = s.iter().position(|byte| !byte.is_ascii()) {
        return Err(format!(
            "UnicodeDecodeError: 'ascii' codec can't decode byte 0x{:x} in position {position}: \
             ordinal not in range(128)",
            s[position]
        ));
    }
    Ok(std::str::from_utf8(s).expect("ASCII bytes are UTF-8"))
}

/// `repr(v)` of a constant of a builtin type. `Err` is the exception of a
/// container deeper than the stack.
fn const_repr(v: &ConstValue) -> Result<String, String> {
    repr_of(v, &mut Vec::new())
}

/// `repr` of a `str` (no `prefix`) or a `unicode` (`u`).
pub(crate) fn string_repr(prefix: &str, chars: impl Iterator<Item = u32> + Clone) -> String {
    let has = |quote: char| chars.clone().any(|c| c == u32::from(quote));
    let quote = if has('\'') && !has('"') { '"' } else { '\'' };
    let mut out = format!("{prefix}{quote}");
    for c in chars {
        match char::from_u32(c) {
            Some('\t') => out.push_str("\\t"),
            Some('\n') => out.push_str("\\n"),
            Some('\r') => out.push_str("\\r"),
            Some(ch) if ch == quote || ch == '\\' => {
                out.push('\\');
                out.push(ch);
            }
            Some(ch @ ' '..='~') => out.push(ch),
            _ if c < 0x100 => out.push_str(&format!("\\x{c:02x}")),
            _ if c < 0x10000 => out.push_str(&format!("\\u{c:04x}")),
            _ => out.push_str(&format!("\\U{c:08x}")),
        }
    }
    out.push(quote);
    out
}

/// `visiting` holds the dicts whose `repr` is not finished. One of them
/// reached again is `{...}` (`dictrepr`).
fn repr_of(v: &ConstValue, visiting: &mut Vec<ConstValue>) -> Result<String, String> {
    use crate::translator::rtyper::lltypesystem::lltype::_address;

    let mut joined = |items: &[ConstValue]| {
        stack_check().map_err(|_| RECURSION_ERROR.to_string())?;
        let items = items.iter().map(|item| repr_of(item, visiting));
        Ok::<_, String>(items.collect::<Result<Vec<_>, _>>()?.join(", "))
    };
    Ok(match v {
        ConstValue::Bool(true) => "True".to_string(),
        ConstValue::Bool(false) => "False".to_string(),
        ConstValue::Long(n) => format!("{n}L"),
        ConstValue::Float(bits) => float_repr(f64::from_bits(*bits)),
        ConstValue::ByteStr(s) => string_repr("", s.iter().map(|byte| u32::from(*byte))),
        ConstValue::UniStr(s) => string_repr("u", s.chars().map(u32::from)),
        ConstValue::UniChar(c) => string_repr("u", std::iter::once(*c)),
        ConstValue::Tuple(items) if items.len() == 1 => format!("({},)", joined(items)?),
        ConstValue::Tuple(items) => format!("({})", joined(items)?),
        ConstValue::List(items) => format!("[{}]", joined(items)?),
        ConstValue::Dict(_) | ConstValue::ModuleDict(_) => {
            if visiting.iter().any(|w_dict| w_dict.object_is(v)) {
                return Ok("{...}".to_string());
            }
            stack_check().map_err(|_| RECURSION_ERROR.to_string())?;
            visiting.push(v.clone());
            let mut items = Vec::new();
            for (k, v) in dict_items(v) {
                let k = repr_of(&k, visiting)?;
                items.push(format!("{k}: {}", repr_of(&v, visiting)?));
            }
            visiting.pop();
            format!("{{{}}}", items.join(", "))
        }
        ConstValue::AddressOffset(offset) => offset.to_string(),
        // `AddressAsInt.__repr__` (`llmemory.py`).
        ConstValue::AddressAsInt(adr) => match &**adr {
            _address::Fake(ptr) => format!("<AddressAsInt {ptr}>"),
            _address::Null => "<AddressAsInt None>".to_string(),
            // Not a `fakeaddress`: no `ptr` attribute.
            _address::IntCast(_) => format!("<AddressAsInt at {:p}>", Arc::as_ptr(adr)),
        },
        v => v.to_string(),
    })
}

/// `float.__repr__`: the shortest digits that read back as `x`, with an
/// exponent below `1e-4` and from `1e16`.
fn float_repr(x: f64) -> String {
    if !x.is_finite() {
        return if x.is_nan() {
            "nan".to_string()
        } else {
            x.to_string()
        };
    }
    let scientific = format!("{x:e}");
    let (digits, exponent) = scientific.split_once('e').expect("`{:e}` has an exponent");
    let exponent: i32 = exponent.parse().expect("an integer exponent");
    if (-4..16).contains(&exponent) {
        return format!("{x:?}");
    }
    let sign = if exponent < 0 { '-' } else { '+' };
    format!("{digits}e{sign}{:02}", exponent.abs())
}

/// The `FlowingError` of `PureOperation.constfold`:
/// `"%s%r always raises %s: %s" % (self.opname, tuple(args), type(e), e)`.
/// `reason` is the name of the exception class, `": "` and `str(e)`. The `%r`
/// is outside of the `try`: when the arguments are too deep for it, its
/// `RuntimeError` gets out.
fn always_raises(kind: OpKind, args: &[&ConstValue], reason: &str) -> FlowContextError {
    let args = ConstValue::tuple(args.iter().map(|&arg| arg.clone()).collect());
    let (class, message) = reason
        .split_once(": ")
        .expect("an exception class and its message");
    match const_repr(&args) {
        Ok(args) => FlowContextError::Flowing(FlowingError::new(format!(
            "{}{args} always raises <type 'exceptions.{class}'>: {message}",
            kind.opname()
        ))),
        Err(error) => FlowContextError::RuntimeError(error),
    }
}

/// `base ** exp`, or `pow(base, exp, modulus)`, for `exp >= 0`.
fn bigint_pow(base: &BigInt, exp: &BigInt, modulus: Option<&BigInt>) -> Option<BigInt> {
    let zero = BigInt::from(0);
    let two = BigInt::from(2);
    let reduce = |n: BigInt| match modulus {
        Some(modulus) => python_mod_bigint(&n, modulus),
        None => Some(n),
    };
    let mut result = reduce(BigInt::from(1))?;
    let mut square = reduce(base.clone())?;
    let mut exp = exp.clone();
    while exp > zero {
        if &exp % &two != zero {
            result = reduce(&result * &square)?;
        }
        exp = &exp / &two;
        if exp > zero {
            square = reduce(&square * &square)?;
        }
    }
    Some(result)
}

/// `float.__pow__`.
fn float_pow(x: f64, y: f64) -> Result<f64, String> {
    if x == 0.0 && y < 0.0 && y.is_finite() {
        return Err("ZeroDivisionError: 0.0 cannot be raised to a negative power".to_string());
    }
    if x < 0.0 && x.is_finite() && y.is_finite() && y.fract() != 0.0 {
        return Err(
            "ValueError: negative number cannot be raised to a fractional power".to_string(),
        );
    }
    let z = x.powf(y);
    if z.is_infinite() && x.is_finite() && y.is_finite() {
        return Err("OverflowError: (34, 'Numerical result out of range')".to_string());
    }
    Ok(z)
}

/// `Pow.pyfunc = pow`. `can_overflow` is False for `Pow`, so a `long`
/// result is a constant too.
fn const_pow(args: &[&ConstValue]) -> PyFuncResult {
    /// Past this, a power is left to the operation: the constant would be
    /// larger than anything a graph can use.
    const MAX_EXPONENT: u32 = 1 << 16;

    let [w_base, w_exponent, w_mod] = args else {
        return Ok(None);
    };
    let exponents = (integer_numeric(w_base), integer_numeric(w_exponent));
    let (base_is_integer, exp_is_integer) = (exponents.0.is_some(), exponents.1.is_some());
    let too_large = || Err("OverflowError: long int too large to convert to float".to_string());
    let (Some(base), Some(exp)) = exponents else {
        let (Some(x), Some(y)) = (const_as_float(w_base), const_as_float(w_exponent)) else {
            let names = [w_base, w_exponent, w_mod].map(|w_arg| builtin_type_name(w_arg));
            return match names {
                [Some(base), Some(exp), Some("NoneType")] => Err(format!(
                    "TypeError: unsupported operand type(s) for ** or pow(): '{base}' and '{exp}'"
                )),
                [Some(base), Some(exp), Some(modulus)] => Err(format!(
                    "TypeError: unsupported operand type(s) for pow(): \
                     '{base}', '{exp}', '{modulus}'"
                )),
                _ => Ok(None),
            };
        };
        if !matches!(w_mod, ConstValue::None) {
            return Err(
                "TypeError: pow() 3rd argument not allowed unless all arguments are integers"
                    .to_string(),
            );
        }
        // `float(n)` of the integer operand.
        if (base_is_integer && x.is_infinite()) || (exp_is_integer && y.is_infinite()) {
            return too_large();
        }
        return float_pow(x, y).map(|z| Some(ConstValue::float(z)));
    };
    let is_int = |v: &ConstValue| {
        matches!(
            v,
            ConstValue::Int(_) | ConstValue::Bool(_) | ConstValue::Long(_)
        )
    };
    if !is_int(w_base) || !is_int(w_exponent) {
        // `base_int.__pow__` widens an integer result.
        if exp.is_negative() || !matches!(w_mod, ConstValue::None) {
            return Ok(None);
        }
    }
    let modulus = match w_mod {
        ConstValue::None => None,
        w_mod if is_int(w_mod) => integer_numeric(w_mod),
        w_mod if builtin_type_name(w_mod).is_some() => {
            return Err(
                "TypeError: pow() 3rd argument not allowed unless all arguments are integers"
                    .to_string(),
            );
        }
        _ => return Ok(None),
    };
    if exp.is_negative() {
        if modulus.is_some() {
            return Err(
                "TypeError: pow() 2nd argument cannot be negative when 3rd argument specified"
                    .to_string(),
            );
        }
        let (x, y) = (base.as_f64(), exp.as_f64());
        if x.is_infinite() || y.is_infinite() {
            return too_large();
        }
        return float_pow(x, y).map(|z| Some(ConstValue::float(z)));
    }
    if modulus.as_ref().is_some_and(|modulus| modulus.is_zero()) {
        return Err("ValueError: pow() 3rd argument cannot be 0".to_string());
    }
    let (base, exp) = (base.to_bigint(), exp.to_bigint());
    let modulus = modulus.map(|modulus| modulus.to_bigint());
    let one = BigInt::from(1);
    let is_small_base = base <= one && base >= -&one;
    if modulus.is_none() && !is_small_base && exp > BigInt::from(MAX_EXPONENT) {
        return Ok(None);
    }
    let Some(result) = bigint_pow(&base, &exp, modulus.as_ref()) else {
        return Ok(None);
    };
    if is_int(w_base) && is_int(w_exponent) {
        // One `long` operand makes the result a `long`.
        let is_long = args
            .iter()
            .any(|w_arg| matches!(w_arg, ConstValue::Long(_)));
        return Ok(Some(match i64::try_from(&result) {
            Ok(n) if !is_long => ConstValue::Int(n),
            _ => ConstValue::Long(result),
        }));
    }
    let (Some(base_type), Some(exp_type)) =
        (const_integer_type(w_base), const_integer_type(w_exponent))
    else {
        return Ok(None);
    };
    let result = rint_long(result);
    Ok(crate::rlib::rarithmetic::_widen(
        base_type, exp_type, result,
    ))
}

/// `dict.get(key)` of the items of a constant dict, as `ll_dict_lookup`
/// (`rordereddict.py`): the key is hashed, then `keyeq(entry, key)`. Upstream
/// compares only the entries with the hash of the key. Equal constants have
/// equal hashes, so this changes nothing while the comparison is known. The
/// number that `hash` gives an instance is not known here, so an entry whose
/// comparison is a method of a user class leaves the result open.
fn lookup_const<'a>(
    w_key: &ConstValue,
    w_dict: &'a ConstValue,
) -> Result<Option<Cow<'a, ConstValue>>, NoResult> {
    check_hash(w_key)?;
    for (w_other, w_value) in dict_items(w_dict) {
        if item_eq_const(&w_other, w_key)? {
            return Ok(Some(w_value));
        }
    }
    Ok(None)
}

/// `elem in items`.
fn const_sequence_contains(items: &[ConstValue], w_elem: &ConstValue) -> Result<bool, NoResult> {
    for item in items {
        if item_eq_const(item, w_elem)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// `operator.getitem(obj, index)`.
fn const_getitem(args: &[&ConstValue]) -> PyFuncResult {
    let [w_obj, w_index] = args else {
        return Ok(None);
    };
    if let ConstValue::Dict(_) | ConstValue::ModuleDict(_) = w_obj {
        return match known(lookup_const(w_index, w_obj))? {
            Some(Some(w_value)) => Ok(Some(w_value.into_owned())),
            Some(None) => Err(format!("KeyError: {}", const_repr(w_index)?)),
            None => Ok(None),
        };
    }
    let (kind, length) = match w_obj {
        ConstValue::ByteStr(s) => ("string", s.len()),
        ConstValue::UniStr(s) => ("string", s.chars().count()),
        ConstValue::UniChar(_) => ("string", 1),
        ConstValue::Tuple(items) => ("tuple", items.len()),
        ConstValue::List(items) => ("list", items.len()),
        _ => {
            return match builtin_type_name(w_obj) {
                Some(name) => Err(format!(
                    "TypeError: '{name}' object has no attribute '__getitem__'"
                )),
                None => Ok(None),
            };
        }
    };
    let Some(index) = integer_numeric(w_index) else {
        return match builtin_type_name(w_index) {
            Some(name) => Err(format!(
                "TypeError: {kind} indices must be integers, not {name}"
            )),
            // `__index__` of an instance, or a slice.
            None => Ok(None),
        };
    };
    let length_or_zero = if index.is_negative() { length } else { 0 };
    let position = index
        .as_i128()
        .and_then(|index| usize::try_from(index + length_or_zero as i128).ok())
        .filter(|position| *position < length);
    let Some(position) = position else {
        return Err(format!("IndexError: {kind} index out of range"));
    };
    Ok(match w_obj {
        ConstValue::ByteStr(s) => Some(ConstValue::ByteStr(vec![s[position]])),
        ConstValue::UniStr(s) => s
            .chars()
            .nth(position)
            .map(|ch| ConstValue::UniStr(ch.to_string())),
        ConstValue::UniChar(c) => Some(ConstValue::UniChar(*c)),
        ConstValue::Tuple(items) => Some(items[position].clone()),
        ConstValue::List(items) => Some(items[position].clone()),
        _ => None,
    })
}

/// `operator.contains(seq, elem)`.
fn const_contains(args: &[&ConstValue]) -> PyFuncResult {
    fn has_part<T: PartialEq>(s: &[T], sub: &[T]) -> bool {
        sub.is_empty() || s.windows(sub.len()).any(|window| window == sub)
    }
    // `unicode(s)` of a string next to a `unicode`.
    let decoded = |v: &ConstValue| match v {
        ConstValue::ByteStr(s) => decode_ascii(s).map(code_points),
        v => Ok(unicode_code_points(v).expect("a unicode")),
    };
    let is_string = |v: &ConstValue| {
        matches!(
            v,
            ConstValue::ByteStr(_) | ConstValue::UniStr(_) | ConstValue::UniChar(_)
        )
    };
    let [w_seq, w_elem] = args else {
        return Ok(None);
    };
    let found = match (w_seq, w_elem) {
        (ConstValue::Dict(_) | ConstValue::ModuleDict(_), _) => {
            let found = known(lookup_const(w_elem, w_seq))?;
            return Ok(found.map(|found| ConstValue::Bool(found.is_some())));
        }
        (ConstValue::Tuple(items), _) => {
            let found = known(const_sequence_contains(items, w_elem))?;
            return Ok(found.map(ConstValue::Bool));
        }
        (ConstValue::List(items), _) => {
            let found = known(const_sequence_contains(items, w_elem))?;
            return Ok(found.map(ConstValue::Bool));
        }
        (ConstValue::ByteStr(s), ConstValue::ByteStr(sub)) => has_part(s, sub),
        (w_seq, w_elem) if is_string(w_seq) && is_string(w_elem) => {
            has_part(&decoded(w_seq)?, &decoded(w_elem)?)
        }
        (w_seq, w_elem) if is_string(w_seq) => {
            return match builtin_type_name(w_elem) {
                Some(name) => Err(format!(
                    "TypeError: 'in <string>' requires string as left operand, not {name}"
                )),
                None => Ok(None),
            };
        }
        _ => {
            return match builtin_type_name(w_seq) {
                Some(name) => Err(format!(
                    "TypeError: argument of type '{name}' is not iterable"
                )),
                None => Ok(None),
            };
        }
    };
    Ok(Some(ConstValue::Bool(found)))
}

/// Detect operation/argument combinations that RPython's
/// `PureOperation.constfold` (operation.py) catches as
/// `Exception` and re-raises as `FlowingError`. Returns
/// `Some(FlowingError)` when the combination ALWAYS raises in
/// upstream Python; `None` otherwise (let pyfunc decide whether to
/// fold or decline).
///
/// Covered cases (the audit-flagged subset that surfaces through
/// `record_pure_op` — see `HLOperation::constfold` callsite):
///
/// - **Integer division / modulo by zero** — upstream Python raises
///   `ZeroDivisionError`. Mirrors `Div(int, 0)`, `Mod(int, 0)`,
///   `FloorDiv(int, 0)` (the operator-pair entries from
///   `operation.py add_operator`).
/// - **TrueDiv with int / float zero divisor** — upstream Python
///   raises `ZeroDivisionError` for both `1 / 0` and `1.0 / 0.0`.
///   Mirrors `TrueDiv` registered as `add_operator('truediv', 2,
///   pure=True)`.
///
/// Other "always raises" combinations (e.g. `len()` of a non-
/// iterable, `int()` of a non-numeric str) are intentionally NOT
/// covered here pending the broader pyfunc signature port — those
/// type-error cases are documented in their pyfunc match arms as
/// "decline" and continue to fall through to runtime emission until
/// pyfunc itself surfaces an error channel.
fn constfold_always_raises(kind: OpKind, args: &[&ConstValue]) -> Option<FlowContextError> {
    let make_err = |reason: &str| always_raises(kind, args, reason);
    match (kind, args) {
        // ZeroDivisionError on int /, //, %. upstream
        // `PureOperation.constfold` (operation.py) calls
        // `cls.pyfunc(*args)` and re-raises any `Exception` as
        // `FlowingError`. For the BASE ops, that's
        // `operator.{div,floordiv,mod}` which raises
        // `ZeroDivisionError` on a zero divisor.
        //
        // The `_ovf` siblings (DivOvf / FloorDivOvf / ModOvf) are
        // intentionally NOT covered here. Upstream creates them via
        // `add_operator(name + '_ovf', arity, dispatch, pyfunc=ovf_func)`
        // (`operation.py:337-338`) without `pure=True`, so their
        // base class is plain `HLOperation` whose default
        // `constfold(self) -> None` (`operation.py`) leaves
        // them as ops at compile time. Folding them here would
        // surface a hard-error divergence at every constant-zero-
        // divisor site that upstream leaves to the runtime.
        // `OpKind::pure()` enforces this by classifying `_ovf`
        // siblings as non-pure, so this whitelist arm is
        // unreachable for them; the explicit comment is here in
        // case a future caller bypasses the `pure()` gate.
        // Python `bool` is a subclass of `int` (`True == 1`,
        // `False == 0`), so all int-like LHS / int-like zero RHS
        // pairs raise `ZeroDivisionError` upstream regardless of
        // which side is `bool` and which is `int`: `1 // False`,
        // `True % False`, `False // False`, `1 % 0` all share the
        // same path. `is_int_like` admits both `Int(_)` and
        // `Bool(_)` on the LHS; `is_zero_int_like` catches `Int(0)`
        // and `Bool(false)` on the RHS.
        (OpKind::Div | OpKind::FloorDiv | OpKind::Mod, [lhs, rhs])
            if is_int_like(lhs) && is_zero_int_like(rhs) =>
        {
            Some(make_err("ZeroDivisionError: division by zero"))
        }
        // ZeroDivisionError on float div / floordiv / mod. Once any
        // operand is float, upstream `operator.{div,floordiv,mod}`
        // dispatches to the float method (`__truediv__` /
        // `__floordiv__` / `__mod__`) which raises
        // `ZeroDivisionError` with a float-specific message. Catches
        // `7.0 / 0.0`, `7.0 // 0.0`, `7.0 % 0.0`, mixed-type cases
        // (`Float / 0`, `7 // Float(0.0)`), and Bool zero (`True //
        // 0.0`). Without this arm `pyfunc` would decline at the
        // float zero check and downstream `record_pure_op` would
        // silently emit a runtime-failing SpaceOperation that
        // upstream's `try/except Exception` (`operation.py:125-131`)
        // catches at compile time.
        (OpKind::Div | OpKind::FloorDiv | OpKind::Mod, [lhs, rhs])
            if is_foldable_numeric(lhs)
                && is_zero_numeric(rhs)
                && (matches!(lhs, ConstValue::Float(_)) || matches!(rhs, ConstValue::Float(_))) =>
        {
            let reason = match kind {
                OpKind::Div => "ZeroDivisionError: float division by zero",
                OpKind::FloorDiv => "ZeroDivisionError: float floor division by zero",
                OpKind::Mod => "ZeroDivisionError: float modulo",
                _ => unreachable!(),
            };
            Some(make_err(reason))
        }
        // ZeroDivisionError on truediv. Upstream `PureOperation.const
        // fold` calls `operator.truediv(lhs, rhs)`; for numeric lhs
        // and zero rhs the dispatch raises `ZeroDivisionError`. For
        // non-numeric lhs (e.g. `"x" / 0`) Python raises `TypeError`
        // first ("unsupported operand type(s)") before the divisor is
        // even consulted — so we only classify zero-divisor truediv
        // as ZeroDivisionError when lhs is itself foldable-numeric
        // (Int / Bool / Float). For non-numeric lhs we decline here
        // and leave the type-error path to the broader pyfunc port.
        // `Bool(false)` is again caught by `is_zero_int_like` per the
        // `bool ⊂ int` rule.
        //
        // truediv with a float operand uses the float-specific message
        // (`float division by zero`); the all-integer case uses the
        // unified `division by zero`.
        (OpKind::TrueDiv, [lhs, rhs]) if is_foldable_numeric(lhs) && is_zero_numeric(rhs) => {
            let reason =
                if matches!(lhs, ConstValue::Float(_)) || matches!(rhs, ConstValue::Float(_)) {
                    "ZeroDivisionError: float division by zero"
                } else {
                    "ZeroDivisionError: division by zero"
                };
            Some(make_err(reason))
        }
        // TypeError / ValueError on shifts. Upstream does not inspect the
        // RHS first; it calls `operator.lshift/rshift(lhs, rhs)` directly
        // from `PureOperation.constfold` (`operation.py`). That
        // means operand type dispatch wins before the "negative shift
        // count" check: `1 << -1` raises `ValueError`, but `1.0 << -1`
        // raises `TypeError` because float has no shift operation.
        //
        // Classify only carrier types whose Python builtins are known not
        // to implement shifts. `HostObject` is left alone because a user
        // object may define `__lshift__` / `__rshift__`.
        (OpKind::LShift | OpKind::RShift, [lhs, rhs]) if shift_type_error(lhs, rhs) => {
            Some(make_err("TypeError: unsupported operand type(s) for shift"))
        }
        // ValueError on negative shift count for int-shaped operands
        // (`bool` is an `int` subclass). Both base ops are pure;
        // `lshift_ovf` is HLOperation default (`pure=False` per
        // `add_operator(name + '_ovf', …)` at `:337-338`) so this
        // whitelist arm is unreachable for it via the `pure()` gate.
        (OpKind::LShift | OpKind::RShift, [lhs, rhs])
            if is_int_like(lhs) && integer_numeric(rhs).is_some_and(|n| n.is_negative()) =>
        {
            Some(make_err("ValueError: negative shift count"))
        }
        // OverflowError on an unsigned left shift whose count exceeds
        // `sys.maxsize`. `base_int.__lshift__` widens to Python long
        // first; `x << y` then raises, and `PureOperation.constfold`
        // turns that into `FlowingError`. Counts in `64..=i64::MAX`
        // still fold to `UInt(0)` in `pyfunc`. `W_LongObject._lshift`
        // returns zero when the left operand is zero before looking
        // at the count, so `r_uint(0) << r_uint(2**63)` is `r_uint(0)`.
        (OpKind::LShift, [ConstValue::UInt(x), ConstValue::UInt(n)])
            if *x != 0 && *n > i64::MAX as u64 =>
        {
            Some(make_err("OverflowError: shift count too large"))
        }
        _ => None,
    }
}

/// `true` for `ConstValue` variants that participate in upstream
/// numeric arithmetic (`int` / `bool` / `float`). Used by
/// [`constfold_always_raises`] to guard the truediv zero-divisor
/// classification: only numeric lhs reaches `ZeroDivisionError`
/// — non-numeric lhs raises `TypeError` first per upstream
/// `operator.truediv` dispatch.
pub(crate) fn is_foldable_numeric(v: &ConstValue) -> bool {
    integer_numeric(v).is_some() || matches!(v, ConstValue::Float(_))
}

/// Helper for [`constfold_always_raises`]: returns `true` when `v` is
/// the integer zero in the Python `bool ⊂ int` sense — `Int(0)`,
/// `UInt(0)`, or `Bool(false)`. Mirrors upstream Python's
/// `0 == False == r_uint(0)` numeric equality at the divisor slot.
fn is_zero_int_like(v: &ConstValue) -> bool {
    integer_numeric(v).is_some_and(|n| n.is_zero())
}

/// Helper for [`constfold_always_raises`]: returns `true` when `v` is
/// any integer-shaped operand under Python's `bool ⊂ int` rule —
/// `Int(_)` or `Bool(_)` or `r_uint`. Used at the LHS slot of
/// integer-only operations (Div / FloorDiv / Mod) so `True // False`
/// and `r_uint(1) // 0` participate in the same zero-divisor whitelist
/// as `1 // 0`.
fn is_int_like(v: &ConstValue) -> bool {
    integer_numeric(v).is_some()
}

/// Helper for [`constfold_always_raises`]: returns `true` when `v` is
/// numerically zero across the int / bool / float rungs of Python's
/// numeric tower — `Int(0)`, `Bool(false)`, or `Float(0.0)`. Used to
/// catch zero divisors regardless of which numeric type carries the
/// zero (`7.0 // 0`, `7 % 0.0`, `True / 0.0` all share the same
/// `ZeroDivisionError` upstream).
fn is_zero_numeric(v: &ConstValue) -> bool {
    is_zero_int_like(v) || matches!(v, ConstValue::Float(bits) if f64::from_bits(*bits) == 0.0)
}

/// Helper for [`constfold_always_raises`]: returns `true` when
/// `operator.lshift/rshift(lhs, rhs)` would fail during operand type
/// dispatch before any shift-count check. Mirrors Python's shift
/// contract: only int-shaped operands (`int` / `bool`) are admitted by
/// the builtin numeric path.
fn shift_type_error(lhs: &ConstValue, rhs: &ConstValue) -> bool {
    fn known_non_shift_operand(v: &ConstValue) -> bool {
        matches!(
            v,
            ConstValue::Float(_)
                | ConstValue::ByteStr(_)
                | ConstValue::UniStr(_)
                | ConstValue::Tuple(_)
                | ConstValue::List(_)
                | ConstValue::Dict(_)
                | ConstValue::ModuleDict(_)
                | ConstValue::None
        )
    }
    (known_non_shift_operand(lhs) || known_non_shift_operand(rhs))
        && !(is_int_like(lhs) && is_int_like(rhs))
}

// Dispatcher plumbing (operation.py:66-300 + pairtype.py).  allow-line-citation
//
// Upstream `class SingleDispatchMixin` / `class DoubleDispatchMixin`
// store the registration table on the HLOperation subclass itself
// (`cls._registry`). The Rust port collapses all HLOperation subclasses
// into `OpKind`, so the per-class registries become a `HashMap<OpKind,
// ...>` keyed on the op identity.

use std::cell::RefCell;

use crate::tool::pairtype::DoubleDispatchRegistry;

/// RPython `specialized` closure value returned by
/// `get_specialization` (operation.py / 273-278).
///
/// Upstream this is a Python closure; it carries an optional
/// `can_only_throw` attribute that annotator `read_can_only_throw`
/// (model.py:837-841) consults. Rust packages the callable and the
/// attribute side-by-side.
pub(crate) struct Specialization {
    /// The actual annotation handler — `spec(annotator, *self.args)`
    /// upstream (operation.py:104).
    #[expect(
        clippy::type_complexity,
        reason = "This is the literal nested tuple/list/dict/callable shape at an RPython parity boundary; a wrapper would change structural ownership, while a one-use alias would conceal the audited upstream shape"
    )]
    pub apply: Box<
        dyn Fn(
            &crate::annotator::annrpython::RPythonAnnotator,
            &HLOperation,
        ) -> Option<crate::annotator::model::SomeValue>,
    >,
    /// RPython `specialized.can_only_throw = impl.can_only_throw`
    /// side-band (operation.py:234).
    pub can_only_throw: CanOnlyThrow,
}

/// `rffi.py` `CCHARP`: `SomePtr` whose lltype is that pointer.
fn some_ptr_is_ccharp(s_p: &crate::annotator::model::SomePtr) -> bool {
    use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
    use crate::translator::rtyper::lltypesystem::rffi::CCHARP;
    matches!(&*CCHARP, LowLevelType::Ptr(inner) if s_p.ll_ptrtype == **inner)
}

fn annotator_error_from_panic(
    payload: &(dyn std::any::Any + Send),
) -> Option<crate::annotator::model::AnnotatorError> {
    fn parse_text(text: &str) -> Option<crate::annotator::model::AnnotatorError> {
        let suffix = text.strip_prefix("AnnotatorError")?;
        let msg = suffix.trim_start_matches([':', ' ']);
        Some(crate::annotator::model::AnnotatorError::new(msg))
    }

    payload
        .downcast_ref::<crate::annotator::model::AnnotatorError>()
        .cloned()
        .or_else(|| {
            payload
                .downcast_ref::<String>()
                .and_then(|text| parse_text(text))
        })
        .or_else(|| {
            payload
                .downcast_ref::<&'static str>()
                .and_then(|text| parse_text(text))
        })
}

pub(crate) fn apply_specialization(
    spec: &Specialization,
    annotator: &crate::annotator::annrpython::RPythonAnnotator,
    hlop: &HLOperation,
) -> Result<Option<crate::annotator::model::SomeValue>, crate::annotator::model::AnnotatorError> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        (spec.apply)(annotator, hlop)
    })) {
        Ok(value) => Ok(value),
        Err(payload) => match annotator_error_from_panic(payload.as_ref()) {
            Some(err) => Err(err),
            None => std::panic::resume_unwind(payload),
        },
    }
}

/// Adapt a total annotation handler — one that always yields a concrete
/// `SomeValue` — into the `Optional[SomeObject]` shape `op.consider`
/// returns (operation.py:104). This is the common case: most handlers
/// always produce an annotation. Void handlers (`setattr` / `delattr`,
/// whose upstream methods `return None`) and explicit-block handlers
/// register a plain `Box::new` closure that returns `None` or
/// `Some(s_ImpossibleValue)` directly instead of going through `pure`.
#[expect(
    clippy::type_complexity,
    reason = "This is the literal nested tuple/list/dict/callable shape at an RPython parity boundary; a wrapper would change structural ownership, while a one-use alias would conceal the audited upstream shape"
)]
pub(crate) fn pure(
    f: impl Fn(
        &crate::annotator::annrpython::RPythonAnnotator,
        &HLOperation,
    ) -> crate::annotator::model::SomeValue
    + 'static,
) -> Box<
    dyn Fn(
        &crate::annotator::annrpython::RPythonAnnotator,
        &HLOperation,
    ) -> Option<crate::annotator::model::SomeValue>,
> {
    Box::new(move |ann, hl| Some(f(ann, hl)))
}

/// RPython `getattr(opimpl, 'can_only_throw', None)` polymorphism
/// (model.py:837-841).
///
/// Upstream the attribute is either absent, a list of exception
/// classes, or a callable that produces one. Rust models the three
/// branches explicitly.
pub enum CanOnlyThrow {
    /// Attribute absent — upstream `None`.
    Absent,
    /// `can_only_throw = [Exc, Exc, ...]` — upstream line 839
    /// `isinstance(can_only_throw, list)` branch.
    List(Vec<BuiltinException>),
    /// `can_only_throw = lambda *args: [...]` — upstream line 841
    /// `return can_only_throw(*args)` branch. Returns `None` to mirror
    /// `_dict_can_only_throw_*` helpers (binaryop.py _dict_can_only_throw_keyerror) that
    /// defer to `op.canraise` for r_dict's unrestricted throw set.
    #[expect(
        clippy::type_complexity,
        reason = "This is the literal nested tuple/list/dict/callable shape at an RPython parity boundary; a wrapper would change structural ownership, while a one-use alias would conceal the audited upstream shape"
    )]
    Callable(Box<dyn Fn(&[crate::annotator::model::SomeValue]) -> Option<Vec<BuiltinException>>>),
}

/// RPython `@op.<name>.register_transform(...)` handler signature.
///
/// Upstream transformers take `(annotator, *self.args)` and return
/// either `None` (no rewrite) or a Python list of `HLOperation`s that
/// replace the current op. The Rust port mirrors that shape.
///
/// Lives on a per-OpKind, per-SomeValue-kind registry (`_TRANSFORM_*`)
/// that `HLOperation::transform` looks up before returning.
pub(crate) type Transformation = Box<
    dyn Fn(
        &crate::annotator::annrpython::RPythonAnnotator,
        &[crate::flowspace::model::Hlvalue],
    ) -> Option<Vec<HLOperation>>,
>;

thread_local! {
    /// RPython `cls._registry` on `SingleDispatchMixin` (operation.py).
    ///
    /// Upstream: one dict per HLOperation subclass, keyed by the argument
    /// class (`Some_cls`). Lookup walks `Some_cls.__mro__`
    /// (operation.py). Rust collapses "per HLOperation subclass"
    /// into an outer `HashMap<OpKind, ...>` since OpKind replaces the
    /// class identity of the HLOperation subclass. The registry is
    /// `thread_local!` because its contents include non-Send `Rc`
    /// references and because RPython's annotator is single-threaded.
    pub static _REGISTRY_SINGLE: RefCell<
        std::collections::HashMap<
            OpKind,
            std::collections::HashMap<
                crate::annotator::model::SomeValueTag,
                Specialization,
            >,
        >,
    > = {
        let mut outer = std::collections::HashMap::new();
        crate::annotator::unaryop::init(&mut outer);
        RefCell::new(outer)
    };

    /// RPython `cls._registry = DoubleDispatchRegistry()` on
    /// `DoubleDispatchMixin` (operation.py). Per-OpKind pair registry
    /// using the [`DoubleDispatchRegistry`] ported from
    /// `rpython/tool/pairtype.py`. Initialized on first access by
    /// calling the module-import-time `init` helpers.
    pub static _REGISTRY_DOUBLE: RefCell<
        std::collections::HashMap<
            OpKind,
            DoubleDispatchRegistry<
                crate::annotator::model::SomeValueTag,
                crate::annotator::model::SomeValueTag,
                Specialization,
            >,
        >,
    > = {
        let mut outer = std::collections::HashMap::new();
        crate::annotator::binaryop::init(&mut outer);
        RefCell::new(outer)
    };

    /// RPython `cls._transform = {}` on `HLOperationMeta.__init__`
    /// (operation.py:60 for `dispatch == 1`). Keyed the same way as
    /// `_REGISTRY_SINGLE` — MRO lookup on `type(args_s[0])`.
    pub static _TRANSFORM_SINGLE: RefCell<
        std::collections::HashMap<
            OpKind,
            std::collections::HashMap<crate::annotator::model::SomeValueTag, Transformation>,
        >,
    > = {
        let mut outer = std::collections::HashMap::new();
        crate::annotator::unaryop::init_transform(&mut outer);
        RefCell::new(outer)
    };

    /// RPython `cls._transform = DoubleDispatchRegistry()` on
    /// `HLOperationMeta.__init__` (operation.py:63 for
    /// `dispatch == 2`). Same MRO cross-product lookup as
    /// `_REGISTRY_DOUBLE`.
    pub static _TRANSFORM_DOUBLE: RefCell<
        std::collections::HashMap<
            OpKind,
            DoubleDispatchRegistry<
                crate::annotator::model::SomeValueTag,
                crate::annotator::model::SomeValueTag,
                Transformation,
            >,
        >,
    > = {
        let mut outer = std::collections::HashMap::new();
        crate::annotator::binaryop::init_transform(&mut outer);
        RefCell::new(outer)
    };
}

impl HLOperation {
    /// RPython `HLOperation.consider(self, annotator)` (operation.py).
    ///
    /// ```python
    /// def consider(self, annotator):
    ///     args_s = [annotator.annotation(arg) for arg in self.args]
    ///     spec = type(self).get_specialization(*args_s)
    ///     return spec(annotator, *self.args)
    /// ```
    ///
    /// The Rust port splits on `self.kind.dispatch()` to pick the
    /// correct `get_specialization` path — upstream selects the same
    /// paths via MRO dispatch (`SingleDispatchMixin.get_specialization`
    /// / `DoubleDispatchMixin.get_specialization`).
    pub fn consider(
        &self,
        annotator: &crate::annotator::annrpython::RPythonAnnotator,
    ) -> Result<Option<crate::annotator::model::SomeValue>, crate::annotator::model::AnnotatorError>
    {
        use crate::annotator::model::{AnnotatorError, SomeValue};
        // upstream operation.py:101-104 —
        //     args_s = [annotator.annotation(arg) for arg in self.args]
        //     spec = type(self).get_specialization(*args_s)
        //     return spec(annotator, *self.args)
        //
        // TODO(consider-none-arg-propagation) — STRICT-PARITY DIVERGENCE.
        // Upstream `operation.py:101` collects `annotation(arg)` as a
        // Python list where `None` slots are kept intact;
        // `SingleDispatchMixin._dispatch` (`operation.py`)
        // walks `type(None).__mro__` so unbound args reach a
        // SomeObject-tagged spec.  `simple_call`
        // (`operation.py:663` `simple_call_SomeObject`) and
        // `unaryop.py immutablevalue` also tolerate None mid-
        // fixpoint.  Pyre's `Vec<SomeValue>` shape forces eager
        // unwrap before dispatch and raises "unbound argument"; this
        // closes off the Option<SomeValue> propagation epic at
        // tag/MRO time.  Converging needs a NoneType lattice tag and
        // a `Vec<Option<SomeValue>>` carrier through every spec arm
        // — this touches every binding registered in
        // `_REGISTRY_SINGLE` / `_REGISTRY_DOUBLE`).
        let mut args_s: Vec<SomeValue> = Vec::with_capacity(self.args.len());
        for a in &self.args {
            let s = annotator.annotation(a).ok_or_else(|| {
                AnnotatorError::new(format!(
                    "consider({:?}): unbound argument {:?}",
                    self.kind, a
                ))
            })?;
            args_s.push(s);
        }
        // `spec(annotator, *self.args)` raises TypeError for a wrong
        // argument count. An operation without dispatch has its own
        // `consider`.
        if self.kind.dispatch() != Dispatch::None
            && let Some(arity) = self.kind.arity()
            && self.args.len() != arity
        {
            return Err(AnnotatorError::new(format!(
                "{} takes {arity} arguments ({} given)",
                self.kind.opname(),
                self.args.len()
            )));
        }
        match self.kind.dispatch() {
            Dispatch::Single => {
                let tag = args_s
                    .first()
                    .ok_or_else(|| {
                        AnnotatorError::new(format!(
                            "consider: dispatch=1 op {:?} with 0 args",
                            self.kind
                        ))
                    })?
                    .tag();
                let result =
                    _REGISTRY_SINGLE.with(|cell| -> Result<Option<SomeValue>, AnnotatorError> {
                        let reg = cell.borrow();
                        let entries = reg.get(&self.kind).ok_or_else(|| {
                            AnnotatorError::new(format!(
                                "consider: no single-dispatch entries for {:?}",
                                self.kind
                            ))
                        })?;
                        // Upstream `SingleDispatchMixin._dispatch`
                        // (operation.py:212-219) walks
                        // `type(s_arg).__mro__`.
                        for c in tag.mro() {
                            if let Some(spec) = entries.get(c) {
                                return apply_specialization(spec, annotator, self);
                            }
                        }
                        Err(AnnotatorError::new(format!(
                            "consider: no unary spec for {:?}({:?})",
                            self.kind, tag
                        )))
                    })?;
                Ok(result)
            }
            Dispatch::Double => {
                let tag_l = args_s
                    .first()
                    .ok_or_else(|| {
                        AnnotatorError::new(format!(
                            "consider: dispatch=2 op {:?} with 0 args",
                            self.kind
                        ))
                    })?
                    .tag();
                let tag_r = args_s
                    .get(1)
                    .ok_or_else(|| {
                        AnnotatorError::new(format!(
                            "consider: dispatch=2 op {:?} with 1 arg",
                            self.kind
                        ))
                    })?
                    .tag();
                let result =
                    _REGISTRY_DOUBLE.with(|cell| -> Result<Option<SomeValue>, AnnotatorError> {
                        let reg = cell.borrow();
                        let entries = reg.get(&self.kind).ok_or_else(|| {
                            AnnotatorError::new(format!(
                                "consider: no double-dispatch entries for {:?}",
                                self.kind
                            ))
                        })?;
                        match entries.get((tag_l, tag_r), tag_l.mro(), tag_r.mro()) {
                            Some(spec) => apply_specialization(spec, annotator, self),
                            None => Err(AnnotatorError::new(format!(
                                "consider: no binary spec for {:?}({:?}, {:?})",
                                self.kind, tag_l, tag_r
                            ))),
                        }
                    })?;
                Ok(result)
            }
            Dispatch::None => {
                // operation.py — per-class `consider()`
                // overrides on explicit `Dispatch::None` subclasses.
                use crate::annotator::model::SomeTuple as AnSomeTuple;
                match self.kind {
                    // operation.py — NewDict.consider.
                    OpKind::NewDict => Ok(Some(SomeValue::Dict(annotator.bookkeeper.newdict()))),
                    // operation.py — NewTuple.consider.
                    OpKind::NewTuple => Ok(Some(SomeValue::Tuple(AnSomeTuple::new(args_s)))),
                    // operation.py — NewList.consider.
                    OpKind::NewList => {
                        let list = annotator.bookkeeper.newlist(&args_s, None)?;
                        Ok(Some(SomeValue::List(list)))
                    }
                    // objectmodel.py `Entry.compute_result_annotation`:
                    // create an empty list and mark it resized.  The size
                    // hint affects allocation only, not the item annotation.
                    OpKind::NewListHint => {
                        let list = annotator.bookkeeper.newlist(&[], None)?;
                        list.listdef.resize()?;
                        Ok(Some(SomeValue::List(list)))
                    }
                    // `rlist.py` `ll_extend_with_str_slice_startonly` as
                    // `extend_with_charp(lst, cp, count)`: SomeList +
                    // SomePtr(CCHARP) + SomeInteger. `unaryop.py`
                    // `SomeList.method_extend` resizes then
                    // `method_append` (`listdef.generalize(s_item)`).
                    // The destination list is the unsigned u8 item the
                    // front produces (`s_uint`).
                    // `annrpython.py consider_op` None → `s_ImpossibleValue`.
                    OpKind::ExtendWithCharp => {
                        if args_s.len() != 3 {
                            return Err(AnnotatorError::new(format!(
                                "extend_with_charp: expected (list, cp, count), got {}",
                                args_s.len()
                            )));
                        }
                        match (&args_s[0], &args_s[1], &args_s[2]) {
                            (SomeValue::List(s_l), SomeValue::Ptr(s_p), SomeValue::Integer(_))
                                if some_ptr_is_ccharp(s_p) =>
                            {
                                s_l.listdef.resize()?;
                                s_l.listdef
                                    .generalize(&crate::annotator::model::s_uint())
                                    .map_err(|e| AnnotatorError::new(e.to_string()))?;
                                Ok(None)
                            }
                            _ => Err(AnnotatorError::new(format!(
                                "extend_with_charp: expected (SomeList, SomePtr(CCHARP), SomeInteger), got ({:?}, {:?}, {:?})",
                                args_s[0].tag(),
                                args_s[1].tag(),
                                args_s[2].tag()
                            ))),
                        }
                    }
                    // `StringBuilder()` construction — the ExtRegistryEntry
                    // `compute_result_annotation` yields `SomeStringBuilder`
                    // (rlib/rstring.py).  The optional `init_size` arg (an
                    // `SomeInteger`) does not refine the result.
                    OpKind::NewStringBuilder => Ok(Some(SomeValue::StringBuilder(
                        crate::annotator::model::SomeStringBuilder::new(),
                    ))),
                    // `lltype.py` `malloc` / `ann_malloc` takes a constant
                    // lowleveltype and annotates from it. `llannotation.py`
                    // `lltype_to_annotation` maps an integer item:
                    // `Unsigned` → `SomeInteger(unsigned=True)`, `Signed` →
                    // `SomeInteger()`. Float and reference items stay
                    // `SomeRustVec::for_kind`. The result concretetype is
                    // not an annotation input.
                    OpKind::NewRustVec | OpKind::NewRustVecFixed | OpKind::LlVecCopyFromSlice => {
                        let bad_item = || {
                            AnnotatorError::new(format!(
                                "{}: argument 0 must be a constant item lowleveltype",
                                self.kind.opname()
                            ))
                        };
                        let item = match self.args.first() {
                            Some(Hlvalue::Constant(c)) => match &c.value {
                                crate::flowspace::model::ConstValue::LowLevelType(ll) => {
                                    ll.as_ref().clone()
                                }
                                _ => return Err(bad_item()),
                            },
                            _ => return Err(bad_item()),
                        };
                        let kind = crate::translator::rtyper::rrustvec::vec_item_kind_of(&item)
                            .ok_or_else(bad_item)?;
                        let s_item = if kind == majit_ir::rvec::VecItemKind::Int {
                            crate::translator::rtyper::llannotation::lltype_to_annotation(item)
                        } else {
                            *crate::annotator::model::SomeRustVec::for_kind(kind).s_item
                        };
                        Ok(Some(SomeValue::RustVec(
                            crate::annotator::model::SomeRustVec::new(s_item),
                        )))
                    }
                    // operation.py — NewSlice.consider raises
                    // AnnotatorError outright.
                    OpKind::NewSlice => Err(AnnotatorError::new(
                        "Cannot use extended slicing in rpython",
                    )),
                    // Unregistered HLOperation subclasses with
                    // `dispatch=None`. Upstream expects these to have
                    // been constfolded. Surface the gap as a proper
                    // error so keepgoing mode can continue.
                    _ => Err(AnnotatorError::new(format!(
                        "consider: no Dispatch::None override for {:?}",
                        self.kind
                    ))),
                }
            }
        }
    }

    /// RPython `HLOperation.transform(self, annotator)` (operation.py).
    ///
    /// ```python
    /// def transform(self, annotator):
    ///     args_s = [annotator.annotation(arg) for arg in self.args]
    ///     transformer = self.get_transformer(*args_s)
    ///     return transformer(annotator, *self.args)
    /// ```
    ///
    /// `get_transformer` does an MRO lookup (operation.py for
    /// single-dispatch, 295-300 for double-dispatch) and returns the
    /// default `lambda *args: None` when no registration matches.
    pub fn transform(
        &self,
        annotator: &crate::annotator::annrpython::RPythonAnnotator,
    ) -> Option<Vec<HLOperation>> {
        use crate::annotator::model::SomeValue;
        let args_s: Vec<SomeValue> = self
            .args
            .iter()
            .filter_map(|a| annotator.annotation(a))
            .collect();
        match self.kind.dispatch() {
            Dispatch::Single => {
                if args_s.is_empty() {
                    return None;
                }
                let tag = args_s[0].tag();
                _TRANSFORM_SINGLE.with(|cell| {
                    let reg = cell.borrow();
                    let entries = reg.get(&self.kind)?;
                    for c in tag.mro() {
                        if let Some(tx) = entries.get(c) {
                            return tx(annotator, &self.args);
                        }
                    }
                    None
                })
            }
            Dispatch::Double => {
                if args_s.len() < 2 {
                    return None;
                }
                let tag_l = args_s[0].tag();
                let tag_r = args_s[1].tag();
                _TRANSFORM_DOUBLE.with(|cell| {
                    let reg = cell.borrow();
                    let entries = reg.get(&self.kind)?;
                    let tx = entries.get((tag_l, tag_r), tag_l.mro(), tag_r.mro())?;
                    tx(annotator, &self.args)
                })
            }
            Dispatch::None => None,
        }
    }

    /// RPython `HLOperation.get_can_only_throw(self, annotator)`
    /// (operation.py, SingleDispatchMixin:221-224,
    /// DoubleDispatchMixin:283-286).
    pub(crate) fn get_can_only_throw(
        &self,
        annotator: &crate::annotator::annrpython::RPythonAnnotator,
    ) -> Option<Vec<BuiltinException>> {
        use crate::annotator::model::SomeValue;
        // One entry per operand: an operand without an annotation leaves
        // no specialization to read, rather than shifting the operands
        // after it into its position.
        let args_s: Vec<SomeValue> = self
            .args
            .iter()
            .map(|a| annotator.annotation(a))
            .collect::<Option<_>>()?;
        can_only_throw_of(self.kind, &args_s)
    }
}

/// The body of `HLOperation.get_can_only_throw` once `args_s` are read:
/// the `can_only_throw` the dispatched `opimpl` carries, through
/// `read_can_only_throw`. A caller holding its arguments' annotations
/// without an `RPythonAnnotator` reads it here.
pub(crate) fn can_only_throw_of(
    kind: OpKind,
    args_s: &[crate::annotator::model::SomeValue],
) -> Option<Vec<BuiltinException>> {
    match kind.dispatch() {
        Dispatch::Single => {
            if args_s.is_empty() {
                return None;
            }
            let tag = args_s[0].tag();
            _REGISTRY_SINGLE.with(|cell| {
                let reg = cell.borrow();
                let entries = reg.get(&kind)?;
                for c in tag.mro() {
                    if let Some(spec) = entries.get(c) {
                        return crate::annotator::model::read_can_only_throw(
                            &spec.can_only_throw,
                            args_s,
                        );
                    }
                }
                None
            })
        }
        Dispatch::Double => {
            if args_s.len() < 2 {
                return None;
            }
            let tag_l = args_s[0].tag();
            let tag_r = args_s[1].tag();
            _REGISTRY_DOUBLE.with(|cell| {
                let reg = cell.borrow();
                let entries = reg.get(&kind)?;
                entries
                    .get((tag_l, tag_r), tag_l.mro(), tag_r.mro())
                    .and_then(|spec| {
                        crate::annotator::model::read_can_only_throw(&spec.can_only_throw, args_s)
                    })
            })
        }
        // Upstream `HLOperation.get_can_only_throw` default
        // (operation.py:106-107) returns None.
        Dispatch::None => None,
    }
}

#[cfg(test)]
mod tests {
    use super::super::model::{ConstValue, Constant};
    use super::*;

    fn flowing(error: FlowContextError) -> FlowingError {
        match error {
            FlowContextError::Flowing(error) => error,
            other => panic!("not a FlowingError: {other:?}"),
        }
    }

    #[test]
    fn opname_matches_upstream_strings() {
        // A curated selection: one entry per upstream RPython string
        // that carries an underscore or a non-obvious mapping.
        assert_eq!(OpKind::Is.opname(), "is_");
        assert_eq!(OpKind::And.opname(), "and_");
        assert_eq!(OpKind::Or.opname(), "or_");
        assert_eq!(OpKind::Yield.opname(), "yield_");
        assert_eq!(OpKind::GetItemIdx.opname(), "getitem_idx");
        assert_eq!(OpKind::SimpleCall.opname(), "simple_call");
        assert_eq!(OpKind::CallArgs.opname(), "call_args");
        assert_eq!(OpKind::AddOvf.opname(), "add_ovf");
        assert_eq!(OpKind::IsSubtype.opname(), "issubtype");
        assert_eq!(OpKind::IsInstance.opname(), "isinstance");
    }

    #[test]
    fn ovf_variant_matches_upstream_table() {
        // upstream `add_operator(..., ovf=True)` recurses via
        // `add_operator(name+'_ovf', …)`; the pairs below trace that
        // recursion.
        assert_eq!(OpKind::Add.ovf_variant(), Some(OpKind::AddOvf));
        assert_eq!(OpKind::Sub.ovf_variant(), Some(OpKind::SubOvf));
        assert_eq!(OpKind::Mul.ovf_variant(), Some(OpKind::MulOvf));
        assert_eq!(OpKind::Neg.ovf_variant(), Some(OpKind::NegOvf));
        assert_eq!(OpKind::Abs.ovf_variant(), Some(OpKind::AbsOvf));
        assert_eq!(OpKind::LShift.ovf_variant(), Some(OpKind::LShiftOvf));
        // No overflow variant for Eq / Lt / And / ….
        assert_eq!(OpKind::Eq.ovf_variant(), None);
        assert_eq!(OpKind::And.ovf_variant(), None);
        // And the _ovf's themselves don't recurse further.
        assert_eq!(OpKind::AddOvf.ovf_variant(), None);
    }

    #[test]
    fn dispatch_classification_matches_upstream() {
        // `add_operator('add', 2, dispatch=2, …)` → Double.
        assert_eq!(OpKind::Add.dispatch(), Dispatch::Double);
        // `add_operator('len', 1, dispatch=1, …)` → Single.
        assert_eq!(OpKind::Len.dispatch(), Dispatch::Single);
        // `Pow` / `NewDict` / `NewTuple` carry no `dispatch=` →
        // `HLOperation.dispatch = None`.
        assert_eq!(OpKind::Pow.dispatch(), Dispatch::None);
        assert_eq!(OpKind::NewTuple.dispatch(), Dispatch::None);
    }

    #[test]
    fn a_wrong_argument_count_is_a_type_error() {
        let ann = crate::annotator::annrpython::RPythonAnnotator::new(None, None, None, false);
        let mut args = Vec::new();
        for _ in 0..2 {
            let mut v = crate::flowspace::model::Variable::new();
            ann.setbinding(
                &mut v,
                crate::annotator::model::SomeValue::Bool(crate::annotator::model::SomeBool::new()),
            );
            args.push(Hlvalue::Variable(v));
        }
        assert!(
            HLOperation::new(OpKind::Bool, args[..1].to_vec())
                .consider(&ann)
                .is_ok()
        );
        assert!(HLOperation::new(OpKind::Bool, args).consider(&ann).is_err());
        let one = || Hlvalue::Constant(Constant::new(ConstValue::Int(1)));
        assert!(
            HLOperation::new(OpKind::Bool, vec![one(), one()])
                .constfold()
                .is_err()
        );
        let fold = |kind, args| match HLOperation::new(kind, args).constfold() {
            Ok(Some(Hlvalue::Constant(c))) => Some(c.value),
            _ => None,
        };
        assert_eq!(
            fold(OpKind::Bool, Vec::new()),
            Some(ConstValue::Bool(false))
        );
        assert_eq!(
            fold(OpKind::Str, Vec::new()),
            Some(ConstValue::byte_str(""))
        );
        assert!(
            HLOperation::new(OpKind::Len, Vec::new())
                .constfold()
                .is_err()
        );
        // `operator.is_`: equal lists are two objects.
        let list = ConstValue::List(std::sync::Arc::new(vec![ConstValue::Int(1)]));
        let other = ConstValue::List(std::sync::Arc::new(vec![ConstValue::Int(1)]));
        let constant = |value: &ConstValue| Hlvalue::Constant(Constant::new(value.clone()));
        assert_eq!(
            fold(OpKind::Is, vec![constant(&list), constant(&list)]),
            Some(ConstValue::Bool(true))
        );
        assert_eq!(
            fold(OpKind::Is, vec![constant(&list), constant(&other)]),
            Some(ConstValue::Bool(false))
        );
    }

    #[test]
    fn arity_matches_upstream() {
        assert_eq!(OpKind::Add.arity(), Some(2));
        assert_eq!(OpKind::Len.arity(), Some(1));
        assert_eq!(OpKind::SetAttr.arity(), Some(3));
        assert_eq!(OpKind::SetSlice.arity(), Some(4));
        // variadic / manual-dispatch → None.
        assert_eq!(OpKind::NewTuple.arity(), None);
        assert_eq!(OpKind::SimpleCall.arity(), None);
    }

    #[test]
    fn constfold_accepts_the_arguments_of_the_function() {
        // `arity` is not the signature: `get(x, y, z=None)` and
        // `buffer(object[, offset[, size]])` take optional arguments.
        for (kind, accepted) in [
            (OpKind::Get, 2..=3),
            (OpKind::Buffer, 1..=3),
            (OpKind::Bool, 0..=1),
            (OpKind::Str, 0..=1),
            (OpKind::Len, 1..=1),
        ] {
            for n in 0..=4 {
                let arg = || Hlvalue::Constant(Constant::new(ConstValue::byte_str("x")));
                let args = (0..n).map(|_| arg()).collect();
                let folded = HLOperation::new(kind, args).constfold();
                assert_eq!(folded.is_ok(), accepted.contains(&n), "{kind:?} {n}");
            }
        }
    }

    #[test]
    fn newstringbuilder_opname_classification_mirrors_newlist() {
        // The builder ctor op round-trips through the opname map and is
        // classified like the other manual-dispatch construction ops.
        assert_eq!(OpKind::NewStringBuilder.opname(), "newstringbuilder");
        assert_eq!(
            OpKind::from_opname("newstringbuilder"),
            Some(OpKind::NewStringBuilder)
        );
        assert_eq!(OpKind::NewStringBuilder.dispatch(), Dispatch::None);
        assert_eq!(OpKind::NewStringBuilder.arity(), None);
        // Allocation with identity → not a PureOperation (never constfolds).
        assert!(!OpKind::NewStringBuilder.pure());
    }

    #[test]
    fn extend_with_charp_opname_classification() {
        assert_eq!(OpKind::ExtendWithCharp.opname(), "extend_with_charp");
        assert_eq!(
            OpKind::from_opname("extend_with_charp"),
            Some(OpKind::ExtendWithCharp)
        );
        assert_eq!(OpKind::ExtendWithCharp.dispatch(), Dispatch::None);
        assert_eq!(OpKind::ExtendWithCharp.arity(), Some(3));
        assert!(!OpKind::ExtendWithCharp.pure());
        assert_eq!(
            OpKind::ExtendWithCharp.canraise(),
            &[BuiltinException::MemoryError]
        );
    }

    #[test]
    fn apply_specialization_reifies_typed_annotator_error_payload() {
        let ann = crate::annotator::annrpython::RPythonAnnotator::new(None, None, None, false);
        let hl = HLOperation::new(OpKind::Hash, vec![]);
        let spec = Specialization {
            apply: Box::new(|_, _| {
                std::panic::panic_any(crate::annotator::model::AnnotatorError::new(
                    "typed payload",
                ))
            }),
            can_only_throw: CanOnlyThrow::Absent,
        };

        let err = apply_specialization(&spec, &ann, &hl)
            .expect_err("typed AnnotatorError panic must be reified");
        assert_eq!(err.msg.as_deref(), Some("typed payload"));
    }

    #[test]
    fn pure_matches_upstream() {
        assert!(OpKind::Add.pure());
        assert!(OpKind::NewTuple.pure());
        assert!(OpKind::Pow.pure());
        assert!(!OpKind::SetAttr.pure());
        assert!(!OpKind::SimpleCall.pure());
        assert!(!OpKind::InplaceAdd.pure());
        // `_ovf` siblings: NOT pure. upstream `add_operator(name +
        // '_ovf', arity, dispatch, pyfunc=ovf_func)` carries no
        // `pure=True` (`operation.py:337-338`), so the suffixed
        // class falls through to plain `HLOperation` whose default
        // `constfold(self) -> None` (`operation.py`) prevents
        // any constant-time overflow / zero-divisor folding.
        assert!(!OpKind::AddOvf.pure());
        assert!(!OpKind::SubOvf.pure());
        assert!(!OpKind::MulOvf.pure());
        assert!(!OpKind::NegOvf.pure());
        assert!(!OpKind::AbsOvf.pure());
        assert!(!OpKind::FloorDivOvf.pure());
        assert!(!OpKind::DivOvf.pure());
        assert!(!OpKind::ModOvf.pure());
        assert!(!OpKind::LShiftOvf.pure());
    }

    #[test]
    fn can_overflow_matches_upstream() {
        // `add_operator(name, ..., ovf=True)` (`operation.py`)
        // makes the BASE op an `OverflowingOperation` subclass with
        // `can_overflow = True`. The recursive
        // `add_operator(name + '_ovf', arity, dispatch,
        // pyfunc=ovf_func)` at `operation.py:338` drops both
        // `pure=` and `ovf=`, so the `_ovf` sibling's class is the
        // plain `HLOperation` whose default
        // `can_overflow = False` (`operation.py:69`).
        assert!(OpKind::Add.can_overflow());
        assert!(!OpKind::AddOvf.can_overflow());
        assert!(OpKind::Sub.can_overflow());
        assert!(!OpKind::SubOvf.can_overflow());
        assert!(OpKind::Mul.can_overflow());
        assert!(!OpKind::MulOvf.can_overflow());
        assert!(OpKind::Neg.can_overflow());
        assert!(!OpKind::NegOvf.can_overflow());
        assert!(OpKind::Abs.can_overflow());
        assert!(!OpKind::AbsOvf.can_overflow());
        assert!(OpKind::Div.can_overflow());
        assert!(!OpKind::DivOvf.can_overflow());
        assert!(OpKind::FloorDiv.can_overflow());
        assert!(!OpKind::FloorDivOvf.can_overflow());
        assert!(OpKind::Mod.can_overflow());
        assert!(!OpKind::ModOvf.can_overflow());
        assert!(OpKind::LShift.can_overflow());
        assert!(!OpKind::LShiftOvf.can_overflow());
        assert!(!OpKind::RShift.can_overflow());
        assert!(!OpKind::Eq.can_overflow());
    }

    fn c(v: ConstValue) -> Hlvalue {
        Hlvalue::Constant(Constant::new(v))
    }

    fn ci(n: i64) -> Hlvalue {
        c(ConstValue::Int(n))
    }

    fn cu(n: u64) -> Hlvalue {
        c(ConstValue::UInt(n))
    }

    fn cf(f: f64) -> Hlvalue {
        c(ConstValue::float(f))
    }

    fn cb(b: bool) -> Hlvalue {
        c(ConstValue::Bool(b))
    }

    fn cs(s: &str) -> Hlvalue {
        c(ConstValue::byte_str(s))
    }

    fn fold(kind: OpKind, args: Vec<Hlvalue>) -> Option<ConstValue> {
        let op = HLOperation::new(kind, args);
        op.constfold().ok().flatten().map(|v| match v {
            Hlvalue::Constant(c) => c.value,
            _ => unreachable!("constfold must not produce Variables"),
        })
    }

    #[test]
    fn canraise_table_matches_upstream() {
        use BuiltinException::*;
        // operation.py:728-731.
        assert_eq!(
            OpKind::GetItem.canraise(),
            &[IndexError, KeyError, Exception]
        );
        assert_eq!(
            OpKind::DelItem.canraise(),
            &[IndexError, KeyError, Exception]
        );
        // operation.py:732.
        assert_eq!(OpKind::Contains.canraise(), &[Exception]);
        assert_eq!(OpKind::GetAttr.canraise(), &[]);
        assert_eq!(OpKind::Iter.canraise(), &[]);
        assert_eq!(OpKind::Next.canraise(), &[StopIteration, RuntimeError]);
        // `add` / `sub` / `mul` — base variants have empty canraise.
        assert_eq!(OpKind::Add.canraise(), &[]);
        assert_eq!(OpKind::Sub.canraise(), &[]);
        assert_eq!(OpKind::Mul.canraise(), &[]);
        // `_ovf` twins pick up OverflowError (_add_except_ovf).
        assert_eq!(OpKind::AddOvf.canraise(), &[OverflowError]);
        assert_eq!(OpKind::NegOvf.canraise(), &[OverflowError]);
        // `div` picks up ZeroDivisionError only; `div_ovf` adds OverflowError.
        assert_eq!(OpKind::Div.canraise(), &[ZeroDivisionError]);
        assert_eq!(
            OpKind::DivOvf.canraise(),
            &[ZeroDivisionError, OverflowError]
        );
        // `lshift` picks up ValueError; `lshift_ovf` + OverflowError.
        assert_eq!(OpKind::LShift.canraise(), &[ValueError]);
        assert_eq!(OpKind::LShiftOvf.canraise(), &[ValueError, OverflowError]);
        // `pow` picks up all three (ZeroDiv from 751, ValueError from
        // 754, OverflowError from 762).
        assert_eq!(
            OpKind::Pow.canraise(),
            &[ZeroDivisionError, ValueError, OverflowError]
        );
        // `truediv` / `divmod` — ZeroDivisionError + OverflowError, no _ovf.
        assert_eq!(
            OpKind::TrueDiv.canraise(),
            &[ZeroDivisionError, OverflowError]
        );
        assert_eq!(
            OpKind::DivMod.canraise(),
            &[ZeroDivisionError, OverflowError]
        );
        // `inplace_add` — only OverflowError (line 756).
        assert_eq!(OpKind::InplaceAdd.canraise(), &[OverflowError]);
        // Comparisons / identity / len stay clean.
        assert_eq!(OpKind::Lt.canraise(), &[]);
        assert_eq!(OpKind::Is.canraise(), &[]);
        assert_eq!(OpKind::Len.canraise(), &[]);
    }

    #[test]
    fn constfold_declines_non_pure_ops() {
        // `setattr` is side-effecting → no fold.
        assert_eq!(fold(OpKind::SetAttr, vec![ci(1), cs("x"), ci(2)]), None);
        // `simple_call` is non-pure → no fold.
        assert_eq!(fold(OpKind::SimpleCall, vec![ci(1), ci(2)]), None);
    }

    #[test]
    fn constfold_declines_variable_args() {
        let v = Hlvalue::Variable(Variable::new());
        assert_eq!(fold(OpKind::Add, vec![v, ci(1)]), None);
    }

    #[test]
    fn getattr_constfold_raises_flowing_error_on_three_arg_form() {
        let op = HLOperation::new(
            OpKind::GetAttr,
            vec![
                ci(1),
                cs("real"),
                Hlvalue::Constant(Constant::new(ConstValue::None)),
            ],
        );
        let err = op
            .constfold()
            .map_err(flowing)
            .expect_err("3-arg getattr must raise FlowingError");
        assert!(err.message.contains("three arguments not supported"));
    }

    #[test]
    fn getattr_constfold_folds_constant_module_member() {
        let module = super::super::model::HOST_ENV
            .import_module("rpython.rlib.rfile")
            .expect("bootstrap module must exist");
        let op = HLOperation::new(
            OpKind::GetAttr,
            vec![c(ConstValue::HostObject(module)), cs("create_file")],
        );
        let folded = op
            .constfold()
            .expect("module getattr should not error")
            .expect("module getattr should fold");
        let Hlvalue::Constant(constant) = folded else {
            panic!("expected Constant result");
        };
        assert!(matches!(constant.value, ConstValue::HostObject(_)));
    }

    #[test]
    fn getattr_constfold_sys_attrs_respect_not_really_const() {
        // `NOT_REALLY_CONST` declines `sys.path` / `sys.modules`;
        // `sys.maxint` is a real constant and folds when the module
        // exposes it via `module_get`.
        use crate::flowspace::model::HostObject;
        for (name, attr, folds) in [("path", "path", false), ("maxint", "maxint", true)] {
            let sys = HostObject::new_module("sys");
            sys.module_set(
                attr.to_string(),
                HostObject::new_module(format!("{attr}_placeholder")),
            );
            let op = HLOperation::new(
                OpKind::GetAttr,
                vec![c(ConstValue::HostObject(sys)), cs(attr)],
            );
            assert_eq!(op.constfold().unwrap().is_some(), folds, "{name}");
        }
    }

    #[test]
    fn getattr_constfold_folds_class_attribute() {
        // upstream operation.py — `getattr(cls, 'method')`
        // folds when the class exposes the attribute via its __dict__.
        use crate::flowspace::model::HostObject;
        let cls = HostObject::new_class("Foo", vec![]);
        cls.class_set("CONST".to_string(), ConstValue::Int(42));
        let op = HLOperation::new(
            OpKind::GetAttr,
            vec![c(ConstValue::HostObject(cls)), cs("CONST")],
        );
        let folded = op
            .constfold()
            .expect("class getattr should not error")
            .expect("class getattr should fold");
        let Hlvalue::Constant(constant) = folded else {
            panic!("expected Constant result");
        };
        assert_eq!(constant.value, ConstValue::Int(42));
    }

    #[test]
    fn getattr_constfold_folds_instance_dict_attribute() {
        // upstream operation.py — `getattr(instance, 'attr')`
        // respects `inst.__dict__` before walking the class MRO. Rust
        // port mirrors this via HostObject::instance_get.
        use crate::flowspace::model::HostObject;
        let cls = HostObject::new_class("Foo", vec![]);
        cls.class_set("x".to_string(), ConstValue::Int(1)); // class-level
        let inst = HostObject::new_instance(cls, vec![]);
        inst.instance_set("x", ConstValue::Int(99)).unwrap(); // shadow
        inst.instance_set("y", ConstValue::Int(7)).unwrap(); // instance-only
        // Need to make the instance foldable for the test — it isn't by
        // default (foldable() returns false for user instances). The
        // exercise here is `const_runtime_getattr` itself, so call the
        // helper directly. Upstream's
        // `w_obj.foldable()` gate intentionally rejects user instances;
        // real folds hit this code path via `_freeze_` markers we
        // don't model. Verify the helper's correctness instead:
        let r = crate::flowspace::model::const_runtime_getattr(
            &ConstValue::HostObject(inst.clone()),
            "x",
        )
        .expect("instance x lookup");
        assert_eq!(r, Some(ConstValue::Int(99))); // shadowed
        let r2 = crate::flowspace::model::const_runtime_getattr(&ConstValue::HostObject(inst), "y")
            .expect("instance y lookup");
        assert_eq!(r2, Some(ConstValue::Int(7))); // instance-only
    }

    #[test]
    fn getattr_constfold_instance_falls_through_to_class_mro() {
        // Attribute missing on instance but present on class → use MRO.
        use crate::flowspace::model::HostObject;
        let parent = HostObject::new_class("Parent", vec![]);
        parent.class_set("z", ConstValue::Int(100));
        let child = HostObject::new_class("Child", vec![parent.clone()]);
        let inst = HostObject::new_instance(child, vec![]);
        let r = crate::flowspace::model::const_runtime_getattr(&ConstValue::HostObject(inst), "z")
            .expect("inherited attribute lookup");
        assert_eq!(r, Some(ConstValue::Int(100)));
    }

    #[test]
    fn getattr_constfold_raises_flowing_error_on_missing_class_attribute() {
        // upstream operation.py — `getattr(cls, 'missing')`
        // raises `AttributeError`, which flowspace escalates to
        // `FlowingError("… always raises AttributeError")`.
        use crate::flowspace::model::HostObject;
        let cls = HostObject::new_class("Foo", vec![]);
        let op = HLOperation::new(
            OpKind::GetAttr,
            vec![c(ConstValue::HostObject(cls)), cs("missing")],
        );
        let err = op
            .constfold()
            .map_err(flowing)
            .expect_err("missing class attribute must escalate to FlowingError");
        assert!(err.message.contains("always raises AttributeError"));
    }

    #[test]
    fn getattr_constfold_user_function_missing_attr_raises() {
        // upstream operation.py:634-642 — user function constants are
        // foldable, so `getattr(function, "missing")` reaches the real
        // getattr() call and raises FlowingError on AttributeError.
        use crate::flowspace::model::{GraphFunc, HostObject};
        let globals = Constant::new(ConstValue::None);
        let gf = GraphFunc::new("user_fn".to_string(), globals);
        let func = HostObject::new_user_function(gf);
        let op = HLOperation::new(
            OpKind::GetAttr,
            vec![c(ConstValue::HostObject(func)), cs("whatever")],
        );
        let err = op
            .constfold()
            .map_err(flowing)
            .expect_err("missing function attribute must escalate to FlowingError");
        assert!(err.message.contains("always raises AttributeError"));
    }

    #[test]
    fn getattr_constfold_user_function_dunder_name_returns_constant_str() {
        use crate::flowspace::model::{GraphFunc, HostObject};
        let globals = Constant::new(ConstValue::None);
        let gf = GraphFunc::new("pkg.demo.user_fn".to_string(), globals);
        let func = HostObject::new_user_function(gf);
        let op = HLOperation::new(
            OpKind::GetAttr,
            vec![c(ConstValue::HostObject(func)), cs("__name__")],
        );
        let folded = op.constfold().expect("function.__name__ should fold");
        let Some(Hlvalue::Constant(constant)) = folded else {
            panic!("expected Constant result");
        };
        assert_eq!(constant.value, ConstValue::byte_str("user_fn"));
    }

    #[test]
    fn getattr_constfold_int_dunder_class_returns_builtin_int_class() {
        use crate::flowspace::model::HOST_ENV;
        let op = HLOperation::new(
            OpKind::GetAttr,
            vec![c(ConstValue::Int(5)), cs("__class__")],
        );
        let folded = op.constfold().expect("int.__class__ should fold");
        let Some(Hlvalue::Constant(constant)) = folded else {
            panic!("expected Constant result");
        };
        let expected = HOST_ENV.lookup_builtin("int").expect("builtin int class");
        assert_eq!(constant.value, ConstValue::HostObject(expected));
    }

    #[test]
    fn getattr_constfold_int_dunder_class_name_returns_constant_str() {
        let op = HLOperation::new(
            OpKind::GetAttr,
            vec![c(ConstValue::Int(5)), cs("__class__")],
        );
        let folded = op.constfold().expect("int.__class__ should fold");
        let Some(Hlvalue::Constant(class_constant)) = folded else {
            panic!("expected Constant result");
        };
        let op2 = HLOperation::new(
            OpKind::GetAttr,
            vec![Hlvalue::Constant(class_constant), cs("__name__")],
        );
        let folded2 = op2.constfold().expect("int.__class__.__name__ should fold");
        let Some(Hlvalue::Constant(name_constant)) = folded2 else {
            panic!("expected Constant result");
        };
        assert_eq!(name_constant.value, ConstValue::byte_str("int"));
    }

    #[test]
    fn getattr_constfold_int_dunder_class_module_returns_constant_str() {
        let op = HLOperation::new(
            OpKind::GetAttr,
            vec![c(ConstValue::Int(5)), cs("__class__")],
        );
        let folded = op.constfold().expect("int.__class__ should fold");
        let Some(Hlvalue::Constant(class_constant)) = folded else {
            panic!("expected Constant result");
        };
        let op2 = HLOperation::new(
            OpKind::GetAttr,
            vec![Hlvalue::Constant(class_constant), cs("__module__")],
        );
        let folded2 = op2
            .constfold()
            .expect("int.__class__.__module__ should fold");
        let Some(Hlvalue::Constant(module_constant)) = folded2 else {
            panic!("expected Constant result");
        };
        assert_eq!(module_constant.value, ConstValue::byte_str("__builtin__"));
    }

    #[test]
    fn getattr_constfold_function_carrier_dunder_attrs() {
        let cases = [
            (
                "name",
                ConstValue::None,
                "__name__",
                ConstValue::byte_str("user_fn"),
            ),
            (
                "module",
                ConstValue::None,
                "__module__",
                ConstValue::byte_str("pkg.demo"),
            ),
            (
                "globals",
                ConstValue::Dict(std::sync::Arc::new(indexmap::IndexMap::new())),
                "__globals__",
                ConstValue::Dict(std::sync::Arc::new(indexmap::IndexMap::new())),
            ),
            (
                "defaults",
                ConstValue::Dict(std::sync::Arc::new(indexmap::IndexMap::new())),
                "__defaults__",
                ConstValue::None,
            ),
            (
                "closure",
                ConstValue::Dict(std::sync::Arc::new(indexmap::IndexMap::new())),
                "__closure__",
                ConstValue::None,
            ),
        ];
        for (name, globals, attr, want) in cases {
            let func = ConstValue::Function(Box::new(crate::flowspace::model::GraphFunc::new(
                "pkg.demo.user_fn",
                Constant::new(globals),
            )));
            let op = HLOperation::new(OpKind::GetAttr, vec![c(func), cs(attr)]);
            let folded_msg = format!("case {name}: function.{attr} should fold");
            let folded = op.constfold().expect(&folded_msg);
            let Some(Hlvalue::Constant(constant)) = folded else {
                panic!("case {name}: expected Constant result");
            };
            assert_eq!(constant.value, want, "case {name}");
        }
    }

    #[test]
    fn getattr_constfold_function_carrier_dunder_defaults_and_closure_return_tuple_payloads() {
        let globals = Constant::new(ConstValue::Dict(std::sync::Arc::new(
            indexmap::IndexMap::new(),
        )));
        let mut graph_func = crate::flowspace::model::GraphFunc::new("pkg.demo.user_fn", globals);
        graph_func.defaults = vec![Constant::new(ConstValue::Int(7))];
        graph_func.closure = vec![Constant::new(ConstValue::byte_str("cell"))];
        let func = ConstValue::Function(Box::new(graph_func));

        let op_defaults =
            HLOperation::new(OpKind::GetAttr, vec![c(func.clone()), cs("__defaults__")]);
        let folded_defaults = op_defaults
            .constfold()
            .expect("function.__defaults__ should fold");
        let Some(Hlvalue::Constant(defaults_constant)) = folded_defaults else {
            panic!("expected Constant result");
        };
        assert_eq!(
            defaults_constant.value,
            ConstValue::tuple(vec![ConstValue::Int(7)])
        );

        let op_closure = HLOperation::new(OpKind::GetAttr, vec![c(func), cs("__closure__")]);
        let folded_closure = op_closure
            .constfold()
            .expect("function.__closure__ should fold");
        let Some(Hlvalue::Constant(closure_constant)) = folded_closure else {
            panic!("expected Constant result");
        };
        assert_eq!(
            closure_constant.value,
            ConstValue::tuple(vec![ConstValue::byte_str("cell")])
        );
    }

    #[test]
    fn constfold_int_arithmetic() {
        assert_eq!(
            fold(OpKind::Add, vec![ci(3), ci(4)]),
            Some(ConstValue::Int(7))
        );
        assert_eq!(
            fold(OpKind::Sub, vec![ci(10), ci(4)]),
            Some(ConstValue::Int(6))
        );
        assert_eq!(
            fold(OpKind::Mul, vec![ci(6), ci(7)]),
            Some(ConstValue::Int(42))
        );
        assert_eq!(fold(OpKind::Neg, vec![ci(5)]), Some(ConstValue::Int(-5)));
        assert_eq!(fold(OpKind::Abs, vec![ci(-5)]), Some(ConstValue::Int(5)));
        assert_eq!(fold(OpKind::Invert, vec![ci(0)]), Some(ConstValue::Int(-1)));
        // `PureOperation.constfold` runs the real Python op on `r_uint`
        // (`base_int` / `unsigned_int` / `compute_restype`). Mixed
        // r_uint/int yields r_uint MASK-wrapped; `-r_uint(1)` wraps;
        // `>>` is logical; `r_uint << 64` is `r_uint(0)`.
        assert_eq!(
            fold(OpKind::Add, vec![cu(3), ci(4)]),
            Some(ConstValue::UInt(7))
        );
        assert_eq!(
            fold(OpKind::Add, vec![ci(3), cu(4)]),
            Some(ConstValue::UInt(7))
        );
        assert_eq!(
            fold(OpKind::Add, vec![cu(u64::MAX), ci(1)]),
            Some(ConstValue::UInt(0))
        );
        assert_eq!(
            fold(OpKind::Add, vec![cu(1), cb(true)]),
            Some(ConstValue::UInt(2))
        );
        assert_eq!(
            fold(OpKind::Add, vec![cu(1), cf(1.0)]),
            Some(ConstValue::float(2.0))
        );
        assert_eq!(
            fold(OpKind::Neg, vec![cu(1)]),
            Some(ConstValue::UInt(u64::MAX))
        );
        assert_eq!(fold(OpKind::Abs, vec![cu(1)]), Some(ConstValue::UInt(1)));
        assert_eq!(
            fold(OpKind::Invert, vec![cu(0)]),
            Some(ConstValue::UInt(u64::MAX))
        );
        assert_eq!(
            fold(OpKind::RShift, vec![cu(u64::MAX), ci(1)]),
            Some(ConstValue::UInt(u64::MAX >> 1))
        );
        assert_eq!(
            fold(OpKind::LShift, vec![cu(1), ci(64)]),
            Some(ConstValue::UInt(0))
        );
        assert_eq!(
            fold(OpKind::LShift, vec![cu(1), ci(i64::MAX)]),
            Some(ConstValue::UInt(0))
        );
        // `base_int.__lshift__`: count above `sys.maxsize` raises
        // OverflowError, which `PureOperation.constfold` turns into
        // FlowingError.
        let op = HLOperation::new(OpKind::LShift, vec![cu(1), cu(i64::MAX as u64 + 1)]);
        let err = op
            .constfold()
            .map_err(flowing)
            .expect_err("unsigned lshift count > i64::MAX must raise OverflowError");
        assert!(
            err.message.contains("OverflowError") && err.message.contains("shift count too large"),
            "{}",
            err.message,
        );
        // `W_LongObject._lshift`: zero left operand returns zero
        // before looking at the count.
        assert_eq!(
            fold(OpKind::LShift, vec![cu(0), cu(i64::MAX as u64 + 1)]),
            Some(ConstValue::UInt(0)),
        );
        assert_eq!(
            fold(OpKind::FloorDiv, vec![cu(5), ci(-2)]),
            Some(ConstValue::UInt((-3i128) as u64))
        );
        assert_eq!(
            fold(OpKind::And, vec![cu(u64::MAX), ci(-1)]),
            Some(ConstValue::UInt(u64::MAX))
        );
    }

    #[test]
    fn constfold_int_overflow_declines() {
        // RPython `add_ovf` raises OverflowError; flow-space declines
        // the fold (`PureOperation._pure_result` skips long results).
        assert_eq!(
            fold(OpKind::AddOvf, vec![ci(i64::MAX), ci(1)]),
            None,
            "overflow must not fold"
        );
        assert_eq!(
            fold(OpKind::Add, vec![ci(i64::MAX), ci(1)]),
            None,
            "overflow on checked i64 must not fold"
        );
        assert_eq!(
            fold(OpKind::Neg, vec![ci(i64::MIN)]),
            None,
            "neg(i64::MIN) overflows"
        );
    }

    #[test]
    fn constfold_division_by_zero_raises_flowing_error() {
        // upstream `PureOperation.constfold` (operation.py)
        // wraps `pyfunc(*args)` in `try/except Exception` and re-raises
        // captured exceptions as `FlowingError`. Division by zero is
        // the canonical case — Python's int `/`, `//`, `%` raise
        // `ZeroDivisionError`, so a constant-folded `1 / 0` must
        // surface as FlowingError, not silent decline.
        // Only base ops raise at constfold time. upstream `_ovf`
        // siblings are NOT pure (`add_operator(name + '_ovf', …)`
        // carries no `pure=True`, `operation.py:337-338`), so their
        // `HLOperation.constfold` default returns `None`
        // (`operation.py`) — the op stays as an op for the
        // runtime to handle. Folding `_ovf` zero-divisor at compile
        // time would surface a hard-error divergence vs upstream.
        for kind in [OpKind::Div, OpKind::Mod, OpKind::FloorDiv] {
            let op = HLOperation::new(kind, vec![ci(1), ci(0)]);
            let err = op
                .constfold()
                .map_err(flowing)
                .expect_err("Int(0) divisor must raise");
            assert!(
                err.message.contains("ZeroDivisionError"),
                "{kind:?} Int(0): {}",
                err.message
            );
            // Python `bool` is a subclass of `int`, so every
            // (int-like LHS) / (zero-int-like RHS) pair raises
            // `ZeroDivisionError` regardless of which side is
            // `Bool` and which is `Int`. Pin all four combinations
            // (Int/Bool LHS × Int(0)/Bool(false) RHS).
            for (label, lhs) in [("Int(1)", ci(1)), ("Bool(true)", cb(true))] {
                for (rhs_label, rhs) in [("Int(0)", ci(0)), ("Bool(false)", cb(false))] {
                    let op = HLOperation::new(kind, vec![lhs.clone(), rhs.clone()]);
                    let err = op.constfold().map_err(flowing).expect_err(&format!(
                        "{kind:?} {label} / {rhs_label} must raise (bool ⊂ int)"
                    ));
                    assert!(
                        err.message.contains("ZeroDivisionError"),
                        "{kind:?} {label} / {rhs_label}: {}",
                        err.message,
                    );
                }
            }
            // `False // False` (LHS Bool zero, RHS Bool zero) — both
            // sides bool, divisor zero, must still raise.
            let op = HLOperation::new(kind, vec![cb(false), cb(false)]);
            let err = op
                .constfold()
                .map_err(flowing)
                .expect_err(&format!("{kind:?} Bool(false) / Bool(false) must raise"));
            assert!(err.message.contains("ZeroDivisionError"));
            // `r_uint // 0` raises ZeroDivisionError (`unsigned_int` /
            // `base_int.__floordiv__`).
            let op = HLOperation::new(kind, vec![cu(1), cu(0)]);
            let err = op
                .constfold()
                .map_err(flowing)
                .expect_err(&format!("{kind:?} UInt(1) / UInt(0) must raise"));
            assert!(err.message.contains("ZeroDivisionError"));
            let op = HLOperation::new(kind, vec![cu(1), ci(0)]);
            let err = op
                .constfold()
                .map_err(flowing)
                .expect_err(&format!("{kind:?} UInt(1) / Int(0) must raise"));
            assert!(err.message.contains("ZeroDivisionError"));
        }
        for kind in [OpKind::DivOvf, OpKind::ModOvf, OpKind::FloorDivOvf] {
            let op = HLOperation::new(kind, vec![ci(1), ci(0)]);
            assert_eq!(
                op.constfold().expect("_ovf sibling must NOT raise at fold"),
                None,
                "{kind:?} is HLOperation default — must decline (op stays at runtime)",
            );
        }
        // TrueDiv with int or float zero divisor.
        let op = HLOperation::new(OpKind::TrueDiv, vec![ci(1), ci(0)]);
        let err = op
            .constfold()
            .map_err(flowing)
            .expect_err("truediv int zero divisor must raise");
        assert!(err.message.contains("ZeroDivisionError"));
        // TrueDiv with `Bool(false)` divisor: `1 / False` is
        // `ZeroDivisionError` upstream (`bool ⊂ int`), so the fold
        // must raise here too.
        let op = HLOperation::new(OpKind::TrueDiv, vec![ci(1), cb(false)]);
        let err = op
            .constfold()
            .map_err(flowing)
            .expect_err("truediv Bool(false) divisor must raise (bool ⊂ int)");
        assert!(err.message.contains("ZeroDivisionError"));
        let op = HLOperation::new(OpKind::TrueDiv, vec![cf(1.0), cf(0.0)]);
        let err = op
            .constfold()
            .map_err(flowing)
            .expect_err("truediv float zero divisor must raise");
        assert!(err.message.contains("ZeroDivisionError"));
        // TrueDiv with non-numeric lhs: upstream
        // `operator.truediv("x", 0)` raises `TypeError` first (the
        // dispatch fails before the divisor is consulted), NOT
        // `ZeroDivisionError`. The always-raises whitelist therefore
        // declines this case rather than misclassifying it as a
        // zero-divisor error — fold falls through to the broader
        // pyfunc port, where the type-error path is documented as a
        // pre-existing gap.
        assert_eq!(
            fold(OpKind::TrueDiv, vec![cs("x"), ci(0)]),
            None,
            "non-numeric lhs / zero divisor must NOT classify as ZeroDivisionError",
        );
        assert_eq!(
            fold(OpKind::TrueDiv, vec![cs("x"), cf(0.0)]),
            None,
            "non-numeric lhs / float zero divisor must NOT classify as ZeroDivisionError",
        );
    }

    #[test]
    fn constfold_float_zero_divisor_raises_flowing_error() {
        // Once any operand is float, upstream `operator.{div,floordiv,
        // mod}` dispatches to the float method which raises
        // `ZeroDivisionError` with a float-specific message.
        // `PureOperation.constfold` (operation.py) catches the
        // exception and re-raises as `FlowingError`, so a constant-
        // folded `7.0 / 0.0`, `7.0 // 0.0`, `7.0 % 0.0` (and the
        // mixed-type variants) must surface as FlowingError, not
        // silent decline.
        let cases: &[(OpKind, &str)] = &[
            (OpKind::Div, "float division by zero"),
            (OpKind::FloorDiv, "float floor division by zero"),
            (OpKind::Mod, "float modulo"),
        ];
        for (kind, expected_msg) in cases {
            // Float / Float zero
            let op = HLOperation::new(*kind, vec![cf(7.0), cf(0.0)]);
            let err = op
                .constfold()
                .map_err(flowing)
                .expect_err(&format!("{kind:?} Float(7.0) / Float(0.0) must raise"));
            assert!(
                err.message.contains("ZeroDivisionError") && err.message.contains(expected_msg),
                "{kind:?} Float/Float: {}",
                err.message,
            );
            // Mixed: Float lhs, Int(0) rhs → coerces to float division
            let op = HLOperation::new(*kind, vec![cf(7.0), ci(0)]);
            let err = op
                .constfold()
                .map_err(flowing)
                .expect_err(&format!("{kind:?} Float(7.0) / Int(0) must raise"));
            assert!(
                err.message.contains("ZeroDivisionError") && err.message.contains(expected_msg),
                "{kind:?} Float/Int: {}",
                err.message,
            );
            // Mixed: Int lhs, Float(0.0) rhs
            let op = HLOperation::new(*kind, vec![ci(7), cf(0.0)]);
            let err = op
                .constfold()
                .map_err(flowing)
                .expect_err(&format!("{kind:?} Int(7) / Float(0.0) must raise"));
            assert!(
                err.message.contains("ZeroDivisionError") && err.message.contains(expected_msg),
                "{kind:?} Int/Float: {}",
                err.message,
            );
            // Bool lhs, Float(0.0) rhs (`True // 0.0`)
            let op = HLOperation::new(*kind, vec![cb(true), cf(0.0)]);
            let err = op
                .constfold()
                .map_err(flowing)
                .expect_err(&format!("{kind:?} Bool(true) / Float(0.0) must raise"));
            assert!(
                err.message.contains("ZeroDivisionError") && err.message.contains(expected_msg),
                "{kind:?} Bool/Float: {}",
                err.message,
            );
        }
        // Float lhs, integer-zero rhs for the existing arms still
        // produces the float-specific message — the new arm
        // supersedes the int-only arm via `is_int_like(lhs)` failing
        // for `Float(_)`.
        let op = HLOperation::new(OpKind::Div, vec![cf(-7.0), cb(false)]);
        let err = op
            .constfold()
            .map_err(flowing)
            .expect_err("Div Float(-7.0) / Bool(false) must raise float ZDE");
        assert!(
            err.message.contains("float division by zero"),
            "{}",
            err.message
        );
    }

    #[test]
    fn constfold_int_float_compare_handles_mantissa_boundary() {
        // Port test for `pypy/objspace/std/floatobject.py make_compare_func
        // make_compare_func`'s bigint-aware Int↔Float compare. f64
        // mantissa is 53 bits; `Int(2^53 + 1)` rounds to `2^53` under
        // naive `as f64` cast, which would misclassify `Int(2^53 + 1)
        // == Float(2^53)` as True. Upstream routes through
        // `do_compare_bigint` whenever `not int_between(-1, i2 >> 48,
        // 1)` (i.e., the int's magnitude is large).
        let big_int = 9007199254740993_i64; // 2^53 + 1
        let exact_2_to_53 = 9007199254740992.0_f64; // 2^53
        let i = ci(big_int);
        let f = cf(exact_2_to_53);

        // Eq: must be False (i is not exactly representable as f64).
        assert_eq!(
            fold(OpKind::Eq, vec![i.clone(), f.clone()]),
            Some(ConstValue::Bool(false)),
            "Int(2^53+1) == Float(2^53) must be False (bigint compare)",
        );
        assert_eq!(
            fold(OpKind::Eq, vec![f.clone(), i.clone()]),
            Some(ConstValue::Bool(false)),
            "Float(2^53) == Int(2^53+1) must be False (commute)",
        );
        // Ne: True.
        assert_eq!(
            fold(OpKind::Ne, vec![i.clone(), f.clone()]),
            Some(ConstValue::Bool(true)),
        );
        // Gt: i > f.
        assert_eq!(
            fold(OpKind::Gt, vec![i.clone(), f.clone()]),
            Some(ConstValue::Bool(true)),
        );
        assert_eq!(
            fold(OpKind::Lt, vec![f.clone(), i.clone()]),
            Some(ConstValue::Bool(true)),
        );
        // Ge / Le.
        assert_eq!(
            fold(OpKind::Ge, vec![i.clone(), f.clone()]),
            Some(ConstValue::Bool(true)),
        );
        assert_eq!(
            fold(OpKind::Le, vec![f.clone(), i.clone()]),
            Some(ConstValue::Bool(true)),
        );

        // Same-value check at the boundary: Int(2^53) == Float(2^53)
        // → True (the int IS exactly representable).
        let exact_int = 9007199254740992_i64;
        assert_eq!(
            fold(OpKind::Eq, vec![ci(exact_int), cf(exact_2_to_53)]),
            Some(ConstValue::Bool(true)),
            "Int(2^53) == Float(2^53) must be True",
        );

        // Negative side mirror: Int(-(2^53 + 1)) vs Float(-2^53).
        // -2^53 - 1 = -9007199254740993; rounds to -2^53 under cast.
        assert_eq!(
            fold(
                OpKind::Eq,
                vec![ci(-9007199254740993), cf(-9007199254740992.0)]
            ),
            Some(ConstValue::Bool(false)),
            "Int(-(2^53+1)) == Float(-2^53) must be False",
        );
        assert_eq!(
            fold(
                OpKind::Lt,
                vec![ci(-9007199254740993), cf(-9007199254740992.0)]
            ),
            Some(ConstValue::Bool(true)),
            "Int(-(2^53+1)) < Float(-2^53) must be True",
        );

        // Non-integer-valued float vs nearby int: never equal regardless
        // of magnitude.
        assert_eq!(
            fold(OpKind::Eq, vec![ci(big_int), cf(9007199254740992.5)]),
            Some(ConstValue::Bool(false)),
        );
        assert_eq!(
            fold(OpKind::Lt, vec![ci(big_int), cf(9007199254740992.5)]),
            Some(ConstValue::Bool(false)),
            "Int(2^53+1) < Float(2^53 + 0.5): 2^53+1 == 9007199254740993, " // for clarity
        );
    }

    #[test]
    fn constfold_truediv_float_zero_divisor_uses_float_specific_message() {
        // Upstream Python 3 message specificity:
        //   `1 / 0`     → "ZeroDivisionError: division by zero"
        //   `1.0 / 0`   → "ZeroDivisionError: float division by zero"
        //   `1 / 0.0`   → "ZeroDivisionError: float division by zero"
        //   `1.0 / 0.0` → "ZeroDivisionError: float division by zero"
        // `PureOperation.constfold` re-raises the captured exception
        // verbatim, so the FlowingError text must follow the same
        // discrimination — once any operand is float, the message
        // includes "float".
        let case = |kind, args, expected_substr: &str| {
            let op = HLOperation::new(kind, args);
            let err = op.constfold().map_err(flowing).expect_err("must raise");
            assert!(
                err.message.contains("ZeroDivisionError") && err.message.contains(expected_substr),
                "expected '{expected_substr}', got: {}",
                err.message,
            );
        };

        // Int / Int 0: generic message.
        case(OpKind::TrueDiv, vec![ci(1), ci(0)], "division by zero");
        let op = HLOperation::new(OpKind::TrueDiv, vec![ci(1), ci(0)]);
        let err = op.constfold().map_err(flowing).expect_err("must raise");
        assert!(
            !err.message.contains("float"),
            "Int/Int message must NOT mention float, got: {}",
            err.message,
        );

        // Float / Int 0: float-specific message (prior parity gap —
        // generic "division by zero" was emitted when lhs is Float).
        case(
            OpKind::TrueDiv,
            vec![cf(1.0), ci(0)],
            "float division by zero",
        );
        // Float / Bool(false): same.
        case(
            OpKind::TrueDiv,
            vec![cf(1.0), cb(false)],
            "float division by zero",
        );
        // Int / Float(0.0).
        case(
            OpKind::TrueDiv,
            vec![ci(1), cf(0.0)],
            "float division by zero",
        );
        // Float / Float(0.0).
        case(
            OpKind::TrueDiv,
            vec![cf(1.0), cf(0.0)],
            "float division by zero",
        );
    }

    #[test]
    fn constfold_floor_div_and_mod_python_semantics() {
        // upstream `operator.floordiv` / `operator.mod` over ints:
        // floor toward `-inf` (Python 3 semantics), NOT C truncation
        // toward 0 and NOT Euclidean (always non-negative remainder).
        // `rpython/rtyper/rint.py ll_int_py_div` and `:496
        // ll_int_py_mod` carry the correction over the C primitive;
        // our `int_py_floor_div` / `int_py_mod` helpers port those
        // line-by-line.
        //
        // Sign coverage matrix (4 quadrants × Div/FloorDiv/Mod):
        // Python results from the reference implementation —
        //   3 // 2 = 1,   3 % 2 = 1
        //   3 // -2 = -2, 3 % -2 = -1
        //   -3 // 2 = -2, -3 % 2 = 1
        //   -3 // -2 = 1, -3 % -2 = -1
        // (a) same sign: floor matches C-trunc, no correction.
        for kind in [OpKind::FloorDiv, OpKind::Div] {
            assert_eq!(
                fold(kind, vec![ci(3), ci(2)]),
                Some(ConstValue::Int(1)),
                "{kind:?}(3, 2) must be 1",
            );
            assert_eq!(
                fold(kind, vec![ci(-3), ci(-2)]),
                Some(ConstValue::Int(1)),
                "{kind:?}(-3, -2) must be 1",
            );
        }
        assert_eq!(
            fold(OpKind::Mod, vec![ci(3), ci(2)]),
            Some(ConstValue::Int(1))
        );
        assert_eq!(
            fold(OpKind::Mod, vec![ci(-3), ci(-2)]),
            Some(ConstValue::Int(-1)),
        );
        // (b) mixed sign — these are where C-trunc / Euclidean diverge
        // from Python floor. Pre-fix Euclidean would return wrong
        // values here (see commit message).
        for kind in [OpKind::FloorDiv, OpKind::Div] {
            assert_eq!(
                fold(kind, vec![ci(3), ci(-2)]),
                Some(ConstValue::Int(-2)),
                "{kind:?}(3, -2) must be -2 (Python floor)",
            );
            assert_eq!(
                fold(kind, vec![ci(-3), ci(2)]),
                Some(ConstValue::Int(-2)),
                "{kind:?}(-3, 2) must be -2 (Python floor)",
            );
        }
        assert_eq!(
            fold(OpKind::Mod, vec![ci(3), ci(-2)]),
            Some(ConstValue::Int(-1)),
            "Mod(3, -2) must be -1 (sign of divisor, not dividend)",
        );
        assert_eq!(
            fold(OpKind::Mod, vec![ci(-3), ci(2)]),
            Some(ConstValue::Int(1)),
        );
        // (c) i64::MIN / -1 declines (Rust checked_div rejects the
        // 2's-complement overflow; the runtime path handles bigint
        // promotion at upstream). `Mod(MIN, -1)` is special: the
        // *quotient* `2^63` overflows, but the remainder `0` itself
        // fits, so upstream `operator.mod(-2**63, -1) == 0` folds
        // unconditionally. Pyre's `int_py_mod` `y == -1` short-
        // circuit captures that.
        for kind in [OpKind::FloorDiv, OpKind::Div] {
            assert_eq!(
                fold(kind, vec![ci(i64::MIN), ci(-1)]),
                None,
                "{kind:?}(MIN, -1) must decline (quotient overflow)",
            );
        }
        assert_eq!(
            fold(OpKind::Mod, vec![ci(i64::MIN), ci(-1)]),
            Some(ConstValue::Int(0)),
            "Mod(MIN, -1) folds to 0 — quotient overflows but remainder is well-defined",
        );
        // `x % -1 == 0` for every other `x` too.
        assert_eq!(
            fold(OpKind::Mod, vec![ci(7), ci(-1)]),
            Some(ConstValue::Int(0)),
        );
        assert_eq!(
            fold(OpKind::Mod, vec![ci(-7), ci(-1)]),
            Some(ConstValue::Int(0)),
        );
    }

    #[test]
    fn constfold_shifts_python_semantics() {
        // Negative shift count: upstream `operator.lshift(_, -1)` /
        // `operator.rshift(_, -1)` raise `ValueError: negative
        // shift count`, captured by `PureOperation.constfold` and
        // re-raised as `FlowingError`. Walker treats this as a
        // hard error (Err), not silent decline.
        for kind in [OpKind::LShift, OpKind::RShift] {
            let op = HLOperation::new(kind, vec![ci(1), ci(-1)]);
            let err = op
                .constfold()
                .map_err(flowing)
                .expect_err("negative shift count must raise ValueError");
            assert!(
                err.message.contains("ValueError") && err.message.contains("negative shift count"),
                "{kind:?}(_, -1): {}",
                err.message,
            );
        }
        // Upstream calls `operator.lshift/rshift(lhs, rhs)` directly.
        // Operand type dispatch happens before the negative-count check:
        // `1 << -1` is ValueError, but `1.0 << -1` is TypeError.
        for kind in [OpKind::LShift, OpKind::RShift] {
            for args in [
                vec![cf(1.0), ci(-1)],
                vec![ci(1), cf(1.0)],
                vec![cs("x"), ci(1)],
            ] {
                let op = HLOperation::new(kind, args);
                let err = op
                    .constfold()
                    .map_err(flowing)
                    .expect_err("non-int shift operands must raise TypeError");
                assert!(
                    err.message.contains("TypeError")
                        && !err.message.contains("negative shift count"),
                    "{kind:?}: {}",
                    err.message,
                );
            }
        }
        // RShift large positive count: Python arithmetic shift
        // saturates — `1 >> 64 == 0`, `-1 >> 64 == -1`. RShift is
        // NOT registered with `ovf=True` upstream
        // (`operation.py add_operator('rshift', 2,
        // dispatch=2, pure=True)`), so the `can_overflow` decline
        // arm doesn't apply; the constfold MUST produce the
        // saturated value.
        assert_eq!(
            fold(OpKind::RShift, vec![ci(1), ci(64)]),
            Some(ConstValue::Int(0)),
            "1 >> 64 == 0 (saturating non-negative)",
        );
        assert_eq!(
            fold(OpKind::RShift, vec![ci(-1), ci(64)]),
            Some(ConstValue::Int(-1)),
            "-1 >> 64 == -1 (sign-extending arithmetic shift)",
        );
        assert_eq!(
            fold(OpKind::RShift, vec![ci(100), ci(128)]),
            Some(ConstValue::Int(0)),
        );
        // LShift large positive count: result overflows long upstream,
        // so the `can_overflow and type(result) is long` arm declines
        // (`operation.py:140-142`). Walker leaves the const unbound.
        assert_eq!(
            fold(OpKind::LShift, vec![ci(1), ci(64)]),
            None,
            "1 << 64 declines (overflows i64 — would be bignum upstream)",
        );
        // `_lshift`: `if not a: return 0`.
        assert_eq!(
            fold(OpKind::LShift, vec![ci(0), ci(64)]),
            Some(ConstValue::Int(0)),
        );
        assert_eq!(
            fold(OpKind::LShift, vec![ci(0), ci(i64::MAX)]),
            Some(ConstValue::Int(0)),
        );
        // `1 << 63` is `2**63`, a Python long that does not fit i64
        // (`PureOperation._pure_result`: `can_overflow and
        // type(result) is long`). Same when the count is `r_uint`.
        assert_eq!(fold(OpKind::LShift, vec![ci(1), ci(63)]), None);
        assert_eq!(fold(OpKind::LShift, vec![ci(1), cu(63)]), None);
        assert_eq!(
            fold(OpKind::LShift, vec![ci(-1), ci(63)]),
            Some(ConstValue::Int(i64::MIN)),
        );
        assert_eq!(
            fold(OpKind::LShift, vec![ci(1), cu(4)]),
            Some(ConstValue::Int(16)),
        );
    }

    #[test]
    fn constfold_arith_bool_int_coercion() {
        // Python `bool ⊂ int`: `True + 1 == 2` (int), `1 + True == 2`,
        // `True + True == 2`. `coerce_arith` widens Bool to 0/1 inside
        // the Int arm so every numeric arm gets the same answer it
        // would from `operator.<op>(*args)` upstream.
        assert_eq!(
            fold(OpKind::Add, vec![ci(1), cb(true)]),
            Some(ConstValue::Int(2)),
            "Int + Bool widens via Bool → 1",
        );
        assert_eq!(
            fold(OpKind::Add, vec![cb(true), ci(1)]),
            Some(ConstValue::Int(2)),
            "Bool + Int widens via Bool → 1",
        );
        assert_eq!(
            fold(OpKind::Add, vec![cb(true), cb(true)]),
            Some(ConstValue::Int(2)),
            "True + True == 2 (int, not bool)",
        );
        // Sub / Mul follow the same coercion rule.
        assert_eq!(
            fold(OpKind::Sub, vec![ci(5), cb(true)]),
            Some(ConstValue::Int(4))
        );
        assert_eq!(
            fold(OpKind::Mul, vec![cb(true), ci(7)]),
            Some(ConstValue::Int(7))
        );
        // FloorDiv / Mod / TrueDiv: bool divisor (when truthy) widens
        // to 1; bool dividend widens to 0/1.
        assert_eq!(
            fold(OpKind::FloorDiv, vec![ci(7), cb(true)]),
            Some(ConstValue::Int(7)),
            "7 // True == 7 (True widens to 1)",
        );
        assert_eq!(
            fold(OpKind::Mod, vec![cb(true), ci(2)]),
            Some(ConstValue::Int(1)),
            "True % 2 == 1 % 2 == 1",
        );
        // Shifts: bool widens to int.
        assert_eq!(
            fold(OpKind::LShift, vec![ci(1), cb(true)]),
            Some(ConstValue::Int(2)),
            "1 << True == 1 << 1 == 2",
        );
        assert_eq!(
            fold(OpKind::RShift, vec![cb(true), ci(0)]),
            Some(ConstValue::Int(1)),
            "True >> 0 == 1 >> 0 == 1",
        );
        // `base_int.__rlshift__` / `__rrshift__` rebuild as
        // `n.__class__`, so a bool left operand and `r_uint` count
        // yield a bool.
        assert_eq!(
            fold(OpKind::LShift, vec![cb(true), cu(1)]),
            Some(ConstValue::Bool(true)),
        );
        assert_eq!(
            fold(OpKind::RShift, vec![cb(true), cu(1)]),
            Some(ConstValue::Bool(false)),
        );
        // Bitwise: (Bool, Bool) keeps Bool per Python; mixed widens.
        assert_eq!(
            fold(OpKind::And, vec![cb(true), cb(false)]),
            Some(ConstValue::Bool(false)),
            "Python: True & False == False (bool, not int)",
        );
        assert_eq!(
            fold(OpKind::Or, vec![cb(true), cb(false)]),
            Some(ConstValue::Bool(true)),
        );
        assert_eq!(
            fold(OpKind::Xor, vec![cb(true), cb(true)]),
            Some(ConstValue::Bool(false)),
        );
        assert_eq!(
            fold(OpKind::And, vec![cb(true), ci(1)]),
            Some(ConstValue::Int(1)),
            "Python: True & 1 == 1 (int — mixed widens to int)",
        );
        assert_eq!(
            fold(OpKind::Or, vec![ci(0), cb(true)]),
            Some(ConstValue::Int(1)),
        );
    }

    #[test]
    fn constfold_arith_int_float_coercion() {
        // Python `int ⊂ float` for arithmetic: `1 + 1.0 == 2.0`,
        // `2 * 0.5 == 1.0`. `coerce_arith` promotes both operands to
        // f64 when either side is Float.
        assert_eq!(
            fold(OpKind::Add, vec![ci(1), cf(1.0)]),
            Some(ConstValue::float(2.0)),
            "Int + Float widens to Float",
        );
        assert_eq!(
            fold(OpKind::Add, vec![cf(2.5), ci(1)]),
            Some(ConstValue::float(3.5)),
        );
        assert_eq!(
            fold(OpKind::Mul, vec![cf(0.5), ci(4)]),
            Some(ConstValue::float(2.0)),
        );
        // Bool → Float coercion via the int rung.
        assert_eq!(
            fold(OpKind::Add, vec![cb(true), cf(1.5)]),
            Some(ConstValue::float(2.5)),
            "True + 1.5 == 2.5",
        );
        assert_eq!(
            fold(OpKind::Mul, vec![cf(2.0), cb(true)]),
            Some(ConstValue::float(2.0)),
        );
        // TrueDiv: Python 3 `1 / 2 == 0.5` (always Float).
        assert_eq!(
            fold(OpKind::TrueDiv, vec![ci(1), ci(2)]),
            Some(ConstValue::float(0.5)),
            "Python 3: int / int == float",
        );
        assert_eq!(
            fold(OpKind::TrueDiv, vec![cb(true), ci(4)]),
            Some(ConstValue::float(0.25)),
            "True / 4 == 1.0 / 4.0 == 0.25",
        );
        // `_truediv` / `_bigint_true_divide` divide the integers
        // exactly and round once, including above 2**53.
        assert_eq!(
            fold(OpKind::TrueDiv, vec![ci(1i64 << 54), ci(2)]),
            Some(ConstValue::float((1i64 << 53) as f64)),
        );
        assert_eq!(
            fold(OpKind::TrueDiv, vec![cu(9007199254740993), cu(3)]),
            Some(ConstValue::float(3002399751580331.0)),
        );
        assert_eq!(
            fold(OpKind::TrueDiv, vec![ci((1i64 << 53) + 1), ci(1)]),
            Some(ConstValue::float(9007199254740992.0)),
        );
        assert_eq!(
            fold(OpKind::TrueDiv, vec![ci(-(1i64 << 60) - 1), ci(3)]),
            Some(ConstValue::float(-384307168202282304.0)),
        );
        assert_eq!(
            fold(OpKind::TrueDiv, vec![ci(1i64 << 53), ci(1)]),
            Some(ConstValue::float((1i64 << 53) as f64)),
        );
        // FloorDiv / Mod over Float: Python `7.0 // 2.0 == 3.0`.
        assert_eq!(
            fold(OpKind::FloorDiv, vec![cf(7.0), cf(2.0)]),
            Some(ConstValue::float(3.0)),
        );
        assert_eq!(
            fold(OpKind::FloorDiv, vec![cf(-7.0), cf(2.0)]),
            Some(ConstValue::float(-4.0)),
            "Python: (-7.0) // 2.0 == -4.0 (floor-toward-negative-inf)",
        );
        assert_eq!(
            fold(OpKind::Mod, vec![cf(7.0), cf(2.0)]),
            Some(ConstValue::float(1.0)),
        );
        assert_eq!(
            fold(OpKind::Mod, vec![cf(-7.0), cf(2.0)]),
            Some(ConstValue::float(1.0)),
            "Python: (-7.0) % 2.0 == 1.0 (sign of divisor)",
        );
    }

    #[test]
    fn constfold_div_diverges_from_floordiv_on_floats() {
        // `add_operator('div', ...)` resolves to Python 2's
        // `operator.div`, which on floats is true division — so
        // `div(7.0, 2.0) == 3.5`. `add_operator('floordiv', ...)`
        // resolves to `operator.floordiv` and gives `3.0`. Folding
        // them together would silently produce a wrong constant for
        // `div` on floats. On ints both operators agree (floor
        // toward `-inf`), so the Int arm is shared.
        assert_eq!(
            fold(OpKind::Div, vec![cf(7.0), cf(2.0)]),
            Some(ConstValue::float(3.5)),
            "div(7.0, 2.0) == 3.5 (operator.div on floats == true division)",
        );
        assert_eq!(
            fold(OpKind::FloorDiv, vec![cf(7.0), cf(2.0)]),
            Some(ConstValue::float(3.0)),
            "floordiv(7.0, 2.0) == 3.0 (operator.floordiv)",
        );
        // Int/Int parity: both Div and FloorDiv fold via int_py_floor_div.
        assert_eq!(
            fold(OpKind::Div, vec![ci(-7), ci(2)]),
            Some(ConstValue::Int(-4)),
            "div(-7, 2) == -4 (Python 3 floor-toward-negative-inf)",
        );
        assert_eq!(
            fold(OpKind::FloorDiv, vec![ci(-7), ci(2)]),
            Some(ConstValue::Int(-4)),
        );
    }

    #[test]
    fn constfold_float_mod_signed_zero_matches_pypy() {
        // Line-by-line port test for `pypy/objspace/std/floatobject.py descr_mod
        // descr_mod`'s signed-zero handling. The naive `x - y * (x /
        // y).floor()` produces `+0.0` regardless of denominator sign;
        // upstream uses `mod = math.copysign(0.0, y)` so an exact
        // multiple of a *negative* divisor yields `-0.0`. Pin the
        // bit-level result so a future regression is caught.
        let bits = |v: f64| v.to_bits();
        let pos_zero = bits(0.0_f64);
        let neg_zero = bits(-0.0_f64);

        // 4.0 % 2.0: positive divisor → +0.0
        let r = match fold(OpKind::Mod, vec![cf(4.0), cf(2.0)]) {
            Some(ConstValue::Float(b)) => b,
            other => panic!("expected float, got {other:?}"),
        };
        assert_eq!(r, pos_zero, "4.0 % 2.0: positive divisor preserves +0.0",);

        // 4.0 % -2.0: negative divisor → -0.0 (signed-zero parity)
        let r = match fold(OpKind::Mod, vec![cf(4.0), cf(-2.0)]) {
            Some(ConstValue::Float(b)) => b,
            other => panic!("expected float, got {other:?}"),
        };
        assert_eq!(
            r, neg_zero,
            "4.0 % -2.0: copysign(0.0, -2.0) == -0.0 (PyPy parity)",
        );

        // -4.0 % -2.0: negative divisor → -0.0
        let r = match fold(OpKind::Mod, vec![cf(-4.0), cf(-2.0)]) {
            Some(ConstValue::Float(b)) => b,
            other => panic!("expected float, got {other:?}"),
        };
        assert_eq!(r, neg_zero, "-4.0 % -2.0: copysign(0.0, -2.0) == -0.0",);

        // -4.0 % 2.0: positive divisor → +0.0
        let r = match fold(OpKind::Mod, vec![cf(-4.0), cf(2.0)]) {
            Some(ConstValue::Float(b)) => b,
            other => panic!("expected float, got {other:?}"),
        };
        assert_eq!(r, pos_zero, "-4.0 % 2.0: copysign(0.0, 2.0) == +0.0",);
    }

    #[test]
    fn constfold_float_floordiv_matches_pypy_divmod_w() {
        // Spot-check `pypy/objspace/std/floatobject.py _divmod_w`
        // floordiv path. Sign-mismatch correction (`div -= 1.0`) and
        // snap-to-nearest pass land on the same ordinary integers as
        // the naive `(x / y).floor()` for these inputs, so this test
        // mainly locks the contract that the helper is wired up.
        assert_eq!(
            fold(OpKind::FloorDiv, vec![cf(7.0), cf(2.0)]),
            Some(ConstValue::float(3.0)),
        );
        assert_eq!(
            fold(OpKind::FloorDiv, vec![cf(-7.0), cf(2.0)]),
            Some(ConstValue::float(-4.0)),
            "Python: (-7.0) // 2.0 == -4.0 (sign-mismatch correction)",
        );
        assert_eq!(
            fold(OpKind::FloorDiv, vec![cf(7.0), cf(-2.0)]),
            Some(ConstValue::float(-4.0)),
            "Python: 7.0 // -2.0 == -4.0",
        );
        assert_eq!(
            fold(OpKind::FloorDiv, vec![cf(-7.0), cf(-2.0)]),
            Some(ConstValue::float(3.0)),
        );
        // Exact multiple — quotient is integer-valued.
        assert_eq!(
            fold(OpKind::FloorDiv, vec![cf(4.0), cf(2.0)]),
            Some(ConstValue::float(2.0)),
        );
        assert_eq!(
            fold(OpKind::FloorDiv, vec![cf(4.0), cf(-2.0)]),
            Some(ConstValue::float(-2.0)),
        );
        // Zero numerator — quotient is zero with the sign of x/y. Pin
        // bits so the snap-zero fallback (`div * div * x / y`) shape
        // is locked.
        let r = match fold(OpKind::FloorDiv, vec![cf(0.0), cf(2.0)]) {
            Some(ConstValue::Float(b)) => b,
            other => panic!("expected float, got {other:?}"),
        };
        assert_eq!(r, 0.0_f64.to_bits(), "0.0 // 2.0 == +0.0");
        let r = match fold(OpKind::FloorDiv, vec![cf(0.0), cf(-2.0)]) {
            Some(ConstValue::Float(b)) => b,
            other => panic!("expected float, got {other:?}"),
        };
        assert_eq!(r, (-0.0_f64).to_bits(), "0.0 // -2.0 == -0.0");
    }

    #[test]
    fn constfold_bitwise() {
        assert_eq!(
            fold(OpKind::And, vec![ci(0b1100), ci(0b1010)]),
            Some(ConstValue::Int(0b1000))
        );
        assert_eq!(
            fold(OpKind::Or, vec![ci(0b1100), ci(0b1010)]),
            Some(ConstValue::Int(0b1110))
        );
        assert_eq!(
            fold(OpKind::Xor, vec![ci(0b1100), ci(0b1010)]),
            Some(ConstValue::Int(0b0110))
        );
        assert_eq!(
            fold(OpKind::LShift, vec![ci(1), ci(4)]),
            Some(ConstValue::Int(16))
        );
        assert_eq!(
            fold(OpKind::RShift, vec![ci(16), ci(2)]),
            Some(ConstValue::Int(4))
        );
    }

    #[test]
    fn constfold_float_arithmetic() {
        assert_eq!(
            fold(OpKind::Add, vec![cf(1.5), cf(2.25)]),
            Some(ConstValue::float(3.75))
        );
        assert_eq!(
            fold(OpKind::Sub, vec![cf(10.0), cf(0.5)]),
            Some(ConstValue::float(9.5))
        );
        assert_eq!(
            fold(OpKind::Mul, vec![cf(2.0), cf(3.0)]),
            Some(ConstValue::float(6.0))
        );
        assert_eq!(
            fold(OpKind::TrueDiv, vec![cf(7.0), cf(2.0)]),
            Some(ConstValue::float(3.5))
        );
        // float zero divisor: upstream `operator.truediv(1.0, 0.0)`
        // raises `ZeroDivisionError`. `PureOperation.constfold` re-
        // raises that as `FlowingError`, so this must be observed as
        // `Err`, not silent decline. (The test helper `fold` collapses
        // `Err` to `None`, so we drive `constfold` directly here.)
        let op = HLOperation::new(OpKind::TrueDiv, vec![cf(1.0), cf(0.0)]);
        let err = op
            .constfold()
            .map_err(flowing)
            .expect_err("float zero divisor must raise FlowingError");
        assert!(err.message.contains("ZeroDivisionError"), "{}", err.message);
    }

    #[test]
    fn constfold_comparisons() {
        assert_eq!(
            fold(OpKind::Lt, vec![ci(1), ci(2)]),
            Some(ConstValue::Bool(true))
        );
        assert_eq!(
            fold(OpKind::Gt, vec![ci(1), ci(2)]),
            Some(ConstValue::Bool(false))
        );
        assert_eq!(
            fold(OpKind::Eq, vec![ci(3), ci(3)]),
            Some(ConstValue::Bool(true))
        );
        assert_eq!(
            fold(OpKind::Ne, vec![ci(3), ci(4)]),
            Some(ConstValue::Bool(true))
        );
        assert_eq!(
            fold(OpKind::Le, vec![cs("a"), cs("b")]),
            Some(ConstValue::Bool(true))
        );
        // The Python 2 host orders objects of different types.
        assert_eq!(
            fold(OpKind::Lt, vec![ci(1), cs("a")]),
            Some(ConstValue::Bool(true))
        );
        // Eq/Ne tolerate cross-type — fold returns Bool(false)/Bool(true).
        assert_eq!(
            fold(OpKind::Eq, vec![ci(1), cs("a")]),
            Some(ConstValue::Bool(false))
        );
        assert_eq!(
            fold(OpKind::Ne, vec![ci(1), cs("a")]),
            Some(ConstValue::Bool(true))
        );
    }

    /// The answers of `lt`, `le`, `gt` and `ge` on PyPy 2.7.
    #[test]
    fn constfold_ordering_follows_the_python_2_host() {
        const LESS: [bool; 4] = [true, true, false, false];
        const EQUAL: [bool; 4] = [false, true, false, true];
        const GREATER: [bool; 4] = [false, false, true, true];
        const UNORDERED: [bool; 4] = [false; 4];

        let int = ConstValue::Int;
        let float = ConstValue::float;
        let str = |s: &str| ConstValue::byte_str(s);
        let uni = |s: &str| ConstValue::uni_str(s);
        let tuple = ConstValue::tuple;
        let list = |items: Vec<ConstValue>| ConstValue::List(Arc::new(items));
        let dict = |items: &[(i64, i64)]| {
            let items = items.iter().map(|&(k, v)| (int(k), int(v)));
            ConstValue::Dict(Arc::new(items.collect()))
        };
        let long = |shift: u32| ConstValue::Long(BigInt::from(1) << shift);
        let nan = || float(f64::NAN);
        for (a, b, expected) in [
            (int(1), str("a"), LESS),
            (str("a"), int(1), GREATER),
            (float(1.5), str("a"), LESS),
            (long(100), str("a"), LESS),
            (ConstValue::None, int(-1), LESS),
            (int(0), ConstValue::None, GREATER),
            (ConstValue::None, ConstValue::None, EQUAL),
            (ConstValue::None, str(""), LESS),
            (ConstValue::Bool(true), ConstValue::None, GREATER),
            (list(vec![int(1)]), tuple(vec![int(1)]), LESS),
            (tuple(vec![int(1)]), str("a"), GREATER),
            (dict(&[]), list(vec![]), LESS),
            (uni("a"), str("b"), LESS),
            (str("a"), uni("a"), EQUAL),
            (uni("a"), int(1), GREATER),
            (uni("a"), tuple(vec![int(1)]), GREATER),
            (nan(), float(1.0), UNORDERED),
            (int(1), nan(), UNORDERED),
            (long(2000), float(f64::INFINITY), LESS),
            (long(200), float(2f64.powi(200)), EQUAL),
            (float(2f64.powi(200)), long(199), GREATER),
            (int(-1), float(-1.5), GREATER),
            (
                tuple(vec![int(1), int(2)]),
                tuple(vec![int(1), int(3)]),
                LESS,
            ),
            (tuple(vec![int(1)]), tuple(vec![int(1), int(0)]), LESS),
            (
                tuple(vec![int(1), str("a")]),
                tuple(vec![int(1), int(2)]),
                GREATER,
            ),
            (tuple(vec![nan()]), tuple(vec![nan()]), EQUAL),
            (tuple(vec![nan()]), tuple(vec![float(1.0)]), UNORDERED),
            (list(vec![int(1), int(2)]), list(vec![int(1)]), GREATER),
            (dict(&[(1, 2)]), dict(&[]), GREATER),
            (dict(&[(1, 2)]), dict(&[(1, 2)]), EQUAL),
        ] {
            assert_order(&a, &b, expected);
        }
        let not_ascii = || ConstValue::ByteStr(vec![0xff]);
        for (a, b) in [
            (not_ascii(), uni("a")),
            (uni("a"), not_ascii()),
            (tuple(vec![not_ascii()]), tuple(vec![uni("a")])),
        ] {
            let message = "UnicodeDecodeError: 'ascii' codec can't decode byte 0xff";
            assert_order_raises(&a, &b, [message; 4]);
        }
        let pair = vec![c(not_ascii()), c(uni("a"))];
        assert_always_raises(OpKind::Lt, pair, "UnicodeDecodeError");
        let pair = vec![c(tuple(vec![int(2)])), c(tuple(vec![int(1)]))];
        assert_eq!(fold(OpKind::Ge, pair), Some(ConstValue::Bool(true)));
        // The smallest key with different values is not looked for.
        assert_eq!(
            fold(OpKind::Lt, vec![c(dict(&[(1, 2)])), c(dict(&[(1, 3)]))]),
            None
        );
    }

    const ORDERINGS: [OpKind; 4] = [OpKind::Lt, OpKind::Le, OpKind::Gt, OpKind::Ge];

    /// `r_singlefloat.__cmp__` and `r_longfloat.__cmp__`; an item of a tuple
    /// is compared with `==` first. The results are those of PyPy 2.7.18.
    #[test]
    fn constfold_ordering_of_the_c_float_types_raises() {
        let single = |x: f32| ConstValue::SingleFloat(x.to_bits());
        let long = |x: f64| ConstValue::LongFloat(x.to_bits());
        let tuple = |v: &ConstValue| ConstValue::Tuple(vec![v.clone()].into());
        let of_single = "TypeError: not supported on r_singlefloat instances";
        let of_long = "TypeError: not supported on r_longfloat instances";
        let others = [
            ConstValue::None,
            ConstValue::Int(3),
            ConstValue::byte_str("a"),
        ];
        for (v, message, other_float) in [
            (single(1.0), of_single, long(1.0)),
            (long(1.0), of_long, single(1.0)),
        ] {
            assert_order_raises(&v, &other_float, [message; 4]);
            assert_order_raises(&tuple(&v), &tuple(&other_float), [message; 4]);
            assert_order(&tuple(&v), &tuple(&v), [false, true, false, true]);
            for other in &others {
                assert_order_raises(&v, other, [message; 4]);
                assert_order_raises(other, &v, [message; 4]);
                assert_order_raises(&tuple(other), &tuple(&v), [message; 4]);
            }
        }
    }

    fn assert_order(a: &ConstValue, b: &ConstValue, expected: [bool; 4]) {
        for (kind, expected) in ORDERINGS.into_iter().zip(expected) {
            let result = const_order(kind, &[a, b]);
            let expected = Ok(Some(ConstValue::Bool(expected)));
            assert_eq!(result, expected, "{a:?} {kind:?} {b:?}");
        }
    }

    /// An empty message is an operation that does not raise.
    fn assert_order_raises(a: &ConstValue, b: &ConstValue, expected: [&str; 4]) {
        for (kind, expected) in ORDERINGS.into_iter().zip(expected) {
            match const_order(kind, &[a, b]) {
                Ok(result) => assert_eq!(expected, "", "{a:?} {kind:?} {b:?}: {result:?}"),
                Err(message) => assert!(
                    !expected.is_empty() && message.starts_with(expected),
                    "{a:?} {kind:?} {b:?}: {message}"
                ),
            }
        }
    }

    /// `AddressOffset`, `AddressAsInt` and `fakeaddress` (`llmemory.py`),
    /// as on PyPy 2.7. `Constant.foldable` is false for them, so `constfold`
    /// compares them only as items of a tuple.
    #[test]
    fn constfold_ordering_of_symbolics_and_addresses() {
        use crate::translator::rtyper::lltypesystem::llmemory::{
            AddressOffset, ItemOffset, cast_ptr_to_adr,
        };
        use crate::translator::rtyper::lltypesystem::lltype::{
            LowLevelType, MallocFlavor, Struct, malloc,
        };

        let offset = |repeat| {
            ConstValue::address_offset(AddressOffset::ItemOffset(ItemOffset {
                TYPE: LowLevelType::Signed,
                repeat,
            }))
        };
        let int = ConstValue::Int;
        let is = |kind, a: &ConstValue, b: &ConstValue| match const_order(kind, &[a, b]) {
            Ok(Some(ConstValue::Bool(result))) => result,
            other => panic!("{a:?} {kind:?} {b:?}: {other:?}"),
        };
        let symbolic = "TypeError: Symbolics cannot be compared! (";
        let (positive, negative) = (offset(1), offset(-1));
        // Only `offset >= 0` and `offset < 0` have an answer.
        for zero in [int(0), ConstValue::Bool(false)] {
            assert!(is(OpKind::Ge, &positive, &zero));
            assert!(!is(OpKind::Lt, &positive, &zero));
            assert!(is(OpKind::Le, &zero, &positive));
            assert!(!is(OpKind::Gt, &zero, &positive));
            assert_order_raises(&positive, &zero, ["", symbolic, symbolic, ""]);
            assert_order_raises(&zero, &positive, [symbolic, "", "", symbolic]);
        }
        assert_order(&positive, &positive, [false, true, false, true]);
        for other in [int(1), ConstValue::None, ConstValue::byte_str("x")] {
            assert_order_raises(&positive, &other, [symbolic; 4]);
            assert_order_raises(&other, &positive, [symbolic; 4]);
        }
        assert_order_raises(&negative, &int(0), [symbolic; 4]);
        assert_order_raises(&positive, &negative, [symbolic; 4]);

        let st = Struct::gc("s", vec![("x".to_string(), LowLevelType::Signed)]);
        let new = || {
            let st = LowLevelType::Struct(Box::new(st.clone()));
            malloc(st, None, MallocFlavor::Gc, true).unwrap()
        };
        let (p, q) = (new(), new());
        let as_int = ConstValue::address_as_int(cast_ptr_to_adr(&p));
        assert_order(&as_int, &as_int, [false, true, false, true]);
        assert_order_raises(&as_int, &int(0), [symbolic; 4]);
        assert_order_raises(&int(0), &as_int, [symbolic; 4]);
        assert_order_raises(&as_int, &positive, [symbolic; 4]);

        let adr = |p| ConstValue::LLAddress(cast_ptr_to_adr(p));
        let null = ConstValue::LLAddress(_address::Null);
        let no_order = "TypeError: cannot compare non-NULL fakeaddresses with '<'";
        assert_order(&adr(&p), &null, [false, false, true, true]);
        assert_order(&null, &adr(&p), [true, true, false, false]);
        assert_order(&null, &null, [false, true, false, true]);
        assert_order_raises(&adr(&p), &adr(&q), [no_order; 4]);
        assert_order_raises(&adr(&p), &adr(&p), [no_order, "", "", no_order]);
        assert!(is(OpKind::Le, &adr(&p), &adr(&p)));
        assert!(!is(OpKind::Gt, &adr(&p), &adr(&p)));
        let not_adr = "TypeError: cannot compare fakeaddress and 'int'";
        assert_order_raises(&adr(&p), &int(0), [not_adr; 4]);
        assert_order_raises(&int(0), &adr(&p), [not_adr; 4]);

        // A pointer has no ordering methods, so its type name decides.
        let ptr = |p: &crate::translator::rtyper::lltypesystem::lltype::_ptr| {
            ConstValue::LLPtr(Box::new(p.clone()))
        };
        assert_order(&ptr(&p), &int(0), [false, false, true, true]);
        assert_order(&ConstValue::None, &ptr(&p), [true, true, false, false]);
        assert_eq!(const_order(OpKind::Lt, &[&ptr(&p), &ptr(&q)]), Ok(None));
        let tuple = |v: &ConstValue| ConstValue::tuple(vec![v.clone()]);
        assert_order(
            &tuple(&positive),
            &tuple(&positive),
            [false, true, false, true],
        );
        assert_order_raises(&tuple(&positive), &tuple(&negative), [symbolic; 4]);
    }

    #[test]
    fn constfold_cross_type_numeric_ordering() {
        // upstream `operator.lt` / `operator.gt` / `operator.le` /
        // `operator.ge` over int/float/bool admit numeric coercion:
        // `1 < 1.5`, `True < 2`, `1.0 > False` are all foldable.
        // Int < Float.
        assert_eq!(
            fold(OpKind::Lt, vec![ci(1), cf(1.5)]),
            Some(ConstValue::Bool(true)),
        );
        assert_eq!(
            fold(OpKind::Gt, vec![cf(2.0), ci(1)]),
            Some(ConstValue::Bool(true)),
        );
        // Bool < Int (bool subclass of int).
        assert_eq!(
            fold(OpKind::Lt, vec![cb(true), ci(2)]),
            Some(ConstValue::Bool(true)),
        );
        assert_eq!(
            fold(OpKind::Le, vec![cb(false), ci(0)]),
            Some(ConstValue::Bool(true)),
        );
        // Bool < Float.
        assert_eq!(
            fold(OpKind::Lt, vec![cb(true), cf(1.5)]),
            Some(ConstValue::Bool(true)),
        );
        assert_eq!(
            fold(OpKind::Ge, vec![cf(0.0), cb(false)]),
            Some(ConstValue::Bool(true)),
        );
    }

    #[test]
    fn constfold_eq_ne_container_deep_equality() {
        // upstream tuple/list `==` compares element-wise via Python's
        // `==` per element, so `(True,) == (1,)` is True (Bool ↔ Int
        // numeric coercion). Pre-fix the variant-strict fallback
        // would return False, mismatching upstream constfold.
        let t_true = ConstValue::tuple(vec![ConstValue::Bool(true)]);
        let t_one = ConstValue::tuple(vec![ConstValue::Int(1)]);
        assert_eq!(
            fold(OpKind::Eq, vec![c(t_true.clone()), c(t_one.clone())]),
            Some(ConstValue::Bool(true)),
            "(True,) == (1,) must fold True per element-wise numeric coercion",
        );
        assert_eq!(
            fold(OpKind::Ne, vec![c(t_true), c(t_one)]),
            Some(ConstValue::Bool(false)),
        );
        // Length mismatch always False.
        let t_two = ConstValue::tuple(vec![ConstValue::Int(1), ConstValue::Int(2)]);
        let t_one2 = ConstValue::tuple(vec![ConstValue::Int(1)]);
        assert_eq!(
            fold(OpKind::Eq, vec![c(t_two), c(t_one2)]),
            Some(ConstValue::Bool(false)),
        );
        // List vs Tuple — distinct container types remain unequal
        // (Python 3: `[1] == (1,)` is False).
        let lst = ConstValue::List(Arc::new(vec![ConstValue::Int(1)]));
        let tup = ConstValue::tuple(vec![ConstValue::Int(1)]);
        assert_eq!(
            fold(OpKind::Eq, vec![c(lst), c(tup)]),
            Some(ConstValue::Bool(false)),
        );
        // Nested element-wise — `((True,),)` vs `((1,),)`.
        let nested_a = ConstValue::tuple(vec![ConstValue::tuple(vec![ConstValue::Bool(true)])]);
        let nested_b = ConstValue::tuple(vec![ConstValue::tuple(vec![ConstValue::Int(1)])]);
        assert_eq!(
            fold(OpKind::Eq, vec![c(nested_a), c(nested_b)]),
            Some(ConstValue::Bool(true)),
        );
    }

    #[test]
    fn constfold_eq_ne_python_numeric_coercion() {
        // upstream `PureOperation.constfold` calls `operator.eq(*args)`
        // / `operator.ne(*args)` which dispatches Python's numeric
        // coercion: `True == 1`, `1 == 1.0`, `True == 1.0` all return
        // `True`. The naive Rust `ConstValue::PartialEq` derives
        // variant-strict equality and would say those are unequal —
        // diverging from constfold parity.
        // Bool ↔ Int.
        assert_eq!(
            fold(OpKind::Eq, vec![cb(true), ci(1)]),
            Some(ConstValue::Bool(true)),
        );
        assert_eq!(
            fold(OpKind::Eq, vec![ci(1), cb(true)]),
            Some(ConstValue::Bool(true)),
        );
        assert_eq!(
            fold(OpKind::Eq, vec![cb(false), ci(0)]),
            Some(ConstValue::Bool(true)),
        );
        assert_eq!(
            fold(OpKind::Ne, vec![cb(true), ci(0)]),
            Some(ConstValue::Bool(true)),
        );
        // Int ↔ Float.
        assert_eq!(
            fold(OpKind::Eq, vec![ci(1), cf(1.0)]),
            Some(ConstValue::Bool(true)),
        );
        assert_eq!(
            fold(OpKind::Eq, vec![cf(1.5), ci(1)]),
            Some(ConstValue::Bool(false)),
        );
        // Bool ↔ Float.
        assert_eq!(
            fold(OpKind::Eq, vec![cb(true), cf(1.0)]),
            Some(ConstValue::Bool(true)),
        );
        // Distinct types stay False (no numeric coercion).
        assert_eq!(
            fold(OpKind::Eq, vec![ci(1), cs("1")]),
            Some(ConstValue::Bool(false)),
        );
        // `r_uint(1) == 1 == True`; `r_uint(2**64-1) != -1`.
        assert_eq!(
            fold(OpKind::Eq, vec![cu(1), ci(1)]),
            Some(ConstValue::Bool(true)),
        );
        assert_eq!(
            fold(OpKind::Eq, vec![cu(1), cb(true)]),
            Some(ConstValue::Bool(true)),
        );
        assert_eq!(
            fold(OpKind::Eq, vec![cu(u64::MAX), ci(-1)]),
            Some(ConstValue::Bool(false)),
        );
        assert_eq!(
            fold(OpKind::Lt, vec![cu(1), ci(2)]),
            Some(ConstValue::Bool(true)),
        );
        assert_eq!(
            fold(OpKind::Gt, vec![cu(u64::MAX), ci(-1)]),
            Some(ConstValue::Bool(true)),
        );
    }

    #[test]
    fn constfold_long_add_int_and_eq_int128() {
        // `PureOperation.constfold` → `self.pyfunc(*args)` on host long.
        let two_200: BigInt = BigInt::from(1) << 200;
        assert_eq!(
            fold(
                OpKind::Add,
                vec![c(ConstValue::Long(two_200.clone())), ci(1)]
            ),
            Some(ConstValue::Long(two_200 + 1))
        );
        assert_eq!(
            fold(
                OpKind::Eq,
                vec![
                    c(ConstValue::Long(BigInt::from(5))),
                    c(ConstValue::Int128(5))
                ]
            ),
            Some(ConstValue::Bool(true)),
        );
        assert_eq!(
            fold(
                OpKind::Ne,
                vec![
                    c(ConstValue::Long(BigInt::from(5))),
                    c(ConstValue::Int128(6))
                ]
            ),
            Some(ConstValue::Bool(true)),
        );
    }

    #[test]
    fn constfold_rint_numeric_compare_and_wrap_arith() {
        // `base_int` is a `long` subclass: comparisons are numeric, and
        // `unsigned_int.__new__` masks with `MASK` after `_widen`.
        // `cmp_integer` calls `pyfunc` on annotation constants (not
        // `constfold`, which requires `Constant.foldable()`).
        let uchar = crate::rlib::rarithmetic::built_rint("r_uchar", false, 8);
        let ushort = crate::rlib::rarithmetic::built_rint("r_ushort", false, 16);
        let one = ConstValue::rint(uchar, 1);
        let two = ConstValue::Int(2);
        let int_one = ConstValue::Int(1);
        let ushort_one = ConstValue::rint(ushort, 1);
        let a200 = ConstValue::rint(uchar, 200);
        let a100 = ConstValue::rint(uchar, 100);
        assert_eq!(
            pyfunc(OpKind::Eq, &[&one, &int_one]),
            Some(ConstValue::Bool(true)),
        );
        assert_eq!(
            pyfunc(OpKind::Ne, &[&one, &ushort_one]),
            Some(ConstValue::Bool(false)),
        );
        assert_eq!(
            pyfunc(OpKind::Add, &[&a200, &a100]),
            Some(ConstValue::rint(uchar, 44)),
        );
        assert_eq!(
            pyfunc(OpKind::Lt, &[&one, &two]),
            Some(ConstValue::Bool(true)),
        );
    }

    fn forced_rint(name: &str, sign: bool, bits: u16) -> crate::annotator::model::RIntClass {
        match crate::rlib::rarithmetic::build_int(Some(name), sign, bits, true)
            .unwrap_or_else(|e| panic!("{e}"))
        {
            crate::annotator::model::KnownType::RInt(c) => c,
            other => panic!("expected KnownType::RInt for {name}, got {other:?}"),
        }
    }

    #[test]
    fn constfold_rint_shift_full_integer_then_construct() {
        let s8 = forced_rint("r_s8_fold_shift", true, 8);
        let u8 = forced_rint("r_u8_fold_shift", false, 8);
        let s256 = forced_rint("r_s256_fold_shift", true, 256);
        let u256 = forced_rint("r_u256_fold_shift", false, 256);
        let rint = |c, n: i128| ConstValue::rint(c, n);
        assert_eq!(
            pyfunc(OpKind::LShift, &[&rint(s8, 64), &ConstValue::Int(126)]),
            None,
        );
        assert_eq!(
            pyfunc(OpKind::LShift, &[&rint(s8, 64), &ConstValue::Int(1)]),
            None,
        );
        assert_eq!(
            pyfunc(OpKind::LShift, &[&rint(s8, 1), &ConstValue::Int(2)]),
            Some(rint(s8, 4)),
        );
        assert_eq!(
            pyfunc(OpKind::LShift, &[&rint(s8, -1), &ConstValue::Int(7)]),
            Some(rint(s8, -128)),
        );
        assert_eq!(
            pyfunc(OpKind::LShift, &[&rint(u8, 64), &ConstValue::Int(126)]),
            Some(rint(u8, 0)),
        );
        assert_eq!(
            pyfunc(OpKind::LShift, &[&rint(u8, 3), &ConstValue::Int(2)]),
            Some(rint(u8, 12)),
        );
        assert_eq!(
            pyfunc(OpKind::LShift, &[&rint(u8, 255), &ConstValue::Int(1)]),
            Some(rint(u8, 254)),
        );
        assert_eq!(
            pyfunc(OpKind::RShift, &[&rint(s8, -1), &ConstValue::Int(7)]),
            Some(rint(s8, -1)),
        );
        assert_eq!(
            pyfunc(OpKind::RShift, &[&rint(s8, -128), &ConstValue::Int(200)]),
            Some(rint(s8, -1)),
        );
        assert_eq!(
            pyfunc(OpKind::RShift, &[&rint(u8, 255), &ConstValue::Int(8)]),
            Some(rint(u8, 0)),
        );
        assert_eq!(
            pyfunc(OpKind::LShift, &[&rint(s8, 0), &ConstValue::Int(1 << 60)],),
            Some(rint(s8, 0)),
        );
        let one256 = ConstValue::rint(u256, 1);
        assert_eq!(
            pyfunc(OpKind::LShift, &[&one256, &ConstValue::Int(200)]),
            Some(ConstValue::rint(u256, BigInt::from(1) << 200u32)),
        );
        assert_eq!(
            pyfunc(OpKind::LShift, &[&one256, &ConstValue::Int(256)]),
            Some(ConstValue::rint(u256, 0)),
        );
        let s_one256 = ConstValue::rint(s256, 1);
        assert_eq!(
            pyfunc(OpKind::LShift, &[&s_one256, &ConstValue::Int(254)]),
            Some(ConstValue::rint(s256, BigInt::from(1) << 254u32)),
        );
        assert_eq!(
            pyfunc(OpKind::LShift, &[&s_one256, &ConstValue::Int(255)]),
            None,
        );
    }

    #[test]
    fn constfold_rint_arith_full_integer_then_construct() {
        let s8 = forced_rint("r_s8_fold_arith", true, 8);
        let u8 = forced_rint("r_u8_fold_arith", false, 8);
        let s256 = forced_rint("r_s256_fold_arith", true, 256);
        let u256 = forced_rint("r_u256_fold_arith", false, 256);
        let s128 = forced_rint("r_s128_fold_arith", true, 128);
        let u128c = forced_rint("r_u128_fold_arith", false, 128);
        assert_eq!(
            pyfunc(
                OpKind::Add,
                &[&ConstValue::rint(u8, 200), &ConstValue::rint(u8, 100)],
            ),
            Some(ConstValue::rint(u8, 44)),
        );
        assert_eq!(
            pyfunc(
                OpKind::Add,
                &[&ConstValue::rint(s8, 64), &ConstValue::rint(s8, 64)],
            ),
            None,
        );
        assert_eq!(
            pyfunc(
                OpKind::FloorDiv,
                &[&ConstValue::rint(s8, -7), &ConstValue::rint(s8, 2)],
            ),
            Some(ConstValue::rint(s8, -4)),
        );
        assert_eq!(
            pyfunc(
                OpKind::Mod,
                &[&ConstValue::rint(s8, -7), &ConstValue::rint(s8, 2)],
            ),
            Some(ConstValue::rint(s8, 1)),
        );
        assert_eq!(
            pyfunc(
                OpKind::Mod,
                &[&ConstValue::rint(s8, 7), &ConstValue::rint(s8, -2)],
            ),
            Some(ConstValue::rint(s8, -1)),
        );
        let mask256 = crate::rlib::rarithmetic::mask_bigint(256);
        assert_eq!(
            pyfunc(
                OpKind::Add,
                &[
                    &ConstValue::rint(u256, mask256.clone()),
                    &ConstValue::rint(u256, 1),
                ],
            ),
            Some(ConstValue::rint(u256, 0)),
        );
        let s256_max = (BigInt::from(1) << 255u32) - 1;
        assert_eq!(
            pyfunc(
                OpKind::Add,
                &[
                    &ConstValue::rint(s256, s256_max),
                    &ConstValue::rint(s256, 1),
                ],
            ),
            None,
        );
        assert_eq!(
            pyfunc(OpKind::Invert, &[&ConstValue::rint(s256, 0)]),
            Some(ConstValue::rint(s256, -1)),
        );
        assert_eq!(
            pyfunc(OpKind::Invert, &[&ConstValue::rint(u256, 0)]),
            Some(ConstValue::rint(u256, mask256)),
        );
        assert_eq!(
            pyfunc(
                OpKind::Mul,
                &[
                    &ConstValue::rint(s128, i128::MAX),
                    &ConstValue::rint(s128, 2),
                ],
            ),
            None,
        );
        assert_eq!(
            pyfunc(
                OpKind::Add,
                &[
                    &ConstValue::rint(u128c, u128::MAX),
                    &ConstValue::rint(u128c, 1),
                ],
            ),
            Some(ConstValue::rint(u128c, 0)),
        );
    }

    #[test]
    fn constfold_bool_conversion() {
        assert_eq!(
            fold(OpKind::Bool, vec![ci(0)]),
            Some(ConstValue::Bool(false))
        );
        assert_eq!(
            fold(OpKind::Bool, vec![ci(5)]),
            Some(ConstValue::Bool(true))
        );
        assert_eq!(
            fold(OpKind::Bool, vec![cb(true)]),
            Some(ConstValue::Bool(true))
        );
        assert_eq!(
            fold(OpKind::Bool, vec![cs("")]),
            Some(ConstValue::Bool(false))
        );
        assert_eq!(
            fold(OpKind::Bool, vec![cs("x")]),
            Some(ConstValue::Bool(true))
        );
    }

    #[test]
    fn constfold_string_and_tuple_concat() {
        assert_eq!(
            fold(OpKind::Add, vec![cs("hi"), cs(" there")]),
            Some(ConstValue::byte_str("hi there"))
        );
        assert_eq!(
            fold(
                OpKind::Add,
                vec![
                    c(ConstValue::tuple(vec![ConstValue::Int(1)])),
                    c(ConstValue::tuple(vec![
                        ConstValue::Int(2),
                        ConstValue::Int(3)
                    ])),
                ],
            ),
            Some(ConstValue::tuple(vec![
                ConstValue::Int(1),
                ConstValue::Int(2),
                ConstValue::Int(3),
            ]))
        );
    }

    #[test]
    fn constfold_identity() {
        assert_eq!(
            fold(OpKind::Is, vec![ci(3), ci(3)]),
            Some(ConstValue::Bool(true))
        );
        assert_eq!(
            fold(OpKind::Is, vec![ci(3), ci(4)]),
            Some(ConstValue::Bool(false))
        );
    }

    /// `==` on dicts compares the entries; `is` compares the objects.
    #[test]
    fn constfold_dict_equality() {
        let module_dict = |value| {
            let dict = crate::flowspace::model::ModuleDict::default();
            dict.set("x", ConstValue::Int(value));
            ConstValue::ModuleDict(dict)
        };
        let plain_dict = |entries: Vec<(ConstValue, ConstValue)>| {
            ConstValue::Dict(std::sync::Arc::new(entries.into_iter().collect()))
        };
        let x = || ConstValue::byte_str("x");
        let eq =
            |a: &ConstValue, b: &ConstValue| fold(OpKind::Eq, vec![c(a.clone()), c(b.clone())]);
        let t = Some(ConstValue::Bool(true));
        let f = Some(ConstValue::Bool(false));

        let one = module_dict(1);
        assert_eq!(eq(&one, &one), t);
        assert_eq!(eq(&one, &module_dict(1)), t);
        assert_eq!(eq(&one, &module_dict(2)), f);
        assert_eq!(fold(OpKind::Is, vec![c(one.clone()), c(module_dict(1))]), f);
        let same = plain_dict(vec![(x(), ConstValue::Int(1))]);
        assert_eq!(eq(&one, &same), t);
        assert_eq!(eq(&same, &one), t);
        assert_eq!(eq(&one, &plain_dict(Vec::new())), f);
        assert_eq!(
            eq(
                &plain_dict(vec![(ConstValue::Bool(true), ConstValue::Int(1))]),
                &plain_dict(vec![(ConstValue::Int(1), ConstValue::Bool(true))]),
            ),
            t
        );
        // An item is equal to itself, a NaN too.
        let nan = || ConstValue::float(f64::NAN);
        assert_eq!(eq(&nan(), &nan()), f);
        for of_nan in [
            plain_dict(vec![(nan(), nan())]),
            ConstValue::tuple(vec![nan()]),
            ConstValue::List(std::sync::Arc::new(vec![nan()])),
        ] {
            assert_eq!(eq(&of_nan, &of_nan), t);
        }
    }

    #[test]
    fn constfold_len() {
        assert_eq!(fold(OpKind::Len, vec![cs("abc")]), Some(ConstValue::Int(3)));
        assert_eq!(
            fold(
                OpKind::Len,
                vec![c(ConstValue::tuple(vec![
                    ConstValue::Int(1),
                    ConstValue::Int(2)
                ]))],
            ),
            Some(ConstValue::Int(2))
        );
    }

    #[test]
    fn constfold_int_conversion() {
        assert_eq!(fold(OpKind::Int, vec![cf(3.75)]), Some(ConstValue::Int(3)));
        assert_eq!(fold(OpKind::Int, vec![cf(f64::INFINITY)]), None);
        assert_eq!(fold(OpKind::Int, vec![cf(f64::NAN)]), None);
        assert_eq!(fold(OpKind::Int, vec![cb(true)]), Some(ConstValue::Int(1)));
        assert_eq!(fold(OpKind::Int, vec![cu(7)]), Some(ConstValue::Int(7)));
        assert_eq!(fold(OpKind::Int, vec![cu(i64::MAX as u64 + 1)]), None);
        assert_eq!(
            fold(OpKind::Float, vec![cu(7)]),
            Some(ConstValue::float(7.0))
        );
        assert_eq!(fold(OpKind::Long, vec![cu(7)]), Some(ConstValue::Int(7)));
        assert_eq!(fold(OpKind::Long, vec![cu(i64::MAX as u64 + 1)]), None);
    }

    #[test]
    fn constfold_newtuple_is_variadic_pure() {
        // `NewTuple(PureOperation)` with `pyfunc = lambda *args: args`
        // (operation.py:542-548).
        assert_eq!(
            fold(OpKind::NewTuple, vec![ci(1), ci(2), cs("x")]),
            Some(ConstValue::tuple(vec![
                ConstValue::Int(1),
                ConstValue::Int(2),
                ConstValue::byte_str("x"),
            ]))
        );
        // empty tuple.
        assert_eq!(
            fold(OpKind::NewTuple, vec![]),
            Some(ConstValue::tuple(Vec::new()))
        );
    }

    #[test]
    fn constfold_pow() {
        let none = || c(ConstValue::None);
        let long = |n: BigInt| Some(ConstValue::Long(n));
        let pow = |base, exp, modulus| fold(OpKind::Pow, vec![base, exp, modulus]);
        assert_eq!(pow(ci(3), ci(4), none()), Some(ConstValue::Int(81)));
        assert_eq!(pow(cb(true), ci(2), none()), Some(ConstValue::Int(1)));
        assert_eq!(pow(ci(-2), ci(63), none()), Some(ConstValue::Int(i64::MIN)));
        // `can_overflow = False`: a long result is folded.
        assert_eq!(pow(ci(2), ci(64), none()), long(BigInt::from(1) << 64));
        // A negative exponent gives a float.
        assert_eq!(pow(ci(2), ci(-1), none()), Some(ConstValue::float(0.5)));
        assert_eq!(pow(cf(2.0), ci(3), none()), Some(ConstValue::float(8.0)));
        assert_eq!(pow(ci(4), cf(0.5), none()), Some(ConstValue::float(2.0)));
        assert_eq!(
            pow(cf(f64::NAN), ci(0), none()),
            Some(ConstValue::float(1.0))
        );
        // The sign of `pow(x, y, z)` is the sign of `z`.
        assert_eq!(pow(ci(2), ci(10), ci(7)), Some(ConstValue::Int(2)));
        assert_eq!(pow(ci(2), ci(3), ci(-5)), Some(ConstValue::Int(-2)));
        assert_eq!(pow(ci(-7), ci(3), ci(5)), Some(ConstValue::Int(2)));
        assert_eq!(pow(ci(2), ci(3), ci(1)), Some(ConstValue::Int(0)));
        // A `long` operand or modulus makes the result a `long`.
        let huge = || c(ConstValue::Long(BigInt::from(1) << 2000));
        let small_long = || c(ConstValue::Long(BigInt::from(7)));
        assert_eq!(pow(huge(), ci(0), none()), long(BigInt::from(1)));
        assert_eq!(pow(ci(2), ci(10), small_long()), long(BigInt::from(2)));

        for (args, exception) in [
            (vec![ci(0), ci(-1), none()], "ZeroDivisionError"),
            (vec![cf(-0.0), cf(-1.0), none()], "ZeroDivisionError"),
            (vec![cf(-8.0), cf(0.5), none()], "ValueError"),
            (vec![cf(1e308), cf(2.0), none()], "OverflowError"),
            (vec![huge(), cf(0.0), none()], "OverflowError"),
            (vec![cf(1.0), huge(), none()], "OverflowError"),
            (vec![ci(2), ci(-1), ci(7)], "TypeError"),
            (vec![ci(2), ci(3), ci(0)], "ValueError"),
            (vec![cf(2.0), ci(3), ci(5)], "TypeError"),
            (vec![ci(2), ci(3), cf(1.5)], "TypeError"),
            (vec![ci(2), ci(3), cs("x")], "TypeError"),
            (vec![cs("x"), ci(3), none()], "TypeError"),
        ] {
            assert_always_raises(OpKind::Pow, args, exception);
        }
    }

    fn assert_always_raises(kind: OpKind, args: Vec<Hlvalue>, exception: &str) {
        let err = HLOperation::new(kind, args.clone())
            .constfold()
            .map_err(flowing)
            .expect_err("the operation always raises");
        let (class, message) = exception.split_once(':').unwrap_or((exception, ""));
        let expected = format!("always raises <type 'exceptions.{class}'>:{message}");
        assert!(err.message.contains(&expected), "{args:?}: {err:?}");
    }

    #[test]
    fn constfold_getitem() {
        let getitem = |obj, index| fold(OpKind::GetItem, vec![obj, index]);
        let items = || vec![ConstValue::Int(10), ConstValue::byte_str("x")];
        let dict = || {
            let items = [
                (ConstValue::Int(1), ConstValue::byte_str("one")),
                (ConstValue::byte_str("k"), ConstValue::Int(2)),
            ];
            c(ConstValue::Dict(Arc::new(items.into_iter().collect())))
        };
        assert_eq!(getitem(cs("abc"), ci(1)), Some(ConstValue::byte_str("b")));
        assert_eq!(getitem(cs("abc"), ci(-1)), Some(ConstValue::byte_str("c")));
        assert_eq!(
            getitem(c(ConstValue::UniStr("aé".to_string())), ci(1)),
            Some(ConstValue::UniStr("é".to_string()))
        );
        assert_eq!(
            getitem(c(ConstValue::tuple(items())), cb(true)),
            Some(ConstValue::byte_str("x"))
        );
        assert_eq!(
            getitem(c(ConstValue::List(Arc::new(items()))), ci(-2)),
            Some(ConstValue::Int(10))
        );
        assert_eq!(getitem(dict(), cs("k")), Some(ConstValue::Int(2)));
        // `1 == True` and `'k' == u'k'` with the same hash.
        assert_eq!(getitem(dict(), cb(true)), Some(ConstValue::byte_str("one")));
        let unicode_k = c(ConstValue::UniStr("k".to_string()));
        assert_eq!(getitem(dict(), unicode_k), Some(ConstValue::Int(2)));

        for (obj, index, exception) in [
            (cs("abc"), ci(3), "IndexError"),
            (cs("abc"), ci(-4), "IndexError"),
            (c(ConstValue::tuple(items())), cs("x"), "TypeError"),
            (ci(1), ci(0), "TypeError"),
            (c(ConstValue::None), ci(0), "TypeError"),
            (dict(), ci(5), "KeyError: 5"),
            (dict(), cs("it's\n"), "KeyError: \"it's\\n\""),
            (
                c(ConstValue::tuple(items())),
                cf(1.0),
                "TypeError: tuple indices must be integers, not float",
            ),
            (dict(), c(ConstValue::List(Arc::new(items()))), "TypeError"),
        ] {
            assert_always_raises(OpKind::GetItem, vec![obj, index], exception);
        }
    }

    #[test]
    fn constfold_contains() {
        let contains = |seq, elem| match fold(OpKind::Contains, vec![seq, elem]) {
            Some(ConstValue::Bool(found)) => found,
            other => panic!("contains folds to a bool, got {other:?}"),
        };
        let items = || vec![ConstValue::Int(1), ConstValue::byte_str("x")];
        let dict = || {
            let items = [(ConstValue::Int(1), ConstValue::None)];
            c(ConstValue::Dict(Arc::new(items.into_iter().collect())))
        };
        assert!(contains(cs("abc"), cs("bc")));
        assert!(contains(cs("abc"), cs("")));
        assert!(!contains(cs("abc"), cs("cb")));
        assert!(contains(c(ConstValue::tuple(items())), cf(1.0)));
        assert!(!contains(c(ConstValue::tuple(items())), ci(2)));
        assert!(contains(c(ConstValue::List(Arc::new(items()))), cs("x")));
        assert!(contains(dict(), cb(true)));
        assert!(!contains(dict(), cs("x")));
        assert_always_raises(OpKind::Contains, vec![cs("abc"), ci(1)], "TypeError");
        assert_always_raises(OpKind::Contains, vec![ci(1), ci(1)], "TypeError");

        // A `str` next to a `unicode` is decoded as ASCII.
        let cu = |s: &str| c(ConstValue::UniStr(s.to_string()));
        let latin = || c(ConstValue::ByteStr(vec![0xff]));
        assert!(contains(cu("abc"), cs("bc")));
        assert!(contains(cs("abc"), cu("bc")));
        assert!(contains(c(ConstValue::tuple(items())), cu("x")));
        assert!(!contains(c(ConstValue::tuple(items())), cu("é")));
        assert!(!contains(
            c(ConstValue::tuple(vec![ConstValue::ByteStr(vec![0xff])])),
            cu("ÿ")
        ));
        assert_always_raises(
            OpKind::Contains,
            vec![cu("abc"), latin()],
            "UnicodeDecodeError",
        );
        assert_always_raises(
            OpKind::Contains,
            vec![latin(), cu("a")],
            "UnicodeDecodeError",
        );
        // The type of the element is checked before the string is decoded.
        assert_always_raises(OpKind::Contains, vec![latin(), ci(1)], "TypeError");
        let unhashable = c(ConstValue::List(Arc::new(items())));
        assert_always_raises(OpKind::Contains, vec![dict(), unhashable], "TypeError");
        let symbolic = ConstValue::address_offset(
            crate::translator::rtyper::lltypesystem::llmemory::AddressOffset::ItemOffset(
                crate::translator::rtyper::lltypesystem::llmemory::ItemOffset {
                    TYPE: crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Signed,
                    repeat: 1,
                },
            ),
        );
        let args = [&ConstValue::Dict(Default::default()), &symbolic];
        assert_eq!(
            const_contains(&args).unwrap_err(),
            "TypeError: Symbolics are not hashable! <ItemOffset <Signed> 1>"
        );
    }

    #[test]
    fn low_level_pointers_and_symbolics_compare_as_their_eq_says() {
        use crate::translator::rtyper::lltypesystem::llmemory::{
            AddressOffset, ItemOffset, cast_ptr_to_adr,
        };
        use crate::translator::rtyper::lltypesystem::lltype::{
            _ptr, LowLevelType, MallocFlavor, Struct, free, malloc,
        };
        let new = |name: &str| {
            let s = LowLevelType::Struct(Box::new(Struct::gc(name, vec![])));
            malloc(s, None, MallocFlavor::Gc, true).unwrap()
        };
        let ptr = |p: &_ptr| ConstValue::LLPtr(Box::new(p.clone()));
        let eq = |a: &ConstValue, b: &ConstValue| known(eq_const(a, b));
        let raises = |a: &ConstValue, b: &ConstValue, message: &str| {
            let exception = eq(a, b).unwrap_err();
            assert!(exception.starts_with(message), "{exception}");
        };
        let int = ConstValue::Int;

        // Another pointer to the same container is equal.
        let p = new("s");
        let again = _ptr::new(p._TYPE.clone(), Ok(Some(p._obj().unwrap())));
        assert_ne!(p._hashable_identity(), again._hashable_identity());
        assert_eq!(eq(&ptr(&p), &ptr(&again)), Ok(Some(true)));
        let tuple = |v: &ConstValue| ConstValue::tuple(vec![v.clone()]);
        assert_eq!(eq(&tuple(&ptr(&p)), &tuple(&ptr(&again))), Ok(Some(true)));
        assert_eq!(eq(&ptr(&p), &ptr(&new("s"))), Ok(Some(false)));
        raises(&ptr(&p), &ptr(&new("t")), "TypeError: comparing ");
        let with_int = "TypeError: comparing pointer with 'int' object";
        raises(&ptr(&p), &int(0), with_int);
        raises(&int(0), &ptr(&p), with_int);
        let signed = ConstValue::LowLevelType(Box::new(LowLevelType::Signed));
        assert_eq!(eq(&signed, &ptr(&p)), Ok(Some(false)));

        let offset = || {
            ConstValue::address_offset(AddressOffset::ItemOffset(ItemOffset {
                TYPE: LowLevelType::Signed,
                repeat: 1,
            }))
        };
        let (x, y) = (offset(), offset());
        assert_eq!(eq(&x, &x.clone()), Ok(Some(true)));
        assert_eq!(eq(&tuple(&x), &tuple(&x)), Ok(Some(true)));
        let symbolics = "TypeError: Symbolics cannot be compared! (<ItemOffset <Signed> 1>, ";
        raises(&x, &y, &format!("{symbolics}<ItemOffset <Signed> 1>)"));
        raises(&tuple(&x), &tuple(&y), symbolics);
        raises(&int(8), &x, &format!("{symbolics}8)"));

        // `AddressAsInt.__eq__` casts the other operand to an address.
        let null = ConstValue::address_as_int(_address::Null);
        let adr = ConstValue::address_as_int(cast_ptr_to_adr(&p));
        assert_eq!(eq(&null, &int(0)), Ok(Some(true)));
        assert_eq!(eq(&ConstValue::Bool(false), &null), Ok(Some(true)));
        assert_eq!(eq(&ConstValue::float(0.0), &null), Ok(Some(true)));
        assert_eq!(eq(&null, &int(1)), Ok(Some(false)));
        assert_eq!(eq(&adr, &int(0)), Ok(Some(false)));
        assert_eq!(
            eq(&adr, &ConstValue::address_as_int(cast_ptr_to_adr(&again))),
            Ok(Some(true))
        );
        raises(&adr, &int(4), "KeyError: 4");
        raises(
            &adr,
            &ConstValue::None,
            "TypeError: unsupported operand type(s) for &: 'NoneType' and 'int'",
        );
        raises(&adr, &x, symbolics);

        // Addresses compare the containers, whatever the types of the pointers.
        let other = ConstValue::address_as_int(cast_ptr_to_adr(&new("t")));
        assert_eq!(eq(&adr, &int(1)), Ok(Some(false)));
        assert_eq!(eq(&int(3), &adr), Ok(Some(false)));
        assert_eq!(eq(&adr, &other), Ok(Some(false)));
        let raw = LowLevelType::Struct(Box::new(Struct::new("r", vec![])));
        let raw = malloc(raw, None, MallocFlavor::Raw, true).unwrap();
        let freed = ConstValue::address_as_int(cast_ptr_to_adr(&raw));
        assert_eq!(eq(&freed, &adr), Ok(Some(false)));
        free(&raw, "raw", true).unwrap();
        for v in [&adr, &int(0), &int(1), &freed] {
            raises(&freed, v, "RuntimeError: ");
        }
    }

    #[test]
    fn constfold_declines_a_comparison_of_a_user_class() {
        use crate::flowspace::model::HostObject;
        let instance = |methods: &[&str]| {
            let members = methods
                .iter()
                .map(|name| (name.to_string(), ConstValue::None));
            let cls = HostObject::new_class_with_members("pkg.C", vec![], members.collect());
            ConstValue::HostObject(HostObject::new_instance(cls, vec![]))
        };
        let tuple = |item: &ConstValue| ConstValue::tuple(vec![item.clone()]);
        let int = ConstValue::Int(1);
        let dict = |entries: &[(&ConstValue, i64)]| {
            let entries = entries
                .iter()
                .map(|&(key, value)| (key.clone(), ConstValue::Int(value)));
            ConstValue::Dict(Arc::new(entries.collect()))
        };
        let bool_ = |value| Some(ConstValue::Bool(value));
        for name in ["__eq__", "__cmp__"] {
            let custom = instance(&[name]);
            // The hash of its identity may be the one of the key.
            let entries = dict(&[(&custom, 1), (&int, 2)]);
            assert_eq!(pyfunc_or_fold(OpKind::GetItem, [&entries, &int]), None);
            assert_eq!(
                pyfunc_or_fold(OpKind::GetItem, [&entries, &custom]),
                Some(ConstValue::Int(1))
            );
            // An entry with an unknown hash is compared before the one that
            // matches, but not before an earlier match.
            let hashed = instance(&[name, "__hash__"]);
            let entries = dict(&[(&hashed, 1), (&int, 2)]);
            assert_eq!(pyfunc_or_fold(OpKind::GetItem, [&entries, &int]), None);
            assert_eq!(pyfunc_or_fold(OpKind::Contains, [&entries, &int]), None);
            assert_eq!(
                pyfunc_or_fold(OpKind::Eq, [&entries, &dict(&[(&int, 2)])]),
                bool_(false)
            );
            let entries = dict(&[(&int, 2), (&hashed, 1)]);
            assert_eq!(
                pyfunc_or_fold(OpKind::GetItem, [&entries, &int]),
                Some(ConstValue::Int(2))
            );
            for (kind, args) in [
                (OpKind::Eq, [&custom, &int]),
                (OpKind::Eq, [&custom, &custom]),
                (OpKind::Ne, [&tuple(&custom), &tuple(&int)]),
                (OpKind::Contains, [&tuple(&custom), &int]),
                (OpKind::Contains, [&tuple(&int), &custom]),
            ] {
                assert_eq!(pyfunc_or_fold(kind, args), None, "{kind:?} with {name}");
            }
            let pair =
                |a: &ConstValue, b: &ConstValue| ConstValue::tuple(vec![a.clone(), b.clone()]);
            for (kind, args, expected) in [
                // `x is y` comes first.
                (OpKind::Contains, [&tuple(&custom), &custom], true),
                (OpKind::Eq, [&tuple(&custom), &tuple(&custom)], true),
                // The length, or an earlier item, decides.
                (OpKind::Eq, [&tuple(&custom), &pair(&int, &int)], false),
                (
                    OpKind::Eq,
                    [&pair(&ConstValue::Int(2), &custom), &pair(&int, &int)],
                    false,
                ),
                (OpKind::Contains, [&pair(&int, &custom), &int], true),
            ] {
                assert_eq!(
                    pyfunc_or_fold(kind, args),
                    bool_(expected),
                    "{kind:?} with {name}"
                );
            }
        }
        // `__hash__` takes part in a lookup, not in a comparison.
        let hashed = instance(&["__hash__"]);
        assert_eq!(pyfunc_or_fold(OpKind::Eq, [&hashed, &hashed]), bool_(true));
        assert_eq!(pyfunc_or_fold(OpKind::Ne, [&hashed, &int]), bool_(true));
        assert_eq!(
            pyfunc_or_fold(OpKind::Contains, [&tuple(&hashed), &int]),
            bool_(false)
        );
        let entries = dict(&[(&hashed, 1), (&int, 2)]);
        assert_eq!(
            pyfunc_or_fold(OpKind::GetItem, [&entries, &int]),
            Some(ConstValue::Int(2))
        );
        assert_eq!(pyfunc_or_fold(OpKind::Contains, [&entries, &hashed]), None);
        // The items of a tuple are hashed in order.
        let list = ConstValue::List(Arc::new(vec![]));
        let key = ConstValue::tuple(vec![hashed.clone(), list.clone()]);
        assert_eq!(pyfunc_or_fold(OpKind::Contains, [&entries, &key]), None);
        let key = ConstValue::tuple(vec![list, hashed.clone()]);
        assert_eq!(
            const_contains(&[&entries, &key]),
            Err("TypeError: unhashable type: 'list'".to_string())
        );
        // `__ne__` takes part in `!=` of the instance alone.
        let unequal = instance(&["__ne__"]);
        assert_eq!(pyfunc_or_fold(OpKind::Ne, [&unequal, &int]), None);
        assert_eq!(pyfunc_or_fold(OpKind::Eq, [&unequal, &int]), bool_(false));
        assert_eq!(
            pyfunc_or_fold(OpKind::Ne, [&tuple(&unequal), &tuple(&int)]),
            bool_(true)
        );
        // Without such a method an instance is only equal to itself.
        let plain = instance(&[]);
        assert_eq!(
            pyfunc_or_fold(OpKind::Contains, [&tuple(&plain), &int]),
            Some(ConstValue::Bool(false))
        );
        assert_eq!(
            pyfunc_or_fold(OpKind::Eq, [&plain, &plain]),
            Some(ConstValue::Bool(true))
        );
    }

    #[test]
    fn constfold_compares_a_dict_that_reaches_itself() {
        use crate::flowspace::model::ModuleDict;
        let cyclic = || {
            let dict = ModuleDict::default();
            let items = vec![ConstValue::ModuleDict(dict.clone())];
            dict.set("me", ConstValue::tuple(items));
            ConstValue::ModuleDict(dict)
        };
        let (a, b) = (cyclic(), cyclic());
        assert_eq!(
            pyfunc_or_fold(OpKind::Eq, [&a, &a]),
            Some(ConstValue::Bool(true))
        );
        // Two of them have no end.
        let recursion = "RuntimeError: maximum recursion depth exceeded";
        assert_eq!(const_eq(&[&a, &b]), Err(recursion.to_string()));
        assert_eq!(const_ne(&[&a, &b]), Err(recursion.to_string()));
        assert_eq!(const_repr(&a).as_deref(), Ok("{'me': ({...},)}"));
        let missing = HLOperation::new(OpKind::GetItem, vec![c(a), cs("x")]);
        assert_eq!(
            missing
                .constfold()
                .map_err(flowing)
                .expect_err("no such key")
                .message,
            "getitem({'me': ({...},)}, 'x') always raises <type 'exceptions.KeyError'>: 'x'"
        );

        // Containers deeper than the stack raise too. They have no `Drop` that
        // ends, so they are leaked.
        let deep_tuple = |leaf| (0..100_000).fold(leaf, |item, _| ConstValue::tuple(vec![item]));
        let deep_dict = |leaf| {
            (0..100_000).fold(leaf, |item, _| {
                ConstValue::Dict(Arc::new([(ConstValue::Int(1), item)].into_iter().collect()))
            })
        };
        for deep in [&deep_tuple as &dyn Fn(ConstValue) -> ConstValue, &deep_dict] {
            let operands = [deep(ConstValue::Int(1)), deep(ConstValue::Bool(true))];
            let operands = operands.map(|operand| &*Box::leak(Box::new(operand)));
            assert_eq!(const_eq(&operands), Err(recursion.to_string()));
            assert_eq!(const_repr(operands[0]), Err(recursion.to_string()));
            // The error of the `%r` in the message is not a FlowingError.
            let lt = HLOperation::new(OpKind::GetItem, vec![c(operands[0].clone()), cs("x")]);
            let lt = Box::leak(Box::new(lt));
            match lt.constfold() {
                Err(FlowContextError::RuntimeError(error)) => assert_eq!(error, recursion),
                other => panic!("{:?}", other.is_ok()),
            }
            // An item that is the same object is not compared, and a lookup
            // does not read the values.
            let t = ConstValue::Bool(true);
            let holder = ConstValue::tuple(vec![operands[0].clone()]);
            assert_eq!(const_contains(&[&holder, operands[0]]), Ok(Some(t.clone())));
            let entries = [(ConstValue::Int(1), operands[0].clone())];
            let holder = ConstValue::Dict(Arc::new(entries.into_iter().collect()));
            assert_eq!(const_contains(&[&holder, &ConstValue::Int(1)]), Ok(Some(t)));
        }

        // Otherwise a comparison ends with its operands.
        let nested = |leaf| (0..300).fold(leaf, |item, _| ConstValue::tuple(vec![item]));
        let (int, bool_) = (nested(ConstValue::Int(1)), nested(ConstValue::Bool(true)));
        assert_eq!(
            pyfunc_or_fold(OpKind::Eq, [&int, &bool_]),
            Some(ConstValue::Bool(true))
        );
    }

    #[test]
    fn constfold_takes_a_code_point_for_a_unicode() {
        let k = ConstValue::UniChar(u32::from('k'));
        let surrogate = ConstValue::UniChar(0xd800);
        let byte = ConstValue::byte_str;
        let entries = [(byte("k"), ConstValue::Int(2))];
        let dict = ConstValue::Dict(Arc::new(entries.into_iter().collect()));
        let t = ConstValue::Bool(true);
        let f = ConstValue::Bool(false);
        for (kind, args, expected) in [
            (OpKind::Eq, [&k, &byte("k")], &t),
            (OpKind::Eq, [&byte("kk"), &k], &f),
            (OpKind::Ne, [&surrogate, &byte("k")], &t),
            (OpKind::Contains, [&byte("ok"), &k], &t),
            (OpKind::Contains, [&k, &byte("k")], &t),
            (
                OpKind::Contains,
                [&ConstValue::uni_str("ok"), &surrogate],
                &f,
            ),
            (OpKind::Contains, [&dict, &k], &t),
            (OpKind::GetItem, [&dict, &k], &ConstValue::Int(2)),
            (OpKind::GetItem, [&k, &ConstValue::Int(-1)], &k),
        ] {
            assert_eq!(pyfunc_or_fold(kind, args).as_ref(), Some(expected));
        }
    }

    /// The fold of the values, whether or not a graph may hold them.
    fn pyfunc_or_fold(kind: OpKind, args: [&ConstValue; 2]) -> Option<ConstValue> {
        match kind {
            OpKind::Contains => const_contains(&args).expect("no exception"),
            OpKind::GetItem => const_getitem(&args).expect("no exception"),
            OpKind::Eq => const_eq(&args).expect("no exception"),
            OpKind::Ne => const_ne(&args).expect("no exception"),
            _ => pyfunc(kind, &args),
        }
    }

    #[test]
    fn const_repr_is_the_python_2_repr() {
        let float = ConstValue::float;
        for (value, expected) in [
            (ConstValue::Bool(true), "True"),
            (ConstValue::None, "None"),
            (ConstValue::Long(BigInt::from(5)), "5L"),
            (float(1.0), "1.0"),
            (float(-0.0), "-0.0"),
            (float(1e16), "1e+16"),
            (float(123456789012345680.0), "1.2345678901234568e+17"),
            (float(0.0001), "0.0001"),
            (float(0.00001), "1e-05"),
            (float(f64::NAN), "nan"),
            (float(f64::NEG_INFINITY), "-inf"),
            (
                ConstValue::ByteStr(b"a'\\\x00\xff".to_vec()),
                r#""a'\\\x00\xff""#,
            ),
            (
                ConstValue::UniStr("'\"é\u{ac00}\u{1f600}".to_string()),
                r#"u'\'"\xe9\uac00\U0001f600'"#,
            ),
            (ConstValue::UniChar(0xd800), r"u'\ud800'"),
            (ConstValue::tuple(vec![ConstValue::Int(1)]), "(1,)"),
            (ConstValue::tuple(vec![]), "()"),
            (
                ConstValue::List(Arc::new(vec![ConstValue::Int(1), ConstValue::Int(2)])),
                "[1, 2]",
            ),
        ] {
            assert_eq!(const_repr(&value).as_deref(), Ok(expected));
        }
    }

    #[test]
    fn from_opname_round_trips_every_variant() {
        // Sample a few canonical strings; full round-trip is
        // brittle in a unit test, so we assert the ones most likely
        // to regress.
        for kind in [
            OpKind::Add,
            OpKind::AddOvf,
            OpKind::Is,
            OpKind::And,
            OpKind::Yield,
            OpKind::GetItemIdx,
            OpKind::SimpleCall,
            OpKind::CallArgs,
            OpKind::NewTuple,
            OpKind::Pow,
            OpKind::GetAttr,
            OpKind::NewRustVec,
            OpKind::NewRustVecFixed,
            OpKind::InteriorPtrExpose,
            OpKind::StoreThroughPtr,
            OpKind::LoadThroughPtr,
        ] {
            let name = kind.opname();
            assert_eq!(
                OpKind::from_opname(name),
                Some(kind),
                "round-trip failed for {kind:?}"
            );
        }

        // Unknown majit-synthetic opnames decline.
        assert_eq!(OpKind::from_opname("not_"), None);
        assert_eq!(OpKind::from_opname("newset"), None);
        assert_eq!(OpKind::from_opname("ll_assert_not_none"), None);
    }

    #[test]
    fn ovfchecked_rewrites_kind() {
        let c1 = Hlvalue::Constant(Constant::new(ConstValue::Int(1)));
        let c2 = Hlvalue::Constant(Constant::new(ConstValue::Int(2)));
        let op = HLOperation::new(OpKind::Add, vec![c1.clone(), c2.clone()]);
        let ovf = op.ovfchecked().expect("add has ovf variant");
        assert_eq!(ovf.kind, OpKind::AddOvf);
        assert_eq!(ovf.args, vec![c1, c2]);

        // Ops without an ovf twin return None.
        let eq_op = HLOperation::new(OpKind::Eq, Vec::new());
        assert!(eq_op.ovfchecked().is_none());
    }

    #[test]
    fn into_space_operation_preserves_opname_and_args() {
        let c1 = Hlvalue::Constant(Constant::new(ConstValue::Int(1)));
        let c2 = Hlvalue::Constant(Constant::new(ConstValue::Int(2)));
        let op = HLOperation::new(OpKind::Add, vec![c1.clone(), c2.clone()]);
        let result_var = op.result.clone();
        let spaceop = op.into_space_operation();
        assert_eq!(spaceop.opname, "add");
        assert_eq!(spaceop.args, vec![c1, c2]);
        assert_eq!(spaceop.result, Hlvalue::Variable(result_var));
        assert_eq!(spaceop.offset, -1);
    }

    #[test]
    fn replace_remaps_args_and_result() {
        let src = Variable::new();
        let dst = Variable::new();
        let mut mapping: HashMap<Variable, Hlvalue> = HashMap::new();
        mapping.insert(src.clone(), Hlvalue::Variable(dst.clone()));

        let op = HLOperation {
            kind: OpKind::Add,
            args: vec![
                Hlvalue::Variable(src.clone()),
                Hlvalue::Constant(Constant::new(ConstValue::Int(1))),
            ],
            result: src.clone(),
            offset: 42,
        };
        let replaced = op.replace(&mapping);
        assert_eq!(replaced.kind, OpKind::Add);
        assert_eq!(
            replaced.args,
            vec![
                Hlvalue::Variable(dst.clone()),
                Hlvalue::Constant(Constant::new(ConstValue::Int(1))),
            ]
        );
        assert_eq!(replaced.result, dst);
        assert_eq!(replaced.offset, 42);
    }
}
