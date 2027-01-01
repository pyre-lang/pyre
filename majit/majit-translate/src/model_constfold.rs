//! `crate::model` (codewriter graph) port of RPython
//! `rpython/translator/backendopt/constfold.py`.
//!
//! The flowspace-model port of the same algorithm lives in
//! [`crate::translator::backendopt::constfold`] and runs on rtyped graphs.
//! The MIR front needs the folding on its own graphs before annotation: a
//! constant arm can hold operations the annotator has no lowering for.
//!
//! Five differences follow from the representation:
//!
//! - A constant operand is a Variable here that a `Const*` operation of the
//!   same block defines.  A folded operation becomes such an operation if
//!   another one reads its result.  A link gets the `Constant` itself.
//! - A null has its type from the operation or the inputarg that it comes from.
//!   No constant replaces that one, and only the value is known: a test of it is
//!   folded, and it is passed on as the Variable that it is.
//! - The operations are the high-level ones.  [`fold_op`] evaluates the `llop`
//!   that the rtyper makes of one for operands of these types.  It leaves out
//!   `ptr_eq(x, x)` and `int_eq(x, x)`: `eq` does not say here that `x` is not
//!   a float.
//! - The front's graphs may read a variable below its block without passing it
//!   on a link.  Rewiring needs every block to read its own inputargs, so
//!   [`ssa_to_ssi`] runs before the first block or link is folded.
//! - `join_blocks` is not run between the rounds: the passes behind this one
//!   expect the block that the front ends at each call.

use rustc_hash::{FxHashMap, FxHashSet};
use std::rc::Rc;
use std::sync::Arc;

use crate::codewriter::call::array_of_lltype_identity_for;
use crate::flowspace::model::{ConstValue, Constant, Variable};
use crate::inline::op_variable_refs;
use crate::model::{
    Block, BlockId, ExitCase, ExitSwitch, FunctionGraph, Link, LinkArg, OpKind, PrebuiltConst,
    PrebuiltGlobalKey, SpaceOperation, ValueType, cast_instance_root, identity_operand,
    overflowerror_exitcase,
};
use crate::model_ssa::{is_ssi, iterblocks_of_all_entries, iterlinks_of_all_entries, ssa_to_ssi};
use crate::rlib::rarithmetic::rint_new;
use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
use crate::translator::rtyper::lltypesystem::opimpl::get_op_impl;

/// The Variables that are a `Constant` to upstream, with their values.
type KnownConstants = FxHashMap<Variable, Known>;

/// What such a `Constant` holds.
#[derive(Clone, Debug, PartialEq)]
enum Known {
    /// A number, which a link can pass and a switch can be decided by, or
    /// `None`, the value of a null of any type.
    Value(ConstValue),
    /// The value of a module constant (`FlowContext.find_global`).
    Prebuilt(PrebuiltGlobalKey, Arc<PrebuiltConst>),
}

impl Known {
    fn value(self) -> Option<ConstValue> {
        match self {
            Known::Value(value) => Some(value),
            Known::Prebuilt(..) => None,
        }
    }

    fn is_null(&self) -> bool {
        matches!(self, Known::Value(value) if is_null(value))
    }
}

/// The constants an operation or a switch can be decided by: a null, and those
/// that [`constant_op`] defines.  It has no operation for one of another integer
/// type, which would become a word in the block it is defined in.
fn foldable(c: &Constant) -> Option<ConstValue> {
    foldable_for(c, crate::layout::target_signed_size())
}

/// `lltype.SignedLongLong is lltype.Signed` when `Signed` has 8 bytes.
fn foldable_for(c: &Constant, signed_size: usize) -> Option<ConstValue> {
    if is_null(&c.value) {
        return Some(ConstValue::None);
    }
    let defined = defined_type(&c.value)?;
    let is_defined = c.concretetype.as_ref().is_none_or(|concretetype| {
        array_of_lltype_identity_for(concretetype, signed_size) == defined
    });
    is_defined.then(|| c.value.clone())
}

fn is_null(value: &ConstValue) -> bool {
    match value {
        ConstValue::None => true,
        ConstValue::LLPtr(ptr) => !ptr.nonzero(),
        _ => false,
    }
}

/// `lltype.nullptr(T)` or `None`, with no operand.
fn defines_null(kind: &OpKind) -> bool {
    match kind {
        OpKind::ConstRefNull | OpKind::ConstNone => true,
        OpKind::Call { target, args, .. } => {
            matches!(
                target.path_segments().as_deref(),
                Some([
                    "core" | "std",
                    "ptr",
                    "null" | "null_mut" | "null_raw" | "null_fn"
                ])
            ) && args.iter().all(|arg| matches!(arg, LinkArg::Const(_)))
        }
        _ => false,
    }
}

/// The type that the rtyper's adapter reads from the operation of
/// [`constant_op`].
fn defined_type(value: &ConstValue) -> Option<LowLevelType> {
    match value {
        ConstValue::Bool(_) => Some(LowLevelType::Bool),
        ConstValue::Int(_) => Some(LowLevelType::Signed),
        ConstValue::UInt(_) => Some(LowLevelType::Unsigned),
        _ => None,
    }
}

/// `v.concretetype`, or None if it is not known.  A Signed cell can still be a
/// Bool or an Unsigned that no `ValueType` named, so a Signed says nothing: the
/// operation has the type then.
fn lowleveltype(v: &Variable) -> Option<LowLevelType> {
    v.concretetype()
        .filter(|concretetype| *concretetype != LowLevelType::Signed)
}

/// How the case of a switch on a variable of type `concretetype` is held.
fn foldable_type(concretetype: &LowLevelType) -> Option<ValueType> {
    match concretetype {
        LowLevelType::Bool => Some(ValueType::Bool),
        LowLevelType::Signed | LowLevelType::SignedLongLong => Some(ValueType::Int),
        LowLevelType::Unsigned | LowLevelType::UnsignedLongLong => Some(ValueType::Unsigned),
        LowLevelType::Number(n) if n._type.bits <= 64 => Some(match n._type.sign {
            true => ValueType::Int,
            false => ValueType::Unsigned,
        }),
        _ => None,
    }
}

/// The operation that defines a constant operand other than a null.
fn constant_op(constant: &Known) -> OpKind {
    let value = match constant {
        Known::Value(value) => value,
        Known::Prebuilt(key, value) => {
            return OpKind::ConstPrebuilt {
                key: key.clone(),
                value: value.clone(),
            };
        }
    };
    match value {
        ConstValue::Bool(flag) => OpKind::ConstBool(*flag),
        ConstValue::Int(n) => OpKind::ConstInt(*n),
        ConstValue::UInt(n) => OpKind::ConstUInt(*n),
        _ => unreachable!("not a foldable constant: {value:?}"),
    }
}

/// `Constant(value, v.concretetype)`, or None for a null and if that type has no
/// such value.
/// Where [`lowleveltype`] does not know the type of `v`, it is
/// [`defined_type`].  A link passes the Variable of a prebuilt constant.
fn constant_arg(v: &Variable, constant: &Known) -> Option<LinkArg> {
    let Known::Value(value) = constant else {
        return None;
    };
    if is_null(value) {
        return None;
    }
    let concretetype = lowleveltype(v).or_else(|| defined_type(value))?;
    let value = match &concretetype {
        LowLevelType::Number(n) => rint_new(n._type, value.python_int_eq_key()?).ok()?,
        _ => value.clone(),
    };
    concretetype
        .contains_value(&value)
        .then(|| LinkArg::from(Constant::with_concretetype(value, concretetype)))
}

/// The constant that `arg` is, if it is one.
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn constant_of(arg: &LinkArg, known: &KnownConstants) -> Option<Known> {
    match arg {
        LinkArg::Const(c) => foldable(c).map(Known::Value),
        LinkArg::Value(v) => known.get(v).cloned(),
    }
}

/// `op(RESTYPE, *args)`
fn llop(opname: &str, args: &[ConstValue]) -> Option<ConstValue> {
    get_op_impl(opname)?(args)
}

/// The low-level operation of `UnaryOp { op, .. }` on this operand.
fn fold_unary(op: &str, operand: ConstValue) -> Option<ConstValue> {
    let unsigned = matches!(operand, ConstValue::UInt(_));
    match op {
        "bool" | "ptr_nonzero" if is_null(&operand) => Some(ConstValue::Bool(false)),
        "ptr_iszero" if is_null(&operand) => Some(ConstValue::Bool(true)),
        _ if is_null(&operand) => None,
        "bool" => match operand {
            ConstValue::Bool(_) => Some(operand),
            _ if unsigned => llop("uint_is_true", &[operand]),
            _ => llop("int_is_true", &[operand]),
        },
        // `IntegerRepr.rtype_neg`: `0 - x` for an unsigned x.
        "neg" if unsigned => llop("uint_sub", &[ConstValue::UInt(0), operand]),
        "neg" => llop("int_neg", &[operand]),
        "invert" if unsigned => llop("uint_invert", &[operand]),
        "invert" => llop("int_invert", &[operand]),
        "cast_int_to_uint" | "cast_uint_to_int" => llop(op, &[operand]),
        _ => None,
    }
}

/// The low-level operation of `BinOp { op, .. }` on these operands, which are
/// converted as `rint.py` converts them.
fn fold_binary(op: &str, lhs: ConstValue, rhs: ConstValue) -> Option<ConstValue> {
    // `rtype_is_None`.  `eq` compares the values of two strings or lists.
    if is_null(&lhs) || is_null(&rhs) {
        return (op == "is_" && is_null(&lhs) && is_null(&rhs)).then_some(ConstValue::Bool(true));
    }
    let name = match op {
        "eq" | "ne" | "lt" | "le" | "gt" | "ge" => op,
        // `canonical_binop_label` spells a MIR operation `bit*`; the front's
        // own expansions use the bare name.
        "and" | "bitand" => "and",
        "or" | "bitor" => "or",
        "xor" | "bitxor" => "xor",
        "add" | "sub" | "mul" | "lshift" | "rshift" => op,
        // The front spells the machine operations with these names; the `llop`
        // truncates as they do.
        "floordiv" | "mod" => op,
        _ => return None,
    };
    let is_shift = matches!(name, "lshift" | "rshift");
    let is_unsigned = |value: &ConstValue| matches!(value, ConstValue::UInt(_));
    let unsigned = is_unsigned(&lhs) || (!is_shift && is_unsigned(&rhs));
    if unsigned && matches!(name, "eq" | "ne" | "lt" | "le" | "gt" | "ge") {
        // `_rtype_compare_template` compares a signed operand with an unsigned
        // one only if it is known to be nonnegative.
        let negative = |value: &ConstValue| matches!(value, ConstValue::Int(n) if *n < 0);
        if negative(&lhs) || negative(&rhs) {
            return None;
        }
    }
    let on_bools = matches!((&lhs, &rhs), (ConstValue::Bool(_), ConstValue::Bool(_)));
    let convert = |value: ConstValue, unsigned: bool| match (value, unsigned) {
        (value @ ConstValue::Bool(_), true) => llop("cast_bool_to_uint", &[value]),
        (value @ ConstValue::Bool(_), false) => llop("cast_bool_to_int", &[value]),
        (value @ ConstValue::Int(_), true) => llop("cast_int_to_uint", &[value]),
        (value @ ConstValue::UInt(_), false) => llop("cast_uint_to_int", &[value]),
        (value, _) => Some(value),
    };
    // `_rtype_template`: the count of a shift is a Signed.
    let args = [
        convert(lhs, unsigned)?,
        convert(rhs, unsigned && !is_shift)?,
    ];
    let prefix = if unsigned { "uint" } else { "int" };
    let result = llop(&format!("{prefix}_{name}"), &args)?;
    if on_bools && matches!(name, "and" | "or" | "xor") {
        return llop("int_is_true", &[result]);
    }
    Some(result)
}

/// `GetAttr.constfold` on a value of builtin type, which `Constant.foldable`
/// accepts without a `_freeze_`: an enum value stands for the number or the
/// `None` that a module constant is there.
fn fold_getattr(value: &PrebuiltConst, name: &str) -> Option<ConstValue> {
    let PrebuiltConst::Variant { tag, fields, .. } = value else {
        return None;
    };
    if name == "__discriminant" {
        return Some(ConstValue::Int(*tag));
    }
    match &fields.iter().find(|(field, _)| field == name)?.1 {
        PrebuiltConst::Bool(flag) => Some(ConstValue::Bool(*flag)),
        PrebuiltConst::Int(n) => Some(ConstValue::Int(*n)),
        PrebuiltConst::UInt(n) => Some(ConstValue::UInt(*n)),
        _ => None,
    }
}

/// `cast_pointer` of a constant to `root`, the class of its enum or its variant.
fn is_instance_of(value: &PrebuiltConst, root: &str) -> bool {
    let PrebuiltConst::Variant {
        enum_root, variant, ..
    } = value
    else {
        return false;
    };
    root.strip_prefix(enum_root.as_str())
        .is_some_and(|class| class.is_empty() || class.strip_prefix("::") == Some(variant))
}

/// The evaluation step of `fold_op_list`: the result of `op` when every
/// operand is a constant.
fn fold_op(op: &SpaceOperation, constant_of: impl Fn(&Variable) -> Option<Known>) -> Option<Known> {
    if defines_null(&op.kind) {
        return Some(Known::Value(ConstValue::None));
    }
    // `same_as` and the casts of a pointer.
    if let Some(operand) = identity_operand(&op.kind) {
        let constant = constant_of(operand)?;
        let is_same_as = matches!(op.kind, OpKind::UnaryOp { .. });
        return match constant {
            _ if constant.is_null() => Some(constant),
            Known::Value(value) if is_same_as => enforce(op, value).map(Known::Value),
            Known::Value(_) => None,
            Known::Prebuilt(_, ref value) => {
                let casts = cast_instance_root(&op.kind)
                    .map_or(is_same_as, |root| is_instance_of(value, root));
                casts.then_some(constant)
            }
        };
    }
    let value_of = |v: &Variable| constant_of(v)?.value();
    let (result, result_ty) = match &op.kind {
        OpKind::ConstBool(flag) => return Some(Known::Value(ConstValue::Bool(*flag))),
        OpKind::ConstInt(n) => return Some(Known::Value(ConstValue::Int(*n))),
        OpKind::ConstUInt(n) => return Some(Known::Value(ConstValue::UInt(*n))),
        OpKind::ConstPrebuilt { key, value } => {
            return Some(Known::Prebuilt(key.clone(), value.clone()));
        }
        OpKind::FieldRead {
            base, field, ty, ..
        } if !field.taken_by_address => {
            let Known::Prebuilt(_, value) = constant_of(base)? else {
                return None;
            };
            (fold_getattr(&value, &field.name)?, ty)
        }
        OpKind::UnaryOp {
            op: opname,
            operand,
            result_ty,
        } => (fold_unary(opname, value_of(operand)?)?, result_ty),
        OpKind::BinOp {
            op: opname,
            lhs,
            rhs,
            result_ty,
        } => (
            fold_binary(opname, value_of(lhs)?, value_of(rhs)?)?,
            result_ty,
        ),
        _ => return None,
    };
    let typed = match result_ty {
        ValueType::Bool => matches!(result, ConstValue::Bool(_)),
        // The front has no `Bool` result for a MIR comparison: it types the
        // destination `Int`.
        ValueType::Int => matches!(result, ConstValue::Int(_) | ConstValue::Bool(_)),
        ValueType::Unsigned => matches!(result, ConstValue::UInt(_)),
        _ => false,
    };
    typed.then(|| enforce(op, result))?.map(Known::Value)
}

/// `op(RESTYPE, *args)` ends with `lltype.enforce(RESTYPE, value)`: no fold for
/// an operation whose result has another type, as far as [`lowleveltype`] knows
/// it.
fn enforce(op: &SpaceOperation, value: ConstValue) -> Option<ConstValue> {
    match op.result.as_ref().and_then(lowleveltype) {
        Some(concretetype) => foldable(&Constant::with_concretetype(value, concretetype)),
        None => Some(value),
    }
}

/// What `fold_ovf_op` says about an operation on constants.
enum FoldedOvf {
    Result(ConstValue),
    AlwaysOverflows,
}

/// `fold_ovf_op`, or None if `op` is not an `_ovf` operation on constants.
fn fold_ovf_op(
    op: &SpaceOperation,
    constant_of: impl Fn(&Variable) -> Option<Known>,
) -> Option<FoldedOvf> {
    let value_of = |v: &Variable| constant_of(v)?.value();
    let OpKind::BinOp {
        op: opname,
        lhs,
        rhs,
        ..
    } = &op.kind
    else {
        return None;
    };
    let ovfcheck = match opname.as_str() {
        "add_ovf" => i64::checked_add,
        "sub_ovf" => i64::checked_sub,
        "mul_ovf" => i64::checked_mul,
        _ => return None,
    };
    let (ConstValue::Int(a), ConstValue::Int(b)) = (value_of(lhs)?, value_of(rhs)?) else {
        return None;
    };
    Some(match ovfcheck(a, b) {
        Some(n) => FoldedOvf::Result(enforce(op, ConstValue::Int(n))?),
        None => FoldedOvf::AlwaysOverflows,
    })
}

/// The exit that an `_ovf` operation with this outcome takes, if `block` has
/// the exits of one.  The exception is not raised then, so an exit that passes
/// on `last_exception` or `last_exc_value` is kept: taking it would leave a
/// link that reads an undefined Variable.
fn exit_for_ovf(block: &Block, folded: &FoldedOvf) -> Option<usize> {
    let [normal, overflow] = block.exits.as_slice() else {
        return None;
    };
    let is_exception = |v: &Variable| {
        [&overflow.last_exception, &overflow.last_exc_value]
            .into_iter()
            .flatten()
            .any(|extra| extra.as_variable() == Some(v))
    };
    match folded {
        FoldedOvf::Result(_) => normal.exitcase.is_none().then_some(0),
        FoldedOvf::AlwaysOverflows => {
            assert_eq!(overflow.exitcase, Some(overflowerror_exitcase()));
            let mut args = overflow.args.iter().filter_map(LinkArg::as_variable);
            (!args.any(is_exception)).then_some(1)
        }
    }
}

/// `vexit.concretetype`.  Where [`lowleveltype`] does not know it, the type is
/// that of the operation that defines `vexit`, or of what all links into
/// `block` pass for it.  None if it is not a type of a foldable constant.
fn exitswitch_type(
    graph: &FunctionGraph,
    entries: &[Vec<(BlockId, usize)>],
    block: BlockId,
    vexit: &Variable,
) -> Option<ValueType> {
    let mut found = None;
    let mut seen = FxHashSet::default();
    let mut pending = vec![(block, vexit.clone())];
    while let Some((block, v)) = pending.pop() {
        if !seen.insert((block, v.id())) {
            continue;
        }
        let body = graph.block(block);
        let defined = body
            .operations
            .iter()
            .find(|op| op.result.as_ref() == Some(&v));
        let concretetype = lowleveltype(&v);
        let ty = match defined.map(|op| &op.kind) {
            _ if concretetype.is_some() => foldable_type(&concretetype?)?,
            Some(OpKind::UnaryOp { op, .. }) if op == "bool" => ValueType::Bool,
            Some(OpKind::BinOp { op, .. })
                if matches!(op.as_str(), "eq" | "ne" | "lt" | "le" | "gt" | "ge" | "is_") =>
            {
                ValueType::Bool
            }
            Some(OpKind::ConstBool(_)) => ValueType::Bool,
            Some(OpKind::ConstInt(_)) => ValueType::Int,
            Some(OpKind::ConstUInt(_)) => ValueType::Unsigned,
            Some(
                OpKind::Input { ty, .. }
                | OpKind::FieldRead { ty, .. }
                | OpKind::ArrayRead { item_ty: ty, .. }
                | OpKind::InteriorFieldRead { item_ty: ty, .. }
                | OpKind::RawLoad { item_ty: ty, .. }
                | OpKind::BinOp { result_ty: ty, .. }
                | OpKind::UnaryOp { result_ty: ty, .. }
                | OpKind::Call { result_ty: ty, .. }
                | OpKind::IndirectCall { result_ty: ty, .. },
            ) => ty.clone(),
            Some(_) => return None,
            None => {
                let slot = body.inputargs.iter().position(|arg| *arg == v)?;
                if entries[block.0].is_empty() {
                    return None;
                }
                for &(source, exit) in &entries[block.0] {
                    match &graph.block(source).exits[exit].args[slot] {
                        LinkArg::Value(passed) => pending.push((source, passed.clone())),
                        LinkArg::Const(c) => {
                            let ty = match foldable(c)? {
                                ConstValue::Bool(_) => ValueType::Bool,
                                ConstValue::Int(_) => ValueType::Int,
                                ConstValue::UInt(_) => ValueType::Unsigned,
                                _ => return None,
                            };
                            if found.get_or_insert_with(|| ty.clone()) != &ty {
                                return None;
                            }
                        }
                    }
                }
                continue;
            }
        };
        if !matches!(ty, ValueType::Bool | ValueType::Int | ValueType::Unsigned)
            || found.get_or_insert_with(|| ty.clone()) != &ty
        {
            return None;
        }
    }
    found
}

/// `Constant(link.llexitcase, vexit.concretetype)` for an exit of a switch on a
/// variable of type `ty`.  A `SwitchInt` case has the signedness of the MIR
/// scalar, which is not that of `vexit` where a fieldless enum is a Signed.
/// Only a Bool is switched on with `ExitCase::Bool` (`set_branch`).
fn exitcase_constant(link: &Link, ty: Option<&ValueType>) -> Option<Known> {
    let case = match link.exitcase.as_ref()? {
        ExitCase::Bool(flag) => return Some(Known::Value(ConstValue::Bool(*flag))),
        ExitCase::Const(ConstValue::Bool(flag)) => i64::from(*flag),
        ExitCase::Const(ConstValue::Int(n)) => *n,
        ExitCase::Const(ConstValue::UInt(n)) => *n as i64,
        _ => return None,
    };
    let value = match ty? {
        ValueType::Bool => ConstValue::Bool(case != 0),
        ValueType::Int => ConstValue::Int(case),
        ValueType::Unsigned => ConstValue::UInt(case as u64),
        _ => return None,
    };
    Some(Known::Value(value))
}

/// `mkentrymap`: the reachable links into every block.
fn entry_links(graph: &FunctionGraph) -> Vec<Vec<(BlockId, usize)>> {
    let mut entries = vec![Vec::new(); graph.blocks.len()];
    for (source, exit) in iterlinks_of_all_entries(graph) {
        let target = graph.block(source).exits[exit].target;
        entries[target.0].push((source, exit));
    }
    entries
}

/// `constant_fold_block`, up to its exits: the operations of `block` that have
/// a constant result become that constant.  Adds their results to `constants`.
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn fold_block(
    graph: &mut FunctionGraph,
    known: &mut KnownConstants,
    block: BlockId,
    constants: &mut Vec<Variable>,
) {
    for op in &mut graph.block_mut(block).operations {
        if let Some(result) = &op.result
            && !known.contains_key(result)
            && let Some(value) = fold_op(op, |v| known.get(v).cloned())
        {
            if !value.is_null() {
                let constant = constant_op(&value);
                if op.kind != constant {
                    op.kind = constant;
                    constants.push(result.clone());
                }
            }
            known.insert(result.clone(), value);
        }
    }
}

/// The end of `constant_fold_block`: `[constants.get(v, v) for v in link.args]`
/// for the exits of `block`.  A constant that nothing reads then is not an
/// operand of the block, so its operation goes, but not the one of a null.  The
/// last operation of a block with exception exits stays until [`fold_exits`]
/// has taken them off: the one before it does not raise into them.
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn pass_constants(
    graph: &mut FunctionGraph,
    known: &KnownConstants,
    block: BlockId,
    constants: &[Variable],
) {
    if constants.is_empty() {
        return;
    }
    let block = graph.block_mut(block);
    for arg in block.exits.iter_mut().flat_map(|link| &mut link.args) {
        if let LinkArg::Value(v) = arg
            && constants.contains(v)
            && let Some(constant) = constant_arg(v, &known[v])
        {
            *arg = constant;
        }
    }
    let mut read: FxHashSet<Variable> = block
        .operations
        .iter()
        .flat_map(|op| op_variable_refs(&op.kind))
        .collect();
    let passed = block.exits.iter().flat_map(|link| &link.args);
    read.extend(passed.filter_map(LinkArg::as_variable).cloned());
    if let Some(ExitSwitch::Value(vexit)) = &block.exitswitch {
        read.insert(vexit.clone());
    }
    if matches!(block.exitswitch, Some(ExitSwitch::LastException))
        && let Some(raising) = block.operations.last()
    {
        read.extend(raising.result.clone());
    }
    block.operations.retain(|op| match &op.result {
        Some(result) => read.contains(result) || known.get(result).is_none_or(Known::is_null),
        None => true,
    });
}

/// `same_as [value]` at the beginning of `block`, whose inputarg `v` was
/// removed.
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn define_constant(
    graph: &mut FunctionGraph,
    known: &mut KnownConstants,
    block: BlockId,
    v: Variable,
    value: Known,
) {
    let kind = constant_op(&value);
    known.insert(v.clone(), value);
    let operations = &mut graph.block_mut(block).operations;
    // An inputarg may have an `OpKind::Input` for its type.
    match operations
        .iter_mut()
        .find(|op| op.result.as_ref() == Some(&v))
    {
        Some(input) => input.kind = kind,
        None => operations.insert(
            0,
            SpaceOperation {
                result: Some(v),
                kind,
            },
        ),
    }
}

/// The positions of `block`'s inputargs that are the same constant on all
/// `links`, with it.  `constant` is what a link passes there.
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn constant_inputargs(
    graph: &FunctionGraph,
    links: &[(BlockId, usize)],
    block: BlockId,
    constant: impl Fn(BlockId, &Link, usize) -> Option<Known>,
) -> Vec<(usize, Known)> {
    if block == graph.startblock || links.is_empty() {
        return Vec::new();
    }
    let same_constant = |slot: usize| {
        let mut constants = links
            .iter()
            .map(|&(source, exit)| constant(source, &graph.block(source).exits[exit], slot));
        let first = constants.next()??;
        constants
            .all(|other| other.as_ref() == Some(&first))
            .then_some((slot, first))
    };
    (0..graph.block(block).inputargs.len())
        .filter_map(same_constant)
        .collect()
}

/// Every constant of the graph, to a fixpoint, without writing them into it.
/// This also reads a graph that is not in SSI form.
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn known_constants(graph: &FunctionGraph) -> KnownConstants {
    let entries = entry_links(graph);
    let mut known = KnownConstants::default();
    loop {
        let before = known.len();
        for block in &graph.blocks {
            let passed = |source: BlockId, link: &Link, slot: usize| {
                let arg = &link.args[slot];
                constant_of(arg, &known).or_else(|| match &graph.block(source).exitswitch {
                    Some(ExitSwitch::Value(vexit)) if arg.as_variable() == Some(vexit) => {
                        let ty = exitswitch_type(graph, &entries, source, vexit);
                        let constant = constant_arg(vexit, &exitcase_constant(link, ty.as_ref())?)?;
                        constant_of(&constant, &known)
                    }
                    _ => None,
                })
            };
            let same = constant_inputargs(graph, &entries[block.id.0], block.id, passed);
            for (slot, value) in same {
                known.entry(block.inputargs[slot].clone()).or_insert(value);
            }
            for op in &block.operations {
                if let Some(result) = &op.result
                    && !known.contains_key(result)
                    && let Some(value) = fold_op(op, |v| known.get(v).cloned())
                {
                    known.insert(result.clone(), value);
                }
            }
        }
        if known.len() == before {
            return known;
        }
    }
}

/// What one round of [`constant_diffuse`] did.
struct Diffused {
    /// It diffused a constant, or an inputarg became known to be null.
    found: bool,
    /// The graph is changed.
    changed: bool,
}

/// `constant_diffuse`.
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn constant_diffuse(graph: &mut FunctionGraph, known: &mut KnownConstants) -> Diffused {
    let mut found = false;
    let mut changed = false;
    let blocks = iterblocks_of_all_entries(graph);
    // After `exitswitch vexit`, replace `vexit` with the corresponding
    // constant if it also appears on the outgoing links.
    let entries = entry_links(graph);
    for &source in &blocks {
        let block = graph.block(source);
        let Some(ExitSwitch::Value(vexit)) = &block.exitswitch else {
            continue;
        };
        let mut passed = block.exits.iter().flat_map(|link| &link.args);
        if !passed.any(|arg| arg.as_variable() == Some(vexit)) {
            continue;
        }
        let ty = exitswitch_type(graph, &entries, source, vexit);
        let block = graph.block_mut(source);
        let Some(ExitSwitch::Value(vexit)) = &block.exitswitch else {
            continue;
        };
        for link in &mut block.exits {
            let constant =
                exitcase_constant(link, ty.as_ref()).and_then(|value| constant_arg(vexit, &value));
            let Some(constant) = constant else {
                continue;
            };
            for arg in &mut link.args {
                if arg.as_variable() == Some(vexit) {
                    *arg = constant.clone();
                    found = true;
                    changed = true;
                }
            }
        }
    }
    // If the same constants appear at the same positions in all links into a
    // block remove them from the links, remove the corresponding inputargs and
    // define them at the beginning of the block.  An inputarg that is null on
    // all links stays, for its type.
    let mut folded = Vec::new();
    for block in blocks {
        if graph.block(block).exits.is_empty() {
            continue;
        }
        let links = &entries[block.0];
        let mut diffuse = constant_inputargs(graph, links, block, |_, link, slot| {
            constant_of(&link.args[slot], known)
        });
        diffuse.retain(|(slot, value)| {
            !value.is_null() || !known.contains_key(&graph.block(block).inputargs[*slot])
        });
        if diffuse.is_empty() {
            continue;
        }
        let mut constants = Vec::new();
        for (slot, value) in diffuse.into_iter().rev() {
            if value.is_null() {
                known.insert(graph.block(block).inputargs[slot].clone(), value);
                continue;
            }
            for &(source, exit) in links {
                graph.block_mut(source).exits[exit].args.remove(slot);
            }
            let v = graph.block_mut(block).inputargs.remove(slot);
            constants.push(v.clone());
            define_constant(graph, known, block, v, value);
        }
        fold_block(graph, known, block, &mut constants);
        pass_constants(graph, known, block, &constants);
        changed |= !constants.is_empty();
        folded.push((block, constants));
        found = true;
    }
    // The entry map still has the exits that a folded switch drops.
    for (block, mut constants) in folded {
        changed |= fold_exits(graph, known, block, &mut constants);
    }
    Diffused { found, changed }
}

/// The exit a switch on `value` takes, if any arm does.
fn exit_for_switch_constant(
    graph: &FunctionGraph,
    block: BlockId,
    constant: &Known,
) -> Option<usize> {
    // The matched exitcase spellings: an `If` branch carries
    // `ExitCase::Bool` (`set_branch`), a MIR `SwitchInt` carries
    // `ExitCase::Const(Int)` plus the `"default"` catch-all arm
    // (`front::mir` terminator lowering).
    let int_case = match constant {
        Known::Value(ConstValue::Bool(flag)) => i64::from(*flag),
        Known::Value(ConstValue::Int(n)) => *n,
        Known::Value(ConstValue::UInt(n)) => *n as i64,
        _ => return None,
    };
    let matches_case = |link: &Link| match &link.exitcase {
        Some(ExitCase::Bool(flag)) => i64::from(*flag) == int_case,
        Some(ExitCase::Const(ConstValue::Int(n))) => *n == int_case,
        Some(ExitCase::Const(ConstValue::UInt(n))) => *n as i64 == int_case,
        _ => false,
    };
    let is_default = |link: &Link| {
        matches!(
            &link.exitcase,
            Some(ExitCase::Const(ConstValue::UniStr(s))) if s == "default"
        )
    };
    // `constant_fold_block` collects *every* arm whose exitcase equals the
    // constant and asserts exactly one survivor
    // (`assert len(remaining_exits) == 1`), falling back to the `"default"`
    // catch-all only when none match: a constant matching two arms is a
    // malformed switch that checkgraph's exitcase uniqueness invariant
    // (`flowspace/model.py`, `checkgraph`:
    // `assert len(allexitcases) == len(block.exits)`) forbids.
    let exits = &graph.block(block).exits;
    let matching: Vec<usize> = (0..exits.len())
        .filter(|&exit| matches_case(&exits[exit]))
        .collect();
    match matching.as_slice() {
        [only] => Some(*only),
        [] => exits.iter().position(is_default),
        _ => panic!(
            "const-fold: constant switch matched {} arms (duplicate exitcase) in graph {:?}",
            matching.len(),
            graph.name
        ),
    }
}

/// `block.recloseblock(link)` with the link of an exit that is always taken.
fn close_with_exit(block: &mut Block, exit: usize) {
    let mut taken = block.exits.swap_remove(exit);
    taken.exitcase = None;
    taken.llexitcase = None;
    taken.last_exception = None;
    taken.last_exc_value = None;
    block.exits = vec![taken];
    block.exitswitch = None;
}

/// The exitswitch half of `constant_fold_block`: a block whose switch is a
/// constant keeps the exit it selects, as an unconditional link.  The
/// disconnected arms are left to
/// [`clear_unreachable_blocks`](crate::model::clear_unreachable_blocks).
/// Returns the number of folded switches.
pub fn fold_constant_exitswitch(graph: &mut FunctionGraph) -> usize {
    let known = known_constants(graph);
    let blocks = 0..graph.blocks.len();
    blocks
        .filter(|&block| fold_switch(graph, &known, BlockId(block)))
        .count()
}

#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn fold_switch(graph: &mut FunctionGraph, known: &KnownConstants, block: BlockId) -> bool {
    let Some(ExitSwitch::Value(vexit)) = &graph.block(block).exitswitch else {
        return false;
    };
    let chosen = known
        .get(vexit)
        .and_then(|value| exit_for_switch_constant(graph, block, value));
    if let Some(chosen) = chosen {
        close_with_exit(graph.block_mut(block), chosen);
    }
    chosen.is_some()
}

/// `fold_op_list` for an `_ovf` operation that ends `block`: the operation
/// goes, and so does the exit that is not taken.
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn fold_ovf_exit(
    graph: &mut FunctionGraph,
    known: &mut KnownConstants,
    block: BlockId,
    constants: &mut Vec<Variable>,
) -> bool {
    let block = graph.block_mut(block);
    if !matches!(block.exitswitch, Some(ExitSwitch::LastException)) {
        return false;
    }
    let Some(op) = block.operations.last() else {
        return false;
    };
    let Some(folded) = fold_ovf_op(op, |v| known.get(v).cloned()) else {
        return false;
    };
    let Some(exit) = exit_for_ovf(block, &folded) else {
        return false;
    };
    if let (FoldedOvf::Result(value), Some(result)) = (folded, op.result.clone()) {
        constants.push(result.clone());
        known.insert(result, Known::Value(value));
    }
    block.operations.pop();
    close_with_exit(block, exit);
    true
}

/// The normal exit of `block`, if its last operation is `folded`: that one
/// raises nothing then, and `RPythonTyper.specialize_block` keeps `exits[0]`
/// of such a block.
fn exit_for_folded(block: &Block) -> Option<usize> {
    let normal = block.exits.first()?;
    normal.exitcase.is_none().then_some(0)
}

/// An operation that ended `block` and could raise is folded.
fn fold_raising_exit(graph: &mut FunctionGraph, block: BlockId, constants: &[Variable]) -> bool {
    let block = graph.block_mut(block);
    let raising = block.operations.last().and_then(|op| op.result.as_ref());
    if !matches!(block.exitswitch, Some(ExitSwitch::LastException))
        || !raising.is_some_and(|result| constants.contains(result))
    {
        return false;
    }
    let exit = exit_for_folded(block);
    if let Some(exit) = exit {
        close_with_exit(block, exit);
    }
    exit.is_some()
}

/// The exits of `block` once its operations are folded.
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn fold_exits(
    graph: &mut FunctionGraph,
    known: &mut KnownConstants,
    block: BlockId,
    constants: &mut Vec<Variable>,
) -> bool {
    let folded = fold_switch(graph, known, block)
        || fold_raising_exit(graph, block, constants)
        || fold_ovf_exit(graph, known, block, constants);
    if folded {
        pass_constants(graph, known, block, constants);
    }
    folded
}

/// What `prepare_constant_fold_link` found out about one link.
enum FoldedLink {
    /// `rewire_link_for_known_exitswitch`: `link.target` does nothing but
    /// switch on a constant of the link, so the link goes to this target with
    /// these args.  The same for a lone operation on constants that has
    /// exception exits.
    Rewire(BlockId, Vec<LinkArg>),
    /// They decide the operations before this position.
    Split(usize, FxHashMap<Variable, LinkArg>),
}

/// `complete_constants`: `constants` maps some Variables of `link.target` to
/// Constants; its inputargs are what the link passes for them.
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn complete_constants(
    graph: &FunctionGraph,
    link: &Link,
    constants: &mut FxHashMap<Variable, LinkArg>,
) {
    let inputargs = &graph.block(link.target).inputargs;
    for (v1, v2) in link.args.iter().zip(inputargs) {
        let constant = constants.entry(v2.clone()).or_insert_with(|| v1.clone());
        // `assert constants[v2] is v1`
        assert!(match (&*constant, v1) {
            (LinkArg::Const(c1), LinkArg::Const(c2)) => Rc::ptr_eq(c1, c2),
            (v, v1) => v == v1,
        });
    }
}

/// `prepare_constant_fold_link`.
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn prepare_constant_fold_link(
    graph: &FunctionGraph,
    known: &KnownConstants,
    source: BlockId,
    exit: usize,
) -> Option<FoldedLink> {
    let link = &graph.block(source).exits[exit];
    let block = graph.block(link.target);
    let mut values = KnownConstants::default();
    for (slot, inputarg) in block.inputargs.iter().enumerate() {
        if let Some(value) = constant_of(&link.args[slot], known) {
            values.insert(inputarg.clone(), value);
        }
    }
    if values.is_empty() {
        return None;
    }

    let mut constants: FxHashMap<Variable, LinkArg> = FxHashMap::default();

    // `fold_op_list(block, constants, exit_early=True)`
    let mut operations = block.operations.as_slice();
    let mut raising = None;
    if matches!(block.exitswitch, Some(ExitSwitch::LastException))
        && let [before @ .., last] = operations
    {
        operations = before;
        raising = Some(last);
    }
    let mut folded_count = 0;
    let mut position = 0;
    // The nulls and the prebuilt constants that `block` defines.  A link passes
    // their Variables, and those are not in the scope of a link into `block`.
    let mut definitions = Vec::new();
    // The other nulls that have no operand on the link: where the scan was
    // before each of them.
    let mut casts: Vec<(usize, usize, &Variable)> = Vec::new();
    for op in operations {
        let Some(result) = &op.result else {
            break;
        };
        // The definition of a constant is an operand to upstream; passing over
        // it folds nothing.
        if defines_null(&op.kind) {
            values.insert(result.clone(), Known::Value(ConstValue::None));
            definitions.push(result);
            position += 1;
            continue;
        }
        if let Some(prebuilt @ Known::Prebuilt(..)) = known.get(result) {
            values.insert(result.clone(), prebuilt.clone());
            definitions.push(result);
            position += 1;
            continue;
        }
        // A null keeps its Variable: a `same_as` of what the link passes is
        // that operand, and a cast has none.
        if let Some(operand) = identity_operand(&op.kind)
            && values
                .get(operand)
                .or_else(|| known.get(operand))
                .is_some_and(Known::is_null)
        {
            let is_same_as = matches!(&op.kind, OpKind::UnaryOp { op, .. } if op == "same_as");
            let slot = block.inputargs.iter().position(|v| v == operand);
            let passed = constants
                .get(operand)
                .or_else(|| slot.map(|slot| &link.args[slot]))
                .filter(|_| is_same_as)
                .cloned();
            match passed {
                Some(arg) => {
                    constants.insert(result.clone(), arg);
                }
                None => casts.push((position, folded_count, result)),
            }
            folded_count += usize::from(!known.contains_key(result));
            values.insert(result.clone(), Known::Value(ConstValue::None));
            position += 1;
            continue;
        }
        let value = known.get(result).cloned().or_else(|| {
            let value_of = |v: &Variable| values.get(v).or_else(|| known.get(v)).cloned();
            fold_op(op, value_of)
        });
        let Some((value, constant)) =
            value.and_then(|value| constant_arg(result, &value).map(|constant| (value, constant)))
        else {
            break;
        };
        folded_count += usize::from(!known.contains_key(result));
        constants.insert(result.clone(), constant);
        values.insert(result.clone(), value);
        position += 1;
    }

    // The link has no operand for the result of a cast: the scan ends before a
    // cast that is read behind its end.
    let is_read_behind = |v: &Variable, position: usize| {
        block.operations[position..]
            .iter()
            .any(|op| op_variable_refs(&op.kind).contains(v))
            || matches!(&block.exitswitch, Some(ExitSwitch::Value(sw)) if sw == v)
            || block
                .exits
                .iter()
                .any(|link| link.args.iter().any(|arg| arg.as_variable() == Some(v)))
    };
    while let Some(&(before, count, _)) = casts
        .iter()
        .find(|(idx, _, v)| *idx < position && is_read_behind(v, position))
    {
        position = before;
        folded_count = count;
    }

    let passes_definition = |link: &Link| {
        let mut passed = link.args.iter().filter_map(LinkArg::as_variable);
        passed.any(|v| definitions.contains(&v))
    };
    if folded_count > 0 {
        // `rewire_links` does not split the block at its end.
        let is_split = position < block.operations.len() || block.exitswitch.is_some();
        return (is_split || !block.exits.iter().any(passes_definition))
            .then_some(FoldedLink::Split(position, constants));
    }
    // Nothing to fold: only the exits are left to try.
    if position < operations.len() {
        return None;
    }
    let exit = match (&block.exitswitch, raising) {
        (Some(ExitSwitch::Value(vexit)), _) => {
            exit_for_switch_constant(graph, block.id, values.get(vexit)?)?
        }
        (_, Some(op)) => {
            let value_of = |v: &Variable| values.get(v).or_else(|| known.get(v)).cloned();
            let (exit, value) = match fold_op(op, value_of) {
                Some(value) => (exit_for_folded(block)?, Some(value)),
                None => {
                    let folded = fold_ovf_op(op, value_of)?;
                    let exit = exit_for_ovf(block, &folded)?;
                    match folded {
                        FoldedOvf::Result(value) => (exit, Some(Known::Value(value))),
                        FoldedOvf::AlwaysOverflows => (exit, None),
                    }
                }
            };
            if let (Some(value), Some(result)) = (value, &op.result) {
                constants.insert(result.clone(), constant_arg(result, &value)?);
            }
            exit
        }
        _ => return None,
    };
    let next = &block.exits[exit];
    if passes_definition(next) {
        return None;
    }
    complete_constants(graph, link, &mut constants);
    Some(FoldedLink::Rewire(
        next.target,
        substitute(&next.args, &constants),
    ))
}

/// `[constants.get(v, v) for v in args]`
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn substitute(args: &[LinkArg], constants: &FxHashMap<Variable, LinkArg>) -> Vec<LinkArg> {
    args.iter()
        .map(|arg| match arg {
            LinkArg::Value(v) => constants.get(v).unwrap_or(arg).clone(),
            LinkArg::Const(_) => arg.clone(),
        })
        .collect()
}

/// A link into a block to be split: the position, the link, and its constants.
type Split = (usize, (BlockId, usize), FxHashMap<Variable, LinkArg>);

/// What one round of [`constant_fold_links`] did.
struct FoldedLinks {
    /// A link was sent past a switch or an `_ovf` operation.
    rewired: bool,
    /// `splitblocks` was not empty: an operation was folded.
    split: bool,
}

/// The link half of `constant_fold_graph`, one round: every link is handled
/// once, in the order of `list(graph.iterlinks())`.
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn constant_fold_links(graph: &mut FunctionGraph, known: &mut KnownConstants) -> FoldedLinks {
    let mut rewired = false;
    let mut split = false;
    let mut splitblocks: Vec<(BlockId, Vec<Split>)> = Vec::new();
    for (source, exit) in iterlinks_of_all_entries(graph) {
        match prepare_constant_fold_link(graph, known, source, exit) {
            None => {}
            Some(FoldedLink::Rewire(next, args)) => {
                let link = &mut graph.block_mut(source).exits[exit];
                link.target = next;
                link.args = args;
                rewired = true;
            }
            Some(FoldedLink::Split(position, constants)) => {
                let target = graph.block(source).exits[exit].target;
                let one = (position, (source, exit), constants);
                match splitblocks.iter_mut().find(|(block, _)| *block == target) {
                    Some((_, splits)) => splits.push(one),
                    None => splitblocks.push((target, vec![one])),
                }
                split = true;
            }
        }
    }
    rewire_links(graph, known, splitblocks);
    FoldedLinks { rewired, split }
}

/// The operation of `block` that defines `v` as a null.
fn null_definition(graph: &FunctionGraph, block: BlockId, v: &Variable) -> Option<OpKind> {
    let mut operations = graph.block(block).operations.iter();
    let definition = operations.find(|op| op.result.as_ref() == Some(v))?;
    defines_null(&definition.kind).then(|| definition.kind.clone())
}

/// `rewire_links`: the incoming links of a block may split it at different
/// positions, so it is split gradually, from the end.  Both parts have the
/// constants of the block as operands, so none is passed between them.
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn rewire_links(
    graph: &mut FunctionGraph,
    known: &mut KnownConstants,
    splitblocks: Vec<(BlockId, Vec<Split>)>,
) {
    // A split moves the exits of a block to its second part.
    let mut moved: FxHashMap<BlockId, BlockId> = FxHashMap::default();
    for (block, mut splits) in splitblocks {
        splits.sort_by_key(|&(position, link, _)| std::cmp::Reverse((position, link.0.0, link.1)));
        for (position, (source, exit), mut constants) in splits {
            let current = graph.block(block);
            if position < current.operations.len() || current.exitswitch.is_some() {
                let rest = crate::unsimplify::split_block(graph, block, position, None);
                moved.entry(block).or_insert(rest);
                let mut constants = Vec::new();
                for slot in (0..graph.block(rest).inputargs.len()).rev() {
                    let passed = &graph.block(block).exits[0].args[slot];
                    let Some(value) = constant_of(passed, known) else {
                        continue;
                    };
                    let null = passed
                        .as_variable()
                        .and_then(|v| null_definition(graph, block, v));
                    if value.is_null() && null.is_none() {
                        known.insert(graph.block(rest).inputargs[slot].clone(), value);
                        continue;
                    }
                    graph.block_mut(block).exits[0].args.remove(slot);
                    let v = graph.block_mut(rest).inputargs.remove(slot);
                    if let Some(kind) = null {
                        known.insert(v.clone(), value);
                        let op = SpaceOperation {
                            result: Some(v),
                            kind,
                        };
                        graph.block_mut(rest).operations.insert(0, op);
                        continue;
                    }
                    constants.push(v.clone());
                    define_constant(graph, known, rest, v, value);
                }
                pass_constants(graph, known, rest, &constants);
            }
            // The exits of a block that was itself split are in the part that
            // the first split took off its end.
            let source = moved.get(&source).copied().unwrap_or(source);
            let link = &graph.block(source).exits[exit];
            assert_eq!(link.target, block);
            complete_constants(graph, link, &mut constants);
            let [splitlink] = graph.block(block).exits.as_slice() else {
                unreachable!("rewire_links: a split block has one exit");
            };
            let (target, args) = (splitlink.target, substitute(&splitlink.args, &constants));
            let link = &mut graph.block_mut(source).exits[exit];
            link.target = target;
            link.args = args;
        }
    }
}

/// `constant_fold_graph`: fold inside the blocks, then along the links, until
/// a round neither diffuses a constant nor folds an operation.  A link that was
/// sent past the exits of a block does not start another round.  Returns
/// whether anything was folded.
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
pub fn constant_fold_graph(graph: &mut FunctionGraph) -> bool {
    let mut changed = false;
    remove_folded_paths(graph);
    // The flow space hands upstream a graph in SSI form.  Here a block below
    // may read what a folded block defines, and a link may not go past the
    // definition then.  The folds keep the form.  The conversion leaves an
    // operand alone that some path does not define, so it is tried again
    // once a fold has removed a path.
    let mut ssi = is_ssi(graph);
    if !ssi && is_foldable(graph) {
        ssa_to_ssi(graph);
        ssi = is_ssi(graph);
        changed = true;
    }
    while !ssi {
        if fold_constant_exitswitch(graph) == 0 {
            return changed;
        }
        changed = true;
        remove_folded_paths(graph);
        ssa_to_ssi(graph);
        ssi = is_ssi(graph);
    }
    let mut known = KnownConstants::default();
    for block in iterblocks_of_all_entries(graph) {
        let mut constants = Vec::new();
        fold_block(graph, &mut known, block, &mut constants);
        pass_constants(graph, &known, block, &constants);
        changed |= !constants.is_empty();
        changed |= fold_exits(graph, &mut known, block, &mut constants);
    }
    remove_folded_paths(graph);
    loop {
        let diffused = constant_diffuse(graph, &mut known);
        let links = constant_fold_links(graph, &mut known);
        if diffused.changed || links.rewired || links.split {
            changed = true;
            remove_folded_paths(graph);
        }
        if !diffused.found && !links.split {
            return changed;
        }
    }
}

/// Drop the blocks that a fold left empty or without a link into them.
fn remove_folded_paths(graph: &mut FunctionGraph) {
    crate::model::eliminate_empty_blocks(graph);
    crate::model::clear_unreachable_blocks(graph);
}

/// Whether a switch is decided by a constant, or a link's constants decide
/// anything in its target.
fn is_foldable(graph: &FunctionGraph) -> bool {
    let known = known_constants(graph);
    graph.blocks.iter().any(|block| {
        let decided = matches!(
            &block.exitswitch,
            Some(ExitSwitch::Value(vexit)) if known.get(vexit).is_some_and(|value| {
                exit_for_switch_constant(graph, block.id, value).is_some()
            })
        );
        decided
            || (0..block.exits.len())
                .any(|exit| prepare_constant_fold_link(graph, &known, block.id, exit).is_some())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::clear_unreachable_blocks;
    use crate::translator::rtyper::lltypesystem::rffi;

    fn push(graph: &mut FunctionGraph, block: BlockId, kind: OpKind) -> Variable {
        graph.push_op_var(block, kind, true).unwrap()
    }

    fn binop(op: &str, lhs: &Variable, rhs: &Variable, result_ty: ValueType) -> OpKind {
        OpKind::BinOp {
            op: op.into(),
            lhs: lhs.clone(),
            rhs: rhs.clone(),
            result_ty,
        }
    }

    fn truth(operand: &Variable) -> OpKind {
        OpKind::UnaryOp {
            op: "bool".into(),
            operand: operand.clone(),
            result_ty: ValueType::Bool,
        }
    }

    /// A constant on a link before the rtyper has run.
    fn untyped(value: ConstValue) -> LinkArg {
        constant_arg(&Variable::new(), &Known::Value(value)).unwrap()
    }

    /// An operation no fold removes.
    fn effect() -> OpKind {
        OpKind::input("effect", ValueType::Int)
    }

    /// The body of `Result::map_err`: the `Ok` arm reaches the join with the
    /// closure's drop flag set, the `Err` arm with it cleared, and the join
    /// only tests the flag. Returns the graph, the two arms, the join, the
    /// drop block and the value each arm returns.
    fn drop_flag_join() -> (FunctionGraph, [BlockId; 2], BlockId, BlockId, [Variable; 2]) {
        let mut graph = FunctionGraph::new("drop_flag_join");
        let entry = graph.startblock;
        let is_ok = graph.alloc_value_var();
        graph.push_inputarg_var(entry, is_ok.clone());
        let ok = graph.create_block();
        let err = graph.create_block();
        let (join, join_args) = graph.create_block_with_arg_vars(2);
        let (drop_block, drop_args) = graph.create_block_with_arg_vars(1);
        graph.set_branch(entry, is_ok, ok, vec![], err, vec![]);
        let mut results = Vec::new();
        for (arm, flag) in [(ok, true), (err, false)] {
            let flag = push(&mut graph, arm, OpKind::ConstBool(flag));
            let value = push(&mut graph, arm, effect());
            graph.set_goto(arm, join, vec![flag, value.clone()]);
            results.push(value);
        }
        graph.set_branch(
            join,
            join_args[0].clone(),
            drop_block,
            vec![join_args[1].clone()],
            graph.returnblock,
            vec![join_args[1].clone()],
        );
        push(&mut graph, drop_block, effect());
        graph.set_goto(drop_block, graph.returnblock, vec![drop_args[0].clone()]);
        let [ok_value, err_value] = results.try_into().unwrap();
        (graph, [ok, err], join, drop_block, [ok_value, err_value])
    }

    /// Give the switch in `block` the `SwitchInt` spelling: case 1, then the
    /// catch-all.
    fn switch_on_one_or_default(graph: &mut FunctionGraph, block: BlockId) {
        for exit in &mut graph.block_mut(block).exits {
            exit.exitcase = Some(ExitCase::Const(match exit.exitcase {
                Some(ExitCase::Bool(true)) => ConstValue::Int(1),
                _ => ConstValue::uni_str("default"),
            }));
        }
        // `set_branch` puts the false exit first; the catch-all is last.
        graph.block_mut(block).exits.reverse();
    }

    /// `entry` passes `flag` to a block that switches on it.  Returns the
    /// graph, the switch block, and its true and false targets.
    fn switch_below(
        flag: impl FnOnce(&mut FunctionGraph, BlockId) -> Variable,
    ) -> (FunctionGraph, BlockId, BlockId, BlockId) {
        let mut graph = FunctionGraph::new("switch_below");
        let entry = graph.startblock;
        let flag = flag(&mut graph, entry);
        let (switch, args) = graph.create_block_with_arg_vars(1);
        let live = graph.create_block();
        let dead = graph.create_block();
        graph.block_mut(graph.returnblock).inputargs.clear();
        graph.set_goto(entry, switch, vec![flag]);
        graph.set_branch(switch, args[0].clone(), live, vec![], dead, vec![]);
        for arm in [live, dead] {
            push(&mut graph, arm, effect());
            graph.set_goto(arm, graph.returnblock, vec![]);
        }
        (graph, switch, live, dead)
    }

    /// A switch whose discriminant is a constant defined not in the switch
    /// block itself but in a single predecessor and threaded across the link
    /// arg — the shape the front's `we_are_jitted()` → `ConstBool(true)` fold
    /// produces.
    #[test]
    fn fold_constant_exitswitch_resolves_single_pred_link_arg() {
        let (mut graph, switch, live, dead) =
            switch_below(|graph, entry| push(graph, entry, OpKind::ConstBool(true)));
        assert_eq!(fold_constant_exitswitch(&mut graph), 1);
        let block = graph.block(switch);
        assert!(block.exitswitch.is_none());
        assert_eq!(block.exits.len(), 1);
        assert_eq!(block.exits[0].target, live);
        clear_unreachable_blocks(&mut graph);
        assert!(graph.block(dead).operations.is_empty() && graph.block(dead).exits.is_empty());
    }

    /// `fold_op_list` evaluates `bool` before the exit is selected: 2 is true
    /// under either spelling of the exits, wherever the operation is.
    #[test]
    fn a_constant_switch_takes_the_truth_of_its_operand() {
        for int_cases in [false, true] {
            for above in [false, true] {
                let (mut graph, switch, live, _) = switch_below(|graph, entry| {
                    let two = push(graph, entry, OpKind::ConstInt(2));
                    if above {
                        push(graph, entry, truth(&two))
                    } else {
                        two
                    }
                });
                if int_cases {
                    switch_on_one_or_default(&mut graph, switch);
                }
                assert_eq!(fold_constant_exitswitch(&mut graph), 1);
                assert_eq!(graph.block(switch).exits[0].target, live);
            }
            let (mut graph, [ok, err], join, drop_block, _) = drop_flag_join();
            graph.block_mut(ok).operations[0].kind = OpKind::ConstInt(2);
            if int_cases {
                switch_on_one_or_default(&mut graph, join);
            }
            assert!(constant_fold_graph(&mut graph));
            assert_eq!(graph.block(ok).exits[0].target, drop_block);
            assert_eq!(graph.block(err).exits[0].target, graph.returnblock);
        }
    }

    /// A ring entered with False that feeds a `bool` back into its own operand
    /// has no constant; one that does so on its own false exit does
    /// (`constant_diffuse`).
    #[test]
    fn a_bool_fed_by_its_own_ring_is_known_only_on_its_exits() {
        for own_exit in [false, true] {
            let mut graph = FunctionGraph::new("bool_ring");
            let (ring, args) = graph.create_block_with_arg_vars(2);
            let out = graph.create_block();
            graph.block_mut(graph.returnblock).inputargs.clear();
            let entry = graph.startblock;
            let cond = graph.alloc_value_var();
            graph.push_inputarg_var(entry, cond.clone());
            let entered = push(&mut graph, entry, OpKind::ConstBool(false));
            graph.set_goto(entry, ring, vec![entered, cond]);
            let flag = push(&mut graph, ring, truth(&args[0]));
            let back = vec![flag.clone(), args[1].clone()];
            graph.set_branch(ring, args[1].clone(), out, vec![], ring, back);
            if own_exit {
                graph.block_mut(ring).exitswitch = Some(ExitSwitch::Value(flag.clone()));
            }
            graph.set_goto(out, graph.returnblock, vec![]);
            assert_eq!(
                known_constants(&graph).get(&flag),
                own_exit.then_some(&Known::Value(ConstValue::Bool(false)))
            );
        }
    }

    /// `test_fold_exitswitch_along_one_path` (`test_constfold.py`), with both
    /// paths known.
    #[test]
    fn a_known_exitswitch_sends_each_arm_to_its_exit() {
        let (mut graph, [ok, err], join, drop_block, [ok_value, err_value]) = drop_flag_join();
        assert!(constant_fold_graph(&mut graph));
        let exit = |arm: BlockId| graph.block(arm).exits[0].clone();
        assert_eq!(exit(ok).target, drop_block);
        assert_eq!(exit(ok).args, vec![LinkArg::Value(ok_value)]);
        assert_eq!(exit(err).target, graph.returnblock);
        assert_eq!(exit(err).args, vec![LinkArg::Value(err_value)]);
        assert!(
            graph.block(join).exits.is_empty(),
            "nothing reaches the join"
        );
        assert!(!constant_fold_graph(&mut graph));
    }

    /// The front lets a block read a dominating definition directly.  Once a
    /// link goes past the join the definition no longer dominates, so the
    /// reader has to get the value on its links.
    #[test]
    fn a_join_read_below_is_passed_on_the_links() {
        for read_the_bool in [false, true] {
            let (mut graph, [ok, err], join, drop_block, [ok_value, _]) = drop_flag_join();
            let read = if read_the_bool {
                graph.block(join).operations[0].result.clone().unwrap()
            } else {
                graph.block(join).inputargs[1].clone()
            };
            let used = push(&mut graph, drop_block, truth(&read));
            assert!(!is_ssi(&graph));
            assert!(constant_fold_graph(&mut graph));
            assert!(is_ssi(&graph));
            assert_eq!(graph.block(ok).exits[0].target, drop_block);
            assert_eq!(graph.block(err).exits[0].target, graph.returnblock);
            let block = graph.block(drop_block);
            let defined = block
                .operations
                .iter()
                .find(|op| op.result.as_ref() == Some(&used));
            if read_the_bool {
                // The one link into the block passes a constant.
                assert_eq!(defined, None, "nothing reads the folded result");
                assert_eq!(block.inputargs.len(), 1);
                continue;
            }
            let Some(OpKind::UnaryOp { operand, .. }) = defined.map(|op| &op.kind) else {
                panic!("the read is not folded");
            };
            let slot = block.inputargs.iter().position(|v| v == operand).unwrap();
            assert_eq!(
                graph.block(ok).exits[0].args[slot],
                LinkArg::Value(ok_value)
            );
        }
    }

    /// `eliminate_empty_blocks` sends the links past a block once its switch
    /// is folded; a block below still gets what that block defined.
    #[test]
    fn a_folded_empty_switch_read_below_is_passed_on_the_links() {
        let mut graph = FunctionGraph::new("empty_switch");
        let entry = graph.startblock;
        let cond = graph.alloc_value_var();
        graph.push_inputarg_var(entry, cond.clone());
        let arms = [graph.create_block(), graph.create_block()];
        let (switch, args) = graph.create_block_with_arg_vars(2);
        let live = graph.create_block();
        let dead = graph.create_block();
        graph.set_branch(entry, cond, arms[0], vec![], arms[1], vec![]);
        for arm in arms {
            let flag = push(&mut graph, arm, OpKind::ConstBool(true));
            let value = push(&mut graph, arm, effect());
            graph.set_goto(arm, switch, vec![flag, value]);
        }
        graph.set_branch(switch, args[0].clone(), live, vec![], dead, vec![]);
        graph.block_mut(switch).operations.clear();
        graph.block_mut(switch).exitswitch = Some(ExitSwitch::Value(args[0].clone()));
        for arm in [live, dead] {
            let read = push(&mut graph, arm, truth(&args[1]));
            graph.set_goto(arm, graph.returnblock, vec![read]);
        }
        assert!(constant_fold_graph(&mut graph));
        assert!(is_ssi(&graph));
        for arm in arms {
            assert_eq!(graph.block(arm).exits[0].target, live);
        }
        assert!(
            graph.block(switch).inputargs.is_empty(),
            "nothing reaches it"
        );
    }

    /// The body of a secondary entry is folded like that of the startblock.
    #[test]
    fn the_body_of_a_secondary_entry_is_folded() {
        for read_below in [false, true] {
            let (mut graph, [ok, err], join, drop_block, _) = drop_flag_join();
            if read_below {
                let read = graph.block(join).inputargs[1].clone();
                push(&mut graph, drop_block, truth(&read));
            }
            let (secondary, args) = graph.create_block_with_arg_vars(1);
            graph.push_op_with_result_var(
                secondary,
                OpKind::input("is_ok", ValueType::Int),
                args[0].clone(),
            );
            graph.set_branch(secondary, args[0].clone(), ok, vec![], err, vec![]);
            let entry = graph.startblock;
            let cond = graph.block(entry).inputargs[0].clone();
            graph.block_mut(entry).operations.clear();
            graph.set_goto(entry, graph.returnblock, vec![cond]);
            assert_eq!(is_ssi(&graph), !read_below);
            assert!(constant_fold_graph(&mut graph));
            assert!(is_ssi(&graph));
            assert_eq!(graph.block(ok).exits[0].target, drop_block);
            assert_eq!(graph.block(err).exits[0].target, graph.returnblock);
        }
    }

    /// An exit that passes the switched value on gets the folded value.
    #[test]
    fn a_folded_operation_is_passed_on_as_a_constant() {
        let (mut graph, [ok, err], join, drop_block, _) = drop_flag_join();
        let truth = graph.block(join).operations[0].result.clone().unwrap();
        for exit in &mut graph.block_mut(join).exits {
            exit.args = vec![LinkArg::Value(truth.clone())];
        }
        assert!(constant_fold_graph(&mut graph));
        // The one link into the drop block passes true, so that is a constant
        // of the block.
        assert_eq!(graph.block(ok).exits[0].target, drop_block);
        assert!(graph.block(ok).exits[0].args.is_empty());
        for (block, expected) in [(drop_block, true), (err, false)] {
            let passed = &graph.block(block).exits[0].args;
            assert_eq!(*passed, vec![untyped(ConstValue::Bool(expected))]);
        }
    }

    /// Two links into a join that starts with integer operations: `one_path`
    /// passes 3, the other an unknown.  Returns the graph, both arms, the join
    /// and its inputarg.
    fn integer_join() -> (FunctionGraph, [BlockId; 2], BlockId, Variable) {
        let mut graph = FunctionGraph::new("integer_join");
        let entry = graph.startblock;
        let cond = graph.alloc_value_var();
        graph.push_inputarg_var(entry, cond.clone());
        let known = graph.create_block();
        let unknown = graph.create_block();
        let (join, args) = graph.create_block_with_arg_vars(1);
        graph.set_branch(entry, cond, known, vec![], unknown, vec![]);
        let three = push(&mut graph, known, OpKind::ConstInt(3));
        graph.set_goto(known, join, vec![three]);
        let value = push(&mut graph, unknown, effect());
        graph.set_goto(unknown, join, vec![value]);
        (graph, [known, unknown], join, args[0].clone())
    }

    /// An operation on `arg` and a constant in front of the switch, on the one
    /// path that knows `arg` is 3.  The front types a MIR comparison `Int` and
    /// names a MIR bit operation `bit*`.
    #[test]
    fn an_operation_before_the_switch_is_folded_along_one_path() {
        for (op, operand, result_ty, taken) in [
            ("eq", 0, ValueType::Bool, false),
            ("eq", 3, ValueType::Int, true),
            ("lt", 3, ValueType::Int, false),
            ("and", 4, ValueType::Int, false),
            ("bitand", 1, ValueType::Int, true),
            ("bitor", 0, ValueType::Int, true),
            ("bitxor", 3, ValueType::Int, false),
        ] {
            let (mut graph, [known, unknown], join, arg) = integer_join();
            let operand = push(&mut graph, join, OpKind::ConstInt(operand));
            let result = push(&mut graph, join, binop(op, &arg, &operand, result_ty));
            let arms = [graph.create_block(), graph.create_block()];
            graph.set_branch(join, result, arms[0], vec![], arms[1], vec![]);
            for arm in arms {
                let result = push(&mut graph, arm, effect());
                graph.set_goto(arm, graph.returnblock, vec![result]);
            }
            assert!(constant_fold_graph(&mut graph));
            let expected = arms[usize::from(!taken)];
            assert_eq!(graph.block(known).exits[0].target, expected, "{op}");
            assert_eq!(graph.block(unknown).exits[0].target, join, "{op}");
            // The operations and the switch are in two blocks now.
            let [rest] = graph.block(join).exits.as_slice() else {
                panic!("{op}: a split block has one exit");
            };
            assert!(graph.block(rest.target).operations.is_empty(), "{op}");
            assert_eq!(graph.block(rest.target).exits.len(), 2, "{op}");
        }
    }

    /// `rewire_links` splits the join behind the operations one link folds.
    #[test]
    fn a_folded_prefix_splits_the_join() {
        let (mut graph, [known, unknown], join, arg) = integer_join();
        let one = push(&mut graph, join, OpKind::ConstInt(1));
        let sum = push(&mut graph, join, binop("add", &arg, &one, ValueType::Int));
        push(&mut graph, join, effect());
        graph.set_goto(join, graph.returnblock, vec![sum.clone()]);
        assert!(constant_fold_graph(&mut graph));
        let rest = graph.block(join).exits[0].clone();
        assert_eq!(rest.args, vec![LinkArg::Value(sum)]);
        assert_eq!(graph.block(rest.target).operations.len(), 1);
        assert_eq!(graph.block(unknown).exits[0].target, join);
        let link = &graph.block(known).exits[0];
        assert_eq!(link.target, rest.target);
        let [LinkArg::Const(passed)] = link.args.as_slice() else {
            panic!("the folded sum is passed as a constant");
        };
        assert_eq!(passed.value, ConstValue::Int(4));
    }

    /// Every operation is evaluated as the `llop` the rtyper makes of it.
    #[test]
    fn an_operation_is_evaluated_as_its_llop() {
        use ConstValue::{Bool, Int, UInt};
        for (op, lhs, rhs, expected) in [
            // `intmask` and `r_uint` wrap.
            ("add", Int(i64::MAX), Int(1), Some(Int(i64::MIN))),
            ("sub", UInt(0), UInt(1), Some(UInt(u64::MAX))),
            ("mul", Int(i64::MIN), Int(-1), Some(Int(i64::MIN))),
            // The machine division truncates.
            ("floordiv", Int(-7), Int(2), Some(Int(-3))),
            ("mod", Int(-7), Int(2), Some(Int(-1))),
            (
                "floordiv",
                UInt(u64::MAX),
                UInt(2),
                Some(UInt(u64::MAX / 2)),
            ),
            ("floordiv", Int(1), Int(0), None),
            ("mod", UInt(1), UInt(0), None),
            ("floordiv", Int(i64::MIN), Int(-1), None),
            // A MIR shift count has its own type.
            ("lshift", UInt(1), Int(63), Some(UInt(1 << 63))),
            ("rshift", Int(-8), UInt(1), Some(Int(-4))),
            ("rshift", UInt(u64::MAX), Int(63), Some(UInt(1))),
            ("lshift", Int(1), Int(-1), None),
            ("bitand", Bool(true), Bool(false), Some(Bool(false))),
            ("bitxor", Bool(true), Bool(false), Some(Bool(true))),
            ("eq", Bool(true), Bool(true), Some(Bool(true))),
            ("lt", UInt(1), UInt(u64::MAX), Some(Bool(true))),
            ("lt", UInt(1), Int(2), Some(Bool(true))),
            ("lt", UInt(1), Int(-1), None),
            ("add_ovf", Int(1), Int(1), None),
        ] {
            let label = format!("{op} {lhs:?} {rhs:?}");
            assert_eq!(fold_binary(op, lhs, rhs), expected, "{label}");
        }
        for (op, operand, expected) in [
            ("bool", Int(2), Some(Bool(true))),
            ("bool", UInt(0), Some(Bool(false))),
            ("neg", Int(i64::MIN), Some(Int(i64::MIN))),
            ("neg", UInt(1), Some(UInt(u64::MAX))),
            ("invert", Int(0), Some(Int(-1))),
            ("invert", UInt(0), Some(UInt(u64::MAX))),
            ("invert", Bool(true), None),
            ("cast_int_to_uint", Int(-1), Some(UInt(u64::MAX))),
            ("cast_uint_to_int", UInt(u64::MAX), Some(Int(-1))),
        ] {
            let label = format!("{op} {operand:?}");
            assert_eq!(fold_unary(op, operand), expected, "{label}");
        }
    }

    /// End `block` with `op(lhs, rhs)` and the exits of an `_ovf` operation:
    /// the result goes to the returnblock, `overflow` gets no argument.
    fn close_with_ovf(
        graph: &mut FunctionGraph,
        block: BlockId,
        op: &str,
        lhs: &Variable,
        rhs: &Variable,
        overflow: BlockId,
    ) {
        let result = push(graph, block, binop(op, lhs, rhs, ValueType::Int));
        let case = ExitCase::Const(ConstValue::builtin("OverflowError"));
        let exits = vec![
            Link::from_variables(graph, vec![result], graph.returnblock, None),
            Link::from_variables(graph, vec![], overflow, Some(case)),
        ];
        graph.set_control_flow_metadata(block, Some(ExitSwitch::LastException), exits);
    }

    /// `test_fold_ovf` (`test_constfold.py`): the operation goes and one exit
    /// is left, in the block itself and along one path into it.
    #[test]
    fn an_overflow_check_of_constants_takes_one_exit() {
        for (op, operand, expected) in [
            ("add_ovf", 4, Some(7)),
            ("sub_ovf", 4, Some(-1)),
            ("mul_ovf", 4, Some(12)),
            ("add_ovf", i64::MAX, None),
        ] {
            for along_one_path in [false, true] {
                let (mut graph, [known, unknown], join, arg) = integer_join();
                if !along_one_path {
                    let three = push(&mut graph, unknown, OpKind::ConstInt(3));
                    graph.block_mut(unknown).exits[0].args = vec![LinkArg::Value(three)];
                }
                let overflow = graph.create_block();
                let failed = push(&mut graph, overflow, effect());
                graph.set_goto(overflow, graph.returnblock, vec![failed]);
                let operand = push(&mut graph, join, OpKind::ConstInt(operand));
                close_with_ovf(&mut graph, join, op, &arg, &operand, overflow);
                assert!(constant_fold_graph(&mut graph));
                let [exit] = graph.block(known).exits.as_slice() else {
                    panic!("one exit");
                };
                match expected {
                    Some(n) => {
                        assert_eq!(exit.target, graph.returnblock);
                        assert_eq!(exit.args, vec![untyped(ConstValue::Int(n))]);
                    }
                    None => assert_eq!((exit.target, exit.args.len()), (overflow, 0)),
                }
                assert!(exit.exitcase.is_none() && exit.last_exception.is_none());
                assert_eq!(graph.block(join).exits.is_empty(), !along_one_path);
            }
        }
    }

    /// An operation that could raise and is folded leaves the normal exit, in
    /// the block itself and along one path into it.
    #[test]
    fn a_folded_last_operation_takes_the_normal_exit() {
        for along_one_path in [false, true] {
            let (mut graph, [known, unknown], join, arg) = integer_join();
            if !along_one_path {
                let three = push(&mut graph, unknown, OpKind::ConstInt(3));
                graph.block_mut(unknown).exits[0].args = vec![LinkArg::Value(three)];
            }
            let failed = graph.create_block();
            let value = push(&mut graph, failed, effect());
            graph.set_goto(failed, graph.returnblock, vec![value]);
            let four = push(&mut graph, join, OpKind::ConstInt(4));
            close_with_ovf(&mut graph, join, "add", &arg, &four, failed);
            assert!(constant_fold_graph(&mut graph));
            let [exit] = graph.block(known).exits.as_slice() else {
                panic!("one exit");
            };
            assert_eq!(exit.target, graph.returnblock);
            assert_eq!(exit.args, vec![untyped(ConstValue::Int(7))]);
            assert_eq!(graph.block(failed).exits.is_empty(), !along_one_path);
        }
    }

    /// An exit that passes the exception on needs it to be raised.
    #[test]
    fn an_overflow_exit_that_reads_the_exception_is_kept() {
        let (mut graph, [known, _], join, arg) = integer_join();
        let (overflow, _) = graph.create_block_with_arg_vars(1);
        let failed = push(&mut graph, overflow, effect());
        graph.set_goto(overflow, graph.returnblock, vec![failed]);
        let max = push(&mut graph, join, OpKind::ConstInt(i64::MAX));
        let etype = graph.alloc_value_var();
        let result = push(
            &mut graph,
            join,
            binop("add_ovf", &arg, &max, ValueType::Int),
        );
        let case = ExitCase::Const(ConstValue::builtin("OverflowError"));
        let mut raised = Link::from_variables(&graph, vec![etype.clone()], overflow, Some(case));
        raised.last_exception = Some(LinkArg::Value(etype));
        let normal = Link::from_variables(&graph, vec![result], graph.returnblock, None);
        graph.set_control_flow_metadata(
            join,
            Some(ExitSwitch::LastException),
            vec![normal, raised],
        );
        assert!(!constant_fold_graph(&mut graph));
        assert_eq!(graph.block(known).exits[0].target, join);
        assert_eq!(graph.block(join).exits.len(), 2);
    }

    /// `constant_diffuse` removes the inputarg and its link args.  The block
    /// has an operation for the constant only if an operation reads it.
    #[test]
    fn a_diffused_constant_is_not_an_inputarg() {
        for read in [false, true] {
            let (mut graph, [known, unknown], join, arg) = integer_join();
            let three = push(&mut graph, unknown, OpKind::ConstInt(3));
            graph.block_mut(unknown).exits[0].args = vec![LinkArg::Value(three)];
            if read {
                push(
                    &mut graph,
                    join,
                    binop("concat", &arg, &arg, ValueType::Int),
                );
            } else {
                push(&mut graph, join, effect());
            }
            graph.set_goto(join, graph.returnblock, vec![arg.clone()]);
            assert!(constant_fold_graph(&mut graph));
            assert!(is_ssi(&graph));
            assert!(graph.block(join).inputargs.is_empty());
            for arm in [known, unknown] {
                assert!(graph.block(arm).exits[0].args.is_empty());
            }
            let defined = graph
                .block(join)
                .operations
                .iter()
                .any(|op| op.result.as_ref() == Some(&arg) && op.kind == OpKind::ConstInt(3));
            assert_eq!(defined, read);
            let passed = &graph.block(join).exits[0].args;
            assert_eq!(*passed, vec![untyped(ConstValue::Int(3))]);
        }
    }

    /// A loop over a constant flag has no exit to go to.
    #[test]
    fn a_ring_of_constant_switches_terminates() {
        let mut graph = FunctionGraph::new("ring");
        let entry = graph.startblock;
        let cond = graph.alloc_value_var();
        graph.push_inputarg_var(entry, cond.clone());
        let flag = push(&mut graph, entry, OpKind::ConstBool(true));
        let (a, a_args) = graph.create_block_with_arg_vars(1);
        let (b, b_args) = graph.create_block_with_arg_vars(1);
        let out = graph.create_block();
        graph.block_mut(graph.returnblock).inputargs.clear();
        graph.set_branch(entry, cond.clone(), a, vec![flag], b, vec![cond]);
        graph.set_branch(a, a_args[0].clone(), b, a_args.clone(), out, vec![]);
        graph.set_branch(b, b_args[0].clone(), a, b_args.clone(), out, vec![]);
        push(&mut graph, b, effect());
        push(&mut graph, out, effect());
        graph.set_goto(out, graph.returnblock, vec![]);
        assert!(constant_fold_graph(&mut graph));
        let targets = graph.block(entry).exits.iter().map(|exit| exit.target);
        assert!(targets.eq([b, b]), "the true exit is sent past one switch");
    }

    /// The round that sends a link past a switch is followed by another one
    /// when it diffused a constant: the link meets a second switch then.
    #[test]
    fn a_diffused_constant_starts_another_round() {
        let mut graph = FunctionGraph::new("diffused");
        let entry = graph.startblock;
        let q = graph.alloc_value_var();
        let unknown = graph.alloc_value_var();
        graph.push_inputarg_var(entry, q.clone());
        graph.push_inputarg_var(entry, unknown.clone());
        let (a, a_args) = graph.create_block_with_arg_vars(2);
        let (b, b_args) = graph.create_block_with_arg_vars(1);
        let (c, c_args) = graph.create_block_with_arg_vars(1);
        let yes = graph.create_block();
        let no = graph.create_block();
        graph.block_mut(graph.returnblock).inputargs.clear();
        graph.set_branch(
            entry,
            q.clone(),
            a,
            vec![q.clone(), q.clone()],
            a,
            vec![q, unknown],
        );
        let x = a_args[1].clone();
        graph.set_branch(a, a_args[0].clone(), b, vec![x.clone()], c, vec![x]);
        push(&mut graph, c, effect());
        graph.set_goto(c, b, c_args);
        graph.set_branch(b, b_args[0].clone(), yes, vec![], no, vec![]);
        // Switch on the inputargs themselves.
        for block in [entry, a, b] {
            let block = graph.block_mut(block);
            let Some(OpKind::UnaryOp { operand, .. }) = block.operations.pop().map(|op| op.kind)
            else {
                panic!("set_branch pushes a bool");
            };
            block.exitswitch = Some(ExitSwitch::Value(operand));
        }
        for block in [yes, no] {
            push(&mut graph, block, effect());
            graph.set_goto(block, graph.returnblock, vec![]);
        }
        assert!(constant_fold_graph(&mut graph));
        let mut targets: Vec<_> = graph
            .block(entry)
            .exits
            .iter()
            .map(|exit| (exit.exitcase.clone(), exit.target))
            .collect();
        targets.sort_by_key(|(_, target)| target.0);
        assert_eq!(
            targets,
            [
                (Some(ExitCase::Bool(false)), c),
                (Some(ExitCase::Bool(true)), yes)
            ]
        );
    }

    /// An exit of a switch on an integer.
    fn case(graph: &FunctionGraph, n: i64, target: BlockId, args: Vec<Variable>) -> Link {
        let exitcase = Some(ExitCase::Const(ConstValue::Int(n)));
        Link::from_variables(graph, args, target, exitcase).with_llexitcase_from_exitcase()
    }

    /// End `block`, which has no operation, with a switch on `flag`.
    fn switch_on_flag(
        graph: &mut FunctionGraph,
        block: BlockId,
        flag: &Variable,
        if_false: BlockId,
        if_true: BlockId,
        true_args: Vec<Variable>,
    ) {
        let exits = [(false, if_false, vec![]), (true, if_true, true_args)]
            .map(|(case, target, args)| {
                Link::from_variables(graph, args, target, Some(ExitCase::Bool(case)))
                    .with_llexitcase_from_exitcase()
            })
            .to_vec();
        graph.set_control_flow_metadata(block, Some(ExitSwitch::Value(flag.clone())), exits);
    }

    /// The links below a block are handled before the next link into it, so
    /// the second link into `a` is sent where the exit of `a` already goes.
    #[test]
    fn links_are_folded_depth_first() {
        let mut graph = FunctionGraph::new("order");
        let entry = graph.startblock;
        let selector = graph.alloc_value_var();
        let unknown = graph.alloc_value_var();
        graph.push_inputarg_var(entry, selector.clone());
        graph.push_inputarg_var(entry, unknown.clone());
        let flag = push(&mut graph, entry, OpKind::ConstBool(true));
        graph.block_mut(graph.returnblock).inputargs.clear();
        let returnblock = graph.returnblock;
        let (a, a_args) = graph.create_block_with_arg_vars(1);
        let (b, b_args) = graph.create_block_with_arg_vars(1);
        let [done, other] = [graph.create_block(), graph.create_block()];
        for block in [done, other] {
            push(&mut graph, block, effect());
            graph.set_goto(block, returnblock, vec![]);
        }
        switch_on_flag(&mut graph, a, &a_args[0], other, b, a_args.clone());
        // A literal, not the switched value: nothing is diffused.
        graph.block_mut(a).exits[1].args = vec![LinkArg::from(ConstValue::Bool(true))];
        switch_on_flag(&mut graph, b, &b_args[0], other, done, vec![]);
        let exits = [(a, &flag), (a, &flag), (a, &unknown), (b, &unknown)];
        let exits = exits.into_iter().enumerate();
        let exits = exits
            .map(|(n, (target, arg))| case(&graph, n as i64, target, vec![arg.clone()]))
            .collect();
        graph.set_control_flow_metadata(entry, Some(ExitSwitch::Value(selector)), exits);
        assert!(constant_fold_graph(&mut graph));
        let targets = graph.block(entry).exits.iter().map(|exit| exit.target);
        assert!(targets.eq([b, done, a, b]));
    }

    /// `constant_diffuse` goes over the blocks once per round.  A constant
    /// that moves down a chain visited from its end takes a round for each
    /// block, and each round sends the entry's link past one more switch.
    #[test]
    fn constants_are_diffused_one_pass_per_round() {
        const CHAIN: usize = 4;
        const SWITCHES: usize = CHAIN + 1;
        let mut graph = FunctionGraph::new("chains");
        let entry = graph.startblock;
        let selector = graph.alloc_value_var();
        let unknown = graph.alloc_value_var();
        graph.push_inputarg_var(entry, selector.clone());
        graph.push_inputarg_var(entry, unknown.clone());
        graph.block_mut(graph.returnblock).inputargs.clear();
        let returnblock = graph.returnblock;
        let one = push(&mut graph, entry, OpKind::ConstInt(1));
        let flag = push(&mut graph, entry, OpKind::ConstBool(true));
        let [done, other] = [graph.create_block(), graph.create_block()];
        for block in [done, other] {
            push(&mut graph, block, effect());
            graph.set_goto(block, returnblock, vec![]);
        }
        let chain: Vec<_> = (0..CHAIN)
            .map(|_| graph.create_block_with_arg_vars(1))
            .collect();
        for (i, (block, args)) in chain.iter().enumerate() {
            push(&mut graph, *block, effect());
            match chain.get(i + 1) {
                Some((next, _)) => graph.set_goto(*block, *next, args.clone()),
                None => graph.set_goto(*block, returnblock, vec![]),
            }
        }
        // Each switch passes on the flags of the ones below it.
        let switches: Vec<_> = (0..SWITCHES)
            .map(|i| graph.create_block_with_arg_vars(SWITCHES - i))
            .collect();
        for (i, (block, args)) in switches.iter().enumerate() {
            let (next, passed) = match switches.get(i + 1) {
                Some((next, _)) => (*next, args[1..].to_vec()),
                None => (done, vec![]),
            };
            switch_on_flag(&mut graph, *block, &args[0], other, next, passed);
        }
        let mut exits = Vec::new();
        for (block, _) in chain.iter().rev() {
            exits.push(case(&graph, exits.len() as i64, *block, vec![one.clone()]));
        }
        let constant_path = exits.len();
        exits.push(case(
            &graph,
            constant_path as i64,
            switches[0].0,
            vec![flag; SWITCHES],
        ));
        for (block, args) in &switches {
            let args = vec![unknown.clone(); args.len()];
            exits.push(case(&graph, exits.len() as i64, *block, args));
        }
        graph.set_control_flow_metadata(entry, Some(ExitSwitch::Value(selector)), exits);
        assert!(constant_fold_graph(&mut graph));
        assert_eq!(graph.block(entry).exits[constant_path].target, done);
    }

    /// Both parts of a split block have what was diffused into it; that is not
    /// another constant.
    #[test]
    fn a_split_does_not_diffuse_again() {
        let mut graph = FunctionGraph::new("split");
        let entry = graph.startblock;
        let inputs: Vec<_> = (0..3).map(|_| graph.alloc_value_var()).collect();
        for input in &inputs {
            graph.push_inputarg_var(entry, input.clone());
        }
        let [selector, unknown, switched] = <[_; 3]>::try_from(inputs).unwrap();
        let seven = push(&mut graph, entry, OpKind::ConstInt(7));
        let three = push(&mut graph, entry, OpKind::ConstInt(3));
        let (join, args) = graph.create_block_with_arg_vars(3);
        let [k, x, vexit] = <[_; 3]>::try_from(args).unwrap();
        let exits = [three, unknown].map(|x| vec![seven.clone(), x, switched.clone()]);
        let exits = exits.into_iter().enumerate();
        let exits = exits
            .map(|(n, args)| case(&graph, n as i64, join, args))
            .collect();
        graph.set_control_flow_metadata(entry, Some(ExitSwitch::Value(selector)), exits);
        push(&mut graph, join, binop("add", &x, &x, ValueType::Int));
        push(&mut graph, join, binop("concat", &k, &x, ValueType::Int));
        let exits = (0..2)
            .map(|n| case(&graph, n, graph.returnblock, vec![vexit.clone()]))
            .collect();
        graph.set_control_flow_metadata(join, Some(ExitSwitch::Value(vexit)), exits);

        let mut known = KnownConstants::default();
        fold_block(&mut graph, &mut known, entry, &mut Vec::new());
        assert!(constant_diffuse(&mut graph, &mut known).changed);
        assert_eq!(known.get(&k), Some(&Known::Value(ConstValue::Int(7))));
        assert!(constant_fold_links(&mut graph, &mut known).split);
        let rest = graph.block(join).exits[0].target;
        assert!(
            graph
                .block(rest)
                .operations
                .iter()
                .any(|op| op.kind == OpKind::ConstInt(7))
        );
        assert!(!constant_diffuse(&mut graph, &mut known).found);
    }

    /// The steps of a counter are not followed to the exit of its loop: the
    /// round that only sends the link past the switch is the last one.
    #[test]
    fn a_loop_of_constant_steps_is_followed_once() {
        let mut graph = FunctionGraph::new("counter");
        let entry = graph.startblock;
        let (head, args) = graph.create_block_with_arg_vars(1);
        let (out, out_args) = graph.create_block_with_arg_vars(1);
        let zero = push(&mut graph, entry, OpKind::ConstInt(0));
        push(&mut graph, entry, effect());
        graph.set_goto(entry, head, vec![zero]);
        let one = push(&mut graph, head, OpKind::ConstInt(1));
        let next = push(
            &mut graph,
            head,
            binop("add", &args[0], &one, ValueType::Int),
        );
        let limit = push(&mut graph, head, OpKind::ConstInt(3));
        let more = push(&mut graph, head, binop("lt", &next, &limit, ValueType::Int));
        graph.set_branch(head, more, head, vec![next.clone()], out, vec![next]);
        push(&mut graph, out, effect());
        graph.set_goto(out, graph.returnblock, vec![out_args[0].clone()]);
        assert!(constant_fold_graph(&mut graph));
        let [exit] = graph.block(entry).exits.as_slice() else {
            panic!("one exit");
        };
        assert_eq!(exit.target, head);
        let [LinkArg::Const(first)] = exit.args.as_slice() else {
            panic!("the first value of the counter: {:?}", exit.args);
        };
        assert_eq!(first.value, ConstValue::Int(1));
    }

    /// An operand that no path defines keeps the graph out of SSI form only
    /// as long as the arm that reads it is there.
    #[test]
    fn links_are_folded_once_the_arm_with_an_undefined_operand_is_gone() {
        let (mut graph, [ok, _], _, drop_block, _) = drop_flag_join();
        let undefined = graph.alloc_value_var();
        let value = graph.block(drop_block).inputargs[0].clone();
        let dead = graph.create_block();
        let read = push(&mut graph, dead, truth(&undefined));
        graph.set_goto(dead, graph.returnblock, vec![read]);
        let flag = push(&mut graph, drop_block, OpKind::ConstBool(true));
        graph.block_mut(drop_block).exits.clear();
        graph.set_branch(
            drop_block,
            flag,
            graph.returnblock,
            vec![value],
            dead,
            vec![],
        );
        assert!(!is_ssi(&graph));
        assert!(constant_fold_graph(&mut graph));
        assert!(is_ssi(&graph));
        assert_eq!(graph.block(ok).exits[0].target, drop_block);
    }

    /// `value` cannot be passed along the links while a dead arm reaches the
    /// join without defining it.
    #[test]
    fn an_operand_is_threaded_once_the_arm_that_lacks_it_is_gone() {
        let (mut graph, [ok, _], join, drop_block, _) = drop_flag_join();
        let live = graph.startblock;
        let value = push(&mut graph, live, effect());
        push(&mut graph, drop_block, truth(&value));
        let start = graph.create_block();
        let dead = graph.create_block();
        let is_ok = push(&mut graph, start, effect());
        let flag = push(&mut graph, start, OpKind::ConstBool(true));
        graph.set_branch(start, flag, live, vec![is_ok], dead, vec![]);
        let cleared = push(&mut graph, dead, OpKind::ConstBool(false));
        let other = push(&mut graph, dead, effect());
        graph.set_goto(dead, join, vec![cleared, other]);
        graph.startblock = start;
        assert!(!is_ssi(&graph));
        assert!(constant_fold_graph(&mut graph));
        assert!(is_ssi(&graph));
        assert_eq!(graph.block(ok).exits[0].target, drop_block);
    }

    /// An empty block defines its inputarg for a block that reads it without
    /// a link arg.
    #[test]
    fn an_empty_block_whose_inputarg_is_read_below_stays() {
        let mut graph = FunctionGraph::new("empty_definition");
        let entry = graph.startblock;
        let value = push(&mut graph, entry, effect());
        let (empty, args) = graph.create_block_with_arg_vars(1);
        let below = graph.create_block();
        graph.set_goto(entry, empty, vec![value]);
        graph.set_goto(empty, below, vec![]);
        let read = push(&mut graph, below, truth(&args[0]));
        graph.set_goto(below, graph.returnblock, vec![read]);
        assert!(!constant_fold_graph(&mut graph));
        assert_eq!(graph.block(entry).exits[0].target, empty);
        assert_eq!(graph.block(empty).inputargs, args);
    }

    /// A link that skips the block that defines a prebuilt constant does not
    /// pass the Variable of that constant.
    #[test]
    fn a_skipped_block_keeps_its_prebuilt_constant() {
        let mut graph = FunctionGraph::new("select");
        let entry = graph.startblock;
        let (join, args) = graph.create_block_with_arg_vars(1);
        let flag = push(&mut graph, entry, OpKind::ConstBool(true));
        graph.set_goto(entry, join, vec![flag]);
        let constant = push(
            &mut graph,
            join,
            OpKind::ConstPrebuilt {
                key: PrebuiltGlobalKey {
                    crate_name: "clock".into(),
                    def_id: 1,
                },
                value: Arc::new(PrebuiltConst::Int(6)),
            },
        );
        let (used, _) = graph.create_block_with_arg_vars(1);
        let (unused, _) = graph.create_block_with_arg_vars(0);
        graph.set_branch(
            join,
            args[0].clone(),
            used,
            vec![constant.clone()],
            unused,
            vec![],
        );
        // Switch on the inputarg itself: nothing in the block folds.
        graph.block_mut(join).operations.pop();
        graph.block_mut(join).exitswitch = Some(ExitSwitch::Value(args[0].clone()));
        let mut known = KnownConstants::default();
        known.insert(
            graph.block(entry).operations[0].result.clone().unwrap(),
            Known::Value(ConstValue::Bool(true)),
        );
        let definition = fold_op(&graph.block(join).operations[0], |_| None).unwrap();
        known.insert(constant, definition);
        assert!(prepare_constant_fold_link(&graph, &known, entry, 0).is_none());
    }

    /// Which of two module constants a branch passes on decides what the
    /// target reads from it (`GetAttr.constfold`).
    #[test]
    fn a_link_passes_a_prebuilt_constant() {
        let prebuilt = |def_id, n| OpKind::ConstPrebuilt {
            key: PrebuiltGlobalKey {
                crate_name: "clock".into(),
                def_id,
            },
            value: Arc::new(PrebuiltConst::Variant {
                enum_root: "option::Option<i32>".into(),
                variant: "Some".into(),
                tag: 1,
                fields: vec![("__pos_0".into(), PrebuiltConst::Int(n))],
            }),
        };
        let read = |base: &Variable, name: &str, ty| OpKind::FieldRead {
            base: base.clone(),
            field: crate::model::FieldDescriptor::new(
                name,
                Some("option::Option<i32>::Some".into()),
            ),
            ty,
            pure: true,
        };
        let mut graph = FunctionGraph::new("get_clock_info");
        let entry = graph.startblock;
        let flag = graph.alloc_value_var();
        graph.push_inputarg_var(entry, flag.clone());
        let first = push(&mut graph, entry, prebuilt(1, 6));
        let second = push(&mut graph, entry, prebuilt(2, 16));
        let (join, args) = graph.create_block_with_arg_vars(1);
        graph.set_branch(entry, flag, join, vec![first], join, vec![second]);
        let tag = push(
            &mut graph,
            join,
            read(&args[0], "__discriminant", ValueType::Int),
        );
        let payload = push(&mut graph, join, read(&args[0], "__pos_0", ValueType::Int));
        let sum = push(
            &mut graph,
            join,
            binop("add", &tag, &payload, ValueType::Int),
        );
        graph.set_goto(join, graph.returnblock, vec![sum]);
        assert!(constant_fold_graph(&mut graph));
        clear_unreachable_blocks(&mut graph);
        let mut returned: Vec<_> = graph
            .blocks
            .iter()
            .flat_map(|block| &block.exits)
            .filter(|link| link.target == graph.returnblock)
            .map(|link| link.args[0].clone())
            .collect();
        returned.sort_by_key(|arg| format!("{arg:?}"));
        assert_eq!(returned, [17, 7].map(|n| untyped(ConstValue::Int(n))));
        // A cast keeps the constant only where it is an instance of the class.
        let cast = |root: &str| {
            let root = Constant::new(ConstValue::ByteStr(root.as_bytes().to_vec()));
            let kind = OpKind::Call {
                target: crate::model::CallTarget::function_path(["__cast_instance_intrinsic"]),
                args: vec![LinkArg::Value(args[0].clone()), LinkArg::Const(root.into())],
                result_ty: ValueType::Ref(None),
            };
            let OpKind::ConstPrebuilt { key, value } = prebuilt(1, 6) else {
                unreachable!()
            };
            let known = Known::Prebuilt(key, value);
            let op = SpaceOperation { result: None, kind };
            fold_op(&op, |_| Some(known.clone())) == Some(known.clone())
        };
        assert!(cast("option::Option<i32>") && cast("option::Option<i32>::Some"));
        assert!(!cast("option::Option<i32>::None") && !cast("option::Option<i64>"));
        // A word that is not of the type of the read is not its value.
        let known = Known::Prebuilt(
            PrebuiltGlobalKey {
                crate_name: "clock".into(),
                def_id: 1,
            },
            Arc::new(PrebuiltConst::Int(6)),
        );
        let op = SpaceOperation {
            result: None,
            kind: read(&args[0], "__pos_0", ValueType::Int),
        };
        assert_eq!(fold_op(&op, |_| Some(known.clone())), None);
    }

    /// The constant that `user` gets for a variable of type `ty` which is
    /// switched on with an unsigned case and passed on.
    fn switched_field(ty: ValueType, concretetype: Option<LowLevelType>) -> Option<ConstValue> {
        let mut graph = FunctionGraph::new("switched_field");
        graph.block_mut(graph.returnblock).inputargs.clear();
        let entry = graph.startblock;
        let v = push(&mut graph, entry, OpKind::input("strategy", ty));
        v.set_concretetype(concretetype);
        let (user, user_args) = graph.create_block_with_arg_vars(1);
        let (other, _) = graph.create_block_with_arg_vars(1);
        for block in [user, other] {
            push(&mut graph, block, effect());
            graph.set_goto(block, graph.returnblock, vec![]);
        }
        let args = vec![v.clone()];
        graph.set_branch(entry, v.clone(), user, args.clone(), other, args);
        graph.block_mut(entry).exitswitch = Some(ExitSwitch::Value(v));
        for exit in &mut graph.block_mut(entry).exits {
            exit.exitcase = Some(ExitCase::Const(match exit.exitcase {
                Some(ExitCase::Bool(true)) => ConstValue::UInt(3),
                _ => ConstValue::uni_str("default"),
            }));
        }
        let read = known_constants(&graph).get(&user_args[0]).cloned();
        let mut known = KnownConstants::default();
        constant_diffuse(&mut graph, &mut known);
        let written = known.get(&user_args[0]).cloned();
        assert_eq!(read, written);
        // A constant that no operation defines stays on the link.
        let passed = graph.block(entry).exits.iter().find(|e| e.target == user);
        let written = written.and_then(Known::value);
        written.or_else(|| match passed?.args.first()? {
            LinkArg::Const(c) => Some(c.value.clone()),
            LinkArg::Value(_) => None,
        })
    }

    #[test]
    fn an_exit_case_has_the_type_of_the_switched_variable() {
        let (int, uint) = (Some(ConstValue::Int(3)), Some(ConstValue::UInt(3)));
        let number = |concretetype: &LowLevelType| match concretetype {
            LowLevelType::Number(n) => Some(rint_new(n._type, 3).unwrap()),
            _ => unreachable!(),
        };
        assert_eq!(switched_field(ValueType::Int, None), int);
        assert_eq!(switched_field(ValueType::Unsigned, None), uint);
        for ty in [ValueType::Unknown, ValueType::Int] {
            for (concretetype, constant) in [
                (LowLevelType::SignedLongLong, &int),
                (LowLevelType::Unsigned, &uint),
                (LowLevelType::UnsignedLongLong, &uint),
                ((*rffi::INT).clone(), &number(&rffi::INT)),
                ((*rffi::UCHAR).clone(), &number(&rffi::UCHAR)),
                (LowLevelType::Float, &None),
            ] {
                assert_eq!(switched_field(ty.clone(), Some(concretetype)), *constant);
            }
        }
        // The int bank of the front.
        for (ty, constant) in [
            (ValueType::Int, &int),
            (ValueType::Unsigned, &uint),
            (ValueType::Unknown, &None),
        ] {
            assert_eq!(switched_field(ty, Some(LowLevelType::Signed)), *constant);
        }
        // Without a type there is no `Constant(llexitcase, concretetype)`.
        assert_eq!(switched_field(ValueType::Unknown, None), None);
    }

    /// `Constant(result, RESTYPE)`; a type that does not have the value gets
    /// no constant.
    #[test]
    fn a_link_constant_has_the_type_of_its_variable() {
        let constant = |concretetype: LowLevelType, value| {
            let v = Variable::new();
            v.set_concretetype(Some(concretetype.clone()));
            let LinkArg::Const(c) = constant_arg(&v, &Known::Value(value))? else {
                panic!("a constant");
            };
            assert_eq!(c.concretetype, Some(concretetype));
            Some(c.value.clone())
        };
        let long = constant(LowLevelType::SignedLongLong, ConstValue::Int(-3));
        assert_eq!(long, Some(ConstValue::Int(-3)));
        let LowLevelType::Number(uchar) = &*rffi::UCHAR else {
            unreachable!()
        };
        let byte = constant((*rffi::UCHAR).clone(), ConstValue::UInt(3));
        assert_eq!(byte, Some(rint_new(uchar._type, 3).unwrap()));
        assert_eq!(constant(LowLevelType::Float, ConstValue::Int(3)), None);
    }

    /// `lltype.enforce(UCHAR, 400)` raises, so the block and its links do not
    /// get different values for the sum.
    #[test]
    fn a_result_of_another_type_is_not_folded() {
        let sum_is_known = |concretetype: Option<LowLevelType>| {
            let mut graph = FunctionGraph::new("sum");
            let entry = graph.startblock;
            let operand = push(&mut graph, entry, OpKind::ConstUInt(200));
            let sum = binop("add", &operand, &operand, ValueType::Unsigned);
            let sum = push(&mut graph, entry, sum);
            sum.set_concretetype(concretetype);
            known_constants(&graph).get(&sum).cloned()
        };
        let folded = Some(Known::Value(ConstValue::UInt(400)));
        assert_eq!(sum_is_known(None), folded);
        assert_eq!(sum_is_known(Some(LowLevelType::Unsigned)), folded);
        // The int bank of the front.
        assert_eq!(sum_is_known(Some(LowLevelType::Signed)), folded);
        assert_eq!(sum_is_known(Some((*rffi::UCHAR).clone())), None);
    }

    /// `same_as [Constant(3, UCHAR)]` keeps the type.  No operation here does,
    /// so the constant stays on the links, and nothing is folded by it: a sum
    /// of two `r_uchar` wraps at 8 bits.
    #[test]
    fn a_constant_of_a_narrow_type_stays_on_the_link() {
        let passes = |constant: Constant| {
            let mut graph = FunctionGraph::new("passes");
            graph.block_mut(graph.returnblock).inputargs.clear();
            let (user, user_args) = graph.create_block_with_arg_vars(1);
            let v = &user_args[0];
            let sum = push(&mut graph, user, binop("add", v, v, ValueType::Unsigned));
            let (last, _) = graph.create_block_with_arg_vars(1);
            push(&mut graph, last, effect());
            graph.set_goto(user, last, vec![sum]);
            graph.set_goto(last, graph.returnblock, vec![]);
            let entry = graph.startblock;
            let passed = push(&mut graph, entry, effect());
            graph.set_goto(entry, user, vec![passed]);
            graph.block_mut(entry).exits[0].args = vec![LinkArg::from(constant)];
            constant_fold_graph(&mut graph)
        };
        let word = |concretetype| Constant::with_concretetype(ConstValue::UInt(200), concretetype);
        assert!(passes(word(LowLevelType::Unsigned)));
        // `r_ulonglong is r_uint` on a 64-bit word only.
        let long = word(LowLevelType::UnsignedLongLong);
        assert_eq!(foldable_for(&long, 8), Some(ConstValue::UInt(200)));
        assert_eq!(foldable_for(&long, 4), None);
        let LowLevelType::Number(uchar) = &*rffi::UCHAR else {
            unreachable!()
        };
        let byte = rint_new(uchar._type, 200).unwrap();
        assert!(!passes(Constant::with_concretetype(
            byte,
            (*rffi::UCHAR).clone()
        )));
    }

    /// Two arms pass a pointer to a join that tests it for null: the first one
    /// passes a null, the other one `second`.  The join passes the pointer and
    /// the null it is compared with to a block for each outcome.  Returns the
    /// graph, the arms, the join, and its targets for a null and another
    /// pointer.
    ///
    /// `alias` is a `same_as` or `cast_pointer` of the pointer, tested instead;
    /// the targets read that result when the flag is set.
    fn null_test_below(
        is_none: bool,
        second: OpKind,
        alias: Option<(&str, bool)>,
    ) -> (FunctionGraph, [BlockId; 2], BlockId, [BlockId; 2]) {
        let mut graph = FunctionGraph::new("null_test_below");
        let entry = graph.startblock;
        let flag = graph.alloc_value_var();
        graph.push_inputarg_var(entry, flag.clone());
        graph.block_mut(graph.returnblock).inputargs.clear();
        let arms = [graph.create_block(), graph.create_block()];
        let (join, join_args) = graph.create_block_with_arg_vars(1);
        graph.set_branch(entry, flag, arms[0], vec![], arms[1], vec![]);
        for (arm, kind) in arms.into_iter().zip([OpKind::ConstRefNull, second]) {
            let pointer = push(&mut graph, arm, kind);
            graph.set_goto(arm, join, vec![pointer]);
        }
        let pointer = &join_args[0];
        let tested = match alias {
            Some((op, _)) => push(
                &mut graph,
                join,
                OpKind::UnaryOp {
                    op: op.into(),
                    operand: pointer.clone(),
                    result_ty: ValueType::Ref(None),
                },
            ),
            None => pointer.clone(),
        };
        let null = push(&mut graph, join, OpKind::ConstNone);
        let is_null = if is_none {
            let test = binop("is_", &tested, &null, ValueType::Int);
            push(&mut graph, join, test)
        } else {
            let nonzero = push(&mut graph, join, truth(&tested));
            let no = push(&mut graph, join, OpKind::ConstBool(false));
            let test = binop("eq", &nonzero, &no, ValueType::Int);
            push(&mut graph, join, test)
        };
        let targets = [(); 2].map(|()| {
            let (target, args) = graph.create_block_with_arg_vars(2);
            for arg in &args {
                let read = binop("is_", arg, arg, ValueType::Int);
                push(&mut graph, target, read);
                push(&mut graph, target, effect());
            }
            graph.set_goto(target, graph.returnblock, vec![]);
            target
        });
        let passed_ptr = match alias {
            Some((_, true)) => tested,
            _ => pointer.clone(),
        };
        let passed = vec![passed_ptr, null];
        graph.set_branch(
            join,
            is_null,
            targets[0],
            passed.clone(),
            targets[1],
            passed,
        );
        (graph, arms, join, targets)
    }

    fn target_of(graph: &FunctionGraph, block: BlockId) -> BlockId {
        graph.block(block).exits[0].target
    }

    /// `ptr_iszero(nullptr(T))` is folded, and the null stays the Variable that
    /// has its type.  The part behind the test defines its own operand `None`.
    #[test]
    fn a_link_that_passes_a_null_goes_past_the_test_of_it() {
        for is_none in [false, true] {
            let pointer = OpKind::input("p", ValueType::Ref(None));
            let (mut graph, arms, join, targets) = null_test_below(is_none, pointer, None);
            assert!(constant_fold_graph(&mut graph));
            assert!(is_ssi(&graph));
            let behind = target_of(&graph, arms[0]);
            assert_ne!(behind, join);
            assert_eq!(target_of(&graph, arms[1]), join);
            let null = graph.block(arms[0]).operations[0].result.clone().unwrap();
            let args = &graph.block(arms[0]).exits[0].args;
            assert!(args.contains(&LinkArg::Value(null)));
            assert_eq!(
                graph.block(arms[0]).operations[0].kind,
                OpKind::ConstRefNull
            );
            let mut reached = vec![behind];
            while let [link] = graph.block(*reached.last().unwrap()).exits.as_slice() {
                reached.push(link.target);
            }
            assert!(!reached.contains(&targets[1]), "{reached:?}");
        }
    }

    /// `q = same_as(p)` or `cast_pointer(p)`, then a test of `q`.  The targets
    /// read `p`.  The arm that passes a null does not reach the other target.
    #[test]
    fn a_null_alias_on_one_link_decides_the_test() {
        for alias in ["same_as", "cast_pointer"] {
            for is_none in [false, true] {
                let pointer = OpKind::input("p", ValueType::Ref(None));
                let (mut graph, arms, join, targets) =
                    null_test_below(is_none, pointer, Some((alias, false)));
                assert!(constant_fold_graph(&mut graph));
                assert!(is_ssi(&graph));
                let behind = target_of(&graph, arms[0]);
                assert_ne!(behind, join);
                assert_eq!(target_of(&graph, arms[1]), join);
                let mut reached = vec![behind];
                while let [link] = graph.block(*reached.last().unwrap()).exits.as_slice() {
                    reached.push(link.target);
                }
                assert!(!reached.contains(&targets[1]), "{reached:?}");
            }
        }
    }

    /// The targets read `q`.  A `same_as` passes the null the arm defined; a
    /// `cast_pointer` has no operand, so that arm stays at the join.
    #[test]
    fn a_null_alias_read_below_is_passed_as_the_operand() {
        for is_none in [false, true] {
            let pointer = OpKind::input("p", ValueType::Ref(None));
            let (mut graph, arms, join, targets) =
                null_test_below(is_none, pointer.clone(), Some(("same_as", true)));
            assert!(constant_fold_graph(&mut graph));
            assert!(is_ssi(&graph));
            let behind = target_of(&graph, arms[0]);
            assert_ne!(behind, join);
            assert_eq!(target_of(&graph, arms[1]), join);
            let mut reached = vec![behind];
            while let [link] = graph.block(*reached.last().unwrap()).exits.as_slice() {
                reached.push(link.target);
            }
            assert!(!reached.contains(&targets[1]), "{reached:?}");
            let null = graph.block(arms[0]).operations[0].result.clone().unwrap();
            let args = &graph.block(arms[0]).exits[0].args;
            assert!(args.contains(&LinkArg::Value(null)));

            let (mut graph, arms, join, _) =
                null_test_below(is_none, pointer, Some(("cast_pointer", true)));
            constant_fold_graph(&mut graph);
            assert_eq!(target_of(&graph, arms[0]), join);
            assert!(is_ssi(&graph));
        }
    }

    /// Every link passes a null: the test is folded in the block, whose inputarg
    /// stays for its type.
    #[test]
    fn a_null_on_every_link_decides_the_test_and_keeps_the_inputarg() {
        for is_none in [false, true] {
            let null = OpKind::Call {
                target: crate::model::CallTarget::function_path(["core", "ptr", "null_mut"]),
                args: vec![],
                result_ty: ValueType::Ref(None),
            };
            let (mut graph, _, _, targets) = null_test_below(is_none, null, None);
            assert!(constant_fold_graph(&mut graph));
            assert!(is_ssi(&graph));
            let reached = iterblocks_of_all_entries(&graph);
            assert!(!reached.contains(&targets[1]));
            assert_eq!(graph.block(targets[0]).inputargs.len(), 2);
        }
    }

    /// The definition of a null stays when a fold leaves it unread.
    #[test]
    fn a_fold_leaves_the_definition_of_a_null() {
        let mut graph = FunctionGraph::new("unread_null");
        let entry = graph.startblock;
        push(&mut graph, entry, OpKind::ConstRefNull);
        let one = push(&mut graph, entry, OpKind::ConstInt(1));
        let sum = binop("add", &one, &one, ValueType::Int);
        let sum = push(&mut graph, entry, sum);
        graph.set_goto(entry, graph.returnblock, vec![sum]);
        assert!(constant_fold_graph(&mut graph));
        let [null] = graph.block(entry).operations.as_slice() else {
            panic!("{}", graph.dump());
        };
        assert_eq!(null.kind, OpKind::ConstRefNull);
    }

    /// A null that no operation tests changes nothing.
    #[test]
    fn a_null_without_a_test_leaves_the_graph() {
        let mut graph = FunctionGraph::new("no_test");
        graph.block_mut(graph.returnblock).inputargs.clear();
        let entry = graph.startblock;
        let null = push(&mut graph, entry, OpKind::ConstRefNull);
        push(&mut graph, entry, OpKind::ConstRefNull);
        let (next, _) = graph.create_block_with_arg_vars(1);
        push(&mut graph, next, effect());
        graph.set_goto(entry, next, vec![null]);
        graph.set_goto(next, graph.returnblock, vec![]);
        assert!(!constant_fold_graph(&mut graph));
        assert_eq!(graph.block(entry).operations.len(), 2);
    }

    /// A pointer that is not null, or not known, is not folded.
    #[test]
    fn only_a_null_is_known() {
        let (null, none) = (ConstValue::None, ConstValue::None);
        assert_eq!(
            fold_binary("is_", null.clone(), none.clone()),
            Some(ConstValue::Bool(true))
        );
        assert_eq!(fold_binary("eq", null.clone(), none), None);
        assert_eq!(fold_binary("is_", null.clone(), ConstValue::Int(0)), None);
        assert_eq!(fold_unary("neg", null), None);
        let pointer = OpKind::input("p", ValueType::Ref(None));
        let (mut graph, ..) = null_test_below(true, pointer.clone(), None);
        let entry = graph.startblock;
        let pointer = push(&mut graph, entry, pointer);
        assert_eq!(known_constants(&graph).get(&pointer), None);
    }
}
