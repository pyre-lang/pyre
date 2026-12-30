//! The JIT-visible TAIL of an operator that post-processes a dunder's result,
//! as a resume level of its own.
//!
//! `crate::ctor_continuation` solves this for `descr_call`; read its module
//! doc first, because the mechanism, the register discipline and the
//! "entered only by resume" contract are identical.  This module generalises
//! it from one operator to a table of them.
//!
//! The defect it answers: a fold that inlines an app-level dunder under an
//! operator is sound only while the operator's result IS the callee's return
//! value.  `a[k]` through `__getitem__`, `GET_ITER` through `__iter__` and a
//! property's `fget` are identity, so they need nothing.  `len(o)` is not —
//! `operation.py len` is
//!
//!   1. `w_res = space._len(w_obj)`        (the `__len__` call),
//!   2. `w_index = space.index(w_res)`,
//!   3. `space._check_len_result(w_index)` (>= 0, and it fits a machine word),
//!   4. answer `space.newint` of that machine length.
//!
//! The fold emits 2-4 into the TRACE, and a guard failure inside the inlined
//! `__len__` never reaches them: `BhFrame::call_result_reg` is
//! `code[position - 1]`, so `_setup_return_value_r` (`blackhole.py`) writes
//! the callee's raw return straight into the result register of the CALLER's
//! `len` residual, and the caller resumes at `call.next_pc` — past the whole
//! operator.  `len(o)` then answers `-1` instead of raising `ValueError`, and
//! `True` instead of `1`.
//!
//! Upstream has no such gap because `len` is an ordinary graph on the
//! framestack, so `capture_resumedata` (`pyjitpl.py`) hands it over with
//! everything else and the chained blackhole simply runs steps 2-4.  Pyre's
//! walker recognises the operator at the opcode instead of entering that
//! graph, exactly as `try_walker_inline_type_call` recognises `C(...)`, so
//! the tail has to be spelled out:
//!
//! ```text
//!   0:          inline_call_r_r <placeholder> -> dunder_result
//!   resume_pc:  -live-                        [r0 live — post-return GuardClass / GuardTrue]
//!               residual_call_r_r  bh_len_tail(dunder_result) -> answer
//!               -live-                        [answer live]
//!               ref_return         answer
//! ```
//!
//! The second `-live-` is the resume coordinate of the residual's exception
//! guard. `pyjitpl.py MIFrame.execute_varargs` writes the answer before
//! capturing this guard. Its liveness must include that answer because a later
//! guard may share this snapshot and resume the successful return here.
//!
//! Every tail's resume `-live-` names r0 so a post-return guard can resume
//! here with the dunder result already in the pending-return slot
//! (`descroperation.py format` `isinstance_w`, `len` `_check_len_result`,
//! `is_true` bool-ness). An in-dunder abort still fills that slot through
//! `_setup_return_value_r` (`blackhole.py`).
//!
//! FuncRun's callee can raise an error the level has to handle, so a
//! `catch_exception` follows its resume `-live-`:
//!
//! ```text
//!   0:          inline_call_r_r <placeholder> -> r0
//!   resume_pc:  -live-                        [r0, r1 = w_func, r2 = scope_w]
//!               catch_exception    handler
//!               residual_call_r_r  bh_funcrun_tail(r1, r2) -> r0
//!               -live-                        [r0]
//!               ref_return         r0
//!   handler:    last_exc_value     -> r0
//!               residual_call_r_r  bh_funcrun_argerr(r1, r0) -> r0
//!               -live-                        [r0]
//!               ref_return         r0
//! ```
//!
//! `bh_funcrun_argerr` always raises, so the handler's `ref_return` is never
//! reached.
//!
//! Getattr has no call on the normal path. A returned value is the answer; an
//! exception goes to the handler, which runs `__getattr__` for an
//! AttributeError and names the receiver and attribute in one that leaves:
//!
//! ```text
//!   0:          inline_call_r_r <placeholder> -> r0
//!   resume_pc:  -live-                        [r0, r1 = (w_obj, w_name[, w_hook])]
//!               catch_exception    handler
//!               ref_return         r0
//!   handler:    last_exc_value     -> r0
//!               residual_call_r_r  bh_getattr_except(r1, r0) -> r0
//!               -live-                        [r0]
//!               ref_return         r0
//! ```
//!
//! GetattrHook is `descroperation.py get_and_call_function` after `space.get`
//! of a `__getattr__` hook, under `getattr`. The returned object is called
//! with the name. An exception of either one goes out with the receiver and
//! the name. Two frames are left and this level stands for both:
//!
//! ```text
//!   0:          inline_call_r_r <placeholder> -> r0
//!   resume_pc:  -live-                        [r0, r1 = (w_obj, w_name[, w_hook])]
//!               catch_exception    handler
//!               residual_call_r_r  bh_getattr_hook_tail(r0, r1) -> r0
//!               -live-                        [r0]
//!               ref_return         r0
//!   handler:    last_exc_value     -> r0
//!               residual_call_r_r  bh_getattr_except(r1, r0) -> r0
//!               -live-                        [r0]
//!               ref_return         r0
//! ```
//!
//! Pushed as a paused parent level under the caller (`InlineFrame::parents`,
//! outermost-first), so the chain is `caller -> tail -> __len__ -> ...` and
//! the tail keeps its own depth when the dunder body inlines a callee of its
//! own.  The never-decoded `inline_call` exists only so `code[position - 1]`
//! names the register the finished dunder's return lands in; its callee
//! operand is a placeholder because the instruction never executes and the
//! real callee varies per class while this jitcode is shared.
//!
//! The tail's own `ref_return` then feeds the CALLER's `call_result_reg` —
//! the `len` residual's destination — with the operator's finished answer,
//! which is what makes the deopt observationally identical to never having
//! inlined anything.
//!
//! CONVERGENCE PATH: the same as `ctor_continuation`'s.  Entering
//! `builtins::builtin_len`'s generated jitcode as an ordinary callee frame,
//! with the `__len__` call inlined at the `get_and_call_function` inside it,
//! makes steps 2-4 that graph's own jitcode and deletes this module.  Format
//! is the same gap for `descroperation.py format`: `bh_format_tail` stays
//! until the walker can enter that generated graph.  TypeCallNew is the
//! same gap for `typeobject.py descr_call` after `__new__`: `bh_type_call_new_tail`
//! stays until the walker can enter that generated graph.  BinopLast is the
//! same gap for `descroperation.py binop_impl` after the last-arm
//! `_invoke_binop`: `bh_binop_last_tail` stays until the walker can enter
//! that generated graph.  Bool is the same gap for `descroperation.py
//! contains` and `abstractinst.py object_isinstance_allow_override`: `bh_bool_tail`
//! stays until the walker can enter those generated graphs.  FuncRun is the
//! same gap for `pycode.py PyCode.funcrun`: it stays until the walker can
//! enter `call::funcrun_obj`'s generated graph, with `parse_into_scope` below
//! it and the callee's own frame above it.  Getattr stays until the walker can
//! enter `getattr`'s own graph.  GetattrHook stays until the walker can enter
//! `getattr`'s own graph.  The blocker is
//! documented on `try_walker_orthodox_descent`: a mid-descent decline does
//! not rewind an effect the sub-walk already executed.

use crate::PyJitCode;
use crate::memo::Memo;
use majit_metainterp::jitcode::{JitCallArg, JitCodeBuilder};

/// Which operator tail a level plays.
///
/// One variant per `(operator, result bank)` pair, because the level's
/// closing `*_return` has to match the bank of the caller's own call-result
/// register — `_setup_return_value_i` and `_setup_return_value_r` write
/// different banks of the same frame.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum OperatorTail {
    /// `descroperation.py len`: `space.index` then `_check_len_result` over
    /// what `__len__` returned, answering the `space.index` box.
    Len,
    /// `descroperation.py is_true` after `__bool__`: the bool object becomes
    /// the int `opcode_ops::truth_value` leaves in the Truth residual.
    Truth,
    /// `descroperation.py format` after `__format__`: the returned box must
    /// be a `str` (or subclass); anything else is a TypeError, and a str
    /// subclass keeps its identity.
    Format,
    /// `typeobject.py descr_call` after `call_obj_args(w_newfunc, ...)`:
    /// `__init__` on `type(w_newobject)` when `isinstance_w(w_newobject, self)`.
    TypeCallNew,
    /// `descroperation.py binop_impl` after the last-arm `_invoke_binop`:
    /// NotImplemented becomes the unsupported-operand TypeError.
    BinopLast,
    /// `descroperation.py contains` after `__contains__` and `abstractinst.py
    /// object_isinstance_allow_override` after `__instancecheck__`:
    /// `space.is_true` of what the dunder returned, answered as a bool object.
    Bool,
    /// `argument.py _match_signature` returned into a call of a Python
    /// function. Two frames are left, and this level stands for both:
    /// `Arguments.parse_into_scope`, whose `except ArgErr` adds the function
    /// name to a shape error, and `PyCode.funcrun`, which runs the bound
    /// frame (`init_cells`, `frame.run`).
    ///
    /// It retires when the walker enters `call::funcrun_obj`'s graph instead
    /// of `_match_signature`'s.
    FuncRun,
    /// `descroperation.py getattr` after the accessor: a returned value is the
    /// answer; an exception goes to the handler, which runs `__getattr__` for
    /// an AttributeError and names the receiver and attribute in one that
    /// leaves.
    Getattr,
    /// `descroperation.py get_and_call_function` after `space.get` of a
    /// `__getattr__` hook, under `getattr`. The returned object is called
    /// with the name. An exception of either one goes out with the receiver
    /// and the name. Two frames are left and this level stands for both.
    GetattrHook,
}

impl OperatorTail {
    const ALL: [OperatorTail; 9] = [
        OperatorTail::Len,
        OperatorTail::Truth,
        OperatorTail::Format,
        OperatorTail::TypeCallNew,
        OperatorTail::BinopLast,
        OperatorTail::Bool,
        OperatorTail::FuncRun,
        OperatorTail::Getattr,
        OperatorTail::GetattrHook,
    ];

    fn slot(self) -> usize {
        match self {
            OperatorTail::Len => 0,
            OperatorTail::Truth => 1,
            OperatorTail::Format => 2,
            OperatorTail::TypeCallNew => 3,
            OperatorTail::BinopLast => 4,
            OperatorTail::Bool => 5,
            OperatorTail::FuncRun => 6,
            OperatorTail::Getattr => 7,
            OperatorTail::GetattrHook => 8,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            OperatorTail::Len => "len_tail",
            OperatorTail::Truth => "truth_bool_tail",
            OperatorTail::Format => "format_tail",
            OperatorTail::TypeCallNew => "type_call_new_tail",
            OperatorTail::BinopLast => "binop_last_tail",
            OperatorTail::Bool => "bool_tail",
            OperatorTail::FuncRun => "funcrun_tail",
            OperatorTail::Getattr => "getattr_tail",
            OperatorTail::GetattrHook => "getattr_hook_tail",
        }
    }

    /// Refs the resume `-live-` names next to the returned value in r0. In r1:
    /// Format's formatted value, TypeCallNew's `(w_type, *args)` tuple,
    /// BinopLast's `(lhs, rhs, w_op_tag)` operand tuple, Getattr's
    /// `(w_obj, w_name[, w_hook])` lookup tuple, GetattrHook's same tuple
    /// (the GetattrHook tuple never has a `w_hook`). In r1 and r2: FuncRun's
    /// function and its scope array. In r3: the function's code, read before
    /// the arguments are bound.
    pub(crate) fn extra_refs(self) -> usize {
        match self {
            OperatorTail::Len | OperatorTail::Truth | OperatorTail::Bool => 0,
            OperatorTail::Format
            | OperatorTail::TypeCallNew
            | OperatorTail::BinopLast
            | OperatorTail::Getattr
            | OperatorTail::GetattrHook => 1,
            OperatorTail::FuncRun => 3,
        }
    }

    /// Argument registers of the tail's helper. FuncRun does not read r0: the
    /// matcher's return says only that the scope is bound. Getattr has no call
    /// on the normal path. GetattrHook calls the bound object with the name.
    fn call_args(self) -> &'static [u16] {
        match self {
            OperatorTail::Len | OperatorTail::Truth | OperatorTail::Bool => &[DUNDER_RESULT_REG],
            OperatorTail::Format
            | OperatorTail::TypeCallNew
            | OperatorTail::BinopLast
            | OperatorTail::GetattrHook => &[DUNDER_RESULT_REG, RECEIVER_REG],
            OperatorTail::FuncRun => &[RECEIVER_REG, SCOPE_REG, CODE_REG],
            OperatorTail::Getattr => &[],
        }
    }

    /// The helper the level runs when its callee raised, with
    /// [`RECEIVER_REG`] and the exception as arguments, and its effects.
    /// FuncRun's helper always raises, and so does GetattrHook's, whose
    /// tuple never has a `w_hook`; Getattr's may return the answer of
    /// `__getattr__`.
    pub(crate) fn except_call(self) -> Option<(i64, majit_ir::EffectInfo)> {
        match self {
            OperatorTail::FuncRun => {
                let helper = pyre_interpreter::residual_word_addr!(2, bh_funcrun_argerr) as i64;
                Some((helper, can_raise_effect()))
            }
            OperatorTail::Getattr | OperatorTail::GetattrHook => {
                let helper = pyre_interpreter::residual_word_addr!(2, bh_getattr_except) as i64;
                Some((helper, majit_ir::EffectInfo::MOST_GENERAL))
            }
            _ => None,
        }
    }

    /// The host function the level's residual call runs, or `None` when the
    /// level has no call on the normal path.
    pub(crate) fn tail_call(self) -> Option<i64> {
        match self {
            OperatorTail::Len => Some(pyre_interpreter::residual_word_addr!(1, bh_len_tail) as i64),
            OperatorTail::Truth => {
                Some(pyre_interpreter::residual_word_addr!(1, bh_truth_bool_tail) as i64)
            }
            OperatorTail::Format => {
                Some(pyre_interpreter::residual_word_addr!(2, bh_format_tail) as i64)
            }
            OperatorTail::TypeCallNew => {
                Some(pyre_interpreter::residual_word_addr!(2, bh_type_call_new_tail) as i64)
            }
            OperatorTail::BinopLast => {
                Some(pyre_interpreter::residual_word_addr!(2, bh_binop_last_tail) as i64)
            }
            OperatorTail::Bool => {
                Some(pyre_interpreter::residual_word_addr!(1, bh_bool_tail) as i64)
            }
            OperatorTail::FuncRun => {
                Some(pyre_interpreter::residual_word_addr!(3, bh_funcrun_tail) as i64)
            }
            OperatorTail::GetattrHook => {
                Some(pyre_interpreter::residual_word_addr!(2, bh_getattr_hook_tail) as i64)
            }
            OperatorTail::Getattr => None,
        }
    }

    /// The result bank the level's `*_return` and the caller's call-result
    /// register share.
    pub(crate) fn result_bank(self) -> char {
        match self {
            OperatorTail::Truth => 'i',
            _ => 'r',
        }
    }

    /// `call.py getcalldescr`: the effects of the tail's helper call. An
    /// initializer, `DescrOperation.len`'s `index`, `is_true`'s `__bool__` or
    /// `__len__` (`descroperation.py`) and the function `PyCode.funcrun` runs
    /// can call arbitrary Python. These tails can
    /// force frames and read or write any field, as
    /// `CallControl.getcalldescr`'s random-effects analysis records.
    /// Getattr has no call on the normal path. GetattrHook calls the bound
    /// object. The other tails only validate their result or raise an error.
    pub(crate) fn effect_info(self) -> majit_ir::EffectInfo {
        match self {
            OperatorTail::Len
            | OperatorTail::TypeCallNew
            | OperatorTail::Bool
            | OperatorTail::FuncRun
            | OperatorTail::Getattr
            | OperatorTail::GetattrHook => majit_ir::EffectInfo::MOST_GENERAL,
            _ => can_raise_effect(),
        }
    }
}

/// `call.py getcalldescr` for a helper that builds and raises an error, and
/// calls no Python.
fn can_raise_effect() -> majit_ir::EffectInfo {
    majit_ir::EffectInfo::new(
        majit_ir::ExtraEffect::CanRaise,
        majit_ir::OopSpecIndex::None,
    )
}

/// Where the inlined dunder's return lands when it leaves the blackhole
/// (`_setup_return_value_r` → `call_result_reg`). Resume `-live-` names
/// it so a post-return guard can carry the result already in this slot.
const DUNDER_RESULT_REG: u16 = 0;

/// Extra ref next to the dunder result. Format: the formatted value, so
/// `descroperation.py format` can build `%T.__format__() must return a str,
/// not %T`. TypeCallNew: the `(w_type, *args)` tuple `descr_call` keeps
/// across `__init__`. BinopLast: the `(lhs, rhs, w_op_tag)` tuple
/// `descroperation.py binop_impl` keeps for the unsupported-operand TypeError.
/// Getattr: the `(w_obj, w_name[, w_hook])` tuple `descroperation.py getattr`
/// keeps for `__getattr__` and `enrich_attribute_error`. GetattrHook: the same
/// tuple, always without a `w_hook`. FuncRun: the function being called.
const RECEIVER_REG: u16 = 1;

/// FuncRun's second extra ref: the array `_match_signature` binds the
/// arguments into (`fresh_frame.locals_cells_stack_w`).
const SCOPE_REG: u16 = 2;

/// FuncRun's code object. `pycode.py PyCode.funcrun` creates the frame before
/// it binds the arguments, and a keyword-only default lookup can run an
/// `__eq__` that assigns `func.__code__`.
const CODE_REG: u16 = 3;

/// The operator's finished answer, in whichever bank [`OperatorTail::result_bank`]
/// names.
const ANSWER_REG: u16 = 0;

/// Callee operand of the never-decoded `inline_call`.  See the module doc:
/// `_setup_return_value_r` only reads the last operand as the dest register.
const PLACEHOLDER_CALLEE: u16 = 0;

/// Live ref colors at the resume `-live-`, in the order `boxes` stores them.
fn resume_live_r(tail: OperatorTail) -> &'static [u8] {
    &[
        DUNDER_RESULT_REG as u8,
        RECEIVER_REG as u8,
        SCOPE_REG as u8,
        CODE_REG as u8,
    ][..1 + tail.extra_refs()]
}

/// `operation.py len` after `_len`: `space.index` on what `__len__` returned,
/// then `_check_len_result` on that, and the machine length re-boxed.
///
/// The re-box is the operator's, not a convenience: `builtins.rs builtin_len`
/// answers `w_int_new(space.len_w(obj))`, so `len()` is an exact `int` even
/// where `__len__` returned a `bool`.
///
/// A refusal publishes through `ResidualError::publish_residual`
/// (`jit_publish_residual_error`): `BH_LAST_EXC_VALUE` for the blackhole
/// handler and the compiled `GUARD_NO_EXCEPTION` cell. The return is the
/// residual ABI's zero; the handler does not read it.
pub extern "C" fn bh_len_tail(w_res: pyre_object::PyObjectRef) -> i64 {
    match pyre_interpreter::baseobjspace::len_result_tail(w_res) {
        Ok(length) => pyre_object::w_int_new(length) as i64,
        Err(err) => {
            use majit_ir::helper_fnaddr::ResidualError;
            err.publish_residual();
            0
        }
    }
}

/// `descroperation.py is_true` after `get_and_call_function` of `__bool__`.
///
/// `w_False` and `w_True` are the only bool instances, so they become 0 and
/// 1. Any other box is the TypeError `bool_must_return_bool` builds. The
/// Truth residual's result bank is int (`opcode_ops::truth_value`); a guard
/// inside the inlined `__bool__` resumes here so that int, not the raw bool
/// object, is what the caller's result register receives.
pub extern "C" fn bh_truth_bool_tail(w_res: pyre_object::PyObjectRef) -> i64 {
    if !w_res.is_null() && unsafe { pyre_object::is_bool(w_res) } {
        return unsafe { pyre_object::w_bool_get_value(w_res) } as i64;
    }
    pyre_interpreter::bool_must_return_bool_jit_abi(w_res)
}

/// `space.is_true` on what `__contains__` or `__instancecheck__` returned,
/// answered as `w_True` / `w_False`.
///
/// The dunder may return any object, so the truth value can run its
/// `__bool__` / `__len__` and raise.
pub extern "C" fn bh_bool_tail(w_res: pyre_object::PyObjectRef) -> i64 {
    match pyre_interpreter::baseobjspace::is_true(w_res) {
        Ok(value) => pyre_object::w_bool_from(value) as i64,
        Err(err) => {
            use majit_ir::helper_fnaddr::ResidualError;
            err.publish_residual();
            0
        }
    }
}

/// `descroperation.py format` after `get_and_call_function` of `__format__`.
///
/// `isinstance_w(w_res, w_unicode)` keeps a str subclass's identity; any
/// other box is the TypeError `call_format_dispatch_w` builds. A guard
/// inside the inlined `__format__` resumes here so that check, not the raw
/// dunder return, is what the FORMAT_WITH_SPEC result register receives.
/// `receiver` is the formatted value, the `self` of the inlined `__format__`.
pub extern "C" fn bh_format_tail(
    w_res: pyre_object::PyObjectRef,
    receiver: pyre_object::PyObjectRef,
) -> i64 {
    if !w_res.is_null() && unsafe { pyre_object::is_str(w_res) } {
        return w_res as i64;
    }
    let err = pyre_interpreter::type_methods::format_must_return_str(receiver, w_res);
    use majit_ir::helper_fnaddr::ResidualError;
    err.publish_residual();
    0
}

/// `typeobject.py descr_call` after `__new__` has already returned.
///
/// `w_call` is the tuple `(w_type, *args)`. The tail never re-enters
/// `__new__`: it only runs `type_call_init_after_new`. A guard inside the
/// inlined `__new__`, and a post-return class pin that fails, resume here
/// with the `__new__` result already in r0. A post-return keep check that
/// fails at trace time records this helper as a residual call instead.
pub extern "C" fn bh_type_call_new_tail(
    w_newobject: pyre_object::PyObjectRef,
    w_call: pyre_object::PyObjectRef,
) -> i64 {
    if w_call.is_null() || unsafe { !pyre_object::is_tuple(w_call) } {
        return w_newobject as i64;
    }
    let items = unsafe { pyre_object::w_tuple_items_copy_as_vec(w_call) };
    let Some((w_type, args)) = items.split_first() else {
        return w_newobject as i64;
    };
    match pyre_interpreter::call::type_call_init_after_new(*w_type, w_newobject, args) {
        Ok(value) => value as i64,
        Err(err) => {
            use majit_ir::helper_fnaddr::ResidualError;
            err.publish_residual();
            0
        }
    }
}

/// `descroperation.py binop_impl` after the last-arm `_invoke_binop`.
///
/// `w_operands` is the tuple `(lhs, rhs, w_op_tag)`. The tail never re-enters
/// the dunder: NotImplemented becomes the unsupported-operand TypeError, and
/// any other box is the operator's result.
pub extern "C" fn bh_binop_last_tail(
    w_res: pyre_object::PyObjectRef,
    w_operands: pyre_object::PyObjectRef,
) -> i64 {
    if !std::ptr::eq(w_res, pyre_object::special::w_not_implemented()) {
        return w_res as i64;
    }
    if w_operands.is_null() || unsafe { !pyre_object::is_tuple(w_operands) } {
        return w_res as i64;
    }
    let items = unsafe { pyre_object::w_tuple_items_copy_as_vec(w_operands) };
    if items.len() != 3 {
        return w_res as i64;
    }
    let lhs = items[0];
    let rhs = items[1];
    let w_op_tag = items[2];
    if unsafe { !pyre_object::is_int(w_op_tag) } {
        return w_res as i64;
    }
    let tag = unsafe { pyre_object::w_int_get_value(w_op_tag) };
    let Some(op) = pyre_interpreter::runtime_ops::binary_op_from_tag(tag) else {
        return w_res as i64;
    };
    let err =
        pyre_interpreter::objspace::descroperation::binop_last_arm_not_implemented(op, lhs, rhs);
    use majit_ir::helper_fnaddr::ResidualError;
    err.publish_residual();
    0
}

/// `pycode.py PyCode.funcrun` after `args.parse_into_scope(...)`: run the
/// function's frame over the bound scope.
///
/// `scope_w` is the array `_match_signature` filled. The binder sizes it for
/// every local, and only the first `signature.scope_length()` items are
/// arguments. The rest are unbound locals.
pub extern "C" fn bh_funcrun_tail(
    w_func: pyre_object::PyObjectRef,
    scope_w: pyre_object::PyObjectRef,
    w_code: pyre_object::PyObjectRef,
) -> i64 {
    use pyre_object::object_array::{ItemsBlock, items_block_capacity, items_block_items_base};
    let scope = scope_w as *mut ItemsBlock;
    // SAFETY: the level's r2 and r3 are the scope array and the code the
    // binder was entered with.
    let args = unsafe {
        let scope_length = (*pyre_interpreter::w_code_signature(w_code)).scope_length();
        std::slice::from_raw_parts(items_block_items_base(scope), items_block_capacity(scope))
            [..scope_length]
            .to_vec()
    };
    let execution_context = pyre_interpreter::call::getexecutioncontext();
    match pyre_interpreter::call::call_user_function_resolved(
        execution_context,
        w_func,
        w_code,
        &args,
    ) {
        Ok(value) => value as i64,
        Err(err) => {
            use majit_ir::helper_fnaddr::ResidualError;
            err.publish_residual();
            0
        }
    }
}

/// `argument.py parse_into_scope` `except ArgErr`
/// ([`pyre_interpreter::call::funcrun_except_arg_err`]).
pub extern "C" fn bh_funcrun_argerr(
    w_func: pyre_object::PyObjectRef,
    exc: pyre_object::PyObjectRef,
) -> i64 {
    use majit_ir::helper_fnaddr::ResidualError;
    let err = pyre_interpreter::PyError::from_raw(exc);
    pyre_interpreter::call::funcrun_except_arg_err(w_func, err).publish_residual();
    0
}

/// `descroperation.py getattr` after the accessor: a returned value is the
/// answer; an exception goes to the handler, which runs `__getattr__` for an
/// AttributeError and names the receiver and attribute in one that leaves.
pub extern "C" fn bh_getattr_except(
    w_lookup: pyre_object::PyObjectRef,
    exc: pyre_object::PyObjectRef,
) -> i64 {
    use majit_ir::helper_fnaddr::ResidualError;
    if w_lookup.is_null() || unsafe { !pyre_object::is_tuple(w_lookup) } {
        pyre_interpreter::PyError::from_raw(exc).publish_residual();
        return 0;
    }
    let items = unsafe { pyre_object::w_tuple_items_copy_as_vec(w_lookup) };
    if !matches!(items.len(), 2 | 3) {
        pyre_interpreter::PyError::from_raw(exc).publish_residual();
        return 0;
    }
    let w_obj = items[0];
    let w_name = items[1];
    let w_hook = items.get(2).copied().unwrap_or(pyre_object::PY_NULL);
    let err = pyre_interpreter::PyError::from_raw(exc);
    match pyre_interpreter::baseobjspace::getattr_except(w_obj, w_hook, w_name, err) {
        Ok(v) => v as i64,
        Err(err) => {
            err.publish_residual();
            0
        }
    }
}

/// `descroperation.py get_and_call_function` after `space.get` of a
/// `__getattr__` hook, under `getattr`. The returned object is called with
/// the name. An exception of either one goes out with the receiver and the
/// name.
pub extern "C" fn bh_getattr_hook_tail(
    w_impl: pyre_object::PyObjectRef,
    w_lookup: pyre_object::PyObjectRef,
) -> i64 {
    if w_lookup.is_null() || unsafe { !pyre_object::is_tuple(w_lookup) } {
        return w_impl as i64;
    }
    let items = unsafe { pyre_object::w_tuple_items_copy_as_vec(w_lookup) };
    if !matches!(items.len(), 2 | 3) {
        return w_impl as i64;
    }
    match pyre_interpreter::baseobjspace::getattr_hook_after_get(w_impl, items[0], items[1]) {
        Ok(value) => value as i64,
        Err(err) => {
            use majit_ir::helper_fnaddr::ResidualError;
            err.publish_residual();
            0
        }
    }
}

static LEVELS: [Memo<Option<(i32, usize, usize)>>; OperatorTail::ALL.len()] =
    [const { Memo::new() }; OperatorTail::ALL.len()];

#[cfg(test)]
pub(crate) fn prepare_test_levels() {
    for tail in OperatorTail::ALL {
        let _ = level(tail);
    }
}

/// `(jitcode index, resume pc, after-call live pc)` of `tail`'s shared level,
/// built on first use.
///
/// The third word is the residual's exception-guard `-live-`, the coordinate
/// a raising tail helper resumes at. Getattr has no call on the normal path,
/// so that word is the handler's own after-call `-live-`: it is the only call
/// of the level.
fn level(tail: OperatorTail) -> Option<(i32, usize, usize)> {
    // A second thread may build the level too. Its jitcode stays in the table
    // without a user: every caller gets the level that was stored first.
    *LEVELS[tail.slot()].get_or_init(|| build(tail))
}

/// The jitcode index of `tail`'s level, or `None` when it could not be built.
pub(crate) fn jitcode_index(tail: OperatorTail) -> Option<i32> {
    level(tail).map(|(index, _, _)| index)
}

/// The byte offset `tail`'s resume section must name.
pub(crate) fn resume_pc(tail: OperatorTail) -> Option<usize> {
    level(tail).map(|(_, pc, _)| pc)
}

/// The residual's exception-guard `-live-`, immediately after the tail helper,
/// or after the handler's helper when the level has no call on the normal path.
pub(crate) fn after_call_pc(tail: OperatorTail) -> Option<usize> {
    level(tail).map(|(_, _, pc)| pc)
}

/// Whether `index` names an installed level, WITHOUT building one.
///
/// A reader that only asks "is this resumed level a tail?" must not be the
/// thing that mints it: [`level`] installs a jitcode into
/// `MetaInterpStaticData.jitcodes`, so calling it from a decode path would
/// append that slot in every process that ever decodes a resume section,
/// shifting the index space for programs that never inline a dunder.
pub(crate) fn is_installed_level(index: i32) -> bool {
    LEVELS
        .iter()
        .any(|slot| matches!(slot.get(), Some(Some((installed, _, _))) if *installed == index))
}

fn ref_call_args(regs: &[u16]) -> Vec<JitCallArg> {
    regs.iter()
        .map(|&reg| JitCallArg {
            kind: majit_metainterp::jitcode::JitArgKind::Ref,
            reg,
        })
        .collect()
}

fn build(tail: OperatorTail) -> Option<(i32, usize, usize)> {
    let mut builder = JitCodeBuilder::new();
    builder.set_name(tail.name());

    // Never decoded; present so `_setup_return_value_r` can read
    // `code[position-1]` as the dest register. See the module doc.
    // The extra refs are arguments here so the shared jitcode allocates
    // their registers; the instruction never runs. The callee slots are
    // positional (`bhimpl_inline_call_*`).
    let inline_args = &[(RECEIVER_REG, 0), (SCOPE_REG, 1), (CODE_REG, 2)][..tail.extra_refs()];
    builder.inline_call_r_r(PLACEHOLDER_CALLEE, inline_args, Some(DUNDER_RESULT_REG));

    let resume_pc = builder.current_pos();
    // `-live-` operands are 2-byte offsets into the ONE shared
    // `MetaInterpStaticData.liveness_info` pool (`pyjitpl.py`), so the triple
    // is interned there rather than in a private assembler buffer.
    //
    // A post-return guard (`GuardClass` / nonnegative `GuardTrue`) resumes
    // HERE with the dunder result already in r0, so that register is live
    // at the resume `-live-`. Format also keeps r1 live, the formatted
    // value `descroperation.py format` names in the TypeError. TypeCallNew
    // keeps r1 live, the `(w_type, *args)` tuple `descr_call` names for
    // `__init__`. BinopLast keeps r1 live, the `(lhs, rhs, w_op_tag)` tuple
    // `descroperation.py binop_impl` names for the unsupported-operand
    // TypeError. Getattr keeps r1 live, the `(w_obj, w_name[, w_hook])` tuple
    // `descroperation.py getattr` names for `__getattr__` and
    // `enrich_attribute_error`. GetattrHook keeps the same r1 live; the
    // GetattrHook tuple never has a `w_hook`. FuncRun keeps r1 to r3 live, the function,
    // its scope and its code, for the call and the handler. An in-dunder abort
    // still fills r0 through `_setup_return_value_r` (`blackhole.py`). The
    // residual's trailing `-live-` keeps its answer for the return:
    // `MIFrame.make_result_of_lastop` writes it before `generate_guard`
    // captures resumedata (pyjitpl.py).
    let live_at_resume = crate::state::intern_liveness(&[], resume_live_r(tail), &[])?;
    let live_patch = builder.live_placeholder();
    builder.patch_live_offset(live_patch, live_at_resume);

    // `blackhole.py handle_exception_in_frame` looks for the handler right
    // after the resume `-live-`.
    let except_call = tail.except_call();
    let handler = except_call.as_ref().map(|_| {
        let label = builder.new_label();
        builder.catch_exception(label);
        label
    });

    let mut after_call_pc = None;
    if let Some(funcptr) = tail.tail_call() {
        let result_type = tail.result_bank();
        let args = ref_call_args(tail.call_args());
        let calldescr = majit_jitcode::codewriter::jitcode::BhCallDescr {
            // Len / Truth / Bool: one `Ref` argument, the box the dunder returned.
            // Format: that box and the formatted receiver (`descroperation.py
            // format`). TypeCallNew: that box and the `(w_type, *args)` tuple
            // (`typeobject.py descr_call`). BinopLast: that box and the
            // `(lhs, rhs, w_op_tag)` tuple (`descroperation.py binop_impl`).
            // GetattrHook: that box and the `(w_obj, w_name[, w_hook])` tuple
            // (`descroperation.py get_and_call_function` under `getattr`;
            // the GetattrHook tuple never has a `w_hook`).
            // FuncRun: the function, the scope array and the code
            // (`pycode.py funcrun`).
            // The result bank is the caller's own call-result register.
            arg_classes: "r".repeat(args.len()),
            result_type,
            extra_info: tail.effect_info(),
            ..Default::default()
        };
        match result_type {
            'r' => {
                builder
                    .residual_call_ref_canonical_typed_args(funcptr, &args, calldescr, ANSWER_REG);
                after_call_pc = Some(builder.current_pos());
                let after_call = builder.live_placeholder();
                let live_answer = crate::state::intern_liveness(&[], &[ANSWER_REG as u8], &[])?;
                builder.patch_live_offset(after_call, live_answer);
                builder.ref_return(ANSWER_REG);
            }
            'i' => {
                builder
                    .residual_call_int_canonical_typed_args(funcptr, &args, calldescr, ANSWER_REG);
                after_call_pc = Some(builder.current_pos());
                let after_call = builder.live_placeholder();
                let live_answer = crate::state::intern_liveness(&[ANSWER_REG as u8], &[], &[])?;
                builder.patch_live_offset(after_call, live_answer);
                builder.int_return(ANSWER_REG);
            }
            _ => return None,
        }
    } else {
        builder.ref_return(DUNDER_RESULT_REG);
    }

    if let Some(((funcptr, extra_info), label)) = except_call.zip(handler) {
        builder.mark_label(label);
        builder.last_exc_value(ANSWER_REG);
        let calldescr = majit_jitcode::codewriter::jitcode::BhCallDescr {
            arg_classes: "rr".to_string(),
            result_type: 'r',
            extra_info,
            ..Default::default()
        };
        let args = ref_call_args(&[RECEIVER_REG, ANSWER_REG]);
        builder.residual_call_ref_canonical_typed_args(funcptr, &args, calldescr, ANSWER_REG);
        let handler_after_call_pc = builder.current_pos();
        let after_call = builder.live_placeholder();
        let live_answer = crate::state::intern_liveness(&[], &[ANSWER_REG as u8], &[])?;
        builder.patch_live_offset(after_call, live_answer);
        builder.ref_return(ANSWER_REG);
        if after_call_pc.is_none() {
            after_call_pc = Some(handler_after_call_pc);
        }
    }
    let after_call_pc = after_call_pc?;

    // `try_finish` carries the builder's own `startpoints`, which every emit
    // helper above has already populated through `start_instr`.  The set is
    // every instruction start, not just the addressable ones: `run_inner`
    // asserts membership on EVERY dispatched position under
    // `jit_strict_mode`, so narrowing it would panic at the first op after
    // the resume anchor.
    let jitcode = builder.try_finish()?;

    let payload = std::sync::Arc::new(PyJitCode::from_core_degenerate(
        std::sync::Arc::new(jitcode),
        std::ptr::null(),
        /* has_abort */ false,
    ));
    let index = crate::state::install_codeless_jitcode(payload);
    Some((index, resume_pc, after_call_pc))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn residual_guard_liveness_keeps_the_returned_answer() {
        let _test_gil = crate::TestGilGuard::acquire();
        for tail in OperatorTail::ALL {
            let (index, _, after_call_pc) = level(tail).expect("tail jitcode");
            let banks = crate::state::frame_liveness_reg_indices_by_bank_from_pc(
                index,
                after_call_pc as i32,
            );
            match tail.result_bank() {
                'r' => {
                    assert_eq!(banks.ref_, vec![u32::from(ANSWER_REG)]);
                    assert!(banks.int.is_empty());
                }
                'i' => {
                    assert_eq!(banks.int, vec![u32::from(ANSWER_REG)]);
                    assert!(banks.ref_.is_empty());
                }
                _ => unreachable!(),
            }
            assert!(banks.float.is_empty());
        }
    }

    /// The anchor must sit immediately behind the complete `inline_call`, so
    /// `_setup_return_value_r` can read `code[position-1]` as the dest.
    #[test]
    fn every_anchor_sits_behind_its_inline_call_return_tail() {
        let _test_gil = crate::TestGilGuard::acquire();
        for tail in OperatorTail::ALL {
            let Some((index, resume_pc, after_call_pc)) = level(tail) else {
                continue;
            };
            let payload = crate::state::pyjitcode_for_jitcode_index(index)
                .expect("the tail was just installed at this index");
            let code = payload.jitcode.code.as_slice();
            assert!(
                resume_pc >= 3,
                "{tail:?}: no room for the call header and its return register",
            );
            assert_eq!(
                code[resume_pc - 1] as u16,
                DUNDER_RESULT_REG,
                "{tail:?}: the last operand is the dunder's result register",
            );
            assert_eq!(
                code[resume_pc],
                crate::state::op_live(),
                "{tail:?}: the resume position must be the `-live-` anchor itself",
            );
            assert!(
                after_call_pc > resume_pc,
                "{tail:?}: the residual's exception-guard `-live-` follows resume",
            );
            assert_eq!(
                code[after_call_pc],
                crate::state::op_live(),
                "{tail:?}: the after-call position must be the residual's `-live-`",
            );
            let startpoints = payload
                .jitcode
                .startpoints
                .as_ref()
                .expect("the builder records one startpoint per emitted instruction");
            assert!(
                startpoints.contains(&resume_pc),
                "{tail:?}: the anchor must be addressable as a resume coordinate",
            );
            assert!(
                startpoints.contains(&after_call_pc),
                "{tail:?}: the after-call `-live-` must be addressable as a resume coordinate",
            );
            // `run_inner` asserts membership on every dispatched position,
            // not only the entry one: `inline_call`, `-live-`,
            // `residual_call`, the guard's `-live-`, the return. A level with
            // a handler adds `catch_exception`, `last_exc_value` and the
            // handler's own call, `-live-` and return. Getattr has no call on
            // the normal path, so it is those handler ops without the tail
            // residual. GetattrHook has both the tail residual and the handler.
            let ops = match tail {
                OperatorTail::Getattr => 8,
                OperatorTail::FuncRun | OperatorTail::GetattrHook => 10,
                _ => 5,
            };
            assert_eq!(
                startpoints.len(),
                ops,
                "{tail:?}: startpoints must cover every op, got {startpoints:?}",
            );
        }
    }

    /// The generic paused-level loop resolves every parent's resume offset
    /// through `resolve_resume_pc_with_jitcode_pc`, so a tail must answer it
    /// like any other level — otherwise recording it as an ordinary parent
    /// aborts the guard with `GuardResumeCoordinateUnavailable`.
    #[test]
    fn every_anchor_resolves_as_an_ordinary_parent_resume_coordinate() {
        let _test_gil = crate::TestGilGuard::acquire();
        for tail in OperatorTail::ALL {
            let Some((index, resume_pc, after_call_pc)) = level(tail) else {
                continue;
            };
            let payload = crate::state::pyjitcode_for_jitcode_index(index)
                .expect("the tail was just installed at this index");
            assert!(
                payload
                    .jitcode
                    .can_decode_live_vars(resume_pc, crate::state::op_live()),
                "{tail:?}: the anchor must decode its live vars",
            );
            assert_eq!(
                payload
                    .resolve_resume_pc_with_jitcode_pc(resume_pc as i32, crate::state::op_live()),
                Some(resume_pc),
                "{tail:?}: the parent loop must resolve the anchor to itself",
            );
            assert!(
                payload
                    .jitcode
                    .can_decode_live_vars(after_call_pc, crate::state::op_live()),
                "{tail:?}: the after-call `-live-` must decode its live vars",
            );
            assert_eq!(
                payload.resolve_resume_pc_with_jitcode_pc(
                    after_call_pc as i32,
                    crate::state::op_live()
                ),
                Some(after_call_pc),
                "{tail:?}: the parent loop must resolve the after-call `-live-` to itself",
            );
        }
    }

    /// `blackhole.py handle_exception_in_frame` reads the handler behind the
    /// `-live-` the level resumes at. FuncRun, Getattr and GetattrHook handle
    /// an exception of their callee, and no level handles one of its own helper.
    #[test]
    fn funcrun_and_getattr_handle_an_exception_of_their_callee() {
        let _test_gil = crate::TestGilGuard::acquire();
        for tail in OperatorTail::ALL {
            let (index, resume_pc, after_call_pc) = level(tail).expect("tail jitcode");
            let payload = crate::state::pyjitcode_for_jitcode_index(index)
                .expect("the tail was just installed at this index");
            let code = payload.jitcode.code.as_slice();
            let handler = |pc: usize| crate::jitcode_dispatch::find_catch_for_exc_resume(code, pc);
            assert_eq!(
                handler(resume_pc).is_some(),
                matches!(
                    tail,
                    OperatorTail::FuncRun | OperatorTail::Getattr | OperatorTail::GetattrHook
                ),
                "{tail:?}: handler behind the resume `-live-`",
            );
            assert_eq!(handler(after_call_pc), None, "{tail:?}: after its own call");
        }
    }

    /// Every tail's resume `-live-` names r0 so a post-return guard can
    /// carry the dunder result. Format also names r1, the formatted
    /// receiver. TypeCallNew names r1, the `(w_type, *args)` tuple.
    /// BinopLast names r1, the `(lhs, rhs, w_op_tag)` operand tuple. Getattr
    /// names r1, the `(w_obj, w_name[, w_hook])` lookup tuple. GetattrHook names
    /// the same r1; the GetattrHook tuple never has a `w_hook`. FuncRun
    /// names r1 to r3, the function, its scope and its code. An in-dunder abort
    /// still fills r0 through `_setup_return_value_r`.
    #[test]
    fn every_resume_pc_liveness_names_the_dunder_result() {
        let _test_gil = crate::TestGilGuard::acquire();
        for tail in OperatorTail::ALL {
            let expected = crate::state::intern_liveness(&[], resume_live_r(tail), &[])
                .expect("resume liveness interned") as usize;
            let Some((index, resume_pc, _)) = level(tail) else {
                continue;
            };
            let payload = crate::state::pyjitcode_for_jitcode_index(index)
                .expect("the tail was just installed at this index");
            let offset = payload
                .jitcode
                .get_live_vars_info(resume_pc, crate::state::op_live());
            assert_eq!(
                offset, expected,
                "{tail:?}: resume-pc liveness must match the tail's live refs",
            );
        }
    }

    /// `len`'s two checks run on the resume path, and the `ValueError` a
    /// negative length owes reaches the channel the blackhole tests after a
    /// residual call.
    #[test]
    fn the_len_tail_applies_check_len_result() {
        let _test_gil = crate::TestGilGuard::acquire();
        pyre_interpreter::test_hooks::install_hash_hook();
        let cell = &majit_metainterp::blackhole::BH_LAST_EXC_VALUE;
        cell.with(|c| c.set(0));
        let answer = bh_len_tail(pyre_object::w_bool_from(true));
        assert_eq!(cell.with(|c| c.get()), 0, "a valid length must not raise");
        let answer = answer as pyre_object::PyObjectRef;
        assert!(
            unsafe { !pyre_object::is_bool(answer) },
            "`len()` re-boxes the machine length, so a `__len__` that answered              `True` still gives an exact int",
        );
        assert_eq!(
            unsafe { pyre_object::w_int_get_value(answer) },
            1,
            "the answer is the checked length",
        );

        bh_len_tail(pyre_object::w_int_new(-1));
        assert_ne!(
            cell.with(|c| c.get()),
            0,
            "a negative length must publish the ValueError where \
             `handler_residual_call_r_r` reads it",
        );
        cell.with(|c| c.set(0));
    }

    /// `__contains__` / `__instancecheck__` may return any object; the answer
    /// is its truth value as a bool object.
    #[test]
    fn the_bool_tail_answers_a_bool_object() {
        let _test_gil = crate::TestGilGuard::acquire();
        let cell = &majit_metainterp::blackhole::BH_LAST_EXC_VALUE;
        cell.with(|c| c.set(0));
        for (value, expected) in [
            (pyre_object::w_int_new(2), true),
            (pyre_object::w_int_new(0), false),
            (pyre_object::w_none(), false),
            (pyre_object::w_bool_from(true), true),
        ] {
            assert_eq!(
                bh_bool_tail(value) as pyre_object::PyObjectRef,
                pyre_object::w_bool_from(expected),
            );
        }
        assert_eq!(cell.with(|c| c.get()), 0);
    }

    /// `__bool__` answering `True` / `False` is 1 / 0. Anything else publishes
    /// the TypeError the Truth residual's exception guard reads.
    #[test]
    fn the_truth_bool_tail_requires_a_bool() {
        let _test_gil = crate::TestGilGuard::acquire();
        pyre_interpreter::test_hooks::install_hash_hook();
        let cell = &majit_metainterp::blackhole::BH_LAST_EXC_VALUE;
        cell.with(|c| c.set(0));
        assert_eq!(bh_truth_bool_tail(pyre_object::w_bool_from(true)), 1);
        assert_eq!(bh_truth_bool_tail(pyre_object::w_bool_from(false)), 0);
        assert_eq!(cell.with(|c| c.get()), 0, "a bool must not raise");

        assert_eq!(bh_truth_bool_tail(pyre_object::w_none()), 0);
        assert_ne!(
            cell.with(|c| c.get()),
            0,
            "a non-bool must publish the TypeError where the residual's \
             exception guard reads it",
        );
        cell.with(|c| c.set(0));
    }

    /// `__format__` answering a str is that box. Anything else publishes the
    /// TypeError the FORMAT_WITH_SPEC residual's exception guard reads.
    #[test]
    fn the_format_tail_requires_a_str() {
        let _test_gil = crate::TestGilGuard::acquire();
        pyre_interpreter::test_hooks::install_hash_hook();
        let cell = &majit_metainterp::blackhole::BH_LAST_EXC_VALUE;
        cell.with(|c| c.set(0));
        let receiver = pyre_object::w_int_new(0);
        let answer = bh_format_tail(pyre_object::w_str_new("s"), receiver);
        assert_eq!(cell.with(|c| c.get()), 0, "a str must not raise");
        let answer = answer as pyre_object::PyObjectRef;
        assert!(
            unsafe { pyre_object::is_str(answer) },
            "`format` hands the str box on, so a subclass keeps its type",
        );

        assert_eq!(bh_format_tail(pyre_object::w_int_new(42), receiver), 0);
        assert_ne!(
            cell.with(|c| c.get()),
            0,
            "a non-str must publish the TypeError where the residual's \
             exception guard reads it",
        );
        cell.with(|c| c.set(0));
    }

    /// An AttributeError that leaves the accessor gets `name` and `obj`. A
    /// ValueError leaves as the same object.
    #[test]
    fn the_getattr_handler_names_the_attribute_or_reraises() {
        let _test_gil = crate::TestGilGuard::acquire();
        pyre_interpreter::typedef::init_typeobjects();
        pyre_interpreter::test_hooks::install_hash_hook();
        let cell = &majit_metainterp::blackhole::BH_LAST_EXC_VALUE;
        cell.with(|c| c.set(0));

        let roots = pyre_object::gc_roots::push_roots();
        let w_obj = pyre_object::w_int_new(0);
        let w_name = pyre_object::w_str_new("attr");
        let base = pyre_object::gc_roots::pin_roots(&[w_obj, w_name]);
        let w_lookup = pyre_object::w_tuple_new_array_backed(vec![
            pyre_object::gc_roots::shadow_stack_get(base),
            pyre_object::gc_roots::shadow_stack_get(base + 1),
        ]);
        let lookup_slot = pyre_object::gc_roots::pin_roots(&[w_lookup]);

        let mut attr_err = pyre_interpreter::PyError::attribute_error("missing");
        let err_base = attr_err.pin(&roots);
        let instance = attr_err.to_exc_object();
        attr_err.reload(&roots, err_base);
        let inst_slot = pyre_object::gc_roots::pin_roots(&[instance]);
        let instance = pyre_object::gc_roots::shadow_stack_get(inst_slot);
        assert!(
            unsafe { pyre_object::interp_exceptions::w_exception_get_name(instance) }.is_null(),
            "the instance starts without a name",
        );
        assert!(
            unsafe { pyre_object::interp_exceptions::w_exception_get_attr_obj(instance) }.is_null(),
            "the instance starts without an obj",
        );
        let attr_raw = attr_err.as_raw() as pyre_object::PyObjectRef;
        assert_eq!(
            bh_getattr_except(
                pyre_object::gc_roots::shadow_stack_get(lookup_slot),
                attr_raw
            ),
            0
        );
        attr_err.reload(&roots, err_base);
        let published = cell.with(|c| c.get()) as pyre_object::PyObjectRef;
        assert_eq!(
            published,
            attr_err.as_raw() as pyre_object::PyObjectRef,
            "the helper publishes the same exception object",
        );
        let instance = pyre_object::gc_roots::shadow_stack_get(inst_slot);
        assert_eq!(
            unsafe { pyre_object::interp_exceptions::w_exception_get_name(instance) },
            pyre_object::gc_roots::shadow_stack_get(base + 1),
        );
        assert_eq!(
            unsafe { pyre_object::interp_exceptions::w_exception_get_attr_obj(instance) },
            pyre_object::gc_roots::shadow_stack_get(base),
        );

        cell.with(|c| c.set(0));
        let mut value_err = pyre_interpreter::PyError::value_error("bad");
        let value_base = value_err.pin(&roots);
        let _ = value_err.to_exc_object();
        value_err.reload(&roots, value_base);
        let value_raw = value_err.as_raw() as pyre_object::PyObjectRef;
        assert_eq!(
            bh_getattr_except(
                pyre_object::gc_roots::shadow_stack_get(lookup_slot),
                value_raw
            ),
            0
        );
        value_err.reload(&roots, value_base);
        let published = cell.with(|c| c.get()) as pyre_object::PyObjectRef;
        assert_eq!(
            published,
            value_err.as_raw() as pyre_object::PyObjectRef,
            "a ValueError leaves as the same object",
        );
        cell.with(|c| c.set(0));
    }

    /// `None` is a legal `__getattr__`. Length 3 carries that hook, and calling
    /// it raises TypeError instead of leaving the AttributeError.
    #[test]
    fn a_none_getattr_hook_is_called() {
        let _test_gil = crate::TestGilGuard::acquire();
        pyre_interpreter::typedef::init_typeobjects();
        pyre_interpreter::test_hooks::install_hash_hook();
        let cell = &majit_metainterp::blackhole::BH_LAST_EXC_VALUE;
        cell.with(|c| c.set(0));

        let roots = pyre_object::gc_roots::push_roots();
        let w_obj = pyre_object::w_int_new(0);
        let w_name = pyre_object::w_str_new("attr");
        let base = pyre_object::gc_roots::pin_roots(&[w_obj, w_name]);
        let w_lookup = pyre_object::w_tuple_new_array_backed(vec![
            pyre_object::gc_roots::shadow_stack_get(base),
            pyre_object::gc_roots::shadow_stack_get(base + 1),
            pyre_object::w_none(),
        ]);
        let lookup_slot = pyre_object::gc_roots::pin_roots(&[w_lookup]);

        let mut attr_err = pyre_interpreter::PyError::attribute_error("missing");
        let err_base = attr_err.pin(&roots);
        let _ = attr_err.to_exc_object();
        attr_err.reload(&roots, err_base);
        let attr_raw = attr_err.as_raw() as pyre_object::PyObjectRef;
        assert_eq!(
            bh_getattr_except(
                pyre_object::gc_roots::shadow_stack_get(lookup_slot),
                attr_raw
            ),
            0
        );
        let published = cell.with(|c| c.get()) as pyre_object::PyObjectRef;
        assert_ne!(published, attr_err.as_raw() as pyre_object::PyObjectRef,);
        assert_eq!(
            pyre_interpreter::PyError::from_raw(published).kind,
            pyre_interpreter::PyErrorKind::TypeError,
        );
        cell.with(|c| c.set(0));
    }

    /// A `w_impl` that is not callable publishes the TypeError the residual's
    /// exception guard reads, and returns 0.
    #[test]
    fn the_getattr_hook_tail_calls_the_bound_object() {
        let _test_gil = crate::TestGilGuard::acquire();
        pyre_interpreter::typedef::init_typeobjects();
        pyre_interpreter::test_hooks::install_hash_hook();
        let cell = &majit_metainterp::blackhole::BH_LAST_EXC_VALUE;
        cell.with(|c| c.set(0));

        let _roots = pyre_object::gc_roots::push_roots();
        let w_obj = pyre_object::w_int_new(0);
        let w_name = pyre_object::w_str_new("attr");
        let base = pyre_object::gc_roots::pin_roots(&[w_obj, w_name]);
        let w_lookup = pyre_object::w_tuple_new_array_backed(vec![
            pyre_object::gc_roots::shadow_stack_get(base),
            pyre_object::gc_roots::shadow_stack_get(base + 1),
        ]);
        let lookup_slot = pyre_object::gc_roots::pin_roots(&[w_lookup]);
        let impl_slot = pyre_object::gc_roots::pin_roots(&[pyre_object::w_int_new(0)]);
        assert_eq!(
            bh_getattr_hook_tail(
                pyre_object::gc_roots::shadow_stack_get(impl_slot),
                pyre_object::gc_roots::shadow_stack_get(lookup_slot),
            ),
            0
        );
        assert_ne!(
            cell.with(|c| c.get()),
            0,
            "a non-callable w_impl must publish where `handler_residual_call_r_r` reads it",
        );
        cell.with(|c| c.set(0));
    }
}
