//! Runtime side of `rpython/jit/codewriter/support.py`: the `_ll_*` helpers
//! `builtin_func_for_spec` names and a residual call executes.

/// RPython `support.py _ll_2_int_floordiv`: C-truncating
/// floor-division helper.  The upstream comment calls it "the reverse
/// of `rpython.rtyper.rint.ll_int_py_div()`" — i.e. given an input
/// pair `(x, y)` it returns the C-style truncated quotient
/// (rounds toward zero), which is the no-branch reverse of
/// [`crate::blackhole::ll_int_py_div`]'s Python-floor output.  The RPython body achieves
/// this by starting from Python-floor `x // y` (the source-level `//`
/// is floor in Python 2 / RPython) and adding `((x ^ y) >> 63 &
/// (r * y != x))` to flip negative-with-remainder cases back to
/// truncation.  In Rust, `i64.wrapping_div` is natively C-truncating,
/// so the helper reduces to a direct call.
///
/// The single-segment oopspec name registered with this helper is
/// `int_floordiv` (no `int.py_div` oopspec stamping — that route goes
/// through [`crate::blackhole::ll_int_py_div`] which carries `@jit.oopspec("int.py_div")`
/// upstream).  Pyre's `jtransform.rs` BinOp{floordiv, Int} arm
/// rewrites to a `CallResidual` to this helper without an
/// `OS_INT_PY_DIV` markup, matching `jtransform.py rewrite_op_int_floordiv = _do_builtin_call` route (a).
///
/// `extern "C"`: residual-call ABI parity — see [`crate::blackhole::ll_int_py_div`].
pub extern "C" fn _ll_2_int_floordiv(x: i64, y: i64) -> i64 {
    x.wrapping_div(y)
}

/// RPython `support.py _ll_2_int_mod`: C-truncating remainder
/// helper.  See [`_ll_2_int_floordiv`] for the no-branch-reverse
/// rationale.  In Rust, `i64.wrapping_rem` is natively C-truncating.
pub extern "C" fn _ll_2_int_mod(x: i64, y: i64) -> i64 {
    x.wrapping_rem(y)
}

/// `support.py _ll_1_llong_from_int`. A longlong is an integer in the C ABI
/// whatever its signedness, so the five helpers spell it `i64`.
pub extern "C" fn _ll_1_llong_from_int(x: isize) -> i64 {
    majit_ir::icf_identity!("jitcode::support::_ll_1_llong_from_int");
    x as i64
}

/// `support.py _ll_1_ullong_from_int`: the word is sign-extended first.
pub extern "C" fn _ll_1_ullong_from_int(x: isize) -> i64 {
    majit_ir::icf_identity!("jitcode::support::_ll_1_ullong_from_int");
    x as i64
}

/// `support.py _ll_1_llong_from_uint`: the word is zero-extended.
pub extern "C" fn _ll_1_llong_from_uint(x: isize) -> i64 {
    majit_ir::icf_identity!("jitcode::support::_ll_1_llong_from_uint");
    x as usize as i64
}

/// `support.py _ll_1_ullong_from_uint`.
pub extern "C" fn _ll_1_ullong_from_uint(x: isize) -> i64 {
    majit_ir::icf_identity!("jitcode::support::_ll_1_ullong_from_uint");
    x as usize as i64
}

/// `support.py _ll_1_llong_to_int`: the low word.
pub extern "C" fn _ll_1_llong_to_int(xll: i64) -> isize {
    majit_ir::icf_identity!("jitcode::support::_ll_1_llong_to_int");
    xll as isize
}

/// Residual-call ABI for [`crate::blackhole::cast_uint_to_float`]. `jtransform.py`
/// `rewrite_op_cast_uint_to_float = _do_builtin_call` residual-calls
/// `support.py _ll_1_cast_uint_to_float`.
pub extern "C" fn _ll_1_cast_uint_to_float(x: i64) -> f64 {
    crate::blackhole::cast_uint_to_float(x)
}

/// Residual-call ABI for [`crate::blackhole::cast_float_to_uint`]. `jtransform.py`
/// `rewrite_op_cast_float_to_uint = _do_builtin_call`.
pub extern "C" fn _ll_1_cast_float_to_uint(f: f64) -> i64 {
    crate::blackhole::cast_float_to_uint(f)
}

#[cfg(test)]
mod tests {
    #[test]
    fn _ll_2_int_floordiv_truncates_toward_zero_for_mixed_signs() {
        let _test_gil = crate::test_gil();
        // `(-7).wrapping_div(3) == -2` (C truncation toward zero), whereas
        // Python-floor `ll_int_py_div(-7, 3) == -3`.
        assert_eq!(super::_ll_2_int_floordiv(-7, 3), -2);
        assert_eq!(super::_ll_2_int_floordiv(7, -3), -2);
        assert_eq!(super::_ll_2_int_floordiv(-7, -3), 2);
        assert_eq!(crate::blackhole::ll_int_py_div(-7, 3), -3);
    }

    #[test]
    fn _ll_2_int_floordiv_matches_division_for_aligned_signs() {
        let _test_gil = crate::test_gil();
        assert_eq!(super::_ll_2_int_floordiv(7, 3), 2);
        assert_eq!(super::_ll_2_int_floordiv(9, 3), 3);
        assert_eq!(super::_ll_2_int_floordiv(-9, -3), 3);
    }

    #[test]
    fn _ll_2_int_mod_truncates_toward_zero_for_mixed_signs() {
        let _test_gil = crate::test_gil();
        // `(-7).wrapping_rem(3) == -1` (C truncation toward zero),
        // whereas Python-floor `ll_int_py_mod(-7, 3) == 2`.
        assert_eq!(super::_ll_2_int_mod(-7, 3), -1);
        assert_eq!(super::_ll_2_int_mod(7, -3), 1);
        assert_eq!(super::_ll_2_int_mod(-7, -3), -1);
        assert_eq!(crate::blackhole::ll_int_py_mod(-7, 3), 2);
    }

    #[test]
    fn _ll_2_int_mod_matches_remainder_for_aligned_signs() {
        let _test_gil = crate::test_gil();
        assert_eq!(super::_ll_2_int_mod(7, 3), 1);
        assert_eq!(super::_ll_2_int_mod(9, 3), 0);
        assert_eq!(super::_ll_2_int_mod(-9, -3), 0);
    }
}
