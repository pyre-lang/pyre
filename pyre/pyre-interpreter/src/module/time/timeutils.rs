//! PyPy: `pypy/module/time/timeutils.py`.

use pyre_object::PyObjectRef;

pub const SECS_TO_NS: i64 = 1_000_000_000;

/// `timestamp_w` — reduce seconds to an integer number of nanoseconds.
///
/// [3.15-spec] `_PyTime_FromSecondsObject` with `_PyTime_ROUND_TIMEOUT` ↔ PyPy
/// `timestamp_w` — an argument with `__index__` is read through it before
/// `__float__` is tried, a float is rounded away from zero, both overflows
/// raise "timestamp out of range for C PyTime_t" and NaN raises "Invalid value
/// NaN (not a number)", where PyPy takes `math.ceil`, unwraps with `bigint_w`
/// and has its own messages; evidence: v3.15.0 `Python/pytime.c`
/// `pytime_from_object` and `pytime_from_double`. `test_time.py`
/// `test_FromSecondsObject_float_overflow_message` asserts the float overflow
/// message; `parity_tests/time_sleep_timestamp_conversion_errors.py` asserts
/// the rest against the pinned oracle.
pub fn timestamp_w(mut w_secs: PyObjectRef) -> Result<i64, crate::PyError> {
    let overflow = || crate::PyError::overflow_error("timestamp out of range for C PyTime_t");
    if pyre_object::with_roots!(w_secs => unsafe { crate::builtins::index_check(w_secs) }) {
        // An OverflowError of `__index__` itself is replaced too.
        return match crate::baseobjspace::space_index(w_secs).and_then(crate::baseobjspace::int_w) {
            Ok(secs) => secs.checked_mul(SECS_TO_NS).ok_or_else(overflow),
            Err(err) if err.kind == crate::PyErrorKind::OverflowError => Err(overflow()),
            Err(err) => Err(err),
        };
    }
    let secs = crate::baseobjspace::float_w(w_secs)?;
    if secs.is_nan() {
        return Err(crate::PyError::value_error(
            "Invalid value NaN (not a number)",
        ));
    }
    let scaled = secs * SECS_TO_NS as f64;
    let rounded = if scaled >= 0.0 {
        scaled.ceil()
    } else {
        scaled.floor()
    };
    // `rarithmetic.ovfcheck_float_to_longlong` bounds.
    if !(-9223372036854776832.0..9223372036854775296.0).contains(&rounded) {
        return Err(overflow());
    }
    Ok(rounded as i64)
}
