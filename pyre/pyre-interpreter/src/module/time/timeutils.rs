//! PyPy: `pypy/module/time/timeutils.py`.

use pyre_object::PyObjectRef;

pub const SECS_TO_NS: i64 = 1_000_000_000;
pub const MS_TO_NS: i64 = 1_000_000;
pub const US_TO_NS: i64 = 1_000;

/// `_PyTime_round_t`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Round {
    /// `_PyTime_ROUND_FLOOR`: toward minus infinity.
    Floor,
    /// `_PyTime_ROUND_CEILING`: toward plus infinity.
    Ceiling,
    /// `_PyTime_ROUND_TIMEOUT` (`_PyTime_ROUND_UP`): away from zero.
    Timeout,
}

/// `timestamp_w` — reduce seconds to an integer number of nanoseconds.
///
/// [3.15-spec] `_PyTime_FromSecondsObject` ↔ PyPy `timestamp_w` — an argument
/// with `__index__` is read through it before `__float__` is tried, a float is
/// rounded by the caller's mode, both overflows raise "timestamp out of range
/// for C PyTime_t" and NaN raises "Invalid value NaN (not a number)", where
/// PyPy takes `math.ceil`, unwraps with `bigint_w` and has its own messages;
/// evidence: v3.15.0 `Python/pytime.c` `pytime_from_object` and
/// `pytime_from_double`. `test_time.py`
/// `test_FromSecondsObject_float_overflow_message` asserts the float overflow
/// message; `parity_tests/time_sleep_timestamp_conversion_errors.py` asserts
/// the rest, for every caller, against the pinned oracle.
pub fn timestamp_w(w_secs: PyObjectRef, round: Round) -> Result<i64, crate::PyError> {
    timestamp_from_object(w_secs, round, SECS_TO_NS)
}

/// `_PyTime_FromMillisecondsObject`: `timestamp_w` of a number of
/// milliseconds.
pub fn timestamp_from_milliseconds_w(
    w_msecs: PyObjectRef,
    round: Round,
) -> Result<i64, crate::PyError> {
    timestamp_from_object(w_msecs, round, MS_TO_NS)
}

/// `pytime_overflow`.
fn pytime_overflow() -> crate::PyError {
    crate::PyError::overflow_error("timestamp out of range for C PyTime_t")
}

/// `pytime_from_object`.
fn timestamp_from_object(
    mut w_obj: PyObjectRef,
    round: Round,
    unit_to_ns: i64,
) -> Result<i64, crate::PyError> {
    if pyre_object::with_roots!(w_obj => unsafe { crate::builtins::index_check(w_obj) }) {
        // An OverflowError of `__index__` itself is replaced too.
        let value =
            match crate::baseobjspace::space_index(w_obj).and_then(crate::baseobjspace::int_w) {
                Ok(value) => value,
                Err(err) if err.kind == crate::PyErrorKind::OverflowError => {
                    return Err(pytime_overflow());
                }
                Err(err) => return Err(err),
            };
        return match value.checked_mul(unit_to_ns) {
            Some(ns) => Ok(ns),
            None => Err(pytime_overflow()),
        };
    }
    let value = crate::baseobjspace::float_w(w_obj)?;
    if value.is_nan() {
        return Err(crate::PyError::value_error(
            "Invalid value NaN (not a number)",
        ));
    }
    let scaled = value * unit_to_ns as f64;
    let up = match round {
        Round::Floor => false,
        Round::Ceiling => true,
        Round::Timeout => scaled >= 0.0,
    };
    let rounded = if up { scaled.ceil() } else { scaled.floor() };
    // `rarithmetic.ovfcheck_float_to_longlong` bounds.
    if !(-9223372036854776832.0..9223372036854775296.0).contains(&rounded) {
        return Err(pytime_overflow());
    }
    Ok(rounded as i64)
}

/// `pytime_divide`: a nanosecond count in units of `k` nanoseconds.
pub fn timestamp_divide(ns: i64, k: i64, round: Round) -> i64 {
    let quotient = ns / k;
    if ns % k == 0 {
        return quotient;
    }
    // The division truncated toward zero.
    match round {
        Round::Floor if ns < 0 => quotient - 1,
        Round::Ceiling if ns >= 0 => quotient + 1,
        Round::Timeout if ns < 0 => quotient - 1,
        Round::Timeout => quotient + 1,
        Round::Floor | Round::Ceiling => quotient,
    }
}

/// `_PyTime_AsTimeval`: `(tv_sec, tv_usec)` with `0 <= tv_usec < 10**6`.
pub fn timestamp_as_timeval(ns: i64, round: Round) -> (i64, i64) {
    let us = timestamp_divide(ns, US_TO_NS, round);
    (us.div_euclid(1_000_000), us.rem_euclid(1_000_000))
}

/// `_PyTime_AsTimespec`: `(tv_sec, tv_nsec)` with `0 <= tv_nsec < 10**9`.
pub fn timestamp_as_timespec(ns: i64) -> (i64, i64) {
    (ns.div_euclid(SECS_TO_NS), ns.rem_euclid(SECS_TO_NS))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounding_modes_differ_only_off_the_grid() {
        for (ns, floor, ceiling, timeout) in [
            (0, 0, 0, 0),
            (2000, 2, 2, 2),
            (-2000, -2, -2, -2),
            (1, 0, 1, 1),
            (-1, -1, 0, -1),
            (1999, 1, 2, 2),
            (-1999, -2, -1, -2),
        ] {
            assert_eq!(timestamp_divide(ns, US_TO_NS, Round::Floor), floor);
            assert_eq!(timestamp_divide(ns, US_TO_NS, Round::Ceiling), ceiling);
            assert_eq!(timestamp_divide(ns, US_TO_NS, Round::Timeout), timeout);
        }
        for ns in [i64::MIN, i64::MAX] {
            let us = timestamp_divide(ns, US_TO_NS, Round::Timeout);
            assert_eq!(us.unsigned_abs(), (i64::MAX / US_TO_NS) as u64 + 1);
        }
    }

    #[test]
    fn negative_timestamps_split_with_a_positive_fraction() {
        assert_eq!(timestamp_as_timeval(-1, Round::Timeout), (-1, 999_999));
        assert_eq!(timestamp_as_timeval(-1, Round::Ceiling), (0, 0));
        assert_eq!(timestamp_as_timeval(1, Round::Ceiling), (0, 1));
        assert_eq!(timestamp_as_timespec(-1), (-1, 999_999_999));
        assert_eq!(timestamp_as_timespec(1_500_000_000), (1, 500_000_000));
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_interpreter__module__time__timeutils.rs"
    ));
}
