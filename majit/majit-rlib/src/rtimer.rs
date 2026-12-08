//! `rpython/rlib/rtimer.py`.
//!
//! Translated `read_timestamp` is the llop `ll_read_timestamp`. Here the
//! body stays behind `dont_look_inside` so `OnceLock` / `Instant` never
//! enter a subject graph.

use std::sync::OnceLock;
use std::time::Instant;

fn timestamp_clock() -> &'static Instant {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now)
}

/// `rtimer.read_timestamp`.
///
/// Composed from the seconds/subsecond pair rather than `Duration::as_nanos`,
/// whose `u128` result the codewriter cannot give a kind to. The saturating
/// seconds term keeps the nanosecond product inside `i64` for the ~292 years
/// the type can name; past that the counter stops advancing rather than
/// wrapping into a negative interval.
#[majit_macros::dont_look_inside]
pub fn read_timestamp() -> i64 {
    let elapsed = timestamp_clock().elapsed();
    let seconds = elapsed.as_secs().min(i64::MAX as u64 / 1_000_000_000) as i64;
    seconds * 1_000_000_000 + i64::from(elapsed.subsec_nanos())
}

/// Fallback for hosts without `rtime.time`.
#[cfg(not(unix))]
#[majit_macros::dont_look_inside]
pub fn read_real_time() -> f64 {
    timestamp_clock().elapsed().as_secs_f64()
}
