//! `rpython/rlib/rtimer.py`.
//!
//! Translated `read_timestamp` is the llop `ll_read_timestamp`. Here the
//! body stays behind `dont_look_inside` so `OnceLock` / `Instant` never
//! enter a subject graph.

use std::sync::OnceLock;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

/// The embedder's clock on wasm32, where `std::time` panics instead of
/// answering and nothing can block the thread.
#[cfg(target_arch = "wasm32")]
pub mod host_clock {
    use super::OnceLock;

    pub struct HostClock {
        /// Seconds since the unix epoch.
        pub wall_seconds: fn() -> f64,
        /// Nanoseconds on a clock that does not go backwards.
        pub monotonic_nanos: fn() -> i64,
        /// Block until this many nanoseconds have passed. An embedder that
        /// must not block its host returns at once, for `time.sleep` too.
        pub sleep_nanos: fn(u64),
    }

    static HOST_CLOCK: OnceLock<HostClock> = OnceLock::new();

    /// Only the first clock installed is kept.
    pub fn install(clock: HostClock) {
        HOST_CLOCK.get_or_init(|| clock);
    }

    /// Zero until a clock is installed.
    pub fn wall_seconds() -> f64 {
        HOST_CLOCK.get().map_or(0.0, |clock| (clock.wall_seconds)())
    }

    /// Zero until a clock is installed.
    pub fn monotonic_nanos() -> i64 {
        HOST_CLOCK
            .get()
            .map_or(0, |clock| (clock.monotonic_nanos)())
    }

    /// Returns at once until a clock is installed.
    pub fn sleep_nanos(nanos: u64) {
        if let Some(clock) = HOST_CLOCK.get() {
            (clock.sleep_nanos)(nanos);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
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
#[cfg(not(target_arch = "wasm32"))]
#[majit_macros::dont_look_inside]
pub fn read_timestamp() -> i64 {
    let elapsed = timestamp_clock().elapsed();
    let seconds = elapsed.as_secs().min(i64::MAX as u64 / 1_000_000_000) as i64;
    seconds * 1_000_000_000 + i64::from(elapsed.subsec_nanos())
}

/// `rtimer.read_timestamp`, from the embedder's clock.
#[cfg(target_arch = "wasm32")]
#[majit_macros::dont_look_inside]
pub fn read_timestamp() -> i64 {
    host_clock::monotonic_nanos()
}

/// `time.time()` for hosts without `rtime.time`.
#[cfg(target_arch = "wasm32")]
#[majit_macros::dont_look_inside]
pub fn read_real_time() -> f64 {
    host_clock::wall_seconds()
}

/// `time.time()` for hosts without `rtime.time`.
#[cfg(not(any(unix, target_arch = "wasm32")))]
#[majit_macros::dont_look_inside]
pub fn read_real_time() -> f64 {
    match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
        Ok(elapsed) => elapsed.as_secs_f64(),
        Err(before) => -before.duration().as_secs_f64(),
    }
}
