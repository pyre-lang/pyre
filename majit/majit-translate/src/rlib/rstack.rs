//! Port of `rpython/rlib/rstack.py` and of
//! `rpython/translator/c/src/stack.{h,c}`, for the recursions of the
//! translator over constants of any depth.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicIsize, Ordering};

/// `MAX_STACK_SIZE` (`stack.h`). PowerPC and S390X have large frames.
const MAX_STACK_SIZE: isize = if cfg!(any(
    target_arch = "powerpc",
    target_arch = "powerpc64",
    target_arch = "s390x"
)) {
    11 << 18
} else {
    3 << 18
};

/// `rpy_stacktoobig.stack_length`, a `Signed` that the checks compare as an
/// `Unsigned`.
static STACK_LENGTH: AtomicIsize = AtomicIsize::new(MAX_STACK_SIZE);

thread_local! {
    /// `pypy_threadlocal_s.stack_end`: the highest position seen in this
    /// thread, 0 before the first check. `rpy_stacktoobig.stack_end` is a copy
    /// of it for the running thread, which only saves the thread-local load.
    static STACK_END: Cell<usize> = const { Cell::new(0) };

    /// `rpy_stacktoobig.report_error`. Under the GIL that is the flag of the
    /// running thread; threads run at the same time here.
    static REPORT_ERROR: Cell<bool> = const { Cell::new(true) };
}

/// `_StackOverflow` (`rlib/rstackovf.py`), a `RuntimeError`.
#[derive(Debug, PartialEq, Eq)]
pub struct StackOverflow;

/// `llop.stack_current`.
#[inline(never)]
fn stack_current() -> usize {
    let here = 0u8;
    std::ptr::from_ref(std::hint::black_box(&here)) as usize
}

/// `stack_check()`: raises when the current position is out of
/// `[end - length : end]`.
pub fn stack_check() -> Result<(), StackOverflow> {
    let current = stack_current();
    let ofs = STACK_END.get().wrapping_sub(current);
    if ofs <= STACK_LENGTH.load(Ordering::Relaxed) as usize {
        return Ok(());
    }
    if stack_too_big_slowpath(current) {
        return Err(StackOverflow);
    }
    Ok(())
}

/// `LL_stack_too_big_slowpath`.
fn stack_too_big_slowpath(current: usize) -> bool {
    let baseptr = STACK_END.get();
    let max_stack_size = STACK_LENGTH.load(Ordering::Relaxed) as usize;
    if baseptr != 0 {
        let diff = baseptr.wrapping_sub(current);
        if diff <= max_stack_size {
            return false;
        }
        // Closer than that above the base: the stack underflowed, and the
        // initial estimation of its base is revised.
        if diff.wrapping_neg() > max_stack_size {
            return REPORT_ERROR.get();
        }
    }
    STACK_END.set(current);
    false
}

/// `_stack_set_length_fraction`: `LL_stack_set_length_fraction`.
pub fn stack_set_length_fraction(fraction: f64) {
    let length = stack_length_for(fraction, stack_os_limit());
    STACK_LENGTH.store(length, Ordering::Relaxed);
    // Anchor the base now; it only moves upward.
    let current = stack_current();
    if current > STACK_END.get() {
        STACK_END.set(current);
    }
}

/// The length for `fraction`, clamped to three quarters of the stack of the
/// OS, so that the check fires before the guard page is reached.
fn stack_length_for(fraction: f64, os_limit: isize) -> isize {
    let length = (MAX_STACK_SIZE as f64 * fraction) as isize;
    if os_limit > 0 {
        length.min(os_limit - (os_limit >> 2))
    } else {
        length
    }
}

/// `_ll_stack_os_limit`: the size of the stack as the OS sees it, 0 if it is
/// unknown or unlimited.
fn stack_os_limit() -> isize {
    static CACHED: OnceLock<isize> = OnceLock::new();
    *CACHED.get_or_init(query_stack_os_limit)
}

#[cfg(windows)]
fn query_stack_os_limit() -> isize {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThreadStackLimits(low: *mut usize, high: *mut usize);
    }
    let (mut low, mut high) = (0usize, 0usize);
    unsafe { GetCurrentThreadStackLimits(&mut low, &mut high) };
    (high - low) as isize
}

#[cfg(unix)]
fn query_stack_os_limit() -> isize {
    let mut rl = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    match unsafe { libc::getrlimit(libc::RLIMIT_STACK, &mut rl) } {
        0 if rl.rlim_cur != libc::RLIM_INFINITY => rl.rlim_cur as isize,
        _ => 0,
    }
}

/// `_stack_criticalcode_start`: from here on the limit is ignored.
pub fn stack_criticalcode_start() {
    REPORT_ERROR.set(false);
}

/// `_stack_criticalcode_stop`.
pub fn stack_criticalcode_stop() {
    REPORT_ERROR.set(true);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stack_check_raises_past_the_stack_length() {
        fn levels(n: usize) -> usize {
            let frame = std::hint::black_box([0u8; 1024]);
            match stack_check() {
                Ok(()) if n < 1 << 16 => levels(n + 1) + usize::from(frame[0]),
                _ => n,
            }
        }
        let first = levels(0);
        assert!(
            (1..=MAX_STACK_SIZE as usize / 1024).contains(&first),
            "{first}"
        );
        // The end of the stack belongs to the thread: a deeper start has less.
        #[inline(never)]
        fn deeper() -> usize {
            let frame = std::hint::black_box([0u8; MAX_STACK_SIZE as usize / 2]);
            levels(0) + usize::from(frame[0])
        }
        assert!(deeper() < first);
        assert_eq!(stack_check(), Ok(()));
    }

    #[test]
    fn stack_check_does_not_raise_in_critical_code() {
        #[inline(never)]
        fn too_deep() -> Result<(), StackOverflow> {
            let frame = std::hint::black_box([0u8; MAX_STACK_SIZE as usize + 1024]);
            stack_check().map(|()| assert_eq!(frame[0], 0))
        }
        assert_eq!(stack_check(), Ok(()));
        assert_eq!(too_deep(), Err(StackOverflow));
        stack_criticalcode_start();
        assert_eq!(too_deep(), Ok(()));
        stack_criticalcode_stop();
        assert_eq!(too_deep(), Err(StackOverflow));
    }

    #[test]
    fn stack_length_is_clamped_to_the_stack_of_the_os() {
        assert_eq!(stack_length_for(0.5, 0), MAX_STACK_SIZE / 2);
        assert_eq!(stack_length_for(50.0, 0), MAX_STACK_SIZE * 50);
        assert_eq!(stack_length_for(50.0, 8 << 20), 6 << 20);
        assert_eq!(stack_length_for(1.0, 8 << 20), MAX_STACK_SIZE);
        assert_eq!(stack_length_for(-0.5, 8 << 20), -MAX_STACK_SIZE / 2);
        // The length is the one of every thread, so it is set to what it is.
        stack_set_length_fraction(1.0);
        assert_eq!(
            STACK_LENGTH.load(Ordering::Relaxed),
            stack_length_for(1.0, stack_os_limit())
        );
        assert_eq!(stack_check(), Ok(()));
    }
}
