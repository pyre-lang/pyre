//! Port of `rpython/rlib/rstack.py` `stack_check` and of
//! `rpython/translator/c/src/stack.c`, for the recursions of the translator
//! over constants of any depth.

use std::cell::Cell;

/// `MAX_STACK_SIZE` (`translator/c/src/stack.h`), the initial `stack_length`.
/// `LL_stack_set_length_fraction` is not ported, so it is the only one.
const MAX_STACK_SIZE: usize = 3 << 18;

thread_local! {
    /// `pypy_threadlocal_s.stack_end`: the highest position seen in this
    /// thread, 0 before the first check.
    static STACK_END: Cell<usize> = const { Cell::new(0) };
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
    let end = STACK_END.get();
    if end.wrapping_sub(current) <= MAX_STACK_SIZE {
        return Ok(());
    }
    stack_check_slowpath(current, end)
}

/// `LL_stack_too_big_slowpath`: a position above `stack_end` revises it.
fn stack_check_slowpath(current: usize, end: usize) -> Result<(), StackOverflow> {
    if end != 0 && current.wrapping_sub(end) > MAX_STACK_SIZE {
        return Err(StackOverflow);
    }
    STACK_END.set(current);
    Ok(())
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
        assert!((1..=MAX_STACK_SIZE / 1024).contains(&first), "{first}");
        // The end of the stack belongs to the thread: a deeper start has less.
        #[inline(never)]
        fn deeper() -> usize {
            let frame = std::hint::black_box([0u8; MAX_STACK_SIZE / 2]);
            levels(0) + usize::from(frame[0])
        }
        assert!(deeper() < first);
        assert_eq!(stack_check(), Ok(()));
    }
}
