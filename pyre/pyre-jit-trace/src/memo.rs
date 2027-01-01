//! Lazily computed facts of a shared object.
//!
//! Every fact here depends only on the immutable body it describes, so two
//! threads that ask at the same time compute equal answers. A cell therefore
//! never makes a thread wait for another one's computation: both compute, and
//! the first answer stays. A waiting thread would count as running and hold up
//! a collection that the computing thread takes part in.

use std::marker::PhantomData;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

/// A fact that readers borrow.
pub(crate) struct Memo<T>(OnceLock<T>);

impl<T> Memo<T> {
    pub(crate) const fn new() -> Self {
        Self(OnceLock::new())
    }

    #[inline]
    pub(crate) fn get(&self) -> Option<&T> {
        self.0.get()
    }

    /// Store `value` unless an answer is already there.
    pub(crate) fn set(&self, value: T) {
        let _ = self.0.set(value);
    }

    /// `compute` may itself ask other facts, but not this one.
    #[inline]
    pub(crate) fn get_or_init(&self, compute: impl FnOnce() -> T) -> &T {
        if let Some(value) = self.0.get() {
            return value;
        }
        self.set(compute());
        self.0.get().expect("the fact was just stored")
    }
}

impl<T> Default for Memo<T> {
    fn default() -> Self {
        Self::new()
    }
}

/// A value that fits a byte. The encoding must not be 0, the empty cell.
pub(crate) trait MemoByte: Copy {
    fn encode(self) -> u8;
    fn decode(byte: u8) -> Self;
}

impl MemoByte for bool {
    fn encode(self) -> u8 {
        1 + u8::from(self)
    }

    fn decode(byte: u8) -> Self {
        byte == 2
    }
}

/// [`Memo`] of a flag, one byte wide: some bodies hold one per code byte.
pub(crate) struct ByteMemo<T>(AtomicU8, PhantomData<T>);

impl<T: MemoByte> ByteMemo<T> {
    pub(crate) const fn new() -> Self {
        Self(AtomicU8::new(0), PhantomData)
    }

    #[inline]
    pub(crate) fn peek(&self) -> Option<T> {
        let byte = self.0.load(Ordering::Relaxed);
        (byte != 0).then(|| T::decode(byte))
    }

    #[inline]
    pub(crate) fn get_or_init(&self, compute: impl FnOnce() -> T) -> T {
        // The byte is the whole answer, so no other memory has to be ordered.
        let byte = self.0.load(Ordering::Relaxed);
        if byte != 0 {
            return T::decode(byte);
        }
        let value = compute();
        self.0.store(value.encode(), Ordering::Relaxed);
        value
    }
}

impl<T: MemoByte> Default for ByteMemo<T> {
    fn default() -> Self {
        Self::new()
    }
}

/// A code position. The encoding `usize::MAX` leaves the cell empty.
pub(crate) trait MemoWord: Copy {
    fn encode(self) -> usize;
    fn decode(word: usize) -> Self;
}

impl MemoWord for usize {
    fn encode(self) -> usize {
        self
    }

    fn decode(word: usize) -> Self {
        word
    }
}

impl MemoWord for Option<usize> {
    fn encode(self) -> usize {
        const ABSENT: usize = usize::MAX - 1;
        debug_assert!(self.is_none_or(|pc| pc < ABSENT));
        self.unwrap_or(ABSENT)
    }

    fn decode(word: usize) -> Self {
        (word != usize::MAX - 1).then_some(word)
    }
}

/// [`Memo`] of a code position, one word wide.
pub(crate) struct WordMemo<T>(AtomicUsize, PhantomData<T>);

impl<T: MemoWord> WordMemo<T> {
    pub(crate) const fn new() -> Self {
        Self(AtomicUsize::new(usize::MAX), PhantomData)
    }

    #[inline]
    pub(crate) fn get_or_init(&self, compute: impl FnOnce() -> T) -> T {
        let word = self.0.load(Ordering::Relaxed);
        if word != usize::MAX {
            return T::decode(word);
        }
        let value = compute();
        self.0.store(value.encode(), Ordering::Relaxed);
        value
    }
}

impl<T: MemoWord> Default for WordMemo<T> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::{ByteMemo, Memo, WordMemo};

    #[test]
    fn a_memo_computes_once_and_keeps_the_first_answer() {
        let flag = ByteMemo::new();
        assert!(!flag.get_or_init(|| false));
        assert!(!flag.get_or_init(|| panic!("already answered")));

        for answer in [None, Some(0), Some(17)] {
            let pc = WordMemo::new();
            assert_eq!(pc.get_or_init(|| answer), answer);
            assert_eq!(pc.get_or_init(|| panic!("already answered")), answer);
        }

        let text = Memo::new();
        assert_eq!(text.get(), None);
        // Another thread answers while this one still computes.
        let first = text.get_or_init(|| {
            text.set("first".to_string());
            "second".to_string()
        });
        assert_eq!(first, "first");
    }
}
