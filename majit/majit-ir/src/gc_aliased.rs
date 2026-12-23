//! Structs the collector reaches while one of their methods is running.
//!
//! RPython's collector traces `MetaInterp`, `History` and the resume memo as
//! ordinary GC objects, from a stack root, while their own methods sit on the
//! stack and allocate. The Rust structs have the same overlap: an extra-root
//! walker enters them by address during an allocation made under a `&mut` to
//! the same struct.

use std::marker::PhantomPinned;

/// Field that lets the collector access the enclosing struct during a `&mut`
/// borrow of it.
///
/// `&mut T` tells the compiler that nothing else touches `T` while the borrow
/// lives, so a field read before a collection may be reused after it. A `T`
/// that is not `Unpin` makes no such promise, and the field is loaded again.
///
/// The mark covers the bytes of the struct it is a field of. It does not cross
/// a `Box`, `Vec` or raw pointer, so every struct a walker enters on its own
/// needs one.
///
/// It does nothing for `&T`: an inline word the collector *rewrites* has to be
/// a `Cell` as well.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct GcAliased(PhantomPinned);

impl GcAliased {
    pub const fn new() -> Self {
        Self(PhantomPinned)
    }
}

/// Fail to compile when one of the types is `Unpin`.
#[macro_export]
macro_rules! assert_gc_aliased {
    ($($ty:ty),+ $(,)?) => {$(
        const _: fn() = || {
            // Two impls apply to an `Unpin` type, so the call is ambiguous.
            trait AmbiguousIfUnpin<A> {
                fn check() {}
            }
            impl<T: ?Sized> AmbiguousIfUnpin<()> for T {}
            struct IsUnpin;
            impl<T: ?Sized + Unpin> AmbiguousIfUnpin<IsUnpin> for T {}
            let _ = <$ty as AmbiguousIfUnpin<_>>::check;
        };
    )+};
}

#[cfg(test)]
mod tests {
    use super::GcAliased;

    struct Marked {
        _gc_aliased: GcAliased,
        root: usize,
    }

    crate::assert_gc_aliased!(GcAliased, Marked, Vec<Marked>, Option<Marked>);

    static SLOT: std::sync::atomic::AtomicPtr<Marked> =
        std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

    #[inline(never)]
    fn collect() {
        let slot = SLOT.load(std::sync::atomic::Ordering::Relaxed);
        // SAFETY: the test stores the address of a live `Marked`.
        unsafe { (*slot).root += 0x1000 };
    }

    #[inline(never)]
    fn read_across_collection(marked: &mut Marked) -> (usize, usize) {
        let before = marked.root;
        std::hint::black_box(collect as fn())();
        (before, marked.root)
    }

    #[test]
    fn a_marked_struct_is_reloaded_after_a_collection() {
        let marked = Box::into_raw(Box::new(Marked {
            _gc_aliased: GcAliased::new(),
            root: 0x4000,
        }));
        SLOT.store(marked, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: `marked` is live until the `Box::from_raw` below.
        let seen = read_across_collection(unsafe { &mut *marked });
        drop(unsafe { Box::from_raw(marked) });
        assert_eq!(seen, (0x4000, 0x5000));
    }
}
