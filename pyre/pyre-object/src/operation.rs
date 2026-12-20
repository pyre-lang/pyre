//! Two-argument `iter(callable, sentinel)` product
//! (`pypy/module/__builtin__/operation.py iter_sentinel`,
//! `Objects/iterobject.c calliterobject`).  Pyre's `iter` is
//! interpreter-native, so the result is a small native iterator object
//! rather than an app-level generator:
//!
//! ```text
//! __next__():
//!     if it_callable is NULL: raise StopIteration   # exhausted
//!     try:
//!         result = it_callable()
//!     except StopIteration:
//!         it_callable = NULL                         # latch exhausted
//!         raise
//!     if it_callable is NULL:                        # re-entrant exhaust
//!         raise StopIteration                        # discard result
//!     if it_sentinel == result:                      # rich __eq__
//!         it_callable = NULL                         # latch exhausted
//!         raise StopIteration
//!     return result
//! ```
//!
//! `callable` is set to `PY_NULL` once the sentinel has been seen or the
//! callable raises `StopIteration`, so a second `next()` keeps raising
//! `StopIteration` without re-invoking the callable.  The overloaded
//! `PY_NULL` latch doubles as the `_exhausted` flag of
//! `_CallableIterator` so a callable that re-enters and exhausts the
//! iterator causes the outer `next()` to discard its result.

use crate::pyobject::*;
use pyre_macros::pyre_class;

#[pyre_class("callable_iterator", static_name = "CALLABLE_ITERATOR")]
pub struct _CallableIterator {
    /// The zero-argument callable invoked on each `__next__`.  Set to
    /// `PY_NULL` once the sentinel has been returned, latching the
    /// iterator exhausted.
    pub callable: PyObjectRef,
    /// The sentinel value compared (via `__eq__`) against each call
    /// result; equality ends iteration.
    pub sentinel: PyObjectRef,
}

/// Allocate a `_CallableIterator` for `iter(callable, sentinel)`.
///
/// `malloc_typed_managed` with a constant type word lowers to
/// `new_with_vtable` plus field stores, and the block is collector-owned
/// so the registered `callable` / `sentinel` offsets are traced.
/// `try_gc_alloc` does not collect, so the two children stay at the
/// addresses copied into the payload; the write barrier after the store
/// is what later collections follow.
pub fn w_callable_iterator_new(callable: PyObjectRef, sentinel: PyObjectRef) -> PyObjectRef {
    crate::lltype::malloc_typed_managed(_CallableIterator {
        ob: PyObject {
            ob_type: &CALLABLE_ITERATOR_TYPE,
            w_class: get_instantiate(&CALLABLE_ITERATOR_TYPE),
        },
        callable,
        sentinel,
    }) as PyObjectRef
}

/// # Safety
/// `obj` must be a valid, non-null pointer to a `PyObject`.
#[inline]
pub unsafe fn is_callable_iterator(obj: PyObjectRef) -> bool {
    unsafe { py_type_check(obj, &CALLABLE_ITERATOR_TYPE) }
}

/// # Safety
/// `obj` must point to a valid `_CallableIterator`.
#[inline]
pub unsafe fn w_callable_iterator_get_callable(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const _CallableIterator)).callable }
}

/// # Safety
/// `obj` must point to a valid `_CallableIterator`.
#[inline]
pub unsafe fn w_callable_iterator_set_callable(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        (*(obj as *mut _CallableIterator)).callable = value;
        crate::gc_hook::try_gc_write_barrier(obj as crate::gc_hook::GCREF);
    }
}

/// # Safety
/// `obj` must point to a valid `_CallableIterator`.
#[inline]
pub unsafe fn w_callable_iterator_get_sentinel(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const _CallableIterator)).sentinel }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn w_callable_iterator_object_size_matches_descr() {
        // Auto-id `allocate_stable` (GC-managed): tid assigned at JIT init.
        assert_eq!(
            <_CallableIterator as crate::lltype::GcType>::SIZE,
            W_CALLABLE_ITERATOR_OBJECT_SIZE
        );
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_object__operation.rs"
    ));
}
