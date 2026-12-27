//! RPython `rpython/rtyper/lltypesystem/llheap.py` parity module.
//!
//! Upstream `llheap.py` is the LLInterpreter-facing heap facade over
//! `lltype`, `llmemory`, and a handful of `rgc` helpers.  This module
//! exposes the subset whose underlying Rust implementation already exists.

pub use crate::translator::rtyper::lltypesystem::llmemory::{weakref_create, weakref_deref};
pub use crate::translator::rtyper::lltypesystem::lltype::{
    MallocFlavor, malloc, malloc_with_kwds, typeOf,
};

use crate::translator::rtyper::lltypesystem::lltype::{
    self, _ptr, LowLevelType, LowLevelValue, typeOf_value,
};

/// `LLInterpreter.heap`: "module or object that provides malloc, etc for
/// lltype ops" (`llinterp.py`).
#[allow(non_snake_case)]
pub trait Heap {
    fn malloc(
        &self,
        T: LowLevelType,
        n: Option<usize>,
        flavor: MallocFlavor,
        zero: bool,
        track_allocation: bool,
    ) -> Result<_ptr, String>;

    fn free(&self, p: &_ptr, flavor: MallocFlavor, track_allocation: bool) -> Result<(), String>;

    fn setfield(
        &self,
        p: &mut _ptr,
        field_name: &str,
        newvalue: LowLevelValue,
    ) -> Result<(), String>;

    fn setarrayitem(
        &self,
        p: &mut _ptr,
        index: usize,
        newvalue: LowLevelValue,
    ) -> Result<(), String>;

    fn shrink_array(&self, p: &_ptr, smallersize: i64) -> bool;
}

/// This module as the [`Heap`] of an `LLInterpreter`.
pub struct LLHeap;

impl Heap for LLHeap {
    fn malloc(
        &self,
        T: LowLevelType,
        n: Option<usize>,
        flavor: MallocFlavor,
        zero: bool,
        track_allocation: bool,
    ) -> Result<_ptr, String> {
        malloc_with_kwds(T, n, flavor, false, zero, track_allocation)
    }

    fn free(&self, p: &_ptr, flavor: MallocFlavor, track_allocation: bool) -> Result<(), String> {
        free(p, flavor, track_allocation)
    }

    fn setfield(
        &self,
        p: &mut _ptr,
        field_name: &str,
        newvalue: LowLevelValue,
    ) -> Result<(), String> {
        setfield(p, field_name, newvalue)
    }

    fn setarrayitem(
        &self,
        p: &mut _ptr,
        index: usize,
        newvalue: LowLevelValue,
    ) -> Result<(), String> {
        setarrayitem(p, index, newvalue)
    }

    fn shrink_array(&self, p: &_ptr, smallersize: i64) -> bool {
        shrink_array(p, smallersize)
    }
}

/// RPython `free = lltype.free` (`llheap.py`).
pub fn free(p: &_ptr, flavor: MallocFlavor, track_allocation: bool) -> Result<(), String> {
    let flavor = match flavor {
        MallocFlavor::Gc => "gc",
        MallocFlavor::Raw => "raw",
    };
    lltype::free(p, flavor, track_allocation)
}

/// RPython `setfield = setattr` (`llheap.py`).
pub fn setfield(p: &mut _ptr, field_name: &str, newvalue: LowLevelValue) -> Result<(), String> {
    p.setattr(field_name, newvalue)
}

/// RPython `setarrayitem = operator.setitem` (`llheap.py`).
pub fn setarrayitem(p: &mut _ptr, index: usize, newvalue: LowLevelValue) -> Result<(), String> {
    p.setitem(index, newvalue)
}

/// RPython `setinterior(...)` (`llheap.py`).
///
/// Upstream receives an address whose `ref()` is indexable and writes
/// `inneraddr.ref()[0] = newvalue`. The Rust lltype model represents
/// that ref as either a pointer to a single-element interior slot or an
/// `_interior_ptr`; both expose `setitem(0, ...)`.
#[allow(non_snake_case)]
pub fn setinterior(
    _toplevelcontainer: &LowLevelValue,
    inneraddr: &mut LowLevelValue,
    INNERTYPE: &LowLevelType,
    newvalue: LowLevelValue,
    _offsets: Option<&[crate::translator::rtyper::lltypesystem::lltype::InteriorOffset]>,
) -> Result<(), String> {
    let actual = typeOf_value(&newvalue);
    if &actual != INNERTYPE {
        return Err(format!(
            "setinterior: expected {:?}, got {:?}",
            INNERTYPE, actual
        ));
    }
    match inneraddr {
        LowLevelValue::Ptr(p) => p.setitem(0, newvalue),
        LowLevelValue::InteriorPtr(p) => p.setitem(0, newvalue),
        other => Err(format!("setinterior: {:?} is not an interior ref", other)),
    }
}

/// RPython `weakref_create_getlazy(objgetter)` (`llheap.py`).
pub fn weakref_create_getlazy<F>(objgetter: F) -> Result<_ptr, String>
where
    F: FnOnce() -> _ptr,
{
    let obj = objgetter();
    weakref_create(&obj)
}

/// RPython `shrink_array(p, smallersize)` (`llheap.py`).
pub fn shrink_array(_p: &_ptr, _smallersize: i64) -> bool {
    false
}

/// RPython `thread_run()` (`llheap.py`).
pub fn thread_run() {}

/// RPython `thread_start()` (`llheap.py`).
pub fn thread_start() {}

/// RPython `thread_die()` (`llheap.py`).
pub fn thread_die() {}

/// RPython `pin(obj)` (`llheap.py`).
pub fn pin<T>(_obj: &T) -> bool {
    false
}

/// RPython `unpin(obj)` (`llheap.py`).
pub fn unpin<T>(_obj: &T) {
    panic!("pin() always returns False, so unpin() should not be called");
}

/// RPython `_is_pinned(obj)` (`llheap.py`).
pub fn _is_pinned<T>(_obj: &T) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::translator::rtyper::lltypesystem::lltype::{Array, GcKind, Struct};

    #[test]
    fn llheap_exposes_lltype_and_weakref_heap_facade() {
        let raw_t = LowLevelType::Struct(Box::new(Struct::new("RAW", vec![])));
        let raw_p = malloc(raw_t, None, MallocFlavor::Raw, false).unwrap();
        assert_eq!(typeOf(&raw_p)._gckind(), GcKind::Raw);
        assert!(!raw_p._was_freed().unwrap());

        free(&raw_p, MallocFlavor::Raw, true).unwrap();
        assert!(raw_p._was_freed().unwrap());

        let gc_t = LowLevelType::Struct(Box::new(Struct::gc("GC", vec![])));
        let gc_p = malloc(gc_t, None, MallocFlavor::Gc, false).unwrap();
        let wref = weakref_create_getlazy(|| gc_p.clone()).unwrap();
        let deref = weakref_deref(&LowLevelType::Ptr(Box::new(typeOf(&gc_p))), &wref).unwrap();
        assert!(deref.nonzero());
    }

    #[test]
    fn llheap_setfield_alias_writes_struct_field_like_setattr() {
        let raw_t = LowLevelType::Struct(Box::new(Struct::new(
            "RAW_FIELD",
            vec![("x".into(), LowLevelType::Signed)],
        )));
        let mut raw_p = malloc(raw_t, None, MallocFlavor::Raw, false).unwrap();

        setfield(&mut raw_p, "x", LowLevelValue::Signed(17)).unwrap();

        assert_eq!(raw_p.getattr("x").unwrap(), LowLevelValue::Signed(17));
        assert!(setfield(&mut raw_p, "x", LowLevelValue::Bool(true)).is_err());
    }

    #[test]
    fn llheap_setinterior_writes_ref_slot_zero() {
        let array_t = LowLevelType::Array(Box::new(Array::new(LowLevelType::Signed)));
        let array_p = malloc(array_t, Some(2), MallocFlavor::Raw, false).unwrap();
        let mut items = LowLevelValue::Ptr(Box::new(array_p.clone()));

        setinterior(
            &LowLevelValue::Ptr(Box::new(array_p.clone())),
            &mut items,
            &LowLevelType::Signed,
            LowLevelValue::Signed(33),
            None,
        )
        .unwrap();

        assert_eq!(array_p.getitem(0).unwrap(), LowLevelValue::Signed(33));
        assert!(
            setinterior(
                &LowLevelValue::Ptr(Box::new(array_p)),
                &mut items,
                &LowLevelType::Signed,
                LowLevelValue::Bool(false),
                None,
            )
            .is_err()
        );
    }

    #[test]
    fn llheap_small_rgc_facade_matches_upstream_defaults() {
        let value = 42_i64;
        assert!(!shrink_array(
            &malloc(
                LowLevelType::Struct(Box::new(Struct::new("RAW2", vec![]))),
                None,
                MallocFlavor::Raw,
                false,
            )
            .unwrap(),
            1,
        ));
        thread_run();
        thread_start();
        thread_die();
        assert!(!pin(&value));
        assert!(!_is_pinned(&value));
    }
}
