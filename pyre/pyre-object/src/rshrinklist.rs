//! `rpython/rlib/rshrinklist.py` `AbstractShrinkList`, specialised for `os_local.py`
//! `WRefShrinkList`. `_mixin_ = True` copies the methods into each subclass, so the
//! one subclass is one concrete type here.

#![allow(unsafe_op_in_unsafe_fn)]

use crate::pyobject::PyObjectRef;
use crate::rlist::{
    RList, ll_append, ll_getitem_fast, ll_length, ll_listdelslice_startonly, ll_newemptylist,
    ll_setitem_fast,
};
use crate::weakref::w_weakref_deref;

/// `WRefShrinkList`: `_list` and `_next_shrink`.
#[repr(C)]
pub struct WRefShrinkList {
    _list: *mut RList,
    _next_shrink: i64,
}

pub const WREF_SHRINK_LIST_SIZE: usize = std::mem::size_of::<WRefShrinkList>();
pub const WREF_SHRINK_LIST_LIST_OFFSET: usize = std::mem::offset_of!(WRefShrinkList, _list);

/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for `WRefShrinkList`.
pub static WREF_SHRINK_LIST_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::auto();

impl crate::lltype::GcType for WRefShrinkList {
    fn type_id() -> u32 {
        WREF_SHRINK_LIST_GC_TYPE_ID_CELL.get()
    }
    const SIZE: usize = WREF_SHRINK_LIST_SIZE;
}

/// `AbstractShrinkList.__init__`. Null with MemoryError pending is a refused
/// allocation. Neither the empty list nor this header collects.
///
/// `malloc_typed_managed` writes the struct then `try_gc_write_barrier_managed`,
/// so an old header that holds a young `_list` enters the remembered set. Same
/// contract as `w_tuple_from_object_items_block`.
pub fn new() -> *mut WRefShrinkList {
    let list = ll_newemptylist();
    if list.is_null() {
        return std::ptr::null_mut();
    }
    crate::lltype::malloc_typed_managed(WRefShrinkList {
        _list: list,
        _next_shrink: 16,
    })
}

/// `WRefShrinkList.must_keep`: `wref() is not None`.
///
/// # Safety
/// `wref` is a live `WEAKREF`.
unsafe fn must_keep(wref: PyObjectRef) -> bool {
    !w_weakref_deref(wref as *const crate::weakref::Weakref).is_null()
}

/// `AbstractShrinkList.append`. `false` with MemoryError pending is a refused
/// allocation. Can collect; the caller roots `l` and `wref`.
///
/// # Safety
/// `l` is a live `WRefShrinkList` and `wref` a live weak reference.
pub unsafe fn append(l: *mut WRefShrinkList, wref: PyObjectRef) -> bool {
    let roots = crate::gc_roots::push_roots();
    let slot = roots.pin_roots(&[l as PyObjectRef, wref]);
    if !_do_shrink(roots.get(slot) as *mut WRefShrinkList) {
        return false;
    }
    let l = roots.get(slot) as *mut WRefShrinkList;
    let wref = roots.get(slot + 1);
    ll_append((*l)._list, wref)
}

/// `AbstractShrinkList.items`.
///
/// # Safety
/// `l` is a live `WRefShrinkList`.
pub unsafe fn items(l: *mut WRefShrinkList) -> *mut RList {
    (*l)._list
}

/// `AbstractShrinkList._do_shrink`. `false` with MemoryError pending is a
/// refused allocation; `_next_shrink` is unchanged. Can collect; the caller
/// roots `l`.
///
/// # Safety
/// `l` is a live `WRefShrinkList`.
unsafe fn _do_shrink(l: *mut WRefShrinkList) -> bool {
    let list = (*l)._list;
    let length = ll_length(list);
    if (length as i64) >= (*l)._next_shrink {
        let mut rest = 0usize;
        for i in 0..length {
            let x = ll_getitem_fast(list, i);
            if must_keep(x) {
                ll_setitem_fast(list, rest, x);
                rest += 1;
            }
        }
        let mut w_l = l as PyObjectRef;
        // Publishing the root can be a safepoint that moves the list, so read it
        // again from the refreshed `w_l`.
        crate::with_roots!(w_l => {
            ll_listdelslice_startonly((*(w_l as *mut WRefShrinkList))._list, rest)
        });
        if crate::gc_hook::gc_alloc_failed_pending() {
            return false;
        }
        (*(w_l as *mut WRefShrinkList))._next_shrink = 16 + 2 * (rest as i64);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pyobject::PY_NULL;
    use crate::rlist::ll_items_to_vec;
    use crate::weakref::{Weakref, w_weakref_new};

    fn word(i: usize) -> PyObjectRef {
        (0x1000 + 16 * i) as PyObjectRef
    }

    fn live_wref(i: usize) -> PyObjectRef {
        unsafe { w_weakref_new(word(i)) as PyObjectRef }
    }

    fn kill(wref: PyObjectRef) {
        unsafe {
            (*(wref as *mut Weakref)).weakptr = PY_NULL;
        }
    }

    #[test]
    fn test_simple() {
        unsafe {
            let l = new();
            let mut l2 = Vec::new();
            for i in 0..150 {
                let x = live_wref(i);
                l2.push(x);
                assert!(append(l, x));
            }
            assert_eq!(ll_items_to_vec(items(l)), l2);

            for x in l2.iter().step_by(2) {
                kill(*x);
            }
            let mut l3 = Vec::new();
            for i in 0..(150 + 16) {
                let x = live_wref(1000 + i);
                l3.push(x);
                assert!(append(l, x));
            }
            let expected: Vec<PyObjectRef> = l2
                .iter()
                .skip(1)
                .step_by(2)
                .copied()
                .chain(l3.iter().copied())
                .collect();
            assert_eq!(ll_items_to_vec(items(l)), expected);
        }
    }

    #[test]
    fn test_append_dead_items() {
        unsafe {
            let l = new();
            let mut stored = Vec::new();
            for i in 0..150 {
                let x = live_wref(i);
                stored.push(x);
                assert!(append(l, x));
                kill(x);
            }
            let got = ll_items_to_vec(items(l));
            assert!(got.len() <= 16);
            assert_eq!(got, stored[stored.len() - got.len()..]);
        }
    }
}
