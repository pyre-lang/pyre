//! `rpython/rtyper/lltypesystem/rlist.py` `ListRepr` whose items are
//! `GcArray(OBJECTPTR)`, with the `rpython/rtyper/rlist.py` helpers its
//! users call: a resizable list of `W_Root`.

#![allow(unsafe_op_in_unsafe_fn)]

use crate::object_array::{
    ItemsBlock, alloc_object_array_young_nonmoving_clear, dealloc_list_items_block,
    items_block_capacity, items_block_items_base, items_block_set_ref, ll_arraycopy_items_block,
    ll_new_items_array, ll_prebuilt_empty_items_block,
};
use crate::pyobject::{PY_NULL, PyObjectRef};
use majit_rlib::lltypesystem::rlist::rlist_overallocate_signed;

/// `LIST = GcStruct("list", ("length", Signed), ("items", Ptr(ITEMARRAY)))`.
#[repr(C)]
pub struct RList {
    pub length: i64,
    pub items: *mut ItemsBlock,
}

pub const RLIST_SIZE: usize = std::mem::size_of::<RList>();
pub const RLIST_LENGTH_OFFSET: usize = std::mem::offset_of!(RList, length);
pub const RLIST_ITEMS_OFFSET: usize = std::mem::offset_of!(RList, items);

/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for `LIST`.
pub static RLIST_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell = crate::lltype::TypeIdCell::auto();

impl crate::lltype::GcType for RList {
    fn type_id() -> u32 {
        RLIST_GC_TYPE_ID_CELL.get()
    }
    const SIZE: usize = RLIST_SIZE;
}

/// `ll_newemptylist`. Null with MemoryError pending is a refused allocation.
/// Does not collect.
pub fn ll_newemptylist() -> *mut RList {
    crate::lltype::malloc_typed_managed(RList {
        length: 0,
        items: ll_prebuilt_empty_items_block(),
    })
}

/// `ll_length`.
///
/// # Safety
/// `l` is a live list.
#[inline]
pub unsafe fn ll_length(l: *mut RList) -> usize {
    (*l).length as usize
}

/// `ll_getitem_fast`.
///
/// # Safety
/// `l` is a live list and `index < ll_length(l)`.
#[inline]
pub unsafe fn ll_getitem_fast(l: *mut RList, index: usize) -> PyObjectRef {
    debug_assert!(index < ll_length(l), "getitem out of bounds");
    *items_block_items_base((*l).items).add(index)
}

/// `ll_setitem_fast`: a `setarrayitem_gc` on the items array, barrier
/// included.
///
/// # Safety
/// `l` is a live list and `index < ll_length(l)`.
#[inline]
pub unsafe fn ll_setitem_fast(l: *mut RList, index: usize, item: PyObjectRef) {
    debug_assert!(index < ll_length(l), "setitem out of bounds");
    items_block_set_ref((*l).items, index, item);
}

/// `@jit.look_inside_iff(lambda l, newsize, overallocate:
/// jit.isconstant(len(l.items)) and jit.isconstant(newsize))`.
fn ll_list_resize_hint_really_iff(l: *mut RList, newsize: i64, _overallocate: bool) -> bool {
    let allocated = unsafe { items_block_capacity((*l).items) };
    majit_rlib::jit::isconstant(&allocated) && majit_rlib::jit::isconstant(&newsize)
}

/// `_ll_list_resize_hint_really`: ensure `l.items` has room for at least
/// `newsize` elements. A refused allocation leaves the list unchanged with
/// MemoryError pending. Can collect; the caller roots `l`.
///
/// # Safety
/// `l` is a live list.
#[majit_macros::look_inside_iff(ll_list_resize_hint_really_iff)]
pub unsafe fn ll_list_resize_hint_really(l: *mut RList, newsize: i64, overallocate: bool) {
    let old = (*l).items;
    if newsize <= 0 {
        debug_assert!(newsize == 0, "negative list length");
        (*l).length = 0;
        (*l).items = ll_prebuilt_empty_items_block();
        if !majit_rlib::jit::we_are_jitted() {
            dealloc_list_items_block(old);
        }
        return;
    }
    let new_allocated = if overallocate {
        rlist_overallocate_signed(newsize)
    } else {
        newsize
    };
    let roots = crate::gc_roots::push_roots();
    let slot = roots.pin_roots(&[l as PyObjectRef]);
    let newitems = ll_new_items_array(new_allocated);
    if crate::gc_hook::gc_alloc_failed_pending() && newitems.is_null() {
        return;
    }
    let l = roots.get(slot) as *mut RList;
    let old = (*l).items;
    let before_len = (*l).length;
    // An empty list's items may be the prebuilt empty array.
    if before_len != 0 {
        let p = if before_len < newsize {
            before_len
        } else {
            newsize
        };
        ll_arraycopy_items_block(old, newitems, 0, 0, p);
    }
    crate::gc_hook::try_gc_write_barrier(l as crate::gc_hook::GCREF);
    (*l).items = newitems;
    // A block outside the collector's heap has no other owner to free it.
    if !majit_rlib::jit::we_are_jitted() {
        dealloc_list_items_block(old);
    }
}

/// `_ll_list_resize_ge`: `newsize` is larger than the current length. A
/// refused allocation leaves the length unchanged with MemoryError pending.
/// Can collect; the caller roots `l`.
///
/// # Safety
/// `l` is a live list.
pub unsafe fn ll_list_resize_ge(l: *mut RList, newsize: i64) {
    let allocated = items_block_capacity((*l).items);
    let cond = (allocated as i64) < newsize;
    let roots = crate::gc_roots::push_roots();
    let slot = roots.pin_roots(&[l as PyObjectRef]);
    let l = roots.get(slot) as *mut RList;
    if majit_rlib::jit::isconstant(&allocated) && majit_rlib::jit::isconstant(&newsize) {
        if cond {
            ll_list_resize_hint_really(l, newsize, true);
        }
    } else {
        majit_rlib::jit::conditional_call3(cond, ll_list_resize_hint_really, l, newsize, true);
    }
    if crate::gc_hook::gc_alloc_failed_pending() {
        return;
    }
    (*(roots.get(slot) as *mut RList)).length = newsize;
}

/// `_ll_list_resize_le`: `newsize` is smaller than the current length. A
/// refused allocation keeps the larger array, sets the length and leaves
/// MemoryError pending. Can collect; the caller roots `l`.
///
/// # Safety
/// `l` is a live list.
pub unsafe fn ll_list_resize_le(l: *mut RList, newsize: i64) {
    let allocated = items_block_capacity((*l).items);
    let cond = newsize < (allocated as i64 >> 1) - 5;
    let roots = crate::gc_roots::push_roots();
    let slot = roots.pin_roots(&[l as PyObjectRef]);
    let l = roots.get(slot) as *mut RList;
    if majit_rlib::jit::isconstant(&allocated) && majit_rlib::jit::isconstant(&newsize) {
        if cond {
            ll_list_resize_hint_really(l, newsize, false);
        }
    } else {
        majit_rlib::jit::conditional_call3(cond, ll_list_resize_hint_really, l, newsize, false);
    }
    (*(roots.get(slot) as *mut RList)).length = newsize;
}

/// `ll_append`. `false` with MemoryError pending is a refused allocation;
/// nothing was stored. Can collect; the caller roots `l` and `newitem`.
///
/// # Safety
/// `l` is a live list and `newitem` a live object.
pub unsafe fn ll_append(l: *mut RList, newitem: PyObjectRef) -> bool {
    let length = ll_length(l);
    // `framework.py` `push_roots` brackets the call that collects: an append
    // that fits in the array allocates nothing.
    if !majit_rlib::jit::we_are_jitted() && items_block_capacity((*l).items) > length {
        (*l).length = (length + 1) as i64;
        ll_setitem_fast(l, length, newitem);
        return true;
    }
    let mut w_l = l as PyObjectRef;
    let mut newitem = newitem;
    crate::with_roots!(w_l, newitem => ll_list_resize_ge(w_l as *mut RList, length as i64 + 1));
    let l = w_l as *mut RList;
    if ll_length(l) == length {
        return false;
    }
    ll_setitem_fast(l, length, newitem);
    true
}

/// `ll_pop_default` on a non-empty list. Can collect; the caller roots `l`.
///
/// # Safety
/// `l` is a live list and `ll_length(l) > 0`.
pub unsafe fn ll_pop_default(l: *mut RList) -> PyObjectRef {
    let length = ll_length(l);
    debug_assert!(length > 0, "pop from empty list");
    let index = length - 1;
    let mut w_l = l as PyObjectRef;
    let mut res = ll_getitem_fast(l, index);
    ll_setitem_fast(l, index, PY_NULL);
    // `framework.py` `push_roots` brackets the call that collects: a pop
    // that keeps the array allocates nothing. Negation of
    // `_ll_list_resize_le` `cond`.
    if !majit_rlib::jit::we_are_jitted()
        && (index as i64) >= (items_block_capacity((*l).items) as i64 >> 1) - 5
    {
        (*l).length = index as i64;
        return res;
    }
    crate::with_roots!(w_l, res => ll_list_resize_le(w_l as *mut RList, index as i64));
    res
}

/// `@jit.look_inside_iff(lambda l, start: jit.isconstant(start) and
/// jit.isvirtual(l))`.
fn ll_listdelslice_startonly_iff(l: *mut RList, start: usize) -> bool {
    majit_rlib::jit::isconstant(&start) && majit_rlib::jit::isvirtual(unsafe { &*l })
}

/// `ll_listdelslice_startonly`: `del l[start:]`. A refused allocation leaves
/// MemoryError pending with the length already set. Can collect; the caller roots `l`.
///
/// # Safety
/// `l` is a live list and `start <= ll_length(l)`.
#[majit_macros::oopspec("list.delslice_startonly(l, start)")]
#[majit_macros::look_inside_iff(ll_listdelslice_startonly_iff)]
pub unsafe fn ll_listdelslice_startonly(l: *mut RList, start: usize) {
    debug_assert!(start <= ll_length(l), "del l[start:] with start > len(l)");
    // `ll_null_item` for an object list is `None`. Walk with a signed index
    // so an empty list does not underflow.
    let mut j = ll_length(l) as i64 - 1;
    while j >= start as i64 {
        ll_setitem_fast(l, j as usize, PY_NULL);
        j -= 1;
    }
    ll_list_resize_le(l, start as i64);
}

/// `ll_copy`. Null with MemoryError pending is a refused allocation. Can
/// collect; the caller roots `l`.
///
/// # Safety
/// `l` is a live list.
pub unsafe fn ll_copy(l: *mut RList) -> *mut RList {
    let length = (*l).length;
    let mut w_l = l as PyObjectRef;
    // `ll_newlist`: the header, then its array. The header allocation does
    // not collect; the array allocation can.
    let mut w_new = crate::lltype::malloc_typed_managed(RList {
        length,
        items: std::ptr::null_mut(),
    }) as PyObjectRef;
    if crate::gc_hook::gc_alloc_failed_pending() && w_new.is_null() {
        return std::ptr::null_mut();
    }
    let items = crate::with_roots!(w_l, w_new => ll_new_items_array(length));
    if crate::gc_hook::gc_alloc_failed_pending() && items.is_null() {
        return std::ptr::null_mut();
    }
    let new_lst = w_new as *mut RList;
    crate::gc_hook::try_gc_write_barrier(new_lst as crate::gc_hook::GCREF);
    (*new_lst).items = items;
    ll_arraycopy_items_block((*(w_l as *mut RList)).items, items, 0, 0, length);
    new_lst
}

/// `rlist.py` `ll_copy` with a fixed-size result. Null is a refused allocation.
///
/// # Safety
/// `l` is a live list.
pub unsafe fn ll_copy_fixed(l: *mut RList) -> *mut crate::FixedObjectArray {
    let n = ll_length(l);
    let dest = alloc_object_array_young_nonmoving_clear(n as i64);
    if dest.is_null() {
        return dest;
    }
    ll_arraycopy_items_block((*l).items, dest as *mut ItemsBlock, 0, 0, n as i64);
    dest
}

/// `l[:]` as a non-resizable list. Copies `l.length` items; `l.items` can be
/// longer.
///
/// # Safety
/// `l` is a live list.
pub unsafe fn ll_items_to_vec(l: *mut RList) -> Vec<PyObjectRef> {
    let length = ll_length(l);
    let mut result = Vec::with_capacity(length);
    for i in 0..length {
        result.push(ll_getitem_fast(l, i));
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(i: usize) -> PyObjectRef {
        (0x1000 + 16 * i) as PyObjectRef
    }

    #[test]
    fn append_grows_with_the_rlist_overallocation() {
        unsafe {
            let l = ll_newemptylist();
            let mut capacities = Vec::new();
            for i in 0..17 {
                assert!(ll_append(l, word(i)));
                assert_eq!(ll_length(l), i + 1);
                let cap = items_block_capacity((*l).items);
                if capacities.last() != Some(&cap) {
                    capacities.push(cap);
                }
            }
            assert_eq!(capacities, [4, 8, 16, 25]);
            for i in 0..17 {
                assert_eq!(ll_getitem_fast(l, i), word(i));
            }
        }
    }

    #[test]
    fn pop_clears_the_slot_and_shrinks_without_overallocation() {
        unsafe {
            let l = ll_newemptylist();
            for i in 0..17 {
                ll_append(l, word(i));
                assert_eq!(ll_length(l), i + 1);
                for j in 0..=i {
                    assert_eq!(ll_getitem_fast(l, j), word(j));
                }
            }
            for i in (0..17).rev() {
                assert_eq!(ll_pop_default(l), word(i));
                assert_eq!(ll_length(l), i);
                for j in 0..i {
                    assert_eq!(ll_getitem_fast(l, j), word(j));
                }
            }
            // `newsize < (25 >> 1) - 5` first holds at 6.
            assert_eq!(items_block_capacity((*l).items), 6);
            assert!(ll_items_to_vec(l).is_empty());
        }
    }

    #[test]
    fn copy_has_its_own_items() {
        unsafe {
            let l = ll_newemptylist();
            for i in 0..3 {
                ll_append(l, word(i));
            }
            let copy = ll_copy(l);
            ll_setitem_fast(l, 0, word(9));
            ll_append(l, word(3));
            assert_eq!(ll_items_to_vec(copy), [word(0), word(1), word(2)]);
            // The array has 8 slots, 5 of them in use.
            ll_append(l, word(4));
            assert_eq!(
                ll_items_to_vec(l),
                [word(9), word(1), word(2), word(3), word(4)]
            );
            assert_eq!(ll_length(ll_copy(ll_newemptylist())), 0);
        }
    }

    #[test]
    fn listdelslice_startonly_clears_the_tail_and_shrinks() {
        unsafe {
            let l = ll_newemptylist();
            for i in 0..17 {
                assert!(ll_append(l, word(i)));
            }
            ll_listdelslice_startonly(l, 3);
            assert_eq!(ll_length(l), 3);
            assert_eq!(ll_getitem_fast(l, 0), word(0));
            assert_eq!(ll_getitem_fast(l, 1), word(1));
            assert_eq!(ll_getitem_fast(l, 2), word(2));
            assert_eq!(items_block_capacity((*l).items), 3);
        }
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_object__rlist.rs"
    ));
}
