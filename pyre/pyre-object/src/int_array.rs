use std::ops::{Index, IndexMut};
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::object_array::{
    ItemsBlock, TYPED_ITEMS_BLOCK_ITEMS_OFFSET, TypedItemsBlock, alloc_typed_items_block,
    dealloc_typed_items_block, gc_int_array_gc_type_id, try_alloc_typed_items_block,
};

/// Unboxed `int` list storage — `listobject.py` IntegerListStrategy
/// `lstorage = erase([int])`, i.e. a `Ptr(GcArray(Signed))`.
///
/// `rlist.py:116` `LIST = GcStruct("list", ("length", Signed), ("items",
/// Ptr(GcArray(item))))`: the live length is `len` and the items array is the
/// length-prefixed [`TypedItemsBlock`] (`[capacity][i64...]`) reached through
/// `block`. The items base and allocated capacity are read from `block` on
/// demand (`len(l.items)` = the block's capacity header) — there is no cached
/// interior pointer, so the JIT can address the array as a GC ref
/// (`GetfieldGcR(block) → GetarrayitemGcI`) that the gcmap relocates on a move.
#[repr(C)]
pub struct IntArray {
    /// `Ptr(GcArray(Signed))` — the backing block (`l.items`). Null in the
    /// empty form ([`IntArray::empty`]), where the live length and the
    /// allocated capacity are both zero.
    pub block: *mut TypedItemsBlock,
    /// Live length (rlist.py `("length", Signed)`), read WITHOUT a lock.
    ///
    /// `Include/cpython/listobject.h PyList_GET_SIZE` answers a length under
    /// `Py_GIL_DISABLED` as `_Py_atomic_load_ssize_relaxed(&ob_size)` — a
    /// relaxed atomic load, no critical section — so a reader is entitled to a
    /// value from either side of a concurrent mutation but never to a torn one.
    /// The JIT's `len` fold lowers to exactly that load, so it cannot be a plain
    /// `usize`: the methods below write it while a compiled loop is reading it,
    /// and only an atomic makes that pair defined.  Every write here is a
    /// relaxed store for the same reason — `&mut self` bounds no raw-pointer
    /// reader, so `get_mut()` would put the plain store straight back.
    ///
    /// Same size and bit validity as `usize`, so `offset_of!` and the JIT's
    /// `Type::Int` read are unchanged.
    len: AtomicUsize,
}

impl IntArray {
    /// `_Py_atomic_load_ssize_relaxed(&ob_size)`.
    #[inline]
    fn len_relaxed(&self) -> usize {
        self.len.load(Ordering::Relaxed)
    }

    /// Items base pointer (`&l.items[0]`), derived from `block`.
    ///
    /// `wrapping_add`, so the empty form's null `block` yields the items offset
    /// itself — a non-null, 8-aligned address `as_slice` may hand to
    /// `from_raw_parts` at length zero.
    #[inline]
    fn base(&self) -> *mut i64 {
        (self.block as *mut u8).wrapping_add(TYPED_ITEMS_BLOCK_ITEMS_OFFSET) as *mut i64
    }

    /// An array with no block, no live length and no allocated capacity.
    /// `from_vec(Vec::new())` does not produce it: `try_alloc_typed_items_block`
    /// clamps `cap` to 1.
    ///
    /// The block helpers read null as capacity zero.
    #[inline]
    pub fn empty() -> Self {
        Self {
            block: std::ptr::null_mut(),
            len: crate::object_array::length_cell(0),
        }
    }

    pub fn from_vec(values: Vec<i64>) -> Self {
        let len = values.len();
        let block = unsafe { alloc_typed_items_block(len, gc_int_array_gc_type_id()) };
        if crate::gc_hook::gc_alloc_failed_pending() && block.is_null() {
            return Self::empty();
        }
        let arr = Self {
            block,
            len: crate::object_array::length_cell(len),
        };
        unsafe {
            std::ptr::copy_nonoverlapping(values.as_ptr(), arr.base(), len);
        }
        arr
    }

    /// `strategy.erase(l)`: the block word and the length. Ownership of the
    /// block moves with the parts.
    pub fn erase(self) -> (*mut ItemsBlock, usize) {
        let array = std::mem::ManuallyDrop::new(self);
        (array.block as *mut ItemsBlock, array.len_relaxed())
    }

    /// `AbstractUnwrappedStrategy.get_empty_storage(sizehint)`: allocate the
    /// exact hinted RPython items array while keeping its live length zero.
    pub fn with_capacity(capacity: usize) -> Self {
        if capacity == 0 {
            return Self::empty();
        }
        let block = unsafe { alloc_typed_items_block(capacity, gc_int_array_gc_type_id()) };
        if crate::gc_hook::gc_alloc_failed_pending() && block.is_null() {
            return Self::empty();
        }
        Self {
            block,
            len: crate::object_array::length_cell(0),
        }
    }

    /// `rlist.py ll_newlist`: a Signed items array whose live length is `len`.
    /// `ll_listslice_startstop` fills it with `ll_arraycopy`; the payload is
    /// uninitialized until that copy.
    pub fn with_len(len: usize) -> Self {
        if len == 0 {
            return Self::empty();
        }
        let block = unsafe { alloc_typed_items_block(len, gc_int_array_gc_type_id()) };
        if crate::gc_hook::gc_alloc_failed_pending() && block.is_null() {
            return Self::empty();
        }
        Self {
            block,
            len: crate::object_array::length_cell(len),
        }
    }

    /// `rlist.py ll_newlist` for a Signed `GcArray` of live length `len`.
    ///
    /// Allocates the items block directly (`try_alloc_typed_items_block`);
    /// failure is `None`, the same edge that allocation already publishes as
    /// MemoryError. The block is zero-filled. Empty `len` is [`Self::empty`].
    pub fn try_with_len(len: usize) -> Option<Self> {
        if len == 0 {
            return Some(Self::empty());
        }
        let block = unsafe { try_alloc_typed_items_block(len, gc_int_array_gc_type_id())? };
        Some(Self {
            block,
            len: crate::object_array::length_cell(len),
        })
    }

    /// Adopt an already-allocated Signed items block. The block is the
    /// `ll_newlist` result; `ll_arraycopy` fills it before the list header
    /// takes the edge.
    #[inline]
    pub fn from_block(block: *mut TypedItemsBlock, len: usize) -> Self {
        Self {
            block,
            len: crate::object_array::length_cell(len),
        }
    }

    /// Pin `block` on the shadow stack and return its slot, so the block stays
    /// live across a following GC operation.
    ///
    /// `gct_fv_gc_malloc` (`framework.py`) brackets every malloc with
    /// `push_roots`/`pop_roots` over the live vars, and that bracket is about
    /// *liveness* and relocation. `malloc_varsize` (`incminimark.py`) puts a
    /// non-large block in the nursery, so a minor collection can move it before
    /// the owning field store lands; a large `external_malloc` block still
    /// needs the same root for liveness until that edge exists.
    ///
    /// Every GC operation in that window is a real safepoint: with more than one
    /// registered thread `gc_op` takes `gc_op_slow`, which clears `running` and
    /// blocks on the GC mutex, letting another mutator drive a full cycle to
    /// completion. `try_gc_alloc_stable_raw` and the `try_gc_owns_object` query
    /// inside `dealloc_typed_items_block` both qualify.
    ///
    /// [`crate::gc_roots::pin_root`] publishes the raw value to the shadow stack
    /// before it performs its own forwarding query, so no safepoint sits between
    /// the allocation and the root becoming visible.
    #[must_use]
    pub fn pin_block(&self) -> usize {
        let slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(self.block as crate::PyObjectRef);
        slot
    }

    /// Re-read `block` from the slot [`Self::pin_block`] returned — the
    /// `pop_roots` half of the bracket.
    pub fn reload_block(&mut self, slot: usize) {
        self.block = crate::gc_roots::shadow_stack_get(slot) as *mut TypedItemsBlock;
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len_relaxed()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len_relaxed() == 0
    }

    pub fn as_slice(&self) -> &[i64] {
        unsafe { std::slice::from_raw_parts(self.base(), self.len_relaxed()) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [i64] {
        unsafe { std::slice::from_raw_parts_mut(self.base(), self.len_relaxed()) }
    }

    pub fn to_vec(&self) -> Vec<i64> {
        self.as_slice().to_vec()
    }
}

impl Drop for IntArray {
    fn drop(&mut self) {
        unsafe {
            dealloc_typed_items_block(self.block);
        }
    }
}

impl Index<usize> for IntArray {
    type Output = i64;

    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        unsafe { &*self.base().add(index) }
    }
}

impl IndexMut<usize> for IntArray {
    #[inline]
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        unsafe { &mut *self.base().add(index) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn try_with_len_is_zero_filled() {
        let empty = IntArray::try_with_len(0).unwrap();
        assert!(empty.is_empty());
        assert!(empty.block.is_null());
        let arr = IntArray::try_with_len(5).unwrap();
        assert_eq!(arr.as_slice(), &[0, 0, 0, 0, 0]);
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_object__int_array.rs"
    ));
}
