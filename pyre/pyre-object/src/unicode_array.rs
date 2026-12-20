use std::ops::{Index, IndexMut};
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::object_array::{
    ItemsBlock, alloc_list_items_block_gc, dealloc_list_items_block, items_block_capacity,
    items_block_items_base,
};
use crate::pyobject::PyObjectRef;
use crate::unicodeobject::UnicodeValueStorage;

/// PyPy `AsciiListStrategy`'s erased `[rpython str]` storage.
///
/// Each entry is the GC pointer to an rstr `STR` (`Utf8Str`), not a boxed
/// `W_UnicodeObject`.  `ItemsBlock` is the runtime's `GcArray(GCREF)` shape, so
/// its existing varsize trace forwards both the backing block and every raw
/// string pointer it contains.
#[repr(C)]
pub struct UnicodeArray {
    pub block: *mut ItemsBlock,
    /// Live length (rlist.py `("length", Signed)`), read WITHOUT a lock.
    ///
    /// `Include/cpython/listobject.h PyList_GET_SIZE` answers a length under
    /// `Py_GIL_DISABLED` as `_Py_atomic_load_ssize_relaxed(&ob_size)` — a
    /// relaxed atomic load, no critical section — so a reader is entitled to a
    /// value from either side of a concurrent mutation but never to a torn one.
    /// A compiled trace reads this slot at a raw offset, through the
    /// length descriptor addressed by the matching `*_ARRAY_LEN_OFFSET`, which
    /// is why it cannot be a plain `usize`: the methods below write it while a
    /// compiled loop is reading it, and only an atomic makes that pair defined.
    /// Every write here is a relaxed store for the same reason — `&mut self`
    /// bounds no raw-pointer reader, so `get_mut()` would put the plain store
    /// straight back.
    ///
    /// Same size and bit validity as `usize`, so `offset_of!` and the JIT's
    /// `Type::Int` read are unchanged.
    pub(crate) len: AtomicUsize,
}

pub const UNICODE_ARRAY_BLOCK_OFFSET: usize = std::mem::offset_of!(UnicodeArray, block);
pub const UNICODE_ARRAY_LEN_OFFSET: usize = std::mem::offset_of!(UnicodeArray, len);

impl UnicodeArray {
    /// `_Py_atomic_load_ssize_relaxed(&ob_size)`.
    #[inline]
    fn len_relaxed(&self) -> usize {
        self.len.load(Ordering::Relaxed)
    }

    /// `_Py_atomic_store_ssize_relaxed(&ob_size, n)`.
    #[inline]
    fn set_len_relaxed(&self, n: usize) {
        self.len.store(n, Ordering::Relaxed);
    }

    #[inline]
    fn base(&self) -> *mut PyObjectRef {
        unsafe { items_block_items_base(self.block) }
    }

    #[inline]
    pub fn empty() -> Self {
        Self {
            block: std::ptr::null_mut(),
            len: crate::object_array::length_cell(0),
        }
    }

    pub fn from_vec(values: Vec<*const UnicodeValueStorage>) -> Self {
        let mut refs = Vec::with_capacity(values.len());
        for value in values {
            refs.push(value as PyObjectRef);
        }
        let len = refs.len();
        Self {
            block: unsafe { alloc_list_items_block_gc(&refs) },
            len: crate::object_array::length_cell(len),
        }
    }

    /// The block word and the length, so a `dont_look_inside` helper can take
    /// the array as ABI words; ownership of the block moves with the parts.
    pub fn into_raw_parts(mut self) -> (*mut ItemsBlock, usize) {
        let parts = (self.block, self.len_relaxed());
        // `Drop` deallocates the block; a null block is the empty array, whose drop frees nothing.
        self.block = std::ptr::null_mut();
        parts
    }

    /// `AbstractUnwrappedStrategy.get_empty_storage(sizehint)` for ASCII text.
    ///
    /// `sizehint == 0` is rlist `ll_newemptylist`: the prebuilt empty
    /// `GcArray` so `arraylen_gc` / `getfield_gc_r(ascii_items.block)` is
    /// defined. `empty()` stays a null block for unused typed slots on a
    /// list that is not in Ascii strategy.
    pub fn with_capacity(capacity: usize) -> Self {
        if capacity == 0 {
            return Self {
                block: crate::object_array::ll_prebuilt_empty_items_block(),
                len: crate::object_array::length_cell(0),
            };
        }
        let block = unsafe {
            crate::object_array::grow_list_items_block_gc(std::ptr::null_mut(), capacity, 0)
        };
        if crate::gc_hook::gc_alloc_failed_pending() && block.is_null() {
            return Self::empty();
        }
        Self {
            block,
            len: crate::object_array::length_cell(0),
        }
    }

    #[must_use]
    #[inline(always)]
    pub fn pin_block(&self) -> usize {
        let slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(self.block as PyObjectRef);
        slot
    }

    #[inline(always)]
    pub fn reload_block(&mut self, slot: usize) {
        self.block = crate::gc_roots::shadow_stack_get(slot) as *mut ItemsBlock;
    }

    #[inline(always)]
    pub fn install(&mut self, fresh: UnicodeArray) {
        let _roots = crate::gc_roots::push_roots();
        let slot = fresh.pin_block();
        *self = fresh;
        self.reload_block(slot);
    }

    #[inline]
    fn capacity(&self) -> usize {
        unsafe { items_block_capacity(self.block) }
    }

    #[inline]
    pub fn spare_capacity(&self) -> usize {
        self.capacity().saturating_sub(self.len_relaxed())
    }

    #[inline]
    pub fn heap_capacity(&self) -> usize {
        self.capacity()
    }

    #[inline]
    pub fn set_len(&mut self, new_len: usize) {
        assert!(new_len <= self.capacity());
        self.set_len_relaxed(new_len);
    }

    #[inline]
    pub fn is_inline(&self) -> bool {
        false
    }

    /// The room `capacity` must already hold for `additional` more entries.
    ///
    /// A fresh block is young, and this array is embedded in the owning
    /// `W_ListObject` — the only object through which a collection reaches it.
    /// An old-gen owner that gains that edge without being on the remembered
    /// set is skipped by the minor collection that would forward the block, and
    /// the block, along with every `Wtf8Buf` reachable only through it, is
    /// reclaimed while the list still names it. `UnicodeArray` cannot reach its
    /// owner to barrier it, so it never allocates a block: the list reserves
    /// room through `W_ListObject::ascii_grow`, which barriers on both sides of
    /// the allocation. Refuse loudly rather than grow behind the owner's back.
    #[inline]
    fn assert_room(&self, additional: usize) {
        assert!(
            self.len_relaxed() + additional <= self.capacity(),
            "UnicodeArray needs {additional} more slot(s) than its capacity {}; \
             reserve through W_ListObject::ascii_grow first",
            self.capacity(),
        );
    }

    #[inline]
    fn barrier(&self) {
        if !self.block.is_null() {
            crate::gc_hook::try_gc_write_barrier(self.block as crate::gc_hook::GCREF);
        }
    }

    /// Generalize the block's cards before its items are permuted in place.
    ///
    /// A move stores no new reference, so [`Self::barrier`] does not answer for
    /// it: the referenced set is unchanged and only which card page holds each
    /// pointer moves. A minor reaches a carded array through its dirty pages
    /// alone, so a young pointer shifted into a clean page would not be
    /// scanned. The list side spells this `ll_arraymove_items_block`.
    #[inline]
    fn before_move_barrier(&self) {
        if !self.block.is_null() {
            crate::gc_hook::try_gc_write_barrier_before_move(self.block as crate::gc_hook::GCREF);
        }
    }

    pub fn push(&mut self, value: *const UnicodeValueStorage) {
        let _roots = crate::gc_roots::push_roots();
        let value_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(value as PyObjectRef);
        self.assert_room(1);
        self.barrier();
        unsafe {
            *self.base().add(self.len_relaxed()) = crate::gc_roots::shadow_stack_get(value_slot)
        };
        self.set_len_relaxed(self.len_relaxed() + 1);
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len_relaxed()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len_relaxed() == 0
    }

    pub fn as_slice(&self) -> &[*const UnicodeValueStorage] {
        unsafe {
            std::slice::from_raw_parts(
                self.base() as *const *const UnicodeValueStorage,
                self.len_relaxed(),
            )
        }
    }

    /// `AsciiListStrategy.unerase(w_list.lstorage)[index]`: the item leaves
    /// the erased block as rstr `Ptr(STR)` (`lltype.cast_opaque_ptr`), so a
    /// `len()` of it is `ll_strlen`.
    #[inline]
    pub fn getitem_unerased(&self, index: usize) -> *const UnicodeValueStorage {
        assert!(index < self.len_relaxed());
        unsafe { *self.base().add(index) as *const UnicodeValueStorage }
    }

    pub fn as_mut_slice(&mut self) -> &mut [*const UnicodeValueStorage] {
        unsafe {
            std::slice::from_raw_parts_mut(
                self.base() as *mut *const UnicodeValueStorage,
                self.len_relaxed(),
            )
        }
    }

    pub fn to_vec(&self) -> Vec<*const UnicodeValueStorage> {
        self.as_slice().to_vec()
    }

    pub fn insert(&mut self, index: usize, value: *const UnicodeValueStorage) {
        assert!(index <= self.len_relaxed());
        let _roots = crate::gc_roots::push_roots();
        let value_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(value as PyObjectRef);
        self.assert_room(1);
        self.barrier();
        self.before_move_barrier();
        unsafe {
            let p = self.base().add(index);
            std::ptr::copy(p, p.add(1), self.len_relaxed() - index);
            *p = crate::gc_roots::shadow_stack_get(value_slot);
        }
        self.set_len_relaxed(self.len_relaxed() + 1);
    }

    pub fn set(&mut self, index: usize, value: *const UnicodeValueStorage) {
        assert!(index < self.len_relaxed());
        let _roots = crate::gc_roots::push_roots();
        let slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(value as PyObjectRef);
        self.barrier();
        unsafe { *self.base().add(index) = crate::gc_roots::shadow_stack_get(slot) };
    }

    pub fn remove(&mut self, index: usize) -> *const UnicodeValueStorage {
        assert!(index < self.len_relaxed());
        // rlist.py `ll_pop_nonneg`: `ll_getitem_fast` then `ll_delitem_nonneg`.
        let value = self.getitem_unerased(index);
        let newlength = self.len_relaxed() - 1;
        unsafe {
            // rlist.py `ll_delitem_nonneg`: `ll_arraymove` then
            // `ll_setitem_fast(newlength, null)` then `_ll_resize_le`.
            crate::object_array::ll_arraymove_items_block(
                self.block,
                index as i64 + 1,
                index as i64,
                (newlength - index) as i64,
            );
            crate::object_array::items_block_set_ref(self.block, newlength, std::ptr::null_mut());
        }
        self.set_len_relaxed(newlength);
        value
    }

    pub fn pop(&mut self) -> *const UnicodeValueStorage {
        assert!(self.len_relaxed() > 0);
        let value = self.as_slice()[self.len_relaxed() - 1];
        self.set_len_relaxed(self.len_relaxed() - 1);
        unsafe { *self.base().add(self.len_relaxed()) = std::ptr::null_mut() };
        value
    }

    /// `rlist.py ll_reverse`: swap through `ll_setitem_fast`. Each store is
    /// `setarrayitem_gc`, whose barrier is `write_barrier_from_array(array,
    /// index)` (`framework.py` `transform_generic_set`). Nothing collects
    /// inside the loop, so the slot write is raw (no pin).
    pub fn reverse(&mut self) {
        let length = self.len_relaxed() as isize;
        let mut i = 0;
        let mut length_1_i = length - 1 - i;
        while i < length_1_i {
            let tmp = unsafe { *self.base().add(i as usize) };
            if !self.block.is_null() {
                crate::gc_hook::try_gc_write_barrier_from_array(
                    self.block as crate::gc_hook::GCREF,
                    i as usize,
                );
            }
            unsafe {
                *self.base().add(i as usize) = *self.base().add(length_1_i as usize);
            }
            if !self.block.is_null() {
                crate::gc_hook::try_gc_write_barrier_from_array(
                    self.block as crate::gc_hook::GCREF,
                    length_1_i as usize,
                );
            }
            unsafe {
                *self.base().add(length_1_i as usize) = tmp;
            }
            i += 1;
            length_1_i -= 1;
        }
    }

    pub fn splice(
        &mut self,
        start: usize,
        remove_count: usize,
        values: &[*const UnicodeValueStorage],
    ) {
        let old_len = self.len_relaxed();
        let start = start.min(old_len);
        let removed = remove_count.min(old_len - start);
        let new_len = old_len - removed + values.len();
        let _roots = crate::gc_roots::push_roots();
        let root_base = crate::gc_roots::shadow_stack_len();
        for &value in values {
            let _ = crate::gc_roots::pin_root(value as PyObjectRef);
        }
        assert!(
            new_len <= self.capacity(),
            "UnicodeArray splice needs {new_len} slots but capacity is {}; \
             reserve through W_ListObject::ascii_grow first",
            self.capacity(),
        );
        self.barrier();
        self.before_move_barrier();
        unsafe {
            let base = self.base();
            std::ptr::copy(
                base.add(start + removed),
                base.add(start + values.len()),
                old_len - start - removed,
            );
            self.set_len_relaxed(new_len);
            for i in 0..values.len() {
                *base.add(start + i) = crate::gc_roots::shadow_stack_get(root_base + i);
            }
            for i in new_len..old_len {
                *base.add(i) = std::ptr::null_mut();
            }
        }
    }

    pub fn drain(&mut self, range: std::ops::Range<usize>) {
        assert!(range.start <= range.end && range.end <= self.len_relaxed());
        let count = range.end - range.start;
        if count == 0 {
            return;
        }
        self.before_move_barrier();
        unsafe {
            let base = self.base();
            std::ptr::copy(
                base.add(range.end),
                base.add(range.start),
                self.len_relaxed() - range.end,
            );
            for i in self.len_relaxed() - count..self.len_relaxed() {
                *base.add(i) = std::ptr::null_mut();
            }
        }
        self.set_len_relaxed(self.len_relaxed() - count);
    }

    pub fn clear(&mut self) {
        unsafe {
            for i in 0..self.len_relaxed() {
                *self.base().add(i) = std::ptr::null_mut();
            }
        }
        self.set_len_relaxed(0);
    }
}

impl Drop for UnicodeArray {
    fn drop(&mut self) {
        unsafe { dealloc_list_items_block(self.block) };
    }
}

impl Index<usize> for UnicodeArray {
    type Output = *const UnicodeValueStorage;

    fn index(&self, index: usize) -> &Self::Output {
        &self.as_slice()[index]
    }
}

impl IndexMut<usize> for UnicodeArray {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.as_mut_slice()[index]
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_object__unicode_array.rs"
    ));
}
