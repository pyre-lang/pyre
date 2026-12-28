use crate::object_array::{ItemsBlock, alloc_list_items_block_gc, dealloc_list_items_block};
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
    /// Live length (rlist.py `("length", Signed)`) that [`Self::erase`] hands
    /// to the list.
    len: usize,
}

impl UnicodeArray {
    #[inline]
    pub fn empty() -> Self {
        Self {
            block: std::ptr::null_mut(),
            len: 0,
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
            len,
        }
    }

    /// `strategy.erase(l)`: the block word and the length. Ownership of the
    /// block moves with the parts.
    pub fn erase(self) -> (*mut ItemsBlock, usize) {
        let array = std::mem::ManuallyDrop::new(self);
        (array.block, array.len)
    }

    /// `AbstractUnwrappedStrategy.get_empty_storage(sizehint)` for ASCII text.
    ///
    /// `sizehint == 0` is rlist `ll_newemptylist`: the prebuilt empty
    /// `GcArray` so `arraylen_gc` / `getfield_gc_r(items)` is
    /// defined.
    pub fn with_capacity(capacity: usize) -> Self {
        if capacity == 0 {
            return Self {
                block: crate::object_array::ll_prebuilt_empty_items_block(),
                len: 0,
            };
        }
        let block = unsafe {
            crate::object_array::grow_list_items_block_gc(std::ptr::null_mut(), capacity, 0)
        };
        if crate::gc_hook::gc_alloc_failed_pending() && block.is_null() {
            return Self::empty();
        }
        Self { block, len: 0 }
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
}

impl Drop for UnicodeArray {
    fn drop(&mut self) {
        unsafe { dealloc_list_items_block(self.block) };
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_object__unicode_array.rs"
    ));
}
