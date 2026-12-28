use crate::object_array::{
    ItemsBlock, TYPED_ITEMS_BLOCK_ITEMS_OFFSET, TypedItemsBlock, alloc_typed_items_block,
    dealloc_typed_items_block, gc_float_array_gc_type_id,
};

/// Unboxed `float` list storage — `listobject.py` FloatListStrategy
/// `lstorage = erase([float])`, i.e. a `Ptr(GcArray(Float))`.
///
/// `rlist.py:116` `LIST = GcStruct("list", ("length", Signed), ("items",
/// Ptr(GcArray(item))))`: the live length is `len` and the items array is the
/// length-prefixed [`TypedItemsBlock`] (`[capacity][f64...]`) reached through
/// `block`. The items base and allocated capacity are read from `block` on
/// demand — there is no cached interior pointer, so the JIT addresses the array
/// as a GC ref (`GetfieldGcR(block) → GetarrayitemGcF`) the gcmap relocates.
#[repr(C)]
pub struct FloatArray {
    /// `Ptr(GcArray(Float))` — the backing block (`l.items`). Null in the empty
    /// form ([`FloatArray::empty`]), where the live length and the allocated
    /// capacity are both zero.
    pub block: *mut TypedItemsBlock,
    /// Live length (rlist.py `("length", Signed)`) that [`Self::erase`] hands
    /// to the list.
    len: usize,
}

impl FloatArray {
    /// Items base pointer (`&l.items[0]`), derived from `block`. The
    /// [`crate::int_array::IntArray::base`] twin — see it for why the empty
    /// form's null `block` is offset rather than branched on.
    #[inline]
    fn base(&self) -> *mut f64 {
        (self.block as *mut u8).wrapping_add(TYPED_ITEMS_BLOCK_ITEMS_OFFSET) as *mut f64
    }

    /// The [`crate::int_array::IntArray::empty`] twin.
    #[inline]
    pub fn empty() -> Self {
        Self {
            block: std::ptr::null_mut(),
            len: 0,
        }
    }

    pub fn from_vec(values: Vec<f64>) -> Self {
        let len = values.len();
        let block = unsafe { alloc_typed_items_block(len, gc_float_array_gc_type_id()) };
        if crate::gc_hook::gc_alloc_failed_pending() && block.is_null() {
            return Self::empty();
        }
        let arr = Self { block, len };
        unsafe {
            std::ptr::copy_nonoverlapping(values.as_ptr(), arr.base(), len);
        }
        arr
    }

    /// `strategy.erase(l)`: the block word and the length. Ownership of the
    /// block moves with the parts.
    pub fn erase(self) -> (*mut ItemsBlock, usize) {
        let array = std::mem::ManuallyDrop::new(self);
        (array.block as *mut ItemsBlock, array.len)
    }

    /// `AbstractUnwrappedStrategy.get_empty_storage(sizehint)` for floats.
    pub fn with_capacity(capacity: usize) -> Self {
        if capacity == 0 {
            return Self::empty();
        }
        let block = unsafe { alloc_typed_items_block(capacity, gc_float_array_gc_type_id()) };
        if crate::gc_hook::gc_alloc_failed_pending() && block.is_null() {
            return Self::empty();
        }
        Self { block, len: 0 }
    }

    /// Pin `block` on the shadow stack and return its slot. The
    /// [`crate::int_array::IntArray::pin_block`] twin — see it for the
    /// nursery relocation and large-block liveness rules.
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
}

impl Drop for FloatArray {
    fn drop(&mut self) {
        unsafe {
            dealloc_typed_items_block(self.block);
        }
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_object__float_array.rs"
    ));
}
