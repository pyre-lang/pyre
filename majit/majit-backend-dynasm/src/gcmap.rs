//! llsupport/gcmap.py: GC bitmap allocation helpers.

use crate::arch::WORD;
use crate::regalloc::DataBlockWrapper;

/// `gcmap.py allocate_gcmap`: the map is part of the loop's data blocks, so
/// `free_loop_and_bridges` frees it with the code. A frame that still names
/// it has a guard of the loop in `jf_descr` or `jf_force_descr`, whose
/// `rd_loop_token` keeps the loop.
///
/// Where `malloc_aligned` raises `MemoryError` upstream, the map is null and
/// `MachineDataBlockWrapper.done` returns the error, before anything of the
/// assembly is published.
pub(crate) fn allocate_gcmap(
    datablockwrapper: &DataBlockWrapper,
    frame_depth: usize,
    fixed_size: usize,
) -> *mut usize {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let size = frame_depth + fixed_size;
        let malloc_size = (size / WORD / 8 + 1) + 1;
        let mut wrapper = datablockwrapper.borrow_mut();
        let rawgcmap = match wrapper.malloc_aligned(WORD * malloc_size, WORD) {
            Ok(addr) => addr as *mut usize,
            Err(err) => {
                wrapper.defer_error(err);
                return std::ptr::null_mut();
            }
        };
        // `compile_loop` / `compile_bridge` hold `AssemblerWriting::enter`
        // here, as for `park_float_const`.
        unsafe {
            rawgcmap.write(malloc_size - 1);
            rawgcmap.add(1).write_bytes(0, malloc_size - 1);
        }
        rawgcmap
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (frame_depth, fixed_size, WORD);
        match *datablockwrapper {}
    }
}

/// `BaseAssembler.gcmap_for_finish`: one word with bit 0 set, allocated once
/// per cpu and never freed (`track_allocation=False`). A finished frame's
/// `jf_descr` keeps no loop.
pub(crate) fn gcmap_for_finish() -> &'static [usize; 2] {
    Box::leak(Box::new([1, 1]))
}

#[expect(
    clippy::not_unsafe_ptr_arg_deref,
    reason = "this mirrors RPython's GC-map primitive: callers receive the pointer only from allocate_gcmap, and the null check is intentionally part of the total safe helper contract"
)]
pub fn gcmap_set_bit(gcmap: *mut usize, index: usize) {
    if gcmap.is_null() {
        return;
    }
    let word_index = index / (WORD * 8);
    let bit_index = index % (WORD * 8);
    unsafe {
        *gcmap.add(1 + word_index) |= 1usize << bit_index;
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::sync::Arc;

    use majit_backend::{AsmMemoryManager, MachineDataBlockWrapper};

    use super::*;

    /// The emission goes on with a null map, and `done` rejects the assembly.
    #[test]
    fn a_failed_map_allocation_is_returned_by_done() {
        let manager = AsmMemoryManager::new_isolated(Arc::default());
        let wrapper = Rc::new(RefCell::new(MachineDataBlockWrapper::new(manager)));
        let gcmap = allocate_gcmap(&wrapper, 1 << 58, 0);
        assert!(gcmap.is_null());
        gcmap_set_bit(gcmap, 3);
        assert!(wrapper.borrow_mut().done().is_err());
        assert!(wrapper.borrow_mut().done().unwrap().is_empty());
    }
}
