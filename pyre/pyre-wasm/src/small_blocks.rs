//! The global allocator of the module: pages of small blocks in front of the
//! platform allocator.
//!
//! dlmalloc, the allocator of `std` on wasm32, searches its bins and merges
//! neighbours on every call. The interpreter and the tracer mostly allocate
//! small blocks that they free soon, as the native binaries do with mimalloc.
//! A block of up to [`MAX_SMALL`] bytes therefore comes from a page of blocks
//! of its size. A page whose blocks are all free can serve another size. The
//! pages are parts of chunks of [`CHUNK`] bytes, which are not given back to
//! the platform allocator.

use std::alloc::{GlobalAlloc, Layout};
use std::cell::UnsafeCell;
use std::ptr::null_mut;

/// Size step and alignment of the small blocks.
const STEP: usize = 16;
const MAX_SMALL: usize = 512;
/// Size and alignment of a page.
const PAGE: usize = 8 * 1024;
const CHUNK: usize = 16 * PAGE;
/// Offset of the first block in a page.
const FIRST: usize = size_of::<Page>().next_multiple_of(STEP);
const LISTS: usize = MAX_SMALL / STEP + 1;

struct FreeBlock {
    next: *mut FreeBlock,
}

/// The start of a page.
struct Page {
    free: *mut FreeBlock,
    /// Blocks that are allocated.
    used: u32,
    /// Offset of the part that was never handed out.
    fresh: u32,
    /// The blocks have `list * STEP` bytes.
    list: u32,
    /// The page has no free block and is in no list.
    full: bool,
    prev: *mut Page,
    next: *mut Page,
}

struct Pages {
    /// `with_space[n]` lists the pages of blocks of `n * STEP` bytes. Blocks
    /// are taken from the first one.
    with_space: [*mut Page; LISTS],
    /// Pages without an allocated block, linked by `next`.
    empty: *mut Page,
}

impl Pages {
    unsafe fn link(&mut self, page: *mut Page) {
        unsafe {
            let first = &mut self.with_space[(*page).list as usize];
            (*page).prev = null_mut();
            (*page).next = *first;
            if !first.is_null() {
                (**first).prev = page;
            }
            *first = page;
        }
    }

    unsafe fn unlink(&mut self, page: *mut Page) {
        unsafe {
            let (prev, next) = ((*page).prev, (*page).next);
            if prev.is_null() {
                self.with_space[(*page).list as usize] = next;
            } else {
                (*prev).next = next;
            }
            if !next.is_null() {
                (*next).prev = prev;
            }
        }
    }

    /// Takes a page without an allocated block out of its list.
    unsafe fn retire(&mut self, page: *mut Page) {
        unsafe {
            self.unlink(page);
            (*page).next = self.empty;
            self.empty = page;
        }
    }
}

pub struct SmallBlocks<A> {
    pages: UnsafeCell<Pages>,
    parent: A,
}

// SAFETY: the module is built without the `atomics` target feature, so it has
// one thread.
#[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
unsafe impl<A> Sync for SmallBlocks<A> {}

#[inline(always)]
fn list_of(size: usize, align: usize) -> Option<usize> {
    (size <= MAX_SMALL && align <= STEP).then(|| size.div_ceil(STEP))
}

impl<A: GlobalAlloc> SmallBlocks<A> {
    pub const fn new(parent: A) -> Self {
        Self {
            pages: UnsafeCell::new(Pages {
                with_space: [null_mut(); LISTS],
                empty: null_mut(),
            }),
            parent,
        }
    }

    #[inline(always)]
    unsafe fn take(&self, list: usize) -> *mut u8 {
        // SAFETY: one thread, and the parent does not call this allocator.
        unsafe {
            let page = (&(*self.pages.get()).with_space)[list];
            if !page.is_null() {
                let block = (*page).free;
                if !block.is_null() {
                    (*page).free = (*block).next;
                    (*page).used += 1;
                    return block.cast();
                }
            }
            self.take_from_next_page(list)
        }
    }

    /// `take` when the first page of the list has no block on its free list.
    #[cold]
    #[inline(never)]
    unsafe fn take_from_next_page(&self, list: usize) -> *mut u8 {
        let size = list * STEP;
        // SAFETY: as in `take`.
        unsafe {
            loop {
                let mut page = (&(*self.pages.get()).with_space)[list];
                if page.is_null() {
                    page = self.empty_page();
                    if page.is_null() {
                        return null_mut();
                    }
                    page.write(Page {
                        free: null_mut(),
                        used: 0,
                        fresh: FIRST as u32,
                        list: list as u32,
                        full: false,
                        prev: null_mut(),
                        next: null_mut(),
                    });
                    (*self.pages.get()).link(page);
                }
                let block = (*page).free;
                let fresh = (*page).fresh as usize;
                if !block.is_null() {
                    (*page).free = (*block).next;
                    (*page).used += 1;
                    return block.cast();
                }
                if fresh + size <= PAGE {
                    (*page).fresh = (fresh + size) as u32;
                    (*page).used += 1;
                    return page.cast::<u8>().add(fresh);
                }
                (*self.pages.get()).unlink(page);
                (*page).full = true;
            }
        }
    }

    unsafe fn empty_page(&self) -> *mut Page {
        // SAFETY: as in `take`.
        unsafe {
            if (*self.pages.get()).empty.is_null() {
                let chunk = self
                    .parent
                    .alloc(Layout::from_size_align_unchecked(CHUNK, PAGE));
                if chunk.is_null() {
                    return null_mut();
                }
                let pages = &mut *self.pages.get();
                for offset in (0..CHUNK).step_by(PAGE).rev() {
                    let page = chunk.add(offset).cast::<Page>();
                    (*page).next = pages.empty;
                    pages.empty = page;
                }
            }
            let pages = &mut *self.pages.get();
            let page = pages.empty;
            pages.empty = (*page).next;
            page
        }
    }

    #[inline(always)]
    unsafe fn give(&self, block: *mut u8) {
        // SAFETY: as in `take`. The block has at least `STEP` bytes and lies in
        // a page that is aligned to its size.
        unsafe {
            let page = block
                .map_addr(|address| address & !(PAGE - 1))
                .cast::<Page>();
            let block = block.cast::<FreeBlock>();
            (*block).next = (*page).free;
            (*page).free = block;
            (*page).used -= 1;
            if (*page).used == 0 || (*page).full {
                self.page_has_space(page);
            }
        }
    }

    /// `give` freed the first block of a full page or the last one of a page.
    #[inline(never)]
    unsafe fn page_has_space(&self, page: *mut Page) {
        // SAFETY: as in `take`.
        unsafe {
            let pages = &mut *self.pages.get();
            if (*page).full {
                (*page).full = false;
                pages.link(page);
                // The page that was the first one until now may be empty.
                let next = (*page).next;
                if !next.is_null() && (*next).used == 0 {
                    pages.retire(next);
                }
            }
            // The first page stays: the next block of the size comes from it.
            if (*page).used == 0 && !(*page).prev.is_null() {
                pages.retire(page);
            }
        }
    }
}

// SAFETY: the layout alone tells a small block, so `dealloc` and `realloc` treat
// a block as `alloc` did. Every other layout goes to the parent.
unsafe impl<A: GlobalAlloc> GlobalAlloc for SmallBlocks<A> {
    #[inline(never)]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        match list_of(layout.size(), layout.align()) {
            Some(list) => unsafe { self.take(list) },
            None => unsafe { self.parent.alloc(layout) },
        }
    }

    #[inline(never)]
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let Some(list) = list_of(layout.size(), layout.align()) else {
            return unsafe { self.parent.alloc_zeroed(layout) };
        };
        unsafe {
            let block = self.take(list);
            if !block.is_null() {
                block.write_bytes(0, layout.size());
            }
            block
        }
    }

    #[inline(never)]
    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        match list_of(layout.size(), layout.align()) {
            Some(_) => unsafe { self.give(block) },
            None => unsafe { self.parent.dealloc(block, layout) },
        }
    }

    #[inline(never)]
    unsafe fn realloc(&self, block: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let old = list_of(layout.size(), layout.align());
        let new = list_of(new_size, layout.align());
        if old.is_none() && new.is_none() {
            return unsafe { self.parent.realloc(block, layout, new_size) };
        }
        if old == new {
            return block;
        }
        // SAFETY: the caller's contract gives a valid `new_size` for the alignment.
        unsafe {
            let new_layout = Layout::from_size_align_unchecked(new_size, layout.align());
            let new_block = self.alloc(new_layout);
            if !new_block.is_null() {
                let kept = layout.size().min(new_size);
                std::ptr::copy_nonoverlapping(block, new_block, kept);
                self.dealloc(block, layout);
            }
            new_block
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::alloc::System;
    use std::cell::Cell;

    /// Counts the calls that reach the parent; refuses them when `full`.
    struct Parent {
        calls: Cell<usize>,
        full: Cell<bool>,
    }

    unsafe impl GlobalAlloc for Parent {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            self.calls.set(self.calls.get() + 1);
            if self.full.get() {
                return null_mut();
            }
            unsafe { System.alloc(layout) }
        }
        unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
            unsafe { System.dealloc(block, layout) }
        }
    }

    fn blocks() -> SmallBlocks<Parent> {
        SmallBlocks::new(Parent {
            calls: Cell::new(0),
            full: Cell::new(false),
        })
    }

    fn layout(size: usize, align: usize) -> Layout {
        Layout::from_size_align(size, align).unwrap()
    }

    #[test]
    fn a_freed_block_is_the_next_one_of_its_size() {
        let a = blocks();
        unsafe {
            let first = a.alloc(layout(40, 8));
            let second = a.alloc(layout(40, 8));
            assert_eq!(second as usize - first as usize, 48);
            a.dealloc(first, layout(40, 8));
            assert_ne!(a.alloc(layout(56, 8)), first);
            assert_eq!(a.alloc(layout(33, 1)), first);
            assert_eq!(a.parent.calls.get(), 1);
        }
    }

    #[test]
    fn blocks_are_aligned_and_do_not_overlap() {
        let a = blocks();
        let mut live: Vec<(*mut u8, Layout, u8)> = Vec::new();
        let mut state = 12345u32;
        let mut random = |n: usize| {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (state >> 16) as usize % n
        };
        let holds = |&(block, layout, tag): &(*mut u8, Layout, u8)| unsafe {
            std::slice::from_raw_parts(block, layout.size())
                .iter()
                .all(|&byte| byte == tag)
        };
        for round in 0..20_000 {
            let tag = round as u8;
            match random(4) {
                0 if !live.is_empty() => {
                    let entry = live.swap_remove(random(live.len()));
                    assert!(holds(&entry));
                    unsafe { a.dealloc(entry.0, entry.1) };
                }
                1 if !live.is_empty() => {
                    let index = random(live.len());
                    let (block, old, old_tag) = live[index];
                    let new = layout(1 + random(700), old.align());
                    unsafe {
                        let block = a.realloc(block, old, new.size());
                        let kept = layout(old.size().min(new.size()), 1);
                        assert!(holds(&(block, kept, old_tag)));
                        block.write_bytes(tag, new.size());
                        live[index] = (block, new, tag);
                    }
                }
                kind => {
                    let layout = layout(1 + random(700), 1 << random(6));
                    unsafe {
                        let block = if kind == 2 {
                            let block = a.alloc_zeroed(layout);
                            assert!(holds(&(block, layout, 0)));
                            block
                        } else {
                            a.alloc(layout)
                        };
                        assert_eq!(block as usize % layout.align(), 0);
                        block.write_bytes(tag, layout.size());
                        live.push((block, layout, tag));
                    }
                }
            }
        }
        assert!(live.iter().all(holds));
    }

    #[test]
    fn a_refused_chunk_is_null_and_keeps_the_old_block() {
        let a = blocks();
        unsafe {
            let block = a.alloc(layout(16, 8));
            block.write_bytes(7, 16);
            a.parent.full.set(true);
            assert!(a.realloc(block, layout(16, 8), 4096).is_null());
            assert_eq!(*block.add(15), 7);
            assert!(blocks_are_refused(&a));
            a.dealloc(block, layout(16, 8));
            assert_eq!(a.alloc(layout(16, 8)), block);
        }
    }

    #[test]
    fn empty_pages_serve_other_sizes() {
        let a = blocks();
        for size in [16, 112, 512, 32, 304] {
            let live: Vec<_> = (0..(1 << 20) / size)
                .map(|_| unsafe { a.alloc(layout(size, 8)) })
                .collect();
            for block in live {
                unsafe { a.dealloc(block, layout(size, 8)) };
            }
        }
        // 1 MiB of blocks and the page starts.
        assert!(a.parent.calls.get() <= 9, "{}", a.parent.calls.get());
    }

    /// Uses the chunk up, then asks for one block more.
    fn blocks_are_refused(a: &SmallBlocks<Parent>) -> bool {
        for _ in 0..CHUNK / MAX_SMALL {
            if unsafe { a.alloc(layout(MAX_SMALL, 8)) }.is_null() {
                return true;
            }
        }
        false
    }
}
