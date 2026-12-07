//! Arena-owned wide constant cells.
//!
//! `history.py` `ConstInt` / `ConstFloat` / `ConstPtr` are GC boxes in the
//! translated nursery. `ByteTraceIter::_untag` (`opencoder.py
//! TraceIterator._untag`) mints them on decode. These 8 KiB chunks are the
//! compile-arena analogue of that nursery; the payload is [`WideStored`],
//! never a raw `GcRef` address.

use std::alloc::Layout;
use std::cell::Cell;
use std::mem;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::compile_arena::CompileArena;
use crate::value::{Type, Value};

const CONST_CHUNK_BYTES: usize = 8 * 1024;
const CONST_ARENA_SLOT: usize = 1 << (usize::BITS - 2);

#[cfg(debug_assertions)]
const RELEASED_STRONG: usize = usize::MAX;

/// What a wide constant stores. `Ref` is a [`crate::const_ptr_table`]
/// index (`history.py` `ConstPtr`), not the referent address.
#[derive(Clone, Copy, Debug)]
pub(crate) enum WideStored {
    Int(i64),
    Float(f64),
    Ref(u32),
    Void,
}

#[repr(C)]
struct ConstInner {
    strong: Cell<usize>,
    value: Cell<WideStored>,
}

#[repr(C)]
struct ConstChunkHeader {
    live: AtomicUsize,
}

#[derive(Debug)]
pub(crate) struct ConstChunkCursor {
    base: Cell<*mut u8>,
    next: Cell<usize>,
    #[cfg(test)]
    chunks_allocated: Cell<usize>,
}

/// Owning handle of one arena-chunk constant cell (`history.py` `ConstInt`
/// / `ConstFloat` / `ConstPtr`). A `_forwarded` Const terminal and a wide
/// `Op` stamp each own one transferred handle.
pub struct ConstRc {
    ptr: NonNull<ConstInner>,
}

const fn const_chunk_first_slot_offset() -> usize {
    std::mem::size_of::<ConstChunkHeader>().next_multiple_of(std::mem::align_of::<ConstInner>())
}

pub(crate) const fn const_chunk_capacity() -> usize {
    (CONST_CHUNK_BYTES - const_chunk_first_slot_offset()) / std::mem::size_of::<ConstInner>()
}

const _: () = {
    assert!(const_chunk_capacity() >= 16);
    assert!(std::mem::align_of::<ConstInner>() <= CONST_CHUNK_BYTES);
    assert!(std::mem::align_of::<ConstInner>() >= 8);
    assert!(std::mem::offset_of!(ConstInner, value) % 8 == 0);
};

fn const_chunk_layout() -> Layout {
    Layout::from_size_align(CONST_CHUNK_BYTES, CONST_CHUNK_BYTES).unwrap()
}

fn const_chunk_header(slot: *mut ConstInner) -> *const ConstChunkHeader {
    ((slot as usize) & !(CONST_CHUNK_BYTES - 1)) as *const ConstChunkHeader
}

fn const_chunk_sub(header: *const ConstChunkHeader, n: usize) {
    if n == 0 {
        return;
    }
    // SAFETY: `header` is the start of a `CONST_CHUNK_BYTES`-aligned chunk
    // allocated by `ConstChunkCursor::alloc`; `live` starts at capacity and
    // only this function subtracts.
    let prev = unsafe { (*header).live.fetch_sub(n, Ordering::AcqRel) };
    debug_assert!(prev >= n);
    if prev == n {
        // SAFETY: `live` reached zero, so no `ConstInner` slot in this chunk
        // is still referenced; the layout matches `const_chunk_layout`.
        unsafe {
            std::alloc::dealloc(header as *mut u8, const_chunk_layout());
        }
    }
}

impl ConstChunkCursor {
    pub(crate) const fn new() -> Self {
        Self {
            base: Cell::new(ptr::null_mut()),
            next: Cell::new(0),
            #[cfg(test)]
            chunks_allocated: Cell::new(0),
        }
    }

    fn alloc(&self) -> NonNull<ConstInner> {
        let capacity = const_chunk_capacity();
        if self.base.get().is_null() || self.next.get() == capacity {
            self.retire();
            let layout = const_chunk_layout();
            // SAFETY: `layout` is a non-zero power-of-two chunk; the pointer
            // is written as a header plus `ConstInner` slots before any read.
            let raw = unsafe { std::alloc::alloc(layout) };
            if raw.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            // SAFETY: `raw` is aligned to `CONST_CHUNK_BYTES` and exclusive.
            unsafe {
                (raw as *mut ConstChunkHeader).write(ConstChunkHeader {
                    live: AtomicUsize::new(capacity),
                });
            }
            self.base.set(raw);
            self.next.set(0);
            #[cfg(test)]
            self.chunks_allocated.set(self.chunks_allocated.get() + 1);
        }
        let next = self.next.get();
        // SAFETY: `next < capacity` and the chunk holds `capacity` slots
        // after `const_chunk_first_slot_offset`.
        let slot = unsafe {
            self.base
                .get()
                .add(const_chunk_first_slot_offset() + next * std::mem::size_of::<ConstInner>())
                as *mut ConstInner
        };
        self.next.set(next + 1);
        // SAFETY: `slot` is in-range in the current chunk.
        unsafe { NonNull::new_unchecked(slot) }
    }

    fn retire(&self) {
        let base = self.base.get();
        if !base.is_null() {
            const_chunk_sub(
                base as *const ConstChunkHeader,
                const_chunk_capacity() - self.next.get(),
            );
            self.base.set(ptr::null_mut());
            self.next.set(0);
        }
    }

    #[cfg(test)]
    pub(crate) fn chunks_allocated(&self) -> usize {
        self.chunks_allocated.get()
    }
}

impl Drop for ConstChunkCursor {
    fn drop(&mut self) {
        self.retire();
    }
}

impl ConstRc {
    pub(crate) fn new_in(arena: &CompileArena, stored: WideStored) -> Self {
        let ptr = arena.const_cursor().alloc();
        // SAFETY: `alloc` returns an exclusive uninitialized `ConstInner` slot.
        unsafe {
            ptr.as_ptr().write(ConstInner {
                strong: Cell::new(1 | CONST_ARENA_SLOT),
                value: Cell::new(stored),
            });
        }
        ConstRc { ptr }
    }

    #[cfg(test)]
    pub(crate) fn ptr_eq(this: &Self, other: &Self) -> bool {
        this.ptr == other.ptr
    }

    pub(crate) fn as_ptr(this: &Self) -> *const Cell<WideStored> {
        // SAFETY: `ptr` names a live `ConstInner`.
        unsafe { ptr::addr_of!((*this.ptr.as_ptr()).value) }
    }

    pub(crate) fn into_raw(this: ConstRc) -> *const Cell<WideStored> {
        let p = Self::as_ptr(&this);
        mem::forget(this);
        p
    }

    #[cfg(test)]
    pub(crate) fn strong_count(this: &Self) -> usize {
        // SAFETY: the handle keeps the inner alive.
        let w = unsafe { this.ptr.as_ref().strong.get() };
        #[cfg(debug_assertions)]
        if w == RELEASED_STRONG {
            return w;
        }
        w & !CONST_ARENA_SLOT
    }

    #[cfg(any(debug_assertions, feature = "jit-audits"))]
    pub(crate) fn is_arena_slot(this: &Self) -> bool {
        // SAFETY: the handle keeps the inner alive.
        let w = unsafe { this.ptr.as_ref().strong.get() };
        #[cfg(debug_assertions)]
        if w == RELEASED_STRONG {
            return false;
        }
        w & CONST_ARENA_SLOT != 0
    }

    pub(crate) fn stored(&self) -> WideStored {
        #[cfg(debug_assertions)]
        Self::debug_assert_live(Self::as_ptr(self));
        // SAFETY: the handle keeps the inner alive.
        unsafe { self.ptr.as_ref().value.get() }
    }

    pub(crate) fn ref_index(&self) -> Option<u32> {
        match self.stored() {
            WideStored::Ref(index) => Some(index),
            _ => None,
        }
    }

    pub(crate) fn value(&self) -> Value {
        stored_value(self.stored())
    }

    /// SAFETY: `value` must point at the `value` field of a live `ConstInner`
    /// whose handle count is transferred to the returned `ConstRc`.
    pub(crate) unsafe fn from_raw(value: *const Cell<WideStored>) -> Self {
        let offset = std::mem::offset_of!(ConstInner, value);
        let inner = (value as usize).wrapping_sub(offset) as *mut ConstInner;
        #[cfg(debug_assertions)]
        debug_assert!(
            // SAFETY: `inner` is the `ConstInner` that owns `value`.
            unsafe { (*inner).strong.get() != RELEASED_STRONG },
            "use of a released Const"
        );
        ConstRc {
            // SAFETY: `value` is the in-struct `value` field of a `ConstInner`.
            ptr: unsafe { NonNull::new_unchecked(inner) },
        }
    }

    #[inline(always)]
    pub(crate) fn debug_assert_live(ptr: *const Cell<WideStored>) {
        #[cfg(debug_assertions)]
        {
            let offset = std::mem::offset_of!(ConstInner, value);
            let inner = (ptr as usize).wrapping_sub(offset) as *mut ConstInner;
            debug_assert!(
                // SAFETY: `ptr` is `ConstRc::as_ptr` of a live cell, or the
                // caller is about to assert that it is not released.
                unsafe { (*inner).strong.get() != RELEASED_STRONG },
                "use of a released Const"
            );
        }
        #[cfg(not(debug_assertions))]
        let _ = ptr;
    }
}

impl Clone for ConstRc {
    #[inline]
    fn clone(&self) -> Self {
        // SAFETY: the handle keeps the inner alive.
        let inner = unsafe { self.ptr.as_ref() };
        #[cfg(debug_assertions)]
        debug_assert!(
            inner.strong.get() != RELEASED_STRONG,
            "use of a released Const"
        );
        inner.strong.set(inner.strong.get() + 1);
        ConstRc { ptr: self.ptr }
    }
}

impl Drop for ConstRc {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: the handle keeps the inner alive until this drop.
        let inner = unsafe { self.ptr.as_ref() };
        #[cfg(debug_assertions)]
        debug_assert!(
            inner.strong.get() != RELEASED_STRONG,
            "use of a released Const"
        );
        let w = inner.strong.get();
        let n = w - 1;
        if n & !CONST_ARENA_SLOT == 0 {
            release_const_inner(self.ptr);
        } else {
            inner.strong.set(n);
        }
    }
}

#[cold]
#[inline(never)]
fn release_const_inner(ptr: NonNull<ConstInner>) {
    #[cfg(debug_assertions)]
    // SAFETY: last handle; the slot is not reused until the chunk frees.
    unsafe {
        (*ptr.as_ptr()).strong.set(RELEASED_STRONG);
    }
    // SAFETY: last handle; `value` is initialized.
    unsafe {
        ptr::drop_in_place(&mut (*ptr.as_ptr()).value);
    }
    const_chunk_sub(const_chunk_header(ptr.as_ptr()), 1);
}

impl std::fmt::Debug for ConstRc {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("ConstRc").field(&self.stored()).finish()
    }
}

pub(crate) fn store_wide(value: Value) -> WideStored {
    match value {
        Value::Int(v) => WideStored::Int(v),
        Value::Float(v) => WideStored::Float(v),
        Value::Ref(r) => WideStored::Ref(crate::const_ptr_table::intern(r)),
        Value::Void => WideStored::Void,
    }
}

#[inline]
pub(crate) fn wide_stored_type(stored: WideStored) -> Type {
    match stored {
        WideStored::Int(_) => Type::Int,
        WideStored::Float(_) => Type::Float,
        WideStored::Ref(_) => Type::Ref,
        WideStored::Void => Type::Void,
    }
}

#[inline]
pub(crate) fn stored_value(stored: WideStored) -> Value {
    match stored {
        WideStored::Int(v) => Value::Int(v),
        WideStored::Float(v) => Value::Float(v),
        WideStored::Ref(index) => Value::Ref(crate::const_ptr_table::resolve(index)),
        WideStored::Void => Value::Void,
    }
}

#[inline]
pub(crate) fn stored_same(a: WideStored, b: WideStored) -> bool {
    match (a, b) {
        (WideStored::Int(x), WideStored::Int(y)) => x == y,
        (WideStored::Float(x), WideStored::Float(y)) => x.to_bits() == y.to_bits(),
        (WideStored::Ref(x), WideStored::Ref(y)) => x == y,
        (WideStored::Void, WideStored::Void) => true,
        _ => false,
    }
}

pub(crate) fn stored_to_opref(stored: WideStored) -> crate::resoperation::OpRef {
    match stored {
        WideStored::Int(v) => crate::resoperation::OpRef::const_int(v),
        WideStored::Float(v) => crate::resoperation::OpRef::const_float(v),
        WideStored::Ref(index) => crate::resoperation::OpRef::ConstPtr(index),
        WideStored::Void => crate::resoperation::OpRef::NONE,
    }
}
