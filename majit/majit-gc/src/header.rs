//! Object header layout for GC-managed objects.
//!
//! Each GC object starts with one logical RPython word that stores both the
//! type ID (lower half) and GC flags (upper half), matching incminimark's
//! `HDR.tid` layout where `first_gcflag = 1 << (LONG_BIT//2)`.
//!
//! The Rust storage remains `u64` on wasm32 because GC payloads include
//! Rust values with eight-byte alignment.  Shrinking the physical prefix to
//! four bytes would misalign those payloads.  Only the low native-word-sized
//! part is semantically occupied there: 16 type-id bits followed by 16 flag
//! bits, just like a translated 32-bit PyPy.  The upper four bytes are ABI
//! padding, not an extension of either field.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};

use crate::GcFlags;

/// Number of bits reserved for the type ID in the lower half.
/// Defined in `majit-ir` so `FailDescrCell` can stamp the same word.
pub const TYPE_ID_BITS: u32 = majit_ir::GC_TYPE_ID_BITS;
pub const TYPE_ID_MASK: u64 = (1u64 << TYPE_ID_BITS) - 1;

/// Shift applied to `GcFlags` to position it in the upper half of the
/// logical header word. `GcFlags` declares each flag at position 0..N.
pub const FLAG_SHIFT: u32 = majit_ir::GC_FLAG_SHIFT;

/// One definition of the immortal-leaf header word, re-exported from
/// `majit-ir` (`init_gc_object_immortal` for type id 0).
pub use majit_ir::{
    GC_FLAG_SHIFT, GC_HEADER_WORD_SIZE, GC_IMMORTAL_LEAF_HEADER, GC_TYPE_ID_BITS,
    GCFLAG_NO_HEAP_PTRS, GCFLAG_TRACK_YOUNG_PTRS,
};

const _: () = assert!(GcHeader::SIZE == GC_HEADER_WORD_SIZE);
const _: () = assert!(FLAG_SHIFT == GC_FLAG_SHIFT);

/// `llarena.round_up_for_allocation` / `memory_alignment()`: objects align
/// to the wider of the physical header and a machine word.
pub const MEMORY_ALIGNMENT: usize = if GcHeader::ALIGN > std::mem::size_of::<usize>() {
    GcHeader::ALIGN
} else {
    std::mem::size_of::<usize>()
};

/// The sentinel value written into a forwarded nursery object's header.
/// Equivalent to incminimark's `tid = -42` in a native Signed word.
pub const FORWARDED_MARKER: u64 = (usize::MAX - 41) as u64;

/// Mimic-header word of an off-GC host jitframe (`alloc_off_gc_jitframe`).
///
/// `TypeRegistry::register` assigns `id = entries.len()`, so the first type
/// is 0. A nursery object is `GcHeader::new(type_id)` (`init_gc_object`
/// flags=0), so a type-0 JITFRAME's header word is also 0. Host blocks
/// used to zero that word, and `jitframe_is_off_gc_host` then handed the
/// GC replacement to `free_host_jitframe`.
///
/// Flag bit 16 of the header flag half: `_GCFLAG_FIRST_UNUSED` is bit 13,
/// and this GC already claimed 13/14/15 (`FINALIZER_REGISTERED`,
/// `FINALIZER_RUN`, `YOUNG_RAWMALLOC`). No `GcHeader::new` / `with_flags`
/// allocation sets it. `GCFLAG_NO_HEAP_PTRS` marks a prebuilt that still
/// holds no heap pointer (`init_gc_object_immortal`), not an off-heap
/// malloc, and pairing it with `GCFLAG_TRACK_YOUNG_PTRS` would enter the
/// write-barrier fast path. `GCFLAG_TRACK_YOUNG_PTRS` stays clear here so
/// that path still skips. On wasm32 the 16-bit flag half is full, so the
/// bit occupies the first padding bit of the physical `u64`, which a live
/// GC object leaves zero.
pub const OFF_GC_HOST_MARKER: u64 = 1u64 << (16 + FLAG_SHIFT);

const _: () = assert!(OFF_GC_HOST_MARKER != 0);
const _: () = assert!(OFF_GC_HOST_MARKER != FORWARDED_MARKER);
const _: () = assert!(
    OFF_GC_HOST_MARKER & (crate::GcFlags::GCFLAG_TRACK_YOUNG_PTRS.bits() << FLAG_SHIFT) == 0
);

/// GC object header, placed immediately before the object payload.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct GcHeader {
    /// Low native-word half: type ID. Next half: GC flags (shifted).
    /// On wasm32 the upper 32 bits are physical ABI padding: zero on a live
    /// object, and `FORWARDSTUB.forw` on a forwarding stub
    /// ([`GcHeader::set_forwarding_address`]).
    pub tid_and_flags: u64,
}

impl GcHeader {
    /// Size of the header in bytes.
    pub const SIZE: usize = std::mem::size_of::<GcHeader>();
    /// Alignment required by the fixed-width header word.
    ///
    /// This is wider than a native pointer on wasm32. Old-generation size
    /// classes must therefore use this alignment rather than pointer width.
    pub const ALIGN: usize = std::mem::align_of::<GcHeader>();

    /// Minimum object size in the nursery: header + one pointer (for forwarding).
    pub const MIN_NURSERY_OBJ_SIZE: usize = Self::SIZE + std::mem::size_of::<usize>();

    /// Create a new header with the given type ID and no flags set.
    pub fn new(type_id: u32) -> Self {
        assert!(
            u64::from(type_id) <= TYPE_ID_MASK,
            "GC type id {type_id} does not fit the {TYPE_ID_BITS}-bit header field"
        );
        GcHeader {
            tid_and_flags: type_id as u64,
        }
    }

    /// Create a new header with the given type ID and initial flags.
    pub fn with_flags(type_id: u32, raw_flags: GcFlags) -> Self {
        assert!(
            u64::from(type_id) <= TYPE_ID_MASK,
            "GC type id {type_id} does not fit the {TYPE_ID_BITS}-bit header field"
        );
        assert_eq!(
            raw_flags.bits() & !(TYPE_ID_MASK),
            0,
            "GC flags do not fit the {TYPE_ID_BITS}-bit header field"
        );
        GcHeader {
            tid_and_flags: (raw_flags.bits() << FLAG_SHIFT) | (type_id as u64),
        }
    }

    /// Extract the type ID from the lower bits.
    #[inline]
    pub fn type_id(self) -> u32 {
        (self.tid_and_flags & TYPE_ID_MASK) as u32
    }

    /// Extract the flags (shifted back to positions 0..N).
    ///
    /// A forwarded header sets every bit, so the read retains bits no
    /// constant names rather than dropping them.
    #[inline]
    pub fn flags(self) -> GcFlags {
        GcFlags::from_bits_retain(self.tid_and_flags >> FLAG_SHIFT)
    }

    /// Set a flag bit.
    #[inline]
    pub fn set_flag(&mut self, flag: GcFlags) {
        self.tid_and_flags |= flag.bits() << FLAG_SHIFT;
    }

    /// Clear a flag bit.
    #[inline]
    pub fn clear_flag(&mut self, flag: GcFlags) {
        self.tid_and_flags &= !(flag.bits() << FLAG_SHIFT);
    }

    /// Test whether a flag bit is set.
    #[inline]
    pub fn has_flag(self, flag: GcFlags) -> bool {
        self.tid_and_flags & (flag.bits() << FLAG_SHIFT) != 0
    }

    /// Check if this header indicates a forwarded object.
    ///
    /// Compare the logical native word (incminimark's one-`Signed` `tid`),
    /// not the physical `u64`. On wasm32 the upper 32 bits of a stub hold
    /// the forwarding address (`set_forwarding_address`), so a full `u64`
    /// compare against `FORWARDED_MARKER` would never match there.
    #[inline]
    pub fn is_forwarded(self) -> bool {
        (self.tid_and_flags as usize) == (FORWARDED_MARKER as usize)
    }

    /// Mark the header at `hdr` as forwarded and store the forwarding address
    /// in the native word immediately after the logical tid word.
    ///
    /// incminimark writes `tid = -42` into `HDR` (one `Signed`) and
    /// `FORWARDSTUB.forw` at `obj`. The logical tid here is one `usize`;
    /// on wasm32 that is the low half of the physical `u64` header, so
    /// `forw` occupies the padding half rather than the first payload
    /// word. A type-9 `ItemsBlock` keeps its `capacity` at `obj+0`.
    /// On 64-bit the logical word fills the header and `forw` is still
    /// the first payload word, matching a translated 64-bit PyPy.
    ///
    /// # Safety
    /// `hdr` must point to a valid `GcHeader`. On 64-bit, at least
    /// `size_of::<usize>()` bytes of payload must be writable. No other
    /// reference into either range may be alive for the duration of the call.
    #[inline]
    pub unsafe fn set_forwarding_address(hdr: *mut GcHeader, new_addr: usize) {
        unsafe {
            let words = hdr as *mut usize;
            words.write(FORWARDED_MARKER as usize);
            words.add(1).write(new_addr);
        }
    }

    /// Read the forwarding address from a forwarded object.
    ///
    /// # Safety
    /// `hdr` must point to a valid forwarded `GcHeader`
    /// (`(*hdr).is_forwarded()` must hold).
    #[inline]
    pub unsafe fn forwarding_address(hdr: *const GcHeader) -> usize {
        unsafe { (hdr as *const usize).add(1).read() }
    }
}

/// Raw pointer to the `GcHeader` preceding `obj_addr`.
///
/// Returns a raw pointer rather than a reference: upgrading this to `&mut`
/// at the call site creates a Unique retag, and any subsequent call through
/// `header_of` to the same address would invalidate that tag under stacked
/// borrows. Keeping the return raw lets callers re-derive a reference per
/// access (or skip the reference entirely) without producing overlapping
/// exclusive tags.
///
/// # Safety
/// `obj_addr` must point to valid memory with a `GcHeader` immediately
/// before it.
#[inline]
pub unsafe fn header_of(obj_addr: usize) -> *mut GcHeader {
    (obj_addr - GcHeader::SIZE) as *mut GcHeader
}

/// `incminimark.py write_barrier`'s test: true when the object's
/// `GCFLAG_TRACK_YOUNG_PTRS` bit is clear, so a barrier has nothing to do.
///
/// # Safety
/// `obj_addr` must be the address of a live GC object. Every one carries a
/// header: a collector's allocation, and equally a host block made while no
/// collector was installed ([`alloc_with_gc_header`],
/// [`alloc_zeroed_with_gc_header`]).
#[inline]
pub unsafe fn track_young_ptrs_is_clear(obj_addr: usize) -> bool {
    unsafe { !(*header_of(obj_addr)).has_flag(GcFlags::GCFLAG_TRACK_YOUNG_PTRS) }
}

/// Per-type GC metadata, mirroring the compile-time constants that
/// `gct_fv_gc_malloc` closes over:
///
/// ```python
/// type_id = self.get_type_id(TYPE)
/// c_type_id = rmodel.inputconst(TYPE_ID, type_id)
/// info = self.layoutbuilder.get_info(type_id)
/// c_size = rmodel.inputconst(lltype.Signed, info.fixedsize)
/// ```
///
/// In RPython these are inputconsts woven into the `direct_call` to
/// the malloc helper. Here they are associated items on the payload
/// type, surfaced through `malloc_typed` so the allocator can read
/// them without a runtime dispatch.
///
/// `TYPE_ID` must match the id returned by `gc.register_type` during
/// JitDriver init; a `debug_assert_eq!` there guards against drift.
pub trait GcType {
    /// Backend-registered GC type id, equal to `c_type_id` closed over
    /// by `gct_fv_gc_malloc`. Read at runtime so the value can be
    /// assigned by the JIT driver after `gc.register_type` returns —
    /// auto-id mode delivers the result through this accessor. Explicit
    /// `type_id = N` cells return `N` unchanged.
    fn type_id() -> u32;
    /// Fixed payload size in bytes, equal to `info.fixedsize` from
    /// `layoutbuilder.get_info`.
    const SIZE: usize;
}

/// Pointee of [`GCREF`]. `lltype.GcOpaqueType('GCREF')` (`llmemory.py`).
///
/// Never malloc'd and never passed to `gc.register_type`. `GcType` exists
/// so `DeclaredGcFacts` seeds this StructId as Gc; `history.py` `getkind`
/// of `Ptr(GcOpaqueType)` is then `'ref'`.
#[repr(C)]
pub struct GCREFOpaque {
    _private: [u8; 0],
}

impl GcType for GCREFOpaque {
    fn type_id() -> u32 {
        // No register_type row: the private field makes the type unconstructible, so no
        // malloc_typed call can name it.
        u32::MAX
    }
    const SIZE: usize = 0;
}

/// `llmemory.GCREF = Ptr(GcOpaqueType('GCREF'))`.
///
/// A thin pointer alias with the same machine ABI as `*mut u8`. `*mut u8` itself
/// stays `rffi.CCHARP` / `llmemory.Address` (`getkind` `'int'`).
#[allow(non_camel_case_types)]
pub type GCREF = *mut GCREFOpaque;

/// Allocate a value of type `T` behind a leading [`GcHeader`] and return the
/// payload pointer (`block + SIZE`).
///
/// `malloc_fixedsize` analog: reserve `size_gc_header + size` bytes,
/// `init_gc_object(result, typeid, flags=0)` at the block start, and return
/// `obj = result + size_gc_header`. A freshly allocated object carries no
/// flags, so the header word is exactly `type_id` (`GcHeader::new`). Callers
/// pass the object's GC type id (`malloc_typed` threads `GcType::type_id()`;
/// the untyped bridge and frames pass the object-root id 0).
///
/// The header's flags are all clear, so a write barrier reading `*(obj - SIZE)`
/// sees `TRACK_YOUNG_PTRS = 0` and skips the object. These objects are not yet
/// routed through the managed nursery allocator; they are leaked host
/// allocations, and the header is what lets the barrier read `*(obj - SIZE)`
/// without dereferencing foreign memory.
///
/// These are NOT incminimark's prebuilt family and must not be stamped
/// `NO_HEAP_PTRS | TRACK_YOUNG_PTRS` (`init_gc_object_immortal`). Upstream's
/// prebuilt objects are translation-time constants whose fields name other
/// prebuilt objects, which is what makes "an untouched prebuilt object is a
/// leaf" (incminimark.py) true. These blocks are allocated at
/// runtime and their reference fields are written directly at construction,
/// with no write barrier — so an untouched one DOES hold heap pointers, and
/// the targets are ordinary collectable objects that nothing else roots.
/// Claiming the flag makes the first barrier on any *other* field enter the
/// object into `prebuilt_root_objects`, after which a major traces every
/// `gc_ptr_offsets` slot, including the never-barriered ones whose targets
/// were already reclaimed. Measured on `synth/pickle_ctor_args`: the walk
/// reaches a freed `W_ListObject` through
/// `prebuilt+0x30 -> W_ListObject -> ItemsBlock[0]`, and under
/// `MAJIT_GC_NURSERY_POISON=1` that list reads back `length = 0xAAAA_AAAA_AAAA_AAAA`.
/// pyre's real prebuilt lifecycle is the interpreter-side dirty bit
/// (`mark_prebuilt_roots_dirty` / `PYRE_GC_PREBUILT_REMEMBER`) with explicit
/// per-structure walkers that resolve ownership before forwarding.
///
/// # Safety
/// - The result points past the header; it MUST NOT be passed to
///   `Box::from_raw` or freed at the payload pointer.
/// - `align_of::<T>() <= GcHeader::SIZE`, enforced at monomorphisation: a
///   wider alignment would move the payload off the fixed `obj - SIZE` offset.
pub fn alloc_with_gc_header<T>(value: T, type_id: u32) -> *mut T {
    alloc_with_gc_header_flags(value, GcHeader::new(type_id))
}

/// Dedicated host mapping for [`alloc_with_gc_header_immortal`]. MiniMark's
/// `get_actual_typeid` reads `HDR.tid` only inside nursery/oldgen
/// (`incminimark.py` `get_type_id`); a `std::alloc` immortal sits outside
/// those ranges, so the foreign classptr path would misread a non-object
/// payload. Birth here makes membership a range test over every published
/// segment. The typeid still lives on the header. Segments are `std::alloc`
/// (wasm32 has no mmap). An object never leaves this arena: when the current
/// segment is full a new one is published. There is no segment-count ceiling
/// (`incminimark.py` `external_malloc` has none); layout / OS failure returns
/// null so the caller can raise MemoryError.
const IMMORTAL_ARENA_FIRST_CAP: usize = 8 * 1024 * 1024;
const IMMORTAL_ARENA_MAX_SEG_CAP: usize = 64 * 1024 * 1024;

struct ImmortalSegment {
    /// Segment base, 0 until published with Release.
    base: AtomicUsize,
    cap: AtomicUsize,
    bump: AtomicUsize,
    next: AtomicPtr<ImmortalSegment>,
}

struct ImmortalArena {
    head: AtomicPtr<ImmortalSegment>,
    /// Last published segment; bump allocation loads this.
    tail: AtomicPtr<ImmortalSegment>,
    /// Count of published segments; sizes the next segment, not a ceiling.
    nseg: AtomicUsize,
    /// 0/1 grower lock so only one thread publishes the next segment.
    growing: AtomicUsize,
}

static IMMORTAL_ARENA: OnceLock<ImmortalArena> = OnceLock::new();

fn immortal_arena() -> &'static ImmortalArena {
    IMMORTAL_ARENA.get_or_init(|| ImmortalArena {
        head: AtomicPtr::new(std::ptr::null_mut()),
        tail: AtomicPtr::new(std::ptr::null_mut()),
        nseg: AtomicUsize::new(0),
        growing: AtomicUsize::new(0),
    })
}

fn segment_cap_for(idx: usize, min_total: usize) -> usize {
    let shift = idx.min(3);
    let mut cap = IMMORTAL_ARENA_FIRST_CAP.saturating_mul(1usize << shift);
    cap = cap.min(IMMORTAL_ARENA_MAX_SEG_CAP).max(min_total);
    let align = GcHeader::SIZE;
    cap.checked_add(align - 1)
        .map(|n| n & !(align - 1))
        .unwrap_or(min_total)
}

impl ImmortalArena {
    /// Publish one more segment sized for `min_total`. `true` means retry the
    /// bump (this thread or another published, or another is done growing).
    /// `false` is a hard failure: invalid layout or OS allocation returned null.
    fn try_grow(&self, expected_tail: *mut ImmortalSegment, min_total: usize) -> bool {
        if self
            .growing
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            while self.growing.load(Ordering::Acquire) != 0 {
                std::hint::spin_loop();
            }
            return true;
        }
        let cur = self.tail.load(Ordering::Acquire);
        if cur != expected_tail {
            self.growing.store(0, Ordering::Release);
            return true;
        }
        let idx = self.nseg.load(Ordering::Relaxed);
        let cap = segment_cap_for(idx, min_total);
        let Some(mem_layout) = std::alloc::Layout::from_size_align(cap, GcHeader::SIZE).ok() else {
            self.growing.store(0, Ordering::Release);
            return false;
        };
        let mem = unsafe { std::alloc::alloc(mem_layout) };
        if mem.is_null() {
            self.growing.store(0, Ordering::Release);
            return false;
        }
        let node_layout = std::alloc::Layout::new::<ImmortalSegment>();
        let node = unsafe { std::alloc::alloc(node_layout) as *mut ImmortalSegment };
        if node.is_null() {
            unsafe { std::alloc::dealloc(mem, mem_layout) };
            self.growing.store(0, Ordering::Release);
            return false;
        }
        unsafe {
            node.write(ImmortalSegment {
                base: AtomicUsize::new(mem as usize),
                cap: AtomicUsize::new(cap),
                bump: AtomicUsize::new(0),
                next: AtomicPtr::new(std::ptr::null_mut()),
            });
            if expected_tail.is_null() {
                self.head.store(node, Ordering::Release);
            } else {
                (*expected_tail).next.store(node, Ordering::Release);
            }
        }
        self.tail.store(node, Ordering::Release);
        self.nseg.store(idx + 1, Ordering::Release);
        self.growing.store(0, Ordering::Release);
        true
    }
}

fn alloc_immortal_raw(total: usize, align: usize) -> *mut u8 {
    let arena = immortal_arena();
    let align = align.max(1);
    let mask = align - 1;
    loop {
        let tail = arena.tail.load(Ordering::Acquire);
        if tail.is_null() {
            if !arena.try_grow(std::ptr::null_mut(), total) {
                return std::ptr::null_mut();
            }
            continue;
        }
        let seg = unsafe { &*tail };
        let base = seg.base.load(Ordering::Acquire);
        if base == 0 {
            std::hint::spin_loop();
            continue;
        }
        let cap = seg.cap.load(Ordering::Relaxed);
        let off = seg.bump.load(Ordering::Relaxed);
        let Some(aligned) = off.checked_add(mask).map(|n| n & !mask) else {
            if !arena.try_grow(tail, total) {
                return std::ptr::null_mut();
            }
            continue;
        };
        match aligned.checked_add(total) {
            Some(next) if next <= cap => {
                if seg
                    .bump
                    .compare_exchange_weak(off, next, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
                {
                    return (base + aligned) as *mut u8;
                }
            }
            _ => {
                if !arena.try_grow(tail, total) {
                    return std::ptr::null_mut();
                }
            }
        }
    }
}

/// Whether `addr` is a payload from [`alloc_with_gc_header_immortal`]'s arena.
///
/// `get_actual_typeid` uses this to read `HDR.tid` for prebuilts that are
/// not MiniMark nursery/oldgen objects (`w_not_implemented`, process-wide
/// `DictStrategyRef` holders, interned exact-str wrappers). Checks every
/// published segment.
#[inline]
pub fn is_immortal_header_payload(addr: usize) -> bool {
    let Some(arena) = IMMORTAL_ARENA.get() else {
        return false;
    };
    let mut p = arena.head.load(Ordering::Acquire);
    while !p.is_null() {
        let seg = unsafe { &*p };
        let base = seg.base.load(Ordering::Acquire);
        if base != 0 && addr >= base {
            let off = addr - base;
            let used = seg.bump.load(Ordering::Acquire);
            if off >= GcHeader::SIZE && off <= used {
                return true;
            }
        }
        p = seg.next.load(Ordering::Acquire);
    }
    false
}

/// [`alloc_with_gc_header`] for a genuine immortal leaf — `init_gc_object_immortal`
/// (`NO_HEAP_PTRS | TRACK_YOUNG_PTRS`), incminimark's prebuilt shape.
///
/// `GCFLAG_NO_HEAP_PTRS` asserts the object holds no heap pointer *yet*: while
/// it is set marking skips the object, and the first pointer written into it is
/// expected to clear the flag and enrol the object in `prebuilt_root_objects`.
/// Upstream does stamp prebuilt objects that have reference fields, because
/// those fields name other prebuilt objects and the GC transform puts a barrier
/// on every later store. Neither condition holds for a box allocated here in
/// general, so a payload may use this only if it is a leaf and stays one (the
/// `None` / `True` / `False` / `NotImplemented` / `Ellipsis` singletons, whose
/// whole body is a `PyObject` header with a null `w_class`), an interned
/// exact-str wrapper (`w_str_from_wtf8_immortal`: off-heap `w_class`, raw
/// `value` / `index_storage`), or if its constructor barriers the whole box
/// before anything can collect and every later reference store is barriered
/// too. An ordinary `#[pyre_class]` box does NOT qualify — its reference
/// fields are written at construction with no write barrier, so once the first
/// barrier on any other field opens the object, a major would follow those
/// never-updated slots into freed memory. See [`alloc_with_gc_header`] for the
/// measured failure that rule comes from.
pub fn alloc_with_gc_header_immortal<T>(value: T, type_id: u32) -> *mut T {
    const {
        assert!(
            std::mem::align_of::<T>() <= GcHeader::SIZE,
            "alloc_with_gc_header_immortal: align_of::<T>() exceeds GcHeader::SIZE; the fixed obj - SIZE header offset would misalign the payload",
        )
    };
    let header = GcHeader::with_flags(
        type_id,
        crate::GcFlags::GCFLAG_NO_HEAP_PTRS | crate::GcFlags::GCFLAG_TRACK_YOUNG_PTRS,
    );
    let Some(total) = GcHeader::SIZE.checked_add(std::mem::size_of::<T>()) else {
        return std::ptr::null_mut();
    };
    let align = std::mem::align_of::<T>().max(GcHeader::SIZE);
    let raw = alloc_immortal_raw(total, align);
    if raw.is_null() {
        return std::ptr::null_mut();
    }
    unsafe {
        (raw as *mut GcHeader).write(header);
        let ptr = raw.add(GcHeader::SIZE) as *mut T;
        ptr.write(value);
        ptr
    }
}

/// Varsize analogue of [`alloc_with_gc_header_immortal`].
///
/// `rstr.STR` is a `GcStruct` (`rstr.py`); a prebuilt `rpy_string` carries a
/// header stamped by `init_gc_object_immortal` (`gc/base.py` /
/// `incminimark.py`). `malloc_varsize` returns a GC `Ptr` (`history.py`
/// `getkind` `'ref'`), so the identity is [`GCREF`]. The payload address is
/// after the header; callers cast to `*mut u8` for `{hash, len, chars}`
/// writes (`llmemory.cast_ptr_to_adr` / `rffi.CCHARP`). A payload holds no
/// GC pointer, so it is a true leaf (`GCFLAG_NO_HEAP_PTRS |
/// GCFLAG_TRACK_YOUNG_PTRS`). Returns null on payload-size overflow, invalid
/// layout, or OS allocation failure (`incminimark.py` `external_malloc`
/// raises MemoryError).
///
/// `malloc_varsize` + `init_gc_object_immortal`. Opaque to the tracer so the
/// dispatcher does not look inside.
#[majit_macros::dont_look_inside]
pub fn alloc_varsize_with_gc_header_immortal(payload_size: usize, type_id: u32) -> GCREF {
    alloc_varsize_with_gc_header_immortal_zeroed_flag(payload_size, type_id, false) as GCREF
}

/// [`alloc_varsize_with_gc_header_immortal`] with the payload bytes cleared.
#[majit_macros::dont_look_inside]
pub fn alloc_varsize_with_gc_header_immortal_zeroed(payload_size: usize, type_id: u32) -> GCREF {
    alloc_varsize_with_gc_header_immortal_zeroed_flag(payload_size, type_id, true) as GCREF
}

#[majit_macros::dont_look_inside]
fn varsize_immortal_layout(payload_size: usize) -> Option<std::alloc::Layout> {
    let total = GcHeader::SIZE.checked_add(payload_size)?;
    std::alloc::Layout::from_size_align(total, GcHeader::SIZE).ok()
}

#[majit_macros::dont_look_inside]
fn alloc_varsize_with_gc_header_immortal_zeroed_flag(
    payload_size: usize,
    type_id: u32,
    zeroed: bool,
) -> *mut u8 {
    let Some(layout) = varsize_immortal_layout(payload_size) else {
        return std::ptr::null_mut();
    };
    let raw = alloc_immortal_raw(layout.size(), layout.align());
    if raw.is_null() {
        return std::ptr::null_mut();
    }
    unsafe {
        (raw as *mut GcHeader).write(GcHeader::with_flags(
            type_id,
            crate::GcFlags::GCFLAG_NO_HEAP_PTRS | crate::GcFlags::GCFLAG_TRACK_YOUNG_PTRS,
        ));
        let payload = raw.add(GcHeader::SIZE);
        if zeroed {
            std::ptr::write_bytes(payload, 0, payload_size);
        }
        payload
    }
}

/// Reclaimable varsize analogue of [`alloc_with_gc_header`].
///
/// `rstr.py` `mallocstr` is `malloc(STR, length)` — a GC `malloc_varsize`,
/// not a prebuilt. Host fallback (no collector / unpublished tid) still
/// stamps `init_gc_object_immortal` so a write barrier skips the leaf, but
/// the block is a `std::alloc` payload [`dealloc_varsize_with_gc_header`]
/// frees. `malloc_varsize` returns a GC `Ptr` (`history.py` `getkind`
/// `'ref'`), so the identity is [`GCREF`]. Returns null on overflow,
/// invalid layout, or OS allocation failure (`external_malloc` MemoryError).
#[majit_macros::dont_look_inside]
pub fn alloc_varsize_with_gc_header(payload_size: usize, type_id: u32) -> GCREF {
    alloc_varsize_reclaimable_zeroed_flag(payload_size, type_id, false) as GCREF
}

/// [`alloc_varsize_with_gc_header`] with the payload bytes cleared.
#[majit_macros::dont_look_inside]
pub fn alloc_varsize_with_gc_header_zeroed(payload_size: usize, type_id: u32) -> GCREF {
    alloc_varsize_reclaimable_zeroed_flag(payload_size, type_id, true) as GCREF
}

fn alloc_varsize_reclaimable_zeroed_flag(
    payload_size: usize,
    type_id: u32,
    zeroed: bool,
) -> *mut u8 {
    let Some(layout) = varsize_immortal_layout(payload_size) else {
        return std::ptr::null_mut();
    };
    let raw = unsafe {
        if zeroed {
            std::alloc::alloc_zeroed(layout)
        } else {
            std::alloc::alloc(layout)
        }
    };
    if raw.is_null() {
        return std::ptr::null_mut();
    }
    unsafe {
        (raw as *mut GcHeader).write(GcHeader::with_flags(
            type_id,
            crate::GcFlags::GCFLAG_NO_HEAP_PTRS | crate::GcFlags::GCFLAG_TRACK_YOUNG_PTRS,
        ));
        raw.add(GcHeader::SIZE)
    }
}

/// Free a payload returned by [`alloc_varsize_with_gc_header`].
///
/// Arena payloads from [`alloc_varsize_with_gc_header_immortal`] are
/// prebuilts (`init_gc_object_immortal`) and are never deallocated. A
/// reclaimable host `std::alloc` block is freed.
///
/// # Safety
/// `payload` must be a live pointer from that allocator, and `payload_size`
/// must be the size passed at allocation.
#[majit_macros::dont_look_inside]
pub unsafe fn dealloc_varsize_with_gc_header(payload: GCREF, payload_size: usize) {
    if payload.is_null() {
        return;
    }
    if is_immortal_header_payload(payload as usize) {
        return;
    }
    let Some(layout) = varsize_immortal_layout(payload_size) else {
        return;
    };
    unsafe { std::alloc::dealloc((payload as *mut u8).sub(GcHeader::SIZE), layout) };
}

/// The `[GcHeader | payload]` layout of a host block holding `payload`.
fn host_block_layout(payload: std::alloc::Layout) -> Option<std::alloc::Layout> {
    assert!(
        payload.align() <= GcHeader::SIZE,
        "a payload aligned past GcHeader::SIZE cannot follow the header at the fixed obj - SIZE offset",
    );
    let total = GcHeader::SIZE.checked_add(payload.size())?;
    std::alloc::Layout::from_size_align(total, GcHeader::SIZE).ok()
}

/// `malloc(TYPE, flavor='gc', zero=True)` while no collector is installed:
/// a host block with a zeroed header in front of a zeroed payload.
///
/// `init_gc_object` gives every GC object a header, so a barrier tests the
/// flag word without asking who owns the object. The zero word answers that
/// test with "nothing to do", as for [`alloc_with_gc_header`]. Returns null
/// when the size overflows or the allocator refuses.
pub fn alloc_zeroed_with_gc_header(payload: std::alloc::Layout) -> *mut u8 {
    let Some(layout) = host_block_layout(payload) else {
        return std::ptr::null_mut();
    };
    // SAFETY: the header makes the size nonzero.
    let raw = unsafe { std::alloc::alloc_zeroed(layout) };
    if raw.is_null() {
        return raw;
    }
    // SAFETY: the payload starts `SIZE` bytes into the block.
    unsafe { raw.add(GcHeader::SIZE) }
}

/// Free a host block of [`alloc_with_gc_header`] or
/// [`alloc_zeroed_with_gc_header`]. The payload's drop glue is the caller's.
///
/// # Safety
/// `obj` must be a live payload address from one of the two, and `payload`
/// the payload's layout.
pub unsafe fn dealloc_with_gc_header(obj: *mut u8, payload: std::alloc::Layout) {
    let layout = host_block_layout(payload).expect("dealloc_with_gc_header: invalid layout");
    unsafe { std::alloc::dealloc(obj.sub(GcHeader::SIZE), layout) };
}

fn alloc_with_gc_header_flags<T>(value: T, header: GcHeader) -> *mut T {
    const {
        assert!(
            std::mem::align_of::<T>() <= GcHeader::SIZE,
            "alloc_with_gc_header: align_of::<T>() exceeds GcHeader::SIZE; the fixed obj - SIZE header offset would misalign the payload",
        )
    };
    let total = GcHeader::SIZE + std::mem::size_of::<T>();
    let align = std::mem::align_of::<T>().max(GcHeader::SIZE);
    let layout = std::alloc::Layout::from_size_align(total, align)
        .expect("alloc_with_gc_header: invalid layout");
    unsafe {
        let raw = std::alloc::alloc(layout);
        if raw.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        (raw as *mut GcHeader).write(header);
        let ptr = raw.add(GcHeader::SIZE) as *mut T;
        ptr.write(value);
        ptr
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GcFlags;

    #[test]
    fn test_new_header() {
        let hdr = GcHeader::new(42);
        assert_eq!(hdr.type_id(), 42);
        assert_eq!(hdr.flags(), GcFlags::empty());
    }

    #[test]
    fn host_blocks_answer_the_barrier_test_from_their_own_header() {
        let layout = std::alloc::Layout::new::<[u64; 3]>();
        let obj = alloc_zeroed_with_gc_header(layout);
        assert!(!obj.is_null());
        unsafe {
            assert_eq!(*(obj as *const [u64; 3]), [0; 3]);
            assert_eq!((*header_of(obj as usize)).tid_and_flags, 0);
            assert!(track_young_ptrs_is_clear(obj as usize));
            (*header_of(obj as usize)).set_flag(GcFlags::GCFLAG_TRACK_YOUNG_PTRS);
            assert!(!track_young_ptrs_is_clear(obj as usize));
            dealloc_with_gc_header(obj, layout);

            let typed = alloc_with_gc_header(5u32, 0);
            assert!(track_young_ptrs_is_clear(typed as usize));
            dealloc_with_gc_header(typed as *mut u8, std::alloc::Layout::new::<u32>());
        }
        let too_big = std::alloc::Layout::from_size_align(isize::MAX as usize - 7, 8).unwrap();
        assert!(alloc_zeroed_with_gc_header(too_big).is_null());
    }

    #[test]
    fn off_gc_host_marker_is_not_a_live_gc_header() {
        assert_ne!(GcHeader::new(0).tid_and_flags, OFF_GC_HOST_MARKER);
        let host = GcHeader {
            tid_and_flags: OFF_GC_HOST_MARKER,
        };
        assert!(!host.has_flag(GcFlags::GCFLAG_TRACK_YOUNG_PTRS));
        assert!(!host.is_forwarded());
    }

    #[test]
    fn immortal_leaf_header_matches_init_gc_object_immortal() {
        let hdr = GcHeader::with_flags(
            0,
            GcFlags::GCFLAG_NO_HEAP_PTRS | GcFlags::GCFLAG_TRACK_YOUNG_PTRS,
        );
        assert_eq!(hdr.tid_and_flags, GC_IMMORTAL_LEAF_HEADER);
        assert_eq!(GcHeader::SIZE, GC_HEADER_WORD_SIZE);
    }

    #[test]
    fn test_with_flags() {
        let hdr = GcHeader::with_flags(
            7,
            GcFlags::GCFLAG_TRACK_YOUNG_PTRS | GcFlags::GCFLAG_VISITED,
        );
        assert_eq!(hdr.type_id(), 7);
        assert!(hdr.has_flag(GcFlags::GCFLAG_TRACK_YOUNG_PTRS));
        assert!(hdr.has_flag(GcFlags::GCFLAG_VISITED));
        assert!(!hdr.has_flag(GcFlags::GCFLAG_PINNED));
    }

    #[test]
    fn test_set_clear_flag() {
        let mut hdr = GcHeader::new(1);
        assert!(!hdr.has_flag(GcFlags::GCFLAG_TRACK_YOUNG_PTRS));

        hdr.set_flag(GcFlags::GCFLAG_TRACK_YOUNG_PTRS);
        assert!(hdr.has_flag(GcFlags::GCFLAG_TRACK_YOUNG_PTRS));
        assert_eq!(hdr.type_id(), 1);

        hdr.clear_flag(GcFlags::GCFLAG_TRACK_YOUNG_PTRS);
        assert!(!hdr.has_flag(GcFlags::GCFLAG_TRACK_YOUNG_PTRS));
        assert_eq!(hdr.type_id(), 1);
    }

    #[test]
    fn test_forwarded_marker() {
        let mut hdr = GcHeader::new(100);
        assert!(!hdr.is_forwarded());

        hdr.tid_and_flags = FORWARDED_MARKER;
        assert!(hdr.is_forwarded());
    }

    #[cfg(target_pointer_width = "32")]
    #[test]
    fn forwarded_marker_ignores_physical_padding() {
        let mut hdr = GcHeader::new(9);
        hdr.tid_and_flags = FORWARDED_MARKER | (0x0107_83d8u64 << 32);
        assert!(
            hdr.is_forwarded(),
            "wasm32 padding in the high half of the physical u64 must not hide tid=-42"
        );
    }

    #[test]
    fn test_header_size() {
        assert_eq!(GcHeader::SIZE, 8);
    }

    #[test]
    fn logical_header_halves_follow_rpython_word_size() {
        assert_eq!(TYPE_ID_BITS, usize::BITS / 2);
        assert_eq!(FLAG_SHIFT, usize::BITS / 2);
        assert_eq!(FORWARDED_MARKER, (usize::MAX - 41) as u64);
    }

    #[test]
    fn has_shadow_lives_in_logical_flag_half() {
        let mut hdr = GcHeader::new(1);
        hdr.set_flag(GcFlags::GCFLAG_HAS_SHADOW);
        let bytes = hdr.tid_and_flags.to_le_bytes();
        let flag_byte = (FLAG_SHIFT / 8) as usize;
        assert_ne!(
            bytes[flag_byte], 0,
            "HAS_SHADOW must occupy the flags half at byte {flag_byte}"
        );
        // Physical header is 8 bytes on every target; wasm32's upper 4 are
        // padding. A store at obj-4 (byte 4) therefore cannot clear HAS_SHADOW.
        if FLAG_SHIFT < 32 {
            assert_eq!(&bytes[4..8], &[0, 0, 0, 0]);
        }
    }

    #[test]
    fn alloc_with_gc_header_prepends_header() {
        // Leaked: the payload pointer points past the header, so it must not
        // be freed.
        let p = alloc_with_gc_header(0xABCD_u64, 0x1357);
        unsafe {
            assert_eq!(*p, 0xABCD);
            let hdr = header_of(p as usize);
            // type id recorded; flags clear (init_gc_object flags=0).
            assert_eq!((*hdr).type_id(), 0x1357);
            assert_eq!((*hdr).flags(), GcFlags::empty());
            assert!(!(*hdr).has_flag(GcFlags::GCFLAG_TRACK_YOUNG_PTRS));
            assert!(!(*hdr).has_flag(GcFlags::GCFLAG_NO_HEAP_PTRS));
        }
        assert!(!is_immortal_header_payload(p as usize));
    }

    #[test]
    fn alloc_with_gc_header_immortal_is_an_arena_payload() {
        let p = alloc_with_gc_header_immortal(0xABCDu64, 0x99);
        unsafe {
            assert_eq!(*p, 0xABCD);
            let hdr = header_of(p as usize);
            assert_eq!((*hdr).type_id(), 0x99);
            assert!((*hdr).has_flag(GcFlags::GCFLAG_NO_HEAP_PTRS));
            assert!((*hdr).has_flag(GcFlags::GCFLAG_TRACK_YOUNG_PTRS));
        }
        assert!(is_immortal_header_payload(p as usize));
        assert!(!is_immortal_header_payload(0));
    }

    #[test]
    fn alloc_varsize_with_gc_header_immortal_stamps_init_gc_object_immortal() {
        let p = alloc_varsize_with_gc_header_immortal(16, 0x2468);
        assert!(!p.is_null());
        unsafe {
            (p as *mut u64).write(0x1111_2222_3333_4444);
            let hdr = header_of(p as usize);
            assert_eq!((*hdr).type_id(), 0x2468);
            assert!((*hdr).has_flag(GcFlags::GCFLAG_NO_HEAP_PTRS));
            assert!((*hdr).has_flag(GcFlags::GCFLAG_TRACK_YOUNG_PTRS));
            assert_eq!(*(p as *const u64), 0x1111_2222_3333_4444);
            assert!(is_immortal_header_payload(p as usize));
            dealloc_varsize_with_gc_header(p, 16);
            assert!(
                is_immortal_header_payload(p as usize),
                "dealloc must not drop an arena payload"
            );
            assert_eq!((*header_of(p as usize)).type_id(), 0x2468);
        }
    }

    #[test]
    fn immortal_arena_grows_across_segments_and_keeps_typeids() {
        const N: usize = 20;
        const PAYLOAD: usize = 512 * 1024;
        let mut ptrs: Vec<(*mut u8, u32)> = Vec::with_capacity(N + 8);
        for i in 0..N {
            let tid = 0xB100 + i as u32;
            let p = alloc_varsize_with_gc_header_immortal(PAYLOAD, tid);
            assert!(!p.is_null(), "varsize immortal {i}");
            unsafe {
                *(p as *mut u8) = i as u8;
                assert_eq!((*header_of(p as usize)).type_id(), tid);
            }
            assert!(
                is_immortal_header_payload(p as usize),
                "varsize {i} must stay in the arena"
            );
            ptrs.push((p as *mut u8, tid));
        }
        for i in 0..8 {
            let tid = 0xC100 + i as u32;
            let p = alloc_with_gc_header_immortal(0xFEEDu64, tid);
            unsafe {
                assert_eq!(*p, 0xFEED);
                assert_eq!((*header_of(p as usize)).type_id(), tid);
            }
            assert!(
                is_immortal_header_payload(p as usize),
                "fixed {i} must stay in the arena"
            );
            ptrs.push((p as *mut u8, tid));
        }
        for (p, tid) in &ptrs {
            assert!(
                is_immortal_header_payload(*p as usize),
                "cross-segment payload tid={tid} must remain a member"
            );
            unsafe {
                assert_eq!((*header_of(*p as usize)).type_id(), *tid);
            }
        }
    }

    #[test]
    fn varsize_allocation_failure_returns_null() {
        // `GcHeader::SIZE.checked_add` overflow — `external_malloc` MemoryError.
        assert!(alloc_varsize_with_gc_header_immortal(usize::MAX, 1).is_null());
        assert!(alloc_varsize_with_gc_header_immortal_zeroed(usize::MAX, 1).is_null());
        assert!(alloc_varsize_with_gc_header(usize::MAX, 1).is_null());
        assert!(alloc_varsize_with_gc_header_zeroed(usize::MAX, 1).is_null());
        // `Layout::from_size_align` rejects size > isize::MAX even when the
        // usize add succeeds (`external_malloc` overflow / arena_malloc null).
        let payload = (isize::MAX as usize).saturating_sub(GcHeader::SIZE - 1);
        assert!(
            GcHeader::SIZE.checked_add(payload).is_some(),
            "this path is layout failure, not checked_add overflow"
        );
        assert!(alloc_varsize_with_gc_header_immortal(payload, 1).is_null());
        assert!(alloc_varsize_with_gc_header(payload, 1).is_null());
    }

    #[test]
    fn reclaimable_varsize_is_freed_and_is_not_an_arena_member() {
        let p = alloc_varsize_with_gc_header(16, 0x51);
        assert!(!p.is_null());
        unsafe {
            (p as *mut u64).write(0x1111_2222_3333_4444);
            let hdr = header_of(p as usize);
            assert_eq!((*hdr).type_id(), 0x51);
            assert!((*hdr).has_flag(GcFlags::GCFLAG_NO_HEAP_PTRS));
            assert!((*hdr).has_flag(GcFlags::GCFLAG_TRACK_YOUNG_PTRS));
        }
        assert!(
            !is_immortal_header_payload(p as usize),
            "mallocstr-style fallback must not land in the never-freed arena"
        );
        unsafe {
            dealloc_varsize_with_gc_header(p, 16);
        }
        let q = alloc_varsize_with_gc_header_zeroed(16, 0x52);
        assert!(!q.is_null());
        assert!(!is_immortal_header_payload(q as usize));
        unsafe {
            assert_eq!(*(q as *const u64), 0);
            dealloc_varsize_with_gc_header(q, 16);
        }
    }

    #[test]
    fn immortal_arena_grows_a_jumbo_segment_without_a_count_ceiling() {
        // Larger than IMMORTAL_ARENA_MAX_SEG_CAP so `segment_cap_for` uses
        // `min_total`. A fixed 64-segment table is not a semantic limit;
        // layout / OS failure is a null return.
        let payload = IMMORTAL_ARENA_MAX_SEG_CAP + MEMORY_ALIGNMENT;
        let p = alloc_varsize_with_gc_header_immortal(payload, 0xD1);
        if p.is_null() {
            // OS refused a jumbo segment — MemoryError, not a segment-count abort.
            return;
        }
        unsafe {
            *(p as *mut u8) = 0xAB;
            assert_eq!((*header_of(p as usize)).type_id(), 0xD1);
        }
        assert!(is_immortal_header_payload(p as usize));
        unsafe {
            dealloc_varsize_with_gc_header(p, payload);
            assert!(
                is_immortal_header_payload(p as usize),
                "dealloc must not drop an arena payload"
            );
        }
    }

    #[test]
    fn test_flags_dont_clobber_type_id() {
        let mut hdr = GcHeader::new(0xDEAD);
        hdr.set_flag(GcFlags::GCFLAG_TRACK_YOUNG_PTRS);
        hdr.set_flag(GcFlags::GCFLAG_VISITED);
        hdr.set_flag(GcFlags::GCFLAG_PINNED);
        assert_eq!(hdr.type_id(), 0xDEAD);
        assert!(hdr.has_flag(GcFlags::GCFLAG_TRACK_YOUNG_PTRS));
        assert!(hdr.has_flag(GcFlags::GCFLAG_VISITED));
        assert!(hdr.has_flag(GcFlags::GCFLAG_PINNED));
    }

    #[test]
    fn test_multiple_flags() {
        let mut hdr = GcHeader::new(0);
        hdr.set_flag(GcFlags::GCFLAG_TRACK_YOUNG_PTRS);
        hdr.set_flag(GcFlags::GCFLAG_HAS_CARDS);
        hdr.set_flag(GcFlags::GCFLAG_CARDS_SET);

        assert!(hdr.has_flag(GcFlags::GCFLAG_TRACK_YOUNG_PTRS));
        assert!(hdr.has_flag(GcFlags::GCFLAG_HAS_CARDS));
        assert!(hdr.has_flag(GcFlags::GCFLAG_CARDS_SET));
        assert!(!hdr.has_flag(GcFlags::GCFLAG_VISITED));

        hdr.clear_flag(GcFlags::GCFLAG_HAS_CARDS);
        assert!(!hdr.has_flag(GcFlags::GCFLAG_HAS_CARDS));
        assert!(hdr.has_flag(GcFlags::GCFLAG_TRACK_YOUNG_PTRS));
    }

    #[test]
    fn test_forwarding_address() {
        // Allocate enough space for header + forwarding pointer
        let mut buf = [0u8; 16];
        let hdr_ptr = buf.as_mut_ptr() as *mut GcHeader;
        unsafe {
            *hdr_ptr = GcHeader::new(42);
        }

        let target_addr: usize = 0xCAFEBABE;
        unsafe {
            GcHeader::set_forwarding_address(hdr_ptr, target_addr);
        }
        assert!(unsafe { (*hdr_ptr).is_forwarded() });
        assert_eq!(
            unsafe { GcHeader::forwarding_address(hdr_ptr) },
            target_addr
        );
    }

    #[cfg(target_pointer_width = "32")]
    #[test]
    fn forwarding_preserves_payload_length_on_32bit() {
        let mut buf = [0u8; 16];
        buf[8..12].copy_from_slice(&42u32.to_le_bytes());
        let hdr_ptr = buf.as_mut_ptr() as *mut GcHeader;
        unsafe {
            *hdr_ptr = GcHeader::new(9);
            GcHeader::set_forwarding_address(hdr_ptr, 0x1000);
        }
        assert!(unsafe { (*hdr_ptr).is_forwarded() });
        assert_eq!(unsafe { GcHeader::forwarding_address(hdr_ptr) }, 0x1000);
        let length = u32::from_le_bytes(buf[8..12].try_into().unwrap());
        assert_eq!(
            length, 42,
            "type-9 length at obj+0 must survive a 32-bit forward"
        );
    }
}
