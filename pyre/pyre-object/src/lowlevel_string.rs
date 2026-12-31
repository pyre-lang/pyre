//! GC-managed low-level strings — pyre's `rstr.STR` / `rstr.UNICODE` equivalent.
//!
//! In a running interpreter a low-level string is a varsize GC leaf, matching
//! RPython's `GcStruct('rpy_string', ...)`.  Before the GC registry is installed
//! (principally unit tests), allocation falls back to an identically laid-out
//! raw block stamped `init_gc_object_immortal`.  Both forms are laid out
//! as `{ hash: Signed @0, len: usize @8, chars: [item; len] @16.. }` after the
//! `GcHeader`. The `len` word is the RPython varsize length and, for the raw
//! fallback only, also the payload size used to reconstruct its freeing
//! `Layout` (header size plus payload).
//!
//! These are the leaf primitives behind the `newstr`/`newunicode`/`strsetitem`
//! blackhole ops and the StringBuilder buffer (`current_buf`, STRINGPIECE `buf`).
//! They live here (not in `pyre-jit`) so the JIT fnaddr registry can reference
//! [`jit_ll_shrink_array`] as a residual-call target.

/// rstr `STR` / `UNICODE` header: `hash` then the varsize `len` word.
/// `LLHelpers.ll_strlen` reads that word as `len(s.chars)`.
#[repr(C)]
struct LowlevelStringHeader {
    hash: isize,
    length: usize,
}

/// `len` field offset — one word past the `hash` field.
pub const LOWLEVEL_STRING_LEN_OFFSET: usize = std::mem::offset_of!(LowlevelStringHeader, length);
/// `chars` array offset — two words past the start (`hash`, then `len`).
pub const LOWLEVEL_STRING_CHARS_OFFSET: usize = std::mem::size_of::<LowlevelStringHeader>();

const _: () = {
    assert!(LOWLEVEL_STRING_LEN_OFFSET == majit_rlib::lltypesystem::rstr::STR_LEN_OFFSET);
    assert!(LOWLEVEL_STRING_CHARS_OFFSET == majit_rlib::lltypesystem::rstr::STR_CHARS_OFFSET);
};

/// STR base size includes a trailing null byte after the chars array.
pub const LOWLEVEL_STR_BASE_SIZE: usize = LOWLEVEL_STRING_CHARS_OFFSET + 1;
/// UNICODE base size has no trailing null.
pub const LOWLEVEL_UNICODE_BASE_SIZE: usize = LOWLEVEL_STRING_CHARS_OFFSET;

/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for rstr `STR`.
pub static LOWLEVEL_STR_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::auto();
/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for rstr `UNICODE`.
pub static LOWLEVEL_UNICODE_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::auto();

static LOWLEVEL_STR_GC_TYPE_ID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static LOWLEVEL_UNICODE_GC_TYPE_ID: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(0);

pub fn set_lowlevel_str_gc_type_id(id: u32) {
    debug_assert_ne!(id, 0, "0 is the unpublished sentinel");
    LOWLEVEL_STR_GC_TYPE_ID.store(id, std::sync::atomic::Ordering::Release);
    majit_gc::set_lowlevel_str_type_id(id);
}

/// Undo [`set_lowlevel_str_gc_type_id`] so a unit test can force the managed
/// string path and then put the process back on the immortal fallback.
pub fn clear_lowlevel_str_gc_type_id() {
    LOWLEVEL_STR_GC_TYPE_ID.store(0, std::sync::atomic::Ordering::Release);
    majit_gc::clear_lowlevel_str_type_id();
}

pub fn set_lowlevel_unicode_gc_type_id(id: u32) {
    debug_assert_ne!(id, 0, "0 is the unpublished sentinel");
    LOWLEVEL_UNICODE_GC_TYPE_ID.store(id, std::sync::atomic::Ordering::Release);
    majit_gc::set_lowlevel_unicode_type_id(id);
}

pub fn lowlevel_str_gc_type_id() -> u32 {
    // A unit test publishes a probe id only for its own thread. Other
    // threads keep the unpublished sentinel and stay on the immortal path.
    // Absent from a normal or release build.
    #[cfg(any(test, feature = "test-hooks"))]
    if !crate::gc_hook::hook_test_effects_visible() {
        return 0;
    }
    LOWLEVEL_STR_GC_TYPE_ID.load(std::sync::atomic::Ordering::Acquire)
}

pub fn lowlevel_unicode_gc_type_id() -> u32 {
    LOWLEVEL_UNICODE_GC_TYPE_ID.load(std::sync::atomic::Ordering::Acquire)
}

fn lowlevel_string_gc_type_id(base_size: usize, item_size: usize) -> u32 {
    match (base_size, item_size) {
        (LOWLEVEL_STR_BASE_SIZE, 1) => lowlevel_str_gc_type_id(),
        (LOWLEVEL_UNICODE_BASE_SIZE, 4) => lowlevel_unicode_gc_type_id(),
        _ => 0,
    }
}

/// Allocate a zero-filled low-level string of `length` items, storing `length`
/// in the varsize `len` word. Returns 0 on overflow / allocation failure.
pub fn bh_alloc_lowlevel_string(length: usize, base_size: usize, item_size: usize) -> i64 {
    alloc_lowlevel_string(length, base_size, item_size, true) as i64
}

/// `rstr.mallocstr` when `incminimark.IncrementalMiniMarkGC.malloc_zero_filled`
/// is false. The caller fills `chars`. `hash` is stored as 0, and the STR
/// trailing NUL (the extra byte in [`LOWLEVEL_STR_BASE_SIZE`]) is written.
/// Returns null on overflow / allocation failure.
///
/// `malloc(STR, length)` is one operation (`incminimark.py malloc_varsize`
/// stores `offset_to_length` before it returns), so no collection ever sees
/// the block with an unset length. Looked inside, the bump and the length
/// store are separate steps; the tracer allocates between them, and a minor
/// collection then copies the string at the size of length 0.
#[majit_macros::dont_look_inside]
pub fn malloc_str_nofill(length: usize) -> *mut crate::unicodeobject::Utf8Str {
    alloc_lowlevel_string(length, LOWLEVEL_STR_BASE_SIZE, 1, false)
        as *mut crate::unicodeobject::Utf8Str
}

/// `rstr.mallocstr`: `malloc(STR, length)` is `malloc_varsize`, which can
/// collect -- a minor when the nursery is full, and
/// `minor_collection_with_major_progress` from `external_malloc` once a large
/// young string reaches the major threshold.  The caller fills `chars` and
/// holds every GC pointer it reads afterwards on the shadow stack.
/// [`malloc_str_nofill`] is the non-collecting twin for callers that cannot.
/// The non-collecting STR allocator for the rffi buffer helpers is
/// `majit_rlib::lltypesystem::rstr::mallocstr`.
///
/// The answer is the `Ptr(STR)` itself: a caller's trace keeps it in a `Ref`
/// box, which the collector forwards. An integer address would go stale at
/// the next collection.
///
/// Returns null on overflow / allocation failure.
#[inline]
pub fn mallocstr(length: usize) -> *mut crate::unicodeobject::Utf8Str {
    unsafe { crate::lltype::malloc_varsize_str(length as i64) }
}

static PREBUILT_EMPTY_STR: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

/// `rstr.py` `BaseLLStringRepr.convert_const("")`: the hash is precomputed.
fn alloc_prebuilt_empty_str() -> usize {
    let p = crate::unicodeobject::alloc_utf8_payload(b"", false);
    ll_strhash(p);
    p as usize
}

/// `rstr.py` `emptystrfun` (`@specialize.memo()`): the one prebuilt
/// `string_repr.convert_const("")`. The body reads the static, which the
/// translator resolves to the registered prebuilt address, so a traced call
/// is that constant.
#[inline]
pub fn emptystrfun() -> *mut crate::unicodeobject::Utf8Str {
    *PREBUILT_EMPTY_STR.get_or_init(alloc_prebuilt_empty_str) as *mut crate::unicodeobject::Utf8Str
}

/// `rstr.py _new_copy_contents_fun.copy_string_contents`: copy `length` chars
/// of `src` from `srcstart` into `dst` at `dststart`. The JIT records
/// `COPYSTRCONTENT` over the two `STR` references, so no address into either
/// string outlives the copy.
///
/// # Safety
/// `src` and `dst` are distinct live rstr `STR` payloads, and both ranges lie
/// inside their `chars`.
#[majit_macros::oopspec("stroruni.copy_contents(src, dst, srcstart, dststart, length)")]
#[majit_macros::always_inline]
pub unsafe fn copy_string_contents(
    src: *mut crate::unicodeobject::Utf8Str,
    dst: *mut crate::unicodeobject::Utf8Str,
    srcstart: usize,
    dststart: usize,
    length: usize,
) {
    // from here, no GC operations can happen
    unsafe {
        debug_assert!(srcstart + length <= (*src).length);
        debug_assert!(dststart + length <= (*dst).length);
        let asrc = (src as *const u8).add(LOWLEVEL_STRING_CHARS_OFFSET + srcstart);
        let adst = (dst as *mut u8).add(LOWLEVEL_STRING_CHARS_OFFSET + dststart);
        std::ptr::copy_nonoverlapping(asrc, adst, length);
    }
    majit_rlib::objectmodel::keepalive_until_here(src);
    majit_rlib::objectmodel::keepalive_until_here(dst);
}

/// `rstr.py _new_copy_contents_fun.copy_raw_to_string`: copy `length` bytes
/// from the raw buffer `ptrsrc` (`rffi.CCHARP`) into the low-level string
/// `dst` (`Ptr(STR)`) starting at char `dststart`. pyre-object has no typed
/// STR pointer type, so the STR identity is carried as the erased `GCREF`
/// (`llmemory.GCREF`, `cast_opaque_ptr` of `Ptr(STR)`). Interior addressing
/// is `llmemory.cast_ptr_to_adr`. `@jit.dont_look_inside`: the JIT sees a
/// residual call, never the raw copy.
///
/// # Safety
/// `ptrsrc` names `length` readable bytes, and `dst` is a live low-level
/// string block with at least `dststart + length` chars.
#[majit_macros::dont_look_inside]
pub unsafe fn copy_raw_to_string(
    ptrsrc: *const u8,
    dst: crate::gc_hook::GCREF,
    dststart: usize,
    length: usize,
) {
    // from here, no GC operations can happen
    let adst = unsafe { (dst as *mut u8).add(LOWLEVEL_STRING_CHARS_OFFSET + dststart) };
    unsafe { std::ptr::copy_nonoverlapping(ptrsrc, adst, length) };
    majit_rlib::objectmodel::keepalive_until_here(dst);
}

fn alloc_lowlevel_string(
    length: usize,
    base_size: usize,
    item_size: usize,
    zero_fill: bool,
) -> crate::gc_hook::GCREF {
    let Some(items_size) = length.checked_mul(item_size) else {
        return std::ptr::null_mut();
    };
    let Some(total_size) = base_size.checked_add(items_size) else {
        return std::ptr::null_mut();
    };
    let tid = lowlevel_string_gc_type_id(base_size, item_size);
    let gc_ptr = if tid != 0 {
        // `rstr.malloc` / `malloc_varsize` is a nursery bump
        // (`incminimark.py malloc_varsize`). A request that cannot bump
        // (larger than `nonlarge_max`, or the no-collect bump returns
        // null) is `external_malloc(..., alloc_young=True)`: born young
        // so the next minor can free it, and non-moving so a caller that
        // still holds the operands as i64 can copy them after the call.
        // A raw `alloc_zeroed` fallback is never reclaimed.
        // `_ll_malloc_varsize_no_length` raises on a NULL result; only NoRoute
        // tries the non-moving young allocator.
        let young = crate::gc_hook::try_gc_alloc_nursery_raw(tid, total_size);
        if crate::gc_hook::gc_alloc_failed_pending() && young.is_null() {
            return std::ptr::null_mut();
        }
        if young.is_null() {
            crate::gc_hook::try_gc_alloc_young_nonmoving_raw(tid, total_size)
        } else {
            young
        }
    } else {
        std::ptr::null_mut()
    };
    let gc_ptr = if !gc_ptr.is_null() {
        // Nursery GC allocation is not specified to clear the payload.
        // `malloc_zero_filled` is false, so only the zero-fill callers pay it.
        // Upstream identity is `Ptr(STR)`; pyre-object has no typed STR
        // pointer type, so the STR identity is carried as the erased `GCREF`
        // (`llmemory.GCREF`, `cast_opaque_ptr` of `Ptr(STR)`). The payload
        // window is `rffi.CCHARP` / `llmemory.Address`.
        if zero_fill {
            unsafe { std::ptr::write_bytes(gc_ptr as *mut u8, 0, total_size) };
        }
        gc_ptr
    } else if crate::gc_hook::gc_alloc_failed_pending() {
        return std::ptr::null_mut();
    } else {
        // Host fallback of `rstr.mallocstr` (`malloc(STR, length)`): reclaimable
        // `malloc_varsize`, not a prebuilt. The leaf still stamps
        // `init_gc_object_immortal` so a write barrier skips it; dealloc
        // frees the `std::alloc` block. Upstream identity is `Ptr(STR)`;
        // pyre-object has no typed STR pointer type, so the STR identity is
        // carried as the erased `GCREF` (`llmemory.GCREF`, `cast_opaque_ptr`
        // of `Ptr(STR)`).
        let ptr = if zero_fill {
            majit_gc::header::alloc_varsize_with_gc_header_zeroed(total_size, tid)
        } else {
            majit_gc::header::alloc_varsize_with_gc_header(total_size, tid)
        };
        if ptr.is_null() {
            return std::ptr::null_mut();
        }
        ptr
    };
    let ptr = gc_ptr as *mut u8;
    unsafe {
        if !zero_fill {
            // `rstr.mallocstr` stores `r.hash = 0` when the allocator did not
            // clear the block. The extra base byte is the trailing NUL.
            (ptr as *mut usize).write(0);
            if base_size == LOWLEVEL_STR_BASE_SIZE && item_size == 1 {
                ptr.add(LOWLEVEL_STRING_CHARS_OFFSET + length).write(0);
            }
        }
        (ptr.add(LOWLEVEL_STRING_LEN_OFFSET) as *mut usize).write(length);
    }
    gc_ptr
}

/// `LLHelpers.ll_strlen` — the `len` word of an rstr `STR` / `UNICODE`.
pub fn bh_lowlevel_string_len(string: i64) -> usize {
    if string == 0 {
        return 0;
    }
    unsafe { (*(string as *const LowlevelStringHeader)).length }
}

/// Release a raw-fallback low-level string allocated by
/// [`bh_alloc_lowlevel_string`]. GC-managed strings are owned by the collector
/// and deliberately left untouched.
///
/// Reconstructs the exact `Layout` from the capacity word stored at
/// `LOWLEVEL_STRING_LEN_OFFSET` (the allocation stores its `length` argument
/// there, and the StringBuilder passes the buffer *capacity* as that argument).
/// `base_size`/`item_size` must match the allocation call.
pub fn bh_free_lowlevel_string(string: i64, base_size: usize, item_size: usize) {
    if string == 0 {
        return;
    }
    if majit_gc::gc_owns_object(string as usize) {
        return;
    }
    let capacity = bh_lowlevel_string_len(string);
    let Some(items_size) = capacity.checked_mul(item_size) else {
        return;
    };
    let Some(payload_size) = base_size.checked_add(items_size) else {
        return;
    };
    unsafe {
        majit_gc::header::dealloc_varsize_with_gc_header(
            string as majit_gc::header::GCREF,
            payload_size,
        )
    };
}

/// STR / UNICODE width `(base_size, item_size)` of the low-level string at
/// `buf`, read from its GC type id.
///
/// A buffer carries the width in its header tid — the collector's own record
/// of the element size — exactly as `rgc.ll_shrink_array` recovers the element
/// type from the array it is handed. Off-heap raw STR / UNICODE payloads now
/// stamp `init_gc_object_immortal` too, so the tid is readable whether or not
/// the collector owns the object. An unpublished tid (0) defaults to STR.
fn shrink_array_width(buf: i64) -> (usize, usize) {
    if buf != 0 {
        let tid = unsafe { (*majit_gc::header::header_of(buf as usize)).type_id() };
        if tid != 0 && tid == lowlevel_unicode_gc_type_id() {
            return (LOWLEVEL_UNICODE_BASE_SIZE, 4);
        }
    }
    (LOWLEVEL_STR_BASE_SIZE, 1)
}

/// Width-parametric `rgc.ll_shrink_array(buf, new_len)` core.
///
/// `rgc.py` asks the GC first — `if llop.shrink_array(Bool, p,
/// smallerlength): return p` — and only allocates when the answer is no. The
/// GC says yes for a nursery object, where the shrink is the length word alone
/// and the buffer keeps its address.
///
/// The fallback allocates a fresh `new_len` buffer, copies `new_len` items,
/// frees the old buffer, and returns the new one (whose `len` word is now
/// exactly `new_len`, so a caller returning it directly reports the right
/// length). It is what the raw-fallback buffer takes, and there the shrink
/// *cannot* truncate in place: the `len` word doubles as the capacity
/// [`bh_free_lowlevel_string`] reconstructs the `Layout` from. A GC-owned
/// buffer has no such reader — that function returns early for one, and the
/// collector sizes it from the same length word the shrink just wrote.
///
/// `base_size`/`item_size` select STR (`LOWLEVEL_STR_BASE_SIZE`, 1) vs
/// UNICODE (`LOWLEVEL_UNICODE_BASE_SIZE`, 4); the `chars` array offset is the
/// same two words in both widths.
fn shrink_lowlevel_array(buf: i64, new_len: i64, base_size: usize, item_size: usize) -> i64 {
    if buf == 0 {
        return 0;
    }
    // `rgc.ll_shrink_array` is bracketed by the translated graph's GC
    // transform.  Until pyre's transform inserts that bracket, publish the
    // residual argument explicitly: the native ABI copy can otherwise still
    // name a nursery forwarding stub after a collection at call entry.
    let roots = crate::gc_roots::push_roots();
    let buf_slot = roots.base();
    let buf = roots.pin_root(buf as crate::PyObjectRef) as i64;
    let new_len = if new_len < 0 { 0 } else { new_len as usize };
    if majit_gc::gc_shrink_array(buf as usize, new_len) {
        return roots.get(buf_slot) as i64;
    }
    let new_buf = bh_alloc_lowlevel_string(new_len, base_size, item_size);
    if new_buf == 0 {
        return 0;
    }
    // The allocation is the collecting half of `rgc.ll_shrink_array`; reload
    // the old buffer from its transformed livevar slot before copying it.
    let buf = roots.get(buf_slot) as i64;
    // SAFETY: `buf` holds at least `new_len` valid items (the builder shrinks to
    // its own `current_pos`), and `new_buf` was allocated for exactly `new_len`.
    unsafe {
        // Copy the fixed `hash` field (@0) before the variable item array, as
        // `ll_shrink_array` copies the fixed field first; a fresh allocation
        // zeroes it, so a non-zero cached hash would otherwise be lost.
        (new_buf as *mut usize).write(*(buf as *const usize));
        let src = (buf as *const u8).add(LOWLEVEL_STRING_CHARS_OFFSET);
        let dst = (new_buf as *mut u8).add(LOWLEVEL_STRING_CHARS_OFFSET);
        std::ptr::copy_nonoverlapping(src, dst, new_len * item_size);
    }
    bh_free_lowlevel_string(buf, base_size, item_size);
    new_buf
}

/// Publish MemoryError and return a null STR, matching `mallocstr` /
/// `ovfcheck` in `rstr.py LLHelpers.ll_strconcat` / `ll_str_mul` and
/// `ll_str.py ll_int2dec`.
pub fn raise_ll_memory_error() -> *mut crate::unicodeobject::Utf8Str {
    crate::interp_exceptions::publish_memory_error();
    std::ptr::null_mut()
}

/// `rstr.py LLHelpers.ll_strconcat` — join two rstr `STR` payloads.
///
/// `@jit.elidable` + `@jit.oopspec('stroruni.concat')`.  The result is a
/// fresh `STR` (`{ hash, len, chars }`), not a `W_UnicodeObject`.
/// `descr_add` wraps that payload afterwards (`space.newutf8`).
/// Length overflow (`len1 + len2`) and `mallocstr` failure raise MemoryError
/// and return null.
#[majit_macros::oopspec("stroruni.concat(s1, s2)")]
#[majit_macros::elidable]
pub extern "C" fn jit_ll_strconcat(
    s1: *mut crate::unicodeobject::Utf8Str,
    s2: *mut crate::unicodeobject::Utf8Str,
) -> *mut crate::unicodeobject::Utf8Str {
    let s1 = s1 as i64;
    let s2 = s2 as i64;
    if s1 == 0 || s2 == 0 {
        return std::ptr::null_mut();
    }
    let n1 = bh_lowlevel_string_len(s1);
    let n2 = bh_lowlevel_string_len(s2);
    // "a single '+' like this is allowed to overflow: it gets a negative
    // result, and the gc will complain" — MemoryError from mallocstr.
    let Some(total) = n1.checked_add(n2) else {
        return raise_ll_memory_error();
    };
    // `malloc_varsize` / `external_malloc` can collect. Pin the operands
    // (`push_roots` / `pin_roots`) and reload them after the allocation,
    // matching the GC transform around `LLHelpers.ll_strconcat`.
    let roots = crate::gc_roots::push_roots();
    let base = roots.pin_roots(&[s1 as crate::PyObjectRef, s2 as crate::PyObjectRef]);
    // `s2.malloc(len1 + len2)` is `mallocstr`: the two copies below fill
    // every char, so the block is not cleared first.
    let out = mallocstr(total);
    if out.is_null() {
        return raise_ll_memory_error();
    }
    let s1 = roots.get(base) as i64;
    let s2 = roots.get(base + 1) as i64;
    unsafe {
        let dst = (out as *mut u8).add(LOWLEVEL_STRING_CHARS_OFFSET);
        std::ptr::copy_nonoverlapping((s1 as *const u8).add(LOWLEVEL_STRING_CHARS_OFFSET), dst, n1);
        std::ptr::copy_nonoverlapping(
            (s2 as *const u8).add(LOWLEVEL_STRING_CHARS_OFFSET),
            dst.add(n1),
            n2,
        );
    }
    out
}

/// `@jit.look_inside_iff(lambda length, items, TYP:
/// jit.loop_unrolling_heuristic(items, length))`. The cutoff is the default
/// of `rpython/rlib/jit.py loop_unrolling_heuristic`.
fn ll_join_strs_iff(items: &[crate::PyObjectRef]) -> bool {
    majit_rlib::jit::loop_unrolling_heuristic(items, items.len(), 2)
}

/// `rstr.py LLHelpers.ll_join_strs` — join rstr `STR` payloads into one fresh
/// `STR` (`''.join(lst)`) with a single allocation. A null item is the empty
/// payload.
///
/// `items` is the `Ptr(GcArray(Ptr(STR)))` of `ll_join_strs`, spelled
/// `&[PyObjectRef]`: that slice is one length-prefixed GC array, which the
/// collector traces. A slice of `*mut Utf8Str` is a raw item buffer, where a
/// `STR` is an untraced integer address.
///
/// [`mallocstr`] can collect. The items are rooted here across it; the caller
/// reloads every GC pointer it still holds after this call. Length overflow
/// and a refused allocation raise MemoryError and return null.
#[majit_macros::look_inside_iff(ll_join_strs_iff)]
pub fn ll_join_strs(items: &[crate::PyObjectRef]) -> *mut crate::unicodeobject::Utf8Str {
    // Special case for length 1 items
    if items.len() == 1 {
        return items[0] as *mut crate::unicodeobject::Utf8Str;
    }
    let mut itemslen: isize = 0;
    for &item in items {
        let item = item as *mut crate::unicodeobject::Utf8Str;
        if item.is_null() {
            continue;
        }
        // `ovfcheck(itemslen + len(item.chars))` on Signed words.
        let Some(total) = itemslen.checked_add(unsafe { (*item).length } as isize) else {
            return raise_ll_memory_error();
        };
        itemslen = total;
    }
    // `mallocstr` can collect, so the items go on the shadow stack as one
    // livevar set and are read back from it after the allocation.
    let roots = crate::gc_roots::push_roots();
    let base = roots.publish(items);
    roots.normalize(base, items.len());
    let result = mallocstr(itemslen as usize);
    if result.is_null() {
        return raise_ll_memory_error();
    }
    let mut res_index = 0;
    for index in 0..items.len() {
        let item = roots.get(base + index) as *mut crate::unicodeobject::Utf8Str;
        if item.is_null() {
            continue;
        }
        let item_len = unsafe { (*item).length };
        unsafe { copy_string_contents(item, result, 0, res_index, item_len) };
        res_index += item_len;
    }
    result
}

/// `rstr.py LLHelpers.ll_join`: the `items` with `s` between them.
///
/// `items` is a snapshot of untraced pointers, so nothing may collect between
/// the read of the items and this call. [`mallocstr`] can collect; the
/// separator and the items are rooted here across it. Length overflow and a
/// refused allocation raise MemoryError and return null.
#[majit_macros::dont_look_inside]
pub fn ll_join(
    s: *mut crate::unicodeobject::Utf8Str,
    items: &[*const crate::unicodeobject::Utf8Str],
) -> *mut crate::unicodeobject::Utf8Str {
    let num_items = items.len();
    if num_items == 0 {
        return emptystrfun();
    }
    let s_len = unsafe { (*s).length };
    let mut total: isize = 0;
    for (i, &item) in items.iter().enumerate() {
        let seplen = if i == 0 { 0 } else { s_len };
        let Some(next) = total
            .checked_add(seplen as isize)
            .and_then(|total| total.checked_add(unsafe { (*item).length } as isize))
        else {
            return raise_ll_memory_error();
        };
        total = next;
    }
    let roots = crate::gc_roots::push_roots();
    let s_slot = roots.publish(&[s as crate::PyObjectRef]);
    for &item in items {
        let _ = roots.publish(&[item as crate::PyObjectRef]);
    }
    roots.normalize(s_slot, 1 + num_items);
    let result = mallocstr(total as usize);
    if result.is_null() {
        return raise_ll_memory_error();
    }
    let s = roots.get(s_slot) as *mut crate::unicodeobject::Utf8Str;
    let mut res_index = 0;
    for i in 0..num_items {
        if i != 0 {
            unsafe { copy_string_contents(s, result, 0, res_index, s_len) };
            res_index += s_len;
        }
        let item = roots.get(s_slot + 1 + i) as *mut crate::unicodeobject::Utf8Str;
        let lgt = unsafe { (*item).length };
        unsafe { copy_string_contents(item, result, 0, res_index, lgt) };
        res_index += lgt;
    }
    result
}

/// `rstr.py LLHelpers.ll_streq` — compare two rstr `STR` payloads.
///
/// `@jit.elidable` and `@jit.oopspec('stroruni.equal(s1, s2)')`: the
/// operands are the `STR` payloads `w_str_storage` reads, so vstring's
/// `opt_call_stroruni_STR_EQUAL` sees a sliced or constant operand.
/// Answers 1 / 0 so the result fills a full word.
#[majit_macros::oopspec("stroruni.equal(s1, s2)")]
#[majit_macros::elidable]
pub extern "C" fn jit_ll_streq(
    s1: *const crate::unicodeobject::UnicodeValueStorage,
    s2: *const crate::unicodeobject::UnicodeValueStorage,
) -> i64 {
    // also if both are NULLs
    if s1 == s2 {
        return 1;
    }
    if s1.is_null() || s2.is_null() {
        return 0;
    }
    let len1 = bh_lowlevel_string_len(s1 as i64);
    let len2 = bh_lowlevel_string_len(s2 as i64);
    if len1 != len2 {
        return 0;
    }
    let (chars1, chars2) = unsafe {
        (
            std::slice::from_raw_parts((s1 as *const u8).add(LOWLEVEL_STRING_CHARS_OFFSET), len1),
            std::slice::from_raw_parts((s2 as *const u8).add(LOWLEVEL_STRING_CHARS_OFFSET), len2),
        )
    };
    (chars1 == chars2) as i64
}

/// The `chars` array of a live rstr `STR` payload.
fn str_chars<'a>(s: *const crate::unicodeobject::UnicodeValueStorage) -> &'a [u8] {
    let len = bh_lowlevel_string_len(s as i64);
    unsafe { std::slice::from_raw_parts((s as *const u8).add(LOWLEVEL_STRING_CHARS_OFFSET), len) }
}

/// `rutf8.first_non_ascii_char` over the chars of an rstr `STR`.
#[majit_macros::elidable]
pub extern "C" fn jit_ll_first_non_ascii_char(
    s: *const crate::unicodeobject::UnicodeValueStorage,
) -> i64 {
    crate::rutf8::first_non_ascii_char(str_chars(s))
}

/// `rutf8.first_non_ascii_char` over a `(ptr, len)` byte window. Not elidable: the bytes are mutable.
#[majit_macros::dont_look_inside_cannot_raise]
pub extern "C" fn jit_ll_first_non_ascii_char_window(ptr: i64, len: i64) -> i64 {
    if len <= 0 {
        return -1;
    }
    let bytes = unsafe { std::slice::from_raw_parts(ptr as *const u8, len as usize) };
    crate::rutf8::first_non_ascii_char(bytes)
}

/// `support.py LLtypeHelpers._ll_4_str_eq_slice_checknull`
#[majit_macros::elidable]
pub extern "C" fn jit_ll_str_eq_slice_checknull(
    s1: *const crate::unicodeobject::UnicodeValueStorage,
    start: i64,
    length: i64,
    s2: *const crate::unicodeobject::UnicodeValueStorage,
) -> i64 {
    if s2.is_null() {
        return 0;
    }
    let chars2 = str_chars(s2);
    if chars2.len() as i64 != length {
        return 0;
    }
    let mut j: i64 = 0;
    let chars1 = str_chars(s1);
    while j < length {
        if chars1[(start + j) as usize] != chars2[j as usize] {
            return 0;
        }
        j += 1;
    }
    1
}

/// `support.py LLtypeHelpers._ll_4_str_eq_slice_nonnull`
#[majit_macros::elidable]
pub extern "C" fn jit_ll_str_eq_slice_nonnull(
    s1: *const crate::unicodeobject::UnicodeValueStorage,
    start: i64,
    length: i64,
    s2: *const crate::unicodeobject::UnicodeValueStorage,
) -> i64 {
    let chars2 = str_chars(s2);
    if chars2.len() as i64 != length {
        return 0;
    }
    let mut j: i64 = 0;
    let chars1 = str_chars(s1);
    while j < length {
        if chars1[(start + j) as usize] != chars2[j as usize] {
            return 0;
        }
        j += 1;
    }
    1
}

/// `support.py LLtypeHelpers._ll_4_str_eq_slice_char`
#[majit_macros::elidable]
pub extern "C" fn jit_ll_str_eq_slice_char(
    s1: *const crate::unicodeobject::UnicodeValueStorage,
    start: i64,
    length: i64,
    c2: i64,
) -> i64 {
    if length != 1 {
        return 0;
    }
    if str_chars(s1)[start as usize] as i64 != c2 {
        return 0;
    }
    1
}

/// `support.py LLtypeHelpers._ll_2_str_eq_nonnull`
#[majit_macros::elidable]
pub extern "C" fn jit_ll_str_eq_nonnull(
    s1: *const crate::unicodeobject::UnicodeValueStorage,
    s2: *const crate::unicodeobject::UnicodeValueStorage,
) -> i64 {
    let chars1 = str_chars(s1);
    let chars2 = str_chars(s2);
    let len1 = chars1.len() as i64;
    let len2 = chars2.len() as i64;
    if len1 != len2 {
        return 0;
    }
    let mut j: i64 = 0;
    while j < len1 {
        if chars1[j as usize] != chars2[j as usize] {
            return 0;
        }
        j += 1;
    }
    1
}

/// `support.py LLtypeHelpers._ll_2_str_eq_nonnull_char`
#[majit_macros::elidable]
pub extern "C" fn jit_ll_str_eq_nonnull_char(
    s1: *const crate::unicodeobject::UnicodeValueStorage,
    c2: i64,
) -> i64 {
    let chars = str_chars(s1);
    if chars.len() as i64 != 1 {
        return 0;
    }
    if chars[0] as i64 != c2 {
        return 0;
    }
    1
}

/// `support.py LLtypeHelpers._ll_2_str_eq_checknull_char`
#[majit_macros::elidable]
pub extern "C" fn jit_ll_str_eq_checknull_char(
    s1: *const crate::unicodeobject::UnicodeValueStorage,
    c2: i64,
) -> i64 {
    if s1.is_null() {
        return 0;
    }
    let chars = str_chars(s1);
    if chars.len() as i64 != 1 {
        return 0;
    }
    if chars[0] as i64 != c2 {
        return 0;
    }
    1
}

/// `support.py LLtypeHelpers._ll_2_str_eq_lengthok`
#[majit_macros::elidable]
pub extern "C" fn jit_ll_str_eq_lengthok(
    s1: *const crate::unicodeobject::UnicodeValueStorage,
    s2: *const crate::unicodeobject::UnicodeValueStorage,
) -> i64 {
    let mut j: i64 = 0;
    let chars1 = str_chars(s1);
    let chars2 = str_chars(s2);
    let len1 = chars1.len() as i64;
    while j < len1 {
        if chars1[j as usize] != chars2[j as usize] {
            return 0;
        }
        j += 1;
    }
    1
}

type U = majit_rlib::lltypesystem::rstr::UNICODE;

/// The `chars` array of a live rstr `UNICODE` payload.
fn unicode_chars<'a>(s: *const U) -> &'a [u32] {
    let len = unsafe { (*s).length };
    unsafe { std::slice::from_raw_parts((*s).chars.as_ptr(), len) }
}

/// `support.py LLtypeHelpers._ll_4_str_eq_slice_checknull`
#[majit_macros::elidable]
pub extern "C" fn jit_ll_unicode_eq_slice_checknull(
    s1: *const U,
    start: i64,
    length: i64,
    s2: *const U,
) -> i64 {
    if s2.is_null() {
        return 0;
    }
    let chars2 = unicode_chars(s2);
    if chars2.len() as i64 != length {
        return 0;
    }
    let mut j: i64 = 0;
    let chars1 = unicode_chars(s1);
    while j < length {
        if chars1[(start + j) as usize] != chars2[j as usize] {
            return 0;
        }
        j += 1;
    }
    1
}

/// `support.py LLtypeHelpers._ll_4_str_eq_slice_nonnull`
#[majit_macros::elidable]
pub extern "C" fn jit_ll_unicode_eq_slice_nonnull(
    s1: *const U,
    start: i64,
    length: i64,
    s2: *const U,
) -> i64 {
    let chars2 = unicode_chars(s2);
    if chars2.len() as i64 != length {
        return 0;
    }
    let mut j: i64 = 0;
    let chars1 = unicode_chars(s1);
    while j < length {
        if chars1[(start + j) as usize] != chars2[j as usize] {
            return 0;
        }
        j += 1;
    }
    1
}

/// `support.py LLtypeHelpers._ll_4_str_eq_slice_char`
#[majit_macros::elidable]
pub extern "C" fn jit_ll_unicode_eq_slice_char(
    s1: *const U,
    start: i64,
    length: i64,
    c2: i64,
) -> i64 {
    if length != 1 {
        return 0;
    }
    if unicode_chars(s1)[start as usize] as i64 != c2 {
        return 0;
    }
    1
}

/// `support.py LLtypeHelpers._ll_2_str_eq_nonnull`
#[majit_macros::elidable]
pub extern "C" fn jit_ll_unicode_eq_nonnull(s1: *const U, s2: *const U) -> i64 {
    let chars1 = unicode_chars(s1);
    let chars2 = unicode_chars(s2);
    let len1 = chars1.len() as i64;
    let len2 = chars2.len() as i64;
    if len1 != len2 {
        return 0;
    }
    let mut j: i64 = 0;
    while j < len1 {
        if chars1[j as usize] != chars2[j as usize] {
            return 0;
        }
        j += 1;
    }
    1
}

/// `support.py LLtypeHelpers._ll_2_str_eq_nonnull_char`
#[majit_macros::elidable]
pub extern "C" fn jit_ll_unicode_eq_nonnull_char(s1: *const U, c2: i64) -> i64 {
    let chars = unicode_chars(s1);
    if chars.len() as i64 != 1 {
        return 0;
    }
    if chars[0] as i64 != c2 {
        return 0;
    }
    1
}

/// `support.py LLtypeHelpers._ll_2_str_eq_checknull_char`
#[majit_macros::elidable]
pub extern "C" fn jit_ll_unicode_eq_checknull_char(s1: *const U, c2: i64) -> i64 {
    if s1.is_null() {
        return 0;
    }
    let chars = unicode_chars(s1);
    if chars.len() as i64 != 1 {
        return 0;
    }
    if chars[0] as i64 != c2 {
        return 0;
    }
    1
}

/// `support.py LLtypeHelpers._ll_2_str_eq_lengthok`
#[majit_macros::elidable]
pub extern "C" fn jit_ll_unicode_eq_lengthok(s1: *const U, s2: *const U) -> i64 {
    let mut j: i64 = 0;
    let chars1 = unicode_chars(s1);
    let chars2 = unicode_chars(s2);
    let len1 = chars1.len() as i64;
    while j < len1 {
        if chars1[j as usize] != chars2[j as usize] {
            return 0;
        }
        j += 1;
    }
    1
}

/// `rstr.py LLHelpers.ll_strcmp` — order two rstr `STR` payloads.
///
/// `@jit.elidable` and `@jit.oopspec('stroruni.cmp(s1, s2)')`. `BytesBlock`
/// shares the `STR` layout, so the bytes ordering arm uses this helper too.
#[majit_macros::oopspec("stroruni.cmp(s1, s2)")]
#[majit_macros::elidable]
pub extern "C" fn jit_ll_strcmp(
    s1: *const crate::unicodeobject::UnicodeValueStorage,
    s2: *const crate::unicodeobject::UnicodeValueStorage,
) -> i64 {
    if s1.is_null() && s2.is_null() {
        return 1;
    }
    if s1.is_null() || s2.is_null() {
        return 0;
    }
    let len1 = bh_lowlevel_string_len(s1 as i64);
    let len2 = bh_lowlevel_string_len(s2 as i64);
    let cmplen = if len1 < len2 { len1 } else { len2 };
    let chars1 = unsafe { (s1 as *const u8).add(LOWLEVEL_STRING_CHARS_OFFSET) };
    let chars2 = unsafe { (s2 as *const u8).add(LOWLEVEL_STRING_CHARS_OFFSET) };
    let mut i = 0;
    while i < cmplen {
        let diff = unsafe { *chars1.add(i) as i64 - *chars2.add(i) as i64 };
        if diff != 0 {
            return diff;
        }
        i += 1;
    }
    len1 as i64 - len2 as i64
}

/// `rstr.py LLHelpers.ll_str_mul` — `@jit.elidable` on the STR payload.
///
/// `times < 0` clamps to 0 (`'0' * -1 == ''`).  `ovfcheck(len * times)`
/// turns OverflowError into MemoryError; `mallocstr` failure is the same.
/// Both publish MemoryError and return null.  The doubling copy is
/// `ll_str_mul`'s `copy_contents` loop.  Returning null instead of panicking
/// keeps a refused `s.malloc(size)` from formatting a backtrace on a heap
/// that is already out of memory.
#[majit_macros::elidable]
pub extern "C" fn jit_ll_str_mul(
    s: *mut crate::unicodeobject::Utf8Str,
    mut times: i64,
) -> *mut crate::unicodeobject::Utf8Str {
    let s = s as i64;
    if s == 0 {
        return std::ptr::null_mut();
    }
    if times < 0 {
        times = 0;
    }
    let n = bh_lowlevel_string_len(s);
    // `ovfcheck(len(s.chars) * times)` raises MemoryError, as a refused
    // `mallocstr` does.  The check is on the target's signed word, so a
    // product past `isize::MAX` fails on wasm32 too.
    let Some(size) = isize::try_from(times)
        .ok()
        .and_then(|times| (n as isize).checked_mul(times))
        .map(|size| size as usize)
    else {
        return raise_ll_memory_error();
    };
    let roots = crate::gc_roots::push_roots();
    let s_slot = roots.base();
    let _ = roots.pin_root(s as crate::PyObjectRef);
    // `s.malloc(size)` is `mallocstr`; the doubling copy fills every char.
    let out = mallocstr(size);
    if out.is_null() {
        return raise_ll_memory_error();
    }
    let s = roots.get(s_slot) as i64;
    if size == 0 || n == 0 {
        return out;
    }
    unsafe {
        let src = (s as *const u8).add(LOWLEVEL_STRING_CHARS_OFFSET);
        let dst = (out as *mut u8).add(LOWLEVEL_STRING_CHARS_OFFSET);
        std::ptr::copy_nonoverlapping(src, dst, n);
        let mut i = n;
        while i < size {
            let j = if i <= size - i { i } else { size - i };
            std::ptr::copy_nonoverlapping(dst, dst.add(i), j);
            i += j;
        }
    }
    out
}

/// `rstr.py LLHelpers.ll_find_char` (`@jit.elidable`).
#[majit_macros::elidable_cannot_raise]
fn ll_find_char(s: *mut crate::unicodeobject::Utf8Str, ch: u8, start: i64, end: i64) -> i64 {
    let chars = unsafe { crate::unicodeobject::utf8_payload_bytes(s) };
    let size = chars.len() as i64;
    let end = if end > size { size } else { end };
    let mut i = start;
    while i < end {
        if chars[i as usize] == ch {
            return i;
        }
        i += 1;
    }
    -1
}

/// `rstr.py LLHelpers.ll_rfind_char` (`@jit.elidable`).
#[majit_macros::elidable_cannot_raise]
fn ll_rfind_char(s: *mut crate::unicodeobject::Utf8Str, ch: u8, start: i64, end: i64) -> i64 {
    let chars = unsafe { crate::unicodeobject::utf8_payload_bytes(s) };
    let size = chars.len() as i64;
    let end = if end > size { size } else { end };
    let mut i = end;
    while i > start {
        i -= 1;
        if chars[i as usize] == ch {
            return i;
        }
    }
    -1
}

/// `rstr.py LLHelpers.ll_count_char` (`@jit.elidable`).
#[majit_macros::elidable_cannot_raise]
fn ll_count_char(s: *mut crate::unicodeobject::Utf8Str, ch: u8, start: i64, end: i64) -> i64 {
    let chars = unsafe { crate::unicodeobject::utf8_payload_bytes(s) };
    let size = chars.len() as i64;
    let end = if end > size { size } else { end };
    let mut count = 0;
    let mut i = start;
    while i < end {
        if chars[i as usize] == ch {
            count += 1;
        }
        i += 1;
    }
    count
}

/// `rstr.py LLHelpers.ll_search` of two `STR`s: `rstring._search_elidable`.
/// `start..end` is a range of `s1`.
#[majit_macros::elidable_cannot_raise]
fn ll_search(
    s1: *mut crate::unicodeobject::Utf8Str,
    s2: *mut crate::unicodeobject::Utf8Str,
    start: i64,
    end: i64,
    mode: crate::rstring::SearchMode,
) -> i64 {
    let value = unsafe { crate::unicodeobject::utf8_payload_bytes(s1) };
    let other = unsafe { crate::unicodeobject::utf8_payload_bytes(s2) };
    crate::rstring::search_normal(value, other, start as usize, end as usize, mode) as i64
}

/// `s.chars[0]` of a string that is not empty.
#[inline]
pub fn ll_first_char(s: *mut crate::unicodeobject::Utf8Str) -> u8 {
    let chars = unsafe {
        std::slice::from_raw_parts(
            (s as *const u8).add(LOWLEVEL_STRING_CHARS_OFFSET),
            (*s).length,
        )
    };
    chars[0]
}

/// `rstr.py LLHelpers.ll_find`.
pub fn ll_find(
    s1: *mut crate::unicodeobject::Utf8Str,
    s2: *mut crate::unicodeobject::Utf8Str,
    start: i64,
    end: i64,
) -> i64 {
    let start = if start < 0 { 0 } else { start };
    let n = unsafe { (*s1).length as i64 };
    let end = if end > n { n } else { end };
    if end - start < 0 {
        return -1;
    }
    let m = unsafe { (*s2).length };
    if m == 0 {
        return start;
    }
    let res = if m == 1 {
        ll_find_char(s1, ll_first_char(s2), start, end)
    } else {
        ll_search(s1, s2, start, end, crate::rstring::SearchMode::Find)
    };
    majit_rlib::jit::record_exact_value(res < end, true);
    res
}

/// `rstr.py LLHelpers.ll_rfind`.
pub fn ll_rfind(
    s1: *mut crate::unicodeobject::Utf8Str,
    s2: *mut crate::unicodeobject::Utf8Str,
    start: i64,
    end: i64,
) -> i64 {
    let start = if start < 0 { 0 } else { start };
    let n = unsafe { (*s1).length as i64 };
    let end = if end > n { n } else { end };
    if end - start < 0 {
        return -1;
    }
    let m = unsafe { (*s2).length };
    if m == 0 {
        return end;
    }
    let res = if m == 1 {
        ll_rfind_char(s1, ll_first_char(s2), start, end)
    } else {
        ll_search(s1, s2, start, end, crate::rstring::SearchMode::RFind)
    };
    majit_rlib::jit::record_exact_value(res < end, true);
    res
}

/// `rstr.py LLHelpers.ll_count`.
pub fn ll_count(
    s1: *mut crate::unicodeobject::Utf8Str,
    s2: *mut crate::unicodeobject::Utf8Str,
    start: i64,
    end: i64,
) -> i64 {
    let start = if start < 0 { 0 } else { start };
    let n = unsafe { (*s1).length as i64 };
    let end = if end > n { n } else { end };
    if end - start < 0 {
        return 0;
    }
    let m = unsafe { (*s2).length };
    if m == 1 {
        return ll_count_char(s1, ll_first_char(s2), start, end);
    }
    ll_search(s1, s2, start, end, crate::rstring::SearchMode::Count)
}

/// `rstring.py startswith` of `start..end`, bounds that are not negative.
#[majit_macros::elidable_cannot_raise]
pub fn ll_startswith_bounds(
    s: *mut crate::unicodeobject::Utf8Str,
    prefix: *mut crate::unicodeobject::Utf8Str,
    start: i64,
    end: i64,
) -> bool {
    let value = unsafe { crate::unicodeobject::utf8_payload_bytes(s) };
    let prefix = unsafe { crate::unicodeobject::utf8_payload_bytes(prefix) };
    let size = value.len() as i64;
    let end = if end > size { size } else { end };
    let stop = start + prefix.len() as i64;
    if stop > end {
        return false;
    }
    let mut i = 0;
    while i < prefix.len() {
        if value[start as usize + i] != prefix[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// `rstring.py endswith` of `start..end`, bounds that are not negative.
#[majit_macros::elidable_cannot_raise]
pub fn ll_endswith_bounds(
    s: *mut crate::unicodeobject::Utf8Str,
    suffix: *mut crate::unicodeobject::Utf8Str,
    start: i64,
    end: i64,
) -> bool {
    let value = unsafe { crate::unicodeobject::utf8_payload_bytes(s) };
    let suffix = unsafe { crate::unicodeobject::utf8_payload_bytes(suffix) };
    let size = value.len() as i64;
    let end = if end > size { size } else { end };
    let begin = end - suffix.len() as i64;
    if begin < start {
        return false;
    }
    let mut i = 0;
    while i < suffix.len() {
        if value[begin as usize + i] != suffix[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// `rstr.py LLHelpers.ll_upper_char`.
#[majit_macros::elidable_cannot_raise]
fn ll_upper_char(ch: u8) -> u8 {
    if ch >= b'a' && ch <= b'z' {
        ch - 32
    } else {
        ch
    }
}

/// `rstr.py LLHelpers.ll_upper` (`@jit.elidable`). Null after a failed
/// `mallocstr`, which raises MemoryError.
#[majit_macros::elidable_or_memerror]
pub fn ll_upper(s: *mut crate::unicodeobject::Utf8Str) -> *mut crate::unicodeobject::Utf8Str {
    let s_len = bh_lowlevel_string_len(s as i64);
    if s_len == 0 {
        return emptystrfun();
    }
    let roots = crate::gc_roots::push_roots();
    let s_slot = roots.base();
    let _ = roots.pin_root(s as crate::PyObjectRef);
    let result = mallocstr(s_len);
    if result.is_null() {
        return raise_ll_memory_error();
    }
    let s = roots.get(s_slot) as *const u8;
    let mut i = 0;
    while i < s_len {
        unsafe {
            let ch = s.add(LOWLEVEL_STRING_CHARS_OFFSET + i).read();
            (result as *mut u8)
                .add(LOWLEVEL_STRING_CHARS_OFFSET + i)
                .write(ll_upper_char(ch));
        }
        i += 1;
    }
    result
}

/// `rstr.py LLHelpers.ll_lower_char`.
#[majit_macros::elidable_cannot_raise]
fn ll_lower_char(ch: u8) -> u8 {
    if ch >= b'A' && ch <= b'Z' {
        ch + 32
    } else {
        ch
    }
}

/// `rstr.py LLHelpers.ll_lower` (`@jit.elidable`). Null after a failed
/// `mallocstr`, which raises MemoryError.
#[majit_macros::elidable_or_memerror]
pub fn ll_lower(s: *mut crate::unicodeobject::Utf8Str) -> *mut crate::unicodeobject::Utf8Str {
    let s_len = bh_lowlevel_string_len(s as i64);
    if s_len == 0 {
        return emptystrfun();
    }
    let roots = crate::gc_roots::push_roots();
    let s_slot = roots.base();
    let _ = roots.pin_root(s as crate::PyObjectRef);
    let result = mallocstr(s_len);
    if result.is_null() {
        return raise_ll_memory_error();
    }
    let s = roots.get(s_slot) as *const u8;
    let mut i = 0;
    while i < s_len {
        unsafe {
            let ch = s.add(LOWLEVEL_STRING_CHARS_OFFSET + i).read();
            (result as *mut u8)
                .add(LOWLEVEL_STRING_CHARS_OFFSET + i)
                .write(ll_lower_char(ch));
        }
        i += 1;
    }
    result
}

/// `rstr.py LLHelpers.ll_char_mul` — `@jit.elidable` on a `Char`.
///
/// `times < 0` clamps to 0. A failed `mallocstr` raises MemoryError and
/// returns null, as in [`jit_ll_str_mul`].
#[majit_macros::elidable]
pub extern "C" fn jit_ll_char_mul(ch: i64, mut times: i64) -> *mut crate::unicodeobject::Utf8Str {
    if times < 0 {
        times = 0;
    }
    let newstr = mallocstr(times as usize);
    if newstr.is_null() {
        return raise_ll_memory_error();
    }
    let mut j = 0;
    while j < times as usize {
        unsafe {
            (newstr as *mut u8)
                .add(LOWLEVEL_STRING_CHARS_OFFSET + j)
                .write(ch as u8);
        }
        j += 1;
    }
    newstr
}

/// `rstr.py LLHelpers._ll_stringslice` — `@jit.elidable` +
/// `@jit.oopspec('stroruni.slice(s1, start, stop)')`.
///
/// The first argument is an rstr `STR` (`Utf8Str` / `rpy_string`), not a
/// `W_UnicodeObject`.  `_getitem_result` slices `self._utf8[start:end]`
/// through [`ll_stringslice_startstop`] and wraps the piece afterwards.
#[majit_macros::oopspec("stroruni.slice(s1, start, stop)")]
#[majit_macros::elidable]
pub fn _ll_stringslice(
    s1: *mut crate::unicodeobject::Utf8Str,
    start: i64,
    stop: i64,
) -> *mut crate::unicodeobject::Utf8Str {
    if s1.is_null() {
        return std::ptr::null_mut();
    }
    let lgt = stop - start;
    debug_assert!(start >= 0);
    // `start` can be greater than the length of the string. `<` rather than
    // `<=` avoids another path for the JIT when `start == stop`.
    if lgt < 0 {
        return emptystrfun();
    }
    let lgt = lgt as usize;
    let roots = crate::gc_roots::push_roots();
    let s1_slot = roots.base();
    let _ = roots.pin_root(s1 as crate::PyObjectRef);
    // `s1.malloc(lgt)` is `mallocstr`; the copy below fills every char.
    let out = mallocstr(lgt);
    if out.is_null() {
        return raise_ll_memory_error();
    }
    let s1 = roots.get(s1_slot) as i64;
    unsafe {
        let src = (s1 as *const u8).add(LOWLEVEL_STRING_CHARS_OFFSET + start as usize);
        let dst = (out as *mut u8).add(LOWLEVEL_STRING_CHARS_OFFSET);
        std::ptr::copy_nonoverlapping(src, dst, lgt);
    }
    out
}

/// `rstr.py LLHelpers.ll_stringslice_startstop`.
///
/// Interpreter: `start == 0 and stop >= len` hands the source `STR` back
/// unchanged.  Jitted: clamp `stop` and always go through
/// [`_ll_stringslice`] (`we_are_jitted()` is folded to true in the
/// generated body).
pub fn ll_stringslice_startstop(
    s1: *mut crate::unicodeobject::Utf8Str,
    start: i64,
    stop: i64,
) -> *mut crate::unicodeobject::Utf8Str {
    if s1.is_null() {
        return std::ptr::null_mut();
    }
    // `len(s1.chars)` (`LLHelpers.ll_stringslice_startstop`). Keep the
    // payload a `Ptr(STR)` so the rtyper emits STRLEN (`ll_strlen`)
    // rather than `cast_ptr_to_int` of `bh_lowlevel_string_len(s1 as i64)`.
    // `bhimpl_cast_ptr_to_int` rejects that untagged GCREF.
    let n = unsafe { (*s1).length as i64 };
    let stop = if majit_rlib::jit::we_are_jitted() {
        if stop > n { n } else { stop }
    } else if stop >= n {
        if start == 0 {
            return s1;
        }
        n
    } else {
        stop
    };
    _ll_stringslice(s1, start, stop)
}

/// `objectmodel._hash_string` over STR `chars`. Empty string is `-1`.
pub(crate) fn hash_string_bytes(s: &[u8]) -> isize {
    let Some(&first) = s.first() else {
        return -1;
    };
    let mut x = (first as isize) << 7;
    for &c in s {
        x = 1000003isize.wrapping_mul(x) ^ (c as isize);
    }
    x ^ (s.len() as isize)
}

/// `STR.hash` viewed atomically: interned and rewrapped payloads can be
/// hashed from more than one thread (`W_UnicodeObject.hash` uses the same
/// `from_ptr` shape).
fn str_hash_slot<'a>(s: *mut crate::unicodeobject::Utf8Str) -> &'a std::sync::atomic::AtomicIsize {
    unsafe { std::sync::atomic::AtomicIsize::from_ptr(std::ptr::addr_of_mut!((*s).hash)) }
}

/// `_ll_strhash` digest of a byte string that has no STR: `_hash_string`,
/// then the zero substitute, so it equals `objectmodel.compute_hash` of an
/// rstr holding the same bytes.
pub fn ll_strhash_bytes(bytes: &[u8]) -> isize {
    let x = hash_string_bytes(bytes);
    if x == 0 { 29872897 } else { x }
}

/// `LLHelpers._ll_strhash` (`rstr.py`). Zero is the uncomputed memo, so a
/// real zero digest becomes `29872897` and is stored in `STR.hash`.
#[inline(never)]
#[majit_macros::dont_look_inside]
pub(crate) fn _ll_strhash(s: *mut crate::unicodeobject::Utf8Str) -> isize {
    let bytes = unsafe { crate::unicodeobject::utf8_payload_bytes(s) };
    let x = ll_strhash_bytes(bytes);
    // Borrowed here rather than through `str_hash_slot`, so the translator
    // sees the store as the `setfield` of `STR.hash` it is.
    unsafe {
        std::sync::atomic::AtomicIsize::from_ptr(std::ptr::addr_of_mut!((*s).hash))
            .store(x, std::sync::atomic::Ordering::Relaxed);
    }
    x
}

/// `LLHelpers.ll_strhash` (`rstr.py`). Null STR hashes as 0; a live STR
/// answers `s.hash` through `jit.conditional_call_elidable(s.hash,
/// _ll_strhash, s)`, which calls `_ll_strhash` only while the memo reads 0.
pub fn ll_strhash(s: *mut crate::unicodeobject::Utf8Str) -> isize {
    if s.is_null() {
        return 0;
    }
    let cached = str_hash_slot(s).load(std::sync::atomic::Ordering::Relaxed);
    majit_rlib::jit::conditional_call_elidable1(cached, _ll_strhash, s)
}

/// `Repr.rtype_str` for a rust-heap `String` (`{cap, ptr, len}`).
///
/// `rstr.py AbstractStringRepr.ll_str` is identity because the value is
/// already rstr `STR` (`{hash, chars}`). A rust-heap header is not that
/// struct, so `str()` copies the bytes into a fresh `mallocstr` payload.
/// Residual: looking inside would rtype `String` field reads as `STR`
/// offsets. The operand is a `*const String`; `Ptr(STR)` uses the
/// `operand_is_rstr_str` identity arm in `jtransform` instead.
#[majit_macros::dont_look_inside]
pub extern "C" fn jit_ll_str_from_rust_string(
    s: *const String,
) -> *mut crate::unicodeobject::Utf8Str {
    if s.is_null() {
        return emptystrfun();
    }
    let bytes = unsafe { (*s).as_bytes() };
    let n = bytes.len();
    let out = malloc_str_nofill(n);
    if out.is_null() {
        return raise_ll_memory_error();
    }
    unsafe {
        std::ptr::copy_nonoverlapping(
            bytes.as_ptr(),
            (out as *mut u8).add(LOWLEVEL_STRING_CHARS_OFFSET),
            n,
        );
    }
    out
}

/// Owning residual conversion of a by-value rust-heap `String`.
///
/// `rstr.py` `StringRepr.lowleveltype` is `Ptr(STR)`; `jtransform.py`
/// `Transformer.handle_residual_call` still sees that lltype. Native ABI
/// returns a 3-word aggregate; `helper_return_to_i64` moves it into a
/// `write_raw_owned_header` CHAR header. This helper copies the bytes into
/// a fresh STR, drops the `String` (releases its buffer), and `raw_free`s
/// the header. Sibling [`jit_ll_str_from_rust_string`] is leftover `str()`
/// of a borrowed `*const String` and must not drop.
///
/// A null header is the trampoline's failed raw malloc (`rffi.py`
/// `MakeEntry.specialize_call`): MemoryError is already pending, so do
/// not treat this as empty STR and do not free. A non-null header is
/// always dropped and `raw_free`d once, including when `mallocstr` fails
/// (`ll_str.py` `ll_int2dec`).
#[majit_macros::dont_look_inside]
pub extern "C" fn jit_ll_str_from_owned_rust_string(
    s: *mut String,
) -> *mut crate::unicodeobject::Utf8Str {
    if s.is_null() {
        return std::ptr::null_mut();
    }
    let out = jit_ll_str_from_rust_string(s);
    unsafe {
        let _owned = std::ptr::read(s);
        majit_rlib::lltypesystem::rffi::raw_free(s as usize);
    }
    out
}

/// `ll_str.py ll_int2dec` — `@jit.elidable` decimal render of a Signed
/// into a fresh rstr `STR`, returned as the `Ptr(STR)` it is.
/// `descr_repr` (intobject.py) wraps the result with
/// `space.newutf8(res, len(res))`. `mallocstr` failure raises MemoryError
/// and returns null.
#[majit_macros::elidable]
pub extern "C" fn jit_ll_int2dec(val: i64) -> *mut crate::unicodeobject::Utf8Str {
    let sign = usize::from(val < 0);
    let mut uval = if val < 0 {
        (val as u64).wrapping_neg()
    } else {
        val as u64
    };
    let is_zero = uval == 0;
    let mut len = 0usize;
    let mut i = uval;
    while i != 0 {
        len += 1;
        i /= 10;
    }
    let total_len = sign + len + usize::from(is_zero);
    // `mallocstr(total_len)`; the sign or `'0'` and the digit loop fill every
    // char.
    let out = mallocstr(total_len);
    if out.is_null() {
        return raise_ll_memory_error();
    }
    unsafe {
        let dst = (out as *mut u8).add(LOWLEVEL_STRING_CHARS_OFFSET);
        let first = if sign != 0 {
            Some(b'-')
        } else if is_zero {
            Some(b'0')
        } else {
            None
        };
        if let Some(ch) = first {
            *dst = ch;
        }
        let mut j = 0usize;
        while j < len {
            *dst.add(total_len - j - 1) = b'0' + (uval % 10) as u8;
            uval /= 10;
            j += 1;
        }
    }
    out
}

/// `ll_str.py hex_chars` — immortal `'0123456789abcdef'` nibble table.
const HEX_CHARS: &[u8; 16] = b"0123456789abcdef";

/// `ll_str.py ll_int2hex(i, addPrefix=False)` — `@jit.elidable` lowercase
/// hex render of the unsigned bits into a fresh rstr `STR`. No `0x`
/// prefix; `0` → `"0"`. `mallocstr` failure raises MemoryError and
/// returns null.
#[majit_macros::elidable]
pub extern "C" fn jit_ll_int2hex(val: u64) -> *mut crate::unicodeobject::Utf8Str {
    // `malloc(CHAR_ARRAY, 20)` — digits least-significant first.
    let mut temp = [0u8; 20];
    let mut len = 0usize;
    // `ll_unsigned(i)`: unsigned input, so upstream's sign branch is constant 0.
    let mut i = val;
    if i == 0 {
        len = 1;
        temp[0] = b'0';
    } else {
        while i != 0 {
            temp[len] = HEX_CHARS[(i & 0xf) as usize];
            i >>= 4;
            len += 1;
        }
    }
    let result = mallocstr(len);
    if result.is_null() {
        return raise_ll_memory_error();
    }
    // `result.hash = 0` is already stored by `mallocstr`.
    unsafe {
        let dst = (result as *mut u8).add(LOWLEVEL_STRING_CHARS_OFFSET);
        let mut j = 0usize;
        while j < len {
            *dst.add(j) = temp[len - j - 1];
            j += 1;
        }
    }
    result
}

/// `rgc.ll_shrink_array(buf, new_len)` — the non-virtual residual target of the
/// StringBuilder / UnicodeBuilder `build` tree's `ll_shrink_final`.
///
/// Selects the STR / UNICODE width from `buf`'s GC type id
/// ([`shrink_array_width`]) so a single residual target serves both builder
/// widths; the jtransform retarget names this one symbol for either. Only the
/// non-virtual buffer reaches here — a virtual buffer is folded by
/// `opt_call_shrink_array`.
///
/// `extern "C"` so the JIT residual call reaches it through the fnaddr registry.
pub extern "C" fn jit_ll_shrink_array(buf: crate::PyObjectRef, new_len: i64) -> crate::PyObjectRef {
    // Width discovery reads the GC type header, so it needs the same entry
    // livevar normalization as the shrink itself rather than dereferencing the
    // raw residual-call word first.
    let roots = crate::gc_roots::push_roots();
    let buf = roots.pin_root(buf) as i64;
    let (base_size, item_size) = shrink_array_width(buf);
    shrink_lowlevel_array(buf, new_len, base_size, item_size) as crate::PyObjectRef
}

pub fn bh_lowlevel_chars_offset(item_size: usize) -> usize {
    if item_size == 1 {
        LOWLEVEL_STR_BASE_SIZE - 1
    } else {
        LOWLEVEL_UNICODE_BASE_SIZE
    }
}

pub fn bh_read_lowlevel_string(string: i64, item_size: usize) -> Vec<i64> {
    let len = bh_lowlevel_string_len(string);
    let chars_offset = bh_lowlevel_chars_offset(item_size);
    let mut chars = Vec::with_capacity(len);
    for index in 0..len {
        let addr = unsafe { (string as *const u8).add(chars_offset + index * item_size) };
        let value = unsafe {
            match item_size {
                1 => *addr as i64,
                4 => *(addr as *const u32) as i64,
                _ => *(addr as *const i64),
            }
        };
        chars.push(value);
    }
    chars
}

pub fn bh_write_lowlevel_char(string: i64, index: usize, char: i64, item_size: usize) {
    if string == 0 {
        return;
    }
    let chars_offset = bh_lowlevel_chars_offset(item_size);
    unsafe {
        let addr = (string as *mut u8).add(chars_offset + index * item_size);
        match item_size {
            1 => addr.write(char as u8),
            4 => (addr as *mut u32).write(char as u32),
            _ => (addr as *mut i64).write(char),
        }
    }
}

/// `llmemory.raw_memcopy`. Not a jitcode op (`misc.py _raw_memcopy_opaque`):
/// the body stays residual so look-inside graphs do not emit `raw_memcopy/iii`.
#[majit_macros::dont_look_inside_cannot_raise]
pub extern "C" fn jit_raw_memcopy(src: i64, dst: i64, nbytes: i64) {
    if nbytes <= 0 {
        return;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, nbytes as usize);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ll_join_strs_joins_the_payloads() {
        let text = |bytes: &[u8]| {
            crate::unicodeobject::alloc_utf8_payload(bytes, false) as crate::PyObjectRef
        };
        let empty = crate::PY_NULL;
        let (head, tail) = (text(b"head "), text("t\u{e9}l".as_bytes()));
        let cases: [(&[crate::PyObjectRef], &str); 5] = [
            (&[head, tail], "head t\u{e9}l"),
            (&[head, empty, tail], "head t\u{e9}l"),
            (&[empty, tail, head], "t\u{e9}lhead "),
            (&[empty, empty], ""),
            (&[head, head, head], "head head head "),
        ];
        for (items, want) in cases {
            let joined = ll_join_strs(items);
            assert!(!joined.is_null());
            assert_eq!(
                unsafe { crate::unicodeobject::utf8_payload_bytes(joined) },
                want.as_bytes()
            );
        }
        // Length 1 answers the item itself.
        assert_eq!(ll_join_strs(&[head]) as crate::PyObjectRef, head);
    }

    #[test]
    fn mallocstr_nofill_sets_hash_len_and_trailing_nul() {
        // `rstr.mallocstr` with `malloc_zero_filled = False`.
        let buf = malloc_str_nofill(4);
        assert!(!buf.is_null());
        assert!(
            !majit_gc::is_immortal_header_payload(buf as usize),
            "rstr.mallocstr fallback is reclaimable, not an arena prebuilt"
        );
        unsafe {
            let hdr = majit_gc::header::header_of(buf as usize);
            assert!((*hdr).has_flag(majit_gc::GcFlags::GCFLAG_NO_HEAP_PTRS));
            assert!((*hdr).has_flag(majit_gc::GcFlags::GCFLAG_TRACK_YOUNG_PTRS));
            assert_eq!(*(buf as *const usize), 0);
            assert_eq!(
                *((buf as *const u8).add(LOWLEVEL_STRING_LEN_OFFSET) as *const usize),
                4
            );
            assert_eq!(
                *((buf as *const u8).add(LOWLEVEL_STRING_CHARS_OFFSET + 4)),
                0
            );
        }
        for index in 0..4 {
            bh_write_lowlevel_char(buf as i64, index, (b'w' + index as u8) as i64, 1);
        }
        assert_eq!(
            bh_read_lowlevel_string(buf as i64, 1),
            vec![b'w' as i64, b'x' as i64, b'y' as i64, b'z' as i64]
        );
        bh_free_lowlevel_string(buf as i64, LOWLEVEL_STR_BASE_SIZE, 1);
    }

    #[test]
    fn ll_stringslice_startstop_identity_and_cut() {
        let buf = bh_alloc_lowlevel_string(5, LOWLEVEL_STR_BASE_SIZE, 1);
        assert_ne!(buf, 0);
        for index in 0..5 {
            bh_write_lowlevel_char(buf, index, (b'a' + index as u8) as i64, 1);
        }
        let s1 = buf as *mut crate::unicodeobject::Utf8Str;
        assert_eq!(ll_stringslice_startstop(s1, 0, 5), s1);
        let cut = ll_stringslice_startstop(s1, 1, 3);
        assert!(!cut.is_null());
        assert_ne!(cut, s1);
        assert_eq!(bh_lowlevel_string_len(cut as i64), 2);
        assert_eq!(bh_read_lowlevel_string(cut as i64, 1), vec![98, 99]);
        // `start > stop` answers the one prebuilt empty string.
        let empty = _ll_stringslice(s1, 3, 1);
        assert_eq!(empty, emptystrfun());
        assert_eq!(empty, _ll_stringslice(s1, 4, 0));
        assert_eq!(bh_lowlevel_string_len(empty as i64), 0);
        // `convert_const` precomputes the hash.
        assert_eq!(unsafe { (*empty).hash }, -1);
        assert!(majit_gc::is_immortal_header_payload(empty as usize));
        bh_free_lowlevel_string(buf, LOWLEVEL_STR_BASE_SIZE, 1);
        bh_free_lowlevel_string(cut as i64, LOWLEVEL_STR_BASE_SIZE, 1);
    }

    #[test]
    fn ll_strhash_null_empty_and_cache() {
        assert_eq!(ll_strhash(std::ptr::null_mut()), 0);
        let empty = bh_alloc_lowlevel_string(0, LOWLEVEL_STR_BASE_SIZE, 1);
        assert_ne!(empty, 0);
        let empty = empty as *mut crate::unicodeobject::Utf8Str;
        assert_eq!(unsafe { (*empty).hash }, 0);
        assert_eq!(ll_strhash(empty), -1);
        assert_eq!(unsafe { (*empty).hash }, -1);
        assert_eq!(ll_strhash(empty), -1);
        bh_free_lowlevel_string(empty as i64, LOWLEVEL_STR_BASE_SIZE, 1);

        let buf = bh_alloc_lowlevel_string(1, LOWLEVEL_STR_BASE_SIZE, 1);
        bh_write_lowlevel_char(buf, 0, b'a' as i64, 1);
        let s = buf as *mut crate::unicodeobject::Utf8Str;
        let first = ll_strhash(s);
        assert_ne!(first, 0);
        assert_eq!(unsafe { (*s).hash }, first);
        assert_eq!(ll_strhash(s), first);
        bh_free_lowlevel_string(buf, LOWLEVEL_STR_BASE_SIZE, 1);
    }

    #[test]
    fn jit_ll_str_from_rust_string_copies_bytes_into_rstr() {
        let src = String::from("int");
        let buf = jit_ll_str_from_rust_string(&src);
        assert!(!buf.is_null());
        let buf = buf as i64;
        assert_eq!(bh_lowlevel_string_len(buf), 3);
        assert_eq!(
            bh_read_lowlevel_string(buf, 1),
            vec![b'i' as i64, b'n' as i64, b't' as i64]
        );
        // Source layout is untouched; the payload is a distinct STR.
        assert_ne!(buf as *const u8, src.as_ptr());
        bh_free_lowlevel_string(buf, LOWLEVEL_STR_BASE_SIZE, 1);
    }

    #[test]
    fn jit_ll_str_from_rust_string_empty_string_copies() {
        let src = String::new();
        let buf = jit_ll_str_from_rust_string(&src);
        assert!(!buf.is_null());
        assert_ne!(buf as usize, (&src as *const String) as usize);
        assert_eq!(bh_lowlevel_string_len(buf as i64), 0);
        bh_free_lowlevel_string(buf as i64, LOWLEVEL_STR_BASE_SIZE, 1);
    }

    #[test]
    fn jit_ll_str_from_owned_rust_string_copies_bytes_and_releases_header() {
        let src = String::from("int");
        let src_bytes_ptr = src.as_ptr();
        let header = majit_rlib::lltypesystem::rffi::write_raw_owned_header(src) as *mut String;
        assert!(!header.is_null());
        let buf = jit_ll_str_from_owned_rust_string(header);
        assert!(!buf.is_null());
        let buf = buf as i64;
        assert_eq!(bh_lowlevel_string_len(buf), 3);
        assert_eq!(
            bh_read_lowlevel_string(buf, 1),
            vec![b'i' as i64, b'n' as i64, b't' as i64]
        );
        assert_ne!(buf as *const u8, src_bytes_ptr);
        bh_free_lowlevel_string(buf, LOWLEVEL_STR_BASE_SIZE, 1);
    }

    #[test]
    fn jit_ll_str_from_owned_rust_string_empty_string_releases_header() {
        let src = String::new();
        let header = majit_rlib::lltypesystem::rffi::write_raw_owned_header(src) as *mut String;
        assert!(!header.is_null());
        let buf = jit_ll_str_from_owned_rust_string(header);
        assert!(!buf.is_null());
        assert_eq!(bh_lowlevel_string_len(buf as i64), 0);
        bh_free_lowlevel_string(buf as i64, LOWLEVEL_STR_BASE_SIZE, 1);
    }

    /// A null header is the trampoline's failed raw malloc
    /// (`rffi.py` `MakeEntry.specialize_call`). Do not treat it as empty
    /// STR; there is no header to free. MemoryError is already pending
    /// from `raw_malloc_varsize_char`. There is no fail-next hook for a
    /// live `mallocstr` of a small String, so the STR-fail arm is the
    /// null return of [`jit_ll_str_from_rust_string`] after the header
    /// has been dropped.
    #[test]
    fn jit_ll_str_from_owned_rust_string_null_header_returns_null() {
        let buf = jit_ll_str_from_owned_rust_string(std::ptr::null_mut());
        assert!(buf.is_null());
    }

    #[test]
    fn jit_ll_int2hex_renders_unsigned_lowercase() {
        for (val, expected) in [(0u64, "0"), (0x1a, "1a"), (u64::MAX, "ffffffffffffffff")] {
            let buf = jit_ll_int2hex(val);
            assert!(!buf.is_null());
            let buf = buf as i64;
            assert_eq!(bh_lowlevel_string_len(buf), expected.len());
            let chars: String = bh_read_lowlevel_string(buf, 1)
                .into_iter()
                .map(|c| c as u8 as char)
                .collect();
            assert_eq!(chars, expected);
            bh_free_lowlevel_string(buf, LOWLEVEL_STR_BASE_SIZE, 1);
        }
    }

    #[test]
    fn jit_ll_int2dec_renders_signed_decimal() {
        for val in [0i64, 1, -1, 10, -10, i64::MIN, i64::MAX] {
            let buf = jit_ll_int2dec(val);
            assert!(!buf.is_null());
            let buf = buf as i64;
            let expected = val.to_string();
            assert_eq!(bh_lowlevel_string_len(buf), expected.len());
            let chars: String = bh_read_lowlevel_string(buf, 1)
                .into_iter()
                .map(|c| c as u8 as char)
                .collect();
            assert_eq!(chars, expected);
            bh_free_lowlevel_string(buf, LOWLEVEL_STR_BASE_SIZE, 1);
        }
    }

    #[test]
    fn jit_ll_str_mul_repeats_and_clamps_negative() {
        let one = jit_ll_int2dec(0);
        // `0` renders as `"0"` — one char, used as the fill.
        assert_eq!(bh_lowlevel_string_len(one as i64), 1);
        let four = jit_ll_str_mul(one, 4);
        assert_eq!(bh_lowlevel_string_len(four as i64), 4);
        assert_eq!(
            bh_read_lowlevel_string(four as i64, 1),
            vec![b'0' as i64; 4]
        );
        let empty = jit_ll_str_mul(one, 0);
        assert_eq!(bh_lowlevel_string_len(empty as i64), 0);
        let also_empty = jit_ll_str_mul(one, -1);
        assert_eq!(bh_lowlevel_string_len(also_empty as i64), 0);
        // `ovfcheck(len * times)` fails: the MemoryError answer is null.
        assert!(jit_ll_str_mul(four, i64::MAX).is_null());
        bh_free_lowlevel_string(one as i64, LOWLEVEL_STR_BASE_SIZE, 1);
        bh_free_lowlevel_string(four as i64, LOWLEVEL_STR_BASE_SIZE, 1);
        bh_free_lowlevel_string(empty as i64, LOWLEVEL_STR_BASE_SIZE, 1);
        bh_free_lowlevel_string(also_empty as i64, LOWLEVEL_STR_BASE_SIZE, 1);
    }

    fn write_ll_len(s: *mut crate::unicodeobject::Utf8Str, len: usize) {
        unsafe {
            ((s as *mut u8).add(LOWLEVEL_STRING_LEN_OFFSET) as *mut usize).write(len);
        }
    }

    #[test]
    fn jit_ll_str_mul_overflow_returns_null() {
        let _ = majit_ir::eval_breaker_word::take_memory_error();
        // `"100"` is three chars; `3 * i64::MAX` overflows `usize` without a
        // huge allocation (`LLHelpers.ll_str_mul` `ovfcheck`).
        let three = jit_ll_int2dec(100);
        assert_eq!(bh_lowlevel_string_len(three as i64), 3);
        let out = jit_ll_str_mul(three, i64::MAX);
        let pending = majit_ir::eval_breaker_word::take_memory_error();
        assert!(out.is_null());
        assert!(
            !pending,
            "ll_str_mul overflow must not arm the eval-breaker MemoryError bit"
        );
        bh_free_lowlevel_string(three as i64, LOWLEVEL_STR_BASE_SIZE, 1);
    }

    /// `transform.py _ll_malloc_varsize_no_length`: a null allocation raises
    /// MemoryError. `i64::MAX` chars has no valid layout, so nothing is
    /// allocated.
    #[test]
    fn failed_mallocstr_raises_memory_error() {
        let _hook_lock = crate::gc_hook::hook_test_guard();
        crate::interp_exceptions::install_test_rpyexc();
        let raised = |out: *mut crate::unicodeobject::Utf8Str| {
            assert!(out.is_null());
            assert_eq!(
                crate::interp_exceptions::rpyexc_fetch(),
                crate::interp_exceptions::memory_error_singleton()
            );
        };
        let _ = crate::interp_exceptions::rpyexc_fetch();
        raised(jit_ll_char_mul(b'a' as i64, i64::MAX));
        let s1 = jit_ll_int2dec(100);
        raised(_ll_stringslice(s1, 0, i64::MAX));
        bh_free_lowlevel_string(s1 as i64, LOWLEVEL_STR_BASE_SIZE, 1);
    }

    #[test]
    fn jit_ll_strconcat_overflow_returns_null() {
        let _ = majit_ir::eval_breaker_word::take_memory_error();
        let s1 = jit_ll_int2dec(1);
        let s2 = jit_ll_int2dec(2);
        let orig1 = bh_lowlevel_string_len(s1 as i64);
        let orig2 = bh_lowlevel_string_len(s2 as i64);
        // `len1 + len2` overflow without allocating: each length is just
        // over half of `usize::MAX`.
        write_ll_len(s1, usize::MAX / 2 + 1);
        write_ll_len(s2, usize::MAX / 2 + 1);
        let out = jit_ll_strconcat(s1, s2);
        let pending = majit_ir::eval_breaker_word::take_memory_error();
        write_ll_len(s1, orig1);
        write_ll_len(s2, orig2);
        assert!(out.is_null());
        assert!(
            !pending,
            "ll_strconcat overflow must not arm the eval-breaker MemoryError bit"
        );
        bh_free_lowlevel_string(s1 as i64, LOWLEVEL_STR_BASE_SIZE, 1);
        bh_free_lowlevel_string(s2 as i64, LOWLEVEL_STR_BASE_SIZE, 1);
    }

    #[test]
    fn jit_ll_streq_compares_payload_chars() {
        use crate::unicodeobject::UnicodeValueStorage;
        let p = |s: i64| s as *const UnicodeValueStorage;
        let seven = jit_ll_int2dec(7) as i64;
        let seven_again = jit_ll_int2dec(7) as i64;
        let eight = jit_ll_int2dec(8) as i64;
        let seventy = jit_ll_int2dec(70) as i64;
        assert_ne!(seven, seven_again);
        assert_eq!(jit_ll_streq(p(seven), p(seven)), 1);
        assert_eq!(jit_ll_streq(p(seven), p(seven_again)), 1);
        assert_eq!(jit_ll_streq(p(seven), p(eight)), 0);
        assert_eq!(jit_ll_streq(p(seven), p(seventy)), 0);
        assert_eq!(jit_ll_streq(p(seven), p(0)), 0);
        assert_eq!(jit_ll_streq(p(0), p(0)), 1);
        for s in [seven, seven_again, eight, seventy] {
            bh_free_lowlevel_string(s, LOWLEVEL_STR_BASE_SIZE, 1);
        }
    }

    #[test]
    fn jit_ll_first_non_ascii_char_scans_str_chars() {
        use crate::unicodeobject::UnicodeValueStorage;
        let p = |s: i64| s as *const UnicodeValueStorage;
        let seven = jit_ll_int2dec(7) as i64;
        let seventy = jit_ll_int2dec(70) as i64;
        assert_eq!(jit_ll_first_non_ascii_char(p(seven)), -1);
        assert_eq!(jit_ll_first_non_ascii_char(p(seventy)), -1);
        let high = bh_alloc_lowlevel_string(4, LOWLEVEL_STR_BASE_SIZE, 1);
        assert_ne!(high, 0);
        bh_write_lowlevel_char(high, 0, b'a' as i64, 1);
        bh_write_lowlevel_char(high, 1, b'b' as i64, 1);
        bh_write_lowlevel_char(high, 2, 0x80, 1);
        bh_write_lowlevel_char(high, 3, b'c' as i64, 1);
        assert_eq!(jit_ll_first_non_ascii_char(p(high)), 2);
        for s in [seven, seventy, high] {
            bh_free_lowlevel_string(s, LOWLEVEL_STR_BASE_SIZE, 1);
        }
    }

    #[test]
    fn jit_ll_first_non_ascii_char_window_scans_bytes() {
        let ascii = b"abc";
        assert_eq!(
            jit_ll_first_non_ascii_char_window(ascii.as_ptr() as i64, ascii.len() as i64),
            -1
        );
        let high = b"ab\x80d";
        assert_eq!(
            jit_ll_first_non_ascii_char_window(high.as_ptr() as i64, high.len() as i64),
            2
        );
        assert_eq!(jit_ll_first_non_ascii_char_window(0, 0), -1);
    }

    #[test]
    fn jit_ll_strcmp_orders_payload_chars_then_length() {
        use crate::unicodeobject::UnicodeValueStorage;
        let p = |s: i64| s as *const UnicodeValueStorage;
        let seven = jit_ll_int2dec(7) as i64;
        let seven_again = jit_ll_int2dec(7) as i64;
        let eight = jit_ll_int2dec(8) as i64;
        let seventy = jit_ll_int2dec(70) as i64;
        assert_eq!(jit_ll_strcmp(p(seven), p(seven_again)), 0);
        assert_eq!(jit_ll_strcmp(p(seven), p(eight)), -1);
        assert_eq!(jit_ll_strcmp(p(eight), p(seven)), 1);
        assert_eq!(jit_ll_strcmp(p(seven), p(seventy)), -1);
        assert_eq!(jit_ll_strcmp(p(seventy), p(eight)), -1);
        for s in [seven, seven_again, eight, seventy] {
            bh_free_lowlevel_string(s, LOWLEVEL_STR_BASE_SIZE, 1);
        }
    }

    #[test]
    fn jit_ll_str_eq_helpers_match_support_py() {
        use crate::unicodeobject::UnicodeValueStorage;
        let p = |s: i64| s as *const UnicodeValueStorage;
        let null = std::ptr::null::<UnicodeValueStorage>();
        let whole = jit_ll_int2dec(12345) as i64;
        let mid = jit_ll_int2dec(234) as i64;
        let mid_again = jit_ll_int2dec(234) as i64;
        let other = jit_ll_int2dec(235) as i64;
        let three = jit_ll_int2dec(3) as i64;
        assert_eq!(jit_ll_str_eq_slice_nonnull(p(whole), 1, 3, p(mid)), 1);
        assert_eq!(jit_ll_str_eq_slice_nonnull(p(whole), 1, 3, p(other)), 0);
        assert_eq!(jit_ll_str_eq_slice_nonnull(p(whole), 1, 2, p(mid)), 0);
        assert_eq!(jit_ll_str_eq_slice_checknull(p(whole), 1, 3, null), 0);
        assert_eq!(jit_ll_str_eq_slice_checknull(p(whole), 1, 3, p(mid)), 1);
        assert_eq!(jit_ll_str_eq_slice_char(p(whole), 2, 1, b'3' as i64), 1);
        assert_eq!(jit_ll_str_eq_slice_char(p(whole), 2, 2, b'3' as i64), 0);
        assert_eq!(jit_ll_str_eq_nonnull(p(mid), p(mid_again)), 1);
        assert_eq!(jit_ll_str_eq_nonnull(p(mid), p(whole)), 0);
        assert_eq!(jit_ll_str_eq_nonnull_char(p(three), b'3' as i64), 1);
        assert_eq!(jit_ll_str_eq_nonnull_char(p(mid), b'2' as i64), 0);
        assert_eq!(jit_ll_str_eq_checknull_char(null, b'3' as i64), 0);
        assert_eq!(jit_ll_str_eq_checknull_char(p(three), b'3' as i64), 1);
        assert_eq!(jit_ll_str_eq_lengthok(p(mid), p(mid_again)), 1);
        assert_eq!(jit_ll_str_eq_lengthok(p(mid), p(other)), 0);
        for s in [whole, mid, mid_again, other, three] {
            bh_free_lowlevel_string(s, LOWLEVEL_STR_BASE_SIZE, 1);
        }
    }

    #[test]
    fn jit_ll_unicode_eq_helpers_match_support_py() {
        type U = majit_rlib::lltypesystem::rstr::UNICODE;
        let alloc_unicode = |chars: &[u32]| -> (Vec<u64>, *const U) {
            let nbytes = std::mem::size_of::<U>()
                .saturating_add(chars.len().saturating_mul(std::mem::size_of::<u32>()));
            let nwords = (nbytes + std::mem::size_of::<u64>() - 1) / std::mem::size_of::<u64>();
            let mut buf = vec![0u64; nwords.max(1)];
            let p = buf.as_mut_ptr() as *mut U;
            unsafe {
                (*p).hash = 0;
                (*p).length = chars.len();
                if !chars.is_empty() {
                    std::ptr::copy_nonoverlapping(
                        chars.as_ptr(),
                        (*p).chars.as_mut_ptr(),
                        chars.len(),
                    );
                }
            }
            (buf, p as *const U)
        };

        let null = std::ptr::null::<U>();
        let (_whole_buf, whole) = alloc_unicode(&[0x41, 0x0100, 0x1F600, 0x42, 0x43]);
        let (_mid_buf, mid) = alloc_unicode(&[0x0100, 0x1F600, 0x42]);
        let (_mid_again_buf, mid_again) = alloc_unicode(&[0x0100, 0x1F600, 0x42]);
        let (_other_buf, other) = alloc_unicode(&[0x0100, 0x1F600, 0x43]);
        let (_grin_buf, grin) = alloc_unicode(&[0x1F600]);
        assert_eq!(jit_ll_unicode_eq_slice_nonnull(whole, 1, 3, mid), 1);
        assert_eq!(jit_ll_unicode_eq_slice_nonnull(whole, 1, 3, other), 0);
        assert_eq!(jit_ll_unicode_eq_slice_nonnull(whole, 1, 2, mid), 0);
        assert_eq!(jit_ll_unicode_eq_slice_checknull(whole, 1, 3, null), 0);
        assert_eq!(jit_ll_unicode_eq_slice_checknull(whole, 1, 3, mid), 1);
        assert_eq!(jit_ll_unicode_eq_slice_char(whole, 2, 1, 0x1F600), 1);
        assert_eq!(jit_ll_unicode_eq_slice_char(whole, 2, 2, 0x1F600), 0);
        assert_eq!(jit_ll_unicode_eq_nonnull(mid, mid_again), 1);
        assert_eq!(jit_ll_unicode_eq_nonnull(mid, whole), 0);
        assert_eq!(jit_ll_unicode_eq_nonnull_char(grin, 0x1F600), 1);
        assert_eq!(jit_ll_unicode_eq_nonnull_char(mid, 0x0100), 0);
        assert_eq!(jit_ll_unicode_eq_checknull_char(null, 0x1F600), 0);
        assert_eq!(jit_ll_unicode_eq_checknull_char(grin, 0x1F600), 1);
        assert_eq!(jit_ll_unicode_eq_lengthok(mid, mid_again), 1);
        assert_eq!(jit_ll_unicode_eq_lengthok(mid, other), 0);
    }

    #[test]
    fn shrink_lowlevel_array_str_truncates_and_preserves_hash() {
        let buf = bh_alloc_lowlevel_string(8, LOWLEVEL_STR_BASE_SIZE, 1);
        assert_ne!(buf, 0);
        // A non-zero cached hash must survive the realloc-shrink.
        unsafe { (buf as *mut usize).write(0xdead_beef) };
        for index in 0..8 {
            bh_write_lowlevel_char(buf, index, (b'a' + index as u8) as i64, 1);
        }
        let new_buf = shrink_lowlevel_array(buf, 5, LOWLEVEL_STR_BASE_SIZE, 1);
        assert_ne!(new_buf, 0);
        assert_eq!(bh_lowlevel_string_len(new_buf), 5);
        assert_eq!(unsafe { *(new_buf as *const usize) }, 0xdead_beef);
        assert_eq!(
            bh_read_lowlevel_string(new_buf, 1),
            vec![97, 98, 99, 100, 101]
        );
        bh_free_lowlevel_string(new_buf, LOWLEVEL_STR_BASE_SIZE, 1);
    }

    #[test]
    fn shrink_lowlevel_array_unicode_copies_width_4_items() {
        let buf = bh_alloc_lowlevel_string(4, LOWLEVEL_UNICODE_BASE_SIZE, 4);
        assert_ne!(buf, 0);
        for index in 0..4 {
            bh_write_lowlevel_char(buf, index, 0x1_0000 + index as i64, 4);
        }
        let new_buf = shrink_lowlevel_array(buf, 2, LOWLEVEL_UNICODE_BASE_SIZE, 4);
        assert_ne!(new_buf, 0);
        assert_eq!(bh_lowlevel_string_len(new_buf), 2);
        assert_eq!(
            bh_read_lowlevel_string(new_buf, 4),
            vec![0x1_0000, 0x1_0001]
        );
        bh_free_lowlevel_string(new_buf, LOWLEVEL_UNICODE_BASE_SIZE, 4);
    }

    #[test]
    fn jit_ll_shrink_array_defaults_to_str_for_a_raw_buffer() {
        // A raw-fallback buffer is not GC-owned, so the width defaults to STR.
        let buf = bh_alloc_lowlevel_string(6, LOWLEVEL_STR_BASE_SIZE, 1);
        assert_ne!(buf, 0);
        for index in 0..6 {
            bh_write_lowlevel_char(buf, index, (b'A' + index as u8) as i64, 1);
        }
        let new_buf = jit_ll_shrink_array(buf as crate::PyObjectRef, 3);
        assert!(!new_buf.is_null());
        let new_buf = new_buf as i64;
        assert_eq!(bh_lowlevel_string_len(new_buf), 3);
        assert_eq!(bh_read_lowlevel_string(new_buf, 1), vec![65, 66, 67]);
        bh_free_lowlevel_string(new_buf, LOWLEVEL_STR_BASE_SIZE, 1);
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_object__lowlevel_string.rs"
    ));
}
