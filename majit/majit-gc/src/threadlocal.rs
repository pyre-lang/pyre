//! `pypy_threadlocal_s` (`rthread.py` `ThreadLocalField`).
//!
//! Compiled code receives the address of this thread's container as its
//! `threadlocal_addr` argument (`llmodel.py` `threadlocalref_addr`) and reads a
//! field at `threadlocal_addr + tlfield.getoffset()`. The fields are words;
//! an `rffi.INT` field keeps its value in the low half, as
//! `llerrno.py long2int` reads it on a little-endian host.
//!
//! The words below [`FIRST_TLFIELD_OFS`] are the `ThreadLocalReference`
//! slots `THREADLOCALREF_GET` reads.
//!
//! # Single-owner nursery cursor
//!
//! At any instant at most one thread's [`TLFIELD_NURSERY_FREE_OFS`] /
//! [`TLFIELD_NURSERY_TOP_OFS`] pair holds the live bump cursor (the cursor
//! owner). Every other thread's pair is `(0, 0)`, so the inline fast-path
//! test `free + size <= top` fails for every size > 0 and a non-owner that
//! reaches an inline bump falls to the slow path instead of allocating.
//!
//! [`gc_thread_run`] (`rthread.py` `gc_thread_run`, the hook
//! `shadowstack.py thread_run` hangs off) copies the live pair onto the
//! caller, zeros the previous owner, and republishes the bump addresses.
//! `rgil::release` moves the pair to the GC-owned fallback words before the
//! GIL word is cleared, so only the GIL holder (or a thread parked inside
//! `rgil::yield_thread`, which re-acquires before it runs again) ever owns
//! the cursor, and a thread may exit without the GIL. A thread that exits
//! while it owns the cursor (the GIL not initialized) hands it back from
//! a thread-exit hook registered when the thread claims the cursor,
//! `rthread.py` `gc_thread_die`.
//!
//! These two words are `ThreadLocalField`s in the `rthread.py` sense.
//! Upstream keeps `nursery_free` / `nursery_top` as IncrementalMiniMarkGC
//! instance attributes (`incminimark.py`). The per-thread location is the
//! pyre free-threading adaptation recorded in `pyre/design.md` section 3.3.

use std::cell::UnsafeCell;

use crate::nursery::NurseryPtrs;

/// Bytes in one container word.
pub const WORD: usize = 8;

/// Words in the container.
pub const THREADLOCAL_WORDS: usize = 38;

/// First word the fixed fields own; the words below it are
/// `ThreadLocalReference` slots.
pub const FIRST_TLFIELD_OFS: usize = 24 * WORD;

/// `tlfield_p_errno` — the address of this thread's C `errno`.
pub const TLFIELD_P_ERRNO_OFS: usize = 24 * WORD;
/// `tlfield_rpy_errno`.
pub const TLFIELD_RPY_ERRNO_OFS: usize = 25 * WORD;
/// `tlfield_alt_errno`.
pub const TLFIELD_ALT_ERRNO_OFS: usize = 26 * WORD;
/// `tlfield_rpy_lasterror`.
pub const TLFIELD_RPY_LASTERROR_OFS: usize = 27 * WORD;
/// `tlfield_alt_lasterror`.
pub const TLFIELD_ALT_LASTERROR_OFS: usize = 28 * WORD;
/// The `errno` a target without a C library points `p_errno` at.
#[cfg(target_arch = "wasm32")]
const NO_LIBC_ERRNO_OFS: usize = 29 * WORD;
/// `tlfield_thread_ident` — filled from `pthread_self` / `GetCurrentThreadId`
/// in `_RPy_ThreadLocals_Init`.
pub const TLFIELD_THREAD_IDENT_OFS: usize = 30 * WORD;
/// `tlfield_nursery_free` — the live bump cursor when this thread owns it.
///
/// Adjacent to [`TLFIELD_NURSERY_TOP_OFS`] so a `*mut NurseryPtrs` overlay
/// matches `malloc_fast` loading both words from the published free address.
pub const TLFIELD_NURSERY_FREE_OFS: usize = 31 * WORD;
/// `tlfield_nursery_top` — the live bump limit when this thread owns it.
pub const TLFIELD_NURSERY_TOP_OFS: usize = 32 * WORD;

/// JIT shadow-stack top. `shadowstack.py ShadowStackPool.thread_run` swaps
/// upstream's global `root_stack_top`; pyre keeps the word in each thread's
/// container, read via `threadlocal_addr`, like the nursery words (design §3.3).
pub const TLFIELD_JF_ROOT_STACK_TOP_OFS: usize = 33 * WORD;
/// JIT shadow-stack limit, updated with the top whenever its buffer grows.
pub const TLFIELD_JF_ROOT_STACK_LIMIT_OFS: usize = 34 * WORD;
/// Handle to this thread's current `TraceAttempt`.
///
/// Upstream's MetaInterp is a local on this thread's stack (`warmstate.py`
/// `bound_reached`, `compile.py` `_trace_and_compile_from_bridge`); this word
/// is the handle to it.
pub const TLFIELD_CURRENT_TRACE_ATTEMPT_OFS: usize = 35 * WORD;
/// `pos_exc_value` / `pos_exception` (`llmodel.py`
/// `_setup_exception_handling_translated`): the pending exception of this
/// thread and its `typeptr`. Upstream has one pair in `rpy_exc_info`, which
/// the GIL protects.
pub const TLFIELD_EXC_VALUE_OFS: usize = 36 * WORD;
pub const TLFIELD_EXC_TYPE_OFS: usize = 37 * WORD;

const _: () = assert!(TLFIELD_NURSERY_TOP_OFS == TLFIELD_NURSERY_FREE_OFS + WORD);
const _: () = assert!(TLFIELD_CURRENT_TRACE_ATTEMPT_OFS == TLFIELD_JF_ROOT_STACK_LIMIT_OFS + WORD);
const _: () = assert!(TLFIELD_EXC_VALUE_OFS == TLFIELD_CURRENT_TRACE_ATTEMPT_OFS + WORD);
const _: () = assert!(TLFIELD_EXC_TYPE_OFS + WORD == THREADLOCAL_WORDS * WORD);
const _: () = assert!(std::mem::size_of::<NurseryPtrs>() == 2 * WORD);

#[repr(C, align(16))]
pub struct ThreadLocals(UnsafeCell<[i64; THREADLOCAL_WORDS]>);

thread_local! {
    pub static THREADLOCALS: ThreadLocals =
        const { ThreadLocals(UnsafeCell::new([0; THREADLOCAL_WORDS])) };
}

/// The address of this thread's C `errno` (`llerrno.py _fetch_addr_errno`).
fn fetch_addr_errno(base: *mut i64) -> *mut i32 {
    #[cfg(any(target_os = "macos", target_os = "ios", target_os = "freebsd"))]
    {
        let _ = base;
        unsafe { libc::__error() }
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let _ = base;
        unsafe { libc::__errno_location() }
    }
    #[cfg(target_os = "windows")]
    {
        unsafe extern "C" {
            fn _errno() -> *mut i32;
        }
        let _ = base;
        unsafe { _errno() }
    }
    #[cfg(target_arch = "wasm32")]
    {
        unsafe { base.byte_add(NO_LIBC_ERRNO_OFS).cast::<i32>() }
    }
}

fn fetch_thread_ident() -> i64 {
    #[cfg(all(unix, not(target_arch = "wasm32")))]
    {
        unsafe { libc::pthread_self() as u64 as i64 }
    }
    #[cfg(windows)]
    {
        unsafe extern "system" {
            fn GetCurrentThreadId() -> u32;
        }
        unsafe { GetCurrentThreadId() as i64 }
    }
    #[cfg(not(any(all(unix, not(target_arch = "wasm32")), windows)))]
    {
        1
    }
}

#[cold]
#[inline(never)]
unsafe fn init_threadlocal_fields(base: *mut i64) {
    // `rthread.py` fills `p_errno` when the thread starts; the container
    // here is created on first use, so fill `p_errno` and `thread_ident`
    // together on that one cold path.
    let p_errno = unsafe { base.byte_add(TLFIELD_P_ERRNO_OFS) };
    if unsafe { *p_errno } == 0 {
        unsafe { *p_errno = fetch_addr_errno(base) as i64 };
    }
    let ident = unsafe { base.byte_add(TLFIELD_THREAD_IDENT_OFS) };
    if unsafe { *ident } == 0 {
        unsafe { *ident = fetch_thread_ident() };
    }
}

/// `llop.threadlocalref_addr` — this thread's container.
#[inline]
pub fn threadlocalref_addr() -> *mut i64 {
    THREADLOCALS.with(|t| {
        let base = t.0.get().cast::<i64>();
        let p_errno = unsafe { base.byte_add(TLFIELD_P_ERRNO_OFS) };
        if unsafe { *p_errno } == 0 {
            unsafe { init_threadlocal_fields(base) };
        }
        base
    })
}

/// Overlay `nursery_free` / `nursery_top` from an already-resolved
/// [`threadlocalref_addr`] base pointer without re-entering TLS.
///
/// # Safety
/// `tl_base` must be the current thread's [`threadlocalref_addr`] pointer.
#[inline(always)]
pub unsafe fn nursery_ptrs_from_tl_base(tl_base: *const i64) -> *mut NurseryPtrs {
    unsafe { tl_base.cast_mut().byte_add(TLFIELD_NURSERY_FREE_OFS).cast() }
}

/// Address of this thread's pending exception (`cpu.pos_exc_value()`).
#[inline]
pub fn pos_exc_value() -> *mut i64 {
    unsafe { threadlocalref_addr().byte_add(TLFIELD_EXC_VALUE_OFS) }
}

/// Address of the `typeptr` of this thread's pending exception
/// (`cpu.pos_exception()`).
#[inline]
pub fn pos_exception() -> *mut i64 {
    unsafe { threadlocalref_addr().byte_add(TLFIELD_EXC_TYPE_OFS) }
}

/// This thread's adjacent `nursery_free` / `nursery_top` words, overlaid as
/// [`NurseryPtrs`].
#[inline]
pub fn threadlocal_nursery_ptrs() -> *mut NurseryPtrs {
    unsafe { nursery_ptrs_from_tl_base(threadlocalref_addr()) }
}

/// [`threadlocal_nursery_ptrs`] when the container is still alive.
///
/// `None` during thread teardown after `THREADLOCALS` has been dropped, so a
/// `Nursery` destructor does not recreate the container just to clear it.
#[inline]
pub fn try_threadlocal_nursery_ptrs() -> Option<*mut NurseryPtrs> {
    THREADLOCALS
        .try_with(|t| unsafe {
            t.0.get()
                .cast::<i64>()
                .byte_add(TLFIELD_NURSERY_FREE_OFS)
                .cast()
        })
        .ok()
}

/// This thread's current `TraceAttempt`, as an erased `*mut TraceAttempt<S>`.
///
/// Upstream's MetaInterp is a local on this thread's stack; this word is the
/// handle to it. Reads the word only; `threadlocalref_addr` also fills
/// `p_errno` / `thread_ident` and is the compiled-code path.
#[inline(always)]
pub fn current_trace_attempt() -> usize {
    THREADLOCALS.with(|t| unsafe {
        *t.0.get()
            .cast::<i64>()
            .byte_add(TLFIELD_CURRENT_TRACE_ATTEMPT_OFS)
            .cast::<usize>()
    })
}

/// Store this thread's current `TraceAttempt` word.
#[inline]
pub fn set_current_trace_attempt(ptr: usize) {
    unsafe {
        *threadlocalref_addr()
            .byte_add(TLFIELD_CURRENT_TRACE_ATTEMPT_OFS)
            .cast::<usize>() = ptr;
    }
}

/// Address of this thread's current `TraceAttempt` word. It stays valid until
/// the thread's container is torn down, which first releases the chain the
/// word heads.
#[inline]
pub fn current_trace_attempt_addr() -> *mut usize {
    unsafe {
        threadlocalref_addr()
            .byte_add(TLFIELD_CURRENT_TRACE_ATTEMPT_OFS)
            .cast::<usize>()
    }
}

/// Clear the attempt word without recreating the container during teardown.
#[inline]
pub fn clear_current_trace_attempt() {
    let _ = THREADLOCALS.try_with(|t| unsafe {
        *t.0.get()
            .cast::<i64>()
            .byte_add(TLFIELD_CURRENT_TRACE_ATTEMPT_OFS)
            .cast::<usize>() = 0;
    });
}

/// [`current_trace_attempt`] when the container is still alive.
#[inline]
pub fn try_current_trace_attempt() -> Option<usize> {
    THREADLOCALS
        .try_with(|t| unsafe {
            *t.0.get()
                .cast::<i64>()
                .byte_add(TLFIELD_CURRENT_TRACE_ATTEMPT_OFS)
                .cast::<usize>()
        })
        .ok()
}

/// First word of a live `TraceAttempt`: `unsafe fn(*mut u8)` that drops this
/// thread's attempt chain and clears the word. Takes the GIL if initialized
/// and not held, so live-list unlink is safe from `gc_thread_die`. A cleared
/// word is a no-op and does not take the GIL, so the second `gc_thread_die`
/// from `RuntimeThread` TLS drop is safe. `GilGuard::acquire` runs
/// `gc_thread_run` / `note_cursor_owner`, which cannot mint or read
/// `CURSOR_OWNER_EXIT` during thread teardown. When the GIL is needed but
/// that TLS is already gone, the chain is left allocated: unlinking it
/// without the GIL would race another thread's live-list update.
pub(crate) fn invoke_current_trace_attempt_release() {
    let Some(ptr) = try_current_trace_attempt() else {
        return;
    };
    if ptr == 0 {
        return;
    }
    let need_gil = crate::rgil::gil_is_initialized() && !crate::rgil::am_i_holding_the_gil();
    if need_gil && CURSOR_OWNER_EXIT.try_with(|_| {}).is_err() {
        return;
    }
    let _gil = need_gil.then(crate::rgil::GilGuard::acquire);
    let Some(ptr) = try_current_trace_attempt() else {
        return;
    };
    if ptr == 0 {
        return;
    }
    let release = unsafe { *(ptr as *const unsafe fn(*mut u8)) };
    unsafe { release(ptr as *mut u8) };
    clear_current_trace_attempt();
}

/// `rthread.py` `gc_thread_die` for the nursery cursor. Registered by
/// [`note_cursor_owner`] when this thread first claims the cursor; its
/// destructor runs at thread exit and hands a cursor this thread still owns
/// back to the GC-owned fallback pair. `THREADLOCALS` itself has no
/// destructor, so its words stay readable for the whole teardown.
struct CursorOwnerExit;

impl Drop for CursorOwnerExit {
    fn drop(&mut self) {
        if let Some(pair) = try_threadlocal_nursery_ptrs() {
            crate::gc_sync::release_nursery_cursor_owned_by(pair);
        }
    }
}

thread_local! {
    static CURSOR_OWNER_EXIT: CursorOwnerExit = const { CursorOwnerExit };
}

/// Register this thread's [`CursorOwnerExit`] hook. Called when the thread
/// takes the live cursor.
#[inline]
pub(crate) fn note_cursor_owner() {
    CURSOR_OWNER_EXIT.with(|_| {});
}

/// `rthread.py` `gc_thread_run` / `shadowstack.py thread_run`.
///
/// With the GIL on: if this thread is already the cursor owner, one compare
/// and return. Otherwise copy the live `(free, top)` pair into this thread's
/// words, zero the previous owner, repoint the nursery, and republish the
/// bump addresses.
///
/// With the GIL off the arena cursor stays on the GC-owned fallback pair
/// and this is a no-op: each thread's pair is a chunk, empty until the
/// allocation slow path carves one.
#[inline]
pub fn gc_thread_run() {
    crate::gc_sync::claim_nursery_cursor_for_current_thread();
}

/// Exact `[low, high)` address range of the calling OS thread's native stack,
/// cached in TLS (thread-specific OS state).
///
/// Used by `majit-metainterp`'s `OptContext::ref_addr_is_stack_resident` so a
/// worker thread whose `mmap`-allocated stack sits adjacent to a GC arena does
/// not misclassify heap `GcRef`s as stack-resident.
#[cfg(not(target_arch = "wasm32"))]
#[inline]
pub fn current_thread_stack_bounds() -> Option<(usize, usize)> {
    // Thread-specific OS stack range: each thread has its own stack bounds.
    thread_local! {
        static STACK_BOUNDS: Option<(usize, usize)> = query_current_thread_stack_bounds();
    }
    STACK_BOUNDS.with(|bounds| *bounds)
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn query_current_thread_stack_bounds() -> Option<(usize, usize)> {
    let probe = 0usize;
    let probe_addr = std::ptr::addr_of!(probe) as usize;
    unsafe {
        let mut attr: libc::pthread_attr_t = std::mem::zeroed();
        if libc::pthread_getattr_np(libc::pthread_self(), &mut attr) != 0 {
            return None;
        }
        let mut base = std::ptr::null_mut();
        let mut size = 0usize;
        let rc = libc::pthread_attr_getstack(&attr, &mut base, &mut size);
        libc::pthread_attr_destroy(&mut attr);
        if rc != 0 || size == 0 {
            return None;
        }
        let low = base as usize;
        let high = low.checked_add(size)?;
        (low..high).contains(&probe_addr).then_some((low, high))
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn query_current_thread_stack_bounds() -> Option<(usize, usize)> {
    let probe = 0usize;
    let probe_addr = std::ptr::addr_of!(probe) as usize;
    unsafe {
        let self_tid = libc::pthread_self();
        let high = libc::pthread_get_stackaddr_np(self_tid) as usize;
        let size = libc::pthread_get_stacksize_np(self_tid);
        if high == 0 || size == 0 {
            return None;
        }
        let low = high.checked_sub(size)?;
        (low..high).contains(&probe_addr).then_some((low, high))
    }
}

#[cfg(target_os = "windows")]
fn query_current_thread_stack_bounds() -> Option<(usize, usize)> {
    unsafe extern "system" {
        fn GetCurrentThreadStackLimits(low_limit: *mut usize, high_limit: *mut usize);
    }
    let probe = 0usize;
    let probe_addr = std::ptr::addr_of!(probe) as usize;
    let mut low = 0usize;
    let mut high = 0usize;
    unsafe { GetCurrentThreadStackLimits(&mut low, &mut high) };
    (low < high && (low..high).contains(&probe_addr)).then_some((low, high))
}

#[cfg(not(any(
    target_arch = "wasm32",
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    target_os = "ios",
    target_os = "windows"
)))]
fn query_current_thread_stack_bounds() -> Option<(usize, usize)> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nursery_fields_are_adjacent_words() {
        assert_eq!(TLFIELD_NURSERY_TOP_OFS, TLFIELD_NURSERY_FREE_OFS + WORD);
        let ptrs = threadlocal_nursery_ptrs();
        assert_eq!(ptrs as usize, unsafe {
            threadlocalref_addr().byte_add(TLFIELD_NURSERY_FREE_OFS) as usize
        });
        assert_eq!(
            unsafe { std::ptr::addr_of!((*ptrs).top) as usize },
            unsafe { threadlocalref_addr().byte_add(TLFIELD_NURSERY_TOP_OFS) as usize }
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn current_thread_stack_bounds_covers_stack_and_excludes_heap() {
        let check = || {
            let (low, high) = current_thread_stack_bounds()
                .expect("native target reports current thread stack bounds");
            let local = 0usize;
            let local_addr = std::ptr::addr_of!(local) as usize;
            let heap = Box::new(42usize);
            let heap_addr = (&*heap as *const usize) as usize;
            assert!((low..high).contains(&local_addr));
            assert!(!(low..high).contains(&heap_addr));
        };
        check();
        std::thread::spawn(check).join().expect("worker thread");
    }
}
