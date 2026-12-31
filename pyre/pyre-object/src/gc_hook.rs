//! Process-global GC allocation hook for host-side Python object allocators.
//!
//! `pyre-object` sits below `majit-gc` in the dependency graph and must
//! not depend on it for the GC itself. Host-side allocators (`w_int_new`,
//! `w_float_new`, …) that want to route through the real GC instead of
//! `Box::into_raw` go through the callback registered here. `pyre-jit::eval`
//! installs the concrete trampoline on `JitDriver` init so the callback
//! reaches the backend-owned GC allocator via `majit_gc` hooks.
//!
//! The GC is a process-global singleton (`gc_sync`), so these hooks are
//! process-global fn-pointer cells ([`majit_gc::hook_cell::FnPtrCell`] via
//! [`majit_gc::global_hook`]) rather than per-thread: one install publishes
//! the same pointer to every thread, and a collector running on an arbitrary
//! thread must see it even if that thread never ran the install path.
//!
//! Callers use [`try_gc_alloc`], whose two non-pointer answers mean
//! different things: `None` is *no GC owns the heap*, `Some(null)` is *a GC
//! owns the heap and this allocation failed*. Only the first licenses the
//! `Box::into_raw` path. [`GcAllocOutcome`] names the two so a call site
//! cannot collapse them: substituting a raw object for a failed managed one
//! puts a headerless payload into the traced graph, where an owner field
//! registered as a gc-pointer offset forwards it as though it had a header.
//!
//! Dropping the `Box::into_raw` fallback at a call site is therefore a
//! question of whether that site can still run before `init_gc_subsystem`,
//! not of how reliable the hook has proven under a bench suite: the state
//! that matters is `Some(null)`, which a green benchmark never exercises.
//!
//! Layering: this module defines the function-pointer slots only. Wire-up
//! lives in `pyre-jit`.

use crate::PyObjectRef;

pub use majit_gc::{GCREF, GCREFOpaque};

/// Per-`#[pyre_class]`-type registry of inline `PyObjectRef` field offsets
/// (the descriptor's `gc_ptr_offsets`), keyed by the type's static `PyType`
/// pointer cast to `usize`.
///
/// Populated once at single-threaded JIT-driver init (`register_pyre_class`
/// in `pyre-jit/src/eval.rs`).  Read during GC marking by the interpreter's
/// generic immortal-root walker to force-forward the managed children of a
/// `malloc_typed`-immortal object the marker skips.  The stored slice is the
/// descriptor's `&'static [usize]`, so a lookup copies a fat pointer with no
/// allocation.
static PYRE_CLASS_GC_OFFSETS: std::sync::LazyLock<
    parking_lot::RwLock<std::collections::HashMap<usize, &'static [usize]>>,
> = std::sync::LazyLock::new(|| parking_lot::RwLock::new(std::collections::HashMap::new()));

/// Register a type's inline `gc_ptr_offsets` under its `PyType` pointer.
/// Called only at single-threaded init, which is the sole writer.
pub fn register_pyre_class_offsets(pytype_ptr: usize, offsets: &'static [usize]) {
    PYRE_CLASS_GC_OFFSETS.write().insert(pytype_ptr, offsets);
}

/// Look up the registered inline `PyObjectRef` field offsets for `ob_type`.
/// Returns `None` for a null `ob_type` or an unregistered type.  Takes a
/// process-global read lock — cheap and alloc-free, safe while the collector
/// is marking.
///
/// The hash map is not the `AddressDict`/`AddressMap` an upstream reader might
/// expect to see here.  Those are the collector's own address-to-address
/// tables, sized against the heap and rebuilt per collection; this is a
/// type-pointer-to-static-slice registry with one entry per `#[pyre_class]`
/// type, written only at init.  The two have neither the same population nor
/// the same lifetime, so upstream's structure is not the comparison.
///
/// What does carry weight is the single-writer claim above, and it is a
/// comment rather than an invariant the code enforces: every writer runs
/// inside `pyre-jit`'s single-threaded driver init, so no marking thread can
/// find the lock held.  A registration added later from a live interpreter —
/// a dynamically created class, say — would break that, and the symptom would
/// be a collector thread blocked on a mutator that is itself waiting for the
/// collection.  Keep new `register_pyre_class_offsets` calls in init.
///
/// # Safety
/// `ob_type` must be null or point to a valid, `'static` `PyType`.
pub unsafe fn offsets_for_pytype(
    ob_type: *const crate::pyobject::PyType,
) -> Option<&'static [usize]> {
    if ob_type.is_null() {
        return None;
    }
    PYRE_CLASS_GC_OFFSETS
        .read()
        .get(&(ob_type as usize))
        .copied()
}

/// Signature of the host-side GC allocation callback.
///
/// `type_id` is the backend-registered GC type id (same id used by
/// JIT-compiled `NewWithVtable`). `payload_size` is the number of
/// payload bytes requested. The callback returns an uninitialised
/// pointer to managed memory of exactly that size, ready for raw
/// field writes. On allocation failure the callback returns
/// `std::ptr::null_mut()`.
pub type GcAllocHookFn = fn(type_id: u32, payload_size: usize) -> GCREF;

majit_gc::global_hook!(static GC_ALLOC_HOOK: GcAllocHookFn);
majit_gc::global_hook!(static GC_ALLOC_STABLE_HOOK: GcAllocHookFn);

/// Host identity of the process-global nursery alloc hook cell.
/// A translated `HOOK.get()` is a field load through this pointer, not a
/// nullary Call on the static's path.
pub fn gc_alloc_hook_static_addr() -> *const () {
    &GC_ALLOC_HOOK as *const _ as *const ()
}

/// Host identity of the process-global old-gen alloc hook cell.
pub fn gc_alloc_stable_hook_static_addr() -> *const () {
    &GC_ALLOC_STABLE_HOOK as *const _ as *const ()
}

/// Placement-reporting companion of [`GcAllocHookFn`] for no-collect
/// allocations that may spill from the nursery to old-gen.
pub type GcAllocWithPlacementHookFn =
    unsafe fn(type_id: u32, payload_size: usize, needs_write_barrier: *mut bool) -> GCREF;

majit_gc::global_hook!(
    static GC_ALLOC_WITH_PLACEMENT_HOOK: GcAllocWithPlacementHookFn
);

/// Armed only when `pyre-jit` installed the standard `majit_gc` nursery
/// trampolines (`register_gc_alloc*_hook_direct`). Custom or test hooks via
/// `register_gc_alloc*_hook` / `clear_gc_alloc*_hook` clear these so the hook
/// callback runs unconditionally.
static GC_ALLOC_DIRECT_BUMP: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
static GC_ALLOC_WITH_PLACEMENT_DIRECT_BUMP: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
static GC_ALLOC_COLLECTING_DIRECT_BUMP: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Install the allocation callback. Overwrites any previously-installed hook
/// and disarms the inline `majit_gc` bump fast path so custom hooks run.
pub fn register_gc_alloc_hook(hook: GcAllocHookFn) {
    GC_ALLOC_DIRECT_BUMP.store(false, std::sync::atomic::Ordering::Release);
    GC_ALLOC_HOOK.set(Some(hook));
}

/// Install the standard `majit_gc` allocation callback with the inline
/// nursery bump (`majit_gc::try_alloc_nursery_fast_inline`) enabled ahead of
/// the indirect trampoline.
pub fn register_gc_alloc_hook_direct(hook: GcAllocHookFn) {
    GC_ALLOC_HOOK.set(Some(hook));
    GC_ALLOC_DIRECT_BUMP.store(true, std::sync::atomic::Ordering::Release);
}

/// Test-only owner gate. Compiled for `pyre-object`'s own unit tests
/// (`cfg(test)`) and for dependents that opt into the `test-hooks` feature.
/// A normal or release build does not contain the lock, the owner atomic, or
/// the alloc-path checks.
#[cfg(any(test, feature = "test-hooks"))]
mod hook_test_owner {
    /// Serializes tests that publish the process-global alloc hooks, the
    /// lowlevel string type id, or the GC singleton.
    static HOOK_TEST_LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
    static HOOK_TEST_OWNER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    /// Guards taken so far. Bumped after the owner is published and before the
    /// guarded test installs anything.
    static HOOK_TEST_GUARDS_TAKEN: std::sync::atomic::AtomicU64 =
        std::sync::atomic::AtomicU64::new(0);

    thread_local! {
        static HOOK_TEST_THREAD_TAG: u8 = const { 0 };
    }

    fn hook_test_thread_tag() -> u64 {
        HOOK_TEST_THREAD_TAG.with(|tag| tag as *const u8 as u64)
    }

    /// Hooks installed under [`super::hook_test_guard`] are visible only to
    /// that thread. Other threads take the unregistered answer.
    pub(crate) fn hook_test_effects_visible() -> bool {
        let owner = HOOK_TEST_OWNER.load(std::sync::atomic::Ordering::Acquire);
        owner == 0 || owner == hook_test_thread_tag()
    }

    /// Read an allocation hook under the owner gate. A guard taken between the
    /// gate and the read could have installed the hook, so the read counts
    /// only when no guard was taken in the meantime.
    pub(crate) fn visible_alloc_hook<F: Copy>(
        cell: &majit_gc::hook_cell::FnPtrCell<F>,
    ) -> Option<F> {
        loop {
            let taken = HOOK_TEST_GUARDS_TAKEN.load(std::sync::atomic::Ordering::Acquire);
            if !hook_test_effects_visible() {
                return None;
            }
            let hook = cell.get();
            if HOOK_TEST_GUARDS_TAKEN.load(std::sync::atomic::Ordering::Acquire) == taken {
                return hook;
            }
        }
    }

    pub struct HookTestGuard {
        _lock: parking_lot::MutexGuard<'static, ()>,
    }

    /// Take [`HOOK_TEST_LOCK`] and hide hook effects from every other thread
    /// until the guard drops. Drop clears the nursery and stable alloc hooks
    /// and the process-global MemoryError raise / `rpyexc_occurred` hooks
    /// so a panic cannot leave them installed.
    ///
    /// A test thread keeps the GIL from its first runtime entry until it
    /// exits, and tests take this lock both before and after that entry. A
    /// contended wait therefore releases the GIL (`before_external_block`),
    /// as every blocking wait does, so the owner can take the GIL it is
    /// waiting for.
    pub fn hook_test_guard() -> HookTestGuard {
        let lock = HOOK_TEST_LOCK.try_lock().unwrap_or_else(|| {
            let _blocked = majit_gc::gc_sync::before_external_block();
            HOOK_TEST_LOCK.lock()
        });
        HOOK_TEST_OWNER.store(hook_test_thread_tag(), std::sync::atomic::Ordering::Release);
        HOOK_TEST_GUARDS_TAKEN.fetch_add(1, std::sync::atomic::Ordering::Release);
        HookTestGuard { _lock: lock }
    }

    impl Drop for HookTestGuard {
        fn drop(&mut self) {
            super::clear_gc_alloc_hook();
            super::clear_gc_alloc_stable_hook();
            majit_gc::set_active_exception_occurred(None);
            majit_gc::set_active_raise_memory_error(None);
            HOOK_TEST_OWNER.store(0, std::sync::atomic::Ordering::Release);
        }
    }
}

#[cfg(any(test, feature = "test-hooks"))]
pub(crate) use hook_test_owner::hook_test_effects_visible;
#[cfg(any(test, feature = "test-hooks"))]
pub use hook_test_owner::{HookTestGuard, hook_test_guard};

/// Read an allocation hook cell. A build with the test owner gate reads it
/// through `hook_test_owner::visible_alloc_hook`; any other build is the bare
/// [`FnPtrCell::get`](majit_gc::hook_cell::FnPtrCell::get).
#[cfg(any(test, feature = "test-hooks"))]
macro_rules! read_alloc_hook {
    ($cell:ident) => {
        hook_test_owner::visible_alloc_hook(&$cell)
    };
}
#[cfg(not(any(test, feature = "test-hooks")))]
macro_rules! read_alloc_hook {
    ($cell:ident) => {
        $cell.get()
    };
}

/// Remove the callback. Subsequent [`try_gc_alloc`] returns `None` until a
/// new hook is registered.
pub fn clear_gc_alloc_hook() {
    GC_ALLOC_DIRECT_BUMP.store(false, std::sync::atomic::Ordering::Release);
    GC_ALLOC_HOOK.set(None);
}

/// Debug-only: a managed allocation is only legal while this thread may
/// run as a mutator, once the GIL exists. A bare object build with no
/// hook installed never reaches this.
#[inline]
fn assert_gil_held_for_alloc() {
    debug_assert!(
        !majit_gc::rgil::gil_is_initialized() || majit_gc::rgil::mutator_may_run(),
        "pyre object allocated without the GIL: enter the runtime first (ensure_runtime_thread)"
    );
}

/// Attempt a GC allocation via the installed hook. Returns `None`
/// when no hook is installed, or `Some(null)` when the hook itself
/// returned null.
// `dont_look_inside`: host hook dispatch (a process-global
// atomic fn-pointer cell) stays opaque to the JIT — the
// `try_gc_alloc_nursery_raw` twin; calls residualize via the
// registered fnaddr (`rlib/jit.py`).
#[inline]
#[majit_macros::dont_look_inside]
#[majit_macros::no_random_effects_on_gcobjs]
pub fn try_gc_alloc(type_id: u32, payload_size: usize) -> Option<GCREF> {
    #[cfg(any(test, feature = "test-hooks"))]
    if !hook_test_effects_visible() {
        return None;
    }
    if GC_ALLOC_DIRECT_BUMP.load(std::sync::atomic::Ordering::Acquire) {
        assert_gil_held_for_alloc();
        if let Some(obj) = majit_gc::try_alloc_nursery_fast_inline(type_id, payload_size) {
            return Some(obj.0 as GCREF);
        }
    }
    let f = read_alloc_hook!(GC_ALLOC_HOOK)?;
    assert_gil_held_for_alloc();
    Some(f(type_id, payload_size))
}

/// Allocate a translator-lowered STRUCT by `BhSizeSpec.type_id` cache_key.
///
/// `GcCache::resolve_struct_layout` yields the dense collector tid and
/// payload size; [`try_gc_alloc`] is the same entry `bh_new` uses.
/// After that malloc succeeds, [`zero_allocated_payload`] clears the
/// block — `framework.py` `gct_zero_gc_pointers_inside` /
/// `minimark.py` `malloc_fixedsize_clear` — the same as
/// [`try_gc_alloc_nursery_raw`] / [`try_gc_alloc_collecting_raw`].
/// MiniMark nursery is not zero-filled; a `@dont_look_inside` residual
/// that returns an uncleared payload leaves stale GCREF words for the
/// next collecting call to trace.
#[majit_macros::dont_look_inside]
pub fn rtyped_alloc(cache_key: u64) -> GCREF {
    let (tid, size) = {
        let cache = majit_ir::descr::gc_cache().lock();
        cache.resolve_struct_layout(cache_key).unwrap_or_else(|| {
            panic!("rtyped_alloc: SizeDescr not published for cache_key={cache_key:#x}")
        })
    };
    let obj = try_gc_alloc(tid, size)
        .filter(|ptr| !ptr.is_null())
        .unwrap_or_else(|| {
            panic!("rtyped_alloc: try_gc_alloc failed for cache_key={cache_key:#x}")
        });
    zero_allocated_payload(obj, size)
}

/// Copy `descr_size` bytes of a named native field into a rtyped GC shell.
///
/// `src` is `addr_of!(value.field)`; `native_size` is `size_of_val` of that
/// field and must equal the FieldDescr `field_size`. Offsets come from
/// FieldDescrs. Used for integer/float slots whose native type is not a
/// primitive (`AtomicUsize`, a word-sized RAII token) and for GCREF slots
/// whose native type is not `PyObjectRef` (`Option<PyError>` niche).
#[inline(always)]
#[majit_macros::dont_look_inside]
pub unsafe fn rtyped_store_bits(
    dst: *mut u8,
    offset: usize,
    src: *const u8,
    native_size: usize,
    descr_size: usize,
) {
    assert_eq!(
        native_size, descr_size,
        "rtyped_store_bits: native field size {native_size} != FieldDescr field_size {descr_size}"
    );
    unsafe {
        core::ptr::copy_nonoverlapping(src, dst.add(offset), descr_size);
    }
}

/// Inverse of [`rtyped_store_bits`]: copy `descr_size` bytes from a rtyped
/// GC shell field into a native field.
///
/// `dst` is `addr_of_mut!(value.field)`; sizes must match the FieldDescr.
#[inline(always)]
#[majit_macros::dont_look_inside]
pub unsafe fn rtyped_load_bits(
    src: *const u8,
    offset: usize,
    dst: *mut u8,
    native_size: usize,
    descr_size: usize,
) {
    assert_eq!(
        native_size, descr_size,
        "rtyped_load_bits: native field size {native_size} != FieldDescr field_size {descr_size}"
    );
    unsafe {
        core::ptr::copy_nonoverlapping(src.add(offset), dst, descr_size);
    }
}

/// Rebuild a fieldless Copy enum from the Int discriminant the codewriter
/// lowered (`getkind` `'i'`). Writes the native-endian bytes of `disc` into
/// `T`. `Copy` is the compile-time stand-in for no Drop / no owned payload.
#[inline(always)]
#[majit_macros::dont_look_inside]
pub unsafe fn rtyped_enum_from_int<T: Copy>(disc: i64) -> T {
    debug_assert!(core::mem::size_of::<T>() <= core::mem::size_of::<i64>());
    let mut value = core::mem::MaybeUninit::<T>::zeroed();
    let n = core::mem::size_of::<T>().min(core::mem::size_of::<i64>());
    unsafe {
        core::ptr::copy_nonoverlapping(
            disc.to_ne_bytes().as_ptr(),
            value.as_mut_ptr() as *mut u8,
            n,
        );
        value.assume_init()
    }
}

/// Rebuild a native value by filling its fields from a rtyped shell.
/// RecordRepr shells do not run native Drop; the adapter moves the
/// result into the callee (`gc_alloc_storage_box`).
#[inline(always)]
#[majit_macros::dont_look_inside]
pub unsafe fn rtyped_rebuild<T>(fill: impl FnOnce(*mut T)) -> T {
    let mut value = core::mem::MaybeUninit::<T>::uninit();
    fill(value.as_mut_ptr());
    unsafe { value.assume_init() }
}

/// Rebuild a Copy native value by filling its fields from a rtyped shell.
/// `Copy` refuses Drop / owned-heap records at adapter compile time.
#[inline(always)]
#[majit_macros::dont_look_inside]
pub unsafe fn rtyped_rebuild_copy<T: Copy>(fill: impl FnOnce(*mut T)) -> T {
    unsafe { rtyped_rebuild(fill) }
}

// The `NoRoute` / `Failed` split is the allocator's contract, not this hook
// layer's, so it lives with the allocator (`majit_gc`). The hooks here answer
// in `Option<GCREF>` and classify with `GcAllocOutcome::from_hook`.
pub use majit_gc::{GcAllocOutcome, gc_alloc_failed, gc_alloc_failed_pending};

pub fn register_gc_alloc_with_placement_hook(hook: GcAllocWithPlacementHookFn) {
    GC_ALLOC_WITH_PLACEMENT_DIRECT_BUMP.store(false, std::sync::atomic::Ordering::Release);
    GC_ALLOC_WITH_PLACEMENT_HOOK.set(Some(hook));
}

pub fn register_gc_alloc_with_placement_hook_direct(hook: GcAllocWithPlacementHookFn) {
    GC_ALLOC_WITH_PLACEMENT_HOOK.set(Some(hook));
    GC_ALLOC_WITH_PLACEMENT_DIRECT_BUMP.store(true, std::sync::atomic::Ordering::Release);
}

pub fn clear_gc_alloc_with_placement_hook() {
    GC_ALLOC_WITH_PLACEMENT_DIRECT_BUMP.store(false, std::sync::atomic::Ordering::Release);
    GC_ALLOC_WITH_PLACEMENT_HOOK.set(None);
}

/// Attempt a no-collect allocation and report whether a fresh GC-reference
/// field needs a creation barrier. Backends without placement reporting fall
/// back to the ordinary allocation hook and conservatively keep the barrier.
#[inline]
#[majit_macros::no_random_effects_on_gcobjs]
pub fn try_gc_alloc_with_placement(
    type_id: u32,
    payload_size: usize,
    needs_write_barrier: &mut bool,
) -> Option<GCREF> {
    #[cfg(any(test, feature = "test-hooks"))]
    if !hook_test_effects_visible() {
        return None;
    }
    if GC_ALLOC_WITH_PLACEMENT_DIRECT_BUMP.load(std::sync::atomic::Ordering::Acquire) {
        assert_gil_held_for_alloc();
        if let Some(obj) = majit_gc::try_alloc_nursery_fast_inline(type_id, payload_size) {
            *needs_write_barrier = obj.is_null();
            return Some(obj.0 as GCREF);
        }
    }
    if let Some(f) = read_alloc_hook!(GC_ALLOC_WITH_PLACEMENT_HOOK) {
        assert_gil_held_for_alloc();
        return Some(unsafe { f(type_id, payload_size, needs_write_barrier as *mut bool) });
    }
    *needs_write_barrier = true;
    try_gc_alloc(type_id, payload_size)
}

/// Install the stable (old-gen) allocation callback for this thread.
///
/// Used by host-side allocators (`w_int_new`, `w_float_new`, …)
/// whose callers hold the returned pointer on the Rust stack across
/// subsequent allocations without registering it as a GC root
/// The backend routes this to an old-gen allocator
/// whose returned pointer is stable across minor and major
/// collections (MiniMark mark-sweep does not move old-gen objects).
pub fn register_gc_alloc_stable_hook(hook: GcAllocHookFn) {
    GC_ALLOC_STABLE_HOOK.set(Some(hook));
}

/// Remove the stable-allocation callback.
pub fn clear_gc_alloc_stable_hook() {
    GC_ALLOC_STABLE_HOOK.set(None);
}

/// Attempt a stable-address GC allocation via the installed hook.
/// See [`register_gc_alloc_stable_hook`] for semantics. Returns
/// `None` when no hook is installed.
// `dont_look_inside`: host hook dispatch (a process-global
// atomic fn-pointer cell) stays opaque to the JIT — the
// `try_gc_alloc_stable_raw` twin; calls residualize via the
// registered fnaddr (`rlib/jit.py`).
#[inline]
#[majit_macros::dont_look_inside]
pub fn try_gc_alloc_stable(type_id: u32, payload_size: usize) -> Option<GCREF> {
    #[cfg(any(test, feature = "test-hooks"))]
    if !hook_test_effects_visible() {
        return None;
    }
    let f = read_alloc_hook!(GC_ALLOC_STABLE_HOOK)?;
    assert_gil_held_for_alloc();
    Some(f(type_id, payload_size))
}

/// Clear the payload of a block a residual allocator hands out.
///
/// `framework.py` `gct_fv_gc_malloc` follows the malloc with
/// `gct_zero_gc_pointers_inside` in the same graph, so a `@dont_look_inside`
/// allocator never returns a block whose GC fields hold stale nursery words.
/// A trace sees the allocator as one residual call and the caller's own field
/// stores as later operations; the tracer can collect between them (a guard's
/// resume data is GC-allocated), and that collection must trace a null payload.
#[inline]
fn zero_allocated_payload(obj: GCREF, payload_size: usize) -> GCREF {
    if !obj.is_null() {
        // SAFETY: `obj` is a fresh block of at least `payload_size` bytes.
        unsafe { core::ptr::write_bytes(obj as *mut u8, 0, payload_size) };
    }
    obj
}

/// [`try_gc_alloc_stable`] narrowed to the one answer its callers can act on.
///
/// `null` is [`GcAllocOutcome::NoRoute`] or [`Failed`](GcAllocOutcome::Failed)
/// after `_ll_malloc_fixedsize` stored MemoryError. NoRoute is the host
/// `malloc_raw` licence; Failed is not — [`gc_alloc_failed_pending`] tells
/// them apart.
///
/// Residualising this primitive (`@dont_look_inside`, `rlib/jit.py`) keeps the
/// process-global hook dispatch out of the trace — a `GCREF` return has no
/// discriminant to erase, unlike the `Option<GCREF>` accessor.
#[majit_macros::dont_look_inside]
pub fn try_gc_alloc_stable_raw(type_id: u32, payload_size: usize) -> GCREF {
    #[cfg(any(test, feature = "test-hooks"))]
    if !hook_test_effects_visible() {
        return core::ptr::null_mut();
    }
    if read_alloc_hook!(GC_ALLOC_STABLE_HOOK).is_some() {
        assert_gil_held_for_alloc();
    }
    let obj = GcAllocOutcome::from_hook(try_gc_alloc_stable(type_id, payload_size))
        .allocated_or_raise()
        .unwrap_or(core::ptr::null_mut());
    zero_allocated_payload(obj, payload_size)
}

majit_gc::global_hook!(static GC_ALLOC_YOUNG_NONMOVING_HOOK: GcAllocHookFn);

/// Install the young non-moving allocation callback
/// (`external_malloc(..., alloc_young=True)`).
pub fn register_gc_alloc_young_nonmoving_hook(hook: GcAllocHookFn) {
    GC_ALLOC_YOUNG_NONMOVING_HOOK.set(Some(hook));
}

/// Remove the young non-moving allocation callback.
pub fn clear_gc_alloc_young_nonmoving_hook() {
    GC_ALLOC_YOUNG_NONMOVING_HOOK.set(None);
}

/// [`try_gc_alloc_stable_raw`]'s young twin: the address is as stable, but
/// the block is born young, so the next minor collection frees it unless a
/// root or a traced edge reaches it, and a young pointer stored into it
/// needs no barrier. The caller owes the block a root for as long as it
/// holds only the raw address — the old-generation twin would have
/// survived to the next major instead.
///
/// Unlike the stable twin this one *collects*: `external_malloc` runs
/// `minor_collection_with_major_progress` when `threshold_reached` holds,
/// and the hook keeps that. So every word the caller will store into the
/// block has to be a root across the call and read back afterwards; a
/// caller that builds the payload first takes
/// [`try_gc_alloc_young_nonmoving_no_collect_raw`].
/// Frames themselves do not move, which is why a live `&mut PyFrame`
/// across this allocation stays valid.
///
/// With no young hook installed this answers exactly as the stable twin.
///
/// Declared llop is `malloc` (`lloperation.py malloc`, flavor `'gc'`).
/// `jtransform.py rewrite_op_malloc` turns that into `new_with_vtable`;
/// it refuses a leftover `nonmovable` flag, so the fused op is a nursery
/// `NewWithVtable`. `framework.py gct_fv_gc_malloc` is the GC-transformer
/// lowering of the same llop. The native body is the nonmovable young
/// allocator (`external_malloc(..., alloc_young=True)`); the JIT does not
/// see that adaptation. The translator keys on the marker, not the path.
#[majit_macros::dont_look_inside]
#[majit_macros::jit_llop("malloc")]
pub fn try_gc_alloc_young_nonmoving_raw(type_id: u32, payload_size: usize) -> GCREF {
    #[cfg(any(test, feature = "test-hooks"))]
    if !hook_test_effects_visible() {
        return core::ptr::null_mut();
    }
    let Some(hook) = read_alloc_hook!(GC_ALLOC_YOUNG_NONMOVING_HOOK) else {
        return try_gc_alloc_stable_raw(type_id, payload_size);
    };
    assert_gil_held_for_alloc();
    GcAllocOutcome::from_hook(Some(hook(type_id, payload_size)))
        .allocated_or_raise()
        .unwrap_or(core::ptr::null_mut())
}

majit_gc::global_hook!(static GC_ALLOC_YOUNG_NONMOVING_NO_COLLECT_HOOK: GcAllocHookFn);

/// Install the non-collecting young non-moving allocation callback
/// ([`try_gc_alloc_young_nonmoving_no_collect_raw`]).
pub fn register_gc_alloc_young_nonmoving_no_collect_hook(hook: GcAllocHookFn) {
    GC_ALLOC_YOUNG_NONMOVING_NO_COLLECT_HOOK.set(Some(hook));
}

/// Remove the non-collecting young non-moving allocation callback.
pub fn clear_gc_alloc_young_nonmoving_no_collect_hook() {
    GC_ALLOC_YOUNG_NONMOVING_NO_COLLECT_HOOK.set(None);
}

/// [`try_gc_alloc_young_nonmoving_raw`] on [`try_gc_alloc_nursery_raw`]'s
/// collection contract: the birth is young and non-moving, and nothing
/// collects inside it, so a caller may read its field values before the
/// call and store them after without rooting them across it — the
/// `malloc_fixedsize` every `#[pyre_class]` constructor and `ll_newdict`
/// take. `malloc_fixedsize` does not ask `threshold_reached`; overflow
/// is `collect_and_reserve`. This entry does not arm `EB_GC`.
///
/// With no such hook installed this answers exactly as the stable twin.
///
/// Same declared llop as [`try_gc_alloc_young_nonmoving_raw`]:
/// `lloperation.py malloc` / `jtransform.py rewrite_op_malloc` /
/// `framework.py gct_fv_gc_malloc`. The two helpers differ only in
/// whether they collect; the native body of both is the nonmovable young
/// allocator.
#[majit_macros::dont_look_inside]
#[majit_macros::jit_llop("malloc")]
pub fn try_gc_alloc_young_nonmoving_no_collect_raw(type_id: u32, payload_size: usize) -> GCREF {
    #[cfg(any(test, feature = "test-hooks"))]
    if !hook_test_effects_visible() {
        return core::ptr::null_mut();
    }
    let Some(hook) = read_alloc_hook!(GC_ALLOC_YOUNG_NONMOVING_NO_COLLECT_HOOK) else {
        return try_gc_alloc_stable_raw(type_id, payload_size);
    };
    assert_gil_held_for_alloc();
    GcAllocOutcome::from_hook(Some(hook(type_id, payload_size)))
        .allocated_or_raise()
        .unwrap_or(core::ptr::null_mut())
}

/// Outcome-returning twin of [`try_gc_alloc_young_nonmoving_no_collect_raw`].
///
/// `None` is no young-nonmoving-no-collect hook and no stable fallback hook
/// ([`GcAllocOutcome::NoRoute`]); `Some(null)` is [`GcAllocOutcome::Failed`].
/// Does not abort, and does not collect.
#[inline]
pub fn try_gc_alloc_young_nonmoving_no_collect(type_id: u32, payload_size: usize) -> Option<GCREF> {
    #[cfg(any(test, feature = "test-hooks"))]
    if !hook_test_effects_visible() {
        return None;
    }
    let Some(hook) = read_alloc_hook!(GC_ALLOC_YOUNG_NONMOVING_NO_COLLECT_HOOK) else {
        return try_gc_alloc_stable(type_id, payload_size);
    };
    assert_gil_held_for_alloc();
    Some(hook(type_id, payload_size))
}

/// [`try_gc_alloc_stable_raw`]'s nursery twin — `malloc_fixedsize`
/// (`framework.py`), the allocation every RPython constructor takes.
///
/// The two answer the same `null`-means-no-hook contract and neither collects,
/// so a caller of either may read its field values before the call and store
/// them after without rooting them across it.  They differ in what the address
/// is worth afterwards.  This one is a nursery bump while the nursery has room,
/// so the block is reclaimed by a minor collection instead of waiting for the
/// major cycle — and it moves, so a caller holding the raw address across a
/// collection owes it a root.  The stable twin buys the opposite: the old
/// generation is mark-sweep and non-moving, which is what a caller needs when
/// it publishes the address somewhere the collector does not walk — a host
/// container box ([`crate::gc_storage`]), a blackhole register file — or when
/// an `#[allow]`ed "never moves" reader downstream depends on it.
///
/// A nursery-full request spills to the old generation rather than collecting,
/// so the block this hands back is never worse placed than the stable twin's.
///
/// A compiled residual whose result is `Type::Ref` is spilled to the
/// jitframe immediately after the call (`regalloc.rs` `consider_call`),
/// so the next collecting call's gcmap rewrites it. Constructors that
/// return an integer-class word (`i64` ABI with no Ref descr) still
/// need the stable twin.
///
/// Residualised (`@dont_look_inside`, `rlib/jit.py`) for the same reason as its
/// twin: the hook dispatch is process-global state the trace carries nothing by
/// recording.
#[majit_macros::dont_look_inside]
pub fn try_gc_alloc_nursery_raw(type_id: u32, payload_size: usize) -> GCREF {
    #[cfg(any(test, feature = "test-hooks"))]
    if !hook_test_effects_visible() {
        return core::ptr::null_mut();
    }
    if read_alloc_hook!(GC_ALLOC_HOOK).is_some() {
        assert_gil_held_for_alloc();
    }
    let obj = GcAllocOutcome::from_hook(try_gc_alloc(type_id, payload_size))
        .allocated_or_raise()
        .unwrap_or(core::ptr::null_mut());
    zero_allocated_payload(obj, payload_size)
}

majit_gc::global_hook!(static GC_ALLOC_COLLECTING_HOOK: GcAllocHookFn);

/// Install the *collecting* nursery allocation callback.
///
/// Unlike [`register_gc_alloc_hook`] (no-collect), the backend routes this to a
/// nursery allocator that runs a minor collection when the nursery is full. Only
/// for callers that hold no unrooted GC pointer across the allocation and run at
/// a JIT safepoint (gcmap-rooted). The elidable bigint payload helpers were the
/// first. Callers that use this hook do so inside their own `push_roots`
/// bracket: list headers (`w_list_new_with_strategy`), heap-type headers
/// (`w_type_new`), heap-type MRO arrays (`alloc_mro_block_young_gc`), exact
/// `super` (`w_super_new`), `w_weakref_new`, and builtin `str()`'s
/// `w_str_from_wtf8_managed_collecting`.
pub fn register_gc_alloc_collecting_hook(hook: GcAllocHookFn) {
    GC_ALLOC_COLLECTING_DIRECT_BUMP.store(false, std::sync::atomic::Ordering::Release);
    GC_ALLOC_COLLECTING_HOOK.set(Some(hook));
}

/// Install the standard `majit_gc` collecting nursery callback with the inline
/// bump (`majit_gc::try_alloc_nursery_fast_inline`) enabled ahead of the
/// indirect trampoline.
pub fn register_gc_alloc_collecting_hook_direct(hook: GcAllocHookFn) {
    GC_ALLOC_COLLECTING_HOOK.set(Some(hook));
    GC_ALLOC_COLLECTING_DIRECT_BUMP.store(true, std::sync::atomic::Ordering::Release);
}

/// Remove the collecting-allocation callback.
pub fn clear_gc_alloc_collecting_hook() {
    GC_ALLOC_COLLECTING_DIRECT_BUMP.store(false, std::sync::atomic::Ordering::Release);
    GC_ALLOC_COLLECTING_HOOK.set(None);
}

/// Attempt a collecting nursery allocation.
///
/// Callers publish every live GC reference with `gc_roots::push_roots` /
/// `pin_roots` before entering this helper and reload those slots afterwards.
/// This is the source-level spelling of `framework.py` `gct_fv_gc_malloc`:
/// `push_roots(hop)`, the ordinary `malloc_fixedsize` call, then
/// `pop_roots(hop, livevars)`.  Placement is deliberately not returned;
/// callers conservatively run the creation barrier, whose nursery check is
/// the same decision the removed out-parameter attempted to expose.
#[inline]
#[majit_macros::no_random_effects_on_gcobjs]
pub fn try_gc_alloc_collecting(type_id: u32, payload_size: usize) -> Option<GCREF> {
    #[cfg(any(test, feature = "test-hooks"))]
    if !hook_test_effects_visible() {
        return None;
    }
    if GC_ALLOC_COLLECTING_DIRECT_BUMP.load(std::sync::atomic::Ordering::Acquire) {
        assert_gil_held_for_alloc();
        if let Some(obj) = majit_gc::try_alloc_nursery_fast_inline(type_id, payload_size) {
            return Some(obj.0 as GCREF);
        }
    }
    let collecting = read_alloc_hook!(GC_ALLOC_COLLECTING_HOOK)?;
    assert_gil_held_for_alloc();
    Some(collecting(type_id, payload_size))
}

/// [`try_gc_alloc_nursery_raw`]'s collecting twin — `malloc_fixedsize`
/// (`incminimark.py`) running `collect_and_reserve` when the nursery is full.
///
/// The two answer the same `null`-means-no-hook contract. This one collects,
/// so a caller holds its roots in its own `push_roots` bracket across the call
/// (`framework.py` `gct_fv_gc_malloc`).
///
/// Residualised (`@dont_look_inside`, `rlib/jit.py`) for the same reason as its
/// twin: the hook dispatch is process-global state the trace carries nothing by
/// recording.
#[majit_macros::dont_look_inside]
pub fn try_gc_alloc_collecting_raw(type_id: u32, payload_size: usize) -> GCREF {
    #[cfg(any(test, feature = "test-hooks"))]
    if !hook_test_effects_visible() {
        return core::ptr::null_mut();
    }
    if read_alloc_hook!(GC_ALLOC_COLLECTING_HOOK).is_some() {
        assert_gil_held_for_alloc();
    }
    let obj = GcAllocOutcome::from_hook(try_gc_alloc_collecting(type_id, payload_size))
        .allocated_or_raise()
        .unwrap_or(core::ptr::null_mut());
    zero_allocated_payload(obj, payload_size)
}

/// Signature of the host-side collection callback. Used by
/// `pypy/module/gc/interp_gc.py collect` ports — i.e. user-level
/// `gc.collect(n)` reaches the live GC through this hook, carrying the
/// generation it was asked for. The return is the number of objects that
/// collection freed.
pub type GcCollectHookFn = fn(i64) -> i64;

majit_gc::global_hook!(static GC_COLLECT_HOOK: GcCollectHookFn);

/// Install the collection callback. Overwrites any previously-installed hook.
pub fn register_gc_collect_hook(hook: GcCollectHookFn) {
    GC_COLLECT_HOOK.set(Some(hook));
}

/// Remove the collection callback.
pub fn clear_gc_collect_hook() {
    GC_COLLECT_HOOK.set(None);
}

/// Run `incminimark.py collect(gen)` via the installed hook: a minor at
/// generation 0, a started major at 1, a full major at 2 and above. Returns
/// the number of old-generation objects that collection freed, or 0 when no
/// hook is installed.
#[majit_macros::dont_look_inside]
pub fn try_gc_collect(generation: i64) -> i64 {
    match GC_COLLECT_HOOK.get() {
        Some(f) => f(generation),
        None => 0,
    }
}

/// Host-side `gc.freeze()` callback.
pub type GcFreezeHookFn = fn();

majit_gc::global_hook!(static GC_FREEZE_HOOK: GcFreezeHookFn);

/// Install the freeze callback. Overwrites any previously-installed hook.
pub fn register_gc_freeze_hook(hook: GcFreezeHookFn) {
    GC_FREEZE_HOOK.set(Some(hook));
}

/// Remove the freeze callback.
pub fn clear_gc_freeze_hook() {
    GC_FREEZE_HOOK.set(None);
}

/// Run `gc.freeze()` via the installed hook. No-op when no hook is installed.
#[majit_macros::dont_look_inside]
pub fn try_gc_freeze() {
    if let Some(f) = GC_FREEZE_HOOK.get() {
        f();
    }
}

/// Host-side `gc.unfreeze()` callback.
pub type GcUnfreezeHookFn = fn();

majit_gc::global_hook!(static GC_UNFREEZE_HOOK: GcUnfreezeHookFn);

/// Install the unfreeze callback. Overwrites any previously-installed hook.
pub fn register_gc_unfreeze_hook(hook: GcUnfreezeHookFn) {
    GC_UNFREEZE_HOOK.set(Some(hook));
}

/// Remove the unfreeze callback.
pub fn clear_gc_unfreeze_hook() {
    GC_UNFREEZE_HOOK.set(None);
}

/// Run `gc.unfreeze()` via the installed hook. No-op when no hook is
/// installed.
#[majit_macros::dont_look_inside]
pub fn try_gc_unfreeze() {
    if let Some(f) = GC_UNFREEZE_HOOK.get() {
        f();
    }
}

/// Host-side `gc.get_freeze_count()` callback.
pub type GcFreezeCountHookFn = fn() -> i64;

majit_gc::global_hook!(static GC_FREEZE_COUNT_HOOK: GcFreezeCountHookFn);

/// Install the freeze-count callback. Overwrites any previously-installed
/// hook.
pub fn register_gc_freeze_count_hook(hook: GcFreezeCountHookFn) {
    GC_FREEZE_COUNT_HOOK.set(Some(hook));
}

/// Remove the freeze-count callback.
pub fn clear_gc_freeze_count_hook() {
    GC_FREEZE_COUNT_HOOK.set(None);
}

/// Run `gc.get_freeze_count()` via the installed hook. Returns 0 when no
/// hook is installed.
#[majit_macros::dont_look_inside]
pub fn try_gc_freeze_count() -> i64 {
    match GC_FREEZE_COUNT_HOOK.get() {
        Some(f) => f(),
        None => 0,
    }
}

/// `incminimark.py collect_step` callback. The pair is the encoded
/// `(old_state, new_state)` transition; keeping the hook in primitive terms
/// avoids making pyre-object depend on majit-gc.
pub type GcCollectStepHookFn = fn() -> (u8, u8);

majit_gc::global_hook!(static GC_COLLECT_STEP_HOOK: GcCollectStepHookFn);

pub fn register_gc_collect_step_hook(hook: GcCollectStepHookFn) {
    GC_COLLECT_STEP_HOOK.set(Some(hook));
}

pub fn clear_gc_collect_step_hook() {
    GC_COLLECT_STEP_HOOK.set(None);
}

#[majit_macros::dont_look_inside]
pub fn try_gc_collect_step() -> (u8, u8) {
    GC_COLLECT_STEP_HOOK
        .get()
        .map_or((0, 0), |collect_step| collect_step())
}

/// Signature of the host-side non-moving old-gen-only major callback.
/// Nursery addresses stay put. Used by the explicit old-gen request; automatic
/// dispatch-loop collection is [`try_gc_minor_with_major_progress`]. The
/// depth ≤ 2 gate exists because opcode-handler Rust locals are not rooted;
/// assembler frames are rooted by gcmap.
pub type GcCollectOldgenHookFn = fn();

majit_gc::global_hook!(static GC_COLLECT_OLDGEN_HOOK: GcCollectOldgenHookFn);

/// Install the non-moving-major callback.
pub fn register_gc_collect_oldgen_hook(hook: GcCollectOldgenHookFn) {
    GC_COLLECT_OLDGEN_HOOK.set(Some(hook));
}

/// Remove the non-moving-major callback.
pub fn clear_gc_collect_oldgen_hook() {
    GC_COLLECT_OLDGEN_HOOK.set(None);
}

/// Trigger a non-moving old-gen-only major collection via the installed hook.
/// No-op when no hook is installed.
///
/// Reads the runtime-mutable `GC_COLLECT_OLDGEN_HOOK` fn-pointer cell, not a
/// build-time constant, so the JIT residualizes the call instead of tracing
/// into it (`@dont_look_inside`, the [`try_gc_owns_object`] twin). A `()`
/// return has no discriminant to erase and it cannot raise.
#[majit_macros::dont_look_inside]
pub fn try_gc_collect_oldgen() {
    if let Some(f) = GC_COLLECT_OLDGEN_HOOK.get() {
        f();
    }
}

/// Signature of the host-side moving-minor-plus-one-major-step callback.
/// `incminimark.py` `minor_collection_with_major_progress` with
/// `force_enabled=False`.
pub type GcMinorWithMajorProgressHookFn = fn();

majit_gc::global_hook!(static GC_MINOR_WITH_MAJOR_PROGRESS_HOOK: GcMinorWithMajorProgressHookFn);

/// Install the minor-plus-major-progress callback.
pub fn register_gc_minor_with_major_progress_hook(hook: GcMinorWithMajorProgressHookFn) {
    GC_MINOR_WITH_MAJOR_PROGRESS_HOOK.set(Some(hook));
}

/// Remove the minor-plus-major-progress callback.
pub fn clear_gc_minor_with_major_progress_hook() {
    GC_MINOR_WITH_MAJOR_PROGRESS_HOOK.set(None);
}

/// Trigger `incminimark.py` `minor_collection_with_major_progress` with
/// `force_enabled=False` via the installed hook. No-op when no hook is
/// installed.
///
/// Reads the runtime-mutable `GC_MINOR_WITH_MAJOR_PROGRESS_HOOK` fn-pointer
/// cell, not a build-time constant, so the JIT residualizes the call instead
/// of tracing into it (`@dont_look_inside`, the [`try_gc_collect_oldgen`]
/// twin). A `()` return has no discriminant to erase and it cannot raise.
#[majit_macros::dont_look_inside]
pub fn try_gc_minor_with_major_progress() {
    if let Some(f) = GC_MINOR_WITH_MAJOR_PROGRESS_HOOK.get() {
        f();
    }
}

/// Signature of the host-side automatic major-progress toggle callback.
pub type GcSetEnabledHookFn = fn(bool);

majit_gc::global_hook!(static GC_SET_ENABLED_HOOK: GcSetEnabledHookFn);

/// Install the automatic major-progress toggle callback.
pub fn register_gc_set_enabled_hook(hook: GcSetEnabledHookFn) {
    GC_SET_ENABLED_HOOK.set(Some(hook));
}

/// Remove the automatic major-progress toggle callback.
pub fn clear_gc_set_enabled_hook() {
    GC_SET_ENABLED_HOOK.set(None);
}

/// Toggle automatic major-collection progress via the installed hook. No-op
/// when no hook is installed.
#[inline]
pub fn try_gc_set_enabled(enabled: bool) {
    if let Some(f) = GC_SET_ENABLED_HOOK.get() {
        f(enabled);
    }
}

/// Read side of [`try_gc_set_enabled`].
pub type GcIsEnabledHookFn = fn() -> bool;

majit_gc::global_hook!(static GC_ISENABLED_HOOK: GcIsEnabledHookFn);

/// Install the automatic major-progress state query.
pub fn register_gc_isenabled_hook(hook: GcIsEnabledHookFn) {
    GC_ISENABLED_HOOK.set(Some(hook));
}

/// Remove the automatic major-progress state query.
pub fn clear_gc_isenabled_hook() {
    GC_ISENABLED_HOOK.set(None);
}

/// Whether automatic major-collection progress is enabled, via the installed
/// hook. `true` when none is installed: nothing has been disabled, and the
/// callers that ask reach a collection hook that is itself a no-op there.
///
/// Reads the runtime-mutable `GC_ISENABLED_HOOK` fn-pointer cell, not a
/// build-time constant, so the JIT residualizes the call instead of tracing
/// into it (`@dont_look_inside`, the [`try_gc_major_threshold_reached`] twin).
/// The `-> bool` return fits a single word and it cannot raise.
#[majit_macros::dont_look_inside]
pub fn try_gc_isenabled() -> bool {
    match GC_ISENABLED_HOOK.get() {
        Some(f) => f(),
        None => true,
    }
}

/// Signature of the host-side owed-minor-collection query.
pub type GcMinorCollectionOwedHookFn = fn() -> bool;

majit_gc::global_hook!(static GC_MINOR_COLLECTION_OWED_HOOK: GcMinorCollectionOwedHookFn);

/// Install the owed-minor-collection query.
pub fn register_gc_minor_collection_owed_hook(hook: GcMinorCollectionOwedHookFn) {
    GC_MINOR_COLLECTION_OWED_HOOK.set(Some(hook));
}

/// Remove the owed-minor-collection query.
pub fn clear_gc_minor_collection_owed_hook() {
    GC_MINOR_COLLECTION_OWED_HOOK.set(None);
}

/// Whether the collector owes the minor collection a full nursery asked for,
/// via the installed hook. `false` when none is installed.
///
/// Reads a runtime-mutable fn-pointer cell, so the JIT residualizes the call
/// (`@dont_look_inside`, the [`try_gc_isenabled`] twin). The `-> bool` return
/// fits a single word and it cannot raise.
#[majit_macros::dont_look_inside]
pub fn try_gc_minor_collection_owed() -> bool {
    match GC_MINOR_COLLECTION_OWED_HOOK.get() {
        Some(f) => f(),
        None => false,
    }
}

/// RPython `gc_fq_register` hook.  The trigger is the translated
/// FinalizerQueue handler and only schedules interpreter work.
pub type GcFinalizerTriggerFn = majit_gc::FinalizerTriggerFn;
pub type GcFinalizerQueueTag = majit_gc::FinalizerQueueTag;
pub type GcRegisterFinalizerHookFn = fn(usize, PyObjectRef);
/// `gc_ignore_finalizer` — the third of the finalizer operations
/// `gctransform/framework.py` binds, and the only one that carries no queue
/// index: the hint is a property of the object, not of the queue holding it.
pub type GcIgnoreFinalizerHookFn = fn(PyObjectRef);

majit_gc::global_hook!(static GC_REGISTER_FINALIZER_HOOK: GcRegisterFinalizerHookFn);
majit_gc::global_hook!(static GC_IGNORE_FINALIZER_HOOK: GcIgnoreFinalizerHookFn);

pub fn register_gc_finalizer_hooks(
    register: GcRegisterFinalizerHookFn,
    ignore: GcIgnoreFinalizerHookFn,
) {
    GC_REGISTER_FINALIZER_HOOK.set(Some(register));
    GC_IGNORE_FINALIZER_HOOK.set(Some(ignore));
}

/// framework.py `get_finalizer_queue_index`. Process-wide table; never
/// borrows the collector.
pub fn try_gc_get_finalizer_queue_index(tag: GcFinalizerQueueTag) -> usize {
    majit_gc::gc_get_finalizer_queue_index(tag)
}

pub fn try_gc_register_finalizer(fq_index: usize, obj: PyObjectRef) {
    if let Some(register) = GC_REGISTER_FINALIZER_HOOK.get() {
        register(fq_index, obj);
    }
}

/// `rgc.may_ignore_finalizer(obj)` — "says that it is valid for any finalizer
/// for 'obj' to be ignored, depending on the GC".  Nothing at all when no
/// collector is installed, which is the same answer a collector that keeps no
/// such flag gives: the finalizer runs.
pub fn try_gc_ignore_finalizer(obj: PyObjectRef) {
    if let Some(ignore) = GC_IGNORE_FINALIZER_HOOK.get() {
        ignore(obj);
    }
}

/// framework.py `gct_gc_fq_next_dead` / `ll_next_dead`. Pops the queue's
/// `AddressDeque` without entering the collector.
pub fn try_gc_finalizer_next_dead(fq_index: usize) -> PyObjectRef {
    majit_gc::gc_fq_next_dead(fq_index)
        .map(|obj| obj.0 as PyObjectRef)
        .unwrap_or(crate::PY_NULL)
}

/// `ObjSpace.allocate_instance`-level hook.  pyre-object owns allocation but
/// pyre-interpreter owns MRO lookup and can therefore decide `hasuserdel`.
pub type MaybeRegisterFinalizerHookFn = fn(PyObjectRef);

majit_gc::global_hook!(static MAYBE_REGISTER_FINALIZER_HOOK: MaybeRegisterFinalizerHookFn);

pub fn register_maybe_finalizer_hook(hook: MaybeRegisterFinalizerHookFn) {
    MAYBE_REGISTER_FINALIZER_HOOK.set(Some(hook));
}

// `dont_look_inside`: the host finalizer-registration hook is a
// process-global fn-pointer cell (`MAYBE_REGISTER_FINALIZER_HOOK`) whose
// dispatch stays opaque to the JIT; calls residualize via the registered
// fnaddr. The `try_gc_owns_object` twin.
#[majit_macros::dont_look_inside]
#[allow(improper_ctypes_definitions)]
pub extern "C" fn maybe_register_finalizer(obj: PyObjectRef) {
    if let Some(hook) = MAYBE_REGISTER_FINALIZER_HOOK.get() {
        hook(obj);
    }
}

/// Signature of the host-side `threshold_reached` callback
/// (incminimark.py).
pub type GcMajorThresholdReachedHookFn = fn() -> bool;

majit_gc::global_hook!(static GC_MAJOR_THRESHOLD_REACHED_HOOK: GcMajorThresholdReachedHookFn);

/// Install the next-major-threshold callback.
pub fn register_gc_major_threshold_reached_hook(hook: GcMajorThresholdReachedHookFn) {
    GC_MAJOR_THRESHOLD_REACHED_HOOK.set(Some(hook));
}

/// Remove the next-major-threshold callback.
pub fn clear_gc_major_threshold_reached_hook() {
    GC_MAJOR_THRESHOLD_REACHED_HOOK.set(None);
}

/// Whether the collector has reached the threshold it set for its next major
/// collection, via the installed hook. `false` when none is installed, so an
/// interpreter with no collector behind it never asks for one.
///
/// Reads the runtime-mutable `GC_MAJOR_THRESHOLD_REACHED_HOOK` fn-pointer cell,
/// not a build-time constant, so the JIT residualizes the call instead of
/// tracing into it (`@dont_look_inside`, the [`try_gc_collect_oldgen`] twin).
/// The `-> bool` return fits a single word and it cannot raise.
#[majit_macros::dont_look_inside]
pub fn try_gc_major_threshold_reached() -> bool {
    match GC_MAJOR_THRESHOLD_REACHED_HOOK.get() {
        Some(f) => f(),
        None => false,
    }
}

/// Signature of the host-side root-register callbacks.
/// `slot` is a pointer to a slot holding a `GCREF`
/// (equivalently a `PyObjectRef` cell); the GC treats it as a live root until
/// [`try_gc_remove_root`] is called with the same pointer.
///
/// Used around host-side allocator calls that may trigger a minor
/// collection — the nursery-moving collector needs the caller's slot
/// registered so the live pointer is traced and updated.
///
/// RPython accomplishes this automatically via its GC transform
/// pass (shadowstack save/restore around safepoints). pyre has no
/// such pass, so root registration is explicit at the call site.
/// TODO: this is a known deviation from RPython.
/// Answers `false` when the backend declined the slot, so a caller that
/// brackets the registration knows not to unregister a root it never took.
pub type GcAddRootHookFn = unsafe fn(slot: *mut GCREF) -> bool;
pub type GcRemoveRootHookFn = fn(slot: *mut GCREF);

majit_gc::global_hook!(static GC_ADD_ROOT_HOOK: GcAddRootHookFn);
majit_gc::global_hook!(static GC_REMOVE_ROOT_HOOK: GcRemoveRootHookFn);

/// Install the root-register / remove callbacks.
pub fn register_gc_root_hooks(add: GcAddRootHookFn, remove: GcRemoveRootHookFn) {
    GC_REMOVE_ROOT_HOOK.set(Some(remove));
    GC_ADD_ROOT_HOOK.set(Some(add));
}

/// Whether [`try_gc_add_root`] has a callback to invoke.
#[inline]
pub fn add_root_hook_installed() -> bool {
    GC_ADD_ROOT_HOOK.get().is_some()
}

/// Remove the root-register callbacks.
pub fn clear_gc_root_hooks() {
    GC_ADD_ROOT_HOOK.set(None);
    GC_REMOVE_ROOT_HOOK.set(None);
}

/// Register `slot` as a live GC root via the installed callback.
/// Returns `true` when the slot was registered — the callback both ran and
/// accepted it.  A backend declines a slot it cannot forward, and the caller's
/// `Drop` must not answer a decline with a removal.
///
/// # Safety
/// Caller must keep `slot` valid until [`try_gc_remove_root`] is
/// called with the same pointer.
// `dont_look_inside`: host hook dispatch (a process-global
// atomic fn-pointer cell) stays opaque to the JIT — the `try_gc_write_barrier`
// twin; calls residualize via the registered fnaddr (`rlib/jit.py`).
#[majit_macros::dont_look_inside]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn try_gc_add_root(slot: *mut GCREF) -> bool {
    match GC_ADD_ROOT_HOOK.get() {
        Some(f) => unsafe { f(slot) },
        None => false,
    }
}

/// Remove a previously-registered root via the installed callback.
/// Returns `true` when the callback was invoked.
// `dont_look_inside`: host hook dispatch (a process-global
// atomic fn-pointer cell) stays opaque to the JIT — the `try_gc_add_root` twin;
// calls residualize via the registered fnaddr (`rlib/jit.py`).
#[majit_macros::dont_look_inside]
pub fn try_gc_remove_root(slot: *mut GCREF) -> bool {
    match GC_REMOVE_ROOT_HOOK.get() {
        Some(f) => {
            f(slot);
            true
        }
        None => false,
    }
}

/// Signature of the host-side reporter that names whoever still points at a
/// GC array a collection has already moved. `pyre-object` sees only the array;
/// the interpreter owns the frame chain the array hangs off, so it installs
/// this and reports the holder's identity and generation. Returns whether a
/// holder was found.
pub type StaleArrayHolderHookFn = fn(stale_addr: usize) -> bool;

majit_gc::global_hook!(static STALE_ARRAY_HOLDER_HOOK: StaleArrayHolderHookFn);

/// Install the stale-array holder reporter. Overwrites any previously-
/// installed hook.
pub fn register_stale_array_holder_hook(hook: StaleArrayHolderHookFn) {
    STALE_ARRAY_HOLDER_HOOK.set(Some(hook));
}

/// Ask the installed reporter to describe whoever still points at
/// `stale_addr`. Returns `false` when no hook is installed, which is the
/// answer a bare object-space build (unit tests, the L1 stepping stone) gives.
pub fn report_stale_array_holder(stale_addr: usize) -> bool {
    match STALE_ARRAY_HOLDER_HOOK.get() {
        Some(f) => f(stale_addr),
        None => false,
    }
}

/// Signature of the host-side "is GC-managed" predicate. Callers
/// (host-side allocators with mixed `try_gc_alloc_stable` /
/// `std::alloc` allocation paths during the L1/L2 stepping-stone
/// window) use this to discriminate GC-managed blocks from
/// `std::alloc`-backed ones at dealloc time.
pub type GcOwnsObjectHookFn = fn(addr: usize) -> bool;

majit_gc::global_hook!(static GC_OWNS_OBJECT_HOOK: GcOwnsObjectHookFn);

/// Install the GC-ownership predicate. Overwrites any previously-
/// installed hook.
pub fn register_gc_owns_object_hook(hook: GcOwnsObjectHookFn) {
    GC_OWNS_OBJECT_HOOK.set(Some(hook));
}

/// Remove the GC-ownership predicate.
pub fn clear_gc_owns_object_hook() {
    GC_OWNS_OBJECT_HOOK.set(None);
}

/// Whether `addr` lies inside the active backend's managed GC heap.
/// Returns `false` when no hook is installed — callers treat that as
/// "no GC owns this pointer" and fall through to their non-GC
/// dealloc path. This is the host-side mirror of
/// `majit_gc::gc_owns_object`.
// `dont_look_inside`: host hook dispatch (a process-global
// atomic fn-pointer cell) stays opaque to the JIT — traces never look inside a
// GC ownership check (the backend GC rewrite owns that concern); calls
// residualize via the registered fnaddr. The `try_gc_write_barrier` twin.
#[majit_macros::dont_look_inside]
pub extern "C" fn try_gc_owns_object(addr: GCREF) -> bool {
    match GC_OWNS_OBJECT_HOOK.get() {
        Some(f) => f(addr as usize),
        None => false,
    }
}

/// Stamp `init_gc_object_immortal`'s `GCFLAG_NO_HEAP_PTRS` on a collector-owned
/// old-gen object that already has `GCFLAG_TRACK_YOUNG_PTRS`
/// (`finish_alloc_in_oldgen`). The next [`try_gc_write_barrier_managed`]
/// enrolls it in `prebuilt_root_objects` (`remember_young_pointer`).
///
/// # Safety
/// `obj` must be a payload pointer returned by a collector allocation
/// ([`try_gc_alloc_stable_raw`]) that wrote a `GcHeader` immediately before it.
pub unsafe fn stamp_gc_no_heap_ptrs(obj: GCREF) {
    debug_assert!(!obj.is_null());
    unsafe {
        let hdr = majit_gc::header::header_of(obj as usize);
        (*hdr).set_flag(majit_gc::GcFlags::GCFLAG_NO_HEAP_PTRS);
    }
}

/// Return the current address for `addr` without registering it as a root.
/// When the active GC does not know the object, the address is unchanged.
///
/// Unlike the allocation and barrier hooks around it this one calls
/// `majit_gc` outright.  The module rule those hooks encode is that
/// `pyre-object` must not bind itself to a GC *implementation*;
/// `gc_current_object_address` is not one — it is a backend-agnostic query
/// that dispatches internally through `gc_is_nursery_object`'s own published
/// bounds and hook, and answers `addr` for every address no GC owns,
/// including before any GC exists.  Routing it through a second fn-pointer
/// cell therefore bought nothing but an opaque call: every root pin and every
/// root reload pays it, and behind it sits a two-word range compare that
/// wants to be inlined into the caller.
///
/// `dont_look_inside`: inlining pulls `header_of` / forwarding into the
/// caller's jitcode, and that body residualizes `Option<[u8; 4]>::branch`
/// (`opt?`) which `front::option_try` will not rewrite in a `Result`-returning
/// graph. The walk then aborts on a walk-local Option tag. Keep the nursery
/// compare in this residual, the same way `try_gc_add_root` stays opaque.
#[inline]
#[majit_macros::dont_look_inside]
pub fn try_gc_current_object_address(addr: GCREF) -> GCREF {
    majit_gc::gc_current_object_address(addr as usize) as GCREF
}

/// MiniMark `id_or_identityhash` hook.
/// Returns a GC-move-stable address for the given object.
pub type GcIdentityHashHookFn = fn(obj_addr: usize) -> usize;

majit_gc::global_hook!(static GC_IDENTITY_HASH_HOOK: GcIdentityHashHookFn);

pub fn register_gc_identity_hash_hook(hook: GcIdentityHashHookFn) {
    GC_IDENTITY_HASH_HOOK.set(Some(hook));
}

pub fn clear_gc_identity_hash_hook() {
    GC_IDENTITY_HASH_HOOK.set(None);
}

/// MiniMark `id_or_identityhash`. When the hook is installed, nursery
/// objects get a shadow-based stable address; old-gen objects return
/// their own address. When no hook is installed, returns `obj_addr`
/// unchanged (pre-GC fallback).
#[inline(always)]
fn id_or_identityhash(obj_addr: usize) -> usize {
    match GC_IDENTITY_HASH_HOOK.get() {
        Some(f) => f(obj_addr),
        None => obj_addr,
    }
}

/// MiniMark `id`. `objectmodel.compute_unique_id` / `llop.gc_id`.
// `dont_look_inside`: host hook dispatch (a process-global
// atomic fn-pointer cell) stays opaque to the JIT — the `try_gc_add_root` twin;
// calls residualize via the registered fnaddr (`rlib/jit.py`).
#[inline]
#[majit_macros::dont_look_inside]
pub fn gc_id(obj_addr: usize) -> usize {
    id_or_identityhash(obj_addr)
}

/// `objectmodel.compute_unique_id` / `llop.gc_id` residual (`CANNOT_RAISE`).
/// Takes `*mut PyObject` (not the `PyObjectRef` alias) so the macro emits the
/// word-ABI trampoline for wasm `call_indirect`.
#[majit_macros::dont_look_inside_cannot_raise]
pub fn gc_id_raw(obj: *mut crate::PyObject) -> i64 {
    id_or_identityhash(obj as usize) as i64
}

/// MiniMark `identityhash`. `objectmodel.compute_identity_hash` /
/// `lltype.identityhash`.
// `dont_look_inside`: host hook dispatch, as for [`gc_id`].
#[inline]
#[majit_macros::dont_look_inside]
pub fn gc_identityhash(obj_addr: usize) -> usize {
    majit_gc::mangle_hash(id_or_identityhash(obj_addr) as isize) as usize
}

/// `support.py` `_ll_1_gc_identityhash`. `@elidable`; body is
/// `lltype.identityhash`, MiniMark `identityhash`.
pub extern "C" fn _ll_1_gc_identityhash(x: i64) -> i64 {
    gc_identityhash(x as usize) as i64
}

/// `support.py` `_ll_1_gc_id`. Not `@elidable` (`id(const)` must not
/// fold). Body is `llop.gc_id`, MiniMark `id`.
pub extern "C" fn _ll_1_gc_id(ptr: i64) -> i64 {
    gc_id(ptr as usize) as i64
}

/// Signature of the host-side write barrier callback. `obj` is the
/// GC-managed object whose field is being updated with a possible young
/// pointer. The backend decides whether `obj` is old enough to require
/// remembering.
pub type GcWriteBarrierHookFn = fn(obj: GCREF);

/// `incminimark.py` `write_barrier_from_array(addr_array, index)`.
/// `framework.py` `transform_generic_set` emits this for a
/// `setarrayitem` / `setinteriorfield` into a GC array part
/// (`_set_into_gc_array_part`).
pub type GcWriteBarrierFromArrayHookFn = fn(obj: GCREF, index: usize);

majit_gc::global_hook!(static GC_WRITE_BARRIER_HOOK: GcWriteBarrierHookFn);
majit_gc::global_hook!(static GC_WRITE_BARRIER_FROM_ARRAY_HOOK: GcWriteBarrierFromArrayHookFn);
majit_gc::global_hook!(static GC_WRITE_BARRIER_MANAGED_HOOK: GcWriteBarrierHookFn);
majit_gc::global_hook!(static GC_WRITE_BARRIER_BEFORE_MOVE_HOOK: GcWriteBarrierHookFn);

/// Install the write-barrier callback.
pub fn register_gc_write_barrier_hook(hook: GcWriteBarrierHookFn) {
    GC_WRITE_BARRIER_HOOK.set(Some(hook));
}

/// Install the array write-barrier callback.
pub fn register_gc_write_barrier_from_array_hook(hook: GcWriteBarrierFromArrayHookFn) {
    GC_WRITE_BARRIER_FROM_ARRAY_HOOK.set(Some(hook));
}

/// Install the callback run before an object's items are permuted in place.
pub fn register_gc_write_barrier_before_move_hook(hook: GcWriteBarrierHookFn) {
    GC_WRITE_BARRIER_BEFORE_MOVE_HOOK.set(Some(hook));
}

/// Install the callback for objects returned by a managed allocation hook.
pub fn register_gc_write_barrier_managed_hook(hook: GcWriteBarrierHookFn) {
    GC_WRITE_BARRIER_MANAGED_HOOK.set(Some(hook));
}

/// Remove the write-barrier callback.
pub fn clear_gc_write_barrier_hook() {
    GC_WRITE_BARRIER_HOOK.set(None);
}

/// Remove the array write-barrier callback.
pub fn clear_gc_write_barrier_from_array_hook() {
    GC_WRITE_BARRIER_FROM_ARRAY_HOOK.set(None);
}

/// Remove the before-move barrier callback.
pub fn clear_gc_write_barrier_before_move_hook() {
    GC_WRITE_BARRIER_BEFORE_MOVE_HOOK.set(None);
}

pub fn clear_gc_write_barrier_managed_hook() {
    GC_WRITE_BARRIER_MANAGED_HOOK.set(None);
}

/// Clear-`GCFLAG_TRACK_YOUNG_PTRS` half of `incminimark.py write_barrier`.
/// Young objects never have the bit, so this is also the nursery skip.
/// Every object a barrier receives has a header, collector-owned or not
/// ([`majit_gc::header::track_young_ptrs_is_clear`]). The flag is mutable;
/// callers that the codewriter traces must not inline this
/// (`dont_look_inside` on every barrier entry here).
#[inline]
fn write_barrier_flag_clear(obj: GCREF) -> bool {
    unsafe { majit_gc::header::track_young_ptrs_is_clear(obj as usize) }
}

/// Run the active GC write barrier for `obj` when one is installed.
///
/// `incminimark.py write_barrier` tests `GCFLAG_TRACK_YOUNG_PTRS` then
/// calls `remember_young_pointer`. Young objects never have that bit, so a
/// nursery object (`gc_is_nursery_object`) returns without the hook —
/// the cheap fast exit, and a nursery address is always collector-owned.
/// Any other object returns here when its bit is clear
/// ([`write_barrier_flag_clear`]). A set bit goes to the installed hook,
/// which looks for the owner before its `remember_young_pointer` analog runs.
///
/// The TRACK bit is mutable. An inlined test in a traced `setfield_gc` /
/// `setarrayitem_gc` body can fold a clear bit from a young birth and skip
/// the barrier after promotion; this hook is `dont_look_inside` so the
/// tests stay residual (`framework.py` `transform_generic_set`). Host
/// inlining is the C backend's (`#[inline]`; Charon still records the call).
///
/// No result: `lloperation.py` `gc_writebarrier` and `rewrite.py`
/// `gen_write_barrier` emit `COND_CALL_GC_WB` void. A `bool` residual is
/// `CallI` whose Int the optimizer can forward onto `pin_roots`' usize
/// dest; a nursery object then yields 0 and `shadow_stack_get(0)` reads
/// the oldest root as if it were the pinned name.
// `dont_look_inside`: host hook dispatch (a process-global
// atomic fn-pointer cell) stays opaque to the JIT — traces never look inside a
// write barrier (the backend GC rewrite owns that concern); calls
// residualize via the registered fnaddr.
#[inline]
#[majit_macros::dont_look_inside]
pub extern "C" fn try_gc_write_barrier(obj: GCREF) {
    if obj.is_null() {
        return;
    }
    if let Some(f) = GC_WRITE_BARRIER_HOOK.get() {
        if majit_gc::gc_is_nursery_object(obj as usize) || write_barrier_flag_clear(obj) {
            return;
        }
        f(obj);
    }
}

/// Source spelling of `llop.gc_writebarrier` in front of a GC store the
/// caller performs next. Native execution runs [`try_gc_write_barrier`];
/// jitcode is produced before the GC transform, so source translation erases
/// this call and the backend rewrite (`rewrite.py`
/// `handle_write_barrier_setfield` / `handle_write_barrier_setarrayitem`)
/// supplies the barrier in front of the store.
#[inline]
pub fn gc_store_write_barrier(obj: GCREF) {
    let _ = try_gc_write_barrier(obj);
}

/// [`gc_store_write_barrier`] of a store into a value that native code may
/// also hold on its stack.
///
/// `framework.py` `transform_generic_set` emits the barrier for GC stores
/// alone. A stack temporary is not a GC object and has no header to test, so
/// native execution asks for the owner first. A traced store always names a
/// GC object: source translation erases this call too, the question with it.
#[inline]
pub fn gc_store_write_barrier_if_owned(obj: GCREF) {
    if try_gc_owns_object(obj) {
        try_gc_write_barrier(obj);
    }
}

/// [`gc_store_write_barrier`] of a store into an object that native code may
/// also hold in the prebuilt family ([`try_gc_write_barrier_prebuilt`]).
/// Source translation erases this call too.
#[inline]
pub fn gc_store_write_barrier_or_prebuilt(obj: GCREF) {
    try_gc_write_barrier_prebuilt(obj);
}

/// Write barrier for a store into an object that may belong to the
/// prebuilt family.
///
/// A collector-owned object takes [`try_gc_write_barrier`]. An object the
/// collector does not own is reached only by the prebuilt root walk, so
/// the store dirties that walk instead (`incminimark.py`
/// `remember_young_pointer` enrolls a prebuilt object on its first
/// store; the JIT write barrier does not take `newvalue`). The address is
/// not dereferenced on the unowned arm.
#[majit_macros::dont_look_inside_cannot_raise]
pub fn try_gc_write_barrier_prebuilt(obj: GCREF) {
    if try_gc_owns_object(obj) {
        try_gc_write_barrier(obj);
    } else {
        crate::gc_roots::mark_prebuilt_roots_dirty();
    }
}

/// Run `write_barrier_from_array(addr_array, index)`.
///
/// `incminimark.py write_barrier_from_array` tests `GCFLAG_TRACK_YOUNG_PTRS`,
/// then `remember_young_pointer_from_array2` / `remember_young_pointer`. A
/// nursery array never has TRACK, so it returns without the hook; so does
/// any array whose bit is clear ([`write_barrier_flag_clear`]). A non-owned
/// array falls back to [`try_gc_write_barrier`] as `remember_young_pointer`
/// enrolls a prebuilt object. A collector-owned old array keeps the
/// forwarded-header `stale_array_abort` before the hook.
///
/// The TRACK bit is mutable. The codewriter traces host `setarrayitem_gc`
/// bodies (`items_block_set_ref`, `ll_list_ascii_setitem_fast`,
/// `barrier_entries`); an inlined flag test there can fold a clear bit from
/// a young birth and skip the barrier after promotion. This hook is
/// `dont_look_inside` so the tests stay residual: `framework.py
/// transform_generic_set` emits `write_barrier_from_array` as `direct_call`
/// and `jtransform.py` does not drop it. Host inlining is the C backend's.
///
/// Void like [`try_gc_write_barrier`]: `rewrite.py`
/// `handle_write_barrier_setarrayitem` emits `COND_CALL_GC_WB` /
/// `COND_CALL_GC_WB_ARRAY` with no result.
// `dont_look_inside`: host hook dispatch, as for `try_gc_write_barrier`.
#[inline]
#[majit_macros::dont_look_inside]
pub extern "C" fn try_gc_write_barrier_from_array(obj: GCREF, index: usize) {
    if obj.is_null() {
        return;
    }
    if majit_gc::gc_is_nursery_object(obj as usize) || write_barrier_flag_clear(obj) {
        return;
    }
    if !try_gc_owns_object(obj) {
        try_gc_write_barrier(obj);
        return;
    }
    match GC_WRITE_BARRIER_FROM_ARRAY_HOOK.get() {
        Some(f) => {
            let header = unsafe { majit_gc::header::header_of(obj as usize) };
            if unsafe { !(*header).has_flag(majit_gc::GcFlags::GCFLAG_TRACK_YOUNG_PTRS) } {
                return;
            }
            if unsafe { (*header).is_forwarded() } {
                stale_array_abort(obj as usize, index);
            }
            f(obj, index);
        }
        None => try_gc_write_barrier(obj),
    }
}

/// Out-of-line half of [`try_gc_write_barrier_from_array`]'s forwarded-header
/// check. `FORWARDED_MARKER` sets every flag bit, so the flag test cannot tell
/// a nursery corpse from a live old array that still needs remembering.
#[cold]
#[inline(never)]
fn stale_array_abort(array_addr: usize, index: usize) -> ! {
    let header = unsafe { majit_gc::header::header_of(array_addr) };
    let moved_to = unsafe { majit_gc::header::GcHeader::forwarding_address(header) };
    eprintln!(
        "STALE ARRAY: write_barrier_from_array(index={index}) reached {array_addr:#x}, \
         already moved to {moved_to:#x}"
    );
    eprintln!(
        "STALE ARRAY backtrace:\n{}",
        std::backtrace::Backtrace::force_capture()
    );
    let named = report_stale_array_holder(array_addr);
    panic!(
        "write_barrier_from_array on {array_addr:#x} at index {index}: a minor collection \
         moved this array to {moved_to:#x} and its holder kept the pre-collection pointer \
         (holder named: {named})"
    );
}

/// Generalize `obj`'s cards before its items are permuted in place.
///
/// A move stores no new reference, so [`try_gc_write_barrier`] does not answer
/// for it: the referenced set is unchanged and only which card page holds each
/// pointer moves. A minor reaches a carded array through its dirty pages
/// alone, so a young pointer shifted into a clean page is not scanned.
// `dont_look_inside`: host hook dispatch, as for `try_gc_write_barrier`.
#[majit_macros::dont_look_inside]
pub extern "C" fn try_gc_write_barrier_before_move(obj: GCREF) {
    if let Some(f) = GC_WRITE_BARRIER_BEFORE_MOVE_HOOK.get() {
        f(obj);
    }
}

/// `llop.gc_writebarrier_before_copy(Bool, source, dest, source_start,
/// dest_start, length)` (`rgc.py` `ll_arraycopy`, `lloperation.py`).
/// Translated graphs see the llop; the native body dispatches to the active
/// collector. An unmanaged destination needs no barrier. A managed destination
/// with an unmanaged source declines the bulk form so the caller copies through
/// its ordinary per-item store.
#[majit_macros::jit_llop("gc_writebarrier_before_copy")]
#[inline(never)]
pub fn gc_writebarrier_before_copy(
    source: GCREF,
    dest: GCREF,
    source_start: i64,
    dest_start: i64,
    length: i64,
) -> bool {
    if !try_gc_owns_object(dest) {
        return true;
    }
    if !try_gc_owns_object(source) {
        return false;
    }
    majit_gc::gc_writebarrier_before_copy(
        majit_ir::GcRef(source as usize),
        majit_ir::GcRef(dest as usize),
        source_start as usize,
        dest_start as usize,
        length as usize,
    )
}

/// `llop.gc_writebarrier_before_move(array)` (`rgc.py` `ll_arraymove`,
/// `lloperation.py`). Translated graphs see the llop; the native body
/// asks the installed before-move hook.
#[majit_macros::jit_llop("gc_writebarrier_before_move")]
#[inline(never)]
pub fn gc_writebarrier_before_move(array: GCREF) {
    let _ = try_gc_write_barrier_before_move(array);
}

/// Run the active barrier for a pointer returned by a managed allocation
/// hook.  The backend may omit the general hybrid-heap ownership lookup.
/// TRACK-clear skip is valid here: the pointer is collector-owned.
#[inline]
#[majit_macros::dont_look_inside]
pub extern "C" fn try_gc_write_barrier_managed(obj: GCREF) {
    if obj.is_null() {
        return;
    }
    match GC_WRITE_BARRIER_MANAGED_HOOK.get() {
        Some(f) => {
            if write_barrier_flag_clear(obj) {
                return;
            }
            f(obj);
        }
        None => try_gc_write_barrier(obj),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The hook cells are process-global, and every allocator in this crate
    // reads them with no gate — `malloc_typed_managed`, `alloc_dict_object`,
    // `w_weakref_new`, `alloc_items_block_gc`,
    // `try_alloc_typed_items_block_nursery`, `alloc_rbigint_nursery_impl`, …
    // So from `register_*` until the matching `clear_*` an installed mock
    // answers *every* thread in this binary, and libtest runs the other tests
    // on their own threads concurrently. That shapes the mocks twice over:
    //
    //   * a mock must return memory the caller can build its object in.
    //     A synthetic pointer value took the process down:
    //     `try_alloc_typed_items_block_nursery` writes the capacity header
    //     through whatever the hook returns, so a concurrent
    //     `try_gc_alloc(tid, 24)` stored to address 0x18.
    //   * a mock must record its arguments per thread. A concurrent allocation
    //     calls the same mock with its own type id and size, and a shared cell
    //     would carry that call's values into the installing test's assertions.
    //
    // The lock below only serializes the installers against each other; that is
    // what keeps the "unregistered/cleared -> None/false" assertions sound.
    fn hook_test_guard() -> super::HookTestGuard {
        super::hook_test_guard()
    }

    /// What the mock allocator was last asked for on this thread, and what it
    /// handed back.
    #[derive(Clone, Copy)]
    struct MockCall {
        type_id: u32,
        payload_size: usize,
        ptr: GCREF,
    }

    thread_local! {
        static LAST_MOCK_CALL: std::cell::Cell<Option<MockCall>> =
            const { std::cell::Cell::new(None) };
    }

    fn last_mock_call() -> MockCall {
        LAST_MOCK_CALL
            .with(|cell| cell.get())
            .expect("the mock allocator was not invoked on this thread")
    }

    /// Alignment of the mock's blocks.
    ///
    /// `ItemsBlock` / `TypedItemsBlock` are the only payloads this crate hands
    /// back to `std::alloc::dealloc` (`dealloc_items_block` /
    /// `dealloc_typed_items_block`, reached here because no owns-object hook is
    /// installed), and both lead with a `usize` capacity header — so matching
    /// that alignment makes those frees exact instead of layout-mismatched.
    /// Every other payload routed through these hooks is a `repr(C)` struct of
    /// pointer / `usize` / `u64` / `f64` fields, which this covers too.
    const MOCK_ALIGN: usize = std::mem::align_of::<usize>();

    const _: () = assert!(MOCK_ALIGN == std::mem::align_of::<crate::object_array::ItemsBlock>());
    const _: () =
        assert!(MOCK_ALIGN == std::mem::align_of::<crate::object_array::TypedItemsBlock>());

    /// Real, zeroed memory of exactly `payload_size` bytes — what a GC
    /// allocator returns — or null when the request cannot be served, which is
    /// the failure [`GcAllocHookFn`] specifies. Reporting that faithfully is
    /// load-bearing: `RBigInt::lshift(i64::MAX)` asks for a block no allocator
    /// can hand out and expects `RBigIntError::Memory` back.
    ///
    /// A block whose caller does not free it stays leaked for the rest of the
    /// run, which is what the collector this stands in for would do with it.
    fn mock_alloc(payload_size: usize) -> GCREF {
        let Ok(layout) = std::alloc::Layout::from_size_align(payload_size.max(1), MOCK_ALIGN)
        else {
            return std::ptr::null_mut();
        };
        unsafe { std::alloc::alloc_zeroed(layout) as GCREF }
    }

    fn mock_hook(type_id: u32, payload_size: usize) -> GCREF {
        let ptr = mock_alloc(payload_size);
        LAST_MOCK_CALL.with(|cell| {
            cell.set(Some(MockCall {
                type_id,
                payload_size,
                ptr,
            }))
        });
        ptr
    }

    fn null_hook(_type_id: u32, _payload_size: usize) -> GCREF {
        std::ptr::null_mut()
    }

    unsafe fn nursery_placement_hook(
        type_id: u32,
        payload_size: usize,
        needs_write_barrier: *mut bool,
    ) -> GCREF {
        unsafe { *needs_write_barrier = false };
        mock_hook(type_id, payload_size)
    }

    #[test]
    fn hook_register_clear_and_unregistered() {
        let _hook_lock = hook_test_guard();
        clear_gc_alloc_hook();
        assert!(try_gc_alloc(1, 16).is_none());
        register_gc_alloc_hook(mock_hook);
        let ptr = try_gc_alloc(7, 24);
        let call = last_mock_call();
        assert_eq!(ptr, Some(call.ptr));
        assert_eq!(call.type_id, 7);
        assert_eq!(call.payload_size, 24);
        clear_gc_alloc_hook();
        assert!(try_gc_alloc(1, 8).is_none());
    }

    /// A hook installed under [`hook_test_guard`] is never read by another
    /// thread, also when the guard is taken while that thread is inside an
    /// allocation entry point.
    #[test]
    fn guarded_hook_is_never_read_by_another_thread() {
        let stop = std::sync::atomic::AtomicBool::new(false);
        let leaked = std::thread::scope(|scope| {
            let readers: Vec<_> = (0..2)
                .map(|_| {
                    scope.spawn(|| {
                        let mut leaked = 0usize;
                        while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                            leaked += usize::from(try_gc_alloc(1, 8).is_some());
                        }
                        leaked
                    })
                })
                .collect();
            for _ in 0..100_000 {
                let _hook_lock = hook_test_guard();
                register_gc_alloc_hook(null_hook);
            }
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
            readers
                .into_iter()
                .map(|reader| reader.join().expect("reader thread"))
                .sum::<usize>()
        });
        assert_eq!(leaked, 0, "another thread read a guarded hook");
    }

    #[test]
    fn hook_returning_null_propagates_some_null() {
        let _hook_lock = hook_test_guard();
        register_gc_alloc_hook(null_hook);
        let ptr = try_gc_alloc(1, 8);
        assert!(ptr.is_some());
        assert!(ptr.unwrap().is_null());
        clear_gc_alloc_hook();
    }

    #[test]
    fn outcome_separates_no_route_from_failure() {
        let mut probe = 0u8;
        assert_eq!(GcAllocOutcome::from_hook(None), GcAllocOutcome::NoRoute);
        assert_eq!(
            GcAllocOutcome::from_hook(Some(std::ptr::null_mut())),
            GcAllocOutcome::Failed
        );
        assert_eq!(
            GcAllocOutcome::from_hook(Some((&mut probe as *mut u8).cast())),
            GcAllocOutcome::Allocated((&mut probe as *mut u8).cast())
        );
    }

    #[test]
    fn only_no_route_returns_the_caller_to_its_raw_path() {
        // `allocated_or_abort` still aborts on `Failed`, so the surviving
        // `None` is the sole licence for a `malloc_raw` fallback there.
        assert!(GcAllocOutcome::NoRoute.allocated_or_abort(24).is_none());
        let mut probe = 0u8;
        assert_eq!(
            GcAllocOutcome::Allocated((&mut probe as *mut u8).cast()).allocated_or_abort(24),
            Some((&mut probe as *mut u8).cast())
        );
    }

    #[test]
    fn allocated_or_raise_failed_returns_none_after_storing_memory_error() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let _hook_lock = hook_test_guard();
        static PENDING: AtomicBool = AtomicBool::new(false);
        // `exc_data` belongs to the thread that raised: a parallel test's
        // allocation must not read this test's pending MemoryError.
        fn raise() {
            if hook_test_owner::hook_test_effects_visible() {
                PENDING.store(true, Ordering::SeqCst);
            }
        }
        fn occurred() -> bool {
            hook_test_owner::hook_test_effects_visible() && PENDING.load(Ordering::SeqCst)
        }
        PENDING.store(false, Ordering::SeqCst);
        majit_gc::set_active_raise_memory_error(Some(raise));
        majit_gc::set_active_exception_occurred(Some(occurred));
        assert!(GcAllocOutcome::Failed.allocated_or_raise().is_none());
        assert!(majit_gc::gc_alloc_failed_pending());
        // `exc_data` is not reset by a later malloc (`rpyexc_occurred`).
        assert!(GcAllocOutcome::NoRoute.allocated_or_raise().is_none());
        assert!(majit_gc::gc_alloc_failed_pending());
        PENDING.store(false, Ordering::SeqCst);
        assert!(!majit_gc::gc_alloc_failed_pending());
        majit_gc::set_active_raise_memory_error(None);
        majit_gc::set_active_exception_occurred(None);
    }

    #[test]
    fn installed_hook_returning_null_classifies_as_failure_not_no_route() {
        let _hook_lock = hook_test_guard();
        register_gc_alloc_hook(null_hook);
        let outcome = GcAllocOutcome::from_hook(try_gc_alloc(1, 8));
        clear_gc_alloc_hook();
        assert_eq!(outcome, GcAllocOutcome::Failed);
    }

    #[test]
    fn a_stable_allocation_with_no_hook_installed_still_answers_null() {
        // `NoRoute` is the one answer `try_gc_alloc_stable_raw` still hands
        // back without raising: nothing owns the heap, so each caller's own
        // `malloc_raw` path is the whole heap and taking it is correct.
        let _hook_lock = hook_test_guard();
        clear_gc_alloc_stable_hook();
        assert!(try_gc_alloc_stable(1, 8).is_none());
        assert!(try_gc_alloc_stable_raw(1, 8).is_null());
    }

    // Per-thread for the same reason the allocation record is: while these
    // hooks are installed, `try_gc_alloc_collecting`'s fallback pins and
    // unpins the caller's slot, and that runs on whichever thread allocates.
    thread_local! {
        static LAST_ROOT_PTR: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        static REMOVE_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    unsafe fn mock_add_root(slot: *mut GCREF) -> bool {
        LAST_ROOT_PTR.with(|cell| cell.set(slot as usize));
        true
    }
    fn mock_remove_root(slot: *mut GCREF) {
        let _ = slot;
        REMOVE_CALLS.with(|cell| cell.set(cell.get() + 1));
    }

    thread_local! {
        static LAST_WRITE_BARRIER: std::cell::Cell<usize> =
            const { std::cell::Cell::new(0) };
        static LAST_WRITE_BARRIER_FROM_ARRAY: std::cell::Cell<(usize, usize)> =
            const { std::cell::Cell::new((0, 0)) };
    }

    fn mock_write_barrier(obj: GCREF) {
        LAST_WRITE_BARRIER.with(|cell| cell.set(obj as usize));
    }

    fn mock_write_barrier_from_array(obj: GCREF, index: usize) {
        LAST_WRITE_BARRIER_FROM_ARRAY.with(|cell| cell.set((obj as usize, index)));
    }

    /// Stack stand-in for a headered old object. The alignment keeps the
    /// payload off a page start, where [`write_barrier_flag_clear`] does not
    /// read the header.
    #[repr(C, align(16))]
    struct HeaderedProbe {
        header: majit_gc::header::GcHeader,
        payload: usize,
    }

    impl HeaderedProbe {
        fn with_track_young() -> Self {
            Self {
                header: majit_gc::header::GcHeader::with_flags(
                    1,
                    majit_gc::GcFlags::GCFLAG_TRACK_YOUNG_PTRS,
                ),
                payload: 0,
            }
        }

        fn clear_track_young(&mut self) {
            self.header
                .clear_flag(majit_gc::GcFlags::GCFLAG_TRACK_YOUNG_PTRS);
        }

        fn gcref(&mut self) -> GCREF {
            (&mut self.payload as *mut usize) as GCREF
        }
    }

    static OWNED_PROBE_ADDR: std::sync::atomic::AtomicUsize =
        std::sync::atomic::AtomicUsize::new(0);

    fn mock_owns_probe(addr: usize) -> bool {
        addr == OWNED_PROBE_ADDR.load(std::sync::atomic::Ordering::Relaxed)
    }

    #[test]
    fn root_hooks_register_and_remove_round_trip() {
        let _hook_lock = hook_test_guard();
        clear_gc_root_hooks();
        let mut slot: GCREF = std::ptr::null_mut();
        assert!(!unsafe { try_gc_add_root(&mut slot as *mut GCREF) });
        assert!(!try_gc_remove_root(&mut slot as *mut GCREF));

        LAST_ROOT_PTR.with(|cell| cell.set(0));
        REMOVE_CALLS.with(|cell| cell.set(0));
        register_gc_root_hooks(mock_add_root, mock_remove_root);

        let slot_ptr = &mut slot as *mut GCREF;
        assert!(unsafe { try_gc_add_root(slot_ptr) });
        assert_eq!(LAST_ROOT_PTR.with(|cell| cell.get()), slot_ptr as usize);
        assert!(try_gc_remove_root(slot_ptr));
        assert_eq!(REMOVE_CALLS.with(|cell| cell.get()), 1);

        clear_gc_root_hooks();
        assert!(!unsafe { try_gc_add_root(slot_ptr) });
        assert!(!try_gc_remove_root(slot_ptr));
    }

    #[test]
    fn stable_hook_is_independent_from_nursery_hook() {
        let _hook_lock = hook_test_guard();
        clear_gc_alloc_hook();
        clear_gc_alloc_stable_hook();
        assert!(try_gc_alloc(1, 8).is_none());
        assert!(try_gc_alloc_stable(1, 8).is_none());

        register_gc_alloc_hook(mock_hook);
        // Stable hook still not installed.
        assert!(try_gc_alloc(1, 8).is_some());
        assert!(try_gc_alloc_stable(1, 8).is_none());

        register_gc_alloc_stable_hook(mock_hook);
        let ptr = try_gc_alloc_stable(3, 32);
        let call = last_mock_call();
        assert_eq!(ptr, Some(call.ptr));
        assert_eq!(call.type_id, 3);
        assert_eq!(call.payload_size, 32);

        clear_gc_alloc_hook();
        clear_gc_alloc_stable_hook();
    }

    #[test]
    fn no_collect_placement_hook_has_conservative_fallback() {
        let _hook_lock = hook_test_guard();
        clear_gc_alloc_hook();
        clear_gc_alloc_with_placement_hook();
        let mut needs_write_barrier = false;

        register_gc_alloc_hook(mock_hook);
        let result = try_gc_alloc_with_placement(7, 24, &mut needs_write_barrier);
        assert_eq!(result, Some(last_mock_call().ptr));
        assert!(needs_write_barrier);

        register_gc_alloc_with_placement_hook(nursery_placement_hook);
        let result = try_gc_alloc_with_placement(7, 24, &mut needs_write_barrier);
        assert_eq!(result, Some(last_mock_call().ptr));
        assert!(!needs_write_barrier);

        clear_gc_alloc_hook();
        clear_gc_alloc_with_placement_hook();
    }

    #[test]
    fn collecting_hook_uses_the_ordinary_allocator() {
        let _hook_lock = hook_test_guard();
        clear_gc_alloc_collecting_hook();
        assert!(try_gc_alloc_collecting(7, 24).is_none());
        register_gc_alloc_collecting_hook(mock_hook);
        let result = try_gc_alloc_collecting(7, 24);
        assert_eq!(result, Some(last_mock_call().ptr));
        clear_gc_alloc_collecting_hook();
    }

    #[test]
    fn direct_bump_registration_arms_and_custom_hook_disarms() {
        let _hook_lock = hook_test_guard();
        clear_gc_alloc_hook();
        clear_gc_alloc_with_placement_hook();
        clear_gc_alloc_collecting_hook();

        register_gc_alloc_hook_direct(mock_hook);
        assert!(GC_ALLOC_DIRECT_BUMP.load(std::sync::atomic::Ordering::Acquire));
        assert_eq!(try_gc_alloc(1, 8), Some(last_mock_call().ptr));

        register_gc_alloc_hook(mock_hook);
        assert!(!GC_ALLOC_DIRECT_BUMP.load(std::sync::atomic::Ordering::Acquire));

        register_gc_alloc_with_placement_hook_direct(nursery_placement_hook);
        assert!(GC_ALLOC_WITH_PLACEMENT_DIRECT_BUMP.load(std::sync::atomic::Ordering::Acquire));
        let mut wb = true;
        assert_eq!(
            try_gc_alloc_with_placement(1, 8, &mut wb),
            Some(last_mock_call().ptr)
        );
        assert!(!wb);
        register_gc_alloc_with_placement_hook(nursery_placement_hook);
        assert!(!GC_ALLOC_WITH_PLACEMENT_DIRECT_BUMP.load(std::sync::atomic::Ordering::Acquire));

        register_gc_alloc_collecting_hook_direct(mock_hook);
        assert!(GC_ALLOC_COLLECTING_DIRECT_BUMP.load(std::sync::atomic::Ordering::Acquire));
        assert_eq!(try_gc_alloc_collecting(1, 8), Some(last_mock_call().ptr));
        register_gc_alloc_collecting_hook(mock_hook);
        assert!(!GC_ALLOC_COLLECTING_DIRECT_BUMP.load(std::sync::atomic::Ordering::Acquire));

        clear_gc_alloc_hook();
        clear_gc_alloc_with_placement_hook();
        clear_gc_alloc_collecting_hook();
    }

    #[test]
    fn write_barrier_hook_registers_invokes_and_clears() {
        let _hook_lock = hook_test_guard();
        clear_gc_write_barrier_hook();
        clear_gc_write_barrier_from_array_hook();
        let mut probe = HeaderedProbe::with_track_young();
        let obj = probe.gcref();
        LAST_WRITE_BARRIER.with(|cell| cell.set(0));
        LAST_WRITE_BARRIER_FROM_ARRAY.with(|cell| cell.set((0, 0)));
        try_gc_write_barrier(obj);
        try_gc_write_barrier_from_array(obj, 0);
        assert_eq!(LAST_WRITE_BARRIER.with(|cell| cell.get()), 0);
        assert_eq!(
            LAST_WRITE_BARRIER_FROM_ARRAY.with(|cell| cell.get()),
            (0, 0)
        );

        register_gc_write_barrier_hook(mock_write_barrier);
        register_gc_write_barrier_from_array_hook(mock_write_barrier_from_array);
        // Per-thread last-call cells, not a process-global counter: the
        // write-barrier hook cell is process-global and its many ungated
        // production callers (list / tuple / dict / descriptor / …) fire
        // the same hook from concurrent tests.
        LAST_WRITE_BARRIER.with(|cell| cell.set(0));
        LAST_WRITE_BARRIER_FROM_ARRAY.with(|cell| cell.set((0, 0)));
        try_gc_write_barrier(obj);
        assert_eq!(LAST_WRITE_BARRIER.with(|cell| cell.get()), obj as usize);
        LAST_WRITE_BARRIER.with(|cell| cell.set(0));
        try_gc_write_barrier_from_array(obj, 3);
        // No owns-object hook: the array form falls back to the plain barrier.
        assert_eq!(LAST_WRITE_BARRIER.with(|cell| cell.get()), obj as usize);
        assert_eq!(
            LAST_WRITE_BARRIER_FROM_ARRAY.with(|cell| cell.get()),
            (0, 0)
        );

        clear_gc_write_barrier_hook();
        clear_gc_write_barrier_from_array_hook();
        LAST_WRITE_BARRIER.with(|cell| cell.set(0));
        LAST_WRITE_BARRIER_FROM_ARRAY.with(|cell| cell.set((0, 0)));
        try_gc_write_barrier(obj);
        try_gc_write_barrier_from_array(obj, 3);
        assert_eq!(LAST_WRITE_BARRIER.with(|cell| cell.get()), 0);
        assert_eq!(
            LAST_WRITE_BARRIER_FROM_ARRAY.with(|cell| cell.get()),
            (0, 0)
        );
    }

    #[test]
    fn write_barrier_from_array_hook_registers_invokes_and_clears() {
        let _hook_lock = hook_test_guard();
        clear_gc_write_barrier_hook();
        clear_gc_write_barrier_from_array_hook();
        clear_gc_owns_object_hook();
        let mut probe = HeaderedProbe::with_track_young();
        let obj = probe.gcref();
        OWNED_PROBE_ADDR.store(obj as usize, std::sync::atomic::Ordering::Relaxed);
        let mut unowned_probe = HeaderedProbe::with_track_young();
        let unowned = unowned_probe.gcref();
        LAST_WRITE_BARRIER_FROM_ARRAY.with(|cell| cell.set((0, 0)));
        try_gc_write_barrier_from_array(obj, 0);
        assert_eq!(
            LAST_WRITE_BARRIER_FROM_ARRAY.with(|cell| cell.get()),
            (0, 0)
        );

        register_gc_write_barrier_from_array_hook(mock_write_barrier_from_array);
        register_gc_owns_object_hook(mock_owns_probe);
        LAST_WRITE_BARRIER_FROM_ARRAY.with(|cell| cell.set((0, 0)));
        try_gc_write_barrier_from_array(obj, 3);
        assert_eq!(
            LAST_WRITE_BARRIER_FROM_ARRAY.with(|cell| cell.get()),
            (obj as usize, 3)
        );
        // Not collector-owned, so the array form is not taken. The plain
        // hook is also unregistered.
        LAST_WRITE_BARRIER.with(|cell| cell.set(0));
        LAST_WRITE_BARRIER_FROM_ARRAY.with(|cell| cell.set((0, 0)));
        try_gc_write_barrier_from_array(unowned, 3);
        assert_eq!(LAST_WRITE_BARRIER.with(|cell| cell.get()), 0);
        assert_eq!(
            LAST_WRITE_BARRIER_FROM_ARRAY.with(|cell| cell.get()),
            (0, 0)
        );

        register_gc_write_barrier_hook(mock_write_barrier);
        LAST_WRITE_BARRIER.with(|cell| cell.set(0));
        try_gc_write_barrier_from_array(unowned, 3);
        assert_eq!(LAST_WRITE_BARRIER.with(|cell| cell.get()), unowned as usize);

        // A clear bit answers before either hook, owned or not.
        probe.clear_track_young();
        unowned_probe.clear_track_young();
        LAST_WRITE_BARRIER.with(|cell| cell.set(0));
        LAST_WRITE_BARRIER_FROM_ARRAY.with(|cell| cell.set((0, 0)));
        for clear in [obj, unowned] {
            try_gc_write_barrier(clear);
            try_gc_write_barrier_from_array(clear, 3);
        }
        assert_eq!(LAST_WRITE_BARRIER.with(|cell| cell.get()), 0);
        assert_eq!(
            LAST_WRITE_BARRIER_FROM_ARRAY.with(|cell| cell.get()),
            (0, 0)
        );

        clear_gc_write_barrier_from_array_hook();
        clear_gc_write_barrier_hook();
        clear_gc_owns_object_hook();
        LAST_WRITE_BARRIER_FROM_ARRAY.with(|cell| cell.set((0, 0)));
        try_gc_write_barrier_from_array(obj, 3);
        assert_eq!(
            LAST_WRITE_BARRIER_FROM_ARRAY.with(|cell| cell.get()),
            (0, 0)
        );
    }

    #[test]
    fn gc_identityhash_is_mangle_of_gc_id() {
        let addr = 0x1234_0000i64;
        assert_eq!(_ll_1_gc_id(addr), gc_id(addr as usize) as i64);
        assert_eq!(
            _ll_1_gc_identityhash(addr),
            gc_identityhash(addr as usize) as i64
        );
        assert_eq!(
            _ll_1_gc_identityhash(addr),
            majit_gc::mangle_hash(_ll_1_gc_id(addr) as isize) as i64
        );
        assert_ne!(_ll_1_gc_identityhash(addr), _ll_1_gc_id(addr));
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_object__gc_hook.rs"
    ));
}
