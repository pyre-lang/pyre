//! Generic GC-managed boxes for host-owned storage containers.
//!
//! This is the storage-container generalization of the established raw
//! `BigInt` box in `longobject.rs`: [`crate::longobject::BIGINT_PAYLOAD_SIZE`],
//! [`crate::longobject::bigint_destructor`], and
//! [`crate::longobject::alloc_bigint_stable`].

/// Allocate `value` inside a GC-managed, non-moving old-gen box tagged `tid`.
///
/// The box layout is `[GcHeader | T]`, so the returned `*mut T` points at the
/// payload exactly as [`crate::lltype::malloc`] would. This makes it a
/// drop-in replacement at storage-box construction sites. The GC sweep
/// reclaims the box and runs the registered drop-glue destructor (see
/// [`storage_box_destructor`]), so the caller must not use `Box::from_raw` for
/// a GC-managed result.
///
/// The payload size registered in the matching `TypeInfo` must be exactly
/// `size_of::<T>()`, mirroring `longobject.rs`'s `BIGINT_PAYLOAD_SIZE` invariant.
///
/// Allocation uses [`crate::gc_hook::try_gc_alloc_stable_raw`] because storage
/// containers are self-mutating: their methods re-derive `self` from a raw
/// pointer across allocating calls, so the box address must remain stable. This
/// is the same non-moving rule used by
/// [`crate::longobject::alloc_bigint_stable`] and mapdict storage.
///
/// When `tid == 0` or no GC hook is installed (unit tests and pre-init), this
/// falls back to [`crate::lltype::malloc`], a host block with a zeroed header.
/// Nothing sweeps that block; an owner that frees it uses
/// [`dealloc_host_storage_box`].
// `specialize:argtype(0)` (`specialize.py` `specialize_argtype`) gives each
// payload shape its own residual graph. The call stays residual.
#[majit_macros::specialize_argtype(0)]
#[majit_macros::dont_look_inside]
#[inline(never)]
pub fn gc_alloc_storage_box<T: 'static>(value: T, tid: u32) -> *mut T {
    if tid != 0 {
        let raw = crate::gc_hook::try_gc_alloc_stable_raw(tid, std::mem::size_of::<T>());
        if !raw.is_null() {
            unsafe {
                std::ptr::write(raw as *mut T, value);
            }
            // The payload write is a store into an old-gen box. During MARKING
            // `oldgen_birth_flags` allocates it VISITED (black), so a filled
            // table (dict `copy`, `switch_to_object_strategy` refill) can
            // already hold white children. `write_barrier` /
            // `remember_young_pointer` re-greys the box
            // (`_add_to_more_objects_to_trace_if_black`).
            crate::gc_hook::try_gc_write_barrier_managed(raw);
            return raw as *mut T;
        }
        if crate::gc_hook::gc_alloc_failed_pending() {
            // Wide callers have no error channel; a refused request aborts as `alloc_co_consts_array`.
            crate::gc_hook::gc_alloc_failed(std::mem::size_of::<T>());
        }
    }
    crate::lltype::malloc(value)
}

/// [`gc_alloc_storage_box`] born young: `malloc_fixed_or_varsize_nonmovable`
/// (`external_malloc(..., alloc_young=True)`).
///
/// The box keeps the non-moving address the self-mutating rule needs, but a
/// minor collection frees it once nothing reaches it, instead of the next
/// major.  A dict's `dicttable` and the type's name string are nursery
/// objects upstream, so a program that builds and drops a class or a dict
/// gives the whole graph back on the next minor.  The caller owes the box a
/// root until it is stored into a traced object, and the store takes the
/// holder's `setfield_gc` barrier when the holder is old.
///
/// `value` is built on the Rust stack before the birth, so the entry is the
/// no-collect twin of `external_malloc`: a collection run inside the malloc
/// would leave the payload's own references stale.  A refused young birth
/// (`MAJIT_GC_YOUNG_RAWMALLOC=0`) is born old instead, and the barrier after
/// the write keeps a filled table's children reachable in that case; it is a
/// no-op on a young header.
// `specialize:argtype(0)` (`specialize.py` `specialize_argtype`) gives each
// payload shape its own residual graph, matching [`gc_alloc_storage_box`].
// Charon extracts with `monomorphize: false`, so a generic body without
// trait clauses is one unspecialized graph; the hint is what splits it.
#[majit_macros::specialize_argtype(0)]
#[majit_macros::dont_look_inside]
#[inline(never)]
pub fn gc_alloc_young_storage_box<T: 'static>(value: T, tid: u32) -> *mut T {
    if tid != 0 {
        let raw = crate::gc_hook::try_gc_alloc_young_nonmoving_no_collect_raw(
            tid,
            std::mem::size_of::<T>(),
        );
        if !raw.is_null() {
            unsafe {
                std::ptr::write(raw as *mut T, value);
            }
            crate::gc_hook::try_gc_write_barrier_managed(raw);
            return raw as *mut T;
        }
        if crate::gc_hook::gc_alloc_failed_pending() {
            // Wide callers have no error channel; a refused request aborts as `alloc_co_consts_array`.
            crate::gc_hook::gc_alloc_failed(std::mem::size_of::<T>());
        }
    }
    crate::lltype::malloc(value)
}

/// [`gc_alloc_storage_box`] born in the nursery: `malloc_fixedsize`
/// (`incminimark.py`).
///
/// The box is a no-collect nursery bump via [`crate::gc_hook::try_gc_alloc`].
/// It can move at the next minor collection; the caller owes every live
/// handle a root across a later collecting call and reloads it afterwards.
/// A nursery-full request may spill old-gen; the barrier after the payload
/// write covers that placement. Same tid-0 / no-hook
/// [`crate::lltype::malloc`] fallback and failed-request abort as
/// [`gc_alloc_storage_box`].
// `specialize:argtype(0)` (`specialize.py` `specialize_argtype`) gives each
// payload shape its own residual graph, matching [`gc_alloc_storage_box`].
#[majit_macros::specialize_argtype(0)]
#[majit_macros::dont_look_inside]
#[inline(never)]
pub fn gc_alloc_nursery_storage_box<T: 'static>(value: T, tid: u32) -> *mut T {
    if tid != 0 {
        let raw = crate::gc_hook::GcAllocOutcome::from_hook(crate::gc_hook::try_gc_alloc(
            tid,
            std::mem::size_of::<T>(),
        ))
        .allocated_or_raise()
        .unwrap_or(core::ptr::null_mut());
        if !raw.is_null() {
            unsafe {
                std::ptr::write(raw as *mut T, value);
            }
            crate::gc_hook::try_gc_write_barrier_managed(raw);
            return raw as *mut T;
        }
        if crate::gc_hook::gc_alloc_failed_pending() {
            crate::gc_hook::gc_alloc_failed(std::mem::size_of::<T>());
        }
    }
    crate::lltype::malloc(value)
}

/// Host fallback matching [`crate::lltype::malloc_raw`] ownership
/// (`Box::from_raw` of `Layout::new::<T>()`). The payload is zeroed in
/// place; `T` is not an argument.
#[inline(always)]
pub fn malloc_raw_zeroed<T>() -> *mut T {
    let layout = std::alloc::Layout::new::<T>();
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    if ptr.is_null() {
        std::alloc::handle_alloc_error(layout);
    }
    ptr as *mut T
}

/// Host fallback for a managed birth that returned null: a zeroed payload
/// behind a zeroed `GcHeader`. A refused managed request
/// (`gc_alloc_failed_pending`) is not a licence for the host allocator: it
/// aborts through `gc_alloc_failed`, like [`gc_alloc_young_storage_box`].
///
/// Kept `dont_look_inside` like [`gc_alloc_young_storage_box`] so
/// `get_empty_storage` helpers stay blocker-free on their `raw.is_null()`
/// branch (`dictmultiobject.py` `get_empty_storage` / `rordereddict.py` `ll_newdict`).
#[majit_macros::dont_look_inside]
#[inline(never)]
pub fn malloc_zeroed_unless_gc_failed_bytes(size: usize, align: usize) -> *mut u8 {
    if crate::gc_hook::gc_alloc_failed_pending() {
        crate::gc_hook::gc_alloc_failed(size);
    }
    let layout = std::alloc::Layout::from_size_align(size, align)
        .expect("malloc_zeroed_unless_gc_failed_bytes: invalid layout");
    let ptr = majit_gc::header::alloc_zeroed_with_gc_header(layout);
    if ptr.is_null() {
        std::alloc::handle_alloc_error(layout);
    }
    ptr
}

/// Free a host storage box ([`gc_alloc_storage_box`]'s no-collector
/// fallback), running the payload's drop glue.
///
/// # Safety
/// `storage` must be a live [`crate::lltype::malloc`] result that no
/// collector owns, and must not be used afterwards.
pub unsafe fn dealloc_host_storage_box<T>(storage: *mut T) {
    unsafe {
        std::ptr::drop_in_place(storage);
        majit_gc::header::dealloc_with_gc_header(
            storage as *mut u8,
            std::alloc::Layout::new::<T>(),
        );
    }
}

/// GC-sweep destructor for a storage box built by
/// [`gc_alloc_storage_box::<T>`].
///
/// Runs `T`'s drop glue in place, reclaiming the container's owned heap buffer.
/// This is the generic form of `longobject.rs`'s
/// [`crate::longobject::bigint_destructor`], registered through
/// `TypeInfo::with_destructor` (or composed with a custom trace).
///
/// # Safety
///
/// `addr` must point at a live `T` payload allocated by
/// [`gc_alloc_storage_box::<T>`]. The collector must invoke this exactly once.
pub unsafe fn storage_box_destructor<T: 'static>(addr: usize) {
    unsafe { std::ptr::drop_in_place(addr as *mut T) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    thread_local! {
        static DROP_COUNT: Cell<usize> = const { Cell::new(0) };
    }

    struct DropProbe(u32);

    impl Drop for DropProbe {
        fn drop(&mut self) {
            DROP_COUNT.with(|count| count.set(count.get() + 1));
        }
    }

    #[test]
    fn raw_fallback_round_trips_and_destructor_runs_drop_glue_once() {
        DROP_COUNT.with(|count| count.set(0));

        let storage = gc_alloc_storage_box(DropProbe(42), 0);
        assert!(!storage.is_null());
        unsafe {
            assert_eq!((*storage).0, 42);
            storage_box_destructor::<DropProbe>(storage as usize);

            // `tid == 0` guarantees the host fallback, so reclaim the
            // allocation without running the already-invoked drop glue again.
            majit_gc::header::dealloc_with_gc_header(
                storage as *mut u8,
                std::alloc::Layout::new::<DropProbe>(),
            );
        }

        DROP_COUNT.with(|count| assert_eq!(count.get(), 1));
    }

    #[test]
    fn host_fallbacks_carry_a_zeroed_header() {
        DROP_COUNT.with(|count| count.set(0));
        let header = |p: usize| unsafe { (*majit_gc::header::header_of(p)).tid_and_flags };
        for birth in [
            gc_alloc_storage_box::<DropProbe>,
            gc_alloc_young_storage_box::<DropProbe>,
            gc_alloc_nursery_storage_box::<DropProbe>,
        ] {
            let storage = birth(DropProbe(7), 0);
            assert_eq!(header(storage as usize), 0);
            unsafe { dealloc_host_storage_box(storage) };
        }
        DROP_COUNT.with(|count| assert_eq!(count.get(), 3));

        for size in [0, 24] {
            let raw = malloc_zeroed_unless_gc_failed_bytes(size, 8);
            assert_eq!(header(raw as usize), 0);
            unsafe {
                assert!(
                    std::slice::from_raw_parts(raw, size)
                        .iter()
                        .all(|b| *b == 0)
                );
                let layout = std::alloc::Layout::from_size_align(size, 8).unwrap();
                majit_gc::header::dealloc_with_gc_header(raw, layout);
            }
        }
    }

    #[test]
    fn malloc_raw_zeroed_is_box_from_raw_compatible() {
        let storage = malloc_raw_zeroed::<u64>();
        assert!(!storage.is_null());
        unsafe {
            assert_eq!(*storage, 0);
            *storage = 7;
            assert_eq!(*storage, 7);
            drop(Box::from_raw(storage));
        }
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_object__gc_storage.rs"
    ));
}
