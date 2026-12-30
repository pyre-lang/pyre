//! `gil.py` `GILThreadLocals.gil_ready`.
//!
//! `_immutable_fields_ = ['gil_ready?']`. The word stays 0 until
//! `setup_threads` publishes it, and it never returns to 0. Publishing
//! invalidates loops that folded the zero.
//!
//! `gil_disabled?` has no upstream field: PyPy always has the GIL, which makes
//! each list, set or cell operation indivisible. `setup_threads` publishes it
//! only in a process that runs without the GIL. The object locks
//! ([`crate::objlock`]) read it, so a process that has the GIL takes no object
//! lock and its traces record none, whether or not it has threads.
//!
//! Each word is a plain `static mut` field, not an atomic. A traced
//! `Atomic::load` does not lower (`Acquire` drops the function;
//! `Relaxed` aliases the load to the atomic object), and an immutable
//! `static` folds to its initializer.
//!
//! The hidden `mutate_gil_ready` field lives on this STRUCT
//! (`rclass.py InstanceRepr._setup_repr` / `quasiimmut.py
//! get_mutate_field_name`).

use std::sync::Arc;

/// Process-wide cell. `repr(C)` pins `gil_ready` at offset 0 / 8 bytes /
/// `Int` and each hidden watcher immediately after its word.
#[repr(C)]
#[majit_macros::jit_immutable_fields("gil_ready?", "gil_disabled?")]
pub struct GilReadyState {
    /// 0 until the first `setup_threads`, then 1.
    pub gil_ready: i64,
    /// Hidden `mutate_gil_ready` for the field spelled `gil_ready?`.
    pub mutate_gil_ready: std::sync::atomic::AtomicPtr<crate::quasiimmut::QuasiImmut>,
    pub mutate_gil_ready_lock: std::sync::atomic::AtomicPtr<crate::quasiimmut::QuasiImmutLock>,
    /// 0 until the first `setup_threads` of a process without the GIL, then 1.
    pub gil_disabled: i64,
    /// Hidden `mutate_gil_disabled` for the field spelled `gil_disabled?`.
    pub mutate_gil_disabled: std::sync::atomic::AtomicPtr<crate::quasiimmut::QuasiImmut>,
    pub mutate_gil_disabled_lock: std::sync::atomic::AtomicPtr<crate::quasiimmut::QuasiImmutLock>,
}

crate::quasi_immut_words!(GilReadyState, mutate_gil_ready, mutate_gil_ready_lock);
crate::quasi_immut_words!(GilReadyState, mutate_gil_disabled, mutate_gil_disabled_lock);

/// Host `GilReadyState` is the process-wide `static mut` cell, never a GC object.
/// `rclass.py getgcflavor` / `classdesc.py ClassDesc.get_param` read `_alloc_flavor_`.
#[doc(hidden)]
#[allow(non_upper_case_globals)]
pub const _alloc_flavor_GilReadyState: &str = "raw";

impl GilReadyState {
    #[inline]
    pub fn mutate_gil_ready(&self) -> crate::quasiimmut::QuasiImmutField<'_> {
        crate::quasiimmut::QuasiImmutField::new(&self.mutate_gil_ready, &self.mutate_gil_ready_lock)
    }

    #[inline]
    pub fn mutate_gil_disabled(&self) -> crate::quasiimmut::QuasiImmutField<'_> {
        crate::quasiimmut::QuasiImmutField::new(
            &self.mutate_gil_disabled,
            &self.mutate_gil_disabled_lock,
        )
    }
}

const _: () = assert!(std::mem::offset_of!(GilReadyState, gil_ready) == 0);
const _: () = assert!(std::mem::offset_of!(GilReadyState, mutate_gil_ready) == 8);
const _: () = assert!(
    std::mem::offset_of!(GilReadyState, gil_disabled) == 8 + 2 * std::mem::size_of::<usize>()
);
const _: () =
    assert!(std::mem::size_of::<GilReadyState>() == 2 * (8 + 2 * std::mem::size_of::<usize>()));

/// `static mut` so a translated read is a field load of the live cell,
/// not the initializer folded into the flow graph.
pub static mut GIL_READY_STATE: GilReadyState = GilReadyState {
    gil_ready: 0,
    mutate_gil_ready: crate::quasiimmut::null_mutate_word(),
    mutate_gil_ready_lock: crate::quasiimmut::null_mutate_lock(),
    gil_disabled: 0,
    mutate_gil_disabled: crate::quasiimmut::null_mutate_word(),
    mutate_gil_disabled_lock: crate::quasiimmut::null_mutate_lock(),
};

/// `quasiimmut.py get_current_qmut_instance` for `GILThreadLocals.gil_ready`.
pub fn gil_ready_current_qmut() -> Arc<crate::quasiimmut::QuasiImmut> {
    // Raw place: edition 2024 rejects a reference to `static mut`.
    // SAFETY: same single-writer protocol as [`gil_ready_word`].
    unsafe {
        (*(&raw const GIL_READY_STATE))
            .mutate_gil_ready()
            .get_current_qmut_instance()
    }
}

/// `quasiimmut.py get_current_qmut_instance` for `gil_disabled`.
pub fn gil_disabled_current_qmut() -> Arc<crate::quasiimmut::QuasiImmut> {
    // SAFETY: as in [`gil_ready_current_qmut`].
    unsafe {
        (*(&raw const GIL_READY_STATE))
            .mutate_gil_disabled()
            .get_current_qmut_instance()
    }
}

/// Plain field read of [`GIL_READY_STATE`]. Not `dont_look_inside`.
///
/// `#[inline(never)]` keeps this body in its own flow graph. A lowering
/// failure then residualizes one leaf call instead of dropping the caller.
#[inline(never)]
pub fn gil_ready_word() -> i64 {
    // Raw place copy: edition 2024 rejects a reference to `static mut`.
    // SAFETY: the cell is published once, from 0 to 1, before any other
    // thread exists (`setup_threads` runs on the parent before `spawn`).
    // After that the word is only read.
    unsafe { GIL_READY_STATE.gil_ready }
}

/// Whether mutators can run at the same time: the process has started a
/// thread and runs without the GIL. Same shape as [`gil_ready_word`].
#[inline(never)]
pub fn gil_disabled_word() -> i64 {
    // SAFETY: as in [`gil_ready_word`]; `setup_threads` publishes both words.
    unsafe { GIL_READY_STATE.gil_disabled }
}

#[inline]
pub fn gil_ready_is_set() -> bool {
    gil_ready_word() != 0
}

/// `gil.py setup_threads` publishes the flag only after `rgil.allocate`.
/// Invalidate first, then store, so a loop that folded the zero fails its
/// `GUARD_NOT_INVALIDATED` before any other thread observes 1.
pub fn publish_gil_ready() {
    // SAFETY: same single-writer protocol as [`gil_ready_word`]. The
    // watcher lock is held across the store. `&raw mut` is the edition-2024
    // place for a `static mut` field.
    unsafe {
        let state = &raw mut GIL_READY_STATE;
        crate::quasi_immut_store!((*state).mutate_gil_ready() =>
            (*state).gil_ready = 1;
        );
    }
}

/// `setup_threads` of a process without the GIL publishes this before
/// [`publish_gil_ready`]. Same store protocol.
pub fn publish_gil_disabled() {
    // SAFETY: as in [`publish_gil_ready`].
    unsafe {
        let state = &raw mut GIL_READY_STATE;
        crate::quasi_immut_store!((*state).mutate_gil_disabled() =>
            (*state).gil_disabled = 1;
        );
    }
}

/// Serializes test publishes of the process-global words.
#[cfg(test)]
static GIL_READY_TEST_LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

/// Take [`GIL_READY_TEST_LOCK`] around [`publish_gil_disabled`].
#[cfg(test)]
pub(crate) fn publish_gil_disabled_for_test() {
    let _guard = GIL_READY_TEST_LOCK.lock();
    publish_gil_disabled();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mutate_gil_ready_offset_lands_on_the_static_field() {
        let state = &raw const GIL_READY_STATE;
        // Field projection of `static mut` is a mutable-static place.
        let mutate = unsafe { &raw const GIL_READY_STATE.mutate_gil_ready };
        let via = (state as *const u8)
            .wrapping_add(std::mem::offset_of!(GilReadyState, mutate_gil_ready));
        assert_eq!(via, mutate as *const u8);
    }

    /// `publish_gil_ready` unlinks the instance `gil_ready_current_qmut`
    /// handed out (`quasiimmut.py make_invalidation_function._invalidate_now`).
    /// The word is never reset, as in production.
    #[test]
    fn publish_gil_ready_invalidates_the_current_qmut() {
        let _guard = super::GIL_READY_TEST_LOCK.lock();
        let recorded = gil_ready_current_qmut();
        assert!(recorded.is_current());
        publish_gil_ready();
        assert!(!recorded.is_current());
        assert_eq!(gil_ready_word(), 1);
    }

    /// Each word has its own watcher: publishing one leaves the other's
    /// instance current.
    #[test]
    fn publish_gil_disabled_invalidates_only_its_own_qmut() {
        let _guard = super::GIL_READY_TEST_LOCK.lock();
        let ready = gil_ready_current_qmut();
        let disabled = gil_disabled_current_qmut();
        publish_gil_disabled();
        assert!(!disabled.is_current());
        assert!(ready.is_current());
        assert_eq!(gil_disabled_word(), 1);
    }
}
