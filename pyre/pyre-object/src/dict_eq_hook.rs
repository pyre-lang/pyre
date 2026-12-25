//! Residual str/identity helpers and per-thread callback-free probe state.
//!
//! Object-key `eq_w` / `hash_w` live on each custom table
//! (`rordereddict.py` `get_ll_dict` `fnkeyeq` / `fnkeyhash`, stored in
//! [`crate::dictmultiobject::ObjectKeyBuildHasher`]). The process-global
//! factory default is [`crate::dict_callbacks::InterpreterObjectCallbacks`].
//!
//! [`has_hash_str_hook`] / [`hash_str_hooked`] / [`try_hash_str`] and
//! [`has_compares_by_identity_hook`] / [`compares_by_identity_hooked`] /
//! [`try_compares_by_identity`] are JIT-published residual helpers that
//! read that registry.
//!
//! [`CALLBACK_FREE_PROBE`] / [`CALLBACK_FREE_PROBE_BROKEN`] are per-thread
//! transient probe state (a probe in progress on the current thread), not
//! a registry.

use crate::PyObjectRef;
use std::cell::Cell;

/// `unicodeobject.py W_UnicodeObject.descr_hash` digest computed directly
/// from a key's WTF-8 bytes, with no intervening `W_UnicodeObject`.  Lets a
/// str-keyed dict GET probe (`getitem_str`) land in the same bucket an
/// `object_key_for(w_str_new(key))` would, without materializing the
/// throwaway str — matching PyPy's string-strategy `getitem_str`
/// (`dictmultiobject.py`), which hashes the raw RPython str.
/// `ptr`/`len` describe a valid WTF-8 range for the duration of the call;
/// the `(ptr, len)` ABI keeps the residual fnaddr FFI-clean (a `&[u8]` fat
/// pointer is not).  Str hashing never fails, so there is no error channel.
pub type HashStrHookFn = unsafe fn(ptr: *const u8, len: usize) -> i64;

/// `pypy/objspace/std/typeobject.py compares_by_identity
/// W_TypeObject.compares_by_identity` trampoline.  Walks the type's
/// MRO via `lookup_in_type('__eq__')` / `('__hash__')` and compares
/// against the object-default to decide if identity comparison is
/// observable-equivalent.  Updates the type's
/// `compares_by_identity_status` cache slot.
pub type ComparesByIdentityHookFn = unsafe fn(w_type: PyObjectRef) -> bool;

thread_local! {
    /// Per-thread transient probe state (a probe in progress on the current
    /// thread), not a registry. Set while a bucket probe runs on the
    /// callback-free fast path. `dict_keys_equal` then answers from its
    /// builtin type ladder alone and never enters `space.eq_w`, so no user
    /// code observes or mutates the container mid-probe.
    static CALLBACK_FREE_PROBE: Cell<bool> = const { Cell::new(false) };
    /// Raised by `dict_keys_equal` when a comparison inside a callback-free
    /// probe would have needed `space.eq_w`.  The probe's result is then
    /// meaningless and the caller re-runs the operation on the path that
    /// tolerates a re-entrant callback.
    static CALLBACK_FREE_PROBE_BROKEN: Cell<bool> = const { Cell::new(false) };
}

/// Enter a callback-free probe.  Clears the broken flag so
/// [`end_callback_free_probe`] reports only this probe's comparisons.
#[majit_macros::dont_look_inside]
pub extern "C" fn begin_callback_free_probe() {
    CALLBACK_FREE_PROBE.with(|cell| cell.set(true));
    CALLBACK_FREE_PROBE_BROKEN.with(|cell| cell.set(false));
}

/// Leave a callback-free probe, returning `true` when a comparison needed
/// `space.eq_w` and the probe's result must therefore be discarded.
#[majit_macros::dont_look_inside]
pub extern "C" fn end_callback_free_probe() -> bool {
    CALLBACK_FREE_PROBE.with(|cell| cell.set(false));
    CALLBACK_FREE_PROBE_BROKEN.with(|cell| cell.replace(false))
}

/// True while a callback-free probe is in progress.
#[majit_macros::dont_look_inside]
pub extern "C" fn callback_free_probe_active() -> bool {
    CALLBACK_FREE_PROBE.with(|cell| cell.get())
}

/// True once a comparison in the current callback-free probe hit a key pair
/// the builtin ladder cannot decide.  Read mid-probe by callers that mutate
/// only after a clean lookup.
#[majit_macros::dont_look_inside]
pub extern "C" fn callback_free_probe_broken() -> bool {
    CALLBACK_FREE_PROBE_BROKEN.with(|cell| cell.get())
}

/// Record that the current callback-free probe reached a comparison the
/// builtin ladder cannot decide.
#[majit_macros::dont_look_inside]
pub extern "C" fn break_callback_free_probe() {
    CALLBACK_FREE_PROBE_BROKEN.with(|cell| cell.set(true));
}

fn hash_str_fn() -> Option<HashStrHookFn> {
    #[cfg(test)]
    {
        crate::dict_callbacks::test_object_callback_slots().and_then(|s| s.hash_str)
    }
    #[cfg(not(test))]
    {
        crate::dict_callbacks::interpreter_hash_str()
    }
}

fn compares_by_identity_fn() -> Option<ComparesByIdentityHookFn> {
    #[cfg(test)]
    {
        crate::dict_callbacks::test_object_callback_slots().and_then(|s| s.compares_by_identity)
    }
    #[cfg(not(test))]
    {
        crate::dict_callbacks::interpreter_compares_by_identity()
    }
}

/// True when a `hash_str` callback is installed (`dict_callbacks` registry,
/// or the test-only owner guard).
/// Boot installs the callback once, before any trace, so the answer is a
/// constant of the running process (`dict_callbacks::interpreter_callbacks`).
#[majit_macros::elidable_cannot_raise]
pub extern "C" fn has_hash_str_hook() -> bool {
    hash_str_fn().is_some()
}

/// Invoke the installed `hash_str` callback; returns 0 when none is installed —
/// gate with [`has_hash_str_hook`] (the [`try_hash_str`] wrapper does).
/// `ptr`/`len` must describe a valid WTF-8 byte range (a zero-length range
/// with a dangling-but-aligned `ptr` is fine).
#[majit_macros::dont_look_inside]
#[expect(
    clippy::not_unsafe_ptr_arg_deref,
    reason = "PyObjectRef is a GC-managed VM handle whose validity is established at the interpreter boundary; this item is the safe object-space facade"
)]
pub extern "C" fn hash_str_hooked(ptr: *const u8, len: usize) -> i64 {
    match hash_str_fn() {
        Some(f) => unsafe { f(ptr, len) },
        None => 0,
    }
}

/// [`hash_str_hooked`] over the rstr `STR` of a text — one word, as
/// `rstr.py ll_strhash` takes the STR.  The digest is the installed hook's
/// (Python-level `hash()`), not `STR.hash`.
#[majit_macros::dont_look_inside]
#[expect(
    clippy::not_unsafe_ptr_arg_deref,
    reason = "`key` is a live rstr `STR` the caller holds (one word, as `rstr.py ll_strhash` takes it)"
)]
pub extern "C" fn hash_str_hooked_str(key: *mut crate::unicodeobject::Utf8Str) -> i64 {
    let bytes = unsafe { crate::unicodeobject::utf8_payload_bytes(key) };
    hash_str_hooked(bytes.as_ptr(), bytes.len())
}

/// Invoke the installed `hash_str` callback over the STR key.  Returns `None`
/// when none is installed (pyre-object lib tests without the str callback,
/// pre-init snapshot tools); the str-keyed GET helpers then fall back to the
/// wrapping `object_key_for(w_str_from_storage(key))` path so behavior is preserved.
#[inline]
pub fn try_hash_str(key: *mut crate::unicodeobject::Utf8Str) -> Option<i64> {
    if has_hash_str_hook() {
        Some(hash_str_hooked_str(key))
    } else {
        None
    }
}

/// Diagnostic panic for the single-hash contract.  Every dict key is
/// hashed through the table's `fnkeyhash` (`rordereddict.py`
/// `ll_keyhash_custom`) or, at a pre-table site, the process
/// `hash_w` (`dict_callbacks` registry). Production installs the
/// callbacks at boot (`pyre-jit::eval::init_jit_hooks`, before the
/// first statement). A missing registry at a key-construction site
/// therefore means a dict was built before callbacks were registered
/// — a setup bug, not a recoverable condition.
#[cold]
#[inline(never)]
pub fn missing_hash_hook() -> ! {
    panic!(
        "dict key hashing requires the hash_w callback; register \
         interpreter object callbacks before constructing object/str-keyed dicts"
    );
}

/// Invoke the installed `compares_by_identity` callback.  Returns `None`
/// when none is installed (pyre-object lib tests, pre-init
/// snapshot tools); callers fall back to the conservative
/// `false` (i.e. presume `OVERRIDES_EQ_CMP_OR_HASH`).
///
/// # Safety
/// `w_type` must be a valid PyObjectRef pointing at a `W_TypeObject`
/// (null tolerated).
#[inline]
pub unsafe fn try_compares_by_identity(w_type: PyObjectRef) -> Option<bool> {
    if has_compares_by_identity_hook() {
        Some(compares_by_identity_hooked(w_type))
    } else {
        None
    }
}

/// True when a `compares_by_identity` callback is installed
/// (`dict_callbacks` registry, or the test-only owner guard).
/// `dont_look_inside`: residualizes via the registered fnaddr.
#[majit_macros::dont_look_inside]
pub extern "C" fn has_compares_by_identity_hook() -> bool {
    // Materialise a datum no sibling carries, behind an optimisation barrier.
    // This predicate and [`has_hash_str_hook`] are both registered residual-call
    // targets (`jit_fnaddr.rs`), and `runtime_fnaddr_patch` re-pairs a
    // build-time address with the runtime one by that address alone, so two
    // bodies folded onto one address make the pairing ambiguous. Which pair a
    // folding linker picks moves with unrelated layout changes, so the bodies
    // must differ by construction; `drain_list_append` keeps its
    // `#[inline(never)]` forwarding call for the same reason.
    std::hint::black_box(4u32);
    compares_by_identity_fn().is_some()
}

/// Invoke the installed `compares_by_identity` callback; returns `false`
/// when none is installed — gate with
/// [`has_compares_by_identity_hook`] (the
/// [`try_compares_by_identity`] wrapper does).  `w_type` must be a
/// valid PyObjectRef pointing at a `W_TypeObject` (null tolerated).
#[majit_macros::dont_look_inside]
#[expect(
    clippy::not_unsafe_ptr_arg_deref,
    reason = "PyObjectRef is a GC-managed VM handle whose validity is established at the interpreter boundary; this item is the safe object-space facade"
)]
pub extern "C" fn compares_by_identity_hooked(w_type: PyObjectRef) -> bool {
    match compares_by_identity_fn() {
        Some(f) => unsafe { f(w_type) },
        None => false,
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_object__dict_eq_hook.rs"
    ));
}
