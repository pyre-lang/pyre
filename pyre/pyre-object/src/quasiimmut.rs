//! `rpython/jit/metainterp/quasiimmut.py` — the loop-invalidation half of an
//! `_immutable_fields_` entry spelled with a `?`.
//!
//! Upstream has one `QuasiImmut` class serving every quasi-immutable field: the
//! rtyper synthesises a hidden `mutate_<name>` pointer field per declaration
//! (`get_mutate_field_name`), `get_current_qmut_instance` fills it in on the
//! first registration, and the invalidation function the rtyper installs on the
//! real field's write path nulls it and sweeps it. Pyre has no rtyper, so
//! each owner holds the hidden word pair `_setup_repr` would add
//! (`get_mutate_field_name`), and [`QuasiImmutField`] is the borrowed view
//! over that pair, reached by the record-time resolver in
//! `pyre-jit-trace::state quasi_immut_descr`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};

/// `quasiimmut.py QuasiImmut` — the loops that baked one quasi-immutable
/// field's value as a constant, and must be revoked when it changes.
///
/// Like upstream, the registry holds the owning loop token, not a particular
/// loop/bridge machine-code fragment.  Invalidating the token both removes it
/// from warm entry and activates every still-unpatched
/// `GUARD_NOT_INVALIDATED` generation owned by that token.
///
/// Upstream reaches an instance twice — `QuasiImmutDescr.__init__` binds it
/// while recording (`pyjitpl.py`) and `compile.py:204-207` registers the  allow-line-citation
/// finished loop on that same object — so the instance outlives the field slot
/// that published it. It is shared through an [`Arc`] here for that reason, so
/// the methods take `&self` and reach the list through a lock.
pub struct QuasiImmut {
    tokens: parking_lot::Mutex<LoopTokens>,
    /// Whether [`QuasiImmutField::invalidate`] has already unlinked and swept
    /// this instance. Upstream asks the same question by identity —
    /// `quasiimmut.py QuasiImmutDescr.is_still_valid_for if qmut is not self.qmut` compares the recorded
    /// instance against the field's current one, and the two differ exactly
    /// when the recorded one was unlinked, since a fresh instance is only ever
    /// minted into a nulled field.
    unlinked: AtomicBool,
}

/// Host `QuasiImmut` is a `Box::into_raw`'d host allocation, never a GC object.
#[doc(hidden)]
#[allow(non_upper_case_globals)]
pub const _alloc_flavor_QuasiImmut: &str = "raw";

/// The list `quasiimmut.py __init__` sets up, behind the lock that keeps
/// a registration and a sweep from interleaving.
struct LoopTokens {
    /// `quasiimmut.py:61-63` — weak so a retired loop drops out instead of
    /// being kept alive by the object whose field it read.
    looptokens_wrefs: Vec<std::sync::Weak<dyn majit_ir::QuasiImmutLoopToken>>,
    /// `quasiimmut.py compress_limit = 30`.
    compress_limit: usize,
}

impl LoopTokens {
    /// `quasiimmut.py compress_looptokens_list` — drop the entries whose
    /// loop is gone and re-derive the limit from what is left, so an object that
    /// is recompiled against many times and never mutated cannot grow an
    /// unbounded list.
    ///
    /// Upstream's note that already-invalidated tokens must be kept applies
    /// here too: a repeated invalidation must reach the same token again so
    /// the backend can activate guards compiled since the previous call.
    fn compress(&mut self) {
        self.looptokens_wrefs.retain(|w| w.strong_count() > 0);
        self.compress_limit = (self.looptokens_wrefs.len() + 15) * 2;
    }
}

impl Default for QuasiImmut {
    fn default() -> Self {
        Self::new()
    }
}

impl QuasiImmut {
    /// `quasiimmut.py __init__`. The initial limit is the growth formula
    /// in [`LoopTokens::compress`] evaluated at length zero.
    pub fn new() -> Self {
        Self {
            tokens: parking_lot::Mutex::new(LoopTokens {
                looptokens_wrefs: Vec::new(),
                compress_limit: 30,
            }),
            unlinked: AtomicBool::new(false),
        }
    }

    /// `quasiimmut.py:151-153` — whether this instance is still the one the
    /// field publishes, which is what `is_still_valid_for` tests before a loop
    /// that folded the field is allowed to stand.
    pub fn is_current(&self) -> bool {
        !self.unlinked.load(Ordering::Acquire)
    }

    /// `quasiimmut.py register_loop_token`.
    ///
    /// A caller holding a recorded instance can reach here after the sweep:
    /// upstream cannot, because the GIL spans its optimize-and-compile, but
    /// pyre's runs with other threads live. The loop is then born invalid —
    /// its `GUARD_NOT_INVALIDATED` has to fail on the first entry, since the
    /// value it baked is the pre-mutation one and no later sweep will reach a
    /// list this instance has already emptied.
    pub fn register_loop_token(&self, token: &Arc<dyn majit_ir::QuasiImmutLoopToken>) {
        let mut tokens = self.tokens.lock();
        if self.unlinked.load(Ordering::Acquire) {
            // `invalidate` takes this same lock; drop it before the callback.
            drop(tokens);
            token.invalidate_for_quasi_immut();
            return;
        }
        if tokens.looptokens_wrefs.len() > tokens.compress_limit {
            tokens.compress();
        }
        tokens.looptokens_wrefs.push(Arc::downgrade(token));
    }

    /// `quasiimmut.py invalidate` — every loop recorded here becomes
    /// invalid, so each `GUARD_NOT_INVALIDATED` in it (and in its bridges) must
    /// now fail. The list is emptied like upstream's `self.looptokens_wrefs =
    /// []`, and the instance is marked unlinked under the same lock so a
    /// registration that arrives afterwards cannot be dropped on the floor.
    ///
    /// Taking the list is what bounds the walk. Keeping the live entries would
    /// be doubly wrong: the flag is already `true`, so re-storing it does
    /// nothing, and the list would only ever grow — one entry per compiled loop
    /// that folded a field read. A module-level `except X as e:` runs `del e`
    /// every iteration and `delitem` calls `mutated()`, so retaining would make
    /// each iteration walk every loop ever compiled against the object:
    /// O(compiled loops) per store, and the JIT compiling more loops would make
    /// the interpreter slower.
    pub fn invalidate(&self) {
        let wrefs = {
            let mut tokens = self.tokens.lock();
            self.unlinked.store(true, Ordering::Release);
            std::mem::take(&mut tokens.looptokens_wrefs)
        };
        for wref in wrefs {
            if let Some(token) = wref.upgrade() {
                token.invalidate_for_quasi_immut();
            }
        }
    }

    /// Number of entries still recorded, for tests.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.tokens.lock().looptokens_wrefs.len()
    }

    /// The current growth limit, for tests.
    #[cfg(test)]
    pub(crate) fn compress_limit(&self) -> usize {
        self.tokens.lock().compress_limit
    }
}

/// Heap box behind [`QuasiImmutField::lock`].
pub struct QuasiImmutLock(parking_lot::Mutex<()>);

/// Host `QuasiImmutLock` is a `Box::into_raw`'d host allocation, never a GC object.
#[doc(hidden)]
#[allow(non_upper_case_globals)]
pub const _alloc_flavor_QuasiImmutLock: &str = "raw";

/// Borrowed view over the hidden `mutate_<name>` word pair
/// `rclass.py InstanceRepr._setup_repr` adds as one OBJECTPTR
/// (`quasiimmut.py get_mutate_field_name`).
///
/// The mutate word is null until the first read is recorded
/// (`get_current_qmut_instance`); the invalidation function
/// (`make_invalidation_function._invalidate_now`) nulls it, so
/// the next recording starts from a fresh instance and the identity a
/// revalidation compares really did change. The stored pointer is one strong
/// [`Arc`] reference, so an instance a trace is still holding survives being
/// unlinked here — which is what lets a compile register on the instance its
/// recording resolved.
///
/// The pointer is the single source of truth, exactly as upstream's field is.
/// The lock is the nogil adaptation: upstream gets the null-then-sweep pair for
/// free from the GIL, while pyre runs Python threads on real OS threads, so
/// without it two mutators unlink one instance twice. Only the paths that
/// publish or unpublish take it — [`Self::is_installed`] deliberately does not,
/// because that bare test is the whole cost a mutation on an object no loop
/// watches has to pay.
///
/// The lock lives in a heap box, not inline. Upstream's owner is a
/// nursery `malloc_fixedsize` object (`function.py` `Function` /
/// `StaticMethod`); an embedded `parking_lot::Mutex` cannot move, so
/// the lock is allocated on first use and the field stores only the
/// pointer. A minor collection memcpy's that word. The critical section
/// allocates nothing GC-managed and crosses no safepoint, so it cannot
/// park a mutator the collector is waiting for. The lock word sits
/// immediately after the mutate word (`quasi_immut_words!`).
#[derive(Clone, Copy)]
pub struct QuasiImmutField<'a> {
    ptr: &'a AtomicPtr<QuasiImmut>,
    lock: &'a AtomicPtr<QuasiImmutLock>,
}

/// Null initializer for an owner's `mutate_<name>` word.
pub const fn null_mutate_word() -> AtomicPtr<QuasiImmut> {
    AtomicPtr::new(std::ptr::null_mut())
}

/// Null initializer for the lock word declared immediately after the mutate word.
pub const fn null_mutate_lock() -> AtomicPtr<QuasiImmutLock> {
    AtomicPtr::new(std::ptr::null_mut())
}

/// Initial value of an owner's `mutate_<name>` word.
pub const NULL_MUTATE_WORD: AtomicPtr<QuasiImmut> = AtomicPtr::new(std::ptr::null_mut());

/// Initial value of the lock word declared immediately after it.
pub const NULL_MUTATE_LOCK: AtomicPtr<QuasiImmutLock> = AtomicPtr::new(std::ptr::null_mut());

/// `offset_of!(Owner, lock) == offset_of!(Owner, word) + WORD`: the pair `from_mutate_word` relies on.
#[macro_export]
macro_rules! quasi_immut_words {
    ($owner:ty, $word:ident, $lock:ident) => {
        const _: () = assert!(
            ::std::mem::offset_of!($owner, $lock)
                == ::std::mem::offset_of!($owner, $word) + ::std::mem::size_of::<usize>()
        );
    };
}

/// Swap out the installed instance and invalidate it. Callers already hold
/// the field lock.
macro_rules! unlink_and_invalidate {
    ($field:expr) => {{
        let qmut_ptr = $field.ptr.swap(std::ptr::null_mut(), Ordering::AcqRel);
        if !qmut_ptr.is_null() {
            unsafe { Arc::from_raw(qmut_ptr) }.invalidate();
        }
    }};
}

impl<'a> QuasiImmutField<'a> {
    pub const fn new(ptr: &'a AtomicPtr<QuasiImmut>, lock: &'a AtomicPtr<QuasiImmutLock>) -> Self {
        Self { ptr, lock }
    }

    /// The lock word is declared immediately after its `mutate_<name>` word
    /// (see `quasi_immut_words!`), so the mutate word's address names both.
    pub unsafe fn from_mutate_word(ptr: *const AtomicPtr<QuasiImmut>) -> Self {
        Self {
            ptr: unsafe { &*ptr },
            lock: unsafe { &*ptr.add(1).cast() },
        }
    }

    fn lock(&self) -> parking_lot::MutexGuard<'static, ()> {
        // The mutex is the out-of-line heap box, not the borrowed field view, so
        // the guard must not keep `QuasiImmutField` borrowed across the caller's
        // store (`quasi_immut_store!` `$mutate` is often a temporary, and the
        // store writes the owner).
        // SAFETY: a `'static` guard is only sound while the owner (and so this
        // lock box) is alive, not reclaimed. Every internal caller drops the
        // guard before returning, while `self` is borrowed; `begin_store` and
        // `begin_store_locked` are `unsafe` so their callers inherit that
        // obligation.
        loop {
            let existing = self.lock.load(Ordering::Acquire);
            // A word below a page is a descr index or tagged immediate
            // stored into this field; locking it SIGSEGVs. CAS from that
            // word — rewriting it to null locally and then
            // compare_exchange(null) loses to the occupant and locks 0x2.
            if !existing.is_null() && (existing as usize) >= 4096 {
                let mutex: &'static QuasiImmutLock = unsafe { &*existing };
                return mutex.0.lock();
            }
            let fresh = Box::into_raw(Box::new(QuasiImmutLock(parking_lot::Mutex::new(()))));
            match self
                .lock
                .compare_exchange(existing, fresh, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => {
                    let mutex: &'static QuasiImmutLock = unsafe { &*fresh };
                    return mutex.0.lock();
                }
                Err(winner) => {
                    drop(unsafe { Box::from_raw(fresh) });
                    if !winner.is_null() && (winner as usize) >= 4096 {
                        let mutex: &'static QuasiImmutLock = unsafe { &*winner };
                        return mutex.0.lock();
                    }
                }
            }
        }
    }

    /// Whether any read has been recorded since the last invalidation — the
    /// `if not qmut_ptr` test that guards `_invalidate_now`'s body
    /// (quasiimmut.py). Lock-free so it can stay inside a trace.
    #[inline]
    pub fn is_installed(&self) -> bool {
        !self.ptr.load(Ordering::Acquire).is_null()
    }

    /// `quasiimmut.py get_current_qmut_instance` — the field's instance,
    /// created when it is still null, handed back so the caller can hold it.
    ///
    /// Upstream calls this while RECORDING the read: `pyjitpl.py:1081` builds a
    /// `QuasiImmutDescr`, whose `__init__` `bh_setfield_gc_r`s a fresh instance
    /// into the hidden field (`quasiimmut.py`) and keeps it as
    /// `self.qmut`. That binding is what `heap.py OptHeap.optimize_QUASIIMMUT_FIELD is_still_valid_for` and
    /// `compile.py register_loop_token` both read later; pyre returns it
    /// for the same two consumers.
    pub fn get_current_qmut_instance(&self) -> Arc<QuasiImmut> {
        let _guard = self.lock();
        let qmut_ptr = self.ptr.load(Ordering::Acquire);
        // Same page-floor as `lock`: a tagged immediate in the instance
        // word is not an `Arc<QuasiImmut>`. Treat it as uninstalled.
        if qmut_ptr.is_null() || (qmut_ptr as usize) < 4096 {
            let fresh = Arc::new(QuasiImmut::new());
            let raw = Arc::into_raw(fresh).cast_mut();
            // One reference stays in the field, one goes to the caller.
            unsafe { Arc::increment_strong_count(raw) };
            self.ptr.store(raw, Ordering::Release);
            return unsafe { Arc::from_raw(raw) };
        }
        // Safe: the field holds a strong reference for as long as the pointer
        // is published, and it is only unpublished under the same lock.
        unsafe {
            Arc::increment_strong_count(qmut_ptr);
            Arc::from_raw(qmut_ptr)
        }
    }

    /// `quasiimmut.py make_invalidation_function._invalidate_now` —
    /// unlink the instance, then flip every loop flag it recorded.
    ///
    /// Re-reads the pointer under the lock rather than trusting an earlier
    /// [`Self::is_installed`]: two threads mutating the same object both see it
    /// installed, and only the one that wins the swap gets the reference.
    pub fn invalidate(&self) {
        let Some(qmut) = self.take() else {
            return;
        };
        qmut.invalidate();
    }

    /// `quasiimmut.py make_invalidation_function` —
    /// `if getattr(p, mutatefieldname): _invalidate_now(p)`.
    pub fn invalidate_if_installed(&self) {
        if self.is_installed() {
            self.invalidate();
        }
    }

    /// Locked arm of [`Self::begin_store`] (`quasiimmut.py
    /// make_invalidation_function` when `objlock::stripes_taken`): take the
    /// field lock, then unlink and sweep.
    ///
    /// # Safety
    ///
    /// The owner of this field must stay alive until the returned guard is
    /// dropped. Same obligation as [`Self::begin_store`].
    unsafe fn begin_store_locked(&self) -> parking_lot::MutexGuard<'static, ()> {
        let guard = self.lock();
        unlink_and_invalidate!(self);
        guard
    }

    /// The native half of `jit_force_quasi_immutable` ahead of a store to this field
    /// (`warmspot.py rewrite_force_quasi_immutable` → `quasiimmut.py make_invalidation_function`).
    ///
    /// When another mutator may run (`objlock::stripes_taken`: `gil_ready` and
    /// this thread does not hold the GIL), [`Self::begin_store_locked`] takes
    /// the field lock, then unlinks and sweeps. The returned guard holds that
    /// lock until the caller's store is done, so a recorder cannot install a
    /// watcher against the old value between the sweep and the store (the GIL
    /// made that pair indivisible upstream). Dropping the guard — normally, on
    /// unwind, or on early exit — releases the lock.
    ///
    /// When the GIL already serialises the store with recording, this is
    /// `make_invalidation_function.invalidation`: `if getattr(p, mutatefieldname):
    /// _invalidate_now(p)`, with no field lock. Use
    /// [`quasi_immut_store!`](crate::quasi_immut_store), never directly.
    ///
    /// # Safety
    ///
    /// The owner of this field must stay alive (not reclaimed) until the
    /// returned guard is dropped. [`quasi_immut_store!`] satisfies it because
    /// the guard is dropped at the end of the store block, while the caller
    /// still holds the owner.
    #[doc(hidden)]
    pub unsafe fn begin_store(&self) -> Option<parking_lot::MutexGuard<'static, ()>> {
        if crate::objlock::stripes_taken() {
            Some(unsafe { self.begin_store_locked() })
        } else {
            if self.is_installed() {
                unlink_and_invalidate!(self);
            }
            None
        }
    }

    /// Publish `value` at `slot` only when it still holds `expected`.
    ///
    /// The check, the sweep and the store share this field's lock, so a
    /// recorder cannot install a watcher for the old pointer in between
    /// (`rclass.py hook_setfield` ahead of the store; the GIL made that
    /// pair indivisible). A lost race leaves the installed watcher alone:
    /// the winner's publication is what has to invalidate it.
    ///
    /// # Safety
    /// `slot` is live and is the pointer this field watches. The call
    /// allocates nothing GC-managed and crosses no safepoint.
    pub unsafe fn compare_exchange_ptr(
        &self,
        slot: *mut crate::pyobject::PyObjectRef,
        expected: crate::pyobject::PyObjectRef,
        value: crate::pyobject::PyObjectRef,
    ) -> Result<(), crate::pyobject::PyObjectRef> {
        let _guard = self.lock();
        let atomic = unsafe { std::sync::atomic::AtomicPtr::from_ptr(slot) };
        let current = atomic.load(Ordering::Acquire);
        if current != expected {
            return Err(current);
        }
        unlink_and_invalidate!(self);
        atomic.store(value, Ordering::Release);
        Ok(())
    }

    /// Unlink the instance and hand the field's reference to the caller, who
    /// drops it. [`Self::invalidate`] sweeps first; a swept owner's destructor
    /// calls it on its own to release an instance that was never invalidated.
    ///
    /// The reference, not the allocation: a recording still holding this
    /// instance keeps it alive, so an owner reclaimed mid-compile cannot leave
    /// the compiler registering into freed memory.
    pub fn take(&self) -> Option<Arc<QuasiImmut>> {
        let qmut_ptr = {
            let _guard = self.lock();
            self.ptr.swap(std::ptr::null_mut(), Ordering::AcqRel)
        };
        if qmut_ptr.is_null() {
            return None;
        }
        // Safe: the swap is what transfers the field's reference, and it
        // happens once.
        Some(unsafe { Arc::from_raw(qmut_ptr) })
    }

    /// Release the instance reference and the out-of-line lock box.
    ///
    /// A collector reclaiming the owner's payload runs no Rust drop glue for
    /// the fields inside it, so a destructor that only calls [`Self::take`]
    /// strands the lock. `take` locks before it swaps, so it also *allocates*
    /// a lock to strand on a field no watcher ever used. Reclaiming needs no
    /// lock at all: the owner is dead, which is the same "nobody else can
    /// reach this field" that the GIL gives upstream for free.
    ///
    /// The instance reference is released the way [`Self::take`] releases it —
    /// one strong count — so an in-flight compile holding its own clone keeps
    /// the instance alive.
    ///
    /// # Safety
    ///
    /// The owner must be unreachable, and this must run exactly once.
    pub unsafe fn reclaim(&self) {
        let qmut_ptr = self.ptr.swap(std::ptr::null_mut(), Ordering::AcqRel);
        if !qmut_ptr.is_null() {
            drop(unsafe { Arc::from_raw(qmut_ptr) });
        }
        let lock = self.lock.swap(std::ptr::null_mut(), Ordering::AcqRel);
        if !lock.is_null() {
            drop(unsafe { Box::from_raw(lock) });
        }
    }
}

/// `self.f = v` on a quasi-immutable field `f?` (`_immutable_fields_ = ['f?']`).
///
/// Under the JIT the front folds `we_are_jitted()` to true, so only the `else`
/// branch (the plain stores) reaches the traced graph; `Transformer::hook_setfield`
/// (`rclass.py InstanceRepr.hook_setfield`, via `warmspot.py
/// rewrite_force_quasi_immutable` / `quasiimmut.py make_invalidation_function`)
/// puts `jit_force_quasi_immutable` before each `FieldWrite`. The interpreter
/// branch runs [`QuasiImmutField::begin_store`] across the stores: the field
/// lock when `objlock::stripes_taken`, otherwise
/// `make_invalidation_function.invalidation` (a pointer check, then a sweep
/// only if a watcher is installed). Dropping the guard — normally, on unwind,
/// or on early exit — releases the lock when one was taken.
#[macro_export]
macro_rules! quasi_immut_store {
    ($mutate:expr => $($store:stmt;)+) => {{
        if !::majit_rlib::jit::we_are_jitted() {
            #[allow(unused_unsafe)]
            let _quasi_immut_guard =
                unsafe { $crate::quasiimmut::QuasiImmutField::begin_store(&$mutate) };
            $($store)+
        } else {
            $($store)+
        }
    }};
}

/// The residual half of an invalidation: unlink the instance and flip every
/// loop flag it recorded.
///
/// `#[dont_look_inside]` (`@jit.dont_look_inside`, `rlib/jit.py`) for the
/// reason upstream's own walk is out of line — it hangs off the residual
/// `jit_force_quasi_immutable` path and never appears in a trace — and because
/// the lock and the `Vec` walk have no lowering. A free function taking a raw
/// pointer, because that is the shape `majit_macros` can emit a call target
/// for; the callers keep their [`QuasiImmutField::is_installed`] test traced,
/// so a mutation on an object no loop watches still makes no call.
///
/// # Safety
/// `field` must point at a live mutate word whose lock word follows it.
#[majit_macros::dont_look_inside]
pub unsafe fn sweep_quasi_immut_field(field: *const AtomicPtr<QuasiImmut>) {
    unsafe { QuasiImmutField::from_mutate_word(field).invalidate() };
}

/// `rclass.py hook_setfield` and the store, under the field lock.
///
/// An `is_installed` test followed by a separate store leaves a window
/// where [`QuasiImmutField::get_current_qmut_instance`] publishes a watcher
/// for the old value after the sweep decided there was nothing to sweep.
///
/// # Safety
/// `field` is a live mutate word. `slot` is the pointer it watches and is live for the call.
#[majit_macros::dont_look_inside]
pub unsafe fn publish_quasi_immut_ptr(
    field: *const AtomicPtr<QuasiImmut>,
    slot: *mut crate::pyobject::PyObjectRef,
    value: crate::pyobject::PyObjectRef,
) {
    unsafe {
        crate::quasi_immut_store!(QuasiImmutField::from_mutate_word(field) =>
            std::sync::atomic::AtomicPtr::from_ptr(slot).store(value, Ordering::Release);
        );
    }
}

/// [`QuasiImmutField::compare_exchange_ptr`] as a trace-opaque call.
///
/// # Safety
/// `field` is a live mutate word. `slot` is the pointer it watches and is live for the call.
#[majit_macros::dont_look_inside]
pub unsafe fn publish_quasi_immut_cas(
    field: *const AtomicPtr<QuasiImmut>,
    slot: *mut crate::pyobject::PyObjectRef,
    expected: crate::pyobject::PyObjectRef,
    value: crate::pyobject::PyObjectRef,
) -> Result<(), crate::pyobject::PyObjectRef> {
    unsafe { QuasiImmutField::from_mutate_word(field).compare_exchange_ptr(slot, expected, value) }
}

#[cfg(test)]
#[derive(Debug)]
pub(crate) struct TestLoopToken {
    invalidated: Arc<AtomicBool>,
}

#[cfg(test)]
impl majit_ir::QuasiImmutLoopToken for TestLoopToken {
    fn invalidate_for_quasi_immut(&self) {
        self.invalidated.store(true, Ordering::Release);
    }
}

#[cfg(test)]
pub(crate) fn test_loop_token(
    invalidated: &Arc<AtomicBool>,
) -> Arc<dyn majit_ir::QuasiImmutLoopToken> {
    Arc::new(TestLoopToken {
        invalidated: invalidated.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestField {
        ptr: AtomicPtr<QuasiImmut>,
        lock: AtomicPtr<QuasiImmutLock>,
    }
    crate::quasi_immut_words!(TestField, ptr, lock);

    impl TestField {
        const fn new() -> Self {
            Self {
                ptr: null_mutate_word(),
                lock: null_mutate_lock(),
            }
        }

        fn field(&self) -> QuasiImmutField<'_> {
            QuasiImmutField::new(&self.ptr, &self.lock)
        }
    }

    impl Drop for TestField {
        fn drop(&mut self) {
            unsafe { self.field().reclaim() };
        }
    }

    /// `quasiimmut.py invalidate` flips every registered flag and empties
    /// the list, and a flag whose loop is gone is simply skipped.
    #[test]
    fn invalidate_flips_live_flags_and_clears() {
        let qi = QuasiImmut::new();
        let live = Arc::new(AtomicBool::new(false));
        let dead = Arc::new(AtomicBool::new(false));
        let live_token = test_loop_token(&live);
        let dead_token = test_loop_token(&dead);
        qi.register_loop_token(&live_token);
        qi.register_loop_token(&dead_token);
        drop(dead_token);

        qi.invalidate();
        assert!(live.load(Ordering::Acquire), "a live loop must be revoked");
        assert_eq!(
            qi.len(),
            0,
            "invalidate empties the list; a recompile registers again",
        );

        // A second invalidate with nothing registered is a no-op, and the flag
        // stays set — `GUARD_NOT_INVALIDATED` has no un-set edge.
        qi.invalidate();
        assert!(live.load(Ordering::Acquire));
    }

    /// `quasiimmut.py register_loop_token` — an object recompiled against many times and never
    /// mutated must not grow an unbounded watcher list.
    #[test]
    fn register_compresses_dead_loop_tokens() {
        let qi = QuasiImmut::new();
        assert_eq!(qi.compress_limit(), 30, "quasiimmut.py:56 compress_limit");
        for _ in 0..500 {
            // Each "recompile" drops its artifact immediately, so every
            // registered weak ref is already dead by the next round.
            let flag = Arc::new(AtomicBool::new(false));
            let token = test_loop_token(&flag);
            qi.register_loop_token(&token);
        }
        assert!(
            qi.len() <= qi.compress_limit() + 1,
            "compress must bound the list, got {} against limit {}",
            qi.len(),
            qi.compress_limit(),
        );
        // With every entry dead the limit collapses back to the empty-list
        // value rather than ratcheting upward.
        assert_eq!(qi.compress_limit(), 30);
    }

    /// `_invalidate_now` nulls the field before sweeping, so a later
    /// recording starts from a fresh instance.
    #[test]
    fn invalidate_unlinks_before_sweeping() {
        let owned = TestField::new();
        let field = owned.field();
        assert!(!field.is_installed());

        let flag = Arc::new(AtomicBool::new(false));
        let token = test_loop_token(&flag);
        field
            .get_current_qmut_instance()
            .register_loop_token(&token);
        assert!(field.is_installed());

        field.invalidate();
        assert!(flag.load(Ordering::Acquire));
        assert!(
            !field.is_installed(),
            "the field is nulled before the sweep"
        );

        // A second invalidation with nothing installed must not double-free.
        field.invalidate();

        let flag2 = Arc::new(AtomicBool::new(false));
        let token2 = test_loop_token(&flag2);
        field
            .get_current_qmut_instance()
            .register_loop_token(&token2);
        assert!(field.is_installed());
        field.invalidate();
        assert!(flag2.load(Ordering::Acquire));
    }

    #[test]
    fn quasi_immut_store_publishes_under_the_field_lock() {
        let owned = TestField::new();
        let field = owned.field();
        let flag = Arc::new(AtomicBool::new(false));
        let token = test_loop_token(&flag);
        field
            .get_current_qmut_instance()
            .register_loop_token(&token);

        let published = AtomicBool::new(false);
        crate::quasi_immut_store!(field =>
            assert!(
                !field.is_installed(),
                "store must see the watcher already unlinked"
            );
            assert!(
                flag.load(Ordering::Acquire),
                "GUARD_NOT_INVALIDATED must be patched before the store"
            );
            published.store(true, Ordering::Release);
        );
        assert!(published.load(Ordering::Acquire));
        assert!(!field.is_installed());
    }

    /// After [`quasi_immut_store!`] returns, the field lock is free. The macro
    /// takes either arm of [`QuasiImmutField::begin_store`] depending on
    /// `objlock::stripes_taken`. Either way the lock is free afterwards. The
    /// locked arm is pinned by the `begin_store_locked_*` tests.
    #[test]
    fn quasi_immut_store_releases_the_field_lock() {
        let owned = TestField::new();
        let field = owned.field();
        crate::quasi_immut_store!(field =>
            let _ = ();
        );
        let mutex = field.lock.load(Ordering::Acquire);
        if !mutex.is_null() {
            assert!(
                unsafe { (*mutex).0.try_lock() }.is_some(),
                "the field lock must be free after quasi_immut_store returns"
            );
        }
        let _guard = field.lock();
    }

    /// A panic inside the store statements drops the [`QuasiImmutField::begin_store`]
    /// guard, so the field lock is free afterwards. The macro takes either arm
    /// depending on `objlock::stripes_taken`. Either way the lock is free
    /// afterwards. The locked arm is pinned by the `begin_store_locked_*` tests.
    #[test]
    fn quasi_immut_store_releases_the_field_lock_on_panic() {
        let owned = TestField::new();
        let field = owned.field();
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            crate::quasi_immut_store!(field =>
                panic!("store body");
            );
        }));
        assert!(panicked.is_err());
        let mutex = field.lock.load(Ordering::Acquire);
        if !mutex.is_null() {
            assert!(
                unsafe { (*mutex).0.try_lock() }.is_some(),
                "the field lock must be free after the store body panics"
            );
        }
        let _guard = unsafe { field.begin_store() };
    }

    /// An early `return` from a closure that runs the store statements drops
    /// the [`QuasiImmutField::begin_store`] guard, so the field lock is free
    /// afterwards. The macro takes either arm depending on
    /// `objlock::stripes_taken`. Either way the lock is free afterwards. The
    /// locked arm is pinned by the `begin_store_locked_*` tests.
    #[test]
    fn quasi_immut_store_releases_the_field_lock_on_early_return() {
        let owned = TestField::new();
        let field = owned.field();
        (|| {
            crate::quasi_immut_store!(field =>
                return;
            );
        })();
        let mutex = field.lock.load(Ordering::Acquire);
        if !mutex.is_null() {
            assert!(
                unsafe { (*mutex).0.try_lock() }.is_some(),
                "the field lock must be free after an early return from the store body"
            );
        }
        let _guard = field.lock();
    }

    /// [`QuasiImmutField::begin_store_locked`] allocates the lock box and
    /// releases it when the guard drops on a normal exit.
    #[test]
    fn begin_store_locked_releases_the_field_lock() {
        let owned = TestField::new();
        let field = owned.field();
        {
            let _guard = unsafe { field.begin_store_locked() };
            let _ = ();
        }
        let mutex = field.lock.load(Ordering::Acquire);
        assert!(
            !mutex.is_null(),
            "begin_store allocates the lock box on first use"
        );
        assert!(
            unsafe { (*mutex).0.try_lock() }.is_some(),
            "the field lock must be free after begin_store_locked returns"
        );
        let _guard = field.lock();
    }

    /// A panic while the [`QuasiImmutField::begin_store_locked`] guard is live
    /// drops it, so the field lock is free afterwards.
    #[test]
    fn begin_store_locked_releases_the_field_lock_on_panic() {
        let owned = TestField::new();
        let field = owned.field();
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = unsafe { field.begin_store_locked() };
            panic!("store body");
        }));
        assert!(panicked.is_err());
        let mutex = field.lock.load(Ordering::Acquire);
        assert!(
            !mutex.is_null(),
            "begin_store allocates the lock box on first use"
        );
        assert!(
            unsafe { (*mutex).0.try_lock() }.is_some(),
            "the field lock must be free after the store body panics"
        );
        let _guard = unsafe { field.begin_store_locked() };
    }

    /// An early `return` from a closure that holds the
    /// [`QuasiImmutField::begin_store_locked`] guard drops it, so the field
    /// lock is free afterwards.
    #[test]
    fn begin_store_locked_releases_the_field_lock_on_early_return() {
        let owned = TestField::new();
        let field = owned.field();
        (|| {
            let _guard = unsafe { field.begin_store_locked() };
            return;
        })();
        let mutex = field.lock.load(Ordering::Acquire);
        assert!(
            !mutex.is_null(),
            "begin_store allocates the lock box on first use"
        );
        assert!(
            unsafe { (*mutex).0.try_lock() }.is_some(),
            "the field lock must be free after an early return from the store body"
        );
        let _guard = field.lock();
    }

    /// [`quasi_immut_store!`] unlinks the instance and flips every registered
    /// loop flag, the same sweep `make_invalidation_function` runs.
    #[test]
    fn quasi_immut_store_sweeps_watchers() {
        let owned = TestField::new();
        let field = owned.field();
        let flag = Arc::new(AtomicBool::new(false));
        let token = test_loop_token(&flag);
        field
            .get_current_qmut_instance()
            .register_loop_token(&token);

        crate::quasi_immut_store!(field =>
            let _ = ();
        );
        assert!(
            flag.load(Ordering::Acquire),
            "GUARD_NOT_INVALIDATED must be patched"
        );
        assert!(
            !field.is_installed(),
            "the field is nulled before the store"
        );
    }

    /// A lost compare-exchange must not sweep a watcher the winner's value
    /// already published. The winning exchange sweeps, then stores, before
    /// the lock is released.
    #[test]
    fn compare_exchange_ptr_sweeps_only_the_publication_that_wins() {
        let owned = TestField::new();
        let field = owned.field();
        let flag = Arc::new(AtomicBool::new(false));
        let token = test_loop_token(&flag);
        field
            .get_current_qmut_instance()
            .register_loop_token(&token);

        let current = 8usize as crate::pyobject::PyObjectRef;
        let next = 16usize as crate::pyobject::PyObjectRef;
        let mut slot = current;
        let lost = unsafe { field.compare_exchange_ptr(&mut slot, std::ptr::null_mut(), next) };
        assert!(lost.is_err());
        assert_eq!(slot, current);
        assert!(field.is_installed(), "a lost race leaves the watcher");
        assert!(!flag.load(Ordering::Acquire));

        let won = unsafe { field.compare_exchange_ptr(&mut slot, current, next) };
        assert!(won.is_ok());
        assert_eq!(slot, next);
        assert!(flag.load(Ordering::Acquire));
        assert!(!field.is_installed());
    }

    /// `quasiimmut.py QuasiImmutDescr.is_still_valid_for if qmut is not self.qmut` — a recording holds the
    /// instance it resolved, so an invalidation that lands before the compile
    /// is visible on that handle rather than being hidden by the field having
    /// already minted a replacement.
    #[test]
    fn a_recorded_instance_reports_a_sweep_and_is_not_reused() {
        let owned = TestField::new();
        let field = owned.field();
        let recorded = field.get_current_qmut_instance();
        assert!(recorded.is_current());

        field.invalidate();
        assert!(!recorded.is_current(), "the recorded instance was swept");

        // The field mints a fresh instance rather than republishing the one the
        // recording still holds.
        let fresh = field.get_current_qmut_instance();
        assert!(fresh.is_current());
        assert!(!Arc::ptr_eq(&recorded, &fresh));

        // Registering on the swept instance cannot be silently lost: the loop
        // folded a pre-mutation value, so it is born invalid.
        let flag = Arc::new(AtomicBool::new(false));
        let token = test_loop_token(&flag);
        recorded.register_loop_token(&token);
        assert!(flag.load(Ordering::Acquire));
        assert_eq!(recorded.len(), 0, "a swept list must not grow again");
    }

    /// The premise the sweep hooks rest on. `property_destructor` and its two
    /// twins in `pyre-jit/src/eval.rs` run when the collector reclaims an owner,
    /// which can happen while a compile that recorded a read of its field is
    /// still in flight. Taking the field's reference back must not disturb that
    /// compile's own.
    ///
    /// This is what carrying the instance rather than re-resolving `(owner,
    /// field index)` bought: the older shape handed the compiler an address to
    /// resolve later, so reclaiming here would have been a use-after-free.
    #[test]
    fn a_swept_owner_hands_back_only_its_own_reference() {
        let owned = TestField::new();
        let field = owned.field();
        // What recording bound onto the marker descr.
        let recorded = field.get_current_qmut_instance();
        assert_eq!(Arc::strong_count(&recorded), 2, "the field's and ours");

        // The collector sweeps the owner and the destructor runs.
        unsafe { field.reclaim() };
        assert_eq!(
            Arc::strong_count(&recorded),
            1,
            "only the compile's is left"
        );

        // The compile can still finish against it. Reclamation is not
        // revocation: nothing invalidated the field, so the instance is current
        // and the registration is recorded rather than born-invalid.
        assert!(recorded.is_current());
        let flag = Arc::new(AtomicBool::new(false));
        let token = test_loop_token(&flag);
        recorded.register_loop_token(&token);
        assert!(!flag.load(Ordering::Acquire));
        assert_eq!(recorded.len(), 1);
    }

    /// The sweep hooks reach no drop glue, so the call that hands the instance
    /// back is also what frees the field's out-of-line lock. [`QuasiImmutField::take`]
    /// cannot hold that job: it locks before it swaps, so on a field no watcher
    /// ever used it mints a lock and leaves it behind — one per swept property,
    /// static method and class method.
    #[test]
    fn reclaiming_a_swept_field_releases_its_lock() {
        let untouched = TestField::new();
        drop(untouched.field().take());
        assert!(
            !untouched.lock.load(Ordering::Acquire).is_null(),
            "`take` locks first, so it mints a lock with nothing to take"
        );

        let owned = TestField::new();
        let field = owned.field();
        let recorded = field.get_current_qmut_instance();
        assert!(
            !field.lock.load(Ordering::Acquire).is_null(),
            "publishing the instance took the lock"
        );

        unsafe { field.reclaim() };
        assert!(
            field.ptr.load(Ordering::Acquire).is_null(),
            "the instance reference is released"
        );
        assert!(
            field.lock.load(Ordering::Acquire).is_null(),
            "and so is the lock"
        );
        assert_eq!(
            Arc::strong_count(&recorded),
            1,
            "only the compile's is left"
        );

        // `Drop` delegates to the same call, so running out of scope here is a
        // no-op rather than a double free — for both fields.
    }

    /// Recording runs on one thread while any other Python thread can be
    /// mutating the same object. Upstream is safe here only because of the GIL;
    /// pyre has none, so the get-or-create, the push and the unlink have to be
    /// serialised or this races the instance to a double free.
    ///
    /// Reverting [`QuasiImmutField::take`] to an unlocked load/store aborts this
    /// with heap corruption inside `Vec`.
    #[test]
    fn publication_is_serialised_across_threads() {
        const ROUNDS: usize = 200_000;
        const RECORDER_ROUNDS: usize = 4 * ROUNDS;

        let owned = TestField::new();
        let stop = AtomicBool::new(false);

        std::thread::scope(|scope| {
            // Two recording threads keep re-installing the instance, so the
            // mutators below keep finding one to sweep.
            for _ in 0..2 {
                let field = owned.field();
                let stop = &stop;
                scope.spawn(move || {
                    let flag = Arc::new(AtomicBool::new(false));
                    let token = test_loop_token(&flag);
                    // Bounded, so a starved mutator cannot turn this loop into
                    // an unbounded producer.
                    for _ in 0..RECORDER_ROUNDS {
                        if stop.load(Ordering::Relaxed) {
                            break;
                        }
                        field
                            .get_current_qmut_instance()
                            .register_loop_token(&token);
                    }
                });
            }
            let mutators: Vec<_> = (0..4)
                .map(|_| {
                    let field = owned.field();
                    scope.spawn(move || {
                        for _ in 0..ROUNDS {
                            field.invalidate();
                        }
                    })
                })
                .collect();
            for mutator in mutators {
                mutator.join().expect("mutator thread faulted");
            }
            stop.store(true, Ordering::Relaxed);
        });

        owned.field().invalidate();
        assert!(!owned.field().is_installed());
    }
}
