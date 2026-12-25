//! Process-global factory for custom `r_dict` key callbacks.
//!
//! `pyre-object` defines the callback ABI and the boot registry; `pyre-jit`
//! installs interpreter-aware implementations at boot, the same ownership
//! split as [`crate::gc_hook`]. The GC hooks are process-global function
//! pointers because one install must be visible to every thread; these
//! object-key callbacks are the same kind of process-owned semantics.
//!
//! Upstream writes `fnkeyeq` / `fnkeyhash` onto a custom `dicttable`
//! (`rordereddict.py` `get_ll_dict`). PyPy creates object dicts as
//! `r_dict(space.eq_w, space.hash_w)` (`dictmultiobject.py`
//! `ObjectDictStrategy.get_empty_storage`) and object sets as
//! `r_dict(space.eq_w, space.hash_w)` (`setobject.py` `newset`). Unicode
//! dicts own `unicode_eq` / `unicode_hash` instead
//! (`dictmultiobject.py` `create_empty_unicode_key_dict`).
//!
//! Custom tables store the `space_eq_w` / `space_hash_w` function items
//! (`r_dict(space.eq_w, space.hash_w)`). Those items read this registry
//! at call time; the registry trampoline is never stored in `fnkeyeq` /
//! `fnkeyhash`.

#![allow(unsafe_op_in_unsafe_fn)]

use crate::PyObjectRef;
use crate::dict_eq_hook::{ComparesByIdentityHookFn, HashStrHookFn};
use crate::dictmultiobject::{ObjectKeyBuildHasher, ObjectKeyEqFn, ObjectKeyHashFn};
use std::sync::OnceLock;

/// Interpreter-owned object-key callbacks installed once at boot.
///
/// The table is never rewritten, so a callback read from the constant
/// `interpreter_callbacks` result is itself a constant (`rclass.py`
/// `_immutable_fields_`), as `space.hash_w` is upstream.
#[majit_macros::jit_immutable_fields("eq_w", "hash_w", "hash_str", "compares_by_identity")]
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct InterpreterObjectCallbacks {
    pub eq_w: ObjectKeyEqFn,
    pub hash_w: ObjectKeyHashFn,
    pub hash_str: HashStrHookFn,
    pub compares_by_identity: ComparesByIdentityHookFn,
}

impl PartialEq for InterpreterObjectCallbacks {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::fn_addr_eq(self.eq_w, other.eq_w)
            && std::ptr::fn_addr_eq(self.hash_w, other.hash_w)
            && std::ptr::fn_addr_eq(self.hash_str, other.hash_str)
            && std::ptr::fn_addr_eq(self.compares_by_identity, other.compares_by_identity)
    }
}

impl Eq for InterpreterObjectCallbacks {}

static INTERPRETER_OBJECT_CALLBACKS: OnceLock<InterpreterObjectCallbacks> = OnceLock::new();

/// Install the process-global object-key callbacks.
///
/// The first call sets the registry. An identical repeat is a no-op.
/// A different second value panics: production installs one set at boot
/// (`init_jit_hooks` and the JIT-driver fallback both call setup).
pub fn register_interpreter_object_callbacks(cb: InterpreterObjectCallbacks) {
    if let Err(attempted) = INTERPRETER_OBJECT_CALLBACKS.set(cb) {
        let existing = INTERPRETER_OBJECT_CALLBACKS
            .get()
            .expect("object callbacks occupied after a failed set");
        if *existing != attempted {
            panic!("interpreter object callbacks already registered with a different value");
        }
    }
}

/// Copy of the installed callbacks, or `None` before boot.
///
/// Boot and tests read this. Annotated call-time eq/hash go through
/// `interpreter_callbacks`, not this four-pointer `Option`.
pub fn interpreter_object_callbacks() -> Option<InterpreterObjectCallbacks> {
    INTERPRETER_OBJECT_CALLBACKS.get().copied()
}

/// The installed callback table, or null before boot.
///
/// `rlib/jit.py` `elidable`: boot registers the callbacks once
/// (`init_jit_hooks`) before the first custom table and before any trace,
/// so the result is a constant of the running process, as `space.eq_w` and
/// `space.hash_w` are prebuilt constants in the translated interpreter.
///
/// The caller loads `eq_w` / `hash_w` from the table and calls it. The
/// functions stored in that field are the call's `c_graphs` (`rpbc.py`
/// `FunctionReprBase.call`); a function pointer returned from here would
/// carry no such set, and a trace that reaches the call would abort.
#[majit_macros::elidable]
fn interpreter_callbacks() -> *const InterpreterObjectCallbacks {
    match INTERPRETER_OBJECT_CALLBACKS.get() {
        Some(cb) => cb,
        None => std::ptr::null(),
    }
}

/// Installed `hash_str`, or `None` before boot. Elidable for the reason
/// given on `interpreter_callbacks`.
#[cfg(not(test))]
#[majit_macros::elidable]
pub(crate) fn interpreter_hash_str() -> Option<HashStrHookFn> {
    INTERPRETER_OBJECT_CALLBACKS
        .get()
        .copied()
        .map(|cb| cb.hash_str)
}

/// Installed `compares_by_identity`, or `None` before boot. Elidable for
/// the reason given on `interpreter_callbacks`.
#[cfg(not(test))]
#[majit_macros::elidable]
pub(crate) fn interpreter_compares_by_identity() -> Option<ComparesByIdentityHookFn> {
    INTERPRETER_OBJECT_CALLBACKS
        .get()
        .copied()
        .map(|cb| cb.compares_by_identity)
}

/// Test-only owner gate for process-global object callbacks. Independent of
/// [`crate::gc_hook::hook_test_guard`] / `HOOK_TEST_LOCK`: tests that need
/// both take `hook_test_guard` first, then this guard, so the two locks
/// cannot deadlock.
#[cfg(test)]
mod object_callbacks_test_owner {
    use super::InterpreterObjectCallbacks;
    use crate::dict_eq_hook::{ComparesByIdentityHookFn, HashStrHookFn};
    use crate::dictmultiobject::{ObjectKeyEqFn, ObjectKeyHashFn};
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Serializes tests that publish per-thread-visible object callbacks.
    static TEST_LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
    static TEST_OWNER: AtomicU64 = AtomicU64::new(0);
    static TEST_SLOTS: parking_lot::Mutex<Option<ObjectCallbackTestSlots>> =
        parking_lot::Mutex::new(None);

    thread_local! {
        static TEST_THREAD_TAG: u8 = const { 0 };
    }

    fn test_thread_tag() -> u64 {
        TEST_THREAD_TAG.with(|tag| tag as *const u8 as u64)
    }

    /// Same owner-tag check as `gc_hook::hook_test_effects_visible`: empty
    /// owner or this thread. Combined with `TEST_SLOTS == None` when no
    /// guard is held, tests that skip the guard see no override.
    fn test_effects_visible() -> bool {
        let owner = TEST_OWNER.load(Ordering::Acquire);
        owner == 0 || owner == test_thread_tag()
    }

    /// Partial callback install. Unused fields stay `None` so
    /// `has_hash_str_hook` / `try_compares_by_identity` keep the no-hook
    /// answer those tests asserted under TLS.
    #[derive(Clone, Copy, Default)]
    pub(crate) struct ObjectCallbackTestSlots {
        pub eq_w: Option<ObjectKeyEqFn>,
        pub hash_w: Option<ObjectKeyHashFn>,
        pub hash_str: Option<HashStrHookFn>,
        pub compares_by_identity: Option<ComparesByIdentityHookFn>,
    }

    pub struct ObjectCallbacksTestGuard {
        _lock: parking_lot::MutexGuard<'static, ()>,
    }

    fn take_lock() -> parking_lot::MutexGuard<'static, ()> {
        TEST_LOCK.try_lock().unwrap_or_else(|| {
            let _blocked = majit_gc::gc_sync::before_external_block();
            TEST_LOCK.lock()
        })
    }

    fn store_slots(slots: ObjectCallbackTestSlots) {
        *TEST_SLOTS.lock() = Some(slots);
        TEST_OWNER.store(test_thread_tag(), Ordering::Release);
    }

    /// Take the test lock and publish `cb` (every field `Some`) until the
    /// guard drops. Drop clears the slots so a panic cannot leave them
    /// installed.
    pub fn object_callbacks_test_guard(cb: InterpreterObjectCallbacks) -> ObjectCallbacksTestGuard {
        object_callbacks_test_slots(ObjectCallbackTestSlots {
            eq_w: Some(cb.eq_w),
            hash_w: Some(cb.hash_w),
            hash_str: Some(cb.hash_str),
            compares_by_identity: Some(cb.compares_by_identity),
        })
    }

    /// Partial install: only the `Some` fields are visible to the owner
    /// thread.
    pub fn object_callbacks_test_slots(slots: ObjectCallbackTestSlots) -> ObjectCallbacksTestGuard {
        let lock = take_lock();
        store_slots(slots);
        ObjectCallbacksTestGuard { _lock: lock }
    }

    impl ObjectCallbacksTestGuard {
        /// Replace the installed slots while this guard owns the test lock.
        pub fn set_slots(&self, slots: ObjectCallbackTestSlots) {
            store_slots(slots);
        }

        pub fn set_eq_w(&self, eq_w: Option<ObjectKeyEqFn>) {
            let mut current = test_slots_unlocked().unwrap_or_default();
            current.eq_w = eq_w;
            store_slots(current);
        }

        pub fn set_hash_w(&self, hash_w: Option<ObjectKeyHashFn>) {
            let mut current = test_slots_unlocked().unwrap_or_default();
            current.hash_w = hash_w;
            store_slots(current);
        }

        pub fn set_hash_str(&self, hash_str: Option<HashStrHookFn>) {
            let mut current = test_slots_unlocked().unwrap_or_default();
            current.hash_str = hash_str;
            store_slots(current);
        }

        pub fn set_compares_by_identity(
            &self,
            compares_by_identity: Option<ComparesByIdentityHookFn>,
        ) {
            let mut current = test_slots_unlocked().unwrap_or_default();
            current.compares_by_identity = compares_by_identity;
            store_slots(current);
        }
    }

    fn test_slots_unlocked() -> Option<ObjectCallbackTestSlots> {
        *TEST_SLOTS.lock()
    }

    pub(crate) fn test_object_callback_slots() -> Option<ObjectCallbackTestSlots> {
        if !test_effects_visible() {
            return None;
        }
        *TEST_SLOTS.lock()
    }

    impl Drop for ObjectCallbacksTestGuard {
        fn drop(&mut self) {
            *TEST_SLOTS.lock() = None;
            TEST_OWNER.store(0, Ordering::Release);
        }
    }
}

#[cfg(test)]
pub(crate) use object_callbacks_test_owner::{
    ObjectCallbackTestSlots, ObjectCallbacksTestGuard, object_callbacks_test_guard,
    object_callbacks_test_slots, test_object_callback_slots,
};

/// `setobject.py` `newset` / `r_dict(space.eq_w, space.hash_w)`: the
/// function item stored on a custom table as `fnkeyeq`.
///
/// The stored word is this item (`dictdef.py` `DictKey.update_rdict_annotations`
/// SomePBC), not a registry trampoline. At call time the registry is
/// read through `interpreter_callbacks`. pyre-object unit tests install a
/// test-guard `eq_w` on the owner thread; that callback wins so a
/// sibling test's process registry cannot replace it. With no guard,
/// tests stay on the builtin ladder: the process `OnceLock` may already
/// hold another test's always-true `eq_w`.
pub unsafe fn space_eq_w(a: PyObjectRef, b: PyObjectRef) -> bool {
    #[cfg(test)]
    if let Some(eq) = test_object_callback_slots().and_then(|s| s.eq_w) {
        return eq(a, b);
    }
    #[cfg(test)]
    {
        crate::dictmultiobject::dict_keys_equal(a, b)
    }
    #[cfg(not(test))]
    {
        let callbacks = interpreter_callbacks();
        if callbacks.is_null() {
            crate::dictmultiobject::dict_keys_equal(a, b)
        } else {
            ((*callbacks).eq_w)(a, b)
        }
    }
}

/// `setobject.py` `newset` / `r_dict(space.eq_w, space.hash_w)`: the
/// function item stored on a custom table as `fnkeyhash`, and
/// `space.hash_w` at a site with no custom table (Empty/EmptyKwargs
/// lookups that hash only to raise for unhashable keys).
///
/// The stored word is this item. At call time the registry is read
/// through `interpreter_callbacks`; absent,
/// [`crate::dict_eq_hook::missing_hash_hook`]. pyre-object unit tests
/// install a test-guard `hash_w` on the owner thread; that callback
/// wins so a sibling test's process registry cannot replace it.
pub unsafe fn space_hash_w(obj: PyObjectRef) -> i64 {
    #[cfg(test)]
    if let Some(hash) = test_object_callback_slots().and_then(|s| s.hash_w) {
        return hash(obj);
    }
    let callbacks = interpreter_callbacks();
    if callbacks.is_null() {
        crate::dict_eq_hook::missing_hash_hook()
    } else {
        ((*callbacks).hash_w)(obj)
    }
}

/// Object-dict / object-set hasher policy: `r_dict(space.eq_w, space.hash_w)`.
///
/// Every build stores the function items. The registry trampoline is
/// never written into `fnkeyeq` / `fnkeyhash`.
pub fn object_key_build_hasher() -> ObjectKeyBuildHasher {
    ObjectKeyBuildHasher::with_callbacks(space_eq_w, space_hash_w)
}

/// Memoized exact-str hash: `unicodeobject.py` `unicode_hash` /
/// `rstr.py` `ll_strhash`, the digest
/// `w_dict_lookup_or_null_unicode_strategy` / `w_dict_index_of_unicode_locked` use.
///
/// # Safety
/// `obj` must be an exact `W_UnicodeObject`.
pub unsafe fn unicode_object_key_hash(obj: PyObjectRef) -> i64 {
    crate::unicodeobject::w_str_hash_memoized(obj)
}

/// Exact-str WTF-8 equality, identity first. The typed comparison
/// `dict_entries_index_of_unicode_str_hashed` uses via `TypeDictLookupKey`.
///
/// # Safety
/// `a` and `b` must be valid `PyObjectRef`s (null tolerated).
pub unsafe fn unicode_object_key_eq(a: PyObjectRef, b: PyObjectRef) -> bool {
    if std::ptr::eq(a, b) {
        return true;
    }
    if a.is_null() || b.is_null() {
        return false;
    }
    crate::unicodeobject::is_str(a)
        && crate::unicodeobject::is_str(b)
        && crate::w_str_get_wtf8(a).as_bytes() == crate::w_str_get_wtf8(b).as_bytes()
}

/// Unicode-dict hasher policy: `r_dict(unicode_eq, unicode_hash)`.
pub fn unicode_key_build_hasher() -> ObjectKeyBuildHasher {
    ObjectKeyBuildHasher::with_callbacks(unicode_object_key_eq, unicode_object_key_hash)
}

/// Direct `fnkeyeq` or `fnkeyhash` function item stored on a custom table
/// (`rordereddict.py` `get_ll_dict`). `codewriter.py` stamps
/// `jitcode.fnaddr = getfunctionptr(graph)`; `pyjitpl.py`
/// `MIFrame._do_residual_or_indirect_call` resolves that word through
/// `bytecode_for_address`.
#[derive(Clone, Copy)]
pub enum ObjectCallbackFn {
    Eq(ObjectKeyEqFn),
    Hash(ObjectKeyHashFn),
}

impl ObjectCallbackFn {
    /// Native address of the function item, the word `getfunctionptr`
    /// would return (`codewriter.py`).
    pub fn addr(self) -> usize {
        match self {
            ObjectCallbackFn::Eq(f) => f as *const () as usize,
            ObjectCallbackFn::Hash(f) => f as *const () as usize,
        }
    }
}

/// One published object-key callback, with the FunDecl path
/// `CallControl.get_jitcode` / `bytecode_for_address` key on.
#[derive(Clone, Copy)]
pub struct ObjectCallbackFnAddrCarrier {
    pub path: &'static str,
    pub func: ObjectCallbackFn,
}

// Safety: every field is a `'static` path or a process-global function
// pointer word; sharing across threads is sound.
unsafe impl Sync for ObjectCallbackFnAddrCarrier {}

/// Link-time registry of interpreter object-key trampolines.
/// `distributed_slice` rejects wasm32; that target fills
/// [`WASM_OBJECT_CALLBACK_FNADDRS`] from a constructor instead. Read both
/// through [`for_each_object_callback_fnaddr`].
#[cfg(not(target_arch = "wasm32"))]
#[::linkme::distributed_slice]
pub static PYRE_OBJECT_CALLBACK_FNADDRS: [ObjectCallbackFnAddrCarrier] = [..];

#[cfg(target_arch = "wasm32")]
pub static WASM_OBJECT_CALLBACK_FNADDRS: std::sync::Mutex<Vec<ObjectCallbackFnAddrCarrier>> =
    std::sync::Mutex::new(Vec::new());

#[cfg(target_arch = "wasm32")]
pub fn register_object_callback_fncarrier(carrier: ObjectCallbackFnAddrCarrier) {
    WASM_OBJECT_CALLBACK_FNADDRS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(carrier);
}

/// Visit the four local direct items, then every link-time carrier.
///
/// The table owns these pointers (`rordereddict.py` `get_ll_dict`
/// `fnkeyeq` / `fnkeyhash`). `codewriter.py` sets
/// `jitcode.fnaddr = getfunctionptr(graph)`; the walker
/// (`pyjitpl.py` `MIFrame._do_residual_or_indirect_call`) looks the live
/// address up through `bytecode_for_address`. Generated word-ABI adapters
/// are a different address.
pub fn for_each_object_callback_fnaddr(mut visit: impl FnMut(&'static str, usize)) {
    visit(
        concat!(module_path!(), "::space_eq_w"),
        space_eq_w as *const () as usize,
    );
    visit(
        concat!(module_path!(), "::space_hash_w"),
        space_hash_w as *const () as usize,
    );
    visit(
        concat!(module_path!(), "::unicode_object_key_eq"),
        unicode_object_key_eq as *const () as usize,
    );
    visit(
        concat!(module_path!(), "::unicode_object_key_hash"),
        unicode_object_key_hash as *const () as usize,
    );
    #[cfg(not(target_arch = "wasm32"))]
    for carrier in PYRE_OBJECT_CALLBACK_FNADDRS {
        visit(carrier.path, carrier.func.addr());
    }
    #[cfg(target_arch = "wasm32")]
    for carrier in WASM_OBJECT_CALLBACK_FNADDRS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
    {
        visit(carrier.path, carrier.func.addr());
    }
}

/// Publish a direct object-key callback function item into
/// [`dict_callbacks::PYRE_OBJECT_CALLBACK_FNADDRS`] so
/// `build_jit_trace_fnaddrs` can bind `bytecode_for_address` to the table
/// field (`pyjitpl.py` `MIFrame._do_residual_or_indirect_call`).
///
/// Expands in the caller's module. Path is `{module}::{fn}`.
#[macro_export]
macro_rules! object_callback_fnaddr {
    (eq $f:ident) => {
        $crate::object_callback_fnaddr!(@carrier $f, Eq);
    };
    (hash $f:ident) => {
        $crate::object_callback_fnaddr!(@carrier $f, Hash);
    };
    (@carrier $f:ident, $variant:ident) => {
        $crate::mapdict::__paste::paste! {
            #[cfg(not(target_arch = "wasm32"))]
            #[::linkme::distributed_slice($crate::dict_callbacks::PYRE_OBJECT_CALLBACK_FNADDRS)]
            #[allow(non_upper_case_globals)]
            static [<$f _FNADDRS>]: $crate::dict_callbacks::ObjectCallbackFnAddrCarrier =
                $crate::dict_callbacks::ObjectCallbackFnAddrCarrier {
                    path: ::core::concat!(::core::module_path!(), "::", stringify!($f)),
                    func: $crate::dict_callbacks::ObjectCallbackFn::$variant($f),
                };

            #[cfg(target_arch = "wasm32")]
            #[::ctor::ctor(unsafe)]
            #[allow(non_snake_case)]
            fn [<__register_ $f _fnaddrs>]() {
                $crate::dict_callbacks::register_object_callback_fncarrier(
                    $crate::dict_callbacks::ObjectCallbackFnAddrCarrier {
                        path: ::core::concat!(::core::module_path!(), "::", stringify!($f)),
                        func: $crate::dict_callbacks::ObjectCallbackFn::$variant($f),
                    },
                );
            }
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dictmultiobject::{
        BytesDictStorage, IntDictStorage, ObjectDictStorage, ObjectKeyBuildHasher,
        object_dict_storage_new,
    };
    use crate::identitydict::IdentityDictStorage;
    use crate::rordereddict::RDict;
    use crate::setobject::SetItemsStorage;
    use std::mem::size_of;

    unsafe fn test_eq_a(_a: PyObjectRef, _b: PyObjectRef) -> bool {
        true
    }
    unsafe fn test_hash_a(_obj: PyObjectRef) -> i64 {
        1
    }
    unsafe fn test_hash_str_a(_ptr: *const u8, _len: usize) -> i64 {
        1
    }
    unsafe fn test_compares_a(_w_type: PyObjectRef) -> bool {
        false
    }
    unsafe fn test_eq_b(_a: PyObjectRef, _b: PyObjectRef) -> bool {
        false
    }
    unsafe fn test_hash_b(_obj: PyObjectRef) -> i64 {
        2
    }
    unsafe fn test_hash_str_b(_ptr: *const u8, _len: usize) -> i64 {
        2
    }
    unsafe fn test_compares_b(_w_type: PyObjectRef) -> bool {
        true
    }

    fn test_cb_a() -> InterpreterObjectCallbacks {
        InterpreterObjectCallbacks {
            eq_w: test_eq_a,
            hash_w: test_hash_a,
            hash_str: test_hash_str_a,
            compares_by_identity: test_compares_a,
        }
    }

    fn test_cb_b() -> InterpreterObjectCallbacks {
        InterpreterObjectCallbacks {
            eq_w: test_eq_b,
            hash_w: test_hash_b,
            hash_str: test_hash_str_b,
            compares_by_identity: test_compares_b,
        }
    }

    fn assert_hasher_fns(hasher: ObjectKeyBuildHasher, eq: ObjectKeyEqFn, hash: ObjectKeyHashFn) {
        assert!(std::ptr::fn_addr_eq(hasher.fnkeyeq, eq));
        assert!(std::ptr::fn_addr_eq(hasher.fnkeyhash, hash));
    }

    #[test]
    fn object_and_unicode_tables_carry_expected_fn_addresses() {
        register_interpreter_object_callbacks(test_cb_a());
        register_interpreter_object_callbacks(test_cb_a());
        let object = object_dict_storage_new();
        assert_hasher_fns(*object.hash_builder(), space_eq_w, space_hash_w);

        let unicode = ObjectDictStorage::with_hasher(unicode_key_build_hasher());
        assert_hasher_fns(
            *unicode.hash_builder(),
            unicode_object_key_eq,
            unicode_object_key_hash,
        );
        let unicode_raw = crate::dictmultiobject::create_empty_unicode_key_dict();
        let unicode_in_place = unsafe { &*(unicode_raw as *const ObjectDictStorage) };
        assert_hasher_fns(
            *unicode_in_place.hash_builder(),
            unicode_object_key_eq,
            unicode_object_key_hash,
        );

        let set = SetItemsStorage::with_hasher(object_key_build_hasher());
        assert_hasher_fns(*set.hash_builder(), space_eq_w, space_hash_w);
    }

    #[test]
    fn copy_and_clone_keep_object_unicode_and_set_callbacks() {
        register_interpreter_object_callbacks(test_cb_a());
        let mut object = object_dict_storage_new();
        let cloned_object = object.clone_rooted();
        assert_hasher_fns(*cloned_object.hash_builder(), space_eq_w, space_hash_w);

        let mut unicode = ObjectDictStorage::with_hasher(unicode_key_build_hasher());
        let mut unicode_dest = object_dict_storage_new();
        unicode_dest.copy_from(&mut unicode);
        assert_hasher_fns(
            *unicode_dest.hash_builder(),
            unicode_object_key_eq,
            unicode_object_key_hash,
        );
        let cloned_unicode = unicode.clone_rooted();
        assert_hasher_fns(
            *cloned_unicode.hash_builder(),
            unicode_object_key_eq,
            unicode_object_key_hash,
        );

        let mut set = SetItemsStorage::with_hasher(object_key_build_hasher());
        let cloned_set = set.clone_rooted();
        assert_hasher_fns(*cloned_set.hash_builder(), space_eq_w, space_hash_w);
    }

    #[test]
    fn int_bytes_identity_storage_size_unchanged() {
        type Zst =
            RDict<u64, crate::PyObjectRef, crate::dictmultiobject::CachedObjectDigestBuildHasher>;
        let zst = size_of::<Zst>();
        assert_eq!(size_of::<IntDictStorage>(), zst);
        assert_eq!(size_of::<BytesDictStorage>(), zst);
        assert_eq!(size_of::<IdentityDictStorage>(), zst);
        assert_eq!(size_of::<ObjectDictStorage>(), zst + 2 * size_of::<usize>());
        assert_eq!(size_of::<SetItemsStorage>(), zst + 2 * size_of::<usize>());
    }

    #[test]
    fn two_tables_can_carry_distinct_callbacks() {
        let _guard = object_callbacks_test_guard(test_cb_a());
        let raising = ObjectDictStorage::with_hasher(ObjectKeyBuildHasher::with_callbacks(
            test_eq_b,
            test_hash_b,
        ));
        let ordinary = ObjectDictStorage::with_hasher(ObjectKeyBuildHasher::with_callbacks(
            test_eq_a,
            test_hash_a,
        ));
        assert_hasher_fns(*raising.hash_builder(), test_eq_b, test_hash_b);
        assert_hasher_fns(*ordinary.hash_builder(), test_eq_a, test_hash_a);
    }

    #[test]
    fn register_rejects_a_different_second_value() {
        register_interpreter_object_callbacks(test_cb_a());
        let panicked = std::panic::catch_unwind(|| {
            register_interpreter_object_callbacks(test_cb_b());
        });
        assert!(panicked.is_err());
        assert_eq!(interpreter_object_callbacks(), Some(test_cb_a()));
    }

    #[test]
    fn table_created_before_registration_hashes_through_deferred() {
        use crate::dictmultiobject::{ObjectKey, object_key_for};
        use std::sync::atomic::{AtomicUsize, Ordering};

        static HITS: AtomicUsize = AtomicUsize::new(0);
        unsafe fn counting_hash(obj: PyObjectRef) -> i64 {
            HITS.fetch_add(1, Ordering::Relaxed);
            if crate::is_int(obj) {
                crate::w_int_get_value(obj)
            } else {
                0
            }
        }

        crate::interp_exceptions::install_test_rpyexc();
        let table = object_dict_storage_new();
        assert_hasher_fns(*table.hash_builder(), space_eq_w, space_hash_w);

        unsafe {
            let key = crate::w_int_new(7);
            if interpreter_object_callbacks().is_none() {
                let _guard = object_callbacks_test_slots(ObjectCallbackTestSlots {
                    hash_w: Some(counting_hash),
                    ..Default::default()
                });
                let (ObjectKey(_), hash) = object_key_for(&table, key);
                assert_eq!(hash, 7);
                assert!(HITS.load(Ordering::Relaxed) >= 1);
            } else {
                let (_, hash) = object_key_for(&table, key);
                assert_eq!(hash, 1);
            }
        }
    }

    #[test]
    fn two_object_tables_use_their_own_hash_callbacks() {
        use crate::dictmultiobject::object_key_for;
        use std::sync::atomic::{AtomicUsize, Ordering};

        static HASH_A: AtomicUsize = AtomicUsize::new(0);
        static HASH_B: AtomicUsize = AtomicUsize::new(0);

        unsafe fn test_eq(a: PyObjectRef, b: PyObjectRef) -> bool {
            crate::dictmultiobject::dict_keys_equal(a, b)
        }
        unsafe fn test_hash_count_a(obj: PyObjectRef) -> i64 {
            HASH_A.fetch_add(1, Ordering::Relaxed);
            if crate::is_int(obj) {
                crate::w_int_get_value(obj).wrapping_add(100)
            } else {
                100
            }
        }
        unsafe fn test_hash_count_b(obj: PyObjectRef) -> i64 {
            HASH_B.fetch_add(1, Ordering::Relaxed);
            if crate::is_int(obj) {
                crate::w_int_get_value(obj).wrapping_add(200)
            } else {
                200
            }
        }

        crate::interp_exceptions::install_test_rpyexc();
        let _guard = object_callbacks_test_slots(ObjectCallbackTestSlots {
            eq_w: Some(test_eq),
            ..Default::default()
        });
        unsafe {
            let mut a = ObjectDictStorage::with_hasher(ObjectKeyBuildHasher::with_callbacks(
                test_eq,
                test_hash_count_a,
            ));
            let mut b = ObjectDictStorage::with_hasher(ObjectKeyBuildHasher::with_callbacks(
                test_eq,
                test_hash_count_b,
            ));
            let ka = crate::w_int_new(1);
            let kb = crate::w_int_new(2);
            let va = crate::w_int_new(10);
            let vb = crate::w_int_new(20);

            let mut ops_a = 0usize;
            let mut ops_b = 0usize;
            let (ok_a, ha) = object_key_for(&a, ka);
            ops_a += 1;
            a.insert_with_hash(ha as u64, ok_a, va);
            let (ok_b, hb) = object_key_for(&b, kb);
            ops_b += 1;
            b.insert_with_hash(hb as u64, ok_b, vb);

            let (ok_a, ha) = object_key_for(&a, ka);
            ops_a += 1;
            assert!(a.get_with_hash(ha as u64, &ok_a).is_some());
            let (ok_a, ha) = object_key_for(&a, ka);
            ops_a += 1;
            assert!(a.contains_with_hash(ha as u64, &ok_a));
            let (ok_a, ha) = object_key_for(&a, ka);
            ops_a += 1;
            assert!(a.remove_with_hash(ha as u64, &ok_a).is_some());
            let (ok_a, ha) = object_key_for(&a, ka);
            ops_a += 1;
            assert!(!a.contains_with_hash(ha as u64, &ok_a));
            let (ok_a, ha) = object_key_for(&a, ka);
            ops_a += 1;
            a.insert_with_hash(ha as u64, ok_a, va);

            let (ok_b, hb) = object_key_for(&b, kb);
            ops_b += 1;
            assert!(b.get_with_hash(hb as u64, &ok_b).is_some());
            let (ok_b, hb) = object_key_for(&b, kb);
            ops_b += 1;
            assert!(b.contains_with_hash(hb as u64, &ok_b));
            let (ok_b, hb) = object_key_for(&b, kb);
            ops_b += 1;
            assert!(b.remove_with_hash(hb as u64, &ok_b).is_some());
            let (ok_b, hb) = object_key_for(&b, kb);
            ops_b += 1;
            assert!(!b.contains_with_hash(hb as u64, &ok_b));

            assert_eq!(HASH_A.load(Ordering::Relaxed), ops_a);
            assert_eq!(HASH_B.load(Ordering::Relaxed), ops_b);
            assert_eq!(HASH_A.load(Ordering::Relaxed), 6);
            assert_eq!(HASH_B.load(Ordering::Relaxed), 5);
        }
    }

    #[test]
    fn two_set_tables_use_their_own_hash_callbacks() {
        use crate::dictmultiobject::object_key_for;
        use std::sync::atomic::{AtomicUsize, Ordering};

        static HASH_A: AtomicUsize = AtomicUsize::new(0);
        static HASH_B: AtomicUsize = AtomicUsize::new(0);

        unsafe fn test_eq(a: PyObjectRef, b: PyObjectRef) -> bool {
            crate::dictmultiobject::dict_keys_equal(a, b)
        }
        unsafe fn test_hash_count_a(obj: PyObjectRef) -> i64 {
            HASH_A.fetch_add(1, Ordering::Relaxed);
            if crate::is_int(obj) {
                crate::w_int_get_value(obj).wrapping_add(100)
            } else {
                100
            }
        }
        unsafe fn test_hash_count_b(obj: PyObjectRef) -> i64 {
            HASH_B.fetch_add(1, Ordering::Relaxed);
            if crate::is_int(obj) {
                crate::w_int_get_value(obj).wrapping_add(200)
            } else {
                200
            }
        }

        crate::interp_exceptions::install_test_rpyexc();
        let _guard = object_callbacks_test_slots(ObjectCallbackTestSlots {
            eq_w: Some(test_eq),
            ..Default::default()
        });
        unsafe {
            let mut a = SetItemsStorage::with_hasher(ObjectKeyBuildHasher::with_callbacks(
                test_eq,
                test_hash_count_a,
            ));
            let mut b = SetItemsStorage::with_hasher(ObjectKeyBuildHasher::with_callbacks(
                test_eq,
                test_hash_count_b,
            ));
            let ka = crate::w_int_new(1);
            let kb = crate::w_int_new(2);

            let (ok_a, ha) = object_key_for(&a, ka);
            a.insert_with_hash(ha as u64, ok_a, ());
            let (ok_b, hb) = object_key_for(&b, kb);
            b.insert_with_hash(hb as u64, ok_b, ());

            let (ok_a, ha) = object_key_for(&a, ka);
            assert!(a.contains_with_hash(ha as u64, &ok_a));
            let (ok_a, ha) = object_key_for(&a, ka);
            assert!(a.remove_with_hash(ha as u64, &ok_a).is_some());
            let (ok_a, ha) = object_key_for(&a, ka);
            assert!(!a.contains_with_hash(ha as u64, &ok_a));
            let (ok_a, ha) = object_key_for(&a, ka);
            a.insert_with_hash(ha as u64, ok_a, ());

            let (ok_b, hb) = object_key_for(&b, kb);
            assert!(b.contains_with_hash(hb as u64, &ok_b));
            let (ok_b, hb) = object_key_for(&b, kb);
            assert!(b.remove_with_hash(hb as u64, &ok_b).is_some());
            let (ok_b, hb) = object_key_for(&b, kb);
            assert!(!b.contains_with_hash(hb as u64, &ok_b));

            assert_eq!(HASH_A.load(Ordering::Relaxed), 5);
            assert_eq!(HASH_B.load(Ordering::Relaxed), 4);
        }
    }

    #[test]
    fn ll_keyeq_custom_passes_stored_key_first() {
        use crate::dictmultiobject::ObjectKey;
        use crate::longobject::w_long_new;
        use majit_rlib::rbigint::RBigInt as BigInt;
        use std::sync::atomic::{AtomicPtr, Ordering};

        static FIRST: AtomicPtr<crate::PyObject> = AtomicPtr::new(std::ptr::null_mut());
        static SECOND: AtomicPtr<crate::PyObject> = AtomicPtr::new(std::ptr::null_mut());

        unsafe fn record_eq(a: PyObjectRef, b: PyObjectRef) -> bool {
            FIRST.store(a, Ordering::Relaxed);
            SECOND.store(b, Ordering::Relaxed);
            false
        }
        unsafe fn collision_hash(_obj: PyObjectRef) -> i64 {
            42
        }

        crate::interp_exceptions::install_test_rpyexc();
        unsafe {
            let table = ObjectDictStorage::with_hasher(ObjectKeyBuildHasher::with_callbacks(
                record_eq,
                collision_hash,
            ));
            let stored = w_long_new(BigInt::from(i64::MAX) * BigInt::from(2));
            let incoming = w_long_new(BigInt::from(i64::MAX) * BigInt::from(2) + BigInt::from(1));
            assert!(!table.ll_keyeq_custom(ObjectKey(stored), ObjectKey(incoming)));
            assert_eq!(FIRST.load(Ordering::Relaxed), stored);
            assert_eq!(SECOND.load(Ordering::Relaxed), incoming);
        }
    }

    #[test]
    fn two_object_tables_use_their_own_eq_callbacks() {
        use crate::dictmultiobject::ObjectKey;
        use crate::longobject::w_long_new;
        use majit_rlib::rbigint::RBigInt as BigInt;
        use std::sync::atomic::{AtomicUsize, Ordering};

        static EQ_A: AtomicUsize = AtomicUsize::new(0);
        static EQ_B: AtomicUsize = AtomicUsize::new(0);

        unsafe fn eq_true(_a: PyObjectRef, _b: PyObjectRef) -> bool {
            EQ_A.fetch_add(1, Ordering::Relaxed);
            true
        }
        unsafe fn eq_false(a: PyObjectRef, b: PyObjectRef) -> bool {
            EQ_B.fetch_add(1, Ordering::Relaxed);
            std::ptr::eq(a, b)
        }
        unsafe fn collision_hash(_obj: PyObjectRef) -> i64 {
            42
        }

        crate::interp_exceptions::install_test_rpyexc();
        unsafe {
            let a = ObjectDictStorage::with_hasher(ObjectKeyBuildHasher::with_callbacks(
                eq_true,
                collision_hash,
            ));
            let b = ObjectDictStorage::with_hasher(ObjectKeyBuildHasher::with_callbacks(
                eq_false,
                collision_hash,
            ));
            let ka = w_long_new(BigInt::from(i64::MAX) * BigInt::from(2));
            let kb = w_long_new(BigInt::from(i64::MAX) * BigInt::from(2) + BigInt::from(1));
            assert!(a.ll_keyeq_custom(ObjectKey(ka), ObjectKey(kb)));
            assert!(!b.ll_keyeq_custom(ObjectKey(ka), ObjectKey(kb)));
            assert_eq!(EQ_A.load(Ordering::Relaxed), 1);
            assert_eq!(EQ_B.load(Ordering::Relaxed), 1);
        }
    }

    #[test]
    fn unicode_table_eq_is_exact_str_compare() {
        use crate::dictmultiobject::ObjectKey;
        crate::interp_exceptions::install_test_rpyexc();
        unsafe {
            let table = ObjectDictStorage::with_hasher(unicode_key_build_hasher());
            let a = crate::w_str_new("same");
            let b = crate::w_str_new("same");
            let c = crate::w_str_new("other");
            assert!(table.ll_keyeq_custom(ObjectKey(a), ObjectKey(b)));
            assert!(!table.ll_keyeq_custom(ObjectKey(a), ObjectKey(c)));
        }
    }

    #[test]
    fn colliding_keys_run_ll_keyeq_custom() {
        use crate::dictmultiobject::{ObjectKey, object_key_for};
        use crate::longobject::w_long_new;
        use majit_rlib::rbigint::RBigInt as BigInt;
        use std::sync::atomic::{AtomicUsize, Ordering};

        static EQ_HITS: AtomicUsize = AtomicUsize::new(0);

        unsafe fn counting_eq(a: PyObjectRef, b: PyObjectRef) -> bool {
            EQ_HITS.fetch_add(1, Ordering::Relaxed);
            crate::dictmultiobject::dict_keys_equal(a, b)
        }
        unsafe fn collision_hash(_obj: PyObjectRef) -> i64 {
            42
        }

        crate::interp_exceptions::install_test_rpyexc();
        let _guard = object_callbacks_test_slots(ObjectCallbackTestSlots {
            eq_w: Some(counting_eq),
            ..Default::default()
        });
        unsafe {
            let mut table = ObjectDictStorage::with_hasher(ObjectKeyBuildHasher::with_callbacks(
                counting_eq,
                collision_hash,
            ));
            let ka = w_long_new(BigInt::from(i64::MAX) * BigInt::from(2));
            let kb = w_long_new(BigInt::from(i64::MAX) * BigInt::from(2) + BigInt::from(1));
            let va = crate::w_int_new(10);
            let vb = crate::w_int_new(20);
            let (ok_a, ha) = object_key_for(&table, ka);
            table.insert_with_hash(ha as u64, ok_a, va);
            let (ok_b, hb) = object_key_for(&table, kb);
            table.insert_with_hash(hb as u64, ok_b, vb);
            assert_eq!(ha, 42);
            assert_eq!(hb, 42);
            assert!(table.get_with_hash(ha as u64, &ObjectKey(ka)).is_some());
            assert!(table.get_with_hash(hb as u64, &ObjectKey(kb)).is_some());

            EQ_HITS.store(0, Ordering::Relaxed);
            assert!(!table.ll_keyeq_custom(ObjectKey(ka), ObjectKey(kb)));
            assert!(table.ll_keyeq_custom(ObjectKey(ka), ObjectKey(ka)));
            assert_eq!(EQ_HITS.load(Ordering::Relaxed), 2);
        }
    }

    #[test]
    fn deferred_table_eq_and_hash_use_deferred_callbacks() {
        use crate::dictmultiobject::ObjectKey;
        use std::sync::atomic::{AtomicUsize, Ordering};

        static EQ_HITS: AtomicUsize = AtomicUsize::new(0);
        static HASH_HITS: AtomicUsize = AtomicUsize::new(0);

        unsafe fn counting_eq(a: PyObjectRef, b: PyObjectRef) -> bool {
            EQ_HITS.fetch_add(1, Ordering::Relaxed);
            crate::dictmultiobject::dict_keys_equal(a, b)
        }
        unsafe fn counting_hash(obj: PyObjectRef) -> i64 {
            HASH_HITS.fetch_add(1, Ordering::Relaxed);
            if crate::is_int(obj) {
                crate::w_int_get_value(obj)
            } else {
                0
            }
        }

        crate::interp_exceptions::install_test_rpyexc();
        let table = object_dict_storage_new();
        assert_hasher_fns(*table.hash_builder(), space_eq_w, space_hash_w);

        unsafe {
            let a = crate::w_int_new(7);
            let b = crate::w_int_new(7);
            let c = crate::w_int_new(8);
            if interpreter_object_callbacks().is_none() {
                let _guard = object_callbacks_test_slots(ObjectCallbackTestSlots {
                    eq_w: Some(counting_eq),
                    hash_w: Some(counting_hash),
                    ..Default::default()
                });
                assert!(table.ll_keyeq_custom(ObjectKey(a), ObjectKey(b)));
                assert!(!table.ll_keyeq_custom(ObjectKey(a), ObjectKey(c)));
                assert_eq!(table.ll_keyhash_custom(ObjectKey(a)), 7);
                assert!(EQ_HITS.load(Ordering::Relaxed) >= 2);
                assert!(HASH_HITS.load(Ordering::Relaxed) >= 1);
            } else {
                let equal = table.ll_keyeq_custom(ObjectKey(a), ObjectKey(b));
                let _ = table.ll_keyhash_custom(ObjectKey(a));
                let _ = equal;
            }
        }
    }

    #[test]
    fn for_each_object_callback_fnaddr_yields_direct_local_items() {
        let expected = [
            (
                "pyre_object::dict_callbacks::space_eq_w",
                space_eq_w as *const () as usize,
            ),
            (
                "pyre_object::dict_callbacks::space_hash_w",
                space_hash_w as *const () as usize,
            ),
            (
                "pyre_object::dict_callbacks::unicode_object_key_eq",
                unicode_object_key_eq as *const () as usize,
            ),
            (
                "pyre_object::dict_callbacks::unicode_object_key_hash",
                unicode_object_key_hash as *const () as usize,
            ),
        ];
        let mut found = [None; 4];
        for_each_object_callback_fnaddr(|path, addr| {
            for (i, (want_path, _)) in expected.iter().enumerate() {
                if path == *want_path {
                    found[i] = Some(addr);
                }
            }
        });
        for (i, (path, want_addr)) in expected.iter().enumerate() {
            assert_eq!(found[i], Some(*want_addr), "{path}");
        }
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_object__dict_callbacks.rs"
    ));
}
