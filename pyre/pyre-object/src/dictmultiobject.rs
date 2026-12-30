//! W_DictMultiObject family — Python `dict` types.
//!
//! PyPy equivalent: `pypy/objspace/std/dictmultiobject.py`.
//!
//! Hosts the `W_DictMultiObject` Rust trait + concrete subclasses
//! `W_DictObject` (regular dict, `:313-325`) and `W_ModuleDictObject`
//! (module / globals dict backed by `ModuleDictStrategy` per
//! `pypy/objspace/std/celldict.py`).  The cutover lifted
//! pyre's `DictStorage`-based module-dict path out of
//! `pyre-interpreter/executioncontext.rs` and into a sibling
//! `celldict.rs` so the upstream strategy-per-W_Root model holds.
//!
//! Supports arbitrary PyObjectRef keys (int, str, etc.). Object-strategy
//! equality is the addressed table's `fnkeyeq` (`ll_keyeq_custom`); the
//! Rust `Eq`/`Equivalent` probe is identity plus the builtin type ladder.
//!
//! ## Phase C-3 strategy dispatch status
//!
//! All eight W_DictMultiObject accessors route through
//! `w_dict_get_strategy(obj).method(obj, ...)` polymorphic dispatch
//! (PyPy's `w_dict.get_strategy().method(w_dict, ...)` shape):
//!
//! - `w_dict_setitem_str` → `dictmultiobject.py`
//! - `w_dict_getitem_str` → `:103-105`
//! - `w_dict_clear` → `:148-152` (`descr_clear`)
//! - `w_dict_items` → `:117-121`
//! - `w_dict_store` → `:97-99 setitem`
//! - `w_dict_lookup` → `:93-95 getitem`
//! - `w_dict_delitem` → `:101-102`
//! - `w_dict_len` → `:107-109 length`
//!
//! ## Field-deletion status (TODO queue)
//!
//! - `pyre-interpreter::DictStorage` struct: legacy str-keyed
//!   storage retained until its remaining translation funnels migrate.

#![allow(unsafe_op_in_unsafe_fn)]

pub use crate::dictstrategy::DictStrategy;

use crate::gc_hook::{GCREF, GCREFOpaque};
use crate::pyobject::*;
use crate::unicodeobject::Utf8Str;
use std::sync::atomic::{AtomicPtr, Ordering, fence};

/// `pypy/objspace/std/dictmultiobject.py ObjectDictStrategy`
/// — `r_dict(space.eq_w, space.hash_w)` key type.
///
/// `get_ll_dict` stores `DICTKEY = r_key.lowleveltype` (`OBJECTPTR`) and,
/// because this `r_dict` is not fasthash, the digest once in `f_hash`
/// (`ll_hash_from_cache`). The hash gate is
/// `entries.entry_hash(d, i) == hash` in `ll_dict_lookup`, then
/// `d.keyeq(checkingkey, key)` with the stored key first — full equality
/// is `ll_keyeq_custom` on the addressed table.
///
/// GC-move stability: the digest in `Entry.f_hash` is `space.hash_w` at
/// insert, content-derived, not an address. Young-gen may move the
/// pointer word; `walk_gc_refs` visits that word and leaves `f_hash`
/// untouched. See `identitydict.rs IdentityKey` for the contrasting
/// pointer-hashed case.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct ObjectKey(pub PyObjectRef);

impl std::hash::Hash for ObjectKey {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        // Digest lives in `Entry.f_hash` (`ll_hash_from_cache`). Object-strategy
        // table ops pass that digest to `*_with_hash` and never call this.
        // `hash_w` is fallible and a collection point; the pointer is not the
        // digest (`ObjectDictStrategy`).
        let _ = (self, state);
        unreachable!("ObjectKey digest lives in Entry.f_hash; use *_with_hash");
    }
}

impl PartialEq for ObjectKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        // Callback-free probe only. `ll_dict_lookup` runs
        // `keyeq(checkingkey, key)` with the *stored* key on the left
        // (`rordereddict.py`). `Equivalent` compares `probe.equivalent(&stored)`,
        // so `self` is the incoming key and `other` the one already in the
        // bucket; hand them over stored-left.
        unsafe { dict_keys_equal(other.0, self.0) }
    }
}

impl Eq for ObjectKey {}

impl crate::rordereddict::EntryDummy for ObjectKey {
    fn dummy() -> Self {
        Self(std::ptr::null_mut())
    }
}

impl crate::rordereddict::DirectCompare for ObjectKey {
    #[inline]
    fn direct_compare(&self, key: &Self) -> bool {
        // Same pending-rpyexc rule and placement as `dict_keys_equal`.
        if crate::interp_exceptions::rpyexc_occurred() {
            return false;
        }
        std::ptr::eq(self.0, key.0)
    }
}

/// Probe whose address is re-read from a shadow-stack slot on every
/// comparison. `rordereddict.py` `ll_dict_lookup` keeps `key` as a live
/// GC var; `framework.py` `gct_direct_call` / shadowstack `push_roots` /
/// `pop_roots` reloads it after every `keyeq`.
struct RootedObjectKey {
    slot: usize,
}

impl crate::rordereddict::Equivalent<ObjectKey> for RootedObjectKey {
    #[inline]
    fn direct_compare(&self, k: &ObjectKey) -> bool {
        if crate::interp_exceptions::rpyexc_occurred() {
            return false;
        }
        std::ptr::eq(crate::gc_roots::shadow_stack_get(self.slot), k.0)
    }

    #[inline]
    fn equivalent(&self, k: &ObjectKey) -> bool {
        // Callback-free probe only. Stored-left, matching `ObjectKey::eq` /
        // `keyeq(checkingkey, key)`.
        unsafe { dict_keys_equal(k.0, crate::gc_roots::shadow_stack_get(self.slot)) }
    }
}

/// `BytesDictStrategy` key: the `str` the `W_BytesObject` holds.
///
/// `unerase` yields that block; `wrap` builds a `bytes` object on it
/// (`w_bytes_from_block`) instead of copying the characters.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct BytesKey(pub *mut crate::bytesobject::BytesBlock);

impl BytesKey {
    /// The block's `chars`, the same slice `[u8]` hashing and equality see.
    pub fn as_bytes(&self) -> &[u8] {
        unsafe { crate::bytesobject::bytes_block_chars(self.0) }
    }
}

impl std::hash::Hash for BytesKey {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        // `BytesDictStrategy` keys are the STR (`rstr.py`); `ll_strhash`
        // reads `s.hash` and computes it only while the slot is 0.
        state.write_i64(crate::lowlevel_string::ll_strhash(
            self.0 as *mut crate::unicodeobject::Utf8Str,
        ) as i64);
    }
}

impl PartialEq for BytesKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_bytes() == other.as_bytes()
    }
}

impl Eq for BytesKey {}

impl crate::rordereddict::EntryDummy for BytesKey {
    fn dummy() -> Self {
        Self(std::ptr::null_mut())
    }
}

impl crate::rordereddict::DirectCompare for BytesKey {
    #[inline]
    fn direct_compare(&self, key: &Self) -> bool {
        std::ptr::eq(self.0, key.0)
    }
}

impl std::fmt::Debug for BytesKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.0.is_null() {
            return f.write_str("BytesKey(null)");
        }
        std::fmt::Debug::fmt(self.as_bytes(), f)
    }
}

/// `UnicodeDictStrategy` key: the `W_UnicodeObject` itself.
///
/// `UnicodeDictStrategy.unwrap` returns the wrapped object and `wrap` returns
/// it unchanged (`dictmultiobject.py`), so the key is one GC object pointer,
/// like [`ObjectKey`]. Hashing and equality are `unicode_hash` /
/// `unicode_eq`: neither runs user code, so a probe over these keys cannot
/// raise and cannot call back into the dict.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct UnicodeKey(pub PyObjectRef);

impl UnicodeKey {
    /// The `_utf8` payload `W_UnicodeObject.eq_w` compares.
    pub fn as_wtf8(&self) -> &rustpython_wtf8::Wtf8 {
        unsafe { crate::w_str_get_wtf8(self.0) }
    }
}

impl std::hash::Hash for UnicodeKey {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        // `unicode_hash` is `W_UnicodeObject.hash_w`: the digest memoized on
        // the string, computed only while the slot is 0.
        state.write_i64(unsafe { crate::unicodeobject::w_str_hash_memoized(self.0) });
    }
}

impl PartialEq for UnicodeKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        // `unicode_eq` is `W_UnicodeObject.eq_w`: `_utf8 == _utf8`.
        unsafe { crate::unicodeobject::w_str_eq_w(self.0, other.0) }
    }
}

impl Eq for UnicodeKey {}

impl crate::rordereddict::EntryDummy for UnicodeKey {
    fn dummy() -> Self {
        Self(std::ptr::null_mut())
    }
}

impl crate::rordereddict::DirectCompare for UnicodeKey {
    #[inline]
    fn direct_compare(&self, key: &Self) -> bool {
        std::ptr::eq(self.0, key.0)
    }
}

impl std::fmt::Debug for UnicodeKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.0.is_null() {
            return f.write_str("UnicodeKey(null)");
        }
        std::fmt::Debug::fmt(unsafe { crate::w_str_get_wtf8(self.0) }, f)
    }
}

/// Hash adapter for an `r_dict` key whose Python hash was already computed.
///
/// `rordereddict` feeds that cached integer directly into its table, and so
/// does this: the digest is already `space.hash_w(obj)`, and a second hash of
/// it would be pure cost.  Clustering on keys that share low bits is what
/// `ll_dict_lookup`'s perturb loop handles (`rordereddict.py`).
#[derive(Default)]
pub struct ObjectKeyHasher(u64);

impl std::hash::Hasher for ObjectKeyHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let n = bytes.len().min(8);
        let mut shift = 0;
        while shift < n {
            self.0 |= (bytes[shift] as u64) << (shift * 8);
            shift += 1;
        }
    }

    #[inline]
    fn write_i64(&mut self, value: i64) {
        self.0 = value as u64;
    }
}

/// ZST digest adapter: the Python hash is already in `Entry.f_hash`, so the
/// table hasher stores no extra state. Typed bytes/identity tables keep this
/// spelling; custom `ObjectKey` tables append `fnkeyeq`/`fnkeyhash` instead.
pub type CachedObjectDigestBuildHasher = std::hash::BuildHasherDefault<ObjectKeyHasher>;

pub type ObjectKeyEqFn = unsafe fn(PyObjectRef, PyObjectRef) -> bool;
pub type ObjectKeyHashFn = unsafe fn(PyObjectRef) -> i64;

/// Custom-table hasher policy. `get_ll_dict` appends `fnkeyeq` and
/// `fnkeyhash` on the `dicttable` only when the table is custom
/// (`rordereddict.py` `get_ll_dict`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ObjectKeyBuildHasher {
    pub(crate) fnkeyeq: ObjectKeyEqFn,
    pub(crate) fnkeyhash: ObjectKeyHashFn,
}

#[cfg(test)]
impl ObjectKeyBuildHasher {
    pub const fn with_callbacks(fnkeyeq: ObjectKeyEqFn, fnkeyhash: ObjectKeyHashFn) -> Self {
        Self { fnkeyeq, fnkeyhash }
    }
}

impl std::hash::BuildHasher for ObjectKeyBuildHasher {
    type Hasher = ObjectKeyHasher;

    fn build_hasher(&self) -> Self::Hasher {
        ObjectKeyHasher::default()
    }
}

/// The hasher for the `&str`-keyed entry tables (`celldict.py`'s module
/// storage).
///
/// RPython hashes a string with `ll_strhash`, a cheap multiply/xor chain whose
/// result is cached on the string object, so a dict probe on a name costs one
/// load upstream.  Rust's default `RandomState` is SipHash-1-3, which is a
/// keyed MAC: it exists to make hash-collision denial of service impractical
/// for tables fed untrusted keys, and these tables are fed program identifiers.
/// Every module-global read and write paid that MAC per probe.
///
/// FNV-1a over whole 8-byte words, so a name costs one or two rounds rather
/// than one per byte.  Streaming: `Hash for str` writes the bytes and then a
/// terminator, so the state carries across `write` calls.
pub struct StrKeyHasher(u64);

impl Default for StrKeyHasher {
    #[inline]
    fn default() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
}

impl StrKeyHasher {
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    #[inline]
    fn mix(&mut self, word: u64) {
        self.0 = (self.0 ^ word).wrapping_mul(Self::PRIME);
    }
}

impl std::hash::Hasher for StrKeyHasher {
    #[inline]
    fn finish(&self) -> u64 {
        // One final avalanche so the low bits the table indexes with carry the
        // whole digest.
        let h = self.0;
        (h ^ (h >> 29)).wrapping_mul(0xbf58_476d_1ce4_e5b9) >> 1
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        self.mix(bytes.len() as u64);
        let (chunks, rest) = bytes.as_chunks::<8>();
        for chunk in chunks {
            self.mix(u64::from_le_bytes(*chunk));
        }
        if !rest.is_empty() {
            // The zero-padded little-endian tail word, folded byte by byte: a
            // `copy_from_slice` of a variable length is an out-of-line
            // `memmove` on every global-name probe.
            let tail = rest
                .iter()
                .enumerate()
                .fold(0u64, |word, (i, &byte)| word | (byte as u64) << (8 * i));
            self.mix(tail);
        }
    }

    #[inline]
    fn write_u8(&mut self, value: u8) {
        self.mix(value as u64);
    }

    #[inline]
    fn write_i64(&mut self, value: i64) {
        self.0 = value as u64;
    }
}

pub type StrKeyBuildHasher = std::hash::BuildHasherDefault<StrKeyHasher>;

/// `celldict.py ModuleDictStrategy.try_unwrap_key`: exact `str` only
/// (`space.is_w(space.type(w_key), space.w_text)`), returning the raw
/// `_utf8` (`W_UnicodeObject.text_w`), surrogates included.
#[inline]
unsafe fn try_unwrap_key(key: PyObjectRef) -> Option<&'static rustpython_wtf8::Wtf8> {
    if crate::is_exact_type(key, &crate::STR_TYPE) {
        Some(crate::w_str_get_wtf8(key))
    } else {
        None
    }
}

/// `objspace.py` `newtext`: wrap an existing `_utf8` payload with
/// `rutf8.codepoints_in_utf8` as `_length`. [`crate::unicodeobject::w_str_from_storage`]
/// assumes ASCII (byte length as the code-point count).
#[inline]
pub(crate) unsafe fn wrap_str_storage(key: *mut Utf8Str) -> PyObjectRef {
    let n = if key.is_null() {
        0
    } else {
        let wtf8 = crate::unicodeobject::utf8_payload_wtf8(key);
        crate::rutf8::codepoints_in_utf8(wtf8, 0, wtf8.len())
    };
    crate::unicodeobject::w_str_from_storage_and_length(key, n)
}

/// `dictmultiobject.py get_empty_storage r_dict(_, hash_w, ...)` —
/// `space.hash_w(obj)` precomputed for bucket placement, via the table's
/// `fnkeyhash` (`rordereddict.py` `ll_keyhash_custom`).
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
/// `table` is read only by `ll_keyhash_custom` to load `fnkeyhash` before
/// the callback; do not use that pointer after this function returns
/// (the callback can collect).
pub unsafe fn object_key_for<V>(
    table: *const crate::rordereddict::RDict<ObjectKey, V, ObjectKeyBuildHasher>,
    obj: PyObjectRef,
) -> (ObjectKey, i64) {
    // `hash_w` runs the key's `__hash__` and is therefore a collection point.
    // Publish `obj` across the call and build the key from the reloaded
    // address, or the entry lands under the pre-move pointer and every later
    // probe dereferences reclaimed memory. The digest is the `*_with_hash`
    // argument, stored in `Entry.f_hash` (`ll_hash_from_cache`).
    // `ll_keyhash_custom` copies `fnkeyhash` before the invoke.
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let hash = (*table).ll_keyhash_custom(ObjectKey(obj));
    // Infallible path: when `hash_w` raised through `rpyexc_raise`, swallow
    // that one exception (`rpyexc_fetch`) so a later checked op does not
    // observe it. Checked callers use `object_key_for_checked`. The test
    // follows the call (`exceptiontransform.py` `gen_exc_check`), so a
    // hash that returned leaves the exception state alone.
    // The failed call has no result on a c_last_exception edge.
    // This infallible probe chooses the hash trampoline's error value.
    let hash = if crate::interp_exceptions::rpyexc_occurred() {
        let _ = crate::interp_exceptions::rpyexc_fetch();
        0
    } else {
        hash
    };
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    (ObjectKey(obj), hash)
}

/// Borrowed WTF-8 probe key for str-keyed dict GETs.  Hashes the WTF-8
/// bytes through [`dict_eq_hook::hash_str_hooked`] so it
/// lands in the same `IndexMap` bucket an `object_key_for(w_str_new(key))`
/// would, and compares against a stored [`ObjectKey`] without materializing
/// a throwaway `W_UnicodeObject` — the per-lookup allocation that otherwise
/// leaks at every `getitem_str`.  PyPy's string-strategy `getitem_str`
/// (`dictmultiobject.py`) probes from the raw utf8, including a lone
/// surrogate (`UnicodeDictStrategy` stores wrapped `W_UnicodeObject` keys).
struct StrLookupKey {
    hash: i64,
    key: *mut Utf8Str,
}

impl std::hash::Hash for StrLookupKey {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        // The digest `get_with_hash` already took; this impl exists for the
        // unhashed `Hash` bound on leftover `index_or_absent` arms.
        state.write_i64(self.hash);
    }
}

impl crate::rordereddict::Equivalent<ObjectKey> for StrLookupKey {
    #[inline]
    fn direct_compare(&self, _key: &ObjectKey) -> bool {
        false
    }

    #[inline]
    fn equivalent(&self, k: &ObjectKey) -> bool {
        // Callback-free probe only. `ll_dict_lookup` already matched
        // `entries.entry_hash(d, i) == hash`. Exact str is WTF-8 byte
        // equality (`dict_keys_equal`'s str arm). A str subclass or a
        // non-str stored key needs the table's `fnkeyeq`; mark the probe
        // broken and let the caller scan with `ll_keyeq_custom`.
        unsafe {
            if crate::is_exact_type(k.0, &crate::STR_TYPE) {
                crate::w_str_get_wtf8(k.0).as_bytes()
                    == crate::unicodeobject::utf8_payload_bytes(self.key)
            } else {
                if crate::dict_eq_hook::callback_free_probe_active() {
                    crate::dict_eq_hook::break_callback_free_probe();
                }
                false
            }
        }
    }
}

/// `@jit.look_inside_iff(jit.isvirtual(d) and jit.isconstant(key))` on
/// `ll_dict_lookup` (`rordereddict.py`).
fn dict_entries_probe_str_iff(entries: &ObjectDictStorage, _hash: i64, key: *mut Utf8Str) -> bool {
    majit_rlib::jit::isvirtual(entries) && majit_rlib::jit::isconstant(&key)
}

/// Borrowed probe for a type namespace (`typeobject.py`
/// `_getdictvalue_no_unwrapping` / `dict_w.get(attr)`) and for
/// `UnicodeDictStrategy.getitem_str`.
///
/// `UnicodeDictStrategy` (`dictmultiobject.py`) stores exact-str keys in
/// `r_dict(unicode_eq, unicode_hash)`; `unicode_eq` is `W_UnicodeObject.eq_w`
/// (WTF-8 byte equality) and never `space.eq_w`. A non-str key
/// `switch_to_object_strategy`s (`AbstractTypedStrategy.setitem` /
/// `getitem`). Type namespaces keep the caller's key objects, including
/// str-subclass instances (`type(name, bases, ns)`). The comparison is
/// WTF-8 byte equality of any str instance (`is_str`); it never calls
/// `dict_keys_equal` / table `ll_keyeq_custom`.
///
/// The probe key is the payload bytes so `look_inside_iff` can take
/// `jit.isconstant(key)` on the `&[u8]` argument (`rordereddict.py
/// ll_dict_lookup`). A `*mut Utf8Str` argument would make `isconstant`
/// of `utf8_payload_bytes(key)` a derived slice, not the box.
///
/// It probes either table: [`ObjectDictStorage`] for a type namespace that
/// left the Unicode strategy, [`UnicodeDictStorage`] for one still on it.
struct TypeDictLookupKey<'a> {
    hash: i64,
    key: &'a [u8],
}

impl std::hash::Hash for TypeDictLookupKey<'_> {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        // The digest `get_with_hash` already took; this impl exists for the
        // unhashed `Hash` bound on leftover `index_or_absent` arms.
        state.write_i64(self.hash);
    }
}

impl crate::rordereddict::Equivalent<ObjectKey> for TypeDictLookupKey<'_> {
    #[inline]
    fn direct_compare(&self, _key: &ObjectKey) -> bool {
        false
    }

    #[inline]
    fn equivalent(&self, k: &ObjectKey) -> bool {
        // `ll_dict_lookup` already matched `entries.entry_hash(d, i) == hash`.
        // Compare objects only, stored-left (`keyeq(checkingkey, key)`).
        unsafe {
            crate::unicodeobject::is_str(k.0) && crate::w_str_get_wtf8(k.0).as_bytes() == self.key
        }
    }
}

impl crate::rordereddict::Equivalent<UnicodeKey> for TypeDictLookupKey<'_> {
    #[inline]
    fn direct_compare(&self, _key: &UnicodeKey) -> bool {
        false
    }

    #[inline]
    fn equivalent(&self, k: &UnicodeKey) -> bool {
        // `unicode_eq` over the borrowed bytes; the digest already matched.
        k.as_wtf8().as_bytes() == self.key
    }
}

/// The rstr `STR` key (one word) probe [`dict_entries_get_str`] runs once the
/// str hash hook has produced `hash` — `celldict.py getitem_str`'s single
/// `self.unerase(w_dict.dstorage).get(key)`.
///
/// `@jit.look_inside_iff(jit.isvirtual(d) and jit.isconstant(key))` on
/// `ll_dict_lookup` (`rordereddict.py`).  The trampoline is the residual
/// arm when the dict is not virtual.
///
/// Returns `PY_NULL` for a miss: the residual result is one nullable word, as
/// `rordereddict.py ll_dict_lookup` returns one `Signed`.
///
/// # Safety
/// `entries` must be a live entry table whose keys are valid `ObjectKey`s.
#[majit_macros::look_inside_iff(dict_entries_probe_str_iff)]
pub unsafe fn dict_entries_probe_str(
    entries: &ObjectDictStorage,
    hash: i64,
    key: *mut Utf8Str,
) -> PyObjectRef {
    entries
        .get_value_with_hash(hash as u64, &StrLookupKey { hash, key })
        .unwrap_or(PY_NULL)
}

/// `@jit.look_inside_iff(jit.isvirtual(d) and jit.isconstant(key))` on
/// `ll_dict_lookup` (`rordereddict.py`) for the Unicode table.
fn dict_entries_probe_unicode_str_iff(
    entries: &UnicodeDictStorage,
    _hash: i64,
    key: *mut Utf8Str,
) -> bool {
    majit_rlib::jit::isvirtual(entries) && majit_rlib::jit::isconstant(&key)
}

/// `UnicodeDictStrategy.getitem_str` probe: same hashed `ll_dict_lookup`
/// residual as [`dict_entries_probe_str`], with [`TypeDictLookupKey`] so the
/// graph cannot reach `dict_keys_equal`.
///
/// `look_inside_iff` does not auto-publish the trampoline; the word-ABI
/// adapter is the [`HELPER_FNADDRS`](majit_ir::helper_fnaddr::HELPER_FNADDRS)
/// row below, matching `dict_entries_probe_str_trampoline`.
#[majit_macros::look_inside_iff(dict_entries_probe_unicode_str_iff)]
pub unsafe fn dict_entries_probe_unicode_str(
    entries: &UnicodeDictStorage,
    hash: i64,
    key: *mut Utf8Str,
) -> Option<PyObjectRef> {
    entries.get_value_with_hash(
        hash as u64,
        &TypeDictLookupKey {
            hash,
            key: crate::unicodeobject::utf8_payload_bytes(key),
        },
    )
}

#[cfg(not(target_arch = "wasm32"))]
#[majit_ir::linkme::distributed_slice(majit_ir::helper_fnaddr::HELPER_FNADDRS)]
#[linkme(crate = majit_ir::linkme)]
#[allow(non_upper_case_globals)]
static DICT_ENTRIES_PROBE_UNICODE_STR_TRAMPOLINE: majit_ir::helper_fnaddr::HelperFnAddr =
    majit_ir::helper_fnaddr::HelperFnAddr::new(
        "pyre_object::dictmultiobject::dict_entries_probe_unicode_str_trampoline",
        __majit_call_target_dict_entries_probe_unicode_str_trampoline as *const (),
        3,
        "www>w",
    );

#[cfg(target_arch = "wasm32")]
#[ctor::ctor(unsafe)]
fn register_dict_entries_probe_unicode_str_trampoline() {
    majit_ir::helper_fnaddr::register(
        "pyre_object::dictmultiobject::dict_entries_probe_unicode_str_trampoline",
        __majit_call_target_dict_entries_probe_unicode_str_trampoline as *const (),
        3,
        "www>w",
    );
}

/// `@jit.look_inside_iff(jit.isvirtual(d) and jit.isconstant(key))` on
/// `ll_dict_lookup` (`rordereddict.py`) for the type-namespace probe.
fn dict_entries_probe_type_str_iff(entries: &ObjectDictStorage, _hash: i64, key: &[u8]) -> bool {
    majit_rlib::jit::isvirtual(entries) && majit_rlib::jit::isconstant(key)
}

#[majit_macros::look_inside_iff(dict_entries_probe_type_str_iff)]
unsafe fn dict_entries_probe_type_str(
    entries: &ObjectDictStorage,
    hash: i64,
    key: &[u8],
) -> Option<PyObjectRef> {
    entries.get_value_with_hash(hash as u64, &TypeDictLookupKey { hash, key })
}

unsafe fn type_dict_entries_scan_str(
    entries: &ObjectDictStorage,
    key: &[u8],
) -> Option<PyObjectRef> {
    for slot in 0..entries.entry_slots() {
        let Some((stored, value)) = entries.get_slot(slot) else {
            continue;
        };
        if crate::unicodeobject::is_str(stored.0)
            && crate::w_str_get_wtf8(stored.0).as_bytes() == key
        {
            return Some(*value);
        }
    }
    None
}

/// [`type_dict_entries_scan_str`] over the Unicode table, answering the slot.
unsafe fn unicode_dict_entries_index_of_str(
    entries: &UnicodeDictStorage,
    key: &[u8],
) -> Option<usize> {
    for slot in 0..entries.entry_slots() {
        let Some((stored, _)) = entries.get_slot(slot) else {
            continue;
        };
        if stored.as_wtf8().as_bytes() == key {
            return Some(slot);
        }
    }
    None
}

/// [`unicode_dict_entries_index_of_str`] answering the value.
unsafe fn unicode_dict_entries_scan_str(
    entries: &UnicodeDictStorage,
    key: &[u8],
) -> Option<PyObjectRef> {
    let slot = unicode_dict_entries_index_of_str(entries, key)?;
    entries.get_slot(slot).map(|(_, &value)| value)
}

/// `typeobject.py _getdictvalue_no_unwrapping`: `self.dict_w.get(attr)`.
///
/// The hashed arm uses the str-hash trampoline (`rstr.py ll_strhash` of the
/// interned name). The no-hook arm walks str keys by WTF-8 bytes so
/// pyre-object tests without the trampoline still answer, and neither arm
/// reaches table `ll_keyeq_custom`.
unsafe fn type_dict_entries_get(entries: &ObjectDictStorage, key: &[u8]) -> Option<PyObjectRef> {
    if crate::dict_eq_hook::has_hash_str_hook() {
        let hash = crate::dict_eq_hook::hash_str_hooked(key.as_ptr(), key.len());
        dict_entries_probe_type_str(entries, hash, key)
    } else {
        type_dict_entries_scan_str(entries, key)
    }
}

/// `@jit.look_inside_iff(jit.isvirtual(d) and jit.isconstant(key))` on
/// `ll_dict_lookup` (`rordereddict.py`) for the type-namespace probe of the
/// Unicode table.
fn dict_entries_probe_unicode_type_str_iff(
    entries: &UnicodeDictStorage,
    _hash: i64,
    key: &[u8],
) -> bool {
    majit_rlib::jit::isvirtual(entries) && majit_rlib::jit::isconstant(key)
}

#[majit_macros::look_inside_iff(dict_entries_probe_unicode_type_str_iff)]
unsafe fn dict_entries_probe_unicode_type_str(
    entries: &UnicodeDictStorage,
    hash: i64,
    key: &[u8],
) -> Option<PyObjectRef> {
    entries
        .get_with_hash(hash as u64, &TypeDictLookupKey { hash, key })
        .copied()
}

/// [`type_dict_entries_get`] for a type namespace still on
/// `UnicodeDictStrategy`.
unsafe fn unicode_type_dict_entries_get(
    entries: &UnicodeDictStorage,
    key: &[u8],
) -> Option<PyObjectRef> {
    if crate::dict_eq_hook::has_hash_str_hook() {
        let hash = crate::dict_eq_hook::hash_str_hooked(key.as_ptr(), key.len());
        dict_entries_probe_unicode_type_str(entries, hash, key)
    } else {
        unicode_dict_entries_scan_str(entries, key)
    }
}

/// The owned-key probe [`dict_entries_get_str`]'s no-hook arm runs — the same
/// `IndexMap::get` behind an [`object_key_for`] key instead of a borrowed one.
///
/// Residualised for the reason [`dict_entries_probe_str`] is: a body that
/// reaches either `get` stops there, so leaving one arm traced keeps the
/// enclosing graph blocked no matter what the other arm does.
///
/// # Safety
/// Same as [`dict_entries_probe_str`]; `key` must be a valid PyObjectRef.
fn dict_entries_probe_object_iff(entries: &ObjectDictStorage, key: PyObjectRef) -> bool {
    // rordereddict.py ll_dict_lookup: isvirtual(d) and isconstant(key)
    majit_rlib::jit::isvirtual(entries) && majit_rlib::jit::isconstant(&key)
}

#[majit_macros::look_inside_iff(dict_entries_probe_object_iff)]
pub unsafe fn dict_entries_probe_object(
    entries: &ObjectDictStorage,
    key: PyObjectRef,
) -> Option<PyObjectRef> {
    let table = entries as *const ObjectDictStorage;
    let _roots = crate::gc_roots::push_roots();
    let table_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(table as PyObjectRef);
    let (object_key, hash) = object_key_for(table, key);
    let entries = &*(crate::gc_roots::shadow_stack_get(table_slot) as *const ObjectDictStorage);
    entries.get_value_with_hash(hash as u64, &object_key)
}

/// The object-keyed remove side of the same table — `dictmultiobject.py delitem
/// delitem`'s `del self.unerase(w_dict.dstorage)[self.unwrap(w_key)]`.
///
/// `@jit.look_inside_iff(jit.isvirtual(d) and jit.isconstant(i))` on
/// `_ll_dict_del` (`rordereddict.py`).  The storage is an `RDict` now, so
/// the predicate is spelled; when it is false the trampoline is the same
/// residual as the former `dont_look_inside`.
///
/// # Safety
/// Same as [`dict_entries_probe_object`].
fn dict_entries_remove_object_iff(entries: &mut ObjectDictStorage, key: PyObjectRef) -> bool {
    // rordereddict.py _ll_dict_del: isvirtual(d) and isconstant(i)
    majit_rlib::jit::isvirtual(entries) && majit_rlib::jit::isconstant(&key)
}

#[majit_macros::look_inside_iff(dict_entries_remove_object_iff)]
pub unsafe fn dict_entries_remove_object(
    entries: &mut ObjectDictStorage,
    key: PyObjectRef,
) -> bool {
    let table = entries as *const ObjectDictStorage;
    let _roots = crate::gc_roots::push_roots();
    let table_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(table as PyObjectRef);
    let (object_key, hash) = object_key_for(table, key);
    let entries = &mut *(crate::gc_roots::shadow_stack_get(table_slot) as *mut ObjectDictStorage);
    entries.remove_with_hash(hash as u64, &object_key).is_some()
}

/// [`dict_entries_probe_object`] for a caller that already ran
/// [`object_key_for_checked`] — the checked paths, which must hash before the
/// probe so a raising `__hash__` is reported without touching the table.
///
/// The key arrives as the OBJECTPTR plus the caller-held digest
/// (`ll_dict_lookup` / `ll_dict_*_with_hash`): [`ObjectKey`] is the pointer
/// word and `hash` is `Entry.f_hash` (`ll_hash_from_cache`).
///
/// # Safety
/// Same as [`dict_entries_probe_object`]; `hash` must be the digest
/// [`object_key_for_checked`] produced for `obj`.
fn dict_entries_probe_hashed_iff(
    entries: &ObjectDictStorage,
    _hash: i64,
    obj: PyObjectRef,
) -> bool {
    // rordereddict.py ll_dict_lookup: isvirtual(d) and isconstant(key)
    majit_rlib::jit::isvirtual(entries) && majit_rlib::jit::isconstant(&obj)
}

#[majit_macros::look_inside_iff(dict_entries_probe_hashed_iff)]
pub unsafe fn dict_entries_probe_hashed(
    entries: &ObjectDictStorage,
    hash: i64,
    obj: PyObjectRef,
) -> Option<PyObjectRef> {
    entries.get_value_with_hash(hash as u64, &ObjectKey(obj))
}

/// The store side of [`dict_entries_probe_hashed`] —
/// `dictmultiobject.py setitem`'s
/// `self.unerase(w_dict.dstorage)[self.unwrap(w_key)] = w_value`, returning
/// the displaced value so the caller can tell an overwrite from an insert.
///
/// Residualised for [`dict_entries_probe_object`]'s reason: `IndexMap` has no
/// lowering, so the call is the last modellable point.  Upstream's
/// `_ll_dict_setitem_lookup_done` (`rordereddict.py`) is likewise
/// `@jit.look_inside_iff(jit.isvirtual(d) and jit.isconstant(key))`, and
/// neither conjunct can hold for an `IndexMap` here.
///
/// # Safety
/// Same as [`dict_entries_probe_hashed`].
fn dict_entries_insert_hashed_iff(
    entries: &mut ObjectDictStorage,
    _hash: i64,
    obj: PyObjectRef,
    _value: PyObjectRef,
) -> bool {
    // rordereddict.py _ll_dict_setitem_lookup_done: isvirtual(d) and isconstant(key)
    majit_rlib::jit::isvirtual(entries) && majit_rlib::jit::isconstant(&obj)
}

#[majit_macros::look_inside_iff(dict_entries_insert_hashed_iff)]
pub unsafe fn dict_entries_insert_hashed(
    entries: &mut ObjectDictStorage,
    hash: i64,
    obj: PyObjectRef,
    value: PyObjectRef,
) {
    entries.insert_with_hash(hash as u64, ObjectKey(obj), value);
}

/// Read the value stored at an entry index the caller already settled on —
/// `rordereddict.py ll_dict_getitem`'s `d.entries[i].value` after
/// `ll_dict_lookup` returned the slot.
///
/// `d.entries[i].value` after `ll_dict_lookup` returned the slot
/// (`rordereddict.py ll_dict_getitem`).  A positional field read, so
/// the body stays look-inside.
///
/// # Safety
/// Same as [`dict_entries_probe_hashed`]; `index` must be a live entry index.
pub unsafe fn dict_entries_value_at(entries: &ObjectDictStorage, index: usize) -> PyObjectRef {
    debug_assert!(entries.get_slot(index).is_some());
    // `ll_get_value`: `d.entries[i].value` in the same function as
    // `ll_dict_getitem` (`rordereddict.py`). The expression lives here
    // so getinteriorfield records this monomorphic ObjectDictStorage
    // flavour (`get_ll_dict` one DICTENTRYARRAY), not the generic
    // `RDict::slot_value` TypeVar ARRAY.OF.
    unsafe { (*entries.entry_ptr().add(index)).value }
}

/// Overwrite the value at an entry index the caller already settled on —
/// `dictmultiobject.py setitem_str`'s in-place update, which reuses
/// the stored key rather than re-inserting.
///
/// In-place update of `d.entries[i].value` (`dictmultiobject.py setitem_str`).
///
/// # Safety
/// Same as [`dict_entries_value_at`].
pub unsafe fn dict_entries_value_set_at(
    entries: &mut ObjectDictStorage,
    index: usize,
    value: PyObjectRef,
) {
    entries.set_slot_value(index, value);
}

/// `_ll_dict_setitem_lookup_done` (`rordereddict.py`) after lookup has
/// already settled the slot. The overwrite itself is
/// [`dict_entries_value_set_at`]; this wrapper carries the hint.
///
/// `@jit.look_inside_iff(jit.isvirtual(d) and jit.isconstant(key))` on
/// `_ll_dict_setitem_lookup_done`. `key` is the lookup key
/// (`setitem_str`'s unwrapped utf8), one rstr `Ref` word.
/// A heap table residualises so a compiled STORE_NAME does not emit
/// `setinteriorfield_gc` against a nursery `DICTENTRYARRAY` that a
/// later `NewWithVtable` collection forwards out from under the loop.
/// A virtual table still records the monomorphic interior write
/// (`get_ll_dict` one DICTENTRYARRAY).
///
/// # Safety
/// Same as [`dict_entries_value_at`].
fn dict_entries_setitem_lookup_done_iff(
    entries: &mut ObjectDictStorage,
    key: &rustpython_wtf8::Wtf8,
    _value: PyObjectRef,
    _index: usize,
) -> bool {
    // rordereddict.py `_ll_dict_setitem_lookup_done`: isvirtual(d) and isconstant(key)
    majit_rlib::jit::isvirtual(entries) && majit_rlib::jit::isconstant(key)
}

#[majit_macros::look_inside_iff(dict_entries_setitem_lookup_done_iff)]
pub unsafe fn dict_entries_setitem_lookup_done(
    entries: &mut ObjectDictStorage,
    key: &rustpython_wtf8::Wtf8,
    value: PyObjectRef,
    index: usize,
) {
    let _ = key;
    dict_entries_value_set_at(entries, index, value)
}

/// Same predicate as [`dict_entries_setitem_lookup_done_iff`], over the
/// Unicode table.
fn dict_entries_unicode_setitem_lookup_done_iff(
    entries: &mut UnicodeDictStorage,
    key: &rustpython_wtf8::Wtf8,
    _value: PyObjectRef,
    _index: usize,
) -> bool {
    // rordereddict.py `_ll_dict_setitem_lookup_done`: isvirtual(d) and isconstant(key)
    majit_rlib::jit::isvirtual(entries) && majit_rlib::jit::isconstant(key)
}

/// [`dict_entries_setitem_lookup_done`] for `UnicodeDictStrategy.setitem_str`:
/// `entry.value = value` at the slot the lookup settled on. The stored key
/// object stays.
///
/// # Safety
/// `index` must be a live entry index of `entries`.
#[majit_macros::look_inside_iff(dict_entries_unicode_setitem_lookup_done_iff)]
pub unsafe fn dict_entries_unicode_setitem_lookup_done(
    entries: &mut UnicodeDictStorage,
    key: &rustpython_wtf8::Wtf8,
    value: PyObjectRef,
    index: usize,
) {
    let _ = key;
    entries.set_slot_value(index, value);
}

/// The owned-key store — [`dict_entries_probe_object`]'s twin, hashing `key`
/// through [`object_key_for`] the way `dict_entries_remove_object` does.
///
/// The caller's lookup already missed and ran every user `__eq__` it needed.
/// The store is a callback-free probe: a `FLAG_STORE` lookup claims an index
/// slot, and user code inside it could reshape the table under that claim.
///
/// `@jit.look_inside_iff(jit.isvirtual(d) and jit.isconstant(key))` on
/// `_ll_dict_setitem_lookup_done` (`rordereddict.py`).
///
/// # Safety
/// Same as [`dict_entries_probe_object`].
fn dict_entries_insert_object_iff(
    entries: &mut ObjectDictStorage,
    key: PyObjectRef,
    _value: PyObjectRef,
) -> bool {
    majit_rlib::jit::isvirtual(entries) && majit_rlib::jit::isconstant(&key)
}

#[majit_macros::look_inside_iff(dict_entries_insert_object_iff)]
pub unsafe fn dict_entries_insert_object(
    entries: &mut ObjectDictStorage,
    key: PyObjectRef,
    value: PyObjectRef,
) {
    // `object_key_for` hashes through the key's `__hash__`, so the caller's
    // `value` word is already handed over when the collection runs.  Publish it
    // here and insert the reloaded one.
    let roots = crate::gc_roots::push_roots();
    let value_slot = roots.base();
    let _ = roots.pin_root(value);
    let table = entries as *const ObjectDictStorage;
    let table_slot = crate::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(table as PyObjectRef);
    let (object_key, hash) = object_key_for(table, key);
    let entries = &mut *(roots.get(table_slot) as *mut ObjectDictStorage);
    crate::dict_eq_hook::begin_callback_free_probe();
    entries.insert_with_hash(hash as u64, object_key, roots.get(value_slot));
    crate::dict_eq_hook::end_callback_free_probe();
}

/// The stored key's object word at an entry index, `None` once the walk has
/// passed the last entry — `rordereddict.py ll_dict_lookup`'s
/// `entries[i].key` plus the bound that ends its scan.
///
/// `entries[i].key` (`rordereddict.py ll_dict_lookup`).  A positional
/// field read, so the body stays look-inside.
///
/// # Safety
/// Same as [`dict_entries_value_at`].
pub unsafe fn dict_entries_key_obj_at(
    entries: &ObjectDictStorage,
    index: usize,
) -> Option<PyObjectRef> {
    entries.slot_key(index).map(|stored| stored.0)
}

/// The stored key's cached digest at an entry index — `entries.entry_hash(d, i)`
/// / `ll_hash_from_cache`, the hash compared before `keyeq` is allowed to run
/// (`ll_dict_lookup`).
///
/// Split from [`dict_entries_key_obj_at`] rather than returned beside it: the
/// caller reads the pointer word and `Entry.f_hash` at the same index with no
/// callback in between.
///
/// # Safety
/// Same as [`dict_entries_value_at`].
pub unsafe fn dict_entries_key_hash_at(entries: &ObjectDictStorage, index: usize) -> i64 {
    entries.slot_hash(index).unwrap_or(0) as i64
}

/// `d.num_ever_used_items` — the bound of a slot walk, and not the pair count
/// once a delete has left a tombstone behind (`rordereddict.py:1373`).
///
/// # Safety
/// Same as [`dict_entries_value_at`].
pub unsafe fn dict_entries_slot_count(entries: &ObjectDictStorage) -> usize {
    entries.entry_slots()
}

/// `entries.valid(index) && entries[index].key == checkingkey` — the second
/// half of `ll_dict_lookup`'s paranoia condition (`rordereddict.py`),
/// answered against the two key words the caller sampled before the
/// comparison it is validating.
///
/// # Safety
/// Same as [`dict_entries_value_at`].
pub unsafe fn dict_entries_key_is_at(
    entries: &ObjectDictStorage,
    index: usize,
    hash: i64,
    obj: PyObjectRef,
) -> bool {
    entries
        .get_slot(index)
        .is_some_and(|(stored, _)| entries.slot_hash(index) == Some(hash as u64) && stored.0 == obj)
}

/// The table's identity, as `ll_dict_lookup`'s paranoia restart reads it
/// (`rordereddict.py entries != d.entries`): a stale slot number can no
/// longer be trusted once the entries have been renumbered.
///
/// A compaction is what renumbers them (`ll_dict_remove_deleted_items`,
/// `:803`), and it can run without changing the allocation's size, so the
/// counter the storage bumps on every reindex is the observable — a capacity
/// read would miss exactly the case this test exists for.
///
/// # Safety
/// Same as [`dict_entries_value_at`].
pub unsafe fn dict_entries_generation(entries: &ObjectDictStorage) -> u32 {
    entries.generation()
}

/// Drop the last entry — the undo the checked store runs when a user `__eq__`
/// raised mid-probe and `insert` therefore appended a spurious entry.
///
/// Undo a checked store that appended a spurious entry after a raising
/// `__eq__`.  A slot pop, so the body stays look-inside.
///
/// # Safety
/// Same as [`dict_entries_probe_hashed`].
pub unsafe fn dict_entries_pop_last(entries: &mut ObjectDictStorage) {
    entries.pop();
}

/// Str dict GET over the rstr `STR` key (one word): hash via the str hook and
/// probe `entries` without building a `W_UnicodeObject`.  Falls back to the
/// wrapping `object_key_for(w_str_from_storage(key))` path when no str hash
/// hook is installed (pyre-object lib tests without the str hook, pre-init
/// snapshot tools), preserving today's behavior there.
///
/// `hash` is `key`'s digest when the caller already holds it —
/// [`crate::unicodeobject::w_str_hash_memoized`] on the string object `key` was
/// borrowed from (`rstr.py ll_strhash`).  Zero means the caller has
/// none and the STR is hashed here.
#[inline]
unsafe fn dict_entries_get_str(
    entries: &ObjectDictStorage,
    key: *mut Utf8Str,
    hash: i64,
) -> Option<PyObjectRef> {
    if hash != 0 || crate::dict_eq_hook::has_hash_str_hook() {
        let hash = if hash != 0 {
            hash
        } else {
            crate::dict_eq_hook::hash_str_hooked_str(key)
        };
        nullable_to_option(dict_entries_probe_str(entries, hash, key))
    } else {
        dict_entries_probe_object(entries, wrap_str_storage(key))
    }
}

/// Borrow-key GET for `UnicodeDictStrategy.getitem_str`.
///
/// Both arms stay on str WTF-8 equality (`TypeDictLookupKey` / the
/// Unicode-table scan). Neither reaches `dict_keys_equal`, so the residual is
/// not may-force. `ObjectDictStrategy` keeps [`dict_entries_get_str`].
#[inline]
unsafe fn dict_entries_get_unicode_str(
    entries: &UnicodeDictStorage,
    key: *mut Utf8Str,
    hash: i64,
) -> Option<PyObjectRef> {
    if hash != 0 || crate::dict_eq_hook::has_hash_str_hook() {
        let hash = if hash != 0 {
            hash
        } else {
            crate::dict_eq_hook::hash_str_hooked_str(key)
        };
        dict_entries_probe_unicode_str(entries, hash, key)
    } else {
        unicode_dict_entries_scan_str(entries, crate::unicodeobject::utf8_payload_bytes(key))
    }
}

/// `key`'s digest: the one the caller memoized on the string object it borrowed
/// `key` from, or — when it holds none — a fresh hash of the STR key.
/// `None` when no str hash hook is installed, which puts the caller on its
/// allocating owned-key arm.
/// Membership probe returning the entry index, for str-keyed
/// `setitem_str` over the rstr `STR` key (one word): a re-store to an existing
/// name updates in place and reuses the stored key, so only a genuinely new
/// key allocates a persistent `W_UnicodeObject` (PyPy `setitem_str` keeps
/// `newtext(key)` only for the inserted key, not an overwrite —
/// `dictmultiobject.py`).  Falls back to the wrapping
/// `object_key_for(w_str_from_storage(key))` probe when no str hash hook is
/// installed.
///
/// `hash` carries a caller-held digest, as in [`dict_entries_get_str`].
#[inline(never)]
unsafe fn dict_entries_index_of_str_or_absent(
    entries: &ObjectDictStorage,
    key: *mut Utf8Str,
) -> isize {
    if crate::dict_eq_hook::has_hash_str_hook() {
        let hash = crate::dict_eq_hook::hash_str_hooked_str(key);
        entries
            .index_of_with_hash(hash as u64, &StrLookupKey { hash, key })
            .map(|slot| slot as isize)
            .unwrap_or(-1)
    } else {
        let table = entries as *const ObjectDictStorage;
        let _roots = crate::gc_roots::push_roots();
        let table_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(table as PyObjectRef);
        let (object_key, hash) = object_key_for(table, wrap_str_storage(key));
        let entries = &*(crate::gc_roots::shadow_stack_get(table_slot) as *const ObjectDictStorage);
        entries
            .index_of_with_hash(hash as u64, &object_key)
            .map(|slot| slot as isize)
            .unwrap_or(-1)
    }
}

/// Borrow-key membership probe for `UnicodeDictStrategy.setitem_str`.
///
/// Probes with [`TypeDictLookupKey`]: storage holds exact-str keys
/// (`is_correct_type` / `switch_to_object_strategy` on a non-str key) and
/// `unicode_eq` is `W_UnicodeObject.eq_w`, never `space.eq_w`
/// (`dictmultiobject.py UnicodeDictStrategy`), so the residual is not
/// may-force.
#[inline]
unsafe fn dict_entries_index_of_unicode_str(
    entries: &UnicodeDictStorage,
    key: *mut Utf8Str,
    hash: i64,
) -> Option<usize> {
    if hash != 0 || crate::dict_eq_hook::has_hash_str_hook() {
        let hash = if hash != 0 {
            hash
        } else {
            crate::dict_eq_hook::hash_str_hooked_str(key)
        };
        let idx = dict_entries_index_of_unicode_str_hashed(entries, hash, key);
        if idx >= 0 { Some(idx as usize) } else { None }
    } else {
        unicode_dict_entries_index_of_str(entries, crate::unicodeobject::utf8_payload_bytes(key))
    }
}

/// Index-returning twin of [`dict_entries_probe_unicode_str`].
///
/// `@jit.look_inside_iff(jit.isvirtual(d) and jit.isconstant(key))` on
/// `ll_dict_lookup` (`rordereddict.py`). Returns the slot, or `-1` on a
/// miss (`ll_dict_lookup`), so the residual result is one word.
fn dict_entries_index_of_unicode_str_hashed_iff(
    entries: &UnicodeDictStorage,
    _hash: i64,
    key: *mut Utf8Str,
) -> bool {
    majit_rlib::jit::isvirtual(entries) && majit_rlib::jit::isconstant(&key)
}

#[majit_macros::look_inside_iff(dict_entries_index_of_unicode_str_hashed_iff)]
pub unsafe fn dict_entries_index_of_unicode_str_hashed(
    entries: &UnicodeDictStorage,
    hash: i64,
    key: *mut Utf8Str,
) -> isize {
    match entries.index_of_with_hash(
        hash as u64,
        &TypeDictLookupKey {
            hash,
            key: crate::unicodeobject::utf8_payload_bytes(key),
        },
    ) {
        Some(slot) => slot as isize,
        None => -1,
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[majit_ir::linkme::distributed_slice(majit_ir::helper_fnaddr::HELPER_FNADDRS)]
#[linkme(crate = majit_ir::linkme)]
#[allow(non_upper_case_globals)]
static DICT_ENTRIES_INDEX_OF_UNICODE_STR_HASHED_TRAMPOLINE: majit_ir::helper_fnaddr::HelperFnAddr =
    majit_ir::helper_fnaddr::HelperFnAddr::new(
        "pyre_object::dictmultiobject::dict_entries_index_of_unicode_str_hashed_trampoline",
        __majit_call_target_dict_entries_index_of_unicode_str_hashed_trampoline as *const (),
        3,
        "www>w",
    );

#[cfg(target_arch = "wasm32")]
#[ctor::ctor(unsafe)]
fn register_dict_entries_index_of_unicode_str_hashed_trampoline() {
    majit_ir::helper_fnaddr::register(
        "pyre_object::dictmultiobject::dict_entries_index_of_unicode_str_hashed_trampoline",
        __majit_call_target_dict_entries_index_of_unicode_str_hashed_trampoline as *const (),
        3,
        "www>w",
    );
}

/// The owned-key membership probe — [`dict_entries_probe_object`]'s twin.
///
/// Same predicate as [`dict_entries_probe_object`].
///
/// # Safety
/// Same as [`dict_entries_probe_object`].
fn dict_entries_index_of_object_iff(entries: &ObjectDictStorage, key: PyObjectRef) -> bool {
    majit_rlib::jit::isvirtual(entries) && majit_rlib::jit::isconstant(&key)
}

#[majit_macros::look_inside_iff(dict_entries_index_of_object_iff)]
pub unsafe fn dict_entries_index_of_object(
    entries: &ObjectDictStorage,
    key: PyObjectRef,
) -> Option<usize> {
    let table = entries as *const ObjectDictStorage;
    let _roots = crate::gc_roots::push_roots();
    let table_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(table as PyObjectRef);
    let (object_key, hash) = object_key_for(table, key);
    let entries = &*(crate::gc_roots::shadow_stack_get(table_slot) as *const ObjectDictStorage);
    entries.index_of_with_hash(hash as u64, &object_key)
}

/// Fallible variant of [`object_key_for`].  When `hash_w` raises
/// (unhashable type, user `__hash__`), this peeks the one ll exception
/// state (`rpyexc_occurred`) and returns `Err(DictKeyError)`. The
/// caller fetches the instance with `rpyexc_fetch` /
/// `take_pending_dict_key_error`.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
/// `table` is read only by `ll_keyhash_custom` to load `fnkeyhash` before
/// the callback; do not use that pointer after this function returns
/// (the callback can collect).
pub unsafe fn object_key_for_checked<V>(
    table: *const crate::rordereddict::RDict<ObjectKey, V, ObjectKeyBuildHasher>,
    obj: PyObjectRef,
) -> Result<(ObjectKey, i64), DictKeyError> {
    // Same publication as [`object_key_for`]: `hash_w` can collect, so key
    // on the reloaded address. The digest is the `*_with_hash` argument.
    // `ll_keyhash_custom` copies `fnkeyhash` before the invoke.
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let obj = crate::gc_roots::pin_root(obj);
    let hash = (*table).ll_keyhash_custom(ObjectKey(obj));
    if crate::interp_exceptions::rpyexc_occurred() {
        return Err(DictKeyError);
    }
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    Ok((ObjectKey(obj), hash))
}

/// [`ObjectKey`] from a pointer the caller already hashed through
/// `space.hash_w`.
///
/// The pair to [`object_key_for_checked`] for callers that must hash at a
/// point where `obj` can still be rooted — a user `__hash__` is a collection
/// point. The digest is the `*_with_hash` argument
/// (`ll_dict_*_with_hash`), stored in `Entry.f_hash` (`ll_hash_from_cache`).
/// The caller must pass the same `space.hash_w` digest [`object_key_for`]
/// would have produced, or the key lands in a different bucket than an
/// equal one stored through that path.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn object_key_hashed(obj: PyObjectRef) -> ObjectKey {
    ObjectKey(obj)
}

#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn hash_key_checked(obj: PyObjectRef) -> Result<(), DictKeyError> {
    let _ = crate::dict_callbacks::space_hash_w(obj);
    if crate::interp_exceptions::rpyexc_occurred() {
        return Err(DictKeyError);
    }
    Ok(())
}

/// Class selection follows `DictStrategy` dispatch. Iterator checks retain
/// instance identity (`BaseIteratorImplementation._new_next`).
#[inline]
fn strategy_is(
    current: &DictStrategy,
    expected: &'static crate::dictstrategy::DictStrategyVTable,
) -> bool {
    std::ptr::eq(current.typeptr, expected)
}

#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn key_compares_by_identity(key: PyObjectRef) -> bool {
    // A tagged immediate is an `int`, which compares by value, never by
    // identity; short-circuit before the `w_class` deref. Gated on
    // `CAN_BE_TAGGED` (default false).
    if crate::tagged_int::CAN_BE_TAGGED && crate::tagged_int::is_tagged_int(key) {
        return false;
    }
    // `space.type` / `W_Root.getclass` / `BaseUserClassMapdict.getclass`.
    // Read-only singletons leave that word null; `gettypefor(ob_type)` is
    // `get_instantiate`.
    let mut w_type = crate::mapdict::instance_getclass(key) as PyObjectRef;
    if w_type.is_null() {
        let tp = (*key).ob_type;
        if tp.is_null() {
            return false;
        }
        w_type = get_instantiate(&*tp);
    }
    !w_type.is_null()
        && matches!(
            crate::dict_eq_hook::try_compares_by_identity(w_type),
            Some(true)
        )
}

/// `BytesDictStrategy.is_correct_type`:
/// `space.is_w(space.type(w_obj), space.w_bytes)`. A bytes subclass keeps
/// its own `__hash__`/`__eq__`, so it goes to the object strategy. The
/// layout test comes first, as in `key_equality_is_builtin`: a key of
/// another layout is never exact bytes.
#[inline]
unsafe fn is_exact_bytes_key(key: PyObjectRef) -> bool {
    crate::is_bytes(key) && crate::is_exact_type(key, &crate::BYTES_TYPE)
}

/// `IntDictStrategy._never_equal_to`: the lookup type is exactly
/// `NoneType`, `bytes` or `str`.
#[inline]
unsafe fn _never_equal_to_int(key: PyObjectRef) -> bool {
    crate::is_none(key)
        || is_exact_bytes_key(key)
        || (crate::is_str(key) && crate::is_exact_type(key, &crate::STR_TYPE))
}

/// Marker error returned by checked dict operations when the key's
/// `__hash__` fails, or when `AbstractTypedStrategy.switch_to_object_strategy`
/// returns before installing object storage.  The collector exception stays
/// pending in the latter case; the caller converts this marker through
/// `take_pending_dict_key_error` / `take_pending_mapping_key_error`.
#[derive(Debug)]
pub struct DictKeyError;

/// `true` when the most recent checked dict op raised through either key
/// callback of the `r_dict(eq_w, hash_w)` pair: `space.hash_w` at key
/// construction or `space.eq_w` during the bucket probe.
///
/// Peeks the one ll exception state (`rpyexc_occurred`). Does not
/// consume it: the interpreter recovers the `PyError` with
/// `rpyexc_fetch_exception` (`take_pending_dict_key_error`).
///
/// # Safety
/// Residual-exception peek; no pointer is dereferenced.
#[inline]
pub unsafe fn take_dict_key_error() -> bool {
    crate::interp_exceptions::rpyexc_occurred()
}

/// Test-only structural hash hook.  Walks the same built-in type ladder
/// as `dict_keys_equal` (`:1207-1260`) so equal keys land in the same
/// bucket, giving `#[cfg(test)]` dict tests a single deterministic hash
/// path without reaching into `pyre-interpreter`'s `space.hash_w` (which
/// lives in a crate above this one).  Installed via
/// `dict_callbacks::object_callbacks_test_slots` by the test harness;
/// never a production code path — production hashes exclusively through
/// `space.hash_w` (`baseobjspace.py is_none`).
/// Shared str-key digest for the test hooks: the WTF-8 byte sequence hashed
/// with `DefaultHasher`.  Used by both [`builtin_structural_hash`]'s str arm
/// (object-keyed) and the str-keyed `hash_str` test hook so a key stored via
/// `hash_w` and probed via a borrowed `StrLookupKey` land in the same bucket.
#[cfg(test)]
fn structural_str_hash_bytes(bytes: &[u8]) -> i64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    bytes.hash(&mut h);
    h.finish() as i64
}

/// `HashStrHookFn` test trampoline pairing with [`builtin_structural_hash`].
#[cfg(test)]
unsafe fn builtin_structural_str_hash(ptr: *const u8, len: usize) -> i64 {
    structural_str_hash_bytes(unsafe { std::slice::from_raw_parts(ptr, len) })
}

#[cfg(test)]
unsafe fn builtin_structural_hash(obj: PyObjectRef) -> i64 {
    if obj.is_null() {
        return 0;
    }
    if crate::is_bool(obj) {
        return crate::w_bool_get_value(obj) as i64;
    }
    if crate::is_int(obj) {
        return crate::w_int_get_value(obj);
    }
    if crate::is_str(obj) {
        // Hash the WTF-8 bytes so a lone-surrogate key does not panic in
        // `w_str_get_value`; the byte sequence is the hashed identity.
        return structural_str_hash_bytes(crate::w_str_get_wtf8(obj).as_bytes());
    }
    if crate::bytesobject::is_bytes(obj) {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        crate::bytesobject::w_bytes_data(obj).hash(&mut h);
        return h.finish() as i64;
    }
    if crate::is_tuple(obj) {
        let n = crate::w_tuple_len(obj);
        let mut acc: i64 = 0x345678;
        for i in 0..n {
            let e = crate::w_tuple_getitem(obj, i as i64).unwrap_or(std::ptr::null_mut());
            acc = acc
                .wrapping_mul(1000003)
                .wrapping_add(builtin_structural_hash(e));
        }
        return acc;
    }
    if crate::is_frozenset(obj) {
        // Order-independent (xor) so frozenset({a,b}) and frozenset({b,a})
        // hash equal, matching `dict_keys_equal`'s set-containment arm.
        let mut acc: i64 = 0;
        for &e in crate::w_set_items(obj).iter() {
            acc ^= builtin_structural_hash(e);
        }
        return acc;
    }
    obj as usize as i64
}

/// `pypy/objspace/std/dictmultiobject.py W_DictMultiObject(W_Root)`
/// abstract base — both `W_DictObject` (regular dicts) and
/// `W_ModuleDictObject` (module/global dicts) inherit from it.
///
/// ```python
/// class W_DictMultiObject(W_Root):
///     """ Abstract base class that does not store a strategy. """
///     __slots__ = ['space', 'dstorage']
///
///     def get_strategy(self):
///         raise NotImplementedError("abstract method")
///
///     def set_strategy(self, strategy):
///         raise NotImplementedError("abstract method")
/// ```
///
/// Pyre's `space` field is implicit (no `ObjSpace` shim per-dict);
/// `dstorage` lives on each concrete subclass as the appropriate type
/// (`*mut Vec<(PyObjectRef, PyObjectRef)>` for W_DictObject,
/// `*mut ModuleDictStorage` for W_ModuleDictObject).  The trait
/// surfaces the abstract `get_strategy` / `set_strategy` for static
/// trait-dispatch sites; runtime polymorphic dispatch (i.e. when only
/// a `PyObjectRef` is in hand) goes through the free function
/// [`w_dict_get_strategy`].
#[allow(non_camel_case_types)]
pub trait W_DictMultiObject {
    /// `dictmultiobject.py W_DictMultiObject.get_strategy`
    /// abstract method, overridden by `W_DictObject` (`:321-322`) and
    /// `W_ModuleDictObject` (`:338-339`).  Each concrete subclass
    /// returns its strategy slot.
    fn get_strategy(&self) -> &crate::dictmultiobject::DictStrategy;

    /// `dictmultiobject.py W_DictMultiObject.set_strategy`
    /// abstract method, overridden by `W_DictObject` (`:324-325`) and
    /// `W_ModuleDictObject` (`:341-342`).  Pyre limits the setter to
    /// a `&'static DictStrategy` (the singleton dispatch surface);
    /// W_ModuleDictObject strategy promotion to ObjectDictStrategy
    /// continues to go through `w_module_dict_switch_to_object_strategy`
    /// per `celldict.py switch_to_object_strategy`.
    fn set_strategy(&mut self, strategy: &'static DictStrategy);
}

/// `pypy/objspace/std/dictmultiobject.py W_DictObject(W_DictMultiObject)`
/// — the regular-dict concrete subclass.  PyPy slots are
/// `['dstrategy']` on top of W_DictMultiObject's `['space', 'dstorage']`;
/// pyre carries the same logical slots.
///
/// Layout: `[ob_header | dstorage | dstrategy]`
///
/// Slots:
/// - `dstorage`: erased ObjectDictStrategy storage —
///   `Vec<(PyObjectRef, PyObjectRef)>` matches PyPy's
///   `r_dict(space.eq_w, space.hash_w)` storage (`:1209-1212`).  Keys
///   compared by the table's `fnkeyeq` (`ll_keyeq_custom`) after a
///   callback-free identity / builtin-ladder probe.
/// - `dstrategy`: PyPy `:315 __slots__ = ['dstrategy']`.  Reference
///   to the active strategy singleton; `space.fromcache(StrategyCls)`
///   returns the same instance per space. The singleton is a prebuilt
///   instance (dyn-call receiver); [`DictStrategy`] holds the trait
///   object so this slot stays one word. New dicts start in
///   `ObjectDictStrategy`; promotion is `w_dict_set_strategy`
///   per `set_strategy`.
#[repr(C)]
pub struct W_DictObject {
    pub ob_header: PyObject,
    /// `dstorage` from `W_DictMultiObject.__slots__` (`dictmultiobject.py`).
    /// PyPy's `rerased`-erased storage; pyre uses [`GCREF`] for the
    /// same opacity contract (`llmemory.GCREF`).  Each strategy
    /// `unerase(dict.dstorage)` via a typed accessor.  The erased pointer is a
    /// GC-managed storage box (`gc_alloc_young_storage_box`, one per-strategy
    /// concrete type: [`ObjectDictStorage`] / [`IntDictStorage`] /
    /// [`BytesDictStorage`] / [`UnicodeDictStorage`] /
    /// `identitydict::IdentityDictStorage` /
    /// `kwargsdict::KwargsDictStorage`), so `w_dict.dstorage = strategy.erase(new)`
    /// is a `setfield_gc` and the old box is reclaimed by the sweep — matching
    /// PyPy's `r_dict` = GcStruct("dicttable") (rdict.py).  A MapDictStrategy
    /// `dstorage` is instead the backing instance (a GC edge, mapdict.rs); the
    /// side-table holder ([`w_dict_new_unmanaged_side_table_value`]) keeps an
    /// off-GC `malloc_raw` box.
    pub dstorage: GCREF,
    /// `dstrategy` from `W_DictMultiObject.__slots__` (`dictmultiobject.py`).
    /// One GC instance pointer, like `W_ModuleDictObject.mstrategy`.
    /// [`DictStrategy`] is the `rclass.OBJECT` base with immutable typeptr.
    /// Concrete strategies have their own GC ids and typed method tables.
    /// `jtransform.handle_getfield_typeptr` guards the receiver's class
    /// before `MethodsPBCRepr.redispatch_call` reads its method slot.
    pub dstrategy: &'static DictStrategy,
    /// Advanced by a keyed delete and by a reorder ([`w_dict_bump_keys_version`]).
    pub keys_version: usize,
}

/// Typed accessor — `dictmultiobject.py ObjectDictStrategy.getitem`
/// (`self.unerase(w_dict.dstorage)`) returns the `r_dict(dict_keys_equal,
/// hash_w)` backing.  Pyre stores this as `IndexMap<ObjectKey,
/// PyObjectRef>`: a hash bucket for O(1) lookup that also preserves
/// insertion order.
/// `UnicodeDictStrategy` erases its own table; see
/// [`w_dict_unicode_storage`].
///
/// # Safety
/// `obj` must point to a valid `W_DictObject` on `ObjectDictStrategy`.
#[inline]
pub unsafe fn w_dict_object_storage<'a>(obj: PyObjectRef) -> &'a ObjectDictStorage {
    let dict = &*(obj as *const W_DictObject);
    &*(dict.dstorage as *const ObjectDictStorage)
}

#[inline]
unsafe fn object_dict_table(obj: PyObjectRef) -> *const ObjectDictStorage {
    (*(obj as *const W_DictObject)).dstorage as *const ObjectDictStorage
}

/// Mutable typed accessor — write-side of [`w_dict_object_storage`].
///
/// # Safety
/// Same as [`w_dict_object_storage`].
#[inline]
pub unsafe fn w_dict_object_storage_mut<'a>(obj: PyObjectRef) -> &'a mut ObjectDictStorage {
    let dict = &mut *(obj as *mut W_DictObject);
    &mut *(dict.dstorage as *mut ObjectDictStorage)
}

/// Typed accessor for `IntDictStrategy.unerase(w_dict.dstorage)` —
/// `dictmultiobject.py IntDictStrategy.erase/unerase` pair
/// produced by `rerased.new_erasing_pair("integer")`.  Returns the
/// native `IndexMap<i64, PyObjectRef>` backing — insertion-ordered
/// hash bucket matching PyPy's `Dict[int, W_Root]` (RPython resolves
/// to an order-preserving hash table at translation time).
///
/// # Safety
/// `obj` must point to a valid `W_DictObject` whose strategy is
/// [`crate::dictmultiobject::IntDictStrategy`].
#[inline]
pub unsafe fn w_dict_int_storage<'a>(obj: PyObjectRef) -> &'a IntDictStorage {
    let dict = &*(obj as *const W_DictObject);
    &*(dict.dstorage as *const IntDictStorage)
}

/// Mutable counterpart of [`w_dict_int_storage`].
///
/// # Safety
/// Same as [`w_dict_int_storage`].
#[inline]
pub unsafe fn w_dict_int_storage_mut<'a>(obj: PyObjectRef) -> &'a mut IntDictStorage {
    let dict = &mut *(obj as *mut W_DictObject);
    &mut *(dict.dstorage as *mut IntDictStorage)
}

/// Typed accessor for `BytesDictStrategy.unerase(w_dict.dstorage)` —
/// `dictmultiobject.py BytesDictStrategy.erase/unerase` pair
/// produced by `rerased.new_erasing_pair("bytes")`.  Returns the
/// native `RDict<BytesKey, PyObjectRef>` backing — insertion-ordered
/// hash bucket matching PyPy `Dict[str, W_Root]` (RPython resolves to
/// an order-preserving hash table at translation time). The key is the
/// `BytesBlock` `unerase` returns, not a copy of its characters.
///
/// # Safety
/// `obj` must point to a valid `W_DictObject` whose strategy is
/// [`crate::dictmultiobject::BytesDictStrategy`].
#[inline]
pub unsafe fn w_dict_bytes_storage<'a>(obj: PyObjectRef) -> &'a BytesDictStorage {
    let dict = &*(obj as *const W_DictObject);
    &*(dict.dstorage as *const BytesDictStorage)
}

/// Mutable counterpart of [`w_dict_bytes_storage`].
///
/// # Safety
/// Same as [`w_dict_bytes_storage`].
#[inline]
pub unsafe fn w_dict_bytes_storage_mut<'a>(obj: PyObjectRef) -> &'a mut BytesDictStorage {
    let dict = &mut *(obj as *mut W_DictObject);
    &mut *(dict.dstorage as *mut BytesDictStorage)
}

/// Typed accessor for `UnicodeDictStrategy.unerase(w_dict.dstorage)` —
/// the `rerased.new_erasing_pair("unicode")` pair over
/// `create_empty_unicode_key_dict`'s `r_dict(unicode_eq, unicode_hash)`
/// (`dictmultiobject.py`). The key is the `W_UnicodeObject` itself.
///
/// # Safety
/// `obj` must point to a valid `W_DictObject` whose strategy is
/// [`UnicodeDictStrategy`].
#[inline]
pub unsafe fn w_dict_unicode_storage<'a>(obj: PyObjectRef) -> &'a UnicodeDictStorage {
    let dict = &*(obj as *const W_DictObject);
    &*(dict.dstorage as *const UnicodeDictStorage)
}

/// Mutable counterpart of [`w_dict_unicode_storage`].
///
/// # Safety
/// Same as [`w_dict_unicode_storage`].
#[inline]
pub unsafe fn w_dict_unicode_storage_mut<'a>(obj: PyObjectRef) -> &'a mut UnicodeDictStorage {
    let dict = &mut *(obj as *mut W_DictObject);
    &mut *(dict.dstorage as *mut UnicodeDictStorage)
}

/// Typed accessor for `IdentityDictStrategy.unerase(w_dict.dstorage)` —
/// `identitydict.py`.
///
/// # Safety
/// `obj` must point to a valid `W_DictObject` on
/// [`crate::identitydict::IdentityDictStrategy`].
#[inline]
pub unsafe fn w_dict_identity_storage<'a>(
    obj: PyObjectRef,
) -> &'a crate::identitydict::IdentityDictStorage {
    let dict = &*(obj as *const W_DictObject);
    &*(dict.dstorage as *const crate::identitydict::IdentityDictStorage)
}

/// GC type id assigned to `W_DictObject` at JitDriver init time.
pub const W_DICT_GC_TYPE_ID: u32 = 29;
/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for `W_DictObject`.
pub static W_DICT_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::with(W_DICT_GC_TYPE_ID);

// ── dstorage GC-managed storage boxes ───────────────────────────────
//
// PyPy's `W_DictMultiObject.dstorage` (`dictmultiobject.py`) erases an
// `r_dict` = `GcStruct("dicttable")` (rdict.py:210) — GC-managed, so
// `w_dict.dstorage = strategy.erase(new)` is a `setfield_gc` and the old
// table is reclaimed by the collector. pyre stores the same erased handle
// as a `*mut u8`, but each concrete strategy backs it with a native Rust
// container. Those containers now live in a GC-managed box born young
// (`gc_alloc_young_storage_box`, [`crate::gc_storage`]) tagged with a per-type
// runtime-assigned id — the mapdict storage `ItemsBlock`
// (`PY_OBJECT_ARRAY_GC_TYPE_ID`) precedent (`object_array.rs`). Each box
// that holds a GC reference has its own custom trace
// (`object_dict_storage_custom_trace` and the
// int/bytes/unicode/identity/kwargs twins). `dict_object_custom_trace` forwards
// the `dstorage` slot only. `DictStrategy::walk_gc_refs` remains the
// walker for an immortal or off-GC owner. Box reassignment on a strategy
// switch is a plain field store; the unreachable old box is reclaimed by
// the sweep, which runs the box tid's `storage_box_destructor` drop glue.
//
// Ids are auto-assigned (like the bigint box, `longobject.rs`) so they land
// at the registry tail and don't perturb the fixed-const tid chain.

/// `ObjectDictStrategy` backing — erased
/// `r_dict(dict_keys_equal, hash_w)` (`dictmultiobject.py`). Also the
/// universal `switch_to_object_strategy` sink and the identity-dict
/// promotion target. Custom tables carry `fnkeyeq` / `fnkeyhash` in
/// [`ObjectKeyBuildHasher`] (`rordereddict.py` `get_ll_dict`).
pub type ObjectDictStorage =
    crate::rordereddict::RDict<ObjectKey, PyObjectRef, ObjectKeyBuildHasher>;
pub const OBJECT_DICT_STORAGE_SIZE: usize = std::mem::size_of::<ObjectDictStorage>();
pub const OBJECT_DICT_STORAGE_ALIGN: usize = std::mem::align_of::<ObjectDictStorage>();

#[inline]
pub fn object_dict_storage_new() -> ObjectDictStorage {
    ObjectDictStorage::with_hasher(crate::dict_callbacks::object_key_build_hasher())
}

#[inline]
pub fn object_dict_storage_with_capacity(capacity: usize) -> ObjectDictStorage {
    ObjectDictStorage::with_capacity_and_hasher(
        capacity,
        crate::dict_callbacks::object_key_build_hasher(),
    )
}

/// `ll_int_hash` (`rpython/rtyper/lltypesystem/rint.py`) — an integer key
/// hashes to itself, and `rordereddict` feeds that straight into the table.
///
/// The clustering an identity hash invites on keys that share low bits is what
/// `ll_dict_lookup`'s perturb loop exists for: it folds the high bits back in
/// after the first probe (`rordereddict.py`).  A digest here would
/// only be paying for the mixing twice.
#[derive(Default)]
pub struct IntKeyHasher(u64);

impl std::hash::Hasher for IntKeyHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for (shift, byte) in bytes.iter().copied().take(8).enumerate() {
            self.0 |= (byte as u64) << (shift * 8);
        }
    }

    #[inline]
    fn write_i64(&mut self, value: i64) {
        self.0 = value as u64;
    }
}

/// `IntDictStrategy` backing — erased `Dict[int, W_Root]`
/// (`dictmultiobject.py`).
pub type IntKeyHash = std::hash::BuildHasherDefault<IntKeyHasher>;
/// See [`BytesDictStorage`].
pub type BytesKeyHash = CachedObjectDigestBuildHasher;
pub type IntDictStorage = crate::rordereddict::RDict<i64, PyObjectRef, IntKeyHash>;
pub const INT_DICT_STORAGE_SIZE: usize = std::mem::size_of::<IntDictStorage>();
pub const INT_DICT_STORAGE_ALIGN: usize = std::mem::align_of::<IntDictStorage>();
/// `BytesDictStrategy` backing — erased `Dict[str, W_Root]`
/// (`dictmultiobject.py`). `unerase` yields [`BytesKey`], the block the
/// wrapped `bytes` object holds.
///
/// [`BytesKey`] writes `ll_strhash`, the digest memoized in the STR header
/// (`rstr.py` `LLHelpers.ll_strhash` / `STR.hash`), and [`BytesKeyHash`]
/// hands it to the table unchanged, the way `ll_dict_lookup` takes
/// `d.keyhash(key)` (`rordereddict.py`).
pub type BytesDictStorage = crate::rordereddict::RDict<BytesKey, PyObjectRef, BytesKeyHash>;
pub const BYTES_DICT_STORAGE_SIZE: usize = std::mem::size_of::<BytesDictStorage>();
pub const BYTES_DICT_STORAGE_ALIGN: usize = std::mem::align_of::<BytesDictStorage>();
/// See [`UnicodeDictStorage`].
pub type UnicodeKeyHash = CachedObjectDigestBuildHasher;
/// `UnicodeDictStrategy` backing — erased `r_dict(unicode_eq, unicode_hash)`
/// (`dictmultiobject.py create_empty_unicode_key_dict`).
///
/// [`UnicodeKey`] writes the digest memoized on the string, the one
/// [`object_key_for`] answers for the same exact `str`, and
/// [`UnicodeKeyHash`] hands it to the table unchanged.
pub type UnicodeDictStorage = crate::rordereddict::RDict<UnicodeKey, PyObjectRef, UnicodeKeyHash>;
pub const UNICODE_DICT_STORAGE_SIZE: usize = std::mem::size_of::<UnicodeDictStorage>();
pub const UNICODE_DICT_STORAGE_ALIGN: usize = std::mem::align_of::<UnicodeDictStorage>();

macro_rules! dict_storage_gc_type_id {
    ($atomic:ident, $cell:ident, $setter:ident, $getter:ident, $ty:ty, $doc:literal) => {
        /// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for this storage box.
        pub static $cell: crate::lltype::TypeIdCell = crate::lltype::TypeIdCell::auto();
        #[doc = $doc]
        static $atomic: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        #[doc = concat!("Record the GC type id registered for the `", stringify!($ty), "` box.")]
        pub fn $setter(id: u32) {
            $atomic.store(id, std::sync::atomic::Ordering::Relaxed);
        }
        #[doc = concat!("Read the runtime-assigned GC type id for the `", stringify!($ty), "` box.")]
        // Assigned once at startup, before any trace is recorded.
        #[majit_macros::elidable_cannot_raise]
        pub fn $getter() -> u32 {
            $atomic.load(std::sync::atomic::Ordering::Relaxed)
        }
    };
}

dict_storage_gc_type_id!(
    OBJECT_DICT_STORAGE_GC_TYPE_ID,
    OBJECT_DICT_STORAGE_GC_TYPE_ID_CELL,
    set_object_dict_storage_gc_type_id,
    object_dict_storage_gc_type_id,
    ObjectDictStorage,
    "Runtime-assigned GC type id for the `ObjectDictStorage` box."
);

dict_storage_gc_type_id!(
    UNICODE_DICT_STORAGE_GC_TYPE_ID,
    UNICODE_DICT_STORAGE_GC_TYPE_ID_CELL,
    set_unicode_dict_storage_gc_type_id,
    unicode_dict_storage_gc_type_id,
    UnicodeDictStorage,
    "Runtime-assigned GC type id for the `UnicodeDictStorage` box."
);

/// `dictmultiobject.py create_empty_unicode_key_dict` — the empty
/// `r_dict(unicode_eq, unicode_hash)`, a nursery `dicttable`
/// (`rordereddict.py ll_newdict` / `jtransform.py rewrite_op_malloc`).
pub fn create_empty_unicode_key_dict() -> GCREF {
    crate::lltype::malloc_young_nonmoving_storage!(
        unicode_dict_storage_gc_type_id(),
        UNICODE_DICT_STORAGE_SIZE,
        UNICODE_DICT_STORAGE_ALIGN,
        UnicodeDictStorage,
        d => crate::rordereddict::rdict_ll_newdict_fields!(d),
    ) as GCREF
}
dict_storage_gc_type_id!(
    INT_DICT_STORAGE_GC_TYPE_ID,
    INT_DICT_STORAGE_GC_TYPE_ID_CELL,
    set_int_dict_storage_gc_type_id,
    int_dict_storage_gc_type_id,
    IntDictStorage,
    "Runtime-assigned GC type id for the `IntDictStorage` box."
);
dict_storage_gc_type_id!(
    BYTES_DICT_STORAGE_GC_TYPE_ID,
    BYTES_DICT_STORAGE_GC_TYPE_ID_CELL,
    set_bytes_dict_storage_gc_type_id,
    bytes_dict_storage_gc_type_id,
    BytesDictStorage,
    "Runtime-assigned GC type id for the `BytesDictStorage` box."
);

/// `interp_pickle.py W_Pickler.memo`: `{W_Root: int}`, keyed by identity.
pub type IdentityMemoStorage = crate::rordereddict::RDict<
    crate::identitydict::IdentityKey,
    i64,
    CachedObjectDigestBuildHasher,
>;
pub const IDENTITY_MEMO_STORAGE_SIZE: usize = std::mem::size_of::<IdentityMemoStorage>();
pub const IDENTITY_MEMO_STORAGE_ALIGN: usize = std::mem::align_of::<IdentityMemoStorage>();
/// `W_Pickler.str_memo`: `{utf8 str: int}`. The key is the `W_UnicodeObject`, whose digest is memoized.
pub type UnicodeMemoStorage = crate::rordereddict::RDict<UnicodeKey, i64, UnicodeKeyHash>;
pub const UNICODE_MEMO_STORAGE_SIZE: usize = std::mem::size_of::<UnicodeMemoStorage>();
pub const UNICODE_MEMO_STORAGE_ALIGN: usize = std::mem::align_of::<UnicodeMemoStorage>();
/// `W_Pickler.bytes_memo`: `{bytes str: int}`.
pub type BytesMemoStorage = crate::rordereddict::RDict<BytesKey, i64, BytesKeyHash>;
pub const BYTES_MEMO_STORAGE_SIZE: usize = std::mem::size_of::<BytesMemoStorage>();
pub const BYTES_MEMO_STORAGE_ALIGN: usize = std::mem::align_of::<BytesMemoStorage>();

dict_storage_gc_type_id!(
    IDENTITY_MEMO_STORAGE_GC_TYPE_ID,
    IDENTITY_MEMO_STORAGE_GC_TYPE_ID_CELL,
    set_identity_memo_storage_gc_type_id,
    identity_memo_storage_gc_type_id,
    IdentityMemoStorage,
    "Runtime-assigned GC type id for the `IdentityMemoStorage` box."
);
dict_storage_gc_type_id!(
    UNICODE_MEMO_STORAGE_GC_TYPE_ID,
    UNICODE_MEMO_STORAGE_GC_TYPE_ID_CELL,
    set_unicode_memo_storage_gc_type_id,
    unicode_memo_storage_gc_type_id,
    UnicodeMemoStorage,
    "Runtime-assigned GC type id for the `UnicodeMemoStorage` box."
);
dict_storage_gc_type_id!(
    BYTES_MEMO_STORAGE_GC_TYPE_ID,
    BYTES_MEMO_STORAGE_GC_TYPE_ID_CELL,
    set_bytes_memo_storage_gc_type_id,
    bytes_memo_storage_gc_type_id,
    BytesMemoStorage,
    "Runtime-assigned GC type id for the `BytesMemoStorage` box."
);

/// Empty identity-keyed pickler memo (`interp_pickle.py W_Pickler.__init__` `self.memo = {}`).
pub fn new_identity_memo() -> GCREF {
    crate::lltype::malloc_young_nonmoving_storage!(
        identity_memo_storage_gc_type_id(),
        IDENTITY_MEMO_STORAGE_SIZE,
        IDENTITY_MEMO_STORAGE_ALIGN,
        IdentityMemoStorage,
        d => crate::rordereddict::rdict_ll_newdict_fields!(d),
    ) as GCREF
}

/// Empty unicode value-memo (`interp_pickle.py W_Pickler.__init__` `self.str_memo = {}`).
pub fn new_unicode_memo() -> GCREF {
    crate::lltype::malloc_young_nonmoving_storage!(
        unicode_memo_storage_gc_type_id(),
        UNICODE_MEMO_STORAGE_SIZE,
        UNICODE_MEMO_STORAGE_ALIGN,
        UnicodeMemoStorage,
        d => crate::rordereddict::rdict_ll_newdict_fields!(d),
    ) as GCREF
}

/// Empty bytes value-memo (`interp_pickle.py W_Pickler.__init__` `self.bytes_memo = {}`).
pub fn new_bytes_memo() -> GCREF {
    crate::lltype::malloc_young_nonmoving_storage!(
        bytes_memo_storage_gc_type_id(),
        BYTES_MEMO_STORAGE_SIZE,
        BYTES_MEMO_STORAGE_ALIGN,
        BytesMemoStorage,
        d => crate::rordereddict::rdict_ll_newdict_fields!(d),
    ) as GCREF
}

/// `GCTypeLayoutBuilder.consider_constant` preserves the immortal flags.
pub fn stamp_prebuilt_dict_strategy(strategy: &DictStrategy) {
    unsafe {
        let tid = ((*strategy.typeptr).gc_type_id)();
        let hdr = majit_gc::header::header_of(strategy as *const DictStrategy as usize);
        *hdr = majit_gc::header::GcHeader::with_flags(tid, (*hdr).flags());
    }
}

/// Reclaim an off-GC `ObjectDictStorage` box that is NOT collector-owned.
///
/// After the storage-box migration, a regular dict's `dstorage` is a
/// GC-managed box reclaimed by the sweep (its tid carries the drop glue), so
/// the sweep-time `dict_object_destructor` must not free it. The sole
/// off-GC exception is [`w_dict_new_unmanaged_side_table_value`], whose
/// holder is not GC-managed (root-walked, never custom-traced) and keeps a
/// host `ObjectDictStorage` box. `try_gc_owns_object` discriminates —
/// mirrors `object_array::dealloc_items_block`.
///
/// # Safety
/// `dstorage` must be null or a valid `ObjectDictStorage` pointer.
#[inline]
pub unsafe fn dealloc_offgc_object_dict_storage(dstorage: GCREF) {
    if dstorage.is_null() {
        return;
    }
    if !crate::gc_hook::try_gc_owns_object(dstorage) {
        crate::gc_storage::dealloc_host_storage_box(dstorage as *mut ObjectDictStorage);
    }
}

/// Fixed payload size (`framework.py:811`).
pub const W_DICT_OBJECT_SIZE: usize = std::mem::size_of::<W_DictObject>();

impl crate::lltype::GcType for W_DictObject {
    fn type_id() -> u32 {
        W_DICT_GC_TYPE_ID
    }
    const SIZE: usize = W_DICT_OBJECT_SIZE;
}

/// `pypy/objspace/std/dictmultiobject.py W_DictObject(W_DictMultiObject)`
/// inheritance — `get_strategy`/`set_strategy` overrides read/write
/// the `dstrategy` slot directly.
impl W_DictMultiObject for W_DictObject {
    #[inline]
    fn get_strategy(&self) -> &crate::dictmultiobject::DictStrategy {
        self.dstrategy
    }

    #[inline]
    fn set_strategy(&mut self, strategy: &'static DictStrategy) {
        self.dstrategy = strategy;
    }
}

/// Remember a dict whose body or storage box is about to receive a young
/// reference.
///
/// Residual (`@dont_look_inside`, `rlib/jit.py`), the shape of mapdict's
/// `instance_write_barrier`: a store into the box's entries is not a
/// `setfield_gc` / `setarrayitem_gc` the backend rewrite can put
/// `COND_CALL_GC_WB` in front of. The header-flag test below is GC code,
/// which jitcode never contains.
#[majit_macros::dont_look_inside]
#[inline]
pub fn dict_write_barrier(obj: PyObjectRef) {
    // `FixedObjectArray::set_ref`: inspect TRACK_YOUNG_PTRS inline and
    // enter the barrier only while the old holder still needs to be
    // remembered. The dict body is remembered for the `dstorage` field
    // store. Entry stores land in the storage box (`rordereddict.py`
    // `GcStruct("dicttable")`), which has its own trace, so that box is
    // remembered even when the body is young or already on the remembered
    // set. Map and Class `dstorage` is the instance or the type, not a box.
    if obj.is_null() {
        return;
    }
    let header = unsafe { majit_gc::header::header_of(obj as usize) };
    if unsafe { (*header).has_flag(majit_gc::GcFlags::GCFLAG_TRACK_YOUNG_PTRS) } {
        crate::gc_hook::try_gc_write_barrier_managed(obj as crate::gc_hook::GCREF);
    }
    if unsafe { is_any_dict(obj) } {
        let dict = unsafe { &*(obj as *const W_DictObject) };
        let kind = dict.dstrategy.strategy_kind();
        if kind != StrategyKind::Map && kind != StrategyKind::Class && !dict.dstorage.is_null() {
            crate::gc_hook::try_gc_write_barrier(dict.dstorage as crate::gc_hook::GCREF);
        }
    }
}

/// Point a regular dict at a freshly filled object-strategy storage box.
///
/// The box is born young (`gc_alloc_young_storage_box`) and the keys and
/// values just written into it may be nursery-born too — typed-strategy
/// switches mint `newint` / `newbytes` wrappers, and kwargs / identity
/// copies keep whatever age the previous table held. The dict's custom_trace
/// is the only walker of those interiors, so an already-old dict has to be
/// remembered before the next minor (`setfield_gc` on `dstorage`) or the box
/// and its contents are freed under it.
pub(crate) unsafe fn install_object_dict_storage(
    w_dict: PyObjectRef,
    new_storage: *mut ObjectDictStorage,
) {
    install_dict_storage(w_dict, new_storage as GCREF, object_dict_strategy_ref());
}

/// `pypy/objspace/std/dictmultiobject.py W_DictObject.get_strategy`
/// (the regular-dict subclass returns its `dstrategy` slot directly).
///
/// `pypy/objspace/std/dictmultiobject.py W_DictMultiObject.get_strategy`
/// abstract method, overridden by `W_DictObject` (`:321-322`) and
/// `W_ModuleDictObject` (`:338-339`).  Polymorphic dispatch: returns
/// the strategy live in the dict's slot — `dstrategy` for regular
/// dicts (currently always `ObjectDictStrategy`), or `mstrategy`
/// (the per-allocation `ModuleDictStrategy`) for module dicts.
///
/// The `&'static` lifetime is sound because pyre's strategy
/// allocations (`malloc_raw` + `Box::leak` pattern for
/// `ModuleDictStrategy`) live for the program duration, matching the
/// strategy-singleton model of PyPy `space.fromcache(StrategyCls)`.
///
/// # Safety
/// `obj` must be a valid PyObjectRef pointing at a `W_DictObject` or
/// `W_ModuleDictObject`.
#[inline]
pub unsafe fn w_dict_get_strategy(
    obj: PyObjectRef,
) -> &'static crate::dictmultiobject::DictStrategy {
    if is_module_dict(obj) {
        let strat_ptr = (*(obj as *const W_ModuleDictObject)).mstrategy;
        return &*strat_ptr;
    }
    let dict = &*(obj as *const W_DictObject);
    dict.dstrategy
}

/// `W_DictObject.get_strategy` / `W_ModuleDictObject.get_strategy` — the
/// strategy instance stored in `dstrategy` / `mstrategy`.
///
/// `BaseIteratorImplementation.__init__` keeps this pointer as
/// `self.strategy`; `_new_next` tests identity against
/// `self.w_dict.get_strategy()`.
///
/// # Safety
/// `obj` must point to a live `W_DictObject` or `W_ModuleDictObject`.
#[inline]
pub unsafe fn w_dict_strategy_ref(obj: PyObjectRef) -> &'static DictStrategy {
    if is_module_dict(obj) {
        &*(*(obj as *const W_ModuleDictObject)).mstrategy
    } else {
        (*(obj as *const W_DictObject)).dstrategy
    }
}

/// Concrete class selection through `W_DictMultiObject.get_strategy`.
///
/// # Safety
/// `obj` must be a valid `W_DictObject` or `W_ModuleDictObject`.
#[inline]
pub unsafe fn w_dict_strategy_kind(obj: PyObjectRef) -> StrategyKind {
    w_dict_get_strategy(obj).strategy_kind()
}

/// `pypy/objspace/std/dictmultiobject.py W_DictMultiObject.set_strategy`
/// abstract method, overridden by `W_DictObject` (`:324-325`) and
/// `W_ModuleDictObject` (`:341-342`).  Polymorphic dispatch: writes
/// the strategy slot of whichever subclass `obj` points to.
///
/// # Safety
/// `obj` must be a valid PyObjectRef pointing at a `W_DictObject` or
/// `W_ModuleDictObject`.
#[inline]
pub unsafe fn w_dict_set_strategy(obj: PyObjectRef, strategy: &'static DictStrategy) {
    if is_module_dict(obj) {
        (*(obj as *mut W_ModuleDictObject)).set_strategy(strategy);
        dict_write_barrier(obj);
        return;
    }
    let dict = &mut *(obj as *mut W_DictObject);
    dict.dstrategy = strategy;
}

/// `celldict.py getdictvalue_no_unwrapping` slot lookup for the JIT
/// global cell fast path.  Returns the insertion-order index of `name`
/// inside the module dict's `ModuleDictStorage`, or `None` when `obj` is
/// not a `W_ModuleDictObject` in `ModuleDictStrategy` mode (after
/// `switch_to_object_strategy` the erased `dstorage` holds ObjectDictStorage and
/// the version-keyed cell path is permanently invalid).  The index is
/// stable across in-place cell mutation and value overwrite (`IndexMap`
/// keeps the slot position), so it serves as the elidable lookup key.
///
/// # Safety
/// `obj` must be null or a valid PyObjectRef.
pub unsafe fn module_dict_cell_slot_of(obj: PyObjectRef, name: &str) -> Option<usize> {
    if obj.is_null() || !is_module_dict(obj) {
        return None;
    }
    let md = &*(obj as *const W_ModuleDictObject);
    if w_module_dict_is_object_strategy(obj) || md.dstorage.is_null() {
        return None;
    }
    (*(md.dstorage as *const crate::celldict::ModuleDictStorage)).index_of(
        &crate::celldict::Wtf8Chars(rustpython_wtf8::Wtf8::new(name)),
    )
}

/// `celldict.py _getdictvalue_no_unwrapping_pure` — the raw stored
/// value-or-cell at `slot` (the result of `getdictvalue_no_unwrapping`,
/// _not_ unwrapped).  `None` when `obj` is not a module dict in
/// `ModuleDictStrategy` mode or `slot` is out of range.
///
/// # Safety
/// `obj` must be null or a valid PyObjectRef.
pub unsafe fn module_dict_cell_at(obj: PyObjectRef, slot: usize) -> Option<PyObjectRef> {
    if obj.is_null() || !is_module_dict(obj) {
        return None;
    }
    let md = &*(obj as *const W_ModuleDictObject);
    if w_module_dict_is_object_strategy(obj) || md.dstorage.is_null() {
        return None;
    }
    (*(md.dstorage as *const crate::celldict::ModuleDictStorage))
        .get_slot(slot)
        .map(|(_, v)| *v)
        .filter(|p| !p.is_null())
}

/// Direct O(1) entry count of a module dict's `ModuleDictStorage`
/// (`dictmultiobject.py length` for the `ModuleDictStrategy`
/// case), bypassing the strategy vtable. `None` when `obj` is not a
/// `W_ModuleDictObject` in `ModuleDictStrategy` mode. Used by the JIT
/// frame-shape guard on the per-portal-entry hot path.
///
/// # Safety
/// `obj` must be null or a valid PyObjectRef.
pub unsafe fn module_dict_storage_len(obj: PyObjectRef) -> Option<usize> {
    if obj.is_null() || !is_module_dict(obj) {
        return None;
    }
    let md = &*(obj as *const W_ModuleDictObject);
    if w_module_dict_is_object_strategy(obj) || md.dstorage.is_null() {
        return None;
    }
    Some((*(md.dstorage as *const crate::celldict::ModuleDictStorage)).len())
}

/// `quasiimmut.py get_current_qmut_instance` for a module dict
/// strategy's `version?` quasi-immutable field (`celldict.py
/// _immutable_fields_ = ["version?"]`).  The recording binds the returned
/// instance, and the loop compiled from it registers there, so a later
/// `mutated()` (new key, `del`, `switch_to_object_strategy`, or a write that
/// replaces a stored cell) flips the flag and fails the loop's
/// `GUARD_NOT_INVALIDATED`.
///
/// Takes the strategy rather than the dict because that is what the trace pins:
/// `version` lives on the strategy, so the `QUASIIMMUT_FIELD` names it directly.
///
/// # Safety
/// `strategy` must be null or point at a valid `ModuleDictStrategy`.
pub unsafe fn module_dict_strategy_current_version_qmut(
    strategy: *mut crate::celldict::ModuleDictStrategy,
) -> Option<std::sync::Arc<crate::quasiimmut::QuasiImmut>> {
    if strategy.is_null() {
        return None;
    }
    Some((*strategy).current_version_qmut())
}

/// `pyjitpl.py MIFrame.opimpl_jit_force_quasi_immutable mutatebox.nonnull()` for this strategy's `version?`.
///
/// # Safety
/// `strategy` must be null or point at a valid `ModuleDictStrategy`.
pub unsafe fn module_dict_strategy_version_qmut_installed(
    strategy: *const crate::celldict::ModuleDictStrategy,
) -> bool {
    !strategy.is_null() && (*strategy).version_qmut_installed()
}

/// `quasiimmut.py do_force_quasi_immutable` for this strategy's
/// `version?` — the invalidation the tracer performs itself before aborting
/// (`pyjitpl.py:1113-1115`).
///
/// # Safety
/// `strategy` must be null or point at a valid `ModuleDictStrategy`.
pub unsafe fn module_dict_strategy_force_version_qmut(
    strategy: *const crate::celldict::ModuleDictStrategy,
) {
    if strategy.is_null() {
        return;
    }
    (*strategy).force_version_qmut();
}

/// Allocate a new empty dict per `dictmultiobject.py:67-69
/// allocate_and_init_instance`:
///
/// ```python
/// strategy = space.fromcache(EmptyDictStrategy)
/// storage = strategy.get_empty_storage()
/// W_DictObject.__init__(w_obj, space, strategy, storage)
/// ```
///
/// `EmptyDictStrategy.get_empty_storage` is `erase(None)`.  The first
/// mutating call promotes via `switch_to_correct_strategy` and installs
/// real storage, the same `w_dict_new_kwargs` path.
/// A traced call is [`newdict_empty`]: null `dstorage`, `EmptyDictStrategy`,
/// same shape as `ll_newdict`. `malloc_typed_managed` is the boxing primitive
/// `w_str_from_storage_and_length` / specialised-tuple constructors expose so
/// `fuse_boxing_alloc` emits `new_with_vtable`; `malloc_typed` leaks off-heap
/// (`alloc_with_gc_header`) and that pass treats it as non-movable.
#[inline(never)]
pub fn newdict_empty() -> PyObjectRef {
    crate::lltype::malloc_typed_managed(W_DictObject {
        ob_header: PyObject {
            ob_type: &DICT_TYPE as *const PyType,
            w_class: get_instantiate(&DICT_TYPE),
        },
        dstorage: std::ptr::null_mut(),
        dstrategy: crate::dictmultiobject::empty_dict_strategy_ref(),
        keys_version: 0,
    }) as PyObjectRef
}

/// Allocate a new empty dict per `dictmultiobject.py allocate_and_init_instance`.
///
/// One body: [`newdict_empty`] (`malloc_typed_managed` / `ll_newdict`).
/// `fuse_boxing_alloc` rewrites that cluster to `new_with_vtable`.
#[inline(never)]
pub fn w_dict_new() -> PyObjectRef {
    newdict_empty()
}

/// Empty `frozendict` — same `W_DictObject` payload as [`newdict_empty`],
/// allocated with [`crate::pyobject::FROZENDICT_TYPE`] the way
/// [`crate::setobject::w_frozenset_new`] allocates `W_SetObject` under
/// `FROZENSET_TYPE`.
#[inline(never)]
pub fn w_frozendict_new() -> PyObjectRef {
    crate::lltype::malloc_typed_managed(W_DictObject {
        ob_header: PyObject {
            ob_type: &crate::pyobject::FROZENDICT_TYPE as *const PyType,
            w_class: get_instantiate(&crate::pyobject::FROZENDICT_TYPE),
        },
        dstorage: std::ptr::null_mut(),
        dstrategy: crate::dictmultiobject::empty_dict_strategy_ref(),
        keys_version: 0,
    }) as PyObjectRef
}

/// Clone `obj`'s strategy + storage into a newly allocated exact `frozendict`.
///
/// `W_FrozensetObject.descr_new2` / `W_BaseSetObject.from_storage_and_strategy`
/// allocate a frozen instance then install the source's strategy and a copy
/// of its storage. Strategy `copy()` still mints a `dict`; adopt that
/// strategy/storage onto the new frozendict (`w_dict_adopt_regular_copy_for_empty_update`).
///
/// # Safety
/// `obj` must be a live `W_DictObject` (dict or frozendict storage).
pub unsafe fn w_frozendict_copy_from(obj: PyObjectRef) -> PyObjectRef {
    if obj.is_null() {
        let dst = w_frozendict_new();
        if crate::gc_hook::gc_alloc_failed_pending() && dst.is_null() {
            return crate::PY_NULL;
        }
        return dst;
    }
    let _roots = crate::gc_roots::push_roots();
    let src_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(obj);
    // Frozen destination header is allocated first
    // (`from_storage_and_strategy`); do not copy or adopt into a failed
    // header.
    let dst = w_frozendict_new();
    if crate::gc_hook::gc_alloc_failed_pending() && dst.is_null() {
        return crate::PY_NULL;
    }
    let dst_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(dst);
    let copied = w_dict_copy(crate::gc_roots::shadow_stack_get(src_slot));
    // `DictStrategy.copy` / `W_DictObject.copy` propagate construction
    // failure; do not adopt a null regular copy onto the frozendict.
    if crate::gc_hook::gc_alloc_failed_pending() && copied.is_null() {
        return crate::PY_NULL;
    }
    let copied_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(copied);
    w_dict_adopt_regular_copy_for_empty_update(
        crate::gc_roots::shadow_stack_get(dst_slot),
        crate::gc_roots::shadow_stack_get(copied_slot),
    );
    crate::gc_roots::shadow_stack_get(dst_slot)
}

/// Type-namespace twin of [`w_dict_new`].
///
/// `new_typeobject_with_metatype_and_layout` hands this dict to an `init`
/// closure as a Rust `PyObjectRef`. Descriptor allocation inside that
/// closure collects (`instantiate(GetSetProperty)` is young-nonmoving), and
/// the translator is not there to reload the local. A moving nursery birth
/// leaves `init` holding the corpse; `w_dict_setitem_str` then reads
/// poison (`posix.DirEntry` under `PYPY_GC_NURSERY=1`). Young-nonmoving
/// keeps the header address stable the way `w_getset_property_new` does.
#[majit_macros::dont_look_inside]
pub fn w_dict_new_nonmoving() -> PyObjectRef {
    let value = W_DictObject {
        ob_header: PyObject {
            ob_type: &DICT_TYPE as *const PyType,
            w_class: get_instantiate(&DICT_TYPE),
        },
        dstorage: std::ptr::null_mut(),
        dstrategy: crate::dictmultiobject::empty_dict_strategy_ref(),
        keys_version: 0,
    };
    let raw = crate::gc_hook::try_gc_alloc_young_nonmoving_no_collect_raw(
        W_DICT_GC_TYPE_ID,
        W_DICT_OBJECT_SIZE,
    );
    // `ll_dict_resize` / `GCBase.malloc`: allocation failure propagates;
    // do not retry on a second allocator while the collector exception is
    // pending.
    if crate::gc_hook::gc_alloc_failed_pending() && raw.is_null() {
        return crate::PY_NULL;
    }
    if raw.is_null() {
        // Stable (old) header: the caller hands this pointer into an `init`
        // closure by value, so a moving nursery fallback would recreate the
        // DirEntry poison read. Address stability is the contract.
        return alloc_dict_object(value, true);
    }
    unsafe {
        std::ptr::write(raw as *mut W_DictObject, value);
    }
    crate::gc_hook::try_gc_write_barrier(raw);
    raw as PyObjectRef
}

pub type MakeInstanceDictHookFn = fn() -> PyObjectRef;

majit_gc::global_hook!(static MAKE_INSTANCE_DICT_HOOK: MakeInstanceDictHookFn);

pub fn register_make_instance_dict_hook(hook: MakeInstanceDictHookFn) {
    MAKE_INSTANCE_DICT_HOOK.set(Some(hook));
}

pub fn clear_make_instance_dict_hook() {
    MAKE_INSTANCE_DICT_HOOK.set(None);
}

/// `dictmultiobject.py:56-73` `space.newdict(instance=True)`.
///
/// The interpreter installs the mapdict factory once its hooks are available.
/// The plain-dict fallback keeps pyre-object-only users working before that
/// initialization.
///
/// `#[dont_look_inside]` (`@jit.dont_look_inside`, `rlib/jit.py`): the body
/// dispatches through the runtime `MAKE_INSTANCE_DICT_HOOK` fn-pointer cell (or
/// falls back to [`w_dict_new`]); both arms return a fresh dict GCREF, so
/// residualising the whole getter models it by signature — a plain
/// `PyObjectRef` — instead of tracing the hook-cell indirection.
#[majit_macros::dont_look_inside]
pub fn w_dict_new_instance() -> PyObjectRef {
    match MAKE_INSTANCE_DICT_HOOK.get() {
        Some(factory) => factory(),
        None => w_dict_new(),
    }
}

/// `dictmultiobject.py allocate_and_init_instance` kwargs
/// branch — `strategy = space.fromcache(EmptyKwargsDictStrategy)`.
/// Function-call sites that build a `**kwargs` dict route through
/// this allocator so the first unicode setitem promotes the dict
/// directly to `KwargsDictStrategy` (skipping the regular
/// `UnicodeDictStrategy` intermediate).
///
/// Own graph so `fuse_boxing_alloc` rewrites the young
/// `malloc_typed_managed` cluster to `new_with_vtable` + field stores
/// (`allocate_and_init_instance` traces as plain malloc + setfields).
/// `alloc_dict_object` stays `@dont_look_inside` for every other
/// caller.
#[inline(never)]
pub fn w_dict_new_kwargs() -> PyObjectRef {
    crate::lltype::malloc_typed_managed(W_DictObject {
        ob_header: PyObject {
            ob_type: &DICT_TYPE as *const PyType,
            w_class: get_instantiate(&DICT_TYPE),
        },
        dstorage: std::ptr::null_mut(),
        dstrategy: crate::dictmultiobject::empty_kwargs_dict_strategy_ref(),
        keys_version: 0,
    }) as PyObjectRef
}

/// `dictmultiobject.py W_DictObject(space, strategy, storage)` as a
/// traced boxing cluster: caller-chosen strategy and `dstorage`, same
/// `malloc_typed_managed` shape as [`w_dict_new_kwargs`].
/// [`w_dict_new_with`] still goes through [`alloc_dict_object`].
#[inline(never)]
pub fn w_dict_new_traced(strategy: &'static DictStrategy, dstorage: GCREF) -> PyObjectRef {
    crate::lltype::malloc_typed_managed(W_DictObject {
        ob_header: PyObject {
            ob_type: &DICT_TYPE as *const PyType,
            w_class: get_instantiate(&DICT_TYPE),
        },
        dstorage,
        dstrategy: strategy,
        keys_version: 0,
    }) as PyObjectRef
}

/// `dictmultiobject.py W_DictObject(space, strategy, storage)` —
/// caller-chosen strategy + caller-owned dstorage.  Used by the
/// per-strategy `copy()` overrides (`:1152 AbstractTypedStrategy.copy`)
/// to allocate a fresh W_DictObject that preserves the source's
/// strategy + a freshly cloned typed storage box.  Length is computed
/// on demand by `strategy.length(self)` from the typed storage shape.
pub fn w_dict_new_with(strategy: &'static DictStrategy, dstorage: GCREF) -> PyObjectRef {
    if crate::gc_hook::gc_alloc_failed_pending() && dstorage.is_null() {
        return crate::PY_NULL;
    }
    // The clone filled the host table before the box existed, so no entry
    // store ran `dict_write_barrier`. Remember the box before
    // `alloc_dict_object`, which can collect.
    if !dstorage.is_null() {
        crate::gc_hook::try_gc_write_barrier(dstorage);
    }
    alloc_dict_object(
        W_DictObject {
            ob_header: PyObject {
                ob_type: &DICT_TYPE as *const PyType,
                w_class: get_instantiate(&DICT_TYPE),
            },
            dstorage,
            dstrategy: strategy,
            keys_version: 0,
        },
        false,
    )
}

/// Allocate a dict for a pyre-side address-keyed side table.
///
/// These tables are not part of the translated object graph yet, so the dict
/// holder itself must keep a stable raw address. The table walker traces the
/// entries through [`w_dict_walk_entries_mut`] instead.
///
/// Unlike a regular dict, this holder is not GC-managed (it is `malloc_typed`'d
/// with an object-root id and root-walked, never `dict_object_custom_trace`d),
/// so its `dstorage` stays an off-GC `malloc` box — the sole exception to
/// the S2 GC-managed storage-box migration. `dealloc_offgc_object_dict_storage`
/// frees it (its `try_gc_owns_object` guard is false for this box).
pub fn w_dict_new_unmanaged_side_table_value() -> PyObjectRef {
    let entries: *mut ObjectDictStorage = crate::lltype::malloc(object_dict_storage_new());
    crate::lltype::malloc_typed(W_DictObject {
        ob_header: PyObject {
            ob_type: &DICT_TYPE as *const PyType,
            w_class: get_instantiate(&DICT_TYPE),
        },
        dstorage: entries as GCREF,
        dstrategy: crate::dictmultiobject::object_dict_strategy_ref(),
        keys_version: 0,
    }) as PyObjectRef
}

/// Visit the raw `entries` vector's key/value slots with mutable access.
///
/// Used by pyre-side side table walkers whose dict object is not itself
/// GC-managed but whose contained PyObjectRef values still need relocation.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_dict_walk_entries_mut(obj: PyObjectRef, mut visitor: impl FnMut(&mut PyObjectRef)) {
    let entries = w_dict_object_storage_mut(obj);
    // `get_ll_dict`'s DICTENTRYARRAY edge is forwarded before its body is
    // inspected. A nursery from-space length word may already be a forwarder.
    let slot = entries.entries_slot() as *mut PyObjectRef;
    visitor(unsafe { &mut *slot });
    for (key, value) in entries.iter_mut_for_trace() {
        // Digest lives in `Entry.f_hash` (`ll_hash_from_cache`) and is
        // content-derived (`space.hash_w`), so rewriting the pointer word
        // after a young-gen move does not change the bucket.
        let key_ptr = key as *const ObjectKey as *mut ObjectKey;
        visitor(&mut (*key_ptr).0);
        visitor(value);
    }
    entries.visit_indexes(&mut |slot| visitor(unsafe { &mut *(slot as *mut PyObjectRef) }));
}

/// Visit every GC-reference slot in a dict's strategy-owned storage.
///
/// This is the host-side counterpart of the translated `rerased` trace
/// function. It is used when an immortal/prebuilt owner must descend through
/// an already-old dict during a minor collection; merely visiting the dict
/// object itself does not rescan that old object's storage.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_dict_walk_gc_refs(obj: PyObjectRef, visitor: &mut dyn FnMut(&mut PyObjectRef)) {
    if obj.is_null() {
        return;
    }
    // Grey the dicttable box (`W_DictMultiObject.dstorage`). Walking only
    // the entries interiors leaves a young-nonmoving box without
    // `VISITED_RMY`, and the next trace of `dstorage` reads a swept header.
    // EmptyDictStrategy / EmptyKwargsDictStrategy store `erased(None)`
    // (`get_empty_storage`); skip that null the way `dict_object_custom_trace`
    // does. Visiting it would walk a slot the strategy has no storage for.
    // A strategy stored ahead of its storage leaves the same null.
    let dstorage_slot =
        std::ptr::addr_of_mut!((*(obj as *mut W_DictObject)).dstorage) as *mut PyObjectRef;
    if (*dstorage_slot).is_null() {
        return;
    }
    visitor(unsafe { &mut *dstorage_slot });
    let strategy = unsafe { w_dict_get_strategy(obj) };
    let mut adapter = |slot: *mut PyObjectRef| {
        visitor(unsafe { &mut *slot });
    };
    unsafe { strategy.walk_gc_refs(obj, &mut adapter) };
}

/// Allocate and initialise a heap `W_DictObject`.
///
/// Dispatches the thread-local GC allocation hook (`try_gc_alloc` /
/// `try_gc_alloc_stable`) the tracer cannot model, falling back to
/// `lltype::malloc_typed` (`NewWithVtable`); the JIT residualises the
/// call instead of tracing into it (`@dont_look_inside`,
/// `rlib/jit.py`), the `box_str_constant` / `try_gc_add_root` twin.
///
/// `stable` selects old-gen. Only callers that need a fixed address ask for
/// it: forcing it for every dict strands a compiled frame's ref slot across a
/// minor collection (a non-moving dict changes which loads the trace keeps
/// live, and `jf_frame[43]` is then left holding a pre-move nursery address).
/// Reproducer: `synth/mutate_then_raise_caught` under
/// `MAJIT_GC_NURSERY_POISON=1`.
#[majit_macros::dont_look_inside]
pub fn alloc_dict_object(value: W_DictObject, stable: bool) -> PyObjectRef {
    // `gct_fv_gc_malloc` bracket (`framework.py`), the `w_method_new`
    // twin: `dstorage` is a freshly allocated young storage box and the header
    // malloc below can collect, so pin it across the malloc and re-read the
    // relocated address afterwards.
    let mut value = value;
    let _roots = crate::gc_roots::push_roots();
    let save_point = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(value.dstorage as PyObjectRef);
    let raw = if stable {
        crate::gc_hook::try_gc_alloc_stable_raw(W_DICT_GC_TYPE_ID, W_DICT_OBJECT_SIZE)
    } else {
        // The `malloc_typed` box below answers a missing hook. It cannot
        // answer a GC that owns the heap and refused: the dict's strategy and
        // storage edges would sit outside the object graph, behind a header
        // the collector never walks.
        crate::gc_hook::GcAllocOutcome::from_hook(crate::gc_hook::try_gc_alloc(
            W_DICT_GC_TYPE_ID,
            W_DICT_OBJECT_SIZE,
        ))
        .allocated_or_raise()
        .unwrap_or(std::ptr::null_mut())
    };
    value.dstorage = crate::gc_roots::shadow_stack_get(save_point) as GCREF;
    if !raw.is_null() {
        unsafe {
            std::ptr::write(raw as *mut W_DictObject, value);
        }
        // A `stable` header is old-gen while `dstorage` is young, so the store
        // above is an old->young edge: remember it or the next minor never
        // traces the box and its entries dangle. No-op for a young header.
        crate::gc_hook::try_gc_write_barrier(raw);
        raw as PyObjectRef
    } else if crate::gc_hook::gc_alloc_failed_pending() {
        crate::PY_NULL
    } else {
        crate::lltype::malloc_typed(value) as PyObjectRef
    }
}

// ── W_ModuleDictObject ──────────────────────────────────────────────
//
// `pypy/objspace/std/dictmultiobject.py W_ModuleDictObject`:
//
//     class W_ModuleDictObject(W_DictMultiObject):
//         """ a dict object for a module, that is not expected to
//         change. It stores the strategy as a quasi-immutable
//         field. """
//         __slots__ = ['mstrategy']
//         _immutable_fields_ = ['mstrategy?']
//
//         def __init__(self, space, strategy, storage):
//             W_DictMultiObject.__init__(self, space, storage)
//             self.mstrategy = strategy
//
//         def get_strategy(self):
//             return self.mstrategy
//
//         def set_strategy(self, strategy):
//             self.mstrategy = strategy
//
// Carries an owned `ModuleDictStorage` and a per-allocation
// `ModuleDictStrategy` (PyPy reuses one strategy instance per space;
// pyre allocates one strategy per W_ModuleDictObject for simplicity
// until the `space` shim grows a strategy cache).

/// Static `PyType` tag for `W_ModuleDictObject`.  Distinct from
/// `DICT_TYPE` so `py_type_check` can tell module dicts apart from
/// regular dicts inside the Rust runtime — but PyPy presents both as
/// `space.w_dict` to user code (`dictmultiobject.py
/// allocate_instance(W_ModuleDictObject, space.w_dict)`).  The
/// `TYPEOBJECT_CACHE` registration at
/// `pyre-interpreter/typedef.rs` maps `MODULE_DICT_TYPE` to
/// the same `dict` W_TypeObject as `DICT_TYPE`, so `type(g) is dict`
/// and `isinstance(g, dict)` hold on `W_ModuleDictObject` instances
/// even though they carry a different Rust layout / GC type id.
pub static MODULE_DICT_TYPE: PyType = new_pytype("dict");

#[repr(C)]
#[majit_macros::jit_immutable_fields("mstrategy?")]
pub struct W_ModuleDictObject {
    pub ob_header: PyObject,
    /// `dstorage` from `W_DictMultiObject.__slots__` (`dictmultiobject.py`).
    /// A GC-managed non-moving erased storage box (off-GC storage).
    /// Reassignment is a `setfield_gc`; its concrete type follows the live
    /// strategy exactly as `rerased` storage does upstream.
    pub dstorage: GCREF,
    /// `mstrategy` from `W_ModuleDictObject.__slots__`.
    /// A GC-managed non-moving storage box (off-GC storage).
    /// `dictmultiobject.py W_ModuleDictObject._immutable_fields_ = ['mstrategy?']`.
    pub mstrategy: *mut DictStrategy,
    /// The same state as [`W_DictObject::keys_version`]. Keeping the concrete
    /// layouts prefix-identical lets the ordinary ObjectDictStrategy operate
    /// on a module dict after the literal `mstrategy`/`dstorage` swap.
    pub keys_version: usize,
    /// Hidden `mutate_mstrategy` field `quasiimmut.py get_mutate_field_name`
    /// names and `rclass.py InstanceRepr._setup_repr` adds as
    /// `('mutate_' + name, OBJECTPTR)` for
    /// `dictmultiobject.py W_ModuleDictObject._immutable_fields_ = ['mstrategy?']`.
    /// Last field so the `W_DictObject` prefix (`dstorage` / strategy /
    /// `keys_version`) stays at the same offsets.
    pub mutate_mstrategy: std::sync::atomic::AtomicPtr<crate::quasiimmut::QuasiImmut>,
    pub mutate_mstrategy_lock: std::sync::atomic::AtomicPtr<crate::quasiimmut::QuasiImmutLock>,
}

crate::quasi_immut_words!(W_ModuleDictObject, mutate_mstrategy, mutate_mstrategy_lock);

/// Byte offset of `mutate_mstrategy` within [`W_ModuleDictObject`].
/// `rclass.py InstanceRepr._setup_repr` / `quasiimmut.py get_mutate_field_name`.
pub const MODULE_DICT_OBJECT_MUTATE_MSTRATEGY_OFFSET: usize =
    std::mem::offset_of!(W_ModuleDictObject, mutate_mstrategy);

const _: () = assert!(
    std::mem::offset_of!(W_ModuleDictObject, keys_version)
        == std::mem::offset_of!(W_DictObject, keys_version)
);

/// GC type id assigned to `W_ModuleDictObject`.  Lands at slot 48,
/// the first free id after the foreign-pytype loop in
/// `pyre/pyre-jit/src/eval.rs` registers NONE_TYPE (43),
/// NOTIMPLEMENTED_TYPE (44), ELLIPSIS_TYPE (45), CODE_TYPE (46)
/// and PYTRACEBACK_TYPE (47).
pub const W_MODULE_DICT_GC_TYPE_ID: u32 = 48;
/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for `W_ModuleDictObject`.
pub static W_MODULE_DICT_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::with(W_MODULE_DICT_GC_TYPE_ID);

/// Fixed payload size used by `gct_fv_gc_malloc`.
pub const W_MODULE_DICT_OBJECT_SIZE: usize = std::mem::size_of::<W_ModuleDictObject>();

impl crate::lltype::GcType for W_ModuleDictObject {
    fn type_id() -> u32 {
        W_MODULE_DICT_GC_TYPE_ID
    }
    const SIZE: usize = W_MODULE_DICT_OBJECT_SIZE;
}

/// `pypy/objspace/std/dictmultiobject.py W_ModuleDictObject(W_DictMultiObject)`
/// inheritance — `get_strategy`/`set_strategy` overrides read/write
/// the `mstrategy` slot (a per-allocation `ModuleDictStrategy`).
/// `W_ModuleDictObject.get_strategy` returns the live strategy instance.
/// dispatches. Callers must not keep the returned reference across a
/// later collection.
impl W_DictMultiObject for W_ModuleDictObject {
    #[inline]
    fn get_strategy(&self) -> &crate::dictmultiobject::DictStrategy {
        unsafe { &*self.mstrategy }
    }

    /// `dictmultiobject.py W_ModuleDictObject.set_strategy` — the slot write.
    /// `rclass.py InstanceRepr.hook_setfield` emits `jit_force_quasi_immutable`
    /// before the store to `mstrategy?`. Native invalidation is
    /// `quasi_immut_store!`. `celldict.py switch_to_object_strategy`
    /// composes it with the matching `dstorage` swap.
    #[inline]
    fn set_strategy(&mut self, strategy: &'static DictStrategy) {
        crate::quasi_immut_store!(self.mutate_mstrategy() =>
            self.mstrategy = strategy as *const DictStrategy as *mut DictStrategy;
        );
    }
}

impl W_ModuleDictObject {
    #[inline]
    pub fn mutate_mstrategy(&self) -> crate::quasiimmut::QuasiImmutField<'_> {
        crate::quasiimmut::QuasiImmutField::new(&self.mutate_mstrategy, &self.mutate_mstrategy_lock)
    }

    /// `rclass.py InstanceRepr.hook_setfield` `jit_force_quasi_immutable(vinst, 'mutate_' + name)`.
    #[majit_macros::jit_llop("jit_force_quasi_immutable")]
    #[inline(never)]
    pub fn jit_force_quasi_immutable(&self, mutatefieldname: &'static str) {
        match mutatefieldname {
            "mutate_mstrategy" => {
                if !self.mutate_mstrategy().is_installed() {
                    return;
                }
                unsafe { crate::quasiimmut::sweep_quasi_immut_field(&self.mutate_mstrategy) };
            }
            _ => panic!("unknown mutate field name {mutatefieldname:?}"),
        }
    }
}

/// Allocate a fresh `W_ModuleDictObject` whose storage is empty and whose
/// strategy carries a fresh `VersionTag`. Header, strategy and strategy-ref
/// are `malloc_fixedsize` (`gct_fv_gc_malloc`); the storage is `ll_newdict`.
/// The header can move, so callers that cache the returned address in a Rust
/// local must pin and reload it (`push_roots` / `pin_roots` / `shadow_stack_get`).
/// Mirrors `dictmultiobject.py allocate_and_init_instance(module=True)`
/// path:
///
/// ```python
/// if module:
///     strategy = ModuleDictStrategy(space)
///     storage = strategy.get_empty_storage()
///     w_obj = space.allocate_instance(W_ModuleDictObject, space.w_dict)
///     W_ModuleDictObject.__init__(w_obj, space, strategy, storage)
///     return w_obj
/// ```
///
/// The translator looks inside this body the way RPython traces
/// `celldict.py ModuleDictStrategy.__init__` and the
/// `W_ModuleDictObject` allocation. Its strategy is a concrete
/// `rclass.OBJECT` instance whose base contains `OBJECT.typeptr`.
/// The nursery strategy is rooted and reloaded across storage allocation.
pub fn w_module_dict_new() -> PyObjectRef {
    let roots = crate::gc_roots::push_roots();
    let strategy = crate::gc_storage::gc_alloc_nursery_storage_box(
        crate::celldict::ModuleDictStrategy::new(),
        crate::celldict::module_dict_strategy_gc_type_id(),
    );
    let strategy_slot = roots.publish(&[strategy as PyObjectRef]);
    let strategy = roots.get(strategy_slot) as *mut crate::celldict::ModuleDictStrategy;
    // `dictmultiobject.py` `W_DictMultiObject.allocate_and_init_instance`:
    // `storage = strategy.get_empty_storage()`.
    let storage = unsafe { DictStrategyMethods::get_empty_storage(&*strategy) };
    let storage_slot = roots.publish(&[storage as PyObjectRef]);
    crate::lltype::malloc_typed_managed(W_ModuleDictObject {
        ob_header: PyObject {
            // `dictmultiobject.py:67 space.allocate_instance(...,
            // space.w_dict)` — module dicts present as `dict` to
            // user code (registered via TYPEOBJECT_CACHE on the
            // interpreter side); the Rust static tag distinguishes
            // the layout internally.
            ob_type: &MODULE_DICT_TYPE as *const PyType,
            w_class: get_instantiate(&MODULE_DICT_TYPE),
        },
        dstorage: roots.get(storage_slot) as GCREF,
        mstrategy: roots.get(strategy_slot) as *mut DictStrategy,
        keys_version: 0,
        mutate_mstrategy: crate::quasiimmut::NULL_MUTATE_WORD,
        mutate_mstrategy_lock: crate::quasiimmut::NULL_MUTATE_LOCK,
    }) as PyObjectRef
}

// PyPy runs each dict operation under the GIL; the stripes only restore that
// boundary in a process without the GIL; they are reset in a fork child.
static DICT_LOCKS: crate::objlock::LockFamily = crate::objlock::LockFamily::new();

pub type DictGuard = crate::objlock::ObjectLockGuard;

/// PyPy runs every dict operation under the GIL and has no per-dict lock
/// (`pypy/objspace/std/dictmultiobject.py`). The quasi-immutable `gil_disabled`
/// ([`crate::gil_ready`]) stays 0 in a process that has the GIL, and until
/// `setup_threads` in one that has not, so the guard holds the zero word and
/// its release does nothing: a traced body records no lock call. Publication
/// fails the guard on the folded zero; the retrace calls
/// [`w_dict_lock_acquire`], whose stripe restores the indivisible operation
/// boundary the GIL supplies. Same shape as `listobject::w_list_lock`.
pub unsafe fn w_dict_lock(obj: PyObjectRef) -> DictGuard {
    let disabled = crate::gil_ready::gil_disabled_word();
    let lock = if disabled != 0 {
        w_dict_lock_acquire(obj)
    } else {
        0
    };
    crate::objlock::ObjectLockGuard::from_word(lock)
}

/// [`w_dict_lock`] for the residual-call ABI: the guard's lock word.
/// Arguments and the result are descr words (`'r'`/`'i'` → i64;
/// `descr.py` `CallDescr.create_call_stub`, `callbuilder.py` `emit_raw_call`).
/// Conversion matches `helper_arg_from_i64` / `helper_return_to_i64` on the
/// macro trampoline (`emit_helper_fnaddr_registration`). The jitcode's drop
/// of the guard releases it through [`w_dict_lock_release`].
pub extern "C" fn w_dict_lock_jit_abi(obj: i64) -> i64 {
    let obj = obj as usize as PyObjectRef;
    unsafe { w_dict_lock(obj) }.into_word() as i64
}

// The traced call names `w_dict_lock`. Publish the word-returning entry under
// that path; `DictGuard` itself is not a residual result word.
#[cfg(not(target_arch = "wasm32"))]
#[majit_ir::linkme::distributed_slice(majit_ir::helper_fnaddr::HELPER_FNADDRS)]
#[linkme(crate = majit_ir::linkme)]
#[allow(non_upper_case_globals)]
static W_DICT_LOCK_JIT_ABI: majit_ir::helper_fnaddr::HelperFnAddr =
    majit_ir::helper_fnaddr::HelperFnAddr::new(
        "pyre_object::dictmultiobject::w_dict_lock",
        w_dict_lock_jit_abi as *const (),
        1,
        "w>w",
    );

#[cfg(target_arch = "wasm32")]
#[ctor::ctor(unsafe)]
fn register_w_dict_lock_jit_abi() {
    majit_ir::helper_fnaddr::register(
        "pyre_object::dictmultiobject::w_dict_lock",
        w_dict_lock_jit_abi as *const (),
        1,
        "w>w",
    );
}

/// Acquire one recursion level and return its opaque owner.
///
/// # Safety
/// `obj` must be a live dict. The caller must release the returned handle
/// exactly once on the acquiring thread.
#[majit_macros::dont_look_inside]
pub unsafe fn w_dict_lock_acquire(obj: PyObjectRef) -> usize {
    DICT_LOCKS.acquire(obj as usize)
}

/// Discharge one acquisition of a handle from [`w_dict_lock_acquire`].
///
/// # Safety
/// `lock` must be an unreleased handle from [`w_dict_lock_acquire`] on this thread.
#[majit_macros::dont_look_inside_cannot_raise]
pub unsafe fn w_dict_lock_release(lock: usize) {
    unsafe { crate::objlock::object_lock_release(lock) };
}

/// The guard opens the root scope only; the lock is [`w_dict_lock`], which
/// `lock_dict_refs!` takes after the guard. Hashing or equality may collect,
/// so callers still publish and reload every live `PyObjectRef` across the
/// operation.
pub struct DictOperationGuard {
    /// The opened bracket. `RootScope` is the save_point word
    /// (`#[repr(transparent)]`); Drop rewinds the shadow stack.
    roots: crate::gc_roots::RootScope,
    root_base: usize,
}

impl DictOperationGuard {
    /// Slice form for native callers. `&[PyObjectRef]` is two words, so
    /// the residual ABI cannot describe it; translated sites use the
    /// fixed-arity constructors below.
    ///
    /// # Safety
    /// The caller must uphold every validity, runtime-type, aliasing, and lifetime
    /// invariant required by the object and pointer arguments for the entire call.
    #[majit_macros::dont_look_inside]
    pub unsafe fn new(obj: PyObjectRef, refs: &[PyObjectRef]) -> Self {
        match refs {
            [] => unsafe { Self::new0(obj) },
            [a] => unsafe { Self::new1(obj, *a) },
            [a, b] => unsafe { Self::new2(obj, *a, *b) },
            [a, b, c] => unsafe { Self::new3(obj, *a, *b, *c) },
            _ => {
                let roots = crate::gc_roots::push_roots();
                let stack_slot = crate::gc_roots::shadow_stack_cell();
                let root_base = crate::gc_roots::publish_one_at(stack_slot, obj);
                for &r in refs {
                    let _ = crate::gc_roots::publish_one_at(stack_slot, r);
                }
                crate::gc_roots::normalize_at(stack_slot, root_base, 1 + refs.len());
                Self { roots, root_base }
            }
        }
    }

    /// # Safety
    /// Same contract as [`Self::new`].
    pub unsafe fn new0(obj: PyObjectRef) -> Self {
        let roots = crate::gc_roots::push_roots();
        let stack_slot = crate::gc_roots::shadow_stack_cell();
        let root_base = crate::gc_roots::publish_one_at(stack_slot, obj);
        crate::gc_roots::normalize_at(stack_slot, root_base, 1);
        Self { roots, root_base }
    }

    /// # Safety
    /// Same contract as [`Self::new`].
    pub unsafe fn new1(obj: PyObjectRef, a: PyObjectRef) -> Self {
        let roots = crate::gc_roots::push_roots();
        let stack_slot = crate::gc_roots::shadow_stack_cell();
        let root_base = crate::gc_roots::publish_one_at(stack_slot, obj);
        let _ = crate::gc_roots::publish_one_at(stack_slot, a);
        crate::gc_roots::normalize_at(stack_slot, root_base, 2);
        Self { roots, root_base }
    }

    /// # Safety
    /// Same contract as [`Self::new`].
    pub unsafe fn new2(obj: PyObjectRef, a: PyObjectRef, b: PyObjectRef) -> Self {
        let roots = crate::gc_roots::push_roots();
        let stack_slot = crate::gc_roots::shadow_stack_cell();
        let root_base = crate::gc_roots::publish_one_at(stack_slot, obj);
        let _ = crate::gc_roots::publish_one_at(stack_slot, a);
        let _ = crate::gc_roots::publish_one_at(stack_slot, b);
        crate::gc_roots::normalize_at(stack_slot, root_base, 3);
        Self { roots, root_base }
    }

    /// # Safety
    /// Same contract as [`Self::new`].
    pub unsafe fn new3(obj: PyObjectRef, a: PyObjectRef, b: PyObjectRef, c: PyObjectRef) -> Self {
        let roots = crate::gc_roots::push_roots();
        let stack_slot = crate::gc_roots::shadow_stack_cell();
        let root_base = crate::gc_roots::publish_one_at(stack_slot, obj);
        let _ = crate::gc_roots::publish_one_at(stack_slot, a);
        let _ = crate::gc_roots::publish_one_at(stack_slot, b);
        let _ = crate::gc_roots::publish_one_at(stack_slot, c);
        crate::gc_roots::normalize_at(stack_slot, root_base, 4);
        Self { roots, root_base }
    }

    /// Re-read a rooted operand.
    ///
    /// The collector rewrites this scope's slots in place, so calling this
    /// again after a step that can collect is what keeps a raw local naming
    /// the dictionary's current address — a `W_DictObject` header comes from
    /// the movable `try_gc_alloc` hook.  Two steps in this file collect: a
    /// strategy promotion, which re-stores every key through a fresh box, and
    /// `object_key_for_checked`, which runs the key's own `__hash__`.
    #[inline]
    pub fn root(&self, index: usize) -> PyObjectRef {
        self.roots.get(self.root_base + index)
    }
}

macro_rules! lock_dict_refs {
    ($guard:ident, $obj:ident) => {
        let $guard = unsafe { $crate::dictmultiobject::DictOperationGuard::new0($obj) };
        let _dict_lock = unsafe { $crate::dictmultiobject::w_dict_lock($guard.root(0)) };
        let $obj = $guard.root(0);
    };
    ($guard:ident, $obj:ident, $one:ident) => {
        let $guard = unsafe { $crate::dictmultiobject::DictOperationGuard::new1($obj, $one) };
        let _dict_lock = unsafe { $crate::dictmultiobject::w_dict_lock($guard.root(0)) };
        let $obj = $guard.root(0);
        let $one = $guard.root(1);
    };
    ($guard:ident, mut $obj:ident, mut $one:ident, mut $two:ident) => {
        let $guard = unsafe { $crate::dictmultiobject::DictOperationGuard::new2($obj, $one, $two) };
        let _dict_lock = unsafe { $crate::dictmultiobject::w_dict_lock($guard.root(0)) };
        let mut $obj = $guard.root(0);
        let mut $one = $guard.root(1);
        let mut $two = $guard.root(2);
    };
    // `$two` is rooted but not rebound: the body first reads it after a step
    // that collects, off `root(2)`.
    ($guard:ident, $obj:ident, $one:ident; $two:ident) => {
        let $guard = unsafe { $crate::dictmultiobject::DictOperationGuard::new2($obj, $one, $two) };
        let _dict_lock = unsafe { $crate::dictmultiobject::w_dict_lock($guard.root(0)) };
        let $obj = $guard.root(0);
        let $one = $guard.root(1);
    };
    ($guard:ident, $obj:ident, $one:ident, $two:ident) => {
        let $guard = unsafe { $crate::dictmultiobject::DictOperationGuard::new2($obj, $one, $two) };
        let _dict_lock = unsafe { $crate::dictmultiobject::w_dict_lock($guard.root(0)) };
        let $obj = $guard.root(0);
        let $one = $guard.root(1);
        let $two = $guard.root(2);
    };
    ($guard:ident, $obj:ident, $one:ident, $two:ident, $three:ident) => {
        let $guard =
            unsafe { $crate::dictmultiobject::DictOperationGuard::new3($obj, $one, $two, $three) };
        let _dict_lock = unsafe { $crate::dictmultiobject::w_dict_lock($guard.root(0)) };
        let $obj = $guard.root(0);
        let $one = $guard.root(1);
        let $two = $guard.root(2);
        let $three = $guard.root(3);
    };
}
pub(crate) use lock_dict_refs;

/// For an operation that readers run without the lock.
macro_rules! root_dict_refs {
    ($guard:ident, $obj:ident) => {
        let $guard = unsafe { $crate::dictmultiobject::DictOperationGuard::new0($obj) };
        let $obj = $guard.root(0);
    };
}

/// Stripes are recreated in a fork child because a vanished thread may have held one.
pub fn module_dict_locks_after_fork_child() {
    DICT_LOCKS.after_fork_child();
}

/// Predicate: dict is in ObjectDictStrategy mode (post-switch).  When
/// true, `dstorage` contains ObjectDictStorage. Mirrors
/// `W_DictMultiObject.get_strategy()` returning
/// `ObjectDictStrategy` vs `ModuleDictStrategy` (`dictmultiobject.py`).
///
/// # Safety
/// `obj` must point to a valid `W_ModuleDictObject`.
#[inline]
pub unsafe fn w_module_dict_is_object_strategy(obj: PyObjectRef) -> bool {
    let strategy = (*(obj as *const W_ModuleDictObject)).mstrategy;
    strategy_is(&*strategy, &object_dict_class::VTABLE)
}

/// Read-only view of ObjectDictStrategy's erased storage; returns `None`
/// when the dict is still in ModuleDictStrategy mode.
///
/// # Safety
/// `obj` must point to a valid `W_ModuleDictObject`.
#[inline]
pub unsafe fn w_module_dict_object_storage<'a>(obj: PyObjectRef) -> Option<&'a ObjectDictStorage> {
    let raw = &*(obj as *const W_ModuleDictObject);
    if !w_module_dict_is_object_strategy(obj) {
        None
    } else {
        Some(&*(raw.dstorage as *const ObjectDictStorage))
    }
}

/// Mutable view of ObjectDictStrategy's erased storage; requires the
/// dict to already be in object-strategy mode.
///
/// # Safety
/// `obj` must point to a valid `W_ModuleDictObject` for which
/// `w_module_dict_is_object_strategy(obj)` holds.
#[inline]
pub unsafe fn w_module_dict_object_storage_mut<'a>(obj: PyObjectRef) -> &'a mut ObjectDictStorage {
    let raw = &mut *(obj as *mut W_ModuleDictObject);
    debug_assert!(w_module_dict_is_object_strategy(obj));
    &mut *(raw.dstorage as *mut ObjectDictStorage)
}

/// Mutable view of ObjectDictStrategy's erased storage when present;
/// returns `None` while the dict is still in ModuleDictStrategy mode.
/// Use this variant when the caller does not control the strategy
/// state at the call site (e.g. trait-dispatch entry points that
/// service both pre- and post-switch dicts).
///
/// # Safety
/// `obj` must point to a valid `W_ModuleDictObject`.
#[inline]
pub unsafe fn w_module_dict_object_storage_mut_opt<'a>(
    obj: PyObjectRef,
) -> Option<&'a mut ObjectDictStorage> {
    let raw = &mut *(obj as *mut W_ModuleDictObject);
    if !w_module_dict_is_object_strategy(obj) {
        None
    } else {
        Some(&mut *(raw.dstorage as *mut ObjectDictStorage))
    }
}

/// Concrete strategy payload for `ModuleDictStrategy.unerase`.  The erased
/// strategy instance is the live `mstrategy`; its GC type carries the
/// per-module state (version and global caches) while that strategy is active.
#[inline]
pub unsafe fn w_module_dict_module_strategy_mut<'a>(
    obj: PyObjectRef,
) -> &'a mut crate::celldict::ModuleDictStrategy {
    let holder = &mut *(*(obj as *mut W_ModuleDictObject)).mstrategy;
    debug_assert_eq!(holder.strategy_kind(), StrategyKind::Module);
    &mut *(holder as *mut DictStrategy as *mut crate::celldict::ModuleDictStrategy)
}

/// Concrete storage behind `ModuleDictStrategy.unerase(w_dict.dstorage)`.
#[inline]
pub unsafe fn w_module_dict_module_storage_mut<'a>(
    obj: PyObjectRef,
) -> &'a mut crate::celldict::ModuleDictStorage {
    debug_assert!(!w_module_dict_is_object_strategy(obj));
    &mut *((*(obj as *mut W_ModuleDictObject)).dstorage as *mut crate::celldict::ModuleDictStorage)
}

#[inline]
pub unsafe fn w_module_dict_module_storage<'a>(
    obj: PyObjectRef,
) -> &'a crate::celldict::ModuleDictStorage {
    debug_assert!(!w_module_dict_is_object_strategy(obj));
    &*((*(obj as *const W_ModuleDictObject)).dstorage as *const crate::celldict::ModuleDictStorage)
}

/// `pypy/objspace/std/celldict.py switch_to_object_strategy`:
///
/// ```python
/// def switch_to_object_strategy(self, w_dict):
///     space = self.space
///     d = self.unerase(w_dict.dstorage)
///     strategy = space.fromcache(ObjectDictStrategy)
///     d_new = strategy.unerase(strategy.get_empty_storage())
///     for key, cell in d.iteritems():
///         d_new[_wrapkey(space, key)] = unwrap_cell(self.space, cell)
///     if self.caches is not None:
///         for cache in self.caches.itervalues():
///             cache.cell = None
///             cache.valid = False
///         self.caches = None
///     w_dict.set_strategy(strategy)
///     w_dict.dstorage = strategy.erase(d_new)
/// ```
///
/// Copies all str entries from the old erased ModuleDictStorage into fresh
/// ObjectDictStorage, preserving insertion order, invalidates the displaced
/// module caches, then replaces both `mstrategy` and `dstorage`. This is the
/// literal shape of `celldict.py ModuleDictStrategy.switch_to_object_strategy`.
///
/// No-op when already in object-strategy mode.
///
/// Residualised for the reason [`w_dict_switch_int_to_object_strategy`] is —
/// the promotion is `IndexMap` construction and refill end to end, so there is
/// no modellable point inside it to put the boundary at.
///
/// # Safety
/// `obj` must point to a valid `W_ModuleDictObject`.
#[majit_macros::dont_look_inside]
pub unsafe fn w_module_dict_switch_to_object_strategy(obj: PyObjectRef) {
    lock_dict_refs!(_module_guard, obj);
    if w_module_dict_is_object_strategy(obj) {
        return;
    }
    // The promotion mints young key objects into the fresh object storage
    // (prebuilt-family storage; see `w_module_dict_setitem_str_internal`).
    crate::gc_roots::mark_prebuilt_roots_dirty();
    let roots = crate::gc_roots::push_roots();
    let dict_slot = roots.base();
    let obj = roots.pin_root(obj);
    // Snapshot stored blocks and raw cells before `_wrapkey` (a collecting
    // nursery birth). The module-dict header and strategy box are
    // `malloc_fixedsize` and can move. Cells stay wrapped here so
    // `unwrap_cell` (which may allocate) runs in the destination copy
    // loop, after the strategy pointer is no longer live.
    let mut key_blocks = Vec::new();
    let mut values = Vec::new();
    {
        let raw = &mut *(obj as *mut W_ModuleDictObject);
        let holder = &mut *raw.mstrategy;
        debug_assert_eq!(holder.strategy_kind(), StrategyKind::Module);
        let storage = &*(raw.dstorage as *mut crate::celldict::ModuleDictStorage);
        for (k, v) in storage.iter() {
            key_blocks.push(k.0 as PyObjectRef);
            values.push(*v);
        }
    }
    let values_base = roots.publish(&values);
    let blocks_base = roots.publish(&key_blocks);
    roots.normalize(values_base, values.len() + key_blocks.len());
    // `celldict.py switch_to_object_strategy`: `get_empty_storage`, then
    // the `_wrapkey` / `unwrap_cell` copy into `d_new`. Box the empty
    // `RDict` so `_ll_malloc_entries` stores the array into a
    // collector-owned dict rather than a stack local. Pin the box
    // across `_wrapkey` (a collecting wrap of the stored block).
    let storage_slot = roots.pin_roots(&[crate::gc_storage::gc_alloc_young_storage_box(
        object_dict_storage_new(),
        object_dict_storage_gc_type_id(),
    ) as PyObjectRef]);
    let mut hashes = Vec::with_capacity(key_blocks.len());
    let mut keys_base = 0usize;
    for i in 0..key_blocks.len() {
        let key_obj = crate::celldict::_wrapkey(roots.get(blocks_base + i) as *mut Utf8Str);
        let dest = roots.get(storage_slot) as *const ObjectDictStorage;
        let (object_key, hash) = object_key_for(dest, key_obj);
        hashes.push(hash);
        let slot = roots.pin_roots(&[object_key.0]);
        if i == 0 {
            keys_base = slot;
        }
    }
    // Young-nonmoving: `insert_with_hash` re-derives `self` across a
    // collecting grow (`ll_dict_grow`).
    for (i, &hash) in hashes.iter().enumerate() {
        let value = crate::celldict::unwrap_cell(roots.get(values_base + i));
        let new_map = &mut *(roots.get(storage_slot) as *mut ObjectDictStorage);
        new_map.insert_with_hash(hash as u64, ObjectKey(roots.get(keys_base + i)), value);
    }
    // `celldict.py`: every live GlobalCache becomes invalid
    // because the strategy is being swapped out; the JIT must
    // recompile any trace keyed on the prior version. Reload the
    // strategy from the pinned dict: `_wrapkey` / `object_key_for` /
    // `unwrap_cell` may have moved the box.
    let strategy = w_module_dict_module_strategy_mut(roots.get(dict_slot));
    strategy.invalidate_caches();
    strategy.mutated();
    install_module_dict_storage(
        roots.get(dict_slot),
        roots.get(storage_slot) as GCREF,
        object_dict_strategy_ref(),
    );
}

/// `dictmultiobject.py _never_equal_to_string`:
///
/// ```python
/// def _never_equal_to_string(space, w_lookup_type):
///     return (space.is_w(w_lookup_type, space.w_NoneType) or
///             space.is_w(w_lookup_type, space.w_int) or
///             space.is_w(w_lookup_type, space.w_bool) or
///             space.is_w(w_lookup_type, space.w_float))
/// ```
///
/// True when `key`'s type guarantees the key can never `==` any Python
/// string, so a still-ModuleDictStrategy dict can skip the strategy
/// switch and report absence directly.  For all other non-str types
/// (e.g. user-defined classes with custom `__eq__`/`__hash__`), the
/// caller must `switch_to_object_strategy` and re-dispatch the lookup
/// on the unified ObjectDictStrategy storage.
///
/// # Safety
/// `key` must be a valid PyObjectRef.
#[inline]
pub unsafe fn _never_equal_to_string(key: PyObjectRef) -> bool {
    crate::is_none(key)
        || (crate::is_int(key) && crate::is_exact_type(key, &crate::INT_TYPE))
        || (crate::is_long(key) && crate::is_exact_type(key, &crate::LONG_TYPE))
        || crate::is_bool(key)
        || (crate::is_float(key) && crate::is_exact_type(key, &crate::FLOAT_TYPE))
}

/// `is W_ModuleDictObject` predicate.  Disambiguates `W_ModuleDictObject`
/// from `W_DictObject` even though both surface as Python's `dict`.
///
/// # Safety
/// `obj` must be a valid, non-null pointer to a `PyObject`.
#[inline]
pub unsafe fn is_module_dict(obj: PyObjectRef) -> bool {
    py_type_check(obj, &MODULE_DICT_TYPE)
}

/// `dictmultiobject.py W_DictObject.get_strategy` / `:339
/// W_ModuleDictObject.get_strategy` — read the owning strategy.
///
/// # Safety
/// `obj` must point to a valid `W_ModuleDictObject`.
#[inline]
pub unsafe fn w_module_dict_get_strategy(
    obj: PyObjectRef,
) -> *mut crate::celldict::ModuleDictStrategy {
    let strategy = (*(obj as *const W_ModuleDictObject)).mstrategy;
    if strategy.is_null() || strategy_is(&*strategy, &object_dict_class::VTABLE) {
        return std::ptr::null_mut();
    }
    strategy as *mut crate::celldict::ModuleDictStrategy
}

/// [`w_module_dict_get_strategy`] for a caller that has not yet proven the
/// layout — null for anything that is not a `W_ModuleDictObject`.
///
/// `mstrategy` sits at the same offset as `W_DictObject`'s `dstrategy`. An
/// unchecked read on a plain dict returns that dict's `DictStrategy`
/// pointer, which is never null, so a caller testing `.is_null()` to mean
/// "not a module dict" would then treat a regular dict as a module dict.
///
/// # Safety
/// `obj` must be null or a valid `PyObjectRef`.
#[inline]
pub unsafe fn w_module_dict_strategy_or_null(
    obj: PyObjectRef,
) -> *mut crate::celldict::ModuleDictStrategy {
    if obj.is_null() || !is_module_dict(obj) {
        return std::ptr::null_mut();
    }
    w_module_dict_get_strategy(obj)
}

/// `interp_magic.py strategy` — concrete dict strategy class name.
///
/// `W_DictMultiObject.get_strategy` exposes the current concrete instance.
/// `ModuleDictStrategy.switch_to_object_strategy` replaces mstrategy
/// with the cached ObjectDictStrategy instance while switching storage.
/// Reading that live class reports the same transition through the
/// interpreter's `strategy_kind` interface.
///
/// # Safety
/// `obj` must point to a live `W_DictObject` or `W_ModuleDictObject`.
pub unsafe fn w_dict_strategy_name(obj: PyObjectRef) -> &'static str {
    if is_module_dict(obj) {
        return if w_module_dict_is_object_strategy(obj) {
            "ObjectDictStrategy"
        } else {
            "ModuleDictStrategy"
        };
    }
    match w_dict_get_strategy(obj).strategy_kind() {
        StrategyKind::Empty => "EmptyDictStrategy",
        StrategyKind::EmptyKwargs => "EmptyKwargsDictStrategy",
        StrategyKind::Object => "ObjectDictStrategy",
        StrategyKind::Bytes => "BytesDictStrategy",
        StrategyKind::Unicode => "UnicodeDictStrategy",
        StrategyKind::Int => "IntDictStrategy",
        StrategyKind::Identity => "IdentityDictStrategy",
        StrategyKind::Kwargs => "KwargsDictStrategy",
        StrategyKind::Module => "ModuleDictStrategy",
        StrategyKind::Map => "MapDictStrategy",
        StrategyKind::Class => "ClassDictStrategy",
    }
}

/// `getitem` for an exact `str` key, taken only where the probe cannot reach
/// Python, and `default` when the key is absent.
///
/// `UnicodeDictStrategy` stores `str` keys only, and an exact `str` is its
/// correct type, so every comparison the probe can make is builtin.  Every
/// other strategy is refused: `ObjectDictStrategy` holds keys of any type and
/// can reach a stored key's `__eq__`, and `MapDictStrategy` can materialise
/// object storage before it looks anything up.
///
/// The strategy is read here rather than by the caller because the two have to
/// be one operation.  A separate check is a time-of-check window — a
/// concurrent store can devolve the dict in between, and an unchecked probe
/// then reports a raising `__eq__` as a miss.  `None` says the dict was not on
/// that strategy, and the caller owes the checked lookup.
///
/// # Safety
/// `obj` must point to a live dict and `key` to a live exact `str`.
pub unsafe fn w_dict_lookup_str_keyed(
    obj: PyObjectRef,
    key: PyObjectRef,
    default: PyObjectRef,
) -> Option<PyObjectRef> {
    if is_module_dict(obj) {
        return None;
    }
    lock_dict_refs!(_dict_guard, obj, key, default);
    let dstrategy = (*(obj as *const W_DictObject)).dstrategy;
    if !strategy_is(dstrategy, &unicode_dict_class::VTABLE) {
        return None;
    }
    Some(w_dict_lookup_unicode_strategy(obj, key).unwrap_or(default))
}

/// Key-set state a dict iterator captures beside the length.
///
/// `dictiter_iternextkey_lock_held` raises "dictionary keys changed during
/// iteration" when a key it already produced was deleted and another added:
/// the new entry lies past `di_pos`. `_ll_dict_del` (`rordereddict.py`)
/// instead gives the slots at the end of `entries` back, so the new entry can
/// land behind the cursor, where the walk cannot see it. This stamp records
/// that a delete happened.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_dict_keys_version(obj: PyObjectRef) -> usize {
    if is_module_dict(obj) {
        return (*(obj as *const W_ModuleDictObject)).keys_version;
    }
    (*(obj as *const W_DictObject)).keys_version
}

/// Advance the live-iterator key state after a keyed delete or a reorder.
///
/// An insert, a `popitem` and a `clear` do not advance it. An iterator compares
/// the length first, and an insert alone changes that. `popitem` and `clear`
/// lower `dk_nentries` too, so a key added afterwards is found by the walk.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_dict_bump_keys_version(obj: PyObjectRef) {
    if is_module_dict(obj) {
        let dict = &mut *(obj as *mut W_ModuleDictObject);
        dict.keys_version = dict.keys_version.wrapping_add(1);
    } else {
        let dict = &mut *(obj as *mut W_DictObject);
        dict.keys_version = dict.keys_version.wrapping_add(1);
    }
}

/// `dictmultiobject.py W_DictMultiObject.setitem_str`
/// dispatched through ModuleDictStrategy (`celldict.py`):
///
/// ```python
/// def setitem_str(self, key, w_value):
///     self.get_strategy().setitem_str(self, key, w_value)
/// ```
///
/// # Safety
/// `obj` must point to a valid `W_ModuleDictObject`.
pub unsafe fn w_module_dict_setitem_str(obj: PyObjectRef, key: &str, w_value: PyObjectRef) {
    w_module_dict_setitem_wtf8(obj, rustpython_wtf8::Wtf8::new(key), w_value);
}

/// [`w_module_dict_setitem_str`] for an unwrapped WTF-8 name
/// (`DictStrategy.setitem_str` / `celldict.py setitem_str`).
///
/// # Safety
/// Same as [`w_module_dict_setitem_str`].
pub unsafe fn w_module_dict_setitem_wtf8(
    obj: PyObjectRef,
    key: &rustpython_wtf8::Wtf8,
    w_value: PyObjectRef,
) {
    w_module_dict_setitem_str_internal(obj, key, w_value);
}

/// Compatibility spelling retained until the remaining callers are collapsed.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_module_dict_setitem_str_no_proxy(
    obj: PyObjectRef,
    key: &str,
    w_value: PyObjectRef,
) {
    w_module_dict_setitem_wtf8(obj, rustpython_wtf8::Wtf8::new(key), w_value);
}

unsafe fn w_module_dict_setitem_str_internal(
    obj: PyObjectRef,
    key: &rustpython_wtf8::Wtf8,
    w_value: PyObjectRef,
) {
    // `ModuleDictStrategy.setitem_str` is a cell lookup plus `write_cell`.
    // `write_cell` / `VersionTag()` are no-collect nursery births
    // (`malloc_typed_managed`). Dicttable reindex can collect
    // (`alloc_typed_items_block`); `_setitem_str_cell_known` pins the
    // value across that reindex, after `mutated()`. The object-strategy arm still wraps a new
    // key or runs a str subclass `__eq__`/`__hash__`.
    if w_module_dict_is_object_strategy(obj) {
        lock_dict_refs!(_module_guard, obj, w_value);
        // Module-dict storage is Box-immortal, reached only by the
        // prebuilt-family root walk; record the store (gc_roots.rs
        // prebuilt-root write tracking).
        crate::gc_roots::mark_prebuilt_roots_dirty();
        // Post-switch: ObjectDictStrategy storage = r_dict(space.eq_w,
        // space.hash_w) per `dictmultiobject.py`; pyre's
        // `dict_keys_equal` enforces the same bucket invariant
        // (Item 1.2).  An overwrite reuses the stored key and updates the
        // value in place; only a genuinely new key wraps a W_UnicodeObject
        // (`setitem_str` keeps `newtext(key)` for the inserted key only —
        // `dictmultiobject.py`).  A new-key wrap dispatches through
        // `dict_keys_equal` so str subclasses honour their `__eq__`/`__hash__`.
        // The receiver and its storage are non-moving, but a movable `w_value`
        // is only a by-value copy of the guard's slot, and both the probe (a
        // str-subclass `__eq__`) and the miss arm's key wrap collect before the
        // store — so hold the value in a slot of its own and read it back at
        // whichever arm writes it.
        let roots = crate::gc_roots::push_roots();
        let base = crate::gc_roots::pin_roots(&[obj, w_value]);
        let obj_slot = base;
        let value_slot = base + 1;
        let key_str = crate::unicodeobject::prebuilt_str_storage_bytes(key.as_bytes());
        crate::dict_eq_hook::begin_callback_free_probe();
        let idx = dict_entries_index_of_str_or_absent(
            w_module_dict_object_storage_mut(roots.get(obj_slot)),
            key_str,
        );
        let probe_broken = crate::dict_eq_hook::end_callback_free_probe();
        // A str subclass `__eq__` raised in the probe: nothing is stored
        // (`rordereddict.py ll_dict_lookup` raises out of `ll_dict_setitem`).
        if take_dict_key_error() {
            return;
        }
        if !probe_broken {
            if idx < 0 {
                let w_key = wrap_str_storage(key_str);
                let entries = w_module_dict_object_storage_mut(roots.get(obj_slot));
                dict_entries_insert_object(entries, w_key, roots.get(value_slot));
            } else {
                let entries = w_module_dict_object_storage_mut(roots.get(obj_slot));
                dict_entries_setitem_lookup_done(entries, key, roots.get(value_slot), idx as usize);
            }
            dict_write_barrier(roots.get(obj_slot));
            return;
        }
        let w_key = wrap_str_storage(key_str);
        let key_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(w_key);
        let table = object_dict_table(roots.get(obj_slot));
        let (_, hash) = object_key_for(table, crate::gc_roots::shadow_stack_get(key_slot));
        let index = scan_dict_key_reentrant(
            roots.get(obj_slot),
            hash,
            crate::gc_roots::shadow_stack_get(key_slot),
        );
        if take_dict_key_error() {
            dict_write_barrier(roots.get(obj_slot));
            return;
        }
        if index >= 0 {
            let entries = w_module_dict_object_storage_mut(roots.get(obj_slot));
            dict_entries_setitem_lookup_done(entries, key, roots.get(value_slot), index as usize);
        } else {
            let entries = w_module_dict_object_storage_mut(roots.get(obj_slot));
            // The scan above ran every user `__eq__`; the store's own lookup
            // claims an index slot and must not run one.
            crate::dict_eq_hook::begin_callback_free_probe();
            dict_entries_insert_hashed(
                entries,
                hash,
                crate::gc_roots::shadow_stack_get(key_slot),
                roots.get(value_slot),
            );
            crate::dict_eq_hook::end_callback_free_probe();
        }
        dict_write_barrier(roots.get(obj_slot));
        return;
    }
    w_module_dict_setitem_str_module_strategy(obj, key, w_value);
}

/// `ModuleDictStrategy.setitem_str` when the caller has already proved
/// the dict is still on that strategy.  `keys_version` advances inside
/// `_setitem_str_cell_known` on a missing-key insert, matching
/// `w_dict_bump_keys_version`'s "key inserted or removed" rule without
/// a length sandwich on the in-place cell store.
unsafe fn w_module_dict_setitem_str_module_strategy(
    mut obj: PyObjectRef,
    key: &rustpython_wtf8::Wtf8,
    w_value: PyObjectRef,
) {
    let strategy = w_module_dict_module_strategy_mut(obj);
    // In-place `write_cell` allocates nothing (`celldict.py`). Pinning
    // `w_value` here would residualise `pin_root` into every STORE_GLOBAL
    // the JIT looks inside. The allocating StoreBare/Replace arm of
    // `_setitem_str_cell_known` pins the value across `_ll_malloc_entries`
    // after `mutated()`. A nursery Function in a compiled loop is a
    // `load_from_gc_table` constant (`rewrite.py` `remove_constptr`).
    crate::with_roots!(obj => strategy.setitem_str(obj, key, w_value));
}

/// `celldict.py setitem` / `setdefault` after `try_unwrap_key`: the stored
/// key is `w_key._utf8` (`unicodeobject.py` `text_w`).
///
/// # Safety
/// `obj` is a `W_ModuleDictObject` still on `ModuleDictStrategy`. `key_block`
/// is a live rstr `STR`.
pub unsafe fn w_module_dict_setitem_str_storage(
    mut obj: PyObjectRef,
    key_block: *mut Utf8Str,
    mut w_value: PyObjectRef,
) {
    let mut key_block_obj = key_block as PyObjectRef;
    crate::with_roots!(obj, key_block_obj, w_value => {
        let strategy = w_module_dict_module_strategy_mut(obj);
        strategy.setitem_str_storage(obj, key_block_obj as *mut Utf8Str, w_value);
    });
}

/// `celldict.py ModuleDictStrategy.setdefault` after `try_unwrap_key`.
/// Returns the stored value, or `w_default` once it is stored.
///
/// # Safety
/// `obj` must point to a valid `W_ModuleDictObject` on `ModuleDictStrategy`;
/// `key_block` is a live `Utf8Str`.
pub unsafe fn w_module_dict_setdefault_str_storage(
    mut obj: PyObjectRef,
    key_block: *mut Utf8Str,
    mut w_default: PyObjectRef,
) -> PyObjectRef {
    let mut key_block_obj = key_block as PyObjectRef;
    let existing = crate::with_roots!(obj, key_block_obj, w_default => {
        let strategy = w_module_dict_module_strategy_mut(obj);
        strategy.setdefault_str_storage(obj, key_block_obj as *mut Utf8Str, w_default)
    });
    // `return w_default` reads the livevar `pop_roots` reloaded.
    existing.unwrap_or(w_default)
}

/// `celldict.py getitem_str`.
///
/// # Safety
/// `obj` must point to a valid `W_ModuleDictObject`.
pub unsafe fn w_module_dict_getitem_str(
    obj: PyObjectRef,
    key: *mut Utf8Str,
) -> Option<PyObjectRef> {
    // `ModuleDictStrategy.getitem_str` is `getdictvalue_no_unwrapping` plus
    // `unwrap_cell`. Neither collects. Post-switch ObjectStrategy uses the
    // same callback-free / `scan_dict_key_reentrant` split as
    // `w_dict_getitem_str_object_strategy_hashed` (`ll_dict_lookup`): a
    // colliding non-str key can run user `__eq__` mid-probe.
    if w_module_dict_is_object_strategy(obj) && w_module_dict_object_storage(obj).is_some() {
        return w_dict_getitem_str_object_strategy_hashed(obj, key, 0);
    }
    let strategy = &*w_module_dict_get_strategy(obj);
    // `celldict.py getitem_str` probes the unwrapped `_utf8`, surrogates
    // included (`W_UnicodeObject.text_w`).
    strategy.getitem_str(obj, crate::unicodeobject::utf8_payload_wtf8(key))
}

/// GC root walk over a `W_ModuleDictObject`'s movable references.
///
/// A module dict's authoritative storage is reached only behind raw
/// pointers — the `dstorage` cell map, the post-`switch_to_object_strategy`
/// erased `dstorage` and the module strategy cache registry — neither is inline
/// `gc_ptr_offsets`. The non-moving W_ModuleDictObject's registered
/// `module_dict_object_custom_trace` invokes this walk; the explicit frame
/// root walker does too for raw globals/builtins carriers. Without the walk,
/// `LOAD_GLOBAL`
/// (`w_module_dict_getitem_str`, which reads the authoritative `dstorage`
/// cell map) would observe relocated values through never-forwarded slots.
/// `walk_pyframe_roots` calls this
/// for every live frame's globals and builtins so the real storage stays
/// forwarded across collection.  No-op for non-module dicts.
///
/// `visitor` receives each movable value slot. `walk_module_value_slot`
/// visits a collector-owned `MutableCell` as the slot (its `w_value` is
/// traced through the cell type's pointer offsets) and, for a cell outside
/// the heap, visits the inner `w_value` in place.
///
/// # Safety
/// `obj` must be a valid `PyObjectRef` (null tolerated).  `visitor` must
/// tolerate being called on every movable slot reachable here.
pub unsafe fn w_module_dict_walk_gc_cells(
    obj: PyObjectRef,
    visitor: &mut dyn FnMut(&mut PyObjectRef),
) {
    if obj.is_null() || !is_module_dict(obj) {
        return;
    }
    let md = &mut *(obj as *mut W_ModuleDictObject);
    // `GCBase.trace` can see a zero-initialized allocation before its
    // `W_DictMultiObject` strategy/storage pair has been installed. The
    // collector traces any installed field through its own type metadata.
    if md.mstrategy.is_null() || md.dstorage.is_null() {
        return;
    }
    visitor(unsafe { &mut *(std::ptr::addr_of_mut!(md.dstorage) as *mut PyObjectRef) });
    if w_module_dict_is_object_strategy(obj) {
        let object_storage = &mut *(md.dstorage as *mut ObjectDictStorage);
        visitor(unsafe { &mut *(object_storage.entries_slot() as *mut PyObjectRef) });
        for (key, value) in object_storage.iter_mut_for_trace() {
            // Digest lives in `Entry.f_hash` (`ll_hash_from_cache`); visit
            // the pointer word only.
            let key_ptr = key as *const ObjectKey as *mut ObjectKey;
            visitor(&mut (*key_ptr).0);
            crate::celldict::walk_module_value_slot(value, visitor);
        }
        object_storage
            .visit_indexes(&mut |slot| visitor(unsafe { &mut *(slot as *mut PyObjectRef) }));
    } else {
        let storage = &mut *(md.dstorage as *mut crate::celldict::ModuleDictStorage);
        visitor(unsafe { &mut *(storage.entries_slot() as *mut PyObjectRef) });
        for (key, value) in storage.iter_mut_for_trace() {
            // `ModuleDictStrategy` keys are the `str` block. The block does
            // not move; the visit keeps it alive.
            let key_ptr = key as *const crate::celldict::StrKey as *mut crate::celldict::StrKey;
            visitor(&mut *(std::ptr::addr_of_mut!((*key_ptr).0) as *mut PyObjectRef));
            crate::celldict::walk_module_value_slot(value, visitor);
        }
        storage.visit_indexes(&mut |slot| {
            visitor(unsafe { &mut *(slot as *mut PyObjectRef) });
        });
        w_module_dict_module_strategy_mut(obj).walk_cache_cells(visitor);
    }
}

/// `celldict.py delitem` (str path).
///
/// # Safety
/// `obj` must point to a valid `W_ModuleDictObject`.
pub unsafe fn w_module_dict_delitem_str(obj: PyObjectRef, key: &str) -> Option<PyObjectRef> {
    w_module_dict_delitem_wtf8(obj, rustpython_wtf8::Wtf8::new(key))
}

/// [`w_module_dict_delitem_str`] for an unwrapped WTF-8 name.
///
/// # Safety
/// Same as [`w_module_dict_delitem_str`].
pub unsafe fn w_module_dict_delitem_wtf8(
    obj: PyObjectRef,
    key: &rustpython_wtf8::Wtf8,
) -> Option<PyObjectRef> {
    w_module_dict_delitem_str_internal(obj, key)
}

/// Compatibility spelling retained until the remaining callers are collapsed.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_module_dict_delitem_str_no_proxy(
    obj: PyObjectRef,
    key: &str,
) -> Option<PyObjectRef> {
    w_module_dict_delitem_wtf8(obj, rustpython_wtf8::Wtf8::new(key))
}

unsafe fn w_module_dict_delitem_str_internal(
    obj: PyObjectRef,
    key: &rustpython_wtf8::Wtf8,
) -> Option<PyObjectRef> {
    lock_dict_refs!(_module_guard, obj);
    if w_module_dict_is_object_strategy(obj) {
        // `baseobjspace.py` `W_Root.deldictvalue`: `space.delitem(w_dict,
        // space.newtext(attr))` — a collectable probe, then the object-
        // strategy wrapped-key delete. The probe stays a shadow-stack
        // slot for the whole lookup (`ll_dict_lookup` reloads `key`
        // after `keyeq`).
        let w_key = crate::unicodeobject::w_str_from_wtf8_managed_borrowed(key);
        let roots = crate::gc_roots::push_roots();
        let obj_slot = roots.pin_roots(&[_module_guard.root(0), w_key]);
        let key_slot = obj_slot + 1;
        let dest = object_dict_table(roots.get(obj_slot));
        let (_, hash) = object_key_for(dest, roots.get(key_slot));
        crate::dict_eq_hook::begin_callback_free_probe();
        let removed = w_module_dict_object_storage_mut(roots.get(obj_slot))
            .remove_with_hash(hash as u64, &RootedObjectKey { slot: key_slot });
        let probe_broken = crate::dict_eq_hook::end_callback_free_probe();
        if !probe_broken {
            if let Some(removed) = removed {
                w_dict_bump_keys_version(roots.get(obj_slot));
                return Some(removed);
            }
            return None;
        }
        let index = scan_dict_key_reentrant(roots.get(obj_slot), hash, roots.get(key_slot));
        if take_dict_key_error() || index < 0 {
            return None;
        }
        let entries = w_module_dict_object_storage_mut(roots.get(obj_slot));
        let removed = entries.remove_slot(index as usize).map(|(_, v)| v);
        if removed.is_some() {
            w_dict_bump_keys_version(roots.get(obj_slot));
        }
        return removed;
    }
    let removed = {
        let strategy = w_module_dict_module_strategy_mut(obj);
        strategy.delitem_str(obj, key)
    };
    if removed.is_some() {
        w_dict_bump_keys_version(obj);
        return removed;
    }
    None
}

/// `celldict.py length`.
///
/// # Safety
/// `obj` must point to a valid `W_ModuleDictObject`.
pub unsafe fn w_module_dict_length(obj: PyObjectRef) -> usize {
    if crate::gil_ready::gil_disabled_word() != 0 {
        return w_dict_len_without_lock(obj);
    }
    // A lock wait can collect, and the callers hold unrooted references across this read.
    root_dict_refs!(_module_guard, obj);
    if let Some(entries) = w_module_dict_object_storage(obj) {
        entries.len()
    } else {
        let strategy = &*w_module_dict_get_strategy(obj);
        strategy.length(obj)
    }
}

/// True when [`dict_keys_equal`]'s builtin ladder settles `key`'s equality
/// on its own, without `space.eq_w`.
///
/// Restricted to the exact layouts the ladder reads: a subclass may override
/// `__eq__`, a BigInt-backed `int` does not carry the `intval` the int arm
/// reads, and a `float` has no arm at all (yet `1 == 1.0`), so all three are
/// rejected.  An exact tuple is included when every item is itself builtin.
/// `is_exact_tuple` is that exactness test.  `Cls_oo`
/// (`makespecialisedtuple2`) keeps `ob_type` of `SPECIALISED_TUPLE_OO_TYPE`
/// and `w_class` of the canonical tuple class; `is_exact_type` compares
/// `ob_type` while `w_class` is still null and therefore misses the pair
/// `wraptuple2` builds.  The ladder walks items with `w_tuple_getitem`, and
/// a specialised `_ii` / `_ff` boxes on that read, which would collect under
/// the callback-free table borrow.  `TUPLE_USER_TYPE` is rejected on
/// `ob_type` as well: before `init_typeobjects` its `w_class` and
/// `get_instantiate` are both null, and `is_exact_tuple` would accept it.
/// The predicate is one-sided — rejecting a key only costs the caller its
/// fast path.
#[inline]
unsafe fn key_equality_is_builtin(key: PyObjectRef) -> bool {
    if crate::is_long(key) {
        return false;
    }
    if (crate::is_exact_type(key, &crate::INT_TYPE) && crate::is_int(key))
        || (crate::is_exact_type(key, &crate::BOOL_TYPE) && crate::is_bool(key))
        || (crate::is_exact_type(key, &crate::STR_TYPE) && crate::is_str(key))
        || (crate::is_exact_type(key, &crate::bytesobject::BYTES_TYPE)
            && crate::bytesobject::is_bytes(key))
    {
        return true;
    }
    if crate::is_specialised_tuple_ii(key) || crate::is_specialised_tuple_ff(key) {
        return false;
    }
    // Subclass `__eq__` is not the tuple ladder.  Checked before
    // `is_exact_tuple` for the null-instantiate reason in the doc comment.
    if crate::py_type_check(key, &crate::TUPLE_USER_TYPE) || !crate::is_exact_tuple(key) {
        return false;
    }
    let n = crate::w_tuple_len(key);
    for i in 0..n {
        let Some(item) = crate::w_tuple_getitem(key, i as i64) else {
            return false;
        };
        if !key_equality_is_builtin(item) {
            return false;
        }
    }
    true
}

/// Callback-free key equality for the Rust `Eq` / `Equivalent` probe.
///
/// `a` is the key already stored in the bucket and `b` the incoming one, the
/// order `ll_dict_lookup` passes to `keyeq` (`rordereddict.py`,
/// `keyeq(checkingkey, key)`). Identity plus the builtin exact-type ladder
/// only; this never reads a callback registry or hook. A pair the ladder
/// cannot decide raises the transient broken flag (when a callback-free
/// probe is active) and answers false so the caller re-runs through
/// [`scan_dict_key_reentrant`] / `ll_keyeq_custom` on the addressed table.
///
/// Full (user) equality is `table.ll_keyeq_custom(stored, incoming)`.
pub unsafe fn dict_keys_equal(a: PyObjectRef, b: PyObjectRef) -> bool {
    // Once `space.eq_w` has raised earlier in this probe, nothing may match —
    // not by user comparison and not by identity.  The Rust `Eq` callback
    // cannot abort the `IndexMap` scan, so answering `false` for the rest of it
    // is how a raised probe is made to look like the `r_dict(space.eq_w,
    // space.hash_w)` lookup it stands for: `ll_dict_lookup` propagates at the
    // first comparison, so no later key — however it would have compared — can
    // still be found.  `object_key_for` fetches a leftover rpyexc; this only
    // fires after a raise within the current probe.
    //
    // This has to sit above the identity shortcut, not below it.  A bucket can
    // hold both a key whose `__eq__` raises and the incoming key's own object;
    // if the raising one is probed first and identity still answered `true`
    // afterwards, `insert` would REPLACE rather than append, and the checked
    // store's `dict_entries_pop_last` undo would then drop an unrelated last
    // entry while leaving the replaced value overwritten.
    if crate::interp_exceptions::rpyexc_occurred() {
        return false;
    }
    if std::ptr::eq(a, b) {
        return true;
    }
    if a.is_null() || b.is_null() {
        return false;
    }
    // A callback-free probe promises that no user code runs while the
    // container is being read, so the ladder below must answer on its
    // own.  A pair it cannot decide breaks the probe: the caller
    // discards this result and re-runs without holding a table borrow
    // across the callback.
    if !(key_equality_is_builtin(a) && key_equality_is_builtin(b)) {
        if crate::dict_eq_hook::callback_free_probe_active() {
            crate::dict_eq_hook::break_callback_free_probe();
        }
        return false;
    }
    builtin_keys_equal(a, b)
}

/// The ladder of [`dict_keys_equal`] for two keys that
/// [`key_equality_is_builtin`] accepts.
///
/// That predicate accepts a tuple only when it accepts every item, so the
/// items are compared here without asking it again (`tupleobject.py`
/// `W_TupleObject._descr_eq` visits each item once).
unsafe fn builtin_keys_equal(a: PyObjectRef, b: PyObjectRef) -> bool {
    if std::ptr::eq(a, b) {
        return true;
    }
    // Mixed numeric: bool ↔ int (Python: True == 1 and False == 0).
    let a_is_bool = crate::is_bool(a);
    let b_is_bool = crate::is_bool(b);
    let a_is_int = crate::is_int(a);
    let b_is_int = crate::is_int(b);
    if (a_is_int || a_is_bool) && (b_is_int || b_is_bool) {
        let av = if a_is_bool {
            crate::w_bool_get_value(a) as i64
        } else {
            crate::w_int_get_value(a)
        };
        let bv = if b_is_bool {
            crate::w_bool_get_value(b) as i64
        } else {
            crate::w_int_get_value(b)
        };
        return av == bv;
    }
    // Str keys — compare the WTF-8 bytes so lone-surrogate keys compare by
    // content instead of panicking in `w_str_get_value`.
    if crate::is_str(a) && crate::is_str(b) {
        return crate::w_str_get_wtf8(a).as_bytes() == crate::w_str_get_wtf8(b).as_bytes();
    }
    // Bytes keys — compare byte contents.
    if crate::bytesobject::is_bytes(a) && crate::bytesobject::is_bytes(b) {
        return crate::bytesobject::w_bytes_data(a) == crate::bytesobject::w_bytes_data(b);
    }
    // Tuple keys — element-wise compare.
    if crate::is_tuple(a) && crate::is_tuple(b) {
        let la = crate::w_tuple_len(a);
        let lb = crate::w_tuple_len(b);
        if la != lb {
            return false;
        }
        for i in 0..la {
            let (Some(ea), Some(eb)) = (
                crate::w_tuple_getitem(a, i as i64),
                crate::w_tuple_getitem(b, i as i64),
            ) else {
                return false;
            };
            if !builtin_keys_equal(ea, eb) {
                return false;
            }
        }
        return true;
    }
    false
}

/// Get a value by PyObjectRef key.
///
/// # Safety
/// `obj` must point to a valid `W_DictObject`.
/// `pypy/objspace/std/dictmultiobject.py W_DictMultiObject.getitem`
/// — `w_dict.get_strategy().getitem(w_dict, w_key)`.
pub unsafe fn w_dict_lookup(obj: PyObjectRef, key: PyObjectRef) -> Option<PyObjectRef> {
    lock_dict_refs!(_dict_guard, obj, key);
    nullable_to_option(w_dict_get_strategy(obj).getitem(obj, key))
}

/// True when a regular dict is still on EmptyDictStrategy or
/// EmptyKwargsDictStrategy.  PyPy's `EmptyDictStrategy.pop` does not
/// hash the key: it returns the provided default, or raises KeyError
/// when no default was passed (`dictmultiobject.py`).
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_dict_is_empty_strategy(obj: PyObjectRef) -> bool {
    if is_module_dict(obj) {
        return false;
    }
    let dstrategy = (*(obj as *const W_DictObject)).dstrategy;
    strategy_is(dstrategy, &empty_dict_class::VTABLE)
        || strategy_is(dstrategy, &empty_kwargs_dict_class::VTABLE)
}

/// `AbstractTypedStrategy.switch_to_object_strategy` completes or raises
/// before redispatch.  A failed migration leaves the collector exception
/// pending; `DictKeyError` is the sentinel `w_dict_store_checked` already
/// returns so the conversion owner can fetch it.
#[inline]
unsafe fn switch_or_dict_key_error(
    strategy: &'static DictStrategy,
    w_dict: PyObjectRef,
) -> Result<(), DictKeyError> {
    if strategy.switch_to_object_strategy(w_dict) {
        Ok(())
    } else {
        Err(DictKeyError)
    }
}

/// Fallible variant of [`w_dict_lookup`].  Propagates hash errors
/// via [`DictKeyError`]; the caller recovers the concrete exception
/// from the interpreter-side thread-local error slot.
///
/// `dictmultiobject.py W_DictMultiObject.getitem` — the
/// strategy's `getitem` calls `space.hash_w(w_key)` which may raise.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_dict_lookup_checked(
    obj: PyObjectRef,
    key: PyObjectRef,
) -> Result<Option<PyObjectRef>, DictKeyError> {
    lock_dict_refs!(_dict_guard, obj, key);
    if is_module_dict(obj) {
        return w_module_dict_lookup_inner_checked(obj, key);
    }
    let dstrategy = (*(obj as *const W_DictObject)).dstrategy;
    let strategy = dstrategy;
    if strategy_is(dstrategy, &empty_dict_class::VTABLE)
        || strategy_is(dstrategy, &empty_kwargs_dict_class::VTABLE)
    {
        hash_key_checked(key)?;
        return Ok(None);
    }
    if strategy_is(dstrategy, &object_dict_class::VTABLE) {
        return w_dict_lookup_object_strategy_checked(obj, key);
    }
    if strategy_is(dstrategy, &bytes_dict_class::VTABLE) {
        if is_exact_bytes_key(key) {
            return Ok(w_dict_lookup_bytes_strategy(obj, key));
        }
        if _never_equal_to_string(key) {
            return Ok(None);
        }
        switch_or_dict_key_error(strategy, obj)?;
        let obj = _dict_guard.root(0);
        let key = _dict_guard.root(1);
        return w_dict_lookup_object_strategy_checked(obj, key);
    }
    if strategy_is(dstrategy, &unicode_dict_class::VTABLE) {
        if crate::is_exact_type(key, &crate::STR_TYPE) {
            return Ok(w_dict_lookup_unicode_strategy(obj, key));
        }
        if _never_equal_to_string(key) {
            return Ok(None);
        }
        switch_or_dict_key_error(strategy, obj)?;
        let obj = _dict_guard.root(0);
        let key = _dict_guard.root(1);
        return w_dict_lookup_object_strategy_checked(obj, key);
    }
    if strategy_is(dstrategy, &int_dict_class::VTABLE) {
        if crate::listobject::is_plain_int1(key) {
            return Ok(w_dict_lookup_int_strategy(obj, key));
        }
        if _never_equal_to_int(key) {
            return Ok(None);
        }
        switch_or_dict_key_error(strategy, obj)?;
        let obj = _dict_guard.root(0);
        let key = _dict_guard.root(1);
        return w_dict_lookup_object_strategy_checked(obj, key);
    }
    if strategy_is(dstrategy, &crate::identitydict::identity_dict_class::VTABLE) {
        if key_compares_by_identity(key) {
            return Ok(nullable_to_option(strategy.getitem(obj, key)));
        }
        switch_or_dict_key_error(strategy, obj)?;
        let obj = _dict_guard.root(0);
        let key = _dict_guard.root(1);
        return w_dict_lookup_object_strategy_checked(obj, key);
    }
    if strategy_is(dstrategy, &crate::kwargsdict::kwargs_dict_class::VTABLE) {
        if crate::is_exact_type(key, &crate::STR_TYPE) {
            return Ok(nullable_to_option(strategy.getitem(obj, key)));
        }
        switch_or_dict_key_error(strategy, obj)?;
        let obj = _dict_guard.root(0);
        let key = _dict_guard.root(1);
        return w_dict_lookup_object_strategy_checked(obj, key);
    }
    let result = nullable_to_option(strategy.getitem(obj, key));
    if take_dict_key_error() {
        return Err(DictKeyError);
    }
    Ok(result)
}

/// Run an object-dict operation with the callback-free guard raised, so
/// `dict_keys_equal` answers from its builtin type ladder and the table's
/// `fnkeyeq` is not invoked while the container is borrowed.
///
/// Yields `None` when a comparison escaped the ladder: the body withholds its
/// mutation in that case, so the dict is untouched and the caller re-runs the
/// operation by scanning entries without holding a table borrow across a
/// callback.
///
/// A macro rather than a function taking `impl FnOnce`: a closure parameter
/// puts an `FnOnce::call_once` in front of every probe and closures have no
/// lifted counterpart, so each dict graph that probes stops there.  Upstream
/// writes the attempt out at the call site (`ll_dict_lookup`'s fast pass
/// before the paranoia restart, `rordereddict.py`) rather than passing
/// it as a callable.
macro_rules! callback_free_dict_op {
    ($body:block) => {{
        crate::dict_eq_hook::begin_callback_free_probe();
        let result = $body;
        if crate::dict_eq_hook::end_callback_free_probe() {
            None
        } else if take_dict_key_error() {
            Some(Err(DictKeyError))
        } else {
            Some(Ok(result))
        }
    }};
}

/// The `ObjectKey`-keyed storage servicing the reentrant scan, for either a
/// regular `W_DictObject` in object strategy (`dstorage`) or a module dict
/// switched to object strategy (`object_storage`).  Both hold the same
/// `IndexMap<ObjectKey, PyObjectRef>` — celldict devolves to
/// `ObjectDictStrategy` (`celldict.py switch_to_object_strategy`), whose lookup is `ll_dict_lookup`
/// like the regular object strategy.
///
/// # Safety
/// `obj` must point to a valid object-strategy dict backing.  A module dict
/// must already be in object strategy (`object_storage` non-null); the caller
/// switches before the scan, and object strategy is terminal, so it stays
/// non-null for the whole scan.
#[inline]
unsafe fn scan_object_entries<'a>(obj: PyObjectRef) -> &'a ObjectDictStorage {
    if is_module_dict(obj) {
        w_module_dict_object_storage(obj)
            .expect("object-strategy module dict must have object_storage")
    } else {
        let dict = &*(obj as *const W_DictObject);
        &*(dict.dstorage as *const ObjectDictStorage)
    }
}

/// FLAG_LOOKUP miss (`ll_dict_lookup`): no live slot.
pub const SCAN_DICT_KEY_MISS: isize = -1;

/// Find `key` in the object storage by scanning same-hash entries one at a
/// time.  The table borrow ends before equality can call user code; if that
/// callback changes the candidate entry, restart from the beginning like
/// `ll_dict_lookup`'s paranoia restart (`rordereddict.py`).  Services
/// both regular object-strategy dicts and object-strategy module dicts via
/// [`scan_object_entries`].
///
/// One `Signed`: a slot, or [`SCAN_DICT_KEY_MISS`].  A raising `keyeq`
/// leaves rpyexc pending and returns the miss without fetching it
/// (`ll_dict_lookup`).  `dont_look_inside`: residual `getfunctionptr` of
/// the non-virtual half of `ll_dict_lookup`.
#[majit_macros::dont_look_inside]
pub unsafe fn scan_dict_key_reentrant(
    mut obj: PyObjectRef,
    hash: i64,
    mut key: PyObjectRef,
) -> isize {
    'restart: loop {
        // Pin the container for the whole attempt so a comparison that moves a
        // nursery dict does not strand the raw `obj` the scan re-derefs after
        // each callback (`w_dict_new` allocates through the movable
        // `try_gc_alloc` hook).  Snapshot the table generation: `ll_dict_lookup`
        // retries on `entries != d.entries` even when the candidate entry is
        // untouched (`rordereddict.py`); a compaction renumbers every
        // entry, so a stale slot would compare the wrong key.
        let _attempt = crate::gc_roots::push_roots();
        let obj_slot = crate::gc_roots::shadow_stack_len();
        obj = crate::gc_roots::pin_root(obj);
        let table_generation = dict_entries_generation(scan_object_entries(obj));
        let mut i = 0;
        loop {
            obj = crate::gc_roots::shadow_stack_get(obj_slot);
            let (stored_hash, stored_obj) = {
                let entries = scan_object_entries(obj);
                // `while i < num_ever_used_items: if entries.valid(i)`
                // (`rordereddict.py:1373`).  A deleted entry leaves a
                // tombstone, so the walk skips it rather than ending there.
                if i >= dict_entries_slot_count(entries) {
                    return SCAN_DICT_KEY_MISS;
                }
                let Some(stored_obj) = dict_entries_key_obj_at(entries, i) else {
                    i += 1;
                    continue;
                };
                (dict_entries_key_hash_at(entries, i), stored_obj)
            };

            if stored_hash == hash {
                // `ll_keyeq_custom` copies `fnkeyeq` before the invoke:
                // equality may mutate, clear, resize, or move the table.
                let _roots = crate::gc_roots::push_roots();
                let stored_slot = crate::gc_roots::shadow_stack_len();
                let stored_obj = crate::gc_roots::pin_root(stored_obj);
                let key_slot = crate::gc_roots::shadow_stack_len();
                key = crate::gc_roots::pin_root(key);
                obj = crate::gc_roots::shadow_stack_get(obj_slot);

                let equal =
                    scan_object_entries(obj).ll_keyeq_custom(ObjectKey(stored_obj), ObjectKey(key));
                obj = crate::gc_roots::shadow_stack_get(obj_slot);
                let stored_obj = crate::gc_roots::shadow_stack_get(stored_slot);
                key = crate::gc_roots::shadow_stack_get(key_slot);
                // Error beats restart: a pending `keyeq` raise is an
                // `OperationError`, not a returned value (`ll_dict_lookup`).
                if crate::interp_exceptions::rpyexc_occurred() {
                    return SCAN_DICT_KEY_MISS;
                }
                // Validate the paranoia condition before acting on the result:
                // `ll_dict_lookup` restarts even when the comparison answered
                // `true`, because a callback that reallocated the table or moved
                // the candidate leaves the matched index stale
                // (`rordereddict.py`).
                let disturbed = {
                    let entries = scan_object_entries(obj);
                    // `entries != d.entries`: a compaction renumbered the
                    // entries, or `ll_dict_clear` replaced the array.
                    dict_entries_generation(entries) != table_generation
                        // `entries.valid(index) && entries[index].key == checkingkey`.
                        || !dict_entries_key_is_at(entries, i, stored_hash, stored_obj)
                };
                if disturbed {
                    continue 'restart;
                }
                if equal {
                    return i as isize;
                }
            }
            i += 1;
        }
    }
}

/// Internal helper: `ObjectDictStrategy::getitem` body for pyre's
/// W_DictObject. Called only from the strategy trait impl to avoid
/// recursion through `w_dict_lookup`.
///
/// # Safety
/// `obj` must point to a valid `W_DictObject`.
pub unsafe fn w_dict_lookup_object_strategy(
    obj: PyObjectRef,
    key: PyObjectRef,
) -> Option<PyObjectRef> {
    lock_dict_refs!(_dict_guard, obj, key);
    w_dict_lookup_object_strategy_checked(obj, key).unwrap_or(None)
}

/// `@jit.look_inside_iff(jit.isvirtual(d) and jit.isconstant(key))` on
/// `ll_dict_lookup` (`rordereddict.py`).  The storage box is `d`; when it
/// is not virtual the probe+scan residualizes as one call, matching identity
/// and module-dict object-entries.  The hash is computed by the caller
/// (`ll_dict_getitem` / `ll_dict_getitem_with_hash`).
fn w_dict_lookup_object_strategy_with_hash_iff(
    obj: PyObjectRef,
    key: PyObjectRef,
    _hash: i64,
) -> bool {
    let storage = unsafe { w_dict_object_storage(obj) };
    majit_rlib::jit::isvirtual(storage) && majit_rlib::jit::isconstant(&key)
}

/// `rordereddict.py` `ll_dict_getitem` / `ll_dict_getitem_with_hash`
/// (hash computed before the lookup).
///
/// # Safety
/// `obj` must point to a valid `W_DictObject` on `ObjectDictStrategy`.
pub unsafe fn w_dict_lookup_object_strategy_checked(
    obj: PyObjectRef,
    key: PyObjectRef,
) -> Result<Option<PyObjectRef>, DictKeyError> {
    lock_dict_refs!(_dict_guard, obj, key);
    let (object_key, hash) = object_key_for_checked(object_dict_table(obj), key)?;
    // `object_key_for_checked` runs the key's own `__hash__`, so the
    // dictionary read below is the first use after a collection point: a
    // `W_DictObject` header comes from the movable `try_gc_alloc` hook, and
    // the guard's slot is what the collector rewrites.
    let obj = _dict_guard.root(0);
    w_dict_lookup_object_strategy_with_hash(obj, object_key, hash)
}

/// `rordereddict.py ll_dict_lookup`
/// `@jit.look_inside_iff(jit.isvirtual(d) and jit.isconstant(key))`, fused with
/// `ll_dict_getitem`'s `d.entries[i].value` read under the same dict lock. One word:
/// the value, or null on a miss. A raising key `__eq__` leaves rpyexc pending and
/// returns null without fetching it, like [`scan_dict_key_reentrant`]; the caller
/// tests [`take_dict_key_error`].
///
/// # Safety
/// `obj` must point to a valid `W_DictObject` on `ObjectDictStrategy`.
#[majit_macros::look_inside_iff(w_dict_lookup_object_strategy_with_hash_iff)]
pub unsafe fn w_dict_lookup_or_null_object_strategy_with_hash(
    obj: PyObjectRef,
    key: PyObjectRef,
    hash: i64,
) -> Option<PyObjectRef> {
    lock_dict_refs!(_dict_guard, obj, key);
    if let Some(result) = callback_free_dict_op!({
        let dict = &*(obj as *const W_DictObject);
        let entries = &*(dict.dstorage as *const ObjectDictStorage);
        dict_entries_probe_hashed(entries, hash, key)
    }) {
        return match result {
            Ok(v) => v,
            Err(DictKeyError) => None,
        };
    }
    let index = scan_dict_key_reentrant(_dict_guard.root(0), hash, _dict_guard.root(1));
    if take_dict_key_error() {
        return None;
    }
    let obj = _dict_guard.root(0);
    if index < 0 {
        None
    } else {
        let dict = &*(obj as *const W_DictObject);
        let entries = &*(dict.dstorage as *const ObjectDictStorage);
        Some(dict_entries_value_at(entries, index as usize))
    }
}

/// `ll_dict_getitem`'s exception test around the lookup.
///
/// # Safety
/// `obj` must point to a valid `W_DictObject` on `ObjectDictStrategy`.
pub unsafe fn w_dict_lookup_object_strategy_with_hash(
    obj: PyObjectRef,
    object_key: ObjectKey,
    hash: i64,
) -> Result<Option<PyObjectRef>, DictKeyError> {
    let value = w_dict_lookup_or_null_object_strategy_with_hash(obj, object_key.0, hash);
    if take_dict_key_error() {
        return Err(DictKeyError);
    }
    Ok(value)
}

/// Internal helper: `ModuleDictStrategy::getitem` body for pyre's
/// W_ModuleDictObject — `celldict.py`:
///   * post-`switch_to_object_strategy` path: walk unified entries
///     Vec via `dict_keys_equal`.
///   * str fast path on fresh ModuleDictStrategy: route to
///     `w_module_dict_getitem_str`.
///   * non-str + never-eq-str: fast-return None.
///   * non-str otherwise: promote then walk entries.
///     Called only from the strategy trait impl to avoid recursion
///     through `w_dict_lookup`.
///
/// # Safety
/// `obj` must point to a valid `W_ModuleDictObject`.
pub unsafe fn w_module_dict_lookup_inner(
    obj: PyObjectRef,
    key: PyObjectRef,
) -> Option<PyObjectRef> {
    lock_dict_refs!(_module_guard, obj, key);
    if w_module_dict_object_storage(obj).is_some() {
        return w_module_dict_lookup_object_entries(obj, key);
    }
    if try_unwrap_key(key).is_some() {
        return w_module_dict_getitem_str(obj, crate::unicodeobject::w_str_storage(key));
    }
    if _never_equal_to_string(key) {
        return None;
    }
    // The strategy switch allocates: read the key back.
    w_module_dict_switch_to_object_strategy(obj);
    let obj = _module_guard.root(0);
    w_module_dict_lookup_object_entries(obj, _module_guard.root(1))
}

/// The unified-entries probe both arms of [`w_module_dict_lookup_inner`]
/// perform — `celldict.py:139 self.unerase(w_dict.dstorage).get(w_key)` once
/// the module dict has been promoted to object storage.
///
/// `@jit.look_inside_iff(jit.isvirtual(d) and jit.isconstant(key))` on
/// `ll_dict_lookup` (`rordereddict.py`).  Returns `None` when the dict is
/// not on object storage, matching the `?` the second call site used to spell.
///
/// # Safety
/// `obj` must point to a valid `W_ModuleDictObject`.
fn w_module_dict_lookup_object_entries_iff(obj: PyObjectRef, key: PyObjectRef) -> bool {
    // The storage box is what `ll_dict_lookup` sees as `d`.
    let entries = unsafe { w_module_dict_object_storage(obj) };
    entries.is_some_and(|entries| {
        majit_rlib::jit::isvirtual(entries) && majit_rlib::jit::isconstant(&key)
    })
}

#[majit_macros::look_inside_iff(w_module_dict_lookup_object_entries_iff)]
pub unsafe fn w_module_dict_lookup_object_entries(
    obj: PyObjectRef,
    key: PyObjectRef,
) -> Option<PyObjectRef> {
    lock_dict_refs!(_module_guard, obj, key);
    let entries = w_module_dict_object_storage(obj)?;
    let (object_key, hash) = object_key_for(entries as *const ObjectDictStorage, key);
    // `__hash__` and `__eq__` can collect: read the dictionary back from its
    // root after each.
    let obj = _module_guard.root(0);
    if let Some(result) = callback_free_dict_op!({
        let entries = w_module_dict_object_storage(obj)
            .expect("object-strategy module dict must have object_storage");
        dict_entries_probe_hashed(entries, hash, object_key.0)
    }) {
        return result.unwrap_or(None);
    }
    let index = scan_dict_key_reentrant(obj, hash, object_key.0);
    if take_dict_key_error() {
        return None;
    }
    if index < 0 {
        None
    } else {
        let entries = w_module_dict_object_storage(_module_guard.root(0))?;
        Some(dict_entries_value_at(entries, index as usize))
    }
}

/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_module_dict_lookup_inner_checked(
    obj: PyObjectRef,
    key: PyObjectRef,
) -> Result<Option<PyObjectRef>, DictKeyError> {
    lock_dict_refs!(_module_guard, obj, key);
    if w_module_dict_object_storage(obj).is_some() {
        let (object_key, hash) = object_key_for_checked(object_dict_table(obj), key)?;
        // The storage is interior to the dictionary, so it is derived from the
        // reloaded receiver rather than carried across the hash above.
        let obj = _module_guard.root(0);
        if let Some(result) = callback_free_dict_op!({
            let entries = w_module_dict_object_storage(obj)
                .expect("object-strategy module dict must have object_storage");
            dict_entries_probe_hashed(entries, hash, object_key.0)
        }) {
            return result;
        }
        let index = scan_dict_key_reentrant(obj, hash, object_key.0);
        if take_dict_key_error() {
            return Err(DictKeyError);
        }
        if index < 0 {
            return Ok(None);
        }
        let entries = w_module_dict_object_storage(_module_guard.root(0))
            .expect("object-strategy module dict must have object_storage");
        return Ok(Some(dict_entries_value_at(entries, index as usize)));
    }
    if try_unwrap_key(key).is_some() {
        return Ok(w_module_dict_getitem_str(
            obj,
            crate::unicodeobject::w_str_storage(key),
        ));
    }
    if _never_equal_to_string(key) {
        return Ok(None);
    }
    w_module_dict_switch_to_object_strategy(obj);
    // The strategy switch allocates: hash the reloaded key.
    let (object_key, hash) = object_key_for_checked(
        object_dict_table(_module_guard.root(0)),
        _module_guard.root(1),
    )?;
    // Derived after the hash, for the reason the branch above gives.
    let obj = _module_guard.root(0);
    if let Some(result) = callback_free_dict_op!({
        let entries = w_module_dict_object_storage(obj)
            .expect("object-strategy module dict must have object_storage");
        dict_entries_probe_hashed(entries, hash, object_key.0)
    }) {
        return result;
    }
    let index = scan_dict_key_reentrant(obj, hash, object_key.0);
    if take_dict_key_error() {
        return Err(DictKeyError);
    }
    if index < 0 {
        return Ok(None);
    }
    let entries = w_module_dict_object_storage(_module_guard.root(0))
        .expect("object-strategy module dict must have object_storage");
    Ok(Some(dict_entries_value_at(entries, index as usize)))
}

/// Set a value by PyObjectRef key.
///
/// # Safety
/// `obj` must point to a valid `W_DictObject`.
/// `pypy/objspace/std/dictmultiobject.py W_DictMultiObject.setitem`
/// — `w_dict.get_strategy().setitem(w_dict, w_key, w_value)`.
/// Dispatches through the polymorphic strategy slot so module dicts
/// go through `ModuleDictStrategy::setitem` and regular dicts through
/// `ObjectDictStrategy::setitem`.
pub unsafe fn w_dict_store(obj: PyObjectRef, key: PyObjectRef, value: PyObjectRef) {
    // A stored value is always a live object reference — null is never a
    // dict value (deletes `shift_remove` the entry; there is no null
    // tombstone).  Enforcing it at the store boundary means every lookup
    // return is provably non-null.
    debug_assert!(!value.is_null(), "w_dict_store: null value");
    lock_dict_refs!(_dict_guard, obj, key, value);
    w_dict_get_strategy(obj).setitem(obj, key, value)
}

/// Fallible variant of [`w_dict_store`].
///
/// `dictmultiobject.py W_DictMultiObject.setitem` — the
/// strategy's `setitem` calls `space.hash_w(w_key)` which may raise.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_dict_store_checked(
    obj: PyObjectRef,
    key: PyObjectRef,
    value: PyObjectRef,
) -> Result<(), DictKeyError> {
    lock_dict_refs!(_dict_guard, obj, key, value);
    w_dict_store_checked_inner(obj, key, value, 0, 0)
}

/// [`w_dict_store_checked`] keyed on a `space.hash_w` digest the caller
/// already holds — see [`object_key_hashed`] for why hashing moves out to the
/// caller.  Only the object strategy consults `hash`; the typed strategies key
/// on the unwrapped payload and never reach `space.hash_w`.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_dict_store_hashed_checked(
    obj: PyObjectRef,
    key: PyObjectRef,
    value: PyObjectRef,
    hash: i64,
) -> Result<(), DictKeyError> {
    lock_dict_refs!(_dict_guard, obj, key, value);
    w_dict_store_checked_inner(obj, key, value, hash, 1)
}

/// The caller guarantees `key` is not in `obj` (entries copied from one source
/// dict, whose keys are distinct); `rordereddict.py
/// _ll_dict_setitem_lookup_done` with `i < 0`: insert without the lookup, so
/// no `__eq__` runs.
///
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_dict_store_absent_hashed_checked(
    obj: PyObjectRef,
    key: PyObjectRef,
    value: PyObjectRef,
    hash: i64,
) -> Result<(), DictKeyError> {
    lock_dict_refs!(_dict_guard, obj, key, value);
    if !is_module_dict(obj) {
        let dstrategy = (*(obj as *const W_DictObject)).dstrategy;
        if strategy_is(dstrategy, &object_dict_class::VTABLE) {
            crate::dict_eq_hook::begin_callback_free_probe();
            let dict = &mut *(obj as *mut W_DictObject);
            let entries = &mut *(dict.dstorage as *mut ObjectDictStorage);
            dict_entries_insert_hashed(entries, hash, key, value);
            let _ = crate::dict_eq_hook::end_callback_free_probe();
            let live_obj = _dict_guard.root(0);
            dict_write_barrier(live_obj);
            return Ok(());
        }
    }
    w_dict_store_checked_inner(obj, key, value, hash, 1)
}

unsafe fn w_dict_store_checked_inner(
    mut obj: PyObjectRef,
    mut key: PyObjectRef,
    mut value: PyObjectRef,
    keyhash: i64,
    hash_known: i64,
) -> Result<(), DictKeyError> {
    debug_assert!(!value.is_null(), "w_dict_store_checked: null value");
    if is_module_dict(obj) {
        return w_module_dict_store_inner_checked(obj, key, value);
    }
    let dstrategy = (*(obj as *const W_DictObject)).dstrategy;
    let strategy = dstrategy;
    if strategy_is(dstrategy, &empty_dict_class::VTABLE) {
        crate::with_roots!(obj, key, value => {
            crate::dictmultiobject::EmptyDictStrategy::cached().switch_to_correct_strategy(obj, key)
        });
        return w_dict_store_checked_inner(obj, key, value, keyhash, hash_known);
    }
    if strategy_is(dstrategy, &empty_kwargs_dict_class::VTABLE) {
        crate::with_roots!(obj, key, value => {
            crate::dictmultiobject::EmptyKwargsDictStrategy::cached().switch_to_correct_strategy(obj, key)
        });
        return w_dict_store_checked_inner(obj, key, value, keyhash, hash_known);
    }
    if strategy_is(dstrategy, &object_dict_class::VTABLE) {
        return w_dict_store_object_strategy_checked_inner(obj, key, value, keyhash, hash_known);
    }
    if strategy_is(dstrategy, &bytes_dict_class::VTABLE) {
        if is_exact_bytes_key(key) {
            if w_dict_store_bytes_strategy(obj, key, value) < 0 {
                return Err(DictKeyError);
            }
            return Ok(());
        }
        crate::with_roots!(obj, key, value => switch_or_dict_key_error(strategy, obj))?;
        return w_dict_store_object_strategy_checked_inner(obj, key, value, keyhash, hash_known);
    }
    if strategy_is(dstrategy, &unicode_dict_class::VTABLE) {
        if crate::is_exact_type(key, &crate::STR_TYPE) {
            if w_dict_store_unicode_strategy(obj, key, value) < 0 {
                return Err(DictKeyError);
            }
            return Ok(());
        }
        crate::with_roots!(obj, key, value => switch_or_dict_key_error(strategy, obj))?;
        return w_dict_store_object_strategy_checked_inner(obj, key, value, keyhash, hash_known);
    }
    if strategy_is(dstrategy, &int_dict_class::VTABLE) {
        if crate::listobject::is_plain_int1(key) {
            if w_dict_store_int_strategy(obj, key, value) < 0 {
                return Err(DictKeyError);
            }
            return Ok(());
        }
        crate::with_roots!(obj, key, value => switch_or_dict_key_error(strategy, obj))?;
        return w_dict_store_object_strategy_checked_inner(obj, key, value, keyhash, hash_known);
    }
    if strategy_is(dstrategy, &crate::identitydict::identity_dict_class::VTABLE) {
        if key_compares_by_identity(key) {
            strategy.setitem(obj, key, value);
            return Ok(());
        }
        crate::with_roots!(obj, key, value => switch_or_dict_key_error(strategy, obj))?;
        return w_dict_store_object_strategy_checked_inner(obj, key, value, keyhash, hash_known);
    }
    if strategy_is(dstrategy, &crate::kwargsdict::kwargs_dict_class::VTABLE) {
        if crate::is_exact_type(key, &crate::STR_TYPE) {
            strategy.setitem(obj, key, value);
            // `keys_w.append` / `values_w.append` can be refused.
            if take_dict_key_error() {
                return Err(DictKeyError);
            }
            return Ok(());
        }
        crate::with_roots!(obj, key, value => switch_or_dict_key_error(strategy, obj))?;
        return w_dict_store_object_strategy_checked_inner(obj, key, value, keyhash, hash_known);
    }
    if strategy.strategy_kind() == StrategyKind::Map {
        // mapdict.py MapDictStrategy.setitem — exact str keys stay
        // as map nodes; every other key first devolves the instance __dict__
        // to ObjectDictStrategy and then performs the ordinary fallible dict
        // insertion.  Calling the trait's infallible `setitem` here would make
        // that second leg use `object_key_for`, which deliberately consumes a
        // `__hash__` exception.  Keep the checked W_DictMultiObject.setitem
        // path checked across the strategy transition instead.
        if crate::is_exact_type(key, &crate::STR_TYPE) {
            strategy.setitem(obj, key, value);
            return Ok(());
        }
        crate::with_roots!(obj, key, value => switch_or_dict_key_error(strategy, obj))?;
        return w_dict_store_object_strategy_checked_inner(obj, key, value, keyhash, hash_known);
    }
    strategy.setitem(obj, key, value);
    if take_dict_key_error() {
        return Err(DictKeyError);
    }
    Ok(())
}

/// `dictmultiobject.py DictStrategy.setdefault` (base) +
/// `:749-753 EmptyDictStrategy.setdefault` +
/// `:1073-1079 AbstractTypedStrategy.setdefault` — strategy-dispatched
/// setdefault.
///
/// The Empty case routes through the checked store
/// (`EmptyDictStrategy.setdefault` → `w_dict.setitem`) so an unhashable
/// key raises TypeError before insertion.
///
/// # Safety
/// `obj`, `key`, `value` must be valid PyObjectRef.
pub unsafe fn w_dict_setdefault_checked(
    obj: PyObjectRef,
    key: PyObjectRef,
    value: PyObjectRef,
) -> Result<PyObjectRef, DictKeyError> {
    lock_dict_refs!(_dict_guard, obj, key, value);
    if is_module_dict(obj) {
        if !w_module_dict_is_object_strategy(obj) {
            // `celldict.py ModuleDictStrategy.setdefault`: a str key grabs
            // the cell once, returns its value if set, else stores the
            // default through that cell (`_setitem_str_cell_known`).
            if try_unwrap_key(key).is_some() {
                let result = w_module_dict_setdefault_str_storage(
                    obj,
                    crate::unicodeobject::w_str_storage(key),
                    value,
                );
                // `celldict.py setitem_str` raises MemoryError from the key's
                // STR allocation; the caller fetches it.
                if crate::gc_hook::gc_alloc_failed_pending() {
                    return Err(DictKeyError);
                }
                return Ok(result);
            }
            // `self.switch_to_object_strategy(w_dict)` then
            // `w_dict.setdefault(w_key, w_default)`: the object-strategy
            // helper below hashes the key once.
            w_module_dict_switch_to_object_strategy(obj);
        }
        // The switch allocates: hand the helper the rooted words.
        return w_dict_object_setdefault_checked(
            _dict_guard.root(0),
            _dict_guard.root(1),
            _dict_guard.root(2),
        );
    }
    let dstrategy = (*(obj as *const W_DictObject)).dstrategy;
    let strategy = dstrategy;
    // `dictmultiobject.py EmptyDictStrategy.setdefault`:
    //   self.switch_to_correct_strategy(w_dict, w_key)
    //   w_dict.setitem(w_key, w_default)
    //   return w_default
    // `w_dict.setitem` is the public CHECKED store, so an unhashable
    // key raises TypeError *before* insertion (parity with the
    // empty-dict setitem rejecting unhashable).  Route through
    // `w_dict_store_checked` and propagate its `Result` directly:
    // `object_key_for_checked` peeks `rpyexc_occurred` after `hash_w`.
    if strategy_is(dstrategy, &empty_dict_class::VTABLE) {
        crate::dictmultiobject::EmptyDictStrategy::cached().switch_to_correct_strategy(obj, key);
        w_dict_store_checked(
            _dict_guard.root(0),
            _dict_guard.root(1),
            _dict_guard.root(2),
        )?;
        return Ok(_dict_guard.root(2));
    }
    if strategy_is(dstrategy, &empty_kwargs_dict_class::VTABLE) {
        crate::dictmultiobject::EmptyKwargsDictStrategy::cached()
            .switch_to_correct_strategy(obj, key);
        w_dict_store_checked(
            _dict_guard.root(0),
            _dict_guard.root(1),
            _dict_guard.root(2),
        )?;
        return Ok(_dict_guard.root(2));
    }
    if strategy_is(dstrategy, &object_dict_class::VTABLE) {
        return w_dict_object_setdefault_checked(obj, key, value);
    }
    if strategy_is(dstrategy, &crate::kwargsdict::kwargs_dict_class::VTABLE) {
        // `kwargsdict.py KwargsDictStrategy.setdefault`: exact text
        // keys stay in the parallel arrays; every other key first switches
        // to ObjectDictStrategy and then calls `w_dict.setdefault` again.
        // Preserve that re-dispatch through this checked entry point.  Calling
        // the trait method here would reach ObjectDictStrategy's infallible
        // `object_key_for` path after the switch and consume a failing
        // `__hash__` instead of propagating it.
        if crate::is_exact_type(key, &crate::STR_TYPE) {
            let w_result = strategy.setdefault(obj, key, value);
            if take_dict_key_error() {
                return Err(DictKeyError);
            }
            return Ok(w_result);
        }
        switch_or_dict_key_error(strategy, obj)?;
        let obj = _dict_guard.root(0);
        let key = _dict_guard.root(1);
        let value = _dict_guard.root(2);
        return w_dict_setdefault_checked(obj, key, value);
    }
    // `dictmultiobject.py AbstractTypedStrategy.setdefault` and
    // `mapdict.py MapDictStrategy.setdefault`: a key the strategy does not
    // hold switches the dictionary to the object strategy and re-dispatches
    // to `w_dict.setdefault`, which hashes the key once.
    if strategy_is(dstrategy, &bytes_dict_class::VTABLE) && !is_exact_bytes_key(key)
        || strategy_is(dstrategy, &unicode_dict_class::VTABLE)
            && !crate::is_exact_type(key, &crate::STR_TYPE)
        || strategy_is(dstrategy, &int_dict_class::VTABLE) && !crate::listobject::is_plain_int1(key)
        || strategy_is(dstrategy, &crate::identitydict::identity_dict_class::VTABLE)
            && !key_compares_by_identity(key)
        || strategy.strategy_kind() == StrategyKind::Map
            && !crate::is_exact_type(key, &crate::STR_TYPE)
    {
        switch_or_dict_key_error(strategy, obj)?;
        return w_dict_object_setdefault_checked(
            _dict_guard.root(0),
            _dict_guard.root(1),
            _dict_guard.root(2),
        );
    }
    // `dictmultiobject.py AbstractTypedStrategy.setdefault`: a key of the
    // strategy's own type runs the storage's single `setdefault`
    // (`rordereddict.py ll_dict_setdefault`, one `FLAG_STORE` probe).
    let typed = if strategy_is(dstrategy, &bytes_dict_class::VTABLE) {
        Some(w_dict_setdefault_bytes_strategy(obj, key, value))
    } else if strategy_is(dstrategy, &unicode_dict_class::VTABLE) {
        Some(w_dict_setdefault_unicode_strategy(obj, key, value))
    } else if strategy_is(dstrategy, &int_dict_class::VTABLE) {
        Some(w_dict_setdefault_int_strategy(obj, key, value))
    } else if strategy_is(dstrategy, &crate::identitydict::identity_dict_class::VTABLE) {
        Some(crate::identitydict::w_dict_setdefault_identity_strategy(
            obj, key, value,
        ))
    } else {
        None
    };
    if let Some(existing) = typed {
        // `ll_dict_setdefault` raises MemoryError when the insert fails.
        if existing.is_none() && crate::gc_hook::gc_alloc_failed_pending() {
            return Err(DictKeyError);
        }
        // `return w_default` reads the livevar `pop_roots` reloaded.
        return Ok(existing.unwrap_or_else(|| _dict_guard.root(2)));
    }
    // `classdict.py ClassDictStrategy.setdefault`, and
    // `mapdict.py MapDictStrategy.setdefault` for a str key, are `getitem`
    // followed by `setitem`.  Run the checked pair: the infallible spellings
    // would consume a failing `__hash__`.  The lookup can run a probing
    // `__eq__`, so the three by-value words are slotted and read back after
    // it.
    let roots = crate::gc_roots::push_roots();
    let dict_slot = roots.publish(&[obj, key, value]);
    if let Some(existing) = w_dict_lookup_checked(obj, key)? {
        return Ok(existing);
    }
    w_dict_store_checked(
        roots.get(dict_slot),
        roots.get(dict_slot + 1),
        roots.get(dict_slot + 2),
    )?;
    // `DictStrategy.setdefault` `return w_value` after `setitem`
    // (`dictmultiobject.py`); `setitem` is a collecting malloc, so the
    // default is `pop_roots` (`framework.py`).
    Ok(roots.get(dict_slot + 2))
}

/// `dictmultiobject.py AbstractTypedStrategy.setdefault` for
/// `ObjectDictStrategy`, shared by a regular dict and a module dict that has
/// switched (`celldict.py ModuleDictStrategy.setdefault` re-dispatches through
/// `w_dict.setdefault` after `switch_to_object_strategy`).
/// `W_ModuleDictObject` shares the `dstorage` / `keys_version` prefix with
/// `W_DictObject`, so the probe and the insert below reach the live table for
/// both.
///
/// # Safety
/// `obj` is an object-strategy `W_DictObject` or `W_ModuleDictObject`;
/// `key` and `value` are valid PyObjectRef.
unsafe fn w_dict_object_setdefault_checked(
    obj: PyObjectRef,
    key: PyObjectRef,
    value: PyObjectRef,
) -> Result<PyObjectRef, DictKeyError> {
    lock_dict_refs!(_dict_guard, obj, key; value);
    // `AbstractTypedStrategy.setdefault` (`dictmultiobject.py`) runs
    // `r_dict.setdefault`, a single bucket probe that returns the occupied
    // value or fills the vacant slot.  Run that probe callback-free; a
    // comparison the builtin ladder cannot settle withholds the insert and
    // re-runs the probe over `scan_dict_key_reentrant`.  The key's `__hash__`
    // can collect, so the dictionary and the default are read back after it.
    let (object_key, hash) = object_key_for_checked(object_dict_table(obj), key)?;
    let obj = _dict_guard.root(0);
    let value = _dict_guard.root(2);
    let mut inserted = false;
    if let Some(result) = callback_free_dict_op!({
        let dict = &mut *(obj as *mut W_DictObject);
        let entries = &mut *(dict.dstorage as *mut ObjectDictStorage);
        let index = entries.index_of_with_hash(hash as u64, &object_key);
        if crate::dict_eq_hook::callback_free_probe_broken() {
            None
        } else {
            match index {
                Some(i) => Some(entries.slot_value(i)),
                None => {
                    dict_entries_insert_hashed(entries, hash, object_key.0, value);
                    // `pop_roots`: `w_dict` is a livevar across
                    // `_ll_dict_setitem_lookup_done`.
                    let live_obj = _dict_guard.root(0);
                    dict_write_barrier(live_obj);
                    inserted = true;
                    Some(_dict_guard.root(2))
                }
            }
        }
    }) {
        // `ll_dict_setdefault`: inspect the insert result first; only
        // then `return default`. `w_default` is `pop_roots`.
        let existing = result?;
        if inserted {
            return Ok(_dict_guard.root(2));
        }
        if let Some(existing) = existing {
            return Ok(existing);
        }
        // `Ok(None)` only arises on a broken probe (which surfaces as the
        // outer `None`); fall through to the scan defensively.
    }
    let index = scan_dict_key_reentrant(obj, hash, object_key.0);
    if take_dict_key_error() {
        return Err(DictKeyError);
    }
    let obj = _dict_guard.root(0);
    let key_obj = _dict_guard.root(1);
    let value = _dict_guard.root(2);
    if index >= 0 {
        let dict = &*(obj as *const W_DictObject);
        let entries = &*(dict.dstorage as *const ObjectDictStorage);
        return Ok(entries.slot_value(index as usize));
    }
    crate::dict_eq_hook::begin_callback_free_probe();
    let dict = &mut *(obj as *mut W_DictObject);
    let entries = &mut *(dict.dstorage as *mut ObjectDictStorage);
    dict_entries_insert_hashed(entries, hash, key_obj, value);
    let _ = crate::dict_eq_hook::end_callback_free_probe();
    // `pop_roots`: `w_dict` is a livevar across
    // `_ll_dict_setitem_lookup_done`.
    let live_obj = _dict_guard.root(0);
    dict_write_barrier(live_obj);
    Ok(_dict_guard.root(2))
}

/// `dictmultiobject.py DictStrategy.pop` (base) +
/// `:783-787 EmptyDictStrategy.pop` +
/// Whether popping `key` moves the dictionary to the object strategy first —
/// the third arm of `AbstractTypedStrategy.pop`
/// (`dictmultiobject.py`), and the one that hashes the key.
///
/// # Safety
/// `key` must be a valid PyObjectRef.
unsafe fn pop_switches_to_object_strategy(strategy: &DictStrategy, key: PyObjectRef) -> bool {
    if strategy_is(strategy, &bytes_dict_class::VTABLE) {
        return !is_exact_bytes_key(key) && !_never_equal_to_string(key);
    }
    if strategy_is(strategy, &unicode_dict_class::VTABLE) {
        return !crate::is_exact_type(key, &crate::STR_TYPE) && !_never_equal_to_string(key);
    }
    if strategy_is(strategy, &int_dict_class::VTABLE) {
        return !crate::listobject::is_plain_int1(key) && !_never_equal_to_int(key);
    }
    false
}

/// `:1123-1138 AbstractTypedStrategy.pop` — strategy-dispatched pop.
///
/// `EmptyDictStrategy.pop` does NOT hash the key
/// (`:783-787` returns default / raises KeyError directly).
///
/// Returns `Ok(Some(value))` on hit, `Ok(None)` on miss (caller
/// handles default/KeyError), or `Err(DictKeyError)` on hash error.
///
/// # Safety
/// `obj`, `key` must be valid PyObjectRef.
pub unsafe fn w_dict_pop_checked(
    obj: PyObjectRef,
    key: PyObjectRef,
) -> Result<Option<PyObjectRef>, DictKeyError> {
    lock_dict_refs!(_dict_guard, obj, key);
    if is_module_dict(obj) {
        match w_module_dict_lookup_inner_checked(obj, key)? {
            Some(val) => {
                let _roots = crate::gc_roots::push_roots();
                let val_slot = crate::gc_roots::shadow_stack_len();
                let _ = crate::gc_roots::pin_root(val);
                w_module_dict_delitem_inner_checked(_dict_guard.root(0), _dict_guard.root(1))?;
                Ok(Some(crate::gc_roots::shadow_stack_get(val_slot)))
            }
            None => Ok(None),
        }
    } else {
        let mut dstrategy = (*(obj as *const W_DictObject)).dstrategy;
        let mut strategy = dstrategy;
        // `AbstractTypedStrategy.pop` (`dictmultiobject.py`): a key
        // of the wrong type that could still compare equal moves the
        // dictionary to the object strategy and pops there, and that pop is
        // what hashes the key.  The typed strategies reach the same place
        // through their own `getitem`, which goes by way of the infallible
        // lookup and so swallows the hash error a caller of this is asking
        // for; making the move here keeps it.
        let _roots = crate::gc_roots::push_roots();
        let (mut obj, mut key) = (obj, key);
        if pop_switches_to_object_strategy(dstrategy, key) {
            let obj_slot = crate::gc_roots::pin_roots(&[obj, key]);
            switch_or_dict_key_error(strategy, obj)?;
            obj = crate::gc_roots::shadow_stack_get(obj_slot);
            key = crate::gc_roots::shadow_stack_get(obj_slot + 1);
            dstrategy = (*(obj as *const W_DictObject)).dstrategy;
            strategy = dstrategy;
        }
        if strategy_is(dstrategy, &object_dict_class::VTABLE) {
            // `AbstractTypedStrategy.pop` (`dictmultiobject.py`) performs
            // one r_dict lookup followed by removal.  Run that probe
            // callback-free; a comparison the builtin ladder cannot settle
            // withholds the removal and re-runs it over
            // `scan_dict_key_reentrant`.
            let (object_key, hash) = object_key_for_checked(object_dict_table(obj), key)?;
            let obj = _dict_guard.root(0);
            if let Some(result) = callback_free_dict_op!({
                let dict = &mut *(obj as *mut W_DictObject);
                let entries = &mut *(dict.dstorage as *mut ObjectDictStorage);
                let index = entries.index_of_with_hash(hash as u64, &object_key);
                if crate::dict_eq_hook::callback_free_probe_broken() {
                    None
                } else {
                    match index {
                        Some(i) => {
                            let removed = entries.remove_slot(i).unwrap().1;
                            w_dict_bump_keys_version(obj);
                            Some(removed)
                        }
                        None => None,
                    }
                }
            }) {
                return result;
            }
            let index = scan_dict_key_reentrant(obj, hash, object_key.0);
            if take_dict_key_error() {
                return Err(DictKeyError);
            }
            let obj = _dict_guard.root(0);
            if index >= 0 {
                let dict = &mut *(obj as *mut W_DictObject);
                let entries = &mut *(dict.dstorage as *mut ObjectDictStorage);
                let removed = entries.remove_slot(index as usize).unwrap().1;
                w_dict_bump_keys_version(obj);
                return Ok(Some(removed));
            }
            return Ok(None);
        }
        match strategy.pop(obj, key, None) {
            Ok(val) => {
                if take_dict_key_error() {
                    return Err(DictKeyError);
                }
                Ok(Some(val))
            }
            Err(DictPopError) => {
                if take_dict_key_error() {
                    return Err(DictKeyError);
                }
                Ok(None)
            }
        }
    }
}

/// Internal helper: `ObjectDictStrategy::setitem` body for pyre's
/// W_DictObject — walks the dstorage Vec by `dict_keys_equal`,
/// updates the matching entry or pushes a new one, fires the GC
/// write barrier. Called only from the strategy
/// trait impl to avoid recursion through `w_dict_store`.
///
/// # Safety
/// `obj` must point to a valid `W_DictObject`.
pub unsafe fn w_dict_store_object_strategy(obj: PyObjectRef, key: PyObjectRef, value: PyObjectRef) {
    lock_dict_refs!(_dict_guard, obj, key, value);
    let _ = w_dict_store_object_strategy_checked(obj, key, value);
}

/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_dict_store_object_strategy_checked(
    obj: PyObjectRef,
    key: PyObjectRef,
    value: PyObjectRef,
) -> Result<(), DictKeyError> {
    lock_dict_refs!(_dict_guard, obj, key, value);
    w_dict_store_object_strategy_checked_inner(obj, key, value, 0, 0)
}

/// Callback-free half of `ll_dict_setitem` (`rordereddict.py`
/// `_ll_dict_setitem_lookup_done`).
///
/// Returns `0` when the entry was written, `1` when a comparison left the
/// builtin ladder and the caller must rerun through
/// [`w_dict_object_setitem_reentrant`], and `-1` when `__eq__` raised or
/// the insert failed. The concrete exception stays in the pending dict-key slot.
/// `hash` is the digest of `key`.
///
/// The table probe is residual (`@jit.dont_look_inside`, `rlib/jit.py`): the
/// entry array and the `ObjectKey` pair stay inside this leaf, and the
/// caller's store only sees a word. Parameters are `*mut PyObject` so the
/// word-ABI trampoline is emitted.
///
/// # Safety
/// `obj` must point to a valid `W_DictObject`. `hash` is the digest of `key`.
#[majit_macros::dont_look_inside]
pub unsafe fn w_dict_object_setitem_callback_free(
    obj: *mut PyObject,
    key: *mut PyObject,
    hash: i64,
    value: *mut PyObject,
) -> i64 {
    debug_assert!(!value.is_null(), "w_dict_store_object_strategy: null value");
    // framework.py gct_direct_call: publish all three livevars together.
    // Even pin_roots can collect while normalizing the published run.
    let roots = crate::gc_roots::push_roots();
    let obj_slot = roots.pin_roots(&[obj, key, value]);
    let key_slot = obj_slot + 1;
    let value_slot = obj_slot + 2;
    let _dict_lock = w_dict_lock(roots.get(obj_slot));
    if let Some(result) = callback_free_dict_op!({
        let table = object_dict_table(roots.get(obj_slot));
        let index = (*table).index_of_with_hash(hash as u64, &RootedObjectKey { slot: key_slot });
        if !crate::dict_eq_hook::callback_free_probe_broken() {
            let obj = roots.get(obj_slot);
            let value = roots.get(value_slot);
            let dict = &mut *(obj as *mut W_DictObject);
            let entries = &mut *(dict.dstorage as *mut ObjectDictStorage);
            match index {
                Some(i) => {
                    *entries.get_slot_mut(i).unwrap().1 = value;
                    dict_write_barrier(obj);
                }
                None => {
                    dict_entries_insert_hashed(entries, hash, roots.get(key_slot), value);
                    // `pop_roots`: `w_dict` is a livevar across
                    // `_ll_dict_setitem_lookup_done`.
                    let live_obj = roots.get(obj_slot);
                    dict_write_barrier(live_obj);
                }
            }
        }
    }) {
        return match result {
            Ok(()) => 0,
            Err(_) => -1,
        };
    }
    1
}

/// Reentrant half of `ll_dict_setitem`: [`scan_dict_key_reentrant`] then the
/// overwrite or the callback-free placement insert. Same status word as
/// [`w_dict_object_setitem_callback_free`], except `1` is not returned — the
/// scan already decided equality. The scan result is one `Signed`.
///
/// # Safety
/// `obj` must point to a valid `W_DictObject`, and `hash` must be the digest
/// already computed for `key`.
#[majit_macros::dont_look_inside]
pub unsafe fn w_dict_object_setitem_reentrant(
    obj: *mut PyObject,
    key: *mut PyObject,
    hash: i64,
    value: *mut PyObject,
) -> i64 {
    lock_dict_refs!(_dict_guard, obj, key; value);
    let index = scan_dict_key_reentrant(obj, hash, key);
    if take_dict_key_error() {
        return -1;
    }
    let obj = _dict_guard.root(0);
    let key = _dict_guard.root(1);
    let value = _dict_guard.root(2);
    if index >= 0 {
        let dict = &mut *(obj as *mut W_DictObject);
        let entries = &mut *(dict.dstorage as *mut ObjectDictStorage);
        *entries.get_slot_mut(index as usize).unwrap().1 = value;
        dict_write_barrier(obj);
    } else {
        crate::dict_eq_hook::begin_callback_free_probe();
        let dict = &mut *(obj as *mut W_DictObject);
        let entries = &mut *(dict.dstorage as *mut ObjectDictStorage);
        dict_entries_insert_hashed(entries, hash, key, value);
        let _ = crate::dict_eq_hook::end_callback_free_probe();
        // `pop_roots`: `w_dict` is a livevar across
        // `_ll_dict_setitem_lookup_done`.
        let live_obj = _dict_guard.root(0);
        dict_write_barrier(live_obj);
    }
    0
}

unsafe fn w_dict_store_object_strategy_checked_inner(
    obj: PyObjectRef,
    key: PyObjectRef,
    value: PyObjectRef,
    hash: i64,
    hash_known: i64,
) -> Result<(), DictKeyError> {
    debug_assert!(!value.is_null(), "w_dict_store_object_strategy: null value");
    // `ll_dict_setitem`: `d.keyhash(key)`, then one callback-free bucket
    // scan, then the paranoia restart when a comparison leaves the builtin
    // ladder. Both probes are residual leaves; this function only branches
    // on the status word.
    // The digest arrives as a word. Matching `Option<i64>` is a classdef-less
    // `__pos_0` read, which phase A cannot lower.
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::pin_roots(&[obj, key, value]);
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let key = crate::gc_roots::shadow_stack_get(obj_slot + 1);
    let hash = if hash_known != 0 {
        hash
    } else {
        let (_, hash) = object_key_for_checked(object_dict_table(obj), key)?;
        hash
    };
    // `d.keyhash(key)` can run `__hash__` and collect.
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let key = crate::gc_roots::shadow_stack_get(obj_slot + 1);
    let value = crate::gc_roots::shadow_stack_get(obj_slot + 2);
    let probed = w_dict_object_setitem_callback_free(obj, key, hash, value);
    if probed < 0 {
        return Err(DictKeyError);
    }
    if probed == 0 {
        return Ok(());
    }
    // The probe can collect; the reentrant step reads the words back.
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let key = crate::gc_roots::shadow_stack_get(obj_slot + 1);
    let value = crate::gc_roots::shadow_stack_get(obj_slot + 2);
    if w_dict_object_setitem_reentrant(obj, key, hash, value) < 0 {
        return Err(DictKeyError);
    }
    Ok(())
}

/// Object-strategy `ll_dict_setitem` for a module dict: the same residual
/// split as [`w_dict_store_object_strategy_checked_inner`]. `W_ModuleDictObject`
/// shares the `dstorage` / `keys_version` prefix with `W_DictObject`, so the
/// object-strategy leaves write the live table. A key's `__eq__` that grows
/// or clears the table must not keep the probe's index (`ll_dict_lookup`
/// `d.paranoia`).
///
/// # Safety
/// `obj` is an object-strategy `W_ModuleDictObject`. `hash` is `object_key_for`
/// of `key`.
unsafe fn w_module_dict_object_setitem_hashed(
    obj: PyObjectRef,
    key: PyObjectRef,
    hash: i64,
    value: PyObjectRef,
) -> i64 {
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::pin_roots(&[obj, key, value]);
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let key = crate::gc_roots::shadow_stack_get(obj_slot + 1);
    let value = crate::gc_roots::shadow_stack_get(obj_slot + 2);
    let probed = w_dict_object_setitem_callback_free(obj, key, hash, value);
    if probed < 0 {
        return -1;
    }
    if probed == 0 {
        return 0;
    }
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let key = crate::gc_roots::shadow_stack_get(obj_slot + 1);
    let value = crate::gc_roots::shadow_stack_get(obj_slot + 2);
    w_dict_object_setitem_reentrant(obj, key, hash, value)
}

/// Internal helper: `ModuleDictStrategy::setitem` body for pyre's
/// W_ModuleDictObject — `celldict.py`:
///   * str keys on a fresh ModuleDictStrategy → `setitem_str`
///   * non-str keys OR already-promoted → `switch_to_object_strategy`
///     and write into the unified dstorage Vec.
///     Called only from the strategy trait impl to avoid recursion
///     through `w_dict_store`.
///
/// # Safety
/// `obj` must point to a valid `W_ModuleDictObject`.
pub unsafe fn w_module_dict_store_inner(obj: PyObjectRef, key: PyObjectRef, value: PyObjectRef) {
    lock_dict_refs!(_module_guard, obj, key, value);
    // Prebuilt-family store (see `w_module_dict_setitem_str_internal`).
    crate::gc_roots::mark_prebuilt_roots_dirty();
    if !w_module_dict_is_object_strategy(obj) && try_unwrap_key(key).is_some() {
        return w_module_dict_setitem_str_storage(
            obj,
            crate::unicodeobject::w_str_storage(key),
            value,
        );
    }
    if !w_module_dict_is_object_strategy(obj) {
        w_module_dict_switch_to_object_strategy(obj);
    }
    // The strategy switch allocates and the key's `__hash__` runs Python:
    // hash the reloaded key first, then reload the dict and the value.
    let (_, hash) = object_key_for(
        object_dict_table(_module_guard.root(0)),
        _module_guard.root(1),
    );
    let _ = w_module_dict_object_setitem_hashed(
        _module_guard.root(0),
        _module_guard.root(1),
        hash,
        _module_guard.root(2),
    );
}

/// Object-strategy `ll_dict_setitem` for a module dict that has already
/// switched. Returns `0` on success and `-1` when `__hash__` or `__eq__`
/// raised. The table probe is the regular-dict residual split
/// (`w_dict_object_setitem_callback_free` / `w_dict_object_setitem_reentrant`).
///
/// # Safety
/// `obj` must point to a valid object-strategy `W_ModuleDictObject`.
#[majit_macros::dont_look_inside]
pub unsafe fn w_module_dict_store_object_key(
    obj: *mut PyObject,
    key: *mut PyObject,
    value: *mut PyObject,
) -> i64 {
    lock_dict_refs!(_leaf_guard, obj, key; value);
    let hash = match object_key_for_checked(object_dict_table(obj), key) {
        Ok((_, hash)) => hash,
        Err(_) => return -1,
    };
    // `__hash__` may have run a moving collection.
    w_module_dict_object_setitem_hashed(
        _leaf_guard.root(0),
        _leaf_guard.root(1),
        hash,
        _leaf_guard.root(2),
    )
}

/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_module_dict_store_inner_checked(
    obj: PyObjectRef,
    key: PyObjectRef,
    value: PyObjectRef,
) -> Result<(), DictKeyError> {
    lock_dict_refs!(_module_guard, obj, key, value);
    // `celldict.py` `ModuleDictStrategy.setitem_str` stays in this graph.
    // A non-str key promotes, then one object-strategy `ll_dict_setitem`.
    if !w_module_dict_is_object_strategy(obj) && try_unwrap_key(key).is_some() {
        w_module_dict_setitem_str_storage(obj, crate::unicodeobject::w_str_storage(key), value);
        // `celldict.py setitem_str` raises MemoryError from the key's STR
        // allocation; the caller fetches it (`take_pending_dict_key_error`).
        if crate::gc_hook::gc_alloc_failed_pending() {
            return Err(DictKeyError);
        }
        return Ok(());
    }
    if !w_module_dict_is_object_strategy(obj) {
        w_module_dict_switch_to_object_strategy(obj);
    }
    let obj = _module_guard.root(0);
    let key = _module_guard.root(1);
    let value = _module_guard.root(2);
    if w_module_dict_store_object_key(obj, key, value) < 0 {
        return Err(DictKeyError);
    }
    Ok(())
}

/// True only for a regular `W_DictObject` on EmptyDictStrategy.
/// `W_ModuleDictObject` also surfaces as a
/// Python `dict`, but it has a different Rust layout and must take the
/// polymorphic item-loop path.
///
/// Mirrors the destination test in `dictmultiobject.py update1_dict_dict`.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_dict_is_regular_empty(obj: PyObjectRef) -> bool {
    if is_module_dict(obj) {
        return false;
    }
    let dict = &*(obj as *const W_DictObject);
    dict.dstrategy.strategy_kind() == crate::dictmultiobject::StrategyKind::Empty
}

/// Adopt a freshly copied regular-dict storage into an empty regular
/// destination for `dict.update(dict)`'s PyPy fast path.
///
/// PyPy `update1_dict_dict` performs:
/// `w_copy = w_data.get_strategy().copy(w_data); w_dict.set_strategy(...);
/// w_dict.dstorage = w_copy.dstorage`.  Empty dest storage is
/// `erased(None)`; this helper installs the copy's strategy/storage
/// and fires the explicit GC write barrier that RPython field stores
/// would get from the GC.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_dict_adopt_regular_copy_for_empty_update(dst: PyObjectRef, w_copy: PyObjectRef) {
    debug_assert!(!is_module_dict(dst));
    debug_assert!(!is_module_dict(w_copy));
    lock_dict_refs!(_dict_guard, dst, w_copy);

    let dst_dict = &mut *(dst as *mut W_DictObject);
    let copy_dict = &*(w_copy as *const W_DictObject);
    let old_dstorage = dst_dict.dstorage;

    // PyPy aliases the GC storage pointer here:
    // `w_dict.dstorage = w_copy.dstorage`.  The storage box is an independent
    // GC object, not memory owned by `w_copy`, so both dicts must keep tracing
    // it until the consumed temporary is swept.  Clearing the temporary's
    // field would leave a live W_DictObject whose strategy cannot trace its
    // null storage during that same collection. `setfield_gc` records the
    // old-to-young edge on `dst`.
    install_dict_storage(dst, copy_dict.dstorage, copy_dict.dstrategy);

    // Empty dest storage is `erased(None)`.  The off-GC side-table case
    // is freed via the shared guarded helper.
    dealloc_offgc_object_dict_storage(old_dstorage);
}

/// Get a value by int key (convenience wrapper).  Wraps the raw i64
/// into a `W_IntObject` and dispatches through `w_dict_lookup` so the
/// strategy-slot path applies uniformly to W_DictObject and
/// W_ModuleDictObject.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_dict_getitem(obj: PyObjectRef, key: i64) -> Option<PyObjectRef> {
    w_dict_lookup(obj, crate::w_int_new(key))
}

/// Set a value by int key (convenience wrapper).
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_dict_setitem(obj: PyObjectRef, key: i64, value: PyObjectRef) {
    w_dict_store(obj, crate::w_int_new(key), value)
}

/// `pypy/objspace/std/dictmultiobject.py W_DictMultiObject.getitem_str`
/// — `w_dict.get_strategy().getitem_str(w_dict, key)`.  Dispatches
/// through the polymorphic strategy slot so module dicts go through
/// `ModuleDictStrategy::getitem_str` and regular dicts through
/// `ObjectDictStrategy::getitem_str`.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_dict_getitem_str(obj: PyObjectRef, key: &str) -> Option<PyObjectRef> {
    w_dict_getitem_str_hashed(obj, key, 0)
}

/// Interned-str map get: `typeobject.py _getdictvalue_no_unwrapping`
/// `self.dict_w.get(attr)` and `lib_obj.py _get_attr_elidable`
/// `self.dict_w[attr]`.
///
/// Both maps are interned-str (`W_TypeObject.dict_w`, `W_LibObject.dict_w`).
/// The probe reads the Unicode or Object table by str WTF-8 bytes and never
/// dispatches through `getitem` / `w_dict_lookup`, so the `@elidable`
/// `_pure_getdictvalue_no_unwrapping` / `_get_attr_elidable` graphs cannot
/// reach table `ll_keyeq_custom`.
///
/// # Safety
/// `obj` must be an interned-str `W_DictObject` (`W_TypeObject.dict` or
/// `W_LibObject.dict_w`).
pub unsafe fn w_type_dict_getitem_bytes(obj: PyObjectRef, key: &[u8]) -> Option<PyObjectRef> {
    if obj.is_null() {
        return None;
    }
    if crate::gil_ready::gil_disabled_word() != 0 {
        return w_type_dict_getitem_bytes_without_lock(obj, key);
    }
    // A lock wait can collect, and the callers hold unrooted references across this read.
    root_dict_refs!(_dict_guard, obj);
    let dict = &*(obj as *const W_DictObject);
    match dict.dstrategy.strategy_kind() {
        StrategyKind::Unicode => unicode_type_dict_entries_get(w_dict_unicode_storage(obj), key),
        StrategyKind::Object => type_dict_entries_get(w_dict_object_storage(obj), key),
        _ => None,
    }
}

/// [`w_type_dict_getitem_bytes`] while other threads may write. The table of a
/// type namespace keeps its structure once it is published
/// ([`w_type_dict_setitem_wtf8`]), so the probe needs no lock.
///
/// # Safety
/// `obj` must be a type namespace `W_DictObject`.
#[majit_macros::dont_look_inside_cannot_raise]
pub unsafe fn w_type_dict_getitem_bytes_without_lock(
    obj: PyObjectRef,
    key: &[u8],
) -> Option<PyObjectRef> {
    let (strategy, d) = load_dict_storage_pair(obj);
    match strategy.strategy_kind() {
        StrategyKind::Unicode => {
            unicode_type_dict_entries_get(&*(d as *const UnicodeDictStorage), key)
        }
        StrategyKind::Object => type_dict_entries_get(&*(d as *const ObjectDictStorage), key),
        _ => None,
    }
}

/// Store into a type namespace, which [`w_type_dict_getitem_bytes`] reads
/// without a lock while the GIL is disabled.
///
/// # Safety
/// `w_dict` must be a type namespace `W_DictObject`.
pub unsafe fn w_type_dict_setitem_wtf8(
    w_dict: PyObjectRef,
    name: &rustpython_wtf8::Wtf8,
    w_value: PyObjectRef,
) {
    if crate::gil_ready::gil_disabled_word() != 0 {
        w_type_dict_setitem_beside_readers(w_dict, name, w_value);
    } else {
        w_dict_setitem_wtf8_no_proxy(w_dict, name, w_value);
    }
}

/// Delete a name from a type namespace. Returns whether it was present.
///
/// # Safety
/// `w_dict` must be a type namespace `W_DictObject`.
pub unsafe fn w_type_dict_delitem_wtf8(w_dict: PyObjectRef, name: &rustpython_wtf8::Wtf8) -> bool {
    if crate::gil_ready::gil_disabled_word() != 0 {
        w_type_dict_delitem_beside_readers(w_dict, name)
    } else {
        w_dict_delitem_wtf8_no_proxy(w_dict, name)
    }
}

/// Clear a type namespace.
///
/// # Safety
/// `w_dict` must be a type namespace `W_DictObject`.
pub unsafe fn w_type_dict_clear(w_dict: PyObjectRef) {
    if crate::gil_ready::gil_disabled_word() != 0 {
        w_type_dict_clear_beside_readers(w_dict);
    } else {
        w_dict_get_strategy(w_dict).clear(w_dict);
    }
}

/// A new name goes into a copy, whose table then replaces the one readers
/// may be probing. The value of a name that is present is one word of that
/// table and is stored in place.
#[majit_macros::dont_look_inside_cannot_raise]
unsafe fn w_type_dict_setitem_beside_readers(
    w_dict: PyObjectRef,
    name: &rustpython_wtf8::Wtf8,
    w_value: PyObjectRef,
) {
    lock_dict_refs!(_dict_guard, w_dict, w_value);
    if w_type_dict_getitem_bytes(w_dict, name.as_bytes()).is_some() {
        // A reader reaches the value through this word alone, so the stores
        // that built the value have to be visible before it.
        fence(Ordering::Release);
        w_dict_setitem_wtf8_no_proxy(w_dict, name, w_value);
        return;
    }
    let copy = w_dict_copy(w_dict);
    if crate::gc_hook::gc_alloc_failed_pending() && copy.is_null() {
        return;
    }
    let roots = crate::gc_roots::push_roots();
    let copy_slot = roots.pin_roots(&[copy]);
    w_dict_setitem_wtf8_no_proxy(roots.get(copy_slot), name, _dict_guard.root(1));
    if crate::gc_hook::gc_alloc_failed_pending() {
        return;
    }
    install_dict_storage_of(_dict_guard.root(0), roots.get(copy_slot));
}

#[majit_macros::dont_look_inside_cannot_raise]
unsafe fn w_type_dict_delitem_beside_readers(
    w_dict: PyObjectRef,
    name: &rustpython_wtf8::Wtf8,
) -> bool {
    lock_dict_refs!(_dict_guard, w_dict);
    if w_type_dict_getitem_bytes(w_dict, name.as_bytes()).is_none() {
        return false;
    }
    let copy = w_dict_copy(w_dict);
    if crate::gc_hook::gc_alloc_failed_pending() && copy.is_null() {
        return false;
    }
    let roots = crate::gc_roots::push_roots();
    let copy_slot = roots.pin_roots(&[copy]);
    w_dict_delitem_wtf8_no_proxy(roots.get(copy_slot), name);
    install_dict_storage_of(_dict_guard.root(0), roots.get(copy_slot));
    w_dict_bump_keys_version(_dict_guard.root(0));
    true
}

#[majit_macros::dont_look_inside_cannot_raise]
unsafe fn w_type_dict_clear_beside_readers(w_dict: PyObjectRef) {
    lock_dict_refs!(_dict_guard, w_dict);
    let copy = w_dict_copy(w_dict);
    if crate::gc_hook::gc_alloc_failed_pending() && copy.is_null() {
        return;
    }
    let roots = crate::gc_roots::push_roots();
    let copy_slot = roots.pin_roots(&[copy]);
    w_dict_get_strategy(roots.get(copy_slot)).clear(roots.get(copy_slot));
    install_dict_storage_of(_dict_guard.root(0), roots.get(copy_slot));
    w_dict_bump_keys_version(_dict_guard.root(0));
}

/// Give `w_dict` the table and the strategy of `w_other`, a dict that no
/// other thread has seen.
///
/// # Safety
/// Both must be valid `W_DictObject`s; the caller holds the lock of `w_dict`.
pub unsafe fn install_dict_storage_of(w_dict: PyObjectRef, w_other: PyObjectRef) {
    let other = &*(w_other as *const W_DictObject);
    install_dict_storage(w_dict, other.dstorage, other.dstrategy);
}

/// [`w_dict_getitem_str`] for a caller that already holds `key`'s digest —
/// [`crate::unicodeobject::w_str_hash_memoized`] on the string object `key` was
/// borrowed from (`rstr.py ll_strhash`).  Zero leaves the strategy to
/// hash the borrowed bytes, which is what every other caller gets.
///
/// # Safety
/// Same as [`w_dict_getitem_str`].
pub unsafe fn w_dict_getitem_str_hashed(
    obj: PyObjectRef,
    key: &str,
    hash: i64,
) -> Option<PyObjectRef> {
    w_dict_getitem_wtf8_hashed(obj, rustpython_wtf8::Wtf8::new(key), hash)
}

/// [`w_dict_getitem_str_hashed`] for a WTF-8 key.
///
/// # Safety
/// Same as [`w_dict_getitem_str`].
pub unsafe fn w_dict_getitem_wtf8_hashed(
    obj: PyObjectRef,
    key: &rustpython_wtf8::Wtf8,
    hash: i64,
) -> Option<PyObjectRef> {
    let _dict_guard = unsafe { DictOperationGuard::new(obj, &[]) };
    let key = crate::unicodeobject::prebuilt_wtf8_storage(key);
    let _dict_lock = unsafe { w_dict_lock(_dict_guard.root(0)) };
    let obj = _dict_guard.root(0);
    nullable_to_option(w_dict_get_strategy(obj).getitem_str_hashed(obj, key, hash))
}

/// `W_DictMultiObject.getitem_str` for a wrapped name:
/// `self.get_strategy().getitem_str(self, key)`, where `key` is the `STR` of
/// the name (`W_UnicodeObject._utf8`), a lone surrogate included.
/// Let the tracer follow the strategy's class table down to the lookup
/// trampoline (`rordereddict.py ll_call_lookup_function`).
///
/// # Safety
/// The caller roots the dict and exact string across strategy dispatch,
/// as `StdObjSpace.finditem_str` does in `finditem_str_named`.
pub unsafe fn w_dict_getitem_str_hashed_w(
    obj: PyObjectRef,
    key: PyObjectRef,
    hash: i64,
) -> PyObjectRef {
    if obj.is_null() || key.is_null() {
        return crate::pyobject::PY_NULL;
    }
    w_dict_get_strategy(obj).getitem_str_hashed(obj, crate::unicodeobject::w_str_storage(key), hash)
}

/// Error-propagating sibling of [`w_dict_getitem_str`], the str-keyed
/// counterpart of [`w_dict_lookup_checked`].
///
/// A borrowed-`&str` probe still runs `dict_keys_equal` against whatever the
/// bucket holds, so a stored non-string key whose hash collides can reach a
/// user `__eq__`.  When that raises, the callback pair records the error and
/// reports "not equal", which `Option` alone renders as an ordinary miss —
/// a name lookup would then continue as though the name were absent.  Drain
/// the flag so the caller can surface the exception instead.
///
/// # Safety
/// `obj` must point to a valid dict.
pub unsafe fn w_dict_getitem_str_checked(
    obj: PyObjectRef,
    key: &str,
) -> Result<Option<PyObjectRef>, DictKeyError> {
    w_dict_getitem_str_checked_hashed(obj, key, 0)
}

/// [`w_dict_getitem_str_checked`] for a caller that already holds `key`'s
/// digest, as [`w_dict_getitem_str_hashed`] takes it.
///
/// # Safety
/// `obj` must point to a valid dict.
pub unsafe fn w_dict_getitem_str_checked_hashed(
    obj: PyObjectRef,
    key: &str,
    hash: i64,
) -> Result<Option<PyObjectRef>, DictKeyError> {
    let hit = w_dict_getitem_str_hashed(obj, key, hash);
    if take_dict_key_error() {
        return Err(DictKeyError);
    }
    Ok(hit)
}

/// [`w_dict_getitem_str_checked_hashed`] over a wrapped name.
///
/// # Safety
/// Same as [`w_dict_getitem_str_hashed_w`].
pub unsafe fn w_dict_getitem_str_checked_hashed_w(
    obj: PyObjectRef,
    key: PyObjectRef,
    hash: i64,
) -> Result<Option<PyObjectRef>, DictKeyError> {
    let hit = w_dict_getitem_str_hashed_w(obj, key, hash);
    if take_dict_key_error() {
        return Err(DictKeyError);
    }
    if hit.is_null() {
        Ok(None)
    } else {
        Ok(Some(hit))
    }
}

/// Internal helper for `ObjectDictStrategy::getitem_str`. Kept as a free
/// function so the strategy trait impl can share the rstr `STR` key lookup.
///
/// # Safety
/// `obj` must point to a valid `W_DictObject`.  The sole caller is
/// `ObjectDictStrategy::getitem_str`, which only fires when the
/// receiver's `dstrategy` slot is `ObjectDictStrategy`; module
/// dicts route through `ModuleDictStrategy::getitem_str` →
/// `w_module_dict_getitem_str` instead.
pub unsafe fn w_dict_getitem_str_object_strategy(
    obj: PyObjectRef,
    key: *mut Utf8Str,
) -> Option<PyObjectRef> {
    w_dict_getitem_str_object_strategy_hashed(obj, key, 0)
}

/// [`w_dict_getitem_str_object_strategy`] for a caller that already holds
/// `key`'s digest (`rstr.py ll_strhash`).
///
/// Probe the rstr `STR` key through `dict_entries_get_str` under
/// `callback_free_dict_op!`. A comparison that needs user `__eq__` discards
/// that answer and redoes the lookup through `scan_dict_key_reentrant`
/// (`ll_dict_lookup` paranoia restart). `AbstractTypedStrategy.getitem_str`
/// is `self.getitem(w_dict, self.space.newtext(key))`.
///
/// # Safety
/// Same as [`w_dict_getitem_str_object_strategy`].
pub unsafe fn w_dict_getitem_str_object_strategy_hashed(
    obj: PyObjectRef,
    key: *mut Utf8Str,
    hash: i64,
) -> Option<PyObjectRef> {
    lock_dict_refs!(_dict_guard, obj);
    if let Some(result) = callback_free_dict_op!({
        let dict = &*(obj as *const W_DictObject);
        let entries = &*(dict.dstorage as *const ObjectDictStorage);
        dict_entries_get_str(entries, key, hash)
    }) {
        return result.unwrap_or(None);
    }
    let _key_roots = crate::gc_roots::push_roots();
    let key_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(key as PyObjectRef);
    let table = object_dict_table(_dict_guard.root(0));
    let wrapped = wrap_str_storage(crate::gc_roots::shadow_stack_get(key_slot) as *mut Utf8Str);
    let (object_key, hash) = object_key_for(table, wrapped);
    let boxed_key = crate::gc_roots::pin_root(object_key.0);
    let obj = _dict_guard.root(0);
    let index = scan_dict_key_reentrant(obj, hash, boxed_key);
    if take_dict_key_error() {
        return None;
    }
    let obj = _dict_guard.root(0);
    if index < 0 {
        None
    } else {
        let dict = &*(obj as *const W_DictObject);
        let entries = &*(dict.dstorage as *const ObjectDictStorage);
        Some(dict_entries_value_at(entries, index as usize))
    }
}

/// Internal helper for `UnicodeDictStrategy::getitem_str`. Kept as a free
/// function so the strategy trait impl can share the borrowed-str lookup.
///
/// `UnicodeDictStrategy` (`dictmultiobject.py`) stores exact-str keys only;
/// this probe uses [`TypeDictLookupKey`] and never `dict_keys_equal`.
///
/// # Safety
/// `obj` must point to a valid `W_DictObject` whose `dstrategy` is
/// `UnicodeDictStrategy`.
pub unsafe fn w_dict_getitem_str_unicode_strategy(
    obj: PyObjectRef,
    key: *mut Utf8Str,
) -> Option<PyObjectRef> {
    w_dict_getitem_str_unicode_strategy_hashed(obj, key, 0)
}

/// [`w_dict_getitem_str_unicode_strategy`] for a caller that already holds
/// `key`'s digest (`rstr.py ll_strhash`).
///
/// # Safety
/// Same as [`w_dict_getitem_str_unicode_strategy`].
pub unsafe fn w_dict_getitem_str_unicode_strategy_hashed(
    obj: PyObjectRef,
    key: *mut Utf8Str,
    hash: i64,
) -> Option<PyObjectRef> {
    dict_entries_get_unicode_str(w_dict_unicode_storage(obj), key, hash)
}

/// `W_DictMultiObject.setitem_str` — `w_dict.get_strategy().setitem_str(w_dict, key, value)`.
/// The module-dict, Unicode-strategy and Map-strategy arms are looked inside through
/// [`w_dict_setitem_str_hashed`]; the remaining strategies residualise
/// through [`w_dict_setitem_str_hashed_generic`].
///
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_dict_setitem_str(obj: PyObjectRef, key: &str, value: PyObjectRef) {
    w_dict_setitem_str_hashed(obj, key, 0, value)
}

/// [`w_dict_setitem_str`] for a caller that already holds `key`'s digest, as
/// [`w_dict_getitem_str_hashed`] takes it.
///
/// The module-dict arm (`is_module_dict && !object_strategy`) is looked
/// inside and reaches `ModuleDictStrategy.setitem_str` via
/// [`w_module_dict_setitem_str`]. `ModuleDictStrategy` has no
/// `setitem_str_hashed` override; the trait default forwards to
/// `setitem_str` and discards `hash`, which this arm matches.
///
/// The Unicode-strategy arm is looked inside the same way
/// [`w_dict_lookup_str_keyed`] isolates `UnicodeDictStrategy`: every
/// comparison that strategy can make is builtin (`unicode_eq` is
/// `W_UnicodeObject.eq_w`, never `space.eq_w`). The generic arm is the
/// remaining strategies, including `ObjectDictStrategy`, and residualises
/// through [`w_dict_setitem_str_hashed_generic`].
///
/// # Safety
/// Same as [`w_dict_setitem_str`].
pub unsafe fn w_dict_setitem_str_hashed(
    obj: PyObjectRef,
    key: &str,
    hash: i64,
    value: PyObjectRef,
) {
    // STORE_NAME / STORE_GLOBAL on a module dict still in
    // `ModuleDictStrategy`. `write_cell` / `VersionTag()` are no-collect
    // nursery births; dicttable reindex can collect
    // (`alloc_typed_items_block`). `_setitem_str_cell_known` pins the
    // value. The generic arm keeps `lock_dict_refs!` because a non-module
    // strategy (and a module dict after `switch_to_object_strategy`) can
    // run user `__eq__` / `__hash__`.
    if is_module_dict(obj) && !w_module_dict_is_object_strategy(obj) {
        let _ = hash;
        w_module_dict_setitem_str_module_strategy(obj, rustpython_wtf8::Wtf8::new(key), value);
        return;
    }
    w_dict_setitem_str_storage_hashed(
        obj,
        crate::unicodeobject::prebuilt_str_storage(key),
        hash,
        value,
    )
}

/// [`w_dict_setitem_str_hashed`] for a caller that holds the `STR` itself:
/// `W_DictMultiObject.setitem_str(key, w_value)`. A new entry keeps `key`.
///
/// # Safety
/// Same as [`w_dict_setitem_str`]; `key` is a live `STR`.
pub unsafe fn w_dict_setitem_str_storage_hashed(
    obj: PyObjectRef,
    key: *mut Utf8Str,
    hash: i64,
    value: PyObjectRef,
) {
    if is_module_dict(obj) && !w_module_dict_is_object_strategy(obj) {
        // `ModuleDictStrategy.setitem_str`: a new entry keeps `key`.
        w_module_dict_setitem_str_storage(obj, key, value);
        return;
    }
    // `UnicodeDictStrategy.setitem_str` (`dictmultiobject.py`): storage is
    // `r_dict(unicode_eq, unicode_hash)`. Look inside this arm so STORE_NAME
    // on a regular str-keyed dict does not residualise the ObjectDictStrategy
    // join through `ll_keyeq_custom` (`hlinvoke` of an unknown family →
    // random_effects, which `do_residual_call` records as CallMayForce and
    // then refuses inside the frameless `store_name_value_w` helper).
    if !is_module_dict(obj) && w_dict_get_strategy(obj).strategy_kind() == StrategyKind::Unicode {
        w_dict_setitem_str_unicode_strategy_hashed(obj, key, hash, value);
        return;
    }
    // `MapDictStrategy.setitem_str` (`mapdict.py`): `w_obj.setdictvalue` on
    // the instance behind the dict. The map lookup compares names, so no user
    // `__eq__` runs.
    if !is_module_dict(obj) && w_dict_get_strategy(obj).strategy_kind() == StrategyKind::Map {
        let key = key as PyObjectRef;
        lock_dict_refs!(_dict_guard, obj, value, key);
        w_dict_get_strategy(obj).setitem_str(obj, key as *mut Utf8Str, value);
        return;
    }
    w_dict_setitem_str_hashed_generic(obj, key, hash, value)
}

/// `UnicodeDictStrategy.setitem_str` / `setitem_str_hashed`.
///
/// Overwrite reuses the stored key; a miss mints `newtext(key)` and stores
/// through [`w_dict_store_unicode_strategy`]
/// (`dictmultiobject.py setitem_str`). The probe is
/// [`TypeDictLookupKey`], matching [`w_dict_getitem_str_unicode_strategy_hashed`].
///
/// # Safety
/// `obj` must point to a live `W_DictObject` on `UnicodeDictStrategy`.
pub unsafe fn w_dict_setitem_str_unicode_strategy_hashed(
    w_dict: PyObjectRef,
    key: *mut Utf8Str,
    hash: i64,
    w_value: PyObjectRef,
) {
    let key = key as PyObjectRef;
    lock_dict_refs!(_dict_guard, w_dict, w_value, key);
    let found = dict_entries_index_of_unicode_str(
        w_dict_unicode_storage(w_dict),
        key as *mut Utf8Str,
        hash,
    );
    match found {
        Some(idx) => {
            let entries = w_dict_unicode_storage_mut(w_dict);
            let key = crate::unicodeobject::utf8_payload_wtf8(key as *mut Utf8Str);
            dict_entries_unicode_setitem_lookup_done(entries, key, w_value, idx);
        }
        None => {
            let w_key = wrap_str_storage(_dict_guard.root(2) as *mut Utf8Str);
            if crate::gc_hook::gc_alloc_failed_pending() && w_key.is_null() {
                return;
            }
            if hash != 0 {
                // The caller's digest is the one `UnicodeKey` hashes to
                // (`rstr.py ll_strhash`), so the new key never hashes its
                // bytes.
                crate::unicodeobject::w_str_set_hash(w_key, hash);
            }
            w_dict_store_unicode_strategy(_dict_guard.root(0), w_key, _dict_guard.root(1));
        }
    };
}

/// Generic (non-module) arm of [`w_dict_setitem_str_storage_hashed`].
///
/// The non-module strategies can run user `__hash__`/`__eq__` and mutate
/// storage under the dict lock.
#[majit_macros::dont_look_inside]
/// # Safety
/// Same as [`w_dict_setitem_str_storage_hashed`].
unsafe fn w_dict_setitem_str_hashed_generic(
    obj: PyObjectRef,
    key: *mut Utf8Str,
    hash: i64,
    value: PyObjectRef,
) {
    let key = key as PyObjectRef;
    lock_dict_refs!(_dict_guard, obj, value, key);
    w_dict_get_strategy(obj).setitem_str_hashed(obj, key as *mut Utf8Str, hash, value)
}

/// Residual of [`w_dict_setitem_str_storage_hashed`] for a wrapped name.
#[majit_macros::dont_look_inside]
pub unsafe fn w_dict_setitem_str_hashed_w(
    obj: PyObjectRef,
    key: PyObjectRef,
    hash: i64,
    value: PyObjectRef,
) {
    if obj.is_null() || key.is_null() {
        return;
    }
    lock_dict_refs!(_dict_guard, obj, value, key);
    w_dict_setitem_str_storage_hashed(obj, crate::unicodeobject::w_str_storage(key), hash, value)
}

/// Compatibility spelling retained until the remaining callers are collapsed.
///
/// # Safety
/// `obj` must point to a valid `W_DictObject`.
pub unsafe fn w_dict_setitem_str_no_proxy(obj: PyObjectRef, key: &str, value: PyObjectRef) {
    w_dict_setitem_str(obj, key, value);
}

/// Compatibility spelling retained until the remaining callers are collapsed.
///
/// # Safety
/// `obj` must point to a valid `W_DictObject`.
pub unsafe fn w_dict_delitem_str_no_proxy(obj: PyObjectRef, key: &str) -> bool {
    w_dict_delitem_str(obj, key)
}

/// WTF-8 keyed equivalent of `space.getitem_str` — `getitem_str` is itself
/// a fast path of `space.getitem`, so a key that is valid UTF-8 takes the str
/// fast path and a lone-surrogate key wraps into a `W_UnicodeObject` and
/// routes through the general `w_dict_lookup` (`space.getitem`).
///
/// The lone-surrogate arm is a requirement, not a tuning choice: the str
/// probe keys an `IndexMap` on `try_hash_str` of the STR, and a name
/// carrying a lone surrogate has no `&str` view to hash — `w_str_get_value`
/// panics on one.  Stored keys are unaffected either way, since the probe
/// compares WTF-8 bytes (`dict_entries_probe_str`) and never takes a `&str`
/// view of an entry.
///
/// # Safety
/// `obj` must point to a valid `W_DictObject`.
/// Whether `key`'s WTF-8 bytes are valid UTF-8 (no lone surrogate).
///
/// Elidable like `rutf8.py` `_check_utf8` and `surrogate_in_utf8`: the answer
/// depends only on the immutable text, so a constant attribute name folds. The
/// `Result<&str, Utf8Error>` that `as_str` returns stays inside the call, which
/// answers one `bool` word. The wtf8-keyed dict adapters branch on this in
/// place of `match key.as_str()`.
#[majit_macros::elidable_cannot_raise]
pub unsafe fn wtf8_key_is_utf8(key: &rustpython_wtf8::Wtf8) -> bool {
    key.as_str().is_ok()
}

/// Reinterpret `key`'s bytes as `&str` without re-validating.
///
/// Only ever called on the branch [`wtf8_key_is_utf8`] already validated, so
/// the reinterpret is infallible.  Folded to identity in
/// `front/mir.rs::wtf8_string_identity_alias` (`&Wtf8` and `&str` share the
/// one immutable string value), so the call disappears and this body is never
/// lifted.
pub unsafe fn wtf8_key_as_str_unchecked(key: &rustpython_wtf8::Wtf8) -> &str {
    core::str::from_utf8_unchecked(key.as_bytes())
}

/// Wrap a lone-surrogate `key` into a `W_UnicodeObject` for the object-keyed
/// slow path.
///
/// Residualised (`dont_look_inside`) as one objectptr call wrapping both
/// `to_wtf8_buf` (external, unliftable) and `w_str_from_wtf8`.  Deliberately
/// not a global `to_wtf8_buf` identity fold: other callers mutate the owned
/// `Wtf8Buf`.
#[majit_macros::dont_look_inside]
pub unsafe fn wtf8_surrogate_key_str_object(key: &rustpython_wtf8::Wtf8) -> PyObjectRef {
    crate::w_str_from_wtf8_managed(key.to_wtf8_buf())
}

pub unsafe fn w_dict_getitem_wtf8(
    obj: PyObjectRef,
    key: &rustpython_wtf8::Wtf8,
) -> Option<PyObjectRef> {
    if wtf8_key_is_utf8(key) {
        w_dict_getitem_str(obj, wtf8_key_as_str_unchecked(key))
    } else {
        let _roots = crate::gc_roots::push_roots();
        let obj_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(obj);
        let w_key = crate::gc_roots::pin_root(wtf8_surrogate_key_str_object(key));
        w_dict_lookup(crate::gc_roots::shadow_stack_get(obj_slot), w_key)
    }
}

/// Fallible sibling of [`w_dict_getitem_wtf8`].
///
/// The probe compares against whatever the bucket holds, so a stored
/// non-string key whose hash collides with `key` can reach a user `__eq__`
/// that raises.  The unchecked spelling reports that as a miss; this one
/// surfaces it, and the caller recovers the concrete exception from the
/// interpreter-side error slot.
///
/// Mirrors the unchecked spelling's dispatch so a valid-UTF-8 key keeps the
/// borrowed-`&str` probe and its `getitem_str` parity — routing every name
/// through [`w_dict_lookup_checked`] instead would wrap a throwaway
/// `W_UnicodeObject` per lookup, which is exactly what
/// `w_dict_getitem_str_object_strategy` exists to avoid.
///
/// The two arms need different checked leaves because only one of them
/// swallows: `w_dict_lookup_object_strategy` (:2668) is
/// `..._checked(..).unwrap_or(None)`, so draining the flag after the
/// unchecked `w_dict_lookup` always reads `false`, while
/// `dict_entries_get_str` (:451) leaves the probe's flag standing for
/// [`w_dict_getitem_str_checked`] to take.  A raising comparison is reachable
/// only from a bucket holding a non-string key, i.e. only under the object
/// strategy — whose `getitem_str` (:6219) is the borrowed probe — so the
/// `&str` arm loses no error.
///
/// # Safety
/// `obj` must point to a valid `W_DictObject`.
pub unsafe fn w_dict_getitem_wtf8_checked(
    obj: PyObjectRef,
    key: &rustpython_wtf8::Wtf8,
) -> Result<Option<PyObjectRef>, DictKeyError> {
    if wtf8_key_is_utf8(key) {
        w_dict_getitem_str_checked(obj, wtf8_key_as_str_unchecked(key))
    } else {
        let _roots = crate::gc_roots::push_roots();
        let obj_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(obj);
        let w_key = crate::gc_roots::pin_root(wtf8_surrogate_key_str_object(key));
        w_dict_lookup_checked(crate::gc_roots::shadow_stack_get(obj_slot), w_key)
    }
}

/// WTF-8 keyed equivalent of `space.setitem_str` — `setitem_str` is itself
/// a fast path of `space.setitem`, so a key that is valid UTF-8 takes the
/// str fast path (keeping an ASCII/Unicode dict on its strategy) and a
/// lone-surrogate key wraps into a `W_UnicodeObject` and routes through the
/// general `w_dict_store` (`space.setitem`).
///
/// # Safety
/// `obj` must point to a valid `W_DictObject`.
pub unsafe fn w_dict_setitem_wtf8(
    obj: PyObjectRef,
    key: &rustpython_wtf8::Wtf8,
    value: PyObjectRef,
) {
    if wtf8_key_is_utf8(key) {
        w_dict_setitem_str(obj, wtf8_key_as_str_unchecked(key), value);
    } else {
        let _roots = crate::gc_roots::push_roots();
        let obj_slot = crate::gc_roots::pin_roots(&[obj, value]);
        let w_key = crate::gc_roots::pin_root(wtf8_surrogate_key_str_object(key));
        w_dict_store(
            crate::gc_roots::shadow_stack_get(obj_slot),
            w_key,
            crate::gc_roots::shadow_stack_get(obj_slot + 1),
        );
    }
}

/// Compatibility spelling retained until the remaining callers are collapsed.
///
/// # Safety
/// `obj` must point to a valid `W_DictObject` or `W_ModuleDictObject`.
pub unsafe fn w_dict_setitem_wtf8_no_proxy(
    obj: PyObjectRef,
    key: &rustpython_wtf8::Wtf8,
    value: PyObjectRef,
) {
    w_dict_setitem_wtf8(obj, key, value);
}

/// WTF-8 keyed sibling of `w_dict_delitem_str_no_proxy`.
///
/// # Safety
/// `obj` must point to a valid `W_DictObject` or `W_ModuleDictObject`.
pub unsafe fn w_dict_delitem_wtf8_no_proxy(obj: PyObjectRef, key: &rustpython_wtf8::Wtf8) -> bool {
    lock_dict_refs!(_dict_guard, obj);
    if is_module_dict(obj) {
        return w_module_dict_delitem_str_internal(obj, key).is_some();
    }
    let dict = &mut *(obj as *mut W_DictObject);
    // `DictStrategy` dispatch selects the concrete storage layout.
    use crate::dictmultiobject::StrategyKind;
    match dict.dstrategy.strategy_kind() {
        StrategyKind::Empty => return false,
        StrategyKind::Object => {}
        // `AbstractTypedStrategy.delitem`: an exact str key stays on the
        // Unicode table.
        StrategyKind::Unicode | StrategyKind::Map | StrategyKind::Class => {
            let _roots = crate::gc_roots::push_roots();
            let obj_slot = crate::gc_roots::shadow_stack_len();
            let _ = crate::gc_roots::pin_root(obj);
            let w_key =
                crate::gc_roots::pin_root(crate::w_str_from_wtf8_managed(key.to_wtf8_buf()));
            let obj = crate::gc_roots::shadow_stack_get(obj_slot);
            let dict = &mut *(obj as *mut W_DictObject);
            return dict.dstrategy.delitem(obj, w_key);
        }
        _ => {
            if !dict.dstrategy.switch_to_object_strategy(obj) {
                return false;
            }
        }
    }
    // The strategy switch allocates: read the dict back from the guard.
    let obj = _dict_guard.root(0);
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(obj);
    let w_key = crate::gc_roots::pin_root(crate::w_str_from_wtf8_managed(key.to_wtf8_buf()));
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let (object_key, hash) = object_key_for(object_dict_table(obj), w_key);
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    if let Some(result) = callback_free_dict_op!({
        let dict = &mut *(obj as *mut W_DictObject);
        let entries = &mut *(dict.dstorage as *mut ObjectDictStorage);
        entries.remove_with_hash(hash as u64, &object_key).is_some()
    }) {
        let removed = result.unwrap_or(false);
        if removed {
            let dict = &mut *(obj as *mut W_DictObject);
            dict.keys_version = dict.keys_version.wrapping_add(1);
        }
        return removed;
    }
    let index = scan_dict_key_reentrant(obj, hash, object_key.0);
    if take_dict_key_error() || index < 0 {
        return false;
    }
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let dict = &mut *(obj as *mut W_DictObject);
    let entries = &mut *(dict.dstorage as *mut ObjectDictStorage);
    entries.remove_slot(index as usize);
    dict.keys_version = dict.keys_version.wrapping_add(1);
    true
}

/// `pypy/objspace/std/dictmultiobject.py W_DictMultiObject.descr_delitem`
/// — `space.delitem(w_dict, w_key)` which calls
/// `w_dict.get_strategy().delitem(w_dict, w_key)`.  PyPy has no
/// `delitem_str` fast path on the trait (only `setitem_str` and
/// `getitem_str`); pyre's str-keyed convenience wrapper routes
/// through `w_dict_delitem(obj, w_str_new(key))` for parity.
///
/// Returns `true` when the key was present in the strategy storage.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_dict_delitem_str(obj: PyObjectRef, key: &str) -> bool {
    w_dict_delitem_wtf8(obj, rustpython_wtf8::Wtf8::new(key))
}

/// [`w_dict_delitem_str`] for a WTF-8 key.
///
/// # Safety
/// Same as [`w_dict_delitem_str`].
pub unsafe fn w_dict_delitem_wtf8(obj: PyObjectRef, key: &rustpython_wtf8::Wtf8) -> bool {
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(obj);
    let w_key = crate::w_str_from_wtf8_managed_borrowed(key);
    w_dict_delitem(crate::gc_roots::shadow_stack_get(obj_slot), w_key)
}

/// Remove an entry by arbitrary key (str or non-str).  Returns `true`
/// when the key was present.  Mirrors `pypy/objspace/std/dictmultiobject.py
/// W_DictMultiObject.delitem` — PyPy's flat strategy walks the entries
/// list, comparing each key by `space.eq_w` (the `dict_keys_equal`
/// helper here), so `del d[1]` on an int key removes the entry.  The
/// previous str-only `w_dict_delitem_str` left non-str entries
/// untouched, breaking `dict.pop(int_key)`'s after-pop deletion.
///
/// # Safety
/// `obj` must point to a valid `W_DictObject`.
/// `pypy/objspace/std/dictmultiobject.py W_DictMultiObject.delitem`
/// — `w_dict.get_strategy().delitem(w_dict, w_key)`.  Dispatches
/// through the polymorphic strategy slot so module dicts go through
/// `ModuleDictStrategy::delitem` and regular dicts through
/// `ObjectDictStrategy::delitem`.
pub unsafe fn w_dict_delitem(obj: PyObjectRef, key: PyObjectRef) -> bool {
    lock_dict_refs!(_dict_guard, obj, key);
    w_dict_get_strategy(obj).delitem(obj, key)
}

/// Fallible variant of [`w_dict_delitem`].
///
/// `dictmultiobject.py W_DictMultiObject.delitem` — the
/// strategy's `delitem` calls `space.hash_w(w_key)` which may raise.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_dict_delitem_checked(
    obj: PyObjectRef,
    key: PyObjectRef,
) -> Result<bool, DictKeyError> {
    lock_dict_refs!(_dict_guard, obj, key);
    if is_module_dict(obj) {
        return w_module_dict_delitem_inner_checked(obj, key);
    }
    let dstrategy = (*(obj as *const W_DictObject)).dstrategy;
    let strategy = dstrategy;
    if strategy_is(dstrategy, &empty_dict_class::VTABLE)
        || strategy_is(dstrategy, &empty_kwargs_dict_class::VTABLE)
    {
        hash_key_checked(key)?;
        return Ok(false);
    }
    if strategy_is(dstrategy, &object_dict_class::VTABLE) {
        return w_dict_delitem_object_strategy_checked(obj, key);
    }
    if strategy_is(dstrategy, &bytes_dict_class::VTABLE) {
        if is_exact_bytes_key(key) {
            return Ok(w_dict_delitem_bytes_strategy(obj, key));
        }
        switch_or_dict_key_error(strategy, obj)?;
        let obj = _dict_guard.root(0);
        let key = _dict_guard.root(1);
        return w_dict_delitem_object_strategy_checked(obj, key);
    }
    if strategy_is(dstrategy, &unicode_dict_class::VTABLE) {
        if crate::is_exact_type(key, &crate::STR_TYPE) {
            return Ok(w_dict_delitem_unicode_strategy(obj, key));
        }
        switch_or_dict_key_error(strategy, obj)?;
        let obj = _dict_guard.root(0);
        let key = _dict_guard.root(1);
        return w_dict_delitem_object_strategy_checked(obj, key);
    }
    if strategy_is(dstrategy, &int_dict_class::VTABLE) {
        if crate::listobject::is_plain_int1(key) {
            return Ok(w_dict_delitem_int_strategy(obj, key));
        }
        switch_or_dict_key_error(strategy, obj)?;
        let obj = _dict_guard.root(0);
        let key = _dict_guard.root(1);
        return w_dict_delitem_object_strategy_checked(obj, key);
    }
    if strategy_is(dstrategy, &crate::identitydict::identity_dict_class::VTABLE) {
        if key_compares_by_identity(key) {
            return Ok(strategy.delitem(obj, key));
        }
        switch_or_dict_key_error(strategy, obj)?;
        let obj = _dict_guard.root(0);
        let key = _dict_guard.root(1);
        return w_dict_delitem_object_strategy_checked(obj, key);
    }
    if strategy_is(dstrategy, &crate::kwargsdict::kwargs_dict_class::VTABLE) {
        switch_or_dict_key_error(strategy, obj)?;
        let obj = _dict_guard.root(0);
        let key = _dict_guard.root(1);
        return w_dict_delitem_object_strategy_checked(obj, key);
    }
    let removed = strategy.delitem(obj, key);
    if take_dict_key_error() {
        return Err(DictKeyError);
    }
    Ok(removed)
}

/// `dictmultiobject.py W_DictMultiObject.nondescr_delitem_if_value_is`
/// / `rordereddict.py ll_dict_delitem_if_value_is`: perform one key probe
/// and remove the matched entry only when its current value is pointer-identical
/// to `value`.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_dict_delitem_if_value_is_checked(
    obj: PyObjectRef,
    key: PyObjectRef,
    value: PyObjectRef,
) -> Result<bool, DictKeyError> {
    lock_dict_refs!(_dict_guard, mut obj, mut key, mut value);
    if is_module_dict(obj) {
        if !w_module_dict_is_object_strategy(obj) {
            crate::with_roots!(obj, key, value => w_module_dict_switch_to_object_strategy(obj));
        }
        let (object_key, hash) =
            crate::with_roots!(obj, value => object_key_for_checked(object_dict_table(obj), key))?;
        if let Some(result) = callback_free_dict_op!({
            let entries = w_module_dict_object_storage_mut(obj);
            match entries.index_of_with_hash(hash as u64, &object_key) {
                Some(index)
                    if entries
                        .get_slot(index)
                        .is_none_or(|(_, stored)| *stored != value) =>
                {
                    false
                }
                Some(index) => {
                    entries.remove_slot(index);
                    w_dict_bump_keys_version(obj);
                    true
                }
                None => false,
            }
        }) {
            return result;
        }
        // A probing `__eq__`/`__hash__` escaped the callback-free ladder; pin
        // `obj` and `value` across the reentrant scan (a mid-scan GC could move
        // them before the identity check), then remove in place on the module
        // storage.
        let _roots = crate::gc_roots::push_roots();
        let obj_slot = crate::gc_roots::pin_roots(&[obj, value]);
        let index = scan_dict_key_reentrant(obj, hash, object_key.0);
        if take_dict_key_error() {
            return Err(DictKeyError);
        }
        let obj = crate::gc_roots::shadow_stack_get(obj_slot);
        let value = crate::gc_roots::shadow_stack_get(obj_slot + 1);
        if index < 0 {
            return Ok(false);
        }
        let index = index as usize;
        let entries = w_module_dict_object_storage_mut(obj);
        if entries
            .get_slot(index)
            .is_none_or(|(_, stored)| *stored != value)
        {
            return Ok(false);
        }
        entries.remove_slot(index);
        w_dict_bump_keys_version(obj);
        return Ok(true);
    }

    let dstrategy = (*(obj as *const W_DictObject)).dstrategy;
    let strategy = dstrategy;
    if strategy.strategy_kind() != StrategyKind::Object {
        crate::with_roots!(obj, key, value => switch_or_dict_key_error(strategy, obj))?;
    }
    let (object_key, hash) =
        crate::with_roots!(obj, value => object_key_for_checked(object_dict_table(obj), key))?;
    if let Some(result) = callback_free_dict_op!({
        let dict = &mut *(obj as *mut W_DictObject);
        let entries = &mut *(dict.dstorage as *mut ObjectDictStorage);
        match entries.index_of_with_hash(hash as u64, &object_key) {
            Some(index)
                if entries
                    .get_slot(index)
                    .is_none_or(|(_, stored)| *stored != value) =>
            {
                false
            }
            Some(index) => {
                entries.remove_slot(index);
                dict.keys_version = dict.keys_version.wrapping_add(1);
                true
            }
            None => false,
        }
    }) {
        return result;
    }
    // `obj` and `value` are native locals held across the scan; a mid-scan GC
    // in a probing `__eq__` could move them before the identity check below.
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::pin_roots(&[obj, value]);
    let index = scan_dict_key_reentrant(obj, hash, object_key.0);
    if take_dict_key_error() {
        return Err(DictKeyError);
    }
    let obj = crate::gc_roots::shadow_stack_get(obj_slot);
    let value = crate::gc_roots::shadow_stack_get(obj_slot + 1);
    if index < 0 {
        return Ok(false);
    }
    let index = index as usize;
    let dict = &mut *(obj as *mut W_DictObject);
    let entries = &mut *(dict.dstorage as *mut ObjectDictStorage);
    if entries
        .get_slot(index)
        .is_none_or(|(_, stored)| *stored != value)
    {
        return Ok(false);
    }
    entries.remove_slot(index);
    dict.keys_version = dict.keys_version.wrapping_add(1);
    Ok(true)
}

/// Reposition `k` to the back (`last`) or front of a native insertion-ordered
/// typed store, bumping `keys_version` only on a real move.  Returns whether the
/// key existed.  Shared by the Int/Bytes/Unicode fast paths of
/// [`w_dict_move_to_end_checked`]; the caller has proven the strategy so the
/// `RDict<K, _, S>` cast matches `dstorage`.
///
/// # Safety
/// `dict` must point to a valid `W_DictObject` whose `dstorage` is an
/// `RDict<K, PyObjectRef, S>`.
unsafe fn typed_move_to_end<
    K: std::hash::Hash
        + Eq
        + Copy
        + crate::rordereddict::EntryDummy
        + crate::rordereddict::GcRefOffsets
        + crate::rordereddict::DirectCompare,
    S: crate::rordereddict::RDictKeyHash<K>,
>(
    dict: *mut W_DictObject,
    k: &K,
    last: bool,
) -> bool
where
    (K, PyObjectRef): crate::rordereddict::GcEntriesType,
{
    let _roots = crate::gc_roots::push_roots();
    let dict_slot = crate::gc_roots::pin_roots(&[dict as PyObjectRef]);
    let dict = &mut *(crate::gc_roots::shadow_stack_get(dict_slot) as *mut W_DictObject);
    let entries = &mut *(dict.dstorage as *mut crate::rordereddict::RDict<K, PyObjectRef, S>);
    match entries.index_of(k) {
        Some(index) => {
            if entries.move_slot_to_end(index, last) {
                // `move_to_end`: `w_dict` is a livevar across the reorder
                // (`pop_roots`).
                w_dict_bump_keys_version(crate::gc_roots::shadow_stack_get(dict_slot));
            }
            true
        }
        None => false,
    }
}

/// PyPy `W_DictMultiObject.nondescr_move_to_end` (`dictmultiobject.py`):
/// reposition an existing key to the back (`last`) or front of the insertion
/// order, bypassing any subclass hooks.  Locates the entry callback-free,
/// falling back to the reentrant scan when a probing `__eq__`/`__hash__`
/// escapes the builtin ladder, then shifts it with `IndexMap::move_index` (the
/// in-place equivalent of `objectmodel.move_to_end`, `:1175`).  Returns whether
/// the key existed; `false` maps to `KeyError` at the wrapper.  `keys_version`
/// is bumped: a reorder invalidates index-keyed caches (dict-view cursors,
/// module-dict global slots) and raises the mutation-during-iteration guard,
/// matching `OrderedDict` under CPython 3.14.
///
/// # Safety
/// `obj` must point to a valid dict backing (`W_DictObject` or module dict).
pub unsafe fn w_dict_move_to_end_checked(
    obj: PyObjectRef,
    key: PyObjectRef,
    last: bool,
) -> Result<bool, DictKeyError> {
    // `object_key_for_checked` hashes the key (`space.hash_w`, a collection
    // point), and the strategy switch below reallocates the backing store, so
    // pin and reload `obj`/`key` across the lock safepoint exactly as the other
    // checked dict primitives do — a stale `obj` or `ObjectKey` pointer after a
    // moving GC would corrupt the `IndexMap` access.
    lock_dict_refs!(_dict_guard, obj, key);
    if is_module_dict(obj) {
        if !w_module_dict_is_object_strategy(obj) {
            w_module_dict_switch_to_object_strategy(obj);
        }
        // The strategy switch allocates: hash the reloaded key.
        let (object_key, hash) =
            object_key_for_checked(object_dict_table(_dict_guard.root(0)), _dict_guard.root(1))?;
        let obj = _dict_guard.root(0);
        if let Some(result) = callback_free_dict_op!({
            let entries = w_module_dict_object_storage_mut(obj);
            match entries.index_of_with_hash(hash as u64, &object_key) {
                Some(index) => {
                    // A key already at the wanted end does not move, and the
                    // move answers so; skip the version bump then, so a live
                    // iterator is not spuriously invalidated (as in
                    // w_dict_delitem_if_value_is_checked).
                    if entries.move_slot_to_end(index, last) {
                        // `move_to_end`: `w_dict` is a livevar across the reorder
                        // (`pop_roots`).
                        w_dict_bump_keys_version(_dict_guard.root(0));
                    }
                    true
                }
                None => false,
            }
        }) {
            return result;
        }
        // A probing `__eq__`/`__hash__` escaped the callback-free ladder; the
        // reentrant scan (which services the module `object_storage`) locates
        // the entry outside the table borrow, then the reorder runs in place —
        // the object-strategy tail below, but on the module storage.
        let index = scan_dict_key_reentrant(obj, hash, object_key.0);
        if take_dict_key_error() {
            return Err(DictKeyError);
        }
        let obj = _dict_guard.root(0);
        if index < 0 {
            return Ok(false);
        }
        let index = index as usize;
        let entries = w_module_dict_object_storage_mut(obj);
        if entries.move_slot_to_end(index, last) {
            // `move_to_end`: `w_dict` is a livevar across the reorder
            // (`pop_roots`).
            w_dict_bump_keys_version(_dict_guard.root(0));
        }
        return Ok(true);
    }

    let dstrategy = (*(obj as *const W_DictObject)).dstrategy;
    let strategy = dstrategy;
    // `EmptyDictStrategy.move_to_end` (dictmultiobject.py) raises
    // `KeyError` for the requested key without hashing it: an unhashable key
    // reports `KeyError`, not the object strategy's unhashable `TypeError`, and
    // no user `__hash__` runs.  Dispatch through the empty strategy before
    // switching, matching `w_dict_delitem_checked`'s empty-strategy arm (which,
    // being `del`, does hash).
    if strategy_is(dstrategy, &empty_dict_class::VTABLE)
        || strategy_is(dstrategy, &empty_kwargs_dict_class::VTABLE)
    {
        return Ok(false);
    }

    let kind = strategy.strategy_kind();

    // Typed stores reorder in place, preserving the strategy — the
    // `AbstractTypedStrategy.move_to_end` fast path (`dictmultiobject.py`).
    // Int, Bytes and Unicode keep their `RDict<i64>` / `RDict<BytesKey>` /
    // `RDict<UnicodeKey>` storage; the lookup compares keys of the strategy's
    // own type, so it is callback-free and needs no reentrant fallback.  A
    // foreign-type key cannot be present in a typed store, so it falls through
    // to the object-strategy path below.
    if kind == StrategyKind::Int && crate::listobject::is_plain_int1(key) {
        let k = crate::listobject::plain_int_w(key);
        return Ok(typed_move_to_end::<i64, IntKeyHash>(
            obj as *mut W_DictObject,
            &k,
            last,
        ));
    }
    if kind == StrategyKind::Bytes && crate::is_exact_type(key, &crate::bytesobject::BYTES_TYPE) {
        let k = BytesKey(crate::w_bytes_block(key) as *mut crate::bytesobject::BytesBlock);
        return Ok(typed_move_to_end::<BytesKey, BytesKeyHash>(
            obj as *mut W_DictObject,
            &k,
            last,
        ));
    }

    if kind == StrategyKind::Unicode && crate::is_exact_type(key, &crate::STR_TYPE) {
        return Ok(typed_move_to_end::<UnicodeKey, UnicodeKeyHash>(
            obj as *mut W_DictObject,
            &UnicodeKey(key),
            last,
        ));
    }

    // The reorder below runs on the object table; every other store (a typed
    // store reached with a key of another type, or a Kwargs/Map store) is
    // converted first; the empty strategies are handled above.
    if kind != StrategyKind::Object {
        switch_or_dict_key_error(strategy, obj)?;
    }
    let (object_key, hash) =
        object_key_for_checked(object_dict_table(_dict_guard.root(0)), _dict_guard.root(1))?;
    let obj = _dict_guard.root(0);
    if let Some(result) = callback_free_dict_op!({
        let dict = &mut *(obj as *mut W_DictObject);
        let entries = &mut *(dict.dstorage as *mut ObjectDictStorage);
        match entries.index_of_with_hash(hash as u64, &object_key) {
            Some(index) => {
                if entries.move_slot_to_end(index, last) {
                    // `move_to_end`: `w_dict` is a livevar across the reorder
                    // (`pop_roots`).
                    w_dict_bump_keys_version(_dict_guard.root(0));
                }
                true
            }
            None => false,
        }
    }) {
        return result;
    }
    // A probing `__eq__` may have run and moved the container; reload it from
    // the guard that outlives the scan.
    let index = scan_dict_key_reentrant(obj, hash, object_key.0);
    if take_dict_key_error() {
        return Err(DictKeyError);
    }
    let obj = _dict_guard.root(0);
    if index < 0 {
        return Ok(false);
    }
    let index = index as usize;
    let dict = &mut *(obj as *mut W_DictObject);
    let entries = &mut *(dict.dstorage as *mut ObjectDictStorage);
    if entries.move_slot_to_end(index, last) {
        // `move_to_end`: `w_dict` is a livevar across the reorder
        // (`pop_roots`).
        w_dict_bump_keys_version(_dict_guard.root(0));
    }
    Ok(true)
}

/// Internal helper: `ObjectDictStrategy::delitem` body for pyre's
/// W_DictObject — dstorage lookup + removal. Called only from the strategy trait impl to avoid
/// recursion through `w_dict_delitem`.
///
/// # Safety
/// `obj` must point to a valid `W_DictObject`.
pub unsafe fn w_dict_delitem_object_strategy(obj: PyObjectRef, key: PyObjectRef) -> bool {
    lock_dict_refs!(_dict_guard, obj, key);
    w_dict_delitem_object_strategy_checked(obj, key).unwrap_or(false)
}

/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_dict_delitem_object_strategy_checked(
    obj: PyObjectRef,
    key: PyObjectRef,
) -> Result<bool, DictKeyError> {
    lock_dict_refs!(_dict_guard, obj, key);
    let (object_key, hash) = object_key_for_checked(object_dict_table(obj), key)?;
    let obj = _dict_guard.root(0);
    // Single delitem probe, run callback-free so no user `__eq__` mutates the
    // dict while the `IndexMap` borrow is live.  A comparison the builtin
    // ladder cannot settle withholds the removal and re-runs the probe over
    // `scan_dict_key_reentrant`.
    if let Some(result) = callback_free_dict_op!({
        let dict = &mut *(obj as *mut W_DictObject);
        let entries = &mut *(dict.dstorage as *mut ObjectDictStorage);
        let index = entries.index_of_with_hash(hash as u64, &object_key);
        if crate::dict_eq_hook::callback_free_probe_broken() {
            false
        } else {
            match index {
                Some(i) => {
                    entries.remove_slot(i);
                    dict.keys_version = dict.keys_version.wrapping_add(1);
                    true
                }
                None => false,
            }
        }
    }) {
        return result;
    }
    let index = scan_dict_key_reentrant(obj, hash, object_key.0);
    if take_dict_key_error() {
        return Err(DictKeyError);
    }
    let obj = _dict_guard.root(0);
    if index >= 0 {
        let dict = &mut *(obj as *mut W_DictObject);
        let entries = &mut *(dict.dstorage as *mut ObjectDictStorage);
        entries.remove_slot(index as usize);
        dict.keys_version = dict.keys_version.wrapping_add(1);
        return Ok(true);
    }
    Ok(false)
}

/// Internal helper: `ModuleDictStrategy::delitem` body for pyre's
/// W_ModuleDictObject — `celldict.py`:
///   * post-`switch_to_object_strategy`: walk unified storage,
///     remove, and call mutated().
///   * str fast path on fresh ModuleDictStrategy → delitem_str.
///   * non-str + never-eq-str: fast-return false.
///   * non-str otherwise: switch_to_object_strategy then walk.
///     Called only from the strategy trait impl to avoid recursion
///     through `w_dict_delitem`.
///
/// # Safety
/// `obj` must point to a valid `W_ModuleDictObject`.
pub unsafe fn w_module_dict_delitem_inner(obj: PyObjectRef, key: PyObjectRef) -> bool {
    lock_dict_refs!(_module_guard, obj, key);
    if w_module_dict_is_object_strategy(obj) {
        let (object_key, hash) = object_key_for(object_dict_table(obj), key);
        let obj = _module_guard.root(0);
        if let Some(result) = callback_free_dict_op!({
            w_module_dict_object_storage_mut(obj)
                .remove_with_hash(hash as u64, &object_key)
                .is_some()
        }) {
            let removed = result.unwrap_or(false);
            if removed {
                w_dict_bump_keys_version(obj);
            }
            return removed;
        }
        let index = scan_dict_key_reentrant(obj, hash, object_key.0);
        if take_dict_key_error() || index < 0 {
            return false;
        }
        let entries = w_module_dict_object_storage_mut(_module_guard.root(0));
        entries.remove_slot(index as usize);
        w_dict_bump_keys_version(_module_guard.root(0));
        return true;
    }
    if let Some(ks) = try_unwrap_key(key) {
        return w_module_dict_delitem_wtf8(obj, ks).is_some();
    }
    if _never_equal_to_string(key) {
        return false;
    }
    // The strategy switch allocates: read the key back.
    w_module_dict_switch_to_object_strategy(obj);
    let obj = _module_guard.root(0);
    let key = _module_guard.root(1);
    let (object_key, hash) = object_key_for(object_dict_table(obj), key);
    let obj = _module_guard.root(0);
    if let Some(result) = callback_free_dict_op!({
        w_module_dict_object_storage_mut(obj)
            .remove_with_hash(hash as u64, &object_key)
            .is_some()
    }) {
        let removed = result.unwrap_or(false);
        if removed {
            w_dict_bump_keys_version(obj);
        }
        return removed;
    }
    let index = scan_dict_key_reentrant(obj, hash, object_key.0);
    if take_dict_key_error() || index < 0 {
        return false;
    }
    let entries = w_module_dict_object_storage_mut(_module_guard.root(0));
    entries.remove_slot(index as usize);
    w_dict_bump_keys_version(_module_guard.root(0));
    true
}

/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_module_dict_delitem_inner_checked(
    obj: PyObjectRef,
    key: PyObjectRef,
) -> Result<bool, DictKeyError> {
    lock_dict_refs!(_module_guard, obj, key);
    if w_module_dict_is_object_strategy(obj) {
        let (object_key, hash) = object_key_for_checked(object_dict_table(obj), key)?;
        let obj = _module_guard.root(0);
        if let Some(result) = callback_free_dict_op!({
            w_module_dict_object_storage_mut(obj)
                .remove_with_hash(hash as u64, &object_key)
                .is_some()
        }) {
            if let Ok(true) = result {
                w_dict_bump_keys_version(obj);
            }
            return result;
        }
        let index = scan_dict_key_reentrant(obj, hash, object_key.0);
        if take_dict_key_error() {
            return Err(DictKeyError);
        }
        if index < 0 {
            return Ok(false);
        }
        let obj = _module_guard.root(0);
        w_module_dict_object_storage_mut(obj).remove_slot(index as usize);
        w_dict_bump_keys_version(obj);
        return Ok(true);
    }
    if let Some(ks) = try_unwrap_key(key) {
        return Ok(w_module_dict_delitem_wtf8(obj, ks).is_some());
    }
    if _never_equal_to_string(key) {
        return Ok(false);
    }
    w_module_dict_switch_to_object_strategy(obj);
    // The strategy switch allocates: hash the reloaded key.
    let (object_key, hash) = object_key_for_checked(
        object_dict_table(_module_guard.root(0)),
        _module_guard.root(1),
    )?;
    let obj = _module_guard.root(0);
    if let Some(result) = callback_free_dict_op!({
        w_module_dict_object_storage_mut(obj)
            .remove_with_hash(hash as u64, &object_key)
            .is_some()
    }) {
        if let Ok(true) = result {
            w_dict_bump_keys_version(obj);
        }
        return result;
    }
    let index = scan_dict_key_reentrant(obj, hash, object_key.0);
    if take_dict_key_error() {
        return Err(DictKeyError);
    }
    if index < 0 {
        return Ok(false);
    }
    let obj = _module_guard.root(0);
    w_module_dict_object_storage_mut(obj).remove_slot(index as usize);
    w_dict_bump_keys_version(obj);
    Ok(true)
}

/// `pypy/objspace/std/dictmultiobject.py W_DictMultiObject.descr_clear`
/// — `w_dict.get_strategy().clear(w_dict)`.  Dispatches through the
/// polymorphic strategy slot.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_dict_clear(obj: PyObjectRef) {
    lock_dict_refs!(_dict_guard, obj);
    w_dict_get_strategy(obj).clear(obj);
}

/// Internal helper: `ObjectDictStrategy::clear` body for pyre's
/// W_DictObject — truncates the dstorage Vec and resets the JIT
/// inline length cache.  Called only from the strategy trait impl
/// to avoid recursion through `w_dict_clear`.
///
/// # Safety
/// `obj` must point to a valid `W_DictObject`.
pub unsafe fn w_dict_clear_object_strategy(obj: PyObjectRef) {
    lock_dict_refs!(_dict_guard, obj);
    let dict = &mut *(obj as *mut W_DictObject);
    let entries = &mut *(dict.dstorage as *mut ObjectDictStorage);
    entries.clear();
}

/// Internal helper: `ModuleDictStrategy::clear` body for pyre's
/// W_ModuleDictObject — branches on `is_object_strategy` and drains
/// whichever storage half is live.  Called only from the strategy
/// trait impl to avoid recursion through `w_dict_clear`.  The proxy
/// flush stays in the public `w_dict_clear` wrapper.
///
/// # Safety
/// `obj` must point to a valid `W_ModuleDictObject`.
pub unsafe fn w_module_dict_clear_inner(obj: PyObjectRef) {
    lock_dict_refs!(_module_guard, obj);
    if w_module_dict_is_object_strategy(obj) {
        let entries = w_module_dict_object_storage_mut(obj);
        entries.clear();
    } else {
        let strategy = w_module_dict_module_strategy_mut(obj);
        strategy.clear(obj);
    }
}

/// `pypy/objspace/std/dictmultiobject.py W_DictMultiObject.length`
/// — `return self.get_strategy().length(self)`.  Dispatches through
/// the polymorphic strategy slot.
///
/// No root guard: `length` is `len(unerase(dstorage))` /
/// `d.num_live_items` (`rordereddict.py ll_dict_len`) and does not
/// collect, the same reason [`crate::listobject::w_list_len`] reads
/// `live_len` without `w_list_lock`.  The guard's `push_roots` is
/// `dont_look_inside`, so taking it residualized every traced `len(dict)`.
///
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_dict_len(obj: PyObjectRef) -> usize {
    if crate::gil_ready::gil_disabled_word() != 0 {
        return w_dict_len_without_lock(obj);
    }
    // `W_DictMultiObject.length` → `self.get_strategy().length(self)`.
    // `length` does not hash or compare keys, so there is no
    // `DictOperationGuard` (`lock_dict_refs!`).
    w_dict_get_strategy(obj).length(obj)
}

/// [`w_dict_len`] while other threads may write.
///
/// # Safety
/// `obj` must be a valid `W_DictObject` or `W_ModuleDictObject`.
#[majit_macros::dont_look_inside_cannot_raise]
pub unsafe fn w_dict_len_without_lock(obj: PyObjectRef) -> usize {
    let (strategy, d) = load_dict_storage_pair(obj);
    strategy.length_of(d)
}

/// Internal helper: `ObjectDictStrategy::length` body for pyre's
/// W_DictObject — `len(self.unerase(w_dict.dstorage))` per
/// `dictmultiobject.py length`. Called only from the strategy trait
/// impl to avoid recursion through `w_dict_len`.
///
/// # Safety
/// `obj` must point to a valid `W_DictObject`.
#[inline]
pub unsafe fn w_dict_length_object_strategy(obj: PyObjectRef) -> usize {
    majit_ir::icf_identity!(concat!(
        module_path!(),
        "::",
        "w_dict_length_object_strategy"
    ));
    // `AbstractTypedStrategy.length`: `len(self.unerase(w_dict.dstorage))`.
    // `rordereddict.rtype_len` is `getfield num_live_items` (no custom eq/hash
    // on the typed tables; object-strategy `ll_dict_len` is the same field).
    // Two field reads, same shape as `w_list_len`: a getter call would
    // residualize and the walker would execute the 2-arg rustc vtable item.
    let dict = &*(obj as *const W_DictObject);
    (*(dict.dstorage as *const ObjectDictStorage)).num_live_items
}

/// Iterate over all (key, value) pairs without type assumptions.
///
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_dict_items(obj: PyObjectRef) -> Vec<(PyObjectRef, PyObjectRef)> {
    lock_dict_refs!(_dict_guard, obj);
    w_dict_get_strategy(obj).items(obj)
}

/// Collect wrapped keys directly via the active dict strategy (`dictmultiobject.py
/// W_DictMultiObject.w_keys`), avoiding value extraction and pair copying.
///
/// # Safety
/// `obj` must be a valid `W_DictObject` or `W_ModuleDictObject`.
pub unsafe fn w_dict_keys(obj: PyObjectRef) -> Vec<PyObjectRef> {
    lock_dict_refs!(_dict_guard, obj);
    w_dict_get_strategy(obj).w_keys(obj)
}

/// `dictmultiobject.py` `W_DictMultiObject.descr_popitem` delegates to
/// `W_DictMultiObject.popitem`, which dispatches through the live strategy.
///
/// Traced like the other strategy dispatchers: `w_dict_delitem` and
/// `w_dict_clear` mutate the same `IndexMap` and mapdict storages with no
/// barrier, and `dictmultiobject.py` carries no `@dont_look_inside` here.
///
/// # Safety
/// `obj` must be a valid PyObjectRef pointing at a `W_DictObject` or
/// `W_ModuleDictObject`.
pub unsafe fn w_dict_popitem(obj: PyObjectRef) -> Option<(PyObjectRef, PyObjectRef)> {
    lock_dict_refs!(_dict_guard, obj);
    w_dict_get_strategy(obj).popitem(obj)
}

/// Single-entry dispatch for a slot the caller already holds.  A walk wants
/// [`w_dict_next_item`], which steps over the tombstones a delete leaves
/// behind.
///
/// # Safety
/// `obj` must be a valid `W_DictObject` PyObjectRef.
pub unsafe fn w_dict_nth_item(
    obj: PyObjectRef,
    index: usize,
) -> Option<(PyObjectRef, PyObjectRef)> {
    lock_dict_refs!(_dict_guard, obj);
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(obj);
    let obj = || crate::gc_roots::shadow_stack_get(obj_slot);
    let k = w_dict_get_strategy(obj()).nth_key(obj(), index);
    if k.is_null() {
        None
    } else {
        let key_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(k);
        let v = w_dict_get_strategy(obj()).nth_value(obj(), index);
        Some((crate::gc_roots::shadow_stack_get(key_slot), v))
    }
}

/// The next `(slot, key, value)` at or after `from`, and the slot to resume
/// from — `_ll_dictnext` (`rordereddict.py`).
///
/// A dict view iterator holds this slot rather than a count of the pairs it
/// has seen, because a delete leaves a tombstone and the two stop agreeing.
///
/// # Safety
/// `obj` must be a valid `W_DictObject` PyObjectRef.
pub unsafe fn w_dict_next_item(
    obj: PyObjectRef,
    from: usize,
) -> Option<(usize, PyObjectRef, PyObjectRef)> {
    lock_dict_refs!(_dict_guard, obj);
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(obj);
    let obj = || crate::gc_roots::shadow_stack_get(obj_slot);
    let strategy = w_dict_get_strategy(obj());
    let slot = strategy.next_slot(obj(), from);
    if slot < 0 {
        return None;
    }
    let slot = slot as usize;
    let key = w_dict_get_strategy(obj()).nth_key(obj(), slot);
    if key.is_null() {
        return None;
    }
    let key_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(key);
    let value = w_dict_get_strategy(obj()).nth_value(obj(), slot);
    Some((slot, crate::gc_roots::shadow_stack_get(key_slot), value))
}

/// The key half of [`w_dict_next_item`], for a key iterator:
/// `next_key_entry` (`dictmultiobject.py`) does not read the value.
///
/// # Safety
/// `obj` must be a valid `W_DictObject` PyObjectRef.
pub unsafe fn w_dict_next_key(obj: PyObjectRef, from: usize) -> Option<(usize, PyObjectRef)> {
    lock_dict_refs!(_dict_guard, obj);
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(obj);
    let obj = || crate::gc_roots::shadow_stack_get(obj_slot);
    let strategy = w_dict_get_strategy(obj());
    let slot = strategy.next_slot(obj(), from);
    if slot < 0 {
        return None;
    }
    let slot = slot as usize;
    let key = w_dict_get_strategy(obj()).nth_key(obj(), slot);
    if key.is_null() {
        return None;
    }
    Some((slot, key))
}

/// The first live entry slot at or after `from`, for a walk that reads the
/// entry through some other accessor — `_ll_dictnext`'s scan alone
/// (`rordereddict.py`).
///
/// # Safety
/// `obj` must be a valid `W_DictObject` PyObjectRef.
pub unsafe fn w_dict_next_slot(obj: PyObjectRef, from: usize) -> Option<usize> {
    lock_dict_refs!(_dict_guard, obj);
    let slot = w_dict_get_strategy(obj).next_slot(obj, from);
    if slot < 0 { None } else { Some(slot as usize) }
}

/// [`w_dict_next_item`] descending, for `reversed(d)` —
/// `objectmodel.reversed_dict` (`dictmultiobject.py`).  `before` is
/// exclusive, so a fresh walk starts at `usize::MAX`.
///
/// # Safety
/// `obj` must be a valid `W_DictObject` PyObjectRef.
pub unsafe fn w_dict_prev_item(
    obj: PyObjectRef,
    before: usize,
) -> Option<(usize, PyObjectRef, PyObjectRef)> {
    lock_dict_refs!(_dict_guard, obj);
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(obj);
    let obj = || crate::gc_roots::shadow_stack_get(obj_slot);
    let strategy = w_dict_get_strategy(obj());
    let slot = strategy.prev_slot(obj(), before);
    if slot < 0 {
        return None;
    }
    let slot = slot as usize;
    let key = w_dict_get_strategy(obj()).nth_key(obj(), slot);
    if key.is_null() {
        return None;
    }
    let key_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(key);
    let value = w_dict_get_strategy(obj()).nth_value(obj(), slot);
    Some((slot, crate::gc_roots::shadow_stack_get(key_slot), value))
}

/// [`w_dict_next_key`] descending, for `reversed(d)`; `before` is exclusive.
///
/// # Safety
/// `obj` must be a valid `W_DictObject` PyObjectRef.
pub unsafe fn w_dict_prev_key(obj: PyObjectRef, before: usize) -> Option<(usize, PyObjectRef)> {
    lock_dict_refs!(_dict_guard, obj);
    let _roots = crate::gc_roots::push_roots();
    let obj_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(obj);
    let obj = || crate::gc_roots::shadow_stack_get(obj_slot);
    let strategy = w_dict_get_strategy(obj());
    let slot = strategy.prev_slot(obj(), before);
    if slot < 0 {
        return None;
    }
    let slot = slot as usize;
    let key = w_dict_get_strategy(obj()).nth_key(obj(), slot);
    if key.is_null() {
        return None;
    }
    Some((slot, key))
}

/// Read only the value in slot `index`.
///
/// `dictmultiobject.py AbstractTypedStrategy.getitem` reads the typed storage
/// value without wrapping its key.
///
/// # Safety
/// `obj` must be a valid `W_DictObject` PyObjectRef.
pub unsafe fn w_dict_nth_value(obj: PyObjectRef, index: usize) -> Option<PyObjectRef> {
    lock_dict_refs!(_dict_guard, obj);
    nullable_to_option(w_dict_get_strategy(obj).nth_value(obj, index))
}

/// Return the key in slot `index` together with the hash stored in an exact
/// dict's table.
///
/// CPython 3.14's set fast path consumes exact-dict keys with their cached
/// hashes (`set_update_dict_lock_held`), which is observable for keys whose
/// `__hash__` has side effects.  PyPy exposes the corresponding cached-hash
/// iterator as `DictStrategy.getiteritems_with_hash`; the Object and Unicode
/// tables both store the key object beside its digest, and the two digests
/// agree for an exact `str`, so either hands that pair to the set
/// implementation without hashing the application-level key again.  Other
/// typed strategies return `None` and use their ordinary iterable path.
///
/// # Safety
/// `obj` must be a valid regular `W_DictObject` (not a module dict).
pub unsafe fn w_dict_nth_hashed_key(obj: PyObjectRef, index: usize) -> Option<(ObjectKey, i64)> {
    lock_dict_refs!(_dict_guard, obj);
    match w_dict_get_strategy(obj).strategy_kind() {
        StrategyKind::Object => {
            let entries = w_dict_object_storage(obj);
            entries
                .get_slot(index)
                .map(|(key, _)| (*key, entries.slot_hash(index).unwrap_or(0) as i64))
        }
        StrategyKind::Unicode => {
            let entries = w_dict_unicode_storage(obj);
            entries.get_slot(index).map(|(key, _)| {
                (
                    ObjectKey(key.0),
                    entries.slot_hash(index).unwrap_or(0) as i64,
                )
            })
        }
        _ => None,
    }
}

/// `dictmultiobject.py W_DictMultiObject.descr_copy` —
/// `w_dict.copy()` delegates to `strategy.copy(w_dict)` so typed
/// strategies preserve their backing shape (`:1152
/// AbstractTypedStrategy.copy` → fresh W_DictObject with same strategy
/// + cloned typed dstorage).
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_dict_copy(obj: PyObjectRef) -> PyObjectRef {
    lock_dict_refs!(_dict_guard, obj);
    w_dict_get_strategy(obj).copy(obj)
}

/// `dictmultiobject.py AbstractTypedStrategy.copy` —
/// `W_DictObject(space, self, self.erase(dstorage.copy()))` for
/// `ObjectDictStrategy`.
///
/// # Safety
/// `w_dict` must be a valid `W_DictObject` on `ObjectDictStrategy`.
pub unsafe fn w_dict_copy_object_strategy(w_dict: PyObjectRef) -> PyObjectRef {
    let dict = &*(w_dict as *const W_DictObject);
    let storage = &mut *(dict.dstorage as *mut ObjectDictStorage);
    // `AbstractTypedStrategy.copy` erases a cloned `r_dict` (`dicttable`),
    // a nursery object. `type.__new__` copies the class namespace through
    // `w_dict_copy`; a born-old clone kept discarded types alive at every
    // minor.
    let new_storage = storage.clone_to_young_box(object_dict_storage_gc_type_id());
    if crate::gc_hook::gc_alloc_failed_pending() && new_storage.is_null() {
        return crate::PY_NULL;
    }
    w_dict_new_with(object_dict_strategy_ref(), new_storage as GCREF)
}

/// Internal helper: `IntDictStrategy::setitem` body.
///
/// look_inside_iff lives on `ll_dict_setitem_lookup_done`.
///
/// Returns `0`, or `-1` with the exception pending, the status word of
/// [`w_dict_object_setitem_callback_free`].
///
/// # Safety
/// `obj` must point to a valid `W_DictObject` on
/// [`crate::dictmultiobject::IntDictStrategy`]; `key` must be a
/// plain `W_IntObject` (not bool).
pub unsafe fn w_dict_store_int_strategy(
    obj: PyObjectRef,
    key: PyObjectRef,
    value: PyObjectRef,
) -> i64 {
    lock_dict_refs!(_dict_guard, obj, key, value);
    let dict = &mut *(obj as *mut W_DictObject);
    let entries = &mut *(dict.dstorage as *mut IntDictStorage);
    let k = crate::listobject::plain_int_w(key);
    entries.insert(k, value);
    // An exception that was pending on entry does not stop the store.
    if crate::gc_hook::gc_alloc_failed_pending() {
        return -1;
    }
    0
}

/// Internal helper: `IntDictStrategy::setdefault` body —
/// `dictmultiobject.py AbstractTypedStrategy.setdefault`
/// `self.unerase(w_dict.dstorage).setdefault(self.unwrap(w_key), w_default)`.
/// Caller must have already verified `is_correct_type(w_key)`.
///
/// `Some` is the stored value; `None` means the default was stored, or its
/// allocation failed and the exception is pending. The caller tells them
/// apart and returns its rooted default.
///
/// # Safety
/// Same as [`w_dict_store_int_strategy`].
pub unsafe fn w_dict_setdefault_int_strategy(
    obj: PyObjectRef,
    key: PyObjectRef,
    value: PyObjectRef,
) -> Option<PyObjectRef> {
    lock_dict_refs!(_dict_guard, obj, key, value);
    let dict = &mut *(obj as *mut W_DictObject);
    let entries = &mut *(dict.dstorage as *mut IntDictStorage);
    let k = crate::listobject::plain_int_w(key);
    entries.setdefault(k, value)
}

/// Internal helper: `IntDictStrategy::getitem` body —
/// `dictmultiobject.py self.unerase(w_dict.dstorage).get(self.unwrap(w_key), None)`.
/// Caller must have already verified `is_correct_type(w_key)`.
///
/// look_inside_iff lives on `ll_dict_lookup`.
///
/// # Safety
/// Same as [`w_dict_store_int_strategy`].
pub unsafe fn w_dict_lookup_int_strategy(
    obj: PyObjectRef,
    key: PyObjectRef,
) -> Option<PyObjectRef> {
    lock_dict_refs!(_dict_guard, obj, key);
    let entries = w_dict_int_storage(obj);
    let k = crate::listobject::plain_int_w(key);
    entries.getitem(&k)
}

/// Return the insertion-order index selected by an int-strategy lookup.
///
/// # Safety
/// Same as [`w_dict_lookup_int_strategy`].
pub unsafe fn w_dict_index_of_int_strategy(obj: PyObjectRef, key: PyObjectRef) -> Option<usize> {
    lock_dict_refs!(_dict_guard, obj, key);
    w_dict_index_of_int_locked(obj, key)
}

/// [`w_dict_index_of_int_strategy`]'s body for a caller that already holds the
/// dict guard.
///
/// The probe unwraps a machine int and compares it — nothing here allocates, so
/// no collection can run between the caller's `lock_dict_refs!` and the answer,
/// and a second guard would republish the roots the caller is already holding.
///
/// # Safety
/// Same as [`w_dict_index_of_int_strategy`], and the caller holds a
/// `DictOperationGuard` over `obj` from which `obj` and `key` were read.
unsafe fn w_dict_index_of_int_locked(obj: PyObjectRef, key: PyObjectRef) -> Option<usize> {
    w_dict_int_storage(obj).index_of(&crate::listobject::plain_int_w(key))
}

/// Return the live value selected by an int-strategy lookup.
///
/// # Safety
/// Same as [`w_dict_lookup_int_strategy`].
pub unsafe fn w_dict_lookup_or_null_int_strategy(
    obj: PyObjectRef,
    key: PyObjectRef,
) -> Option<PyObjectRef> {
    lock_dict_refs!(_dict_guard, obj, key);
    let index = w_dict_index_of_int_locked(obj, key)?;
    w_dict_int_storage(obj)
        .get_slot(index)
        .map(|(_, &value)| value)
}

/// Return the insertion-order index selected by a Unicode-strategy lookup.
///
/// `dictmultiobject.py getitem_str` routes exact-str keys through the raw
/// string probe (`unicode_eq` is WTF-8 byte equality, lone surrogates
/// included). The helper has no allocating object-key fallback: a miss is
/// a miss, and a non-str key already switched off this strategy.
///
/// # Safety
/// `obj` must point to a valid `W_DictObject` on
/// [`crate::dictmultiobject::UnicodeDictStrategy`].
pub unsafe fn w_dict_index_of_unicode_strategy(
    obj: PyObjectRef,
    key: PyObjectRef,
) -> Option<usize> {
    lock_dict_refs!(_dict_guard, obj, key);
    let idx = w_dict_index_of_unicode_locked(obj, key);
    if idx < 0 { None } else { Some(idx as usize) }
}

/// [`w_dict_index_of_unicode_strategy`]'s body for a caller that already holds
/// the dict guard.
///
/// The type test, the borrow of the key's WTF-8 bytes, the digest and the
/// [`TypeDictLookupKey`] probe (WTF-8 byte equality, never `dict_keys_equal`)
/// all run without allocating, so no collection can run between the caller's
/// `lock_dict_refs!` and the answer, and a second guard would republish the
/// roots the caller is already holding.
///
/// # Safety
/// Same as [`w_dict_index_of_unicode_strategy`], and the caller holds a
/// `DictOperationGuard` over `obj` from which `obj` and `key` were read.
unsafe fn w_dict_index_of_unicode_locked(obj: PyObjectRef, key: PyObjectRef) -> isize {
    if !crate::is_exact_type(key, &crate::STR_TYPE) {
        return -1;
    }
    // The digest `UnicodeKey` stores under (`rstr.py` `LLHelpers.ll_strhash`,
    // `w_str_hash_memoized` / `conditional_call_elidable`). A lone-surrogate
    // exact str is still a key of this table; requiring a UTF-8 `&str` view
    // here would miss a key the table already holds.
    // Miss is `-1` (`rordereddict.py ll_dict_lookup`). The no-hook miss is
    // `has_hash_str_hook` (`dict_eq_hook`): Python-visible `hash("")` is 0,
    // so a zero digest is not by itself "no hook".
    if !crate::dict_eq_hook::has_hash_str_hook() {
        return -1; // no str-hash hook: miss, as before
    }
    let hash = crate::unicodeobject::w_str_hash_memoized(key);
    dict_entries_index_of_unicode_str_hashed(
        w_dict_unicode_storage(obj),
        hash,
        crate::unicodeobject::w_str_storage(key),
    )
}

/// Return the live value selected by a Unicode-strategy lookup.
///
/// `dictmultiobject.py getitem_str` routes exact-str keys through the raw
/// string probe. The index lookup and value read share one dict lock so the
/// insertion-order index cannot be invalidated between the two operations —
/// this guard is that lock, and both steps run under it directly rather than
/// through helpers that take one each.
///
/// # Safety
/// Same as [`w_dict_index_of_unicode_strategy`].
pub unsafe fn w_dict_lookup_or_null_unicode_strategy(
    obj: PyObjectRef,
    key: PyObjectRef,
) -> Option<PyObjectRef> {
    lock_dict_refs!(_dict_guard, obj, key);
    let idx = w_dict_index_of_unicode_locked(obj, key);
    if idx < 0 {
        None
    } else {
        w_dict_unicode_storage(obj)
            .get_slot(idx as usize)
            .map(|(_, &value)| value)
    }
}

/// Internal helper: `IntDictStrategy::delitem` body —
/// `dictmultiobject.py del self.unerase(w_dict.dstorage)[self.unwrap(w_key)]`.
/// Returns `true` if a key was removed.
///
/// look_inside_iff lives on `_ll_dict_del`.
///
/// # Safety
/// Same as [`w_dict_store_int_strategy`].
pub unsafe fn w_dict_delitem_int_strategy(obj: PyObjectRef, key: PyObjectRef) -> bool {
    lock_dict_refs!(_dict_guard, obj, key);
    let dict = &mut *(obj as *mut W_DictObject);
    let entries = &mut *(dict.dstorage as *mut IntDictStorage);
    let k = crate::listobject::plain_int_w(key);
    if entries.remove(&k).is_some() {
        dict.keys_version = dict.keys_version.wrapping_add(1);
        true
    } else {
        false
    }
}

/// Internal helper: `IntDictStrategy::length` body —
/// `dictmultiobject.py len(self.unerase(w_dict.dstorage))`.
///
/// # Safety
/// `obj` must point to a valid `W_DictObject` on
/// [`crate::dictmultiobject::IntDictStrategy`].
#[inline]
pub unsafe fn w_dict_length_int_strategy(obj: PyObjectRef) -> usize {
    majit_ir::icf_identity!(concat!(module_path!(), "::", "w_dict_length_int_strategy"));
    // `AbstractTypedStrategy.length` / `IntDictStrategy`:
    // `len(self.unerase(w_dict.dstorage))` → `getfield num_live_items`.
    let dict = &*(obj as *const W_DictObject);
    (*(dict.dstorage as *const IntDictStorage)).num_live_items
}

/// Internal helper: `IntDictStrategy::items` body —
/// `dictmultiobject.py items` walks the typed storage and
/// wraps each i64 key via `self.wrap` (`:1342 wrap=newint`).
///
/// # Safety
/// Same as [`w_dict_length_int_strategy`].
pub unsafe fn w_dict_items_int_strategy(obj: PyObjectRef) -> Vec<(PyObjectRef, PyObjectRef)> {
    lock_dict_refs!(_dict_guard, obj);
    // The result is a Rust-heap Vec the collector never walks and one key is
    // wrapped per entry, so a pair pushed early would be pre-move by the next
    // wrap.  Accumulate the run in root slots — each value re-read from the
    // traced storage after its own iteration's wrap — and copy it out at the
    // end.
    let roots = crate::gc_roots::push_roots();
    let base = roots.base();
    let entries = w_dict_int_storage(obj);
    let len = entries.len();
    // A slot is not a position: a deleted entry leaves a tombstone the walk
    // steps over (`rordereddict.py:1373`).  `len` still counts the live pairs,
    // which is exactly how many root slots the loop publishes.
    let mut next = 0;
    while let Some(i) = entries.next_valid_slot(next) {
        let w_key = crate::w_int_new(*entries.get_slot(i).unwrap().0);
        roots.publish(&[w_key, *entries.get_slot(i).unwrap().1]);
        next = i + 1;
    }
    let mut items = Vec::with_capacity(len);
    let mut i = 0;
    while i < len {
        items.push((roots.get(base + 2 * i), roots.get(base + 2 * i + 1)));
        i += 1;
    }
    items
}

/// Internal helper: `IntDictStrategy::clear` body —
/// `dictmultiobject.py self.unerase(w_dict.dstorage).clear()`.
///
/// # Safety
/// Same as [`w_dict_length_int_strategy`].
pub unsafe fn w_dict_clear_int_strategy(obj: PyObjectRef) {
    lock_dict_refs!(_dict_guard, obj);
    let dict = &mut *(obj as *mut W_DictObject);
    let entries = &mut *(dict.dstorage as *mut IntDictStorage);
    entries.clear();
}

/// `dictmultiobject.py AbstractTypedStrategy.switch_to_object_strategy`
/// for `IntDictStrategy` — rebuild the erased `{}` on the object shape, refill
/// it with `newint(key)` keys, then relabel the dict.
///
/// Residualised (`@dont_look_inside`, `rlib/jit.py`) even though upstream
/// carries no marker here: upstream can trace the body because every step is an
/// RPython dict primitive the JIT models (`ll_newdict`,
/// `ll_dict_setitem`'s `look_inside_iff(isvirtual)`), whereas the whole body is
/// `IndexMap` — an external crate with no lowering at all — so the last
/// modellable point is the call itself.
///
/// Returns `true` only after `install_object_dict_storage`.  A failed wrap,
/// table, box, or fill leaves the typed strategy/storage in place and returns
/// `false` with the collector exception pending
/// (`AbstractTypedStrategy.switch_to_object_strategy`).
///
/// # Safety
/// `w_dict` must be a valid `W_DictObject` on `IntDictStrategy`.
#[majit_macros::dont_look_inside]
pub unsafe fn w_dict_switch_int_to_object_strategy(w_dict: PyObjectRef) -> bool {
    lock_dict_refs!(_dict_guard, w_dict);
    // Three separate hazards, one bracket.  The receiver moves, so the field
    // stores at the end must go through a reloaded word.  Each wrapped key is
    // minted inside the loop and is reachable from nothing the collector walks
    // until the new table is attached.  And the new table is a Rust-heap map:
    // a pair copied into it early would be pre-move by the next iteration's
    // mint.  So the run is accumulated in root slots and the table is filled
    // from those slots once every allocation is behind us.
    let roots = crate::gc_roots::push_roots();
    let dict_slot = roots.base();
    let w_dict = roots.pin_root(w_dict);
    // Borrow the old typed box (its field stays live, so it is traced
    // while the migration allocates keys); after the store the box is
    // unreachable and the sweep reclaims it.
    let old = &*((*(w_dict as *const W_DictObject)).dstorage as *const IntDictStorage);
    let len = old.len();
    let table = object_dict_storage_with_capacity(len);
    if crate::gc_hook::gc_alloc_failed_pending() {
        return false;
    }
    let new_storage =
        crate::gc_storage::gc_alloc_young_storage_box(table, object_dict_storage_gc_type_id());
    if crate::gc_hook::gc_alloc_failed_pending() && new_storage.is_null() {
        return false;
    }
    let dest_slot = roots.pin_roots(&[new_storage as PyObjectRef]);
    let mut hashes = Vec::with_capacity(len);
    let pairs_base = dest_slot + 1;
    // A slot is not a position: a deleted entry leaves a tombstone the walk
    // steps over (`rordereddict.py:1373`).  `len` still counts the live pairs,
    // which is exactly how many the loop publishes.
    let mut next = 0;
    while let Some(i) = {
        let old =
            &*((*(roots.get(dict_slot) as *const W_DictObject)).dstorage as *const IntDictStorage);
        old.next_valid_slot(next)
    } {
        let old =
            &*((*(roots.get(dict_slot) as *const W_DictObject)).dstorage as *const IntDictStorage);
        let k = *old.get_slot(i).unwrap().0;
        let w_key = crate::w_int_new(k);
        if crate::gc_hook::gc_alloc_failed_pending() && w_key.is_null() {
            return false;
        }
        let dest = roots.get(dest_slot) as *const ObjectDictStorage;
        let (object_key, hash) = object_key_for(dest, w_key);
        // Take the value only now: the old table is traced, so re-reading the
        // slot after this iteration's allocations yields the current word.
        let old =
            &*((*(roots.get(dict_slot) as *const W_DictObject)).dstorage as *const IntDictStorage);
        let v = *old.get_slot(i).unwrap().1;
        hashes.push(hash);
        roots.publish(&[object_key.0, v]);
        next = i + 1;
    }
    let new_map = &mut *(roots.get(dest_slot) as *mut ObjectDictStorage);
    // `ll_getitem_fast` on the hash/pair arrays, not `Enumerate`.
    let hash_p = hashes.as_ptr();
    let mut i = 0usize;
    while i < hashes.len() {
        let obj = roots.get(pairs_base + 2 * i);
        let value = roots.get(pairs_base + 2 * i + 1);
        new_map.insert_with_hash(*hash_p.add(i) as u64, ObjectKey(obj), value);
        if crate::gc_hook::gc_alloc_failed_pending() {
            return false;
        }
        i += 1;
    }
    install_object_dict_storage(roots.get(dict_slot), new_storage);
    true
}

/// Internal helper: `BytesDictStrategy::setitem` body —
/// `dictmultiobject.py` direct typed-storage write.  Caller
/// must have already verified `is_correct_type(w_key)`.
///
/// look_inside_iff lives on `ll_dict_setitem_lookup_done`.
///
/// Returns the status word of [`w_dict_store_int_strategy`].
///
/// # Safety
/// `obj` must point to a valid `W_DictObject` on
/// [`crate::dictmultiobject::BytesDictStrategy`]; `key` must be a
/// `W_BytesObject`.
pub unsafe fn w_dict_store_bytes_strategy(
    obj: PyObjectRef,
    key: PyObjectRef,
    value: PyObjectRef,
) -> i64 {
    lock_dict_refs!(_dict_guard, obj, key, value);
    let dict = &mut *(obj as *mut W_DictObject);
    let entries = &mut *(dict.dstorage as *mut BytesDictStorage);
    let k = BytesKey(crate::w_bytes_block(key) as *mut crate::bytesobject::BytesBlock);
    entries.insert(k, value);
    if crate::gc_hook::gc_alloc_failed_pending() {
        return -1;
    }
    0
}

/// Internal helper: `BytesDictStrategy::setdefault` body —
/// `dictmultiobject.py AbstractTypedStrategy.setdefault`.  Caller must
/// have already verified `is_correct_type(w_key)`.
///
/// `Some` is the stored value; `None` means the default was stored, or its
/// allocation failed and the exception is pending. The caller tells them
/// apart and returns its rooted default.
///
/// # Safety
/// Same as [`w_dict_store_bytes_strategy`].
pub unsafe fn w_dict_setdefault_bytes_strategy(
    obj: PyObjectRef,
    key: PyObjectRef,
    value: PyObjectRef,
) -> Option<PyObjectRef> {
    lock_dict_refs!(_dict_guard, obj, key, value);
    let dict = &mut *(obj as *mut W_DictObject);
    let entries = &mut *(dict.dstorage as *mut BytesDictStorage);
    let k = BytesKey(crate::w_bytes_block(key) as *mut crate::bytesobject::BytesBlock);
    entries.setdefault(k, value)
}

/// Internal helper: `BytesDictStrategy::getitem` body —
/// `dictmultiobject.py`.  Caller must have already verified
/// `is_correct_type(w_key)`.
///
/// look_inside_iff lives on `ll_dict_lookup`.
///
/// # Safety
/// Same as [`w_dict_store_bytes_strategy`].
pub unsafe fn w_dict_lookup_bytes_strategy(
    obj: PyObjectRef,
    key: PyObjectRef,
) -> Option<PyObjectRef> {
    lock_dict_refs!(_dict_guard, obj, key);
    let entries = w_dict_bytes_storage(obj);
    let k = BytesKey(crate::w_bytes_block(key) as *mut crate::bytesobject::BytesBlock);
    entries.getitem(&k)
}

/// Internal helper: `BytesDictStrategy::delitem` body —
/// `dictmultiobject.py`.  Returns `true` if a key was removed.
///
/// # Safety
/// Same as [`w_dict_store_bytes_strategy`].
pub unsafe fn w_dict_delitem_bytes_strategy(obj: PyObjectRef, key: PyObjectRef) -> bool {
    lock_dict_refs!(_dict_guard, obj, key);
    let dict = &mut *(obj as *mut W_DictObject);
    let entries = &mut *(dict.dstorage as *mut BytesDictStorage);
    let k = BytesKey(crate::w_bytes_block(key) as *mut crate::bytesobject::BytesBlock);
    if entries.remove(&k).is_some() {
        dict.keys_version = dict.keys_version.wrapping_add(1);
        true
    } else {
        false
    }
}

/// Internal helper: `BytesDictStrategy::length` body.
///
/// # Safety
/// Same as [`w_dict_bytes_storage`].
#[inline]
pub unsafe fn w_dict_length_bytes_strategy(obj: PyObjectRef) -> usize {
    majit_ir::icf_identity!(concat!(
        module_path!(),
        "::",
        "w_dict_length_bytes_strategy"
    ));
    // `AbstractTypedStrategy.length` / `BytesDictStrategy`:
    // `len(self.unerase(w_dict.dstorage))` → `getfield num_live_items`.
    let dict = &*(obj as *const W_DictObject);
    (*(dict.dstorage as *const BytesDictStorage)).num_live_items
}

/// Internal helper: `BytesDictStrategy::items` body —
/// `dictmultiobject.py` with `wrap = newbytes` per
/// `:1234-1235`.
///
/// # Safety
/// Same as [`w_dict_bytes_storage`].
pub unsafe fn w_dict_items_bytes_strategy(obj: PyObjectRef) -> Vec<(PyObjectRef, PyObjectRef)> {
    lock_dict_refs!(_dict_guard, obj);
    // Accumulated in root slots for [`w_dict_items_int_strategy`]'s reason.
    let roots = crate::gc_roots::push_roots();
    let base = roots.base();
    let entries = w_dict_bytes_storage(obj);
    let len = entries.len();
    // A slot is not a position: a deleted entry leaves a tombstone the walk
    // steps over (`rordereddict.py:1373`).  `len` still counts the live pairs,
    // which is exactly how many root slots the loop publishes.
    let mut next = 0;
    while let Some(i) = entries.next_valid_slot(next) {
        let w_key = crate::w_bytes_from_block(entries.get_slot(i).unwrap().0.0);
        roots.publish(&[w_key, *entries.get_slot(i).unwrap().1]);
        next = i + 1;
    }
    let mut items = Vec::with_capacity(len);
    let mut i = 0;
    while i < len {
        items.push((roots.get(base + 2 * i), roots.get(base + 2 * i + 1)));
        i += 1;
    }
    items
}

/// Internal helper: `BytesDictStrategy::clear` body.
///
/// # Safety
/// Same as [`w_dict_bytes_storage`].
pub unsafe fn w_dict_clear_bytes_strategy(obj: PyObjectRef) {
    lock_dict_refs!(_dict_guard, obj);
    let dict = &mut *(obj as *mut W_DictObject);
    let entries = &mut *(dict.dstorage as *mut BytesDictStorage);
    entries.clear();
}

/// [`w_dict_switch_int_to_object_strategy`] for `BytesDictStrategy`, refilling
/// with `newbytes(key)` keys.  Residualised for the same reason.
///
/// Returns `true` only after `install_object_dict_storage`.  A failed wrap,
/// table, box, or fill leaves the typed strategy/storage in place and returns
/// `false` with the collector exception pending
/// (`AbstractTypedStrategy.switch_to_object_strategy`).
///
/// # Safety
/// `w_dict` must be a valid `W_DictObject` on `BytesDictStrategy`.
#[majit_macros::dont_look_inside]
pub unsafe fn w_dict_switch_bytes_to_object_strategy(w_dict: PyObjectRef) -> bool {
    lock_dict_refs!(_dict_guard, w_dict);
    // Rooted exactly as [`w_dict_switch_int_to_object_strategy`] is, for the
    // same three reasons.
    let roots = crate::gc_roots::push_roots();
    let dict_slot = roots.base();
    let w_dict = roots.pin_root(w_dict);
    let old = &*((*(w_dict as *const W_DictObject)).dstorage as *const BytesDictStorage);
    let len = old.len();
    let table = object_dict_storage_with_capacity(len);
    if crate::gc_hook::gc_alloc_failed_pending() {
        return false;
    }
    let new_storage =
        crate::gc_storage::gc_alloc_young_storage_box(table, object_dict_storage_gc_type_id());
    if crate::gc_hook::gc_alloc_failed_pending() && new_storage.is_null() {
        return false;
    }
    let dest_slot = roots.pin_roots(&[new_storage as PyObjectRef]);
    let mut hashes = Vec::with_capacity(len);
    let pairs_base = dest_slot + 1;
    // A slot is not a position, as in [`w_dict_switch_int_to_object_strategy`].
    let mut next = 0;
    while let Some(i) = {
        let old = &*((*(roots.get(dict_slot) as *const W_DictObject)).dstorage
            as *const BytesDictStorage);
        old.next_valid_slot(next)
    } {
        let old = &*((*(roots.get(dict_slot) as *const W_DictObject)).dstorage
            as *const BytesDictStorage);
        let w_key = crate::w_bytes_from_block(old.get_slot(i).unwrap().0.0);
        if crate::gc_hook::gc_alloc_failed_pending() && w_key.is_null() {
            return false;
        }
        let dest = roots.get(dest_slot) as *const ObjectDictStorage;
        let (object_key, hash) = object_key_for(dest, w_key);
        let old = &*((*(roots.get(dict_slot) as *const W_DictObject)).dstorage
            as *const BytesDictStorage);
        let v = *old.get_slot(i).unwrap().1;
        hashes.push(hash);
        roots.publish(&[object_key.0, v]);
        next = i + 1;
    }
    let new_map = &mut *(roots.get(dest_slot) as *mut ObjectDictStorage);
    let hash_p = hashes.as_ptr();
    let mut i = 0usize;
    while i < hashes.len() {
        let obj = roots.get(pairs_base + 2 * i);
        let value = roots.get(pairs_base + 2 * i + 1);
        new_map.insert_with_hash(*hash_p.add(i) as u64, ObjectKey(obj), value);
        if crate::gc_hook::gc_alloc_failed_pending() {
            return false;
        }
        i += 1;
    }
    install_object_dict_storage(roots.get(dict_slot), new_storage);
    true
}

/// [`w_dict_switch_int_to_object_strategy`] for `UnicodeDictStrategy`.  `wrap`
/// is the identity, so the refill keeps the stored key objects.  The
/// destination table is built first: it owns the `fnkeyhash` that hashes each
/// key.  Residualised for the same reason.
///
/// Returns `true` only after `install_object_dict_storage`.  A failed table,
/// box, or fill leaves the typed strategy/storage in place and returns
/// `false` with the collector exception pending
/// (`AbstractTypedStrategy.switch_to_object_strategy`).
///
/// # Safety
/// `w_dict` must be a valid `W_DictObject` on [`UnicodeDictStrategy`].
#[majit_macros::dont_look_inside]
pub unsafe fn w_dict_switch_unicode_to_object_strategy(w_dict: PyObjectRef) -> bool {
    lock_dict_refs!(_dict_guard, w_dict);
    let roots = crate::gc_roots::push_roots();
    let dict_slot = roots.base();
    let w_dict = roots.pin_root(w_dict);
    let old = w_dict_unicode_storage(w_dict);
    let len = old.len();
    let table = object_dict_storage_with_capacity(len);
    if crate::gc_hook::gc_alloc_failed_pending() {
        return false;
    }
    let new_storage =
        crate::gc_storage::gc_alloc_young_storage_box(table, object_dict_storage_gc_type_id());
    if crate::gc_hook::gc_alloc_failed_pending() && new_storage.is_null() {
        return false;
    }
    let dest_slot = roots.pin_roots(&[new_storage as PyObjectRef]);
    let mut hashes = Vec::with_capacity(len);
    let pairs_base = dest_slot + 1;
    let mut next = 0;
    while let Some(i) = {
        let old = w_dict_unicode_storage(roots.get(dict_slot));
        old.next_valid_slot(next)
    } {
        let old = w_dict_unicode_storage(roots.get(dict_slot));
        let w_key = old.get_slot(i).unwrap().0.0;
        let dest = roots.get(dest_slot) as *const ObjectDictStorage;
        let (object_key, hash) = object_key_for(dest, w_key);
        let old = w_dict_unicode_storage(roots.get(dict_slot));
        let v = *old.get_slot(i).unwrap().1;
        hashes.push(hash);
        roots.publish(&[object_key.0, v]);
        next = i + 1;
    }
    let new_map = &mut *(roots.get(dest_slot) as *mut ObjectDictStorage);
    let hash_p = hashes.as_ptr();
    let mut i = 0usize;
    while i < hashes.len() {
        let obj = roots.get(pairs_base + 2 * i);
        let value = roots.get(pairs_base + 2 * i + 1);
        new_map.insert_with_hash(*hash_p.add(i) as u64, ObjectKey(obj), value);
        if crate::gc_hook::gc_alloc_failed_pending() {
            return false;
        }
        i += 1;
    }
    install_object_dict_storage(roots.get(dict_slot), new_storage);
    true
}

/// Internal helper: `UnicodeDictStrategy::setitem` body —
/// `dictmultiobject.py AbstractTypedStrategy.setitem`
/// `self.unerase(w_dict.dstorage)[self.unwrap(w_key)] = w_value`.  Caller
/// must have already verified `is_correct_type(w_key)`.
///
/// An overwrite keeps the key object already stored.
///
/// look_inside_iff lives on `ll_dict_setitem_lookup_done`.
///
/// Returns the status word of [`w_dict_store_int_strategy`].
///
/// # Safety
/// `obj` must point to a valid `W_DictObject` on
/// [`UnicodeDictStrategy`]; `key` must be an exact
/// `W_UnicodeObject`.
pub unsafe fn w_dict_store_unicode_strategy(
    obj: PyObjectRef,
    key: PyObjectRef,
    value: PyObjectRef,
) -> i64 {
    lock_dict_refs!(_dict_guard, obj, key, value);
    let dict = &mut *(obj as *mut W_DictObject);
    let entries = &mut *(dict.dstorage as *mut UnicodeDictStorage);
    entries.insert(UnicodeKey(key), value);
    if crate::gc_hook::gc_alloc_failed_pending() {
        return -1;
    }
    0
}

/// Internal helper: `UnicodeDictStrategy::setdefault` body —
/// `dictmultiobject.py AbstractTypedStrategy.setdefault`.  Caller must
/// have already verified `is_correct_type(w_key)`.
///
/// `Some` is the stored value; `None` means the default was stored, or its
/// allocation failed and the exception is pending. The caller tells them
/// apart and returns its rooted default.
///
/// # Safety
/// Same as [`w_dict_store_unicode_strategy`].
pub unsafe fn w_dict_setdefault_unicode_strategy(
    obj: PyObjectRef,
    key: PyObjectRef,
    value: PyObjectRef,
) -> Option<PyObjectRef> {
    lock_dict_refs!(_dict_guard, obj, key, value);
    let dict = &mut *(obj as *mut W_DictObject);
    let entries = &mut *(dict.dstorage as *mut UnicodeDictStorage);
    entries.setdefault(UnicodeKey(key), value)
}

/// Internal helper: `UnicodeDictStrategy::getitem` body —
/// `dictmultiobject.py AbstractTypedStrategy.getitem`.  Caller must have
/// already verified `is_correct_type(w_key)`.  `unicode_hash` / `unicode_eq`
/// run no user code, so the probe cannot raise.
///
/// look_inside_iff lives on `ll_dict_lookup`.
///
/// # Safety
/// Same as [`w_dict_store_unicode_strategy`].
pub unsafe fn w_dict_lookup_unicode_strategy(
    obj: PyObjectRef,
    key: PyObjectRef,
) -> Option<PyObjectRef> {
    lock_dict_refs!(_dict_guard, obj, key);
    w_dict_unicode_storage(obj).getitem(&UnicodeKey(key))
}

/// Internal helper: `UnicodeDictStrategy::delitem` body —
/// `dictmultiobject.py AbstractTypedStrategy.delitem`.  Returns `true` if a
/// key was removed.
///
/// # Safety
/// Same as [`w_dict_store_unicode_strategy`].
pub unsafe fn w_dict_delitem_unicode_strategy(obj: PyObjectRef, key: PyObjectRef) -> bool {
    lock_dict_refs!(_dict_guard, obj, key);
    let dict = &mut *(obj as *mut W_DictObject);
    let entries = &mut *(dict.dstorage as *mut UnicodeDictStorage);
    if entries.remove(&UnicodeKey(key)).is_some() {
        dict.keys_version = dict.keys_version.wrapping_add(1);
        true
    } else {
        false
    }
}

/// Internal helper: `UnicodeDictStrategy::length` body.
///
/// # Safety
/// Same as [`w_dict_unicode_storage`].
#[inline]
pub unsafe fn w_dict_length_unicode_strategy(obj: PyObjectRef) -> usize {
    majit_ir::icf_identity!(concat!(
        module_path!(),
        "::",
        "w_dict_length_unicode_strategy"
    ));
    // `AbstractTypedStrategy.length`: `len(self.unerase(w_dict.dstorage))` →
    // `getfield num_live_items`.
    let dict = &*(obj as *const W_DictObject);
    (*(dict.dstorage as *const UnicodeDictStorage)).num_live_items
}

/// Internal helper: `UnicodeDictStrategy::items` body.  `wrap` returns the
/// stored key, so the walk allocates no object.
///
/// # Safety
/// Same as [`w_dict_unicode_storage`].
pub unsafe fn w_dict_items_unicode_strategy(obj: PyObjectRef) -> Vec<(PyObjectRef, PyObjectRef)> {
    lock_dict_refs!(_dict_guard, obj);
    let entries = w_dict_unicode_storage(obj);
    let mut items = Vec::new();
    let mut slot = 0;
    while let Some(i) = entries.next_valid_slot(slot) {
        let (k, v) = entries.get_slot(i).unwrap();
        items.push((k.0, *v));
        slot = i + 1;
    }
    items
}

/// `dictmultiobject.py UNROLL_CUTOFF`.
const UNROLL_CUTOFF: usize = 5;

/// `AbstractTypedStrategy._unrolling_heuristic` for
/// `UnicodeDictStrategy.view_as_kwargs`.
fn w_dict_view_as_kwargs_unicode_strategy_iff(obj: PyObjectRef) -> bool {
    unsafe {
        let storage = w_dict_unicode_storage(obj);
        majit_rlib::jit::loop_unrolling_heuristic(storage, storage.len(), UNROLL_CUTOFF)
    }
}

/// `UnicodeDictStrategy.view_as_kwargs`:
/// `@jit.look_inside_iff(lambda self, w_dict: w_dict._unrolling_heuristic())`.
///
/// # Safety
/// Same as [`w_dict_unicode_storage`].
#[majit_macros::look_inside_iff(w_dict_view_as_kwargs_unicode_strategy_iff)]
pub unsafe fn w_dict_view_as_kwargs_unicode_strategy(
    obj: PyObjectRef,
) -> (*mut crate::FixedObjectArray, *mut crate::FixedObjectArray) {
    lock_dict_refs!(_dict_guard, obj);
    let entries = w_dict_unicode_storage(obj);
    let l = entries.len();
    let keys = crate::object_array::alloc_object_array_young_nonmoving_clear(l as i64);
    if keys.is_null() {
        return (std::ptr::null_mut(), std::ptr::null_mut());
    }
    let values = crate::object_array::alloc_object_array_young_nonmoving_clear(l as i64);
    if values.is_null() {
        return (std::ptr::null_mut(), std::ptr::null_mut());
    }
    let mut i = 0;
    let mut slot = 0;
    while let Some(s) = entries.next_valid_slot(slot) {
        let (k, v) = entries.get_slot(s).unwrap();
        (*keys).set_ref(i, k.0);
        (*values).set_ref(i, *v);
        i += 1;
        slot = s + 1;
    }
    (keys, values)
}

/// `dictmultiobject.py UnicodeDictStrategy.w_keys` — the stored key objects,
/// without reading the values.
///
/// # Safety
/// Same as [`w_dict_unicode_storage`].
pub unsafe fn w_dict_keys_unicode_strategy(obj: PyObjectRef) -> Vec<PyObjectRef> {
    lock_dict_refs!(_dict_guard, obj);
    let entries = w_dict_unicode_storage(obj);
    let mut keys = Vec::with_capacity(entries.len());
    let mut slot = 0;
    while let Some(i) = entries.next_valid_slot(slot) {
        let (k, _) = entries.get_slot(i).unwrap();
        keys.push(k.0);
        slot = i + 1;
    }
    keys
}

/// Internal helper: `UnicodeDictStrategy::clear` body.
///
/// # Safety
/// Same as [`w_dict_unicode_storage`].
pub unsafe fn w_dict_clear_unicode_strategy(obj: PyObjectRef) {
    lock_dict_refs!(_dict_guard, obj);
    let dict = &mut *(obj as *mut W_DictObject);
    let entries = &mut *(dict.dstorage as *mut UnicodeDictStorage);
    entries.clear();
}

/// Internal helper: `ObjectDictStrategy::items` body for pyre's
/// W_DictObject — clones the authoritative storage. Called only from the
/// strategy trait impl to avoid recursion through `w_dict_items`.
///
/// # Safety
/// `obj` must point to a valid `W_DictObject`.
pub unsafe fn w_dict_items_object_strategy(obj: PyObjectRef) -> Vec<(PyObjectRef, PyObjectRef)> {
    lock_dict_refs!(_dict_guard, obj);
    let dict = &*(obj as *const W_DictObject);
    let entries = &*(dict.dstorage as *const ObjectDictStorage);
    let mut items = Vec::with_capacity(entries.len());
    let mut slot = 0;
    while let Some(i) = entries.next_valid_slot(slot) {
        let (k, v) = entries.get_slot(i).unwrap();
        items.push((k.0, *v));
        slot = i + 1;
    }
    items
}

/// Collect wrapped keys directly from an object-strategy dict,
/// mirroring [`w_dict_items_object_strategy`] without allocating/copying values.
///
/// # Safety
/// `obj` must be a valid `W_DictObject` whose `dstorage` is `ObjectDictStorage`.
pub unsafe fn w_dict_keys_object_strategy(obj: PyObjectRef) -> Vec<PyObjectRef> {
    lock_dict_refs!(_dict_guard, obj);
    let dict = &*(obj as *const W_DictObject);
    let entries = &*(dict.dstorage as *const ObjectDictStorage);
    let mut keys = Vec::with_capacity(entries.len());
    let mut slot = 0;
    while let Some(i) = entries.next_valid_slot(slot) {
        let (k, _) = entries.get_slot(i).unwrap();
        keys.push(k.0);
        slot = i + 1;
    }
    keys
}

/// `rordereddict.py ll_call_lookup_function` — the `dict.lookup` oopspec
/// residual, answering the entry index for `w_key` (or -1 for a miss) under a
/// hash the caller already computed.
///
/// `flag` is the `FLAG_LOOKUP` / `FLAG_STORE` / `FLAG_DELETE` selector
/// `ll_dict_lookup` takes (`rordereddict.py`), and **only
/// `FLAG_LOOKUP` is implemented here**.  The argument exists because the
/// optimizer reads it off `arg(4)` (`heap.py`) and requires it to be a
/// constant; the recorder only ever emits 0.
///
/// The other two are not "the same answer" — they are not expressible.  On a
/// miss `FLAG_STORE` answers the free slot the caller is to write into, and
/// `FLAG_DELETE` walks to the tombstone, both of which read the free-slot
/// bookkeeping an `IndexMap` does not keep.  This helper answers -1 for every
/// miss, so a store or delete lookup would be wrong rather than merely
/// conservative.
///
/// The recorder guards a Unicode-strategy dict, whose keys are exact `str`s:
/// that arm's comparisons are `unicode_eq` and cannot call back.  A dict that
/// has since switched is probed on its object table under the callback-free
/// bracket: a pair that would need user code breaks the probe and reports a
/// miss, which side-exits the compiled trace to the generic residual rather
/// than running `__eq__` inside a call the recorder promised cannot raise.  Any
/// other strategy answers a miss.
///
/// The object parameters are spelled `*mut PyObject` rather than
/// [`PyObjectRef`]: `dont_look_inside_cannot_raise` decides syntactically
/// whether it can emit the `__majit_call_target_*` word-ABI trampoline, and
/// an alias path is not a raw-pointer token, so the alias spelling silently
/// yields no trampoline — which is what the wasm backend's `call_indirect`
/// needs.
///
/// The table read holds the dict's own lock, like every other reader of
/// `dstorage`, so a concurrent `setitem` cannot resize the `IndexMap` under the
/// scan.  Holding it across the probe cannot deadlock: the table's `fnkeyeq`
/// for a Unicode table is exact-str WTF-8 equality, and a pair the builtin
/// ladder cannot decide breaks the callback-free bracket instead — so nothing
/// under the lock can re-enter a dict operation.
///
/// # Safety
/// `w_dict` must be a live regular `W_DictObject`, `w_key` a live exact `str`,
/// and `hash` the digest `object_key_for` produces for it.
#[majit_macros::dont_look_inside_cannot_raise]
pub unsafe fn w_dict_unicode_lookup_index(
    w_dict: *mut PyObject,
    w_key: *mut PyObject,
    hash: i64,
    flag: i64,
) -> i64 {
    debug_assert_eq!(flag, 0, "only FLAG_LOOKUP is implemented");
    lock_dict_refs!(_dict_guard, w_dict, w_key);
    let found = match w_dict_get_strategy(w_dict).strategy_kind() {
        StrategyKind::Unicode => {
            w_dict_unicode_storage(w_dict).index_of_with_hash(hash as u64, &UnicodeKey(w_key))
        }
        StrategyKind::Object => {
            let entries = w_dict_object_storage(w_dict);
            crate::dict_eq_hook::begin_callback_free_probe();
            let found = entries.index_of_with_hash(hash as u64, &ObjectKey(w_key));
            let probe_needed_user_code = crate::dict_eq_hook::end_callback_free_probe();
            if probe_needed_user_code { None } else { found }
        }
        _ => None,
    };
    match found {
        Some(i) => i as i64,
        None => -1,
    }
}

/// `rstr.ll_strhash` — the digest [`object_key_for`] caches for an exact `str`
/// key, isolated so a recorder that has already guarded the key's exact type
/// can emit it as one elidable call and let the optimizer hoist it out of a
/// loop.  Memoized on the string object, content-derived and identity-stable,
/// which is what `@jit.elidable` asserts.
///
/// `w_key` is spelled `*mut PyObject` for [`w_dict_unicode_lookup_index`]'s
/// reason.
///
/// # Safety
/// `w_key` must be a live exact `str`.
#[majit_macros::dont_look_inside]
pub unsafe fn w_dict_unicode_key_hash(w_key: *mut PyObject) -> i64 {
    crate::unicodeobject::w_str_hash_memoized(w_key)
}

/// `rordereddict.py ll_dict_getitem` — the value half of the lookup, read
/// at the entry index [`w_dict_unicode_lookup_index`] settled on, and answering
/// null for anything the index no longer describes.
///
/// The index is re-validated against the key that produced it, because the two
/// halves are two residuals and the lock is not held across the gap.  Upstream
/// runs them as one translated sequence under the GIL and can index straight
/// in; here another thread's `del` compacts the table (`IndexMap::shift_remove`
/// closes the hole), so an index that was in range and correct at lookup time
/// can name a *different* live key by the time it is read.  A bounds check does
/// not see that — the index is still in range — and the answer would be a wrong
/// value rather than a crash.  Re-validating also makes the optimizer's own CSE
/// safe: `_optimize_call_dict_lookup` may delete a repeat of the same
/// `(dict, key)` probe, so the index arriving here can have been produced by an
/// earlier iteration.
///
/// The strategy is re-checked under the lock for the same reason: the trace
/// guarded it before the call, and each strategy has its own table to read.
///
/// A null answer fails the caller's `GuardNonnull` and side-exits to the generic
/// residual, which redoes the whole subscript.
///
/// # Safety
/// `obj` must be a live regular `W_DictObject` (not a module dict), and `hash`
/// the digest `object_key_for` produces for `w_key`.
pub unsafe fn w_dict_unicode_value_at_checked(
    obj: PyObjectRef,
    index: usize,
    w_key: PyObjectRef,
    hash: i64,
) -> PyObjectRef {
    lock_dict_refs!(_dict_guard, obj, w_key);
    match w_dict_get_strategy(obj).strategy_kind() {
        StrategyKind::Unicode => {
            let entries = w_dict_unicode_storage(obj);
            let Some((entry_key, &value)) = entries.get_slot(index) else {
                return std::ptr::null_mut();
            };
            if entries.slot_hash(index) == Some(hash as u64) && *entry_key == UnicodeKey(w_key) {
                value
            } else {
                std::ptr::null_mut()
            }
        }
        StrategyKind::Object => {
            let entries = w_dict_object_storage(obj);
            let Some((entry_key, &value)) = entries.get_slot(index) else {
                return std::ptr::null_mut();
            };
            if entries.slot_hash(index) != Some(hash as u64) {
                return std::ptr::null_mut();
            }
            crate::dict_eq_hook::begin_callback_free_probe();
            let ladder = dict_keys_equal(entry_key.0, w_key);
            let probe_needed_user_code = crate::dict_eq_hook::end_callback_free_probe();
            if probe_needed_user_code || !ladder {
                return std::ptr::null_mut();
            }
            if entries.ll_keyeq_custom(*entry_key, ObjectKey(w_key)) {
                value
            } else {
                std::ptr::null_mut()
            }
        }
        _ => std::ptr::null_mut(),
    }
}

/// Overwrite the value already stored at `index` when that slot still holds
/// `w_key`.
///
/// `typedef.py` `TypeCache.build` assigns the copied `GetSetProperty` back
/// onto the key the raw dict already contains. The hit arm of
/// Internal helper: `ModuleDictStrategy::items` body for pyre's
/// W_ModuleDictObject — branches on `is_object_strategy` and emits
/// from whichever storage half is live.  Called only from the
/// strategy trait impl to avoid recursion through `w_dict_items`.
/// # Safety
/// `obj` must point to a valid `W_ModuleDictObject`.
pub unsafe fn w_module_dict_items_inner(obj: PyObjectRef) -> Vec<(PyObjectRef, PyObjectRef)> {
    lock_dict_refs!(_module_guard, obj);
    if let Some(entries) = w_module_dict_object_storage(obj) {
        let mut items = Vec::new();
        let mut slot = 0;
        while let Some(i) = entries.next_valid_slot(slot) {
            let (k, v) = entries.get_slot(i).unwrap();
            items.push((k.0, *v));
            slot = i + 1;
        }
        items
    } else {
        // Wrapping a stored block allocates, so a value zipped in before a
        // later wrap would be pre-move in the Rust-heap result. Pin every
        // stored block, wrap those into root slots, then walk the values —
        // which the cell storage keeps traced. Re-derive the strategy from
        // the pinned dict after every `_wrapkey` / `unwrap_cell`: the box is
        // `malloc_fixedsize` and can move.
        let roots = crate::gc_roots::push_roots();
        let mut key_blocks = Vec::new();
        let mut slot = 0usize;
        loop {
            let obj = _module_guard.root(0);
            let strategy = &*w_module_dict_get_strategy(obj);
            let storage = w_module_dict_module_storage(obj);
            let Some(i) = strategy.next_entry_slot(storage, slot) else {
                break;
            };
            let block = storage.get_slot(i).map(|(k, _)| k.0).unwrap();
            key_blocks.push(block as PyObjectRef);
            slot = i + 1;
        }
        let n = key_blocks.len();
        let blocks_base = roots.pin_roots(&key_blocks);
        let mut keys_base = 0usize;
        for i in 0..n {
            let slot = roots.pin_roots(&[crate::celldict::_wrapkey(
                roots.get(blocks_base + i) as *mut Utf8Str
            )]);
            if i == 0 {
                keys_base = slot;
            }
        }
        let mut values_base = 0usize;
        slot = 0;
        let mut out = 0usize;
        while out < n {
            let obj = _module_guard.root(0);
            let strategy = &*w_module_dict_get_strategy(obj);
            let storage = w_module_dict_module_storage(obj);
            let Some(i) = strategy.next_entry_slot(storage, slot) else {
                break;
            };
            let value = strategy.nth_unwrapped_value(storage, i).unwrap();
            let value_slot = roots.pin_roots(&[value]);
            if out == 0 {
                values_base = value_slot;
            }
            out += 1;
            slot = i + 1;
        }
        let mut items = Vec::with_capacity(n);
        for i in 0..n {
            items.push((roots.get(keys_base + i), roots.get(values_base + i)));
        }
        items
    }
}

/// `celldict.py ModuleDictStrategy.w_keys` — wrap stored key blocks without
/// touching or unwrapping any cell values.
///
/// # Safety
/// `obj` must point to a valid `W_ModuleDictObject`.
pub unsafe fn w_module_dict_keys_inner(obj: PyObjectRef) -> Vec<PyObjectRef> {
    lock_dict_refs!(_module_guard, obj);
    if let Some(entries) = w_module_dict_object_storage(obj) {
        let mut keys = Vec::with_capacity(entries.len());
        let mut slot = 0;
        while let Some(i) = entries.next_valid_slot(slot) {
            let (k, _) = entries.get_slot(i).unwrap();
            keys.push(k.0);
            slot = i + 1;
        }
        return keys;
    }
    // Pin all stored key blocks first, then wrap each through `_wrapkey`
    // (which returns a freshly allocated, already to-space object) into
    // shadow-stack slots before building the Vec.
    let roots = crate::gc_roots::push_roots();
    let initial_cap = w_module_dict_module_storage(_module_guard.root(0)).len();
    let mut key_blocks = Vec::with_capacity(initial_cap);
    let mut slot = 0usize;
    loop {
        let obj = _module_guard.root(0);
        let strategy = &*w_module_dict_get_strategy(obj);
        let storage = w_module_dict_module_storage(obj);
        let Some(i) = strategy.next_entry_slot(storage, slot) else {
            break;
        };
        let block = storage.get_slot(i).map(|(k, _)| k.0).unwrap();
        key_blocks.push(block as PyObjectRef);
        slot = i + 1;
    }
    let n = key_blocks.len();
    let blocks_base = roots.pin_roots(&key_blocks);
    let mut keys_base = 0usize;
    for i in 0..n {
        let wrapped = crate::celldict::_wrapkey(roots.get(blocks_base + i) as *mut Utf8Str);
        let slot = roots.publish(&[wrapped]);
        if i == 0 {
            keys_base = slot;
        }
    }
    let mut keys = Vec::with_capacity(n);
    for i in 0..n {
        keys.push(roots.get(keys_base + i));
    }
    keys
}

/// [`w_module_dict_items_inner`] for one iteration key.
///
/// The dict view's integer cursor asks for a single entry, so this reads that
/// slot rather than building the whole list. Only the one name is wrapped.
///
/// `celldict.py getiterkeys`/`getitervalues` are lazy iterators
/// upstream; the cursor stands in for them here because the GC-object layout
/// cannot hold a live iterator ([`DictStrategy::nth_key`]).  Serving that
/// cursor from the default `nth_key` — `self.items(w_dict).into_iter()
/// .nth(index)` — makes the stand-in quadratic: [`w_module_dict_items_inner`]
/// wraps EVERY name, so an `n`-entry dict costs `n` wraps per step.
/// The wrap itself is [`crate::celldict::_wrapkey`] of the stored block;
/// the per-step count is still what this cursor exists to hold at one.
///
/// # Safety
/// `obj` must point to a valid `W_ModuleDictObject`.
pub unsafe fn w_module_dict_nth_key_inner(obj: PyObjectRef, index: usize) -> PyObjectRef {
    lock_dict_refs!(_module_guard, obj);
    let roots = crate::gc_roots::push_roots();
    let obj_slot = roots.pin_roots(&[obj]);
    if let Some(entries) = w_module_dict_object_storage(roots.get(obj_slot)) {
        return match entries.get_slot(index) {
            Some((k, _)) => k.0,
            None => PY_NULL,
        };
    }
    let Some(block) = w_module_dict_module_storage(roots.get(obj_slot))
        .get_slot(index)
        .map(|(k, _)| k.0)
    else {
        return PY_NULL;
    };
    let block_slot = roots.pin_roots(&[block as PyObjectRef]);
    crate::celldict::_wrapkey(roots.get(block_slot) as *mut Utf8Str)
}

/// [`w_module_dict_nth_key_inner`]'s value half, which wraps no name —
/// `dictmultiobject.py AbstractTypedStrategy.getitem` reads the typed storage
/// value without
/// wrapping its key, and here that skips the whole allocation.
///
/// # Safety
/// `obj` must point to a valid `W_ModuleDictObject`.
pub unsafe fn w_module_dict_nth_value_inner(obj: PyObjectRef, index: usize) -> Option<PyObjectRef> {
    lock_dict_refs!(_module_guard, obj);
    if let Some(entries) = w_module_dict_object_storage(obj) {
        return entries.get_slot(index).map(|(_, &v)| v);
    }
    let strategy = &*w_module_dict_get_strategy(obj);
    strategy.nth_unwrapped_value(w_module_dict_module_storage(obj), index)
}

/// `celldict.py values` — the cells, with no name wrapped.
///
/// # Safety
/// `obj` must point to a valid `W_ModuleDictObject`.
pub unsafe fn w_module_dict_values_inner(obj: PyObjectRef) -> Vec<PyObjectRef> {
    lock_dict_refs!(_module_guard, obj);
    if let Some(entries) = w_module_dict_object_storage(obj) {
        return entries.values().copied().collect();
    }
    // `unwrap_cell` of `IntMutableCell` allocates (`w_int_new`). Snapshot
    // the raw cells first, then unwrap through root slots so a later
    // allocation cannot move an earlier result still sitting in a Rust Vec.
    let roots = crate::gc_roots::push_roots();
    let mut cells = Vec::new();
    {
        let storage = w_module_dict_module_storage(_module_guard.root(0));
        for &cell in storage.values() {
            cells.push(cell);
        }
    }
    let cells_base = roots.pin_roots(&cells);
    let mut value_slots = Vec::with_capacity(cells.len());
    for i in 0..cells.len() {
        value_slots
            .push(roots.pin_roots(&[crate::celldict::unwrap_cell(roots.get(cells_base + i))]));
    }
    crate::gc_roots::shadow_stack_get_slots(&value_slots)
}

/// Iterate over (key_str, value) pairs. Keys must be str objects.
///
/// Pyre-only convenience wrapper around `w_dict_items` that drops
/// non-str entries and unwraps the str keys.  Dispatches through
/// the strategy slot via `w_dict_items`, so W_DictObject and
/// W_ModuleDictObject both use their authoritative storage.
///
/// Keys that carry a lone surrogate (not valid UTF-8) are skipped:
/// the remaining `&str`-keyed consumers (dict_storage_store, module
/// `__dir__`, builtins-module iteration) cannot yet represent a
/// surrogate key, so skipping them here avoids a UTF-8 view of WTF-8
/// storage.  The keyword-argument ABI no longer uses this helper — it
/// threads the byte-ish key through [`w_dict_str_entries_wtf8`].
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_dict_str_entries(obj: PyObjectRef) -> Vec<(String, PyObjectRef)> {
    let source = w_dict_items(obj);
    let mut entries = Vec::with_capacity(source.len());
    for (key, value) in source {
        if crate::is_str(key)
            && let Some(key) = crate::w_str_get_value_opt(key)
        {
            entries.push((key.to_string(), value));
        }
    }
    entries
}

/// Iterate over (key_wtf8, value) pairs, preserving lone-surrogate keys.
///
/// The surrogate-preserving counterpart of [`w_dict_str_entries`], used
/// by the keyword-argument ABI (`call_with_kwargs`, `Arguments::_parse`).
/// `Arguments` keeps keyword names as byte-ish `str` (`keywords: [str]`,
/// `argument.py`), so a `**{'\udc80': v}` key survives as a `Wtf8Buf`
/// rather than being dropped.
///
/// Non-str keys are dropped here, which is correct for the name-enumeration
/// callers (`dir()`, dict merge).  It is NOT, however, the `**kwargs`-unpack
/// contract: `argument.py` `_do_combine_starstarargs_wrapped` RAISES
/// `TypeError("keywords must be strings, not '%T'")` on a non-str key rather
/// than skipping it, so a caller on that path (`CALL_FUNCTION_EX`) must enforce
/// the TypeError itself — this helper does not.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_dict_str_entries_wtf8(
    obj: PyObjectRef,
) -> Vec<(rustpython_wtf8::Wtf8Buf, PyObjectRef)> {
    let source = w_dict_items(obj);
    let mut entries = Vec::with_capacity(source.len());
    for (key, value) in source {
        if crate::is_str(key) {
            entries.push((crate::w_str_get_wtf8(key).to_owned(), value));
        }
    }
    entries
}

// ____________________________________________________________
// Iteration and views (`dictmultiobject.py W_BaseDictMultiIterObject+`, `:1603+`).

/// `dictmultiobject.py` — three sibling view classes share the
/// `W_DictViewObject` base. The three classes embed the base, and
/// `kind` in the base is what the shared readers dispatch on.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DictViewKind {
    Keys = 0,
    Values = 1,
    Items = 2,
}

// `W_BaseDictMultiIterObject`
//
// `pypy/objspace/std/dictmultiobject.py` `W_BaseDictMultiIterObject`
// (and the concrete kind subclasses `W_DictMultiIterKeysObject` /
// `W_DictMultiIterValuesObject` / `W_DictMultiIterItemsObject`) line-by-line
// port. PyPy's iterator captures the source dict + a strategy-specific
// iterator into the entries; mutation tracking happens via the
// `len(w_dict) != self.startlen` check inside `next_w`, which raises
// `RuntimeError("dictionary changed size during iteration")`.

pub static DICT_KEYITERATOR_TYPE: PyType = crate::pyobject::new_pytype("dict_keyiterator");
pub static DICT_VALUEITERATOR_TYPE: PyType = crate::pyobject::new_pytype("dict_valueiterator");
pub static DICT_ITEMITERATOR_TYPE: PyType = crate::pyobject::new_pytype("dict_itemiterator");
pub static DICT_REVERSEKEYITERATOR_TYPE: PyType =
    crate::pyobject::new_pytype("dict_reversekeyiterator");
pub static DICT_REVERSEVALUEITERATOR_TYPE: PyType =
    crate::pyobject::new_pytype("dict_reversevalueiterator");
pub static DICT_REVERSEITEMITERATOR_TYPE: PyType =
    crate::pyobject::new_pytype("dict_reverseitemiterator");

/// `dictmultiobject.py _new_next` — captures both the source
/// dict's `len` and the active strategy at iter() time; `next()`
/// performs two parity-mandated checks:
///   * `self.len != self.w_dict.length()` -> RuntimeError
///     ("dictionary changed size during iteration"). Re-assigning
///     an existing key inside a loop (`for k in d: d[k] = new`) is
///     permitted because `length()` is unchanged.
///   * `self.strategy is not self.w_dict.get_strategy()` -> strategy
///     transition (e.g. `switch_to_object_strategy` mid-iteration).
///     The (key, value) pair in `result` may be out-of-date; PyPy
///     re-looks up the key in the dict and raises "dictionary
///     changed during iteration" if the key was removed
///     (`_new_next`). Keys/values iterators accept the stale result.
#[repr(C)]
pub struct W_BaseDictMultiIterObject {
    pub ob_header: PyObject,
    /// `BaseIteratorImplementation.__init__` `self.w_dict` — back-pointer
    /// to the live source dict. `PY_NULL` once the walk has ended
    /// (`self.w_dict = None`).
    pub w_dict: PyObjectRef,
    /// `BaseIteratorImplementation.__init__` `self.len = w_dict.length()`
    /// — captures len at iter() time; iterator compares against
    /// `w_dict.length()` on each `next()` step. -1 makes a size-change
    /// error sticky.
    pub startlen: isize,
    /// Key-set state of the source dict at the last step. The entry
    /// storage drops trailing tombstones, so an entry inserted after the
    /// last pair was handed out can land in a slot the cursor has passed;
    /// the state tells that case from a finished walk.
    pub last_keys_version: usize,
    /// The number of entries already consumed — what `__length_hint__` and
    /// `__reduce__` report, and the bound `startlen` is compared against.
    pub index: usize,
    /// The cursor into the source dict's entry slots.
    ///
    /// Separate from [`Self::index`] because the two stop agreeing the moment
    /// a delete leaves a tombstone: `index` counts pairs, this names a slot.
    /// It stands in for the live RPython dict iterator PyPy's
    /// `BaseIteratorImplementation` owns (`dictmultiobject.py`), which
    /// a GC object layout here cannot hold.  A reverse walk starts one past
    /// the end, at `usize::MAX`.
    pub slot: usize,
    /// `DictViewKind` repurposed for the three concrete iterator
    /// kinds (`W_DictMultiIterKeysObject` / `ValuesObject` /
    /// `ItemsObject`).
    pub kind: DictViewKind,
    /// Whether the strategy iterator walks insertion order backwards.
    /// PyPy represents this in the concrete `iterreversed()` implementation;
    /// the cursor position remains the number of already-consumed entries.
    pub reverse: bool,
    /// `BaseIteratorImplementation.__init__` `self.strategy = strategy`.
    /// Identity with `W_DictMultiObject.get_strategy` is the
    /// `_new_next` strategy-transition test.
    pub strategy: &'static DictStrategy,
    /// The table the walk started on, which `self.unerase(w_dict.dstorage)
    /// .iterkeys()` (`AbstractTypedStrategy.getiterkeys`) keeps alive. A
    /// switch to the object strategy builds a new table without the deleted
    /// slots; the next step reads here how far that moves [`Self::slot`] and
    /// sets this to null. Null for a strategy whose slots are dense positions.
    pub dstorage: GCREF,
}

pub const DICT_VIEW_ITER_W_DICT_OFFSET: usize =
    std::mem::offset_of!(W_BaseDictMultiIterObject, w_dict);
pub const DICT_VIEW_ITER_STRATEGY_OFFSET: usize =
    std::mem::offset_of!(W_BaseDictMultiIterObject, strategy);
pub const DICT_VIEW_ITER_DSTORAGE_OFFSET: usize =
    std::mem::offset_of!(W_BaseDictMultiIterObject, dstorage);

/// Runtime-assigned GC type id shared by the three concrete iterator types.
/// `BaseIteratorImplementation` is a GC object whose `w_dict`, `strategy`
/// and `dstorage` edges are traced. Keep this auto-numbered because the
/// fixed registration chain has grown past the historical slot 42.
pub static W_DICT_VIEW_ITERATOR_GC_TYPE_ID: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::auto();
pub const W_DICT_VIEW_ITERATOR_OBJECT_SIZE: usize =
    std::mem::size_of::<W_BaseDictMultiIterObject>();

pub const W_DICT_VIEW_ITERATOR_GC_PTR_OFFSETS: [usize; 3] = [
    DICT_VIEW_ITER_W_DICT_OFFSET,
    DICT_VIEW_ITER_STRATEGY_OFFSET,
    DICT_VIEW_ITER_DSTORAGE_OFFSET,
];

/// Reads the runtime-assigned dict-view iterator type id (stamped once at
/// init by the JIT driver's GC registration); the value is not a build-time
/// constant, so the JIT residualises the read instead of tracing into it
/// (`@dont_look_inside`).
#[majit_macros::dont_look_inside]
pub fn dict_view_iterator_gc_type_id() -> u32 {
    W_DICT_VIEW_ITERATOR_GC_TYPE_ID.get()
}

impl crate::lltype::GcType for W_BaseDictMultiIterObject {
    fn type_id() -> u32 {
        dict_view_iterator_gc_type_id()
    }
    const SIZE: usize = W_DICT_VIEW_ITERATOR_OBJECT_SIZE;
}

/// Pick the Python-visible iterator type for a given view kind so
/// `type(iter(d.keys())) is dict_keyiterator` (etc.).
pub fn dict_view_iterator_type_for_kind(kind: DictViewKind, reverse: bool) -> &'static PyType {
    match (kind, reverse) {
        (DictViewKind::Keys, false) => &DICT_KEYITERATOR_TYPE,
        (DictViewKind::Values, false) => &DICT_VALUEITERATOR_TYPE,
        (DictViewKind::Items, false) => &DICT_ITEMITERATOR_TYPE,
        (DictViewKind::Keys, true) => &DICT_REVERSEKEYITERATOR_TYPE,
        (DictViewKind::Values, true) => &DICT_REVERSEVALUEITERATOR_TYPE,
        (DictViewKind::Items, true) => &DICT_REVERSEITEMITERATOR_TYPE,
    }
}

/// Allocate a fresh dict iterator capturing `w_dict`'s current length
/// and active strategy. Mirrors `dictmultiobject.py
/// BaseIteratorImplementation.__init__`:
///
/// ```python
/// self.strategy = strategy
/// self.len = w_dict.length()
/// ```
pub fn w_dict_view_iterator_new(w_dict: PyObjectRef, kind: DictViewKind) -> PyObjectRef {
    w_dict_view_iterator_new_direction(w_dict, kind, false)
}

/// Allocate the reversed concrete iterator corresponding to `kind`.
pub fn w_dict_view_reverse_iterator_new(w_dict: PyObjectRef, kind: DictViewKind) -> PyObjectRef {
    w_dict_view_iterator_new_direction(w_dict, kind, true)
}

/// `#[dont_look_inside]` (`@jit.dont_look_inside`, `rlib/jit.py`), the
/// `w_dict_new` twin: the body picks the iterator's type word at runtime
/// (`dict_view_iterator_type_for_kind(kind, reverse)`), and a cluster whose
/// type word is not a constant address does not lower — the word rides on the
/// allocation or not at all, since a `setfield_gc` whose descr `is_typeptr()`
/// is removed downstream. The primary allocation is hand-rolled through
/// `try_gc_alloc_nursery_raw` besides, which is not one of the
/// `lltype::malloc*` spellings `fuse_boxing_alloc` recognises. Residualise the
/// whole constructor — the JIT models it by signature as a plain
/// `PyObjectRef` GCREF and emits a residual call.
#[majit_macros::dont_look_inside]
fn w_dict_view_iterator_new_direction(
    w_dict: PyObjectRef,
    kind: DictViewKind,
    reverse: bool,
) -> PyObjectRef {
    let tp = dict_view_iterator_type_for_kind(kind, reverse);
    let _roots = crate::gc_roots::push_roots();
    let dict_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(w_dict);
    let startlen = unsafe { w_dict_len(crate::gc_roots::shadow_stack_get(dict_slot)) as isize };
    let last_keys_version =
        unsafe { w_dict_keys_version(crate::gc_roots::shadow_stack_get(dict_slot)) };
    let strategy = unsafe { w_dict_strategy_ref(crate::gc_roots::shadow_stack_get(dict_slot)) };
    let dstorage = match strategy.strategy_kind() {
        StrategyKind::Int
        | StrategyKind::Bytes
        | StrategyKind::Unicode
        | StrategyKind::Identity => unsafe {
            (*(crate::gc_roots::shadow_stack_get(dict_slot) as *const W_DictObject)).dstorage
        },
        _ => std::ptr::null_mut(),
    };
    let value = W_BaseDictMultiIterObject {
        ob_header: PyObject {
            ob_type: tp as *const PyType,
            w_class: get_instantiate(tp),
        },
        w_dict: crate::gc_roots::shadow_stack_get(dict_slot),
        startlen,
        last_keys_version,
        index: 0,
        slot: if reverse { usize::MAX } else { 0 },
        kind,
        reverse,
        strategy,
        dstorage,
    };
    let raw = crate::gc_hook::try_gc_alloc_nursery_raw(
        dict_view_iterator_gc_type_id(),
        W_DICT_VIEW_ITERATOR_OBJECT_SIZE,
    );
    if raw.is_null() {
        if crate::gc_hook::gc_alloc_failed_pending() {
            PY_NULL
        } else {
            crate::lltype::malloc_typed(value) as PyObjectRef
        }
    } else {
        unsafe { std::ptr::write(raw as *mut W_BaseDictMultiIterObject, value) };
        // The shell is a livevar across the barrier: that call is a `gc_op`,
        // which leaves RUNNING before taking `gc_mutex` (`gc_sync.rs`) and
        // roots only its own copy, so a foreign collector can move it there.
        // Publish it first and return the address the slot carries afterwards.
        let shell_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(raw as PyObjectRef);
        crate::gc_hook::try_gc_write_barrier(raw);
        crate::gc_roots::shadow_stack_get(shell_slot)
    }
}

/// # Safety
/// `obj` must be a valid, non-null pointer to a `PyObject`.
#[inline]
pub unsafe fn is_dict_view_iterator(obj: PyObjectRef) -> bool {
    unsafe {
        py_type_check(obj, &DICT_KEYITERATOR_TYPE)
            || py_type_check(obj, &DICT_VALUEITERATOR_TYPE)
            || py_type_check(obj, &DICT_ITEMITERATOR_TYPE)
            || py_type_check(obj, &DICT_REVERSEKEYITERATOR_TYPE)
            || py_type_check(obj, &DICT_REVERSEVALUEITERATOR_TYPE)
            || py_type_check(obj, &DICT_REVERSEITEMITERATOR_TYPE)
    }
}

/// # Safety
/// `obj` must point to a valid `W_BaseDictMultiIterObject`.
#[inline]
pub unsafe fn w_dict_view_iterator_get_dict(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_BaseDictMultiIterObject)).w_dict }
}

/// # Safety
/// `obj` must point to a valid `W_BaseDictMultiIterObject`.
#[inline]
pub unsafe fn w_dict_view_iterator_get_kind(obj: PyObjectRef) -> DictViewKind {
    unsafe { (*(obj as *const W_BaseDictMultiIterObject)).kind }
}

/// Direction selected by the concrete iterator class.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_dict_view_iterator_get_reverse(obj: PyObjectRef) -> bool {
    unsafe { (*(obj as *const W_BaseDictMultiIterObject)).reverse }
}

/// # Safety
/// `obj` must point to a valid `W_BaseDictMultiIterObject`.
#[inline]
pub unsafe fn w_dict_view_iterator_get_startlen(obj: PyObjectRef) -> isize {
    unsafe { (*(obj as *const W_BaseDictMultiIterObject)).startlen }
}

/// Key-set state of the source dict at the last step.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_dict_view_iterator_get_last_keys_version(obj: PyObjectRef) -> usize {
    unsafe { (*(obj as *const W_BaseDictMultiIterObject)).last_keys_version }
}

/// # Safety
/// `obj` must point to a valid `W_BaseDictMultiIterObject`.
#[inline]
pub unsafe fn w_dict_view_iterator_set_last_keys_version(obj: PyObjectRef, value: usize) {
    unsafe {
        (*(obj as *mut W_BaseDictMultiIterObject)).last_keys_version = value;
    }
}

/// `_new_next` `self.len = -1`.
///
/// # Safety
/// `obj` must point to a valid `W_BaseDictMultiIterObject`.
#[inline]
pub unsafe fn w_dict_view_iterator_set_error_sticky(obj: PyObjectRef) {
    unsafe {
        (*(obj as *mut W_BaseDictMultiIterObject)).startlen = -1;
    }
}

/// `_new_next` `self.w_dict = None`.
///
/// # Safety
/// `obj` must point to a valid `W_BaseDictMultiIterObject`.
#[inline]
pub unsafe fn w_dict_view_iterator_detach(obj: PyObjectRef) {
    unsafe {
        (*(obj as *mut W_BaseDictMultiIterObject)).w_dict = PY_NULL;
    }
}

/// # Safety
/// `obj` must point to a valid `W_BaseDictMultiIterObject`.
#[inline]
pub unsafe fn w_dict_view_iterator_get_index(obj: PyObjectRef) -> usize {
    unsafe { (*(obj as *const W_BaseDictMultiIterObject)).index }
}

/// # Safety
/// `obj` must point to a valid `W_BaseDictMultiIterObject`.
#[inline]
pub unsafe fn w_dict_view_iterator_set_index(obj: PyObjectRef, value: usize) {
    unsafe {
        (*(obj as *mut W_BaseDictMultiIterObject)).index = value;
    }
}

/// # Safety
/// `obj` must point to a valid `W_BaseDictMultiIterObject`.
#[inline]
pub unsafe fn w_dict_view_iterator_set_slot(obj: PyObjectRef, value: usize) {
    unsafe {
        (*(obj as *mut W_BaseDictMultiIterObject)).slot = value;
    }
}

/// `BaseIteratorImplementation.strategy` captured at construction.
///
/// # Safety
/// `obj` must point to a valid `W_BaseDictMultiIterObject`.
#[inline]
pub unsafe fn w_dict_view_iterator_get_strategy(obj: PyObjectRef) -> &'static DictStrategy {
    unsafe { (*(obj as *const W_BaseDictMultiIterObject)).strategy }
}

/// The cursor of the walk in the table `w_dict` has now.
///
/// PyPy's iterator ends in the table it started on; 3.15t reads the current
/// one, so a key added after a switch of strategy is found and a value stored
/// after it is returned. `switch_to_object_strategy` copies the live entries in
/// order, which moves an entry down by the deleted slots below it. The cursor
/// moves with it, except when `insertion_resize` rebuilds a table of str keys:
/// `di_pos` stays there.
///
/// # Safety
/// `obj` must point to a valid `W_BaseDictMultiIterObject` made for `w_dict`.
#[inline]
pub unsafe fn w_dict_view_iterator_slot_in_current_table(
    obj: PyObjectRef,
    w_dict: PyObjectRef,
) -> usize {
    unsafe {
        let it = &mut *(obj as *mut W_BaseDictMultiIterObject);
        if !it.dstorage.is_null() && !std::ptr::eq(it.strategy, w_dict_strategy_ref(w_dict)) {
            let deleted = deleted_slots_below(it.strategy, it.dstorage, it.slot);
            if deleted != 0
                && (it.strategy.strategy_kind() != StrategyKind::Unicode
                    || !has_non_str_key(w_dict))
            {
                it.slot -= deleted;
            }
            it.dstorage = std::ptr::null_mut();
        }
        it.slot
    }
}

/// Whether the object table of `w_dict` holds a key that is not an exact str.
/// A lookup also switches a dict of str keys to the object strategy, but only
/// an insertion brings such a key. The search starts at the end of the table,
/// where an insertion puts it.
///
/// # Safety
/// `w_dict` must point to a valid `W_DictObject`.
unsafe fn has_non_str_key(w_dict: PyObjectRef) -> bool {
    unsafe {
        if w_dict_strategy_ref(w_dict).strategy_kind() != StrategyKind::Object {
            return false;
        }
        let table = &*object_dict_table(w_dict);
        let mut slot = table.entry_slots();
        while slot > 0 {
            slot -= 1;
            if let Some(key) = table.slot_key(slot)
                && !crate::is_exact_type(key.0, &crate::STR_TYPE)
            {
                return true;
            }
        }
        false
    }
}

/// The deleted entries below `cursor` in the erased table of `strategy`.
///
/// # Safety
/// `dstorage` must be the table `strategy` erased, and must stay reachable.
unsafe fn deleted_slots_below(
    strategy: &'static DictStrategy,
    dstorage: GCREF,
    cursor: usize,
) -> usize {
    fn count<K, V, S>(d: &crate::rordereddict::RDict<K, V, S>, cursor: usize) -> usize {
        let mut deleted = 0;
        for slot in 0..cursor.min(d.entry_slots()) {
            if !d.is_valid_slot(slot) {
                deleted += 1;
            }
        }
        deleted
    }
    unsafe {
        match strategy.strategy_kind() {
            StrategyKind::Int => count(&*(dstorage as *const IntDictStorage), cursor),
            StrategyKind::Bytes => count(&*(dstorage as *const BytesDictStorage), cursor),
            StrategyKind::Unicode => count(&*(dstorage as *const UnicodeDictStorage), cursor),
            StrategyKind::Identity => count(
                &*(dstorage as *const crate::identitydict::IdentityDictStorage),
                cursor,
            ),
            _ => unreachable!("the iterator keeps typed tables only"),
        }
    }
}

// `W_DictViewObject`

pub static DICT_KEYS_TYPE: PyType = crate::pyobject::new_pytype("dict_keys");
pub static DICT_VALUES_TYPE: PyType = crate::pyobject::new_pytype("dict_values");
pub static DICT_ITEMS_TYPE: PyType = crate::pyobject::new_pytype("dict_items");

/// Layout: `[ob_header | kind: DictViewKind | w_dict: PyObjectRef]`.
///
/// `w_dict` is the live `W_DictObject` the view is attached to; PyPy's
/// `W_DictViewObject.w_dict` plays the same role. Mutations on the
/// source dict are visible through the view because every reader
/// (iter / len / contains) goes through `w_dict` rather than caching
/// a snapshot.
#[repr(C)]
pub struct W_DictViewObject {
    pub ob_header: PyObject,
    pub kind: DictViewKind,
    pub w_dict: PyObjectRef,
}

pub const DICT_VIEW_KIND_OFFSET: usize = std::mem::offset_of!(W_DictViewObject, kind);
pub const DICT_VIEW_W_DICT_OFFSET: usize = std::mem::offset_of!(W_DictViewObject, w_dict);

/// GC type id assigned to `W_DictViewObject` at JitDriver init time.
/// 32 is taken by `W_GENERATOR_GC_TYPE_ID`; the next free slot is 39
/// (one past `W_DICT_PROXY_GC_TYPE_ID = 38`).
pub const W_DICT_VIEW_GC_TYPE_ID: u32 = 39;
/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for `W_DictViewObject`.
pub static W_DICT_VIEW_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::with(W_DICT_VIEW_GC_TYPE_ID);
/// GC type id of [`W_DictViewKeysObject`], assigned at registration.
pub static W_DICT_VIEW_KEYS_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::auto();
/// GC type id of [`W_DictViewValuesObject`], assigned at registration.
pub static W_DICT_VIEW_VALUES_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::auto();
/// GC type id of [`W_DictViewItemsObject`], assigned at registration.
pub static W_DICT_VIEW_ITEMS_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::auto();

pub const W_DICT_VIEW_OBJECT_SIZE: usize = std::mem::size_of::<W_DictViewObject>();

/// Single inline `PyObjectRef`-shaped field — the back-pointer to the
/// source dict.
pub const W_DICT_VIEW_GC_PTR_OFFSETS: [usize; 1] = [DICT_VIEW_W_DICT_OFFSET];

impl crate::lltype::GcType for W_DictViewObject {
    fn type_id() -> u32 {
        W_DICT_VIEW_GC_TYPE_ID
    }
    const SIZE: usize = W_DICT_VIEW_OBJECT_SIZE;
}

/// `dictmultiobject.py` `W_DictViewKeysObject(W_DictViewObject, SetLikeDictView)`.
///
/// Each class is its own STRUCT because the JIT keeps one SizeDescr, hence
/// one vtable, per STRUCT (`descr.py get_size_descr`).
#[repr(C)]
pub struct W_DictViewKeysObject {
    pub base: W_DictViewObject,
}

/// `dictmultiobject.py` `W_DictViewValuesObject(W_DictViewObject)`.
#[repr(C)]
pub struct W_DictViewValuesObject {
    pub base: W_DictViewObject,
}

/// `dictmultiobject.py` `W_DictViewItemsObject(W_DictViewObject, SetLikeDictView)`.
#[repr(C)]
pub struct W_DictViewItemsObject {
    pub base: W_DictViewObject,
}

impl crate::lltype::GcType for W_DictViewKeysObject {
    fn type_id() -> u32 {
        W_DICT_VIEW_KEYS_GC_TYPE_ID_CELL.get()
    }
    const SIZE: usize = std::mem::size_of::<Self>();
}

impl crate::lltype::GcType for W_DictViewValuesObject {
    fn type_id() -> u32 {
        W_DICT_VIEW_VALUES_GC_TYPE_ID_CELL.get()
    }
    const SIZE: usize = std::mem::size_of::<Self>();
}

impl crate::lltype::GcType for W_DictViewItemsObject {
    fn type_id() -> u32 {
        W_DICT_VIEW_ITEMS_GC_TYPE_ID_CELL.get()
    }
    const SIZE: usize = std::mem::size_of::<Self>();
}

const _: () = assert!(
    std::mem::size_of::<W_DictViewKeysObject>() == W_DICT_VIEW_OBJECT_SIZE
        && std::mem::size_of::<W_DictViewValuesObject>() == W_DICT_VIEW_OBJECT_SIZE
        && std::mem::size_of::<W_DictViewItemsObject>() == W_DICT_VIEW_OBJECT_SIZE
);

/// Pick the Python-visible type for a given view kind. Mirrors
/// PyPy's three distinct W_TypeObject identities so
/// `type(d.keys()) is dict_keys`, `type(d.values()) is dict_values`,
/// `type(d.items()) is dict_items` all hold.
#[inline]
pub fn dict_view_type_for_kind(kind: DictViewKind) -> &'static PyType {
    match kind {
        DictViewKind::Keys => &DICT_KEYS_TYPE,
        DictViewKind::Values => &DICT_VALUES_TYPE,
        DictViewKind::Items => &DICT_ITEMS_TYPE,
    }
}

/// Allocate a `dict_keys` view.  `W_DictViewKeysObject.__init__`
/// (`dictmultiobject.py`) is a two-field store of the source dict onto a
/// class whose type is known at the constructor; `descr_keys` returns
/// `W_DictViewKeysObject(self)`.  The type pointer is the `DICT_KEYS_TYPE`
/// singleton so `fuse_boxing_alloc` can rewrite `malloc_typed_managed` to
/// `new_with_vtable` — a runtime `dict_view_type_for_kind` match leaves
/// `ob_type` non-constant and the cluster unfused.
#[inline(always)]
pub fn w_dict_keys_new(w_dict: PyObjectRef) -> PyObjectRef {
    crate::lltype::malloc_typed_managed(W_DictViewKeysObject {
        base: W_DictViewObject {
            ob_header: PyObject {
                ob_type: &DICT_KEYS_TYPE as *const PyType,
                w_class: get_instantiate(&DICT_KEYS_TYPE),
            },
            kind: DictViewKind::Keys,
            w_dict,
        },
    }) as PyObjectRef
}

/// Allocate a `dict_values` view.  `W_DictViewValuesObject.__init__`.
#[inline(always)]
pub fn w_dict_values_new(w_dict: PyObjectRef) -> PyObjectRef {
    crate::lltype::malloc_typed_managed(W_DictViewValuesObject {
        base: W_DictViewObject {
            ob_header: PyObject {
                ob_type: &DICT_VALUES_TYPE as *const PyType,
                w_class: get_instantiate(&DICT_VALUES_TYPE),
            },
            kind: DictViewKind::Values,
            w_dict,
        },
    }) as PyObjectRef
}

/// Allocate a `dict_items` view.  `W_DictViewItemsObject.__init__`.
#[inline(always)]
pub fn w_dict_items_new(w_dict: PyObjectRef) -> PyObjectRef {
    crate::lltype::malloc_typed_managed(W_DictViewItemsObject {
        base: W_DictViewObject {
            ob_header: PyObject {
                ob_type: &DICT_ITEMS_TYPE as *const PyType,
                w_class: get_instantiate(&DICT_ITEMS_TYPE),
            },
            kind: DictViewKind::Items,
            w_dict,
        },
    }) as PyObjectRef
}

/// Dispatch to the type-specific constructor.  Residual / non-wrapper
/// callers that only have a `DictViewKind` still go through a fused
/// `new_with_vtable` body.
#[inline(always)]
pub fn w_dict_view_new(w_dict: PyObjectRef, kind: DictViewKind) -> PyObjectRef {
    match kind {
        DictViewKind::Keys => w_dict_keys_new(w_dict),
        DictViewKind::Values => w_dict_values_new(w_dict),
        DictViewKind::Items => w_dict_items_new(w_dict),
    }
}

/// Test whether `obj` is any of the three view types.
///
/// # Safety
/// `obj` must be a valid, non-null pointer to a `PyObject`.
#[inline]
pub unsafe fn is_dict_view(obj: PyObjectRef) -> bool {
    unsafe {
        py_type_check(obj, &DICT_KEYS_TYPE)
            || py_type_check(obj, &DICT_VALUES_TYPE)
            || py_type_check(obj, &DICT_ITEMS_TYPE)
    }
}

/// Test whether `obj` is the keys view.
///
/// `dictmultiobject.py _is_set_like` — `isinstance(w_other,
/// W_DictViewKeysObject)`.  The keys view is set-like: it defines `__eq__`
/// and so is unhashable.
///
/// # Safety
/// `obj` must be a valid, non-null pointer to a `PyObject`.
#[inline]
pub unsafe fn is_dict_view_keys(obj: PyObjectRef) -> bool {
    unsafe { py_type_check(obj, &DICT_KEYS_TYPE) }
}

/// Test whether `obj` is the items view.
///
/// `dictmultiobject.py _is_set_like` — `isinstance(w_other,
/// W_DictViewItemsObject)`.  The items view is set-like: it defines `__eq__`
/// and so is unhashable.
///
/// # Safety
/// `obj` must be a valid, non-null pointer to a `PyObject`.
#[inline]
pub unsafe fn is_dict_view_items(obj: PyObjectRef) -> bool {
    unsafe { py_type_check(obj, &DICT_ITEMS_TYPE) }
}

/// # Safety
/// `obj` must point to a valid `W_DictViewObject`.
#[inline]
pub unsafe fn w_dict_view_get_kind(obj: PyObjectRef) -> DictViewKind {
    unsafe { (*(obj as *const W_DictViewObject)).kind }
}

/// # Safety
/// `obj` must point to a valid `W_DictViewObject`.
#[inline]
pub unsafe fn w_dict_view_get_dict(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_DictViewObject)).w_dict }
}

// -- DictStrategy family
// PyPy keeps DictStrategy and the built-in concrete strategies in
// pypy/objspace/std/dictmultiobject.py.  Keep them in this Rust module too so
// paths and generated JIT symbol names line up with the source port.

/// `dictmultiobject.py DictStrategy` — abstract base.
///
/// Concrete strategies implement the required-no-default methods
/// (`get_empty_storage`, `getitem`, `setitem`, `delitem`, `length`,
/// iterator producers).  Default implementations cover the
/// derived APIs PyPy provides as overridable fallbacks
/// (`getitem_str`, `setitem_str`, `setdefault`, `w_keys`, `values`,
/// `items`, `popitem`, `clear`, `listview_*`, `view_as_kwargs`).
///
/// The PyPy `space` argument is omitted: pyre's `pyre-object` crate
/// has no `ObjSpace` shim, so callers that need str-wrapping
/// (`getitem_str`'s default → `getitem(space.newtext(key))`) call
/// `crate::unicodeobject::w_str_from_storage` directly.
/// Identifies a concrete `DictStrategy` impl.  Used by
/// `dictmultiobject::strategy_is` to discriminate strategies. Each
/// class has its own `space.fromcache(StrategyCls)` instance.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StrategyKind {
    Empty,
    EmptyKwargs,
    Object,
    Bytes,
    Unicode,
    Int,
    Identity,
    Kwargs,
    Module,
    /// `pypy/objspace/std/mapdict.py MapDictStrategy` — the strategy a
    /// user instance's `__dict__` adopts, routing get/set/del through the
    /// instance's mapdict map+storage.  Implemented in pyre-interpreter
    /// (`objspace::std::mapdict::MapDictStrategy`) because the map-node layer
    /// lives there; this variant lets `strategy_is` discriminate it.
    Map,
    /// `pypy/objspace/std/classdict.py ClassDictStrategy` — exposes a
    /// `W_TypeObject` namespace. `dstorage` erases the type; implemented in
    /// pyre-interpreter (`objspace::std::classdict::ClassDictStrategy`).
    Class,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DictPopError;

pub trait DictStrategyMethods {
    /// Discriminate strategies by concrete impl — see [`StrategyKind`].
    fn strategy_kind(&self) -> StrategyKind;

    /// `dictmultiobject.py get_empty_storage` — return a
    /// freshly-allocated erased storage for this strategy.  Required.
    fn get_empty_storage(&self) -> GCREF;

    /// `dictmultiobject.py getitem` — required. Returns `PY_NULL` on a miss.
    ///
    /// Returns `PY_NULL` for a miss: the slot result is one nullable
    /// word, as `dictmultiobject.py getitem` returns `None`.
    ///
    /// # Safety
    /// `w_dict` and `w_key` must be valid PyObjectRef.
    unsafe fn getitem(&self, w_dict: PyObjectRef, w_key: PyObjectRef) -> PyObjectRef;

    /// `dictmultiobject.py getitem_str` — default falls
    /// through to `getitem(w_dict, space.newtext(key))`.
    /// Returns `PY_NULL` on a miss.
    ///
    /// `key` is the rstr `STR` of the text (`W_UnicodeObject.value`), one word, as `dictmultiobject.py getitem_str` takes an RPython str.
    ///
    /// Returns `PY_NULL` for a miss: the slot result is one nullable
    /// word, as `dictmultiobject.py getitem` returns `None`.
    ///
    /// # Safety
    /// `w_dict` must be a valid PyObjectRef.
    unsafe fn getitem_str(&self, mut w_dict: PyObjectRef, key: *mut Utf8Str) -> PyObjectRef {
        let mut w_key_str = key as PyObjectRef;
        let w_key = crate::with_roots!(w_dict, w_key_str => {
            wrap_str_storage(w_key_str as *mut Utf8Str)
        });
        self.getitem(w_dict, w_key)
    }

    /// [`getitem_str`](Self::getitem_str) told `key`'s digest, so a strategy
    /// whose table is keyed on `space.hash_w` can probe without re-hashing the
    /// bytes.  The digest is the memo `rstr.py ll_strhash` keeps in the
    /// string object the caller borrowed `key` from; zero means it holds none.
    /// Only the strategies backed by that table override this — the default
    /// discards the digest and re-hashes.
    /// Returns `PY_NULL` on a miss.
    ///
    /// `key` is the rstr `STR` of the text (`W_UnicodeObject.value`), one word, as `dictmultiobject.py getitem_str` takes an RPython str.
    ///
    /// Returns `PY_NULL` for a miss: the slot result is one nullable
    /// word, as `dictmultiobject.py getitem` returns `None`.
    ///
    /// # Safety
    /// `w_dict` must be a valid PyObjectRef.
    unsafe fn getitem_str_hashed(
        &self,
        w_dict: PyObjectRef,
        key: *mut Utf8Str,
        hash: i64,
    ) -> PyObjectRef {
        let _ = hash;
        self.getitem_str(w_dict, key)
    }

    /// `dictmultiobject.py setitem` — required.
    ///
    /// # Safety
    /// `w_dict`, `w_key`, and `w_value` must be valid PyObjectRef.
    unsafe fn setitem(&self, w_dict: PyObjectRef, w_key: PyObjectRef, w_value: PyObjectRef);

    /// `dictmultiobject.py setitem_str` — default falls
    /// through to `setitem(w_dict, space.newtext(key), w_value)`.
    ///
    /// `key` is the rstr `STR` of the text (`W_UnicodeObject.value`), one word, as `dictmultiobject.py getitem_str` takes an RPython str.
    ///
    /// # Safety
    /// `w_dict` and `w_value` must be valid PyObjectRef.
    unsafe fn setitem_str(
        &self,
        mut w_dict: PyObjectRef,
        key: *mut Utf8Str,
        mut w_value: PyObjectRef,
    ) {
        // `dictmultiobject.py setitem_str` — wrap then `setitem`.
        // KwargsDictStrategy uses this default; routing UTF-8 through
        // [`w_dict_setitem_str`] recurses (`setitem_str_hashed` → here).
        let mut w_key_str = key as PyObjectRef;
        let w_key = crate::with_roots!(w_dict, w_key_str, w_value => {
            wrap_str_storage(w_key_str as *mut Utf8Str)
        });
        self.setitem(w_dict, w_key, w_value);
    }

    /// [`setitem_str`](Self::setitem_str)'s counterpart to
    /// [`getitem_str_hashed`](Self::getitem_str_hashed), taking `key`'s digest
    /// the same way.
    ///
    /// `key` is the rstr `STR` of the text (`W_UnicodeObject.value`), one word, as `dictmultiobject.py getitem_str` takes an RPython str.
    ///
    /// # Safety
    /// `w_dict` and `w_value` must be valid PyObjectRef.
    unsafe fn setitem_str_hashed(
        &self,
        w_dict: PyObjectRef,
        key: *mut Utf8Str,
        hash: i64,
        w_value: PyObjectRef,
    ) {
        let _ = hash;
        self.setitem_str(w_dict, key, w_value);
    }

    /// `dictmultiobject.py delitem` — required.
    /// Returns `true` if a key was removed.
    ///
    /// # Safety
    /// `w_dict` and `w_key` must be valid PyObjectRef.
    unsafe fn delitem(&self, w_dict: PyObjectRef, w_key: PyObjectRef) -> bool;

    /// `dictmultiobject.py length` — required.
    ///
    /// # Safety
    /// `w_dict` must be a valid PyObjectRef.
    unsafe fn length(&self, w_dict: PyObjectRef) -> usize;

    /// Length of the table `dstorage` names. Reads only that argument.
    ///
    /// # Safety
    /// `dstorage` must be the storage word that belongs with this strategy.
    unsafe fn length_of(&self, dstorage: GCREF) -> usize;

    /// `dictmultiobject.py setdefault` — slow default
    /// implementation; concrete strategies override.
    ///
    /// # Safety
    /// `w_dict`, `w_key`, and `w_value` must be valid PyObjectRef.
    unsafe fn setdefault(
        &self,
        w_dict: PyObjectRef,
        w_key: PyObjectRef,
        w_value: PyObjectRef,
    ) -> PyObjectRef {
        // `getitem` hashes the key, so all three by-value words are stale by
        // the time the store runs — and the default is handed back after the
        // store, which allocates again.  Slot them and read back at each use.
        let roots = crate::gc_roots::push_roots();
        let dict_slot = roots.publish(&[w_dict, w_key, w_value]);
        let w_result = self.getitem(w_dict, w_key);
        if !w_result.is_null() {
            return w_result;
        }
        self.setitem(
            roots.get(dict_slot),
            roots.get(dict_slot + 1),
            roots.get(dict_slot + 2),
        );
        roots.get(dict_slot + 2)
    }

    /// `dictmultiobject.py w_keys` — collect all keys.
    /// Default builds from the strategy's iterator API.  Concrete
    /// strategies that can short-circuit (e.g. cloning an internal
    /// `Vec`) override.
    ///
    /// # Safety
    /// `w_dict` must be a valid PyObjectRef.
    unsafe fn w_keys(&self, w_dict: PyObjectRef) -> Vec<PyObjectRef>;

    /// `dictmultiobject.py values` — collect all values.
    ///
    /// # Safety
    /// `w_dict` must be a valid PyObjectRef.
    unsafe fn values(&self, w_dict: PyObjectRef) -> Vec<PyObjectRef>;

    /// `dictmultiobject.py items` — collect (key, value) pairs.
    ///
    /// # Safety
    /// `w_dict` must be a valid PyObjectRef.
    unsafe fn items(&self, w_dict: PyObjectRef) -> Vec<(PyObjectRef, PyObjectRef)>;

    /// Fetch the key in slot `index`, wrapping only that one key —
    /// `entries[index].key` (`rordereddict.py`).  Returns `PY_NULL` on a miss
    /// (past the end, or a tombstone).
    ///
    /// `index` is a slot, not the n-th live pair; [`Self::next_slot`] is what
    /// walks from one to the next.  Stands in for PyPy's `next_*_entry`
    /// pulling one entry from the strategy cursor
    /// (`dictmultiobject.py`); the dict view iterator's integer field
    /// replaces the live iterator the GC-object layout cannot hold.  The
    /// default materialises the full list (fine for the tiny empty
    /// strategies); typed strategies override for O(1).
    ///
    /// # Safety
    /// `w_dict` must be a valid PyObjectRef.
    unsafe fn nth_key(&self, w_dict: PyObjectRef, index: usize) -> PyObjectRef {
        ::majit_ir::icf_identity!(::core::concat!(
            ::core::module_path!(),
            "::",
            stringify!(DictStrategy),
            "::",
            stringify!(nth_key),
        ));
        ::majit_ir::icf::icf_identity_token_of::<Self>();
        let _roots = crate::gc_roots::push_roots();
        let dict_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(w_dict);
        let items = self.items(crate::gc_roots::shadow_stack_get(dict_slot));
        if index < items.len() {
            items[index].0
        } else {
            PY_NULL
        }
    }

    /// Read the value at iteration position `index` without requiring a
    /// separately materialised key
    /// (`dictmultiobject.py AbstractTypedStrategy.getitem`).
    /// Returns `PY_NULL` on a miss.
    ///
    /// Returns `PY_NULL` for a miss: the slot result is one nullable
    /// word, as `dictmultiobject.py getitem` returns `None`.
    ///
    /// # Safety
    /// `w_dict` must be a valid PyObjectRef.
    unsafe fn nth_value(&self, w_dict: PyObjectRef, index: usize) -> PyObjectRef {
        ::majit_ir::icf_identity!(::core::concat!(
            ::core::module_path!(),
            "::",
            stringify!(DictStrategy),
            "::",
            stringify!(nth_value),
        ));
        ::majit_ir::icf::icf_identity_token_of::<Self>();
        let _roots = crate::gc_roots::push_roots();
        let dict_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(w_dict);
        let items = self.items(crate::gc_roots::shadow_stack_get(dict_slot));
        if index < items.len() {
            items[index].1
        } else {
            PY_NULL
        }
    }

    /// The first live slot at or after `from` — `_ll_dictnext`'s Signed
    /// index (`rordereddict.py`), or `-1` when none remain.
    ///
    /// A delete leaves a tombstone rather than closing the hole, so a slot
    /// number is not an iteration position and a walk has to skip.  The
    /// default numbers its entries densely, which is true of the storage-free
    /// strategies.
    ///
    /// # Safety
    /// `w_dict` must be a valid PyObjectRef.
    unsafe fn next_slot(&self, w_dict: PyObjectRef, from: usize) -> isize {
        ::majit_ir::icf_identity!(::core::concat!(
            ::core::module_path!(),
            "::",
            stringify!(DictStrategy),
            "::",
            stringify!(next_slot),
        ));
        ::majit_ir::icf::icf_identity_token_of::<Self>();
        if from < self.length(w_dict) {
            from as isize
        } else {
            -1
        }
    }

    /// [`Self::next_slot`] descending, for `reversed(d)`: PyPy's
    /// `getiterreversed` is `objectmodel.reversed_dict`
    /// (`dictmultiobject.py`), itself a descending slot walk with the
    /// same `valid()` skip.  `before` is exclusive, so a fresh reverse walk
    /// starts at `usize::MAX`.  `_ll_dictnext_reversed`'s Signed index, or
    /// `-1` when none remain.
    ///
    /// # Safety
    /// `w_dict` must be a valid PyObjectRef.
    unsafe fn prev_slot(&self, w_dict: PyObjectRef, before: usize) -> isize {
        ::majit_ir::icf_identity!(::core::concat!(
            ::core::module_path!(),
            "::",
            stringify!(DictStrategy),
            "::",
            stringify!(prev_slot),
        ));
        ::majit_ir::icf::icf_identity_token_of::<Self>();
        let n = before.min(self.length(w_dict));
        if n == 0 { -1 } else { (n - 1) as isize }
    }

    /// `dictmultiobject.py DictStrategy.pop` — remove and
    /// return the value for `w_key`.  Returns `Ok(value)` on hit,
    /// `Ok(w_default)` on miss when a default is provided, or
    /// `Err(())` on miss without default (caller raises KeyError).
    ///
    /// # Safety
    /// `w_dict` and `w_key` must be valid PyObjectRef.
    unsafe fn pop(
        &self,
        w_dict: PyObjectRef,
        w_key: PyObjectRef,
        w_default: Option<PyObjectRef>,
    ) -> Result<PyObjectRef, DictPopError> {
        // dictmultiobject.py pop
        // `getitem` hashes the key and `delitem` allocates, so the receiver,
        // the key, the default and the fetched value are each stale at their
        // next use.  A `None` default slots a null word, which the root stack
        // tolerates.
        let roots = crate::gc_roots::push_roots();
        let dict_slot = roots.publish(&[w_dict, w_key, w_default.unwrap_or(std::ptr::null_mut())]);
        let value_slot = dict_slot + 3;
        let val = self.getitem(w_dict, w_key);
        if !val.is_null() {
            let _ = roots.pin_root(val);
            if !self.delitem(roots.get(dict_slot), roots.get(dict_slot + 1)) {
                return Err(DictPopError);
            }
            Ok(roots.get(value_slot))
        } else if w_default.is_some() {
            Ok(roots.get(dict_slot + 2))
        } else {
            Err(DictPopError)
        }
    }

    /// `dictmultiobject.py popitem` — remove and return the
    /// most recently inserted (key, value) pair.  Python 3.7+ `popitem`
    /// is LIFO (`pypy/objspace/std/dictmultiobject.py
    /// descr_popitem`); the default routes through the strategy's
    /// `items()` and pops the tail.  Concrete strategies override for
    /// O(1) backings (e.g. `ModuleDictStrategy` uses
    /// `IndexMap::pop`).
    ///
    /// # Safety
    /// `w_dict` must be a valid PyObjectRef.
    unsafe fn popitem(&self, w_dict: PyObjectRef) -> Option<(PyObjectRef, PyObjectRef)> {
        // `items` and `delitem` both allocate, so the receiver is stale before
        // the removal and the returned pair is stale after it.
        let roots = crate::gc_roots::push_roots();
        let dict_slot = roots.base();
        let w_dict = roots.pin_root(w_dict);
        let mut items = self.items(w_dict);
        let (w_key, w_value) = items.pop()?;
        let pair_base = roots.publish(&[w_key, w_value]);
        self.delitem(roots.get(dict_slot), roots.get(pair_base));
        Some((roots.get(pair_base), roots.get(pair_base + 1)))
    }

    /// `dictmultiobject.py getiterreversed` — iterate
    /// (key, value) pairs in reverse insertion order (used by
    /// `reversed(dict)` per `pypy/objspace/std/dictmultiobject.py
    /// W_DictMultiObject.descr_reversed`).  Default reverses the
    /// strategy's materialised `items()`; ordered backings override
    /// for streaming reverse iteration.
    ///
    /// # Safety
    /// `w_dict` must be a valid PyObjectRef.
    unsafe fn getiterreversed(&self, w_dict: PyObjectRef) -> Vec<(PyObjectRef, PyObjectRef)> {
        let mut items = self.items(w_dict);
        items.reverse();
        items
    }

    /// `dictmultiobject.py W_DictMultiObject.descr_copy` —
    /// strategy-side hook for `dict.copy()`.  Default allocates a
    /// fresh W_DictObject and copies via `items()`; ordered backings
    /// (e.g. `ModuleDictStrategy`) override to unwrap cell-wrapped
    /// values during the copy per `celldict.py copy`.
    ///
    /// # Safety
    /// `w_dict` must be a valid PyObjectRef.
    unsafe fn copy(&self, w_dict: PyObjectRef) -> PyObjectRef {
        // The materialised pairs sit in a Rust-heap Vec the collector never
        // walks and the fresh dict moves under every store, so the whole run
        // is published before the dict is minted and each word is read back at
        // the store that consumes it.
        let roots = crate::gc_roots::push_roots();
        let pairs_base = roots.base();
        let items = self.items(w_dict);
        for &(k, v) in &items {
            roots.publish(&[k, v]);
        }
        // `DictStrategy.copy` allocates via `allocate_and_init_instance`
        // before `rev_update1_dict_dict`; a failed header must not be stored
        // into.
        let copy = crate::dictmultiobject::w_dict_new();
        if crate::gc_hook::gc_alloc_failed_pending() && copy.is_null() {
            return crate::PY_NULL;
        }
        let new_slot = roots.publish(&[copy]);
        for i in 0..items.len() {
            crate::dictmultiobject::w_dict_store(
                roots.get(new_slot),
                roots.get(pairs_base + 2 * i),
                roots.get(pairs_base + 2 * i + 1),
            );
            if crate::gc_hook::gc_alloc_failed_pending() {
                return crate::PY_NULL;
            }
        }
        roots.get(new_slot)
    }

    /// `dictmultiobject.py clear` — reset to EmptyDictStrategy.
    /// Concrete strategies override to swap the W_DictObject's
    /// `dstrategy` and `dstorage`.
    ///
    /// # Safety
    /// `w_dict` must be a valid PyObjectRef.
    unsafe fn clear(&self, w_dict: PyObjectRef);

    /// `dictmultiobject.py AbstractTypedStrategy.switch_to_object_strategy`
    /// (plus `EmptyDictStrategy.switch_to_object_strategy`,
    /// `ObjectDictStrategy` no-op).  Polymorphic dispatch lets
    /// callers that hold only `&DictStrategy` (e.g. the storage
    /// back-mirror `*_no_proxy` helpers) demote typed storage to
    /// ObjectDictStrategy without inspecting strategy identity.
    ///
    /// Returns `true` after the transition is installed.  Typed layouts
    /// that rebuild storage return `false` when an allocation stage leaves
    /// the collector exception pending, and must not redispatch on `false`.
    /// Default just relabels the strategy pointer: correct only for
    /// `ObjectDictStrategy`, whose storage already is the object table.
    ///
    /// # Safety
    /// `w_dict` must point at a valid `W_DictObject` whose
    /// `dstrategy` is `self`.
    unsafe fn switch_to_object_strategy(&self, w_dict: PyObjectRef) -> bool {
        crate::dictmultiobject::w_dict_set_strategy(w_dict, object_dict_strategy_ref());
        true
    }

    /// `dictmultiobject.py listview_bytes` — default returns
    /// `None`; bytes/str strategies override to expose backing list.
    fn listview_bytes(&self, _w_dict: PyObjectRef) -> Option<Vec<Vec<u8>>> {
        None
    }

    /// `dictmultiobject.py listview_ascii` — default returns
    /// `None`.
    fn listview_ascii(&self, _w_dict: PyObjectRef) -> Option<Vec<String>> {
        None
    }

    /// `dictmultiobject.py listview_int` — default returns
    /// `None`.
    fn listview_int(&self, _w_dict: PyObjectRef) -> Option<Vec<i64>> {
        None
    }

    /// `dictmultiobject.py DictStrategy.view_as_kwargs` — `(None, None)`.
    /// EmptyDictStrategy answers `([], [])`; KwargsDictStrategy and
    /// UnicodeDictStrategy override with two fixed-size arrays.
    ///
    /// # Safety
    /// `w_dict` must be a valid PyObjectRef.
    unsafe fn view_as_kwargs(
        &self,
        _w_dict: PyObjectRef,
    ) -> (*mut crate::FixedObjectArray, *mut crate::FixedObjectArray) {
        (std::ptr::null_mut(), std::ptr::null_mut())
    }

    /// Strategy-side GC trace dispatch for `W_DictObject.dstorage`.
    ///
    /// TODO: RPython's translator generates a
    /// per-`rerased`-pair GC trace function from the
    /// `new_erasing_pair("name")` call (`rpython/rlib/rerased.py`
    /// `new_erasing_pair`), so each PyPy strategy's storage layout
    /// (`r_dict`, `Dict[str, ...]`, `Dict[int, ...]`, parallel arrays)
    /// is traced through its compile-time-known type.  Pyre's
    /// `W_DictObject.dstorage: GCREF` is erased at runtime, so the
    /// per-strategy trace must dispatch through this trait method.
    ///
    /// Default walks [`ObjectDictStorage`], `ObjectDictStrategy`'s table.
    /// A strategy with its own storage overrides this to walk i64-keyed
    /// pairs (skipping the i64 half), `BytesKey` pairs (the block and the
    /// value), `UnicodeKey` pairs (the string object and the value), or
    /// parallel `keys`/`values` arrays.
    ///
    /// # Safety
    /// `w_dict` must be a valid PyObjectRef pointing at a W_DictObject
    /// whose strategy is `self`.  `visitor` may mutate the visited
    /// PyObjectRef slot to relocate the referenced object during GC.
    unsafe fn walk_gc_refs(&self, w_dict: PyObjectRef, visitor: &mut dyn FnMut(*mut PyObjectRef)) {
        let entries = crate::dictmultiobject::w_dict_object_storage_mut(w_dict);
        visitor(entries.entries_slot() as *mut PyObjectRef);
        for (key, value) in entries.iter_mut_for_trace() {
            // See `w_dict_walk_entries_mut` — visit the pointer word;
            // `Entry.f_hash` is not a GC ref.
            let key_ptr = key as *const crate::dictmultiobject::ObjectKey
                as *mut crate::dictmultiobject::ObjectKey;
            visitor(std::ptr::addr_of_mut!((*key_ptr).0));
            visitor(value as *mut PyObjectRef);
        }
        entries.visit_indexes(&mut |slot| visitor(slot as *mut PyObjectRef));
    }
}

/// Convert a dict-strategy miss (`PY_NULL`) back to `Option`.
#[inline]
pub fn nullable_to_option(w: PyObjectRef) -> Option<PyObjectRef> {
    if w.is_null() { None } else { Some(w) }
}

/// `dictmultiobject.py EmptyDictStrategy`.
///
/// ```python
/// class EmptyDictStrategy(DictStrategy):
///     erase, unerase = rerased.new_erasing_pair("empty")
///
///     def get_empty_storage(self):
///         return self.erase(None)
///
///     def switch_to_correct_strategy(self, w_dict, w_key):
///         if type(w_key) is self.space.StringObjectCls:
///             self.switch_to_bytes_strategy(w_dict)
///             return
///         if type(w_key) is self.space.UnicodeObjectCls:
///             self.switch_to_unicode_strategy(w_dict)
///             return
///         w_type = self.space.type(w_key)
///         if self.space.is_w(w_type, self.space.w_int):
///             self.switch_to_int_strategy(w_dict)
///         elif w_type.compares_by_identity():
///             self.switch_to_identity_strategy(w_dict)
///         else:
///             self.switch_to_object_strategy(w_dict)
///
///     def getitem(self, w_dict, w_key):
///         self.space.hash(w_key)
///         return None
/// ```
///
/// `switch_to_correct_strategy` discriminates the key type:
/// `is_bytes` → Bytes, exact str → Unicode, plain `is_int`
/// (excluding bool) → Int.  IdentityDictStrategy is selected by
/// the `compares_by_identity` MRO walker (Slice D5) routed through
/// `dict_eq_hook::try_compares_by_identity`; everything else falls
/// into the Object fallback.
#[repr(C)]
pub struct EmptyDictStrategy {
    pub base: DictStrategy,
}
impl From<DictStrategy> for EmptyDictStrategy {
    fn from(base: DictStrategy) -> Self {
        Self { base }
    }
}
crate::dict_strategy_class!(empty_dict_class, EmptyDictStrategy);
crate::define_prebuilt_dict_strategy!(
    EMPTY_DICT_STRATEGY_REF,
    empty_dict_strategy_ref,
    EmptyDictStrategy,
    empty_dict_class
);

/// `w_dict.dstorage = strategy.erase(storage)` / `w_dict.set_strategy`:
/// one `setfield_gc` pair, with its barrier in front of it. The box is
/// filled before it is installed, so it is recorded too when it is old.
pub unsafe fn install_dict_storage(
    w_dict: PyObjectRef,
    storage: GCREF,
    strategy: &'static DictStrategy,
) {
    if crate::gil_ready::gil_disabled_word() != 0 {
        publish_dict_storage(w_dict, storage, strategy);
        return;
    }
    crate::gc_hook::gc_store_write_barrier(w_dict as crate::gc_hook::GCREF);
    crate::gc_hook::gc_store_write_barrier(storage);
    let dict = &mut *(w_dict as *mut crate::dictmultiobject::W_DictObject);
    dict.dstorage = storage;
    dict.dstrategy = strategy;
}

/// Publish `dstorage` and `dstrategy` together when the GIL is disabled: a
/// null table, the strategy, the table. [`load_dict_storage_pair`] is the
/// reader. A release fence in front of a relaxed store orders it like a
/// release store, and the translator reads a relaxed store as the field write
/// it is. Nothing between the first store and the last can collect.
///
/// A trace calls this as a residual, so the barriers of the stores run here:
/// the backend adds them only to the stores it compiles.
#[majit_macros::dont_look_inside_cannot_raise]
pub unsafe fn publish_dict_storage(
    w_dict: PyObjectRef,
    storage: GCREF,
    strategy: &'static DictStrategy,
) {
    crate::gc_hook::try_gc_write_barrier(w_dict as GCREF);
    crate::gc_hook::try_gc_write_barrier(storage);
    let dict = w_dict as *mut W_DictObject;
    fence(Ordering::Release);
    AtomicPtr::<GCREFOpaque>::from_ptr(std::ptr::addr_of_mut!((*dict).dstorage))
        .store(std::ptr::null_mut(), Ordering::Relaxed);
    fence(Ordering::Release);
    // A pointer cast of the field's address hides the field from the
    // translator, so this word is stored without `AtomicPtr`.
    (*dict).dstrategy = strategy;
    fence(Ordering::Release);
    AtomicPtr::<GCREFOpaque>::from_ptr(std::ptr::addr_of_mut!((*dict).dstorage))
        .store(storage, Ordering::Relaxed);
}

/// Publish a new table pointer while the strategy word stays the same.
pub(crate) unsafe fn publish_dict_table(w_dict: PyObjectRef, storage: GCREF) {
    if crate::gil_ready::gil_disabled_word() != 0 {
        let dict = w_dict as *mut W_DictObject;
        fence(Ordering::Release);
        AtomicPtr::<GCREFOpaque>::from_ptr(std::ptr::addr_of_mut!((*dict).dstorage))
            .store(storage, Ordering::Relaxed);
    } else {
        let dict = &mut *(w_dict as *mut crate::dictmultiobject::W_DictObject);
        dict.dstorage = storage;
    }
    dict_write_barrier(w_dict);
}

/// [`install_dict_storage`] for a module dict, whose strategy word is the
/// quasi-immutable `mstrategy?`.
pub(crate) unsafe fn install_module_dict_storage(
    w_dict: PyObjectRef,
    storage: GCREF,
    strategy: &'static DictStrategy,
) {
    if crate::gil_ready::gil_disabled_word() != 0 {
        publish_module_dict_storage(w_dict, storage, strategy);
    } else {
        let raw = &mut *(w_dict as *mut W_ModuleDictObject);
        raw.set_strategy(strategy);
        raw.dstorage = storage;
    }
    dict_write_barrier(w_dict);
}

/// [`publish_dict_storage`] for a module dict. The field lock of `mstrategy?`
/// is taken, and its loops are invalidated, before `dstorage` becomes null: a
/// reader spins while it is.
#[majit_macros::dont_look_inside_cannot_raise]
unsafe fn publish_module_dict_storage(
    w_dict: PyObjectRef,
    storage: GCREF,
    strategy: &'static DictStrategy,
) {
    let md = w_dict as *mut W_ModuleDictObject;
    crate::quasi_immut_store!((*md).mutate_mstrategy() =>
        fence(Ordering::Release);
        AtomicPtr::<GCREFOpaque>::from_ptr(std::ptr::addr_of_mut!((*md).dstorage))
            .store(std::ptr::null_mut(), Ordering::Relaxed);
        fence(Ordering::Release);
        AtomicPtr::<DictStrategy>::from_ptr(std::ptr::addr_of_mut!((*md).mstrategy))
            .store(strategy as *const DictStrategy as *mut DictStrategy, Ordering::Relaxed);
        fence(Ordering::Release);
        AtomicPtr::<GCREFOpaque>::from_ptr(std::ptr::addr_of_mut!((*md).dstorage))
            .store(storage, Ordering::Relaxed);
    );
}

/// Load a consistent `(strategy, dstorage)` pair without taking the dict lock.
///
/// The reader is never at a safepoint: no collection runs, so no address is
/// used twice, so an unchanged non-null `d` means that no writer ran between
/// the two loads.
///
/// It only loads, and its callers may be elidable.
#[majit_macros::dont_look_inside_cannot_raise]
#[majit_macros::no_random_effects_on_gcobjs]
unsafe fn load_dict_storage_pair(obj: PyObjectRef) -> (&'static DictStrategy, GCREF) {
    let (dstorage_ptr, strategy_ptr) = if is_module_dict(obj) {
        let md = obj as *mut W_ModuleDictObject;
        (
            std::ptr::addr_of_mut!((*md).dstorage),
            std::ptr::addr_of_mut!((*md).mstrategy),
        )
    } else {
        let dict = obj as *mut W_DictObject;
        (
            std::ptr::addr_of_mut!((*dict).dstorage),
            std::ptr::addr_of_mut!((*dict).dstrategy) as *mut *mut DictStrategy,
        )
    };
    let d_atomic = AtomicPtr::<GCREFOpaque>::from_ptr(dstorage_ptr);
    let s_atomic = AtomicPtr::<DictStrategy>::from_ptr(strategy_ptr);
    let mut tries = 0u32;
    loop {
        let d = d_atomic.load(Ordering::Acquire);
        let s = s_atomic.load(Ordering::Acquire);
        let d2 = d_atomic.load(Ordering::Acquire);
        if d == d2 && !s.is_null() {
            let strategy = &*s;
            if !d.is_null() {
                return (strategy, d);
            }
            match strategy.strategy_kind() {
                StrategyKind::Empty | StrategyKind::EmptyKwargs => {
                    return (strategy, d);
                }
                _ => {}
            }
        }
        std::hint::spin_loop();
        tries += 1;
        if tries >= 100 {
            std::thread::yield_now();
            tries = 0;
        }
    }
}

/// Install a freshly allocated strategy storage on an empty dict.
///
/// RPython's `w_dict.dstorage = strategy.erase(storage)` is a `setfield_gc`:
/// the GC transform roots and reloads `w_dict` across the storage allocation,
/// then records the old-to-young edge.  Do the same explicitly here.
unsafe fn install_empty_strategy(w_dict: PyObjectRef, strategy: &'static DictStrategy) {
    let _roots = crate::gc_roots::push_roots();
    let dict_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(w_dict);
    let storage = strategy.get_empty_storage();
    let storage_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(storage as crate::PyObjectRef);
    let w_dict = crate::gc_roots::shadow_stack_get(dict_slot);
    let storage = crate::gc_roots::shadow_stack_get(storage_slot) as GCREF;
    install_dict_storage(w_dict, storage, strategy);
}

impl EmptyDictStrategy {
    /// `dictmultiobject.py switch_to_correct_strategy`.
    ///
    /// # Safety
    /// `w_dict` and `w_key` must be valid PyObjectRef.
    pub(crate) unsafe fn switch_to_correct_strategy(
        &self,
        w_dict: PyObjectRef,
        w_key: PyObjectRef,
    ) {
        // `:693-695 type(w_key) is self.space.StringObjectCls`
        // (Python 2 str / Python 3 bytes).
        if is_exact_bytes_key(w_key) {
            self.switch_to_bytes_strategy(w_dict);
            return;
        }
        // `:696-698 type(w_key) is self.space.UnicodeObjectCls`
        // (Python 2 unicode / Python 3 str).
        if crate::is_exact_type(w_key, &crate::STR_TYPE) {
            install_empty_strategy(w_dict, unicode_dict_strategy_ref());
            return;
        }
        // `:700-701 is_w(w_type, self.space.w_int)` — plain int only;
        // bool inherits from int in Python 3 but PyPy's
        // `is_w(type(b), w_int)` is False because `type(True) is bool`.
        if crate::listobject::is_plain_int1(w_key) {
            self.switch_to_int_strategy(w_dict);
            return;
        }
        // `:702-705 elif w_type.compares_by_identity():
        //     self.switch_to_identity_strategy(w_dict)`.
        // `w_type` is `space.type(w_key)`. The hook is
        // `dict_eq_hook::try_compares_by_identity` (pyre-interpreter
        // installs the MRO walker at startup; pyre-object snapshot/lib
        // tests return `None` and fall through to the Object strategy).
        if key_compares_by_identity(w_key) {
            self.switch_to_identity_strategy(w_dict);
            return;
        }
        self.switch_to_object_strategy(w_dict);
    }

    /// `dictmultiobject.py switch_to_int_strategy`:
    /// ```python
    /// def switch_to_int_strategy(self, w_dict):
    ///     strategy = self.space.fromcache(IntDictStrategy)
    ///     storage = strategy.get_empty_storage()
    ///     w_dict.set_strategy(strategy)
    ///     w_dict.dstorage = storage
    /// ```
    ///
    /// Empty dest storage is `erased(None)`; overwriting `dstorage`
    /// with the fresh `IntDictStrategy::get_empty_storage` box matches
    /// `w_dict.dstorage = storage`.
    ///
    /// # Safety
    /// `w_dict` must point at a valid `W_DictObject` whose strategy
    /// is currently `EmptyDictStrategy`.
    unsafe fn switch_to_int_strategy(&self, w_dict: PyObjectRef) {
        install_empty_strategy(w_dict, int_dict_strategy_ref());
    }

    /// `dictmultiobject.py switch_to_bytes_strategy`:
    /// ```python
    /// def switch_to_bytes_strategy(self, w_dict):
    ///     strategy = self.space.fromcache(BytesDictStrategy)
    ///     storage = strategy.get_empty_storage()
    ///     w_dict.set_strategy(strategy)
    ///     w_dict.dstorage = storage
    /// ```
    ///
    /// The field overwrite is a `setfield_gc`; same lifetime contract
    /// as `switch_to_int_strategy`.
    ///
    /// # Safety
    /// Same as [`switch_to_int_strategy`].
    unsafe fn switch_to_bytes_strategy(&self, w_dict: PyObjectRef) {
        install_empty_strategy(w_dict, bytes_dict_strategy_ref());
    }

    /// `dictmultiobject.py switch_to_identity_strategy`:
    /// ```python
    /// def switch_to_identity_strategy(self, w_dict):
    ///     from pypy.objspace.std.identitydict import IdentityDictStrategy
    ///     strategy = self.space.fromcache(IdentityDictStrategy)
    ///     storage = strategy.get_empty_storage()
    ///     w_dict.set_strategy(strategy)
    ///     w_dict.dstorage = storage
    /// ```
    ///
    /// IdentityDictStrategy storage shape matches ObjectDictStrategy
    /// (`Vec<(PyObjectRef, PyObjectRef)>`) — distinction is in the
    /// lookup comparison (raw `==` instead of `dict_keys_equal`).  We
    /// still allocate a fresh box per PyPy's set_strategy + dstorage
    /// reset contract.
    ///
    /// # Safety
    /// Same as [`switch_to_int_strategy`].
    unsafe fn switch_to_identity_strategy(&self, w_dict: PyObjectRef) {
        install_empty_strategy(w_dict, crate::identitydict::identity_dict_strategy_ref());
    }
}

/// `kwargsdict.py EmptyKwargsDictStrategy(EmptyDictStrategy)`.
///
/// ```python
/// class EmptyKwargsDictStrategy(EmptyDictStrategy):
///     def switch_to_unicode_strategy(self, w_dict):
///         strategy = self.space.fromcache(KwargsDictStrategy)
///         storage = strategy.get_empty_storage()
///         w_dict.set_strategy(strategy)
///         w_dict.dstorage = storage
/// ```
///
/// Rust has no inheritance: the override is expressed as a
/// separate struct whose `setitem` / `setitem_str` route the
/// unicode-key branch into `KwargsDictStrategy` instead of
/// `UnicodeDictStrategy`.  Non-unicode key branches and every
/// other DictStrategy hook delegate to `EmptyDictStrategy`
/// because PyPy's subclass inherits those methods unchanged.
#[repr(C)]
pub struct EmptyKwargsDictStrategy {
    pub base: EmptyDictStrategy,
}
crate::dict_strategy_class!(empty_kwargs_dict_class, EmptyKwargsDictStrategy);
crate::define_prebuilt_dict_strategy!(
    EMPTY_KWARGS_DICT_STRATEGY_REF,
    empty_kwargs_dict_strategy_ref,
    EmptyKwargsDictStrategy,
    empty_kwargs_dict_class
);

impl EmptyKwargsDictStrategy {
    /// `kwargsdict.py switch_to_unicode_strategy` — the
    /// subclass override; promotes the W_DictObject straight to
    /// `KwargsDictStrategy` instead of `UnicodeDictStrategy`.
    ///
    /// # Safety
    /// `w_dict` must be a W_DictObject whose strategy is
    /// `EmptyKwargsDictStrategy`.
    unsafe fn switch_to_kwargs_strategy(&self, w_dict: PyObjectRef) {
        install_empty_strategy(w_dict, crate::kwargsdict::kwargs_dict_strategy_ref());
    }

    /// `dictmultiobject.py switch_to_correct_strategy`
    /// duplicated with the unicode branch redirected per PyPy's
    /// subclass MRO dispatch (kwargsdict.py switch_to_unicode_strategy).
    ///
    /// # Safety
    /// `w_dict` and `w_key` must be valid PyObjectRef.
    pub(crate) unsafe fn switch_to_correct_strategy(
        &self,
        w_dict: PyObjectRef,
        w_key: PyObjectRef,
    ) {
        if is_exact_bytes_key(w_key) {
            crate::dictmultiobject::EmptyDictStrategy::cached().switch_to_bytes_strategy(w_dict);
            return;
        }
        if crate::is_exact_type(w_key, &crate::STR_TYPE) {
            self.switch_to_kwargs_strategy(w_dict);
            return;
        }
        if crate::listobject::is_plain_int1(w_key) {
            crate::dictmultiobject::EmptyDictStrategy::cached().switch_to_int_strategy(w_dict);
            return;
        }
        if key_compares_by_identity(w_key) {
            crate::dictmultiobject::EmptyDictStrategy::cached().switch_to_identity_strategy(w_dict);
            return;
        }
        // `kwargsdict.py EmptyKwargsDictStrategy` inherits the parent's
        // `switch_to_object_strategy` (`dictmultiobject.py`),
        // which allocates ObjectDictStrategy's empty Vec. Routing
        // through the parent avoids leaving `w_dict_new_kwargs`'s
        // null `dstorage` in place when the first key isn't unicode.
        crate::dictmultiobject::EmptyDictStrategy::cached().switch_to_object_strategy(w_dict);
    }
}

#[majit_macros::icf_distinct_methods]
impl DictStrategyMethods for EmptyKwargsDictStrategy {
    fn strategy_kind(&self) -> StrategyKind {
        StrategyKind::EmptyKwargs
    }

    /// `kwargsdict.py` inherits `EmptyDictStrategy.get_empty_storage`.
    fn get_empty_storage(&self) -> GCREF {
        crate::dictmultiobject::EmptyDictStrategy::cached().get_empty_storage()
    }

    /// An empty kwargs dict has the `erased(None)` null `dstorage` from
    /// `w_dict_new_kwargs` and holds no entries — `setitem`/`setitem_str`
    /// switch to a concrete strategy before storing — so there is nothing
    /// to trace.  Same walk as `EmptyDictStrategy`.
    unsafe fn walk_gc_refs(
        &self,
        _w_dict: PyObjectRef,
        _visitor: &mut dyn FnMut(*mut PyObjectRef),
    ) {
    }

    unsafe fn getitem(&self, w_dict: PyObjectRef, w_key: PyObjectRef) -> PyObjectRef {
        crate::dictmultiobject::EmptyDictStrategy::cached().getitem(w_dict, w_key)
    }

    /// `kwargsdict.py EmptyKwargsDictStrategy` inherits
    /// `EmptyDictStrategy.getitem_str` (`return None`).
    unsafe fn getitem_str(&self, w_dict: PyObjectRef, key: *mut Utf8Str) -> PyObjectRef {
        crate::dictmultiobject::EmptyDictStrategy::cached().getitem_str(w_dict, key)
    }

    unsafe fn setitem(
        &self,
        mut w_dict: PyObjectRef,
        mut w_key: PyObjectRef,
        mut w_value: PyObjectRef,
    ) {
        // `dictmultiobject.py setitem` — promote via the subclass's
        // `switch_to_correct_strategy`, then setitem on the new
        // strategy.  The kwargs override redirects the unicode
        // branch to KwargsDictStrategy.
        crate::with_roots!(w_dict, w_key, w_value => {
            self.switch_to_correct_strategy(w_dict, w_key)
        });
        crate::dictmultiobject::w_dict_store(w_dict, w_key, w_value);
    }

    unsafe fn setitem_str(
        &self,
        mut w_dict: PyObjectRef,
        key: *mut Utf8Str,
        mut w_value: PyObjectRef,
    ) {
        // `dictmultiobject.py` setitem_str — caller already
        // chose the str-keyed path, so promote directly to
        // KwargsDictStrategy via the subclass override.
        // The STR payload is a movable GC object; pin it with
        // `w_dict` / `w_value` across `switch_to_kwargs_strategy`.
        let mut w_key = key as PyObjectRef;
        crate::with_roots!(w_dict, w_key, w_value => self.switch_to_kwargs_strategy(w_dict));
        w_dict_setitem_str_storage_hashed(w_dict, w_key as *mut Utf8Str, 0, w_value);
    }

    unsafe fn delitem(&self, w_dict: PyObjectRef, w_key: PyObjectRef) -> bool {
        crate::dictmultiobject::EmptyDictStrategy::cached().delitem(w_dict, w_key)
    }

    unsafe fn length(&self, w_dict: PyObjectRef) -> usize {
        crate::dictmultiobject::EmptyDictStrategy::cached().length(w_dict)
    }

    unsafe fn length_of(&self, dstorage: GCREF) -> usize {
        crate::dictmultiobject::EmptyDictStrategy::cached().length_of(dstorage)
    }

    unsafe fn w_keys(&self, w_dict: PyObjectRef) -> Vec<PyObjectRef> {
        crate::dictmultiobject::EmptyDictStrategy::cached().w_keys(w_dict)
    }

    unsafe fn values(&self, w_dict: PyObjectRef) -> Vec<PyObjectRef> {
        crate::dictmultiobject::EmptyDictStrategy::cached().values(w_dict)
    }

    unsafe fn items(&self, w_dict: PyObjectRef) -> Vec<(PyObjectRef, PyObjectRef)> {
        crate::dictmultiobject::EmptyDictStrategy::cached().items(w_dict)
    }

    unsafe fn nth_key(&self, w_dict: PyObjectRef, index: usize) -> PyObjectRef {
        crate::dictmultiobject::EmptyDictStrategy::cached().nth_key(w_dict, index)
    }

    unsafe fn nth_value(&self, w_dict: PyObjectRef, index: usize) -> PyObjectRef {
        crate::dictmultiobject::EmptyDictStrategy::cached().nth_value(w_dict, index)
    }

    unsafe fn clear(&self, w_dict: PyObjectRef) {
        crate::dictmultiobject::EmptyDictStrategy::cached().clear(w_dict);
    }

    unsafe fn popitem(&self, w_dict: PyObjectRef) -> Option<(PyObjectRef, PyObjectRef)> {
        crate::dictmultiobject::EmptyDictStrategy::cached().popitem(w_dict)
    }

    unsafe fn view_as_kwargs(
        &self,
        w_dict: PyObjectRef,
    ) -> (*mut crate::FixedObjectArray, *mut crate::FixedObjectArray) {
        crate::dictmultiobject::EmptyDictStrategy::cached().view_as_kwargs(w_dict)
    }

    /// `kwargsdict.py EmptyKwargsDictStrategy` inherits the parent's
    /// `switch_to_object_strategy` (`dictmultiobject.py`).
    /// Delegate to `EmptyDictStrategy` so the null `dstorage` from
    /// `w_dict_new_kwargs` is replaced by ObjectDictStrategy's empty
    /// Vec — without this, the typed parent's relabel-only default
    /// would leave the null pointer in place.
    unsafe fn switch_to_object_strategy(&self, w_dict: PyObjectRef) -> bool {
        crate::dictmultiobject::EmptyDictStrategy::cached().switch_to_object_strategy(w_dict)
    }

    /// `kwargsdict.py EmptyKwargsDictStrategy` inherits empty-dict behavior: copying an
    /// empty kwargs dict returns a fresh empty kwargs dict on the
    /// EmptyKwargsDictStrategy so the first unicode setitem still
    /// promotes directly to KwargsDictStrategy (skipping the regular
    /// EmptyDictStrategy intermediate that goes through
    /// UnicodeDictStrategy).
    unsafe fn copy(&self, _w_dict: PyObjectRef) -> PyObjectRef {
        crate::dictmultiobject::w_dict_new_kwargs()
    }
}

#[majit_macros::icf_distinct_methods]
impl DictStrategyMethods for EmptyDictStrategy {
    fn strategy_kind(&self) -> StrategyKind {
        StrategyKind::Empty
    }

    fn get_empty_storage(&self) -> GCREF {
        // `erased(None)` — null is the only inhabitant of "empty
        // storage" before a switch installs a real backing.
        std::ptr::null_mut()
    }

    /// An empty dict holds `erased(None)` and no entries.  Walking it as
    /// `ObjectDictStorage` would dereference null, the same kwargs empty
    /// case (`EmptyKwargsDictStrategy.walk_gc_refs`).
    unsafe fn walk_gc_refs(
        &self,
        _w_dict: PyObjectRef,
        _visitor: &mut dyn FnMut(*mut PyObjectRef),
    ) {
    }

    /// `dictmultiobject.py EmptyDictStrategy.switch_to_object_strategy`
    /// — `storage = strategy.get_empty_storage(); w_dict.set_strategy(strategy);
    /// w_dict.dstorage = storage`.  Allocates a fresh Object-shape box
    /// so subclasses whose `dstorage` is null (`w_dict_new_kwargs`)
    /// don't end up with an ObjectDictStrategy label over a null
    /// pointer.  The field overwrite is a `setfield_gc`.
    unsafe fn switch_to_object_strategy(&self, w_dict: PyObjectRef) -> bool {
        install_empty_strategy(w_dict, object_dict_strategy_ref());
        true
    }

    unsafe fn getitem(&self, _w_dict: PyObjectRef, w_key: PyObjectRef) -> PyObjectRef {
        // `dictmultiobject.py EmptyDictStrategy.getitem`:
        //   # in case the key is unhashable, try to hash it
        //   self.space.hash(w_key)
        //   # return None anyway
        //   return None
        // Force a hash dispatch so user-defined `__hash__` side effects
        // fire and unhashable types surface a TypeError up through the
        // hook trampoline.  Partial parity: `space.hash_w` currently
        // swallows hash errors (returns `0` for unhashable), so the
        // TypeError surfaces only if the callback is installed and
        // routed through a future Result-aware variant.  Tracked in
        // MEMORY as the "hash hook error propagation" epic.
        let _ = crate::dict_callbacks::space_hash_w(w_key);
        PY_NULL
    }

    /// `dictmultiobject.py EmptyDictStrategy.getitem_str` — `return None`.
    unsafe fn getitem_str(&self, _w_dict: PyObjectRef, _key: *mut Utf8Str) -> PyObjectRef {
        PY_NULL
    }

    // dictmultiobject.py setdefault
    unsafe fn setdefault(
        &self,
        w_dict: PyObjectRef,
        w_key: PyObjectRef,
        w_value: PyObjectRef,
    ) -> PyObjectRef {
        let roots = crate::gc_roots::push_roots();
        let base = roots.publish(&[w_dict, w_key, w_value]);
        self.switch_to_correct_strategy(roots.get(base), roots.get(base + 1));
        crate::dictmultiobject::w_dict_store(
            roots.get(base),
            roots.get(base + 1),
            roots.get(base + 2),
        );
        // `EmptyDictStrategy.setdefault` `return w_default` after
        // `w_dict.setitem` (`dictmultiobject.py`); `setitem` is a
        // collecting malloc, so the default is `pop_roots`.
        roots.get(base + 2)
    }

    // dictmultiobject.py pop
    unsafe fn pop(
        &self,
        _w_dict: PyObjectRef,
        _w_key: PyObjectRef,
        w_default: Option<PyObjectRef>,
    ) -> Result<PyObjectRef, DictPopError> {
        if let Some(d) = w_default {
            Ok(d)
        } else {
            Err(DictPopError)
        }
    }

    unsafe fn setitem(
        &self,
        mut w_dict: PyObjectRef,
        mut w_key: PyObjectRef,
        mut w_value: PyObjectRef,
    ) {
        // `dictmultiobject.py setitem`:
        //   self.switch_to_correct_strategy(w_dict, w_key)
        //   w_dict.setitem(w_key, w_value)
        crate::with_roots!(w_dict, w_key, w_value => {
            self.switch_to_correct_strategy(w_dict, w_key)
        });
        crate::dictmultiobject::w_dict_store(w_dict, w_key, w_value);
    }

    unsafe fn setitem_str(
        &self,
        mut w_dict: PyObjectRef,
        key: *mut Utf8Str,
        mut w_value: PyObjectRef,
    ) {
        // `dictmultiobject.py setitem_str`:
        //   self.switch_to_unicode_strategy(w_dict)
        //   w_dict.setitem_str(key, w_value)
        // Unicode-strategy promotion is direct since the caller has
        // already chosen the str-keyed path.
        // The STR payload is a movable GC object; pin it with
        // `w_dict` / `w_value` across `install_empty_strategy`.
        let mut w_key = key as PyObjectRef;
        crate::with_roots!(w_dict, w_key, w_value => {
            install_empty_strategy(w_dict, unicode_dict_strategy_ref())
        });
        w_dict_setitem_str_storage_hashed(w_dict, w_key as *mut Utf8Str, 0, w_value);
    }

    unsafe fn delitem(&self, _w_dict: PyObjectRef, w_key: PyObjectRef) -> bool {
        // `dictmultiobject.py EmptyDictStrategy.delitem`:
        //   # in case the key is unhashable, try to hash it
        //   self.space.hash(w_key)
        //   raise KeyError
        // Pyre returns false; the caller raises KeyError.  Same hash
        // dispatch ordering as `getitem` above so unhashable types
        // surface TypeError before KeyError once the hash hook
        // propagates errors (see "hash hook error propagation" epic).
        let _ = crate::dict_callbacks::space_hash_w(w_key);
        false
    }

    unsafe fn length(&self, _w_dict: PyObjectRef) -> usize {
        0
    }

    unsafe fn length_of(&self, _dstorage: GCREF) -> usize {
        0
    }

    unsafe fn w_keys(&self, _w_dict: PyObjectRef) -> Vec<PyObjectRef> {
        Vec::new()
    }

    unsafe fn values(&self, _w_dict: PyObjectRef) -> Vec<PyObjectRef> {
        Vec::new()
    }

    unsafe fn items(&self, _w_dict: PyObjectRef) -> Vec<(PyObjectRef, PyObjectRef)> {
        Vec::new()
    }

    /// `dictmultiobject.py EmptyDictStrategy.getiterkeys` is `iter([])`.
    unsafe fn nth_key(&self, _w_dict: PyObjectRef, _index: usize) -> PyObjectRef {
        PY_NULL
    }

    /// `dictmultiobject.py EmptyDictStrategy.getitervalues` is `iter([])`.
    unsafe fn nth_value(&self, _w_dict: PyObjectRef, _index: usize) -> PyObjectRef {
        PY_NULL
    }

    unsafe fn clear(&self, _w_dict: PyObjectRef) {
        // Already empty; no-op.
    }

    unsafe fn popitem(&self, _w_dict: PyObjectRef) -> Option<(PyObjectRef, PyObjectRef)> {
        // `dictmultiobject.py popitem` — KeyError.
        None
    }

    /// `dictmultiobject.py EmptyDictStrategy.view_as_kwargs`:
    /// `return ([], [])`. Empty kwarg fast path succeeds with zero entries.
    unsafe fn view_as_kwargs(
        &self,
        _w_dict: PyObjectRef,
    ) -> (*mut crate::FixedObjectArray, *mut crate::FixedObjectArray) {
        let keys = crate::object_array::alloc_object_array_young_nonmoving_clear(0);
        if keys.is_null() {
            return (std::ptr::null_mut(), std::ptr::null_mut());
        }
        let values = crate::object_array::alloc_object_array_young_nonmoving_clear(0);
        if values.is_null() {
            return (std::ptr::null_mut(), std::ptr::null_mut());
        }
        (keys, values)
    }

    /// Copying an empty dict yields a fresh empty dict on the same
    /// `EmptyDictStrategy` so the first setitem still triggers
    /// `switch_to_correct_strategy` per `dictmultiobject.py`.
    unsafe fn copy(&self, _w_dict: PyObjectRef) -> PyObjectRef {
        crate::dictmultiobject::w_dict_new()
    }
}

/// `dictmultiobject.py ObjectDictStrategy`.
///
/// ```python
/// class ObjectDictStrategy(AbstractTypedStrategy, DictStrategy):
///     erase, unerase = rerased.new_erasing_pair("object")
///
///     def wrap(self, unwrapped): return unwrapped
///     def unwrap(self, wrapped): return wrapped
///     def is_correct_type(self, w_obj): return True
///
///     def get_empty_storage(self):
///         new_dict = r_dict(self.space.eq_w, self.space.hash_w, force_non_null=True)
///         return self.erase(new_dict)
///
///     def w_keys(self, w_dict):
///         return self.space.newlist(self.unerase(w_dict.dstorage).keys())
///
///     def setitem_str(self, w_dict, s, w_value):
///         self.setitem(w_dict, self.space.newtext(s), w_value)
///
///     def switch_to_object_strategy(self, w_dict):
///         assert 0, "should be unreachable"
/// ```
///
/// The fallback "any-key" strategy: `is_correct_type` always returns
/// `True`, so any incoming key lands here.  Keys compare via
/// `space.eq_w` / `space.hash_w` — pyre's stub uses
/// [`crate::pyobject::dict_keys_equal`] from
/// [`crate::dictmultiobject`] for parity.
///
/// Skeleton implementation pending the `W_DictObject.dstorage`
/// migration; methods route through pyre's existing
/// `Vec<(PyObjectRef, PyObjectRef)>` so the strategy can be
/// switched on without disturbing call sites.
#[repr(C)]
pub struct ObjectDictStrategy {
    pub base: DictStrategy,
}
crate::dict_strategy_class!(object_dict_class, ObjectDictStrategy);
crate::define_prebuilt_dict_strategy!(
    OBJECT_DICT_STRATEGY_REF,
    object_dict_strategy_ref,
    ObjectDictStrategy,
    object_dict_class
);

#[majit_macros::icf_distinct_methods]
impl DictStrategyMethods for ObjectDictStrategy {
    fn strategy_kind(&self) -> StrategyKind {
        StrategyKind::Object
    }

    fn get_empty_storage(&self) -> GCREF {
        // `dictmultiobject.py get_empty_storage`: erased `r_dict(dict_keys_equal,
        // hash_w)` = `GcStruct("dicttable")` (rdict.py), a nursery object.
        // `rordereddict.py ll_newdict` / `jtransform.py rewrite_op_malloc`.
        crate::lltype::malloc_young_nonmoving_storage!(
            crate::dictmultiobject::object_dict_storage_gc_type_id(),
            crate::dictmultiobject::OBJECT_DICT_STORAGE_SIZE,
            crate::dictmultiobject::OBJECT_DICT_STORAGE_ALIGN,
            crate::dictmultiobject::ObjectDictStorage,
            d => crate::rordereddict::rdict_ll_newdict_custom_fields!(
                d,
                crate::dict_callbacks::object_key_build_hasher(),
            ),
        ) as GCREF
    }

    /// `dictmultiobject.py getitem` — `self.unerase
    /// (w_dict.dstorage).get(w_key)`. Body in
    /// `w_dict_lookup_object_strategy` to avoid recursing through
    /// `w_dict_lookup`.
    unsafe fn getitem(&self, w_dict: PyObjectRef, w_key: PyObjectRef) -> PyObjectRef {
        crate::dictmultiobject::w_dict_lookup_object_strategy(w_dict, w_key).unwrap_or(PY_NULL)
    }

    /// `dictmultiobject.py ObjectDictStrategy.getitem_str` —
    /// `AbstractTypedStrategy.getitem_str` wraps `newtext(key)` then
    /// `getitem`. `StdObjSpace.finditem_str` / `W_DictMultiObject.getitem_str`
    /// dispatch here; the hashed override is the body the trace descends
    /// into (one-word rstr object-table probe).
    unsafe fn getitem_str(&self, w_dict: PyObjectRef, key: *mut Utf8Str) -> PyObjectRef {
        self.getitem_str_hashed(w_dict, key, 0)
    }

    unsafe fn getitem_str_hashed(
        &self,
        w_dict: PyObjectRef,
        key: *mut Utf8Str,
        hash: i64,
    ) -> PyObjectRef {
        crate::dictmultiobject::w_dict_getitem_str_object_strategy_hashed(w_dict, key, hash)
            .unwrap_or(PY_NULL)
    }

    /// `dictmultiobject.py setitem_str` — `ObjectDictStrategy`
    /// overrides to wrap the str then dispatch to `setitem`.  The
    /// default-trait setitem_str does the same path; keep parity
    /// override here so reverse readers can match.
    unsafe fn setitem_str(
        &self,
        mut w_dict: PyObjectRef,
        key: *mut Utf8Str,
        mut w_value: PyObjectRef,
    ) {
        let mut w_key_str = key as PyObjectRef;
        let w_key = crate::with_roots!(w_dict, w_key_str, w_value => {
            wrap_str_storage(w_key_str as *mut Utf8Str)
        });
        self.setitem(w_dict, w_key, w_value);
    }

    /// `dictmultiobject.py setitem` — `self.unerase
    /// (w_dict.dstorage)[w_key] = w_value`; body in
    /// `w_dict_store_object_strategy` to avoid recursing through
    /// `w_dict_store`.
    unsafe fn setitem(&self, w_dict: PyObjectRef, w_key: PyObjectRef, w_value: PyObjectRef) {
        crate::dictmultiobject::w_dict_store_object_strategy(w_dict, w_key, w_value);
    }

    /// `dictmultiobject.py delitem` — `del self.unerase
    /// (w_dict.dstorage)[w_key]`; body in `w_dict_delitem_object_strategy` to avoid
    /// recursing through `w_dict_delitem`.
    unsafe fn delitem(&self, w_dict: PyObjectRef, w_key: PyObjectRef) -> bool {
        crate::dictmultiobject::w_dict_delitem_object_strategy(w_dict, w_key)
    }

    /// `dictmultiobject.py length` — `len(self.unerase
    /// (w_dict.dstorage))`; body in `w_dict_length_object_strategy` to
    /// avoid recursing through `w_dict_len`.
    unsafe fn length(&self, w_dict: PyObjectRef) -> usize {
        crate::dictmultiobject::w_dict_length_object_strategy(w_dict)
    }

    unsafe fn length_of(&self, dstorage: GCREF) -> usize {
        (*(dstorage as *const crate::dictmultiobject::ObjectDictStorage)).num_live_items
    }

    unsafe fn w_keys(&self, w_dict: PyObjectRef) -> Vec<PyObjectRef> {
        crate::dictmultiobject::w_dict_keys_object_strategy(w_dict)
    }

    unsafe fn values(&self, w_dict: PyObjectRef) -> Vec<PyObjectRef> {
        let items = crate::dictmultiobject::w_dict_items(w_dict);
        let mut values = Vec::with_capacity(items.len());
        for (_, v) in items {
            values.push(v);
        }
        values
    }

    /// `dictmultiobject.py items` — `self.unerase
    /// (w_dict.dstorage).iteritems()` materialised.
    unsafe fn items(&self, w_dict: PyObjectRef) -> Vec<(PyObjectRef, PyObjectRef)> {
        crate::dictmultiobject::w_dict_items_object_strategy(w_dict)
    }

    unsafe fn nth_key(&self, w_dict: PyObjectRef, index: usize) -> PyObjectRef {
        match crate::dictmultiobject::w_dict_object_storage(w_dict).get_slot(index) {
            Some((k, _)) => k.0,
            None => PY_NULL,
        }
    }

    unsafe fn nth_value(&self, w_dict: PyObjectRef, index: usize) -> PyObjectRef {
        match crate::dictmultiobject::w_dict_object_storage(w_dict).get_slot(index) {
            Some((_, &v)) => v,
            None => PY_NULL,
        }
    }

    unsafe fn next_slot(&self, w_dict: PyObjectRef, from: usize) -> isize {
        crate::rordereddict::ll_dictnext(
            crate::dictmultiobject::w_dict_object_storage(w_dict),
            from,
        )
    }

    unsafe fn prev_slot(&self, w_dict: PyObjectRef, before: usize) -> isize {
        crate::rordereddict::ll_dictprev(
            crate::dictmultiobject::w_dict_object_storage(w_dict),
            before,
        )
    }

    /// `dictmultiobject.py AbstractTypedStrategy.popitem`.
    unsafe fn popitem(&self, w_dict: PyObjectRef) -> Option<(PyObjectRef, PyObjectRef)> {
        let dict = &mut *(w_dict as *mut W_DictObject);
        let entries = &mut *(dict.dstorage as *mut ObjectDictStorage);
        let (key, value) = entries.pop()?;
        Some((key.0, value))
    }

    /// `dictmultiobject.py clear` — `self.unerase
    /// (w_dict.dstorage).clear()`. Direct dstorage truncation +
    /// JIT length-cache reset.
    unsafe fn clear(&self, w_dict: PyObjectRef) {
        crate::dictmultiobject::w_dict_clear_object_strategy(w_dict);
    }

    /// `dictmultiobject.py AbstractTypedStrategy.copy` —
    /// `W_DictObject(space, self, self.erase(dstorage.copy()))`.
    /// Proxy-attached W_DictObjects bypass this override in
    /// `w_dict_copy` so str-key entries that live only in the proxy
    /// survive.
    unsafe fn copy(&self, w_dict: PyObjectRef) -> PyObjectRef {
        crate::dictmultiobject::w_dict_copy_object_strategy(w_dict)
    }
}

/// `dictmultiobject.py BytesDictStrategy`.
///
/// ```python
/// class BytesDictStrategy(AbstractTypedStrategy, DictStrategy):
///     erase, unerase = rerased.new_erasing_pair("bytes")
///
///     def wrap(self, unwrapped):
///         return self.space.newbytes(unwrapped)
///     def unwrap(self, wrapped):
///         return self.space.bytes_w(wrapped)
///     def is_correct_type(self, w_obj):
///         return space.is_w(space.type(w_obj), space.w_bytes)
///
///     def get_empty_storage(self):
///         res = {}
///         mark_dict_non_null(res)
///         return self.erase(res)
///
///     def _never_equal_to(self, w_lookup_type):
///         return _never_equal_to_string(self.space, w_lookup_type)
///
///     def listview_bytes(self, w_dict):
///         return self.unerase(w_dict.dstorage).keys()
///
///     def w_keys(self, w_dict):
///         return self.space.newlist_bytes(self.listview_bytes(w_dict))
///
///     def wrapkey(space, key):
///         return space.newbytes(key)
/// ```
///
/// Bytes-keyed dict storage — `is_correct_type` returns true only for
/// W_BytesObject keys; mixed keys force `switch_to_object_strategy`
/// per `dictmultiobject.py`.  Native `RDict<BytesKey, PyObjectRef>`
/// backing — `unerase` is the block, `wrap` shares it.
#[repr(C)]
pub struct BytesDictStrategy {
    pub base: DictStrategy,
}
crate::dict_strategy_class!(bytes_dict_class, BytesDictStrategy);
crate::define_prebuilt_dict_strategy!(
    BYTES_DICT_STRATEGY_REF,
    bytes_dict_strategy_ref,
    BytesDictStrategy,
    bytes_dict_class
);

#[majit_macros::icf_distinct_methods]
impl DictStrategyMethods for BytesDictStrategy {
    fn strategy_kind(&self) -> StrategyKind {
        StrategyKind::Bytes
    }

    /// `dictmultiobject.py AbstractTypedStrategy.switch_to_object_strategy`
    /// instantiation for BytesDictStrategy — `wrap` shares the unwrapped
    /// `str` (`w_bytes_from_block`). Walks the typed `RDict<BytesKey, _>`,
    /// rebuilds `RDict<ObjectKey, _>`, drops the typed box.
    unsafe fn switch_to_object_strategy(&self, w_dict: PyObjectRef) -> bool {
        crate::dictmultiobject::w_dict_switch_bytes_to_object_strategy(w_dict)
    }

    /// `dictmultiobject.py get_empty_storage` — erased `{}`
    /// with `mark_dict_non_null` hint.  Pyre stores the typed map as
    /// `RDict<BytesKey, PyObjectRef>`: a hash bucket for O(1) lookup
    /// that also preserves insertion order.  GC-managed box
    /// (`setfield_gc` on reassign). The key is the block `unwrap` reads
    /// off the `bytes` object.
    fn get_empty_storage(&self) -> GCREF {
        // `dictmultiobject.py get_empty_storage`: erased `{}` is a nursery
        // `dicttable`. `rordereddict.py ll_newdict` /
        // `jtransform.py rewrite_op_malloc`.
        crate::lltype::malloc_young_nonmoving_storage!(
            crate::dictmultiobject::bytes_dict_storage_gc_type_id(),
            crate::dictmultiobject::BYTES_DICT_STORAGE_SIZE,
            crate::dictmultiobject::BYTES_DICT_STORAGE_ALIGN,
            crate::dictmultiobject::BytesDictStorage,
            d => crate::rordereddict::rdict_ll_newdict_fields!(d),
        ) as GCREF
    }

    /// `dictmultiobject.py AbstractTypedStrategy.getitem`.
    unsafe fn getitem(&self, mut w_dict: PyObjectRef, mut w_key: PyObjectRef) -> PyObjectRef {
        if is_exact_bytes_key(w_key) {
            return crate::dictmultiobject::w_dict_lookup_bytes_strategy(w_dict, w_key)
                .unwrap_or(PY_NULL);
        }
        // `:1099-1100 _never_equal_to(space.type(w_key))` —
        // `_never_equal_to_string` (`:21-31`) for str-keyed strategies.
        if crate::dictmultiobject::_never_equal_to_string(w_key) {
            return PY_NULL;
        }
        // `AbstractTypedStrategy.getitem` switch + re-dispatch.
        if !crate::with_roots!(w_dict, w_key => self.switch_to_object_strategy(w_dict)) {
            return PY_NULL;
        }
        crate::dictmultiobject::w_dict_lookup(w_dict, w_key).unwrap_or(PY_NULL)
    }

    /// `dictmultiobject.py AbstractTypedStrategy.setitem`.
    unsafe fn setitem(
        &self,
        mut w_dict: PyObjectRef,
        mut w_key: PyObjectRef,
        mut w_value: PyObjectRef,
    ) {
        if is_exact_bytes_key(w_key) {
            crate::dictmultiobject::w_dict_store_bytes_strategy(w_dict, w_key, w_value);
            return;
        }
        if !crate::with_roots!(w_dict, w_key, w_value => self.switch_to_object_strategy(w_dict)) {
            return;
        }
        crate::dictmultiobject::w_dict_store(w_dict, w_key, w_value);
    }

    /// `dictmultiobject.py AbstractTypedStrategy.setitem_str`
    /// — BytesDictStrategy promotes to object on str setitem_str
    /// because str ≠ bytes.
    unsafe fn setitem_str(
        &self,
        mut w_dict: PyObjectRef,
        key: *mut Utf8Str,
        mut w_value: PyObjectRef,
    ) {
        let mut w_key = key as PyObjectRef;
        let switched = crate::with_roots!(w_dict, w_key, w_value => {
            self.switch_to_object_strategy(w_dict)
        });
        if !switched {
            return;
        }
        w_dict_setitem_str_storage_hashed(w_dict, w_key as *mut Utf8Str, 0, w_value);
    }

    /// `dictmultiobject.py AbstractTypedStrategy.delitem`.
    unsafe fn delitem(&self, mut w_dict: PyObjectRef, mut w_key: PyObjectRef) -> bool {
        if is_exact_bytes_key(w_key) {
            return crate::dictmultiobject::w_dict_delitem_bytes_strategy(w_dict, w_key);
        }
        if !crate::with_roots!(w_dict, w_key => self.switch_to_object_strategy(w_dict)) {
            return false;
        }
        crate::dictmultiobject::w_dict_delitem(w_dict, w_key)
    }

    unsafe fn length(&self, w_dict: PyObjectRef) -> usize {
        crate::dictmultiobject::w_dict_length_bytes_strategy(w_dict)
    }

    unsafe fn length_of(&self, dstorage: GCREF) -> usize {
        (*(dstorage as *const crate::dictmultiobject::BytesDictStorage)).num_live_items
    }

    unsafe fn w_keys(&self, w_dict: PyObjectRef) -> Vec<PyObjectRef> {
        let items = crate::dictmultiobject::w_dict_items_bytes_strategy(w_dict);
        let mut keys = Vec::with_capacity(items.len());
        for (k, _) in items {
            keys.push(k);
        }
        keys
    }

    unsafe fn values(&self, w_dict: PyObjectRef) -> Vec<PyObjectRef> {
        let items = crate::dictmultiobject::w_dict_items_bytes_strategy(w_dict);
        let mut values = Vec::with_capacity(items.len());
        for (_, v) in items {
            values.push(v);
        }
        values
    }

    unsafe fn items(&self, w_dict: PyObjectRef) -> Vec<(PyObjectRef, PyObjectRef)> {
        crate::dictmultiobject::w_dict_items_bytes_strategy(w_dict)
    }

    unsafe fn nth_key(&self, w_dict: PyObjectRef, index: usize) -> PyObjectRef {
        let _roots = crate::gc_roots::push_roots();
        let dict_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(w_dict);
        match crate::dictmultiobject::w_dict_bytes_storage(crate::gc_roots::shadow_stack_get(
            dict_slot,
        ))
        .get_slot(index)
        {
            Some((k, _)) => crate::w_bytes_from_block(k.0),
            None => PY_NULL,
        }
    }

    unsafe fn next_slot(&self, w_dict: PyObjectRef, from: usize) -> isize {
        crate::rordereddict::ll_dictnext(crate::dictmultiobject::w_dict_bytes_storage(w_dict), from)
    }

    unsafe fn prev_slot(&self, w_dict: PyObjectRef, before: usize) -> isize {
        crate::rordereddict::ll_dictprev(
            crate::dictmultiobject::w_dict_bytes_storage(w_dict),
            before,
        )
    }

    /// `dictmultiobject.py AbstractTypedStrategy.popitem`.
    unsafe fn popitem(&self, w_dict: PyObjectRef) -> Option<(PyObjectRef, PyObjectRef)> {
        let (key, value) = {
            let dict = &mut *(w_dict as *mut W_DictObject);
            let entries = &mut *(dict.dstorage as *mut BytesDictStorage);
            let (key, value) = entries.pop()?;
            (key, value)
        };

        let _roots = crate::gc_roots::push_roots();
        let value_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(value);
        let w_key = crate::w_bytes_from_block(key.0);
        let value = crate::gc_roots::shadow_stack_get(value_slot);
        Some((w_key, value))
    }

    unsafe fn nth_value(&self, w_dict: PyObjectRef, index: usize) -> PyObjectRef {
        lock_dict_refs!(_dict_guard, w_dict);
        match crate::dictmultiobject::w_dict_bytes_storage(w_dict).get_slot(index) {
            Some((_, &value)) => value,
            None => PY_NULL,
        }
    }

    unsafe fn clear(&self, w_dict: PyObjectRef) {
        crate::dictmultiobject::w_dict_clear_bytes_strategy(w_dict);
    }

    /// `dictmultiobject.py listview_bytes` — `self.unerase
    /// (w_dict.dstorage).keys()`.  Copies each block's characters out;
    /// the stored key stays the block `unerase` holds.
    #[expect(
        clippy::not_unsafe_ptr_arg_deref,
        reason = "PyObjectRef is a GC-managed VM handle whose validity is established at the interpreter boundary; this item is the safe object-space facade"
    )]
    fn listview_bytes(&self, w_dict: PyObjectRef) -> Option<Vec<Vec<u8>>> {
        let entries = unsafe { crate::dictmultiobject::w_dict_bytes_storage(w_dict) };
        Some(entries.keys().map(|key| key.as_bytes().to_vec()).collect())
    }

    /// `BytesDictStrategy` storage is `Dict[str, W_Root]`. `unerase`
    /// yields the block the key `str` is; both that block and the value
    /// are GC refs. The block does not move, and the visit keeps it alive.
    unsafe fn walk_gc_refs(&self, w_dict: PyObjectRef, visitor: &mut dyn FnMut(*mut PyObjectRef)) {
        let entries = crate::dictmultiobject::w_dict_bytes_storage_mut(w_dict);
        visitor(entries.entries_slot() as *mut PyObjectRef);
        for (key, value) in entries.iter_mut_for_trace() {
            let key_ptr = key as *const crate::dictmultiobject::BytesKey
                as *mut crate::dictmultiobject::BytesKey;
            visitor(std::ptr::addr_of_mut!((*key_ptr).0) as *mut PyObjectRef);
            visitor(value as *mut PyObjectRef);
        }
        entries.visit_indexes(&mut |slot| visitor(slot as *mut PyObjectRef));
    }

    /// `dictmultiobject.py AbstractTypedStrategy.copy` — clone
    /// the typed `RDict<BytesKey, PyObjectRef>` backing and wrap
    /// with the same BytesDictStrategy. Cloning copies the block
    /// pointer (`wrap` shares the `str`).
    unsafe fn copy(&self, w_dict: PyObjectRef) -> PyObjectRef {
        let dict = &*(w_dict as *const crate::dictmultiobject::W_DictObject);
        let storage = &mut *(dict.dstorage as *mut crate::dictmultiobject::BytesDictStorage);
        let new_storage =
            storage.clone_to_young_box(crate::dictmultiobject::bytes_dict_storage_gc_type_id());
        if crate::gc_hook::gc_alloc_failed_pending() && new_storage.is_null() {
            return crate::PY_NULL;
        }
        crate::dictmultiobject::w_dict_new_with(bytes_dict_strategy_ref(), new_storage as GCREF)
    }
}

/// `dictmultiobject.py UnicodeDictStrategy`.
///
/// ```python
/// class UnicodeDictStrategy(AbstractTypedStrategy, DictStrategy):
///     erase, unerase = rerased.new_erasing_pair("unicode")
///
///     def wrap(self, unwrapped):
///         return unwrapped
///     def unwrap(self, wrapped):
///         assert type(wrapped) is self.space.UnicodeObjectCls
///         return wrapped
///     def is_correct_type(self, w_obj):
///         return type(w_obj) is space.UnicodeObjectCls
///
///     def get_empty_storage(self):
///         res = create_empty_unicode_key_dict(self.space)
///         return self.erase(res)
///
///     def setitem_str(self, w_dict, key, w_value):
///         self.setitem(w_dict, self.space.newtext(key), w_value)
///
///     def getitem_str(self, w_dict, key):
///         assert key is not None
///         return self.getitem(w_dict, self.space.newtext(key))
///
///     def wrapkey(space, key):
///         return key
/// ```
///
/// Unicode-keyed dict storage (Py3's str).  Unlike BytesDictStrategy,
/// `wrap`/`unwrap` are identity functions: [`UnicodeKey`] is the
/// `W_UnicodeObject` itself.  Storage is this strategy's own
/// [`UnicodeDictStorage`], `create_empty_unicode_key_dict`'s
/// `r_dict(unicode_eq, unicode_hash)`; a key that is not an exact `str`
/// rebuilds the dict on the object table
/// (`AbstractTypedStrategy.switch_to_object_strategy`).
#[repr(C)]
pub struct UnicodeDictStrategy {
    pub base: DictStrategy,
}
crate::dict_strategy_class!(unicode_dict_class, UnicodeDictStrategy);
crate::define_prebuilt_dict_strategy!(
    UNICODE_DICT_STRATEGY_REF,
    unicode_dict_strategy_ref,
    UnicodeDictStrategy,
    unicode_dict_class
);

#[majit_macros::icf_distinct_methods]
impl DictStrategyMethods for UnicodeDictStrategy {
    fn strategy_kind(&self) -> StrategyKind {
        StrategyKind::Unicode
    }

    /// `dictmultiobject.py AbstractTypedStrategy.switch_to_object_strategy`
    /// instantiation for UnicodeDictStrategy — `wrap` is the identity, so the
    /// object table holds the same key objects. Walks the typed
    /// `RDict<UnicodeKey, _>`, rebuilds `RDict<ObjectKey, _>`, drops the typed
    /// box.
    unsafe fn switch_to_object_strategy(&self, w_dict: PyObjectRef) -> bool {
        crate::dictmultiobject::w_dict_switch_unicode_to_object_strategy(w_dict)
    }

    fn get_empty_storage(&self) -> GCREF {
        crate::dictmultiobject::create_empty_unicode_key_dict()
    }

    /// `dictmultiobject.py AbstractTypedStrategy.getitem`.
    unsafe fn getitem(&self, mut w_dict: PyObjectRef, mut w_key: PyObjectRef) -> PyObjectRef {
        if crate::is_exact_type(w_key, &crate::STR_TYPE) {
            return crate::dictmultiobject::w_dict_lookup_unicode_strategy(w_dict, w_key)
                .unwrap_or(PY_NULL);
        }
        if crate::dictmultiobject::_never_equal_to_string(w_key) {
            return PY_NULL;
        }
        if !crate::with_roots!(w_dict, w_key => self.switch_to_object_strategy(w_dict)) {
            return PY_NULL;
        }
        crate::dictmultiobject::w_dict_lookup(w_dict, w_key).unwrap_or(PY_NULL)
    }

    /// `dictmultiobject.py setitem_str` override — wraps the
    /// key then dispatches to `setitem`.  UnicodeDictStrategy keeps
    /// str keys on the fast path; no promotion.
    unsafe fn setitem_str(&self, w_dict: PyObjectRef, key: *mut Utf8Str, w_value: PyObjectRef) {
        self.setitem_str_hashed(w_dict, key, 0, w_value);
    }

    unsafe fn setitem_str_hashed(
        &self,
        w_dict: PyObjectRef,
        key: *mut Utf8Str,
        hash: i64,
        w_value: PyObjectRef,
    ) {
        crate::dictmultiobject::w_dict_setitem_str_unicode_strategy_hashed(
            w_dict, key, hash, w_value,
        )
    }

    /// `dictmultiobject.py UnicodeDictStrategy.getitem_str`.
    /// `StdObjSpace.finditem_str` / `W_DictMultiObject.getitem_str` dispatch
    /// here. The hashed override probes with [`TypeDictLookupKey`]: storage
    /// holds exact-str keys (`is_correct_type` / `switch_to_object_strategy`
    /// on a non-str key) and `unicode_eq` is `W_UnicodeObject.eq_w`, never
    /// `space.eq_w`.
    unsafe fn getitem_str(&self, w_dict: PyObjectRef, key: *mut Utf8Str) -> PyObjectRef {
        self.getitem_str_hashed(w_dict, key, 0)
    }

    unsafe fn getitem_str_hashed(
        &self,
        w_dict: PyObjectRef,
        key: *mut Utf8Str,
        hash: i64,
    ) -> PyObjectRef {
        crate::dictmultiobject::w_dict_getitem_str_unicode_strategy_hashed(w_dict, key, hash)
            .unwrap_or(PY_NULL)
    }

    /// `dictmultiobject.py AbstractTypedStrategy.setitem`.
    unsafe fn setitem(
        &self,
        mut w_dict: PyObjectRef,
        mut w_key: PyObjectRef,
        mut w_value: PyObjectRef,
    ) {
        if crate::is_exact_type(w_key, &crate::STR_TYPE) {
            crate::dictmultiobject::w_dict_store_unicode_strategy(w_dict, w_key, w_value);
            return;
        }
        if !crate::with_roots!(w_dict, w_key, w_value => self.switch_to_object_strategy(w_dict)) {
            return;
        }
        crate::dictmultiobject::w_dict_store(w_dict, w_key, w_value);
    }

    /// `dictmultiobject.py AbstractTypedStrategy.delitem`.
    unsafe fn delitem(&self, mut w_dict: PyObjectRef, mut w_key: PyObjectRef) -> bool {
        if crate::is_exact_type(w_key, &crate::STR_TYPE) {
            return crate::dictmultiobject::w_dict_delitem_unicode_strategy(w_dict, w_key);
        }
        if !crate::with_roots!(w_dict, w_key => self.switch_to_object_strategy(w_dict)) {
            return false;
        }
        crate::dictmultiobject::w_dict_delitem(w_dict, w_key)
    }

    unsafe fn length(&self, w_dict: PyObjectRef) -> usize {
        crate::dictmultiobject::w_dict_length_unicode_strategy(w_dict)
    }

    unsafe fn length_of(&self, dstorage: GCREF) -> usize {
        (*(dstorage as *const crate::dictmultiobject::UnicodeDictStorage)).num_live_items
    }

    unsafe fn w_keys(&self, w_dict: PyObjectRef) -> Vec<PyObjectRef> {
        crate::dictmultiobject::w_dict_keys_unicode_strategy(w_dict)
    }

    unsafe fn values(&self, w_dict: PyObjectRef) -> Vec<PyObjectRef> {
        let items = crate::dictmultiobject::w_dict_items_unicode_strategy(w_dict);
        let mut values = Vec::with_capacity(items.len());
        for (_, v) in items {
            values.push(v);
        }
        values
    }

    unsafe fn items(&self, w_dict: PyObjectRef) -> Vec<(PyObjectRef, PyObjectRef)> {
        crate::dictmultiobject::w_dict_items_unicode_strategy(w_dict)
    }

    unsafe fn nth_key(&self, w_dict: PyObjectRef, index: usize) -> PyObjectRef {
        match crate::dictmultiobject::w_dict_unicode_storage(w_dict).get_slot(index) {
            Some((k, _)) => k.0,
            None => PY_NULL,
        }
    }

    unsafe fn nth_value(&self, w_dict: PyObjectRef, index: usize) -> PyObjectRef {
        match crate::dictmultiobject::w_dict_unicode_storage(w_dict).get_slot(index) {
            Some((_, &v)) => v,
            None => PY_NULL,
        }
    }

    unsafe fn next_slot(&self, w_dict: PyObjectRef, from: usize) -> isize {
        crate::rordereddict::ll_dictnext(
            crate::dictmultiobject::w_dict_unicode_storage(w_dict),
            from,
        )
    }

    unsafe fn prev_slot(&self, w_dict: PyObjectRef, before: usize) -> isize {
        crate::rordereddict::ll_dictprev(
            crate::dictmultiobject::w_dict_unicode_storage(w_dict),
            before,
        )
    }

    /// `dictmultiobject.py AbstractTypedStrategy.popitem`.
    unsafe fn popitem(&self, w_dict: PyObjectRef) -> Option<(PyObjectRef, PyObjectRef)> {
        let dict = &mut *(w_dict as *mut W_DictObject);
        let entries = &mut *(dict.dstorage as *mut UnicodeDictStorage);
        let (key, value) = entries.pop()?;
        Some((key.0, value))
    }

    unsafe fn clear(&self, w_dict: PyObjectRef) {
        crate::dictmultiobject::w_dict_clear_unicode_strategy(w_dict);
    }

    /// `UnicodeDictStrategy.view_as_kwargs` —
    /// [`w_dict_view_as_kwargs_unicode_strategy`].
    unsafe fn view_as_kwargs(
        &self,
        w_dict: PyObjectRef,
    ) -> (*mut crate::FixedObjectArray, *mut crate::FixedObjectArray) {
        w_dict_view_as_kwargs_unicode_strategy(w_dict)
    }

    /// `UnicodeDictStrategy` storage is `r_dict(unicode_eq, unicode_hash)`:
    /// the key is the `W_UnicodeObject` and the value a `W_Root`, both GC
    /// refs. The digest lives in `Entry.f_hash` and is content-derived, so
    /// rewriting the key word after a move keeps the bucket.
    unsafe fn walk_gc_refs(&self, w_dict: PyObjectRef, visitor: &mut dyn FnMut(*mut PyObjectRef)) {
        let entries = crate::dictmultiobject::w_dict_unicode_storage_mut(w_dict);
        visitor(entries.entries_slot() as *mut PyObjectRef);
        for (key, value) in entries.iter_mut_for_trace() {
            let key_ptr = key as *const crate::dictmultiobject::UnicodeKey
                as *mut crate::dictmultiobject::UnicodeKey;
            visitor(std::ptr::addr_of_mut!((*key_ptr).0));
            visitor(value as *mut PyObjectRef);
        }
        entries.visit_indexes(&mut |slot| visitor(slot as *mut PyObjectRef));
    }

    /// `dictmultiobject.py AbstractTypedStrategy.copy` — clone the
    /// `RDict<UnicodeKey, PyObjectRef>` backing and wrap with the same
    /// UnicodeDictStrategy. The copy shares the key objects.
    unsafe fn copy(&self, w_dict: PyObjectRef) -> PyObjectRef {
        let dict = &*(w_dict as *const crate::dictmultiobject::W_DictObject);
        let storage = &mut *(dict.dstorage as *mut crate::dictmultiobject::UnicodeDictStorage);
        let new_storage =
            storage.clone_to_young_box(crate::dictmultiobject::unicode_dict_storage_gc_type_id());
        if crate::gc_hook::gc_alloc_failed_pending() && new_storage.is_null() {
            return crate::PY_NULL;
        }
        crate::dictmultiobject::w_dict_new_with(unicode_dict_strategy_ref(), new_storage as GCREF)
    }
}

/// `dictmultiobject.py-... IntDictStrategy`.
///
/// ```python
/// class IntDictStrategy(AbstractTypedStrategy, DictStrategy):
///     erase, unerase = rerased.new_erasing_pair("int")
///
///     def wrap(self, unwrapped):
///         return self.space.newint(unwrapped)
///     def unwrap(self, wrapped):
///         from pypy.objspace.std.listobject import plain_int_w
///         return plain_int_w(self.space, wrapped)
///     def is_correct_type(self, w_obj):
///         space = self.space
///         return space.type(w_obj).is_plain_int1()
/// ```
///
/// Int-keyed dict storage.  `is_correct_type` accepts plain
/// `W_IntObject` (not bool, which has its own correctness check at
/// the `listobject.is_plain_int1` predicate per
/// `pypy/objspace/std/listobject.py`).  Native
/// `Vec<(i64, PyObjectRef)>` backing (Slice D3) per
/// `dictmultiobject.py`; `wrap = newint`, `unwrap =
/// plain_int_w`.
#[repr(C)]
pub struct IntDictStrategy {
    pub base: DictStrategy,
}
crate::dict_strategy_class!(int_dict_class, IntDictStrategy);
crate::define_prebuilt_dict_strategy!(
    INT_DICT_STRATEGY_REF,
    int_dict_strategy_ref,
    IntDictStrategy,
    int_dict_class
);

impl IntDictStrategy {
    /// `dictmultiobject.py IntDictStrategy.is_correct_type`
    /// — `space.type(w_obj).is_plain_int1()`.  Plain int (not bool)
    /// per `listobject.py:is_plain_int1`.
    #[inline]
    fn is_correct_type(w_key: PyObjectRef) -> bool {
        unsafe { crate::listobject::is_plain_int1(w_key) }
    }

    /// `dictmultiobject.py IntDictStrategy._never_equal_to`.
    #[inline]
    unsafe fn never_equal_to(w_key: PyObjectRef) -> bool {
        _never_equal_to_int(w_key)
    }
}

#[majit_macros::icf_distinct_methods]
impl DictStrategyMethods for IntDictStrategy {
    fn strategy_kind(&self) -> StrategyKind {
        StrategyKind::Int
    }

    /// `dictmultiobject.py AbstractTypedStrategy.switch_to_object_strategy`:
    /// wraps each i64 key via `wrap = newint`, produces a
    /// fresh `IndexMap<ObjectKey, PyObjectRef>` and drops the old typed
    /// `IndexMap<i64, PyObjectRef>` box.
    unsafe fn switch_to_object_strategy(&self, w_dict: PyObjectRef) -> bool {
        crate::dictmultiobject::w_dict_switch_int_to_object_strategy(w_dict)
    }

    /// `dictmultiobject.py IntDictStrategy.get_empty_storage`
    /// — `erase({})` (typed `Dict[int, W_Root]` in RPython).  Pyre
    /// stores the typed map as `IndexMap<i64, PyObjectRef>`: a hash
    /// bucket for O(1) lookup that also preserves insertion order
    /// (CPython 3.7+ / PyPy3 dict semantics).  GC-managed box
    /// (`setfield_gc` on reassign).
    fn get_empty_storage(&self) -> GCREF {
        // `dictmultiobject.py IntDictStrategy.get_empty_storage`: erased `{}`
        // is a nursery `dicttable`. `rordereddict.py ll_newdict` /
        // `jtransform.py rewrite_op_malloc`.
        crate::lltype::malloc_young_nonmoving_storage!(
            crate::dictmultiobject::int_dict_storage_gc_type_id(),
            crate::dictmultiobject::INT_DICT_STORAGE_SIZE,
            crate::dictmultiobject::INT_DICT_STORAGE_ALIGN,
            crate::dictmultiobject::IntDictStorage,
            d => crate::rordereddict::rdict_ll_newdict_fields!(d),
        ) as GCREF
    }

    /// `dictmultiobject.py AbstractTypedStrategy.getitem`.
    unsafe fn getitem(&self, mut w_dict: PyObjectRef, mut w_key: PyObjectRef) -> PyObjectRef {
        if Self::is_correct_type(w_key) {
            return crate::dictmultiobject::w_dict_lookup_int_strategy(w_dict, w_key)
                .unwrap_or(PY_NULL);
        }
        if Self::never_equal_to(w_key) {
            return PY_NULL;
        }
        if !crate::with_roots!(w_dict, w_key => self.switch_to_object_strategy(w_dict)) {
            return PY_NULL;
        }
        crate::dictmultiobject::w_dict_lookup(w_dict, w_key).unwrap_or(PY_NULL)
    }

    /// `dictmultiobject.py AbstractTypedStrategy.setitem`.
    unsafe fn setitem(
        &self,
        mut w_dict: PyObjectRef,
        mut w_key: PyObjectRef,
        mut w_value: PyObjectRef,
    ) {
        if Self::is_correct_type(w_key) {
            crate::dictmultiobject::w_dict_store_int_strategy(w_dict, w_key, w_value);
            return;
        }
        if !crate::with_roots!(w_dict, w_key, w_value => self.switch_to_object_strategy(w_dict)) {
            return;
        }
        crate::dictmultiobject::w_dict_store(w_dict, w_key, w_value);
    }

    /// `dictmultiobject.py setitem_str` — int strategy
    /// promotes on str setitem_str.
    unsafe fn setitem_str(
        &self,
        mut w_dict: PyObjectRef,
        key: *mut Utf8Str,
        mut w_value: PyObjectRef,
    ) {
        let mut w_key = key as PyObjectRef;
        let switched = crate::with_roots!(w_dict, w_key, w_value => {
            self.switch_to_object_strategy(w_dict)
        });
        if !switched {
            return;
        }
        w_dict_setitem_str_storage_hashed(w_dict, w_key as *mut Utf8Str, 0, w_value);
    }

    /// `dictmultiobject.py AbstractTypedStrategy.delitem`.
    unsafe fn delitem(&self, mut w_dict: PyObjectRef, mut w_key: PyObjectRef) -> bool {
        if Self::is_correct_type(w_key) {
            return crate::dictmultiobject::w_dict_delitem_int_strategy(w_dict, w_key);
        }
        if !crate::with_roots!(w_dict, w_key => self.switch_to_object_strategy(w_dict)) {
            return false;
        }
        crate::dictmultiobject::w_dict_delitem(w_dict, w_key)
    }

    unsafe fn length(&self, w_dict: PyObjectRef) -> usize {
        crate::dictmultiobject::w_dict_length_int_strategy(w_dict)
    }

    unsafe fn length_of(&self, dstorage: GCREF) -> usize {
        (*(dstorage as *const crate::dictmultiobject::IntDictStorage)).num_live_items
    }

    unsafe fn w_keys(&self, w_dict: PyObjectRef) -> Vec<PyObjectRef> {
        let items = crate::dictmultiobject::w_dict_items_int_strategy(w_dict);
        let mut keys = Vec::with_capacity(items.len());
        for (k, _) in items {
            keys.push(k);
        }
        keys
    }

    unsafe fn values(&self, w_dict: PyObjectRef) -> Vec<PyObjectRef> {
        let items = crate::dictmultiobject::w_dict_items_int_strategy(w_dict);
        let mut values = Vec::with_capacity(items.len());
        for (_, v) in items {
            values.push(v);
        }
        values
    }

    unsafe fn items(&self, w_dict: PyObjectRef) -> Vec<(PyObjectRef, PyObjectRef)> {
        crate::dictmultiobject::w_dict_items_int_strategy(w_dict)
    }

    unsafe fn nth_key(&self, w_dict: PyObjectRef, index: usize) -> PyObjectRef {
        let _roots = crate::gc_roots::push_roots();
        let dict_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(w_dict);
        match crate::dictmultiobject::w_dict_int_storage(crate::gc_roots::shadow_stack_get(
            dict_slot,
        ))
        .get_slot(index)
        {
            Some((&k, _)) => crate::w_int_new(k),
            None => PY_NULL,
        }
    }

    unsafe fn next_slot(&self, w_dict: PyObjectRef, from: usize) -> isize {
        crate::rordereddict::ll_dictnext(crate::dictmultiobject::w_dict_int_storage(w_dict), from)
    }

    unsafe fn prev_slot(&self, w_dict: PyObjectRef, before: usize) -> isize {
        crate::rordereddict::ll_dictprev(crate::dictmultiobject::w_dict_int_storage(w_dict), before)
    }

    /// `dictmultiobject.py AbstractTypedStrategy.popitem`.
    unsafe fn popitem(&self, w_dict: PyObjectRef) -> Option<(PyObjectRef, PyObjectRef)> {
        let (key, value) = {
            let dict = &mut *(w_dict as *mut W_DictObject);
            let entries = &mut *(dict.dstorage as *mut IntDictStorage);
            let (key, value) = entries.pop()?;
            (key, value)
        };

        let _roots = crate::gc_roots::push_roots();
        let value_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(value);
        let w_key = crate::w_int_new(key);
        let value = crate::gc_roots::shadow_stack_get(value_slot);
        Some((w_key, value))
    }

    unsafe fn nth_value(&self, w_dict: PyObjectRef, index: usize) -> PyObjectRef {
        lock_dict_refs!(_dict_guard, w_dict);
        match crate::dictmultiobject::w_dict_int_storage(w_dict).get_slot(index) {
            Some((_, &value)) => value,
            None => PY_NULL,
        }
    }

    unsafe fn clear(&self, w_dict: PyObjectRef) {
        crate::dictmultiobject::w_dict_clear_int_strategy(w_dict);
    }

    /// `dictmultiobject.py IntDictStrategy.listview_int` —
    /// `self.unerase(w_dict.dstorage).keys()`.  Returns the native
    /// `Vec<i64>` of keys directly from the typed storage.
    #[expect(
        clippy::not_unsafe_ptr_arg_deref,
        reason = "PyObjectRef is a GC-managed VM handle whose validity is established at the interpreter boundary; this item is the safe object-space facade"
    )]
    fn listview_int(&self, w_dict: PyObjectRef) -> Option<Vec<i64>> {
        let entries = unsafe { crate::dictmultiobject::w_dict_int_storage(w_dict) };
        Some(entries.keys().copied().collect())
    }

    /// PyPy traces `Dict[int, W_Root]` only over the value side at
    /// translation time (`rerased.new_erasing_pair("integer")` +
    /// auto-generated GC walker); pyre's runtime dispatch mirrors
    /// that by skipping the i64 key half.
    unsafe fn walk_gc_refs(&self, w_dict: PyObjectRef, visitor: &mut dyn FnMut(*mut PyObjectRef)) {
        let entries = crate::dictmultiobject::w_dict_int_storage_mut(w_dict);
        visitor(entries.entries_slot() as *mut PyObjectRef);
        for value in entries.values_mut_for_trace() {
            visitor(value as *mut PyObjectRef);
        }
        entries.visit_indexes(&mut |slot| visitor(slot as *mut PyObjectRef));
    }

    /// `dictmultiobject.py AbstractTypedStrategy.copy` — clone
    /// the typed `IndexMap<i64, PyObjectRef>` backing and wrap with
    /// the same IntDictStrategy.
    unsafe fn copy(&self, w_dict: PyObjectRef) -> PyObjectRef {
        let dict = &*(w_dict as *const crate::dictmultiobject::W_DictObject);
        let storage = &mut *(dict.dstorage as *mut crate::dictmultiobject::IntDictStorage);
        let new_storage =
            storage.clone_to_young_box(crate::dictmultiobject::int_dict_storage_gc_type_id());
        if crate::gc_hook::gc_alloc_failed_pending() && new_storage.is_null() {
            return crate::PY_NULL;
        }
        crate::dictmultiobject::w_dict_new_with(int_dict_strategy_ref(), new_storage as GCREF)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intobject::{w_int_get_value, w_int_new};
    use crate::w_str_new;

    #[test]
    fn dict_lock_takes_stripe_after_thread_publication() {
        crate::gil_ready::publish_gil_disabled_for_test();
        let obj = w_dict_new();
        unsafe {
            let guard = w_dict_lock(obj);
            assert_ne!(guard.word(), 0);
            drop(guard);
        }
    }

    #[test]
    fn dict_len_without_lock_reads_typed_object_empty_and_module() {
        crate::gil_ready::publish_gil_disabled_for_test();
        let _hooks = install_test_hash_hook();
        unsafe {
            let empty = w_dict_new();
            assert_eq!(w_dict_len(empty), 0);

            let int_d = w_dict_new();
            w_dict_setitem(int_d, 1, w_int_new(1));
            w_dict_setitem(int_d, 2, w_int_new(2));
            w_dict_setitem(int_d, 3, w_int_new(3));
            assert_eq!(w_dict_len(int_d), 3);
            w_dict_setitem_str(int_d, "x", w_int_new(4));
            assert_eq!(w_dict_len(int_d), 4);
            w_dict_clear(int_d);
            assert_eq!(w_dict_len(int_d), 0);

            let bytes_d = w_dict_new();
            w_dict_store(bytes_d, crate::w_bytes_from_bytes(b"a"), w_int_new(1));
            w_dict_store(bytes_d, crate::w_bytes_from_bytes(b"b"), w_int_new(2));
            w_dict_store(bytes_d, crate::w_bytes_from_bytes(b"c"), w_int_new(3));
            assert_eq!(w_dict_len(bytes_d), 3);
            w_dict_setitem(bytes_d, 0, w_int_new(4));
            assert_eq!(w_dict_len(bytes_d), 4);
            w_dict_clear(bytes_d);
            assert_eq!(w_dict_len(bytes_d), 0);

            let str_d = w_dict_new();
            w_dict_setitem_str(str_d, "a", w_int_new(1));
            w_dict_setitem_str(str_d, "b", w_int_new(2));
            w_dict_setitem_str(str_d, "c", w_int_new(3));
            assert_eq!(w_dict_len(str_d), 3);
            w_dict_setitem(str_d, 0, w_int_new(4));
            assert_eq!(w_dict_len(str_d), 4);
            w_dict_clear(str_d);
            assert_eq!(w_dict_len(str_d), 0);

            let obj_d = w_dict_new();
            w_dict_store(obj_d, crate::w_tuple_new(vec![w_int_new(1)]), w_int_new(1));
            w_dict_store(obj_d, crate::w_tuple_new(vec![w_int_new(2)]), w_int_new(2));
            w_dict_store(obj_d, crate::w_tuple_new(vec![w_int_new(3)]), w_int_new(3));
            assert_eq!(w_dict_len(obj_d), 3);
            w_dict_store(obj_d, crate::w_tuple_new(vec![w_int_new(4)]), w_int_new(4));
            assert_eq!(w_dict_len(obj_d), 4);
            w_dict_clear(obj_d);
            assert_eq!(w_dict_len(obj_d), 0);

            let module = w_module_dict_new();
            w_dict_setitem_str(module, "a", w_int_new(1));
            w_dict_setitem_str(module, "b", w_int_new(2));
            assert_eq!(w_module_dict_length(module), 2);
        }
    }

    #[test]
    fn type_namespace_copy_on_write_insert_and_delete() {
        crate::gil_ready::publish_gil_disabled_for_test();
        let _hooks = install_test_hash_hook();
        unsafe {
            let dict = w_dict_new();
            w_dict_setitem_str(dict, "a", w_int_new(1));
            w_dict_setitem_str(dict, "b", w_int_new(2));
            let old = (*(dict as *const W_DictObject)).dstorage;
            assert_eq!((*(old as *const UnicodeDictStorage)).num_live_items, 2);
            w_type_dict_setitem_wtf8(dict, rustpython_wtf8::Wtf8::new("c"), w_int_new(3));
            let after_insert = (*(dict as *const W_DictObject)).dstorage;
            assert_ne!(after_insert, old);
            assert_eq!((*(old as *const UnicodeDictStorage)).num_live_items, 2);
            assert_eq!(w_dict_len(dict), 3);

            w_type_dict_setitem_wtf8(dict, rustpython_wtf8::Wtf8::new("a"), w_int_new(9));
            assert_eq!((*(dict as *const W_DictObject)).dstorage, after_insert);
            assert_eq!(
                w_type_dict_getitem_bytes(dict, b"a").map(|v| w_int_get_value(v)),
                Some(9)
            );

            let before_del = (*(dict as *const W_DictObject)).dstorage;
            assert!(w_type_dict_delitem_wtf8(
                dict,
                rustpython_wtf8::Wtf8::new("b")
            ));
            assert_ne!((*(dict as *const W_DictObject)).dstorage, before_del);
            let after_del = (*(dict as *const W_DictObject)).dstorage;
            assert!(!w_type_dict_delitem_wtf8(
                dict,
                rustpython_wtf8::Wtf8::new("missing")
            ));
            assert_eq!((*(dict as *const W_DictObject)).dstorage, after_del);
        }
    }

    #[test]
    fn object_dict_table_takes_the_cached_python_hash_directly() {
        let mut hasher = ObjectKeyHasher::default();
        std::hash::Hasher::write_i64(&mut hasher, 0x1234_5678);
        assert_eq!(std::hash::Hasher::finish(&hasher), 0x1234_5678);
    }

    #[test]
    fn object_key_hasher_write_packs_at_most_eight_bytes() {
        let mut short = ObjectKeyHasher::default();
        std::hash::Hasher::write(&mut short, &[0x11, 0x22, 0x33]);
        assert_eq!(
            std::hash::Hasher::finish(&short),
            0x11 | (0x22 << 8) | (0x33 << 16)
        );

        let mut long = ObjectKeyHasher::default();
        std::hash::Hasher::write(
            &mut long,
            &[0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09],
        );
        assert_eq!(
            std::hash::Hasher::finish(&long),
            0x01 | (0x02 << 8)
                | (0x03 << 16)
                | (0x04 << 24)
                | (0x05 << 32)
                | (0x06 << 40)
                | (0x07 << 48)
                | (0x08 << 56)
        );
    }

    /// Install the single hash path on this test thread.  pyre-object
    /// cannot reach `pyre-interpreter`'s `space.hash_w`, so its own dict
    /// tests register the deterministic builtin structural hash; the
    /// test-guard slots are owner-thread-only and libtest spawns a
    /// fresh thread per `#[test]`, so each dict-building test installs it.
    fn install_test_hash_hook() -> crate::dict_callbacks::ObjectCallbacksTestGuard {
        crate::interp_exceptions::install_test_rpyexc();
        crate::dict_callbacks::object_callbacks_test_slots(
            crate::dict_callbacks::ObjectCallbackTestSlots {
                hash_w: Some(builtin_structural_hash),
                hash_str: Some(builtin_structural_str_hash),
                ..Default::default()
            },
        )
    }

    fn view_as_kwargs_word_entry(path_suffix: &str) -> unsafe extern "C" fn(i64, i64) -> i64 {
        let mut addr = None;
        crate::lltype::for_each_fnptr_field_function(|path, function| {
            if path.ends_with(path_suffix) && !path.ends_with("$native") {
                addr = Some(function.addr);
            }
        });
        let addr = addr.unwrap_or_else(|| panic!("{path_suffix}"));
        unsafe { std::mem::transmute(addr) }
    }

    fn view_as_kwargs_tuple_items(
        tuple: i64,
    ) -> (*mut crate::FixedObjectArray, *mut crate::FixedObjectArray) {
        use majit_ir::descr::FieldDescr;
        assert_ne!(tuple, 0, "a null first item is still a two-item tuple");
        let cache_key =
            majit_ir::descr::positional_shape_id(crate::lltype::VIEW_AS_KWARGS_TUPLE_OWNER)
                .expect("shaped Tuple owner")
                .as_u64();
        let word = std::mem::size_of::<*mut crate::FixedObjectArray>();
        let mut cache = majit_ir::descr::gc_cache().lock();
        let mut field = |name: &str, offset: usize| {
            cache.get_field_descr(
                majit_ir::descr::LLType::Struct(cache_key),
                name,
                Some(name),
                offset,
                word,
                majit_ir::value::Type::Ref,
                true,
                false,
                majit_ir::descr::ArrayFlag::Pointer,
                u32::MAX,
                false,
                None,
                false,
                false,
            )
        };
        let off0 = field("__pos_0", 0).offset();
        let off1 = field("__pos_1", word).offset();
        drop(cache);
        let base = tuple as usize as *mut u8;
        unsafe {
            (
                base.add(off0).cast::<*mut crate::FixedObjectArray>().read(),
                base.add(off1).cast::<*mut crate::FixedObjectArray>().read(),
            )
        }
    }

    fn call_view_as_kwargs_word(path_suffix: &str, dict: PyObjectRef) -> i64 {
        let word = view_as_kwargs_word_entry(path_suffix);
        let strategy = unsafe { w_dict_get_strategy(dict) };
        unsafe { word(strategy as *const _ as usize as i64, dict as usize as i64) }
    }

    /// Word-ABI `view_as_kwargs` returns one TupleRepr GCREF whose `__pos_0` /
    /// `__pos_1` fields are the names and values arrays. Allocation runs under
    /// a collecting hook; `pin_roots` holds both arrays (`gct_fv_gc_malloc`).
    #[test]
    fn view_as_kwargs_word_entry_returns_one_gc_tuple() {
        let _hook_lock = crate::gc_hook::hook_test_guard();
        let _hooks = install_test_hash_hook();
        let (ka, kb, va, vb, unicode, kd, vd, kwargs, empty, ints) = unsafe {
            let ka = crate::w_str_new("a");
            let kb = crate::w_str_new("b");
            let va = crate::w_int_new(1);
            let vb = crate::w_int_new(2);
            let unicode = w_dict_new();
            w_dict_store(unicode, ka, va);
            w_dict_store(unicode, kb, vb);
            let kd = crate::w_str_new("a");
            let vd = crate::w_int_new(1);
            let kwargs = w_dict_new_kwargs();
            w_dict_store(kwargs, kd, vd);
            let empty = w_dict_new();
            let ints = w_dict_new();
            w_dict_store(ints, crate::w_int_new(1), crate::w_int_new(2));
            (ka, kb, va, vb, unicode, kd, vd, kwargs, empty, ints)
        };

        struct ClearCollecting;
        impl Drop for ClearCollecting {
            fn drop(&mut self) {
                crate::gc_hook::clear_gc_alloc_collecting_hook();
            }
        }
        let _clear = ClearCollecting;
        fn collecting_alloc(_type_id: u32, payload_size: usize) -> crate::gc_hook::GCREF {
            let n = crate::gc_roots::shadow_stack_len();
            if n >= 2 {
                let _ = crate::gc_roots::shadow_stack_get(n - 2);
                let _ = crate::gc_roots::shadow_stack_get(n - 1);
            }
            let layout = std::alloc::Layout::from_size_align(
                payload_size.max(1),
                std::mem::align_of::<usize>(),
            )
            .expect("layout");
            unsafe { std::alloc::alloc_zeroed(layout) as crate::gc_hook::GCREF }
        }
        crate::gc_hook::register_gc_alloc_collecting_hook(collecting_alloc);

        unsafe {
            let tuple = call_view_as_kwargs_word("::unicode_dict_class::view_as_kwargs", unicode);
            let (names, values) = view_as_kwargs_tuple_items(tuple);
            assert_eq!((*names).len(), 2);
            assert_eq!((*values).len(), 2);
            assert_eq!((*names).as_slice(), &[ka, kb]);
            assert_eq!((*values).as_slice(), &[va, vb]);
            let trampoline = __majit_call_target_w_dict_view_as_kwargs_unicode_strategy_trampoline(
                unicode as usize as i64,
            );
            let (t_names, t_values) = view_as_kwargs_tuple_items(trampoline);
            assert_eq!((*t_names).as_slice(), (*names).as_slice());
            assert_eq!((*t_values).as_slice(), (*values).as_slice());

            let tuple = call_view_as_kwargs_word("::kwargs_dict_class::view_as_kwargs", kwargs);
            let (names, values) = view_as_kwargs_tuple_items(tuple);
            assert_eq!((*names).len(), 1);
            assert_eq!((*values).len(), 1);
            assert_eq!((*names).as_slice()[0], kd);
            assert_eq!((*values).as_slice()[0], vd);

            let tuple = call_view_as_kwargs_word("::empty_dict_class::view_as_kwargs", empty);
            let (names, values) = view_as_kwargs_tuple_items(tuple);
            assert!(!names.is_null());
            assert!(!values.is_null());
            assert_eq!((*names).len(), 0);
            assert_eq!((*values).len(), 0);

            let tuple = call_view_as_kwargs_word("::int_dict_class::view_as_kwargs", ints);
            let (names, values) = view_as_kwargs_tuple_items(tuple);
            assert!(names.is_null());
            assert!(values.is_null());
        }
    }

    /// `typeobject.py _getdictvalue_no_unwrapping` / `dict_w.get(attr)`:
    /// empty miss, then an exact-str hit after `setitem_str`.
    #[test]
    fn type_dict_getitem_bytes_reads_exact_str_keys() {
        let _hooks = install_test_hash_hook();
        unsafe {
            let dict = w_dict_new();
            assert!(w_type_dict_getitem_bytes(dict, b"__eq__").is_none());
            w_dict_setitem_str(dict, "__eq__", w_int_new(7));
            let hit = w_type_dict_getitem_bytes(dict, b"__eq__").expect("stored name");
            assert_eq!(w_int_get_value(hit), 7);
            assert!(w_type_dict_getitem_bytes(dict, b"__ne__").is_none());
        }
    }

    /// `type(name, bases, ns)` keeps the namespace's key objects, so a
    /// str-subclass instance with content `"x"` is still found by the
    /// type-dict WTF-8 probe.
    #[test]
    fn type_dict_getitem_bytes_reads_str_subclass_keys() {
        let _hooks = install_test_hash_hook();
        unsafe {
            let w_class = crate::w_type_new("S", crate::PY_NULL, std::ptr::null_mut());
            let key = crate::w_str_subclass_from_wtf8(rustpython_wtf8::Wtf8Buf::from("x"), w_class);
            let dict = w_dict_new();
            w_dict_store(dict, key, w_int_new(42));
            let hit = w_type_dict_getitem_bytes(dict, b"x").expect("str-subclass key");
            assert_eq!(w_int_get_value(hit), 42);
        }
    }

    #[test]
    fn empty_dict_walk_gc_refs_skips_null_dstorage() {
        unsafe {
            let dict = w_dict_new();
            assert_eq!(w_dict_strategy_name(dict), "EmptyDictStrategy");
            assert!((*(dict as *const W_DictObject)).dstorage.is_null());
            w_dict_walk_gc_refs(dict, &mut |_| {
                panic!("EmptyDictStrategy has no storage slots")
            });

            let kwargs = w_dict_new_kwargs();
            assert_eq!(w_dict_strategy_name(kwargs), "EmptyKwargsDictStrategy");
            assert!((*(kwargs as *const W_DictObject)).dstorage.is_null());
            w_dict_walk_gc_refs(kwargs, &mut |_| {
                panic!("EmptyKwargsDictStrategy has no storage slots")
            });
        }
    }

    #[test]
    fn strategy_class_name_tracks_regular_and_module_transitions() {
        let _hooks = install_test_hash_hook();
        let dict = w_dict_new();
        let module = w_module_dict_new();
        unsafe {
            assert_eq!(w_dict_strategy_name(dict), "EmptyDictStrategy");
            w_dict_setitem(dict, 1, crate::w_none());
            assert_eq!(w_dict_strategy_name(dict), "IntDictStrategy");

            assert_eq!(w_dict_strategy_name(module), "ModuleDictStrategy");
            w_dict_setitem(module, 1, crate::w_none());
            assert_eq!(w_dict_strategy_name(module), "ObjectDictStrategy");
        }
    }

    #[test]
    fn getitem_str_slot_takes_one_word_str() {
        let _hooks = install_test_hash_hook();
        let d = w_dict_new_with(
            object_dict_strategy_ref(),
            crate::dictmultiobject::ObjectDictStrategy::cached().get_empty_storage(),
        );
        unsafe {
            w_dict_setitem_str(d, "abc", w_int_new(42));
            let strat: &DictStrategy = w_dict_get_strategy(d);
            let hit = strat.getitem_str(d, crate::unicodeobject::prebuilt_str_storage("abc"));
            assert_eq!(w_int_get_value(hit), 42);
            assert_eq!(
                strat.getitem_str(d, crate::unicodeobject::prebuilt_str_storage("zz")),
                crate::PY_NULL
            );

            let w_key = crate::w_str_new("abc");
            let hit = strat.getitem(d, w_key);
            assert_eq!(w_int_get_value(hit), 42);
            let w_miss = crate::w_str_new("zz");
            assert_eq!(strat.getitem(d, w_miss), crate::PY_NULL);
        }
    }

    #[test]
    fn str_probe_helpers_take_one_word_str() {
        let _hooks = install_test_hash_hook();
        let d = w_dict_new_with(
            object_dict_strategy_ref(),
            crate::dictmultiobject::ObjectDictStrategy::cached().get_empty_storage(),
        );
        unsafe {
            w_dict_setitem_str(d, "abc", w_int_new(42));
            let entries = w_dict_object_storage(d);
            let hit = dict_entries_get_str(
                entries,
                crate::unicodeobject::prebuilt_str_storage("abc"),
                0,
            );
            assert_eq!(w_int_get_value(hit.unwrap()), 42);
            assert!(
                dict_entries_get_str(entries, crate::unicodeobject::prebuilt_str_storage("zz"), 0)
                    .is_none()
            );

            _hooks.set_hash_str(None);
            let hit = dict_entries_get_str(
                entries,
                crate::unicodeobject::prebuilt_str_storage("abc"),
                0,
            );
            assert_eq!(w_int_get_value(hit.unwrap()), 42);
            assert!(
                dict_entries_get_str(entries, crate::unicodeobject::prebuilt_str_storage("zz"), 0)
                    .is_none()
            );
        }
    }

    #[test]
    fn test_w_dict_unicode_items_and_str_entries() {
        let _hooks = install_test_hash_hook();
        let dict = w_dict_new();
        unsafe {
            assert!(w_dict_is_empty_strategy(dict));

            w_dict_setitem_str(dict, "alpha", w_int_new(1));
            w_dict_setitem_str(dict, "beta", w_int_new(2));

            assert_eq!(
                w_dict_get_strategy(dict).strategy_kind(),
                StrategyKind::Unicode,
            );

            let items = w_dict_items(dict);
            assert_eq!(items.len(), 2);
            assert!(items.iter().any(|&(key, value)| {
                crate::w_str_get_wtf8(key) == "alpha" && w_int_get_value(value) == 1
            }));
            assert!(items.iter().any(|&(key, value)| {
                crate::w_str_get_wtf8(key) == "beta" && w_int_get_value(value) == 2
            }));

            let mut str_entries = w_dict_str_entries(dict);
            str_entries.sort_by(|a, b| a.0.cmp(&b.0));
            assert_eq!(str_entries.len(), 2);
            assert_eq!(str_entries[0].0, "alpha");
            assert_eq!(w_int_get_value(str_entries[0].1), 1);
            assert_eq!(str_entries[1].0, "beta");
            assert_eq!(w_int_get_value(str_entries[1].1), 2);
        }
    }

    #[test]
    fn test_w_dict_unicode_lookup_index_helpers() {
        let _hooks = install_test_hash_hook();
        let dict = w_dict_new();
        unsafe {
            w_dict_setitem_str(dict, "alpha", w_int_new(1));
            w_dict_setitem_str(dict, "beta", w_int_new(2));

            let alpha = w_str_new("alpha");
            let beta = w_str_new("beta");
            let gamma = w_str_new("gamma");
            assert_eq!(
                w_dict_unicode_lookup_index(dict, alpha, w_dict_unicode_key_hash(alpha), 0),
                0,
            );
            assert_eq!(
                w_dict_unicode_lookup_index(dict, beta, w_dict_unicode_key_hash(beta), 0),
                1,
            );
            assert_eq!(
                w_dict_unicode_lookup_index(dict, gamma, w_dict_unicode_key_hash(gamma), 0),
                -1,
            );

            // The value read answers for the key that produced the index, not
            // for whatever now sits at it.
            w_dict_setitem_str(dict, "gamma", w_int_new(3));
            let beta_hash = w_dict_unicode_key_hash(beta);
            let beta_value = w_dict_getitem_str(dict, "beta").unwrap();
            assert_eq!(w_dict_unicode_lookup_index(dict, beta, beta_hash, 0), 1);
            assert_eq!(
                w_dict_unicode_value_at_checked(dict, 1, beta, beta_hash),
                beta_value,
            );
            // Slot 0 is IN RANGE and holds a live entry, so a bounds check
            // passes and would answer alpha's value for beta's index — only the
            // key re-validation catches it.
            assert!(w_dict_unicode_value_at_checked(dict, 0, beta, beta_hash).is_null());

            // `_ll_dict_del_entry` tombstones the slot it empties rather than
            // renumbering the ones after it, so beta keeps the index it was
            // found under and slot 0 becomes a hole that answers for nobody.
            w_dict_delitem_str(dict, "alpha");
            assert_eq!(w_dict_unicode_lookup_index(dict, beta, beta_hash, 0), 1);
            assert_eq!(
                w_dict_unicode_value_at_checked(dict, 1, beta, beta_hash),
                beta_value,
            );
            assert!(w_dict_unicode_value_at_checked(dict, 0, beta, beta_hash).is_null());
        }
    }

    thread_local! {
        static GETITEM_STR_EQ_HOOK_CALLS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }

    unsafe fn counting_eq_never(_a: PyObjectRef, _b: PyObjectRef) -> bool {
        GETITEM_STR_EQ_HOOK_CALLS.with(|c| c.set(c.get() + 1));
        false
    }

    /// `UnicodeDictStrategy.getitem_str` compares exact-str keys by WTF-8
    /// bytes (`TypeDictLookupKey`); `eq_w` is never invoked.
    #[test]
    fn unicode_getitem_str_does_not_call_eq_w_hook() {
        let _hooks = install_test_hash_hook();
        unsafe {
            _hooks.set_eq_w(Some(counting_eq_never));
            let dict = w_dict_new();
            w_dict_setitem_str(dict, "d", w_int_new(200));
            assert_eq!(w_dict_strategy_name(dict), "UnicodeDictStrategy");
            GETITEM_STR_EQ_HOOK_CALLS.with(|c| c.set(0));
            let hit = w_dict_getitem_str(dict, "d").expect("stored name");
            assert_eq!(w_int_get_value(hit), 200);
            assert!(w_dict_getitem_str(dict, "missing").is_none());
            assert_eq!(GETITEM_STR_EQ_HOOK_CALLS.with(std::cell::Cell::get), 0);
            _hooks.set_eq_w(None);
        }
    }

    /// Exact-str `getitem` / `w_dict_lookup_checked` on a Unicode-strategy
    /// dict answers from typed storage and leaves the strategy Unicode.
    #[test]
    fn unicode_exact_str_lookup_stays_on_unicode_strategy() {
        let _hooks = install_test_hash_hook();
        unsafe {
            let dict = w_dict_new();
            w_dict_setitem_str(dict, "a", w_int_new(7));
            assert_eq!(w_dict_strategy_name(dict), "UnicodeDictStrategy");

            let strategy = w_dict_get_strategy(dict);
            let hit_key = w_str_new("a");
            let miss_key = w_str_new("missing");

            let via_getitem = strategy.getitem(dict, hit_key);
            assert_eq!(w_int_get_value(via_getitem), 7);
            assert_eq!(strategy.getitem(dict, miss_key), crate::PY_NULL);

            assert_eq!(
                w_int_get_value(w_dict_lookup_checked(dict, hit_key).unwrap().unwrap()),
                7,
            );
            assert!(matches!(w_dict_lookup_checked(dict, miss_key), Ok(None)));

            assert_eq!(w_dict_strategy_name(dict), "UnicodeDictStrategy");
        }
    }

    /// A lone-surrogate exact str stays on the unicode table and is found
    /// by identity and by a content-equal copy (`unicode_eq` is WTF-8).
    #[test]
    fn unicode_lone_surrogate_str_lookup_hits() {
        let _hooks = install_test_hash_hook();
        unsafe {
            let mut buf = rustpython_wtf8::Wtf8Buf::new();
            buf.push_str("nonencodable");
            buf.push(rustpython_wtf8::CodePoint::from_u32(0xDBFF).unwrap());
            let key = crate::unicodeobject::w_str_from_wtf8(buf);
            let dict = w_dict_new();
            w_dict_store(dict, key, w_int_new(1));
            assert_eq!(w_dict_strategy_name(dict), "UnicodeDictStrategy");
            assert_eq!(w_int_get_value(w_dict_lookup(dict, key).unwrap()), 1);

            let mut buf2 = rustpython_wtf8::Wtf8Buf::new();
            buf2.push_str("nonencodable");
            buf2.push(rustpython_wtf8::CodePoint::from_u32(0xDBFF).unwrap());
            let key2 = crate::unicodeobject::w_str_from_wtf8(buf2);
            assert_eq!(w_int_get_value(w_dict_lookup(dict, key2).unwrap()), 1);
            assert_eq!(w_dict_strategy_name(dict), "UnicodeDictStrategy");
        }
    }

    /// `w_dict_lookup_str_keyed` answers for `UnicodeDictStrategy` alone, from
    /// the typed storage, and hands back `default` on a miss.
    #[test]
    fn lookup_str_keyed_probes_the_unicode_storage() {
        let hooks = install_test_hash_hook();
        unsafe {
            hooks.set_eq_w(Some(counting_eq_never));
            let dict = w_dict_new();
            let surrogate = crate::w_str_from_wtf8_managed(rustpython_wtf8::Wtf8Buf::from(
                rustpython_wtf8::CodePoint::from(0xd800_u16),
            ));
            w_dict_setitem_str(dict, "d", w_int_new(200));
            w_dict_store(dict, surrogate, w_int_new(300));
            assert_eq!(w_dict_strategy_name(dict), "UnicodeDictStrategy");
            GETITEM_STR_EQ_HOOK_CALLS.with(|c| c.set(0));

            let default = w_int_new(1);
            let hit = w_dict_lookup_str_keyed(dict, w_str_new("d"), default).unwrap();
            assert_eq!(w_int_get_value(hit), 200);
            let equal_surrogate = crate::w_str_from_wtf8_managed(rustpython_wtf8::Wtf8Buf::from(
                rustpython_wtf8::CodePoint::from(0xd800_u16),
            ));
            let hit = w_dict_lookup_str_keyed(dict, equal_surrogate, default).unwrap();
            assert_eq!(w_int_get_value(hit), 300);

            let missing = w_str_new("missing");
            assert_eq!(
                w_dict_lookup_str_keyed(dict, missing, default),
                Some(default)
            );
            assert_eq!(
                w_dict_lookup_str_keyed(dict, missing, PY_NULL),
                Some(PY_NULL)
            );
            assert_eq!(GETITEM_STR_EQ_HOOK_CALLS.with(std::cell::Cell::get), 0);
            hooks.set_eq_w(None);

            // Every other strategy is refused.
            assert_eq!(
                w_dict_lookup_str_keyed(w_dict_new(), missing, default),
                None
            );
            w_dict_store(dict, w_int_new(7), w_int_new(2));
            assert_eq!(w_dict_strategy_name(dict), "ObjectDictStrategy");
            assert_eq!(w_dict_lookup_str_keyed(dict, missing, default), None);
        }
    }

    /// A non-str key on `UnicodeDictStrategy` switches to `ObjectDictStrategy`
    /// (`AbstractTypedStrategy.setitem`).
    #[test]
    fn unicode_non_str_key_switches_to_object_strategy() {
        let _hooks = install_test_hash_hook();
        unsafe {
            let dict = w_dict_new();
            w_dict_setitem_str(dict, "d", w_int_new(1));
            assert_eq!(w_dict_strategy_name(dict), "UnicodeDictStrategy");
            w_dict_store(dict, w_int_new(7), w_int_new(2));
            assert_eq!(w_dict_strategy_name(dict), "ObjectDictStrategy");
            assert_eq!(w_int_get_value(w_dict_getitem_str(dict, "d").unwrap()), 1);
        }
    }

    /// A `UnicodeDictStrategy` dict holding `(name, int)` pairs, with the key
    /// objects in insertion order.
    unsafe fn unicode_dict_of(names: &[&str]) -> (PyObjectRef, Vec<PyObjectRef>) {
        let dict = w_dict_new();
        let keys: Vec<PyObjectRef> = names.iter().map(|name| w_str_new(name)).collect();
        for (i, &key) in keys.iter().enumerate() {
            w_dict_store(dict, key, w_int_new(i as i64));
        }
        assert_eq!(
            w_dict_get_strategy(dict).strategy_kind(),
            StrategyKind::Unicode
        );
        (dict, keys)
    }

    unsafe fn int_items(dict: PyObjectRef) -> Vec<(PyObjectRef, i64)> {
        w_dict_items(dict)
            .into_iter()
            .map(|(key, value)| (key, w_int_get_value(value)))
            .collect()
    }

    unsafe fn assert_unicode_strategy(dict: PyObjectRef, operation: &str) {
        assert_eq!(
            w_dict_get_strategy(dict).strategy_kind(),
            StrategyKind::Unicode,
            "{operation} must keep UnicodeDictStrategy"
        );
    }

    /// The switch re-inserts each key under `object_key_for`'s digest, and a
    /// later probe of either table hashes a fresh string: both must agree.
    #[test]
    fn unicode_key_hash_equals_the_object_key_digest() {
        let table = object_dict_storage_new();
        let _hooks = install_test_hash_hook();
        for text in ["alpha", "\u{d55c}\u{ae00} caf\u{e9} \u{1f40d}", ""] {
            // Two objects, so neither digest is read from the other's memo.
            let (_, object_digest) = unsafe { object_key_for(&table, w_str_new(text)) };
            let unicode_digest = std::hash::BuildHasher::hash_one(
                &UnicodeKeyHash::default(),
                &UnicodeKey(w_str_new(text)),
            );
            assert_eq!(unicode_digest, object_digest as u64, "{text:?}");
        }
    }

    /// `AbstractTypedStrategy.switch_to_object_strategy`: `d_new[wrap(key)] =
    /// value` in table order, and `UnicodeDictStrategy.wrap` is the identity.
    #[test]
    fn unicode_switch_keeps_order_values_and_key_objects() {
        let _hooks = install_test_hash_hook();
        unsafe {
            let (dict, keys) = unicode_dict_of(&["one", "\u{e9}t\u{e9}", "", "four"]);
            let w_int_key = w_int_new(7);
            w_dict_store(dict, w_int_key, w_int_new(4));
            assert_eq!(w_dict_strategy_name(dict), "ObjectDictStrategy");
            assert_eq!(
                int_items(dict),
                vec![
                    (keys[0], 0),
                    (keys[1], 1),
                    (keys[2], 2),
                    (keys[3], 3),
                    (w_int_key, 4)
                ]
            );
            // The object table finds every key through an equal, distinct str.
            for (i, name) in ["one", "\u{e9}t\u{e9}", "", "four"].iter().enumerate() {
                let hit = w_dict_lookup(dict, w_str_new(name)).expect("key survives the switch");
                assert_eq!(w_int_get_value(hit), i as i64, "{name:?}");
            }
        }
    }

    /// `_ll_dict_setitem_lookup_done`: an occupied slot takes the value alone,
    /// so the first key object stays. No store advances `keys_version`.
    #[test]
    fn unicode_overwrite_keeps_the_first_key_object_and_keys_version() {
        let _hooks = install_test_hash_hook();
        unsafe {
            let (dict, keys) = unicode_dict_of(&["a", "b"]);
            let before = w_dict_keys_version(dict);
            w_dict_store(dict, w_str_new("a"), w_int_new(10));
            w_dict_setitem_str(dict, "b", w_int_new(11));
            assert_eq!(int_items(dict), vec![(keys[0], 10), (keys[1], 11)]);
            assert_eq!(w_dict_keys_version(dict), before);

            w_dict_store(dict, w_str_new("c"), w_int_new(12));
            w_dict_setitem_str(dict, "d", w_int_new(13));
            assert_eq!(w_dict_keys_version(dict), before);
            assert_eq!(w_dict_len(dict), 4);
            assert_unicode_strategy(dict, "setitem");
        }
    }

    #[test]
    fn unicode_mutations_with_str_keys_stay_on_the_unicode_strategy() {
        let _hooks = install_test_hash_hook();
        unsafe {
            let (dict, keys) = unicode_dict_of(&["a", "b", "c", "d", "e"]);

            assert!(w_dict_delitem(dict, w_str_new("b")));
            assert!(!w_dict_delitem(dict, w_str_new("b")));
            assert!(w_dict_delitem_wtf8_no_proxy(
                dict,
                rustpython_wtf8::Wtf8::new("d")
            ));
            assert_unicode_strategy(dict, "delitem");
            assert_eq!(
                int_items(dict),
                vec![(keys[0], 0), (keys[2], 2), (keys[4], 4)]
            );

            let popped = w_dict_pop_checked(dict, w_str_new("a")).ok().flatten();
            assert_eq!(popped.map(|w| w_int_get_value(w)), Some(0));
            assert!(matches!(w_dict_pop_checked(dict, w_str_new("a")), Ok(None)));
            assert_unicode_strategy(dict, "pop");

            let hit = w_dict_setdefault_checked(dict, w_str_new("c"), w_int_new(99)).ok();
            assert_eq!(hit.map(|w| w_int_get_value(w)), Some(2));
            let miss = w_dict_setdefault_checked(dict, w_str_new("f"), w_int_new(5)).ok();
            assert_eq!(miss.map(|w| w_int_get_value(w)), Some(5));
            assert_eq!(w_dict_len(dict), 3);
            assert_unicode_strategy(dict, "setdefault");

            // Order is c, e, f. The last key moves to the front, then the
            // first to the back.
            assert!(matches!(
                w_dict_move_to_end_checked(dict, w_str_new("f"), false),
                Ok(true)
            ));
            let values = |dict| int_items(dict).iter().map(|e| e.1).collect::<Vec<_>>();
            assert_eq!(values(dict), vec![5, 2, 4]);
            assert!(matches!(
                w_dict_move_to_end_checked(dict, w_str_new("f"), true),
                Ok(true)
            ));
            assert_eq!(values(dict), vec![2, 4, 5]);
            assert!(matches!(
                w_dict_move_to_end_checked(dict, w_str_new("missing"), true),
                Ok(false)
            ));
            assert_unicode_strategy(dict, "move_to_end");

            let copy = w_dict_copy(dict);
            assert_unicode_strategy(copy, "copy");
            assert_eq!(int_items(copy), int_items(dict));
            w_dict_setitem_str(copy, "only_in_copy", w_int_new(6));
            assert!(w_dict_getitem_str(dict, "only_in_copy").is_none());

            let (w_key, w_value) = w_dict_popitem(dict).expect("three items are left");
            assert_eq!(crate::w_str_get_wtf8(w_key), "f");
            assert_eq!(w_int_get_value(w_value), 5);
            assert_eq!(values(dict), vec![2, 4]);
            assert_unicode_strategy(dict, "popitem");

            w_dict_clear(dict);
            assert_eq!(w_dict_len(dict), 0);
            assert_unicode_strategy(dict, "clear");
            w_dict_setitem_str(dict, "again", w_int_new(1));
            assert_eq!(w_dict_len(dict), 1);
            assert_eq!(w_dict_len(copy), 4);
        }
    }

    /// `AbstractTypedStrategy.getitem`: `_never_equal_to(type(w_key))` answers
    /// None without a switch.
    #[test]
    fn unicode_int_lookup_misses_without_switching() {
        let _hooks = install_test_hash_hook();
        unsafe {
            let (dict, _) = unicode_dict_of(&["a", "b"]);
            assert!(w_dict_lookup(dict, w_int_new(1)).is_none());
            assert!(matches!(
                w_dict_lookup_checked(dict, w_int_new(1)),
                Ok(None)
            ));
            assert_unicode_strategy(dict, "a lookup of an int key");
        }
    }

    unsafe fn constant_str_hash(_ptr: *const u8, _len: usize) -> i64 {
        42
    }

    /// `ObjectDictStrategy.getitem_str` still routes a hash collision through
    /// `dict_keys_equal` / `eq_w`.
    #[test]
    fn object_getitem_str_calls_eq_w_on_non_str_collision() {
        use crate::longobject::w_long_new;
        use majit_rlib::rbigint::RBigInt as BigInt;
        let _hooks = install_test_hash_hook();
        unsafe {
            _hooks.set_hash_w(Some(constant_collision_hash));
            _hooks.set_hash_str(Some(constant_str_hash));
            _hooks.set_eq_w(Some(counting_eq_never));
            let dict = w_dict_new();
            let huge = BigInt::from(i64::MAX) * BigInt::from(2);
            w_dict_store(dict, w_long_new(huge), w_int_new(1));
            assert_eq!(w_dict_strategy_name(dict), "ObjectDictStrategy");
            GETITEM_STR_EQ_HOOK_CALLS.with(|c| c.set(0));
            assert!(w_dict_getitem_str(dict, "d").is_none());
            assert!(GETITEM_STR_EQ_HOOK_CALLS.with(std::cell::Cell::get) >= 1);
            _hooks.set_eq_w(None);
        }
    }

    /// Force every key into one bucket so a store probes the existing
    /// entry by equality.
    unsafe fn constant_collision_hash(_obj: PyObjectRef) -> i64 {
        42
    }

    // Per-thread like the test-guard `eq_w` it counts for, so tests
    // running in parallel do not share the count.
    thread_local! {
        static RAISING_EQ_CALLS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }

    /// Serializes the tests that reset and count `RAISING_EQ_CALLS`.
    static RAISING_EQ_CALLS_LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

    /// An `eq_w` hook that always raises: it records the call, signals the
    /// error flag, and returns `false` (the Rust `Eq` callback cannot raise).
    unsafe fn raising_eq(a: PyObjectRef, _b: PyObjectRef) -> bool {
        RAISING_EQ_CALLS.with(|c| c.set(c.get() + 1));
        crate::interp_exceptions::rpyexc_raise(a);
        false
    }

    /// A user `__eq__` that raises during a colliding store must leave the
    /// dict unchanged and surface the first error, matching r_dict raising
    /// mid-probe without completing setitem.  Verifies: the store reports an
    /// error, the withheld store never inserts (k1 intact, k2 never stored),
    /// and `__eq__` runs exactly once (the scan short-circuits after the
    /// first raise).
    ///
    /// The keys are out-of-`int`-range longs so `key_equality_is_builtin` is
    /// false and the comparison actually routes through the `eq_w` hook —
    /// exact `str`/`int` keys, and exact tuples of those, settle on the
    /// builtin ladder and never reach a user `__eq__`.
    #[test]
    fn test_dict_store_raising_eq_leaves_dict_unchanged() {
        let _guard = RAISING_EQ_CALLS_LOCK.lock();
        use crate::longobject::w_long_new;
        use majit_rlib::rbigint::RBigInt as BigInt;
        let _hooks = install_test_hash_hook();
        unsafe {
            _hooks.set_hash_w(Some(constant_collision_hash));
            let dict = w_dict_new();
            let huge = BigInt::from(i64::MAX) * BigInt::from(2);
            let k1 = w_long_new(huge.clone());
            let k2 = w_long_new(huge + BigInt::from(1));
            // Seed one entry while the bucket is empty (no comparison runs).
            w_dict_store(dict, k1, w_int_new(1));

            RAISING_EQ_CALLS.with(|c| c.set(0));
            _hooks.set_eq_w(Some(raising_eq));
            let result = w_dict_store_checked(dict, k2, w_int_new(2));
            _hooks.set_eq_w(None);

            assert!(result.is_err());
            // The probe stopped at the first raising comparison.
            assert_eq!(RAISING_EQ_CALLS.with(std::cell::Cell::get), 1);
            // Fetch before the next probe: `r_dict` lookup raises, and the
            // next getitem runs after that exception is taken.
            assert!(crate::interp_exceptions::rpyexc_occurred());
            let _ = crate::interp_exceptions::rpyexc_fetch();
            assert!(!crate::interp_exceptions::rpyexc_occurred());
            // The dict is unchanged: k1 intact, k2 never inserted.
            assert_eq!(w_int_get_value(w_dict_lookup(dict, k1).unwrap()), 1);
            assert!(w_dict_lookup(dict, k2).is_none());
        }
    }

    /// `ObjectKey::direct_compare` is the identity test `ll_dict_lookup`
    /// runs before hash-gated `keyeq`.  A pending rpyexc from an earlier
    /// comparison in the same probe must make even `(k, k)` a miss, the
    /// same rule `dict_keys_equal` uses above its identity shortcut.
    #[test]
    fn object_key_direct_compare_is_false_while_rpyexc_pending() {
        crate::interp_exceptions::install_test_rpyexc();
        let obj = w_int_new(1);
        let k = ObjectKey(obj);
        assert!(crate::rordereddict::DirectCompare::direct_compare(&k, &k));
        crate::interp_exceptions::rpyexc_raise(obj);
        assert!(crate::interp_exceptions::rpyexc_occurred());
        assert!(!crate::rordereddict::DirectCompare::direct_compare(&k, &k));
        let _ = crate::interp_exceptions::rpyexc_fetch();
        assert!(crate::rordereddict::DirectCompare::direct_compare(&k, &k));
    }

    /// A bucket that already holds a raising key and the incoming key's
    /// own object: the re-entrant scan probes the raising key first and
    /// returns a miss with rpyexc pending, so the checked store does not
    /// replace the own-key slot.
    #[test]
    fn raising_eq_then_own_key_in_same_bucket_does_not_replace() {
        let _guard = RAISING_EQ_CALLS_LOCK.lock();
        use crate::longobject::w_long_new;
        use majit_rlib::rbigint::RBigInt as BigInt;
        let _hooks = install_test_hash_hook();
        unsafe {
            _hooks.set_hash_w(Some(constant_collision_hash));
            let dict = w_dict_new();
            let huge = BigInt::from(i64::MAX) * BigInt::from(2);
            let k_raise = w_long_new(huge.clone());
            let k_own = w_long_new(huge + BigInt::from(1));
            w_dict_store(dict, k_raise, w_int_new(10));
            w_dict_store(dict, k_own, w_int_new(20));
            assert_eq!(w_dict_len(dict), 2);

            RAISING_EQ_CALLS.with(|c| c.set(0));
            _hooks.set_eq_w(Some(raising_eq));
            let result = w_dict_store_checked(dict, k_own, w_int_new(99));
            _hooks.set_eq_w(None);

            assert!(result.is_err());
            assert_eq!(RAISING_EQ_CALLS.with(std::cell::Cell::get), 1);
            assert!(crate::interp_exceptions::rpyexc_occurred());
            let _ = crate::interp_exceptions::rpyexc_fetch();
            assert_eq!(w_dict_len(dict), 2);
            assert_eq!(w_int_get_value(w_dict_lookup(dict, k_own).unwrap()), 20);
            assert_eq!(w_int_get_value(w_dict_lookup(dict, k_raise).unwrap()), 10);
        }
    }

    /// Collision-hash two keys into one bucket (`constant_collision_hash`).
    /// Store `k1`; a scan for `k1` returns a live slot, a scan for `k2`
    /// returns [`SCAN_DICT_KEY_MISS`], and neither parks a dict-key error.
    #[test]
    fn test_scan_dict_key_reentrant_hit_and_miss() {
        use crate::longobject::w_long_new;
        use majit_rlib::rbigint::RBigInt as BigInt;
        let _hooks = install_test_hash_hook();
        unsafe {
            _hooks.set_hash_w(Some(constant_collision_hash));
            let dict = w_dict_new();
            let huge = BigInt::from(i64::MAX) * BigInt::from(2);
            let k1 = w_long_new(huge.clone());
            let k2 = w_long_new(huge + BigInt::from(1));
            w_dict_store(dict, k1, w_int_new(1));
            assert_eq!(w_dict_strategy_name(dict), "ObjectDictStrategy");

            let hit = scan_dict_key_reentrant(dict, 42, k1);
            assert!(hit >= 0, "stored key must occupy a live slot, got {hit}");
            assert!(!take_dict_key_error());

            let miss = scan_dict_key_reentrant(dict, 42, k2);
            assert_eq!(miss, SCAN_DICT_KEY_MISS);
            assert!(!take_dict_key_error());
        }
    }

    /// A raising `keyeq` during the scan leaves rpyexc pending
    /// (`rpyexc_occurred`) and returns the miss without fetching it
    /// (`ll_dict_lookup`). Fetch then clears; the dict is unchanged;
    /// `__eq__` runs once.
    #[test]
    fn test_scan_dict_key_reentrant_eq_error_leaves_flag() {
        let _guard = RAISING_EQ_CALLS_LOCK.lock();
        use crate::longobject::w_long_new;
        use majit_rlib::rbigint::RBigInt as BigInt;
        let _hooks = install_test_hash_hook();
        unsafe {
            _hooks.set_hash_w(Some(constant_collision_hash));
            let dict = w_dict_new();
            let huge = BigInt::from(i64::MAX) * BigInt::from(2);
            let k1 = w_long_new(huge.clone());
            let k2 = w_long_new(huge + BigInt::from(1));
            w_dict_store(dict, k1, w_int_new(1));

            RAISING_EQ_CALLS.with(|c| c.set(0));
            _hooks.set_eq_w(Some(raising_eq));
            let miss = scan_dict_key_reentrant(dict, 42, k2);
            _hooks.set_eq_w(None);

            assert_eq!(miss, SCAN_DICT_KEY_MISS);
            assert!(take_dict_key_error());
            let _ = crate::interp_exceptions::rpyexc_fetch();
            assert!(!take_dict_key_error());
            assert_eq!(RAISING_EQ_CALLS.with(std::cell::Cell::get), 1);
            assert_eq!(w_int_get_value(w_dict_lookup(dict, k1).unwrap()), 1);
            assert!(w_dict_lookup(dict, k2).is_none());
        }
    }

    unsafe fn dict_with_key_callbacks(eq: ObjectKeyEqFn, hash: ObjectKeyHashFn) -> PyObjectRef {
        let storage =
            ObjectDictStorage::with_hasher(ObjectKeyBuildHasher::with_callbacks(eq, hash));
        let boxed =
            crate::gc_storage::gc_alloc_storage_box(storage, object_dict_storage_gc_type_id());
        w_dict_new_with(object_dict_strategy_ref(), boxed as GCREF)
    }

    unsafe fn collision_hash_42(_obj: PyObjectRef) -> i64 {
        42
    }

    fn huge_long(n: i64) -> PyObjectRef {
        use crate::longobject::w_long_new;
        use majit_rlib::rbigint::RBigInt as BigInt;
        w_long_new(BigInt::from(i64::MAX) * BigInt::from(2) + BigInt::from(n))
    }

    #[test]
    fn table_owned_eq_is_stored_key_first() {
        use std::sync::atomic::{AtomicPtr, Ordering};

        static FIRST: AtomicPtr<crate::PyObject> = AtomicPtr::new(std::ptr::null_mut());
        static SECOND: AtomicPtr<crate::PyObject> = AtomicPtr::new(std::ptr::null_mut());

        unsafe fn record_eq(a: PyObjectRef, b: PyObjectRef) -> bool {
            FIRST.store(a, Ordering::Relaxed);
            SECOND.store(b, Ordering::Relaxed);
            false
        }

        crate::interp_exceptions::install_test_rpyexc();
        unsafe {
            let dict = dict_with_key_callbacks(record_eq, collision_hash_42);
            let k1 = huge_long(0);
            let k2 = huge_long(1);
            w_dict_store(dict, k1, w_int_new(1));
            assert!(w_dict_lookup(dict, k2).is_none());
            assert_eq!(FIRST.load(Ordering::Relaxed), k1);
            assert_eq!(SECOND.load(Ordering::Relaxed), k2);
        }
    }

    #[test]
    fn two_live_dicts_use_their_own_eq_callbacks() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        static EQ_A: AtomicUsize = AtomicUsize::new(0);
        static EQ_B: AtomicUsize = AtomicUsize::new(0);

        unsafe fn eq_a(_a: PyObjectRef, _b: PyObjectRef) -> bool {
            EQ_A.fetch_add(1, Ordering::Relaxed);
            true
        }
        unsafe fn eq_b(_a: PyObjectRef, _b: PyObjectRef) -> bool {
            EQ_B.fetch_add(1, Ordering::Relaxed);
            false
        }

        crate::interp_exceptions::install_test_rpyexc();
        unsafe {
            let dict_a = dict_with_key_callbacks(eq_a, collision_hash_42);
            let dict_b = dict_with_key_callbacks(eq_b, collision_hash_42);
            let ka = huge_long(0);
            let kb = huge_long(1);
            let probe = huge_long(2);
            w_dict_store(dict_a, ka, w_int_new(10));
            w_dict_store(dict_b, kb, w_int_new(20));
            EQ_A.store(0, Ordering::Relaxed);
            EQ_B.store(0, Ordering::Relaxed);
            assert_eq!(w_int_get_value(w_dict_lookup(dict_a, probe).unwrap()), 10);
            assert!(w_dict_lookup(dict_b, probe).is_none());
            assert!(EQ_A.load(Ordering::Relaxed) >= 1);
            assert!(EQ_B.load(Ordering::Relaxed) >= 1);
            assert_eq!(w_int_get_value(w_dict_lookup(dict_b, kb).unwrap()), 20);
        }
    }

    thread_local! {
        static EQ_CLEAR_DICT: std::cell::Cell<PyObjectRef> =
            const { std::cell::Cell::new(std::ptr::null_mut()) };
    }

    unsafe fn eq_clears_dict(_a: PyObjectRef, _b: PyObjectRef) -> bool {
        let dict = EQ_CLEAR_DICT.with(std::cell::Cell::get);
        if !dict.is_null() {
            w_dict_clear(dict);
        }
        false
    }

    #[test]
    fn table_owned_eq_that_clears_dict_mid_lookup_misses() {
        crate::interp_exceptions::install_test_rpyexc();
        unsafe {
            let dict = dict_with_key_callbacks(eq_clears_dict, collision_hash_42);
            EQ_CLEAR_DICT.with(|c| c.set(dict));
            let k1 = huge_long(0);
            let k2 = huge_long(1);
            w_dict_store(dict, k1, w_int_new(1));
            assert_eq!(w_dict_len(dict), 1);
            assert!(w_dict_lookup(dict, k2).is_none());
            assert_eq!(w_dict_len(dict), 0);
            EQ_CLEAR_DICT.with(|c| c.set(std::ptr::null_mut()));
        }
    }

    #[test]
    fn table_owned_eq_that_raises_leaves_dict_unchanged() {
        crate::interp_exceptions::install_test_rpyexc();
        unsafe fn raising_table_eq(a: PyObjectRef, _b: PyObjectRef) -> bool {
            crate::interp_exceptions::rpyexc_raise(a);
            false
        }
        unsafe {
            let dict = dict_with_key_callbacks(raising_table_eq, collision_hash_42);
            let k1 = huge_long(0);
            let k2 = huge_long(1);
            w_dict_store(dict, k1, w_int_new(1));
            let result = w_dict_store_checked(dict, k2, w_int_new(2));
            assert!(result.is_err());
            assert!(crate::interp_exceptions::rpyexc_occurred());
            let _ = crate::interp_exceptions::rpyexc_fetch();
            assert_eq!(w_dict_len(dict), 1);
            assert_eq!(w_int_get_value(w_dict_lookup(dict, k1).unwrap()), 1);
            assert!(w_dict_lookup(dict, k2).is_none());
            if crate::interp_exceptions::rpyexc_occurred() {
                let _ = crate::interp_exceptions::rpyexc_fetch();
            }
        }
    }

    // Per-thread like the test-guard `eq_w` it counts for, so tests
    // running in parallel do not share the count.
    thread_local! {
        static TUPLE_LADDER_EQ_CALLS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }

    /// Counts `eq_w` and answers unequal, so a ladder hit is a successful
    /// lookup with a zero count, and a probe that broke is a miss plus a
    /// nonzero count.
    unsafe fn tuple_ladder_eq_false(_a: PyObjectRef, _b: PyObjectRef) -> bool {
        TUPLE_LADDER_EQ_CALLS.with(|c| c.set(c.get() + 1));
        false
    }

    /// Exact tuples of exact `str` compare on the callback-free ladder.
    /// Length 2 is `Cls_oo`; length 3 is the array-backed `W_TupleObject`.
    /// `Cls_ii` boxes on `w_tuple_getitem`, and a tuple subclass may override
    /// `__eq__`, so both break the probe and reach `eq_w`.
    #[test]
    fn tuple_of_exact_str_probe_uses_builtin_ladder() {
        let _hooks = install_test_hash_hook();
        unsafe {
            _hooks.set_eq_w(Some(tuple_ladder_eq_false));
            let dict = w_dict_new();
            let stored = crate::w_tuple_new(vec![w_str_new("i"), w_str_new("marker")]);
            assert!(crate::is_specialised_tuple_oo(stored));
            w_dict_store(dict, stored, w_int_new(7));
            let lookup = crate::w_tuple_new(vec![w_str_new("i"), w_str_new("marker")]);
            TUPLE_LADDER_EQ_CALLS.with(|c| c.set(0));
            let found = w_dict_lookup(dict, lookup);
            assert_eq!(TUPLE_LADDER_EQ_CALLS.with(std::cell::Cell::get), 0);
            assert_eq!(w_int_get_value(found.unwrap()), 7);

            let stored3 = crate::w_tuple_new(vec![
                w_str_new("i"),
                w_str_new("marker"),
                w_str_new("odd_only"),
            ]);
            assert!(crate::py_type_check(stored3, &crate::TUPLE_TYPE));
            assert!(!crate::is_specialised_tuple_oo(stored3));
            w_dict_store(dict, stored3, w_int_new(8));
            let lookup3 = crate::w_tuple_new(vec![
                w_str_new("i"),
                w_str_new("marker"),
                w_str_new("odd_only"),
            ]);
            TUPLE_LADDER_EQ_CALLS.with(|c| c.set(0));
            let found3 = w_dict_lookup(dict, lookup3);
            assert_eq!(TUPLE_LADDER_EQ_CALLS.with(std::cell::Cell::get), 0);
            assert_eq!(w_int_get_value(found3.unwrap()), 8);

            // `_ii` hashes by the unboxed ints, so the second pair shares a
            // bucket.  The predicate still refuses it.
            let ii_stored = crate::w_tuple_new(vec![w_int_new(1), w_int_new(2)]);
            assert!(crate::is_specialised_tuple_ii(ii_stored));
            w_dict_store(dict, ii_stored, w_int_new(9));
            let ii_lookup = crate::w_tuple_new(vec![w_int_new(1), w_int_new(2)]);
            TUPLE_LADDER_EQ_CALLS.with(|c| c.set(0));
            assert!(w_dict_lookup(dict, ii_lookup).is_none());
            assert!(TUPLE_LADDER_EQ_CALLS.with(std::cell::Cell::get) >= 1);

            let w_class = crate::w_type_new("TupleSub", crate::PY_NULL, std::ptr::null_mut());
            let sub_stored = crate::w_tuple_subclass_new_array_backed(
                vec![w_str_new("i"), w_str_new("marker")],
                w_class,
            );
            w_dict_store(dict, sub_stored, w_int_new(11));
            let sub_lookup = crate::w_tuple_subclass_new_array_backed(
                vec![w_str_new("i"), w_str_new("marker")],
                w_class,
            );
            TUPLE_LADDER_EQ_CALLS.with(|c| c.set(0));
            assert!(w_dict_lookup(dict, sub_lookup).is_none());
            assert!(TUPLE_LADDER_EQ_CALLS.with(std::cell::Cell::get) >= 1);
            _hooks.set_eq_w(None);
        }
    }

    #[test]
    fn test_dict_overwrite() {
        let dict = w_dict_new();
        unsafe {
            let start_version = w_dict_keys_version(dict);
            w_dict_setitem(dict, 1, w_int_new(10));
            w_dict_setitem(dict, 1, w_int_new(20));
            assert_eq!(w_dict_len(dict), 1);
            assert_eq!(w_dict_keys_version(dict), start_version);
            assert!(w_dict_delitem(dict, w_int_new(1)));
            assert_ne!(w_dict_keys_version(dict), start_version);
        }
    }

    /// An exception pending on entry does not stop a store, and the checked
    /// store reports the exception.
    #[test]
    fn typed_stores_with_a_pending_exception_store_and_fail() {
        fn occurred() -> bool {
            crate::gc_hook::hook_test_effects_visible()
        }
        let _hook_lock = crate::gc_hook::hook_test_guard();
        let _hooks = install_test_hash_hook();
        let keys: [fn(u8) -> PyObjectRef; 3] = [
            |n| w_int_new(n.into()),
            |n| crate::w_bytes_from_bytes(&[n]),
            |n| w_str_new(["a", "b", "c", "d"][n as usize]),
        ];
        for key in keys {
            let dict = w_dict_new();
            unsafe {
                assert!(w_dict_store_checked(dict, key(1), w_int_new(10)).is_ok());
                let (stored, defaulted) = (key(2), key(3));
                majit_gc::set_active_exception_occurred(Some(occurred));
                let store = w_dict_store_checked(dict, stored, crate::w_none());
                let default = w_dict_setdefault_checked(dict, defaulted, crate::w_none());
                majit_gc::set_active_exception_occurred(None);
                assert!(store.is_err());
                assert!(default.is_err());
                assert_eq!(w_dict_len(dict), 3);
            }
        }
    }

    /// An exception raised in the probe stops a name store into a module dict
    /// on the object strategy.
    #[test]
    fn module_dict_name_store_stops_at_a_raised_probe() {
        let _hooks = install_test_hash_hook();
        let md = w_module_dict_new();
        unsafe {
            w_dict_store(md, w_int_new(0), w_int_new(1));
            assert!(w_module_dict_is_object_strategy(md));
            let version = w_dict_keys_version(md);
            crate::interp_exceptions::publish_memory_error();
            w_module_dict_setitem_str(md, "x", w_int_new(2));
            assert!(!crate::interp_exceptions::rpyexc_fetch().is_null());
            assert_eq!(w_dict_len(md), 1);
            assert_eq!(w_dict_keys_version(md), version);
        }
    }

    #[test]
    fn w_dict_gc_type_id_matches_descr() {
        assert_eq!(W_DICT_GC_TYPE_ID, 29);
        assert_eq!(
            <W_DictObject as crate::lltype::GcType>::type_id(),
            W_DICT_GC_TYPE_ID
        );
        assert_eq!(
            <W_DictObject as crate::lltype::GcType>::SIZE,
            W_DICT_OBJECT_SIZE
        );
    }

    #[test]
    fn module_dict_basic_roundtrip() {
        let md = w_module_dict_new();
        unsafe {
            assert!(is_module_dict(md));
            // PyPy surfaces both as `dict` (`dictmultiobject.py:67
            // allocate_instance(..., space.w_dict)`), so the
            // user-visible `is_dict` covers the module-dict layout.
            assert!(is_dict(md));
            w_module_dict_setitem_str(md, "x", w_int_new(1));
            w_module_dict_setitem_str(md, "y", w_int_new(2));
            assert_eq!(w_module_dict_length(md), 2);
            assert_eq!(
                w_int_get_value(
                    w_module_dict_getitem_str(md, crate::unicodeobject::prebuilt_str_storage("x"))
                        .unwrap()
                ),
                1,
            );
            assert_eq!(
                w_int_get_value(
                    w_module_dict_getitem_str(md, crate::unicodeobject::prebuilt_str_storage("y"))
                        .unwrap()
                ),
                2,
            );
            let removed = w_module_dict_delitem_str(md, "x").unwrap();
            assert_eq!(w_int_get_value(removed), 1);
            assert_eq!(w_module_dict_length(md), 1);
            assert!(
                w_module_dict_getitem_str(md, crate::unicodeobject::prebuilt_str_storage("x"))
                    .is_none()
            );
        }
    }

    #[test]
    fn module_dict_routes_through_w_dict_dispatch() {
        // Confirms `w_dict_*` public ops dispatch through the
        // `W_ModuleDictObject` branch when given a module dict, so
        // existing callers that take `PyObjectRef` continue to work
        // without knowing which layout backs the dict.
        let md = w_module_dict_new();
        unsafe {
            w_dict_setitem_str(md, "alpha", w_int_new(11));
            w_dict_setitem_str(md, "beta", w_int_new(22));
            assert_eq!(w_dict_len(md), 2);
            assert_eq!(
                w_int_get_value(w_dict_getitem_str(md, "alpha").unwrap()),
                11,
            );
            assert_eq!(
                w_int_get_value(w_dict_lookup(md, w_str_new("beta")).unwrap()),
                22,
            );
            assert!(w_dict_delitem_str(md, "alpha"));
            assert!(w_dict_getitem_str(md, "alpha").is_none());
            assert_eq!(w_dict_len(md), 1);
        }
    }

    #[test]
    fn module_dict_strategy_switch_replaces_both_erased_slots() {
        let _hooks = install_test_hash_hook();
        let md = w_module_dict_new();
        unsafe {
            w_dict_setitem_str(md, "alpha", w_int_new(11));
            let raw = &*(md as *const W_ModuleDictObject);
            let module_holder = raw.mstrategy;
            let module_storage = raw.dstorage;

            w_dict_setitem(md, 7, w_int_new(22));

            let raw = &*(md as *const W_ModuleDictObject);
            assert!(w_module_dict_is_object_strategy(md));
            assert_ne!(raw.mstrategy, module_holder);
            assert_ne!(raw.dstorage, module_storage);
            assert!(std::ptr::eq(
                raw.mstrategy,
                object_dict_strategy_ref() as *const DictStrategy as *mut DictStrategy,
            ));
            assert_eq!(
                w_int_get_value(w_dict_getitem_str(md, "alpha").unwrap()),
                11
            );
            assert_eq!(
                w_int_get_value(w_dict_lookup(md, w_int_new(7)).unwrap()),
                22,
            );
        }
    }

    #[test]
    fn mstrategy_store_invalidates_quasi_immutable_watchers() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};
        let md = w_module_dict_new();
        unsafe {
            let flag = Arc::new(AtomicBool::new(false));
            let token = crate::quasiimmut::test_loop_token(&flag);
            (*(md as *const W_ModuleDictObject))
                .mutate_mstrategy()
                .get_current_qmut_instance()
                .register_loop_token(&token);
            assert!(!flag.load(Ordering::Acquire));
            w_module_dict_switch_to_object_strategy(md);
            assert!(flag.load(Ordering::Acquire));
        }
    }

    #[test]
    fn strategy_class_matches_the_singleton() {
        assert_eq!(
            object_dict_strategy_ref().strategy_kind(),
            StrategyKind::Object
        );
        assert_eq!(
            empty_dict_strategy_ref().strategy_kind(),
            StrategyKind::Empty
        );
        assert_eq!(
            empty_kwargs_dict_strategy_ref().strategy_kind(),
            StrategyKind::EmptyKwargs
        );
        assert_eq!(
            bytes_dict_strategy_ref().strategy_kind(),
            StrategyKind::Bytes
        );
        assert_eq!(
            unicode_dict_strategy_ref().strategy_kind(),
            StrategyKind::Unicode
        );
        assert_eq!(int_dict_strategy_ref().strategy_kind(), StrategyKind::Int);
        assert_eq!(
            crate::identitydict::identity_dict_strategy_ref().strategy_kind(),
            StrategyKind::Identity
        );
        assert_eq!(
            crate::kwargsdict::kwargs_dict_strategy_ref().strategy_kind(),
            StrategyKind::Kwargs
        );
        assert!(strategy_is(
            object_dict_strategy_ref(),
            &object_dict_class::VTABLE
        ));
        assert!(!strategy_is(
            object_dict_strategy_ref(),
            &empty_dict_class::VTABLE
        ));
    }

    #[test]
    fn process_wide_strategy_instances_have_immortal_headers() {
        let holders = [
            object_dict_strategy_ref() as *const _ as usize,
            empty_dict_strategy_ref() as *const _ as usize,
            empty_kwargs_dict_strategy_ref() as *const _ as usize,
            bytes_dict_strategy_ref() as *const _ as usize,
            unicode_dict_strategy_ref() as *const _ as usize,
            int_dict_strategy_ref() as *const _ as usize,
            crate::identitydict::identity_dict_strategy_ref() as *const _ as usize,
            crate::kwargsdict::kwargs_dict_strategy_ref() as *const _ as usize,
        ];
        for addr in holders {
            unsafe {
                let hdr = majit_gc::header::header_of(addr);
                let strategy = &*(addr as *const DictStrategy);
                let tid = ((*strategy.typeptr).gc_type_id)();
                let expected = if tid == crate::lltype::TypeIdCell::UNASSIGNED {
                    0
                } else {
                    tid
                };
                assert_eq!((*hdr).type_id(), expected);
                assert!((*hdr).has_flag(majit_gc::GcFlags::GCFLAG_NO_HEAP_PTRS));
            }
        }
        assert!(std::ptr::eq(
            object_dict_strategy_ref(),
            object_dict_strategy_ref()
        ));
    }

    #[test]
    fn module_dict_gc_walk_tolerates_uninstalled_strategy_and_storage() {
        let mut dict: W_ModuleDictObject = unsafe { std::mem::zeroed() };
        dict.ob_header.ob_type = &MODULE_DICT_TYPE;
        let mut visited = 0;
        unsafe {
            w_module_dict_walk_gc_cells(&mut dict as *mut _ as PyObjectRef, &mut |_| visited += 1);
        }
        assert_eq!(visited, 0);
    }

    #[test]
    fn module_dict_strategy_class_and_instance_identity_are_distinct() {
        let first = w_module_dict_new();
        let second = w_module_dict_new();
        let a = unsafe { w_dict_get_strategy(first) };
        let b = unsafe { w_dict_get_strategy(second) };
        assert_eq!(
            a.typeptr,
            &crate::celldict::module_dict_class::VTABLE as *const _
        );
        assert_eq!(a.typeptr, b.typeptr);
        assert!(!std::ptr::eq(a, b));
        assert!(std::ptr::eq(a, unsafe { w_dict_get_strategy(first) }));
    }

    #[test]
    fn module_dict_gc_type_id_matches_descr() {
        // Trip-wire mirroring the W_CELL / W_INT / W_FLOAT guards —
        // panics on startup if the constant here drifts from the id
        // that `pyre/pyre-jit/src/eval.rs` asserts at JitDriver init.
        assert_eq!(W_MODULE_DICT_GC_TYPE_ID, 48);
        assert_eq!(
            <W_ModuleDictObject as crate::lltype::GcType>::type_id(),
            W_MODULE_DICT_GC_TYPE_ID
        );
        assert_eq!(
            <W_ModuleDictObject as crate::lltype::GcType>::SIZE,
            W_MODULE_DICT_OBJECT_SIZE
        );
        assert_eq!(
            std::mem::offset_of!(W_ModuleDictObject, dstorage),
            std::mem::offset_of!(W_DictObject, dstorage),
        );
        assert_eq!(
            std::mem::offset_of!(W_ModuleDictObject, keys_version),
            std::mem::offset_of!(W_DictObject, keys_version),
        );
        assert_eq!(
            MODULE_DICT_OBJECT_MUTATE_MSTRATEGY_OFFSET,
            std::mem::offset_of!(W_ModuleDictObject, keys_version) + std::mem::size_of::<usize>(),
        );
        assert_eq!(
            W_MODULE_DICT_OBJECT_SIZE,
            std::mem::offset_of!(W_ModuleDictObject, mutate_mstrategy_lock)
                + std::mem::size_of::<usize>(),
        );
    }

    #[test]
    fn set_strategy_flips_registered_mstrategy_watchers() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};
        let md = w_module_dict_new();
        unsafe {
            let raw = &mut *(md as *mut W_ModuleDictObject);
            let flag = Arc::new(AtomicBool::new(false));
            let token = crate::quasiimmut::test_loop_token(&flag);
            raw.mutate_mstrategy()
                .get_current_qmut_instance()
                .register_loop_token(&token);
            assert!(!flag.load(Ordering::Acquire));
            raw.set_strategy(object_dict_strategy_ref());
            assert!(flag.load(Ordering::Acquire));
        }
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_object__dictmultiobject.rs"
    ));
}
