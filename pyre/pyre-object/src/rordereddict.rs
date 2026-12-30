//! The ordered dict of `rpython/rtyper/lltypesystem/rordereddict.py`.
//!
//! Every RPython `dict` translates to this structure, and it is what a
//! `W_DictObject` strategy erases its storage to.  The shape is upstream's: a
//! power-of-two `indexes` table holding entry numbers biased by
//! [`VALID_OFFSET`], plus an insertion-ordered `entries` array whose dead slots
//! are tombstones rather than holes.
//!
//! The consequence that matters is [`RDict::remove`].  `ll_dict_delitem`
//! (rordereddict.py) writes [`DELETED`] into the one index slot that named
//! the entry and marks the entry dead; no other entry moves, so a delete is
//! O(1) and draining a dict is linear.  Entries are compacted only where
//! upstream compacts them — `ll_dict_remove_deleted_items` (803), reached from
//! `ll_dict_grow` (755) and `_ll_dict_resize_to` (735).
//!
//! Insertion order is carried by the `entries` array, so it survives deletes
//! without any compaction: a re-inserted key appends at the end, exactly as it
//! does upstream and in a `dict`.
//!
//! # Slots are not positions
//!
//! `num_ever_used_items` and [`RDict::len`] (`num_live_items`) diverge when a
//! slot is a tombstone.  `entries` is `DICTENTRYARRAY` (`get_ll_dict`): a
//! GC array whose `length` is the allocation, null when that length is 0.
//! Every index this type hands out or accepts — [`RDict::index_of`],
//! [`RDict::get_slot`], [`RDict::remove_slot`] — is a **slot**, an index into
//! `entries`, never the n-th live pair.  Walk a dict with `0..d.entry_slots()`
//! and skip the slots whose `f_valid` is false, which is what `_ll_dictnext`
//! does.

use std::borrow::Borrow;
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hash, Hasher};

use crate::gc_hook::GCREF;
use crate::pyobject::PyObjectRef;
use crate::rint::ll_int_py_div;

use crate::object_array::{
    TypedItemsBlock, dealloc_typed_items_block, ll_arraycopy_int_items_block,
    typed_items_block_capacity, typed_items_block_items_base,
};

use crate::rordereddict_entries::ll_malloc_entries;
pub use crate::rordereddict_entries::{
    Entry, EntryDummy, GcEntries, GcEntriesType, GcRefOffsets, alloc_entries,
    entries_allocated_len, entries_item_ptr, i64_pyobject_entries_gc_type_id, ll_arraycopy,
    set_bytes_key_i64_entries_gc_type_id, set_bytes_key_pyobject_entries_gc_type_id,
    set_i64_pyobject_entries_gc_type_id, set_identity_key_i64_entries_gc_type_id,
    set_identity_key_pyobject_entries_gc_type_id, set_object_key_pyobject_entries_gc_type_id,
    set_object_key_unit_entries_gc_type_id, set_str_key_pyobject_entries_gc_type_id,
    set_unicode_key_i64_entries_gc_type_id, set_unicode_key_pyobject_entries_gc_type_id,
};

/// An index slot naming no entry, and one whose entry has been deleted.
///
/// `FREE` ends a probe; `DELETED` does not, because the key being looked for
/// may have been stored past it (rordereddict.py).
pub const FREE: u32 = 0;

/// A zero-filled index table. `vec![FREE; n]` is a list repeat, and pushing
/// `u32` joins the object-list item type, so the table is a zeroed `Vec`
/// (`FREE` is 0).
/// The zero-filled table is a host allocation. Tracing it either builds an
/// integer list or calls `Vec::from_raw_parts`, and neither matches the
/// empty `Vec` the other writers use.
#[majit_macros::dont_look_inside]
fn fill_free_indexes(indexes: &mut Vec<u32>, size: usize) -> i64 {
    if size == 0 {
        *indexes = Vec::new();
        return 0;
    }
    let nbytes = size * 4;
    let layout = std::alloc::Layout::from_size_align(nbytes, 4).expect("index table layout");
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    if ptr.is_null() {
        std::alloc::handle_alloc_error(layout);
    }
    *indexes = unsafe { Vec::from_raw_parts(ptr as *mut u32, size, size) };
    0
}
/// See [`FREE`].
pub const DELETED: u32 = 1;
/// The bias an entry number carries inside the index table, so that entry 0 is
/// distinguishable from [`FREE`] (rordereddict.py).
pub const VALID_OFFSET: u32 = 2;
/// `FLAG_LOOKUP` (`rordereddict.py` `ll_call_lookup_function` /
/// `ll_dict_lookup`). Residual `ordereddict.lookup` argument 4.
pub const FLAG_LOOKUP: i64 = 0;
/// `FLAG_STORE` (`rordereddict.py` `ll_call_lookup_function` /
/// `ll_dict_lookup`). Residual `ordereddict.lookup` argument 4.
pub const FLAG_STORE: i64 = 1;

/// `DICT_INITSIZE` (rordereddict.py).
const DICT_INITSIZE: usize = 16;
/// `PERTURB_SHIFT` (rordereddict.py).
pub const PERTURB_SHIFT: u32 = 5;

/// `n` is a nonzero power of two. Spelled as the bit test RPython code
/// uses for index-table sizes (`rordereddict.py` sizes are powers of two;
/// `n & (n - 1) == 0`), so the traced body is one `int_and`/`int_sub`
/// compare instead of a population-count intrinsic.
#[inline]
fn is_index_size(n: usize) -> bool {
    n != 0 && n & (n - 1) == 0
}

/// Walk live `d.entries` slots with `ll_getitem_fast`, not
/// `Enumerate` / `FilterMap`.
///
/// `entries` is the address of the dict's `entries` field, read again at
/// every step the way `_ll_dictnext` reads `dict.entries`: the array is a
/// nursery object, and a collection between two steps moves it.
pub struct LiveIter<'a, K, V> {
    entries: *const *mut GcEntries<K, V>,
    back: usize,
    front: usize,
    _mark: std::marker::PhantomData<&'a Entry<K, V>>,
}

unsafe impl<K: Send, V: Send> Send for LiveIter<'_, K, V> {}
unsafe impl<K: Sync, V: Sync> Sync for LiveIter<'_, K, V> {}

impl<'a, K, V> LiveIter<'a, K, V> {
    /// `ll_getitem_fast` over `entries[0:num_ever_used_items]`. The prefix
    /// is the field plus a length, not `slice::from_raw_parts`.
    fn new(entries: *const *mut GcEntries<K, V>, len: usize) -> Self {
        Self {
            entries,
            front: 0,
            back: len,
            _mark: std::marker::PhantomData,
        }
    }

    fn entry_at(&self, i: usize) -> Option<(&'a K, &'a V)> {
        let e = unsafe { &*entries_item_ptr(*self.entries).add(i) };
        if e.f_valid {
            Some((&e.key, &e.value))
        } else {
            None
        }
    }
}

impl<'a, K, V> Iterator for LiveIter<'a, K, V> {
    type Item = (&'a K, &'a V);
    fn next(&mut self) -> Option<Self::Item> {
        while self.front < self.back {
            let i = self.front;
            self.front += 1;
            if let Some(item) = self.entry_at(i) {
                return Some(item);
            }
        }
        None
    }
}

impl<K, V> DoubleEndedIterator for LiveIter<'_, K, V> {
    fn next_back(&mut self) -> Option<Self::Item> {
        while self.front < self.back {
            self.back -= 1;
            if let Some(item) = self.entry_at(self.back) {
                return Some(item);
            }
        }
        None
    }
}

pub struct LiveSlotIter<'a, K, V> {
    inner: LiveIter<'a, K, V>,
}

impl<'a, K, V> Iterator for LiveSlotIter<'a, K, V> {
    type Item = (usize, &'a K, &'a V);
    fn next(&mut self) -> Option<Self::Item> {
        while self.inner.front < self.inner.back {
            let i = self.inner.front;
            self.inner.front += 1;
            if let Some((k, v)) = self.inner.entry_at(i) {
                return Some((i, k, v));
            }
        }
        None
    }
}

impl<K, V> DoubleEndedIterator for LiveSlotIter<'_, K, V> {
    fn next_back(&mut self) -> Option<Self::Item> {
        while self.inner.front < self.inner.back {
            self.inner.back -= 1;
            let i = self.inner.back;
            if let Some((k, v)) = self.inner.entry_at(i) {
                return Some((i, k, v));
            }
        }
        None
    }
}

pub struct LiveKeys<'a, K, V> {
    inner: LiveIter<'a, K, V>,
}

impl<'a, K, V> Iterator for LiveKeys<'a, K, V> {
    type Item = &'a K;
    fn next(&mut self) -> Option<Self::Item> {
        match self.inner.next() {
            Some((k, _)) => Some(k),
            None => None,
        }
    }
}

impl<K, V> DoubleEndedIterator for LiveKeys<'_, K, V> {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.inner.next_back().map(|(k, _)| k)
    }
}

pub struct LiveValues<'a, K, V> {
    inner: LiveIter<'a, K, V>,
}

impl<'a, K, V> Iterator for LiveValues<'a, K, V> {
    type Item = &'a V;
    fn next(&mut self) -> Option<Self::Item> {
        match self.inner.next() {
            Some((_, v)) => Some(v),
            None => None,
        }
    }
}

impl<K, V> DoubleEndedIterator for LiveValues<'_, K, V> {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.inner.next_back().map(|(_, v)| v)
    }
}

/// The mutable twin of [`LiveIter`], reading `d.entries` at every step.
pub struct LiveIterMut<'a, K, V> {
    entries: *const *mut GcEntries<K, V>,
    len: usize,
    front: usize,
    back: usize,
    _mark: std::marker::PhantomData<&'a mut Entry<K, V>>,
}

// `entries` is the field of the `&'a mut RDict` that built the iterator,
// so the iterator holds that dict's unique borrow, and `front` / `back`
// only ever move toward each other — no index is yielded twice and the two ends
// cannot hand out the same item. That makes the raw pointer carry exactly the
// thread-safety of `slice::IterMut`, whose bounds these mirror; storing it as a
// pointer rather than a `FilterMap<slice::IterMut<_>>` is what dropped the auto
// traits the iterator used to infer.
unsafe impl<K: Send, V: Send> Send for LiveIterMut<'_, K, V> {}
unsafe impl<K: Sync, V: Sync> Sync for LiveIterMut<'_, K, V> {}

impl<'a, K, V> LiveIterMut<'a, K, V> {
    fn new(entries: *const *mut GcEntries<K, V>, len: usize) -> Self {
        Self {
            entries,
            len,
            front: 0,
            back: len,
            _mark: std::marker::PhantomData,
        }
    }

    fn entry_at(&mut self, i: usize) -> Option<(&'a K, &'a mut V)> {
        debug_assert!(i < self.len);
        let e = unsafe { &mut *entries_item_ptr(*self.entries).add(i) };
        if e.f_valid {
            Some((&e.key, &mut e.value))
        } else {
            None
        }
    }
}

impl<'a, K, V> Iterator for LiveIterMut<'a, K, V> {
    type Item = (&'a K, &'a mut V);
    fn next(&mut self) -> Option<Self::Item> {
        while self.front < self.back {
            let i = self.front;
            self.front += 1;
            if let Some(item) = self.entry_at(i) {
                return Some(item);
            }
        }
        None
    }
}

impl<K, V> DoubleEndedIterator for LiveIterMut<'_, K, V> {
    fn next_back(&mut self) -> Option<Self::Item> {
        while self.front < self.back {
            self.back -= 1;
            if let Some(item) = self.entry_at(self.back) {
                return Some(item);
            }
        }
        None
    }
}

pub struct LiveValuesMut<'a, K, V> {
    inner: LiveIterMut<'a, K, V>,
}

impl<'a, K, V> Iterator for LiveValuesMut<'a, K, V> {
    type Item = &'a mut V;
    fn next(&mut self) -> Option<Self::Item> {
        match self.inner.next() {
            Some((_, v)) => Some(v),
            None => None,
        }
    }
}

impl<K, V> DoubleEndedIterator for LiveValuesMut<'_, K, V> {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.inner.next_back().map(|(_, v)| v)
    }
}

/// A borrowed key that can be compared against a `K` without building one.
///
/// The lookup-key trait for [`ll_dict_lookup`]: `direct_compare` is
/// `checkingkey == key` with no hash gate, and `equivalent` is `d.keyeq`
/// after `entries.entry_hash(...) == hash`.
pub trait Equivalent<K: ?Sized> {
    fn equivalent(&self, key: &K) -> bool;
    fn direct_compare(&self, key: &K) -> bool;
}

/// `checkingkey == key` in `ll_dict_lookup` when ENTRIES has no
/// `no_direct_compare` (`get_ll_dict`). Pointer identity of the key word
/// for a GC-pointer key; value equality for an integer key.
pub trait DirectCompare {
    fn direct_compare(&self, key: &Self) -> bool;
}

impl DirectCompare for i64 {
    #[inline]
    fn direct_compare(&self, key: &Self) -> bool {
        *self == *key
    }
}

impl DirectCompare for u64 {
    #[inline]
    fn direct_compare(&self, key: &Self) -> bool {
        *self == *key
    }
}

impl DirectCompare for str {
    #[inline]
    fn direct_compare(&self, _key: &Self) -> bool {
        // A borrowed `str` probe shares no key word with a stored key.
        false
    }
}

impl<Q: ?Sized + Eq + DirectCompare, K: ?Sized + Borrow<Q>> Equivalent<K> for Q {
    #[inline]
    fn equivalent(&self, key: &K) -> bool {
        *self == *key.borrow()
    }
    #[inline]
    fn direct_compare(&self, key: &K) -> bool {
        DirectCompare::direct_compare(self, key.borrow())
    }
}

/// See the module docs.
///
/// `dicttable` (`rordereddict.py` `get_ll_dict`) is a `GcStruct` whose field
/// order is fixed: `num_live_items` sits at a stable offset, and extra eq/hash
/// state (`fnkeyeq` / `fnkeyhash`) is appended. `repr(C)` keeps that contract
/// across hasher instantiations — without it `RandomState` (identity-strategy
/// `RDict<IdentityKey, …>`) is laid out first and `num_live_items` moves,
/// so a shared `RDict.num_live_items` getfield reads a hasher word.
#[repr(C)]
pub struct RDict<K, V, S = RandomState> {
    /// `d.indexes`. Null before the first insert (`ll_newdict` /
    /// `ll_dict_create_initial_index`). Afterwards a power-of-two
    /// `GcArray(Signed)` (`TypedItemsBlock`). Upstream picks a
    /// byte/short/int/long element width from the entry count; one `i64`
    /// word covers every dict that fits in memory here. [`FREE`] is 0, so
    /// the zero-filled block matches the old `vec![FREE; n]`.
    /// Public so empty-storage constructors can store it the way
    /// `rordereddict.py ll_newdict` does; a helper call would residualize.
    pub(crate) indexes: *mut TypedItemsBlock,
    /// `d.entries` (`DICTENTRYARRAY`). Null is `len(d.entries) == 0`.
    /// [`Self::num_ever_used_items`] is how far a slot walk reads; the array's
    /// `length` is the allocation.
    /// Public so empty-storage constructors can store it the way
    /// `rordereddict.py ll_newdict` does; a helper call would residualize.
    pub(crate) entries: *mut GcEntries<K, V>,
    /// `d.num_live_items`.
    ///
    /// Public so `AbstractTypedStrategy.length` can read the header the way
    /// `rordereddict.rtype_len` emits `getfield(d, "num_live_items")`.
    /// A getter call would residualize.
    pub num_live_items: usize,
    /// `d.num_ever_used_items`.
    /// Public so empty-storage constructors can store it the way
    /// `rordereddict.py ll_newdict` does; a helper call would residualize.
    pub(crate) num_ever_used_items: usize,
    /// `d.resize_counter`.  Signed because upstream tests `rc <= 0` after
    /// subtracting (rordereddict.py:684).
    /// Public so empty-storage constructors can store it the way
    /// `rordereddict.py ll_newdict` does; a helper call would residualize.
    pub(crate) resize_counter: isize,
    /// Bumped whenever the entries buffer is replaced or its contents move: a
    /// reindex, a compaction, a `clear`, or a growth that reallocates.
    ///
    /// Stands in for the first two clauses of `d.paranoia`, `entries !=
    /// d.entries or indexes != d.indexes` — an identity test on the two
    /// array pointers. A probe holds a slot number, not those pointers, so
    /// the caller re-reads this counter between steps.
    /// !! A growth counts: `ll_dict_grow` hands `d.entries` a **new** array
    /// (`_overallocate_entries_len`, 745), so a probe holding a slot number
    /// across a comparison that merely *inserted* has to see the change.
    ///
    /// It is read by the *caller* — `scan_dict_key_reentrant` and setobject's
    /// three scans, which re-derive this table from the container object
    /// between steps and so can trust what they read.  See [`Self::lookup`]
    /// for why the check cannot live here.
    /// Public so empty-storage constructors can store it the way
    /// `rordereddict.py ll_newdict` does; a helper call would residualize.
    pub(crate) generation: u32,
    /// `fnkeyeq` / `fnkeyhash` on a custom `r_dict` (`get_ll_dict`).
    /// Public so `ll_newdict` custom field stores sit in the caller graph.
    pub(crate) hash_builder: S,
}

/// MiniMark-allocated by `gc_alloc_young_storage_box` with the tid from `clone_to_young_box`;
/// this impl declares the gckind only (allocation keeps that tid).
impl<K, V, S> crate::lltype::GcType for RDict<K, V, S> {
    fn type_id() -> u32 {
        u32::MAX
    }
    const SIZE: usize = 0;
}

const _: () = {
    type ZstHasher = std::hash::BuildHasherDefault<std::collections::hash_map::DefaultHasher>;
    assert!(
        std::mem::offset_of!(RDict<u8, u8, ZstHasher>, num_live_items)
            == std::mem::offset_of!(RDict<u8, u8, RandomState>, num_live_items)
    );
};

// The entries array is a GC or immortal allocation, not a Rust owner, so the
// auto traits follow `K`, `V`, and `S` the way the old `Vec<Entry>` did.
unsafe impl<K: Send, V: Send, S: Send> Send for RDict<K, V, S> {}
unsafe impl<K: Sync, V: Sync, S: Sync> Sync for RDict<K, V, S> {}

impl<K, V, S: Default> RDict<K, V, S> {
    pub fn new() -> Self {
        Self::with_hasher(S::default())
    }
}

impl<K, V, S: Default> Default for RDict<K, V, S> {
    fn default() -> Self {
        Self::new()
    }
}

/// `ll_newdict` plus `ll_no_initial_index` (`rordereddict.py`).
///
/// Field stores into an already-malloc'd `dicttable`. Empty `indexes` /
/// `entries` are null, pyre's spelling of `_ll_empty_array` length 0.
/// Hasher is a ZST for every storage family that uses this helper.
///
/// Expanded at the malloc site so the stores sit in that graph;
/// `jtransform.py rewrite_op_malloc` records them as `setfield_gc`.
/// A function call stays a separate FunDecl (Charon `monomorphize: false`).
///
/// `hash_builder` is `BuildHasherDefault<H>`, Void (`heaptracker.py`
/// `_names_without_voids`). `ll_newdict` has no hasher field.
macro_rules! rdict_ll_newdict_fields {
    ($d:expr) => {{
        let __d = $d;
        (*__d).indexes = ::std::ptr::null_mut();
        (*__d).entries = ::std::ptr::null_mut();
        (*__d).num_live_items = 0;
        (*__d).num_ever_used_items = 0;
        (*__d).resize_counter = 0;
        (*__d).generation = 0;
    }};
}
pub(crate) use rdict_ll_newdict_fields;

/// `ll_newdict` for a custom `r_dict` (`get_ll_dict`): the six
/// scalar/pointer fields plus `fnkeyeq` / `fnkeyhash`.
macro_rules! rdict_ll_newdict_custom_fields {
    ($d:expr, $callbacks:expr $(,)?) => {{
        let __d = $d;
        $crate::rordereddict::rdict_ll_newdict_fields!(__d);
        (*__d).hash_builder = $callbacks;
    }};
}
pub(crate) use rdict_ll_newdict_custom_fields;

/// `specialize_argtype(0)` (`specialize.py` `specialize_argtype`) without
/// `dont_look_inside`: Charon extracts with `monomorphize: false`, so a
/// generic `#[inline(always)]` body stays one FunDecl and the walker
/// residualizes it. The hint splits a look_inside graph per `*mut RDict`.
#[majit_macros::specialize_argtype(0)]
#[inline(always)]
pub unsafe fn rdict_ll_newdict_in_place<K, V, S: Default>(d: *mut RDict<K, V, S>) {
    unsafe {
        rdict_ll_newdict_fields!(d);
    }
}

/// `ll_newdict` for a custom `r_dict` (`rordereddict.py` `get_ll_dict`):
/// the six scalar/pointer fields plus the `fnkeyeq`/`fnkeyhash` policy
/// written into `hash_builder`.
#[majit_macros::specialize_argtype(0)]
#[inline(always)]
pub unsafe fn rdict_ll_newdict_custom_in_place<K, V>(
    d: *mut RDict<K, V, crate::dictmultiobject::ObjectKeyBuildHasher>,
    callbacks: crate::dictmultiobject::ObjectKeyBuildHasher,
) {
    unsafe {
        rdict_ll_newdict_custom_fields!(d, callbacks);
    }
}

/// `framework.py` `push_roots` of the table livevars (`d.entries`, `d.indexes`, and the table itself when it is
/// a GC object), spelled out at the call site so the enclosing root bracket erases in jitcode. Answers the slot
/// holding `d.entries`; `d.indexes` is the next slot. See [`RDict::pin_table_and_entries`].
macro_rules! pin_table_and_entries {
    ($d:expr) => {{
        let entries_slot = crate::gc_roots::pin_roots(&[
            $d.entries as crate::PyObjectRef,
            $d.indexes as crate::PyObjectRef,
        ]);
        let entries = crate::gc_roots::shadow_stack_get(entries_slot);
        if !entries.is_null() {
            crate::gc_hook::gc_store_write_barrier(entries as crate::gc_hook::GCREF);
        }
        // The table may be a stack temporary, which takes no barrier.
        let table = &*$d as *const _ as crate::gc_hook::GCREF;
        crate::gc_hook::gc_store_write_barrier_if_owned(table);
        crate::gc_roots::pin_root_if_owned(table as crate::PyObjectRef);
        entries_slot
    }};
}

/// `framework.py` `pop_roots` for the pinned `d.entries` / `d.indexes`. See
/// [`RDict::reload_table_and_entries`].
macro_rules! reload_table_and_entries {
    ($d:expr, $entries_slot:expr) => {{
        let entries_slot = $entries_slot;
        // Address identity: after erasure the slot read is the published word itself, whose pointer type
        // differs from the field's, so the comparison is on addresses.
        let entries_word = crate::gc_roots::shadow_stack_get(entries_slot);
        let indexes_word = crate::gc_roots::shadow_stack_get(entries_slot + 1);
        if !($d.entries as usize == entries_word as usize && $d.indexes as usize == indexes_word as usize)
            && !(indexes_word.is_null() && !$d.indexes.is_null())
            && !crate::gc_hook::try_gc_owns_object(&mut *$d as *mut _ as crate::gc_hook::GCREF)
        {
            $d.entries = entries_word as *mut _;
            $d.indexes = indexes_word as *mut TypedItemsBlock;
        }
    }};
}

/// Publish the live `d.entries` / `d.indexes` into an existing pin. See [`RDict::publish_table_to_pin`].
macro_rules! publish_table_to_pin {
    ($d:expr, $entries_slot:expr) => {{
        let entries_slot = $entries_slot;
        crate::gc_roots::shadow_stack_set(entries_slot, $d.entries as PyObjectRef);
        crate::gc_roots::shadow_stack_set(entries_slot + 1, $d.indexes as PyObjectRef);
    }};
}

impl<K, V, S> RDict<K, V, S> {
    /// Sized for `capacity` entries without a reindex, which is what
    /// `_ll_dict_resize_to` would have picked once they were all in
    /// (rordereddict.py).  Sizing only the entry array would leave the
    /// index table to grow from `DICT_INITSIZE`, reindexing the whole run of a
    /// strategy switch several times over.
    pub fn with_capacity_and_hasher(capacity: usize, hash_builder: S) -> Self
    where
        (K, V): GcEntriesType,
    {
        let mut d = Self::with_hasher(hash_builder);
        if capacity == 0 {
            return d;
        }
        // `_ll_malloc_entries` for the estimate `ll_newdict_size` allocates.
        let entries = alloc_entries::<K, V>(capacity);
        if crate::gc_hook::gc_alloc_failed_pending() && entries.is_null() {
            return d;
        }
        d.entries = entries;
        let mut size = DICT_INITSIZE;
        while size <= (capacity + 1) * 2 {
            size *= 2;
        }
        if !d.install_index_block(size) {
            d.entries = std::ptr::null_mut();
            return d;
        }
        d.resize_counter = (size * 2) as isize;
        d
    }

    pub fn with_hasher(hash_builder: S) -> Self {
        Self {
            indexes: std::ptr::null_mut(),
            entries: std::ptr::null_mut(),
            num_live_items: 0,
            num_ever_used_items: 0,
            resize_counter: 0,
            generation: 0,
            hash_builder,
        }
    }

    #[cfg(test)]
    #[inline]
    pub fn hash_builder(&self) -> &S {
        &self.hash_builder
    }

    /// `d.num_live_items` — the number of pairs, not the number of slots.
    ///
    /// `rordereddict.rtype_len` / `ll_dict_len` is `getfield(d, "num_live_items")`.
    #[inline]
    pub fn num_live_items(&self) -> usize {
        self.num_live_items
    }

    /// `d.num_live_items` — the number of pairs, not the number of slots.
    ///
    /// `OrderedDictRepr.rtype_len` is `hop.gendirectcall(ll_dict_len, v_dict)`.
    #[inline]
    pub fn len(&self) -> usize {
        ll_dict_len(self)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.num_live_items == 0
    }

    /// `len(d.entries)`. Null is 0.
    #[inline]
    fn allocated_len(&self) -> usize {
        entries_allocated_len(self.entries)
    }

    #[inline]
    pub(crate) fn entry_ptr(&self) -> *mut Entry<K, V> {
        entries_item_ptr(self.entries)
    }

    /// `setinteriorfield` write barrier on the entries array, and
    /// `setfield_gc` on this table. The array may be a pre-hook immortal
    /// allocation. An old table that holds a young array is remembered so
    /// the next minor greys `d.entries` (`write_barrier`).
    #[inline]
    pub(crate) fn barrier_entries(&self) {
        if !self.entries.is_null() {
            crate::gc_hook::gc_store_write_barrier(self.entries as crate::gc_hook::GCREF);
        }
        self.barrier_self();
    }

    /// `framework.py` `push_roots` around `_ll_malloc_entries`: the table
    /// and its `DICTENTRYARRAY` are ordinary GC locals. A collecting
    /// `external_malloc` must see both, and `write_barrier` must have
    /// recorded an old table that already holds a young array.
    ///
    /// A stack `RDict` is not a GC object; pinning its address would
    /// publish a host pointer as a `GCREF`. The entries array is still
    /// a GC allocation and is pinned on its own.
    /// The caller must hold a [`crate::gc_roots::RootScope`] so the
    /// pins rewind.
    ///
    /// An old `DICTENTRYARRAY` is remembered before the collecting
    /// malloc (`write_barrier` / `remember_young_pointer`): pinning an
    /// old object does not walk its children during Scanning.
    ///
    /// Answers the slot holding `d.entries`, null for an empty dict. A
    /// nursery array moves at a collection, so the caller reads it back
    /// with [`pinned_entries`] / [`Self::reload_table_and_entries`] instead
    /// of re-reading the field.
    #[inline]
    pub(crate) fn pin_table_and_entries(&self) -> usize {
        pin_table_and_entries!(self)
    }

    /// `framework.py` `pop_roots` for the pinned `d.entries` / `d.indexes`.
    ///
    /// A GC-owned table (`try_gc_owns_object`, the same predicate
    /// [`Self::pin_table_and_entries`] uses to pin the table): the collector
    /// traces `d.entries` / `d.indexes`, so the fields are already the live
    /// arrays (`ll_dict_lookup` re-reads `d.entries` from `d`). A key
    /// callback may have replaced them (`ll_dict_grow`, `ll_dict_clear`);
    /// never overwrite them from the pin.
    ///
    /// A stack table: Python code cannot reach it, so no callback can
    /// replace its arrays. Write the forwarded pinned addresses back
    /// (`framework.py` `push_roots` / `pop_roots` livevar reload).
    ///
    /// A null `d.indexes` pin beside a live `d.indexes` means a `FLAG_STORE`
    /// lookup created the first index after the pin
    /// ([`ll_dict_create_initial_index`]). [`Self::install_index_block`] left
    /// both fields current, and nothing collects between it and this reload.
    ///
    /// The equality early-out keeps the ownership query off the common path.
    /// The receiver is `&mut self` so that write is a field store, not a
    /// store through a pointer derived from `&self`.
    #[inline]
    fn reload_table_and_entries(&mut self, entries_slot: usize) {
        let entries = pinned_entries(entries_slot);
        let indexes = crate::gc_roots::shadow_stack_get(entries_slot + 1) as *mut TypedItemsBlock;
        if self.entries == entries && self.indexes == indexes {
            return;
        }
        if crate::gc_hook::try_gc_owns_object(self as *mut Self as crate::gc_hook::GCREF) {
            return;
        }
        if indexes.is_null() && !self.indexes.is_null() {
            return;
        }
        self.entries = entries;
        self.indexes = indexes;
    }

    /// Publish the live `d.entries` / `d.indexes` into an existing pin after
    /// a replacement (`ll_malloc_indexes_and_choose_lookup`) so a later
    /// collecting call forwards the new arrays.
    #[inline]
    fn publish_table_to_pin(&self, entries_slot: usize) {
        publish_table_to_pin!(self, entries_slot)
    }

    /// `ll_dict_copy` into a table that is already a GC object.
    ///
    /// Dest `DICTENTRYARRAY` is a nursery bump (`alloc_entries`). The source
    /// index malloc (`alloc_typed_items_block`) can collect; both tables stay
    /// on the shadow stack and `pop_roots` writes the forwarded source arrays
    /// back into the source table's fields. `src` is `&mut` so a stack-owned
    /// source has a mutable origin for that write-back.
    pub fn copy_from(&mut self, src: &mut Self)
    where
        K: Copy + GcRefOffsets,
        V: Copy + GcRefOffsets,
        S: Clone,
        (K, V): GcEntriesType,
    {
        let n = src.allocated_len();
        let _roots = crate::gc_roots::push_roots();
        let had_old_indexes = !self.indexes.is_null();
        let old_entries_slot = self.pin_table_and_entries();
        let src_slot = src.pin_table_and_entries();
        // `ll_dict_copy`: both replacement arrays complete before `self` is
        // published. A null index is legitimate when `src.num_live_items == 0`.
        let entries = if n == 0 {
            std::ptr::null_mut()
        } else {
            let entries = alloc_entries::<K, V>(n);
            if crate::gc_hook::gc_alloc_failed_pending() && entries.is_null() {
                self.reload_table_and_entries(old_entries_slot);
                src.reload_table_and_entries(src_slot);
                return;
            }
            unsafe {
                ll_arraycopy(
                    pinned_entries(src_slot),
                    entries,
                    0,
                    0,
                    src.num_ever_used_items,
                );
            }
            entries
        };
        let entries_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(entries as PyObjectRef);
        let fresh = src.clone_index_block();
        src.reload_table_and_entries(src_slot);
        if crate::gc_hook::gc_alloc_failed_pending() && fresh.is_null() {
            self.reload_table_and_entries(old_entries_slot);
            return;
        }
        let fresh_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(fresh as PyObjectRef);
        let hash_builder = src.hash_builder.clone();
        self.entries = crate::gc_roots::shadow_stack_get(entries_slot) as *mut GcEntries<K, V>;
        self.indexes = crate::gc_roots::shadow_stack_get(fresh_slot) as *mut TypedItemsBlock;
        self.barrier_dicttable();
        let old_indexes = if had_old_indexes {
            crate::gc_roots::shadow_stack_get(old_entries_slot + 1) as *mut TypedItemsBlock
        } else {
            std::ptr::null_mut()
        };
        unsafe { dealloc_typed_items_block(old_indexes) };
        self.indexes = crate::gc_roots::shadow_stack_get(fresh_slot) as *mut TypedItemsBlock;
        self.entries = crate::gc_roots::shadow_stack_get(entries_slot) as *mut GcEntries<K, V>;
        self.num_live_items = src.num_live_items;
        self.num_ever_used_items = src.num_ever_used_items;
        self.resize_counter = src.resize_counter;
        self.generation = self.generation.wrapping_add(1);
        self.hash_builder = hash_builder;
    }

    /// The `DICTENTRYARRAY` pointer, for a caller that must pin it across
    /// a collecting allocation before this table is itself a GC object.
    #[inline]
    pub fn entries_gc_ptr(&self) -> crate::PyObjectRef {
        self.entries as crate::PyObjectRef
    }

    /// `setfield_gc(d, 'entries')` write barrier on the dict itself, taken
    /// before `d.entries = newitems`.  The array is born young
    /// (`alloc_entries`), so an old `dicttable` box must be remembered or the
    /// next minor never reaches it.  The dict may be a stack temporary.
    #[inline]
    fn barrier_self(&self) {
        crate::gc_hook::gc_store_write_barrier_if_owned(
            self as *const Self as crate::gc_hook::GCREF,
        );
    }

    /// `setfield_gc` write barrier on this dicttable (`d.entries = …`).
    ///
    /// `ll_dict_grow` / `ll_dict_remove_deleted_items` replace `d.entries`
    /// with a newly malloc'd `DICTENTRYARRAY`. MiniMark traces that young
    /// array from an already-old dicttable only through
    /// `old_objects_pointing_to_young`, which this store must enter.
    #[inline]
    fn barrier_dicttable(&mut self) {
        let table = self as *mut Self as crate::gc_hook::GCREF;
        if crate::gc_hook::try_gc_owns_object(table) {
            crate::gc_hook::try_gc_write_barrier(table);
        } else {
            // A host table cannot enter the remembered set. The prebuilt
            // dirty bit is that store's write barrier
            // (`remember_young_pointer` / `GCFLAG_NO_HEAP_PTRS` on
            // prebuilts).
            crate::gc_roots::mark_prebuilt_roots_dirty();
        }
    }

    /// `ll_dict_grow`'s `malloc` + `rgc.ll_arraycopy` + `d.entries = newitems`.
    ///
    /// rordereddict.py `ll_dict_grow`: `rgc.ll_arraycopy(d.entries, newitems,
    /// 0, 0, len(d.entries))`. The table and old array stay on the shadow
    /// stack across `_ll_malloc_entries`; `setfield_gc` on this dicttable
    /// remembers an old table that now holds a young array.
    fn replace_entries_array(&mut self, new_allocated: usize) -> bool
    where
        K: Copy + GcRefOffsets,
        V: Copy + GcRefOffsets,
        (K, V): GcEntriesType,
    {
        let _roots = crate::gc_roots::push_roots();
        let entries_slot = self.pin_table_and_entries();
        let newitems = ll_malloc_entries::<K, V>(new_allocated as i64);
        if newitems.is_null() && crate::gc_hook::gc_alloc_failed_pending() {
            self.reload_table_and_entries(entries_slot);
            return false;
        }
        // `pop_roots` is native code; jitcode has no root stack to reload from.
        if !majit_rlib::jit::we_are_jitted() {
            self.reload_table_and_entries(entries_slot);
        }
        unsafe {
            ll_arraycopy(self.entries, newitems, 0, 0, self.allocated_len());
        }
        crate::gc_hook::gc_store_write_barrier_or_prebuilt(
            self as *mut Self as crate::gc_hook::GCREF,
        );
        self.entries = newitems;
        true
    }

    /// `AbstractTypedStrategy.copy`: clone this dicttable into a young box.
    ///
    /// `ll_dict_copy` mallocs a new index block (`alloc_typed_items_block`)
    /// which can collect. [`Self::clone_rooted`] restores a stack-owned
    /// source through `&mut self`; a GC `dstorage` box is already forwarded
    /// by the tracer. The dest box is a young nonmoving birth
    /// (`gc_alloc_young_storage_box`).
    pub fn clone_to_young_box(&mut self, tid: u32) -> *mut Self
    where
        K: Copy + GcRefOffsets + 'static,
        V: Copy + GcRefOffsets + 'static,
        S: Clone + 'static,
        (K, V): GcEntriesType,
    {
        let _roots = crate::gc_roots::push_roots();
        let cloned = self.clone_rooted();
        if crate::gc_hook::gc_alloc_failed_pending() {
            return std::ptr::null_mut();
        }
        // `ll_dict_copy` + `gct_fv_gc_malloc`: `d.entries` / `d.indexes` are
        // livevars across the dest dicttable malloc; `pop_roots` reloads them
        // into the boxed table after the birth.
        // `shadowstack.py` `push_roots` publishes both livevars first.
        let mut n = 0;
        let base = crate::gc_roots::shadow_stack_len();
        if !cloned.entries.is_null() {
            crate::gc_roots::publish_roots(&[cloned.entries as crate::pyobject::PyObjectRef]);
            n += 1;
        }
        if !cloned.indexes.is_null() {
            crate::gc_roots::publish_roots(&[cloned.indexes as crate::pyobject::PyObjectRef]);
            n += 1;
        }
        crate::gc_roots::normalize_roots(base, n);
        let entries_root = if !cloned.entries.is_null() {
            Some(base)
        } else {
            None
        };
        let indexes_root = if !cloned.indexes.is_null() {
            Some(base + n - 1)
        } else {
            None
        };
        let boxed = crate::gc_storage::gc_alloc_young_storage_box(cloned, tid);
        if boxed.is_null() {
            return boxed;
        }
        unsafe {
            if let Some(slot) = entries_root {
                (*boxed).entries = crate::gc_roots::shadow_stack_get(slot) as *mut GcEntries<K, V>;
            }
            if let Some(slot) = indexes_root {
                (*boxed).indexes = crate::gc_roots::shadow_stack_get(slot) as *mut TypedItemsBlock;
            }
            if entries_root.is_some() || indexes_root.is_some() {
                (*boxed).barrier_dicttable();
            }
        }
        boxed
    }

    /// The `entries` field slot, one GcRef (`d.entries`).
    #[inline]
    pub fn entries_slot(&mut self) -> *mut crate::gc_hook::GCREF {
        &raw mut self.entries as *mut crate::gc_hook::GCREF
    }

    /// The `indexes` field slot, one GcRef (`d.indexes`).
    #[inline]
    pub fn indexes_slot(&mut self) -> *mut crate::gc_hook::GCREF {
        &raw mut self.indexes as *mut crate::gc_hook::GCREF
    }

    /// Forward `d.indexes` when the collector owns the block. The words are
    /// probe slots, not GC pointers, so marking the array is the whole visit.
    /// Null (no table yet) and the std-alloc fallback are not slots.
    pub fn visit_indexes(&mut self, visitor: &mut dyn FnMut(*mut crate::gc_hook::GCREF)) {
        if self.indexes.is_null() {
            return;
        }
        if crate::gc_hook::try_gc_owns_object(self.indexes as crate::gc_hook::GCREF) {
            visitor(self.indexes_slot());
        }
    }

    /// `lltype.malloc(DICTINDEX.TO, n, zero=True)` of
    /// `ll_malloc_indexes_and_choose_lookup`: `new_array_clear` in a trace.
    fn alloc_index_block(n: usize) -> *mut TypedItemsBlock {
        unsafe { crate::listobject::int_ll_newlist_clear(n as i64) }
    }

    /// Install a zeroed probe table, then release the previous one.
    /// `ll_malloc_indexes_and_choose_lookup` allocates before the old
    /// array becomes unreachable.
    ///
    /// Pin the live index block in the caller's `push_roots` scope
    /// (`IntArray::pin_block`). `install_index_block`'s pin ends when
    /// that helper returns; a stack-local dict has no `visit_indexes`
    /// owner until `gc_alloc_storage_box`.
    pub fn pin_indexes(&self) -> usize {
        let slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(self.indexes as PyObjectRef);
        slot
    }

    /// Refresh a [`Self::pin_indexes`] slot after a reindex replaced the block.
    pub fn reload_indexes_root(&self, slot: usize) {
        crate::gc_roots::shadow_stack_set(slot, self.indexes as PyObjectRef);
    }

    /// Read a stack-local dict's `entries` / `indexes` back from the slots
    /// that hold them across a collection point (`shadowstack.py`
    /// `expand_pop_roots`). A stack `RDict` is not a GC object, so the
    /// collector updates only the published slots.
    pub fn restore_from_roots(&mut self, entries_slot: usize, indexes_slot: usize) {
        self.entries = crate::gc_roots::shadow_stack_get(entries_slot) as *mut GcEntries<K, V>;
        self.indexes = crate::gc_roots::shadow_stack_get(indexes_slot) as *mut TypedItemsBlock;
    }

    /// `alloc_typed_items_block` may return a movable nursery block. Until
    /// `self.indexes` holds it, `visit_indexes` cannot forward it, and
    /// `dealloc_typed_items_block` on the outgoing table is a safepoint
    /// (`IntArray::pin_block`).
    fn install_index_block(&mut self, new_size: usize) -> bool {
        let _roots = crate::gc_roots::push_roots();
        let had_old_indexes = !self.indexes.is_null();
        let entries_slot = self.pin_table_and_entries();
        let fresh = Self::alloc_index_block(new_size);
        if fresh.is_null() && crate::gc_hook::gc_alloc_failed_pending() {
            self.reload_table_and_entries(entries_slot);
            return false;
        }
        let slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(fresh as PyObjectRef);
        // `ll_malloc_indexes_and_choose_lookup`: `d.indexes = newindexes`
        // is a GC-pointer store even though the array's items are scalars.
        // The allocation may have consumed the earlier remembered-set entry.
        crate::gc_hook::gc_store_write_barrier_or_prebuilt(
            self as *mut Self as crate::gc_hook::GCREF,
        );
        self.entries = crate::gc_roots::shadow_stack_get(entries_slot) as *mut GcEntries<K, V>;
        self.indexes = crate::gc_roots::shadow_stack_get(slot) as *mut TypedItemsBlock;
        if had_old_indexes {
            let old = crate::gc_roots::shadow_stack_get(entries_slot + 1) as *mut TypedItemsBlock;
            unsafe { dealloc_typed_items_block(old) };
            self.indexes = crate::gc_roots::shadow_stack_get(slot) as *mut TypedItemsBlock;
            self.entries = crate::gc_roots::shadow_stack_get(entries_slot) as *mut GcEntries<K, V>;
        }
        true
    }

    fn release_index_block(&mut self) {
        let _roots = crate::gc_roots::push_roots();
        let old = self.indexes;
        let old_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(old as PyObjectRef);
        self.indexes = std::ptr::null_mut();
        let old = crate::gc_roots::shadow_stack_get(old_slot) as *mut TypedItemsBlock;
        unsafe { dealloc_typed_items_block(old) };
    }

    /// `ll_dict_copy`'s `newindexes = malloc(INDEXES, n)` then `ll_arraycopy`.
    ///
    /// `alloc_typed_items_block` can collect. The copy reads the forwarded
    /// `d.indexes` livevar from its shadow-stack slot; `&mut self` is the
    /// mutable origin for writing that address back with
    /// [`Self::reload_table_and_entries`].
    fn clone_index_block(&mut self) -> *mut TypedItemsBlock {
        if self.indexes.is_null() {
            return std::ptr::null_mut();
        }
        let _roots = crate::gc_roots::push_roots();
        let entries_slot = self.pin_table_and_entries();
        let n = unsafe { typed_items_block_capacity(self.indexes) };
        let fresh = Self::alloc_index_block(n);
        // `ll_dict_copy`: `pop_roots` writes forwarded `d.entries` /
        // `d.indexes` back into a stack-owned source.
        self.reload_table_and_entries(entries_slot);
        if crate::gc_hook::gc_alloc_failed_pending() && fresh.is_null() {
            return std::ptr::null_mut();
        }
        // `ll_dict_copy`: `rgc.ll_arraycopy(indexes, newindexes, 0, 0, n)`.
        let indexes = crate::gc_roots::shadow_stack_get(entries_slot + 1) as *mut TypedItemsBlock;
        unsafe { ll_arraycopy_int_items_block(indexes, fresh, 0, 0, n as i64) };
        fresh
    }

    /// Probe-slot words, for tests that used to walk `indexes.iter()`.
    #[cfg(test)]
    fn index_words(&self) -> Vec<u32> {
        (0..self.index_len()).map(|i| self.index_at(i)).collect()
    }

    /// `ll_valid_from_flag` (`entries[i].f_valid`).
    #[inline]
    fn entry_valid(&self, slot: usize) -> bool {
        unsafe { (*self.entry_ptr().add(slot)).f_valid }
    }

    /// `ll_dict_getitem`'s `d.entries[index].value`: one interior-field read.
    ///
    /// # Safety
    /// `slot` must be below `num_ever_used_items`, `entries` must be allocated
    /// for it, and the slot must be live (`f_valid`).
    #[inline]
    pub(crate) unsafe fn value_at(&self, slot: usize) -> V
    where
        V: Copy,
    {
        unsafe { (*self.entry_ptr().add(slot)).value }
    }

    /// `entries[i].f_hash`: one interior-field read of the entries array.
    #[inline]
    fn hash_at(&self, slot: usize) -> u64 {
        unsafe { (*self.entry_ptr().add(slot)).f_hash }
    }

    /// `entries[i].key`: one interior-field read of the entries array.
    #[inline]
    fn key_at(&self, slot: usize) -> K
    where
        K: Copy,
    {
        unsafe { (*self.entry_ptr().add(slot)).key }
    }

    /// `ll_mark_deleted_in_flag`, then `must_clear_key` / `must_clear_value`
    /// (`_ll_dict_del_entry`): `f_valid = False` and the key and value are
    /// reset to [`EntryDummy::dummy`]. Each is an interior-field write, as in
    /// [`Self::set_slot_value`].
    #[inline]
    fn mark_deleted(&mut self, slot: usize) -> (K, V)
    where
        K: EntryDummy + Copy,
        V: EntryDummy + Copy,
    {
        self.barrier_entries();
        unsafe {
            let key = (*self.entry_ptr().add(slot)).key;
            let value = (*self.entry_ptr().add(slot)).value;
            (*self.entry_ptr().add(slot)).f_valid = false;
            (*self.entry_ptr().add(slot)).key = K::dummy();
            (*self.entry_ptr().add(slot)).value = V::dummy();
            (*self.entry_ptr().add(slot)).f_hash = 0;
            (key, value)
        }
    }

    /// `ll_dict_lookup`'s `indexes[intmask(i)]` on the `DICTINDEX_LONG`
    /// `GcArray` behind `d.indexes` (`getarrayitem_gc`). [`FREE`],
    /// [`DELETED`], and `slot + VALID_OFFSET` all fit in `u32`.
    #[inline]
    pub fn index_at(&self, i: usize) -> u32 {
        debug_assert!(i < self.index_len());
        unsafe { *(typed_items_block_items_base(self.indexes) as *const i64).add(i) as u32 }
    }

    /// `_ll_write_indexes`: `indexes[i] = rffi.cast(T, value)` on the
    /// `DICTINDEX_LONG` `GcArray` (`setarrayitem_gc`).
    #[inline]
    pub fn set_index_at(&mut self, i: usize, value: u32) {
        debug_assert!(i < self.index_len());
        unsafe {
            *(typed_items_block_items_base(self.indexes) as *mut i64).add(i) = i64::from(value)
        };
    }

    /// The first live slot at or after `from`, which is `_ll_dictnext`'s scan
    /// (rordereddict.py): "while i < num_ever_used_items: if
    /// entries.valid(i)".  A cursor stays valid across an unrelated delete
    /// because nothing renumbers; it goes stale only when [`Self::generation`]
    /// moves.
    ///
    /// The scan is [`ll_dictnext`]'s.
    #[inline]
    pub fn next_valid_slot(&self, from: usize) -> Option<usize> {
        let slot = ll_dictnext(self, from);
        if slot < 0 { None } else { Some(slot as usize) }
    }

    /// [`Self::next_valid_slot`] descending: the last live slot strictly below
    /// `before`, which is `ll_dictiter_reversed`'s walk.  A fresh reverse walk
    /// starts at `usize::MAX`.
    ///
    /// The scan is [`ll_dictprev`]'s.
    #[inline]
    pub fn prev_valid_slot(&self, before: usize) -> Option<usize> {
        let slot = ll_dictprev(self, before);
        if slot < 0 { None } else { Some(slot as usize) }
    }

    /// `d.num_ever_used_items` — one past the highest slot ever filled, and so
    /// the bound of a slot walk.  Dead slots below it have `f_valid` false.
    #[inline]
    /// `_ll_dictnext` (rordereddict.py) — the entry at or after `from`,
    /// paired with the slot holding it.
    pub fn next_entry(&self, from: usize) -> Option<(usize, &K, &V)> {
        let slot = self.next_valid_slot(from)?;
        if !self.entry_valid(slot) {
            return None;
        }
        unsafe {
            let e = self.entry_ptr().add(slot);
            Some((slot, &(*e).key, &(*e).value))
        }
    }

    pub fn entry_slots(&self) -> usize {
        self.num_ever_used_items
    }

    /// Length of the probe table. A host `usize`, copied out before a
    /// callback so a later [`Self::from_preserved_slots`] does not read
    /// `self` again.
    pub fn index_len(&self) -> usize {
        unsafe { typed_items_block_capacity(self.indexes) }
    }

    #[inline]
    pub fn is_valid_slot(&self, slot: usize) -> bool {
        slot < self.num_ever_used_items && self.entry_valid(slot)
    }

    /// Changes whenever a compaction or reindex moves entries; see the field.
    #[inline]
    pub fn generation(&self) -> u32 {
        self.generation
    }

    pub fn capacity(&self) -> usize {
        self.allocated_len()
    }

    /// `ll_dict_clear`. The old array is left to the collector (`_ll_free_entries`
    /// is a no-op); the dict holds the empty (null) array.
    pub fn clear(&mut self) {
        if self.num_ever_used_items == 0 {
            return;
        }
        self.entries = std::ptr::null_mut();
        // "we can't remove the index here, because it is possible that crazy
        // Python code calls d.clear() from the method __eq__() called from
        // ll_dict_lookup(d).  Instead, stick to the rule that once a dictionary
        // has got an index, it will always have one."
        // `ll_dict_clear` resets `num_live_items` and `num_ever_used_items`
        // after `ll_malloc_indexes_and_choose_lookup`.
        if !self.install_index_block(DICT_INITSIZE) {
            return;
        }
        self.num_live_items = 0;
        self.num_ever_used_items = 0;
        self.resize_counter = (DICT_INITSIZE * 2) as isize;
        self.generation = self.generation.wrapping_add(1);
    }

    #[inline]
    pub fn get_slot(&self, slot: usize) -> Option<(&K, &V)> {
        if slot >= self.num_ever_used_items {
            return None;
        }
        if !self.entry_valid(slot) {
            return None;
        }
        // The entry address stays inside this body, as in
        // [`Self::set_slot_value`].
        unsafe {
            let e = self.entry_ptr().add(slot);
            Some((&(*e).key, &(*e).value))
        }
    }

    /// `entries[i].key` without building the `(key, value)` pair.
    pub fn slot_key(&self, slot: usize) -> Option<&K> {
        if slot >= self.num_ever_used_items || !self.entry_valid(slot) {
            return None;
        }
        Some(unsafe { &(*self.entry_ptr().add(slot)).key })
    }

    /// `entries.entry_hash(d, i)` / `ll_hash_from_cache` (`rordereddict.py`).
    pub fn slot_hash(&self, slot: usize) -> Option<u64> {
        if slot >= self.num_ever_used_items || !self.entry_valid(slot) {
            return None;
        }
        Some(self.hash_at(slot))
    }

    #[inline]
    pub fn get_slot_mut(&mut self, slot: usize) -> Option<(&K, &mut V)> {
        if slot >= self.num_ever_used_items {
            return None;
        }
        if !self.entry_valid(slot) {
            return None;
        }
        // The barrier runs before the reference is handed out; the caller
        // stores immediately.
        self.barrier_entries();
        unsafe {
            let e = self.entry_ptr().add(slot);
            Some((&(*e).key, &mut (*e).value))
        }
    }

    /// `ll_get_value`: `d.entries[i].value`. Same shape as [`Self::entry_valid`].
    #[inline]
    pub fn slot_value(&self, slot: usize) -> V
    where
        V: Copy,
    {
        unsafe { (*self.entry_ptr().add(slot)).value }
    }

    /// `d.entries[i].value = value`: one interior-field write of the entries
    /// array. The caller already proved `slot`. Only a value that holds a GC
    /// reference takes the barrier (`framework.py` `gct_setfield` via
    /// `transform_generic_set`); a `()` value stores nothing.
    ///
    /// The entry address stays inside this body. `bhimpl_inline_call_*` runs
    /// a callee through its native address, so an entry reference returned by
    /// a call is a raw address there and not the `{ptr, index}` pair of
    /// `InteriorPtrRepr`.
    pub fn set_slot_value(&mut self, slot: usize, value: V)
    where
        V: GcRefOffsets,
    {
        if V::NEEDS_WRITE_BARRIER {
            self.barrier_entries();
        }
        unsafe { (*self.entry_ptr().add(slot)).value = value };
    }

    pub fn iter(&self) -> LiveIter<'_, K, V> {
        LiveIter::new(&self.entries, self.num_ever_used_items)
    }

    /// Pairs with their slot numbers, for a caller that must name an entry
    /// again after the walk.
    pub fn iter_slots(&self) -> LiveSlotIter<'_, K, V> {
        LiveSlotIter {
            inner: LiveIter::new(&self.entries, self.num_ever_used_items),
        }
    }

    pub fn iter_mut(&mut self) -> LiveIterMut<'_, K, V> {
        self.barrier_entries();
        LiveIterMut::new(&self.entries, self.num_ever_used_items)
    }

    pub fn keys(&self) -> LiveKeys<'_, K, V> {
        LiveKeys {
            inner: LiveIter::new(&self.entries, self.num_ever_used_items),
        }
    }

    pub fn values(&self) -> LiveValues<'_, K, V> {
        LiveValues {
            inner: LiveIter::new(&self.entries, self.num_ever_used_items),
        }
    }

    pub fn values_mut(&mut self) -> LiveValuesMut<'_, K, V> {
        LiveValuesMut {
            inner: self.iter_mut(),
        }
    }

    /// [`iter_mut`](Self::iter_mut) for a GC walk that updates references in
    /// place during a collection. Takes no write barrier; a mutator store
    /// goes through `iter_mut`. `get_ll_dict`'s `DICTENTRYARRAY`
    /// (`rordereddict.py`) is traced by its physical array length, independently
    /// of the table's counters. In `ll_dict_clear`, `entries` is already the
    /// empty array when the index allocation collects, but
    /// `num_ever_used_items` has not yet been reset. Unused physical slots are
    /// zero-filled invalid entries (`_ll_malloc_entries`).
    pub fn iter_mut_for_trace(&mut self) -> LiveIterMut<'_, K, V> {
        LiveIterMut::new(&self.entries, self.allocated_len())
    }

    /// [`values_mut`](Self::values_mut) for a GC walk; see
    /// [`iter_mut_for_trace`](Self::iter_mut_for_trace).
    pub fn values_mut_for_trace(&mut self) -> LiveValuesMut<'_, K, V> {
        LiveValuesMut {
            inner: self.iter_mut_for_trace(),
        }
    }

    /// The slot the next insert will fill, i.e. `d.num_ever_used_items`.
    #[inline]
    fn next_slot(&self) -> u32 {
        self.num_ever_used_items as u32
    }

    #[inline]
    pub fn probe_next(i: usize, perturb: u64, mask: usize) -> usize {
        // `i = (i << 2) + i + perturb + 1` on r_uint (rordereddict.py:1104).
        (i.wrapping_shl(2))
            .wrapping_add(i)
            .wrapping_add(perturb as usize)
            .wrapping_add(1)
            & mask
    }
}

/// `ll_call_lookup_function` `look_inside_iff`: `jit.isvirtual(d)`.
fn rdict_lookup_iff<K, V, S, Q>(d: &RDict<K, V, S>, _hash: u64, _key: Q) -> bool {
    majit_rlib::jit::isvirtual(d)
}

/// `ll_dict_lookup` `look_inside_iff`: `jit.isvirtual(d) and jit.isconstant(key)`.
fn rdict_dict_lookup_iff<K, V, S, Q>(d: &RDict<K, V, S>, _hash: u64, key: Q) -> bool {
    majit_rlib::jit::isvirtual(d) && majit_rlib::jit::isconstant(&key)
}

/// `_ll_dict_setitem_lookup_done` `look_inside_iff`:
/// `jit.isvirtual(d) and jit.isconstant(key)`.
fn rdict_setitem_lookup_done_iff<K, V, S>(
    d: &mut RDict<K, V, S>,
    _hash: u64,
    _i: isize,
    key: K,
    _value: V,
) -> bool {
    majit_rlib::jit::isvirtual(d) && majit_rlib::jit::isconstant(&key)
}

/// `_ll_dict_del` `look_inside_iff`: `jit.isvirtual(d) and jit.isconstant(i)`.
fn rdict_del_iff<K, V, S>(d: &mut RDict<K, V, S>, _hash: u64, i: usize) -> bool {
    majit_rlib::jit::isvirtual(d) && majit_rlib::jit::isconstant(&i)
}

/// `ll_dict_grow` / `_ll_dictnext` `look_inside_iff`: `jit.isvirtual(d)`.
fn rdict_isvirtual<K, V, S>(d: &RDict<K, V, S>) -> bool {
    majit_rlib::jit::isvirtual(d)
}

fn rdict_isvirtual_mut<K, V, S>(d: &mut RDict<K, V, S>) -> bool {
    majit_rlib::jit::isvirtual(d)
}

/// `ll_dict_lookup`. The live entry index of `key`, or `-1` when it is absent.
///
/// A [`FLAG_STORE`] miss also claims the index slot the new entry goes into:
/// the first [`DELETED`] one seen, else the [`FREE`] one that ended the probe,
/// is written with `num_ever_used_items + VALID_OFFSET`. The caller must then
/// run [`ll_dict_setitem_lookup_done`] with the answer; until it does, the
/// index names an entry that does not exist. The claim follows the last key
/// comparison, so no user code runs while it is outstanding.
///
/// A table without an index answers `-1` and claims nothing;
/// [`ll_dict_lookup_store`] creates the index before it probes. So this
/// function allocates nothing and a caller keeps its unrooted pointers.
///
/// look_inside_iff(isvirtual(d) and isconstant(key)) (`ll_dict_lookup`).
/// `rlib/jit.py` moves `oopspec` onto the trampoline so a virtual dict
/// with a constant key inlines the probe and a residual call is
/// `OS_DICT_LOOKUP`.
///
/// # Safety
/// `d` must point to a live table. With [`FLAG_STORE`] it must be derived from
/// a `&mut`; [`FLAG_LOOKUP`] writes nothing through it.
#[majit_macros::unroll_safe]
pub unsafe fn ll_dict_lookup_orig<K, V, S, Q>(
    d: *mut RDict<K, V, S>,
    hash: u64,
    key: &Q,
    flag: i64,
) -> isize
where
    K: Hash + Eq + Copy + EntryDummy + GcRefOffsets,
    V: Copy + EntryDummy + GcRefOffsets,
    S: BuildHasher,
    (K, V): GcEntriesType,
    Q: Equivalent<K> + ?Sized,
{
    let table = unsafe { &*d };
    let n = table.index_len();
    if n == 0 {
        return -1;
    }
    let mask = n - 1;
    let mut i = (hash as usize) & mask;
    let mut perturb = hash;
    let mut deletedslot: isize = -1;
    loop {
        let index = table.index_at(i);
        if index == FREE {
            if flag == FLAG_STORE {
                if deletedslot == -1 {
                    deletedslot = i as isize;
                }
                let claim = table.next_slot() + VALID_OFFSET;
                unsafe { (*d).set_index_at(deletedslot as usize, claim) };
            }
            return -1;
        }
        if index >= VALID_OFFSET {
            let slot = (index - VALID_OFFSET) as usize;
            if slot < table.num_ever_used_items && table.entry_valid(slot) {
                if key.direct_compare(&table.key_at(slot)) {
                    return slot as isize;
                }
                if table.hash_at(slot) == hash && key.equivalent(&table.key_at(slot)) {
                    return slot as isize;
                }
            }
        } else if deletedslot == -1 {
            deletedslot = i as isize;
        }
        i = RDict::<K, V, S>::probe_next(i, perturb, mask);
        perturb >>= PERTURB_SHIFT;
    }
}

/// # Safety
/// Same as [`ll_dict_lookup_orig`].
#[inline(never)]
#[majit_macros::dont_look_inside]
#[majit_macros::oopspec("ordereddict.lookup(d, key, hash, flag)")]
pub unsafe fn ll_dict_lookup_trampoline<K, V, S, Q>(
    d: *mut RDict<K, V, S>,
    key: &Q,
    hash: u64,
    flag: i64,
) -> isize
where
    K: Hash + Eq + Copy + EntryDummy + GcRefOffsets,
    V: Copy + EntryDummy + GcRefOffsets,
    S: BuildHasher,
    (K, V): GcEntriesType,
    Q: Equivalent<K> + ?Sized,
{
    unsafe { ll_dict_lookup_orig(d, hash, key, flag) }
}

/// `ll_call_lookup_function(d, key, hash, FLAG_LOOKUP)`.
/// Outer look_inside_iff(isvirtual(d)); inner `ll_dict_lookup`
/// look_inside_iff(isvirtual(d) and isconstant(key)).
///
/// # Safety
/// Same as [`ll_dict_lookup_orig`].
pub unsafe fn ll_dict_lookup<K, V, S, Q>(d: *mut RDict<K, V, S>, hash: u64, key: &Q) -> isize
where
    K: Hash + Eq + Copy + EntryDummy + GcRefOffsets,
    V: Copy + EntryDummy + GcRefOffsets,
    S: BuildHasher,
    (K, V): GcEntriesType,
    Q: Equivalent<K> + ?Sized,
{
    if !majit_rlib::jit::we_are_jitted() || rdict_lookup_iff(unsafe { &*d }, hash, key) {
        if !majit_rlib::jit::we_are_jitted() || rdict_dict_lookup_iff(unsafe { &*d }, hash, key) {
            unsafe { ll_dict_lookup_orig(d, hash, key, FLAG_LOOKUP) }
        } else {
            unsafe { ll_dict_lookup_trampoline(d, key, hash, FLAG_LOOKUP) }
        }
    } else {
        unsafe { ll_dict_lookup_trampoline(d, key, hash, FLAG_LOOKUP) }
    }
}

/// `ll_dict_create_initial_index` (`rordereddict.py`): the index of a table
/// that has none yet. `false` when the index block cannot be allocated.
///
/// `look_inside_iff(isvirtual(d))`, distinct from `ll_dict_reindex`.
pub fn ll_dict_create_initial_index<K, V, S>(d: &mut RDict<K, V, S>) -> bool
where
    K: Copy + EntryDummy + GcRefOffsets,
    V: Copy + EntryDummy + GcRefOffsets,
    (K, V): GcEntriesType,
{
    if !majit_rlib::jit::we_are_jitted() || rdict_isvirtual_mut(d) {
        ll_dict_create_initial_index_orig(d)
    } else {
        ll_dict_create_initial_index_trampoline(d)
    }
}

/// `look_inside_iff` trampoline calls orig (`rlib/jit.py`).
fn ll_dict_create_initial_index_orig<K, V, S>(d: &mut RDict<K, V, S>) -> bool
where
    K: Copy + EntryDummy + GcRefOffsets,
    V: Copy + EntryDummy + GcRefOffsets,
    (K, V): GcEntriesType,
{
    if d.num_live_items != 0 {
        return ll_dict_rehash_after_translation(d);
    }
    if !d.install_index_block(DICT_INITSIZE) {
        return false;
    }
    d.resize_counter = (DICT_INITSIZE * 2) as isize;
    d.generation = d.generation.wrapping_add(1);
    true
}

/// `ll_dict_rehash_after_translation`: index a table that already holds items.
#[inline(never)]
#[majit_macros::dont_look_inside]
fn ll_dict_rehash_after_translation<K, V, S>(d: &mut RDict<K, V, S>) -> bool
where
    K: Copy + EntryDummy + GcRefOffsets,
    V: Copy + EntryDummy + GcRefOffsets,
    (K, V): GcEntriesType,
{
    let mut new_size = DICT_INITSIZE;
    while new_size * 2 <= d.num_live_items * 3 {
        new_size *= 2;
    }
    d.reindex(new_size)
}

#[inline(never)]
#[majit_macros::dont_look_inside]
pub fn ll_dict_create_initial_index_trampoline<K, V, S>(d: &mut RDict<K, V, S>) -> bool
where
    K: Copy + EntryDummy + GcRefOffsets,
    V: Copy + EntryDummy + GcRefOffsets,
    (K, V): GcEntriesType,
{
    ll_dict_create_initial_index_orig(d)
}

/// `ll_call_lookup_function` for a store: a table without an index
/// (`FUNC_MUST_REINDEX`) gets [`ll_dict_create_initial_index`] and the lookup
/// is retried. That allocates, so the caller roots the table, the key and the
/// value. The new index is empty: the retry ends on its first slot and never
/// reads `key` again. When the allocation fails there is no index and no claim.
///
/// The lookup itself is `ll_dict_lookup`
/// look_inside_iff(isvirtual(d) and isconstant(key)).
///
/// It is a function of its own because the root-bracket analysis reads a call
/// graph, not the value of `flag`: an allocation in [`ll_dict_lookup_orig`]
/// would make every plain lookup a collecting call.
///
/// # Safety
/// `d` must be derived from a `&mut` to a live table.
#[majit_macros::unroll_safe]
pub unsafe fn ll_dict_lookup_store_orig<K, V, S, Q>(
    d: *mut RDict<K, V, S>,
    hash: u64,
    key: &Q,
) -> isize
where
    K: Hash + Eq + Copy + EntryDummy + GcRefOffsets,
    V: Copy + EntryDummy + GcRefOffsets,
    S: BuildHasher,
    (K, V): GcEntriesType,
    Q: Equivalent<K> + ?Sized,
{
    if unsafe { (*d).index_len() } == 0 && !ll_dict_create_initial_index(unsafe { &mut *d }) {
        return -1;
    }
    if !majit_rlib::jit::we_are_jitted() || rdict_dict_lookup_iff(unsafe { &*d }, hash, key) {
        unsafe { ll_dict_lookup_orig(d, hash, key, FLAG_STORE) }
    } else {
        unsafe { ll_dict_lookup_trampoline(d, key, hash, FLAG_STORE) }
    }
}

/// `flag` is [`FLAG_STORE`]; the optimizer reads it off the residual call.
///
/// # Safety
/// Same as [`ll_dict_lookup_store_orig`].
#[inline(never)]
#[majit_macros::dont_look_inside]
#[majit_macros::oopspec("ordereddict.lookup(d, key, hash, flag)")]
pub unsafe fn ll_dict_lookup_store_trampoline<K, V, S, Q>(
    d: *mut RDict<K, V, S>,
    key: &Q,
    hash: u64,
    flag: i64,
) -> isize
where
    K: Hash + Eq + Copy + EntryDummy + GcRefOffsets,
    V: Copy + EntryDummy + GcRefOffsets,
    S: BuildHasher,
    (K, V): GcEntriesType,
    Q: Equivalent<K> + ?Sized,
{
    debug_assert_eq!(flag, FLAG_STORE);
    unsafe { ll_dict_lookup_store_orig(d, hash, key) }
}

/// `ll_call_lookup_function(d, key, hash, FLAG_STORE)`.
/// look_inside_iff(isvirtual(d)).
///
/// # Safety
/// Same as [`ll_dict_lookup_store_orig`].
pub unsafe fn ll_dict_lookup_store<K, V, S, Q>(d: *mut RDict<K, V, S>, hash: u64, key: &Q) -> isize
where
    K: Hash + Eq + Copy + EntryDummy + GcRefOffsets,
    V: Copy + EntryDummy + GcRefOffsets,
    S: BuildHasher,
    (K, V): GcEntriesType,
    Q: Equivalent<K> + ?Sized,
{
    if !majit_rlib::jit::we_are_jitted() || rdict_lookup_iff(unsafe { &*d }, hash, key) {
        unsafe { ll_dict_lookup_store_orig(d, hash, key) }
    } else {
        unsafe { ll_dict_lookup_store_trampoline(d, key, hash, FLAG_STORE) }
    }
}

/// `ll_dict_len` (`rordereddict.py`): `return d.num_live_items`.
///
/// `OrderedDictRepr.rtype_len` is `hop.gendirectcall(ll_dict_len, v_dict)`.
/// `AbstractTypedStrategy.length` records this field.
pub fn ll_dict_len<K, V, S>(d: &RDict<K, V, S>) -> usize {
    d.num_live_items
}

/// `_ll_dictnext`. Next live slot at or after `from`, or `-1`.
/// look_inside_iff(isvirtual(d)).
pub fn ll_dictnext<K, V, S>(d: &RDict<K, V, S>, from: usize) -> isize {
    if !majit_rlib::jit::we_are_jitted() || rdict_isvirtual(d) {
        ll_dictnext_orig(d, from)
    } else {
        ll_dictnext_trampoline(d, from)
    }
}

/// `_ll_dictnext` (`rordereddict.py`). `look_inside_iff` (`jit.py`)
/// applies `unroll_safe` on the orig.
#[majit_macros::unroll_safe]
fn ll_dictnext_orig<K, V, S>(d: &RDict<K, V, S>, from: usize) -> isize {
    let mut i = from;
    while i < d.num_ever_used_items {
        if d.entry_valid(i) {
            return i as isize;
        }
        i += 1;
    }
    -1
}

#[inline(never)]
#[majit_macros::dont_look_inside]
pub fn ll_dictnext_trampoline<K, V, S>(d: &RDict<K, V, S>, from: usize) -> isize {
    ll_dictnext_orig(d, from)
}

/// `_ll_dictnext_reversed` (`rordereddict.py`). Last live slot strictly
/// below `before`, or `-1`. No `look_inside_iff` / `unroll_safe`:
/// `JitPolicy.look_inside_graph` residualizes the loop.
pub fn ll_dictprev<K, V, S>(d: &RDict<K, V, S>, before: usize) -> isize {
    ll_dictprev_orig(d, before)
}

/// [3.15-spec] A cursor above `num_ever_used_items` is clamped and the walk
/// continues into whatever the table holds now; `_ll_dictnext_reversed`
/// (`rordereddict.py`, PyPy issue 5596) stops there instead.  The
/// observable difference: after `clear` and a refill below the cursor,
/// `dictreviter_iter_lock_held` keeps walking and raises "dictionary keys
/// changed during iteration" once its count runs out
/// (`test_dict.test_reversed_dict_keys_changed_during_iteration`), which
/// the clamp reproduces through the `startlen` check in
/// `dict_iter_descr_next`; stopping would end the iteration silently.
fn ll_dictprev_orig<K, V, S>(d: &RDict<K, V, S>, before: usize) -> isize {
    let mut i = before.min(d.num_ever_used_items);
    while i > 0 {
        i -= 1;
        if d.entry_valid(i) {
            return i as isize;
        }
    }
    -1
}

/// `ll_dict_contains`. look_inside_iff(isvirtual(d)).
pub fn ll_dict_contains<K, V, S, Q>(d: &RDict<K, V, S>, hash: u64, key: &Q) -> bool
where
    K: Hash + Eq + Copy + EntryDummy + GcRefOffsets,
    V: Copy + EntryDummy + GcRefOffsets,
    S: BuildHasher,
    (K, V): GcEntriesType,
    Q: Equivalent<K> + ?Sized,
{
    if !majit_rlib::jit::we_are_jitted() || rdict_lookup_iff(d, hash, key) {
        unsafe {
            ll_dict_lookup_orig(
                d as *const RDict<K, V, S> as *mut RDict<K, V, S>,
                hash,
                key,
                FLAG_LOOKUP,
            ) >= 0
        }
    } else {
        ll_dict_contains_trampoline(d, hash, key)
    }
}

#[inline(never)]
#[majit_macros::dont_look_inside]
pub fn ll_dict_contains_trampoline<K, V, S, Q>(d: &RDict<K, V, S>, hash: u64, key: &Q) -> bool
where
    K: Hash + Eq + Copy + EntryDummy + GcRefOffsets,
    V: Copy + EntryDummy + GcRefOffsets,
    S: BuildHasher,
    (K, V): GcEntriesType,
    Q: Equivalent<K> + ?Sized,
{
    unsafe {
        ll_dict_lookup_orig(
            d as *const RDict<K, V, S> as *mut RDict<K, V, S>,
            hash,
            key,
            FLAG_LOOKUP,
        ) >= 0
    }
}

/// `d.keyhash` / `fnkeyhash` (`rordereddict.py`). Looked inside like the
/// per-type `fnkeyhash`; `IntDictStrategy` is `ll_hash_int` (`rint.py`)
/// via `IntKeyHasher::write_i64` / `finish`. A std hasher body Charon
/// does not extract (`RandomState` / SipHasher) stays a residual call.
#[inline(never)]
// Of the key types here, only an rstr key stores anything: the `STR.hash`
// memo, where a stale zero costs a second digest and nothing else.
#[majit_macros::no_random_effects_on_gcobjs]
pub fn ll_dict_hash_of<K, V, S, Q>(d: &RDict<K, V, S>, key: Q) -> u64
where
    K: Hash + Eq + Copy + EntryDummy + GcRefOffsets,
    V: Copy + EntryDummy + GcRefOffsets,
    S: BuildHasher,
    (K, V): GcEntriesType,
    Q: Hash,
{
    let mut state = d.hash_builder.build_hasher();
    key.hash(&mut state);
    state.finish()
}

/// `d.keyhash` (`rordereddict.py` `get_ll_dict`): the key repr's static
/// `ll_hash_function`, or `fnkeyhash` for a custom-hash table.
pub trait RDictKeyHash<K>: BuildHasher + Sized {
    fn keyhash<V>(d: &RDict<K, V, Self>, key: K) -> u64
    where
        K: Hash + Eq + Copy + EntryDummy + GcRefOffsets,
        V: Copy + EntryDummy + GcRefOffsets,
        (K, V): GcEntriesType,
    {
        ll_dict_hash_of(d, key)
    }
}

/// Residual: SipHash keys are per-process state the translator cannot read.
impl<K> RDictKeyHash<K> for RandomState where K: Hash + Eq + Copy + EntryDummy + GcRefOffsets {}

impl<K> RDictKeyHash<K> for crate::dictmultiobject::CachedObjectDigestBuildHasher where
    K: Hash + Eq + Copy + EntryDummy + GcRefOffsets
{
}

impl<V> RDict<crate::dictmultiobject::ObjectKey, V, crate::dictmultiobject::ObjectKeyBuildHasher> {
    /// `rordereddict.py` `ll_keyhash_custom`.
    ///
    /// Copy the function address before the invoke: the callback may
    /// collect and move the table, and this helper does not read `self`
    /// after the call begins.
    #[inline]
    pub unsafe fn ll_keyhash_custom(&self, key: crate::dictmultiobject::ObjectKey) -> i64 {
        let fnkeyhash = self.hash_builder.fnkeyhash;
        unsafe { fnkeyhash(key.0) }
    }

    /// `rordereddict.py` `ll_keyeq_custom`. Stored key first:
    /// `d.keyeq(checkingkey, key)`. User `__eq__` may be asymmetric.
    ///
    /// Copy the function address before the invoke: the callback may
    /// collect and move the table, and this helper does not read `self`
    /// after the call begins.
    #[inline]
    pub unsafe fn ll_keyeq_custom(
        &self,
        stored: crate::dictmultiobject::ObjectKey,
        incoming: crate::dictmultiobject::ObjectKey,
    ) -> bool {
        let fnkeyeq = self.hash_builder.fnkeyeq;
        unsafe { fnkeyeq(stored.0, incoming.0) }
    }
}

impl RDictKeyHash<crate::dictmultiobject::ObjectKey>
    for crate::dictmultiobject::ObjectKeyBuildHasher
{
    #[inline]
    fn keyhash<V>(
        d: &RDict<crate::dictmultiobject::ObjectKey, V, Self>,
        key: crate::dictmultiobject::ObjectKey,
    ) -> u64
    where
        crate::dictmultiobject::ObjectKey: Hash + Eq + Copy + EntryDummy + GcRefOffsets,
        V: Copy + EntryDummy + GcRefOffsets,
        (crate::dictmultiobject::ObjectKey, V): GcEntriesType,
    {
        unsafe { d.ll_keyhash_custom(key) as u64 }
    }
}

impl<K> RDictKeyHash<K> for crate::dictmultiobject::StrKeyBuildHasher where
    K: Hash + Eq + Copy + EntryDummy + GcRefOffsets
{
}

impl RDictKeyHash<i64> for crate::dictmultiobject::IntKeyHash {
    /// `ll_hash_int` (`rordereddict.py` int key repr): traced, no residual.
    #[inline]
    fn keyhash<V>(_d: &RDict<i64, V, Self>, key: i64) -> u64
    where
        V: Copy + EntryDummy + GcRefOffsets,
        (i64, V): GcEntriesType,
    {
        key as u64
    }
}

/// `ll_dict_resize.oopspec = 'odict.resize(d)'`. Residual when not looked
/// inside.
#[inline(never)]
#[majit_macros::oopspec("odict.resize(d)")]
pub fn ll_dict_resize<K, V, S>(d: &mut RDict<K, V, S>)
where
    K: Hash + Eq + Copy + EntryDummy + GcRefOffsets,
    V: Copy + EntryDummy + GcRefOffsets,
    S: RDictKeyHash<K>,
    (K, V): GcEntriesType,
{
    let num_extra = (d.num_live_items + 1).min(30000);
    _ll_dict_resize_to(d, num_extra);
}

/// `ll_prepare_dict_update` (rordereddict.py): size the index for `num_extra`
/// more items, assuming few of them are already present.
///
/// An allocation failure leaves the items as they were and the pending flag
/// set.
pub fn ll_prepare_dict_update<K, V, S>(d: &mut RDict<K, V, S>, num_extra: usize)
where
    K: Hash + Eq + Copy + EntryDummy + GcRefOffsets,
    V: Copy + EntryDummy + GcRefOffsets,
    S: RDictKeyHash<K>,
    (K, V): GcEntriesType,
{
    // `ll_ensure_indexes`.
    if d.index_len() == 0 && !ll_dict_create_initial_index(d) {
        return;
    }
    let x = num_extra as isize - d.num_live_items as isize;
    majit_rlib::jit::conditional_call2(
        d.resize_counter <= x * 3,
        _ll_dict_resize_to::<K, V, S>,
        d,
        num_extra,
    );
}

/// `_ll_dict_resize_to` (rordereddict.py). It carries no JIT hint:
/// `ll_dict_resize` has an oopspec, and the function of a
/// `jit.conditional_call` is never looked inside.
#[inline(never)]
pub fn _ll_dict_resize_to<K, V, S>(d: &mut RDict<K, V, S>, num_extra: usize)
where
    K: Hash + Eq + Copy + EntryDummy + GcRefOffsets,
    V: Copy + EntryDummy + GcRefOffsets,
    S: RDictKeyHash<K>,
    (K, V): GcEntriesType,
{
    let new_estimate = (d.num_live_items + num_extra) * 2;
    let mut new_size = DICT_INITSIZE;
    while new_size <= new_estimate {
        new_size *= 2;
    }
    if new_size < d.index_len() {
        ll_dict_remove_deleted_items(d);
    } else {
        let _ = d.reindex(new_size);
    }
}

/// `ll_dict_remove_deleted_items` (`@jit.dont_look_inside`).
#[inline(never)]
#[majit_macros::dont_look_inside]
pub fn ll_dict_remove_deleted_items<K, V, S>(d: &mut RDict<K, V, S>)
where
    K: Hash + Eq + Copy + EntryDummy + GcRefOffsets,
    V: Copy + EntryDummy + GcRefOffsets,
    S: RDictKeyHash<K>,
    (K, V): GcEntriesType,
{
    d.remove_deleted_items_inner();
}

/// `ll_dict_grow`. look_inside_iff(isvirtual(d)).
pub fn ll_dict_grow<K, V, S>(d: &mut RDict<K, V, S>) -> bool
where
    K: Hash + Eq + Copy + EntryDummy + GcRefOffsets,
    V: Copy + EntryDummy + GcRefOffsets,
    S: RDictKeyHash<K>,
    (K, V): GcEntriesType,
{
    if !majit_rlib::jit::we_are_jitted() || rdict_isvirtual_mut(d) {
        ll_dict_grow_orig(d)
    } else {
        ll_dict_grow_trampoline(d)
    }
}

fn ll_dict_grow_orig<K, V, S>(d: &mut RDict<K, V, S>) -> bool
where
    K: Hash + Eq + Copy + EntryDummy + GcRefOffsets,
    V: Copy + EntryDummy + GcRefOffsets,
    S: RDictKeyHash<K>,
    (K, V): GcEntriesType,
{
    if d.num_live_items < ll_int_py_div(d.num_ever_used_items as i64, 2) as usize {
        ll_dict_remove_deleted_items(d);
        return true;
    }
    let new_allocated = overallocate_entries_len(d.allocated_len());
    if !d.replace_entries_array(new_allocated) {
        return false;
    }
    d.generation = d.generation.wrapping_add(1);
    false
}

#[inline(never)]
#[majit_macros::dont_look_inside]
pub fn ll_dict_grow_trampoline<K, V, S>(d: &mut RDict<K, V, S>) -> bool
where
    K: Hash + Eq + Copy + EntryDummy + GcRefOffsets,
    V: Copy + EntryDummy + GcRefOffsets,
    S: RDictKeyHash<K>,
    (K, V): GcEntriesType,
{
    ll_dict_grow_orig(d)
}

/// `_ll_dict_rescue`. An allocation failed after a [`FLAG_STORE`] miss, so the
/// index names an entry that was never written. Reindexing at the present size
/// drops that claim and allocates nothing: [`RDict::reindex`] clears the
/// existing block.
#[inline(never)]
#[majit_macros::dont_look_inside]
fn ll_dict_rescue<K, V, S>(d: &mut RDict<K, V, S>)
where
    K: Copy + EntryDummy + GcRefOffsets,
    V: Copy + EntryDummy + GcRefOffsets,
    (K, V): GcEntriesType,
{
    let size = d.index_len();
    d.reindex(size);
}

/// `_ll_dict_setitem_lookup_done`. `i` is a [`FLAG_STORE`] lookup's answer:
/// `i >= 0` is the live entry index, whose value is replaced; `i < 0` appends
/// the entry the index already names.
/// look_inside_iff(isvirtual(d) and isconstant(key)).
pub fn ll_dict_setitem_lookup_done<K, V, S>(
    d: &mut RDict<K, V, S>,
    hash: u64,
    i: isize,
    key: K,
    value: V,
) where
    K: Hash + Eq + Copy + EntryDummy + GcRefOffsets,
    V: Copy + EntryDummy + GcRefOffsets,
    S: RDictKeyHash<K>,
    (K, V): GcEntriesType,
{
    if !majit_rlib::jit::we_are_jitted() || rdict_setitem_lookup_done_iff(d, hash, i, key, value) {
        ll_dict_setitem_lookup_done_orig(d, hash, i, key, value);
    } else {
        ll_dict_setitem_lookup_done_trampoline(d, hash, i, key, value);
    }
}

fn ll_dict_setitem_lookup_done_orig<K, V, S>(
    d: &mut RDict<K, V, S>,
    hash: u64,
    i: isize,
    mut key: K,
    mut value: V,
) where
    K: Hash + Eq + Copy + EntryDummy + GcRefOffsets,
    V: Copy + EntryDummy + GcRefOffsets,
    S: RDictKeyHash<K>,
    (K, V): GcEntriesType,
{
    if i >= 0 {
        debug_assert!(d.entry_valid(i as usize), "valid slot");
        d.set_slot_value(i as usize, value);
        return;
    }
    // The lookup could not allocate the first index and claimed nothing.
    if d.index_len() == 0 {
        return;
    }
    let mut reindexed = false;
    let mut rc = d.resize_counter - 3;
    // `_ll_malloc_entries` may collect (`ll_dict_grow` /
    // `ll_dict_remove_deleted_items`). `key`/`value` GC words are
    // ordinary livevars (`framework.py` `push_roots`); reload them
    // before the `setinteriorfield` stores. `push_roots` brackets the
    // collecting call only: a store that neither grows nor resizes
    // allocates nothing.
    if d.num_ever_used_items == d.allocated_len() || rc <= 0 {
        let _roots = crate::gc_roots::push_roots();
        let value_slot =
            _roots.pin_roots(&[value.gc_word() as PyObjectRef, key.gc_word() as PyObjectRef]);
        let key_slot = value_slot + 1;
        let entries_slot = d.pin_table_and_entries();
        if d.num_ever_used_items == d.allocated_len() {
            reindexed = ll_dict_grow(d);
            // A successful grow or compaction leaves room for the entry.
            if d.num_ever_used_items == d.allocated_len()
                && crate::gc_hook::gc_alloc_failed_pending()
            {
                d.reload_table_and_entries(entries_slot);
                ll_dict_rescue(d);
                return;
            }
            d.publish_table_to_pin(entries_slot);
        }
        rc = d.resize_counter - 3;
        if rc <= 0 {
            ll_dict_resize(d);
            if crate::gc_hook::gc_alloc_failed_pending() {
                d.reload_table_and_entries(entries_slot);
                ll_dict_rescue(d);
                return;
            }
            d.publish_table_to_pin(entries_slot);
            reindexed = true;
            rc = d.resize_counter - 3;
        }
        value = value.with_gc_word(_roots.get(value_slot) as GCREF);
        key = key.with_gc_word(_roots.get(key_slot) as GCREF);
    }
    // Otherwise the lookup already wrote the index slot.
    if reindexed {
        let slot = d.next_slot();
        d.insert_clean(hash, slot);
    }
    d.resize_counter = rc;
    let slot = d.num_ever_used_items;
    // `_ll_dict_setitem_lookup_done`: `entry.key = key`, `entry.value =
    // value`, ... on the `GcArray(Struct)` item. Each is a
    // `setinteriorfield_gc` that the backend rewrite barriers; a
    // whole-struct copy would be a residual store with no barrier.
    // A pair without a GC pointer has no such store. `d.entries` itself was
    // barriered when it was installed (`barrier_dicttable`).
    // The entry address stays inside this body (see `set_slot_value`).
    if K::NEEDS_WRITE_BARRIER || V::NEEDS_WRITE_BARRIER {
        d.barrier_entries();
    }
    unsafe {
        let entry = d.entry_ptr().add(slot);
        (*entry).key = key;
        (*entry).f_valid = true;
        (*entry).value = value;
        (*entry).f_hash = hash;
    }
    d.num_ever_used_items += 1;
    d.num_live_items += 1;
}

#[inline(never)]
#[majit_macros::dont_look_inside]
pub fn ll_dict_setitem_lookup_done_trampoline<K, V, S>(
    d: &mut RDict<K, V, S>,
    hash: u64,
    i: isize,
    key: K,
    value: V,
) where
    K: Hash + Eq + Copy + EntryDummy + GcRefOffsets,
    V: Copy + EntryDummy + GcRefOffsets,
    S: RDictKeyHash<K>,
    (K, V): GcEntriesType,
{
    ll_dict_setitem_lookup_done_orig(d, hash, i, key, value);
}

/// `_ll_dict_del`. look_inside_iff(isvirtual(d) and isconstant(i)).
pub fn ll_dict_del<K, V, S>(d: &mut RDict<K, V, S>, hash: u64, index: usize)
where
    K: Hash + Eq + Copy + EntryDummy + GcRefOffsets,
    V: Copy + EntryDummy + GcRefOffsets,
    S: RDictKeyHash<K>,
    (K, V): GcEntriesType,
{
    if !majit_rlib::jit::we_are_jitted() || rdict_del_iff(d, hash, index) {
        ll_dict_del_orig(d, hash, index);
    } else {
        ll_dict_del_trampoline(d, hash, index);
    }
}

fn ll_dict_del_orig<K, V, S>(d: &mut RDict<K, V, S>, hash: u64, index: usize)
where
    K: Hash + Eq + Copy + EntryDummy + GcRefOffsets,
    V: Copy + EntryDummy + GcRefOffsets,
    S: RDictKeyHash<K>,
    (K, V): GcEntriesType,
{
    d.delete_by_entry_index(hash, index);
    let _ = d.mark_deleted(index);
    d.num_live_items -= 1;
    if d.num_live_items == 0 {
        d.num_ever_used_items = 0;
    } else if index + 1 == d.num_ever_used_items {
        d.num_ever_used_items -= 1;
        while d.num_ever_used_items > 0 && !d.entry_valid(d.num_ever_used_items - 1) {
            d.num_ever_used_items -= 1;
        }
    }
    if d.num_live_items + DICT_INITSIZE <= ll_int_py_div(d.allocated_len() as i64, 8) as usize {
        ll_dict_resize(d);
    }
}

#[inline(never)]
#[majit_macros::dont_look_inside]
pub fn ll_dict_del_trampoline<K, V, S>(d: &mut RDict<K, V, S>, hash: u64, index: usize)
where
    K: Hash + Eq + Copy + EntryDummy + GcRefOffsets,
    V: Copy + EntryDummy + GcRefOffsets,
    S: RDictKeyHash<K>,
    (K, V): GcEntriesType,
{
    ll_dict_del_orig(d, hash, index);
}

impl<K, V, S> RDict<K, V, S>
where
    K: Copy + EntryDummy + GcRefOffsets,
    V: Copy + EntryDummy + GcRefOffsets,
    (K, V): GcEntriesType,
{
    /// `rordereddict.py::ll_dict_store_clean` — probe for a [`FREE`]
    /// slot only, valid when no key can already be present. Uses
    /// `entries.entry_hash` (`ll_hash_from_cache`), not `d.keyhash`.
    fn insert_clean(&mut self, hash: u64, slot: u32) {
        let mask = self.index_len() - 1;
        let mut i = (hash as usize) & mask;
        let mut perturb = hash;
        while self.index_at(i) != FREE {
            i = Self::probe_next(i, perturb, mask);
            perturb >>= PERTURB_SHIFT;
        }
        self.set_index_at(i, slot + VALID_OFFSET);
    }

    /// `ll_clear_indexes` (rordereddict.py). Zero the existing probe table
    /// in place so `ll_dict_reindex` can reuse a same-sized block.
    fn clear_indexes(&mut self) {
        let n = self.index_len();
        for i in 0..n {
            self.set_index_at(i, FREE);
        }
    }

    /// `ll_dict_reindex` (rordereddict.py). Rebuilds the probe table from
    /// `Entry.f_hash` (`ll_hash_from_cache`); does not call `keyhash`.
    fn reindex(&mut self, new_size: usize) -> bool {
        debug_assert!(is_index_size(new_size));
        if !self.indexes.is_null() && self.index_len() == new_size {
            self.clear_indexes();
        } else if !self.install_index_block(new_size) {
            return false;
        }
        self.resize_counter = (new_size * 2) as isize - (self.num_live_items * 3) as isize;
        let mut slot = 0usize;
        while slot < self.num_ever_used_items {
            if self.entry_valid(slot) {
                let hash = self.hash_at(slot);
                self.insert_clean(hash, slot as u32);
            }
            slot += 1;
        }
        self.generation = self.generation.wrapping_add(1);
        true
    }
}

impl<K, V, S> RDict<K, V, S>
where
    K: Hash + Eq + Copy + EntryDummy + GcRefOffsets,
    V: Copy + EntryDummy + GcRefOffsets,
    S: RDictKeyHash<K>,
    (K, V): GcEntriesType,
{
    /// Residual `d.keyhash` / `fnkeyhash` for borrowed and lookup keys.
    #[inline]
    fn hash_of<Q: Hash>(&self, key: Q) -> u64 {
        ll_dict_hash_of(self, key)
    }

    /// `ll_dict_lookup(d, key, hash, FLAG_LOOKUP)` (rordereddict.py).
    ///
    /// Returns the slot holding `key`.
    ///
    /// `@jit.oopspec('ordereddict.lookup(d, key, hash, flag)')` lives on
    /// the look_inside_iff trampoline (`ll_call_lookup_function`). The
    /// residual ABI is `(d, key, hash, flag)`, the 4-arg `OS_DICT_LOOKUP`
    /// OptHeap consumes.
    ///
    /// # A comparison that mutates this dict
    ///
    /// `ll_dict_lookup` carries a `d.paranoia` branch (1093-1098) that restarts
    /// the probe when the comparison "did major nasty stuff to the dict", and
    /// this deliberately does not reproduce it, because it cannot: `&self`
    /// promises the compiler that nothing writes through it for the borrow's
    /// life, so a re-read meant to notice the write is free to be folded away.
    /// A restart written here reads as a guarantee and is not one — measured
    /// working at `opt-level=0` and losing a present key at `opt-level=1`.
    ///
    /// The guarantee lives one level up instead, where it can: a probe that
    /// might run user code is wrapped in `callback_free_dict_op!`, which asks
    /// afterwards whether a callback ran and **discards the answer** if one
    /// did, redoing the operation through
    /// `dictmultiobject::scan_dict_key_reentrant` — a walk that re-derives its
    /// pointers from the dict object at every step, so no stale borrow exists
    /// to fold.  What this owes that path is only that a reshape mid-probe
    /// cannot panic, hence the checked reads below; the value they produce is
    /// thrown away.
    ///
    fn lookup<Q>(&self, hash: u64, key: &Q) -> Option<usize>
    where
        Q: Equivalent<K> + ?Sized,
    {
        let d = self as *const Self as *mut Self;
        let i = unsafe { ll_dict_lookup(d, hash, key) };
        if i < 0 { None } else { Some(i as usize) }
    }

    /// `rpython/rtyper/lltypesystem/rordereddict.py::ll_dict_remove_deleted_items`
    /// — drop the
    /// tombstones, renumbering the survivors, then reindex at the same size.
    /// Upstream makes compaction opaque to tracing (not to translation).
    /// `ll_dict_remove_deleted_items`. Below 25% live, allocate a new array;
    /// otherwise reuse this one, write the live items down, and zero the tail
    /// (`must_clear_key` / `must_clear_value`).
    fn remove_deleted_items_inner(&mut self)
    where
        K: Copy + EntryDummy,
        V: Copy + EntryDummy,
        (K, V): GcEntriesType,
    {
        let old_len = self.allocated_len();
        let shrink = self.num_live_items < old_len / 4;
        let _roots = crate::gc_roots::push_roots();
        let entries_slot = self.pin_table_and_entries();
        let newitems = if shrink {
            let new_slot = crate::gc_roots::shadow_stack_len();
            let newitems = alloc_entries::<K, V>(overallocate_entries_len(self.num_live_items));
            if crate::gc_hook::gc_alloc_failed_pending() && newitems.is_null() {
                return;
            }
            let _ = crate::gc_roots::pin_root(newitems as crate::pyobject::PyObjectRef);
            crate::gc_hook::try_gc_write_barrier_managed(newitems as crate::gc_hook::GCREF);
            self.entries = pinned_entries(entries_slot);
            crate::gc_roots::shadow_stack_get(new_slot) as *mut GcEntries<K, V>
        } else {
            // One barrier for the in-place writes (`llop.gc_writebarrier`).
            self.barrier_entries();
            self.entries
        };
        let src_base = self.entry_ptr();
        let dst_base = entries_item_ptr(newitems);
        let isrclimit = self.num_ever_used_items;
        let mut idst = 0usize;
        for isrc in 0..isrclimit {
            let src = unsafe { *src_base.add(isrc) };
            if !src.f_valid {
                continue;
            }
            if !newitems.is_null() {
                crate::gc_hook::try_gc_write_barrier(newitems as crate::gc_hook::GCREF);
            }
            unsafe {
                std::ptr::write(dst_base.add(idst), src);
            }
            idst += 1;
        }
        debug_assert_eq!(self.num_live_items, idst);
        if newitems == self.entries {
            let dead = Entry {
                key: K::dummy(),
                f_valid: false,
                value: V::dummy(),
                f_hash: 0,
            };
            while idst < isrclimit {
                if !newitems.is_null() {
                    crate::gc_hook::try_gc_write_barrier(newitems as crate::gc_hook::GCREF);
                }
                unsafe {
                    std::ptr::write(dst_base.add(idst), dead);
                }
                idst += 1;
            }
        } else {
            crate::gc_hook::try_gc_write_barrier_managed(newitems as crate::gc_hook::GCREF);
            self.barrier_self();
            self.entries = newitems;
            self.barrier_dicttable();
        }
        self.num_ever_used_items = self.num_live_items;
        let size = self.index_len();
        if !self.reindex(size) {
            self.reload_table_and_entries(entries_slot);
            return;
        }
    }

    /// `ll_dict_getitem` (rordereddict.py) — `d.keyhash(key)` then
    /// [`Self::get_with_hash`].
    pub fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        Q: Hash + Equivalent<K> + ?Sized,
    {
        self.get_with_hash(self.hash_of(key), key)
    }

    /// `ll_dict_getitem_with_hash` (rordereddict.py).
    pub fn get_with_hash<Q>(&self, hash: u64, key: &Q) -> Option<&V>
    where
        Q: Equivalent<K> + ?Sized,
    {
        let slot = self.lookup(hash, key)?;
        // A callback that reshaped the dict mid-probe leaves `slot` stale;
        // `callback_free_dict_op!` discards this answer, so the read only
        // has to stay in bounds (see `lookup`).
        if slot >= self.num_ever_used_items || !self.entry_valid(slot) {
            return None;
        }
        Some(unsafe { &(*self.entry_ptr().add(slot)).value })
    }

    /// `ll_dict_getitem`: `d.entries[index].value` of the found entry, `None`
    /// for a missing key.
    ///
    /// `ll_dict_lookup` answers a live slot, so nothing is rechecked.
    ///
    /// # Safety
    /// Comparing `key` with a stored key must not run user code: a callback
    /// that reshapes the dict leaves the answered slot stale. Such a probe
    /// goes through [`Self::get_value_with_hash`].
    pub unsafe fn getitem<Q>(&self, key: &Q) -> Option<V>
    where
        Q: Hash + Equivalent<K> + ?Sized,
        V: Copy,
    {
        let d = self as *const Self as *mut Self;
        let index = unsafe { ll_dict_lookup(d, self.hash_of(key), key) };
        if index >= 0 {
            Some(unsafe { self.value_at(index as usize) })
        } else {
            None
        }
    }

    /// The found entry's value, read as one interior field instead of a
    /// reference into the array, for a probe whose comparison may reshape
    /// the dict.
    pub fn get_value_with_hash<Q>(&self, hash: u64, key: &Q) -> Option<V>
    where
        Q: Equivalent<K> + ?Sized,
        V: Copy,
    {
        let slot = self.lookup(hash, key)?;
        // Same stale-slot bound as `get`.
        if slot >= self.num_ever_used_items || !self.entry_valid(slot) {
            return None;
        }
        // SAFETY: `slot` is below `num_ever_used_items` and `f_valid` holds.
        Some(unsafe { self.value_at(slot) })
    }

    pub fn get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>
    where
        Q: Hash + Equivalent<K> + ?Sized,
    {
        let hash = self.hash_of(key);
        let slot = self.lookup(hash, key)?;
        if slot >= self.num_ever_used_items || !self.entry_valid(slot) {
            return None;
        }
        // Same barrier order as [`Self::get_slot_mut`].
        self.barrier_entries();
        Some(unsafe { &mut (*self.entry_ptr().add(slot)).value })
    }

    /// `ll_dict_contains` (rordereddict.py) — `d.keyhash(key)` then
    /// [`Self::contains_with_hash`].
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        Q: Hash + Equivalent<K> + ?Sized,
    {
        self.contains_with_hash(self.hash_of(key), key)
    }

    /// `ll_dict_contains_with_hash` (rordereddict.py).
    pub fn contains_with_hash<Q>(&self, hash: u64, key: &Q) -> bool
    where
        Q: Equivalent<K> + ?Sized,
    {
        ll_dict_contains(self, hash, key)
    }

    /// The slot holding `key`; see the module docs on slots versus positions.
    /// `ll_dict_lookup(d, key, d.keyhash(key), FLAG_LOOKUP)` (rordereddict.py).
    pub fn index_of<Q>(&self, key: &Q) -> Option<usize>
    where
        Q: Hash + Equivalent<K> + ?Sized,
    {
        self.index_of_with_hash(self.hash_of(key), key)
    }

    /// `ll_dict_lookup(d, key, hash, FLAG_LOOKUP)` (rordereddict.py).
    pub fn index_of_with_hash<Q>(&self, hash: u64, key: &Q) -> Option<usize>
    where
        Q: Equivalent<K> + ?Sized,
    {
        self.lookup(hash, key)
    }

    /// Slot of `key`, or `-1` when it is absent. Same probe as [`Self::lookup`]
    /// with the miss spelled as a negative index so the caller does not match
    /// `Option<usize>`.
    pub fn index_or_absent<Q>(&self, key: &Q) -> isize
    where
        Q: std::hash::Hash + Equivalent<K> + ?Sized,
    {
        match self.index_of(key) {
            Some(slot) => slot as isize,
            None => -1,
        }
    }

    /// [`Self::setitem`] under the name a Rust map gives it.
    #[inline]
    pub fn insert(&mut self, key: K, value: V)
    where
        K: GcRefOffsets + DirectCompare,
        V: GcRefOffsets,
    {
        self.setitem(key, value);
    }

    /// [`Self::setitem_with_hash`] under the name a Rust map gives it.
    #[inline]
    pub fn insert_with_hash(&mut self, hash: u64, key: K, value: V)
    where
        K: GcRefOffsets + DirectCompare,
        V: GcRefOffsets,
    {
        self.setitem_with_hash(hash, key, value);
    }

    /// `ll_dict_setitem_with_hash` (rordereddict.py): one `FLAG_STORE` lookup,
    /// then `_ll_dict_setitem_lookup_done` on its answer. Hit and miss are told
    /// apart only inside those two calls, so a trace of this function has one
    /// path. A caller that must know whether the key was new compares
    /// [`Self::len`] before and after.
    ///
    /// The traced arm is the graph the codewriter sees upstream, before
    /// `framework.py` `push_roots`/`pop_roots` add the GC root bracket: the
    /// JIT keeps `key`/`value` in boxes its gcmap forwards across the
    /// residual lookup. Untraced execution runs the bracketed body in
    /// [`Self::setitem_with_hash_unjitted`].
    pub fn setitem_with_hash(&mut self, hash: u64, key: K, value: V)
    where
        K: GcRefOffsets + DirectCompare,
        V: GcRefOffsets,
    {
        if !majit_rlib::jit::we_are_jitted() {
            self.setitem_with_hash_unjitted(hash, key, value);
            return;
        }
        let i = unsafe { ll_dict_lookup_store(self, hash, &key) };
        ll_dict_setitem_lookup_done(self, hash, i, key, value);
    }

    fn setitem_with_hash_unjitted(&mut self, hash: u64, key: K, value: V)
    where
        K: GcRefOffsets + DirectCompare,
        V: GcRefOffsets,
    {
        let _roots = crate::gc_roots::push_roots();
        let mut key = key;
        let mut value = value;
        let value_slot =
            _roots.pin_roots(&[value.gc_word() as PyObjectRef, key.gc_word() as PyObjectRef]);
        let key_slot = value_slot + 1;
        let entries_slot = pin_table_and_entries!(self);
        let i = unsafe { ll_dict_lookup_store(self, hash, &key) };
        reload_table_and_entries!(self, entries_slot);
        value = value.with_gc_word(_roots.get(value_slot) as GCREF);
        key = key.with_gc_word(_roots.get(key_slot) as GCREF);
        ll_dict_setitem_lookup_done(self, hash, i, key, value);
    }

    /// `ll_dict_setitem` (rordereddict.py) — `d.keyhash(key)` then
    /// [`Self::setitem_with_hash`].
    ///
    /// Traced and untraced arms split as in [`Self::setitem_with_hash`].
    pub fn setitem(&mut self, key: K, value: V)
    where
        K: GcRefOffsets + DirectCompare,
        V: GcRefOffsets,
    {
        if !majit_rlib::jit::we_are_jitted() {
            self.setitem_unjitted(key, value);
            return;
        }
        let hash = S::keyhash(self, key);
        self.setitem_with_hash(hash, key, value);
    }

    /// `gct_direct_call` (`framework.py`) roots every live GC value across
    /// `d.keyhash`; pin `key`, `value`, and the table so a collecting `Hash`
    /// (`__hash__`) cannot move an unrooted word.
    fn setitem_unjitted(&mut self, key: K, value: V)
    where
        K: GcRefOffsets + DirectCompare,
        V: GcRefOffsets,
    {
        let _roots = crate::gc_roots::push_roots();
        let mut key = key;
        let mut value = value;
        let value_slot =
            _roots.pin_roots(&[value.gc_word() as PyObjectRef, key.gc_word() as PyObjectRef]);
        let key_slot = value_slot + 1;
        // The table pins are spelled out here (not a call) so this bracket erases (framework.py push_roots).
        let entries_slot = pin_table_and_entries!(self);
        let hash = S::keyhash(self, key);
        reload_table_and_entries!(self, entries_slot);
        key = key.with_gc_word(_roots.get(key_slot) as GCREF);
        // The same livevars stay live across the lookup, so one bracket holds
        // them for both calls (`shadowcolor.py` `move_pushes_earlier` drops
        // the second push of an unchanged root).
        publish_table_to_pin!(self, entries_slot);
        let i = unsafe { ll_dict_lookup_store(self, hash, &key) };
        reload_table_and_entries!(self, entries_slot);
        value = value.with_gc_word(_roots.get(value_slot) as GCREF);
        key = key.with_gc_word(_roots.get(key_slot) as GCREF);
        ll_dict_setitem_lookup_done(self, hash, i, key, value);
    }

    /// `ll_dict_setdefault` (rordereddict.py) — `d.keyhash(key)`, one
    /// `FLAG_STORE` lookup, then either the stored value or
    /// `_ll_dict_setitem_lookup_done` with the default.
    ///
    /// `Some` is the value already stored under `key`; `None` means `default`
    /// was stored.  `_ll_dict_setitem_lookup_done` can collect, so the caller
    /// answers `return default` with its own rooted copy.
    ///
    /// The hash collects nothing: the keys that hash themselves (int, bytes,
    /// identity) run no user code, and an `ObjectKey`'s digest is
    /// `Entry.f_hash`.  The lookup can create the index, so the bracket opens
    /// before it.
    pub fn setdefault(&mut self, key: K, default: V) -> Option<V>
    where
        K: GcRefOffsets + DirectCompare,
        V: GcRefOffsets + Copy,
    {
        let hash = self.hash_of(key);
        let _roots = crate::gc_roots::push_roots();
        let mut key = key;
        let mut default = default;
        let value_slot = _roots.pin_roots(&[
            default.gc_word() as PyObjectRef,
            key.gc_word() as PyObjectRef,
        ]);
        let key_slot = value_slot + 1;
        let entries_slot = pin_table_and_entries!(self);
        let index = unsafe { ll_dict_lookup_store(self, hash, &key) };
        reload_table_and_entries!(self, entries_slot);
        if index >= 0 {
            return Some(self.slot_value(index as usize));
        }
        default = default.with_gc_word(_roots.get(value_slot) as GCREF);
        key = key.with_gc_word(_roots.get(key_slot) as GCREF);
        ll_dict_setitem_lookup_done(self, hash, index, key, default);
        None
    }

    /// Place a key the caller has already proven absent, running no key
    /// comparison of its own.
    ///
    /// `ll_call_insert_clean_function` (rordereddict.py) claims the index slot
    /// on the digest alone, where a `FLAG_STORE` lookup would compare keys;
    /// the `i < 0` arm of `_ll_dict_setitem_lookup_done` then appends the
    /// entry. `ll_dict_move_to_last` pairs the two the same way.
    ///
    /// A caller that is wrong about absence gets a second entry under the same
    /// key, and lookups then answer with whichever the probe reaches first.
    /// This is for a probe whose comparisons ran somewhere they could be
    /// undone — a set membership scan that must not hand the table a
    /// comparison able to re-enter it.
    pub fn insert_known_absent(&mut self, key: K, value: V)
    where
        K: GcRefOffsets,
        V: GcRefOffsets,
    {
        // Same `gct_direct_call` livevars as `ll_dict_setitem`: `key` /
        // `value` / the table stay rooted across `d.keyhash`.
        let _roots = crate::gc_roots::push_roots();
        let mut key = key;
        let mut value = value;
        let value_slot =
            _roots.pin_roots(&[value.gc_word() as PyObjectRef, key.gc_word() as PyObjectRef]);
        let key_slot = value_slot + 1;
        let entries_slot = pin_table_and_entries!(self);
        let hash = self.hash_of(key);
        reload_table_and_entries!(self, entries_slot);
        value = value.with_gc_word(_roots.get(value_slot) as GCREF);
        key = key.with_gc_word(_roots.get(key_slot) as GCREF);
        self.insert_known_absent_with_hash(hash, key, value);
    }

    /// `insert_known_absent` with a caller-held digest.
    pub fn insert_known_absent_with_hash(&mut self, hash: u64, key: K, value: V)
    where
        K: GcRefOffsets,
        V: GcRefOffsets,
    {
        let _roots = crate::gc_roots::push_roots();
        let mut key = key;
        let mut value = value;
        let value_slot =
            _roots.pin_roots(&[value.gc_word() as PyObjectRef, key.gc_word() as PyObjectRef]);
        let key_slot = value_slot + 1;
        let entries_slot = pin_table_and_entries!(self);
        if self.index_len() == 0 {
            if !ll_dict_create_initial_index(self) {
                reload_table_and_entries!(self, entries_slot);
                return;
            }
            publish_table_to_pin!(self, entries_slot);
        }
        value = value.with_gc_word(_roots.get(value_slot) as GCREF);
        key = key.with_gc_word(_roots.get(key_slot) as GCREF);
        let slot = self.next_slot();
        self.insert_clean(hash, slot);
        ll_dict_setitem_lookup_done(self, hash, -1, key, value);
    }

    /// `rordereddict.py::ll_dict_delete_by_entry_index` — re-probe from
    /// the entry's own digest for the one index slot naming it.
    fn delete_by_entry_index(&mut self, hash: u64, slot: usize) {
        let mask = self.index_len() - 1;
        let target = slot as u32 + VALID_OFFSET;
        let mut i = (hash as usize) & mask;
        let mut perturb = hash;
        while self.index_at(i) != target {
            // `ll_dict_delete_by_entry_index` checks for FREE, not a probe
            // count: the perturb prefix may revisit slots before becoming a
            // full-period walk, so a valid search can exceed indexes.len().
            debug_assert_ne!(self.index_at(i), FREE, "no index slot names entry {slot}");
            i = Self::probe_next(i, perturb, mask);
            perturb >>= PERTURB_SHIFT;
        }
        self.set_index_at(i, DELETED);
    }

    /// `ll_dict_delitem` (rordereddict.py) — `d.keyhash(key)` then
    /// [`Self::remove_with_hash`].
    ///
    /// `gct_direct_call` (`framework.py`) roots `d` and `key` across
    /// `d.keyhash`. Pin the table for that call; the probe key is borrowed
    /// (`&Q`, possibly unsized `&str`) so it has no slot to reload.
    pub fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: EntryDummy,
        V: EntryDummy,
        Q: Hash + Equivalent<K> + ?Sized,
    {
        let _roots = crate::gc_roots::push_roots();
        let entries_slot = self.pin_table_and_entries();
        let hash = self.hash_of(key);
        self.reload_table_and_entries(entries_slot);
        self.remove_with_hash(hash, key)
    }

    /// `ll_dict_delitem_with_hash` (rordereddict.py).
    pub fn remove_with_hash<Q>(&mut self, hash: u64, key: &Q) -> Option<V>
    where
        K: EntryDummy,
        V: EntryDummy,
        Q: Equivalent<K> + ?Sized,
    {
        let _roots = crate::gc_roots::push_roots();
        let entries_slot = pin_table_and_entries!(self);
        let found = self.lookup(hash, key);
        reload_table_and_entries!(self, entries_slot);
        let slot = found?;
        let value = self.take_slot(hash, slot).1;
        Some(value)
    }

    pub fn remove_entry<Q>(&mut self, key: &Q) -> Option<(K, V)>
    where
        K: EntryDummy,
        V: EntryDummy,
        Q: Hash + Equivalent<K> + ?Sized,
    {
        let _roots = crate::gc_roots::push_roots();
        let entries_slot = self.pin_table_and_entries();
        let hash = self.hash_of(key);
        self.reload_table_and_entries(entries_slot);
        let found = self.lookup(hash, key);
        self.reload_table_and_entries(entries_slot);
        let slot = found?;
        Some(self.take_slot(hash, slot))
    }

    /// Delete the pair at `slot`, which must be valid.
    pub fn remove_slot(&mut self, slot: usize) -> Option<(K, V)>
    where
        K: EntryDummy,
        V: EntryDummy,
    {
        if slot >= self.num_ever_used_items {
            return None;
        }
        if !self.entry_valid(slot) {
            return None;
        }
        let hash = self.hash_at(slot);
        Some(self.take_slot(hash, slot))
    }

    fn take_slot(&mut self, hash: u64, slot: usize) -> (K, V)
    where
        K: EntryDummy,
        V: EntryDummy,
    {
        let key = self.key_at(slot);
        // SAFETY: the caller settled a live slot (`f_valid`) below `num_ever_used_items`.
        let value = unsafe { self.value_at(slot) };
        ll_dict_del(self, hash, slot);
        (key, value)
    }

    /// `ll_dict_popitem` (rordereddict.py) — the last live pair.
    pub fn pop(&mut self) -> Option<(K, V)>
    where
        K: EntryDummy,
        V: EntryDummy,
    {
        let mut slot = self.num_ever_used_items;
        loop {
            if slot == 0 {
                return None;
            }
            slot -= 1;
            if self.entry_valid(slot) {
                return self.remove_slot(slot);
            }
        }
    }

    /// `move_to_end` (pypy/objspace/std/dictmultiobject.py) for a slot the
    /// caller already located.  Answers whether anything moved: a key already
    /// at the wanted end is a no-op, and the caller must not bump its
    /// iterator-invalidation state for one.
    ///
    /// To the back: delete and re-insert, which appends — upstream's
    /// `internal_delitem` + `setitem` pair.  The deleted key is known absent,
    /// so neither direction compares keys.  To the front there is no cheap
    /// move; upstream calls its own path "a *very slow* fall-back" and rebuilds
    /// the dict, so this does too.
    pub fn move_slot_to_end(&mut self, slot: usize, last: bool) -> bool
    where
        K: Copy + EntryDummy + GcRefOffsets + DirectCompare,
        V: Copy + EntryDummy + GcRefOffsets,
    {
        if slot >= self.num_ever_used_items {
            return false;
        }
        if !self.entry_valid(slot) {
            return false;
        }
        let hash = self.hash_at(slot);
        if last {
            if slot + 1 == self.num_ever_used_items {
                return false;
            }
            let _roots = crate::gc_roots::push_roots();
            // `ll_dict_move_to_end`: `old_entry.key` / `old_entry.value` are
            // livevars (`pop_roots`) across `_ll_dict_setitem_lookup_done`.
            let k = self.key_at(slot);
            let v = unsafe { self.value_at(slot) };
            let k_slot = pin_key_gc_refs(&k);
            let v_slot = pin_key_gc_refs(&v);
            let _ = self.take_slot(hash, slot);
            let k = reload_key_gc_refs(k, k_slot);
            let v = reload_key_gc_refs(v, v_slot);
            self.insert_known_absent_with_hash(hash, k, v);
        } else {
            if self.next_valid_slot(0) == Some(slot) {
                return false;
            }
            let _roots = crate::gc_roots::push_roots();
            let _ = crate::gc_roots::pin_root(self.entries as PyObjectRef);
            // `ll_dict_move_to_first`: saved key/value words are livevars;
            // keep their shadow-stack slots and reload at each reinsertion
            // (`pop_roots`).
            let k = self.key_at(slot);
            let v = unsafe { self.value_at(slot) };
            let first_k = pin_key_gc_refs(&k);
            let first_v = pin_key_gc_refs(&v);
            let _ = self.take_slot(hash, slot);
            let mut rest = Vec::with_capacity(self.num_live_items);
            for i in 0..self.num_ever_used_items {
                if self.entry_valid(i) {
                    // SAFETY: `entry_valid(i)` just established this slot is live.
                    let (h, k, v) = (self.hash_at(i), self.key_at(i), unsafe { self.value_at(i) });
                    let k_slot = pin_key_gc_refs(&k);
                    let v_slot = pin_key_gc_refs(&v);
                    rest.push((h, k, v, k_slot, v_slot));
                }
            }
            // The old array is left to the collector, as `ll_dict_clear` does.
            self.entries = std::ptr::null_mut();
            self.num_ever_used_items = 0;
            self.release_index_block();
            self.num_live_items = 0;
            self.resize_counter = 0;
            self.generation = self.generation.wrapping_add(1);
            let k = reload_key_gc_refs(k, first_k);
            let v = reload_key_gc_refs(v, first_v);
            self.insert_known_absent_with_hash(hash, k, v);
            for (h, k, v, k_slot, v_slot) in rest {
                let k = reload_key_gc_refs(k, k_slot);
                let v = reload_key_gc_refs(v, v_slot);
                self.insert_known_absent_with_hash(h, k, v);
            }
        }
        true
    }

    /// [`Self::move_slot_to_end`] by key; answers `None` when the key is absent.
    pub fn move_to_end<Q>(&mut self, key: &Q, last: bool) -> Option<bool>
    where
        K: EntryDummy + GcRefOffsets + DirectCompare,
        V: EntryDummy + GcRefOffsets,
        Q: Hash + Equivalent<K> + ?Sized,
    {
        let _roots = crate::gc_roots::push_roots();
        let entries_slot = self.pin_table_and_entries();
        let hash = self.hash_of(key);
        self.reload_table_and_entries(entries_slot);
        let found = self.lookup(hash, key);
        self.reload_table_and_entries(entries_slot);
        let slot = found?;
        Some(self.move_slot_to_end(slot, last))
    }

    /// Copy this table's entry-slot layout under a new key type.
    ///
    /// Reads this table at the call. `W_BaseSetObject.switch_to_object_strategy`
    /// cannot use that: `getdict_w` runs `hash_w` first, and the callback can
    /// detach this storage. The switch snapshots [`Self::index_len`] and the
    /// live flags, then builds with [`Self::from_preserved_slots`].
    /// `W_SetIterObject.slot` is an index into this array, and a tombstone
    /// must keep its index so slot `N` still names the same element after the
    /// switch (`_ll_dict_del_entry` does not renumber). `keys.len()` is
    /// `num_ever_used_items`; `keys[i]` is the image of a live slot `i` and is
    /// ignored for a tombstone. The index is `ll_dict_reindex` on the new
    /// keys' hashes, not a copy of the old probe table.
    ///
    /// `&mut self` so a stack-owned source gets the forwarded `d.entries` /
    /// `d.indexes` written back after `_ll_malloc_entries`.
    pub fn map_keys_preserving_layout<K2, S2>(
        &mut self,
        keys: &[K2],
        hashes: &[u64],
    ) -> RDict<K2, V, S2>
    where
        K2: Eq + Copy + EntryDummy + GcRefOffsets,
        S2: BuildHasher + Default,
        (K2, V): GcEntriesType,
    {
        let n = self.num_ever_used_items;
        debug_assert_eq!(keys.len(), n);
        debug_assert_eq!(hashes.len(), n);
        if n == 0 {
            return RDict::with_hasher(S2::default());
        }
        let _roots = crate::gc_roots::push_roots();
        let entries_slot = self.pin_table_and_entries();
        let mut key_slots = Vec::with_capacity(n);
        for key in keys {
            key_slots.push(pin_key_gc_refs(key));
        }
        let new_slot = crate::gc_roots::shadow_stack_len();
        let mut dst = RDict::with_hasher(S2::default());
        dst.entries = alloc_entries::<K2, V>(n);
        if crate::gc_hook::gc_alloc_failed_pending() && dst.entries.is_null() {
            self.reload_table_and_entries(entries_slot);
            return RDict::with_hasher(S2::default());
        }
        let _ = crate::gc_roots::pin_root(dst.entries as crate::pyobject::PyObjectRef);
        crate::gc_hook::try_gc_write_barrier_managed(dst.entries as crate::gc_hook::GCREF);
        dst.entries = crate::gc_roots::shadow_stack_get(new_slot) as *mut GcEntries<K2, V>;
        let mut live = 0usize;
        for slot in 0..n {
            let src_valid =
                unsafe { &*entries_item_ptr(pinned_entries::<K, V>(entries_slot)).add(slot) }
                    .f_valid;
            if !src_valid {
                continue;
            }
            let key = reload_key_gc_refs(keys[slot], key_slots[slot]);
            let hash = hashes[slot];
            let value =
                unsafe { &*entries_item_ptr(pinned_entries::<K, V>(entries_slot)).add(slot) }.value;
            dst.entries = pinned_entries::<K2, V>(new_slot);
            dst.barrier_entries();
            unsafe {
                std::ptr::write(
                    dst.entry_ptr().add(slot),
                    Entry {
                        key,
                        f_valid: true,
                        value,
                        f_hash: hash,
                    },
                );
            }
            live += 1;
        }
        debug_assert_eq!(live, self.num_live_items);
        dst.num_live_items = live;
        dst.num_ever_used_items = n;
        self.reload_table_and_entries(entries_slot);
        let index_len = self.index_len();
        let index_size = if is_index_size(index_len) {
            index_len
        } else {
            DICT_INITSIZE
        };
        if !dst.reindex(index_size) {
            self.reload_table_and_entries(entries_slot);
            return RDict::with_hasher(S2::default());
        }
        self.reload_table_and_entries(entries_slot);

        dst
    }

    /// [`Self::map_keys_preserving_layout`] from a slot image copied earlier.
    ///
    /// `live[i]` is `entries[i].f_valid` at the snapshot. Tombstone slots stay
    /// zero-filled, so their indexes do not move. `index_len` is
    /// [`Self::index_len`] from that same moment. Values are [`EntryDummy`];
    /// set storage stores `()`.
    ///
    /// `_ll_malloc_entries` may collect. Each key's GC refs are pinned before
    /// that malloc and reloaded afterwards, the same `push_roots` / pop-roots
    /// reread `try_grow_list_items_block_gc` uses for the old items block.
    pub fn from_preserved_slots(
        keys: &[K],
        hashes: &[u64],
        live: &[bool],
        index_len: usize,
        hash_builder: S,
    ) -> Self
    where
        K: Eq + Copy + EntryDummy + GcRefOffsets,
        V: Copy + EntryDummy,
        S: BuildHasher + Clone,
        (K, V): GcEntriesType,
    {
        let n = keys.len();
        debug_assert_eq!(live.len(), n);
        debug_assert_eq!(hashes.len(), n);
        if n == 0 {
            return Self::with_hasher(hash_builder);
        }
        let _roots = crate::gc_roots::push_roots();
        let mut key_slots = Vec::with_capacity(n);
        for key in keys {
            key_slots.push(pin_key_gc_refs(key));
        }
        let new_slot = crate::gc_roots::shadow_stack_len();
        let mut dst = Self::with_hasher(hash_builder.clone());
        dst.entries = alloc_entries::<K, V>(n);
        if crate::gc_hook::gc_alloc_failed_pending() && dst.entries.is_null() {
            return Self::with_hasher(hash_builder);
        }
        let _ = crate::gc_roots::pin_root(dst.entries as crate::pyobject::PyObjectRef);
        crate::gc_hook::try_gc_write_barrier_managed(dst.entries as crate::gc_hook::GCREF);
        dst.entries = crate::gc_roots::shadow_stack_get(new_slot) as *mut GcEntries<K, V>;
        let mut nlive = 0usize;
        for slot in 0..n {
            if !live[slot] {
                continue;
            }
            let key = reload_key_gc_refs(keys[slot], key_slots[slot]);
            let hash = hashes[slot];
            dst.barrier_entries();
            unsafe {
                std::ptr::write(
                    dst.entry_ptr().add(slot),
                    Entry {
                        key,
                        f_valid: true,
                        value: V::dummy(),
                        f_hash: hash,
                    },
                );
            }
            nlive += 1;
        }
        dst.num_live_items = nlive;
        dst.num_ever_used_items = n;
        let index_size = if is_index_size(index_len) {
            index_len
        } else {
            DICT_INITSIZE
        };
        if !dst.reindex(index_size) {
            return Self::with_hasher(hash_builder);
        }

        dst
    }

    pub fn reserve(&mut self, additional: usize)
    where
        K: Copy + GcRefOffsets,
        V: Copy + GcRefOffsets,
        (K, V): GcEntriesType,
    {
        let entries_capacity = self.allocated_len();
        let need = self.num_ever_used_items.saturating_add(additional);
        if need > entries_capacity {
            let new_n = need.max(overallocate_entries_len(entries_capacity));
            if !self.replace_entries_array(new_n) {
                return;
            }
            self.generation = self.generation.wrapping_add(1);
        }
        let want = (self.num_live_items + additional) * 2;
        let mut new_size = DICT_INITSIZE;
        while new_size <= want {
            new_size *= 2;
        }
        if new_size > self.index_len() {
            let _ = self.reindex(new_size);
        }
    }
}

/// `_overallocate_entries_len` (rordereddict.py) — "the growth pattern is:
/// 0, 8, 17, 27, 38, 50, 64, 80, 98, ...".
fn overallocate_entries_len(baselen: usize) -> usize {
    baselen + (baselen >> 3) + 8
}

/// Pin every GC ref inside `key` and return the first shadow-stack index.
///
/// `_ll_malloc_entries` may collect; a Rust slice of keys is not a root.
/// `try_grow_list_items_block_gc` pins the old items block for the same
/// reason and rereads it after the malloc.
#[majit_macros::no_random_effects_on_gcobjs]
fn pin_key_gc_refs<K: GcRefOffsets>(key: &K) -> usize {
    let base = crate::gc_roots::shadow_stack_len();
    let key_addr = key as *const K as usize;
    for &off in K::GC_REF_OFFSETS {
        let ptr = unsafe { *((key_addr + off) as *const crate::pyobject::PyObjectRef) };
        let _ = crate::gc_roots::pin_root(ptr);
    }
    base
}

/// Reload `key`'s GC refs from the shadow-stack run [`pin_key_gc_refs`] wrote.
#[majit_macros::no_random_effects_on_gcobjs]
fn reload_key_gc_refs<K: GcRefOffsets + Copy>(mut key: K, base: usize) -> K {
    let key_addr = &mut key as *mut K as usize;
    for (i, &off) in K::GC_REF_OFFSETS.iter().enumerate() {
        unsafe {
            *((key_addr + off) as *mut crate::pyobject::PyObjectRef) =
                crate::gc_roots::shadow_stack_get(base + i);
        }
    }
    key
}

/// `d.entries` read back from the slot [`RDict::pin_table_and_entries`]
/// answered.
fn pinned_entries<K, V>(slot: usize) -> *mut GcEntries<K, V> {
    crate::gc_roots::shadow_stack_get(slot) as *mut GcEntries<K, V>
}

impl<K, V, S> FromIterator<(K, V)> for RDict<K, V, S>
where
    K: Hash + Eq + Copy + EntryDummy + GcRefOffsets + DirectCompare,
    V: Copy + EntryDummy + GcRefOffsets,
    S: RDictKeyHash<K> + Default,
    (K, V): GcEntriesType,
{
    fn from_iter<I: IntoIterator<Item = (K, V)>>(iter: I) -> Self {
        let mut d = Self::with_hasher(S::default());
        for (k, v) in iter {
            d.insert(k, v);
        }
        d
    }
}

impl<K, V, S> Extend<(K, V)> for RDict<K, V, S>
where
    K: Hash + Eq + Copy + EntryDummy + GcRefOffsets + DirectCompare,
    V: Copy + EntryDummy + GcRefOffsets,
    S: RDictKeyHash<K>,
    (K, V): GcEntriesType,
{
    fn extend<I: IntoIterator<Item = (K, V)>>(&mut self, iter: I) {
        for (k, v) in iter {
            self.insert(k, v);
        }
    }
}

/// `ll_dict_copy`: allocate `len(d.entries)` items, copy the used prefix, barrier.
///
/// `ll_dict_copy` takes the GC pointer of the source; `pop_roots` restores
/// `d.entries` / `d.indexes`. A stack-owned source needs the same write-back
/// (`copy_from`); `&mut self` is the mutable origin for that store.
impl<K, V, S> RDict<K, V, S>
where
    K: Copy + GcRefOffsets,
    V: Copy + GcRefOffsets,
    S: Clone,
    (K, V): GcEntriesType,
{
    pub fn clone_rooted(&mut self) -> Self {
        // `ll_dict_copy`: `if dict.num_live_items == 0: return ll_newdict(DICT)`.
        if self.num_live_items == 0 {
            return Self::with_hasher(self.hash_builder.clone());
        }
        let n = self.allocated_len();
        let _roots = crate::gc_roots::push_roots();
        let entries_slot = self.pin_table_and_entries();
        // `ll_dict_copy`: `pop_roots` restores a stack-owned source's
        // `d.entries` / `d.indexes` (`copy_from` uses the same helper).
        let entries = if n == 0 {
            std::ptr::null_mut()
        } else {
            let entries = alloc_entries::<K, V>(n);
            self.reload_table_and_entries(entries_slot);
            if crate::gc_hook::gc_alloc_failed_pending() && entries.is_null() {
                return Self::with_hasher(self.hash_builder.clone());
            }
            // rordereddict.py `ll_dict_copy`: `rgc.ll_arraycopy(dict.entries,
            // newdict.entries, 0, 0, newdict.num_ever_used_items)`.
            unsafe {
                ll_arraycopy(
                    pinned_entries(entries_slot),
                    entries,
                    0,
                    0,
                    self.num_ever_used_items,
                );
            }

            entries
        };
        // The new array is a livevar across the index-block copy and the
        // hasher clone; read it back from its slot after them.
        let new_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(entries as crate::pyobject::PyObjectRef);
        self.reload_table_and_entries(entries_slot);
        let indexes = self.clone_index_block();
        self.reload_table_and_entries(entries_slot);
        if crate::gc_hook::gc_alloc_failed_pending() && indexes.is_null() {
            return Self::with_hasher(self.hash_builder.clone());
        }
        let indexes_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(indexes as PyObjectRef);
        let hash_builder = self.hash_builder.clone();
        Self {
            indexes: crate::gc_roots::shadow_stack_get(indexes_slot) as *mut TypedItemsBlock,
            entries: pinned_entries(new_slot),
            num_live_items: self.num_live_items,
            num_ever_used_items: self.num_ever_used_items,
            resize_counter: self.resize_counter,
            generation: self.generation,
            hash_builder,
        }
    }
}

impl<K, V, S> Drop for RDict<K, V, S> {
    fn drop(&mut self) {
        // `_ll_free_entries` does not free the entries array. It is GC-owned,
        // or an immortal `malloc_typed` fallback. A GC-owned index block is
        // the same: `dealloc_typed_items_block` no-ops when the collector
        // owns it, and frees the std-alloc fallback.
        unsafe { dealloc_typed_items_block(self.indexes) };
        self.indexes = std::ptr::null_mut();
        self.entries = std::ptr::null_mut();
    }
}

impl<K: std::fmt::Debug, V: std::fmt::Debug, S> std::fmt::Debug for RDict<K, V, S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}

impl<'a, K, V, S> IntoIterator for &'a RDict<K, V, S> {
    type Item = (&'a K, &'a V);
    type IntoIter = LiveIter<'a, K, V>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// Owned walk of the live items. `K` and `V` are `Copy`; the entries array
/// is not freed (`_ll_free_entries`).
pub struct OwnedLiveIter<K, V> {
    ptr: *const Entry<K, V>,
    index: usize,
    end: usize,
    _mark: std::marker::PhantomData<(K, V)>,
}

unsafe impl<K: Send, V: Send> Send for OwnedLiveIter<K, V> {}
unsafe impl<K: Sync, V: Sync> Sync for OwnedLiveIter<K, V> {}

impl<K: Copy, V: Copy> Iterator for OwnedLiveIter<K, V> {
    type Item = (K, V);
    fn next(&mut self) -> Option<Self::Item> {
        while self.index < self.end {
            let i = self.index;
            self.index += 1;
            let entry = unsafe { &*self.ptr.add(i) };
            if entry.f_valid {
                return Some((entry.key, entry.value));
            }
        }
        None
    }
}

impl<K, V, S> IntoIterator for RDict<K, V, S>
where
    K: Copy,
    V: Copy,
{
    type Item = (K, V);
    type IntoIter = OwnedLiveIter<K, V>;
    fn into_iter(self) -> Self::IntoIter {
        let iter = OwnedLiveIter {
            ptr: self.entry_ptr(),
            index: 0,
            end: self.num_ever_used_items,
            _mark: std::marker::PhantomData,
        };
        // Drop nulls `entries` and releases `indexes`; it does not free the
        // entries array. The iterator holds `entry_ptr`.
        iter
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perturb_probes_can_revisit_slots_before_covering_the_table() {
        #[derive(Default)]
        struct CollisionHasher;
        impl Hasher for CollisionHasher {
            fn finish(&self) -> u64 {
                0x3a18_dd5a_e3c4_5eb9
            }
            fn write(&mut self, _: &[u8]) {}
        }
        impl RDictKeyHash<u64> for std::hash::BuildHasherDefault<CollisionHasher> {}
        let mut d: RDict<u64, u64, std::hash::BuildHasherDefault<CollisionHasher>> = RDict::new();
        for key in 0..10 {
            d.insert(key, key);
        }
        assert_eq!(d.index_len(), 16);
        check_invariants(&d);
        // The tenth distinct slot is reached after 20 probes, despite the
        // index table having only 16 slots. The perturb prefix revisits slots.
        assert_eq!(d.remove(&9), Some(9));
        assert!(d.reindex(16));
        check_invariants(&d);
        for key in 0..9 {
            assert_eq!(d.remove(&key), Some(key));
        }
        check_invariants(&d);
    }

    #[test]
    fn ll_dict_len_returns_num_live_items() {
        let mut d: RDict<u64, u64> = RDict::new();
        assert_eq!(ll_dict_len(&d), 0);
        d.insert(1, 2);
        d.insert(3, 4);
        assert_eq!(ll_dict_len(&d), 2);
        assert_eq!(ll_dict_len(&d), d.num_live_items);
        assert_eq!(d.remove(&1), Some(2));
        assert_eq!(ll_dict_len(&d), 1);
    }

    #[test]
    fn found_value_store_is_field_sensitive() {
        let mut scalar: RDict<u64, u64> = RDict::new();
        scalar.insert(1, 10);
        scalar.insert(1, 20);
        assert_eq!(unsafe { scalar.getitem(&1) }, Some(20));
        assert_eq!(scalar.len(), 1);

        assert!(!<() as GcRefOffsets>::NEEDS_WRITE_BARRIER);
        assert!(!<u64 as GcRefOffsets>::NEEDS_WRITE_BARRIER);
        assert!(<crate::pyobject::PyObjectRef as GcRefOffsets>::NEEDS_WRITE_BARRIER);
    }

    #[test]
    fn num_live_items_offset_is_stable_across_hasher_instantiations() {
        use std::hash::BuildHasherDefault;
        use std::mem::offset_of;

        type Zst = BuildHasherDefault<std::collections::hash_map::DefaultHasher>;
        let zst = offset_of!(RDict<u64, u64, Zst>, num_live_items);
        let random = offset_of!(RDict<u64, u64, RandomState>, num_live_items);
        assert_eq!(zst, random);
        assert_eq!(zst, offset_of!(RDict<u64, u64>, num_live_items));
        assert_eq!(
            zst,
            offset_of!(crate::dictmultiobject::ObjectDictStorage, num_live_items)
        );
        assert_eq!(
            zst,
            offset_of!(crate::dictmultiobject::IntDictStorage, num_live_items)
        );
        assert_eq!(
            zst,
            offset_of!(crate::dictmultiobject::BytesDictStorage, num_live_items)
        );
        assert_eq!(
            zst,
            offset_of!(crate::dictmultiobject::UnicodeDictStorage, num_live_items)
        );
        assert_eq!(
            zst,
            offset_of!(crate::identitydict::IdentityDictStorage, num_live_items)
        );
    }

    unsafe fn custom_eq_a(_: PyObjectRef, _: PyObjectRef) -> bool {
        true
    }
    unsafe fn custom_hash_a(_: PyObjectRef) -> i64 {
        1
    }
    unsafe fn custom_eq_b(_: PyObjectRef, _: PyObjectRef) -> bool {
        false
    }
    unsafe fn custom_hash_b(_: PyObjectRef) -> i64 {
        2
    }

    fn assert_custom_hasher_fns(
        hasher: crate::dictmultiobject::ObjectKeyBuildHasher,
        eq: crate::dictmultiobject::ObjectKeyEqFn,
        hash: crate::dictmultiobject::ObjectKeyHashFn,
    ) {
        assert!(std::ptr::fn_addr_eq(hasher.fnkeyeq, eq));
        assert!(std::ptr::fn_addr_eq(hasher.fnkeyhash, hash));
    }

    #[test]
    fn rdict_custom_hasher_callbacks_survive_in_place_copy_and_clone() {
        use crate::dictmultiobject::{
            CachedObjectDigestBuildHasher, ObjectKey, ObjectKeyBuildHasher,
        };
        use std::mem::{MaybeUninit, size_of};

        type Custom = RDict<ObjectKey, PyObjectRef, ObjectKeyBuildHasher>;
        type Digest = RDict<ObjectKey, PyObjectRef, CachedObjectDigestBuildHasher>;
        assert_eq!(
            size_of::<Custom>(),
            size_of::<Digest>() + 2 * size_of::<usize>()
        );

        let callbacks = ObjectKeyBuildHasher::with_callbacks(custom_eq_a, custom_hash_a);
        let mut uninit = MaybeUninit::<Custom>::uninit();
        unsafe {
            rdict_ll_newdict_custom_in_place(uninit.as_mut_ptr(), callbacks);
        }
        let mut from_in_place = unsafe { uninit.assume_init() };
        assert_custom_hasher_fns(from_in_place.hash_builder, custom_eq_a, custom_hash_a);

        let mut from_with_hasher = Custom::with_hasher(callbacks);
        assert_custom_hasher_fns(from_with_hasher.hash_builder, custom_eq_a, custom_hash_a);

        let mut copy_dest = Custom::with_hasher(ObjectKeyBuildHasher::with_callbacks(
            custom_eq_b,
            custom_hash_b,
        ));
        copy_dest.copy_from(&mut from_in_place);
        assert_custom_hasher_fns(copy_dest.hash_builder, custom_eq_a, custom_hash_a);

        let cloned = from_with_hasher.clone_rooted();
        assert_custom_hasher_fns(cloned.hash_builder, custom_eq_a, custom_hash_a);
    }

    // a reference model: insertion-ordered Vec + linear lookup
    #[derive(Default)]
    struct Model {
        items: Vec<(u64, u64)>,
    }
    impl Model {
        fn insert(&mut self, k: u64, v: u64) {
            match self.items.iter_mut().find(|e| e.0 == k) {
                Some(e) => e.1 = v,
                None => self.items.push((k, v)),
            }
        }
        fn remove(&mut self, k: u64) -> Option<u64> {
            let i = self.items.iter().position(|e| e.0 == k)?;
            Some(self.items.remove(i).1)
        }
        fn pop(&mut self) -> Option<(u64, u64)> {
            self.items.pop()
        }
        fn move_to_end(&mut self, k: u64, last: bool) -> bool {
            let Some(i) = self.items.iter().position(|e| e.0 == k) else {
                return false;
            };
            let e = self.items.remove(i);
            if last {
                self.items.push(e);
            } else {
                self.items.insert(0, e);
            }
            true
        }
    }

    fn check_invariants<S: RDictKeyHash<u64>>(d: &RDict<u64, u64, S>) {
        // every live slot is found by its own key, and at the slot it lives in
        let mut live = 0;
        for slot in 0..d.entry_slots() {
            if let Some((k, _)) = d.get_slot(slot) {
                live += 1;
                assert_eq!(d.index_of(k), Some(slot), "slot {slot} not reachable");
            }
        }
        assert_eq!(live, d.len(), "num_live_items disagrees with the entries");
        // the index table names each live slot exactly once, and no dead one
        if d.index_len() != 0 {
            let mut named = vec![0usize; d.entry_slots()];
            for ix in d.index_words() {
                if ix >= VALID_OFFSET {
                    let slot = (ix - VALID_OFFSET) as usize;
                    assert!(
                        slot < d.entry_slots(),
                        "index names slot {slot} past the end"
                    );
                    assert!(d.is_valid_slot(slot), "index names dead slot {slot}");
                    named[slot] += 1;
                }
            }
            for slot in 0..d.entry_slots() {
                if d.is_valid_slot(slot) {
                    assert_eq!(named[slot], 1, "slot {slot} named {} times", named[slot]);
                }
            }
            assert!(is_index_size(d.index_len()));
            assert!(
                d.index_words().contains(&FREE),
                "index table has no FREE slot left"
            );
        }
        // the trailing slot is never a tombstone
        if d.entry_slots() > 0 {
            assert!(d.is_valid_slot(d.entry_slots() - 1), "trailing tombstone");
        }
    }

    fn same(d: &RDict<u64, u64>, m: &Model) {
        assert_eq!(d.len(), m.items.len(), "len");
        let got: Vec<(u64, u64)> = d.iter().map(|(k, v)| (*k, *v)).collect();
        assert_eq!(got, m.items, "order/contents");
        for (k, v) in m.items.iter() {
            assert_eq!(d.get(k), Some(v), "get({k})");
        }
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    #[test]
    fn insert_get_remove_keeps_insertion_order() {
        let mut d: RDict<u64, u64> = RDict::new();
        for i in 0..100 {
            d.insert(i, i * 10);
        }
        assert_eq!(d.len(), 100);
        for i in 0..100 {
            assert_eq!(d.get(&i), Some(&(i * 10)));
        }
        // delete every other key: the survivors keep their order
        for i in (0..100).step_by(2) {
            assert_eq!(d.remove(&i), Some(i * 10));
        }
        check_invariants(&d);
        let got: Vec<u64> = d.keys().copied().collect();
        assert_eq!(got, (0..100).filter(|i| i % 2 == 1).collect::<Vec<_>>());
    }

    #[test]
    fn hashed_insert_get_remove_agree_with_unhashed() {
        let mut hashed: RDict<u64, u64> = RDict::new();
        let mut plain: RDict<u64, u64> = RDict::new();
        for i in 0..32u64 {
            let digest = hashed.hash_of(&i);
            hashed.insert_with_hash(digest, i, i * 10);
            plain.insert(i, i * 10);
            assert_eq!(hashed.get_with_hash(digest, &i), plain.get(&i));
            assert_eq!(hashed.get(&i), plain.get(&i));
            assert_eq!(
                hashed.contains_with_hash(digest, &i),
                plain.contains_key(&i)
            );
            assert_eq!(hashed.index_of_with_hash(digest, &i), plain.index_of(&i));
        }
        for i in 0..32u64 {
            let digest = hashed.hash_of(&i);
            if i % 2 == 0 {
                assert_eq!(hashed.remove_with_hash(digest, &i), plain.remove(&i));
                assert_eq!(hashed.get(&i), None);
            } else {
                assert_eq!(hashed.get_with_hash(digest, &i), plain.get(&i));
            }
        }
        check_invariants(&hashed);
        check_invariants(&plain);
    }

    #[test]
    fn object_strategy_hashed_insert_probe_round_trip() {
        let mut entries = crate::dictmultiobject::object_dict_storage_new();
        let key = crate::intobject::w_int_new(7);
        let value = crate::intobject::w_int_new(11);
        let hash = 123i64;
        unsafe {
            crate::dictmultiobject::dict_entries_insert_hashed(&mut entries, hash, key, value);
            assert_eq!(
                crate::dictmultiobject::dict_entries_probe_hashed(&entries, hash, key),
                Some(value)
            );
            assert_eq!(
                crate::dictmultiobject::dict_entries_probe_hashed(
                    &entries,
                    hash.wrapping_add(1),
                    key
                ),
                None
            );
        }
    }

    #[test]
    fn insert_clean_after_more_probes_than_index_slots() {
        // Unlike the deletion regression, keep all ten entries live for
        // both clean insertion and reindexing. The tenth distinct slot for
        // this hash needs 18 probe steps in a 16-slot index table.
        #[derive(Default)]
        struct CollisionHasher;
        impl Hasher for CollisionHasher {
            fn write(&mut self, _: &[u8]) {}
            fn finish(&self) -> u64 {
                0x3c6e_f372_fe94_f82a
            }
        }
        impl RDictKeyHash<u64> for std::hash::BuildHasherDefault<CollisionHasher> {}
        let mut d: RDict<u64, u64, std::hash::BuildHasherDefault<CollisionHasher>> =
            RDict::default();
        for k in 0..10 {
            d.insert_known_absent(k, k);
        }
        assert_eq!(d.index_len(), 16);
        check_invariants(&d);
        // Reindexing uses the same clean-insert probe, without changing
        // the hash or the number of free index slots in this fixture.
        assert!(d.reindex(16));
        check_invariants(&d);
        assert_eq!(
            d.keys().copied().collect::<Vec<_>>(),
            (0..10).collect::<Vec<_>>()
        );
    }

    #[test]
    fn insert_after_reindex_still_names_the_new_slot() {
        let mut d: RDict<u64, u64> = RDict::new();
        for i in 0..32 {
            d.insert(i, i);
        }
        for i in 0..24 {
            d.remove(&i);
        }
        for i in 100..116 {
            d.insert(i, i);
        }
        check_invariants(&d);
        assert_eq!(d.get(&115), Some(&115));
        assert_eq!(d.remove(&115), Some(115));
        check_invariants(&d);
    }

    #[test]
    fn reinsert_after_delete_appends_at_the_end() {
        let mut d: RDict<u64, u64> = RDict::new();
        for i in 0..5 {
            d.insert(i, i);
        }
        d.remove(&1);
        assert!(d.index_words().contains(&DELETED));
        d.insert(1, 99);
        // the store lookup claims the DELETED index slot it passed first
        assert!(!d.index_words().contains(&DELETED));
        let got: Vec<u64> = d.keys().copied().collect();
        assert_eq!(got, vec![0, 2, 3, 4, 1]);
        assert_eq!(d.get(&1), Some(&99));
        check_invariants(&d);
    }

    #[test]
    fn overwrite_keeps_the_original_position() {
        let mut d: RDict<u64, u64> = RDict::new();
        for i in 0..5 {
            d.insert(i, i);
        }
        let index = d.index_words();
        d.insert(1, 99);
        assert_eq!(d.get(&1), Some(&99));
        assert_eq!(d.index_words(), index);
        let got: Vec<u64> = d.keys().copied().collect();
        assert_eq!(got, vec![0, 1, 2, 3, 4]);
    }

    /// `_ll_dict_setitem_lookup_done` calls `_ll_dict_rescue` when an
    /// allocation fails between the lookup's claim and the entry store.
    #[test]
    fn a_rescue_after_the_claim_drops_it() {
        let mut d: RDict<u64, u64> = RDict::new();
        for i in 0..8 {
            d.insert(i, i);
        }
        d.remove(&3);
        let hash = d.hash_of(&8);
        assert_eq!(unsafe { ll_dict_lookup_store(&mut d, hash, &8) }, -1);
        assert!(d.index_words().contains(&(d.next_slot() + VALID_OFFSET)));
        let index = d.indexes;
        ll_dict_rescue(&mut d);
        assert_eq!(d.indexes, index, "the rescue allocates nothing");
        assert!(!d.index_words().contains(&(d.next_slot() + VALID_OFFSET)));
        check_invariants(&d);
        d.insert(8, 80);
        assert_eq!(d.get(&8), Some(&80));
        check_invariants(&d);
    }

    #[test]
    fn setitem_replaces_a_live_value_and_inserts_a_new_key() {
        let mut d: RDict<u64, u64> = RDict::new();
        d.setitem(1, 10);
        d.setitem(2, 20);
        d.setitem(1, 11);
        assert_eq!(d.len(), 2);
        assert_eq!(d.get(&1), Some(&11));
        assert_eq!(d.get(&2), Some(&20));

        let mut d: RDict<u64, u64> = RDict::new();
        d.setitem(1, 1);
        d.setitem(2, 2);
        d.setitem(3, 3);
        d.remove(&2);
        d.insert_known_absent(4, 4);
        assert_eq!(d.get(&1), Some(&1));
        assert_eq!(d.get(&2), None);
        assert_eq!(d.get(&3), Some(&3));
        assert_eq!(d.get(&4), Some(&4));
        check_invariants(&d);
    }

    #[test]
    fn draining_a_dict_frees_its_slots() {
        let mut d: RDict<u64, u64> = RDict::new();
        for i in 0..20_000 {
            d.insert(i, i);
        }
        for i in 0..20_000 {
            assert_eq!(d.remove(&i), Some(i));
        }
        assert!(d.is_empty());
        assert_eq!(d.entry_slots(), 0);
        check_invariants(&d);
        // and the dict still works afterwards
        d.insert(7, 7);
        assert_eq!(d.get(&7), Some(&7));
        check_invariants(&d);
    }

    #[test]
    fn deleting_from_the_front_compacts_eventually() {
        // deleting the *oldest* key never trims the tail, so this is the case that
        // relies on the resize-time compaction
        let mut d: RDict<u64, u64> = RDict::new();
        for i in 0..10_000 {
            d.insert(i, i);
        }
        for i in 0..9_000 {
            d.remove(&i);
        }
        assert_eq!(d.len(), 1_000);
        assert!(
            d.entry_slots() < 4_000,
            "tombstones never compacted: {} slots for {} pairs",
            d.entry_slots(),
            d.len()
        );
        check_invariants(&d);
    }

    #[test]
    fn pop_takes_the_last_live_pair() {
        let mut d: RDict<u64, u64> = RDict::new();
        for i in 0..10 {
            d.insert(i, i);
        }
        d.remove(&9);
        d.remove(&8);
        assert_eq!(d.pop(), Some((7, 7)));
        assert_eq!(d.len(), 7);
        check_invariants(&d);
        while d.pop().is_some() {}
        assert!(d.is_empty());
    }

    #[test]
    fn move_to_end_both_ways() {
        let mut d: RDict<u64, u64> = RDict::new();
        for i in 0..5 {
            d.insert(i, i);
        }
        assert_eq!(d.move_to_end(&1, true), Some(true));
        assert_eq!(d.keys().copied().collect::<Vec<_>>(), vec![0, 2, 3, 4, 1]);
        assert_eq!(d.move_to_end(&3, false), Some(true));
        assert_eq!(d.keys().copied().collect::<Vec<_>>(), vec![3, 0, 2, 4, 1]);
        assert_eq!(d.move_to_end(&99, true), None);
        assert_eq!(d.move_to_end(&1, true), Some(false), "already last");
        assert_eq!(d.move_to_end(&3, false), Some(false), "already first");
        check_invariants(&d);
    }

    #[test]
    fn remove_slot_and_index_of_agree() {
        let mut d: RDict<u64, u64> = RDict::new();
        for i in 0..50 {
            d.insert(i, i);
        }
        let slot = d.index_of(&30).unwrap();
        assert_eq!(d.get_slot(slot).map(|(k, _)| *k), Some(30));
        assert_eq!(d.slot_value(slot), 30);
        assert_eq!(d.remove_slot(slot), Some((30, 30)));
        assert_eq!(d.remove_slot(slot), None);
        assert_eq!(d.index_of(&30), None);
        check_invariants(&d);
    }

    #[test]
    fn differential_against_the_model() {
        for seed in 1..=8u64 {
            let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
            let mut d: RDict<u64, u64> = RDict::new();
            let mut m = Model::default();
            for step in 0..8_000 {
                let k = rng.next() % 300;
                match rng.next() % 10 {
                    0..=4 => {
                        let v = rng.next();
                        d.insert(k, v);
                        m.insert(k, v);
                        assert_eq!(d.get(&k), Some(&v), "insert at step {step}");
                    }
                    5..=7 => {
                        assert_eq!(d.remove(&k), m.remove(k), "remove at step {step}");
                    }
                    8 => {
                        assert_eq!(d.pop(), m.pop(), "pop at step {step}");
                    }
                    _ => {
                        let last = rng.next() % 2 == 0;
                        assert_eq!(
                            d.move_to_end(&k, last).is_some(),
                            m.move_to_end(k, last),
                            "move_to_end at step {step}"
                        );
                    }
                }
                if step % 97 == 0 {
                    same(&d, &m);
                    check_invariants(&d);
                }
            }
            same(&d, &m);
            check_invariants(&d);
        }
    }

    #[test]
    fn clear_then_reuse() {
        let mut d: RDict<u64, u64> = RDict::new();
        for i in 0..100 {
            d.insert(i, i);
        }
        d.clear();
        assert!(d.is_empty());
        assert_eq!(d.entry_slots(), 0);
        assert_eq!(d.get(&1), None);
        for i in 0..100 {
            d.insert(i, i + 1);
        }
        assert_eq!(d.len(), 100);
        assert_eq!(d.get(&99), Some(&100));
        check_invariants(&d);
    }

    #[test]
    fn borrowed_lookup_key() {
        let mut d: RDict<u64, u64> = RDict::default();
        d.insert(1, 1);
        d.insert(2, 2);
        assert_eq!(d.get(&1), Some(&1));
        assert_eq!(d.remove(&2), Some(2));
        assert_eq!(d.get(&2), None);
    }

    #[test]
    fn iteration_helpers_skip_tombstones() {
        let mut d: RDict<u64, u64> = RDict::new();
        for i in 0..10 {
            d.insert(i, i);
        }
        d.remove(&3);
        d.remove(&5);
        assert_eq!(d.iter().count(), 8);
        assert_eq!(d.values().copied().sum::<u64>(), 45 - 3 - 5);
        for v in d.values_mut() {
            *v += 1;
        }
        assert_eq!(d.get(&4), Some(&5));
        let slots: Vec<usize> = d.iter_slots().map(|(s, _, _)| s).collect();
        assert_eq!(slots, vec![0, 1, 2, 4, 6, 7, 8, 9]);
    }

    #[test]
    fn slot_cursors_walk_both_ways() {
        let mut d: RDict<u64, u64> = RDict::new();
        for i in 0..10 {
            d.insert(i, i);
        }
        d.remove(&0);
        d.remove(&3);
        d.remove(&9);
        let mut fwd = Vec::new();
        let mut cur = 0;
        while let Some(s) = d.next_valid_slot(cur) {
            fwd.push(*d.get_slot(s).unwrap().0);
            cur = s + 1;
        }
        assert_eq!(fwd, vec![1, 2, 4, 5, 6, 7, 8]);
        let mut rev = Vec::new();
        let mut cur = usize::MAX;
        while let Some(s) = d.prev_valid_slot(cur) {
            rev.push(*d.get_slot(s).unwrap().0);
            cur = s;
        }
        let mut expect = fwd.clone();
        expect.reverse();
        assert_eq!(rev, expect);
        assert_eq!(fwd.len(), d.len());
    }

    #[test]
    fn ll_dictprev_clamps_cursor_above_num_ever_used_items() {
        let mut d: RDict<u64, u64> = RDict::new();
        for i in 0..5 {
            d.insert(i, i);
        }
        let n = d.entry_slots();
        assert_eq!(ll_dictprev(&d, n), ll_dictprev(&d, n + 10));
        assert_eq!(ll_dictprev(&d, usize::MAX), ll_dictprev(&d, n));
        assert_eq!(ll_dictprev(&d, n), 4);
        d.clear();
        d.insert(10, 10);
        d.insert(20, 20);
        assert_eq!(ll_dictprev(&d, usize::MAX), 1);
        assert_eq!(ll_dictprev(&d, d.entry_slots() + 100), 1);
    }

    #[test]
    fn into_iterator_impls_skip_tombstones() {
        let mut d: RDict<u64, u64> = RDict::new();
        for i in 0..6 {
            d.insert(i, i * 2);
        }
        d.remove(&2);
        let borrowed: Vec<(u64, u64)> = (&d).into_iter().map(|(k, v)| (*k, *v)).collect();
        assert_eq!(borrowed, vec![(0, 0), (1, 2), (3, 6), (4, 8), (5, 10)]);
        let owned: Vec<(u64, u64)> = d.into_iter().collect();
        assert_eq!(owned, borrowed);
    }

    #[test]
    fn iterators_are_double_ended() {
        let mut d: RDict<u64, u64> = RDict::new();
        for i in 0..6 {
            d.insert(i, i);
        }
        d.remove(&2);
        assert_eq!(
            d.iter().rev().map(|(k, _)| *k).collect::<Vec<_>>(),
            vec![5, 4, 3, 1, 0]
        );
        assert_eq!(
            d.keys().rev().copied().collect::<Vec<_>>(),
            vec![5, 4, 3, 1, 0]
        );
        assert_eq!(
            d.values().rev().copied().collect::<Vec<_>>(),
            vec![5, 4, 3, 1, 0]
        );
        assert_eq!(
            d.iter_slots().rev().map(|(s, _, _)| s).collect::<Vec<_>>(),
            vec![5, 4, 3, 1, 0]
        );
        for v in d.values_mut().rev().take(1) {
            *v = 99;
        }
        assert_eq!(d.get(&5), Some(&99));
    }

    /// `ll_dict_resize` quadruples: `num_extra` is `num_live_items + 1`, not 1,
    /// so `new_estimate` is `(2n + 1) * 2` and each new index table is four
    /// times the last.  Passing 1 halves the estimate and turns the cadence
    /// into a doubling — same final size, but every intermediate table is
    /// rebuilt, which is a full rehash of every live key.
    #[test]
    fn resize_quadruples_the_index_table() {
        let mut d: RDict<u64, u64> = RDict::new();
        let mut sizes = vec![];
        for i in 0..20_000u64 {
            d.insert(i, i);
            if sizes.last() != Some(&d.index_len()) {
                sizes.push(d.index_len());
            }
        }
        assert!(sizes.len() >= 4, "too few resizes to judge: {sizes:?}");
        for pair in sizes.windows(2) {
            assert_eq!(pair[1], pair[0] * 4, "not a quadrupling: {sizes:?}");
        }
    }

    /// `ll_prepare_dict_update` resizes at once when the new items outnumber
    /// the room left, and leaves a table that already has as many live items
    /// as the update brings.
    #[test]
    fn prepare_update_sizes_the_index_once() {
        let mut d: RDict<u64, u64> = RDict::new();
        ll_prepare_dict_update(&mut d, 1000);
        let size = d.index_len();
        assert_eq!(size, 2048);
        for i in 0..1000u64 {
            d.insert(i, i);
        }
        assert_eq!(d.index_len(), size, "the update resized again");
        ll_prepare_dict_update(&mut d, 1000);
        assert_eq!(d.index_len(), size);
        assert_eq!(d.len(), 1000);
        assert_eq!(d.get(&999), Some(&999));
    }

    /// `ll_dict_clear` *replaces* the entry array, so
    /// the old one is released; and it keeps an index table, because "once a
    /// dictionary has got an index, it will always have one".
    #[test]
    fn clear_releases_the_entries_and_keeps_an_index() {
        let mut d: RDict<u64, u64> = RDict::new();
        for i in 0..1000u64 {
            d.insert(i, i);
        }
        assert!(d.capacity() >= 1000);
        d.clear();
        assert_eq!(d.capacity(), 0, "the entry buffer was kept");
        assert_eq!(d.index_len(), DICT_INITSIZE);
        assert_eq!(d.resize_counter, (DICT_INITSIZE * 2) as isize);
        assert_eq!(d.len(), 0);
        assert_eq!(d.entry_slots(), 0);
        d.insert(7, 7);
        assert_eq!(d.get(&7), Some(&7));
        assert_eq!(d.len(), 1);
    }

    /// `entries != d.entries` (rordereddict.py:1058) fires for a *growth*, not
    /// only for a compaction: `ll_dict_grow` hands `d.entries` a new array, and
    /// a probe holding a slot number across a comparison that merely inserted
    /// has to notice.  Missing this answered a mutating `__eq__` without the
    /// restart it is owed.
    #[test]
    fn a_growth_that_reallocates_bumps_the_generation() {
        let mut d: RDict<u64, u64> = RDict::new();
        let mut growths = 0;
        for i in 0..64u64 {
            let (capacity, generation) = (d.capacity(), d.generation);
            d.insert(i, i);
            if d.capacity() != capacity {
                growths += 1;
                assert_ne!(d.generation, generation, "grew at insert {i}");
            }
        }
        assert!(growths >= 2, "the entries buffer never grew");
    }

    #[test]
    fn with_capacity_sizes_the_index_table_too() {
        let mut d: RDict<u64, u64, RandomState> =
            RDict::with_capacity_and_hasher(1000, RandomState::new());
        let start = d.generation();
        for i in 0..1000 {
            d.insert(i, i);
        }
        assert_eq!(d.len(), 1000);
        assert_eq!(
            d.generation(),
            start,
            "a sized dict reindexed while filling"
        );
        check_invariants(&d);
        // and the zero case still starts empty
        let e: RDict<u64, u64, RandomState> =
            RDict::with_capacity_and_hasher(0, RandomState::new());
        assert!(e.is_empty());
        assert_eq!(e.entry_slots(), 0);
    }

    // a comparison that re-enters and reshapes the dict
    //
    // The container promises only that this cannot panic and cannot leave the
    // table inconsistent; the *answer* is allowed to be wrong, because the
    // caller that can reach this (`callback_free_dict_op!`) throws it away and
    // redoes the operation through `scan_dict_key_reentrant`.  See
    // `RDict::lookup`.
    thread_local! {
        static REENTER: std::cell::Cell<*mut RDict<Nasty, u64>> =
            const { std::cell::Cell::new(std::ptr::null_mut()) };
        static FIRED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    #[derive(Clone, Copy, Debug)]
    struct Nasty(u64);

    impl EntryDummy for Nasty {
        fn dummy() -> Self {
            Nasty(0)
        }
    }

    impl GcEntriesType for (Nasty, u64) {
        fn entries_gc_type_id() -> u32 {
            0
        }
    }

    impl GcRefOffsets for Nasty {
        const GC_REF_OFFSETS: &'static [usize] = &[];
        const NEEDS_WRITE_BARRIER: bool = false;

        fn gc_word(self) -> crate::gc_hook::GCREF {
            std::ptr::null_mut()
        }

        fn with_gc_word(self, word: crate::gc_hook::GCREF) -> Self {
            let _ = word;
            self
        }
    }

    impl Hash for Nasty {
        fn hash<H: Hasher>(&self, state: &mut H) {
            // every key into one bucket run, so a probe has to walk
            state.write_u64(0);
        }
    }
    impl PartialEq for Nasty {
        fn eq(&self, other: &Self) -> bool {
            let d = REENTER.with(|c| c.replace(std::ptr::null_mut()));
            let mine = self.0;
            if !d.is_null() {
                FIRED.with(|c| c.set(c.get() + 1));
                unsafe {
                    for i in 100..160 {
                        (*d).insert(Nasty(i), i);
                    }
                    (*d).remove(&Nasty(101));
                }
                // `other` may point into the entry array the burst above
                // reallocated, so do not read it after
                return false;
            }
            mine == other.0
        }
    }
    impl Eq for Nasty {}

    impl DirectCompare for Nasty {
        fn direct_compare(&self, key: &Self) -> bool {
            self.0 == key.0
        }
    }

    #[test]
    fn a_reshaping_comparison_leaves_the_table_consistent() {
        let mut d: RDict<Nasty, u64> = RDict::new();
        for i in 0..40 {
            d.insert(Nasty(i), i);
        }
        let raw: *mut RDict<Nasty, u64> = &mut d;
        REENTER.with(|c| c.set(raw));
        let _ = d.get(&Nasty(39));
        assert_eq!(
            FIRED.with(|c| c.get()),
            1,
            "the reentrant comparison never ran"
        );
        // the answer above is not promised; the table is
        assert_eq!(d.len(), 99);
        assert_eq!(d.entry_slots(), 100);
        let mut named = vec![0usize; d.entry_slots()];
        for ix in d.index_words() {
            if ix >= VALID_OFFSET {
                let slot = (ix - VALID_OFFSET) as usize;
                assert!(d.is_valid_slot(slot), "index names dead slot {slot}");
                named[slot] += 1;
            }
        }
        for slot in 0..d.entry_slots() {
            if d.is_valid_slot(slot) {
                assert_eq!(named[slot], 1, "slot {slot} named {} times", named[slot]);
            }
        }
        // and every key is still reachable once the mutation is over
        for i in 0..40 {
            assert_eq!(d.get(&Nasty(i)).copied(), Some(i), "lost original key {i}");
        }
        for i in 102..160 {
            assert_eq!(d.get(&Nasty(i)).copied(), Some(i), "lost inserted key {i}");
        }
        assert_eq!(d.get(&Nasty(101)).copied(), None);
    }

    #[test]
    fn a_deleted_slot_is_invalid_and_cleared() {
        let mut d: RDict<u64, u64> = RDict::new();
        d.insert(1, 10);
        d.insert(2, 20);
        d.insert(3, 30);
        assert_eq!(d.remove(&2), Some(20));
        assert!(!d.entry_valid(1));
        assert_eq!(d.key_at(1), 0);
        assert_eq!(d.slot_value(1), 0);
        let got: Vec<(u64, u64)> = d.iter().map(|(k, v)| (*k, *v)).collect();
        assert_eq!(got, vec![(1, 10), (3, 30)]);
    }

    #[test]
    fn one_hash_for_every_key_still_finds_them() {
        let mut d: RDict<Nasty, u64> = RDict::new();
        for i in 0..100 {
            d.insert(Nasty(i), i);
        }
        d.remove(&Nasty(50));
        for i in 0..100 {
            let want = if i == 50 { None } else { Some(i) };
            assert_eq!(d.get(&Nasty(i)).copied(), want, "colliding key {i}");
        }
    }

    /// Probe/stored key whose `Eq` is the payload and whose key word is `word`.
    /// `ll_dict_lookup` direct-compares `word` and hash-gates `equivalent`.
    #[derive(Clone, Copy, Debug)]
    struct SplitKey {
        word: u64,
        payload: u64,
    }

    impl EntryDummy for SplitKey {
        fn dummy() -> Self {
            SplitKey {
                word: 0,
                payload: 0,
            }
        }
    }

    impl GcEntriesType for (SplitKey, u64) {
        fn entries_gc_type_id() -> u32 {
            0
        }
    }

    impl GcRefOffsets for SplitKey {
        const GC_REF_OFFSETS: &'static [usize] = &[];
        const NEEDS_WRITE_BARRIER: bool = false;

        fn gc_word(self) -> crate::gc_hook::GCREF {
            std::ptr::null_mut()
        }

        fn with_gc_word(self, word: crate::gc_hook::GCREF) -> Self {
            let _ = word;
            self
        }
    }

    impl Hash for SplitKey {
        fn hash<H: Hasher>(&self, state: &mut H) {
            self.word.hash(state);
        }
    }

    impl PartialEq for SplitKey {
        fn eq(&self, other: &Self) -> bool {
            self.payload == other.payload
        }
    }

    impl Eq for SplitKey {}

    impl DirectCompare for SplitKey {
        fn direct_compare(&self, key: &Self) -> bool {
            self.word == key.word
        }
    }

    fn same_bucket_hash(hash: u64) -> u64 {
        hash ^ 16
    }

    #[test]
    fn direct_compare_finds_same_key_word_when_lookup_hash_differs() {
        let mut d: RDict<SplitKey, u64> = RDict::new();
        let key = SplitKey {
            word: 1,
            payload: 99,
        };
        d.insert_with_hash(3, key, 42);
        let lookup_hash = same_bucket_hash(3);
        assert_ne!(lookup_hash, 3);
        assert_eq!(d.index_of_with_hash(lookup_hash, &key), Some(0));
        d.insert_with_hash(lookup_hash, key, 43);
        assert_eq!((d.len(), d.slot_value(0)), (1, 43));
    }

    #[test]
    fn keyeq_stays_hash_gated_when_key_word_differs() {
        let mut d: RDict<SplitKey, u64> = RDict::new();
        let stored = SplitKey {
            word: 1,
            payload: 99,
        };
        let probe = SplitKey {
            word: 2,
            payload: 99,
        };
        d.insert_with_hash(3, stored, 42);
        assert_eq!(d.index_of_with_hash(3, &probe), Some(0));
        d.insert_with_hash(3, probe, 43);
        assert_eq!((d.len(), d.slot_value(0)), (1, 43));
        let lookup_hash = same_bucket_hash(3);
        assert_eq!(d.index_of_with_hash(lookup_hash, &probe), None);
        d.insert_with_hash(lookup_hash, probe, 44);
        assert_eq!(d.len(), 2);
    }

    #[test]
    fn scalar_key_hash_helper_takes_the_key_by_value() {
        let mut d: RDict<i64, (), crate::dictmultiobject::IntKeyHash> = RDict::new();
        let h: fn(&RDict<i64, (), _>, i64) -> u64 = ll_dict_hash_of::<i64, (), _, i64>;
        d.insert(7, ());
        let h7 = h(&d, 7);
        let h99 = h(&d, 99);
        assert!(d.contains_with_hash(h7, &7));
        assert!(!d.contains_with_hash(h99, &99));
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_object__rordereddict.rs"
    ));
}
