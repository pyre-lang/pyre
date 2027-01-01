//! RPython parity module for `rpython/jit/metainterp/counter.py`.

use crate::warmstate::{BaseJitCell, CellLink};
use majit_ir::IndexMapExt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, AtomicUsize, Ordering};

/// counter.py: JitCounter — float-based 5-way associative timetable.
///
/// Direct port of rpython/jit/metainterp/counter.py.
/// Uses f32 time values (0.0 to 1.0) instead of integer counts.
/// tick(hash, increment) adds increment; fires when >= 1.0.
/// 5-way associative cache indexed by _get_index(hash), matched by
/// _get_subhash(hash). MRU promotion via _swap.
///
/// counter.py DEFAULT_SIZE = 2048
pub const DEFAULT_SIZE: usize = 2048;

/// counter.py ENTRY: 5 (f32 time, u16 subhash) pairs per bucket.
const ASSOCIATIVITY: usize = 5;

/// counter.py UINT32MAX = 2 ** 32 - 1
const UINT32MAX: u64 = 0xFFFF_FFFF;

static MINOR_COLLECTION_STEP: AtomicUsize = AtomicUsize::new(0);
static DECAY_GENERATION: AtomicUsize = AtomicUsize::new(0);

/// counter.py invoke_after_minor_collection
///
/// This runs inside a minor collection, so it must not allocate a GC object,
/// touch the counter table or acquire a lock whose holder can reach a
/// safepoint.
fn invoke_after_minor_collection() {
    let step = MINOR_COLLECTION_STEP.fetch_add(1, Ordering::Relaxed) + 1;
    if step == 32 {
        MINOR_COLLECTION_STEP.store(0, Ordering::Relaxed);
        DECAY_GENERATION.fetch_add(1, Ordering::Relaxed);
    }
    if majit_gc::rgil::gil_disabled() {
        crate::memmgr::collect_evicted_loops();
    }
}

/// A single-precision time kept in an atomic word. Loads and stores are relaxed: the timetable is lossy, so a
/// tick that races with another one may be dropped.
#[derive(Default)]
struct AtomicF32(AtomicU32);

impl AtomicF32 {
    #[inline(always)]
    fn get(&self) -> f32 {
        f32::from_bits(self.0.load(Ordering::Relaxed))
    }

    #[inline(always)]
    fn set(&self, value: f32) {
        self.0.store(value.to_bits(), Ordering::Relaxed);
    }
}

/// One timetable entry: 5-way associative (time, subhash) pairs.
/// counter.py ENTRY struct.
#[derive(Default)]
struct Entry {
    /// counter.py: times — f32 timing values, 0.0 to 1.0.
    times: [AtomicF32; ASSOCIATIVITY],
    /// counter.py: subhashes — lower 16 bits of the hash.
    subhashes: [AtomicU16; ASSOCIATIVITY],
}

impl Entry {
    #[inline(always)]
    fn subhash(&self, n: usize) -> u16 {
        self.subhashes[n].load(Ordering::Relaxed)
    }

    #[inline(always)]
    fn set_subhash(&self, n: usize, subhash: u16) {
        self.subhashes[n].store(subhash, Ordering::Relaxed);
    }

    /// counter.py _swap
    #[inline(always)]
    fn _swap(&self, n: usize) -> usize {
        let (a, b) = (self.times[n].get(), self.times[n + 1].get());
        if a > b {
            n + 1
        } else {
            self.times[n].set(b);
            self.times[n + 1].set(a);
            let (a, b) = (self.subhash(n), self.subhash(n + 1));
            self.set_subhash(n, b);
            self.set_subhash(n + 1, a);
            n
        }
    }

    /// counter.py _tick_slowpath
    fn _tick_slowpath(&self, subhash: u16) -> usize {
        if self.subhash(1) == subhash {
            self._swap(0)
        } else if self.subhash(2) == subhash {
            self._swap(1)
        } else if self.subhash(3) == subhash {
            self._swap(2)
        } else if self.subhash(4) == subhash {
            self._swap(3)
        } else {
            let mut n = 4;
            while n > 0 && self.times[n - 1].get() == 0.0 {
                n -= 1;
            }
            self.set_subhash(n, subhash);
            self.times[n].set(0.0);
            n
        }
    }

    /// counter.py tick, for the entry `_get_index` chose. A tick that fires
    /// also does `self.reset(hash)`.
    #[inline(always)]
    fn tick(&self, subhash: u16, increment: f64) -> bool {
        let n = if self.subhash(0) == subhash {
            0
        } else {
            self._tick_slowpath(subhash)
        };

        // counter.py `JitCounter.tick`: counter = float(p_entry.times[n]) + increment
        let counter: f64 = self.times[n].get() as f64 + increment;
        if counter < 1.0 {
            // counter.py `JitCounter.tick`: p_entry.times[n] = r_singlefloat(counter)
            self.times[n].set(counter as f32);
            false
        } else {
            self.reset(subhash);
            true
        }
    }

    /// counter.py reset, for the entry `_get_index` chose.
    fn reset(&self, subhash: u16) {
        for i in 0..ASSOCIATIVITY {
            if self.subhash(i) == subhash {
                self.times[i].set(0.0);
            }
        }
    }
}

/// Values that were replaced while another thread could still be reading them.
///
/// Every reader is a running mutator that holds the reference across no
/// safepoint, and a minor collection stops every running mutator. So a value
/// can be dropped once a minor collection ended after it was replaced. RPython
/// gets this from the values being GC objects.
pub(crate) struct Retired<T>(Vec<(u64, T)>);

impl<T> Default for Retired<T> {
    fn default() -> Self {
        Retired(Vec::new())
    }
}

impl<T> Retired<T> {
    pub(crate) fn push(&mut self, value: T) {
        self.0.push((majit_gc::minor_epoch(), value));
    }

    /// Take out the values no thread can still be reading.
    pub(crate) fn take_unread(&mut self) -> Vec<T> {
        let now = majit_gc::minor_epoch();
        // The oldest come first.
        let unread = self.0.partition_point(|(epoch, _)| *epoch != now);
        self.0.drain(..unread).map(|(_, value)| value).collect()
    }
}

/// What the writers of the celltable share.
#[derive(Default)]
struct CellNames {
    /// Minted cell keys → the raw bucket hash the cell lives in.
    ///
    /// Only cells that could not take their bucket's raw hash appear here, so
    /// this map is empty for every workload that never chains a bucket, and
    /// [`JitCounterInner::bucket_of`] short-circuits on
    /// [`JitCounterInner::has_minted`]. The
    /// invariant it maintains is: **`bucket_of(cell_key)` is the bucket the
    /// cell lives in** — trivially `cell_key` itself for an unminted key,
    /// because an unminted key is only ever assigned inside the bucket whose
    /// hash it equals.
    ///
    /// Upstream has no such map: it hands the cell object itself on and never
    /// re-derives it from a number. The `u64` cell-key currency pyre's callers
    /// hold is what this and [`CellNames::mint_serial`] serve.
    minted: crate::FxIndexMap<u64, u64>,
    /// Serial feeding [`JitCounterInner::mint_cell_key`]'s candidate sequence.
    mint_serial: u64,
    /// Cells that are in no chain any more. A thread may still stand on one.
    retired: Retired<Arc<BaseJitCell>>,
}

/// Timetable body of `counter.py JitCounter`.
///
/// Every thread ticks and walks chains without a lock. Chains are changed
/// under [`Self::names`], whose holder reaches no safepoint.
pub struct JitCounterInner {
    /// counter.py `JitCounter.__init__` `self.size`
    size: usize,
    /// counter.py `JitCounter.__init__` `self.shift`
    shift: u32,
    /// counter.py `JitCounter.__init__` `self.timetable`
    timetable: Box<[Entry]>,
    /// Bitmask of timetable buckets touched by `tick` or
    /// `change_current_fraction`. Only set bits can hold non-zero times, so
    /// `decay_all_counters` skips untouched buckets instead of scanning all
    /// `size * ASSOCIATIVITY` atomics. Bits are never cleared so concurrent
    /// free-threaded ticks cannot race with clearing.
    active_buckets: Box<[AtomicU64]>,
    /// counter.py `JitCounter.__init__` `self._nexthash`
    _nexthash: AtomicU64,
    /// counter.py `JitCounter.set_decay` `decay_by_mult` — the bits of an f64
    /// (Python float).
    decay_by_mult: AtomicU64,
    /// Last `DECAY_GENERATION` this counter applied. Each counter tracks its
    /// own, so a tick of one cannot consume another counter's decay.
    last_decay_generation: AtomicUsize,
    /// Held while the table is decayed. The holder reaches no safepoint.
    decaying: parking_lot::Mutex<()>,
    /// counter.py `JitCounter.__init__` `self.celltable = [None] * size` —
    /// the table of JitCell entries, recording already-compiled loops.
    /// Each slot holds the HEAD of a linked list of cells; walk
    /// `BaseJitCell::next` for the rest of a chain. The table owns one
    /// reference to each cell of a chain.
    ///
    /// The slot is `_get_index(hash)`, which "truncates the hash to 32 bits,
    /// and then keep the *highest* remaining bits" — the same call the
    /// timetable is indexed with. Truncation means one slot collects every
    /// green key whose hash agrees in those bits, not only the keys whose
    /// hashes are equal, so a chain mixes unrelated green keys by design;
    /// `counter.py` calls the result "non-lossy" because nothing is evicted
    /// to make room, not because a slot belongs to one key. Every driver's
    /// `WarmEnterState` files its cells here (`warmspot.py`
    /// `WarmRunnerDesc.jitcounter` is one object on the runner); a driver
    /// tells its own cells apart by [`BaseJitCell::jitdriver_sd`], the
    /// `isinstance(cell, JitCell)` of `warmstate.py` `get_jitcell`.
    ///
    /// A cell inside a chain is named by its own [`BaseJitCell::cell_key`],
    /// never by the slot. Upstream separates a slot's occupants with
    /// `cell.comparekey(*greenargs)` (warmstate.py), which needs the greens;
    /// a reader holding only a `u64` separates them with the cell key, because
    /// a cell key still carries the full hash the index truncation dropped.
    celltable: Box<[CellLink]>,
    /// Whether [`CellNames::minted`] holds anything.
    has_minted: AtomicBool,
    names: parking_lot::Mutex<CellNames>,
}

/// counter.py JitCounter
///
/// `Clone` is another handle to the same timetable: `warmspot.py`
/// `WarmRunnerDesc.jitcounter` is one object on the runner, and every
/// `WarmEnterState` reads it (`warmstate.py` `_compute_threshold`).
#[derive(Clone)]
pub struct JitCounter {
    inner: Arc<JitCounterInner>,
}

impl std::fmt::Debug for JitCounter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JitCounter").finish_non_exhaustive()
    }
}

impl std::ops::Deref for JitCounter {
    type Target = JitCounterInner;

    #[inline(always)]
    fn deref(&self) -> &JitCounterInner {
        &self.inner
    }
}

impl JitCounter {
    /// counter.py __init__(self, size=DEFAULT_SIZE, translator=None)
    pub fn new(size: usize) -> Self {
        JitCounter {
            inner: Arc::new(JitCounterInner::new(size)),
        }
    }

    /// True when `other` is the same timetable object.
    /// `warmspot.py` `WarmRunnerDesc.jitcounter` is one object on the runner.
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}

impl Drop for JitCounterInner {
    fn drop(&mut self) {
        for slot in &self.celltable {
            let mut link = slot.take();
            while let Some(cell) = link {
                link = cell.next.take();
            }
        }
    }
}

impl JitCounterInner {
    /// counter.py __init__(self, size=DEFAULT_SIZE, translator=None)
    fn new(size: usize) -> Self {
        majit_gc::register_after_minor_collection_hook(invoke_after_minor_collection);
        let mut shift = 16u32;
        while (UINT32MAX >> shift) != (size as u64 - 1) {
            shift += 1;
            assert!(shift < 999, "size is not a power of two <= 2**16");
        }
        JitCounterInner {
            size,
            shift,
            timetable: std::iter::repeat_with(Entry::default).take(size).collect(),
            active_buckets: (0..size.div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            _nexthash: AtomicU64::new(0),
            decay_by_mult: AtomicU64::new(1.0_f64.to_bits()),
            last_decay_generation: AtomicUsize::new(DECAY_GENERATION.load(Ordering::Relaxed)),
            decaying: parking_lot::Mutex::new(()),
            celltable: std::iter::repeat_with(CellLink::default)
                .take(size)
                .collect(),
            has_minted: AtomicBool::new(false),
            names: parking_lot::Mutex::default(),
        }
    }

    /// counter.py compute_threshold
    pub fn compute_threshold(&self, threshold: u32) -> f64 {
        if threshold == 0 {
            return 0.0;
        }
        1.0_f64 / (threshold as f64 - 0.001)
    }

    /// counter.py `self.size = size` — the entry count both tables are
    /// indexed with. `counter.py JitCounter.__init__` sizes the timetable and the celltable
    /// from this one number, so a table living outside this struct has to read
    /// it from here rather than pick its own.
    #[inline(always)]
    pub fn size(&self) -> usize {
        self.size
    }

    /// counter.py _get_index
    ///
    /// ```text
    ///  def _get_index(self, hash):
    ///      hash32 = r_uint(r_uint32(hash))  # mask off the bits higher than 32
    ///      index = hash32 >> self.shift     # shift, resulting in a value < size
    ///      return index                     # return the result as a r_uint
    /// ```
    ///
    /// Public because the timetable is not the only table this indexes:
    /// `counter.py` reads the celltable through the same call, and the
    /// two tables must agree about which entry a hash names.
    #[inline(always)]
    pub fn _get_index(&self, hash: u64) -> usize {
        let hash32 = hash as u32 as u64;
        (hash32 >> self.shift) as usize
    }

    /// counter.py _get_subhash
    #[inline(always)]
    fn _get_subhash(hash: u64) -> u16 {
        (hash & 0xFFFF) as u16
    }

    /// counter.py fetch_next_hash
    pub fn fetch_next_hash(&self) -> u64 {
        self._nexthash.fetch_add(
            1 | (1u64 << self.shift) | (1u64 << (self.shift - 16)),
            Ordering::Relaxed,
        )
    }

    #[inline(always)]
    fn decay_by_mult(&self) -> f64 {
        f64::from_bits(self.decay_by_mult.load(Ordering::Relaxed))
    }

    /// Test-only read of what `tick` would answer, without counting.
    #[cfg(test)]
    pub fn would_tick_fire(&self, hash: u64, increment: f64) -> bool {
        let elapsed = DECAY_GENERATION
            .load(Ordering::Relaxed)
            .wrapping_sub(self.last_decay_generation.load(Ordering::Relaxed));
        let index = self._get_index(hash);
        let subhash = Self::_get_subhash(hash);
        let entry = &self.timetable[index];
        for i in 0..ASSOCIATIVITY {
            if entry.subhash(i) == subhash {
                // Decay-adjust the read instead of applying the pending
                // generations to the table. Step
                // through them one at a time rather than raising the multiplier
                // to `elapsed`: every step rounds back to f32, and this answer
                // has to be the one a `tick` would give once it drains the same
                // generations. Narrow the multiplier the way decay_all_counters
                // does, for the same reason.
                let mult = self.decay_by_mult() as f32;
                let mut time = entry.times[i].get();
                for _ in 0..elapsed {
                    time *= mult;
                }
                return time as f64 + increment >= 1.0;
            }
        }
        increment >= 1.0
    }

    /// counter.py tick(self, hash, increment)
    ///
    /// counter.py `invoke_after_minor_collection` applies the decay inside the
    /// minor collection. The hook here is a plain function that every counter
    /// shares, so each counter applies the elapsed intervals on its next
    /// access. Every elapsed interval is applied before the access, so a value
    /// written after a collection is not decayed for it.
    #[inline(always)]
    fn mark_bucket_active(&self, index: usize) {
        let word_idx = index >> 6;
        let mask = 1u64 << (index & 63);
        if (self.active_buckets[word_idx].load(Ordering::Relaxed) & mask) == 0 {
            self.active_buckets[word_idx].fetch_or(mask, Ordering::Relaxed);
        }
    }

    #[inline(always)]
    pub fn tick(&self, hash: u64, increment: f64) -> bool {
        self.apply_pending_decay();
        let index = self._get_index(hash);
        self.mark_bucket_active(index);
        self.timetable[index].tick(Self::_get_subhash(hash), increment)
    }

    /// counter.py change_current_fraction(hash, new_fraction)
    pub fn change_current_fraction(&self, hash: u64, new_fraction: f64) {
        self.apply_pending_decay();

        let index = self._get_index(hash);
        self.mark_bucket_active(index);
        let subhash = Self::_get_subhash(hash);
        let entry = &self.timetable[index];

        let mut n = 0;
        while n < 4 && entry.subhash(n) != subhash && entry.times[n].get() != 0.0 {
            n += 1;
        }
        while n > 0 {
            n -= 1;
            entry.set_subhash(n + 1, entry.subhash(n));
            entry.times[n + 1].set(entry.times[n].get());
        }
        entry.set_subhash(0, subhash);
        entry.times[0].set(new_fraction as f32);
    }

    /// counter.py reset(hash)
    pub fn reset(&self, hash: u64) {
        self.apply_pending_decay();
        self.timetable[self._get_index(hash)].reset(Self::_get_subhash(hash));
    }

    /// counter.py set_decay(decay)
    pub fn set_decay(&self, decay: i32) {
        self.apply_pending_decay();

        let clamped = decay.clamp(0, 1000);
        let mult = 1.0_f64 - (clamped as f64 * 0.001);
        self.decay_by_mult.store(mult.to_bits(), Ordering::Relaxed);
    }

    /// Inverse of [`Self::set_decay`] for `set_param(None)` inherit.
    pub fn decay(&self) -> i32 {
        ((1.0 - self.decay_by_mult()) / 0.001).round() as i32
    }

    /// counter.py decay_all_counters()
    ///
    /// counter.py hands `decay_by_mult` to `pypy__decay_jit_counters`,
    /// whose C body narrows it with `float f = (float)f1` once and then
    /// multiplies each entry in single precision. Narrowing the multiplier here
    /// rather than the product keeps those bits: widening the entry to f64,
    /// multiplying, and narrowing back rounds twice, and the two disagree
    /// whenever the exact product lands near an f32 tie.
    pub fn decay_all_counters(&self) {
        let mult = self.decay_by_mult() as f32;
        if mult.is_finite() && mult >= 0.0 {
            // counter.py pypy__decay_jit_counters rounds each product to
            // f32. A positive subnormal with bits n is n units of the
            // smallest f32. If decay removes strictly less than half a
            // unit, the product rounds back to n. Avoid repeatedly
            // multiplying these fixed points on every bound_reached
            // (subnormal arithmetic can trap to microcode on x86).
            // Leave ties to the hardware, including the odd n case.
            let unchanged_below = if mult < 1.0 {
                (0.5 / (1.0 - f64::from(mult))).ceil() as u32
            } else {
                1
            };
            for (word_idx, atomic_word) in self.active_buckets.iter().enumerate() {
                let mut word = atomic_word.load(Ordering::Relaxed);
                while word != 0 {
                    let bit = word.trailing_zeros() as usize;
                    word &= word - 1;
                    let idx = (word_idx << 6) | bit;
                    for time in &self.timetable[idx].times {
                        let value = time.get();
                        if value.to_bits() >= unchanged_below {
                            time.set(value * mult);
                        }
                    }
                }
            }
        } else {
            for entry in &self.timetable {
                for time in &entry.times {
                    time.set(time.get() * mult);
                }
            }
        }
    }

    /// Apply every 32-collection interval that elapsed since this counter
    /// last looked. counter.py `invoke_after_minor_collection` decays inside the collection, so a
    /// pending decay must land before anything reads or writes the table —
    /// otherwise it would decay values written after the collection. One
    /// thread applies each interval, and the others wait for it.
    #[inline(always)]
    fn apply_pending_decay(&self) {
        let generation = DECAY_GENERATION.load(Ordering::Relaxed);
        if self.last_decay_generation.load(Ordering::Acquire) != generation {
            self.apply_decay_until(generation);
        }
    }

    #[cold]
    #[inline(never)]
    fn apply_decay_until(&self, generation: usize) {
        let _decaying = self.decaying.lock();
        loop {
            let last = self.last_decay_generation.load(Ordering::Relaxed);
            // Another thread may already be past `generation`.
            if generation.wrapping_sub(last) as isize <= 0 {
                return;
            }
            self.decay_all_counters();
            // A thread that finds this generation finds the decayed times.
            self.last_decay_generation
                .store(last.wrapping_add(1), Ordering::Release);
        }
    }

    /// counter.py lookup_chain(hash) — the head of the chain at `hash`'s
    /// table slot; walk [`CellLink::get`] of `next` for the rest.
    ///
    /// ```text
    ///  def lookup_chain(self, hash):
    ///      return self.celltable[self._get_index(hash)]
    /// ```
    ///
    /// One load of the slot.
    ///
    /// # Safety
    ///
    /// As [`CellLink::get`]: the caller reaches no safepoint while it uses the
    /// cell. One that needs it longer takes [`BaseJitCell::to_arc`].
    #[inline(always)]
    pub(crate) unsafe fn lookup_chain(&self, hash: u64) -> Option<&BaseJitCell> {
        unsafe { self.celltable[self._get_index(hash)].get() }
    }

    /// counter.py install_new_cell(hash, newcell)
    ///
    /// ```text
    ///  def install_new_cell(self, hash, newcell):
    ///      index = self._get_index(hash)
    ///      cell = self.celltable[index]
    ///      keep = newcell
    ///      while cell is not None:
    ///          nextcell = cell.next
    ///          if not cell.should_remove_jitcell():
    ///              cell.next = keep
    ///              keep = cell
    ///          cell = nextcell
    ///      self.celltable[index] = keep
    /// ```
    ///
    /// Relinking every kept cell would let a thread that walks the chain
    /// meanwhile miss one of them. The cells to remove are unlinked where they
    /// are instead, and the new one goes to the end, where the relinking puts
    /// it too.
    ///
    /// Before that, a new cell is named: it takes the bucket's raw hash
    /// as its cell key when no live cell holds that key, and a minted one
    /// otherwise ([`Self::mint_cell_key`]). Upstream needs no equivalent
    /// because it hands the cell object itself on and never re-derives it
    /// from a number.
    pub fn install_new_cell(&self, hash: u64, newcell: Option<Arc<BaseJitCell>>) {
        self.with_names(|names| self.install_new_cell_locked(names, hash, newcell));
    }

    /// Run `f` with the right to change chains. The cells it retires are
    /// dropped after the lock is released.
    fn with_names<R>(&self, f: impl FnOnce(&mut CellNames) -> R) -> R {
        let mut names = self.names.lock();
        let unread = names.retired.take_unread();
        let result = f(&mut names);
        self.has_minted
            .store(!names.minted.is_empty(), Ordering::Release);
        drop(names);
        drop(unread);
        result
    }

    fn install_new_cell_locked(
        &self,
        names: &mut CellNames,
        hash: u64,
        newcell: Option<Arc<BaseJitCell>>,
    ) {
        if let Some(cell) = &newcell {
            if cell.cell_key().is_none() {
                // A minted key of another bucket can equal this raw hash.
                let cell_key = if !names.minted.contains_key(&hash)
                    // SAFETY: the holder of the lock reaches no safepoint.
                    && unsafe { self.cell_in_bucket(hash, cell.jitdriver_sd, hash) }.is_none()
                {
                    hash
                } else {
                    self.mint_cell_key(names, hash)
                };
                cell.set_cell_key(cell_key);
            }
            // The slot being filed IS the bucket, whichever of the two keys
            // above the cell ended up with. Only the newly filed cell gets it:
            // the chain members kept below keep their own, which is what
            // the truncated index put them here in spite of.
            cell.cell_bucket.store(hash, Ordering::Relaxed);
        }
        let slot = &self.celltable[self._get_index(hash)];
        let (_, end) = Self::unlink_removable(names, slot);
        if let Some(cell) = newcell {
            end.append(cell);
        }
    }

    /// Unlink each cell of the chain whose `should_remove_jitcell` answers
    /// true. Returns how many there were, and the link at the end of the chain.
    fn unlink_removable<'a>(names: &mut CellNames, slot: &'a CellLink) -> (usize, &'a CellLink) {
        let mut removed = 0;
        let mut link = slot;
        // SAFETY: the holder of the lock reaches no safepoint.
        while let Some(cell) = unsafe { link.get() } {
            if cell.should_remove_jitcell() {
                removed += 1;
                Self::forget_cell_key(names, cell);
                names.retired.push(
                    link.unlink()
                        .expect("the holder of the lock changes chains alone"),
                );
            } else {
                link = &cell.next;
            }
        }
        (removed, link)
    }

    /// The cell of `jitdriver_sd` for `live`, or `newcell` after filing it,
    /// with `f` run on it before any other thread can remove it from its
    /// chain. `None` when there is no such cell and no `newcell`.
    ///
    /// `warmstate.py ensure_jit_cell_at_key` looks a cell up and installs a
    /// new one as one step under the GIL. Making the new cell can collect, so
    /// the caller makes it first and this looks again.
    pub fn update_cell<R>(
        &self,
        hash: u64,
        jitdriver_sd: usize,
        live: &majit_ir::GreenKey,
        newcell: Option<Arc<BaseJitCell>>,
        f: impl FnOnce(&Arc<BaseJitCell>) -> R,
    ) -> Option<R> {
        self.with_names(|names| {
            // SAFETY: the holder of the lock reaches no safepoint.
            let mut cell = unsafe { self.lookup_chain(hash) };
            while let Some(c) = cell {
                if c.jitdriver_sd == jitdriver_sd && c.comparekey_matches(live) {
                    // SAFETY: the cell is in a chain and the lock is held.
                    return Some(f(&unsafe { c.to_arc() }));
                }
                cell = unsafe { c.next.get() };
            }
            let newcell = newcell?;
            self.install_new_cell_locked(names, hash, Some(Arc::clone(&newcell)));
            Some(f(&newcell))
        })
    }

    /// Run `f` on the cell of `jitdriver_sd` named by `cell_key` before any
    /// other thread can change it here. `None` when there is no such cell.
    pub fn update_cell_by_key<R>(
        &self,
        jitdriver_sd: usize,
        cell_key: u64,
        f: impl FnOnce(&BaseJitCell) -> R,
    ) -> Option<R> {
        self.with_names(|names| {
            let bucket = names.minted.get(&cell_key).copied().unwrap_or(cell_key);
            // SAFETY: the holder of the lock reaches no safepoint.
            unsafe { self.cell_in_bucket(bucket, jitdriver_sd, cell_key) }.map(f)
        })
    }

    /// Run `f` if `cell` is still in its chain. Another thread may have
    /// removed it since the caller looked it up.
    pub(crate) fn update_filed_cell<R>(
        &self,
        cell: &BaseJitCell,
        f: impl FnOnce() -> R,
    ) -> Option<R> {
        self.with_names(|_| {
            let bucket = cell.cell_bucket.load(Ordering::Relaxed);
            // SAFETY: the holder of the lock reaches no safepoint.
            let mut link = unsafe { self.lookup_chain(bucket) };
            while let Some(c) = link {
                if std::ptr::eq(c, cell) {
                    return Some(f());
                }
                link = unsafe { c.next.get() };
            }
            None
        })
    }

    /// counter.py cleanup_chain(hash)
    ///
    /// ```text
    ///  def cleanup_chain(self, hash):
    ///      self.reset(hash)
    ///      self.install_new_cell(hash, None)
    /// ```
    pub fn cleanup_chain(&self, hash: u64) {
        self.reset(hash);
        self.install_new_cell(hash, None);
    }

    /// The bucket a cell key lives in.
    ///
    /// An unminted cell key IS its bucket's raw hash (it is only ever handed
    /// out inside that bucket), so the common path costs one flag
    /// test and no lookup at all.
    #[inline]
    pub fn bucket_of(&self, cell_key: u64) -> u64 {
        if !self.has_minted.load(Ordering::Acquire) {
            return cell_key;
        }
        let names = self.names.lock();
        names.minted.get(&cell_key).copied().unwrap_or(cell_key)
    }

    /// The cell of driver `jitdriver_sd` named by `cell_key`, or `None` if
    /// that driver holds no cell under the key.
    ///
    /// A key is the hash-form of a driver's greens, so it names a cell only
    /// together with the driver — `isinstance(cell, JitCell)` again. Two
    /// drivers may file a cell under the same raw hash; a minted key is
    /// unique across drivers ([`Self::mint_cell_key`]).
    #[inline]
    pub fn cell_by_key(&self, jitdriver_sd: usize, cell_key: u64) -> Option<Arc<BaseJitCell>> {
        let bucket = self.bucket_of(cell_key);
        // SAFETY: no safepoint is reached between the walk and `to_arc`.
        unsafe {
            self.cell_in_bucket(bucket, jitdriver_sd, cell_key)
                .map(|cell| cell.to_arc())
        }
    }

    /// # Safety
    ///
    /// As [`Self::lookup_chain`].
    unsafe fn cell_in_bucket(
        &self,
        bucket: u64,
        jitdriver_sd: usize,
        cell_key: u64,
    ) -> Option<&BaseJitCell> {
        let mut cell = unsafe { self.lookup_chain(bucket) };
        while let Some(c) = cell {
            if c.jitdriver_sd == jitdriver_sd && c.cell_key() == Some(cell_key) {
                return Some(c);
            }
            cell = unsafe { c.next.get() };
        }
        None
    }

    /// Whether any driver's cell holds `cell_key`.
    fn key_is_held(&self, names: &CellNames, cell_key: u64) -> bool {
        let bucket = names.minted.get(&cell_key).copied().unwrap_or(cell_key);
        // SAFETY: the holder of the lock reaches no safepoint.
        let mut cell = unsafe { self.lookup_chain(bucket) };
        while let Some(c) = cell {
            if c.cell_key() == Some(cell_key) {
                return true;
            }
            cell = unsafe { c.next.get() };
        }
        false
    }

    /// Mint a cell key for a cell whose bucket's raw hash is already taken.
    ///
    /// The candidate must name no live cell and no live minted key. A
    /// candidate equal to some OTHER bucket's raw hash is admissible: that
    /// hash may later be claimed by a green key, which then finds its raw
    /// hash taken, sees no typed match, and mints in turn, so the two stay
    /// distinct cells.
    fn mint_cell_key(&self, names: &mut CellNames, bucket: u64) -> u64 {
        loop {
            names.mint_serial = names.mint_serial.wrapping_add(1);
            // The serial must reach the fold as the VALUE, not pre-mixed into
            // the accumulator: `green_uhash_step(bucket ^ serial, Int, serial)`
            // folds `(bucket ^ serial) ^ serial`, which is `bucket` again, so
            // every retry re-proposes one number and the second mint in a
            // bucket cannot terminate. Folded here, distinct serials give
            // distinct candidates — xor and the odd multiplier are both
            // bijections — so the retry walks a fresh number each time and the
            // finite live set bounds it.
            let candidate = majit_ir::green_uhash_step(
                bucket,
                majit_ir::GreenType::Int,
                names.mint_serial as i64,
            );
            if candidate != bucket
                && !self.key_is_held(names, candidate)
                && !names.minted.contains_key(&candidate)
            {
                names.minted.insert(candidate, bucket);
                return candidate;
            }
        }
    }

    /// Retire a dropped cell's minted key so [`Self::mint_cell_key`] may reuse
    /// the number and `bucket_of` stops answering for a cell that is gone.
    ///
    /// Unminted keys need no retiring: they equal their bucket hash, so they
    /// are recomputable from greens and are re-taken by the next cell that
    /// installs into an empty bucket.
    fn forget_cell_key(names: &mut CellNames, cell: &BaseJitCell) {
        if let Some(key) = cell.cell_key()
            && !names.minted.is_empty()
        {
            names.minted.swap_remove(&key);
        }
    }

    /// `install_new_cell(hash, None)` over every slot: drop each cell whose
    /// `should_remove_jitcell` answers true. Returns how many were dropped.
    pub fn gc_cells(&self) -> usize {
        self.with_names(|names| {
            self.celltable
                .iter()
                .map(|slot| Self::unlink_removable(names, slot).0)
                .sum()
        })
    }

    /// Visit every cell of every chain.
    ///
    /// # Safety
    ///
    /// `f` reaches no safepoint.
    pub(crate) unsafe fn for_each_cell(&self, mut f: impl FnMut(&BaseJitCell)) {
        for slot in &self.celltable {
            let mut cell = unsafe { slot.get() };
            while let Some(c) = cell {
                f(c);
                cell = unsafe { c.next.get() };
            }
        }
    }

    /// Whether no thread holds the lock of the chains.
    #[cfg(test)]
    pub(crate) fn chains_are_unlocked(&self) -> bool {
        self.names.try_lock().is_some()
    }

    /// How many table slots hold a chain at all. The table is sized once, so
    /// `celltable.len()` says nothing about how many green keys are filed;
    /// fixtures that assert "one bucket" mean one OCCUPIED slot.
    #[cfg(test)]
    pub(crate) fn occupied_buckets(&self) -> usize {
        self.celltable.iter().filter(|slot| !slot.is_end()).count()
    }
}

/// counter.py DeterministicJitCounter — test-only, NOT_RPYTHON.
///
/// RPython: subclasses JitCounter, overrides _get_index to return the
/// raw hash (identity — no collision), uses a defaultdict timetable.
/// Rust: uses a IndexMap<u64, Entry> to mirror the defaultdict approach.
pub struct DeterministicJitCounter {
    entries: indexmap::IndexMap<u64, Entry>,
}

impl Default for DeterministicJitCounter {
    fn default() -> Self {
        Self::new()
    }
}

impl DeterministicJitCounter {
    /// counter.py DeterministicJitCounter.__init__
    pub fn new() -> Self {
        DeterministicJitCounter {
            entries: indexmap::IndexMap::new(),
        }
    }

    /// counter.py _get_index — identity (no hash collision).
    #[inline(always)]
    fn _get_index(hash: u64) -> u64 {
        hash
    }

    /// counter.py _get_subhash
    #[inline(always)]
    fn _get_subhash(hash: u64) -> u16 {
        (hash & 0xFFFF) as u16
    }

    /// counter.py compute_threshold
    pub fn compute_threshold(&self, threshold: u32) -> f64 {
        if threshold == 0 {
            return 0.0;
        }
        1.0_f64 / (threshold as f64 - 0.001)
    }

    /// counter.py tick — same logic but using identity _get_index.
    pub fn tick(&mut self, hash: u64, increment: f64) -> bool {
        let key = Self::_get_index(hash);
        let subhash = Self::_get_subhash(hash);
        let entry = self.entries.entry_or_insert_with(key, Entry::default);
        entry.tick(subhash, increment)
    }

    /// counter.py reset
    pub fn reset(&mut self, hash: u64) {
        let key = Self::_get_index(hash);
        let subhash = Self::_get_subhash(hash);
        if let Some(entry) = self.entries.get(&key) {
            entry.reset(subhash);
        }
    }

    /// counter.py decay_all_counters — no-op for deterministic counter.
    pub fn decay_all_counters(&mut self) {}

    /// counter.py _clear_all
    pub fn _clear_all(&mut self) {
        self.entries.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use parking_lot::Mutex;

    static DECAY_GENERATION_TEST_LOCK: Mutex<()> = Mutex::new(());

    fn advance_decay_generation(intervals: usize) {
        DECAY_GENERATION.fetch_add(intervals, Ordering::Relaxed);
    }

    fn counter_time(counter: &JitCounter, hash: u64) -> f32 {
        let inner = &counter.inner;
        let index = inner._get_index(hash);
        let subhash = JitCounterInner::_get_subhash(hash);
        let entry = &inner.timetable[index];
        for i in 0..ASSOCIATIVITY {
            if entry.subhash(i) == subhash {
                return entry.times[i].get();
            }
        }
        0.0
    }

    #[test]
    fn test_basic_counting() {
        let _test_gil = crate::test_gil();
        let counter = JitCounter::new(DEFAULT_SIZE);
        let increment = counter.compute_threshold(3);
        assert!(!counter.tick(42, increment));
        assert!(!counter.tick(42, increment));
        assert!(counter.tick(42, increment));
    }

    #[test]
    fn test_different_hashes() {
        let _test_gil = crate::test_gil();
        let counter = JitCounter::new(DEFAULT_SIZE);
        let increment = counter.compute_threshold(3);
        let shift = counter.shift;
        let h1 = 1u64 << shift;
        let h2 = 2u64 << shift;
        assert!(!counter.tick(h1, increment));
        assert!(!counter.tick(h2, increment));
        assert!(!counter.tick(h1, increment));
        assert!(counter.tick(h1, increment));
        assert!(!counter.tick(h2, increment));
    }

    #[test]
    fn test_reset() {
        let _test_gil = crate::test_gil();
        let counter = JitCounter::new(DEFAULT_SIZE);
        let increment = counter.compute_threshold(3);
        let h = 1u64 << counter.shift;
        counter.tick(h, increment);
        counter.tick(h, increment);
        counter.reset(h);
        assert!(!counter.tick(h, increment));
        assert!(!counter.tick(h, increment));
        assert!(counter.tick(h, increment));
    }

    #[test]
    fn decay_preserves_single_precision_at_the_subnormal_boundary() {
        let _test_gil = crate::test_gil();
        let counter = JitCounter::new(DEFAULT_SIZE);
        let hash = 1u64 << counter.shift;
        for decay in [0, 1, 40, 125, 250, 500, 1000] {
            counter.set_decay(decay);
            let mult = counter.decay_by_mult() as f32;
            for bits in [0, 1, 2, 3, 4, 5, 12, 13, 499, 500, 501, 0x7fffff, 0x800000] {
                let value = f32::from_bits(bits);
                counter.change_current_fraction(hash, f64::from(value));
                counter.decay_all_counters();
                assert_eq!(
                    counter_time(&counter, hash).to_bits(),
                    (value * mult).to_bits(),
                    "decay={decay}, bits={bits}"
                );
            }
        }
    }

    #[test]
    fn test_decay() {
        let _test_gil = crate::test_gil();
        let counter = JitCounter::new(DEFAULT_SIZE);
        let increment = counter.compute_threshold(10);
        let h = 1u64 << counter.shift;
        for _ in 0..8 {
            counter.tick(h, increment);
        }
        // default decay_by_mult = 1.0 (no decay). Set decay first.
        counter.set_decay(40); // decay_by_mult = 0.96
        // time ≈ 8 * (1/10) = 0.8, decay by 0.96 → 0.768
        counter.decay_all_counters();
        // Verify via a tick that doesn't fire (need ~0.232 more to reach 1.0)
        let inner = &counter.inner;
        let index = inner._get_index(h);
        let subhash = JitCounterInner::_get_subhash(h);
        let entry = &inner.timetable[index];
        let mut time = 0.0f32;
        for i in 0..ASSOCIATIVITY {
            if entry.subhash(i) == subhash {
                time = entry.times[i].get();
                break;
            }
        }
        assert!(time > 0.7 && time < 0.8, "time={}", time);
    }

    #[test]
    fn test_tick_applies_every_pending_decay_generation() {
        let _test_gil = crate::test_gil();
        let _generation_guard = DECAY_GENERATION_TEST_LOCK.lock();
        let counter = JitCounter::new(DEFAULT_SIZE);
        counter.set_decay(40);
        let h = 3u64 << counter.shift;
        counter.change_current_fraction(h, 0.5);

        advance_decay_generation(2);
        let increment = 0.001;
        assert!(!counter.tick(h, increment));

        // pypy__decay_jit_counters narrows the multiplier once and multiplies
        // in single precision; two elapsed intervals are two such multiplies.
        let mult = 0.96f64 as f32;
        let expected = ((0.5f32 * mult * mult) as f64 + increment) as f32;
        let actual = counter_time(&counter, h);
        assert!((actual - expected).abs() < 1.0e-6, "actual={actual}");
    }

    #[test]
    fn test_change_current_fraction_is_not_retro_decayed() {
        let _test_gil = crate::test_gil();
        let _generation_guard = DECAY_GENERATION_TEST_LOCK.lock();
        let counter = JitCounter::new(DEFAULT_SIZE);
        counter.set_decay(40);
        let h = 4u64 << counter.shift;
        counter.change_current_fraction(h, 0.5);

        advance_decay_generation(1);
        counter.change_current_fraction(h, 0.98);
        let increment = 0.001;
        assert!(!counter.tick(h, increment));

        let expected = (0.98f32 as f64 + increment) as f32;
        let actual = counter_time(&counter, h);
        assert!((actual - expected).abs() < 1.0e-6, "actual={actual}");
    }

    #[test]
    fn test_auto_reset_on_fire() {
        let _test_gil = crate::test_gil();
        let counter = JitCounter::new(DEFAULT_SIZE);
        let increment = counter.compute_threshold(3);
        let h = 1u64 << counter.shift;
        assert!(!counter.tick(h, increment));
        assert!(!counter.tick(h, increment));
        assert!(counter.tick(h, increment));
        assert!(!counter.tick(h, increment));
        assert!(!counter.tick(h, increment));
        assert!(counter.tick(h, increment));
    }

    #[test]
    fn test_fetch_next_hash() {
        let _test_gil = crate::test_gil();
        let counter = JitCounter::new(DEFAULT_SIZE);
        let h1 = counter.fetch_next_hash();
        let h2 = counter.fetch_next_hash();
        assert_ne!(h1, h2);
        assert_ne!(counter._get_index(h1), counter._get_index(h2));
    }

    #[test]
    fn test_change_current_fraction() {
        let _test_gil = crate::test_gil();
        let counter = JitCounter::new(DEFAULT_SIZE);
        let increment = counter.compute_threshold(100);
        let h = 1u64 << counter.shift;
        counter.change_current_fraction(h, 0.98);
        // 0.98 + ~0.01 = ~0.99, not enough; two more ticks → ~1.0
        assert!(!counter.tick(h, increment));
        assert!(counter.tick(h, increment));
    }

    #[test]
    fn test_size_parameter() {
        let _test_gil = crate::test_gil();
        let counter = JitCounter::new(1024);
        assert_eq!(counter.size(), 1024);
        // 0xFFFFFFFF >> shift = 1023 → shift = 22
        assert_eq!(counter.shift, 22);
    }

    #[test]
    fn clone_shares_the_timetable() {
        let _test_gil = crate::test_gil();
        // warmspot.py WarmRunnerDesc.jitcounter is one object; Clone is
        // another handle, not a second table.
        let _generation_guard = DECAY_GENERATION_TEST_LOCK.lock();
        let a = JitCounter::new(DEFAULT_SIZE);
        let b = a.clone();
        assert!(a.ptr_eq(&b));
        a.set_decay(77);
        assert_eq!(b.decay(), 77);
        assert!(!a.tick(42, 0.5));
        assert!(b.would_tick_fire(42, 0.5));
        b.set_decay(40);
        assert_eq!(a.decay(), 40);
    }
}
