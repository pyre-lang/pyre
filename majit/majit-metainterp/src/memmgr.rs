//! `rpython/jit/metainterp/memmgr.py` parity.
//!
//! `MemoryManager` is the **sole long-living strong reference** to
//! compiled `JitCellToken` objects (`memmgr.py`):
//!
//! > All the long-lived references to LoopToken are weakrefs (see
//! > JitCell in warmstate.py), apart from the 'alive_loops' set in
//! > MemoryManager, which is the only (long-living) place that keeps
//! > them alive. If a loop was not called for long enough, then it is
//! > removed from 'alive_loops'. It will soon be freed by the GC.
//! > `LoopToken.__del__` calls the method `cpu.free_loop_and_bridges()`.
//!
//! In pyre this is achieved by `alive_loops` storing
//! `Arc<JitCellToken>`. When an entry is removed, the Arc drops; when
//! the last strong reference goes, the token stops rooting the GC object
//! of its `CompiledLoopToken`. Once no frame names one of the loop's descrs
//! either, a major collection finalizes that object, and the CLT `Drop`
//! runs `free_loop_and_bridges` (`llmodel.py`) and bumps `total_freed_*`
//! (`model.py` `CompiledLoopToken.__del__`).
//!
//! The long-lived cell handle on a compiled token is weak —
//! `BaseJitCell::loop_token` (`warmstate.py`) — so `alive_loops` is the
//! sole long-lived strong owner and removing an entry here is what
//! actually frees the token.
//!
//! The corollary every producer owes: a token must be registered HERE before
//! any cell or table is given a handle to it, or it dies with the producer's
//! own temporary and the cell it was installed on reads back as "never
//! compiled" rather than failing loudly. `compile.py:566-567`
//! (`send_loop_to_backend`) and `compile.py`
//! (`compile_tmp_callback`) are the two places upstream discharges it.

use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};

use majit_backend::JitCellToken;

/// Body of `memmgr.py` `class MemoryManager`. Pyre also pins the
/// retrace/unroll parameters here, mirroring RPython's lazy attribute
/// writes via `warmstate.py set_param_retrace_limit set_param_*`. RPython treats them
/// as Python `int` attributes; pyre declares them as typed fields and
/// initializes them to the `rlib/jit.py PARAMETERS` defaults.
struct MemoryManagerInner {
    /// `memmgr.py` `self.current_generation = r_int64(1)`.
    current_generation: i64,
    /// `memmgr.py` `self.max_age = max_age` — set by
    /// `set_max_age` (`memmgr.py`).  `<= 0` disables eviction.
    max_age: i64,
    /// `memmgr.py:39` `self.next_check = r_int64(-1)`.  Generation
    /// at which `_kill_old_loops_now` next fires; `-1` means
    /// "eviction disabled" (`memmgr.py`).
    next_check: i64,
    /// `memmgr.py` `self.check_frequency = -1`.  Number of
    /// generations between successive `_kill_old_loops_now` sweeps.
    /// `-1` is "uninitialized"; `set_max_age` derives a real value
    /// (`int(sqrt(max_age))` by default per `memmgr.py`).
    check_frequency: i64,

    /// `memmgr.py` `self.alive_loops = {}` — a dict keyed on the
    /// looptoken object itself.  In Rust the dict key uses the Arc's
    /// pointer-id (stable while the Arc lives) and the value IS the
    /// strong Arc reference: removing the entry drops the Arc, and
    /// dropping the last strong reference lets the collector finalize the
    /// `CompiledLoopToken`, which frees the code (`memmgr.py`
    /// `MemoryManager` docstring).
    ///
    /// The key is the token's address ([`token_key`]). The value keeps the
    /// token alive, so the address is not reused while the entry exists.
    alive_loops: indexmap::IndexMap<usize, Arc<JitCellToken>>,

    /// `warmstate.py` `set_param_retrace_limit` writes here.
    /// `unroll.py:215` reader.
    retrace_limit: u32,
    /// `warmstate.py` `set_param_max_retrace_guards`.
    /// `unroll.py:265` reader.
    max_retrace_guards: u32,
    /// `warmstate.py` `set_param_max_unroll_loops`.
    /// `pyjitpl.py:2946` reader.
    max_unroll_loops: u32,
    /// `warmstate.py` `set_param_max_unroll_recursion`.
    /// `pyjitpl.py:1404` reader.
    max_unroll_recursion: u32,
}

/// `looptoken` as a dict key: its identity.
fn token_key(looptoken: &Arc<JitCellToken>) -> usize {
    Arc::as_ptr(looptoken) as usize
}

struct MemoryManagerShared {
    /// Mirror of `MemoryManagerInner::current_generation` outside the
    /// lock so `keep_loop_alive` checks `looptoken.generation !=
    /// self.current_generation` (`memmgr.py keep_loop_alive`) without
    /// taking the lock on the 99.99% steady-state entry path.
    current_generation: AtomicI64,
    inner: parking_lot::Mutex<MemoryManagerInner>,
}

/// `memmgr.py` `class MemoryManager`.
///
/// `Clone` is another handle to the same manager: `warmspot.py`
/// `WarmRunnerDesc.__init__` creates one `memmgr.MemoryManager()` on the
/// runner, and every `WarmEnterState` reaches it as
/// `self.warmrunnerdesc.memory_manager` (`set_param_loop_longevity`,
/// `get_assembler_token`, `execute_assembler`).
#[derive(Clone)]
pub struct MemoryManager {
    shared: Arc<MemoryManagerShared>,
}

impl std::fmt::Debug for MemoryManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemoryManager").finish_non_exhaustive()
    }
}

impl MemoryManagerInner {
    /// `memmgr.py` `MemoryManager.__init__`. Note RPython splits
    /// init from `set_max_age`; pyre takes `max_age` upfront for
    /// ergonomics — `set_max_age` later overwrites it just like the
    /// upstream call sequence at `warmspot.py` /
    /// `set_user_param('loop_longevity=...')`.
    fn new(max_age: i64) -> Self {
        let mut mgr = MemoryManagerInner {
            // memmgr.py:38 current_generation = r_int64(1)
            current_generation: 1,
            // memmgr.py:39 next_check = r_int64(-1)
            next_check: -1,
            // memmgr.py:26 check_frequency = -1
            check_frequency: -1,
            max_age: 0,
            alive_loops: indexmap::IndexMap::new(),
            // rlib/jit.py PARAMETERS defaults.
            retrace_limit: 0,
            max_retrace_guards: 15,
            max_unroll_loops: 0,
            max_unroll_recursion: 7,
        };
        // memmgr.py set_max_age — derives next_check / check_frequency.
        mgr.set_max_age(max_age, 0);
        mgr
    }

    /// `memmgr.py` `set_max_age(max_age, check_frequency=0)`.
    ///
    /// ```python
    /// def set_max_age(self, max_age, check_frequency=0):
    ///     if max_age <= 0:
    ///         self.next_check = r_int64(-1)
    ///     else:
    ///         self.max_age = max_age
    ///         if check_frequency <= 0:
    ///             check_frequency = int(math.sqrt(max_age))
    ///         self.check_frequency = check_frequency
    ///         self.next_check = self.current_generation + 1
    /// ```
    pub fn set_max_age(&mut self, max_age: i64, check_frequency: i64) {
        if max_age <= 0 {
            self.next_check = -1;
        } else {
            self.max_age = max_age;
            let cf = if check_frequency <= 0 {
                (max_age as f64).sqrt() as i64
            } else {
                check_frequency
            };
            self.check_frequency = cf;
            self.next_check = self.current_generation + 1;
        }
    }

    /// Read accessor.  Used by `set_user_param('loop_longevity', ...)`
    /// readback in `warmstate.rs`.
    pub fn max_age(&self) -> i64 {
        self.max_age
    }

    /// Pyre-only readback for `get_param("loop_longevity")`.
    ///
    /// `set_max_age(<= 0)` matches `memmgr.py self.next_check = -1`
    /// without touching `max_age`, so the raw `max_age` field stays at
    /// the previous positive value. RPython has no `get_param` for
    /// `loop_longevity`, so the field staleness is invisible upstream.
    /// Pyre adds the readback, so report 0 when eviction is disabled
    /// (`next_check == -1`) — matching the user-facing semantics of
    /// `set_user_param('loop_longevity=0')`.
    pub fn loop_longevity_param(&self) -> i64 {
        if self.next_check == -1 {
            0
        } else {
            self.max_age
        }
    }

    /// `memmgr.py` `keep_loop_alive(looptoken)`.
    ///
    /// ```python
    /// def keep_loop_alive(self, looptoken):
    ///     if looptoken.generation != self.current_generation:
    ///         looptoken.generation = self.current_generation
    ///         self.alive_loops[looptoken] = None
    /// ```
    pub fn keep_loop_alive(&mut self, looptoken: &Arc<JitCellToken>) {
        if looptoken.generation.load(Ordering::Relaxed) != self.current_generation {
            looptoken
                .generation
                .store(self.current_generation, Ordering::Relaxed);
            self.alive_loops
                .entry(token_key(looptoken))
                .or_insert_with(|| Arc::clone(looptoken));
        }
    }

    /// `memmgr.py` `next_generation`.
    ///
    /// ```python
    /// def next_generation(self):
    ///     self.current_generation += 1
    ///     if self.current_generation == self.next_check:
    ///         self._kill_old_loops_now()
    ///         self.next_check = self.current_generation + self.check_frequency
    /// ```
    ///
    /// Returns the evicted token objects, where upstream returns `None`:
    /// `LoopToken.__del__` (`memmgr.py`) lets the CLT run
    /// `cpu.free_loop_and_bridges` once `alive_loops` drops the token.
    /// `CompiledLoopToken::drop` does that here. Callers discard the Vec;
    /// eviction is the drop of these Arcs.
    pub fn next_generation(&mut self) -> Vec<Arc<JitCellToken>> {
        self.current_generation += 1;
        if self.current_generation == self.next_check {
            let evicted = self._kill_old_loops_now();
            self.next_check = self.current_generation + self.check_frequency;
            evicted
        } else {
            Vec::new()
        }
    }

    /// `memmgr.py` `_kill_old_loops_now`.  RPython:
    /// ```python
    /// debug_start("jit-mem-collect")
    /// oldtotal = len(self.alive_loops)
    /// debug_print("Current generation:", self.current_generation)
    /// debug_print("Loop tokens before:", oldtotal)
    /// max_generation = self.current_generation - (self.max_age - 1)
    /// for looptoken in self.alive_loops.keys():
    ///     if (0 <= looptoken.generation < max_generation
    ///         or looptoken.invalidated):
    ///         del self.alive_loops[looptoken]
    /// newtotal = len(self.alive_loops)
    /// debug_print("Loop tokens freed: ", oldtotal - newtotal)
    /// debug_print("Loop tokens left:  ", newtotal)
    /// debug_stop("jit-mem-collect")
    /// ```
    /// Pyre uses `IndexMap::retain` to fuse the iterate + delete steps.
    /// Output is routed through [`crate::debug`] (`debug_start /
    /// debug_print / debug_stop`) so the `jit-mem-collect` section
    /// brackets match PyPy's `rlib/debug.py` wire format and can be
    /// consumed by `rpython/tool/logparser.py` without prefix munging.
    fn _kill_old_loops_now(&mut self) -> Vec<Arc<JitCellToken>> {
        let _scope = crate::debug::scope("jit-mem-collect");
        let log = crate::debug::have_debug_prints();
        let oldtotal = if log { self.alive_loops.len() } else { 0 };
        if log {
            crate::debug::debug_print(&format!("Current generation: {}", self.current_generation));
            crate::debug::debug_print(&format!("Loop tokens before: {oldtotal}"));
        }
        let max_generation = self.current_generation - (self.max_age - 1);
        // memmgr.py:70-73 `for looptoken in self.alive_loops.keys(): if
        // (0 <= looptoken.generation < max_generation or
        // looptoken.invalidated): del self.alive_loops[looptoken]`.
        // Pyre returns the looptoken Arcs themselves so the caller can
        // match by Arc identity (cf. RPython's `del` keying on the
        // looptoken object). `try_to_free_some_loops` discards them.
        let mut evicted_tokens = Vec::new();
        self.alive_loops.retain(|_key, token| {
            let token_gen = token.generation.load(Ordering::Relaxed);
            let invalidated = token.invalidated.load(Ordering::Relaxed);
            let evict = (0 <= token_gen && token_gen < max_generation) || invalidated;
            if evict {
                evicted_tokens.push(Arc::clone(token));
            }
            !evict
        });
        if log {
            let newtotal = self.alive_loops.len();
            crate::debug::debug_print(&format!("Loop tokens freed: {}", oldtotal - newtotal));
            crate::debug::debug_print(&format!("Loop tokens left: {newtotal}"));
        }
        evicted_tokens
    }

    /// `memmgr.py` `release_all_loops`.
    ///
    /// ```python
    /// debug_start("jit-mem-releaseall")
    /// debug_print("Loop tokens cleared:", len(self.alive_loops))
    /// self.alive_loops.clear()
    /// debug_stop("jit-mem-releaseall")
    /// ```
    pub fn release_all_loops(&mut self) -> Vec<Arc<JitCellToken>> {
        let _scope = crate::debug::scope("jit-mem-releaseall");
        crate::debug::debug_print(&format!("Loop tokens cleared: {}", self.alive_loops.len()));
        // memmgr.py `release_all_loops` drops every `alive_loops` entry
        // and lets the GC free unreachable tokens. Drain first so the
        // `break_garbage_cycles` can tell a still-held token from garbage.
        // Return the drained Arcs; `next_generation` yields the same Vec
        // after `_kill_old_loops_now`. Callers that only need the drop
        // discard it (`memmgr.py release_all_loops` returns nothing).
        let evicted_tokens: Vec<Arc<JitCellToken>> = std::mem::take(&mut self.alive_loops)
            .into_iter()
            .map(|(_, token)| token)
            .collect();
        evicted_tokens
    }

    /// Clear `keepalive_tokens` only on tokens that are garbage after
    /// leaving `alive_loops`.
    ///
    /// `record_jump_to` stores a strong `Arc` in `keepalive_tokens`, so
    /// two loops that jump to each other form a cycle that removing the
    /// `alive_loops` entry will not drop. memmgr.py `_kill_old_loops_now`
    /// / `release_all_loops` only delete that entry ("It will soon be
    /// freed by the GC"): a token still reachable from a live token
    /// through `_keepalive_jitcell_tokens` stays alive together with
    /// everything it reaches. Trial-delete the evicted set so a chain
    /// `C -> A -> B` with `C` still in `alive_loops` keeps A's hold on B.
    ///
    /// Returns the garbage. The only other references to it are those in
    /// `evicted_tokens`.
    fn break_garbage_cycles(&self, evicted_tokens: &[Arc<JitCellToken>]) -> Vec<Arc<JitCellToken>> {
        let mut candidates: Vec<Arc<JitCellToken>> = Vec::new();
        for token in evicted_tokens {
            let key = token_key(token);
            if self.alive_loops.contains_key(&key) {
                continue;
            }
            if candidates.iter().any(|t| token_key(t) == key) {
                continue;
            }
            candidates.push(Arc::clone(token));
        }
        let mut i = 0;
        while i < candidates.len() {
            let targets: Vec<usize> = candidates[i]
                .keepalive_tokens
                .lock()
                .iter()
                .map(token_key)
                .collect();
            let mut new_keys = Vec::new();
            for key in targets {
                if self.alive_loops.contains_key(&key) {
                    continue;
                }
                if candidates.iter().any(|t| token_key(t) == key) {
                    continue;
                }
                if new_keys.contains(&key) {
                    continue;
                }
                new_keys.push(key);
            }
            if !new_keys.is_empty() {
                let clones: Vec<Arc<JitCellToken>> = candidates[i]
                    .keepalive_tokens
                    .lock()
                    .iter()
                    .filter(|t| new_keys.contains(&token_key(t)))
                    .cloned()
                    .collect();
                candidates.extend(clones);
            }
            i += 1;
        }

        let mut live = vec![false; candidates.len()];
        for (idx, token) in candidates.iter().enumerate() {
            let key = token_key(token);
            let mut internal = 0usize;
            for held in evicted_tokens {
                if token_key(held) == key {
                    internal += 1;
                }
            }
            for held in &candidates {
                if token_key(held) == key {
                    internal += 1;
                }
            }
            for other in &candidates {
                if token_key(other) == key {
                    continue;
                }
                for kept in other.keepalive_tokens.lock().iter() {
                    if token_key(kept) == key {
                        internal += 1;
                    }
                }
            }
            if Arc::strong_count(token) > internal && !live[idx] {
                live[idx] = true;
                mark_keepalive_reachable_live(token, &candidates, &mut live);
            }
        }
        for token in self.alive_loops.values() {
            mark_keepalive_reachable_live(token, &candidates, &mut live);
        }
        let garbage: Vec<Arc<JitCellToken>> = candidates
            .into_iter()
            .zip(live)
            .filter_map(|(token, live)| (!live).then_some(token))
            .collect();
        for token in &garbage {
            token.keepalive_tokens.lock().clear();
        }
        garbage
    }

    /// Number of loops currently tracked.  Test/debug accessor; no
    /// upstream counterpart since RPython's `alive_loops` is a Python
    /// dict whose `len()` is read directly.
    pub fn alive_count(&self) -> usize {
        self.alive_loops.len()
    }

    /// Test/debug accessor — `looptoken in self.alive_loops` upstream.
    pub fn contains(&self, looptoken: &Arc<JitCellToken>) -> bool {
        self.alive_loops.contains_key(&token_key(looptoken))
    }
}

impl MemoryManager {
    /// `memmgr.py` `MemoryManager.__init__` + `set_max_age(max_age)`.
    pub fn new(max_age: i64) -> Self {
        let inner = MemoryManagerInner::new(max_age);
        let current_generation = AtomicI64::new(inner.current_generation);
        MemoryManager {
            shared: Arc::new(MemoryManagerShared {
                current_generation,
                inner: parking_lot::Mutex::new(inner),
            }),
        }
    }

    /// True when `other` is the same manager object
    /// (`warmrunnerdesc.memory_manager` is one object on the runner).
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.shared, &other.shared)
    }

    /// `memmgr.py` `set_max_age(max_age, check_frequency=0)`.
    pub fn set_max_age(&self, max_age: i64, check_frequency: i64) {
        self.shared
            .inner
            .lock()
            .set_max_age(max_age, check_frequency)
    }

    /// `memmgr.py` `self.max_age`.
    pub fn max_age(&self) -> i64 {
        self.shared.inner.lock().max_age()
    }

    /// Pyre-only readback for `get_param("loop_longevity")`.
    pub fn loop_longevity_param(&self) -> i64 {
        self.shared.inner.lock().loop_longevity_param()
    }

    /// `memmgr.py` `keep_loop_alive(looptoken)`.
    #[inline]
    pub fn keep_loop_alive(&self, looptoken: &Arc<JitCellToken>) {
        if looptoken.generation.load(Ordering::Relaxed)
            != self.shared.current_generation.load(Ordering::Relaxed)
        {
            self.keep_loop_alive_slow(looptoken);
        }
    }

    #[cold]
    #[inline(never)]
    fn keep_loop_alive_slow(&self, looptoken: &Arc<JitCellToken>) {
        self.shared.inner.lock().keep_loop_alive(looptoken)
    }

    /// `memmgr.py` `next_generation`; returns the evicted tokens (see
    /// [`MemoryManagerInner::next_generation`]).
    pub fn next_generation(&self) -> Vec<Arc<JitCellToken>> {
        let evicted = {
            let mut inner = self.shared.inner.lock();
            let evicted = inner.next_generation();
            self.shared
                .current_generation
                .store(inner.current_generation, Ordering::Relaxed);
            evicted
        };
        self.free_garbage(evicted, majit_gc::rgil::gil_disabled())
    }

    /// `memmgr.py` `_kill_old_loops_now` only deletes the `alive_loops` entry;
    /// a token still reachable from a live jumper through
    /// `_keepalive_jitcell_tokens` stays alive. Break only garbage
    /// `record_jump_to` cycles so `JitCellToken::drop` can run.
    ///
    /// No other thread may run between counting the references of the tokens
    /// and breaking the cycles, it could take a reference
    /// (`get_procedure_token`) to a token whose jump targets are going away.
    /// The GIL excludes that. `with_collection` is for running without it: the
    /// tokens wait for the next collection, as upstream ("It will soon be freed
    /// by the GC"), see [`collect_evicted_loops`]. None is returned then.
    fn free_garbage(
        &self,
        evicted: Vec<Arc<JitCellToken>>,
        with_collection: bool,
    ) -> Vec<Arc<JitCellToken>> {
        if !with_collection {
            if !evicted.is_empty() {
                self.shared.inner.lock().break_garbage_cycles(&evicted);
            }
            return evicted;
        }
        let dead = {
            let mut waiting = EVICTED.lock();
            if !evicted.is_empty() {
                waiting.evicted.push((self.clone(), evicted));
            }
            std::mem::take(&mut waiting.dead)
        };
        drop(dead);
        Vec::new()
    }

    /// `memmgr.py` `release_all_loops`.
    pub fn release_all_loops(&self) -> Vec<Arc<JitCellToken>> {
        let evicted = self.shared.inner.lock().release_all_loops();
        self.free_garbage(evicted, majit_gc::rgil::gil_disabled())
    }

    /// `len(self.alive_loops)`.
    pub fn alive_count(&self) -> usize {
        self.shared.inner.lock().alive_count()
    }

    /// `memmgr.py` `MemoryManager.current_generation`.
    #[inline]
    pub fn current_generation(&self) -> i64 {
        self.shared.current_generation.load(Ordering::Relaxed)
    }

    /// `memmgr.py` `MemoryManager.next_check`.
    pub fn next_check(&self) -> i64 {
        self.shared.inner.lock().next_check
    }

    /// `looptoken in self.alive_loops`.
    pub fn contains(&self, looptoken: &Arc<JitCellToken>) -> bool {
        self.shared.inner.lock().contains(looptoken)
    }

    /// MiniMark traces `MemoryManager.alive_loops` dict values. Clone
    /// the Arcs out of the lock so the caller can re-enter
    /// the manager.
    pub fn for_each_alive(&self, mut f: impl FnMut(&Arc<JitCellToken>)) {
        let tokens: Vec<Arc<JitCellToken>> = self
            .shared
            .inner
            .lock()
            .alive_loops
            .values()
            .cloned()
            .collect();
        for token in &tokens {
            f(token);
        }
    }

    /// `warmstate.py` `set_param_retrace_limit` target.
    pub fn retrace_limit(&self) -> u32 {
        self.shared.inner.lock().retrace_limit
    }

    pub fn set_retrace_limit(&self, value: u32) {
        self.shared.inner.lock().retrace_limit = value;
    }

    /// `warmstate.py` `set_param_max_retrace_guards` target.
    pub fn max_retrace_guards(&self) -> u32 {
        self.shared.inner.lock().max_retrace_guards
    }

    pub fn set_max_retrace_guards(&self, value: u32) {
        self.shared.inner.lock().max_retrace_guards = value;
    }

    /// `warmstate.py` `set_param_max_unroll_loops` target.
    pub fn max_unroll_loops(&self) -> u32 {
        self.shared.inner.lock().max_unroll_loops
    }

    pub fn set_max_unroll_loops(&self, value: u32) {
        self.shared.inner.lock().max_unroll_loops = value;
    }

    /// `warmstate.py` `set_param_max_unroll_recursion` target.
    pub fn max_unroll_recursion(&self) -> u32 {
        self.shared.inner.lock().max_unroll_recursion
    }

    pub fn set_max_unroll_recursion(&self, value: u32) {
        self.shared.inner.lock().max_unroll_recursion = value;
    }
}

/// Loops evicted while the GIL is disabled.
struct EvictedLoops {
    /// Out of `alive_loops`, not yet known to be garbage.
    evicted: Vec<(MemoryManager, Vec<Arc<JitCellToken>>)>,
    /// Garbage no weakref leads to any more. It is dropped outside of the
    /// collection: dropping a token unregisters roots.
    dead: Vec<JitCellToken>,
}

static EVICTED: parking_lot::Mutex<EvictedLoops> = parking_lot::Mutex::new(EvictedLoops {
    evicted: Vec::new(),
    dead: Vec::new(),
});

/// Decide which evicted loops are garbage. Runs at the end of a collection,
/// while every other mutator is stopped. No thread stops while it holds one of
/// the locks taken here.
pub(crate) fn collect_evicted_loops() {
    let mut waiting = EVICTED.lock();
    let evicted = std::mem::take(&mut waiting.evicted);
    for (manager, tokens) in evicted {
        let garbage = manager.shared.inner.lock().break_garbage_cycles(&tokens);
        drop(tokens);
        // `into_inner` takes the last reference, and the weakrefs with it.
        waiting
            .dead
            .extend(garbage.into_iter().filter_map(Arc::into_inner));
    }
}

fn mark_keepalive_reachable_live(
    start: &JitCellToken,
    candidates: &[Arc<JitCellToken>],
    live: &mut [bool],
) {
    let mut work: Vec<*const JitCellToken> = start
        .keepalive_tokens
        .lock()
        .iter()
        .map(Arc::as_ptr)
        .collect();
    while let Some(ptr) = work.pop() {
        let Some(idx) = candidates.iter().position(|t| Arc::as_ptr(t) == ptr) else {
            continue;
        };
        if live[idx] {
            continue;
        }
        live[idx] = true;
        work.extend(
            candidates[idx]
                .keepalive_tokens
                .lock()
                .iter()
                .map(Arc::as_ptr),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn without_the_gil_evicted_cycles_wait_for_a_collection() {
        let _test_gil = crate::test_gil();
        let new = |n| Arc::new(JitCellToken::new(n));
        let (a, b, kept, target) = (new(1), new(2), new(3), new(4));
        a.record_jump_to(Arc::clone(&b));
        b.record_jump_to(Arc::clone(&a));
        kept.record_jump_to(Arc::clone(&target));
        let weak = [&a, &b, &kept, &target].map(Arc::downgrade);
        let mgr = MemoryManager::new(1);
        for token in [&a, &b, &kept, &target] {
            mgr.keep_loop_alive(token);
        }
        drop((a, b, kept, target));

        let evicted = mgr.shared.inner.lock().release_all_loops();
        assert_eq!(evicted.len(), 4);
        assert!(mgr.free_garbage(evicted, true).is_empty());
        // A thread enters one of them before the collection.
        let kept = weak[2].upgrade().expect("evicted, not collected");
        assert!(weak[0].upgrade().is_some());

        collect_evicted_loops();
        assert!(weak[0].upgrade().is_none());
        assert!(weak[1].upgrade().is_none());
        assert!(keepalive_holds(&kept, &weak[3].upgrade().unwrap()));
        assert_eq!(EVICTED.lock().dead.len(), 2);

        mgr.free_garbage(Vec::new(), true);
        assert!(EVICTED.lock().dead.is_empty());
        drop(kept);
        assert!(weak[3].upgrade().is_none());
    }

    fn keepalive_holds(jumper: &Arc<JitCellToken>, target: &Arc<JitCellToken>) -> bool {
        jumper
            .keepalive_tokens
            .lock()
            .iter()
            .any(|t| Arc::ptr_eq(t, target))
    }

    #[test]
    fn evicted_tokens_release_keepalive_cycle() {
        let a = Arc::new(JitCellToken::new(1));
        let b = Arc::new(JitCellToken::new(2));
        a.record_jump_to(Arc::clone(&b));
        b.record_jump_to(Arc::clone(&a));

        let mgr = MemoryManager::new(1);
        mgr.keep_loop_alive(&a);
        mgr.keep_loop_alive(&b);

        // Observer Arcs would look like an executing frame / JitCell hold
        // and keep the cycle. Drop them so this is a pure garbage cycle.
        let weak_a = Arc::downgrade(&a);
        let weak_b = Arc::downgrade(&b);
        drop(a);
        drop(b);

        let mut evicted = Vec::new();
        while mgr.alive_count() > 0 {
            evicted.extend(mgr.next_generation());
        }
        drop(evicted);

        assert!(weak_a.upgrade().is_none());
        assert!(weak_b.upgrade().is_none());
    }

    #[test]
    fn evicted_chain_kept_by_alive_jumper() {
        let a = Arc::new(JitCellToken::new(1));
        let b = Arc::new(JitCellToken::new(2));
        let c = Arc::new(JitCellToken::new(3));
        c.record_jump_to(Arc::clone(&a));
        a.record_jump_to(Arc::clone(&b));

        // max_age=2, check_frequency=1: first sweep keeps gen=1 tokens,
        // second sweep evicts them while a gen=2 token stays in alive_loops.
        let mgr = MemoryManager::new(2);
        mgr.keep_loop_alive(&a);
        mgr.keep_loop_alive(&b);
        assert!(mgr.next_generation().is_empty());
        mgr.keep_loop_alive(&c);

        let weak_a = Arc::downgrade(&a);
        let weak_b = Arc::downgrade(&b);
        drop(a);
        drop(b);

        let evicted = mgr.next_generation();
        assert!(evicted.iter().any(|t| Arc::as_ptr(t) == weak_a.as_ptr()));
        assert!(evicted.iter().any(|t| Arc::as_ptr(t) == weak_b.as_ptr()));
        assert!(mgr.contains(&c));
        drop(evicted);

        let a = weak_a.upgrade().expect("C still jumps to A");
        let b = weak_b.upgrade().expect("A still jumps to B");
        assert!(keepalive_holds(&a, &b));
    }

    #[test]
    fn evicted_token_held_externally_keeps_keepalive() {
        let a = Arc::new(JitCellToken::new(1));
        let b = Arc::new(JitCellToken::new(2));
        a.record_jump_to(Arc::clone(&b));

        let mgr = MemoryManager::new(1);
        mgr.keep_loop_alive(&a);
        mgr.keep_loop_alive(&b);

        let executing = Arc::clone(&a);
        drop(a);
        let weak_b = Arc::downgrade(&b);
        drop(b);

        let mut evicted = Vec::new();
        while mgr.alive_count() > 0 {
            evicted.extend(mgr.next_generation());
        }
        drop(evicted);

        let b = weak_b
            .upgrade()
            .expect("executing frame keeps A's jump target");
        assert!(keepalive_holds(&executing, &b));
    }

    #[test]
    fn release_all_loops_garbage_cycle_and_external_hold() {
        let a = Arc::new(JitCellToken::new(1));
        let b = Arc::new(JitCellToken::new(2));
        a.record_jump_to(Arc::clone(&b));
        b.record_jump_to(Arc::clone(&a));

        let mgr = MemoryManager::new(1);
        mgr.keep_loop_alive(&a);
        mgr.keep_loop_alive(&b);
        let weak_a = Arc::downgrade(&a);
        let weak_b = Arc::downgrade(&b);
        drop(a);
        drop(b);
        mgr.release_all_loops();
        assert!(weak_a.upgrade().is_none());
        assert!(weak_b.upgrade().is_none());

        let held = Arc::new(JitCellToken::new(3));
        let target = Arc::new(JitCellToken::new(4));
        held.record_jump_to(Arc::clone(&target));
        let mgr = MemoryManager::new(1);
        mgr.keep_loop_alive(&held);
        mgr.keep_loop_alive(&target);
        let executing = Arc::clone(&held);
        drop(held);
        let weak_target = Arc::downgrade(&target);
        drop(target);
        mgr.release_all_loops();
        let target = weak_target
            .upgrade()
            .expect("externally held token keeps its targets");
        assert!(keepalive_holds(&executing, &target));
    }

    #[test]
    fn release_all_loops_returns_every_alive_token() {
        let a = Arc::new(JitCellToken::new(1));
        let b = Arc::new(JitCellToken::new(2));
        let mgr = MemoryManager::new(1);
        mgr.keep_loop_alive(&a);
        mgr.keep_loop_alive(&b);
        let evicted = mgr.release_all_loops();
        assert_eq!(evicted.len(), 2);
        assert!(evicted.iter().any(|t| Arc::ptr_eq(t, &a)));
        assert!(evicted.iter().any(|t| Arc::ptr_eq(t, &b)));
        assert_eq!(mgr.alive_count(), 0);
    }
}
