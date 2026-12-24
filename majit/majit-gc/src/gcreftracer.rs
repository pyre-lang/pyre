//! Per-loop GC table for reference constants baked into compiled traces.
//!
//! Counterpart of `rpython/jit/backend/llsupport/gcreftracer.py`. A
//! compiled loop/bridge that references constant GC objects must keep
//! those references alive and up to date across moving collections.
//! Instead of baking the raw `GcRef` value as a machine-code immediate
//! (which a moving GC cannot find or update), the backend bakes the
//! address of a per-loop array of reference slots and emits a
//! `LoadFromGcTable(index)` load (`x86/assembler.py _addr_from_gc_table`
//! `genop_load_from_gc_table`). Each slot is a GC root: the collector
//! forwards it in place during a collection step, so the next load
//! observes the relocated object.
//!
//! The array is traced by a `GCREFTRACER` object ([`GcTable::fill_tracer`])
//! carrying `array_base_addr` + `array_length`, reached through the loop
//! token's `asmmemmgr_gcreftracers`. One object per assembly keeps a minor
//! collection off the arrays of the token's earlier bridges: only the tracer
//! the write barrier remembered is walked. The Rust-side `GcTable` owns the
//! array and is what the backends read.
//!
//! Until a tracer is filled with a table ([`GcTable::fill_tracer`]) the table
//! is a root: the assembler still holds it, as upstream's stack does. A one-slot
//! table is also how a `JitCellToken` roots its token's object, and with no
//! such object (a collector without the type) a table stays a root for its
//! whole life. Those roots are walked by an extra root walker
//! (`shadow_stack::register_extra_root_walker`).

use parking_lot::RwLock;
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};

use majit_ir::GcRef;

/// `llsupport/symbolic.py` `WORD`.
const WORD: usize = core::mem::size_of::<usize>();

/// A per-loop array of reference-constant slots.
///
/// `gcreftracer.py` `GCREFTRACER` stores `array_base_addr` +
/// `array_length`. The array itself sits at the start of the loop's
/// machine-code block (`assembler.py reserve_gcref_table`), where the
/// `LoadFromGcTable` genop reaches it PC-relative; a backend that keeps the
/// array on the Rust heap instead ([`from_gcrefs`](GcTable::from_gcrefs))
/// hands out the heap address as `array_base_addr` and bakes it as an
/// absolute immediate. Either address is stable for the table's whole life.
pub struct GcTable {
    array_base_addr: usize,
    array_length: usize,
    /// The heap-owned array, when the slots do not live in a code block.
    _owned: Option<Box<[Cell<GcRef>]>>,
    /// Compile-time ConstPtr identities. `trace` updates slots in place;
    /// leftover failarg ConstPtrs still name these originals.
    compile_keys: Box<[usize]>,
    /// Whether [`walk_all_gc_tables`] visits the slots. True from creation;
    /// [`GcTable::fill_tracer`] clears it.
    is_root: AtomicBool,
}

// SAFETY: slots are written only by `trace`, which runs inside a
// collection step (`do_collect_nursery` / major). That step is exclusive
// on the collecting MiniMark: `gc_op` holds the GIL, and
// `quiesce_mutators` pauses other registered mutators when
// `stw_required()`. Incremental major steps resume mutators in between;
// those mutators only read slots (`LoadFromGcTable`). Construction fills
// the slots before the `Arc` is shared. The `Cell` is the in-place
// forward; `Send`/`Sync` let the `Arc` live on
// `CompiledLoopToken.asmmemmgr_gcreftracers` and a `Weak` in the
// registry.
unsafe impl Send for GcTable {}
unsafe impl Sync for GcTable {}

/// `gcreftracer.py` `GCREFTRACER`: the GC object that traces one array of
/// gcrefs. The loop token's object names it.
#[repr(C)]
struct GcRefTracer {
    array_base_addr: usize,
    array_length: usize,
}

/// `rgc.register_custom_trace_hook(GCREFTRACER, lambda_gcrefs_trace)`.
pub fn gcref_tracer_type_info() -> crate::TypeInfo {
    crate::TypeInfo::with_custom_trace(core::mem::size_of::<GcRefTracer>(), gcrefs_trace)
}

/// `gcreftracer.py` `gcrefs_trace`.
unsafe fn gcrefs_trace(obj_addr: usize, f: &mut dyn FnMut(*mut GcRef)) {
    let GcRefTracer {
        array_base_addr,
        array_length,
    } = unsafe { core::ptr::read(obj_addr as *const GcRefTracer) };
    #[cfg(not(target_arch = "wasm32"))]
    let _writing = crate::rmmap::AssemblerWriting::enter();
    for i in 0..array_length {
        f((array_base_addr + i * WORD) as *mut GcRef);
    }
}

/// `llsupport/gc.py` `clear_gcref_tracer`: the array is about to be freed,
/// and `tracer` may be traced once more.
///
/// # Safety
/// `tracer` is a live object made by [`new_gcref_tracer`].
pub unsafe fn clear_gcref_tracer(tracer: GcRef) {
    unsafe { (*(tracer.0 as *mut GcRefTracer)).array_length = 0 };
}

/// `gcreftracer.py` `make_framework_tracer`: `lltype.malloc(GCREFTRACER)`. The
/// tracer traces nothing until [`GcTable::fill_tracer`]. `alloc` must not
/// collect, and nothing may collect before the caller stores the tracer where
/// the collector reaches it. NULL when the allocation failed.
pub fn new_gcref_tracer(type_id: u32, alloc: impl FnOnce(u32, usize) -> GcRef) -> GcRef {
    let tracer = alloc(type_id, core::mem::size_of::<GcRefTracer>());
    if !tracer.is_null() {
        let payload = GcRefTracer {
            array_base_addr: 0,
            array_length: 0,
        };
        unsafe { core::ptr::write(tracer.0 as *mut GcRefTracer, payload) };
    }
    tracer
}

/// Whether no [`GcTable::fill_tracer`] has used `tracer` yet.
///
/// # Safety
/// `tracer` is a live object made by [`new_gcref_tracer`].
pub unsafe fn is_unfilled_tracer(tracer: GcRef) -> bool {
    unsafe { (*(tracer.0 as *const GcRefTracer)).array_base_addr == 0 }
}

/// Tables that are roots of their own, as `Weak`s: a dropped table and one
/// whose tracer was filled ([`GcTable::fill_tracer`]) are skipped, and
/// `register_table` sweeps them out.
static LIVE_GC_TABLES: RwLock<Vec<Weak<GcTable>>> = RwLock::new(Vec::new());

/// Test-only lock serializing a registry drop/observe window against a
/// concurrent extra-root walk. `LIVE_GC_TABLES` is process-global, and the
/// harness runs MiniMark tests in parallel, so a walk can upgrade a `Weak`
/// a registry test is dropping. A registry test takes the write side;
/// each walk takes the read side. Compiled out in production: table drop
/// vs walk is serialized by the collection-step exclusion (`gc_op` / GIL),
/// not by a world-stop.
#[cfg(test)]
static GC_TABLE_WALK_LOCK: RwLock<()> = RwLock::new(());

impl GcTable {
    /// Build a per-loop table from the rewrite's gcref output list and
    /// register it for GC forwarding.
    ///
    /// `gcreftracer.py` `make_framework_tracer` warns that the
    /// tracer allocation can itself trigger a GC, so it writes the
    /// gcrefs into the raw array only afterwards. Here the
    /// `Box<[Cell<GcRef>]>` is a plain Rust heap allocation that does not
    /// go through the moving GC, so that hazard cannot arise; the slots
    /// are filled before the `Arc` exists, and registration happens last,
    /// so no collection can observe a half-filled, registered table.
    pub fn from_gcrefs(gcrefs: &[GcRef]) -> Arc<GcTable> {
        // Ensure the forwarding walker is installed before the table can
        // be observed by a collection. `register_extra_root_walker`
        // dedups by fn address, so this is idempotent across every
        // compiled loop; before the first table exists there is nothing
        // to walk, so installing lazily here is equivalent to a one-time
        // backend init without depending on a separate init call site.
        install_gc_table_walker();
        let slots: Box<[Cell<GcRef>]> = gcrefs.iter().map(|g| Cell::new(*g)).collect();
        let table = GcTable {
            array_base_addr: slots.as_ptr() as usize,
            array_length: slots.len(),
            _owned: Some(slots),
            compile_keys: gcrefs.iter().map(|g| g.0).collect(),
            is_root: AtomicBool::new(true),
        };
        Self::register(table)
    }

    /// `gcreftracer.py` `make_framework_tracer`: write the gcrefs into the
    /// raw array reserved at `array_base_addr` inside a machine-code block
    /// (`assembler.py patch_gcref_table`) and register the tracer. The
    /// block is written under the assembler-writing bracket
    /// (`rmmap.enter_assembler_writing`).
    ///
    /// # Safety
    /// `array_base_addr` must address `gcrefs.len()` word-aligned words
    /// inside a JIT mapping that outlives the returned table.
    #[cfg(not(target_arch = "wasm32"))]
    pub unsafe fn in_code(array_base_addr: usize, gcrefs: &[GcRef]) -> Arc<GcTable> {
        install_gc_table_walker();
        {
            let _writing = crate::rmmap::AssemblerWriting::enter();
            for (i, g) in gcrefs.iter().enumerate() {
                unsafe { *((array_base_addr + i * WORD) as *mut GcRef) = *g };
            }
        }
        Self::register(GcTable {
            array_base_addr,
            array_length: gcrefs.len(),
            _owned: None,
            compile_keys: gcrefs.iter().map(|g| g.0).collect(),
            is_root: AtomicBool::new(true),
        })
    }

    fn register(table: GcTable) -> Arc<GcTable> {
        let table = Arc::new(table);
        register_table(&table);
        table
    }

    /// `gcreftracer.py` `make_framework_tracer`: store the array into
    /// `tracer`, then `llop.gc_writebarrier(tr)`. The table is now reached
    /// through its tracer, so it stops being a root of its own. The table must
    /// outlive the tracer's last trace ([`clear_gcref_tracer`]).
    ///
    /// # Safety
    /// `tracer` is a live, unfilled object made by [`new_gcref_tracer`] that
    /// the collector reaches.
    pub unsafe fn fill_tracer(&self, tracer: GcRef, write_barrier: impl FnOnce(GcRef)) {
        let payload = GcRefTracer {
            array_base_addr: self.array_base_addr,
            array_length: self.array_length,
        };
        unsafe { core::ptr::write(tracer.0 as *mut GcRefTracer, payload) };
        write_barrier(tracer);
        self.is_root.store(false, Ordering::Release);
    }

    /// Raw base address of the slot array, baked by the backend genop as
    /// the `LoadFromGcTable` base immediate. `gcreftracer.py:9`
    /// `array_base_addr`.
    pub fn base_addr(&self) -> usize {
        self.array_base_addr
    }

    /// Number of reference-constant slots. `gcreftracer.py:10`
    /// `array_length`.
    pub fn len(&self) -> usize {
        self.array_length
    }

    pub fn is_empty(&self) -> bool {
        self.array_length == 0
    }

    /// Compile-time address of slot `i`, used as the ConstPtr lookup key.
    ///
    /// `trace` rewrites [`Self::slot`] to the forwarded address; a leftover
    /// failarg still names this original.
    pub fn compile_key(&self, i: usize) -> usize {
        self.compile_keys[i]
    }

    /// Read slot `i`.
    pub fn slot(&self, i: usize) -> GcRef {
        assert!(i < self.array_length);
        // SAFETY: `array_base_addr + i*WORD` is a slot of a live array
        // (see the struct invariant); slots are read outside a collection
        // and written only by `trace` inside one.
        unsafe { *((self.array_base_addr + i * WORD) as *const GcRef) }
    }

    /// Current slot values, after any collection that forwarded them.
    ///
    /// `assembler.py` `_allgcrefs` is a GC list, so `patch_gcref_table`
    /// writes the addresses the collector already updated. A Rust
    /// `Vec<GcRef>` captured at rewrite is not a root; copy from here
    /// after assemble instead of from that Vec.
    pub fn slots(&self) -> Vec<GcRef> {
        (0..self.array_length).map(|i| self.slot(i)).collect()
    }

    /// Forward every slot in place. `gcreftracer.py gcrefs_trace`
    /// `gcrefs_trace`: each `array_base_addr + i*WORD` slot is handed to
    /// the GC as a root; writing back through the visitor forwards the
    /// constant if the moving GC relocated the referenced object.
    pub fn trace(&self, visitor: &mut dyn FnMut(&mut GcRef)) {
        // `gcrefs_trace` brackets the walk with
        // `rmmap.enter_assembler_writing()`: an in-code array is part of a
        // JIT mapping.
        #[cfg(not(target_arch = "wasm32"))]
        let _writing = self
            ._owned
            .is_none()
            .then(crate::rmmap::AssemblerWriting::enter);
        for i in 0..self.array_length {
            let p = (self.array_base_addr + i * WORD) as *mut GcRef;
            // SAFETY: see `slot`; this runs inside a collection step, the
            // only writer.
            unsafe {
                let mut r = *p;
                visitor(&mut r);
                *p = r;
            }
        }
    }
}

/// Append a live table to the registry.
///
/// `assembler.py setup` / `gcreftracer.make_gcref_tracer` appends one
/// tracer per compiled piece. Sweep dead `Weak`s only when the vec is
/// about to reallocate — walking every live table on each register is
/// extra work the append does not do.
fn register_table(table: &Arc<GcTable>) {
    let mut guard = LIVE_GC_TABLES.write();
    if guard.len() == guard.capacity() {
        guard.retain(|w| {
            w.upgrade()
                .is_some_and(|table| table.is_root.load(Ordering::Acquire))
        });
    }
    guard.push(Arc::downgrade(table));
}

/// Forward the slots of every table that is a root. Registered once via
/// [`install_gc_table_walker`]; fires at both the minor
/// (`do_collect_nursery`) and major
/// (`rescan_major_nonstack_roots_and_drain`) collection
/// phases.
fn walk_all_gc_tables(visitor: &mut dyn FnMut(&mut GcRef)) {
    // In test builds, hold the read side of the walk lock so a registry
    // test's drop/observe window (which takes the write side) is never
    // interleaved with a walk. Compiles out in production.
    #[cfg(test)]
    let _walk = GC_TABLE_WALK_LOCK.read();
    walk_all_gc_tables_inner(visitor);
}

/// The walk itself, without the test-only lock, so a registry test that
/// already holds the write side observes the registry without re-entering
/// the lock.
fn walk_all_gc_tables_inner(visitor: &mut dyn FnMut(&mut GcRef)) {
    // A minor reaches only the tables that MiniMark remembered
    // (`pending_gc_tables`, the `old_objects_pointing_to_young` analogue).
    // That drain lives on the collecting MiniMark, not here.
    if crate::shadow_stack::extra_root_walk_kind() == crate::shadow_stack::ExtraRootWalkKind::Minor
    {
        return;
    }
    // Snapshot the live tables under a read guard, then release the lock
    // before tracing (same snapshot-then-iterate discipline as
    // `walk_extra_roots`, `shadow_stack.rs`). Dead `Weak`s are
    // filtered by `upgrade`.
    let live: Vec<Arc<GcTable>> = {
        let guard = LIVE_GC_TABLES.read();
        guard
            .iter()
            .filter_map(|w| w.upgrade())
            .filter(|table| table.is_root.load(Ordering::Acquire))
            .collect()
    };
    for table in &live {
        table.trace(visitor);
    }
}

/// Extra-root-walker entry point. A plain `fn` so it can be deduped by
/// address in `register_extra_root_walker`.
fn gc_table_extra_root_walker(visitor: &mut dyn FnMut(&mut GcRef)) {
    walk_all_gc_tables(visitor);
}

/// Install the per-loop gc_table forwarding walker. Idempotent —
/// `register_extra_root_walker` dedups by fn address
/// (`shadow_stack.rs`). Call once at backend init.
pub fn install_gc_table_walker() {
    crate::shadow_stack::register_extra_root_walker(gc_table_extra_root_walker, "gc_table");
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::collector::const_ptr_table_test_guard;

    // `LIVE_GC_TABLES` is process-global. Production mutates it at compile
    // time and reads it inside a collection step; those are exclusive via
    // `gc_op` / GIL. The harness runs MiniMark tests in parallel, so the
    // write side of [`GC_TABLE_WALK_LOCK`] also excludes a sibling
    // collection whose walk would otherwise upgrade a `Weak` this test is
    // dropping.

    #[test]
    fn trace_forwards_slots_in_place() {
        let _const_ptr_table = const_ptr_table_test_guard();
        let _serialize = GC_TABLE_WALK_LOCK.write();
        const A: GcRef = GcRef(0x9D_0000_1000);
        const B: GcRef = GcRef(0x9D_0000_2000);
        const A_MOVED: GcRef = GcRef(0x9D_0000_9000);
        let table = GcTable::from_gcrefs(&[A, B]);
        // A moving collection relocates A -> A_MOVED.
        table.trace(&mut |r| {
            if *r == A {
                *r = A_MOVED;
            }
        });
        assert_eq!(table.slot(0), A_MOVED);
        assert_eq!(table.slot(1), B);
        assert_eq!(
            table.compile_key(0),
            A.0,
            "ConstPtr lookup keys stay at the compile-time address"
        );
        assert_eq!(table.compile_key(1), B.0);
        assert_eq!(
            table.base_addr(),
            table._owned.as_ref().unwrap().as_ptr() as usize
        );
        assert_eq!(table.len(), 2);
    }

    #[test]
    fn baked_load_reads_forwarded_ref_after_move() {
        // End-to-end model of a ref constant surviving across compilation and
        // later execution. The backend bakes a `LoadFromGcTable` as a load of
        // `*(base + index*WORD)` (rewrite.py `remove_constptr`), with
        // `base` fixed at compile time. A moving collection forwards the slot
        // value in place (gcreftracer.py `trace`), so a later execution of the
        // baked load observes the relocated address — no stale immediate. This
        // is the shared dynasm/cranelift/wasm `LoadFromGcTable` contract.
        // wasm `compile_loop` / `compile_bridge` run `rewrite_ops_for_gc`
        // (`rewrite.py` `remove_constptr`) and bind the table via
        // `bind_failarg_const_table`.
        let _const_ptr_table = const_ptr_table_test_guard();
        let _serialize = GC_TABLE_WALK_LOCK.write();
        const A: GcRef = GcRef(0x9E_0000_1000);
        const B: GcRef = GcRef(0x9E_0000_2000);
        const A_MOVED: GcRef = GcRef(0x9E_0000_9000);
        let table = GcTable::from_gcrefs(&[A, B]);
        // `base` is the value baked into the trace at compile time.
        let base = table.base_addr();
        // `GcRef` is `#[repr(transparent)]` over `usize` and `Cell<GcRef>`
        // shares that layout, so `base + index*WORD` addresses `slots[index]`
        // exactly as the emitted machine load does.
        let baked_load = |index: usize| -> usize {
            // SAFETY: `index < len`; the slot is a live `Cell<GcRef>` (usize).
            unsafe { *((base + index * core::mem::size_of::<usize>()) as *const usize) }
        };
        assert_eq!(baked_load(0), A.0, "pre-move load reads the original ref");
        assert_eq!(baked_load(1), B.0);
        // A moving collection relocates A -> A_MOVED.
        table.trace(&mut |r| {
            if *r == A {
                *r = A_MOVED;
            }
        });
        assert_eq!(
            table.base_addr(),
            base,
            "baked base address is stable across the collection"
        );
        assert_eq!(
            baked_load(0),
            A_MOVED.0,
            "post-move load via the baked base reads the forwarded ref"
        );
        assert_eq!(baked_load(1), B.0, "unmoved ref unchanged");
    }

    #[test]
    fn dropping_table_deregisters_from_walk() {
        let _const_ptr_table = const_ptr_table_test_guard();
        let _serialize = GC_TABLE_WALK_LOCK.write();
        // A sentinel unlikely to collide with any other test's table.
        const SENTINEL: GcRef = GcRef(0x0000_DEAD_BEEF);
        // The write side is already held, so count through the unlocked
        // walk to avoid re-entering the lock.
        let count_sentinels = || {
            let mut n = 0usize;
            walk_all_gc_tables_inner(&mut |r| {
                if *r == SENTINEL {
                    n += 1;
                }
            });
            n
        };
        {
            let _table = GcTable::from_gcrefs(&[SENTINEL]);
            assert_eq!(count_sentinels(), 1, "live table must be walked");
        }
        // The Arc dropped; the registry's Weak no longer upgrades.
        assert_eq!(count_sentinels(), 0, "freed table must not be walked");
    }

    #[test]
    fn pending_gc_tables_stay_on_the_remembering_minimark() {
        let _const_ptr_table = const_ptr_table_test_guard();
        let mut owner = crate::collector::MiniMarkGC::with_config(crate::collector::GcConfig {
            nursery_size: 65536,
            large_object_threshold: 1024,
            ..crate::collector::GcConfig::default()
        });
        let type_id = owner.register_type(crate::TypeInfo::simple(16));
        let root = owner.alloc_with_type(type_id, 16);
        unsafe { *(root.0 as *mut u64) = 0xA11C_E700 };
        let table = GcTable::from_gcrefs(&[root]);
        owner.remember_gc_table(&table);

        let mut sibling = crate::collector::MiniMarkGC::with_config(crate::collector::GcConfig {
            nursery_size: 65536,
            large_object_threshold: 1024,
            ..crate::collector::GcConfig::default()
        });
        sibling.do_collect_nursery();
        assert_eq!(
            table.slot(0),
            root,
            "a sibling MiniMark must not drain this collector's table"
        );

        owner.do_collect_nursery();
        let moved = table.slot(0);
        assert_ne!(moved, root, "the owning MiniMark forwards the slot");
        assert_eq!(unsafe { *(moved.0 as *const u64) }, 0xA11C_E700);
    }

    #[test]
    fn pending_const_pools_forward_once_then_leave_the_remembered_set() {
        let _const_ptr_table = const_ptr_table_test_guard();
        let mut owner = crate::collector::MiniMarkGC::with_config(crate::collector::GcConfig {
            nursery_size: 65536,
            large_object_threshold: 1024,
            ..crate::collector::GcConfig::default()
        });
        let type_id = owner.register_type(crate::TypeInfo::simple(16));
        let root = owner.alloc_with_type(type_id, 16);
        unsafe { *(root.0 as *mut u64) = 0xA11C_E701 };
        let pool = majit_ir::SharedConstPool::new(vec![majit_ir::Const::from_gcref(root)]);
        owner.remember_const_pool(&pool);

        owner.do_collect_nursery();
        let majit_ir::Const::Ref(moved) = pool.as_slice()[0] else {
            panic!("pool slot stays a Const::Ref");
        };
        assert_ne!(moved, root, "the owning MiniMark forwards the slot");
        assert_eq!(unsafe { *(moved.0 as *const u64) }, 0xA11C_E701);

        owner.do_collect_nursery();
        assert_eq!(
            owner.pending_const_pools_len(),
            0,
            "a second minor does not visit the pool again"
        );
        assert_eq!(pool.as_slice()[0].getref_base(), moved);
    }

    #[test]
    fn shared_const_pool_is_remembered_once() {
        let _const_ptr_table = const_ptr_table_test_guard();
        let mut owner = crate::collector::MiniMarkGC::with_config(crate::collector::GcConfig {
            nursery_size: 65536,
            large_object_threshold: 1024,
            ..crate::collector::GcConfig::default()
        });
        let type_id = owner.register_type(crate::TypeInfo::simple(16));
        let root = owner.alloc_with_type(type_id, 16);
        unsafe { *(root.0 as *mut u64) = 0xA11C_E703 };
        let pool = majit_ir::SharedConstPool::new(vec![majit_ir::Const::from_gcref(root)]);
        owner.remember_const_pool(&pool);
        owner.remember_const_pool(&pool);
        owner.remember_const_pool(&pool);
        assert_eq!(owner.pending_const_pools_len(), 1);

        owner.do_collect_nursery();
        let majit_ir::Const::Ref(moved) = pool.as_slice()[0] else {
            panic!("pool slot stays a Const::Ref");
        };
        assert_ne!(moved, root, "the owning MiniMark forwards the slot");
        assert_eq!(owner.pending_const_pools_len(), 0);

        owner.remember_const_pool(&pool);
        assert_eq!(owner.pending_const_pools_len(), 1);
        assert_eq!(unsafe { *(moved.0 as *const u64) }, 0xA11C_E703);
    }

    #[test]
    fn pending_const_pools_stay_on_the_remembering_minimark() {
        let _const_ptr_table = const_ptr_table_test_guard();
        let mut owner = crate::collector::MiniMarkGC::with_config(crate::collector::GcConfig {
            nursery_size: 65536,
            large_object_threshold: 1024,
            ..crate::collector::GcConfig::default()
        });
        let type_id = owner.register_type(crate::TypeInfo::simple(16));
        let root = owner.alloc_with_type(type_id, 16);
        unsafe { *(root.0 as *mut u64) = 0xA11C_E704 };
        let pool = majit_ir::SharedConstPool::new(vec![majit_ir::Const::from_gcref(root)]);
        owner.remember_const_pool(&pool);

        let mut sibling = crate::collector::MiniMarkGC::with_config(crate::collector::GcConfig {
            nursery_size: 65536,
            large_object_threshold: 1024,
            ..crate::collector::GcConfig::default()
        });
        sibling.do_collect_nursery();
        assert_eq!(owner.pending_const_pools_len(), 1);
        assert_eq!(sibling.pending_const_pools_len(), 0);
        assert_eq!(
            pool.as_slice()[0].getref_base(),
            root,
            "a sibling MiniMark must not drain this collector's pool"
        );

        sibling.remember_const_pool(&pool);
        owner.remember_const_pool(&pool);
        assert_eq!(
            owner.pending_const_pools_len(),
            1,
            "owner then sibling then owner again leaves the pool once on the owner"
        );
        assert_eq!(
            sibling.pending_const_pools_len(),
            1,
            "owner then sibling then owner again leaves the pool once on the sibling"
        );

        owner.do_collect_nursery();
        let majit_ir::Const::Ref(moved) = pool.as_slice()[0] else {
            panic!("pool slot stays a Const::Ref");
        };
        assert_ne!(moved, root, "the owning MiniMark forwards the slot");
        assert_eq!(unsafe { *(moved.0 as *const u64) }, 0xA11C_E704);
        assert_eq!(
            sibling.pending_const_pools_len(),
            1,
            "the sibling list is not drained by the owner's minor"
        );
        assert_eq!(
            pool.remembered_state(),
            (majit_ir::SharedConstPool::REMEMBERED_MULTI, 1),
            "owner drain leaves MULTI while the sibling list still holds the pool"
        );

        sibling.do_collect_nursery();
        assert_eq!(sibling.pending_const_pools_len(), 0);
        assert_eq!(
            pool.remembered_state(),
            (0, 0),
            "both drains restore the none marker"
        );

        owner.remember_const_pool(&pool);
        assert_eq!(owner.pending_const_pools_len(), 1);
        let (owner_id, count) = pool.remembered_state();
        assert_ne!(owner_id, 0);
        assert_ne!(owner_id, majit_ir::SharedConstPool::REMEMBERED_MULTI);
        assert_eq!(
            count, 1,
            "remember after both drains is NewlyMarked (single owner)"
        );
        owner.remember_const_pool(&pool);
        assert_eq!(
            pool.remembered_state(),
            (owner_id, 1),
            "a second remember on the same MiniMark is AlreadyMarked"
        );
    }

    #[test]
    fn dropping_a_minimark_releases_its_const_pool_remembered_membership() {
        let _const_ptr_table = const_ptr_table_test_guard();
        let mut owner = crate::collector::MiniMarkGC::with_config(crate::collector::GcConfig {
            nursery_size: 65536,
            large_object_threshold: 1024,
            ..crate::collector::GcConfig::default()
        });
        let type_id = owner.register_type(crate::TypeInfo::simple(16));
        let root = owner.alloc_with_type(type_id, 16);
        unsafe { *(root.0 as *mut u64) = 0xA11C_E708 };
        let pool = majit_ir::SharedConstPool::new(vec![majit_ir::Const::from_gcref(root)]);
        owner.remember_const_pool(&pool);

        let mut sibling = crate::collector::MiniMarkGC::with_config(crate::collector::GcConfig {
            nursery_size: 65536,
            large_object_threshold: 1024,
            ..crate::collector::GcConfig::default()
        });
        sibling.remember_const_pool(&pool);
        assert_eq!(
            pool.remembered_state(),
            (majit_ir::SharedConstPool::REMEMBERED_MULTI, 2),
            "owner then sibling leaves MULTI with count 2"
        );

        drop(sibling);
        owner.do_collect_nursery();
        assert_eq!(
            pool.remembered_state(),
            (0, 0),
            "dropping one MiniMark then draining the other restores the none marker"
        );
    }

    #[test]
    fn pending_const_pool_ref_appended_after_drain_is_forwarded() {
        let _const_ptr_table = const_ptr_table_test_guard();
        let mut owner = crate::collector::MiniMarkGC::with_config(crate::collector::GcConfig {
            nursery_size: 65536,
            large_object_threshold: 1024,
            ..crate::collector::GcConfig::default()
        });
        let type_id = owner.register_type(crate::TypeInfo::simple(16));
        let first = owner.alloc_with_type(type_id, 16);
        unsafe { *(first.0 as *mut u64) = 0xA11C_E705 };
        let pool = majit_ir::SharedConstPool::new(vec![majit_ir::Const::from_gcref(first)]);
        owner.remember_const_pool(&pool);
        owner.do_collect_nursery();
        assert_eq!(owner.pending_const_pools_len(), 0);
        let majit_ir::Const::Ref(moved_first) = pool.as_slice()[0] else {
            panic!("pool slot stays a Const::Ref");
        };
        assert_ne!(moved_first, first);

        let young = owner.alloc_with_type(type_id, 16);
        unsafe { *(young.0 as *mut u64) = 0xA11C_E706 };
        let _hook = unsafe { crate::install_test_remember_const_pool_gc(&mut owner) };
        unsafe {
            pool.push_during_optimization(majit_ir::Const::from_gcref(young));
        }
        drop(_hook);
        assert_eq!(
            owner.pending_const_pools_len(),
            1,
            "the append path re-remembers the drained pool"
        );

        owner.do_collect_nursery();
        let majit_ir::Const::Ref(moved_young) = pool.as_slice()[1] else {
            panic!("appended slot stays a Const::Ref");
        };
        assert_ne!(
            moved_young, young,
            "the append-after-drain slot is forwarded"
        );
        assert_eq!(unsafe { *(moved_young.0 as *const u64) }, 0xA11C_E706);
    }

    #[test]
    fn creating_a_const_pool_with_a_ref_remembers_it() {
        let _const_ptr_table = const_ptr_table_test_guard();
        let mut owner = crate::collector::MiniMarkGC::with_config(crate::collector::GcConfig {
            nursery_size: 65536,
            large_object_threshold: 1024,
            ..crate::collector::GcConfig::default()
        });
        let type_id = owner.register_type(crate::TypeInfo::simple(16));
        let root = owner.alloc_with_type(type_id, 16);
        unsafe { *(root.0 as *mut u64) = 0xA11C_E707 };
        let _hook = unsafe { crate::install_test_remember_const_pool_gc(&mut owner) };
        let pool = majit_ir::SharedConstPool::new(vec![majit_ir::Const::from_gcref(root)]);
        drop(_hook);
        assert_eq!(
            owner.pending_const_pools_len(),
            1,
            "SharedConstPool::new with a Const::Ref is the write barrier"
        );

        owner.do_collect_nursery();
        let majit_ir::Const::Ref(moved) = pool.as_slice()[0] else {
            panic!("pool slot stays a Const::Ref");
        };
        assert_ne!(moved, root, "creation-time remember forwards the slot");
        assert_eq!(unsafe { *(moved.0 as *const u64) }, 0xA11C_E707);
    }

    #[test]
    fn pending_gc_table_pinned_slot_survives_second_minor() {
        let _const_ptr_table = const_ptr_table_test_guard();
        let mut owner = crate::collector::MiniMarkGC::with_config(crate::collector::GcConfig {
            nursery_size: 65536,
            large_object_threshold: 1024,
            ..crate::collector::GcConfig::default()
        });
        let type_id = owner.register_type(crate::TypeInfo::simple(16));
        let root = owner.alloc_with_type(type_id, 16);
        unsafe { *(root.0 as *mut u64) = 0xA11C_E702 };
        assert!(
            owner.pin(root),
            "TypeInfo::simple has no GC pointers, so pin is allowed"
        );
        let table = GcTable::from_gcrefs(&[root]);
        owner.remember_gc_table(&table);
        owner.do_collect_nursery();
        assert_eq!(
            table.slot(0),
            root,
            "a pinned nursery slot is not copied on the first drain"
        );
        owner.unpin(root);
        owner.do_collect_nursery();
        let after_unpin = table.slot(0);
        assert_ne!(
            after_unpin, root,
            "unpin then a second minor copies the young slot out"
        );
        assert_eq!(unsafe { *(after_unpin.0 as *const u64) }, 0xA11C_E702);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn pinned_rewrite_gcrefs_survive_minor_before_in_code() {
        let _const_ptr_table = const_ptr_table_test_guard();
        // `assembler.py` `_allgcrefs` is a GC list: a collection between
        // rewrite and `patch_gcref_table` forwards the entries, and
        // `make_framework_tracer` writes those forwarded addresses.
        // Parking the rewrite Vec in a heap table with a write barrier
        // is that list.
        let mut owner = crate::collector::MiniMarkGC::with_config(crate::collector::GcConfig {
            nursery_size: 65536,
            large_object_threshold: 1024,
            ..crate::collector::GcConfig::default()
        });
        let type_id = owner.register_type(crate::TypeInfo::simple(16));
        let root = owner.alloc_with_type(type_id, 16);
        unsafe { *(root.0 as *mut u64) = 0xA11C_E700 };
        let pinned = GcTable::from_gcrefs(&[root]);
        owner.remember_gc_table(&pinned);
        owner.do_collect_nursery();
        let forwarded = pinned.slots();
        assert_eq!(forwarded.len(), 1);
        assert_ne!(forwarded[0], root, "pin table observes the move");
        assert_eq!(unsafe { *(forwarded[0].0 as *const u64) }, 0xA11C_E700);

        let mut buf = vec![GcRef(0); 1];
        let _table = unsafe { GcTable::in_code(buf.as_mut_ptr() as usize, &forwarded) };
        assert_eq!(
            buf[0], forwarded[0],
            "in_code copies the forwarded address, not the rewrite-time one"
        );
    }
}
