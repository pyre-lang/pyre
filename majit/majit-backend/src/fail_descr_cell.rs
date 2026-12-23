//! MiniMark type for a fail-descr cell whose payload is one `DescrRef`.
//!
//! `llsupport/assembler.py get_gcref_from_faildescr`: a fail descr is a GC
//! object. `compile.py ResumeGuardDescr._attrs_` traces `rd_numb` / `rd_consts`
//! as ordinary GC fields. The payload address is the word baked into
//! `jf_descr` (`FailDescrCell::thin_ptr`).
use std::mem::size_of;
use std::ptr;

use majit_ir::{Const, DescrRef, GcRef};

use crate::BackendError;

const _: () = assert!(majit_gc::header::GcHeader::SIZE == majit_ir::GC_HEADER_WORD_SIZE);
const _: () = assert!(size_of::<DescrRef>() == 2 * size_of::<usize>());
#[cfg(target_pointer_width = "64")]
const _: () = assert!(size_of::<DescrRef>() == 16);

/// `TypeInfo` for a MiniMark fail-descr cell.
///
/// Payload is exactly one `DescrRef`. `custom_trace` walks
/// `ResumeGuardDescr._attrs_` (`rd_numb` / `rd_consts`); the old-style
/// finalizer drops the `DescrRef` from `GCBase.execute_finalizers`.
pub fn fail_descr_cell_type_info() -> majit_gc::TypeInfo {
    majit_gc::TypeInfo::with_custom_trace(size_of::<DescrRef>(), fail_descr_cell_custom_trace)
        .with_old_style_finalizer_fn(fail_descr_cell_finalizer)
}

/// Trace `rd_numb` and `rd_consts` the way `MetaInterp::walk_rd_numb_refs_rooting`
/// / `walk_rd_consts_refs_kind` visit descrs reached through CLT tracers.
///
/// `compile.py ResumeGuardDescr._attrs_`.
unsafe fn fail_descr_cell_custom_trace(obj_addr: usize, f: &mut dyn FnMut(*mut GcRef)) {
    unsafe {
        if *(obj_addr as *const usize) == 0 {
            return;
        }
        let descr = &*(obj_addr as *const DescrRef);
        let Some(fd) = descr.as_fail_descr() else {
            return;
        };
        fd.visit_rd_numb(&mut |r: &mut GcRef| f(r as *mut GcRef));
        if let Some(pool) = fd.rd_consts_pool() {
            for c in pool.as_mut_vec_for_gc().iter_mut() {
                if let Const::Ref(gcref) = c {
                    f(gcref as *mut GcRef);
                }
            }
        }
    }
}

/// Release the payload `DescrRef` from `GCBase.execute_finalizers`.
///
/// Upstream releases the descr by GC reachability. The descr owns Rust state
/// whose last drop can run `CompiledLoopToken::drop` (`model.py
/// CompiledLoopToken.__del__`, an old-style finalizer upstream), so the
/// release runs from `GCBase.execute_finalizers`, not inside the sweep.
unsafe fn fail_descr_cell_finalizer(obj_addr: usize) {
    unsafe {
        let d = ptr::read(obj_addr as *const DescrRef);
        ptr::write_bytes(obj_addr as *mut u8, 0, size_of::<DescrRef>());
        drop(d);
    }
}

/// Write `descr` into the cell payload and return the `jf_descr` word.
///
/// # Safety
/// `obj` is a live MiniMark payload of [`fail_descr_cell_type_info`].
pub unsafe fn init_fail_descr_cell(obj: GcRef, descr: DescrRef) -> usize {
    unsafe {
        ptr::write(obj.0 as *mut DescrRef, descr);
    }
    obj.0
}

/// The fail-descr cells one assembly bakes into `jf_descr`, kept alive for
/// the loop's life.
///
/// `rewrite.py GcRewriterAssembler.rewrite` appends each guard / FINISH
/// descr gcref to the loop's gcref list and `assembler.py
/// get_gcref_from_faildescr` names it from there; the list is traced by the
/// loop's `gcreftracer.py` tracer. `Gc` is that shape: MiniMark cells
/// rooted by a `GcTable` once [`Self::seal`] runs. `Host` is the
/// collector-less descr (`GcLLDescr_boehm`): immortal-header host cells.
pub enum FailDescrCells {
    Host(majit_ir::FailDescrStore),
    Gc {
        type_id: u32,
        cells: Vec<GcRef>,
        table: Option<std::sync::Arc<majit_gc::GcTable>>,
        /// A cell allocation returned NULL, where `incminimark.py
        /// external_malloc` raises `MemoryError`. [`Self::seal`] returns it,
        /// so code emission between the pushes stays infallible.
        alloc_failed: bool,
    },
}

impl Default for FailDescrCells {
    fn default() -> Self {
        Self::Host(majit_ir::FailDescrStore::default())
    }
}

impl FailDescrCells {
    pub fn new(cell_type_id: Option<u32>, capacity: usize) -> Self {
        match cell_type_id {
            None => Self::Host(majit_ir::FailDescrStore::with_capacity(capacity)),
            Some(t) => Self::Gc {
                type_id: t,
                cells: Vec::with_capacity(capacity),
                table: None,
                alloc_failed: false,
            },
        }
    }

    /// Own a cell for `descr` and return its `jf_descr` word. The word is 0
    /// once an allocation has failed; [`Self::seal`] then rejects the
    /// assembly, so no emitted code runs with it.
    pub fn push(&mut self, descr: DescrRef) -> usize {
        self.push_with(
            descr,
            majit_gc::alloc_oldgen_typed,
            majit_gc::gc_write_barrier_managed,
        )
    }

    /// `gcreftracer.py make_framework_tracer`: allocate, fill the object,
    /// then `llop.gc_writebarrier(tr)`, with no GC from the allocation to
    /// the barrier.
    fn push_with(
        &mut self,
        descr: DescrRef,
        alloc: impl FnOnce(u32, usize) -> GcRef,
        write_barrier: impl FnOnce(GcRef),
    ) -> usize {
        match self {
            Self::Host(s) => s.push(descr),
            Self::Gc {
                type_id,
                cells,
                table,
                alloc_failed,
            } => {
                assert!(table.is_none(), "push after seal");
                if *alloc_failed {
                    return 0;
                }
                // `alloc_oldgen_typed` is non-collecting and the object never
                // moves. A cell born while a major is MARKING is born VISITED
                // before its payload is written, so this cycle would never
                // scan the `rd_numb` / `rd_consts` it stores.
                // `incminimark.py write_barrier` remembers the cell, which
                // makes marking trace it again and the next minor forward its
                // young children. The barrier does not root the cell: until
                // `seal` it is safe only as long as no major starts.
                let obj = alloc(*type_id, size_of::<DescrRef>());
                if obj.is_null() {
                    *alloc_failed = true;
                    return 0;
                }
                let addr = unsafe { init_fail_descr_cell(obj, descr) };
                write_barrier(obj);
                cells.push(obj);
                addr
            }
        }
    }

    /// Root the cells once the last one is pushed. An error means some
    /// [`Self::push`] returned 0; the caller discards the assembly before it
    /// publishes any address.
    pub fn seal(&mut self) -> Result<(), BackendError> {
        if let Self::Gc {
            cells,
            table,
            alloc_failed,
            ..
        } = self
        {
            if *alloc_failed {
                return Err(BackendError::CompilationFailed(
                    "fail-descr cell allocation failed".to_string(),
                ));
            }
            if table.is_none() && !cells.is_empty() {
                *table = Some(majit_gc::GcTable::from_gcrefs(cells));
            }
        }
        Ok(())
    }

    pub fn for_each_descr(&self, mut f: impl FnMut(&DescrRef)) {
        match self {
            Self::Host(s) => {
                for cell in s.iter() {
                    f(&cell.descr);
                }
            }
            Self::Gc { cells, .. } => {
                for obj in cells {
                    // Payload is live while `self` roots it.
                    f(unsafe { &*(obj.0 as *const DescrRef) });
                }
            }
        }
    }

    pub fn host_store(&self) -> Option<&majit_ir::FailDescrStore> {
        match self {
            Self::Host(s) => Some(s),
            Self::Gc { .. } => None,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Host(s) => s.iter().count(),
            Self::Gc { cells, .. } => cells.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        match self {
            Self::Host(s) => s.iter().count() == 0,
            Self::Gc { cells, .. } => cells.is_empty(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::sync::Arc;

    use crate::jitframe::register_jitframe_gc_types;
    use crate::make_resume_guard_descr_typed;
    use majit_gc::collector::MiniMarkGC;
    use majit_gc::header::header_of;
    use majit_gc::{GcAllocator, GcFlags, GcStepTransition, TypeInfo};
    use majit_ir::FailDescrCell;
    use majit_ir::descr::make_finish_descr;

    /// [`FailDescrCells::push`] on a local collector instead of the active one.
    fn push_on(cells: &mut FailDescrCells, gc: &mut MiniMarkGC, descr: DescrRef) -> usize {
        let gc = RefCell::new(gc);
        cells.push_with(
            descr,
            |t, s| gc.borrow_mut().alloc_oldgen_typed(t, s),
            |obj| gc.borrow_mut().do_write_barrier(obj),
        )
    }

    #[test]
    fn fail_descr_cell_finalizer_releases_descr_after_unreachable() {
        let mut gc = MiniMarkGC::new();
        register_jitframe_gc_types(&mut gc);
        let cell_tid = gc.fail_descr_cell_type_id().expect("cell type id");
        let descr: DescrRef = make_finish_descr(0, vec![]);
        let obj = gc.alloc_oldgen_typed(cell_tid, size_of::<DescrRef>());
        assert!(!obj.is_null());
        unsafe { init_fail_descr_cell(obj, descr.clone()) };
        assert_eq!(Arc::strong_count(&descr), 2);

        gc.do_collect_full();
        assert_eq!(Arc::strong_count(&descr), 1);
        assert!(gc.is_managed_heap_object(obj.0));

        gc.do_collect_full();
        assert!(!gc.is_managed_heap_object(obj.0));
    }

    #[test]
    fn fail_descr_cell_rooted_survives() {
        let mut gc = MiniMarkGC::new();
        register_jitframe_gc_types(&mut gc);
        let cell_tid = gc.fail_descr_cell_type_id().expect("cell type id");
        let descr: DescrRef = make_finish_descr(0, vec![]);
        let mut obj = gc.alloc_oldgen_typed(cell_tid, size_of::<DescrRef>());
        assert!(!obj.is_null());
        unsafe { init_fail_descr_cell(obj, descr.clone()) };
        unsafe { gc.roots.add(&mut obj) };

        gc.do_collect_full();
        gc.do_collect_full();
        assert_eq!(Arc::strong_count(&descr), 2);
        unsafe {
            assert!(Arc::ptr_eq(
                &FailDescrCell::from_thin_ptr(obj.0).descr,
                &descr
            ));
            gc.roots.remove(&mut obj);
        }
    }

    #[test]
    fn fail_descr_cells_gc_push_seal_roots_cells() {
        let mut gc = MiniMarkGC::new();
        register_jitframe_gc_types(&mut gc);
        let cell_tid = gc.fail_descr_cell_type_id().expect("cell type id");
        let descr_a: DescrRef = make_finish_descr(0, vec![]);
        let descr_b: DescrRef = make_finish_descr(1, vec![]);
        let mut cells = FailDescrCells::new(Some(cell_tid), 2);
        let addr_a = push_on(&mut cells, &mut gc, descr_a.clone());
        let addr_b = push_on(&mut cells, &mut gc, descr_b.clone());
        cells.seal().expect("every cell was allocated");
        gc.do_collect_full();
        gc.do_collect_full();
        assert_eq!(Arc::strong_count(&descr_a), 2);
        assert_eq!(Arc::strong_count(&descr_b), 2);
        assert!(gc.is_managed_heap_object(addr_a));
        assert!(gc.is_managed_heap_object(addr_b));
        drop(cells);
        gc.do_collect_full();
        gc.do_collect_full();
        assert_eq!(Arc::strong_count(&descr_a), 1);
        assert_eq!(Arc::strong_count(&descr_b), 1);
    }

    #[test]
    fn cell_born_during_marking_keeps_its_children() {
        let mut gc = MiniMarkGC::new();
        register_jitframe_gc_types(&mut gc);
        let cell_tid = gc.fail_descr_cell_type_id().expect("cell type id");
        let leaf_tid = gc.register_type(TypeInfo::simple(16));
        let leaf = gc.alloc_oldgen_typed(leaf_tid, 16);
        assert!(!leaf.is_null());

        // The pool predates the cycle, and nothing but the cell will trace it.
        let descr: DescrRef = make_resume_guard_descr_typed(vec![]);
        descr
            .as_fail_descr()
            .expect("resume guard descr")
            .set_rd_consts(Some(vec![Const::Ref(leaf)]));

        let started =
            (0..10).any(|_| gc.collect_step().new_state == GcStepTransition::STATE_MARKING);
        assert!(started, "no major cycle reached MARKING");
        assert!(gc.is_managed_heap_object(leaf.0));
        let visited = |obj: usize| unsafe { (*header_of(obj)).has_flag(GcFlags::GCFLAG_VISITED) };
        assert!(!visited(leaf.0), "the leaf must still be white");

        let mut cells = FailDescrCells::new(Some(cell_tid), 1);
        let cell = push_on(&mut cells, &mut gc, descr.clone());
        cells.seal().expect("every cell was allocated");
        assert!(visited(cell), "the cell must be born black");
        assert!(!visited(leaf.0), "the leaf must still be white");

        let finished = (0..100).any(|_| gc.collect_step().is_done());
        assert!(finished, "the major cycle did not finish");
        assert!(gc.is_managed_heap_object(cell));
        assert!(gc.is_managed_heap_object(leaf.0));

        drop(cells);
        gc.do_collect_full();
        gc.do_collect_full();
        assert_eq!(Arc::strong_count(&descr), 1);
        assert!(!gc.is_managed_heap_object(cell));
        assert!(!gc.is_managed_heap_object(leaf.0));
    }

    #[test]
    fn failed_cell_allocation_is_reported_by_seal() {
        let mut gc = MiniMarkGC::new();
        register_jitframe_gc_types(&mut gc);
        let cell_tid = gc.fail_descr_cell_type_id().expect("cell type id");
        let mut cells = FailDescrCells::new(Some(cell_tid), 3);
        assert_ne!(
            push_on(&mut cells, &mut gc, make_finish_descr(0, vec![])),
            0
        );

        let failed: DescrRef = make_finish_descr(1, vec![]);
        let word = cells.push_with(
            failed.clone(),
            |_, _| GcRef(0),
            |_| panic!("no cell to barrier"),
        );
        assert_eq!(word, 0);
        assert_eq!(Arc::strong_count(&failed), 1);

        let later: DescrRef = make_finish_descr(2, vec![]);
        let word = cells.push_with(
            later.clone(),
            |_, _| panic!("allocation after a failure"),
            |_| panic!("no cell to barrier"),
        );
        assert_eq!(word, 0);
        assert_eq!(Arc::strong_count(&later), 1);

        assert_eq!(cells.len(), 1);
        assert!(matches!(
            cells.seal(),
            Err(BackendError::CompilationFailed(_))
        ));
    }

    #[test]
    fn fail_descr_cells_host_for_each_descr() {
        let mut cells = FailDescrCells::new(None, 2);
        let descr_a: DescrRef = make_finish_descr(0, vec![]);
        let descr_b: DescrRef = make_finish_descr(1, vec![]);
        cells.push(descr_a.clone());
        cells.push(descr_b.clone());
        let mut seen = Vec::new();
        cells.for_each_descr(|d| seen.push(Arc::clone(d)));
        assert_eq!(seen.len(), 2);
        assert!(Arc::ptr_eq(&seen[0], &descr_a));
        assert!(Arc::ptr_eq(&seen[1], &descr_b));
        assert!(cells.host_store().is_some());
    }
}
