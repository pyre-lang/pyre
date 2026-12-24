//! MiniMark type for the `model.py CompiledLoopToken` a fail descr names.
//!
//! Upstream the token is an ordinary GC object: `JitCellToken.compiled_loop_token`
//! and `ResumeDescr.rd_loop_token` keep it, its `asmmemmgr_gcreftracers` keep
//! the descrs and constants the machine code names, and `__del__` frees the
//! code once nothing reaches it. Here the token is a Rust object, and this
//! cell is its place in the object graph: the cell owns one strong reference
//! to the token, [`crate::JitCellToken::ensure_clt_cell`] roots it, and every
//! resume descr's cell (`fail_descr_cell`) names it.
use std::mem::size_of;
use std::ptr;
use std::sync::Arc;

use majit_ir::GcRef;

use crate::{BackendError, CompiledLoopToken};

/// `TypeInfo` for a `CompiledLoopToken` cell. The payload is one
/// `Arc<CompiledLoopToken>`.
pub fn clt_cell_type_info() -> majit_gc::TypeInfo {
    majit_gc::TypeInfo::with_custom_trace(
        size_of::<Arc<CompiledLoopToken>>(),
        clt_cell_custom_trace,
    )
    .with_old_style_finalizer_fn(clt_cell_finalizer)
}

/// Trace `asmmemmgr_gcreftracers`: one `GCREFTRACER` per gcref array of the
/// loop and its bridges.
unsafe fn clt_cell_custom_trace(obj_addr: usize, f: &mut dyn FnMut(*mut GcRef)) {
    unsafe {
        if *(obj_addr as *const usize) == 0 {
            return;
        }
        let clt = &*(obj_addr as *const Arc<CompiledLoopToken>);
        for tracer in clt.gcref_tracers.lock().iter_mut() {
            f(tracer);
        }
    }
}

/// `model.py CompiledLoopToken.__del__`: release the cell's reference. The
/// token's own `Drop` frees the code when this was the last one. The tracers
/// are turned off here: nothing keeps them past this collection, and another
/// reference to the token can.
unsafe fn clt_cell_finalizer(obj_addr: usize) {
    unsafe {
        let clt = ptr::read(obj_addr as *const Arc<CompiledLoopToken>);
        ptr::write_bytes(obj_addr as *mut u8, 0, size_of::<Arc<CompiledLoopToken>>());
        clt.set_gc_cell(0);
        clt.clear_gcref_tracers();
        drop(clt);
    }
}

/// Allocate the cell that owns one reference to `clt`. The cell is born
/// before the fail-descr cells that name it, and
/// `incminimark.py deal_with_objects_with_finalizers` runs the first
/// registered finalizer of a dead cycle: this one, which leaves the
/// fail-descr cells without a cycle for the next major.
///
/// Nothing roots the cell on return, and nothing may collect before the
/// caller does.
pub(crate) fn new_clt_cell(
    type_id: u32,
    clt: &Arc<CompiledLoopToken>,
    alloc: impl FnOnce(u32, usize) -> GcRef,
    write_barrier: impl FnOnce(GcRef),
) -> Result<GcRef, BackendError> {
    let obj = alloc(type_id, size_of::<Arc<CompiledLoopToken>>());
    if obj.is_null() {
        return Err(BackendError::CompilationFailed(
            "compiled-loop-token cell allocation failed".to_string(),
        ));
    }
    unsafe { ptr::write(obj.0 as *mut Arc<CompiledLoopToken>, Arc::clone(clt)) };
    clt.set_gc_cell(obj.0);
    write_barrier(obj);
    Ok(obj)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fail_descr_cell::FailDescrCells;
    use std::cell::RefCell;
    use std::sync::atomic::Ordering;

    use crate::jitframe::register_jitframe_gc_types;
    use crate::{
        CpuTotalTracker, JitCellToken, descr_owning_green_key, make_resume_guard_descr_typed,
        record_compiled_loop_token,
    };
    use majit_gc::collector::{GcConfig, MiniMarkGC};
    use majit_gc::header::header_of;
    use majit_gc::{GcAllocator, GcFlags, GcStepTransition, GcTable, TypeInfo};
    use majit_ir::{DescrRef, FailDescrCell};

    fn new_gc() -> MiniMarkGC {
        let mut gc = MiniMarkGC::new();
        register_jitframe_gc_types(&mut gc);
        gc
    }

    /// `assemble_loop` / `assemble_bridge` up to `gcreftracers.append`: one
    /// assembly of `guards` guards on `token`, with `consts` in its gcref
    /// table. Returns the `jf_descr` words.
    fn assemble(
        gc: &mut MiniMarkGC,
        token: &JitCellToken,
        guards: usize,
        consts: &[GcRef],
    ) -> Vec<usize> {
        let gc = RefCell::new(gc);
        let alloc = |tid: u32, size: usize| gc.borrow_mut().alloc_oldgen_typed(tid, size);
        let barrier = |obj: GcRef| gc.borrow_mut().do_write_barrier(obj);
        let clt_tid = gc.borrow().clt_cell_type_id();
        let tracer_tid = gc.borrow().gcref_tracer_type_id();
        let cell_tid = gc.borrow().fail_descr_cell_type_id();
        token
            .ensure_clt_cell_with(clt_tid, tracer_tid, alloc, barrier)
            .unwrap();
        let clt = token.compiled_loop_token_expect();
        let mut cells = FailDescrCells::new(cell_tid, clt.gc_cell(), guards);
        let words = (0..guards)
            .map(|_| {
                let descr: DescrRef = make_resume_guard_descr_typed(vec![]);
                descr
                    .as_fail_descr()
                    .unwrap()
                    .set_rd_loop_token_clt(clt.clone());
                cells.push_with(descr, None, alloc, barrier)
            })
            .collect();
        cells.seal().unwrap();
        clt.append_gcreftracer_with(Arc::new(cells), barrier);
        if !consts.is_empty() {
            clt.append_gcreftracer_with(GcTable::from_gcrefs(consts), barrier);
        }
        words
    }

    fn compiled_token(tracker: &Arc<CpuTotalTracker>) -> Arc<JitCellToken> {
        let token = Arc::new(JitCellToken::new(1));
        token.green_key.set(77);
        let clt = token.compiled_loop_token_expect();
        clt.set_loop_token_wref(Arc::downgrade(&token));
        record_compiled_loop_token(tracker, &clt);
        token
    }

    /// The token, its descrs and their cells are one cycle. The number of
    /// majors that free it does not grow with the number of guards.
    #[test]
    fn a_dropped_token_is_freed_by_the_next_major() {
        for guards in [1, 50] {
            let mut gc = new_gc();
            let tracker = Arc::new(CpuTotalTracker::default());
            let token = compiled_token(&tracker);
            let loop_words = assemble(&mut gc, &token, guards, &[]);
            token
                .compiled_loop_token_expect()
                .compiling_a_bridge(&tracker);
            let bridge_words = assemble(&mut gc, &token, guards, &[]);

            for _ in 0..3 {
                gc.do_collect_full();
            }
            assert_eq!(tracker.total_freed_loops.load(Ordering::Relaxed), 0);

            drop(token);
            gc.do_collect_full();
            assert_eq!(tracker.total_freed_loops.load(Ordering::Relaxed), 1);
            assert_eq!(tracker.total_freed_bridges.load(Ordering::Relaxed), 1);
            gc.do_collect_full();
            gc.do_collect_full();
            for word in loop_words.into_iter().chain(bridge_words) {
                assert!(!gc.is_managed_heap_object(word));
            }
        }
    }

    /// A frame names its guard's descr in `jf_descr`, and the descr's
    /// `rd_loop_token` keeps the code and its constants after the
    /// `JitCellToken` is gone.
    #[test]
    fn a_frame_keeps_the_token_of_its_descr() {
        let mut gc = new_gc();
        let leaf_tid = gc.register_type(TypeInfo::simple(16));
        let leaf = gc.alloc_oldgen_typed(leaf_tid, 16);
        let tracker = Arc::new(CpuTotalTracker::default());
        let token = compiled_token(&tracker);
        let mut jf_descr = GcRef(assemble(&mut gc, &token, 3, &[leaf])[1]);
        unsafe { gc.roots.add(&mut jf_descr) };

        drop(token);
        for _ in 0..3 {
            gc.do_collect_full();
        }
        assert_eq!(tracker.total_freed_loops.load(Ordering::Relaxed), 0);
        assert!(gc.is_managed_heap_object(leaf.0));
        let descr = unsafe { &FailDescrCell::from_thin_ptr(jf_descr.0).descr };
        assert_eq!(
            descr_owning_green_key(descr.as_fail_descr().unwrap()),
            Some(77)
        );

        gc.roots.remove(&mut jf_descr);
        for _ in 0..3 {
            gc.do_collect_full();
        }
        assert_eq!(tracker.total_freed_loops.load(Ordering::Relaxed), 1);
        assert!(!gc.is_managed_heap_object(leaf.0));
    }

    /// The token's object names one tracer per gcref array, never what the
    /// arrays hold: a minor after a bridge does not walk the earlier ones.
    #[test]
    fn the_token_traces_one_object_per_gcref_array() {
        let mut gc = new_gc();
        let leaf_tid = gc.register_type(TypeInfo::simple(16));
        let leaf = gc.alloc_oldgen_typed(leaf_tid, 16);
        let tracker = Arc::new(CpuTotalTracker::default());
        let token = compiled_token(&tracker);
        for _ in 0..3 {
            assemble(&mut gc, &token, 5, &[leaf, leaf]);
        }
        let cell = token.compiled_loop_token_expect().gc_cell();
        let tracer_tid = gc.gcref_tracer_type_id().unwrap();
        let mut traced = 0;
        unsafe {
            clt_cell_custom_trace(cell, &mut |slot| {
                assert_eq!((*header_of((*slot).0)).type_id(), tracer_tid);
                traced += 1;
            })
        };
        assert_eq!(traced, 6);
        drop(token);
        gc.do_collect_full();
    }

    /// A tracer that cannot be allocated fails the assembly before any code is
    /// reachable, and the token's loop is still freed.
    #[test]
    fn a_failed_tracer_allocation_rejects_the_bridge() {
        let mut gc = new_gc();
        let tracker = Arc::new(CpuTotalTracker::default());
        let token = compiled_token(&tracker);
        assemble(&mut gc, &token, 2, &[]);
        let clt = token.compiled_loop_token_expect();
        // The loop had no constants, so one of its two tracers is left.
        assert_eq!(clt.unfilled_gcref_tracers(), 1);

        let refused = clt.reserve_gcreftracers_with(
            |_, _| GcRef(0),
            |_| panic!("nothing was stored in the token's object"),
        );
        assert!(refused.is_err());
        assert_eq!(clt.unfilled_gcref_tracers(), 1);
        drop(clt);

        drop(token);
        for _ in 0..3 {
            gc.do_collect_full();
        }
        assert_eq!(tracker.total_freed_loops.load(Ordering::Relaxed), 1);
    }

    /// A rejected assembly's reserved tracers serve the next one.
    #[test]
    fn reserved_tracers_do_not_accumulate() {
        let mut gc = new_gc();
        let tracker = Arc::new(CpuTotalTracker::default());
        let token = compiled_token(&tracker);
        for _ in 0..4 {
            assemble(&mut gc, &token, 1, &[]);
            gc.do_collect_full();
        }
        let clt = token.compiled_loop_token_expect();
        assert_eq!(clt.gcref_tracers.lock().len(), 5);
        drop(clt);
        drop(token);
        gc.do_collect_full();
    }

    /// `gcreftracers.append` on a token the running major has already
    /// traced: only the write barrier shows the cycle the new edges.
    #[test]
    fn a_bridge_compiled_during_marking_is_traced() {
        // Fillers past one step's byte budget keep the cycle in MARKING.
        const FILLER: usize = 1 << 16;
        let mut gc = MiniMarkGC::with_config(GcConfig {
            nursery_size: FILLER,
            ..GcConfig::default()
        });
        register_jitframe_gc_types(&mut gc);
        let filler_tid = gc.register_type(TypeInfo::simple(FILLER));
        let mut fillers: Vec<GcRef> = (0..64)
            .map(|_| gc.alloc_oldgen_typed(filler_tid, FILLER))
            .collect();
        for filler in &mut fillers {
            unsafe { gc.roots.add(filler) };
        }
        let leaf_tid = gc.register_type(TypeInfo::simple(16));
        let leaf = gc.alloc_oldgen_typed(leaf_tid, 16);
        let tracker = Arc::new(CpuTotalTracker::default());
        let token = compiled_token(&tracker);
        let loop_words = assemble(&mut gc, &token, 1, &[]);

        let visited = |obj: usize| unsafe { (*header_of(obj)).has_flag(GcFlags::GCFLAG_VISITED) };
        let marking = (0..100).any(|_| {
            gc.collect_step().new_state == GcStepTransition::STATE_MARKING && visited(loop_words[0])
        });
        assert!(marking, "no major cycle traced the token's cell");
        assert!(!visited(leaf.0), "the leaf must still be white");

        let words = assemble(&mut gc, &token, 1, &[leaf]);
        let finished = (0..1000).any(|_| gc.collect_step().is_done());
        assert!(finished, "the major cycle did not finish");
        assert!(gc.is_managed_heap_object(words[0]));
        assert!(gc.is_managed_heap_object(leaf.0));
        for filler in &mut fillers {
            gc.roots.remove(filler);
        }
    }
}
