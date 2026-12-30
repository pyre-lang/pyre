//! The deadframe of a backend whose jitframes are allocated outside the GC
//! heap.
//!
//! `execute_token` mints the frame at `llmodel.py malloc_jitframe` and
//! hands that same value back at `llmodel.py return ll_frame` — the
//! deadframe IS the jitframe here as well, so nothing is copied out and the
//! accessors read `jf_frame[]` in place. What differs from
//! [`crate::deadframe::JitFrameDeadFrame`] is
//! ownership: these frames come from [`crate::jitframe::alloc_off_gc_jitframe`]
//! instead of the nursery, so they never move, take no root slot, and this
//! value's `Drop` releases each off-GC host link of the `jf_forward`
//! chain it was handed.
use parking_lot::RwLock;
use std::sync::{Arc, OnceLock};

use majit_ir::{DescrRef, GcRef};

use crate::jitframe::JitFrame;

/// Concrete data stored in DeadFrame by a backend whose frames live off the
/// GC heap.
///
/// **THE DEADFRAME IS THE JITFRAME.** `llmodel.py grab_exc_value` obtains it by
/// `lltype.cast_opaque_ptr(jitframe.JITFRAMEPTR, deadframe)` and reads
/// `jf_guard_exc` / `jf_savedata` straight off it; `llmodel.py:298` allocates
/// exactly one `malloc_jitframe` per `execute_token`, and `:328` returns that
/// same object as the deadframe. So there is nothing to copy out of the frame
/// and no second structure to describe it: this type is the cast, and the
/// accessors below are the reads.
///
/// `llmodel.py get_latest_descr` / `_decode_pos` load `deadframe.jf_descr`
/// on every call (ResumeGuardDescr family for guards, DoneWithThisFrame*/
/// ExitFrameWithExceptionDescrRef for FINISH exits). An owning deadframe
/// also keeps the descr that word named at construction (`minted_descr`),
/// because this frame is off the GC heap and `jitframe.py jitframe_trace`
/// never sees it.
pub struct LibcJitFrameDeadFrame {
    /// The frame compiled code returned — the tip of `head`'s `jf_forward`
    /// chain whenever `_check_frame_depth` reallocated on the way.
    tip: *mut JitFrame,
    /// Head of the chain this deadframe OWNS and releases on drop, or `None`
    /// when the frames belong to somebody else. `Backend::force` mints a
    /// deadframe over the frame of a compiled run that is still executing
    /// (`llmodel.py force` likewise returns that frame rather than a
    /// copy), and freeing it there would pull the ground out from under the
    /// caller.
    owned_head: Option<*mut JitFrame>,
    /// Number of slots the frame carries. Bounds the index space the
    /// accessors answer for; an index past it reads 0.
    num_slots: usize,
    /// `jf_descr` word at construction and the descr its cell held.
    ///
    /// `jitframe.py jitframe_trace` keeps `jf_descr` alive while a GC frame
    /// is reachable. This frame is off the GC heap and its cell belongs to
    /// the loop (`free_loop_and_bridges` frees it), so the deadframe keeps
    /// the descr itself and readers use it while `jf_descr` still holds
    /// that word.
    minted_descr: Option<(usize, DescrRef)>,
    /// The `rd_loop_token` of `jf_descr` and of `jf_force_descr` at
    /// construction. It is a strong attribute upstream, and
    /// `jitframe_trace` keeps both descrs: a FINISH after
    /// GUARD_NOT_FORCED_2 leaves a `jf_gcmap` of the armed guard's loop
    /// behind.
    _loops: [Option<Arc<crate::CompiledLoopToken>>; 2],
}

impl std::fmt::Debug for LibcJitFrameDeadFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LibcJitFrameDeadFrame")
            .field("num_values", &self.num_slots)
            .field("owns_frame", &self.owned_head.is_some())
            .field("fail_descr", &self.latest_fail_descr().repr())
            .finish()
    }
}

impl LibcJitFrameDeadFrame {
    /// Take ownership of the jitframe chain `head` and present its tip as the
    /// deadframe.
    ///
    /// # Safety
    /// `head` is a live `jf_forward` chain this value owns. Off-GC host
    /// links are `register_libc_jitframe`-tracked and no one else frees
    /// them; GC links stay for the collector. `tip` is a node of that
    /// chain, and the compiled epilogue has already popped every host
    /// node off the JF shadow stack. A non-zero `jf_descr` or
    /// `jf_force_descr` must name a live `majit_ir::FailDescrCell` at this
    /// point.
    pub unsafe fn owning(head: *mut JitFrame, tip: *mut JitFrame, num_slots: usize) -> Self {
        let owning_clt = |word: usize| {
            (word != 0)
                .then(|| crate::deadframe::fail_descr_from_jf_descr_word(word))
                .and_then(crate::descr_owning_clt)
        };
        let word = unsafe { crate::llmodel::get_latest_descr(tip) };
        let minted_descr = (word != 0).then(|| {
            let descr = crate::deadframe::fail_descr_arc_from_jf_descr_word(word);
            (word, descr)
        });
        let loops = [word, unsafe { (*tip).jf_force_descr }].map(owning_clt);
        // Interior refs are only roots while a collector can run. With none
        // installed, publishing the address is a set nothing walks.
        if majit_gc::collector_installed() {
            register_live_deadframe(tip as usize);
        }
        LibcJitFrameDeadFrame {
            tip,
            owned_head: Some(head),
            num_slots,
            minted_descr,
            _loops: loops,
        }
    }

    /// Present `frame` as a deadframe without taking ownership of it.
    ///
    /// The running code keeps its loop alive, so the cell `jf_descr` names stays live.
    ///
    /// # Safety
    /// `frame` must outlive the returned value.
    pub unsafe fn borrowing(frame: *mut JitFrame, num_slots: usize) -> Self {
        LibcJitFrameDeadFrame {
            tip: frame,
            owned_head: None,
            num_slots,
            minted_descr: None,
            _loops: [None, None],
        }
    }

    /// `llmodel.py get_latest_descr` — `jf_descr` of this frame.
    #[inline]
    fn latest_descr_word(&self) -> usize {
        unsafe { crate::llmodel::get_latest_descr(self.tip) }
    }

    /// Borrowed FailDescr from the kept descr or the cell `jf_descr` names.
    ///
    /// `llmodel.py get_latest_descr` / `FailDescrCell::from_thin_ptr`.
    #[inline]
    pub fn latest_fail_descr(&self) -> &dyn crate::FailDescr {
        let word = self.latest_descr_word();
        if let Some((w, d)) = &self.minted_descr
            && *w == word
        {
            return d
                .as_fail_descr()
                .expect("a compiled exit's descr always implements FailDescr");
        }
        crate::deadframe::fail_descr_from_jf_descr_word(word)
    }

    /// The `DescrRef` from the kept descr or the cell `jf_descr` names
    /// (`recover_fail_descr_cell`).
    ///
    /// `llmodel.py get_latest_descr`.
    #[inline]
    pub fn latest_fail_descr_arc(&self) -> DescrRef {
        let word = self.latest_descr_word();
        if let Some((w, d)) = &self.minted_descr
            && *w == word
        {
            return d.clone();
        }
        crate::deadframe::fail_descr_arc_from_jf_descr_word(word)
    }

    /// The frame this deadframe reads through — the tip of the chain the run
    /// returned.
    ///
    /// The counterpart of [`crate::deadframe::JitFrameDeadFrame::jf_gcref`],
    /// but a plain address rather than a re-read of a root slot: these frames
    /// are allocated off the GC heap and never move, so the address the
    /// deadframe was minted with stays correct for its whole lifetime. It is
    /// also the key an owning deadframe is held under in `LIVE_DEADFRAMES`.
    #[inline]
    pub fn frame_addr(&self) -> usize {
        self.tip as usize
    }

    /// `llmodel.py _decode_pos` — the jitframe slot logical failarg
    /// `index` lives in, or `None` when the descr maps it nowhere.
    ///
    /// `get_latest_descr` / `_decode_pos` re-read `deadframe.jf_descr` on
    /// every call. Indices past `rd_locs` fall through to identity slot
    /// indexing: FINISH / JUMP / execute_token, and the synthetic descrs the
    /// runner mints. Guards always stamp the real slot. The logical index is
    /// decoded before the physical frame bound is checked: sparse resume data
    /// can have more failarg positions than this fallback bound, while a late
    /// failarg still maps to a valid live frame slot.
    fn slot_of(&self, index: usize) -> Option<usize> {
        let locs = self.latest_fail_descr().rd_locs();
        if let Some(&pos) = locs.get(index) {
            (pos != 0xFFFF).then_some(pos as usize)
        } else if index < self.num_slots {
            Some(index)
        } else {
            None
        }
    }

    pub fn get_int(&self, index: usize) -> i64 {
        match self.slot_of(index) {
            Some(slot) => unsafe { crate::llmodel::get_int_value_direct(self.tip, slot) as i64 },
            None => 0,
        }
    }

    /// `llmodel.py get_value_direct` — the raw frame word at a
    /// deadframe SLOT. `get_int` maps its argument through `slot_of`'s
    /// `rd_locs` decode (`llmodel.py _decode_pos`); this does not,
    /// because the slot a GUARD_VALUE counter records is a register or frame
    /// position of the failing trace, not a fail-argument index.
    pub fn get_int_at_slot(&self, slot: usize) -> i64 {
        if slot >= self.num_slots {
            return 0;
        }
        unsafe { crate::llmodel::get_int_value_direct(self.tip, slot) as i64 }
    }

    pub fn get_float(&self, index: usize) -> f64 {
        f64::from_bits(self.get_int(index) as u64)
    }

    pub fn get_ref(&self, index: usize) -> GcRef {
        GcRef(self.get_int(index) as usize)
    }

    /// `cpu.grab_exc_value(deadframe)` (llmodel.py) — read
    /// `jf_guard_exc` off the frame. The exc=True failure-recovery stub staged
    /// `pos_exc_value` there for must_save_exception guards; other guards
    /// leave it NULL.
    pub fn exc_value(&self) -> GcRef {
        GcRef(unsafe { (*self.tip).jf_guard_exc })
    }

    /// `cpu.get_savedata_ref(deadframe)` (llmodel.py) — read
    /// `jf_savedata` off the frame.
    pub fn get_savedata_ref(&self) -> GcRef {
        GcRef(unsafe { (*self.tip).jf_savedata })
    }

    /// `cpu.set_savedata_ref(deadframe, data)` (llmodel.py) — write
    /// `jf_savedata` on the frame.
    pub fn set_savedata_ref(&mut self, data: GcRef) {
        unsafe { (*self.tip).jf_savedata = data.0 };
    }
}

/// Walk `jf_forward` (`jitframe.py` `jitframe_resolve`) and release each
/// off-GC host block. `llmodel.py` `jitframe_allocate` is
/// `lltype.malloc(JITFRAME)` — a GC object never freed explicitly — so a
/// GC link is left for the collector. `malloc_jitframe_no_collect` may mint
/// that replacement onto a host head (`llmodel.py` `realloc_frame` stores
/// `frame.jf_forward = new_frame`).
///
/// Host vs GC is [`crate::jitframe::jitframe_is_off_gc_host`]: the mimic
/// header word equals [`majit_gc::header::OFF_GC_HOST_MARKER`], not a
/// zero word (`GcHeader::new(0)` is also zero). Host bookkeeping is
/// [`crate::jitframe::release_malloc_host_jitframe`] inside
/// [`crate::jitframe::free_host_jitframe`].
///
/// # Safety
/// `head` is a live `jf_forward` chain. Off-GC host links must not still
/// be a GC root (`gen_footer_shadowstack` has popped them). GC links stay
/// reachable for the collector.
pub unsafe fn free_jitframe_chain(head: *mut JitFrame) {
    let mut cur = head;
    while !cur.is_null() {
        let next = unsafe { (*cur).jf_forward };
        if unsafe { crate::jitframe::jitframe_is_off_gc_host(cur) } {
            unsafe { crate::jitframe::free_host_jitframe(cur) };
        }
        cur = next;
    }
}

impl Drop for LibcJitFrameDeadFrame {
    fn drop(&mut self) {
        let Some(head) = self.owned_head else {
            return;
        };
        unregister_live_deadframe(self.tip as usize);
        unsafe { free_jitframe_chain(head) };
    }
}

// Live deadframes as GC roots.

/// Payload addresses of the jitframes currently held as deadframes.
///
/// Between a compiled run returning and its [`LibcJitFrameDeadFrame`]
/// dropping, the frame is off the JF shadow stack — `gen_footer_shadowstack`
/// pops it in the epilogue — but its interior `Ref` slots are still live,
/// because that is the window in which the frontend reads them. Nothing else
/// in the collector's root phase can see them, and majit has no conservative
/// stack scan to fall back on, so the set is published to `majit-gc` through
/// [`majit_gc::ActiveGcDeadFrameHooks`] and walked there as a root source.
///
/// Process-global rather than thread-local, matching
/// `shadow_stack::register_libc_jitframe`'s own registry: a collection can run
/// on a thread other than the one holding the deadframe, and a thread-local set
/// would be invisible to it.
// Same shape as `shadow_stack`'s libc-jitframe list: a flat vec, and a
// flag so a process that never publishes a deadframe does not take the lock
// on every drop. A collection walks the vec; hashing the address added a
// SipHash on every entry and exit.
static LIVE_DEADFRAMES_USED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
static LIVE_DEADFRAMES: OnceLock<RwLock<Vec<usize>>> = OnceLock::new();

fn live_deadframes() -> &'static RwLock<Vec<usize>> {
    LIVE_DEADFRAMES.get_or_init(|| RwLock::new(Vec::new()))
}

fn register_live_deadframe(addr: usize) {
    LIVE_DEADFRAMES_USED.store(true, std::sync::atomic::Ordering::Release);
    let mut set = live_deadframes().write();
    if !set.contains(&addr) {
        set.push(addr);
    }
}

fn unregister_live_deadframe(addr: usize) {
    if !LIVE_DEADFRAMES_USED.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let mut set = live_deadframes().write();
    if let Some(index) = set.iter().position(|&slot| slot == addr) {
        set.swap_remove(index);
    }
}

/// [`majit_gc::LiveDeadFrameWalkerFn`] for the off-GC frame registry.
pub fn walk_live_deadframes(visit: &mut dyn FnMut(usize)) {
    for &addr in live_deadframes().read().iter() {
        visit(addr);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use majit_ir::Type;

    #[test]
    fn sparse_logical_index_is_decoded_before_physical_frame_bound() {
        let descr = crate::make_resume_guard_descr_typed(vec![Type::Int; 45]);
        let fail_descr = descr.as_fail_descr().expect("resume guard descr");
        let mut rd_locs = vec![0xFFFF; 45];
        rd_locs[40] = 15;
        rd_locs[41] = 13;
        rd_locs[42] = 27;
        rd_locs[44] = 28;
        fail_descr.set_rd_locs(rd_locs.into());

        // `llmodel.py get_latest_descr` / `_decode_pos` load `jf_descr` off
        // the live frame. Isolate `_decode_pos`'s logical-to-physical
        // ordering on a real off-GC jitframe whose descr word names `descr`.
        let frame_ptr = crate::jitframe::alloc_off_gc_jitframe(JitFrame::alloc_size(36));
        assert!(!frame_ptr.is_null());
        unsafe {
            JitFrame::init(frame_ptr, std::ptr::null(), 36);
            crate::llmodel::set_latest_descr(frame_ptr, majit_ir::descr_instance_ptr(&descr));
        }
        let frame = unsafe { LibcJitFrameDeadFrame::borrowing(frame_ptr, 36) };

        assert_eq!(frame.slot_of(40), Some(15));
        assert_eq!(frame.slot_of(41), Some(13));
        assert_eq!(frame.slot_of(42), Some(27));
        assert_eq!(frame.slot_of(43), None);
        assert_eq!(frame.slot_of(44), Some(28));
        assert_eq!(frame.slot_of(45), None);

        drop(frame);
        unsafe { crate::jitframe::free_off_gc_jitframe(frame_ptr) };
    }

    /// A host head forwarded (`jf_forward`) to a type-id-0 non-host
    /// JITFRAME must free only the host link. The non-host payload lives
    /// in this test's buffer: `GcHeader::new(0)` is word 0, which used to
    /// look like an off-GC mimic header, and the size-slot poison makes
    /// `free_off_gc_jitframe` panic (`Layout`) or park this buffer as a
    /// host block.
    #[test]
    fn free_jitframe_chain_releases_host_and_leaves_non_host_forward() {
        use crate::jitframe::{JitFrameInfo, jitframe_is_off_gc_host, malloc_host_jitframe};

        let depth = 4;
        let bytes = JitFrame::alloc_size(depth);
        let prefix = 2 * majit_gc::header::GcHeader::SIZE;
        let word_count = prefix.saturating_add(bytes).div_ceil(8);
        let mut buf = vec![0u64; word_count];
        buf[0] = u64::MAX;
        buf[1] = majit_gc::header::GcHeader::new(0).tid_and_flags;

        let gc_frame = unsafe { (buf.as_mut_ptr() as *mut u8).add(prefix) as *mut JitFrame };
        let host = malloc_host_jitframe(bytes);
        let info = JitFrameInfo::default();
        unsafe {
            JitFrame::init(host, &info, depth);
            JitFrame::init(gc_frame, &info, depth);
            *JitFrame::slot_ptr(gc_frame, 0) = 0x11C0_FFEE;
            (*host).jf_forward = gc_frame;
            assert!(jitframe_is_off_gc_host(host));
            assert!(
                !jitframe_is_off_gc_host(gc_frame),
                "a type-id-0 header must not be classified as a host block"
            );
            majit_gc::shadow_stack::register_libc_jitframe(host as usize);
            super::free_jitframe_chain(host);
            // A buggy walk parks this buffer (size-slot `u64::MAX`) as a
            // host block; the next host malloc then returns `gc_frame`.
            let recycled = malloc_host_jitframe(JitFrame::alloc_size(1));
            assert!(
                recycled != gc_frame,
                "non-host forward link was released as a host block"
            );
            crate::jitframe::free_host_jitframe(recycled);
            #[cfg(not(debug_assertions))]
            assert!(
                !majit_gc::shadow_stack::is_libc_jitframe(host as usize),
                "host frame must have been released by free_host_jitframe"
            );
            majit_gc::shadow_stack::unregister_libc_jitframe(host as usize);
            assert_eq!(
                buf[0],
                u64::MAX,
                "non-host size-slot poison must be untouched"
            );
            assert_eq!(
                (*majit_gc::header::header_of(gc_frame as usize)).tid_and_flags,
                0
            );
            assert_eq!(*JitFrame::slot_ptr(gc_frame, 0), 0x11C0_FFEE);
            assert!((*gc_frame).jf_forward.is_null());
            assert!(!jitframe_is_off_gc_host(gc_frame));
        }
    }

    #[test]
    fn owning_deadframe_keeps_descr_after_cell_is_freed() {
        use crate::jitframe::malloc_host_jitframe;

        let n = 1;
        let frame = malloc_host_jitframe(JitFrame::alloc_size(n));
        assert!(!frame.is_null());
        let descr = crate::make_resume_guard_descr_typed(vec![Type::Int; 1]);
        let mut store = majit_ir::FailDescrStore::with_capacity(1);
        let word = store.push(descr.clone());
        unsafe {
            JitFrame::init(frame, std::ptr::null(), n);
            crate::llmodel::set_latest_descr(frame, word);
        }
        let deadframe = unsafe { LibcJitFrameDeadFrame::owning(frame, frame, n) };
        drop(store);
        assert!(Arc::ptr_eq(&deadframe.latest_fail_descr_arc(), &descr));
        assert_eq!(deadframe.latest_fail_descr().fail_arg_types().len(), 1);
        drop(deadframe);
        assert_eq!(Arc::strong_count(&descr), 1);
    }

    /// Whether an owning deadframe over a frame with these two descrs keeps
    /// the loop of `guard` once its `JitCellToken` is gone.
    fn deadframe_keeps_the_loop(finished: bool) -> bool {
        let n = 1;
        let frame = crate::jitframe::malloc_host_jitframe(JitFrame::alloc_size(n));
        assert!(!frame.is_null());
        let token = crate::JitCellToken::new(1_500_501);
        let clt = token.compiled_loop_token_expect();
        let guard = crate::make_resume_guard_descr_typed(vec![Type::Ref; 1]);
        guard
            .as_fail_descr()
            .unwrap()
            .set_rd_loop_token_clt(clt.clone());
        let mut store = majit_ir::FailDescrStore::with_capacity(2);
        let guard_word = store.push(guard);
        let done_word = store.push(Arc::new(crate::DoneWithThisFrameDescrRef::new()));
        unsafe {
            JitFrame::init(frame, std::ptr::null(), n);
            if finished {
                (*frame).jf_force_descr = guard_word;
            }
            let word = if finished { done_word } else { guard_word };
            crate::llmodel::set_latest_descr(frame, word);
        }
        let deadframe = unsafe { LibcJitFrameDeadFrame::owning(frame, frame, n) };
        let weak = Arc::downgrade(&clt);
        drop((clt, token, store));
        let kept = weak.upgrade().is_some();
        drop(deadframe);
        assert!(
            weak.upgrade().is_none(),
            "the loop goes with its last frame"
        );
        kept
    }

    /// `jitframe_trace` visits `jf_descr` and `jf_force_descr` alike, so a
    /// frame whose two descrs belong to different loops keeps both.
    #[test]
    fn owning_deadframe_keeps_the_loops_of_both_descrs() {
        let n = 1;
        let frame = crate::jitframe::malloc_host_jitframe(JitFrame::alloc_size(n));
        assert!(!frame.is_null());
        let mut store = majit_ir::FailDescrStore::with_capacity(2);
        let [(word, exited), (force_word, armed)] = [1_500_502, 1_500_503].map(|number| {
            let clt = crate::JitCellToken::new(number).compiled_loop_token_expect();
            let guard = crate::make_resume_guard_descr_typed(vec![Type::Ref; 1]);
            guard
                .as_fail_descr()
                .unwrap()
                .set_rd_loop_token_clt(clt.clone());
            (store.push(guard), clt)
        });
        unsafe {
            JitFrame::init(frame, std::ptr::null(), n);
            (*frame).jf_force_descr = force_word;
            crate::llmodel::set_latest_descr(frame, word);
        }
        let deadframe = unsafe { LibcJitFrameDeadFrame::owning(frame, frame, n) };
        let loops = [exited, armed].map(|clt| Arc::downgrade(&clt));
        drop(store);
        assert!(loops.iter().all(|clt| clt.upgrade().is_some()));
        drop(deadframe);
        assert!(loops.iter().all(|clt| clt.upgrade().is_none()));
    }

    /// `jitframe_trace` keeps `jf_descr` and `jf_force_descr`, and either
    /// one's `rd_loop_token` keeps the loop whose GC map the frame names.
    #[test]
    fn owning_deadframe_keeps_the_loop_after_its_token_is_gone() {
        assert!(deadframe_keeps_the_loop(false), "guard exit");
        assert!(deadframe_keeps_the_loop(true), "FINISH of an armed frame");
    }
}
