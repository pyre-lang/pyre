//! `pypy/interpreter/nestedscope.py` — Python `cell` type for closures.
//!
//! A cell holds a reference to a single value. Closures use cells to
//! share mutable bindings between an outer function and its nested
//! inner functions.

use crate::lltype::{GcType, TypeIdCell};
use crate::pyobject::*;
use crate::quasiimmut::{NULL_MUTATE_LOCK, NULL_MUTATE_WORD, QuasiImmut, QuasiImmutLock};
use pyre_macros::pyre_class;
use std::sync::Arc;

/// nestedscope.py `class CellFamily` — one per cellvar name of a code
/// object (`pycode.py` `PyCode._initialize`). Ordinary GC instance
/// (`lltype.malloc` / `gct_fv_gc_malloc`), headerless like a mapdict node.
///
/// Every cell a frame creates for that cellvar shares this object, so
/// `ever_mutated` accumulates across frame instantiations: a binding that is
/// only ever filled once leaves it false, and that is what lets a cell the
/// trace has as a constant fold its contents.
///
/// `repr(C)` pins field offsets to declaration order so the JIT descr
/// group's `offset_of!` matches the walker arg0 (the family itself).
/// `name: String` stays first. `nestedscope.py CellFamily._immutable_fields_
/// = ['ever_mutated?']`.
#[repr(C)]
#[majit_macros::jit_immutable_fields("ever_mutated?")]
pub struct CellFamily {
    /// nestedscope.py `CellFamily.__init__` `name` — the cellvar this family belongs to.
    pub name: String,
    /// nestedscope.py `CellFamily.__init__` `ever_mutated`, declared quasi-immutable by
    /// nestedscope.py `_immutable_fields_ = ['ever_mutated?']`.  Recorded
    /// on a bound-to-bound transition ([`w_cell_set`]) and by
    /// [`w_cell_delete`]; [`Self::set_ever_mutated`] invalidates watchers
    /// before changing it.
    pub ever_mutated: std::cell::Cell<bool>,
    /// Hidden `mutate_ever_mutated` field (`quasiimmut.py get_mutate_field_name`
    /// of pyre `ever_mutated`; `nestedscope.py CellFamily._immutable_fields_ =
    /// ['ever_mutated?']`). The owner is a GC [`CellFamily`]. An `AtomicPtr`
    /// plus a lock, no GC pointers, reclaimed by [`cell_family_destructor`].
    ///
    /// `quasiimmut.py get_current_qmut_instance` / `QuasiImmutDescr.__init__`
    /// (`pyjitpl.py opimpl_record_quasiimmut_field`) read `box.getref_base()`
    /// and add this field's offset. A family interned with `const_ref` lives
    /// in the trace's const-ptr table (`rewrite.py remove_constptrs_in` /
    /// `gcreftracer.py`); a moving collection rewrites that slot, so the
    /// mutate offset still names the forwarded object. [`Self::set_ever_mutated`]
    /// still sweeps via `quasiimmut.py` `do_invalidate` before the write.
    pub mutate_ever_mutated: std::sync::atomic::AtomicPtr<QuasiImmut>,
    pub mutate_ever_mutated_lock: std::sync::atomic::AtomicPtr<QuasiImmutLock>,
}

crate::quasi_immut_words!(CellFamily, mutate_ever_mutated, mutate_ever_mutated_lock);

impl Drop for CellFamily {
    fn drop(&mut self) {
        // SAFETY: `&mut self` is exclusive and drop glue runs once.
        unsafe {
            self.mutate_ever_mutated().reclaim();
        }
    }
}

/// GC tid for [`CellFamily`], assigned at `register_type`.
pub static CELL_FAMILY_GC_TYPE_ID: TypeIdCell = TypeIdCell::auto();

impl GcType for CellFamily {
    fn type_id() -> u32 {
        CELL_FAMILY_GC_TYPE_ID.get()
    }
    const SIZE: usize = std::mem::size_of::<Self>();
}

/// Sweep destructor for [`CellFamily`]: drop `name` and reclaim the
/// `ever_mutated?` qmut words. The GC owns the object itself.
///
/// # Safety
/// `obj_addr` must point at a swept [`CellFamily`].
pub unsafe fn cell_family_destructor(obj_addr: usize) {
    let f = obj_addr as *mut CellFamily;
    unsafe { std::ptr::drop_in_place(f) };
}

/// nestedscope.py `CellFamily(name)` — `lltype.malloc` of a GC instance
/// (`gct_fv_gc_malloc`). Upstream `malloc_fixedsize` collects when the
/// nursery is full (`incminimark.py IncrementalMiniMarkGC.malloc_fixedsize`
/// `collect_and_reserve`). Callers keep every live GC pointer on the
/// shadow stack across this call and re-read it afterwards
/// (`gctransform/framework.py` `gct_fv_gc_malloc`). The object is moving:
/// a trace that bakes it as a `ConstPtr` is rewritten to `LoadFromGcTable`
/// (`rewrite.py remove_constptrs_in`) and `gcreftracer.py` updates the slot
/// when it moves.
pub fn new_cell_family(name: String) -> *const CellFamily {
    let value = CellFamily::new(name);
    debug_assert_eq!(
        std::mem::size_of::<CellFamily>(),
        CellFamily::SIZE,
        "GcType::SIZE drift from std::mem::size_of"
    );
    let type_id = match CellFamily::type_id() {
        TypeIdCell::UNASSIGNED => 0,
        id => id,
    };
    // Headerless payload: no GC child to preserve. Live pointers in the caller
    // sit on the shadow stack (`w_code_new_owned` pins the wrapper and families
    // table).
    let raw = crate::gc_hook::GcAllocOutcome::from_hook(crate::gc_hook::try_gc_alloc_collecting(
        type_id,
        CellFamily::SIZE,
    ))
    .allocated_or_raise()
    .unwrap_or(std::ptr::null_mut());
    if raw.is_null() {
        if crate::gc_hook::gc_alloc_failed_pending() {
            return std::ptr::null();
        }
        return crate::lltype::malloc_typed(value) as *const CellFamily;
    }
    unsafe {
        std::ptr::write(raw as *mut CellFamily, value);
        crate::gc_hook::try_gc_write_barrier_managed(raw);
    }
    raw as *const CellFamily
}

impl CellFamily {
    #[inline]
    pub fn mutate_ever_mutated(&self) -> crate::quasiimmut::QuasiImmutField<'_> {
        crate::quasiimmut::QuasiImmutField::new(
            &self.mutate_ever_mutated,
            &self.mutate_ever_mutated_lock,
        )
    }

    /// nestedscope.py `CellFamily.__init__`.
    pub fn new(name: String) -> Self {
        Self {
            name,
            ever_mutated: std::cell::Cell::new(false),
            mutate_ever_mutated: NULL_MUTATE_WORD,
            mutate_ever_mutated_lock: NULL_MUTATE_LOCK,
        }
    }

    /// `rclass.py InstanceRepr.hook_setfield` `jit_force_quasi_immutable(vinst, 'mutate_' + name)`, spelled
    /// the way `warmspot.py rewrite_force_quasi_immutable` leaves it for the native build:
    /// `make_invalidation_function` — `if getattr(p, mutatefieldname): _invalidate_now(p)`. The translator
    /// keys on the `#[jit_llop]` marker to rewrite this call into the llop
    /// (`jtransform.py rewrite_op_jit_force_quasi_immutable`), so a trace never looks inside it.
    #[majit_macros::jit_llop("jit_force_quasi_immutable")]
    #[inline(never)]
    pub fn jit_force_quasi_immutable(&self, mutatefieldname: &'static str) {
        match mutatefieldname {
            "mutate_ever_mutated" => {
                if !self.mutate_ever_mutated().is_installed() {
                    return;
                }
                unsafe { crate::quasiimmut::sweep_quasi_immut_field(&self.mutate_ever_mutated) };
            }
            _ => panic!("unknown mutate field name {mutatefieldname:?}"),
        }
    }

    /// Change `CellFamily.__init__`'s `ever_mutated` (`nestedscope.py`) using
    /// the ordering, fast path, and repeated-value guard
    /// `PlainAttribute::set_ever_mutated` documents.
    pub fn set_ever_mutated(&self, v: bool) {
        if self.ever_mutated.get() == v {
            return;
        }
        self.jit_force_quasi_immutable("mutate_ever_mutated");
        self.ever_mutated.set(v);
    }

    pub fn current_ever_mutated_qmut(&self) -> Arc<crate::quasiimmut::QuasiImmut> {
        self.mutate_ever_mutated().get_current_qmut_instance()
    }

    pub fn ever_mutated_qmut_installed(&self) -> bool {
        self.mutate_ever_mutated().is_installed()
    }

    pub fn force_ever_mutated_qmut(&self) {
        self.mutate_ever_mutated().invalidate();
    }
}

/// nestedscope.py `DUMMY_FAMILY` — the family a cell built by hand
/// carries (`descr_new_cell`, and any cell whose code object has no family
/// table).  Its `ever_mutated` starts true, so such a cell never folds.
///
/// One prebuilt immortal GC object (`malloc_typed_immortal`, the same birth
/// as `space.w_None`). `std::cell::Cell<bool>` makes the payload non-`Sync`,
/// so the `OnceLock` stores the payload address as `usize`. The object is
/// born old with `GCFLAG_NO_HEAP_PTRS` (no GC pointers) and never moves.
///
/// This one family is shared by every cell that has no table of its own, so it
/// must stay WRITE-FREE, and the `usize` the `OnceLock` stores hides its
/// interior mutability from the compiler — nothing here is checked for you.
/// The invariant holds today by arithmetic rather than by construction: cells
/// carrying this family do reach [`CellFamily::set_ever_mutated`] (the rebind
/// and delete paths below both call it), but every caller passes `true` and
/// this family is born `true`, so each such call takes that method's
/// unchanged-value early return and never reaches the `Cell` write or the
/// watcher sweep.  A caller that passed `false` would write through a shared
/// address and sweep the quasi-immut watchers of every unrelated cell that
/// landed on the dummy — a process-wide effect rather than a data race, since
/// the GIL (`majit-gc` `rgil`) already serialises mutators.
// `nestedscope.py DUMMY_FAMILY` is a prebuilt module global; the lazy init here
// is how pyre builds it, and elidable lets the trace fold the read to a constant.
#[majit_macros::elidable_cannot_raise]
pub fn dummy_family() -> *const CellFamily {
    static DUMMY_FAMILY: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *DUMMY_FAMILY.get_or_init(|| {
        let family = CellFamily::new("<dummy>".to_string());
        family.ever_mutated.set(true);
        crate::lltype::malloc_typed_immortal(family) as usize
    }) as *const CellFamily
}

/// Address of the initialized [`dummy_family`] payload
/// (`nestedscope.py` `DUMMY_FAMILY`). The refs row is this object,
/// not the `OnceLock` container (`cache.py` `Cache.getorbuild` /
/// `bookkeeper.py` `Bookkeeper.immutablevalue`). The immortal never
/// moves; relocation is the existing `StaticAddr` pairing.
pub fn dummy_family_payload_addr() -> i64 {
    dummy_family() as i64
}

/// Python cell object.
///
/// Layout: `[ob_type: *const PyType | contents: PyObjectRef | family]`
/// `contents` is `PY_NULL` when the cell is empty.
#[pyre_class("cell", type_id = 15, static_name = "CELL")]
#[majit_macros::jit_immutable_fields("family")]
pub struct Cell {
    pub contents: PyObjectRef,
    /// nestedscope.py `Cell` `_immutable_fields_ = ['family']` — the
    /// GC [`CellFamily`] shared with every other cell of the same cellvar.
    /// Never null. Stored as [`PyObjectRef`] so the `#[pyre_class]` pointer
    /// offsets include it; the pointee is a headerless GC payload, not a
    /// Python object. A closure keeps its cells alive, and each cell traces
    /// this edge, so the family survives after the enclosing code object
    /// is collected (`pycode.py` `PyCode._initialize` / `Cell.__init__`).
    pub family: PyObjectRef,
}

/// Allocate a new cell wrapping `value` (`nestedscope.py` `Cell.__init__`).
/// Pass `PY_NULL` for an empty cell, and [`dummy_family`] when no code object
/// owns the binding.
pub fn w_cell_new(value: PyObjectRef, family: *const CellFamily) -> PyObjectRef {
    // `gct_fv_gc_malloc` bracket pattern (`framework.py`): `value` and
    // `family` are live GC pointers pinned across `get_instantiate` and read
    // back before the managed allocation. `malloc_typed_managed` uses the
    // non-collecting nursery bump (`try_gc_alloc`) so `fuse_boxing_alloc`
    // (`model.rs`) lowers this constructor to `NewWithVtable` (stamping
    // `ob_type = &CELL_TYPE` after `jtransform.rs rewrite_op_setfield` drops
    // the explicit typeptr store).
    let _roots = crate::gc_roots::push_roots();
    let save_point = crate::gc_roots::pin_roots(&[value, family as PyObjectRef]);
    let w_class = get_instantiate(&CELL_TYPE);
    let value = crate::gc_roots::shadow_stack_get(save_point);
    let family = crate::gc_roots::shadow_stack_get(save_point + 1);
    crate::lltype::malloc_typed_managed(Cell {
        ob: PyObject {
            ob_type: &CELL_TYPE as *const PyType,
            w_class,
        },
        contents: value,
        family,
    }) as PyObjectRef
}

/// Check if an object is a cell.
///
/// # Safety
/// `obj` must be a valid, non-null pointer to a `PyObject`.
#[inline]
pub unsafe fn is_cell(obj: PyObjectRef) -> bool {
    unsafe { py_type_check(obj, &CELL_TYPE) }
}

/// `nestedscope.py Cell._elidable_get` — `@jit.elidable` plain read of
/// `w_value`.
///
/// # Safety
/// `obj` must point to a valid `Cell`.
#[inline]
#[majit_macros::elidable]
pub unsafe fn w_cell_elidable_get(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const Cell)).contents }
}

/// `nestedscope.py Cell.get`:
///
/// ```python
/// def get(self):
///     if jit.isconstant(self):
///         if not self.family.ever_mutated:
///             w_res = self._elidable_get()
///             if w_res is not None:
///                 return w_res
///     if self.w_value is None:
///         raise ValueError("get() from an empty cell")
///     return self.w_value
/// ```
///
/// The empty-cell `ValueError` stays with `LOAD_DEREF`; this returns
/// `PY_NULL` for an empty cell the way the previous body did. A null
/// family is treated as mutated.
///
/// # Safety
/// `obj` must point to a valid `Cell`.
#[inline]
pub unsafe fn w_cell_get(obj: PyObjectRef) -> PyObjectRef {
    if majit_rlib::jit::isconstant(&obj) {
        let family = unsafe { w_cell_family(obj) };
        if !family.is_null() && !unsafe { (*family).ever_mutated.get() } {
            let w_res = unsafe { w_cell_elidable_get(obj) };
            if !w_res.is_null() {
                return w_res;
            }
        }
    }
    unsafe { (*(obj as *const Cell)).contents }
}

/// The [`CellFamily`] shared by every cell of this cell's cellvar.
///
/// # Safety
/// `obj` must point to a valid `Cell`.
#[inline]
pub unsafe fn w_cell_family(obj: PyObjectRef) -> *const CellFamily {
    unsafe { (*(obj as *const Cell)).family as *const CellFamily }
}

// Cell.set / Cell.delete read `contents`, decide whether the write is a
// bound-to-bound mutation, then write. PyPy runs that under its GIL; the stripe
// covers a mutator that has dropped the GIL. Keyed on the cell's GC identity
// hash, which survives a move.
static CELL_LOCKS: crate::objlock::LockFamily = crate::objlock::LockFamily::new();

/// The guard is the zero word while `gil_disabled` is unpublished.
unsafe fn w_cell_lock(obj: PyObjectRef) -> crate::objlock::ObjectLockGuard {
    let disabled = crate::gil_ready::gil_disabled_word();
    let lock = if disabled != 0 {
        unsafe { w_cell_lock_acquire(obj) }
    } else {
        0
    };
    unsafe { crate::objlock::ObjectLockGuard::from_word(lock) }
}

/// # Safety
/// `obj` must be a live cell. The caller must release the returned handle
/// exactly once on the acquiring thread.
#[majit_macros::dont_look_inside]
unsafe fn w_cell_lock_acquire(obj: PyObjectRef) -> usize {
    CELL_LOCKS.acquire(obj as usize)
}

pub fn cell_locks_after_fork_child() {
    CELL_LOCKS.after_fork_child();
}

/// Set the value stored in a cell (nestedscope.py `Cell.set`).
///
/// Returns the cell. The stripe wait can collect, so a caller that uses the
/// cell again takes the returned pointer and not `obj`.
///
/// # Safety
/// `obj` must point to a valid `Cell`.
#[inline]
pub unsafe fn w_cell_set(obj: PyObjectRef, value: PyObjectRef) -> PyObjectRef {
    if crate::gil_ready::gil_disabled_word() != 0 {
        return unsafe { w_cell_set_locked(obj, value) };
    }
    unsafe { w_cell_set_unlocked(obj, value) };
    obj
}

/// A contended stripe wait may collect and move a nursery cell: pin the cell and `value` before the wait and reload both after it.
///
/// `Cell.set` takes no lock upstream, so a trace keeps the whole locked store
/// in one residual call.
#[majit_macros::dont_look_inside]
unsafe fn w_cell_set_locked(obj: PyObjectRef, value: PyObjectRef) -> PyObjectRef {
    let _roots = crate::gc_roots::push_roots();
    let cell_slot = crate::gc_roots::pin_roots(&[obj, value]);
    let value_slot = cell_slot + 1;
    let _guard = unsafe {
        crate::objlock::ObjectLockGuard::from_word(w_cell_lock_acquire(
            crate::gc_roots::shadow_stack_get(cell_slot),
        ))
    };
    unsafe {
        w_cell_set_unlocked(
            crate::gc_roots::shadow_stack_get(cell_slot),
            crate::gc_roots::shadow_stack_get(value_slot),
        )
    };
    crate::gc_roots::shadow_stack_get(cell_slot)
}

#[inline]
unsafe fn w_cell_set_unlocked(obj: PyObjectRef, value: PyObjectRef) {
    // nestedscope.py `Cell.set`: only a bound-to-bound transition counts as a
    // mutation.  The first binding of a cellvar does not, which is what keeps
    // the ordinary write-once closure variable foldable.
    let cell = obj as *mut Cell;
    let family = unsafe { (*cell).family as *const CellFamily };
    if !family.is_null()
        && !unsafe { (*family).ever_mutated.get() }
        && !unsafe { (*cell).contents }.is_null()
    {
        unsafe { (*family).set_ever_mutated(true) };
    }
    unsafe { (*cell).contents = value }
    // The cell may already be old; storing a possibly-nursery `value` into it needs the
    // incminimark write barrier (incminimark.py write_barrier_from_array) so the next minor
    // collection scans the cell and relocates the young value held only by `contents`.
    // A trace records the store as a `SETFIELD_GC`, and the backend emits that
    // barrier (`rewrite.py handle_write_barrier_setfield`); a call here would
    // also force a virtual cell.
    if !majit_rlib::jit::we_are_jitted() {
        crate::gc_hook::try_gc_write_barrier(obj as crate::gc_hook::GCREF);
    }
}

/// Clear a cell (nestedscope.py `Cell.delete`).  Records the mutation
/// whatever the cell held, then clears it; returns false instead of raising
/// upstream's `ValueError` when the cell was already empty.
///
/// # Safety
/// `obj` must point to a valid `Cell`.
#[inline]
pub unsafe fn w_cell_delete(obj: PyObjectRef) -> bool {
    // The cell is pinned before the lock because a contended wait can move a nursery cell.
    let _roots = crate::gc_roots::push_roots();
    let cell_slot = crate::gc_roots::shadow_stack_len();
    let _ = crate::gc_roots::pin_root(obj);
    let _guard = unsafe { w_cell_lock(crate::gc_roots::shadow_stack_get(cell_slot)) };
    let obj = crate::gc_roots::shadow_stack_get(cell_slot);
    let cell = obj as *mut Cell;
    let family = unsafe { (*cell).family as *const CellFamily };
    if !family.is_null() {
        unsafe { (*family).set_ever_mutated(true) };
    }
    if unsafe { (*cell).contents }.is_null() {
        return false;
    }
    unsafe { (*cell).contents = PY_NULL }
    crate::gc_hook::try_gc_write_barrier(obj as crate::gc_hook::GCREF);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A family that lives as long as the test, standing in for the one a code
    /// object owns. Allocated the GC way (`new_cell_family`).
    fn leak_family() -> *const CellFamily {
        // Serialized with the tests that install a process-global
        // `set_active_exception_occurred` hook under `hook_test_guard`;
        // `new_cell_family` reads it through `gc_alloc_failed_pending`.
        let _hook_lock = crate::gc_hook::hook_test_guard();
        new_cell_family("x".to_string())
    }

    #[test]
    fn test_cell_create_and_set() {
        let cases = [("empty", PY_NULL), ("with_value", 0xDEAD as PyObjectRef)];
        for (name, value) in cases {
            let cell = w_cell_new(value, leak_family());
            unsafe {
                assert!(is_cell(cell), "case {name}");
                assert_eq!(w_cell_get(cell), value, "case {name}");
            }
        }
        let cell = w_cell_new(PY_NULL, leak_family());
        let value = 0xBEEF as PyObjectRef;
        unsafe {
            w_cell_set(cell, value);
            assert_eq!(w_cell_get(cell), value);
        }
    }

    /// nestedscope.py — the first binding of an empty cell is not a
    /// mutation; a second write to a bound cell is.
    #[test]
    fn first_binding_is_not_a_mutation() {
        let family = leak_family();
        let cell = w_cell_new(PY_NULL, family);
        unsafe {
            w_cell_set(cell, 0xBEEF as PyObjectRef);
            assert!(!(*family).ever_mutated.get());
            w_cell_set(cell, 0xCAFE as PyObjectRef);
            assert!((*family).ever_mutated.get());
        }
    }

    /// The family is shared, so one cell's rebinding closes folding for every
    /// other cell of the same cellvar — the accumulation across frame
    /// instantiations `pycode.py` `PyCode._initialize` exists for.
    #[test]
    fn mutation_is_recorded_on_the_shared_family() {
        let family = leak_family();
        let first = w_cell_new(PY_NULL, family);
        let second = w_cell_new(PY_NULL, family);
        unsafe {
            w_cell_set(first, 0xBEEF as PyObjectRef);
            w_cell_set(first, 0xCAFE as PyObjectRef);
            assert!((*w_cell_family(second)).ever_mutated.get());
        }
    }

    /// nestedscope.py — `delete` records the mutation whatever the cell
    /// held, unlike `set`, and reports the already-empty case instead of
    /// raising.
    #[test]
    fn delete_always_records_the_mutation() {
        let family = leak_family();
        let cell = w_cell_new(PY_NULL, family);
        unsafe {
            assert!(!w_cell_delete(cell));
            assert!((*family).ever_mutated.get());

            let bound = leak_family();
            let cell = w_cell_new(0xBEEF as PyObjectRef, bound);
            assert!(w_cell_delete(cell));
            assert!(w_cell_get(cell).is_null());
            assert!((*bound).ever_mutated.get());
        }
    }

    /// nestedscope.py `DUMMY_FAMILY` — a hand-built cell can never fold.
    #[test]
    fn dummy_family_starts_mutated() {
        unsafe {
            assert!((*dummy_family()).ever_mutated.get());
        }
        assert_eq!(dummy_family(), dummy_family());
        assert_eq!(dummy_family_payload_addr(), dummy_family() as i64);
    }

    /// `nestedscope.py Cell.get` falls through to `w_value` when the family
    /// is already mutated; `_elidable_get` is the same field.
    #[test]
    fn get_matches_elidable_get_on_a_dummy_family_cell() {
        let cell = w_cell_new(0xBEEF as PyObjectRef, dummy_family());
        unsafe {
            assert_eq!(w_cell_get(cell), w_cell_elidable_get(cell));
            assert_eq!(w_cell_get(cell), 0xBEEF as PyObjectRef);
        }
    }

    /// Two threads that both see an empty cell must still record the second
    /// binding as a mutation. Pass raw pointers as `usize` so the family
    /// (`Cell` is not `Sync`) can stay on this thread.
    #[test]
    fn cell_rebinding_race_records_the_mutation() {
        // The stripe is skipped while `gil_disabled` is 0; test threads do not hold the GIL.
        crate::gil_ready::publish_gil_disabled_for_test();
        let value = 0xBEEF as PyObjectRef;
        let value_addr = value as usize;
        for i in 0..2000 {
            let family = leak_family();
            let cell = w_cell_new(PY_NULL, family);
            let cell_addr = cell as usize;
            let barrier = std::sync::Barrier::new(2);
            let go = std::sync::atomic::AtomicBool::new(false);
            let ready = std::sync::atomic::AtomicUsize::new(0);
            std::thread::scope(|scope| {
                for _ in 0..2 {
                    scope.spawn(|| {
                        barrier.wait();
                        ready.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        while !go.load(std::sync::atomic::Ordering::Acquire) {
                            std::hint::spin_loop();
                        }
                        unsafe {
                            w_cell_set(cell_addr as PyObjectRef, value_addr as PyObjectRef);
                        }
                    });
                }
                while ready.load(std::sync::atomic::Ordering::Relaxed) < 2 {
                    std::hint::spin_loop();
                }
                go.store(true, std::sync::atomic::Ordering::Release);
            });
            unsafe {
                assert!(
                    (*family).ever_mutated.get(),
                    "iteration {i} did not record the rebinding"
                );
            }
        }
    }

    /// Guard against drift between the constant colocated with
    /// `Cell` and the id that `pyre-jit/src/eval.rs` asserts at
    /// JitDriver init. Mirror of the W_INT/W_FLOAT/FUNCTION trip-wire
    /// tests.
    #[test]
    fn w_cell_gc_type_id_matches_descr() {
        assert_eq!(W_CELL_GC_TYPE_ID, 15);
        assert_eq!(
            <Cell as crate::lltype::GcType>::type_id(),
            W_CELL_GC_TYPE_ID
        );
        assert_eq!(<Cell as crate::lltype::GcType>::SIZE, W_CELL_OBJECT_SIZE);
        assert!(W_CELL_GC_PTR_OFFSETS.contains(&std::mem::offset_of!(Cell, contents)));
        assert!(W_CELL_GC_PTR_OFFSETS.contains(&std::mem::offset_of!(Cell, family)));
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_object__nestedscope.rs"
    ));
}
