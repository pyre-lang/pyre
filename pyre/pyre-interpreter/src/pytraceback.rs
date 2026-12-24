//! `pypy/interpreter/pytraceback.py PyTraceback` line-by-line port.
//!
//! ```python
//! class PyTraceback(baseobjspace.W_Root):
//!     def __init__(self, space, frame, lasti, next, lineno=LINENO_NOT_COMPUTED):
//!         self.space = space
//!         self.frame = frame
//!         self.lasti = lasti
//!         self.next = next
//!         self.lineno = lineno
//! ```
//!
//! Upstream `frame` is an ordinary traced field of an ordinary movable
//! instance: `pytraceback.py self.frame = frame` on a
//! `baseobjspace.W_Root`, pointing at `pyframe.py class
//! PyFrame(W_Root)`, which declares no `_alloc_flavor_` and is never
//! pinned — `rpython/rlib/rgc.py` documents `pin` as a
//! short-lived-buffer facility that does not extend lifetime, and
//! nothing under `pypy/interpreter/` calls it.  A minor collection
//! copies the frame (`rpython/memory/gc/incminimark.py`) and
//! rewrites every referring slot in place (`:2252`), because roots
//! reach the collector as slot addresses
//! (`rpython/memory/gctransform/shadowstack.py`) and compiled
//! code re-reads the frame after each collecting call
//! (`rpython/jit/backend/x86/assembler.py`).
//!
//! Pyre's `PyFrame` does carry the `PyObject` prefix (its `ob_header`
//! field), so `tb_frame` returns a Python-visible object.  What
//! diverges is the slot type: this struct holds a raw `*mut PyFrame`
//! rather than a `PyObjectRef`, and the edge reaches the collector
//! only through the hand-written `pytraceback_object_custom_trace`
//! hook, which forwards it as a mutable slot unconditionally, matching
//! `pytraceback.py PyTraceback.__init__`.
//!
//! The frame moves, matching `pyframe.py class PyFrame(W_Root)`.  An
//! executing frame is reached through a live Rust `&mut PyFrame` that
//! spans every allocation the running opcode performs; the opcode path
//! reads it back through `crate::eval::FrameAnchor` (`shadowstack.py`
//! `push_roots` / `pop_roots`).
//!
//! `w_pytraceback_new` asserts that a non-null frame is GC-owned
//! whenever a collector is installed (`gc_owns_object_hook_installed`).
//! `record_application_traceback` always prepends a node
//! (`pytraceback.py record_application_traceback`); a `FrameBox::new_boxed`
//! frame exists only in processes that never install a collector, where
//! no collector can trace the node.
//!
//! A compiled trace's own inlined-callee frame is a nursery allocation
//! too, and making every frame old-gen times `fib_recursive` out of its
//! gate, so the crossing is guarded at the seams instead (see
//! `gate-triage.md`).  `record_application_traceback` is one of those
//! seams.

use pyre_object::pyobject::*;

/// `pytraceback.py` `LINENO_NOT_COMPUTED = -sys.maxint-1` —
/// sentinel meaning "please take the lineno from the frame and
/// `lasti`".
///
/// The value is `-1`, not upstream's `-sys.maxint-1`, because the sentinel is
/// app-level visible through the fourth constructor argument and `-1` is the
/// one 3.14 measures it against: `tb_lineno_get` resolves on
/// `if (lineno == -1)`, and `_PyTraceBack_FromFrame` records a node with
/// `tb_create_raw(..., -1)`.
///
/// Upstream's comment explains its own choice — negative line numbers are
/// settable there, so it took the most negative value to keep a written line
/// number from colliding with the sentinel.  3.14 answered the same worry by
/// making `tb_lineno` read-only, and `init_pytraceback_type` follows it, so a
/// line number can only arrive through the constructor and the collision
/// upstream guarded against has no path here either.
pub const LINENO_NOT_COMPUTED: i64 = -1;

pub static PYTRACEBACK_TYPE: PyType = new_pytype("traceback");

/// Layout: `[ob_header | frame: *mut PyFrame | lasti: i64 | w_next:
/// PyObjectRef | lineno: i64]`.
///
/// Every reference slot is traced, but by the hand-written
/// `pytraceback_object_custom_trace` rather than by an offsets table:
/// `TypeInfo::object_subclass_with_custom_trace` leaves
/// `gc_ptr_offsets` empty for every type that supplies a hook.
#[repr(C)]
pub struct PyTraceback {
    pub ob_header: PyObject,
    /// `pytraceback.py self.frame = frame` — a raw `*mut PyFrame`
    /// rather than a `PyObjectRef`, so it takes part in collection
    /// only through `pytraceback_object_custom_trace`.  That hook
    /// forwards the slot unconditionally, matching
    /// `PyTraceback.__init__`.  `w_pytraceback_new` asserts a non-null
    /// frame is GC-owned whenever a collector is installed.
    pub frame: *mut crate::pyframe::PyFrame,
    /// `pytraceback.py self.lasti = lasti` — where in the bytecode the
    /// exception was raised, in the units `tb_lasti` is defined in: bytes,
    /// two per instruction.  `descr_get_tb_lasti` hands this straight out
    /// (`pytraceback.py:45-46`), and it has to be the byte form for
    /// `traceback._get_code_position`, which recovers the instruction with
    /// `tb_lasti // 2`.  Pyre's own producers count instructions, so
    /// `record_application_traceback` converts; its two readers convert back.
    pub lasti: i64,
    /// `pytraceback.py self.next = next` — head pointer to the
    /// preceding traceback in the chain (caller-side); `PY_NULL`
    /// terminates the chain.
    pub w_next: PyObjectRef,
    /// `pytraceback.py self.lineno = lineno` — either a real
    /// source line number or `LINENO_NOT_COMPUTED`, in which case
    /// `w_pytraceback_get_lineno` resolves it from `self.frame.pycode`
    /// and `lasti`.
    pub lineno: i64,
}

pub const PYTRACEBACK_FRAME_OFFSET: usize = std::mem::offset_of!(PyTraceback, frame);
pub const PYTRACEBACK_LASTI_OFFSET: usize = std::mem::offset_of!(PyTraceback, lasti);
pub const PYTRACEBACK_W_NEXT_OFFSET: usize = std::mem::offset_of!(PyTraceback, w_next);
pub const PYTRACEBACK_LINENO_OFFSET: usize = std::mem::offset_of!(PyTraceback, lineno);

/// GC type id assigned to `PyTraceback`.  Pre-registered in
/// `pyre-jit/src/eval.rs` immediately after `PyCode`
/// (`W_CODE_GC_TYPE_ID = 43`), so it takes the next slot (44); the
/// registration site pins this with a `debug_assert_eq!`.
pub const PYTRACEBACK_GC_TYPE_ID: u32 = 44;
/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for `PyTraceback`.
pub static PYTRACEBACK_GC_TYPE_ID_CELL: pyre_object::lltype::TypeIdCell =
    pyre_object::lltype::TypeIdCell::with(PYTRACEBACK_GC_TYPE_ID);

pub const PYTRACEBACK_OBJECT_SIZE: usize = std::mem::size_of::<PyTraceback>();

impl pyre_object::lltype::GcType for PyTraceback {
    fn type_id() -> u32 {
        PYTRACEBACK_GC_TYPE_ID
    }
    const SIZE: usize = PYTRACEBACK_OBJECT_SIZE;
}

/// Allocate a fresh traceback.  Mirrors
/// `pytraceback.py PyTraceback.__init__`.
pub fn w_pytraceback_new(
    frame: *mut crate::pyframe::PyFrame,
    lasti: i64,
    w_next: PyObjectRef,
    lineno: i64,
) -> PyObjectRef {
    if majit_metainterp::jit::we_are_jitted() {
        // `PyTraceback.__init__`: the instance allocation and four field
        // stores. A trace's `new_with_vtable` is the nursery malloc
        // (`rewrite.py handle_malloc_operation`), so the collecting bracket
        // below belongs to the host arm only.
        return pyre_object::lltype::malloc_typed_managed(PyTraceback {
            ob_header: PyObject {
                ob_type: &PYTRACEBACK_TYPE as *const PyType,
                w_class: get_instantiate(&PYTRACEBACK_TYPE),
            },
            frame,
            lasti,
            w_next,
            lineno,
        }) as PyObjectRef;
    }
    // `pytraceback.py PyTraceback.__init__` stores `self.frame = frame` as
    // an ordinary traced field.  A non-null frame is GC-owned whenever a
    // collector is installed (`gc_owns_object_hook_installed`); the
    // pre-hook `FrameBox::new_boxed` fallback exists only in processes
    // that never install a collector.
    assert!(
        frame.is_null()
            || !majit_gc::gc_owns_object_hook_installed()
            || pyre_object::gc_hook::try_gc_owns_object(frame as pyre_object::gc_hook::GCREF),
        "pytraceback.py PyTraceback.__init__: frame must be GC-owned whenever a collector is installed"
    );
    // `frame` is pinned alongside `w_next`, because the allocation below
    // can safepoint and a raw `*mut PyFrame` held only in this function's
    // locals is reachable from no root walker.  Frames are nursery objects
    // (`FrameBox::new`, and a compiled trace's inlined callee), so a minor
    // triggered here would recycle an unrooted copy.  Upstream relocates
    // that frame and rewrites the slot (`incminimark.py minor_collection`).
    let roots = pyre_object::gc_roots::push_roots();
    let inputs = pyre_object::gc_roots::pin_roots(&[w_next, frame as PyObjectRef]);

    // Nursery, same as `space.allocate_instance(PyTraceback)` /
    // `malloc_fixedsize` → `collect_and_reserve`.  The host-side constructor
    // used to take the no-collect hook and spill old when the nursery was
    // full.  `w_next` and `frame` stay on the shadow stack this bracket
    // already published and are re-read below.  Before the GC hook is wired
    // (bootstrap, tests) the collecting hook returns `None`; fall back to the
    // leaked `malloc_typed` block.
    let raw = pyre_object::gc_hook::GcAllocOutcome::from_hook(
        pyre_object::gc_hook::try_gc_alloc_collecting(
            PYTRACEBACK_GC_TYPE_ID,
            PYTRACEBACK_OBJECT_SIZE,
        ),
    )
    .allocated_or_raise()
    .unwrap_or(std::ptr::null_mut());
    let tb_slot = if raw.is_null() {
        None
    } else {
        // The nursery is not zero-filled. Clear before publication so a
        // collection during pin_root sees only null GC fields
        // (`framework.py` `gct_zero_gc_pointers_inside`).
        unsafe {
            std::ptr::write_bytes(raw as *mut u8, 0, PYTRACEBACK_OBJECT_SIZE);
        }
        // Root the fresh block before `get_instantiate` below can allocate.
        let slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(raw as PyObjectRef);
        Some(slot)
    };

    // Every input is read back through the bracket's own cell rather than
    // reused from the argument: the allocation above may have moved any of
    // them.  Before the GC hook is wired nothing moves and each read answers
    // the address it was given.
    let frame = roots.get(inputs + 1) as *mut crate::pyframe::PyFrame;
    // `pytraceback.py PyTraceback.__init__` stores `self.frame = frame`.
    // `record_application_traceback` does not call `mark_as_escaped`;
    // `error.py OperationError.get_traceback` and
    // `interp_exceptions.py descr_gettraceback` do. With a collector the
    // node's frame edge keeps the frame. Without one, `FrameBox::drop`
    // would free a `new_boxed` frame the node still names, so `escaped`
    // (`pyframe.py mark_as_escaped`) is the existing flag that means a
    // Python-visible object references it.
    if !frame.is_null() && !majit_gc::gc_owns_object_hook_installed() {
        unsafe {
            (*frame).mark_as_escaped();
        }
    }
    let value = PyTraceback {
        ob_header: PyObject {
            ob_type: &PYTRACEBACK_TYPE as *const PyType,
            w_class: get_instantiate(&PYTRACEBACK_TYPE),
        },
        frame,
        lasti,
        w_next: roots.get(inputs),
        lineno,
    };

    let Some(tb_slot) = tb_slot else {
        if pyre_object::gc_hook::gc_alloc_failed_pending() {
            return pyre_object::PY_NULL;
        }
        return pyre_object::lltype::malloc_typed(value) as PyObjectRef;
    };
    let raw = pyre_object::gc_roots::shadow_stack_get(tb_slot) as *mut PyTraceback;
    unsafe {
        std::ptr::write(raw, value);
    }
    // The barrier is a no-op for a nursery result and remembers an old spill.
    pyre_object::gc_hook::try_gc_write_barrier(raw as pyre_object::gc_hook::GCREF);
    // `try_gc_write_barrier` is a `gc_op`; the slot is the live copy.
    pyre_object::gc_roots::shadow_stack_get(tb_slot)
}

/// # Safety
/// `obj` must be a valid, non-null pointer to a `PyObject`.
#[inline]
pub unsafe fn is_pytraceback(obj: PyObjectRef) -> bool {
    unsafe { py_type_check(obj, &PYTRACEBACK_TYPE) }
}

/// # Safety
/// `obj` must point to a valid `PyTraceback`.
#[inline]
pub unsafe fn w_pytraceback_get_frame(obj: PyObjectRef) -> *mut crate::pyframe::PyFrame {
    unsafe { (*(obj as *const PyTraceback)).frame }
}

/// # Safety
/// `obj` must point to a valid `PyTraceback`.
#[inline]
pub unsafe fn w_pytraceback_get_lasti(obj: PyObjectRef) -> i64 {
    unsafe { (*(obj as *const PyTraceback)).lasti }
}

/// # Safety
/// `obj` must point to a valid `PyTraceback`.
#[inline]
pub unsafe fn w_pytraceback_get_w_next(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const PyTraceback)).w_next }
}

/// `pytraceback.py descr_set_next` — loop-check before writing.
/// Raises `ValueError("traceback loop detected")` when the proposed
/// `w_new_next` chain reaches `obj` itself.
///
/// # Safety
/// `obj` must point to a valid `PyTraceback`.  `w_new_next` is
/// either `PY_NULL` (chain terminator) or a valid `PyTraceback`.
pub unsafe fn w_pytraceback_set_w_next(
    obj: PyObjectRef,
    w_new_next: PyObjectRef,
) -> Result<(), ()> {
    unsafe {
        let mut curr = w_new_next;
        while !curr.is_null() && is_pytraceback(curr) {
            if std::ptr::eq(curr, obj) {
                return Err(());
            }
            curr = w_pytraceback_get_w_next(curr);
        }
        (*(obj as *mut PyTraceback)).w_next = w_new_next;
        // An older `obj` now names a possibly younger `w_new_next`; remember it
        // for the next minor tracer, as the allocation above does for the
        // fields written at birth.
        pyre_object::gc_hook::try_gc_write_barrier(obj as pyre_object::gc_hook::GCREF);
    }
    Ok(())
}

/// # Safety
/// `obj` must point to a valid `PyTraceback`.
#[inline]
pub unsafe fn w_pytraceback_get_lineno_raw(obj: PyObjectRef) -> i64 {
    unsafe { (*(obj as *const PyTraceback)).lineno }
}

/// `pytraceback.py` `self.frame.pycode` — the code object the node's
/// frame carries.  The frame edge is unconditional
/// (`PyTraceback.__init__`), so this is the live wrapper.
///
/// # Safety
/// `obj` must point to a valid `PyTraceback`.
#[inline]
pub unsafe fn w_pytraceback_frame_pycode(obj: PyObjectRef) -> PyObjectRef {
    unsafe {
        let frame = w_pytraceback_get_frame(obj);
        if frame.is_null() {
            pyre_object::PY_NULL
        } else {
            (*frame).pycode as PyObjectRef
        }
    }
}

/// `pytraceback.py PyTraceback.get_lineno` /
/// `descr_get_tb_lineno`:
///
/// ```python
/// def get_lineno(self):
///     if self.lineno == LINENO_NOT_COMPUTED:
///         self.lineno = offset2lineno(self.frame.pycode, self.lasti)
///     return self.lineno
///
/// def descr_get_tb_lineno(self, space):
///     return space.newint(self.get_lineno())
/// ```
///
/// The resolution walks `self.frame.pycode`, matching
/// `pytraceback.py PyTraceback.get_lineno`.  The frame edge is
/// unconditional, so the code object outlives the traceback with the frame.
///
/// `None` is the `Py_RETURN_NONE` arm of `tb_lineno_get`, taken when
/// `PyCode_Addr2Line` reports no line for `tb_lasti` — here also when the node
/// carries no frame, which tests use for an unresolvable node.
///
/// The resolved line is NOT written back to the slot.  Upstream memoizes
/// (`self.lineno = offset2lineno(...)`); `tb_lineno_get` re-reads instead.
///
/// `record_application_traceback` leaves the sentinel, so a recorded node
/// reaches the resolution below on every read; a `tb_lasti` that names no line
/// resolves to `-1` and answers `None`.
///
/// # Safety
/// `tb` must point to a valid `PyTraceback`.
pub unsafe fn w_pytraceback_get_lineno(tb: PyObjectRef) -> Option<i64> {
    unsafe {
        let raw = w_pytraceback_get_lineno_raw(tb);
        if raw != LINENO_NOT_COMPUTED {
            return Some(raw);
        }
        let w_code = w_pytraceback_frame_pycode(tb);
        if w_code.is_null() {
            return None;
        }
        // `if (lineno < 0) { Py_RETURN_NONE; }` — the test `tb_lineno_get`
        // applies to what it just resolved, and only to that: a line stored
        // on the node is returned above whatever its sign.
        let lineno = crate::pycode::w_code_addr2line(w_code, w_pytraceback_get_lasti(tb));
        if lineno < 0 {
            return None;
        }
        Some(lineno as i64)
    }
}

/// `pytraceback.py descr_get_tb_lineno`: box the line `get_lineno` answers.
///
/// Flattened to a `PyObjectRef` so the walker can descend this graph the
/// way PyPy traces the interp2app getter.  `Option` stays on
/// [`w_pytraceback_get_lineno`] for interpreter callers; the leaf inlines
/// the same arms so the jitcode never carries that ABI.
///
/// A stamped slot boxes with `space.newint`.  A sentinel slot calls
/// `offset2lineno` (`w_code_addr2line`) on `self.frame.pycode` and boxes
/// the resolved line, or answers `None` when the offset names no line —
/// `tb_lineno_get`'s `Py_RETURN_NONE` arm, which upstream cannot take
/// because it always `space.newint`s.  No writeback: see
/// [`w_pytraceback_get_lineno`].
///
/// `location.py _offset2lineno` is a loop, so `look_inside_graph` refuses
/// it and stays a residual call.  `w_code_addr2line` is `offset2lineno`,
/// looked inside; its table walk `pycode::_offset2lineno` is the residual.
#[inline(never)]
pub fn descr_get_tb_lineno(tb: PyObjectRef) -> PyObjectRef {
    unsafe {
        let raw = w_pytraceback_get_lineno_raw(tb);
        if raw != LINENO_NOT_COMPUTED {
            return pyre_object::w_int_new(raw);
        }
        let w_code = w_pytraceback_frame_pycode(tb);
        if w_code.is_null() {
            return pyre_object::w_none();
        }
        let lineno = crate::pycode::w_code_addr2line(w_code, w_pytraceback_get_lasti(tb));
        if lineno < 0 {
            return pyre_object::w_none();
        }
        pyre_object::w_int_new(lineno as i64)
    }
}

/// `typedef.py _make_descr_typecheck_wrapper` around [`descr_get_tb_lineno`].
///
/// `GetSetProperty` binds this as its `fget` for `tb_lineno`.  The
/// `args[1]` receiver is the traceback instance, matching the frame
/// getset wrappers.  Seeding it into the builtin-wrapper family puts
/// [`descr_get_tb_lineno`] on a discovered jitcode the walker can
/// descend.
pub fn __majit_wrap_descr_get_tb_lineno(
    args: &[PyObjectRef],
) -> Result<PyObjectRef, crate::PyError> {
    let tb = args.get(1).copied().unwrap_or(pyre_object::PY_NULL);
    if tb.is_null() {
        return Ok(pyre_object::w_none());
    }
    Ok(descr_get_tb_lineno(tb))
}

crate::builtin_wrapper_descriptor!(
    __majit_builtin_wrapper_target_descr_get_tb_lineno,
    __majit_wrap_descr_get_tb_lineno
);

/// The side effect shared by `error.py OperationError.get_traceback`
/// and `interp_exceptions.py descr_gettraceback`: a traceback that
/// becomes reachable by app-level code marks its frame escaped, so
/// `ExecutionContext::leave` forces that frame's vref and the frame stays
/// inspectable after the JIT frame is gone.
///
/// This has no effect once several frames are recorded on the chain — those
/// are already marked by `leave` running with `got_exception` set.  What it
/// covers is the single-frame chain: a `raise` caught in the frame that
/// raised it, where no callee ever left, whose traceback then outlives a
/// normal return.  Without the mark such a frame keeps the vable shadow of
/// `last_instr` the JIT never wrote back, and `f_lineno` reads the `def`
/// line instead of the raising line.
///
/// # Safety
/// `w_traceback` must be `PY_NULL` or point to a valid object.
pub unsafe fn mark_traceback_escaped(w_traceback: PyObjectRef) {
    unsafe {
        if w_traceback.is_null() || !is_pytraceback(w_traceback) {
            return;
        }
        let frame = w_pytraceback_get_frame(w_traceback);
        if !frame.is_null() {
            (*frame).mark_as_escaped();
        }
    }
}

/// `pytraceback.py PyTraceback(space, frame, last_instruction, w_next)`
///
/// One traceback node: snap `last_instruction` to the owning opcode (the
/// `< 0` sentinel stays), convert instruction units to bytes (`* 2`), and
/// leave `lineno` at `LINENO_NOT_COMPUTED`.
///
/// # Safety
/// `frame` must be a valid live `PyFrame`.  `w_next` is `PY_NULL` or a
/// valid object.
pub unsafe fn w_pytraceback_for_frame(
    frame: &mut crate::pyframe::PyFrame,
    last_instruction: i64,
    w_next: PyObjectRef,
) -> PyObjectRef {
    unsafe {
        let roots = pyre_object::gc_roots::push_roots();
        let next_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = roots.pin_root(w_next);
        let frame_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = roots.pin_root(frame as *mut crate::pyframe::PyFrame as PyObjectRef);
        let frame = roots.get(frame_slot) as *mut crate::pyframe::PyFrame;
        // `tb_lasti` names an instruction, and every fixture that pins it
        // pins `f_lasti == tb_lasti`, so the two have to snap the same way:
        // a caller suspended at a `CALL` carries that call's last cache word
        // in `last_instr` (`PyFrame::executing_instr`).  The `-1` of a frame
        // that has dispatched nothing is a sentinel, not an offset, and
        // `PyTraceback.__init__` stores it unchanged.  Non-negative values
        // snap to the owning opcode then convert instruction units to bytes.
        let lasti = if last_instruction < 0 {
            last_instruction
        } else {
            crate::pycode::w_code_owning_instruction(
                (*frame).pycode as PyObjectRef,
                last_instruction,
            ) * 2
        };
        // `PyTraceback(space, frame, last_instruction, w_next)` leaves
        // `lineno` at `LINENO_NOT_COMPUTED`; `get_lineno` resolves it from
        // `self.frame.pycode` and `lasti` on the first read.  A node whose
        // line is never read never walks the line table.
        let frame =
            pyre_object::gc_roots::shadow_stack_get(frame_slot) as *mut crate::pyframe::PyFrame;
        let w_next = pyre_object::gc_roots::shadow_stack_get(next_slot);
        w_pytraceback_new(frame, lasti, w_next, LINENO_NOT_COMPUTED)
    }
}

/// `pytraceback.py record_application_traceback` parity:
///
/// ```python
/// def record_application_traceback(space, operror, frame, last_instruction):
///     if frame.pycode.hidden_applevel:
///         return
///     tb = operror.get_traceback()
///     tb = PyTraceback(space, frame, last_instruction, tb)
///     operror.set_traceback(tb)
/// ```
///
/// The exception-cell word may still be a legacy `W_BaseException` while
/// writers are flipped in stages.  Carrier words read and write
/// `OperationError._application_traceback`; W words retain their old slot.
///
/// `last_instruction` is the byte-offset of the in-flight opcode
/// (`pyframe.py:72 self.last_instr`).  In RPython this is the
/// instruction-unit index; pyre stores `last_instr` in bytes for now,
/// matching `pyframe::PyFrame.last_instr` documentation
/// (`pyframe.rs`).
///
/// `frame` is `&mut PyFrame` so a residual CALL's argboxes carry the
/// GCREF (`heapcache.py _escape_argboxes`).  A `*mut PyFrame` parameter
/// is an Int, and the flags write (`get_traceback` `mark_as_escaped`,
/// `w_pytraceback_new`) would not invalidate that box's heapcache.
///
/// # Safety
/// `w_exc_object` must point to a valid JIT exception-cell word (or `PY_NULL`,
/// in which case the call is a no-op). `frame` must be a valid live `PyFrame`.
pub unsafe fn record_application_traceback(
    w_exc_object: PyObjectRef,
    frame: &mut crate::pyframe::PyFrame,
    last_instruction: i64,
) -> bool {
    if w_exc_object.is_null() {
        return true;
    }
    let roots = pyre_object::gc_roots::push_roots();
    let cell_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(w_exc_object);
    let frame_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(frame as *mut crate::pyframe::PyFrame as PyObjectRef);
    unsafe {
        // `pycode.py self.hidden_applevel` — pyre's
        // `PyCode.hidden_applevel` flag (`pycode.rs`) skips
        // gateway / app_main bridge frames from the traceback.
        let frame = roots.get(frame_slot) as *mut crate::pyframe::PyFrame;
        let pycode_ptr = (*frame).pycode as *const crate::pycode::PyCode;
        if !pycode_ptr.is_null() && (*pycode_ptr).hidden_applevel {
            return true;
        }
        let cell = roots.get(cell_slot);
        // `pytraceback.py record_application_traceback` records on the
        // OperationError. Any other word is a bare exception instance; a
        // reusable low-level one (`exceptiondata.py
        // get_standard_ll_exc_instance`, `compile.py memory_error`) is not an
        // OperationError and keeps no traceback.
        if !crate::error::is_pyerror_object(cell)
            && (!pyre_object::is_exception(cell) || crate::error::is_reusable_ll_exc_instance(cell))
        {
            return true;
        }
        // `PyTraceback.__init__` allocates. `OperationError.set_traceback`
        // writes the operror, a GC object. The instance here is a native
        // copy; pin it (and the frame the node stores) and write the
        // forwarded address.
        // Keep the exception now being propagated GC-reachable: until a frame
        // catches it, it lives only in the in-flight Rust `PyError`, so a
        // safepoint would otherwise miss the nursery exception (and the
        // traceback chain it roots) (`tstate->current_exception` parity).
        // The in-flight cell is a walked root. The pins above cover
        // `w_pytraceback_for_frame`, which collects; the local is not
        // rewritten, so re-read the pin after that constructor — the same
        // address the walker writes back into the in-flight cell.
        // A trace keeps the exception in a live box and the blackhole in a
        // ref register; only a host `PyError` on the native stack needs the
        // side root.
        if !majit_metainterp::jit::we_are_jitted() {
            crate::eval::set_in_flight_exception(cell);
        }
        // `tb = operror.get_traceback()` — the read that grows the chain
        // marks the previous head's frame, matching `get_traceback`.
        let prev_tb = crate::error::exc_cell_application_traceback(roots.get(cell_slot));
        mark_traceback_escaped(prev_tb);
        let frame =
            pyre_object::gc_roots::shadow_stack_get(frame_slot) as *mut crate::pyframe::PyFrame;
        let prev_tb = crate::error::exc_cell_application_traceback(roots.get(cell_slot));
        let new_tb = w_pytraceback_for_frame(&mut *frame, last_instruction, prev_tb);
        // `record_application_traceback`: `PyTraceback.__init__` raises before
        // `operror.set_traceback(tb)`. A failed constructor does not store
        // into the traceback field. Callers fetch that allocation exception
        // (`fetch_traceback_alloc_error`) and replace the exception that was
        // in flight.
        if pyre_object::gc_hook::gc_alloc_failed_pending() && new_tb.is_null() {
            return false;
        }
        let cell = roots.get(cell_slot);
        crate::error::set_exc_cell_application_traceback(cell, new_tb);
        if !majit_metainterp::jit::we_are_jitted() {
            crate::eval::set_in_flight_exception(cell);
        }
    }
    true
}

/// `traceback.c _PyTraceback_Add(funcname, filename, lineno)`: append a
/// frame for `(funcname, filename, lineno)` to `w_exc`'s traceback.  PyPy
/// shapes: `funcobject.py PyCode_NewEmpty`, `frameobject.py frame_realize`,
/// `frameobject.py PyTraceBack_Here`.  A failure leaves `w_exc` unchanged.
pub fn traceback_add(w_exc: PyObjectRef, funcname: &str, filename: &str, lineno: i64) {
    let roots = pyre_object::gc_roots::push_roots();
    let exc_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(w_exc);

    let w_globals = pyre_object::w_dict_new();
    let globals_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(w_globals);

    let w_filename = pyre_object::w_str_new_managed(filename);
    let filename_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(w_filename);
    let w_name = pyre_object::w_str_new_managed(funcname);
    let name_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(w_name);

    let w_code =
        match crate::pycode::code_new_empty(roots.get(filename_slot), roots.get(name_slot), lineno)
        {
            Ok(w_code) => w_code,
            Err(_) => return,
        };
    let code_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(w_code);

    let frame = match crate::pyframe::PyFrame::try_new_for_call_with_closure_and_globals_obj(
        roots.get(code_slot) as *const (),
        roots.get(globals_slot),
        crate::call::take_last_exec_ctx(),
        PY_NULL,
        crate::pyframe::FrameLocalsArrayAllocation::NurseryGc,
    ) {
        Ok(frame) => frame,
        Err(_) => return,
    };
    let mut boxed = match crate::pyframe::FrameBox::new(frame) {
        Ok(boxed) => boxed,
        Err(_) => return,
    };
    match boxed.getorcreatedebug(-1) {
        Ok(debug) => debug.f_lineno = lineno as isize,
        Err(_) => return,
    }
    if !boxed.is_gc_owned() {
        return;
    }
    let frame_ptr = boxed.into_raw();
    let _ = unsafe { record_application_traceback(roots.get(exc_slot), &mut *frame_ptr, 0) };
}

/// `PyTraceback.__init__` raises before `operror.set_traceback`, so a failed
/// node allocation replaces the exception `record_application_traceback` was
/// attaching a frame to. Fetch that value
/// (`ExceptionTransformer.rpyexc_fetch_exception`) and install it as the
/// exception now in flight; the caller then returns it through its existing
/// error channel.
pub fn fetch_traceback_alloc_error() -> crate::PyError {
    let mut err = crate::runtime_ops::fetch_memory_error();
    crate::eval::set_in_flight_exception(err.to_exc_object());
    err
}

#[cfg(test)]
mod tests {
    use super::*;

    fn enter_runtime() {
        crate::module::thread::ensure_runtime_thread();
    }

    #[test]
    fn pytraceback_gc_type_id_matches_descr() {
        assert_eq!(PYTRACEBACK_GC_TYPE_ID, 44);
        assert_eq!(
            <PyTraceback as pyre_object::lltype::GcType>::type_id(),
            PYTRACEBACK_GC_TYPE_ID
        );
        assert_eq!(
            <PyTraceback as pyre_object::lltype::GcType>::SIZE,
            PYTRACEBACK_OBJECT_SIZE
        );
    }

    #[test]
    fn pytraceback_alloc_and_accessors() {
        enter_runtime();
        let tb = w_pytraceback_new(std::ptr::null_mut(), 42, PY_NULL, LINENO_NOT_COMPUTED);
        unsafe {
            assert!(is_pytraceback(tb));
            assert_eq!(w_pytraceback_get_lasti(tb), 42);
            assert!(w_pytraceback_get_w_next(tb).is_null());
            assert_eq!(w_pytraceback_get_lineno_raw(tb), LINENO_NOT_COMPUTED);
            assert!(w_pytraceback_get_frame(tb).is_null());
            assert!(w_pytraceback_frame_pycode(tb).is_null());
        }
    }

    /// The sentinel is the value the fourth constructor argument is measured
    /// against, so it has to be the one `tb_lineno_get` tests for.
    #[test]
    fn the_sentinel_is_the_one_the_constructor_can_hand_in() {
        assert_eq!(LINENO_NOT_COMPUTED, -1);
    }

    /// A node carrying no code object cannot resolve, which is the
    /// `Py_RETURN_NONE` arm; a stamped line is handed back as it is, including
    /// the negative values the constructor accepts.
    #[test]
    fn an_unresolvable_node_answers_none_and_a_stamped_line_answers_itself() {
        enter_runtime();
        unsafe {
            let unresolvable =
                w_pytraceback_new(std::ptr::null_mut(), 42, PY_NULL, LINENO_NOT_COMPUTED);
            assert_eq!(w_pytraceback_get_lineno(unresolvable), None);

            let stamped = w_pytraceback_new(std::ptr::null_mut(), 42, PY_NULL, 7);
            assert_eq!(w_pytraceback_get_lineno(stamped), Some(7));

            // `-2` is not the sentinel, so it reads back rather than resolving.
            let negative = w_pytraceback_new(std::ptr::null_mut(), 42, PY_NULL, -2);
            assert_eq!(w_pytraceback_get_lineno(negative), Some(-2));

            let zero = w_pytraceback_new(std::ptr::null_mut(), 42, PY_NULL, 0);
            assert_eq!(w_pytraceback_get_lineno(zero), Some(0));

            assert!(pyre_object::is_none(descr_get_tb_lineno(unresolvable)));
            let boxed = descr_get_tb_lineno(stamped);
            assert!(pyre_object::is_int(boxed));
            assert_eq!(pyre_object::w_int_get_value(boxed), 7);
            assert!(pyre_object::is_int(descr_get_tb_lineno(negative)));
            assert_eq!(
                pyre_object::w_int_get_value(descr_get_tb_lineno(negative)),
                -2
            );
            assert!(pyre_object::is_int(descr_get_tb_lineno(zero)));
            assert_eq!(pyre_object::w_int_get_value(descr_get_tb_lineno(zero)), 0);
        }
    }

    #[test]
    fn pytraceback_set_next_self_loop_rejects() {
        enter_runtime();
        let tb = w_pytraceback_new(std::ptr::null_mut(), 0, PY_NULL, 0);
        unsafe {
            assert!(w_pytraceback_set_w_next(tb, tb).is_err());
            assert!(w_pytraceback_get_w_next(tb).is_null());
        }
    }

    #[test]
    fn pytraceback_set_next_chain_loop_rejects() {
        enter_runtime();
        // Chain: outer -> inner -> outer should be rejected.
        let outer = w_pytraceback_new(std::ptr::null_mut(), 0, PY_NULL, 0);
        let inner = w_pytraceback_new(std::ptr::null_mut(), 1, outer, 0);
        unsafe {
            // outer.w_next = inner — inner.w_next is outer → cycle.
            assert!(w_pytraceback_set_w_next(outer, inner).is_err());
            assert!(w_pytraceback_get_w_next(outer).is_null());
        }
    }

    #[test]
    fn pytraceback_set_next_chain_ok() {
        enter_runtime();
        let inner = w_pytraceback_new(std::ptr::null_mut(), 1, PY_NULL, 0);
        let outer = w_pytraceback_new(std::ptr::null_mut(), 0, PY_NULL, 0);
        unsafe {
            assert!(w_pytraceback_set_w_next(outer, inner).is_ok());
            assert_eq!(w_pytraceback_get_w_next(outer), inner);
        }
    }

    /// `PyTraceback.__init__` stores the frame's `last_instr == -1` sentinel
    /// unchanged; converting instruction units to bytes must not turn it into
    /// `-2`.
    #[test]
    fn last_instr_sentinel_stays_minus_one() {
        enter_runtime();
        let code = crate::compile_exec("pass\n").expect("compile");
        let w_code = crate::pycode::box_code_constant(&code).unwrap();
        let globals = pyre_object::w_dict_new();
        let frame =
            crate::pyframe::createframe_obj(w_code as *const (), globals, std::ptr::null(), None)
                .expect("frame");
        assert_eq!(frame.last_instr, -1);
        // `PyTraceback.__init__` stores a negative `lasti` unchanged, which
        // is the conversion `w_pytraceback_for_frame` applies to the `-1`
        // sentinel.
        let tb = w_pytraceback_new(std::ptr::null_mut(), -1, PY_NULL, LINENO_NOT_COMPUTED);
        unsafe {
            assert_eq!(w_pytraceback_get_lasti(tb), -1);
        }
    }

    /// `pytraceback.py record_application_traceback` prepends a node for
    /// every non-`hidden_applevel` frame, including a `FrameBox::new_boxed`
    /// frame when no collector is installed.
    #[test]
    fn new_boxed_frame_records_a_traceback_node() {
        enter_runtime();
        if majit_gc::gc_owns_object_hook_installed() {
            return;
        }
        // `is_exception` is `rclass.py ll_isinstance` against `EXCEPTION_TYPE`.
        // This process never runs `init_gc_subsystem`, so publish the vtables
        // `typedef::init_subclass_ranges` writes at interpreter startup.
        crate::typedef::init_subclass_ranges();
        let code = crate::compile_exec("pass\n").expect("compile");
        let w_code = crate::pycode::box_code_constant(&code).unwrap();
        let globals = pyre_object::w_dict_new();
        let mut frame =
            crate::pyframe::createframe_obj(w_code as *const (), globals, std::ptr::null(), None)
                .expect("frame");
        assert!(!frame.is_gc_owned());
        let frame_ptr = frame.as_mut_ptr();
        let exc = pyre_object::w_exception_new(pyre_object::ExcKind::ValueError, "tb");
        assert!(unsafe { record_application_traceback(exc, &mut *frame_ptr, 0) });
        let tb = unsafe { pyre_object::w_exception_get_traceback(exc) };
        assert!(!tb.is_null());
        assert_eq!(unsafe { w_pytraceback_get_frame(tb) }, frame_ptr);
    }

    #[test]
    fn carrier_records_traceback_before_landing_copies_it_to_the_w() {
        enter_runtime();
        if majit_gc::gc_owns_object_hook_installed() {
            return;
        }
        crate::typedef::init_subclass_ranges();
        let code = crate::compile_exec("pass\n").expect("compile");
        let w_code = crate::pycode::box_code_constant(&code).unwrap();
        let globals = pyre_object::w_dict_new();
        let mut frame =
            crate::pyframe::createframe_obj(w_code as *const (), globals, std::ptr::null(), None)
                .expect("frame");
        let frame_ptr = frame.as_mut_ptr();
        let exc = pyre_object::w_exception_new(pyre_object::ExcKind::ValueError, "tb");
        let original_tb =
            unsafe { w_pytraceback_for_frame(&mut *frame_ptr, 0, pyre_object::PY_NULL) };
        unsafe { pyre_object::w_exception_set_traceback(exc, original_tb) };
        let err = unsafe { crate::PyError::from_exc_object(exc) };
        let carrier = err.as_raw() as PyObjectRef;
        assert_eq!(err.application_traceback(), original_tb);

        assert!(unsafe { record_application_traceback(carrier, &mut *frame_ptr, 0) });
        let tb = err.application_traceback();
        assert!(!tb.is_null());
        assert_ne!(tb, original_tb);
        assert_eq!(
            unsafe { pyre_object::w_exception_get_traceback(exc) },
            original_tb
        );

        assert_eq!(crate::error::exc_cell_w_value(carrier), exc);
        assert_eq!(unsafe { pyre_object::w_exception_get_traceback(exc) }, tb);
        crate::eval::set_in_flight_exception(pyre_object::PY_NULL);
    }

    /// A `FrameBox::new_boxed` frame a traceback names stays alive after
    /// `Drop`: `pytraceback.py PyTraceback.__init__` stores `self.frame`,
    /// and without a collector that edge is `escaped`
    /// (`pyframe.py mark_as_escaped`).
    #[test]
    fn new_boxed_frame_stays_alive_after_framebox_drop() {
        enter_runtime();
        if majit_gc::gc_owns_object_hook_installed() {
            return;
        }
        crate::typedef::init_subclass_ranges();
        let code = crate::compile_exec("pass\n").expect("compile");
        let w_code = crate::pycode::box_code_constant(&code).unwrap();
        let globals = pyre_object::w_dict_new();
        let mut frame =
            crate::pyframe::createframe_obj(w_code as *const (), globals, std::ptr::null(), None)
                .expect("frame");
        assert!(!frame.is_gc_owned());
        let frame_ptr = frame.as_mut_ptr();
        let exc = pyre_object::w_exception_new(pyre_object::ExcKind::ValueError, "tb");
        assert!(unsafe { record_application_traceback(exc, &mut *frame_ptr, 0) });
        let tb = unsafe { pyre_object::w_exception_get_traceback(exc) };
        assert!(!tb.is_null());
        assert!(unsafe { (*frame_ptr).escaped() });
        let pycode_before = unsafe { w_pytraceback_frame_pycode(tb) };
        assert!(!pycode_before.is_null());
        assert_eq!(pycode_before, w_code as PyObjectRef);
        let lineno_before = unsafe { w_pytraceback_get_lineno(tb) };
        assert!(lineno_before.is_some(), "tb_lineno={lineno_before:?}");
        drop(frame);
        unsafe {
            assert_eq!(w_pytraceback_get_frame(tb), frame_ptr);
            assert_eq!(w_pytraceback_frame_pycode(tb), pycode_before);
            assert_eq!(w_pytraceback_get_lineno(tb), lineno_before);
        }
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_interpreter__pytraceback.rs"
    ));
}
