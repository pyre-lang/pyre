//! Bytecode evaluation loop — pure interpreter.
//!
//! JIT integration lives in pyre-jit/src/eval.rs. This module is
//! JIT-free: it processes bytecode instructions with no tracing,
//! no merge points, and no compiled-code hooks.

use crate::bytecode::{BinaryOperator, ComparisonOperator, Instruction};
use crate::*;
use crate::{
    ArithmeticOpcodeHandler, BranchOpcodeHandler, ConstantOpcodeHandler, ControlFlowOpcodeHandler,
    IterOpcodeHandler, LocalOpcodeHandler, NamespaceOpcodeHandler, OpcodeStepExecutor, PyError,
    PyErrorKind, PyResult, SharedOpcodeHandler, StackOpcodeHandler, StepResult, TruthOpcodeHandler,
    build_list_from_refs, build_map_from_refs, build_tuple_from_refs, decode_instruction_forward,
    ensure_range_iter, execute_opcode_step,
};
use crate::{locals_w, locals_w_mut};
use pyre_object::*;
use rustpython_wtf8::Wtf8;

use crate::call::call_callable;
use std::cell::Cell;

#[derive(Debug, Clone)]
pub struct Code {
    pub name: String,
    pub code: Option<PyObjectRef>,
}

impl Code {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            code: None,
        }
    }

    pub fn __repr__(&self) -> String {
        format!("<code {}>", self.name)
    }
}

// The current active exception (`sys.exc_info()` / bare `raise`) now lives
// on the per-thread `ExecutionContext` (`sys_exc_value`), reached via
// `get_current_exception` / `set_current_exception`; see those.
thread_local! {
    pub(crate) static CURRENT_FRAME: Cell<*mut PyFrame> = const { Cell::new(std::ptr::null_mut()) };

    static PYFRAME_ROOT_AREA: PyFrameRootArea = PyFrameRootArea {
        current_frame: CURRENT_FRAME.with(|frame| frame as *const _),
        last_exec_ctx: crate::call::capture_last_exec_ctx_cell(),
        import_roots: crate::importing::capture_import_root_area(),
        in_flight_exception: IN_FLIGHT_EXCEPTION.with(|cell| cell as *const _),
        bh_last_exception: majit_metainterp::blackhole::BH_LAST_EXC_VALUE
            .with(|cell| cell as *const _),
        guard_exception: majit_metainterp::blackhole::GUARD_EXC_VALUE
            .with(|cell| cell as *const _),
        jit_pending_exception: crate::stack_check::capture_jit_pending_exception_area(),
        pending_call_error: crate::call::capture_pending_call_error_area(),
    };
}

struct PyFrameRootArea {
    current_frame: *const Cell<*mut PyFrame>,
    last_exec_ctx: *const (),
    import_roots: *const (),
    in_flight_exception: *const Cell<PyObjectRef>,
    bh_last_exception: *const Cell<i64>,
    guard_exception: *const Cell<i64>,
    jit_pending_exception: *const Cell<i64>,
    pending_call_error: *const (),
}
use crate::pyframe::PyFrame;

/// Saves the previous `CURRENT_FRAME` and (when EC was modified) the
/// previous `ec.topframeref` so they can be restored on Drop. The two
/// pointers are pushed onto `majit_gc::shadow_stack` rather than a local
/// `Vec` — this matches RPython's `framework.py` shadow-stack
/// (rpython/memory/gctransform/shadowstack.py:281) and lets the GC's
/// root-walker forward both pointers in place when a minor
/// collection runs while the guard is on the stack.
pub struct CurrentFrameGuard {
    save_point: usize,
    ec: *mut PyExecutionContext,
    ec_top_root_index: Option<usize>,
}

impl Drop for CurrentFrameGuard {
    fn drop(&mut self) {
        // Read forwarded values from the shadow stack before pop_to so we
        // observe any in-place updates the GC may have made.
        let previous = majit_gc::shadow_stack::get(self.save_point);
        // A direct call: `shadow_stack::get` is an external declaration
        // with no graph, so it cannot travel as a function value.
        let previous_ec_top: *mut PyFrame = match self.ec_top_root_index {
            Some(index) => majit_gc::shadow_stack::get(index).0 as *mut PyFrame,
            None => std::ptr::null_mut(),
        };
        majit_gc::shadow_stack::pop_to(self.save_point);
        swap_current_frame(previous.0 as *mut PyFrame);
        if !self.ec.is_null() {
            unsafe {
                (*self.ec).set_topframeref(previous_ec_top);
            }
        }
    }
}

fn push_current_frame_previous_root(
    previous: *mut PyFrame,
    ec: *mut PyExecutionContext,
    previous_ec_top: *mut PyFrame,
) -> CurrentFrameGuard {
    let save_point = majit_gc::shadow_stack::push(majit_ir::GcRef(previous as usize));
    let ec_top_root_index = if ec.is_null() {
        None
    } else {
        Some(majit_gc::shadow_stack::push(majit_ir::GcRef(
            previous_ec_top as usize,
        )))
    };
    CurrentFrameGuard {
        save_point,
        ec,
        ec_top_root_index,
    }
}

/// Flat TLS read of the per-thread `CURRENT_FRAME` slot — the frame a builtin
/// was called from, since a builtin call creates no Python frame of its own.
/// Null when no frame is installed.
///
/// The slot is runtime-mutable, not a build-time constant, so the JIT
/// residualises the read instead of tracing into it (`@dont_look_inside`, the
/// [`get_current_exception`] shape).
#[majit_macros::dont_look_inside]
pub fn current_frame() -> *mut PyFrame {
    CURRENT_FRAME.with(|current| current.get())
}

/// Swap the per-thread `CURRENT_FRAME` slot to `frame` and return the
/// previous value. Same residual boundary as `current_frame` /
/// `install_current_frame_tls_only`; the thread_local `.with` has no
/// extractable graph.
#[inline(never)]
#[majit_macros::dont_look_inside]
pub fn swap_current_frame(frame: *mut PyFrame) -> *mut PyFrame {
    CURRENT_FRAME.with(|current| current.replace(frame))
}

pub fn install_current_frame(frame: &mut PyFrame) -> CurrentFrameGuard {
    let previous = swap_current_frame(frame as *mut PyFrame);
    // executioncontext.py `enter()` parity: link the frame into the
    // topframeref/f_backref chain so walkers (GC roots, sys._getframe)
    // can iterate all active frames. `eval_frame_plain_with_resume` calls
    // `ExecutionContext::enter` before installing TLS-only state, but
    // the JIT portal path enters through this helper directly.
    let ec = crate::call::getexecutioncontext() as *mut PyExecutionContext;
    // `ExecutionContext::enter` refuses a frame that is already the top —
    // relinking it would make `f_backref` name the frame itself, and
    // `walk_pyframe_roots` follows `f_backref` with no cycle guard.  This door
    // owes the same refusal, because the enter is no longer performed only
    // here: `try_walker_call_assembler_self_recursive`
    // (`pyre-jit-trace/src/jitcode_dispatch/inline_call.rs`) records it ahead
    // of its CALL_ASSEMBLER, and the force and deopt legs can hand that same,
    // already-entered frame to a portal helper.  Already entered means this
    // guard owns neither the link nor its matching restore; the surrounding
    // `ExecutionContext.enter`/`leave` scope owns both.
    let enters_chain = !ec.is_null()
        && !std::ptr::eq(
            crate::executioncontext::vref_referent(unsafe { (*ec).topframeref() }),
            frame as *mut PyFrame,
        );
    // `set_topframeref` is judged able to collect (write-barrier hook). Root
    // the predecessor frames and reload them after, as `gettopframe` does.
    let prev_anchor = unsafe { FrameAnchor::from_raw(previous) };
    let previous_ec_top = if enters_chain {
        unsafe {
            let top = (*ec).topframeref();
            let top_anchor = FrameAnchor::from_raw(top);
            (*ec).set_topframeref(frame as *mut PyFrame);
            top_anchor.live()
        }
    } else {
        std::ptr::null_mut()
    };
    let previous = prev_anchor.live();
    // Release before `push_current_frame_previous_root` so Drop cannot
    // truncate past the guard's later root slot (shadow-stack LIFO).
    drop(prev_anchor);
    if enters_chain || ec.is_null() {
        // Barrier for the same reason as `ExecutionContext::enter`: this is a
        // traced `Type::Ref` store and `frame` can be an old-generation frame
        // taking a young predecessor.
        pyre_object::gc_hook::try_gc_write_barrier(
            frame as *mut PyFrame as pyre_object::gc_hook::GCREF,
        );
        majit_gc::bh_probe_note_gc_store(
            frame as *mut PyFrame as pyre_object::gc_hook::GCREF,
            crate::pyframe::PYFRAME_F_BACKREF_OFFSET,
            3,
        );
        frame.f_backref = if ec.is_null() {
            previous
        } else {
            previous_ec_top
        };
    }
    // A guard that did not write the execution-context chain owns no restore
    // either.  The surrounding `ExecutionContext.enter`/`leave` pair keeps
    // ownership of an already-entered frame; restoring its predecessor here
    // would unlink the live outer activation when this guard is dropped.
    push_current_frame_previous_root(
        previous,
        if enters_chain {
            ec
        } else {
            std::ptr::null_mut()
        },
        previous_ec_top,
    )
}

/// Install only the TLS current-frame root.
///
/// Use this after `ExecutionContext::enter()` has already linked
/// `frame.f_backref`.  PyPy has one frame chain (`ec.topframeref`);
/// pyre's `CURRENT_FRAME` is an extra GC/super() TLS root and must not
/// overwrite the RPython `f_backref` chain once EC owns it.
///
/// `dont_look_inside`: the body reads `thread_local!` `CURRENT_FRAME`
/// (`LocalKey::with`). Charon extracts that static as a `PlaceKind::Global`
/// whose nullary FunctionPath is not a function (`front/mod.rs` thread_local
/// accessor stubs), the same residual boundary as
/// `thread::ensure_runtime_thread`.
#[inline(never)]
#[majit_macros::dont_look_inside]
pub fn install_current_frame_tls_only(frame: &mut PyFrame) -> CurrentFrameGuard {
    let previous = swap_current_frame(frame as *mut PyFrame);
    push_current_frame_previous_root(previous, std::ptr::null_mut(), std::ptr::null_mut())
}

/// Re-anchor a caller frame across a callee call that may run a moving minor
/// collection.
///
/// The interpreter holds the running frame as a raw `&mut PyFrame`, which the
/// GC does not treat as a managed reference.  When the callee allocates enough
/// to trigger a minor collection, the caller frame is relocated and that raw
/// pointer is left aimed at the abandoned nursery copy.  A field write through
/// it afterwards — the `CALL` result push and its `valuestackdepth` bump —
/// then lands on dead memory, so the live frame keeps a stack depth one slot
/// short and the next opcode reads the wrong operands.
///
/// Pushing the frame onto the shadow stack lets the root walker forward it in
/// place during the collection; `live()` reads the forwarded pointer back.
/// This mirrors the JIT eval layer's `FrameRoot`.
///
/// Native rustc runs a transparent depth word on the thread shadow stack.
/// JIT graphs paint the same value as the frame reference.
#[repr(transparent)]
pub struct FrameAnchor {
    depth: usize,
    /// The shadow stack is per-thread, so a depth taken on one thread names a
    /// different slot on another. The marker is what keeps an anchor from
    /// being sent or shared across threads now that the type is public.
    _not_send: std::marker::PhantomData<*const ()>,
}

impl FrameAnchor {
    pub fn new(frame: &mut PyFrame) -> Self {
        unsafe { Self::from_raw(frame as *mut PyFrame) }
    }

    /// Adopt a frame word `pin_roots` already published and normalized.
    ///
    /// `depth` is that gc_roots slot. [`Self::new`] would push the caller's
    /// copy, which a collection during the pin may already have moved; this
    /// reads the forwarded slot first, then publishes it on the FrameAnchor
    /// stack so [`Self::live`] keeps its current reader.
    #[inline(always)]
    #[majit_macros::always_inline]
    pub fn from_published_slot(depth: usize) -> Self {
        let frame = pyre_object::gc_roots::shadow_stack_get(depth) as *mut PyFrame;
        unsafe { Self::from_raw(frame) }
    }

    /// Anchor a frame the caller holds as a raw pointer.
    ///
    /// `executioncontext`, the frame typedef and the introspection builtins
    /// carry `*mut PyFrame` rather than a reference, because the same frame
    /// stays reachable through the `f_backref` chain it was read off.  Minting
    /// a `&mut` for the length of the anchor would claim an exclusivity none of
    /// them has.
    ///
    /// # Safety
    /// `frame` must be null or name a live `PyFrame`.  A null is an
    /// anticipated input for the residual helpers, which take the caller frame
    /// as a raw operand the emit site may not have; the root walker skips a
    /// null slot, so anchoring one costs a push and answers null from
    /// [`Self::live`].
    pub unsafe fn from_raw(frame: *mut PyFrame) -> Self {
        let depth = frame_anchor_push(frame);
        Self {
            depth,
            _not_send: std::marker::PhantomData,
        }
    }

    /// Read the anchored frame back out of its shadow-stack slot.
    ///
    /// The anchor is its `depth` word, and a borrow of that by-value struct
    /// is the same word, so `self.depth` is `depth`. The body is the
    /// `dont_look_inside` read `frame_anchor_live`.
    pub fn live(&self) -> *mut PyFrame {
        frame_anchor_live(self.depth)
    }
}

impl Drop for FrameAnchor {
    fn drop(&mut self) {
        frame_anchor_release(self.depth);
    }
}

/// Shadow-stack slot publication behind [`FrameAnchor`]. Native rustc
/// runs these `dont_look_inside` wrappers; JIT graphs erase the calls
/// to identity of the frame.
#[majit_macros::dont_look_inside]
pub fn frame_anchor_push(frame: *mut PyFrame) -> usize {
    majit_gc::shadow_stack::push(majit_ir::GcRef(frame as usize))
}

/// Read the anchored frame back from its shadow-stack slot; a collection
/// between push and read leaves the forwarded address here.
#[majit_macros::dont_look_inside]
pub fn frame_anchor_live(depth: usize) -> *mut PyFrame {
    majit_gc::shadow_stack::get(depth).0 as *mut PyFrame
}

/// Release the anchor's slot (and any deeper ones) on drop.
#[majit_macros::dont_look_inside]
pub fn frame_anchor_release(depth: usize) {
    majit_gc::shadow_stack::try_pop_to(depth);
}

/// Forward one reference field, skipping the unset ones.
///
/// Upstream tests the slot before it invokes the visitor on either side of the
/// walk: `walk_stack_root` (shadowstack.py) reads the slot and calls `invoke`
/// only `if content:`, and `trace` / `_trace_slow_path` reach `callback`
/// through `points_to_valid_gc_object` (base.py).  The raw walkers below name a
/// fixed field list per carrier rather than a computed offset table, and on a
/// builtin function most of that list is unset — no closure, no defaults, no
/// annotations, no `__dict__` — so the test belongs here, ahead of the
/// visitor's indirect call and of the heap-membership probe behind it.  The
/// major root walk of a bare `print(1)` visited 39,360 empty slots out of
/// 60,341 roots before this.
#[inline]
fn visit_slot(slot: &mut PyObjectRef, visitor: &mut dyn FnMut(&mut majit_ir::GcRef)) {
    if slot.is_null() {
        return;
    }
    // The cast reinterprets one machine word in place, the same spelling every
    // caller below uses for its own fields.
    visitor(unsafe { &mut *(slot as *mut PyObjectRef as *mut majit_ir::GcRef) });
}

/// rpython/memory/gctransform/framework.py `root_walker.walk_roots` parity:
/// expose every live slot of `PyFrame.locals_cells_stack_w` on the active
/// f_backref chain as a GC root.
///
/// pyre's JIT-compiled code allocates W_IntObject / result boxes into the
/// nursery (`NewWithVtable` → `gc_alloc_typed_nursery_shim`). When the
/// nursery fills and a minor collection runs, only registered roots are
/// forwarded — an unforwarded nursery ref is left addressing a corpse.
/// `Nursery::reset` only rewinds the free pointer on native (it zero-fills
/// on wasm32, and writes the 0xAA poison only when that debug mode is on),
/// so the corpse keeps its forwarding header until something is allocated
/// over it and the stale ref reads whichever of the two it finds. The
/// interpreter stores live
/// refs in `PyFrame.locals_cells_stack_w`; without this walker those
/// slots turn into NULL-`ob_type` stale pointers on the next LOAD_FAST
/// (reproduced by `inline_helper` n >= 10000).
///
/// Walks 0..`valuestackdepth` entries because that range covers both
/// the always-live locals+cells prefix (slots `0..nlocals+ncells`,
/// written once at frame setup) and the operand stack region
/// (`nlocals+ncells..valuestackdepth`). Dead stack slots past
/// `valuestackdepth` are skipped.
/// Extra-root one prebuilt slot. A GC-managed object is already in the
/// heap: `inspector.py enumerate_all_roots` lists it and `gc.trace` finds
/// its children, so nested `walk_raw_*` would report those children as
/// extra roots. A `malloc_typed` / Box immortal is outside the arenas,
/// so the nested walk is its only tracing path.
unsafe fn visit_prebuilt_declaration(
    slot: &mut PyObjectRef,
    visitor: &mut dyn FnMut(&mut majit_ir::GcRef),
    walk_immortal: bool,
) {
    if slot.is_null() {
        return;
    }
    unsafe {
        visitor(&mut *(slot as *mut PyObjectRef as *mut majit_ir::GcRef));
        if pyre_object::gc_hook::try_gc_owns_object(*slot as pyre_object::gc_hook::GCREF) {
            return;
        }
        walk_raw_function_roots(*slot, visitor);
        walk_raw_getset_roots(*slot, visitor);
        walk_raw_wrapped_function_roots(*slot, visitor);
        if walk_immortal {
            walk_raw_immortal_roots(*slot, visitor);
        }
    }
}

/// `MethodCache` trace: every `lookup_where` word is a GC edge of the
/// cache object (`typeobject.py MethodCache.lookup_where`). MiniMark
/// traces those fields unconditionally. `try_gc_owns_object` can answer
/// false reentrantly from inside a minor (`dynasm_gc_owns_object`), and
/// a skipped `visitor` leaves the pre-move address in the slot:
/// `version_tag` is bumped only by `mutated()`, never by a relocating
/// move (`walk_method_cache_gc`), so the next hit would read a swept
/// heap type or its `def`. A `malloc_typed` carrier has no header, so
/// its interior fields are visited after the edge.
pub unsafe fn method_cache_custom_trace(
    _container: usize,
    visitor: &mut dyn FnMut(*mut majit_ir::GcRef),
) {
    unsafe {
        crate::baseobjspace::trace_method_cache_entries(&mut |slot| {
            // Same order as `visit_prebuilt_declaration`: grey the slot
            // first so a nursery type / function is forwarded even when
            // the reentrant owns-check is false, then descend only into
            // an immortal carrier the collector will never visit.
            visitor(slot as *mut PyObjectRef as *mut majit_ir::GcRef);
            if pyre_object::gc_hook::try_gc_owns_object(*slot as pyre_object::gc_hook::GCREF) {
                return;
            }
            let mut fwd = |r: &mut majit_ir::GcRef| visitor(r);
            walk_raw_function_roots(*slot, &mut fwd);
            walk_raw_getset_roots(*slot, &mut fwd);
            walk_raw_wrapped_function_roots(*slot, &mut fwd);
        });
    }
}

unsafe fn walk_raw_function_roots(
    value: PyObjectRef,
    visitor: &mut dyn FnMut(&mut majit_ir::GcRef),
) {
    unsafe {
        // `is_function_carrier`, not `is_function`: `SLOT_WRAPPER_TYPE` is
        // registered to the same `function_tid` as `FUNCTION_TYPE`
        // (`pyre-jit/src/eval.rs` `register_vtable_for_type`), so the
        // collector's census already says a slot wrapper carries Function's
        // offsets. The carriers are Box-immortal, which makes this walk their
        // only tracing path, and `typedef.rs` stamps `w_qualname`/`w_objclass`
        // onto one *before* `function_retag_slot_wrapper` swaps `ob_type` —
        // the narrower gate then refused the whole population afterwards.
        if value.is_null() || !crate::is_function_carrier(value) {
            return;
        }
        let func = &mut *(value as *mut crate::function::Function);
        visitor(&mut *(&mut func.code as *mut *const () as *mut majit_ir::GcRef));
        // The code object caches its own globals dict (`PyCode.w_globals`).
        // Reuse the same walk for managed custom tracing and bootstrap code.
        walk_raw_code_roots(func.code as PyObjectRef, visitor);
        // `function.py:51 self.name` — the wrapped `__name__`, stamped at
        // construction and replaced by `f.__name__ = ...`. Both stores already
        // run `function_write_barrier`, but a Box-immortal function is reached
        // only through this walk, so leaving the slot out gave the string a
        // rename installs no root at all. A managed function reaches the same
        // field through `FUNCTION_GC_TYPE_ID`'s offsets, which is why the gap
        // showed up on immortal functions alone.
        visit_slot(&mut func.w_name, visitor);
        visitor(
            &mut *(&mut func.closure as *mut *mut pyre_object::FixedObjectArray
                as *mut majit_ir::GcRef),
        );
        visitor(
            &mut *(&mut func.defs_w as *mut *mut pyre_object::FixedObjectArray
                as *mut majit_ir::GcRef),
        );
        visit_slot(&mut func.w_kw_defs, visitor);
        visit_slot(&mut func.w_module, visitor);
        visit_slot(&mut func.w_func_globals_obj, visitor);
        visit_slot(&mut func.w_builtins, visitor);
        visit_slot(&mut func.w_ann, visitor);
        visit_slot(&mut func.w_annotate, visitor);
        visit_slot(&mut func.w_func_dict, visitor);
        visit_slot(&mut func.w_typeparams, visitor);
        visit_slot(&mut func.w_doc, visitor);
        visit_slot(&mut func.w_qualname, visitor);
        visit_slot(&mut func.w_objclass, visitor);
        visit_slot(&mut func.w_text_signature, visitor);
        // BuiltinFunction.w_moduleobj is an ordinary movable module reference.
        // Builtin functions are immortal, so only this raw-root walker can
        // forward the slot during a collection.
        visit_slot(&mut func.w_moduleobj, visitor);
        visit_slot(&mut func.lifeline, visitor);
    }
}

/// Forward a `PyCode`'s cached globals, realized constants, qualname,
/// filename and mapdict-method entries. This is both the managed wrapper's
/// custom trace and the explicit walk for bootstrap wrappers outside the
/// collector. No-op for non-code values.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn walk_raw_code_roots(
    value: PyObjectRef,
    visitor: &mut dyn FnMut(&mut majit_ir::GcRef),
) {
    unsafe {
        if value.is_null() || !crate::pycode::is_code(value) {
            return;
        }
        // A GC trace callback reports one object's direct edges; the mark
        // worklist provides the transitive traversal.
        walk_enrolled_code_roots(value, visitor);
    }
}

/// Report the direct fields of a `PyCode` already known to be a code wrapper.
///
/// [`walk_raw_code_roots`] first asks [`is_code`], which reads `ob_type`.
/// The collector's type-directed `PyCode` trace names code wrappers by type
/// id; it skips that predicate so a wrapper whose `ob_type` word is momentarily unreadable
/// (a just-written stable allocation, a header the visitor has not yet
/// forwarded) still has `co_consts_w` visited.
pub unsafe fn walk_enrolled_code_roots(
    value: PyObjectRef,
    visitor: &mut dyn FnMut(&mut majit_ir::GcRef),
) {
    if value.is_null() {
        return;
    }
    unsafe {
        let code = &mut *(value as *mut crate::pycode::PyCode);
        visitor(&mut *(&mut code.w_globals as *mut PyObjectRef as *mut majit_ir::GcRef));
        // typedef.py `make_weakref_descr(PyCode)` adds the strong
        // `_lifeline_` field to PyCode.  Its own rweakrefs point weakly
        // back to this code object; tracing this edge keeps callbacks
        // alive exactly until their owner becomes unreachable.
        visitor(&mut *(&mut code.w_weakreflifeline as *mut PyObjectRef as *mut majit_ir::GcRef));
        // The realized `co_qualname` is an ordinary movable string object
        // shared by every function built from this code.
        visitor(&mut *(&mut code.w_qualname as *mut PyObjectRef as *mut majit_ir::GcRef));
        // `co_name` is realized and retained the same way.
        visitor(&mut *(&mut code.w_name as *mut PyObjectRef as *mut majit_ir::GcRef));
        // `pycode.py PyCode.__init__` stores `w_filename` as a movable
        // managed string (`objspace.py newfilename`); `importing.py
        // update_code_filenames` may replace it. Trace and forward the slot.
        visitor(&mut *(&mut code.w_filename as *mut PyObjectRef as *mut majit_ir::GcRef));
        // `PyCode._signature` is the host box from `make_signature`, freed
        // by `pycode_destructor`. It is not a GC reference.
        // `pycode.py _immutable_fields_ cell_families[*]`. The array's own
        // trace names the GC `CellFamily` objects; each cell also traces
        // `Cell.family`, so a family survives after this wrapper is gone.
        visitor(
            &mut *(&mut code.cell_families as *mut *mut pyre_object::FixedObjectArray
                as *mut majit_ir::GcRef),
        );
        // `PyCode.co_consts_w` and `co_names_w` are GCREFs to a
        // `GcArray(OBJECTPTR)` whose own trace names the items
        // (`pycode.py _immutable_fields_ co_consts_w[*]` / `co_names_w[*]`).
        // An item store barriers the array (`FixedObjectArray::set_ref`), so
        // an old array holding a young item is in the remembered set.
        visitor(
            &mut *(&mut code.co_consts_w as *mut *mut pyre_object::FixedObjectArray
                as *mut majit_ir::GcRef),
        );
        visitor(
            &mut *(&mut code.co_names_w as *mut *mut pyre_object::FixedObjectArray
                as *mut majit_ir::GcRef),
        );
        // `pycode.py _immutable_fields_ co_varnames[*]`. Same array family
        // as `co_names_w`; its items are `STR` payloads. Missing this visit
        // is a use-after-move of the names `getlocalvarname` reads.
        visitor(
            &mut *(&mut code.co_varnames as *mut *mut pyre_object::FixedObjectArray
                as *mut majit_ir::GcRef),
        );
        // mapdict.py CacheEntry: `_fill_cache` stores `map_wref` /
        // `attr_wref` (`weakref.ref`) and `w_method`. The CacheEntry
        // hangs off `PyCode._mapdict_caches` as a raw Vec, so this
        // custom trace names those three GC fields.
        if !code.mapdict_caches.is_null() {
            for entry in (&mut *code.mapdict_caches).iter_mut().flatten() {
                crate::pycode::walk_one_mapdict_cache_entry(entry, &mut |slot| {
                    visitor(&mut *(slot as *mut PyObjectRef as *mut majit_ir::GcRef));
                });
            }
        }
    }
}

/// Mark the GC-managed children of a `W_BaseException`.
///
/// Exception allocation is a nursery `malloc_fixedsize`
/// (`alloc_exception_nursery` → `try_gc_alloc_collecting`, which runs
/// `collect_and_reserve` when the nursery is full). Immortal singletons and
/// the GC-allocation-failure fallback still use `malloc_typed`
/// (`interp_exceptions.rs`). For the `malloc_typed` family the collector
/// never traces the exception at all — the root visitor's
/// `is_managed_heap_object` guard short-circuits and `mark_object` is never
/// reached — and a minor moves a nursery instance, forwarding this slot
/// before it traces the children. Its
/// `args_w` tuple, `w_errno` / `w_strerror` / `w_filename` ints/strings,
/// `w_traceback` / `w_context` / `w_cause`, `w_dict`, … are ordinary GC-managed
/// objects, so when an exception is the only holder of those children (a caught
/// `except X as e` bound to a frame local) a collection sweeps them and a
/// later `e.args` / `e.errno` reads freed memory. Visit every GC pointer
/// slot of the instance layout in place — selected by `ob_type` so a
/// `_getusercls` instance also reaches mapdict `storage` — the same shape
/// `walk_raw_function_roots` / `walk_raw_getset_roots`
/// use for Box/`malloc_typed`-held children. No-op for non-exception values.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn walk_raw_exception_roots(
    value: PyObjectRef,
    visitor: &mut dyn FnMut(&mut majit_ir::GcRef),
) {
    unsafe {
        if value.is_null() {
            return;
        }
        // An exception-cell word may be a `PyErrorObject` carrier
        // (`error.py OperationError`). Its descriptor reaches `exc_object`,
        // but a `malloc_typed` W value behind it is outside the moving heap
        // and its children are reached only from here.
        if crate::error::is_pyerror_object(value) {
            let w_value = (*(value as *const crate::error::PyErrorObject)).exc_object;
            if !crate::error::is_pyerror_object(w_value) {
                walk_raw_exception_roots(w_value, visitor);
            }
            return;
        }
        // Positive predicate (see `walk_raw_getset_roots`): `!is_exception`
        // over a cross-crate bool is `UnaryNotUnknownOperand` to the annotator.
        if pyre_object::interp_exceptions::is_exception(value) {
            let offsets = pyre_object::interp_exceptions::exception_unmanaged_gc_ptr_offsets(value);
            for &offset in offsets {
                let slot = (value as usize + offset) as *mut PyObjectRef;
                visitor(&mut *(slot as *mut majit_ir::GcRef));
            }
        }
    }
}

/// Maximum recursion depth for `walk_raw_immortal_roots`.  Immortal objects
/// chain a few levels at most (`map(f, filter(p, iter(seq)))`, a view's dict,
/// a tuple of iterators); this bounds the walk against a malformed cycle — the
/// only cycle protection.
const IMMORTAL_WALK_MAX_DEPTH: u32 = 8;

/// Force-forward the managed children of any `malloc_typed`-immortal REGISTERED
/// pyre object reachable from a root slot (a frame value-stack/locals slot, or
/// an explicit `gc_roots::pin_root` shadow-stack slot).  Such objects are
/// outside the GC arenas, so the marker skips them and their registered
/// `gc_ptr_offsets` trace never fires; a managed child held solely through one
/// is freed by a collection (a bare `for x in <expr>:` whose iterator sits on
/// the value stack, a `d.keys()` view, an immortal iterator's source list, an
/// `_pickle.Unpickler` pinned across `load`).  Drive off the per-type offset
/// registry so every present and future immortal type is covered.  Runs on both
/// minor and major collections via the collection-kind-agnostic `visitor`.
///
/// # Safety
/// `value` must be a valid `PyObjectRef` or null, and `visitor` must accept the
/// forwarded child slots for the duration of the walk.
pub unsafe fn walk_raw_immortal_roots(
    value: PyObjectRef,
    visitor: &mut dyn FnMut(&mut majit_ir::GcRef),
) {
    unsafe { walk_immortal_rec(value, visitor, 0) };
}

unsafe fn walk_immortal_rec(
    value: PyObjectRef,
    visitor: &mut dyn FnMut(&mut majit_ir::GcRef),
    depth: u32,
) {
    unsafe {
        if value.is_null() || depth >= IMMORTAL_WALK_MAX_DEPTH {
            return;
        }
        // A tagged immediate is an int with no managed children; short-circuit
        // before any predicate below dereferences its `ob_type`. Gated on
        // `CAN_BE_TAGGED` (default false).
        if pyre_object::tagged_int::CAN_BE_TAGGED && pyre_object::tagged_int::is_tagged_int(value) {
            return;
        }

        // (A) A `malloc_typed`-immortal REGISTERED pyre object: the marker
        // ignores it, so follow its registered `gc_ptr_offsets` in place and
        // recurse.  Managed registered objects (`try_gc_owns_object`) are
        // traced by the marker already, so leave their offsets to `None` and
        // fall through — re-walking a managed graph here is redundant.
        // Positive predicate (no `!` over a cross-crate bool): compute the
        // offsets only for a non-owned object.
        let immortal_offsets =
            if pyre_object::gc_hook::try_gc_owns_object(value as pyre_object::gc_hook::GCREF) {
                None
            } else {
                pyre_object::gc_hook::offsets_for_pytype((*value).ob_type)
            };
        if let Some(offsets) = immortal_offsets {
            for &off in offsets {
                let slot = (value as usize + off) as *mut PyObjectRef;
                visitor(&mut *(slot as *mut majit_ir::GcRef));
                // Re-read the slot AFTER the visitor so a relocated child is
                // the one recursed into.
                walk_immortal_rec(*slot, visitor, depth + 1);
            }
            return;
        }

        // (B) A managed container reached AS A CHILD of an immortal (depth>=1):
        // its immortal elements would otherwise stay untraced-through (the
        // marker forwards element slots but does not recurse into an immortal
        // element's own children).  Enumerate element slots in place and
        // recurse.  Top-level (depth 0) managed containers are left to the
        // marker — matches prior scope.
        if depth >= 1 {
            if pyre_object::is_list(value) {
                if let Some((ptr, n)) = pyre_object::listobject::w_list_object_items_ptr_len(value)
                {
                    for i in 0..n {
                        let s = ptr.add(i) as *mut PyObjectRef;
                        visitor(&mut *(s as *mut majit_ir::GcRef));
                        walk_immortal_rec(*s, visitor, depth + 1);
                    }
                }
            } else if pyre_object::is_tuple(value) {
                // Dispatch on the concrete tuple layout (general vs specialised
                // arity-2): a specialised `_oo` stores objects inline, so a
                // general-tuple block read would mis-cast its inline slots.
                pyre_object::tupleobject::w_tuple_walk_gc_refs(
                    value,
                    &mut |s: *mut PyObjectRef| {
                        visitor(&mut *(s as *mut majit_ir::GcRef));
                        walk_immortal_rec(*s, visitor, depth + 1);
                    },
                );
            } else if pyre_object::is_dict(value) {
                let strat = pyre_object::dictmultiobject::w_dict_get_strategy(value);
                strat.walk_gc_refs(value, &mut |s: *mut PyObjectRef| {
                    visitor(&mut *(s as *mut majit_ir::GcRef));
                    walk_immortal_rec(*s, visitor, depth + 1);
                });
            } else if pyre_object::setobject::is_set_or_frozenset(value) {
                // `set` and `frozenset` share the `W_SetObject` layout and the
                // marker's `set_object_custom_trace`, so one walker covers both.
                pyre_object::setobject::w_set_walk_gc_refs(value, &mut |s: *mut PyObjectRef| {
                    visitor(&mut *(s as *mut majit_ir::GcRef));
                    walk_immortal_rec(*s, visitor, depth + 1);
                });
            }
        }
    }
}

/// Mark the GC-reachable children of a `getset_descriptor`
/// (`GetSetProperty`).  The descriptor itself is Box-immortal
/// (`pyre_class` `allocate` → `malloc_typed`), so its `W_TYPE_GC_TYPE_ID`
/// custom trace never fires.  Its `fget`/`fset`/`fdel` getters are
/// GC-managed `malloc_typed_managed` / `malloc_fixedsize` (`incminimark.py`)
/// functions — nursery-born and collectable — so when a descriptor's only
/// holder is a Box-immortal type dict, nothing marks the getters reachable
/// and the collector frees
/// them, leaving `descr.fget` dangling (a fresh `obj.__dict__` after a
/// collection then calls a freed getter → SIGSEGV).  Visit every
/// `PyObjectRef` field and recurse into the getter functions, the same
/// shape `walk_raw_function_roots` uses for Box-held function children.
/// No-op for non-descriptor values.
unsafe fn walk_raw_getset_roots(value: PyObjectRef, visitor: &mut dyn FnMut(&mut majit_ir::GcRef)) {
    unsafe {
        if value.is_null() {
            return;
        }
        // Positive predicate: the annotator cannot lower `!` over a
        // cross-crate bool result (`UnaryNotUnknownOperand`), so guard with
        // a positive `if` rather than negating `is_getset_property`.
        if pyre_object::typedef::is_getset_property(value) {
            let d = &mut *(value as *mut pyre_object::typedef::GetSetProperty);
            visit_slot(&mut d.fget, visitor);
            visit_slot(&mut d.fset, visitor);
            visit_slot(&mut d.fdel, visitor);
            visit_slot(&mut d.doc, visitor);
            visit_slot(&mut d.reqcls, visitor);
            visit_slot(&mut d.name, visitor);
            visit_slot(&mut d.w_objclass, visitor);
            visit_slot(&mut d.w_qualname, visitor);
            // The getters are functions whose own children (code / globals /
            // defaults) must stay reachable as well.
            walk_raw_function_roots(d.fget, visitor);
            walk_raw_function_roots(d.fset, visitor);
            walk_raw_function_roots(d.fdel, visitor);
        }
    }
}

/// Mark the GC-reachable children of the function a `staticmethod` /
/// `classmethod` wraps.  A builtin type dict binds the wrapper, not the
/// function, so `walk_raw_function_roots` applied to the dict value stops at
/// the wrapper and never descends to `w_function`.  That function is
/// Box-immortal — it never moves and so is never traced — while the metadata
/// `TypeCache.build` stamps onto it (`w_qualname`, `w_objclass`) and its
/// lazily allocated `w_func_dict` are ordinary young objects.  Without this
/// walk a minor collection leaves those slots pointing into vacated nursery
/// memory (`str.maketrans`, `dict.fromkeys`).  No-op for other values.
unsafe fn walk_raw_wrapped_function_roots(
    value: PyObjectRef,
    visitor: &mut dyn FnMut(&mut majit_ir::GcRef),
) {
    unsafe {
        if value.is_null() {
            return;
        }
        // Positive predicates (see `walk_raw_getset_roots`): `!is_staticmethod`
        // over a cross-crate bool is `UnaryNotUnknownOperand` to the annotator.
        if pyre_object::function::is_staticmethod(value) {
            walk_raw_function_roots(
                pyre_object::function::w_staticmethod_get_func(value),
                visitor,
            );
        }
        if pyre_object::function::is_classmethod(value) {
            walk_raw_function_roots(
                pyre_object::function::w_classmethod_get_func(value),
                visitor,
            );
        }
    }
}

/// Whether `PYRE_INTERP_RETURN_LOG` asks the RETURN_VALUE handler to trace
/// every returning frame.
///
/// Read once: `finish_value` runs on every interpreted return, and `getenv`
/// takes a lock and scans the environment array, so an uncached read puts that
/// scan on the return path of every Python-level call.
#[cfg(not(feature = "sandbox"))]
#[majit_macros::dont_look_inside]
fn interp_return_log_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("PYRE_INTERP_RETURN_LOG").is_some())
}

/// Debug dump for `PYRE_INTERP_RETURN_LOG`.  Reads `locals_cells_stack_w`, a
/// virtualizable array; jtransform forbids passing that array as a call
/// argument (`jtransform.py` `_check_no_vable_array`).  Keep the dump off
/// the RETURN_VALUE jitcode so `is_empty` / indexing cannot escape it.
#[cfg(not(feature = "sandbox"))]
#[majit_macros::dont_look_inside]
fn log_interp_return(frame: &PyFrame, value: PyObjectRef) {
    unsafe {
        let code_ptr = crate::pyframe::pyframe_get_pycode(frame);
        let name = if !code_ptr.is_null() {
            (*code_ptr).obj_name.as_str()
        } else {
            "?"
        };
        let arg0_intval = {
            let lw = locals_w!(frame);
            if !lw.is_empty() {
                let v = lw[0];
                if !v.is_null() && pyre_object::pyobject::is_int(v) {
                    Some(pyre_object::intobject::w_int_get_value(v))
                } else {
                    None
                }
            } else {
                None
            }
        };
        let ret_intval = if !value.is_null() && pyre_object::pyobject::is_int(value) {
            Some(pyre_object::intobject::w_int_get_value(value))
        } else {
            None
        };
        let f_back = frame.f_backref as usize;
        eprintln!(
            "[interp] return name={} arg0={:?} ret={:?} frame={:p} f_back=0x{:x} ret_ref=0x{:x}",
            name, arg0_intval, ret_intval, frame as *const _, f_back, value as usize
        );
    }
}

/// Whether the incminimark-parity minor-collection skip of clean prebuilt
/// structures is enabled (`PYRE_GC_PREBUILT_REMEMBER=0` opts out, restoring
/// the rescan-everything-every-minor behavior).
fn gc_prebuilt_remember_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        #[cfg(not(feature = "sandbox"))]
        {
            std::env::var("PYRE_GC_PREBUILT_REMEMBER").as_deref() != Ok("0")
        }
        // The host env is off-limits under sandbox; keep the parity default
        // (the prebuilt-remember minor-collection skip enabled).
        #[cfg(feature = "sandbox")]
        {
            true
        }
    })
}

/// Whether `PYRE_RERAISE_DIAG` asks `RERAISE` to describe an operand that is
/// not an exception before it raises the `TypeError`.
///
/// Read once: the check sits on the raise path, which is cold, but the flag is
/// also consulted from a `OnceLock` for the same reason as
/// [`interp_return_log_enabled`] — a `getenv` scans the environment array under
/// a lock.
#[cfg(not(feature = "sandbox"))]
#[majit_macros::elidable_cannot_raise]
fn reraise_diag_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("PYRE_RERAISE_DIAG").is_some())
}

#[cfg(feature = "sandbox")]
fn reraise_diag_enabled() -> bool {
    false
}

/// Describe a `RERAISE` operand that failed the `W_BaseException` check.
///
/// The operand is whatever `PUSH_EXC_INFO` pushed, and the compiler emits the
/// pair together, so a non-exception here means the frame's value-stack slot
/// was corrupted in between — never a program error. Report enough to tell the
/// two shapes apart: a NULL slot (a live slot that was cleared) versus a live
/// pointer whose object is no longer an exception (a stale or swept address).
///
/// `pyopcode.py RERAISE` has no diagnostic. The slot walk lives here so the
/// opcode graph stays loop-free (`look_inside_graph`) and does not pass
/// `locals_cells_stack_w` (`jtransform.py check_no_vable_array`).
#[majit_macros::dont_look_inside]
fn reraise_bad_operand_diag(
    w_exc: PyObjectRef,
    oparg: u32,
    code_name: &str,
    last_instr: isize,
    opcode: &str,
    stack_base: usize,
    depth: usize,
    frame: &PyFrame,
) {
    // Addresses only. The operand that fails `is_exception` is often not a
    // PyObject, and reading `ob_type` there is the segfault this diag used to
    // hit on the yield-from `GeneratorExit` throw.
    let owned = !w_exc.is_null()
        && pyre_object::gc_hook::try_gc_owns_object(w_exc as pyre_object::gc_hook::GCREF);
    let tid = if owned {
        unsafe { majit_gc::header::header_of(w_exc as usize).read().type_id() }
    } else {
        u32::MAX
    };
    let locals = locals_w!(frame).as_slice();
    let stack = (0..depth)
        .map(|index| {
            let value = locals.get(index).copied().unwrap_or(pyre_object::PY_NULL);
            format!("{index}:{:#x}", value as usize)
        })
        .collect::<Vec<_>>()
        .join(", ");
    // Through the seam, not `eprintln!`: under sandbox the interpreter reaches
    // fd 2 only via `ops::write`, and the compile-out fence rejects a direct
    // `std::io::_eprint` here.
    crate::host_seam::emit_stderr(
        format!(
            "[reraise] code={code_name} oparg={oparg} lasti={last_instr} op={opcode} \
             base={stack_base} depth={depth} tos={:#x} gc_owned={owned} tid={tid} slots=[{stack}]\n",
            w_exc as usize,
        )
        .as_bytes(),
    );
}

pub fn capture_pyframe_root_area() -> *const () {
    PYFRAME_ROOT_AREA.with(|area| area as *const _ as *const ())
}

/// Whether extra-area may field-walk `frame` as a stdalloc `PyFrame`.
///
/// Only the header-prefixed `std::alloc` fallback (`type_id == 0`) is walked
/// here. A collector-owned `PyFrame` (`PYFRAME_GC_TYPE_ID`) or `JitVirtualRef`
/// has already been exposed through the slot visitor; its type tracer owns
/// the interior edges. `raw_chain_next_frame` uses the same `type_id == 0`
/// test to stop the chain (`virtualref.py is_virtual_ref`). Reading the
/// header is safe for the fallback because it deliberately carries a zeroed
/// `GcHeader` too (`alloc_fixed_array_with_header`'s frame counterpart in
/// `pyframe.rs`).
#[inline]
unsafe fn is_stdalloc_fallback_pyframe(frame: *mut PyFrame) -> bool {
    if frame.is_null() {
        return false;
    }
    unsafe { (*majit_gc::header::header_of(frame as usize)).type_id() == 0 }
}

/// Enrolled `PyCode.w_globals` / debugdata mappings for a collector-owned
/// `PyFrame`. `get_w_globals` reads those slots, and an old GC frame is not
/// field-walked during a minor unless it is remembered — the extra-area
/// `CURRENT_FRAME` root (or a vref's `forced` frame) is the edge that
/// names them.
unsafe fn walk_gc_pyframe_enrolled_globals(
    frame: *mut PyFrame,
    visitor: &mut dyn FnMut(&mut majit_ir::GcRef),
) {
    if frame.is_null() {
        return;
    }
    unsafe {
        let pycode_slot = &mut (*frame).pycode as *mut *const ();
        visitor(&mut *(pycode_slot as *mut majit_ir::GcRef));
        if !(*frame).debugdata.is_null()
            && pyre_object::gc_hook::try_gc_owns_object(
                (*frame).debugdata as pyre_object::gc_hook::GCREF,
            )
        {
            let debugdata_slot =
                &mut (*frame).debugdata as *mut *mut crate::pyframe::FrameDebugData;
            visitor(&mut *(debugdata_slot as *mut majit_ir::GcRef));
        }
        // Snapshot the (possibly forwarded) words, then drop `frame` before
        // `walk_enrolled_code_roots`. That call is opaque to the reachability
        // scan; a live `*mut PyFrame` across it is a `frames_unresolved_calls`
        // row (`gc-root-reachability` frame scan).
        let pycode = (*frame).pycode;
        let debugdata = (*frame).debugdata;
        if !pycode.is_null() {
            walk_enrolled_code_roots(pycode as PyObjectRef, visitor);
        }
        if !debugdata.is_null() {
            let d = &mut *debugdata;
            visitor(&mut *(&mut d.w_globals as *mut PyObjectRef as *mut majit_ir::GcRef));
            visitor(&mut *(&mut d.w_locals as *mut PyObjectRef as *mut majit_ir::GcRef));
        }
    }
}

/// Continue only through the non-GC fallback frame chain.
///
/// A managed `PyFrame` or `JitVirtualRef` has already been exposed through the
/// slot visitor.  Its own type tracer owns the next edge; dereferencing it in
/// the root phase would run ahead of the collector's gray/remembered-set walk.
#[inline]
unsafe fn raw_chain_next_frame(f_backref: *mut PyFrame) -> *mut PyFrame {
    if f_backref.is_null() {
        return std::ptr::null_mut();
    }
    unsafe {
        if (*majit_gc::header::header_of(f_backref as usize)).type_id() == 0 {
            f_backref
        } else {
            std::ptr::null_mut()
        }
    }
}

/// Forward the frame named by a `JitVirtualRef` stored in a frame-shaped slot.
///
/// Frame backrefs and `executioncontext.rs`'s `vref_referent` both allow such a slot to
/// hold a vref in place of a `*mut PyFrame`. Its leading word is the
/// `JIT_VIRTUAL_REF_VTABLE` magic, not a PyObject `ob_type`, so callers must
/// skip PyObject-shaped walks when this returns true. The vref is old-gen and
/// non-moving, but its `forced` frame may be young.
/// `virtualref.py is_virtual_ref(gcref)` supplies the predicate.
#[inline]
unsafe fn forward_virtual_ref_forced(
    value: pyre_object::gc_hook::GCREF,
    visitor: &mut dyn FnMut(&mut majit_ir::GcRef),
) -> bool {
    unsafe {
        if !majit_metainterp::virtualref::ptr_is_virtual_ref(value) {
            return false;
        }
        let vref = value as *mut majit_metainterp::virtualref::JitVirtualRef;
        visitor(&mut *(&mut (*vref).forced as *mut GCREF as *mut majit_ir::GcRef));
        true
    }
}

/// Visit one `locals_cells_stack_w` slot as a GC root.
///
/// A slot holding a `JitVirtualRef` must skip the PyObject-shaped raw walks:
/// its leading word is the vtable magic rather than an `ob_type`.
unsafe fn walk_frame_value_slot(
    slot_ptr: *mut majit_ir::GcRef,
    visitor: &mut dyn FnMut(&mut majit_ir::GcRef),
) {
    // SAFETY: `slot_ptr` points to live `GcRef` storage whose allocation
    // outlives this walk. The visitor reads, conditionally forwards, and
    // stores back a `GcRef` (same layout as `*mut PyObject`).
    let _label = majit_gc::shadow_stack::extra_area_scope("pyframe.locals");
    visitor(unsafe { &mut *slot_ptr });
    // A caught exception bound to a local (`except X as e`) is
    // `malloc_typed`-immortal, so the visitor above is a no-op
    // for it and its GC-managed children (`args_w`, `w_errno`,
    // …) are never traced. Forward them in place. Read the slot
    // AFTER the visitor so a relocated value is the live one.
    unsafe {
        let value = (*slot_ptr).0 as PyObjectRef;
        if forward_virtual_ref_forced(value as pyre_object::gc_hook::GCREF, visitor) {
            return;
        }
        walk_raw_exception_roots(value, visitor);
        walk_raw_immortal_roots(value, visitor);
    }
}

/// How much of `locals_cells_stack_w` is reachable state.
///
/// `valuestackdepth` is an absolute index that starts at `stack_base()`
/// (`pyframe.rs`) and `pop` refuses to go below it, so for a running
/// frame it already covers the locals/cells prefix. `PyFrame::descr_clear`
/// is the one writer that breaks that: it rebinds every cell slot to a fresh
/// `w_cell_new` and then sets `valuestackdepth = 0`. Clamping to the raw
/// depth would walk zero slots for such a frame and drop cells that the
/// array still points at, so the prefix is the floor. The array is
/// `PY_NULL`-filled at allocation, so widening never reads uninitialised
/// slots.
unsafe fn walk_depth(f: &PyFrame, arr: &FixedObjectArray) -> usize {
    f.valuestackdepth.max(f.stack_base()).min(arr.len())
}

/// The module dicts one [`walk_pyframe_roots_area`] pass has already walked.
///
/// A frame chain names the same globals dict once per frame from that module,
/// and every frame on it names the same builtins dict, so the per-frame cell
/// walk ran over the same storage as many times as there were frames.  Upstream
/// reaches an object once per collection because `_collect_obj` sets VISITED
/// before pushing it (incminimark.py); these dicts carry no such
/// mark of their own — a Box-immortal one has no GC header at all — so the
/// pass carries the marks itself.
///
/// The window is fixed because the walk must not allocate: a frame chain names
/// a handful of distinct module dicts, and past the window every further one is
/// walked again, which is what every one of them got before.
struct WalkedModuleDicts {
    seen: [usize; Self::CAPACITY],
    len: usize,
}

impl WalkedModuleDicts {
    /// Above the number of loaded modules a frame chain can name, so the
    /// degradation past it stays theoretical: an interpreter with 184 modules
    /// imported still puts every distinct globals dict a stack can reach
    /// inside one 1 KB stack array.
    const CAPACITY: usize = 128;

    fn new() -> Self {
        Self {
            seen: [0; Self::CAPACITY],
            len: 0,
        }
    }

    /// Whether `w_dict` still needs walking on this pass, recording it if so.
    fn claim(&mut self, w_dict: PyObjectRef) -> bool {
        let addr = w_dict as usize;
        if addr == 0 || self.seen[..self.len].contains(&addr) {
            return false;
        }
        if self.len < Self::CAPACITY {
            self.seen[self.len] = addr;
            self.len += 1;
        }
        true
    }
}

/// Walk one captured thread's active frame and interpreter root state.
///
/// # Safety
/// `data` must come from [`capture_pyframe_root_area`], and the owning thread
/// must be quiesced.
pub unsafe fn walk_pyframe_roots_area(
    data: *const (),
    visitor: &mut dyn FnMut(&mut majit_ir::GcRef),
) {
    let area = unsafe { &*(data as *const PyFrameRootArea) };
    // These are genuinely thread-local exception carriers, but every stopped
    // mutator's carrier must be visited during free-threaded collection.
    // PyPy reaches the equivalent values through each ExecutionContext /
    // thread state; keeping them in this registered per-mutator root area
    // preserves that ownership instead of resolving TLS on only the thread
    // which happened to initiate collection.
    unsafe {
        {
            let _exc = majit_gc::shadow_stack::extra_area_scope("pyframe.exc_fields");
            walk_in_flight_exception_area(area.in_flight_exception, visitor);
            walk_raw_exception_cell_area(area.bh_last_exception, visitor);
            walk_raw_exception_cell_area(area.guard_exception, visitor);
            walk_raw_exception_cell_area(area.jit_pending_exception, visitor);
        }
        crate::call::walk_pending_call_error_area(area.pending_call_error, visitor);
    }
    // incminimark.py:339-355 prebuilt-object scanning parity: a minor
    // collection scans an old/prebuilt object only when the write barrier
    // recorded a store into it since the previous minor collection
    // (`old_objects_pointing_to_young`); a major collection always traces
    // `prebuilt_root_objects`.  The Box-immortal structures walked below
    // (method caches, function fields) are pyre's prebuilt family; their
    // mutation helpers set `mark_prebuilt_roots_dirty`, so a clean bit
    // during a minor collection means no young pointer can be inside and
    // the walks are skipped.  Live-frame slots are real stack roots and
    // are always walked.
    let is_minor = majit_gc::shadow_stack::extra_root_walk_kind()
        == majit_gc::shadow_stack::ExtraRootWalkKind::Minor;
    let scan_prebuilt = !is_minor
        || pyre_object::gc_roots::prebuilt_roots_dirty()
        || !gc_prebuilt_remember_enabled();
    let cf = unsafe { &*area.current_frame };
    // Kept across the whole frame loop: the dicts it names repeat, the walk
    // does not have to.  Not shared with `walk_import_roots_area` below, whose
    // `forward` visits strictly more per slot.
    let mut walked_module_dicts = WalkedModuleDicts::new();
    {
        // Forward `CURRENT_FRAME` itself: when the top frame is a
        // nursery-allocated `PyFrame`
        // (`emit_new_pyframe_inline_self_recursive`) the visitor copies
        // it to the survivor space and rewrites the cell to the new
        // address. For `std::alloc`-backed frames the visitor's
        // `is_nursery_object_start` guard short-circuits, leaving the
        // pointer untouched. `Cell::as_ptr()` exposes the storage
        // address; `*mut PyFrame` and `GcRef` share the `usize` repr
        // (`GcRef` is `#[repr(transparent)]`).
        //
        // SAFETY: `CURRENT_FRAME`'s storage is a thread-local `Cell`
        // that outlives this walker. We hold the with-borrow `cf` for
        // the duration of the visit so no other code mutates the cell.
        let cf_slot_ptr = cf.as_ptr() as *mut majit_ir::GcRef;
        visitor(unsafe { &mut *cf_slot_ptr });
        // Saved previous-frame / previous-ec-topframe roots now live on
        // `majit_gc::shadow_stack` (pushed by `push_current_frame_previous_root`)
        // and are forwarded by the GC's root walker; no extra visit here.

        let mut frame = cf.get();
        // ThreadLocalReference analog: visit the TLS `LAST_EXEC_CTX` cell as
        // a GCREF. Field tracing lives on [`crate::executioncontext_custom_trace`].
        visitor(unsafe { &mut *(area.last_exec_ctx as *mut majit_ir::GcRef) });
        while !frame.is_null() {
            // `CURRENT_FRAME` is a frame-shaped slot: it can hold a
            // `JitVirtualRef` in place of a `*mut PyFrame` (`virtualref.py
            // is_virtual_ref`). Forward `forced` and stop — the vref is
            // 24 bytes, and the stdalloc field walk below would read
            // `f_backref` at `PYFRAME_F_BACKREF_OFFSET` past that object.
            if unsafe { forward_virtual_ref_forced(frame as pyre_object::gc_hook::GCREF, visitor) }
            {
                // The slot visitor forwarded `vref.forced`. The forced
                // frame may be old; name the same enrolled globals the
                // GC-frame branch walks so `get_w_globals` does not read
                // a from-space module dict (`pyopcode.py IMPORT_NAME`).
                unsafe {
                    let vref = frame as *mut majit_metainterp::virtualref::JitVirtualRef;
                    let forced = (*vref).forced as *mut PyFrame;
                    // `forced` may be a sentinel (`0x1000` in the unit
                    // test) or another non-heap word. Read the header
                    // only after the collector claims the address.
                    if pyre_object::gc_hook::try_gc_owns_object(
                        forced as pyre_object::gc_hook::GCREF,
                    ) && !majit_metainterp::virtualref::ptr_is_virtual_ref(
                        forced as pyre_object::gc_hook::GCREF,
                    ) && (*majit_gc::header::header_of(forced as usize)).type_id()
                        == crate::pyframe::PYFRAME_GC_TYPE_ID
                    {
                        walk_gc_pyframe_enrolled_globals(forced, visitor);
                    }
                }
                break;
            }
            // A collector-owned PyFrame or any other non-zero type_id was
            // exposed by the CURRENT_FRAME slot (or by the preceding raw
            // frame's f_backref slot). Stop the stdalloc field walk here so
            // the type tracer owns the rest of the interiors. An old GC
            // frame is not entered during a minor unless it sits on the
            // remembered set, and `get_w_globals` reads `pycode.w_globals`
            // when the debug payload has no override — the same enrolled
            // code / debugdata slots the stdalloc walk names below.
            if unsafe { !is_stdalloc_fallback_pyframe(frame) } {
                unsafe { walk_gc_pyframe_enrolled_globals(frame, visitor) };
                break;
            }
            let _stdalloc = majit_gc::shadow_stack::extra_area_scope("pyframe.stdalloc");
            // SAFETY: PyFrame pointers on the f_backref chain are valid
            // for the duration of the enclosing `execute_frame` call. A
            // minor collection is always synchronous with respect to the
            // interpreter thread, so frames cannot be dropped mid-walk.
            //
            // The walk covers `[0, walk_depth)` — the locals/cells prefix
            // plus the live operand stack. Slots above it are popped
            // capacity, not roots. Non-ref slots are filtered by
            // `is_nursery_object_start` inside the collector, so a slot
            // holding a non-object word is harmless for the bump-pointer
            // nursery.
            //
            // Only a header-prefixed stdalloc frame reaches this branch.
            // Collector-owned frames stop above and are traced from the
            // survivor/old object by `pyframe_object_custom_trace`.
            let (arr_ptr, depth, next_frame) = unsafe {
                let f_back_slot = &mut (*(frame)).f_backref as *mut *mut PyFrame;
                visitor(&mut *(f_back_slot as *mut majit_ir::GcRef));
                // A direct raw-frame backref can continue the fallback chain.
                // A managed PyFrame or JitVirtualRef stops it: the collector's
                // type tracer follows that object's interior edges later.

                // pyframe.py:102 `self.pycode` — the running code object.
                // Visited as a root so a code object reachable only via
                // `frame.pycode` (e.g. `exec`'d code with no owning
                // Function) stays alive now that code objects are GC-managed.
                let pycode_slot = &mut (*(frame)).pycode as *mut *const ();
                visitor(&mut *(pycode_slot as *mut majit_ir::GcRef));
                // Forward the running code object's cached globals dict.  For
                // `exec`'d code with a movable (non-module) globals dict and no
                // owning Function, this frame is the only root that reaches it.
                walk_raw_code_roots((*(frame)).pycode as PyObjectRef, visitor);

                // PyFrame is normally a GC object in PyPy, so its GCREF
                // fields are traced before consumers dereference them.
                // pyre also has stdalloc-backed frames, so the frame root
                // walker must expose those fields explicitly.
                let locals_slot =
                    &mut (*(frame)).locals_cells_stack_w as *mut *mut pyre_object::FixedObjectArray;
                visitor(&mut *(locals_slot as *mut majit_ir::GcRef));
                // Strong edge to the `f_generator_wref` WEAKREF box
                // (`initialize_as_generator`), which must stay alive; the
                // collector invalidates its `weakptr` on its own.
                let generator_slot = &mut (*(frame)).f_generator_wref as *mut PyObjectRef;
                visitor(&mut *(generator_slot as *mut majit_ir::GcRef));
                let yielding_slot = &mut (*(frame)).w_yielding_from as *mut PyObjectRef;
                visitor(&mut *(yielding_slot as *mut majit_ir::GcRef));
                // The field is unset except on honored frames; `get_builtin`
                // falls back to `space.builtin` when it is unset.  The field
                // is still a GCREF slot the walker must forward.
                let w_builtin_slot = &mut (*(frame)).w_builtin as *mut PyObjectRef;
                visitor(&mut *(w_builtin_slot as *mut majit_ir::GcRef));
                let w_builtin = (*frame).w_builtin;
                if !w_builtin.is_null() && pyre_object::is_module(w_builtin) {
                    // Grey the live frame's builtin dict through the module
                    // field. An immortal module is traced through
                    // `prebuilt_root_objects`; this stack-root visit covers
                    // the same `w_dict` slot for the executing frame.
                    let w_dict_slot = &mut (*(w_builtin as *mut pyre_object::module::Module)).w_dict
                        as *mut PyObjectRef;
                    visitor(&mut *(w_dict_slot as *mut majit_ir::GcRef));
                }
                // pyframe.py `FrameDebugData.w_globals` / `w_locals`: only a
                // code/globals identity mismatch stores globals on the frame.
                // The common globals edge is reached through `pycode` above.
                // Both debug mappings must be forwarded before use.
                // `debugdata.w_locals` (the frame's locals
                // mapping object) and `w_f_trace` carry GCREFs that survive
                // the frame; forward both slots.  The locals mapping holds its
                // own bindings (module globals, class namespace, function
                // `locals()` dict, or an `exec` mapping), so forwarding the
                // object pointer keeps the whole namespace reachable.
                if !(*frame).debugdata.is_null() {
                    if pyre_object::gc_hook::try_gc_owns_object(
                        (*frame).debugdata as pyre_object::gc_hook::GCREF,
                    ) {
                        let debugdata_slot =
                            &mut (*frame).debugdata as *mut *mut crate::pyframe::FrameDebugData;
                        visitor(&mut *(debugdata_slot as *mut majit_ir::GcRef));
                    }
                    let d = &mut *(*frame).debugdata;
                    let w_globals_slot = &mut d.w_globals as *mut PyObjectRef;
                    visitor(&mut *(w_globals_slot as *mut majit_ir::GcRef));
                    let w_locals_slot = &mut d.w_locals as *mut PyObjectRef;
                    visitor(&mut *(w_locals_slot as *mut majit_ir::GcRef));
                    let w_extra_locals_slot = &mut d.w_extra_locals as *mut PyObjectRef;
                    visitor(&mut *(w_extra_locals_slot as *mut majit_ir::GcRef));
                    let w_f_trace_slot = &mut d.w_f_trace as *mut PyObjectRef;
                    visitor(&mut *(w_f_trace_slot as *mut majit_ir::GcRef));
                    let hidden_operationerr_slot = &mut d.hidden_operationerr as *mut PyObjectRef;
                    visitor(&mut *(hidden_operationerr_slot as *mut majit_ir::GcRef));
                }
                let live_obj = (*frame).get_w_globals();
                // For a W_ModuleDictObject the LOAD_GLOBAL read path consults the
                // authoritative `dstorage` cell map / `object_storage` /
                // strategy caches. Forward those movable
                // values here so a relocated global is not read back stale.
                // No-op for non-module dicts.  The picked builtin Module's
                // dict is consulted on a globals miss (`_load_global`
                // fallback), so forward it too.
                if scan_prebuilt {
                    let mut forward = |slot: &mut PyObjectRef| {
                        visitor(&mut *(slot as *mut PyObjectRef as *mut majit_ir::GcRef));
                        walk_raw_function_roots(*slot, visitor);
                    };
                    if walked_module_dicts.claim(live_obj) {
                        pyre_object::dictmultiobject::w_module_dict_walk_gc_cells(
                            live_obj,
                            &mut forward,
                        );
                    }
                    let w_builtin = (*frame).w_builtin;
                    if !w_builtin.is_null() && pyre_object::is_module(w_builtin) {
                        let w_builtin_dict = pyre_object::w_module_get_w_dict(w_builtin);
                        if walked_module_dicts.claim(w_builtin_dict) {
                            pyre_object::dictmultiobject::w_module_dict_walk_gc_cells(
                                w_builtin_dict,
                                &mut forward,
                            );
                        }
                    }
                }
                let f = &*frame;
                let next_frame = raw_chain_next_frame((*frame).f_backref);
                if f.locals_cells_stack_w.is_null() {
                    (std::ptr::null_mut::<PyObjectRef>(), 0, next_frame)
                } else {
                    let arr = &*f.locals_cells_stack_w;
                    (
                        arr.items_ptr() as *mut PyObjectRef,
                        walk_depth(f, arr),
                        next_frame,
                    )
                }
            };
            if !arr_ptr.is_null() && depth > 0 {
                for i in 0..depth {
                    let slot_ptr = unsafe { arr_ptr.add(i) } as *mut majit_ir::GcRef;
                    unsafe { walk_frame_value_slot(slot_ptr, visitor) };
                }
            }
            frame = next_frame;
        }
        // Per-mutator import area: `SYS_ARGV_PENDING` between
        // `set_sys_argv` and `take_pending_sys_argv`. Immortal modules
        // are traced through `prebuilt_root_objects`.
        if scan_prebuilt {
            unsafe {
                let mut forward = |slot: &mut PyObjectRef| {
                    visitor(&mut *(slot as *mut PyObjectRef as *mut majit_ir::GcRef));
                    walk_raw_function_roots(*slot, visitor);
                    // getset descriptors are Box-immortal (custom trace never
                    // fires), so their collectable `fget`/`fset`/`fdel`
                    // functions must be marked reachable here or the getter
                    // dangles after a collection.
                    walk_raw_getset_roots(*slot, visitor);
                    walk_raw_wrapped_function_roots(*slot, visitor);
                };
                crate::importing::walk_import_roots_area(area.import_roots, &mut forward);
                // A pre-hook code object's `w_globals` and `_mapdict_caches`
                // enrol through the write barrier (`remember_young_pointer`).
            }
        }
    }
}

/// The interpreter's process-global off-GC slots, as one root source.
///
/// Frame roots are not here: `PyFrame.locals_cells_stack_w` and the
/// thread-local exception carriers ride the per-mutator `PyFrameRootArea`
/// (`walk_pyframe_root_area`), which reaches every registered thread rather
/// than only the collecting one. What is left is genuinely process-global —
/// app-level interphook handles, the `threading` module's own roots, and the
/// faulthandler's — so it registers once for the process.
fn walk_interpreter_global_roots(visitor: &mut dyn FnMut(&mut majit_ir::GcRef)) {
    walk_global_prebuilt_roots(visitor);
    #[cfg(all(
        feature = "cpyext",
        not(feature = "sandbox"),
        any(target_os = "macos", target_os = "linux")
    ))]
    {
        // The cast reinterprets a mirror's link slot as a GC reference in
        // place, so the two spellings of a machine word have to stay
        // interchangeable for the forwarding write to land on the slot.
        const _: () = assert!(
            std::mem::size_of::<PyObjectRef>() == std::mem::size_of::<majit_ir::GcRef>()
                && std::mem::align_of::<PyObjectRef>() == std::mem::align_of::<majit_ir::GcRef>()
        );
        let mut forward = |slot: &mut PyObjectRef| {
            visitor(unsafe { &mut *(slot as *mut PyObjectRef as *mut majit_ir::GcRef) });
        };
        crate::cpyext::walk_gc_roots(&mut forward);
    }
    crate::executioncontext::walk_space_user_del_action_roots(visitor);
    crate::module::signal::interp_signal::walk_check_signal_action_roots(visitor);
    crate::module::sys::vm::walk_monitoring_tool_roots(visitor);
    crate::module::thread::walk_thread_roots(visitor);
    #[cfg(all(not(target_arch = "wasm32"), not(feature = "sandbox")))]
    crate::module::faulthandler::handler::walk_faulthandler_roots(visitor);
    if let Some(hooks) = crate::importing::optional_module_hooks() {
        (hooks.walk_global_roots)(visitor);
    }
}

/// Install the interpreter's process-global GC root walker with the majit-gc
/// collector.
///
/// Called once at process startup from the JIT driver / pyrex main.
/// Stored in a process-global fn-pointer cell (#396); calling again with
/// the same fn pointer is idempotent.
pub fn register_interpreter_global_root_walker() {
    majit_gc::shadow_stack::register_extra_root_walker(
        walk_interpreter_global_roots,
        "interpreter_global_roots",
    );
}

thread_local! {
    /// The exception currently being raised / propagated up the Rust call
    /// stack. Between the raising frame's `record_application_traceback` and
    /// the frame that finally catches it, the exception is held only in the
    /// Rust `PyError` value in flight — not on any frame's value stack or in
    /// `ec.sys_exc_value` yet. The instance is a nursery object
    /// (`alloc_exception_nursery`), so a minor collection moves it and a
    /// dispatch-loop safepoint would drop an unrooted traceback chain.
    /// Mirrors `tstate->current_exception`: keep the in-flight
    /// exception's traceback chain a GC root until the exception is caught.
    static IN_FLIGHT_EXCEPTION: Cell<PyObjectRef> = const { Cell::new(pyre_object::PY_NULL) };
}

/// Publish the exception now being raised / propagated so the GC root walker
/// keeps it (and its traceback chain) alive across a collection. Called from
/// `record_application_traceback`, the single chokepoint every raising frame
/// passes through.
///
/// Writes the runtime-mutable `IN_FLIGHT_EXCEPTION` thread-local, not a
/// build-time constant, so the JIT residualizes the call instead of tracing
/// into it (`@dont_look_inside`, the `gc_interp::at_outermost_activation`
/// shape). One single-word argument, `()` result, and it cannot raise.
#[majit_macros::dont_look_inside]
pub fn set_in_flight_exception(exc: PyObjectRef) {
    IN_FLIGHT_EXCEPTION.with(|c| c.set(exc));
}

unsafe fn walk_in_flight_exception_area(
    c: *const Cell<PyObjectRef>,
    visitor: &mut dyn FnMut(&mut majit_ir::GcRef),
) {
    let c = unsafe { &*c };
    let exc = c.get();
    if exc.is_null() {
        return;
    }
    // Forward the exception OBJECT slot itself. A nursery exception
    // (`w_exception_new_empty` → `alloc_exception_nursery`) moves; the
    // collector rewrites this cell, then recurses into its slots.
    let slot = c.as_ptr();
    unsafe { visitor(&mut *(slot as *mut majit_ir::GcRef)) };
    // Off-GC fallback exceptions are malloc_typed, so explicitly trace their
    // raw GC-managed children after forwarding the carrier itself.
    let exc = unsafe { *(slot as *const PyObjectRef) };
    unsafe { walk_raw_exception_roots(exc, visitor) };
}

/// Forward one raw `i64` exception carrier cell and trace the exception's
/// GC-managed children. Shared by every such carrier
/// (`BH_LAST_EXC_VALUE`, `GUARD_EXC_VALUE`, `TL_JIT_PENDING_EXCEPTION`) so they
/// cannot drift.
pub(crate) unsafe fn walk_raw_exception_cell_area(
    c: *const Cell<i64>,
    visitor: &mut dyn FnMut(&mut majit_ir::GcRef),
) {
    let c = unsafe { &*c };
    if c.get() == 0 {
        return;
    }
    let slot = c.as_ptr();
    unsafe { visitor(&mut *(slot as *mut majit_ir::GcRef)) };
    let exc = c.get() as PyObjectRef;
    unsafe { walk_raw_exception_roots(exc, visitor) };
}

fn walk_global_prebuilt_roots(visitor: &mut dyn FnMut(&mut majit_ir::GcRef)) {
    // `reduce_protocol`'s app-level interphook handles are process-global
    // off-GC slots.  RPython stores them in the space's ordinary object graph;
    // expose the equivalent slots on every collection so both minor moves and
    // major marking preserve their functions and private globals namespace.
    crate::reduce_protocol::walk_handle_roots(visitor);
    // The aiter/anext app-level handles are the same off-GC-slot case.
    crate::async_operation::walk_handle_roots(visitor);
    crate::app_functional::walk_handle_roots(visitor);
    // These `space.fromcache` tables are off-GC slots; forward them on every
    // collection so a minor move updates the cached mapping pointers. They sit
    // with the ungated handle roots (not the gated prebuilt block) because each
    // is published lazily without `mark_prebuilt_roots_dirty`, so its possibly
    // young dicts must be forwarded on the first collection regardless of the
    // prebuilt-remember bit. `_compat_pickle`'s fix_imports tables reach this
    // block through `walk_prebuilt_slots` below.
    {
        let mut fwd = |slot: &mut PyObjectRef| {
            visitor(unsafe { &mut *(slot as *mut PyObjectRef as *mut majit_ir::GcRef) });
        };
        // `space.fromcache(AuditHolder)`'s hooks are installed by running app
        // code, so a hook callable is young when it lands and cannot wait for
        // the prebuilt-roots scan below.
        crate::module::sys::vm::walk_audit_hooks_gc(&mut fwd);
        // `space.fromcache(CodecState)` publishes a young list and two young
        // dicts on first use and marks no prebuilt-roots dirty bit, so it
        // belongs with these two rather than behind the gate below.
        crate::module::_codecs::walk_codec_state_gc(&mut fwd);
        // `ast.get(space)`'s node types are the same shape: published on the
        // first `_ast` import without a dirty bit, and the only owner of the
        // classes between one `_ast` module dict and the next.
        crate::module::_ast::moduledef::walk_ast_state_gc(&mut fwd);
        // The exception accessor table is built on the first exception
        // class, and an accessor whose class has not installed it yet is
        // owned by nothing else.
        crate::builtins::walk_exception_getset_roots(&mut fwd);
        if let Some(hooks) = crate::importing::optional_module_hooks() {
            (hooks.walk_prebuilt_slots)(&mut fwd);
        }
    }
    let is_minor = majit_gc::shadow_stack::extra_root_walk_kind()
        == majit_gc::shadow_stack::ExtraRootWalkKind::Minor;
    let scan_prebuilt = !is_minor
        || pyre_object::gc_roots::prebuilt_roots_dirty()
        || !gc_prebuilt_remember_enabled();
    // incminimark.py collect_roots_in_nursery walks static pointers in
    // prebuilt non-gc structures on every minor. TypeDef.rawdict slots
    // are that family; visit_prebuilt_declaration also walks the raw
    // interiors of a malloc_typed value, covering interp2app._code.
    unsafe {
        let mut forward_declaration = |slot: &mut PyObjectRef| {
            visit_prebuilt_declaration(slot, visitor, true);
        };
        pyre_object::typedef::walk_typedef_roots(&mut forward_declaration);
    }
    if !scan_prebuilt {
        return;
    }
    unsafe {
        {
            let mut forward_declaration = |slot: &mut PyObjectRef| {
                visit_prebuilt_declaration(slot, visitor, true);
            };
            // Native Cache.content and TypeDef.rawdict have the same strong
            // GC reachability as their host dictionaries in PyPy.
            crate::baseobjspace::walk_object_space_cache_roots(&mut forward_declaration);
        }
        // `typeobject.py MethodCache` is one GC object. A fill write-barriers
        // that object; this walk names it once. Its trace visits the slots.
        {
            let mut forward_cache = |slot: &mut PyObjectRef| {
                visitor(unsafe { &mut *(slot as *mut PyObjectRef as *mut majit_ir::GcRef) });
            };
            crate::baseobjspace::walk_method_cache_root(&mut forward_cache);
        }
        let mut forward = |slot: &mut PyObjectRef| {
            visit_prebuilt_declaration(slot, visitor, false);
        };
        // interp_posix.ApplevelForkCallbacks is another object-space cache.
        #[cfg(not(target_arch = "wasm32"))]
        crate::module::posix::interp_posix::walk_fork_callback_roots(&mut forward);
        // `space.sys.modules`, `w_default_importlib_import`, and
        // `space.builtin_modules` are process-owned prebuilt slots
        // (`SysModuleState` / `space`). Mutator stores into them take
        // `mark_prebuilt_roots_dirty`
        // (`incminimark.py remember_young_pointer_from_prebuilt`); this
        // gated walk visits those static slots once. Immortal modules
        // themselves are traced through `prebuilt_root_objects`.
        crate::importing::walk_process_import_roots(&mut forward);
        // `_warnings` State namespace is another process-owned raw copy of a
        // nursery-movable module dict (`space.fromcache(State)` analog).
        crate::module::_warnings::walk_state_ns(&mut forward);
    }
    if is_minor {
        pyre_object::gc_roots::clear_prebuilt_roots_dirty();
    }
}

/// Forward the GC slots a SUSPENDED generator's frame owns.
///
/// A suspended generator's frame is off the active `CURRENT_FRAME` /
/// `f_backref` chain that [`walk_pyframe_roots`] traverses, so its
/// locals/cells/valuestack and the generator's own slots are never
/// reached during root scanning.  The generator object's custom trace
/// (`pyre-jit` `generator_object_custom_trace`) calls this while marking
/// so the suspended frame's live references survive a collection.
///
/// Only the slots unique to the suspended frame are forwarded here.
/// The globals/builtin dict VALUES are not walked: a module dict is
/// reached through the owning module's `W_MODULE_GC_PTR_OFFSETS` (an
/// immortal module via `prebuilt_root_objects`), and a GC-managed `exec`
/// globals dict is reached transitively once its (forwarded) object
/// pointer is marked — its own trace walks the values.  This deliberately
/// avoids the globals-proxy / module-dict-cell walk that
/// [`walk_pyframe_roots`] performs during root scanning, keeping the
/// marking-phase visit to plain slot forwarding.
pub fn walk_suspended_generator_frame(
    frame: *mut PyFrame,
    visitor: &mut dyn FnMut(&mut majit_ir::GcRef),
) {
    if frame.is_null() {
        return;
    }
    unsafe {
        let pycode_slot = &mut (*frame).pycode as *mut *const ();
        visitor(&mut *(pycode_slot as *mut majit_ir::GcRef));

        // The locals/cells/valuestack array pointer, then each element
        // slot — walked exactly as the per-frame body of
        // `walk_pyframe_roots` (the array pointer plus the full
        // fixed-length payload).
        let locals_slot =
            &mut (*frame).locals_cells_stack_w as *mut *mut pyre_object::FixedObjectArray;
        visitor(&mut *(locals_slot as *mut majit_ir::GcRef));
        if !(*frame).locals_cells_stack_w.is_null() {
            let arr = &*(*frame).locals_cells_stack_w;
            let base = arr.items_ptr() as *mut PyObjectRef;
            let len = walk_depth(&*frame, arr);
            for i in 0..len {
                visitor(&mut *(base.add(i) as *mut majit_ir::GcRef));
            }
        }

        // Same strong edge as `walk_pyframe_roots`: the `f_generator_wref`
        // WEAKREF box.  Its `weakptr` is weak, so the frame does not keep
        // its generator alive; the collector invalidates the `weakptr`.
        let generator_slot = &mut (*frame).f_generator_wref as *mut PyObjectRef;
        visitor(&mut *(generator_slot as *mut majit_ir::GcRef));
        let yielding_slot = &mut (*frame).w_yielding_from as *mut PyObjectRef;
        visitor(&mut *(yielding_slot as *mut majit_ir::GcRef));

        // Forward the builtin object pointer. The common globals object is
        // reached through `pycode`; the rare override is in debugdata below.
        let w_builtin_slot = &mut (*frame).w_builtin as *mut PyObjectRef;
        visitor(&mut *(w_builtin_slot as *mut majit_ir::GcRef));
        let w_builtin = (*frame).w_builtin;
        if !w_builtin.is_null() && pyre_object::is_module(w_builtin) {
            let w_dict_slot =
                &mut (*(w_builtin as *mut pyre_object::module::Module)).w_dict as *mut PyObjectRef;
            visitor(&mut *(w_dict_slot as *mut majit_ir::GcRef));
        }

        if !(*frame).debugdata.is_null() {
            if pyre_object::gc_hook::try_gc_owns_object(
                (*frame).debugdata as pyre_object::gc_hook::GCREF,
            ) {
                let debugdata_slot =
                    &mut (*frame).debugdata as *mut *mut crate::pyframe::FrameDebugData;
                visitor(&mut *(debugdata_slot as *mut majit_ir::GcRef));
            }
            let d = &mut *(*frame).debugdata;
            let w_globals_slot = &mut d.w_globals as *mut PyObjectRef;
            visitor(&mut *(w_globals_slot as *mut majit_ir::GcRef));
            let w_locals_slot = &mut d.w_locals as *mut PyObjectRef;
            visitor(&mut *(w_locals_slot as *mut majit_ir::GcRef));
            let w_extra_locals_slot = &mut d.w_extra_locals as *mut PyObjectRef;
            visitor(&mut *(w_extra_locals_slot as *mut majit_ir::GcRef));
            let w_f_trace_slot = &mut d.w_f_trace as *mut PyObjectRef;
            visitor(&mut *(w_f_trace_slot as *mut majit_ir::GcRef));
            let hidden_operationerr_slot = &mut d.hidden_operationerr as *mut PyObjectRef;
            visitor(&mut *(hidden_operationerr_slot as *mut majit_ir::GcRef));
        }
    }
}

/// Flat TLS read of the per-thread `CURRENT_EXCEPTION` slot.
///
/// `dont_look_inside` keeps the codewriter from following into the
/// `LocalKey::with` closure (no extractable graph); calls classify
/// `Residual` against the fnaddr registered in `jit_trace_fnaddrs()`,
/// mirroring the trace-side `get_current_exception_fn` cpu helper
/// binding (`codewriter.rs PlainCannotRaiseNoHeap`).
#[majit_macros::dont_look_inside]
pub fn get_current_exception() -> PyObjectRef {
    let ec = crate::call::getexecutioncontext();
    if ec.is_null() {
        return PY_NULL;
    }
    unsafe { (*ec).sys_exc_value() }
}

/// `executioncontext.py sys_exc_info` — return the topmost handled
/// exception, including one parked on the running generator/coroutine chain.
/// The bytecode PUSH_EXC_INFO machinery deliberately continues to use
/// [`get_current_exception`] for the direct EC slot; app-level `sys.exception`
/// and bare raise use this logical view instead.
///
/// No `dont_look_inside`: the thread-local read this reaches is already
/// isolated behind [`crate::call::take_last_exec_ctx`]'s own residual, so the
/// rest of the body — the `sys_exc_value` slot read and the generator-chain
/// walk — is an ordinary graph the write analyzer can see.  That visibility is
/// load-bearing, not cosmetic: a graph-less callee contributes an EMPTY
/// read/write set (`collect_readwrite_effects`), and an empty set lets the
/// heap optimizer dead-store-eliminate the balanced `sys_exc_value`
/// save/restore this read sits between, which returns the pre-handler slot
/// instead of the handled exception.
pub fn get_sys_exception() -> PyObjectRef {
    let ec = crate::call::getexecutioncontext();
    if ec.is_null() {
        return PY_NULL;
    }
    unsafe { (*ec).sys_exc_info() }
}

/// Flat TLS write of the per-thread `CURRENT_EXCEPTION` slot — same
/// residual-leaf contract as [`get_current_exception`].
#[majit_macros::dont_look_inside]
pub fn set_current_exception(exc: PyObjectRef) {
    let ec = crate::call::getexecutioncontext() as *mut PyExecutionContext;
    if ec.is_null() {
        return;
    }
    unsafe {
        (*ec).set_sys_exc_info(exc);
    }
}

/// The value `PUSH_EXC_INFO` saves below the caught exception: the exception
/// being handled, or `space.w_None` when there is none.
pub fn current_exception_or_none() -> PyObjectRef {
    let prev = get_current_exception();
    if prev.is_null() {
        pyre_object::w_none()
    } else {
        prev
    }
}

/// `PyFrame._restore_exc_info`: reinstate the value `PUSH_EXC_INFO` saved,
/// as `ExecutionContext.set_sys_exc_info3` does — `None` means no exception
/// was being handled.  A null slot means the same.
pub fn restore_exc_info(w_prev: PyObjectRef) {
    let exc = if !w_prev.is_null() && unsafe { pyre_object::is_none(w_prev) } {
        PY_NULL
    } else {
        w_prev
    };
    set_current_exception(exc);
}

/// `pyopcode.py:764-766` — `raise Class` instantiates the class, and
/// `normalize_exception` then validates the result.  `space.call_function`
/// propagates the constructor's own error in RPython; pyre's returns
/// `PY_NULL` with the error parked in the pending-call slot, so an unchecked
/// null would both lose that error and report the raise as
/// "exceptions must derive from BaseException".
///
/// # Safety
/// `w_type` must be a live exception class (`exception_is_valid_obj_as_class_w`).
/// Word ABI for `RAISE_VARARGS 1` after the operand is on the stack.
/// Returns the exception instance (or null). Portal interpret must not
/// residual-call `take_call_error` (`Option<PyError>` is two words).
#[inline(never)]
#[majit_macros::dont_look_inside]
pub extern "C" fn raise_prepared_exc(w_value: PyObjectRef) -> PyObjectRef {
    unsafe { raise_prepared_exc_obj(w_value) }
}

unsafe fn raise_prepared_exc_obj(w_value: PyObjectRef) -> PyObjectRef {
    if crate::baseobjspace::exception_is_valid_obj_as_class_w(w_value) {
        match instantiate_raised_class(w_value) {
            Ok(result) => {
                if attach_raise_cause(result, None).is_err() {
                    return pyre_object::PY_NULL;
                }
                result
            }
            Err(err) => {
                crate::call::set_call_error(err);
                pyre_object::PY_NULL
            }
        }
    } else if pyre_object::is_exception(w_value) {
        if attach_raise_cause(w_value, None).is_err() {
            return pyre_object::PY_NULL;
        }
        w_value
    } else {
        pyre_object::PY_NULL
    }
}

unsafe fn instantiate_raised_class(mut w_type: PyObjectRef) -> Result<PyObjectRef, PyError> {
    // `pyopcode.py RAISE_VARARGS` keeps the exception class live across
    // `space.call_function` so the wrong-result diagnostic can still name it.
    let result = pyre_object::with_roots!(w_type => unsafe {
        crate::call_function(w_type, &[])
    });
    if result.is_null() {
        return Err(crate::call::take_call_error()
            .unwrap_or_else(|| PyError::type_error("exceptions must derive from BaseException")));
    }
    if !unsafe { pyre_object::is_exception(result) } {
        return Err(crate::error::exception_from_call_type_error(w_type, result));
    }
    Ok(result)
}

/// Runtime-assigned GC type id. Stamped at the absolute tail of
/// `pyre-jit::eval::build_gc` so no hardcoded / `#[pyre_class(type_id = N)]`
/// id moves (`AllVirtuals` uses the same tail rule).
pub static RAISE_CAUSE_GC_TYPE_ID: pyre_object::lltype::TypeIdCell =
    pyre_object::lltype::TypeIdCell::auto();

/// The `from` cause of a `raise X from Y`, after the class call, together with
/// the wording owed if it turns out not to name an exception.
///
/// Both fields are GC references, so this is a `GcStruct` (`GcType`) allocated
/// on the nursery. `Option<PyError>` is two words (`*mut PyObject` has no
/// niche), so TypeInfo walks it with a custom trace.
#[repr(C)]
pub struct RaiseCause {
    /// The object `__cause__` receives.  Null when there is no cause.
    pub w_cause: PyObjectRef,
    /// `Some` when `w_cause` came out of a constructor that did not answer an
    /// exception instance, holding the TypeError that names both the class and
    /// what it answered.
    ///
    /// It is formatted here rather than where it is raised because only this
    /// side still holds the class: the frame slot the cause came out of is
    /// cleared by the `pop`, and keeping the class and the answer alive across
    /// the raised value's own constructor would owe them both a root.  The
    /// formatting itself is on the error path only.
    pub invalid: Option<PyError>,
}

/// One-word GC handle to [`RaiseCause`]. `Option<RaiseCauseRef>` is a
/// nullable word (`NonNull` niche).
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct RaiseCauseRef(std::ptr::NonNull<RaiseCause>);

const _: () = assert!(std::mem::size_of::<Option<RaiseCauseRef>>() == std::mem::size_of::<usize>());

impl RaiseCauseRef {
    #[inline]
    pub fn as_pyobject_ref(self) -> PyObjectRef {
        self.0.as_ptr() as PyObjectRef
    }

    /// Rebuild a handle from a forwarded shadow-stack word.
    ///
    /// # Safety
    /// `ptr` is a live [`RaiseCause`] payload, or null is not passed.
    #[inline]
    pub unsafe fn from_pyobject_ref(ptr: PyObjectRef) -> Self {
        debug_assert!(!ptr.is_null());
        Self(unsafe { std::ptr::NonNull::new_unchecked(ptr as *mut RaiseCause) })
    }
}

impl std::ops::Deref for RaiseCauseRef {
    type Target = RaiseCause;
    fn deref(&self) -> &RaiseCause {
        unsafe { self.0.as_ref() }
    }
}

impl pyre_object::lltype::GcType for RaiseCause {
    fn type_id() -> u32 {
        RAISE_CAUSE_GC_TYPE_ID.get()
    }
    const SIZE: usize = std::mem::size_of::<RaiseCause>();
}

/// Visit `w_cause` and the `PyError` word inside `invalid`.
///
/// `Option<PyError>` is two words, so an offset list would walk the
/// Option discriminant.
pub unsafe fn raise_cause_trace(obj_addr: usize, f: &mut dyn FnMut(*mut majit_ir::GcRef)) {
    unsafe {
        let rc = obj_addr as *mut RaiseCause;
        f(std::ptr::addr_of_mut!((*rc).w_cause) as *mut majit_ir::GcRef);
        if let Some(err) = &mut (*rc).invalid {
            f(std::ptr::addr_of_mut!(err.0) as *mut majit_ir::GcRef);
        }
    }
}

fn alloc_raise_cause(w_cause: PyObjectRef, invalid: Option<PyError>) -> RaiseCauseRef {
    let invalid_word = invalid
        .as_ref()
        .map(|err| err.0.as_ptr())
        .unwrap_or(pyre_object::PY_NULL);
    let _roots = pyre_object::gc_roots::push_roots();
    let cause_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(w_cause);
    let invalid_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(invalid_word);
    let ptr = pyre_object::lltype::malloc_typed_managed(RaiseCause {
        w_cause: pyre_object::PY_NULL,
        invalid: None,
    });
    unsafe {
        (*ptr).w_cause = pyre_object::gc_roots::shadow_stack_get(cause_slot);
        let inv = pyre_object::gc_roots::shadow_stack_get(invalid_slot);
        if !inv.is_null() {
            (*ptr).invalid = Some(PyError::from_raw(inv));
        }
        pyre_object::gc_hook::try_gc_write_barrier_managed(ptr as pyre_object::gc_hook::GCREF);
    }
    RaiseCauseRef(unsafe { std::ptr::NonNull::new_unchecked(ptr) })
}

/// Shadow-stack slots [`RaiseCause::pin`] claimed.
pub struct RaiseCauseRoots {
    cause_slot: Option<usize>,
    invalid_slot: Option<usize>,
}

impl RaiseCause {
    /// `framework.py` `push_roots` / `pop_roots`: `w_cause` and the
    /// invalid `OperationError` (`PyError.message` rstr) stay live across
    /// `space.call_function` (`instantiate_raised_class`).
    pub fn pin(&mut self, roots: &pyre_object::gc_roots::RootScope) -> RaiseCauseRoots {
        let cause_slot = if !self.w_cause.is_null() {
            let slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = roots.pin_root(self.w_cause);
            Some(slot)
        } else {
            None
        };
        // `mem::replace` moves `Option<PyError>` out of `&mut self` without
        // `option::Option::as_mut` / `take`.
        let invalid = std::mem::replace(&mut self.invalid, None);
        let (invalid, invalid_slot) = match invalid {
            Some(mut err) => {
                let slot = err.pin(roots);
                (Some(err), Some(slot))
            }
            None => (None, None),
        };
        self.invalid = invalid;
        RaiseCauseRoots {
            cause_slot,
            invalid_slot,
        }
    }

    /// `pop_roots`: reload each livevar the pin published.
    pub fn reload(&mut self, roots: &pyre_object::gc_roots::RootScope, pinned: RaiseCauseRoots) {
        if let Some(slot) = pinned.cause_slot {
            self.w_cause = roots.get(slot);
        }
        let invalid = std::mem::replace(&mut self.invalid, None);
        self.invalid = match invalid {
            Some(mut err) => {
                if let Some(slot) = pinned.invalid_slot {
                    err.reload(roots, slot);
                }
                Some(err)
            }
            None => None,
        };
    }
}

/// Instantiate the `from` cause of a `raise X from Y` when it is an exception
/// class, and answer it unchanged otherwise.
///
/// The verdict is recorded but deliberately not raised here.
/// `pyopcode.py` instantiates and does nothing else; the check is
/// `error.py set_cause`, which runs after the raised value has been
/// popped and normalized.  Raising early lets `raise 5 from Cls` answer the
/// cause's TypeError where every implementation answers the raised value's
/// "exceptions must derive from BaseException".  [`attach_raise_cause`] is
/// where it is raised.
///
/// # TODO: inline back into RAISE_VARARGS
///
/// **Deviation.** RPython performs this inline inside `RAISE_VARARGS`
/// (`pypy/interpreter/pyopcode.py`, `space.call_function(w_cause)`
/// when `w_cause` is an exception class) without a named helper. Pyre
/// extracts the step into a standalone helper so the JIT raise BH path
/// (`pyre-jit/src/call_jit.rs`), the tracer (`pyre-jit-trace`) and the
/// interpreter raise path share one instantiation.
///
/// **When to fix.** When `bh_normalize_raise_varargs_with_frame` is removed or
/// rewritten — e.g. when the JIT BH path can dispatch the same inlined
/// `RAISE_VARARGS` sequence directly without a shared helper.
///
/// **How to fix.** Inline this body back into the `RAISE_VARARGS`
/// dispatch arm in `pyre-interpreter/src/pyopcode.rs` (mirroring
/// `pyopcode.py`), delete this standalone fn, and either route
/// the BH path through the inlined sequence or rewrite it to match
/// RPython's inline shape.
pub fn normalize_raise_cause(mut cause: PyObjectRef) -> Result<RaiseCauseRef, PyError> {
    if !unsafe { crate::baseobjspace::exception_is_valid_obj_as_class_w(cause) } {
        return Ok(alloc_raise_cause(cause, None));
    }
    // `space.call_function(w_cause)` propagates the constructor's own error;
    // pyre's answers `PY_NULL` with the error parked in the pending-call slot,
    // so an unchecked null would lose it and report the raise as having no
    // cause at all.
    // Same `RAISE_VARARGS` livevar as upstream's `w_cause`: the result-type
    // error below still reads the class after its constructor returned.
    let mut result = pyre_object::with_roots!(cause => unsafe {
        crate::call_function(cause, &[])
    });
    if result.is_null() {
        return Err(crate::call::take_call_error().unwrap_or_else(|| {
            PyError::type_error("exception causes must derive from BaseException")
        }));
    }
    // A constructor that answers something other than an exception instance
    // is wrong whatever it answered: `None` is not the `from None` spelling,
    // which never reaches this branch because `None` is not a class.
    let invalid = pyre_object::with_roots!(result, cause => {
        (!unsafe { pyre_object::is_exception(result) })
            .then(|| crate::error::exception_from_call_type_error(cause, result))
    });
    Ok(alloc_raise_cause(result, invalid))
}

pub fn attach_raise_cause(exc: PyObjectRef, cause: Option<RaiseCauseRef>) -> Result<(), PyError> {
    // `pypy/interpreter/pyopcode.py do_raise` /
    // `pypy/interpreter/executioncontext.py:325 _normalize_exception` —
    // when a `raise` runs while another exception is being handled,
    // chain the in-flight one as the new `__context__` so tracebacks
    // can show "During handling of the above exception, another
    // exception occurred:". Skip self-context to avoid the obvious
    // cycle (re-raising the same exception object).  Both
    // `__context__` and `__cause__`/`__suppress_context__` writes land
    // in the typed slots on `W_BaseException` per
    // `interp_exceptions.py`.
    // `ExecutionContext.sys_exc_info()` is the logical handled-exception
    // view: when a generator is resumed from inside its caller's `except`,
    // `push_gen_or_coroutine` parks that caller exception on the generator
    // chain.  It must still become the context of a new exception raised by
    // the generator. `get_sys_exception` is residual, so this does not expose
    // the virtualizable frame to the tracer.
    let _roots = pyre_object::gc_roots::push_roots();
    let cause_slot = cause.map(|c| {
        let slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(c.as_pyobject_ref());
        slot
    });
    crate::error::chain_context(exc, get_sys_exception());
    let cause = cause_slot.map(|slot| unsafe {
        RaiseCauseRef::from_pyobject_ref(pyre_object::gc_roots::shadow_stack_get(slot))
    });
    if let Some(cause) = cause
        && !cause.w_cause.is_null()
    {
        // `error.py set_cause` checks the cause here, after the raised
        // value has been normalized: `raise Cls from 42` therefore runs `Cls()`
        // first, and a raised value that is not an exception answers its own
        // TypeError rather than this one.
        //
        // Which check it is depends on how the cause got here.  A cause that
        // was written as a class has already been called, and only an exception
        // instance will do; a cause written as an object is judged by
        // `_exception_getclass(space, w_cause, "exception causes")`, which also
        // admits `None` and whose wording is not the one `descr_setcause` uses
        // for `e.__cause__ = x`.
        let w_cause = cause.w_cause;
        if let Some(err) = cause.invalid.clone() {
            return Err(err);
        }
        let valid = unsafe { pyre_object::is_none(w_cause) || pyre_object::is_exception(w_cause) };
        if !valid {
            return Err(PyError::type_error(
                "exception causes must derive from BaseException",
            ));
        }
        if unsafe { pyre_object::is_exception(exc) } {
            // `interp_exceptions.py descr_setcause` — writes
            // `w_cause` and flips `suppress_context` to True.
            unsafe {
                pyre_object::interp_exceptions::w_exception_set_cause(exc, w_cause);
                pyre_object::interp_exceptions::w_exception_set_suppress_context(exc, true);
            };
        }
    }
    Ok(())
}

/// pyopcode.py `cmp_exc_match(self, w_1, w_2)` line-by-line:
///
/// ```python
/// def cmp_exc_match(self, w_1, w_2):
///     space = self.space
///     if space.isinstance_w(w_2, space.w_tuple):
///         for w_type in space.fixedview(w_2):
///             if not space.exception_is_valid_class_w(w_type):
///                 raise oefmt(space.w_TypeError, CANNOT_CATCH_MSG)
///     elif not space.exception_is_valid_class_w(w_2):
///         raise oefmt(space.w_TypeError, CANNOT_CATCH_MSG)
///     return space.exception_match(space.type(w_1), w_2)
/// ```
///
/// `w_1` is `exc_value` (the exception instance, peeked from TOS at
/// pyopcode.py), `w_2` is `exc_type` (the type spec, popped at
/// :1851). `space.type(w_1)` is the exception's class.
///
/// pyopcode.py `CANNOT_CATCH_MSG`.
pub const CANNOT_CATCH_MSG: &str =
    "catching classes that do not inherit from BaseException is not allowed";

/// Word-sized class-validity gate of `cmp_exc_match`.
///
/// `validate_check_exc_match_class` returns `Result` and cannot be a residual
/// (one-word `ResidualRet`). Portal look-inside of `execute_check_exc_match`
/// therefore residual-calls this helper; the raise stays on the caller so a
/// `TypeError` for `except 5:` becomes a guard. `cannot_raise` keeps a leftover
/// RAISE in the interpret TLS from turning the bool into
/// `Finish(ExitFrameWithException)`.
#[inline(never)]
#[majit_macros::dont_look_inside_cannot_raise]
pub fn is_valid_check_exc_match_class(exc_type: PyObjectRef) -> bool {
    unsafe {
        if pyre_object::is_tuple(exc_type) {
            let n = pyre_object::w_tuple_len(exc_type) as i64;
            for i in 0..n {
                if let Some(w_type) = pyre_object::w_tuple_getitem(exc_type, i)
                    && !crate::baseobjspace::exception_is_valid_class_w(w_type)
                {
                    return false;
                }
            }
            true
        } else {
            crate::baseobjspace::exception_is_valid_class_w(exc_type)
        }
    }
}

/// pyopcode.py — the class-validity gate of `cmp_exc_match`,
/// split out from `check_exc_match_against` so the bool-returning hot
/// helper keeps a 1-register C ABI suitable for residual JIT calls.
/// PyPy's `@jit.unroll_safe` `cmp_exc_match` inlines into the trace and
/// its `raise oefmt(...)` becomes a guard; pyre matches the structure
/// by keeping the raise on the caller side (the BC handler), which
/// likewise runs outside the JIT-traced bool-returning fast path.
/// `pyopcode.py cmp_exc_match` is `@jit.unroll_safe` because the
/// tuple-of-types loop is short and must unroll into the except-match
/// trace.
#[majit_macros::unroll_safe]
pub fn validate_check_exc_match_class(exc_type: PyObjectRef) -> Result<(), PyError> {
    if !is_valid_check_exc_match_class(exc_type) {
        Err(PyError::type_error(CANNOT_CATCH_MSG))
    } else {
        Ok(())
    }
}

/// `pyopcode.py check_except_star_type_valid` is `@jit.unroll_safe`.
#[majit_macros::unroll_safe]
fn validate_check_eg_match_class(mut exc_type: PyObjectRef) -> Result<(), PyError> {
    validate_check_exc_match_class(exc_type)?;
    let mut base_group = crate::builtins::lookup_exc_class("BaseExceptionGroup").unwrap();
    unsafe {
        if pyre_object::is_tuple(exc_type) {
            let n = pyre_object::w_tuple_len(exc_type) as i64;
            for i in 0..n {
                if let Some(w_type) = pyre_object::w_tuple_getitem(exc_type, i)
                    && pyre_object::with_roots!(base_group, exc_type =>
                        crate::baseobjspace::issubclass(w_type, base_group)
                    )?
                {
                    return Err(PyError::type_error(
                        "catching ExceptionGroup with except* is not allowed. Use except instead.",
                    ));
                }
            }
        } else if crate::baseobjspace::issubclass(exc_type, base_group)? {
            return Err(PyError::type_error(
                "catching ExceptionGroup with except* is not allowed. Use except instead.",
            ));
        }
    }
    Ok(())
}

pub fn check_exc_match_against(exc_value: PyObjectRef, exc_type: PyObjectRef) -> bool {
    // pyopcode.py `return space.exception_match(space.type(w_1), w_2)`.
    // `crate::typedef::r#type` is the `space.type` equivalent — it
    // resolves `w_class` for objects whose specific class was already
    // installed (post-`init_typeobjects`) AND for exception instances
    // whose `w_class` slot still holds the generic `EXCEPTION_TYPE`
    // stub (pre-registry-init internal `w_exception_new` callers, e.g.
    // `PyError::value_error`) by falling back to the `ExcKind`-tag
    // registry (`lookup_exc_class_for_kind`).
    //
    // The validity gate (pyopcode.py:1034-1039) lives in
    // `validate_check_exc_match_class` and is invoked by the BC handler
    // BEFORE this helper, mirroring PyPy's `@jit.unroll_safe` inlining
    // where `raise oefmt(...)` becomes a guard outside the bool-returning
    // residual call.  The 1-register `bool` ABI is preserved for
    // cranelift / dynasm residual-call codegen.
    let Some(w_exc_class) = crate::typedef::r#type(exc_value) else {
        return false;
    };
    crate::baseobjspace::exception_match(w_exc_class.as_ptr(), exc_type)
}

/// Where the implicit `__context__` of `err` comes from.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ContextSource {
    /// `executioncontext.py sys_exc_info` — the logical handled
    /// exception, walking to the generator that parked one. An exception the
    /// frame itself produces is raised while the caller's handler is live, so
    /// it takes that handler's exception.
    GeneratorChain,
    /// The flat EC slot alone, for an exception *thrown into* a resumed
    /// generator. `push_gen_or_coroutine` has already swapped the generator's
    /// own handled exception into the slot; the caller's belongs to the caller,
    /// which merely delivered this exception rather than raising it under a
    /// live handler. A generator holding none of its own therefore keeps a null
    /// context.
    ResumedFrameOnly,
}

/// Raising instruction for `handle_operation_error`.
///
/// `pyopcode.py handle_operation_error` reads `self.last_instr` for both
/// `record_application_traceback` and `lookup_exceptiontable`. The portal
/// passes that virtualizable as `passed` when it is positive, because a
/// residual re-read of the field sees the stale heap value (0) after
/// resume. A non-positive word, including the plain eval loop's `-1`,
/// reads the live field (a trace hook may have just moved it), then the
/// reraise coordinate, then the instruction before `next_instr`.
fn operation_error_last_instr(frame: &PyFrame, err: &PyError, passed: i64) -> i64 {
    if passed > 0 {
        passed
    } else if frame.last_instr > 0 {
        frame.last_instr as i64
    } else if err.reraise_lasti >= 0 {
        err.reraise_lasti as i64
    } else if frame.last_instr < 0 {
        // Keep the not-started sentinel for `lookup_exceptiontable`.
        // `next_instr()` of an unstarted generator is the `POP_TOP` after
        // `RETURN_GENERATOR`; subtracting 1 would search at the wrong unit.
        frame.last_instr as i64
    } else {
        let next = frame.next_instr();
        if next == 0 { -1 } else { next as i64 - 1 }
    }
}

/// `pyopcode.py PyFrame.handle_bytecode`: `operr.record_context(self.space,
/// ec)` ahead of `handle_operation_error`. Answers `false` when this frame
/// searches no handler: for the internal `BytecodeCorruption` marker, and for
/// a MemoryError raised by the materialisation, which replaces `err`.
#[inline(never)]
#[majit_macros::dont_look_inside]
pub fn handle_bytecode_record_context(err: &mut PyError, context_source: ContextSource) -> bool {
    // An internal corruption marker is not a real Python exception and must
    // never be dispatched via bytecode handlers.
    if err.kind == crate::PyErrorKind::BytecodeCorruption {
        return false;
    }
    let exc_obj = err.to_exc_object();
    if exc_obj.is_null() {
        // The materialisation raised MemoryError. In `pyopcode.py
        // PyFrame.handle_bytecode` the `except MemoryError` clause is a
        // sibling of `except OperationError`, so it does not catch an
        // exception raised inside that handler: MemoryError leaves this
        // frame without a handler search, and the caller's
        // `handle_bytecode` catches it.
        *err = crate::runtime_ops::fetch_memory_error();
        return false;
    }
    if err.exc_object.is_null() {
        err.set_exc_object(exc_obj);
    }
    // Nursery exception: the trace hooks, `record_application_traceback` and
    // `w_int_new` can move both the instance and the carrier. Pin the carrier
    // first — `pin_root` is a safepoint — and reload it the way
    // `expand_pop_roots` reloads every live variable. The instance word is
    // pinned too, because later calls take that word.
    let _exc_roots = pyre_object::gc_roots::push_roots();
    let err_slot = err.pin(&_exc_roots);
    let exc_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(err.exc_object);
    err.reload(&_exc_roots, err_slot);
    // `PyFrame.handle_bytecode` calls `OperationError.record_context`
    // only on the ordinary OperationError arm. `RaiseWithExplicitTraceback`
    // (RERAISE) goes straight to `handle_operation_error(attach_tb=False)`:
    // the same exception is still propagating and must not acquire the
    // exception handled by an intervening finally block as a new context.
    //
    // `error.py record_context` records it once and then marks the
    // OperationError, so the frames the SAME error merely unwinds through
    // never re-derive it. `PyError::context_recorded` is that mark.
    //
    // # TODO: call `PyError::record_context`
    //
    // **Deviation.** The body is spelled here rather than going through the
    // method that holds it, so this reads as three steps where upstream reads
    // as one call.
    //
    // **Why.** `record_context`'s only callee is `chain_context`, which no
    // annotated graph reaches, so it is absent from the CallRegistry and the
    // method cannot be typed: Phase-A ends with `chain_context ... not
    // registered in CallRegistry`, and the method joins the rtyper
    // skip-subject census. Inlining it here does not cost an annotated graph
    // — `handle_exception` is already a census entry for reasons of its own.
    //
    // **How to fix.** Make `chain_context` reachable from a graph the
    // minting closure already walks, so the registry carries it; then this
    // becomes `err.record_context(context_source)` and the method annotates
    // wherever it is called.
    if err.attach_tb && !err.context_recorded {
        let last = match context_source {
            ContextSource::GeneratorChain => get_sys_exception(),
            ContextSource::ResumedFrameOnly => get_current_exception(),
        };
        crate::error::chain_context(pyre_object::gc_roots::shadow_stack_get(exc_slot), last);
        err.set_exc_object(pyre_object::gc_roots::shadow_stack_get(exc_slot));
        err.set_context_recorded(true);
    }
    err.reload(&_exc_roots, err_slot);
    err.set_exc_object(pyre_object::gc_roots::shadow_stack_get(exc_slot));
    true
}

/// `pyopcode.py PyFrame.handle_bytecode`'s `except OperationError` arm, up to
/// the handler search:
///
/// ```python
/// except OperationError as operr:
///     operr.record_context(self.space, ec)
///     next_instr = self.handle_operation_error(ec, operr)
/// ```
///
/// `value` is the caught exception word.
/// [`crate::error::pyerror_from_rpyexc_value_cell`] makes it the `operr` (and
/// turns the low-level MemoryError into the one `handle_asynchronous_error`
/// builds). `record_context` and the `if attach_tb:` block of
/// `handle_operation_error` ([`handle_operation_error_attach_tb`], whose
/// `Result` this returns) follow. The `except RaiseWithExplicitTraceback` arm
/// runs neither, so its caller goes straight to the handler search.
///
/// No `dont_look_inside`: this is the one callee the JIT inlines on every
/// exception edge.
#[inline(never)]
pub fn handle_bytecode_except_operation_error(
    frame: &mut PyFrame,
    value: PyObjectRef,
    ec: *const crate::PyExecutionContext,
) -> Result<PyObjectRef, PyError> {
    // The wrap allocates and `record_context` normalizes the exception, so
    // both the frame and the carrier are re-read after each. The anchor
    // closes before the call below, which roots its own arguments.
    let mut cell;
    let frame = {
        let frame_anchor = FrameAnchor::new(frame);
        cell = unsafe { crate::error::pyerror_from_rpyexc_value_cell(value) } as PyObjectRef;
        pyre_object::with_roots!(cell => crate::error::record_context_on_exception(cell, ec));
        frame_anchor.live()
    };
    handle_operation_error_attach_tb(unsafe { &mut *frame }, cell)
}

/// `pyopcode.py PyFrame.handle_operation_error`, the `if attach_tb:` block:
///
/// ```python
/// try:
///     trace = self.get_w_f_trace()
///     if trace is not None:
///         self.getorcreatedebug().w_f_trace = None
///     try:
///         ec.bytecode_trace_after_exception(self)
///     finally:
///         if trace is not None:
///             self.getorcreatedebug().w_f_trace = trace
/// except OperationError as e:
///     operr = e
/// pytraceback.record_application_traceback(
///     self.space, operr, self, self.last_instr)
/// ec.exception_trace(self, operr)
/// ```
///
/// `bytecode_trace_after_exception` runs whenever a tracer is installed or an
/// action is pending; `exception_trace` checks the tracefunc itself.
/// `record_application_traceback` runs unconditionally. An
/// error from `bytecode_trace_after_exception` is caught and replaces `operr`;
/// `Ok` carries the possibly replaced `operr` on to the handler search. An
/// error from `exception_trace` stands outside that `except`, so it is `Err`
/// and propagates without searching this frame for a handler (as does a failed
/// allocation). RERAISE (`RaiseWithExplicitTraceback`) clears `attach_tb`, so
/// the caller skips this block for it.
///
/// No `dont_look_inside`: the JIT inlines this body on its exception edge.
#[inline(never)]
pub fn handle_operation_error_attach_tb(
    frame: &mut PyFrame,
    cell: PyObjectRef,
) -> Result<PyObjectRef, PyError> {
    let ec = crate::call::getexecutioncontext() as *mut crate::PyExecutionContext;
    // The cell is `error.py OperationError` or a `W_BaseException`.
    // A carrier word is already the operr; a W cell is wrapped once.
    // `record_application_traceback` accepts either spelling
    // (`exc_cell_application_traceback`). Operate on the cell word: a
    // `PyError` handle rebuilt around it is `new` + `setfield` of a
    // receiver cell (`from_raw` / `to_exc_object` / `set_exc_object`),
    // and that nursery `new` is a safepoint on the portal except.
    // `handle_bytecode` `except MemoryError` is the portal landing's
    // [`crate::error::pyerror_from_rpyexc_value_cell`] /
    // `handle_asynchronous_error`. A non-prebuilt carrier is already
    // that operr (`from_exc_cell`). A leftover W / prebuilt cell is
    // wrapped once here.
    let cell = unsafe { crate::error::PyError::from_exc_cell(cell).as_raw() as PyObjectRef };
    // The trace hooks run arbitrary Python and `record_application_traceback`
    // allocates a `PyTraceback`, so `frame` names the abandoned copy after any
    // of them collect. Anchor it once and re-read at each use. `pin_root` is a
    // safepoint and `getorcreatedebug` may allocate, so neither keeps `frame`
    // valid either.
    let frame_anchor = FrameAnchor::new(frame);
    let instance = if crate::error::is_pyerror_object(cell) {
        unsafe { (*(cell as *const crate::error::PyErrorObject)).exc_object }
    } else {
        cell
    };
    // Pin the carrier first — `pin_root` is a safepoint — and the instance
    // word too, because later calls take that word.
    let _exc_roots = pyre_object::gc_roots::push_roots();
    // `RootScope` primitives rather than `PyError::pin` / `reload`, so the
    // translator's root-bracket erasure can scalar-replace every slot.
    let err_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = _exc_roots.pin_root(cell);
    let exc_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(instance);
    let frame = unsafe { &mut *frame_anchor.live() };
    // `bytecode_trace_after_exception` does work only when `bytecode_only_trace`
    // will call the trace function (which needs `gettrace()`) or when
    // `get_ticker() < 0` sends it to the action dispatcher. Otherwise the block
    // only clears and restores `w_f_trace` with nothing running in between,
    // which no code can observe, so it is skipped. That keeps the two residual
    // calls and the in-flight publication (which makes the exception escape)
    // off compiled exception edges, where upstream's inlined checks cost one
    // field read each. The ticker read is the same constant-address load as upstream.
    if !ec.is_null()
        && unsafe { !(*ec).gettrace().is_null() || crate::executioncontext::space_get_ticker() < 0 }
    {
        // The materialized exception is a nursery object and lives only in
        // the carrier field plus the pin above. Publish the forwarded
        // address as the in-flight root before the trace hook runs
        // arbitrary Python. `record_application_traceback` re-publishes
        // the possibly-replaced operr below.
        set_in_flight_exception(pyre_object::gc_roots::shadow_stack_get(exc_slot));
        let saved_trace = frame.get_w_f_trace();
        let _trace_roots = pyre_object::gc_roots::push_roots();
        let saved_trace_slot = pyre_object::gc_roots::shadow_stack_len();
        let saved_trace = pyre_object::gc_roots::pin_root(saved_trace);
        if !saved_trace.is_null() {
            match unsafe { &mut *frame_anchor.live() }.getorcreatedebug(-1) {
                Ok(d) => d.w_f_trace = pyre_object::PY_NULL,
                Err(debug_err) => return Err(debug_err),
            }
        }
        let after_exc_result = unsafe { (*ec).bytecode_trace_after_exception(frame_anchor.live()) };
        // The hook ran application code; restore the slot on the frame that
        // survived it.  `saved_trace` is a nursery function, so reload it
        // from the root rather than the pre-callback local.
        let frame = unsafe { &mut *frame_anchor.live() };
        let saved_trace = pyre_object::gc_roots::shadow_stack_get(saved_trace_slot);
        if !saved_trace.is_null() {
            match frame.getorcreatedebug(-1) {
                Ok(d) => d.w_f_trace = saved_trace,
                Err(debug_err) => return Err(debug_err),
            }
        }
        match after_exc_result {
            // `except OperationError as e: operr = e`. The replacement is a
            // new carrier; publish it into the same slot the later reloads
            // read.
            Err(trace_err) => {
                // Overwrite the carrier's own slot rather than pinning a new
                // one, so the slot index is the same on both arms.
                pyre_object::gc_roots::shadow_stack_set(
                    err_slot,
                    trace_err.as_raw() as pyre_object::PyObjectRef,
                );
            }
            Ok(_) => {}
        }
    }
    // Record the (possibly tracer-replaced) cell. A replaced carrier's
    // instance word is its `exc_object` field; an unreplaced cell keeps
    // the pin from entry.
    let cell = pyre_object::gc_roots::shadow_stack_get(err_slot);
    let instance = if crate::error::is_pyerror_object(cell) {
        unsafe { (*(cell as *const crate::error::PyErrorObject)).exc_object }
    } else {
        cell
    };
    pyre_object::gc_roots::shadow_stack_set(exc_slot, instance);
    // `pytraceback.record_application_traceback` prepends a `PyTraceback`
    // wrapping the current frame onto `OperationError._application_traceback`.
    // `w_pytraceback_new` copies this pointer into the node it allocates,
    // so it has to be the address the frame has now.
    let frame = unsafe { &mut *frame_anchor.live() };
    // An unstarted generator still has `last_instr == -1` (PyPy's
    // not-started sentinel), but the `instr_ptr` already sits on
    // the `POP_TOP` after `RETURN_GENERATOR`.  A `throw()` into that
    // frame raises at that coordinate (`gen_send_ex2` + throwflag);
    // record it so `tb_lasti` / `tb_lineno` match.  Regular frames
    // keep the `-1` sentinel (`offset2lineno` answers "no line").
    let last_instruction = if frame.last_instr < 0 {
        match crate::pycode::after_return_generator_index(frame.code()) {
            0 => frame.last_instr as i64,
            index => index as i64,
        }
    } else {
        frame.last_instr as i64
    };
    let recorded = unsafe {
        crate::pytraceback::record_application_traceback(
            pyre_object::gc_roots::shadow_stack_get(err_slot),
            frame,
            last_instruction,
        )
    };
    if !recorded {
        return Err(crate::runtime_ops::fetch_memory_error());
    }
    if !ec.is_null() && unsafe { !(*ec).gettrace().is_null() } {
        // `record_application_traceback` above allocates, so the frame address
        // is re-read from the anchor rather than reused.
        let frame = unsafe { &mut *frame_anchor.live() };
        // `ec.exception_trace(self, operr)` takes the live carrier;
        // `executioncontext.py exception_trace` normalizes it in place to
        // build the `(w_type, w_value, w_traceback)` argument.
        let mut err = PyError::from_raw(pyre_object::gc_roots::shadow_stack_get(err_slot));
        if let Err(trace_err) = unsafe { (*ec).exception_trace(frame as *mut PyFrame, &mut err) } {
            return Err(trace_err);
        }
    }
    Ok(pyre_object::gc_roots::shadow_stack_get(err_slot))
}

/// `pyopcode.py PyFrame.handle_operation_error` after the `if attach_tb:`
/// block: `lookup_exceptiontable(self.last_instr)`, then the unwind to the
/// handler, or `frame_finished_execution = True` and propagation.
#[inline(never)]
#[majit_macros::dont_look_inside_cannot_raise]
pub fn handle_operation_error_unwind(
    frame: &mut PyFrame,
    err: &mut PyError,
    last_instr: i64,
) -> i64 {
    // Everything below allocates before it touches the frame again:
    // `to_exc_object` materialises the exception, `chain_context` builds the
    // `__context__` link, the trace hooks run arbitrary Python and
    // `record_application_traceback` allocates a `PyTraceback`.  A frame the
    // JIT built is a nursery object (`emit_new_pyframe_inline_with_params`),
    // so `frame` names the abandoned copy after any of them collect.  Anchor it
    // once and re-read at each point the frame is next used.
    //
    // The carrier is a young `PyErrorObject`. `pin_root` is a safepoint
    // (`gc_roots.rs pin_root`), and so is `to_exc_object`'s
    // `normalize_exception` / `space.call_function(w_type)`. `shadowstack.py`
    // `ShadowStackFrameworkGCTransformer.push_roots` writes the complete
    // live-variable set before that collecting operation, and
    // `shadowcolor.py` `expand_pop_roots` reloads every one after it. Pin
    // the carrier and the frame together so neither is still a raw copy
    // when the first normalize runs; then reload both.
    let _exc_roots = pyre_object::gc_roots::push_roots();
    let err_slot = _exc_roots.pin_roots(&[
        err.as_gc_ref(),
        frame as *mut PyFrame as pyre_object::PyObjectRef,
    ]);
    // Slot 0 is the carrier, slot 1 the frame.
    let frame_anchor = FrameAnchor::from_published_slot(err_slot + 1);
    err.reload(&_exc_roots, err_slot);
    let exc_obj = err.to_exc_object();
    err.reload(&_exc_roots, err_slot);
    if err.exc_object.is_null() {
        err.set_exc_object(exc_obj);
    }
    // Nursery exception: the trace hooks, `record_application_traceback` and
    // `w_int_new` can move both the instance and the carrier. The carrier
    // is already pinned above; pin the instance word too, because later
    // calls take that word.
    let exc_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(err.exc_object);
    err.reload(&_exc_roots, err_slot);
    // `attach_tb=False` (RaiseWithExplicitTraceback) suppresses the traceback
    // record for the frame that performed the re-raise only. Once that frame's
    // record/trace decision is made, the flag is cleared so that if no handler
    // is found here and the exception propagates to the caller, that outer frame
    // records its own traceback entry — mirroring the special-exception being
    // unwrapped to a plain OperationError after one frame.
    err.set_attach_tb(true);
    // `record_application_traceback` and `exception_trace` above both allocate;
    // re-read the frame before the table search and the stack writes.
    let frame = unsafe { &mut *frame_anchor.live() };
    // `self.getcode().lookup_exceptiontable(self.last_instr)`.
    // pyre's `last_instr` is a code-unit index; the lookup takes byte
    // offsets, so multiply by 2.
    //
    // `frame.last_instr == -1` is the pre-first-opcode sentinel
    // (`pyframe.py` initialization).  An injected operr (`execute_frame`
    // with a generator `throw()` error) drives `handle_exception` before any
    // bytecode has executed, so the lookup must mirror PyPy
    // `pycode.py`: with `instr_offset == -1`, the first entry's
    // `start <= -1` is False and `start > -1` is True, returning the
    // `depth == -1` sentinel (no handler).  Skip the table lookup outright
    // rather than casting -1 to `u32::MAX` (panic in debug, wrap in
    // release).
    let last_for_lookup = operation_error_last_instr(frame, err, last_instr);
    let lookup_result = if last_for_lookup < 0 {
        None
    } else {
        let pc_bytes = (last_for_lookup as u32) * 2;
        crate::pycode::unpack_exceptiontable_lookup(unsafe {
            crate::pycode::w_code_lookup_exceptiontable(
                frame.pycode as pyre_object::PyObjectRef,
                pc_bytes,
            )
        })
    };
    let pc_units = if last_for_lookup < 0 {
        0u32
    } else {
        last_for_lookup as u32
    };
    err.reload(&_exc_roots, err_slot);

    if let Some((target_bytes, depth, lasti)) = lookup_result {
        // `pyopcode.py handle_operation_error`: depth is relative
        // (0 = empty value stack); convert to absolute as
        // `self._stack_start() + depth`.
        let target_depth = frame.stack_base() + depth as usize;
        // `pyopcode.py handle_operation_error` → `dropvaluesuntil`.
        frame.dropvaluesuntil(target_depth);
        err.reload(&_exc_roots, err_slot);
        // lasti=True: push the raise-site offset as an int below the
        // exception, so RERAISE N can read it. If this dispatch was
        // triggered by RERAISE (`reraise_lasti`), use the original
        // raise-site lasti; otherwise use the raising instruction.
        if lasti {
            let lasti_value: i64 = if err.reraise_lasti >= 0 {
                err.reraise_lasti as i64
            } else {
                pc_units as i64
            };
            // `w_int_new` is a collecting malloc (`ll_int_box`).
            // framework.py gct_direct_call / shadowstack.py pop_roots rewrite
            // the frame before the lasti push (`pyopcode.py` lasti=True arm).
            let lasti_box = pyre_object::w_int_new(lasti_value);
            unsafe { &mut *frame_anchor.live() }.push(lasti_box);
            err.reload(&_exc_roots, err_slot);
            err.set_exc_object(pyre_object::gc_roots::shadow_stack_get(exc_slot));
        }
        // pyopcode.py: reraise_lasti is a local of handle_operation_error;
        // OperationError raised from this function carries no lasti.  Clear
        // here so a re-thrown PyError does not double-consume.
        err.set_reraise_lasti(-1);
        err.set_exc_object(pyre_object::gc_roots::shadow_stack_get(exc_slot));
        let exc_obj = err.to_exc_object();
        // Materialise, then push onto the frame the materialisation left live.
        let frame = unsafe { &mut *frame_anchor.live() };
        pyre_object::gc_roots::shadow_stack_set(exc_slot, exc_obj);
        frame.push(pyre_object::gc_roots::shadow_stack_get(exc_slot));
        // The exception is now on this frame's handler. Drop the backend
        // exception cells so a later compiled `GUARD_NO_EXCEPTION` does not
        // re-deliver the value this except already consumed.
        crate::runtime_ops::jit_clear_published_exception();
        // The decoded `target` is a byte offset; `next_instr` is a
        // code-unit index, so divide by 2.
        let next_instr = (target_bytes / 2) as usize;
        // The handler pc goes on the live frame here, where the anchor still
        // names it (`pyopcode.py` `dispatch_bytecode` sets `last_instr` on the
        // reloaded `self`); a caller's pre-call frame pointer is stale after
        // the collecting calls above.
        frame.set_last_instr_from_next_instr(next_instr);
        return next_instr as i64;
    }

    // `pyopcode.py:175-185` no-handler propagation: if this unwind was
    // triggered by RERAISE N, restore `last_instr` to the original
    // raise-site offset so `frame.f_lineno` reports the right line.
    // `lookup_exceptiontable` is elidable, but the lasti arm above already
    // collected; always re-read the frame (`shadowstack.py` `pop_roots`).
    let frame = unsafe { &mut *frame_anchor.live() };
    if err.reraise_lasti >= 0 {
        frame.last_instr = err.reraise_lasti as isize;
    }
    err.set_reraise_lasti(-1);
    frame.set_frame_finished_execution(true);
    err.set_exc_object(pyre_object::gc_roots::shadow_stack_get(exc_slot));

    -1
}

/// `pyopcode.py PyFrame.handle_operation_error`.
///
/// Records context (`handle_bytecode_record_context`), then the application
/// traceback (`handle_operation_error_attach_tb` when `attach_tb` is set),
/// then searches the exception table (`handle_operation_error_unwind`).
/// Returns the handler code-unit index, or `-1` if the exception propagates.
#[inline(never)]
#[majit_macros::dont_look_inside_cannot_raise]
pub fn handle_operation_error(
    frame: &mut PyFrame,
    err: &mut PyError,
    last_instr: i64,
    context_source: ContextSource,
) -> i64 {
    // `record_context` and the attach_tb block allocate; root the frame
    // before either and re-read it from the anchor at each use.
    let frame_anchor = FrameAnchor::new(frame);
    if !handle_bytecode_record_context(err, context_source) {
        return -1;
    }
    // `pyopcode.py PyFrame.handle_operation_error`: the `if attach_tb:` block.
    if err.attach_tb {
        let live_frame = unsafe { &mut *frame_anchor.live() };
        if last_instr > 0 {
            live_frame.last_instr = last_instr as isize;
        }
        match handle_operation_error_attach_tb(live_frame, err.clone()) {
            Ok(operr) => *err = operr,
            Err(trace_err) => {
                *err = trace_err;
                return -1;
            }
        }
    }
    handle_operation_error_unwind(unsafe { &mut *frame_anchor.live() }, err, last_instr)
}

/// Try to dispatch an exception using the exception table.
///
/// Handler code-unit index, or `-1` if the exception should propagate.
#[inline(never)]
#[majit_macros::dont_look_inside_cannot_raise]
pub fn handle_exception(frame: &mut PyFrame, err: &mut PyError) -> i64 {
    // `-1` means "read the live field". A trace hook inside
    // `handle_operation_error` may move `last_instr` before the record.
    handle_operation_error(frame, err, -1, ContextSource::GeneratorChain)
}

/// [`handle_exception`] with an explicit context source
/// (`pyframe.py PyFrame.resume_execute_frame` records the context of a thrown-in
/// `SApplicationException` before the handler search).
#[inline(never)]
#[majit_macros::dont_look_inside_cannot_raise]
pub fn handle_exception_with_context(
    frame: &mut PyFrame,
    err: &mut PyError,
    context_source: ContextSource,
) -> i64 {
    // `-1` means "read the live field" after the trace hook.
    handle_operation_error(frame, err, -1, context_source)
}

/// Portal entry for [`handle_operation_error`].
///
/// `handle_exception` has no extracted jitcode (too large once traceback
/// hooks are included), so a residual of that whole function becomes
/// `Finish(ExitFrameWithException)` and never enters `except`. This
/// wrapper keeps the word-sized `(frame, err, last_instr)` residual the
/// portal already calls. Its first step is still the traceback record;
/// the table search runs only after that.
///
/// `cannot_raise`: a leftover RAISE exception in the interpret TLS must
/// not turn this i64-returning lookup into `Finish(ExitFrameWithException)`.
/// `last_instr` is a virtualizable field. A residual that reads it off
/// the concrete frame sees 0 after resume (the live value is in the
/// vable box). The portal passes the box as this word so the record and
/// the except-table lookup both see the raising instruction.
#[inline(never)]
#[majit_macros::dont_look_inside_cannot_raise]
pub fn dispatch_exception_handler(frame: &mut PyFrame, err: &mut PyError, last_instr: i64) -> i64 {
    handle_operation_error(frame, err, last_instr, ContextSource::GeneratorChain)
}

enum FrameResume {
    Yielded(PyObjectRef),
    Dispatch,
}

/// The resumption payload is an error: hand it to this frame's own
/// exception table (`pyframe.py` `resume_execute_frame` →
/// `handle_operation_error`). `Err` means no handler caught it.
fn dispatch_resume_error(frame: &mut PyFrame, mut err: PyError) -> Result<(), PyError> {
    if handle_exception_with_context(frame, &mut err, ContextSource::ResumedFrameOnly) < 0 {
        return Err(err);
    }
    Ok(())
}

/// pyframe.py `resume_execute_frame`.  A suspended `yield from` is
/// resumed only after `execute_frame` has entered the outer frame.  Clearing
/// `w_yielding_from` before the delegate call gives the running generator the
/// same transient `gi_yieldfrom is None` state as PyPy.
fn prepare_frame_resume(
    frame: &mut PyFrame,
    w_arg_or_err: PyObjectRef,
) -> Result<FrameResume, PyError> {
    if !frame.w_yielding_from.is_null() {
        let w_yf = frame.w_yielding_from;
        frame.w_yielding_from = pyre_object::PY_NULL;
        let w_arg = if w_arg_or_err.is_null() {
            pyre_object::w_none()
        } else {
            w_arg_or_err
        };
        // `next_yield_from` and the tracer it may call both run Python, so
        // the frame is re-read off the anchor for the SEND completion pc.
        let anchor = FrameAnchor::new(frame);
        match crate::baseobjspace::next_yield_from(unsafe { &mut *anchor.live() }, w_yf, w_arg) {
            Ok(Some(value)) => return Ok(FrameResume::Yielded(value)),
            // The delegate's StopIteration value is already on the outer
            // frame stack; install the SEND completion target the way
            // `resume_execute_frame` continues after `next_yield_from`.
            Ok(None) => {
                crate::baseobjspace::position_after_send(unsafe { &mut *anchor.live() })?;
                return Ok(FrameResume::Dispatch);
            }
            Err(err) => {
                // The delegate can collect, so the error goes to the frame
                // re-read off the anchor.
                dispatch_resume_error(unsafe { &mut *anchor.live() }, err)?;
                return Ok(FrameResume::Dispatch);
            }
        }
    }
    if crate::pyopcode::is_s_application_exception(w_arg_or_err) {
        dispatch_resume_error(
            frame,
            crate::pyopcode::s_application_exception_operr(w_arg_or_err),
        )?;
        return Ok(FrameResume::Dispatch);
    }
    if !w_arg_or_err.is_null() {
        let _ = frame.resume_execute_frame(w_arg_or_err)?;
    }
    Ok(FrameResume::Dispatch)
}

/// Seed a suspended frame with its resumption payload, leaving it positioned to
/// dispatch from its own pc.
///
/// `Ok(Some(value))` means a suspended `yield from` delegate yielded and this
/// frame must not run at all; `Ok(None)` means dispatch.
///
/// Split out of `eval_frame_plain_with_resume` because the JIT portal performs
/// the same seeding before it enters: the merge point is keyed on the frame's
/// current pc, so the resumed state has to be in place first.
pub fn prepare_frame_resume_for_dispatch(
    frame: &mut PyFrame,
    resume: &mut crate::call::FrameResumeArgs,
) -> Result<Option<PyObjectRef>, PyError> {
    match prepare_frame_resume(frame, resume.w_arg_or_err)? {
        FrameResume::Yielded(value) => Ok(Some(value)),
        FrameResume::Dispatch => Ok(None),
    }
}

/// Shadow-stack stand-in for `pyframe.py execute_frame`'s live `w_arg_or_err`.
///
/// RPython keeps that local rooted from graph entry through `call_trace` and
/// `resume_execute_frame` (`execute_frame.insert_stack_check_here`;
/// `shadowstack.py` inserts the root at every collection). One bracket covers
/// the whole span; each allocating call is followed by a reload from the slot.
///
/// Construction and reload are macros (`pin_resume_args!` /
/// `reload_resume_args!`) so they expand into the already-translated caller
/// (`execute_frame`) rather than becoming their own graphs. Upstream has no
/// helper type: the local is a GC pointer and the transformer writes the root.
pub struct ResumeArgPins {
    pub roots: pyre_object::gc_roots::RootScope,
    pub arg_slot: Option<usize>,
}

/// Open the `w_arg_or_err` bracket on `resume` and reload the local from
/// the slot. Expands in the caller so `try_pin` is not a FunDecl.
#[macro_export]
macro_rules! pin_resume_args {
    ($resume:expr) => {{
        let word = $resume.w_arg_or_err;
        if word.is_null() {
            None
        } else {
            let roots = pyre_object::gc_roots::push_roots();
            let base = roots.pin_roots(&[word]);
            let pins = $crate::eval::ResumeArgPins {
                roots,
                arg_slot: Some(base),
            };
            $crate::reload_resume_args!(Some(&pins), $resume);
            Some(pins)
        }
    }};
}

/// `shadowstack.py expand_pop_roots`: the local after a collecting call is
/// the slot, not the word from before the call.
#[macro_export]
macro_rules! reload_resume_args {
    ($pins:expr, $resume:expr) => {{
        if let Some(pins) = $pins {
            if let Some(slot) = pins.arg_slot {
                $resume.w_arg_or_err = pins.roots.get(slot);
            }
        }
    }};
}

/// [`reload_resume_args!`] when the resume payload itself is `Option`.
#[macro_export]
macro_rules! reload_resume_args_opt {
    ($pins:expr, $resume_opt:expr) => {{
        if let Some(resume) = ($resume_opt).as_mut() {
            $crate::reload_resume_args!($pins, resume);
        }
    }};
}

pub(crate) fn eval_frame_plain_with_resume(
    frame: &mut PyFrame,
    resume: &mut crate::call::FrameResumeArgs,
    pins: Option<&ResumeArgPins>,
) -> PyResult {
    // Spend one unit of the recursion budget on this frame's activation and
    // give it back when it returns.  Every Python frame costs the same unit —
    // module body, called function, `exec`ed code, resumed generator — so the
    // depth `stack_check()` reads is the number of live Python frames.
    //
    // `enter_recursive_frame`, `enter`, `call_trace`, `return_trace` and
    // `leave` cross write barriers or run application Python, so a
    // nursery-born frame moves under them.  The raw `frame` argument is the
    // abandoned copy after the first of them; the JIT portal re-reads through
    // `FrameRoot`, and this interpreter entry does the same with `FrameAnchor`
    // (`shadowstack.py` `push_roots` / `pop_roots`).
    let frame_anchor = FrameAnchor::new(frame);
    // `executioncontext.py ExecutionContext.enter` / `leave` keep the
    // previous value in a frame-local; no restore record, no stack index.
    // `FrameAnchor` is identity in the jitcode (`front/frame_anchor.rs`) and
    // a shadow-stack slot in native rustc, so one body serves both jitted and
    // native runs without duplicating `return_trace` / `leave` root brackets.
    let saved_depth = crate::call::recursion_saved_depth();
    let accounted = crate::call::recursion_accounted_activation();
    let accounted_anchor = unsafe { FrameAnchor::from_raw(accounted) };
    crate::call::charge_recursive_frame(frame_anchor.live(), saved_depth, accounted_anchor.live());
    let mut w_exitvalue: PyObjectRef;
    let mut err: Option<crate::PyError>;
    // `'body` ensures `restore_recursive_frame` runs after every exit,
    // including the raise edge `finally_cleanups_to_returnblock` replays.
    // `dispatch_frame` stays a direct call here so it remains an InlineCall of
    // `eval_frame_plain_with_resume` (`interp_jit.py PyFrame.dispatch`).
    'body: {
        let frame = unsafe { &mut *frame_anchor.live() };
        frame.fix_array_ptrs();
        crate::reload_resume_args!(pins, resume);
        let ec = crate::call::getexecutioncontext() as *mut crate::PyExecutionContext;
        if ec.is_null() {
            crate::reload_resume_args!(pins, resume);
            let frame = unsafe { &mut *frame_anchor.live() };
            match prepare_frame_resume_for_dispatch(frame, resume) {
                Ok(Some(value)) => {
                    w_exitvalue = value;
                    err = None;
                    break 'body;
                }
                Ok(None) => {}
                Err(e) => {
                    err = Some(e);
                    w_exitvalue = pyre_object::PY_NULL;
                    break 'body;
                }
            }
            let frame = unsafe { &mut *frame_anchor.live() };
            match eval_loop(frame, ec, /* relink */ true) {
                Ok(v) => {
                    w_exitvalue = v;
                    err = None;
                    break 'body;
                }
                Err(e) => {
                    err = Some(e);
                    w_exitvalue = pyre_object::PY_NULL;
                    break 'body;
                }
            }
        }
        let execution_context = unsafe { &mut *ec };
        // executioncontext.py / threadlocals.py: the current
        // ExecutionContext is owned by the OS-thread locals and is installed by
        // thread bootstrap.  Entering an (including inlined) frame must not
        // replace that thread-owned slot from a frame field; doing so lets a
        // collapsed/stale translated frame identity poison every subsequent
        // `space.getexecutioncontext()` lookup.
        execution_context.enter(frame_anchor.live());
        crate::reload_resume_args!(pins, resume);
        let mut got_exception = true;
        // pyframe.py PyFrame.execute_frame:
        //   w_exitvalue = space.w_None
        //   try:
        //     ec.call_trace(self)
        //     try:
        //       w_exitvalue = self.dispatch(...)
        //     finally:
        //       ec.return_trace(self, w_exitvalue)
        //     got_exception = False
        //   finally:
        //     ec.leave(self, w_exitvalue, got_exception)
        //   return w_exitvalue
        //
        // call_trace lives in the outer try only — if it raises, neither the
        // eval body nor return_trace runs, but leave still does (because
        // enter() already executed). A finally that raises replaces the
        // prior exception (return_trace overrides dispatch, leave overrides
        // both).
        //
        // The call sits in this graph, not in a residual try-closure:
        // `find_all_graphs` follows it from `execute_frame` and mints the
        // Regular `call_trace` jitcode. `dispatch` is a direct call on this
        // path too (`execute_frame` `w_exitvalue = self.dispatch(...)`);
        // an inner FnOnce would residualize it as `call_once` and hide the
        // rewritten stub from looked-inside sites.
        //
        // The exit value and the operation error unwinding through both
        // `finally` clauses (a `finally` hook that raises replaces it). Both
        // are first assigned after `call_trace` and the dispatch return, so
        // neither GC local is live across those calls.
        // `return_trace` / `leave` pin the values that then exist
        // (`shadowstack.py` `push_roots` / `expand_pop_roots`).
        // `execute_frame` calls `call_trace` before `resume_execute_frame`.
        // `w_arg_or_err` is a GC local there. The caller's `ResumeArgPins`
        // already roots it from `stack_check` through this hook and the resume.
        let trace = execution_context.call_trace(frame_anchor.live());
        crate::reload_resume_args!(pins, resume);
        match trace {
            Err(e) => {
                w_exitvalue = pyre_object::w_none();
                err = Some(e);
            }
            Ok(()) => {
                {
                    let frame = unsafe { &mut *frame_anchor.live() };
                    crate::reload_resume_args!(pins, resume);
                    match prepare_frame_resume_for_dispatch(frame, resume) {
                        Err(e) => {
                            w_exitvalue = pyre_object::w_none();
                            err = Some(e);
                        }
                        Ok(Some(value)) => {
                            w_exitvalue = value;
                            err = None;
                        }
                        Ok(None) => {
                            let frame = unsafe { &mut *frame_anchor.live() };
                            match dispatch_frame(frame) {
                                Err(e) => {
                                    w_exitvalue = pyre_object::w_none();
                                    err = Some(e);
                                }
                                Ok(value) => {
                                    w_exitvalue = value;
                                    err = None;
                                }
                            }
                        }
                    }
                }
                // `return_trace` runs application Python while the exit value
                // and the pending error are still owed to `leave`. The hook
                // hands the exit value back at its live address. Lexical
                // block scope emits `TermKind::Drop` so `gctransform` sees
                // `roots` close before the `leave` join edge.
                {
                    let roots = pyre_object::gc_roots::push_roots();
                    let exit_slot = roots.base();
                    let exit = roots.pin_root(w_exitvalue);
                    match &mut err {
                        Some(pending) => {
                            let err_slot = pending.pin(&roots);
                            let result = execution_context.return_trace(frame_anchor.live(), exit);
                            w_exitvalue = roots.get(exit_slot);
                            pending.reload(&roots, err_slot);
                            match result {
                                Err(rt_err) => err = Some(rt_err),
                                Ok(live) => w_exitvalue = live,
                            }
                        }
                        None => match execution_context.return_trace(frame_anchor.live(), exit) {
                            Err(rt_err) => {
                                w_exitvalue = roots.get(exit_slot);
                                err = Some(rt_err);
                            }
                            Ok(live) => w_exitvalue = live,
                        },
                    }
                }
                if err.is_none() {
                    got_exception = false;
                }
            }
        }
        // `leave` `_trace`s `w_exitvalue` (`executioncontext.py leave`), so
        // the exit word is pinned on both arms. The pending error is a GC
        // local re-read by value (`shadowstack.py expand_pop_roots`).
        // `execute_frame` returns after `leave`. `Ok(live)` writes the
        // payload only when no error is pending.
        {
            let roots = pyre_object::gc_roots::push_roots();
            let exit_slot = roots.base();
            let exit = roots.pin_root(w_exitvalue);
            match &mut err {
                Some(pending) => {
                    let err_slot = pending.pin(&roots);
                    let result = execution_context.leave(frame_anchor.live(), exit, got_exception);
                    w_exitvalue = roots.get(exit_slot);
                    pending.reload(&roots, err_slot);
                    if let Err(leave_err) = result {
                        err = Some(leave_err);
                    }
                }
                None => match execution_context.leave(frame_anchor.live(), exit, got_exception) {
                    Err(leave_err) => {
                        w_exitvalue = roots.get(exit_slot);
                        err = Some(leave_err);
                    }
                    Ok(live) => w_exitvalue = live,
                },
            }
        }
        break 'body;
    }
    crate::call::restore_recursive_frame(saved_depth, accounted_anchor.live());
    match err {
        Some(e) => Err(e),
        None => Ok(w_exitvalue),
    }
}

/// `interp_jit.py PyFrame.dispatch`. `execute_frame` calls this after
/// `resume_execute_frame`. The JIT registers `warmspot.py ll_portal_runner`
/// (`ll_portal_runner` → `portal_runner_body_result`:
/// `maybe_compile_and_run` then `portal_ptr`);
/// without a hook this is the plain eval loop. `inline(never)` keeps the call
/// a graph edge so the translator can alias it onto the rewritten origportal.
/// Both arms run with `frame` installed as the `CURRENT_FRAME` TLS root
/// (`eval_loop` installs it itself; the override arm installs it here).
#[inline(never)]
pub fn dispatch_frame(frame: &mut PyFrame) -> PyResult {
    if let Some(f) = crate::call::dispatch_override() {
        let _current_frame_guard = install_current_frame_tls_only(frame);
        // The guard rooted the previous `CURRENT_FRAME`; `ll_portal_runner`
        // / `eval_loop_jit` read the frame from the top shadow-stack root,
        // so re-anchor it (`FrameRoot` expects the same top root).
        let frame_anchor = FrameAnchor::new(frame);
        return f(unsafe { &mut *frame_anchor.live() });
    }
    let ec = crate::call::getexecutioncontext() as *mut crate::PyExecutionContext;
    eval_loop(frame, ec, /* relink */ true)
}

/// Interpreter `PyFrame.dispatch` without the jitdriver (`pyopcode.py` /
/// `pyframe.py` before `interp_jit.py` extends it). The native
/// `ll_portal_runner` override uses this when a per-frame JIT decline keeps
/// the activation in the interpreter.
pub fn eval_loop_plain(frame: &mut PyFrame) -> PyResult {
    let ec = crate::call::getexecutioncontext() as *mut crate::PyExecutionContext;
    eval_loop(frame, ec, /* relink */ true)
}

/// The frame passed here is a `FrameBox` frame that a minor collection can
/// move, so the loop re-reads it from its `FrameAnchor` slot after every
/// collecting call (`shadowstack.py` `pop_roots`), matching `eval_loop_jit`.
/// A JIT nursery frame is resumed through `eval_loop_jit`.
fn eval_loop(frame: &mut PyFrame, ec: *mut crate::PyExecutionContext, relink: bool) -> PyResult {
    // Bump the monotonic frame eval-loop entry odometer: a user Python frame
    // is about to run bytecode.  The FBW FOR_ITER Option-C guard snapshots
    // this around a residual call to detect a body effect that ran through
    // user code (a side-effecting getter / dunder / module top level).
    crate::call::bump_frame_entry_count();
    // Count this interpreter activation for the dispatch-loop GC safepoint.
    // `at_outermost_activation` admits the module frame (depth 1) and one
    // nested activation (depth 2); a callback entered from a depth-1 opcode
    // handler runs at depth 2 with that handler suspended. Operands stay on
    // the frame value stack or are pinned (`with_roots!`), the interpreter
    // frame is a `FrameBox`, and the result push goes
    // through `FrameAnchor`. This loop reloads the frame from its
    // `FrameAnchor` slot after each collecting call (`framework.py`
    // `gct_direct_call`, `shadowstack.py` `push_roots` / `pop_roots`).
    // No-op when the flag is off.
    let _eval_activation = pyre_object::gc_interp::EvalActivationGuard::enter();
    if _eval_activation.armed() {
        // Publish the process-stable configuration in the breaker word once
        // per activation, before the first dispatch. Compiled back-edges mask
        // this bit out.
        majit_ir::eval_breaker_word::set_gc_interp();
        // The periodic poll rides the action ticker. Without
        // `has_bytecode_counter` the ticker never wraps (`decrement_ticker`).
        crate::executioncontext::enable_gc_bytecode_counter();
    }
    // A force/resume continues a frame whose `enter` already ran
    // (`blackhole.py` `_resume_mainloop`, `resume.py` `force_from_resumedata`).
    // Relinking from the live `topframeref` would store the current top into
    // `f_backref` (`install_current_frame` / `ExecutionContext.enter`).
    let _current_frame_guard = if relink && ec.is_null() {
        install_current_frame(frame)
    } else {
        install_current_frame_tls_only(frame)
    };
    // Publish the running frame as the top shadow-stack root so collecting
    // calls rewrite it in place (`framework.py` `gct_direct_call`). Nested
    // opcode `FrameAnchor`s pop before this loop reads the slot.
    let frame_anchor = FrameAnchor::new(frame);
    let mut f = frame as *mut PyFrame;
    // `pyframe.py execute_frame` passes `self.pycode` into `dispatch`;
    // this loop fuses that field with `co_code = pycode.co_code`.
    // `getcode` is `hint(self.pycode, promote=True)` so the instruction
    // stream is green, the way the portal takes `pycode` as a green.
    // The compiler `CodeObject` is not a GC object; take a pointer so
    // the borrow does not keep `frame` frozen across the dispatch loop.
    let code = unsafe { &*((*f).getcode() as *const crate::CodeObject) };
    let mut next_instr = unsafe { &*f }.next_instr();

    loop {
        if next_instr >= code.instructions.len() {
            return Ok(w_none());
        }

        let mut pc = next_instr;
        unsafe { &mut *f }.last_instr = pc as isize;
        // pypy/interpreter/pyopcode.py dispatch_bytecode, non-jitted arm:
        //   self.last_instr = intmask(next_instr)
        //   bytecode_only_trace only when a tracer (or reverse debugging) is
        //   installed; otherwise decrement_ticker, and action_dispatcher only
        //   once that goes negative. next_instr is reloaded only after those.
        if !ec.is_null() {
            if unsafe { &mut *f }.take_failed_attr_before_opcode() {
                unsafe { (*ec).run_failed_attr_finalizers() };
                f = frame_anchor.live();
            }
            // `pyopcode.py` `dispatch_bytecode` calls `bytecode_only_trace`
            // only when a tracer is installed, and reloads `next_instr` from
            // `last_instr` only after that hook or `action_dispatcher`.
            // `get_w_f_trace` stays off the no-tracer path.
            let needs_trace = unsafe { !(*ec).w_tracefunc().is_null() };
            if needs_trace {
                let trace_result =
                    unsafe { (*ec).bytecode_trace(f, crate::executioncontext::TICK_COUNTER_STEP) };
                // `handle_bytecode` wraps `dispatch_bytecode` in the same
                // `except OperationError` that routes an opcode error through
                // `handle_operation_error`. A signal delivered from
                // `bytecode_trace` must search this frame's exception blocks
                // at `last_instr`.
                if let Err(mut err) = trace_result {
                    f = frame_anchor.live();
                    let handler_pc = handle_exception(unsafe { &mut *f }, &mut err);
                    if handler_pc >= 0 {
                        next_instr = handler_pc as usize;
                        f = frame_anchor.live();
                        continue;
                    }
                    return Err(err);
                }
                f = frame_anchor.live();
                // `pyopcode.py dispatch_bytecode`: `next_instr = r_uint(self.last_instr)`
                // then dispatch that opcode in this iteration. A line callback
                // that jumped via `f_lineno` must not re-enter `bytecode_trace`
                // for the landing instruction.
                if unsafe { &*f }.last_instr as usize != pc {
                    next_instr = unsafe { &*f }.last_instr as usize;
                    pc = next_instr;
                }
            } else {
                let ticker = crate::executioncontext::space_decrement_ticker(
                    unsafe { &mut *ec },
                    crate::executioncontext::TICK_COUNTER_STEP as isize,
                );
                if ticker < 0 {
                    if let Err(mut err) = unsafe { (*ec).perform_actions(f) } {
                        f = frame_anchor.live();
                        let handler_pc = handle_exception(unsafe { &mut *f }, &mut err);
                        if handler_pc >= 0 {
                            next_instr = handler_pc as usize;
                            f = frame_anchor.live();
                            continue;
                        }
                        return Err(err);
                    }
                    f = frame_anchor.live();
                    if unsafe { &*f }.last_instr as usize != pc {
                        next_instr = unsafe { &*f }.last_instr as usize;
                        pc = next_instr;
                    }
                }
            }
        } else {
            // No EC means no ticker, so this frame polls the breaker word
            // itself, the interpreter GC poll included.
            if let Err(mut err) =
                crate::executioncontext::service_eval_breaker(std::ptr::null_mut(), f)
            {
                f = frame_anchor.live();
                let handler_pc = handle_exception(unsafe { &mut *f }, &mut err);
                if handler_pc >= 0 {
                    next_instr = handler_pc as usize;
                    f = frame_anchor.live();
                    continue;
                }
                return Err(err);
            }
            pyre_object::gc_interp::dispatch_safepoint(majit_ir::eval_breaker_word::load());
            f = frame_anchor.live();
        }
        let (opcode_pc, instruction, op_arg) = decode_instruction_forward(code, pc)?;
        let fallthrough = opcode_pc + 1;
        // `decode_instruction_forward` absorbs any EXTENDED_ARG prefix
        // units, so the real opcode may sit past `pc`.  Re-point `last_instr`
        // at the opcode unit (`opcode_pc`) so a falling-through handler's
        // `next_instr()` (= last_instr + 1) lands at `fallthrough` rather than
        // re-dispatching the opcode unit that trailed an EXTENDED_ARG.
        // Mirrors interp_jit.py dispatch (`set_last_instr_from_next_instr`).
        unsafe { &mut *f }.set_last_instr_from_next_instr(fallthrough);
        let step_result =
            execute_opcode_step(unsafe { &mut *f }, code, instruction, op_arg, fallthrough);
        // `execute_opcode_step` is a collecting call (`framework.py`
        // `gct_direct_call`); `shadowstack.py` `pop_roots` rewrites the
        // frame before the next use.
        f = frame_anchor.live();
        match step_result {
            Ok(StepResult::Continue) | Ok(StepResult::CloseLoop { loop_header_pc: _ }) => {
                next_instr = unsafe { &*f }.next_instr();
            }
            Ok(StepResult::Return(result)) => return Ok(result),
            Ok(StepResult::Yield(result)) => {
                // interp_jit.py PyFrame.dispatch `except Yield`: a suspended
                // frame outlives this portal invocation, so eagerly publish
                // its redirected fields. Ordinary Return deliberately keeps
                // the FORCE_TOKEN/GUARD_NOT_FORCED_2 lazy protocol.
                let _ = majit_metainterp::jit::hint_force_virtualizable(f);
                return Ok(result);
            }
            Err(mut err) => {
                let handler_pc = handle_exception(unsafe { &mut *f }, &mut err);
                if handler_pc >= 0 {
                    next_instr = handler_pc as usize;
                    f = frame_anchor.live();
                    continue;
                }
                return Err(err);
            }
        }
    }
}

/// CPython 3.14's failed-attribute refcount boundary: once `LOAD_ATTR` has
/// popped a finalizable receiver, an otherwise-unreferenced temporary runs its
/// finalizer before the surrounding exception handler continues. This is
/// observable in `test_io.test_error_through_destructor` for both native and
/// `_pyio` streams.
///
/// PyPy's `UserDelAction` only drains the queue; the collect that discovers a
/// just-popped temporary is the 3.14 adaptation. Arm only when this object is
/// itself registered for a finalizer. An MRO `__del__` lookup is the wrong
/// predicate: many types expose `__del__` without `register_finalizer` ever
/// seeing the instance, and a collect then finds nothing to run. A live
/// registered receiver (`f.xyzzy`) still triggers the collect, but stays
/// reachable so its finalizer does not run.
#[majit_macros::dont_look_inside]
pub(crate) fn finalize_failed_attr_receiver_now(obj: PyObjectRef) -> bool {
    !obj.is_null() && majit_gc::gc_object_finalizer_pending(obj as usize)
}

impl SharedOpcodeHandler for PyFrame {
    type Value = PyObjectRef;

    type Anchor = FrameAnchor;

    fn anchor(&mut self) -> Self::Anchor {
        FrameAnchor::new(self)
    }

    fn push_anchored(anchor: &Self::Anchor, value: Self::Value) -> Result<(), PyError> {
        // A JIT-created frame lives in the nursery and the allocating step may
        // have relocated it; push onto the forwarded live frame.
        unsafe { &mut *anchor.live() }.push_on_self(value);
        Ok(())
    }

    fn live_handler(anchor: &Self::Anchor) -> *mut Self {
        anchor.live()
    }

    fn push_value(&mut self, value: Self::Value) -> Result<(), PyError> {
        self.push(value);
        Ok(())
    }

    fn pop_value(&mut self) -> Result<Self::Value, PyError> {
        Ok(self.pop())
    }

    fn peek_at(&mut self, depth: usize) -> Result<Self::Value, PyError> {
        Ok(PyFrame::peek_at(self, depth))
    }

    /// `pyopcode.py MAKE_FUNCTION` is `@jit.unroll_safe`.
    #[majit_macros::unroll_safe]
    fn make_function(&mut self, code_obj: Self::Value) -> Result<Self::Value, PyError> {
        // `pypy/interpreter/pyopcode.py MAKE_FUNCTION` stamps
        // `func.w_func_globals = self.w_globals` from the running
        // frame's dict object directly.  Pyre resolves the same
        // canonical sibling via `get_w_globals()` and threads it
        // through `make_function_from_code_obj_with_globals_obj` so
        // the freshly-created function's `__globals__` identity IS
        // the frame's view, with no second resolution that could surface a
        // different dict object.
        let w_globals = self.get_w_globals();
        // Capture the globals OBJECT only; the raw `*mut DictStorage` is
        // recovered from the object via the proxy back-link wherever a frame
        // built from this function still needs it.  Threading a raw here is
        // what dangled exec-defined functions when the exec temp storage was
        // freed (the `GlobalsBinding` leak), so it is dropped.
        Ok(crate::runtime_ops::make_function_from_code_obj_with_globals_obj(code_obj, w_globals))
    }

    fn call_callable(
        &mut self,
        callable: Self::Value,
        args: &[Self::Value],
    ) -> Result<Self::Value, PyError> {
        if args.is_empty() {
            let value = crate::call::call_zero_arg_in_frame(self as *mut PyFrame, callable);
            if value.is_null() {
                return Err(
                    crate::call::take_call_error().unwrap_or(PyError::type_error("call failed"))
                );
            }
            return Ok(value);
        }
        if args.len() == 1 {
            let value = crate::call::call_one_arg_in_frame(self as *mut PyFrame, callable, args[0]);
            if value.is_null() {
                return Err(
                    crate::call::take_call_error().unwrap_or(PyError::type_error("call failed"))
                );
            }
            return Ok(value);
        }
        call_callable(self, callable, args)
    }

    fn call_callable_zero(&mut self, callable: Self::Value) -> Result<Self::Value, PyError> {
        let value = crate::call::call_zero_arg_in_frame(self as *mut PyFrame, callable);
        if value.is_null() {
            return Err(
                crate::call::take_call_error().unwrap_or(PyError::type_error("call failed"))
            );
        }
        Ok(value)
    }

    fn call_callable_one(
        &mut self,
        callable: Self::Value,
        arg: Self::Value,
    ) -> Result<Self::Value, PyError> {
        let value = crate::call::call_one_arg_in_frame(self as *mut PyFrame, callable, arg);
        if value.is_null() {
            return Err(
                crate::call::take_call_error().unwrap_or(PyError::type_error("call failed"))
            );
        }
        Ok(value)
    }

    fn build_list(&mut self, items: &[Self::Value]) -> Result<Self::Value, PyError> {
        Ok(build_list_from_refs(items))
    }

    fn build_tuple(&mut self, items: &[Self::Value]) -> Result<Self::Value, PyError> {
        Ok(build_tuple_from_refs(items))
    }

    /// `pyopcode.py BUILD_MAP` is `@jit.unroll_safe`.
    #[majit_macros::unroll_safe]
    fn build_map(&mut self, items: &[Self::Value]) -> Result<Self::Value, PyError> {
        build_map_from_refs(items)
    }

    fn store_subscr(
        &mut self,
        mut obj: Self::Value,
        mut key: Self::Value,
        mut value: Self::Value,
    ) -> Result<(), PyError> {
        // pyopcode.py STORE_SUBSCR: pop then space.setitem. The three
        // livevars are rooted across that collecting call
        // (framework.py gct_direct_call / shadowstack.py push_roots).
        pyre_object::with_roots!(obj, key, value => setitem(obj, key, value)).map(|_| ())
    }

    fn list_append(
        &mut self,
        mut list: Self::Value,
        mut value: Self::Value,
    ) -> Result<(), PyError> {
        // pyopcode.py LIST_APPEND: popvalue then peekvalue then
        // space.call_method(v, 'append', w).
        pyre_object::with_roots!(list, value => unsafe { w_list_append(list, value) });
        if pyre_object::gc_hook::gc_alloc_failed_pending() {
            return Err(crate::runtime_ops::fetch_memory_error());
        }
        Ok(())
    }

    fn unpack_sequence(&mut self, seq: Self::Value, count: usize) -> Result<Self::Value, PyError> {
        crate::runtime_ops::unpack_sequence_exact_tos_tuple(seq, count)
    }

    fn unpack_tuple_item(tuple: Self::Value, index: usize) -> Self::Value {
        crate::runtime_ops::unpack_tuple_item(tuple, index)
    }

    fn load_attr(&mut self, obj: Self::Value, name: &str) -> Result<Self::Value, PyError> {
        // The receiver is already off the value stack, so this local is the
        // only thing keeping it reachable while `getattr_str` runs arbitrary
        // Python — and the failing branch below still has to read its type.
        let roots = pyre_object::gc_roots::push_roots();
        let base = roots.base();
        let obj = roots.pin_root(obj);
        let anchor = FrameAnchor::new(self);
        match getattr_str(obj, name) {
            Ok(value) => Ok(value),
            Err(err) => {
                if finalize_failed_attr_receiver_now(roots.get(base)) {
                    // Keep this write on the live virtualizable red frame.  The
                    // opaque helper only answers the semantic type question;
                    // writing `frame.flags` inside it would race the JIT's
                    // register-resident copy of the same field.
                    unsafe { &mut *anchor.live() }.defer_failed_attr_until_pop_except();
                }
                Err(err)
            }
        }
    }

    fn load_special_attr(&mut self, obj: Self::Value, name: &str) -> Result<Self::Value, PyError> {
        crate::baseobjspace::load_special_resolve(obj, name)
    }

    fn store_attr(
        &mut self,
        mut obj: Self::Value,
        name: &str,
        mut value: Self::Value,
    ) -> Result<(), PyError> {
        // pyopcode.py STORE_ATTR: pop then space.setattr. Root the popped
        // livevars across that collecting call (shadowstack.py push_roots).
        pyre_object::with_roots!(obj, value => setattr_str(obj, name, value)).map(|_| ())
    }
}

impl LocalOpcodeHandler for PyFrame {
    fn load_local_value(&mut self, idx: usize) -> Result<Self::Value, PyError> {
        Ok(locals_w!(self)[idx])
    }

    fn load_local_checked_value(&mut self, idx: usize) -> Result<Self::Value, PyError> {
        let value = locals_w!(self)[idx];
        if value.is_null() {
            // `pyopcode.py LOAD_FAST` → `_load_fast_failed`. Name resolution
            // stays on the failure path only so the varnames read stays out
            // of the non-raising path.
            return Err(self._load_fast_failed(idx));
        }
        // Cell objects are valid even if their contents are PY_NULL
        // (needed for __class__ cell during class body execution).
        // The cell itself is non-null, so the check above passes.
        Ok(value)
    }

    fn store_local_value(&mut self, idx: usize, value: Self::Value) -> Result<(), PyError> {
        // STORE_FAST always writes directly to the slot.
        // Cell content updates use STORE_DEREF, not STORE_FAST.
        self.set_locals_w(idx, value);
        Ok(())
    }
}

impl NamespaceOpcodeHandler for PyFrame {
    /// PyPy: LOAD_NAME checks locals first (class body), then globals,
    /// then `__builtins__` via `load_global_value`'s fallback chain
    /// (pypy/interpreter/pyopcode.py LOAD_NAME → load_global).
    ///
    /// Non-dict mapping locals (`exec(src, g, mapping)`,
    /// `pypy/interpreter/pyopcode.py ensure_ns`) bypass the
    /// `*mut DictStorage` fast path and route through
    /// `space.getitem(w_locals, name)` directly per PyPy
    /// `pyopcode.py:LOAD_NAME` `space.finditem_str(w_locals, name)`.
    fn load_name_value(&mut self, name: &str, nameindex: usize) -> Result<Self::Value, PyError> {
        let mut w_locals = self.get_w_locals();
        if !w_locals.is_null() {
            // At module scope `initialize_frame_scopes` binds `w_locals` to the
            // very same object as `w_globals`, so the locals probe here is a
            // redundant copy of the globals lookup `load_global_value` runs
            // next: same dict, same builtins fallback, identical result. Skip
            // it when they are identical — both to avoid the double lookup and,
            // critically, to avoid materializing a throwaway `w_str` key on
            // every module-loop LOAD_NAME (`load_global_value` already probes
            // the globals dict borrow-based via `getitem_str` + the cell cache).
            let w_globals = self.get_w_globals();
            if !std::ptr::eq(w_locals, w_globals) {
                // pyopcode.py:967-968 `w_value = space.finditem_str(
                // self.getorcreatedebug().w_locals, varname)`. The probe is
                // `finditem_str`, not `getitem`: an exact dict answers from its
                // strategy with the borrowed key, so neither the wrapped key nor
                // a KeyError is built. A class body reads every one of its names
                // through here, and the names it does not bind itself — a module
                // global, a builtin — miss on every pass, which is the miss that
                // shortcut exists for. `finditem_str` keeps a dict subclass on
                // the generic path, where a `__getitem__` or `__missing__`
                // override still runs.
                // `pyopcode.py w_varname = self.getname_w(nameindex)`:
                // the generic arm names its key through `co_names_w`, so a
                // namespace that cannot use the borrowed-key shortcut — a
                // `dict` subclass, a non-dict mapping — wraps no key of its own
                // per execution either.
                let anchor = FrameAnchor::new(self);
                if let Some(value) = pyre_object::with_roots!(w_locals =>
                    crate::baseobjspace::finditem_str_named(
                        w_locals,
                        name,
                        self.getcode_w(),
                        nameindex,
                    )
                )? {
                    return crate::lazyimport::maybe_reify_str(value, name, w_locals);
                }
                // pyopcode.py LOAD_NAME: a missing locals entry falls through
                // to LOAD_GLOBAL_cached. shadowstack.py pop_roots rewrites
                // `self` across finditem_str.
                return unsafe { &mut *anchor.live() }.load_global_value(name, nameindex);
            }
            return self.load_global_value(name, nameindex);
        }
        // No locals mapping bound (degenerate): fall through to globals.
        self.load_global_value(name, nameindex)
    }

    /// pyopcode.py STORE_NAME —
    /// `space.setitem_str(self.getorcreatedebug().w_locals, varname, w_value)`.
    ///
    /// `nameindex` addresses the `co_names_w` slot naming the key on the
    /// non-dict-mapping arm below; callers holding no index pass
    /// [`crate::pyopcode::NO_NAMEINDEX`].
    ///
    /// Writes straight to `w_locals` (the class namespace, or — at module
    /// scope — the globals dict). It must NOT route through `getdictscope`:
    /// that runs `fast2locals`, which would erase a module frame's
    /// `CO_FAST_HIDDEN` inlined-comprehension locals (their fast slot is NULL,
    /// the binding lives in `w_locals` via STORE_NAME) on every store.
    fn store_name_value(
        &mut self,
        name: &str,
        nameindex: usize,
        value: Self::Value,
    ) -> Result<(), PyError> {
        // Three allocations sit between the opcode's `pop_value` and the store:
        // `get_or_create_w_locals` when the frame has no mapping yet, and
        // `named_key_hash` / `w_code_getname_w_or_new` when the `co_names_w`
        // slot is not realized.  The popped value's only name is this word,
        // and `w_code` is live across `store_name_into_dict`.
        // Pin the frame first: `get_or_create_w_locals` collects
        // (`pyframe.py getorcreatedebug` / `space.newdict`), and
        // shadowstack.py pop_roots rewrites that GCREF before `getcode_w`.
        let roots = pyre_object::gc_roots::push_roots();
        let frame_slot = roots.base();
        let _ = roots.pin_root(self as *mut PyFrame as PyObjectRef);
        let _ = roots.pin_root(value);
        let w_locals =
            unsafe { &mut *(roots.get(frame_slot) as *mut PyFrame) }.get_or_create_w_locals()?;
        let w_code = unsafe { &*(roots.get(frame_slot) as *mut PyFrame) }.getcode_w();
        let value = roots.get(frame_slot + 1);
        let base = roots.pin_roots(&[value, w_locals, w_code]);
        let hash = crate::baseobjspace::named_key_hash(name, roots.get(base + 2), nameindex);
        if store_name_into_dict(roots.get(base + 1), name, hash, roots.get(base)) {
            if pyre_object::gc_hook::gc_alloc_failed_pending() {
                return Err(crate::runtime_ops::fetch_memory_error());
            }
            return Ok(());
        }
        let w_code = roots.get(base + 2);
        let key = unsafe { crate::pycode::w_code_getname_w_or_new(w_code, nameindex, name) };
        crate::baseobjspace::setitem(roots.get(base + 1), key, roots.get(base))?;
        Ok(())
    }

    /// pypy/interpreter/pyopcode.py STORE_GLOBAL — bypasses w_locals
    /// and writes directly into w_globals so `exec("global x; x = 1", g, l)`
    /// lands `x` in `g` even when `l != g`.
    ///
    /// `nameindex` names the key through `co_names_w` on the dict-subclass arm;
    /// callers holding no index pass [`crate::pyopcode::NO_NAMEINDEX`].
    fn store_global_value(
        &mut self,
        name: &str,
        nameindex: usize,
        value: Self::Value,
    ) -> Result<(), PyError> {
        // `named_key_hash` / `w_code_getname_w_or_new` realize the name when
        // the `co_names_w` slot is not, and the mapping's own `__setitem__`
        // runs Python: the popped value's only name is this word.
        let w_globals = self.get_w_globals();
        let w_code = self.getcode_w();
        let roots = pyre_object::gc_roots::push_roots();
        let base = roots.pin_roots(&[value, w_globals, w_code]);
        let hash = crate::baseobjspace::named_key_hash(name, roots.get(base + 2), nameindex);
        let w_globals = roots.get(base + 1);
        if !w_globals.is_null() {
            if store_name_into_dict(w_globals, name, hash, roots.get(base)) {
                if pyre_object::gc_hook::gc_alloc_failed_pending() {
                    return Err(crate::runtime_ops::fetch_memory_error());
                }
            } else {
                let w_code = roots.get(base + 2);
                let key =
                    unsafe { crate::pycode::w_code_getname_w_or_new(w_code, nameindex, name) };
                crate::baseobjspace::setitem(roots.get(base + 1), key, roots.get(base))?;
            }
        }
        Ok(())
    }

    /// pypy/interpreter/pyopcode.py `_load_global` — first reads
    /// `w_globals`, then falls back to `self.get_builtin().getdictvalue
    /// (space, varname)`.  PyPy's `get_builtin()` returns the `Module`
    /// chosen at frame-creation time by `pick_builtin(w_globals)`
    /// (`pyframe.py` + `pypy/module/__builtin__/moduledef.py`),
    /// so `exec("x = len", {"__builtins__": {}})` raises `NameError`
    /// because the empty dict is the picked builtin.
    fn load_global_value(&mut self, name: &str, nameindex: usize) -> Result<Self::Value, PyError> {
        // `celldict.py _LOAD_GLOBAL_cached`: under the JIT, or when the
        // frame's globals is not the pycode's first-seen globals, the whole
        // cached path is bypassed via `_load_global_fallback` — both the
        // per-pycode `_globals_caches[nameindex]` slot and the strategy-level
        // `get_global_cache(varname)` install, because both would attach a
        // cache to a module that is not the one being executed.  Identity is
        // `pycode.w_globals is self.get_w_globals_storage()` — the wrapped
        // dict OBJECT on both sides (`w_code_get_w_globals` vs the frame's
        // `w_globals`).  Positive form (`load_attr_cached`) keeps the
        // annotator off the bare-`!` hazard; `we_are_jitted()` folds to
        // `ConstBool(true)` so the cache arm and its `Arc<Mutex<GlobalCache>>`
        // chase are dead-code-eliminated on the lifted graph.
        // Pin the frame: `finditem_str` / `get_builtin` collect, and
        // shadowstack.py pop_roots rewrites that GCREF before `getcode_w`
        // (`pyopcode.py` `_load_global`). `pin_root` rather than
        // `FrameAnchor.live()`: the latter is `dont_look_inside` and would
        // Skip this looked-inside graph.
        let roots = pyre_object::gc_roots::push_roots();
        let frame_slot = roots.base();
        let _ = roots.pin_root(self as *mut PyFrame as PyObjectRef);
        let mut w_globals = unsafe { &*(roots.get(frame_slot) as *mut PyFrame) }.get_w_globals();
        let use_cache = if majit_metainterp::jit::we_are_jitted() {
            false
        } else {
            unsafe {
                let pycode = (*(roots.get(frame_slot) as *mut PyFrame)).pycode as PyObjectRef;
                let cwo = crate::pycode::w_code_get_w_globals(pycode);
                !cwo.is_null()
                    && std::ptr::eq(cwo, w_globals)
                    && !w_globals.is_null()
                    && pyre_object::dictmultiobject::is_module_dict(w_globals)
            }
        };
        // `_load_global` (pyopcode.py) reads the builtins through the METHOD
        // `self.get_builtin()`, not the raw `builtin` field.  The field is
        // unset except on honored frames; `get_builtin` falls back to
        // `space.builtin` when it is unset, so a JIT-materialized frame with
        // a null field still sees the space builtin.  Reading the raw field
        // made the builtins leg silently find nothing there, raising
        // `NameError` for a builtin that plainly exists.
        if use_cache
            && let Some(value) = unsafe {
                load_global_cache_hit(
                    (*(roots.get(frame_slot) as *mut PyFrame)).pycode as PyObjectRef,
                    nameindex,
                )
            }
        {
            return crate::lazyimport::maybe_reify_str(value, name, w_globals);
        }
        if use_cache {
            let mut w_builtin = pyre_object::with_roots!(w_globals => {
                unsafe { &*(roots.get(frame_slot) as *mut PyFrame) }.get_builtin()
            });
            let cache_hit: Option<PyObjectRef> = unsafe {
                pyre_object::with_roots!(w_builtin, w_globals => load_global_via_cache(
                    w_globals,
                    w_builtin,
                    name,
                    (*(roots.get(frame_slot) as *mut PyFrame)).pycode as PyObjectRef,
                    nameindex,
                ))
            }?;
            if let Some(value) = cache_hit {
                return crate::lazyimport::maybe_reify_str(value, name, w_globals);
            }
        }
        // `_load_global_fallback` → `_load_global` (`pyopcode.py`):
        // `varname = self.getname_u(nameindex)` then
        // `space.finditem_str(self.get_w_globals(), varname)`.  finditem_str
        // takes a borrowed-string fast path for real W_DictObject /
        // W_ModuleDictObject layouts and dispatches a dict subclass through
        // the general mapping object, so a raising key `__eq__` propagates
        // instead of being swallowed as a miss.  A cached miss lands here too
        // and finds nothing again before the `NameError`.
        // `getname_u` is `text_w(getname_w(index))`; `getname_w` reads
        // `self.getcode().co_names_w`. `getname_u` re-reads `getcode_w` at each probe:
        // `get_builtin` can collect, and a copied W_Code pointer would go stale.
        // Unique look-inside (`we_are_jitted` ConstBool(true) on the lifted
        // graph) must pass that STR, not `code.names[idx].as_ref()` interned
        // `&str` identity-aliased as Str (`load_attr_cached` jitted arm).
        let varname = if majit_metainterp::jit::we_are_jitted() {
            pyre_object::with_roots!(w_globals => unsafe { &*(roots.get(frame_slot) as *mut PyFrame) }.getname_u(nameindex))?
        } else {
            name
        };
        if !w_globals.is_null()
            && let Some(value) = pyre_object::with_roots!(w_globals =>
                crate::baseobjspace::finditem_str_named(
                    w_globals,
                    varname,
                    unsafe { &*(roots.get(frame_slot) as *mut PyFrame) }.getcode_w(),
                    nameindex,
                )
            )?
        {
            return crate::lazyimport::maybe_reify_str(value, varname, w_globals);
        }
        // `self.get_builtin().getdictvalue(space, varname)`.
        // `pyopcode.py _load_global` reaches this only after the globals
        // probe misses. In particular, the jitted cache-bypass path must
        // not materialize or read a builtin module for a globals hit.
        let w_builtin = pyre_object::with_roots!(w_globals => {
            unsafe { &*(roots.get(frame_slot) as *mut PyFrame) }.get_builtin()
        });
        if !w_builtin.is_null() && unsafe { pyre_object::is_module(w_builtin) } {
            let mut w_dict = unsafe { pyre_object::w_module_get_w_dict(w_builtin) };
            if !w_dict.is_null()
                && let Some(value) = pyre_object::with_roots!(w_dict =>
                    crate::baseobjspace::finditem_str_named(
                        w_dict,
                        varname,
                        unsafe { &*(roots.get(frame_slot) as *mut PyFrame) }.getcode_w(),
                        nameindex,
                    )
                )?
            {
                return crate::lazyimport::maybe_reify_str(value, varname, w_dict);
            }
        }
        // `pyopcode.py _load_global_failed`: NameError.
        Err(PyError::oefmt_name_error_text(
            format!("name '{varname}' is not defined"),
            varname,
        ))
    }

    fn null_value(&mut self) -> Result<Self::Value, PyError> {
        Ok(PY_NULL)
    }
}

/// `pyopcode.py _load_global_failed` — `@dont_inline`.
///
/// `_load_global` wraps `varname` with `space.newtext` and hands the
/// `W_Root` to this helper. Formatting here keeps `format!` /
/// `stroruni.concat` out of the inlined lookup graph: a borrowed `&str`
/// name is two words and a residual concat would see a null GCREF.
#[majit_macros::dont_look_inside]
pub(crate) fn load_global_failed(w_varname: PyObjectRef) -> PyError {
    let name = unsafe { pyre_object::unicodeobject::w_str_get_wtf8(w_varname) };
    PyError::oefmt_name_error(format!("name '{name}' is not defined"), w_varname)
}

impl StackOpcodeHandler for PyFrame {
    /// `pyopcode.py SWAP` is `@jit.unroll_safe`.
    #[majit_macros::unroll_safe]
    fn swap_values(&mut self, depth: usize) -> Result<(), PyError> {
        // `pyopcode.py SWAP`, peek/settop element-wise.  A
        // `<[T]>::swap` call hands the locals array to a callee, which the
        // codewriter can only residualize; the element-wise spelling stays
        // native array operations, and it is what the preceding comment
        // already claimed this function did.
        //
        // `assert oparg >= 2` is upstream's own precondition, and it is what
        // makes both indices known non-negative to the annotator.
        assert!(depth >= 2);
        // Both halves go through the `maybe_none` read: a stack slot holds
        // NULL while an inlined comprehension runs, where
        // `LOAD_FAST_AND_CLEAR` pushed an unbound local and cleared its slot.
        let w_top = self.peekvalue_maybe_none(0);
        let w_other = self.peekvalue_maybe_none(depth - 1);
        // The first store overwrites the only stack slot still holding
        // `w_top`.  `FixedObjectArray::set_ref` roots its receiver and the
        // value it was handed, and nothing else, across a barrier that can
        // wait behind a foreign collection — so an unrooted `w_top` would be
        // stale by the second store.  The GC transform carries every live
        // variable on the shadow stack across that point; spell the same
        // thing out here and read `w_top` back.
        let roots = pyre_object::gc_roots::push_roots();
        let top_slot = roots.base();
        let _ = roots.pin_root(w_top);
        self.settopvalue(w_other, 0);
        self.settopvalue(roots.get(top_slot), depth - 1);
        Ok(())
    }
}

/// `celldict.py _LOAD_GLOBAL_cached` slow-path: consult the
/// W_ModuleDictObject's `mstrategy.get_global_cache` for `name`,
/// chaining through `cache.builtincache` to the `__builtins__` Module
/// on a globals miss.  Returns `None` when the name is absent from
/// both globals and builtins.
///
/// Public extern alias so `runtime_ops::jit_load_name_from_namespace`
/// can reuse this cache path on a globals miss.
///
/// # Safety
/// `w_module_dict` must be a valid W_ModuleDictObject; `w_builtin`
/// may be null or a valid Module; `name` is the requested str key.
pub unsafe fn load_global_via_cache_extern(
    w_module_dict: PyObjectRef,
    w_builtin: PyObjectRef,
    name: &str,
) -> Option<PyObjectRef> {
    // JIT extern path: discard `space.finditem_str`'s `PyError` because
    // the C-ABI signature has no error channel.  For the builtins dict
    // (the only call site that can raise here in practice), `finditem_str`
    // only raises on a non-dict mapping with custom `__getitem__` — never
    // for the W_DictObject / W_ModuleDictObject backing real builtins.
    match unsafe { load_global_via_cache(w_module_dict, w_builtin, name, std::ptr::null_mut(), 0) }
    {
        Ok(v) => v,
        Err(_) => None,
    }
}

/// `pyopcode.py space.setitem_str(w_ns, varname, w_value)` on a real
/// `W_DictObject` / `W_ModuleDictObject`. `varname` is an rpython `str`
/// (one GCREF); the wrapped `co_names_w` name is that word.
///
/// Answers `false` when `w_ns` is not a dict, leaving the caller on the
/// object-keyed path. `hash` is `ll_strhash` of the shared name string.
/// `ModuleDictStrategy.setitem_str` is void and can raise MemoryError; callers check `gc_alloc_failed_pending` after it, the `exceptiontransform.py gen_exc_check` shape, which the annotator folds out of the jitcode.
fn store_name_into_dict(w_ns: PyObjectRef, name: &str, hash: i64, value: PyObjectRef) -> bool {
    if !unsafe { pyre_object::is_dict(w_ns) } {
        return false;
    }
    unsafe {
        pyre_object::dictmultiobject::w_dict_setitem_str_hashed(w_ns, name, hash, value);
    }
    true
}

/// STORE_NAME for a caller holding the wrapped name rather than a `co_names_w`
/// index — the JIT's `bh_store_name_fn`, whose `w_name` operand is the trace's
/// own `box_str_constant`.
///
/// Naming the key from that constant is what keeps the mapping arm from minting
/// an immortal `w_str` per execution, the job `co_names_w` (`pycode.py:127-129`)
/// does for the interpreter; the residual carries no index to reach a slot with.
///
/// # Safety
/// `w_name` must point to a valid `str` object.
#[inline(never)]
pub unsafe fn store_name_value_w(
    frame: &mut PyFrame,
    w_name: PyObjectRef,
    value: PyObjectRef,
) -> Result<(), PyError> {
    // `get_or_create_w_locals` allocates a mapping for a frame that has none,
    // so it collects; reach it before the key's payload is borrowed, because a
    // `&str` into a moved object outlives nothing.
    let roots = pyre_object::gc_roots::push_roots();
    let name_slot = roots.base();
    let _ = roots.pin_root(w_name);
    let value_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(value);
    let w_locals = frame.get_or_create_w_locals()?;
    let locals_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(w_locals);
    let w_name = roots.get(name_slot);
    let value = roots.get(value_slot);
    let w_locals = roots.get(locals_slot);
    // `pyopcode.py STORE_NAME` is `space.setitem_str(w_locals, name, w)`.
    // Hash is 0: `ModuleDictStrategy.setitem_str` discards it, and a
    // non-module mapping hashes the borrowed bytes (`store_name_into_dict`).
    // A lone surrogate has no `&str` dict key. `setitem` below keeps the
    // object (`W_UnicodeObject.text_w` returns the buffer verbatim).
    if let Some(name) = unsafe { pyre_object::unicodeobject::w_str_get_value_opt(w_name) }
        && store_name_into_dict(w_locals, name, 0, value)
    {
        if pyre_object::gc_hook::gc_alloc_failed_pending() {
            return Err(crate::runtime_ops::fetch_memory_error());
        }
        return Ok(());
    }
    crate::baseobjspace::setitem(w_locals, w_name, value)?;
    Ok(())
}

/// DELETE_NAME counterpart of [`store_name_value_w`], for the JIT's
/// `bh_delete_name_fn`.  The trace already holds the key object, so it deletes
/// through that rather than naming the key again.
///
/// # Safety
/// `w_name` must point to a valid `str` object.
pub unsafe fn delete_name_w(frame: &mut PyFrame, w_name: PyObjectRef) -> Result<(), PyError> {
    // `get_or_create_w_locals` allocates for a frame with no mapping and
    // `delitem` runs a mapping's `__delitem__`; both collect, and the key is
    // read after each.
    let roots = pyre_object::gc_roots::push_roots();
    let name_slot = roots.base();
    let _ = roots.pin_root(w_name);
    let w_locals = frame.get_or_create_w_locals()?;
    crate::baseobjspace::delitem(w_locals, roots.get(name_slot)).map_err(|err| {
        if matches!(err.kind, PyErrorKind::KeyError) {
            let w_name = roots.get(name_slot);
            match unsafe { pyre_object::unicodeobject::w_str_get_value_opt(w_name) } {
                Some(name) => {
                    PyError::oefmt_name_error_text(format!("name '{name}' is not defined"), name)
                }
                None => {
                    let text = unsafe { pyre_object::unicodeobject::w_str_get_wtf8(w_name) };
                    let mut msg = rustpython_wtf8::Wtf8Buf::from("name '");
                    msg.push_wtf8(text);
                    msg.push_str("' is not defined");
                    let mut err = PyError::new(PyErrorKind::NameError, msg);
                    err.set_w_name_context(w_name);
                    err
                }
            }
        } else {
            err
        }
    })
}

/// STORE_GLOBAL counterpart of [`store_name_value_w`], for the JIT's
/// `bh_store_global_fn`.  `pyopcode.py` writes straight into `w_globals`.
///
/// # Safety
/// `w_name` must point to a valid `str` object.
#[inline(never)]
pub unsafe fn store_global_value_w(
    frame: &mut PyFrame,
    mut w_name: PyObjectRef,
    mut value: PyObjectRef,
) -> Result<(), PyError> {
    // `pyopcode.py STORE_GLOBAL` keeps the name, value and globals in
    // GC-traced frame/argument slots. Hash is 0: `ModuleDictStrategy.setitem_str`
    // discards it, and a non-module mapping hashes the borrowed bytes
    // (`store_name_into_dict`). Avoid `is_some_and` so the walker does not
    // record a synthetic closure ctor (`pyframe.py get_f_trace_opcodes`).
    let mut w_globals = frame.get_w_globals();
    if !w_globals.is_null() {
        let stored = pyre_object::with_roots!(value, w_globals, w_name => unsafe {
            match pyre_object::unicodeobject::w_str_get_value_opt(w_name) {
                Some(name) => store_name_into_dict(w_globals, name, 0, value),
                None => false,
            }
        });
        if stored {
            if pyre_object::gc_hook::gc_alloc_failed_pending() {
                return Err(crate::runtime_ops::fetch_memory_error());
            }
        } else {
            crate::baseobjspace::setitem(w_globals, w_name, value)?;
        }
    }
    Ok(())
}

/// `celldict.py _LOAD_GLOBAL_cached`: the `cache.getvalue(space)` and
/// `builtincache.getvalue(space)` hits, which run before
/// `load_global_via_cache` roots its operands; every other outcome falls
/// through to it.  The cell is copied out under the cache mutex and unwrapped
/// after the mutex is released, because unwrapping an `IntMutableCell`
/// allocates.  Residual for the same reason as `load_global_via_cache`.
#[majit_macros::dont_look_inside]
#[inline]
unsafe fn load_global_cache_hit(pycode: PyObjectRef, nameindex: usize) -> Option<PyObjectRef> {
    let cache = unsafe { crate::pycode::w_code_globals_caches_get(pycode, nameindex) }?;
    let cell = {
        let c = cache.lock();
        match c.cell {
            Some(v) => v,
            None if c.valid => c.builtincache.as_ref()?.lock().cell?,
            None => return None,
        }
    };
    Some(unsafe { pyre_object::celldict::unwrap_cell(cell) })
}

/// `celldict.py _LOAD_GLOBAL_cached`.  When `pycode` is
/// non-null, `pycode._globals_caches[nameindex]` is consulted before
/// `mstrategy.get_global_cache(name)`; on the slow path, the resolved
/// `cache.ref` (`celldict.py/353`) is installed into the slot.
///
/// Returns `Ok(Some(value))` on cache hit (globals or chained builtin),
/// `Ok(None)` on full miss, `Err(_)` when `space.finditem_str` raises
/// during the builtins fallback (`baseobjspace.py
/// W_Root.getdictvalue` → `space.finditem_str`).
///
/// The `GlobalCache` chase walks an `Arc<Mutex<GlobalCache>>` cache
/// structure the tracer cannot model (its `deref` reads past the
/// refcount / borrow-flag header, not a value-model identity).
/// `celldict.py _LOAD_GLOBAL_cached` bypasses the whole cache
/// under `jit.we_are_jitted()`, resolving the builtin through
/// `space.finditem_str` instead, so the cache is off-trace plumbing;
/// residualize it (`@jit.dont_look_inside`) like the sibling
/// `load_attr_caching`.
#[majit_macros::dont_look_inside]
unsafe fn load_global_via_cache(
    w_module_dict: PyObjectRef,
    w_builtin: PyObjectRef,
    name: &str,
    pycode: PyObjectRef,
    nameindex: usize,
) -> Result<Option<PyObjectRef>, PyError> {
    use pyre_object::celldict::unwrap_cell;
    use pyre_object::dictmultiobject::{DictOperationGuard, W_ModuleDictObject};
    let module_guard = DictOperationGuard::new2(w_module_dict, w_builtin, pycode);
    let mut w_module_dict = module_guard.root(0);
    let mut w_builtin = module_guard.root(1);
    let mut pycode = module_guard.root(2);
    // Body is a chain of unsafe-fn / raw-ptr ops on caller-supplied
    // PyObjectRefs; SAFETY contract is on the `unsafe fn` signature
    // (caller upholds w_module_dict / pycode / w_builtin validity).
    unsafe {
        // `celldict.py:292-313`: per-name slot fast path.  Read the slot,
        // upgrade the weakref; if the cache is alive, follow cell → builtincache
        // → builtins w_dict before falling through to the strategy lookup.
        if !pycode.is_null()
            && let Some(cache) = crate::pycode::w_code_globals_caches_get(pycode, nameindex)
        {
            // `celldict.py:295-313`: fast-path layout —
            //
            //     w_value = cache.getvalue(self.space)
            //     if w_value is not None:
            //         return w_value
            //     if cache.valid:
            //         builtincache = cache.builtincache
            //         if builtincache is not None:
            //             w_value = builtincache.getvalue(self.space)
            //             if w_value is not None:
            //                 return w_value
            //             # builtin getdictvalue + _load_global_failed
            //
            // The builtins fallback is GATED on `builtincache is not None`:
            // `get_global_cache` attaches one only for a name the globals
            // lack and the builtins hold, so any other miss falls through to
            // the slow path (`# either no cache or an invalid cache`).
            let (cell_opt, valid, bc_opt) = {
                let c = cache.lock();
                (c.cell, c.valid, c.builtincache.clone())
            };
            if let Some(v) = cell_opt {
                return Ok(Some(unwrap_cell(v)));
            }
            if valid && let Some(bc) = bc_opt {
                let bcell = bc.lock().cell;
                if let Some(v) = bcell {
                    return Ok(Some(unwrap_cell(v)));
                }
                // `celldict.py`: the builtin's cell went away, so ask
                // `self.get_builtin().getdictvalue(space, varname)`; the
                // `_load_global_failed` NameError is the caller's on `None`.
                if !w_builtin.is_null() && pyre_object::is_module(w_builtin) {
                    let w_builtin_dict = pyre_object::w_module_get_w_dict(w_builtin);
                    if !w_builtin_dict.is_null() {
                        return crate::baseobjspace::finditem_str(w_builtin_dict, name);
                    }
                }
            }
        }
        let raw = &mut *(w_module_dict as *mut W_ModuleDictObject);
        if raw.mstrategy.is_null() || raw.dstorage.is_null() {
            return Ok(None);
        }
        // `celldict.py ModuleDictStrategy.switch_to_object_strategy` swaps the
        // live strategy, so its module-only global-cache method is no longer
        // available.  Continue through the ordinary mapping lookup just as
        // `_load_global_fallback` does upstream.
        if pyre_object::dictmultiobject::w_module_dict_is_object_strategy(w_module_dict) {
            if let Some(value) = pyre_object::with_roots!(w_builtin =>
                crate::baseobjspace::finditem_str(w_module_dict, name)
            )? {
                return Ok(Some(value));
            }
            if !w_builtin.is_null() && pyre_object::is_module(w_builtin) {
                let w_builtin_dict = pyre_object::w_module_get_w_dict(w_builtin);
                if !w_builtin_dict.is_null() {
                    return crate::baseobjspace::finditem_str(w_builtin_dict, name);
                }
            }
            return Ok(None);
        }
        // `celldict.py:315-322`: the slow-path install just routes through
        // `w_globals.get_global_cache(varname)` and writes
        // `pycode._globals_caches[nameindex] = cache.ref`.
        // `get_global_cache` reads `space.builtin.w_dict` when
        // `honor__builtins__` is off, to attach the builtin's own cache.
        let w_space_builtin_dict = if crate::baseobjspace::HONOR_BUILTINS {
            pyre_object::PY_NULL
        } else {
            crate::baseobjspace::space_builtin_dict()
        };
        let strategy =
            pyre_object::dictmultiobject::w_module_dict_module_strategy_mut(w_module_dict);
        let cache = strategy.get_global_cache(w_module_dict, name, w_space_builtin_dict);
        // `celldict.py:321/353 pycode._globals_caches[nameindex] = cache.ref`.
        if !pycode.is_null() {
            crate::pycode::w_code_globals_caches_set(pycode, nameindex, &cache);
        }
        // `_LOAD_GLOBAL_cached` lines 296-298: cache.getvalue hit.
        let cell_opt = cache.lock().cell;
        if let Some(v) = cell_opt {
            return Ok(Some(unwrap_cell(v)));
        }
        // `_load_global_fallback` → `_load_global` (`pyopcode.py`):
        // when globals miss, route through `self.get_builtin().getdictvalue(
        // space, varname)` which resolves via `space.finditem_str` per
        // `baseobjspace.py W_Root.getdictvalue`.  The caller threads
        // its frame's picked builtin in as `w_builtin`.
        if !w_builtin.is_null() && pyre_object::is_module(w_builtin) {
            let w_builtin_dict = pyre_object::w_module_get_w_dict(w_builtin);
            if !w_builtin_dict.is_null() {
                return crate::baseobjspace::finditem_str(w_builtin_dict, name);
            }
        }
        Ok(None)
    }
}

impl PyFrame {
    /// `pyopcode.py _report_stopiteration_sometimes`.
    ///
    /// ```python
    /// def _report_stopiteration_sometimes(self, w_iterator, operr):
    ///     ...
    ///     if (isinstance(w_iterator, GeneratorOrCoroutine) or
    ///             isinstance(w_iterator, AsyncGenASend) or
    ///             operr.has_any_traceback()):
    ///         self.space.getexecutioncontext().exception_trace(self, operr)
    /// ```
    ///
    /// Upstream calls the three arms "an approximative rule" for a case it
    /// says it cannot emulate.  Counting `exception` events in the consuming
    /// frame under `sys.settrace` on 3.14.6, each row the same on the first
    /// call and on the tenth:
    ///
    /// ```text
    /// for _ in CustomIter():   # Python-level __next__ raising StopIteration
    ///     -> [('__next__', 'StopIteration'), ('consume', 'StopIteration')]
    /// for _ in map(stop, [1]): # native __next__, Python-raised StopIteration
    ///     -> [('stop', 'StopIteration'), ('consume', 'StopIteration')]
    /// for _ in [1]:            -> []
    /// for _ in range(1):       -> []
    /// for _ in iter(step, 3):  -> []
    /// ```
    ///
    /// The traceback arm covers those rows: the report fires when the
    /// StopIteration carries a traceback and not otherwise.  The `map` row is
    /// what settles that this arm is about the traceback rather than about the
    /// iterator's kind: its `__next__` is native, and the event still fires,
    /// because the StopIteration passed through a Python frame on the way out.
    ///
    /// A generator's ending carries no traceback and is the iterator arm's
    /// own row.  3.14 answers it two ways for one code object -- silence on
    /// the first execution, which runs the unspecialised `_FOR_ITER` and jumps
    /// past `END_FOR`, then an event once the loop specialises to
    /// `FOR_ITER_GEN` and the end arrives at `INSTRUMENTED_END_FOR`, where
    /// `monitor_stop_iteration` mints it.  The event it mints is for a
    /// traceback-less StopIteration, so the traceback arm alone cannot reach
    /// it; the iterator arm answers a warm loop the way 3.14 does and a cold
    /// one the way pypy3 does, which is to say the same way every time.
    ///
    /// `pyre/extra_tests/parity_tests/foriter_stopiteration_exception_event.py`
    /// pins the table.
    ///
    /// The exhaustion an iterator signals from Rust never materialises an
    /// exception, so the common loop exit answers `has_any_traceback` false
    /// off a null carrier and never reaches the tracer test.
    fn _report_stopiteration_sometimes(
        &mut self,
        w_iterator: PyObjectRef,
        operr: &mut PyError,
    ) -> Result<(), PyError> {
        let generator = unsafe {
            pyre_object::generator::is_generator_or_coroutine(w_iterator)
                || pyre_object::generator::is_async_gen_asend(w_iterator)
        };
        if !generator && !operr.has_any_traceback() {
            return Ok(());
        }
        let ec = crate::call::getexecutioncontext() as *mut crate::PyExecutionContext;
        if ec.is_null() {
            return Ok(());
        }
        // The tracer runs Python, so the frame it is handed is read off the
        // anchor rather than out of `self`.
        let anchor = FrameAnchor::new(self);
        unsafe { (*ec).exception_trace(anchor.live(), operr) }
    }

    /// Route intrinsic operands through a helper of a module imported on
    /// first use.
    ///
    /// `pop` clears the frame slot, so the operands are livevars of this
    /// native frame alone. Importing runs the module body, and the lookup
    /// and the call run Python, so all three collect: root the operands the
    /// way `build_interpolation_op` roots its pops and read the forwarded
    /// words back for the call.
    ///
    /// Each call site passes a fixed 1- or 2-operand slice (`BUILD_TEMPLATE`,
    /// `_typing` intrinsics). The shadow-stack reload is that same length and
    /// lives in `gc_roots::shadow_stack_copy_range_into_vec`
    /// (`framework.py pop_roots`), so this helper stays loop-free the way an
    /// upstream opcode body is.
    /// Value-level helper shared by `PyFrame::call_module_helper` and the JIT
    /// residuals (`bh_build_template_fn`, `bh_call_intrinsic_1_fn`,
    /// `bh_call_intrinsic_2_fn`) so the interpreter and JIT share one path.
    pub fn call_module_helper_value(
        &mut self,
        module_name: &str,
        helper: &str,
        args: &[PyObjectRef],
    ) -> Result<PyObjectRef, PyError> {
        let _helper_roots = pyre_object::gc_roots::push_roots();
        let args_base = pyre_object::gc_roots::pin_roots(args);
        let anchor = FrameAnchor::new(self);
        let module = self.import_module(module_name)?;
        let module_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(module);
        let func = getattr_str(pyre_object::gc_roots::shadow_stack_get(module_slot), helper)?;
        let func_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(func);
        let mut live = vec![pyre_object::PY_NULL; args.len()];
        pyre_object::gc_roots::shadow_stack_copy_range_into_vec(args_base, &mut live);
        // import_module / getattr_str / the helper call all collect;
        // framework.py gct_direct_call / shadowstack.py pop_roots rewrite
        // the frame before call_callable (pyopcode.py CALL_INTRINSIC_1).
        call_callable(
            unsafe { &mut *anchor.live() },
            pyre_object::gc_roots::shadow_stack_get(func_slot),
            &live,
        )
    }

    fn call_module_helper(
        &mut self,
        module_name: &str,
        helper: &str,
        args: &[PyObjectRef],
    ) -> Result<(), PyError> {
        let anchor = FrameAnchor::new(self);
        let result = self.call_module_helper_value(module_name, helper, args)?;
        Self::push_anchored(&anchor, result)
    }

    /// Value-level `BUILD_INTERPOLATION` body shared by
    /// `PyFrame::build_interpolation_op` and `bh_build_interpolation_fn`.
    pub fn build_interpolation_values(
        &mut self,
        value: PyObjectRef,
        expression: PyObjectRef,
        format_spec: PyObjectRef,
        conversion: u32,
        has_format_spec: bool,
    ) -> Result<PyObjectRef, PyError> {
        let _interp_roots = pyre_object::gc_roots::push_roots();
        let triple = pyre_object::gc_roots::pin_roots(&[format_spec, expression, value]);
        let format_slot = triple;
        let expression_slot = triple + 1;
        let value_slot = triple + 2;
        let anchor = FrameAnchor::new(self);
        if !has_format_spec {
            pyre_object::gc_roots::shadow_stack_set(format_slot, pyre_object::w_str_new(""));
        }
        let conversion_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(pyre_object::w_int_new(conversion as i64));
        let module = unsafe { &mut *anchor.live() }.import_module("_template")?;
        let func = getattr_str(module, "_build_interpolation")?;
        call_callable(
            unsafe { &mut *anchor.live() },
            func,
            &[
                pyre_object::gc_roots::shadow_stack_get(value_slot),
                pyre_object::gc_roots::shadow_stack_get(expression_slot),
                pyre_object::gc_roots::shadow_stack_get(conversion_slot),
                pyre_object::gc_roots::shadow_stack_get(format_slot),
            ],
        )
    }

    /// Value-level `IMPORT_STAR` body shared by `PyFrame::import_star` and
    /// `PyFrame::call_intrinsic_1_value`.
    pub fn import_star_value(&mut self, module: PyObjectRef) -> Result<(), PyError> {
        // `getdictscope` runs fast2locals and the merge lands each name
        // through `setitem`, so the popped module and the mapping are
        // livevars of this frame across both, and the frame itself crosses
        // the merge.
        let roots = pyre_object::gc_roots::push_roots();
        let module_slot = roots.base();
        let _ = roots.pin_root(module);
        let anchor = FrameAnchor::new(self);
        let locals_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = roots.pin_root(unsafe { &mut *anchor.live() }.getdictscope()?);
        crate::importing::import_all_from_w(roots.get(module_slot), roots.get(locals_slot))?;
        unsafe { &mut *anchor.live() }.setdictscope(roots.get(locals_slot), false)?;
        Ok(())
    }

    /// Value-level `CALL_INTRINSIC_1` body shared by `bh_call_intrinsic_1_fn`
    /// with the same helper implementations `OpcodeStepExecutor::call_intrinsic_1`
    /// dispatches to.
    pub fn call_intrinsic_1_value(
        &mut self,
        func: crate::bytecode::IntrinsicFunction1,
        arg: PyObjectRef,
    ) -> Result<PyObjectRef, PyError> {
        use crate::bytecode::IntrinsicFunction1;
        match func {
            IntrinsicFunction1::UnaryPositive => self.unary_positive(arg),
            IntrinsicFunction1::ListToTuple => self.list_to_tuple(arg),
            IntrinsicFunction1::ImportStar => {
                self.import_star_value(arg)?;
                Ok(pyre_object::w_none())
            }
            IntrinsicFunction1::Print => {
                self.print_expr(arg)?;
                Ok(pyre_object::w_none())
            }
            IntrinsicFunction1::StopIterationError => Ok(arg),
            IntrinsicFunction1::AsyncGenWrap => self.async_gen_wrap(arg),
            IntrinsicFunction1::TypeVar => {
                self.call_module_helper_value("_typing", "_intrinsic_typevar", &[arg])
            }
            IntrinsicFunction1::ParamSpec => {
                self.call_module_helper_value("_typing", "_intrinsic_paramspec", &[arg])
            }
            IntrinsicFunction1::TypeVarTuple => {
                self.call_module_helper_value("_typing", "_intrinsic_typevartuple", &[arg])
            }
            IntrinsicFunction1::SubscriptGeneric => {
                self.call_module_helper_value("_typing", "_intrinsic_subscript_generic", &[arg])
            }
            IntrinsicFunction1::TypeAlias => {
                self.call_module_helper_value("_typing", "_intrinsic_typealias", &[arg])
            }
            _ => Err(crate::pyopcode::call_intrinsic_1_err_not_implemented(func)),
        }
    }

    /// Value-level `CALL_INTRINSIC_2` body shared by `bh_call_intrinsic_2_fn`
    /// with the same helper implementations `OpcodeStepExecutor::call_intrinsic_2`
    /// dispatches to.
    pub fn call_intrinsic_2_value(
        &mut self,
        func: crate::bytecode::IntrinsicFunction2,
        arg1: PyObjectRef,
        arg2: PyObjectRef,
    ) -> Result<PyObjectRef, PyError> {
        use crate::bytecode::IntrinsicFunction2;
        match func {
            IntrinsicFunction2::PrepReraiseStar => self.prep_reraise_star(arg1, arg2),
            IntrinsicFunction2::SetFunctionTypeParams => {
                let roots = pyre_object::gc_roots::push_roots();
                let fn_slot = roots.base();
                let _ = roots.pin_root(arg1);
                self.set_function_typeparams(roots.get(fn_slot), arg2)?;
                Ok(roots.get(fn_slot))
            }
            IntrinsicFunction2::TypeVarWithBound => self.call_module_helper_value(
                "_typing",
                "_intrinsic_typevar_with_bound",
                &[arg1, arg2],
            ),
            IntrinsicFunction2::TypeVarWithConstraint => self.call_module_helper_value(
                "_typing",
                "_intrinsic_typevar_with_constraints",
                &[arg1, arg2],
            ),
            IntrinsicFunction2::SetTypeparamDefault => self.call_module_helper_value(
                "_typing",
                "_intrinsic_set_typeparam_default",
                &[arg1, arg2],
            ),
            _ => Err(crate::pyopcode::call_intrinsic_2_err_not_implemented(func)),
        }
    }

    /// Value-level `CHECK_EG_MATCH` body shared by `PyFrame::check_eg_match`
    /// and `bh_check_eg_match_fn`. Returns `(new_tos1, matching)` so the
    /// caller updates the operand stack without mutating the virtualizable
    /// stack inside a residual.
    pub fn check_eg_match_values(
        &mut self,
        exc: PyObjectRef,
        match_type: PyObjectRef,
        last_instr: i64,
    ) -> Result<(PyObjectRef, PyObjectRef), PyError> {
        let roots = pyre_object::gc_roots::push_roots();
        let exc_slot = roots.base();
        let _ = roots.pin_root(exc);
        let type_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = roots.pin_root(match_type);
        let anchor = FrameAnchor::new(self);
        validate_check_eg_match_class(roots.get(type_slot))?;
        let exc_value = roots.get(exc_slot);
        let (matching, rest, wrapped_naked) = if unsafe { pyre_object::is_none(exc_value) } {
            (pyre_object::w_none(), pyre_object::w_none(), false)
        } else {
            crate::builtins::exception_group_match(exc_value, roots.get(type_slot))?
        };
        let result_base = pyre_object::gc_roots::pin_roots(&[matching, rest]);
        let matching = || pyre_object::gc_roots::shadow_stack_get(result_base);
        let rest = || pyre_object::gc_roots::shadow_stack_get(result_base + 1);
        let is_unmatched = unsafe { pyre_object::is_none(matching()) };
        if !is_unmatched {
            set_current_exception(matching());
        }
        if wrapped_naked {
            // The wrapper this opcode just built has an empty traceback, and the
            // exception inside it keeps its own chain, so nothing else ever names
            // this frame on the group.  A group re-raised out of the `except*`
            // clause reports only the frames it passes through afterwards without
            // the entry made here.  Both values are pinned on the shadow stack,
            // so the node allocation cannot collect them.
            let frame = unsafe { &mut *anchor.live() };
            let recorded = unsafe {
                crate::pytraceback::record_application_traceback(matching(), frame, last_instr)
            };
            if !recorded {
                return Err(crate::runtime_ops::fetch_memory_error());
            }
            // `record_application_traceback` publishes a propagating error in
            // `IN_FLIGHT_EXCEPTION`. This wrapper is no longer propagating:
            // CHECK_EG_MATCH transfers it to the value stack and `sys_exc_value`,
            // exactly as `push_exc_info` does for an ordinary caught exception.
            set_in_flight_exception(pyre_object::PY_NULL);
        }
        let new_tos1 = if is_unmatched {
            roots.get(exc_slot)
        } else {
            rest()
        };
        Ok((new_tos1, matching()))
    }

    /// Value-level `LOAD_FROM_DICT_OR_DEREF` body shared by
    /// `PyFrame::load_from_dict_or_deref` and `bh_load_from_dict_or_deref_fn`.
    /// When `has_slot_override` is true (passed by the JIT from a
    /// virtualizable `getarrayitem_vable_r` read), the deref fallback reads
    /// the pinned `slot_override` rather than `self.locals_w`.
    pub fn load_from_dict_or_deref_value(
        &mut self,
        mapping: PyObjectRef,
        has_slot_override: bool,
        slot_override: PyObjectRef,
        idx: usize,
        name: &str,
    ) -> Result<PyObjectRef, PyError> {
        // A localsplus name has no `co_names_w` slot to realize into, so nothing
        // bounds how often this runs; interning keeps one immortal string per
        // name.  The mapping and any vable slot override cross that allocation.
        // FrameAnchor before intern_str_value: the intern allocates, and
        // shadowstack.py pop_roots rewrites `self`.
        let roots = pyre_object::gc_roots::push_roots();
        let mapping_slot = roots.base();
        let _ = roots.pin_root(mapping);
        let override_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = roots.pin_root(slot_override);
        let anchor = FrameAnchor::new(self);
        let key = pyre_object::unicodeobject::intern_str_value(name);
        match crate::baseobjspace::getitem(roots.get(mapping_slot), key) {
            Ok(value) => {
                // The mapping is the raw type namespace (`__classdictcell__`).
                // An `ObjectMutableCell` parked by `setdictvalue` must not
                // surface as the bound.
                let value = unsafe { pyre_object::celldict::unwrap_cell(value) };
                return Ok(value);
            }
            Err(err) if matches!(err.kind, PyErrorKind::KeyError) => {}
            Err(err) => return Err(err),
        }
        // `getitem` may have run a `__getitem__`; everything below reads the
        // frame's own code object, globals and cells.
        let self_ = unsafe { &mut *anchor.live() };
        // CPython 3.14 addresses the outer `__class__` freevar in the
        // class-cell collision. The pinned compiler encodes the implicit
        // method cell instead; if no outer cell exists, it emits this opcode
        // where CPython uses LOAD_NAME, so preserve globals/builtins fallback.
        let deref_idx = if crate::pyframe::class_scope_class_deref_is_name(self_.code(), idx) {
            match crate::pyframe::class_scope_outer_class_freevar(self_.code()) {
                Some(free_idx) => free_idx,
                None => {
                    // This deref name has no `co_names` index, so do the
                    // uncached LOAD_NAME fallback directly rather than
                    // corrupting an unrelated per-code LOAD_GLOBAL cache slot.
                    let w_globals = self_.get_w_globals();
                    if !w_globals.is_null()
                        && let Some(value) = unsafe {
                            pyre_object::dictmultiobject::w_dict_getitem_str(w_globals, name)
                        }
                    {
                        return Ok(value);
                    }
                    // `self.get_builtin()`, not the `builtin` field — see
                    // `load_global_value`.
                    let w_builtin = self_.get_builtin();
                    if !w_builtin.is_null() && unsafe { pyre_object::is_module(w_builtin) } {
                        let w_dict = unsafe { pyre_object::w_module_get_w_dict(w_builtin) };
                        if !w_dict.is_null()
                            && let Some(value) = crate::baseobjspace::finditem_str(w_dict, name)?
                        {
                            return Ok(value);
                        }
                    }
                    return Err(PyError::oefmt_name_error_text(
                        format!("name '{name}' is not defined"),
                        name,
                    ));
                }
            }
        } else {
            idx
        };
        let self_ = unsafe { &mut *anchor.live() };
        let slot = if has_slot_override {
            roots.get(override_slot)
        } else {
            locals_w!(self_)[deref_idx]
        };
        let value = if !slot.is_null() && unsafe { pyre_object::is_cell(slot) } {
            unsafe { pyre_object::w_cell_get(slot) }
        } else {
            slot
        };
        if value == PY_NULL {
            return Err(crate::pyframe::deref_unbound_error(self_.code(), deref_idx));
        }
        Ok(value)
    }
}

/// PyPy: pyopcode.py GET_ITER → space.iter(w_iterable)
///       pyopcode.py FOR_ITER → space.next(w_iterator)
impl IterOpcodeHandler for PyFrame {
    fn iter_value(&mut self, iterable: Self::Value) -> Result<Self::Value, PyError> {
        // `space.iter` collects (`pyopcode.py` GET_ITER). Pin the operand
        // (`framework.py` gct_direct_call / `shadowstack.py` pop_roots) and
        // pass the slot word into `iter`; a `with_roots!` slice restore
        // looks through to `w_seq_iter_new` and Skips this graph.
        let roots = pyre_object::gc_roots::push_roots();
        let slot = roots.base();
        let _ = roots.pin_root(iterable);
        crate::baseobjspace::iter(roots.get(slot))
    }

    /// GET_ITER: convert iterable to iterator.
    /// PyPy: space.iter(w_iterable) → calls __iter__ or wraps in seq_iter.
    fn ensure_iter_value(&mut self, iter: Self::Value) -> Result<(), PyError> {
        unsafe {
            // mappingproxy iterates over its backing dict's keys.
            // dictproxyobject.py descr_iter → space.iter(self.w_mapping).
            // The backing mapping is a `dict`, which moves, and publishing it
            // to the stack slot runs the frame array's write barrier, whose
            // slow path can wait behind a foreign collection
            // (`FixedObjectArray::set_ref` reloads both operands across it for
            // that reason).  Pin the mapping on the read, so both the store and
            // the operand this dispatches on come out of the root slot rather
            // than the word that was live before the barrier.  The bracket ends
            // with the branch: past it the mapping is the frame's own stack
            // slot, which the collector updates.
            let iter = if pyre_object::is_dict_proxy(iter) {
                let roots = pyre_object::gc_roots::push_roots();
                let mapping_slot = roots.base();
                let _ = roots.pin_root(pyre_object::w_dict_proxy_get_mapping(iter));
                let tos = self.valuestackdepth - 1;
                self.set_locals_w(tos, roots.get(mapping_slot));
                roots.get(mapping_slot)
            } else {
                iter
            };
            // `range` sequence → fresh `W_IntRangeIterator` cursor; replace
            // the stack operand so FOR_ITER advances the iterator, not the
            // reusable range object.  (Mirrors the dict-proxy rewrite
            // above.)  This runs in the loop preheader, outside the traced
            // loop body, so the JIT's `for i in range(N)` fast path is
            // unaffected.
            if pyre_object::is_w_range(iter) {
                let it = pyre_object::w_range_iter(iter);
                let tos = self.valuestackdepth - 1;
                self.set_locals_w(tos, it);
                return Ok(());
            }
            // Already an iterator
            if pyre_object::is_range_iter(iter)
                || pyre_object::is_long_range_iter(iter)
                || pyre_object::is_seq_iter(iter)
                || pyre_object::is_str_iter(iter)
                || crate::objspace::std::iterobject::is_string_iter(iter)
                || pyre_object::is_list_iter(iter)
                || pyre_object::is_list_reverse_iter(iter)
                || pyre_object::is_tuple_iter(iter)
                || pyre_object::is_set_iterator(iter)
                || pyre_object::generator::is_generator(iter)
                || pyre_object::interp_itertools::is_repeat(iter)
                || pyre_object::interp_itertools::is_count(iter)
                || pyre_object::interp_itertools::is_takewhile(iter)
                || pyre_object::interp_itertools::is_dropwhile(iter)
                || pyre_object::interp_itertools::is_filterfalse(iter)
                || pyre_object::interp_itertools::is_pairwise(iter)
                || pyre_object::interp_itertools::is_cycle(iter)
                || pyre_object::interp_itertools::is_chain(iter)
                || pyre_object::dictmultiobject::is_dict_view_iterator(iter)
                || pyre_object::functional::is_enumerate(iter)
                || pyre_object::functional::is_reversed(iter)
                || pyre_object::functional::is_filter(iter)
                || pyre_object::functional::is_map(iter)
                || pyre_object::functional::is_zip(iter)
                || pyre_object::operation::is_callable_iterator(iter)
                || pyre_object::interp_sre::is_sre_scanner(iter)
                || crate::module::r#struct::is_unpack_iter(iter)
            {
                return Ok(());
            }
            // `pypy/objspace/std/dictmultiobject.py`
            // `W_DictViewKeysObject.descr_iter` (and values / items
            // siblings) returns a live `W_BaseDictMultiIterObject`. Pyre
            // produces a `W_BaseDictMultiIterObject` carrying the source
            // dict's `dictversion` counter so mid-iteration mutation
            // surfaces as `RuntimeError("dictionary changed size during
            // iteration")` per `:1719-1741 descr_next`.
            if pyre_object::dictmultiobject::is_dict_view(iter) {
                let kind = pyre_object::dictmultiobject::w_dict_view_get_kind(iter);
                let w_dict = pyre_object::dictmultiobject::w_dict_view_get_dict(iter);
                let it = pyre_object::dictmultiobject::w_dict_view_iterator_new(w_dict, kind);
                let tos = self.valuestackdepth - 1;
                self.set_locals_w(tos, it);
                return Ok(());
            }
            // list → W_FastListIterObject for an exact list; a subclass may override
            // `__iter__`, so route it through `space.iter`.
            if pyre_object::is_list(iter) {
                if pyre_object::is_exact_list(iter) {
                    let seq_iter = pyre_object::w_list_iter_new(iter);
                    let tos = self.valuestackdepth - 1;
                    self.set_locals_w(tos, seq_iter);
                    return Ok(());
                }
                let result = crate::baseobjspace::iter(iter)?;
                let tos = self.valuestackdepth - 1;
                self.set_locals_w(tos, result);
                return Ok(());
            }
            // tuple → seq_iter for an exact tuple; a subclass may override
            // `__iter__`, so route it through `space.iter`.
            if pyre_object::is_tuple(iter) {
                if pyre_object::is_exact_tuple(iter) {
                    let seq_iter = pyre_object::w_tuple_iter_new(iter);
                    let tos = self.valuestackdepth - 1;
                    self.set_locals_w(tos, seq_iter);
                    return Ok(());
                }
                let result = crate::baseobjspace::iter(iter)?;
                let tos = self.valuestackdepth - 1;
                self.set_locals_w(tos, result);
                return Ok(());
            }
            // str → `unicodeobject.py W_UnicodeObject.descr_iter` via
            // `space.iter`. A subclass may override `__iter__`.
            if pyre_object::is_str(iter) {
                let result = crate::baseobjspace::iter(iter)?;
                let tos = self.valuestackdepth - 1;
                self.set_locals_w(tos, result);
                return Ok(());
            }
            // bytes/bytearray → `stringmethods.py StringMethods.descr_iter`
            // via `space.iter`. A subclass may override `__iter__`.
            if pyre_object::bytesobject::is_bytes_like(iter) {
                let result = crate::baseobjspace::iter(iter)?;
                let tos = self.valuestackdepth - 1;
                self.set_locals_w(tos, result);
                return Ok(());
            }
            // dict → iterate over keys.
            // `pypy/objspace/std/dictmultiobject.py:W_DictMultiObject.descr_iter` returns
            // `W_DictMultiIterKeysObject` — pyre's
            // `W_BaseDictMultiIterObject` with kind=Keys plays the same
            // role, capturing the
            // dict's `dictversion` so mid-iteration mutation raises
            // `RuntimeError("dictionary changed size during
            // iteration")`.
            if pyre_object::is_dict(iter) {
                let it = pyre_object::dictmultiobject::w_dict_view_iterator_new(
                    iter,
                    pyre_object::dictmultiobject::DictViewKind::Keys,
                );
                let tos = self.valuestackdepth - 1;
                self.set_locals_w(tos, it);
                return Ok(());
            }
            // setobject.py W_BaseSetObject.descr_iter returns a live
            // W_SetIterObject over the set implementation.  Do not snapshot
            // the elements into a list: IteratorImplementation.next must see
            // a size change and make RuntimeError sticky.
            if pyre_object::is_set_or_frozenset(iter) {
                let set_iter = pyre_object::w_set_iter_new(iter);
                let tos = self.valuestackdepth - 1;
                self.set_locals_w(tos, set_iter);
                return Ok(());
            }
            // array.array → `interp_array.py W_ArrayBase.descr_iter` via
            // `space.iter`. A subclass may override `__iter__`.
            if pyre_object::interp_array::is_array(iter) {
                let result = crate::baseobjspace::iter(iter)?;
                let tos = self.valuestackdepth - 1;
                self.set_locals_w(tos, result);
                return Ok(());
            }
            // User-defined __iter__ — PyPy: space.iter → __iter__().
            // Instances, plus typed-payload builtins (e.g. deque) whose
            // type registers `__iter__` on its MRO.  Delegates to
            // baseobjspace::iter which handles type MRO and __getitem__
            // fallback (PyPy: space.iter → PyObject_GetIter → tp_iter or
            // PySeqIter_New).  Already-iterator payloads returned above, so
            // this only sees non-iterator containers.
            if pyre_object::is_instance(iter)
                || crate::typedef::r#type(iter).is_some_and(|t| {
                    crate::baseobjspace::lookup_in_type_where(t.as_ptr(), "__iter__").is_some()
                })
            {
                let result = crate::baseobjspace::iter(iter)?;
                let tos = self.valuestackdepth - 1;
                self.set_locals_w(tos, result);
                return Ok(());
            }
            // Type object: metaclass __iter__ (NOT the type's own MRO)
            // CPython: iter(X) calls type(X).__iter__(X)
            if pyre_object::is_type(iter) {
                // `W_Root.getclass` / `ObjSpace.type` — metaclass is type(C)
                // (`BaseUserClassMapdict.getclass`).
                let mc = {
                    let w_class = crate::objspace::std::mapdict::instance_getclass(iter);
                    let w_type_type = crate::typedef::w_type();
                    if !w_class.is_null() && !std::ptr::eq(w_class, w_type_type) {
                        Some(w_class)
                    } else {
                        None
                    }
                };
                if let Some(metaclass) = mc
                    && let Some(method) = crate::baseobjspace::lookup_in_type(metaclass, "__iter__")
                {
                    let result = crate::call_function(method, &[iter]);
                    let tos = self.valuestackdepth - 1;
                    self.set_locals_w(tos, result);
                    return Ok(());
                }
            }
        }
        ensure_range_iter(iter)
    }

    /// FOR_ITER: advance the iterator one step.
    /// PyPy: space.next() → StopIteration means exhausted.
    fn iter_next(&mut self, mut iter: Self::Value) -> Result<Option<Self::Value>, PyError> {
        // baseobjspace::next walks the iterator protocol and raises
        // StopIteration for exhaustion.  All iterator kinds dispatch uniformly
        // through space.next here (pyopcode.py `w_nextitem =
        // self.space.next(w_iterator)`); the JIT specialises range/long-range/
        // seq by inlining this dispatch during tracing (trace_opcode.rs
        // iter_next), not by branching the interpreter opcode implementation.
        // `self` is a translated livevar across that collecting call
        // (`framework.py` `gct_direct_call`, `shadowstack.py` `pop_roots`).
        let mut self_ref = self as *mut PyFrame as PyObjectRef;
        match pyre_object::with_roots!(iter, self_ref => crate::baseobjspace::next(iter)) {
            // `jit_next` / `list_iter_descr_next` signal exhaustion with a
            // null ref so FOR_ITER's GuardNonnull is the loop exit. A
            // residual CALL_ASSEMBLER that returns that null through
            // `space.next` must not become a STORE of the dest.
            Ok(result) if result.is_null() => Ok(None),
            Ok(result) => Ok(Some(result)),
            Err(e) => {
                let (stop, mut e) =
                    pyre_object::with_roots!(iter, self_ref => e.matches_stop_iteration_keep());
                if stop {
                    unsafe { &mut *(self_ref as *mut PyFrame) }
                        ._report_stopiteration_sometimes(iter, &mut e)?;
                    Ok(None)
                } else {
                    Err(e)
                }
            }
        }
    }

    fn on_iter_exhausted_anchored(anchor: &Self::Anchor, target: usize) -> Result<(), PyError> {
        unsafe { &mut *anchor.live() }.set_last_instr_from_next_instr(target);
        Ok(())
    }
}

impl TruthOpcodeHandler for PyFrame {
    type Truth = bool;

    fn truth_value(&mut self, value: Self::Value) -> Result<Self::Truth, PyError> {
        truth_value(value)
    }

    fn bool_value_from_truth(
        &mut self,
        truth: Self::Truth,
        negate: bool,
    ) -> Result<Self::Value, PyError> {
        Ok(bool_value_from_truth(if negate { !truth } else { truth }))
    }

    fn unary_not_value(&mut self, value: Self::Value) -> Result<Self::Value, PyError> {
        crate::opcode_ops::unary_not_value(value)
    }
}

impl ControlFlowOpcodeHandler for PyFrame {
    fn fallthrough_target(&mut self) -> usize {
        self.next_instr()
    }

    fn set_next_instr(&mut self, target: usize) -> Result<(), PyError> {
        self.set_last_instr_from_next_instr(target);
        Ok(())
    }

    fn close_loop(&mut self, target: usize) -> Result<StepResult<Self::Value>, PyError> {
        // Signal a back-edge to the main eval_loop, which handles
        // JIT counting and compiled code execution via try_back_edge_jit.
        Ok(StepResult::CloseLoop {
            loop_header_pc: target,
        })
    }

    /// pyopcode.py:180-183 RETURN_VALUE — frame_finished_execution = True
    /// when the returning path exits the frame (matched by StepResult::Return).
    fn finish_value(&mut self, value: Self::Value) -> Result<StepResult<Self::Value>, PyError> {
        #[cfg(not(feature = "sandbox"))]
        if interp_return_log_enabled() {
            log_interp_return(self, value);
        }
        self.set_frame_finished_execution(true);
        Ok(StepResult::Return(value))
    }
}

impl BranchOpcodeHandler for PyFrame {
    fn concrete_truth_as_bool(
        &mut self,
        _value: Self::Value,
        truth: Self::Truth,
    ) -> Result<bool, PyError> {
        Ok(truth)
    }
}

impl ArithmeticOpcodeHandler for PyFrame {
    fn binary_value(
        &mut self,
        a: Self::Value,
        b: Self::Value,
        op: BinaryOperator,
    ) -> Result<Self::Value, PyError> {
        // Exact int/float pairs cannot run user code and do not need the
        // operands after the result allocation. Override / concat arms pin
        // inside `try_dispatch_binary_special` / `list_concat` the way
        // `compare` pins only `both_exact_builtin_instances_promoted == false`.
        // `frame.py` `StdObjSpaceFrame`: `int_BINARY_ADD` / `list_BINARY_SUBSCR`
        // replace the opcode ahead of `space.add` / `space.getitem`.
        let kind = crate::opcode_ops::stdframe_binop_shortcut_kind(a, b, op);
        if kind != crate::opcode_ops::StdFrameShortcut::None {
            return crate::opcode_ops::stdframe_binop_shortcut_apply(a, b, kind);
        }
        binary_value(a, b, op)
    }

    fn compare_value(
        &mut self,
        a: Self::Value,
        b: Self::Value,
        op: ComparisonOperator,
    ) -> Result<Self::Value, PyError> {
        // Same as `binary_value`: `compare` already publishes only on the
        // override arm (`both_exact_builtin_instances_promoted`).
        compare_value(a, b, op)
    }

    fn unary_negative_value(&mut self, value: Self::Value) -> Result<Self::Value, PyError> {
        unary_negative_value(value)
    }

    fn unary_invert_value(&mut self, value: Self::Value) -> Result<Self::Value, PyError> {
        unary_invert_value(value)
    }
}

impl ConstantOpcodeHandler for PyFrame {
    fn int_constant(&mut self, value: i64) -> Result<Self::Value, PyError> {
        Ok(w_int_new(value))
    }

    fn small_int_constant(&mut self, value: i64) -> Result<Self::Value, PyError> {
        Ok(w_small_int_const(value))
    }

    fn bigint_constant(&mut self, value: &crate::PyBigInt) -> Result<Self::Value, PyError> {
        Ok(w_long_new(value.clone()))
    }

    fn float_constant(&mut self, value: f64) -> Result<Self::Value, PyError> {
        Ok(w_float_new(value))
    }

    fn complex_constant(&mut self, re: f64, im: f64) -> Result<Self::Value, PyError> {
        Ok(pyre_object::complexobject::w_complex_new(re, im))
    }

    fn bool_constant(&mut self, value: bool) -> Result<Self::Value, PyError> {
        Ok(w_bool_from(value))
    }

    fn str_constant(&mut self, value: &rustpython_wtf8::Wtf8) -> Result<Self::Value, PyError> {
        Ok(box_str_constant(value))
    }

    fn bytes_constant(&mut self, value: &[u8]) -> Result<Self::Value, PyError> {
        Ok(pyre_object::bytesobject::w_bytes_from_bytes(value))
    }

    fn code_constant(
        &mut self,
        code: &crate::bytecode::CodeObject,
    ) -> Result<Self::Value, PyError> {
        // Reached only for a code constant nested inside a container constant
        // (e.g. a tuple element), which has no top-level `co_consts_w` slot;
        // realize a wrapper directly.  Top-level `LOAD_CONST` of a code constant
        // goes through `constant_at` below.
        //
        // Defensive: the compiler does not emit that shape.  Nested code
        // constants reach here from `opcode_load_const` /
        // `OpcodeStepExecutor::load_const` (no caller in the tree today,
        // though `opcode_load_const` is registered as a JIT call target).
        // So the copy this makes is not on a measured path; see
        // `box_code_constant` for why removing it is not worth its price.
        crate::pycode::box_code_constant(code)
    }

    fn constant_at(
        &mut self,
        index: crate::bytecode::oparg::ConstIdx,
        _enclosing: &crate::bytecode::CodeObject,
    ) -> Result<Self::Value, PyError> {
        // `pyopcode.py getconstant_w`: `return self.getcode().co_consts_w[index]`.
        // `getcode` is `hint(self.pycode, promote=True)` (`pyframe.py`); the
        // promoted wrapper's `co_consts_w[*]` item is then one GC array read.
        let pycode = self.getcode_w();
        Ok(unsafe {
            let table = (*(pycode as *const crate::pycode::PyCode)).co_consts_w;
            (&*table)[usize::from(index)]
        })
    }

    fn none_constant(&mut self) -> Result<Self::Value, PyError> {
        Ok(w_none())
    }

    fn ellipsis_constant(&mut self) -> Result<Self::Value, PyError> {
        Ok(pyre_object::special::w_ellipsis())
    }

    fn slice_constant(
        &mut self,
        start: Self::Value,
        stop: Self::Value,
        step: Self::Value,
    ) -> Result<Self::Value, PyError> {
        Ok(pyre_object::w_slice_new(start, stop, step))
    }

    fn frozenset_constant(&mut self, items: &[Self::Value]) -> Result<Self::Value, PyError> {
        Ok(pyre_object::w_frozenset_from_items(items))
    }
}

/// `callmethod.py:66-78` fast-path discriminator: bind the receiver only
/// when the MRO descriptor `d` is a method-descriptor-typed function
/// (`flag_method_descriptor` — set on `function` alone, typedef.py:807)
/// that `getattr` surfaced unchanged.  The `d == attr` identity check is
/// the moral equivalent of `w_obj.getdictvalue(space, name) is None` plus
/// `has_object_getattribute()` (callmethod.py:46/67): an instance-dict
/// shadow, a descriptor `__get__` result, or a `__getattribute__` override
/// all hand `getattr` a different object than the raw descriptor.
/// Everything else takes the slow path (callmethod.py:79-82): the getattr
/// result is called as-is, with no self binding.
unsafe fn method_descriptor_bound(
    d: PyObjectRef,
    attr: PyObjectRef,
    obj: PyObjectRef,
) -> PyObjectRef {
    unsafe {
        if d != attr || !crate::is_function_carrier(d) {
            return PY_NULL;
        }
        // BuiltinFunction has no `__get__` (its typedef carries no
        // `method_descriptor` flag, function.py:783).
        if std::ptr::eq((*d).ob_type, &crate::BUILTIN_FUNCTION_TYPE as *const _) {
            PY_NULL
        } else {
            obj
        }
    }
}

/// Compute the `null_or_self` value LOAD_METHOD pushes alongside the
/// resolved attribute `attr` (the result of `getattr(obj, name)`).
///
/// Pure MRO inspection (`lookup_in_type` + descriptor-kind predicates) —
/// it never invokes a descriptor `__get__` or `__getattribute__`, so the
/// side effects already paid by the `getattr` that produced `attr` are not
/// repeated.  Shared by [`PyFrame::load_method`] and the blackhole residual
/// helper `bh_load_method_self_fn` so both bind self identically.
///
///  - method-descriptor function surfaced unchanged by getattr → bind
///    instance (self); see [`method_descriptor_bound`]
///  - EXACT classmethod → bind class (w_type); a wrapper subclass overriding
///    `__get__` produced `attr` through that override and takes no binding
///  - everything else (staticmethod / non-method descriptors / shadowed
///    or arbitrary class attrs) → no binding (NULL)
pub fn compute_load_method_bound(obj: PyObjectRef, attr: PyObjectRef, name: &str) -> PyObjectRef {
    unsafe {
        if pyre_object::is_method(attr) {
            return PY_NULL;
        }
        if pyre_object::is_instance(obj) {
            // callmethod.py:66-67 `w_value = w_obj.getdictvalue(space, name)`:
            // a shadowing instance attribute is what getattr returned for
            // every non-data descriptor — never bind self for it.  (Data
            // descriptors that win over the instance dict — property /
            // member — resolve to PY_NULL either way.)
            let _roots = pyre_object::gc_roots::push_roots();
            let base = pyre_object::gc_roots::pin_roots(&[obj, attr]);
            let shadowed = crate::objspace::std::mapdict::instance_node_getdictvalue(
                pyre_object::gc_roots::shadow_stack_get(base),
                rustpython_wtf8::Wtf8::new(name),
            )
            .is_some();
            let obj = pyre_object::gc_roots::shadow_stack_get(base);
            let attr = pyre_object::gc_roots::shadow_stack_get(base + 1);
            let w_type = crate::objspace::std::mapdict::instance_getclass(obj);
            // callmethod.py:33 `w_type.has_object_getattribute()`: a non-default
            // `__getattribute__` produced `attr` through the override rather
            // than the default descriptor path, so the MRO-shape binding
            // inference below does not apply.  `_PyObject_GetMethod` skips the
            // self-binding optimization for a custom `tp_getattro` (pushes
            // NULL), so an override returning the raw descriptor must call as a
            // plain function, not a bound method.  This is the same gate
            // `load_method_fast_path` applies before its fast path.
            //
            // The computing form, not the raw `uses_object_getattribute`
            // memo: that field starts `false`, `mutated()` resets it to
            // `false` on every type-dict write, and the only writer
            // (`getattribute_if_not_from_object`) is skipped while jitted.
            // Reading it raw therefore answers "custom `__getattribute__`"
            // for a type that inherits the default one, and the method load
            // drops `self` — while `load_method_fast_path`, which resolves
            // the same question by lookup, pushed the unbound function that
            // needs it.
            if !crate::baseobjspace::has_object_getattribute(w_type) {
                return PY_NULL;
            }
            let raw = crate::baseobjspace::lookup_in_type(w_type, name);
            match raw {
                _ if shadowed => PY_NULL,
                // staticmethod / classmethod wrappers: getattr already
                // unwrapped them, so the identity fast path below can never
                // match; an EXACT classmethod keeps its explicit cls binding.
                //
                // The classmethod test must be exact for the same reason
                // `classmethod_on_type_fast_path` is: a wrapper SUBCLASS
                // overriding `__get__` was resolved through that override, so
                // `attr` is whatever the override returned and there is no raw
                // function left for the class to be prepended to.  It falls
                // through to `method_descriptor_bound`, whose `d != attr` test
                // already answers no-binding.  The staticmethod arm needs no
                // such split — it answers PY_NULL either way.
                Some(d) if pyre_object::is_staticmethod(d) => PY_NULL,
                Some(d) if pyre_object::is_exact_classmethod(d) => w_type,
                Some(d) => method_descriptor_bound(d, attr, obj),
                None => {
                    // Not found in type MRO → found in instance __dict__.
                    // Instance __dict__ attrs bypass descriptor protocol.
                    PY_NULL
                }
            }
        } else if pyre_object::is_type(obj) {
            // Type receiver: PyPy resolves LOAD_METHOD through the
            // METAclass MRO (`space.type(w_obj)`), so a name found in the
            // type's own MRO reaches the call as a plain getattr value
            // with no binding.
            //
            // `is_type` reports the physical layout every type object shares,
            // not the metaclass, so read the metaclass and require it to be
            // `type`.  The shape inferred below is what
            // `type.__getattribute__` produces; a custom metaclass can
            // override `__getattribute__` or define a data descriptor of the
            // same name, and either one produced `attr` in place of the
            // class's own MRO entry — binding `cls` onto that value would
            // pass the class to something that never asked for it.
            let metatype_is_type = crate::typedef::r#type(obj)
                .is_some_and(|meta| std::ptr::eq(meta.as_ptr(), crate::typedef::w_type()));
            if !metatype_is_type {
                return PY_NULL;
            }
            let raw = crate::baseobjspace::lookup_in_type(obj, name);
            match raw {
                // Exact for the reason given on the instance arm above.
                Some(d) if pyre_object::is_exact_classmethod(d) => obj,
                Some(_) => PY_NULL, // found in own MRO → no binding
                None => {
                    // Not in the type's own MRO → resolved via the
                    // metaclass MRO; bind the type for a method-descriptor
                    // function getattr surfaced unchanged.
                    match crate::typedef::r#type(obj)
                        .and_then(|meta| crate::baseobjspace::lookup_in_type(meta.as_ptr(), name))
                    {
                        Some(d) => method_descriptor_bound(d, attr, obj),
                        None => PY_NULL,
                    }
                }
            }
        } else if let Some(w_type) =
            crate::typedef::r#type(obj).filter(|_| !pyre_object::is_module(obj))
        {
            // Builtin-storage receiver (list, str, ... and their
            // subclasses such as enum members) found via TypeDef; the
            // same fast-path discriminator applies — `dict.get` etc. are
            // FunctionWithFixedCode (interp2app) attrs that getattr
            // returns unchanged, while staticmethods (str.maketrans) and
            // classmethods (dict.fromkeys) were already unwrapped.
            //
            // Gated like the instance arm, and for the same reason: the MRO
            // shape below infers a binding from how getattr WOULD have
            // resolved the name, which describes nothing once an override
            // resolved it instead.  A subclass whose `__getattribute__`
            // hands back the class's own function reaches this arm on its
            // storage rather than the instance one, and binding there
            // prepends a receiver the call site never wrote.
            if !crate::baseobjspace::has_object_getattribute(w_type.as_ptr()) {
                return PY_NULL;
            }
            match crate::baseobjspace::lookup_in_type(w_type.as_ptr(), name) {
                Some(d) if pyre_object::is_staticmethod(d) => PY_NULL,
                // Exact for the reason given on the instance arm above.
                Some(d) if pyre_object::is_exact_classmethod(d) => w_type.as_ptr(),
                Some(d) => method_descriptor_bound(d, attr, obj),
                None => PY_NULL,
            }
        } else {
            PY_NULL
        }
    }
}

/// Shared WITH_EXCEPT_START call semantics for the interpreter and generated
/// JitCode residual.  Keeping the call here preserves the bytecode operation's
/// exact `__exit__(type, value, traceback)` argument construction on both paths.
pub fn with_except_start_values(
    exit_func: PyObjectRef,
    exit_self: PyObjectRef,
    val: PyObjectRef,
) -> PyObjectRef {
    let exc_type = crate::typedef::r#type(val).map_or(pyre_object::w_none(), |p| p.as_ptr());
    // pyopcode.py:1358-1362 reads W_BaseException.w_traceback directly while
    // building the `__exit__(type, value, traceback)` arguments.
    let exc_tb = if unsafe { pyre_object::is_exception(val) } {
        let tb = unsafe { pyre_object::interp_exceptions::w_exception_get_traceback(val) };
        if tb.is_null() {
            pyre_object::w_none()
        } else {
            tb
        }
    } else {
        pyre_object::w_none()
    };
    if exit_self.is_null() {
        crate::call_function(exit_func, &[exc_type, val, exc_tb])
    } else {
        crate::call_function(exit_func, &[exit_self, exc_type, val, exc_tb])
    }
}

/// Resolve the value half of CPython 3.14's fused `LOAD_SUPER_ATTR`.
///
/// The observable opcode still honours the `super` value loaded from globals.
/// For the exact builtin zero-argument case, pass the live frame explicitly to
/// PyPy's `_super_from_frame` equivalent instead of rediscovering it through
/// `ExecutionContext::gettopframe`: an inlined caller has its own red frame,
/// and that frame is what `_super_check` must read.  Keeping this as ordinary
/// interpreter source lets the translator generate the `_super_check` and
/// `W_Super.getattribute` call graph instead of teaching the tracer a second
/// implementation of either one.
pub fn load_super_attr_value_w(
    mut global_super: PyObjectRef,
    mut self_obj: PyObjectRef,
    mut cls: PyObjectRef,
    frame: *mut PyFrame,
    mut w_name: PyObjectRef,
    is_two_arg: bool,
    self_is_cell: bool,
    class_slot: isize,
) -> Result<PyObjectRef, PyError> {
    if !unsafe { pyre_object::is_str(w_name) } {
        return Err(PyError::runtime_error(
            "LOAD_SUPER_ATTR requires a string name",
        ));
    }
    let exact_builtin_zero_arg =
        !is_two_arg && crate::builtins::is_builtin_super_type(global_super);
    // `framework.py` `gct_direct_call`: the three opcode operands are GCREF
    // livevars across `call_function_impl`. Pin and re-read after each
    // collecting call (`shadowstack.py` `pop_roots`).
    let proxy = if is_two_arg {
        pyre_object::with_roots!(global_super, cls, self_obj, w_name =>
            crate::call::call_function_impl_result(global_super, &[cls, self_obj])
        )?
    } else if exact_builtin_zero_arg {
        pyre_object::with_roots!(w_name =>
            crate::builtins::builtin_super_from_frame_layout(frame, self_is_cell, class_slot)
        )?
    } else {
        pyre_object::with_roots!(global_super, w_name =>
            crate::call::call_function_impl_result(global_super, &[])
        )?
    };
    if exact_builtin_zero_arg {
        // The selected slot is PyPy's `W_Super.getattribute`, so enter that
        // ordinary interpreter body directly.  The generic `getattr` wrapper
        // would redispatch to the same slot after publishing a Rust slice with
        // `pin_roots`; individual pins are the translated shadow-stack
        // `setarrayitem`s and keep this generated call graph word-ABI-only.
        let _roots = pyre_object::gc_roots::push_roots();
        let operands = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(proxy);
        let _ = pyre_object::gc_roots::pin_root(w_name);
        return unsafe {
            crate::baseobjspace::super_getattribute_code_name(
                pyre_object::gc_roots::shadow_stack_get(operands),
                pyre_object::gc_roots::shadow_stack_get(operands + 1),
            )
        };
    }
    crate::baseobjspace::getattr(proxy, w_name)
}

/// Index-taking blackhole twin of [`load_super_attr_value_w`].
///
/// The opcode interpreter and generated JitCode carry PyPy's already-wrapped
/// `co_names_w[nameindex]`.  The standalone blackhole ABI still carries its
/// compact `(w_code, nameindex)` pair, so realize the same immutable name here
/// before entering the shared value path.
pub fn load_super_attr_value(
    global_super: PyObjectRef,
    self_obj: PyObjectRef,
    cls: PyObjectRef,
    frame: *mut PyFrame,
    w_code: PyObjectRef,
    name_idx: usize,
    is_two_arg: bool,
) -> Result<PyObjectRef, PyError> {
    // `w_code_getname_w_or_new` interns and can collect.  The code body is not
    // a GC object; the frame, the wrapper, and the three objects the lookup
    // still needs are. Anchor before the intern and pass `live()` —
    // `descriptor.py` `_get_self_location` reads that frame afterwards
    // (`gctransform/shadowstack.py`).
    let frame_anchor = unsafe { FrameAnchor::from_raw(frame) };
    let roots = pyre_object::gc_roots::push_roots();
    let base = roots.base();
    let _ = roots.publish(&[global_super, self_obj, cls, w_code]);
    let code =
        unsafe { &*(crate::w_code_get_ptr(roots.get(base + 3)) as *const crate::CodeObject) };
    let Some(name) = code.names.as_slice().get(name_idx) else {
        return Err(PyError::runtime_error(format!(
            "LOAD_SUPER_ATTR name index {name_idx} out of range"
        )));
    };
    let w_name =
        unsafe { crate::pycode::w_code_getname_w_or_new(roots.get(base + 3), name_idx, name) };
    let (self_is_cell, class_slot) = crate::builtins::bare_super_frame_layout_words(code);
    load_super_attr_value_w(
        roots.get(base),
        roots.get(base + 1),
        roots.get(base + 2),
        frame_anchor.live(),
        w_name,
        is_two_arg,
        self_is_cell,
        class_slot,
    )
}

/// `importhook` looks through to `absolute_import`'s `PathBuf` deref.
/// Residualise the miss the way `interp_import.py interp___import__` /
/// `dunder_import_slow` keep the bootstrap off a looked-inside import graph.
#[majit_macros::dont_look_inside]
fn import_module_importhook(
    name: &rustpython_wtf8::Wtf8,
    w_globals: PyObjectRef,
) -> Result<PyObjectRef, PyError> {
    crate::importing::importhook(
        name,
        w_globals,
        pyre_object::w_none(),
        0,
        crate::call::getexecutioncontext(),
    )
}

impl PyFrame {
    /// `argument.py` `make_arguments` copies the explicit args, then calls.
    /// `@jit.unroll_safe` so the `nargs` walk is not a backedge of `call`.
    /// The list stays here: returning a `Vec` is a pointer plus a length,
    /// and `flatten.py` `insert_renamings` copies the length into the
    /// pointer register.
    #[majit_macros::unroll_safe]
    fn call_explicit_args(&mut self, nargs: usize) -> Result<(), PyError> {
        let mut args = Vec::with_capacity(nargs);
        for _ in 0..nargs {
            args.push(self.pop());
        }
        args.reverse();
        let null_or_self = self.pop();
        let callable = self.pop();
        let anchor = FrameAnchor::new(self);
        let result = if null_or_self.is_null() {
            self.call_callable(callable, &args)?
        } else {
            let mut full_args = Vec::with_capacity(1 + args.len());
            full_args.push(null_or_self);
            full_args.extend_from_slice(&args);
            self.call_callable(callable, &full_args)?
        };
        unsafe { &mut *anchor.live() }.push_on_self(result);
        Ok(())
    }
}

impl OpcodeStepExecutor for PyFrame {
    fn pycode(&self) -> pyre_object::PyObjectRef {
        self.pycode as pyre_object::PyObjectRef
    }

    fn getname_u(&self, index: usize) -> Result<&'static str, PyError> {
        let w_name = unsafe { crate::pycode::w_code_getname_w(self.getcode_w(), index) };
        crate::baseobjspace::text_w(w_name)
    }

    fn last_instr(&self) -> isize {
        self.last_instr
    }

    fn as_pyframe_ptr(&self) -> i64 {
        self as *const PyFrame as i64
    }

    /// The generic `OpcodeStepExecutor::load_small_int` default walks
    /// `ConstantOpcodeHandler::small_int_constant`'s trait-default
    /// (`int_constant` → `w_int_new`). That look-inside writes a
    /// translator-local `&INT_TYPE`. Use the interned table so
    /// `type(w1) is type(w2)` sees the process `INT_TYPE`.
    fn load_small_int(&mut self, value: i64) -> Result<(), PyError> {
        let w = w_small_int_const(value);
        self.push_value(w)
    }

    fn pop_top(&mut self) -> Result<(), PyError> {
        let _ = self.pop_value()?;
        self.failed_attr_after_stack_pop();
        Ok(())
    }

    /// SETUP_ANNOTATIONS — ensure `__annotations__` exists in the
    /// current locals namespace. PyPy: pyopcode.py SETUP_ANNOTATIONS
    /// (typeobject.py auto-fills the slot at class creation, but the
    /// pyre-equivalent flow runs the bytecode opcode and writes into
    /// the class_locals namespace just like CPython).
    fn setup_annotations(&mut self) -> Result<(), PyError> {
        // `if not self.space.finditem_str(w_locals, '__annotations__')`:
        // probe by item lookup, not membership — a custom mapping's
        // `__contains__` can disagree with `__getitem__`/KeyError.
        // The probe can run a mapping's `__getitem__`, and the key and the empty
        // dict are two more allocations; the mapping is read after every one of
        // them and the key after the dict.
        let roots = pyre_object::gc_roots::push_roots();
        let locals_slot = roots.base();
        let _ = roots.pin_root(self.get_or_create_w_locals()?);
        if crate::baseobjspace::finditem_str(roots.get(locals_slot), "__annotations__")?.is_none() {
            let key_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = roots.pin_root(unsafe { pyre_object::w_str_new("__annotations__") });
            let annotations_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = roots.pin_root(pyre_object::w_dict_new());
            crate::baseobjspace::setitem(
                roots.get(locals_slot),
                roots.get(key_slot),
                roots.get(annotations_slot),
            )?;
        }
        Ok(())
    }

    fn cleanup_throw(&mut self) -> Result<(), PyError> {
        let w_exc = self.pop_value()?;
        // `matches_stop_iteration_keep` / `getattr_str` collect.
        // `pin_root` of the frame: this graph is looked-inside, so
        // `FrameAnchor.live()` (`dont_look_inside`) would Skip it
        // (`pyopcode.py` CLEANUP_THROW / `gct_direct_call` / `pop_roots`).
        let roots = pyre_object::gc_roots::push_roots();
        let frame_slot = roots.base();
        let _ = roots.pin_root(self as *mut PyFrame as PyObjectRef);
        let mut err = unsafe { PyError::from_exc_object(w_exc) };
        let (stop, mut err) = err.matches_stop_iteration_keep();
        if !stop {
            // CPython 3.14 `CLEANUP_THROW` installs the existing exception and
            // jumps straight to `exception_unwind`; unlike the ordinary
            // opcode-error path it does not prepend another traceback entry.
            // This is the same explicit-reraise shape as PyPy's
            // `RaiseWithExplicitTraceback`, represented in pyre by
            // `attach_tb = false`.
            err.set_attach_tb(false);
            return Err(err);
        }

        {
            let frame = unsafe { &mut *(roots.get(frame_slot) as *mut PyFrame) };
            frame.pop_value()?;
            frame.pop_value()?;
            frame.pop_value()?;
        }
        let value =
            if !err.exc_object.is_null() && unsafe { pyre_object::is_exception(err.exc_object) } {
                crate::baseobjspace::getattr_str(err.exc_object, "value")
                    .unwrap_or_else(|_| pyre_object::w_none())
            } else {
                pyre_object::w_none()
            };
        // `(sub_iter, null_in, last_sent_val, exc -- none, null_out, value)`:
        // END_SEND pops the result, the index-or-NULL slot, and the receiver.
        let live = unsafe { &mut *(roots.get(frame_slot) as *mut PyFrame) };
        live.push(pyre_object::w_none());
        live.push(pyre_object::PY_NULL);
        live.push(value);
        Ok(())
    }

    /// WITH_EXCEPT_START — call __exit__ for the exceptional `with` exit.
    ///
    /// Stack layout the bytecode emits (bottom → top):
    ///   exit_func, exit_self, lasti, unused, val
    ///
    /// `val` (TOS) is the in-flight exception. LOAD_SPECIAL split the
    /// context manager's `__exit__` into `exit_func` (the function) and
    /// `exit_self` (the bound instance, or NULL). We call
    /// `exit_func(exit_self, type(val), val, val.__traceback__)` with
    /// `exit_self` prepended only when it is non-NULL, and push the result
    /// so the following TO_BOOL decides whether to suppress.
    fn with_except_start(&mut self) -> Result<(), PyError> {
        let depth = self.valuestackdepth;
        if depth < 5 {
            return Err(PyError::type_error(
                "WITH_EXCEPT_START requires five stack values",
            ));
        }
        // Indices first: a subscript evaluates its receiver before its index
        // expression, so arithmetic inside the brackets puts the subtraction's
        // overflow check between the `locals_cells_stack_w` read and its use.
        let (i_val, i_self, i_func) = (depth - 1, depth - 4, depth - 5);
        let val = locals_w!(self)[i_val];
        let exit_self = locals_w!(self)[i_self];
        let exit_func = locals_w!(self)[i_func];
        let anchor = FrameAnchor::new(self);
        let res = with_except_start_values(exit_func, exit_self, val);
        if res.is_null() {
            return Err(crate::call::take_call_error()
                .unwrap_or_else(|| crate::PyError::type_error("__exit__ failed")));
        }
        Self::push_anchored(&anchor, res)
    }

    // ── LoadCommonConstant ──
    fn load_common_constant(&mut self, cc: crate::bytecode::CommonConstant) -> Result<(), PyError> {
        // `LOAD_ASSERTION_ERROR` pushes the `AssertionError` class itself,
        // so `assert x` raises `AssertionError()` and `assert x, msg`
        // raises `AssertionError(msg)`.  Every arm of
        // `opcode_ops::load_common_constant_value` is a prebuilt object
        // (`flowcontext.py LOAD_CONST`), so this push cannot collect.
        let val = crate::opcode_ops::load_common_constant_value(cc);
        self.push(val);
        Ok(())
    }

    // ── PopJumpIfNone / PopJumpIfNotNone ──
    // CPython 3.13: replaces IS_OP + POP_JUMP_IF_TRUE/FALSE for None checks

    fn pop_jump_if_none(&mut self, target: usize) -> Result<(), PyError> {
        let val = self.pop();
        if unsafe { pyre_object::is_none(val) } || val.is_null() {
            self.set_last_instr_from_next_instr(target);
        }
        Ok(())
    }

    fn pop_jump_if_not_none(&mut self, target: usize) -> Result<(), PyError> {
        let val = self.pop();
        if !val.is_null() && !unsafe { pyre_object::is_none(val) } {
            self.set_last_instr_from_next_instr(target);
        }
        Ok(())
    }

    // ── Closures / cells ──

    /// PyPy: pyopcode.py LOAD_DEREF
    ///
    /// Reads cell/free variable. If the slot holds a cell object (from
    /// closure tuple via COPY_FREE_VARS), dereferences it. Otherwise
    /// reads the raw value (pyre's direct storage for cellvars).
    /// LOAD_DEREF — RustPython 3.13 uses unified index (same as LOAD_FAST).
    ///
    /// PyPy: pyopcode.py LOAD_DEREF → cell.get()
    /// If the slot holds a cell object, dereference it to get the value.
    fn load_deref(&mut self, idx: usize) -> Result<(), PyError> {
        let slot = locals_w!(self)[idx];
        let value = if !slot.is_null() && unsafe { pyre_object::is_cell(slot) } {
            unsafe { pyre_object::w_cell_get(slot) }
        } else {
            slot
        };
        if value == PY_NULL {
            return Err(crate::pyframe::deref_unbound_error(self.code(), idx));
        }
        self.push(value);
        Ok(())
    }

    /// STORE_DEREF — unified index. Stores into cell if present.
    ///
    /// PyPy: pyopcode.py STORE_DEREF → cell.set(value)
    fn store_deref(&mut self, idx: usize) -> Result<(), PyError> {
        let value = self.pop();
        // CPython 3.14 compile.c keeps an explicit class-body `__class__`
        // assignment in the namespace (`STORE_NAME`) while the implicit cell
        // remains available for methods and is filled by `type.__new__`.
        // The pinned RustPython compiler emits STORE_DEREF for that assignment;
        // normalize its semantics at the opcode boundary.
        if crate::pyframe::class_scope_class_deref_is_name(self.code(), idx) {
            return self.store_name_value("__class__", usize::MAX, value);
        }
        let slot = locals_w!(self)[idx];
        if !slot.is_null() && unsafe { pyre_object::is_cell(slot) } {
            unsafe { pyre_object::w_cell_set(slot, value) };
        } else {
            self.set_locals_w(idx, value);
        }
        Ok(())
    }

    /// LOAD_CLOSURE — unified index. Push cell object itself (not contents).
    ///
    /// PyPy: pyopcode.py LOAD_CLOSURE → push cell for closure capture.
    fn load_closure(&mut self, idx: usize) -> Result<(), PyError> {
        let cell = locals_w!(self)[idx];
        self.push(cell);
        Ok(())
    }

    /// MAKE_CELL — wrap the slot value in a Cell.
    ///
    /// CPython 3.13 / RustPython MAKE_CELL — create cell object in slot.
    /// Wraps the current value (PY_NULL if uninitialized) in a Cell.
    /// LoadFast on cell slots returns the cell object itself (needed for
    /// closure creation via BUILD_TUPLE + SET_FUNCTION_ATTRIBUTE).
    ///
    /// `initialize_frame_scopes` already installs an empty cell for every
    /// pure cellvar (a cellvar not sharing a locals slot).  A cellvar which
    /// does share a locals slot must always wrap that slot's raw value here,
    /// even when the Python argument itself happens to be a `cell` object.
    /// PyPy's `PyFrame.init_cells` has distinct argument and cell slots, so
    /// `cell.set(locals[argnum])` naturally preserves this extra level.
    /// Only the pre-installed pure-cellvar slot is already the cell which
    /// MAKE_CELL denotes (notably the implicit `__class__` cell).
    fn make_cell(&mut self, idx: usize) -> Result<(), PyError> {
        let current = locals_w!(self)[idx];
        let shares_local_slot = idx < self.code().varnames.len();
        if shares_local_slot || current.is_null() || !unsafe { pyre_object::is_cell(current) } {
            // pyframe.py `PyFrame.initialize_frame_scopes` `Cell(..., self.pycode.cell_families[i])` —
            // the cellvar this parameter slot was promoted for.
            let family = unsafe {
                crate::pycode::w_code_cell_family(self.pycode as pyre_object::PyObjectRef, idx)
            };
            // `w_cell_new` is a collecting malloc (`nestedscope.py` `Cell.__init__`).
            // framework.py gct_direct_call / shadowstack.py pop_roots rewrite
            // the frame and the wrapped value before `set_locals_w`.
            let mut current = current;
            let anchor = FrameAnchor::new(self);
            let cell =
                pyre_object::with_roots!(current => pyre_object::w_cell_new(current, family));
            unsafe { &mut *anchor.live() }.set_locals_w(idx, cell);
        }
        Ok(())
    }

    fn delete_deref(&mut self, idx: usize) -> Result<(), PyError> {
        if crate::pyframe::class_scope_class_deref_is_name(self.code(), idx) {
            return self.delete_name("__class__", usize::MAX);
        }
        // `pyopcode.py DELETE_DEREF`: fetch the cell, raise if empty, then
        // `cell.set(None)` — clear the cell *contents* (PY_NULL is the empty
        // marker), not the slot pointer that holds the cell.  The cell lives at
        // `locals_w!(self)[idx]`, the same slot `load_deref`/`store_deref` use.
        let slot = locals_w!(self)[idx];
        let is_cell = !slot.is_null() && unsafe { pyre_object::is_cell(slot) };
        let contents = if is_cell {
            unsafe { pyre_object::w_cell_get(slot) }
        } else {
            slot
        };
        if contents == PY_NULL {
            return Err(crate::pyframe::deref_unbound_error(self.code(), idx));
        }
        if is_cell {
            unsafe { pyre_object::w_cell_set(slot, PY_NULL) };
        } else {
            self.set_locals_w(idx, PY_NULL);
        }
        Ok(())
    }

    // ── Exception handling ──

    fn raise_varargs(&mut self, argc: usize) -> Result<(), PyError> {
        match argc {
            0 => {
                // Bare `raise` — re-raise current exception
                // PyPy: executioncontext.py sys_exc_info
                let exc = get_sys_exception();
                if exc.is_null() || unsafe { pyre_object::is_none(exc) } {
                    Err(PyError::runtime_error("No active exception to reraise"))
                } else if unsafe { pyre_object::is_exception(exc) } {
                    // RAISE_VARARGS(nbargs=0) re-raises the active exception via
                    // RaiseWithExplicitTraceback, i.e. without recording a fresh
                    // traceback for this frame.  Preserving the exception's existing
                    // w_traceback keeps its identity stable (mirroring the RERAISE
                    // opcode below), which the except* metadata check
                    // (_is_same_exception_metadata) relies on.
                    let mut err = unsafe { PyError::from_exc_object(exc) };
                    err.set_attach_tb(false);
                    Err(err)
                } else {
                    Err(PyError::runtime_error("No active exception to reraise"))
                }
            }
            1 => {
                // pyopcode.py:708-722 — cause=None, normalize exc.
                let w_value = self.pop();
                unsafe {
                    if crate::baseobjspace::exception_is_valid_obj_as_class_w(w_value) {
                        // The class is a nursery object only when it is a heap
                        // type. `instantiate_raised_class` allocates the
                        // instance (`malloc_fixedsize` → `collect_and_reserve`),
                        // so pin the class and re-read it afterwards.
                        let _roots = pyre_object::gc_roots::push_roots();
                        let value_slot = pyre_object::gc_roots::shadow_stack_len();
                        let _ = pyre_object::gc_roots::pin_root(w_value);
                        let result = instantiate_raised_class(
                            pyre_object::gc_roots::shadow_stack_get(value_slot),
                        )?;
                        // Re-read the class. `attach_raise_cause` does not use
                        // it; the read is what drops the pre-move local.
                        let _ = pyre_object::gc_roots::shadow_stack_get(value_slot);
                        attach_raise_cause(result, None)?;
                        Err(PyError::from_exc_object(result))
                    } else if pyre_object::is_exception(w_value) {
                        attach_raise_cause(w_value, None)?;
                        Err(PyError::from_exc_object(w_value))
                    } else {
                        Err(PyError::type_error(
                            "exceptions must derive from BaseException",
                        ))
                    }
                }
            }
            2 => {
                // pyopcode.py:704-722 — pop+normalize cause first, then exc.
                let raw_cause = self.pop();
                // `normalize_raise_cause` returns `Ok(null)` for a null/absent
                // cause; report absence as `None` so the value is never
                // `Some(null)` (mirrors the JIT paths call_jit.rs / trace_opcode.rs).
                let c = normalize_raise_cause(raw_cause)?;
                let cause = if c.w_cause.is_null() { None } else { Some(c) };
                // `normalize_raise_cause` calls a class cause
                // (`space.call_function(w_cause)`), which can collect and move
                // this frame. `PyFrame::pop` does not reload, so the second
                // pop takes the live frame, as `framework.py` `pop_roots`
                // reloads `self` after the call.
                let w_value = self.live_mut().pop();
                unsafe {
                    if crate::baseobjspace::exception_is_valid_obj_as_class_w(w_value) {
                        // Root the class and the normalized `RaiseCause` handle
                        // across the instantiation. `instantiate_raised_class`
                        // allocates (`malloc_fixedsize` → `collect_and_reserve`).
                        // The handle's trace keeps `w_cause` and `invalid`.
                        let _roots = pyre_object::gc_roots::push_roots();
                        let value_slot = pyre_object::gc_roots::shadow_stack_len();
                        let _ = pyre_object::gc_roots::pin_root(w_value);
                        let cause_slot = cause.map(|c| {
                            let slot = pyre_object::gc_roots::shadow_stack_len();
                            let _ = pyre_object::gc_roots::pin_root(c.as_pyobject_ref());
                            slot
                        });
                        let result = instantiate_raised_class(
                            pyre_object::gc_roots::shadow_stack_get(value_slot),
                        )?;
                        let _ = pyre_object::gc_roots::shadow_stack_get(value_slot);
                        let cause = cause_slot.map(|slot| unsafe {
                            RaiseCauseRef::from_pyobject_ref(
                                pyre_object::gc_roots::shadow_stack_get(slot),
                            )
                        });
                        attach_raise_cause(result, cause)?;
                        Err(PyError::from_exc_object(result))
                    } else if pyre_object::is_exception(w_value) {
                        let _roots = pyre_object::gc_roots::push_roots();
                        let cause_slot = cause.map(|c| {
                            let slot = pyre_object::gc_roots::shadow_stack_len();
                            let _ = pyre_object::gc_roots::pin_root(c.as_pyobject_ref());
                            slot
                        });
                        let cause = cause_slot.map(|slot| unsafe {
                            RaiseCauseRef::from_pyobject_ref(
                                pyre_object::gc_roots::shadow_stack_get(slot),
                            )
                        });
                        attach_raise_cause(w_value, cause)?;
                        Err(PyError::from_exc_object(w_value))
                    } else {
                        Err(PyError::type_error(
                            "exceptions must derive from BaseException",
                        ))
                    }
                }
            }
            _ => Err(PyError::type_error("too many arguments for raise")),
        }
    }

    fn end_finally(&mut self) -> Result<(), PyError> {
        // Pop the exception or None from stack
        let _ = self.pop();
        Ok(())
    }

    // ── Import ──
    // PyPy: pyopcode.py IMPORT_NAME
    // Stack: [level, fromlist] → pops both, pushes module object.
    fn import_module(&mut self, name: &str) -> Result<PyObjectRef, PyError> {
        if let Some(m) = crate::importing::get_sys_module(name) {
            return Ok(m);
        }
        import_module_importhook(rustpython_wtf8::Wtf8::new(name), self.get_w_globals())
    }

    fn build_template_op(&mut self) -> Result<(), PyError> {
        // Stack: [strings, interpolations] (two tuples the compiler split).
        let interpolations = self.pop();
        let strings = self.pop();
        self.call_module_helper("_template", "_build_template", &[strings, interpolations])
    }

    fn build_interpolation_op(
        &mut self,
        conversion: u32,
        has_format_spec: bool,
    ) -> Result<(), PyError> {
        // Stack: [value, expression, format_spec?] — format_spec present only
        // when the oparg low bit is set, else it defaults to the empty string.
        // Pop before allocating the empty format spec: `w_str_new` collects,
        // and shadowstack.py pop_roots rewrites `self`.
        let format;
        let expression;
        let value;
        if has_format_spec {
            format = self.pop();
            expression = self.pop();
            value = self.pop();
        } else {
            expression = self.pop();
            value = self.pop();
            format = pyre_object::PY_NULL;
        }
        let anchor = FrameAnchor::new(self);
        let result = self.build_interpolation_values(
            value,
            expression,
            format,
            conversion,
            has_format_spec,
        )?;
        Self::push_anchored(&anchor, result)
    }

    /// `pyopcode.py CALL_INTRINSIC_1`'s PEP 695 helpers. The trait default
    /// keeps the popped operand in a native local across the `_typing`
    /// import; a nursery operand does not survive that (`test.test_global`
    /// under a small nursery).
    fn typing_intrinsic_1(&mut self, helper: &str) -> Result<(), PyError> {
        let arg = self.pop_value()?;
        self.call_module_helper("_typing", helper, &[arg])
    }

    /// Two-operand variant: TOS is the second argument, TOS1 the first.
    fn typing_intrinsic_2(&mut self, helper: &str) -> Result<(), PyError> {
        let arg2 = self.pop_value()?;
        let arg1 = self.pop_value()?;
        self.call_module_helper("_typing", helper, &[arg1, arg2])
    }

    fn import_name(&mut self, _name: &str, nameindex: usize, flags: u32) -> Result<(), PyError> {
        // `pyopcode.py IMPORT_NAME`: the popped fromlist / level stay
        // livevars across `getname_w` and `__import__`.  `intern_str_value`
        // (the no-table fallback of `w_code_getname_w_or_new`) and the
        // import itself both collect, so the copies must sit on the
        // shadow stack the way `build_interpolation_op` roots its pops.
        // Pass `self` into `importing::import_name`: a reloaded frame
        // (`FrameAnchor.live` or `pin_root`+`get`) as that argument Skips
        // `importing::import_name`. The anchor covers the push after
        // `__import__` (`shadowstack.py` pop_roots).
        let _import_roots = pyre_object::gc_roots::push_roots();
        let fromlist_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(self.pop());
        let flag_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(self.pop());
        // Frame first: `getname_u` / `w_code_getname_w_or_new` collect.
        // `pyopcode.py IMPORT_NAME` reads `get_w_globals` after `getname_w`;
        // the frame livevar is what makes that safe upstream. Do not write
        // the mapping into `debugdata.w_globals` — that slot is an override
        // only, and `get_w_globals` would then read a second word the
        // payload may not forward.
        let anchor = FrameAnchor::new(self);
        let _ = pyre_object::gc_roots::pin_root(unsafe { (*anchor.live()).get_w_globals() });
        let locals_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(unsafe { (*anchor.live()).get_w_locals() });
        let name = unsafe { (*anchor.live()).getname_u(nameindex)? };
        let w_modulename = unsafe {
            crate::pycode::w_code_getname_w_or_new((*anchor.live()).getcode_w(), nameindex, name)
        };
        let name_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(w_modulename);
        unsafe {
            (*anchor.live()).refresh_debug_mappings(
                pyre_object::PY_NULL,
                pyre_object::gc_roots::shadow_stack_get(locals_slot),
            );
        }
        // `w_code_getname_w_or_new` can collect. The frame is
        // `malloc_fixedsize` and may move; `self` is then from-space.
        // `eval_lazy_import_name` is already `dont_look_inside`, so
        // reloading through the anchor does not Skip a looked-inside
        // graph. `importing::import_name` still takes `self` so the
        // prepass does not Skip that body.
        let w_obj = if flags & 2 == 0 {
            crate::lazyimport::eval_lazy_import_name(
                unsafe { &mut *anchor.live() },
                pyre_object::gc_roots::shadow_stack_get(name_slot),
                pyre_object::gc_roots::shadow_stack_get(fromlist_slot),
                pyre_object::gc_roots::shadow_stack_get(flag_slot),
                flags & 1 != 0,
            )?
        } else {
            crate::importing::import_name(
                self,
                pyre_object::gc_roots::shadow_stack_get(name_slot),
                pyre_object::gc_roots::shadow_stack_get(fromlist_slot),
                pyre_object::gc_roots::shadow_stack_get(flag_slot),
            )?
        };
        Self::push_anchored(&anchor, w_obj)
    }

    // PyPy: pyopcode.py IMPORT_FROM
    // Stack: [module] → peek module, push getattr(module, name)
    fn import_from(&mut self, name: &str) -> Result<(), PyError> {
        let module = self.peek();
        let anchor = FrameAnchor::new(self);
        let attr = if unsafe { is_lazy_import(module) } {
            crate::lazyimport::lazy_import_from(module, name)?
        } else {
            crate::importing::import_from(module, name)?
        };
        Self::push_anchored(&anchor, attr)
    }

    // ── ContainsOp (in / not in) ──
    // PyPy: pyopcode.py COMPARE_OP with 'in' / 'not in'

    fn contains_op(&mut self, invert: crate::bytecode::Invert) -> Result<(), PyError> {
        // `pyopcode.py CONTAINS_OP`: `w_2 = popvalue(); w_1 = popvalue();
        // space.contains_w(w_2, w_1)`. Exact-builtin membership does not
        // collect; `contains` pins only the subclass/override arm.
        let mut haystack = self.pop();
        let mut needle = self.pop();
        let anchor = FrameAnchor::new(self);
        let result = pyre_object::with_roots!(haystack, needle => crate::baseobjspace::contains(haystack, needle))?;
        let inverted = match invert {
            crate::bytecode::Invert::No => result,
            crate::bytecode::Invert::Yes => !result,
        };
        Self::push_anchored(&anchor, pyre_object::w_bool_from(inverted))
    }

    // ── ToBool ──
    // CPython 3.13: converts TOS to bool

    fn to_bool(&mut self) -> Result<(), PyError> {
        let mut val = self.pop();
        // `pyopcode.py JUMP_IF_*` / `UNARY_NOT` call `space.is_true` on
        // `self` as a GCREF local. An erasable `with_roots!` slot
        // (`framework.py` `gct_direct_call`, `shadowstack.py`
        // `push_roots`/`pop_roots`) reloads the moved frame after is_true.
        if majit_metainterp::jit::we_are_jitted() {
            // Frame is a GCREF across is_true (`pyopcode.py JUMP_IF_*` /
            // `UNARY_NOT`, `shadowstack.py push_roots`/`pop_roots`).
            let mut self_ref = self as *mut PyFrame as PyObjectRef;
            let truth = pyre_object::with_roots!(self_ref => crate::baseobjspace::is_true(val))?;
            return unsafe { &mut *(self_ref as *mut PyFrame) }
                .push_value(pyre_object::w_bool_from(truth));
        }
        let anchor = FrameAnchor::new(self);
        let truth = pyre_object::with_roots!(val => crate::baseobjspace::is_true(val))?;
        Self::push_anchored(&anchor, pyre_object::w_bool_from(truth))
    }

    // ── DeleteSubscr ──

    fn delete_subscript(&mut self) -> Result<(), PyError> {
        let mut index = self.pop();
        let mut obj = self.pop();
        // pyopcode.py DELETE_SUBSCR: pop then space.delitem. Root the popped
        // livevars across that collecting call (shadowstack.py push_roots).
        pyre_object::with_roots!(obj, index => crate::baseobjspace::delitem(obj, index))
    }

    // ── DeleteFast ──

    fn delete_fast(&mut self, idx: usize) -> Result<(), PyError> {
        if locals_w!(self)[idx].is_null() {
            // `pyopcode.py DELETE_FAST` → `_load_fast_failed`.
            return Err(self._load_fast_failed(idx));
        }
        self.set_locals_w(idx, PY_NULL);
        Ok(())
    }

    // ── FormatSimple (str(TOS)) ──
    fn format_simple(&mut self) -> Result<(), PyError> {
        let mut val = self.pop();
        // `f'{x}'` → `PyObject_Format(x, NULL)`; a user `__format__` is
        // invoked with an empty spec, otherwise this is `str(value)`.
        let anchor = FrameAnchor::new(self);
        let s = pyre_object::with_roots!(val => {
            crate::runtime_ops::format_value(val, pyre_object::PY_NULL)
        })?;
        Self::push_anchored(&anchor, s)
    }

    // ── FormatWithSpec (format(TOS1, TOS)) ──
    fn format_with_spec(&mut self) -> Result<(), PyError> {
        let mut spec = self.pop();
        let mut val = self.pop();
        // `PyObject_Format(value, spec)` — dispatch to a user-defined
        // `__format__` when present, else apply the shared spec parser
        // (empty spec → `str(value)`).  `runtime_ops::format_value` keeps
        // f-string `{n:08.3f}` and `"{:08.3f}".format(n)` identical, and
        // reads a non-`str`/non-UTF-8 spec as empty rather than panicking.
        let anchor = FrameAnchor::new(self);
        let s = pyre_object::with_roots!(val, spec => {
            crate::runtime_ops::format_value(val, spec)
        })?;
        Self::push_anchored(&anchor, s)
    }

    // ── ConvertValue (repr/str/ascii conversion) ──
    fn convert_value(&mut self, conv: crate::bytecode::ConvertValueOparg) -> Result<(), PyError> {
        let mut val = self.pop();
        // An instance dunder returns its str object (`DescrOperation.str`).
        // Every other shape is built as WTF-8, so a lone surrogate (a str,
        // or an exception whose single argument is a str) survives a Rust
        // `String`.  This is the path the `'%s' % x` rewrite takes.
        let code = crate::runtime_ops::convert_value_code(conv);
        let anchor = FrameAnchor::new(self);
        let converted =
            pyre_object::with_roots!(val => crate::runtime_ops::convert_value(val, code))?;
        Self::push_anchored(&anchor, converted)
    }

    // ── CopyFreeVars ──
    // CPython 3.13: copy n freevars from function closure to frame cell slots
    fn copy_free_vars(&mut self, _count: usize) -> Result<(), PyError> {
        // No-op — closure passing needs call-site integration
        // The closure tuple is on the Function, but COPY_FREE_VARS
        // runs inside the callee frame which doesn't have a reference to
        // the function object. Need to pass closure during frame creation.
        Ok(())
    }

    // ── SetFunctionAttribute ──
    /// CPython 3.13 SET_FUNCTION_ATTRIBUTE: pop attr, pop func, set, push func.
    /// Stack effect: (2) → (1)
    /// CPython 3.13 SET_FUNCTION_ATTRIBUTE: (attr, func -- func)
    /// attr = TOS1 (below), func = TOS (top).
    /// Pops both, sets attribute on func, pushes func back.
    fn set_function_attribute_with_flag(
        &mut self,
        flag: crate::bytecode::MakeFunctionFlag,
    ) -> Result<(), PyError> {
        use crate::bytecode::MakeFunctionFlag;
        let func = self.pop(); // TOS = function
        let attr = self.pop(); // TOS1 = attribute value (closure tuple etc.)
        // `w_str_from_wtf8_managed` on the Annotate arm collects.
        // framework.py gct_direct_call / shadowstack.py pop_roots rewrite
        // the frame and the function before the push (`pyopcode.py`
        // SET_FUNCTION_ATTRIBUTE).
        let roots = pyre_object::gc_roots::push_roots();
        let func_slot = roots.base();
        let _ = roots.pin_root(func);
        let attr_slot = func_slot + 1;
        let _ = roots.pin_root(attr);
        let frame_slot = attr_slot + 1;
        let _ = roots.pin_root(self as *mut PyFrame as PyObjectRef);
        match flag {
            MakeFunctionFlag::Closure => unsafe {
                let closure = crate::function::function_closure_from_tuple(roots.get(attr_slot));
                if closure.is_null()
                    && !roots.get(attr_slot).is_null()
                    && !pyre_object::is_none(roots.get(attr_slot))
                    && pyre_object::gc_hook::gc_alloc_failed_pending()
                {
                    return Err(crate::runtime_ops::fetch_memory_error());
                }
                crate::function_set_closure(roots.get(func_slot), closure);
            },
            MakeFunctionFlag::Defaults => unsafe {
                let defs_w = crate::function::function_fixedview(roots.get(attr_slot));
                if defs_w.is_null() && pyre_object::gc_hook::gc_alloc_failed_pending() {
                    return Err(crate::runtime_ops::fetch_memory_error());
                }
                crate::function_set_defaults(roots.get(func_slot), defs_w);
            },
            MakeFunctionFlag::KwOnlyDefaults => unsafe {
                crate::function::function_set_kwdefaults_from_definition(
                    roots.get(func_slot),
                    roots.get(attr_slot),
                );
            },
            MakeFunctionFlag::Annotations => {
                // `pypy/interpreter/function.py:553-559
                // fset_func_annotations` — MAKE_FUNCTION ANNOTATIONS
                // (oparg.rs:352 `MakeFunctionFlag::Annotations = 2`)
                // carries the eager annotations dict.  PyPy stores it
                // on `self.w_ann`; pyre stamps the typed
                // `Function.w_ann` slot directly so
                // `f.__annotations__ is f.__annotations__` holds
                // (the getattr arm reads the same field) instead of
                // routing through a side table.
                unsafe {
                    crate::function::function_set_annotations(
                        roots.get(func_slot),
                        roots.get(attr_slot),
                    )
                };
            }
            MakeFunctionFlag::Annotate => {
                // PEP 649: lazy annotations.  `attr` is the
                // `__annotate__` callable the `__annotations__` getter
                // evaluates with `format=1` when the runtime dict is
                // requested; stored on the function's typed
                // `w_annotate` slot (CPython 3.14 `func_annotate`).
                // CPython 3.14's annotations compile scope is qualified as
                // `<target>.__annotate__`.  The external compiler currently
                // supplies only the enclosing scope, so finish the compiler
                // metadata at the bytecode operation that binds the annotate
                // function to its target.
                let mut qualname =
                    unsafe { crate::function::function_get_qualname(roots.get(func_slot)) };
                qualname.push_str(".__annotate__");
                let w_qualname = pyre_object::w_str_from_wtf8_managed(qualname);
                unsafe {
                    crate::function::function_set_qualname(roots.get(attr_slot), w_qualname);
                    crate::function::function_set_annotate_unchecked(
                        roots.get(func_slot),
                        roots.get(attr_slot),
                    );
                }
            }
            // `MakeFunctionFlag::TypeParams` names the tuple of
            // TypeVar / ParamSpec / TypeVarTuple bound by a PEP 695 generic
            // function, but the codegen never sets that bit: the parameters
            // reach the function through
            // `CALL_INTRINSIC_2 INTRINSIC_SET_FUNCTION_TYPE_PARAMS`, whose
            // `set_function_typeparams` writes `Function.w_typeparams`.
            // Accept the operand rather than panic on a bytecode stream that
            // does carry it.
            MakeFunctionFlag::TypeParams => {}
        }
        unsafe { &mut *(roots.get(frame_slot) as *mut PyFrame) }.push(roots.get(func_slot));
        Ok(())
    }

    // ── PushExcInfo ──
    // PyPy: executioncontext.py enter_frame / normalize_exception
    fn push_exc_info(&mut self) -> Result<(), PyError> {
        let exc = self.pop();
        // Save previous exception, set current.  Routed through the
        // named TLS accessors (not a raw `CURRENT_EXCEPTION.with`
        // closure) so the codewriter sees two residual-callable leaves
        // with registered fnaddrs instead of an unresolvable
        // `LocalKey::with` monomorphization — the same per-thread slot
        // the compiled trace reads/writes through
        // `get_current_exception_fn` / `set_current_exception_fn`.
        let w_prev = current_exception_or_none();
        set_current_exception(exc);
        // `PUSH_EXC_INFO` transfers ownership from the propagating `PyError`
        // to the execution context.  Its `sys_exc_value` slot and raw
        // exception children are walked above, so the temporary propagation
        // root must no longer retain a completed handler's traceback.
        set_in_flight_exception(pyre_object::PY_NULL);
        // Push "previous exception" for later restore
        self.push(w_prev);
        // Push the exception value back
        self.push(exc);
        Ok(())
    }

    // ── CheckExcMatch ──
    // TOS = exception type to match, TOS1 = caught exception
    // Pops type, peeks exc, pushes bool result
    fn check_exc_match(&mut self) -> Result<(), PyError> {
        // pyopcode.py CHECK_EXC_MATCH: pop the type, peek the exception so it
        // stays on the value stack, then cmp_exc_match / pushvalue(newbool).
        // The popped type is a livevar across validation (`issubtype_w` /
        // `__subclasscheck__`); shadowstack.py pop_roots rewrites `self`
        // before the push.
        let type_roots = pyre_object::gc_roots::push_roots();
        let type_slot = type_roots.base();
        let _ = type_roots.pin_root(self.pop());
        let anchor = FrameAnchor::new(self);
        // pyopcode.py cmp_exc_match split:
        //   validate_check_exc_match_class raises TypeError(CANNOT_CATCH_MSG)
        //   for invalid except targets (`raise oefmt(...)` upstream).
        //   check_exc_match_against computes the match boolean.
        // PyPy keeps both in a single `@jit.unroll_safe cmp_exc_match`;
        // the JIT inlines and the `raise` becomes a guard. Pyre splits
        // so the bool-returning hot helper keeps a 1-register ABI for
        // residual JIT calls; the validity gate runs in this BC handler
        // (outside the residual call path) and lifts to `?` propagation.
        validate_check_exc_match_class(type_roots.get(type_slot))?;
        let exc_value = unsafe { &mut *anchor.live() }.peek();
        let matched = check_exc_match_against(exc_value, type_roots.get(type_slot));
        Self::push_anchored(&anchor, pyre_object::w_bool_from(matched))
    }

    fn check_eg_match(&mut self) -> Result<(), PyError> {
        // `pyopcode.py CHECK_EG_MATCH`: pop the type, peek the exception so it
        // stays on the value stack for the whole match, then either push None
        // or `settopvalue(rest)` + push the match.
        let match_type = self.pop();
        let exc = self.peek();
        let last_instr = self.last_instr as i64;
        let anchor = FrameAnchor::new(self);
        let (new_tos1, matching) = self.check_eg_match_values(exc, match_type, last_instr)?;
        let frame = unsafe { &mut *anchor.live() };
        frame.settopvalue(new_tos1, 0);
        frame.push(matching);
        Ok(())
    }

    fn prep_reraise_star(
        &mut self,
        mut orig: Self::Value,
        mut exceptions: Self::Value,
    ) -> Result<Self::Value, PyError> {
        pyre_object::with_roots!(orig, exceptions => {
            crate::builtins::exception_group_prep_reraise_star(orig, exceptions)
        })
    }

    // ── PopExcept ──
    fn pop_except(&mut self) -> Result<(), PyError> {
        // Restore previous exc_info from stack.  Named TLS accessor for
        // the same codewriter-resolvability reason as `push_exc_info`.
        let w_prev_exc = self.pop();
        restore_exc_info(w_prev_exc);
        self.failed_attr_after_pop_except();
        Ok(())
    }

    // ── Reraise ──
    // `pypy/interpreter/pyopcode.py RERAISE`.
    //
    // `RERAISE` reads the operand `PUSH_EXC_INFO` left on the value stack, so
    // this opcode only sees a non-exception when the frame's stack slot itself
    // went bad between the two. That is unreachable for a correct interpreter,
    // and the intermittent `test_asyncio` failures reach it — hence the
    // diagnostic below rather than a bare `TypeError`.
    fn reraise(&mut self, oparg: u32) -> Result<(), PyError> {
        // pyopcode.py:1357-1363
        let reraise_lasti: i32 = if oparg != 0 {
            // pyopcode.py:1361 — self.space.int_w(self.peekvalue(oparg))
            crate::baseobjspace::int_w(self.peekvalue(oparg as usize))? as i32
        } else {
            -1
        };
        // pyopcode.py:1364 — w_exc = self.popvalue()
        let w_exc = self.popvalue();
        // pyopcode.py:1367 — w_value = space.interp_w(W_BaseException, w_exc)
        if w_exc.is_null() || !unsafe { pyre_object::is_exception(w_exc) } {
            if reraise_diag_enabled() {
                // Snapshot the absolute slots, not a deref of TOS. A depth
                // miscount leaves the exception one slot away; a cleared slot
                // is NULL; a non-object bit pattern is the address itself.
                let depth = self.valuestackdepth;
                let stack_base = self.stack_base();
                let code = self.code();
                let code_name = code.obj_name.as_str();
                let opcode = if self.last_instr >= 0 {
                    crate::pyopcode::decode_instruction_at(code, self.last_instr as usize)
                        .map(|(instruction, _)| u8::from(instruction).to_string())
                        .unwrap_or_else(|| "?".to_string())
                } else {
                    "pre".to_string()
                };
                reraise_bad_operand_diag(
                    w_exc,
                    oparg,
                    code_name,
                    self.last_instr,
                    &opcode,
                    stack_base,
                    depth,
                    self,
                );
            }
            return Err(PyError::type_error(
                "exception must derive from BaseException",
            ));
        }
        // pyopcode.py:1368-1369 — w_type = space.type(w_exc); operr = OperationError(w_type, w_exc, w_value.w_traceback)
        let mut err = unsafe { PyError::from_exc_object(w_exc) };
        // pyopcode.py — raise RaiseWithExplicitTraceback(operr, reraise_lasti)
        err.set_attach_tb(false);
        err.set_reraise_lasti(reraise_lasti);
        Err(err)
    }

    // ── LoadFromDictOrGlobals ──
    // CPython 3.13: LOAD_FROM_DICT_OR_GLOBALS — try TOS dict first, then globals
    fn load_from_dict_or_globals(&mut self, name: &str, nameindex: usize) -> Result<(), PyError> {
        // `w_code_getname_w_or_new` realizes the `co_names_w` slot on its
        // first read, so the popped mapping crosses an allocation.
        // FrameAnchor before that intern: `pycode.getname_w` may allocate,
        // and shadowstack.py pop_roots rewrites `self`.
        let roots = pyre_object::gc_roots::push_roots();
        let mapping_slot = roots.base();
        let _ = roots.pin_root(self.pop());
        let anchor = FrameAnchor::new(self);
        let key =
            unsafe { crate::pycode::w_code_getname_w_or_new(self.getcode_w(), nameindex, name) };
        match crate::baseobjspace::getitem(roots.get(mapping_slot), key) {
            Ok(value) => {
                // The mapping may be the raw type namespace.  `setdictvalue`
                // parks an `ObjectMutableCell` there; the loaded name is the
                // payload.
                let value = unsafe { pyre_object::celldict::unwrap_cell(value) };
                return Self::push_anchored(&anchor, value);
            }
            Err(err) if matches!(err.kind, PyErrorKind::KeyError) => {}
            Err(err) => return Err(err),
        }

        let value = unsafe { &mut *anchor.live() }.load_global_value(name, nameindex)?;
        Self::push_anchored(&anchor, value)
    }

    // ── LoadFromDictOrDeref ──
    // CPython 3.13: LOAD_FROM_DICT_OR_DEREF — used by the PEP 695 type-param
    // scope.  Pop the namespace mapping (TOS), try `mapping[name]`, then fall
    // back to the cell / free variable at `idx`.
    fn load_from_dict_or_deref(&mut self, idx: usize, name: &str) -> Result<(), PyError> {
        let mapping = self.pop();
        let anchor = FrameAnchor::new(self);
        let value = self.load_from_dict_or_deref_value(mapping, false, PY_NULL, idx, name)?;
        Self::push_anchored(&anchor, value)
    }

    // ── GetLen ──
    fn get_len(&mut self, obj: PyObjectRef) -> Result<PyObjectRef, PyError> {
        let len = crate::baseobjspace::len(obj)?;
        Ok(len)
    }

    // ── Pattern matching (PEP 634) ──
    // Each opcode is the stack shuffle around an `opcode_ops` value-level
    // helper; the JIT residuals (`bh_match_*_fn`) call the same helpers.
    fn match_mapping(&mut self) -> Result<(), PyError> {
        let subject = PyFrame::peek_at(self, 0);
        self.push(crate::opcode_ops::match_mapping_value(subject));
        Ok(())
    }

    fn match_sequence(&mut self) -> Result<(), PyError> {
        let subject = PyFrame::peek_at(self, 0);
        self.push(crate::opcode_ops::match_sequence_value(subject));
        Ok(())
    }

    // MATCH_KEYS: STACK[-1] = keys tuple, STACK[-2] = subject (neither popped).
    /// `pyopcode.py MATCH_KEYS` is `@jit.unroll_safe`.
    #[majit_macros::unroll_safe]
    fn match_keys(&mut self) -> Result<(), PyError> {
        let keys = PyFrame::peek_at(self, 0);
        let subject = PyFrame::peek_at(self, 1);
        let anchor = FrameAnchor::new(self);
        let result = crate::opcode_ops::match_keys_value(subject, keys)?;
        Self::push_anchored(&anchor, result)
    }

    // MATCH_CLASS count: STACK[-1] = keyword attr-name tuple, STACK[-2] = class,
    // STACK[-3] = subject (all popped). Push the extracted-attrs tuple on a
    // match, else None. `count` is the number of positional sub-patterns.
    /// `pyopcode.py _match_class` is `@jit.unroll_safe`.
    #[majit_macros::unroll_safe]
    fn match_class(&mut self, count: usize) -> Result<(), PyError> {
        let kwd_attrs = self.pop();
        let cls = self.pop();
        let subject = self.pop();
        let anchor = FrameAnchor::new(self);
        let result = crate::opcode_ops::match_class_value(subject, cls, kwd_attrs, count)?;
        Self::push_anchored(&anchor, result)
    }

    // ── LoadFastAndClear (comprehension scope) ──
    fn load_fast_and_clear(&mut self, idx: usize) -> Result<(), PyError> {
        let val = locals_w!(self)[idx];
        self.push(val);
        self.set_locals_w(idx, PY_NULL);
        Ok(())
    }

    // ── BuildSet ──
    /// `pyopcode.py BUILD_SET` is `@jit.unroll_safe`: `space.newset()`, then
    /// `call_method(w_set, 'add', peekvalue(i))` from `itemcount-1` down to
    /// 0, then `dropvalues` / `pushvalue`.
    #[majit_macros::unroll_safe]
    fn build_set(&mut self, count: usize) -> Result<(), PyError> {
        // The allocation and each `add` (user `__hash__`) may relocate a
        // nursery frame; reread it through the anchor after every one.
        let anchor = FrameAnchor::new(self);
        let set_obj = pyre_object::w_set_new();
        let _roots = pyre_object::gc_roots::push_roots();
        let set_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(set_obj);
        let mut i = count;
        while i > 0 {
            i -= 1;
            let w_item = PyFrame::peek_at(unsafe { &mut *anchor.live() }, i);
            crate::baseobjspace::call_method_add(
                pyre_object::gc_roots::shadow_stack_get(set_slot),
                w_item,
            )?;
        }
        let frame = unsafe { &mut *anchor.live() };
        frame.dropvalues(count);
        frame.push(pyre_object::gc_roots::shadow_stack_get(set_slot));
        Ok(())
    }

    // ── DictUpdate ──
    // [3.14-spec] `inst(DICT_UPDATE)` runs `PyDict_Update` and rewrites an
    // `AttributeError` it surfaced to "'<T>' object is not a mapping", so a
    // user `keys()` raising one reads the same way.  `PyFrame.DICT_UPDATE`
    // gates `space.ismapping_w` ahead of the update instead and lets such an
    // error through.  `dict_update_value` is the wrapper that draws the line
    // where 3.14 does.
    fn dict_update(&mut self, i: usize) -> Result<(), PyError> {
        let mut source = self.pop();
        let mut dict = PyFrame::peek_at(self, i - 1);
        pyre_object::with_roots!(dict, source => crate::opcode_ops::dict_update_value(dict, source))
    }

    // ── DictMerge ──
    // pypy/interpreter/pyopcode.py DICT_MERGE → _dict_merge
    // (pyopcode.py).
    fn dict_merge(&mut self, i: usize) -> Result<(), PyError> {
        let mut source = self.pop();
        let mut dict = PyFrame::peek_at(self, i - 1);
        // pyopcode.py:1514 — callable = peekvalue(oparg + 2)
        // Stack after pop: [..., callable, NULL, args_tuple, dict]
        let mut w_callable = if self.valuestackdepth > i + 2 {
            PyFrame::peek_at(self, i + 2)
        } else {
            pyre_object::PY_NULL
        };
        pyre_object::with_roots!(dict, source, w_callable => {
            crate::opcode_ops::dict_merge_value(dict, source, w_callable)
        })
    }

    // ── MapAdd ──
    // PyPy: STORE_MAP/MAP_ADD; CPython: MAP_ADD
    // dict = STACK[-i-2]; dict[TOS1] = TOS; pop key+value
    fn map_add(&mut self, i: usize) -> Result<(), PyError> {
        let mut value = self.pop();
        let mut key = self.pop();
        let mut dict = PyFrame::peek_at(self, i - 1);
        pyre_object::with_roots!(dict, key, value => {
            crate::opcode_ops::map_add_value(dict, key, value)
        })
    }

    // ── SetAdd ──
    // SET_ADD: set = STACK[-i]; set.add(TOS); pop value
    fn set_add(&mut self, i: usize) -> Result<(), PyError> {
        let value = self.pop();
        let set = PyFrame::peek_at(self, i - 1);
        crate::baseobjspace::set_add_via_call_method(set, value)
    }

    // ── none_value ──
    fn none_value(&mut self) -> Result<PyObjectRef, PyError> {
        Ok(pyre_object::w_none())
    }

    // ── unary_positive ──
    // PyPy: UNARY_POSITIVE → space.pos(w_value)
    fn unary_positive(&mut self, val: PyObjectRef) -> Result<PyObjectRef, PyError> {
        crate::opcode_ops::unary_positive_value(val)
    }

    // ── list_to_tuple ──
    // PyPy intrinsic: convert list to tuple (used in star unpacking).
    fn list_to_tuple(&mut self, val: PyObjectRef) -> Result<PyObjectRef, PyError> {
        crate::opcode_ops::list_to_tuple_value(val)
    }

    fn async_gen_wrap(&mut self, val: PyObjectRef) -> Result<PyObjectRef, PyError> {
        Ok(pyre_object::generator::w_async_gen_value_wrapper_new(val))
    }

    // ── print_expr ──
    // PRINT_EXPR → sys.displayhook(value). Routing through the live hook lets
    // a rebound displayhook (doctest, IDLE) and a redirected sys.stdout take
    // effect instead of writing straight to the native stream.
    fn print_expr(&mut self, val: PyObjectRef) -> Result<(), PyError> {
        if let Some(sys_mod) = crate::importing::get_interpreter_sys_module() {
            // The opcode popped the value, so it is a livevar of the native
            // frame across the attribute lookup, which runs `__getattr__`.
            let roots = pyre_object::gc_roots::push_roots();
            let val_slot = roots.base();
            let _ = roots.pin_root(val);
            match crate::baseobjspace::getattr_str(sys_mod, "displayhook") {
                Ok(hook) => {
                    let r = crate::call_function(hook, &[roots.get(val_slot)]);
                    if r.is_null() {
                        return Err(crate::call::take_call_error().unwrap_or_else(|| {
                            PyError::runtime_error("displayhook raised an exception")
                        }));
                    }
                    return Ok(());
                }
                Err(e) if e.kind == PyErrorKind::AttributeError => {
                    return Err(PyError::runtime_error("lost sys.displayhook"));
                }
                Err(e) => return Err(e),
            }
        }
        // No `sys` yet (early bootstrap) — native repr print.
        if !unsafe { pyre_object::is_none(val) } {
            let s = unsafe { crate::display::py_repr_wtf8(val)? };
            crate::host_seam::emit_stdout(crate::display::wtf8_format!(s, "\n").as_bytes());
        }
        Ok(())
    }

    // ── delete_name ──
    // pypy/interpreter/pyopcode.py DELETE_NAME — delete from w_locals; KeyError → NameError.
    fn delete_name(&mut self, name: &str, nameindex: usize) -> Result<(), PyError> {
        // `space.delitem(w_locals, w_name)`; at module scope `w_locals` is the
        // globals dict, so a module DELETE_NAME routes through the canonical
        // W_DictObject too.  KeyError → NameError.
        // `w_code_getname_w_or_new` realizes the `co_names_w` slot on its first
        // read, so the mapping crosses an allocation before the delete.
        let roots = pyre_object::gc_roots::push_roots();
        let frame_slot = roots.base();
        let _ = roots.pin_root(self as *mut PyFrame as PyObjectRef);
        let w_locals =
            unsafe { &mut *(roots.get(frame_slot) as *mut PyFrame) }.get_or_create_w_locals()?;
        let locals_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = roots.pin_root(w_locals);
        let w_code = unsafe { &*(roots.get(frame_slot) as *mut PyFrame) }.getcode_w();
        let key = unsafe { crate::pycode::w_code_getname_w_or_new(w_code, nameindex, name) };
        crate::baseobjspace::delitem(roots.get(locals_slot), key).map_err(|err| {
            if matches!(err.kind, PyErrorKind::KeyError) {
                PyError::oefmt_name_error_text(format!("name '{name}' is not defined"), name)
            } else {
                err
            }
        })?;
        Ok(())
    }

    // ── delete_global ──
    // pypy/interpreter/pyopcode.py DELETE_GLOBAL —
    //   `self.space.delitem(self.get_w_globals_storage(), w_varname)`.
    // CPython/PyPy dict deletion uses the dict's intrinsic strategy and does
    // not invoke a dict subclass's Python-level __delitem__.  Resolve pyre's
    // composed dict-subclass backing first, then use that same strategy path.
    fn delete_global(&mut self, name: &str) -> Result<(), PyError> {
        let w_globals = self.get_w_globals();
        let backing = unsafe { crate::type_methods::resolve_dict_backing(w_globals) };
        let found = !backing.is_null() && unsafe { pyre_object::w_dict_delitem_str(backing, name) };
        if !found {
            return Err(PyError::key_error(format!("'{name}'")));
        }
        Ok(())
    }

    // ── import_star ──
    // IMPORT_STAR — merge the module's public names into the locals
    // mapping (class body / exec-with-locals), not globals:
    //     w_locals = self.getdictscope()
    //     import_all_from(self.space, w_module, w_locals)
    //     self.setdictscope(w_locals)
    // `getdictscope` runs fast2locals so the mapping reflects the live
    // fast locals; `import_all_from_w` lands each `from module import *`
    // entry via `space.setitem(w_locals, name, value)` rather than the
    // `*mut DictStorage` fast path; `setdictscope` runs locals2fast to
    // write the merged mapping back into the frame's fast locals.
    fn import_star(&mut self) -> Result<(), PyError> {
        let module = self.pop();
        self.import_star_value(module)
    }

    // ── load_build_class ──
    // PyPy pyopcode.py LOAD_BUILD_CLASS reads
    // `self.get_builtin().getdictvalue('__build_class__')`.  Python 3.14
    // reports a NameError when the selected builtin mapping has no entry.
    fn load_build_class(&mut self) -> Result<(), PyError> {
        let anchor = FrameAnchor::new(self);
        let bc = self.load_build_class_value()?;
        Self::push_anchored(&anchor, bc)
    }

    fn load_build_class_value(&mut self) -> Result<PyObjectRef, PyError> {
        let w_builtin = self.get_builtin();
        let bc = if !w_builtin.is_null() && unsafe { pyre_object::is_module(w_builtin) } {
            let w_dict = unsafe { pyre_object::w_module_get_w_dict(w_builtin) };
            if w_dict.is_null() {
                None
            } else {
                crate::baseobjspace::finditem_str(w_dict, "__build_class__")?
            }
        } else {
            None
        };
        let Some(bc) = bc else {
            return Err(PyError::oefmt_name_error_text(
                "__build_class__ not found",
                "__build_class__",
            ));
        };
        Ok(bc)
    }

    // ── yield from / send ──
    fn get_yield_from_iter(&mut self) -> Result<(), PyError> {
        let mut iterable = self.pop();
        let anchor = FrameAnchor::new(self);
        // PyPy's coroutine-aware `YIELD_FROM`: exact generators already are
        // their iterator.  A native coroutine is also sent to directly, but
        // only when the current frame is itself a coroutine or was marked by
        // `types.coroutine` with CO_ITERABLE_COROUTINE.  Calling ordinary
        // `iter()` here loses both halves of that distinction because native
        // coroutine objects intentionally expose no public `__iter__`.
        // `space.iter` collects; pin the iterable (`pyopcode.py`
        // GET_YIELD_FROM_ITER / `gct_direct_call` / `pop_roots`). `code()`
        // is read on the coroutine arm before that collect.
        let iter = pyre_object::with_roots!(iterable => {
            if unsafe { pyre_object::generator::is_coroutine(iterable) } {
                let flags = self.code().flags;
                if !flags.intersects(
                    crate::CodeFlags::COROUTINE | crate::CodeFlags::ITERABLE_COROUTINE,
                ) {
                    Err(PyError::type_error(
                        "cannot 'yield from' a coroutine object in a non-coroutine generator",
                    ))
                } else {
                    Ok(iterable)
                }
            } else if unsafe { pyre_object::generator::is_generator(iterable) } {
                Ok(iterable)
            } else {
                crate::baseobjspace::iter(iterable)
            }
        })?;
        Self::push_anchored(&anchor, iter)
    }

    fn send_value(&mut self, target: usize) -> Result<(), PyError> {
        let value = self.pop();
        // Iterator sits under the index-or-NULL slot GET_ITER pushed.
        let iter = PyFrame::peek_at(self, 1);
        let anchor = FrameAnchor::new(self);
        match crate::baseobjspace::next_yield_from(unsafe { &mut *anchor.live() }, iter, value) {
            Ok(Some(v)) => {
                // `next_yield_from` dropped its roots on return; pin across
                // the stack write barrier.
                let _roots = pyre_object::gc_roots::push_roots();
                let v = pyre_object::gc_roots::pin_root(v);
                Self::push_anchored(&anchor, v)
            }
            Ok(None) => {
                // The stop value is already on the frame stack.
                unsafe { &mut *anchor.live() }.set_last_instr_from_next_instr(target);
                Ok(())
            }
            Err(e) => Err(e),
        }
    }

    fn end_send(&mut self) -> Result<(), PyError> {
        let result = self.pop();
        let _null = self.pop();
        let _iter = self.pop();
        self.push(result);
        Ok(())
    }

    fn get_awaitable(&mut self, context: u32) -> Result<(), PyError> {
        // pyopcode.py GET_AWAITABLE.
        let w_iterable = self.pop();
        let anchor = FrameAnchor::new(self);
        let _roots = pyre_object::gc_roots::push_roots();
        let iterable_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(w_iterable);
        let w_iter = crate::baseobjspace::get_awaitable_iter(
            pyre_object::gc_roots::shadow_stack_get(iterable_slot),
            context,
        )?;
        // pyopcode.py:1604 guards a coroutine that is already being awaited
        // (`w_iter.get_delegate() is not None`) with RuntimeError.  pyre's
        // generator object has no delegate / `w_yielded_from` field, so the
        // reentrant-await case is instead caught at SEND by the generator
        // `running` flag.
        Self::push_anchored(&anchor, w_iter)
    }

    fn get_aiter(&mut self) -> Result<(), PyError> {
        let mut obj = self.pop();
        let anchor = FrameAnchor::new(self);
        let method = unsafe {
            pyre_object::with_roots!(obj => crate::baseobjspace::lookup_special(obj, "__aiter__"))?
        }
        .ok_or_else(|| {
            crate::PyError::type_error(format!(
                "'async for' requires an object with __aiter__ method, got {}",
                crate::type_methods::arg_type_name(obj)
            ))
        })?;
        let mut iter = crate::call::call_function_impl_result(method, &[])?;
        if unsafe {
            pyre_object::with_roots!(iter =>
                crate::baseobjspace::lookup_special(iter, "__anext__")
            )?
        }
        .is_none()
        {
            return Err(crate::PyError::type_error(format!(
                "'async for' received an object from __aiter__ that does not implement __anext__: {}",
                crate::type_methods::arg_type_name(iter)
            )));
        }
        Self::push_anchored(&anchor, iter)
    }

    fn get_anext(&mut self) -> Result<(), PyError> {
        let mut iter = self.peek();
        let anchor = FrameAnchor::new(self);
        let method = unsafe {
            pyre_object::with_roots!(iter =>
                crate::baseobjspace::lookup_special(iter, "__anext__")
            )?
        }
        .ok_or_else(|| {
            crate::PyError::type_error(format!(
                "'async for' requires an iterator with __anext__ method, got {}",
                crate::type_methods::arg_type_name(iter)
            ))
        })?;
        let mut next = crate::call::call_function_impl_result(method, &[])?;
        let awaitable =
            pyre_object::with_roots!(next => crate::baseobjspace::get_awaitable_iter(next, 0))
                .map_err(|mut cause| {
                    // CPython 3.14 `_PyEval_GetANext` uses
                    // `_PyErr_FormatFromCause` for *every* failure produced while
                    // converting `__anext__`'s result to an awaitable.  In
                    // particular, an exception raised by `result.__await__()` is the
                    // explicit cause of this TypeError; only an exception raised by
                    // `__anext__` itself propagates unchanged above.
                    // Pin `next` across `to_exc_object` and read it back for
                    // `arg_type_name`, same restore as the `iter` pin above.
                    let cause_obj = pyre_object::with_roots!(next => cause.to_exc_object());
                    let _roots = pyre_object::gc_roots::push_roots();
                    let _ = pyre_object::gc_roots::pin_root(cause_obj);
                    let cause_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
                    let message = format!(
                        "'async for' received an invalid object from __anext__: {}",
                        crate::type_methods::arg_type_name(next)
                    );
                    let mut error = crate::PyError::type_error(message);
                    let error_obj = error.to_exc_object();
                    let cause_obj = pyre_object::gc_roots::shadow_stack_get(cause_slot);
                    unsafe {
                        pyre_object::interp_exceptions::w_exception_set_context(
                            error_obj, cause_obj,
                        );
                        pyre_object::interp_exceptions::w_exception_set_cause(error_obj, cause_obj);
                        pyre_object::interp_exceptions::w_exception_set_suppress_context(
                            error_obj, true,
                        );
                        crate::PyError::from_exc_object(error_obj)
                    }
                })?;
        Self::push_anchored(&anchor, awaitable)
    }

    fn end_async_for(&mut self) -> Result<(), PyError> {
        let exc = self.pop();
        let err = unsafe { crate::PyError::from_exc_object(exc) };
        if err.kind == crate::PyErrorKind::StopAsyncIteration {
            // The 3.14 exception table preserves the surrounding handler's
            // previous-exception entry below the asynchronous iterator; the
            // StopAsyncIteration edge itself pushes only `exc`.
            self.pop(); // asynchronous iterator
            Ok(())
        } else {
            Err(err)
        }
    }

    // ── load_method ──
    // PyPy: LOOKUP_METHOD — interpreter-only override.
    // For instances, pushes [attr, self] so CALL prepends self.
    // ── return_generator ──
    // CPython 3.12: RETURN_GENERATOR creates a generator from the current
    // frame and returns it to the caller. PyPy: generator.py GeneratorIterator.
    fn return_generator(&mut self) -> Result<(), PyError> {
        // `RETURN_GENERATOR` does not run for a frame created by
        // `into_generator_named`: that path executes the prefix itself
        // (`run_generator_prologue`) and leaves the frame on the following
        // `POP_TOP`.  The first resume therefore never dispatches this opcode.
        //
        // A walk that still starts at pc 0 — JIT codewriter / blackhole of
        // generator bytecode, or a theoretical `execute_frame` of generator
        // code that skipped the wrap — still hits it.  Keep the dummy `None`
        // push so the following `POP_TOP` has a value, matching the previous
        // no-op behaviour.
        self.push(pyre_object::w_none());
        Ok(())
    }

    // ── load_super_attr ──
    // CPython 3.12 LOAD_SUPER_ATTR: stack = [global_super, class, self]
    // → super(class, self).attr
    fn load_super_attr_with(
        &mut self,
        name_idx: usize,
        is_method: bool,
        is_two_arg: bool,
    ) -> Result<(), PyError> {
        let (self_is_cell, class_slot) =
            crate::builtins::bare_super_frame_layout_words(self.code());
        // Resolve while the three opcode operands still live in the frame's
        // value stack.  First realization may allocate; after publication the
        // interned `co_names_w` entry is immutable, as in PyPy's `getname_w`.
        // FrameAnchor before that intern: shadowstack.py pop_roots rewrites
        // `self` so the pops and `load_super_attr_value_w` see the live frame.
        let anchor = FrameAnchor::new(self);
        let w_name = unsafe {
            let live = &*anchor.live();
            crate::pycode::w_code_getname_w_or_new(
                live.getcode_w(),
                name_idx,
                &live.code().names.as_slice()[name_idx],
            )
        };
        let self_ = unsafe { &mut *anchor.live() };
        let self_obj = self_.pop();
        let cls = self_.pop();
        let global_super = self_.pop();

        let result = load_super_attr_value_w(
            global_super,
            self_obj,
            cls,
            anchor.live(),
            w_name,
            is_two_arg,
            self_is_cell,
            class_slot,
        )?;

        // CPython _PySuper_Lookup: determines whether the resolved attr
        // is an unbound method (needs self binding) or a staticmethod /
        // classmethod (no self binding / bind class).
        if is_method {
            // getattr now returns a bound method via descriptor protocol.
            // Unwrap for the (func, self) pattern that CALL expects.
            if unsafe { pyre_object::is_method(result) } {
                let func = unsafe { pyre_object::w_method_get_func(result) };
                let recv = unsafe { pyre_object::w_method_get_self(result) };
                Self::push_anchored(&anchor, func)?;
                Self::push_anchored(&anchor, recv)?;
            } else {
                // staticmethod or classmethod — no self binding
                Self::push_anchored(&anchor, result)?;
                Self::push_anchored(&anchor, PY_NULL)?;
            }
        } else {
            // is_method=false: getattr already returned a bound method.
            Self::push_anchored(&anchor, result)?;
        }
        Ok(())
    }

    // For non-instances (modules etc.), pushes [attr, NULL].
    // The default trait impl always pushes [attr, NULL], which is what
    // the JIT tracer uses — no runtime branch in the shared path.
    fn load_method(&mut self, name: &str) -> Result<(), PyError> {
        let obj = self.pop();
        // callmethod.py:60-78 fast method path: a plain method descriptor in
        // the class, nothing shadowing it in the instance, on a type that uses
        // the default __getattribute__.  Pushes [w_descr, w_obj] (the unbound
        // function + receiver) so CALL_METHOD binds self without allocating a
        // Method wrapper.  Shared with the JIT tracer (trace_opcode.rs) so the
        // concrete and symbolic frames produce the identical stack shape.
        // `__getattribute__` allocates and relocates a JIT-created frame, so
        // the receiver is published before either lookup. Both pushes go
        // through the forwarded frame (shadowstack.py pop_roots), matching
        // the slow path.
        let roots = pyre_object::gc_roots::push_roots();
        let obj_slot = roots.base();
        let _ = roots.pin_root(obj);
        let anchor = FrameAnchor::new(self);
        if let Some((_, _, w_descr)) =
            unsafe { crate::baseobjspace::load_method_fast_path(roots.get(obj_slot), name) }
        {
            let live = unsafe { &mut *anchor.live() };
            live.push(w_descr);
            live.push(roots.get(obj_slot));
            return Ok(());
        }
        let attr = crate::baseobjspace::getattr_str(roots.get(obj_slot), name)?;
        let attr_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(attr);
        // LOOKUP_METHOD pushes (attr, null_or_self): the resolved attribute
        // first, then the bound receiver computed by the shared, side-effect
        // free binding decision (NULL when no self should be prepended).
        let bound = compute_load_method_bound(
            roots.get(obj_slot),
            pyre_object::gc_roots::shadow_stack_get(attr_slot),
            name,
        );
        let live = unsafe { &mut *anchor.live() };
        live.push(pyre_object::gc_roots::shadow_stack_get(attr_slot));
        live.push(bound);
        Ok(())
    }

    fn load_method_cached(&mut self, name: &str, _nameindex: usize) -> Result<(), PyError> {
        OpcodeStepExecutor::load_method(self, name)
    }

    fn load_special(&mut self, name: &str) -> Result<(), PyError> {
        let mut obj = self.pop();
        // The descriptor `__get__` allocates and can relocate a JIT-created
        // frame; push onto the forwarded live frame.
        let anchor = FrameAnchor::new(self);
        let bound = pyre_object::with_roots!(obj => {
            crate::baseobjspace::load_special_resolve(obj, name)
        })?;
        let live = unsafe { &mut *anchor.live() };
        live.push(bound);
        live.push(PY_NULL);
        Ok(())
    }

    /// pyopcode.py `LOAD_ATTR` — the interpreter consults the mapdict
    /// attribute cache only off-trace; under the JIT it does the plain
    /// `space.getattr`, which the trace folds via the type's `version_tag`.
    fn load_attr_cached(&mut self, name: &str, nameindex: usize) -> Result<(), PyError> {
        // pyopcode.py `LOAD_ATTR`: `if not jit.we_are_jitted():`
        // `LOAD_ATTR_caching` else `getname_w` + `space.getattr` +
        // `pushvalue`. Positive form keeps the annotator off the bare-`!`
        // hazard. The cache path's helpers are `dont_look_inside`, so the
        // JIT never traces into them. Unique look-inside of `getattr_str`
        // with a rust `&str` from `code.names` identity-aliases
        // `prebuilt_wtf8_storage` onto a non-STR pointer; `getname_w`
        // hands the interned wrapped name whose `_utf8` is a real STR
        // (`w_str_get_wtf8`). The jitted arm keeps `self` as the GCREF
        // local (`pyframe.py execute_frame`); an erasable `with_roots!`
        // slot (`framework.py` `gct_direct_call`, `shadowstack.py`
        // `push_roots`/`pop_roots`) reloads the moved frame after getattr.
        if majit_metainterp::jit::we_are_jitted() {
            return OpcodeStepExecutor::load_attr(self, name);
        }
        // Graceful underflow (`shared_opcode.rs`'s `opcode_load_attr` →
        // `pop_value()?`): a corrupted concrete-execution stack during
        // trace recording (e.g. a residual call the inline executor
        // could not perform) aborts the trace instead of panicking the
        // hard-asserting `pop()`.
        let obj = self.pop_value()?;
        // Popped, so nothing but this local still reaches the receiver across
        // the cache lookup, which runs arbitrary Python on a cache miss.
        let roots = pyre_object::gc_roots::push_roots();
        let obj_slot = roots.base();
        let obj = roots.pin_root(obj);
        let pycode = self.getcode_w();
        let anchor = FrameAnchor::new(self);
        let w_value = unsafe {
            crate::objspace::std::mapdict::load_attr_caching(pycode, obj, nameindex, name)
        }
        .inspect_err(|error| {
            if finalize_failed_attr_receiver_now(roots.get(obj_slot)) {
                unsafe { &mut *anchor.live() }.defer_failed_attr_until_pop_except();
            }
        })?;
        Self::push_anchored(&anchor, w_value)
    }

    /// pyopcode.py `STORE_ATTR` — consults the mapdict attribute cache
    /// only off-trace; under the JIT it does the plain `space.setattr`, folded
    /// by the type's `version_tag`.
    fn store_attr_cached(&mut self, name: &str, nameindex: usize) -> Result<(), PyError> {
        // pyopcode.py:920 `if not jit.we_are_jitted():` — positive form.
        if majit_metainterp::jit::we_are_jitted() {
            return OpcodeStepExecutor::store_attr(self, name);
        }
        // pyopcode.py:918-919 — obj is the top of stack, value below it.
        // Graceful underflow like `opcode_store_attr` (`shared_opcode.rs`)
        // so a corrupted trace-recording stack aborts the trace instead of
        // panicking the hard-asserting `pop()`.
        let mut obj = self.pop_value()?;
        let mut value = self.pop_value()?;
        let w_code = self.getcode_w();
        // pyopcode.py STORE_ATTR: the pops are livevars across
        // STORE_ATTR_caching / space.setattr (shadowstack.py push_roots).
        pyre_object::with_roots!(obj, value => unsafe {
            crate::objspace::std::mapdict::store_attr_caching(
                w_code, obj, nameindex, name, value,
            )
        })
    }

    // ── call ──
    // PyPy: baseobjspace.py `call_valuestack` +
    // function.py `funccall_valuestack`.
    //
    // CPython 3.12+ CALL: stack is [callable, null_or_self, arg0..argN-1].
    // null_or_self is NULL for plain calls, `self` for method calls.
    fn call(&mut self, nargs: usize) -> Result<(), PyError> {
        // baseobjspace.py call_valuestack fast path: Function, including the
        // CALL_METHOD form.  callmethod.py counts a non-null `self` as
        // one extra argument while `dropvalues` remains the physical
        // `[callable, null_or_self, explicit args...]` width.  This is what
        // lets the translated interpreter expose an ordinary `_flat_pycall`
        // to the meta-tracer for `obj.method(...)`, just like PyPy.
        //
        // Guard: only enter when the value stack has at least nargs + 2
        // items above stack_base (callable + null_or_self + args).
        let stack_items = self.valuestackdepth.saturating_sub(self.stack_base());
        // `call_valuestack` diverts to `call_args_and_c_profile` only when the
        // frame is profiled AND the callable wraps a builtin code, so that the
        // `c_call` / `c_return` events a builtin owes are not skipped.  A
        // `Function` keeps `funccall_valuestack` under a profiler; its own
        // `call` / `return` events come from the `call_trace` / `return_trace`
        // bracket at the callee's activation, not from this dispatch.  The
        // test reads the raw callable, before the `_Method` unwrap below,
        // because upstream tests `w_func` at that same point.
        if stack_items >= nargs + 2 {
            // `stack_items >= nargs + 2` already proves both slots sit above
            // `stack_base`, so `peekvalue` is the same read as
            // `peekvalue_maybe_none` without the bounds re-check.
            //
            // `blackhole.py` `registers_r` are GC fields of the interpreter
            // object. A nursery `PyFrame` (inlined-callee `NewWithVtable`)
            // moves at a Trace-pool collect while CALL still holds `&mut
            // self`. Anchor first so every peek and the valuestack call
            // reread the forwarded frame (`FrameAnchor.live`).
            let anchor = FrameAnchor::new(self);
            let frame = unsafe { &mut *anchor.live() };
            let mut callable = frame.peekvalue(nargs + 1);
            // `call_valuestack` tests `w_func` before the `_Method` unwrap
            // below. The peek above is that same raw callable.
            let profiled_builtin =
                frame.get_is_being_profiled() && crate::function::is_builtin_code(callable);
            if !profiled_builtin {
                let mut null_or_self = frame.peekvalue(nargs);
                // baseobjspace.py: `_Method` is not a generic callable
                // here.  Reuse its null/self stack slot for `w_instance`, unwrap
                // `w_function`, and continue through the identical Function
                // valuestack path.  Module aliases such as `random.gauss =
                // _inst.gauss` depend on this just as direct `obj.method()` calls
                // do; allocating an Arguments Vec for every alias call diverges
                // from PyPy's meta-traced interpreter shape.
                let mut is_func = !callable.is_null() && unsafe { crate::is_function(callable) };
                if !is_func
                    && !callable.is_null()
                    && null_or_self.is_null()
                    && unsafe { pyre_object::is_method(callable) }
                {
                    let receiver = unsafe { pyre_object::w_method_get_self(callable) };
                    let function = unsafe { pyre_object::w_method_get_func(callable) };
                    if !receiver.is_null()
                        && !function.is_null()
                        && unsafe { crate::is_function(function) }
                    {
                        unsafe { &mut *anchor.live() }.settopvalue(receiver, nargs);
                        null_or_self = receiver;
                        callable = function;
                        is_func = true;
                    }
                }
                if is_func {
                    let methodcall = !null_or_self.is_null();
                    let call_nargs = nargs + usize::from(methodcall);
                    let result = crate::function::funccall_valuestack(
                        callable,
                        call_nargs,
                        unsafe { &mut *anchor.live() },
                        nargs + 2,
                        methodcall,
                    );
                    if result.is_null() {
                        return Err(crate::call::take_call_error()
                            .unwrap_or_else(|| crate::PyError::type_error("call failed")));
                    }
                    // baseobjspace.py `call_valuestack` self.pushvalue(w_result). The callee may
                    // have relocated this frame via a minor collection, so push
                    // onto the forwarded live frame, not the pre-call pointer.
                    unsafe { &mut *anchor.live() }.push_on_self(result);
                    return Ok(());
                }
            }
        }

        // Slow path: method call or non-Function callable.
        // Zero explicit args and no bound self: residual-call a word ABI
        // (`frame`, callable) so portal jitcode never records a `&[]`.
        if nargs == 0 {
            let null_or_self = self.pop();
            let callable = self.pop();
            let anchor = FrameAnchor::new(self);
            let result = if null_or_self.is_null() {
                let value = crate::call::call_zero_arg_in_frame(self as *mut PyFrame, callable);
                if value.is_null() {
                    return Err(crate::call::take_call_error()
                        .unwrap_or(PyError::type_error("call failed")));
                }
                value
            } else {
                let value = crate::call::call_one_arg_in_frame(
                    self as *mut PyFrame,
                    callable,
                    null_or_self,
                );
                if value.is_null() {
                    return Err(crate::call::take_call_error()
                        .unwrap_or(PyError::type_error("call failed")));
                }
                value
            };
            unsafe { &mut *anchor.live() }.push_on_self(result);
            return Ok(());
        }
        // One explicit arg and no bound self: residual-call a word ABI
        // (`frame`, callable, arg) instead of building a `&[T]` the
        // portal interpret would dereference as a symbolic pointer.
        if nargs == 1 {
            let arg = self.pop();
            let null_or_self = self.pop();
            let callable = self.pop();
            let anchor = FrameAnchor::new(self);
            let result = if null_or_self.is_null() {
                let value = crate::call::call_one_arg_in_frame(self as *mut PyFrame, callable, arg);
                if value.is_null() {
                    return Err(crate::call::take_call_error()
                        .unwrap_or(PyError::type_error("call failed")));
                }
                value
            } else {
                call_callable(self, callable, &[null_or_self, arg])?
            };
            unsafe { &mut *anchor.live() }.push_on_self(result);
            return Ok(());
        }
        // `pyframe.py popvalues` / `argument.py make_arguments` are
        // `@jit.unroll_safe`. The loop stays out of `call` so
        // `call_valuestack` itself has no backedge (`policy.py`
        // `look_inside_graph`).
        self.call_explicit_args(nargs)
    }

    // ── call_function_ex ──
    // pyopcode.py CALL_FUNCTION_EX:
    //     w_kwargs = self.popvalue() if has_kwarg else None
    //     w_args = self.popvalue()
    //     w_function = self.popvalue()
    //     args = self.argument_factory([], None, None,
    //                                  w_star=w_args,
    //                                  w_starstar=w_kwargs,
    //                                  w_function=w_function)
    //     w_result = self.space.call_args(w_function, args)
    //     self.pushvalue(w_result)
    //
    // argument.py Arguments.unpack_combined_starargs iterates w_star with
    // space.fixedview_unroll / space.listview_no_unpack, so arbitrary
    // iterables are accepted.
    fn call_function_ex(&mut self) -> Result<(), PyError> {
        let kwargs_or_null = self.pop();
        let args_obj = self.pop();
        let self_or_null = self.pop();
        let callable = self.pop();
        let anchor = FrameAnchor::new(self);
        let result =
            crate::call::call_function_ex(self, callable, self_or_null, args_obj, kwargs_or_null)?;
        // The callee may have relocated this frame via a minor collection;
        // push onto the forwarded live frame, not the pre-call pointer.
        unsafe { &mut *anchor.live() }.push_on_self(result);
        Ok(())
    }

    // ── call_kw ──
    // PyPy: CALL_FUNCTION_KW; CPython 3.13: CALL_KW
    // Stack: [callable, self_or_null, arg1, ..., argN, kwarg_names_tuple]
    /// CALL_KW — call with keyword arguments.
    ///
    /// Stack: [callable, null_or_self, arg0..argN-1, kwarg_names_tuple]
    /// The last `len(kwarg_names)` args are keyword args.
    ///
    /// Packs the names tuple + value tail into `Arguments` (`CALL_FUNCTION_KW`
    /// `argument_factory`) then `space.call_args`. Binding is
    /// `Arguments.parse_into_scope` / `_match_signature`.
    /// `pyopcode.py CALL_FUNCTION_KW` is `@jit.unroll_safe`.
    #[majit_macros::unroll_safe]
    fn call_kw(&mut self, nargs: usize) -> Result<(), PyError> {
        let kwarg_names = self.pop();
        let mut args = Vec::with_capacity(nargs);
        for _ in 0..nargs {
            args.push(self.pop());
        }
        args.reverse();
        let self_or_null = self.pop();
        let callable = self.pop();

        let anchor = FrameAnchor::new(self);
        let result = crate::call::call_kw(self, callable, self_or_null, &args, kwarg_names)?;
        // The callee may have relocated this frame via a minor collection;
        // push onto the forwarded live frame, not the pre-call pointer.
        unsafe { &mut *anchor.live() }.push_on_self(result);
        Ok(())
    }

    // ── load_locals ──
    // PyPy: LOAD_LOCALS; CPython: LOAD_LOCALS
    // Pushes the current namespace dict onto the stack.
    fn load_locals(&mut self) -> Result<(), PyError> {
        // pyopcode.py:793-794:
        //   self.pushvalue(self.getorcreatedebug().w_locals)
        // In particular this must preserve a metaclass's custom `__prepare__`
        // mapping.  Rebuilding a plain dict loses mapping-subclass semantics;
        // treating a dict subclass as a non-dict can also accidentally copy
        // globals into the class namespace and make LOAD_FROM_DICT_OR_DEREF
        // select a global over its closure cell.
        let anchor = FrameAnchor::new(self);
        let w_locals = self.get_or_create_w_locals()?;
        Self::push_anchored(&anchor, w_locals)
    }

    // ── unpack_ex ──
    // PyPy: UNPACK_SEQUENCE with star; CPython: UNPACK_EX
    // `a, *b, c = iterable`
    /// `pyopcode.py UNPACK_EX` is `@jit.unroll_safe`.
    #[majit_macros::unroll_safe]
    fn unpack_ex(&mut self, args: crate::bytecode::UnpackExArgs) -> Result<(), PyError> {
        let before = args.before as usize;
        let after = args.after as usize;
        let value = self.pop();
        // `unpack_ex_slots_tuple` returns the `before + 1 + after` slots in TOS
        // order (head items, starred list, tail items) inside an array-backed
        // `W_TupleObject`; push bottom-first so the first head item ends on top.
        let anchor = FrameAnchor::new(self);
        let slots = crate::runtime_ops::unpack_ex_slots_tuple(before, after, value)?;
        let mut i = before + 1 + after;
        while i > 0 {
            i -= 1;
            Self::push_anchored(&anchor, crate::runtime_ops::unpack_tuple_item(slots, i))?;
        }
        Ok(())
    }

    // ── delete_attr ──
    // PyPy: DELETE_ATTR → space.delattr(obj, name)
    fn delete_attr(&mut self, name: &str) -> Result<(), PyError> {
        let mut obj = self.pop();
        // pyopcode.py DELETE_ATTR: pop then space.delattr. Root the popped
        // receiver across that collecting call (shadowstack.py push_roots).
        pyre_object::with_roots!(obj => crate::baseobjspace::delattr_str(obj, name))?;
        Ok(())
    }

    fn delete_attr_cached(&mut self, name: &str, _nameindex: usize) -> Result<(), PyError> {
        OpcodeStepExecutor::delete_attr(self, name)
    }

    // ── set_update ──
    // PyPy: set.update(iterable); CPython: SET_UPDATE
    fn set_update(&mut self, i: usize) -> Result<(), PyError> {
        let mut iterable = self.pop();
        let mut set = PyFrame::peek_at(self, i - 1);
        pyre_object::with_roots!(set, iterable => crate::opcode_ops::set_update_value(set, iterable))
    }

    // ── BuildSlice ──
    // CPython 3.13: BUILD_SLICE creates a slice object from 2 or 3 stack items
    fn build_slice(&mut self, argc: crate::bytecode::BuildSliceArgCount) -> Result<(), PyError> {
        use crate::bytecode::BuildSliceArgCount;
        let mut step = match argc {
            BuildSliceArgCount::Three => self.pop(),
            BuildSliceArgCount::Two => pyre_object::w_none(),
        };
        let mut stop = self.pop();
        let mut start = self.pop();
        // `w_slice_new` is a collecting malloc. framework.py gct_direct_call /
        // shadowstack.py pop_roots rewrite `self` before the push
        // (`pyopcode.py BUILD_SLICE`). `pin_root` of the frame: this graph
        // is looked-inside, so `FrameAnchor.live()` would Skip it.
        let roots = pyre_object::gc_roots::push_roots();
        let frame_slot = roots.base();
        let _ = roots.pin_root(self as *mut PyFrame as PyObjectRef);
        let result = pyre_object::with_roots!(start, stop, step => {
            pyre_object::w_slice_new(start, stop, step)
        });
        unsafe { &mut *(roots.get(frame_slot) as *mut PyFrame) }.push(result);
        Ok(())
    }

    // ── BinarySlice (a[b:c]) ──
    // PyPy: BINARY_SUBSCR with slice; CPython 3.13: BINARY_SLICE
    fn binary_slice(&mut self) -> Result<(), PyError> {
        let stop = self.pop();
        let start = self.pop();
        let obj = self.pop();
        let anchor = FrameAnchor::new(self);
        let result = crate::runtime_ops::binary_slice_values(obj, start, stop)?;
        Self::push_anchored(&anchor, result)
    }

    // ── StoreSlice (a[b:c] = d) ──
    // Stack (bottom→top): value, container, start, stop.
    fn store_slice(&mut self) -> Result<(), PyError> {
        let stop = self.pop();
        let start = self.pop();
        let container = self.pop();
        let value = self.pop();
        crate::runtime_ops::store_slice_values(container, start, stop, value)
    }

    // ── BuildString (f-string concatenation) ──
    // `pyopcode.py BUILD_STRING`: `Utf8StringBuilder`, then
    // `space.newutf8(builder.build(), builder.getlength())`.
    /// `pyopcode.py BUILD_STRING` is `@jit.unroll_safe`.
    #[majit_macros::unroll_safe]
    fn build_string(&mut self, count: usize) -> Result<(), PyError> {
        // pyopcode.py BUILD_STRING: peekvalue, dropvalues, space.newutf8,
        // pushvalue. `peekvalue` is index-from-top; reversing walks source
        // order (first pushed = index 0), the order `build_string_from_refs`
        // reports. newutf8 collects; shadowstack.py pop_roots rewrites `self`.
        let mut parts = Vec::with_capacity(count);
        for i in (0..count).rev() {
            parts.push(self.peekvalue(i));
        }
        let anchor = FrameAnchor::new(self);
        let result = crate::runtime_ops::build_string_from_refs(&parts)?;
        {
            let frame = unsafe { &mut *anchor.live() };
            for _ in 0..count {
                let _ = frame.pop();
            }
        }
        Self::push_anchored(&anchor, result)
    }

    // ── ListExtend ──
    // pypy/interpreter/pyopcode.py LIST_EXTEND — pops the iterable and
    // calls `list.extend(iterable)` on `peekvalue(oparg - 1)`; on failure
    // surfaces "Value after * must be an iterable, not <T>" when the
    // operand isn't iterable, else re-raises the inner error.
    fn list_extend(&mut self, i: usize) -> Result<(), PyError> {
        let mut iterable = self.pop();
        let mut list = PyFrame::peek_at(self, i - 1);
        pyre_object::with_roots!(list, iterable => crate::opcode_ops::list_extend_value(list, iterable))
    }

    fn unsupported(
        &mut self,
        instruction: &Instruction,
    ) -> Result<StepResult<PyObjectRef>, PyError> {
        Err(PyError::type_error(format!(
            "unimplemented instruction: {instruction:?}"
        )))
    }
}

// ── JitState ↔ PyFrame conversion ────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::*;

    // Language-level behaviour belongs in `pyre/extra_tests/snippets`, which
    // runs every script under CPython as well as both backends. What is left
    // here either reaches a Rust entry point no Python program can call, or
    // pins a value pyre and CPython 3.14 disagree about — a snippet asserting
    // the latter would have to fail on one of its own runners. Each test says
    // which of the two it is.

    fn run_exec_frame(source: &str) -> (PyResult, crate::pyframe::FrameBox) {
        // Module globals are now a celldict whose str keys hash through the
        // `hash_w` trampoline (production installs it before the first frame
        // via `init_jit_hooks`); mirror that here so frame construction can
        // seed the builtins.
        crate::test_hooks::install_hash_hook();
        let code = compile_exec(source).expect("compile failed");
        let mut frame = PyFrame::new(code).expect("frame allocation");
        let result = frame.execute_frame(None);
        (result, frame)
    }

    /// `pyopcode.py getconstant_w`: two LOAD_CONST of the same index return
    /// the identical `co_consts_w` object (`is`). Nested code, tuple, and
    /// str constants share that slot identity.
    #[test]
    fn constant_at_returns_same_identity_for_nested_code_tuple_and_str() {
        crate::test_hooks::install_hash_hook();
        let source = concat!(
            "S = 'hello-identity'\n",
            "T = ('tuple-item',)\n",
            "def inner():\n",
            "    return 1\n",
        );
        let code = compile_exec(source).expect("compile failed");
        let str_idx = code
            .constants
            .iter()
            .position(|constant| match constant {
                crate::bytecode::ConstantData::Str { value } => value.as_ref() == "hello-identity",
                _ => false,
            })
            .expect("str constant");
        let tuple_idx = code
            .constants
            .iter()
            .position(|constant| matches!(constant, crate::bytecode::ConstantData::Tuple { .. }))
            .expect("tuple constant");
        let code_idx = code
            .constants
            .iter()
            .position(|constant| matches!(constant, crate::bytecode::ConstantData::Code { .. }))
            .expect("nested code constant");
        let mut frame = PyFrame::new(code).expect("frame allocation");
        let enclosing = frame.code().clone();
        for idx in [str_idx, tuple_idx, code_idx] {
            let index = crate::bytecode::oparg::ConstIdx::from_u32(idx as u32);
            let first = frame
                .constant_at(index, &enclosing)
                .expect("first LOAD_CONST");
            let second = frame
                .constant_at(index, &enclosing)
                .expect("second LOAD_CONST");
            assert!(
                std::ptr::eq(first, second),
                "LOAD_CONST {idx} must return the same object (`is`)"
            );
            assert!(
                !first.is_null(),
                "LOAD_CONST {idx} must read a filled co_consts_w slot"
            );
        }
    }

    // Compiled code can record `ExecutionContext.enter` before handing the
    // same frame to a portal helper.  Installing the TLS current-frame root in
    // that helper must neither relink the frame nor unlink the surrounding
    // activation when the guard is dropped.
    #[test]
    fn test_install_current_frame_does_not_own_an_already_entered_chain() {
        let _ = run_exec_frame("pass");
        let code = compile_exec("pass").expect("compile failed");
        let mut frame = PyFrame::new(code).expect("frame allocation");
        let frame_ptr = frame.as_mut_ptr();
        // The frame no longer carries its context, so resolve the thread's.
        // Read it AFTER building the frame: `PyFrame::new` re-stamps
        // `LAST_EXEC_CTX`, and this has to be the same context
        // `install_current_frame` will resolve.
        let ec = crate::call::getexecutioncontext() as *mut PyExecutionContext;
        assert!(!ec.is_null(), "the runtime must own an execution context");
        let outer_top = unsafe { (*ec).topframeref() };

        unsafe { (*ec).enter(frame_ptr) };
        let linked_backref = unsafe { (*frame_ptr).f_backref };
        assert_eq!(linked_backref, outer_top);

        {
            let _guard = install_current_frame(unsafe { &mut *frame_ptr });
            assert_eq!(unsafe { (*frame_ptr).f_backref }, linked_backref);
        }
        assert_eq!(
            unsafe { (*ec).topframeref() },
            frame_ptr,
            "the outer enter/leave scope, not the TLS guard, owns the unlink",
        );
        unsafe { (*ec).set_topframeref(outer_top) };
    }

    // A frame value slot may hold a `JitVirtualRef`, whose leading magic word
    // would be read as a type pointer by the PyObject-shaped raw walks. Keep
    // the virtual-ref branch returning after it visits the `forced` field.
    #[test]
    fn test_frame_value_slot_holding_a_virtual_ref_skips_the_pyobject_walks() {
        use majit_metainterp::virtualref::{JIT_VIRTUAL_REF_VTABLE, JitVirtualRef, ObjectHeader};

        let mut vref = JitVirtualRef {
            super_: ObjectHeader {
                typeptr: JIT_VIRTUAL_REF_VTABLE,
            },
            virtual_token: std::ptr::null_mut(),
            forced: 0x1000usize as pyre_object::GCREF,
        };
        let mut slot = majit_ir::GcRef(&mut vref as *mut JitVirtualRef as usize);
        let slot_address = &mut slot as *mut majit_ir::GcRef as usize;
        let forced_address = std::ptr::addr_of_mut!(vref.forced) as usize;
        let mut visited = Vec::new();

        unsafe {
            walk_frame_value_slot(&mut slot, &mut |root| {
                visited.push(root as *mut majit_ir::GcRef as usize);
            });
        }

        assert_eq!(visited, vec![slot_address, forced_address]);
    }

    // `CURRENT_FRAME` is the extra-area loop head and never goes through
    // `raw_chain_next_frame`. A vref there must not be field-walked at
    // `PyFrame` offsets (`f_backref` is past the 24-byte object).
    #[test]
    fn test_current_frame_virtual_ref_is_not_field_walked_as_pyframe() {
        use majit_metainterp::virtualref::{JIT_VIRTUAL_REF_VTABLE, JitVirtualRef, ObjectHeader};

        let _ = run_exec_frame("pass");
        let previous = current_frame();
        struct Restore(*mut PyFrame);
        impl Drop for Restore {
            fn drop(&mut self) {
                CURRENT_FRAME.with(|c| c.set(self.0));
            }
        }
        let _restore = Restore(previous);

        let mut storage = vec![0usize; crate::pyframe::PYFRAME_W_BUILTIN_OFFSET / 8 + 2];
        let vref_ptr = storage.as_mut_ptr() as *mut JitVirtualRef;
        unsafe {
            std::ptr::write(
                vref_ptr,
                JitVirtualRef {
                    super_: ObjectHeader {
                        typeptr: JIT_VIRTUAL_REF_VTABLE,
                    },
                    virtual_token: std::ptr::null_mut(),
                    forced: 0x1000usize as pyre_object::GCREF,
                },
            );
        }
        let f_back_slot = unsafe {
            (storage.as_mut_ptr() as *mut u8).add(crate::pyframe::PYFRAME_F_BACKREF_OFFSET) as usize
        };
        let forced_slot = unsafe { std::ptr::addr_of_mut!((*vref_ptr).forced) as usize };

        CURRENT_FRAME.with(|c| c.set(vref_ptr as *mut PyFrame));
        let mut visited = Vec::new();
        unsafe {
            walk_pyframe_roots_area(capture_pyframe_root_area(), &mut |root| {
                visited.push(root as *mut majit_ir::GcRef as usize);
            });
        }

        assert!(
            visited.contains(&forced_slot),
            "the vref forced slot must still be forwarded"
        );
        assert!(
            !visited.contains(&f_back_slot),
            "f_backref at PyFrame offset must not be read off a 24-byte vref"
        );
    }

    // `exception_is_valid_obj_as_class_w` is a Rust predicate the raise path
    // consults; no Python expression evaluates it on its own.
    #[test]
    fn test_exception_is_valid_obj_as_class_w_matches_baseexception_subclass_rule() {
        let (_result, frame) = run_exec_frame("good = ValueError\nbad = int");
        let w_globals = frame.get_w_globals();
        let good =
            unsafe { pyre_object::w_dict_getitem_str(w_globals, "good") }.expect("missing good");
        let bad =
            unsafe { pyre_object::w_dict_getitem_str(w_globals, "bad") }.expect("missing bad");

        unsafe {
            assert!(crate::baseobjspace::exception_is_valid_obj_as_class_w(good));
            assert!(!crate::baseobjspace::exception_is_valid_obj_as_class_w(bad));
        }
    }

    // `load_method_fast_path` and `compute_load_method_bound` split one
    // LOAD_METHOD between them — the first picks the attribute, the second the
    // `null_or_self` pushed beside it — and no Python expression reaches
    // either alone.  They ask the same question about the receiver's
    // `__getattribute__`, so they have to answer it the same way: the fast
    // path pushes the UNBOUND function, and a `PY_NULL` companion calls it
    // with `self` missing.
    //
    // The state pinned here is the one a hot trace sees.  `mutated()` clears
    // `uses_object_getattribute` on every type-dict write, and the only writer
    // (`getattribute_if_not_from_object`) is skipped while jitted, so a type
    // reached only from compiled code keeps the flag `false` however ordinary
    // its `__getattribute__` is.
    #[test]
    fn test_load_method_bound_agrees_with_the_fast_path_on_an_unmemoized_type() {
        let (_result, frame) =
            run_exec_frame("class C:\n    def m(self):\n        return 1\nobj = C()");
        let w_globals = frame.get_w_globals();
        let obj =
            unsafe { pyre_object::w_dict_getitem_str(w_globals, "obj") }.expect("missing obj");

        unsafe {
            let w_type = crate::objspace::std::mapdict::instance_getclass(obj);
            // Read the descriptor before clearing the flag: `lookup_in_type`
            // is a plain MRO walk, while anything going through
            // `has_object_getattribute` would memoize the default back and
            // hide exactly what this pins.
            let w_descr = crate::baseobjspace::lookup_in_type(w_type, "m").expect("C.m");
            pyre_object::typeobject::w_type_set_uses_object_getattribute(w_type, false);

            assert!(
                std::ptr::eq(compute_load_method_bound(obj, w_descr, "m"), obj),
                "an unmemoized default `__getattribute__` must still bind self",
            );

            // The companion admits the same receiver, and pushes `w_descr`
            // unbound — which is what makes the NULL above a dropped `self`
            // rather than a missed optimisation.  Last, because it memoizes.
            let (_, _, fast_descr) =
                crate::baseobjspace::load_method_fast_path(obj, "m").expect("fast path admits C.m");
            assert!(std::ptr::eq(fast_descr, w_descr));
        }
    }

    // A lazy `PyError` is a Rust-side value; Python only ever sees the
    // instance `to_exc_object()` already materialised.
    #[test]
    fn test_to_exc_object_memoizes_lazy_exception() {
        // Bring up the managed heap / builtin exception types by running a
        // real frame first; `to_exc_object()` allocates the instance.
        let _ = run_exec_frame("pass");
        // A raw-message NameError is lazy: `exc_object` stays null until the
        // first `to_exc_object()` materialises it. The write-once memo
        // (`get_w_value`, error.py) must then return that same instance on
        // every later call instead of allocating a fresh one.
        let mut err = PyError::oefmt_name_error_text("name 'x' is not defined", "x");
        assert!(err.exc_object.is_null(), "raw-message error starts lazy");
        let first = err.to_exc_object();
        assert!(!first.is_null());
        assert_eq!(err.exc_object, first, "materialised instance is memoised");
        let second = err.to_exc_object();
        assert_eq!(first, second, "second call returns the memoised instance");
    }

    // The corrupted chain is written with `replace_op` after compilation; no
    // Python source the compiler accepts produces this bytecode.
    #[test]
    fn test_eval_loop_raises_on_malformed_extended_arg_chain() {
        let code = compile_exec("x = 1").expect("compile failed");
        // The malformed-chain guard is `instruction_discriminant < 44`.
        // GET_ITER is opcode 70 and takes an arg, so ExtendedArg+GetIter
        // is a valid decode. END_FOR is opcode 9 and still trips the guard.
        unsafe {
            code.instructions.replace_op(0, Instruction::ExtendedArg);
            code.instructions.replace_op(1, Instruction::EndFor);
        }
        let mut frame = PyFrame::new(code).expect("frame allocation");
        let err = frame
            .execute_frame(None)
            .expect_err("expected bytecode corruption");
        assert_eq!(err.kind, PyErrorKind::BytecodeCorruption);
        assert_eq!(err.message_text(), "bytecode corruption");
    }

    // `check_exc_match_against` is called here directly: the residual
    // `compare_value_from_tag` reaches it on a path an `except` clause cannot select.
    #[test]
    fn test_check_exc_match_against_matches_by_actual_type() {
        // pyopcode.py `return space.exception_match(space.type(w_1), w_2)`:
        // the left operand is matched by its *actual* type, never treated as
        // an unconditional success.  Guards the three shapes the residual
        // `compare_value_from_tag` (call_jit.rs) and the BC `check_exc_match` share:
        //   * a matching exception instance   -> true
        //   * a non-matching exception class  -> false (an `except` clause
        //     past the first must not spuriously match)
        //   * a non-exception value           -> false (matched by `type(v)`,
        //     whose MRO holds no exception class)
        let (_result, frame) = run_exec_frame(
            "exc = ValueError(\"boom\")\nplain = 5\nvalue_error = ValueError\ntype_error = TypeError",
        );
        let w_globals = frame.get_w_globals();
        let exc =
            unsafe { pyre_object::w_dict_getitem_str(w_globals, "exc") }.expect("missing exc");
        let plain =
            unsafe { pyre_object::w_dict_getitem_str(w_globals, "plain") }.expect("missing plain");
        let value_error = unsafe { pyre_object::w_dict_getitem_str(w_globals, "value_error") }
            .expect("missing value_error");
        let type_error = unsafe { pyre_object::w_dict_getitem_str(w_globals, "type_error") }
            .expect("missing type_error");

        assert!(check_exc_match_against(exc, value_error));
        assert!(!check_exc_match_against(exc, type_error));
        assert!(!check_exc_match_against(plain, value_error));
    }

    #[test]
    fn test_pyerror_matches_stop_iteration_uses_exception_mro() {
        let (result, frame) =
            run_exec_frame("class VS(ValueError, StopIteration):\n    pass\nexc = VS('done')");
        result.expect("exception subclass setup failed");
        let exc = unsafe { pyre_object::w_dict_getitem_str(frame.get_w_globals(), "exc") }
            .expect("missing exc");
        let err = unsafe { PyError::from_exc_object(exc) };

        // `find_best_base` gives VS StopIteration's instance layout even though
        // ValueError supplies `__new__`, so the instance carries that tag.
        assert_eq!(err.kind, PyErrorKind::StopIteration);
        // The object walk answers from the MRO, independently of the tag.
        assert!(crate::error::exception_object_matches_stop_iteration(exc));
        assert!(err.matches_stop_iteration());
        assert!(PyError::stop_iteration().matches_stop_iteration());
        assert!(!PyError::value_error("not exhausted").matches_stop_iteration());
    }

    // pyre materialises the rich-compare and `__iter__` rows in
    // `UnionType.__dict__`; CPython 3.14 leaves them to the slot table, so
    // `required <= UT.__dict__.keys()` is false there. Divergent by design,
    // hence not a snippet.
    #[test]
    fn test_union_type_exposes_cpython_314_richcompare_surface() {
        let source = r#"
UT = type(int | str)
required = {
    '__getattribute__', '__ne__', '__lt__', '__le__', '__gt__', '__ge__',
    '__name__', '__qualname__', '__origin__', '__iter__', '__doc__',
}
assert required <= UT.__dict__.keys()
u = int | str
assert UT.__getattribute__(u, '__args__') == (int, str)
assert u.__name__ == 'Union'
assert u.__qualname__ == 'Union'
assert u.__origin__ is UT
assert u.__module__ == 'typing'
assert UT.__dict__['__iter__'] is None
try:
    iter(u)
except TypeError:
    pass
else:
    raise AssertionError('UnionType must disable __getitem__ iteration fallback')
assert UT.__ne__(u, int | str) is False
assert UT.__ne__(u, int | bytes) is True
assert UT.__ne__(u, int) is NotImplemented
assert UT.__lt__(u, int | bytes) is NotImplemented
assert UT.__le__(u, int | bytes) is NotImplemented
assert UT.__gt__(u, int | bytes) is NotImplemented
assert UT.__ge__(u, int | bytes) is NotImplemented
"#;
        let (result, _frame) = run_exec_frame(source);
        result.expect("UnionType explicit rich-compare surface failed");
    }

    // pyre spells the type in this AttributeError with its module prefix
    // (`__main__.make_type.<locals>.X`); CPython 3.14 prints the bare
    // qualname. Divergent by design, hence not a snippet.
    #[test]
    fn test_empty_member_slot_error_uses_fully_qualified_type_name() {
        let source = "\
def make_type():
    class X:
        __slots__ = 'a'
    return X
X = make_type()
try:
    X().a
except AttributeError as exc:
    result = str(exc)";
        let (res, frame) = run_exec_frame(source);
        res.expect("member slot AttributeError regression");
        unsafe {
            let value = w_dict_getitem_str(frame.get_w_globals(), "result").unwrap();
            assert_eq!(
                w_str_get_wtf8(value).as_str(),
                Ok("'__main__.make_type.<locals>.X' object has no attribute 'a'")
            );
        }
    }

    #[test]
    // `sort_seen` pins what `list.__sizeof__()` reports while `sort` holds the
    // receiver: pyre answers 56, CPython 3.14 answers 32 because it detaches
    // `ob_item` for the duration. Every other clause here matches CPython, but
    // that one keeps the whole fixture off the snippet runner.
    fn test_list_cpython_allocation_and_sizeof() {
        let source = "\
def allocation(value):
    return (value.__sizeof__() - type(value).__basicsize__) // 8

value = []
append_allocations = []
for item in range(20):
    value.append(item)
    append_allocations.append(allocation(value))

sources = (
    list([1, 2, 3, 4, 5]),
    list((1, 2, 3, 4, 5)),
    list(range(5)),
    list(item for item in range(5)),
    list(dict.fromkeys(range(5))),
    list(set(range(5))),
    list(dict.fromkeys(range(5)).keys()),
    list(dict.fromkeys(range(5)).values()),
    list(dict.fromkeys(range(5)).items()),
)

class HintTwenty:
    def __iter__(self):
        return iter(range(3))
    def __len__(self):
        return 20

sorted_value = [3, 2, 1]
sort_seen = []
def sort_key(item):
    sort_seen.append((len(sorted_value), sorted_value.__sizeof__()))
    return item
sorted_value.sort(key=sort_key)

noop_sorted = [3, 2, 1]
def noop_key(item):
    noop_sorted.clear()
    del noop_sorted[:]
    noop_sorted[:] = []
    return item
noop_sorted.sort(key=noop_key)

mucked_sorted = [3, 2, 1]
def mucked_key(item):
    if item == 3:
        mucked_sorted.append(9)
        mucked_sorted.pop()
    return item
try:
    mucked_sorted.sort(key=mucked_key)
except ValueError as exc:
    mucked_detected = str(exc) == 'list modified during sort'
else:
    mucked_detected = False

class Sub(list):
    pass
sub = Sub(range(3))

class HugeHint:
    def __iter__(self):
        return self
    def __next__(self):
        raise StopIteration
    def __length_hint__(self):
        return (1 << 63) - 1

nonempty = [1]
try:
    nonempty.extend(HugeHint())
except MemoryError:
    ignored_overflowing_hint = False
else:
    ignored_overflowing_hint = nonempty == [1]
try:
    list(HugeHint())
except MemoryError:
    empty_huge_hint_fails = True
else:
    empty_huge_hint_fails = False

result = (
    append_allocations == [4, 4, 4, 4, 8, 8, 8, 8,
                           16, 16, 16, 16, 16, 16, 16, 16,
                           24, 24, 24, 24]
    and [allocation(item) for item in sources] == [6, 6, 6, 8, 8, 8, 8, 8, 8]
    and allocation(list(HintTwenty())) == 20
    and sort_seen == [(0, 56), (0, 56), (0, 56)]
    and sorted_value == [1, 2, 3]
    and allocation(sorted_value) == 4
    and noop_sorted == [1, 2, 3]
    and mucked_sorted == [1, 2, 3]
    and mucked_detected
    and ignored_overflowing_hint
    and empty_huge_hint_fails
    and sub.__sizeof__() == Sub.__basicsize__ + 4 * 8
)
";
        let (res, frame) = run_exec_frame(source);
        res.expect("CPython list allocation metadata failed");
        unsafe {
            let result = w_dict_getitem_str(frame.get_w_globals(), "result").unwrap();
            assert!(crate::baseobjspace::is_true(result).unwrap());
        }
    }

    #[test]
    fn test_list_sort_mucked_clear_and_sizeof() {
        let source = "\
def sort_with(callback):
    L = [3, 2, 1]
    def key(item):
        if item == 3:
            callback(L)
        return item
    try:
        L.sort(key=key)
    except ValueError as exc:
        return ('mucked', str(exc) == 'list modified during sort' and L == [1, 2, 3])
    return ('ok', L == [1, 2, 3])

def append_pop(L):
    L.append(9)
    L.pop()

def append_del(L):
    L.append(9)
    del L[:]

def append_clear(L):
    L.append(9)
    L.clear()

def append_assign_empty(L):
    L.append(9)
    L[:] = []

def bare_clear(L):
    L.clear()

grown = []
for i in range(19):
    grown.append(i)
sizeof_before = grown.__sizeof__()
grown.sort(key=lambda item: item)
sizeof_after = grown.__sizeof__()

cleared = [1, 2, 3]
cleared.clear()
cleared.append('x')
empty = []
empty.clear()

result = (
    sort_with(append_pop) == ('mucked', True)
    and sort_with(append_del) == ('mucked', True)
    and sort_with(append_clear) == ('mucked', True)
    and sort_with(append_assign_empty) == ('mucked', True)
    and sort_with(bare_clear) == ('ok', True)
    and sizeof_before == sizeof_after
    and cleared == ['x']
    and empty == []
    and len(empty) == 0
)
";
        let (res, frame) = run_exec_frame(source);
        res.expect("list sort mucked/clear/sizeof failed");
        unsafe {
            let result = w_dict_getitem_str(frame.get_w_globals(), "result").unwrap();
            assert!(crate::baseobjspace::is_true(result).unwrap());
        }
    }

    /// `walk_raw_function_roots` is the only tracing path a Box-immortal
    /// function has, so every slot `FUNCTION_GC_PTR_OFFSETS` declares must be
    /// forwarded by that walk unless it is deliberately exempt. The two lists
    /// drifted apart once: `w_name` was declared and not walked, so the string
    /// `f.__name__ = ...` installs had no root at all on an immortal function,
    /// while a managed one traced it through `FUNCTION_GC_TYPE_ID`. This runs
    /// the real walker and records the offsets it visits, so a field cannot be
    /// half-wired again.
    #[test]
    fn walk_raw_function_roots_covers_every_declared_gc_offset() {
        // A zeroed `Function` carries a real `ob_type` and nothing else:
        // `is_function_carrier` gates the walk on pointer identity with
        // `FUNCTION_TYPE`.
        let mut func: crate::function::Function =
            unsafe { std::mem::MaybeUninit::zeroed().assume_init() };
        func.ob.ob_type = &crate::function::FUNCTION_TYPE as *const _;
        let base = &mut func as *mut crate::function::Function as usize;
        // Every declared slot but `code` is then stamped non-null, because
        // `visit_slot` skips an unset reference and a zeroed carrier would
        // report no coverage at all. The walk hands each of those slots to the
        // visitor as a pointer and dereferences none of them, so the carrier's
        // own address serves; `code` stays null because `walk_raw_code_roots`
        // does follow it.
        let code_offset = std::mem::offset_of!(crate::function::Function, code);
        for &offset in crate::function::FUNCTION_GC_PTR_OFFSETS.iter() {
            if offset != code_offset {
                unsafe { *((base + offset) as *mut usize) = base };
            }
        }

        let mut seen: Vec<usize> = Vec::new();
        {
            let mut record = |slot: &mut majit_ir::GcRef| {
                seen.push(slot as *mut majit_ir::GcRef as usize - base);
            };
            unsafe {
                walk_raw_function_roots(
                    &mut func as *mut crate::function::Function as PyObjectRef,
                    &mut record,
                );
            }
        }
        seen.sort_unstable();
        seen.dedup();

        // The same carrier retagged as a slot wrapper must still be walked:
        // `SLOT_WRAPPER_TYPE` shares `FUNCTION_TYPE`'s registered offsets, and
        // these carriers are immortal, so a refusal here is a population the
        // collector believes is traced and nothing traces.
        func.ob.ob_type = &crate::function::SLOT_WRAPPER_TYPE as *const _;
        let mut seen_wrapper: Vec<usize> = Vec::new();
        {
            let mut record = |slot: &mut majit_ir::GcRef| {
                seen_wrapper.push(slot as *mut majit_ir::GcRef as usize - base);
            };
            unsafe {
                walk_raw_function_roots(
                    &mut func as *mut crate::function::Function as PyObjectRef,
                    &mut record,
                );
            }
        }
        seen_wrapper.sort_unstable();
        seen_wrapper.dedup();
        assert_eq!(
            seen_wrapper, seen,
            "slot-wrapper carrier must be walked too"
        );

        // `name` is the one declared offset this walk skips: it is an rstr
        // `STR` leaf (`function.py self.name`). An immortal function's name
        // is `init_gc_object_immortal`; a managed function's is reached
        // through the type id's offsets. Neither needs this extra-root walk.
        let exempt = std::mem::offset_of!(crate::function::Function, name);
        let mut expected: Vec<usize> = crate::function::FUNCTION_GC_PTR_OFFSETS
            .iter()
            .copied()
            .filter(|off| *off != exempt)
            .collect();
        expected.sort_unstable();
        assert_eq!(seen, expected);
    }

    // `convert_value` is the CONVERT_VALUE helper an f-string reaches.
    // `DescrOperation.str` / `descr__str__` return the app-level dunder's
    // str object, so this pins that object rather than a WTF-8 copy of
    // its text. `Ascii` still encodes.
    #[test]
    fn test_convert_value_returns_the_instance_dunder_object() {
        let (result, frame) = run_exec_frame(
            "sentinel = 'SENTINEL'\n\
             class A:\n\
             \tdef __str__(self):\n\
             \t\treturn sentinel\n\
             \tdef __repr__(self):\n\
             \t\treturn sentinel\n\
             class B:\n\
             \tdef __repr__(self):\n\
             \t\treturn sentinel\n\
             class Bad:\n\
             \tdef __str__(self):\n\
             \t\treturn 1\n\
             \tdef __repr__(self):\n\
             \t\treturn sentinel\n\
             a = A()\n\
             b = B()\n\
             bad = Bad()\n",
        );
        assert!(result.is_ok(), "{result:?}");
        let w_globals = frame.get_w_globals();
        let get = |name| unsafe { pyre_object::w_dict_getitem_str(w_globals, name) }.expect(name);
        let sentinel = get("sentinel");
        let a = get("a");
        let b = get("b");
        let bad = get("bad");
        let same = |obj: pyre_object::PyObjectRef, conv: i64| {
            let got = crate::runtime_ops::convert_value(obj, conv).expect("convert_value");
            assert!(
                std::ptr::eq(got, sentinel),
                "convert_value conv={conv} returned a copy"
            );
        };
        same(a, 0);
        same(a, 1);
        same(a, 3);
        same(b, 0);
        same(b, 1);
        let exact = crate::runtime_ops::convert_value(sentinel, 0).expect("exact str");
        assert!(std::ptr::eq(exact, sentinel));
        // `ascii_from_object` encodes `__repr__`'s text. An all-ASCII repr
        // keeps that text and allocates a fresh str.
        let ascii = crate::runtime_ops::convert_value(a, 2).expect("ascii");
        assert!(!std::ptr::eq(ascii, sentinel));
        assert_eq!(
            unsafe { pyre_object::w_str_get_wtf8(ascii) }.as_str(),
            Ok("SENTINEL")
        );
        let err = crate::runtime_ops::convert_value(bad, 0).expect_err("non-str __str__");
        assert_eq!(err.kind, PyErrorKind::TypeError);
        assert!(
            err.message_text().contains("must return a str"),
            "{}",
            err.message_text()
        );
    }

    static DECL_SHIPPED_WALK: std::sync::atomic::AtomicBool =
        std::sync::atomic::AtomicBool::new(false);
    thread_local! {
        static DECL_OWNED: std::cell::RefCell<Vec<usize>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }

    fn declaration_shipped_minor_walk(visitor: &mut dyn FnMut(&mut majit_ir::GcRef)) {
        if !DECL_SHIPPED_WALK.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        walk_global_prebuilt_roots(visitor);
    }

    fn unpublished_rawdict_minor_walk(visitor: &mut dyn FnMut(&mut majit_ir::GcRef)) {
        if !DECL_SHIPPED_WALK.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        pyre_object::gc_roots::walk_shadow_stack(|slot| {
            visitor(unsafe { &mut *(slot as *mut PyObjectRef as *mut majit_ir::GcRef) });
            let value = *slot;
            unsafe {
                walk_raw_immortal_roots(value, visitor);
            }
        });
        walk_global_prebuilt_roots(visitor);
    }

    fn declaration_test_owns(addr: usize) -> bool {
        DECL_OWNED.with(|slots| slots.borrow().contains(&addr))
    }

    struct DeclarationTestRestore {
        prev_dirty: bool,
        roots_len: usize,
    }

    impl Drop for DeclarationTestRestore {
        fn drop(&mut self) {
            DECL_SHIPPED_WALK.store(false, std::sync::atomic::Ordering::Release);
            pyre_object::gc_hook::clear_gc_owns_object_hook();
            DECL_OWNED.with(|slots| slots.borrow_mut().clear());
            pyre_object::typedef::test_truncate_declaration_roots(self.roots_len);
            if self.prev_dirty {
                pyre_object::gc_roots::mark_prebuilt_roots_dirty();
            } else {
                pyre_object::gc_roots::clear_prebuilt_roots_dirty();
            }
        }
    }

    fn restore_declaration_test_state() -> DeclarationTestRestore {
        DeclarationTestRestore {
            prev_dirty: pyre_object::gc_roots::prebuilt_roots_dirty(),
            roots_len: pyre_object::typedef::test_declaration_roots_len(),
        }
    }

    unsafe fn root_declaration(value: PyObjectRef) -> *mut PyObjectRef {
        let definition =
            pyre_object::typedef::leak_typedef(&pyre_object::INSTANCE_TYPE, false, false);
        unsafe {
            (*(definition as *mut pyre_object::typedef::TypeDef))
                .rawdict
                .insert(
                    "slot".into(),
                    pyre_object::typedef::TypeDefValue::root(value),
                );
        }
        pyre_object::typedef::test_last_declaration_slot()
    }

    /// A clean minor still walks TypeDef.rawdict slots (`incminimark.py`
    /// `collect_roots_in_nursery`: static pointers in prebuilt non-gc
    /// structures). A young pointer in a slot moves only when that walk runs.
    #[test]
    fn clean_minor_forwards_declaration_slot_only_when_the_container_is_traced() {
        use majit_gc::GcAllocator;
        use majit_gc::collector::{GcConfig, MiniMarkGC};
        use majit_gc::trace::TypeInfo;
        use std::sync::atomic::Ordering;

        let _hook_lock = pyre_object::gc_hook::hook_test_guard();
        let _signal_lock =
            crate::module::signal::signalstate::test_support::signal_eval_breaker_test_guard();
        // A collector requesting STW must hold the GIL.
        crate::module::thread::ensure_runtime_thread();
        let _restore = restore_declaration_test_state();
        let roots_len = _restore.roots_len;

        majit_gc::shadow_stack::register_extra_root_walker(
            declaration_shipped_minor_walk,
            "declaration_clean_minor",
        );
        pyre_object::gc_hook::register_gc_owns_object_hook(declaration_test_owns);

        let mut gc = MiniMarkGC::with_config(GcConfig {
            nursery_size: 4096,
            large_object_threshold: 2048,
            ..GcConfig::default()
        });
        let young_tid = gc.register_type(TypeInfo::simple(16));
        let young = gc.alloc_nursery_typed(young_tid, 16);
        DECL_OWNED.with(|slots| slots.borrow_mut().push(young.0));
        let slot = unsafe { root_declaration(young.0 as PyObjectRef) };
        let young_before = young.0;
        pyre_object::gc_roots::clear_prebuilt_roots_dirty();

        gc.do_collect_nursery();
        assert_eq!(
            unsafe { *slot as usize },
            young_before,
            "clean minor without the shipped walk left the young slot unforwarded"
        );

        pyre_object::typedef::test_truncate_declaration_roots(roots_len);
        let young2 = gc.alloc_nursery_typed(young_tid, 16);
        DECL_OWNED.with(|slots| slots.borrow_mut().push(young2.0));
        let slot2 = unsafe { root_declaration(young2.0 as PyObjectRef) };
        let young2_before = young2.0;
        pyre_object::gc_roots::clear_prebuilt_roots_dirty();
        DECL_SHIPPED_WALK.store(true, Ordering::Release);
        gc.do_collect_nursery();
        let forwarded = unsafe { *slot2 as usize };
        assert_ne!(forwarded, young2_before);
        assert!(gc.is_managed_heap_object(forwarded));
    }

    /// A `malloc_typed` interp2app is not a GC object. Its `_code` slot is
    /// forwarded by the per-slot interior walk, and the immortal header
    /// itself is not passed to the visitor.
    #[test]
    fn minor_forwards_interp2app_code_and_skips_the_immortal_header() {
        use majit_gc::GcAllocator;
        use majit_gc::collector::{GcConfig, MiniMarkGC};
        use majit_gc::trace::TypeInfo;
        use std::sync::atomic::Ordering;

        let _hook_lock = pyre_object::gc_hook::hook_test_guard();
        let _signal_lock =
            crate::module::signal::signalstate::test_support::signal_eval_breaker_test_guard();
        // A collector requesting STW must hold the GIL.
        crate::module::thread::ensure_runtime_thread();
        let _restore = restore_declaration_test_state();

        let descr = <pyre_object::gateway::interp2app as pyre_object::lltype::PyreClassPyTypeOf>::DESCRIPTOR;
        pyre_object::gc_hook::register_pyre_class_offsets(
            descr.pytype_ptr as usize,
            descr.ptr_offsets,
        );

        majit_gc::shadow_stack::register_extra_root_walker(
            declaration_shipped_minor_walk,
            "declaration_interp2app_interior",
        );
        pyre_object::gc_hook::register_gc_owns_object_hook(declaration_test_owns);

        let mut gc = MiniMarkGC::with_config(GcConfig {
            nursery_size: 4096,
            large_object_threshold: 2048,
            ..GcConfig::default()
        });
        let young_tid = gc.register_type(TypeInfo::simple(16));
        let young = gc.alloc_nursery_typed(young_tid, 16);
        let young_before = young.0;
        DECL_OWNED.with(|slots| slots.borrow_mut().push(young_before));
        let gateway = unsafe {
            pyre_object::gateway::interp2app::new(young_before as PyObjectRef, "interior_probe")
        };
        assert!(!pyre_object::gc_hook::try_gc_owns_object(
            gateway as pyre_object::gc_hook::GCREF
        ));
        let slot = unsafe { root_declaration(gateway) };

        let mut seen = Vec::new();
        unsafe {
            let value = *slot;
            assert_eq!(value, gateway);
            assert!(!pyre_object::gc_hook::try_gc_owns_object(
                value as pyre_object::gc_hook::GCREF
            ));
            let mut record = |gcref: &mut majit_ir::GcRef| {
                seen.push(gcref.0);
            };
            walk_raw_function_roots(value, &mut record);
            walk_raw_getset_roots(value, &mut record);
            walk_raw_wrapped_function_roots(value, &mut record);
            walk_raw_immortal_roots(value, &mut record);
        }
        assert!(seen.contains(&young_before));
        assert!(
            !seen.contains(&(gateway as usize)),
            "immortal interp2app header was passed to the visitor"
        );

        pyre_object::gc_roots::clear_prebuilt_roots_dirty();
        DECL_SHIPPED_WALK.store(true, Ordering::Release);
        gc.do_collect_nursery();
        let forwarded =
            unsafe { (*(gateway as *mut pyre_object::gateway::interp2app))._code as usize };
        assert_ne!(forwarded, young_before);
        assert!(gc.is_managed_heap_object(forwarded));
    }

    /// iterobject.rs builds a local IndexMap of `TypeDefValue::root` values
    /// and only later calls `TypeDef.from_rawdict`. A minor between two
    /// gateway allocations must forward the first gateway through the house
    /// pin so the published rawdict stores live pointers.
    #[test]
    fn unpublished_rawdict_forwards_across_minor_between_gateways() {
        use indexmap::IndexMap;
        use majit_gc::GcAllocator;
        use majit_gc::collector::{GcConfig, MiniMarkGC};
        use majit_gc::trace::TypeInfo;
        use pyre_object::gc_roots::RootedItems;
        use std::sync::atomic::Ordering;

        let _hook_lock = pyre_object::gc_hook::hook_test_guard();
        crate::module::thread::ensure_runtime_thread();
        let _restore = restore_declaration_test_state();

        let descr = <pyre_object::gateway::interp2app as pyre_object::lltype::PyreClassPyTypeOf>::DESCRIPTOR;
        pyre_object::gc_hook::register_pyre_class_offsets(
            descr.pytype_ptr as usize,
            descr.ptr_offsets,
        );

        majit_gc::shadow_stack::register_extra_root_walker(
            unpublished_rawdict_minor_walk,
            "unpublished_rawdict_minor",
        );
        pyre_object::gc_hook::register_gc_owns_object_hook(declaration_test_owns);

        let mut gc = MiniMarkGC::with_config(GcConfig {
            nursery_size: 4096,
            large_object_threshold: 2048,
            ..GcConfig::default()
        });
        let young_tid = gc.register_type(TypeInfo::simple(16));

        let mut items = RootedItems::new();
        let young1 = gc.alloc_nursery_typed(young_tid, 16);
        let young1_before = young1.0;
        DECL_OWNED.with(|slots| slots.borrow_mut().push(young1_before));
        let gateway1 =
            unsafe { pyre_object::gateway::interp2app::new(young1_before as PyObjectRef, "first") };
        items.push(young1_before as PyObjectRef);
        items.push(gateway1);

        pyre_object::gc_roots::clear_prebuilt_roots_dirty();
        DECL_SHIPPED_WALK.store(true, Ordering::Release);
        gc.do_collect_nursery();

        let young2 = gc.alloc_nursery_typed(young_tid, 16);
        let young2_before = young2.0;
        DECL_OWNED.with(|slots| slots.borrow_mut().push(young2_before));
        let gateway2 = unsafe {
            pyre_object::gateway::interp2app::new(young2_before as PyObjectRef, "second")
        };
        items.push(young2_before as PyObjectRef);
        items.push(gateway2);

        let mut entries = IndexMap::new();
        unsafe {
            entries.insert(
                "first".into(),
                pyre_object::typedef::TypeDefValue::root(items.get(1)),
            );
            entries.insert(
                "first_code".into(),
                pyre_object::typedef::TypeDefValue::root(items.get(0)),
            );
            entries.insert(
                "second".into(),
                pyre_object::typedef::TypeDefValue::root(items.get(3)),
            );
            entries.insert(
                "second_code".into(),
                pyre_object::typedef::TypeDefValue::root(items.get(2)),
            );
            let definition = pyre_object::typedef::TypeDef::from_rawdict(
                "unpublished_probe",
                vec![],
                entries,
                &pyre_object::INSTANCE_TYPE,
            );
            let slot_ptr = |name: &str| match (*definition).rawdict.get(name) {
                Some(pyre_object::typedef::TypeDefValue::Root(slot)) => *slot.get(),
                _ => panic!("expected Root slot {name}"),
            };
            let first = slot_ptr("first");
            let first_code = slot_ptr("first_code");
            let second = slot_ptr("second");
            let second_code = slot_ptr("second_code");
            assert_eq!(first, items.get(1));
            assert_eq!(first_code, items.get(0));
            assert_eq!(second, items.get(3));
            assert_eq!(second_code, items.get(2));
            let forwarded = (*(first as *mut pyre_object::gateway::interp2app))._code as usize;
            assert_eq!(forwarded, first_code as usize);
            assert_ne!(forwarded, young1_before);
            assert!(gc.is_managed_heap_object(forwarded));
            let code2 = (*(second as *mut pyre_object::gateway::interp2app))._code as usize;
            assert_eq!(code2, young2_before);
            assert_eq!(code2, second_code as usize);
        }
    }

    thread_local! {
        static INTERN_TEST_GC: std::cell::RefCell<Option<*mut majit_gc::collector::MiniMarkGC>> =
            const { std::cell::RefCell::new(None) };
    }

    static INTERN_TEST_WALK: std::sync::atomic::AtomicBool =
        std::sync::atomic::AtomicBool::new(false);

    fn intern_test_gc<R>(f: impl FnOnce(&mut majit_gc::collector::MiniMarkGC) -> R) -> Option<R> {
        INTERN_TEST_GC.with(|slot| slot.borrow().map(|ptr| f(unsafe { &mut *ptr })))
    }

    fn intern_test_stable_alloc(type_id: u32, payload_size: usize) -> pyre_object::gc_hook::GCREF {
        intern_test_gc(|gc| {
            use majit_gc::GcAllocator;
            gc.alloc_oldgen_typed(type_id, payload_size).0 as pyre_object::gc_hook::GCREF
        })
        .expect("intern test gc")
    }

    fn intern_test_nursery_alloc(type_id: u32, payload_size: usize) -> pyre_object::gc_hook::GCREF {
        intern_test_gc(|gc| {
            gc.alloc_with_type_no_collect(type_id, payload_size).0 as pyre_object::gc_hook::GCREF
        })
        .expect("intern test gc")
    }

    fn intern_test_write_barrier(obj: pyre_object::gc_hook::GCREF) {
        intern_test_gc(|gc| {
            use majit_gc::GcAllocator;
            gc.write_barrier(majit_ir::GcRef(obj as usize));
        });
    }

    fn intern_test_write_barrier_managed(obj: pyre_object::gc_hook::GCREF) {
        intern_test_gc(|gc| {
            use majit_gc::GcAllocator;
            gc.write_barrier_managed(majit_ir::GcRef(obj as usize));
        });
    }

    fn intern_test_write_barrier_from_array(obj: pyre_object::gc_hook::GCREF, index: usize) {
        intern_test_gc(|gc| {
            use majit_gc::GcAllocator;
            gc.write_barrier_from_array(majit_ir::GcRef(obj as usize), index);
        });
    }

    fn intern_test_owns(addr: usize) -> bool {
        intern_test_gc(|gc| gc.is_managed_heap_object(addr)).unwrap_or(false)
    }

    fn intern_test_shadow_stack_walk(visitor: &mut dyn FnMut(&mut majit_ir::GcRef)) {
        if !INTERN_TEST_WALK.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        pyre_object::gc_roots::walk_shadow_stack(|slot| {
            visitor(unsafe { &mut *(slot as *mut PyObjectRef as *mut majit_ir::GcRef) });
        });
    }

    fn pad_types_until(gc: &mut majit_gc::collector::MiniMarkGC, target: u32) {
        while gc.types.len() < target as usize {
            let _ = gc.register_type(majit_gc::trace::TypeInfo::simple(16));
        }
    }

    struct InternTestRestore {
        prev_dict: *mut pyre_object::rweakvaldict::WeakDict<pyre_object::celldict::StrKey>,
        prev_str_tid: u32,
        prev_weakdict_tid: u32,
    }

    impl Drop for InternTestRestore {
        fn drop(&mut self) {
            INTERN_TEST_WALK.store(false, std::sync::atomic::Ordering::Release);
            pyre_object::unicodeobject::set_interned_strings_dict_ptr(self.prev_dict);
            if self.prev_str_tid == 0 {
                pyre_object::lowlevel_string::clear_lowlevel_str_gc_type_id();
            } else {
                pyre_object::lowlevel_string::set_lowlevel_str_gc_type_id(self.prev_str_tid);
            }
            pyre_object::rweakvaldict::set_weakdict_gc_type_id(self.prev_weakdict_tid);
            pyre_object::rweakvaldict::set_weakdict_entries_gc_type_id(0);
            pyre_object::gc_hook::clear_gc_alloc_hook();
            pyre_object::gc_hook::clear_gc_alloc_stable_hook();
            pyre_object::gc_hook::clear_gc_alloc_collecting_hook();
            pyre_object::gc_hook::clear_gc_owns_object_hook();
            pyre_object::gc_hook::clear_gc_write_barrier_hook();
            pyre_object::gc_hook::clear_gc_write_barrier_managed_hook();
            pyre_object::gc_hook::clear_gc_write_barrier_from_array_hook();
            INTERN_TEST_GC.with(|slot| *slot.borrow_mut() = None);
        }
    }

    /// `ObjSpace.__init__` interned_strings is a prebuilt GC `WEAKDICT`
    /// (`WeakValueDictRepr.convert_const`). Majors keep it through
    /// `prebuilt_root_objects` (`seed_major_roots` /
    /// `rescan_major_nonstack_roots_and_drain`); it is not extra-rooted.
    /// A young interned str stored after init survives a minor and a major
    /// because `entries` stores take `barrier_dict`.
    #[test]
    fn intern_dict_is_prebuilt_stable_across_minor_and_major() {
        use majit_gc::GcAllocator;
        use majit_gc::collector::{GcConfig, MiniMarkGC};
        use majit_gc::trace::TypeInfo;
        use pyre_object::celldict::StrKey;
        use pyre_object::rweakvaldict::{WeakDict, WeakDictEntries, WeakDictEntry};
        use rustpython_wtf8::Wtf8;

        let _hook_lock = pyre_object::gc_hook::hook_test_guard();
        crate::module::thread::ensure_runtime_thread();

        let mut gc = MiniMarkGC::with_config(GcConfig {
            nursery_size: 4096,
            large_object_threshold: 2048,
            ..GcConfig::default()
        });
        pad_types_until(&mut gc, pyre_object::unicodeobject::W_UNICODE_GC_TYPE_ID);
        let unicode_tid = gc.register_type(TypeInfo::with_gc_ptrs(
            pyre_object::unicodeobject::W_UNICODE_OBJECT_SIZE,
            vec![pyre_object::unicodeobject::UNICODE_VALUE_OFFSET],
        ));
        assert_eq!(
            unicode_tid,
            pyre_object::unicodeobject::W_UNICODE_GC_TYPE_ID
        );
        pad_types_until(&mut gc, pyre_object::weakref::WEAKREF_GC_TYPE_ID);
        let wref_tid = gc.register_type(TypeInfo::weakref());
        assert_eq!(wref_tid, pyre_object::weakref::WEAKREF_GC_TYPE_ID);
        let str_tid = gc.register_type(TypeInfo::varsize(
            pyre_object::lowlevel_string::LOWLEVEL_STR_BASE_SIZE,
            1,
            pyre_object::lowlevel_string::LOWLEVEL_STRING_LEN_OFFSET,
            false,
            Vec::new(),
        ));
        let entries_tid = gc.register_type(TypeInfo::varsize_with_gc_ptr_offsets(
            std::mem::offset_of!(WeakDictEntries<StrKey>, items),
            std::mem::size_of::<WeakDictEntry<StrKey>>(),
            std::mem::offset_of!(WeakDictEntries<StrKey>, length),
            vec![
                std::mem::offset_of!(WeakDictEntry<StrKey>, key),
                std::mem::offset_of!(WeakDictEntry<StrKey>, value),
            ],
            vec![],
        ));
        let weakdict_tid = gc.register_type(TypeInfo::with_gc_ptrs(
            std::mem::size_of::<WeakDict<StrKey>>(),
            vec![std::mem::offset_of!(WeakDict<StrKey>, entries)],
        ));

        let prev_str_tid = pyre_object::lowlevel_string::lowlevel_str_gc_type_id();
        let prev_weakdict_tid = pyre_object::rweakvaldict::weakdict_gc_type_id();
        let prev_dict = pyre_object::unicodeobject::interned_strings_dict_ptr();
        INTERN_TEST_GC.with(|slot| *slot.borrow_mut() = Some(&mut gc as *mut MiniMarkGC));
        let _restore = InternTestRestore {
            prev_dict,
            prev_str_tid,
            prev_weakdict_tid,
        };

        pyre_object::lowlevel_string::set_lowlevel_str_gc_type_id(str_tid);
        pyre_object::rweakvaldict::set_weakdict_entries_gc_type_id(entries_tid);
        pyre_object::rweakvaldict::set_weakdict_gc_type_id(weakdict_tid);
        pyre_object::gc_hook::register_gc_alloc_hook(intern_test_nursery_alloc);
        pyre_object::gc_hook::register_gc_alloc_stable_hook(intern_test_stable_alloc);
        pyre_object::gc_hook::register_gc_alloc_collecting_hook(intern_test_nursery_alloc);
        pyre_object::gc_hook::register_gc_owns_object_hook(intern_test_owns);
        pyre_object::gc_hook::register_gc_write_barrier_hook(intern_test_write_barrier);
        pyre_object::gc_hook::register_gc_write_barrier_managed_hook(
            intern_test_write_barrier_managed,
        );
        pyre_object::gc_hook::register_gc_write_barrier_from_array_hook(
            intern_test_write_barrier_from_array,
        );
        majit_gc::shadow_stack::register_extra_root_walker(
            intern_test_shadow_stack_walk,
            "intern_prebuilt_dict",
        );
        INTERN_TEST_WALK.store(true, std::sync::atomic::Ordering::Release);

        pyre_object::unicodeobject::replace_interned_strings_dict();
        let dict = pyre_object::unicodeobject::interned_strings_dict_ptr();
        assert!(!dict.is_null());
        assert!(pyre_object::gc_hook::try_gc_owns_object(
            dict as pyre_object::gc_hook::GCREF
        ));

        let live = Wtf8::new("__pyre_intern_prebuilt_dict_young_8c1e__");
        let managed = pyre_object::unicodeobject::w_str_from_wtf8_managed(live.to_owned());
        assert!(pyre_object::gc_hook::try_gc_owns_object(
            managed as pyre_object::gc_hook::GCREF
        ));
        let _roots = pyre_object::gc_roots::push_roots();
        let interned_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(managed);
        let interned = unsafe {
            pyre_object::unicodeobject::intern_exact_str(pyre_object::gc_roots::shadow_stack_get(
                interned_slot,
            ))
        };
        assert_eq!(
            interned,
            pyre_object::gc_roots::shadow_stack_get(interned_slot)
        );

        // `ll_dict_resize` `_ll_malloc_entries` on a 4096-byte nursery:
        // convert_const keys stay findable after the array is replaced and
        // a minor runs (`rdict.py` `ll_dict_resize` / `old_entries`).
        let resized: Vec<String> = (0..32)
            .map(|n| format!("__pyre_intern_resize_{n}__"))
            .collect();
        let interned_keys: Vec<_> = resized
            .iter()
            .map(|s| pyre_object::unicodeobject::intern_str_value(s))
            .collect();

        // `ll_set_nonnull` livevar `d` across `weakref_create`
        // (`_rweakvaldict.py`): `intern_exact_str` / `intern_publish` must
        // keep `d.entries` findable after a collecting `w_weakref_new` on a
        // 4096-byte nursery.
        let exact: Vec<String> = (0..16)
            .map(|n| format!("__pyre_intern_exact_{n}__"))
            .collect();
        let exact_base = pyre_object::gc_roots::shadow_stack_len();
        for s in &exact {
            let managed = pyre_object::unicodeobject::w_str_from_wtf8_managed(
                Wtf8::new(s.as_str()).to_owned(),
            );
            let _ = pyre_object::gc_roots::pin_root(managed);
        }
        for i in 0..exact.len() {
            let interned = unsafe {
                pyre_object::unicodeobject::intern_exact_str(
                    pyre_object::gc_roots::shadow_stack_get(exact_base + i),
                )
            };
            assert_eq!(
                interned,
                pyre_object::gc_roots::shadow_stack_get(exact_base + i)
            );
        }

        gc.do_collect_nursery();
        assert_eq!(
            pyre_object::unicodeobject::interned_strings_dict_ptr(),
            dict
        );
        let interned = pyre_object::gc_roots::shadow_stack_get(interned_slot);
        assert_eq!(
            pyre_object::unicodeobject::get_interned_wtf8(live),
            Some(interned)
        );

        gc.do_collect_full();
        assert_eq!(
            pyre_object::unicodeobject::interned_strings_dict_ptr(),
            dict
        );
        let interned = pyre_object::gc_roots::shadow_stack_get(interned_slot);
        assert_eq!(
            pyre_object::unicodeobject::get_interned_wtf8(live),
            Some(interned)
        );
        assert!(gc.is_managed_heap_object(dict as usize));
        assert!(gc.is_managed_heap_object(interned as usize));
        for (s, obj) in resized.iter().zip(interned_keys.iter()) {
            assert!(
                std::ptr::eq(pyre_object::unicodeobject::intern_str_value(s), *obj),
                "intern key {s} must survive resize then minor"
            );
        }
        for (i, s) in exact.iter().enumerate() {
            let obj = pyre_object::gc_roots::shadow_stack_get(exact_base + i);
            assert_eq!(
                pyre_object::unicodeobject::get_interned_wtf8(Wtf8::new(s.as_str())),
                Some(obj),
                "intern_exact_str key {s} must survive weakref_create then minor"
            );
        }
    }

    static STEP0_PYFRAME_WALK: std::sync::atomic::AtomicBool =
        std::sync::atomic::AtomicBool::new(false);

    fn step0_pyframe_minor_walk(visitor: &mut dyn FnMut(&mut majit_ir::GcRef)) {
        if !STEP0_PYFRAME_WALK.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        unsafe {
            walk_pyframe_roots_area(capture_pyframe_root_area(), visitor);
        }
    }

    /// A nursery object referenced only from a `PyFrame` local survives the
    /// moving minor the dispatch-loop safepoint will run
    /// (`do_collect_nursery` / `minor_collection_with_major_progress` with
    /// `force_enabled=False`). An unreferenced nursery neighbour is not kept.
    /// Depth ≤ 2 is [`at_outermost_activation`]: the module frame and one
    /// nested activation; a callback from a depth-1 opcode handler runs at
    /// depth 2 with that handler suspended. Assembler frames are rooted by
    /// gcmap.
    #[test]
    fn safepoint_depth_le_2_minor_forwards_frame_locals() {
        use majit_gc::GcAllocator;
        use majit_gc::collector::{GcConfig, MiniMarkGC};
        use majit_gc::trace::TypeInfo;
        use std::sync::atomic::Ordering;

        let _hook_lock = pyre_object::gc_hook::hook_test_guard();
        let _signal_lock =
            crate::module::signal::signalstate::test_support::signal_eval_breaker_test_guard();
        crate::module::thread::ensure_runtime_thread();
        crate::test_hooks::install_hash_hook();

        majit_gc::shadow_stack::register_extra_root_walker(
            step0_pyframe_minor_walk,
            "safepoint_depth_le_2_pyframe",
        );

        let mut gc = MiniMarkGC::with_config(GcConfig {
            nursery_size: 4096,
            large_object_threshold: 2048,
            ..GcConfig::default()
        });
        struct Step0Restore;
        impl Drop for Step0Restore {
            fn drop(&mut self) {
                STEP0_PYFRAME_WALK.store(false, std::sync::atomic::Ordering::Release);
            }
        }
        let _restore = Step0Restore;

        const MAGIC: u64 = 0xA11C_E711;
        const PAYLOAD: usize = 24;
        let tid = gc.register_type(TypeInfo::simple(PAYLOAD));
        let live = gc.alloc_nursery_typed(tid, PAYLOAD);
        let dead = gc.alloc_nursery_typed(tid, PAYLOAD);
        assert!(!live.is_null() && !dead.is_null());
        assert!(gc.is_in_nursery(live.0) && gc.is_in_nursery(dead.0));
        unsafe {
            std::ptr::write_bytes(live.0 as *mut u8, 0, PAYLOAD);
            std::ptr::write_bytes(dead.0 as *mut u8, 0, PAYLOAD);
            *((live.0 as *mut u8).add(16) as *mut u64) = MAGIC;
            *((dead.0 as *mut u8).add(16) as *mut u64) = 0xDEAD_BEEF;
        }
        let live_before = live.0;
        let dead_before = dead.0;

        let code = compile_exec("x = 1").expect("compile failed");
        let mut frame = PyFrame::new(code).expect("frame allocation");
        unsafe {
            let frame_ptr = frame.as_mut_ptr();
            let arr = (*frame_ptr).locals_cells_stack_w;
            assert!(!arr.is_null(), "frame must own a locals array");
            assert!(
                (*arr).len() >= 1,
                "frame locals array must have a slot for the live object"
            );
            (*arr).as_mut_slice()[0] = live_before as PyObjectRef;
            (*frame_ptr).valuestackdepth = (*frame_ptr).valuestackdepth.max(1);
        }

        let _current = install_current_frame_tls_only(&mut frame);
        STEP0_PYFRAME_WALK.store(true, Ordering::Release);
        gc.do_collect_nursery();

        let forwarded = unsafe {
            let arr = (*frame.as_mut_ptr()).locals_cells_stack_w;
            (*arr).as_slice()[0] as usize
        };
        assert_ne!(
            forwarded, live_before,
            "PyFrame local must be rewritten to the forwarded survivor"
        );
        assert!(
            gc.is_managed_heap_object(forwarded),
            "forwarded local must remain a managed heap object"
        );
        assert!(
            !gc.is_in_nursery(forwarded),
            "the survivor of a minor leaves the nursery"
        );
        let magic = unsafe { *((forwarded as *const u8).add(16) as *const u64) };
        assert_eq!(magic, MAGIC, "forwarded payload must keep its contents");
        assert!(
            gc.is_in_nursery(dead_before),
            "an unreferenced nursery object must not be promoted"
        );
        assert_ne!(forwarded, dead_before);
    }

    /// `pyopcode.py GET_ITER` → `space.iter`. The in-place hook is a Rust
    /// entry point a Python program cannot call on its own.
    unsafe fn get_iter_tos(frame: &mut PyFrame, iterable: PyObjectRef) -> PyResult {
        frame.pushvalue(iterable);
        frame.ensure_iter_value(iterable)?;
        let tos = frame.valuestackdepth - 1;
        Ok(locals_w!(frame)[tos])
    }

    fn exec_source(source: &str) -> crate::pyframe::FrameBox {
        let (result, frame) = run_exec_frame(source);
        result.unwrap_or_else(|err| panic!("exec failed: {err:?} {}", err.message_text()));
        frame
    }

    fn global(frame: &PyFrame, name: &str) -> PyObjectRef {
        unsafe { pyre_object::w_dict_getitem_str(frame.get_w_globals(), name) }
            .unwrap_or_else(|| panic!("missing global {name}"))
    }

    // GET_ITER over a str must keep `unicodeobject.py descr_iter`'s lazy
    // `W_FastUnicodeIterObject` (3.15-visible `str_iterator`), not a
    // `sequenceiterator` over an eagerly built list of 1-char strings.
    #[test]
    fn test_get_iter_str_yields_code_points_on_lazy_str_iterator() {
        let mut frame = exec_source(
            r#"
s = "a\u00e9\udc80"
got = []
for c in s:
    got.append(c)
ok = got == ["a", "\u00e9", "\udc80"]
"#,
        );
        assert!(
            crate::baseobjspace::is_true(global(&frame, "ok")).unwrap(),
            "for-loop over the 3-code-point str must yield those code points"
        );
        unsafe {
            let s = global(&frame, "s");
            let it = get_iter_tos(&mut frame, s).expect("GET_ITER over str");
            assert!(
                std::ptr::eq((*it).ob_type, &STR_ITER_TYPE),
                "GET_ITER over a non-ASCII str must return str_iterator"
            );
            assert!(
                !std::ptr::eq((*it).ob_type, &SEQ_ITER_TYPE),
                "GET_ITER over str must not materialise a sequenceiterator over a list"
            );
            let seq = pyre_object::w_fast_unicode_iter_seq(it);
            assert!(
                std::ptr::eq(seq, s),
                "the lazy str iterator must walk the original string"
            );
        }
    }

    // `descroperation.py iter` / `builtin_iter_override`: a heap subtype
    // that replaces `__iter__` is dispatched by GET_ITER.
    #[test]
    fn test_get_iter_honours_subclass_iter_override() {
        let source = r#"
class S(str):
    def __iter__(self):
        return iter(["s"])
class B(bytes):
    def __iter__(self):
        return iter(["b"])
class BA(bytearray):
    def __iter__(self):
        return iter(["ba"])
s_obj = S("abc")
b_obj = B(b"abc")
ba_obj = BA(b"abc")
s_got = []
for c in s_obj:
    s_got.append(c)
b_got = []
for c in b_obj:
    b_got.append(c)
ba_got = []
for c in ba_obj:
    ba_got.append(c)
array_ok = True
try:
    import array
    class A(array.array):
        def __iter__(self):
            return iter([7])
    a_got = []
    for x in A("b", b"\x01\x02"):
        a_got.append(x)
    array_ok = a_got == [7]
except ImportError:
    pass
ok = s_got == ["s"] and b_got == ["b"] and ba_got == ["ba"] and array_ok
"#;
        let mut frame = exec_source(source);
        assert!(
            crate::baseobjspace::is_true(global(&frame, "ok")).unwrap(),
            "for-loop must honour a subclass __iter__ override"
        );
        unsafe {
            for name in ["s_obj", "b_obj", "ba_obj"] {
                let obj = global(&frame, name);
                let it = get_iter_tos(&mut frame, obj)
                    .unwrap_or_else(|err| panic!("GET_ITER {name}: {err:?}"));
                let first = crate::baseobjspace::next(it)
                    .unwrap_or_else(|err| panic!("next after GET_ITER {name}: {err:?}"));
                let text = pyre_object::w_str_get_wtf8(first);
                let expected = match name {
                    "s_obj" => "s",
                    "b_obj" => "b",
                    "ba_obj" => "ba",
                    _ => unreachable!(),
                };
                assert_eq!(text.as_str(), Ok(expected), "ensure_iter_value {name}");
            }
        }
    }

    // `descroperation.py iter`: `__iter__ = None` marks the subclass
    // non-iterable even though the lookup succeeds.
    #[test]
    fn test_get_iter_raises_typeerror_when_subclass_iter_is_none() {
        let source = r#"
class S(str):
    __iter__ = None
class B(bytes):
    __iter__ = None
class BA(bytearray):
    __iter__ = None
s_obj = S("abc")
b_obj = B(b"abc")
ba_obj = BA(b"abc")

def raises_typeerror(obj):
    try:
        for _ in obj:
            return False
    except TypeError:
        return True
    return False

array_ok = True
try:
    import array
    class A(array.array):
        __iter__ = None
    array_ok = raises_typeerror(A("b", b"\x01"))
except ImportError:
    pass
ok = (
    raises_typeerror(s_obj)
    and raises_typeerror(b_obj)
    and raises_typeerror(ba_obj)
    and array_ok
)
"#;
        let mut frame = exec_source(source);
        assert!(
            crate::baseobjspace::is_true(global(&frame, "ok")).unwrap(),
            "for-loop must raise TypeError when subclass __iter__ is None"
        );
        unsafe {
            for name in ["s_obj", "b_obj", "ba_obj"] {
                let obj = global(&frame, name);
                frame.pushvalue(obj);
                let err = frame
                    .ensure_iter_value(obj)
                    .expect_err("expected TypeError");
                assert_eq!(err.kind, PyErrorKind::TypeError, "ensure_iter_value {name}");
            }
        }
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_interpreter__eval.rs"
    ));
}
