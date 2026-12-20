//! W_SliceObject — Python `slice` type.

use crate::pyobject::*;
use pyre_macros::pyre_class;

#[pyre_class("slice", type_id = 17, static_name = "SLICE")]
#[majit_macros::jit_immutable_fields("w_start", "w_stop", "w_step")]
pub struct W_SliceObject {
    pub w_start: PyObjectRef,
    pub w_stop: PyObjectRef,
    pub w_step: PyObjectRef,
}

/// Field offsets of the inline `PyObjectRef` slots within
/// `W_SliceObject`.  Consumed by `pyre-jit-trace/src/descr.rs` to
/// emit field-access IR; the macro emits its own
/// `W_SLICE_GC_PTR_OFFSETS` aggregate that does NOT depend on these
/// per-field consts, so they live here only for IR-construction use.
pub const SLICE_START_OFFSET: usize = std::mem::offset_of!(W_SliceObject, w_start);
pub const SLICE_STOP_OFFSET: usize = std::mem::offset_of!(W_SliceObject, w_stop);
pub const SLICE_STEP_OFFSET: usize = std::mem::offset_of!(W_SliceObject, w_step);

pub fn w_slice_new(start: PyObjectRef, stop: PyObjectRef, step: PyObjectRef) -> PyObjectRef {
    w_slice_new_in(start, stop, step)
}

fn w_slice_new_in(start: PyObjectRef, stop: PyObjectRef, step: PyObjectRef) -> PyObjectRef {
    // `gct_fv_gc_malloc` bracket pattern (`framework.py`): pin the three
    // bounds across `get_instantiate` and allocate through
    // `malloc_typed_managed` so `fuse_boxing_alloc` (`model.rs`) lowers this
    // constructor to `NewWithVtable` (stamping `ob_type = &SLICE_TYPE` after
    // `jtransform.rs rewrite_op_setfield` drops the explicit typeptr store).
    let _roots = crate::gc_roots::push_roots();
    let save_point = crate::gc_roots::pin_roots(&[start, stop, step]);
    let w_class = get_instantiate(&SLICE_TYPE);
    let start = crate::gc_roots::shadow_stack_get(save_point);
    let stop = crate::gc_roots::shadow_stack_get(save_point + 1);
    let step = crate::gc_roots::shadow_stack_get(save_point + 2);
    crate::lltype::malloc_typed_managed(W_SliceObject {
        ob: PyObject {
            ob_type: &SLICE_TYPE as *const PyType,
            w_class,
        },
        w_start: start,
        w_stop: stop,
        w_step: step,
    }) as PyObjectRef
}

/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn is_slice(obj: PyObjectRef) -> bool {
    // A tagged immediate is an `int`, never a slice; short-circuit before
    // the `ob_type` deref. Gated on `CAN_BE_TAGGED` (default false).
    if crate::tagged_int::CAN_BE_TAGGED && crate::tagged_int::is_tagged_int(obj) {
        return false;
    }
    unsafe { !obj.is_null() && std::ptr::eq((*obj).ob_type, &SLICE_TYPE) }
}

/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_slice_get_start(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_SliceObject)).w_start }
}

/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_slice_get_stop(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_SliceObject)).w_stop }
}

/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_slice_get_step(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const W_SliceObject)).w_step }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn w_slice_gc_type_id_matches_descr() {
        assert_eq!(W_SLICE_GC_TYPE_ID, 17);
        assert_eq!(
            <W_SliceObject as crate::lltype::GcType>::type_id(),
            W_SLICE_GC_TYPE_ID
        );
        assert_eq!(
            <W_SliceObject as crate::lltype::GcType>::SIZE,
            W_SLICE_OBJECT_SIZE
        );
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_object__sliceobject.rs"
    ));
}
