//! W_FloatObject — Python `float` type backed by f64.

use crate::pyobject::*;

/// Python float object.
///
/// Layout: `[ob_header: PyObject { ob_type, w_class } | floatval: f64]`
/// The JIT reads `floatval` via `GetfieldGcF` at `FLOAT_FLOATVAL_OFFSET`.
#[repr(C)]
#[majit_macros::jit_immutable_fields("floatval")]
pub struct W_FloatObject {
    pub ob_header: PyObject,
    pub floatval: f64,
}

/// The translated user-subclass layout selected by `typedef.py _getusercls`.
/// `W_FloatObject` remains the base payload; `MapdictStorageMixin` contributes
/// its fields only to the generated user class.
#[repr(C)]
pub struct W_FloatObjectUser {
    pub base: W_FloatObject,
    pub map: crate::mapdict::MapRef,
    pub storage: *mut crate::object_array::ItemsBlock,
}

const _: () = {
    assert!(
        std::mem::offset_of!(W_FloatObjectUser, storage)
            == std::mem::offset_of!(W_FloatObjectUser, map)
                + std::mem::size_of::<crate::mapdict::MapRef>()
    );
};

crate::mapdict_mixin_access! {
    /// Typed mixin accessors (`typedef.py` `_getusercls` `import_from_mixin`).
    pub static W_FLOAT_USER_MAPDICT_ACCESS for W_FloatObjectUser;
}

/// Field offset of `floatval` within `W_FloatObject`, for JIT field access.
pub const FLOAT_FLOATVAL_OFFSET: usize = std::mem::offset_of!(W_FloatObject, floatval);

/// GC type id assigned to `W_FloatObject` at JitDriver init time.
/// Held as a constant here (rather than runtime-queried) so the
/// allocation hook can reach it without a back-channel.
pub const W_FLOAT_GC_TYPE_ID: u32 = 2;
/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for `W_FloatObject`.
pub static W_FLOAT_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::with(W_FLOAT_GC_TYPE_ID);
/// User-subclass float layout (`typedef.py` `_getusercls`). Unconditional,
/// so its tid sits with the other closed ids (160) ahead of the
/// target-gated tail.
pub const W_FLOAT_USER_GC_TYPE_ID: u32 = 161;
/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for `W_FloatObjectUser`.
pub static W_FLOAT_USER_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::with(W_FLOAT_USER_GC_TYPE_ID);
pub const W_FLOAT_USER_OBJECT_SIZE: usize = std::mem::size_of::<W_FloatObjectUser>();

/// Fixed payload size for `W_FloatObject`, mirroring `info.fixedsize`
/// in `framework.py:811`.
pub const W_FLOAT_OBJECT_SIZE: usize = std::mem::size_of::<W_FloatObject>();

impl crate::lltype::GcType for W_FloatObject {
    fn type_id() -> u32 {
        W_FLOAT_GC_TYPE_ID
    }
    const SIZE: usize = W_FLOAT_OBJECT_SIZE;
}

impl crate::lltype::GcType for W_FloatObjectUser {
    #[inline(always)]
    fn type_id() -> u32 {
        W_FLOAT_USER_GC_TYPE_ID
    }
    const SIZE: usize = W_FLOAT_USER_OBJECT_SIZE;
}

/// Allocate a new W_FloatObject on the heap.
///
/// Both arms are `malloc_typed*` clusters `fuse_boxing_alloc` (`model.rs`)
/// rewrites into `new_with_vtable` + payload `setfield_gc`. The
/// `gc_interp::enabled` arm uses [`crate::lltype::malloc_typed_managed`]
/// (no-collect nursery); the `PYRE_GC_INTERP=0` arm is
/// [`crate::lltype::malloc_typed`].
/// `floatobject.py newfloat`.
#[inline]
pub fn w_float_new(value: f64) -> PyObjectRef {
    if crate::gc_interp::enabled() {
        // `GCBase.malloc` / `ExceptionTransformer.gen_exc_check`: a failed
        // collector allocation raises; a second allocator is not a fallback.
        return crate::lltype::malloc_typed_managed(W_FloatObject {
            ob_header: PyObject {
                ob_type: &FLOAT_TYPE as *const PyType,
                w_class: get_instantiate(&FLOAT_TYPE),
            },
            floatval: value,
        }) as PyObjectRef;
    }
    crate::lltype::malloc_typed(W_FloatObject {
        ob_header: PyObject {
            ob_type: &FLOAT_TYPE as *const PyType,
            w_class: get_instantiate(&FLOAT_TYPE),
        },
        floatval: value,
    }) as PyObjectRef
}

/// `space.newfloat` / `W_FloatObject(floatval)` (`objspace.py newfloat`,
/// `floatobject.py` `__init__`): a collector allocation. Own graph so
/// `fuse_boxing_alloc` rewrites the `malloc_typed_managed` cluster to
/// `new_with_vtable` + payload `setfield`.
/// Looked inside: `@dont_look_inside` would residualise the constructor
/// PyPy traces. `_truediv` carries the same constructor body so its
/// own graph has the New; other callers still `inline_call` this fused
/// helper.
#[inline(never)]
pub fn newfloat(value: f64) -> PyObjectRef {
    crate::lltype::malloc_typed_managed(W_FloatObject {
        ob_header: PyObject {
            ob_type: &FLOAT_TYPE as *const PyType,
            w_class: get_instantiate(&FLOAT_TYPE),
        },
        floatval: value,
    }) as PyObjectRef
}

/// Allocate a `W_FloatObject` for a `float` subclass instance, on the
/// managed heap so it can be reclaimed.
///
/// [`w_float_new`] gates its managed allocation on
/// [`crate::gc_interp::enabled`], whose `PYRE_GC_INTERP=0` rollback mode falls
/// back to an unreclaimable `malloc_typed` box. A subclass instance cannot:
/// `register_finalizer` drops anything outside the managed heap, so such an
/// instance would never die and its `__del__` would never run. See
/// [`crate::intobject::w_int_subclass_new`].
pub fn w_float_subclass_new(value: f64) -> PyObjectRef {
    let obj = W_FloatObjectUser {
        base: W_FloatObject {
            ob_header: PyObject {
                ob_type: &crate::pyobject::FLOAT_USER_TYPE as *const PyType,
                w_class: get_instantiate(&FLOAT_TYPE),
            },
            floatval: value,
        },
        map: std::ptr::null(),
        storage: std::ptr::null_mut(),
    };
    // `allocate_instance` -> `lltype.malloc(STRUCT)`: one managed malloc
    // that the codewriter lowers to `new_with_vtable`.
    crate::lltype::malloc_typed_managed(obj) as PyObjectRef
}

/// Box a float constant into a heap Python float object.
pub fn box_float_constant(value: f64) -> PyObjectRef {
    w_float_new(value)
}

/// Extract the f64 value from a known W_FloatObject pointer.
///
/// # Safety
/// `obj` must point to a valid `W_FloatObject`.
#[inline]
pub unsafe fn w_float_get_value(obj: PyObjectRef) -> f64 {
    unsafe { (*(obj as *const W_FloatObject)).floatval }
}

#[majit_macros::dont_look_inside]
pub extern "C" fn jit_w_float_new(value_bits: i64) -> PyObjectRef {
    let value = f64::from_bits(value_bits as u64);
    w_float_new(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `typedef.py _getusercls(W_FloatObject)`: exact floats keep the bare
    /// `floatval` payload and a subclass instance is `W_FloatObjectUser`
    /// carrying `FLOAT_USER_TYPE`.
    #[test]
    fn float_subclass_instance_carries_user_typeptr() {
        assert_eq!(W_FLOAT_OBJECT_SIZE, std::mem::size_of::<PyObject>() + 8);
        let obj = w_float_subclass_new(2.5);
        unsafe {
            assert!(std::ptr::eq((*obj).ob_type, &FLOAT_USER_TYPE));
            assert!(is_float(obj));
            assert!(!is_exact_type(obj, &FLOAT_TYPE));
            assert_eq!(w_float_get_value(obj), 2.5);
        }
    }

    // GC-flavored allocations (`malloc_typed`) are leaked in these
    // tests; `Box::from_raw` is unsound once
    // `malloc_typed` through the managed allocator.

    #[test]
    fn float_layout_and_boxing() {
        assert_eq!(FLOAT_FLOATVAL_OFFSET, 16); // after PyObject { ob_type(8) + w_class(8) }
        unsafe {
            assert_eq!(w_float_get_value(box_float_constant(6.25)), 6.25);
        }
        let obj = w_float_new(3.25);
        unsafe {
            assert!(is_float(obj));
            assert_eq!(w_float_get_value(obj), 3.25);
        }
    }

    #[test]
    fn newfloat_routes_through_managed_gc_alloc() {
        use std::cell::Cell;

        thread_local! {
            static LAST_ALLOC: Cell<(u32, usize)> = const { Cell::new((0, 0)) };
        }
        fn record_alloc_hook(type_id: u32, payload_size: usize) -> crate::gc_hook::GCREF {
            LAST_ALLOC.with(|cell| cell.set((type_id, payload_size)));
            let layout = std::alloc::Layout::from_size_align(payload_size, 8).unwrap();
            unsafe { std::alloc::alloc_zeroed(layout) as crate::gc_hook::GCREF }
        }
        struct ResetHook;
        impl Drop for ResetHook {
            fn drop(&mut self) {
                crate::gc_hook::clear_gc_alloc_hook();
            }
        }

        let _hook_lock = crate::gc_hook::hook_test_guard();
        let _reset = ResetHook;
        crate::gc_hook::register_gc_alloc_hook(record_alloc_hook);

        let obj = newfloat(1.5);
        assert_eq!(
            LAST_ALLOC.with(|cell| cell.get()),
            (W_FLOAT_GC_TYPE_ID, W_FLOAT_OBJECT_SIZE)
        );
        unsafe {
            assert!(is_exact_type(obj, &FLOAT_TYPE));
            assert_eq!(w_float_get_value(obj), 1.5);
        }
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_object__floatobject.rs"
    ));
}
