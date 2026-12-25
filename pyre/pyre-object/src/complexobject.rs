//! W_ComplexObject — Python `complex` type backed by two f64s.

use crate::pyobject::*;

/// Python complex object.
///
/// Layout: `[ob_header: PyObject { ob_type, w_class } | real: f64 | imag: f64]`
/// Mirrors `Objects/complexobject.c`'s `Py_complex cval { double real; double imag }`.
#[repr(C)]
#[majit_macros::jit_immutable_fields("real", "imag")]
pub struct W_ComplexObject {
    pub ob_header: PyObject,
    pub real: f64,
    pub imag: f64,
}

/// The translated user-subclass layout selected by `typedef.py _getusercls`.
/// `W_ComplexObject` remains the base payload; `MapdictStorageMixin` contributes
/// its fields only to the generated user class.
#[repr(C)]
pub struct W_ComplexObjectUser {
    pub base: W_ComplexObject,
    pub map: crate::mapdict::MapRef,
    pub storage: *mut crate::object_array::ItemsBlock,
}

const _: () = {
    assert!(
        std::mem::offset_of!(W_ComplexObjectUser, storage)
            == std::mem::offset_of!(W_ComplexObjectUser, map)
                + std::mem::size_of::<crate::mapdict::MapRef>()
    );
};

crate::mapdict_mixin_access! {
    /// Typed mixin accessors (`typedef.py` `_getusercls` `import_from_mixin`).
    pub static W_COMPLEX_USER_MAPDICT_ACCESS for W_ComplexObjectUser;
}

/// Field offset of `real` within `W_ComplexObject`.
pub const COMPLEX_REAL_OFFSET: usize = std::mem::offset_of!(W_ComplexObject, real);

/// Field offset of `imag` within `W_ComplexObject`.
pub const COMPLEX_IMAG_OFFSET: usize = std::mem::offset_of!(W_ComplexObject, imag);

/// GC type id assigned to `W_ComplexObject` at JitDriver init time.
/// Like `W_FLOAT_GC_TYPE_ID`, held as a constant so the allocation hook
/// can reach it without a back-channel.
pub const W_COMPLEX_GC_TYPE_ID: u32 = 54;
/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for `W_ComplexObject`.
pub static W_COMPLEX_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::with(W_COMPLEX_GC_TYPE_ID);
/// User-subclass complex layout (`typedef.py` `_getusercls`). Unconditional,
/// so its tid sits with the other closed ids (161) ahead of the
/// target-gated tail.
pub const W_COMPLEX_USER_GC_TYPE_ID: u32 = 162;
/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for `W_ComplexObjectUser`.
pub static W_COMPLEX_USER_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::with(W_COMPLEX_USER_GC_TYPE_ID);
pub const W_COMPLEX_USER_OBJECT_SIZE: usize = std::mem::size_of::<W_ComplexObjectUser>();

/// Fixed payload size for `W_ComplexObject`.
pub const W_COMPLEX_OBJECT_SIZE: usize = std::mem::size_of::<W_ComplexObject>();

impl crate::lltype::GcType for W_ComplexObject {
    fn type_id() -> u32 {
        W_COMPLEX_GC_TYPE_ID
    }
    const SIZE: usize = W_COMPLEX_OBJECT_SIZE;
}

impl crate::lltype::GcType for W_ComplexObjectUser {
    #[inline(always)]
    fn type_id() -> u32 {
        W_COMPLEX_USER_GC_TYPE_ID
    }
    const SIZE: usize = W_COMPLEX_USER_OBJECT_SIZE;
}

/// Allocate a new W_ComplexObject on the heap.
///
/// Both arms are `malloc_typed*` clusters `fuse_boxing_alloc` (`model.rs`)
/// rewrites into `new_with_vtable` + payload `setfield_gc`. The
/// `gc_interp::enabled` arm uses [`crate::lltype::malloc_typed_managed`]
/// (no-collect nursery); the `PYRE_GC_INTERP=0` arm is [`newcomplex`].
/// `complexobject.py descr__new__`.
#[inline]
pub fn w_complex_new(real: f64, imag: f64) -> PyObjectRef {
    if crate::gc_interp::enabled() {
        // `GCBase.malloc` / `ExceptionTransformer.gen_exc_check`: a failed
        // collector allocation raises; a second allocator is not a fallback.
        return crate::lltype::malloc_typed_managed(W_ComplexObject {
            ob_header: PyObject {
                ob_type: &COMPLEX_TYPE as *const PyType,
                w_class: get_instantiate(&COMPLEX_TYPE),
            },
            real,
            imag,
        }) as PyObjectRef;
    }
    newcomplex(real, imag)
}

/// `complexobject.py descr__new__`'s `W_ComplexObject(real, imag)`.
///
/// Own graph so `fuse_boxing_alloc` rewrites the `malloc_typed` cluster to
/// `new_with_vtable` + payload `setfield`. Looked inside: a
/// `@dont_look_inside` would residualise the constructor PyPy traces.
#[inline(never)]
pub fn newcomplex(real: f64, imag: f64) -> PyObjectRef {
    crate::lltype::malloc_typed(W_ComplexObject {
        ob_header: PyObject {
            ob_type: &COMPLEX_TYPE as *const PyType,
            w_class: get_instantiate(&COMPLEX_TYPE),
        },
        real,
        imag,
    }) as PyObjectRef
}

/// `complexobject.py complexwprop` fget for `real`: `space.newfloat(realval)`.
///
/// This leaf is the traced read. The type's getset calls `w_float_new`.
#[inline(never)]
pub fn complex_descr_get_real(obj: PyObjectRef) -> PyObjectRef {
    crate::newfloat(unsafe { w_complex_get_real(obj) })
}

/// `complexobject.py complexwprop` fget for `imag`: `space.newfloat(imagval)`.
#[inline(never)]
pub fn complex_descr_get_imag(obj: PyObjectRef) -> PyObjectRef {
    crate::newfloat(unsafe { w_complex_get_imag(obj) })
}

/// Allocate a `W_ComplexObjectUser` for a `complex` subclass instance, on the
/// managed heap so it can be reclaimed. See [`crate::intobject::w_int_subclass_new`]
/// for why the shared constructor cannot be used.
pub fn w_complex_subclass_new(real: f64, imag: f64) -> PyObjectRef {
    let obj = W_ComplexObjectUser {
        base: W_ComplexObject {
            ob_header: PyObject {
                ob_type: &crate::pyobject::COMPLEX_USER_TYPE as *const PyType,
                w_class: get_instantiate(&COMPLEX_TYPE),
            },
            real,
            imag,
        },
        map: std::ptr::null(),
        storage: std::ptr::null_mut(),
    };
    // `allocate_instance` -> `lltype.malloc(STRUCT)`: one managed malloc
    // that the codewriter lowers to `new_with_vtable`.
    crate::lltype::malloc_typed_managed(obj) as PyObjectRef
}

/// Extract the real component from a known W_ComplexObject pointer.
///
/// # Safety
/// `obj` must point to a valid `W_ComplexObject`.
#[inline]
pub unsafe fn w_complex_get_real(obj: PyObjectRef) -> f64 {
    unsafe { (*(obj as *const W_ComplexObject)).real }
}

/// Extract the imaginary component from a known W_ComplexObject pointer.
///
/// # Safety
/// `obj` must point to a valid `W_ComplexObject`.
#[inline]
pub unsafe fn w_complex_get_imag(obj: PyObjectRef) -> f64 {
    unsafe { (*(obj as *const W_ComplexObject)).imag }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `typedef.py _getusercls(W_ComplexObject)`: a subclass instance is
    /// `W_ComplexObjectUser` carrying `COMPLEX_USER_TYPE`.
    #[test]
    fn complex_subclass_instance_carries_user_typeptr() {
        assert_eq!(COMPLEX_REAL_OFFSET, 16);
        assert_eq!(COMPLEX_IMAG_OFFSET, 24);
        let obj = w_complex_subclass_new(1.0, -2.0);
        unsafe {
            assert!(std::ptr::eq(
                (*obj).ob_type,
                &crate::pyobject::COMPLEX_USER_TYPE
            ));
            assert!(crate::pyobject::is_complex(obj));
            assert!(!crate::pyobject::is_exact_type(obj, &COMPLEX_TYPE));
        }
    }

    #[test]
    fn w_complex_new_routes_through_managed_gc_alloc() {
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
        assert!(crate::gc_interp::enabled());

        let obj = w_complex_new(1.5, -2.5);
        assert_eq!(
            LAST_ALLOC.with(|cell| cell.get()),
            (W_COMPLEX_GC_TYPE_ID, W_COMPLEX_OBJECT_SIZE)
        );
        unsafe {
            assert!(crate::pyobject::is_exact_type(obj, &COMPLEX_TYPE));
            assert_eq!(w_complex_get_real(obj), 1.5);
            assert_eq!(w_complex_get_imag(obj), -2.5);
        }
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_object__complexobject.rs"
    ));
}
