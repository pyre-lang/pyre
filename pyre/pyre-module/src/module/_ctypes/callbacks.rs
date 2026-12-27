//! C-callable callback thunks for `_CFuncPtr` instances.

use pyre_object::PyObjectRef;

mod imp {
    use super::PyObjectRef;
    use crate::module::_ctypes::callproc::{CTypeLayout, CallbackThunk, FfiType};
    use crate::module::_ctypes::{callproc, cdata, cfield, funcptr};
    use core::ffi::c_void;
    use majit_rlib::clibffi::{self, LibFFIError, LibFFIErrorKind, UserCallback, UserData, VOIDPP};
    use majit_rlib::rffi::{INT, VOIDP};
    use std::panic::{AssertUnwindSafe, catch_unwind};

    /// Reserved instance-dict key holding the [`W_CallbackPtr`] of a callback.
    const THUNK_KEY: &str = "_thunk";

    /// `_rawffi/callback.py W_CallbackPtr`: the garbage-collected owner of a
    /// callback thunk, and the userdata of its closure.  The instance dict is
    /// its only referrer, so the thunk lives as long as the function does,
    /// resurrection by a subclass `__del__` included.
    ///
    /// The callable and the types are those the thunk was built with
    /// (`_ctypes_alloc_callback`).  `argtypes` and `restype` assigned to the
    /// function later describe calls made through it, not the C caller.
    ///
    /// The closure holds the address of this object, which is therefore
    /// allocated non-moving.
    #[pyre_interpreter::pyre_class("_rawffi.CallbackPtr")]
    #[derive(Default)]
    pub struct W_CallbackPtr {
        w_callable: PyObjectRef,
        /// Tuple of the argument types.
        w_argtypes: PyObjectRef,
        /// The result type, null when the function type declares none.
        w_restype: PyObjectRef,
        /// The string a `c_char_p` / `c_wchar_p` result points to.
        w_result: PyObjectRef,
        flags: i64,
        thunk: *mut CallbackThunk,
        result_width: usize,
    }

    /// `Closure.__del__`: free the closure and its cif.  Dropping the thunk
    /// neither allocates nor calls back into Python.
    ///
    /// # Safety
    /// `obj` must be a GC-dead [`W_CallbackPtr`].
    pub unsafe fn w_callbackptr_dealloc(obj: PyObjectRef) {
        if let Some(this) = W_CallbackPtr::from_obj(obj)
            && !this.thunk.is_null()
        {
            let thunk = std::mem::replace(&mut this.thunk, std::ptr::null_mut());
            unsafe { drop(Box::from_raw(thunk)) };
        }
    }

    pub(super) fn build_thunk(
        obj: PyObjectRef,
        callable: PyObjectRef,
    ) -> Result<Option<usize>, pyre_interpreter::PyError> {
        let _roots = pyre_object::gc_roots::push_roots();
        let obj_slot = pyre_object::gc_roots::pin_roots(&[obj, callable]);
        let current_obj = || pyre_object::gc_roots::shadow_stack_get(obj_slot);
        let argtypes = funcptr::resolve_argtypes(current_obj())?.unwrap_or_default();
        let argtypes_slot = pyre_object::gc_roots::pin_roots(&argtypes);
        let ffi_arg_types = (0..argtypes.len())
            .map(|i| ffi_type_for_arg(pyre_object::gc_roots::shadow_stack_get(argtypes_slot + i)))
            .collect::<Result<Vec<_>, _>>()?;
        let w_argtypes = pyre_object::w_tuple_new(
            (0..argtypes.len())
                .map(|i| pyre_object::gc_roots::shadow_stack_get(argtypes_slot + i))
                .collect(),
        );
        let types_slot = pyre_object::gc_roots::pin_roots(&[w_argtypes]);
        let w_restype = funcptr::restype_obj(current_obj()).unwrap_or(pyre_object::PY_NULL);
        let _ = pyre_object::gc_roots::pin_root(w_restype);
        let restype = funcptr::ret_of(pyre_object::gc_roots::shadow_stack_get(types_slot + 1))
            .map_err(|_| invalid_callback_result_type())?;
        let ffi_res_type = ffi_type_for_ret(&restype)?;
        let result_width = ffi_result_slot_width(&restype);
        let flags = funcptr::funcptr_flags(current_obj());

        let w_thunk = W_CallbackPtr::allocate_stable(W_CallbackPtr {
            flags,
            result_width,
            ..Default::default()
        });
        if w_thunk.is_null() {
            return Err(pyre_interpreter::PyError::memory_error(""));
        }
        let w_thunk = pyre_object::gc_roots::pin_root(w_thunk);
        let thunk = CallbackThunk::new(
            ffi_arg_types,
            ffi_res_type,
            thunk_user_callback,
            w_thunk as isize,
            flags as INT,
        )
        .map_err(map_libffi_error)?;
        let code = thunk.code_ptr();
        let this = W_CallbackPtr::from_obj(w_thunk).expect("allocated as W_CallbackPtr");
        this.thunk = Box::into_raw(Box::new(thunk));
        this.w_callable = pyre_object::gc_roots::shadow_stack_get(obj_slot + 1);
        this.w_argtypes = pyre_object::gc_roots::shadow_stack_get(types_slot);
        this.w_restype = pyre_object::gc_roots::shadow_stack_get(types_slot + 1);
        pyre_object::gc_hook::try_gc_write_barrier_managed(w_thunk.cast());
        funcptr::store_native_owner(current_obj(), THUNK_KEY, w_thunk)?;
        Ok(Some(code))
    }

    fn map_libffi_error(err: LibFFIError) -> pyre_interpreter::PyError {
        match err.kind {
            LibFFIErrorKind::ClosureAlloc => pyre_interpreter::PyError::memory_error(""),
            LibFFIErrorKind::PrepClosure => pyre_interpreter::PyError::runtime_error(format!(
                "ffi_prep_closure failed with {}",
                err.status
            )),
            LibFFIErrorKind::PrepCif | LibFFIErrorKind::PrepCifVar => {
                pyre_interpreter::PyError::runtime_error(format!(
                    "ffi_prep_cif failed with {}",
                    err.status
                ))
            }
        }
    }

    #[pyre_macros::gc_roots]
    fn ffi_type_for_arg(mut at: PyObjectRef) -> Result<FfiType, pyre_interpreter::PyError> {
        if pyre_object::with_roots!(at => funcptr::argtype_is_pointer_kind(at)) {
            return Ok(callproc::ffi_pointer_type());
        }
        if let Some(tc) = cdata::type_code_of(at)
            && let Some(ty) = callproc::ffi_type_from_code(&tc)
        {
            return Ok(ty);
        }
        ffi_type_for_layout(&funcptr::build_layout(at)?)
    }

    fn ffi_type_for_layout(layout: &CTypeLayout) -> Result<FfiType, pyre_interpreter::PyError> {
        layout.to_ffi_type().map_err(|e| match e {
            callproc::CallError::UnknownTypeCode(_) => {
                pyre_interpreter::PyError::type_error("unknown callback argument type")
            }
            other => funcptr::call_error_to_py(other),
        })
    }

    fn ffi_result_width(ret: &funcptr::Ret) -> usize {
        match ret {
            funcptr::Ret::Void => 0,
            funcptr::Ret::Code(code) if code == "g" => clibffi::longdouble_size(),
            funcptr::Ret::Code(code) => cfield::simple_type_size(code).unwrap_or(0),
            funcptr::Ret::Pointer(_) => cfield::pointer_size(),
            funcptr::Ret::Aggregate(_) => 0,
        }
    }

    const FFI_ARG_SIZE: usize = std::mem::size_of::<clibffi::ffi_arg>();

    fn is_float_code(code: &str) -> bool {
        matches!(code, "f" | "d" | "g" | "Zd" | "Zf" | "Zg")
    }

    fn ffi_result_slot_width(ret: &funcptr::Ret) -> usize {
        let width = ffi_result_width(ret);
        match ret {
            funcptr::Ret::Code(code) if !is_float_code(code) => width.max(FFI_ARG_SIZE),
            _ => width,
        }
    }

    fn ffi_result_offset(ret: &funcptr::Ret, n: usize) -> usize {
        if cfg!(target_endian = "big") {
            ffi_result_slot_width(ret).saturating_sub(n)
        } else {
            0
        }
    }

    fn ffi_type_for_ret(ret: &funcptr::Ret) -> Result<FfiType, pyre_interpreter::PyError> {
        match ret {
            funcptr::Ret::Void => Ok(callproc::ffi_void_type()),
            funcptr::Ret::Code(c) => {
                callproc::ffi_type_from_code(c).ok_or_else(invalid_callback_result_type)
            }
            funcptr::Ret::Pointer(_) | funcptr::Ret::Aggregate(_) => {
                Err(invalid_callback_result_type())
            }
        }
    }

    fn invalid_callback_result_type() -> pyre_interpreter::PyError {
        pyre_interpreter::PyError::type_error("invalid result type for callback function")
    }

    unsafe fn thunk_user_callback(args: VOIDPP, result: VOIDP, userdata: *mut UserData) {
        let addarg = unsafe { (*userdata).addarg };
        let result_width = unsafe { (*(addarg as *const W_CallbackPtr)).result_width };
        if result_width != 0 {
            unsafe { std::ptr::write_bytes(result.cast::<u8>(), 0, result_width) };
        }
        let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
            thunk_callback_inner(result, args as *const *const c_void, addarg as PyObjectRef)
        }));
    }

    const _: UserCallback = thunk_user_callback;

    /// The pinned `w_thunk` as its struct.  The collector updates the fields, so
    /// no borrow is held across an allocation.
    fn thunk_ref<'a>(w_thunk: PyObjectRef) -> &'a mut W_CallbackPtr {
        W_CallbackPtr::from_obj(w_thunk).expect("the userdata of a closure is a W_CallbackPtr")
    }

    unsafe fn thunk_callback_inner(
        result: VOIDP,
        args: *const *const c_void,
        w_thunk: PyObjectRef,
    ) {
        let roots = pyre_object::gc_roots::push_roots();
        // The callable can drop the instance dict, the only referrer of the
        // `W_CallbackPtr` whose closure is running, so it stays pinned.
        let slot = roots.pin_roots(&[w_thunk]);
        pyre_interpreter::module::thread::try_enter_thread();
        let w_thunk = roots.get(slot);
        let flags = thunk_ref(w_thunk).flags;
        let use_errno = flags & funcptr::FUNCFLAG_USE_ERRNO != 0;
        let use_last_error = flags & funcptr::FUNCFLAG_USE_LASTERROR != 0;
        let call_result = match decode_args(thunk_ref(w_thunk).w_argtypes, args) {
            Ok(decoded) => {
                callproc::with_callback_errno_preserved(use_errno, use_last_error, || {
                    pyre_interpreter::call::call_function_impl_result(
                        thunk_ref(w_thunk).w_callable,
                        &decoded,
                    )
                })
            }
            Err(error) => Err(error),
        };
        let value = match call_result {
            Ok(value) => value,
            Err(error) => {
                funcptr::ignore_python_callback_exception(error, thunk_ref(w_thunk).w_callable)
            }
        };
        if let Err(mut error) = write_result(w_thunk, value, result) {
            error.write_unraisable_with_traceback(
                pyre_object::w_none(),
                rustpython_wtf8::Wtf8::new("while converting result of ctypes callback function"),
                pyre_object::PY_NULL,
                true,
                rustpython_wtf8::Wtf8::new(""),
            );
        }
    }

    fn decode_args(
        w_argtypes: PyObjectRef,
        args: *const *const c_void,
    ) -> Result<Vec<PyObjectRef>, pyre_interpreter::PyError> {
        let argtypes_slot = pyre_object::gc_roots::pin_roots(&[w_argtypes]);
        let count = unsafe { pyre_object::w_tuple_len(w_argtypes) };
        let mut decoded_slots = Vec::with_capacity(count);
        for i in 0..count {
            let w_argtypes = pyre_object::gc_roots::shadow_stack_get(argtypes_slot);
            let at = unsafe { pyre_object::w_tuple_getitem(w_argtypes, i as i64) }
                .expect("an index below the length");
            let p = unsafe { *args.add(i) };
            {
                let value = decode_arg(at, p)?;
                decoded_slots.push(pyre_object::gc_roots::shadow_stack_len());
                let _ = pyre_object::gc_roots::pin_root(value);
            }
        }
        Ok(decoded_slots
            .into_iter()
            .map(pyre_object::gc_roots::shadow_stack_get)
            .collect())
    }

    fn decode_arg(
        at: PyObjectRef,
        p: *const c_void,
    ) -> Result<PyObjectRef, pyre_interpreter::PyError> {
        let at_slot = pyre_object::gc_roots::pin_roots(&[at]);
        if funcptr::is_funcptr_type(pyre_object::gc_roots::shadow_stack_get(at_slot)) {
            let address = unsafe { *(p as *const usize) };
            let inst = pyre_interpreter::call::type_call_instantiate(
                pyre_object::gc_roots::shadow_stack_get(at_slot),
                &[],
            )?;
            let inst_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(inst);
            funcptr::store_funcptr_addr(
                pyre_object::gc_roots::shadow_stack_get(inst_slot),
                address,
            )?;
            return Ok(pyre_object::gc_roots::shadow_stack_get(inst_slot));
        }
        if let Some(tc) = cdata::type_code_of(pyre_object::gc_roots::shadow_stack_get(at_slot))
            && !funcptr::is_simple_subclass(pyre_object::gc_roots::shadow_stack_get(at_slot))
        {
            if tc == "O" {
                let num = unsafe { *(p as *const usize) };
                if num == 0 {
                    // `O_get` on a NULL word.
                    return Err(pyre_interpreter::PyError::value_error("PyObject is NULL"));
                }
                return Ok(cdata::pyobj_container_get(num).unwrap_or_else(pyre_object::w_none));
            }
            return Ok(cdata::decoded_to_pyobject(unsafe {
                cfield::callback_arg_value(Some(&tc), p)
            }));
        }
        if let Some(size) = cdata::ctype_size_of(pyre_object::gc_roots::shadow_stack_get(at_slot)) {
            let inst = pyre_interpreter::call::type_call_instantiate(
                pyre_object::gc_roots::shadow_stack_get(at_slot),
                &[],
            )?;
            let inst_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(inst);
            let bytes = unsafe { cfield::borrow_memory(p.cast::<u8>(), size) };
            cdata::cdata_write(pyre_object::gc_roots::shadow_stack_get(inst_slot), 0, bytes);
            return Ok(pyre_object::gc_roots::shadow_stack_get(inst_slot));
        }
        Err(pyre_interpreter::PyError::type_error(
            "cannot build parameter",
        ))
    }

    fn write_result(
        mut w_thunk: PyObjectRef,
        mut value: PyObjectRef,
        result: *mut c_void,
    ) -> Result<(), pyre_interpreter::PyError> {
        let ret = pyre_object::with_roots!(w_thunk, value => {
            funcptr::ret_of(thunk_ref(w_thunk).w_restype)
        });
        match ret? {
            funcptr::Ret::Void => Ok(()),
            funcptr::Ret::Code(c) => {
                let copy = pyre_object::with_roots!(w_thunk, value => {
                    cdata::null_terminated_copy(&c, value)
                });
                let bytes = if let Some(w_string) = copy {
                    thunk_ref(w_thunk).w_result = w_string;
                    pyre_object::gc_hook::try_gc_write_barrier_managed(w_thunk.cast());
                    cdata::encode_string_address(&c, w_string, false)?
                } else {
                    cdata::encode_value(&c, value)?
                };
                let ret = funcptr::Ret::Code(c);
                let n = bytes.len().min(ffi_result_width(&ret));
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        bytes.as_ptr(),
                        result.cast::<u8>().add(ffi_result_offset(&ret, n)),
                        n,
                    );
                }
                Ok(())
            }
            funcptr::Ret::Pointer(_) | funcptr::Ret::Aggregate(_) => {
                Err(invalid_callback_result_type())
            }
        }
    }
}

/// Build a C-callable thunk that calls `callable` for the `CFuncPtr` instance
/// `obj` and return its code address.
pub(super) fn build_thunk(
    obj: PyObjectRef,
    callable: PyObjectRef,
) -> Result<Option<usize>, pyre_interpreter::PyError> {
    imp::build_thunk(obj, callable)
}

pub(super) use imp::{W_CallbackPtr, w_callbackptr_dealloc};
