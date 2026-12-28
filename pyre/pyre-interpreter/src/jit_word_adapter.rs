//! Word conversions for generated residual-call adapters.
//!
//! A generated adapter takes one register per calldescr argument (`i64`, or
//! `f64` for a float argument), converts each to the callee's parameter type,
//! calls the callee, and converts the result back to one register. Type
//! inference picks the conversion from the callee's own signature, so the
//! generator never spells a Rust type.

use core::ptr::NonNull;

pub trait JitWordArg: Sized {
    type Reg: Copy;
    /// Rebuild `Self` from a residual register word.
    ///
    /// # Safety
    /// `reg` must be a valid residual value of `Self`. For `&T` / `&mut T`,
    /// `reg` must be a valid, aligned pointer to `T` for `'a`; `&mut`
    /// additionally requires exclusive access.
    unsafe fn from_reg(reg: Self::Reg) -> Self;
}

pub trait JitWordRet {
    type Reg: Copy;
    fn into_reg(self) -> Self::Reg;
}

/// A one-word GC handle temporarily rebuilt for a generated fnaddr adapter.
/// Cell-ABI adapters use this to write the possibly-forwarded final word back
/// without knowing the handle's representation.
pub trait JitWordHandle: JitWordArg<Reg = i64> {
    fn handle_word(&self) -> i64;
}

macro_rules! word_int {
    ($($t:ty),* $(,)?) => {
        $(
            impl JitWordArg for $t {
                type Reg = i64;
                /// # Safety
                /// Any `i64` bit pattern truncates to this integer type.
                unsafe fn from_reg(reg: Self::Reg) -> Self {
                    reg as $t
                }
            }
            impl JitWordRet for $t {
                type Reg = i64;
                fn into_reg(self) -> Self::Reg {
                    self as i64
                }
            }
        )*
    };
}

word_int!(i8, i16, i32, i64, isize, u8, u16, u32, u64, usize);

impl JitWordArg for bool {
    type Reg = i64;
    /// # Safety
    /// A zero register is `false`; any other bit pattern is `true`.
    unsafe fn from_reg(reg: Self::Reg) -> Self {
        reg != 0
    }
}

impl JitWordRet for bool {
    type Reg = i64;
    fn into_reg(self) -> Self::Reg {
        self as i64
    }
}

impl JitWordArg for char {
    type Reg = i64;
    /// # Safety
    /// A non-scalar `u32` truncates to `NUL`.
    unsafe fn from_reg(reg: Self::Reg) -> Self {
        char::from_u32(reg as u32).unwrap_or('\0')
    }
}

impl JitWordRet for char {
    type Reg = i64;
    fn into_reg(self) -> Self::Reg {
        self as i64
    }
}

impl<T> JitWordArg for *const T {
    type Reg = i64;
    /// # Safety
    /// The register is reinterpreted as an address; it need not be valid.
    unsafe fn from_reg(reg: Self::Reg) -> Self {
        reg as usize as *const T
    }
}

impl<T> JitWordRet for *const T {
    type Reg = i64;
    fn into_reg(self) -> Self::Reg {
        self as usize as i64
    }
}

impl<T> JitWordArg for *mut T {
    type Reg = i64;
    /// # Safety
    /// The register is reinterpreted as an address; it need not be valid.
    unsafe fn from_reg(reg: Self::Reg) -> Self {
        reg as usize as *mut T
    }
}

impl<T> JitWordRet for *mut T {
    type Reg = i64;
    fn into_reg(self) -> Self::Reg {
        self as usize as i64
    }
}

impl<T> JitWordArg for NonNull<T> {
    type Reg = i64;
    /// # Safety
    /// `reg` must be a non-null address; a zero register panics.
    unsafe fn from_reg(reg: Self::Reg) -> Self {
        NonNull::new(reg as usize as *mut T).expect("null NonNull residual argument")
    }
}

impl<T> JitWordRet for NonNull<T> {
    type Reg = i64;
    fn into_reg(self) -> Self::Reg {
        self.as_ptr() as usize as i64
    }
}

impl<T> JitWordArg for Option<NonNull<T>> {
    type Reg = i64;
    /// # Safety
    /// A zero register is `None`; any other bit pattern is `Some`.
    unsafe fn from_reg(reg: Self::Reg) -> Self {
        NonNull::new(reg as usize as *mut T)
    }
}

impl<T> JitWordRet for Option<NonNull<T>> {
    type Reg = i64;
    fn into_reg(self) -> Self::Reg {
        self.map_or(0, |p| p.as_ptr() as usize as i64)
    }
}

/// The translated graph carries `Option<*const T>` as the payload pointer, so
/// the null word is `None` and `Some(null)` has no word of its own.
impl<T: Sized> JitWordArg for Option<*const T> {
    type Reg = i64;
    /// # Safety
    /// A zero register is `None`; any other bit pattern is `Some`.
    unsafe fn from_reg(reg: Self::Reg) -> Self {
        let p = reg as usize as *const T;
        if p.is_null() { None } else { Some(p) }
    }
}

impl<T: Sized> JitWordRet for Option<*const T> {
    type Reg = i64;
    fn into_reg(self) -> Self::Reg {
        self.map_or(0, |p| {
            debug_assert!(!p.is_null(), "Some(null) has no residual word");
            p as usize as i64
        })
    }
}

/// The translated graph carries `Option<*mut T>` as the payload pointer, so
/// the null word is `None` and `Some(null)` has no word of its own.
impl<T: Sized> JitWordArg for Option<*mut T> {
    type Reg = i64;
    /// # Safety
    /// A zero register is `None`; any other bit pattern is `Some`.
    unsafe fn from_reg(reg: Self::Reg) -> Self {
        let p = reg as usize as *mut T;
        if p.is_null() { None } else { Some(p) }
    }
}

impl<T: Sized> JitWordRet for Option<*mut T> {
    type Reg = i64;
    fn into_reg(self) -> Self::Reg {
        self.map_or(0, |p| {
            debug_assert!(!p.is_null(), "Some(null) has no residual word");
            p as usize as i64
        })
    }
}

/// `RustVecRepr` represents an owned vector by the address of its native
/// three-word header. Transfer ownership to that raw header; generated
/// field transfers and `ll_vec_free_*` use the same native layout.
impl<T> JitWordRet for Vec<T> {
    type Reg = i64;
    fn into_reg(self) -> Self::Reg {
        Box::into_raw(Box::new(self)) as usize as i64
    }
}

/// Rebuild a shared reference from a residual register.
impl<'a, T: Sized> JitWordArg for &'a T {
    type Reg = i64;
    /// # Safety
    /// `reg` must be a valid, aligned pointer to `T` for `'a`.
    unsafe fn from_reg(reg: Self::Reg) -> Self {
        unsafe { &*(reg as usize as *const T) }
    }
}

/// Rebuild a unique reference from a residual register.
impl<'a, T: Sized> JitWordArg for &'a mut T {
    type Reg = i64;
    /// # Safety
    /// `reg` must be a valid, aligned pointer to `T` for `'a`, and the
    /// caller must hold exclusive access for `'a`.
    unsafe fn from_reg(reg: Self::Reg) -> Self {
        unsafe { &mut *(reg as usize as *mut T) }
    }
}

/// rustc niches `Option<&T>` as the pointer; null is `None`.
impl<'a, T: Sized> JitWordArg for Option<&'a T> {
    type Reg = i64;
    /// # Safety
    /// A zero register is `None`. A nonzero `reg` must be a valid, aligned
    /// pointer to `T` for `'a`.
    unsafe fn from_reg(reg: Self::Reg) -> Self {
        if reg == 0 {
            None
        } else {
            Some(unsafe { &*(reg as usize as *const T) })
        }
    }
}

/// rustc niches `Option<&mut T>` as the pointer; null is `None`.
impl<'a, T: Sized> JitWordArg for Option<&'a mut T> {
    type Reg = i64;
    /// # Safety
    /// A zero register is `None`. A nonzero `reg` must be a valid, aligned
    /// pointer to `T` for `'a`, and the caller must hold exclusive access
    /// for `'a`.
    unsafe fn from_reg(reg: Self::Reg) -> Self {
        if reg == 0 {
            None
        } else {
            Some(unsafe { &mut *(reg as usize as *mut T) })
        }
    }
}

impl<'a, T: Sized> JitWordRet for &'a T {
    type Reg = i64;
    fn into_reg(self) -> Self::Reg {
        self as *const T as usize as i64
    }
}

impl<'a, T: Sized> JitWordRet for &'a mut T {
    type Reg = i64;
    fn into_reg(self) -> Self::Reg {
        self as *mut T as usize as i64
    }
}

impl JitWordArg for f64 {
    type Reg = f64;
    /// # Safety
    /// Every `f64` register is a valid `f64`.
    unsafe fn from_reg(reg: Self::Reg) -> Self {
        reg
    }
}

impl JitWordRet for f64 {
    type Reg = f64;
    fn into_reg(self) -> Self::Reg {
        self
    }
}

impl JitWordRet for () {
    type Reg = ();
    fn into_reg(self) -> Self::Reg {}
}

/// Rebuild a function pointer from one int register word.
///
/// `history.py` `getkind`: an `lltype.Ptr` whose `TO._gckind == 'raw'`
/// is `"int"`; a function pointer `Ptr(FuncType)` is raw, so it is one
/// int word. Generated adapters infer `F` from the callee signature,
/// including HRTB `for<'a> fn(&'a T) -> R`.
///
/// # Safety
/// `reg` must be a function address of type `F`.
#[inline(always)]
pub unsafe fn fnptr_from_reg<F>(reg: i64) -> F {
    const {
        assert!(core::mem::size_of::<F>() == core::mem::size_of::<usize>());
    }
    unsafe { core::mem::transmute_copy(&(reg as usize)) }
}

/// Pack a function pointer as one int register word.
#[inline(always)]
pub fn fnptr_into_reg<F: Copy>(f: F) -> i64 {
    const {
        assert!(core::mem::size_of::<F>() == core::mem::size_of::<usize>());
    }
    unsafe { core::mem::transmute_copy::<F, usize>(&f) as i64 }
}

/// `PyError` is `#[repr(transparent)]` over `NonNull<PyObject>`: one word.
impl JitWordRet for crate::PyError {
    type Reg = i64;

    fn into_reg(self) -> Self::Reg {
        self.0.as_ptr() as usize as i64
    }
}

/// `annmodel.SomeInstance` with `can_be_None`: the carrier is a value,
/// and None is the null pointer (`rclass.InstanceRepr.convert_const`).
impl JitWordRet for Option<crate::PyError> {
    type Reg = i64;

    fn into_reg(self) -> Self::Reg {
        self.map_or(0, JitWordRet::into_reg)
    }
}

/// The residual word is `last_exc_value`: a `PyErrorObject *` or a
/// `W_BaseException *`. `error_carrier_edges` `land_from_exc_object`
/// rebuilds the carrier (`exceptiontransform.py` `except OperationError
/// as e`). Reading the word as `&*(word as *const PyError)` would take a
/// `W`'s `ob_type` for the handle, and a bare `from_raw` on a `W` would
/// load `PyErrorObject.fmt_code` off the instance layout.
///
/// Wrap only a live application exception. An unstamped carrier (class
/// word not `PYERROR_TYPE`) stays `from_raw`: `from_exc_cell` would treat
/// it as a `W` and wrap it again.
impl JitWordArg for crate::PyError {
    type Reg = i64;

    unsafe fn from_reg(reg: Self::Reg) -> Self {
        let obj = reg as usize as pyre_object::PyObjectRef;
        if !obj.is_null()
            && unsafe { pyre_object::is_exception(obj) }
            && !crate::error::is_pyerror_object(obj)
        {
            unsafe { crate::error::PyError::from_exc_object(obj) }
        } else {
            crate::error::PyError::from_raw(obj)
        }
    }
}

impl JitWordHandle for crate::PyError {
    fn handle_word(&self) -> i64 {
        self.0.as_ptr() as usize as i64
    }
}

impl majit_ir::helper_fnaddr::ResidualHandleWord for crate::PyError {}

/// The calldescr marks the call can-raise; `GUARD_NO_EXCEPTION` tells a
/// published error from a zero result — same contract as
/// `is_true_lookup_jit_abi`.
impl<T> JitWordRet for Result<T, crate::PyError>
where
    T: JitWordRet,
    T::Reg: Default,
{
    type Reg = T::Reg;
    fn into_reg(self) -> Self::Reg {
        self.map_or_else(
            |e| {
                crate::runtime_ops::jit_publish_residual_error(e);
                T::Reg::default()
            },
            JitWordRet::into_reg,
        )
    }
}

/// Copy a one-word-item GcArray into a local `Vec<T>`.
///
/// A residual `&[T]` of machine-word `T` arrives as one Ref word: the
/// length-headed array `emit_object_vec_gcarray_value` materializes via
/// `gcarray_from_pyobject_vec` (`ItemsBlock` / `ITEMS_BLOCK_LEN_OFFSET` /
/// `ITEMS_BLOCK_ITEMS_OFFSET`). A sub-slice is a fresh array
/// (`try_lower_object_vec_shared_subslice` → `rtype_getslice` /
/// `ll_listslice_startonly`), not an interior pointer plus a separate
/// length.
///
/// The callee may collect, a nursery array can move, and a native
/// caller's slice is non-moving memory; the copy gives the callee the
/// same contract a native caller gives.
///
/// A null word is empty: `gcarray_from_pyobject_vec_jit_abi` returns
/// null for a null vec pointer, and `gcarray_len` reads that as 0.
pub unsafe fn gcarray_copy_items<T: Copy>(word: i64) -> Vec<T> {
    let array = word as usize as *const pyre_object::GcTypedArray;
    let len = pyre_object::gcarray_len(array);
    if len == 0 {
        return Vec::new();
    }
    // SAFETY: `len != 0` so the word is a live `ItemsBlock` / `GcTypedArray`;
    // items start at `ITEMS_BLOCK_ITEMS_OFFSET` and are `len` words of `T`.
    let items = (array as *const u8)
        .add(pyre_object::ITEMS_BLOCK_ITEMS_OFFSET)
        .cast::<T>();
    core::slice::from_raw_parts(items, len).to_vec()
}

#[cfg(test)]
mod tests {
    use super::{JitWordArg, JitWordRet};
    use core::ptr::NonNull;

    #[test]
    fn owned_vec_result_transfers_all_native_header_words() {
        let mut original = Vec::with_capacity(7);
        original.extend([11usize, 23, 47]);
        let items = original.as_ptr();
        let capacity = original.capacity();
        let word = original.into_reg();
        let result = unsafe { Box::from_raw(word as usize as *mut Vec<usize>) };
        assert_eq!(result.as_ptr(), items);
        assert_eq!(result.capacity(), capacity);
        assert_eq!(&**result, &[11, 23, 47]);
    }

    #[test]
    fn i64_round_trip() {
        assert_eq!(unsafe { i64::from_reg(42) }, 42);
        assert_eq!(42i64.into_reg(), 42);
    }

    #[test]
    fn bool_round_trip() {
        assert!(unsafe { bool::from_reg(1) });
        assert!(!unsafe { bool::from_reg(0) });
        assert_eq!(true.into_reg(), 1);
        assert_eq!(false.into_reg(), 0);
    }

    #[test]
    fn option_nonnull_some_and_none() {
        let ptr = NonNull::<u8>::new(0x1000 as *mut u8).expect("nonzero");
        assert_eq!(
            unsafe { Option::<NonNull<u8>>::from_reg(ptr.as_ptr() as usize as i64) },
            Some(ptr)
        );
        assert_eq!(Some(ptr).into_reg(), ptr.as_ptr() as usize as i64);
        assert_eq!(unsafe { Option::<NonNull<u8>>::from_reg(0) }, None);
        assert_eq!((None::<NonNull<u8>>).into_reg(), 0);
    }

    #[test]
    fn option_raw_ptr_some_and_none() {
        let p = 0x1000 as *mut u8;
        assert_eq!(
            unsafe { Option::<*mut u8>::from_reg(p as usize as i64) },
            Some(p)
        );
        assert_eq!(Some(p).into_reg(), p as usize as i64);
        assert_eq!(unsafe { Option::<*mut u8>::from_reg(0) }, None);
        assert_eq!((None::<*mut u8>).into_reg(), 0);
        let c = 0x1000 as *const u8;
        assert_eq!(
            unsafe { Option::<*const u8>::from_reg(c as usize as i64) },
            Some(c)
        );
        assert_eq!(Some(c).into_reg(), c as usize as i64);
        assert_eq!(unsafe { Option::<*const u8>::from_reg(0) }, None);
    }

    /// Reconstructing `&u8` requires `unsafe`; `reg` must be a valid
    /// aligned pointer. This does not reconstruct a null register.
    #[test]
    fn shared_ref_from_reg_requires_unsafe() {
        let value = 7u8;
        let got: &u8 =
            unsafe { <&u8 as JitWordArg>::from_reg(&value as *const u8 as usize as i64) };
        assert_eq!(*got, 7);
    }

    #[test]
    fn result_ok_i64() {
        let value: Result<i64, crate::PyError> = Ok(7);
        assert_eq!(value.into_reg(), 7);
    }

    #[test]
    fn optional_error_residual_returns_the_value_without_raising() {
        assert_eq!(None::<crate::PyError>.into_reg(), 0);
        let err = crate::PyError::type_error("optional residual value");
        let word = err.0.as_ptr() as usize as i64;
        let previous = majit_metainterp::blackhole::BH_LAST_EXC_VALUE.with(|cell| cell.get());
        assert_eq!(Some(err).into_reg(), word);
        assert_eq!(
            majit_metainterp::blackhole::BH_LAST_EXC_VALUE.with(|cell| cell.get()),
            previous
        );
        crate::call::set_call_error(crate::PyError::from_raw(word as _));
        let addr = crate::residual_word_addr!(fn 0, crate::call::take_call_error);
        let take: extern "C" fn() -> i64 = unsafe { std::mem::transmute(addr) };
        assert_eq!(take(), word);
        assert_eq!(take(), 0);
    }

    #[test]
    fn pyerror_handle_arg_is_the_word() {
        let err = crate::PyError::type_error("x");
        let word = err.0.as_ptr() as usize as i64;
        fn object_of(e: &mut crate::PyError) -> i64 {
            e.0.as_ptr() as usize as i64
        }
        // `err` keeps the non-null PyError object alive while its handle is rebuilt.
        assert_eq!(object_of(&mut unsafe { JitWordArg::from_reg(word) }), word);
    }

    #[test]
    fn pyerror_from_reg_wraps_a_w_baseexception() {
        crate::typedef::init_typeobjects();
        let roots = pyre_object::gc_roots::push_roots();
        let w = pyre_object::interp_exceptions::w_exception_new_empty(
            pyre_object::interp_exceptions::ExcKind::StopIteration,
        );
        let slot = roots.pin_roots(&[w]);
        let w = roots.get(slot);
        let mut err: crate::PyError = unsafe { JitWordArg::from_reg(w as usize as i64) };
        assert!(crate::error::is_pyerror_object(err.0.as_ptr()));
        assert_ne!(err.0.as_ptr() as usize, w as usize);
        let value = err.to_exc_object();
        assert_eq!(value, w);
    }
}
