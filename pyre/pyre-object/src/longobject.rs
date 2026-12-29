//! W_LongObject -- arbitrary-precision integer backed by RPython `rbigint`.
//!
//! Used when i64 overflow is detected in `W_IntObject` arithmetic.
//! The JIT may specialize bigint operations by reading immutable `value`
//! payloads, calling pure raw-payload helpers, and boxing the resulting payload
//! with the same `W_LongObject` layout.

use majit_rlib::rbigint::RBigInt as BigInt;

use crate::pyobject::*;

/// Arbitrary-precision integer object.
///
/// Layout: `[ob_type: *const PyType | value: *mut RBigInt]`
/// The `value` pointer references an immutable `rbigint` payload, usually
/// GC-managed and occasionally leaked via `malloc_raw` before GC init.
#[repr(C)]
#[majit_macros::jit_immutable_fields("value")]
pub struct W_LongObject {
    pub ob_header: PyObject,
    pub value: *mut BigInt,
}

// Safety: RBigInt is Send+Sync and W_LongObject only stores a raw pointer
// that is effectively owned.
unsafe impl Send for W_LongObject {}
unsafe impl Sync for W_LongObject {}

/// `typedef.py` `_getusercls(W_LongObject)`. The base payload stays at
/// offset 0, including the immutable `value` pointer; `MapdictStorageMixin`
/// contributes `map` and `storage`.
#[repr(C)]
pub struct W_LongObjectUser {
    pub base: W_LongObject,
    pub map: crate::mapdict::MapRef,
    pub storage: *mut crate::object_array::ItemsBlock,
}

const _: () = {
    assert!(
        std::mem::offset_of!(W_LongObjectUser, storage)
            == std::mem::offset_of!(W_LongObjectUser, map)
                + std::mem::size_of::<crate::mapdict::MapRef>()
    );
};

crate::mapdict_mixin_access! {
    /// Typed mixin accessors (`typedef.py` `_getusercls` `import_from_mixin`).
    pub static W_LONG_USER_MAPDICT_ACCESS for W_LongObjectUser;
}

/// User-subclass big-int layout. Appended after the closed ids, ahead of
/// the target-gated tail (`build_gc`).
pub const W_LONG_USER_GC_TYPE_ID: u32 = 199;
/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for `W_LongObjectUser`.
pub static W_LONG_USER_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::with(W_LONG_USER_GC_TYPE_ID);
pub const W_LONG_USER_OBJECT_SIZE: usize = std::mem::size_of::<W_LongObjectUser>();

impl crate::lltype::GcType for W_LongObjectUser {
    #[inline(always)]
    fn type_id() -> u32 {
        W_LONG_USER_GC_TYPE_ID
    }
    const SIZE: usize = W_LONG_USER_OBJECT_SIZE;
}

/// Field offset of `value` within `W_LongObject`, for potential JIT field access.
pub const LONG_VALUE_OFFSET: usize = std::mem::offset_of!(W_LongObject, value);

/// GC type id assigned to `W_LongObject` at JitDriver init time.
pub const W_LONG_GC_TYPE_ID: u32 = 35;
/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for `W_LongObject`.
pub static W_LONG_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::with(W_LONG_GC_TYPE_ID);

/// Fixed payload size (`framework.py:811`).
pub const W_LONG_OBJECT_SIZE: usize = std::mem::size_of::<W_LongObject>();

impl crate::lltype::GcType for W_LongObject {
    fn type_id() -> u32 {
        W_LONG_GC_TYPE_ID
    }
    const SIZE: usize = W_LONG_OBJECT_SIZE;
}

/// Payload size of a raw `rbigint` GC object.
pub const BIGINT_PAYLOAD_SIZE: usize = majit_rlib::rbigint::RBIGINT_PAYLOAD_SIZE;

/// Payload size and traced-field offsets of the `tuple2` of two rbigints.
pub const BIGINT_PAIR_SIZE: usize = majit_rlib::rbigint::RBIGINT_PAIR_SIZE;
pub const BIGINT_PAIR_ITEM0_OFFSET: usize = majit_rlib::rbigint::RBIGINT_PAIR_ITEM0_OFFSET;
pub const BIGINT_PAIR_ITEM1_OFFSET: usize = majit_rlib::rbigint::RBIGINT_PAIR_ITEM1_OFFSET;

/// Same GC-reference result ABI as [`majit_rlib::rbigint::JitBigIntResult`], for the `tuple2` a
/// two-result elidable returns.
#[cfg(not(target_arch = "wasm32"))]
pub type JitBigIntPairResult = *mut majit_rlib::rbigint::RBigIntPair;
#[cfg(target_arch = "wasm32")]
pub type JitBigIntPairResult = i64;

#[cfg(not(target_arch = "wasm32"))]
#[inline]
pub fn encode_jit_bigint_pair_result(
    value: *mut majit_rlib::rbigint::RBigIntPair,
) -> JitBigIntPairResult {
    value
}

#[cfg(target_arch = "wasm32")]
#[inline]
pub fn encode_jit_bigint_pair_result(
    value: *mut majit_rlib::rbigint::RBigIntPair,
) -> JitBigIntPairResult {
    value as usize as i64
}

/// Record the GC type id registered for the `tuple2` of two rbigints (called
/// once from `pyre-jit::eval` after `gc.register_type`).
pub fn set_bigint_pair_gc_type_id(id: u32) {
    majit_rlib::rbigint::set_rbigint_pair_gc_type_id(id);
}

/// Allocate the `tuple2` owning both halves of a divmod result.
#[inline]
pub fn alloc_bigint_pair_nursery_collecting(
    item0: BigInt,
    item1: BigInt,
) -> *mut majit_rlib::rbigint::RBigIntPair {
    majit_rlib::rbigint::alloc_rbigint_pair_nursery_collecting(item0, item1)
}

/// Allocate the `tuple2` while keeping an already-allocated item1 payload.
#[inline]
pub fn alloc_bigint_pair_item1_alias_nursery_collecting(
    item0: BigInt,
    item1: *mut BigInt,
) -> *mut majit_rlib::rbigint::RBigIntPair {
    majit_rlib::rbigint::alloc_rbigint_pair_item1_alias_nursery_collecting(item0, item1)
}

// GC type id for the raw `rbigint` payload is published at JitDriver init by
// `set_bigint_gc_type_id`. It remains 0 until then, in which case the alloc
// helpers fall back to leaked raw allocations in bare tests/pre-init bootstrap.

/// Record the GC type id registered for the `rbigint` payload (called once from
/// `pyre-jit::eval` after `gc.register_type`).
pub fn set_bigint_gc_type_id(id: u32) {
    majit_rlib::rbigint::set_rbigint_gc_type_id(id);
}

/// Reads the runtime-assigned rbigint type id (set once at init by
/// [`set_bigint_gc_type_id`]); the value is not a build-time constant, so the
/// JIT residualises the read instead of tracing into it (`@dont_look_inside`).
#[majit_macros::dont_look_inside]
pub fn bigint_gc_type_id() -> u32 {
    majit_rlib::rbigint::rbigint_gc_type_id()
}

/// Allocate `value` as a GC-managed `rbigint` in the nursery (no-collect host
/// path). The caller must immediately store the result into a traced owner:
/// `w_long_new` uses a non-collecting old-gen wrapper allocation plus a
/// creation barrier, while JIT `*_raw` helpers flow straight into the boxing
/// `NewWithVtable`. Falls back to leaked `malloc_raw` when no GC hook is
/// installed (bare unit tests, where the result is never traced).
#[inline]
pub fn alloc_bigint_nursery(value: BigInt) -> *mut BigInt {
    majit_rlib::rbigint::alloc_rbigint_nursery(value)
}

/// Allocate `value` as a GC-managed `rbigint` through the collecting nursery.
/// a minor collection fires when the nursery is full (reclaiming dead bigints)
/// instead of spilling to old-gen unbounded. Only for the elidable bigint
/// payload helpers (`jit_bigint_*`), which the walker emits as a residual
/// `CallR` whose gcmap roots the trace's live set, and which read both operand
/// payloads into a local sum before allocating — so nothing unrooted is held
/// across the embedded minor cycle. Falls back to the no-collect path when no
/// collecting hook is installed (other backends), then to `malloc_raw`.
/// The result's digits are an ordinary nursery `GcArray(Signed)`, so their bytes
/// already participate in nursery pressure; no foreign/external-memory charge
/// is needed.
#[inline]
pub fn alloc_bigint_nursery_collecting(value: BigInt) -> *mut BigInt {
    majit_rlib::rbigint::alloc_rbigint_nursery_collecting(value)
}

/// Allocate `value` as a GC-managed `rbigint` at a stable (old-gen, non-moving)
/// address for callers that must retain a raw payload pointer across a
/// potentially collecting operation. Falls back to the leaked `malloc_raw`
/// pre-init.
#[inline]
pub fn alloc_bigint_stable(value: BigInt) -> *mut BigInt {
    majit_rlib::rbigint::alloc_rbigint_stable(value)
}

/// Wrap an already heap-allocated `*mut BigInt` in a fresh W_LongObject
/// without copying the payload — the wrapper just stores `value`, it does not
/// take exclusive ownership. Pure-call CSE of the elidable `rbigint` helpers
/// can fold two ops to the same `*mut BigInt`, so one payload may back more
/// than one wrapper; that is sound because payloads are immutable after
/// initialization and every wrapper/trace op treats the payload as a GC ref.
pub fn w_long_from_raw(value: *mut BigInt) -> PyObjectRef {
    // W_LongObject shares the `int` type with W_IntObject — the two only
    // differ in their storage layout, not their Python-level identity
    // (PyPy does the same via W_AbstractIntObject's typedef). Wire
    // `w_class` to INT_TYPE.instantiate so `type(x) is int` and
    // `isinstance(x, int)` both hold for long integers.
    // PyPy's `W_LongObject.__init__` stores only `num`; the allocation itself
    // is introduced later by `rclass.py`/`rbuiltin.py`.  Keep the Rust host's
    // non-moving requirement inside the malloc implementation rather than
    // spelling its allocator branch and aggregate copy in this constructor.
    // `fuse_boxing_alloc` recognizes this GC-flavoured malloc boundary and
    // restores the translated `NewWithVtable` plus ordinary field writes.
    // The wrapper malloc is the single allocation after the payload is
    // already a GC object; `gct_fv_gc_malloc` would push `num` as a livevar
    // here, but a no-collect old-gen bump does not move it. A registry root
    // (`gc_add_root` / owner-root) on this path is not that livevar.
    crate::lltype::malloc_typed_stable(W_LongObject {
        ob_header: PyObject {
            ob_type: &LONG_TYPE as *const PyType,
            w_class: get_instantiate(&INT_TYPE),
        },
        value,
    }) as PyObjectRef
}

/// Subclass wrapper for a big `int` (`intobject.py` `_new_int` →
/// `space.allocate_instance(W_LongObject, w_inttype)`). The layout is
/// `typedef.py` `_getusercls`: `W_LongObjectUser` shares the immutable
/// rbigint pointer and adds mapdict storage. Same
/// `malloc_typed_managed` / `NewWithVtable` shape as
/// [`crate::intobject::w_int_subclass_new`]. Exact big ints stay on
/// [`w_long_from_raw`].
#[inline(never)]
pub fn w_long_subclass_from_raw(value: *mut BigInt) -> PyObjectRef {
    crate::lltype::malloc_typed_managed(W_LongObjectUser {
        base: W_LongObject {
            ob_header: PyObject {
                ob_type: &LONG_USER_TYPE as *const PyType,
                w_class: get_instantiate(&INT_TYPE),
            },
            value,
        },
        map: std::ptr::null(),
        storage: std::ptr::null_mut(),
    }) as PyObjectRef
}

/// Allocate a new W_LongObject on the heap from a `BigInt` value. The bigint
/// payload is a fresh nursery object, matching RPython's ordinary GC
/// allocation. The wrapper itself is born in non-moving old-gen and its
/// creation barrier records the old→young `LONG_VALUE_OFFSET` edge. The
/// collecting payload malloc roots the handle's `_digits` slot
/// (`alloc_fast_nursery_collecting_typed_rooted`); the wrapper malloc does
/// not collect, so the returned payload pointer needs no second registry.
///
/// `#[dont_look_inside]` (`@jit.dont_look_inside`, `rlib/jit.py`): the body
/// delegates through `alloc_bigint_nursery_collecting -> *mut BigInt`, so
/// tracing into it leaks the raw `BigInt` pointee into the return model and
/// unifies against the `w_int_new` fast path as `PyObject ∪ BigInt`.
/// Residualising the whole box tail models it by signature — a plain
/// `PyObjectRef` GCREF with no discriminant to erase — the
/// `w_str_new`/`box_bigint_constant` twin.
#[majit_macros::dont_look_inside]
pub fn w_long_new(value: BigInt) -> PyObjectRef {
    w_long_from_raw(alloc_bigint_nursery_collecting(value))
}

/// Wrap a fresh rbigint handle without canonicalizing a shallow copy whose
/// digit array happens to belong to a prebuilt value.
#[majit_macros::dont_look_inside]
pub fn w_long_new_fresh_rbigint_handle(value: BigInt) -> PyObjectRef {
    // Host counterpart of `jit_bigint_clone`: rbigint.neg always constructs
    // a new handle, including for the prebuilt zero digit array. The clone
    // allocator roots `_digits` across its own malloc.
    w_long_from_raw(majit_rlib::rbigint::alloc_rbigint_clone_nursery_collecting(
        value,
    ))
}

/// Create a W_LongObject from an i64 value.
pub fn w_long_from_i64(v: i64) -> PyObjectRef {
    w_long_new(BigInt::from(v))
}

/// Box a bigint constant into a heap Python int object.
pub fn box_bigint_constant(value: &BigInt) -> PyObjectRef {
    w_long_new(value.clone())
}

/// `W_LongObject._fits_int()` — longobject.py / rbigint.fits_int.
/// True if the value fits in a machine-word integer (i64 on 64-bit).
/// Used by `is_plain_int1` to accept long objects that are in the int range.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_long_fits_int(obj: PyObjectRef) -> bool {
    unsafe {
        let big = w_long_get_value(obj);
        majit_rlib::rbigint::jit_bigint_to_i64_fits(big) != 0
    }
}

/// True when the W_LongObject's BigInt is zero. Divisor guard for the
/// can-raise floordiv/mod fast path (a zero divisor makes the payload helper
/// publish ZeroDivisionError, which the trait path defers to the generic
/// residual rather than triggering during tracing).
///
/// # Safety
/// `obj` must point to a valid `W_LongObject`.
#[inline]
pub unsafe fn w_long_is_zero(obj: PyObjectRef) -> bool {
    unsafe { w_long_get_value(obj).get_sign() == 0 }
}

/// Extract a reference to the BigInt value from a known W_LongObject pointer.
///
/// # Safety
/// `obj` must point to a valid `W_LongObject`.
#[inline]
pub unsafe fn w_long_get_value(obj: PyObjectRef) -> &'static BigInt {
    unsafe {
        let long_obj = obj as *const W_LongObject;
        &*(*long_obj).value
    }
}

/// Return the translated rbigint GC reference stored in a long wrapper.
///
/// PyPy's `rbigint.abs` returns `self` for a nonnegative value and
/// `W_LongObject.descr_abs` then constructs only a new Python wrapper around
/// that same payload. Consumers implementing that path need the stored
/// reference itself, not a Rust `Clone` that translates to a fresh GC payload.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn w_long_get_raw_value(obj: PyObjectRef) -> *mut BigInt {
    unsafe { (*(obj as *const W_LongObject)).value }
}

/// `rbigint.fits_int()` (`rpython/rlib/rbigint.py`) — JIT-callable
/// wrapper. Returns 1 when the W_LongObject's BigInt fits in i64,
/// 0 otherwise. Used as the runtime fits_int guard before
/// `jit_w_long_toint`.
///
/// Unlike `rbigint.toint()`, upstream `fits_int()` is not marked
/// `@jit.elidable`, so keep this call cannot-raise but non-elidable.
pub extern "C" fn jit_w_long_fits_int(obj: PyObjectRef) -> i64 {
    unsafe { w_long_fits_int(obj) as i64 }
}

/// `rbigint.toint` (`rpython/rlib/rbigint.py`, `@jit.elidable`). Overflow
/// publishes the standard empty OverflowError instance
/// (`rtyper/exceptiondata.py get_standard_ll_exc_instance`) and returns
/// dummy 0, unread on the exception edge.
#[majit_macros::elidable]
pub extern "C" fn jit_bigint_toint(num: *const BigInt) -> i64 {
    match unsafe { (*num).toint() } {
        Ok(v) => v,
        Err(_) => {
            crate::interp_exceptions::publish_overflow_error();
            0
        }
    }
}

/// `W_LongObject.toint()` (`pypy/objspace/std/longobject.py`) →
/// `rbigint.toint()` (`rpython/rlib/rbigint.py`, `@jit.elidable`).
/// Extract an i64 from a W_LongObject. RPython `toint` raises
/// `OverflowError` when the BigInt does not fit; the elidable
/// trace-time site emits a `fits_int` GUARD_TRUE first
/// (`pypy/objspace/std/listobject.py is_plain_int1` parity), so
/// the OverflowError path is unreachable in production. Pyre encodes
/// that unreachability as a panic. There is no `_int_w_unsafe` upstream —
/// this is the elidable `toint` after a `fits_int` guard.
#[majit_macros::elidable]
pub extern "C" fn jit_w_long_toint(obj: PyObjectRef) -> i64 {
    unsafe {
        let big = w_long_get_value(obj);
        i64::try_from(big).unwrap_or_else(|_| {
            panic!("jit_w_long_toint: BigInt out of i64 range — fits_int guard violated")
        })
    }
}

/// `rbigint.add` (`rpython/rlib/rbigint.py`, `@jit.elidable`) — the
/// payload half of `W_LongObject._add` (`pypy/objspace/std/longobject.py`).
/// Both operands are guaranteed `W_LongObject` by a preceding
/// `GuardClass(LONG_TYPE)` on each, so the BigInt payloads are read
/// directly. Returns a freshly heap-allocated `*mut BigInt` — the
/// arithmetic only, with no Python-object wrapper. `add` allocates a new
/// bigint, so its only failure mode is MemoryError: `EF_ELIDABLE_OR_MEMORYERROR`
/// (`call.py`, `cr == "mem"`). The value is still a pure function of the
/// operand payloads, so the optimizer may fold/CSE it; a trailing
/// `GuardNoException` covers the allocation. The result is an internal bigint
/// never exposed to Python `is`, so sharing one payload for two equal-input
/// adds is unobservable.
/// Wrapper-level (`W_LongObject` operands) variants used for record-time
/// concrete evaluation and the trait path. The digit malloc inside
/// `rbigint.add`/`sub`/`mul`/`and_`/`or_`/`xor` collects, and those bodies root
/// the operand digit arrays across it (the `push_roots(livevars)` bracket
/// around `rbigint.py add`); the result wrapper comes from the no-collect
/// `alloc_bigint_nursery`. The
/// operand wrappers are not read after the digit malloc here, so a caller that
/// holds them natively across this call must root them itself.
#[majit_macros::elidable_or_memerror]
pub extern "C" fn jit_w_long_add_raw(a: PyObjectRef, b: PyObjectRef) -> *mut BigInt {
    unsafe {
        let av = w_long_get_raw_value(a);
        let bv = w_long_get_raw_value(b);
        if (*av).get_sign() == 0 {
            return bv;
        }
        if (*bv).get_sign() == 0 {
            return av;
        }
        // Digit malloc is the collecting call; `_x_add` / `_x_sub` root the
        // operand digit arrays across it (`push_roots(livevars)`).
        alloc_bigint_nursery(BigInt::add(&*av, &*bv))
    }
}

/// `rbigint.sub` over `W_LongObject` operands (collecting digit malloc). See
/// [`jit_w_long_add_raw`].
#[majit_macros::elidable_or_memerror]
pub extern "C" fn jit_w_long_sub_raw(a: PyObjectRef, b: PyObjectRef) -> *mut BigInt {
    unsafe {
        let av = w_long_get_raw_value(a);
        let bv = w_long_get_raw_value(b);
        if (*bv).get_sign() == 0 {
            return av;
        }
        alloc_bigint_nursery(BigInt::sub(&*av, &*bv))
    }
}

/// `rbigint.mul` over `W_LongObject` operands (collecting digit malloc). See
/// [`jit_w_long_add_raw`].
#[majit_macros::elidable_or_memerror]
pub extern "C" fn jit_w_long_mul_raw(a: PyObjectRef, b: PyObjectRef) -> *mut BigInt {
    unsafe {
        alloc_bigint_nursery(BigInt::mul(
            &*w_long_get_raw_value(a),
            &*w_long_get_raw_value(b),
        ))
    }
}

/// `rbigint.and_` over `W_LongObject` operands (collecting digit malloc). See
/// [`jit_w_long_add_raw`].
#[majit_macros::elidable_or_memerror]
pub extern "C" fn jit_w_long_and_raw(a: PyObjectRef, b: PyObjectRef) -> *mut BigInt {
    unsafe {
        alloc_bigint_nursery(BigInt::and_(
            &*w_long_get_raw_value(a),
            &*w_long_get_raw_value(b),
        ))
    }
}

/// `rbigint.or_` over `W_LongObject` operands (collecting digit malloc). See
/// [`jit_w_long_add_raw`].
#[majit_macros::elidable_or_memerror]
pub extern "C" fn jit_w_long_or_raw(a: PyObjectRef, b: PyObjectRef) -> *mut BigInt {
    unsafe {
        alloc_bigint_nursery(BigInt::or_(
            &*w_long_get_raw_value(a),
            &*w_long_get_raw_value(b),
        ))
    }
}

/// `rbigint.xor_` over `W_LongObject` operands (collecting digit malloc). See
/// [`jit_w_long_add_raw`].
#[majit_macros::elidable_or_memerror]
pub extern "C" fn jit_w_long_xor_raw(a: PyObjectRef, b: PyObjectRef) -> *mut BigInt {
    unsafe {
        alloc_bigint_nursery(BigInt::xor(
            &*w_long_get_raw_value(a),
            &*w_long_get_raw_value(b),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_long_create_and_read() {
        assert_eq!(LONG_VALUE_OFFSET, 16);
        let small = w_long_new(BigInt::from(42));
        let from_i64 = w_long_from_i64(i64::MAX);
        let big = BigInt::from(i64::MAX) + BigInt::from(1);
        let large = w_long_new(big.clone());
        unsafe {
            assert!(is_long(small) && !is_int(small));
            assert_eq!(*w_long_get_value(small), BigInt::from(42));
            assert!(is_long(from_i64));
            assert_eq!(*w_long_get_value(from_i64), BigInt::from(i64::MAX));
            assert!(is_long(large));
            assert_eq!(*w_long_get_value(large), big);
        }
    }

    #[test]
    fn test_jit_w_long_fits_int_and_toint() {
        for v in [123, i64::MAX, i64::MIN] {
            let obj = w_long_from_i64(v);
            assert_eq!(jit_w_long_fits_int(obj), 1);
            assert_eq!(jit_w_long_toint(obj), v);
        }
        let above = w_long_new(BigInt::from(i64::MAX) + BigInt::from(1));
        let below = w_long_new(BigInt::from(i64::MIN) - BigInt::from(1));
        assert_eq!(jit_w_long_fits_int(above), 0);
        assert_eq!(jit_w_long_fits_int(below), 0);
    }

    #[test]
    fn test_jit_w_long_add_raw_payload() {
        // The elidable half returns a bare `*mut BigInt` carrying the sum,
        // with no Python-object wrapper.
        let a = w_long_new(BigInt::from(i64::MAX));
        let b = w_long_new(BigInt::from(i64::MAX));
        let raw = jit_w_long_add_raw(a, b);
        unsafe {
            assert_eq!(*raw, BigInt::from(i64::MAX) * 2);
        }
    }

    #[test]
    fn test_jit_w_long_binop_raw_payloads() {
        // sub/mul/and/or/xor raw helpers mirror jit_w_long_add_raw: bare
        // `*mut BigInt` carrying the arithmetic result, no Python wrapper.
        let x = BigInt::from(i64::MAX) + BigInt::from(7);
        let y = BigInt::from(i64::MAX) - BigInt::from(3);
        let a = w_long_new(x.clone());
        let b = w_long_new(y.clone());
        unsafe {
            let sub = jit_w_long_sub_raw(a, b);
            assert_eq!(*sub, &x - &y);
            let mul = jit_w_long_mul_raw(a, b);
            assert_eq!(*mul, &x * &y);
            let and = jit_w_long_and_raw(a, b);
            assert_eq!(*and, &x & &y);
            let or = jit_w_long_or_raw(a, b);
            assert_eq!(*or, &x | &y);
            let xor = jit_w_long_xor_raw(a, b);
            assert_eq!(*xor, &x ^ &y);
        }
    }

    #[test]
    fn test_jit_w_long_add_raw_keeps_payload_when_fits() {
        // The raw helper never demotes: a sum that fits i64 still yields a
        // `*mut BigInt` payload (the boxing NEW wraps it as a W_LongObject,
        // matching `newlong` which does not demote).
        let a = w_long_new(BigInt::from(i64::MAX) + BigInt::from(1));
        let b = w_long_new(BigInt::from(-1) - BigInt::from(i64::MAX));
        let raw = jit_w_long_add_raw(a, b);
        unsafe {
            assert_eq!(*raw, BigInt::from(0));
        }
    }

    #[test]
    fn test_bigint_add_zero_shortcuts_preserve_payload_identity() {
        let zero_obj = w_long_new(BigInt::from(0));
        let value_obj = w_long_new(BigInt::from(i64::MAX) + BigInt::from(17));
        let zero_payload = unsafe { w_long_get_raw_value(zero_obj) };
        let value_payload = unsafe { w_long_get_raw_value(value_obj) };

        assert_eq!(jit_w_long_add_raw(zero_obj, value_obj), value_payload);
        assert_eq!(jit_w_long_add_raw(value_obj, zero_obj), value_payload);
        assert_eq!(
            majit_rlib::rbigint::jit_bigint_add(zero_payload, value_payload),
            value_payload
        );
        assert_eq!(
            majit_rlib::rbigint::jit_bigint_add(value_payload, zero_payload),
            value_payload
        );
        unsafe {
            assert_eq!(&*zero_payload, &BigInt::from(0));
            assert_eq!(
                &*value_payload,
                &(BigInt::from(i64::MAX) + BigInt::from(17))
            );
        }
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_object__longobject.rs"
    ));
}
