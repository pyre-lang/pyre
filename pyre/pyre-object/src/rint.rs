//! `rpython/rtyper/rint.py` low-level integer helpers that interpreter code
//! calls at run time. The translator's own port
//! (`majit_translate::translator::rtyper::rint`) builds graphs at translation
//! time and is not linked into the interpreter, so the run-time copy lives here,
//! in the lowest crate shared by its integer, buffer and dictionary callers.

/// `rpython/rtyper/rint.py` `ll_int_py_div`: the floor quotient, from the
/// truncating machine quotient plus a sign correction.
///
/// Public so `jit_trace_fnaddrs` can publish the address. The blackhole
/// calls that pointer while tracing; a symbolic hash is not callable.
#[inline(never)]
#[majit_macros::oopspec("int.py_div(x, y)")]
pub fn ll_int_py_div(x: i64, y: i64) -> i64 {
    let r = x.wrapping_div(y);
    let p = r.wrapping_mul(y);
    let u = if y < 0 {
        p.wrapping_sub(x)
    } else {
        x.wrapping_sub(p)
    };
    r.wrapping_add(u >> 63)
}

/// rint.py `ll_int_py_mod`, the remainder companion of [`ll_int_py_div`].
///
/// Public so `jit_trace_fnaddrs` can publish the address. The blackhole
/// calls that pointer while tracing; a symbolic hash is not callable.
#[majit_macros::oopspec("int.py_mod(x, y)")]
pub fn ll_int_py_mod(x: i64, y: i64) -> i64 {
    let r = x.wrapping_rem(y);
    let u = if y < 0 { r.wrapping_neg() } else { r };
    // INT_BITS_1 (rarithmetic)
    r.wrapping_add(y & (u >> 63))
}
