//! cmath module implementations — PyPy: pypy/module/cmath/interp_cmath.py
//!
//! Complex math via `majit_rlib::rcomplex` (`rpython.rlib.rcomplex`).
//! Arguments are unpacked through `builtins::complex_as_ccomplex`.

use majit_rlib::rcomplex::{self, ComplexError};
use majit_rlib::special_value::INF;
use pyre_object::*;

/// `space.unpackcomplex(w_z)`.
///
/// [3.15-spec] `__float__` runs before `__index__`, and a value that is not a
/// number is reported as `must be real number, not <type>` ↔ PyPy
/// `unpackcomplex` tries `__index__` first and names `complex()`; evidence:
/// on 3.15.2, `isclose(x, 2)` is true for an `x` with `__float__` 2.0 and
/// `__index__` 7.
fn unpack(obj: PyObjectRef) -> Result<(f64, f64), pyre_interpreter::PyError> {
    pyre_interpreter::builtins::complex_as_ccomplex(obj)
}

/// `call_c_func` (interp_cmath.py) — errno-style failures become the
/// fixed cmath messages.
fn call_c_func<T>(result: Result<T, ComplexError>) -> Result<T, pyre_interpreter::PyError> {
    result.map_err(|e| match e {
        ComplexError::ValueError => pyre_interpreter::PyError::value_error("math domain error"),
        ComplexError::OverflowError => {
            pyre_interpreter::PyError::overflow_error("math range error")
        }
        ComplexError::ZeroDivisionError => {
            pyre_interpreter::PyError::zero_division("complex division by zero")
        }
    })
}

/// `space.newcomplex(resx, resy)`.
fn wrap((re, im): (f64, f64)) -> PyObjectRef {
    complexobject::w_complex_new(re, im)
}

/// `unaryfn` (interp_cmath.py) — unpack, compute, wrap. The `c_*` helper
/// returns `Result` (ValueError / OverflowError).
macro_rules! cm1 {
    ($name:ident, $c_fn:path) => {
        #[pyre_interpreter::pyre_function]
        pub fn $name(
            z: PyObjectRef,
            __slash__: (),
        ) -> Result<PyObjectRef, pyre_interpreter::PyError> {
            let (x, y) = unpack(z)?;
            Ok(wrap(call_c_func($c_fn(x, y))?))
        }
    };
}

/// `unaryfn` for a `c_*` helper that does not raise.
macro_rules! cm1_ok {
    ($name:ident, $c_fn:path) => {
        #[pyre_interpreter::pyre_function]
        pub fn $name(
            z: PyObjectRef,
            __slash__: (),
        ) -> Result<PyObjectRef, pyre_interpreter::PyError> {
            let (x, y) = unpack(z)?;
            Ok(wrap($c_fn(x, y)))
        }
    };
}

cm1_ok!(sqrt, rcomplex::c_sqrt);
cm1!(exp, rcomplex::c_exp);
cm1!(log10, rcomplex::c_log10);
cm1!(sin, rcomplex::c_sin);
cm1!(cos, rcomplex::c_cos);
cm1!(tan, rcomplex::c_tan);
cm1_ok!(asin, rcomplex::c_asin);
cm1_ok!(acos, rcomplex::c_acos);
cm1!(atan, rcomplex::c_atan);
cm1!(sinh, rcomplex::c_sinh);
cm1!(cosh, rcomplex::c_cosh);
cm1!(tanh, rcomplex::c_tanh);
cm1_ok!(asinh, rcomplex::c_asinh);
cm1_ok!(acosh, rcomplex::c_acosh);
cm1!(atanh, rcomplex::c_atanh);

/// `wrapped_log` (interp_cmath.py) — with a base, `space.truediv` of the two
/// logarithms.
///
/// [3.15-spec] Both operands are converted before the first logarithm, the
/// logarithm of the base discards the domain error of `log(0)`, and a zero
/// divisor is `ValueError("math domain error")` ↔ PyPy raises for `log(0)` at
/// once and reports a zero divisor as `ZeroDivisionError`; evidence: on
/// 3.15.2, `log(0, 2.5j)` is `(-inf+infj)`, `log(2, 1)` is a `ValueError`, and
/// `log(0, "x")` is a `TypeError`.
#[pyre_interpreter::pyre_function]
pub fn log(
    z: PyObjectRef,
    base: Option<PyObjectRef>,
    __slash__: (),
) -> Result<PyObjectRef, pyre_interpreter::PyError> {
    let mut w_base = base.unwrap_or(pyre_object::PY_NULL);
    let (zx, zy) = pyre_object::with_roots!(w_base => unpack(z))?;
    if w_base.is_null() {
        return Ok(wrap(call_c_func(rcomplex::c_log(zx, zy))?));
    }
    let (bx, by) = unpack(w_base)?;
    let logz = if zx == 0.0 && zy == 0.0 {
        (-INF, zy.atan2(zx))
    } else {
        call_c_func(rcomplex::c_log(zx, zy))?
    };
    let logbase = call_c_func(rcomplex::c_log(bx, by))?;
    if logbase.0 == 0.0 && logbase.1 == 0.0 {
        return call_c_func(Err(ComplexError::ValueError));
    }
    let mut w_logz = wrap(logz);
    let w_logbase = pyre_object::with_roots!(w_logz => wrap(logbase));
    pyre_interpreter::baseobjspace::truediv(w_logz, w_logbase)
}

/// `wrapped_phase` — a float result, not a complex.
#[pyre_interpreter::pyre_function]
pub fn phase(z: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, pyre_interpreter::PyError> {
    let (x, y) = unpack(z)?;
    let phi = rcomplex::c_phase(x, y);
    Ok(floatobject::w_float_new(phi))
}

/// `wrapped_polar` — `(r, phi)` tuple.
#[pyre_interpreter::pyre_function]
pub fn polar(z: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, pyre_interpreter::PyError> {
    let (x, y) = unpack(z)?;
    let (r, phi) = call_c_func(rcomplex::c_polar(x, y))?;
    let mut fields = pyre_object::gc_roots::RootedItems::new();
    fields.push(floatobject::w_float_new(r));
    fields.push(floatobject::w_float_new(phi));
    Ok(w_tuple_new(fields.take()))
}

/// `wrapped_rect` — arguments go through `space.float_w`, so a complex
/// operand is rejected rather than unpacked.
#[pyre_interpreter::pyre_function]
pub fn rect(
    r: PyObjectRef,
    mut phi: PyObjectRef,
    __slash__: (),
) -> Result<PyObjectRef, pyre_interpreter::PyError> {
    let r = pyre_object::with_roots!(phi => pyre_interpreter::baseobjspace::float_w(r))?;
    let phi = pyre_interpreter::baseobjspace::float_w(phi)?;
    Ok(wrap(call_c_func(rcomplex::c_rect(r, phi))?))
}

/// `wrapped_isfinite` — both components finite.
#[pyre_interpreter::pyre_function]
pub fn isfinite(z: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, pyre_interpreter::PyError> {
    let (x, y) = unpack(z)?;
    Ok(w_bool_from(rcomplex::c_isfinite(x, y)))
}

/// `wrapped_isinf` — either component infinite.
#[pyre_interpreter::pyre_function]
pub fn isinf(z: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, pyre_interpreter::PyError> {
    let (x, y) = unpack(z)?;
    Ok(w_bool_from(rcomplex::c_isinf(x, y)))
}

/// `wrapped_isnan` — either component NaN.
#[pyre_interpreter::pyre_function]
pub fn isnan(z: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, pyre_interpreter::PyError> {
    let (x, y) = unpack(z)?;
    Ok(w_bool_from(rcomplex::c_isnan(x, y)))
}

/// `cmath.isclose(a, b, *, rel_tol=1e-09, abs_tol=0.0)` — complex
/// `_Py_c_isclose` equivalent over the two operands' components.
#[pyre_interpreter::pyre_function]
pub fn isclose(
    a: PyObjectRef,
    b: PyObjectRef,
    #[kwonly]
    #[default(floatobject::w_float_new(1e-09))]
    rel_tol: PyObjectRef,
    #[kwonly]
    #[default(floatobject::w_float_new(0.0))]
    abs_tol: PyObjectRef,
) -> Result<PyObjectRef, pyre_interpreter::PyError> {
    // `b` and the tolerances are read back after `a`'s `__complex__` ran.
    let roots = pyre_object::gc_roots::push_roots();
    let base = roots.pin_roots(&[a, b, rel_tol, abs_tol]);
    let a = unpack(roots.get(base));
    let w_b = roots.get(base + 1);
    let w_rel = roots.get(base + 2);
    let w_abs = roots.get(base + 3);
    drop(roots);
    let (ar, ai) = a?;
    let roots = pyre_object::gc_roots::push_roots();
    let base = roots.pin_roots(&[w_b, w_rel, w_abs]);
    let b = unpack(roots.get(base));
    let w_rel = roots.get(base + 1);
    let w_abs = roots.get(base + 2);
    drop(roots);
    let (br, bi) = b?;
    // `abs_tol` is looked up after `rel_tol`'s `__float__` ran.
    let roots = pyre_object::gc_roots::push_roots();
    let base = roots.pin_roots(&[w_rel, w_abs]);
    let rel_tol = pyre_interpreter::baseobjspace::float_w(roots.get(base));
    let w_abs = roots.get(base + 1);
    drop(roots);
    let rel_tol = rel_tol?;
    let abs_tol = pyre_interpreter::baseobjspace::float_w(w_abs)?;
    if rel_tol < 0.0 || abs_tol < 0.0 {
        return Err(pyre_interpreter::PyError::value_error(
            "tolerances must be non-negative",
        ));
    }
    // Exact equality (covers the inf == inf case).
    if ar == br && ai == bi {
        return Ok(w_bool_from(true));
    }
    // Any infinity that is not an exact match is not close.
    if ar.is_infinite() || ai.is_infinite() || br.is_infinite() || bi.is_infinite() {
        return Ok(w_bool_from(false));
    }
    let diff = c_abs(br - ar, bi - ai);
    Ok(w_bool_from(
        diff <= rel_tol * c_abs(br, bi) || diff <= rel_tol * c_abs(ar, ai) || diff <= abs_tol,
    ))
}

/// `c_abs` (rcomplex.py) of two finite parts.
#[majit_macros::dont_look_inside]
fn c_abs(x: f64, y: f64) -> f64 {
    x.hypot(y)
}
