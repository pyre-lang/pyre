//! cmath module implementations — PyPy: pypy/module/cmath/interp_cmath.py
//!
//! Complex math via `pymath::cmath` (the `rpython.rlib.rcomplex` role,
//! with CPython's special-value tables).  Arguments are unpacked through
//! `builtins::complex_as_ccomplex`.

use num_complex::Complex64;
use pymath::cmath as pmc;
use pyre_object::*;

/// `space.unpackcomplex(w_z)`.
///
/// [3.15-spec] `__float__` runs before `__index__`, and a value that is not a
/// number is reported as `must be real number, not <type>` ↔ PyPy
/// `unpackcomplex` tries `__index__` first and names `complex()`; evidence:
/// on 3.15.2, `isclose(x, 2)` is true for an `x` with `__float__` 2.0 and
/// `__index__` 7.
fn unpack(obj: PyObjectRef) -> Result<Complex64, pyre_interpreter::PyError> {
    let (re, im) = pyre_interpreter::builtins::complex_as_ccomplex(obj)?;
    Ok(Complex64::new(re, im))
}

/// `call_c_func` (interp_cmath.py) — errno-style failures become the
/// fixed cmath messages.
fn map_err(e: pymath::Error) -> pyre_interpreter::PyError {
    match e {
        pymath::Error::EDOM => pyre_interpreter::PyError::value_error("math domain error"),
        pymath::Error::ERANGE => pyre_interpreter::PyError::overflow_error("math range error"),
    }
}

/// `space.newcomplex(resx, resy)`.
fn wrap(z: Complex64) -> PyObjectRef {
    complexobject::w_complex_new(z.re, z.im)
}

/// `unaryfn` (interp_cmath.py) — unpack, compute, wrap.
macro_rules! cm1 {
    ($name:ident) => {
        #[pyre_interpreter::pyre_function]
        pub fn $name(
            z: PyObjectRef,
            __slash__: (),
        ) -> Result<PyObjectRef, pyre_interpreter::PyError> {
            pmc::$name(unpack(z)?).map(wrap).map_err(map_err)
        }
    };
}

cm1!(sqrt);
cm1!(exp);
cm1!(log10);
cm1!(sin);
cm1!(cos);
cm1!(tan);
cm1!(asin);
cm1!(acos);
cm1!(atan);
cm1!(sinh);
cm1!(cosh);
cm1!(tanh);
cm1!(asinh);
cm1!(acosh);
cm1!(atanh);

/// `wrapped_log` (interp_cmath.py) — with a base, `log(z)/log(base)`;
/// `pymath::cmath::log` carries the `_Py_c_quot` division itself.
#[pyre_interpreter::pyre_function]
pub fn log(
    z: PyObjectRef,
    base: Option<PyObjectRef>,
    __slash__: (),
) -> Result<PyObjectRef, pyre_interpreter::PyError> {
    let mut w_base = base.unwrap_or(pyre_object::PY_NULL);
    let z = pyre_object::with_roots!(w_base => unpack(z))?;
    let base = if w_base.is_null() {
        None
    } else {
        Some(unpack(w_base)?)
    };
    pmc::log(z, base).map(wrap).map_err(map_err)
}

/// `wrapped_phase` — a float result, not a complex.
#[pyre_interpreter::pyre_function]
pub fn phase(z: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, pyre_interpreter::PyError> {
    let phi = pmc::phase(unpack(z)?).map_err(map_err)?;
    Ok(floatobject::w_float_new(phi))
}

/// `wrapped_polar` — `(r, phi)` tuple.
#[pyre_interpreter::pyre_function]
pub fn polar(z: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, pyre_interpreter::PyError> {
    let (r, phi) = pmc::polar(unpack(z)?).map_err(map_err)?;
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
    pmc::rect(r, phi).map(wrap).map_err(map_err)
}

/// `wrapped_isfinite` — both components finite.
#[pyre_interpreter::pyre_function]
pub fn isfinite(z: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, pyre_interpreter::PyError> {
    Ok(w_bool_from(pmc::isfinite(unpack(z)?)))
}

/// `wrapped_isinf` — either component infinite.
#[pyre_interpreter::pyre_function]
pub fn isinf(z: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, pyre_interpreter::PyError> {
    Ok(w_bool_from(pmc::isinf(unpack(z)?)))
}

/// `wrapped_isnan` — either component NaN.
#[pyre_interpreter::pyre_function]
pub fn isnan(z: PyObjectRef, __slash__: ()) -> Result<PyObjectRef, pyre_interpreter::PyError> {
    Ok(w_bool_from(pmc::isnan(unpack(z)?)))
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
    let Complex64 { re: ar, im: ai } = a?;
    let roots = pyre_object::gc_roots::push_roots();
    let base = roots.pin_roots(&[w_b, w_rel, w_abs]);
    let b = unpack(roots.get(base));
    let w_rel = roots.get(base + 1);
    let w_abs = roots.get(base + 2);
    drop(roots);
    let Complex64 { re: br, im: bi } = b?;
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
    let diff = (ar - br).hypot(ai - bi);
    let mag_a = ar.hypot(ai);
    let mag_b = br.hypot(bi);
    let close = diff <= (rel_tol * mag_a.max(mag_b)).max(abs_tol);
    Ok(w_bool_from(close))
}
