//! cmath module — PyPy: pypy/module/cmath/
//!
//! Function bodies live in `interp_cmath`; this declarative table mirrors
//! `moduledef.py` interpleveldefs.

pub mod interp_cmath;

use interp_cmath as m;

pyre_interpreter::py_module! {
    "cmath",
    interpleveldefs: {
        "pi"   => pyre_object::floatobject::w_float_new(pymath::math::PI),
        "e"    => pyre_object::floatobject::w_float_new(pymath::math::E),
        "tau"  => pyre_object::floatobject::w_float_new(pymath::math::TAU),
        "inf"  => pyre_object::floatobject::w_float_new(pymath::math::INF),
        "nan"  => pyre_object::floatobject::w_float_new(pymath::math::NAN),
        "infj" => pyre_object::complexobject::w_complex_new(0.0, pymath::math::INF),
        "nanj" => pyre_object::complexobject::w_complex_new(0.0, pymath::math::NAN),
    },
    interp2app: {
        "sqrt"     => m::sqrt,
        "exp"      => m::exp,
        "log10"    => m::log10,
        "sin"      => m::sin,
        "cos"      => m::cos,
        "tan"      => m::tan,
        "asin"     => m::asin,
        "acos"     => m::acos,
        "atan"     => m::atan,
        "sinh"     => m::sinh,
        "cosh"     => m::cosh,
        "tanh"     => m::tanh,
        "asinh"    => m::asinh,
        "acosh"    => m::acosh,
        "atanh"    => m::atanh,
        "log"      => m::log,
        "phase"    => m::phase,
        "polar"    => m::polar,
        "rect"     => m::rect,
        "isfinite" => m::isfinite,
        "isinf"    => m::isinf,
        "isnan"    => m::isnan,
        "isclose"  => m::isclose,
    },
}
