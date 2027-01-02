//! `rpython/rlib/rcomplex.py` — complex arithmetic on pairs of floats.

use crate::rbigint::_float_ldexp as ldexp;
use crate::special_value::{
    INF, NAN, acos_special_values, acosh_special_values, asinh_special_values,
    atanh_special_values, cosh_special_values, exp_special_values, log_special_values,
    rect_special_values, sinh_special_values, special_type, sqrt_special_values,
    tanh_special_values,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComplexError {
    ValueError,
    OverflowError,
    ZeroDivisionError,
}

const DBL_MIN: f64 = f64::MIN_POSITIVE;
const DBL_MANT_DIG: i64 = 53;
const M_LN2: f64 = 0.6931471805599453094;
const M_LN10: f64 = 2.302585092994045684;
const CM_LARGE_DOUBLE: f64 = f64::MAX / 4.0;
// math.sqrt(CM_LARGE_DOUBLE), math.log(CM_LARGE_DOUBLE), math.sqrt(DBL_MIN)
const CM_SQRT_LARGE_DOUBLE: f64 = f64::from_bits(0x5fdfffffffffffff);
const CM_LOG_LARGE_DOUBLE: f64 = f64::from_bits(0x4086232bdd7abcd2);
const CM_SQRT_DBL_MIN: f64 = f64::from_bits(0x2000000000000000);
const CM_SCALE_UP: i64 = 2 * (DBL_MANT_DIG / 2) + 1;
const CM_SCALE_DOWN: i64 = -(CM_SCALE_UP + 1) / 2;

fn math_exp(x: f64) -> Result<f64, ComplexError> {
    let result = x.exp();
    if x.is_finite() && result.is_infinite() {
        Err(ComplexError::OverflowError)
    } else {
        Ok(result)
    }
}

fn math_cosh(x: f64) -> Result<f64, ComplexError> {
    let result = x.cosh();
    if x.is_finite() && result.is_infinite() {
        Err(ComplexError::OverflowError)
    } else {
        Ok(result)
    }
}

fn math_sinh(x: f64) -> Result<f64, ComplexError> {
    let result = x.sinh();
    if x.is_finite() && result.is_infinite() {
        Err(ComplexError::OverflowError)
    } else {
        Ok(result)
    }
}

fn math_hypot(x: f64, y: f64) -> Result<f64, ComplexError> {
    let result = x.hypot(y);
    if x.is_finite() && y.is_finite() && result.is_infinite() {
        Err(ComplexError::OverflowError)
    } else {
        Ok(result)
    }
}

fn math_pow(x: f64, y: f64) -> Result<f64, ComplexError> {
    let result = x.powf(y);
    if x.is_finite() && y.is_finite() && result.is_infinite() {
        Err(ComplexError::OverflowError)
    } else {
        Ok(result)
    }
}

fn math_log(x: f64) -> Result<f64, ComplexError> {
    if x <= 0.0 {
        Err(ComplexError::ValueError)
    } else {
        Ok(x.ln())
    }
}

// binary

pub fn c_add(x: (f64, f64), y: (f64, f64)) -> (f64, f64) {
    let ((r1, i1), (r2, i2)) = (x, y);
    let r = r1 + r2;
    let i = i1 + i2;
    (r, i)
}

pub fn c_sub(x: (f64, f64), y: (f64, f64)) -> (f64, f64) {
    let ((r1, i1), (r2, i2)) = (x, y);
    let r = r1 - r2;
    let i = i1 - i2;
    (r, i)
}

pub fn c_mul(x: (f64, f64), y: (f64, f64)) -> (f64, f64) {
    let ((r1, i1), (r2, i2)) = (x, y);
    let r = r1 * r2 - i1 * i2;
    let i = r1 * i2 + i1 * r2;
    (r, i)
}

pub fn c_div(x: (f64, f64), y: (f64, f64)) -> Result<(f64, f64), ComplexError> {
    // x/y
    let ((r1, i1), (r2, i2)) = (x, y);
    let abs_r2 = if r2 < 0.0 { -r2 } else { r2 };
    let abs_i2 = if i2 < 0.0 { -i2 } else { i2 };
    let (rr, ir) = if abs_r2 >= abs_i2 {
        if abs_r2 == 0.0 {
            return Err(ComplexError::ZeroDivisionError);
        } else {
            let ratio = i2 / r2;
            let denom = r2 + i2 * ratio;
            let rr = (r1 + i1 * ratio) / denom;
            let ir = (i1 - r1 * ratio) / denom;
            (rr, ir)
        }
    } else if r2.is_nan() {
        (NAN, NAN)
    } else {
        let ratio = r2 / i2;
        let denom = r2 * ratio + i2;
        assert!(i2 != 0.0);
        let rr = (r1 * ratio + i1) / denom;
        let ir = (i1 * ratio - r1) / denom;
        (rr, ir)
    };
    Ok((rr, ir))
}

pub fn c_pow(x: (f64, f64), y: (f64, f64)) -> Result<(f64, f64), ComplexError> {
    let ((r1, i1), (r2, i2)) = (x, y);
    let (rr, ir) = if i1 == 0.0 && i2 == 0.0 && r1 > 0.0 {
        let rr = math_pow(r1, r2)?;
        let ir = 0.0;
        (rr, ir)
    } else if r2 == 0.0 && i2 == 0.0 {
        (1.0, 0.0)
    } else if r1 == 1.0 && i1 == 0.0 {
        (1.0, 0.0)
    } else if r1 == 0.0 && i1 == 0.0 {
        if i2 != 0.0 || r2 < 0.0 {
            return Err(ComplexError::ZeroDivisionError);
        }
        (0.0, 0.0)
    } else {
        let vabs = math_hypot(r1, i1)?;
        let mut len = math_pow(vabs, r2)?;
        let at = i1.atan2(r1);
        let mut phase = at * r2;
        if i2 != 0.0 {
            let exp_at_i2 = math_exp(at * i2)?;
            if exp_at_i2 == 0.0 {
                return Err(ComplexError::ZeroDivisionError);
            }
            len /= exp_at_i2;
            phase += i2 * math_log(vabs)?;
        }
        // math.cos/sin raise ValueError for inf and nan
        if phase.is_infinite() || phase.is_nan() {
            (NAN, NAN)
        } else {
            (len * phase.cos(), len * phase.sin())
        }
    };
    Ok((rr, ir))
}

// unary

pub fn c_neg(r: f64, i: f64) -> (f64, f64) {
    (-r, -i)
}

/// Method: use symmetries to reduce to the case when x = z.real and y
/// = z.imag are nonnegative.  Then the real part of the result is
/// given by
///
///   s = sqrt((x + hypot(x, y))/2)
///
/// and the imaginary part is
///
///   d = (y/2)/s
///
/// If either x or y is very large then there's a risk of overflow in
/// computation of the expression x + hypot(x, y).  We can avoid this
/// by rewriting the formula for s as:
///
///   s = 2*sqrt(x/8 + hypot(x/8, y/8))
///
/// This costs us two extra multiplications/divisions, but avoids the
/// overhead of checking for x and y large.
///
/// If both x and y are subnormal then hypot(x, y) may also be
/// subnormal, so will lack full precision.  We solve this by rescaling
/// x and y by a sufficiently large power of 2 to ensure that x and y
/// are normal.
pub fn c_sqrt(x: f64, y: f64) -> (f64, f64) {
    if !x.is_finite() || !y.is_finite() {
        return sqrt_special_values[special_type(x)][special_type(y)];
    }

    if x == 0.0 && y == 0.0 {
        return (0.0, y);
    }

    let mut ax = x.abs();
    let ay = y.abs();

    let s = if ax < DBL_MIN && ay < DBL_MIN && (ax > 0.0 || ay > 0.0) {
        // here we catch cases where hypot(ax, ay) is subnormal
        ax = ldexp(ax, CM_SCALE_UP);
        let ay1 = ldexp(ay, CM_SCALE_UP);
        ldexp((ax + ax.hypot(ay1)).sqrt(), CM_SCALE_DOWN)
    } else {
        ax /= 8.0;
        2.0 * (ax + ax.hypot(ay / 8.0)).sqrt()
    };

    let d = ay / (2.0 * s);

    if x >= 0.0 {
        (s, d.copysign(y))
    } else {
        (d, s.copysign(y))
    }
}

pub fn c_acos(x: f64, y: f64) -> (f64, f64) {
    if !x.is_finite() || !y.is_finite() {
        return acos_special_values[special_type(x)][special_type(y)];
    }

    let (real, imag) = if x.abs() > CM_LARGE_DOUBLE || y.abs() > CM_LARGE_DOUBLE {
        // avoid unnecessary overflow for large arguments
        let real = y.abs().atan2(x);
        // split into cases to make sure that the branch cut has the
        // correct continuity on systems with unsigned zeros
        let imag = if x < 0.0 {
            -((x / 2.0).hypot(y / 2.0).ln() + M_LN2 * 2.0).copysign(y)
        } else {
            ((x / 2.0).hypot(y / 2.0).ln() + M_LN2 * 2.0).copysign(-y)
        };
        (real, imag)
    } else {
        let (s1x, s1y) = c_sqrt(1.0 - x, -y);
        let (s2x, s2y) = c_sqrt(1.0 + x, y);
        let real = 2.0 * s1x.atan2(s2x);
        let imag = (s2x * s1y - s2y * s1x).asinh();
        (real, imag)
    };
    (real, imag)
}

pub fn c_acosh(x: f64, y: f64) -> (f64, f64) {
    // XXX the following two lines seem unnecessary at least on Linux;
    // the tests pass fine without them
    if !x.is_finite() || !y.is_finite() {
        return acosh_special_values[special_type(x)][special_type(y)];
    }

    let (real, imag) = if x.abs() > CM_LARGE_DOUBLE || y.abs() > CM_LARGE_DOUBLE {
        // avoid unnecessary overflow for large arguments
        let real = (x / 2.0).hypot(y / 2.0).ln() + M_LN2 * 2.0;
        let imag = y.atan2(x);
        (real, imag)
    } else {
        let (s1x, s1y) = c_sqrt(x - 1.0, y);
        let (s2x, s2y) = c_sqrt(x + 1.0, y);
        let real = (s1x * s2x + s1y * s2y).asinh();
        let imag = 2.0 * s1y.atan2(s2x);
        (real, imag)
    };
    (real, imag)
}

pub fn c_asin(x: f64, y: f64) -> (f64, f64) {
    // asin(z) = -i asinh(iz)
    let (sx, sy) = c_asinh(-y, x);
    (sy, -sx)
}

pub fn c_asinh(x: f64, y: f64) -> (f64, f64) {
    if !x.is_finite() || !y.is_finite() {
        return asinh_special_values[special_type(x)][special_type(y)];
    }

    let (real, imag) = if x.abs() > CM_LARGE_DOUBLE || y.abs() > CM_LARGE_DOUBLE {
        let real = if y >= 0.0 {
            ((x / 2.0).hypot(y / 2.0).ln() + M_LN2 * 2.0).copysign(x)
        } else {
            -((x / 2.0).hypot(y / 2.0).ln() + M_LN2 * 2.0).copysign(-x)
        };
        let imag = y.atan2(x.abs());
        (real, imag)
    } else {
        let (s1x, s1y) = c_sqrt(1.0 + y, -x);
        let (s2x, s2y) = c_sqrt(1.0 - y, x);
        let real = (s1x * s2y - s2x * s1y).asinh();
        let imag = y.atan2(s1x * s2x - s1y * s2y);
        (real, imag)
    };
    (real, imag)
}

pub fn c_atan(x: f64, y: f64) -> Result<(f64, f64), ComplexError> {
    // atan(z) = -i atanh(iz)
    let (sx, sy) = c_atanh(-y, x)?;
    Ok((sy, -sx))
}

pub fn c_atanh(x: f64, y: f64) -> Result<(f64, f64), ComplexError> {
    if !x.is_finite() || !y.is_finite() {
        return Ok(atanh_special_values[special_type(x)][special_type(y)]);
    }

    // Reduce to case where x >= 0., using atanh(z) = -atanh(-z).
    if x < 0.0 {
        let (nx, ny) = c_neg(x, y);
        let (ax, ay) = c_atanh(nx, ny)?;
        return Ok(c_neg(ax, ay));
    }

    let ay = y.abs();
    let (real, imag) = if x > CM_SQRT_LARGE_DOUBLE || ay > CM_SQRT_LARGE_DOUBLE {
        // if abs(z) is large then we use the approximation
        // atanh(z) ~ 1/z +/- i*pi/2 (+/- depending on the sign
        // of y
        let h = (x / 2.0).hypot(y / 2.0); // safe from overflow
        let real = x / 4.0 / h / h;
        // the two negations in the next line cancel each other out
        // except when working with unsigned zeros: they're there to
        // ensure that the branch cut has the correct continuity on
        // systems that don't support signed zeros
        let imag = -(std::f64::consts::PI / 2.0).copysign(-y);
        (real, imag)
    } else if x == 1.0 && ay < CM_SQRT_DBL_MIN {
        // C99 standard says:  atanh(1+/-0.) should be inf +/- 0i
        if ay == 0.0 {
            return Err(ComplexError::ValueError);
            //real = INF
            //imag = y
        } else {
            let real = -((ay.sqrt() / ay.hypot(2.0).sqrt()).ln());
            let imag = (2.0_f64.atan2(-ay) / 2.0).copysign(y);
            (real, imag)
        }
    } else {
        let real = (4.0 * x / ((1.0 - x) * (1.0 - x) + ay * ay)).ln_1p() / 4.0;
        let imag = -(-2.0 * y).atan2((1.0 - x) * (1.0 + x) - ay * ay) / 2.0;
        (real, imag)
    };
    Ok((real, imag))
}

pub fn c_log(x: f64, y: f64) -> Result<(f64, f64), ComplexError> {
    // The usual formula for the real part is log(hypot(z.real, z.imag)).
    // There are four situations where this formula is potentially
    // problematic:
    //
    // (1) the absolute value of z is subnormal.  Then hypot is subnormal,
    // so has fewer than the usual number of bits of accuracy, hence may
    // have large relative error.  This then gives a large absolute error
    // in the log.  This can be solved by rescaling z by a suitable power
    // of 2.
    //
    // (2) the absolute value of z is greater than DBL_MAX (e.g. when both
    // z.real and z.imag are within a factor of 1/sqrt(2) of DBL_MAX)
    // Again, rescaling solves this.
    //
    // (3) the absolute value of z is close to 1.  In this case it's
    // difficult to achieve good accuracy, at least in part because a
    // change of 1ulp in the real or imaginary part of z can result in a
    // change of billions of ulps in the correctly rounded answer.
    //
    // (4) z = 0.  The simplest thing to do here is to call the
    // floating-point log with an argument of 0, and let its behaviour
    // (returning -infinity, signaling a floating-point exception, setting
    // errno, or whatever) determine that of c_log.  So the usual formula
    // is fine here.

    // XXX the following two lines seem unnecessary at least on Linux;
    // the tests pass fine without them
    if !x.is_finite() || !y.is_finite() {
        return Ok(log_special_values[special_type(x)][special_type(y)]);
    }

    let ax = x.abs();
    let ay = y.abs();

    let real = if ax > CM_LARGE_DOUBLE || ay > CM_LARGE_DOUBLE {
        (ax / 2.0).hypot(ay / 2.0).ln() + M_LN2
    } else if ax < DBL_MIN && ay < DBL_MIN {
        if ax > 0.0 || ay > 0.0 {
            // catch cases where hypot(ax, ay) is subnormal
            let mut real = ldexp(ax, DBL_MANT_DIG).hypot(ldexp(ay, DBL_MANT_DIG)).ln();
            real -= DBL_MANT_DIG as f64 * M_LN2;
            real
        } else {
            // log(+/-0. +/- 0i)
            return Err(ComplexError::ValueError);
            //real = -INF
            //imag = atan2(y, x)
        }
    } else {
        let h = ax.hypot(ay);
        if 0.71 <= h && h <= 1.73 {
            let am = ax.max(ay);
            let an = ax.min(ay);
            ((am - 1.0) * (am + 1.0) + an * an).ln_1p() / 2.0
        } else {
            h.ln()
        }
    };
    let imag = y.atan2(x);
    Ok((real, imag))
}

pub fn c_log10(x: f64, y: f64) -> Result<(f64, f64), ComplexError> {
    let (rx, ry) = c_log(x, y)?;
    Ok((rx / M_LN10, ry / M_LN10))
}

pub fn c_exp(x: f64, y: f64) -> Result<(f64, f64), ComplexError> {
    if !x.is_finite() || !y.is_finite() {
        let r = if x.is_infinite() && y.is_finite() && y != 0.0 {
            let (real, imag) = if x > 0.0 {
                let real = INF.copysign(y.cos());
                let imag = INF.copysign(y.sin());
                (real, imag)
            } else {
                let real = 0.0_f64.copysign(y.cos());
                let imag = 0.0_f64.copysign(y.sin());
                (real, imag)
            };
            (real, imag)
        } else {
            exp_special_values[special_type(x)][special_type(y)]
        };

        // need to raise ValueError if y is +/- infinity and x is not
        // a NaN and not -infinity
        if y.is_infinite() && (x.is_finite() || (x.is_infinite() && x > 0.0)) {
            return Err(ComplexError::ValueError);
        }
        return Ok(r);
    }

    let (real, imag) = if x > CM_LOG_LARGE_DOUBLE {
        let l = math_exp(x - 1.0)?;
        let real = l * y.cos() * std::f64::consts::E;
        let imag = l * y.sin() * std::f64::consts::E;
        (real, imag)
    } else {
        let l = math_exp(x)?;
        let real = l * y.cos();
        let imag = l * y.sin();
        (real, imag)
    };
    if real.is_infinite() || imag.is_infinite() {
        return Err(ComplexError::OverflowError);
    }
    Ok((real, imag))
}

pub fn c_cosh(x: f64, y: f64) -> Result<(f64, f64), ComplexError> {
    if !x.is_finite() || !y.is_finite() {
        let r = if x.is_infinite() && y.is_finite() && y != 0.0 {
            let (real, imag) = if x > 0.0 {
                let real = INF.copysign(y.cos());
                let imag = INF.copysign(y.sin());
                (real, imag)
            } else {
                let real = INF.copysign(y.cos());
                let imag = -INF.copysign(y.sin());
                (real, imag)
            };
            (real, imag)
        } else {
            cosh_special_values[special_type(x)][special_type(y)]
        };

        // need to raise ValueError if y is +/- infinity and x is not
        // a NaN
        if y.is_infinite() && !x.is_nan() {
            return Err(ComplexError::ValueError);
        }
        return Ok(r);
    }

    let (real, imag) = if x.abs() > CM_LOG_LARGE_DOUBLE {
        // deal correctly with cases where cosh(x) overflows but
        // cosh(z) does not.
        let x_minus_one = x - 1.0_f64.copysign(x);
        let real = y.cos() * math_cosh(x_minus_one)? * std::f64::consts::E;
        let imag = y.sin() * math_sinh(x_minus_one)? * std::f64::consts::E;
        (real, imag)
    } else {
        let real = y.cos() * math_cosh(x)?;
        let imag = y.sin() * math_sinh(x)?;
        (real, imag)
    };
    if real.is_infinite() || imag.is_infinite() {
        return Err(ComplexError::OverflowError);
    }
    Ok((real, imag))
}

pub fn c_sinh(x: f64, y: f64) -> Result<(f64, f64), ComplexError> {
    // special treatment for sinh(+/-inf + iy) if y is finite and nonzero
    if !x.is_finite() || !y.is_finite() {
        let r = if x.is_infinite() && y.is_finite() && y != 0.0 {
            let (real, imag) = if x > 0.0 {
                let real = INF.copysign(y.cos());
                let imag = INF.copysign(y.sin());
                (real, imag)
            } else {
                let real = -INF.copysign(y.cos());
                let imag = INF.copysign(y.sin());
                (real, imag)
            };
            (real, imag)
        } else {
            sinh_special_values[special_type(x)][special_type(y)]
        };

        // need to raise ValueError if y is +/- infinity and x is not
        // a NaN
        if y.is_infinite() && !x.is_nan() {
            return Err(ComplexError::ValueError);
        }
        return Ok(r);
    }

    let (real, imag) = if x.abs() > CM_LOG_LARGE_DOUBLE {
        let x_minus_one = x - 1.0_f64.copysign(x);
        let real = y.cos() * math_sinh(x_minus_one)? * std::f64::consts::E;
        let imag = y.sin() * math_cosh(x_minus_one)? * std::f64::consts::E;
        (real, imag)
    } else {
        let real = y.cos() * math_sinh(x)?;
        let imag = y.sin() * math_cosh(x)?;
        (real, imag)
    };
    if real.is_infinite() || imag.is_infinite() {
        return Err(ComplexError::OverflowError);
    }
    Ok((real, imag))
}

pub fn c_tanh(x: f64, y: f64) -> Result<(f64, f64), ComplexError> {
    // Formula:
    //
    //   tanh(x+iy) = (tanh(x)(1+tan(y)^2) + i tan(y)(1-tanh(x))^2) /
    //   (1+tan(y)^2 tanh(x)^2)
    //
    //   To avoid excessive roundoff error, 1-tanh(x)^2 is better computed
    //   as 1/cosh(x)^2.  When abs(x) is large, we approximate 1-tanh(x)^2
    //   by 4 exp(-2*x) instead, to avoid possible overflow in the
    //   computation of cosh(x).

    if !x.is_finite() || !y.is_finite() {
        let r = if x.is_infinite() && y.is_finite() && y != 0.0 {
            let (real, imag) = if x > 0.0 {
                let real = 1.0; // vv XXX why is the 2. there?
                let imag = 0.0_f64.copysign(2.0 * y.sin() * y.cos());
                (real, imag)
            } else {
                let real = -1.0;
                let imag = 0.0_f64.copysign(2.0 * y.sin() * y.cos());
                (real, imag)
            };
            (real, imag)
        } else {
            tanh_special_values[special_type(x)][special_type(y)]
        };

        // need to raise ValueError if y is +/-infinity and x is finite
        if y.is_infinite() && x.is_finite() {
            return Err(ComplexError::ValueError);
        }
        return Ok(r);
    }

    let (real, imag) = if x.abs() > CM_LOG_LARGE_DOUBLE {
        let real = 1.0_f64.copysign(x);
        let imag = 4.0 * y.sin() * y.cos() * math_exp(-2.0 * x.abs())?;
        (real, imag)
    } else {
        let tx = x.tanh();
        let ty = y.tan();
        let cx = 1.0 / math_cosh(x)?;
        let txty = tx * ty;
        let denom = 1.0 + txty * txty;
        let real = tx * (1.0 + ty * ty) / denom;
        let imag = ((ty / denom) * cx) * cx;
        (real, imag)
    };
    Ok((real, imag))
}

pub fn c_cos(r: f64, i: f64) -> Result<(f64, f64), ComplexError> {
    // cos(z) = cosh(iz)
    c_cosh(-i, r)
}

pub fn c_sin(r: f64, i: f64) -> Result<(f64, f64), ComplexError> {
    // sin(z) = -i sinh(iz)
    let (sr, si) = c_sinh(-i, r)?;
    Ok((si, -sr))
}

pub fn c_tan(r: f64, i: f64) -> Result<(f64, f64), ComplexError> {
    // tan(z) = -i tanh(iz)
    let (sr, si) = c_tanh(-i, r)?;
    Ok((si, -sr))
}

pub fn c_rect(r: f64, phi: f64) -> Result<(f64, f64), ComplexError> {
    if !r.is_finite() || !phi.is_finite() {
        // if r is +/-infinity and phi is finite but nonzero then
        // result is (+-INF +-INF i), but we need to compute cos(phi)
        // and sin(phi) to figure out the signs.
        let z = if r.is_infinite() && phi.is_finite() && phi != 0.0 {
            let (real, imag) = if r > 0.0 {
                let real = INF.copysign(phi.cos());
                let imag = INF.copysign(phi.sin());
                (real, imag)
            } else {
                let real = -INF.copysign(phi.cos());
                let imag = -INF.copysign(phi.sin());
                (real, imag)
            };
            (real, imag)
        } else {
            rect_special_values[special_type(r)][special_type(phi)]
        };

        // need to raise ValueError if r is a nonzero number and phi
        // is infinite
        if r != 0.0 && !r.is_nan() && phi.is_infinite() {
            return Err(ComplexError::ValueError);
        }
        return Ok(z);
    }

    let real = r * phi.cos();
    let imag = r * phi.sin();
    Ok((real, imag))
}

pub fn c_phase(x: f64, y: f64) -> f64 {
    // Windows screws up atan2 for inf and nan, and alpha Tru64 5.1 doesn't
    // follow C99 for atan2(0., 0.).
    if x.is_nan() || y.is_nan() {
        return NAN;
    }
    if y.is_infinite() {
        if x.is_infinite() {
            if 1.0_f64.copysign(x) == 1.0 {
                // atan2(+-inf, +inf) == +-pi/4
                return (0.25 * std::f64::consts::PI).copysign(y);
            } else {
                // atan2(+-inf, -inf) == +-pi*3/4
                return (0.75 * std::f64::consts::PI).copysign(y);
            }
        }
        // atan2(+-inf, x) == +-pi/2 for finite x
        return (0.5 * std::f64::consts::PI).copysign(y);
    }
    if x.is_infinite() || y == 0.0 {
        if 1.0_f64.copysign(x) == 1.0 {
            // atan2(+-y, +inf) = atan2(+-0, +x) = +-0.
            return 0.0_f64.copysign(y);
        } else {
            // atan2(+-y, -inf) = atan2(+-0., -x) = +-pi.
            return std::f64::consts::PI.copysign(y);
        }
    }
    y.atan2(x)
}

pub fn c_abs(r: f64, i: f64) -> Result<f64, ComplexError> {
    if !r.is_finite() || !i.is_finite() {
        // C99 rules: if either the real or the imaginary part is an
        // infinity, return infinity, even if the other part is a NaN.
        if r.is_infinite() {
            return Ok(INF);
        }
        if i.is_infinite() {
            return Ok(INF);
        }

        // either the real or imaginary part is a NaN,
        // and neither is infinite. Result should be NaN.
        return Ok(NAN);
    }

    let result = r.hypot(i);
    if !result.is_finite() {
        return Err(ComplexError::OverflowError);
    }
    Ok(result)
}

pub fn c_polar(r: f64, i: f64) -> Result<(f64, f64), ComplexError> {
    let real = c_abs(r, i)?;
    let phi = c_phase(r, i);
    Ok((real, phi))
}

pub fn c_isinf(r: f64, i: f64) -> bool {
    r.is_infinite() || i.is_infinite()
}

pub fn c_isnan(r: f64, i: f64) -> bool {
    r.is_nan() || i.is_nan()
}

pub fn c_isfinite(r: f64, i: f64) -> bool {
    r.is_finite() && i.is_finite()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::Path;

    fn testcases_path(name: &str) -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(name)
    }

    #[test]
    fn test_add() {
        for (c1, c2, result) in [
            ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
            ((1.0, 0.0), (2.0, 0.0), (3.0, 0.0)),
            ((0.0, 3.0), (0.0, 2.0), (0.0, 5.0)),
            ((10.0, -3.0), (-5.0, 7.0), (5.0, 4.0)),
        ] {
            assert_eq!(c_add(c1, c2), result);
        }
    }

    #[test]
    fn test_sub() {
        for (c1, c2, result) in [
            ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
            ((1.0, 0.0), (2.0, 0.0), (-1.0, 0.0)),
            ((0.0, 3.0), (0.0, 2.0), (0.0, 1.0)),
            ((10.0, -3.0), (-5.0, 7.0), (15.0, -10.0)),
            ((42.0, 0.3), (42.0, 0.3), (0.0, 0.0)),
        ] {
            assert_eq!(c_sub(c1, c2), result);
        }
    }

    #[test]
    fn test_mul() {
        for (c1, c2, result) in [
            ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
            ((1.0, 0.0), (2.0, 0.0), (2.0, 0.0)),
            ((0.0, 3.0), (0.0, 2.0), (-6.0, 0.0)),
            ((0.0, -3.0), (-5.0, 0.0), (0.0, 15.0)),
        ] {
            assert_eq!(c_mul(c1, c2), result);
        }
    }

    #[test]
    fn test_div() {
        let (rr, ir) = c_div((2.0, 3.0), (f64::NAN, 0.0)).unwrap();
        assert!(rr.is_nan() && ir.is_nan());
    }

    #[test]
    fn test_pow_nan_base_with_imaginary_exponent() {
        for base in [(f64::NAN, 0.0), (0.0, f64::NAN)] {
            let (real, imag) = c_pow(base, (0.0, 1.0)).unwrap();
            assert!(real.is_nan() && imag.is_nan());
        }
    }

    #[derive(Clone)]
    enum CallArgs {
        Unary(f64, f64),
        Binary((f64, f64), (f64, f64)),
    }

    fn parse_hex_or_float(piece: &str) -> f64 {
        if piece.to_ascii_lowercase().starts_with("0x") {
            let bits = i64::from_str_radix(&piece[2..], 16).unwrap_or_else(|_| {
                panic!("hex float bits: {piece}");
            });
            f64::from_bits(bits as u64)
        } else {
            piece.parse().unwrap_or_else(|_| panic!("float: {piece}"))
        }
    }

    fn parse_testfile2(fname: &str) -> Vec<(String, String, CallArgs, (f64, f64), Vec<String>)> {
        let text = fs::read_to_string(testcases_path(fname)).unwrap();
        let mut cases = Vec::new();
        for line in text.lines() {
            if line.starts_with("--") || line.trim().is_empty() {
                continue;
            }
            let (lhs, rhs) = line.split_once("->").unwrap();
            let lhs_pieces: Vec<&str> = lhs.split_whitespace().collect();
            let rhs_pieces: Vec<&str> = rhs.split_whitespace().collect();
            let mut lhs_vals: Vec<f64> = Vec::new();
            for piece in lhs_pieces.iter().skip(2) {
                lhs_vals.push(parse_hex_or_float(piece));
            }
            let exp_real = parse_hex_or_float(rhs_pieces[0]);
            let exp_imag = parse_hex_or_float(rhs_pieces[1]);
            let flags: Vec<String> = rhs_pieces[2..].iter().map(|s| (*s).to_string()).collect();
            let id_f = lhs_pieces[0].to_string();
            let fn_name = lhs_pieces[1].to_string();
            let args = if lhs_vals.len() > 2 {
                CallArgs::Binary((lhs_vals[0], lhs_vals[1]), (lhs_vals[2], lhs_vals[3]))
            } else {
                CallArgs::Unary(lhs_vals[0], lhs_vals[1])
            };
            cases.push((id_f, fn_name, args, (exp_real, exp_imag), flags));
        }
        cases
    }

    fn args_to_str(args: &CallArgs) -> String {
        match args {
            CallArgs::Binary((r1, i1), (r2, i2)) => {
                format!("(complex({r1:?}, {i1:?}), complex({r2:?}, {i2:?}))")
            }
            CallArgs::Unary(r, i) => format!("(complex({r:?}, {i:?}))"),
        }
    }

    fn r_assert_almost_equal(a: f64, b: f64, rel_err: f64, abs_err: f64, msg: &str) {
        if a.is_nan() {
            if b.is_nan() {
                return;
            }
            panic!("{msg}{b:?} should be nan");
        }
        if a.is_infinite() {
            if a == b {
                return;
            }
            panic!("{msg}finite result where infinity expected: expected {a:?}, got {b:?}");
        }
        if a == 0.0 && b == 0.0 {
            if 1.0_f64.copysign(a) != 1.0_f64.copysign(b) {
                panic!("{msg}zero has wrong sign: expected {a:?}, got {b:?}");
            }
        }
        let absolute_error = (b - a).abs();
        if absolute_error <= abs_err.max(rel_err * a.abs()) {
            return;
        }
        panic!("{msg}{a:?} and {b:?} are not sufficiently close");
    }

    fn invoke(fn_name: &str, args: &CallArgs) -> Result<(f64, f64), ComplexError> {
        match args {
            CallArgs::Unary(x, y) => match fn_name {
                "sqrt" => Ok(c_sqrt(*x, *y)),
                "acos" => Ok(c_acos(*x, *y)),
                "acosh" => Ok(c_acosh(*x, *y)),
                "asin" => Ok(c_asin(*x, *y)),
                "asinh" => Ok(c_asinh(*x, *y)),
                "atan" => c_atan(*x, *y),
                "atanh" => c_atanh(*x, *y),
                "log" => c_log(*x, *y),
                "log10" => c_log10(*x, *y),
                "exp" => c_exp(*x, *y),
                "cosh" => c_cosh(*x, *y),
                "sinh" => c_sinh(*x, *y),
                "tanh" => c_tanh(*x, *y),
                "cos" => c_cos(*x, *y),
                "sin" => c_sin(*x, *y),
                "tan" => c_tan(*x, *y),
                "rect" => c_rect(*x, *y),
                "polar" => c_polar(*x, *y),
                other => panic!("unknown unary {other}"),
            },
            CallArgs::Binary(a, b) => match fn_name {
                "pow" => c_pow(*a, *b),
                other => panic!("unknown binary {other}"),
            },
        }
    }

    fn run_specific_values(fname: &str) {
        for (id, fn_name, args, expected, flags) in parse_testfile2(fname) {
            if flags
                .iter()
                .any(|f| f == "divide-by-zero" || f == "invalid")
            {
                match invoke(&fn_name, &args) {
                    Err(ComplexError::ValueError) => continue,
                    Ok(_) => panic!(
                        "ValueError not raised in test {}: {}{}",
                        id,
                        fn_name,
                        args_to_str(&args)
                    ),
                    Err(other) => panic!(
                        "ValueError not raised in test {}: {}{} (got {other:?})",
                        id,
                        fn_name,
                        args_to_str(&args)
                    ),
                }
            }
            if flags.iter().any(|f| f == "overflow") {
                match invoke(&fn_name, &args) {
                    Err(ComplexError::OverflowError) => continue,
                    Ok(_) => panic!(
                        "OverflowError not raised in test {}: {}{}",
                        id,
                        fn_name,
                        args_to_str(&args)
                    ),
                    Err(other) => panic!(
                        "OverflowError not raised in test {}: {}{} (got {other:?})",
                        id,
                        fn_name,
                        args_to_str(&args)
                    ),
                }
            }
            let mut actual = invoke(&fn_name, &args).unwrap_or_else(|err| {
                panic!("{}: {}{} raised {err:?}", id, fn_name, args_to_str(&args));
            });
            let mut expected = expected;
            if flags.iter().any(|f| f == "ignore-real-sign") {
                actual = (actual.0.abs(), actual.1);
                expected = (expected.0.abs(), expected.1);
            }
            if flags.iter().any(|f| f == "ignore-imag-sign") {
                actual = (actual.0, actual.1.abs());
                expected = (expected.0, expected.1.abs());
            }
            let real_abs_err = if fn_name == "log" || fn_name == "log10" {
                2e-15
            } else {
                5e-323
            };
            let error_message = format!(
                "{}: {}{}\nExpected: complex({:?}, {:?})\nReceived: complex({:?}, {:?})\n",
                id,
                fn_name,
                args_to_str(&args),
                expected.0,
                expected.1,
                actual.0,
                actual.1
            );
            r_assert_almost_equal(expected.0, actual.0, 2e-15, real_abs_err, &error_message);
            r_assert_almost_equal(expected.1, actual.1, 2e-15, real_abs_err, &error_message);
        }
    }

    #[test]
    fn test_specific_values() {
        // The cases of `rcomplex_testcases.txt`, with the 3.15 results.
        run_specific_values("lib-python/3/test/mathdata/cmath_testcases.txt");
        run_specific_values("rpython/rlib/test/rcomplex_testcases2.txt");
    }

    #[test]
    fn test_isnan() {
        assert!(!c_isnan(0.0, 0.0));
        assert!(c_isnan(f64::NAN, 0.0));
        assert!(c_isnan(1.0, f64::NAN));
        assert!(!c_isnan(f64::INFINITY, 0.0));
    }

    #[test]
    fn test_isinf() {
        assert!(!c_isinf(0.0, 0.0));
        assert!(c_isinf(f64::INFINITY, 0.0));
        assert!(c_isinf(f64::NEG_INFINITY, 0.0));
        assert!(c_isinf(1.0, f64::INFINITY));
        assert!(!c_isinf(f64::NAN, 0.0));
    }

    #[test]
    fn test_isfinite() {
        assert!(c_isfinite(0.0, 0.0));
        assert!(!c_isfinite(f64::NAN, 0.0));
        assert!(!c_isfinite(f64::NEG_INFINITY, 0.0));
        assert!(!c_isfinite(0.0, f64::NAN));
        assert!(!c_isfinite(0.0, f64::NEG_INFINITY));
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/majit_rlib__rcomplex.rs"
    ));
}
