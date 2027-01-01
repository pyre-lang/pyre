//! `rpython/rlib/special_value.py` — special-value tables for rcomplex.
//!
//! Code to deal with special values (infinities, NaNs, ...).
//! The special types can be:

#![allow(non_upper_case_globals)]

/// Negative infinity.
pub const ST_NINF: usize = 0;
/// Negative finite number (nonzero).
pub const ST_NEG: usize = 1;
/// -0.
pub const ST_NZERO: usize = 2;
/// +0.
pub const ST_PZERO: usize = 3;
/// Positive finite number (nonzero).
pub const ST_POS: usize = 4;
/// Positive infinity.
pub const ST_PINF: usize = 5;
/// Not a Number.
pub const ST_NAN: usize = 6;

pub fn special_type(d: f64) -> usize {
    if d.is_nan() {
        ST_NAN
    } else if d.is_infinite() {
        if d > 0.0 { ST_PINF } else { ST_NINF }
    } else if d != 0.0 {
        if d > 0.0 { ST_POS } else { ST_NEG }
    } else if 1.0_f64.copysign(d) == 1.0 {
        ST_PZERO
    } else {
        ST_NZERO
    }
}

const P: f64 = std::f64::consts::PI;
const P14: f64 = 0.25 * std::f64::consts::PI;
const P12: f64 = 0.5 * std::f64::consts::PI;
const P34: f64 = 0.75 * std::f64::consts::PI;
pub const INF: f64 = 1e200 * 1e200;
pub const N: f64 = INF / INF;
const U: f64 = -9.5426319407711027e33;
// defined here instead of in the tuples below, because of a bug
// in pypy releases < 1.5
const Z: f64 = 0.0;
pub const NAN: f64 = N;

pub static acos_special_values: [[(f64, f64); 7]; 7] = [
    [
        (P34, INF),
        (P, INF),
        (P, INF),
        (P, -INF),
        (P, -INF),
        (P34, -INF),
        (N, INF),
    ],
    [
        (P12, INF),
        (U, U),
        (U, U),
        (U, U),
        (U, U),
        (P12, -INF),
        (N, N),
    ],
    [
        (P12, INF),
        (U, U),
        (P12, Z),
        (P12, -Z),
        (U, U),
        (P12, -INF),
        (P12, N),
    ],
    [
        (P12, INF),
        (U, U),
        (P12, Z),
        (P12, -Z),
        (U, U),
        (P12, -INF),
        (P12, N),
    ],
    [
        (P12, INF),
        (U, U),
        (U, U),
        (U, U),
        (U, U),
        (P12, -INF),
        (N, N),
    ],
    [
        (P14, INF),
        (Z, INF),
        (Z, INF),
        (Z, -INF),
        (Z, -INF),
        (P14, -INF),
        (N, INF),
    ],
    [(N, INF), (N, N), (N, N), (N, N), (N, N), (N, -INF), (N, N)],
];

// [3.15-spec] The imaginary part of `acosh(+-0 + nan i)` is `pi/2` ↔ PyPy
// has `nan`; evidence: `acosh1006` of `test/mathdata/cmath_testcases.txt`.
pub static acosh_special_values: [[(f64, f64); 7]; 7] = [
    [
        (INF, -P34),
        (INF, -P),
        (INF, -P),
        (INF, P),
        (INF, P),
        (INF, P34),
        (INF, N),
    ],
    [
        (INF, -P12),
        (U, U),
        (U, U),
        (U, U),
        (U, U),
        (INF, P12),
        (N, N),
    ],
    [
        (INF, -P12),
        (U, U),
        (Z, -P12),
        (Z, P12),
        (U, U),
        (INF, P12),
        (N, P12),
    ],
    [
        (INF, -P12),
        (U, U),
        (Z, -P12),
        (Z, P12),
        (U, U),
        (INF, P12),
        (N, P12),
    ],
    [
        (INF, -P12),
        (U, U),
        (U, U),
        (U, U),
        (U, U),
        (INF, P12),
        (N, N),
    ],
    [
        (INF, -P14),
        (INF, -Z),
        (INF, -Z),
        (INF, Z),
        (INF, Z),
        (INF, P14),
        (INF, N),
    ],
    [(INF, N), (N, N), (N, N), (N, N), (N, N), (INF, N), (N, N)],
];

pub static asinh_special_values: [[(f64, f64); 7]; 7] = [
    [
        (-INF, -P14),
        (-INF, -Z),
        (-INF, -Z),
        (-INF, Z),
        (-INF, Z),
        (-INF, P14),
        (-INF, N),
    ],
    [
        (-INF, -P12),
        (U, U),
        (U, U),
        (U, U),
        (U, U),
        (-INF, P12),
        (N, N),
    ],
    [
        (-INF, -P12),
        (U, U),
        (-Z, -Z),
        (-Z, Z),
        (U, U),
        (-INF, P12),
        (N, N),
    ],
    [
        (INF, -P12),
        (U, U),
        (Z, -Z),
        (Z, Z),
        (U, U),
        (INF, P12),
        (N, N),
    ],
    [
        (INF, -P12),
        (U, U),
        (U, U),
        (U, U),
        (U, U),
        (INF, P12),
        (N, N),
    ],
    [
        (INF, -P14),
        (INF, -Z),
        (INF, -Z),
        (INF, Z),
        (INF, Z),
        (INF, P14),
        (INF, N),
    ],
    [(INF, N), (N, N), (N, -Z), (N, Z), (N, N), (INF, N), (N, N)],
];

pub static atanh_special_values: [[(f64, f64); 7]; 7] = [
    [
        (-Z, -P12),
        (-Z, -P12),
        (-Z, -P12),
        (-Z, P12),
        (-Z, P12),
        (-Z, P12),
        (-Z, N),
    ],
    [
        (-Z, -P12),
        (U, U),
        (U, U),
        (U, U),
        (U, U),
        (-Z, P12),
        (N, N),
    ],
    [
        (-Z, -P12),
        (U, U),
        (-Z, -Z),
        (-Z, Z),
        (U, U),
        (-Z, P12),
        (-Z, N),
    ],
    [(Z, -P12), (U, U), (Z, -Z), (Z, Z), (U, U), (Z, P12), (Z, N)],
    [(Z, -P12), (U, U), (U, U), (U, U), (U, U), (Z, P12), (N, N)],
    [
        (Z, -P12),
        (Z, -P12),
        (Z, -P12),
        (Z, P12),
        (Z, P12),
        (Z, P12),
        (Z, N),
    ],
    [(Z, -P12), (N, N), (N, N), (N, N), (N, N), (Z, P12), (N, N)],
];

pub static log_special_values: [[(f64, f64); 7]; 7] = [
    [
        (INF, -P34),
        (INF, -P),
        (INF, -P),
        (INF, P),
        (INF, P),
        (INF, P34),
        (INF, N),
    ],
    [
        (INF, -P12),
        (U, U),
        (U, U),
        (U, U),
        (U, U),
        (INF, P12),
        (N, N),
    ],
    [
        (INF, -P12),
        (U, U),
        (-INF, -P),
        (-INF, P),
        (U, U),
        (INF, P12),
        (N, N),
    ],
    [
        (INF, -P12),
        (U, U),
        (-INF, -Z),
        (-INF, Z),
        (U, U),
        (INF, P12),
        (N, N),
    ],
    [
        (INF, -P12),
        (U, U),
        (U, U),
        (U, U),
        (U, U),
        (INF, P12),
        (N, N),
    ],
    [
        (INF, -P14),
        (INF, -Z),
        (INF, -Z),
        (INF, Z),
        (INF, Z),
        (INF, P14),
        (INF, N),
    ],
    [(INF, N), (N, N), (N, N), (N, N), (N, N), (INF, N), (N, N)],
];

pub static sqrt_special_values: [[(f64, f64); 7]; 7] = [
    [
        (INF, -INF),
        (Z, -INF),
        (Z, -INF),
        (Z, INF),
        (Z, INF),
        (INF, INF),
        (N, INF),
    ],
    [
        (INF, -INF),
        (U, U),
        (U, U),
        (U, U),
        (U, U),
        (INF, INF),
        (N, N),
    ],
    [
        (INF, -INF),
        (U, U),
        (Z, -Z),
        (Z, Z),
        (U, U),
        (INF, INF),
        (N, N),
    ],
    [
        (INF, -INF),
        (U, U),
        (Z, -Z),
        (Z, Z),
        (U, U),
        (INF, INF),
        (N, N),
    ],
    [
        (INF, -INF),
        (U, U),
        (U, U),
        (U, U),
        (U, U),
        (INF, INF),
        (N, N),
    ],
    [
        (INF, -INF),
        (INF, -Z),
        (INF, -Z),
        (INF, Z),
        (INF, Z),
        (INF, INF),
        (INF, N),
    ],
    [
        (INF, -INF),
        (N, N),
        (N, N),
        (N, N),
        (N, N),
        (INF, INF),
        (N, N),
    ],
];

pub static exp_special_values: [[(f64, f64); 7]; 7] = [
    [(Z, Z), (U, U), (Z, -Z), (Z, Z), (U, U), (Z, Z), (Z, Z)],
    [(N, N), (U, U), (U, U), (U, U), (U, U), (N, N), (N, N)],
    [(N, N), (U, U), (1.0, -Z), (1.0, Z), (U, U), (N, N), (N, N)],
    [(N, N), (U, U), (1.0, -Z), (1.0, Z), (U, U), (N, N), (N, N)],
    [(N, N), (U, U), (U, U), (U, U), (U, U), (N, N), (N, N)],
    [
        (INF, N),
        (U, U),
        (INF, -Z),
        (INF, Z),
        (U, U),
        (INF, N),
        (INF, N),
    ],
    [(N, N), (N, N), (N, -Z), (N, Z), (N, N), (N, N), (N, N)],
];

pub static cosh_special_values: [[(f64, f64); 7]; 7] = [
    [
        (INF, N),
        (U, U),
        (INF, Z),
        (INF, -Z),
        (U, U),
        (INF, N),
        (INF, N),
    ],
    [(N, N), (U, U), (U, U), (U, U), (U, U), (N, N), (N, N)],
    [(N, Z), (U, U), (1.0, Z), (1.0, -Z), (U, U), (N, Z), (N, Z)],
    [(N, Z), (U, U), (1.0, -Z), (1.0, Z), (U, U), (N, Z), (N, Z)],
    [(N, N), (U, U), (U, U), (U, U), (U, U), (N, N), (N, N)],
    [
        (INF, N),
        (U, U),
        (INF, -Z),
        (INF, Z),
        (U, U),
        (INF, N),
        (INF, N),
    ],
    [(N, N), (N, N), (N, Z), (N, Z), (N, N), (N, N), (N, N)],
];

pub static sinh_special_values: [[(f64, f64); 7]; 7] = [
    [
        (INF, N),
        (U, U),
        (-INF, -Z),
        (-INF, Z),
        (U, U),
        (INF, N),
        (INF, N),
    ],
    [(N, N), (U, U), (U, U), (U, U), (U, U), (N, N), (N, N)],
    [(Z, N), (U, U), (-Z, -Z), (-Z, Z), (U, U), (Z, N), (Z, N)],
    [(Z, N), (U, U), (Z, -Z), (Z, Z), (U, U), (Z, N), (Z, N)],
    [(N, N), (U, U), (U, U), (U, U), (U, U), (N, N), (N, N)],
    [
        (INF, N),
        (U, U),
        (INF, -Z),
        (INF, Z),
        (U, U),
        (INF, N),
        (INF, N),
    ],
    [(N, N), (N, N), (N, -Z), (N, Z), (N, N), (N, N), (N, N)],
];

// [3.15-spec] The real part of `tanh(+-0 + nan i)` is `+-0` ↔ PyPy has `nan`;
// evidence: `tanh1003` and `tanh1033` of `test/mathdata/cmath_testcases.txt`.
pub static tanh_special_values: [[(f64, f64); 7]; 7] = [
    [
        (-1.0, Z),
        (U, U),
        (-1.0, -Z),
        (-1.0, Z),
        (U, U),
        (-1.0, Z),
        (-1.0, Z),
    ],
    [(N, N), (U, U), (U, U), (U, U), (U, U), (N, N), (N, N)],
    [(N, N), (U, U), (-Z, -Z), (-Z, Z), (U, U), (N, N), (-Z, N)],
    [(N, N), (U, U), (Z, -Z), (Z, Z), (U, U), (N, N), (Z, N)],
    [(N, N), (U, U), (U, U), (U, U), (U, U), (N, N), (N, N)],
    [
        (1.0, Z),
        (U, U),
        (1.0, -Z),
        (1.0, Z),
        (U, U),
        (1.0, Z),
        (1.0, Z),
    ],
    [(N, N), (N, N), (N, -Z), (N, Z), (N, N), (N, N), (N, N)],
];

pub static rect_special_values: [[(f64, f64); 7]; 7] = [
    [
        (INF, N),
        (U, U),
        (-INF, Z),
        (-INF, -Z),
        (U, U),
        (INF, N),
        (INF, N),
    ],
    [(N, N), (U, U), (U, U), (U, U), (U, U), (N, N), (N, N)],
    [(Z, Z), (U, U), (-Z, Z), (-Z, -Z), (U, U), (Z, Z), (Z, Z)],
    [(Z, Z), (U, U), (Z, -Z), (Z, Z), (U, U), (Z, Z), (Z, Z)],
    [(N, N), (U, U), (U, U), (U, U), (U, U), (N, N), (N, N)],
    [
        (INF, N),
        (U, U),
        (INF, -Z),
        (INF, Z),
        (U, U),
        (INF, N),
        (INF, N),
    ],
    [(N, N), (N, N), (N, Z), (N, Z), (N, N), (N, N), (N, N)],
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn special_type_classifies_the_seven_kinds() {
        assert_eq!(special_type(f64::NEG_INFINITY), ST_NINF);
        assert_eq!(special_type(-2.5), ST_NEG);
        assert_eq!(special_type(-0.0), ST_NZERO);
        assert_eq!(special_type(0.0), ST_PZERO);
        assert_eq!(special_type(2.5), ST_POS);
        assert_eq!(special_type(f64::INFINITY), ST_PINF);
        assert_eq!(special_type(f64::NAN), ST_NAN);
    }

    #[test]
    fn acosh_special_values_signed_zero() {
        // special_value.py: copysign(1., acosh_special_values[5][2][1]) == -1.
        assert_eq!(1.0_f64.copysign(acosh_special_values[5][2].1), -1.0);
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/majit_rlib__special_value.rs"
    ));
}
