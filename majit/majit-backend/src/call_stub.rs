//! C-ABI call stub dispatch shared between backends.
//!
//! `bh_call_i_dispatch` mirrors `rpython/jit/backend/llsupport/llmodel.py bh_call_i call_stub_i`:
//! it materializes a typed `extern "C" fn` from a raw funcptr and forwards
//! arguments in the calldescr declaration order preserved by `arg_classes`.
//! `bh_call_f_dispatch` and `bh_call_v_dispatch` are the float-returning and
//! void-returning parallels for `llmodel.py bh_call_f` and
//! `llmodel.py bh_call_v`.
//!
//! Upstream `descr.py:574` builds the generated call expression by walking
//! `self.arg_classes`, and `descr.py` builds `FuncType(ARGS, RESULT)`
//! from that same ordered class list. Matching that shape is required by the
//! Microsoft x64 positional-slot convention and is also correct under SysV and
//! AAPCS.

use majit_jitcode::codewriter::insns::MAX_HOST_CALL_ARITY;
use majit_jitcode::jitcode::{BhCallDescr, BhCallStub};

/// `descr.py TYPE()` collapsed to the C-ABI register classes the dispatch
/// table can express: `'i'`, `'r'` and `'L'` (`lltype.Signed`,
/// `llmemory.GCREF`, `lltype.SignedLongLong`) pass in an integer register;
/// `'f'` (`lltype.Float`) passes as `f64`; `'S'` (`lltype.SingleFloat`)
/// passes as `f32`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ArgClass {
    Int,
    Float,
    Single,
}

/// Class-sequence table shared by `bh_call_i_dispatch`, `bh_call_f_dispatch`,
/// and `bh_call_v_dispatch`. Each row is one monomorphic stub module; the
/// same list is the match in `lookup_stub_*` and the arms `dispatch_classes_body!`
/// used to inline. `$ret` plugs into both the function-pointer signature
/// and the dispatch function's return type.
///
/// `descr.py` / `descr.py CallDescr.create_call_stub` parity: the signature
/// is built in `arg_classes` declaration order, so `fn(f64, i64)` is dispatched
/// as `extern "C" fn(f64, i64)` rather than a class-blind
/// `extern "C" fn(i64, f64)`. That preserves SysV/AAPCS register-file order
/// and the Microsoft x64 positional argument slots alike.
///
/// Coverage: every ordered sequence up to 5 arguments, the same sequences
/// after a leading `Int` (the funcptr word of `BhCallDescr::fn_ptr_stub`), plus
/// the all-`Int` sequences on to `MAX_HOST_CALL_ARITY`. The float-carrying bound is mirrored
/// by `majit_jitcode::codewriter::jitcode::MAX_FLOAT_CARRYING_CALL_ARITY`,
/// which flags such a signature where the calldescr is built instead of at the
/// deopt that first runs it; widening the arms here means raising it there in
/// the same change (`majit-translate` cannot call into `majit-backend`, so the
/// bound is stated on both sides rather than shared).
macro_rules! invoke_ty {
    (Int) => {
        i64
    };
    (Float) => {
        f64
    };
    (Single) => {
        f32
    };
}

macro_rules! invoke_arg {
    (Int, $a:ident, $i:tt) => {
        $a[$i]
    };
    (Float, $a:ident, $i:tt) => {
        f64::from_bits($a[$i] as u64)
    };
    (Single, $a:ident, $i:tt) => {
        f32::from_bits($a[$i] as u32)
    };
}

macro_rules! invoke_with_idx {
    ($f:ident, $a:ident) => {{
        let _ = $a;
        $f()
    }};
    ($f:ident, $a:ident, $c0:ident) => {
        $f(invoke_arg!($c0, $a, 0))
    };
    ($f:ident, $a:ident, $c0:ident, $c1:ident) => {
        $f(invoke_arg!($c0, $a, 0), invoke_arg!($c1, $a, 1))
    };
    ($f:ident, $a:ident, $c0:ident, $c1:ident, $c2:ident) => {
        $f(
            invoke_arg!($c0, $a, 0),
            invoke_arg!($c1, $a, 1),
            invoke_arg!($c2, $a, 2),
        )
    };
    ($f:ident, $a:ident, $c0:ident, $c1:ident, $c2:ident, $c3:ident) => {
        $f(
            invoke_arg!($c0, $a, 0),
            invoke_arg!($c1, $a, 1),
            invoke_arg!($c2, $a, 2),
            invoke_arg!($c3, $a, 3),
        )
    };
    ($f:ident, $a:ident, $c0:ident, $c1:ident, $c2:ident, $c3:ident, $c4:ident) => {
        $f(
            invoke_arg!($c0, $a, 0),
            invoke_arg!($c1, $a, 1),
            invoke_arg!($c2, $a, 2),
            invoke_arg!($c3, $a, 3),
            invoke_arg!($c4, $a, 4),
        )
    };
    ($f:ident, $a:ident, $c0:ident, $c1:ident, $c2:ident, $c3:ident, $c4:ident, $c5:ident) => {
        $f(
            invoke_arg!($c0, $a, 0),
            invoke_arg!($c1, $a, 1),
            invoke_arg!($c2, $a, 2),
            invoke_arg!($c3, $a, 3),
            invoke_arg!($c4, $a, 4),
            invoke_arg!($c5, $a, 5),
        )
    };
    ($f:ident, $a:ident, $c0:ident, $c1:ident, $c2:ident, $c3:ident, $c4:ident, $c5:ident, $c6:ident) => {
        $f(
            invoke_arg!($c0, $a, 0),
            invoke_arg!($c1, $a, 1),
            invoke_arg!($c2, $a, 2),
            invoke_arg!($c3, $a, 3),
            invoke_arg!($c4, $a, 4),
            invoke_arg!($c5, $a, 5),
            invoke_arg!($c6, $a, 6),
        )
    };
    ($f:ident, $a:ident, $c0:ident, $c1:ident, $c2:ident, $c3:ident, $c4:ident, $c5:ident, $c6:ident, $c7:ident) => {
        $f(
            invoke_arg!($c0, $a, 0),
            invoke_arg!($c1, $a, 1),
            invoke_arg!($c2, $a, 2),
            invoke_arg!($c3, $a, 3),
            invoke_arg!($c4, $a, 4),
            invoke_arg!($c5, $a, 5),
            invoke_arg!($c6, $a, 6),
            invoke_arg!($c7, $a, 7),
        )
    };
    ($f:ident, $a:ident, $c0:ident, $c1:ident, $c2:ident, $c3:ident, $c4:ident, $c5:ident, $c6:ident, $c7:ident, $c8:ident) => {
        $f(
            invoke_arg!($c0, $a, 0),
            invoke_arg!($c1, $a, 1),
            invoke_arg!($c2, $a, 2),
            invoke_arg!($c3, $a, 3),
            invoke_arg!($c4, $a, 4),
            invoke_arg!($c5, $a, 5),
            invoke_arg!($c6, $a, 6),
            invoke_arg!($c7, $a, 7),
            invoke_arg!($c8, $a, 8),
        )
    };
    ($f:ident, $a:ident, $c0:ident, $c1:ident, $c2:ident, $c3:ident, $c4:ident, $c5:ident, $c6:ident, $c7:ident, $c8:ident, $c9:ident) => {
        $f(
            invoke_arg!($c0, $a, 0),
            invoke_arg!($c1, $a, 1),
            invoke_arg!($c2, $a, 2),
            invoke_arg!($c3, $a, 3),
            invoke_arg!($c4, $a, 4),
            invoke_arg!($c5, $a, 5),
            invoke_arg!($c6, $a, 6),
            invoke_arg!($c7, $a, 7),
            invoke_arg!($c8, $a, 8),
            invoke_arg!($c9, $a, 9),
        )
    };
    ($f:ident, $a:ident, $c0:ident, $c1:ident, $c2:ident, $c3:ident, $c4:ident, $c5:ident, $c6:ident, $c7:ident, $c8:ident, $c9:ident, $c10:ident) => {
        $f(
            invoke_arg!($c0, $a, 0),
            invoke_arg!($c1, $a, 1),
            invoke_arg!($c2, $a, 2),
            invoke_arg!($c3, $a, 3),
            invoke_arg!($c4, $a, 4),
            invoke_arg!($c5, $a, 5),
            invoke_arg!($c6, $a, 6),
            invoke_arg!($c7, $a, 7),
            invoke_arg!($c8, $a, 8),
            invoke_arg!($c9, $a, 9),
            invoke_arg!($c10, $a, 10),
        )
    };
    ($f:ident, $a:ident, $c0:ident, $c1:ident, $c2:ident, $c3:ident, $c4:ident, $c5:ident, $c6:ident, $c7:ident, $c8:ident, $c9:ident, $c10:ident, $c11:ident) => {
        $f(
            invoke_arg!($c0, $a, 0),
            invoke_arg!($c1, $a, 1),
            invoke_arg!($c2, $a, 2),
            invoke_arg!($c3, $a, 3),
            invoke_arg!($c4, $a, 4),
            invoke_arg!($c5, $a, 5),
            invoke_arg!($c6, $a, 6),
            invoke_arg!($c7, $a, 7),
            invoke_arg!($c8, $a, 8),
            invoke_arg!($c9, $a, 9),
            invoke_arg!($c10, $a, 10),
            invoke_arg!($c11, $a, 11),
        )
    };
    ($f:ident, $a:ident, $c0:ident, $c1:ident, $c2:ident, $c3:ident, $c4:ident, $c5:ident, $c6:ident, $c7:ident, $c8:ident, $c9:ident, $c10:ident, $c11:ident, $c12:ident) => {
        $f(
            invoke_arg!($c0, $a, 0),
            invoke_arg!($c1, $a, 1),
            invoke_arg!($c2, $a, 2),
            invoke_arg!($c3, $a, 3),
            invoke_arg!($c4, $a, 4),
            invoke_arg!($c5, $a, 5),
            invoke_arg!($c6, $a, 6),
            invoke_arg!($c7, $a, 7),
            invoke_arg!($c8, $a, 8),
            invoke_arg!($c9, $a, 9),
            invoke_arg!($c10, $a, 10),
            invoke_arg!($c11, $a, 11),
            invoke_arg!($c12, $a, 12),
        )
    };
    ($f:ident, $a:ident, $c0:ident, $c1:ident, $c2:ident, $c3:ident, $c4:ident, $c5:ident, $c6:ident, $c7:ident, $c8:ident, $c9:ident, $c10:ident, $c11:ident, $c12:ident, $c13:ident) => {
        $f(
            invoke_arg!($c0, $a, 0),
            invoke_arg!($c1, $a, 1),
            invoke_arg!($c2, $a, 2),
            invoke_arg!($c3, $a, 3),
            invoke_arg!($c4, $a, 4),
            invoke_arg!($c5, $a, 5),
            invoke_arg!($c6, $a, 6),
            invoke_arg!($c7, $a, 7),
            invoke_arg!($c8, $a, 8),
            invoke_arg!($c9, $a, 9),
            invoke_arg!($c10, $a, 10),
            invoke_arg!($c11, $a, 11),
            invoke_arg!($c12, $a, 12),
            invoke_arg!($c13, $a, 13),
        )
    };
    ($f:ident, $a:ident, $c0:ident, $c1:ident, $c2:ident, $c3:ident, $c4:ident, $c5:ident, $c6:ident, $c7:ident, $c8:ident, $c9:ident, $c10:ident, $c11:ident, $c12:ident, $c13:ident, $c14:ident) => {
        $f(
            invoke_arg!($c0, $a, 0),
            invoke_arg!($c1, $a, 1),
            invoke_arg!($c2, $a, 2),
            invoke_arg!($c3, $a, 3),
            invoke_arg!($c4, $a, 4),
            invoke_arg!($c5, $a, 5),
            invoke_arg!($c6, $a, 6),
            invoke_arg!($c7, $a, 7),
            invoke_arg!($c8, $a, 8),
            invoke_arg!($c9, $a, 9),
            invoke_arg!($c10, $a, 10),
            invoke_arg!($c11, $a, 11),
            invoke_arg!($c12, $a, 12),
            invoke_arg!($c13, $a, 13),
            invoke_arg!($c14, $a, 14),
        )
    };
    ($f:ident, $a:ident, $c0:ident, $c1:ident, $c2:ident, $c3:ident, $c4:ident, $c5:ident, $c6:ident, $c7:ident, $c8:ident, $c9:ident, $c10:ident, $c11:ident, $c12:ident, $c13:ident, $c14:ident, $c15:ident) => {
        $f(
            invoke_arg!($c0, $a, 0),
            invoke_arg!($c1, $a, 1),
            invoke_arg!($c2, $a, 2),
            invoke_arg!($c3, $a, 3),
            invoke_arg!($c4, $a, 4),
            invoke_arg!($c5, $a, 5),
            invoke_arg!($c6, $a, 6),
            invoke_arg!($c7, $a, 7),
            invoke_arg!($c8, $a, 8),
            invoke_arg!($c9, $a, 9),
            invoke_arg!($c10, $a, 10),
            invoke_arg!($c11, $a, 11),
            invoke_arg!($c12, $a, 12),
            invoke_arg!($c13, $a, 13),
            invoke_arg!($c14, $a, 14),
            invoke_arg!($c15, $a, 15),
        )
    };
}

macro_rules! invoke_stub {
    ($func:ident, $args:ident, $ret:ty $(, $class:ident)*) => {{
        let f: unsafe extern "C" fn($(invoke_ty!($class)),*) -> $ret =
            std::mem::transmute($func);
        invoke_with_idx!(f, $args $(, $class)*)
    }};
}

/// `longlong.singlefloat2int`: `rffi.cast(Signed, uint32)` via `intmask`.
fn singlefloat2int(value: f32) -> i64 {
    let bits = value.to_bits();
    if cfg!(target_pointer_width = "32") {
        bits as i32 as i64
    } else {
        bits as i64
    }
}

/// One module per ABI sequence: `call_i` / `call_f` / `call_v` are the
/// monomorphic stubs `descr.py CallDescr.create_call_stub` would emit.
/// `dispatch_classes_body!` is this table (via `lookup_stub_*`).
macro_rules! call_sig_table {
    ($apply:ident) => {
        $apply! {
        Z {  }
        I { Int }
        F { Float }
        II { Int, Int }
        IF { Int, Float }
        FI { Float, Int }
        FF { Float, Float }
        III { Int, Int, Int }
        IIF { Int, Int, Float }
        IFI { Int, Float, Int }
        IFF { Int, Float, Float }
        FII { Float, Int, Int }
        FIF { Float, Int, Float }
        FFI { Float, Float, Int }
        FFF { Float, Float, Float }
        IIII { Int, Int, Int, Int }
        IIIF { Int, Int, Int, Float }
        IIFI { Int, Int, Float, Int }
        IIFF { Int, Int, Float, Float }
        IFII { Int, Float, Int, Int }
        IFIF { Int, Float, Int, Float }
        IFFI { Int, Float, Float, Int }
        IFFF { Int, Float, Float, Float }
        FIII { Float, Int, Int, Int }
        FIIF { Float, Int, Int, Float }
        FIFI { Float, Int, Float, Int }
        FIFF { Float, Int, Float, Float }
        FFII { Float, Float, Int, Int }
        FFIF { Float, Float, Int, Float }
        FFFI { Float, Float, Float, Int }
        FFFF { Float, Float, Float, Float }
        IIIII { Int, Int, Int, Int, Int }
        IIIIF { Int, Int, Int, Int, Float }
        IIIFI { Int, Int, Int, Float, Int }
        IIIFF { Int, Int, Int, Float, Float }
        IIFII { Int, Int, Float, Int, Int }
        IIFIF { Int, Int, Float, Int, Float }
        IIFFI { Int, Int, Float, Float, Int }
        IIFFF { Int, Int, Float, Float, Float }
        IFIII { Int, Float, Int, Int, Int }
        IFIIF { Int, Float, Int, Int, Float }
        IFIFI { Int, Float, Int, Float, Int }
        IFIFF { Int, Float, Int, Float, Float }
        IFFII { Int, Float, Float, Int, Int }
        IFFIF { Int, Float, Float, Int, Float }
        IFFFI { Int, Float, Float, Float, Int }
        IFFFF { Int, Float, Float, Float, Float }
        FIIII { Float, Int, Int, Int, Int }
        FIIIF { Float, Int, Int, Int, Float }
        FIIFI { Float, Int, Int, Float, Int }
        FIIFF { Float, Int, Int, Float, Float }
        FIFII { Float, Int, Float, Int, Int }
        FIFIF { Float, Int, Float, Int, Float }
        FIFFI { Float, Int, Float, Float, Int }
        FIFFF { Float, Int, Float, Float, Float }
        FFIII { Float, Float, Int, Int, Int }
        FFIIF { Float, Float, Int, Int, Float }
        FFIFI { Float, Float, Int, Float, Int }
        FFIFF { Float, Float, Int, Float, Float }
        FFFII { Float, Float, Float, Int, Int }
        FFFIF { Float, Float, Float, Int, Float }
        FFFFI { Float, Float, Float, Float, Int }
        FFFFF { Float, Float, Float, Float, Float }
        IIIIIF { Int, Int, Int, Int, Int, Float }
        IIIIFI { Int, Int, Int, Int, Float, Int }
        IIIIFF { Int, Int, Int, Int, Float, Float }
        IIIFII { Int, Int, Int, Float, Int, Int }
        IIIFIF { Int, Int, Int, Float, Int, Float }
        IIIFFI { Int, Int, Int, Float, Float, Int }
        IIIFFF { Int, Int, Int, Float, Float, Float }
        IIFIII { Int, Int, Float, Int, Int, Int }
        IIFIIF { Int, Int, Float, Int, Int, Float }
        IIFIFI { Int, Int, Float, Int, Float, Int }
        IIFIFF { Int, Int, Float, Int, Float, Float }
        IIFFII { Int, Int, Float, Float, Int, Int }
        IIFFIF { Int, Int, Float, Float, Int, Float }
        IIFFFI { Int, Int, Float, Float, Float, Int }
        IIFFFF { Int, Int, Float, Float, Float, Float }
        IFIIII { Int, Float, Int, Int, Int, Int }
        IFIIIF { Int, Float, Int, Int, Int, Float }
        IFIIFI { Int, Float, Int, Int, Float, Int }
        IFIIFF { Int, Float, Int, Int, Float, Float }
        IFIFII { Int, Float, Int, Float, Int, Int }
        IFIFIF { Int, Float, Int, Float, Int, Float }
        IFIFFI { Int, Float, Int, Float, Float, Int }
        IFIFFF { Int, Float, Int, Float, Float, Float }
        IFFIII { Int, Float, Float, Int, Int, Int }
        IFFIIF { Int, Float, Float, Int, Int, Float }
        IFFIFI { Int, Float, Float, Int, Float, Int }
        IFFIFF { Int, Float, Float, Int, Float, Float }
        IFFFII { Int, Float, Float, Float, Int, Int }
        IFFFIF { Int, Float, Float, Float, Int, Float }
        IFFFFI { Int, Float, Float, Float, Float, Int }
        IFFFFF { Int, Float, Float, Float, Float, Float }
        I6 { Int, Int, Int, Int, Int, Int }
        I7 { Int, Int, Int, Int, Int, Int, Int }
        I8 { Int, Int, Int, Int, Int, Int, Int, Int }
        I9 { Int, Int, Int, Int, Int, Int, Int, Int, Int }
        I10 { Int, Int, Int, Int, Int, Int, Int, Int, Int, Int }
        I11 { Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int }
        I12 { Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int }
        I13 { Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int }
        I14 { Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int }
        I15 { Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int }
        I16 { Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int, Int }
        }
    };
}

macro_rules! define_call_sig_stubs {
    ($($name:ident { $($class:ident),* })*) => {
        fn lookup_stub_i(classes: &[ArgClass]) -> unsafe fn(usize, &[i64]) -> i64 {
            match classes {
                $(
                    [$(ArgClass::$class),*] => {
                        unsafe fn stub(func: usize, args: &[i64]) -> i64 {
                            unsafe { invoke_stub!(func, args, i64 $(, $class)*) }
                        }
                        stub
                    }
                )*
                classes => lookup_single_i(classes),
            }
        }

        fn lookup_stub_f(classes: &[ArgClass]) -> unsafe fn(usize, &[i64]) -> f64 {
            match classes {
                $(
                    [$(ArgClass::$class),*] => {
                        unsafe fn stub(func: usize, args: &[i64]) -> f64 {
                            unsafe { invoke_stub!(func, args, f64 $(, $class)*) }
                        }
                        stub
                    }
                )*
                classes => lookup_single_f(classes),
            }
        }

        fn lookup_stub_v(classes: &[ArgClass]) -> unsafe fn(usize, &[i64]) {
            match classes {
                $(
                    [$(ArgClass::$class),*] => {
                        unsafe fn stub(func: usize, args: &[i64]) {
                            unsafe { invoke_stub!(func, args, () $(, $class)*) }
                        }
                        stub
                    }
                )*
                classes => lookup_single_v(classes),
            }
        }

        fn lookup_stub_s(classes: &[ArgClass]) -> unsafe fn(usize, &[i64]) -> i64 {
            match classes {
                $(
                    [$(ArgClass::$class),*] => {
                        unsafe fn stub(func: usize, args: &[i64]) -> i64 {
                            let value: f32 =
                                unsafe { invoke_stub!(func, args, f32 $(, $class)*) };
                            singlefloat2int(value)
                        }
                        stub
                    }
                )*
                classes => lookup_single_s(classes),
            }
        }
    };
}

include!(concat!(env!("OUT_DIR"), "/single_stubs.rs"));

fn unsupported_call_sig(classes: &[ArgClass]) -> ! {
    // `descr.py CallDescr.create_call_stub` generates a
    // per-calldescr stub at translation time, so every class
    // sequence has a matching extern "C" signature. Rust has no
    // translation-time codegen equivalent here, so the dispatch
    // is a hand-rolled class-sequence table. Convergence path:
    // wire libffi (or an ABI adapter) so any sequence is
    // dispatchable; until then, callees outside the table panic
    // instead of silently corrupting registers.
    panic!(
        "bh_call dispatch: unsupported arg class sequence {classes:?}; \
         needs libffi for general dispatch"
    );
}

call_sig_table!(define_call_sig_stubs);

/// The static stub table has every `Int`/`Float` sequence through arity 5, the
/// same sequences after a leading `Int`, every sequence that contains `Single`
/// through arity 5, and all-`Int` through [`MAX_HOST_CALL_ARITY`].
/// `majit_jitcode::codewriter::jitcode::call_classes_dispatchable` states the
/// same set over `arg_classes`.
pub fn call_stub_arm_exists(classes: &[ArgClass]) -> bool {
    let n = classes.len();
    if classes.contains(&ArgClass::Single) {
        return n <= 5;
    }
    n <= MAX_HOST_CALL_ARITY
        && (!classes.contains(&ArgClass::Float)
            || n <= 5
            || (n == 6 && classes[0] == ArgClass::Int))
}

/// Residual `cpu.bh_call_*` must see `_we_are_jitted == 0`
/// (`rlib/jit.py` `CDefinedIntSymbolic('0 /* we are not jitted here */')`).
/// Tracing / blackhole jitcode dispatch hold [`crate::JittedGuard`]; the stub
/// is the residual object file `descr.py` `create_call_stub` produces.
#[inline]
fn residual_call<R>(f: impl FnOnce() -> R) -> R {
    crate::JittedGuard::with_residual_helper(f)
}

fn wasm_residual_host_call(
    func: usize,
    args: &[i64],
    classes: &[ArgClass],
    result: char,
    result_signed: bool,
    result_size: usize,
) -> Option<i64> {
    residual_host_call()
        .and_then(|hook| hook(func, args, classes, result, result_signed, result_size))
}

/// `llmodel.py bh_call_i` and `bh_call_r` share `lookup_stub_i`: both results
/// are a machine word. `result` is `'i'` or `'r'`, the class the host hook
/// compares with the table signature.
unsafe fn dispatch_word_stub(func: usize, classes: &[ArgClass], args: &[i64], result: char) -> i64 {
    residual_call(|| {
        assert_eq!(
            classes.len(),
            args.len(),
            "bh_call dispatch: class sequence and positional arg list length differ"
        );
        if let Some(value) = wasm_residual_host_call(func, args, classes, result, false, 8) {
            return value;
        }
        unsafe { (lookup_stub_i(classes))(func, args) }
    })
}

/// llmodel.py bh_call_i call_stub_i: ABI-correct dispatch in calldescr declaration
/// order.
///
/// Safety: `func` must be a valid function pointer matching `classes`, i.e. an
/// `extern "C" fn(...) -> i64` whose parameter list is the same ordered
/// Int/Float sequence and whose float slots are carried in `args` as
/// `f64::to_bits`.
///
/// The `-> i64` is a requirement on the target, not a convenience of the
/// transmute: this reads the whole return register, and a callee whose result
/// is narrower leaves the bits above it undefined. `#[jit_interp]` meets it by
/// registering a widening shim in place of such a target — see
/// `majit_ir::CallResultWord`.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
/// wasm32 `call_indirect` type-checks the callee against the descr FUNC.
/// `descr.py` `CallDescr.create_call_stub` builds that type from the same
/// FUNC the calldescr came from, and every published target has that wasm
/// type. A callee with no single wasm function type, or a host import outside
/// the guest table, is handled by the host hook.
pub unsafe fn bh_call_i_dispatch(func: usize, classes: &[ArgClass], args: &[i64]) -> i64 {
    unsafe { dispatch_word_stub(func, classes, args, 'i') }
}

/// `llmodel.py bh_call_r`. The target returns one pointer word; a missing
/// value is the null word. Shares `dispatch_word_stub` with `bh_call_i`.
/// The published target's wasm type is that word. A callee with no single
/// wasm function type stays on the host hook.
///
/// # Safety
/// `func` must match `classes` and return one pointer word.
pub unsafe fn bh_call_r_dispatch(func: usize, classes: &[ArgClass], args: &[i64]) -> i64 {
    unsafe { dispatch_word_stub(func, classes, args, 'r') }
}

/// llmodel.py bh_call_v: void-typed parallel of `bh_call_i_dispatch`.
///
/// Safety: `func` must be a valid function pointer matching `classes`.
/// `descr.py create_call_stub` builds a real void-returning stub for
/// `RESULT == lltype.Void`; calling such a function through an `i64`-returning
/// transmute reads garbage from rax/x0, so the canonical
/// `BC_RESIDUAL_CALL_*_V` blackhole/trace path must use this dispatcher.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn bh_call_v_dispatch(func: usize, classes: &[ArgClass], args: &[i64]) {
    residual_call(|| {
        assert_eq!(
            classes.len(),
            args.len(),
            "bh_call dispatch: class sequence and positional arg list length differ"
        );
        if wasm_residual_host_call(func, args, classes, 'v', false, 0).is_some() {
            return;
        }
        unsafe { (lookup_stub_v(classes))(func, args) }
    })
}

/// llmodel.py bh_call_f: f64-typed parallel of `bh_call_i_dispatch`.
///
/// Safety: `func` must be a valid function pointer matching `classes`.
/// `descr.py create_call_stub` generates a real f64-returning stub for
/// `RESULT == lltype.Float`; the C ABI returns f64 in xmm0 / d0 rather than
/// rax / x0, so an `i64`-typed transmute would read uninitialized integer-bank
/// state.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn bh_call_f_dispatch(func: usize, classes: &[ArgClass], args: &[i64]) -> f64 {
    residual_call(|| {
        assert_eq!(
            classes.len(),
            args.len(),
            "bh_call dispatch: class sequence and positional arg list length differ"
        );
        if let Some(bits) = wasm_residual_host_call(func, args, classes, 'f', false, 8) {
            return f64::from_bits(bits as u64);
        }
        unsafe { (lookup_stub_f(classes))(func, args) }
    })
}

/// The ordered class sequence and matching positional argument list that
/// [`collect_call_args`] hands to `bh_call_*_dispatch`.
///
/// Fixed-size so a residual call allocates nothing. `MAX_HOST_CALL_ARITY` is
/// the same bound the dispatch table's all-`Int` arms stop at, so a signature
/// that does not fit here has no arm either.
pub struct CallArgs {
    classes: [ArgClass; MAX_HOST_CALL_ARITY],
    args: [i64; MAX_HOST_CALL_ARITY],
    len: usize,
}

impl CallArgs {
    fn with_arity(arity: usize) -> Self {
        assert!(
            arity <= MAX_HOST_CALL_ARITY,
            "bh_call dispatch: {arity} arguments exceeds MAX_HOST_CALL_ARITY \
             ({MAX_HOST_CALL_ARITY}); the dispatch table has no arm this wide"
        );
        Self {
            classes: [ArgClass::Int; MAX_HOST_CALL_ARITY],
            args: [0; MAX_HOST_CALL_ARITY],
            len: 0,
        }
    }

    fn push(&mut self, class: ArgClass, arg: i64) {
        self.classes[self.len] = class;
        self.args[self.len] = arg;
        self.len += 1;
    }

    pub fn classes(&self) -> &[ArgClass] {
        &self.classes[..self.len]
    }

    pub fn args(&self) -> &[i64] {
        &self.args[..self.len]
    }
}

/// `descr.py` `assert self.result_type in return_type` — the half of
/// `verify_types` that [`collect_call_args`] does not cover.
///
/// `accepted` is the caller's `return_type`, the literal each `bh_call_*`
/// passes in `llmodel.py/822/828/835`: `"iS"` (`history.INT + 'S'`),
/// `"r"`, `"fL"` (`history.FLOAT + 'L'`) and `"v"`.
///
/// This is not redundant with the argument-class check. Nothing on the call
/// path reads `result_type` to pick a dispatcher: the blackhole reaches one of
/// the four entry points because the codewriter emitted
/// `residual_call_*_i/_r/_f/_v`, so the two records can disagree. They
/// disagree silently — the dispatcher would read the callee's result out of
/// the register file the *opcode* named while the callee returned it in the
/// one `result_type` names, e.g. an f64 result taken from `rax`. Comparing
/// them here is what makes that a failure rather than a garbage value.
///
/// `debug_assert` mirrors upstream's `if not we_are_translated():` guard at
/// each call site — a translated JIT does not run this. `majit-backend` is not
/// one of the LLBC-extracted crates, so a release build really does drop it.
///
/// A NULL function pointer is rejected by every `bh_call_*` entry before this
/// check.  `llmodel.py::bh_call_i/r/f/v` has no fake-success path for a missing
/// callee; callers that carry `JitCode.fnaddr == None` must abort before backend
/// dispatch.
pub fn verify_result_type(result_type: char, accepted: &str) {
    debug_assert!(
        accepted.contains(result_type),
        "BhCallDescr.verify_types: result_type {result_type:?} is not one of {accepted:?}; \
         the emitted residual_call opcode and the calldescr disagree about the return register"
    );
}

/// `descr.py process(c)`: one bank load at this declaration position.
/// `I` is `args_i[k]`, `R` is `args_r[k]`, `F` is `args_f[k]` (bits).
macro_rules! bank_ty {
    (I) => {
        i64
    };
    (R) => {
        i64
    };
    (F) => {
        f64
    };
}

macro_rules! bank_load {
    (I, $i:ident, $r:ident, $f:ident, $ii:ident, $ri:ident, $fi:ident) => {{
        let v = $i[$ii];
        $ii += 1;
        v
    }};
    (R, $i:ident, $r:ident, $f:ident, $ii:ident, $ri:ident, $fi:ident) => {{
        let v = $r[$ri];
        $ri += 1;
        v
    }};
    (F, $i:ident, $r:ident, $f:ident, $ii:ident, $ri:ident, $fi:ident) => {{
        let v = f64::from_bits($f[$fi] as u64);
        $fi += 1;
        v
    }};
}

macro_rules! bank_invoke_i {
    ($func:ident, $i:ident, $r:ident, $f:ident $(, $bank:ident)*) => {{
        #[allow(unused_variables, unused_assignments, unused_mut)]
        {
            let mut ii = 0usize;
            let mut ri = 0usize;
            let mut fi = 0usize;
            let fp: unsafe extern "C" fn($(bank_ty!($bank)),*) -> i64 =
                std::mem::transmute($func);
            fp($(bank_load!($bank, $i, $r, $f, ii, ri, fi)),*)
        }
    }};
}

/// Monomorphic `call_stub(func, args_i, args_r, args_f)` for integer
/// `arg_classes` of length 0..=4. `descr.py create_call_stub` source-generates
/// one such function per CallDescr; this table is that product keyed by
/// `arg_classes`, not a call-site special case.
macro_rules! define_lookup_bank_stub_i {
    ($(($classes:literal $(, $bank:ident)*)),* $(,)?) => {
        fn lookup_bank_stub_i(
            arg_classes: &str,
        ) -> Option<unsafe fn(usize, &[i64], &[i64], &[i64]) -> i64> {
            match arg_classes {
                $($classes => Some({
                    #[allow(unused_variables)]
                    unsafe fn stub(
                        func: usize,
                        args_i: &[i64],
                        args_r: &[i64],
                        args_f: &[i64],
                    ) -> i64 {
                        unsafe { bank_invoke_i!(func, args_i, args_r, args_f $(, $bank)*) }
                    }
                    stub
                }),)*
                _ => None,
            }
        }
    };
}

define_lookup_bank_stub_i! {
    (""),
    ("i", I),
    ("r", R),
    ("ii", I, I),
    ("ir", I, R),
    ("ri", R, I),
    ("rr", R, R),
    ("iii", I, I, I),
    ("iir", I, I, R),
    ("iri", I, R, I),
    ("irr", I, R, R),
    ("rii", R, I, I),
    ("rir", R, I, R),
    ("rri", R, R, I),
    ("rrr", R, R, R),
    ("iiii", I, I, I, I),
    ("iiir", I, I, I, R),
    ("iiri", I, I, R, I),
    ("iirr", I, I, R, R),
    ("irii", I, R, I, I),
    ("irir", I, R, I, R),
    ("irri", I, R, R, I),
    ("irrr", I, R, R, R),
    ("riii", R, I, I, I),
    ("riir", R, I, I, R),
    ("riri", R, I, R, I),
    ("rirr", R, I, R, R),
    ("rrii", R, R, I, I),
    ("rrir", R, R, I, R),
    ("rrri", R, R, R, I),
    ("rrrr", R, R, R, R),
}

/// `descr.py CallDescr.create_call_stub`: walk `arg_classes` once, pick the
/// monomorphic ABI stub, and record the bank mapping. `verify_result_type`
/// and the `verify_types` count of each class run here, not per call.
pub fn create_call_stub(arg_classes: &str, result_type: char) -> BhCallStub {
    let accepted = match result_type {
        'i' | 'S' => "iS",
        'r' => "r",
        'f' | 'L' => "fL",
        'v' => "v",
        _ => "",
    };
    verify_result_type(result_type, accepted);

    let mut slots = [0u8; MAX_HOST_CALL_ARITY];
    let mut classes_buf = [ArgClass::Int; MAX_HOST_CALL_ARITY];
    let mut arity = 0u8;
    let mut expect_i = 0u8;
    let mut expect_r = 0u8;
    let mut expect_f = 0u8;
    let mut ii = 0u8;
    let mut ri = 0u8;
    let mut fi = 0u8;

    for c in arg_classes.chars() {
        if arity as usize >= MAX_HOST_CALL_ARITY {
            panic!(
                "bh_call dispatch: {} arguments exceeds MAX_HOST_CALL_ARITY \
                 ({MAX_HOST_CALL_ARITY}); the dispatch table has no arm this wide",
                arity as usize + 1
            );
        }
        let (bank, class) = match c {
            'i' => (BhCallStub::BANK_I, ArgClass::Int),
            'r' => (BhCallStub::BANK_R, ArgClass::Int),
            'f' => (BhCallStub::BANK_F, ArgClass::Float),
            'L' => (BhCallStub::BANK_F, ArgClass::Int),
            // descr.py process('S'): storage bank = `args_i`, C type = float.
            'S' => (BhCallStub::BANK_I, ArgClass::Single),
            other => panic!(
                "BhCallDescr.collect_call_args: unsupported arg class {other:?} \
                 in arg_classes={arg_classes:?}"
            ),
        };
        let idx = match bank {
            BhCallStub::BANK_I => {
                let i = ii;
                ii += 1;
                expect_i += 1;
                i
            }
            BhCallStub::BANK_R => {
                let i = ri;
                ri += 1;
                expect_r += 1;
                i
            }
            _ => {
                let i = fi;
                fi += 1;
                expect_f += 1;
                i
            }
        };
        slots[arity as usize] = (bank << 6) | idx;
        classes_buf[arity as usize] = class;
        arity += 1;
    }

    let classes = &classes_buf[..arity as usize];
    // descr.py result 'S': the callee returns C `float`, then
    // `singlefloat2int` stores the bits in the int result.
    let call_i = if result_type == 'S' {
        lookup_stub_s(classes)
    } else {
        lookup_stub_i(classes)
    };
    // `'i'`/`'r'`/`'L'` are integer C ABI (`descr.py TYPE`). `'f'`/`'S'`
    // need the class-sequence arm; integer ABI indexes banks like the
    // generated `call_stub`.
    let int_abi = result_type != 'S' && classes.iter().all(|class| matches!(class, ArgClass::Int));
    // Integer-result stubs take banks like the generated `call_stub`.
    // `'S'` returns a C float then `singlefloat2int`; keep the flat arm.
    let call_i_banks = if result_type == 'i' || result_type == 'r' || result_type == 'v' {
        lookup_bank_stub_i(arg_classes)
    } else {
        None
    };
    BhCallStub::new(
        slots,
        arity,
        expect_i,
        expect_r,
        expect_f,
        int_abi,
        call_i_banks,
        call_i,
        lookup_stub_f(classes),
        lookup_stub_v(classes),
    )
}

fn reflected_result(calldescr: &BhCallDescr) -> (char, bool, usize) {
    if calldescr.void_word_abi {
        ('i', false, 8)
    } else {
        (
            calldescr.result_type,
            calldescr.result_signed,
            calldescr.result_size,
        )
    }
}

#[inline(always)]
fn call_stub_for(calldescr: &BhCallDescr) -> &BhCallStub {
    if let Some(stub) = calldescr.call_stub.get() {
        return stub;
    }
    call_stub_for_init(calldescr)
}

#[cold]
#[inline(never)]
fn call_stub_for_init(calldescr: &BhCallDescr) -> &BhCallStub {
    calldescr.call_stub.get_or_init(|| {
        let (size, signed) = if !calldescr.void_word_abi && calldescr.result_type == 'i' {
            (calldescr.result_size, calldescr.result_signed)
        } else {
            (8, false)
        };
        let stub = create_call_stub(&calldescr.arg_classes, calldescr.result_type)
            .with_result_cast(size, signed);
        if calldescr.fn_ptr_stub == 0 {
            return stub;
        }
        let through = create_call_stub(
            &format!("i{}", calldescr.arg_classes),
            calldescr.result_type,
        );
        stub.with_fn_ptr_stub(calldescr.fn_ptr_stub as usize, through)
    })
}

/// The callee and the flat arguments a host call runs: `func`, or its call
/// stub with `func` as the first argument.
fn collect_host_call(
    func: usize,
    args_i: &[i64],
    args_r: &[i64],
    args_f: &[i64],
    calldescr: &BhCallDescr,
) -> (usize, CallArgs) {
    if calldescr.fn_ptr_stub == 0 {
        let args = collect_call_args(&calldescr.arg_classes, args_i, args_r, args_f);
        return (func, args);
    }
    let mut with_func = Vec::with_capacity(args_i.len() + 1);
    with_func.push(func as i64);
    with_func.extend_from_slice(args_i);
    let classes = format!("i{}", calldescr.arg_classes);
    (
        calldescr.fn_ptr_stub as usize,
        collect_call_args(&classes, &with_func, args_r, args_f),
    )
}

/// `descr.py CallDescr.create_call_stub` `rffi.cast(lltype.Signed, res)`:
/// a narrow integer FUNC.RESULT comes back sign- or zero-extended.
#[cfg(test)]
fn cast_call_result_to_signed(raw: i64, result_signed: bool, result_size: usize) -> i64 {
    match (result_size, result_signed) {
        (1, true) => raw as i8 as i64,
        (1, false) => raw as u8 as i64,
        (2, true) => raw as i16 as i64,
        (2, false) => raw as u16 as i64,
        (4, true) => raw as i32 as i64,
        (4, false) => raw as u32 as i64,
        _ => raw,
    }
}

/// `llmodel.py AbstractLLCPU.bh_call_i` after `isinstance`: the
/// descr's call stub, without the wasm residual-host-call hook.
///
/// # Safety
/// Same as [`bh_call_i_with_descr`].
#[inline(always)]
pub unsafe fn call_stub_i(
    func: usize,
    args_i: &[i64],
    args_r: &[i64],
    args_f: &[i64],
    calldescr: &BhCallDescr,
) -> i64 {
    residual_call(|| {
        if let Some(stub) = calldescr.call_stub.get() {
            let raw = unsafe { stub.call_i(func, args_i, args_r, args_f) };
            return stub.cast_result_i(raw);
        }
        unsafe { call_stub_i_init_and_call(func, args_i, args_r, args_f, calldescr) }
    })
}

#[cold]
#[inline(never)]
unsafe fn call_stub_i_init_and_call(
    func: usize,
    args_i: &[i64],
    args_r: &[i64],
    args_f: &[i64],
    calldescr: &BhCallDescr,
) -> i64 {
    let stub = call_stub_for_init(calldescr);
    let raw = unsafe { stub.call_i(func, args_i, args_r, args_f) };
    stub.cast_result_i(raw)
}

/// `llmodel.py AbstractLLCPU.bh_call_i`: read the per-descr stub and call.
///
/// # Safety
/// `func` must match the ABI [`create_call_stub`] derives from `arg_classes`.
#[inline(always)]
pub unsafe fn bh_call_i_with_descr(
    func: usize,
    args_i: &[i64],
    args_r: &[i64],
    args_f: &[i64],
    calldescr: &BhCallDescr,
) -> i64 {
    if residual_host_call().is_some() {
        let (callee, collected) = collect_host_call(func, args_i, args_r, args_f, calldescr);
        let (result_type, result_signed, result_size) = reflected_result(calldescr);
        if let Some(result) = wasm_residual_host_call(
            callee,
            collected.args(),
            collected.classes(),
            result_type,
            result_signed,
            result_size,
        ) {
            return result;
        }
    }
    unsafe { call_stub_i(func, args_i, args_r, args_f, calldescr) }
}

/// `llmodel.py AbstractLLCPU.bh_call_f` after `isinstance`: the
/// descr's call stub, without the wasm residual-host-call hook.
///
/// # Safety
/// Same as [`bh_call_f_with_descr`].
#[inline(always)]
pub unsafe fn call_stub_f(
    func: usize,
    args_i: &[i64],
    args_r: &[i64],
    args_f: &[i64],
    calldescr: &BhCallDescr,
) -> f64 {
    residual_call(|| unsafe { call_stub_for(calldescr).call_f(func, args_i, args_r, args_f) })
}

/// `llmodel.py AbstractLLCPU.bh_call_f` parallel of [`bh_call_i_with_descr`].
///
/// # Safety
/// See [`bh_call_i_with_descr`].
pub unsafe fn bh_call_f_with_descr(
    func: usize,
    args_i: &[i64],
    args_r: &[i64],
    args_f: &[i64],
    calldescr: &BhCallDescr,
) -> f64 {
    if residual_host_call().is_some() {
        let (callee, collected) = collect_host_call(func, args_i, args_r, args_f, calldescr);
        let (result_type, result_signed, result_size) = reflected_result(calldescr);
        if let Some(bits) = wasm_residual_host_call(
            callee,
            collected.args(),
            collected.classes(),
            result_type,
            result_signed,
            result_size,
        ) {
            return f64::from_bits(bits as u64);
        }
    }
    unsafe { call_stub_f(func, args_i, args_r, args_f, calldescr) }
}

/// `llmodel.py AbstractLLCPU.bh_call_v` after `isinstance`: the
/// descr's call stub, without the wasm residual-host-call hook.
///
/// # Safety
/// Same as [`bh_call_v_with_descr`].
#[inline(always)]
pub unsafe fn call_stub_v(
    func: usize,
    args_i: &[i64],
    args_r: &[i64],
    args_f: &[i64],
    calldescr: &BhCallDescr,
) {
    residual_call(|| unsafe { call_stub_for(calldescr).call_v(func, args_i, args_r, args_f) })
}

/// `llmodel.py AbstractLLCPU.bh_call_v` parallel of [`bh_call_i_with_descr`].
///
/// # Safety
/// See [`bh_call_i_with_descr`].
pub unsafe fn bh_call_v_with_descr(
    func: usize,
    args_i: &[i64],
    args_r: &[i64],
    args_f: &[i64],
    calldescr: &BhCallDescr,
) {
    if residual_host_call().is_some() {
        let (callee, collected) = collect_host_call(func, args_i, args_r, args_f, calldescr);
        let (result_type, result_signed, result_size) = if calldescr.void_word_abi {
            ('i', false, 8)
        } else {
            ('v', false, 0)
        };
        if wasm_residual_host_call(
            callee,
            collected.args(),
            collected.classes(),
            result_type,
            result_signed,
            result_size,
        )
        .is_some()
        {
            return;
        }
        if calldescr.void_word_abi {
            let _ = unsafe { call_stub_for(calldescr).call_i(func, args_i, args_r, args_f) };
            return;
        }
    }
    unsafe { call_stub_v(func, args_i, args_r, args_f, calldescr) }
}

/// Build the C-ABI class sequence and positional argument list from
/// `args_i` / `args_r` / `args_f`, following `calldescr.arg_classes` order.
///
/// `arg_classes` is the per-argument class string from
/// `majit_jitcode::jitcode::BhCallDescr`. RPython
/// `rpython/jit/backend/llsupport/descr.py create_call_stub`'s
/// `process(c)` walks the class string in declaration order and pulls the next
/// item out of the corresponding storage bank.
///
/// | class | storage bank | C ABI type              | dispatch class |
/// |-------|--------------|-------------------------|----------------|
/// | `i`   | `args_i`     | `lltype.Signed`         | Int            |
/// | `r`   | `args_r`     | `llmemory.GCREF`        | Int            |
/// | `f`   | `args_f`     | `lltype.Float`          | Float          |
/// | `L`   | `args_f`     | `lltype.SignedLongLong` | Int            |
/// | `S`   | `args_i`     | `lltype.SingleFloat`    | Single         |
///
/// Note the asymmetry: `L` is stored in the float bank (PyPy `process('L')`
/// rewrites `c = 'f'` for the storage lookup) yet passed in an integer
/// register, while `S` is stored in the int bank (PyPy
/// `int2singlefloat(args_i[..])`) yet passed as C `float`.
///
/// Mirrors `rpython/jit/backend/llsupport/descr.py verify_types`:
/// the per-class counts in `arg_classes` must match the corresponding list
/// length, and any unknown class is a codegen bug.
///
/// Returns a stack buffer rather than two `Vec`s: this runs on every residual
/// call the blackhole makes, and upstream's generated stub reaches the callee
/// with no intermediate collection at all.
pub fn collect_call_args(
    arg_classes: &str,
    args_i: &[i64],
    args_r: &[i64],
    args_f: &[i64],
) -> CallArgs {
    // descr.py verify_types parity: assert per-class counts.
    let count_i: usize = arg_classes
        .chars()
        .filter(|c| matches!(c, 'i' | 'S'))
        .count();
    let count_r: usize = arg_classes.chars().filter(|c| *c == 'r').count();
    let count_f: usize = arg_classes
        .chars()
        .filter(|c| matches!(c, 'f' | 'L'))
        .count();
    let len_i = args_i.len();
    let len_r = args_r.len();
    let len_f = args_f.len();
    assert_eq!(
        count_i, len_i,
        "BhCallDescr.verify_types: arg_classes={arg_classes:?} has {count_i} int slots, args_i has {len_i}"
    );
    assert_eq!(
        count_r, len_r,
        "BhCallDescr.verify_types: arg_classes={arg_classes:?} has {count_r} ref slots, args_r has {len_r}"
    );
    assert_eq!(
        count_f, len_f,
        "BhCallDescr.verify_types: arg_classes={arg_classes:?} has {count_f} float slots, args_f has {len_f}"
    );

    let mut out = CallArgs::with_arity(count_i + count_r + count_f);
    let mut ii = 0usize;
    let mut ri = 0usize;
    let mut fi = 0usize;
    for c in arg_classes.chars() {
        match c {
            'i' => {
                out.push(ArgClass::Int, args_i[ii]);
                ii += 1;
            }
            'r' => {
                out.push(ArgClass::Int, args_r[ri]);
                ri += 1;
            }
            'f' => {
                out.push(ArgClass::Float, args_f[fi]);
                fi += 1;
            }
            'L' => {
                // descr.py process('L'): storage bank = `args_f`
                // (PyPy rewrites `c = 'f'` for the lookup); FUNC parameter
                // type = `lltype.SignedLongLong` -> C `long long` ->
                // 8-byte int dispatched in an integer register.
                out.push(ArgClass::Int, args_f[fi]);
                fi += 1;
            }
            'S' => {
                // descr.py process('S'): storage bank = `args_i`
                // (`int2singlefloat`); FUNC parameter type = C `float`.
                out.push(ArgClass::Single, args_i[ii]);
                ii += 1;
            }
            other => panic!(
                "BhCallDescr.collect_call_args: unsupported arg class {other:?} \
                 in arg_classes={arg_classes:?}"
            ),
        }
    }
    out
}

/// Bucket `args_i` / `args_r` / `args_f` into a single positional list in
/// `arg_classes` order, floats carried as their raw 64-bit pattern.
///
/// Unlike [`collect_call_args`] this does NOT split the arguments into the
/// SysV/AAPCS integer + float register files — it preserves the original
/// declaration order so a positional ABI (the wasm `call_indirect`, where
/// arguments are stack-positional rather than register-file partitioned)
/// receives them as the callee declares them. Used by the residual-host-call
/// trampoline path (see [`residual_host_call`]).
pub fn collect_call_args_positional(
    arg_classes: &str,
    args_i: &[i64],
    args_r: &[i64],
    args_f: &[i64],
) -> Vec<i64> {
    let mut out: Vec<i64> = Vec::with_capacity(arg_classes.len());
    let mut ii = 0usize;
    let mut ri = 0usize;
    let mut fi = 0usize;
    for c in arg_classes.chars() {
        match c {
            'i' => {
                out.push(args_i[ii]);
                ii += 1;
            }
            'r' => {
                out.push(args_r[ri]);
                ri += 1;
            }
            // `f` (Float) and `L` (SignedLongLong) both live in the `args_f`
            // storage bank; their raw 64-bit slot value is forwarded verbatim
            // — the host trampoline coerces it to f64/i64 from the callee's
            // reflected parameter type.
            'f' | 'L' => {
                out.push(args_f[fi]);
                fi += 1;
            }
            other => panic!(
                "collect_call_args_positional: unsupported arg class {other:?} \
                 in arg_classes={arg_classes:?}"
            ),
        }
    }
    out
}

/// Dispatch a residual call described by `arg_classes`, picking the signature
/// strategy the active backend supports.
///
/// `bh_call_*_dispatch` transmutes the funcptr to an `extern "C" fn` built
/// from `arg_classes` declaration order, matching `descr.py create_call_stub`.
/// `'r'` shares the integer-register class with `'i'`.
///
/// # Safety
/// On the transmute path, `func` must match the ABI [`collect_call_args`]
/// derives from `arg_classes` — see [`bh_call_i_dispatch`].
pub unsafe fn bh_call_i_by_classes(
    func: usize,
    arg_classes: &str,
    args_i: &[i64],
    args_r: &[i64],
    args_f: &[i64],
) -> i64 {
    let collected = collect_call_args(arg_classes, args_i, args_r, args_f);
    unsafe { bh_call_i_dispatch(func, collected.classes(), collected.args()) }
}

/// Ref-result parallel of [`bh_call_i_by_classes`].
///
/// # Safety
/// See [`bh_call_i_by_classes`].
pub unsafe fn bh_call_ref_by_classes(
    func: usize,
    arg_classes: &str,
    args_i: &[i64],
    args_r: &[i64],
    args_f: &[i64],
) -> i64 {
    let collected = collect_call_args(arg_classes, args_i, args_r, args_f);
    unsafe { bh_call_r_dispatch(func, collected.classes(), collected.args()) }
}

/// f64-returning parallel of [`bh_call_i_by_classes`].
///
/// # Safety
/// See [`bh_call_i_by_classes`].
pub unsafe fn bh_call_f_by_classes(
    func: usize,
    arg_classes: &str,
    args_i: &[i64],
    args_r: &[i64],
    args_f: &[i64],
) -> f64 {
    let collected = collect_call_args(arg_classes, args_i, args_r, args_f);
    unsafe { bh_call_f_dispatch(func, collected.classes(), collected.args()) }
}

/// Result-discarding parallel of [`bh_call_i_by_classes`].
///
/// # Safety
/// See [`bh_call_i_by_classes`].
pub unsafe fn bh_call_v_by_classes(
    func: usize,
    arg_classes: &str,
    args_i: &[i64],
    args_r: &[i64],
    args_f: &[i64],
) {
    let collected = collect_call_args(arg_classes, args_i, args_r, args_f);
    unsafe { bh_call_v_dispatch(func, collected.classes(), collected.args()) }
}

/// A host-provided trampoline that performs a residual call by reflecting the
/// callee's real signature, rather than transmuting the raw funcptr to a
/// statically-guessed `extern "C" fn`.
///
/// `func_ptr` is the raw callee address (a table index on wasm32); `args` is
/// the positional argument list (floats as raw bits). The return value is the
/// callee result as a 64-bit pattern (Void callees return 0; Ref returns the
/// pointer; Float returns `f64::to_bits`).
///
/// Installed only where in-module static-signature dispatch is impossible:
/// the wasm32 backend, whose `call_indirect` type-checks every call and so
/// cannot reuse the uniform-`i64` transmute that the SysV/AAPCS C ABI tolerates
/// on native backends. `None` (the default on dynasm/cranelift) keeps the
/// direct transmute path.
/// `None` means the callee's wasm type matches the stub, so the caller uses it.
/// `Some` is the host result when the types differ.
pub type ResidualHostCallFn = fn(
    func_ptr: usize,
    args: &[i64],
    classes: &[ArgClass],
    result: char,
    result_signed: bool,
    result_size: usize,
) -> Option<i64>;

/// The CPU's residual-call strategy, process-global and installed once at startup.
///
/// `llmodel.py AbstractLLCPU.bh_call_i` is a method of the one CPU per process.
/// This hook is that strategy for the wasm32 backend and is read on every
/// residual call. The word holds a [`ResidualHostCallFn`] as `usize` bits, or
/// 0 when none is installed and dispatch uses the direct transmute.
static RESIDUAL_HOST_CALL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

const _: () = assert!(std::mem::size_of::<ResidualHostCallFn>() == std::mem::size_of::<usize>());

/// Install the CPU's residual-call strategy. Pass `None` to clear it.
///
/// Process-global, installed once at startup. See
/// `llmodel.py AbstractLLCPU.bh_call_i`.
pub fn set_residual_host_call(hook: Option<ResidualHostCallFn>) {
    let bits = match hook {
        Some(hook) => hook as usize,
        None => 0,
    };
    RESIDUAL_HOST_CALL.store(bits, std::sync::atomic::Ordering::Release);
}

/// The CPU's residual-call strategy, or `None` for the direct transmute.
///
/// Process-global, installed once at startup. See
/// `llmodel.py AbstractLLCPU.bh_call_i`.
pub fn residual_host_call() -> Option<ResidualHostCallFn> {
    let bits = RESIDUAL_HOST_CALL.load(std::sync::atomic::Ordering::Acquire);
    if bits == 0 {
        None
    } else {
        // SAFETY: a non-zero word was stored from `ResidualHostCallFn as usize`.
        // Rust function pointers are never null, and the two types have equal size.
        Some(unsafe { std::mem::transmute::<usize, ResidualHostCallFn>(bits) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The residual-call strategy is process-global, so tests that install it
    /// and tests that call `bh_call_*` / `*_dispatch` must not overlap.
    static HOOK_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn hold_hook_test_lock() -> std::sync::MutexGuard<'static, ()> {
        HOOK_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    extern "C" fn reports_we_are_jitted(_ignored: i64) -> i64 {
        i64::from(crate::we_are_jitted())
    }

    #[test]
    fn residual_stub_sees_we_are_jitted_false_under_jitted_guard() {
        let _lock = hold_hook_test_lock();
        let _jitted = crate::JittedGuard::enter();
        assert!(crate::we_are_jitted());
        let seen = unsafe {
            bh_call_i_dispatch(
                reports_we_are_jitted as *const () as usize,
                &[ArgClass::Int],
                &[0],
            )
        };
        assert_eq!(seen, 0);
        assert!(crate::we_are_jitted());
    }

    extern "C" fn single_int(a: f32, b: i64) -> i64 {
        a.to_bits() as i64 + b
    }

    extern "C" fn single_ret(a: f32) -> f32 {
        a + 1.0
    }

    extern "C" fn f2(a: f64, b: *const i64) -> f64 {
        a + unsafe { *b } as f64
    }

    extern "C" fn int_float_int(a: i64, b: f64, c: i64) -> i64 {
        a + b as i64 * 10 + c * 100
    }

    extern "C" fn float_float_int(a: f64, b: f64, c: i64) -> f64 {
        a + b * 10.0 + c as f64 * 100.0
    }

    /// `descr.py process('S')`: the bits live in `args_i` and the callee
    /// receives a C `float`.
    #[test]
    fn call_stub_i_singlefloat_passes_f32() {
        let _hook_test = hold_hook_test_lock();
        let bits = 1.5f32.to_bits() as i64;
        let collected = collect_call_args("Si", &[bits, 7], &[], &[]);
        assert_eq!(collected.classes(), &[ArgClass::Single, ArgClass::Int]);
        let result = unsafe {
            bh_call_i_dispatch(
                single_int as *const () as usize,
                collected.classes(),
                collected.args(),
            )
        };
        assert_eq!(result, bits + 7);
    }

    /// `descr.py` result `'S'`: `singlefloat2int` of the callee's `float`.
    #[test]
    fn call_stub_result_singlefloat_returns_f32_bits() {
        let _hook_test = hold_hook_test_lock();
        let stub = create_call_stub("S", 'S');
        let bits = 1.5f32.to_bits() as i64;
        let result = unsafe { stub.call_i(single_ret as *const () as usize, &[bits], &[], &[]) };
        assert_eq!(result, singlefloat2int(2.5));
        let neg = singlefloat2int(-2.0);
        let neg_result = unsafe { stub.call_i(single_ret as *const () as usize, &[neg], &[], &[]) };
        assert_eq!(neg_result, singlefloat2int(-1.0));
    }

    /// Rust port of
    /// `rpython/jit/backend/llsupport/test/test_descr.py::test_call_stubs_2`.
    #[test]
    fn call_stub_f_interleaved_float_ref_preserves_declaration_order() {
        let _hook_test = hold_hook_test_lock();
        let b = [1_i64];
        let result = unsafe {
            bh_call_f_dispatch(
                f2 as *const () as usize,
                &[ArgClass::Float, ArgClass::Int],
                &[3.5_f64.to_bits() as i64, b.as_ptr() as i64],
            )
        };
        assert_eq!(result, 4.5);
    }

    #[test]
    fn call_stub_i_interleaved_int_float_int_preserves_declaration_order() {
        let _hook_test = hold_hook_test_lock();
        let result = unsafe {
            bh_call_i_dispatch(
                int_float_int as *const () as usize,
                &[ArgClass::Int, ArgClass::Float, ArgClass::Int],
                &[1, 2.0_f64.to_bits() as i64, 3],
            )
        };
        assert_eq!(result, 321);
    }

    #[test]
    fn call_stub_f_interleaved_float_float_int_preserves_declaration_order() {
        let _hook_test = hold_hook_test_lock();
        let result = unsafe {
            bh_call_f_dispatch(
                float_float_int as *const () as usize,
                &[ArgClass::Float, ArgClass::Float, ArgClass::Int],
                &[1.0_f64.to_bits() as i64, 2.0_f64.to_bits() as i64, 3],
            )
        };
        assert_eq!(result, 321.0);
    }

    extern "C" fn four_ints_then_float(a: i64, b: i64, c: i64, d: i64, e: f64) -> i64 {
        a + b * 10 + c * 100 + d * 1000 + e as i64 * 10000
    }

    /// The widest float-carrying sequence the table covers, and the bound
    /// `majit_jitcode::codewriter::jitcode::MAX_FLOAT_CARRYING_CALL_ARITY`
    /// states on the descr-build side.
    #[test]
    fn call_stub_i_dispatches_a_float_in_the_last_covered_slot() {
        let _hook_test = hold_hook_test_lock();
        let result = unsafe {
            bh_call_i_dispatch(
                four_ints_then_float as *const () as usize,
                &[
                    ArgClass::Int,
                    ArgClass::Int,
                    ArgClass::Int,
                    ArgClass::Int,
                    ArgClass::Float,
                ],
                &[1, 2, 3, 4, 5.0_f64.to_bits() as i64],
            )
        };
        assert_eq!(result, 54321);
    }

    /// `collect_call_args` fills a fixed buffer, so a signature wider than the
    /// dispatch table's widest arm is refused while collecting rather than
    /// overrunning it.
    #[test]
    #[should_panic(expected = "exceeds MAX_HOST_CALL_ARITY")]
    fn collect_call_args_refuses_more_arguments_than_the_table_covers() {
        let too_many = MAX_HOST_CALL_ARITY + 1;
        let args_i = vec![0_i64; too_many];
        let _ = collect_call_args(&"i".repeat(too_many), &args_i, &[], &[]);
    }

    /// Past that bound and a leading funcptr the table has no arm, so the call is
    /// refused instead of being placed against the wrong signature.
    #[test]
    #[should_panic(expected = "unsupported arg class sequence")]
    fn call_stub_i_refuses_a_float_past_the_covered_width() {
        let _hook_test = hold_hook_test_lock();
        unsafe {
            bh_call_i_dispatch(
                four_ints_then_float as *const () as usize,
                &[
                    ArgClass::Int,
                    ArgClass::Int,
                    ArgClass::Int,
                    ArgClass::Int,
                    ArgClass::Int,
                    ArgClass::Int,
                    ArgClass::Float,
                ],
                &[1, 2, 3, 4, 5, 6, 7.0_f64.to_bits() as i64],
            );
        }
    }

    /// The four `return_type` literals `llmodel.py bh_call_i/822/828/835` pass, each
    /// against every result class `type_to_argclass` can produce. `'L'` and
    /// `'S'` ride along with the float and int sets the way upstream spells
    /// them (`history.FLOAT + 'L'`, `history.INT + 'S'`).
    #[test]
    fn verify_result_type_accepts_exactly_its_caller_s_return_classes() {
        for (accepted, ok) in [("iS", "iS"), ("r", "r"), ("fL", "fL"), ("v", "v")] {
            for c in ok.chars() {
                verify_result_type(c, accepted);
            }
        }
    }

    /// The mis-route this exists to catch: a float-returning callee reached
    /// through the integer entry point would take its result from `rax`.
    ///
    /// Only meaningful where the assertion is compiled in — `verify_result_type`
    /// is a `debug_assert`, so a release test binary would not panic.
    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "is not one of \"iS\"")]
    fn verify_result_type_rejects_a_float_result_on_the_int_entry_point() {
        verify_result_type('f', "iS");
    }

    /// `BhCallDescr::default()` leaves `result_type` at `char::default()`.
    /// `jitdriver.rs` reaches that through `unwrap_or_default()`, so the
    /// sentinel has to be rejected rather than silently matching some class.
    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "is not one of \"r\"")]
    fn verify_result_type_rejects_the_default_descr_s_null_result_type() {
        verify_result_type('\0', "r");
    }

    /// Every sequence through arity 5, and all-`Int` through
    /// [`MAX_HOST_CALL_ARITY`]. A float past arity 5 has an arm only when one
    /// `Int` leads five operands.
    #[test]
    fn call_stub_arm_exists_covers_arity_5_and_all_int() {
        assert!(call_stub_arm_exists(&[]));
        assert!(call_stub_arm_exists(&[ArgClass::Int; 5]));
        assert!(call_stub_arm_exists(&[
            ArgClass::Float,
            ArgClass::Int,
            ArgClass::Float,
            ArgClass::Int,
            ArgClass::Float,
        ]));
        assert!(call_stub_arm_exists(&[ArgClass::Int; 8]));
        assert!(call_stub_arm_exists(&[ArgClass::Int; MAX_HOST_CALL_ARITY]));
        let collected = collect_call_args("iriririr", &[1, 2, 3, 4], &[5, 6, 7, 8], &[]);
        assert!(collected.classes().iter().all(|c| *c == ArgClass::Int));
        assert!(call_stub_arm_exists(collected.classes()));
        assert!(call_stub_arm_exists(&[ArgClass::Single, ArgClass::Int]));
        assert!(!call_stub_arm_exists(&[ArgClass::Single; 6]));
        assert!(!call_stub_arm_exists(&[ArgClass::Float; 6]));
        let mut past = [ArgClass::Int; 6];
        past[3] = ArgClass::Float;
        assert!(call_stub_arm_exists(&past));
        past[0] = ArgClass::Float;
        assert!(!call_stub_arm_exists(&past));
        let mut past = [ArgClass::Int; 7];
        past[3] = ArgClass::Float;
        assert!(!call_stub_arm_exists(&past));
        assert!(!call_stub_arm_exists(
            &[ArgClass::Int; MAX_HOST_CALL_ARITY + 1]
        ));
    }

    /// Native `call_i` returns the raw register; the stub then zero-extends
    /// a 1-byte unsigned descr (`create_call_stub`).
    #[test]
    fn call_stub_zero_extends_narrow_unsigned_result() {
        let _hook_test = hold_hook_test_lock();
        extern "C" fn dirty_u8_bits() -> i64 {
            0xFFFFFFFFFFFFFF04u64 as i64
        }
        let mut descr = BhCallDescr::from_signature(
            String::new(),
            majit_ir::value::Type::Int,
            majit_ir::descr::EffectInfo::MOST_GENERAL,
        );
        descr.result_size = 1;
        descr.result_signed = false;
        descr.result_erased = majit_jitcode::jitcode::CallResultErasedKey::from_ir_layout(
            majit_ir::value::Type::Int,
            false,
            1,
        );
        let got = unsafe {
            bh_call_i_with_descr(dirty_u8_bits as *const () as usize, &[], &[], &[], &descr)
        };
        assert_eq!(got, 4);
    }

    /// The installed hook runs before stub lookup and its `Some` result is the call's result.
    #[test]
    fn installed_host_hook_runs_before_the_stub_table() {
        let _hook_test = hold_hook_test_lock();
        struct Clear;
        impl Drop for Clear {
            fn drop(&mut self) {
                set_residual_host_call(None);
            }
        }
        let _clear = Clear;
        set_residual_host_call(Some(|func, args, _classes, result, signed, size| {
            assert_eq!(func, 7);
            assert_eq!(args, &[1, 5, 2, 6, 3, 7, 4, 8]);
            assert_eq!(result, 'i');
            assert!(signed);
            assert_eq!(size, 8);
            Some(42)
        }));
        let descr = BhCallDescr::from_arg_classes(
            "iriririr".to_string(),
            'i',
            majit_ir::descr::EffectInfo::MOST_GENERAL,
        );
        let result = unsafe { bh_call_i_with_descr(7, &[1, 2, 3, 4], &[5, 6, 7, 8], &[], &descr) };
        assert_eq!(result, 42);
    }

    /// `call_stub_i` is the descr's stub. An installed residual-host-call
    /// hook is visible only through `bh_call_i_with_descr`.
    #[test]
    fn call_stub_i_skips_the_installed_host_hook() {
        let _hook_test = hold_hook_test_lock();
        struct Clear;
        impl Drop for Clear {
            fn drop(&mut self) {
                set_residual_host_call(None);
            }
        }
        let _clear = Clear;
        extern "C" fn eight_ints(
            a: i64,
            b: i64,
            c: i64,
            d: i64,
            e: i64,
            f: i64,
            g: i64,
            h: i64,
        ) -> i64 {
            a + b + c + d + e + f + g + h
        }
        set_residual_host_call(Some(|_func, args, _classes, result, signed, size| {
            assert_eq!(args, &[1, 5, 2, 6, 3, 7, 4, 8]);
            assert_eq!(result, 'i');
            assert!(signed);
            assert_eq!(size, 8);
            Some(42)
        }));
        let descr = BhCallDescr::from_arg_classes(
            "iriririr".to_string(),
            'i',
            majit_ir::descr::EffectInfo::MOST_GENERAL,
        );
        let func = eight_ints as *const () as usize;
        let from_stub = unsafe { call_stub_i(func, &[1, 2, 3, 4], &[5, 6, 7, 8], &[], &descr) };
        assert_eq!(from_stub, 36);
        let from_hook =
            unsafe { bh_call_i_with_descr(func, &[1, 2, 3, 4], &[5, 6, 7, 8], &[], &descr) };
        assert_eq!(from_hook, 42);
    }

    /// `'L'` is an i64 return stored in the float bank. The host result is the
    /// raw bits; `bh_call_f_with_descr` reinterprets them.
    #[test]
    fn host_hook_longlong_result_is_stored_as_float_bits() {
        let _hook_test = hold_hook_test_lock();
        struct Clear;
        impl Drop for Clear {
            fn drop(&mut self) {
                set_residual_host_call(None);
            }
        }
        let _clear = Clear;
        set_residual_host_call(Some(|_func, _args, _classes, result, _signed, _size| {
            assert_eq!(result, 'L');
            Some(f64::to_bits(1.0) as i64)
        }));
        let descr = BhCallDescr::from_arg_classes(
            "i".to_string(),
            'L',
            majit_ir::descr::EffectInfo::MOST_GENERAL,
        );
        let value = unsafe { bh_call_f_with_descr(3, &[9], &[], &[], &descr) };
        assert_eq!(value, 1.0);
    }

    /// `descr.py CallDescr.create_call_stub` + `llmodel.py AbstractLLCPU.bh_call_f`
    /// for the interleaved float/ref case of `test_call_stubs_2`.
    #[test]
    fn create_call_stub_f_interleaved_float_ref_preserves_declaration_order() {
        let _hook_test = hold_hook_test_lock();
        let b = [1_i64];
        let descr = BhCallDescr::from_arg_classes(
            "fr".to_string(),
            'f',
            majit_ir::descr::EffectInfo::MOST_GENERAL,
        );
        let result = unsafe {
            bh_call_f_with_descr(
                f2 as *const () as usize,
                &[],
                &[b.as_ptr() as i64],
                &[3.5_f64.to_bits() as i64],
                &descr,
            )
        };
        assert_eq!(result, 4.5);
    }

    /// `descr.py CallDescr.create_call_stub` for `arg_classes = "rii"` is
    /// `f(args_r[0], args_i[0], args_i[1])`. The stub is cached on the
    /// descr, so the second call does not walk the class string.
    #[test]
    fn create_call_stub_i_rii_places_ref_then_two_ints() {
        let _hook_test = hold_hook_test_lock();
        extern "C" fn rii(a: i64, b: i64, c: i64) -> i64 {
            a + b * 10 + c * 100
        }
        let descr = BhCallDescr::from_arg_classes(
            "rii".to_string(),
            'i',
            majit_ir::descr::EffectInfo::MOST_GENERAL,
        );
        let result =
            unsafe { bh_call_i_with_descr(rii as *const () as usize, &[2, 3], &[1], &[], &descr) };
        assert_eq!(result, 321);
        let again =
            unsafe { bh_call_i_with_descr(rii as *const () as usize, &[2, 3], &[1], &[], &descr) };
        assert_eq!(again, 321);
        assert!(descr.call_stub.get().is_some());
        assert!(descr.call_stub.get().and_then(|s| s.call_i_banks).is_some());
    }

    /// `descr.py CallDescr.create_call_stub` `rffi.cast(lltype.Signed, res)`:
    /// a narrow integer FUNC.RESULT comes back sign- or zero-extended.
    #[test]
    fn cast_call_result_to_signed_extends_narrow_results() {
        assert_eq!(cast_call_result_to_signed(0xffff_ffff, true, 4), -1);
        assert_eq!(
            cast_call_result_to_signed(0xffff_ffff, false, 4),
            4294967295
        );
        assert_eq!(cast_call_result_to_signed(0x1ff, false, 1), 0xff);
        assert_eq!(cast_call_result_to_signed(0x80, true, 1), -128);
        assert_eq!(cast_call_result_to_signed(-5, true, 8), -5);
    }

    extern "C" fn returns_neg1() -> i64 {
        -1
    }

    extern "C" fn returns_pattern() -> i64 {
        0x1_8000_0080
    }

    fn descr_i(result_size: usize, result_signed: bool) -> BhCallDescr {
        let mut descr = BhCallDescr::from_arg_classes(
            String::new(),
            'i',
            majit_ir::descr::EffectInfo::MOST_GENERAL,
        );
        descr.result_size = result_size;
        descr.result_signed = result_signed;
        descr
    }

    fn rust_callee(r: i64, i: i64) -> Result<i64, ()> {
        if i < 0 { Err(()) } else { Ok(r * 10 + i) }
    }

    /// A generated stub: `Err` answers the null result.
    extern "C" fn rust_callee_stub(func: i64, r: i64, i: i64) -> i64 {
        let func: fn(i64, i64) -> Result<i64, ()> = unsafe { std::mem::transmute(func as usize) };
        func(r, i).unwrap_or(0)
    }

    /// `create_call_stub`: a descr with a FUNC of its own calls
    /// `stub(func, args...)`, arguments in `arg_classes` order.
    #[test]
    fn a_fn_ptr_stub_is_called_with_the_pointer_first() {
        let _hook_test = hold_hook_test_lock();
        let func = rust_callee as *const () as usize;
        for result_type in ['i', 'r'] {
            let mut descr = BhCallDescr::from_arg_classes(
                "ri".to_string(),
                result_type,
                majit_ir::descr::EffectInfo::MOST_GENERAL,
            );
            descr.fn_ptr_stub = rust_callee_stub as *const () as i64;
            let call = |i: i64| unsafe { call_stub_i(func, &[i], &[4], &[], &descr) };
            assert_eq!(call(3), 43);
            assert_eq!(call(-1), 0);

            let (callee, args) = collect_host_call(func, &[3], &[4], &[], &descr);
            assert_eq!(callee, descr.fn_ptr_stub as usize);
            assert_eq!(args.args(), [func as i64, 4, 3]);
        }
    }

    /// The funcptr word does not take an operand's place in the table: every
    /// signature the table has with five operands is callable through its stub.
    #[test]
    fn a_fn_ptr_stub_takes_the_widest_float_signature() {
        extern "C" fn stub(func: i64, a: i64, b: f64, c: i64, d: f64, e: i64) -> i64 {
            let func: fn(i64, f64, i64, f64, i64) -> Result<i64, ()> =
                unsafe { std::mem::transmute(func as usize) };
            func(a, b, c, d, e).unwrap_or(0)
        }
        fn callee(a: i64, b: f64, c: i64, d: f64, e: i64) -> Result<i64, ()> {
            Ok(a + b as i64 * 10 + c * 100 + d as i64 * 1000 + e * 10000)
        }
        let _hook_test = hold_hook_test_lock();
        let mut descr = BhCallDescr::from_arg_classes(
            "ifrfi".to_string(),
            'i',
            majit_ir::descr::EffectInfo::MOST_GENERAL,
        );
        descr.fn_ptr_stub = stub as *const () as i64;
        let floats = [2.0_f64.to_bits() as i64, 4.0_f64.to_bits() as i64];
        let func = callee as *const () as usize;
        assert_eq!(
            unsafe { call_stub_i(func, &[1, 5], &[3], &floats, &descr) },
            54321
        );
        assert!(descr.through_fn_ptr_stub().is_some());
    }

    /// The descr-build side and the table state one set.
    #[test]
    fn call_classes_dispatchable_is_the_table() {
        use majit_jitcode::codewriter::jitcode::call_classes_dispatchable;
        let mut sequences = vec![String::new()];
        for arity in 0..=7 {
            for classes in &sequences {
                let table: Vec<ArgClass> = classes
                    .chars()
                    .map(|c| match c {
                        'f' => ArgClass::Float,
                        'S' => ArgClass::Single,
                        _ => ArgClass::Int,
                    })
                    .collect();
                assert_eq!(
                    call_classes_dispatchable(classes),
                    call_stub_arm_exists(&table),
                    "{classes:?}"
                );
            }
            if arity < 7 {
                sequences = sequences
                    .iter()
                    .flat_map(|s| ["r", "f", "S"].map(|c| format!("{s}{c}")))
                    .collect();
            }
        }
        for arity in [MAX_HOST_CALL_ARITY, MAX_HOST_CALL_ARITY + 1] {
            assert_eq!(
                call_classes_dispatchable(&"i".repeat(arity)),
                call_stub_arm_exists(&vec![ArgClass::Int; arity])
            );
        }
    }

    /// `call_stub_for` bakes `create_call_stub`'s result cast: sizes 1/2/4
    /// signed and unsigned match `cast_call_result_to_signed`; `void_word_abi`
    /// and result `'r'` return the raw word.
    #[test]
    fn call_stub_for_bakes_create_call_stub_result_cast() {
        let _hook_test = hold_hook_test_lock();
        let funcs = [
            returns_neg1 as *const () as usize,
            returns_pattern as *const () as usize,
        ];
        for func in funcs {
            for size in [1usize, 2, 4] {
                for signed in [true, false] {
                    let descr = descr_i(size, signed);
                    let stub = call_stub_for(&descr);
                    let raw = unsafe { stub.call_i(func, &[], &[], &[]) };
                    let expected = cast_call_result_to_signed(raw, signed, size);
                    assert_eq!(stub.cast_result_i(raw), expected);
                    let through_i = unsafe { call_stub_i(func, &[], &[], &[], &descr) };
                    assert_eq!(through_i, expected);
                }
            }
        }

        let raw_descrs = [
            BhCallDescr::from_arg_classes(
                String::new(),
                'r',
                majit_ir::descr::EffectInfo::MOST_GENERAL,
            ),
            BhCallDescr::from_arg_classes(
                String::new(),
                'v',
                majit_ir::descr::EffectInfo::MOST_GENERAL,
            )
            .with_void_word_abi(),
        ];
        for descr in raw_descrs {
            for func in funcs {
                let stub = call_stub_for(&descr);
                let raw = unsafe { stub.call_i(func, &[], &[], &[]) };
                assert_eq!(stub.cast_result_i(raw), raw);
                let through_i = unsafe { call_stub_i(func, &[], &[], &[], &descr) };
                assert_eq!(through_i, raw);
            }
        }
    }
}
