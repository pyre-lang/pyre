//! `rpython/rlib` — the runtime support library RPython programs are written
//! against, as opposed to the translator that compiles them (`majit-translate`)
//! or the collector that runs under them (`majit-gc`).
//!
//! A module here is a port of an upstream file and is named after it, so
//! `rpython/rlib/rbigint.py` is [`rbigint`]. The one exception is
//! [`lltypesystem`], which carries the `rpython/rtyper/lltypesystem` bodies that
//! an `rlib` module's own storage is lowered to: `rbigint._digits` is a list
//! whose low-level form is a `Ptr(GcArray(Signed))`, and that body cannot live
//! in a crate above the module that allocates it. The module path spells the
//! upstream package it came from.

// `#[look_inside_iff]` expansions name `majit_rlib::jit`.
extern crate self as majit_rlib;

#[cfg(any(unix, windows))]
#[allow(non_snake_case)]
pub mod _rsocket_rffi;

pub mod cache;
#[cfg(any(unix, windows))]
pub mod clibffi;
pub mod debug;
pub mod jit;
pub mod jit_libffi;
pub mod lltypesystem;
pub mod nonconst;
pub mod objectmodel;
pub mod rarithmetic;
pub mod rbigint;
pub mod rcomplex;
#[cfg(any(unix, windows))]
pub mod rdynload;
pub mod rffi;
pub mod rjitlog;
#[allow(non_snake_case)]
pub mod rlocale;
#[cfg(unix)]
pub mod rmarshal;
#[cfg(unix)]
pub mod rmmap;
#[cfg(unix)]
pub mod rpoll;
pub mod rposix;
#[cfg(unix)]
pub mod rposix_environ;
#[cfg(unix)]
pub mod rposix_stat;
#[cfg(unix)]
pub mod rsandbox;
pub mod rsignal;
#[cfg(any(unix, windows))]
pub mod rsocket;
pub mod rstring;
pub mod rstruct;
#[cfg(unix)]
pub mod rtermios;
pub mod rthread;
#[cfg(unix)]
pub mod rtime;
pub mod rtimer;
#[cfg(unix)]
pub mod rurandom;
pub mod rvmprof;
#[cfg(target_os = "windows")]
#[allow(non_snake_case)]
pub mod rwin32;
#[cfg(target_os = "windows")]
#[allow(non_snake_case)]
pub mod rwin32file;
pub mod special_value;

/// `lltype.malloc(T, flavor='gc')` (`rpython/rtyper/lltypesystem/lltype.py`)
/// while no GC owns the heap: a host block with a zeroed header, which no
/// collector traces or reclaims.
///
/// Kept here rather than in a `lltypesystem::lltype` module because this is the
/// whole of that file this crate uses: the allocation rbigint falls back to.
pub fn malloc_host<T>(value: T) -> *mut T {
    majit_gc::header::alloc_with_gc_header(value, 0)
}

/// The `majit_gc` add_memory_pressure hook is process-global, so every test that installs it or charges pressure holds this lock.
#[cfg(test)]
pub(crate) static MEMORY_PRESSURE_HOOK_TEST: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Serializes every test that installs `majit_gc::set_active_raise_memory_error`.
#[cfg(test)]
pub(crate) static RAISE_MEMORY_ERROR_HOOK_TEST: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Clears `majit_gc::set_active_raise_memory_error` on drop. Construct it after
/// locking [`RAISE_MEMORY_ERROR_HOOK_TEST`] so the hook clears before the mutex.
#[cfg(test)]
pub(crate) struct ClearRaiseHook;

#[cfg(test)]
impl Drop for ClearRaiseHook {
    fn drop(&mut self) {
        majit_gc::set_active_raise_memory_error(None);
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(env!("MAJIT_FNADDR_PUBLICATION_DIR"), "/__index.rs"));
}

#[cfg(majit_fnaddr_fragments)]
pub use __majit_fnaddr::generated_fnaddr_rows;

#[cfg(not(majit_fnaddr_fragments))]
pub fn generated_fnaddr_rows() -> Vec<(&'static str, i64, i64)> {
    Vec::new()
}
