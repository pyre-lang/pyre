//! `rpython/rlib/rposix.py` — the saved `errno` an external call reads and
//! writes around itself (`llexternal(..., save_err=...)`).

use crate::rthread;
#[cfg(unix)]
use majit_jitcode::rffi::RFFI_FULL_ERRNO_ZERO;
use majit_jitcode::rffi::{
    RFFI_ALT_ERRNO, RFFI_READSAVED_ERRNO, RFFI_READSAVED_LASTERROR, RFFI_SAVE_ERRNO,
    RFFI_SAVE_LASTERROR, RFFI_SAVE_WSALASTERROR, RFFI_ZERO_ERRNO_BEFORE,
};

#[cfg(target_os = "windows")]
use crate::{_rsocket_rffi, rwin32};

/// `rposix.py` `CConfig` / `configure(CConfig)` / `globals().update(config)`.
#[cfg(any(unix, windows))]
#[allow(non_snake_case, non_camel_case_types)]
pub mod cConfig {
    include!(concat!(env!("OUT_DIR"), "/rposix_cconfig.rs"));
}

/// `rposix.py` `dirent_config` `DIRENT`.
#[cfg(unix)]
pub use cConfig::DIRENT;
/// `rposix.py` `if HAVE_SCHED_GETPARAM:` `SCHED_PARAM`.
#[cfg(rposix_have_sched_getparam)]
pub use cConfig::SCHED_PARAM;
/// `rposix.py` linux `CConfig` `XATTR_*`.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub use cConfig::{XATTR_CREATE, XATTR_REPLACE, XATTR_SIZE_MAX};
/// `rposix.buf_sizes`.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub const BUF_SIZES: [usize; 2] = [
    256,
    match XATTR_SIZE_MAX {
        Some(v) => v as usize,
        None => panic!("XATTR_SIZE_MAX"),
    },
];
/// `rposix.py` `times_config` `TIMEVAL`.
#[cfg(rposix_have_utimes)]
pub use cConfig::TIMEVAL;
/// `rposix.TIOCGWINSZ` (`CConfig`).
#[cfg(unix)]
pub use cConfig::TIOCGWINSZ;
/// `rposix.py` `uts_config` `UTSNAME`.
#[cfg(unix)]
pub use cConfig::UTSNAME;
/// `rposix.py` `CConfig` `AT_*` / `UTIME_*` / `TIMESPEC`.
#[cfg(unix)]
pub use cConfig::{
    AT_EACCESS, AT_EMPTY_PATH, AT_FDCWD, AT_REMOVEDIR, AT_SYMLINK_FOLLOW, AT_SYMLINK_NOFOLLOW,
    TIMESPEC, UTIME_NOW, UTIME_OMIT,
};
#[cfg(any(unix, windows))]
pub use cConfig::{
    CLOCK_T, F_LOCK, F_TEST, F_TLOCK, F_ULOCK, GETPGRP_HAVE_ARG, HAVE_D_TYPE, HAVE_DUP3,
    HAVE_FADVISE, HAVE_FALLOCATE, HAVE_PIPE2, HAVE_UTIMES, O_NONBLOCK, OFF_T, OFF_T_SIZE,
    PRIO_PGRP, PRIO_PROCESS, PRIO_USER, SCHED_BATCH, SCHED_FIFO, SCHED_OTHER, SCHED_RR, SEEK_CUR,
    SEEK_END, SEEK_SET, SETPGRP_HAVE_ARG, UTIMBUF,
};
/// `rposix.py` linux `CConfig` `CLONE_*` / `HAVE_UNSHARE`.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub use cConfig::{
    CLONE_FILES, CLONE_FS, CLONE_NAMES, CLONE_NEWCGROUP, CLONE_NEWIPC, CLONE_NEWNET, CLONE_NEWNS,
    CLONE_NEWPID, CLONE_NEWTIME, CLONE_NEWUSER, CLONE_NEWUTS, CLONE_SIGHAND, CLONE_SYSVSEM,
    CLONE_THREAD, CLONE_VM, HAVE_UNSHARE,
};
/// `rposix.py` `ConfConfig` `pathconf_names` / `confstr_names` / `sysconf_names`.
#[cfg(unix)]
pub use cConfig::{CONFSTR_NAMES, PATHCONF_NAMES, SYSCONF_NAMES};
/// `rposix.py` `constants` (`pipe_config`).
#[cfg(any(unix, windows))]
pub use cConfig::{
    COPYFILE_DATA, LOAD_LIBRARY_SEARCH_APPLICATION_DIR, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
    LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, LOAD_LIBRARY_SEARCH_USER_DIRS,
    O_CLOEXEC,
};
/// `rposix.py` `dirent_config` `DT_*`.
#[cfg(rposix_have_d_type)]
pub use cConfig::{DT_DIR, DT_LNK, DT_REG, DT_UNKNOWN};
#[cfg(unix)]
pub use cConfig::{GID_T, ID_T, NCCS, TMS, UID_T};
/// `rposix.py` `CConfig` "f... and ...at families".
#[cfg(any(unix, windows))]
pub use cConfig::{
    HAVE_CHFLAGS, HAVE_FACCESSAT, HAVE_FCHDIR, HAVE_FCHMOD, HAVE_FCHMODAT, HAVE_FCHOWN,
    HAVE_FCHOWNAT, HAVE_FDOPENDIR, HAVE_FEXECVE, HAVE_FPATHCONF, HAVE_FSTAT, HAVE_FSTATAT,
    HAVE_FSTATVFS, HAVE_FTRUNCATE, HAVE_FUTIMENS, HAVE_FUTIMES, HAVE_FUTIMESAT, HAVE_LCHFLAGS,
    HAVE_LCHMOD, HAVE_LCHOWN, HAVE_LINKAT, HAVE_LSTAT, HAVE_LUTIMES, HAVE_MKDIRAT, HAVE_MKFIFOAT,
    HAVE_MKNODAT, HAVE_OPENAT, HAVE_READLINKAT, HAVE_RENAMEAT, HAVE_SCHED_GETPARAM, HAVE_SYMLINKAT,
    HAVE_UNLINKAT, HAVE_UTIMENSAT,
};
/// `rposix.py` linux `CConfig` `MFD_*` / `HAVE_MEMFD_CREATE`.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub use cConfig::{
    HAVE_MEMFD_CREATE, MFD_ALLOW_SEALING, MFD_CLOEXEC, MFD_HUGE_1GB, MFD_HUGE_1MB, MFD_HUGE_2GB,
    MFD_HUGE_2MB, MFD_HUGE_8MB, MFD_HUGE_16GB, MFD_HUGE_16MB, MFD_HUGE_32MB, MFD_HUGE_64KB,
    MFD_HUGE_256MB, MFD_HUGE_512KB, MFD_HUGE_512MB, MFD_HUGE_MASK, MFD_HUGE_SHIFT, MFD_HUGETLB,
    MFD_NAMES,
};
/// `rposix.py` `advise_config`.
#[cfg(rposix_have_fadvise)]
pub use cConfig::{
    POSIX_FADV_DONTNEED, POSIX_FADV_NOREUSE, POSIX_FADV_NORMAL, POSIX_FADV_RANDOM,
    POSIX_FADV_SEQUENTIAL, POSIX_FADV_WILLNEED,
};

/// `rposix.py` `assert OFF_T_SIZE == rffi.sizeof(rffi.LONGLONG)`.
#[cfg(unix)]
const _: () = assert!(OFF_T_SIZE == core::mem::size_of::<i64>());

// Windows wrap_write/wrap_read sources are not part of this ECI here.
#[cfg(any(unix, windows))]
crate::rffi::external_compilation_info! { const ERRNO_ECI = { includes: ["errno.h", "stdio.h"] }; }
// Direct getters/setters, don't use directly!
#[cfg(any(unix, windows))]
crate::rffi::cextern_variable!(
    pub _get_errno,
    pub _set_errno = "errno",
    crate::rffi::INT,
    compilation_info = ERRNO_ECI,
    sandboxsafe = true,
    _nowrapper = true,
    c_type = "int",
    declare_as_extern = false
);

// No C `errno` on this target, the thread-local slot stands in for it.
#[cfg(not(any(unix, windows)))]
pub unsafe fn _get_errno() -> i32 {
    unsafe { *(rthread::threadlocalref_get_int(rthread::TLFIELD_P_ERRNO_OFS, true) as *mut i32) }
}

#[cfg(not(any(unix, windows)))]
pub unsafe fn _set_errno(errno: i32) {
    unsafe {
        *(rthread::threadlocalref_get_int(rthread::TLFIELD_P_ERRNO_OFS, true) as *mut i32) = errno
    };
}

#[cfg(all(test, unix))]
mod cextern_variable_errno_tests {
    use super::*;

    #[test]
    fn cextern_variable_errno_round_trip() {
        unsafe {
            _set_errno(42);
            assert_eq!(_get_errno(), 42);
        }
    }
}

/// `rposix.get_saved_errno`.
pub fn get_saved_errno() -> i32 {
    rthread::threadlocalref_get_int(rthread::TLFIELD_RPY_ERRNO_OFS, false) as i32
}

/// `rposix.set_saved_errno`.
pub fn set_saved_errno(errno: i32) {
    rthread::threadlocalref_store_int(rthread::TLFIELD_RPY_ERRNO_OFS, errno as i64);
}

/// `rposix.get_saved_alterrno`.
pub fn get_saved_alterrno() -> i32 {
    rthread::threadlocalref_get_int(rthread::TLFIELD_ALT_ERRNO_OFS, false) as i32
}

/// `rposix.set_saved_alterrno`.
pub fn set_saved_alterrno(errno: i32) {
    rthread::threadlocalref_store_int(rthread::TLFIELD_ALT_ERRNO_OFS, errno as i64);
}

/// Stdio fds that were EBADF before rustc `sanitize_standard_fds` reopened
/// `/dev/null` onto them.  Occupied in a process ctor so the sanitizer
/// leaves them, then closed again by [`restore_closed_standard_fds`] so a
/// `posix_spawn` `POSIX_SPAWN_CLOSE` of 0/1/2 stays EBADF in the child.
///
/// The occupy/restore pair is compiled out under `sandbox`: the controller
/// owns the marshalling pipe on 0/1/2, and this ctor's `fcntl`/`open`/`dup2`
/// /`close` would be a host call the sandbox must not make.
#[cfg(all(unix, not(feature = "sandbox")))]
static CLOSED_STDIO_MASK: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Occupy EBADF 0/1/2 before rustc `sys::pal::unix::init` /
/// `sanitize_standard_fds` opens `/dev/null` onto them.
///
/// Building the launcher with `#![no_main]` and a C-ABI `main` would skip
/// the Rust runtime's startup (`sanitize_standard_fds`, its SIGPIPE
/// disposition, the main-thread stack guard) and would remove the need for
/// this occupy/restore pair. That changes startup on every platform, so
/// the ctor keeps the Rust entry and restores EBADF after it.
#[cfg(all(unix, not(feature = "sandbox")))]
extern "C" fn preserve_closed_stdio() {
    let mut mask = 0u8;
    for fd in 0i32..3 {
        if unsafe { libc::fcntl(fd, libc::F_GETFD) } == -1 {
            let n = unsafe { libc::open(c"/dev/null".as_ptr(), libc::O_RDWR, 0) };
            if n < 0 {
                continue;
            }
            if n != fd {
                let _ = unsafe { libc::dup2(n, fd) };
                let _ = unsafe { libc::close(n) };
            }
            mask |= 1 << fd;
        }
    }
    CLOSED_STDIO_MASK.store(mask, std::sync::atomic::Ordering::SeqCst);
}

#[cfg(all(unix, not(feature = "sandbox")))]
#[used]
#[cfg_attr(
    any(target_os = "macos", target_os = "ios"),
    unsafe(link_section = "__DATA,__mod_init_func")
)]
#[cfg_attr(
    all(unix, not(any(target_os = "macos", target_os = "ios"))),
    unsafe(link_section = ".init_array")
)]
static PRESERVE_CLOSED_STDIO: extern "C" fn() = preserve_closed_stdio;

/// Close the stdio slots [`preserve_closed_stdio`] occupied, restoring the
/// EBADF `posix_spawn` `POSIX_SPAWN_CLOSE` left.  Called from
/// `create_stdio` / `make_std_stream` setup, before those streams wrap 0/1/2.
#[cfg(all(unix, not(feature = "sandbox")))]
pub fn restore_closed_standard_fds() {
    let _ = PRESERVE_CLOSED_STDIO as usize;
    let mask = CLOSED_STDIO_MASK.swap(0, std::sync::atomic::Ordering::SeqCst);
    for fd in 0i32..3 {
        if mask & (1 << fd) != 0 {
            let _ = unsafe { libc::close(fd) };
        }
    }
}

#[cfg(not(all(unix, not(feature = "sandbox"))))]
pub fn restore_closed_standard_fds() {}

/// `rposix._errno_before`.
pub fn _errno_before(save_err: i64) {
    if save_err & RFFI_READSAVED_ERRNO != 0 {
        let value = if save_err & RFFI_ALT_ERRNO != 0 {
            rthread::threadlocalref_get_int(rthread::TLFIELD_ALT_ERRNO_OFS, false) as i32
        } else {
            rthread::threadlocalref_get_int(rthread::TLFIELD_RPY_ERRNO_OFS, false) as i32
        };
        unsafe { _set_errno(value) };
    } else if save_err & RFFI_ZERO_ERRNO_BEFORE != 0 {
        unsafe {
            _set_errno(0);
        }
    }
    #[cfg(target_os = "windows")]
    if save_err & RFFI_READSAVED_LASTERROR != 0 {
        let err = if save_err & RFFI_ALT_ERRNO != 0 {
            rthread::threadlocalref_get_int(rthread::TLFIELD_ALT_LASTERROR_OFS, false) as i32
        } else {
            rthread::threadlocalref_get_int(rthread::TLFIELD_RPY_LASTERROR_OFS, false) as i32
        };
        // careful, getraw() overwrites GetLastError.
        // We must assign it with _SetLastError() as the last
        // operation, i.e. after the errno handling.
        unsafe { rwin32::_SetLastError(err as u32) };
    }
    #[cfg(not(target_os = "windows"))]
    let _ = RFFI_READSAVED_LASTERROR;
}

/// `rposix._errno_after`.
pub fn _errno_after(save_err: i64) {
    #[cfg(target_os = "windows")]
    {
        let err = if save_err & RFFI_SAVE_LASTERROR != 0 {
            // careful, setraw() overwrites GetLastError.
            // We must read it first, before the errno handling.
            Some(unsafe { rwin32::_GetLastError() } as i32)
        } else if save_err & RFFI_SAVE_WSALASTERROR != 0 {
            Some(unsafe { _rsocket_rffi::_WSAGetLastError() } as i32)
        } else {
            None
        };
        if let Some(err) = err {
            if save_err & RFFI_ALT_ERRNO != 0 {
                rthread::threadlocalref_store_int(rthread::TLFIELD_ALT_LASTERROR_OFS, err as i64);
            } else {
                rthread::threadlocalref_store_int(rthread::TLFIELD_RPY_LASTERROR_OFS, err as i64);
            }
        }
    }
    #[cfg(not(target_os = "windows"))]
    let _ = (RFFI_SAVE_LASTERROR, RFFI_SAVE_WSALASTERROR);
    if save_err & RFFI_SAVE_ERRNO != 0 {
        let value = unsafe { _get_errno() } as i64;
        if save_err & RFFI_ALT_ERRNO != 0 {
            rthread::threadlocalref_store_int(rthread::TLFIELD_ALT_ERRNO_OFS, value);
        } else {
            rthread::threadlocalref_store_int(rthread::TLFIELD_RPY_ERRNO_OFS, value);
        }
    }
}

// `rposix.c_enter_suppress_iph` / `c_exit_suppress_iph`: the
// `errno_eci` helpers `enter_suppress_iph` / `exit_suppress_iph` swap this
// thread's CRT invalid parameter handler for the empty
// `_Py_silent_invalid_parameter_handler` and back.
#[cfg(target_os = "windows")]
#[allow(non_snake_case)]
mod suppress_iph {
    use crate::rffi::VOIDP;

    /// `_Py_silent_invalid_parameter_handler`.
    unsafe extern "C" fn _Py_silent_invalid_parameter_handler(
        _expression: *const u16,
        _function: *const u16,
        _file: *const u16,
        _line: u32,
        _p_reserved: usize,
    ) {
    }

    crate::rffi::llexternal!(
        _set_thread_local_invalid_parameter_handler = "_set_thread_local_invalid_parameter_handler",
        [VOIDP],
        VOIDP
    );

    /// `rposix.c_enter_suppress_iph` (`jit.dont_look_inside`).
    #[majit_macros::dont_look_inside]
    pub fn c_enter_suppress_iph() -> VOIDP {
        let handler = _Py_silent_invalid_parameter_handler as VOIDP;
        unsafe { _set_thread_local_invalid_parameter_handler(handler) }
    }

    /// `rposix.c_exit_suppress_iph` (`jit.dont_look_inside`).
    #[majit_macros::dont_look_inside]
    pub fn c_exit_suppress_iph(handle: VOIDP) {
        unsafe { _set_thread_local_invalid_parameter_handler(handle) };
    }
}

#[cfg(target_os = "windows")]
pub use suppress_iph::{c_enter_suppress_iph, c_exit_suppress_iph};

/// `rposix.SuppressIPH`. [`SuppressIPH::new`] is `__enter__`, [`Drop`] is
/// `__exit__`.
#[cfg(target_os = "windows")]
pub struct SuppressIPH {
    invalid_param_hndlr: crate::rffi::VOIDP,
}

#[cfg(target_os = "windows")]
impl SuppressIPH {
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        Self {
            invalid_param_hndlr: c_enter_suppress_iph(),
        }
    }
}

#[cfg(target_os = "windows")]
impl Drop for SuppressIPH {
    fn drop(&mut self) {
        c_exit_suppress_iph(self.invalid_param_hndlr);
    }
}

/// `rposix.SuppressIPH` off Windows: an empty context manager.
#[cfg(not(target_os = "windows"))]
pub struct SuppressIPH;

#[cfg(not(target_os = "windows"))]
impl SuppressIPH {
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        SuppressIPH
    }
}

// `rposix.c_ioctl_voidp`.
//
// `sys.platform == 'darwin'` sets `natural_arity=2`. This records only
// `sys/ioctl.h`; the rest of `rposix.eci` is not ported here.
// `gnu_time_bits64` on `ioctl` names the 32-bit redirect `__ioctl_time64`.
// Native targets are 64-bit, so that `link_name` is not copied.
#[cfg(unix)]
crate::rffi::external_compilation_info! {
    const IOCTL_ECI = {
        includes: ["sys/ioctl.h"],
    };
}

#[cfg(all(unix, target_os = "macos"))]
crate::rffi::llexternal!(
    pub c_ioctl_voidp = "ioctl",
    [crate::rffi::INT, crate::rffi::UINT, crate::rffi::VOIDP],
    crate::rffi::INT,
    compilation_info = IOCTL_ECI,
    save_err = RFFI_SAVE_ERRNO,
    natural_arity = 2
);

#[cfg(all(unix, not(target_os = "macos")))]
crate::rffi::llexternal!(
    pub c_ioctl_voidp = "ioctl",
    [crate::rffi::INT, crate::rffi::UINT, crate::rffi::VOIDP],
    crate::rffi::INT,
    compilation_info = IOCTL_ECI,
    save_err = RFFI_SAVE_ERRNO
);

/// `rposix.WINSIZE` (`ws_row`, `ws_col`, `ws_xpixel`, `ws_ypixel`).
#[cfg(unix)]
pub type WINSIZE = libc::winsize;

// `rposix.external` for the fd and path calls below. `c_open` on darwin is
// variadic (`natural_arity=2`, mode is `rffi.INT`); everywhere else the mode
// is `rffi.MODE_T`. `c_close` is `releasegil=False`. `c_lseek` is
// `macro=_MACRO_ON_POSIX` (true here); `rffi.py generate_macro_wrapper` emits
// `pypy_macro_wrapper_lseek`. `gnu_file_offset_bits64` redirects (`open64`,
// `lseek64`) are 32-bit and are not copied. `c_access` and `c_isatty` leave
// `save_err` at `RFFI_ERR_NONE`. `c_mkdir`'s mode is `rffi.MODE_T`.
// `c_strerror` is `releasegil=False`. `c_readdir` is `macro=True` with
// `save_err=RFFI_FULL_ERRNO_ZERO` (`generate_macro_wrapper` / errno cleared
// before the call). `c_closedir` is `releasegil=False`. `c_opendir` on macOS
// x86_64 links `opendir$INODE64` (x86 adds `$UNIX2003`). This include list is
// the headers these calls need, not the whole `rposix.eci`. On Linux
// `rposix.eci` also includes `sys/sysmacros.h`, where glibc declares
// `major`/`minor`/`makedev`.
#[cfg(all(unix, not(target_os = "linux")))]
crate::rffi::external_compilation_info! {
    const POSIX_ECI = {
        includes: [
            "fcntl.h",
            "unistd.h",
            "sys/types.h",
            "sys/stat.h",
            "dirent.h",
            "string.h",
            "signal.h",
            "stdio.h",
        ],
    };
}

#[cfg(target_os = "linux")]
crate::rffi::external_compilation_info! {
    const POSIX_ECI = {
        includes: [
            "fcntl.h",
            "unistd.h",
            "sys/types.h",
            "sys/stat.h",
            "dirent.h",
            "string.h",
            "signal.h",
            "stdio.h",
            "sys/sysmacros.h",
        ],
    };
}

#[cfg(all(unix, target_os = "macos"))]
crate::rffi::llexternal!(
    #[cfg_attr(target_arch = "x86", link_name = "open$UNIX2003")]
    pub c_open = "open",
    [*const libc::c_char, crate::rffi::INT, crate::rffi::INT],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO,
    natural_arity = 2
);

#[cfg(all(unix, not(target_os = "macos")))]
crate::rffi::llexternal!(
    pub c_open = "open",
    [*const libc::c_char, crate::rffi::INT, libc::mode_t],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    #[cfg_attr(
        all(target_os = "macos", target_arch = "x86"),
        link_name = "read$UNIX2003"
    )]
    pub c_read = "read",
    [crate::rffi::INT, crate::rffi::VOIDP, crate::rffi::SIZE_T],
    crate::rffi::SSIZE_T,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    #[cfg_attr(
        all(target_os = "macos", target_arch = "x86"),
        link_name = "write$UNIX2003"
    )]
    pub c_write = "write",
    [crate::rffi::INT, crate::rffi::VOIDP, crate::rffi::SIZE_T],
    crate::rffi::SSIZE_T,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    #[cfg_attr(
        all(target_os = "macos", target_arch = "x86"),
        link_name = "close$NOCANCEL$UNIX2003"
    )]
    #[cfg_attr(
        all(target_os = "macos", target_arch = "x86_64"),
        link_name = "close$NOCANCEL"
    )]
    pub c_close = "close",
    [crate::rffi::INT],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    releasegil = false,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_lseek = "lseek",
    [crate::rffi::INT, crate::rffi::LONGLONG, crate::rffi::INT],
    crate::rffi::LONGLONG,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO,
    macro = true
);

/// `rposix.handle_posix_error` — `widen` then `result < 0` reads
/// `get_saved_errno`. The RPython `name` is the OSError message; callers
/// here receive the errno.
#[cfg(unix)]
fn handle_posix_error(result: i64) -> Result<i64, i32> {
    if result < 0 {
        Err(get_saved_errno())
    } else {
        Ok(result)
    }
}

/// `rposix.read` (`replace_os_function('read')`). `count < 0` is `EINVAL`
/// before the buffer is allocated. The buffer is `rffi.scoped_alloc_buffer`;
/// `with rffi.scoped_alloc_buffer(count) as buf: got = c_read(...); return
/// buf.str(got)` — the GC `STR` itself. The outer `Err` is an escaping
/// `rffi.py mallocfn` `MemoryError`; the inner is `handle_posix_error`.
///
/// The returned STR is unrooted: the caller must root it (or copy out of it)
/// before its next allocation.
#[cfg(unix)]
#[majit_macros::replace_os_function("read")]
pub fn read(fd: i32, count: i64) -> Result<Result<majit_ir::GcRef, i32>, crate::rffi::MemoryError> {
    if count < 0 {
        return Ok(Err(libc::EINVAL));
    }
    let n = count as usize;
    let buf = crate::rffi::scoped_alloc_buffer::new(n)?;
    match handle_posix_error(unsafe { c_read(fd, buf.raw.cast(), n) } as i64) {
        Ok(got) => buf.str(got as usize).map(Ok),
        Err(errno) => Ok(Err(errno)),
    }
}

/// `rposix.write` (`replace_os_function('write')`).
///
/// `llobj` is `llstr(data)` (`Ptr(STR)`). `count = len(data)` then
/// `with rffi.scoped_nonmovingbuffer(data) as buf: c_write(fd, buf, count)`.
/// The guard keeps the STR in an owner-root slot until `c_write` returns.
/// The outer `Err` is an escaping `rffi.py mallocfn` `MemoryError`; the
/// inner is `handle_posix_error`.
#[cfg(unix)]
#[majit_macros::replace_os_function("write")]
pub fn write(
    fd: i32,
    llobj: majit_ir::GcRef,
) -> Result<Result<i64, i32>, crate::rffi::MemoryError> {
    let count = unsafe {
        crate::lltypesystem::rstr::str_as_bytes(llobj.0 as *const crate::lltypesystem::rstr::STR)
            .len()
    };
    // [3.15-spec] count clamped to INT_MAX on Apple ↔ rposix.py write passes len(data) —
    // observable: os.write/FileIO.write of more than INT_MAX bytes on macOS returns INT_MAX
    // instead of raising OSError(EINVAL); evidence: v3.15.0 pycore_fileutils.h _PY_WRITE_MAX,
    // fileutils.c _Py_write_impl.
    #[cfg(target_vendor = "apple")]
    let count = count.min(i32::MAX as usize);
    let buf = crate::rffi::scoped_nonmovingbuffer::new(llobj)?;
    Ok(handle_posix_error(
        unsafe { c_write(fd, buf.buf.cast(), count) } as i64,
    ))
}

/// `ll_os.ll_os_write` marshals `llobj` as the STR `chars` (`rposix.write`
/// `data`).
#[cfg(unix)]
impl crate::rmarshal::SandboxArg for majit_ir::GcRef {
    fn to_marshal(&self) -> crate::rmarshal::MarshalValue {
        if self.is_null() {
            crate::rmarshal::MarshalValue::Str(Vec::new())
        } else {
            crate::rmarshal::MarshalValue::Str(
                unsafe {
                    crate::lltypesystem::rstr::str_as_bytes(
                        self.0 as *const crate::lltypesystem::rstr::STR,
                    )
                }
                .to_vec(),
            )
        }
    }
}

/// `ll_os.ll_os_read` unmarshals the controller's `TYPE_STRING` into a STR
/// (`rposix.read` result). `rstr.mallocstr` failure is `SandboxError::Memory`,
/// which `Result<T, MemoryError>::from_error` maps to the outer `Err`.
#[cfg(unix)]
impl crate::rsandbox::SandboxLoad for majit_ir::GcRef {
    fn load<N: crate::rmarshal::NeedMore>(
        loader: &mut crate::rmarshal::Loader<N>,
    ) -> crate::rsandbox::SandboxResult<Self> {
        let bytes = crate::rmarshal::load_string(loader)?;
        let llobj = crate::lltypesystem::rstr::mallocstr(bytes.len())
            .map_err(|_| crate::rsandbox::SandboxError::Memory)?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                (llobj.0 as *mut u8).add(crate::lltypesystem::rstr::STR_CHARS_OFFSET),
                bytes.len(),
            );
        }
        Ok(llobj)
    }
}

/// `rposix.close` (`replace_os_function('close')`).
#[cfg(unix)]
#[majit_macros::replace_os_function("close")]
pub fn close(fd: i32) -> Result<(), i32> {
    let _iph = SuppressIPH::new();
    handle_posix_error(unsafe { c_close(fd) } as i64).map(|_| ())
}

/// `rposix.lseek` (`replace_os_function('lseek')`). `how` 0/1/2 is remapped
/// through `SEEK_SET`/`SEEK_CUR`/`SEEK_END` when those constants exist.
#[cfg(unix)]
#[majit_macros::replace_os_function("lseek")]
pub fn lseek(fd: i32, pos: i64, how: i32) -> Result<i64, i32> {
    let _iph = SuppressIPH::new();
    let how = if let Some(seek_set) = SEEK_SET {
        match how {
            0 => seek_set,
            1 => SEEK_CUR.unwrap(),
            2 => SEEK_END.unwrap(),
            other => other,
        }
    } else {
        how
    };
    handle_posix_error(unsafe { c_lseek(fd, pos, how) } as i64)
}

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_dup = "dup",
    [crate::rffi::INT],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_dup2 = "dup2",
    [crate::rffi::INT, crate::rffi::INT],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_access = "access",
    [*const libc::c_char, crate::rffi::INT],
    crate::rffi::INT,
    compilation_info = POSIX_ECI
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_isatty = "isatty",
    [crate::rffi::INT],
    crate::rffi::INT,
    compilation_info = POSIX_ECI
);

/// `rposix.isatty` (`replace_os_function('isatty')`) — `c_isatty(fd) != 0`.
#[cfg(unix)]
#[majit_macros::replace_os_function("isatty")]
pub fn isatty(fd: i32) -> bool {
    let _iph = SuppressIPH::new();
    unsafe { c_isatty(fd) != 0 }
}

/// `rposix.open` (`replace_os_function('open')`). The path has no NUL;
/// callers reject an embedded one (`bytesbuf0_w` / `fsencode_path_*`).
#[cfg(unix)]
#[majit_macros::replace_os_function("open")]
pub fn open(path: &[u8], flags: i32, mode: i32) -> Result<i32, i32> {
    let c_path = std::ffi::CString::new(path).map_err(|_| libc::EINVAL)?;
    let fd = unsafe { c_open(c_path.as_ptr(), flags, mode as _) };
    handle_posix_error(fd as i64).map(|fd| fd as i32)
}

/// `rposix.access` (`replace_os_function('access')`) — `c_access(...) == 0`.
#[cfg(unix)]
#[majit_macros::replace_os_function("access")]
pub fn access(path: &[u8], mode: i32) -> bool {
    let Ok(c_path) = std::ffi::CString::new(path) else {
        return false;
    };
    unsafe { c_access(c_path.as_ptr(), mode) == 0 }
}

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_unlink = "unlink",
    [*const libc::c_char],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_mkdir = "mkdir",
    [*const libc::c_char, libc::mode_t],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

/// `rposix.unlink` (`replace_os_function('unlink')`).
#[cfg(unix)]
#[majit_macros::replace_os_function("unlink")]
pub fn unlink(path: &[u8]) -> Result<(), i32> {
    let c_path = std::ffi::CString::new(path).map_err(|_| libc::EINVAL)?;
    handle_posix_error(unsafe { c_unlink(c_path.as_ptr()) } as i64).map(|_| ())
}

/// `rposix.mkdir` (`replace_os_function('mkdir')`).
#[cfg(unix)]
#[majit_macros::replace_os_function("mkdir")]
pub fn mkdir(path: &[u8], mode: i32) -> Result<(), i32> {
    let c_path = std::ffi::CString::new(path).map_err(|_| libc::EINVAL)?;
    handle_posix_error(unsafe { c_mkdir(c_path.as_ptr(), mode as libc::mode_t) } as i64).map(|_| ())
}

// `rposix_stat.c_fstat` is `macro=True` and saves errno;
// `rffi.py generate_macro_wrapper` emits `pypy_macro_wrapper_fstat`. Includes
// are `rposix_stat.compilation_info` (`sys/statvfs.h` is in that list; this
// call does not use it). `c_stat` / `c_lstat` / `c_fstat` live in `rposix_stat`.
#[cfg(unix)]
crate::rffi::external_compilation_info! {
    const STAT_ECI = {
        includes: ["sys/types.h", "sys/stat.h", "sys/statvfs.h", "unistd.h"],
    };
}

// Tests below still name `rposix::c_stat` / `c_lstat` / `c_fstat`.
#[cfg(unix)]
pub use crate::rposix_stat::{c_fstat, c_lstat, c_stat};

// `rposix_stat.c_fstatvfs` / `c_statvfs` save errno and are not `macro=True`.
#[cfg(all(unix, not(target_os = "redox")))]
crate::rffi::llexternal!(
    pub c_fstatvfs = "fstatvfs",
    [crate::rffi::INT, *mut libc::statvfs],
    crate::rffi::INT,
    compilation_info = STAT_ECI,
    save_err = RFFI_SAVE_ERRNO
);
#[cfg(all(unix, not(target_os = "redox")))]
crate::rffi::llexternal!(
    pub c_statvfs = "statvfs",
    [*const libc::c_char, *mut libc::statvfs],
    crate::rffi::INT,
    compilation_info = STAT_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_getcwd = "getcwd",
    [*mut libc::c_char, crate::rffi::SIZE_T],
    *mut libc::c_char,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

/// `rposix.getcwd` (`replace_os_function('getcwd')`). Start `bufsize` 256,
/// `c_getcwd`, on null if `get_saved_errno() != ERANGE` return that errno,
/// else `bufsize *= 4` until `bufsize > 1024*1024`. Returns the C-string bytes.
#[cfg(unix)]
#[majit_macros::replace_os_function("getcwd")]
pub fn getcwd() -> Result<Result<Vec<u8>, i32>, crate::rffi::MemoryError> {
    let mut bufsize = 256usize;
    loop {
        let mut buf = vec![0u8; bufsize];
        let res = unsafe { c_getcwd(buf.as_mut_ptr().cast(), bufsize) };
        if !res.is_null() {
            return Ok(Ok(unsafe { crate::rffi::charp2str(res.cast())? }));
        }
        let error = get_saved_errno();
        if error != libc::ERANGE {
            return Ok(Err(error));
        }
        bufsize *= 4;
        if bufsize > 1024 * 1024 {
            return Ok(Err(error));
        }
    }
}

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_strerror = "strerror",
    [crate::rffi::INT],
    *mut libc::c_char,
    compilation_info = POSIX_ECI,
    releasegil = false
);

/// `rposix.strerror` (`replace_os_function('strerror')`). A null host result
/// is `Err(())`, the `ValueError` `interp_posix.strerror` raises.
#[cfg(unix)]
#[majit_macros::replace_os_function("strerror")]
pub fn strerror(errnum: crate::rffi::INT) -> Result<Result<Vec<u8>, ()>, crate::rffi::MemoryError> {
    let res = unsafe { c_strerror(errnum) };
    if res.is_null() {
        Ok(Err(()))
    } else {
        Ok(Ok(unsafe { crate::rffi::charp2str(res.cast())? }))
    }
}

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_getuid = "getuid",
    [],
    UID_T,
    compilation_info = POSIX_ECI
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_geteuid = "geteuid",
    [],
    UID_T,
    compilation_info = POSIX_ECI
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_getgid = "getgid",
    [],
    GID_T,
    compilation_info = POSIX_ECI
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_getegid = "getegid",
    [],
    GID_T,
    compilation_info = POSIX_ECI
);

/// `rposix.py` `widen_uid` — `rffi.cast(lltype.Unsigned, x)`.
#[cfg(all(unix, not(feature = "sandbox")))]
fn widen_uid(x: UID_T) -> u64 {
    x as u64
}

/// `rposix.py` `widen_gid` — alias of `widen_uid`.
#[cfg(all(unix, not(feature = "sandbox")))]
fn widen_gid(x: GID_T) -> u64 {
    x as u64
}

#[cfg(unix)]
#[majit_macros::replace_os_function("getuid")]
pub fn getuid() -> u64 {
    widen_uid(unsafe { c_getuid() })
}

#[cfg(unix)]
#[majit_macros::replace_os_function("geteuid")]
pub fn geteuid() -> u64 {
    widen_uid(unsafe { c_geteuid() })
}

#[cfg(unix)]
#[majit_macros::replace_os_function("getgid")]
pub fn getgid() -> u64 {
    widen_gid(unsafe { c_getgid() })
}

#[cfg(unix)]
#[majit_macros::replace_os_function("getegid")]
pub fn getegid() -> u64 {
    widen_gid(unsafe { c_getegid() })
}

// `rposix.DIRP` is `rffi.COpaquePtr('DIR')`.
#[cfg(unix)]
crate::rffi::copaque_ptr!(pub DIRP = "DIR");

#[cfg(unix)]
crate::rffi::llexternal!(
    #[cfg_attr(
        all(target_os = "macos", target_arch = "x86_64"),
        link_name = "opendir$INODE64"
    )]
    #[cfg_attr(
        all(target_os = "macos", target_arch = "x86"),
        link_name = "opendir$INODE64$UNIX2003"
    )]
    pub c_opendir = "opendir",
    [*const libc::c_char],
    DIRP,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_readdir = "readdir",
    [DIRP],
    *mut DIRENT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_FULL_ERRNO_ZERO,
    macro = true
);

#[cfg(unix)]
crate::rffi::llexternal!(
    #[cfg_attr(
        all(target_os = "macos", target_arch = "x86"),
        link_name = "closedir$UNIX2003"
    )]
    pub c_closedir = "closedir",
    [DIRP],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    releasegil = false
);

// `rposix.c_pread`, `c_pwrite`, `c_lockf`, `c_fsync`, `c_fdatasync`,
// `c_ftruncate`, `c_sync`, `c_chdir`, `c_fchdir`, `c_readlink`, `c_rmdir`.
// `c_ftruncate` is `macro=_MACRO_ON_POSIX` (`_os_support._MACRO_ON_POSIX`);
// `rffi.py generate_macro_wrapper` emits `pypy_macro_wrapper_ftruncate`.
// `gnu_file_offset_bits64` redirects (`pread64`, `pwrite64`,
// `ftruncate64`, `lockf64`) are 32-bit and are not copied. `c_pread` and
// `c_pwrite` on macOS x86 link `pread$UNIX2003` / `pwrite$UNIX2003`.
// `c_fsync` on macOS x86 links `fsync$UNIX2003`. `c_sync` returns void and
// leaves `save_err` at `RFFI_ERR_NONE`. `POSIX_ECI` already lists the
// headers these calls need.
#[cfg(unix)]
crate::rffi::llexternal!(
    #[cfg_attr(
        all(target_os = "macos", target_arch = "x86"),
        link_name = "pread$UNIX2003"
    )]
    pub c_pread = "pread",
    [
        crate::rffi::INT,
        crate::rffi::VOIDP,
        crate::rffi::SIZE_T,
        OFF_T
    ],
    crate::rffi::SSIZE_T,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    #[cfg_attr(
        all(target_os = "macos", target_arch = "x86"),
        link_name = "pwrite$UNIX2003"
    )]
    pub c_pwrite = "pwrite",
    [
        crate::rffi::INT,
        crate::rffi::VOIDP,
        crate::rffi::SIZE_T,
        OFF_T
    ],
    crate::rffi::SSIZE_T,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

// `rposix.c_posix_fallocate` and `rposix.c_posix_fadvise` save errno.
// `rposix.posix_fadvise` uses the C return value as the errno.
// `rposix.py` `if HAVE_FALLOCATE:`.
#[cfg(rposix_have_fallocate)]
crate::rffi::llexternal!(
    pub c_posix_fallocate = "posix_fallocate",
    [crate::rffi::INT, OFF_T, OFF_T],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

// `rposix.py` `if HAVE_FADVISE:`.
#[cfg(rposix_have_fadvise)]
crate::rffi::llexternal!(
    pub c_posix_fadvise = "posix_fadvise",
    [crate::rffi::INT, OFF_T, OFF_T, crate::rffi::INT],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_lockf = "lockf",
    [crate::rffi::INT, crate::rffi::INT, OFF_T],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    #[cfg_attr(
        all(target_os = "macos", target_arch = "x86"),
        link_name = "fsync$UNIX2003"
    )]
    pub c_fsync = "fsync",
    [crate::rffi::INT],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_fdatasync = "fdatasync",
    [crate::rffi::INT],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_ftruncate = "ftruncate",
    [crate::rffi::INT, crate::rffi::LONGLONG],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO,
    macro = true
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_sync = "sync",
    [],
    (),
    compilation_info = POSIX_ECI
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_chdir = "chdir",
    [*const libc::c_char],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_fchdir = "fchdir",
    [crate::rffi::INT],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_readlink = "readlink",
    [*const libc::c_char, *mut libc::c_char, crate::rffi::SIZE_T],
    crate::rffi::SSIZE_T,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_rmdir = "rmdir",
    [*const libc::c_char],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

// `rposix.c_getpid` and `c_getppid` are `releasegil=False` and save errno.
// `c_setsid`, `c_getsid`, `c_getpgid`, `c_setpgid`, `c_getpgrp`, and
// `c_setpgrp` save errno. `GETPGRP_HAVE_ARG` / `SETPGRP_HAVE_ARG` select
// the 1-arg / 2-arg declarations (`c_getpgrp(0)` / `c_setpgrp(0, 0)`).
// `c_setuid`, `c_seteuid`, `c_setgid`, `c_setegid`, `c_setreuid`, and
// `c_setregid` save errno. `c_kill` and `c_killpg` save errno; `signal.h` is the
// header those two need. `c_getgroups` on Apple links
// `getgroups$DARWIN_EXTSN`, the unlimited alias `<unistd.h>` selects
// under `_DARWIN_C_SOURCE`. `c_setgroups` saves errno.
#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_getpid = "getpid",
    [],
    libc::pid_t,
    compilation_info = POSIX_ECI,
    releasegil = false,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_getppid = "getppid",
    [],
    libc::pid_t,
    compilation_info = POSIX_ECI,
    releasegil = false,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_setsid = "setsid",
    [],
    libc::pid_t,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_getsid = "getsid",
    [libc::pid_t],
    libc::pid_t,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_getpgid = "getpgid",
    [libc::pid_t],
    libc::pid_t,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_setpgid = "setpgid",
    [libc::pid_t, libc::pid_t],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(all(unix, rposix_getpgrp_have_arg))]
crate::rffi::llexternal!(
    pub c_getpgrp = "getpgrp",
    [crate::rffi::INT],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(all(unix, not(rposix_getpgrp_have_arg)))]
crate::rffi::llexternal!(
    pub c_getpgrp = "getpgrp",
    [],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(all(unix, rposix_setpgrp_have_arg))]
crate::rffi::llexternal!(
    pub c_setpgrp = "setpgrp",
    [crate::rffi::INT, crate::rffi::INT],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(all(unix, not(rposix_setpgrp_have_arg)))]
crate::rffi::llexternal!(
    pub c_setpgrp = "setpgrp",
    [],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

/// `rposix.getpgrp` (`replace_os_function('getpgrp')`).
#[cfg(unix)]
#[majit_macros::replace_os_function("getpgrp")]
pub fn getpgrp() -> Result<i32, i32> {
    #[cfg(rposix_getpgrp_have_arg)]
    let result = unsafe { c_getpgrp(0) };
    #[cfg(not(rposix_getpgrp_have_arg))]
    let result = unsafe { c_getpgrp() };
    handle_posix_error(result as i64).map(|v| v as i32)
}

/// `rposix.setpgrp` (`replace_os_function('setpgrp')`).
#[cfg(unix)]
#[majit_macros::replace_os_function("setpgrp")]
pub fn setpgrp() -> Result<(), i32> {
    #[cfg(rposix_setpgrp_have_arg)]
    let result = unsafe { c_setpgrp(0, 0) };
    #[cfg(not(rposix_setpgrp_have_arg))]
    let result = unsafe { c_setpgrp() };
    handle_posix_error(result as i64).map(|_| ())
}

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_setuid = "setuid",
    [UID_T],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_seteuid = "seteuid",
    [UID_T],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_setgid = "setgid",
    [GID_T],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_setegid = "setegid",
    [GID_T],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_setreuid = "setreuid",
    [UID_T, UID_T],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_setregid = "setregid",
    [GID_T, GID_T],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_kill = "kill",
    [libc::pid_t, crate::rffi::INT],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_killpg = "killpg",
    [crate::rffi::INT, crate::rffi::INT],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    #[cfg_attr(target_vendor = "apple", link_name = "getgroups$DARWIN_EXTSN")]
    pub c_getgroups = "getgroups",
    [crate::rffi::INT, *mut GID_T],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_setgroups = "setgroups",
    [crate::rffi::SIZE_T, *const GID_T],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

// `rposix.c_nice` uses `RFFI_FULL_ERRNO_ZERO`: errno is cleared before the
// call because -1 is also a successful niceness. `rposix.c_ctermid` takes a
// null buffer and does not save errno; `<stdio.h>` declares it.
// `rposix.c_tcgetpgrp` returns a pid and saves errno. `rposix.c_tcsetpgrp`
// saves errno.
#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_nice = "nice",
    [crate::rffi::INT],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_FULL_ERRNO_ZERO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_ctermid = "ctermid",
    [*mut libc::c_char],
    *mut libc::c_char,
    compilation_info = POSIX_ECI
);

// `rposix.c_tmpnam` does not save errno. The buffer may be null.
#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_tmpnam = "tmpnam",
    [*mut libc::c_char],
    *mut libc::c_char,
    compilation_info = POSIX_ECI
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_tcgetpgrp = "tcgetpgrp",
    [crate::rffi::INT],
    libc::pid_t,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_tcsetpgrp = "tcsetpgrp",
    [crate::rffi::INT, libc::pid_t],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

// `rposix.c_chmod`, `rposix.c_fchmod`, and `rposix.c_mkfifo` save errno.
// `rposix.c_mknod` is `macro=_MACRO_ON_POSIX` and saves errno. Its device
// argument is `dev_t`; `rposix.c_mknod` spells that parameter `rffi.INT`.
// `rposix.c_umask` returns the previous mask and does not save errno.
#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_chmod = "chmod",
    [*const libc::c_char, libc::mode_t],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_fchmod = "fchmod",
    [crate::rffi::INT, libc::mode_t],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_mkfifo = "mkfifo",
    [*const libc::c_char, libc::mode_t],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_mknod = "mknod",
    [*const libc::c_char, libc::mode_t, libc::dev_t],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO,
    macro = true
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_umask = "umask",
    [libc::mode_t],
    libc::mode_t,
    compilation_info = POSIX_ECI
);

// `rposix.c_link` and `rposix.c_symlink` save errno.
#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_link = "link",
    [*const libc::c_char, *const libc::c_char],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_symlink = "symlink",
    [*const libc::c_char, *const libc::c_char],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

// `rposix.c_chown`, `rposix.c_lchown`, and `rposix.c_fchown` save errno.
// Uid and gid are `rffi.INT`. `-1` leaves that id unchanged.
#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_chown = "chown",
    [*const libc::c_char, crate::rffi::INT, crate::rffi::INT],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_lchown = "lchown",
    [*const libc::c_char, crate::rffi::INT, crate::rffi::INT],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_fchown = "fchown",
    [crate::rffi::INT, crate::rffi::INT, crate::rffi::INT],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

// `rposix.py` `CConfig` `HAVE_CHFLAGS` / `HAVE_LCHFLAGS`.  The product
// `interp_posix.py` names are documentation stubs; the calls are the
// llexternals those stubs would use.  Flags are `unsigned int` on Apple
// and OpenBSD, `unsigned long` on FreeBSD/NetBSD/DragonFly. The remaining
// unix hosts keep `unsigned long` so `rposix_have_chflags` can be true
// off the BSD list.
#[cfg(any(target_os = "macos", target_os = "ios", target_os = "openbsd"))]
pub type ChflagsFlags = libc::c_uint;
#[cfg(any(target_os = "freebsd", target_os = "netbsd", target_os = "dragonfly"))]
pub type ChflagsFlags = libc::c_ulong;
#[cfg(all(
    unix,
    any(rposix_have_chflags, rposix_have_lchflags),
    not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "openbsd",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "dragonfly",
    ))
))]
pub type ChflagsFlags = libc::c_ulong;

#[cfg(rposix_have_chflags)]
crate::rffi::llexternal!(
    pub c_chflags = "chflags",
    [*const libc::c_char, ChflagsFlags],
    crate::rffi::INT,
    compilation_info = STAT_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(rposix_have_lchflags)]
crate::rffi::llexternal!(
    pub c_lchflags = "lchflags",
    [*const libc::c_char, ChflagsFlags],
    crate::rffi::INT,
    compilation_info = STAT_ECI,
    save_err = RFFI_SAVE_ERRNO
);

// `rposix.c_utime` saves errno. `rposix.c_utimes` is behind `HAVE_UTIMES`
// and takes a pointer to two `struct timeval` values.
#[cfg(unix)]
crate::rffi::external_compilation_info! {
    const UTIME_ECI = {
        includes: ["utime.h", "sys/time.h"],
    };
}

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_utime = "utime",
    [*const libc::c_char, *const UTIMBUF],
    crate::rffi::INT,
    compilation_info = UTIME_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(rposix_have_utimes)]
crate::rffi::llexternal!(
    pub c_utimes = "utimes",
    [*const libc::c_char, *const TIMEVAL],
    crate::rffi::INT,
    compilation_info = UTIME_ECI,
    save_err = RFFI_SAVE_ERRNO
);

// `rposix.c_futimens` and `rposix.c_utimensat` save errno. The time
// argument is `TIMESPEC2P`, a pointer to two `TIMESPEC` values.
#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_futimens = "futimens",
    [crate::rffi::INT, *const TIMESPEC],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_utimensat = "utimensat",
    [
        crate::rffi::INT,
        *const libc::c_char,
        *const TIMESPEC,
        crate::rffi::INT
    ],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

// `rposix.c_lutimes` is behind `HAVE_LUTIMES`. `rposix.c_futimes` is
// behind `HAVE_FUTIMES`. Both save errno. `TIMEVAL2P` is `times_config`
// `TIMEVAL`, so these share `rposix_have_utimes` with `c_utimes`.
#[cfg(rposix_have_utimes)]
crate::rffi::llexternal!(
    pub c_lutimes = "lutimes",
    [*const libc::c_char, *const TIMEVAL],
    crate::rffi::INT,
    compilation_info = UTIME_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(rposix_have_utimes)]
crate::rffi::llexternal!(
    pub c_futimes = "futimes",
    [crate::rffi::INT, *const TIMEVAL],
    crate::rffi::INT,
    compilation_info = UTIME_ECI,
    save_err = RFFI_SAVE_ERRNO
);

// `rposix.c_pipe` saves errno. The argument is an array of two ints.
#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_pipe = "pipe",
    [*mut libc::c_int],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

// `rposix.c_openat` saves errno. Darwin's `openat` is variadic
// (`natural_arity=3`, mode is `rffi.INT`); everywhere else the mode is
// `mode_t`, the same split `c_open` uses. `openat64` is the 32-bit redirect
// and is not copied.
#[cfg(all(unix, target_os = "macos"))]
crate::rffi::llexternal!(
    pub c_openat = "openat",
    [
        crate::rffi::INT,
        *const libc::c_char,
        crate::rffi::INT,
        crate::rffi::INT
    ],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO,
    natural_arity = 3
);

#[cfg(all(unix, not(target_os = "macos")))]
crate::rffi::llexternal!(
    pub c_openat = "openat",
    [
        crate::rffi::INT,
        *const libc::c_char,
        crate::rffi::INT,
        libc::mode_t
    ],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

// `rposix.c_faccessat` leaves `save_err` at `RFFI_ERR_NONE`. A refusal is
// false, not an error.
#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_faccessat = "faccessat",
    [
        crate::rffi::INT,
        *const libc::c_char,
        crate::rffi::INT,
        crate::rffi::INT
    ],
    crate::rffi::INT,
    compilation_info = POSIX_ECI
);

// `rposix.c_fchmodat` saves errno. The mode parameter is `mode_t`.
// `rposix.c_fchmodat` spells that parameter `rffi.INT`.
#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_fchmodat = "fchmodat",
    [
        crate::rffi::INT,
        *const libc::c_char,
        libc::mode_t,
        crate::rffi::INT
    ],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

// `rposix.c_fchownat` saves errno. Owner and group are `rffi.INT`, matching
// `c_chown`, so `-1` leaves that id unchanged.
#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_fchownat = "fchownat",
    [
        crate::rffi::INT,
        *const libc::c_char,
        crate::rffi::INT,
        crate::rffi::INT,
        crate::rffi::INT
    ],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

// `rposix.c_mkdirat` saves errno. The mode parameter is `mode_t`.
#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_mkdirat = "mkdirat",
    [crate::rffi::INT, *const libc::c_char, libc::mode_t],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

// `rposix.c_unlinkat` saves errno.
#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_unlinkat = "unlinkat",
    [crate::rffi::INT, *const libc::c_char, crate::rffi::INT],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

// `rposix.c_readlinkat` is behind `HAVE_READLINKAT` and saves errno.
#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_readlinkat = "readlinkat",
    [
        crate::rffi::INT,
        *const libc::c_char,
        *mut libc::c_char,
        crate::rffi::SIZE_T
    ],
    crate::rffi::SSIZE_T,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

// `rposix.c_linkat` saves errno.
#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_linkat = "linkat",
    [
        crate::rffi::INT,
        *const libc::c_char,
        crate::rffi::INT,
        *const libc::c_char,
        crate::rffi::INT
    ],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

// `rposix.c_symlinkat` is behind `HAVE_SYMLINKAT` and saves errno.
#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_symlinkat = "symlinkat",
    [*const libc::c_char, crate::rffi::INT, *const libc::c_char],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

// `rposix.c_rename` and `rposix.c_renameat` save errno.
#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_rename = "rename",
    [*const libc::c_char, *const libc::c_char],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_renameat = "renameat",
    [
        crate::rffi::INT,
        *const libc::c_char,
        crate::rffi::INT,
        *const libc::c_char
    ],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

/// `rposix.rename`.
#[cfg(unix)]
pub fn rename(path1: &[u8], path2: &[u8]) -> Result<(), i32> {
    let c1 = std::ffi::CString::new(path1).map_err(|_| libc::EINVAL)?;
    let c2 = std::ffi::CString::new(path2).map_err(|_| libc::EINVAL)?;
    let ret = unsafe { c_rename(c1.as_ptr(), c2.as_ptr()) };
    if ret < 0 {
        Err(get_saved_errno())
    } else {
        Ok(())
    }
}

/// `rposix.replace`. Unix is `rename`.
#[cfg(unix)]
pub fn replace(path1: &[u8], path2: &[u8]) -> Result<(), i32> {
    rename(path1, path2)
}

// `rposix.c_mkfifoat` saves errno. `rposix.c_mknodat` saves errno. Its
// device argument is `rffi.INT`, matching `rposix.c_mknodat`.
#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_mkfifoat = "mkfifoat",
    [crate::rffi::INT, *const libc::c_char, libc::mode_t],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_mknodat = "mknodat",
    [
        crate::rffi::INT,
        *const libc::c_char,
        libc::mode_t,
        crate::rffi::INT
    ],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

// `rposix_stat.c_fstatat` is `macro=True` and saves errno;
// `rffi.py generate_macro_wrapper` emits `pypy_macro_wrapper_fstatat`.
#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_fstatat = "fstatat",
    [
        crate::rffi::INT,
        *const libc::c_char,
        *mut libc::stat,
        crate::rffi::INT
    ],
    crate::rffi::INT,
    compilation_info = STAT_ECI,
    save_err = RFFI_SAVE_ERRNO,
    macro = true
);

// `rposix.c_fdopendir` saves errno. On macOS it links `fdopendir$INODE64`
// so the `DIR*` matches `libc::readdir`. `rposix.c_rewinddir` returns void
// and is `releasegil=False`; the same inode64 alias applies.
// `rposix.c_dirfd` is `macro=True` (`rffi.py generate_macro_wrapper`) and
// `releasegil=False`.
#[cfg(unix)]
crate::rffi::llexternal!(
    #[cfg_attr(
        all(target_os = "macos", target_arch = "x86_64"),
        link_name = "fdopendir$INODE64"
    )]
    #[cfg_attr(
        all(target_os = "macos", target_arch = "x86"),
        link_name = "fdopendir$INODE64$UNIX2003"
    )]
    pub c_fdopendir = "fdopendir",
    [crate::rffi::INT],
    DIRP,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    #[cfg_attr(
        all(target_os = "macos", target_arch = "x86_64"),
        link_name = "rewinddir$INODE64"
    )]
    #[cfg_attr(
        all(target_os = "macos", target_arch = "x86"),
        link_name = "rewinddir$INODE64$UNIX2003"
    )]
    pub c_rewinddir = "rewinddir",
    [DIRP],
    (),
    compilation_info = POSIX_ECI,
    releasegil = false
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_dirfd = "dirfd",
    [DIRP],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    releasegil = false,
    macro = true
);

/// `rposix._listdir`. Closes `dirp`. `rewind` is `c_rewinddir` before close
/// (`rposix.fdlistdir`).
#[cfg(unix)]
pub fn _listdir(
    dirp: DIRP,
    rewind: bool,
) -> Result<Result<Vec<Vec<u8>>, i32>, crate::rffi::MemoryError> {
    let mut result = Vec::new();
    let error;
    loop {
        let direntp = unsafe { c_readdir(dirp) };
        if direntp.is_null() {
            error = get_saved_errno();
            break;
        }
        let name = unsafe {
            crate::rffi::charp2str(
                (*direntp).c_d_name.as_ptr() as *const libc::c_char as crate::rffi::CCHARP
            )?
        };
        if name != b"." && name != b".." {
            result.push(name);
        }
    }
    if rewind {
        unsafe { c_rewinddir(dirp) };
    }
    unsafe {
        let _ = c_closedir(dirp);
    }
    if error != 0 {
        Ok(Err(error))
    } else {
        Ok(Ok(result))
    }
}

/// `rposix.listdir` (`replace_os_function('listdir')`).
#[cfg(unix)]
#[majit_macros::replace_os_function("listdir")]
pub fn listdir(path: &[u8]) -> Result<Result<Vec<Vec<u8>>, i32>, crate::rffi::MemoryError> {
    let c_path = match std::ffi::CString::new(path) {
        Ok(c_path) => c_path,
        Err(_) => return Ok(Err(libc::EINVAL)),
    };
    let dirp = unsafe { c_opendir(c_path.as_ptr()) };
    if dirp.is_null() {
        return Ok(Err(get_saved_errno()));
    }
    _listdir(dirp, false)
}

/// `rposix.fdlistdir`. Closes `dirfd`.
#[cfg(unix)]
pub fn fdlistdir(
    dirfd: crate::rffi::INT,
) -> Result<Result<Vec<Vec<u8>>, i32>, crate::rffi::MemoryError> {
    let dirp = unsafe { c_fdopendir(dirfd) };
    if dirp.is_null() {
        let error = get_saved_errno();
        unsafe {
            let _ = c_close(dirfd);
        }
        return Ok(Err(error));
    }
    _listdir(dirp, true)
}

// `rposix.c_execv` and `rposix.c_execve` save errno.
#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_execv = "execv",
    [*const libc::c_char, *const *const libc::c_char],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_execve = "execve",
    [
        *const libc::c_char,
        *const *const libc::c_char,
        *const *const libc::c_char
    ],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

// `rposix.c_fexecve` is behind `HAVE_FEXECVE` and saves errno.
#[cfg(rposix_have_fexecve)]
crate::rffi::llexternal!(
    pub c_fexecve = "fexecve",
    [
        crate::rffi::INT,
        *const *const libc::c_char,
        *const *const libc::c_char
    ],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

// `rposix.c_waitpid` saves errno and returns a pid. macOS x86 links
// `waitpid$UNIX2003`.
#[cfg(unix)]
crate::rffi::llexternal!(
    #[cfg_attr(
        all(target_os = "macos", target_arch = "x86"),
        link_name = "waitpid$UNIX2003"
    )]
    pub c_waitpid = "waitpid",
    [libc::pid_t, *mut libc::c_int, crate::rffi::INT],
    libc::pid_t,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

// `_resource_build.py` CFFI `wait3` / `wait4`, reached from
// `lib_pypy/_pypy_wait.py`. The declarations are the libc forms; errno is
// saved because a `-1` pid is the failure.
#[cfg(unix)]
crate::rffi::external_compilation_info! {
    const WAIT_ECI = {
        includes: ["sys/types.h", "sys/time.h", "sys/resource.h", "sys/wait.h"],
    };
}

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_wait3 = "wait3",
    [*mut libc::c_int, crate::rffi::INT, *mut libc::rusage],
    libc::pid_t,
    compilation_info = WAIT_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_wait4 = "wait4",
    [libc::pid_t, *mut libc::c_int, crate::rffi::INT, *mut libc::rusage],
    libc::pid_t,
    compilation_info = WAIT_ECI,
    save_err = RFFI_SAVE_ERRNO
);

/// `rposix.py` `WAIT_MACROS`.
#[cfg(unix)]
pub const WAIT_MACROS: [&str; 8] = [
    "WCOREDUMP",
    "WIFSTOPPED",
    "WIFSIGNALED",
    "WIFEXITED",
    "WEXITSTATUS",
    "WSTOPSIG",
    "WTERMSIG",
    "WIFCONTINUED",
];

/// `rposix.py` `_make_waitmacro`: `external(name, [rffi.INT], lltype.Signed,
/// macro=_MACRO_ON_POSIX)`. `WAIT_ECI` already includes `sys/wait.h`.
#[cfg(unix)]
#[allow(non_snake_case)]
mod wait_macros {
    crate::rffi::llexternal!(
        pub c_WCOREDUMP = "WCOREDUMP",
        [crate::rffi::INT],
        crate::rffi::SIGNED,
        compilation_info = super::WAIT_ECI,
        macro = true
    );
    crate::rffi::llexternal!(
        pub c_WIFSTOPPED = "WIFSTOPPED",
        [crate::rffi::INT],
        crate::rffi::SIGNED,
        compilation_info = super::WAIT_ECI,
        macro = true
    );
    crate::rffi::llexternal!(
        pub c_WIFSIGNALED = "WIFSIGNALED",
        [crate::rffi::INT],
        crate::rffi::SIGNED,
        compilation_info = super::WAIT_ECI,
        macro = true
    );
    crate::rffi::llexternal!(
        pub c_WIFEXITED = "WIFEXITED",
        [crate::rffi::INT],
        crate::rffi::SIGNED,
        compilation_info = super::WAIT_ECI,
        macro = true
    );
    crate::rffi::llexternal!(
        pub c_WEXITSTATUS = "WEXITSTATUS",
        [crate::rffi::INT],
        crate::rffi::SIGNED,
        compilation_info = super::WAIT_ECI,
        macro = true
    );
    crate::rffi::llexternal!(
        pub c_WSTOPSIG = "WSTOPSIG",
        [crate::rffi::INT],
        crate::rffi::SIGNED,
        compilation_info = super::WAIT_ECI,
        macro = true
    );
    crate::rffi::llexternal!(
        pub c_WTERMSIG = "WTERMSIG",
        [crate::rffi::INT],
        crate::rffi::SIGNED,
        compilation_info = super::WAIT_ECI,
        macro = true
    );
    crate::rffi::llexternal!(
        pub c_WIFCONTINUED = "WIFCONTINUED",
        [crate::rffi::INT],
        crate::rffi::SIGNED,
        compilation_info = super::WAIT_ECI,
        macro = true
    );

    #[majit_macros::replace_os_function("WCOREDUMP")]
    pub fn WCOREDUMP(status: i32) -> bool {
        unsafe { c_WCOREDUMP(status) != 0 }
    }
    #[majit_macros::replace_os_function("WIFSTOPPED")]
    pub fn WIFSTOPPED(status: i32) -> bool {
        unsafe { c_WIFSTOPPED(status) != 0 }
    }
    #[majit_macros::replace_os_function("WIFSIGNALED")]
    pub fn WIFSIGNALED(status: i32) -> bool {
        unsafe { c_WIFSIGNALED(status) != 0 }
    }
    #[majit_macros::replace_os_function("WIFEXITED")]
    pub fn WIFEXITED(status: i32) -> bool {
        unsafe { c_WIFEXITED(status) != 0 }
    }
    #[majit_macros::replace_os_function("WEXITSTATUS")]
    pub fn WEXITSTATUS(status: i32) -> i64 {
        unsafe { c_WEXITSTATUS(status) as i64 }
    }
    #[majit_macros::replace_os_function("WSTOPSIG")]
    pub fn WSTOPSIG(status: i32) -> i64 {
        unsafe { c_WSTOPSIG(status) as i64 }
    }
    #[majit_macros::replace_os_function("WTERMSIG")]
    pub fn WTERMSIG(status: i32) -> i64 {
        unsafe { c_WTERMSIG(status) as i64 }
    }
    #[majit_macros::replace_os_function("WIFCONTINUED")]
    pub fn WIFCONTINUED(status: i32) -> bool {
        unsafe { c_WIFCONTINUED(status) != 0 }
    }
}

#[cfg(unix)]
pub use wait_macros::{
    WCOREDUMP, WEXITSTATUS, WIFCONTINUED, WIFEXITED, WIFSIGNALED, WIFSTOPPED, WSTOPSIG, WTERMSIG,
    c_WCOREDUMP, c_WEXITSTATUS, c_WIFCONTINUED, c_WIFEXITED, c_WIFSIGNALED, c_WIFSTOPPED,
    c_WSTOPSIG, c_WTERMSIG,
};

// `rposix.c_getlogin` is `releasegil=False` and saves errno.
#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_getlogin = "getlogin",
    [],
    *mut libc::c_char,
    compilation_info = POSIX_ECI,
    releasegil = false,
    save_err = RFFI_SAVE_ERRNO
);

// `rposix.c_ttyname` takes the descriptor as a C int. It is
// `releasegil=False` and saves errno.
#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_ttyname = "ttyname",
    [crate::rffi::INT],
    *mut libc::c_char,
    compilation_info = POSIX_ECI,
    releasegil = false,
    save_err = RFFI_SAVE_ERRNO
);

// `rposix.c_system` does not save errno. The result is the wait status.
// macOS x86 links `system$UNIX2003`.
#[cfg(unix)]
crate::rffi::llexternal!(
    #[cfg_attr(
        all(target_os = "macos", target_arch = "x86"),
        link_name = "system$UNIX2003"
    )]
    pub c_system = "system",
    [*const libc::c_char],
    crate::rffi::INT,
    compilation_info = POSIX_ECI
);

// `rposix.c_chroot` is `macro=_MACRO_ON_POSIX` (`rffi.py generate_macro_wrapper`)
// and saves errno.
#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_chroot = "chroot",
    [*const libc::c_char],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO,
    macro = true
);

// `rposix.c_uname` saves errno. The buffer is `struct utsname`.
#[cfg(unix)]
crate::rffi::external_compilation_info! {
    const UTSNAME_ECI = {
        includes: ["sys/utsname.h"],
    };
}

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_uname = "uname",
    [*mut UTSNAME],
    crate::rffi::INT,
    compilation_info = UTSNAME_ECI,
    save_err = RFFI_SAVE_ERRNO
);

// `rposix.c_times` uses `RFFI_FULL_ERRNO_ZERO` because a clock_t of -1
// is also a successful elapsed count. The buffer is `struct tms`.
#[cfg(unix)]
crate::rffi::external_compilation_info! {
    const TIMES_ECI = {
        includes: ["sys/times.h"],
    };
}

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_times = "times",
    [*mut TMS],
    CLOCK_T,
    compilation_info = TIMES_ECI,
    save_err = RFFI_FULL_ERRNO_ZERO
);

/// `rposix.CLOCK_TICKS_PER_SECOND = float(os.sysconf('SC_CLK_TCK'))`.
/// Upstream binds it once at translation time; this reads it once, on first
/// use.
#[cfg(unix)]
pub static CLOCK_TICKS_PER_SECOND: std::sync::LazyLock<f64> =
    std::sync::LazyLock::new(|| unsafe { libc::sysconf(libc::_SC_CLK_TCK) } as f64);

// `rposix.c_getloadavg` leaves `save_err` at `RFFI_ERR_NONE`.
// `rposix.getloadavg` raises a bare `OSError` when the count is not 3.
// `<stdlib.h>` declares `getloadavg`.
#[cfg(unix)]
crate::rffi::external_compilation_info! {
    const LOADAVG_ECI = {
        includes: ["stdlib.h"],
    };
}

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_getloadavg = "getloadavg",
    [*mut f64, crate::rffi::INT],
    crate::rffi::INT,
    compilation_info = LOADAVG_ECI
);

#[cfg(target_os = "windows")]
crate::rffi::external_compilation_info! {
    const UMASK_ECI = {
        includes: ["io.h", "sys/stat.h"],
    };
}

// `rposix.c_umask`: `external(UNDERSCORE_ON_WIN32 + 'umask', ...)`.
#[cfg(target_os = "windows")]
crate::rffi::llexternal!(
    pub c_umask = "_umask",
    [crate::rffi::INT],
    crate::rffi::INT,
    compilation_info = UMASK_ECI
);

/// `rposix.umask`, `_WIN32` arm.
#[cfg(target_os = "windows")]
pub fn umask(newmask: crate::rffi::INT) -> i64 {
    unsafe { c_umask(newmask) as i64 }
}

/// `rposix.kill`, `_WIN32` arm.
#[cfg(target_os = "windows")]
pub fn kill(pid: crate::rffi::INT, sig: crate::rffi::INT) -> Result<(), rwin32::WindowsError> {
    if sig as rwin32::DWORD == rwin32::CTRL_C_EVENT
        || sig as rwin32::DWORD == rwin32::CTRL_BREAK_EVENT
    {
        if unsafe { rwin32::GenerateConsoleCtrlEvent(sig as rwin32::DWORD, pid as rwin32::DWORD) }
            == 0
        {
            return Err(rwin32::lastSavedWindowsError(
                "kill() failed generating event",
            ));
        }
        return Ok(());
    }
    let handle = rwin32::OpenProcess(rwin32::PROCESS_ALL_ACCESS, 0, pid as rwin32::DWORD)?;
    let result = if unsafe { rwin32::TerminateProcess(handle, sig as crate::rffi::UINT) } == 0 {
        Err(rwin32::lastSavedWindowsError(
            "kill() failed to terminate process",
        ))
    } else {
        Ok(())
    };
    unsafe { rwin32::CloseHandle(handle) };
    result
}

/// `rposix.getloadavg`.
#[cfg(unix)]
pub fn getloadavg() -> Result<[f64; 3], ()> {
    let mut load = [0.0f64; 3];
    let r = unsafe { c_getloadavg(load.as_mut_ptr(), 3) };
    if r != 3 { Err(()) } else { Ok(load) }
}

// `rposix.c_major`, `c_minor`, and `c_makedev` are `macro=True`
// (`rffi.py generate_macro_wrapper`). Each group names the signature that
// target's `major` / `minor` / `makedev` has. `rposix` spells every
// argument `rffi.INT`.
#[cfg(any(target_os = "macos", target_os = "ios"))]
crate::rffi::llexternal!(
    pub c_major = "major",
    [libc::dev_t],
    i32,
    compilation_info = POSIX_ECI,
    macro = true
);

#[cfg(any(target_os = "macos", target_os = "ios"))]
crate::rffi::llexternal!(
    pub c_minor = "minor",
    [libc::dev_t],
    i32,
    compilation_info = POSIX_ECI,
    macro = true
);

#[cfg(any(target_os = "macos", target_os = "ios"))]
crate::rffi::llexternal!(
    pub c_makedev = "makedev",
    [i32, i32],
    libc::dev_t,
    compilation_info = POSIX_ECI,
    macro = true
);

#[cfg(any(target_os = "linux", target_os = "openbsd", target_os = "emscripten"))]
crate::rffi::llexternal!(
    pub c_major = "major",
    [libc::dev_t],
    libc::c_uint,
    compilation_info = POSIX_ECI,
    macro = true
);

#[cfg(any(target_os = "linux", target_os = "openbsd", target_os = "emscripten"))]
crate::rffi::llexternal!(
    pub c_minor = "minor",
    [libc::dev_t],
    libc::c_uint,
    compilation_info = POSIX_ECI,
    macro = true
);

#[cfg(any(target_os = "linux", target_os = "openbsd", target_os = "emscripten"))]
crate::rffi::llexternal!(
    pub c_makedev = "makedev",
    [libc::c_uint, libc::c_uint],
    libc::dev_t,
    compilation_info = POSIX_ECI,
    macro = true
);

#[cfg(all(
    unix,
    not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "linux",
        target_os = "openbsd",
        target_os = "emscripten"
    ))
))]
crate::rffi::llexternal!(
    pub c_major = "major",
    [libc::dev_t],
    libc::c_int,
    compilation_info = POSIX_ECI,
    macro = true
);

#[cfg(all(
    unix,
    not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "linux",
        target_os = "openbsd",
        target_os = "emscripten"
    ))
))]
crate::rffi::llexternal!(
    pub c_minor = "minor",
    [libc::dev_t],
    libc::c_int,
    compilation_info = POSIX_ECI,
    macro = true
);

#[cfg(all(
    unix,
    not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "linux",
        target_os = "openbsd",
        target_os = "emscripten"
    ))
))]
crate::rffi::llexternal!(
    pub c_makedev = "makedev",
    [libc::c_uint, libc::c_uint],
    libc::dev_t,
    compilation_info = POSIX_ECI,
    macro = true
);

// `rposix.c_sysconf`, `c_pathconf`, `c_fpathconf`, and `c_confstr` use
// `RFFI_FULL_ERRNO_ZERO`: `-1` or a zero length with errno 0 is an answer.
// macOS x86 links `confstr$UNIX2003`. Android has no `confstr`.
#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_sysconf = "sysconf",
    [crate::rffi::INT],
    crate::rffi::LONG,
    compilation_info = POSIX_ECI,
    save_err = RFFI_FULL_ERRNO_ZERO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_pathconf = "pathconf",
    [*const libc::c_char, crate::rffi::INT],
    crate::rffi::LONG,
    compilation_info = POSIX_ECI,
    save_err = RFFI_FULL_ERRNO_ZERO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_fpathconf = "fpathconf",
    [crate::rffi::INT, crate::rffi::INT],
    crate::rffi::LONG,
    compilation_info = POSIX_ECI,
    save_err = RFFI_FULL_ERRNO_ZERO
);

#[cfg(all(unix, not(target_os = "android")))]
crate::rffi::llexternal!(
    #[cfg_attr(
        all(target_os = "macos", target_arch = "x86"),
        link_name = "confstr$UNIX2003"
    )]
    pub c_confstr = "confstr",
    [crate::rffi::INT, *mut libc::c_char, crate::rffi::SIZE_T],
    crate::rffi::SIZE_T,
    compilation_info = POSIX_ECI,
    save_err = RFFI_FULL_ERRNO_ZERO
);

// `<sched.h>` is its own compilation info. `rposix.c_sched_yield` leaves
// `save_err` at `RFFI_ERR_NONE`, but `rposix.sched_yield` still reads
// `get_saved_errno` through `handle_posix_error`. The builtin retries
// EINTR, so this declaration saves errno. `rposix.c_sched_get_priority_max`
// uses `RFFI_FULL_ERRNO_ZERO`. `rposix.c_sched_get_priority_min` saves errno.
#[cfg(unix)]
crate::rffi::external_compilation_info! {
    const SCHED_ECI = {
        includes: ["sched.h"],
    };
}

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_sched_yield = "sched_yield",
    [],
    crate::rffi::INT,
    compilation_info = SCHED_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_sched_get_priority_max = "sched_get_priority_max",
    [crate::rffi::INT],
    crate::rffi::INT,
    compilation_info = SCHED_ECI,
    save_err = RFFI_FULL_ERRNO_ZERO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_sched_get_priority_min = "sched_get_priority_min",
    [crate::rffi::INT],
    crate::rffi::INT,
    compilation_info = SCHED_ECI,
    save_err = RFFI_SAVE_ERRNO
);

// `rposix.c_sched_rr_get_interval`, `c_sched_getscheduler`, `c_sched_getparam`,
// `c_sched_setscheduler`, and `c_sched_setparam` sit under
// `if HAVE_SCHED_GETPARAM:`. They use `RFFI_FULL_ERRNO_ZERO`. The setters
// are absent from musl.
#[cfg(rposix_have_sched_getparam)]
crate::rffi::llexternal!(
    pub c_sched_rr_get_interval = "sched_rr_get_interval",
    [libc::pid_t, *mut TIMESPEC],
    crate::rffi::INT,
    compilation_info = SCHED_ECI,
    save_err = RFFI_FULL_ERRNO_ZERO
);

#[cfg(rposix_have_sched_getparam)]
crate::rffi::llexternal!(
    pub c_sched_getscheduler = "sched_getscheduler",
    [libc::pid_t],
    crate::rffi::INT,
    compilation_info = SCHED_ECI,
    save_err = RFFI_FULL_ERRNO_ZERO
);

#[cfg(rposix_have_sched_getparam)]
crate::rffi::llexternal!(
    pub c_sched_getparam = "sched_getparam",
    [libc::pid_t, *mut SCHED_PARAM],
    crate::rffi::INT,
    compilation_info = SCHED_ECI,
    save_err = RFFI_FULL_ERRNO_ZERO
);

#[cfg(all(rposix_have_sched_getparam, not(target_env = "musl")))]
crate::rffi::llexternal!(
    pub c_sched_setscheduler = "sched_setscheduler",
    [libc::pid_t, crate::rffi::INT, *const SCHED_PARAM],
    crate::rffi::INT,
    compilation_info = SCHED_ECI,
    save_err = RFFI_FULL_ERRNO_ZERO
);

#[cfg(all(rposix_have_sched_getparam, not(target_env = "musl")))]
crate::rffi::llexternal!(
    pub c_sched_setparam = "sched_setparam",
    [libc::pid_t, *const SCHED_PARAM],
    crate::rffi::INT,
    compilation_info = SCHED_ECI,
    save_err = RFFI_FULL_ERRNO_ZERO
);

// `rposix.c_unshare` saves errno. Behind `HAVE_UNSHARE`.
// `c_sched_getaffinity` and `c_sched_setaffinity` save errno.
// `sys.platform.startswith('linux')`. The affinity mask is a
// `c_ulong` word array (`rposix.CPU_MASK_P`), not `cpu_set_t`.
#[cfg(rposix_have_unshare)]
crate::rffi::llexternal!(
    pub c_unshare = "unshare",
    [crate::rffi::INT],
    crate::rffi::INT,
    compilation_info = SCHED_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(any(target_os = "linux", target_os = "android"))]
crate::rffi::llexternal!(
    pub c_sched_getaffinity = "sched_getaffinity",
    [libc::pid_t, crate::rffi::SIZE_T, crate::rffi::VOIDP],
    crate::rffi::INT,
    compilation_info = SCHED_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(any(target_os = "linux", target_os = "android"))]
crate::rffi::llexternal!(
    pub c_sched_setaffinity = "sched_setaffinity",
    [libc::pid_t, crate::rffi::SIZE_T, crate::rffi::VOIDP],
    crate::rffi::INT,
    compilation_info = SCHED_ECI,
    save_err = RFFI_SAVE_ERRNO
);

// `rposix.c_getpriority` uses `RFFI_FULL_ERRNO_ZERO` because `-1` is a
// successful priority. `rposix.c_setpriority` saves errno. `who` is `id_t`.
#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_getpriority = "getpriority",
    [crate::rffi::INT, ID_T],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_FULL_ERRNO_ZERO
);

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_setpriority = "setpriority",
    [crate::rffi::INT, ID_T, crate::rffi::INT],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

// `rposix.c_initgroups` saves errno. The second argument is `gid_t` on
// the hosts that declare it that way; Darwin's `initgroups` takes `int`.
#[cfg(any(target_os = "freebsd", target_os = "linux", target_os = "openbsd"))]
crate::rffi::llexternal!(
    pub c_initgroups = "initgroups",
    [*const libc::c_char, GID_T],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(any(target_os = "macos", target_os = "ios"))]
crate::rffi::llexternal!(
    pub c_initgroups = "initgroups",
    [*const libc::c_char, crate::rffi::INT],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

// `rposix.c_getgroupslist` is `getgrouplist` and saves errno. Darwin
// takes `int` for the group and the out-array; other unix hosts take
// `gid_t`. `<grp.h>` declares it.
#[cfg(unix)]
crate::rffi::external_compilation_info! {
    const GRP_ECI = {
        includes: ["grp.h"],
    };
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
crate::rffi::llexternal!(
    pub c_getgroupslist = "getgrouplist",
    [
        *const libc::c_char,
        crate::rffi::INT,
        *mut crate::rffi::INT,
        *mut crate::rffi::INT
    ],
    crate::rffi::INT,
    compilation_info = GRP_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(all(unix, not(any(target_os = "macos", target_os = "ios"))))]
crate::rffi::llexternal!(
    pub c_getgroupslist = "getgrouplist",
    [
        *const libc::c_char,
        GID_T,
        *mut GID_T,
        *mut crate::rffi::INT
    ],
    crate::rffi::INT,
    compilation_info = GRP_ECI,
    save_err = RFFI_SAVE_ERRNO
);

// `rposix.c_getresuid`, `c_getresgid`, `c_setresuid`, and `c_setresgid`
// save errno. Each id is `uid_t` or `gid_t`.
#[cfg(any(target_os = "android", target_os = "linux", target_os = "openbsd"))]
crate::rffi::llexternal!(
    pub c_getresuid = "getresuid",
    [*mut UID_T, *mut UID_T, *mut UID_T],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(any(target_os = "android", target_os = "linux", target_os = "openbsd"))]
crate::rffi::llexternal!(
    pub c_getresgid = "getresgid",
    [*mut GID_T, *mut GID_T, *mut GID_T],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(any(
    target_os = "android",
    target_os = "freebsd",
    target_os = "linux",
    target_os = "openbsd"
))]
crate::rffi::llexternal!(
    pub c_setresuid = "setresuid",
    [UID_T, UID_T, UID_T],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(any(target_os = "freebsd", target_os = "linux", target_os = "openbsd"))]
crate::rffi::llexternal!(
    pub c_setresgid = "setresgid",
    [GID_T, GID_T, GID_T],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

// `rposix.c_dup3` saves errno. It is the non-inheritable `dup2` on the
// hosts that have it.
#[cfg(any(target_os = "android", target_os = "linux", target_os = "freebsd"))]
crate::rffi::llexternal!(
    pub c_dup3 = "dup3",
    [crate::rffi::INT, crate::rffi::INT, crate::rffi::INT],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

// `rposix.eci_inheritable` is `eci.merge(...)`: POSIX_ECI includes plus
// the inheritable `separate_module_sources`. `%(HAVE_DUP3)d` is the
// `rffi_platform` probe; `majit-rlib/build.rs` asks `rffi_platform.Has('dup3')` (`majit_eci::rffi_platform`)
// and defines `HAVE_DUP3` to 0 or 1.
// The `ioctl_works` / `dup3_works` caches are relaxed atomics, as
// `set_inheritable` (`Python/fileutils.c`) and `os_dup2_impl` keep them for
// the free-threaded build.
// [3.15-spec] `rpy_set_inheritable` returns -1 on an O_PATH descriptor's EBADF;
// `set_inheritable` in `Python/fileutils.c` falls through to `fcntl` (bpo-44849).
// Observable: `lib-python/3/test/test_os/test_os.py` `test_get_set_inheritable_o_path`.
#[cfg(unix)]
crate::rffi::external_compilation_info! {
    const INHERITABLE_ECI = {
        includes: [
            "fcntl.h",
            "unistd.h",
            "sys/types.h",
            "sys/stat.h",
            "dirent.h",
            "string.h",
            "signal.h",
            "stdio.h",
        ],
        separate_module_sources: [r#"
#include <errno.h>
#include <sys/ioctl.h>

RPY_EXTERN
int rpy_set_inheritable(int fd, int inheritable)
{
    static int ioctl_works = -1;
    int flags;

    if (__atomic_load_n(&ioctl_works, __ATOMIC_RELAXED) != 0) {
        int request = inheritable ? FIONCLEX : FIOCLEX;
        int err = ioctl(fd, request, NULL);
        if (!err) {
            __atomic_store_n(&ioctl_works, 1, __ATOMIC_RELAXED);
            return 0;
        }

#ifdef O_PATH
        if (errno == EBADF) {
            /* ioctl(FIOCLEX) fails with EBADF on O_PATH descriptors on
               Linux and FreeBSD: fall through to fcntl() */
        }
        else
#endif
        if (errno != ENOTTY && errno != EACCES) {
            return -1;
        }
        else {
            /* ENOTTY: The ioctl is declared but not supported by the
               kernel.  EACCES: SELinux policy, this can be the case on
               Android. */
            __atomic_store_n(&ioctl_works, 0, __ATOMIC_RELAXED);
        }
        /* fallback to fcntl() if ioctl() does not work */
    }

    flags = fcntl(fd, F_GETFD);
    if (flags < 0)
        return -1;

    if (inheritable)
        flags &= ~FD_CLOEXEC;
    else
        flags |= FD_CLOEXEC;
    return fcntl(fd, F_SETFD, flags);
}

RPY_EXTERN
int rpy_get_inheritable(int fd)
{
    int flags = fcntl(fd, F_GETFD, 0);
    if (flags == -1)
        return -1;
    return !(flags & FD_CLOEXEC);
}

RPY_EXTERN
int rpy_dup_noninheritable(int fd)
{
#ifdef F_DUPFD_CLOEXEC
    return fcntl(fd, F_DUPFD_CLOEXEC, 0);
#else
    fd = dup(fd);
    if (fd >= 0) {
        if (rpy_set_inheritable(fd, 0) != 0) {
            close(fd);
            return -1;
        }
    }
    return fd;
#endif
}

RPY_EXTERN
int rpy_dup2_noninheritable(int fd, int fd2)
{
#ifdef F_DUP2FD_CLOEXEC
    return fcntl(fd, F_DUP2FD_CLOEXEC, fd2);

#else
# if HAVE_DUP3
    static int dup3_works = -1;
    int works = __atomic_load_n(&dup3_works, __ATOMIC_RELAXED);
    if (works != 0) {
        if (dup3(fd, fd2, O_CLOEXEC) >= 0)
            return 0;
        if (works == -1) {
            works = (errno != ENOSYS);
            __atomic_store_n(&dup3_works, works, __ATOMIC_RELAXED);
        }
        if (works)
            return -1;
    }
# endif
    if (dup2(fd, fd2) < 0)
        return -1;
    if (rpy_set_inheritable(fd2, 0) != 0) {
        close(fd2);
        return -1;
    }
    return 0;
#endif
}
"#],
        post_include_bits: [
            "RPY_EXTERN int rpy_set_inheritable(int, int);",
            "RPY_EXTERN int rpy_get_inheritable(int);",
            "RPY_EXTERN int rpy_dup_noninheritable(int);",
            "RPY_EXTERN int rpy_dup2_noninheritable(int, int);",
        ],
    };
}

#[cfg(unix)]
crate::rffi::llexternal!(
    pub _c_set_inheritable = "rpy_set_inheritable",
    [crate::rffi::INT, crate::rffi::INT],
    crate::rffi::INT,
    save_err = RFFI_SAVE_ERRNO,
    compilation_info = INHERITABLE_ECI
);
#[cfg(unix)]
crate::rffi::llexternal!(
    pub _c_get_inheritable = "rpy_get_inheritable",
    [crate::rffi::INT],
    crate::rffi::INT,
    save_err = RFFI_SAVE_ERRNO,
    compilation_info = INHERITABLE_ECI
);
#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_dup_noninheritable = "rpy_dup_noninheritable",
    [crate::rffi::INT],
    crate::rffi::INT,
    save_err = RFFI_SAVE_ERRNO,
    compilation_info = INHERITABLE_ECI
);
#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_dup2_noninheritable = "rpy_dup2_noninheritable",
    [crate::rffi::INT, crate::rffi::INT],
    crate::rffi::INT,
    save_err = RFFI_SAVE_ERRNO,
    compilation_info = INHERITABLE_ECI
);

/// `rposix.set_inheritable`.
#[cfg(unix)]
pub fn set_inheritable(fd: crate::rffi::INT, inheritable: bool) -> Result<(), i32> {
    handle_posix_error(unsafe { _c_set_inheritable(fd, inheritable as crate::rffi::INT) } as i64)
        .map(|_| ())
}

/// `rposix.get_inheritable`.
#[cfg(unix)]
pub fn get_inheritable(fd: crate::rffi::INT) -> Result<bool, i32> {
    handle_posix_error(unsafe { _c_get_inheritable(fd) } as i64).map(|res| res != 0)
}

/// `rposix.SetNonInheritableCache`. `cached_inheritable` is `-1` unknown,
/// `0` off, `1` on.
#[cfg(unix)]
pub struct SetNonInheritableCache {
    cached_inheritable: std::sync::atomic::AtomicI32,
}

#[cfg(unix)]
impl SetNonInheritableCache {
    pub const fn new() -> Self {
        Self {
            cached_inheritable: std::sync::atomic::AtomicI32::new(-1),
        }
    }

    /// `SetNonInheritableCache.set_non_inheritable`.
    pub fn set_non_inheritable(&self, fd: crate::rffi::INT) -> crate::rffi::INT {
        use std::sync::atomic::Ordering;
        if self.cached_inheritable.load(Ordering::Relaxed) == -1 {
            let res = unsafe { _c_get_inheritable(fd) };
            if res < 0 {
                return res;
            }
            self.cached_inheritable
                .store(i32::from(res != 0), Ordering::Relaxed);
        }
        if self.cached_inheritable.load(Ordering::Relaxed) == 1 {
            unsafe { _c_set_inheritable(fd, 0) }
        } else {
            0
        }
    }
}

// `rposix.cpucount_eci` / `_cpu_count`. Python picks the source per
// platform: `win32` vs `startswith(('linux', 'gnu'))` vs else. The else
// body's `#if`s stay in the C.
#[cfg(windows)]
crate::rffi::external_compilation_info! {
    const CPU_COUNT_ECI = {
        includes: ["Windows.h"],
        separate_module_sources: [r#"
        RPY_EXTERN int rpy_cpu_count(void) {
            SYSTEM_INFO sysinfo;
            GetSystemInfo(&sysinfo);
            return sysinfo.dwNumberOfProcessors;
        }
        "#],
        post_include_bits: ["RPY_EXTERN int rpy_cpu_count(void);"],
    };
}

#[cfg(all(unix, any(target_os = "linux", target_os = "android")))]
crate::rffi::external_compilation_info! {
    const CPU_COUNT_ECI = {
        includes: ["unistd.h"],
        separate_module_sources: [r#"
            RPY_EXTERN int rpy_cpu_count(void) {
                return sysconf(_SC_NPROCESSORS_ONLN);
            }
            "#],
        post_include_bits: ["RPY_EXTERN int rpy_cpu_count(void);"],
    };
}

#[cfg(all(unix, not(any(target_os = "linux", target_os = "android"))))]
crate::rffi::external_compilation_info! {
    const CPU_COUNT_ECI = {
        includes: ["sys/types.h", "sys/sysctl.h"],
        separate_module_sources: [r#"
            RPY_EXTERN int rpy_cpu_count(void) {
                int ncpu = 0;
            #if defined(__DragonFly__) || \
                defined(__OpenBSD__)   || \
                defined(__FreeBSD__)   || \
                defined(__NetBSD__)    || \
                defined(__APPLE__)
                int mib[2];
                size_t len = sizeof(ncpu);
                mib[0] = CTL_HW;
                mib[1] = HW_NCPU;
                if (sysctl(mib, 2, &ncpu, &len, NULL, 0) != 0)
                    ncpu = 0;
            #endif
                return ncpu;
            }
            "#],
        post_include_bits: ["RPY_EXTERN int rpy_cpu_count(void);"],
    };
}

#[cfg(unix)]
crate::rffi::llexternal!(
    pub _cpu_count = "rpy_cpu_count",
    [],
    crate::rffi::INT,
    compilation_info = CPU_COUNT_ECI
);
#[cfg(windows)]
crate::rffi::llexternal!(
    pub _cpu_count = "rpy_cpu_count",
    [],
    crate::rffi::INT,
    compilation_info = CPU_COUNT_ECI
);

// `rposix.eci_status_flags`.
#[cfg(unix)]
crate::rffi::external_compilation_info! {
    const STATUS_FLAGS_ECI = {
        includes: [
            "fcntl.h",
            "unistd.h",
            "sys/types.h",
            "sys/stat.h",
            "dirent.h",
            "string.h",
            "signal.h",
            "stdio.h",
        ],
        separate_module_sources: [r#"
    RPY_EXTERN
    int rpy_get_status_flags(int fd)
    {
        int flags;
        flags = fcntl(fd, F_GETFL, 0);
        return flags;
    }

    RPY_EXTERN
    int rpy_set_status_flags(int fd, int flags)
    {
        int res;
        res = fcntl(fd, F_SETFL, flags);
        return res;
    }
    "#],
        post_include_bits: [
            "RPY_EXTERN int rpy_get_status_flags(int);",
            "RPY_EXTERN int rpy_set_status_flags(int, int);",
        ],
    };
}

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_get_status_flags = "rpy_get_status_flags",
    [crate::rffi::INT],
    crate::rffi::INT,
    save_err = RFFI_SAVE_ERRNO,
    compilation_info = STATUS_FLAGS_ECI
);
#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_set_status_flags = "rpy_set_status_flags",
    [crate::rffi::INT, crate::rffi::INT],
    crate::rffi::INT,
    save_err = RFFI_SAVE_ERRNO,
    compilation_info = STATUS_FLAGS_ECI
);

// `rposix.c_pipe2` saves errno. `rposix.py` `if HAVE_PIPE2:`.
#[cfg(rposix_have_pipe2)]
crate::rffi::llexternal!(
    pub c_pipe2 = "pipe2",
    [*mut libc::c_int, crate::rffi::INT],
    crate::rffi::INT,
    compilation_info = POSIX_ECI,
    save_err = RFFI_SAVE_ERRNO
);

// `rposix.c_fork` is `_nowrapper=True`, so it neither releases the GIL
// nor saves errno. `rposix.fork` reads the live errno after the call.
#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_fork = "fork",
    [],
    libc::pid_t,
    compilation_info = POSIX_ECI,
    _nowrapper = true
);

// `rposix.c_openpty` saves errno. The header is `util.h` on Darwin, NetBSD,
// and OpenBSD, `libutil.h` on FreeBSD, and `pty.h` elsewhere. Non-Apple
// hosts link `libutil`.
#[cfg(all(unix, target_vendor = "apple"))]
crate::rffi::external_compilation_info! {
    const PTY_ECI = {
        includes: ["util.h"],
    };
}

#[cfg(all(unix, target_os = "freebsd"))]
crate::rffi::external_compilation_info! {
    const PTY_ECI = {
        includes: ["libutil.h"],
        libraries: ["util"],
    };
}

#[cfg(all(unix, any(target_os = "netbsd", target_os = "openbsd")))]
crate::rffi::external_compilation_info! {
    const PTY_ECI = {
        includes: ["util.h"],
        libraries: ["util"],
    };
}

#[cfg(all(
    unix,
    not(any(
        target_vendor = "apple",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd"
    ))
))]
crate::rffi::external_compilation_info! {
    const PTY_ECI = {
        includes: ["pty.h"],
        libraries: ["util"],
    };
}

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_openpty = "openpty",
    [
        *mut libc::c_int,
        *mut libc::c_int,
        *mut libc::c_char,
        *mut libc::termios,
        *mut libc::winsize
    ],
    crate::rffi::INT,
    compilation_info = PTY_ECI,
    save_err = RFFI_SAVE_ERRNO
);

// `rposix.c_forkpty` is `_nowrapper=True`. The master descriptor is an
// out-parameter; name/termios/winsize are null in `rposix.forkpty`.
#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_forkpty = "forkpty",
    [
        *mut libc::c_int,
        crate::rffi::VOIDP,
        *mut libc::termios,
        *mut libc::winsize
    ],
    libc::pid_t,
    compilation_info = PTY_ECI,
    _nowrapper = true
);

// `rposix.c_exit` is `_exit` and returns void. It does not save errno.
#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_exit = "_exit",
    [crate::rffi::INT],
    (),
    compilation_info = POSIX_ECI
);

// `rposix.c_sendfile` on linux takes an optional offset pointer and saves
// errno. A null offset is `rposix.sendfile_no_offset`.
#[cfg(any(target_os = "linux", target_os = "android"))]
crate::rffi::external_compilation_info! {
    const SENDFILE_ECI = {
        includes: ["sys/sendfile.h"],
    };
}

#[cfg(any(target_os = "linux", target_os = "android"))]
crate::rffi::llexternal!(
    pub c_sendfile = "sendfile",
    [
        crate::rffi::INT,
        crate::rffi::INT,
        *mut OFF_T,
        crate::rffi::SIZE_T
    ],
    crate::rffi::SSIZE_T,
    compilation_info = SENDFILE_ECI,
    save_err = RFFI_SAVE_ERRNO
);

// `rposix.c_sendfile` on BSD/Darwin (`elif not _WIN32`). Argument order is
// `in_fd, out_fd, offset, p_len, NULL, 0`. The VOIDP is `struct sf_hdtr`;
// PyPy passes null and does not implement headers/trailers.
#[cfg(all(unix, not(any(target_os = "linux", target_os = "android"))))]
crate::rffi::external_compilation_info! {
    const SENDFILE_ECI = {
        includes: ["sys/socket.h"],
    };
}

#[cfg(all(unix, not(any(target_os = "linux", target_os = "android"))))]
crate::rffi::llexternal!(
    pub c_sendfile = "sendfile",
    [
        crate::rffi::INT,
        crate::rffi::INT,
        OFF_T,
        *mut OFF_T,
        crate::rffi::VOIDP,
        crate::rffi::INT
    ],
    crate::rffi::SSIZE_T,
    compilation_info = SENDFILE_ECI,
    save_err = RFFI_SAVE_ERRNO
);

/// `rposix.sendfile` on BSD/Darwin. `c_sendfile(in_fd, out_fd, offset, p_len,
/// NULL, 0)`. EAGAIN/EBUSY with nonzero sbytes returns sbytes.
#[cfg(all(unix, not(any(target_os = "linux", target_os = "android"))))]
pub fn sendfile(
    out_fd: crate::rffi::INT,
    in_fd: crate::rffi::INT,
    offset: OFF_T,
    count: OFF_T,
) -> Result<OFF_T, i32> {
    let mut len = count;
    let res = unsafe { c_sendfile(in_fd, out_fd, offset, &mut len, core::ptr::null_mut(), 0) };
    if res != 0 {
        let errno = get_saved_errno();
        if matches!(errno, libc::EAGAIN | libc::EBUSY) && len != 0 {
            return Ok(len);
        }
        return Err(errno);
    }
    Ok(len)
}

/// Darwin `sendfile(2)` with an optional `sf_hdtr`. Same EAGAIN/EBUSY
/// sbytes rescue as [`sendfile`].
#[cfg(target_os = "macos")]
pub fn sendfile_hdtr(
    out_fd: crate::rffi::INT,
    in_fd: crate::rffi::INT,
    offset: OFF_T,
    count: OFF_T,
    headers: Option<&[libc::iovec]>,
    trailers: Option<&[libc::iovec]>,
    flags: crate::rffi::INT,
) -> Result<OFF_T, i32> {
    let mut len = count;
    let mut hdtr = libc::sf_hdtr {
        headers: headers
            .map(|h| h.as_ptr() as *mut libc::iovec)
            .unwrap_or(core::ptr::null_mut()),
        hdr_cnt: headers.map(|h| h.len() as libc::c_int).unwrap_or(0),
        trailers: trailers
            .map(|t| t.as_ptr() as *mut libc::iovec)
            .unwrap_or(core::ptr::null_mut()),
        trl_cnt: trailers.map(|t| t.len() as libc::c_int).unwrap_or(0),
    };
    let hdtr_ptr = if headers.is_none() && trailers.is_none() {
        core::ptr::null_mut()
    } else {
        (&raw mut hdtr).cast()
    };
    let res = unsafe { c_sendfile(in_fd, out_fd, offset, &mut len, hdtr_ptr, flags) };
    if res != 0 {
        let errno = get_saved_errno();
        if matches!(errno, libc::EAGAIN | libc::EBUSY) && len != 0 {
            return Ok(len);
        }
        return Err(errno);
    }
    Ok(len)
}

// `rposix.c_memfd_create` saves errno. `sys/mman.h` declares it.
// Behind `HAVE_MEMFD_CREATE`.
#[cfg(rposix_have_memfd_create)]
crate::rffi::external_compilation_info! {
    const MMAN_ECI = {
        includes: ["sys/mman.h"],
    };
}

#[cfg(rposix_have_memfd_create)]
crate::rffi::llexternal!(
    pub c_memfd_create = "memfd_create",
    [*const libc::c_char, crate::rffi::UINT],
    crate::rffi::INT,
    compilation_info = MMAN_ECI,
    save_err = RFFI_SAVE_ERRNO
);

// posix_spawn(3) family. The C functions return errno as the result (0
// success), so they do not save errno. There is no rpython/pypy
// `posix_spawn` owner; these declarations sit next to the other
// process-control externals.
#[cfg(any(target_os = "linux", target_os = "freebsd", target_os = "macos"))]
crate::rffi::external_compilation_info! {
    const SPAWN_ECI = {
        includes: ["spawn.h"],
    };
}

#[cfg(any(target_os = "linux", target_os = "freebsd", target_os = "macos"))]
crate::rffi::llexternal!(
    pub c_posix_spawn = "posix_spawn",
    [
        *mut libc::pid_t,
        *const libc::c_char,
        *const libc::posix_spawn_file_actions_t,
        *const libc::posix_spawnattr_t,
        *const *const libc::c_char,
        *const *const libc::c_char
    ],
    crate::rffi::INT,
    compilation_info = SPAWN_ECI
);

#[cfg(any(target_os = "linux", target_os = "freebsd", target_os = "macos"))]
crate::rffi::llexternal!(
    pub c_posix_spawnp = "posix_spawnp",
    [
        *mut libc::pid_t,
        *const libc::c_char,
        *const libc::posix_spawn_file_actions_t,
        *const libc::posix_spawnattr_t,
        *const *const libc::c_char,
        *const *const libc::c_char
    ],
    crate::rffi::INT,
    compilation_info = SPAWN_ECI
);

#[cfg(any(target_os = "linux", target_os = "freebsd", target_os = "macos"))]
crate::rffi::llexternal!(
    pub c_posix_spawnattr_init = "posix_spawnattr_init",
    [*mut libc::posix_spawnattr_t],
    crate::rffi::INT,
    compilation_info = SPAWN_ECI
);

#[cfg(any(target_os = "linux", target_os = "freebsd", target_os = "macos"))]
crate::rffi::llexternal!(
    pub c_posix_spawnattr_destroy = "posix_spawnattr_destroy",
    [*mut libc::posix_spawnattr_t],
    crate::rffi::INT,
    compilation_info = SPAWN_ECI
);

#[cfg(any(target_os = "linux", target_os = "freebsd", target_os = "macos"))]
crate::rffi::llexternal!(
    pub c_posix_spawnattr_setflags = "posix_spawnattr_setflags",
    [*mut libc::posix_spawnattr_t, libc::c_short],
    crate::rffi::INT,
    compilation_info = SPAWN_ECI
);

#[cfg(any(target_os = "linux", target_os = "freebsd", target_os = "macos"))]
crate::rffi::llexternal!(
    pub c_posix_spawnattr_setpgroup = "posix_spawnattr_setpgroup",
    [*mut libc::posix_spawnattr_t, libc::pid_t],
    crate::rffi::INT,
    compilation_info = SPAWN_ECI
);

#[cfg(any(target_os = "linux", target_os = "freebsd", target_os = "macos"))]
crate::rffi::llexternal!(
    pub c_posix_spawnattr_setsigmask = "posix_spawnattr_setsigmask",
    [*mut libc::posix_spawnattr_t, *const libc::sigset_t],
    crate::rffi::INT,
    compilation_info = SPAWN_ECI
);

#[cfg(any(target_os = "linux", target_os = "freebsd", target_os = "macos"))]
crate::rffi::llexternal!(
    pub c_posix_spawnattr_setsigdefault = "posix_spawnattr_setsigdefault",
    [*mut libc::posix_spawnattr_t, *const libc::sigset_t],
    crate::rffi::INT,
    compilation_info = SPAWN_ECI
);

#[cfg(all(
    any(target_os = "linux", target_os = "freebsd"),
    not(target_env = "musl")
))]
crate::rffi::llexternal!(
    pub c_posix_spawnattr_setschedpolicy = "posix_spawnattr_setschedpolicy",
    [*mut libc::posix_spawnattr_t, crate::rffi::INT],
    crate::rffi::INT,
    compilation_info = SPAWN_ECI
);

#[cfg(all(
    any(target_os = "linux", target_os = "freebsd"),
    not(target_env = "musl")
))]
crate::rffi::llexternal!(
    pub c_posix_spawnattr_setschedparam = "posix_spawnattr_setschedparam",
    [*mut libc::posix_spawnattr_t, *const libc::sched_param],
    crate::rffi::INT,
    compilation_info = SPAWN_ECI
);

#[cfg(any(target_os = "linux", target_os = "freebsd", target_os = "macos"))]
crate::rffi::llexternal!(
    pub c_posix_spawn_file_actions_init = "posix_spawn_file_actions_init",
    [*mut libc::posix_spawn_file_actions_t],
    crate::rffi::INT,
    compilation_info = SPAWN_ECI
);

#[cfg(any(target_os = "linux", target_os = "freebsd", target_os = "macos"))]
crate::rffi::llexternal!(
    pub c_posix_spawn_file_actions_destroy = "posix_spawn_file_actions_destroy",
    [*mut libc::posix_spawn_file_actions_t],
    crate::rffi::INT,
    compilation_info = SPAWN_ECI
);

#[cfg(any(target_os = "linux", target_os = "freebsd", target_os = "macos"))]
crate::rffi::llexternal!(
    pub c_posix_spawn_file_actions_addopen = "posix_spawn_file_actions_addopen",
    [
        *mut libc::posix_spawn_file_actions_t,
        crate::rffi::INT,
        *const libc::c_char,
        crate::rffi::INT,
        libc::mode_t
    ],
    crate::rffi::INT,
    compilation_info = SPAWN_ECI
);

#[cfg(any(target_os = "linux", target_os = "freebsd", target_os = "macos"))]
crate::rffi::llexternal!(
    pub c_posix_spawn_file_actions_addclose = "posix_spawn_file_actions_addclose",
    [*mut libc::posix_spawn_file_actions_t, crate::rffi::INT],
    crate::rffi::INT,
    compilation_info = SPAWN_ECI
);

#[cfg(any(target_os = "linux", target_os = "freebsd", target_os = "macos"))]
crate::rffi::llexternal!(
    pub c_posix_spawn_file_actions_adddup2 = "posix_spawn_file_actions_adddup2",
    [
        *mut libc::posix_spawn_file_actions_t,
        crate::rffi::INT,
        crate::rffi::INT
    ],
    crate::rffi::INT,
    compilation_info = SPAWN_ECI
);

// `rposix.py` xattr family under `sys.platform.startswith('linux')`.
// `XATTR_ECI` is `sys/xattr.h` and `linux/limits.h`. Every `c_*` saves errno.
#[cfg(any(target_os = "linux", target_os = "android"))]
crate::rffi::external_compilation_info! {
    const XATTR_ECI = {
        includes: ["sys/xattr.h", "linux/limits.h"],
    };
}

#[cfg(any(target_os = "linux", target_os = "android"))]
crate::rffi::llexternal!(
    pub c_fgetxattr = "fgetxattr",
    [
        crate::rffi::INT,
        *const libc::c_char,
        crate::rffi::VOIDP,
        crate::rffi::SIZE_T
    ],
    crate::rffi::SSIZE_T,
    compilation_info = XATTR_ECI,
    save_err = RFFI_SAVE_ERRNO
);
#[cfg(any(target_os = "linux", target_os = "android"))]
crate::rffi::llexternal!(
    pub c_getxattr = "getxattr",
    [
        *const libc::c_char,
        *const libc::c_char,
        crate::rffi::VOIDP,
        crate::rffi::SIZE_T
    ],
    crate::rffi::SSIZE_T,
    compilation_info = XATTR_ECI,
    save_err = RFFI_SAVE_ERRNO
);
#[cfg(any(target_os = "linux", target_os = "android"))]
crate::rffi::llexternal!(
    pub c_lgetxattr = "lgetxattr",
    [
        *const libc::c_char,
        *const libc::c_char,
        crate::rffi::VOIDP,
        crate::rffi::SIZE_T
    ],
    crate::rffi::SSIZE_T,
    compilation_info = XATTR_ECI,
    save_err = RFFI_SAVE_ERRNO
);
#[cfg(any(target_os = "linux", target_os = "android"))]
crate::rffi::llexternal!(
    pub c_fsetxattr = "fsetxattr",
    [
        crate::rffi::INT,
        *const libc::c_char,
        *const libc::c_char,
        crate::rffi::SIZE_T,
        crate::rffi::INT
    ],
    crate::rffi::INT,
    compilation_info = XATTR_ECI,
    save_err = RFFI_SAVE_ERRNO
);
#[cfg(any(target_os = "linux", target_os = "android"))]
crate::rffi::llexternal!(
    pub c_setxattr = "setxattr",
    [
        *const libc::c_char,
        *const libc::c_char,
        *const libc::c_char,
        crate::rffi::SIZE_T,
        crate::rffi::INT
    ],
    crate::rffi::INT,
    compilation_info = XATTR_ECI,
    save_err = RFFI_SAVE_ERRNO
);
#[cfg(any(target_os = "linux", target_os = "android"))]
crate::rffi::llexternal!(
    pub c_lsetxattr = "lsetxattr",
    [
        *const libc::c_char,
        *const libc::c_char,
        *const libc::c_char,
        crate::rffi::SIZE_T,
        crate::rffi::INT
    ],
    crate::rffi::INT,
    compilation_info = XATTR_ECI,
    save_err = RFFI_SAVE_ERRNO
);
#[cfg(any(target_os = "linux", target_os = "android"))]
crate::rffi::llexternal!(
    pub c_fremovexattr = "fremovexattr",
    [crate::rffi::INT, *const libc::c_char],
    crate::rffi::INT,
    compilation_info = XATTR_ECI,
    save_err = RFFI_SAVE_ERRNO
);
#[cfg(any(target_os = "linux", target_os = "android"))]
crate::rffi::llexternal!(
    pub c_removexattr = "removexattr",
    [*const libc::c_char, *const libc::c_char],
    crate::rffi::INT,
    compilation_info = XATTR_ECI,
    save_err = RFFI_SAVE_ERRNO
);
#[cfg(any(target_os = "linux", target_os = "android"))]
crate::rffi::llexternal!(
    pub c_lremovexattr = "lremovexattr",
    [*const libc::c_char, *const libc::c_char],
    crate::rffi::INT,
    compilation_info = XATTR_ECI,
    save_err = RFFI_SAVE_ERRNO
);
#[cfg(any(target_os = "linux", target_os = "android"))]
crate::rffi::llexternal!(
    pub c_flistxattr = "flistxattr",
    [crate::rffi::INT, *mut libc::c_char, crate::rffi::SIZE_T],
    crate::rffi::SSIZE_T,
    compilation_info = XATTR_ECI,
    save_err = RFFI_SAVE_ERRNO
);
#[cfg(any(target_os = "linux", target_os = "android"))]
crate::rffi::llexternal!(
    pub c_listxattr = "listxattr",
    [*const libc::c_char, *mut libc::c_char, crate::rffi::SIZE_T],
    crate::rffi::SSIZE_T,
    compilation_info = XATTR_ECI,
    save_err = RFFI_SAVE_ERRNO
);
#[cfg(any(target_os = "linux", target_os = "android"))]
crate::rffi::llexternal!(
    pub c_llistxattr = "llistxattr",
    [*const libc::c_char, *mut libc::c_char, crate::rffi::SIZE_T],
    crate::rffi::SSIZE_T,
    compilation_info = XATTR_ECI,
    save_err = RFFI_SAVE_ERRNO
);

#[cfg(all(test, feature = "host_env", not(feature = "sandbox")))]
mod tests {
    use super::*;
    use majit_jitcode::rffi::RFFI_ERR_ALL;

    #[test]
    fn alt_errno_round_trips_through_the_real_errno() {
        set_saved_alterrno(42);
        _errno_before(RFFI_ERR_ALL | RFFI_ALT_ERRNO);
        assert_eq!(unsafe { _get_errno() }, 42);
        unsafe { _set_errno(7) };
        _errno_after(RFFI_ERR_ALL | RFFI_ALT_ERRNO);
        assert_eq!(get_saved_alterrno(), 7);
        assert_eq!(get_saved_errno(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn cconfig_matches_libc_where_defined() {
        assert_eq!(SEEK_SET, Some(libc::SEEK_SET));
        assert_eq!(SEEK_CUR, Some(libc::SEEK_CUR));
        assert_eq!(SEEK_END, Some(libc::SEEK_END));
        // glibc types `PRIO_*` as unsigned `__priority_which_t`.
        assert_eq!(PRIO_PROCESS, Some(libc::PRIO_PROCESS as i32));
        assert_eq!(PRIO_PGRP, Some(libc::PRIO_PGRP as i32));
        assert_eq!(PRIO_USER, Some(libc::PRIO_USER as i32));
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            assert_eq!(SCHED_OTHER, Some(1));
            assert_eq!(SCHED_FIFO, Some(4));
            assert_eq!(SCHED_RR, Some(2));
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            assert_eq!(SCHED_OTHER, Some(libc::SCHED_OTHER));
            assert_eq!(SCHED_FIFO, Some(libc::SCHED_FIFO));
            assert_eq!(SCHED_RR, Some(libc::SCHED_RR));
        }
        #[cfg(any(target_os = "linux", target_os = "android"))]
        assert_eq!(SCHED_BATCH, Some(libc::SCHED_BATCH));
        assert_eq!(O_NONBLOCK, Some(libc::O_NONBLOCK));
        assert_eq!(F_LOCK, Some(libc::F_LOCK));
        assert_eq!(F_TLOCK, Some(libc::F_TLOCK));
        assert_eq!(F_ULOCK, Some(libc::F_ULOCK));
        assert_eq!(F_TEST, Some(libc::F_TEST));
        assert_eq!(O_CLOEXEC, Some(libc::O_CLOEXEC as i32));
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            // `rposix.eci` does not include `copyfile.h`; `DefinedConstantInteger`
            // leaves `COPYFILE_DATA` None. pypy3 `posix` has no `_COPYFILE_DATA`.
            assert_eq!(COPYFILE_DATA, None);
            assert!(!HAVE_PIPE2);
            assert!(!HAVE_DUP3);
        }
        #[cfg(any(target_os = "linux", target_os = "android"))]
        {
            assert!(HAVE_PIPE2);
            assert!(HAVE_DUP3);
            assert_eq!(POSIX_FADV_WILLNEED, Some(libc::POSIX_FADV_WILLNEED as i32));
            assert_eq!(POSIX_FADV_NORMAL, Some(libc::POSIX_FADV_NORMAL as i32));
            assert_eq!(
                POSIX_FADV_SEQUENTIAL,
                Some(libc::POSIX_FADV_SEQUENTIAL as i32)
            );
            assert_eq!(POSIX_FADV_RANDOM, Some(libc::POSIX_FADV_RANDOM as i32));
            assert_eq!(POSIX_FADV_NOREUSE, Some(libc::POSIX_FADV_NOREUSE as i32));
            assert_eq!(POSIX_FADV_DONTNEED, Some(libc::POSIX_FADV_DONTNEED as i32));
        }
        assert_eq!(std::mem::size_of::<TMS>(), std::mem::size_of::<libc::tms>());
        assert_eq!(
            std::mem::size_of::<UTIMBUF>(),
            std::mem::size_of::<libc::utimbuf>()
        );
        assert_eq!(
            std::mem::size_of::<DIRENT>(),
            std::mem::size_of::<libc::dirent>()
        );
        assert_eq!(
            std::mem::size_of::<UTSNAME>(),
            std::mem::size_of::<libc::utsname>()
        );
        #[cfg(rposix_have_utimes)]
        assert_eq!(
            std::mem::size_of::<TIMEVAL>(),
            std::mem::size_of::<libc::timeval>()
        );
        assert_eq!(
            std::mem::size_of::<TIMESPEC>(),
            std::mem::size_of::<libc::timespec>()
        );
        #[cfg(rposix_have_sched_getparam)]
        assert_eq!(
            std::mem::size_of::<SCHED_PARAM>(),
            std::mem::size_of::<libc::sched_param>()
        );
        #[cfg(any(target_os = "linux", target_os = "android"))]
        assert!(HAVE_SCHED_GETPARAM);
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        assert!(!HAVE_SCHED_GETPARAM);
        #[cfg(any(target_os = "linux", target_os = "android"))]
        {
            assert_eq!(XATTR_SIZE_MAX, Some(65536));
            assert_eq!(XATTR_CREATE, Some(libc::XATTR_CREATE as i32));
            assert_eq!(XATTR_REPLACE, Some(libc::XATTR_REPLACE as i32));
            assert_eq!(BUF_SIZES, [256, 65536]);
            assert!(HAVE_MEMFD_CREATE);
            assert_eq!(MFD_CLOEXEC, Some(libc::MFD_CLOEXEC as i32));
            assert!(HAVE_UNSHARE);
            assert_eq!(CLONE_FILES, Some(libc::CLONE_FILES as i32));
        }
        assert_eq!(AT_FDCWD, Some(libc::AT_FDCWD as i32));
        assert_eq!(AT_REMOVEDIR, Some(libc::AT_REMOVEDIR as i32));
        assert_eq!(AT_SYMLINK_NOFOLLOW, Some(libc::AT_SYMLINK_NOFOLLOW as i32));
        #[cfg(rposix_have_d_type)]
        {
            assert_eq!(DT_UNKNOWN, libc::DT_UNKNOWN as i32);
            assert_eq!(DT_REG, libc::DT_REG as i32);
            assert_eq!(DT_DIR, libc::DT_DIR as i32);
            assert_eq!(DT_LNK, libc::DT_LNK as i32);
        }
        assert!(HAVE_UTIMES);
    }

    #[test]
    fn zero_errno_before_clears_the_real_errno() {
        unsafe { _set_errno(5) };
        _errno_before(RFFI_ZERO_ERRNO_BEFORE);
        assert_eq!(unsafe { _get_errno() }, 0);
    }

    #[cfg(unix)]
    #[test]
    fn c_open_missing_path_saves_enoent() {
        let path = c"/no/such/pyre-rffi-open";
        let fd = unsafe { c_open(path.as_ptr(), libc::O_RDONLY, 0) };
        assert!(fd < 0);
        assert_eq!(get_saved_errno(), libc::ENOENT);
    }

    #[cfg(unix)]
    #[test]
    fn c_read_write_lseek_close_round_trip() {
        use std::os::unix::ffi::OsStrExt;
        let path = std::env::temp_dir().join(format!("pyre-rffi-posix-{}", std::process::id()));
        let c_path = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
        let fd = unsafe {
            c_open(
                c_path.as_ptr(),
                libc::O_CREAT | libc::O_RDWR | libc::O_TRUNC,
                0o600,
            )
        };
        assert!(fd >= 0, "c_open errno {}", get_saved_errno());
        let msg = b"hi";
        let wrote = unsafe { c_write(fd, msg.as_ptr() as *mut libc::c_void, msg.len()) };
        assert_eq!(wrote, 2, "c_write errno {}", get_saved_errno());
        assert_eq!(unsafe { c_lseek(fd, 0, SEEK_SET.unwrap()) }, 0);
        let mut buf = [0u8; 2];
        let got = unsafe { c_read(fd, buf.as_mut_ptr().cast(), buf.len()) };
        assert_eq!(got, 2, "c_read errno {}", get_saved_errno());
        assert_eq!(&buf, b"hi");
        assert_eq!(
            unsafe { c_close(fd) },
            0,
            "c_close errno {}",
            get_saved_errno()
        );
        let _ = std::fs::remove_file(&path);
    }

    #[cfg(unix)]
    #[test]
    fn c_dup_reads_what_c_write_wrote() {
        use std::os::unix::ffi::OsStrExt;
        let path = std::env::temp_dir().join(format!("pyre-rffi-dup-{}", std::process::id()));
        let c_path = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
        let fd = unsafe {
            c_open(
                c_path.as_ptr(),
                libc::O_CREAT | libc::O_RDWR | libc::O_TRUNC,
                0o600,
            )
        };
        assert!(fd >= 0, "c_open errno {}", get_saved_errno());
        let msg = b"dup";
        assert_eq!(
            unsafe { c_write(fd, msg.as_ptr() as *mut libc::c_void, msg.len()) },
            3
        );
        let duped = unsafe { c_dup(fd) };
        assert!(duped >= 0, "c_dup errno {}", get_saved_errno());
        assert_eq!(unsafe { c_lseek(duped, 0, SEEK_SET.unwrap()) }, 0);
        let mut buf = [0u8; 3];
        assert_eq!(
            unsafe { c_read(duped, buf.as_mut_ptr().cast(), buf.len()) },
            3
        );
        assert_eq!(&buf, b"dup");
        assert!(unsafe { c_isatty(fd) } == 0);
        let sink = unsafe { c_open(c"/dev/null".as_ptr(), libc::O_RDWR, 0) };
        assert!(sink >= 0, "c_open /dev/null errno {}", get_saved_errno());
        assert_eq!(
            unsafe { c_dup2(fd, sink) },
            sink,
            "c_dup2 errno {}",
            get_saved_errno()
        );
        assert_eq!(unsafe { c_lseek(sink, 0, SEEK_SET.unwrap()) }, 0);
        let mut via_dup2 = [0u8; 3];
        assert_eq!(
            unsafe { c_read(sink, via_dup2.as_mut_ptr().cast(), via_dup2.len()) },
            3
        );
        assert_eq!(&via_dup2, b"dup");
        assert_eq!(unsafe { c_close(sink) }, 0);
        assert_eq!(unsafe { c_close(duped) }, 0);
        assert_eq!(unsafe { c_close(fd) }, 0);
        let _ = std::fs::remove_file(&path);
    }

    #[cfg(unix)]
    #[test]
    fn c_stat_lstat_access_mkdir_unlink() {
        use std::os::unix::ffi::OsStrExt;
        let dir = std::env::temp_dir().join(format!("pyre-rffi-stat-{}", std::process::id()));
        let c_dir = std::ffi::CString::new(dir.as_os_str().as_bytes()).unwrap();
        assert_eq!(
            unsafe { c_mkdir(c_dir.as_ptr(), 0o700) },
            0,
            "c_mkdir errno {}",
            get_saved_errno()
        );
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { c_stat(c_dir.as_ptr(), &mut st) }, 0);
        assert_eq!(st.st_mode & libc::S_IFMT, libc::S_IFDIR);
        assert_eq!(unsafe { c_access(c_dir.as_ptr(), libc::F_OK) }, 0);

        let missing = c"/no/such/pyre-rffi-access";
        assert!(unsafe { c_access(missing.as_ptr(), libc::F_OK) } != 0);

        let file = dir.join("f");
        let c_file = std::ffi::CString::new(file.as_os_str().as_bytes()).unwrap();
        let fd = unsafe {
            c_open(
                c_file.as_ptr(),
                libc::O_CREAT | libc::O_RDWR | libc::O_TRUNC,
                0o600,
            )
        };
        assert!(fd >= 0, "c_open errno {}", get_saved_errno());
        assert_eq!(
            unsafe { c_write(fd, b"hi".as_ptr() as *mut libc::c_void, 2) },
            2
        );
        let mut fst: libc::stat = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { c_fstat(fd, &mut fst) }, 0);
        assert_eq!(fst.st_size, 2 as OFF_T);
        assert_eq!(unsafe { c_close(fd) }, 0);

        let link = dir.join("l");
        std::os::unix::fs::symlink(&file, &link).unwrap();
        let c_link = std::ffi::CString::new(link.as_os_str().as_bytes()).unwrap();
        let mut lst: libc::stat = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { c_lstat(c_link.as_ptr(), &mut lst) }, 0);
        assert_eq!(lst.st_mode & libc::S_IFMT, libc::S_IFLNK);
        let mut followed: libc::stat = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { c_stat(c_link.as_ptr(), &mut followed) }, 0);
        assert_eq!(followed.st_size, 2 as OFF_T);

        let st = crate::rposix_stat::stat(dir.as_os_str().as_bytes()).expect("stat dir");
        assert_eq!(st.st_mode as libc::mode_t & libc::S_IFMT, libc::S_IFDIR);
        let lst = crate::rposix_stat::lstat(link.as_os_str().as_bytes()).expect("lstat link");
        assert_eq!(lst.st_mode as libc::mode_t & libc::S_IFMT, libc::S_IFLNK);
        let followed_st = crate::rposix_stat::stat(link.as_os_str().as_bytes()).expect("stat link");
        assert_eq!(followed_st.st_size, 2);
        assert_eq!(
            crate::rposix_stat::stat(b"/no/such/pyre-rffi-stat").unwrap_err(),
            libc::ENOENT
        );
        assert_eq!(crate::rposix_stat::stat(b"a\0b").unwrap_err(), libc::EINVAL);

        assert_eq!(unsafe { c_unlink(c_file.as_ptr()) }, 0);
        assert!(unsafe { c_stat(c_file.as_ptr(), &mut followed) } < 0);
        assert_eq!(get_saved_errno(), libc::ENOENT);
        let _ = std::fs::remove_file(&link);
        let _ = std::fs::remove_dir(&dir);
    }

    #[cfg(all(rposix_have_chflags, rposix_have_lchflags))]
    #[test]
    fn c_chflags_zero_on_temp_file() {
        use std::os::unix::ffi::OsStrExt;
        let path = std::env::temp_dir().join(format!("pyre-rffi-chflags-{}", std::process::id()));
        std::fs::write(&path, b"x").unwrap();
        let c_path = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
        assert_eq!(
            unsafe { c_chflags(c_path.as_ptr(), 0) },
            0,
            "c_chflags errno {}",
            get_saved_errno()
        );
        assert_eq!(
            unsafe { c_lchflags(c_path.as_ptr(), 0) },
            0,
            "c_lchflags errno {}",
            get_saved_errno()
        );
        let _ = std::fs::remove_file(&path);
    }

    #[cfg(unix)]
    #[test]
    fn c_getcwd_erange_then_fits() {
        let mut tiny = [0u8; 1];
        let res = unsafe { c_getcwd(tiny.as_mut_ptr().cast(), tiny.len()) };
        assert!(res.is_null());
        assert_eq!(get_saved_errno(), libc::ERANGE);
        let mut buf = vec![0u8; 4096];
        let res = unsafe { c_getcwd(buf.as_mut_ptr().cast(), buf.len()) };
        assert!(!res.is_null());
        let bytes = unsafe { std::ffi::CStr::from_ptr(res) }.to_bytes();
        assert!(!bytes.is_empty());

        let cwd = getcwd().expect("rposix.getcwd").expect("getcwd errno");
        assert!(!cwd.is_empty());

        let mut fds = [0 as libc::c_int; 2];
        assert_eq!(
            unsafe { c_pipe(fds.as_mut_ptr()) },
            0,
            "c_pipe errno {}",
            get_saved_errno()
        );
        let mut winsize: WINSIZE = unsafe { std::mem::zeroed() };
        let failed = unsafe {
            c_ioctl_voidp(
                fds[0],
                TIOCGWINSZ.expect("TIOCGWINSZ") as crate::rffi::UINT,
                &mut winsize as *mut WINSIZE as crate::rffi::VOIDP,
            )
        };
        assert_ne!(failed, 0);
        assert_ne!(get_saved_errno(), 0);
        assert_eq!(unsafe { c_close(fds[0]) }, 0);
        assert_eq!(unsafe { c_close(fds[1]) }, 0);
    }

    #[cfg(unix)]
    #[test]
    fn c_strerror_and_ids_match_libc() {
        let msg = unsafe { c_strerror(libc::ENOENT) };
        assert!(!msg.is_null());
        assert!(
            !unsafe { std::ffi::CStr::from_ptr(msg) }
                .to_bytes()
                .is_empty()
        );
        assert_eq!(unsafe { c_getuid() }, unsafe { libc::getuid() });
        assert_eq!(unsafe { c_geteuid() }, unsafe { libc::geteuid() });
        assert_eq!(unsafe { c_getgid() }, unsafe { libc::getgid() });
        assert_eq!(unsafe { c_getegid() }, unsafe { libc::getegid() });
        assert_eq!(getuid(), unsafe { c_getuid() } as u64);
        assert_eq!(geteuid(), unsafe { c_geteuid() } as u64);
        assert_eq!(getgid(), unsafe { c_getgid() } as u64);
        assert_eq!(getegid(), unsafe { c_getegid() } as u64);
    }

    #[cfg(unix)]
    #[test]
    fn posix_wrappers_match_c_externals() {
        use std::os::unix::ffi::OsStrExt;
        let dir = std::env::temp_dir().join(format!("pyre-rffi-wrap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        mkdir(dir.as_os_str().as_bytes(), 0o700).unwrap();
        assert!(access(dir.as_os_str().as_bytes(), libc::F_OK));
        let st = crate::rposix_stat::stat(dir.as_os_str().as_bytes()).unwrap();
        assert_eq!(st.st_mode as libc::mode_t & libc::S_IFMT, libc::S_IFDIR);
        let path = dir.join("f");
        let fd = open(
            path.as_os_str().as_bytes(),
            libc::O_CREAT | libc::O_RDWR | libc::O_TRUNC,
            0o600,
        )
        .unwrap();
        assert!(fd >= 0);
        assert!(!isatty(fd));
        assert_eq!(read(fd, -1), Ok(Err(libc::EINVAL)));
        let data = crate::lltypesystem::rstr::alloc_immortal_str(b"xy");
        assert_eq!(write(fd, data).unwrap().unwrap(), 2);
        unsafe { crate::lltypesystem::rstr::free_immortal_str(data, 2) };
        assert_eq!(lseek(fd, 0, 0).unwrap(), 0);
        let got = read(fd, 2).unwrap().unwrap();
        unsafe {
            assert_eq!(
                crate::lltypesystem::rstr::str_as_bytes(
                    got.0 as *const crate::lltypesystem::rstr::STR
                ),
                b"xy"
            );
            crate::lltypesystem::rstr::free_immortal_str(got, 2);
        }
        assert_eq!(lseek(fd, 0, SEEK_END.unwrap()).unwrap(), 2);
        let fst = crate::rposix_stat::fstat(fd).unwrap();
        assert_eq!(fst.st_size, 2);
        close(fd).unwrap();
        assert!(close(-1).is_err());
        assert!(access(path.as_os_str().as_bytes(), libc::R_OK));
        let names = listdir(dir.as_os_str().as_bytes()).unwrap().unwrap();
        assert!(names.iter().any(|n| n == b"f"));
        assert!(!getcwd().unwrap().unwrap().is_empty());
        unlink(path.as_os_str().as_bytes()).unwrap();
        assert!(!access(path.as_os_str().as_bytes(), libc::F_OK));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn c_opendir_readdir_closedir_lists_the_file() {
        use std::os::unix::ffi::OsStrExt;
        let dir = std::env::temp_dir().join(format!("pyre-rffi-dir-{}", std::process::id()));
        let c_dir = std::ffi::CString::new(dir.as_os_str().as_bytes()).unwrap();
        assert_eq!(unsafe { c_mkdir(c_dir.as_ptr(), 0o700) }, 0);
        let file = dir.join("f");
        let c_file = std::ffi::CString::new(file.as_os_str().as_bytes()).unwrap();
        let fd = unsafe {
            c_open(
                c_file.as_ptr(),
                libc::O_CREAT | libc::O_RDWR | libc::O_TRUNC,
                0o600,
            )
        };
        assert!(fd >= 0, "c_open errno {}", get_saved_errno());
        assert_eq!(unsafe { c_close(fd) }, 0);

        let dirp = unsafe { c_opendir(c_dir.as_ptr()) };
        assert!(!dirp.is_null(), "c_opendir errno {}", get_saved_errno());
        let mut saw = false;
        loop {
            let ent = unsafe { c_readdir(dirp) };
            if ent.is_null() {
                assert_eq!(get_saved_errno(), 0);
                break;
            }
            let name = unsafe {
                std::ffi::CStr::from_ptr((*ent).c_d_name.as_ptr() as *const libc::c_char)
            }
            .to_bytes();
            if name == b"f" {
                saw = true;
            }
        }
        assert!(saw);
        assert_eq!(unsafe { c_closedir(dirp) }, 0);

        let missing = unsafe { c_opendir(c"/no/such/pyre-rffi-opendir".as_ptr()) };
        assert!(missing.is_null());
        assert_eq!(get_saved_errno(), libc::ENOENT);

        let names = listdir(dir.as_os_str().as_bytes())
            .expect("listdir MemoryError")
            .expect("listdir");
        assert!(names.iter().any(|n| n == b"f"), "listdir {names:?}");
        assert!(!names.iter().any(|n| n == b"." || n == b".."));
        assert_eq!(
            listdir(b"/no/such/pyre-rffi-listdir")
                .expect("listdir missing MemoryError")
                .unwrap_err(),
            libc::ENOENT
        );

        let _ = std::fs::remove_file(&file);
        let _ = std::fs::remove_dir(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn c_pread_pwrite_fsync_truncate_lockf_readlink_rmdir_chdir() {
        use std::os::unix::ffi::OsStrExt;
        let dir = std::env::temp_dir().join(format!("pyre-rffi-io-{}", std::process::id()));
        let c_dir = std::ffi::CString::new(dir.as_os_str().as_bytes()).unwrap();
        assert_eq!(
            unsafe { c_mkdir(c_dir.as_ptr(), 0o700) },
            0,
            "c_mkdir errno {}",
            get_saved_errno()
        );

        let file = dir.join("f");
        let c_file = std::ffi::CString::new(file.as_os_str().as_bytes()).unwrap();
        let fd = unsafe {
            c_open(
                c_file.as_ptr(),
                libc::O_CREAT | libc::O_RDWR | libc::O_TRUNC,
                0o600,
            )
        };
        assert!(fd >= 0, "c_open errno {}", get_saved_errno());
        assert_eq!(
            unsafe { c_pwrite(fd, b"abcd".as_ptr() as *mut libc::c_void, 4, 0) },
            4,
            "c_pwrite errno {}",
            get_saved_errno()
        );
        assert_eq!(
            unsafe { c_fsync(fd) },
            0,
            "c_fsync errno {}",
            get_saved_errno()
        );
        assert_eq!(
            unsafe { c_fdatasync(fd) },
            0,
            "c_fdatasync errno {}",
            get_saved_errno()
        );
        let mut buf = [0u8; 2];
        assert_eq!(
            unsafe { c_pread(fd, buf.as_mut_ptr().cast(), buf.len(), 1) },
            2,
            "c_pread errno {}",
            get_saved_errno()
        );
        assert_eq!(&buf, b"bc");
        assert_eq!(
            unsafe { c_ftruncate(fd, 1) },
            0,
            "c_ftruncate errno {}",
            get_saved_errno()
        );
        let mut one = [0u8; 2];
        assert_eq!(
            unsafe { c_pread(fd, one.as_mut_ptr().cast(), one.len(), 0) },
            1
        );
        assert_eq!(one[0], b'a');
        assert_eq!(
            unsafe { c_lockf(fd, F_TLOCK.unwrap(), 0) },
            0,
            "c_lockf errno {}",
            get_saved_errno()
        );
        assert_eq!(unsafe { c_lockf(fd, F_ULOCK.unwrap(), 0) }, 0);
        assert_eq!(unsafe { c_close(fd) }, 0);

        let link = dir.join("l");
        std::os::unix::fs::symlink("f", &link).unwrap();
        let c_link = std::ffi::CString::new(link.as_os_str().as_bytes()).unwrap();
        let mut name = [0u8; 8];
        let n = unsafe { c_readlink(c_link.as_ptr(), name.as_mut_ptr().cast(), name.len()) };
        assert_eq!(n, 1, "c_readlink errno {}", get_saved_errno());
        assert_eq!(&name[..n as usize], b"f");
        assert!(unsafe { c_readlink(c_file.as_ptr(), name.as_mut_ptr().cast(), name.len()) } < 0);
        assert_eq!(get_saved_errno(), libc::EINVAL);

        assert!(unsafe { c_chdir(c"/no/such/pyre-rffi-chdir".as_ptr()) } < 0);
        assert_eq!(get_saved_errno(), libc::ENOENT);

        let orig = std::env::current_dir().unwrap();
        let c_orig = std::ffi::CString::new(orig.as_os_str().as_bytes()).unwrap();
        struct Back(std::ffi::CString);
        impl Drop for Back {
            fn drop(&mut self) {
                unsafe { c_chdir(self.0.as_ptr()) };
            }
        }
        let _back = Back(c_orig);
        assert_eq!(
            unsafe { c_chdir(c_dir.as_ptr()) },
            0,
            "c_chdir errno {}",
            get_saved_errno()
        );
        let here = unsafe { c_open(c".".as_ptr(), libc::O_RDONLY, 0) };
        assert!(here >= 0, "c_open . errno {}", get_saved_errno());
        let parent = unsafe { c_open(c"..".as_ptr(), libc::O_RDONLY, 0) };
        assert!(parent >= 0, "c_open .. errno {}", get_saved_errno());
        assert_eq!(
            unsafe { c_fchdir(parent) },
            0,
            "c_fchdir errno {}",
            get_saved_errno()
        );
        assert_eq!(unsafe { c_fchdir(here) }, 0);
        assert_eq!(unsafe { c_close(here) }, 0);
        assert_eq!(unsafe { c_close(parent) }, 0);
        assert_eq!(unsafe { c_chdir(_back.0.as_ptr()) }, 0);

        let _ = std::fs::remove_file(&link);
        let _ = std::fs::remove_file(&file);
        assert_eq!(
            unsafe { c_rmdir(c_dir.as_ptr()) },
            0,
            "c_rmdir errno {}",
            get_saved_errno()
        );
        assert!(unsafe { c_rmdir(c_dir.as_ptr()) } < 0);
        assert_eq!(get_saved_errno(), libc::ENOENT);
    }

    #[cfg(unix)]
    #[test]
    fn c_process_ids_kill_and_credentials() {
        let pid = unsafe { c_getpid() };
        assert_eq!(pid, unsafe { libc::getpid() });
        assert_eq!(unsafe { c_getppid() }, unsafe { libc::getppid() });
        assert_eq!(getpgrp().unwrap() as libc::pid_t, unsafe {
            libc::getpgrp()
        });
        assert_eq!(unsafe { c_getpgid(0) }, unsafe { libc::getpgid(0) });
        assert_eq!(unsafe { c_getsid(0) }, unsafe { libc::getsid(0) });
        // A negative group id is `EINVAL` on Linux and macOS. A negative
        // pid is `ESRCH` on macOS, so the probe uses this process's pid.
        assert!(unsafe { c_setpgid(pid, -1) } < 0);
        assert_eq!(get_saved_errno(), libc::EINVAL);
        assert_eq!(
            unsafe { c_kill(pid, 0) },
            0,
            "c_kill errno {}",
            get_saved_errno()
        );
        assert_eq!(
            unsafe { c_killpg(getpgrp().unwrap(), 0) },
            0,
            "c_killpg errno {}",
            get_saved_errno()
        );
        assert!(unsafe { c_kill(pid, -1) } < 0);
        assert_eq!(get_saved_errno(), libc::EINVAL);
        // `rposix.py getgroups` propagates a failing size query. Compare
        // with the same libc entry point: Darwin's unlimited variant can
        // fail even when its legacy `getgroups` symbol succeeds.
        unsafe extern "C" {
            #[cfg_attr(target_vendor = "apple", link_name = "getgroups$DARWIN_EXTSN")]
            fn getgroups(size: libc::c_int, groups: *mut GID_T) -> libc::c_int;
        }
        // `c_kill(pid, -1)` already saved EINVAL, which is this host's
        // getgroups error. Clear native errno so the oracle captures
        // getgroups's own result.
        unsafe { _set_errno(0) };
        let expected = unsafe { getgroups(0, std::ptr::null_mut()) };
        let expected_errno = unsafe { _get_errno() };
        // Clear both slots so a wrapper that skips `RFFI_SAVE_ERRNO`
        // cannot pass on leftover 22.
        set_saved_errno(0);
        unsafe { _set_errno(0) };
        let n = unsafe { c_getgroups(0, std::ptr::null_mut()) };
        assert_eq!(n, expected);
        if n < 0 {
            assert_eq!(get_saved_errno(), expected_errno);
        }
        assert!(unsafe { c_setgroups(usize::MAX, std::ptr::null()) } < 0);
        let saved = get_saved_errno();
        assert!(
            saved == libc::EINVAL || saved == libc::EPERM,
            "c_setgroups errno {saved}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn c_nice_ctermid_and_tc_pgrp() {
        // `nice(0)` reports the current niceness and leaves it unchanged.
        // -1 with a cleared errno is that value, not a failure.
        let before = unsafe { libc::nice(0) };
        let got = unsafe { c_nice(0) };
        if got == -1 {
            assert_eq!(get_saved_errno(), 0, "c_nice errno");
        }
        assert_eq!(got, before);
        let name = unsafe { c_ctermid(std::ptr::null_mut()) };
        assert!(!name.is_null(), "c_ctermid returned null");
        let bytes = unsafe { std::ffi::CStr::from_ptr(name) }.to_bytes();
        assert!(!bytes.is_empty(), "c_ctermid empty");
        assert!(unsafe { c_tcgetpgrp(-1) } < 0);
        assert_eq!(get_saved_errno(), libc::EBADF);
        assert!(unsafe { c_tcsetpgrp(-1, 0) } < 0);
        assert_eq!(get_saved_errno(), libc::EBADF);
    }

    #[cfg(unix)]
    #[test]
    fn c_chmod_fchmod_mkfifo_mknod_and_umask() {
        use std::os::unix::ffi::OsStrExt;
        let dir = std::env::temp_dir().join(format!("pyre-rffi-mode-{}", std::process::id()));
        let c_dir = std::ffi::CString::new(dir.as_os_str().as_bytes()).unwrap();
        assert_eq!(
            unsafe { c_mkdir(c_dir.as_ptr(), 0o700) },
            0,
            "c_mkdir errno {}",
            get_saved_errno()
        );
        let file = dir.join("f");
        let c_file = std::ffi::CString::new(file.as_os_str().as_bytes()).unwrap();
        let fd = unsafe {
            c_open(
                c_file.as_ptr(),
                libc::O_CREAT | libc::O_RDWR | libc::O_TRUNC,
                0o600,
            )
        };
        assert!(fd >= 0, "c_open errno {}", get_saved_errno());
        assert_eq!(
            unsafe { c_chmod(c_file.as_ptr(), 0o640) },
            0,
            "c_chmod errno {}",
            get_saved_errno()
        );
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { c_stat(c_file.as_ptr(), &mut st) }, 0);
        assert_eq!(st.st_mode & 0o777, 0o640);
        assert_eq!(
            unsafe { c_fchmod(fd, 0o600) },
            0,
            "c_fchmod errno {}",
            get_saved_errno()
        );
        assert_eq!(unsafe { c_stat(c_file.as_ptr(), &mut st) }, 0);
        assert_eq!(st.st_mode & 0o777, 0o600);
        assert_eq!(unsafe { c_close(fd) }, 0);
        assert!(unsafe { c_chmod(c"/no/such/pyre-rffi-chmod".as_ptr(), 0o600) } < 0);
        assert_eq!(get_saved_errno(), libc::ENOENT);
        assert!(unsafe { c_fchmod(-1, 0o600) } < 0);
        assert_eq!(get_saved_errno(), libc::EBADF);

        let fifo = dir.join("p");
        let c_fifo = std::ffi::CString::new(fifo.as_os_str().as_bytes()).unwrap();
        assert_eq!(
            unsafe { c_mkfifo(c_fifo.as_ptr(), 0o600) },
            0,
            "c_mkfifo errno {}",
            get_saved_errno()
        );
        assert_eq!(unsafe { c_stat(c_fifo.as_ptr(), &mut st) }, 0);
        assert_eq!(st.st_mode & libc::S_IFMT, libc::S_IFIFO);
        assert_eq!(unsafe { c_unlink(c_fifo.as_ptr()) }, 0);

        let node = dir.join("n");
        let c_node = std::ffi::CString::new(node.as_os_str().as_bytes()).unwrap();
        assert_eq!(
            unsafe { c_mknod(c_node.as_ptr(), libc::S_IFIFO | 0o600, 0) },
            0,
            "c_mknod errno {}",
            get_saved_errno()
        );
        assert_eq!(unsafe { c_stat(c_node.as_ptr(), &mut st) }, 0);
        assert_eq!(st.st_mode & libc::S_IFMT, libc::S_IFIFO);
        assert_eq!(unsafe { c_unlink(c_node.as_ptr()) }, 0);
        assert!(
            unsafe {
                c_mknod(
                    c"/no/such/pyre-rffi-mknod".as_ptr(),
                    libc::S_IFIFO | 0o600,
                    0,
                )
            } < 0
        );
        assert_eq!(get_saved_errno(), libc::ENOENT);

        let prev = unsafe { libc::umask(0) };
        let _ = unsafe { libc::umask(prev) };
        let seen = unsafe { c_umask(0o027) };
        let restored = unsafe { c_umask(prev) };
        assert_eq!(seen, prev);
        assert_eq!(restored, 0o027);

        let _ = std::fs::remove_file(&file);
        assert_eq!(unsafe { c_rmdir(c_dir.as_ptr()) }, 0);
    }

    #[cfg(unix)]
    #[test]
    fn c_link_and_symlink() {
        use std::os::unix::ffi::OsStrExt;
        let dir = std::env::temp_dir().join(format!("pyre-rffi-link-{}", std::process::id()));
        let c_dir = std::ffi::CString::new(dir.as_os_str().as_bytes()).unwrap();
        assert_eq!(
            unsafe { c_mkdir(c_dir.as_ptr(), 0o700) },
            0,
            "c_mkdir errno {}",
            get_saved_errno()
        );
        let file = dir.join("f");
        let c_file = std::ffi::CString::new(file.as_os_str().as_bytes()).unwrap();
        let fd = unsafe {
            c_open(
                c_file.as_ptr(),
                libc::O_CREAT | libc::O_RDWR | libc::O_TRUNC,
                0o600,
            )
        };
        assert!(fd >= 0, "c_open errno {}", get_saved_errno());
        assert_eq!(unsafe { c_close(fd) }, 0);

        let hard = dir.join("h");
        let c_hard = std::ffi::CString::new(hard.as_os_str().as_bytes()).unwrap();
        assert_eq!(
            unsafe { c_link(c_file.as_ptr(), c_hard.as_ptr()) },
            0,
            "c_link errno {}",
            get_saved_errno()
        );
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { c_stat(c_hard.as_ptr(), &mut st) }, 0);
        assert!(st.st_nlink >= 2);

        let soft = dir.join("s");
        let c_soft = std::ffi::CString::new(soft.as_os_str().as_bytes()).unwrap();
        assert_eq!(
            unsafe { c_symlink(c"f".as_ptr(), c_soft.as_ptr()) },
            0,
            "c_symlink errno {}",
            get_saved_errno()
        );
        let mut name = [0u8; 8];
        let n = unsafe { c_readlink(c_soft.as_ptr(), name.as_mut_ptr().cast(), name.len()) };
        assert_eq!(n, 1, "c_readlink errno {}", get_saved_errno());
        assert_eq!(&name[..n as usize], b"f");

        assert!(unsafe { c_link(c_file.as_ptr(), c"/no/such/pyre-rffi-link".as_ptr()) } < 0);
        assert_eq!(get_saved_errno(), libc::ENOENT);
        assert!(unsafe { c_symlink(c"f".as_ptr(), c"/no/such/pyre-rffi-symlink".as_ptr()) } < 0);
        assert_eq!(get_saved_errno(), libc::ENOENT);

        assert_eq!(unsafe { c_unlink(c_soft.as_ptr()) }, 0);
        assert_eq!(unsafe { c_unlink(c_hard.as_ptr()) }, 0);
        assert_eq!(unsafe { c_unlink(c_file.as_ptr()) }, 0);
        assert_eq!(unsafe { c_rmdir(c_dir.as_ptr()) }, 0);
    }

    #[cfg(unix)]
    #[test]
    fn c_chown_lchown_and_fchown() {
        use std::os::unix::ffi::OsStrExt;
        let dir = std::env::temp_dir().join(format!("pyre-rffi-chown-{}", std::process::id()));
        let c_dir = std::ffi::CString::new(dir.as_os_str().as_bytes()).unwrap();
        assert_eq!(
            unsafe { c_mkdir(c_dir.as_ptr(), 0o700) },
            0,
            "c_mkdir errno {}",
            get_saved_errno()
        );
        let file = dir.join("f");
        let c_file = std::ffi::CString::new(file.as_os_str().as_bytes()).unwrap();
        let fd = unsafe {
            c_open(
                c_file.as_ptr(),
                libc::O_CREAT | libc::O_RDWR | libc::O_TRUNC,
                0o600,
            )
        };
        assert!(fd >= 0, "c_open errno {}", get_saved_errno());
        let uid = unsafe { libc::getuid() } as libc::c_int;
        let gid = unsafe { libc::getgid() } as libc::c_int;
        assert_eq!(
            unsafe { c_chown(c_file.as_ptr(), uid, gid) },
            0,
            "c_chown errno {}",
            get_saved_errno()
        );
        assert_eq!(
            unsafe { c_fchown(fd, -1, -1) },
            0,
            "c_fchown errno {}",
            get_saved_errno()
        );
        assert_eq!(unsafe { c_close(fd) }, 0);
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { c_stat(c_file.as_ptr(), &mut st) }, 0);
        assert_eq!(st.st_uid, uid as UID_T);
        assert_eq!(st.st_gid, gid as GID_T);

        let soft = dir.join("s");
        let c_soft = std::ffi::CString::new(soft.as_os_str().as_bytes()).unwrap();
        assert_eq!(unsafe { c_symlink(c"f".as_ptr(), c_soft.as_ptr()) }, 0);
        assert_eq!(
            unsafe { c_lchown(c_soft.as_ptr(), -1, -1) },
            0,
            "c_lchown errno {}",
            get_saved_errno()
        );
        assert_eq!(unsafe { c_lstat(c_soft.as_ptr(), &mut st) }, 0);
        assert_eq!(st.st_mode & libc::S_IFMT, libc::S_IFLNK);

        assert!(unsafe { c_chown(c"/no/such/pyre-rffi-chown".as_ptr(), -1, -1) } < 0);
        assert_eq!(get_saved_errno(), libc::ENOENT);
        assert!(unsafe { c_lchown(c"/no/such/pyre-rffi-lchown".as_ptr(), -1, -1) } < 0);
        assert_eq!(get_saved_errno(), libc::ENOENT);
        assert!(unsafe { c_fchown(-1, -1, -1) } < 0);
        assert_eq!(get_saved_errno(), libc::EBADF);

        assert_eq!(unsafe { c_unlink(c_soft.as_ptr()) }, 0);
        assert_eq!(unsafe { c_unlink(c_file.as_ptr()) }, 0);
        assert_eq!(unsafe { c_rmdir(c_dir.as_ptr()) }, 0);
    }

    #[cfg(unix)]
    #[test]
    fn c_futimens_utimensat_and_pipe() {
        use std::os::unix::ffi::OsStrExt;
        let at_fdcwd = AT_FDCWD.expect("missing AT_FDCWD");
        let dir = std::env::temp_dir().join(format!("pyre-rffi-utime-{}", std::process::id()));
        let c_dir = std::ffi::CString::new(dir.as_os_str().as_bytes()).unwrap();
        assert_eq!(
            unsafe { c_mkdir(c_dir.as_ptr(), 0o700) },
            0,
            "c_mkdir errno {}",
            get_saved_errno()
        );
        let file = dir.join("f");
        let c_file = std::ffi::CString::new(file.as_os_str().as_bytes()).unwrap();
        let fd = unsafe {
            c_open(
                c_file.as_ptr(),
                libc::O_CREAT | libc::O_RDWR | libc::O_TRUNC,
                0o600,
            )
        };
        assert!(fd >= 0, "c_open errno {}", get_saved_errno());
        let mut stamp = unsafe { std::mem::zeroed::<TIMESPEC>() };
        stamp.c_tv_sec = 1_700_000_000 as _;
        stamp.c_tv_nsec = 0 as _;
        let times = [stamp, stamp];
        assert_eq!(
            unsafe { c_futimens(fd, times.as_ptr()) },
            0,
            "c_futimens errno {}",
            get_saved_errno()
        );
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { c_fstat(fd, &mut st) }, 0);
        assert_eq!(st.st_mtime, 1_700_000_000);
        assert_eq!(unsafe { c_close(fd) }, 0);
        assert!(unsafe { c_futimens(-1, times.as_ptr()) } < 0);
        assert_eq!(get_saved_errno(), libc::EBADF);

        let mut later = unsafe { std::mem::zeroed::<TIMESPEC>() };
        later.c_tv_sec = 1_700_000_111 as _;
        later.c_tv_nsec = 0 as _;
        let later_times = [later, later];
        assert_eq!(
            unsafe { c_utimensat(at_fdcwd, c_file.as_ptr(), later_times.as_ptr(), 0,) },
            0,
            "c_utimensat errno {}",
            get_saved_errno()
        );
        assert_eq!(unsafe { c_stat(c_file.as_ptr(), &mut st) }, 0);
        assert_eq!(st.st_mtime, 1_700_000_111);
        assert!(
            unsafe {
                c_utimensat(
                    at_fdcwd,
                    c"/no/such/pyre-rffi-utime".as_ptr(),
                    later_times.as_ptr(),
                    0,
                )
            } < 0
        );
        assert_eq!(get_saved_errno(), libc::ENOENT);

        let mut utim = unsafe { std::mem::zeroed::<UTIMBUF>() };
        utim.c_actime = 1_700_000_222 as _;
        utim.c_modtime = 1_700_000_222 as _;
        assert_eq!(
            unsafe { c_utime(c_file.as_ptr(), &utim) },
            0,
            "c_utime errno {}",
            get_saved_errno()
        );
        assert_eq!(unsafe { c_stat(c_file.as_ptr(), &mut st) }, 0);
        assert_eq!(st.st_mtime, 1_700_000_222);
        #[cfg(rposix_have_utimes)]
        {
            let mut tv = unsafe { std::mem::zeroed::<TIMEVAL>() };
            tv.c_tv_sec = 1_700_000_333 as _;
            tv.c_tv_usec = 0 as _;
            let tvs = [tv, tv];
            assert_eq!(
                unsafe { c_utimes(c_file.as_ptr(), tvs.as_ptr()) },
                0,
                "c_utimes errno {}",
                get_saved_errno()
            );
            assert_eq!(unsafe { c_stat(c_file.as_ptr(), &mut st) }, 0);
            assert_eq!(st.st_mtime, 1_700_000_333);
            let fd = unsafe { c_open(c_file.as_ptr(), libc::O_RDWR, 0) };
            assert!(fd >= 0, "c_open errno {}", get_saved_errno());
            let mut later_tv = unsafe { std::mem::zeroed::<TIMEVAL>() };
            later_tv.c_tv_sec = 1_700_000_444 as _;
            later_tv.c_tv_usec = 0 as _;
            let later_tvs = [later_tv, later_tv];
            assert_eq!(
                unsafe { c_futimes(fd, later_tvs.as_ptr()) },
                0,
                "c_futimes errno {}",
                get_saved_errno()
            );
            assert_eq!(unsafe { c_close(fd) }, 0);
            assert_eq!(unsafe { c_stat(c_file.as_ptr(), &mut st) }, 0);
            assert_eq!(st.st_mtime, 1_700_000_444);
            let soft = dir.join("s");
            let c_soft = std::ffi::CString::new(soft.as_os_str().as_bytes()).unwrap();
            assert_eq!(unsafe { c_symlink(c_file.as_ptr(), c_soft.as_ptr()) }, 0);
            let mut link_tv = unsafe { std::mem::zeroed::<TIMEVAL>() };
            link_tv.c_tv_sec = 1_700_000_555 as _;
            link_tv.c_tv_usec = 0 as _;
            let link_tvs = [link_tv, link_tv];
            assert_eq!(
                unsafe { c_lutimes(c_soft.as_ptr(), link_tvs.as_ptr()) },
                0,
                "c_lutimes errno {}",
                get_saved_errno()
            );
            assert_eq!(unsafe { c_unlink(c_soft.as_ptr()) }, 0);
        }

        let mut fds = [0; 2];
        assert_eq!(
            unsafe { c_pipe(fds.as_mut_ptr()) },
            0,
            "c_pipe errno {}",
            get_saved_errno()
        );
        assert_eq!(
            unsafe { c_write(fds[1], b"z".as_ptr() as *mut libc::c_void, 1) },
            1,
            "c_write errno {}",
            get_saved_errno()
        );
        let mut buf = [0u8; 1];
        assert_eq!(
            unsafe { c_read(fds[0], buf.as_mut_ptr().cast(), 1) },
            1,
            "c_read errno {}",
            get_saved_errno()
        );
        assert_eq!(buf, *b"z");
        assert_eq!(unsafe { c_close(fds[0]) }, 0);
        assert_eq!(unsafe { c_close(fds[1]) }, 0);

        assert_eq!(unsafe { c_unlink(c_file.as_ptr()) }, 0);
        assert_eq!(unsafe { c_rmdir(c_dir.as_ptr()) }, 0);
    }

    #[cfg(unix)]
    #[test]
    fn c_at_process_and_conf_round_trip() {
        use std::os::unix::ffi::OsStrExt;
        let at_fdcwd = AT_FDCWD.expect("missing AT_FDCWD");
        let dir = std::env::temp_dir().join(format!("pyre-rffi-at-{}", std::process::id()));
        let c_dir = std::ffi::CString::new(dir.as_os_str().as_bytes()).unwrap();
        let _ = unsafe { c_rmdir(c_dir.as_ptr()) };
        assert_eq!(
            unsafe { c_mkdir(c_dir.as_ptr(), 0o700) },
            0,
            "c_mkdir errno {}",
            get_saved_errno()
        );

        let file = dir.join("t");
        let c_file = std::ffi::CString::new(file.as_os_str().as_bytes()).unwrap();
        let fd = unsafe {
            c_openat(
                at_fdcwd,
                c_file.as_ptr(),
                libc::O_CREAT | libc::O_RDWR | libc::O_TRUNC,
                0o600,
            )
        };
        assert!(fd >= 0, "c_openat errno {}", get_saved_errno());
        assert_eq!(unsafe { c_close(fd) }, 0);
        assert!(
            unsafe {
                c_openat(
                    at_fdcwd,
                    c"/no/such/pyre-rffi-openat".as_ptr(),
                    libc::O_RDONLY,
                    0,
                )
            } < 0
        );
        assert_eq!(get_saved_errno(), libc::ENOENT);

        assert_eq!(
            unsafe { c_fchmodat(at_fdcwd, c_file.as_ptr(), 0o600, 0,) },
            0,
            "c_fchmodat errno {}",
            get_saved_errno()
        );
        assert_eq!(
            unsafe { c_fchownat(at_fdcwd, c_file.as_ptr(), -1, -1, 0,) },
            0,
            "c_fchownat errno {}",
            get_saved_errno()
        );
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        assert_eq!(
            unsafe { c_fstatat(at_fdcwd, c_file.as_ptr(), &mut st, 0,) },
            0,
            "c_fstatat errno {}",
            get_saved_errno()
        );
        assert_eq!(unsafe { c_access(c_file.as_ptr(), libc::R_OK) }, 0);
        assert_eq!(
            unsafe { c_faccessat(at_fdcwd, c_file.as_ptr(), libc::R_OK, 0,) },
            0
        );
        assert!(unsafe { c_access(c"/no/such/pyre-rffi-access".as_ptr(), libc::R_OK) } != 0);

        let link = dir.join("l");
        let c_link = std::ffi::CString::new(link.as_os_str().as_bytes()).unwrap();
        assert_eq!(
            unsafe { c_linkat(at_fdcwd, c_file.as_ptr(), at_fdcwd, c_link.as_ptr(), 0,) },
            0,
            "c_linkat errno {}",
            get_saved_errno()
        );
        let soft = dir.join("s");
        let c_soft = std::ffi::CString::new(soft.as_os_str().as_bytes()).unwrap();
        assert_eq!(
            unsafe { c_symlinkat(c"t".as_ptr(), at_fdcwd, c_soft.as_ptr(),) },
            0,
            "c_symlinkat errno {}",
            get_saved_errno()
        );
        let mut target = [0u8; 16];
        let n = unsafe {
            c_readlinkat(
                at_fdcwd,
                c_soft.as_ptr(),
                target.as_mut_ptr().cast(),
                target.len(),
            )
        };
        assert!(n > 0, "c_readlinkat errno {}", get_saved_errno());
        assert_eq!(&target[..n as usize], b"t");
        assert_eq!(unsafe { c_unlink(c_soft.as_ptr()) }, 0);
        let renamed = dir.join("r");
        let c_renamed = std::ffi::CString::new(renamed.as_os_str().as_bytes()).unwrap();
        assert_eq!(
            unsafe { c_rename(c_link.as_ptr(), c_renamed.as_ptr()) },
            0,
            "c_rename errno {}",
            get_saved_errno()
        );
        assert_eq!(
            unsafe { c_renameat(at_fdcwd, c_renamed.as_ptr(), at_fdcwd, c_link.as_ptr(),) },
            0,
            "c_renameat errno {}",
            get_saved_errno()
        );
        assert!(unsafe { c_rename(c"/no/such/pyre-rffi-rename".as_ptr(), c_link.as_ptr()) } < 0);
        assert_eq!(get_saved_errno(), libc::ENOENT);
        rename(c_link.as_bytes(), renamed.as_os_str().as_bytes()).expect("rename");
        replace(renamed.as_os_str().as_bytes(), c_link.as_bytes()).expect("replace");
        assert_eq!(
            rename(b"/no/such/pyre-rffi-rename", c_link.as_bytes()).unwrap_err(),
            libc::ENOENT
        );

        let fifo = dir.join("p");
        let c_fifo = std::ffi::CString::new(fifo.as_os_str().as_bytes()).unwrap();
        let made = unsafe { c_mkfifoat(at_fdcwd, c_fifo.as_ptr(), 0o600) };
        if made < 0 {
            let err = get_saved_errno();
            assert!(
                err == libc::EPERM
                    || err == libc::EOPNOTSUPP
                    || err == libc::ENOTSUP
                    || err == libc::EINVAL
                    || err == libc::ENODEV
                    || err == libc::EROFS,
                "c_mkfifoat errno {err}"
            );
        } else {
            assert_eq!(unsafe { c_unlinkat(at_fdcwd, c_fifo.as_ptr(), 0) }, 0);
        }

        let sub = dir.join("sub");
        let c_sub = std::ffi::CString::new(sub.as_os_str().as_bytes()).unwrap();
        assert_eq!(
            unsafe { c_mkdirat(at_fdcwd, c_sub.as_ptr(), 0o700) },
            0,
            "c_mkdirat errno {}",
            get_saved_errno()
        );

        let dirp = unsafe { c_opendir(c_dir.as_ptr()) };
        assert!(!dirp.is_null(), "c_opendir errno {}", get_saved_errno());
        let entry = unsafe { c_readdir(dirp) };
        assert!(!entry.is_null(), "c_readdir errno {}", get_saved_errno());
        unsafe { c_rewinddir(dirp) };
        assert!(unsafe { c_dirfd(dirp) } >= 0);
        assert_eq!(unsafe { c_closedir(dirp) }, 0);

        let dfd = unsafe { c_open(c_dir.as_ptr(), libc::O_RDONLY, 0) };
        assert!(dfd >= 0, "c_open dir errno {}", get_saved_errno());
        let fd_dir = unsafe { c_fdopendir(dfd) };
        if fd_dir.is_null() {
            let err = get_saved_errno();
            let _ = unsafe { c_close(dfd) };
            panic!("c_fdopendir errno {err}");
        }
        assert!(!unsafe { c_readdir(fd_dir) }.is_null());
        assert_eq!(unsafe { c_closedir(fd_dir) }, 0);

        let name_max = unsafe { c_pathconf(c_dir.as_ptr(), libc::_PC_NAME_MAX) };
        assert!(
            name_max > 0 || (name_max == -1 && get_saved_errno() == 0),
            "c_pathconf {name_max} errno {}",
            get_saved_errno()
        );
        let dfd = unsafe { c_open(c_dir.as_ptr(), libc::O_RDONLY, 0) };
        assert!(dfd >= 0, "c_open dir errno {}", get_saved_errno());
        let name_max_fd = unsafe { c_fpathconf(dfd, libc::_PC_NAME_MAX) };
        let name_max_err = get_saved_errno();
        assert_eq!(unsafe { c_close(dfd) }, 0);
        assert!(
            name_max_fd > 0 || (name_max_fd == -1 && name_max_err == 0),
            "c_fpathconf {name_max_fd} errno {name_max_err}"
        );

        assert_eq!(unsafe { c_unlinkat(at_fdcwd, c_link.as_ptr(), 0) }, 0);
        assert_eq!(unsafe { c_unlinkat(at_fdcwd, c_file.as_ptr(), 0) }, 0);
        assert_eq!(
            unsafe {
                c_unlinkat(
                    at_fdcwd,
                    c_sub.as_ptr(),
                    AT_REMOVEDIR.expect("missing AT_REMOVEDIR"),
                )
            },
            0
        );

        let prog = c"/no/such/pyre-rffi-exec";
        let argv = [prog.as_ptr(), std::ptr::null()];
        assert!(unsafe { c_execv(prog.as_ptr(), argv.as_ptr()) } < 0);
        assert_eq!(get_saved_errno(), libc::ENOENT);
        let envp = [std::ptr::null()];
        assert!(unsafe { c_execve(prog.as_ptr(), argv.as_ptr(), envp.as_ptr()) } < 0);
        assert_eq!(get_saved_errno(), libc::ENOENT);

        let ticks = unsafe { c_sysconf(libc::_SC_CLK_TCK) };
        assert!(ticks > 0, "c_sysconf errno {}", get_saved_errno());
        #[cfg(not(target_os = "android"))]
        {
            let len = unsafe { c_confstr(libc::_CS_PATH, std::ptr::null_mut(), 0) };
            assert!(len > 1, "c_confstr errno {}", get_saved_errno());
        }

        let dev = unsafe { c_makedev(1, 2) };
        assert_eq!(unsafe { c_major(dev) } as i64, 1);
        assert_eq!(unsafe { c_minor(dev) } as i64, 2);

        assert!(unsafe { c_ttyname(-1) }.is_null());
        assert_eq!(get_saved_errno(), libc::EBADF);
        let login = unsafe { c_getlogin() };
        if !login.is_null() {
            let bytes = unsafe { std::ffi::CStr::from_ptr(login) }.to_bytes();
            assert!(!bytes.is_empty());
        }

        let prio = unsafe { c_getpriority(PRIO_PROCESS.unwrap(), 0) };
        assert_eq!(get_saved_errno(), 0, "c_getpriority returned {prio}");
        assert_eq!(unsafe { c_sched_yield() }, 0);
        let max = unsafe { c_sched_get_priority_max(0) };
        let max_err = get_saved_errno();
        let min = unsafe { c_sched_get_priority_min(0) };
        let min_err = get_saved_errno();
        if max >= 0 && min >= 0 {
            assert!(min <= max, "sched priority min {min} max {max}");
        } else {
            assert!(
                max_err == libc::EINVAL || min_err == libc::EINVAL,
                "sched policy 0 max={max} errno={max_err} min={min} errno={min_err}"
            );
        }

        assert!(unsafe { c_chroot(c"/no/such/pyre-rffi-chroot".as_ptr()) } < 0);
        let err = get_saved_errno();
        assert!(
            err == libc::ENOENT || err == libc::EPERM,
            "c_chroot errno {err}"
        );

        let mut status = 0;
        let waited = unsafe { c_waitpid(1, &mut status, libc::WNOHANG) };
        if waited < 0 {
            assert_eq!(get_saved_errno(), libc::ECHILD);
        } else {
            assert_eq!(waited, 0);
        }

        {
            let mut loads = [0.0f64; 3];
            let n = unsafe { c_getloadavg(loads.as_mut_ptr(), 3) };
            assert!(n == 3 || n == -1, "c_getloadavg {n}");
            if n == 3 {
                assert!(getloadavg().is_ok());
            }
        }
        let mut uts = unsafe { std::mem::zeroed::<UTSNAME>() };
        assert_eq!(
            unsafe { c_uname(&mut uts) },
            0,
            "c_uname errno {}",
            get_saved_errno()
        );
        assert_ne!(uts.c_sysname[0], 0);

        let mut tms = unsafe { std::mem::zeroed::<TMS>() };
        let ticks = unsafe { c_times(&mut tms) } as i64;
        if ticks == -1 {
            assert_eq!(get_saved_errno(), 0);
        } else {
            assert!(ticks >= 0, "c_times {ticks}");
        }

        {
            let mut ngroups = 64;
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            let mut groups = [0 as crate::rffi::INT; 64];
            #[cfg(not(any(target_os = "macos", target_os = "ios")))]
            let mut groups = [0 as GID_T; 64];
            let ret = unsafe {
                c_getgroupslist(
                    c"no-such-pyre-rffi-user".as_ptr(),
                    0,
                    groups.as_mut_ptr(),
                    &mut ngroups,
                )
            };
            if ret < 0 {
                assert_ne!(get_saved_errno(), 0);
            }
        }

        let tmp = unsafe { c_tmpnam(std::ptr::null_mut()) };
        if !tmp.is_null() {
            let bytes = unsafe { std::ffi::CStr::from_ptr(tmp) }.to_bytes();
            assert!(!bytes.is_empty());
        }

        #[cfg(any(target_os = "linux", target_os = "android"))]
        {
            let sent = unsafe { c_sendfile(-1, -1, std::ptr::null_mut(), 0) };
            assert!(sent < 0);
            assert_ne!(get_saved_errno(), 0);
        }
        #[cfg(all(unix, not(any(target_os = "linux", target_os = "android"))))]
        {
            let mut len: OFF_T = 0;
            let sent = unsafe { c_sendfile(-1, -1, 0, &mut len, std::ptr::null_mut(), 0) };
            if sent < 0 {
                let err = get_saved_errno();
                if err != libc::EOPNOTSUPP && err != libc::ENOTSUP {
                    assert_ne!(err, 0);
                }
            }
        }
        let _ = unsafe { c_system(std::ptr::null()) };

        let fd = unsafe { c_open(c_dir.as_ptr(), libc::O_RDONLY, 0) };
        assert!(fd >= 0, "c_open dir errno {}", get_saved_errno());
        assert_eq!(unsafe { c_dup2(fd, fd) }, fd);
        assert_eq!(unsafe { c_close(fd) }, 0);

        assert_eq!(unsafe { c_rmdir(c_dir.as_ptr()) }, 0);
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn c_sched_getaffinity_reads_a_c_ulong_mask() {
        let mut mask = [0 as libc::c_ulong; 16];
        let size = mask.len() * core::mem::size_of::<libc::c_ulong>();
        let res = unsafe { c_sched_getaffinity(0, size, mask.as_mut_ptr() as crate::rffi::VOIDP) };
        if res < 0 {
            assert_eq!(get_saved_errno(), libc::EINVAL);
        } else {
            assert!(
                mask.iter().any(|word| *word != 0),
                "this thread runs somewhere"
            );
        }
    }

    #[cfg(all(unix, not(any(target_os = "linux", target_os = "android"))))]
    #[test]
    fn c_sendfile_on_bad_fds_saves_errno() {
        let mut len: OFF_T = 0;
        let sent = unsafe { c_sendfile(-1, -1, 0, &mut len, std::ptr::null_mut(), 0) };
        assert!(sent < 0);
        let err = get_saved_errno();
        assert!(
            [libc::EBADF, libc::ENOTSOCK, libc::EOPNOTSUPP, libc::ENOTSUP].contains(&err),
            "errno {err}"
        );
    }

    #[cfg(rposix_have_unshare)]
    #[test]
    fn c_unshare_zero_flags_or_saves_errno() {
        // No flag asks for nothing; only a syscall filter refuses it.
        let ret = unsafe { c_unshare(0) };
        assert!(
            ret == 0 || [libc::EPERM, libc::ENOSYS].contains(&get_saved_errno()),
            "errno {}",
            get_saved_errno()
        );
    }

    #[cfg(rposix_have_memfd_create)]
    #[test]
    fn c_memfd_create_opens_or_saves_errno() {
        let fd = unsafe {
            c_memfd_create(
                c"pyre-rffi-memfd".as_ptr(),
                MFD_CLOEXEC.expect("MFD_CLOEXEC") as crate::rffi::UINT,
            )
        };
        if fd >= 0 {
            assert_eq!(
                unsafe { c_close(fd) },
                0,
                "c_close errno {}",
                get_saved_errno()
            );
        } else {
            let err = get_saved_errno();
            assert!([libc::EPERM, libc::ENOSYS].contains(&err), "errno {err}");
        }
    }

    #[cfg(all(rposix_have_fadvise, rposix_have_fallocate))]
    #[test]
    fn c_posix_fadvise_and_fallocate_reject_bad_fd() {
        let advice = POSIX_FADV_NORMAL.unwrap();
        let err = unsafe { c_posix_fadvise(-1, 0, 0, advice) };
        assert_ne!(err, 0, "c_posix_fadvise(-1) succeeded");
        let ret = unsafe { c_posix_fallocate(-1, 0, 0) };
        assert_ne!(ret, 0, "c_posix_fallocate(-1) succeeded");
        if ret < 0 {
            assert_ne!(get_saved_errno(), 0, "c_posix_fallocate errno");
        }
    }

    #[cfg(all(unix, not(target_os = "redox")))]
    #[test]
    fn c_statvfs_and_fstatvfs_on_cwd() {
        let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
        assert_eq!(
            unsafe { c_statvfs(c".".as_ptr(), &mut st) },
            0,
            "c_statvfs errno {}",
            get_saved_errno()
        );
        assert!(st.f_frsize > 0, "c_statvfs f_frsize");
        let fd = unsafe { c_open(c".".as_ptr(), libc::O_RDONLY, 0) };
        assert!(fd >= 0, "c_open errno {}", get_saved_errno());
        let mut fst: libc::statvfs = unsafe { std::mem::zeroed() };
        assert_eq!(
            unsafe { c_fstatvfs(fd, &mut fst) },
            0,
            "c_fstatvfs errno {}",
            get_saved_errno()
        );
        assert!(fst.f_frsize > 0, "c_fstatvfs f_frsize");
        assert_eq!(unsafe { c_close(fd) }, 0);
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn c_xattr_round_trip_on_temp_file() {
        use std::os::unix::ffi::OsStrExt;
        let path = std::env::temp_dir().join(format!("pyre-rffi-xattr-{}", std::process::id()));
        let c_path = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
        let fd = unsafe {
            c_open(
                c_path.as_ptr(),
                libc::O_CREAT | libc::O_RDWR | libc::O_TRUNC,
                0o600,
            )
        };
        assert!(fd >= 0, "c_open errno {}", get_saved_errno());
        assert_eq!(unsafe { c_close(fd) }, 0);
        let name = c"user.test";
        let value = b"foo";
        let ret = unsafe {
            c_setxattr(
                c_path.as_ptr(),
                name.as_ptr(),
                value.as_ptr() as *const libc::c_char,
                value.len(),
                XATTR_CREATE.expect("XATTR_CREATE") as crate::rffi::INT,
            )
        };
        if ret < 0 {
            let err = get_saved_errno();
            let _ = std::fs::remove_file(&path);
            if err == libc::EOPNOTSUPP || err == libc::ENOTSUP || err == libc::EPERM {
                return;
            }
            panic!("c_setxattr errno {err}");
        }
        let mut buf = [0u8; 256];
        let n = unsafe {
            c_getxattr(
                c_path.as_ptr(),
                name.as_ptr(),
                buf.as_mut_ptr() as crate::rffi::VOIDP,
                buf.len(),
            )
        };
        assert!(n >= 0, "c_getxattr errno {}", get_saved_errno());
        assert_eq!(&buf[..n as usize], b"foo");
        let mut listed = [0u8; 256];
        let n = unsafe {
            c_listxattr(
                c_path.as_ptr(),
                listed.as_mut_ptr() as *mut libc::c_char,
                listed.len(),
            )
        };
        assert!(n >= 0, "c_listxattr errno {}", get_saved_errno());
        let names: Vec<&[u8]> = listed[..n as usize]
            .split(|b| *b == 0)
            .filter(|s| !s.is_empty())
            .collect();
        assert!(
            names.iter().any(|n| *n == b"user.test"),
            "c_listxattr missing user.test: {names:?}"
        );
        assert_eq!(
            unsafe { c_removexattr(c_path.as_ptr(), name.as_ptr()) },
            0,
            "c_removexattr errno {}",
            get_saved_errno()
        );
        let _ = std::fs::remove_file(&path);
    }

    #[cfg(unix)]
    fn skip_enotsup(err: i32) -> bool {
        err == libc::EOPNOTSUPP || err == libc::ENOTSUP
    }

    #[cfg(unix)]
    #[test]
    fn inheritable_round_trip_on_a_pipe() {
        let mut fds = [0; 2];
        assert_eq!(
            unsafe { c_pipe(fds.as_mut_ptr()) },
            0,
            "c_pipe errno {}",
            get_saved_errno()
        );
        let fd = fds[0];
        let set = |inh: i32| {
            let res = unsafe { _c_set_inheritable(fd, inh) };
            if res < 0 {
                let err = get_saved_errno();
                if skip_enotsup(err) {
                    return Err(err);
                }
                panic!("_c_set_inheritable({inh}) errno {err}");
            }
            Ok(())
        };
        if set(0).is_err() {
            unsafe {
                let _ = c_close(fds[0]);
                let _ = c_close(fds[1]);
            }
            return;
        }
        assert_eq!(unsafe { _c_get_inheritable(fd) }, 0);
        set(1).unwrap();
        assert_eq!(unsafe { _c_get_inheritable(fd) }, 1);
        set(0).unwrap();
        assert_eq!(unsafe { _c_get_inheritable(fd) }, 0);
        unsafe {
            assert_eq!(c_close(fds[0]), 0);
            assert_eq!(c_close(fds[1]), 0);
        }
    }

    #[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd"))]
    #[test]
    fn inheritable_round_trip_on_o_path() {
        let path = c"/";
        let fd = unsafe { libc::open(path.as_ptr(), libc::O_PATH) };
        if fd < 0 {
            return;
        }
        let set = |inh: i32| {
            let res = unsafe { _c_set_inheritable(fd, inh) };
            if res < 0 {
                let err = get_saved_errno();
                if skip_enotsup(err) {
                    return Err(err);
                }
                panic!("_c_set_inheritable({inh}) on O_PATH errno {err}");
            }
            Ok(())
        };
        if set(0).is_err() {
            unsafe {
                let _ = c_close(fd);
            }
            return;
        }
        assert_eq!(unsafe { _c_get_inheritable(fd) }, 0);
        set(1).unwrap();
        assert_eq!(unsafe { _c_get_inheritable(fd) }, 1);
        set(0).unwrap();
        assert_eq!(unsafe { _c_get_inheritable(fd) }, 0);
        unsafe {
            assert_eq!(c_close(fd), 0);
        }
    }

    #[cfg(unix)]
    #[test]
    fn c_dup_noninheritable_result_is_non_inheritable() {
        let mut fds = [0; 2];
        assert_eq!(
            unsafe { c_pipe(fds.as_mut_ptr()) },
            0,
            "c_pipe errno {}",
            get_saved_errno()
        );
        let duped = unsafe { c_dup_noninheritable(fds[0]) };
        if duped < 0 {
            let err = get_saved_errno();
            unsafe {
                let _ = c_close(fds[0]);
                let _ = c_close(fds[1]);
            }
            if skip_enotsup(err) {
                return;
            }
            panic!("c_dup_noninheritable errno {err}");
        }
        assert_eq!(unsafe { _c_get_inheritable(duped) }, 0);
        unsafe {
            assert_eq!(c_close(duped), 0);
            assert_eq!(c_close(fds[0]), 0);
            assert_eq!(c_close(fds[1]), 0);
        }
    }

    #[cfg(unix)]
    #[test]
    fn c_dup2_noninheritable_success_is_zero_and_dest_is_non_inheritable() {
        let mut fds = [0; 2];
        assert_eq!(
            unsafe { c_pipe(fds.as_mut_ptr()) },
            0,
            "c_pipe errno {}",
            get_saved_errno()
        );
        let dest = unsafe { c_dup(fds[1]) };
        assert!(dest >= 0, "c_dup errno {}", get_saved_errno());
        let res = unsafe { c_dup2_noninheritable(fds[0], dest) };
        if res < 0 {
            let err = get_saved_errno();
            unsafe {
                let _ = c_close(dest);
                let _ = c_close(fds[0]);
                let _ = c_close(fds[1]);
            }
            if skip_enotsup(err) {
                return;
            }
            panic!("c_dup2_noninheritable errno {err}");
        }
        #[cfg(not(any(target_os = "freebsd", target_os = "dragonfly")))]
        assert_eq!(res, 0);
        assert_eq!(unsafe { _c_get_inheritable(dest) }, 0);
        unsafe {
            assert_eq!(c_close(dest), 0);
            assert_eq!(c_close(fds[0]), 0);
            assert_eq!(c_close(fds[1]), 0);
        }
    }

    #[cfg(unix)]
    #[test]
    fn cpu_count_is_positive() {
        let n = unsafe { _cpu_count() };
        assert!(n > 0, "_cpu_count() = {n}");
    }

    #[cfg(unix)]
    #[test]
    fn status_flags_o_nonblock_round_trip() {
        let mut fds = [0; 2];
        assert_eq!(
            unsafe { c_pipe(fds.as_mut_ptr()) },
            0,
            "c_pipe errno {}",
            get_saved_errno()
        );
        let fd = fds[0];
        let flags = unsafe { c_get_status_flags(fd) };
        if flags < 0 {
            let err = get_saved_errno();
            unsafe {
                let _ = c_close(fds[0]);
                let _ = c_close(fds[1]);
            }
            if skip_enotsup(err) {
                return;
            }
            panic!("c_get_status_flags errno {err}");
        }
        let set = unsafe { c_set_status_flags(fd, flags | O_NONBLOCK.unwrap()) };
        if set < 0 {
            let err = get_saved_errno();
            unsafe {
                let _ = c_close(fds[0]);
                let _ = c_close(fds[1]);
            }
            if skip_enotsup(err) {
                return;
            }
            panic!("c_set_status_flags errno {err}");
        }
        let got = unsafe { c_get_status_flags(fd) };
        assert!(got >= 0, "c_get_status_flags errno {}", get_saved_errno());
        assert_ne!(got & O_NONBLOCK.unwrap(), 0);
        assert!(unsafe { c_set_status_flags(fd, flags) } >= 0);
        unsafe {
            assert_eq!(c_close(fds[0]), 0);
            assert_eq!(c_close(fds[1]), 0);
        }
    }
}

#[cfg(all(majit_fnaddr_fragments, not(target_arch = "wasm32")))]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/majit_rlib__rposix.rs"
    ));
}

#[cfg(all(majit_fnaddr_fragments, target_arch = "wasm32"))]
pub(crate) mod __majit_fnaddr {
    pub(crate) fn collected_rows() -> Vec<(&'static str, i64, i64)> {
        Vec::new()
    }
}
