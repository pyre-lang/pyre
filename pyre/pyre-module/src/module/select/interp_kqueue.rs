//! select.kqueue — PyPy: pypy/module/select/interp_kqueue.py W_Kqueue.
//!
//! Kept separate from `interp_kevent` because each `#[pyre_class]`
//! emits its own module-scoped `type_object()`.

#![allow(dead_code)]

#[cfg(all(target_os = "macos", feature = "host_env"))]
use super::interp_kevent::W_Kevent;
#[cfg(all(target_os = "macos", feature = "host_env"))]
use pyre_interpreter::module::time::timeutils::timestamp_w;
#[cfg(all(target_os = "macos", feature = "host_env"))]
use pyre_object::PyObjectRef;

/// `interp_kqueue.py` `eci`.
#[cfg(all(target_os = "macos", feature = "host_env"))]
mod ll {
    use majit_rlib::rffi::{INT, RFFI_SAVE_ERRNO};

    majit_rlib::rffi::external_compilation_info! {
        const ECI = {
            includes: ["sys/types.h", "sys/event.h", "sys/time.h"],
        };
    }

    // This module is macOS-only; NetBSD `__kevent50` is not.
    majit_rlib::rffi::llexternal!(
        pub(super) syscall_kqueue = "kqueue",
        [],
        INT,
        compilation_info = ECI,
        save_err = RFFI_SAVE_ERRNO
    );
    majit_rlib::rffi::llexternal!(
        pub(super) syscall_kevent = "kevent",
        [
            INT,
            *const libc::kevent,
            INT,
            *mut libc::kevent,
            INT,
            *const libc::timespec
        ],
        INT,
        compilation_info = ECI,
        save_err = RFFI_SAVE_ERRNO
    );

    /// `interp_kqueue.py fill_timespec`.
    pub(super) fn fill_timespec(timeout: std::time::Duration) -> libc::timespec {
        libc::timespec {
            tv_sec: timeout.as_secs() as _,
            tv_nsec: timeout.subsec_nanos() as _,
        }
    }
}

/// `select.kqueue` object — PyPy: `interp_kqueue.py class W_Kqueue`.
///
/// Wraps a kqueue file descriptor (`-1` once closed).  `control()`
/// marshals a changelist of `kevent`s into the syscall and returns the
/// triggered events as fresh `kevent` instances.
#[cfg(all(target_os = "macos", feature = "host_env"))]
// CPython 3.14 Modules/selectmodule.c:select_exec creates
// kqueue_queue_Type_spec as a mutable module heap type.
#[pyre_interpreter::pyre_class("select.kqueue", cpython_mutable)]
pub struct W_Kqueue {
    kqfd: i32,
    /// `fork_depth()` of the process that opened `kqfd`.
    fork_depth: i64,
}

#[cfg(all(target_os = "macos", feature = "host_env"))]
impl Default for W_Kqueue {
    fn default() -> Self {
        W_Kqueue {
            ob: Default::default(),
            kqfd: -1,
            fork_depth: pyre_interpreter::module::thread::fork_depth(),
        }
    }
}

#[cfg(all(target_os = "macos", feature = "host_env"))]
fn kqueue_oserror(errno: i32, what: &str) -> pyre_interpreter::PyError {
    let e = std::io::Error::from_raw_os_error(errno);
    pyre_interpreter::PyError::os_error_with_errno(errno, format!("{what}: {e}"))
}

#[cfg(all(target_os = "macos", feature = "host_env"))]
impl W_Kqueue {
    /// `W_Kqueue.__init__`.
    fn new(kqfd: i32) -> PyObjectRef {
        let obj = W_Kqueue::allocate(W_Kqueue {
            kqfd,
            ..Default::default()
        });
        pyre_interpreter::executioncontext::register_finalizer(obj);
        obj
    }

    /// `W_Kqueue._finalize_` — `close`, ignoring errors.
    pub(crate) fn _finalize_(&mut self) {
        let _ = kqueue_queue_internal_close(self);
    }

    /// The open descriptor, or -1.
    ///
    /// [3.15-spec] `kqueue_tracking_after_fork` closes every open kqueue in a
    /// forked child ↔ PyPy `W_Kqueue` keeps `kqfd` — `kqueue.closed` is True in
    /// the child and `close()` does not raise; evidence: `test_kqueue.py`
    /// `TestKQueue.test_fork`. The kernel does not pass a kqueue to a child, so
    /// the number may already name another file there.
    fn open_fd(&self) -> i32 {
        if self.fork_depth == pyre_interpreter::module::thread::fork_depth() {
            self.kqfd
        } else {
            -1
        }
    }
}

/// `kqueue_queue_internal_close`: mark `kqfd = -1` first, then close.
/// Returns the saved errno, or 0, which the Python `close` method reports.
#[cfg(all(target_os = "macos", feature = "host_env"))]
fn kqueue_queue_internal_close(self_: &mut W_Kqueue) -> i32 {
    let kqfd = self_.open_fd();
    if kqfd < 0 {
        return 0;
    }
    self_.kqfd = -1;
    let rc = unsafe { majit_rlib::_rsocket_rffi::socketclose(kqfd) };
    let errno = if rc < 0 {
        majit_rlib::rposix::get_saved_errno()
    } else {
        0
    };
    pyre_interpreter::executioncontext::may_unregister_rpython_finalizer(
        self_ as *mut W_Kqueue as PyObjectRef,
    );
    errno
}

#[cfg(all(target_os = "macos", feature = "host_env"))]
#[pyre_interpreter::pyre_methods(doc = "kqueue() -> kqueue object")]
impl W_Kqueue {
    /// `interp_kqueue.py descr__new__` — opens a fresh kqueue fd,
    /// clearing its inheritable flag. A failed `set_inheritable` does not
    /// close the fd.
    #[staticmethod]
    fn __new__(_cls: PyObjectRef) -> Result<PyObjectRef, pyre_interpreter::PyError> {
        let kqfd = unsafe { ll::syscall_kqueue() };
        if kqfd < 0 {
            return Err(kqueue_oserror(
                majit_rlib::rposix::get_saved_errno(),
                "kqueue",
            ));
        }
        if let Err(errno) = majit_rlib::rposix::set_inheritable(kqfd, false) {
            return Err(kqueue_oserror(errno, "kqueue"));
        }
        Ok(W_Kqueue::new(kqfd))
    }

    /// `interp_kqueue.py descr_fromfd` — wraps an existing fd.
    ///
    /// [3.15-spec] `select_kqueue_fromfd_impl` takes a C int ↔ PyPy
    /// `unwrap_spec(fd=int)` keeps the machine word — `fromfd(2**32 + 7)`
    /// raises OverflowError, and an object is read through `__index__`, not
    /// `__int__`; evidence: v3.15.0 `Modules/selectmodule.c`
    /// `select.kqueue.fromfd` declares `fd: int`, converted by `PyLong_AsInt`;
    /// 3.15.2t raises, PyPy 8.0.0 returns a kqueue whose `fileno()` is the
    /// wide value.
    #[classmethod]
    fn fromfd(_cls: PyObjectRef, fd: PyIndexCInt) -> PyObjectRef {
        W_Kqueue::new(fd)
    }

    #[getter]
    fn closed(&self) -> bool {
        self.open_fd() < 0
    }

    fn fileno(&self) -> Result<i64, pyre_interpreter::PyError> {
        if self.open_fd() < 0 {
            return Err(pyre_interpreter::PyError::value_error(
                "I/O operation on closed kqueue fd",
            ));
        }
        Ok(self.kqfd as i64)
    }

    /// [3.15-spec] `select_kqueue_close_impl` reports OSError from
    /// `kqueue_queue_internal_close` ↔ PyPy `W_Kqueue.close` uses
    /// `socketclose_no_errno` (silent) — `os.close` then `kqueue.close`
    /// raises `OSError(EBADF)`; evidence: select_kqueue_close_impl
    fn close(&mut self) -> Result<(), pyre_interpreter::PyError> {
        let err = kqueue_queue_internal_close(self);
        if err != 0 {
            return Err(pyre_interpreter::PyError::os_error_with_errno(err, ""));
        }
        Ok(())
    }

    /// `interp_kqueue.py descr_control` — apply `changelist` (a list
    /// of kevents or None) and collect up to `max_events` triggered
    /// events.  `timeout` is in seconds (float) or None to block.
    ///
    /// [3.15-spec] `select_kqueue_control_impl` takes `maxevents` as a C int
    /// and converts the timeout before it iterates the changelist ↔ PyPy
    /// `descr_control` takes a machine word and lists the changelist first —
    /// `control(None, 2**40, 0)` raises OverflowError, and a bad timeout wins
    /// over a changelist that is not iterable; evidence: v3.15.0
    /// `Modules/selectmodule.c` `select.kqueue.control` declares
    /// `maxevents: int`, and `select_kqueue_control_impl` calls
    /// `_PyTime_FromSecondsObject` before `PySequence_Fast`. 3.15.2t calls the
    /// timeout's `__float__` before the changelist's `__iter__`, PyPy 8.0.0
    /// after it. The argument error messages are the ones of that function,
    /// and `timestamp_w` is the timeout's whole conversion.
    fn control(
        &mut self,
        mut w_changelist: PyObjectRef,
        max_events: PyIndexCInt,
        #[default(pyre_object::w_none())] mut w_timeout: PyObjectRef,
    ) -> Result<PyObjectRef, pyre_interpreter::PyError> {
        if self.open_fd() < 0 {
            return Err(pyre_interpreter::PyError::value_error(
                "I/O operation on closed kqueue fd",
            ));
        }
        if max_events < 0 {
            return Err(pyre_interpreter::PyError::value_error(format!(
                "Length of eventlist must be 0 or positive, got {max_events}"
            )));
        }

        let timeout_is_none = unsafe { pyre_object::is_none(w_timeout) };
        let timeout: Option<std::time::Duration> = if timeout_is_none {
            None
        } else {
            let nanos = match pyre_object::with_roots!(w_changelist, w_timeout => timestamp_w(w_timeout))
            {
                Ok(nanos) => nanos,
                Err(err) if err.kind == pyre_interpreter::PyErrorKind::TypeError => {
                    let name = match pyre_interpreter::typedef::r#type(w_timeout) {
                        Some(tp) => unsafe {
                            pyre_interpreter::baseobjspace::type_fully_qualified_name(tp.as_ptr())
                        },
                        None => rustpython_wtf8::Wtf8Buf::from("object"),
                    };
                    return Err(pyre_interpreter::PyError::type_error(format!(
                        "timeout must be a real number or None, not {name}"
                    )));
                }
                Err(err) => return Err(err),
            };
            if nanos < 0 {
                return Err(pyre_interpreter::PyError::value_error(
                    "timeout must be positive or None",
                ));
            }
            Some(std::time::Duration::from_nanos(nanos as u64))
        };

        let changelist_is_none = unsafe { pyre_object::is_none(w_changelist) };
        let mut changelist: Vec<libc::kevent> = Vec::new();
        if !changelist_is_none {
            // `descr_control` — `space.listview` accepts any iterable.
            let w_iter = match pyre_interpreter::baseobjspace::iter(w_changelist) {
                Err(err) if err.kind == pyre_interpreter::PyErrorKind::TypeError => {
                    return Err(pyre_interpreter::PyError::type_error(
                        "changelist is not iterable",
                    ));
                }
                w_iter => w_iter?,
            };
            let items = pyre_interpreter::baseobjspace::unpackiterable(w_iter, -1)?;
            for item in items {
                let ev = W_Kevent::from_obj(item).ok_or_else(|| {
                    pyre_interpreter::PyError::type_error(
                        "changelist must be an iterable of select.kevent objects",
                    )
                })?;
                changelist.push(libc::kevent {
                    ident: ev.ident as libc::uintptr_t,
                    filter: ev.filter,
                    flags: ev.flags,
                    fflags: ev.fflags,
                    data: ev.data as libc::intptr_t,
                    udata: ev.udata as *mut core::ffi::c_void,
                });
            }
        }

        let mut eventlist: Vec<libc::kevent> = Vec::new();
        eventlist
            .try_reserve_exact(max_events as usize)
            .map_err(|_| pyre_interpreter::PyError::memory_error(""))?;
        // `None` passes a null changelist. A present list passes its pointer
        // even when the list is empty (`nchanges == 0`).
        let pchangelist: *const libc::kevent = if changelist_is_none {
            core::ptr::null()
        } else {
            changelist.as_ptr()
        };
        let nchanges = changelist.len() as i32;

        // `(timespec, deadline)`. `None` is a null timeout pointer. The
        // timespec stays in this local so each pass can point at it, and an
        // EINTR retry overwrites the same slot before the next call. The
        // deadline counts from here, after the changelist has been iterated.
        let mut timed: Option<(libc::timespec, std::time::Instant)> = match timeout {
            None => None,
            Some(timeout) => Some((
                ll::fill_timespec(timeout),
                std::time::Instant::now() + timeout,
            )),
        };

        let nfds = loop {
            let ptimeout: *const libc::timespec = match timed.as_ref() {
                Some((ts, _)) => ts,
                None => core::ptr::null(),
            };
            let n = unsafe {
                ll::syscall_kevent(
                    self.open_fd(),
                    pchangelist,
                    nchanges,
                    eventlist.as_mut_ptr(),
                    max_events,
                    ptimeout,
                )
            };
            if n >= 0 {
                break n;
            }
            let errno = majit_rlib::rposix::get_saved_errno();
            if errno == libc::EINTR {
                pyre_interpreter::module::signal::interp_signal::checksignals_now()?;
                if let Some((ts, dl)) = timed.as_mut() {
                    *ts =
                        ll::fill_timespec(dl.saturating_duration_since(std::time::Instant::now()));
                }
                continue;
            }
            return Err(kqueue_oserror(errno, "kevent"));
        };

        // Each `allocate` can move the previous kevent. Pin as they are
        // minted; `w_list_new` reads the live slots back.
        let mut result = pyre_object::gc_roots::RootedItems::new();
        // SAFETY: the kernel filled the first `nfds <= max_events` entries.
        unsafe { eventlist.set_len(nfds as usize) };
        for evt in eventlist.iter() {
            result.push(W_Kevent::allocate(W_Kevent {
                ident: evt.ident as u64,
                filter: evt.filter,
                flags: evt.flags,
                fflags: evt.fflags,
                data: evt.data as i64,
                udata: evt.udata as u64,
                ..Default::default()
            }));
        }
        Ok(pyre_object::w_list_new(result.take()))
    }
}

/// The GC types this module owns, in `build_gc` registration order.
#[cfg(all(target_os = "macos", feature = "host_env"))]
pub(crate) fn gc_types(types: &mut Vec<pyre_interpreter::importing::ModuleGcType>) {
    use pyre_interpreter::importing::{ModuleGcLayout, ModuleGcType};
    use pyre_object::lltype::PyreClassPyTypeOf;
    // `W_Kqueue.typedef.acceptable_as_base_class = False`: no mapdict prefix
    // and no inline GC edge beyond the header's `w_class`.
    types.push(ModuleGcType {
        descriptor: <W_Kqueue as PyreClassPyTypeOf>::DESCRIPTOR,
        layout: ModuleGcLayout::Object,
        destructor: None,
    });
}

#[cfg(all(test, target_os = "macos", feature = "host_env"))]
mod tests {
    #[test]
    fn kqueue_opens_and_closes() {
        let fd = unsafe { super::ll::syscall_kqueue() };
        assert!(
            fd >= 0,
            "kqueue errno {}",
            majit_rlib::rposix::get_saved_errno()
        );
        majit_rlib::rposix::set_inheritable(fd, false).expect("cloexec");
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
        assert!(flags >= 0, "F_GETFD");
        assert_ne!(flags & libc::FD_CLOEXEC, 0);
        unsafe { majit_rlib::_rsocket_rffi::socketclose_no_errno(fd) };
    }
}
