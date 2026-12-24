//! `rpython/rlib/rthread.py` — the thread-local fields of
//! `pypy_threadlocal_s`.
//!
//! The container storage lives in `majit_gc::threadlocal` so the nursery
//! cursor can sit in the same `ThreadLocalField` words. This module
//! re-exports that container and keeps the lock / ident surface.

#[cfg(target_os = "linux")]
use std::cell::UnsafeCell;

pub use majit_gc::threadlocal::{
    FIRST_TLFIELD_OFS, THREADLOCAL_WORDS, THREADLOCALS, TLFIELD_ALT_ERRNO_OFS,
    TLFIELD_ALT_LASTERROR_OFS, TLFIELD_NURSERY_FREE_OFS, TLFIELD_NURSERY_TOP_OFS,
    TLFIELD_P_ERRNO_OFS, TLFIELD_RPY_ERRNO_OFS, TLFIELD_RPY_LASTERROR_OFS,
    TLFIELD_THREAD_IDENT_OFS, ThreadLocals, WORD, threadlocalref_addr,
};

/// `llop.threadlocalref_get` (`rthread.py ThreadLocalField.getraw`).
///
/// `ofs` and `loop_invariant` must be call-site constants, matching
/// `CDefinedIntSymbolic.loop_invariant`. The flag is not read at
/// runtime; the translator projects it onto `ExtraEffect`.
#[inline(never)]
pub fn threadlocalref_get_int(ofs: usize, loop_invariant: bool) -> i64 {
    let _ = loop_invariant;
    threadlocalref_get(ofs)
}

/// `llop.threadlocalref_store` (`rthread.py ThreadLocalField.setraw`).
///
/// `llop.threadlocalref_get/store` take a constant offset (`jtransform.py`
/// `rewrite_op_threadlocalref_get`); a call with a runtime offset stays a
/// residual call.
#[inline(never)]
#[majit_macros::dont_look_inside]
pub fn threadlocalref_store_int(ofs: usize, value: i64) {
    assert!(ofs < THREADLOCAL_WORDS * WORD && ofs.is_multiple_of(WORD));
    unsafe { *threadlocalref_addr().byte_add(ofs) = value };
}

/// `rthread.get_ident` — `tlfield_thread_ident.getraw()`.
#[inline(always)]
pub fn get_ident() -> i64 {
    threadlocalref_get_int(TLFIELD_THREAD_IDENT_OFS, true)
}

// `thread_pthread.c RPyThread_kill`. `rthread.llexternal` defaults to
// `sandboxsafe=True`.
#[cfg(unix)]
crate::rffi::external_compilation_info! {
    const THREAD_KILL_ECI = {
        includes: ["pthread.h", "signal.h"],
        separate_module_sources: [
            "RPY_EXTERN int RPyThread_kill(Signed id, int signal) { return pthread_kill((pthread_t)id, signal); }",
        ],
    };
}

#[cfg(unix)]
crate::rffi::llexternal!(
    pub c_pthread_kill = "RPyThread_kill",
    [crate::rffi::SIGNED, crate::rffi::INT],
    crate::rffi::INT,
    compilation_info = THREAD_KILL_ECI,
    sandboxsafe = true,
    save_err = crate::rffi::RFFI_SAVE_ERRNO
);

/// `ThreadLocalField.getraw()` for an `rffi.INT` field.
/// Errno save fields are not loop-invariant (`tlfield_rpy_errno`).
#[inline(always)]
pub fn tlfield_getraw_int(ofs: usize) -> i32 {
    threadlocalref_get_int(ofs, false) as i32
}

/// `ThreadLocalField.setraw()` for an `rffi.INT` field.
#[inline(always)]
pub fn tlfield_setraw_int(ofs: usize, value: i32) {
    threadlocalref_store_int(ofs, value as i64);
}

/// `tlfield_p_errno.getraw()`.
#[inline(always)]
pub fn tlfield_p_errno() -> *mut i32 {
    threadlocalref_get_int(TLFIELD_P_ERRNO_OFS, true) as *mut i32
}

/// The word at byte offset `ofs`, as `llop.threadlocalref_get` reads it.
///
/// `llop.threadlocalref_get/store` take a constant offset (`jtransform.py`
/// `rewrite_op_threadlocalref_get`); a call with a runtime offset stays a
/// residual call.
#[majit_macros::dont_look_inside]
pub fn threadlocalref_get(ofs: usize) -> i64 {
    assert!(ofs < THREADLOCAL_WORDS * WORD && ofs.is_multiple_of(WORD));
    unsafe { *threadlocalref_addr().byte_add(ofs) }
}

/// Write the `ThreadLocalReference` slot at byte offset `ofs`.
///
/// `llop.threadlocalref_get/store` take a constant offset (`jtransform.py`
/// `rewrite_op_threadlocalref_get`); a call with a runtime offset stays a
/// residual call.
#[majit_macros::dont_look_inside]
pub fn threadlocalref_set(ofs: usize, value: i64) {
    assert!(ofs < FIRST_TLFIELD_OFS && ofs.is_multiple_of(WORD));
    unsafe { *threadlocalref_addr().byte_add(ofs) = value };
}

/// `os_lock.py` / `thread.h` `RPY_LOCK_FAILURE`, `RPY_LOCK_ACQUIRED`, `RPY_LOCK_INTR`.
pub const RPY_LOCK_FAILURE: i64 = 0;
pub const RPY_LOCK_ACQUIRED: i64 = 1;
pub const RPY_LOCK_INTR: i64 = 2;

/// `thread_pthread.c struct RPyOpaque_ThreadLock`.
#[cfg(target_os = "linux")]
pub struct RpyOpaqueThreadLock {
    sem: UnsafeCell<libc::sem_t>,
}

/// `thread_pthread.c struct RPyOpaque_ThreadLock`, mutex+cond build.
#[cfg(not(target_os = "linux"))]
pub struct RpyOpaqueThreadLock {
    locked: std::sync::Mutex<bool>,
    lock_released: std::sync::Condvar,
}

/// `rthread.py TLOCKP` — `COpaquePtr('struct RPyOpaque_ThreadLock')`.
pub type TLOCKP = *mut RpyOpaqueThreadLock;

/// `rthread.py Lock`: one raw `TLOCKP` word. Its methods hand that pointer
/// by value to the llexternals (`c_thread_releaselock(self._lock)`).
/// `_lock` is set once at allocation (`Lock._immutable_fields_`), is owned by
/// this value, and stays valid until `Drop` frees it. Do not write it.
///
/// The field is `pub` for the translator only. Charon exports a struct with a
/// private field as `Opaque` to the other crates, and a by-value store of an
/// opaque struct (`W_Lock.lock`) is lowered as one word: the address of the
/// temporary instead of its `_lock`.
#[majit_macros::jit_immutable_fields("_lock")]
pub struct ThreadLock {
    #[doc(hidden)]
    pub _lock: TLOCKP,
}

// The native primitive is reached only through the raw pointer. `reinit`
// writes it in the forked child, where no other thread exists.
unsafe impl Send for ThreadLock {}
unsafe impl Sync for ThreadLock {}

impl Default for ThreadLock {
    fn default() -> Self {
        Self {
            _lock: allocate_ll_lock(),
        }
    }
}

impl ThreadLock {
    /// `rthread.py Lock.acquire_timed`:
    /// `c_thread_acquirelock_timed(self._lock, timeout, 1)`.
    pub fn acquire_timed(&self, microseconds: i64, intr_flag: bool) -> i64 {
        unsafe { c_thread_acquirelock_timed(self._lock, microseconds, intr_flag) }
    }

    /// `rthread.py Lock.release`: `c_thread_releaselock(self._lock)`.
    pub fn release(&self) -> i64 {
        unsafe { c_thread_releaselock(self._lock) }
    }

    pub fn is_locked(&self) -> bool {
        unsafe { is_locked(self._lock) }
    }

    pub fn reinit(&self) {
        unsafe { reinit(self._lock) }
    }
}

impl Drop for ThreadLock {
    /// `rthread.py Lock.__del__` → `free_ll_lock(self._lock)`.
    fn drop(&mut self) {
        unsafe { free_ll_lock(self._lock) };
    }
}

#[cfg(target_os = "linux")]
fn rpythread_fix_status(status: i32) -> i32 {
    if status == -1 {
        std::io::Error::last_os_error()
            .raw_os_error()
            .unwrap_or(status)
    } else {
        status
    }
}

/// `RPY_MICROSECONDS_TO_TIMESPEC`: `gettimeofday` plus `microseconds`,
/// then `tv_nsec` below 1e9.
#[cfg(target_os = "linux")]
fn rpy_microseconds_to_timespec(microseconds: i64) -> libc::timespec {
    let mut tv = libc::timeval {
        tv_sec: 0,
        tv_usec: 0,
    };
    unsafe {
        libc::gettimeofday(&mut tv, std::ptr::null_mut());
    }
    let mut usec = tv.tv_usec as i64 + microseconds % 1_000_000;
    let mut sec = tv.tv_sec as i64 + microseconds / 1_000_000;
    sec += usec / 1_000_000;
    usec %= 1_000_000;
    libc::timespec {
        tv_sec: sec as libc::time_t,
        tv_nsec: (usec * 1000) as _,
    }
}

// `rthread.py` reaches every primitive below as an `llexternal`, so none is traced.
// Safety, for each one taking a `TLOCKP`: `lock` came from `allocate_ll_lock`
// and was not freed. `c_thread_lock_init` and `reinit` also need that no other
// thread uses it, and `free_ll_lock` that nothing uses it afterwards.
/// `rthread.py allocate_ll_lock` / `RPyThreadLockInit`.
#[cfg(target_os = "linux")]
#[majit_macros::dont_look_inside]
fn allocate_ll_lock() -> TLOCKP {
    let lock = Box::into_raw(Box::new(RpyOpaqueThreadLock {
        sem: UnsafeCell::new(unsafe { std::mem::zeroed() }),
    }));
    if unsafe { c_thread_lock_init(lock) } <= 0 {
        unsafe {
            drop(Box::from_raw(lock));
        }
        panic!("sem_init failed");
    }
    lock
}

/// `rthread.py c_thread_lock_init` / `RPyThreadLockInit`.
#[cfg(target_os = "linux")]
#[majit_macros::dont_look_inside]
unsafe fn c_thread_lock_init(lock: TLOCKP) -> i32 {
    if unsafe { libc::sem_init((*lock).sem.get(), 0, 1) } != 0 {
        0
    } else {
        1
    }
}

/// `RPyThreadAcquireLockTimed`.
#[cfg(target_os = "linux")]
#[majit_macros::dont_look_inside]
unsafe fn c_thread_acquirelock_timed(lock: TLOCKP, microseconds: i64, intr_flag: bool) -> i64 {
    let thelock = unsafe { (*lock).sem.get() };
    let ts = (microseconds > 0).then(|| rpy_microseconds_to_timespec(microseconds));
    let status = loop {
        let raw = if microseconds > 0 {
            unsafe { libc::sem_timedwait(thelock, ts.as_ref().unwrap()) }
        } else if microseconds == 0 {
            unsafe { libc::sem_trywait(thelock) }
        } else {
            unsafe { libc::sem_wait(thelock) }
        };
        let status = rpythread_fix_status(raw);
        if intr_flag || status != libc::EINTR {
            break status;
        }
    };
    if status == 0 {
        RPY_LOCK_ACQUIRED
    } else if intr_flag && status == libc::EINTR {
        RPY_LOCK_INTR
    } else {
        RPY_LOCK_FAILURE
    }
}

/// `RPyThreadReleaseLock`.
#[cfg(target_os = "linux")]
#[majit_macros::dont_look_inside]
unsafe fn c_thread_releaselock(lock: TLOCKP) -> i64 {
    let thelock = unsafe { (*lock).sem.get() };
    let mut current_value = 0;
    unsafe {
        libc::sem_getvalue(thelock, &mut current_value);
    }
    if current_value > 0 {
        return -1;
    }
    unsafe {
        libc::sem_post(thelock);
    }
    0
}

#[cfg(target_os = "linux")]
#[majit_macros::dont_look_inside]
unsafe fn is_locked(lock: TLOCKP) -> bool {
    let mut current_value = 0;
    unsafe {
        libc::sem_getvalue((*lock).sem.get(), &mut current_value);
    }
    current_value == 0
}

/// Fork-child `RPyThreadLockInit` on the same storage: neither
/// `sem_destroy` nor a lock of the inherited primitive.
#[cfg(target_os = "linux")]
#[majit_macros::dont_look_inside]
unsafe fn reinit(lock: TLOCKP) {
    let sem = unsafe { (*lock).sem.get() };
    unsafe {
        std::ptr::write(sem, std::mem::zeroed());
        if libc::sem_init(sem, 0, 1) != 0 {
            panic!("sem_init failed");
        }
    }
}

/// `rthread.py free_ll_lock`: try-acquire, release, `RPyOpaqueDealloc_ThreadLock`, raw free.
#[cfg(target_os = "linux")]
#[majit_macros::dont_look_inside]
unsafe fn free_ll_lock(lock: TLOCKP) {
    unsafe {
        let _ = c_thread_acquirelock_timed(lock, 0, false);
        let _ = c_thread_releaselock(lock);
        libc::sem_destroy((*lock).sem.get());
        drop(Box::from_raw(lock));
    }
}

/// `rthread.py allocate_ll_lock` / `RPyThreadLockInit`.
#[cfg(not(target_os = "linux"))]
#[majit_macros::dont_look_inside]
fn allocate_ll_lock() -> TLOCKP {
    Box::into_raw(Box::new(RpyOpaqueThreadLock {
        locked: std::sync::Mutex::new(false),
        lock_released: std::sync::Condvar::new(),
    }))
}

/// `rthread.py c_thread_lock_init` / `RPyThreadLockInit`.
///
/// Writes a fresh mutex+condvar in place and does not drop whatever was
/// there: the inherited primitive in a forked child may still be held.
#[cfg(not(target_os = "linux"))]
#[majit_macros::dont_look_inside]
unsafe fn c_thread_lock_init(lock: TLOCKP) -> i32 {
    unsafe {
        std::ptr::write(
            lock,
            RpyOpaqueThreadLock {
                locked: std::sync::Mutex::new(false),
                lock_released: std::sync::Condvar::new(),
            },
        );
    }
    1
}

/// `RPyThreadAcquireLockTimed`.
#[cfg(not(target_os = "linux"))]
#[majit_macros::dont_look_inside]
unsafe fn c_thread_acquirelock_timed(lock: TLOCKP, microseconds: i64, intr_flag: bool) -> i64 {
    let state = unsafe { &*lock };
    let mut locked = state
        .locked
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    // wasm32 runs one thread: nothing can release a held lock while this one
    // waits, so a bounded wait lasts its whole timeout and then fails.
    #[cfg(target_arch = "wasm32")]
    if *locked && microseconds > 0 {
        crate::rtimer::host_clock::sleep_nanos((microseconds as u64).saturating_mul(1_000));
        return RPY_LOCK_FAILURE;
    }
    let mut success;
    if !*locked {
        success = RPY_LOCK_ACQUIRED;
    } else if microseconds == 0 {
        success = RPY_LOCK_FAILURE;
    } else {
        let deadline = (microseconds > 0).then(|| {
            std::time::Instant::now() + std::time::Duration::from_micros(microseconds as u64)
        });
        success = RPY_LOCK_FAILURE;
        while success == RPY_LOCK_FAILURE {
            if let Some(deadline) = deadline {
                let now = std::time::Instant::now();
                if now >= deadline {
                    break;
                }
                let (guard, timeout) = state
                    .lock_released
                    .wait_timeout(locked, deadline - now)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                locked = guard;
                if timeout.timed_out() {
                    break;
                }
            } else {
                locked = state
                    .lock_released
                    .wait(locked)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            if intr_flag && *locked {
                success = RPY_LOCK_INTR;
                break;
            } else if !*locked {
                success = RPY_LOCK_ACQUIRED;
            } else {
                success = RPY_LOCK_FAILURE;
            }
        }
    }
    if success == RPY_LOCK_ACQUIRED {
        *locked = true;
    }
    success
}

/// `RPyThreadReleaseLock`.
#[cfg(not(target_os = "linux"))]
#[majit_macros::dont_look_inside]
unsafe fn c_thread_releaselock(lock: TLOCKP) -> i64 {
    let state = unsafe { &*lock };
    let mut locked = state
        .locked
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let result = if !*locked { -1 } else { 0 };
    *locked = false;
    state.lock_released.notify_one();
    result
}

#[cfg(not(target_os = "linux"))]
#[majit_macros::dont_look_inside]
unsafe fn is_locked(lock: TLOCKP) -> bool {
    let state = unsafe { &*lock };
    *state
        .locked
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Fork-child `RPyThreadLockInit` without dropping the inherited primitives:
/// the inherited mutex may be held by a thread that vanished at fork.
#[cfg(not(target_os = "linux"))]
#[majit_macros::dont_look_inside]
unsafe fn reinit(lock: TLOCKP) {
    let _ = unsafe { c_thread_lock_init(lock) };
}

/// `rthread.py free_ll_lock`: try-acquire, release, `RPyOpaqueDealloc_ThreadLock`, raw free.
#[cfg(not(target_os = "linux"))]
#[majit_macros::dont_look_inside]
unsafe fn free_ll_lock(lock: TLOCKP) {
    unsafe {
        let _ = c_thread_acquirelock_timed(lock, 0, false);
        let _ = c_thread_releaselock(lock);
        drop(Box::from_raw(lock));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn p_errno_is_filled_on_first_use() {
        assert!(!tlfield_p_errno().is_null());
    }

    #[test]
    fn int_fields_are_per_thread() {
        tlfield_setraw_int(TLFIELD_ALT_ERRNO_OFS, 7);
        let other = std::thread::spawn(|| tlfield_getraw_int(TLFIELD_ALT_ERRNO_OFS))
            .join()
            .unwrap();
        assert_eq!(other, 0);
        assert_eq!(tlfield_getraw_int(TLFIELD_ALT_ERRNO_OFS), 7);
    }

    #[test]
    fn reference_slots_stay_below_the_fixed_fields() {
        threadlocalref_set(16, 0x5678);
        assert_eq!(threadlocalref_get(16), 0x5678);
        assert_eq!(unsafe { *threadlocalref_addr().byte_add(16) }, 0x5678);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn get_ident_differs_across_threads() {
        let here = get_ident();
        let other = std::thread::spawn(get_ident).join().unwrap();
        assert_ne!(here, 0);
        assert_ne!(other, 0);
        assert_ne!(here, other);
    }

    #[cfg(unix)]
    unsafe extern "C" fn nop_sigusr1(_: libc::c_int) {}

    #[cfg(unix)]
    #[test]
    fn acquire_timed_reports_a_signal_as_intr() {
        unsafe {
            let mut sa: libc::sigaction = std::mem::zeroed();
            sa.sa_sigaction = nop_sigusr1 as *const () as libc::sighandler_t;
            sa.sa_flags = 0;
            libc::sigemptyset(&mut sa.sa_mask);
            libc::sigaction(libc::SIGUSR1, &sa, std::ptr::null_mut());
        }
        let lock = ThreadLock::default();
        assert_eq!(lock.acquire_timed(0, true), RPY_LOCK_ACQUIRED);
        let target = unsafe { libc::pthread_self() as usize };
        let killer = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(200));
            unsafe {
                libc::pthread_kill(target as libc::pthread_t, libc::SIGUSR1);
            }
        });
        let start = std::time::Instant::now();
        let result = lock.acquire_timed(5_000_000, true);
        let elapsed = start.elapsed();
        assert_eq!(result, RPY_LOCK_INTR);
        assert!(elapsed < std::time::Duration::from_secs(3));
        killer.join().unwrap();
        assert_eq!(lock.release(), 0);
        assert_eq!(lock.release(), -1);
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/majit_rlib__rthread.rs"
    ));
}
