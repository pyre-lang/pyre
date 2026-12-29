//! Values made of boxes that a compilation shares with the compiled loops.
//!
//! `TargetToken.virtual_state` / `short_preamble`, the trace they were compiled
//! from and a retrace's `partial_trace` / `exported_state` name the same boxes. The reference
//! counts of the boxes are not atomic, so with the GIL disabled only the
//! thread that compiles (`MetaInterp::lock_compilation`) may change them. A
//! value that another thread drops waits for it. Upstream these are GC objects
//! and the collector frees them.

use std::any::Any;
use std::cell::UnsafeCell;
use std::mem::ManuallyDrop;
use std::ops::{Deref, DerefMut};
use std::rc::Rc;

use majit_ir::{CompileArena, InputArgRc, OpRc};
use parking_lot::{Mutex, ReentrantMutex, ReentrantMutexGuard};

/// Held by the thread that compiles with the GIL disabled, see
/// `MetaInterp::lock_compilation`. Taken before the locks of the backend, the
/// memory manager and the cells.
///
/// There is one for the process, as there is one GIL: the holder drops what
/// `RELEASED` has from every `MetaInterpStaticData`.
static COMPILING: CompileLock = CompileLock(UnsafeCell::new(ReentrantMutex::new(())));

struct CompileLock(UnsafeCell<ReentrantMutex<()>>);

// SAFETY: only `ForkGuard::after_fork_child` writes the cell, when there is
// one thread.
unsafe impl Sync for CompileLock {}

impl CompileLock {
    fn mutex(&self) -> &ReentrantMutex<()> {
        // SAFETY: as above.
        unsafe { &*self.0.get() }
    }
}

pub(crate) type CompileGuard = ReentrantMutexGuard<'static, ()>;

/// Whether this thread is the one that compiles. Never with the GIL.
pub(crate) fn this_thread_compiles() -> bool {
    COMPILING.mutex().is_owned_by_current_thread()
}

pub(crate) fn try_start_compiling() -> Option<CompileGuard> {
    let guard = COMPILING.mutex().try_lock()?;
    drop_released();
    Some(guard)
}

/// Wait for the lock. This is a safepoint.
pub(crate) fn start_compiling() -> CompileGuard {
    let guard = {
        let _blocked = majit_gc::gc_sync::before_external_block();
        COMPILING.mutex().lock()
    };
    drop_released();
    guard
}

/// Run `f`, which can run Python code, without the lock. `f` can wait for a
/// thread that compiles. Upstream lets the GIL go there.
pub(crate) fn outside_compilation<R>(f: impl FnOnce() -> R) -> R {
    struct Resume;
    impl Drop for Resume {
        fn drop(&mut self) {
            std::mem::forget(start_compiling());
        }
    }
    let _resume = this_thread_compiles().then(|| {
        // SAFETY: this thread has the lock, once
        // (`MetaInterp::lock_compilation`), and `Resume` takes it again before
        // the guard gives it back.
        unsafe { COMPILING.mutex().force_unlock() };
        Resume
    });
    f()
}

/// Keeps other threads from compiling while this one forks.
///
/// Stopping the world is not enough: a thread that compiles can stop in the
/// middle of it, and the child would wait for that thread forever.
#[must_use]
pub struct ForkGuard(Option<CompileGuard>);

pub fn before_fork() -> ForkGuard {
    ForkGuard(
        majit_gc::rgil::gil_disabled()
            .then(|| try_start_compiling().unwrap_or_else(start_compiling)),
    )
}

impl ForkGuard {
    /// `thread_gil.c rpy_init_mutexes`: the child gets a new lock. The
    /// inherited one can name waiting threads that are gone.
    ///
    /// # Safety
    ///
    /// The caller is the only thread of a forked child.
    pub unsafe fn after_fork_child(self) {
        if let Some(guard) = self.0 {
            std::mem::forget(guard);
            unsafe { COMPILING.0.get().write(ReentrantMutex::new(())) };
        }
    }
}

/// A value another thread may drop.
///
/// A root guard belongs to the thread that made it. `release_thread_roots` has
/// to drop every one the value contains.
pub(crate) trait Release {
    fn release_thread_roots(&mut self) {}
}

impl Release for Vec<OpRc> {}
impl Release for Vec<InputArgRc> {}
impl Release for Rc<CompileArena> {}

pub(crate) struct CompilerOwned<T: Release + 'static>(ManuallyDrop<T>);

struct Released(#[expect(dead_code, reason = "only dropped")] Box<dyn Any>);

// SAFETY: the value gave up what belongs to its thread (`Release`). It is only
// dropped, by the thread that compiles.
unsafe impl Send for Released {}

static RELEASED: Mutex<Vec<Released>> = Mutex::new(Vec::new());

/// Drop the values other threads gave up. The caller is the thread that
/// compiles.
fn drop_released() {
    let released = std::mem::take(&mut *RELEASED.lock());
    drop(released);
}

fn give_up<T: Release + 'static>(mut value: T, gil_disabled: bool) {
    if gil_disabled {
        value.release_thread_roots();
        RELEASED.lock().push(Released(Box::new(value)));
    }
}

impl<T: Release + 'static> CompilerOwned<T> {
    /// For the thread that compiles: the value is an ordinary one again.
    pub(crate) fn into_inner(self) -> T {
        let mut this = ManuallyDrop::new(self);
        // SAFETY: `this` is not dropped, so the value is taken once.
        unsafe { ManuallyDrop::take(&mut this.0) }
    }
}

impl<T: Release + 'static> Drop for CompilerOwned<T> {
    fn drop(&mut self) {
        // SAFETY: the field is not used after `drop`.
        let value = unsafe { ManuallyDrop::take(&mut self.0) };
        give_up(value, majit_gc::rgil::gil_disabled());
    }
}

impl<T: Release + 'static> From<T> for CompilerOwned<T> {
    fn from(value: T) -> Self {
        CompilerOwned(ManuallyDrop::new(value))
    }
}

impl<T: Release + Default + 'static> Default for CompilerOwned<T> {
    fn default() -> Self {
        T::default().into()
    }
}

impl<T: Release + std::fmt::Debug + 'static> std::fmt::Debug for CompilerOwned<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        (**self).fmt(f)
    }
}

impl<T: Release + 'static> Deref for CompilerOwned<T> {
    type Target = T;

    #[inline(always)]
    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T: Release + 'static> DerefMut for CompilerOwned<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Boxes(#[expect(dead_code, reason = "held for its count")] Rc<()>);
    impl Release for Boxes {}

    #[test]
    fn a_value_given_up_without_the_gil_waits_for_the_compiling_thread() {
        let _test_gil = crate::test_gil();
        let count = Rc::new(());
        give_up(Boxes(count.clone()), true);
        assert_eq!(Rc::strong_count(&count), 2);
        drop_released();
        assert_eq!(Rc::strong_count(&count), 1);

        drop(CompilerOwned::from(Boxes(count.clone())));
        assert_eq!(Rc::strong_count(&count), 1);
        drop(CompilerOwned::from(Boxes(count.clone())).into_inner());
        assert_eq!(Rc::strong_count(&count), 1);
    }

    /// A hook that runs outside the compilation can wait for another thread
    /// that compiles.
    #[test]
    fn another_thread_compiles_while_this_one_is_outside_its_compilation() {
        let _test_gil = crate::test_gil();
        let compiling = start_compiling();
        assert!(this_thread_compiles());
        let other = || std::thread::spawn(|| try_start_compiling().is_some());
        assert!(!other().join().unwrap());
        outside_compilation(|| {
            assert!(!this_thread_compiles());
            assert!(other().join().unwrap());
        });
        assert!(this_thread_compiles());
        assert!(!other().join().unwrap());
        drop(compiling);
        assert!(other().join().unwrap());
    }
}
