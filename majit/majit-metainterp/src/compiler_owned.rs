//! Values made of boxes that a compilation shares with the compiled loops.
//!
//! `TargetToken.virtual_state` / `short_preamble`, the trace they were compiled
//! from and a retrace's `partial_trace` / `exported_state` name the same boxes. The reference
//! counts of the boxes are not atomic, so with the GIL disabled only the
//! thread that compiles (`MetaInterp::lock_compilation`) may change them. A
//! value that another thread drops waits for it. Upstream these are GC objects
//! and the collector frees them.

use std::any::Any;
use std::mem::ManuallyDrop;
use std::ops::{Deref, DerefMut};
use std::rc::Rc;

use majit_ir::{CompileArena, InputArgRc, OpRc};
use parking_lot::{Mutex, ReentrantMutex};

/// Held by the thread that compiles with the GIL disabled, see
/// `MetaInterp::lock_compilation`. Taken before the locks of the backend, the
/// memory manager and the cells.
///
/// There is one for the process, as there is one GIL: the holder drops what
/// `RELEASED` has from every `MetaInterpStaticData`.
pub(crate) static COMPILING: ReentrantMutex<()> = ReentrantMutex::new(());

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
pub(crate) fn drop_released() {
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
}
