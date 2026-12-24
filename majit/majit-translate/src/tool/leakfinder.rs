//! RPython `rpython/tool/leakfinder.py`: track allocations to detect memory
//! leaks. Used for `lltype.malloc(flavor='raw')`.

use std::backtrace::Backtrace;
use std::cell::RefCell;

use indexmap::IndexMap;

use crate::translator::rtyper::lltypesystem::lltype::_ptr_obj;

/// `id(obj)` of a container `lltype.malloc` returned.
fn id(obj: &_ptr_obj) -> usize {
    match obj {
        _ptr_obj::Struct(s) => s.identity(),
        _ptr_obj::Array(a) => a.identity(),
        _ptr_obj::Opaque(o) => o.identity(),
        other => panic!("{other:?} is not a malloc'ed container"),
    }
}

/// `ALLOCATED`: `id(obj) -> (obj, traceback)`.
pub type Allocated = IndexMap<usize, (_ptr_obj, String)>;

#[derive(Default)]
struct State {
    track_allocations: bool,
    allocated: Allocated,
}

thread_local! {
    /// `TRACK_ALLOCATIONS` and `ALLOCATED`. Only a test run switches the
    /// tracking on, and the test harness runs one test per thread, so the
    /// allocations of a concurrent test are not this one's leaks.
    static STATE: RefCell<State> = RefCell::default();
}

/// RPython `class MallocMismatch(Exception)`.
#[derive(Debug)]
pub struct MallocMismatch(pub Allocated);

impl std::fmt::Display for MallocMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut by_traceback: IndexMap<&str, Vec<&_ptr_obj>> = IndexMap::new();
        for (obj, traceback) in self.0.values() {
            by_traceback.entry(traceback).or_default().push(obj);
        }
        writeln!(f, "{{")?;
        for (traceback, objs) in by_traceback {
            writeln!(f)?;
            for obj in objs {
                writeln!(f, "{obj:?}:")?;
            }
            writeln!(f, "{traceback}")?;
        }
        write!(f, "}}")
    }
}

impl std::error::Error for MallocMismatch {}

/// RPython `start_tracking_allocations()`.
pub fn start_tracking_allocations() -> Option<Allocated> {
    STATE.with_borrow_mut(|state| {
        let allocated = std::mem::take(&mut state.allocated);
        // A nested start returns the outer allocations.
        std::mem::replace(&mut state.track_allocations, true).then_some(allocated)
    })
}

/// RPython `stop_tracking_allocations(check, prev=None)`. There is no host
/// garbage collector to run before the check.
pub fn stop_tracking_allocations(
    check: bool,
    prev: Option<Allocated>,
) -> Result<Allocated, MallocMismatch> {
    let result = STATE.with_borrow_mut(|state| {
        assert!(state.track_allocations);
        state.track_allocations = prev.is_some();
        std::mem::replace(&mut state.allocated, prev.unwrap_or_default())
    });
    if check && !result.is_empty() {
        return Err(MallocMismatch(result));
    }
    Ok(result)
}

/// RPython `remember_malloc(obj, framedepth=1)`.
pub fn remember_malloc(obj: &_ptr_obj) {
    STATE.with_borrow_mut(|state| {
        if state.track_allocations {
            let traceback = Backtrace::force_capture().to_string();
            state.allocated.insert(id(obj), (obj.clone(), traceback));
        }
    });
}

/// RPython `remember_free(obj)`. The container objects keep their identity,
/// so the equality fallback of upstream has nothing to find.
pub fn remember_free(obj: &_ptr_obj) -> Result<(), String> {
    STATE.with_borrow_mut(|state| {
        if state.track_allocations && state.allocated.shift_remove(&id(obj)).is_none() {
            return Err(format!("KeyError: {obj:?}"));
        }
        Ok(())
    })
}
