//! RPython `rpython/tool/leakfinder.py`: track allocations to detect memory
//! leaks. Used for `lltype.malloc(flavor='raw')`.

use std::any::Any;
use std::backtrace::Backtrace;
use std::fmt::Display;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, LazyLock};

use indexmap::IndexMap;
use parking_lot::Mutex;

/// The object operations the tracker uses: `id(obj)`, `==` and `str`.
pub trait Tracked: Any + Display + Send + Sync {
    /// `id(obj)`.
    fn id(&self) -> usize;

    /// `self == other`; objects of different types are not equal.
    fn eq_object(&self, other: &dyn Tracked) -> bool;
}

/// Any object behind an [`Arc`]: `id` is the address of the allocation.
impl<T: PartialEq + Display + Send + Sync + 'static> Tracked for Arc<T> {
    fn id(&self) -> usize {
        Arc::as_ptr(self).addr()
    }

    fn eq_object(&self, other: &dyn Tracked) -> bool {
        (other as &dyn Any).downcast_ref::<Self>() == Some(self)
    }
}

impl std::fmt::Debug for dyn Tracked {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "<{self}>")
    }
}

/// `ALLOCATED`: `id(obj) -> (obj, traceback)`.
pub type Allocated = IndexMap<usize, (Arc<dyn Tracked>, String)>;

#[derive(Default)]
struct State {
    track_allocations: bool,
    allocated: Allocated,
}

/// `TRACK_ALLOCATIONS` and `ALLOCATED`. No operation of a tracked object, its
/// drop included, runs under the lock: it may use the tracker itself.
static STATE: LazyLock<Mutex<State>> = LazyLock::new(Mutex::default);

/// RPython `class MallocMismatch(Exception)`.
#[derive(Debug)]
pub struct MallocMismatch(pub Allocated);

impl std::fmt::Display for MallocMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut by_traceback: IndexMap<String, Vec<&dyn Tracked>> = IndexMap::new();
        for (obj, traceback) in self.0.values() {
            let mut lines: Vec<&str> = traceback.lines().collect();
            if lines.len() > 8 {
                lines.drain(..lines.len() - 6);
                lines.insert(0, "    ...");
            }
            by_traceback
                .entry(lines.join("\n"))
                .or_default()
                .push(&**obj);
        }
        writeln!(f, "{{")?;
        for (traceback, objs) in by_traceback {
            writeln!(f)?;
            for obj in objs {
                writeln!(f, "{obj}:")?;
            }
            writeln!(f, "{traceback}")?;
        }
        write!(f, "}}")
    }
}

impl std::error::Error for MallocMismatch {}

/// RPython `start_tracking_allocations()`.
pub fn start_tracking_allocations() -> Option<Allocated> {
    let (nested, allocated) = {
        let mut state = STATE.lock();
        let nested = std::mem::replace(&mut state.track_allocations, true);
        (nested, std::mem::take(&mut state.allocated))
    };
    // A nested start returns the outer allocations.
    nested.then_some(allocated)
}

/// `gc.collect`, the default `do_collection`: reference counting leaves the
/// host nothing to collect.
pub fn gc_collect() {}

/// RPython `stop_tracking_allocations(check, prev=None,
/// do_collection=gc.collect)`.
pub fn stop_tracking_allocations(
    check: bool,
    prev: Option<Allocated>,
    mut do_collection: impl FnMut(),
) -> Result<Allocated, MallocMismatch> {
    assert!(STATE.lock().track_allocations);
    for _ in 0..5 {
        if STATE.lock().allocated.is_empty() {
            break;
        }
        // The lock is free here: a collection may call `remember_free`.
        do_collection();
    }
    let result = {
        let mut state = STATE.lock();
        state.track_allocations = prev.is_some();
        std::mem::replace(&mut state.allocated, prev.unwrap_or_default())
    };
    if check && !result.is_empty() {
        return Err(MallocMismatch(result));
    }
    Ok(result)
}

/// `traceback.print_stack(sys._getframe(framedepth), limit=10)` in
/// [`remember_malloc`]: the ten innermost frames from the selected one up,
/// the outermost first.
fn print_stack(framedepth: usize) -> String {
    let backtrace = Backtrace::force_capture().to_string();
    // `Backtrace` prints `N: function` with an optional `at file:line` line
    // below, the innermost frame first.
    let mut frames: Vec<String> = Vec::new();
    for line in backtrace.lines().map(str::trim) {
        match line.split_once(": ") {
            Some((n, function)) if n.parse::<usize>().is_ok() => {
                frames.push(format!("  in {function}"));
            }
            _ => {
                if let Some(frame) = frames.last_mut() {
                    frame.push_str("\n    ");
                    frame.push_str(line);
                }
            }
        }
    }
    // Depth 0 is `remember_malloc` itself. Its name has no module path when
    // it comes from the debug info.
    let first = frames
        .iter()
        .position(|frame| frame.contains("remember_malloc"))
        .map_or(0, |current| current + framedepth);
    let mut frames: Vec<String> = frames.into_iter().skip(first).take(10).collect();
    frames.reverse();
    frames.join("\n")
}

/// RPython `remember_malloc(obj, framedepth=1)`. `framedepth` 1 is the
/// caller of this function.
#[inline(never)]
pub fn remember_malloc<T: Tracked + Clone>(obj: &T, framedepth: usize) {
    if STATE.lock().track_allocations {
        let traceback = print_stack(framedepth);
        let (key, obj) = (obj.id(), Arc::new(obj.clone()));
        let replaced = STATE.lock().allocated.insert(key, (obj, traceback));
        drop(replaced);
    }
}

/// RPython `remember_free(obj)`.
pub fn remember_free(obj: &impl Tracked) -> Result<(), String> {
    if !STATE.lock().track_allocations {
        return Ok(());
    }
    let key = obj.id();
    let removed = STATE.lock().allocated.shift_remove(&key);
    if removed.is_some() {
        return Ok(());
    }
    // The object may be freed through a different wrapper of the same
    // allocation than the one that was remembered.
    let items: Vec<(usize, Arc<dyn Tracked>)> = {
        let state = STATE.lock();
        let items = state.allocated.iter();
        items.map(|(key, (o, _))| (*key, o.clone())).collect()
    };
    for (key, o) in items {
        // Comparing against an already-freed container raises: no match.
        if catch_unwind(AssertUnwindSafe(|| o.eq_object(obj))).unwrap_or(false) {
            let removed = STATE.lock().allocated.shift_remove(&key);
            drop(removed);
            return Ok(());
        }
    }
    Err(format!("KeyError: {obj}"))
}
