//! RPython `rpython/tool/leakfinder.py`: track allocations to detect memory
//! leaks. Used for `lltype.malloc(flavor='raw')`.

use std::backtrace::Backtrace;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::LazyLock;

use indexmap::IndexMap;
use parking_lot::Mutex;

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

/// `TRACK_ALLOCATIONS` and `ALLOCATED`.
static STATE: LazyLock<Mutex<State>> = LazyLock::new(Mutex::default);

/// RPython `class MallocMismatch(Exception)`.
#[derive(Debug)]
pub struct MallocMismatch(pub Allocated);

impl std::fmt::Display for MallocMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut by_traceback: IndexMap<String, Vec<&_ptr_obj>> = IndexMap::new();
        for (obj, traceback) in self.0.values() {
            let mut lines: Vec<&str> = traceback.lines().collect();
            if lines.len() > 8 {
                lines.drain(..lines.len() - 6);
                lines.insert(0, "    ...");
            }
            by_traceback.entry(lines.join("\n")).or_default().push(obj);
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
    let mut state = STATE.lock();
    let allocated = std::mem::take(&mut state.allocated);
    // A nested start returns the outer allocations.
    std::mem::replace(&mut state.track_allocations, true).then_some(allocated)
}

/// RPython `stop_tracking_allocations(check, prev=None)`. There is no host
/// garbage collector to run before the check.
pub fn stop_tracking_allocations(
    check: bool,
    prev: Option<Allocated>,
) -> Result<Allocated, MallocMismatch> {
    let result = {
        let mut state = STATE.lock();
        assert!(state.track_allocations);
        state.track_allocations = prev.is_some();
        std::mem::replace(&mut state.allocated, prev.unwrap_or_default())
    };
    if check && !result.is_empty() {
        return Err(MallocMismatch(result));
    }
    Ok(result)
}

/// `traceback.print_stack(sys._getframe(framedepth), limit=10)`: the ten
/// innermost frames from the caller of `malloc` up, the outermost first.
fn print_stack() -> String {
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
    let is_malloc = |frame: &String| frame.contains("::lltype::malloc");
    let framedepth = frames.iter().position(is_malloc).map_or(0, |first| {
        first + frames[first..].iter().take_while(|f| is_malloc(f)).count()
    });
    let mut frames: Vec<String> = frames.drain(framedepth..).take(10).collect();
    frames.reverse();
    frames.join("\n")
}

/// RPython `remember_malloc(obj, framedepth=1)`.
pub fn remember_malloc(obj: &_ptr_obj) {
    let mut state = STATE.lock();
    if state.track_allocations {
        state
            .allocated
            .insert(id(obj), (obj.clone(), print_stack()));
    }
}

/// RPython `remember_free(obj)`.
pub fn remember_free(obj: &_ptr_obj) -> Result<(), String> {
    let mut state = STATE.lock();
    if !state.track_allocations || state.allocated.shift_remove(&id(obj)).is_some() {
        return Ok(());
    }
    // The object may be freed through a different wrapper of the same
    // allocation than the one that was remembered.
    let key = state.allocated.iter().find_map(|(key, (o, _))| {
        // Comparing against an already-freed container raises: no match.
        catch_unwind(AssertUnwindSafe(|| o == obj))
            .unwrap_or(false)
            .then_some(*key)
    });
    match key {
        Some(key) => {
            state.allocated.shift_remove(&key);
            Ok(())
        }
        None => Err(format!("KeyError: {obj:?}")),
    }
}
