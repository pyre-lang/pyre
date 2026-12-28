//! Glue for instantiating and executing JIT-emitted trace modules.
//!
//! An emitted trace module imports the host's linear memory (`env.memory`)
//! plus an optional `env.jit_call` trampoline, and exports a `trace`
//! function. Something on the host side must instantiate that module, wire
//! the shared memory and trampoline, and hand back a callable handle.
//!
//! Two host bindings are provided, selected by feature:
//!   * `web` — instantiate via the browser `WebAssembly` API through
//!     wasm-bindgen (`./jit_glue.js`).
//!   * `host-import` — call plain wasm imports that a native embedder
//!     (wasmi / wasmtime) supplies; no JavaScript runtime involved.
//!
//! Both expose the same `compile_module` / `execute` / `free` surface, so
//! the rest of the backend stays binding-agnostic.

use core::sync::atomic::{AtomicU64, Ordering};
use parking_lot::Mutex;
use std::sync::OnceLock;

static JIT_EXECUTE_COUNT: AtomicU64 = AtomicU64::new(0);
static JIT_COMPILE_COUNT: AtomicU64 = AtomicU64::new(0);
static JIT_COMPILE_CACHE_HITS: AtomicU64 = AtomicU64::new(0);

/// Process-global compiled-module cache.  The host function table and linear
/// memory are process-global too, so this has the same owner as the handles it
/// stores (and deliberately is not TLS).  `IndexMap` is used instead of an
/// unordered side table so insertion/teardown diagnostics remain stable.
/// Each entry counts the compilations holding its handle; `free` releases the
/// table slot only when the last of them is freed.
static MODULE_CACHE: OnceLock<Mutex<indexmap::IndexMap<Box<[u8]>, (u32, usize)>>> = OnceLock::new();

#[cfg(all(feature = "web", feature = "host-import"))]
compile_error!("features `web` and `host-import` are mutually exclusive; enable exactly one");

#[cfg(feature = "web")]
mod imports {
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen(raw_module = "./jit_glue.js")]
    unsafe extern "C" {
        pub(super) fn jit_compile_wasm(bytes_ptr: u32, bytes_len: u32) -> u32;
        pub(super) fn jit_replace_wasm(func_id: u32, bytes_ptr: u32, bytes_len: u32) -> u32;
        pub(super) fn jit_execute_wasm(func_id: u32, frame_ptr: u32) -> u32;
        pub(super) fn jit_free_wasm(func_id: u32);
        pub(super) fn jit_has_wide_arithmetic() -> u32;
    }
}

#[cfg(all(feature = "host-import", not(feature = "web")))]
mod imports {
    // Plain wasm imports from the `majit_host` module namespace. A native
    // embedder backs these with its own runtime, e.g. `wasmi::Module::new`
    // + `Instance::new` sharing this module's exported linear memory.
    #[link(wasm_import_module = "majit_host")]
    unsafe extern "C" {
        pub(super) fn jit_compile_wasm(bytes_ptr: u32, bytes_len: u32) -> u32;
        pub(super) fn jit_replace_wasm(func_id: u32, bytes_ptr: u32, bytes_len: u32) -> u32;
        pub(super) fn jit_execute_wasm(func_id: u32, frame_ptr: u32) -> u32;
        pub(super) fn jit_free_wasm(func_id: u32);
        pub(super) fn jit_has_wide_arithmetic() -> u32;
    }
}

#[cfg(not(any(feature = "web", feature = "host-import")))]
mod imports {
    // No host binding selected — compiling on wasm32 without a glue
    // feature. Keep the surface defined so the backend still builds; any
    // actual JIT execution traps.
    const NO_BINDING: &str =
        "wasm backend: no JIT host binding (enable feature \"web\" or \"host-import\")";
    pub(super) unsafe fn jit_compile_wasm(_bytes_ptr: u32, _bytes_len: u32) -> u32 {
        panic!("{NO_BINDING}")
    }
    pub(super) unsafe fn jit_replace_wasm(_func_id: u32, _bytes_ptr: u32, _bytes_len: u32) -> u32 {
        panic!("{NO_BINDING}")
    }
    pub(super) unsafe fn jit_execute_wasm(_func_id: u32, _frame_ptr: u32) -> u32 {
        panic!("{NO_BINDING}")
    }
    pub(super) unsafe fn jit_free_wasm(_func_id: u32) {
        panic!("{NO_BINDING}")
    }
    pub(super) unsafe fn jit_has_wide_arithmetic() -> u32 {
        panic!("{NO_BINDING}")
    }
}

/// Whether the host compiles modules that use the wide-arithmetic proposal.
pub fn has_wide_arithmetic() -> bool {
    #[cfg(feature = "web")]
    {
        imports::jit_has_wide_arithmetic() != 0
    }
    #[cfg(not(feature = "web"))]
    {
        unsafe { imports::jit_has_wide_arithmetic() != 0 }
    }
}

/// Compile a wasm module from bytes, returning a function handle ID.
pub fn compile_module(wasm_bytes: &[u8]) -> u32 {
    let ptr = wasm_bytes.as_ptr() as u32;
    let len = wasm_bytes.len() as u32;
    #[cfg(feature = "web")]
    {
        imports::jit_compile_wasm(ptr, len)
    }
    #[cfg(not(feature = "web"))]
    {
        unsafe { imports::jit_compile_wasm(ptr, len) }
    }
}

/// Compile an encoded trace once per byte-identical module.
///
/// Token-specific immediates intentionally remain part of the key.  Sharing a
/// module whose GUARD_NOT_INVALIDATED address or fail-descriptor base differs
/// would cross-wire token ownership; relocation of those fields can extend
/// this cache later without weakening that invariant.
pub fn compile_module_cached(wasm_bytes: &[u8]) -> u32 {
    let cache = MODULE_CACHE.get_or_init(|| Mutex::new(indexmap::IndexMap::new()));
    if let Some((handle, owners)) = cache.lock().get_mut(wasm_bytes) {
        JIT_COMPILE_CACHE_HITS.fetch_add(1, Ordering::Relaxed);
        *owners += 1;
        return *handle;
    }
    let handle = compile_module(wasm_bytes);
    if handle != 0 {
        JIT_COMPILE_COUNT.fetch_add(1, Ordering::Relaxed);
        cache.lock().insert(wasm_bytes.into(), (handle, 1));
    }
    handle
}

/// Replace the function stored in an existing trace slot, returning the slot
/// the caller now owns.
///
/// Replacements bypass `MODULE_CACHE`: a byte-identical later trace must not
/// inherit this token's table identity, so a replaced slot leaves the cache.
/// A slot another compilation still holds through the cache is not rewritten
/// under it; the caller gets a fresh slot instead and drops its share.
pub fn replace_module(func_id: u32, wasm_bytes: &[u8]) -> u32 {
    if let Some(cache) = MODULE_CACHE.get() {
        let mut cache = cache.lock();
        if let Some(index) = cache.values().position(|&(handle, _)| handle == func_id) {
            let (_, owners) = cache.get_index_mut(index).expect("index from position").1;
            if *owners > 1 {
                *owners -= 1;
                drop(cache);
                return compile_module(wasm_bytes);
            }
            cache.shift_remove_index(index);
        }
    }
    let ptr = wasm_bytes.as_ptr() as u32;
    let len = wasm_bytes.len() as u32;
    #[cfg(feature = "web")]
    {
        imports::jit_replace_wasm(func_id, ptr, len)
    }
    #[cfg(not(feature = "web"))]
    unsafe {
        imports::jit_replace_wasm(func_id, ptr, len)
    }
}

/// Execute a compiled JIT function with the given frame pointer.
pub fn execute(func_id: u32, frame_ptr: u32) -> u32 {
    #[cfg(feature = "web")]
    {
        imports::jit_execute_wasm(func_id, frame_ptr)
    }
    // `host-import`, not `not(feature = "web")`: `imports` has a third arm —
    // neither binding — and the direct call below belongs to this one. The
    // other functions here delegate to `imports::` on both of their arms, so
    // that arm's stubs trap for them without being named; this one bypasses
    // `imports` entirely, and under `not(web)` it would answer "no host
    // binding" with a jump to an arbitrary address instead of the trap.
    #[cfg(feature = "host-import")]
    unsafe {
        JIT_EXECUTE_COUNT.fetch_add(1, Ordering::Relaxed);
        // `func_id` is the shared-table (`__indirect_function_table`, exported as
        // table 0) slot where the host appended this trace. Calling it directly
        // keeps execution inside the guest; the trace is `(i32) -> i32`.
        //
        // Keep the host import referenced on a never-taken path so `wasm-ld` does
        // not garbage-collect it: dropping the import would shift the module's
        // import indices and break JIT-baked indices. `black_box` blocks the
        // optimizer from proving the branch dead.
        if core::hint::black_box(false) {
            return imports::jit_execute_wasm(func_id, frame_ptr);
        }
        let trace: extern "C" fn(u32) -> u32 = core::mem::transmute(func_id as usize);
        trace(frame_ptr)
    }
    #[cfg(not(any(feature = "web", feature = "host-import")))]
    unsafe {
        imports::jit_execute_wasm(func_id, frame_ptr)
    }
}

/// Number of guest-side JIT trace entries.
pub fn jit_execute_count() -> u64 {
    JIT_EXECUTE_COUNT.load(Ordering::Relaxed)
}

pub fn jit_compile_count() -> u64 {
    JIT_COMPILE_COUNT.load(Ordering::Relaxed)
}

pub fn jit_compile_cache_hits() -> u64 {
    JIT_COMPILE_CACHE_HITS.load(Ordering::Relaxed)
}

/// Free a compiled JIT function. `AbstractLLCPU.free_loop_and_bridges`
/// frees the machine-code block; this is that call for a table slot.
pub fn free(func_id: u32) {
    if func_id == 0 {
        return;
    }
    let cache = MODULE_CACHE.get_or_init(|| Mutex::new(indexmap::IndexMap::new()));
    {
        let mut cache = cache.lock();
        if let Some(index) = cache.values().position(|&(handle, _)| handle == func_id) {
            let (_, owners) = cache.get_index_mut(index).expect("index from position").1;
            *owners -= 1;
            if *owners > 0 {
                return;
            }
            cache.shift_remove_index(index);
        }
    }
    #[cfg(feature = "web")]
    {
        imports::jit_free_wasm(func_id)
    }
    #[cfg(not(feature = "web"))]
    {
        unsafe { imports::jit_free_wasm(func_id) }
    }
}
