# Phase C — C extensions and foreign libraries

Decision for [#376](https://github.com/pyre-lang/pyre/issues/376) under
[the charter](design.md) §5. The issue originally targeted 3.14. The
[stdlib pin](../lib-python/stdlib-version.txt) now sets the observable
contract to CPython **3.15t**. PyPy supplies the implementation shape.

## Choose by what the library exposes

| What the caller has | Route | Benefit and cost |
|---|---|---|
| Extension source using Python.h | Keep [cpyext](docs/cpyext.md) as the provisional compatibility path. Rebuild against [pyre's headers](../include/pyre3.15t/). | Preserves existing C API code. Mirror identity, borrowed references and cycles impose continuing implementation and call costs. Stock CPython wheels have no binary compatibility guarantee. |
| Extension authors who need Python objects and can target a handle API | Support HPy (PyNI) in parallel. Start with the universal ABI. | An opaque handle lets GC move its referent. Authors must port their code and manage handle lifetimes. Adoption determines the return on API coverage. |
| New bindings to a library with a C ABI | Prefer CFFI through the existing `_cffi_backend`. | A bulk call can share native storage and avoid per-object mirrors. Signatures, buffer lifetimes and callback ownership still need binding code. CFFI alone cannot load a Python.h extension. |

Schedule each route independently. Requiring an HPy port first would strand
existing extensions. Routing all new bindings through cpyext would impose
its object protocol even on a library that only consumes bytes. Keep the
rctypes translation experiment outside the roadmap (§3.5).

Today [native pyrex](pyrex/Cargo.toml) enables `cpyext` and `pyre-module`
by default. The latter owns [the CFFI backend](pyre-module/src/module/_cffi_backend/).
HPy remains a target. PyPy's owners are
[cpyext](../pypy/module/cpyext/), [_hpy_universal](../pypy/module/_hpy_universal/)
and [_cffi_backend](../pypy/module/_cffi_backend/). All three import on the
PyPy oracle. The contracts below are requirements for rollout.

## Boundary contracts

**Common rule.** Before a call that can collect or re-enter Python, publish
live references to the collector. Reload forwarded references on return,
including exceptional returns. A root keeps an object alive but gives C no
address guarantee. Expose native storage, a handle, or an explicitly
nonmoving export for the entire documented lifetime. A synchronous call's
return cannot end an asynchronous export.

Thread attachment and GIL ownership are separate. A blocking call that
leaves Python must publish roots before detaching from collection
coordination. A callback, including one on a foreign thread, must attach
to the owning interpreter before resolving handles, establish exception
state and restore the previous attachment on every exit. Never hold a
registry lock across user code or a finalizer. Keep these transitions in
the runtime boundary (§3.3).

### cpyext

* Keep the C mirror fixed. Forward its `ob_pyre_link` through the rawrefcount
  protocol while externally owned. Trace C edges through `tp_traverse` and
  clear unreachable cycles through `tp_clear`. Test last-reference release
  racing collection and reentrant destruction. A stable mirror does not
  stabilize an interior pointer. Preserve the current refusal of writable
  interpreter snapshots until a coherent live export is possible.
* Acquire a strong reference while the container entry is protected
  (`PyList_GetItemRef` is the model). A later increment of a borrowed result
  can race removal. Borrow only under the API's lifetime guarantee, with
  caller synchronization for mutable owners. Audit direct field and array
  access separately. Atomic refcounts alone cannot protect those accesses.
* Honor the extension's GIL declaration and the interpreter's selected mode.
  In automatic mode a GIL-requiring extension needs the 3.15t transition
  for the importing interpreter. See
  [test_from_modexport_gil_used](../lib-python/3/test/test_import/__init__.py).
  Treat absent declarations conservatively. Keep explicitly forced no-GIL
  distinct and report GIL-dependent code outside the parallel support claim.
  A `Py_MOD_GIL_NOT_USED` declaration is the author's assertion. It cannot
  make the bridge thread-safe. Today `create_module_from_def_like` in
  [modsupport.rs](pyre-interpreter/src/cpyext/modsupport.rs) checks repeated
  `Py_mod_gil` slots. Verify effective mode, module state isolation and
  concurrent initialization separately before claiming parallel imports.

### HPy (PyNI)

Follow PyPy's `HandleManager` and `HPyField_Store` / `HPyField_Load`.
Root live handles in their owning context. Borrow arguments for the call,
duplicate for independent ownership and close owned temporaries on success
and error. Use traced fields for object edges and registered globals for
persistent roots. Apply the collector's write barrier on stores. A field
must die with its owner or cycles become permanent roots.

Synchronize shared handle allocation, lookup and close. Acquire a live
reference before releasing lookup protection. Transfer across threads only
via a supported shared owner and an attached context. Exercise debug
handles for leaks, stale use and double close. An extension using CPython
interop also inherits the cpyext constraints.

### CFFI

Keep the cdata owner and argument storage alive through `jit_ffi_call`.
For retained pointers require the binding to keep the owner alive until
native release. Use native backing for writable shared buffers. Synchronize
library state according to the library's contract, including when two
Python threads enter it concurrently.

Today [hide_reveal.rs](pyre-module/src/module/_cffi_backend/hide_reveal.rs)
casts handle and callback owners to addresses. Before allowing those owners
to move, use PyPy's [HideRevealRWeakList](../pypy/module/_cffi_backend/hide_reveal.py)
for movable storage. Reserve `HideRevealCast` for guaranteed nonmoving
storage. Weak tokens do not retain their owners. Keep callbacks alive until
unregistered and all in-flight invocations have returned. Test a callback
that allocates, raises and re-enters on a foreign thread during collection.

## Rollout and reasons to reconsider

1. **Establish baselines now.** Phase B import and exception support suffices
   for interpreter-only probes. Build a small extension per available route,
   check identity, errors and cleanup, and record unsupported operations.
   Start HPy with load, call, duplicate and close independently of cpyext
   coverage. Run with the GIL enabled and disabled from the first probe.
2. **Qualify each route for movement and concurrency.** Require Phase A
   root publication and resume correctness plus Phase B thread attachment,
   module state and buffer lifetimes for the exercised path. Force nursery
   movement across calls and callbacks, verify actual relocation, then
   collect cycles after release. Race shared-owner mutation and parallel
   imports. A stale pointer, leak, lost exception or deadlock blocks that
   route. Dependence on permanent heap pinning or global serialization
   invalidates its proposed ownership model.
3. **Measure before widening support.** Once Phase A can trace and resume
   the workload in the tested mode, keep opaque native calls residual.
   Preserve exceptions and invalidate affected heap facts on re-entry.
   Compare a scalar loop with one bulk call over the same data, then run a
   real binding workload. Record calls, allocations, guard exits and elapsed
   time against interpreter-only execution and PyPy where available.
   Label interpreter-only no-GIL runs explicitly. If boundary cost dominates
   even after batching, revisit marshalling and the route recommendation.
   If representative packages require unsupported layout access, narrow
   cpyext claims. If authors cannot ship universal builds, prioritize HPy
   coverage by actual port demand. If a C library needs Python object
   semantics throughout, move that binding to an object API.
