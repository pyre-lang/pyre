# pyre Rework Program

**Status**: living record, companion to `design.md` (the charter). Where the
charter states what pyre must be, this states where today's code violates it and
what is left to do about it. **Findings are deleted as they close** — the history
of what was once wrong belongs in git, not here. The one exception is *Settled*
below: a closed finding leaves a one-line verdict there only where re-deriving it
is the live risk. Keep this document small enough that it is worth re-reading.

Original audit: branch `pc-map`, 2026-07-05, against the charter's axioms A1–A7
and norms N1–N7. Re-measured 2026-08-08 on `ec-wiring`. Design re-audit
2026-09-21 on `gate` (F5–F21). Re-verified and pruned 2026-12-08 on `perf-exc`
(base `8e6ff074ba5`).

The verdict has not changed shape: **the skeleton is right, the JIT spine and
hot-path execution overhead are where the violations live.** The layer map of
charter §1 is real in the tree and none of the anti-roadmap (§3.5) items have
been rebuilt. Open work comprises structural parity findings **F3, F5–F15, F17–F30**
(F4, F16 closed) and performance parity impediments **P1–P10**: the translator
spine (F5) is the deepest structural dependency, the rooting discipline (F17)
gates F18 and F3's exit test, and P1–P10 capture the concrete hot-path barriers
standing between pyre and PyPy-class performance.

| group | findings | waits on |
|---|---|---|
| GC roots and allocation | F3, F17, F18, F19 | F17 (LLBC analysis is the rooting authority) |
| translator spine | F5, F6, F7, F8, F9, F24 | F5 |
| interpreter ↔ JIT contract | F10, F11, F25, F26, F27 | charter §3.7 |
| majit internals | F12, F13, F14, F15, F28 | — (F13 feeds F12) |
| interpreter & object model | F22, F23, F29 | — (F23 tied to §3.3 / gh#396) |
| threading, backends & platform | F20, F21, F30 | §3.3 decision settled (F20) |
| performance parity | P1–P10 | P1/P5/P7/P8 unblocked; P3/P6 track F5/§3.8 |

---

## Open findings

### F3 — GC roots walked by embedder registries, not GC discipline

**What exists.** `majit-gc/src/shadow_stack.rs` holds two capped global
callback registries (`MAX_EXTRA_ROOT_WALKERS = 8` each): `EXTRA_ROOT_WALKERS`
(4 registered: `walk_interpreter_global_roots`, `walk_parked_exception_roots`
[2 sub-walkers: `walk_jit_exc_value`, `walk_immortal_exception_singleton_roots`],
`walk_immortal_store_roots`, `gcreftracer::gc_table_extra_root_walker`) and
`RESCAN_ROOT_WALKERS` (1 registered: `walk_rescan_tls_exception_roots` for
`BH_LAST_EXC_VALUE`, `GUARD_EXC_VALUE`, `TL_JIT_PENDING_EXCEPTION` during
`rescan_major_nonstack_roots_and_drain`), plus 13 per-mutator
`MutatorExtraArea`s.

**Violates:** A2. **Target:** incminimark's fixed root-storage kinds (shadow
stack, prebuilt-object protocol with traced children, GC-traced JIT frames;
only `gcreftracer` stays GC-internal). **Metric / exit:** shrink
`EXTRA_ROOT_WALKERS` and `RESCAN_ROOT_WALKERS` to zero embedder callbacks and
delete the oldgen-nonmoving concession (F18, gated on F17).

### F5–F21 — design audit (2026-09-21, re-measured 2026-12-08)

Six-axis read-only audit against `rpython/jit`, `rpython/translator` and
`rpython/memory` (originally at `gate` `3ad44d126e9`, re-verified 2026-12-08 at
`8e6ff074ba5`). Charter §3.7 (the runtime codewriter), §3.8 (the fold layer)
and §3.3 (threading) already own their areas and are not repeated here. **[v]**
= every symbol and number in the item was re-derived from the tree on the
re-verification date; an item without it is audit-reported. F16 closed and
moved to *Settled*.

#### Translator spine

- **F5 — the rtyper is a kind oracle, not the spine. [v]** `front/mir.rs` +
  `front/mir/*` emit already-lowered ops into `model::FunctionGraph`; the
  annotator and rtyper run on a `flowspace_adapter` copy and
  `dual_gate_publish_concretetypes` copies back only `getkind(concretetype)`.
  The lowered ops and ll helper graphs are discarded; a Skip
  (`rtyper-skip-subjects.darwin.txt`: **1,800 lines / 1,795 subjects**,
  `linux.txt`: **1,785 / 1,780**, down from 1,916 on 09-23) falls to
  `legacy_annotator` / `legacy_resolve`. Violates A1, N2. Raising the Match
  rate never changes which ops `jtransform` consumes. *Exit:* the front end
  emits high-level `flowspace` graphs, the rtyper-lowered graph is the only
  `jtransform` input, and `model.rs`, `flowspace_adapter.rs`, `cutover.rs`,
  `legacy_*` are deleted. **Deepest dependency: F6, F7, F9 and the §3.7 / §3.8
  convergence sit behind it.** Opname-dispatch "Spine B"
  (`codewriter/jtransform_opname.rs`, `call.rs`) still consumes rtyper-lowered
  graphs in production only for synthesized `ll_*` helpers (`strfind`,
  `list_to_raw`); a `#[cfg(test)]` byte-diff instrument for Match'd general
  graphs (`opname_spine_jitcode_for_two_phase_subject` / `jitcode_byte_diff`,
  `#2646`) has landed.
- **F6 — the front end is a recogniser catalogue with string identity. [v]**
  **76** `.rs` files under `front/` (41 top-level + 35 under `front/mir/`; 62
  non-test), **514** non-test `== "` comparisons in `front/mir*` (**970**
  across non-test `front/**`), types and graph identity as strings
  (`CallPath{segments}`), Charon `monomorphize:false` (with `clause_spec.rs`
  front-end specialization). `CHARON_CORE_INCLUDE` now pulls several
  `core`/`alloc` bodies (`Option`, `Result`, `num`, `Cell`, `Arc`/`Rc`) via
  `--include`, retiring some std desugars, but the recogniser layer remains
  large. *Exit:* object identity for graphs and types; generics specialised by
  the annotator or consumed monomorphised; std lowered through bodies or an
  extregistry.
- **F7 — analyses exist twice. [v]** `backendopt/{graphanalyze,malloc,removenoops,ssa}`
  and `backendopt/inline::collect_called_graphs` are now wired in production,
  but `backendopt/{writeanalyze,canraise,collectanalyze}.rs` and the
  `effectinfo.rs` virtualizable / quasi-immut / random-effects analyzers remain
  unwired from the production prepass — production `codewriter/call.rs` runs 6
  parallel legacy-IR analyzers over `model::FunctionGraph`. `src/inline.rs`,
  `src/model_ssa.rs`, and `src/unsimplify.rs` also duplicate `translator/`
  passes. Collapses with F5.
- **F8 — hints are walls. [v]** Non-comment `#[...dont_look_inside...]`
  attributes in `pyre-interpreter/src` + `pyre-object/src`: **765** (711
  `dont_look_inside`, 51 `_cannot_raise`, 3 `word_enums`; plus 87 in
  `pyre-module/src`), up from 511 on 09-23, against 10 decorators (30 lines) in
  `pypy/interpreter` + `pypy/objspace`; `jit_fnaddr.rs` is **12,521 lines**
  (9,096 non-test), nearly double 09-21's 6.7k. Charter §3.2 already names the
  direction; the metric is this count falling.
- **F9 — three codewriters. [v]** `majit-translate`, `majit-macros/jit_interp`
  (13 of 14 `majit/examples/`), and §3.7's runtime Python-bytecode codewriter;
  about **196** non-test pyre string literals across 29 files inside `majit-translate`
  plus `codeobject_layout.rs` and `profilefunc_family.rs` (N1). Phase E work;
  blocked on F5/F6 for small crates.

#### Interpreter ↔ JIT contract

- **F10 — `JitState` is a marshalling API. [v]** `jit_state.rs` has **94**
  trait items (up from 90), `jitdriver.rs` **21.1k** lines (up from 12.7k);
  `handle_fail`, `maybe_compile_and_run` and resumed-frame building still have
  pyre copies in `pyre-jit/src/eval.rs` / `call_jit.rs`. *Exit:* greens, reds
  and the vable are the whole contract (§3.7's unported `apply_jit` rewrite
  family).
- **F11 — bridge entry decodes differently from the blackhole. [v]**
  `state.rs` `reconstruct_inline_recipe` / `bridge_semantic_maps_at*` vs the
  orthodox `ResumeDataDirectReader`; undecodable recipes degrade to blackhole
  resume (N3). Follows §3.7.

#### majit internals (independent of the above)

- **F12 — two box identities. [v]** `Operand` now outnumbers `OpRef` in
  production `optimizeopt` (**539 vs 1,584** prod; flipped from 3,465 vs 866)
  and `dynasm` (**74 vs 621** prod; flipped from 755 vs 19), while `cranelift`
  (**97 vs 44** prod, 2,501 `OpRef` in tests) and `wasm` (**168 vs 16** prod)
  still lean on `OpRef`; `opref_audit.rs` (2 prod call sites) and the ~805-line
  `assemble_peeled_trace*` remap family remain live. *Exit:* `Operand` end to
  end, `OpRef` an opencoder wire tag.
- **F13 — two recorders, three snapshot stores. [v]** `opencoder.rs::Trace`
  beside the hybrid `recorder.rs::Trace` (two numberings per op) and the 5
  `OptContext` / `Optimizer` `snapshot_*` side tables (plus dual `SnapshotFrame`
  structs in `recorder.rs` and `resume.rs`). Feeds F12.
- **F14 — descrs have five mint channels.** `make_*_descr` calls that bypass
  `gc_cache`, direct `Simple*Descr` construction, the `descr_registry.rs`
  shim, `PyreFieldDescr` and `u32::MAX` sentinels. The per-channel call counts
  published on 09-21 and 12-07 did not reproduce and are withdrawn; recount
  with a stated recipe before citing one. *Exit:* every mint through the
  LLType-keyed cache.
- **F15 — `pyjitpl.rs` / `TraceCtx` file boundaries. [v]** `pyjitpl.rs` is
  38.6k lines (**~19.3k** lines across three `impl MetaInterp` blocks); `TraceCtx` (11.9k lines)
  fuses MetaInterp, History, heapcache.

#### GC (extends F3)

- **F17 — native rooting and write barriers are hand-written. [v]**
  In `pyre/`: `push_roots(` ×**~3.7k**, `pin_root(` ×**~5.2k**,
  `pin_roots(` ×**~1.5k**, `pin!(` / `with_roots!(` ×**~2.5k**, **382**
  `try_gc_write_barrier*(` calls (**685** `*write_barrier*(`), with no native
  auto-inserter. Progress on the baseline gate
  (`majit/gc-root-brackets.baseline.json`): `unbracketed_calls` is now **0** on
  darwin & linux (down from 2,044), leaving **1,032** darwin / **1,050** linux
  `unresolved_collecting_calls` and **2,380** / **2,392**
  `unbracketed_if_host_malloc_collects`. A2. *Decided:* the LLBC call-graph
  analysis is the rooting authority and a hard gate, converging on zero
  unresolved collecting calls (`framework.py gct_direct_call` driven by
  `collectanalyze.py CollectAnalyzer` over `graphanalyze.py GraphAnalyzer`).
  `gc_identityhash` is now resolved (`HOOK_CALL_FAMILIES`);
  `majit_gc::alloc_young_nonmoving_typed` (host `FrameBox` birth) remains
  unresolved in `OPAQUE_COLLECTING_GC_DISPATCH`.
- **F18 — stable / nursery / collecting allocation split. [v]** `gc_hook.rs`
  now carries 6 allocation hooks (`alloc`, `alloc_with_placement`, `stable`,
  `young_nonmoving`, `young_nonmoving_no_collect`, `collecting`). Automatic
  dispatch-loop collection (`gc_interp.rs`) has moved to moving
  `try_gc_minor_with_major_progress`, and `#[pyre_class]` moved off born-old to
  young-nonmoving no-collect, but `do_collect_oldgen_nonmoving` (used for
  post-fork `EXPLICIT_OLDGEN_REQUEST`) and the `alloc_stable` call sites remain
  live and deletable only after F17 lands.
- **F19 — GC type info has several owners. [v]** `build_gc` in
  `pyre-jit/src/eval.rs` migrated off hand `register_type` (now 0 calls) to
  `get_type_id` / a `register_pyre_class` closure, a `linkme` `PYRE_CLASS_DESCRIPTORS`
  completeness oracle, data-driven `pyre-module` registration, and 79 release
  `assert_eq!` drift checks (0 `debug_assert_eq!`). Still open: GC construction
  still lives in the JIT crate (`pyre-jit/src/eval.rs`, N1), explicit
  `type_id = N` ids remain registration-order-sensitive, and metadata still
  spans `gc.types`, `vtable_to_type_id`, `PYRE_CLASS_GC_OFFSETS`,
  `PyreClassDescriptor`, custom tracers, and JIT `SizeDescr`s.

#### Threading and backends

- **F20 — per-thread JIT under the GIL & JIT disabled under `PYRE_GIL=0`. [v]**
  `thread_local! JIT_DRIVER` (`pyre-jit/src/eval.rs`), `METAINTERP_SD`
  (`pyre-jit-trace/src/state.rs`): compiled code and counters are per-thread,
  and `PYRE_GIL=0` (`rgil::gil_disabled()`) forces the JIT off completely.
  *Charter §3.3 ruling (2026-12):* unintended debt — the target is a
  **process-global shared JIT** with free-threading concurrency support and JIT
  enabled under `PYRE_GIL=0`.
- **F21 — backend duty duplication. [v]** Thin backends stay (Settled), but
  `gcmap`, `call_assembler`, `cond_call`, and `redirect_call_assembler` are
  still implemented per backend. Cranelift now has patchable 20-byte RWX guard
  trampolines (`stub.rs::patch_jump_for_descr` + merged recompile
  `MergeSource`), retiring its earlier unpatchable-guard fork, while
  `spill_ref_roots` / `reload_ref_roots` remains a semantic fork to document or
  share.

### F22–F30 — additional structural parity gaps (2026-12-07)

Unintended source-level divergences from PyPy/RPython uncovered in the
2026-12-07 full-tree audit (deliberate Rust/3.15t adaptations are recorded in
charter §3.9 instead).

- **F22 — Ambient `static OBJECT_SPACE` instead of explicit `space` parameter. [v]**
  `pyre-interpreter/src/baseobjspace.rs::OBJECT_SPACE` is a process-wide static
  (with `OBJECT_SPACE_ROOTS` for isolated test spaces) instead of PyPy's
  explicit `space` parameter threaded through interpreter/objspace functions.
  Violates N2. *Exit:* restore explicit `space` parameter threading matching
  PyPy — a signature change across the whole interpreter and object space, so
  it needs its own plan before it is scheduled.
- **F23 — Provisional per-container striped locking in `pyre-object` / `pyre-interpreter`. [v]**
  `pyre-object/src/objlock.rs::LockFamily` (256-stripe `ReentrantMutex` keyed
  on `gc_id`, 13 lock tables declared at their use sites: `LIST_LOCKS`,
  `SET_LOCKS`, `CELL_LOCKS`, `SUBCLASSES_LOCKS`, `EXCEPTION_DICT_LOCKS`,
  `DESCR_DICT_LOCKS`, `FUNCTION_ATTR_LOCKS`, `COUNT_LOCKS`, `INSTANCE_LOCKS`,
  `CODE_CACHE_LOCKS`, `ACTION_FLAG_LOCK`, `BYTESIO_LOCKS`, `DEQUE_LOCKS`)
  backed by `majit-gc/src/critical_section.rs`.
  Violates charter §3.3 (concurrency policy belongs in the aspect layer, not
  inside `pyre-object`) and introduces class-stripe contention and per-access
  pin/`gc_id` overhead once threads start. *Exit:* return concurrency policy to
  `majit-gc` / the aspect layer and retire `objlock.rs`.
- **F24 — Disconnected `TranslationDriver` / `backendopt` / `gctransform` & N1 leaks into `majit-translate`. [v]**
  `pyre-jit-trace/build/prepass.rs` reaches
  `analyze_pipeline_from_module_paths` through
  `analyze_multiple_pipeline_from_llbc_with_modules`, bypassing
  `translator/driver.rs::TranslationDriver`, `translator/backendopt/all.rs`, and `memory/gctransform/framework.rs` (leaving large
  ported layers test-only). `majit-translate/src/codeobject_layout.rs`
  hardcodes `CodeObject` wasm32 offsets and `profilefunc_family.rs` leaks
  Python's `ProfileFunc` slot (N1). Spine-A scaffolding adds 12 extra
  `codewriter/` + 10 extra `rtyper/` modules, inflating `majit-translate/src`
  to **1.02M LOC** vs **66.2k** for RPython's non-test
  `flowspace` + `annotator` + `rtyper` + `translator` + `jit/codewriter` (~15×). Collapses with F5/F9.
- **F25 — Incomplete `pypyjit` app-level module. [v]**
  `pyre-interpreter/src/module/pypyjit/mod.rs` exposes only `set_param` vs 19
  live `interpleveldefs` + `defaults` in `pypy/module/pypyjit/moduledef.py`
  (missing `hooks.py` / `JitHookInterface`, `interp_resop.py`,
  `get_stats_snapshot`, `get_jitcell_at_key`, `releaseall`,
  `trace_next_iteration`, etc.). The portal hooks themselves are ported:
  `get_location`, `should_unroll_one_iteration` and
  `_get_adapted_tick_counter` live in `pyre-jit/src/eval.rs`.
- **F26 — Three tracing-time frame structs vs upstream's single `MIFrame`. [v]**
  Pyre carries (a) `majit-metainterp/src/pyjitpl/frame.rs::MIFrame` (unused by
  pyre's FBW walker, maintained for `#[jit_interp]` examples), (b)
  `pyre-jit-trace/src/state.rs::MIFrame`, and (c)
  `pyre-jit-trace/src/jitcode_dispatch/frame_state.rs::WalkFrameStateData`.
  Converges with §3.7 and F9.
- **F27 — Manual `force_frame` & out-of-band `_virtualizable_`. [v]**
  `pyre-interpreter/src/executioncontext.rs` calls manual `force_frame` /
  `force_frame_before_locals_read`, and `_virtualizable_` lives out-of-band in
  `pyre-jit-trace/src/virtualizable_spec.rs` instead of rtyper-injected
  `jit_force_virtualizable` (`rclass.py`).
- **F28 — Residual `majit-metainterp` / `majit-backend` side tables, `HashMap`s & TLS. [v]**
  `OptHeapData::{unescaped, heapc_deps}` (`optimizeopt/heap.rs`) sit off-box
  instead of on `RefFrontendOp`; production `HashMap`s remain in
  `majit-backend-wasm/src/{codegen,lib}.rs` (30 non-test tokens),
  `optimizeopt/intbounds.rs` (`last_printed_repr_memo`, diagnostic-only), and
  `majit-ir/src/descr.rs`; about 41 production `thread_local!` blocks remain
  across `majit-*` (including
  `TEST_RESIDUAL_TARGET_SIGS` in `majit-backend-wasm/src/lib.rs` outside
  `#[cfg(test)]`).
- **F29 — Object-space & `cpyext` parity gaps. [v]**
  `Layout::dict_data_slot` stand-in (`typeobject.rs`; the legacy
  `DictStorage` type is gone and only stale comments name it); missing `jsondict`
  strategy and `_pickle_support` (frame/generator/cell pickling);
  `w_complex_new` (`complexobject.rs`) leaks via unmanaged `lltype::malloc_typed`;
  provisional `cpyext` (`pyre/docs/cpyext.md`) is missing `CPythonListStrategy`
  (`PySequence_Fast_ITEMS`), keeps a leaked address-keyed `PyType_FromSpec`
  side table (`TypeSideTable`), is macOS/Linux-only, and stays off by default until `_testsinglephase` /
  `_testmultiphase` build.
- **F30 — Wasm `nbody` float tolerance (`wasm_float_tol=True`). [v]**
  `pyre/check.py` enables a float tolerance on wasm `nbody`, violating A4
  ("bit-exact — no float tolerances"). Root-cause the FMA/rounding divergence
  and delete the tolerance.

---

## Performance parity gaps (P1–P10, audited 2026-12-07)

Concrete runtime, object-layout, GC, optimizer, and codegen bottlenecks
impeding PyPy-class performance across native (`dynasm`, `cranelift`) and
`wasm` targets (on top of the architectural debt in F3–F30).

- **P1 — `w_int_gc_alloc` & `w_float_gc_alloc` are `#[dont_look_inside]`. [v]**
  (`pyre-object/src/intobject.rs`, `floatobject.rs`). Because `PYRE_GC_INTERP`
  defaults ON, every traced helper calling `w_int_new` / `w_float_new` takes
  the opaque `#[dont_look_inside]` GC-alloc arm instead of `new_with_vtable` +
  `setfield_gc`, defeating `OptVirtualize` allocation removal for ints and
  floats across the traced interpreter. The attributes are a recorded
  lowering gap, not an oversight: the comments at both sites name the wasm
  offset-0 store / `fuse_boxing_alloc` shape and a `truediv` sub-walk that
  hung when the body was looked inside. *Exit:* fix that lowering (AGENTS.md
  "a descent wall is a lowering gap") so both paths record as
  `new_with_vtable` + `setfield_gc` and `OptVirtualize` eliminates
  non-escaping int/float boxes.
- **P2 — Core object size bloat vs PyPy (including `PyObject.w_class`). [v]**
  Sizes below are GC header (8 B) plus payload.
  - `PyObject.w_class` (`pyre-object/src/pyobject.rs`): adds **+8 B** and an
    extra GC-traced pointer edge + allocation store to **every** heap object
    (`W_IntObject`/`W_FloatObject`: **32 B vs PyPy 24 B**, +33% nursery burn;
    upstream ints/floats carry zero GC pointers). *Hypothesis, not a ruling:*
    the field can go, with the class derived from `ob_type` (builtins) /
    `mapdict` `Terminator.w_cls` (user instances/subclasses) as in PyPy's
    16 B header. `pyre-object/src/pyobject.rs` documents why it was added
    (`__class__ =` mutability and `classmethod_retag_descriptor`), but nothing
    in the tree measures it against PyPy's header layout, and the JIT reads it
    today (`PyObject.w_class` field descrs in `pyre-jit-trace/src/descr.rs`,
    ~170 `.w_class` hits across `pyre-jit*` / `majit*`), so the first step is
    that census plus a 3.15t observability and benchmark check before removal.
  - `W_ListObject` (`pyre-object/src/listobject.rs`): **112 B vs PyPy 32 B**
    (**3.5×**; `W_ListObjectUser` 128 B) because the strategy tag, `items` and
    four typed arrays are embedded inline instead of PyPy's single erased `lstorage` pointer.
  - `W_UnicodeObject` (**64 B vs PyPy 40 B** — duplicates `byte_len`/`hash`
    already in `STR`), `W_DictObject` (**56 B vs 32 B** — `w_class`,
    `keys_version`, `clear_gen`), `W_TupleObject` (**40 B vs 24 B**).
- **P3 — ~40 missing auxiliary `JitDriver`s vs PyPy. [v]**
  Pyre wires only **4** drivers (`pypyjit`, `unpackiterable`,
  `generatorentry`, `tuple_hash`) vs 44 non-test, non-micronumpy `JitDriver(`
  sites in `pypy/`
  (`str.join`, `list` extend/repr/eq/sort-key/find-or-count, `dict`
  eq/update, `set` intersect/update, `bytes`, `tuple.contains`,
  `descroperation.contains`, `min`/`max`/`filter`, `_sre` sub/split, `deque`
  find/extend, `array`, `_pickle`, `itertools.islice`, `_cffi_backend`). Loops
  inside all of these execute un-JITted in pyre while PyPy JIT-compiles them.
- **P4 — Interpreter call/frame, dispatch, and exception hot-path overhead. [v]**
  *Closed:* `OwnerRootGuard` (`majit-gc/src/shadow_stack.rs`) now uses a
  single no-destructor TLS `OwnerRootsTable` pointer with direct LIFO
  tail-pop (1 TLS lookup on `new`, 0 on `get`/`set`/`Drop`, 0 `RefCell`
  borrows, no `free.retain()` on LIFO pop).
  *Kept (load-bearing):* the `FrameBox::new_placed` payload zero-fill is
  `gct_zero_gc_pointers_inside` (`framework.py`; the nursery is not
  cleared, and a collection reached before `ptr::write` traces the
  frame), and the post-alloc `pin_roots` + `frame_root.get` reload is
  the `push_roots`/`pop_roots` around a moving malloc (`shadowstack.py`);
  removing them crashed `stop_iteration_mro_consumers.py` (nursery poison
  in `PyFrame.w_class`). `POLL_TICKER` stays one counter shared by every
  thread, as the object space's single `space.actionflag` ticker is
  (`executioncontext.py` `ActionFlag`, created in `baseobjspace.py`
  `ObjSpace.__init__`); a per-thread `Cell<i32>` measured 1.000x
  instructions.
  *Remaining:*
  - `FrameBox::new_placed` (`pyre-interpreter/src/pyframe.rs`): still pays
    the 104 B zero-fill and `pin_roots` (load-bearing), plus `push_roots`,
    8-slot `publish` + `normalize`, indirect `try_gc_alloc_collecting`,
    indirect `try_gc_write_barrier_managed`, and 8 TLS `get()`s.
  - `eval_loop` (`eval.rs`): `EvalActivationGuard` calls the
    `#[dont_look_inside]` `note_eval_activation_enter` / `_exit` (a TLS bump,
    plus an `Acquire` load of `EXPLICIT_OLDGEN_REQUEST` on exit) on every
    frame entry/exit.
  - `make_pyerror` (`error.rs`): `#[dont_look_inside]`, heap-copies message
    into `Wtf8Buf` then allocates a second GC `STR`; `exception_object_matches_stop_iteration`
    is also `#[dont_look_inside]`.
- **P5 — GC write-barrier, `try_rawmalloc_block`, and interpreter-alloc overhead. [v]**
  *Closed:* `MiniMarkGC::do_write_barrier_card` (`collector.rs`) now checks
  null and `is_in_nursery` before paying `is_managed_heap_object`, and checks
  `GCFLAG_TRACK_YOUNG_PTRS` after ownership validation
  (`incminimark.py write_barrier_from_array`, matching `do_write_barrier`). `majit-gc` publishes the singleton's frozen
  `type_info_group` (`gctypelayout.py`) on `PUBLISHED_BUMP`, so
  `try_alloc_nursery_fast_inline` / `alloc_*nursery_typed*` /
  `alloc_nursery_collecting_typed` and `pyre-object` (`try_gc_alloc`,
  `try_gc_alloc_with_placement`, `try_gc_alloc_collecting` when armed via
  `register_gc_alloc*_hook_direct`) take the lock-free `malloc_fast` bump
  without crossing an indirect `global_hook!` trampoline or `gc_op` mutex
  for fast types.
  *Remaining:*
  - `try_gc_write_barrier_from_array` and `try_gc_write_barrier` (`gc_hook.rs`)
    still cross the `gc_hook` boundary (`try_gc_owns_object` + indirect
    `global_hook!` when non-nursery) for unowned bootstrap/test addresses;
    `try_gc_write_barrier_managed` already checks `TRACK_YOUNG_PTRS` inline.
  - `#[pyre_class]` (`pyre-macros`) and dict storage boxes (`gc_storage.rs`)
    route through `alloc_young_nonmoving_typed` → `OldGen::try_rawmalloc_block`
    (`oldgen.rs`), paying `std::alloc::alloc` + **`AddressSet::insert` on every
    birth** and per-object `AddressSet::remove` + `dealloc` at minor GC instead
    of O(1) nursery bump/reset.
  - `w_int_gc_alloc`/`w_float_gc_alloc` use no-collect allocs and
    `at_outermost_activation()` (`EVAL_NESTING <= 2`) disables interpreter
    minor GC at Python call depth ≥ 3, spilling allocations straight to oldgen.
  - Hybrid-heap `is_managed_heap_object` checks (`collector.rs`) and per-pin
    `normalize_published_slot` atomics (`gc_roots.rs`) tax every native op.
- **P6 — 100×–1420× OOP / descriptor / slice / closure cliffs & 102 `bh_*` residuals. [v]**
  `pyre/bench/synth/` ceilings expose severe real-world cliffs where loops
  compile yet hit opaque `bh_*` residuals (`EffectInfo::MOST_GENERAL`,
  flushing `OptHeap` and forcing live virtuals): `inline_callee_constructs_object`
  (**1420×** — `TypeCallNew` falls back to `bh_type_call_new_tail`, defeating
  object virtualization), `getattribute_override_no_bind` (**710×**),
  `import_name` (**460×**), `binary_slice_index` (**370×**),
  `property_protocol_hot` (**365×**), `classmethod_protocol_hot` (**295×**),
  `attr_instance_shadows_class` (**265×**), `attr_store_cache` (**130×**),
  `calls_closures` (**109×**). 102 `pub extern "C" fn bh_*` helpers remain in
  `pyre/` (83 of them in `pyre-jit/src/call_jit.rs`).
- **P7 — `dynasm` AArch64 remaining codegen deficits. [v]**
  *Closed:* AArch64 `build_failure_recoveries` (`failure_recovery_code[4]`
  skipping VFP saves on integer-only guards + sharing `_call_footer` /
  exception staging across stubs), `stp`/`ldp` paired saves/restores in
  `push_all_regs_to_jitframe_raw` / `pop_all_regs_from_jitframe_raw`, and
  x86_64 fast-path duplicate `load_threadlocal_base_to_scratch` removal
  (`genop_call_malloc_nursery`, `malloc_cond_varsize_frame`,
  `malloc_cond_varsize`) + direct `call =>entry_label` for self-recursive
  `CALL_ASSEMBLER`.
  *Remaining on AArch64 (`majit-backend-dynasm/src/aarch64/`):* (a) no
  `RegisterHints` pre-pass (upstream `rpython/jit/backend/aarch64/` is also
  missing `reghint.py`, losing caller-save blocking across C calls such as
  `pow` in `nbody`); (b) no `flush_loop` loop-header alignment; (c) 3–6-insn
  `emit_guard_no_exception_check` and repeated `ldr [sp, #SAVED_THREADLOCAL_OFS]`
  per nursery alloc.
- **P8 — Per-entry & per-guard-exit host marshalling overhead. [v]**
  *Closed:*
  - `execute_assembler` (`pyre-jit/src/eval.rs`) now calls
    `try_gc_write_barrier_managed` directly on the `PyFrame` (`GcFramePrefix`)
    and `FixedObjectArray` instead of `try_gc_owns_object` ×2 +
    `try_gc_write_barrier` ×2.
  - `JitDriver::run_compiled_detailed_with_bridge_token`
    (`majit-metainterp/src/jitdriver.rs`) now builds `live_meta` lazily via
    `JitState::sync_virtualizable_before_jit_without_meta` (skipping
    `PyreJitState::build_meta` / `concrete_slot_types` on warmed compiled
    entries), calls `run_compiled_with_token_on_driver`
    (`consume_executed_frame`, eliminating the unused `decode_exit_slots` copy
    on guard exits), reads `GUARD_VALUE` counter operands off `deadframe`
    (`must_compile_with_owning_key_on_frame`), and skips
    `raw_exit_slots_from_deadframe` (`Vec<i64>`) on non-bridging guard exits
    whenever `fail_arg_source_from_frame` succeeds (`dynasm`/`cranelift`).
  - `handle_fail` / `resume_in_blackhole` (`pyre-jit/src/eval.rs`) skip all 3
    root guards on non-bridging exits, reuse `dispatch_handle_fail`'s
    `GuardExcRoot`, and drop the two redundant `savedata` `DeadFrameRefRoots`
    guards in `resume_in_blackhole`.
  *Measured (N5):* on `jit-core` `dynasm` (`pyre/check.py`), `fannkuch` (5,868
  guard exits) stayed flat at `1.7x` vs PyPy (`0.47s`/`0.29s` baseline →
  `0.51s`/`0.30s` after; quiet 7-run user-CPU `1.67x`) and `fib_recursive`
  (3,593 guard exits) stayed at `1.9x`→`2.0x` (`0.54s`/`0.29s` →
  `0.59s`/`0.31s`; quiet 7-run `1.85x`), showing host marshalling on guard
  exits is not a measurable share of `fannkuch`'s gap to PyPy.
  *Remaining:* `PyreJitState` wrapper construction in `execute_assembler` /
  function-entry door and `dispatch_handle_fail_control` for
  `has_vable_token() == true` portals in `jitdriver.rs` (low priority for
  `fannkuch` given the N5 measurement above).
- **P9 — SIMD vectorization (`OptVector`) & Cranelift / Wasm backend perf gaps. [v]**
  `optimizeopt/vector.rs` has unported pieces (`SchedulerState::walk_and_emit`,
  `split_overloaded_packs`), defaults OFF, and `DynasmBackend::vector_register_size()`
  returns `0` (no x86 SSE2/AVX2 or AArch64 NEON lowering). Cranelift routes
  cross-loop `JUMP`s through `JitFrame` memory slots (`emit_attached_loop_dispatch`
  → `fannkuch` 3.2–5× vs PyPy) and spills/reloads all live refs around every
  collecting call (`spill_ref_roots`). Wasm pays per-trace module compile /
  cross-module indirect calls and does not yet collect Rust-heap alloc paths.
- **P10 — Process startup deficit (about 0.05s behind PyPy).**
  `pyre/check.py` records a quiet-job dynasm startup of 0.066s against PyPy's
  0.012s (ubuntu) / 0.016s (macos); the 0.151s it also records is the same
  binary on a loaded job, not a second data point. The attribution to runtime
  GC type registration (`build_gc`), builtin `TypeCache` init, `jit_fnaddr`
  binding and stdlib bootstrap is unmeasured — profile before picking one.

### Smaller open items

- **Flatten-graph / Path 4 residual surface.** Phases 1–7 of the 2026-07
  closure roadmap landed; `stack_slot_color_map`, `local_slot_color_map`,
  `pair_walker_slot`, `filter_cross_slot_coalesce_pairs`,
  `walker_slot_for_variable`, `kept_stack_has_boxed_int_hazard`,
  `drive_bridge_framestack_walk` and runtime `metadata.pc_map` are deleted
  (`walker_slot_for_variable` survives as a name in two doc comments in
  `pyre-jit/src/jit/regalloc.rs`). Still standing:
  `semantic_ref_slot_for_reg_color` (`pyre-jit-trace/src/state.rs`),
  `restore_guard_failure_values` (`majit-metainterp/src/jit_state.rs`,
  `pyre-jit-trace/src/state.rs`), `derive_pc_live_indices_from_sparse` with
  the compile-time exit-recovery `pc_map` (`pyre-jit/src/jit/codewriter.rs`),
  and `perform_register_allocation_with_pairs` /
  `perform_register_allocation_all_kinds_with_pairs`
  (`pyre-jit/src/jit/regalloc.rs`).
- **`blackhole_resume_via_rd_numb` hand-inlines a `_run_forever` loop**
  (`pyre-jit/src/call_jit.rs`) although `blackhole.rs` now provides
  `run_forever_with_portal` with a `LevelExit` (`Return` / `Exception`)
  callback. Its only callers are three wrappers inside `blackhole.rs`; nothing
  under `pyre/` uses it yet, so whether it now covers what the hand-inlined
  loop needs (the bottommost `JitException` exit, per-iteration rooting of
  `exception_last_value`) is still to be shown by migrating this site.
- **`unported_category`** (`rtyper/cutover.rs`) classifies Skips by matching
  substrings of diagnostic strings (`UNPORTED_CATEGORIES`, 27 rows; plus
  `non_arm_skip_category`, 11 `contains` branches) and still depends on message
  wording.
- **Compilation cliffs** outside F4's census: general/mutual/closure/kwarg
  recursion still falls back to residual calls (gh#126, open; simple
  non-closure positional self-recursion `CALL_ASSEMBLER_R` has landed for the
  `fib_recursive` shape). The nested-loop / cross-loop walls (gh#152, gh#177)
  are closed.
- **Phase C decision document** (gh#376, open): HPy (PyNI) is settled as a
  parallel support target alongside `cpyext` (`design.md` §5, Phase C), and
  no HPy code exists in the tree yet. The document still owes the cffi-class
  question and the no-GIL / moving-GC contract of each surface.

---

## Sequencing

- **F3 (parallel-safe, disjoint files):** absorb F3's class-(b) root walkers in
  `eval.rs` / `shadow_stack.rs` (exit test waits on F17→F18).
- **Spine chain (F5 first):** widen Spine B in production from `ll_*` helpers
  onto Match'd general graphs (`#2646` test byte-diff instrument already
  landed). F6, F7, F9, F24 and §3.7/§3.8 convergence wait on F5; F8 falls as
  hints retire; F10/F11/F25/F26/F27 follow §3.7.
- **Rooting & free-threading chain (F17 → F18 → F23 / F20 → gh#396):**
  converge F17 LLBC gate to zero unresolved collecting calls, retire F18's
  oldgen-nonmoving concession, move F23 (`objlock`) back to the aspect layer,
  and deliver F20 (process-global shared JIT + JIT enabled under `PYRE_GIL=0`).
- **Performance fast-wins (parallel to structural chains):**
  1. *Quick wins:* P7 remaining AArch64 items (`RegisterHints`, `flush_loop`),
     F30 (`wasm_float_tol`).
  2. *Medium-term:* P1 (`w_int_gc_alloc`/`w_float_gc_alloc` lowering), P2
     (`W_ListObject` 112 B → 32 B; the `PyObject.w_class` census), P8 (zero-copy `handle_fail` for `PyFrame` portals),
     P6 (top 100×–1420× OOP/descriptor/slice/closure cliffs).
  3. *Longer-term:* P3 (auxiliary `JitDriver`s), P5 (`#[pyre_class]` off
     `try_rawmalloc_block`), P9 (`OptVector` + `dynasm` SSE/AVX & NEON;
     Cranelift cross-loop `JUMP`), P10 (startup).
- **Independent structural:** F12 (after F13), F14, F15, F19, F21, F22, F28,
  F29.

Close every item via N4/N5/N7, **then delete its section here.**

---

## Settled — do not re-litigate

**Closed findings (one-line verdicts):**
- *Runtime `metadata.pc_map` / duplicate Python-PC resume coordinates:* deleted (the compile-time exit-recovery `pc_map` in `codewriter.rs` remains, see Smaller open items); `SnapshotFrame.pc` is JitCode byte offset everywhere. `recorder.rs::SnapshotFrame` has no `py_pc` field (Python PC is derived); `resume.rs::SnapshotFrame` still carries one, because the resume decoder holds no jitcode metadata to derive it from.
- *Three trace-time executors:* `is_full_body_walk`, `PYRE_FULL_BODY_WALK`, and the `OpcodeHandler`-on-`MIFrame` twin are deleted.
- *Undocumented env gates:* `pyre/pyrex/tests/gate_triage_complete.rs` enforces bi-directional parity across `pyre/gate-triage.md` (107 `PYRE_*`) and `majit/gate-triage.md` (92 `MAJIT_*`; 199 total).
- *F4 — eight unported opcodes (`codewriter.rs`):* closed. All 8 (`CheckEgMatch`, `BuildInterpolation`, `BuildTemplate`, remaining `CallIntrinsic1`, all `CallIntrinsic2`, async `LoadSpecial`, `LoadFromDictOrDeref`, `SetupAnnotations`) now lower to shared interpreter value-level helpers; the 13 remaining `emit_abort_permanent!` sites are only genuine async/generator trace boundaries (7), narrow conditional shapes (3), and compiler-unemittable opcodes (3).
- *F16 — const identity slabs:* `WIDE_CHUNKS` deleted (replaced by refcounted deallocating `const_cell.rs`); `NEXT_SMALL_INT_ID` falls back to arena `ConstRc` without panicking.
- *Dense→sparse `pc_map` migration (#209):* refuted. Guard liveness needs carry-forward semantics a sparse map cannot supply; key resume/liveness by jitcode PC (the `blackhole.py` model).
- *Relaxing the `reconstruct_inline_recipe` register-section `color == semantic` gate:* never done; the gate was deleted. The 2026-07-10 census (4264 recipe reconstructions: 4257 vable-array, 7 int/float-bank declines, 0 register-section) describes that tree, not this one. The rule stands: an inert relaxation of a decline nothing exercises is not landed in the resume zone.

**Deliberate adaptations — keep:**
- `MIFrame` distinct from `PyFrame` (upstream parity); Snapshots stay `Box` while frames are `W_Root`; TLS ports of upstream GIL-justified singletons that cite their upstream owner at the site; three thin backends behind one trait (§3.4); Rust/3.15t substrate adaptations (§3.9).

---

## What falsifies this

- If F3's class-(b) absorption measurably regresses minor-collection pause
  (prebuilt scanning cost), the registry survives *for that class only*,
  documented as the deliberate adaptation it currently is not.
- If F5's first slice finds the rtyper-lowered graph already emits the legacy
  path's jitcode byte for byte on Match'd graphs, F5 is a deletion of the
  legacy path rather than a restructuring, and the Skip ratchet becomes its
  only measure.
- If removing `PyObject.w_class` (P2) regresses a benchmark in `pyre/check.py`
  even after PyPy-faithful `ob_type`/`mapdict` class lookup is in place, keep
  the measurement and re-evaluate under charter §6.
- If any item in P1–P10 shows no measurable gain on `pyre/check.py` or its
  targeted `synth/` fixtures after a faithful prototype, record the negative
  result (N5) and drop the item rather than retaining speculative complexity.
