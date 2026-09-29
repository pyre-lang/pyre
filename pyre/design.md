# pyre Design Charter

**Status**: normative. This document states the design axioms, the layer
architecture, the adaptation decisions, and the macro-strategy that govern
pyre and majit development. It is grounded in three sources, in order of
authority:

1. **The current PyPy/RPython source tree** (`pypy/`, `rpython/` in this
   repository) — the living, corrected result of twenty years of evolution.
   For any mechanism, this is ground truth for *what* to build.
2. **The PyPy EU reports (2004–2007)** — digested in `docs/eu_report.md`,
   judged in `docs/eu_report_assessment.md`. The reports are the canonical
   statement of *why* the architecture is shaped this way: the founders'
   reasoning, their measurements, and — read against later history — a
   catalog of dead ends that must not be re-explored. Code tells us what
   PyPy is; the reports tell us what PyPy meant.
3. **pyre's own measured results** — memory files, benchmark history,
   check.py.

When these conflict: current PyPy code beats the EU reports on mechanism;
the EU reports beat folklore on rationale; pyre's own measurements beat both
on what works *in Rust*.

---

## 1. Mission and layer correspondence

pyre's goal, stated once: **put an RPython-equivalent layer (majit) on top of
Rust, and a PyPy-equivalent (pyre) on top of that.**

| PyPy world | pyre world | Notes |
|---|---|---|
| RPython the language | **Rust** | The host language is no longer a Python subset; it is a real language with a real type system. See §3.1. |
| RPython translator (flowspace → annotator → rtyper) | **majit-translate** (`front/mir` → `flowspace/` → `annotator/` → `rtyper/`) over **Charon LLBC** artifacts | Same pipeline, same module names, run at `cargo build` time over extracted `.ullbc` instead of live bytecode (`front/ast` was removed). |
| `jtransform`/codewriter → JitCode | **majit-translate `codewriter/`** → JitCode | Same role, at `cargo build` time. pyre additionally runs a *second*, hand-written codewriter over user `CodeObject`s at runtime; see §3.7. |
| `warmspot` — translation-time portal generator | **split**: build-time derivation in majit-translate, hand-written warm entry in pyre-jit | Not a port. `apply_jit` is unwired and `warmspot.rs` is a `pub use` namespace; see §3.7. |
| metainterp, optimizer, resume, blackhole | **majit-metainterp / majit-trace** | Line-by-line port of the *tracing* JIT (pyjitpl5 lineage), not the 2007 PE JIT. The history, optimizer, resume and blackhole halves are what production runs; the `pyjitpl` MIFrame *tracer* is not — `mod pyjitpl` is private, `cpu.rs` calls that tracer retired, and pyre records through the hand-written full-body walker in `pyre-jit-trace/src/jitcode_dispatch/`. That walker is A1 debt of the same class §3.7 tracks. |
| x86/ARM/… hand-written backends (~300k LOC) | **majit-backend-dynasm / -cranelift / -wasm** | Three thin backends behind one trait, current primary dynasm; see §3.4. |
| incminimark GC | **majit-gc** (nursery + oldgen + incremental + card marking) | Port of the winner, not of Boehm/refcount/mark-sweep. |
| sandbox transform | **pyre-sandbox** + `host_seam::sys` + Linux `seccomp` | Runtime protocol/VFS/controller plus selective compile-time seam (`feature = "sandbox"`) and Linux `seccomp`, not a whole-program C-backend transform (pyre compiles via `rustc`, not `genc`). |
| `pypy/interpreter/` + `pypy/objspace/std/` | **pyre-interpreter + pyre-object** | Structural port, same names, same relative locations. |
| CPython 2.7/3.10 compat | **CPython 3.15t** compat | Bit-exact (`lib-python/stdlib-version.txt` = `v3.15.0`); RustPython 3.15 compiler front-end supplies bytecode. |
| GIL | **no-GIL target** (ported RPython GIL default; opt-in `PYRE_GIL=0`) | See §3.3. |

majit is a general framework: pyre is its primary consumer but majit must
never depend on pyre. Secondary consumers (aheui-mjit, toy interpreters,
wasmi experiments) exist deliberately — they are the generality proof, the
role PyPy's Prolog/JavaScript interpreters played for RPython.

---

## 2. Axioms

These are the EU-era strategic claims that survived twenty years of
evidence (assessment §7). They are not up for casual renegotiation.

**A1 — Single executable specification.** The interpreter source *is* the
semantics of pyre. The JIT is generated from it; it is never written to have
semantics of its own. Any behavioral divergence between compiled traces and
the interpreter is a **generation defect to fix in majit**, never an accepted
limitation, and never justified by "the interpreter is Rust". (This is the
meta-tracing principle; AGENTS.md states the enforcement details, including
frame identity.)

**A2 — Low-level policy is woven, not written.** Memory management, sandbox,
concurrency machinery, code generation, representation tricks live in the
translation/build layer or in majit, not in interpreter source. The EU
reports' strongest empirical finding stands: encoding a low-level decision
throughout an interpreter's source (CPython's refcounting) makes it
effectively unchangeable. pyre-interpreter must stay readable as "a
straightforward Rust program that executes Python bytecode".

**A3 — Runtime information is the optimization engine.** Static analysis
(annotator/rtyper prepass) exists to *generate the machinery*; the machinery
optimizes with runtime facts — tracing, promotion/guards, virtuals,
virtualizables, quasi-immutability. PyPy's own static-PE JIT losing to
tracing is the controlling precedent. Corollary: when choosing between a
smarter compile-time analysis and a runtime guard, default to the guard.

**A4 — Fall back, never restrict.** Full CPython 3.15t semantics by
construction: traces deopt to the interpreter (blackhole/resume) rather than
the language being restricted to what compiles. `sys._getframe`-class
introspection must work. Correctness is bit-exact — no float tolerances, no
"close enough" (root-cause the divergent operation instead).

**A5 — Tests over proofs; measurement over theory.** Every feature and every
bug fix carries a test. Default-flips of optimizations require the full
benchmark suite; negative and null results get recorded, not forgotten.
Expect D06.1's usual outcome — "no clear tendency" — and keep every
experimental mechanism behind a kill switch until evidence flips it.

**A6 — Port the winner, at parity.** The porting target is *modern* PyPy
source, line-by-line, with data-structure parity (no invented side tables,
no "simplified" shapes — AGENTS.md rules). The EU reports document many
mechanisms (multimethods, PE JIT, ootype, CPS stackless, refcounting) that
modern PyPy deleted; those are rationale history, not porting targets.

**A7 — Deletion is part of the method.** PyPy's team deleted its own
flagship implementations when evidence turned, usually for reasons they had
already written down as open issues. pyre inherits this: gated experiments
are cheap to delete; long-lived gates that never flip are debt; a mechanism
kept "because we built it" is a bug in the process.

---

## 3. Adaptations — where pyre deliberately diverges from the reports

The EU insights cannot be applied verbatim; the substrate changed. Each
adaptation below names what is kept and what is replaced.

### 3.1 "Analyse live programs" → analyse extracted artifacts

The reports' core front-end move — run full Python as a *preprocessor*, then
analyse the live image with bounded dynamism — solved a problem Rust does not
have: recovering static structure from an unspecified dynamic language.
pyre replaces it with:

- **Rust's type system** does what the annotator's type recovery did, at
  zero project cost, with real diagnostics. The chronic RPython pains the
  reports admit (no specification, whole-program-or-nothing, first-error-only,
  cryptic messages, RPylint as a band-aid) are structurally absent.
- **Charon `.ullbc` extraction** plays the role of the frozen live image:
  a whole-program low-level view of the interpreter for majit-translate.
  The price is the same one PyPy paid for image freezing — staleness: source
  changes are invisible until re-extraction. This is a permanent operational
  discipline (fingerprint skipping, forced re-extract), not a temporary bug.
- **Bootstrap dynamism** (RPython's metaclass tricks, generated gateway
  classes, memo functions) maps to proc macros and `build.rs` codegen.
  The annotator that remains in majit is the one RPython's *JIT* needed:
  binding-time and representation analysis over low-level bodies — greens vs
  reds, what is promotable, what is elidable — not type inference.

What is *kept* from the front-end story: the fall-back principle. RPython let
un-analysable code fall back to interpretation; majit lets un-lowerable
interpreter constructs fall back to residual calls / `dont_look_inside`.
The norm (A1) is that each such fallback is a tracked gap with a census, not
a silent permanent hole — the whole point of the prepass census workflow.

### 3.2 Hints: need-oriented, few, and load-bearing

The reports' hint philosophy transfers intact and is worth restating because
it constrains API design for majit forever: hints are **need-oriented** —
placed at the few points where runtime constancy is valuable (`promote`,
green fields, `elidable`, merge points, virtualizables) — and an
unsatisfiable requirement must be a loud error, not silent
de-specialization. majit expresses these as proc-macro attributes with the
exact RPython names. Adding a new kind of hint to work around a translator
weakness is the wrong direction; fix the translator (A1).

### 3.3 Threading: the aspect argument, with no-GIL as the target

D05.4 treats the GIL as one pluggable concurrency model among several and
keeps concurrency policy out of interpreter semantics. pyre accepts the
framing: **free-threaded (no-GIL) is the target, not the default mechanism**.
Today pyre ships with a port of RPython's GIL (`thread_gil.c` →
`majit-gc/src/rgil.rs`) on by default, and an opt-in GIL-disabled mode
(`PYRE_GIL=0` / `rgil::disable_gil`, one-way).

- **Why the GIL remains default today.** Holding the GIL across pyre code lets
  `gc_op` be a bare borrow of the collector singleton and keeps the nursery
  bump cursor (`tlfield_nursery_free` / `tlfield_nursery_top` in
  `pypy_threadlocal_s`) reachable via `PUBLISHED_BUMP` with zero per-alloc
  TLS lookup. The first design (settled 2026-07) was a stop-the-world
  safepoint harness with a per-`gc_op` gate; it was superseded in 2026-08
  because the gate's entry needs per-thread state, which on Mach-O is a
  `_tlv_get_addr` call on every allocation, and upstream's allocation path
  reads no thread identity at all. Holding the GIL instead measured `−15.0%`
  on `synth/int_mul_ovf_bignum_promote`, 12/12 rounds faster (2026-08; not
  re-measured since), and an extra per-alloc thread-base read costs +3.3 to
  +9.7 insns (2026-11). `gc_thread_run` hands the live cursor to the GIL
  holder; `rgil::release` returns it to a GC-owned fallback pair.
- **Opt-in `PYRE_GIL=0` (`rgil::disable_gil`).** `gc_op` takes a process-wide
  leaf lock (`gc_lock`, never held across a wait); collecting operations take
  a stop-the-world safepoint before borrowing the collector; each mutator
  bumps a 32 KiB TLAB chunk carved from the arena fallback cursor (reached via
  `PUBLISHED_BUMP` sentinel `1` on the cold branch), zeroed on minor GC.
  Per-thread store buffers (SSBs), atomic header-flag barrier RMW, and JIT
  execution under `PYRE_GIL=0` are not built yet.
- **incminimark contract.** The collector requires only (a) exclusive heap
  access during each collection step (major slices already run inside minor
  collections via `minor_collection_with_major_progress`), (b) enumerability
  of all roots at that instant, and (c) inter-step mutations caught by the
  newvalue-agnostic write barrier. Only (a) changes between GIL and STW; the
  ported collection algorithms and moving nursery (`GCFLAG_PINNED` at embedder
  boundaries) stay intact.
- **Exactly four GC deviation zones** under free threading: (1) per-thread
  TLAB chunks carved from the nursery; (2) barrier producer side (atomic
  header-flag RMW + per-thread SSBs flushing into
  `old_objects_pointing_to_young`); (3) thread-context-relative nursery
  addressing in JIT codegen; (4) the STW safepoint subsystem itself.
- **JIT root-stack top.** Upstream `shadowstack.py ShadowStackPool.thread_run`
  swaps a global `root_stack_top` while holding the GIL. pyre keeps the JIT
  root-stack top and its grow-synchronised limit in `ThreadLocalField` words
  of each `pypy_threadlocal_s`, read through the frame's `threadlocal_addr`
  like the nursery words (zone 3). Rust pushes/pops and compiled code use
  those same words, so compiled loops can run on another thread and later
  run without the GIL.
- **Non-options, with their failure mode:** per-access locks on the GC handle
  (fixes the data race, not the moving-collector root-visibility race —
  demonstrated by the gh#396 cargo-test heap corruption); interior mutability
  without synchronization (hides the UB); per-thread heaps (breaks shared-heap
  semantics, and process-global caches already made it flaky in practice); a
  concurrent non-STW collector (requires rewriting incminimark's
  tracing/evacuation).
- **Standing rulings (2026-12):**
  - *Aspect-layer concurrency:* `pyre-object/src/objlock.rs` (`LockFamily`,
    13 striped lock tables declared at their use sites) and
    `majit-gc/src/critical_section.rs` are
    **provisional interim debt** (`rework.md` F23), not permanent policy;
    concurrency policy belongs in `majit-gc` / the aspect layer, not inside
    `pyre-object`.
  - *TLS discipline:* thread-local state is legitimate for genuinely
    per-thread state (TLABs, mutator contexts) or a port of an upstream
    GIL-justified singleton that cites its upstream owner at the site, never
    for unsynchronized shared mutable state.
  - *Process-global shared JIT (F20):* per-thread `JIT_DRIVER` /
    `METAINTERP_SD` (and disabling the JIT under `PYRE_GIL=0`) is **not** the
    target; the target is a process-global shared JIT with free-threading
    concurrency support and JIT enabled under `PYRE_GIL=0`.

### 3.4 Backends: three thin backends, not six hand-written

D08.2 closed with a research question: can the meta-JIT sit on a lower-level
code generator that owns regalloc/instruction selection? RPython answered
"no" by default and paid ~300k LOC of hand-written backends. pyre's answer is
to keep **three thin backends behind one trait** rather than owning six full
instruction sets. The current primary is **dynasm** — direct machine-code
emission via dynasm-rs, favored for compile latency and fine control;
**Cranelift** is the portable option that does take regalloc/instruction
selection downward (the literal "yes" to D08.2's question); **wasm** is a
target of its own. The trade is explicit: a less specialized lowest layer in
exchange for not owning six instruction sets. When a backend is the
bottleneck (compile latency, missing patterns), the recourse ladder is: fix
usage → dynasm fast path → upstream Cranelift work — not a hand-written pyre
backend.

SIMD vectorization (`optimizeopt::vector`) is currently Cranelift-only and
default-OFF (`dynasm` and `wasm` report `vector_register_size() == 0`).
Bringing vector lowering (x86 SSE/AVX and AArch64 NEON) to `dynasm` is an open
performance parity gap (`rework.md` P9), not an intentional omission.

### 3.5 What is explicitly *not* on the map (anti-roadmap)

Each item below was built by PyPy, measured, and deleted or abandoned —
the reports plus later history are the evidence (assessment §§2–3). Do not
rebuild them in pyre/majit without new, written justification that addresses
why the original failed:

- **Pluggable object spaces** (thunk/taint/logic/proxy spaces). The objspace
  *interface* stays; runtime-swappable semantics died — JIT-hostile,
  dispatch-costly. Security = `pyre-sandbox` + `host_seam::sys` + Linux
  `seccomp` (§1, §3.9) instead.
- **Multimethod dispatch + table slicing** in the object space.
- **Two-modules-per-type** layout; EU-era std-objspace shapes generally.
- **High-level backends / ootype** (JVM/CLI/JS). pyre-wasm is not this: it
  is a low-level target through the same lltype-like pipeline.
- **CPS/graph-transform stackless.** If deep coroutine support is ever
  needed, follow modern PyPy (stacklets/continulets — small per-platform
  assembly), not D07.1's transform. The "views" composability analysis
  remains valid input for any future design.
- **rctypes-style FFI** ("write extensions in RPython/Rust and translate
  them everywhere"). The C-extension story must follow the approaches that
  actually worked (cpyext-class emulation / HPy / cffi-class FFI) — §5,
  Phase C.
- **Exotic default representations** (ropes, string slices, prebuilt int
  boxes, optimal arrays). Adaptive **storage strategies** — the shape that
  shipped — are the porting target.
- **Syntax extensibility** as a goal. pyre tracks CPython exactly; the
  compiler front-end is not an extension point.
- **Naive refcounting**, conservative GC as default, or any GC not derived
  from the incminimark lineage.
- **Explicitly out-of-scope PyPy modules.** `_continuation` (stacklets/continulets,
  deferred indefinitely), `_vmprof`, `_jitlog`, `_cppyy`, `micronumpy`,
  `_rawffi`, and removed CPython modules (`crypt`) are not pyre porting
  targets. Likewise, CPython-only internal modules absent from PyPy
  (`_datetime`, `_testlimitedcapi`) stay out of scope per `AGENTS.md`.

**Anti-roadmap vs. provisional alternatives — a distinction.** The
exclusions above concern *re-adopting a mechanism PyPy abandoned* (ropes,
multimethods, ootype…) as a default; reversing one requires the §6
justification. They say nothing about pyre's own **provisional
implementations** of the *winning* mechanisms. Where the faithful port is not
yet in place, a simpler alternative is an acceptable **interim** — provided
the orthodox port stays the target (A6/N2), the deviation is tracked
(A7, §3.1), and it remains **reversible to the canonical implementation**.
Shipping an alternative now never forecloses correcting to the orthodox one
when measurement or need calls for it; that correction is expected, not a
policy change.

### 3.6 Configuration: small supported matrix, build-time resolution

D13.1's mechanism (options resolved at translation time, dependency-checked,
write-once) maps to Cargo features + build-time codegen; its *lesson* maps to
policy: the 1.0 compatibility matrix showed "any combination of aspects"
failing in practice, and post-EU PyPy pruned to essentially one supported
configuration. pyre keeps:

- **One blessed default configuration** that is always green and always
  benchmarked (this is what CI and check.py gate).
- Experimental behavior behind `PYRE_*` / `MAJIT_*` env gates or features.
  Default-off is the norm; a gate may be default-**ON** where its reason for
  existing is to keep the switched-off arm reachable as a one-binary A/B, and
  then its registry row has to name the trigger that retires it. Either
  polarity carries an owner-issue and an intended flip-or-delete decision. A
  gate is a staging area, not a home. The registries are `pyre/gate-triage.md`
  and `majit/gate-triage.md`; a gate read from the environment with no row
  there fails `gate_triage_complete`.
- Aspect combinations (e.g. wasm × JIT × GC modes) are individually declared
  supported or unsupported; silence means unsupported.

---

### 3.7 The portal boundary: warmspot split in two

Upstream mints the portal at translation time. `warmspot.apply_jit` — the body
of the translator task literally named "JIT compiler generation"
(`task_pyjitpl_lltype`) — derives each driver's green/red specification
(`make_args_specification`), rewrites the `jit_merge_point` and `can_enter_jit`
markers into calls (`rewrite_jit_merge_point`, `rewrite_can_enter_jits`), and
fills the fields `JitDriverStaticData` declares but never computes. Upstream's
`jitdriver.py` is an attribute container with two executable statements
precisely because warmspot writes the rest. pyre splits that pipeline across two
layers, unevenly:

- **The derivation and the marker erasure do run at build time**, over Charon
  LLBC, in majit-translate's `jtransform` and `CallControl::setup_jitdriver`,
  driven from `pyre-jit-trace/build.rs`. The derived green/red layout is
  asserted against the real MIR operands and a mismatch fails the build. This
  half is at the right layer and is not debt.
- **`apply_jit` itself is unported**, but not for the reason first recorded
  here. `task_pyjitpl_lltype` assembles every upstream-shaped argument and then
  returns `TaskError`; majit-metainterp's `warmspot.rs` is a `pub use`
  namespace, not an implementation. The blocker was written down as
  "majit-translate does not depend on majit-metainterp", which reads as though
  adding that edge is the fix. It is not: majit-metainterp already depends on
  majit-translate, so the reverse edge is a direct cycle and Cargo rejects it.
  Upstream has the same cycle — `warmspot` imports `removenoops` and
  `call_final_function` from the translator at module level — and breaks it by
  importing `apply_jit` *inside* `task_pyjitpl_lltype` rather than at module
  level. pyre's crate split is a faithful split of a cycle Python papers over,
  so the seam is the port, not a workaround: `VirtualizableInfoHandle` and
  `VirtualRefInfoHandle` already invert exactly this direction for the two
  objects `apply_jit` builds out of metainterp, and a third seam for
  `MetaInterpStaticData` needs no new edge. Seven `missing_task_leaf` sites
  exist across that driver and three are JIT-related (`task_pyjitpl_lltype`
  holds two, `task_jittest_lltype` holds one).

  What is genuinely missing is narrower than the stub suggests. The heaviest
  part of `apply_jit` — the generated `portal_runner` / `ll_portal_runner` — is
  already ported, by hand and with per-line citations, into pyre-jit's
  `call_jit.rs`; `make_args_specifications`, `make_jitcodes`,
  `make_virtualizable_infos`, `build_meta_interp` and `finish_setup_descrs` all
  have covered counterparts. Mutable graph rewriting (`split_portal: true`,
  always on for 3 of 4 registered `JitDriver`s — `eval_loop_jit`,
  `generatorentry_portal`, `tuple_hash_portal`; `unpackiterable_portal` keeps
  `split_portal: false`) and `codewriter/support.rs::rewrite_jit_merge_point` /
  `rewrite_jit_merge_points` have landed in `majit-translate`. The remaining
  gap is the rest of the graph-rewrite family (`rewrite_can_enter_jits`,
  `rewrite_jitcell_accesses`, `rewrite_set_param_and_get_stats`,
  `rewrite_force_virtual`, `rewrite_force_quasi_immutable`, `add_finish`,
  `make_driverhook_graphs`, `create_jit_entry_points`) together with
  `inline_inlineable_portals`, `prejit_optimizations`, and moving production
  tracing onto the split graph.
- **A second codewriter runs at runtime.** majit-translate's
  `transform_graph_to_jitcode` consumes a `FunctionGraph` once per build;
  pyre-jit's `transform_graph_to_jitcode` consumes a user `CodeObject`, is
  fallible, and runs unboundedly. Upstream has one, over the interpreter's own
  graphs. This is the A1 debt in this area — it is written, it carries Python
  opcode semantics, and it has already produced a wrong answer of exactly the
  class N3 names: in a chained blackhole resume `portal_frame_reg` aliased the
  caller frame, so an inlined callee's `LOAD_GLOBAL` indexed the caller's
  `names` table. A1 is **not** weakened to accommodate it; it stands as a
  tracked generation defect whose convergence target is majit-translate's
  codewriter.

**Profile and trace hooks across the portal.** The portal boundary now
preserves upstream's activation bracket and C-profile reporting:
`portal_activation_bracketed` / `portal_activation_return_trace` /
`portal_activation_leave` (`pyre-jit/src/eval.rs`) bracket the portal with
`call_trace` / `return_trace` (narrowing the per-frame skip gate to
`!frame_root.frame().get_w_f_trace().is_null()`), `is_being_profiled` is a
portal green separating profiled and unprofiled cells, and
`residual_call_c_profile_frame` (`call_jit.rs`) +
`walker_foldable_runtime_helper` (`residual_call.rs`) record profiled calls as
opaque residuals delivering `c_call`/`c_return` without aborting compilation.
Call-free profiled hot loops pay zero overhead. What remains open is
per-event cost on profiled **call-bearing** loops (~1.1 µs/event vs PyPy's
0.4 ns, measured 2026-08-26): `inline_call.rs` declines inlining when
`ec_hook_installed()`, sending Python callees through a slow residual
(`call_user_function_with_ctx`) instead of tracing `call_valuestack` /
`funccall_valuestack` — a direct symptom of the opaque objspace (§3.8). That
attribution is a hypothesis, not a measurement: the 2026-08-26 control
measurement only established that compiling with the recorder beats aborting
compilation.

*Do not retry:* narrowing the old profiled-call decline to upstream's
`is_builtin_code(w_func)` line alone, without the recorder. It was tried on
2026-08-26 and reverted. Admitting the trace for a Python callee also admits
every **folded** builtin in the same loop body, and a fold never reaches the
reporting dispatcher, so `len`'s `c_call` / `c_return` stop firing while the
callee's `call` / `return` keep coming
(`profile_hook_armed_before_a_hot_loop` fails on all three backends). The
reporting has to be recorded into the trace before any decline narrows. It is
one residual, not a three-op bracket: the blackhole re-enters at an opcode
boundary, so resuming *at* the CALL fires `c_call` twice and resuming *past*
it skips the builtin.


### 3.8 The fold layer: hand-written compensation for an opaque objspace

As of 2026-12-07, pyre records traces through **37** `try_walker_specialize_*`
functions — **33** in `jitcode_dispatch/specialize.rs`, **1** in
`residual_call.rs` (`load_deref`) and **3** in `inline_call.rs`
(`instance_iter`, `instance_next`, `generator_next`) — described by the **41**
rows of `SPEC_FOLD_ROWS` (down from 63 functions / 70 rows on 2026-09-27; one
fold can back several rows, and row-less folds exist). **Two** of those rows
are not folds at all: the labels ending in `_descent` — `binary_op_descent` and
`compare_op_descent` — carry a row only so they can be suppressed and A/B'd
like the fold they replaced (`subscr_tuple_descent` and `builtin_len_descent`
have since retired). Both remaining `_descent` rows are orthodox sub-walks
through `try_walker_orthodox_*` entries. Counting them as debt overstates it by
two; the net hand-written fold count is **39**. Nothing in this charter named
that layer before 2026-08-26, which is itself the finding: it is the largest
single adaptation in the tree.

Re-derive every number here before citing it; this section has published
two miscounts, and both survived because the recipe beside them did not run.
Every command below is quoted as it must be typed.

* Rows — select the complete `spec_folds!` invocation by its symbol boundaries:
  `sed -n '/^spec_folds! {/,/^}/p' pyre/pyre-jit-trace/src/jitcode_dispatch/diag.rs | rg -cF '=> ("'`
  answers **41**; replacing the final matcher with `rg -cF '_descent"'` answers
  the **2** descent rows. A fixed line range is invalid here: the previous range
  ended before the macro did and published a stale count.
  `-F` is load-bearing: without it the `(` is an unclosed regex group and
  `rg` exits 2 rather than counting.
* Definitions — `rg -c` reports one count *per file*, so sum the matches
  instead:
  `rg -o 'fn try_walker_specialize_' pyre/ majit/ -g '*.rs' | wc -l` answers **37**.
  The descent entries are a separate population:
  `rg -o 'fn try_walker_orthodox_' pyre/ majit/ -g '*.rs' | wc -l` answers **41**
  (up from 18).
* Corpus — `ls pyre/bench/synth/*.py | wc -l`. Non-recursive **on purpose**:
  it answers **654** (up from 560). A recursive walk also sweeps archived
  subdirectories and over-counts the active corpus. Do not "fix" this to a
  recursive `find`.

`specialize.rs`'s own line count moved seven times in seven commits and is
not a usable identifier for a tree.

**Why it exists.** PyPy's objspace is RPython, so the tracer walks into it and
`optimizeopt/` only ever sees ordinary recorded operations. pyre's objspace is
compiled Rust reached through an opaque residual call, so every fold's first
job is to *recognise* that residual and answer in its place. Upstream has no
equivalent job, which means the obvious convergence — "retire the folds in
favour of the ported optimizer" — is not available as stated. Group by group:

| group | nearest upstream |
|---|---|
| unbox → raw int/float/bigint arithmetic, compare, truth, cast | `OptIntBounds`, `OptRewrite.optimize_INT_IS_TRUE`, `OptPure` — cleanup only |
| opaque builtin call → direct (mostly pure elidable) call | `OptPure.optimize_CALL_PURE_I`; recognition is `jtransform._handle_math_sqrt_call` and `@jit.elidable`, not a pass |
| residual → `new_with_vtable` / `new_array` so it stays virtual | `OptVirtualize` removes such ops; the emitter is `MIFrame.opimpl_newlist` |
| guarded heap field / array / mapdict read and write | `OptHeap` CSEs them; the emitter is traced `LOAD_ATTR_caching` |
| type-identity shortcut | retired 2026-08-24; was `OptRewrite._optimize_oois_ooisnot` plus `Optimizer.constant_fold` — a real pass |
| frame / execution-context introspection | none at any layer; PyPy forces the virtualizable instead |
| function-object construction | none |
| callee inlining (`instance_next`, `kwonly_defaults_inline`) | none as a pass; `MIFrame.opimpl_inline_call` reaches the callee by tracing into it |
| `_descent` rows — not folds | the descent itself (2 orthodox sub-walks: `binary_op_descent`, `compare_op_descent`) |

The groups are explanatory, not a second manually maintained census. Their
boundaries contain judgement calls (`set_add_method` may be read as a call or
a heap mutation, and the `super` rows mix virtual construction with frame
access), so attaching an independently edited `n` column made the table look
exact while letting it disagree with `SPEC_FOLD_ROWS`. The reproducible split
is **39** hand-written rows plus **2** `_descent` rows, re-derived on
2026-12-07.

Four groups have only downstream cleanup upstream, three have nothing at all,
and exactly one has a counterpart that is a pass rather than a consumer. So
the convergence target for this layer is **descent reach into the
interpreter** — making the objspace walkable — and not the porting of an
optimizer pass. A1 is not weakened by this; the layer stays hand-written
generation debt, but its stated repair is now the right one.

**Retirement status & uncensused gaps.** The `math`, `str` prefix/search,
`builtin_fold1`/`builtin_fold2`, `type`/`isinstance`/`issubclass`/`hasattr`,
`load_type_name_attr`, and unary-op folds have retired as gateway/objspace
descent reached them (`try_walker_orthodox_*` grew from 18 → 41). Fixture
coverage of a fold is `# pyre-check: trace-shape=`: a code-object name and
the operations the optimized loop must contain or omit. No fixture carries
`spec-folds=`; three folds have no trace-shape row because no loop compiles
both with and without them and differs by an operation (`store_attr_direct`,
`load_type_attr`, `frame_lasti`), so retirement is blocked by descent reach,
not test headers. One uncensused recognition site remains outside
`SPEC_FOLD_ROWS`: `observed_replay_safe_isinstance` in
`try_execute_residual_call_via_executor_inner`.

Two lessons from those retirements constrain the next ones. A gateway fast
arm pins its domain *before* the C call and then calls one unboxed leaf; it
may not test the C result and fall back to the slow path, because the slow
path has no executable address once that call has run. And in `load_deref`,
the **red-cell arm** (`try_walker_read_deref_cell`) now fires actively across
the synth corpus, while the **constant-cell arm** still never fires for a
circular reason: cells read out of the frame's cells region arrive red
(`!OpRef::is_constant`), so constant-cell folding waits on closure-callee
inlining while inlining waits on constant cells.

**Falsification.** A retirement counts against this entry only if `MAJIT_LOG=1`'s
`--- trace (before opt) ---` shows the residual replaced by ordinary recorded
operations matching `PYPYLOG=jit-log-opt:FILE pypy3` on the same fixture —
not merely unchanged counters. If reach arrives for a group and its folds
still cannot retire, reach is not the binding constraint and this entry must
state what is.

### 3.9 Intentional Rust-substrate and CPython 3.15t adaptations

To keep `rework.md` strictly focused on unintended parity and performance debt,
the following verified source-level differences from PyPy/RPython are
**deliberate adaptations** of the Rust / Cargo / CPython 3.15t substrate:

- **CPython 3.15t compiler & observable surface.** RustPython's 3.15 compiler
  and `Instruction` bytecode (`rustpython-compiler*`, `ruff`) replace PyPy's
  `astcompiler/`. Observable 3.15t types, descriptors, and GC APIs
  (`METHOD_DESCRIPTOR_TYPE`, `SLOT_WRAPPER_TYPE`, `METHOD_WRAPPER_TYPE`,
  `CLASSMETHOD_DESCRIPTOR_TYPE`, `FrameLocalsProxy`, `flag_cpython_heaptype`,
  `gc.freeze()`, `gc.is_finalized`, `SApplicationException` 1..3-arg throw
  delegation) follow CPython 3.15t per `AGENTS.md`.
- **Rust native-library backends (`pyre-native`).** `_ssl` (`rustls` +
  `rustls-webpki`), `_hashlib`/`_blake2`/`zlib`/`bz2`/`_lzma`/CJK codecs
  (`rustpython-common`), `_sre` (`rustpython-sre_engine`), `RBigInt`
  (`malachite-bigint`), `math`/`cmath` (`pymath`/`num-complex`), and WTF-8
  surrogate views (`rustpython-wtf8`) replace PyPy's OpenSSL/CFFI/RPython
  engines while staying opaque outside Charon LLBC.
- **Rust language & crate-layering adaptations.** Proc macros (`pyre-macros`,
  `#[pyre_class]`, `#[jit_immutable_fields]`, `linkme`) replace RPython
  metaclass bootstrap dynamism; `Err(PyError)` unifies `OperationError` and
  `RaiseWithExplicitTraceback`; `majit-translate` extracts `majit-jitcode` and
  `majit-ir` to break Cargo cycles and lowers Rust-only MIR shapes
  (`result_exc`, `shadow_stack_erase`, `dyn_fat`, `rrustvec`); `OptContext`
  splits borrows from `Optimizer` and defaults `remove_gctypeptr = true` for
  headerless static singletons; `majit-ir` uses packed 8-byte `Operand` +
  `CompileArena` + indirect `const_ptr_table` instead of GC-managed boxes.
- **`majit-gc` Rust-substrate adaptations.** 8-byte `GcHeader` on `wasm32`
  (storing `FORWARDSTUB.forw` in the upper 32 bits), extra header flag bits
  13–15 (`FINALIZER_REGISTERED`, `FINALIZER_RUN`, `YOUNG_RAWMALLOC`), deferred
  `oom_pending` signaling (no RPython exceptions inside the collector),
  Rust-owned JIT remembered sets (`pending_gc_tables`, `pending_const_pools`),
  and FIFO `StealerQueue` in `rgil.rs` (preventing macOS/futex starvation).
- **Runtime sandbox & `cpyext` suffix gating.** Because `rustc` replaces
  RPython's `genc`, `pyre-sandbox` pairs PyPy's runtime protocol/VFS/controller
  with selective `host_seam::sys` (`feature = "sandbox"`) and Linux `seccomp`.
  `_imp.extension_suffixes()` is gated on `feature = "cpyext"` so builds
  without `cpyext` do not advertise an unusable loader suffix.

---

## 4. Norms (operating rules)

**N1 — Layering.** majit never depends on pyre. pyre-interpreter stays
traceable "straightforward Rust"; when majit-translate cannot lower an
interpreter construct, the default resolution is a majit improvement, the
fallback is a *tracked* residual call, and the forbidden resolution is
contorting interpreter semantics to please the translator. "Rust can't be
meta-traced" is never a valid excuse (AGENTS.md).

**N2 — Parity.** Line-by-line structural parity with modern PyPy/RPython:
same modules, names, data structures. No Rust-native collection where
RPython used an attribute/forwarded slot; borrow-checker workarounds minimal
and documented with the RPython original cited. Do not delete RPython
methods to "simplify". (Full rules: AGENTS.md; they are part of this
charter.)

**N3 — Frame identity.** One red frame per interpreted frame, everywhere:
tracing (MIFrame), resume, blackhole, bridges. Collapsing inlined callees
onto shared anchors is the known root cause of a whole bug class
(LOAD_GLOBAL namespace confusion, pycode miscompiles). The reports' own
virtualizable design assumed per-frame identity; RPython's 1-red-arg frame
shape is the convergence target.

**N4 — Correctness gates.** `cargo check` + `cargo test` (both feature
configs) green before commit; full benchmark suite (all 10) after JIT
changes with no regressions; bit-exact CPython 3.15t parity for observable
behavior; compliance-suite pass rate only moves up. Root-cause fixes only —
no workaround modules, no tolerances.

**N5 — Empirical flips.** An optimization becomes default-ON only with:
benchmark evidence on the suite (not one kernel — the 1.47×-gcc lesson),
green tests, and a kill switch that stays for one stabilization period.
Record refutations in memory/docs; D06.1-style negative results are a
deliverable, not an embarrassment.

**N6 — Translation latency is a first-class cost.** Whole-program
translation friction taxed PyPy for two decades (2h builds in D09.1; "the
attention of another dev for the whole sprint" culture). Guard pyre's loop:
incremental Rust builds, LLBC fingerprint skipping, prepass performance,
and no O(n²) in trace/compile paths (the #345 class). Wall-clock of the
edit-test cycle is reviewed like a benchmark.

**N7 — Documentation of thinking, not just code.** The EU reports' lasting
value is that the *reasoning* was written down, which is what made later
deletion rational rather than amnesiac. pyre's analogs — issue epics, memory
files, this charter — must record why, what was measured, and what would
falsify the decision. A major mechanism landing without a written rationale
is incomplete.

---

## 5. Macro-strategy: the ten-year arc

The EU project's honest final ledger — research vision delivered, product
usability consciously deferred, and the deferral costing a decade — defines
pyre's sequencing. The phases overlap; the ordering states *priority under
contention*, not a waterfall.

**Phase A — The JIT spine (now).** Make meta-tracing-by-translation
boringly correct and PyPy-fast on the benchmark suite. Concretely: eliminate
compilation cliffs (unported opcodes/`abort_permanent`, no-token loops,
recursion walls), converge frame/resume machinery on RPython shapes (frame
identity epics, pc_map retirement, resume rebuild parity), and close the
fib_recursive-class call-frame gap. Exit criterion: parity-class performance
with PyPy on the suite with the JIT never producing wrong answers. This
phase outranks everything, because it is the part the reports proved *can*
fail structurally (the 2007 JIT) and the part every later phase builds on.

**Phase B — Language and stdlib completeness.** CPython 3.15t compliance ramp
(regrtest enablement, test-infra rounds, GC-root classes of bugs), full
built-in coverage, generators/async, memory-model soundness under the
compliance suites. This is the "engineering after research" that PyPy
deferred; pyre schedules it as a standing workstream that grows as Phase A
stabilizes, not as an afterthought.

**Phase C — Adoption surfaces.** The two things history says decide real
use: **C-extension compatibility** and **no-GIL parallelism actually
delivered** (thread scheduling, concurrent GC hardening, process-global shared
JIT under `PYRE_GIL=0`, and the free-threading ecosystem story that CPython
3.13+ opened). On C extensions, PyPy-style `cpyext` is already substantially
implemented behind non-default `feature = "cpyext"` (33.5k LOC,
`include/pyre3.15t/`, `pyre/docs/cpyext.md`) as a **provisional / compatibility
path**. **HPy (PyNI) is a parallel support target**: it is supported
alongside `cpyext`, not as its replacement, and neither waits on the other.
The rctypes failure and the cpyext cost curve stay as priors; the decision
document (gh#376, still open) owns the remaining questions — the cffi-class
path and how each surface holds under no-GIL and a moving GC. no-GIL is
pyre's principal differentiator against both CPython and PyPy; it must land
as an aspect-layer property (§3.3), never as interpreter-source complexity.

**Phase D — Platform axes.** The validated axes of l×o×p, modernized:
**wasm** as the p-axis (browser/edge/embedded — D11.1's reopened questions:
size budgets, reduced builds, sandbox-by-substrate), **`pyre-sandbox`** (plus
`host_seam::sys` and Linux `seccomp`) as the o-axis security layer,
cross-platform backend maturity (dynasm/AArch64/x86 via cranelift). Each
platform combination enters the supported matrix explicitly (§3.6) with its
own CI, or stays experimental.

**Phase E — majit as a public framework.** The l-axis: majit as *the* way to
give a Rust interpreter a tracing JIT — the role RPython proved with
Pyrolog/Topaz/HippyVM. Requires: API stability, documentation of the hint
vocabulary, at least two non-pyre consumers in CI (aheui-mjit today), and
the discipline that pyre-specific needs land as general mechanisms or not at
all. This is last not because it matters least but because a framework
extracted from one working product beats a framework designed for
hypothetical ones — also an EU-report lesson ("RPython was 'just' the
implementation language" until it was proven).

**Standing constraints across all phases**: N1–N7; the anti-roadmap (§3.5);
and the A7 duty to delete. Every phase inherits the reports' deepest single
lesson: *the architecture survives because the interpreter stays a clean
executable specification and everything else is generated, woven, measured —
and replaceable.*

---

## 6. Amending this charter

This charter changes by evidence, in writing: a proposal must cite the
measurement or upstream-PyPy precedent that motivates it, state which axiom
or norm it modifies, and record what was tried before. Additions to the
anti-roadmap require the failure evidence; removals from it require new
justification addressing the original failure. The document history is part
of the document.
