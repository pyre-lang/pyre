# PYRE_* gate triage

**Status**: living record. WS4 deliverable of `rework.md` (finding F5, gate
debt). Audited 2026-07-05 on branch `pc-map` by reading the actual
read-expression at every source site (four census passes). Polarity rule:
`is_some()`/`=="1"`/`.unwrap_or(false)` → default **OFF**; `is_none()` /
`!= Ok("0")` / `.unwrap_or(true)` → default **ON**; a parse of
number/path/list/mode → **VALUE** (config, not a boolean gate).
Re-audited 2026-07-18 on branch `nbody`.

The charter (§3.6, A7) says a gate is a staging area, not a home: each live
default-ON experiment gate is kept only until its epic closes, then its OFF
path is deleted and the gate retired. This table is the standing list of what
to retire and when.

**This file records the gates that are live now.** A gate whose reader is
deleted leaves the file with the reader; the retirement history the audits
accumulated was removed on 2026-08-20, and `git log -p pyre/gate-triage.md` is
where a retired gate's polarity, epic and removal date are read from. The two
brakes in `pyre/pyrex/tests/gate_triage_complete.rs` compare live names against
live read sites, so nothing here depends on a retirement row surviving. The
surviving sections keep their original numbers — §1, §3 and §5b are simply
gone — so references written against them still resolve.

## Headline

The raw `rg 'PYRE_[A-Z0-9_]+'` count (~119) overstates the debt. **~20 of the
matches are not env gates at all** (Rust consts, macro-generated identifiers,
runtime symbols, or comment-only dead references).

## §2 — Not gates (12): Rust identifiers, not env vars

The audit regex matched non-env identifiers. These are real code; **do not
delete, do not count as gates.**

- `PYRE_STR_DESCR`, `PYRE_STR_BYTE_LEN_DESCR`, `PYRE_UNICODE_DESCR`,
  `PYRE_UNICODE_LEN_DESCR` — field-descriptor `const`s (`pyre-jit-trace/src/pyre_cpu.rs`)
- `PYRE_CLASS_DESCRIPTOR` — macro-built identifier `W_{}_PYRE_CLASS_DESCRIPTOR` (`pyre-macros`)
- `PYRE_CLASS_DESCRIPTORS` — the whole-program `linkme` distributed slice the
  macro registers into (`pyre-object/src/lltype.rs`); the only `PYRE_*` name that
  appears outside Rust and Python source, and it is not an env var
- `PYRE_PARAM_NAMES`, `PYRE_PARAM_REQUIRED` — macro `const __PYRE_PARAM_*` (`pyre-macros`)
- `PYRE_JIT_GRAPH_MODULES` — compile-time `const &[&str]` module manifest (`generated.rs`)
- `PYRE_REF_OPAQUE` — `OpaqueType::gc("PYRE_REF_OPAQUE")` type label (`annotator/builtin.rs`)
- `PYRE_JIT_DISABLED` — a `OnceLock<bool>` cache name holding the `PYRE_JIT==0` result (`pyre-jit/src/eval.rs`); the env var is `PYRE_JIT`
- `PYRE_STACKTOOBIG` — `pub static PyreStackTooBig` runtime symbol (`stack_check.rs`)

## §4 — Live default-ON gates KEPT (retire when the epic closes)

Each is default-ON but still a load-bearing kill switch for an open rework; its
OFF path is a needed safety net. Retire at the listed trigger (A7).

| var | subsystem | retire when |
|---|---|---|
| MAJIT_MIR_FRAMESTATE | framestate-threaded MIR lowering | MIR front-end #176/#181/#346 |
| PYRE_GC_PREBUILT_REMEMBER, PYRE_GC_INTERP, PYRE_GC_INTERP_COLLECT | prebuilt minor-skip / interpreter allocation + collect rollback | WS3 / #355 / F3 GC rework |
| MAJIT_CL_NO_CLOSING_JUMP | cranelift attached-loop closing jump | #245 cranelift perf (explicit rollback hatch) |
| PYRE_NO_BINOP_REWIND | rewind at the `BINARY_OP` / `COMPARE_OP` dunder entry | #1526 binop-dunder inline (explicit rollback hatch) |
| PYRE_NO_BINOP_DEFAULTED_PARAMS | admitting such a dunder whose signature carries parameters past the two the operands bind | #1526 binop-dunder inline (explicit rollback hatch) |
| PYRE_BINOP_NO_NESTED_INLINE | admitting such a dunder whose body makes a nested Python call | #1526 binop-dunder inline (explicit rollback hatch) |

`PYRE_GC_INTERP` is default-ON on every target. Its OFF path still selects the
unmanaged `malloc_typed` stepping-stone allocation and remains a rollback hatch
until translated shadow-stack roots make the ordinary moving-nursery path safe.

`PYRE_NO_BINOP_REWIND` puts that entry's admission back on the whole-body
`Clean` verdict, which is the only bar it had before it had a rewind. It is the
control every reading of the entry is taken against, and both wrong answers
that shaped the admission were attributed with it: the one that showed a
delegating body aborts inside a nested sub-walk, and the one that showed no
static test can tell a committing body from the call-free body this entry
exists to admit. What replaced those tests is a refusal at the first residual
that could commit, taken before it runs. The gate goes when the #1526 entry
closes.

The two beside it are the same hatch for two admissions that entry gained once
the rewind was in place, each named for the refusal it restores.
`PYRE_NO_BINOP_DEFAULTED_PARAMS` puts back the `nparams != 2` test, so a
`__add__(self, o, context=None)` is refused instead of leaving its tail to the
resolved descent's `__defaults__` seeding.
`PYRE_BINOP_NO_NESTED_INLINE` puts back the body filter, so a dunder that
delegates through a nested Python call — `date.__add__` returning `date(...)`,
`Decimal.__add__` returning `_dec_from_triple(...)` — is refused; the shape it
still lets through is the one `dunder_body_facts_admissible_on_rewind` states.
Both read the whole corpus identically with and without them, so each exists to
bisect this entry's admissions against one binary; they go with the same #1526
close.

## §5 — Other live gates (not removal targets by the "already-ON" criterion)

Kept as-is; listed for completeness.

- **Diagnostics (~35, default-OFF)** — print/log/dump/probe/assert only; tooling,
  not experiments: `PYRE_FBW_DEBUG_ABORT`, `_INLINE_DIAG`, `_MF_DIAG`,
  `_STRICT_DIAG`, `PYRE_WALK_PERFN_JITCODE`, `PYRE_DUMP_PERFN_JITCODE`,
  `PYRE_PCDEP_VALIDATE`, `MAJIT_MIR_FRAMESTATE_DEBUG`,
  `_FRAMESTATE_STRICT`, `MAJIT_MIR_FRONTEND_DEBUG`,
  `MAJIT_PROFILE_PIPELINE`,
  `MAJIT_RTYPER_VERBOSE`, `PYRE_WASM_DUMP_ALL_TRACES`, `_DUMP_BAD_TRACE`,
  `_EXEC_TRACE`, `_JIT_STATS`, `PYRE_INTERP_RETURN_LOG`,
  `PYRE_DESCR_DEMAND`,
  `PYRE_CENSUS_HISTOGRAM`, `PYRE_REGEX_LENGTHS`, `PYRE_REGEX_ROWS`.
  `PYRE_DESCR_DEMAND` records the distinct dense descriptor indices a run
  actually resolves, so the per-index pool loader can be measured against the
  pool size; the resolve path reads it through a `OnceLock` and pays nothing
  when it is unset. It is a measurement probe with no ON behaviour to graduate,
  so it has no epic — delete it with the demand counter itself once the pool's
  working set is settled.
  `PYRE_CENSUS_HISTOGRAM` prints the regex allocation census by exact request
  size. It is disabled by default and retires with the regex deopt-allocation
  investigation that consumes the histogram.
  `PYRE_REGEX_LENGTHS` selects the regex example input lengths used by that
  investigation. It is disabled by default and retires with the same
  measurement-only tooling.
  `PYRE_REGEX_ROWS` selects the regex example pattern-row indexes used by that
  investigation. It is disabled by default and leaves with the same
  measurement-only tooling.
- **Default-OFF experiments (0)** — every gate this bucket once held has had
  its reader and its ON path deleted, the last of them when the `LIST_APPEND`
  admission it gated became unconditional. The live default-OFF arms left in
  §6a2 are wasm A/Bs, kept as the switched-off side of a one-binary
  comparison rather than as experiments.
- **Config / value / master switches (~17)** — tuning, paths, modes; keep:
  `MAJIT_MIR_FRONTEND_LLBC`, `PYRE_WASM_ENGINE`, `_FUEL`, `_MODULE`, `_NO_CACHE`,
  `PYRE_GC_INTERP`, `PYRE_JIT`, `PYRE_NO_JIT`, `PYRE_STDLIB`,
  `PYRE_CHECK_PYPY3`, `PYRE_CHECK_PYTHON3`, `PYRE_SANDBOX_NO_SECCOMP`,
  `PYRE_MAX_MEMORY`, `PYRE_PREPASS_CACHE_ONLY`,
  `PYRE_SHARED_BUILD`, `PYRE_SYNTH_PYPY`, `PYRE_SYNTH_PYRE`, `PYRE_SYNTH_PYTHON`.
  `PYRE_PREPASS_CACHE_ONLY` (default OFF, read by `pyre/check.py` and
  `pyre/scripts/build-jit-core.sh`): when set to `1`, selects
  `pyre-jit-trace`'s `cache-restore` feature instead of `prepass` /
  `prepass-module`, reusing an existing prepass cache entry without compiling
  host `majit-translate`, `pyre-interpreter`, or `pyre-module`; when set to
  `auto` in `pyre/check.py`, tries `cache-restore` first and falls back to the
  full prepass build if the cache entry is absent.
- **Test harness (3)**: `MAJIT_MIR_STRESS_LLBC`,
  `PYRE_TYPEOBJECT_DEADLOCK_CHILD`, `PYRE_TYPEOBJECT_CONTENDED_DEADLOCK_CHILD`.
  The latter two are the child-process handshakes for
  `init_typeobjects_does_not_deadlock_against_a_gil_holder` and
  `init_typeobjects_does_not_deadlock_when_the_cache_lock_is_contended`, not
  product switches.

## §6 — The 66 gates the audits never listed (2026-08-07)

The hand audits above enumerated what they were looking at. Measured against the
tree instead, **66 of the 105 live gates had no entry anywhere in this file** —
the table was 63% empty, because nothing failed when a new gate skipped it.
`pyre/pyrex/tests/gate_triage_complete.rs` is now that failure: a `PYRE_*` read
with no entry here fails `cargo test`.

⚠ That reader is line-based, and one rule bites anyone adding prose: a line
whose text contains the past participle of "retire" marks **its first** `PYRE_*`
token as a closed subject, wherever in the file the line sits — so a sentence
that names a live gate and that word together silently un-documents the gate,
and the test then reports it as missing rather than as mis-parsed. Keep the
word and the name on separate lines.

The counts to quote, distinguished:

| count | value |
|---|---|
| distinct names read from the environment | **111** |
| — of those, read from Rust | 105 |
| — read only from the harness Python | 6 |
| (file, name) read pairs | 141 |
| **live gates that were absent from this file** | **66** |
| names still listed live with no read site left (retire) | 0 |

```sh
{ git ls-files '*.rs' ':!pyre/pyrex/tests/gate_triage_complete.rs'; \
  git ls-files 'pyre/*.py' 'pyre/**/*.py' 'scripts/*.py'; } \
  | xargs rg --no-filename -o \
      '(env::var[_a-z]*|host_os::var|getenv|environ\.get)\(b?"(PYRE_[A-Z0-9_]+)"' \
      -r '$2' | sort -u
```

`--no-filename` is what makes this count gates: without it rg prefixes each hit
and `sort -u` counts (file, name) pairs instead. Each read form is here because
something was hiding behind it:

- `host_os::var` and `host_seam::getenv` (a **byte** string) are how
  `importing.rs` reads `PYRE_STDLIB`. Neither adds a name — that gate is also
  read through `env::var` in `pyre-wasm-runner` — but a sandbox- or wasm-only
  gate would have had no such cover.
- `environ.get` and `getenv` are the harness. Six gates are read from
  `check.py`, `check_synthetic.py`, the `extra_tests` runners and
  `scripts/llbc_extract.py` and from no Rust file at all, so every `*.rs`
  census — including this section's first draft — missed all six.

Only unambiguous reads count. The harness also *writes* into a child's
environment (`env[…] = …`, `env.pop(…)`), and writing a gate for a child is not
owning it: the child's read is what this file is about. A subscript cannot be
told from a read without parsing, and naming a fixture variable here would enter
it in the census as a documented gate — which is why the example above has no
name in it.

**Spell every name in full at least once.** This file abbreviates runs of related
gates (`PYRE_WASM_ENGINE`, `_FUEL`, `_MODULE`), and the brake matches whole
tokens, so a name appearing *only* in that shorthand reads as undocumented.
`PYRE_SYNTH_PYRE` and `PYRE_SYNTH_PYTHON` were written `_PYRE`, `_PYTHON`, and
were the only two the widened census reported missing — they had been documented
all along. The shorthand is fine beside a full spelling; it is not fine alone.

**A retirement row documents nothing, wherever it sits.** §2 names things that
were never env vars, so no name in it counts. Section granularity alone cannot
carry the rule, though — a retirement note can sit inside a section whose
heading reads live — so any *row* saying "retired" is skipped as well, and its
subject stays skipped wherever else the file writes it. Re-introducing a reader
for a retired gate therefore fails the brake rather than passing on the strength
of its own obituary.

Polarity below follows this file's rule, with one correction it needed: an
`is_none()` whose value *is* the enable flag means default **ON**, but an
`if …is_none() { return; }` early-return guard means the thing is default
**OFF**. Three diagnostics (`PYRE_DESCR_SPELLING_GATE`, `PYRE_GC_DIAG`,
`PYRE_MC_DIAG`) read as ON under the unqualified rule and are OFF in fact.

### §6a — Live default-ON (3): the removal targets

| gate | what is ON by default | retire when |
|---|---|---|
| PYRE_JD1_NO_ENTER | entering the compiled jd1 loop directly rather than leaving the drain to the interpreter caller.  ON as a gate, but it decides nothing until `PYRE_JD1=1` arms jd1 (§6a2) | with `PYRE_JD1` |
| PYRE_WALKABORT_OFF | the non-carrier walk-abort leg (`trace.rs walk_abort_leg_enabled`) | kept deliberately: the leg commits irrevocably once the blackhole runs, so it is the one-binary A/B for the bug class it sits in |
| PYRE_WASM_FULL_TEARDOWN | skipping the ~0.2s wasm engine teardown at exit; setting it restores the drops for leak diagnostics | when teardown stops being the dominant fixed startup tax |

### §6a2 — Default-OFF experiments (4)

Kept as the switched-off arm of a one-binary comparison, not as latent
defaults.

`PYRE_JD1` is off because starting a second MetaInterp while one session
occupies `tracing` is still refused. Compiled-loop entry for another
driver is no longer suppressed: `maybe_compile_and_run` reads
`cell.flags & JC_TRACING` for that green key.

| gate | what turning it ON does | retire when |
|---|---|---|
| PYRE_GUARD_RESUME_PC | prints the coordinate every walker-emitted guard resumes at (`resume_snapshot.rs guard_resume_pc_probe_enabled`); a guard whose `py_pc` is not the opcode it was emitted under re-executes the wrong bytecode on deopt, which reads as a livelock or a corrupted local rather than as a crash | the resume coordinate is covered by an ordinary test |
| PYRE_WASM_COMPILE_CENSUS | reports every cranelift compile of a trace module separately (`main.rs jit_compile_trace`) — the bytes handed over, the wall time it took, and whether the request was a first compile or the re-emission of an owner that took a merge.  The stats line carries only the run's totals, which cannot separate a re-emission's cost from a first compile's nor say whether the per-module cost is linear in the bytes | trace compilation stops being on the critical path, or the two questions are answered and the answers stop moving |
| PYRE_JD1 | arms the jd1 (`unpackiterable_driver`) compiled-loop experiment — `eval.rs jd1_experiment_enabled` is `PYRE_JD1 == "1"`, so nothing else turns it on.  `PYRE_NO_JD1`, `PYRE_JD1=0` and the master JIT off-switches (`PYRE_NO_JIT`, `PYRE_JIT=0`) each force it back off | the jd1 experiment concludes |
| PYRE_GIL | `PYRE_GIL=0` turns the GIL off at startup (`thread/mod.rs gil_env_disabled` / `apply_gil_env`, called from `pyrex real_main` before `init_jit_hooks`); `sys._is_gil_enabled()` and `sys.flags.gil` report it, and the JIT entry doors stay closed while the GIL is off. Any other value, or none, keeps the GIL.  `-X gil` and `PYTHON_GIL` are not read | the free-threaded build accepts `-X gil=0` / `PYTHON_GIL=0` itself |

### §6b — VALUE knobs (15): config, not gates

`PYRE_FBW_NO_SPECIALIZE`, `PYRE_JD1_THRESHOLD`,
`PYRE_PCMAP_RECIPE_RESULTCOLOR_AUDIT_PROBE`,
`PYRE_PORTAL_METATRACE_SKIP`,
`PYRE_CENSUS_TRACE_SIZE`, `PYRE_CENSUS_TRACE_SKIP`,
`MAJIT_DTRACE_CONST_FROM`, `MAJIT_DTRACE_CONST_TO`,
`MAJIT_TRACE_CALL_DIAG`, `MAJIT_TRACE_OPS_DIAG`,
`PYRE_WASM_FORCE_CA_TERMINAL_DECLINE`, `PYRE_WASM_FUEL`,
`PYRE_WASM_GUEST_PROFILE`, `PYRE_WASM_MODULE`.

`PYRE_CENSUS_TRACE_SIZE` enables the alloc-census example's bounded
backtrace attribution for one exact allocation size, and is disabled when
unset. `PYRE_CENSUS_TRACE_SKIP` is its optional nonnegative sample offset and
defaults to zero. Both are measurement inputs, not runtime experiments.

`PYRE_FBW_NO_SPECIALIZE` is the one entry here that changes behaviour rather
than reporting it: its comma-separated selectors (or the reserved `all`) turn
off that many of the 102 trace-time specialization rows (the `spec_folds!`
invocation in `jitcode_dispatch/diag.rs`; count its complete symbol body rather
than trusting this sentence), and an unset variable suppresses none.  Not all
102 are hand-written: `subscr_tuple_descent`, `binary_op_descent`,
`compare_op_descent`, `builtin_len_descent` and `load_super_attr_descent`
name orthodox sub-walks of the
interpreter's own body, and a row is what lets one be suppressed and A/B'd
like any other. It is a measurement instrument — suppressing a fold is how the descent
wall behind it is made to print — so it retires with the folds it selects,
not before them.
`PYRE_FBW_SPEC_CENSUS` in §6c is its read-only half: the per-fold
consulted/fired tallies. `PYRE_WASM_SPEC_CENSUS` is that same readout on the
wasm backend, where the guest reads no environment and the runner has to arm
it through the `pyre_fbw_spec_census_enable` export instead.

The numeric `PYRE_PORTAL_METATRACE_SKIP` value selects how many admitted
back-edges the probe passes before firing; it defaults to zero and has no
effect unless the probe in §6c is enabled. The former
`PYRE_PORTAL_METATRACE_ENTRY` knob is retired: the probe requires a split
portal and enters at pc 0 through `initialize_state_from_start`.

### §6c — Default-OFF diagnostics, censuses and probes (67): keep, cost nothing

Deleting one of these environment reads does not change behavior when the
variable is unset. They remain listed so diagnostics are not mistaken for dead
configuration.

`PYRE_ALLOCSITES`, `PYRE_BH_NULL_ARG`, `PYRE_BRIDGE_LATCH_AUDIT`,
`MAJIT_CALLEE_RCA`, `PYRE_CATCH_LIVE_CENSUS`,
`PYRE_CELL_CENSUS`, `PYRE_CHECK_INHERIT_ENV`,
`PYRE_DESCR_SPELLING_GATE`,
`PYRE_DEOPT_PROBE`,
`MAJIT_DETERMINISM_TRACE`, `MAJIT_DTRACE_CONST_BT`,
`MAJIT_DYNASM_EXEC_DIAG`, `PYRE_FBW_CENSUS`, `PYRE_FBW_DEPTH_CENSUS`,
`PYRE_FBW_DESCENT_SCAN_OFF`, `PYRE_FBW_INLINE_DIAG`,
`PYRE_FBW_LOOPBODY_SCAN_FULL`, `PYRE_FBW_LOOPBODY_SCAN_LOOP_ONLY`,
`PYRE_FBW_MF_DIAG`, `PYRE_FBW_SPEC_CENSUS`,
`PYRE_FBW_STRICT_DIAG`,
`PYRE_FIELD_IDENTITY_CENSUS`,
`PYRE_FORITER_INFLIGHT_CENSUS`,
`PYRE_GC_DIAG`, `MAJIT_GC_FREELIST_DIAG`, `PYRE_GC_SIZE_AUDIT`,
`PYRE_GEN_CENSUS`, `PYRE_GEN_ENTRY_DIAG`,
`PYRE_JD1_DEBUG`, `PYRE_JD1_DUMP`, `PYRE_JD2_DEBUG`,
`PYRE_LLBC_SKIP_FINGERPRINT_CHECK`, `PYRE_LOOP_CENSUS`,
`PYRE_MAJIT_STATS_ANCESTOR`, `PYRE_MAJIT_STATS_ROOT_ONLY`, `PYRE_MC_DIAG`,
`MAJIT_MIR_FRAMESTATE_STRICT`, `PYRE_NO_JD1`, `MAJIT_NO_UNROLL`,
`PYRE_PCMAP_AFTERRESIDUAL_AUDIT`,
`PYRE_PCMAP_RECIPE_RESULTCOLOR_AUDIT`, `PYRE_PCMAP_RESIDUAL_CENSUS`,
`MAJIT_PORTAL_RCA`, `PYRE_PORTAL_INTERPRET`, `PYRE_PORTAL_METATRACE`,
`MAJIT_PROBE_SUBSCR`, `MAJIT_PROFILE_PIPELINE`,
`PYRE_RERAISE_DIAG`, `MAJIT_SIZE_SHELL_OWNERS`, `PYRE_SNAPSHOT_DIAG`,
`PYRE_SS_COLLECT_ALL`, `PYRE_SS_STATS`,
`PYRE_UNJOURNALED_SITE`, `PYRE_UNREGISTERED_CENSUS`,
`PYRE_VSTACK_EXACT_AUDIT`,
`PYRE_WASM_DUMP_BAD_TRACE`, `PYRE_WASM_EXEC_TRACE`, `PYRE_WASM_FBW_CENSUS`,
`PYRE_WASM_GUARD_CENSUS`, `PYRE_WASM_JIT_STATS`, `PYRE_WASM_CALL_HIST`,
`PYRE_WASM_NO_CACHE`, `PYRE_WASM_SPEC_CENSUS`, `PYRE_WASM_STARTUP_TRACE`,
`PYRE_WASM_TRACE_ENTRY_CENSUS`.

`PYRE_WASM_JIT_STATS` prints its readout for any value. The one value it
reads is `nofuel`, which asks for the readout without wasmtime's fuel metering.
Metering charges every guest instruction, which makes the host cranelift
compile that `compile_ms` and `compile_bytes` measure slower than it is in a
production run; `nofuel` is how those two fields are read. `wasm_ops` is the
fuel subtraction and reports -1 under it.

`PYRE_FBW_DESCENT_SCAN_OFF` disables the descent's un-lowered-helper scan
(`descent_unlowered_helper_scan_enabled`), so a builtin body holding a symbolic-fnaddr
residual call is attempted rather than refused before the descent starts.  The
attempted rollback is currently observable in `test_pickle` and `test_hashlib`,
so the scan remains the correctness default.  Same shape and same reason as
`PYRE_WALKABORT_OFF`: the switch keeps the unsafe arm available for diagnosis.

`PYRE_GC_SIZE_AUDIT` makes `finish_alloc_in_oldgen` panic, with a captured
backtrace, when the block it just carved is smaller than the declared size of
the type its header names. It is the discriminator between a header stamped
wrong at allocation and a genuine use-after-free: the collector's own
`GC BUG` panics fire a whole major later and name the freed object, not the
site that mis-sized it. Varsize and unregistered type ids are skipped, so it
answers only where the declared size is authoritative. It retires if the
check becomes unconditional.

`PYRE_ALLOCSITES` enables stack attribution in the standalone `allocsites`
example; it is unset by default. Its `AFTER`, `BUDGET`, `EVERY`, and `ROWS`
value knobs bound the capture window, sampling rate, and report size. This is a
diagnostic tool rather than a temporary runtime experiment, so it retires only
if the example itself is removed.

`PYRE_VSTACK_EXACT_AUDIT` dumps the codewriter's per-emission Python-PC
segmentation table at build time; it is a report with no ON behaviour.

`PYRE_UNJOURNALED_SITE` names the site and the call opcode behind the
walk-level "this walk still owes an effect" flag, which six call sites set and
the flag itself keeps no provenance for. It is the second half of a two-step
read: `PYRE_FBW_CENSUS` finds the walks that ended `committed=false` with
unrecoverable effects, and this one says which residual decline put them there.
It goes when the flag carries its own provenance.

`PYRE_PORTAL_METATRACE` drives one metainterp-owned walk over the build-time
jd0 portal jitcode after the selected admitted back-edge and prints the
`[jd0-mt]` summary. An aborted walk
finishes its live MIFrames through the blackhole before returning to the
native portal; an incomplete generated instruction is a failed probe, not
permission to replay its Python opcode. Terminal-return and compiled-exit
coverage are still prerequisites for enabling this path in ordinary warmstate.
It is unset by default and retires when that migration completes.

`PYRE_PORTAL_INTERPRET` makes `compile_and_run_once` trace an admitted loop by
running `MetaInterp::interpret` over the build-time portal jitcode (the
`pyjitpl.py _compile_and_run_once` shape) instead of the bytecode walker. An
abort blackholes the live framestack to the end of the portal iteration. It is
unset by default; the walker stays the default path until the interpret path
passes the synthetic suite, and the gate retires with the walker.

`PYRE_LOOP_CENSUS` prints one `[loop-census] <arm> <name>` line per compiled
trace, naming it through `get_printable_location` — the JitDriver green-key
hook ported for parity in `pyre-jit`. Unlike the rest of this section it has a
gate consumer, not just a reader: `check.py` sets it on every selfcheck run and
grades the run against each fixture's `# pyre-check: selfcheck-compiles=`
header, so retiring it would silently un-gate those fixtures. It goes when a
compiled trace carries its own identity somewhere a gate can read without a
diagnostic env var.

`PYRE_CHECK_INHERIT_ENV` is the other odd one: an A/B switch, not a report.
`check.py` starts a benchmark child from an allowlisted environment because the
inherited one is startup allocation and moves `guard_failures`; setting the
gate restores the whole-environment copy, so the size of that effect stays
measurable on one binary. It goes when the allowlist stops being the thing
under measurement.

### §6d — Default-ON safety controls

| gate | behavior | retirement condition |
|---|---|---|
| `PYRE_LLBC_STRICT` | treats stale frozen LLBC artifacts as an error; setting it to `0` demotes the error to a warning | retain while the build consumes frozen LLBC artifacts |


## §7 — Additional runtime diagnostics

| gate | default polarity | what it gates / retirement condition |
|---|---|---|
| `PYRE_RTYPER_VERBOSE` | OFF | setting it to `1` enables prepass diagnostics and two-phase rtyper divergence context, including the source operation and annotations, as an alias of `MAJIT_RTYPER_VERBOSE`; retain while those rtyper diagnostics are useful, remove with their readers |
| `PYRE_GC_SIZE_AUDIT` | OFF | panics when a block is stamped with a type id whose declared payload is larger than the block's own extent, at the allocation that stamps it rather than in whichever later collection reads the neighbouring block as a field (varsize types are exempt); retire when every allocator derives the size from the type id it stamps, so the two cannot disagree |
| `PYRE_GC_GATE_BASE` | VALUE | names the upstream commit `scripts/check-gc-root-brackets.py` measured its numbers over, so a backlog raised by code the baseline never saw is reported rather than charged to the branch; the workflow supplies it because a CI checkout is shallow, holds no `main` ref and has its merge commit's parent list truncated away, leaving nothing in the repository able to answer; retire when the gate's job checks out enough history for `git merge-base` to name the base itself |
| `PYRE_EXIT_FRAME_DIAG` | OFF | prints one line per `exit_frame_with_exception` delivery to a frame's own exception table, naming the site and the verdict `exit_frame_handler_needs_unwritten_stack` reached there, passes included so a refusal is a share of something; retire when the handler search moves inside the trace and the two delivery sites become one |
| `PYRE_GC_STRESS_CHILD` | OFF | the gc_stress harness's per-test child-process marker (`pyre/pyre-jit/tests/gc_stress.rs`): unset, the parent re-execs that test; set, this process is the child and runs the case on its worker thread. Not a product switch |
| `PYRE_STAMP_GC_CHILD` | OFF | the GC tid-stamping tests' one-test child-process marker (`pyre/pyre-jit-trace/src/jitcode_runtime.rs` `run_stamp_test_in_child`): unset, the parent re-execs the named test with `--exact --test-threads=1`; set to that test's name, this process is the child and runs its body with no collector installed yet. Not a product switch |
| `PYRE_MINTED_GC_CHILD` | OFF | the minted-exception-class tests' one-test child-process marker (`pyre/pyre-jit-trace/src/minted_exception_classes.rs` `run_in_child`): unset, the parent re-execs the named collecting test with `--exact --test-threads=1`; set to that test's name, this process is the child and runs its body. Not a product switch |
| `PYRE_DECLARED_GROUP_CENSUS` | OFF | prints, once per process after `publish_packed_parent_layouts` forces the declared descr groups, each declared STRUCT's field list next to its `descr_layouts.bin` record under the same key (per-field first differing attribute, shipped-only fields, which source produced the listed `all_fielddescrs`); retire when no declared group mints its own field list and every STRUCT takes the shipped `heaptracker.all_fielddescrs` list |

## Summary

| bucket | count |
|---|---|
| not gates (identifiers) | 12 |
| live default-ON, kept until epic closes | 8 |
| diagnostics (OFF) | ~35 |
| default-OFF experiments | 2 |
| config / value / master | ~17 |
| test harness | 1 |
