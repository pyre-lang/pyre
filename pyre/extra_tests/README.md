# pyre/extra_tests

Pure-Python snippet tests for CPython-compatibility gaps that the vendored
CPython suite (`lib-python/3/test/`) does not pin, and that do not belong to a
JIT, GC, or PyPy-internal parity suite.

Each `snippets/*.py` is a self-contained script that asserts a small
piece of CPython semantics.  A snippet "passes" when the interpreter
exits with code 0 and prints what CPython prints.  Language, builtin, and stdlib behaviour already
covered by `lib-python/3/test/` lives there, not here.

## Running

```sh
python3 pyre/extra_tests/run.py            # all three backends
python3 pyre/extra_tests/run.py --cpython-only
python3 pyre/extra_tests/run.py --gated-only   # the set CI blocks on
python3 pyre/extra_tests/run.py --filter builtin_dict
python3 pyre/extra_tests/run.py -v         # show every (script, backend)
```

A snippet that is green under CPython **and** both backends declares
`# pyre-check: gate=1` on its first line; CI runs exactly that subset
(`--gated-only`) and a red run there blocks the merge.  Add the marker
only after checking all three.  A snippet without it states
`# pyre-check: ungated: <reason>`; the runner rejects one with neither.

CPython 3.15 runs beside every backend, `--dynasm-only` included, as the
reference for the printed output.  The runner rejects a `# pyre-check:`
directive it does not know.

The runner sets `cwd` to `snippets/` so `from testutils import ...`
works.  `testutils.py` is the helper module shipped with the snippets
(`assert_raises`, `TestFailingBool`, etc.).

Do not name a snippet after a stdlib module it or another snippet imports.
For example, `pickle_accelerator.py` must not be called `_pickle.py`: CPython
builds that load `_pickle` as an extension search the snippets directory first,
while builds with a builtin `_pickle` hide that collision.

## Layout

- `snippets/` — pyre-authored CPython-compatibility gaps that the
  vendored CPython suite does not already pin. They carry
  `# pyre-check: gate=1`, which is what CI runs.  Runner:
  `pyre/extra_tests/run.py`.
- `parity_tests/` — pyre-authored scripts reserved for specific PyPy/JIT/GC
  invariants with no existing owner in `snippets/`, root `extra_tests/`,
  `lib-python/3/test/`, or `bench/synth/`. General language, builtin, and
  stdlib behavior belongs in `lib-python/3/test/`; a JIT census or performance
  target belongs in `bench/synth/`. Extend an existing owner instead of
  mirroring it here. Each parity script states both the missing CPython-suite coverage and
  the JIT/GC/PyPy-internal reason it remains here; the runner rejects missing
  header fields. Cite upstream by symbol, not a line number. Passing requires
  `exit 0`, a final stdout line of `OK`, and the same stdout as CPython
  (`# pyre-check: stdout-differs: <reason>` lifts the last one). A
  transcript whose value is graded by the synth runner stays in `bench/synth/`
  instead of being copied here. Runner:
  `pyre/extra_tests/parity_tests/run.py`.
- `pip/` — one stateful end-to-end sequence rather than a corpus: a release
  binary is driven through `-m venv`, `ensurepip`, a wheel install, a PEP 517
  build under real isolation, the console script and metadata that install
  produced, and an uninstall.  Everything it resolves is a wheel the checkout
  already carries (`lib-python/3/ensurepip/_bundled`, `lib-python/3/test/wheeldata`),
  so it never reaches an index — and one of its checks asserts that by
  requiring a plain `pip download` to fail.  It sits apart from `snippets/`
  because it is stateful, because it needs a per-check timeout an order of
  magnitude larger, and because the reference interpreter is not a comparand
  here: pip succeeding under CPython says nothing about pyre, so CPython is
  used only as a control, and only after something has already failed, to
  separate a runtime defect from a rotted fixture.  Runner:
  `pyre/extra_tests/pip/run.py`.
- `upstream/` — no tests of its own: a runner plus a driver for the
  vendored PyPy tree at the repository **root** `extra_tests/`.  Those
  files stay where upstream put them and run in place, so anything they
  already cover does not get rewritten under `parity_tests/`.
  Runner: `pyre/extra_tests/upstream/run.py`.

The runners share `runner_common.py`: backend discovery (pyre-dynasm +
pyre-cranelift, plus cpython where a reference comparison is the point), the
header directives and the stdout comparison.  A backend named by an `-only`
flag whose binary is missing fails the run, and so does a run that finds no
pyre binary.

## Running the pip gate

```sh
python3 pyre/extra_tests/pip/run.py                # every backend present
python3 pyre/extra_tests/pip/run.py --dynasm-only  # what CI runs
python3 pyre/extra_tests/pip/run.py --keep         # keep the working tree
python3 pyre/extra_tests/pip/run.py --with-network # also resolve from a real index
```

Each backend gets its own temporary tree, kept and named on failure.  The
fixtures are copied into it before anything is built, because installing from
a source directory writes build artefacts beside it.  `--with-network` adds
the one thing the gate cannot assert offline — that an index answers over TLS
— and is never what CI runs, so a package server being down cannot turn a
merge red.

No version is written down: the pip and setuptools versions come from the
filenames of the wheels in the checkout, so a stdlib sync that bumps either
needs no edit here.

## The vendored root `extra_tests/`

Those files are pytest modules: module-level `test_*` functions,
`pytest.raises`, `pytest.skip`.  The `pytest.py` / `_pytest/` copy
vendored beside them predates 3.12 and imports `imp`, so it loads under
neither interpreter, and no pytest is installed.  `upstream/driver.py`
registers a `pytest` module in `sys.modules` carrying `raises`, `skip`
and `fail`, then executes one file's tests in place:

```sh
python3 pyre/extra_tests/upstream/run.py              # the enabled set
python3 pyre/extra_tests/upstream/run.py --all        # survey the whole tree
./target/release/pyre-dynasm \
    pyre/extra_tests/upstream/driver.py extra_tests/test_os.py
```

`run.py`'s `ENABLED` list is what the gate runs; `--all` is a survey
switch.  Surveyed 2026-08-09 with `--all --cpython-only`: **11 of 59**
files run under CPython at all.  The other 48 need pytest surface the
shim does not carry (`mark`, `fixture`, `importorskip`), a third-party
package (`hypothesis`, `cffi`, `greenlet`), or a module that is PyPy's
(`_structseq`, `_immutables_map`).  Widening `ENABLED` means checking a
file against CPython and every pyre backend first.

## Source

`snippets/` holds pyre-authored CPython-compatibility gaps. Language, builtin,
and stdlib behaviour already covered by `lib-python/3/test/` stays there.
Only JIT/GC/PyPy-internal additions belong in `parity_tests/`.
