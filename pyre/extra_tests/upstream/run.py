#!/usr/bin/env python3
"""Runner for the vendored PyPy `extra_tests/` tree at the repository root.

Those files are upstream's, not ours: they are left where they are and run in
place through `driver.py`, which supplies the small slice of the pytest API
they use.  Nothing is copied into `pyre/extra_tests/`.

Only the files named in `ENABLED` run.  The tree carries 60+ files covering
surface pyre has not reached yet, and a runner that reddens on all of them
would report nothing; a file joins the list once it passes under CPython and
under the pyre backends.

Usage:
    python3 pyre/extra_tests/upstream/run.py [--dynasm-only|--cranelift-only]
                                             [--cpython-only]
                                             [--filter SUBSTRING]
                                             [--timeout SECONDS]
                                             [--all] [--list]

Exit code is 0 iff every (file, backend) pair passed.  `--all` ignores
`ENABLED` and runs the whole vendored tree; it is a survey switch, not a gate.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import runner_common as common  # noqa: E402
from runner_common import ROOT  # noqa: E402

UPSTREAM = ROOT / "extra_tests"
DRIVER = HERE / "driver.py"

# `driver.py`'s exit code for a file in which no test ran.
NOTHING_RAN = 3


class Entry(NamedTuple):
    name: str
    # The `os.name` the file needs; None runs everywhere.
    os_name: str | None = None
    # Backends on which the file opts out as a whole.
    opts_out_on: tuple[str, ...] = ()


# Vendored upstream files that pass here.  Add a file after checking it passes under CPython
# and every pyre backend; `--all` shows what the rest do.
ENABLED = [
    # `spawnv`/`spawnve` are noop stubs under `nt` (interp_posix.rs:1292 — the
    # module owns those names on Windows and there is no implementation behind
    # them), so `test_spawnv`'s `ret == 42` is not a Windows expectation.
    Entry("test_os.py", "posix"),
    # PyPy #5578.  CPython skips the file (`importorskip('_pypy_abi3_tags')`);
    # pyre runs the tag tests and skips the loader-only ones when cpyext is off.
    Entry("test_abi3_tags.py", opts_out_on=("cpython",)),
]


def _files(args: argparse.Namespace) -> tuple[list[Entry], int]:
    """Selected files, and how many `ENABLED` entries this platform skipped."""
    if args.all:
        candidates = [Entry(p.name) for p in sorted(UPSTREAM.glob("test_*.py"))]
    else:
        candidates = ENABLED
    out: list[Entry] = []
    off_platform = 0
    for entry in candidates:
        if not (UPSTREAM / entry.name).is_file():
            raise SystemExit(f"missing vendored test file: {UPSTREAM / entry.name}")
        if args.filter and args.filter not in entry.name:
            continue
        if entry.os_name is not None and os.name != entry.os_name:
            off_platform += 1
            continue
        out.append(entry)
    return out, off_platform


def _run(backend: str, cmd: list[str], entry: Entry, timeout: int) -> tuple[bool, str]:
    outcome = common.invoke(cmd + [str(DRIVER)], UPSTREAM / entry.name, timeout, cwd=ROOT)
    if outcome.code == common.oracle_cache.TIMEOUT_CODE:
        return False, "timeout"
    out = outcome.stdout.strip().splitlines()
    err = outcome.stderr.strip().splitlines()
    detail = (out or err or [""])[-1]
    if outcome.code == NOTHING_RAN and backend not in entry.opts_out_on:
        return False, f"no test ran: {detail}"
    if outcome.code in (0, NOTHING_RAN):
        return True, detail
    return False, f"rc={outcome.code} {detail}"


def _runners(args: argparse.Namespace) -> list[tuple[str, list[str]]]:
    runners = []
    if not args.dynasm_only and not args.cranelift_only:
        runners.append(("cpython", [common.cpython()]))
    if not args.cpython_only:
        runners += [
            (backend, [path])
            for backend, path in common.pyre_binaries(args.dynasm_only, args.cranelift_only)
        ]
    return runners


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dynasm-only", action="store_true")
    parser.add_argument("--cranelift-only", action="store_true")
    parser.add_argument("--cpython-only", action="store_true")
    parser.add_argument("--all", action="store_true",
                        help="run the whole vendored tree, not just ENABLED")
    parser.add_argument("--filter", default=None,
                        help="run only files whose name contains this substring")
    parser.add_argument("--timeout", type=int, default=120,
                        help="per-file timeout in seconds (default 120)")
    parser.add_argument("--list", action="store_true",
                        help="list files that would run, then exit")
    args = parser.parse_args()

    files, off_platform = _files(args)
    if args.list:
        for entry in files:
            print(entry.name)
        return 0

    if not files:
        print("no vendored extra_tests files selected", file=sys.stderr)
        return 1
    runners = _runners(args)

    print(f"runners: {[name for name, _ in runners]}")
    print(f"files:   {len(files)}"
          + (f" ({off_platform} skipped on {os.name})" if off_platform else ""))
    print()

    fails: list[tuple[str, str, str]] = []
    passes: dict[str, int] = {name: 0 for name, _ in runners}

    for entry in files:
        row = [f"  {entry.name:<34s}"]
        for backend, cmd in runners:
            ok, detail = _run(backend, cmd, entry, args.timeout)
            row.append(f"{backend}={'OK' if ok else 'FAIL'}")
            if ok:
                passes[backend] += 1
            else:
                fails.append((entry.name, backend, detail))
            # The tail carries the ran/skipped counts, on a pass as well.
            row.append(f"({detail})")
        print(" ".join(row))

    print()
    print("Summary:")
    for backend, _ in runners:
        print(f"  {backend:<10s}  {passes[backend]:>3d}/{len(files)} passed")
    for name, backend, detail in fails:
        print(f"  FAIL {name} [{backend}] {detail}")

    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
