#!/usr/bin/env python3
"""Runner for pyre-authored extra_tests snippets.

Runs every `*.py` under `pyre/extra_tests/snippets/` against:
  - CPython (the system `python3`),
  - pyre-dynasm (release build),
  - pyre-cranelift (release build, if present).

A snippet passes when the process exits with code 0.  Unlike
`pyre/parity_tests/run.py` we do NOT require a trailing "OK" line.

The interpreter's cwd is set to the snippets directory so the local
`testutils.py` import succeeds.

Usage:
    python3 pyre/extra_tests/run.py [--dynasm-only|--cranelift-only]
                                    [--cpython-only]
                                    [--gated-only]
                                    [--filter SUBSTRING]
                                    [--timeout SECONDS]
                                    [--list]

Exit code is 0 iff every (script, backend) pair passed.  `--gated-only`
selects the `# pyre-check: gate=1` subset, which is green everywhere and
is what CI blocks on.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
SNIPPETS = HERE / "snippets"
ROOT = HERE.parent.parent
TARGET_RELEASE = ROOT / "target" / "release"

EXE = ".exe" if sys.platform == "win32" else ""
PLATFORMS_PREFIX = "# pyre-check: platforms="

# A snippet carrying `# pyre-check: gate=1` is green on every backend and is
# expected to stay that way, so CI runs the marked subset (`--gated-only`) as
# a hard gate.  Language, builtin, and stdlib behaviour already covered by
# `lib-python/3/test/` belongs there, not in this directory.
GATE_PREFIX = "# pyre-check: gate="

# Snippet basenames that are not standalone test files (helpers /
# scaffolding imported by other snippets).  Skip them from the run.
NON_TEST_FILES = {
    "testutils.py",
}


def _scripts(filter_substring: str | None, gated_only: bool = False) -> list[Path]:
    out: list[Path] = []
    for p in sorted(SNIPPETS.glob("*.py")):
        if p.name in NON_TEST_FILES:
            continue
        header = p.read_text(encoding="utf-8").splitlines()[:20]
        marker = next((line for line in header if line.startswith(PLATFORMS_PREFIX)), None)
        if marker is not None:
            platforms = {
                item.strip()
                for item in marker[len(PLATFORMS_PREFIX):].split(",")
            }
            if sys.platform not in platforms:
                continue
        if gated_only:
            gate = next((line for line in header if line.startswith(GATE_PREFIX)), None)
            if gate is None or gate[len(GATE_PREFIX):].strip() != "1":
                continue
        if filter_substring and filter_substring not in p.name:
            continue
        out.append(p)
    return out


def _run(cmd: list[str], script: Path, timeout: int) -> tuple[bool, str, str]:
    try:
        proc = subprocess.run(
            cmd + [str(script)],
            cwd=SNIPPETS,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as expired:
        captured = expired.stderr or ""
        if isinstance(captured, bytes):
            captured = captured.decode("utf-8", "replace")
        return False, f"timeout after {timeout}s", captured
    if proc.returncode == 0:
        return True, "", ""
    err = proc.stderr.strip().splitlines()
    last_err = err[-1] if err else ""
    return False, f"rc={proc.returncode} {last_err}", proc.stderr


def _runners(args: argparse.Namespace) -> list[tuple[str, list[str]]]:
    runners: list[tuple[str, list[str]]] = []
    cpython = os.environ.get("PYRE_CHECK_PYTHON3") or "python3"
    if not args.dynasm_only and not args.cranelift_only:
        runners.append(("cpython", [cpython]))
    if args.cpython_only:
        return runners
    dynasm = TARGET_RELEASE / f"pyre-dynasm{EXE}"
    cranelift = TARGET_RELEASE / f"pyre-cranelift{EXE}"
    if not args.cranelift_only and dynasm.exists():
        runners.append(("dynasm", [str(dynasm)]))
    if not args.dynasm_only and cranelift.exists():
        runners.append(("cranelift", [str(cranelift)]))
    return runners


def _run_script(
    script: Path,
    runners: list[tuple[str, list[str]]],
    timeout: int,
) -> tuple[str, list[str], list[tuple[str, bool, str, str]]]:
    name = script.name
    row = [f"  {name:<38s}"]
    outcomes: list[tuple[str, bool, str, str]] = []
    for backend, cmd in runners:
        ok, detail, captured = _run(cmd, script, timeout)
        mark = "OK" if ok else "FAIL"
        row.append(f"{backend}={mark}")
        outcomes.append((backend, ok, detail, captured))
    return name, row, outcomes


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dynasm-only", action="store_true")
    parser.add_argument("--cranelift-only", action="store_true")
    parser.add_argument("--cpython-only", action="store_true")
    parser.add_argument("--filter", default=None,
                        help="run only scripts whose name contains this substring")
    parser.add_argument("--gated-only", action="store_true",
                        help="run only scripts marked `# pyre-check: gate=1` "
                             "(the set CI blocks on)")
    parser.add_argument("--timeout", type=int, default=30,
                        help="per-script timeout in seconds (default 30)")
    parser.add_argument("--jobs", "-j", type=int, default=os.cpu_count() or 1,
                        help="parallel worker threads (default: CPU count)")
    parser.add_argument("--list", action="store_true",
                        help="list scripts that would run, then exit")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="print pass/fail for every (script, backend)")
    args = parser.parse_args()

    scripts = _scripts(args.filter, args.gated_only)
    if args.list:
        for s in scripts:
            print(s.name)
        return 0

    runners = _runners(args)
    if not scripts:
        print("no extra_tests scripts found", file=sys.stderr)
        return 1
    if not runners:
        print("no runners enabled", file=sys.stderr)
        return 1

    jobs = max(1, args.jobs)
    print(f"runners: {[name for name, _ in runners]}")
    print(f"scripts: {len(scripts)} (jobs={jobs})")
    if args.gated_only:
        print("filter:  gate=1 only")
    if args.filter:
        print(f"filter:  {args.filter!r}")
    print()

    fails_per_runner: dict[str, list[tuple[str, str, str]]] = {n: [] for n, _ in runners}
    passes_per_runner: dict[str, int] = {n: 0 for n, _ in runners}

    def _exec(script: Path) -> tuple[str, list[str], list[tuple[str, bool, str, str]]]:
        return _run_script(script, runners, args.timeout)

    def _record(
        name: str,
        row: list[str],
        outcomes: list[tuple[str, bool, str, str]],
    ) -> None:
        for backend, ok, detail, captured in outcomes:
            if ok:
                passes_per_runner[backend] += 1
            else:
                fails_per_runner[backend].append((name, detail, captured))
        if args.verbose or any(part.endswith("=FAIL") for part in row[1:]):
            print(" ".join(row))

    if jobs == 1:
        for script in scripts:
            _record(*_exec(script))
    else:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            for result in pool.map(_exec, scripts):
                _record(*result)

    print()
    print("Summary:")
    for backend, _ in runners:
        passed = passes_per_runner[backend]
        total = len(scripts)
        print(f"  {backend:<10s}  {passed:>3d}/{total} passed")

    total_fails = sum(len(v) for v in fails_per_runner.values())
    if total_fails:
        _report_failures(fails_per_runner)
        return 1
    return 0


def _report_failures(fails_per_runner: dict[str, list[tuple[str, str, str]]]) -> None:
    """Print every failure's reason and captured output after the summary.

    A `FAIL` mark on its own names no cause, so a CI log that ends in one
    leaves rerunning the job as the only way to learn what happened.  Last and
    on stdout, the same shape `parity_tests/run.py` reports: a reader reaches
    the reason without scrolling back through the table.
    """
    print()
    print("=" * 72)
    for backend, failures in fails_per_runner.items():
        for name, reason, captured in failures:
            print()
            print(f"  {name} [{backend}]: {reason}")
            for line in captured.strip().splitlines():
                print(f"      {line}")
    print("=" * 72)


if __name__ == "__main__":
    sys.exit(main())
