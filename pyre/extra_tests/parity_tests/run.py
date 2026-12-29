#!/usr/bin/env python3
"""Parity baseline runner.

Runs every script under `pyre/extra_tests/parity_tests/` against:
  - CPython 3.15 (`PYRE_CHECK_PYTHON3`, else `python3.15` on PATH),
  - the pyre-dynasm binary (release build),
  - the pyre-cranelift binary (release build, if present).

A script passes when:
  - the process exits with code 0,
  - the last non-empty stdout line equals "OK",
  - a pyre backend prints the same stdout as CPython.

What a script prints is therefore part of what it asserts. One that prints
something the two are not meant to agree on says what in its header:

    # pyre-check: stdout-differs: <what is printed, and why it differs>

Any divergence between CPython and a pyre backend is a parity
regression: the runtime has drifted from CPython observable
semantics.

A script whose subject is platform-specific names the platforms it
applies to in its header (`# pyre-check: platforms=linux,darwin`) and is
skipped elsewhere.

PyPy runs too when one is on PATH, as a cross-check rather than a
reference: it is a second implementation of the same language, so it
catches a script that pins something pyre and CPython agree on only by
accident. PyPy 7.3.x implements CPython 3.11, so a script pinning
behaviour introduced later — or pinning something PyPy does its own way —
cannot hold there and says so in its header:

    # pyre-check: pypy-diverges[<exception>]: <what this pins, and what
    # pypy3 reports>

A script carrying that must fail under PyPy with the named exception and a
script without it must pass, so the directive cannot quietly outlive the
divergence it names, nor stand in for another failure. `[*]` accepts any
failure; it is for a script whose platform the author could not measure.

A script whose defect is only reachable under a particular runtime
configuration declares it with one or more

    # parity-env: NAME=VALUE

lines, which are added to the environment of every runner for that script
only. Without this a script can keep passing after the shape it exercises
stops being reachable, i.e. cover nothing while still looking green. PyPy
does not get the `PYPY_GC_*` ones of a script that pins a nursery below 4 MiB:
they size pyre's collector, and PyPy's own collector reads the same names.

A fix that ships ON, with a switch that restores the defect, has an arm
nothing runs: the corpus covers the fix, and the switch is exercised once by
whoever measured it. A script names that arm with

    # pyre-check: regresses-under[<exception>]: NAME=VALUE [NAME=VALUE ...] -- <reason>

and is then run a second time on each pyre backend with those names set,
where it must FAIL with that exception. Passing there is reported as XPASS, the same way a
`pypy-diverges` script that starts passing is: either the switch stopped
changing the answer, or the script stopped reaching the shape, and both
turn the default-ON run green for a reason its header no longer states.

Usage:
    python3 pyre/extra_tests/parity_tests/run.py
        [--dynasm-only|--cranelift-only] [--gc-poison]
        [--filter SUBSTRING] [--timeout SECONDS]

A named backend whose binary is missing stops the run, and so does a run
that finds no pyre binary at all.

`PYRE_CHECK_PYPY3` names the PyPy binary; setting it empty turns the
cross-check off.

`--gc-poison` fills reclaimed nursery bytes with a poison pattern for the
pyre backends. A dangling reference into reclaimed nursery memory usually
still decodes as a plausible object, so without poison that whole class of
GC defect passes silently; with it the run aborts at the first stale read.

Exit code is 0 iff every (script, backend) pair passed.
"""

from __future__ import annotations

import argparse
import os
import shutil
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE.parent))
import runner_common as common  # noqa: E402
from runner_common import ROOT, oracle_cache  # noqa: E402

CPYTHON_GAP_PREFIX = "# CPython-suite gap:"
PARITY_REASON_PREFIX = "# parity-tests reason:"

# `requires-modules` is a note to the reader here: this runner drives the
# product build, which has them all.
DIRECTIVES = {
    "platforms", "stdout-differs", "pypy-diverges", "regresses-under", "requires-modules",
}

# The CPython version PyPy implements, which is what makes it a cross-check and
# not a second reference: it is three releases behind the one these scripts
# pin. A PyPy on some other target has not been classified against this corpus,
# so the lane skips rather than reporting what it found.
PYPY_TARGET = (3, 11)


def _scripts(filter_substring: str | None) -> tuple[list[Path], list[Path]]:
    """The scripts to run on this platform, and the ones skipped."""
    out = []
    skipped = []
    for p in sorted(HERE.glob("*.py")):
        if p.name == "run.py":
            continue
        common.check_directives(p, DIRECTIVES)
        header = common.header(p)
        missing = [
            prefix
            for prefix in (CPYTHON_GAP_PREFIX, PARITY_REASON_PREFIX)
            if not any(line.startswith(prefix) for line in header)
        ]
        if missing:
            names = ", ".join(missing)
            raise RuntimeError(f"{p.name}: missing parity header field(s): {names}")
        # Read here for the raise alone. The arms below read them again, and an
        # unparseable directive there would arrive as a traceback out of the
        # middle of the table.
        _regresses_under(p)
        _pypy_divergence(p)
        if filter_substring and filter_substring not in p.name:
            continue
        (out if common.runs_here(p) else skipped).append(p)
    return out, skipped


_PYPY_DIVERGES = re.compile(r"^# pyre-check: pypy-diverges\[([\w.*]+)\]: *(\S.*)$")


def _pypy_divergence(script: Path) -> tuple[str, str] | None:
    """The exception PyPy ends this script with, and why, if it declares one."""
    for line in common.header(script):
        if not line.startswith("# pyre-check: pypy-diverges"):
            continue
        parsed = _PYPY_DIVERGES.match(line)
        if parsed is None:
            raise SystemExit(
                f"{script.name}: needs `# pyre-check: pypy-diverges[<exception>]: "
                f"<reason>`, got: {line}"
            )
        return parsed[1], parsed[2]
    return None


_ENV_DIRECTIVE = re.compile(r"^#\s*parity-env:\s*(\w+)=(\S*)\s*$", re.MULTILINE)


def _script_env(script: Path) -> dict[str, str]:
    """Environment a script pins for itself with `# parity-env: NAME=VALUE`."""
    text = script.read_text(encoding="utf-8", errors="replace")
    return {m.group(1): m.group(2) for m in _ENV_DIRECTIVE.finditer(text)}


_SIZE = re.compile(r"(\d+)([kmg]?)b?", re.IGNORECASE)


def _pypy_env(pinned: dict[str, str]) -> dict[str, str]:
    """What a script pins for PyPy.

    A nursery below PyPy's own default of 4 MiB is there to make pyre collect
    often, and the `PYPY_GC_*` pins of such a script are withheld. A script
    that keeps the nursery at that size or above pins when a major collection
    runs, which PyPy has to follow too.
    """
    size = _SIZE.fullmatch(pinned.get("PYPY_GC_NURSERY", ""))
    unit = {"": 1, "k": 1 << 10, "m": 1 << 20, "g": 1 << 30}
    if size and int(size[1]) * unit[size[2].lower()] >= 4 << 20:
        return pinned
    return {name: value for name, value in pinned.items() if not name.startswith("PYPY_GC_")}


REGRESSES_UNDER_PREFIX = "# pyre-check: regresses-under"

# `# pyre-check: regresses-under[<exception>]: NAME=VALUE [NAME=VALUE ...] -- <reason>`.
# The reason is part of the syntax rather than a convention: this directive
# asserts a failure, and a failure nobody wrote down reads as the script being
# broken by whoever next runs it.
_REGRESSES_UNDER = re.compile(
    r"^#\s*pyre-check:\s*regresses-under\[([\w.*]+)\]:\s*"
    r"((?:\w+=\S*\s+)*\w+=\S*)"
    r"\s+--\s+(\S.*?)\s*$"
)


def _regresses_under(script: Path) -> list[tuple[str, dict[str, str], str]]:
    """(exception, configuration, reason) for each arm that has to fail.

    Raises on a directive that does not parse, so a typo reads as an authoring
    error rather than as a script that quietly declares nothing.
    """
    out = []
    for line in common.header(script):
        if not line.startswith(REGRESSES_UNDER_PREFIX):
            continue
        parsed = _REGRESSES_UNDER.match(line)
        if parsed is None:
            raise RuntimeError(
                f"{script.name}: `{REGRESSES_UNDER_PREFIX}[<exception>]:` needs "
                f"`NAME=VALUE [NAME=VALUE ...] -- <reason>`, got: {line.strip()}"
            )
        settings = dict(pair.split("=", 1) for pair in parsed[2].split())
        out.append((parsed[1], settings, parsed[3]))
    return out


class Failure(NamedTuple):
    """One (script, runner) pair that did not pass, and the evidence."""

    script: str
    backend: str
    # What the runner concluded, in one line — fits beside the table row.
    reason: str
    # The child's stderr, verbatim. A traceback is the answer to "why", and it
    # only reads as one when its own line breaks survive.
    stderr: str


def _verdict(outcome: common.Outcome, timeout: int) -> tuple[bool, str, str]:
    """Whether the script passed, why it did not, and the child's stderr.

    The reason is kept apart from the stderr rather than formatted into it: a
    `repr` of a whole traceback is one unreadable line, and the run wants the
    short verdict beside the row and the traceback in the report at the end.
    """
    code, stdout, stderr, _cached = outcome
    if code == oracle_cache.TIMEOUT_CODE:
        return False, f"timed out after {timeout}s", stderr
    lines = [line for line in stdout.splitlines() if line.strip()]
    last = lines[-1] if lines else ""
    if code == 0 and last == "OK":
        return True, "", ""
    if code == 0:
        # The script ran to completion and never announced itself. Reporting
        # this as `rc=0 last=''` reads like an interpreter that produced
        # nothing, and it is reported once per runner, so three of them make a
        # sound fixture that forgot its last line look like a pyre failure.
        reason = f"exited 0 without a final 'OK' line (last non-empty line {last!r})"
    else:
        reason = f"exited {code} (last non-empty stdout line {last!r})"
    return False, reason, stderr


PYPY_PROBE = (
    "import sys; print(sys.implementation.name); "
    "print(sys.version_info[0], sys.version_info[1]); print(sys.executable)"
)


def _pypy() -> tuple[str | None, str]:
    """The PyPy to cross-check against, and why there is none when there isn't.

    Unlike `runner_common.cpython` this never stops the run: PyPy is a
    cross-check, and a host without one still measures everything the references can decide.
    Which is also why its absence is announced — a lane that silently does not
    run reads exactly like a lane that ran and agreed.
    """
    named = os.environ.get("PYRE_CHECK_PYPY3")
    if named is not None and not named.strip():
        return None, "PYRE_CHECK_PYPY3 is set empty"
    candidate = named or "pypy3"
    if named is None and shutil.which(candidate) is None:
        return None, "no pypy3 on PATH"
    try:
        proc = subprocess.run(
            [candidate, "-c", PYPY_PROBE], capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.SubprocessError):
        return None, f"{candidate} did not run"
    lines = (proc.stdout or "").splitlines()
    if proc.returncode != 0 or len(lines) < 3:
        return None, f"{candidate} did not report its version"
    if lines[0].strip() != "pypy":
        return None, f"{candidate} is {lines[0].strip()}, not pypy"
    try:
        version = tuple(int(part) for part in lines[1].split())
    except ValueError:
        return None, f"{candidate} did not report its version"
    if version != PYPY_TARGET:
        wanted = "%d.%d" % PYPY_TARGET
        return None, (
            "%s implements CPython %d.%d, and the `pypy-diverges` directives "
            "were classified against %s" % (candidate, *version, wanted)
        )
    return lines[2].strip() or candidate, ""


def _report(failures: list[Failure]) -> None:
    """The evidence for every failure, printed last and on stdout.

    Last because a CI log is read from its end, and the table above it is two
    hundred rows: a reader who has to scroll up for the reason reruns the job
    instead. On stdout because the table is — these lines used to go to stderr,
    which is unbuffered where a piped stdout is not, so the whole report
    arrived in the log *above* the run's own header and the last thing before
    the runner's non-zero exit was a passing row.
    """
    print("=" * 72)
    print(f"{len(failures)} failure(s)")
    for failure in failures:
        print()
        print(f"  {failure.script} [{failure.backend}]: {failure.reason}")
        for line in failure.stderr.strip().splitlines():
            print(f"      {line}")
    print("=" * 72)


def _annotate(failures: list[Failure]) -> None:
    """One GitHub Actions error annotation per failure.

    An annotation shows on the pull request and the job summary, so the
    reason survives even for a reader who never opens the log. The message is
    a single line by the format's own rule, so it carries the verdict and the
    exception line rather than the whole traceback.
    """
    for failure in failures:
        spoken = [line.strip() for line in failure.stderr.splitlines() if line.strip()]
        tail = spoken[-1] if spoken else ""
        message = f"{failure.backend}: {failure.reason}"
        if tail:
            message += f" | {tail}"
        escaped = message.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
        path = (HERE / failure.script).relative_to(ROOT).as_posix()
        print(f"::error file={path},title=parity::{escaped}")


class Runner(NamedTuple):
    """One interpreter the corpus is run against."""

    name: str
    cmd: list[str]
    env: dict[str, str] | None
    # Whether this runner reads pyre's own configuration. `regresses-under`
    # only says anything on one that does: every other runtime ignores the
    # name, passes, and would be reported as the control having gone dead.
    pyre: bool


def _runners(
    only_dynasm: bool, only_cranelift: bool, gc_poison: bool
) -> list[Runner]:
    binaries = common.pyre_binaries(only_dynasm, only_cranelift)
    common.require_jit_modules(binaries)
    pyre_env = {"MAJIT_GC_NURSERY_POISON": "1"} if gc_poison else None
    return [Runner("cpython", [common.cpython()], None, False)] + [
        Runner(backend, [path], pyre_env, True) for backend, path in binaries
    ]


def _run_script(
    script: Path,
    runners: list[Runner],
    pypy: str | None,
    store: Path | None,
    no_oracle_cache: bool,
    timeout: int,
) -> tuple[str, list[str], list[Failure]]:
    name = script.name
    pinned = _script_env(script)
    row: list[str] = [f"  {name:<36s}"]
    reasons: list[str] = []
    failures: list[Failure] = []
    reference = None
    for runner in runners:
        merged = {**(runner.env or {}), **pinned}
        env = merged or None
        if runner.name == "cpython":
            outcome = common.invoke_reference(
                "parity", runner.cmd[0], script, timeout, store, no_oracle_cache, env,
            )
        else:
            outcome = common.invoke(runner.cmd, script, timeout, env)
        ok, reason, err = _verdict(outcome, timeout)
        if ok and not runner.pyre:
            reference = outcome.stdout
        elif ok and reference is not None:
            err = common.stdout_difference(script, reference, outcome.stdout)
            if err:
                ok, reason = False, "stdout differs from the reference"
        tag = " (cached)" if outcome.cached else ""
        row.append(f"{runner.name}={'OK' if ok else 'FAIL'}{tag}")
        if not ok:
            failures.append(Failure(name, runner.name, reason, err))
            reasons.append(f"      {runner.name}: {reason}")
    for expected, settings, why in _regresses_under(script):
        spelled = " ".join(f"{key}={value}" for key, value in settings.items())
        for runner in runners:
            if not runner.pyre:
                continue
            outcome = common.invoke(
                runner.cmd,
                script,
                timeout,
                {**(runner.env or {}), **pinned, **settings},
            )
            ok, reason, err = _verdict(outcome, timeout)
            if not ok and common.failed_as_declared(expected, outcome.stderr):
                row.append(f"{runner.name}:regresses=xfail")
                continue
            if not ok:
                row.append(f"{runner.name}:regresses=FAIL")
                other = f"with {spelled} set: {reason}, not {expected}"
                failures.append(Failure(name, f"{runner.name} {spelled}", other, err))
                reasons.append(f"      {runner.name} [{spelled}]: {other}")
                continue
            # The default-ON run above is green either way, so this is the
            # only place the switch it depends on is measured at all.
            row.append(f"{runner.name}:regresses=XPASS")
            stale = (
                f"passed with {spelled} set, which its header says it "
                f"regresses under: {why!r} — either the switch stopped "
                f"changing the answer or the script stopped reaching the "
                f"shape, and the passing run above no longer covers it"
            )
            failures.append(Failure(name, f"{runner.name} {spelled}", stale, ""))
            reasons.append(f"      {runner.name} [{spelled}]: {stale}")
    if pypy is not None:
        declared = _pypy_divergence(script)
        outcome = common.invoke([pypy], script, timeout, _pypy_env(pinned) or None)
        ok, reason, err = _verdict(outcome, timeout)
        if declared is None:
            row.append(f"pypy={'OK' if ok else 'FAIL'}")
            if not ok:
                failures.append(Failure(name, "pypy", reason, err))
                reasons.append(f"      pypy: {reason}")
        elif ok:
            # The directive named a divergence that is no longer there, so
            # what it now does is exempt this script from the lane for a
            # reason that has stopped being true.
            row.append("pypy=XPASS")
            stale = (
                f"passed, but its header declares a divergence: {declared[1]!r} "
                f"— drop the `pypy-diverges` line"
            )
            failures.append(Failure(name, "pypy", stale, ""))
            reasons.append(f"      pypy: {stale}")
        elif common.failed_as_declared(declared[0], outcome.stderr):
            row.append("pypy=xfail")
        else:
            row.append("pypy=FAIL")
            other = f"{reason}, and its header declares {declared[0]}"
            failures.append(Failure(name, "pypy", other, err))
            reasons.append(f"      pypy: {other}")
    return " ".join(row), reasons, failures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dynasm-only", action="store_true")
    parser.add_argument("--cranelift-only", action="store_true")
    parser.add_argument("--gc-poison", action="store_true")
    parser.add_argument(
        "--no-oracle-cache",
        action="store_true",
        help="do not read cached CPython reference results (still write them)",
    )
    parser.add_argument("--filter", help="run only scripts whose name contains this substring")
    parser.add_argument("--timeout", type=int, default=30, help="seconds per script and runner")
    parser.add_argument(
        "--jobs",
        "-j",
        type=int,
        default=os.cpu_count() or 1,
        help="parallel worker threads (default: CPU count)",
    )
    args = parser.parse_args()

    # A piped stdout is block-buffered, so without line buffering the rows
    # arrive in the log in one burst at the end and a run that dies mid-way
    # names none of the scripts it got through. The encoding is pinned because
    # the report echoes a child's stderr, and several of these scripts are
    # about names no console codepage can spell — printing one of those on a
    # non-UTF-8 console used to kill the runner with a `UnicodeEncodeError`
    # instead of reporting the failure it was in the middle of explaining.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

    runners = _runners(args.dynasm_only, args.cranelift_only, args.gc_poison)
    pypy, pypy_off = _pypy()
    scripts, skipped = _scripts(args.filter)
    if not scripts:
        print("no parity test scripts found", file=sys.stderr)
        return 1

    store, cache_line = oracle_cache.resolve_store()
    jobs = max(1, args.jobs)
    print(f"runners: {[runner.name for runner in runners]}")
    print(cache_line)
    if pypy is None:
        print(f"pypy cross-check: off — {pypy_off}")
    else:
        print(f"pypy cross-check: {pypy}")
    print(f"scripts: {len(scripts)} (jobs={jobs})")
    for script in skipped:
        print(f"skipped ({sys.platform} not in its platforms): {script.name}")
    print()

    if store is not None:
        # Warm the one-time CPython sys.version probe before spawning workers.
        for runner in runners:
            if runner.name == "cpython":
                oracle_cache.python_version(runner.cmd[0])

    def _exec(script: Path) -> tuple[str, list[str], list[Failure]]:
        return _run_script(script, runners, pypy, store, args.no_oracle_cache, args.timeout)

    failures: list[Failure] = []
    if jobs == 1:
        results = (_exec(script) for script in scripts)
        for row_line, reasons, script_failures in results:
            failures.extend(script_failures)
            print(row_line)
            for line in reasons:
                print(line)
    else:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            for row_line, reasons, script_failures in pool.map(_exec, scripts):
                failures.extend(script_failures)
                print(row_line)
                for line in reasons:
                    print(line)

    print()
    oracle_cache.maybe_prune(store)
    if not failures:
        print(f"all parity tests pass on {', '.join(runner.name for runner in runners)}")
        return 0
    _report(failures)
    if os.environ.get("GITHUB_ACTIONS") == "true":
        _annotate(failures)
    return 1


if __name__ == "__main__":
    sys.exit(main())
