"""What the runners under `pyre/extra_tests/` share.

`run.py` (snippets), `parity_tests/run.py`, `upstream/run.py`, `cpyext/run.py`
and `pip/run.py` each drive release binaries over a corpus. Which binaries a
run needs, which reference it is held against, what a header may say and when
two outputs agree are answered here once.
"""

from __future__ import annotations

import difflib
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
TARGET_RELEASE = ROOT / "target" / "release"
EXE = ".exe" if sys.platform == "win32" else ""

sys.path.insert(0, str(HERE.parent))
import oracle_cache  # noqa: E402

BACKENDS = ("dynasm", "cranelift")

# ── binaries ──


def pyre_binaries(only_dynasm: bool = False, only_cranelift: bool = False) -> list[tuple[str, str]]:
    """`(backend, path)` for the release binaries this run drives.

    A backend named by an `-only` flag has to be there, and without a flag at
    least one has to be. A runner that drops a missing binary from its list
    goes on to report a pass over the runners that are left.
    """
    named = [
        backend
        for backend, asked in zip(BACKENDS, (only_dynasm, only_cranelift))
        if asked
    ]
    found = []
    missing = []
    for backend in named or BACKENDS:
        path = TARGET_RELEASE / f"pyre-{backend}{EXE}"
        if path.is_file():
            found.append((backend, str(path)))
        else:
            missing.append(str(path))
    if missing and (named or not found):
        raise SystemExit("no pyre binary to run: " + ", ".join(missing))
    return found


JIT_PROBE = 'import pypyjit, __pypy__; pypyjit.set_param("default")'


def require_jit_modules(binaries: list[tuple[str, str]]) -> None:
    """Stop unless every binary imports the modules the scripts tune the JIT with.

    The scripts guard `import pypyjit` with `except ImportError` because the
    reference interpreter has no such module. A pyre that lost it would take
    the same arm, run at the default thresholds and pass.
    """
    for backend, path in binaries:
        proc = subprocess.run(
            [path, "-c", JIT_PROBE], capture_output=True, text=True, timeout=120
        )
        if proc.returncode != 0:
            raise SystemExit(f"{backend}: `{JIT_PROBE}` failed\n{proc.stderr}")


# ── the reference ──

# The version whose observable behaviour the corpora pin, which is the one
# pyre's native modules (`_sre.MAGIC`) and the vendored `lib-python/3` are
# coupled to. An older CPython disagrees with it on error text, dunder surfaces
# and structure sizes — dozens of failures that are not parity failures, and
# that bury the ones that are. Comparing a backend against the wrong reference
# measures nothing, so a run that cannot find the right one stops rather than
# reporting what it found.
CPYTHON_TARGET = (3, 15)

PROBE = "import sys; print(sys.version_info[0], sys.version_info[1]); print(sys.executable)"


def _probe(command: str) -> tuple[tuple[int, int], str] | None:
    """What the interpreter reports as its version and its own path.

    `None` when the command did not run at all, which on Windows is what a
    `python3.15` that names an extensionless shim rather than an executable
    does — `shutil.which` finds it and `CreateProcess` cannot start it.
    """
    try:
        proc = subprocess.run(
            [command, "-c", PROBE],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    lines = (proc.stdout or "").splitlines()
    if len(lines) < 2:
        return None
    try:
        major, minor = lines[0].split()
    except ValueError:
        return None
    return (int(major), int(minor)), lines[1].strip() or command


def cpython() -> str:
    """The reference interpreter, which has to be the version the scripts pin.

    `PYRE_CHECK_PYTHON3` names it outright; otherwise the version-qualified
    name is tried before the bare ones, because a `python3` on PATH is
    whichever CPython the system happens to ship. What comes back is the path
    the interpreter reports for itself, so the scripts are spawned by a name
    that does not depend on the PATH they inherit.
    """
    named = os.environ.get("PYRE_CHECK_PYTHON3")
    candidates = [named] if named else ["python3.15", "python3", "python"]
    rejected = []
    for candidate in candidates:
        if named is None and shutil.which(candidate) is None:
            continue
        probed = _probe(candidate)
        if probed is None:
            rejected.append(f"  {candidate}: did not run")
            continue
        version, executable = probed
        if version == CPYTHON_TARGET:
            return executable
        rejected.append("  %s: %d.%d" % (candidate, *version))
    wanted = "%d.%d" % CPYTHON_TARGET
    raise SystemExit(
        f"no CPython {wanted} to compare against — the scripts pin its "
        f"behaviour, and an older one fails them for reasons that are not "
        f"parity failures.\n"
        + ("\n".join(rejected) or "  (no candidate on PATH)")
        + "\nName one with PYRE_CHECK_PYTHON3."
    )


# ── running one script ──


class Outcome(NamedTuple):
    # 124 when the wall-clock timeout fired.
    code: int
    stdout: str
    stderr: str
    cached: bool = False


def invoke(
    cmd: list[str],
    script: Path,
    timeout: int,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
) -> Outcome:
    """Spawn *cmd* on *script*, with *env* added to the inherited environment."""
    try:
        proc = subprocess.run(
            cmd + [str(script)],
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=None if env is None else {**os.environ, **env},
        )
    except subprocess.TimeoutExpired as expired:
        # `text=True` decodes what `communicate()` RETURNS; the timeout path
        # raises with the raw chunks it had joined so far, so what arrives here
        # is bytes on POSIX and str on Windows.
        partial = expired.stderr or ""
        if isinstance(partial, bytes):
            partial = partial.decode("utf-8", "replace")
        return Outcome(oracle_cache.TIMEOUT_CODE, "", partial)
    return Outcome(proc.returncode, proc.stdout, proc.stderr)


def invoke_reference(
    kind: str,
    python: str,
    script: Path,
    timeout: int,
    store: Path | None,
    refresh: bool,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
) -> Outcome:
    """A reference run, served from the oracle cache when it holds one."""
    key = None
    if store is not None:
        key = oracle_cache.entry_key(
            kind=kind,
            python=python,
            argv=[str(script)],
            timeout=timeout,
            fixture=str(script),
            env=env,
        )
        hit = None if refresh else oracle_cache.read_entry(store, key)
        if hit is not None:
            return Outcome(hit["code"], hit["output"], "", True)
    started = time.monotonic()
    outcome = invoke([python], script, timeout, env, cwd)
    # Only a clean exit is stored. A timeout is a FAIL verdict here, and one
    # caused by a loaded machine must not stick to the script until it changes.
    if store is not None and outcome.code == 0:
        try:
            oracle_cache.write_entry(
                store,
                key,
                code=outcome.code,
                output=outcome.stdout,
                elapsed=time.monotonic() - started,
                fixture=oracle_cache.fixture_label(script),
            )
        except OSError as exc:
            print(f"warning: oracle cache write failed: {exc}", file=sys.stderr)
    return outcome


# ── headers ──

HEADER_LINES = 20
_DIRECTIVE = re.compile(r"# pyre-check: ?([\w-]+)")


def header(script: Path) -> list[str]:
    """The lines a directive is honoured on.

    A directive further down, or one no runner reads, is an error rather than
    a comment: the script would run without the condition it states.
    """
    return script.read_text(encoding="utf-8").splitlines()[:HEADER_LINES]


def check_directives(script: Path, known: set[str]) -> None:
    for number, line in enumerate(script.read_text(encoding="utf-8").splitlines()):
        match = _DIRECTIVE.match(line)
        if match is None:
            continue
        if match[1] not in known:
            raise SystemExit(f"{script.name}: unknown directive: {line}")
        if number >= HEADER_LINES:
            raise SystemExit(
                f"{script.name}: directive below line {HEADER_LINES}: {line}"
            )


def directive(script: Path, name: str) -> str | None:
    """The text after `# pyre-check: <name>=` or `<name>:`, or None."""
    for line in header(script):
        match = _DIRECTIVE.match(line)
        if match is not None and match[1] == name:
            return line[match.end():].lstrip("=:").strip()
    return None


def reasoned_directive(script: Path, name: str) -> str | None:
    """A directive that lifts a check, which therefore has to say why."""
    reason = directive(script, name)
    if reason == "":
        raise SystemExit(f"{script.name}: `# pyre-check: {name}` with no reason")
    return reason


def runs_here(script: Path) -> bool:
    """Whether `sys.platform` is one the script names in `platforms=`.

    Elsewhere it is skipped, because what it pins is platform-specific and the
    reference fails it too. A script with no marker runs everywhere.
    """
    named = directive(script, "platforms")
    return named is None or sys.platform in [part.strip() for part in named.split(",")]


# ── verdicts ──


def stdout_difference(script: Path, reference: str, actual: str) -> str:
    """How *actual* differs from the reference stdout; empty when it does not.

    A script that prints something the two implementations are not meant to
    agree on (an address, a path, a size) says so with

        # pyre-check: stdout-differs: <what is printed, and why it differs>
    """
    if reference == actual or reasoned_directive(script, "stdout-differs"):
        return ""
    diff = difflib.unified_diff(
        reference.splitlines(), actual.splitlines(), "cpython", "pyre", "", "", 1, ""
    )
    return "\n".join(list(diff)[:40]) or "line endings differ"


def raised(stderr: str) -> str:
    """The class name of the exception that ended the run, or an empty string."""
    lines = [line for line in stderr.splitlines() if line.strip()]
    for index in range(len(lines) - 1, -1, -1):
        if lines[index].startswith("Traceback ("):
            lines = lines[index + 1:]
            break
    else:
        # A SyntaxError in the script itself prints no traceback header.
        lines.reverse()
    for line in lines:
        match = re.match(r"([\w.]+)(?::|$)", line)
        if match is not None:
            return match[1].rpartition(".")[2]
    return ""


def failed_as_declared(expected: str, stderr: str) -> bool:
    """Whether a run that had to fail failed with the exception its header names.

    `*` accepts any failure. It is for a script whose lane cannot be measured
    where the header was written.
    """
    return expected == "*" or raised(stderr) == expected
