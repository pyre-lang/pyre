#!/usr/bin/env python3
"""Compute a content key for `pyre-jit-trace`'s prepass cache in CI.

Mirrors the input closure of `pyre/pyre-jit-trace/build/cache_restore.rs`
(`codegen_cache_key`) using only lightweight metadata (`target/llbc/*.ullbc.fingerprint`
instead of scanning the ~1.5 GB `.ullbc` JSON files) so GitHub Actions can
key `actions/cache` for `target/pyre-jit-trace-cache` in well under a second.

`pyre-jit-trace/build/cache_restore.rs` still validates its own authoritative
Rust `codegen_cache_key` before restoring any entry, so a coarse key here can
at worst cause a safe fallback to full prepass — never a stale restore.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

LLBC_CRATES = (
    "majit-rlib",
    "pyre-object",
    "pyre-interpreter",
    "pyre-module",
    "pyre-jit",
)

LOWERING_GATE_ENV = (
    "PYRE_DYN_INDIRECT",
    "MAJIT_FNPTR_INDIRECT",
    "MAJIT_MIR_FRAMESTATE",
    "PYRE_OPTION_RESIDUAL_NARROW",
    "PYRE_TUPLE_PER_SHAPE_CLASSDEF",
)

# Mirrors `codegen_cache_key`. CI runs this script outside cargo, so
# `CARGO_FEATURE_CPYEXT` is usually unset; stamp `features=` is what splits
# a dynasm-only artefact from `dynasm,cpyext` (`source=` ignores features).
FEATURE_ENV = (
    "CARGO_FEATURE_PYRE_MODULE",
    "CARGO_FEATURE_SANDBOX",
    "CARGO_FEATURE_CPYEXT",
)


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def table_body(toml: str, header: str) -> str:
    target = f"[{header}]"
    lines = toml.splitlines()
    collecting = False
    out: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            if collecting:
                break
            if stripped == target:
                collecting = True
            continue
        if collecting:
            out.append(line)
    return "\n".join(out)


def workspace_member_paths(root_toml: str) -> dict[str, str]:
    body = table_body(root_toml, "workspace.dependencies")
    out: dict[str, str] = {}
    for line in body.splitlines():
        line = line.split("#", 1)[0].strip()
        if "=" not in line:
            continue
        name, rhs = [part.strip() for part in line.split("=", 1)]
        m = re.search(r'path\s*=\s*"([^"]+)"', rhs)
        if m:
            out[name] = m.group(1)
    return out


def section_workspace_deps(toml: str, table: str) -> list[str]:
    body = table_body(toml, table)
    out: list[str] = []
    for line in body.splitlines():
        line = line.split("#", 1)[0].strip()
        if "=" not in line:
            continue
        name, rhs = [part.strip() for part in line.split("=", 1)]
        if "workspace" in rhs or re.search(r'path\s*=\s*"([^"]+)"', rhs):
            out.append(name)
    return out


def path_attrs(source: str) -> list[str]:
    return re.findall(r'#\[path\s*=\s*"([^"]+)"\]', source)


def interpreter_fn_calls(source: str) -> set[str]:
    return set(re.findall(r"\bpyre_interpreter::([A-Za-z_][A-Za-z0-9_]*)\s*\(", source))


def collect_rs_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.rglob("*.rs") if p.is_file())


def extract_cache_version(root: Path) -> str:
    src = read_text(root / "pyre/pyre-jit-trace/build/cache_restore.rs")
    m = re.search(r'const\s+CODEGEN_CACHE_VERSION\s*:\s*&str\s*=\s*"([^"]+)"', src)
    if not m:
        raise RuntimeError("CODEGEN_CACHE_VERSION not found in cache_restore.rs")
    return m.group(1)


def stamp_features_token(root: Path) -> str:
    """Per-crate stamp `features=`; `source=` does not distinguish cpyext."""
    parts: list[str] = []
    for crate in LLBC_CRATES:
        fp = root / "target/llbc" / f"{crate}.ullbc.fingerprint"
        if not fp.is_file():
            parts.append(f"{crate}:missing")
            continue
        features = ""
        for line in read_text(fp).splitlines():
            if line.startswith("features="):
                features = line[len("features=") :]
                break
        parts.append(f"{crate}:{features}")
    return "\n".join(parts)


def rustc_version_string() -> str:
    rustc = os.environ.get("RUSTC") or "rustc"
    try:
        proc = subprocess.run([rustc, "-vV"], capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            return proc.stdout
    except OSError:
        pass
    return "rustc-version-unavailable"


def discover_inputs(root: Path) -> tuple[list[Path], list[Path]]:
    """Return sorted (rs_files, other_files) matching `codegen_cache::discover`."""
    manifest_dir = root / "pyre/pyre-jit-trace"
    root_toml = root / "Cargo.toml"
    crate_toml = manifest_dir / "Cargo.toml"

    members = workspace_member_paths(read_text(root_toml))
    manifests: set[Path] = {root_toml.resolve(), crate_toml.resolve()}
    trees: set[Path] = set()
    pending = [
        dep
        for dep in section_workspace_deps(read_text(crate_toml), "build-dependencies")
        if dep not in LLBC_CRATES
    ]
    seen: set[str] = set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        rel_member = members.get(name)
        if not rel_member:
            continue
        crate_dir = root / rel_member
        src_dir = crate_dir / "src"
        if src_dir.is_dir():
            trees.add(src_dir.resolve())
        dep_toml = crate_dir / "Cargo.toml"
        if dep_toml.is_file():
            manifests.add(dep_toml.resolve())
            for dep in section_workspace_deps(read_text(dep_toml), "dependencies"):
                if dep not in LLBC_CRATES:
                    pending.append(dep)

    script_sources = collect_rs_files(manifest_dir / "build")
    build_rs = manifest_dir / "build.rs"
    if build_rs.is_file():
        script_sources.append(build_rs)

    extra_files: set[Path] = set()
    sampled: set[str] = set()
    for path in (build_rs, manifest_dir / "build/prepass.rs"):
        sampled.update(interpreter_fn_calls(read_text(path)))
    if sampled:
        interp_src = root / "pyre/pyre-interpreter/src"
        fn_patterns = [re.compile(rf"\bfn\s+{re.escape(name)}\b") for name in sampled]
        for rs_file in collect_rs_files(interp_src):
            content = read_text(rs_file)
            if any(pat.search(content) for pat in fn_patterns):
                extra_files.add(rs_file.resolve())

    i = 0
    seen_scripts = {p.resolve() for p in script_sources}
    while i < len(script_sources):
        current = script_sources[i]
        i += 1
        for include in path_attrs(read_text(current)):
            resolved = (current.parent / include).resolve()
            if resolved.is_file() and resolved not in seen_scripts:
                seen_scripts.add(resolved)
                script_sources.append(resolved)

    rs_files: set[Path] = set(p.resolve() for p in script_sources)
    rs_files.update(extra_files)
    for tree in sorted(trees):
        rs_files.update(p.resolve() for p in collect_rs_files(tree))

    other_files: set[Path] = set(manifests)
    cargo_lock = root / "Cargo.lock"
    if cargo_lock.is_file():
        other_files.add(cargo_lock.resolve())
    for crate in LLBC_CRATES:
        fp = root / "target/llbc" / f"{crate}.ullbc.fingerprint"
        if fp.is_file():
            other_files.add(fp.resolve())

    return sorted(rs_files), sorted(other_files)


def compute_key(root: Path, include_llbc: bool = True) -> str:
    version = extract_cache_version(root)
    rs_files, other_files = discover_inputs(root)

    h = hashlib.sha256()
    h.update(version.encode("utf-8"))
    h.update(b"\0")
    h.update(rustc_version_string().encode("utf-8"))
    h.update(b"\0")
    for env_key in LOWERING_GATE_ENV:
        h.update(env_key.encode("utf-8"))
        h.update(b"=")
        h.update(os.environ.get(env_key, "").encode("utf-8"))
        h.update(b"\0")
    for env_key in FEATURE_ENV:
        h.update(env_key.encode("utf-8"))
        h.update(b"=")
        h.update(os.environ.get(env_key, "").encode("utf-8"))
        h.update(b"\0")
    if include_llbc:
        h.update(b"stamp-features\0")
        h.update(stamp_features_token(root).encode("utf-8"))
        h.update(b"\0")

    root_resolved = root.resolve()
    all_files = sorted(set(rs_files) | set(other_files))
    for path in all_files:
        try:
            rel = path.relative_to(root_resolved).as_posix()
        except ValueError:
            rel = path.as_posix()
        if not include_llbc and rel.startswith("target/llbc/"):
            continue
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(path.read_bytes())
        h.update(b"\0")

    if include_llbc:
        for crate in LLBC_CRATES:
            fp = root / "target/llbc" / f"{crate}.ullbc.fingerprint"
            if not fp.is_file():
                h.update(f"missing:{crate}\0".encode("utf-8"))

    # Short suffix (`v30-<16hex>`) for readable GitHub Actions cache keys.
    short_version = version.rsplit("-", 1)[-1]
    return f"{short_version}-{h.hexdigest()[:16]}"


def self_test(root: Path) -> None:
    rs_files, other_files = discover_inputs(root)
    rels = {p.relative_to(root.resolve()).as_posix() for p in rs_files + other_files}
    expected = {
        "Cargo.toml",
        "Cargo.lock",
        "pyre/pyre-jit-trace/Cargo.toml",
        "pyre/pyre-jit-trace/build.rs",
        "pyre/pyre-jit-trace/build/cache_restore.rs",
        "pyre/pyre-jit-trace/src/codegen_cache.rs",
        "pyre/pyre-interpreter/src/module/pypyjit/policy.rs",
        "pyre/pyre-interpreter/src/jit_fnaddr.rs",
        "majit/majit-translate/Cargo.toml",
        "majit/majit-charon-reader/Cargo.toml",
    }
    missing = sorted(expected - rels)
    if missing:
        raise AssertionError(f"self-test missing expected inputs: {missing}")
    if not any(r.startswith("majit/majit-translate/src/") for r in rels):
        raise AssertionError("self-test missing majit/majit-translate/src/")
    if any(r.startswith("pyre/pyre-object/src/") for r in rels):
        raise AssertionError("self-test unexpectedly hashed LLBC crate pyre-object/src/")
    key1 = compute_key(root, include_llbc=False)
    key2 = compute_key(root, include_llbc=False)
    assert key1 == key2, f"non-deterministic key: {key1} != {key2}"
    print(f"self-test OK ({len(rs_files)} rs, {len(other_files)} other, key={key1})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="run internal consistency checks")
    args = parser.parse_args()
    root = repo_root()
    if args.self_test:
        self_test(root)
        return 0
    print(compute_key(root))
    return 0


if __name__ == "__main__":
    sys.exit(main())
