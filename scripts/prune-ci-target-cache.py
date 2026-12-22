#!/usr/bin/env python3
"""Prune workspace crates and stale Cargo hash builds before saving CI caches."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

PROFILE_MARKERS = ("build", "deps", ".fingerprint")
SKIP_RECURSE_DIRS = frozenset(
    {"build", "deps", ".fingerprint", "incremental", "llbc", "pyre-jit-trace-cache"}
)
TOP_LEVEL_CARGO_EXTRAS = ("llbc", "pyre-jit-trace-cache")
HEX_DIGITS = frozenset("0123456789abcdef")


@dataclass
class PruneStats:
    """Counts and byte totals collected during pruning."""

    entries_removed: int = 0
    bytes_removed: int = 0


def workspace_names_from_cargo_metadata() -> tuple[set[str], set[str]]:
    """Return `(package_and_target_names, lib_file_stems)` from Cargo metadata."""
    proc = subprocess.run(
        ["cargo", "metadata", "--no-deps", "--format-version", "1"],
        capture_output=True,
        text=True,
        check=True,
    )
    meta = json.loads(proc.stdout)
    member_ids = set(meta.get("workspace_members", ()))
    raw_names: list[str] = []
    for pkg in meta.get("packages", ()):
        if member_ids and pkg.get("id") not in member_ids:
            continue
        raw_names.append(pkg["name"])
        for target in pkg.get("targets", ()):
            raw_names.append(target["name"])
    return expand_workspace_names(raw_names)


def expand_workspace_names(raw_names: list[str]) -> tuple[set[str], set[str]]:
    """Expand package/target names with underscore variants and `lib` prefixes."""
    names: set[str] = set()
    lib_stems: set[str] = set()
    for raw in raw_names:
        if not raw:
            continue
        underscored = raw.replace("-", "_")
        names.add(raw)
        names.add(underscored)
        lib_stems.add(raw)
        lib_stems.add(underscored)
        lib_stems.add(f"lib{raw}")
        lib_stems.add(f"lib{underscored}")
    return names, lib_stems


def entry_size_bytes(path: Path) -> int:
    """Return total byte size of a file or directory tree without following symlinks."""
    try:
        if path.is_symlink() or path.is_file():
            return path.lstat().st_size
    except OSError:
        return 0
    total = 0
    stack = [path]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    try:
                        if entry.is_symlink():
                            total += entry.stat(follow_symlinks=False).st_size
                        elif entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        else:
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        pass
        except OSError:
            pass
    return total


def remove_entry(path: Path, stats: PruneStats, dry_run: bool) -> None:
    """Remove a file or directory tree and record its reclaimed size."""
    size = entry_size_bytes(path)
    if not dry_run:
        if path.is_symlink() or path.is_file():
            path.unlink(missing_ok=True)
        elif path.is_dir():
            shutil.rmtree(path, ignore_errors=False)
    stats.entries_removed += 1
    stats.bytes_removed += size


def is_cargo_hash(suffix: str) -> bool:
    """Return True if `suffix` looks like Cargo's lowercase hex hash."""
    return len(suffix) >= 8 and all(ch in HEX_DIGITS for ch in suffix)


def matches_stem_or_v1_hash(name: str, stems: set[str]) -> bool:
    """Match Cargo V2 bare name or V1 `<stem>-<hash>` (including `<stem>-<hash>.<ext>`)."""
    if name in stems:
        return True
    base = name.split(".", 1)[0]
    if base in stems:
        return True
    dash = base.rfind("-")
    return dash != -1 and is_cargo_hash(base[dash + 1 :]) and base[:dash] in stems


def find_profile_dirs(target_dir: Path) -> list[Path]:
    """Find Cargo profile directories containing `build/`, `deps/`, or `.fingerprint/`."""
    profiles: list[Path] = []
    stack = [target_dir]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                subdirs = [
                    Path(entry.path)
                    for entry in it
                    if entry.is_dir(follow_symlinks=False)
                ]
        except OSError:
            continue
        names = {d.name for d in subdirs}
        if any(marker in names for marker in PROFILE_MARKERS):
            profiles.append(current)
        for sub in subdirs:
            if sub.name not in SKIP_RECURSE_DIRS:
                stack.append(sub)
    return sorted(profiles)


def newest_mtime(path: Path) -> float:
    """Return newest file mtime inside `path`, falling back to `path`'s own mtime."""
    file_mtimes: list[float] = []
    stack = [path]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        else:
                            file_mtimes.append(entry.stat(follow_symlinks=False).st_mtime)
                    except OSError:
                        pass
        except OSError:
            pass
    if file_mtimes:
        return max(file_mtimes)
    try:
        return path.lstat().st_mtime
    except OSError:
        return 0.0


def prune_stale_dep_hashes(
    dep_dir: Path, max_stale_hash_days: float, stats: PruneStats, dry_run: bool
) -> None:
    """Evict stale Cargo V2 `<dep>/<hash>/` subdirectories while keeping recent ones."""
    try:
        hash_dirs = [
            Path(entry.path)
            for entry in os.scandir(dep_dir)
            if entry.is_dir(follow_symlinks=False)
        ]
    except OSError:
        return
    if len(hash_dirs) <= 1:
        return
    mtimes = [(hash_dir, newest_mtime(hash_dir)) for hash_dir in hash_dirs]
    newest = max(mtime for _, mtime in mtimes)
    cutoff = newest - max_stale_hash_days * 86400.0
    for hash_dir, mtime in mtimes:
        if mtime < cutoff:
            remove_entry(hash_dir, stats, dry_run)


def is_top_level_cargo_artifact(name: str, ws_names: set[str], lib_stems: set[str]) -> bool:
    """Return True if a file directly under a profile dir should be pruned."""
    if name.endswith((".wasm", ".cwasm", ".inputs")):
        return True
    if name in ws_names:
        return True
    for suffix in (".exe", ".pdb", ".d", ".inputs"):
        if name.endswith(suffix) and name[: -len(suffix)] in ws_names:
            return True
    for suffix in (".rlib", ".rmeta", ".d"):
        if name.endswith(suffix) and name[: -len(suffix)] in lib_stems:
            return True
    return False


def prune_profile_dir(
    profile_dir: Path,
    ws_names: set[str],
    lib_stems: set[str],
    cargo_target: bool,
    max_stale_hash_days: float | None,
    stats: PruneStats,
    dry_run: bool,
) -> None:
    """Prune workspace artifacts and stale dependency hashes inside one profile dir."""
    inc_dir = profile_dir / "incremental"
    if inc_dir.is_dir():
        remove_entry(inc_dir, stats, dry_run)

    build_dir = profile_dir / "build"
    if build_dir.is_dir():
        for entry in list(build_dir.iterdir()):
            if matches_stem_or_v1_hash(entry.name, ws_names):
                remove_entry(entry, stats, dry_run)
            elif max_stale_hash_days is not None and entry.is_dir() and not entry.is_symlink():
                prune_stale_dep_hashes(entry, max_stale_hash_days, stats, dry_run)

    for subdir_name in ("deps", ".fingerprint"):
        subdir = profile_dir / subdir_name
        if subdir.is_dir():
            for entry in list(subdir.iterdir()):
                if matches_stem_or_v1_hash(entry.name, lib_stems):
                    remove_entry(entry, stats, dry_run)

    if cargo_target:
        for entry in list(profile_dir.iterdir()):
            if (entry.is_file() or entry.is_symlink()) and is_top_level_cargo_artifact(
                entry.name, ws_names, lib_stems
            ):
                remove_entry(entry, stats, dry_run)


def prune_target_cache(
    target_dir: Path,
    *,
    cargo_target: bool = False,
    max_stale_hash_days: float | None = None,
    workspace_packages: list[str] | None = None,
    dry_run: bool = False,
) -> PruneStats:
    """Prune workspace crates and stale Cargo artifacts under `target_dir`."""
    stats = PruneStats()
    if not target_dir.exists():
        return stats

    if workspace_packages is not None:
        ws_names, lib_stems = expand_workspace_names(workspace_packages)
    else:
        ws_names, lib_stems = workspace_names_from_cargo_metadata()

    for profile_dir in find_profile_dirs(target_dir):
        prune_profile_dir(
            profile_dir,
            ws_names,
            lib_stems,
            cargo_target,
            max_stale_hash_days,
            stats,
            dry_run,
        )

    if cargo_target:
        for extra_name in TOP_LEVEL_CARGO_EXTRAS:
            extra_path = target_dir / extra_name
            if extra_path.exists() or extra_path.is_symlink():
                remove_entry(extra_path, stats, dry_run)

    return stats


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Prune workspace crates and stale Cargo build hashes from a CI cache dir."
    )
    parser.add_argument("target_dir", type=Path, help="Path to target/ or CHARON_TARGET_DIR")
    parser.add_argument(
        "--cargo-target",
        action="store_true",
        help="Also remove CI non-Cargo dirs (llbc/, pyre-jit-trace-cache/) and workspace binaries.",
    )
    parser.add_argument(
        "--max-stale-hash-days",
        type=float,
        default=None,
        help="Evict third-party build/<dep>/<hash>/ subdirs older than N days vs newest hash.",
    )
    parser.add_argument(
        "--workspace-packages",
        type=str,
        default=None,
        help="Comma-separated workspace package/target names (defaults to cargo metadata).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would be deleted without removing anything.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    target_dir: Path = args.target_dir
    if not target_dir.exists():
        print(f"[prune-ci-target-cache] {target_dir}: missing, nothing to prune")
        return 0

    ws_pkgs = (
        [item.strip() for item in args.workspace_packages.split(",") if item.strip()]
        if args.workspace_packages is not None
        else None
    )
    started = time.monotonic()
    stats = prune_target_cache(
        target_dir,
        cargo_target=args.cargo_target,
        max_stale_hash_days=args.max_stale_hash_days,
        workspace_packages=ws_pkgs,
        dry_run=args.dry_run,
    )
    elapsed = time.monotonic() - started
    mib = stats.bytes_removed / (1024 * 1024)
    dry_tag = " (dry-run)" if args.dry_run else ""
    print(
        f"[prune-ci-target-cache] {target_dir}: removed {stats.entries_removed} entries "
        f"({mib:.1f} MiB) in {elapsed:.1f}s{dry_tag}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
