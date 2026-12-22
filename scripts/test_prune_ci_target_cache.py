#!/usr/bin/env python3
"""Unit tests for `scripts/prune-ci-target-cache.py`."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path


def load_pruner_module():
    script_path = Path(__file__).resolve().parent / "prune-ci-target-cache.py"
    spec = importlib.util.spec_from_file_location("prune_ci_target_cache", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


pruner = load_pruner_module()


def make_file(path: Path, size: int = 16, mtime: float | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


class PruneCiTargetCacheTests(unittest.TestCase):
    def test_v2_workspace_pruned_and_deps_preserved_across_nested_profiles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "charon-target"
            # Host debug profile + triple debug profile + llbc-layouts cross profile.
            ws_paths = [
                root / "debug" / "build" / "pyre-interpreter" / "hash1" / "out" / "lib.rlib",
                root / "x86_64-unknown-linux-gnu" / "debug" / "build" / "pyre-object" / "h2" / "a",
                root
                / "llbc-layouts"
                / "wasm32-unknown-unknown"
                / "debug"
                / "build"
                / "majit-metainterp"
                / "h3"
                / "a",
            ]
            dep_paths = [
                root / "debug" / "build" / "malachite-nz" / "d1" / "out" / "lib.rlib",
                root
                / "x86_64-unknown-linux-gnu"
                / "debug"
                / "build"
                / "serde_json"
                / "d2"
                / "out"
                / "lib.rlib",
                root
                / "llbc-layouts"
                / "wasm32-unknown-unknown"
                / "debug"
                / "build"
                / "malachite-base"
                / "d3"
                / "a",
            ]
            for path in ws_paths + dep_paths:
                make_file(path, size=1024)

            stats = pruner.prune_target_cache(
                root,
                workspace_packages=["pyre-interpreter", "pyre-object", "majit-metainterp"],
            )
            self.assertEqual(stats.entries_removed, 3)
            self.assertEqual(stats.bytes_removed, 3072)
            for path in ws_paths:
                self.assertFalse(path.parent.parent.exists(), f"{path} should be pruned")
            for path in dep_paths:
                self.assertTrue(path.exists(), f"{path} should stay")

    def test_v1_layout_deps_fingerprint_and_incremental_removed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "target"
            prof = root / "release"
            removed = [
                make_file(prof / "incremental" / "inc_bin", size=512),
                make_file(prof / "build" / "pyre-jit-trace-0123abcd" / "output", size=512),
                make_file(prof / "deps" / "libpyre_jit_trace-0123abcd.rlib", size=512),
                make_file(prof / ".fingerprint" / "pyre-jit-trace-0123abcd" / "dep", size=512),
            ]
            kept = [
                make_file(prof / "build" / "serde-deadbeef" / "output", size=512),
                make_file(prof / "deps" / "libserde-deadbeef.rlib", size=512),
                make_file(prof / ".fingerprint" / "serde-deadbeef" / "dep", size=512),
            ]

            stats = pruner.prune_target_cache(root, workspace_packages=["pyre-jit-trace"])
            self.assertEqual(stats.entries_removed, 4)
            self.assertEqual(stats.bytes_removed, 2048)
            for path in removed:
                self.assertFalse(path.exists(), f"{path} should be pruned")
            for path in kept:
                self.assertTrue(path.exists(), f"{path} should survive")

    def test_max_stale_hash_days_keeps_concurrent_and_sole_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "target"
            now = time.time()
            old = now - 10 * 86400
            recent = now - 2 * 86400
            build = root / "release" / "build"

            # Multi-hash dep: one fresh, one within 7d (e.g. build-override), one stale (10d).
            fresh_file = make_file(build / "malachite-nz" / "hash_fresh" / "out" / "a", 100, now)
            recent_file = make_file(
                build / "malachite-nz" / "hash_recent" / "out" / "b", 100, recent
            )
            stale_file = make_file(build / "malachite-nz" / "hash_stale" / "out" / "c", 100, old)

            # Sole hash older than 7 days must never be deleted.
            sole_old_file = make_file(build / "libc" / "hash_only" / "out" / "d", 100, old)

            stats = pruner.prune_target_cache(
                root,
                max_stale_hash_days=7.0,
                workspace_packages=[],
            )
            self.assertEqual(stats.entries_removed, 1)
            self.assertEqual(stats.bytes_removed, 100)
            self.assertTrue(fresh_file.exists())
            self.assertTrue(recent_file.exists())
            self.assertFalse(stale_file.parent.parent.exists())
            self.assertTrue(sole_old_file.exists())

    def test_cargo_target_removes_ci_extras_and_workspace_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "target"
            llbc = make_file(root / "llbc" / "pyre-interpreter.ullbc", 2048)
            jit_cache = make_file(root / "pyre-jit-trace-cache" / "k" / "jitcodes.bin", 1024)
            rel = root / "release"
            ws_bin = make_file(rel / "pyre-dynasm", 4096)
            ws_rlib = make_file(rel / "libpyre_jit_trace.rlib", 2048)
            ws_inputs = make_file(rel / "pyre-dynasm.inputs", 64)
            # Ensure wasm32/release is recognized as a profile dir (has build/deps/.fingerprint).
            make_file(root / "wasm32-unknown-unknown" / "release" / "deps" / "keep.rlib", 512)
            wasm = make_file(
                root / "wasm32-unknown-unknown" / "release" / "pyre_wasm.wasm-host.wasm", 1024
            )
            cwasm = make_file(
                root / "wasm32-unknown-unknown" / "release" / "pyre_wasm.wasm-host.cwasm", 1024
            )
            dep = make_file(rel / "build" / "wasmtime" / "h1" / "out" / "lib.rlib", 512)

            stats = pruner.prune_target_cache(
                root,
                cargo_target=True,
                workspace_packages=["pyre-dynasm", "pyre-jit-trace", "pyre-wasm"],
            )
            self.assertEqual(stats.entries_removed, 7)
            self.assertEqual(stats.bytes_removed, 2048 + 1024 + 4096 + 2048 + 64 + 1024 + 1024)
            for gone in (llbc, jit_cache, ws_bin, ws_rlib, ws_inputs, wasm, cwasm):
                self.assertFalse(gone.exists(), f"{gone} should be removed")
            self.assertTrue(dep.exists())

    def test_dry_run_and_missing_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "does-not-exist"
            proc_missing = subprocess.run(
                [sys.executable, str(Path(__file__).parent / "prune-ci-target-cache.py"), str(missing)],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("nothing to prune", proc_missing.stdout)

            root = Path(tmp) / "target"
            ws_file = make_file(root / "release" / "build" / "pyre-jit" / "h1" / "a", 2048)
            stats = pruner.prune_target_cache(
                root, workspace_packages=["pyre-jit"], dry_run=True
            )
            self.assertEqual(stats.entries_removed, 1)
            self.assertEqual(stats.bytes_removed, 2048)
            self.assertTrue(ws_file.exists())

    def test_v1_fallback_requires_cargo_hash_suffix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "target"
            prof = root / "release"
            ws_v2 = make_file(prof / "build" / "regex" / "h1" / "out" / "lib.rlib", 128)
            ws_v1 = make_file(prof / "build" / "regex-0123abcd" / "output", 128)
            dep_automata = make_file(
                prof / "build" / "regex-automata" / "h1" / "out" / "lib.rlib", 256
            )
            dep_syntax = make_file(
                prof / "build" / "regex-syntax" / "h1" / "out" / "lib.rlib", 256
            )

            stats = pruner.prune_target_cache(root, workspace_packages=["regex"])
            self.assertEqual(stats.entries_removed, 2)
            self.assertEqual(stats.bytes_removed, 256)
            self.assertFalse(ws_v2.parent.parent.exists())
            self.assertFalse(ws_v1.parent.exists())
            self.assertTrue(dep_automata.exists())
            self.assertTrue(dep_syntax.exists())


if __name__ == "__main__":
    unittest.main()
