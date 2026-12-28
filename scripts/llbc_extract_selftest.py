#!/usr/bin/env python3
"""Check `include_closure` against every `include*!` argument spelling.

`fingerprint_inputs` decides which bytes the LLBC staleness stamp — and the CI
cache key built from it — covers. An argument spelling that walks off the end
of that set does not fail anything: the artefact simply reads as fresh while
the crate compiles something else. Nothing downstream can notice, so the check
has to live here.

Runs on a synthetic tree in a temp dir: no cargo, no git, well under a second.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import redirect_stdout

ROOT = pathlib.Path(__file__).resolve().parent


def load_engine():
    """Import the engine by path; it is a library the drivers import, not a package."""
    spec = importlib.util.spec_from_file_location(
        "llbc_extract", ROOT / "llbc_extract.py"
    )
    module = importlib.util.module_from_spec(spec)
    # `@dataclass` resolves annotations through `sys.modules[cls.__module__]`.
    sys.modules["llbc_extract"] = module
    spec.loader.exec_module(module)
    return module


def run(engine) -> int:
    root = pathlib.Path(tempfile.mkdtemp()).resolve()
    outside = pathlib.Path(tempfile.mkdtemp()).resolve()
    try:
        (root / "src").mkdir()
        (root / "data").mkdir()
        (root / "data" / "rules.txt").write_text("rules")
        (root / "src" / "inner.rs").write_text('include_str!("../data/rules.txt");\n')
        (outside / "far.txt").write_text("far")

        # FOLD: the file joins the digest. PASS: nothing to add, and nothing
        # unresolved was passed over. REFUSE: extraction stops.
        cases = [
            ("ordinary source without includes", "pub fn answer() -> i64 { 42 }", "PASS"),
            ("literal include", 'include!("../data/rules.txt");', "FOLD data/rules.txt"),
            ("bytes with whitespace", 'include_bytes! \n ( "../data/rules.txt" );', "FOLD data/rules.txt"),
            ("transitive include", 'include!("inner.rs");', "FOLD data/rules.txt,src/inner.rs"),
            ("literal outside the pathspecs", 'include_str!("../data/rules.txt");', "FOLD data/rules.txt"),
            ("literal already enumerated", 'include_str!("lib.rs");', "PASS"),
            ("nonexistent path", 'include_str!("../nope.txt");', "PASS"),
            ("concat!(env!(OUT_DIR))", 'include!(concat!(env!("OUT_DIR"), "/g.rs"));', "PASS"),
            (
                "concat!(env!(MAJIT_FNADDR_PUBLICATION_DIR))",
                'include!(concat!(env!("MAJIT_FNADDR_PUBLICATION_DIR"), "/g.rs"));',
                "PASS",
            ),
            ("macro_rules! parameter", "include_str!($appfile);", "PASS"),
            ("prose about the macro", "// how include!() behaves", "PASS"),
            ("raw literal", 'include_str!(r"../data/rules.txt");', "REFUSE"),
            ("literal carrying an escape", 'include_str!("../data\\\\rules.txt");', "REFUSE"),
            ("path through a constant", "include_str!(RULES_PATH);", "REFUSE"),
        ]

        # One `..` per component of `root/src` below the filesystem anchor.
        chain = "../" * len(root.parts) + (outside / "far.txt").relative_to(
            outside.anchor
        ).as_posix()
        cases.append(("`..` chain leaving the repo", f'include_str!("{chain}");', "REFUSE"))

        try:
            (root / "src" / "link.txt").symlink_to(outside / "far.txt")
            cases.append(("symlink leaving the repo", 'include_str!("link.txt");', "REFUSE"))
        except OSError as exc:
            # Windows grants symlink creation only under Developer Mode.
            print(f"skip: symlink case ({exc})")

        failures = 0
        for name, body, expected in cases:
            (root / "src" / "lib.rs").write_text(body + "\n")
            try:
                extra = engine.include_closure(root, {pathlib.Path("src/lib.rs")})
                sorted_extra = sorted(path.as_posix() for path in extra)
                actual = "FOLD " + ",".join(sorted_extra) if extra else "PASS"
            except SystemExit:
                actual = "REFUSE"
            if actual == expected:
                print(f"ok   {name}: {actual}")
            else:
                failures += 1
                print(f"FAIL {name}: expected {expected}, got {actual}")
        return failures
    finally:
        shutil.rmtree(root, ignore_errors=True)
        shutil.rmtree(outside, ignore_errors=True)


def run_fingerprint(engine) -> int:
    """Exercise the complete source key against a synthetic Git working tree."""
    root = pathlib.Path(tempfile.mkdtemp()).resolve()
    try:
        (root / "src").mkdir()
        (root / "scripts").mkdir()
        (root / "Cargo.toml").write_text("[package]\nname='probe'\nversion='0.0.0'\n")
        (root / ".gitignore").write_text("src/ignored.rs\n")
        (root / "src" / "lib.rs").write_text("pub fn answer() -> i64 { 42 }\n")
        tool = root / "scripts" / "tool.py"
        tool.write_text("# implementation detail\n")
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        subprocess.run(
            ["git", "add", ".gitignore", "Cargo.toml", "src/lib.rs", "scripts/tool.py"],
            cwd=root,
            check=True,
        )

        spec = engine.CrateSpec(
            name="probe",
            crate_dir=root,
            output_name="probe.ullbc",
            fingerprint_pathspecs=["src/"],
            layout_targets=(),
        )

        def make_engine(*, extraction_abi="probe-1", rustflags=""):
            return engine.Engine(
                specs={"probe": spec},
                default_crates=["probe"],
                root=root,
                out_dir=root / "out",
                base_pathspecs=["Cargo.toml"],
                charon_root=root,
                cargo_features="",
                extraction_abi=extraction_abi,
                layout_target_rustflags=rustflags,
            )

        def fingerprint(eng):
            return engine.source_fingerprint(eng, ["probe"], "")

        failures = 0

        def expect(name, condition):
            nonlocal failures
            if condition:
                print(f"ok   {name}")
            else:
                failures += 1
                print(f"FAIL {name}")

        eng = make_engine()
        base = fingerprint(eng)

        tool.write_text("# diagnostics and comments changed\n")
        expect("tool implementation is outside the source key", fingerprint(eng) == base)

        untracked = root / "src" / "new.rs"
        untracked.write_text("pub fn new_item() {}\n")
        # The input walk is memoised for one stable extraction snapshot. This
        # test deliberately changes the input set, so begin a new snapshot
        # before asking whether the added path moves the fingerprint.
        engine.forget_collected_inputs()
        before_stage = fingerprint(eng)
        expect("untracked source moves the source key", before_stage != base)
        subprocess.run(["git", "add", "src/new.rs"], cwd=root, check=True)
        expect("staging identical bytes preserves the source key", fingerprint(eng) == before_stage)

        ignored = root / "src" / "ignored.rs"
        ignored.write_text("build output\n")
        expect("ignored file stays outside the source key", fingerprint(eng) == before_stage)

        expect(
            "extraction ABI moves the cache and staleness key",
            fingerprint(make_engine(extraction_abi="probe-2")) != before_stage,
        )
        expect(
            "effective layout configuration moves the key",
            fingerprint(make_engine(rustflags="--cfg changed")) != before_stage,
        )
        manifest = root / "Cargo.toml"
        manifest_text = manifest.read_text()
        manifest.write_text(manifest_text + "# a comment\n")
        expect("manifest comment stays outside the source key", fingerprint(eng) == before_stage)
        manifest.write_text(manifest_text + "\n[profile.release]\ncodegen-units = 16\n")
        expect("release profile stays outside the source key", fingerprint(eng) == before_stage)
        manifest.write_text(manifest_text + "\n[profile.jit-core]\ninherits = 'release'\n")
        expect("custom profile stays outside the source key", fingerprint(eng) == before_stage)
        manifest.write_text(manifest_text + "\n[profile.dev]\ndebug-assertions = true\n")
        expect("dev profile moves the source key", fingerprint(eng) != before_stage)
        manifest.write_text(manifest_text + "\n[profile.dev.build-override]\nopt-level = 1\n")
        expect("dev build-override moves the source key", fingerprint(eng) != before_stage)
        manifest.write_text(manifest_text + "\n[dependencies]\nserde = '1'\n")
        expect("manifest dependencies move the source key", fingerprint(eng) != before_stage)
        manifest.write_text(manifest_text)
        expect("restored manifest restores the source key", fingerprint(eng) == before_stage)
        return failures
    finally:
        shutil.rmtree(root, ignore_errors=True)


def run_layout_sidecar(engine) -> int:
    """Reduce a synthetic full artefact whose shape mirrors Charon's.

    `type_decls` is made wider than the reducer's first decode window so the
    widening retry runs, the bodies around it carry non-ASCII text so a window
    edge can fall inside a multi-byte character, and `has_errors` sits at the
    tail of the file, past every body, the way Charon writes it.
    """
    root = pathlib.Path(tempfile.mkdtemp()).resolve()
    try:
        type_decls = [
            {"item_meta": {"name": f"ty{i}", "doc": "\u00e9" * 64}, "layout": [i]}
            for i in range(60_000)
        ]
        # SerDedup's first definition can precede type_decls in Charon's
        # name tables. The tuple field must retain that definition when the
        # sidecar drops function bodies (VersionTag(u64) on wasm32).
        type_decls[0]["kind"] = {"Struct": [{"ty": {"Deduplicated": 36}}]}
        item_names = [{"Value": [36, {"Scalar": {"Integer": {"Unsigned": "U64"}}}]}]
        fun_decls = [
            {
                "body": {"text": "\u2603" * 512, "ty": {"Value": [91, "Bool"]}},
                "index": i,
                "signature": {"output": {"Deduplicated": 91}},
            }
            for i in range(2_000)
        ]
        fun_decls.append(None)
        artefact = {
            "charon_version": "probe",
            "translated": {
                "crate_name": "probe",
                "files": [{"id": 0, "name": {"Local": "src/lib.rs"}}],
                "item_names": item_names,
                "type_decls": type_decls,
                "fun_decls": fun_decls,
            },
            "has_errors": False,
        }
        full = root / "probe.full"
        full.write_text(json.dumps(artefact, ensure_ascii=False), encoding="utf-8")
        dest = root / "probe.layouts.ullbc"
        engine.write_layout_sidecar(full, dest, full)
        slim = json.loads(dest.read_text(encoding="utf-8"))
        expected = {
            "charon_version": "probe",
            "has_errors": False,
            "translated": {
                "crate_name": "probe",
                "files": [{"id": 0, "name": {"Local": "src/lib.rs"}}],
                "item_names": item_names,
                "type_decls": type_decls,
                "fun_decls": [],
                "target_fun_decls_version": 2,
                "target_decl_dedup": [{"Value": [91, "Bool"]}],
                "target_fun_decls": [
                    None if row is None else dict(row, body=None)
                    for row in fun_decls
                ],
                "target_integer_literals": [],
            },
        }
        encoded = json.dumps(type_decls, ensure_ascii=False).encode("utf-8")
        wide = len(encoded) > engine.LAYOUT_DECODE_WINDOW
        leftover = list(dest.parent.glob(f".{dest.name}.tmp-*"))
        ok = slim == expected and wide and leftover == []
        print(f"{'ok  ' if ok else 'FAIL'} layout sidecar keeps type dedup definitions and drops bodies")
        return 0 if ok else 1
    finally:
        shutil.rmtree(root, ignore_errors=True)


def run_target_integer_literals(engine) -> int:
    """Record the literals a target's own extraction spells differently.

    The two artefacts number files, declarations and hash-consed constants
    independently, as two Charon runs do.
    """
    root = pathlib.Path(tempfile.mkdtemp()).resolve()
    usize = {"Deduplicated": 1}

    def literal(value):
        return [{"Integer": {"Unsigned": ["Usize", str(value)]}}, usize]

    def artefact(*, word, first_id, file_id, impls, twins, swapped, extra_block):
        def function(name, line, blocks):
            return {
                "def_id": 0,
                "item_meta": {
                    "name": [{"Ident": ["probe", 0]}, *name],
                    "span": {
                        "Untagged": {
                            "data": {
                                "file_id": file_id,
                                "beg": {"line": line, "col": 0},
                                "end": {"line": line, "col": 9},
                            }
                        }
                    },
                },
                "body": {"Unstructured": {"body": blocks}},
            }

        def assign(*consts):
            return {
                "statements": [
                    {"kind": {"Assign": [{"kind": {"Local": local}}, {"Use": [{"Const": const}]}]}}
                    for local, const in consts
                ],
                "terminator": {"kind": "Return"},
            }

        switch = {
            "statements": [],
            "terminator": {
                "kind": {
                    "Switch": {
                        "data": {
                            "scrutinee": {"Value": {"Const": literal(word)}},
                            "branches": [
                                [{"Value": [first_id + 1, literal(word * 2 + 1)]}, 1],
                                [{"Deduplicated": first_id}, 2],
                            ]
                        },
                        "branches": [1, 2],
                    }
                }
            },
        }
        cfg_block = [assign((0, literal(word)))] if extra_block else []
        rows = [
            None,
            function(
                [{"Ident": ["OFFSET", 0]}], 1, [assign((0, {"Value": [first_id, literal(word)]}))]
            ),
            function([{"Ident": ["by_size", 0]}], 2, [switch]),
            function([{"Ident": ["same", 0]}], 3, [assign((0, literal(7)))]),
            function([{"Ident": ["cfg_differs", 0]}], 4, [assign((0, literal(word))), *cfg_block]),
            # One statement order per artefact, so the literals of the two
            # locals line up only by position.
            function(
                [{"Ident": ["reordered", 0]}],
                6,
                [assign(*([(1, literal(word)), (0, literal(7))][:: -1 if swapped else 1]))],
            ),
            *(
                function(
                    [{"Impl": i + first_id}, {"Ident": [name, 0]}],
                    line,
                    [assign((0, literal(value)))],
                )
                for name, line, values in (("bits", 5, impls), ("twin", 7, twins))
                for i, value in enumerate(values)
            ),
        ]
        for i, row in enumerate(rows):
            if row is not None:
                row["def_id"] = i
        return {
            "charon_version": "probe",
            "translated": {
                "crate_name": "probe",
                "files": [{"id": file_id, "name": {"Local": "src/lib.rs"}, "crate_name": "probe"}],
                "type_decls": [],
                "fun_decls": rows,
            },
            "has_errors": False,
        }

    def kind(value):
        return {"Integer": {"Unsigned": ["Usize", str(value)]}}

    try:
        host = root / "probe.ullbc"
        full = root / "probe.full"
        dest = root / "probe.layouts.ullbc"
        host.write_text(
            json.dumps(
                artefact(
                    word=8,
                    first_id=40,
                    file_id=3,
                    impls=(8, 16),
                    twins=(8, 8),
                    swapped=True,
                    extra_block=False,
                )
            ),
            encoding="utf-8",
        )
        full.write_text(
            json.dumps(
                artefact(
                    word=4,
                    first_id=5,
                    file_id=9,
                    impls=(4, 8),
                    twins=(4,),
                    swapped=False,
                    extra_block=True,
                )
            ),
            encoding="utf-8",
        )
        engine.write_layout_sidecar(full, dest, host)
        rows = json.loads(dest.read_text(encoding="utf-8"))["translated"][
            "target_integer_literals"
        ]
        arm = "/Unstructured/body/0/terminator/kind/Switch/data/branches"
        # `same` agrees, `cfg_differs` has another shape, `reordered` assigns
        # its locals in another order, the two `bits` impls share one key while
        # disagreeing on the target, and one `twin` impl is missing there.
        expected = [
            [
                1,
                [
                    [
                        "/Unstructured/body/0/statements/0/kind/Assign/1/Use/0/Const",
                        kind(8),
                        kind(4),
                    ]
                ],
            ],
            [
                2,
                [
                    [f"{arm}/0/0", kind(17), kind(9)],
                    [f"{arm}/1/0", kind(8), kind(4)],
                    [
                        arm.removesuffix("branches") + "scrutinee/Value/Const",
                        kind(8),
                        kind(4),
                    ],
                ],
            ],
        ]
        ok = rows == expected
        print(f"{'ok  ' if ok else 'FAIL'} layout sidecar records target-valued integer literals")
        if not ok:
            print(json.dumps(rows, indent=1))
        return 0 if ok else 1
    finally:
        shutil.rmtree(root, ignore_errors=True)


def run_stamp_skip(engine) -> int:
    """Skip extract when only `closure=` moved; refuse when `source=` moved."""
    failures = 0

    def expect(name, condition):
        nonlocal failures
        if condition:
            print(f"ok   {name}")
        else:
            failures += 1
            print(f"FAIL {name}")

    keys = engine.STAMP_KEYS
    base = {key: f"{key}-v1" for key in keys}
    expected = "\n".join(f"{key}={base[key]}" for key in keys)

    recorded = expected + "\n"
    ok, closure_moved = engine.stamp_skip_ok(recorded, expected)
    expect("identical stamp skips and reports closure still", ok and not closure_moved)

    crlf = expected.replace("\n", "\r\n") + "\r\n"
    ok, closure_moved = engine.stamp_skip_ok(crlf, expected)
    expect("CRLF stamp folds to the same skip", ok and not closure_moved)

    closure_only = "\n".join(
        f"{key}={base[key] if key != 'closure' else 'closure-v2'}" for key in keys
    )
    ok, closure_moved = engine.stamp_skip_ok(closure_only + "\n", expected)
    expect("closure-only move still skips", ok and closure_moved)

    source_moved = "\n".join(
        f"{key}={base[key] if key != 'source' else 'source-v2'}" for key in keys
    )
    ok, closure_moved = engine.stamp_skip_ok(source_moved + "\n", expected)
    expect("source move refuses the skip", not ok and not closure_moved)

    missing = "\n".join(f"{key}={base[key]}" for key in keys if key != "artefacts")
    ok, _ = engine.stamp_skip_ok(missing + "\n", expected)
    expect("stamp missing a gate field refuses the skip", not ok)

    uncomputed = "\n".join(
        f"{key}={engine.CLOSURE_UNCOMPUTED if key == 'closure' else base[key]}"
        for key in keys
    )
    ok, closure_moved = engine.stamp_skip_ok(recorded, uncomputed)
    expect(
        "uncomputed closure still skips and does not claim it moved",
        ok and not closure_moved,
    )

    return failures


def run_child_dirs_whose_rs_mention(engine) -> int:
    """Immediate subdirs that contain the needle, not siblings that do not."""
    failures = 0

    def expect(name, condition):
        nonlocal failures
        if condition:
            print(f"ok   {name}")
        else:
            failures += 1
            print(f"FAIL {name}")

    root = pathlib.Path(tempfile.mkdtemp()).resolve()
    try:
        (root / "keep" / "nested").mkdir(parents=True)
        (root / "skip").mkdir()
        (root / "keep" / "nested" / "lib.rs").write_text("#[majit_macros::elidable]\nfn f() {}\n")
        (root / "skip" / "lib.rs").write_text("fn g() {}\n")
        (root / "file.rs").write_text("#[majit_macros::elidable]\nfn h() {}\n")
        names = engine.child_dirs_whose_rs_mention(root, "majit_macros::")
        expect("hinted subdirectory is named", names == ["keep"])
        expect("missing root is empty", engine.child_dirs_whose_rs_mention(root / "nope", "x") == [])
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return failures


def run_charon_target_dir(engine) -> int:
    """Charon's cargo target is not the workspace `target/`."""
    failures = 0

    def expect(name, condition):
        nonlocal failures
        if condition:
            print(f"ok   {name}")
        else:
            failures += 1
            print(f"FAIL {name}")

    import hashlib
    import os

    root = pathlib.Path(tempfile.mkdtemp()).resolve()
    saved = {
        key: os.environ.pop(key, None)
        for key in ("CHARON_TARGET_DIR", "PYRE_SHARED_BUILD")
    }
    try:
        default = engine.charon_cargo_target_dir(root)
        key = hashlib.sha256(os.fsencode(root.resolve())).hexdigest()[:16]
        expect(
            "default target is keyed by a hash of the resolved worktree path",
            default == root.parent / ".pyre-build" / "charon-target" / key,
        )
        os.environ["PYRE_SHARED_BUILD"] = str(root / "shared")
        expect(
            "PYRE_SHARED_BUILD relocates the target",
            engine.charon_cargo_target_dir(root)
            == root / "shared" / "charon-target" / key,
        )
        os.environ["CHARON_TARGET_DIR"] = str(root / "explicit")
        expect(
            "CHARON_TARGET_DIR wins over the shared dir",
            engine.charon_cargo_target_dir(root) == root / "explicit",
        )
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        shutil.rmtree(root, ignore_errors=True)
    return failures


def run_prune_charon_targets(engine) -> int:
    """Hashed Charon target dirs whose worktree is gone are deleted."""
    failures = 0

    def expect(name, condition):
        nonlocal failures
        if condition:
            print(f"ok   {name}")
        else:
            failures += 1
            print(f"FAIL {name}")

    saved = {
        key: os.environ.pop(key, None)
        for key in ("CHARON_TARGET_DIR", "PYRE_SHARED_BUILD")
    }
    tmp = pathlib.Path(tempfile.mkdtemp()).resolve()
    try:
        live = tmp / "live"
        live.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=live, check=True)

        shared = tmp / "shared"
        os.environ["PYRE_SHARED_BUILD"] = str(shared)
        parent = shared / "charon-target"
        parent.mkdir(parents=True)

        live_key = engine.charon_target_key(live)
        live_dir = parent / live_key
        live_dir.mkdir()
        (live_dir / "keep.bin").write_bytes(b"keep")

        orphan_key = "deadbeefdeadbeef"
        if orphan_key == live_key:
            orphan_key = "cafebabecafebabe"
        orphan_dir = parent / orphan_key
        orphan_dir.mkdir()
        payload = b"orphan-payload"
        (orphan_dir / "gone.bin").write_bytes(payload)

        other = parent / "not-a-hash-name"
        other.mkdir()
        (other / "stay.bin").write_bytes(b"stay")

        removed = engine.prune_charon_targets(live)
        expect(
            "removes only the orphan hashed directory",
            [path.name for path, _ in removed] == [orphan_key],
        )
        expect("removed size is the payload", removed and removed[0][1] == len(payload))
        expect("orphan directory is gone", not orphan_dir.exists())
        expect("live hashed directory remains", live_dir.is_dir())
        expect("non-hex child remains", other.is_dir())
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        shutil.rmtree(tmp, ignore_errors=True)
    return failures


def _run_llbc_store_pass(engine, root, expect, *, compress: bool) -> None:
    """One store layout: legacy (`LLBC_STORE_COMPRESS=off`) or compressed."""
    store = pathlib.Path(tempfile.mkdtemp()).resolve()
    previous_compress = os.environ.get("LLBC_STORE_COMPRESS")
    try:
        if compress:
            os.environ.pop("LLBC_STORE_COMPRESS", None)
        else:
            os.environ["LLBC_STORE_COMPRESS"] = "off"

        fields = {key: f"{key}-v1" for key in engine.STAMP_KEYS}
        path1 = engine.llbc_store_entry_dir(store, fields)
        expect(
            "entry name is source=",
            path1.name == fields["source"],
        )
        expect(
            "bucket is 32 hex chars",
            len(path1.parent.name) == 32
            and all(c in "0123456789abcdef" for c in path1.parent.name),
        )
        twin = dict(fields)
        twin["closure"] = "closure-other"
        twin["artefacts"] = "artefacts-other"
        path2 = engine.llbc_store_entry_dir(store, twin)
        expect("bucket/entry ignore closure= and artefacts=", path1 == path2)
        moved_source = dict(fields)
        moved_source["source"] = "source-v2"
        path_source = engine.llbc_store_entry_dir(store, moved_source)
        expect(
            "source= is the entry and stays in the same bucket",
            path_source.parent == path1.parent and path_source.name == "source-v2",
        )
        moved_flags = dict(fields)
        moved_flags["flags"] = "flags-v2"
        path_flags = engine.llbc_store_entry_dir(store, moved_flags)
        expect("flags= moves the bucket", path_flags.parent != path1.parent)
        expect(
            "bucket/entry derivation is deterministic",
            path1 == engine.llbc_store_entry_dir(store, fields),
        )
        payload = "\n".join(
            f"{key}={fields[key]}" for key in engine.STORE_BUCKET_KEYS
        )
        expect(
            "bucket digest matches STORE_BUCKET_KEYS join",
            path1.parent.name
            == hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32],
        )
        expect(
            "STORE_BUCKET_KEYS omit closure and artefacts",
            "closure" not in engine.STORE_BUCKET_KEYS
            and "artefacts" not in engine.STORE_BUCKET_KEYS
            and "source" not in engine.STORE_BUCKET_KEYS,
        )

        src = root / "clone-src.bin"
        dst = root / "clone-dst.bin"
        src.write_bytes(b"clone-payload-bytes")
        engine.clone_file(src, dst)
        expect("clone_file copies bytes", dst.read_bytes() == src.read_bytes())
        expect(
            "clone_file uses a distinct inode",
            src.stat().st_ino != dst.stat().st_ino,
        )

        dest_dir = root / ("out-compressed" if compress else "out")
        dest_dir.mkdir()
        artefact = dest_dir / "probe.ullbc"
        readfiles = dest_dir / "probe.ullbc.readfiles"
        fingerprint = dest_dir / "probe.ullbc.fingerprint"
        provenance = dest_dir / "probe.ullbc.provenance"
        artefact.write_bytes(b"ULLBC-v1")
        readfiles.write_text("src/lib.rs\n")
        fingerprint.write_text("crate=probe\n")
        provenance.write_text("crate=probe\n")
        pub_fields = dict(fields)
        pub_fields["crate"] = "probe"
        pub_fields["source"] = "abc" * 8
        sources = [artefact, readfiles, fingerprint, provenance]

        def published_ullbc_bytes(entry_dir: pathlib.Path, tag: str) -> bytes:
            name = "probe.ullbc"
            if compress:
                decoded = dest_dir / f"{name}.{tag}"
                engine.zstd_decompress_file(entry_dir / f"{name}.zst", decoded)
                return decoded.read_bytes()
            return (entry_dir / name).read_bytes()

        entry = engine.publish_llbc_store_entry(store, pub_fields, sources)
        expect("publish creates the entry dir", entry.is_dir())
        expect(
            "publish clones the artefact",
            published_ullbc_bytes(entry, "after-publish") == b"ULLBC-v1",
        )
        expect("publish writes last-used", (entry / "last-used").is_file())
        leftover = list(entry.parent.glob("*.tmp-*"))
        expect("publish leaves no tmp dir", leftover == [])

        marker = entry / "last-used"
        past = time.time() - 1000
        os.utime(marker, (past, past))
        artefact.write_bytes(b"ULLBC-v2-should-not-land")
        again = engine.publish_llbc_store_entry(store, pub_fields, sources)
        expect("second publish returns the existing entry", again == entry)
        expect(
            "publish does not overwrite an existing entry",
            published_ullbc_bytes(entry, "after-second-publish") == b"ULLBC-v1",
        )
        expect(
            "existing publish only touches last-used",
            marker.stat().st_mtime > past + 500,
        )

        now = time.time()
        old_fields = dict(fields)
        old_fields["crate"] = "probe"
        old_fields["source"] = "old" * 8
        new_fields = dict(fields)
        new_fields["crate"] = "probe"
        new_fields["source"] = "new" * 8
        stale_fields = dict(fields)
        stale_fields["platform"] = "goneplat"
        stale_fields["crate"] = "gonecrate"
        stale_fields["source"] = "stale" * 5
        old_entry = engine.publish_llbc_store_entry(store, old_fields, sources)
        new_entry = engine.publish_llbc_store_entry(store, new_fields, sources)
        stale_entry = engine.publish_llbc_store_entry(store, stale_fields, sources)
        os.utime(old_entry / "last-used", (now - 15 * 86400, now - 15 * 86400))
        os.utime(new_entry / "last-used", (now - 1 * 86400, now - 1 * 86400))
        os.utime(stale_entry / "last-used", (now - 15 * 86400, now - 15 * 86400))
        tmp_dir = (
            store
            / fields["platform"]
            / "probe"
            / "deadbucket"
            / "tmpentry.tmp-1-dead"
        )
        tmp_dir.mkdir(parents=True)
        (tmp_dir / "junk").write_bytes(b"x" * 8)
        os.utime(tmp_dir, (now - 2 * 86400, now - 2 * 86400))

        engine.prune_llbc_store(store, max_age_days=14)
        expect("prune removes a 15-day-old entry", not old_entry.exists())
        expect("prune keeps a 1-day-old entry", new_entry.is_dir())
        expect("prune removes an old .tmp- dir", not tmp_dir.exists())
        stale_platform = "goneplat.zst" if compress else "goneplat"
        expect(
            "prune removes empty parents of a stale platform",
            not (store / stale_platform).exists(),
        )
        expect(
            "prune removes the empty tmp bucket",
            not (store / fields["platform"] / "probe" / "deadbucket").exists(),
        )

        marker_prune = store / ".last-prune"
        marker_prune.touch()
        # Recreate a 15-day-old entry under a fresh crate so the 24 h gate
        # has something it would delete if it ran.
        gate_fields = dict(fields)
        gate_fields["crate"] = "gatecrate"
        gate_fields["source"] = "gate" * 8
        gate_entry = engine.publish_llbc_store_entry(store, gate_fields, sources)
        os.utime(gate_entry / "last-used", (now - 15 * 86400, now - 15 * 86400))
        ran = engine.maybe_prune_llbc_store(store)
        expect("fresh .last-prune skips the 24 h prune", ran is False)
        expect("24 h gate leaves the old entry", gate_entry.is_dir())
        os.utime(marker_prune, (now - 25 * 3600, now - 25 * 3600))
        ran = engine.maybe_prune_llbc_store(store)
        expect("stale .last-prune runs prune", ran is True)
        expect("periodic prune removes the old entry", not gate_entry.exists())
        expect(
            "periodic prune refreshes .last-prune",
            marker_prune.stat().st_mtime > now - 60,
        )

        os.environ["LLBC_STORE"] = "off"
        path, msg = engine.llbc_store_dir(root)
        expect(
            "LLBC_STORE=off disables the store",
            path is None and "disabled" in msg and "off" in msg,
        )
        os.environ["LLBC_STORE"] = "0"
        path, msg = engine.llbc_store_dir(root)
        expect(
            "LLBC_STORE=0 disables the store",
            path is None and "disabled" in msg,
        )
        os.environ["LLBC_STORE"] = ""
        path, msg = engine.llbc_store_dir(root)
        expect(
            "empty LLBC_STORE disables the store",
            path is None and "disabled" in msg,
        )
        os.environ.pop("LLBC_STORE", None)
        os.environ["CI"] = "1"
        path, msg = engine.llbc_store_dir(root)
        expect(
            "CI=1 disables the store by default",
            path is None and "disabled" in msg and "CI" in msg,
        )
        os.environ["LLBC_STORE"] = str(store)
        path, msg = engine.llbc_store_dir(root)
        expect(
            "explicit LLBC_STORE path wins over CI",
            path == store and "disabled" not in msg,
        )
        os.environ.pop("LLBC_STORE", None)
        os.environ.pop("CI", None)
        path, msg = engine.llbc_store_dir(root)
        expect(
            "default store is <shared>/llbc-store",
            path == engine.shared_build_dir(root) / "llbc-store",
        )

        dest = root / "probe.ullbc"
        dest.write_bytes(b"x")
        dest.with_suffix(dest.suffix + ".provenance").write_text(
            "crate=probe\n"
            "head_before=aaa\n"
            "head_after=aaa\n"
            "started=t0\n"
            "dirty_status=ok\n"
            "dirty_before=0\n"
            "dirty_in_closure=0\n"
            "dirty_outside=0\n"
            "dirty_omitted=0\n"
            "imported_from=/tmp/llbc-entry\n"
            "imported_at=2026-01-01T00:00:00\n"
        )
        parsed, dirty = engine.parse_provenance(
            dest.with_suffix(dest.suffix + ".provenance").read_text()
        )
        expect(
            "parse_provenance keeps imported_from",
            parsed.get("imported_from") == "/tmp/llbc-entry"
            and parsed.get("imported_at") == "2026-01-01T00:00:00"
            and dirty == [],
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            engine.report_provenance(dest)
        rendered = buf.getvalue()
        expect(
            "report_provenance displays the import",
            "imported from /tmp/llbc-entry" in rendered
            and "2026-01-01T00:00:00" in rendered,
        )
    finally:
        if previous_compress is None:
            os.environ.pop("LLBC_STORE_COMPRESS", None)
        else:
            os.environ["LLBC_STORE_COMPRESS"] = previous_compress
        shutil.rmtree(store, ignore_errors=True)


def run_llbc_store(engine) -> int:
    """Content-addressed LLBC store: path, clone, publish, prune, disablement."""
    failures = 0

    def expect(name, condition):
        nonlocal failures
        if condition:
            print(f"ok   {name}")
        else:
            failures += 1
            print(f"FAIL {name}")

    saved = {
        key: os.environ.pop(key, None)
        for key in (
            "LLBC_STORE",
            "CI",
            "PYRE_SHARED_BUILD",
            "LLBC_STORE_MAX_AGE_DAYS",
            "LLBC_STORE_MAX_BYTES",
            "LLBC_STORE_COMPRESS",
        )
    }
    root = pathlib.Path(tempfile.mkdtemp()).resolve()
    try:
        compress_passes = [False]
        if engine.zstd_available():
            compress_passes.append(True)
        else:
            print("skip: llbc store compression (zstd unavailable)")
        for compress in compress_passes:
            _run_llbc_store_pass(engine, root, expect, compress=compress)
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        shutil.rmtree(root, ignore_errors=True)
    return failures


def run_parse_layout_targets_env(engine) -> int:
    """`LLBC_LAYOUT_TARGETS` accepts empty string and `none` for host-only."""
    cases = [
        ("", ()),
        ("  ", ()),
        ("none", ()),
        ("NONE", ()),
        (" none ", ()),
        ("wasm32-unknown-unknown", ("wasm32-unknown-unknown",)),
        ("wasm32-unknown-unknown, aarch64-unknown-linux-gnu", ("wasm32-unknown-unknown", "aarch64-unknown-linux-gnu")),
    ]
    failures = 0
    for raw, expected in cases:
        actual = engine.parse_layout_targets_env(raw)
        if actual == expected:
            print(f"ok   parse_layout_targets_env({raw!r}) == {expected!r}")
        else:
            failures += 1
            print(f"FAIL parse_layout_targets_env({raw!r}): expected {expected!r}, got {actual!r}")
    reject_cases = [
        "none,wasm32-unknown-unknown",
        "wasm32-unknown-unknown, NONE",
    ]
    for raw in reject_cases:
        try:
            actual = engine.parse_layout_targets_env(raw)
        except SystemExit:
            print(f"ok   parse_layout_targets_env({raw!r}) raises SystemExit")
            continue
        failures += 1
        print(f"FAIL parse_layout_targets_env({raw!r}): expected SystemExit, got {actual!r}")
    return failures


def _write_fnaddr_stamps(engine, dest_dir: pathlib.Path, *, source_by_crate: dict[str, str]):
    for crate in engine.FNADDR_PUBLICATION_CRATES:
        fields = {key: f"{key}-v1" for key in engine.STAMP_KEYS}
        fields["crate"] = crate
        fields["platform"] = "testplat"
        fields["source"] = source_by_crate[crate]
        stamp = dest_dir / f"{crate}.ullbc.fingerprint"
        stamp.write_text("\n".join(f"{key}={fields[key]}" for key in engine.STAMP_KEYS) + "\n")
        (dest_dir / f"{crate}.ullbc").write_bytes(b"ULLBC")


def _stub_fnaddr_bootstrap(root, dest: pathlib.Path) -> None:
    tmp = dest.with_name(dest.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    (tmp / "manifest.json").write_text(
        json.dumps({"schema": "3", "key": dest.name, "targets": 0, "emitted": 0, "skipped": 0})
        + "\n"
    )
    (tmp / "targets.json").write_text("[]\n")
    crate_dir = tmp / "majit-rlib"
    crate_dir.mkdir()
    (crate_dir / "__index.rs").write_text(
        "pub fn generated_fnaddr_rows() -> Vec<(&'static str, i64)> { Vec::new() }\n"
    )
    if dest.exists():
        shutil.rmtree(dest)
    tmp.rename(dest)


def run_fnaddr_publication(engine) -> int:
    """Publication key, up-to-date skip, interrupted tmp, store import. No cargo."""
    failures = 0

    def expect(name, condition):
        nonlocal failures
        if condition:
            print(f"ok   {name}")
        else:
            failures += 1
            print(f"FAIL {name}")

    saved = {
        key: os.environ.pop(key, None)
        for key in ("LLBC_STORE", "CI", "LLBC_STORE_COMPRESS")
    }
    root = pathlib.Path(tempfile.mkdtemp()).resolve()
    try:
        dest_dir = root / "llbc"
        dest_dir.mkdir()
        sources = {
            crate: f"{crate}-src-v1" for crate in engine.FNADDR_PUBLICATION_CRATES
        }
        _write_fnaddr_stamps(engine, dest_dir, source_by_crate=sources)
        triple = "test-triple"
        key1 = engine.publication_key(dest_dir, triple, translator="translator-a")
        key1b = engine.publication_key(dest_dir, triple, translator="translator-a")
        expect("same stamp identities yield the same key", key1 == key1b)
        expect("key is 64 hex chars", len(key1) == 64 and all(c in "0123456789abcdef" for c in key1))
        expect(
            "target triple joins the key",
            engine.publication_key(dest_dir, "other-triple", translator="translator-a") != key1,
        )
        expect(
            "translator fingerprint change yields a new key",
            engine.publication_key(dest_dir, triple, translator="translator-b") != key1,
        )

        fake = root / "translator-tree"
        for rel in engine.FNADDR_PUBLICATION_TRANSLATOR_TREES:
            (fake / rel).mkdir(parents=True, exist_ok=True)
        (fake / "pyre/pyre-jit-trace").mkdir(parents=True, exist_ok=True)
        src = fake / "majit/majit-translate/src/lib.rs"
        src.write_text("fn a() {}\n")
        fp_a = engine.translator_fingerprint(fake)
        src.write_text("fn b() {}\n")
        fp_b = engine.translator_fingerprint(fake)
        expect("translator source change yields a new fingerprint", fp_a != fp_b)
        expect(
            "translator source change yields a new publication key",
            engine.publication_key(dest_dir, triple, root=fake)
            != engine.publication_key(dest_dir, triple, translator=fp_a),
        )

        changed = dict(sources)
        changed["pyre-object"] = "pyre-object-src-v2"
        _write_fnaddr_stamps(engine, dest_dir, source_by_crate=changed)
        key2 = engine.publication_key(dest_dir, triple, translator="translator-a")
        expect("one fingerprint source= change yields a new key", key2 != key1)

        _write_fnaddr_stamps(engine, dest_dir, source_by_crate=sources)
        key = engine.publication_key(dest_dir, triple, translator="translator-a")
        dest = engine.fnaddr_publication_dir(dest_dir, key)
        dest.mkdir(parents=True)
        (dest / "manifest.json").write_text("{}\n")
        called = []

        def refuse_cargo(root_arg, dest_arg):
            called.append((root_arg, dest_arg))
            raise AssertionError("cargo must not run when the manifest exists")

        engine.generate_fnaddr_publication(
            dest_dir, key, root=root, run_bootstrap=refuse_cargo
        )
        expect("up-to-date skip does not invoke cargo", called == [])

        shutil.rmtree(dest)
        tmp = engine.fnaddr_publication_tmp(dest)
        tmp.mkdir(parents=True)
        junk = tmp / "junk"
        junk.write_text("interrupted")
        engine.generate_fnaddr_publication(
            dest_dir, key, root=root, run_bootstrap=_stub_fnaddr_bootstrap
        )
        expect("interrupted .tmp is removed before bootstrap", not junk.exists())
        expect(
            "bootstrap install writes manifest.json",
            (dest / "manifest.json").is_file(),
        )
        expect("bootstrap tmp dir is gone after rename", not tmp.exists())
        expect(
            "bootstrap writes current pointer",
            (dest.parent / "current").read_text(encoding="utf-8").strip() == key,
        )

        store = root / "store"
        os.environ["LLBC_STORE"] = str(store)
        os.environ["LLBC_STORE_COMPRESS"] = "off"
        engine.store_fnaddr_publication(store, dest_dir, key)
        platform = engine.fnaddr_publication_platform(dest_dir)
        entry = engine.fnaddr_publication_store_entry(
            store, platform, key, compressed=False
        )
        expect("store entry is four levels under the store", entry.is_dir())
        expect(
            "store keeps uncompressed JSON",
            (entry / "manifest.json").is_file() and (entry / "targets.json").is_file(),
        )
        expect(
            "store keeps owner fragments",
            (entry / "majit-rlib" / "__index.rs").is_file(),
        )
        shutil.rmtree(dest)
        expect("local publication removed before import", not dest.exists())
        imported = engine.import_fnaddr_publication(store, dest_dir, key)
        expect("store import restores the keyed directory", imported)
        expect(
            "imported manifest matches the stored object",
            (dest / "manifest.json").read_text() == (entry / "manifest.json").read_text(),
        )
        expect(
            "imported fragments match the stored object",
            (dest / "majit-rlib" / "__index.rs").read_text()
            == (entry / "majit-rlib" / "__index.rs").read_text(),
        )

        os.environ["LLBC_STORE"] = "off"
        store_off, _ = engine.llbc_store_dir(root)
        expect("LLBC_STORE=off disables the publication store", store_off is None)

        stale = dest.parent / ("0" * 64)
        stale.mkdir()
        (stale / "manifest.json").write_text("{}\n")
        (dest.parent / "current").write_text(key + "\n")
        engine.prune_stale_fnaddr_publication_dirs(dest.parent, key)
        expect("stale keyed dirs other than keep are removed", not stale.exists())
        expect("current key remains after prune", dest.is_dir())
        expect(
            "current pointer survives prune",
            (dest.parent / "current").is_file()
            and (dest.parent / "current").read_text(encoding="utf-8").strip() == key,
        )
        expect(
            "fnaddr bootstrap uses cargo check --release --lib",
            engine.fnaddr_bootstrap_cargo_command()
            == [
                "cargo",
                "check",
                "--release",
                "-p",
                "pyre-jit-trace",
                "--lib",
                "--features",
                "prepass-module",
            ],
        )
        repo_root = ROOT.parent
        proc = subprocess.run(
            [sys.executable, str(ROOT / "extract-llbc.py"), "--translator-fingerprint"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        cli_fp = proc.stdout.strip()
        expect(
            "--translator-fingerprint matches translator_fingerprint(repo_root)",
            proc.returncode == 0
            and len(cli_fp) == 64
            and all(c in "0123456789abcdef" for c in cli_fp)
            and cli_fp == engine.translator_fingerprint(repo_root),
        )
    finally:
        for key_name, value in saved.items():
            if value is None:
                os.environ.pop(key_name, None)
            else:
                os.environ[key_name] = value
        shutil.rmtree(root, ignore_errors=True)
    return failures


def main() -> None:
    engine = load_engine()
    failures = (
        run(engine)
        + run_fingerprint(engine)
        + run_layout_sidecar(engine)
        + run_target_integer_literals(engine)
        + run_parse_layout_targets_env(engine)
        + run_stamp_skip(engine)
        + run_child_dirs_whose_rs_mention(engine)
        + run_charon_target_dir(engine)
        + run_prune_charon_targets(engine)
        + run_llbc_store(engine)
        + run_fnaddr_publication(engine)
    )
    if failures:
        raise SystemExit(f"llbc_extract_selftest: {failures} failed")
    print("llbc_extract_selftest: all passed")


if __name__ == "__main__":
    main()
