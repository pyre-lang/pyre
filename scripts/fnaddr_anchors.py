#!/usr/bin/env python3
"""Add or verify `__majit_fnaddr` include anchors from the publication manifest."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CRATE_SRC = (
    ("majit-rlib", "majit_rlib", "majit/majit-rlib/src/"),
    ("pyre-object", "pyre_object", "pyre/pyre-object/src/"),
    ("pyre-interpreter", "pyre_interpreter", "pyre/pyre-interpreter/src/"),
    ("pyre-module", "pyre_module", "pyre/pyre-module/src/"),
    ("pyre-jit", "pyre_jit", "pyre/pyre-jit/src/"),
)
ALLOWED = {"pyre_object", "pyre_interpreter", "majit_rlib"}

INDEX_BLOCK = """
#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(env!("MAJIT_FNADDR_PUBLICATION_DIR"), "/__index.rs"));
}

#[cfg(majit_fnaddr_fragments)]
pub use __majit_fnaddr::generated_fnaddr_rows;

#[cfg(not(majit_fnaddr_fragments))]
pub fn generated_fnaddr_rows() -> Vec<(&'static str, i64)> {
    Vec::new()
}
"""

ANCHOR_RE = re.compile(
    r"mod\s+__majit_fnaddr\s*\{.*?include!\s*\(\s*concat!\s*\(\s*env!\s*\(\s*\"MAJIT_FNADDR_PUBLICATION_DIR\"\s*\)\s*,\s*\"/([A-Za-z0-9_]+)\.rs\"\s*\)\s*\)\s*;",
    re.S,
)


def publication_dir() -> Path | None:
    root = ROOT / "target" / "llbc" / "fnaddr-publication"
    current = root / "current"
    if current.is_file():
        key = current.read_text(encoding="utf-8").strip()
        dest = root / key
        if (dest / "targets.json").is_file():
            return dest
    if not root.is_dir():
        return None
    keyed = [p for p in root.iterdir() if p.is_dir() and (p / "targets.json").is_file()]
    if len(keyed) == 1:
        return keyed[0]
    if keyed:
        keyed.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return keyed[0]
    return None


def file_module_path(source: str) -> tuple[str, list[str]] | None:
    for cargo, rust_name, prefix in CRATE_SRC:
        if not source.startswith(prefix):
            continue
        rest = source[len(prefix) :]
        if rest.endswith("/mod.rs"):
            rest = rest[: -len("/mod.rs")]
        elif rest.endswith(".rs"):
            rest = rest[:-3]
        else:
            return None
        segs = [rust_name]
        if rest != "lib":
            segs.extend(part for part in rest.split("/") if part)
        return cargo, segs
    return None


def rust_ident(seg: str) -> bool:
    if not seg or not (seg[0].isascii() and (seg[0].isalpha() or seg[0] == "_")):
        return False
    if not all(c.isalnum() or c == "_" for c in seg):
        return False
    return True


def super_call_path(module: list[str], decl_path: str) -> bool:
    segs = [s for s in decl_path.split("::") if s]
    if len(segs) <= len(module) or segs[: len(module)] != module:
        return False
    rest = segs[len(module) :]
    if not rest or len(rest) > 2:
        return False
    return all(rust_ident(seg) for seg in rest)


def has_inline_mod(text: str, name: str) -> bool:
    return f"mod {name} {{" in text


def is_real_owner_module(source: str, module: list[str]) -> bool:
    parsed = file_module_path(source)
    if parsed is None:
        return False
    _, file_mod = parsed
    if module == file_mod:
        return True
    if module[: len(file_mod)] != file_mod:
        return False
    path = ROOT / source
    if not path.is_file():
        return False
    text = path.read_text(encoding="utf-8")
    return all(has_inline_mod(text, seg) for seg in module[len(file_mod) :])


def crate_head(path: str) -> str:
    return path.split("::", 1)[0]


def load_rows(dest: Path) -> list[dict]:
    return json.loads((dest / "targets.json").read_text(encoding="utf-8"))


def predicted_emitted(rows: list[dict]) -> list[dict]:
    out = []
    for row in rows:
        status = row.get("status")
        decl = row.get("decl_path") or row.get("path") or ""
        head = crate_head(decl)
        if status == "emitted":
            out.append(row)
            continue
        if status == "not-public":
            if row.get("generic"):
                continue
            if head not in ALLOWED:
                continue
            out.append(row)
            continue
        if status == "not-local" and head in ALLOWED:
            if row.get("generic"):
                continue
            out.append(row)
    return out


def nameable_modules(rows: list[dict], *, emitted_only: bool) -> set[tuple[str, tuple[str, ...]]]:
    chosen = rows if emitted_only else predicted_emitted(rows)
    modules: set[tuple[str, tuple[str, ...]]] = set()
    files_with_nested: set[str] = set()
    for row in chosen:
        if emitted_only and row.get("status") != "emitted":
            continue
        identity = row.get("identity") or {}
        source = identity.get("owner_source_file")
        module = identity.get("owner_module_path")
        if not source or not module:
            continue
        decl = row.get("decl_path") or row.get("path") or ""
        if not is_real_owner_module(source, module):
            continue
        if not super_call_path(module, decl):
            continue
        parsed = file_module_path(source)
        if parsed is None:
            continue
        _, file_mod = parsed
        modules.add((source, tuple(module)))
        modules.add((source, tuple(file_mod)))
        if module != file_mod:
            files_with_nested.add(source)
    return modules


def module_key(module: tuple[str, ...] | list[str]) -> str:
    return "__".join(module)


def find_mod_blocks(text: str, name: str) -> list[tuple[int, int]]:
    """Return (open_brace, close_brace) for each `mod name { ... }`."""
    blocks = []
    pattern = re.compile(rf"\bmod\s+{re.escape(name)}\s*{{")
    for match in pattern.finditer(text):
        open_brace = match.end() - 1
        close = match_brace(text, open_brace)
        if close is not None:
            blocks.append((open_brace, close))
    return blocks


def match_brace(text: str, open_idx: int) -> int | None:
    depth = 0
    i = open_idx
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "/":
            if text.startswith("//", i):
                nl = text.find("\n", i)
                i = n if nl < 0 else nl + 1
                continue
            if text.startswith("/*", i):
                end = text.find("*/", i + 2)
                i = n if end < 0 else end + 2
                continue
        if ch == "b" and i + 1 < n and text[i + 1] in "\"'":
            i += 1
            ch = text[i]
        if ch == "r" and i + 1 < n and text[i + 1] in "\"#":
            j = i + 1
            hashes = 0
            while j < n and text[j] == "#":
                hashes += 1
                j += 1
            if j < n and text[j] == '"':
                end_pat = '"' + "#" * hashes
                found = text.find(end_pat, j + 1)
                i = n if found < 0 else found + len(end_pat)
                continue
        if ch == '"':
            i += 1
            while i < n:
                if text[i] == "\\":
                    i += 2
                    continue
                if text[i] == '"':
                    i += 1
                    break
                i += 1
            continue
        if ch == "'":
            if i + 1 < n and (text[i + 1].isalpha() or text[i + 1] == "_"):
                i += 2
                while i < n and (text[i].isalnum() or text[i] == "_"):
                    i += 1
                continue
            i += 1
            if i < n and text[i] == "\\":
                i += 2
            elif i < n:
                i += 1
            if i < n and text[i] == "'":
                i += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return None


def anchor_text(key: str) -> str:
    return (
        f"#[cfg(majit_fnaddr_fragments)]\n"
        f"pub(crate) mod __majit_fnaddr {{\n"
        f'    include!(concat!(env!("MAJIT_FNADDR_PUBLICATION_DIR"), "/{key}.rs"));\n'
        f"}}\n"
    )


FILE_LEVEL_ANCHOR_RE = re.compile(
    r"\n#\[cfg\(majit_fnaddr_fragments\)\]\n"
    r"pub\(crate\) mod __majit_fnaddr \{\n"
    r'    include!\(concat!\(env!\("MAJIT_FNADDR_PUBLICATION_DIR"\), "/([A-Za-z0-9_]+)\.rs"\)\);\n'
    r"\}\n"
)


def dedupe_file_level_anchors(path: Path) -> int:
    text = path.read_text(encoding="utf-8")
    seen: set[str] = set()
    removed = 0

    def repl(match: re.Match[str]) -> str:
        nonlocal removed
        key = match.group(1)
        if key in seen:
            removed += 1
            return "\n"
        seen.add(key)
        return match.group(0)

    new = FILE_LEVEL_ANCHOR_RE.sub(repl, text)
    if new != text:
        path.write_text(new, encoding="utf-8")
    return removed


def ensure_file_anchor(path: Path, key: str) -> bool:
    text = path.read_text(encoding="utf-8")
    if re.search(
        rf'env!\("MAJIT_FNADDR_PUBLICATION_DIR"\),\s*"/{re.escape(key)}\.rs"',
        text,
    ):
        return False
    block = anchor_text(key)
    if not text.endswith("\n"):
        text += "\n"
    path.write_text(text + "\n" + block, encoding="utf-8")
    return True


def ensure_inline_anchor(path: Path, extra_seg: str, key: str) -> int:
    text = path.read_text(encoding="utf-8")
    blocks = find_mod_blocks(text, extra_seg)
    if not blocks:
        raise SystemExit(f"fnaddr_anchors: no inline `mod {extra_seg} {{` in {path}")
    added = 0
    # Insert from the end so earlier indices stay valid.
    for open_brace, close in reversed(blocks):
        block_text = text[open_brace : close + 1]
        if f"{key}.rs" in block_text:
            continue
        block = "\n" + "\n".join(
            "    " + line if line else "" for line in anchor_text(key).splitlines()
        ) + "\n"
        text = text[:close] + block + text[close:]
        added += 1
    if added:
        path.write_text(text, encoding="utf-8")
    return added


def ensure_index_anchor(lib_rs: Path) -> bool:
    text = lib_rs.read_text(encoding="utf-8")
    if 'env!("MAJIT_FNADDR_PUBLICATION_DIR"), "/__index.rs"' in text or 'env!("MAJIT_FNADDR_PUBLICATION_DIR"), "/__index.rs"' in text.replace(
        "\n", " "
    ):
        if "fn generated_fnaddr_rows" in text or "generated_fnaddr_rows" in text:
            return False
    if "/__index.rs" in text and "generated_fnaddr_rows" in text:
        return False
    if not text.endswith("\n"):
        text += "\n"
    lib_rs.write_text(text + INDEX_BLOCK, encoding="utf-8")
    return True


def crate_lib_rs() -> list[Path]:
    paths = []
    for _cargo, _rust, prefix in CRATE_SRC:
        paths.append(ROOT / prefix / "lib.rs")
    return paths


def cmd_write() -> int:
    dest = publication_dir()
    if dest is None:
        raise SystemExit("fnaddr_anchors: no publication targets.json under target/llbc/fnaddr-publication")
    rows = load_rows(dest)
    modules = nameable_modules(rows, emitted_only=False)
    added_files = 0
    added_inline = 0
    added_index = 0
    for path in crate_lib_rs():
        if ensure_index_anchor(path):
            added_index += 1
    for source, module in sorted(modules):
        path = ROOT / source
        parsed = file_module_path(source)
        if parsed is None:
            continue
        _, file_mod = parsed
        if tuple(file_mod) == module:
            if ensure_file_anchor(path, module_key(module)):
                added_files += 1
            continue
        extra = module[len(file_mod) :]
        if not extra:
            continue
        if ensure_file_anchor(path, module_key(file_mod)):
            added_files += 1
        for depth, child in enumerate(extra):
            nested_key = module_key(module[: len(file_mod) + depth + 1])
            added_inline += ensure_inline_anchor(path, child, nested_key)
    deduped = 0
    for source, _module in modules:
        deduped += dedupe_file_level_anchors(ROOT / source)
    for path in crate_lib_rs():
        if path.is_file():
            deduped += dedupe_file_level_anchors(path)
    print(
        f"fnaddr_anchors --write: file={added_files} inline={added_inline} "
        f"index={added_index} modules={len(modules)} deduped={deduped}"
    )
    return 0


def scan_all_anchors() -> dict[tuple[str, str], str]:
    found: dict[tuple[str, str], str] = {}
    for _cargo, rust_name, prefix in CRATE_SRC:
        src = ROOT / prefix
        for path in src.rglob("*.rs"):
            rel = path.relative_to(ROOT).as_posix()
            text = path.read_text(encoding="utf-8")
            if "__majit_fnaddr" not in text:
                continue
            for match in ANCHOR_RE.finditer(text):
                key = match.group(1)
                if key == "__index":
                    key = rust_name
                found[(rel, key)] = match.group(0)
    return found


def cmd_check() -> int:
    dest = publication_dir()
    if dest is None:
        raise SystemExit("fnaddr_anchors: no publication targets.json under target/llbc/fnaddr-publication")
    rows = load_rows(dest)
    required = nameable_modules(rows, emitted_only=True)
    if not required:
        # Before a schema-3 extract, emitted rows are the public-only set.
        required = nameable_modules(rows, emitted_only=False)
        print("fnaddr_anchors --check: no emitted nameable modules; checking predicted set")
    anchors = scan_all_anchors()
    missing = []
    for source, module in sorted(required):
        key = module_key(module)
        if (source, key) not in anchors:
            missing.append(f"  {source} :: {'::'.join(module)} ({key}.rs)")
    index_missing = []
    for path in crate_lib_rs():
        text = path.read_text(encoding="utf-8")
        if "/__index.rs" not in text or "generated_fnaddr_rows" not in text:
            index_missing.append(str(path.relative_to(ROOT)))
    if missing or index_missing:
        if missing:
            print("fnaddr_anchors --check: missing module anchors:")
            print("\n".join(missing))
        if index_missing:
            print("fnaddr_anchors --check: missing crate-root index:")
            print("\n".join(f"  {p}" for p in index_missing))
        return 1
    print(
        f"fnaddr_anchors --check: ok anchors={len(anchors)} required={len(required)}"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.write:
        return cmd_write()
    return cmd_check()


if __name__ == "__main__":
    raise SystemExit(main())
