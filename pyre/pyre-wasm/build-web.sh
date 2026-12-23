#!/usr/bin/env bash
#
# Build the browser (web / wasm-bindgen) flavour of pyre-wasm and stage the
# artefacts that www/index.html loads.
#
# Both the `web` and `wasm-host` builds of this single crate emit to the shared
# target/wasm32-unknown-unknown/release/pyre_wasm.wasm path, so a later build
# of the other flavour (or check.py, which builds wasm-host) overwrites it. This
# script snapshots the web output to a feature-distinct pyre_wasm.web.wasm
# immediately and feeds that snapshot to wasm-bindgen, so the deployed module
# never depends on the shared path surviving. (check.py does the mirror image
# for wasm-host -> pyre_wasm.wasm-host.wasm.)
#
# Requires: the wasm32-unknown-unknown rustup target and wasm-bindgen-cli
# (`cargo install wasm-bindgen-cli`, matching the crate's wasm-bindgen version).
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

target_dir="target/wasm32-unknown-unknown/release"
raw_wasm="$target_dir/pyre_wasm.wasm"
web_wasm="$target_dir/pyre_wasm.web.wasm"
www_dir="pyre/pyre-wasm/www"
glue_src="majit/majit-backend-wasm/js/jit_glue.js"

if ! command -v wasm-bindgen >/dev/null 2>&1; then
    echo "error: wasm-bindgen not found; run 'cargo install wasm-bindgen-cli'" >&2
    exit 1
fi

# `web` selects the wasm-bindgen entry point, getrandom's wasm_js backend, and
# the embedded stdlib VFS (no host filesystem in the browser). `--export-table`
# exposes __indirect_function_table for the JIT glue (jit_set_table) and
# `--growable-table` drops its fixed maximum so the glue can append compiled
# trace functions; unlike the wasm-host build, web does not use getrandom's
# `custom` backend. `majit_no_mergefunc` and the two llvm-args are one switch
# (`majit_ir::icf`): published helpers keep distinct table slots because LLVM's
# MergeFunctions pass is off, not because each carries a token. `check.py` asks
# the wasm-host build, made with the same flags, whether the slots are distinct.
RUSTFLAGS='-C link-arg=--export-table -C link-arg=--growable-table -C link-arg=-zstack-size=8388608 --cfg majit_no_mergefunc -C llvm-args=-opt-disable=mergefunc -C llvm-args=-opt-bisect-verbose=0' \
    cargo build --release -p pyre-wasm \
    --target wasm32-unknown-unknown \
    --no-default-features --features web

# Snapshot before anything else can clobber the shared output path, then drive
# wasm-bindgen from the snapshot. `--out-name pyre_wasm` keeps the emitted
# pyre_wasm.js / pyre_wasm_bg.wasm names index.html imports, regardless of the
# snapshot's filename. `--keep-lld-exports` keeps the linker-synthesized
# `__indirect_function_table` export, which wasm-bindgen otherwise strips, so
# the JIT glue can receive the table. `--remove-name-section` drops ~4 MB of
# debug symbol names not needed in the browser.
cp "$raw_wasm" "$web_wasm"
wasm-bindgen --target web --keep-lld-exports --remove-name-section --out-dir "$www_dir" --out-name pyre_wasm "$web_wasm"

# Run wasm-opt when installed (binaryen) to shrink code size and improve V8
# baseline/TurboFan throughput. Keep all features rustc emits for wasm32. It
# may merge equal bodies: a function's address is its table slot, fixed at link
# time, so two slots stay distinct when they come to hold one function.
if command -v wasm-opt >/dev/null 2>&1; then
    bg_wasm="$www_dir/pyre_wasm_bg.wasm"
    before_bytes="$(wc -c < "$bg_wasm")"
    wasm-opt -O3 \
        --enable-bulk-memory \
        --enable-sign-ext \
        --enable-nontrapping-float-to-int \
        --enable-mutable-globals \
        "$bg_wasm" -o "$bg_wasm.opt"
    mv "$bg_wasm.opt" "$bg_wasm"
    after_bytes="$(wc -c < "$bg_wasm")"
    echo "wasm-opt -O3: ${before_bytes} -> ${after_bytes} bytes"
fi

# The JIT glue module the page imports alongside the bindgen output.
cp "$glue_src" "$www_dir/jit_glue.js"

echo "web build staged in $www_dir (snapshot: $web_wasm)"
