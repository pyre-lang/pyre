#!/bin/sh
# Fast core for JIT-quality loops. Leaves `pyre-module` out of the binary. Its
# LLBC is extracted all the same: the fnaddr publication the owner crates'
# build scripts read is written only when every crate it names is extracted
# (`scripts/llbc_extract.py` `FNADDR_PUBLICATION_CRATES`).
#
#   pyre/scripts/build-jit-core.sh
#   pyre/scripts/build-jit-core.sh --check   # cargo check, no codegen
set -e
ROOT=$(CDPATH= cd -- "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
MODE=release
if [ "${1:-}" = "--check" ]; then
    MODE=check
fi
python3 pyre/scripts/extract-llbc.py majit-rlib pyre-object pyre-interpreter pyre-module pyre-jit
# Without `pyre-module`, `pyre-jit-trace`'s prepass neither links nor hashes
# `pyre-module` and does not read its artefact.
PREPASS_FEATURE=prepass
if [ "${PYRE_PREPASS_CACHE_ONLY:-0}" = "1" ]; then
    PREPASS_FEATURE=cache-restore
fi
if [ "$MODE" = check ]; then
    exec cargo check -p pyrex --bin pyre-dynasm --no-default-features --features "dynasm,cpyext,${PREPASS_FEATURE},mimalloc"
fi
# The `jit-core` profile writes `target/jit-core/pyre-dynasm`; measure it with
# `python3 pyre/check.py --build no --backend dynasm target/jit-core/pyre-dynasm`.
exec cargo build --profile jit-core -p pyrex --bin pyre-dynasm --no-default-features --features "dynasm,cpyext,${PREPASS_FEATURE},mimalloc"
