#!/usr/bin/env python3
"""pyre driver for the Charon ULLBC extraction engine.

Declares the pyre crate table and delegates to the neutral engine in
`<repo-root>/scripts/llbc_extract.py`. Artefacts land under
`<repo-root>/target/llbc`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from llbc_extract import (  # noqa: E402
    DEFAULT_CARGO_FEATURES,
    CrateSpec,
    child_dirs_whose_rs_mention,
    llbc_dest_path,
    run_cli,
)


# Each successful extraction persists the repo-relative Local entries from the
# artefact's own `translated.files` table. That set drives `source=` on later
# checks, supplemented automatically with proc-macro sources, build scripts,
# closure manifests and Cargo.lock. The full cargo closure remains separately
# hashed as `closure=` so inputs the file table cannot prove irrelevant still
# produce a diagnostic when they move.
# `--reconstruct-panic-calls` keeps panic lang-item calls as Charon's
# `Panic` terminator and `--inline-anon-consts` keeps promoted constants
# inline at their use site; both were Charon's default before "Make
# `TerminatorKind::Panic` reconstruction optional" and "Make anon
# constant inlining optional" made them opt-in. Charon documents
# `--inline-anon-consts` as unsound only for a promoted constant used
# at `'static`, which moves it to a local.
CHARON_BODY_SHAPE_ARGS = ["--reconstruct-panic-calls", "--inline-anon-consts"]
# Passed to Charon for every pyre crate. `--hide-marker-traits` drops the
# `Sized` / `Send` / `Sync` clauses from every generic signature: nothing in
# `majit-translate` reads a trait clause, and Charon's own help names the flag
# as a translation speed-up. Measured on `pyre-interpreter`: 97 s -> 81 s of
# CPU for the host pass, with the prepass output unchanged (`jit_trace_gen.rs`,
# `jitcodes_index.bin`, `descrs_index.bin` and the rest of the build script's
# cross-process determinism set compared byte-equal across the flag).
# `--no-typecheck` was tried beside it and made the pass slower.
# `--include libc::_` translates the libc items an extracted crate reaches,
# including const initializers. A foreign NamedConst otherwise stays
# Opaque, so the named-const harvest has no literal. `majit_jitcode::rffi`
# holds the `rffi.py` `RFFI_*` flags `rposix._errno_before` /
# `_errno_after` test, module globals the flow space folds upstream.
# `majit_gc::threadlocal` holds the `rthread.py` `ThreadLocalField` offsets
# (`TLFIELD_*_OFS`, `THREADLOCAL_WORDS`) that `threadlocalref_get` /
# `get_saved_errno` read, module-level constants the flow space folds
# upstream.
# Charon name-matcher `--include` of `core` methods whose bodies would
# otherwise stay `opacity: Foreign` / `body: "Opaque"`. Pattern shape
# matches `libc::_`: `item::_` is subitems only. Inherent-impl methods
# live under an Impl segment, so `core::num::_::div_ceil` matches
# `{uN,usize}::div_ceil`. `--extract-opaque-bodies` translates every
# reached foreign body; keep the narrow list.
CHARON_CORE_INCLUDE = [
    "--include",
    "core::str::_::floor_char_boundary",
    # `str::starts_with` / `ends_with` and the `Pattern` methods they call
    # (`is_prefix_of` / `is_suffix_of`): looked-inside interpreter graphs
    # call them (`importing.rs` `name.starts_with('_')`).
    "--include",
    "core::str::_::starts_with",
    "--include",
    "core::str::_::ends_with",
    "--include",
    "core::str::pattern::_::is_prefix_of",
    "--include",
    "core::str::pattern::_::is_suffix_of",
    # What those reach: the `&str` pattern compares bytes through
    # `[u8]::starts_with` / `ends_with`; the `&String` pattern impl lives
    # in `alloc::string`.
    "--include",
    "core::slice::_::starts_with",
    "--include",
    "core::slice::_::ends_with",
    "--include",
    "alloc::string::_::is_prefix_of",
    "--include",
    "alloc::string::_::is_suffix_of",
    "--include",
    "core::num::_::is_utf8_char_boundary",
    "--include",
    "core::num::_::div_ceil",
    "--include",
    "core::num::_::saturating_add",
    "--include",
    "core::num::_::saturating_sub",
    "--include",
    "core::num::_::is_ascii_whitespace",
    "--include",
    "core::num::_::is_ascii_digit",
    "--include",
    "core::num::_::is_ascii_alphanumeric",
    "--include",
    "core::num::_::is_ascii_lowercase",
    "--include",
    "core::num::_::is_ascii_uppercase",
    "--include",
    "core::num::_::to_ascii_lowercase",
    "--include",
    "core::num::_::to_ascii_uppercase",
    # The bit both conversions flip.
    "--include",
    "core::num::ASCII_CASE_MASK",
    "--include",
    "core::num::_::wrapping_sub",
    "--include",
    "core::char::methods::_::from_u32",
    "--include",
    "core::char::methods::_::len_utf8",
    "--include",
    "core::char::convert::from_u32",
    "--include",
    "core::char::convert::char_try_from_u32",
    "--include",
    "core::char::convert::_::try_from",
    # `CharTryFromError` itself, so the `try_from` bodies' error aggregate
    # names a struct with its field rather than an opaque ADT.
    "--include",
    "core::char::convert::CharTryFromError",
    "--include",
    "core::char::methods::len_utf8",
    "--include",
    "core::ops::range::_::contains",
    "--include",
    "core::ops::range::_::new",
    "--include",
    "core::ops::range::_::start_bound",
    "--include",
    "core::ops::range::_::end_bound",
    "--include",
    "core::ops::range::RangeBounds::contains",
    # `Optioned::unpack` / `into_option` are the plain accessors the regex
    # engine calls; keep their bodies visible instead of opaque foreign calls.
    "--include",
    "optional::_::unpack",
    "--include",
    "optional::_::into_option",
    # `RangeInclusive` is a foreign struct whose fields (`start`/`end`)
    # stay `kind: Opaque` unless the type itself is included; start_bound
    # then reads those fields as `Adt` and Bound::Included unions
    # `Instance(Adt) ∪ Integer`.
    "--include",
    "core::ops::range::RangeInclusive",
    # Declared `repr(transparent)` + unique field give the size/align of `Cell<T>` (= `T`).
    "--include",
    "core::cell::Cell",
    "--include",
    "core::cell::UnsafeCell",
    # `Ref` / `RefMut` / `RefCell` stay `kind: Opaque` unless the type
    # itself is included; `Deref::deref` then cannot FieldRead `value`,
    # and `RefCell::borrow` cannot FieldRead `value` beside the flag.
    "--include",
    "core::cell::Ref",
    "--include",
    "core::cell::RefMut",
    "--include",
    "core::cell::RefCell",
    # `OnceLock<fn>` payload is the `value` field after `Once`; the type
    # stays `kind: Opaque` / empty layout unless included, so
    # `OnceLock::get` cannot derive that offset. Include the type, not
    # `::_` (the latter extracts the whole module). Associated methods
    # such as `get_or_init` may still appear; the existing prebuilt
    # fold stays in force.
    "--include",
    "std::sync::once_lock::OnceLock",
    "--include",
    "core::sync::once_lock::OnceLock",
    "--include",
    "core::cmp::impls::_::le",
    "--include",
    "core::cmp::impls::_::lt",
    # Inherent-impl combinators whose bodies Charon would otherwise leave
    # Opaque (`front` no longer desugars them). Pattern shape matches
    # `core::num::_::saturating_add`.
    "--include",
    "core::option::_::unwrap_or_default",
    "--include",
    "core::result::_::unwrap_or_default",
    "--include",
    "core::option::_::unwrap_or",
    "--include",
    "core::result::_::unwrap_or",
    "--include",
    "core::option::_::is_none",
    "--include",
    "core::option::_::is_some",
    "--include",
    "core::bool::_::then_some",
    "--include",
    "core::bool::_::then",
    "--include",
    "core::option::_::is_none_or",
    "--include",
    "core::result::_::ok",
    "--include",
    "core::result::_::as_ref",
    "--include",
    "core::result::_::map_err",
    "--include",
    "core::result::_::map_or",
    "--include",
    "core::result::_::is_ok_and",
    "--include",
    "core::option::_::map_or",
    # `map_or_else` is the FnOnce-default sibling of `map_or`.
    # `flatten` peels `Option<Option<T>>`.
    "--include",
    "core::option::_::map_or_else",
    "--include",
    "core::option::_::flatten",
    "--include",
    "core::option::_::expect",
    "--include",
    "core::option::_::unwrap",
    "--include",
    "core::result::_::unwrap",
    "--include",
    "core::result::_::expect",
    "--include",
    "core::option::_::map",
    "--include",
    "core::option::_::and_then",
    "--include",
    "core::option::_::unwrap_or_else",
    "--include",
    "core::option::_::or_else",
    "--include",
    "core::option::_::is_some_and",
    # Option `?` is `<Option<T> as Try>::branch` plus Break-arm
    # `<Option<U> as FromResidual<Option<Infallible>>>::from_residual`.
    # FunDecl names: `core::option::<Impl>::{branch,from_residual}`.
    # Do not include `core::result::_::{branch,from_residual}` (carrier
    # `result_exc` + `result_try_sites`) and do not include
    # `core::ops::try_trait::_::branch` (that pattern drags Result).
    # `core::ops::control_flow::ControlFlow` TypeDecl is already Enum.
    "--include",
    "core::option::_::branch",
    "--include",
    "core::option::_::from_residual",
    # Deref of a refcounted handle is a field read of `data` past the
    # counts; the body must be visible. Pattern shape matches
    # `core::option::_::map_or`. Chain from extracted bodies:
    # Deref -> inherent `inner()` -> `NonNull::as_ref` -> `as_ptr` ->
    # `*mut T::cast_const`; Deref Field-projects `ArcInner`/`RcInner`
    # (`data` / `value`); `inner` Field-projects `Arc`/`Rc` (`ptr`).
    "--include",
    "alloc::sync::_::deref",
    "--include",
    "alloc::rc::_::deref",
    "--include",
    "alloc::sync::_::inner",
    "--include",
    "alloc::rc::_::inner",
    "--include",
    "alloc::sync::ArcInner",
    "--include",
    "alloc::rc::RcInner",
    "--include",
    "alloc::sync::Arc",
    "--include",
    "alloc::rc::Rc",
    # Rust nightly-2026-11-25 moved `Arc`/`Rc` under `alloc::rcs::{arc,rc}`.
    "--include",
    "alloc::rcs::arc::_::deref",
    "--include",
    "alloc::rcs::rc::_::deref",
    "--include",
    "alloc::rcs::arc::_::inner",
    "--include",
    "alloc::rcs::rc::_::inner",
    "--include",
    "alloc::rcs::arc::ArcInner",
    "--include",
    "alloc::rcs::rc::RcInner",
    "--include",
    "alloc::rcs::arc::Arc",
    "--include",
    "alloc::rcs::rc::Rc",
    "--include",
    "core::ptr::non_null::_::as_ref",
    "--include",
    "core::ptr::non_null::_::as_ptr",
    "--include",
    "core::ptr::mut_ptr::_::cast_const",
    # `MIFrame` is a foreign workspace struct whose fields stay
    # `kind: Opaque` unless the type itself is included; `code_cursor`
    # then reads as a named Struct field (`RangeInclusive` above).
    "--include",
    "majit_metainterp::pyjitpl::frame::MIFrame",
    # The blanket conversions `impl TryFrom<U> for T where U: Into<T>`
    # (`Ok(U::into(value))`), `impl Into<U> for T where U: From<T>`
    # (`U::from(self)`) and the reflexive `impl From<T> for T`. A generic
    # body specialized on a type whose `TryFrom` is the blanket one
    # (`Arg<T>::try_get` on the `From<u32>` oparg types) calls these
    # through its clause; with the bodies present the specialized copy
    # calls the resolved impl method (`classdesc.py ClassDesc.lookup`)
    # down to the type's own `From` body.
    "--include",
    "core::convert::_::try_from",
    "--include",
    "core::convert::_::into",
    "--include",
    "core::convert::_::from",
    # The integer conversions `impl TryFrom<u32> for u8` and the other
    # `core::convert::num` impls (`lower_ascii` in the sre engine).
    "--include",
    "core::convert::num::_::try_from",
    # `TryFromIntError` itself, so the `try_from` bodies' aggregate
    # names a struct with its field rather than an opaque ADT.
    "--include",
    "core::num::error::TryFromIntError",
    # Legacy integer module constants (`core::usize::MAX`); the `optional`
    # crate's `Noned::get_none` for usize returns `std::usize::MAX`. The
    # initializer reads the inherent `<int>::MAX`, which stays opaque and
    # folds by the global's declared type (`const_eval_core_num_associated_const`).
    "--include",
    "core::legacy_int_modules::_::MAX",
]
# `llmemory.GCREF` is `Ptr(GcOpaqueType)`. The gckind declaration
# `harvest_declared_gc_facts` reads is `impl GcType for GCREFOpaque`
# in majit-gc (`header.rs`). Interpreter LLBC otherwise carries that
# type as Opaque without the impl. Charon matcher `{impl Trait for _}`
# is the shape `--include` documents for
# `core::convert::{impl core::convert::Into<_> for _}`. `--start-from
# crate` stays so this extra start does not replace the crate walk.
CHARON_GCTYPE_IMPL_START = [
    "--start-from",
    "crate",
    "--start-from-if-exists",
    "{impl majit_gc::header::GcType for _}",
]
# Constants of the C-library bindings the extension modules read. Upstream
# these are `rffi_platform.DefinedConstantInteger` results (`rzlib.py`
# `MAX_WBITS`), plain integers the flow space folds; here the initializer
# stays `body: "Opaque"` unless the item is included. The constants are
# named one by one where their module also holds functions, whose bodies
# stay behind the library boundary. `xz_sys` and `xz_core` hold what the
# `lzma` ones are initialized from. The list also names
# `majit_gc::rawrefcount::REFCNT_IMMORTAL`, which `cpyext` compares against
# and whose initializer is otherwise absent from the artefact.
FOREIGN_CONSTANTS = [
    "rustpython_common::binascii::BASE64_ALPHABET",
    *(
        f"rustpython_common::compression::lzma::{name}"
        for name in (
            "CHECK_CRC32 CHECK_CRC64 CHECK_ID_MAX CHECK_NONE CHECK_SHA256 CHECK_UNKNOWN "
            "FILTER_ARM FILTER_ARMTHUMB FILTER_DELTA FILTER_IA64 FILTER_LZMA1 FILTER_LZMA2 "
            "FILTER_POWERPC FILTER_SPARC FILTER_X86 "
            "FORMAT_ALONE FORMAT_AUTO FORMAT_RAW FORMAT_XZ "
            "MF_BT2 MF_BT3 MF_BT4 MF_HC3 MF_HC4 MODE_FAST MODE_NORMAL "
            "PRESET_DEFAULT PRESET_EXTREME"
        ).split()
    ),
    "majit_gc::rawrefcount::REFCNT_IMMORTAL",
    "xz_sys::LZMA_PRESET_EXTREME",
    *(
        f"xz_core::types::LZMA_{name}"
        for name in (
            "CHECK_CRC32 CHECK_CRC64 CHECK_NONE CHECK_SHA256 "
            "MF_BT2 MF_BT3 MF_BT4 MF_HC3 MF_HC4 MODE_FAST MODE_NORMAL PRESET_EXTREME"
        ).split()
    ),
    *(
        f"rustpython_common::compression::zlib::{name}"
        for name in "DEF_BUF_SIZE DEF_MEM_LEVEL MAX_WBITS".split()
    ),
    *(
        f"zlib_rs::c_api::{name}"
        for name in (
            "Z_BEST_COMPRESSION Z_BEST_SPEED Z_BLOCK Z_DEFAULT_COMPRESSION Z_DEFAULT_STRATEGY "
            "Z_DEFLATED Z_FILTERED Z_FINISH Z_FIXED Z_FULL_FLUSH Z_HUFFMAN_ONLY Z_NO_COMPRESSION "
            "Z_NO_FLUSH Z_PARTIAL_FLUSH Z_RLE Z_SYNC_FLUSH Z_TREES"
        ).split()
    ),
    *(
        f"rustpython_common::hashlib::{name}"
        for name in (
            "HASH_STATE_STORAGE_ALIGN HASH_STATE_STORAGE_BYTES HASH_STATE_STORAGE_WORDS "
            "HMAC_STATE_STORAGE_ALIGN HMAC_STATE_STORAGE_BYTES HMAC_STATE_STORAGE_WORDS"
        ).split()
    ),
    "pyre_native::hash::STATE_STORAGE_ALIGN_SLACK_WORDS",
    # `cffi_opcode.py`.
    *(
        f"pyre_native::cffi::{name}"
        for name in (
            "NUM_PRIM OP_ARRAY OP_BITFIELD OP_CONSTANT OP_CONSTANT_INT OP_CPYTHON_BLTN_N "
            "OP_CPYTHON_BLTN_O OP_CPYTHON_BLTN_V OP_DLOPEN_CONST OP_DLOPEN_FUNC OP_ENUM "
            "OP_EXTERN_PYTHON OP_FUNCTION OP_FUNCTION_END OP_GLOBAL_VAR OP_GLOBAL_VAR_F "
            "OP_NOOP OP_OPEN_ARRAY OP_POINTER OP_PRIMITIVE OP_STRUCT_UNION OP_TYPENAME "
            "PRIM_VOID"
        ).split()
    ),
    # `rawrefcount.py`.
    *(
        f"majit_gc::rawrefcount::{name}"
        for name in "REFCNT_FROM_PYPY REFCNT_FROM_PYPY_LIGHT REFCNT_IMMORTAL".split()
    ),
    *(f"pymath::math::{name}" for name in "E INF NAN PI TAU".split()),
    *(
        f"rustpython_compiler_core::marshal::{name}"
        for name in "FLAG_REF FORMAT_VERSION MAX_MARSHAL_STACK_DEPTH".split()
    ),
    "rustpython_unicode::data::UNICODE_VERSION",
    "rustpython_unicode::data::UNICODE_VERSION_LEGACY",
    # Constants and the enums they are discriminants of, nothing else.
    "rustpython_host_env::ssl::constants::_",
]
CHARON_ARGS = [
    "--hide-marker-traits",
    *CHARON_BODY_SHAPE_ARGS,
    "--include",
    "libc::_",
    "--include",
    "majit_jitcode::rffi::_",
    # `majit_gc::threadlocal` holds the `rthread.py` `ThreadLocalField` offsets
    # (`TLFIELD_*_OFS`, `THREADLOCAL_WORDS`) that `threadlocalref_get` /
    # `get_saved_errno` read, module-level constants the flow space folds
    # upstream.
    "--include",
    "majit_gc::threadlocal::_",
    # `rustpython_compiler_core::bytecode` items a crate reaches otherwise
    # stay `opacity: Foreign` / `body: "Opaque"`, so the front end could
    # only hand-lower calls into them. `item::_` translates the reached
    # subitems with bodies, including the CO_FAST_* consts the interpreter
    # reads.
    "--include",
    "rustpython_compiler_core::bytecode::_",
    # `rustpython_sre_engine` is the regex engine `_sre` drives
    # (`rsre_core.py`, which the JIT traces). Its items stay
    # `opacity: Foreign` / `body: "Opaque"` unless included, so
    # `interp_sre` cannot lift `Request::new` / `StrDrive` / `State`.
    "--include",
    "rustpython_sre_engine::_",
    # `rustpython_sre_engine` keeps its marks as `optional::Optioned<usize>`;
    # its methods (`some`, `none`, `unpack`, `is_none`, `get_none`, ...) and
    # the `Noned` impls stay `opacity: Foreign` / `body: "Opaque"` unless
    # included, so `_match` cannot lift `Optioned::unpack`. `Optioned::none`
    # calls `Noned::get_none`.
    "--include",
    "optional::Optioned",
    "--include",
    "optional::_::unpack",
    "--include",
    "optional::_::some",
    "--include",
    "optional::_::none",
    "--include",
    "optional::_::is_none",
    "--include",
    "optional::_::get_none",
    "--include",
    "optional::_::is_some",
    "--include",
    "optional::Noned",
    # The `num_enum::TryFromPrimitive` derives on the sre constants call
    # `TryFromPrimitiveError::new`; it stays `opacity: Foreign` /
    # `body: "Opaque"` unless included, so `try_from_primitive` cannot lift.
    "--include",
    "num_enum::_::new",
    # `rustpython_wtf8::CodePoint` items a crate reaches otherwise stay
    # `opacity: Foreign` / `kind: Opaque` / `body: "Opaque"`, so the
    # translator cannot read `value: u32` or the inherent methods
    # (`to_u32`, `from_u32`, `to_char`). Include the type itself (private
    # field, like `core::cell::Cell`) and each reached inherent method.
    # `item::_` is subitems only; inherent-impl methods live under an
    # Impl segment Charon cannot match (`PatElem::Impl` vs `ImplElem::Ty`
    # is TODO), so `crate::_::method` matches `CodePoint::to_u32`
    # (`core::num::_::div_ceil`). Do not include `rustpython_wtf8::_`
    # (`Wtf8` / `Wtf8Buf` / `Wtf8CodePoints` stay identity-lowered).
    "--include",
    "rustpython_wtf8::CodePoint",
    "--include",
    "rustpython_wtf8::_::to_u32",
    "--include",
    "rustpython_wtf8::_::from_u32",
    "--include",
    "rustpython_wtf8::_::from_u32_unchecked",
    "--include",
    "rustpython_wtf8::_::from_char",
    "--include",
    "rustpython_wtf8::_::to_char",
    "--include",
    "rustpython_wtf8::_::to_char_lossy",
    "--include",
    "rustpython_wtf8::_::encode_wtf8",
    "--include",
    "rustpython_wtf8::_::len_wtf8",
    # `len_wtf8` / `encode_wtf8` call these `core_char` free functions.
    # They stay Foreign unless included. Do not include `Wtf8` /
    # `Wtf8Buf` / `Wtf8CodePoints`.
    "--include",
    "rustpython_wtf8::core_char::len_utf8",
    "--include",
    "rustpython_wtf8::core_char::encode_utf8_raw",
    # `rustpython_sre_engine::string::is_space` calls this free function.
    "--include",
    "rustpython_wtf8::is_py_ascii_whitespace",
    # Primitive `Bits` associated consts (`EMPTY`) that `Flags::{intersects,
    # is_empty}` compare against. The impl lives outside the extraction set,
    # so the NamedConst initializer stays Opaque unless included; the
    # generic global const-eval then has no body. Matcher shape is the same
    # as `core::num::_::div_ceil` (subitems of the module, then the leaf).
    "--include",
    "bitflags::traits::_::EMPTY",
    # `Flags::all` / `iter` read `Self::FLAGS`, a `&[Flag<Self>]` built by
    # `Flag::new(name, value)`. `Flag` and its inherent `new` / `name` /
    # `value` stay Opaque unless included, so the initializer cannot be
    # evaluated and `flag.value()` cannot lower.
    "--include",
    "bitflags::traits::Flag",
    "--include",
    "bitflags::traits::_::new",
    "--include",
    "bitflags::traits::_::name",
    "--include",
    "bitflags::traits::_::value",
    *CHARON_CORE_INCLUDE,
    *(arg for name in FOREIGN_CONSTANTS for arg in ("--include", name)),
    *CHARON_GCTYPE_IMPL_START,
]


def _cargo_feature_names(cargo_features: str | None = None) -> list[str]:
    if cargo_features is None:
        cargo_features = os.environ.get("CARGO_FEATURES", DEFAULT_CARGO_FEATURES)
    return [f.strip() for f in cargo_features.split(",") if f.strip()]


def _majit_rlib_cargo_args() -> list[str]:
    """Features pyre-interpreter enables on majit-rlib for this `CARGO_FEATURES`.

    `node.py new_funcnode` substitutes `rsandbox.get_sandbox_stub` only when
    `db.sandbox`. majit-rlib's `host_env` is not a default; the interpreter's
    default `host_env` enables `majit-rlib/host_env`. `dynasm` / `cpyext` are
    pyre-interpreter / pyre-jit features majit-rlib does not have, so
    `{features}` is not passed through. `layout_cargo_args` stays unset:
    wasm32 reuses these flags, matching the interpreter layout pass that
    already compiles `majit-rlib/host_env`.
    """
    names = set(_cargo_feature_names())
    if "sandbox" in names:
        return ["--features", "sandbox"]
    return ["--features", "host_env"]


def _pyre_module_cargo_args(cargo_features: str) -> list[str]:
    """Host extract: each feature prefixed with `pyre-interpreter/`, plus this
    crate's own `cpyext`.

    `run_cpyext_deallocs_now` is `cfg(feature = "cpyext")` on this crate, so
    `pyre-interpreter/cpyext` alone would leave those arms out of the artefact.
    """
    names = _cargo_feature_names(cargo_features)
    parts = [f"pyre-interpreter/{name}" for name in names]
    if "cpyext" in names:
        parts.append("cpyext")
    return ["--features", ",".join(parts)]


def _pyre_module_layout_cargo_args(cargo_features: str) -> list[str]:
    """wasm32 layout sidecars stay without cpyext (`dlopen` is native-only)."""
    names = [n for n in _cargo_feature_names(cargo_features) if n != "cpyext"]
    if not names:
        return []
    return ["--features", ",".join(f"pyre-interpreter/{name}" for name in names)]


def _interpreter_layout_cargo_args(cargo_features: str) -> list[str]:
    """wasm32 layout sidecars stay without cpyext (`dlopen` is native-only)."""
    names = [n for n in _cargo_feature_names(cargo_features) if n != "cpyext"]
    if not names:
        return []
    return ["--features", ",".join(names)]


# `pyre-native` is the stable native/backend boundary.  Charon follows local
# workspace dependencies by default, so merely moving an implementation into
# that crate does *not* keep it out of an extracting crate's ULLBC.  Keep the
# crate root opaque explicitly: callers retain declarations for residual calls
# and opaque pointer/value types, while compression/crypto/TLS bodies are never
# translated into the interpreter or JIT artefacts.  Reusable pure engines live
# in rustpython-common instead; the output audit below guards their foreign
# boundary as well.
PYRE_RUNTIME_CHARON_ARGS = [*CHARON_ARGS, "--opaque", "pyre_native"]


def interpreter_charon_args(crate_dir: Path) -> list[str]:
    """Do not walk `crate::module` as a crate root; translate a module item
    only if something outside it reaches it.

    Charon's own example: `--opaque crate::module --include crate::module::_`.
    rustc still compiles the files. `--start-from crate` keeps the crate
    walk: a non-empty `--start-from` list replaces that default. Modules
    that carry a JIT-hint macro are `--start-from-if-exists` so their
    marker consts stay in the artefact (`harvest_hints_from_llbcs`) even
    when the module is cfg'd out on a layout target (`mmap` /
    `_cffi_backend` on wasm). A hand list of residual modules is not
    kept. `posix` / `gc` / `time` need no special case: core calls reach
    them and `--include crate::module::_` then translates those items.
    """
    args = [
        *PYRE_RUNTIME_CHARON_ARGS,
        # `dictmultiobject.py W_DictObject.get_strategy` is a field read,
        # followed by `DictStrategy.getitem_str` dispatch. Charon needs the
        # foreign trait's vtable layout to normalize that dispatch to a
        # concrete slot read (`rclass.py ClassRepr.getclsfield`), and the
        # getter body to keep both words of its fat return in this graph
        # (`front::dyn_fat::splice_fat_dyn_returns`). An opaque declaration
        # leaves the obsolete name-based VtableMethodPtr in the jitcode.
        "--include",
        "pyre_object::dictmultiobject::DictStrategy",
        "--include",
        "pyre_object::dictmultiobject::w_dict_get_strategy",
        "--opaque",
        "crate::module",
        "--include",
        "crate::module::_",
        # `Constants` and `CodeUnits` are included so the `CodeObject`
        # field types (`constants`, `instructions`) are declared structs
        # with Charon layouts, not Opaque. `ConstantData` is the item
        # type of `Constants`' `Box<[C]>`: `getarraysubstruct` needs
        # Charon's sizeof for that raw items region. `bytecode::_` in
        # CHARON_ARGS translates reached bodies including CO_FAST_*;
        # these named types still need a layout even when unreached.
        "--include",
        "rustpython_compiler_core::bytecode::Constants",
        "--include",
        "rustpython_compiler_core::bytecode::CodeUnits",
        "--include",
        "rustpython_compiler_core::bytecode::ConstantData",
        "--start-from",
        "crate",
    ]
    for name in child_dirs_whose_rs_mention(crate_dir / "src" / "module", "majit_macros::"):
        args += ["--start-from-if-exists", f"crate::module::{name}"]
    return args


SPECS: dict[str, CrateSpec] = {
    # `corpus` lives outside the crate graph the metadata walk sees, so its
    # fingerprint inputs are explicit pathspecs.
    "corpus": CrateSpec(
        name="corpus",
        crate_dir=ROOT / "majit" / "charon-corpus",
        output_name="corpus.ullbc",
        fingerprint_pathspecs=[
            "majit/charon-corpus/Cargo.toml",
            "majit/charon-corpus/src/",
        ],
        charon_args=[*CHARON_BODY_SHAPE_ARGS, *CHARON_GCTYPE_IMPL_START],
        # A reader fixture, not a build input: nothing consumes its layouts
        # for a cross target.
        layout_targets=(),
    ),
    # `majit-rlib` gets its own artefact rather than riding along in
    # `pyre-object`'s. Charon roots a translation at the crate being extracted
    # and reaches a dependency's items only through a reference, which prunes
    # exactly what the JIT needs from `rbigint`: its hint markers
    # (`_elidable_function_*` and friends) are consts nothing calls, so the
    # reachability walk never reaches them and every `@jit.elidable` on rbigint
    # silently disappears. Extracted as its own crate, it is translated whole.
    # (`--start-from majit_rlib::_` on `pyre-object` does not substitute: it
    # changes opacity, not what cross-crate metadata offers up.)
    "majit-rlib": CrateSpec(
        name="majit-rlib",
        crate_dir=ROOT / "majit" / "majit-rlib",
        output_name="majit-rlib.ullbc",
        charon_args=CHARON_ARGS,
        cargo_args=_majit_rlib_cargo_args(),
    ),
    "pyre-object": CrateSpec(
        name="pyre-object",
        crate_dir=ROOT / "pyre" / "pyre-object",
        output_name="pyre-object.ullbc",
        charon_args=CHARON_ARGS,
    ),
    "pyre-module": CrateSpec(
        name="pyre-module",
        crate_dir=ROOT / "pyre" / "pyre-module",
        output_name="pyre-module.ullbc",
        # Charon follows workspace deps, so without these the module
        # artefact would re-translate interpreter/object bodies the
        # prepass already loads from their own ullbcs.
        charon_args=[
            *PYRE_RUNTIME_CHARON_ARGS,
            "--opaque",
            "pyre_interpreter",
            "--opaque",
            "pyre_object",
        ],
        cargo_args=_pyre_module_cargo_args,
        # wasm32 layouts keep today's non-cpyext flags.
        layout_cargo_args=_pyre_module_layout_cargo_args,
    ),
    "pyre-interpreter": CrateSpec(
        name="pyre-interpreter",
        crate_dir=ROOT / "pyre" / "pyre-interpreter",
        output_name="pyre-interpreter.ullbc",
        charon_args=interpreter_charon_args(ROOT / "pyre" / "pyre-interpreter"),
        cargo_args=["--features", "{features}"],
        layout_cargo_args=_interpreter_layout_cargo_args,
    ),
    "pyre-jit": CrateSpec(
        name="pyre-jit",
        crate_dir=ROOT / "pyre" / "pyre-jit",
        output_name="pyre-jit.ullbc",
        charon_args=PYRE_RUNTIME_CHARON_ARGS,
        # `--no-default-features` drops `prepass`: `pyre-jit-trace`'s build
        # script then writes its placeholders without build-depending on a
        # host copy of `pyre-interpreter` + `majit-translate`, the one unit
        # set this pass compiled that no artefact ever read. The
        # `pyre-module` default goes with it: it links `pyre-module` into
        # that build script and so brings the host copy of the interpreter
        # back.
        cargo_args=["--no-default-features", "--features", "{features}"],
        # The prepass lowers pyre-jit bodies for the target
        # (`GraphBodyProvider::declare_crate` from
        # `register_configured_jitdrivers`), and those bodies read
        # pyre-jit's own type layouts (the enum host tag of
        # `pyre_jit::eval::LoopResult`). A layout sidecar is required so
        # those lookups do not take the extraction-host numbers.
        # Host `{features}` is `dynasm,cpyext`; that backend does not compile
        # for wasm32 (`CrateSpec.layout_cargo_args`).
        layout_cargo_args=["--no-default-features"],
    ),
}

DEFAULT_CRATES = [
    "majit-rlib",
    "pyre-object",
    "pyre-interpreter",
    "pyre-module",
    "pyre-jit",
]

# Targets, besides the extraction host, that get a layout sidecar. The
# wasm32 build reads the same `target/llbc` set as the native build, and its
# pointers are 4 bytes wide: without its own field offsets every descr field
# past the first pointer names the wrong bytes.
LAYOUT_TARGETS = ("wasm32-unknown-unknown",)

# The wasm32 compiler pass needs the same `getrandom` backend selection the
# wasm build itself uses (`check.py`'s `WASM_RUSTFLAGS`) — the default
# backend refuses to build for `wasm32-unknown-unknown`.
LAYOUT_TARGET_RUSTFLAGS = '--cfg getrandom_backend="custom"'

# Bump only when pyre's extraction behaviour changes in a way not already
# represented by the effective cargo/Charon/layout flags hashed by the engine.
# The explicit ABI keeps comments, diagnostics, tests, the forwarding shim and
# the Charon installer from invalidating every multi-minute artefact.
# Layout sidecars retain SerDedup definitions from the serialized prelude and
# record the integer literals whose value differs on the target.
EXTRACTION_ABI = "5"

# Workspace resolution is a compiler input. Extraction-tool implementation
# files are deliberately absent; FINGERPRINT_SCHEMA and EXTRACTION_ABI carry
# their output-affecting semantics without coupling cache keys to every edit.
BASE_PATHSPECS = [
    "Cargo.lock",
    "Cargo.toml",
]


def main() -> None:
    specs = SPECS
    crates = DEFAULT_CRATES
    layout_targets = LAYOUT_TARGETS
    out_dir = ROOT / "target" / "llbc"
    run_cli(
        specs,
        crates,
        root=ROOT,
        out_dir=out_dir,
        extraction_abi=EXTRACTION_ABI,
        base_pathspecs=BASE_PATHSPECS,
        metadata_feature_crates=("pyre-interpreter", "pyre-jit"),
        layout_targets=layout_targets,
        layout_target_rustflags=LAYOUT_TARGET_RUSTFLAGS,
    )

    # A crate move without this output check regressed once already: Charon
    # follows workspace dependencies, so `pyre-native` appeared to be outside
    # the interpreter while 83 of its items still had Transparent bodies in
    # `pyre-interpreter.ullbc`.  Scan one item record at a time (the JSON is a
    # single ~GB line, so line iteration or json.load is not viable) and refuse
    # any runtime artefact that translated a native item body.
    modes_without_an_artefact = {
        "--fingerprint",
        "--translator-fingerprint",
        "--list-inputs",
        "--self-test",
        "--prune-store",
        "--compact-store",
        "--prune-charon-targets",
    }
    if not modes_without_an_artefact.intersection(sys.argv[1:]):
        requested = [arg for arg in sys.argv[1:] if not arg.startswith("-")]
        # `crates` is the set `run_cli` was just asked to extract. Falling
        # back to `DEFAULT_CRATES` here would demand `pyre-module.ullbc` from
        # a core run that deliberately did not produce it.
        check_crates = requested or crates
        dest_dir = llbc_dest_path(out_dir, ROOT)
        for crate in check_crates:
            if crate not in {"pyre-module", "pyre-interpreter", "pyre-jit"}:
                continue
            artefact = dest_dir / SPECS[crate].output_name
            _assert_runtime_library_items_opaque(artefact)


def _assert_runtime_library_items_opaque(path: Path) -> None:
    """Refuse translated native or rustpython-common engine bodies.

    The initializer of a constant `FOREIGN_CONSTANTS` spells out in full is
    the one body allowed; a glob entry allows nothing here.
    """
    delimiter = b'{"def_id":'
    native_prefix = b',"item_meta":{"name":[{"Ident":["pyre_native",0]'
    common_prefix = b',"item_meta":{"name":[{"Ident":["rustpython_common",0]'
    # `inet` reaches an artefact only on a target with no host socket layer,
    # since `_socket` imports it exactly there; on the hosts this script
    # extracts from, that entry matches nothing and guards the extraction
    # targets rather than the current ones.
    common_engine_prefixes = (
        common_prefix + b'},{"Ident":["binascii",0]',
        common_prefix + b'},{"Ident":["compression",0]',
        common_prefix + b'},{"Ident":["hashlib",0]',
        common_prefix + b'},{"Ident":["inet",0]',
        common_prefix + b'},{"Ident":["json",0]',
        common_prefix + b'},{"Ident":["encodings",0]},{"Ident":["cjk",0]',
    )
    included_constants = tuple(
        b',"item_meta":{"name":['
        + b",".join(b'{"Ident":["%s",0]}' % part.encode("ascii") for part in name.split("::"))
        + b"]"
        for name in FOREIGN_CONSTANTS
        if "_" not in name.split("::")
    )
    opacity_key = b'"opacity":"'
    buffer = bytearray()

    def check_record(record: bytes | bytearray) -> None:
        comma = record.find(b",")
        if comma < 0:
            return
        item = record[comma:]
        # A workspace-local body is only ever legitimate as `Opaque`; a crate
        # Charon never enters is `Foreign` instead, and either answer keeps the
        # engine out of the artefact.
        if item.startswith(native_prefix):
            boundary, allowed = "pyre_native", {"Opaque"}
        elif any(item.startswith(prefix) for prefix in common_engine_prefixes):
            boundary, allowed = "rustpython_common engine", {"Opaque", "Foreign"}
        else:
            return
        if item.startswith(included_constants):
            return
        start = record.find(opacity_key)
        if start < 0:
            raise SystemExit(f"extract-llbc.py: {path} {boundary} item has no opacity")
        start += len(opacity_key)
        end = record.find(b'"', start)
        opacity = bytes(record[start:end]).decode("ascii", errors="replace")
        if opacity not in allowed:
            raise SystemExit(
                f"extract-llbc.py: {path} contains a {opacity} {boundary} item; "
                "library bodies must stay outside runtime ULLBC"
            )

    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            buffer.extend(chunk)
            records = buffer.split(delimiter)
            for record in records[:-1]:
                check_record(record)
            buffer = bytearray(records[-1])
    check_record(buffer)


if __name__ == "__main__":
    main()
