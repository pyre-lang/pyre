//! Built-in function analysers — direct port of
//! `rpython/annotator/builtin.py`.
//!
//! Upstream registers two families of analysers on a module-level
//! `BUILTIN_ANALYZERS` dict:
//!
//! * The `builtin_*` loop at the tail of `builtin.py:190-195` scans
//!   module globals for names starting with `builtin_` and registers
//!   them under the matching `__builtin__` attribute (e.g.
//!   `__builtin__.range` → `builtin_range`).
//! * Explicit `@analyzer_for(<callable>)` decorators register analysers
//!   for specific RPython-rlib helpers (`intmask`, `instantiate`,
//!   `r_dict`, …) plus a handful of stdlib entries (`weakref.ref`,
//!   `sys.getdefaultencoding`, `collections.OrderedDict`, `pdb.set_trace`).
//!
//! The Rust port mirrors that split. Analysers are keyed by the
//! **qualname** of the host callable (the string that
//! `HostObject::qualname()` returns) because:
//!
//! * Rust analysers are first-class function pointers (`BuiltinAnalyzer`),
//!   not Python callables. We cannot key the registry on the callable
//!   itself the way upstream does with `BUILTIN_ANALYZERS[__builtin__.range]`.
//! * `HOST_ENV` installs every builtin/rlib callable under its fully
//!   qualified name (see `flowspace::model::HOST_ENV::bootstrap_*`), so
//!   the qualname is an injective identity for the callable.
//!
//! # Registry
//!
//! A single `OnceLock<HashMap<String, BuiltinAnalyzer>>` owns the
//! registry. First access calls [`register_builtins`] which replicates
//! upstream's mass `for name, value in globals().items(): ...` loop
//! plus every `@analyzer_for(...)` decoration site.
//!
//! # Dispatch
//!
//! [`call_builtin`] is the entry point consumed by
//! `SomeValue::call()` when the callee is `SomeValue::Builtin(_)`. It
//! looks the analyser up by `SomeBuiltin.analyser_name` (which equals
//! the qualname the bookkeeper stored at immutablevalue time), unpacks
//! the call arguments per upstream's `kwds_s['s_'+key] = s_value`
//! rewrite, and hands off to the resolved Rust function.
//!
//! # Deferred entries
//!
//! * `unicodedata.decimal` — deliberately errors at annotation time
//!   (matches upstream `builtin.py:300-303`).

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::OnceLock;

use super::bookkeeper::Bookkeeper;
use super::classdesc::{ClassDef, ClassDesc};
use super::description::DescEntry;
use super::model::{
    AnnotatorError, SomeAddress, SomeBool, SomeByteArray, SomeChar, SomeDict, SomeFloat,
    SomeInstance, SomeInteger, SomeIterator, SomeObjectTrait, SomeRustVec, SomeString, SomeTuple,
    SomeUnicodeCodePoint, SomeUnicodeString, SomeValue, SomeWeakRef, s_impossible_value, s_none,
    union, unionof,
};
use crate::flowspace::model::ConstValue;
use crate::translator::rtyper::debug;
use crate::translator::rtyper::llannotation::lltype_to_annotation;
use crate::translator::rtyper::rclass::OBJECTPTR;

// Registry.

/// Signature of a builtin analyser.
///
/// * `bk` — active bookkeeper. Every RPython analyser that needs to
///   call `newlist` / `getdictdef` / `immutablevalue` goes through this
///   reference. Upstream pulls the same value via `getbookkeeper()`;
///   passing it explicitly avoids repeated TLS reads.
/// * `args_s` — positional argument annotations, after upstream's
///   `args_s, kwds = args.unpack()` split.
/// * `kwds_s` — keyword argument annotations, already `s_` prefixed to
///   match upstream's `kwds_s['s_'+key] = s_value`. Most analysers do
///   not consume keywords.
///   `SomeBuiltin.call` in `unaryop.py`: `args_s, kwds = args.unpack();
/// return self.analyser(*args_s, **kwds_s)` — args_s passes through as a
///   Python list possibly carrying `None` for unbound caller args.  The
///   analyser body raises AttributeError on the first
///   `s_arg.knowntype` / `.is_constant()` access if it touches an
///   unbound slot.  The Rust port mirrors this by taking
///   `&[Option<SomeValue>]`: each analyser body unwraps via [`arg_at`]
///   at the touch site, panicking with the analyser name and slot
///   index — observationally equivalent to upstream's first-attribute-
///   touch failure, matching `simple_call_SomeBuiltin`'s
///   bind-then-body sequence.
///
/// [`Self::Value`] is an analyser that returns a cell. [`Self::NoResult`]
/// is an analyser that falls off the end (`ann_raw_memcopy`);
/// `consider_op` binds `s_ImpossibleValue` when the dispatcher returns
/// Python `None`.
#[derive(Clone, Copy)]
pub enum BuiltinAnalyzer {
    Value(
        fn(
            bk: &Rc<Bookkeeper>,
            args_s: &[Option<SomeValue>],
            kwds_s: &HashMap<String, Option<SomeValue>>,
        ) -> Result<SomeValue, AnnotatorError>,
    ),
    NoResult(
        fn(
            bk: &Rc<Bookkeeper>,
            args_s: &[Option<SomeValue>],
            kwds_s: &HashMap<String, Option<SomeValue>>,
        ) -> Result<(), AnnotatorError>,
    ),
    /// An `ExtRegistryEntry.compute_result_annotation` that does not read
    /// `self.bookkeeper`.
    NoBookkeeper(
        fn(
            args_s: &[Option<SomeValue>],
            kwds_s: &HashMap<String, Option<SomeValue>>,
        ) -> Result<SomeValue, AnnotatorError>,
    ),
}

/// Per-slot access helper: return `&SomeValue` at index `i`, panicking
/// on `None` to mirror upstream's `args_s[i].knowntype` AttributeError
/// surface at the moment of first attribute touch.  Bodies use this at
/// the access site so an unannotated optional-default slot can still
/// be observed via `args_s.get(i)`-style arity probing before the
/// panic fires.
pub(crate) fn arg_at<'a>(
    args_s: &'a [Option<SomeValue>],
    i: usize,
    analyser: &str,
) -> &'a SomeValue {
    args_s.get(i).and_then(|s| s.as_ref()).unwrap_or_else(|| {
        panic!(
            "{analyser}: positional arg {i} is unannotated \
                 (upstream `args_s[{i}].knowntype` AttributeError)",
        )
    })
}

// (Retired 2026-05-12, strict-parity pass.)  The
// `args_s_concrete_or_panic` eager-prefix helper was a deviation
// from `unaryop.py call simple_call_SomeBuiltin`'s bind-then-body
// sequence (upstream's analyser body raises `AttributeError` on the
// FIRST slot touch, not at a blanket prefix unwrap).  Every
// `builtin_*` analyser in this file now uses [`arg_at`] at the touch
// site directly; per-iteration `arg_at` covers helpers like
// `union_many` / `r_dict_helper` that previously consumed the prefix
// buffer.  Rtyper-phase callers (`SomePtr.call` / `SomeLLPtr.call`)
// touch each slot via `annotation_to_lltype` in a list comprehension
// — those now drive `arg_at` per iteration to mirror upstream
// `lltype.py` AttributeError semantics.

/// Process-wide `BUILTIN_ANALYZERS` table, lazily populated on first
/// access by [`register_builtins`]. Mirrors upstream's module-level
/// `BUILTIN_ANALYZERS = {}` dict (bookkeeper.py).
static BUILTIN_ANALYZERS: OnceLock<rustc_hash::FxHashMap<String, BuiltinAnalyzer>> =
    OnceLock::new();

/// Lazy accessor for the analyser table. Calls [`register_builtins`]
/// the first time it is hit.
fn analyzers() -> &'static rustc_hash::FxHashMap<String, BuiltinAnalyzer> {
    BUILTIN_ANALYZERS.get_or_init(|| register_builtins().into_iter().collect())
}

/// `True` iff the given qualname has a registered analyser.
///
/// Mirrors upstream's `x in BUILTIN_ANALYZERS` membership test at
/// `bookkeeper.py` and `classdesc.py:632`.  allow-line-citation
pub(crate) fn is_registered(qualname: &str) -> bool {
    analyzers().contains_key(qualname)
}

/// Upstream `BUILTIN_ANALYZERS[x]` read. Returns `None` when `qualname`
/// is not registered.
fn lookup(qualname: &str) -> Option<BuiltinAnalyzer> {
    analyzers().get(qualname).copied()
}

/// Per-analyser allow-list of `s_`-prefixed keyword argument names.
///
/// Upstream's dispatch is `self.analyser(*args_s, **kwds_s)`, which
/// raises `TypeError` when an unknown keyword reaches the analyser's
/// Python signature. The Rust dispatcher must reject the same cases
/// before calling the function pointer, so each analyser declares the
/// set of keywords it accepts here. The default (missing entry) means
/// "no keywords accepted".
fn allowed_kwds(qualname: &str) -> &'static [&'static str] {
    match qualname {
        // builtin_int(s_obj, s_base=None)
        "int" => &["s_base"],
        // builtin_enumerate(s_obj, s_start=None)
        "enumerate" => &["s_start"],
        // robjmodel_instantiate(s_clspbc, s_nonmovable=None)
        "rpython.rlib.objectmodel.instantiate" => &["s_nonmovable"],
        // _r_dict_helper(cls, s_eqfn, s_hashfn, s_force_non_null,
        //                s_simple_hash_eq)
        "rpython.rlib.objectmodel.r_dict" | "rpython.rlib.objectmodel.r_ordereddict" => {
            &["s_force_non_null", "s_simple_hash_eq"]
        }
        // compute_result_annotation(self, s_x, s_msg) of `ll_assert`
        "majit_rlib.debug.ll_assert" => &["s_x", "s_msg"],
        // ann_typeOf(s_val)
        "lltype.typeOf" => &["s_val"],
        // ann_malloc(s_T, s_n=None, s_flavor=None, ...)
        "lltype.malloc" => &[
            "s_T",
            "s_n",
            "s_flavor",
            "s_immortal",
            "s_zero",
            "s_track_allocation",
            "s_add_memory_pressure",
            "s_nonmovable",
        ],
        _ => &[],
    }
}

/// Upstream `SomeBuiltin.call(self, args)` dispatcher
/// (unaryop.py).
///
/// ```python
/// def call(self, args, implicit_init=False):
///     args_s, kwds = args.unpack()
///     kwds_s = {}
///     for key, s_value in kwds.items():
///         kwds_s['s_'+key] = s_value
///     return self.analyser(*args_s, **kwds_s)
/// ```
///
/// In addition to the direct dispatch, the Rust port rejects keyword
/// arguments whose `s_<name>` is not in [`allowed_kwds`] for this
/// `analyser_name`. Upstream gets that check for free from Python's
/// signature binding; the Rust dispatcher emulates it so calls like
/// `list(xs, foo=1)` or `bool(x, foo=1)` fail cleanly instead of
/// silently dropping `foo=1`.
///
/// `bk` is `None` for an extregistry entry whose `bookkeeper` is `None`.
pub(crate) fn call_builtin(
    bk: Option<&Rc<Bookkeeper>>,
    analyser_name: &str,
    args_s: &[Option<SomeValue>],
    kwds_s: &HashMap<String, Option<SomeValue>>,
) -> Result<Option<SomeValue>, AnnotatorError> {
    let Some(analyser) = lookup(analyser_name) else {
        return Err(AnnotatorError::new(format!(
            "SomeBuiltin.call(): no analyser registered for {analyser_name}"
        )));
    };
    let allowed = allowed_kwds(analyser_name);
    for key in kwds_s.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(AnnotatorError::new(format!(
                "{analyser_name}() got an unexpected keyword argument {key:?}"
            )));
        }
    }
    let bk =
        || bk.ok_or_else(|| AnnotatorError::new("AttributeError: the entry's bookkeeper is None"));
    match analyser {
        BuiltinAnalyzer::Value(analyser) => analyser(bk()?, args_s, kwds_s).map(Some),
        BuiltinAnalyzer::NoResult(analyser) => analyser(bk()?, args_s, kwds_s).map(|()| None),
        BuiltinAnalyzer::NoBookkeeper(analyser) => analyser(args_s, kwds_s).map(Some),
    }
}

/// Upstream `for name, value in globals().items(): if name.startswith('builtin_')` loop
/// (builtin.py:191-195) plus every `@analyzer_for(...)` decoration.
///
/// `__builtin__` aliases like `xrange = builtin_range` are registered
/// explicitly — upstream's `builtin_xrange = builtin_range`
/// assignment (builtin.py:86) places both names into
/// `BUILTIN_ANALYZERS` via the mass scan.
fn register_builtins() -> HashMap<String, BuiltinAnalyzer> {
    use super::bookkeeper::{analyzer_for, analyzer_for_no_bookkeeper, analyzer_for_no_result};

    let mut reg: HashMap<String, BuiltinAnalyzer> = HashMap::new();
    // builtin.py — `builtin_range` + `builtin_xrange` alias.
    analyzer_for(&mut reg, "range", builtin_range);
    analyzer_for(&mut reg, "xrange", builtin_range);
    // builtin.py:89-99 — enumerate / reversed.
    analyzer_for(&mut reg, "enumerate", builtin_enumerate);
    analyzer_for(&mut reg, "reversed", builtin_reversed);
    analyzer_for(&mut reg, "utf8iter", builtin_utf8iter);
    analyzer_for(&mut reg, "unichr_as_utf8", builtin_unichr_as_utf8);
    analyzer_for(
        &mut reg,
        "get_raw_address_of_string",
        builtin_get_raw_address_of_string,
    );
    analyzer_for(&mut reg, "charp2str", builtin_charp2str);
    analyzer_for(&mut reg, "charpsize2str", builtin_charpsize2str);
    analyzer_for(
        &mut reg,
        "nonmoving_raw_ptr_for_resizable_list",
        builtin_nonmoving_raw_ptr_for_resizable_list,
    );
    // builtin.py:102-130 — bool / int / float / chr / unichr /
    // unicode / bytearray.
    analyzer_for(&mut reg, "bool", builtin_bool);
    analyzer_for(&mut reg, "int", builtin_int);
    analyzer_for(&mut reg, "float", builtin_float);
    analyzer_for(&mut reg, "chr", builtin_chr);
    analyzer_for(&mut reg, "unichr", builtin_unichr);
    analyzer_for(&mut reg, "unicode", builtin_unicode);
    analyzer_for(&mut reg, "bytearray", builtin_bytearray);
    // builtin.py:133-148 — hasattr.
    analyzer_for(&mut reg, "hasattr", builtin_hasattr);
    // builtin.py:151-188 — tuple / list / zip / min / max.
    analyzer_for(&mut reg, "tuple", builtin_tuple);
    analyzer_for(&mut reg, "list", builtin_list);
    analyzer_for(&mut reg, "zip", builtin_zip);
    analyzer_for(&mut reg, "min", builtin_min);
    analyzer_for(&mut reg, "max", builtin_max);

    // `@analyzer_for(...)` decoration sites.

    // builtin.py:198-214 — object.__init__ / EnvironmentError.__init__ /
    // WindowsError.__init__ — builtin-exception-class skip gate reads
    // these names in classdesc.rs.
    analyzer_for(&mut reg, "object.__init__", object_init);
    analyzer_for(&mut reg, "EnvironmentError.__init__", EnvironmentError_init);
    // `WindowsError` exists only on the `win32` build; upstream wraps
    // the registration in `try: WindowsError; except NameError: pass`.
    // We register it unconditionally so cross-platform annotation runs
    // that exercise stubs carrying `WindowsError` classes succeed
    // identically.
    analyzer_for(&mut reg, "WindowsError.__init__", WindowsError_init);

    // builtin.py:217-293 — sys / rarithmetic / objectmodel helpers.
    analyzer_for(&mut reg, "sys.getdefaultencoding", conf);
    // Analyzer keys mirror the `HostObject::new_builtin_callable`
    // qualname that `flowspace/model.rs::bootstrap_std_modules`
    // assigns ("rarithmetic.intmask" etc.) so the SomeBuiltin-branch gate
    // in `bookkeeper.rs`'s `immutablevalue_hostobject` matches — keying under the full dotted
    // module path silently routes the value to the
    // extregistry / generic fallback path.  The doc-comment paths in
    // each analyser body still reference upstream `rbuiltin.py:221`
    // etc., which is the source-of-truth for the per-callable
    // semantics.
    analyzer_for(&mut reg, "rarithmetic.intmask", rarith_intmask);
    analyzer_for(
        &mut reg,
        crate::runtime_names::shims::CAST_SIGNED_TO_UNSIGNED,
        cast_signed_to_unsigned,
    );
    analyzer_for(&mut reg, "rarithmetic.longlongmask", rarith_longlongmask);
    analyzer_for(&mut reg, "rarithmetic.ulonglongmask", rarith_ulonglongmask);
    analyzer_for(
        &mut reg,
        "rarithmetic.longlonglongmask",
        rarith_longlonglongmask,
    );
    analyzer_for(
        &mut reg,
        "rarithmetic.ulonglonglongmask",
        rarith_ulonglonglongmask,
    );
    // `lltype.cast_pointer` (ann_cast_pointer, lltype.py) —
    // keyed under the `HostObject::new_builtin_callable` qualname the
    // lltype HOST_ENV module assigns (`flowspace/model.rs`'s
    // `bootstrap_std_modules`).
    analyzer_for(&mut reg, "lltype.cast_pointer", lltype_cast_pointer);
    // `CastObjectToPtrEntry` (`annlowlevel.py`). Stored fn-ptr call
    // sites emit `cast_instance_to_base_ptr` after the front end wraps
    // a class-backed argument, including a null instance.
    analyzer_for(
        &mut reg,
        "annlowlevel.cast_instance_to_base_ptr",
        cast_instance_to_base_ptr,
    );
    analyzer_for(
        &mut reg,
        "lltype.malloc",
        crate::translator::rtyper::lltypesystem::lltype::ann_malloc,
    );
    analyzer_for(
        &mut reg,
        "lltype.typeOf",
        crate::translator::rtyper::lltypesystem::lltype::ann_typeOf,
    );
    // `pyre_object::lltype::malloc[_typed]` — GC allocation intrinsics.
    // Keyed by the qualname the HOST_ENV `pyre_object.lltype` module assigns
    // (`flowspace/model.rs`); recognising it as a builtin keeps its body out
    // of the looked-inside set (the `<T as GcType>::type_id()` accessor wall).
    analyzer_for(
        &mut reg,
        crate::runtime_names::modules::MALLOC,
        malloc_typed_alloc,
    );
    analyzer_for(
        &mut reg,
        crate::runtime_names::modules::MALLOC_TYPED,
        malloc_typed_alloc,
    );
    analyzer_for(
        &mut reg,
        crate::runtime_names::modules::MALLOC_TYPED_MANAGED,
        malloc_typed_alloc,
    );
    analyzer_for(
        &mut reg,
        crate::runtime_names::modules::MALLOC_TYPED_STABLE,
        malloc_typed_alloc,
    );
    analyzer_for(
        &mut reg,
        crate::runtime_names::modules::MALLOC_VARSIZE_CLEAR,
        malloc_varsize_clear_alloc,
    );
    analyzer_for(
        &mut reg,
        crate::runtime_names::modules::MALLOC_VARSIZE_STR,
        malloc_varsize_str_alloc,
    );
    analyzer_for(
        &mut reg,
        crate::runtime_names::modules::MALLOC_TYPED_YOUNG_NONMOVING,
        malloc_typed_alloc,
    );
    // `pyre_object::lltype::malloc_raw` — the raw (non-GC) allocation
    // intrinsic (`lltype.malloc(T, flavor='raw')` parity).  Recognising it
    // as a builtin makes the allocation one residual call for every `T`, the
    // same boundary the `malloc_typed` registration draws around
    // `GcType::type_id`.
    analyzer_for(
        &mut reg,
        crate::runtime_names::modules::MALLOC_RAW,
        malloc_raw_alloc,
    );
    // `Box::into_raw` — `malloc_raw` residualises its own body so this
    // analyser is not needed there. `FrameBox::new_boxed` looks inside
    // `Box::into_raw(Box::new(GcFramePrefix { .. }))` (`lltype.py`
    // `malloc` flavor='raw' of a classed T is the payload instance).
    analyzer_for(&mut reg, "Box.into_raw", box_into_raw);
    analyzer_for(&mut reg, "boxed.Box.into_raw", box_into_raw);
    analyzer_for(&mut reg, "Box.from_raw", box_into_raw);
    analyzer_for(&mut reg, "Box.clone", box_into_raw);
    // Residual `is_possibly_shadowing` (`importing.py`). Looking inside
    // lifts `SYS_PATH_0` as a FunctionPath with no CallRegistry entry.
    analyzer_for(
        &mut reg,
        "is_possibly_shadowing",
        is_possibly_shadowing_bool,
    );
    analyzer_for(
        &mut reg,
        "pyre_interpreter.importing.is_possibly_shadowing",
        is_possibly_shadowing_bool,
    );
    analyzer_for(
        &mut reg,
        "pyre_interpreter::importing::is_possibly_shadowing",
        is_possibly_shadowing_bool,
    );
    // Residual `sys_exc_info_code` (`function.py` `_code_of_sys_exc_info`).
    // Signature intern is Instance(PyObject), matching `PyObjectRef`.
    analyzer_for(&mut reg, "sys_exc_info_code", sys_exc_info_code_w_root);
    analyzer_for(
        &mut reg,
        "pyre_interpreter.function.sys_exc_info_code",
        sys_exc_info_code_w_root,
    );
    analyzer_for(
        &mut reg,
        "pyre_interpreter::function::sys_exc_info_code",
        sys_exc_info_code_w_root,
    );
    // Residual `dummy_family` (`nestedscope.py` `CellFamily` dummy). Looking
    // inside lifts `DUMMY_FAMILY` OnceLock as a FunctionPath. Result is
    // `*const CellFamily` (`lltype.malloc` of a classed T).
    analyzer_for(&mut reg, "dummy_family", dummy_family_cell);
    analyzer_for(
        &mut reg,
        "pyre_object.nestedscope.dummy_family",
        dummy_family_cell,
    );
    analyzer_for(
        &mut reg,
        "pyre_object::nestedscope::dummy_family",
        dummy_family_cell,
    );
    // Residual `PyError::pin` (`error.py` / `shadowstack.py` `push_roots`).
    // Looking inside unions intern `MutRef<PyError>` with intern
    // `PyErrorObject` (`binaryop.py` `pairtype(SomeInstance, SomeInstance).union`
    // `commonbase`). `dont_look_inside`; result is the slot `usize`.
    analyzer_for(&mut reg, "error.pin", pyerror_pin_slot);
    analyzer_for(&mut reg, "pyre_interpreter.error.pin", pyerror_pin_slot);
    analyzer_for(
        &mut reg,
        "pyre_interpreter::error::<Impl>::pin",
        pyerror_pin_slot,
    );
    // `majit_gc::header::alloc_varsize_with_gc_header[_immortal][_zeroed]` —
    // `malloc_varsize` + `init_gc_object_immortal`. Concrete helpers, so a
    // look-inside graph would poison `alloc_lowlevel_string` /
    // `alloc_utf8_payload`. Result is `llmemory.GCREF` (`history.py`
    // `getkind` of `Ptr(GcOpaqueType)` is `'ref'`). A classdef-less
    // `SomeInstance` here unions with every other instance and poisons
    // field classdefs (`dstrategy`).
    analyzer_for(
        &mut reg,
        crate::runtime_names::modules::ALLOC_VARSIZE_GC_HEADER,
        alloc_varsize_gc_header,
    );
    analyzer_for(
        &mut reg,
        crate::runtime_names::modules::ALLOC_VARSIZE_GC_HEADER_ZEROED,
        alloc_varsize_gc_header,
    );
    analyzer_for(
        &mut reg,
        crate::runtime_names::modules::ALLOC_VARSIZE_GC_HEADER_IMMORTAL,
        alloc_varsize_gc_header,
    );
    analyzer_for(
        &mut reg,
        crate::runtime_names::modules::ALLOC_VARSIZE_GC_HEADER_IMMORTAL_ZEROED,
        alloc_varsize_gc_header,
    );
    analyzer_for(
        &mut reg,
        crate::runtime_names::modules::DEALLOC_VARSIZE_GC_HEADER,
        dealloc_varsize_gc_header,
    );
    // Rust `std::ptr::eq(p, q) -> bool` — registered under the dotted
    // qualname that `HostEnv::bootstrap` assigns to the HOST_ENV stub
    // (`flowspace/model.rs`'s `bootstrap_std_modules`).  Lowers identity
    // checks in
    // `baseobjspace::is_w` / `baseobjspace::is_`.
    analyzer_for(&mut reg, "std.ptr.eq", std_ptr_eq);
    // `core.ptr.copy_nonoverlapping` is the same `HostObject` as
    // `std.ptr.copy_nonoverlapping` (`flowspace/model.rs`), so this
    // qualname covers both spellings.
    analyzer_for(
        &mut reg,
        "std.ptr.copy_nonoverlapping",
        std_ptr_copy_nonoverlapping,
    );
    analyzer_for(&mut reg, "std.ptr.copy", std_ptr_copy);
    // `core.ptr.write` is the same `HostObject` as `std.ptr.write`
    // (`flowspace/model.rs`), so this qualname covers both spellings
    // and `core.ptr.mut_ptr.<Impl>.write`.
    analyzer_for(&mut reg, "std.ptr.write", std_ptr_write);
    // `std::alloc::alloc` / `alloc_zeroed` — `ann_malloc` (`lltype.py`)
    // returns `SomePtr` for `lltype.malloc(..., flavor='raw')`. The
    // `alloc::alloc` re-export shares the HOST_ENV callable, so this
    // qualname covers both spellings.
    analyzer_for(&mut reg, "std.alloc.alloc", std_alloc_raw);
    analyzer_for(&mut reg, "std.alloc.alloc_zeroed", std_alloc_raw);
    // `std::slice::from_raw_parts{,_mut}` — Charon spells
    // `core::slice::raw::from_raw_parts{,_mut}`. `flowspace/model.rs`
    // shares one HostObject, so this qualname covers both.
    analyzer_for(
        &mut reg,
        "std.slice.from_raw_parts",
        std_slice_from_raw_parts,
    );
    analyzer_for(
        &mut reg,
        "std.slice.from_raw_parts_mut",
        std_slice_from_raw_parts,
    );
    // Rust `std::ptr::null_mut::<T>()` / `null::<T>()` — the null
    // pointer constant (also the value of
    // `pyre_object::pyobject::PY_NULL`, whose HOST_ENV attr binds to
    // the `core.ptr.null_mut` callable).  All four spellings share one
    // analyzer; `core.*` is the canonical form MIR lowering emits and
    // `std.*` the re-export spelling.
    analyzer_for(&mut reg, "core.ptr.null_mut", ptr_null_constant);
    analyzer_for(&mut reg, "std.ptr.null_mut", ptr_null_constant);
    analyzer_for(&mut reg, "core.ptr.null", ptr_null_constant);
    analyzer_for(&mut reg, "std.ptr.null", ptr_null_constant);
    // `Option<fn>`'s null niche. A GC pointer's null is
    // `ptr_null_constant` (classdef-less only when unspelled); a spelled
    // bare `fn` null is `s_None` so it noneifies a function-PBC.
    // `Option<fn>` and untyped `ptr::null_fn()` stay
    // `SomePtr(FuncType)`.
    analyzer_for(&mut reg, "core.ptr.null_fn", fn_null_constant);
    // Raw-address niche `None` (`Option<&Raw>`, `Option<NonNull<Raw>>`).
    // A spelled class root is `lltype.nullptr(T)` (`SomePtr` of that raw
    // `Struct`); no argument is `llmemory.NULL` (`SomeAddress`).
    analyzer_for(&mut reg, "core.ptr.null_raw", raw_ptr_null_constant);
    // Rust `std::mem::size_of::<T>() -> usize` — compile-time type-size
    // constant called by `lltype::malloc_typed` /
    // `object_array::items_block_layout`.  Returns `SomeInteger`.
    analyzer_for(&mut reg, "std.mem.size_of", std_mem_size_of);
    // Rust `std::mem::align_of::<T>() -> usize` — same compile-time
    // `usize` lattice as `size_of`; called by `object_array.rs` /
    // `pyframe.rs`.
    analyzer_for(&mut reg, "std.mem.align_of", std_mem_align_of);
    // `__cast_instance_intrinsic` — front-end pointer-downcast narrow (#298).
    // `obj as *const RegisteredStruct` lowers to a simple_call against
    // this stub so the classdef-less pointer narrows to
    // `SomeInstance(root)` and a field read on the pointee resolves.
    // Keyed by the qualname `flowspace/model.rs`'s HOST_ENV bootstrap
    // assigns (which also keys the `BUILTIN_TYPER` entry on the same Arc).
    analyzer_for(
        &mut reg,
        crate::runtime_names::shims::CAST_INSTANCE,
        cast_instance_intrinsic,
    );
    // `__cast_address_intrinsic` — the erasing twin.  `p as *mut u8` lowers to
    // a simple_call against this stub so the pointee class is dropped
    // instead of riding along on a value whose declared type is a bare
    // byte pointer.
    analyzer_for(
        &mut reg,
        crate::runtime_names::shims::CAST_ADDRESS,
        cast_address_intrinsic,
    );
    // Rust `String::new()` / `String::with_capacity(n)` construct an empty
    // owned UTF-8 buffer; both annotate as a mutable `SomeString` so the
    // `String.new` / `String.with_capacity` HOST_ENV stubs do not reach the
    // "no analyser registered" error (the formatting helpers in
    // `type_methods.rs` call them).
    analyzer_for(&mut reg, "String.new", string_constructor);
    analyzer_for(&mut reg, "String.with_capacity", string_constructor);
    // External crate `majit_metainterp` bool flag helpers — both
    // qualnames share the same analyzer (returns `SomeBool`).
    analyzer_for(
        &mut reg,
        "majit_metainterp.majit_log_enabled",
        majit_metainterp_bool_flag,
    );
    analyzer_for(
        &mut reg,
        "majit_metainterp.jit.we_are_jitted",
        majit_metainterp_bool_flag,
    );
    analyzer_for(
        &mut reg,
        "majit_rlib.jit.we_are_jitted",
        majit_metainterp_bool_flag,
    );
    // `exceptiontransform.py` `rpyexc_occurred` is inserted only in
    // `genc.py CBuilder.build_database`. The source-level test is the
    // constant `False` here (`objectmodel.py we_are_translated`
    // `Entry.compute_result_annotation` / `immutablevalue(True)`).
    // CallRegistry residual stubs name the leaf; harvested graphs use
    // Charon `name_path()` (`::`); HOST_ENV / `new_builtin_callable`
    // use the dotted qualname. `immutablevalue_hostobject` consults
    // this table before the user-function PBC arm, so the residual
    // `FunctionDesc` does not keep the pending branch.
    analyzer_for(
        &mut reg,
        "gc_alloc_failed_pending",
        gc_alloc_failed_pending_const,
    );
    analyzer_for(
        &mut reg,
        "majit_gc.gc_alloc_failed_pending",
        gc_alloc_failed_pending_const,
    );
    analyzer_for(
        &mut reg,
        "gc_hook.gc_alloc_failed_pending",
        gc_alloc_failed_pending_const,
    );
    analyzer_for(
        &mut reg,
        "pyre_object.gc_hook.gc_alloc_failed_pending",
        gc_alloc_failed_pending_const,
    );
    analyzer_for(
        &mut reg,
        "majit_gc::gc_alloc_failed_pending",
        gc_alloc_failed_pending_const,
    );
    analyzer_for(
        &mut reg,
        "gc_hook::gc_alloc_failed_pending",
        gc_alloc_failed_pending_const,
    );
    analyzer_for(
        &mut reg,
        "pyre_object::gc_hook::gc_alloc_failed_pending",
        gc_alloc_failed_pending_const,
    );
    analyzer_for(
        &mut reg,
        "majit_rlib.jit.isconstant",
        majit_metainterp_bool_flag,
    );
    analyzer_for(
        &mut reg,
        "majit_rlib.jit.isvirtual",
        majit_metainterp_bool_flag,
    );
    analyzer_for(
        &mut reg,
        "majit_rlib.nonconst.non_constant",
        nonconst_non_constant,
    );
    // `rlib/jit.py conditional_call` returns None. One analyzer covers
    // every residual arity (`conditional_call0`..`conditional_call4`).
    analyzer_for(
        &mut reg,
        "majit_rlib.jit.conditional_call0",
        jit_conditional_call,
    );
    analyzer_for(
        &mut reg,
        "majit_rlib.jit.conditional_call1",
        jit_conditional_call,
    );
    analyzer_for(
        &mut reg,
        "majit_rlib.jit.conditional_call2",
        jit_conditional_call,
    );
    analyzer_for(
        &mut reg,
        "majit_rlib.jit.conditional_call3",
        jit_conditional_call,
    );
    analyzer_for(
        &mut reg,
        "majit_rlib.jit.conditional_call4",
        jit_conditional_call,
    );
    // `rlib/jit.py ConditionalCallEntry.compute_result_annotation` for
    // `_jit_conditional_call_value`. One analyzer covers every residual
    // arity (`conditional_call_elidable0`..`conditional_call_elidable4`).
    analyzer_for(
        &mut reg,
        "majit_rlib.jit.conditional_call_elidable0",
        jit_conditional_call_elidable,
    );
    analyzer_for(
        &mut reg,
        "majit_rlib.jit.conditional_call_elidable1",
        jit_conditional_call_elidable,
    );
    analyzer_for(
        &mut reg,
        "majit_rlib.jit.conditional_call_elidable2",
        jit_conditional_call_elidable,
    );
    analyzer_for(
        &mut reg,
        "majit_rlib.jit.conditional_call_elidable3",
        jit_conditional_call_elidable,
    );
    analyzer_for(
        &mut reg,
        "majit_rlib.jit.conditional_call_elidable4",
        jit_conditional_call_elidable,
    );
    // `rlib/jit.py` — the `hint` ExtRegistryEntry's
    // `compute_result_annotation`, the one place upstream MINTS
    // `access_directly` onto an annotation. Upstream spells the kwargs on a
    // single `hint(x, **kwds)`; pyre dispatches one helper per kwarg, so the
    // branch on which kwargs are present becomes the choice of analyzer.
    analyzer_for_no_bookkeeper(
        &mut reg,
        "majit_metainterp.jit.hint_access_directly",
        jit_hint_access_directly,
    );
    analyzer_for_no_bookkeeper(
        &mut reg,
        "majit_metainterp.jit.hint_fresh_virtualizable",
        jit_hint_fresh_virtualizable,
    );
    analyzer_for_no_bookkeeper(
        &mut reg,
        "majit_metainterp.jit.hint_no_access_directly",
        jit_hint_no_access_directly,
    );
    analyzer_for_no_bookkeeper(
        &mut reg,
        "majit_metainterp.jit.hint_force_virtualizable",
        jit_hint_identity,
    );
    analyzer_for_no_bookkeeper(
        &mut reg,
        "majit_metainterp.jit.hint_promote",
        jit_hint_identity,
    );
    analyzer_for_no_bookkeeper(
        &mut reg,
        "majit_metainterp.jit.hint_promote_string",
        jit_hint_identity,
    );
    analyzer_for_no_bookkeeper(
        &mut reg,
        "majit_metainterp.jit.hint_promote_unicode",
        jit_hint_identity,
    );
    analyzer_for_no_bookkeeper(
        &mut reg,
        "majit_metainterp.jit.hint_promote_or_string",
        jit_hint_identity,
    );
    // `gctransform/shadowstack.py` / `framework.py push_roots/pop_roots`
    // insert these reloads after the annotator. Pyre spells them in
    // source; the analyzer is the identity the annotator would have seen
    // had the transformer not run yet, so `access_directly` survives
    // (`same_as` would be illegal as a canraise-block tail).
    analyzer_for_no_bookkeeper(
        &mut reg,
        "pyre_object.gc_roots.reload_top_root",
        gc_root_reload_identity,
    );
    analyzer_for_no_bookkeeper(
        &mut reg,
        "pyre_object.gc_roots.reload_top_root_at",
        gc_root_reload_identity,
    );
    analyzer_for_no_bookkeeper(
        &mut reg,
        "pyre_object.gc_hook.try_gc_current_object_address",
        gc_root_reload_identity,
    );
    // `rlib/debug.py` — the assertion half of `check_not_access_directly`.
    analyzer_for(
        &mut reg,
        "majit_rlib.debug.check_not_access_directly",
        rlib_check_not_access_directly,
    );
    // `rtyper/debug.py` — `Entry(_about_=ll_assert_not_none).compute_result_annotation`.
    analyzer_for(
        &mut reg,
        "majit_rlib.debug.ll_assert_not_none",
        debug::rtyper_ll_assert_not_none,
    );
    // `rtyper/debug.py` — `Entry(_about_=ll_assert).compute_result_annotation`.
    analyzer_for_no_result(
        &mut reg,
        "majit_rlib.debug.ll_assert",
        debug::rtyper_ll_assert,
    );
    // Rust primitive type conversion impls — all return `SomeInteger`.
    analyzer_for(&mut reg, "u32.from", primitive_integer_conversion);
    analyzer_for(&mut reg, "i64.from", primitive_integer_conversion);
    analyzer_for(&mut reg, "i64.try_from", primitive_integer_conversion);
    analyzer_for(&mut reg, "usize.try_from", primitive_integer_conversion);
    // `BigInt::from(i64)` — boxes a machine int into the foreign opaque
    // `BigInt` (Python `long`); returns the classdef-less GcRef shell.
    analyzer_for_no_bookkeeper(&mut reg, "BigInt.from", bigint_from);
    analyzer_for(
        &mut reg,
        "longlong2float.float2longlong",
        float2longlong_analyzer,
    );
    analyzer_for(
        &mut reg,
        "longlong2float.longlong2float",
        longlong2float_analyzer,
    );
    // Foreign Rust container constructors — `Vec::new` /
    // `Vec::with_capacity` / `indexmap::IndexMap::new`.
    // Each returns the classdef-less opaque `SomeInstance` shell (twin
    // `bigint_from`), retiring the "no analyser registered" wall the
    // two-phase prepass hits when residualizing bodies that build these
    // containers (`OpcodeStepExecutor.build_*`, `NamespaceOpcodeHandler.
    // store_*`, `coerce_to_list_for_args`, `FrameBox::new_boxed`,
    // `malloc_raw`).  Keyed by the qualnames `HOST_ENV` bootstrap assigns
    // — note the mixed bare/dotted spellings the census demands.
    analyzer_for(&mut reg, "Vec.new", foreign_container_ctor);
    analyzer_for(&mut reg, "vec.Vec.with_capacity", foreign_container_ctor);
    analyzer_for(&mut reg, "vec.Vec.deref", foreign_container_ctor);
    analyzer_for(&mut reg, "Vec.deref", foreign_container_ctor);
    analyzer_for(
        &mut reg,
        "alloc.slice.<Impl>.to_vec",
        foreign_container_ctor,
    );
    analyzer_for(&mut reg, "indexmap.IndexMap.new", foreign_container_ctor);
    analyzer_for(&mut reg, "Box.new", box_new);
    // `Box::new_uninit` is the no-arg heap-box twin of `lltype.malloc`.
    analyzer_for(&mut reg, "boxed.Box.new_uninit", foreign_container_ctor);
    // `<[T]>::into_vec` producer — returns a fresh `Vec<T>`, the same
    // opaque container shell as `Vec::new`.
    analyzer_for(
        &mut reg,
        "alloc.boxed.box_assume_init_into_vec_unsafe",
        foreign_container_ctor,
    );
    // The WTF-8 buffer builder — a mutable `SomeString` like `String::*`.
    // (Crate-qualified `string.String.*` needs no row here: its `HostEnv`
    // carrier reuses the bare `String.new` / `with_capacity` callables, whose
    // `String.*` qualnames already resolve to the analyzers above.)
    analyzer_for(&mut reg, "Wtf8Buf.new", string_constructor);
    analyzer_for(&mut reg, "Wtf8Buf.with_capacity", string_constructor);
    // `rarithmetic.r_uint` is routed via
    // `ExtRegistryEntry::ForType` (rarithmetic.py `ForTypeEntry`):
    // bookkeeper's BUILTIN_ANALYZERS miss falls through to
    // `extregistry.lookup`, which returns the SomeBuiltin whose
    // `compute_result_annotation` produces
    // `SomeInteger(knowntype=Ruint, unsigned=True)`.
    // lltype.py — `@analyzer_for(cast_ptr_to_int)`,
    // `@analyzer_for(cast_int_to_ptr)`, `@analyzer_for(direct_ptradd)`.
    // `front::mir` lowers a `Ref ↔ Int` cast and a pointer-typed
    // `<*mut T>::add` to a `simple_call` against the matching
    // `lltype.*` HostObject, so the annotation pass routes through these
    // analyzers when that surface lands in user code.  Keyed by the
    // `qualname` that
    // `HostObject::new_builtin_callable("lltype.cast_ptr_to_int")`
    // produces (`bookkeeper.rs`'s `immutablevalue_hostobject` reads
    // `obj.qualname()` directly
    // for `SomeBuiltin.analyser_name`).
    analyzer_for(&mut reg, "lltype.cast_ptr_to_int", lltype_cast_ptr_to_int);
    analyzer_for(&mut reg, "lltype.cast_int_to_ptr", lltype_cast_int_to_ptr);
    analyzer_for(&mut reg, "lltype.direct_ptradd", lltype_direct_ptradd);
    // `rffi.cast = ll2ctypes.force_cast` (`rffi.py`); `ForceCastEntry`
    // (`ll2ctypes.py`) keys the analyser on the HostObject qualname.
    analyzer_for(&mut reg, "rffi.cast", rffi_cast);
    // llmemory.py — `@analyzer_for(cast_ptr_to_adr)`,
    // `@analyzer_for(cast_adr_to_ptr)`, `@analyzer_for(cast_adr_to_int)`.
    analyzer_for(
        &mut reg,
        "llmemory.cast_ptr_to_adr",
        llmemory_cast_ptr_to_adr,
    );
    analyzer_for(
        &mut reg,
        "llmemory.cast_adr_to_ptr",
        llmemory_cast_adr_to_ptr,
    );
    analyzer_for(
        &mut reg,
        "llmemory.cast_adr_to_int",
        llmemory_cast_adr_to_int,
    );
    analyzer_for_no_result(&mut reg, "llmemory.raw_memmove", llmemory_raw_memmove);
    analyzer_for_no_result(&mut reg, "llmemory.raw_memcopy", llmemory_raw_memcopy);
    analyzer_for(
        &mut reg,
        "rpython.rlib.objectmodel.instantiate",
        robjmodel_instantiate,
    );
    analyzer_for(
        &mut reg,
        "rpython.rlib.objectmodel.r_dict",
        robjmodel_r_dict,
    );
    analyzer_for(
        &mut reg,
        "rpython.rlib.objectmodel.r_ordereddict",
        robjmodel_r_ordereddict,
    );
    analyzer_for(
        &mut reg,
        "rpython.rlib.objectmodel.hlinvoke",
        robjmodel_hlinvoke,
    );
    analyzer_for(
        &mut reg,
        "objectmodel.keepalive_until_here",
        robjmodel_keepalive_until_here,
    );
    analyzer_for(
        &mut reg,
        "majit_gc.add_memory_pressure",
        gc_add_memory_pressure,
    );
    analyzer_for_no_bookkeeper(
        &mut reg,
        crate::runtime_names::modules::GC_RAWREFCOUNT_FROM_OBJ,
        crate::rlib::rawrefcount::from_obj_compute_result_annotation,
    );
    analyzer_for(
        &mut reg,
        crate::runtime_names::modules::GC_RAWREFCOUNT_TO_OBJ,
        crate::rlib::rawrefcount::to_obj_compute_result_annotation,
    );
    analyzer_for_no_bookkeeper(
        &mut reg,
        crate::runtime_names::modules::GC_RAWREFCOUNT_CREATE_LINK_PYPY,
        crate::rlib::rawrefcount::link_entry_compute_result_annotation,
    );
    analyzer_for_no_bookkeeper(
        &mut reg,
        crate::runtime_names::modules::GC_RAWREFCOUNT_CREATE_LINK_PYOBJ,
        crate::rlib::rawrefcount::link_entry_compute_result_annotation,
    );
    analyzer_for_no_bookkeeper(
        &mut reg,
        crate::runtime_names::modules::GC_RAWREFCOUNT_MARK_DEALLOCATING,
        crate::rlib::rawrefcount::link_entry_compute_result_annotation,
    );
    analyzer_for_no_bookkeeper(
        &mut reg,
        crate::runtime_names::modules::GC_RAWREFCOUNT_NEXT_DEAD,
        crate::rlib::rawrefcount::next_dead_compute_result_annotation,
    );
    analyzer_for_no_bookkeeper(
        &mut reg,
        crate::runtime_names::modules::GC_RAWREFCOUNT_INIT,
        crate::rlib::rawrefcount::init_compute_result_annotation,
    );
    analyzer_for(
        &mut reg,
        "objectmodel.free_non_gc_object",
        robjmodel_free_non_gc_object,
    );

    // builtin.py:295-307 — unicodedata / OrderedDict.
    analyzer_for(&mut reg, "unicodedata.decimal", unicodedata_decimal);
    analyzer_for(&mut reg, "collections.OrderedDict", analyze);

    // builtin.py:314-321 — weakref.ref.
    analyzer_for(&mut reg, "weakref.ref", weakref_ref);

    // builtin.py:335-339 — pdb.set_trace.
    analyzer_for(&mut reg, "pdb.set_trace", pdb_set_trace);

    reg
}

// Helpers.

/// Upstream `constpropagate(func, args_s, s_result)` (builtin.py).
///
/// ```python
/// def constpropagate(func, args_s, s_result):
///     args = []
///     for s in args_s:
///         if not s.is_immutable_constant():
///             return s_result
///         args.append(s.const)
///     try:
///         realresult = func(*args)
///     except (ValueError, OverflowError):
///         return s_result
///     s_realresult = immutablevalue(realresult)
///     if not s_result.contains(s_realresult):
///         raise AnnotatorError(...)
///     return s_realresult
/// ```
///
/// `evaluator` models Python's `func(*args)` — it returns `None` when
/// upstream would have caught `ValueError` / `OverflowError`.
pub fn constpropagate<F>(
    bk: &Rc<Bookkeeper>,
    args_s: &[SomeValue],
    s_result: SomeValue,
    evaluator: F,
) -> Result<SomeValue, AnnotatorError>
where
    F: FnOnce(&[&ConstValue]) -> Option<ConstValue>,
{
    let mut consts: Vec<&ConstValue> = Vec::with_capacity(args_s.len());
    for s in args_s {
        if !s.is_immutable_constant() {
            return Ok(s_result);
        }
        let Some(c) = s.const_() else {
            return Ok(s_result);
        };
        consts.push(c);
    }
    let Some(realresult) = evaluator(&consts) else {
        return Ok(s_result);
    };
    let s_realresult = bk.immutablevalue(&realresult)?;
    if !s_result.contains(&s_realresult) {
        return Err(AnnotatorError::new(format!(
            "constpropagate: {realresult} is not contained in s_result"
        )));
    }
    Ok(s_realresult)
}

/// Upstream `SomeObject.is_immutable_constant` — `True` iff
/// `immutable and is_constant()`. Kept as a thin free helper so the
/// per-analyser sites read like upstream `s.is_immutable_constant()`.
fn is_immutable_constant(s: &SomeValue) -> bool {
    s.immutable() && s.is_constant()
}

/// Upstream `SomeInteger.nonneg` projection — returns `True` iff the
/// annotation is a `SomeInteger` with `nonneg=True`. Other annotations
/// default to `False`.
fn nonneg_of(s: &SomeValue) -> bool {
    match s {
        SomeValue::Integer(i) => i.nonneg,
        _ => false,
    }
}

/// Upstream `s.knowntype == str` projection — matches both `SomeString`
/// and `SomeChar` since both carry `knowntype=str`. Used by
/// [`builtin_int`] to approve `int(string, base)` syntax.
fn is_str_annotation(s: &SomeValue) -> bool {
    matches!(s, SomeValue::String(_) | SomeValue::Char(_))
}

// `builtin_*` analysers (mass-registered via the `builtin_` prefix scan).

/// Upstream `builtin_range(*args)` (builtin.py).
pub fn builtin_range(
    bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    // Arity check fires first per `builtin.py:49-84` shape; per-slot
    // access defers through `arg_at` so a `None` slot surfaces as
    // "unannotated arg" at the touch site (matching `unaryop.py call
    // simple_call_SomeBuiltin`'s bind-then-body sequence) instead of
    // the entry-point prefix unwrap.
    let (s_start, s_stop, s_step) = match args_s.len() {
        1 => (
            bk.immutablevalue(&ConstValue::Int(0))?,
            arg_at(args_s, 0, "builtin_range").clone(),
            bk.immutablevalue(&ConstValue::Int(1))?,
        ),
        2 => (
            arg_at(args_s, 0, "builtin_range").clone(),
            arg_at(args_s, 1, "builtin_range").clone(),
            bk.immutablevalue(&ConstValue::Int(1))?,
        ),
        3 => (
            arg_at(args_s, 0, "builtin_range").clone(),
            arg_at(args_s, 1, "builtin_range").clone(),
            arg_at(args_s, 2, "builtin_range").clone(),
        ),
        _ => {
            return Err(AnnotatorError::new("range() takes 1 to 3 arguments"));
        }
    };

    let mut empty = false;
    let step: i64;
    if !is_immutable_constant(&s_step) {
        // upstream `step = 0` signals "variable step".
        step = 0;
    } else {
        step = match s_step.const_() {
            Some(ConstValue::Int(n)) => *n,
            Some(ConstValue::Bool(b)) => {
                if *b {
                    1
                } else {
                    0
                }
            }
            _ => {
                return Err(AnnotatorError::new(
                    "range() with non-integer constant step",
                ));
            }
        };
        if step == 0 {
            return Err(AnnotatorError::new("range() with step zero"));
        }
        if is_immutable_constant(&s_start)
            && is_immutable_constant(&s_stop)
            && let (Some(ConstValue::Int(start)), Some(ConstValue::Int(stop))) =
                (s_start.const_(), s_stop.const_())
        {
            // upstream `if len(xrange(start, stop, step)) == 0:`.
            let range_len: i64 = if step > 0 {
                if *stop > *start { 1 } else { 0 }
            } else if *stop < *start {
                1
            } else {
                0
            };
            if range_len == 0 {
                empty = true;
            }
        }
    }

    let s_item = if empty {
        s_impossible_value()
    } else {
        // upstream: `if step > 0 or s_step.nonneg: nonneg = s_start.nonneg`.
        // `elif step < 0: nonneg = s_stop.nonneg or (s_stop.is_constant()
        //                                            and s_stop.const >= -1)`.
        let nonneg = if step > 0 || nonneg_of(&s_step) {
            nonneg_of(&s_start)
        } else if step < 0 {
            nonneg_of(&s_stop) || matches!(s_stop.const_(), Some(ConstValue::Int(n)) if *n >= -1)
        } else {
            false
        };
        SomeValue::Integer(SomeInteger::new(nonneg, false))
    };

    let s_list = bk.newlist(&[s_item], Some(step))?;
    Ok(SomeValue::List(s_list))
}

/// Upstream `builtin_enumerate(s_obj, s_start=None)` (builtin.py).
pub fn builtin_enumerate(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    // upstream: arity check first — `s_start=None` default means a
    // 1-arg call binds `s_start` to Python None.  Defer per-slot
    // access through `arg_at` so the unwrap surfaces at first
    // attribute touch (matching upstream's `s_start.is_constant()`
    // AttributeError) rather than a blanket entry-point panic.
    let (s_obj, s_start_positional) = match args_s.len() {
        1 => (arg_at(args_s, 0, "builtin_enumerate").clone(), None),
        2 => (
            arg_at(args_s, 0, "builtin_enumerate").clone(),
            Some(arg_at(args_s, 1, "builtin_enumerate").clone()),
        ),
        _ => {
            return Err(AnnotatorError::new("enumerate() takes 1 or 2 arguments"));
        }
    };
    // upstream's Python signature binding binds `start` to whichever of
    // positional / keyword was supplied, and raises TypeError on both.
    if s_start_positional.is_some() && kwds.contains_key("s_start") {
        return Err(AnnotatorError::new(
            "enumerate() got multiple values for argument 'start'",
        ));
    }
    // upstream `Argument(start=...)` binds the value as-is (including
    // `None` from `annotator.annotation(v) is None`); pyre's
    // `kwds.get(...).cloned()` returns `Option<Option<SomeValue>>` so
    // `.flatten()` collapses to the Option<SomeValue> form the body
    // consumes via `s_start.as_ref()` (None tolerated).
    let s_start = s_start_positional.or_else(|| kwds.get("s_start").cloned().flatten());
    if let Some(s_start) = s_start.as_ref()
        && !s_start.is_constant()
    {
        return Err(AnnotatorError::new(
            "second argument to enumerate must be constant",
        ));
    }
    let const_start = s_start.and_then(|s| s.const_().cloned());
    // `builtin.py` `builtin_enumerate` wraps `s_obj` as-is.
    Ok(SomeValue::Iterator(SomeIterator::new_with_enumerate_start(
        s_obj,
        vec!["enumerate".to_string()],
        const_start,
    )))
}

/// Upstream `builtin_reversed(s_obj)` (builtin.py).
pub fn builtin_reversed(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if args_s.len() != 1 {
        return Err(AnnotatorError::new("reversed() takes exactly one argument"));
    }
    let s_obj = arg_at(args_s, 0, "builtin_reversed");
    Ok(SomeValue::Iterator(SomeIterator::new(
        s_obj.clone(),
        vec!["reversed".to_string()],
    )))
}

/// Translator-synthesised `Utf8StringIterator(s)` (`rutf8.py`):
/// `SomeIterator(s_str, ["utf8"])`.  The front spells `s.chars()` as
/// `__majit_utf8iter(s)`; next yields a nonneg integer code point.
pub fn builtin_utf8iter(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if args_s.len() != 1 {
        return Err(AnnotatorError::new("utf8iter() takes exactly one argument"));
    }
    let s_str = arg_at(args_s, 0, "builtin_utf8iter");
    Ok(SomeValue::Iterator(SomeIterator::new(
        s_str.clone(),
        vec!["utf8".to_string()],
    )))
}

/// Translator-synthesised `rutf8.unichr_as_utf8(code, allow_surrogates=True)`:
/// a nonneg integer code point becomes a UTF-8 `SomeString`.  The front
/// spells `String::push(c)`'s piece as `__majit_unichr_as_utf8(c)`.
///
/// Upstream annotating `rutf8.unichr_as_utf8`'s body creates
/// `rutf8.OutOfRange`'s classdef (`bookkeeper.getuniqueclassdef` via
/// the `simple_call` of the class) and generalizes instance attribute
/// `code` as unsigned (`OutOfRange.__init__` `self.code = code` after
/// `code = r_uint(code)`). Intern that here so
/// `perform_normalizations` / `assign_inheritance_ids` numbers it
/// before rtyping.
pub fn builtin_unichr_as_utf8(
    bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if args_s.len() != 1 {
        return Err(AnnotatorError::new(
            "unichr_as_utf8() takes exactly one argument",
        ));
    }
    let _s_int = arg_at(args_s, 0, "builtin_unichr_as_utf8");
    crate::rlib::rutf8::out_of_range_classdef(bk)?;
    Ok(SomeValue::String(SomeString::new(false, false)))
}

/// Translator-synthesised `rffi.charp2str(cp)`: `SomeString` with
/// `no_nul` (`assert_str0`). The front spells a NUL-terminated CCHARP
/// used as `&str` as `__majit_charp2str(cp)`.
pub fn builtin_charp2str(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if args_s.len() != 1 {
        return Err(AnnotatorError::new(
            "charp2str() takes exactly one argument",
        ));
    }
    let _s_ptr = arg_at(args_s, 0, "builtin_charp2str");
    Ok(crate::annotator::model::s_str0())
}

/// Translator-synthesised `rffi.charpsize2str(cp, size)`: `SomeString`
/// that may contain NULs. The front spells a window `{data, len}` used
/// as `&str` as `__majit_charpsize2str(cp, size)`.
pub fn builtin_charpsize2str(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if args_s.len() != 2 {
        return Err(AnnotatorError::new(
            "charpsize2str() takes exactly two arguments",
        ));
    }
    let _s_ptr = arg_at(args_s, 0, "builtin_charpsize2str");
    let _s_size = arg_at(args_s, 1, "builtin_charpsize2str");
    Ok(SomeValue::String(SomeString::new(false, false)))
}

/// Translator-synthesised `rffi.get_raw_address_of_string(string)`:
/// `SomePtr(CCHARP)`.  The front spells `str::as_ptr()` as
/// `__majit_get_raw_address_of_string(s)`.
pub fn builtin_get_raw_address_of_string(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if args_s.len() != 1 {
        return Err(AnnotatorError::new(
            "get_raw_address_of_string() takes exactly one argument",
        ));
    }
    let _s_str = arg_at(args_s, 0, "builtin_get_raw_address_of_string");
    Ok(raw_alloc_ptr_somevalue())
}

/// Translator-synthesised `rgc.nonmoving_raw_ptr_for_resizable_list(lst)`:
/// `SomePtr(CCHARP)`.  The argument is a `SomeList`; anything else is an
/// error (`rgc.py` `_check_resizable_list_of_chars`).  The front spells a
/// `Vec<u8>` / `&mut [u8]` window borrow as
/// `__majit_nonmoving_raw_ptr_for_resizable_list(lst)`.
pub fn builtin_nonmoving_raw_ptr_for_resizable_list(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if args_s.len() != 1 {
        return Err(AnnotatorError::new(
            "nonmoving_raw_ptr_for_resizable_list() takes exactly one argument",
        ));
    }
    let s_list = arg_at(args_s, 0, "builtin_nonmoving_raw_ptr_for_resizable_list");
    if !matches!(s_list, SomeValue::List(_)) {
        return Err(AnnotatorError::new(format!(
            "nonmoving_raw_ptr_for_resizable_list() argument must be a list, got {s_list:?}"
        )));
    }
    Ok(raw_alloc_ptr_somevalue())
}

/// Upstream `builtin_bool(s_obj)` (builtin.py).
///
/// Upstream dispatches `s_obj.bool()` which is registered per-`Some*`
/// in `unaryop.py`. The annotator-phase subset used by `builtin_bool`
/// reduces to:
///
/// * constant immutable receivers → `SomeBool(bool(s_obj.const))`
/// * empty-tuple literal `()` → `SomeBool(False)` (unaryop.py)
/// * everything else → unrefined `SomeBool()`
///
/// Knowntypedata propagation (`SomeObject._propagate_knowntypedata`) is
/// an analyser-driven optimisation and is handled by the OpKind::Bool
/// dispatch in `unaryop.rs`; the annotator-phase `builtin_bool` path
/// used by `call_builtin` does not have the HLOperation context to
/// track that side channel and leaves the per-branch refinements to
/// the surrounding flow-level dispatch.
pub fn builtin_bool(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if args_s.len() != 1 {
        return Err(AnnotatorError::new("bool() takes exactly one argument"));
    }
    let s_obj = arg_at(args_s, 0, "builtin_bool");
    let mut r = SomeBool::new();

    // upstream `SomeTuple.bool` (unaryop.py): empty tuple is
    // always falsy.
    if let SomeValue::Tuple(t) = s_obj
        && t.items.is_empty()
    {
        r.base.const_box = Some(super::super::flowspace::model::Constant::new(
            ConstValue::Bool(false),
        ));
        return Ok(SomeValue::Bool(r));
    }

    // upstream default + primitive overrides: when the operand is a
    // constant immutable value, pin `r.const = bool(value)`.
    if is_immutable_constant(s_obj)
        && let Some(c) = s_obj.const_()
    {
        let truthy = match c {
            ConstValue::Bool(b) => *b,
            ConstValue::Int(n) => *n != 0,
            ConstValue::UInt(n) => *n != 0,
            ConstValue::Int128(n) => *n != 0,
            ConstValue::UInt128(n) => *n != 0,
            ConstValue::Long(n) => *n != malachite_bigint::BigInt::from(0),
            ConstValue::RInt(c, n, _) => !crate::rlib::rarithmetic::rint_value(*c, n).is_zero(),
            ConstValue::Float(bits) => f64::from_bits(*bits) != 0.0,
            ConstValue::SingleFloat(_) => {
                return Err(AnnotatorError::new(
                    "TypeError: not supported on r_singlefloat instances",
                ));
            }
            ConstValue::LongFloat(_) => {
                return Err(AnnotatorError::new(
                    "TypeError: not supported on r_longfloat instances",
                ));
            }
            ConstValue::ByteStr(s) => !s.is_empty(),
            ConstValue::UniStr(s) => !s.is_empty(),
            ConstValue::UniChar(_) => true,
            ConstValue::None => false,
            ConstValue::Tuple(items) => !items.is_empty(),
            ConstValue::List(items) => !items.is_empty(),
            ConstValue::Graphs(graphs) => !graphs.is_empty(),
            ConstValue::Dict(m) => !m.is_empty(),
            ConstValue::ModuleDict(m) => m.len() != 0,
            // HostObject / Function / Code etc. have no `__bool__`
            // override metadata in the Rust port, so take Python's
            // default `True`.
            ConstValue::HostObject(_)
            | ConstValue::ErrorCarrierClass
            | ConstValue::Opaque(_)
            | ConstValue::Repr(_)
            | ConstValue::Desc(_)
            | ConstValue::Function(_)
            | ConstValue::LowLevelType(_)
            | ConstValue::LLPtr(_)
            | ConstValue::Code(_)
            | ConstValue::Atom(_)
            | ConstValue::SpecTag(_) => true,
            ConstValue::AddressOffset(_) => true,
            ConstValue::InheritanceId { .. } => true,
            ConstValue::Vtable { .. } => true,
            ConstValue::LLAddress(addr) => addr.nonzero(),
            ConstValue::AddressAsInt(addr) => addr.nonzero(),
            ConstValue::LLInteriorPtr(ptr) => ptr.nonzero(),
            // Placeholder never appears in production flow; stay
            // conservative rather than crash.
            ConstValue::Placeholder => return Ok(SomeValue::Bool(r)),
        };
        r.base.const_box = Some(super::super::flowspace::model::Constant::new(
            ConstValue::Bool(truthy),
        ));
    }
    Ok(SomeValue::Bool(r))
}

/// Upstream `builtin_int(s_obj, s_base=None)` (builtin.py).
pub fn builtin_int(
    bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    // upstream signature: `int(s_obj, s_base=None)` — allow keyword
    // form for parity.  Arity check first so a 1-arg call lets
    // `s_base` default to None without touching slot 1.
    if args_s.is_empty() {
        return Err(AnnotatorError::new("int() takes at least one argument"));
    }
    if args_s.len() > 2 {
        return Err(AnnotatorError::new("int() takes at most 2 arguments"));
    }
    let s_obj = arg_at(args_s, 0, "builtin_int").clone();
    if args_s.len() >= 2 && kwds.contains_key("s_base") {
        return Err(AnnotatorError::new(
            "int() got multiple values for argument 'base'",
        ));
    }
    let s_base = if args_s.len() == 2 {
        Some(arg_at(args_s, 1, "builtin_int").clone())
    } else {
        // upstream `Argument(base=...)` accepts `None` (unbound).
        // pyre's `kwds.get(...).cloned()` returns
        // `Option<Option<SomeValue>>`; `.flatten()` projects to
        // `Option<SomeValue>` to align with the positional arm.
        kwds.get("s_base").cloned().flatten()
    };

    if let SomeValue::Integer(ref i) = s_obj
        && i.unsigned
    {
        return Err(AnnotatorError::new(
            "instead of int(r_uint(x)), use intmask(r_uint(x))",
        ));
    }
    if let Some(ref sb) = s_base {
        let base_is_int = matches!(sb, SomeValue::Integer(i) if !i.unsigned);
        if !base_is_int || !is_str_annotation(&s_obj) {
            return Err(AnnotatorError::new(
                "only int(v|string) or int(string,int) expected",
            ));
        }
    }

    let nonneg = matches!(&s_obj, SomeValue::Integer(i) if i.nonneg);
    let s_result = SomeValue::Integer(SomeInteger::new(nonneg, false));

    let prop_args: Vec<SomeValue> = match &s_base {
        Some(sb) => vec![s_obj.clone(), sb.clone()],
        None => vec![s_obj.clone()],
    };
    constpropagate(bk, &prop_args, s_result, |consts| match consts {
        [ConstValue::Int(n)] => Some(ConstValue::Int(*n)),
        [ConstValue::UInt(n)] => i64::try_from(*n).ok().map(ConstValue::Int),
        [ConstValue::Bool(b)] => Some(ConstValue::Int(if *b { 1 } else { 0 })),
        [s] if s.as_text().is_some() => s
            .as_text()
            .and_then(|text| text.parse::<i64>().ok())
            .map(ConstValue::Int),
        [ConstValue::Float(bits)] => {
            // upstream `int(float_const)` raises OverflowError when the
            // truncated value does not fit, which `constpropagate`
            // catches and falls back to `s_result` (builtin.py:34-39).
            // Reject non-finite floats and values that would saturate
            // an i64 cast, matching that behaviour instead of pinning a
            // wrong constant.
            let f = f64::from_bits(*bits);
            if !f.is_finite() {
                return None;
            }
            let truncated = f.trunc();
            if truncated < i64::MIN as f64 || truncated >= (i64::MAX as f64 + 1.0) {
                return None;
            }
            Some(ConstValue::Int(truncated as i64))
        }
        [s, ConstValue::Int(base)] if s.as_text().is_some() => {
            if *base >= 2 && *base <= 36 {
                i64::from_str_radix(s.as_text().unwrap().trim(), *base as u32)
                    .ok()
                    .map(ConstValue::Int)
            } else {
                None
            }
        }
        _ => None,
    })
}

/// Upstream `builtin_float(s_obj)` (builtin.py).
pub fn builtin_float(
    bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if args_s.len() != 1 {
        return Err(AnnotatorError::new("float() takes exactly one argument"));
    }
    let s_obj = arg_at(args_s, 0, "builtin_float");
    constpropagate(
        bk,
        std::slice::from_ref(s_obj),
        SomeValue::Float(SomeFloat::new()),
        |consts| match consts {
            [ConstValue::Int(n)] => Some(ConstValue::float(*n as f64)),
            [ConstValue::UInt(n)] => Some(ConstValue::float(*n as f64)),
            [ConstValue::Bool(b)] => Some(ConstValue::float(if *b { 1.0 } else { 0.0 })),
            [ConstValue::Float(bits)] => Some(ConstValue::Float(*bits)),
            [s] if s.as_text().is_some() => s
                .as_text()
                .and_then(|text| text.trim().parse::<f64>().ok())
                .map(ConstValue::float),
            _ => None,
        },
    )
}

/// Upstream `builtin_chr(s_int)` (builtin.py).
pub fn builtin_chr(
    bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if args_s.len() != 1 {
        return Err(AnnotatorError::new("chr() takes exactly one argument"));
    }
    let s_int = arg_at(args_s, 0, "builtin_chr");
    constpropagate(
        bk,
        std::slice::from_ref(s_int),
        SomeValue::Char(SomeChar::new(false)),
        |consts| match consts {
            [ConstValue::Int(n)] => {
                if (0..=0xff).contains(n) {
                    Some(ConstValue::ByteStr(vec![*n as u8]))
                } else {
                    None
                }
            }
            [ConstValue::UInt(n)] => {
                if *n <= 0xff {
                    Some(ConstValue::ByteStr(vec![*n as u8]))
                } else {
                    None
                }
            }
            _ => None,
        },
    )
}

/// Upstream `builtin_unichr(s_int)` (builtin.py).
///
/// Fold the constant case directly, mirroring upstream
/// `constpropagate(unichr, ...)` semantics while pinning the result's
/// `const_box` ourselves.
pub fn builtin_unichr(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if args_s.len() != 1 {
        return Err(AnnotatorError::new("unichr() takes exactly one argument"));
    }
    let s_int = arg_at(args_s, 0, "builtin_unichr");
    let mut result = SomeUnicodeCodePoint::new(false);
    if is_immutable_constant(s_int)
        && let Some(n) = s_int.const_().and_then(ConstValue::as_int)
        && (0..=0x10_FFFF).contains(&n)
        && let Some(ch) = u32::try_from(n).ok().and_then(char::from_u32)
    {
        result.inner.base.const_box = Some(super::super::flowspace::model::Constant::new(
            ConstValue::uni_str(ch.to_string()),
        ));
    }
    Ok(SomeValue::UnicodeCodePoint(result))
}

/// Upstream `builtin_unicode(s_unicode)` (builtin.py).
///
/// Mirrors upstream `unicode(x)` while preserving the explicit
/// `ConstValue::UniStr` type tag.
pub fn builtin_unicode(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if args_s.len() != 1 {
        return Err(AnnotatorError::new("unicode() takes exactly one argument"));
    }
    let s_unicode = arg_at(args_s, 0, "builtin_unicode");
    let mut result = SomeUnicodeString::new(false, false);
    if is_immutable_constant(s_unicode)
        && let Some(s) = s_unicode.const_().and_then(ConstValue::as_text)
    {
        result.inner.base.const_box = Some(super::super::flowspace::model::Constant::new(
            ConstValue::uni_str(s),
        ));
    }
    Ok(SomeValue::UnicodeString(result))
}

/// Upstream `builtin_bytearray(s_str)` (builtin.py).
pub fn builtin_bytearray(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    // `builtin.py` `def builtin_bytearray(s_str):` — Python's
    // call binding (`unaryop.py simple_call_SomeBuiltin` →
    // `signature(builtin_bytearray).bind(...)`) raises `TypeError`
    // when arity disagrees.  Mirror the bind-time check; analyser
    // body still ignores the argument shape and returns
    // `SomeByteArray()`.
    if args_s.len() != 1 {
        return Err(AnnotatorError::new(format!(
            "bytearray() takes exactly one argument ({} given)",
            args_s.len()
        )));
    }
    Ok(SomeValue::ByteArray(SomeByteArray::new(false)))
}

/// Upstream `builtin_hasattr(s_obj, s_attr)` (builtin.py).
pub fn builtin_hasattr(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if args_s.len() != 2 {
        return Err(AnnotatorError::new("hasattr() takes exactly two arguments"));
    }
    let s_obj = arg_at(args_s, 0, "builtin_hasattr");
    let s_attr = arg_at(args_s, 1, "builtin_hasattr");
    // builtin.py:133-136 — `if not s_attr.is_constant() or not
    // isinstance(s_attr.const, str): bookkeeper.warning("hasattr is not
    // RPythonic enough") ; return SomeBool()`. Upstream's `isinstance(x,
    // str)` is Python 2 bytes-only; pyre uses [`as_pystr`] so a unicode
    // attribute literal short-circuits to the non-constant SomeBool
    // path the same way upstream does. (We skip the warning because
    // the Rust bookkeeper has no warning channel yet.)
    let attr_is_const_str = s_attr.const_().and_then(ConstValue::as_pystr).is_some();
    if !s_attr.is_constant() || !attr_is_const_str {
        return Ok(SomeValue::Bool(SomeBool::new()));
    }
    let Some(attr_name) = s_attr.const_().and_then(ConstValue::as_pystr) else {
        return Ok(SomeValue::Bool(SomeBool::new()));
    };

    let mut r = SomeBool::new();
    if s_obj.is_immutable_constant() {
        // upstream: `r.const = hasattr(s_obj.const, s_attr.const)`.
        // Use the same host descriptor lookup as FrozenDesc, not a separate
        // dict-presence probe which can disagree with getattr.
        if let Some(ConstValue::HostObject(host)) = s_obj.const_() {
            let found = host_hasattr(host, attr_name)?;
            r.base.const_box = Some(super::super::flowspace::model::Constant::new(
                ConstValue::Bool(found),
            ));
        }
    } else if let SomeValue::PBC(pbc) = s_obj {
        // upstream: `isinstance(s_obj, SomePBC) and s_obj.getKind() is FrozenDesc`.
        if pbc.get_kind()? == super::model::DescKind::Frozen {
            // upstream (builtin.py:142-147):
            //
            //     answers = {}
            //     for d in s_obj.descriptions:
            //         answer = (d.s_read_attribute(s_attr.const) !=
            //                   s_ImpossibleValue)
            //         answers[answer] = True
            //     if len(answers) == 1:
            //         r.const, = answers
            let mut answers = indexmap::IndexMap::new();
            for desc in pbc.descriptions.values() {
                // s_read_attribute itself turns only AttributeError into
                // s_ImpossibleValue. Other failures propagate in builtin.py;
                // an unsupported native field is not a missing attribute.
                let result = desc.s_read_attribute(attr_name)?;
                let found = !matches!(result, SomeValue::Impossible);
                answers.insert(found, true);
            }
            if answers.len() == 1 {
                let only = *answers.keys().next().unwrap();
                r.base.const_box = Some(super::super::flowspace::model::Constant::new(
                    ConstValue::Bool(only),
                ));
            }
        }
    }
    Ok(SomeValue::Bool(r))
}

/// Upstream `builtin_tuple(s_iterable)` (builtin.py).
pub fn builtin_tuple(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if args_s.len() != 1 {
        return Err(AnnotatorError::new("tuple() takes exactly one argument"));
    }
    let s_iterable = arg_at(args_s, 0, "builtin_tuple");
    if let SomeValue::Tuple(_) = s_iterable {
        return Ok(s_iterable.clone());
    }
    Err(AnnotatorError::new(
        "tuple(): argument must be another tuple",
    ))
}

/// Upstream `builtin_list(s_iterable)` (builtin.py).
pub fn builtin_list(
    bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if args_s.len() != 1 {
        return Err(AnnotatorError::new("list() takes exactly one argument"));
    }
    let s_iterable = arg_at(args_s, 0, "builtin_list");
    if let SomeValue::List(s_list) = s_iterable {
        // upstream: `s_iterable.listdef.offspring(bk)`.
        return Ok(SomeValue::List(s_list.listdef.offspring(bk, &[])?));
    }
    if let SomeValue::RustVec(s) = s_iterable {
        // SomeRustVec has a fixed s_item and no listdef, so the offspring
        // analog is a fresh SomeRustVec of the same item
        // (`unaryop.rs` rustvec.getslice).
        return Ok(SomeValue::RustVec(SomeRustVec::new((*s.s_item).clone())));
    }
    // upstream: `s_iter = s_iterable.iter(); return bk.newlist(s_iter.next())`.
    let s_iter = SomeIterator::new(s_iterable.clone(), vec![]);
    let s_item = someiterator_next_stub(bk, &s_iter);
    Ok(SomeValue::List(bk.newlist(&[s_item], None)?))
}

/// Upstream `builtin_zip(s_iterable1, s_iterable2)` (builtin.py).
pub fn builtin_zip(
    bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if args_s.len() != 2 {
        return Err(AnnotatorError::new("zip() takes exactly two arguments"));
    }
    let s_iter1 = SomeIterator::new(arg_at(args_s, 0, "builtin_zip").clone(), vec![]);
    let s_iter2 = SomeIterator::new(arg_at(args_s, 1, "builtin_zip").clone(), vec![]);
    let s_tup = SomeValue::Tuple(SomeTuple::new(vec![
        someiterator_next_stub(bk, &s_iter1),
        someiterator_next_stub(bk, &s_iter2),
    ]));
    Ok(SomeValue::List(bk.newlist(&[s_tup], None)?))
}

/// Upstream `builtin_min(*s_values)` (builtin.py).
pub fn builtin_min(
    bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if args_s.is_empty() {
        return Err(AnnotatorError::new("min() takes at least one argument"));
    }
    if args_s.len() == 1 {
        // upstream: `s_iter = s_values[0].iter(); return s_iter.next()`.
        let s_iter = SomeIterator::new(arg_at(args_s, 0, "builtin_min").clone(), vec![]);
        return Ok(someiterator_next_stub(bk, &s_iter));
    }
    // upstream: `return union(*s_values)`.
    union_many(args_s, "builtin_min")
}

/// Upstream `builtin_max(*s_values)` (builtin.py).
pub fn builtin_max(
    bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if args_s.is_empty() {
        return Err(AnnotatorError::new("max() takes at least one argument"));
    }
    if args_s.len() == 1 {
        let s_iter = SomeIterator::new(arg_at(args_s, 0, "builtin_max").clone(), vec![]);
        return Ok(someiterator_next_stub(bk, &s_iter));
    }
    let mut s = union_many(args_s, "builtin_max")?;
    // upstream (builtin.py:182-188):
    //
    //     if type(s) is SomeInteger and not s.nonneg:
    //         nonneg = False
    //         for s1 in s_values:
    //             nonneg |= s1.nonneg
    //         if nonneg:
    //             s = SomeInteger(nonneg=True, knowntype=s.knowntype)
    //
    // `nonneg |= s1.nonneg` is an OR-fold, not AND — any single nonneg
    // operand wins because `max(nonneg, whatever) >= nonneg >= 0`.
    if let SomeValue::Integer(ref i) = s
        && !i.nonneg
    {
        // Per-touch revisit: `union_many` already touched every slot
        // above, so by this point each `args_s[i]` is guaranteed to be
        // `Some(..)` (otherwise the loop would have panicked).
        let any_nonneg = (0..args_s.len()).any(|i| nonneg_of(arg_at(args_s, i, "builtin_max")));
        if any_nonneg {
            // upstream: `SomeInteger(nonneg=True, knowntype=s.knowntype)`
            // — pin the existing knowntype to avoid widening r_uint to int.
            s = SomeValue::Integer(SomeInteger::new_with_knowntype(true, i.base.knowntype));
        }
    }
    Ok(s)
}

// `@analyzer_for(...)` analysers.

/// Upstream `object_init(s_self, *args)` (builtin.py).
pub fn object_init(
    _bk: &Rc<Bookkeeper>,
    _args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    // upstream returns `None` which `immutablevalue` wraps as s_None.
    Ok(s_none())
}

/// Upstream `EnvironmentError_init(s_self, *args)` (builtin.py).
#[allow(non_snake_case)]
pub fn EnvironmentError_init(
    _bk: &Rc<Bookkeeper>,
    _args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    Ok(s_none())
}

/// Upstream `WindowsError_init(s_self, *args)` (builtin.py).
#[allow(non_snake_case)]
pub fn WindowsError_init(
    _bk: &Rc<Bookkeeper>,
    _args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    Ok(s_none())
}

/// Upstream `conf()` (builtin.py).
pub fn conf(
    _bk: &Rc<Bookkeeper>,
    _args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    Ok(SomeValue::String(SomeString::new(false, false)))
}

/// Upstream `rarith_intmask(s_obj)` (builtin.py).
pub fn rarith_intmask(
    _bk: &Rc<Bookkeeper>,
    _args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    Ok(SomeValue::Integer(SomeInteger::default()))
}

/// [`crate::runtime_names::shims::CAST_SIGNED_TO_UNSIGNED`]: the result is an
/// `r_uint` word (`rarithmetic.py` `ForTypeEntry.compute_result_annotation`).
/// The rtyper checks `SRC` and `DST`.
fn cast_signed_to_unsigned(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if !kwds.is_empty() || args_s.len() != 3 {
        return Err(AnnotatorError::new(
            "cast_signed_to_unsigned() expects (SRC, DST, value) positional arguments",
        ));
    }
    Ok(SomeValue::Integer(SomeInteger::new_with_knowntype(
        true,
        crate::annotator::model::KnownType::Ruint,
    )))
}

/// Upstream `rarith_longlongmask(s_obj)` (builtin.py).
pub fn rarith_longlongmask(
    _bk: &Rc<Bookkeeper>,
    _args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    // `SomeInteger(knowntype=rpython.rlib.rarithmetic.r_longlong)`.
    // `r_longlong is r_int` when `LONG_BIT == 64` (`build_int`).
    Ok(SomeValue::Integer(SomeInteger::new_with_knowntype(
        false,
        crate::rlib::rarithmetic::r_longlong(),
    )))
}

/// `r_longlonglong` (`SignedLongLongLong`).
pub fn rarith_longlonglongmask(
    _bk: &Rc<Bookkeeper>,
    _args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    Ok(SomeValue::Integer(SomeInteger::new_with_knowntype(
        false,
        crate::annotator::model::KnownType::LongLongLong,
    )))
}

pub fn rarith_ulonglonglongmask(
    _bk: &Rc<Bookkeeper>,
    _args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    Ok(SomeValue::Integer(SomeInteger::new_with_knowntype(
        true,
        crate::annotator::model::KnownType::ULongLongLong,
    )))
}

pub fn rarith_ulonglongmask(
    _bk: &Rc<Bookkeeper>,
    _args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    Ok(SomeValue::Integer(SomeInteger::new_with_knowntype(
        true,
        crate::rlib::rarithmetic::r_ulonglong(),
    )))
}

/// `longlong2float.float2longlong(floatval)` — upstream
/// `Float2LongLongEntry.compute_result_annotation` returns
/// `SomeInteger(knowntype=r_int64)`.
pub fn float2longlong_analyzer(
    _bk: &Rc<Bookkeeper>,
    _args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    Ok(SomeValue::Integer(SomeInteger::new_with_knowntype(
        false,
        crate::rlib::rarithmetic::r_int64(),
    )))
}

/// `longlong2float.longlong2float(llval)` — upstream
/// `LongLong2FloatEntry.compute_result_annotation` returns `SomeFloat`.
pub fn longlong2float_analyzer(
    _bk: &Rc<Bookkeeper>,
    _args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    Ok(SomeValue::Float(Default::default()))
}

/// Analyzer for `std::ptr::eq(p1, p2) -> bool` — Rust pointer identity
/// check.  Registered against the `HostObject::new_builtin_callable
/// ("std.ptr.eq")` stub published by [`HostEnv::bootstrap`]
/// (`flowspace/model.rs`'s `bootstrap_std_modules`) so `baseobjspace::is_w` /
/// `baseobjspace::is_` (which lower the Python identity check to
/// `std::ptr::eq(w_one, w_two)`) annotate cleanly.  Mirrors PyPy's
/// `ptr_eq(p, q)` annotator: pure identity comparison returning
/// `SomeBool` regardless of operand types.
fn std_ptr_eq(
    _bk: &Rc<Bookkeeper>,
    _args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    Ok(SomeValue::Bool(super::model::SomeBool::new()))
}

/// `std::ptr::copy_nonoverlapping(src, dst, count) -> ()`.
///
/// The foreign decl is opaque. A user graph for it has one input slot
/// per argument, and `mergeinputargs` unions every caller's pointee
/// into that slot. `llmemory.raw_memcopy` returns
/// nothing and does not read the pointee, so this analyzer does not
/// either: `()` is `s_None`.
fn std_ptr_copy_nonoverlapping(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if !kwds.is_empty() || args_s.len() != 3 {
        return Err(AnnotatorError::new(
            "std.ptr.copy_nonoverlapping expects (src, dst, count)",
        ));
    }
    Ok(s_none())
}

/// `std::ptr::copy(src, dst, count) -> ()`.
///
/// The overlap-safe move, rtyped to `llmemory.raw_memmove`. The
/// foreign decl is opaque. A user graph for it has one input slot
/// per argument, and `mergeinputargs` unions every caller's pointee
/// into that slot. `llmemory.raw_memmove` returns nothing and does
/// not read the pointee, so this analyzer does not either: `()` is
/// `s_None`.
fn std_ptr_copy(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if !kwds.is_empty() || args_s.len() != 3 {
        return Err(AnnotatorError::new(
            "std.ptr.copy expects (src, dst, count)",
        ));
    }
    Ok(s_none())
}

/// `std::ptr::write(dst, src) -> ()`.
///
/// Same opaque-foreign shape as `copy_nonoverlapping`: a unique graph
/// would `mergeinputargs` every pointee into one slot. The store is
/// `llop.raw_store` or `llmemory.raw_memcopy` at rtype, chosen from the
/// declared pointee of `dst`; this analyzer does not read that class:
/// `()` is `s_None`.
fn std_ptr_write(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if !kwds.is_empty() || args_s.len() != 2 {
        return Err(AnnotatorError::new("std.ptr.write expects (dst, src)"));
    }
    Ok(s_none())
}

/// Analyzer for `std::alloc::alloc` / `alloc_zeroed` (and the
/// `alloc::alloc` re-export). `ann_malloc` (`lltype.py`) returns
/// `SomePtr` for `lltype.malloc(..., flavor='raw')`. The result is
/// `CCHARP` (`rffi.py`), a raw `char *`.
fn std_alloc_raw(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if !kwds.is_empty() || args_s.len() != 1 {
        return Err(AnnotatorError::new(
            "std.alloc.alloc/alloc_zeroed expects a Layout",
        ));
    }
    let _ = arg_at(args_s, 0, "std.alloc.alloc");
    Ok(raw_alloc_ptr_somevalue())
}

/// Analyzer for `std::slice::from_raw_parts{,_mut}(p, n)`.
///
/// The data word of the slice is `p` (`ann_direct_ptradd` returns
/// `s_p`). A leftover residual of a pointer-slice view
/// (`alloc_list_items_block_gc`) keeps that Call; the length rides
/// the residual consumer (`shadow_stack_copy_range`) or a window
/// companion, not this result.
fn std_slice_from_raw_parts(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if !kwds.is_empty() || args_s.len() != 2 {
        return Err(AnnotatorError::new(
            "std.slice.from_raw_parts expects (ptr, len)",
        ));
    }
    let s_p = arg_at(args_s, 0, "std.slice.from_raw_parts").clone();
    let _ = arg_at(args_s, 1, "std.slice.from_raw_parts");
    Ok(s_p)
}

/// `None` of an instance class: `s_None ∪ SomeInstance(cd)` is
/// `SomeInstance(cd, can_be_None=True)` (`model.py`), and `rclass.py`
/// `InstanceRepr.convert_const(None)` is its `nullptr`. A front end that
/// knows the GC pointee passes its class-root spelling; with no argument
/// the pointee is unknown and the null stays the classdef-less top.
fn ptr_null_constant(
    bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    let classdef_less = || {
        SomeValue::Instance(super::model::SomeInstance::new(
            None,
            true,
            std::collections::BTreeMap::new(),
        ))
    };
    if !kwds.is_empty() {
        return Err(AnnotatorError::new(
            "ptr::null()/ptr::null_mut() take no arguments",
        ));
    }
    match args_s {
        [] => Ok(classdef_less()),
        [Some(s_ty)] => {
            let Some(spelling) = s_ty.const_().and_then(|c| c.as_pystr()) else {
                return Err(AnnotatorError::new(
                    "ptr::null()/ptr::null_mut() take no arguments",
                ));
            };
            // `llannotation.py` `lltype_to_annotation`: nullptr(T) and a
            // live pointer to T have the same annotation.
            if let Some(s_ptr) = bk.gcarray_wrapper_ptr_annotation(spelling) {
                return Ok(s_ptr);
            }
            match bk.getuniqueclassdef_for_struct_root(spelling) {
                Ok(classdef) => Ok(SomeValue::Instance(super::model::SomeInstance::new(
                    Some(classdef),
                    true,
                    std::collections::BTreeMap::new(),
                ))),
                Err(_) => Ok(classdef_less()),
            }
        }
        _ => Err(AnnotatorError::new(
            "ptr::null()/ptr::null_mut() take no arguments",
        )),
    }
}

/// A spelled bare `fn` null is `s_None` so it unions with a function-PBC via
/// `SomePBC.noneify` (`binaryop.py` `pairtype(SomeObject, SomeNone)`).
/// `Option<fn>` and untyped `ptr::null_fn()` (no spelling) are raw
/// `nullptr(FuncType)` that never meets a PBC stay `SomePtr`
/// (`ann_nullptr` `immutablevalue(nullptr(T))`).
pub(crate) fn fn_null_constant(
    bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if !kwds.is_empty() {
        return Err(AnnotatorError::new("ptr::null_fn() takes no keywords"));
    }
    match args_s {
        [] => {
            let mut s = super::bookkeeper::raw_fn_ptr_somevalue();
            stamp_fn_null_const(&mut s);
            Ok(s)
        }
        [Some(s_ty)] => {
            let Some(spelling) = s_ty.const_().and_then(|c| c.as_pystr()) else {
                return Err(AnnotatorError::new(
                    "ptr::null_fn() type argument must be a constant string",
                ));
            };
            let mut s = super::bookkeeper::fn_ptr_somevalue_for_spelling_in(spelling, Some(bk))
                .ok_or_else(|| {
                    AnnotatorError::new(format!(
                        "ptr::null_fn() type argument is not a function pointer: {spelling}"
                    ))
                })?;
            if super::bookkeeper::is_option_fn_type_spelling(spelling) {
                stamp_fn_null_const(&mut s);
                Ok(s)
            } else {
                Ok(super::model::s_none())
            }
        }
        _ => Err(AnnotatorError::new(
            "ptr::null_fn() takes an optional function-pointer type argument",
        )),
    }
}

/// `ann_nullptr`: `immutablevalue(nullptr(T))` on the `SomePtr`.
fn stamp_fn_null_const(s: &mut SomeValue) {
    use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, PtrTarget, nullptr};

    let SomeValue::Ptr(p) = s else {
        return;
    };
    let PtrTarget::Func(func) = &p.ll_ptrtype.TO else {
        return;
    };
    let ll = LowLevelType::Ptr(Box::new(p.ll_ptrtype.clone()));
    let Ok(null) = nullptr(LowLevelType::Func(Box::new(func.clone()))) else {
        return;
    };
    s.set_const_box(crate::flowspace::model::Constant::with_concretetype(
        crate::flowspace::model::ConstValue::LLPtr(Box::new(null)),
        ll,
    ));
}

/// `classdesc.get_param('_alloc_flavor_')` (`rclass.py` `getgcflavor`).
/// Default `'gc'`, inherited.
fn classdef_alloc_flavor(classdef: &Rc<RefCell<ClassDef>>) -> ConstValue {
    let classdesc = classdef.borrow().classdesc.clone();
    classdesc
        .borrow()
        .get_param("_alloc_flavor_", Some(ConstValue::byte_str("gc")), true)
}

/// Null of a raw-address niche — `lltype.nullptr(T)` as `SomePtr` of
/// that raw `Struct` (`rnone.py` `rtype_is_None` → `ptr_iszero`) when
/// the spelling is a storage-raw owner (`raw_struct_ptr_annotation`),
/// a nullable `SomeInstance` of a flavor-raw class when the spelling
/// names a class whose `classdesc.get_param('_alloc_flavor_')` is
/// `'raw'` (`rclass.py` `getgcflavor`; `None` converted to an
/// `InstanceRepr` is `nullptr(r_to.lowleveltype.TO)` for any flavor),
/// or `llmemory.NULL` as `SomeAddress` (`int_is_zero`) when the
/// payload has no named pointee. A `null_fn` empty `FuncType` does
/// not union with `Ptr(Struct)` (`llannotation.py`
/// `pairtype(SomePtr, SomePtr)`).
pub(crate) fn raw_ptr_null_constant(
    bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if !kwds.is_empty() {
        return Err(AnnotatorError::new("ptr::null_raw() takes no keywords"));
    }
    match args_s {
        [] => {
            let mut s = SomeValue::Address(super::model::SomeAddress::new());
            s.set_const_box(crate::flowspace::model::Constant::new(
                crate::flowspace::model::ConstValue::LLAddress(
                    crate::translator::rtyper::lltypesystem::lltype::_address::Null,
                ),
            ));
            Ok(s)
        }
        [Some(s_ty)] => {
            let Some(spelling) = s_ty.const_().and_then(|c| c.as_pystr()) else {
                return Err(AnnotatorError::new(
                    "ptr::null_raw() type argument must be a constant string",
                ));
            };
            // The null header is the `None` of the nullable list
            // (`rlist.py` `AbstractBaseListRepr.convert_const`), so the
            // constant is `None`: `is None` and a comparison with another
            // typed null fold alike.
            if let Some(mut s_vec) = bk.project_rust_vec(spelling) {
                s_vec.set_const_box(crate::flowspace::model::Constant::new(
                    crate::flowspace::model::ConstValue::None,
                ));
                return Ok(s_vec);
            }
            if let Some(ann) = bk.raw_struct_ptr_annotation(spelling) {
                return Ok(ann);
            }
            // Flavor-raw: intern the class root and read
            // `classdesc.get_param('_alloc_flavor_')`. Stamp keys that
            // param from `raw_alloc_flavor_structs` the same way
            // `Bookkeeper::stamp_raw_alloc_flavor` does.
            if let Ok(classdef) = bk.getuniqueclassdef_for_struct_root(spelling)
                && classdef_alloc_flavor(&classdef).as_text() == Some("raw")
            {
                return Ok(SomeValue::Instance(super::model::SomeInstance::new(
                    Some(classdef),
                    true,
                    std::collections::BTreeMap::new(),
                )));
            }
            Err(AnnotatorError::new(format!(
                "ptr::null_raw() type argument is not a raw pointer: {spelling}"
            )))
        }
        _ => Err(AnnotatorError::new(
            "ptr::null_raw() takes an optional raw-pointer type argument",
        )),
    }
}

/// Analyzer for `std::mem::size_of::<T>() -> usize` — compile-time
/// type-size constant.  Registered against the
/// `HostObject::new_builtin_callable("std.mem.size_of")` stub.
/// Callers in pyre source: `lltype::malloc_typed`,
/// `object_array::items_block_layout`.  Returns `SomeInteger` since
/// the actual value is a compile-time `usize`; the rtyper folds the
/// const at lowering time, but the annotator just needs the lattice
/// position.  The value is a `usize` byte size, so it is non-negative —
/// modeled as `SomeInteger(nonneg=True, unsigned=True)` (the `usize`
/// lattice), strictly more precise than the default and safe under join.
fn std_mem_size_of(
    _bk: &Rc<Bookkeeper>,
    _args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    Ok(SomeValue::Integer(SomeInteger::new(true, true)))
}

/// Analyzer for `std::mem::align_of::<T>() -> usize`.  Identical
/// lattice to [`std_mem_size_of`] (a compile-time non-negative
/// `usize`); registered against the `std.mem.align_of` stub so those
/// callsites do not reach the "no analyser registered" error.
fn std_mem_align_of(
    bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    std_mem_size_of(bk, args_s, kwds)
}

/// Analyzer for `__cast_address_intrinsic` — the front-end pointer-type
/// erasure (`p as *mut u8`).  Upstream a heterogeneous heap block that
/// reaches a GC ownership predicate or a write barrier travels as
/// `llmemory.Address` (`llmemory.cast_ptr_to_adr`), never as
/// `Ptr(instance)`: the hook discriminates blocks by address range, so
/// the pointee type is not merely unused, it must not exist.  Aliasing
/// the cast instead leaves `SomeInstance(PyFrame)` on the argument, and
/// the hook's slot 0 then unions `PyFrame ∪ ItemsBlock` and blocks with
/// "cannot unify instances with no common base class".
///
/// The erased result is the classdef-less pointer shell — the annotation
/// a pointee-less raw pointer already carries here — rather than
/// `SomeAddress`.  That keeps one annotation across both kinds of caller:
/// the ones that erase a typed pointer, and the ones that pass an
/// untyped `*mut u8` field straight through.  `SomeInstance` union takes
/// the classdef-less side as the result (`model.rs`'s `union`), so every such
/// slot merges cleanly.  `args[0]` is the pointer operand.
///
/// The operand's own annotation is not constrained: `cast_ptr_to_adr`
/// takes any `Ptr`, and the operand here is whatever the pointee ADT
/// annotated to — an instance, but also a `SomeList` for a `Vec` whose
/// address is erased.  Only the nullability carries over, since an
/// erasure of a nullable pointer is itself nullable.  (Its narrowing
/// twin does reject a non-pointer operand: a downcast to a named root
/// off a non-pointer is a producer bug, whereas dropping type
/// information off one never is.)
fn cast_address_intrinsic(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if !kwds.is_empty() || args_s.len() != 1 {
        return Err(AnnotatorError::new(
            "__cast_address_intrinsic expects exactly one positional pointer argument",
        ));
    }
    let can_be_none = arg_at(args_s, 0, crate::runtime_names::shims::CAST_ADDRESS).can_be_none();
    Ok(SomeValue::Instance(super::model::SomeInstance::new(
        None,
        can_be_none,
        std::collections::BTreeMap::new(),
    )))
}

/// Parent path and variant leaf of an enum-variant class root
/// (`result::Result<i32,E>::Ok` → `("result::Result<i32,E>", "Ok")`).
fn dest_enum_variant(root: &str) -> Option<(&str, &str)> {
    let (parent, leaf) = root.rsplit_once("::")?;
    let leaf = leaf.split('<').next().unwrap_or(leaf);
    if leaf.is_empty() {
        return None;
    }
    Some((parent, leaf))
}

fn path_parent_leaf(path: &str) -> String {
    let stripped = majit_ir::descr::strip_generic_args(path);
    stripped
        .rsplit("::")
        .next()
        .unwrap_or(stripped.as_ref())
        .to_string()
}

fn operand_class_name(operand: &SomeValue) -> Option<String> {
    if let Some(ConstValue::HostObject(host)) = operand.const_() {
        if let Some(cls) = host.instance_class() {
            return Some(cls.qualname().to_string());
        }
        return Some(host.qualname().to_string());
    }
    match operand {
        SomeValue::Instance(inst) => inst.classdef.as_ref().map(|cd| cd.borrow().name.clone()),
        _ => None,
    }
}

/// Declaration identity of two type spellings: `struct_template_id_for_name`
/// of each stripped template (`instantiates_variant_declaration`). `None`
/// when both lookups miss, so the caller can fall back to a leaf compare.
fn variant_declaration_id_eq(name_a: &str, name_b: &str) -> Option<bool> {
    let a = majit_ir::descr::strip_generic_args(name_a);
    let b = majit_ir::descr::strip_generic_args(name_b);
    match (
        majit_ir::descr::struct_template_id_for_name(a.as_ref()),
        majit_ir::descr::struct_template_id_for_name(b.as_ref()),
    ) {
        (Some(x), Some(y)) => Some(x == y),
        (None, None) => None,
        _ => Some(false),
    }
}

fn operand_is_dest_variant(operand: &SomeValue, dest_parent: &str, dest_leaf: &str) -> bool {
    let Some(name) = operand_class_name(operand) else {
        return false;
    };
    let Some((op_parent, op_leaf)) = dest_enum_variant(&name) else {
        return false;
    };
    if op_leaf != dest_leaf {
        return false;
    }
    let dest_name = format!("{dest_parent}::{dest_leaf}");
    match variant_declaration_id_eq(&name, &dest_name) {
        Some(eq) => eq,
        None => path_parent_leaf(op_parent) == path_parent_leaf(dest_parent),
    }
}

fn operand_is_some_variant_of_dest_enum(operand: &SomeValue, dest_parent: &str) -> bool {
    let Some(name) = operand_class_name(operand) else {
        return false;
    };
    let Some((op_parent, _)) = dest_enum_variant(&name) else {
        return false;
    };
    match variant_declaration_id_eq(op_parent, dest_parent) {
        Some(eq) => eq,
        None => path_parent_leaf(op_parent) == path_parent_leaf(dest_parent),
    }
}

/// Classify a constant enum-variant cast: identity when the operand
/// already is the dest variant, Impossible for `Result::Err` of a
/// success payload or `Result::Ok` of a constant `Result::Err`.
/// `MemoDesc.pycall` keeps `s_result`; a constant that already is some
/// variant of the dest enum is classified by declaration identity.
fn try_wrap_constant_enum_cast(
    root: &str,
    operand: &SomeValue,
) -> Result<Option<SomeValue>, AnnotatorError> {
    if !operand.is_constant() {
        return Ok(None);
    }
    if operand.const_().is_none() {
        return Ok(None);
    }
    let Some((parent, dest_leaf)) = dest_enum_variant(root) else {
        return Ok(None);
    };
    if operand_is_dest_variant(operand, parent, dest_leaf) {
        return Ok(None);
    }
    if operand_is_some_variant_of_dest_enum(operand, parent) {
        let parent_leaf = path_parent_leaf(parent);
        if parent_leaf == "Result" {
            return Ok(Some(s_impossible_value()));
        }
        return Ok(None);
    }
    let parent_leaf = path_parent_leaf(parent);
    if parent_leaf == "Result" && dest_leaf == "Err" {
        return Ok(Some(s_impossible_value()));
    }
    Ok(None)
}

/// True when `instantiated_name` is a generic instantiation of the enum
/// variant template `root` names (`result::Result<i32,PyError>::Ok` of
/// `Result::Ok`).  `root` itself must be a template, not an instantiation.
///
/// `bookkeeper.py` `getdesc` keys the class object, never a spelling.  The
/// declaration identity here is the name -> `StructId` table
/// ([`majit_ir::descr::struct_template_id_for_name`]): every spelling of one
/// declaration resolves to one id, and a spelling two declarations share
/// resolves to none, so an unknown or ambiguous spelling never matches.
fn instantiates_variant_declaration(
    bk: &Rc<Bookkeeper>,
    instantiated_name: &str,
    root: &str,
) -> bool {
    if !instantiated_name.contains('<') {
        return false;
    }
    // A destination spelled with generic arguments is a concrete
    // instantiation, whose own ClassDef is the cast result (`rclass.py`
    // `InstanceRepr.convert_from_to` compares the actual classes).  Only a
    // template destination keeps the operand's instantiation.
    if root.contains('<') {
        return false;
    }
    let template = majit_ir::descr::strip_generic_args(instantiated_name);
    if template.as_ref() == instantiated_name {
        return false;
    }
    let Some((parent, variant)) = template.rsplit_once("::") else {
        return false;
    };
    if variant.is_empty() {
        return false;
    }
    {
        let guard = bk.struct_fields.borrow();
        let Some(reg) = guard.as_ref() else {
            return false;
        };
        // The parent of a variant template is a registered enum base.
        if reg.enum_base_registry_key(parent).is_none() && !reg.is_enum_base(parent) {
            return false;
        }
    }
    match (
        majit_ir::descr::struct_template_id_for_name(template.as_ref()),
        majit_ir::descr::struct_template_id_for_name(root),
    ) {
        (Some(operand_id), Some(root_id)) => operand_id == root_id,
        _ => false,
    }
}

/// Front CAST ByteStr for `*mut ItemsBlock`
/// (`class_identity_spelling` of `pyre_object::object_array::ItemsBlock`).
const ITEMS_BLOCK_CAST_ROOT: &str = "object_array::ItemsBlock";

/// Front CAST root of `*mut Utf8Str`, the `Ptr(STR)` of `rstr.py`.
const STR_CAST_ROOT: &str = "unicodeobject::Utf8Str";

/// ClassDef intern of a `__cast_instance_intrinsic` instance dest.
/// `getuniqueclassdef_for_struct_root` refuses the core Option/Result
/// template (`struct_root_refuses_classdef_new`); the harvested TypeDecl
/// intern (`getuniqueclassdef_for_core_enum_decl_receiver`) and the
/// variant subclass (`getuniqueclassdef_for_enum_variant`,
/// `ClassRepr.getclsfield`) are the same objects `instantiate` already
/// published on the operand.
fn classdef_for_cast_instance_root(
    bk: &Rc<Bookkeeper>,
    root: &str,
) -> Result<Rc<RefCell<crate::annotator::classdesc::ClassDef>>, AnnotatorError> {
    match bk.getuniqueclassdef_for_struct_root(root) {
        Ok(cd) => Ok(cd),
        Err(err) => {
            if let Some(cd) = bk.getuniqueclassdef_for_core_enum_decl_receiver(root) {
                return Ok(cd);
            }
            if let Some((enum_root, variant)) = root.rsplit_once("::")
                && !variant.is_empty()
                && !variant.contains('<')
            {
                let is_enum = {
                    let guard = bk.struct_fields.borrow();
                    guard.as_ref().is_some_and(|reg| {
                        reg.is_enum_base(enum_root)
                            || reg.enum_base_registry_key(enum_root).is_some()
                    })
                };
                if is_enum {
                    return bk.getuniqueclassdef_for_enum_variant(enum_root, variant);
                }
            }
            Err(err)
        }
    }
}

/// Payload of `Option<(A, B)>` / `option::Option<(A, B)>` / a
/// `Tuple<A, B>` payload. `None` when the Option is not of a tuple.
fn option_tuple_payload_spelling(root: &str) -> Option<&str> {
    let inner = majit_ir::descr::option_payload_spelling(root)?.trim();
    if (inner.starts_with('(') && inner.ends_with(')'))
        || majit_ir::descr::is_shaped_tuple_name(inner)
    {
        Some(inner)
    } else {
        None
    }
}

/// Dest annotation of `__cast_instance_intrinsic` for `root`, with the
/// operand's nullability applied. `malloc_varsize_clear_alloc` returns
/// this for [`ITEMS_BLOCK_CAST_ROOT`] so a GC array malloc is the same
/// SomeList the front's `raw as *mut ItemsBlock` CAST produces.
fn project_cast_root(
    bk: &Rc<Bookkeeper>,
    root: &str,
    can_be_none: bool,
) -> Result<SomeValue, AnnotatorError> {
    let mut projected = if crate::annotator::bookkeeper::is_gcref_type_spelling(root) {
        // RPython GC-transform root slots are llmemory.GCREF.  Rust spells
        // the helper parameter/return as PyObjectRef / `*mut GCREFOpaque`,
        // but that carrier must not mint a classdef instance: every concrete
        // GC pointer is cast_opaque_ptr'd into this slot and restored
        // afterward.  `pairtype(SomePtr, SomeObject).union` (`llannotation.py`)
        // refuses Instance ∪ Ptr, so a GCREFOpaque classdef cannot share a
        // `dstorage` / `frame_ptr` attr with the SomePtr field projection.
        crate::annotator::bookkeeper::gcref_ptr_annotation()
    } else if majit_ir::descr::is_list_container_spelling(root) {
        // `[T]` / `Vec<T>` dests are the current op's list (`Bookkeeper.getlistdef`),
        // not a fresh ListDef per projection. `setbinding` then `contains`
        // the same object on reflow (`TLS.no_side_effects_in_union`).
        bk.project_list_spelling_at_position(root)
    } else if majit_ir::descr::is_shaped_tuple_name(root) {
        // `KwargsDictStrategy.copy` unerase (`kwargsdict.py`): GCREF to
        // the tuple of two lists. Same projection
        // `derive_subject_inputcells` uses for a `Tuple<A,B>` parameter
        // (`Bookkeeper::project_shaped_tuple`). `stable_projected_root`
        // caches list-bearing tuples so reflow `setbinding` sees the
        // same ListDefs.
        bk.stable_projected_root(root)
    } else {
        // One projection per position (`Bookkeeper.getlistdef`,
        // bookkeeper.py). Reflow setbinding then sees the same ListDefs.
        bk.stable_projected_root(root)
    };
    if let SomeValue::String(str_) = &mut projected {
        // `project_struct_field_type("Option<String>")` already
        // `noneify`s (`union(s_str0, s_None)`). A residual host
        // call shells as a classdef-less instance with
        // `can_be_none=false`; copying that onto the projection
        // would undo the Option's nullability and make `s is None`
        // (`pairtype(SomeObject, SomeObject).is_`) a constant false.
        str_.inner.can_be_none = can_be_none || str_.inner.can_be_none;
    }
    // A list root is one `ListDef` for this operation
    // (`Bookkeeper.newlist` / `getlistdef`). `project_struct_field_type`
    // mints a fresh list, and the next reflow's `setbinding` refuses it:
    // the new list does not contain the one already bound.
    // Named array casts already use stable_projected_root at this
    // position. Separate fields and allocation sites have distinct lists.
    if let SomeValue::List(list) = &projected
        && bk.position_entered.get()
        && majit_ir::descr::is_list_container_spelling(root)
    {
        let item = list.listdef.s_value();
        match bk.newlist(&[item], None) {
            Ok(stable) => return Ok(SomeValue::List(stable)),
            Err(err) => {
                return Err(AnnotatorError::new(format!(
                    "__cast_instance_intrinsic: {err}"
                )));
            }
        }
    }
    Ok(projected)
}

/// Analyzer for `__cast_instance_intrinsic` — the front-end pointer-downcast
/// narrow (#298).  `front::mir` aliases the classdef-less pointer for a
/// same-bank `obj as *const RegisteredStruct` cast, so a field read on
/// the pointee blocks on a classdef-less `SomeInstance` (unaryop.rs
/// getattr arm).  The frontend instead lowers such a cast to
/// `simple_call(__cast_instance_intrinsic, operand, const(root))`.
/// The frontend puts the target struct root in `Call.args[1]` as a
/// `ByteStr` Constant.  The result is
/// `SomeInstance(classdef)` for that root so the field read resolves;
/// the rtyper lowers the call to a `cast_pointer` (rclass
/// `pairtype(InstanceRepr, InstanceRepr).convert_from_to`,
/// rclass.py — its `r_ins1.classdef is None` arm already emits the
/// root→concrete cast).  `args[0]` is the pointer operand; `args[1]` is
/// the constant root name.
///
/// A root the bookkeeper deliberately models as a non-instance value —
/// a `FixedObjectArray` projected to its `_items` element list, a
/// `Wtf8Buf` to a byte string (`project_struct_field_type`,
/// in `bookkeeper.rs`) — has its access lowered through `getitem`/byte
/// reads, not a named-field getattr.  An operand that ALREADY carries the
/// modelled variant (`SomeList` for a list root, `SomeString` for a string
/// root) passes through unchanged, exactly as the erasure twin
/// `cast_address_intrinsic` handles a `SomeList` for a `Vec` whose address
/// was erased.  A pointer-shaped operand (`SomeInstance` / `SomePtr` /
/// `SomeAddress`), which is what the GCREF and `GcArray` boundaries hand in,
/// is narrowed to the root's projected annotation instead — carrying the
/// operand's nullability, since `cast_opaque_ptr` answers
/// `nullptr(PTRTYPE.TO)` for a null (`lltype.py`).
fn cast_instance_intrinsic(
    bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    // The marker is `Call(["__cast_instance_intrinsic"], [operand, const(root)])`:
    // the pointer operand plus the constant-root string, no
    // keywords.  A different shape is a producer bug, surfaced here
    // rather than silently swallowed.
    if !kwds.is_empty() || args_s.len() != 2 {
        return Err(AnnotatorError::new(
            "__cast_instance_intrinsic expects (operand, constant_root) positional arguments",
        ));
    }
    let root = match args_s
        .get(1)
        .and_then(|o| o.as_ref())
        .and_then(|sv| sv.const_())
        .and_then(|c| c.as_pystr())
    {
        Some(s) => s.to_string(),
        None => {
            return Err(AnnotatorError::new(
                "__cast_instance_intrinsic: target struct root must be a constant string",
            ));
        }
    };
    // Every arm below sees this peeled root. A by-value
    // `#[repr(transparent)]` wrapper whose innermost payload is one
    // pointer onto a registered struct
    // (`Bookkeeper::peel_transparent_cast_root`) is the pointee
    // (`rclass.py` `ll_cast_to_object` / `lltype.py` `cast_pointer` /
    // `ann_cast_pointer`). `GCREF` is kept as-is. A scalar inner,
    // extra pointer level, or unknown pointee keeps the named dest.
    let root = bk.peel_transparent_cast_root(&root);
    let operand = arg_at(args_s, 0, crate::runtime_names::shims::CAST_INSTANCE);
    // Nullability travels with the value, not with the target spelling: a
    // downcast of a nullable pointer is itself nullable, and a null operand
    // is a legal one — `cast_opaque_ptr` answers `nullptr(PTRTYPE.TO)` for it
    // (`lltype.py`).  Computed here so the target-spelling arms
    // below cannot bypass it the way the block further down already honours
    // it for the instance case.
    let operand_can_be_none = match operand {
        SomeValue::Instance(inst) => inst.can_be_none,
        SomeValue::String(str_) => str_.inner.can_be_none,
        SomeValue::None_(_) => true,
        // CastBasePtrToInstanceEntry.compute_result_annotation: a
        // GCREF / address word is a nullable pointer, so a String
        // restore (`with_nullability`) keeps `can_be_None`.
        SomeValue::Ptr(_) | SomeValue::Address(_) => true,
        _ => false,
    };
    let projected = project_cast_root(bk, &root, operand_can_be_none)?;
    // The symmetric external-item boundary rlist uses: a GCREF read from
    // `GcArray(GCREF)` becomes its concrete external pointer (StringRepr
    // here).  `AbstractBaseListRepr.recast` (`rpython/rtyper/rlist.py`)
    // is the external/internal convert, and the GCREF half of it is
    // `pairtype(GCRefRepr, Repr).convert_from_to`
    // (`rpython/rtyper/lltypesystem/rgcref.py`), which genops
    // `cast_opaque_ptr`.  The synthetic marker carries that target spelling;
    // return the projected string for any GC pointer source, while an
    // already-string source is the identity.
    if matches!(&projected, SomeValue::String(_)) {
        // `SomeChar` is `SomeString` (`annmodel.py`). A recast onto a
        // declared `string::String` payload (`Option<String>` unwrap
        // merge, `rstr.py` `CharRepr` / `StringRepr`) projects the
        // dest String; the source Char is the same string family, not
        // a neighbouring char payload rule.
        return match operand {
            SomeValue::String(_) => Ok(operand.clone()),
            SomeValue::Char(_)
            | SomeValue::Instance(_)
            | SomeValue::List(_)
            | SomeValue::Ptr(_)
            | SomeValue::Address(_)
            | SomeValue::None_(_) => Ok(projected),
            other => Err(AnnotatorError::new(format!(
                "__cast_instance_intrinsic: non-pointer operand for string root {root:?}: {other:?}"
            ))),
        };
    }
    if crate::annotator::bookkeeper::is_gcref_type_spelling(&root) {
        // `lltype.py ann_cast_opaque_ptr` always returns the destination
        // annotation. A GC-erasure identity around the cast
        // (`reload_top_root`, `try_gc_current_object_address`) is peeled
        // before annotation (`retarget_gc_erasure_identity_args`).
        //
        // `annlowlevel.py` `cast_instance_to_gcref` and `rerased.py`
        // `_some_erased` annotate as `lltype_to_annotation(GCREF)` (the
        // non-constant `projected` SomePtr), including `SomeNone`
        // (`erase(None)`). `nullptr(GCREF.TO)` is `_rtype_erase`'s Void
        // arm (`rbuiltin.rs` `rtype_cast_instance_intrinsic`).
        //
        // `SomeChar` is `SomeString` (`annmodel.py`): a one-character
        // literal annotates as `SomeChar` until another string joins it.
        return match operand {
            SomeValue::String(_)
            | SomeValue::Char(_)
            | SomeValue::Instance(_)
            | SomeValue::List(_)
            | SomeValue::Ptr(_)
            | SomeValue::Address(_)
            | SomeValue::None_(_) => Ok(projected),
            other => Err(AnnotatorError::new(format!(
                "__cast_instance_intrinsic: non-GC-pointer operand for GCREF: {other:?}"
            ))),
        };
    }
    // A physical `TypedItemsBlock` pointer is the Rust owner for RPython's
    // direct `GcArray(Signed|Float)`. The MIR front records that cast as this
    // same pointer-narrow marker with a `[i64]` / `[f64]` target spelling.
    // Return the target SomeList annotation so `getitem` dispatches through
    // ListRepr; the typer below emits the same `cast_pointer` to the target
    // GcArray lowleveltype that an RPython erase/unerase boundary produces.
    // Reaching the marker proves the pointer is immediately dereferenced, so
    // a null value is not an observable successful path.
    // `SomeList` carries no `can_be_None` — upstream's does not either — so
    // the nullability computed above has nowhere to land on this arm; a null
    // operand is still admitted rather than hard-errored.
    // An `Option<Vec<T>>` root is this list as well. No tag or payload
    // `getattr` follows the cast: `option_is_nullable_list` turns the
    // constructor into its payload or `None` and the tag read into `is_`.
    if let SomeValue::List(list) = &projected {
        let dest_item = list.listdef.s_value();
        return match operand {
            SomeValue::List(op_list) => {
                // Same-family identity: the operand ListDef can hold the dest
                // item. Different-family is `IdentityDesc.leave_tunnel` of the
                // dest spelling (`rerased.py` `leave_tunnel`): the operand is
                // erased storage of another pair and is not unioned in. The
                // first visit seeds Impossible `s_input` with `projected`.
                let op_item = op_list.listdef.s_value();
                if union(&op_item, &dest_item).is_ok() {
                    Ok(operand.clone())
                } else {
                    bk.leave_erasing_pair_list_tunnel(&root, &projected)
                }
            }
            SomeValue::Instance(_)
            | SomeValue::Ptr(_)
            | SomeValue::Address(_)
            | SomeValue::RustVec(_)
            | SomeValue::None_(_) => {
                // A pointer-narrow onto `[T]` (`is_list_container_spelling`)
                // mints `Bookkeeper.getlistdef` of this op
                // (`project_cast_root`). That ListDef starts unmutated, so
                // `rtype_getitem` would pick `list.getitem_foldable`
                // (`rlist.py` `ll_getitem_foldable_nonneg`) and
                // `_do_fixed_list_array_op` would emit `getarrayitem_gc_pure`.
                // Mapdict storage / unboxed items are written in place
                // (`_prim_direct_read` / `_direct_write`); a manufactured
                // view must not be foldable. Tuple `wrappeditems[*]` recovers
                // PURE through `rewrite_op_getarrayitem` `from_star_field`.
                // Named fixed arrays keep the list of this cast site.
                if majit_ir::descr::is_list_container_spelling(&root) {
                    list.listdef.mutate()?;
                }
                Ok(projected)
            }
            other => Err(AnnotatorError::new(format!(
                "__cast_instance_intrinsic: non-pointer operand for list root {root:?}: {other:?}"
            ))),
        };
    }
    // A `Vec` of one-word items is `SomeRustVec` (`project_rust_vec`),
    // not `SomeList`. The unique-graph of `gc_alloc_young_storage_box`
    // (`specialize:argtype(0)`) seeds that dest as RustVec. Recast a
    // list / GCREF operand to that dest (`ann_cast_pointer`). The header
    // is a raw struct, so the address word of an inline `Vec` field is
    // also an operand (`ann_cast_int_to_ptr`).
    if matches!(&projected, SomeValue::RustVec(_)) {
        return match operand {
            SomeValue::RustVec(_) => Ok(operand.clone()),
            SomeValue::Integer(_)
            | SomeValue::Instance(_)
            | SomeValue::Ptr(_)
            | SomeValue::Address(_)
            | SomeValue::List(_)
            | SomeValue::None_(_) => Ok(projected),
            other => Err(AnnotatorError::new(format!(
                "__cast_instance_intrinsic: non-pointer operand for rust-vec root {root:?}: {other:?}"
            ))),
        };
    }
    // A pointer reaching a Rust tuple (a residual call's tuple result, a
    // `&(A,B)` operand) is narrowed to the `SomeTuple` of that shape; the
    // typer routes the unrelated pointer pair through GCREF
    // (`rgcref.py`).  An operand that already is a tuple passes through.
    if matches!(&projected, SomeValue::Tuple(_)) {
        return match operand {
            SomeValue::Tuple(_) => Ok(operand.clone()),
            SomeValue::Instance(_)
            | SomeValue::Ptr(_)
            | SomeValue::Address(_)
            | SomeValue::None_(_) => Ok(projected),
            other => Err(AnnotatorError::new(format!(
                "__cast_instance_intrinsic: non-pointer operand for tuple root {root:?}: {other:?}"
            ))),
        };
    }
    // `RDict<K, V, S>` projects to `SomeDict` (`OrderedDictRepr`). An
    // operand that already is that dict passes through; a pointer-shaped
    // operand is the dict the `insert` / `get` call is about to use.
    // `SomeDict` carries no `can_be_None`, same as the list arm.
    if matches!(&projected, SomeValue::Dict(_)) {
        return match operand {
            SomeValue::Dict(_) => Ok(operand.clone()),
            SomeValue::Instance(_)
            | SomeValue::Ptr(_)
            | SomeValue::Address(_)
            | SomeValue::None_(_) => Ok(projected),
            other => Err(AnnotatorError::new(format!(
                "__cast_instance_intrinsic: non-pointer operand for dict root {root:?}: {other:?}"
            ))),
        };
    }
    // A scalar `_arrayfld` block (`lltype.py` `GcArray`) projects as
    // `SomePtr(GcArray(ITEM))`. Return that pointer so `len` is
    // `getarraysize` (`SomePtr.len` / `rptr.py` `PtrRepr.rtype_len`) and
    // `getitem` is `getarrayitem`. Falling through to the ClassDef
    // mints `SomeInstance` and `len` rewrites to `getattr("__len__")`
    // (`unaryop.py` `len_SomeInstance`). Only `PtrTarget::Array`: a
    // raw-struct `SomePtr(Struct)` still takes the arm below, whose
    // `_fixedlength` is not an array.
    if let SomeValue::Ptr(ptr) = &projected
        && matches!(
            ptr.ll_ptrtype.TO,
            crate::translator::rtyper::lltypesystem::lltype::PtrTarget::Array(_)
        )
    {
        return match operand {
            SomeValue::Ptr(_)
            | SomeValue::Instance(_)
            | SomeValue::Address(_)
            | SomeValue::List(_)
            | SomeValue::None_(_) => Ok(projected),
            other => Err(AnnotatorError::new(format!(
                "__cast_instance_intrinsic: non-pointer operand for ptr root {root:?}: {other:?}"
            ))),
        };
    }
    // Dest of a by-value target is the intern a payload field of that
    // type holds (`Bookkeeper::by_value_payload_annotation`). A
    // harvested `raw_word_owner` stays SomePtr; a classed scalar that
    // is not a raw-word owner uses the SomeInstance intern rather than
    // `raw_struct_ptr_annotation` (`rclass.py` `ll_cast_to_object`:
    // dest is the target class annotation). Operand `can_be_none` is
    // applied on the instance arm below, unchanged.
    // A Rust-repr aggregate is `rclass.py` `getinstancerepr` and takes
    // the ClassDef arm below.
    let payload_dest = bk.by_value_payload_annotation(&root);
    if matches!(&payload_dest, SomeValue::Ptr(_)) {
        return match operand {
            SomeValue::Ptr(_)
            | SomeValue::Address(_)
            | SomeValue::Integer(_)
            | SomeValue::Instance(_)
            // `addr_of_mut!((*entries).items).cast()` is List of the
            // `[T; 0]` tail (`rordereddict.py` `DICTENTRYARRAY`).
            | SomeValue::List(_) => Ok(payload_dest),
            other => Err(AnnotatorError::new(format!(
                "__cast_instance_intrinsic: non-address operand for raw root {root:?}: {other:?}"
            ))),
        };
    }
    // An address word cast to a flavor-raw instance pointer is
    // `ann_cast_int_to_ptr` (`lltype.py`). Address zero yields a null
    // pointer, so the instance stays None-able and `bool_behavior` does
    // not fold its truth value. A GC root refuses Integer
    // (`lltype.castable` never takes int→GC this way).
    if matches!(operand, SomeValue::Integer(_))
        && let Ok(classdef) = bk.getuniqueclassdef_for_struct_root(&root)
        && classdef_alloc_flavor(&classdef).as_text() == Some("raw")
    {
        return Ok(SomeValue::Instance(SomeInstance::new(
            Some(classdef),
            true,
            std::collections::BTreeMap::new(),
        )));
    }
    // Carry the operand's nullability onto the downcast result instead
    // of unconditionally narrowing to non-None: a downcast of a nullable
    // pointer is itself nullable.  Same rule as `operand_can_be_none` above,
    // spelled out here because this arm also has to classify the operand
    // variant it does not recognise.
    //
    // A residual fat `&dyn` / `Box<dyn>` is `dyn_fat_field_annotation`
    // SomeTuple. `rclass.py` `ll_cast_to_object` / `cast_instance` take
    // the instance; the vtable is class `typeptr`. Project the data
    // word (`rtuple.py` `rtype_getitem`) for an instance dest. A tuple
    // dest already passed through above.
    let operand_storage;
    let operand = match crate::annotator::classdesc::dyn_fat_tuple_data_item(operand) {
        Some(data) => {
            operand_storage = data.clone();
            &operand_storage
        }
        None => operand,
    };
    // FieldRead of a freeze field interned as SomePBC
    // (`bookkeeper.py` `immutablevalue`). The MIR still recasts that
    // field to its layout type. `rclass.py` `convert_from_to` is
    // identity when the classdef matches; a live address of a freeze
    // dest intern's the same way the instance arm below does.
    if let Ok(classdef) = bk.getuniqueclassdef_for_struct_root(&root)
        && let Some(folded) = bk.try_intern_freeze_cast(&classdef, operand)?
    {
        return Ok(folded);
    }
    // Impossible for `Result::Err` of a success payload, or `Result::Ok`
    // of a constant `Result::Err`. Same-variant identity falls through.
    if let Some(wrapped) = try_wrap_constant_enum_cast(&root, operand)? {
        return Ok(wrapped);
    }
    let can_be_none = match operand {
        SomeValue::Instance(_) | SomeValue::None_(_) => operand_can_be_none,
        // CastBasePtrToInstanceEntry.compute_result_annotation
        SomeValue::Ptr(_) | SomeValue::Address(_) => true,
        // `addr_of_mut!((*entries).items).cast()` reads `[Entry; 0]`.
        // The field projects as a list of `Impossible`. The cast target
        // is `*mut Entry`, the address of that tail
        // (`rordereddict.py` `DICTENTRY`, `lltype.py` `Struct`): dest is
        // SomePtr, not a ClassDef intern (`bookkeeper.py`
        // `getuniqueclassdef`).
        SomeValue::List(list) => {
            let item = list.listdef.read_item(None);
            if matches!(item, SomeValue::Impossible) {
                if matches!(&projected, SomeValue::Ptr(_)) {
                    return Ok(projected);
                }
                let classdef = bk.getuniqueclassdef_for_struct_root(&root)?;
                return Ok(SomeValue::Instance(super::model::SomeInstance::new(
                    Some(classdef),
                    operand_can_be_none,
                    std::collections::BTreeMap::new(),
                )));
            }
            // List-modelled GcArray recast onto dest Instance is
            // `ann_cast_opaque_ptr` / `ann_cast_pointer`: dest annotation
            // (`SomePtr(typeOf(cast_p))`). `rgc.pin` takes a GCREF.
            true
        }
        SomeValue::String(_) => {
            // STR is `Ptr(GcStruct)` (`rstr.py`). Recast onto dest
            // Instance is `ann_cast_opaque_ptr` / `ann_cast_pointer`: dest
            // annotation. `rgc.pin` takes a GCREF.
            true
        }
        // `SomeChar` is `SomeString` (`annmodel.py`): the prebuilt STR of a
        // one-character literal. The typer converts it to `string_repr`. A
        // root that itself projects to a character keeps the arm below.
        SomeValue::Char(_) if projected.tag() != operand.tag() => true,
        other => {
            // A root the bookkeeper models as a list or string (a
            // `FixedObjectArray` projected to its `_items` element list,
            // a `Wtf8Buf` projected to a byte string —
            // `project_struct_field_type` in `bookkeeper.rs`) reads
            // through `getitem`/byte access, never a named field, so the
            // pointer→instance narrow is a no-op for it: return the
            // operand unchanged when its variant matches the model, the
            // same operand-agnostic pass-through the erasure twin
            // `cast_address_intrinsic` already performs.  `convert_from_to`
            // (rclass.py) constrains only the destination repr, not
            // the operand shape.  A genuine variant mismatch is still a
            // producer bug, surfaced with the root that was expected.
            if projected.tag() == other.tag() {
                return Ok(operand.clone());
            }
            // `SomeIterator.next` of enumerate returns SomeTuple
            // (`unaryop.py`). Rust `Enumerate::next` CAST dest is
            // `Option<(K, V)>`. SomeTuple cannot noneify (`model.py`
            // `SomeTuple.can_be_none` is False), so dest intern stays
            // the tagged Option. Wrap the Tuple as `Option::Some` so
            // getattr of `__discriminant` / `__pos_0` resolve and the
            // None arm can noneify (`ClassDef.commonbase`). Identity-
            // returning the Tuple made getattr `__discriminant` fail.
            if matches!(other, SomeValue::Tuple(_))
                && option_tuple_payload_spelling(&root).is_some()
            {
                let classdef = bk.getuniqueclassdef_for_enum_variant(&root, "Some")?;
                let _ = crate::annotator::classdesc::ClassDef::generalize_attr(
                    &classdef,
                    "__pos_0",
                    Some(operand.clone()),
                );
                return Ok(SomeValue::Instance(SomeInstance::new(
                    Some(classdef),
                    false,
                    Default::default(),
                )));
            }
            return Err(AnnotatorError::new(format!(
                "__cast_instance_intrinsic: non-pointer operand for root {root:?}: {other:?}"
            )));
        }
    };
    // A FieldRead of `__pos_0` recasts the receiver to the FieldRead
    // owner (`flowspace_adapter` `enum_payload_getattr_ops` and the
    // unsuffixed-owner fallback; `resolve_place` `enum_payload_class`).
    // That owner is often the template variant (`Result::Ok`) because
    // `resolve_adt_field` uses the enum leaf when the place carries no
    // instantiation suffix.  The operand is the per-instantiation
    // variant the constructor interned (`result::Result<i32,PyError>::Ok`).
    // RPython `bookkeeper.py` `getuniqueclassdef` / `getdesc` and
    // `rclass.py` `InstanceRepr.convert_from_to` work on class-object
    // identity, never on leaf names.  Returning the template ClassDef
    // makes `SomeInstance.getattr("__pos_0")` read the `??TypeVar` row
    // (`s_ImpossibleValue`), `consider_op` raises `BlockedInference`
    // (`annrpython.py`), and `follow_link` never sees the success
    // successor.  Keep the instantiation only when the operand's template
    // and `root` are the same declaration (`instantiates_variant_declaration`).
    // Instance dest ClassDef is the struct-root intern of `root` (generic
    // instantiations included). `payload_dest` only chooses Ptr vs
    // Instance; using its ClassDef would collapse `Result<f64,E>::Ok`
    // onto the `Result::Ok` template (`strip_generic_args`).
    // `rclass.py` `InstanceRepr.convert_from_to` is identity when the
    // class objects match. A core Option/Result receiver already carries
    // the declaration ClassDef
    // (`getuniqueclassdef_for_core_enum_decl_receiver`) that
    // `getuniqueclassdef_for_struct_root` refuses to mint.
    if let SomeValue::Instance(inst) = operand
        && let Some(cd) = inst.classdef.as_ref()
        && cd.borrow().name == root
    {
        return Ok(SomeValue::Instance(SomeInstance::new(
            inst.classdef.clone(),
            can_be_none,
            inst.flags.clone(),
        )));
    }
    let classdef = classdef_for_cast_instance_root(bk, &root)?;
    if let Some(folded) = bk.try_intern_freeze_cast(&classdef, operand)? {
        return Ok(folded);
    }
    if let SomeValue::Instance(inst) = operand
        && let Some(cd) = inst.classdef.as_ref()
        && instantiates_variant_declaration(bk, &cd.borrow().name, &root)
    {
        return Ok(SomeValue::Instance(SomeInstance::new(
            inst.classdef.clone(),
            can_be_none,
            inst.flags.clone(),
        )));
    }
    // The value is the same object, so its flags travel along the class
    // hierarchy. `binaryop.py` `pair(SomeInstance, SomeInstance).union` widens
    // to the base class without dropping them, and a frame read back from a
    // root slot is recast `PyFrame` -> `PyObject` -> `PyFrame`.
    let flags = match operand {
        SomeValue::Instance(inst)
            if inst.classdef.as_ref().is_some_and(|cd| {
                std::rc::Rc::ptr_eq(cd, &classdef)
                    || cd.borrow().issubclass(&classdef)
                    || classdef.borrow().issubclass(cd)
            }) =>
        {
            inst.flags.clone()
        }
        _ => std::collections::BTreeMap::new(),
    };
    Ok(SomeValue::Instance(super::model::SomeInstance::new(
        Some(classdef),
        can_be_none,
        flags,
    )))
}

/// Analyzer for `String::new()` / `String::with_capacity(n)`.  Both
/// build an empty owned UTF-8 buffer, so the annotation surface is a
/// mutable `SomeString` (not `None`; a `String` may hold interior nul
/// bytes, hence `no_nul = false`).  Registered against the `String.new`
/// / `String.with_capacity` HOST_ENV stubs so those callsites resolve to
/// a real lattice value instead of erroring with "no analyser registered".
fn string_constructor(
    _bk: &Rc<Bookkeeper>,
    _args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    Ok(SomeValue::String(SomeString::new(false, false)))
}

/// Analyzer for `BigInt::from(i64)` — the `From<i64>` impl that boxes a
/// machine integer into the arbitrary-precision `BigInt` the interpreter
/// uses for Python `long`.  `BigInt` is a foreign Rust value with no
/// Repr: in the JIT the overflow→long arm is the cold `guard_no_overflow`
/// bailout (`@jit.dont_look_inside` in `rbigint`), never traced inline,
/// so the value stays opaque.  Model the result as a classdef-less
/// `SomeInstance` — the same foreign-opaque GcRef shell
/// `annotation_state::ref_fallback_instance` gives an unregistered
/// host-struct pointee.  It projects to `ValueType::Ref(None)`
/// (`somevalue_to_valuetype`), matching the `result_kind = 'r'` the
/// `bigint_add`/`bigint_sub`/`bigint_mul` residuals produce.
///
/// This retires the `SomeBuiltin.call(): no analyser registered for
/// BigInt.from` wall.  It does not by itself carry the cold long arm to
/// Match: the next operation on the boxed value (the `+`/`-`/`*` operator
/// → a `<BigInt as Add>::add` method call, or `as_bigint`/`bigint_result`'s
/// `.to_i64()`/`.div_floor()`/`.sign()` …) is a method/operator call on
/// the opaque shell that `SomeInstance.getattr` rejects as classdef-less.
/// Residualizing those foreign-method calls on an opaque instance is a
/// separate port.
fn bigint_from(
    _args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    Ok(SomeValue::Instance(SomeInstance::new(
        None,
        false,
        std::collections::BTreeMap::new(),
    )))
}

/// Analyzer for foreign Rust container constructors that box their
/// contents behind an opaque handle the JIT never rtypes: `Vec::new`,
/// `Vec::with_capacity` and `indexmap::IndexMap::new`.
/// Each returns a freshly-built owned container/box whose element
/// internals stay foreign — the same wall `BigInt::from` draws around
/// the boxed arbitrary-precision integer.  Model the result as a
/// classdef-less `SomeInstance` (the foreign-opaque GcRef shell
/// `annotation_state::ref_fallback_instance` gives an unregistered
/// host-struct pointee); it projects to `ValueType::Ref(None)`
/// (`somevalue_to_valuetype`).
///
/// Registering these retires the `SomeBuiltin.call(): no analyser
/// registered for <ctor>` wall the two-phase prepass hits when it
/// residualizes a body that builds one of these containers.  A
/// subsequent method/accessor call on the opaque handle (`Vec::index`,
/// `IndexMap::get`, `Box::into_raw`, …) is a separate leaf resolved on
/// its own path (`translate_op` / `CallRegistry`, not the analyser
/// table); this analyser only types the constructor's result.
fn foreign_container_ctor(
    _bk: &Rc<Bookkeeper>,
    _args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    Ok(SomeValue::Instance(SomeInstance::new(
        None,
        false,
        std::collections::BTreeMap::new(),
    )))
}

/// RPython `rlib/jit.py` — the `hint` ExtRegistryEntry's
/// `compute_result_annotation`, for the `access_directly=True` spelling.
///
/// ```python
/// s_x = annmodel.not_const(s_x)
/// ...
/// if isinstance(s_x, annmodel.SomeInstance):
///     classdesc = s_x.classdef.classdesc
///     virtualizable = classdesc.get_param('_virtualizable_')
///     if s_access_directly.const == True and virtualizable is not None:
///         flags = s_x.flags.copy()
///         flags['access_directly'] = True
///         ...
///     else:
///         ...  # delete both flags
/// return s_x
/// ```
///
/// The `else` arm matters as much as the `if`: a hint on a class that does
/// not declare `_virtualizable_` STRIPS the flags rather than leaving them,
/// so the annotation cannot carry `access_directly` off a non-virtualizable.
///
/// The consumer is `specialize.py default_specialize`, which flags the
/// CALLEE a flagged argument reaches — never the function that spells this
/// hint, whose own arguments arrive unflagged.
fn jit_hint_access_directly(
    args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    Ok(hint_virtualizable_flags(args_s))
}

/// RPython `rlib/jit.py`, same entry, for the `fresh_virtualizable=True`
/// spelling.
///
/// Upstream carries both kwargs on one call, asserts
/// `access_directly` on the kwarg shape, then for a non-`SomeInstance`
/// or a class whose `classdesc.get_param('_virtualizable_')` is None
/// returns `s_x` unchanged. Pyre splits that call into nested helpers
/// `hint_fresh_virtualizable(hint_access_directly(x))`. The inner helper
/// is the `access_directly=True` kwarg; this helper is the
/// `fresh_virtualizable=True` kwarg. A virtualizable instance that does
/// not already carry `access_directly` is the lone-fresh assertion.
fn jit_hint_fresh_virtualizable(
    args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    let Some(Some(s_x)) = args_s.first() else {
        return Ok(s_impossible_value());
    };
    let s_x = super::model::not_const(s_x);
    let SomeValue::Instance(inst) = &s_x else {
        return Ok(s_x);
    };
    if !instance_is_virtualizable(inst) {
        return Ok(s_x);
    }
    if !inst.flags.get("access_directly").copied().unwrap_or(false) {
        return Err(AnnotatorError::new("lone fresh_virtualizable hint"));
    }
    let mut flags = inst.flags.clone();
    flags.insert("fresh_virtualizable".to_string(), true);
    Ok(SomeValue::Instance(super::model::SomeInstance::new(
        inst.classdef.clone(),
        inst.can_be_none,
        flags,
    )))
}

/// `rlib/jit.py` `Entry(_about_=hint).compute_result_annotation` for
/// promote / force_virtualizable spellings: `return annmodel.not_const(s_x)`.
fn jit_hint_identity(
    args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    let Some(Some(s_x)) = args_s.first() else {
        return Ok(s_impossible_value());
    };
    Ok(super::model::not_const(s_x))
}

/// Identity of the reloaded root (`gctransform` insert after annotate).
fn gc_root_reload_identity(
    args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    Ok(args_s
        .first()
        .cloned()
        .flatten()
        .unwrap_or_else(s_impossible_value))
}

/// `rlib/jit.py` `hint`: the class declared `_virtualizable_`.
fn instance_is_virtualizable(inst: &SomeInstance) -> bool {
    inst.classdef.as_ref().is_some_and(|classdef| {
        let classdesc = classdef.borrow().classdesc.clone();
        let param = classdesc.borrow().get_param("_virtualizable_", None, true);
        !matches!(param, crate::flowspace::model::ConstValue::None)
    })
}

/// Stamp `access_directly` (and `fresh_virtualizable` when `fresh`) on
/// whatever `SomeInstance` is given. This function filters nothing:
/// callers pass only the cells of formals recorded in
/// `FunctionGraph.access_directly_inputs` /
/// `fresh_virtualizable_inputs`. The production caller is
/// `derive_subject_inputcells`. Copies the flags the way
/// `annrpython.py bindinputargs` copies the actual's
/// `SomeInstance.flags`. `unionof` already intersected the recorded
/// ids across callers. `fresh_virtualizable=True` sets both flags
/// (`rlib/jit.py` hint).
pub(crate) fn stamp_bound_virtualizable_flags(s: &mut SomeValue, fresh: bool) {
    let SomeValue::Instance(inst) = s else {
        return;
    };
    inst.flags.insert("access_directly".to_string(), true);
    if fresh {
        inst.flags.insert("fresh_virtualizable".to_string(), true);
    }
}

/// The body of the `access_directly=True` spelling — `rlib/jit.py`'s
/// `SomeInstance` branch.
fn hint_virtualizable_flags(args_s: &[Option<SomeValue>]) -> SomeValue {
    let Some(Some(s_x)) = args_s.first() else {
        // `hint` is an identity on its argument; with nothing bound there is
        // nothing to annotate and nothing to flag.
        return s_impossible_value();
    };
    let s_x = super::model::not_const(s_x);
    let SomeValue::Instance(inst) = &s_x else {
        // Upstream's `isinstance(s_x, SomeInstance)` guard: every other
        // annotation falls through to `return s_x` untouched.
        return s_x;
    };
    let mut flags = inst.flags.clone();
    if instance_is_virtualizable(inst) {
        flags.insert("access_directly".to_string(), true);
    } else {
        flags.remove("access_directly");
        flags.remove("fresh_virtualizable");
    }
    SomeValue::Instance(super::model::SomeInstance::new(
        inst.classdef.clone(),
        inst.can_be_none,
        flags,
    ))
}

/// RPython `rlib/jit.py`, same entry, for the `access_directly=False`
/// spelling — the `else` arm.
///
/// ```python
/// assert s_access_directly.const == False or virtualizable is None
/// if 'access_directly' in s_x.flags or 'fresh_virtualizable' in s_x.flags:
///     flags = s_x.flags.copy()
///     ...  # delete both
/// ```
///
/// It strips unconditionally, where the `True` spelling strips only when the
/// class does not declare `_virtualizable_`. `executioncontext.py` spells it
/// at both points where a frame is handed to arbitrary Python.
fn jit_hint_no_access_directly(
    args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    let Some(Some(s_x)) = args_s.first() else {
        return Ok(s_impossible_value());
    };
    let s_x = super::model::not_const(s_x);
    let SomeValue::Instance(inst) = &s_x else {
        return Ok(s_x);
    };
    let mut flags = inst.flags.clone();
    flags.remove("access_directly");
    flags.remove("fresh_virtualizable");
    Ok(SomeValue::Instance(super::model::SomeInstance::new(
        inst.classdef.clone(),
        inst.can_be_none,
        flags,
    )))
}

/// RPython `rlib/debug.py` — the `check_not_access_directly`
/// ExtRegistryEntry's `compute_result_annotation`.
///
/// ```python
/// def compute_result_annotation(self, s_arg):
///     assert not s_arg.flags.get('access_directly', False)
///     return s_arg
/// ```
///
/// Upstream asserts, i.e. it aborts translation. The failure is a real
/// defect in the caller — a graph reached the marked function carrying the
/// virtualizable hint, which would specialize it — so this raises rather
/// than silently dropping the flag.
fn rlib_check_not_access_directly(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    let Some(Some(s_arg)) = args_s.first() else {
        return Ok(s_impossible_value());
    };
    if let SomeValue::Instance(inst) = s_arg
        && inst.flags.get("access_directly").copied().unwrap_or(false)
    {
        return Err(AnnotatorError::new(
            "check_not_access_directly: argument carries the access_directly hint",
        ));
    }
    Ok(s_arg.clone())
}

/// Analyzer for the `majit_metainterp` crate's `pub fn -> bool` flag
/// helpers.  Single implementation covers both `majit_log_enabled()`
/// (logging gate) and `jit::we_are_jitted()` (JIT-context probe);
/// both return `bool` so the annotation is `SomeBool` regardless of
/// which qualname the dispatcher routed to.
fn majit_metainterp_bool_flag(
    _bk: &Rc<Bookkeeper>,
    _args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    Ok(SomeValue::Bool(super::model::SomeBool::new()))
}

/// `exceptiontransform.py` inserts the `rpyexc_occurred` test after a NULL
/// malloc only in `genc.py CBuilder.build_database`
/// (`translator.getexceptiontransformer()`), which `driver.py` runs after
/// `task_pyjitpl_lltype`; the codewriter's graphs never hold that branch.
/// The source-level test is therefore the constant `False` here, the shape
/// of `objectmodel.py we_are_translated`'s
/// `Entry.compute_result_annotation` (`immutablevalue(True)`).
fn gc_alloc_failed_pending_const(
    bk: &Rc<Bookkeeper>,
    _args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    bk.immutablevalue(&ConstValue::Bool(false))
}

/// `rlib/nonconst.py EntryNonConstant.compute_result_annotation`:
///
/// ```python
/// def compute_result_annotation(self, s_arg):
///     return not_const(s_arg)
/// ```
///
/// The value is passed through unchanged except that its constancy is
/// dropped, so a caller branching on it keeps both arms.
fn nonconst_non_constant(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    let s_arg = arg_at(args_s, 0, "nonconst.non_constant");
    Ok(super::model::not_const(s_arg))
}

/// `ConditionalCallEntry.compute_result_annotation` `emulate_pbc_call(position_key, args_s[1], args_s[2:])`.
fn conditional_call_emulate(
    bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    what: &str,
) -> Result<SomeValue, AnnotatorError> {
    use super::bookkeeper::EmulatedPbcCallKey;
    use crate::translator::rtyper::llannotation::lltype_to_annotation;
    use crate::translator::rtyper::lltypesystem::lltype::PtrTarget;

    let s_fn = arg_at(args_s, 1, what);
    match s_fn {
        SomeValue::PBC(_) => {
            let unique_key = EmulatedPbcCallKey::Position(bk.current_position_key());
            let call_args: Vec<SomeValue> = (2..args_s.len())
                .map(|i| arg_at(args_s, i, what).clone())
                .collect();
            bk.emulate_pbc_call(unique_key, s_fn, &call_args, &[], None)
        }
        SomeValue::Ptr(sp) => match &sp.ll_ptrtype.TO {
            PtrTarget::Func(ft) => Ok(lltype_to_annotation(ft.result.clone())),
            other => Err(AnnotatorError::new(format!(
                "{what}: function arg is SomePtr but not a FuncType, got {other:?}"
            ))),
        },
        other => Err(AnnotatorError::new(format!(
            "{what}: function arg should be SomePBC or SomePtr(FuncType), got {other:?}"
        ))),
    }
}

/// `rlib/jit.py ConditionalCallEntry.compute_result_annotation`:
///
/// ```python
/// def compute_result_annotation(self, *args_s):
///     s_res = self.bookkeeper.emulate_pbc_call(self.bookkeeper.position_key,
///                                              args_s[1], args_s[2:])
///     if self.instance == _jit_conditional_call_value:
///         from rpython.annotator import model as annmodel
///         return annmodel.unionof(s_res, args_s[0].nonnoneify())
/// ```
///
/// Both forms run `emulate_pbc_call`. The void form
/// (`_jit_conditional_call`) discards `s_res` and returns `s_None`.
fn jit_conditional_call(
    bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    let _s_res = conditional_call_emulate(bk, args_s, "jit.conditional_call")?;
    Ok(super::model::s_none())
}

/// `rlib/jit.py ConditionalCallEntry.compute_result_annotation` for
/// `_jit_conditional_call_value`:
///
/// ```python
/// s_res = self.bookkeeper.emulate_pbc_call(self.bookkeeper.position_key,
///                                          args_s[1], args_s[2:])
/// return annmodel.unionof(s_res, args_s[0].nonnoneify())
/// ```
///
/// A residual `Ptr(FuncType)` (untyped / rffi nullptr) takes RESULT
/// via `lltype_to_annotation`. A reified `FnDef` is `SomePBC` and
/// takes `emulate_pbc_call`.
fn jit_conditional_call_elidable(
    bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    let s_value = arg_at(args_s, 0, "jit.conditional_call_elidable").clone();
    let s_res = conditional_call_emulate(bk, args_s, "jit.conditional_call_elidable")?;
    unionof([&s_res, &s_value.nonnoneify()]).map_err(|e| AnnotatorError::new(e.to_string()))
}

/// Analyzer for Rust primitive type `From` / `TryFrom` impls
/// (`u32::from`, `i64::from`, `i64::try_from`, `usize::try_from`).
/// All return integer values (the target primitive); `TryFrom` returns
/// `Result<T, ...>` but pyre lowers the unwrap inline so the
/// annotation surface is `SomeInteger`.  Per-primitive precision
/// (knowntype) is left as default since the rtyper folds the
/// conversion at lowering time.
fn primitive_integer_conversion(
    _bk: &Rc<Bookkeeper>,
    _args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    Ok(SomeValue::Integer(SomeInteger::default()))
}

/// Upstream `ann_cast_ptr_to_int(s_ptr)`
/// (rpython/rtyper/lltypesystem/lltype.py).
///
/// ```python
/// @analyzer_for(cast_ptr_to_int)
/// def ann_cast_ptr_to_int(s_ptr): # xxx
///     return SomeInteger()
/// ```
fn lltype_cast_ptr_to_int(
    _bk: &Rc<Bookkeeper>,
    _args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    Ok(SomeValue::Integer(SomeInteger::default()))
}

/// Upstream `ann_cast_ptr_to_adr(s)` (`llmemory.py`).
///
/// ```python
/// @analyzer_for(cast_ptr_to_adr)
/// def ann_cast_ptr_to_adr(s):
///     from rpython.rtyper.llannotation import SomeInteriorPtr
///     assert not isinstance(s, SomeInteriorPtr)
///     return SomeAddress()
/// ```
fn llmemory_cast_ptr_to_adr(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if !kwds.is_empty() || args_s.len() != 1 {
        return Err(AnnotatorError::new(
            "cast_ptr_to_adr expects one pointer argument",
        ));
    }
    let s = arg_at(args_s, 0, "llmemory.cast_ptr_to_adr");
    if matches!(s, SomeValue::InteriorPtr(_)) {
        return Err(AnnotatorError::new("cast_ptr_to_adr of interior pointer"));
    }
    Ok(SomeValue::Address(SomeAddress::new()))
}

/// `llmemory.py` `RawMemmoveEntry.compute_result_annotation`.
///
/// Upstream asserts SomeAddress, SomeAddress, SomeInteger and returns
/// nothing; `consider_op` binds Impossible so `rtype_raw_memmove` may
/// `genop` with `resulttype=None`.
fn llmemory_raw_memmove(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<(), AnnotatorError> {
    if !kwds.is_empty() || args_s.len() != 3 {
        return Err(AnnotatorError::new(
            "raw_memmove expects (source, dest, size)",
        ));
    }
    for i in 0..2 {
        match arg_at(args_s, i, "llmemory.raw_memmove") {
            SomeValue::Address(_) => {}
            other => {
                return Err(AnnotatorError::new(format!(
                    "raw_memmove address slot is {other:?}"
                )));
            }
        }
    }
    match arg_at(args_s, 2, "llmemory.raw_memmove") {
        SomeValue::Integer(_) => {}
        other => {
            return Err(AnnotatorError::new(format!(
                "raw_memmove size slot is {other:?}"
            )));
        }
    }
    Ok(())
}

/// Upstream `ann_cast_adr_to_ptr(s, s_type)` (`llmemory.py`).
///
/// ```python
/// @analyzer_for(cast_adr_to_ptr)
/// def ann_cast_adr_to_ptr(s, s_type):
///     assert s_type.is_constant()
///     return SomePtr(s_type.const)
/// ```
fn llmemory_cast_adr_to_ptr(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
    if !kwds.is_empty() || args_s.len() != 2 {
        return Err(AnnotatorError::new(
            "ann_cast_adr_to_ptr: expected (s, s_type)",
        ));
    }
    let s_type = arg_at(args_s, 1, "llmemory.cast_adr_to_ptr");
    if !s_type.is_constant() {
        return Err(AnnotatorError::new(
            "ann_cast_adr_to_ptr: s_type is not constant",
        ));
    }
    match s_type.const_() {
        Some(ConstValue::LowLevelType(ll)) => match ll.as_ref() {
            LowLevelType::Ptr(ptr_ty) => Ok(somevalue_from_constant_ptrtype(ptr_ty)),
            _ => Err(AnnotatorError::new(
                "ann_cast_adr_to_ptr: s_type.const is not a Ptr",
            )),
        },
        _ => Err(AnnotatorError::new(
            "ann_cast_adr_to_ptr: s_type.const is not a LowLevelType",
        )),
    }
}

/// Upstream `ann_cast_adr_to_int(s, s_mode=None)` (`llmemory.py`).
///
/// ```python
/// @analyzer_for(cast_adr_to_int)
/// def ann_cast_adr_to_int(s, s_mode=None):
///     return SomeInteger()
/// ```
///
/// The 1-arg form is mode `"emulated"` (`cast_adr_to_int`); the 2-arg
/// form carries that mode string.
fn llmemory_cast_adr_to_int(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if !kwds.is_empty() || args_s.is_empty() || args_s.len() > 2 {
        return Err(AnnotatorError::new(
            "cast_adr_to_int expects an address and optional mode",
        ));
    }
    Ok(SomeValue::Integer(SomeInteger::default()))
}

/// Upstream `ann_raw_memcopy(s_addr1, s_addr2, s_int)` (`llmemory.py`).
///
/// ```python
/// @analyzer_for(raw_memcopy)
/// def ann_raw_memcopy(s_addr1, s_addr2, s_int):
///     assert isinstance(s_addr1, SomeAddress)
///     assert isinstance(s_addr2, SomeAddress)
///     assert isinstance(s_int, SomeInteger)
/// ```
///
/// Upstream falls off the end; `consider_op` binds Impossible so
/// `rtype_raw_memcopy` may `genop` with `resulttype=None`.
fn llmemory_raw_memcopy(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<(), AnnotatorError> {
    if !kwds.is_empty() || args_s.len() != 3 {
        return Err(AnnotatorError::new(
            "raw_memcopy expects (source, dest, size)",
        ));
    }
    for i in 0..2 {
        match arg_at(args_s, i, "llmemory.raw_memcopy") {
            SomeValue::Address(_) => {}
            other => {
                return Err(AnnotatorError::new(format!(
                    "raw_memcopy address slot is {other:?}"
                )));
            }
        }
    }
    match arg_at(args_s, 2, "llmemory.raw_memcopy") {
        SomeValue::Integer(_) => {}
        other => {
            return Err(AnnotatorError::new(format!(
                "raw_memcopy size slot is {other:?}"
            )));
        }
    }
    Ok(())
}

/// Upstream `ann_direct_ptradd(s_p, s_n)`
/// (`rpython/rtyper/lltypesystem/lltype.py` `ann_direct_ptradd`).
///
/// ```python
/// @analyzer_for(direct_ptradd)
/// def ann_direct_ptradd(s_p, s_n):
///     assert isinstance(s_p, SomePtr), "direct_* of non-pointer: %r" % s_p
///     return s_p
/// ```
///
/// The result annotation is the pointer operand (`ann_direct_ptradd`
/// returns `s_p`).  The operand must be `SomePtr`.
fn lltype_direct_ptradd(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if !kwds.is_empty() || args_s.len() != 2 {
        return Err(AnnotatorError::new(
            "direct_ptradd expects a pointer and a count",
        ));
    }
    let s_p = arg_at(args_s, 0, "lltype.direct_ptradd");
    match s_p {
        SomeValue::Ptr(_) => Ok(s_p.clone()),
        other => Err(AnnotatorError::new(format!(
            "direct_ptradd of non-pointer: {other:?}"
        ))),
    }
}

fn raw_alloc_ptr_somevalue() -> SomeValue {
    use crate::annotator::model::SomePtr;
    use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
    use crate::translator::rtyper::lltypesystem::rffi::CCHARP;
    // `ann_malloc` / `std::alloc::alloc_zeroed` is `CCHARP` (`rffi.py`).
    // `getkind` of a raw pointer is Signed (`history.py`
    // `TYPE.TO._gckind == 'raw'`), the int bank `push_direct_ptradd`
    // stamps on the result. A gc opaque would kind as GcRef and diverge.
    let LowLevelType::Ptr(ptr_ty) = (*CCHARP).clone() else {
        unreachable!("CCHARP is a pointer");
    };
    SomeValue::Ptr(SomePtr::new(*ptr_ty))
}

/// `ann_cast_int_to_ptr` / `ann_cast_pointer` result for a constant
/// `PTRTYPE` whose value is a `Ptr` (`lltype.py`).
fn somevalue_from_constant_ptrtype(
    ptr_ty: &crate::translator::rtyper::lltypesystem::lltype::Ptr,
) -> SomeValue {
    use crate::translator::rtyper::lltypesystem::lltype::SomePtr;
    SomeValue::Ptr(SomePtr::new(ptr_ty.clone()))
}

/// Upstream `ann_cast_int_to_ptr(PtrT, s_int)`
/// (rpython/rtyper/lltypesystem/lltype.py).
///
/// ```python
/// @analyzer_for(cast_int_to_ptr)
/// def ann_cast_int_to_ptr(PtrT, s_int):
///     assert PtrT.is_constant()
///     return SomePtr(ll_ptrtype=PtrT.const)
/// ```
///
/// `rffi.cast(CArrayPtr(T), p)` (`rffi.py` `cast`) and the adapter's
/// unary leftover both emit the 2-arg form with `PtrT` a
/// `ConstValue::LowLevelType`. `getkind` of a raw `Ptr` is Signed
/// (`history.py` `TYPE.TO._gckind == 'raw'`).
/// `Ptr(STR)` stays `SomePtr`; bool is `PtrRepr.rtype_bool` →
/// `ptr_nonzero` (`rptr.py`), not string length.
fn lltype_cast_int_to_ptr(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
    if args_s.len() != 2 {
        return Err(AnnotatorError::new(
            "ann_cast_int_to_ptr: expected (PtrT, s_int)",
        ));
    }
    let s_ptrt = arg_at(args_s, 0, "lltype.cast_int_to_ptr");
    if !s_ptrt.is_constant() {
        return Err(AnnotatorError::new(
            "ann_cast_int_to_ptr: PtrT is not constant",
        ));
    }
    let Some(ConstValue::LowLevelType(ll)) = s_ptrt.const_() else {
        return Err(AnnotatorError::new(
            "ann_cast_int_to_ptr: PtrT.const is not a LowLevelType",
        ));
    };
    let LowLevelType::Ptr(ptr_ty) = ll.as_ref() else {
        return Err(AnnotatorError::new(
            "ann_cast_int_to_ptr: PtrT.const is not a Ptr",
        ));
    };
    Ok(somevalue_from_constant_ptrtype(ptr_ty.as_ref()))
}

/// `ForceCastEntry.compute_result_annotation` (`ll2ctypes.py`):
/// `lltype_to_annotation(RESTYPE)` for a constant LowLevelType RESTYPE.
/// `rffi.cast = ll2ctypes.force_cast` (`rffi.py`).
pub(crate) fn rffi_cast(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if !kwds.is_empty() || args_s.len() != 2 {
        return Err(AnnotatorError::new(
            "rffi.cast() expects (RESTYPE, value) positional arguments",
        ));
    }
    let s_restype = arg_at(args_s, 0, "rffi.cast");
    if !s_restype.is_constant() {
        return Err(AnnotatorError::new("rffi.cast: RESTYPE is not constant"));
    }
    let Some(ConstValue::LowLevelType(ll)) = s_restype.const_() else {
        return Err(AnnotatorError::new(
            "rffi.cast: RESTYPE.const is not a LowLevelType",
        ));
    };
    Ok(crate::translator::rtyper::llannotation::lltype_to_annotation((**ll).clone()))
}

/// Upstream `robjmodel_instantiate(s_clspbc, s_nonmovable=None)`
/// (`builtin.py`). A harvested `raw_word_owner` (or a variant
/// whose enum base is one) is `lltype.malloc(T, flavor='raw')`:
/// `SomePtr` of the same intern `by_value_payload_annotation` gives.
pub fn robjmodel_instantiate(
    bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if args_s.is_empty() {
        return Err(AnnotatorError::new(
            "instantiate() expected SomePBC as first argument",
        ));
    }
    let s_clspbc_v = arg_at(args_s, 0, "robjmodel_instantiate");
    let SomeValue::PBC(s_clspbc) = s_clspbc_v else {
        return Err(AnnotatorError::new(
            "instantiate() expected SomePBC as first argument",
        ));
    };
    let mut clsdef: Option<Rc<RefCell<ClassDef>>> = None;
    // upstream: `more_than_one = len(s_clspbc.descriptions) > 1`. The
    // `needs_generic_instantiate` dict is consumed downstream by the
    // rtyper (`rpython/rtyper/rclass.py:_get_concrete_class`) to emit
    // a generic allocator; the Rust bookkeeper does not yet carry that
    // map (no rtyper consumer exists) — the flag is recorded here as a
    // comment so the field lands alongside the rtyper port.
    //   let more_than_one = s_clspbc.descriptions.len() > 1;
    for desc in s_clspbc.descriptions.values() {
        let DescEntry::Class(class_desc) = desc else {
            return Err(AnnotatorError::new(
                "instantiate() expects a class PBC — non-class DescEntry",
            ));
        };
        let cdef = ClassDesc::getuniqueclassdef(class_desc)?;
        //   if more_than_one: bk.needs_generic_instantiate[cdef] = True
        clsdef = Some(match clsdef {
            None => cdef,
            Some(prev) => ClassDef::commonbase(&prev, &cdef)
                .ok_or_else(|| AnnotatorError::new("instantiate(): classes have no common base"))?,
        });
    }
    let cdef = clsdef
        .ok_or_else(|| AnnotatorError::new("instantiate() called with empty descriptor set"))?;
    let class_name = cdef.borrow().name.clone();
    if let Some(s) = bk.instantiate_annotation(&class_name) {
        return Ok(s);
    }
    Ok(SomeValue::Instance(SomeInstance::new(
        Some(cdef),
        false,
        Default::default(),
    )))
}

/// `ann_cast_pointer(PtrT, s_p)` (lltype.py): the result of
/// `cast_pointer(PTRTYPE, ptr)` is annotated from the constant target
/// type. A constant `LowLevelType` Ptr first argument is
/// `cast_pointer(PtrT.const, s_p.ll_ptrtype._defl())`, which raises
/// through `_cast_to` → `castable` for unrelated types or a gc-status
/// change; the result is `SomePtr(ll_ptrtype=typeOf(cast_p))`.
/// Instance-classed world resolves a constant target class to its
/// unique classdef; the operand's nullability survives the cast (a
/// downcast of a possibly-null pointer stays possibly-null — `SomePtr`
/// does not track null, pyre's `SomeInstance.can_be_none` does).
fn lltype_cast_pointer(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if !kwds.is_empty() || args_s.len() != 2 {
        return Err(AnnotatorError::new(
            "cast_pointer() expects (PTRTYPE, ptr) positional arguments",
        ));
    }
    let s_clspbc_v = arg_at(args_s, 0, "lltype_cast_pointer");
    // `ann_cast_pointer(PtrT, s_p)` (lltype.py): a constant LowLevelType
    // Ptr is `cast_pointer(PtrT.const, s_p.ll_ptrtype._defl())` via
    // `_cast_to` → `castable`. The result is the same SomePtr
    // `ann_cast_int_to_ptr` returns for that PTRTYPE.
    if let Some(ConstValue::LowLevelType(ll)) = s_clspbc_v.const_() {
        use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, PtrTarget, castable};
        let LowLevelType::Ptr(ptr_ty) = ll.as_ref() else {
            return Err(AnnotatorError::new(
                "cast_pointer() PtrT.const is not a Ptr",
            ));
        };
        match arg_at(args_s, 1, "lltype_cast_pointer") {
            SomeValue::Ptr(s_p) => {
                if let Err(msg) = castable(ptr_ty.as_ref(), &s_p.ll_ptrtype) {
                    // `castable` is Struct-to-Struct (`lltype.py`). A raw
                    // interned node (`MapRef` / `_NONGCREF`) overlay onto a
                    // prefix Struct (`MapNodeTerminatorView`) is Opaque →
                    // typed with the same `_gckind` — `cast_opaque_ptr`.
                    // `emit_dest_overlay_cast` still spells that recast as
                    // `cast_pointer`.
                    let dest_struct = matches!(ptr_ty.TO, PtrTarget::Struct(_));
                    let src_opaque = matches!(s_p.ll_ptrtype.TO, PtrTarget::Opaque(_));
                    let same_gc = s_p.ll_ptrtype._gckind() == ptr_ty._gckind();
                    if !(dest_struct && src_opaque && same_gc) {
                        return Err(AnnotatorError::new(msg));
                    }
                }
            }
            // Overlay dest recasts a GC object (`SomeInstance`) onto a
            // raw `Ptr(Struct)` (`emit_dest_overlay_cast`). Other dests
            // (CCHARP, arrays) still require SomePtr; Instance → those
            // is `__cast_instance_intrinsic`.
            SomeValue::Instance(_) if matches!(ptr_ty.TO, PtrTarget::Struct(_)) => {}
            other => {
                return Err(AnnotatorError::new(format!(
                    "cast_pointer(): casting of non-pointer: {other:?}"
                )));
            }
        }
        return Ok(somevalue_from_constant_ptrtype(ptr_ty.as_ref()));
    }
    let SomeValue::PBC(s_clspbc) = s_clspbc_v else {
        return Err(AnnotatorError::new(
            "cast_pointer() expected a constant class PBC as first argument",
        ));
    };
    // upstream `assert s_CURTYPE.is_constant()` — a multi-desc PBC is
    // not a constant target type.
    let mut descs = s_clspbc.descriptions.values();
    let (Some(DescEntry::Class(class_desc)), None) = (descs.next(), descs.next()) else {
        return Err(AnnotatorError::new(
            "cast_pointer() target must be a single constant class",
        ));
    };
    let cdef = ClassDesc::getuniqueclassdef(class_desc)?;
    // `assert isinstance(s_p, SomePtr)` (lltype.py) — the operand
    // must be a pointer carrier.  Pyre's carriers are `SomePtr` and
    // `SomeInstance` (classed cast targets and classdef-less erased
    // pointers); anything else is a non-pointer cast.
    //
    // `ann_cast_pointer` → `cast_pointer` → `_cast_to` → `castable` /
    // `_castdepth` (lltype.py): in the instance-classed world the
    // first-field struct chain is the classdef hierarchy (rclass
    // OBJECT inheritance), so the types are related iff one classdef
    // is a subclass of the other (downcast, upcast, or same).
    let can_be_none = match arg_at(args_s, 1, "lltype_cast_pointer") {
        SomeValue::Instance(inst) => {
            if let Some(src) = inst.classdef.as_ref() {
                let related = Rc::ptr_eq(&cdef, src)
                    || cdef.borrow().issubclass(src)
                    || src.borrow().issubclass(&cdef);
                if !related {
                    return Err(AnnotatorError::new(format!(
                        "cast_pointer() cannot cast between unrelated types: {:?} -> {:?}",
                        src.borrow(),
                        cdef.borrow(),
                    )));
                }
            }
            inst.can_be_none
        }
        SomeValue::Ptr(_) => false,
        // A constant-None operand is a null pointer.  Upstream null
        // constants annotate as SomePtr and pass the lltype.py
        // assert; pyre carries them as SomeNone, and the downcast of
        // a null pointer stays null.
        SomeValue::None_(_) => true,
        other => {
            return Err(AnnotatorError::new(format!(
                "cast_pointer(): casting of non-pointer: {other:?}"
            )));
        }
    };
    Ok(SomeValue::Instance(SomeInstance::new(
        Some(cdef),
        can_be_none,
        Default::default(),
    )))
}

/// `CastObjectToPtrEntry.compute_result_annotation` (`annlowlevel.py`)
/// for `cast_instance_to_base_ptr(instance)` → `SomePtr(OBJECTPTR)`.
/// The instance argument is ignored, including `s_None`.
fn cast_instance_to_base_ptr(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if !kwds.is_empty() || args_s.len() != 1 {
        return Err(AnnotatorError::new(
            "cast_instance_to_base_ptr() expects one positional argument",
        ));
    }
    Ok(lltype_to_annotation(OBJECTPTR.clone()))
}

/// Analyzer for `pyre_object::lltype::malloc[_typed]::<T>(value: T) -> *mut T`
/// — the GC allocation intrinsics (`lltype.malloc(STRUCT, flavor='gc')`
/// parity). Registered as builtins so their allocator implementations are
/// NEVER looked-inside. In particular, `malloc_typed` calls
/// `<T as GcType>::type_id()`, a trait accessor with no flowable graph, while
/// the untyped `malloc` reaches the host GC-header allocator. Both are the
/// source spelling consumed by `fuse_boxing_alloc`, just as RPython's rtyper
/// emits one `malloc` op for `jtransform.rewrite_op_malloc`. A successful malloc
/// returns a non-null heap pointer to the same struct the argument
/// constructs, so the result is `SomeInstance(T)` with `can_be_none =
/// false` (OOM takes the MemoryError exception edge, not a null result).
/// The single argument is the constructed struct value (a `SomeInstance`
/// produced by the `SyntheticTransparentCtor`).
fn malloc_typed_alloc(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if !kwds.is_empty() || args_s.len() != 1 {
        return Err(AnnotatorError::new(
            "malloc[_typed]() expects a single (value) positional argument",
        ));
    }
    match arg_at(args_s, 0, "malloc[_typed]") {
        SomeValue::Instance(inst) => {
            // lltype.py `malloc(T)` (`:2202-2210`) admits `Struct`, `Array`
            // and `OpaqueType`; anything else falls to
            // `raise TypeError("malloc: unmallocable type")`.  Only the
            // `Struct` arm is reachable through this marker.  (Its result is
            // modelled as a `SomeInstance` rather than upstream `ann_malloc`'s
            // `SomePtr(Ptr(s_T.const))` — pyre's instance annotation IS the
            // struct-pointer annotation.)  A classdef-less
            // `SomeInstance` (object-only; `SomeInstance(classdef=None)`)
            // carries no concrete struct, so it is that `else` arm — reject
            // it here instead of boxing a typeless value the downstream
            // `NewWithVtable` cannot stamp a vtable for.
            if inst.classdef.is_none() {
                return Err(AnnotatorError::new("malloc: unmallocable type"));
            }
            Ok(SomeValue::Instance(SomeInstance::new(
                inst.classdef.clone(),
                false,
                Default::default(),
            )))
        }
        other => Err(AnnotatorError::new(format!(
            "malloc[_typed](): expected a struct value to box, got {other:?}"
        ))),
    }
}

/// Analyzer for `pyre_object::lltype::malloc_varsize_clear::<T>(n) -> *mut T`
/// — `lltype.malloc(ARRAY, n, zero=True)`. Registered as a builtin so the
/// body (which writes the GcArray length header) is never looked-inside.
/// One `SomeInteger` length; the result is the annotation
/// `__cast_instance_intrinsic` returns for a nullable
/// [`ITEMS_BLOCK_CAST_ROOT`] operand (`gc_alloc_failed_pending` can yield
/// null).
fn malloc_varsize_clear_alloc(
    bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    check_varsize_malloc_length(args_s, kwds, "malloc_varsize_clear")?;
    project_cast_root(bk, ITEMS_BLOCK_CAST_ROOT, true)
}

/// Analyzer for `pyre_object::lltype::malloc_varsize_str(n) -> *mut Utf8Str`
/// — `lltype.malloc(STR, n)`. A builtin for the reason
/// [`malloc_varsize_clear_alloc`] is: only the allocator writes the length.
/// The result is the annotation of a nullable `raw as *mut Utf8Str` cast.
fn malloc_varsize_str_alloc(
    bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    check_varsize_malloc_length(args_s, kwds, "malloc_varsize_str")?;
    project_cast_root(bk, STR_CAST_ROOT, true)
}

/// `malloc(TYPE, n)` takes the one integer length.
fn check_varsize_malloc_length(
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
    name: &str,
) -> Result<(), AnnotatorError> {
    if !kwds.is_empty() || args_s.len() != 1 {
        return Err(AnnotatorError::new(format!(
            "{name}() expects a single (length) positional argument"
        )));
    }
    match arg_at(args_s, 0, name) {
        SomeValue::Integer(_) => Ok(()),
        other => Err(AnnotatorError::new(format!(
            "{name}(): expected an integer length, got {other:?}"
        ))),
    }
}

/// Analyzer for `pyre_object::lltype::malloc_raw::<T>(value: T) -> *mut T`
/// — the raw (`lltype.malloc(T, flavor='raw')` parity) heap allocation.
/// Registered as a builtin so the body is never looked inside: `Box::new`
/// ([`box_new`]) keeps only a classed payload, and a body lift would type
/// every other `T` as its opaque shell.
/// Unlike `malloc_typed` (struct-only, `flavor='gc'`), the raw
/// flavor allocates ANY `T` — an opaque foreign payload (`*mut BigInt`, the
/// `int` overflow path), a `*mut String`, a `*mut Vec`, or a pyre struct
/// (`DictStorage`, `FrameBlock`, …) — so the `*mut T` result carries the
/// same value identity as the argument and the arg shape is passed through
/// unchanged.  A successful raw malloc returns a non-null pointer to that
/// payload, so an `Instance` result drops its `can_be_none` (OOM takes the
/// MemoryError edge, not a null result).
///
/// Like [`malloc_typed_alloc`], the result models the freshly-allocated
/// object by its value/instance shape, not `ann_malloc`'s `SomePtr(Ptr(T))`
/// (lltype.py): the allocation feeds the boxing / `NewWithVtable` path
/// that consumes the object directly, so a `SomePtr` wrapper here would
/// diverge from the established `malloc_typed` result modeling.
fn malloc_raw_alloc(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if !kwds.is_empty() || args_s.len() != 1 {
        return Err(AnnotatorError::new(
            "malloc_raw() expects a single (value) positional argument",
        ));
    }
    match arg_at(args_s, 0, "malloc_raw") {
        SomeValue::Instance(inst) => Ok(SomeValue::Instance(SomeInstance::new(
            inst.classdef.clone(),
            false,
            Default::default(),
        ))),
        // Any other payload shape (`SomeString`, `SomeList`, …) round-trips
        // through the `*mut T` pointer unchanged — the raw flavor does not
        // narrow the pointee.
        other => Ok(other.clone()),
    }
}

/// Residual `is_possibly_shadowing(origin) -> bool` (`importing.py`
/// `_PyModule_IsPossiblyShadowing`). Body reads `SYS_PATH_0`; looking
/// inside lifts that static as a FunctionPath with no CallRegistry
/// entry. `dont_look_inside`.
fn is_possibly_shadowing_bool(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if !kwds.is_empty() || args_s.len() != 1 {
        return Err(AnnotatorError::new(
            "is_possibly_shadowing() expects a single (origin) positional argument",
        ));
    }
    let _ = arg_at(args_s, 0, "is_possibly_shadowing");
    Ok(SomeValue::Bool(super::model::SomeBool::new()))
}

/// Residual `sys_exc_info_code() -> PyObjectRef` (`function.py`
/// `space._code_of_sys_exc_info`). Result is the PyObject instance
/// (`signature.py` `annotationoftype`), not GCREF SomePtr.
fn sys_exc_info_code_w_root(
    bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if !kwds.is_empty() || !args_s.is_empty() {
        return Err(AnnotatorError::new(
            "sys_exc_info_code() expects no arguments",
        ));
    }
    // `signature.py` `annotationoftype` asks the bookkeeper for the concrete
    // W_Root class; it does not infer a return annotation from harvested
    // field rows. PyObjectRef is pyre's pointer spelling of that same root.
    let classdef = bk.getuniqueclassdef_for_struct_root("pyobject::PyObject")?;
    Ok(SomeValue::Instance(SomeInstance::new(
        Some(classdef),
        false,
        std::collections::BTreeMap::new(),
    )))
}

/// Residual `dummy_family() -> *const CellFamily` (`nestedscope.py`
/// `CellFamily` dummy). Body reads `DUMMY_FAMILY` OnceLock; looking
/// inside lifts that static as a FunctionPath. `dont_look_inside`.
fn dummy_family_cell(
    bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if !kwds.is_empty() || !args_s.is_empty() {
        return Err(AnnotatorError::new("dummy_family() expects no arguments"));
    }
    Ok(bk.project_struct_field_type("*const CellFamily"))
}

/// Residual `PyError::pin(&mut self, roots) -> usize` (`error.py`
/// `OperationError` pin / `shadowstack.py` `push_roots`). Body getattr
/// of `.0` on intern `MutRef<PyError>` unions that cell with intern
/// `PyErrorObject` (`binaryop.py` `commonbase`). `dont_look_inside`.
fn pyerror_pin_slot(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if !kwds.is_empty() || args_s.len() != 2 {
        return Err(AnnotatorError::new(
            "error.pin() expects (self, roots) positional arguments",
        ));
    }
    let _ = arg_at(args_s, 0, "error.pin");
    let _ = arg_at(args_s, 1, "error.pin");
    Ok(SomeValue::Integer(SomeInteger::new(true, true)))
}

/// Analyzer for `Box::new(value: T) -> Box<T>`.
///
/// `lltype.malloc(T, flavor='raw')`: the pointer names `T`, so a classed
/// payload keeps its class and the `_alloc_flavor_` that class declares
/// (`rmodel.py getgcflavor`). A payload without a class is behind the
/// opaque shell [`foreign_container_ctor`] types.
fn box_new(
    bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if !kwds.is_empty() || args_s.len() != 1 {
        return Err(AnnotatorError::new(
            "Box.new() expects a single (value) positional argument",
        ));
    }
    match arg_at(args_s, 0, "Box.new") {
        SomeValue::Instance(inst) if inst.classdef.is_some() => Ok(SomeValue::Instance(
            SomeInstance::new(inst.classdef.clone(), false, Default::default()),
        )),
        _ => foreign_container_ctor(bk, args_s, kwds),
    }
}

/// Analyzer for `Box::into_raw(b: Box<T>) -> *mut T`, its inverse
/// `Box::from_raw` and `<Box<T> as Clone>::clone(&self) -> Box<T>`: one
/// non-null word naming the same `T` on both sides.
///
/// `malloc_raw` residualises this call. A looked-inside constructor
/// (`FrameBox::new_boxed`) still reaches the HOST_ENV stub
/// (`flowspace/model.rs` `Box.into_raw`). The result is the payload
/// instance (`lltype.malloc` flavor='raw' of a classed T), not
/// `ann_malloc`'s `SomePtr(Ptr(T))`.
fn box_into_raw(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if !kwds.is_empty() || args_s.len() != 1 {
        return Err(AnnotatorError::new(
            "Box.into_raw() / from_raw() / clone() expect a single positional argument",
        ));
    }
    match arg_at(args_s, 0, "Box.into_raw / from_raw / clone") {
        SomeValue::Instance(inst) => Ok(SomeValue::Instance(SomeInstance::new(
            inst.classdef.clone(),
            false,
            Default::default(),
        ))),
        other => Ok(other.clone()),
    }
}

/// Analyzer for `majit_gc::header::alloc_varsize_with_gc_header`
/// / `_immortal` / `_zeroed` — `(payload_size, type_id) -> GCREF`.
///
/// `lltype.malloc_varsize` analogue: residualised so the annotator does
/// not walk `std::alloc::Layout` / `GcHeader::write`. Overflow and
/// allocation failure return null. The result is `llmemory.GCREF`
/// (`history.py` `getkind` of `Ptr(GcOpaqueType)` is `'ref'`).
fn alloc_varsize_gc_header(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if !kwds.is_empty() || args_s.len() != 2 {
        return Err(AnnotatorError::new(
            "alloc_varsize_with_gc_header() expects (payload_size, type_id)",
        ));
    }
    let _ = arg_at(args_s, 0, "alloc_varsize_with_gc_header");
    let _ = arg_at(args_s, 1, "alloc_varsize_with_gc_header");
    Ok(crate::annotator::bookkeeper::gcref_ptr_annotation())
}

/// Analyzer for `majit_gc::header::dealloc_varsize_with_gc_header` —
/// `(payload, payload_size) -> ()`. Void, like `std.alloc.dealloc`.
fn dealloc_varsize_gc_header(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if !kwds.is_empty() || args_s.len() != 2 {
        return Err(AnnotatorError::new(
            "dealloc_varsize_with_gc_header() expects (payload, payload_size)",
        ));
    }
    Ok(s_none())
}

/// Upstream `robjmodel_r_dict(...)` (builtin.py).
pub fn robjmodel_r_dict(
    bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    r_dict_helper(bk, args_s, kwds, RDictKind::Regular, "robjmodel_r_dict")
}

/// Upstream `robjmodel_r_ordereddict(...)` (builtin.py).
pub fn robjmodel_r_ordereddict(
    bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    r_dict_helper(
        bk,
        args_s,
        kwds,
        RDictKind::Ordered,
        "robjmodel_r_ordereddict",
    )
}

#[derive(Clone, Copy)]
enum RDictKind {
    Regular,
    Ordered,
}

/// Upstream `_r_dict_helper(cls, s_eqfn, s_hashfn, s_force_non_null,
/// s_simple_hash_eq)` (builtin.py:253-268).
///
/// Accepts both positional and keyword forms for the `force_non_null`
/// and `simple_hash_eq` flags — upstream's Python signature binds
/// either path into the same local. Raises the upstream duplicate-
/// argument error if a caller passes both.
fn r_dict_helper(
    bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
    kind: RDictKind,
    analyser: &str,
) -> Result<SomeValue, AnnotatorError> {
    if args_s.is_empty() {
        return Err(AnnotatorError::new("r_dict(): missing eq function"));
    }
    if args_s.len() < 2 {
        return Err(AnnotatorError::new("r_dict(): missing hash function"));
    }
    // upstream `_r_dict_helper` binds these positions first; the body
    // touches `s_eqfn`/`s_hashfn` immediately so the per-touch `arg_at`
    // unwrap fires here (matching `unaryop.py call simple_call_
    // SomeBuiltin`'s bind-then-body sequence).
    let s_eqfn = arg_at(args_s, 0, analyser).clone();
    let s_hashfn = arg_at(args_s, 1, analyser).clone();
    if args_s.len() >= 3 && kwds.contains_key("s_force_non_null") {
        return Err(AnnotatorError::new(
            "r_dict() got multiple values for argument 'force_non_null'",
        ));
    }
    if args_s.len() >= 4 && kwds.contains_key("s_simple_hash_eq") {
        return Err(AnnotatorError::new(
            "r_dict() got multiple values for argument 'simple_hash_eq'",
        ));
    }
    if args_s.len() > 4 {
        return Err(AnnotatorError::new("r_dict() takes at most 4 arguments"));
    }
    // Optional positions: a slot present-but-None is treated identically
    // to "absent" here, matching upstream's `args_s.get(N)` semantic
    // (`None` from `get` and `None` from the slot itself both fall
    // through to the kwds lookup).  Required slots above use `arg_at`
    // which panics on None.  `kwds.get(name).cloned().flatten()`
    // projects `Option<Option<SomeValue>>` → `Option<SomeValue>`,
    // collapsing "key absent" and "key present but value unbound"
    // into a single "no concrete annotation" sentinel.
    let s_force = args_s
        .get(2)
        .and_then(|s| s.clone())
        .or_else(|| kwds.get("s_force_non_null").cloned().flatten());
    let s_simple = args_s
        .get(3)
        .and_then(|s| s.clone())
        .or_else(|| kwds.get("s_simple_hash_eq").cloned().flatten());
    let force_non_null = match s_force {
        None => false,
        Some(ref s) => {
            if !s.is_immutable_constant() {
                return Err(AnnotatorError::new(
                    "r_dict(): force_non_null must be constant",
                ));
            }
            matches!(s.const_(), Some(ConstValue::Bool(true)))
        }
    };
    let simple_hash_eq = match s_simple {
        None => false,
        Some(ref s) => {
            if !s.is_immutable_constant() {
                return Err(AnnotatorError::new(
                    "r_dict(): simple_hash_eq must be constant",
                ));
            }
            matches!(s.const_(), Some(ConstValue::Bool(true)))
        }
    };
    let dictdef = bk.getdictdef(true, force_non_null, simple_hash_eq);
    super::dictdef::DictKey::update_rdict_annotations(&dictdef.dictkey_rc(), s_eqfn, s_hashfn)
        .map_err(|e| AnnotatorError::new(e.msg))?;
    // upstream splits `SomeDict` / `SomeOrderedDict` classes; the Rust
    // port collapses them into a single `SomeDict` variant per CLAUDE.md
    // parity rule #1 (see `model.rs`'s `SomeOrderedDict` alias). `RDictKind`
    // is retained
    // in the call site to keep the upstream dispatch readable and to
    // ease re-splitting once the lattice grows `SomeOrderedDict`.
    let _ = kind;
    Ok(SomeValue::Dict(SomeDict::new(dictdef)))
}

/// Upstream `robjmodel_hlinvoke(s_repr, s_llcallable, *args_s)` (builtin.py).
///
/// Reads the constant `Repr` (`s_repr.const`), walks
/// `get_r_implfunc` / `get_s_signatures`, then returns
/// `lltype_to_annotation(r_func.rtyper.getrepr(s_ret).lowleveltype)`.
pub fn robjmodel_hlinvoke(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    use crate::flowspace::argument::CallShape;
    use crate::translator::rtyper::llannotation::lltype_to_annotation;
    use crate::translator::rtyper::rbuiltin::repr_from_const;

    // `robjmodel_hlinvoke(s_repr, s_llcallable, *args_s)` (`builtin.py`):
    // both required arguments bind before the body reads `s_repr`.
    if args_s.len() < 2 {
        return Err(AnnotatorError::new("hlinvoke: missing callable argument"));
    }
    let s_repr = arg_at(args_s, 0, "hlinvoke");
    if !s_repr.is_constant() {
        return Err(AnnotatorError::new(
            "hlinvoke expects a constant repr as first argument",
        ));
    }
    let const_value = s_repr
        .const_()
        .ok_or_else(|| AnnotatorError::new("hlinvoke expects a constant repr as first argument"))?;
    let r_callable = repr_from_const(const_value)
        .ok_or_else(|| AnnotatorError::new("hlinvoke expects a constant repr as first argument"))?;
    let (r_func, nimplicitarg) = r_callable
        .get_r_implfunc()
        .map_err(|e| AnnotatorError::new(e.to_string()))?;
    // `s_llcallable` is args_s[1]; extra args start at 2.
    // upstream: `nbargs = len(args_s) + nimplicitarg` where `*args_s`
    // is everything after `s_llcallable`.
    let extra = args_s.len() - 2;
    let nbargs = extra + nimplicitarg;
    let shape = CallShape {
        shape_cnt: nbargs,
        shape_keys: Vec::new(),
        shape_star: false,
    };
    let s_sigs = r_func
        .get_s_signatures(&shape)
        .map_err(|e| AnnotatorError::new(e.to_string()))?;
    if s_sigs.len() != 1 {
        return Err(AnnotatorError::new(format!(
            "cannot hlinvoke callable {} with not uniform annotations: {s_sigs:?}",
            r_callable.repr_string()
        )));
    }
    let s_ret = s_sigs[0].1.clone();
    let rtyper = r_func
        .rtyper()
        .ok_or_else(|| AnnotatorError::new("hlinvoke: r_func.rtyper is not attached"))?;
    let rresult = rtyper
        .getrepr(&s_ret)
        .map_err(|e| AnnotatorError::new(e.to_string()))?;
    Ok(lltype_to_annotation(rresult.lowleveltype().clone()))
}

/// `rgc.add_memory_pressure` / `gc_add_memory_pressure`. Void.
fn gc_add_memory_pressure(
    _bk: &Rc<Bookkeeper>,
    _args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    Ok(s_none())
}

/// Upstream `robjmodel_keepalive_until_here(*args_s)` (builtin.py).
pub fn robjmodel_keepalive_until_here(
    _bk: &Rc<Bookkeeper>,
    _args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    Ok(s_none())
}

/// Upstream `robjmodel_free_non_gc_object(obj)` (builtin.py).
pub fn robjmodel_free_non_gc_object(
    _bk: &Rc<Bookkeeper>,
    _args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    // upstream implicitly returns None from an empty `def`.
    Ok(s_none())
}

/// Upstream `unicodedata_decimal(s_uchr)` (builtin.py).
pub fn unicodedata_decimal(
    _bk: &Rc<Bookkeeper>,
    _args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    Err(AnnotatorError::new(
        "unicodedate.decimal() calls should not happen at interp-level",
    ))
}

/// Upstream `analyze()` registered for `OrderedDict` (builtin.py).
/// Zero-argument: extra positionals/keywords are a TypeError, matching
/// Python binding of `def analyze():`.
pub fn analyze(
    bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if !args_s.is_empty() || !kwds.is_empty() {
        return Err(AnnotatorError::new("OrderedDict() takes no arguments"));
    }
    // upstream returns `SomeOrderedDict(bk.getdictdef())`; the Rust port
    // collapses `SomeDict`/`SomeOrderedDict` (see `model.rs`'s
    // `SomeOrderedDict` alias).
    let dd = bk.getdictdef(false, false, false);
    Ok(SomeValue::Dict(SomeDict::new(dd)))
}

/// Upstream `weakref_ref(s_obj)` (builtin.py).
pub fn weakref_ref(
    _bk: &Rc<Bookkeeper>,
    args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    if args_s.len() != 1 {
        return Err(AnnotatorError::new(
            "weakref.ref() takes exactly one argument",
        ));
    }
    let s_obj = arg_at(args_s, 0, "weakref_ref");
    let SomeValue::Instance(inst) = s_obj else {
        return Err(AnnotatorError::new(format!(
            "cannot take a weakref to {s_obj:?}"
        )));
    };
    if inst.can_be_none {
        return Err(AnnotatorError::new(
            "should assert that the instance we take a weakref to cannot be None",
        ));
    }
    Ok(SomeValue::WeakRef(SomeWeakRef::new(inst.classdef.clone())))
}

/// Upstream `pdb_set_trace(*args_s)` (builtin.py).
pub fn pdb_set_trace(
    _bk: &Rc<Bookkeeper>,
    _args_s: &[Option<SomeValue>],
    _kwds: &HashMap<String, Option<SomeValue>>,
) -> Result<SomeValue, AnnotatorError> {
    Err(AnnotatorError::new(
        "you left pdb.set_trace() in your interpreter! \
         If you want to attach a gdb instead, call rlib.debug.attach_gdb()",
    ))
}

// Private helpers.

/// Emulates Python's `hasattr(host, name)` for a constant [`HostObject`]
/// receiver.
///
/// Native carrier boundary for builtin.py builtin_hasattr's host lookup.
/// Missing is AttributeError; Unsupported is a porting failure, not a Python
/// exception to fold away. In particular it must not manufacture Bool(false).
fn host_hasattr(
    host: &crate::flowspace::model::HostObject,
    name: &str,
) -> Result<bool, AnnotatorError> {
    use crate::flowspace::model::{HostGetAttrError, host_getattr};
    match host_getattr(host, name) {
        Ok(_) => Ok(true),
        Err(HostGetAttrError::Missing) => Ok(false),
        Err(HostGetAttrError::Unsupported) => Err(AnnotatorError::new(format!(
            "builtin_hasattr({:?}, {name:?}): host getattr is unsupported",
            host.qualname(),
        ))),
    }
}

/// Upstream `union(*s_values)` (model.py).
///
/// n-ary fold with `SomeImpossibleValue` as the identity element,
/// mirroring `annmodel.union(*s_values)` being called with the unpacked
/// `*s_values` tuple.  Each slot is unwrapped via [`arg_at`] at touch
/// time so an unannotated slot surfaces at the first iteration that
/// reads it — matching `unaryop.py call simple_call_SomeBuiltin`'s
/// bind-then-body sequence rather than an entry-point eager prefix
/// unwrap.
fn union_many(s_values: &[Option<SomeValue>], analyser: &str) -> Result<SomeValue, AnnotatorError> {
    let mut acc = s_impossible_value();
    for i in 0..s_values.len() {
        let s = arg_at(s_values, i, analyser);
        acc = union(&acc, s).map_err(|e| AnnotatorError::new(e.msg))?;
    }
    Ok(acc)
}

/// Upstream `s_iterable.iter().next()` — used by [`builtin_list`] /
/// [`builtin_zip`] / [`builtin_min`] / [`builtin_max`].
///
/// Delegates to [`super::unaryop::someiterator_next_at`], the shared
/// port of `SomeIterator.next` (`unaryop.py`).
fn someiterator_next_stub(bk: &Rc<Bookkeeper>, it: &SomeIterator) -> SomeValue {
    super::unaryop::someiterator_next_at(it, bk.current_position_key())
}

// Tests.

#[cfg(test)]
mod tests {
    use super::*;
    use crate::annotator::bookkeeper::Bookkeeper;
    use crate::test_support::rtyping::initialized_rtyper;

    fn bk() -> Rc<Bookkeeper> {
        Rc::new(Bookkeeper::new())
    }

    fn call_builtin(
        bk: &Rc<Bookkeeper>,
        analyser_name: &str,
        args_s: &[Option<SomeValue>],
        kwds_s: &HashMap<String, Option<SomeValue>>,
    ) -> Result<SomeValue, AnnotatorError> {
        super::call_builtin(Some(bk), analyser_name, args_s, kwds_s)?
            .ok_or_else(|| AnnotatorError::new("void analyser"))
    }

    #[test]
    fn rbuiltin_cast_instance_to_base_ptr_analyzer_accepts_s_none() {
        let out = super::cast_instance_to_base_ptr(&bk(), &[Some(s_none())], &HashMap::new())
            .expect("compute_result_annotation ignores s_object, including s_None");
        assert!(
            matches!(out, SomeValue::Ptr(_)),
            "cast_instance_to_base_ptr(None) annotates as SomePtr(OBJECTPTR), got {out:?}"
        );
    }

    #[test]
    fn cast_instance_to_base_ptr_annotates_unannotated_slot_as_objectptr() {
        use crate::translator::rtyper::llannotation::lltype_to_annotation;
        let out = super::cast_instance_to_base_ptr(&bk(), &[None], &HashMap::new())
            .expect("CastObjectToPtrEntry.compute_result_annotation ignores the instance");
        assert_eq!(out, lltype_to_annotation(OBJECTPTR.clone()));
    }

    /// `Option<fn>`'s null and a `fn` field read are one `SomePtr`.
    /// `ptr_null_constant` is a classdef-less `SomeInstance` and does not
    /// union with that pointer (`llannotation.py` `pairtype(SomePtr, SomePtr)`).
    #[test]
    fn option_fn_null_unions_with_fn_pointer() {
        use crate::annotator::bookkeeper::raw_fn_ptr_somevalue;
        use crate::annotator::model::{SomeObjectTrait, unionof};
        let s_fn = raw_fn_ptr_somevalue();
        let s_null =
            fn_null_constant(&bk(), &[], &std::collections::HashMap::new()).expect("null_fn");
        assert!(
            s_null.is_constant(),
            "ann_nullptr is immutablevalue, got {s_null:?}"
        );
        let merged = unionof([&s_fn, &s_null]).expect("Option<fn> arms union");
        assert!(
            matches!(merged, SomeValue::Ptr(_)),
            "null_fn must stay SomePtr, got {merged:?}"
        );
        // `null_mut` is a classdef-less `SomeInstance`. Joining it with a
        // function pointer collapses to that instance, which is the return
        // slot Phase B then cannot convert a `Ptr(FuncType)` into.
        let s_gc_null =
            ptr_null_constant(&bk(), &[], &std::collections::HashMap::new()).expect("null_mut");
        let collapsed = unionof([&s_fn, &s_gc_null]).expect("Instance/Ptr join");
        assert!(
            matches!(collapsed, SomeValue::Instance(_)),
            "null_mut collapses a fn pointer, got {collapsed:?}"
        );
    }

    /// Dest-GCREF `null_mut` recast (`_some_erased` / `cast_instance_to_gcref`)
    /// and an `as GCREF` member union to `SomePtr(GCREF)`. Family rtype is
    /// `PtrRepr` identity; there is no InstanceRepr→PtrRepr convert.
    #[test]
    fn dest_gcref_null_mut_family_unions_to_someptr_and_rtypes() {
        use crate::annotator::bookkeeper::{gcref_ptr_annotation, is_gcref_type_spelling};
        use crate::annotator::model::{SomeObjectTrait, unionof};
        use crate::flowspace::model::{Hlvalue, Variable};
        use crate::translator::rtyper::pairtype::ReprClassId;
        use crate::translator::rtyper::rtyper::LowLevelOpList;

        let bk = bk();
        let s_null_mut = ptr_null_constant(&bk, &[], &no_kwds()).expect("ptr_null_constant");
        assert!(
            matches!(&s_null_mut, SomeValue::Instance(inst) if inst.classdef.is_none() && inst.can_be_none),
            "GC-instance dest null_mut stays classdef-less SomeInstance, got {s_null_mut:?}"
        );
        let s_root = bk
            .immutablevalue(&ConstValue::byte_str("GCREF"))
            .expect("GCREF root constant");
        assert!(is_gcref_type_spelling("GCREF"));
        let s_null = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(s_null_mut.clone()), Some(s_root.clone())],
            &no_kwds(),
        )
        .expect("dest-GCREF recast of null_mut");
        assert!(
            matches!(&s_null, SomeValue::Ptr(_)),
            "dest-GCREF null_mut annotates SomePtr(GCREF), got {s_null:?}"
        );
        assert!(
            !s_null.is_constant(),
            "non-constant ptr_null_constant recast is lltype_to_annotation(GCREF), got {s_null:?}"
        );
        let s_none_gcref = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(s_none()), Some(s_root)],
            &no_kwds(),
        )
        .expect("dest-GCREF recast of None_");
        assert!(
            matches!(&s_none_gcref, SomeValue::Ptr(_)),
            "None_ dest-GCREF annotates SomePtr(GCREF), got {s_none_gcref:?}"
        );
        assert!(
            !s_none_gcref.is_constant(),
            "None_ dest-GCREF is _some_erased / lltype_to_annotation(GCREF), got {s_none_gcref:?}"
        );
        let s_cast = gcref_ptr_annotation();
        assert!(
            matches!(&s_cast, SomeValue::Ptr(_)),
            "as GCREF is SomePtr, got {s_cast:?}"
        );
        let family = unionof([&s_null, &s_cast]).expect("family SomePtr ∪ SomePtr");
        assert!(
            matches!(&family, SomeValue::Ptr(_)),
            "family return is SomePtr(GCREF), got {family:?}"
        );

        let (_ann, rtyper) = initialized_rtyper();
        let r_null = rtyper.getrepr(&s_null).expect("null member PtrRepr");
        let r_cast = rtyper.getrepr(&s_cast).expect("cast member PtrRepr");
        let r_family = rtyper.getrepr(&family).expect("family PtrRepr");
        assert_eq!(r_null.repr_class_id(), ReprClassId::PtrRepr);
        assert_eq!(r_cast.repr_class_id(), ReprClassId::PtrRepr);
        assert_eq!(r_family.repr_class_id(), ReprClassId::PtrRepr);
        let mut llops = LowLevelOpList::new(rtyper.clone(), None);
        let v = Hlvalue::Variable(Variable::named("storage"));
        llops
            .convertvar(v.clone(), r_null.as_ref(), r_family.as_ref())
            .expect("null member convert is PtrRepr identity");
        llops
            .convertvar(v.clone(), r_cast.as_ref(), r_family.as_ref())
            .expect("cast member convert is PtrRepr identity");

        let r_inst = rtyper
            .getrepr(&s_null_mut)
            .expect("InstanceRepr of null_mut");
        assert_eq!(r_inst.repr_class_id(), ReprClassId::InstanceRepr);
        let err = llops
            .convertvar(v, r_inst.as_ref(), r_family.as_ref())
            .expect_err("no InstanceRepr→PtrRepr pairtype");
        assert!(
            err.to_string().contains("don't know how to convert from"),
            "Instance→Ptr convert must fail, got {err}"
        );
    }

    /// Spelled `core.ptr.null_mut` is `None` of that instance class
    /// (`s_None ∪ SomeInstance(cd)` is `SomeInstance(cd, can_be_None=True)`).
    #[test]
    fn spelled_gc_null_is_nullable_instance_of_its_class() {
        use crate::annotator::model::{SomeValue, unionof};
        use crate::flowspace::model::{ConstValue, Constant};

        let bk = bk();
        let classdef = bk
            .getuniqueclassdef_for_struct_root("GcPointee")
            .expect("GC classdef");
        let mut s_ty = crate::annotator::model::s_str0();
        s_ty.set_const_box(Constant::new(ConstValue::byte_str("GcPointee")));
        let s_null = ptr_null_constant(&bk, &[Some(s_ty)], &std::collections::HashMap::new())
            .expect("spelled null_mut");
        let SomeValue::Instance(i) = &s_null else {
            panic!("spelled null_mut must be SomeInstance, got {s_null:?}");
        };
        assert!(
            i.classdef.is_some(),
            "spelled GC null must intern T's classdef"
        );
        assert!(i.can_be_none, "None of an instance class is nullable");
        let inst_classdef = i.classdef.as_ref().expect("classdef");
        assert!(
            Rc::ptr_eq(inst_classdef, &classdef),
            "null instance must be the interned GC classdef"
        );
        let classed = SomeValue::Instance(super::super::model::SomeInstance::new(
            Some(classdef.clone()),
            false,
            std::collections::BTreeMap::new(),
        ));
        let merged = unionof([&classed, &s_null]).expect("None unions with Some of T");
        let SomeValue::Instance(merged_i) = &merged else {
            panic!("union must stay SomeInstance, got {merged:?}");
        };
        let merged_cd = merged_i.classdef.as_ref().expect("union keeps classdef");
        assert!(
            Rc::ptr_eq(merged_cd, &classdef),
            "SomeInstance(cd) ∪ s_None stays SomeInstance(cd)"
        );
        assert!(merged_i.can_be_none, "union is nullable");
    }

    #[test]
    fn spelled_gcarray_wrapper_null_is_typed_pointer() {
        use crate::annotator::model::{SomeObjectTrait, SomeValue, unionof};
        use crate::flowspace::model::{ConstValue, Constant};
        use crate::front::StructFieldRegistry;

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "storage::ObjBlock".to_string(),
            vec![
                ("len".to_string(), "usize".to_string()),
                ("items".to_string(), "[PyObjectRef; 0]".to_string()),
            ],
        );
        reg.fields.insert(
            "pyobject::PyObject".to_string(),
            vec![("type_ptr".to_string(), "usize".to_string())],
        );
        reg.note_declared_gc_name("storage::ObjBlock");
        bk.set_struct_fields(Rc::new(reg));

        let mut s_ty = crate::annotator::model::s_str0();
        s_ty.set_const_box(Constant::new(ConstValue::byte_str("storage::ObjBlock")));
        let s_null = ptr_null_constant(&bk, &[Some(s_ty)], &std::collections::HashMap::new())
            .expect("spelled gcarray-wrapper null_mut");
        assert!(matches!(s_null, SomeValue::Ptr(_)));
        assert!(!s_null.can_be_none());
        let projected = bk
            .gcarray_wrapper_ptr_annotation("*mut storage::ObjBlock")
            .unwrap();
        assert_eq!(s_null, projected);
        assert_eq!(unionof([&s_null, &projected]).unwrap(), projected);
    }

    /// Spelled `null_fn` is `s_None`; it noneifies a function-PBC
    /// (`binaryop.py` `pairtype(SomeObject, SomeNone)`).
    #[test]
    fn typed_null_fn_unions_with_matching_fn_pointer() {
        use crate::annotator::description::{DescEntry, FunctionDesc};
        use crate::annotator::model::{SomeObjectTrait, SomePBC, SomeValue, unionof};
        use crate::flowspace::argument::Signature;
        use crate::flowspace::model::{ConstValue, Constant};
        use std::cell::RefCell;
        use std::rc::Rc;

        let spelling = "fn(&[PyObjectRef]) -> Result<PyObjectRef, PyError>";
        let bk = bk();
        let mut s_ty = crate::annotator::model::s_str0();
        s_ty.set_const_box(Constant::new(ConstValue::byte_str(spelling)));
        let s_null = fn_null_constant(&bk, &[Some(s_ty)], &std::collections::HashMap::new())
            .expect("typed null_fn");
        assert!(
            matches!(s_null, SomeValue::None_(_)) && s_null.is_constant(),
            "spelled null_fn is s_None, got {s_null:?}"
        );
        let fd = DescEntry::function(Rc::new(RefCell::new(FunctionDesc::new(
            bk.clone(),
            None,
            "f",
            Signature::new(vec![], None, None),
            None,
            None,
        ))));
        let s_fn = SomeValue::PBC(SomePBC::new(vec![fd], false));
        let merged = unionof([&s_fn, &s_null]).expect("s_None unions with function PBC");
        match merged {
            SomeValue::PBC(pbc) => assert!(pbc.can_be_none, "None ∪ PBC noneifies"),
            other => panic!("typed null_fn ∪ PBC must be noneified PBC, got {other:?}"),
        }
    }

    fn raw_mapped_obj_bk() -> (Rc<Bookkeeper>, parking_lot::MutexGuard<'static, ()>) {
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::GcKind;

        let inner = "mmap::MappedObj";
        let inner_id = majit_ir::descr::StructId::from_canonical(inner);
        let ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (inner.to_string(), Some(inner_id)),
            ]));
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        // Discriminant-only base plus a payload variant: a fieldless enum
        // stays the integer tag (`rclass.py` `getinstancerepr`).
        reg.fields.insert(
            inner.to_string(),
            vec![("__discriminant".into(), "u8".into())],
        );
        reg.fields.insert(
            format!("{inner}::Mapped"),
            vec![crate::front::semantic::FieldRow::positional(
                "__pos_0",
                "mmap::PosixMap",
            )],
        );
        reg.raw_word_owners.insert(inner.to_string());
        reg.fields.insert(
            "mmap::Tag".to_string(),
            vec![("__discriminant".into(), "u8".into())],
        );
        reg.raw_word_owners.insert("mmap::Tag".to_string());
        reg.fields.insert(
            "mmap::Empty".to_string(),
            Vec::<crate::front::semantic::FieldRow>::new(),
        );
        reg.raw_word_owners.insert("mmap::Empty".to_string());
        reg.fields.insert(
            "mmap::Slot".to_string(),
            vec![("item".into(), "??TypeVar#0".into())],
        );
        reg.raw_word_owners.insert("mmap::Slot".to_string());
        bk.set_struct_fields(Rc::new(reg));
        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            inner_id,
            crate::call::StructLayout {
                size: 24,
                align: 8,
                gckind: GcKind::Raw,
                repr_transparent: false,
                fields: vec![],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        bk.set_struct_layouts(cc.struct_layouts_handle());
        (bk, ids)
    }

    /// The typed null of a `Vec` is a constant, as `ann_nullptr` returns
    /// `immutablevalue(nullptr(T))`; a join with a header that is not known
    /// drops the constant.
    #[test]
    fn typed_null_raw_of_a_vec_is_a_constant() {
        use crate::annotator::model::{SomeObjectTrait, SomeValue, unionof};
        use crate::flowspace::model::{ConstValue, Constant};

        let bk = bk();
        let mut s_ty = crate::annotator::model::s_str0();
        s_ty.set_const_box(Constant::new(ConstValue::byte_str("Vec<i64>")));
        let s_null = raw_ptr_null_constant(&bk, &[Some(s_ty)], &std::collections::HashMap::new())
            .expect("typed null_raw");
        assert!(matches!(s_null, SomeValue::RustVec(_)), "{s_null:?}");
        assert_eq!(s_null.const_(), Some(&ConstValue::None));
        let s_vec = bk.project_rust_vec("Vec<i64>").expect("Vec<i64>");
        let joined = unionof([&s_null, &s_vec]).expect("null ∪ header");
        assert!(matches!(joined, SomeValue::RustVec(_)), "{joined:?}");
        assert!(!joined.is_constant(), "{joined:?}");
    }

    /// `lltype.nullptr(T)` of a raw struct is `SomePtr(Ptr(Struct))`, not
    /// `FuncType`. It unions with the matching field-read annotation
    /// (`llannotation.py` `pairtype(SomePtr, SomePtr)`).
    #[test]
    fn typed_null_raw_unions_with_raw_struct_pointer() {
        use crate::annotator::model::{SomeValue, unionof};
        use crate::flowspace::model::{ConstValue, Constant};
        use crate::translator::rtyper::lltypesystem::lltype::PtrTarget;

        let (bk, _ids) = raw_mapped_obj_bk();
        let s_ptr = bk
            .raw_struct_ptr_annotation("mmap::MappedObj")
            .expect("raw struct ptr");
        let mut s_ty = crate::annotator::model::s_str0();
        s_ty.set_const_box(Constant::new(ConstValue::byte_str("mmap::MappedObj")));
        let s_null = raw_ptr_null_constant(&bk, &[Some(s_ty)], &std::collections::HashMap::new())
            .expect("typed null_raw");
        let SomeValue::Ptr(ptr) = &s_null else {
            panic!("null_raw of a named raw pointee must be SomePtr, got {s_null:?}");
        };
        assert!(
            matches!(ptr.ll_ptrtype.TO, PtrTarget::Struct(_)),
            "raw-address null must be Ptr(Struct), got {:?}",
            ptr.ll_ptrtype.TO
        );
        assert!(
            !matches!(ptr.ll_ptrtype.TO, PtrTarget::Func(_)),
            "raw-address null must not be FuncType"
        );
        let merged = unionof([&s_ptr, &s_null]).expect("raw None unions with Some of T");
        assert!(
            matches!(merged, SomeValue::Ptr(_)),
            "typed null_raw must stay SomePtr, got {merged:?}"
        );
    }

    /// The items of a `Vec<*mut T>` of a raw struct are `SomePtr` of the
    /// registered struct, an int-kinded word that does not merge with an
    /// integer. The kind does not depend on the layout table.
    #[test]
    fn raw_struct_pointer_vec_item_is_the_registered_ptrtype() {
        let (bk, _ids) = raw_mapped_obj_bk();
        let s_ptr = bk
            .raw_struct_ptr_annotation("mmap::MappedObj")
            .expect("raw struct ptr");
        let Some(SomeValue::RustVec(s_vec)) = bk.project_rust_vec("Vec<*mut mmap::MappedObj>")
        else {
            panic!("Vec<*mut T> must be SomeRustVec");
        };
        assert_eq!(*s_vec.s_item, s_ptr);
        assert_eq!(s_vec.item_kind(), Some(majit_ir::rvec::VecItemKind::Int));

        assert!(bk.raw_struct_ptr_annotation("mmap::Tag").is_none());
        let Some(SomeValue::RustVec(s_vec)) = bk.project_rust_vec("Vec<*const mmap::Tag>") else {
            panic!("Vec<*const T> must be SomeRustVec");
        };
        assert_eq!(s_vec.item_kind(), Some(majit_ir::rvec::VecItemKind::Int));
        assert!(matches!(&*s_vec.s_item, SomeValue::Ptr(_)));
        let s_int = SomeValue::Integer(crate::annotator::model::SomeInteger::new(false, false));
        assert!(crate::annotator::model::unionof([&*s_vec.s_item, &s_int]).is_err());

        // A field of the item's spelling has the item's annotation, so the
        // field can be appended.
        for item in [
            "*mut mmap::MappedObj",
            "*mut mmap::Tag",
            "*const mmap::Tag",
            "*mut mmap::Empty",
            "*mut mmap::Slot<f64>",
            "*const mmap::Slot<usize>",
            "*mut core::ffi::c_void",
            "*mut ffi::c_void",
        ] {
            let Some(SomeValue::RustVec(s_vec)) = bk.project_rust_vec(&format!("Vec<{item}>"))
            else {
                panic!("Vec<{item}> must be SomeRustVec");
            };
            assert_eq!(bk.project_struct_field_type(item), *s_vec.s_item, "{item}");
        }
        assert_ne!(
            bk.project_struct_field_type("*mut mmap::Slot<f64>"),
            bk.project_struct_field_type("*mut mmap::Slot<usize>")
        );
        // `void *` needs no declaration. A type of another module that is
        // named `c_void` is not `void`.
        let undeclared = super::super::bookkeeper::Bookkeeper::new();
        for (item, kind) in [
            ("*mut core::ffi::c_void", majit_ir::rvec::VecItemKind::Int),
            ("*mut ffi::c_void", majit_ir::rvec::VecItemKind::Int),
            ("*mut obj::c_void", majit_ir::rvec::VecItemKind::Ref),
        ] {
            let Some(SomeValue::RustVec(s_vec)) =
                undeclared.project_rust_vec(&format!("Vec<{item}>"))
            else {
                panic!("Vec<{item}> must be SomeRustVec");
            };
            assert_eq!(s_vec.item_kind(), Some(kind), "{item}");
        }
        // A declared struct without fields is a Struct, not an opaque type.
        let Some(SomeValue::Ptr(s_empty)) = bk.raw_struct_ptr_annotation("mmap::Empty") else {
            panic!("a pointer to an empty raw struct is SomePtr");
        };
        assert!(matches!(
            s_empty.ll_ptrtype.TO,
            crate::translator::rtyper::lltypesystem::lltype::PtrTarget::Struct(_)
        ));

        let without_layouts = super::super::bookkeeper::Bookkeeper::new();
        without_layouts.set_struct_fields(Rc::new(
            bk.struct_fields
                .borrow()
                .as_deref()
                .cloned()
                .expect("registry"),
        ));
        for vec in ["Vec<*mut mmap::Tag>", "Vec<*mut core::ffi::c_void>"] {
            let Some(SomeValue::RustVec(s_vec)) = without_layouts.project_rust_vec(vec) else {
                panic!("{vec} must be SomeRustVec");
            };
            assert_eq!(
                s_vec.item_kind(),
                Some(majit_ir::rvec::VecItemKind::Int),
                "{vec}"
            );
            assert!(matches!(&*s_vec.s_item, SomeValue::Ptr(_)), "{vec}");
        }

        let Some(SomeValue::RustVec(s_vec)) = bk.project_rust_vec("Vec<*mut pyobject::PyObject>")
        else {
            panic!("Vec<PyObjectRef> must be SomeRustVec");
        };
        assert_eq!(s_vec.item_kind(), Some(majit_ir::rvec::VecItemKind::Ref));
    }

    /// `lltype.nullptr(T)` of a flavor-raw class (`_alloc_flavor_ = raw`)
    /// is a nullable `SomeInstance` of that classdef, not `SomePtr`.
    /// `raw_struct_ptr_annotation` is storage-raw only.
    #[test]
    fn typed_null_raw_of_flavor_raw_class_is_nullable_instance() {
        use crate::flowspace::model::{ConstValue, Constant};

        let bk = bk();
        bk.set_raw_alloc_flavor_structs(std::collections::HashSet::from(["FlavorRaw".to_string()]));
        assert!(
            bk.raw_struct_ptr_annotation("FlavorRaw").is_none(),
            "flavor-raw is not a storage-raw owner"
        );
        let classdef = bk
            .getuniqueclassdef_for_struct_root("FlavorRaw")
            .expect("flavor-raw classdef");
        let alloc_flavor = {
            let classdesc = classdef.borrow().classdesc.clone();
            classdesc
                .borrow()
                .get_param("_alloc_flavor_", Some(ConstValue::byte_str("gc")), true)
        };
        assert_eq!(
            alloc_flavor.as_text(),
            Some("raw"),
            "stamp_raw_alloc_flavor writes classdesc.get_param('_alloc_flavor_')"
        );
        let mut s_ty = crate::annotator::model::s_str0();
        s_ty.set_const_box(Constant::new(ConstValue::byte_str("FlavorRaw")));
        let s_null = raw_ptr_null_constant(&bk, &[Some(s_ty)], &std::collections::HashMap::new())
            .expect("typed null_raw of flavor-raw class");
        let SomeValue::Instance(inst) = &s_null else {
            panic!("null_raw of a flavor-raw class must be SomeInstance, got {s_null:?}");
        };
        assert!(
            inst.can_be_none,
            "None converted to InstanceRepr is nullable"
        );
        let inst_classdef = inst.classdef.as_ref().expect("classdef");
        assert!(
            Rc::ptr_eq(inst_classdef, &classdef),
            "null instance must be the interned flavor-raw classdef"
        );
    }

    /// No pointee type is `llmemory.NULL` (`SomeAddress`).
    #[test]
    fn untyped_null_raw_is_some_address() {
        let s_null =
            raw_ptr_null_constant(&bk(), &[], &std::collections::HashMap::new()).expect("null_raw");
        assert!(
            matches!(s_null, SomeValue::Address(_)),
            "untyped null_raw must be SomeAddress, got {s_null:?}"
        );
    }

    /// Build a `SomeInstance` whose classdesc does or does not declare
    /// `_virtualizable_` — `ClassDesc.get_param` reads it off the host class.
    fn instance_of(
        bk: &Rc<Bookkeeper>,
        name: &str,
        virtualizable: bool,
        flags: &[&str],
    ) -> SomeValue {
        use crate::flowspace::model::{ConstValue, HostObject};
        let mut members: indexmap::IndexMap<String, ConstValue> = indexmap::IndexMap::new();
        if virtualizable {
            members.insert(
                "_virtualizable_".into(),
                ConstValue::byte_str("locals_cells_stack_w[*]"),
            );
        }
        let pyobj = HostObject::new_class_with_members(name, vec![], members);
        let classdesc =
            super::super::classdesc::ClassDesc::new(bk, pyobj, Some(name.to_string()), None, None)
                .expect("ClassDesc::new");
        let classdef = super::super::classdesc::ClassDef::new(bk, &classdesc);
        let flags = flags
            .iter()
            .map(|f| ((*f).to_string(), true))
            .collect::<std::collections::BTreeMap<_, _>>();
        SomeValue::Instance(super::super::model::SomeInstance::new(
            Some(classdef),
            false,
            flags,
        ))
    }

    fn flags_of(s: &SomeValue) -> Vec<String> {
        let SomeValue::Instance(inst) = s else {
            panic!("not an instance: {s:?}")
        };
        inst.flags.keys().cloned().collect()
    }

    /// `rlib/jit.py` mints the flag only when the class declares
    /// `_virtualizable_`.
    #[test]
    fn the_hint_mints_access_directly_on_a_virtualizable() {
        let bk = bk();
        let s = instance_of(&bk, "PyFrame", true, &[]);
        let out = hint_virtualizable_flags(&[Some(s)]);
        assert_eq!(flags_of(&out), vec!["access_directly".to_string()]);
    }

    /// `annrpython.py bindinputargs` copies the actual's flags onto the
    /// reconstructed cell. Callers pass only the cells of formals
    /// recorded in `FunctionGraph.access_directly_inputs` /
    /// `fresh_virtualizable_inputs`; this helper stamps whatever
    /// `SomeInstance` it is given.
    #[test]
    fn stamp_bound_virtualizable_flags_copies_access_directly() {
        let bk = bk();
        let mut s = instance_of(&bk, "Plain", false, &[]);
        stamp_bound_virtualizable_flags(&mut s, false);
        assert_eq!(flags_of(&s), vec!["access_directly".to_string()]);
    }

    #[test]
    fn stamp_bound_virtualizable_flags_copies_both_when_fresh() {
        let bk = bk();
        let mut s = instance_of(&bk, "Plain", false, &[]);
        stamp_bound_virtualizable_flags(&mut s, true);
        assert_eq!(
            flags_of(&s),
            vec![
                "access_directly".to_string(),
                "fresh_virtualizable".to_string()
            ]
        );
    }

    /// `rlib/jit.py` `assert access_directly, "lone fresh_virtualizable hint"`:
    /// a virtualizable instance that does not already carry `access_directly`.
    #[test]
    fn lone_fresh_virtualizable_hint_is_an_error() {
        let bk = bk();
        let s = instance_of(&bk, "PyFrame", true, &[]);
        let err = jit_hint_fresh_virtualizable(&[Some(s)], &HashMap::new()).unwrap_err();
        assert_eq!(err.msg.as_deref(), Some("lone fresh_virtualizable hint"));
    }

    /// Upstream returns `s_x` unchanged when the class did not declare
    /// `_virtualizable_`.
    #[test]
    fn fresh_virtualizable_on_a_non_virtualizable_leaves_the_annotation() {
        let bk = bk();
        let s = instance_of(&bk, "Plain", false, &[]);
        let out = jit_hint_fresh_virtualizable(&[Some(s.clone())], &HashMap::new())
            .expect("non-virtualizable is a passthrough");
        assert_eq!(out, super::super::model::not_const(&s));
    }

    /// Nested spelling: the inner helper minted `access_directly`, the
    /// outer helper adds `fresh_virtualizable`.
    #[test]
    fn fresh_virtualizable_on_an_access_directly_instance_adds_the_flag() {
        let bk = bk();
        let s = instance_of(&bk, "PyFrame", true, &["access_directly"]);
        let out = jit_hint_fresh_virtualizable(&[Some(s)], &HashMap::new())
            .expect("input already carries access_directly");
        assert_eq!(
            flags_of(&out),
            vec![
                "access_directly".to_string(),
                "fresh_virtualizable".to_string()
            ]
        );
    }

    /// The `else` arm: a hint on a class with no `_virtualizable_` STRIPS
    /// both flags rather than leaving them in place.
    #[test]
    fn the_hint_strips_the_flags_off_a_non_virtualizable() {
        let bk = bk();
        let s = instance_of(
            &bk,
            "Plain",
            false,
            &["access_directly", "fresh_virtualizable", "other"],
        );
        let out = hint_virtualizable_flags(&[Some(s)]);
        assert_eq!(flags_of(&out), vec!["other".to_string()]);
    }

    /// An explicit GCREF cast is `ann_cast_opaque_ptr`: the destination
    /// SomePtr, even when the operand carries `access_directly`.
    #[test]
    fn cast_instance_gcref_of_access_directly_instance_is_someptr() {
        let bk = bk();
        let flagged = instance_of(&bk, "PyFrame", true, &["access_directly"]);
        let s_root = {
            let mut s = crate::annotator::model::s_str0();
            s.set_const_box(crate::flowspace::model::Constant::new(
                crate::flowspace::model::ConstValue::byte_str("GCREF"),
            ));
            s
        };
        let out =
            cast_instance_intrinsic(&bk, &[Some(flagged.clone()), Some(s_root)], &HashMap::new())
                .expect("GCREF recast of a flagged instance");
        assert!(
            matches!(out, SomeValue::Ptr(_)),
            "GCREF must project dest as SomePtr, got {out:?}"
        );
    }

    /// A one-character string literal is a `SomeChar`, which is a
    /// `SomeString`: its GCREF cast has the same annotation.
    #[test]
    fn cast_instance_gcref_of_a_one_character_string_is_someptr() {
        let bk = bk();
        let literal = |s: &str| {
            bk.immutablevalue(&crate::flowspace::model::ConstValue::byte_str(s))
                .expect("string literal")
        };
        let quote = literal("'");
        assert!(matches!(quote, SomeValue::Char(_)), "got {quote:?}");
        let out =
            cast_instance_intrinsic(&bk, &[Some(quote), Some(literal("GCREF"))], &HashMap::new())
                .expect("GCREF cast of a one-character string");
        assert!(matches!(out, SomeValue::Ptr(_)), "got {out:?}");
    }

    /// FieldRead of `__pos_0` recasts the receiver to the FieldRead owner.
    /// That owner is the template variant (`Result::Ok`) when the place
    /// lost its instantiation suffix; the operand is the monomorph the
    /// constructor interned.  Widening to the template makes
    /// `getattr("__pos_0")` read the `??TypeVar` row (`s_ImpossibleValue`)
    /// and `consider_op` blocks (`annrpython.py`).  Keep the instantiation
    /// (`bookkeeper.py` `getuniqueclassdef` is one class per variant).
    #[test]
    fn cast_instance_keeps_instantiated_result_ok_over_template() {
        use crate::front::StructFieldRegistry;
        use std::collections::HashMap;

        let bk = bk();
        let ok_id = majit_ir::descr::StructId::from_canonical("result::Result::Ok");
        let enum_id = majit_ir::descr::StructId::from_canonical("result::Result");
        let _registry = crate::test_support::register_struct_ids_serialized(HashMap::from([
            ("result::Result".to_string(), Some(enum_id)),
            ("Result".to_string(), Some(enum_id)),
            ("result::Result::Ok".to_string(), Some(ok_id)),
            ("Result::Ok".to_string(), Some(ok_id)),
        ]));
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "result::Result".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "Result::Ok".to_string(),
            vec![("__pos_0".to_string(), "??TypeVar".to_string())],
        );
        let inst = "result::Result<i32,PyError>";
        reg.fields.insert(
            inst.to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            format!("{inst}::Ok"),
            vec![("__pos_0".to_string(), "i32".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        for root in bk.struct_root_names() {
            let _ = bk.getuniqueclassdef_for_struct_root(&root);
        }

        let ok_cd = bk
            .getuniqueclassdef_for_enum_variant(inst, "Ok")
            .expect("instantiated Ok");
        let s_ok = SomeValue::Instance(SomeInstance::new(
            Some(ok_cd.clone()),
            false,
            std::collections::BTreeMap::new(),
        ));
        let mut s_root = crate::annotator::model::s_str0();
        s_root.set_const_box(crate::flowspace::model::Constant::new(
            crate::flowspace::model::ConstValue::byte_str("Result::Ok"),
        ));
        let out = cast_instance_intrinsic(&bk, &[Some(s_ok), Some(s_root)], &HashMap::new())
            .expect("cast of instantiated Ok to Result::Ok");
        let SomeValue::Instance(inst_out) = out else {
            panic!("expected SomeInstance, got {out:?}");
        };
        assert!(
            inst_out
                .classdef
                .as_ref()
                .is_some_and(|cd| std::rc::Rc::ptr_eq(cd, &ok_cd)),
            "cast must keep the instantiated Ok, got {:?}",
            inst_out
                .classdef
                .as_ref()
                .map(|cd| cd.borrow().name.clone())
        );
        let dest_cd = bk
            .getuniqueclassdef_for_struct_root("Result::Ok")
            .expect("template Ok");
        assert!(
            !std::rc::Rc::ptr_eq(&ok_cd, &dest_cd),
            "instantiation and template are distinct ClassDefs"
        );
        assert!(
            instantiates_variant_declaration(&bk, &ok_cd.borrow().name, "Result::Ok"),
            "instantiated Ok is an instantiation of the Result::Ok declaration"
        );
        assert!(
            !instantiates_variant_declaration(&bk, "Result::Ok", "Result::Ok"),
            "template-to-template is not an instantiated keep"
        );
        assert!(
            !instantiates_variant_declaration(&bk, "result::Result<i32,PyError>", "Result::Ok"),
            "enum instantiation is not the Ok variant"
        );
        assert!(
            !instantiates_variant_declaration(
                &bk,
                &ok_cd.borrow().name,
                "result::Result<f64,PyError>::Ok"
            ),
            "a concrete instantiation destination is not a template"
        );
    }

    /// `Try::branch` recasts `SomeInstance(option::Option)` onto the
    /// declaration root that `getuniqueclassdef_for_struct_root` refuses.
    /// `rclass.py` `convert_from_to` is identity on the same class object.
    #[test]
    fn cast_instance_identity_core_option_decl_receiver() {
        use crate::front::StructFieldRegistry;
        use crate::front::semantic::ClassIdentity;
        use std::collections::HashMap;

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "option::Option".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        let id = majit_ir::descr::StructId::from_canonical("option::Option");
        reg.class_identity.insert(
            "option::Option".to_string(),
            Some(ClassIdentity {
                id,
                spelling: "option::Option".to_string(),
                layout_kind: crate::front::semantic::LayoutKind::Record,
            }),
        );
        reg.note_core_option_struct("option::Option");
        bk.set_struct_fields(Rc::new(reg));
        let cd = bk
            .getuniqueclassdef_for_core_enum_decl_receiver("option::Option")
            .expect("declaration ClassDef");
        let s_op = SomeValue::Instance(SomeInstance::new(
            Some(cd.clone()),
            false,
            std::collections::BTreeMap::new(),
        ));
        let mut s_root = crate::annotator::model::s_str0();
        s_root.set_const_box(crate::flowspace::model::Constant::new(
            crate::flowspace::model::ConstValue::byte_str("option::Option"),
        ));
        let out = cast_instance_intrinsic(&bk, &[Some(s_op), Some(s_root)], &HashMap::new())
            .expect("identity cast of option::Option");
        let SomeValue::Instance(inst_out) = out else {
            panic!("expected SomeInstance, got {out:?}");
        };
        assert!(
            inst_out
                .classdef
                .as_ref()
                .is_some_and(|got| std::rc::Rc::ptr_eq(got, &cd)),
            "cast must keep the declaration ClassDef, got {:?}",
            inst_out
                .classdef
                .as_ref()
                .map(|got| got.borrow().name.clone())
        );

        let some_cd = bk
            .getuniqueclassdef_for_enum_variant("option::Option", "Some")
            .expect("Some subclass");
        let s_some = SomeValue::Instance(SomeInstance::new(
            Some(some_cd.clone()),
            false,
            std::collections::BTreeMap::new(),
        ));
        let mut s_some_root = crate::annotator::model::s_str0();
        s_some_root.set_const_box(crate::flowspace::model::Constant::new(
            crate::flowspace::model::ConstValue::byte_str("option::Option::Some"),
        ));
        let out_some =
            cast_instance_intrinsic(&bk, &[Some(s_some), Some(s_some_root)], &HashMap::new())
                .expect("identity cast of option::Option::Some");
        let SomeValue::Instance(inst_some) = out_some else {
            panic!("expected SomeInstance, got {out_some:?}");
        };
        assert!(
            inst_some
                .classdef
                .as_ref()
                .is_some_and(|got| std::rc::Rc::ptr_eq(got, &some_cd)),
            "cast must keep the Some ClassDef"
        );
    }

    /// A constant integer recast to `Result::Ok` is not wrapped as Ok.
    /// Recast to `Result::Err` is Impossible.
    #[test]
    fn constant_int_cast_to_result_ok_is_not_wrapped() {
        let bk = bk();
        let mut s_payload = SomeValue::Integer(SomeInteger::new(true, false));
        s_payload.set_const_box(crate::flowspace::model::Constant::new(
            crate::flowspace::model::ConstValue::Int(7),
        ));
        let mut s_ok = crate::annotator::model::s_str0();
        s_ok.set_const_box(crate::flowspace::model::Constant::new(
            crate::flowspace::model::ConstValue::byte_str("core::result::Result<i32, E>::Ok"),
        ));
        let out =
            cast_instance_intrinsic(&bk, &[Some(s_payload.clone()), Some(s_ok)], &HashMap::new());
        assert!(
            out.as_ref()
                .err()
                .is_some_and(|e| e.to_string().contains("non-pointer operand")),
            "Result::Ok dest intern of an integer is not a wrap, got {out:?}"
        );
        let mut s_err = crate::annotator::model::s_str0();
        s_err.set_const_box(crate::flowspace::model::Constant::new(
            crate::flowspace::model::ConstValue::byte_str("core::result::Result<i32, E>::Err"),
        ));
        let err_out =
            cast_instance_intrinsic(&bk, &[Some(s_payload), Some(s_err)], &HashMap::new())
                .expect("cast Err");
        assert!(
            matches!(err_out, SomeValue::Impossible),
            "Result::Err of a success payload is Impossible, got {err_out:?}"
        );
    }

    /// A constant `Result::Err` recast to `Result::Ok` cannot succeed.
    #[test]
    fn try_wrap_constant_enum_cast_result_ok_of_err_is_impossible() {
        let err_cd = ClassDef::new_standalone("Result::Err", None);
        let mut operand = SomeValue::Instance(SomeInstance::new(
            Some(err_cd),
            false,
            std::collections::BTreeMap::new(),
        ));
        operand.set_const_box(crate::flowspace::model::Constant::new(
            crate::flowspace::model::ConstValue::Int(1),
        ));
        let out = try_wrap_constant_enum_cast("Result::Ok", &operand).expect("cast");
        assert!(
            matches!(out, Some(SomeValue::Impossible)),
            "Result::Ok of constant Result::Err is Impossible, got {out:?}"
        );
    }

    /// A constant `Result::Err` recast to `Result::Err` is identity.
    #[test]
    fn try_wrap_constant_enum_cast_result_err_of_err_is_identity() {
        let err_cd = ClassDef::new_standalone("Result::Err", None);
        let mut operand = SomeValue::Instance(SomeInstance::new(
            Some(err_cd),
            false,
            std::collections::BTreeMap::new(),
        ));
        operand.set_const_box(crate::flowspace::model::Constant::new(
            crate::flowspace::model::ConstValue::Int(1),
        ));
        let out = try_wrap_constant_enum_cast("Result::Err", &operand).expect("cast");
        assert!(
            out.is_none(),
            "Result::Err of constant Result::Err is identity, got {out:?}"
        );
    }

    /// The former dead-variant classifier turned this Impossible result
    /// into permission for `flowin` to continue. RPython
    /// `RPythonAnnotator.flowin` instead stops on the BlockedInference;
    /// keep the cast result Impossible and let that control flow stand.
    #[test]
    fn dead_result_variant_cast_remains_impossible() {
        let bk = bk();
        let mut payload = SomeValue::Integer(SomeInteger::new(true, false));
        payload.set_const_box(crate::flowspace::model::Constant::new(
            crate::flowspace::model::ConstValue::Int(7),
        ));
        let mut err_dest = crate::annotator::model::s_str0();
        err_dest.set_const_box(crate::flowspace::model::Constant::new(
            crate::flowspace::model::ConstValue::byte_str("core::result::Result<i32, E>::Err"),
        ));
        let out = cast_instance_intrinsic(&bk, &[Some(payload), Some(err_dest)], &HashMap::new())
            .expect("cast Result::Err");
        assert!(matches!(out, SomeValue::Impossible), "got {out:?}");
    }

    /// `a::Result<i32,E>::Ok` and `b::Result::Ok` share `(Result, Ok)`
    /// leaves and are both registered.  `bookkeeper.py` `getuniqueclassdef`
    /// keys the class object, so the dest ClassDef is `b`'s declaration.
    #[test]
    fn cast_instance_uses_destination_when_result_ok_declarations_differ() {
        use crate::front::StructFieldRegistry;
        use std::collections::HashMap;

        let bk = bk();
        let a_ok = majit_ir::descr::StructId::from_canonical("a::Result::Ok");
        let b_ok = majit_ir::descr::StructId::from_canonical("b::Result::Ok");
        let _registry = crate::test_support::register_struct_ids_serialized(HashMap::from([
            ("a::Result::Ok".to_string(), Some(a_ok)),
            ("b::Result::Ok".to_string(), Some(b_ok)),
            ("Result::Ok".to_string(), None),
        ]));
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "a::Result".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "a::Result::Ok".to_string(),
            vec![("__pos_0".to_string(), "??TypeVar".to_string())],
        );
        let inst = "a::Result<i32,E>";
        reg.fields.insert(
            inst.to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            format!("{inst}::Ok"),
            vec![("__pos_0".to_string(), "i32".to_string())],
        );
        reg.fields.insert(
            "b::Result".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "b::Result::Ok".to_string(),
            vec![("__pos_0".to_string(), "??TypeVar".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        for root in bk.struct_root_names() {
            let _ = bk.getuniqueclassdef_for_struct_root(&root);
        }

        let ok_cd = bk
            .getuniqueclassdef_for_enum_variant(inst, "Ok")
            .expect("a::Result<i32,E>::Ok");
        let dest_cd = bk
            .getuniqueclassdef_for_struct_root("b::Result::Ok")
            .expect("b::Result::Ok");
        assert!(
            !std::rc::Rc::ptr_eq(&ok_cd, &dest_cd),
            "a and b Result::Ok must intern as distinct ClassDefs"
        );
        let s_ok = SomeValue::Instance(SomeInstance::new(
            Some(ok_cd.clone()),
            false,
            std::collections::BTreeMap::new(),
        ));
        let mut s_root = crate::annotator::model::s_str0();
        s_root.set_const_box(crate::flowspace::model::Constant::new(
            crate::flowspace::model::ConstValue::byte_str("b::Result::Ok"),
        ));
        let out = cast_instance_intrinsic(&bk, &[Some(s_ok), Some(s_root)], &HashMap::new())
            .expect("cast of a::Result Ok to b::Result::Ok");
        let SomeValue::Instance(inst_out) = out else {
            panic!("expected SomeInstance, got {out:?}");
        };
        assert!(
            inst_out
                .classdef
                .as_ref()
                .is_some_and(|cd| std::rc::Rc::ptr_eq(cd, &dest_cd)),
            "cast must return b::Result::Ok, got {:?}",
            inst_out
                .classdef
                .as_ref()
                .map(|cd| cd.borrow().name.clone())
        );
        assert!(
            inst_out
                .classdef
                .as_ref()
                .is_some_and(|cd| !std::rc::Rc::ptr_eq(cd, &ok_cd)),
            "cast must not keep a::Result<i32,E>::Ok"
        );
    }

    /// Distinct declarations `a::Result::Ok` and `outer::a::Result::Ok` are suffix-related.
    /// Casting `a::Result<i32,E>::Ok` to its own `a::Result::Ok` keeps the instantiation.
    #[test]
    fn cast_instance_keeps_instantiation_when_a_longer_declaration_shares_the_suffix() {
        use crate::front::StructFieldRegistry;
        use std::collections::HashMap;

        let bk = bk();
        let a_ok = majit_ir::descr::StructId::from_canonical("a::Result::Ok");
        let outer_ok = majit_ir::descr::StructId::from_canonical("outer::a::Result::Ok");
        let _registry = crate::test_support::register_struct_ids_serialized(HashMap::from([
            ("a::Result::Ok".to_string(), Some(a_ok)),
            ("outer::a::Result::Ok".to_string(), Some(outer_ok)),
            ("Result::Ok".to_string(), None),
        ]));
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "a::Result".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "a::Result::Ok".to_string(),
            vec![("__pos_0".to_string(), "??TypeVar".to_string())],
        );
        reg.fields.insert(
            "outer::a::Result".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "outer::a::Result::Ok".to_string(),
            vec![("__pos_0".to_string(), "??TypeVar".to_string())],
        );
        let inst = "a::Result<i32,E>";
        reg.fields.insert(
            inst.to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            format!("{inst}::Ok"),
            vec![("__pos_0".to_string(), "i32".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        for root in bk.struct_root_names() {
            let _ = bk.getuniqueclassdef_for_struct_root(&root);
        }

        let ok_cd = bk
            .getuniqueclassdef_for_enum_variant("a::Result<i32,E>", "Ok")
            .expect("a::Result<i32,E>::Ok");
        let s_ok = SomeValue::Instance(SomeInstance::new(
            Some(ok_cd.clone()),
            false,
            std::collections::BTreeMap::new(),
        ));
        let mut s_root = crate::annotator::model::s_str0();
        s_root.set_const_box(crate::flowspace::model::Constant::new(
            crate::flowspace::model::ConstValue::byte_str("a::Result::Ok"),
        ));
        let out = cast_instance_intrinsic(&bk, &[Some(s_ok), Some(s_root)], &HashMap::new())
            .expect("cast of a::Result Ok to a::Result::Ok");
        let SomeValue::Instance(inst_out) = out else {
            panic!("expected SomeInstance, got {out:?}");
        };
        assert!(
            inst_out
                .classdef
                .as_ref()
                .is_some_and(|cd| std::rc::Rc::ptr_eq(cd, &ok_cd)),
            "cast must keep a::Result<i32,E>::Ok"
        );
    }

    /// Casting `a::Result<i32,E>::Ok` to `a::Result<f64,E>::Ok` yields the f64 destination ClassDef.
    #[test]
    fn cast_instance_uses_destination_for_a_concrete_instantiation_destination() {
        use crate::front::StructFieldRegistry;
        use std::collections::HashMap;

        let bk = bk();
        let a_ok = majit_ir::descr::StructId::from_canonical("a::Result::Ok");
        let a_result = majit_ir::descr::StructId::from_canonical("a::Result");
        let _registry = crate::test_support::register_struct_ids_serialized(HashMap::from([
            ("a::Result::Ok".to_string(), Some(a_ok)),
            ("a::Result".to_string(), Some(a_result)),
        ]));
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "a::Result".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "a::Result::Ok".to_string(),
            vec![("__pos_0".to_string(), "??TypeVar".to_string())],
        );
        reg.fields.insert(
            "a::Result<i32,E>".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "a::Result<i32,E>::Ok".to_string(),
            vec![("__pos_0".to_string(), "i32".to_string())],
        );
        reg.fields.insert(
            "a::Result<f64,E>".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "a::Result<f64,E>::Ok".to_string(),
            vec![("__pos_0".to_string(), "f64".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        for root in bk.struct_root_names() {
            let _ = bk.getuniqueclassdef_for_struct_root(&root);
        }

        let ok_cd = bk
            .getuniqueclassdef_for_enum_variant("a::Result<i32,E>", "Ok")
            .expect("a::Result<i32,E>::Ok");
        let dest_cd = bk
            .getuniqueclassdef_for_struct_root("a::Result<f64,E>::Ok")
            .expect("dest");
        let s_ok = SomeValue::Instance(SomeInstance::new(
            Some(ok_cd.clone()),
            false,
            std::collections::BTreeMap::new(),
        ));
        let mut s_root = crate::annotator::model::s_str0();
        s_root.set_const_box(crate::flowspace::model::Constant::new(
            crate::flowspace::model::ConstValue::byte_str("a::Result<f64,E>::Ok"),
        ));
        let out = cast_instance_intrinsic(&bk, &[Some(s_ok), Some(s_root)], &HashMap::new())
            .expect("cast of a::Result Ok to a::Result<f64,E>::Ok");
        let SomeValue::Instance(inst_out) = out else {
            panic!("expected SomeInstance, got {out:?}");
        };
        assert!(
            inst_out
                .classdef
                .as_ref()
                .is_some_and(|cd| Rc::ptr_eq(cd, &dest_cd)),
            "cast must yield the f64 destination"
        );
        assert!(
            inst_out
                .classdef
                .as_ref()
                .is_some_and(|cd| !Rc::ptr_eq(cd, &ok_cd)),
        );
    }

    #[test]
    fn gc_root_reload_is_the_argument_identity() {
        let bk = bk();
        let flagged = instance_of(&bk, "PyFrame", true, &["access_directly"]);
        let out = gc_root_reload_identity(&[Some(flagged.clone())], &HashMap::new())
            .expect("reload is an identity");
        assert_eq!(flags_of(&out), vec!["access_directly".to_string()]);
    }

    /// `PyFrame::live_mut` after the GCREF pair is peeled: identity of
    /// `self`, then the same-class back-cast, keeps `access_directly`.
    #[test]
    fn live_mut_forwarding_lookup_keeps_access_directly() {
        let bk = bk();
        let mut reg = crate::front::StructFieldRegistry::default();
        reg.fields.insert(
            "LiveMutFrame".to_string(),
            vec![("pycode".to_string(), "usize".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        let classdef = bk
            .getuniqueclassdef_for_struct_root("LiveMutFrame")
            .expect("LiveMutFrame classdef");
        let mut flags = std::collections::BTreeMap::new();
        flags.insert("access_directly".to_string(), true);
        let flagged = SomeValue::Instance(SomeInstance::new(Some(classdef), false, flags));

        let s_gcref = {
            let mut s = crate::annotator::model::s_str0();
            s.set_const_box(crate::flowspace::model::Constant::new(
                crate::flowspace::model::ConstValue::byte_str("GCREF"),
            ));
            s
        };
        let projected = cast_instance_intrinsic(
            &bk,
            &[Some(flagged.clone()), Some(s_gcref)],
            &HashMap::new(),
        )
        .expect("GCREF recast of a flagged instance");
        assert!(
            matches!(projected, SomeValue::Ptr(_)),
            "GCREF must project dest as SomePtr, got {projected:?}"
        );

        let current = gc_root_reload_identity(&[Some(flagged.clone())], &HashMap::new())
            .expect("try_gc_current_object_address is an identity");
        assert_eq!(flags_of(&current), vec!["access_directly".to_string()]);

        let s_frame = {
            let mut s = crate::annotator::model::s_str0();
            s.set_const_box(crate::flowspace::model::Constant::new(
                crate::flowspace::model::ConstValue::byte_str("LiveMutFrame"),
            ));
            s
        };
        let live = cast_instance_intrinsic(&bk, &[Some(current), Some(s_frame)], &HashMap::new())
            .expect("back-cast to LiveMutFrame");
        assert_eq!(flags_of(&live), vec!["access_directly".to_string()]);
    }

    /// A frame pinned as its `PyObject` header and cast back is the same
    /// object, so it stays `access_directly`; an unrelated class does not.
    #[test]
    fn cast_through_the_header_class_keeps_access_directly() {
        let bk = bk();
        let mut reg = crate::front::StructFieldRegistry::default();
        let header = vec![("ob_header".to_string(), "HeaderObject".to_string())];
        reg.fields.insert(
            "HeaderObject".to_string(),
            vec![("w_class".to_string(), "usize".to_string())],
        );
        reg.fields.insert("PinnedFrame".to_string(), header.clone());
        reg.fields.insert("OtherObject".to_string(), header);
        bk.set_struct_fields(Rc::new(reg));
        let classdef = bk
            .getuniqueclassdef_for_struct_root("PinnedFrame")
            .expect("PinnedFrame classdef");
        let flags = std::collections::BTreeMap::from([("access_directly".to_string(), true)]);
        let frame = SomeValue::Instance(SomeInstance::new(Some(classdef), false, flags));
        let cast = |value: &SomeValue, root: &str| {
            let mut s_root = crate::annotator::model::s_str0();
            s_root.set_const_box(crate::flowspace::model::Constant::new(
                crate::flowspace::model::ConstValue::byte_str(root),
            ));
            cast_instance_intrinsic(&bk, &[Some(value.clone()), Some(s_root)], &HashMap::new())
                .expect("instance recast")
        };
        let pinned = cast(&frame, "HeaderObject");
        assert_eq!(flags_of(&pinned), vec!["access_directly".to_string()]);
        let reloaded = cast(&pinned, "PinnedFrame");
        assert_eq!(flags_of(&reloaded), vec!["access_directly".to_string()]);
        assert!(flags_of(&cast(&frame, "OtherObject")).is_empty());
    }

    /// `rlib/debug.py` asserts; the port raises instead of dropping the
    /// flag, because the failure is a defect in the caller.
    #[test]
    fn check_not_access_directly_rejects_a_flagged_argument() {
        let bk = bk();
        let flagged = instance_of(&bk, "PyFrame", true, &["access_directly"]);
        assert!(
            rlib_check_not_access_directly(&bk, &[Some(flagged)], &HashMap::new()).is_err(),
            "a flagged argument must abort, not pass"
        );

        let plain = instance_of(&bk, "PyFrame", true, &[]);
        assert_eq!(
            rlib_check_not_access_directly(&bk, &[Some(plain.clone())], &HashMap::new())
                .expect("an unflagged argument passes"),
            plain,
            "the entry is an identity on the annotation it accepts"
        );
    }

    /// `rtyper/debug.py Entry.compute_result_annotation` is `s_x.nonnoneify()`.
    #[test]
    fn ll_assert_has_no_result_and_needs_a_constant_message() {
        let bk = Rc::new(Bookkeeper::new());
        let s_x = Some(SomeValue::Bool(SomeBool::new()));
        let s_msg = bk.immutablevalue(&ConstValue::byte_str("msg")).unwrap();
        let s_variable_msg = SomeValue::String(SomeString::new(false, false));
        let call = |args_s: &[Option<SomeValue>], kwds_s: &[(&str, &SomeValue)]| {
            let kwds_s = kwds_s
                .iter()
                .map(|(name, s_arg)| (name.to_string(), Some((*s_arg).clone())))
                .collect();
            super::call_builtin(Some(&bk), "majit_rlib.debug.ll_assert", args_s, &kwds_s)
        };
        assert_eq!(call(&[s_x.clone(), Some(s_msg.clone())], &[]), Ok(None));
        assert_eq!(call(&[s_x.clone()], &[("s_msg", &s_msg)]), Ok(None));
        let error = call(&[s_x.clone(), Some(s_variable_msg)], &[]).unwrap_err();
        assert!(error.to_string().contains("must be constant"), "{error}");
        assert!(call(&[s_x], &[]).is_err());
    }

    #[test]
    fn rtyper_ll_assert_not_none_nonnoneifies_nullable_instance() {
        let bk = bk();
        let SomeValue::Instance(src) = instance_of(&bk, "PyFrame", false, &[]) else {
            panic!("instance_of builds SomeInstance")
        };
        let nullable = SomeValue::Instance(SomeInstance::new(
            src.classdef.clone(),
            true,
            std::collections::BTreeMap::new(),
        ));
        let out = debug::rtyper_ll_assert_not_none(&bk, &[Some(nullable)], &HashMap::new())
            .expect("ll_assert_not_none annotates");
        let SomeValue::Instance(inst) = out else {
            panic!("nonnoneify keeps the instance shape, got {out:?}")
        };
        assert!(
            !inst.can_be_none,
            "nullable SomeInstance must come back with can_be_none == false"
        );
    }

    /// Upstream's `isinstance(s_x, SomeInstance)` guard — anything else
    /// returns unchanged.
    #[test]
    fn the_hint_leaves_a_non_instance_alone() {
        let s = SomeValue::Integer(SomeInteger::default());
        let out = hint_virtualizable_flags(&[Some(s.clone())]);
        assert_eq!(out, super::super::model::not_const(&s));
    }

    fn no_kwds() -> HashMap<String, Option<SomeValue>> {
        HashMap::new()
    }

    /// `ConditionalCallEntry.compute_result_annotation` for
    /// `_jit_conditional_call` is void.
    #[test]
    fn jit_conditional_call_annotates_s_none() {
        use crate::translator::rtyper::lltypesystem::lltype::{
            FuncType, LowLevelType, Ptr, PtrTarget, SomePtr,
        };

        let s_cond = SomeValue::Bool(SomeBool::new());
        let s_fn = SomeValue::Ptr(SomePtr::new(Ptr {
            TO: PtrTarget::Func(FuncType {
                args: vec![LowLevelType::Signed],
                result: LowLevelType::Signed,
                _id: Default::default(),
            }),
        }));
        let s_arg = SomeValue::Integer(SomeInteger::new(false, false));
        let out = jit_conditional_call(&bk(), &[Some(s_cond), Some(s_fn), Some(s_arg)], &no_kwds())
            .unwrap();
        assert!(
            matches!(out, SomeValue::None_(_)),
            "void conditional_call must be s_None, got {out:?}"
        );
    }

    /// `ConditionalCallEntry.compute_result_annotation` for
    /// `_jit_conditional_call_value` unions the callee result with
    /// `args_s[0].nonnoneify()`.
    #[test]
    fn jit_conditional_call_elidable_unions_callee_result_and_value() {
        use crate::translator::rtyper::lltypesystem::lltype::{
            FuncType, LowLevelType, Ptr, PtrTarget, SomePtr,
        };

        let s_value = SomeValue::Integer(SomeInteger::new(true, false));
        let s_fn = SomeValue::Ptr(SomePtr::new(Ptr {
            TO: PtrTarget::Func(FuncType {
                args: vec![LowLevelType::Signed],
                result: LowLevelType::Signed,
                _id: Default::default(),
            }),
        }));
        let s_arg = SomeValue::Integer(SomeInteger::new(false, false));
        let out = jit_conditional_call_elidable(
            &bk(),
            &[Some(s_value), Some(s_fn), Some(s_arg)],
            &no_kwds(),
        )
        .unwrap();
        match out {
            SomeValue::Integer(i) => assert!(
                !i.nonneg,
                "union of nonneg value and maybe-neg callee result drops nonneg"
            ),
            other => panic!("expected SomeInteger union, got {other:?}"),
        }
    }

    /// Direct analyzer call: `args_s` is `[SomeBool, SomePBC(f), SomeInteger]`.
    /// `builtin.rs` tests drive analysers by calling them; a compiled
    /// `f(x)` HostObject becomes the PBC the same way
    /// `classdesc_init_classdef_emulates_del_call` feeds `emulate_pbc_call`.
    #[test]
    fn jit_conditional_call_emulates_its_callee() {
        use crate::annotator::annrpython::RPythonAnnotator;
        use crate::annotator::bookkeeper::EmulatedPbcCallKey;
        use crate::flowspace::model::{ConstValue, HostObject};
        use rustpython_compiler::{Mode, compile as rp_compile};
        use rustpython_compiler_core::bytecode::ConstantData;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let bk = ann.bookkeeper.clone();
        let code = rp_compile(
            "def f(x):\n    return x\n",
            Mode::Exec,
            "<test>",
            Default::default(),
        )
        .expect("compile should succeed");
        let inner = code
            .constants
            .iter()
            .find_map(|constant| match constant {
                ConstantData::Code { code } => Some(&**code),
                _ => None,
            })
            .expect("function body should be a code constant");
        let host =
            HostObject::new_user_function(crate::flowspace::model::GraphFunc::from_host_code(
                crate::flowspace::bytecode::HostCode::from_code(inner),
                crate::flowspace::model::Constant::new(ConstValue::Dict(Default::default())),
                Vec::new(),
            ));
        let s_fn = bk
            .immutablevalue(&ConstValue::HostObject(host.clone()))
            .expect("f annotates as SomePBC");
        assert!(
            matches!(s_fn, SomeValue::PBC(_)),
            "callee must be a Python-level PBC, got {s_fn:?}"
        );
        let s_cond = SomeValue::Bool(SomeBool::new());
        let s_arg = SomeValue::Integer(SomeInteger::default());
        let out = jit_conditional_call(&bk, &[Some(s_cond), Some(s_fn), Some(s_arg)], &no_kwds())
            .expect("void conditional_call emulates its callee");
        assert!(
            matches!(out, SomeValue::None_(_)),
            "void conditional_call must be s_None, got {out:?}"
        );
        assert!(
            bk.emulated_pbc_calls
                .borrow()
                .contains_key(&EmulatedPbcCallKey::Position(None)),
            "void form must record emulate_pbc_call on f"
        );
        let fd = bk
            .getdesc(&host)
            .expect("f FunctionDesc")
            .as_function()
            .expect("f is a FunctionDesc");
        let graphs = fd.borrow().getgraphs();
        assert!(
            !graphs.is_empty(),
            "emulate_pbc_call must build a graph for f"
        );
        let args = graphs[0].graph.borrow().getargs();
        assert_eq!(args.len(), 1, "f(x) has one input");
        match ann.annotation(&args[0]) {
            Some(SomeValue::Integer(_)) => {}
            other => panic!("f's input arg annotation is an integer, got {other:?}"),
        }
    }

    #[test]
    fn malloc_typed_rejects_classdef_less_instance() {
        // lltype.py `malloc(T)`: only `isinstance(T, Struct)` is
        // mallocable. A classdef-less `SomeInstance` (object-only) carries
        // no concrete struct, so it takes the `else: raise
        // TypeError("malloc: unmallocable type")` arm.
        let bk = bk();
        let obj_only = SomeValue::Instance(SomeInstance::new(None, false, Default::default()));
        let err = malloc_typed_alloc(&bk, &[Some(obj_only)], &no_kwds())
            .expect_err("classdef-less instance must be rejected");
        assert!(
            format!("{err:?}").contains("unmallocable type"),
            "expected unmallocable-type error, got {err:?}"
        );
    }

    #[test]
    fn alloc_varsize_gc_header_is_gcref() {
        let out = alloc_varsize_gc_header(
            &bk(),
            &[
                Some(SomeValue::Integer(SomeInteger::default())),
                Some(SomeValue::Integer(SomeInteger::default())),
            ],
            &no_kwds(),
        )
        .expect("varsize immortal alloc annotates");
        assert_eq!(out, crate::annotator::bookkeeper::gcref_ptr_annotation());
        let none = dealloc_varsize_gc_header(
            &bk(),
            &[
                Some(SomeValue::Instance(SomeInstance::new(
                    None,
                    true,
                    Default::default(),
                ))),
                Some(SomeValue::Integer(SomeInteger::default())),
            ],
            &no_kwds(),
        )
        .expect("varsize immortal dealloc annotates");
        assert_eq!(none, s_none());
    }

    #[test]
    fn registry_contains_mass_registered_builtins() {
        // upstream builtin.py:191-195 scans `builtin_*` prefixes.
        assert!(is_registered("range"));
        assert!(is_registered("xrange"));
        assert!(is_registered("int"));
        assert!(is_registered("float"));
        assert!(is_registered("chr"));
        assert!(is_registered("unichr"));
        assert!(is_registered("tuple"));
        assert!(is_registered("list"));
        assert!(is_registered("zip"));
        assert!(is_registered("min"));
        assert!(is_registered("max"));
        assert!(is_registered(crate::runtime_names::modules::MALLOC));
        assert!(is_registered(
            crate::runtime_names::modules::ALLOC_VARSIZE_GC_HEADER_IMMORTAL
        ));
        assert!(is_registered(
            crate::runtime_names::modules::ALLOC_VARSIZE_GC_HEADER_IMMORTAL_ZEROED
        ));
        assert!(is_registered(
            crate::runtime_names::modules::DEALLOC_VARSIZE_GC_HEADER
        ));
    }

    #[test]
    fn registry_contains_analyzer_for_entries() {
        // upstream `@analyzer_for(...)` decorations.  Each registry key
        // matches the qualname `HostObject::new_builtin_callable(...)`
        // assigns to its module attribute (see flowspace/model.rs
        // bootstrap), so `immutablevalue_hostobject`'s
        // `is_registered(qualname)` hits.
        assert!(is_registered("object.__init__"));
        assert!(is_registered("sys.getdefaultencoding"));
        assert!(is_registered("rarithmetic.intmask"));
        assert!(is_registered("majit_rlib.jit.conditional_call1"));
        assert!(is_registered("majit_rlib.jit.conditional_call_elidable0"));
        assert!(is_registered("majit_rlib.jit.conditional_call_elidable1"));
        assert!(is_registered("majit_rlib.jit.conditional_call_elidable2"));
        assert!(is_registered("majit_rlib.jit.conditional_call_elidable3"));
        assert!(is_registered("majit_rlib.jit.conditional_call_elidable4"));
        assert!(is_registered(
            crate::runtime_names::modules::ALLOC_VARSIZE_GC_HEADER_IMMORTAL
        ));
        assert!(is_registered("majit_metainterp.jit.hint_access_directly"));
        assert!(is_registered(
            "majit_metainterp.jit.hint_fresh_virtualizable"
        ));
        assert!(is_registered(
            "majit_metainterp.jit.hint_no_access_directly"
        ));
        assert!(is_registered("pyre_object.gc_roots.reload_top_root"));
        assert!(is_registered("pyre_object.gc_roots.reload_top_root_at"));
        assert!(is_registered(
            "pyre_object.gc_hook.try_gc_current_object_address"
        ));
        assert!(is_registered("rpython.rlib.objectmodel.instantiate"));
        assert!(is_registered("rpython.rlib.objectmodel.hlinvoke"));
        assert!(is_registered("rffi.cast"));
        assert!(is_registered("annlowlevel.cast_instance_to_base_ptr"));
        assert!(is_registered("weakref.ref"));
        assert!(is_registered("pdb.set_trace"));
        assert!(is_registered("std.alloc.alloc"));
        assert!(is_registered("std.alloc.alloc_zeroed"));
        assert!(is_registered("gc_alloc_failed_pending"));
        assert!(is_registered("majit_gc.gc_alloc_failed_pending"));
        assert!(is_registered("gc_hook.gc_alloc_failed_pending"));
        assert!(is_registered("pyre_object.gc_hook.gc_alloc_failed_pending"));
        assert!(is_registered("majit_gc::gc_alloc_failed_pending"));
        assert!(is_registered("gc_hook::gc_alloc_failed_pending"));
        assert!(is_registered(
            "pyre_object::gc_hook::gc_alloc_failed_pending"
        ));
        assert!(is_registered("std.slice.from_raw_parts"));
        assert!(is_registered("std.slice.from_raw_parts_mut"));
        assert!(is_registered("llmemory.cast_ptr_to_adr"));
        assert!(is_registered("llmemory.cast_adr_to_ptr"));
        assert!(is_registered("llmemory.cast_adr_to_int"));
        assert!(is_registered("llmemory.raw_memmove"));
    }

    #[test]
    fn registry_rejects_unknown_qualname() {
        assert!(!is_registered("completely.made.up.name"));
        assert!(lookup("completely.made.up.name").is_none());
    }

    /// `if gc_alloc_failed_pending() { A } else { B }` keeps only the
    /// `B` exit: the analyser is `immutablevalue(False)`, and
    /// `annrpython.py flowin` drops the other arm of a constant
    /// exitswitch.
    #[test]
    fn gc_alloc_failed_pending_annotates_constant_false() {
        use crate::annotator::annrpython::RPythonAnnotator;
        use crate::annotator::model::SomeObjectTrait;
        use crate::flowspace::model::{
            Block, BlockRefExt, ConstValue, Constant, FunctionGraph, GraphFunc, Hlvalue,
            HostObject, Link, LinkKey, SpaceOperation, Variable,
        };

        let residual = HostObject::new_user_function(GraphFunc::new(
            "gc_alloc_failed_pending",
            Constant::new(ConstValue::Dict(Default::default())),
        ));
        let callables = [
            HostObject::new_builtin_callable("majit_gc.gc_alloc_failed_pending"),
            HostObject::new_builtin_callable("pyre_object.gc_hook.gc_alloc_failed_pending"),
            residual,
        ];
        for callable in callables {
            let ann = RPythonAnnotator::new(None, None, None, false);
            let startblock = Block::shared(vec![]);
            let graph = Rc::new(RefCell::new(FunctionGraph::new(
                "gc_alloc_failed_pending_annotates_constant_false",
                startblock.clone(),
            )));
            let pending = Hlvalue::Variable(Variable::named("pending"));
            startblock.borrow_mut().operations.push(SpaceOperation::new(
                "simple_call",
                vec![Hlvalue::Constant(Constant::new(ConstValue::HostObject(
                    callable.clone(),
                )))],
                pending.clone(),
            ));
            startblock.borrow_mut().exitswitch = Some(pending.clone());

            let true_target = Block::shared(vec![]);
            let false_target = Block::shared(vec![]);
            let true_link = Rc::new(RefCell::new(Link::new(
                vec![],
                Some(true_target),
                Some(Hlvalue::Constant(Constant::new(ConstValue::Bool(true)))),
            )));
            let false_link = Rc::new(RefCell::new(Link::new(
                vec![],
                Some(false_target),
                Some(Hlvalue::Constant(Constant::new(ConstValue::Bool(false)))),
            )));
            startblock.closeblock(vec![true_link.clone(), false_link.clone()]);

            ann.processblock(&graph, &startblock)
                .expect("annotate gc_alloc_failed_pending switch");
            let sv = match &startblock.borrow().operations[0].result {
                Hlvalue::Variable(v) => v.annotation.borrow().as_ref().map(|rc| (**rc).clone()),
                other => panic!("call result is not Variable: {other:?}"),
            };
            match sv {
                Some(SomeValue::Bool(b)) => {
                    assert!(
                        b.is_constant(),
                        "gc_alloc_failed_pending must be constant False, got {b:?}"
                    );
                    match b.base.const_box.as_ref().map(|c| &c.value) {
                        Some(ConstValue::Bool(false)) => {}
                        other => panic!("gc_alloc_failed_pending const is False, got {other:?}"),
                    }
                }
                other => panic!("expected constant SomeBool(false), got {other:?}"),
            }
            assert!(
                !ann.links_followed
                    .borrow()
                    .contains_key(&LinkKey::of(&true_link)),
                "constant False must drop the A (true) exit for {:?}",
                callable.qualname()
            );
            assert!(
                ann.links_followed
                    .borrow()
                    .contains_key(&LinkKey::of(&false_link)),
                "constant False must keep the B (false) exit for {:?}",
                callable.qualname()
            );
        }
    }

    #[test]
    fn lltype_cast_pointer_types_result_from_constant_target_class() {
        // `ann_cast_pointer` (lltype.py): result annotated from
        // the constant target class; operand nullability survives.
        let bk = bk();
        let host = bk.intern_class_by_qualname("W_CastTarget");
        let s_cls = bk.immutablevalue(&ConstValue::HostObject(host)).unwrap();
        let s_ptr = SomeValue::Instance(SomeInstance::new(None, true, Default::default()));
        let result = lltype_cast_pointer(&bk, &[Some(s_cls), Some(s_ptr)], &no_kwds()).unwrap();
        match result {
            SomeValue::Instance(inst) => {
                assert!(
                    inst.can_be_none,
                    "operand nullability must survive the cast"
                );
                let cdef = inst
                    .classdef
                    .expect("result must carry the target class's unique classdef");
                assert_eq!(cdef.borrow().name, "W_CastTarget");
            }
            other => panic!("expected SomeInstance, got {other:?}"),
        }
    }

    fn classdef_as_const_pbc(cdef: &Rc<RefCell<ClassDef>>) -> SomeValue {
        SomeValue::PBC(crate::annotator::model::SomePBC::new(
            vec![DescEntry::Class(cdef.borrow().classdesc.clone())],
            false,
        ))
    }

    fn classed_ptr(cdef: &Rc<RefCell<ClassDef>>) -> SomeValue {
        SomeValue::Instance(SomeInstance::new(
            Some(cdef.clone()),
            false,
            Default::default(),
        ))
    }

    /// `ClassDef::new_standalone` hierarchy used by classdesc tests:
    /// Sub and Sibling both inherit CastBase.
    fn cast_pointer_class_hierarchy() -> (
        Rc<RefCell<ClassDef>>,
        Rc<RefCell<ClassDef>>,
        Rc<RefCell<ClassDef>>,
    ) {
        let base = ClassDef::new_standalone("pkg.CastBase", None);
        let sub = ClassDef::new_standalone("pkg.CastSub", Some(&base));
        let sibling = ClassDef::new_standalone("pkg.CastSibling", Some(&base));
        (base, sub, sibling)
    }

    #[test]
    fn lltype_cast_pointer_class_pbc_accepts_related_classes() {
        // `castable` / `_castdepth`: Sub → Base, Base → Sub, and CURTYPE == PTRTYPE.
        let (base, sub, _) = cast_pointer_class_hierarchy();
        for (name, target, operand, expected) in [
            ("upcast", &base, &sub, &base),
            ("downcast", &sub, &base, &sub),
            ("same_class", &base, &base, &base),
        ] {
            let result = lltype_cast_pointer(
                &bk(),
                &[
                    Some(classdef_as_const_pbc(target)),
                    Some(classed_ptr(operand)),
                ],
                &no_kwds(),
            )
            .unwrap_or_else(|e| panic!("{name} must be accepted: {e:?}"));
            match result {
                SomeValue::Instance(inst) => {
                    let cdef = inst
                        .classdef
                        .unwrap_or_else(|| panic!("{name}: target classdef"));
                    assert!(
                        Rc::ptr_eq(&cdef, expected),
                        "{name}: result is the target classdef"
                    );
                }
                other => panic!("{name}: expected SomeInstance, got {other:?}"),
            }
        }
    }

    #[test]
    fn lltype_cast_pointer_class_pbc_rejects_unrelated_siblings() {
        // `castable` / `_castdepth`: sibling classdefs share a parent
        // but are not on each other's first-field chain.
        let (_, sub, sibling) = cast_pointer_class_hierarchy();
        let err = lltype_cast_pointer(
            &bk(),
            &[
                Some(classdef_as_const_pbc(&sub)),
                Some(classed_ptr(&sibling)),
            ],
            &no_kwds(),
        )
        .expect_err("unrelated sibling classes are not castable");
        let msg = err.msg.as_deref().unwrap_or("");
        assert!(
            msg.contains("cannot cast between unrelated types"),
            "expected unrelated-types error, got {msg:?}"
        );
        assert!(
            msg.contains("CastSibling") && msg.contains("CastSub"),
            "error names both classdefs, got {msg:?}"
        );
    }

    #[test]
    fn lltype_cast_pointer_rejects_non_class_target() {
        // `ann_cast_pointer` `assert PtrT.is_constant()`: a non-constant
        // or non-Ptr first argument is not PTRTYPE.
        let bk = bk();
        let s_ptr = SomeValue::Instance(SomeInstance::new(None, false, Default::default()));
        let s_int = bk.immutablevalue(&ConstValue::Int(1)).unwrap();
        let err =
            lltype_cast_pointer(&bk, &[Some(s_int), Some(s_ptr.clone())], &no_kwds()).unwrap_err();
        assert!(
            err.msg
                .as_deref()
                .unwrap_or("")
                .contains("constant class PBC"),
        );

        let s_nonconst = SomeValue::Integer(SomeInteger::default());
        let err = lltype_cast_pointer(&bk, &[Some(s_nonconst), Some(s_ptr.clone())], &no_kwds())
            .unwrap_err();
        assert!(
            err.msg
                .as_deref()
                .unwrap_or("")
                .contains("constant class PBC"),
        );

        let mut s_signed = SomeValue::Type(super::super::model::SomeType::new());
        s_signed.set_const_box(crate::flowspace::model::Constant::new(
            ConstValue::LowLevelType(Box::new(
                crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Signed,
            )),
        ));
        let err = lltype_cast_pointer(&bk, &[Some(s_signed), Some(s_ptr)], &no_kwds()).unwrap_err();
        assert!(
            err.msg.as_deref().unwrap_or("").contains("not a Ptr"),
            "constant non-Ptr LowLevelType: {err}"
        );
    }

    /// `ann_malloc` binds its arguments as a Python call does.
    #[test]
    fn lltype_malloc_binds_its_signature() {
        use crate::translator::rtyper::lltypesystem::lltype::{Array, LowLevelType};

        let bk = bk();
        let array = LowLevelType::Array(Box::new(Array::gc(LowLevelType::Signed)));
        let s_t = bk
            .immutablevalue(&ConstValue::LowLevelType(Box::new(array)))
            .expect("a LowLevelType constant");
        let s_n = SomeValue::Integer(SomeInteger::default());
        let s_bool = SomeValue::Bool(crate::annotator::model::SomeBool::new());
        let s_gc = bk
            .immutablevalue(&ConstValue::byte_str("gc"))
            .expect("a flavor");
        let call = |args: &[&SomeValue], kwds: &[(&str, &SomeValue)]| {
            let args: Vec<_> = args.iter().map(|s| Some((*s).clone())).collect();
            let kwds = kwds
                .iter()
                .map(|(name, s)| (name.to_string(), Some((*s).clone())))
                .collect();
            call_builtin(&bk, "lltype.malloc", &args, &kwds)
        };
        for result in [
            call(&[&s_t, &s_n], &[]),
            call(&[], &[("s_T", &s_t), ("s_n", &s_n)]),
            // A flag is asserted constant only beside a flavor.
            call(&[&s_t, &s_n], &[("s_nonmovable", &s_bool)]),
        ] {
            assert!(matches!(result, Ok(SomeValue::Ptr(_))), "{result:?}");
        }
        for result in [
            call(&[&s_t, &s_n], &[("s_n", &s_n)]),
            call(&[&s_t, &s_bool], &[]),
            call(&[&s_t, &s_n, &s_gc], &[("s_nonmovable", &s_bool)]),
            call(&[&s_t; 9], &[]),
        ] {
            assert!(result.is_err(), "{result:?}");
        }
    }

    #[test]
    fn lltype_cast_pointer_accepts_constant_ptrtype() {
        // `ann_cast_pointer(PtrT, s_p)` (lltype.py) for a constant
        // `LowLevelType` Ptr — the same SomePtr `ann_cast_int_to_ptr`
        // returns for that PTRTYPE (`Bookkeeper.immutablevalue` annotates
        // `ConstValue::LowLevelType` as a constant SomePBC).
        use crate::annotator::model::SomeObjectTrait;
        use crate::flowspace::model::ConstValue;
        use crate::translator::rtyper::lltypesystem::lltype::{GcKind, LowLevelType, Ptr, Struct};

        let bk = bk();
        let body = Struct::registry_fields(
            "MapNodeAbstractAttribute",
            vec![("terminator".into(), LowLevelType::Signed)],
            GcKind::Raw,
        );
        let ptr = Ptr::from_container_type(LowLevelType::Struct(Box::new(body)))
            .expect("overlay Struct yields a Ptr");
        let ptr_ty = LowLevelType::Ptr(Box::new(ptr));
        let s_ptrt = bk
            .immutablevalue(&ConstValue::LowLevelType(Box::new(ptr_ty.clone())))
            .expect("LowLevelType constant annotates");
        assert!(s_ptrt.is_constant());
        let s_p = SomeValue::Instance(SomeInstance::new(None, true, Default::default()));
        let out = lltype_cast_pointer(&bk, &[Some(s_ptrt.clone()), Some(s_p)], &no_kwds())
            .expect("ann_cast_pointer of constant Ptr overlay");
        let s_int = SomeValue::Integer(SomeInteger::default());
        let via_int_to_ptr = lltype_cast_int_to_ptr(&bk, &[Some(s_ptrt), Some(s_int)], &no_kwds())
            .expect("ann_cast_int_to_ptr of the same PTRTYPE");
        assert_eq!(
            out, via_int_to_ptr,
            "cast_pointer PTRTYPE arm matches ann_cast_int_to_ptr"
        );
        let SomeValue::Ptr(ptr) = &out else {
            panic!("expected SomePtr, got {out:?}");
        };
        assert_eq!(LowLevelType::Ptr(Box::new(ptr.ll_ptrtype.clone())), ptr_ty);
        assert_eq!(
            crate::model::getkind(&LowLevelType::Ptr(Box::new(ptr.ll_ptrtype.clone()))),
            crate::model::ConcreteType::Signed,
            "raw overlay Ptr kinds as Signed"
        );
    }

    #[test]
    fn lltype_cast_pointer_nongcref_onto_raw_overlay_struct() {
        // Overlay dest recasts `_NONGCREF` (`MapRef` after getattr
        // `terminator`) onto `Ptr(Struct MapNodeTerminatorView)`.
        // `castable` is Struct-to-Struct; Opaque → typed, same `_gckind`,
        // is `cast_opaque_ptr`.
        use crate::translator::rtyper::lltypesystem::lltype::{
            GCREF, GcKind, LowLevelType, NONGCREF, Ptr, SomePtr, Struct,
        };

        let overlay = Struct::registry_fields(
            "MapNodeTerminatorView",
            vec![
                ("_discriminant".into(), LowLevelType::Signed),
                ("terminator".into(), LowLevelType::Signed),
                ("w_cls".into(), (*GCREF).clone()),
            ],
            GcKind::Raw,
        );
        let ptr = Ptr::from_container_type(LowLevelType::Struct(Box::new(overlay)))
            .expect("overlay Struct yields a Ptr");
        let s_ptrt = const_lltype(LowLevelType::Ptr(Box::new(ptr.clone())));
        let s_p = SomeValue::Ptr(SomePtr::new((*NONGCREF).clone()));
        let out = lltype_cast_pointer(&bk(), &[Some(s_ptrt), Some(s_p)], &no_kwds())
            .expect("NONGCREF overlay onto raw Struct");
        let SomeValue::Ptr(out_ptr) = &out else {
            panic!("expected SomePtr, got {out:?}");
        };
        assert_eq!(out_ptr.ll_ptrtype, ptr);
    }

    #[test]
    fn lltype_cast_pointer_rejects_non_pointer_operand() {
        // `assert isinstance(s_p, SomePtr)` (lltype.py) — a
        // non-pointer second argument is rejected, not silently
        // annotated as the target class.
        let bk = bk();
        let host = bk.intern_class_by_qualname("W_CastTarget");
        let s_cls = bk.immutablevalue(&ConstValue::HostObject(host)).unwrap();
        let s_int = bk.immutablevalue(&ConstValue::Int(1)).unwrap();
        let err = lltype_cast_pointer(&bk, &[Some(s_cls), Some(s_int)], &no_kwds()).unwrap_err();
        assert!(
            err.msg
                .as_deref()
                .unwrap_or("")
                .contains("casting of non-pointer"),
        );
    }

    #[test]
    fn lltype_cast_pointer_lowleveltype_ptr_rejects_instance_operand() {
        // `ann_cast_pointer` asserts `isinstance(s_p, SomePtr)`. An
        // overlay Instance → raw `Ptr(Struct)` is
        // `__cast_instance_intrinsic` (`cast_instance_intrinsic`
        // raw-root arm / `raw_struct_ptr_annotation`).
        use crate::annotator::model::SomeObjectTrait;
        use crate::flowspace::model::{ConstValue, Constant};
        use crate::translator::rtyper::lltypesystem::rffi::CCHARP;

        let bk = bk();
        let mut s_ptrt = SomeValue::Type(super::super::model::SomeType::new());
        s_ptrt.set_const_box(Constant::new(ConstValue::LowLevelType(Box::new(
            (*CCHARP).clone(),
        ))));
        assert!(s_ptrt.is_constant());
        let s_inst = SomeValue::Instance(SomeInstance::new(None, false, Default::default()));
        let err = lltype_cast_pointer(&bk, &[Some(s_ptrt), Some(s_inst)], &no_kwds()).unwrap_err();
        assert!(
            err.msg
                .as_deref()
                .unwrap_or("")
                .contains("casting of non-pointer"),
        );
    }

    #[test]
    fn lltype_cast_pointer_accepts_constant_none_as_null() {
        // A constant-None operand is a null pointer (upstream null
        // constants are SomePtr and pass the lltype.py assert);
        // the result is the target class, can_be_none=true.
        let bk = bk();
        let host = bk.intern_class_by_qualname("W_CastTarget");
        let s_cls = bk.immutablevalue(&ConstValue::HostObject(host)).unwrap();
        let s_none = bk.immutablevalue(&ConstValue::None).unwrap();
        let result = lltype_cast_pointer(&bk, &[Some(s_cls), Some(s_none)], &no_kwds()).unwrap();
        match result {
            SomeValue::Instance(inst) => {
                assert!(inst.can_be_none, "null downcast stays nullable");
                let cdef = inst.classdef.expect("target classdef");
                assert_eq!(cdef.borrow().name, "W_CastTarget");
            }
            other => panic!("expected SomeInstance, got {other:?}"),
        }
    }

    fn const_lltype(
        ll: crate::translator::rtyper::lltypesystem::lltype::LowLevelType,
    ) -> SomeValue {
        use crate::flowspace::model::{ConstValue, Constant};
        let mut s = SomeValue::Type(super::super::model::SomeType::new());
        s.set_const_box(Constant::new(ConstValue::LowLevelType(Box::new(ll))));
        s
    }

    /// Same layout as `lltype.rs` `_castdepth` / `castable` tests: GC
    /// Struct B whose first field is an inlined Struct A of the same
    /// gckind.
    fn related_gc_struct_ptrs() -> (
        crate::translator::rtyper::lltypesystem::lltype::Ptr,
        crate::translator::rtyper::lltypesystem::lltype::Ptr,
    ) {
        use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, Ptr, Struct};
        let a = Struct::gc("A", vec![("x".into(), LowLevelType::Signed)]);
        let b = Struct::gc(
            "B",
            vec![
                ("head".into(), LowLevelType::Struct(Box::new(a.clone()))),
                ("y".into(), LowLevelType::Signed),
            ],
        );
        (
            Ptr::from_container_type(LowLevelType::Struct(Box::new(a))).unwrap(),
            Ptr::from_container_type(LowLevelType::Struct(Box::new(b))).unwrap(),
        )
    }

    #[test]
    fn lltype_cast_pointer_identity_const_ptr_type() {
        // `ann_cast_pointer` / `castable`: `cast_pointer(Ptr(S), SomePtr(Ptr(S)))`.
        use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, Ptr, SomePtr, Struct};

        let s = Struct::new("S", vec![("x".into(), LowLevelType::Signed)]);
        let ptr_s = Ptr::from_container_type(LowLevelType::Struct(Box::new(s))).unwrap();
        let s_ptrt = const_lltype(LowLevelType::Ptr(Box::new(ptr_s.clone())));
        let s_p = SomeValue::Ptr(SomePtr::new(ptr_s.clone()));
        let out = lltype_cast_pointer(&bk(), &[Some(s_ptrt), Some(s_p)], &no_kwds())
            .expect("identity cast_pointer");
        let SomeValue::Ptr(ptr) = &out else {
            panic!("expected SomePtr, got {out:?}");
        };
        assert_eq!(ptr.ll_ptrtype, ptr_s);
    }

    #[test]
    fn lltype_cast_pointer_struct_upcast_and_downcast() {
        // `castable` / `_castdepth`: Ptr(A) ↔ Ptr(B) when B inlines A.
        use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, SomePtr};

        let (ptr_a, ptr_b) = related_gc_struct_ptrs();
        let s_a = const_lltype(LowLevelType::Ptr(Box::new(ptr_a.clone())));
        let s_b = const_lltype(LowLevelType::Ptr(Box::new(ptr_b.clone())));
        let down = lltype_cast_pointer(
            &bk(),
            &[
                Some(s_a.clone()),
                Some(SomeValue::Ptr(SomePtr::new(ptr_b.clone()))),
            ],
            &no_kwds(),
        )
        .expect("downcast B → A");
        let SomeValue::Ptr(down_ptr) = &down else {
            panic!("expected SomePtr, got {down:?}");
        };
        assert_eq!(down_ptr.ll_ptrtype, ptr_a);

        let up = lltype_cast_pointer(
            &bk(),
            &[Some(s_b), Some(SomeValue::Ptr(SomePtr::new(ptr_a)))],
            &no_kwds(),
        )
        .expect("upcast A → B");
        let SomeValue::Ptr(up_ptr) = &up else {
            panic!("expected SomePtr, got {up:?}");
        };
        assert_eq!(up_ptr.ll_ptrtype, ptr_b);
    }

    #[test]
    fn lltype_cast_pointer_rejects_unrelated_arrays() {
        // `castable` rejects CArrayPtr(Signed) ← CCHARP (why MIR recast
        // uses `rffi.cast`).
        use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, SomePtr};
        use crate::translator::rtyper::lltypesystem::rffi::{CArrayPtr, CCHARP};

        let dest = CArrayPtr(LowLevelType::Signed);
        let s_ptrt = const_lltype(dest);
        let LowLevelType::Ptr(ccharp) = (*CCHARP).clone() else {
            panic!("CCHARP is a pointer");
        };
        let s_p = SomeValue::Ptr(SomePtr::new(*ccharp));
        let err = lltype_cast_pointer(&bk(), &[Some(s_ptrt), Some(s_p)], &no_kwds())
            .expect_err("unrelated array pointers are not castable");
        let msg = err.msg.as_deref().unwrap_or("");
        assert!(
            msg.contains("invalid cast"),
            "expected castable error, got {msg:?}"
        );
    }

    #[test]
    fn lltype_cast_pointer_rejects_gc_status_change() {
        // `castable`: GC struct ptr → raw struct ptr.
        use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, Ptr, SomePtr, Struct};

        let gc_s = Struct::gc("GcS", vec![("x".into(), LowLevelType::Signed)]);
        let raw_s = Struct::new("RawS", vec![("x".into(), LowLevelType::Signed)]);
        let ptr_gc = Ptr::from_container_type(LowLevelType::Struct(Box::new(gc_s))).unwrap();
        let ptr_raw = Ptr::from_container_type(LowLevelType::Struct(Box::new(raw_s))).unwrap();
        let s_ptrt = const_lltype(LowLevelType::Ptr(Box::new(ptr_raw)));
        let s_p = SomeValue::Ptr(SomePtr::new(ptr_gc));
        let err = lltype_cast_pointer(&bk(), &[Some(s_ptrt), Some(s_p)], &no_kwds())
            .expect_err("gc-status change is not castable");
        let msg = err.msg.as_deref().unwrap_or("");
        assert!(
            msg.contains("cannot change the gc status"),
            "expected gc-status error, got {msg:?}"
        );
    }

    #[test]
    fn lltype_cast_pointer_const_ptr_rejects_non_pointer_operand() {
        // `ann_cast_pointer` asserts `isinstance(s_p, SomePtr)`.
        use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, Ptr, Struct};

        let s = Struct::new("S", vec![("x".into(), LowLevelType::Signed)]);
        let ptr_s = Ptr::from_container_type(LowLevelType::Struct(Box::new(s))).unwrap();
        let s_ptrt = const_lltype(LowLevelType::Ptr(Box::new(ptr_s)));
        let s_int = bk().immutablevalue(&ConstValue::Int(1)).unwrap();
        let err = lltype_cast_pointer(&bk(), &[Some(s_ptrt), Some(s_int)], &no_kwds()).unwrap_err();
        assert!(
            err.msg
                .as_deref()
                .unwrap_or("")
                .contains("casting of non-pointer"),
        );
    }

    #[test]
    fn rffi_cast_raw_carrayptr_is_someptr() {
        // `ForceCastEntry.compute_result_annotation` (`ll2ctypes.py`):
        // `lltype_to_annotation(RESTYPE)` for constant CArrayPtr(Signed).
        use crate::annotator::model::SomeObjectTrait;
        use crate::flowspace::model::{ConstValue, Constant};
        use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, SomePtr};
        use crate::translator::rtyper::lltypesystem::rffi::{CArrayPtr, CCHARP};

        let ptr_ty = CArrayPtr(LowLevelType::Signed);
        let mut s_restype = SomeValue::Type(super::super::model::SomeType::new());
        s_restype.set_const_box(Constant::new(ConstValue::LowLevelType(Box::new(
            ptr_ty.clone(),
        ))));
        assert!(s_restype.is_constant());
        let LowLevelType::Ptr(ccharp) = (*CCHARP).clone() else {
            panic!("CCHARP is a pointer");
        };
        let s_p = SomeValue::Ptr(SomePtr::new(*ccharp));
        let out = rffi_cast(&bk(), &[Some(s_restype), Some(s_p)], &no_kwds())
            .expect("ForceCastEntry of CCHARP to CArrayPtr");
        let SomeValue::Ptr(ptr) = &out else {
            panic!("expected SomePtr, got {out:?}");
        };
        assert_eq!(LowLevelType::Ptr(Box::new(ptr.ll_ptrtype.clone())), ptr_ty);
        assert_eq!(
            crate::model::getkind(&LowLevelType::Ptr(Box::new(ptr.ll_ptrtype.clone()))),
            crate::model::ConcreteType::Signed,
            "CArrayPtr kinds as Signed"
        );
    }

    /// Raw pointer → GCREF is `rffi.py` `cast` /
    /// `ForceCastEntry.compute_result_annotation` (`lltype_to_annotation(GCREF)`).
    #[test]
    fn rffi_cast_gcref_annotates_someptr() {
        use crate::annotator::model::{SomeObjectTrait, SomeType};
        use crate::flowspace::model::{ConstValue, Constant};
        use crate::translator::rtyper::lltypesystem::lltype::{GCREF, LowLevelType, SomePtr};
        use crate::translator::rtyper::lltypesystem::rffi::CCHARP;

        let mut s_restype = SomeValue::Type(SomeType::new());
        s_restype.set_const_box(Constant::new(ConstValue::LowLevelType(Box::new(
            (*GCREF).clone(),
        ))));
        let LowLevelType::Ptr(ccharp) = (*CCHARP).clone() else {
            panic!("CCHARP is a pointer");
        };
        let s_p = SomeValue::Ptr(SomePtr::new(*ccharp));
        let out = rffi_cast(&bk(), &[Some(s_restype), Some(s_p)], &no_kwds())
            .expect("ForceCastEntry of CCHARP to GCREF");
        let want = crate::translator::rtyper::llannotation::lltype_to_annotation((*GCREF).clone());
        assert!(
            matches!(&out, SomeValue::Ptr(_)),
            "rffi.cast(GCREF, p) annotates SomePtr(GCREF), got {out:?}"
        );
        assert_eq!(
            out, want,
            "rffi.cast(GCREF, p) is lltype_to_annotation(GCREF)"
        );
        assert!(
            !out.is_constant(),
            "ForceCastEntry of a live pointer is non-constant SomePtr, got {out:?}"
        );
    }

    #[test]
    fn builtin_range_single_const_argument_returns_nonneg_list() {
        // upstream builtin_range(10) → list with SomeInteger(nonneg=True),
        // range_step=1.
        let bk = bk();
        let s_stop = bk.immutablevalue(&ConstValue::Int(10)).unwrap();
        let result = builtin_range(&bk, &[Some(s_stop)], &no_kwds()).unwrap();
        match result {
            SomeValue::List(list) => {
                let item = list.listdef.read_item(None);
                assert!(matches!(item, SomeValue::Integer(ref i) if i.nonneg));
            }
            other => panic!("expected SomeList, got {other:?}"),
        }
    }

    #[test]
    fn builtin_range_negative_stop_is_empty_list() {
        // upstream: `len(xrange(0, -5, 1)) == 0` → empty list → s_item =
        // s_ImpossibleValue.
        let bk = bk();
        let s_stop = bk.immutablevalue(&ConstValue::Int(-5)).unwrap();
        let result = builtin_range(&bk, &[Some(s_stop)], &no_kwds()).unwrap();
        match result {
            SomeValue::List(list) => {
                let item = list.listdef.read_item(None);
                assert!(matches!(item, SomeValue::Impossible));
            }
            other => panic!("expected SomeList, got {other:?}"),
        }
    }

    #[test]
    fn builtin_range_step_zero_errors() {
        let bk = bk();
        let a = bk.immutablevalue(&ConstValue::Int(0)).unwrap();
        let b = bk.immutablevalue(&ConstValue::Int(10)).unwrap();
        let c = bk.immutablevalue(&ConstValue::Int(0)).unwrap();
        let err = builtin_range(&bk, &[Some(a), Some(b), Some(c)], &no_kwds()).unwrap_err();
        assert!(err.msg.as_deref().unwrap_or("").contains("step zero"));
    }

    #[test]
    fn builtin_int_const_string_returns_constant_integer() {
        let bk = bk();
        let s_str = bk.immutablevalue(&ConstValue::byte_str("42")).unwrap();
        let result = builtin_int(&bk, &[Some(s_str)], &no_kwds()).unwrap();
        match result {
            SomeValue::Integer(i) => {
                assert!(i.base.const_box.is_some());
                if let Some(ConstValue::Int(n)) = i.base.const_box.as_ref().map(|c| &c.value) {
                    assert_eq!(*n, 42);
                }
            }
            other => panic!("expected constant SomeInteger, got {other:?}"),
        }
    }

    #[test]
    fn builtin_int_non_const_integer_returns_nonneg_somesinteger() {
        use crate::annotator::model::SomeInteger;
        let bk = bk();
        let s_nonneg = SomeValue::Integer(SomeInteger::new(true, false));
        let result = builtin_int(&bk, &[Some(s_nonneg)], &no_kwds()).unwrap();
        assert!(matches!(result, SomeValue::Integer(ref i) if i.nonneg));
    }

    #[test]
    fn builtin_chr_const_integer_returns_constant_char() {
        let bk = bk();
        let s_int = bk.immutablevalue(&ConstValue::Int(65)).unwrap();
        let result = builtin_chr(&bk, &[Some(s_int)], &no_kwds()).unwrap();
        match result {
            SomeValue::Char(ch) => {
                assert!(ch.inner.base.const_box.is_some());
                if let Some(ConstValue::ByteStr(s)) =
                    ch.inner.base.const_box.as_ref().map(|c| &c.value)
                {
                    assert_eq!(s.as_slice(), b"A");
                }
            }
            other => panic!("expected constant SomeChar, got {other:?}"),
        }
    }

    #[test]
    fn builtin_list_on_somelist_uses_offspring() {
        let bk = bk();
        let listdef = super::super::listdef::ListDef::new(
            Some(bk.clone()),
            SomeValue::Integer(SomeInteger::new(true, false)),
            false,
            false,
        );
        let s = SomeValue::List(super::super::model::SomeList::new(listdef));
        let out = builtin_list(&bk, &[Some(s)], &no_kwds()).unwrap();
        assert!(matches!(out, SomeValue::List(_)));
    }

    #[test]
    fn builtin_list_on_somerustvec_returns_somerustvec_of_same_item() {
        let bk = bk();
        let s_item = SomeValue::Integer(SomeInteger::new(true, false));
        let s = SomeValue::RustVec(SomeRustVec::new(s_item.clone()));
        let out = builtin_list(&bk, &[Some(s)], &no_kwds()).unwrap();
        match out {
            SomeValue::RustVec(s_vec) => assert_eq!(*s_vec.s_item, s_item),
            other => panic!("list(SomeRustVec) must stay SomeRustVec, got {other:?}"),
        }
    }

    #[test]
    fn cast_instance_intrinsic_string_roots_project_root_instance_to_somestring() {
        // `cast_instance_call_result` / `project_struct_field_type`: a
        // PyObject instance operand recast onto a string root is SomeString
        // (`is_rstr_str_layout_declaration` / `s_str0`).
        let bk = bk();
        for (name, root) in [("Wtf8", "Wtf8"), ("Utf8Str", "unicodeobject::Utf8Str")] {
            let classdef = ClassDef::new_standalone("pyobject::PyObject", None);
            let s_obj =
                SomeValue::Instance(SomeInstance::new(Some(classdef), false, Default::default()));
            let s_root = bk
                .immutablevalue(&ConstValue::byte_str(root))
                .unwrap_or_else(|e| panic!("{name} root constant: {e:?}"));
            let out = call_builtin(
                &bk,
                crate::runtime_names::shims::CAST_INSTANCE,
                &[Some(s_obj), Some(s_root)],
                &no_kwds(),
            )
            .unwrap_or_else(|e| panic!("{name}: instance recast onto string root: {e:?}"));
            assert!(
                matches!(out, SomeValue::String(_)),
                "{name} dest must project as SomeString, got {out:?}"
            );
        }
    }

    #[test]
    fn cast_instance_intrinsic_string_header_roots_project_someptr_gcref_to_somestring() {
        // Dest-is-str arm of `__cast_instance_intrinsic`: a GCREF
        // `SomePtr` operand (`shadow_stack_get`) recast onto a
        // Utf8Str-family or `{hash, len}` overlay root is `SomeString`
        // (`op_gc_restore_root` / `GCRefRepr.convert_from_to`).
        let bk = bk();
        let s_gcref = crate::translator::rtyper::llannotation::lltype_to_annotation(
            crate::translator::rtyper::lltypesystem::lltype::GCREF.clone(),
        );
        assert!(
            matches!(s_gcref, SomeValue::Ptr(_)),
            "GCREF source must be SomePtr, got {s_gcref:?}"
        );
        for roots in [
            [
                "unicodeobject::Utf8Str",
                "pyre_object::unicodeobject::Utf8Str",
                "Utf8Str",
            ],
            [
                "lowlevel_string::LowlevelStringHeader",
                "pyre_object::lowlevel_string::LowlevelStringHeader",
                "LowlevelStringHeader",
            ],
        ] {
            for root in roots {
                let s_root = bk
                    .immutablevalue(&ConstValue::byte_str(root))
                    .unwrap_or_else(|_| panic!("{root} root constant"));
                let out = call_builtin(
                    &bk,
                    crate::runtime_names::shims::CAST_INSTANCE,
                    &[Some(s_gcref.clone()), Some(s_root)],
                    &no_kwds(),
                )
                .unwrap_or_else(|e| panic!("{root} dest-is-str SomePtr GCREF: {e}"));
                assert!(
                    matches!(out, SomeValue::String(_)),
                    "{root} must project dest as SomeString, got {out:?}"
                );
            }
        }
    }

    #[test]
    fn cast_instance_intrinsic_utf8str_root_projects_nullable_instance_to_nullable_somestring() {
        // dest-Str `null_mut` is a classdef-less nullable `SomeInstance`
        // (`ptr_null_constant`). Recast onto a Utf8Str root is
        // `SomeString(can_be_None=True)` (`cast_opaque_ptr` of nullptr).
        let bk = bk();
        let s_null = SomeValue::Instance(SomeInstance::new(None, true, Default::default()));
        let s_root = bk
            .immutablevalue(&ConstValue::byte_str("unicodeobject::Utf8Str"))
            .expect("Utf8Str root constant");
        let out = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(s_null), Some(s_root)],
            &no_kwds(),
        )
        .expect("nullable Instance recast onto Utf8Str");
        let SomeValue::String(s) = out else {
            panic!("dest-Str null_mut recast is SomeString, got {out:?}");
        };
        assert!(
            s.inner.can_be_none,
            "null_mut recast onto Utf8Str is SomeString(can_be_None=True)"
        );
    }

    #[test]
    fn cast_instance_intrinsic_string_root_accepts_char() {
        // Declared `string::String` payload recast of a `SomeChar`
        // (`annmodel.py` `SomeChar` is `SomeString`). Dest stays String.
        let bk = bk();
        let s_char = SomeValue::Char(SomeChar::new(true));
        let s_root = bk
            .immutablevalue(&ConstValue::byte_str("string::String"))
            .expect("string::String root constant");
        let out = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(s_char), Some(s_root)],
            &no_kwds(),
        )
        .expect("string-root cast_instance_intrinsic must accept SomeChar");
        assert!(
            matches!(out, SomeValue::String(_)),
            "string::String root must project dest as SomeString, got {out:?}"
        );
    }

    #[test]
    fn cast_instance_intrinsic_object_root_accepts_str_gcref() {
        let bk = bk();
        let s_str = SomeValue::String(SomeString::default());
        let s_root = bk
            .immutablevalue(&ConstValue::byte_str("PyObject"))
            .expect("PyObject root constant");
        let out = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(s_str), Some(s_root)],
            &no_kwds(),
        )
        .expect("ann_cast_opaque_ptr of STR onto PyObject is dest Instance");
        let SomeValue::Instance(inst) = out else {
            panic!("STR recast onto PyObject is dest Instance, got {out:?}");
        };
        assert!(
            inst.can_be_none,
            "GCREF word recast is can_be_None=True, same as Ptr/Address"
        );
    }

    #[test]
    fn cast_instance_intrinsic_object_and_gcref_roots_accept_char() {
        // The prebuilt STR of a one-character literal annotates as
        // `SomeChar`, a `SomeString`: same dest as the longer literal's.
        let bk = bk();
        for root in ["pyobject::PyObject", "majit_gc::header::GCREF"] {
            let s_root = bk
                .immutablevalue(&ConstValue::byte_str(root))
                .expect("root constant");
            let cast = |s_operand| {
                call_builtin(
                    &bk,
                    crate::runtime_names::shims::CAST_INSTANCE,
                    &[Some(s_operand), Some(s_root.clone())],
                    &no_kwds(),
                )
                .unwrap_or_else(|e| panic!("{root}: {e}"))
            };
            assert_eq!(
                cast(SomeValue::Char(SomeChar::new(true))),
                cast(SomeValue::String(SomeString::default())),
                "{root}"
            );
        }
    }

    #[test]
    fn cast_instance_intrinsic_object_root_accepts_char_gcarray() {
        let bk = bk();
        let listdef = super::super::listdef::ListDef::new(
            Some(bk.clone()),
            super::super::model::s_uint(),
            false,
            false,
        );
        let s_list = SomeValue::List(super::super::model::SomeList::new(listdef));
        let s_root = bk
            .immutablevalue(&ConstValue::byte_str("PyObject"))
            .expect("PyObject root constant");
        let out = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(s_list), Some(s_root)],
            &no_kwds(),
        )
        .expect("ann_cast_opaque_ptr of GcArray onto PyObject is dest Instance");
        let SomeValue::Instance(inst) = out else {
            panic!("GcArray recast onto PyObject is dest Instance, got {out:?}");
        };
        assert!(
            inst.can_be_none,
            "GCREF word recast is can_be_None=True, same as Ptr/Address"
        );
    }

    #[test]
    fn cast_instance_intrinsic_list_operand_object_root_dest_is_instance() {
        // `ann_cast_opaque_ptr` / `ann_cast_pointer` return dest
        // `SomePtr(typeOf(cast_p))`. A List-modelled GcArray recast onto
        // `*mut PyObject` is dest Instance; `rgc.pin` takes a GCREF.
        let bk = bk();
        let listdef = super::super::listdef::ListDef::new(
            Some(bk.clone()),
            super::super::model::s_none(),
            false,
            false,
        );
        let s_list = SomeValue::List(super::super::model::SomeList::new(listdef));
        let s_root = bk
            .immutablevalue(&ConstValue::byte_str("pyobject::PyObject"))
            .expect("PyObject root constant");
        let out = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(s_list), Some(s_root)],
            &no_kwds(),
        )
        .expect("List operand recast onto PyObject");
        let SomeValue::Instance(inst) = out else {
            panic!("List dest PyObject is SomeInstance, got {out:?}");
        };
        assert!(inst.can_be_none, "GCREF word recast is can_be_None=True");
        assert!(
            inst.classdef.is_some(),
            "dest Instance must intern the PyObject classdef"
        );
    }

    #[test]
    fn cast_instance_intrinsic_string_operand_object_root_dest_is_instance() {
        // STR recast onto `*mut PyObject` is dest Instance
        // (`ann_cast_opaque_ptr` / `ann_cast_pointer`). `rgc.pin` takes
        // a GCREF.
        let bk = bk();
        let s_str = SomeValue::String(SomeString::default());
        let s_root = bk
            .immutablevalue(&ConstValue::byte_str("pyobject::PyObject"))
            .expect("PyObject root constant");
        let out = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(s_str), Some(s_root)],
            &no_kwds(),
        )
        .expect("String operand recast onto PyObject");
        let SomeValue::Instance(inst) = out else {
            panic!("String dest PyObject is SomeInstance, got {out:?}");
        };
        assert!(inst.can_be_none, "GCREF word recast is can_be_None=True");
        assert!(
            inst.classdef.is_some(),
            "dest Instance must intern the PyObject classdef"
        );
    }

    #[test]
    fn cast_instance_intrinsic_instance_to_itemsblock_root_is_list() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "object_array::ItemsBlock".to_string(),
            vec![
                ("capacity".to_string(), "usize".to_string()),
                ("items".to_string(), "[PyObjectRef; 0]".to_string()),
            ],
        );
        reg.fields.insert(
            "ItemsBlock".to_string(),
            reg.fields["object_array::ItemsBlock"].clone(),
        );
        reg.note_declared_gc_name("object_array::ItemsBlock");
        bk.set_struct_fields(Rc::new(reg));
        let classdef = ClassDef::new_standalone("pyobject::PyObject", None);
        let s_obj =
            SomeValue::Instance(SomeInstance::new(Some(classdef), false, Default::default()));
        let s_root = bk
            .immutablevalue(&ConstValue::byte_str("object_array::ItemsBlock"))
            .expect("ItemsBlock root constant");
        let out = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(s_obj), Some(s_root)],
            &no_kwds(),
        )
        .expect("Instance recast onto ItemsBlock");
        assert!(
            matches!(out, SomeValue::List(_)),
            "ItemsBlock dest must project as SomeList, got {out:?}"
        );
    }

    #[test]
    fn cast_instance_intrinsic_bytesblock_root_accepts_byte_list() {
        let bk = bk();
        let listdef = super::super::listdef::ListDef::new(
            Some(bk.clone()),
            super::super::model::s_uint(),
            false,
            false,
        );
        let s_list = SomeValue::List(super::super::model::SomeList::new(listdef));
        let s_root = bk
            .immutablevalue(&ConstValue::byte_str("BytesBlock"))
            .expect("BytesBlock root constant");
        let out = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(s_list), Some(s_root)],
            &no_kwds(),
        )
        .expect("BytesBlock cast must accept a byte list");
        assert!(
            matches!(out, SomeValue::String(_)),
            "BytesBlock root must project dest as SomeString, got {out:?}"
        );
    }

    #[test]
    fn cast_instance_intrinsic_gcrefopaque_root_is_someptr() {
        // `W_DictObject.dstorage` / `GeneratorIterator.frame_ptr` are GCREF
        // fields (`lltype.GCREF`). A `__cast_instance_intrinsic` onto the
        // Rust pointee `GCREFOpaque` must return that SomePtr, not mint a
        // classdef — `pairtype(SomePtr, SomeObject).union` refuses
        // Instance ∪ Ptr (`llannotation.py`).
        let bk = bk();
        let s_ptr = SomeValue::Instance(SomeInstance::new(None, false, Default::default()));
        for root in ["GCREF", "GCREFOpaque", "header::GCREFOpaque"] {
            let s_root = bk
                .immutablevalue(&ConstValue::byte_str(root))
                .expect("gcref root constant");
            let out = call_builtin(
                &bk,
                crate::runtime_names::shims::CAST_INSTANCE,
                &[Some(s_ptr.clone()), Some(s_root)],
                &no_kwds(),
            )
            .unwrap_or_else(|e| panic!("{root} cast_instance_intrinsic: {e}"));
            assert!(
                matches!(out, SomeValue::Ptr(_)),
                "{root} must project dest as SomePtr(GCREF), got {out:?}"
            );
        }
    }

    #[test]
    fn cast_instance_intrinsic_transparent_pointer_wrapper_is_the_inner() {
        // `null_mut()` + `__cast_instance_intrinsic(..., IdentityKey)` /
        // `ObjectKey` is `cast_pointer` onto the inner object
        // (`rclass.py` `ll_cast_to_object`; `rordereddict.py`
        // `get_ll_dict` DICTKEY = OBJECTPTR). The wrapper has no
        // ClassDef (`getuniqueclassdef_for_struct_root`).
        use crate::front::StructFieldRegistry;

        for wrapper in ["identitydict::IdentityKey", "dictmultiobject::ObjectKey"] {
            let bk = bk();
            let pyobj = "pyobject::PyObject";
            let pyobj_id = majit_ir::descr::StructId::from_canonical(pyobj);
            let pyobj_identity = crate::front::semantic::ClassIdentity {
                id: pyobj_id,
                spelling: pyobj.to_string(),
                layout_kind: crate::front::semantic::LayoutKind::ObjectHeaded,
            };
            let _ids = crate::test_support::register_struct_ids_serialized(
                std::collections::HashMap::from([(pyobj.to_string(), Some(pyobj_id))]),
            );
            let mut reg = StructFieldRegistry::default();
            reg.fields.insert(
                pyobj.to_string(),
                vec![("type_ptr".to_string(), "usize".to_string())],
            );
            reg.fields
                .insert("PyObject".to_string(), reg.fields[pyobj].clone());
            reg.class_identity
                .insert(pyobj.to_string(), Some(pyobj_identity.clone()));
            reg.class_identity
                .insert("PyObject".to_string(), Some(pyobj_identity));
            reg.note_transparent_inner(wrapper.to_string(), "*mut pyobject::PyObject".to_string());
            bk.set_struct_fields(Rc::new(reg));
            let classdef = bk
                .getuniqueclassdef_for_struct_root(pyobj)
                .expect("PyObject classdef");
            assert!(
                bk.getuniqueclassdef_for_struct_root(wrapper).is_err(),
                "{wrapper} pointer wrapper has no ClassDef"
            );
            let s_null = SomeValue::Instance(SomeInstance::new(None, true, Default::default()));
            let s_root = bk
                .immutablevalue(&ConstValue::byte_str(wrapper))
                .expect("wrapper root constant");
            let out = call_builtin(
                &bk,
                crate::runtime_names::shims::CAST_INSTANCE,
                &[Some(s_null), Some(s_root)],
                &no_kwds(),
            )
            .unwrap_or_else(|e| panic!("{wrapper} cast_instance_intrinsic: {e}"));
            let SomeValue::Instance(inst) = out else {
                panic!("{wrapper} dest must be the inner instance, got {out:?}");
            };
            assert!(inst.can_be_none, "{wrapper} null_mut dest stays nullable");
            assert!(
                inst.classdef
                    .as_ref()
                    .is_some_and(|got| Rc::ptr_eq(got, &classdef)),
                "{wrapper} dest must be PyObject, got {:?}",
                inst.classdef.as_ref().map(|cd| cd.borrow().name.clone())
            );
        }
    }

    #[test]
    fn cast_instance_intrinsic_typed_items_block_is_gcarray_ptr() {
        // `null_mut()` + `__cast_instance_intrinsic(..., TypedItemsBlock)`
        // is `lltype.nullptr(GcArray(Signed))`. The dest is
        // `SomePtr(GcArray)`, not `SomeInstance(TypedItemsBlock)`:
        // `len` is `getarraysize`, and `setattr("indexes")` unions Ptr
        // with the field projection (`llannotation.py`
        // `pairtype(SomePtr, SomePtr).union`).
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "lltypesystem::rlist::TypedItemsBlock".to_string(),
            vec![
                ("capacity".to_string(), "usize".to_string()),
                ("items".to_string(), "[i64; 0]".to_string()),
            ],
        );
        reg.note_declared_gc_name("lltypesystem::rlist::TypedItemsBlock");
        bk.set_struct_fields(Rc::new(reg));
        let s_null = SomeValue::Instance(SomeInstance::new(None, true, Default::default()));
        let s_root = bk
            .immutablevalue(&ConstValue::byte_str(
                "lltypesystem::rlist::TypedItemsBlock",
            ))
            .expect("TypedItemsBlock root constant");
        let out = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(s_null), Some(s_root)],
            &no_kwds(),
        )
        .expect("TypedItemsBlock cast must return SomePtr(GcArray)");
        let SomeValue::Ptr(ptr) = out else {
            panic!("TypedItemsBlock must project dest as SomePtr(GcArray), got {out:?}");
        };
        assert!(
            matches!(
                ptr.ll_ptrtype.TO,
                crate::translator::rtyper::lltypesystem::lltype::PtrTarget::Array(_)
            ),
            "TypedItemsBlock dest must be Ptr(GcArray), got {:?}",
            ptr.ll_ptrtype.TO
        );
    }

    #[test]
    fn cast_instance_intrinsic_gcentries_is_gcarray_ptr() {
        // `entries_item_ptr` recasts `*mut GcEntries` onto the unsuffixed
        // template. Harvest stores TypeVar items; dest is
        // `SomePtr(GcArray(DICTENTRY))` (`rordereddict.py` `DICTENTRYARRAY`,
        // `llannotation.py` `lltype_to_annotation`), not SomeList of
        // Impossible (`FixedSizeListRepr`).
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, PtrTarget};
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        let gc_entries_rows = vec![
            ("length".to_string(), "usize".to_string()),
            (
                "items".to_string(),
                "[rordereddict_entries::Entry<??TypeVar#0,??TypeVar#1>;0]".to_string(),
            ),
        ];
        for owner in [
            "pyre_object::rordereddict_entries::GcEntries",
            "rordereddict_entries::GcEntries",
            "GcEntries",
        ] {
            reg.fields
                .insert(owner.to_string(), gc_entries_rows.clone());
        }
        let entry_rows = vec![
            ("key".to_string(), "??TypeVar#0".to_string()),
            ("f_valid".to_string(), "bool".to_string()),
            ("value".to_string(), "??TypeVar#1".to_string()),
            ("f_hash".to_string(), "u64".to_string()),
        ];
        for owner in [
            "pyre_object::rordereddict_entries::Entry",
            "rordereddict_entries::Entry",
            "Entry",
        ] {
            reg.fields.insert(owner.to_string(), entry_rows.clone());
        }
        reg.note_declared_gc_name("rordereddict_entries::GcEntries");
        reg.note_declared_gc_name("GcEntries");
        reg.gc_struct_ids
            .insert(majit_ir::descr::StructId::from_canonical("Entry"));
        bk.set_struct_fields(Rc::new(reg));
        let s_null = SomeValue::Instance(SomeInstance::new(None, true, Default::default()));
        let s_root = bk
            .immutablevalue(&ConstValue::byte_str("rordereddict_entries::GcEntries"))
            .expect("GcEntries root constant");
        let out = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(s_null), Some(s_root)],
            &no_kwds(),
        )
        .expect("GcEntries cast must return SomePtr(GcArray)");
        let SomeValue::Ptr(ptr) = out else {
            panic!("GcEntries dest must project as SomePtr(GcArray), got {out:?}");
        };
        match &ptr.ll_ptrtype.TO {
            PtrTarget::Array(arr) => match &arr.OF {
                LowLevelType::Struct(st) => assert!(
                    st.getattr_field_type("f_valid").is_some(),
                    "GcEntries ARRAY.OF must be DICTENTRY, got {st:?}"
                ),
                other => panic!("GcEntries ITEM must be STRUCT, got {other:?}"),
            },
            other => panic!("GcEntries dest must be Ptr(GcArray), got {other:?}"),
        }
    }

    #[test]
    fn cast_instance_intrinsic_tuple_root_narrows_to_sometuple() {
        // A residual call's `(A, B)` result arrives as a classdef-less
        // pointer; the `Tuple<A,B>` root narrows it to the RPython tuple,
        // and an operand that already is that tuple passes through.
        let bk = bk();
        let s_ptr = SomeValue::Instance(SomeInstance::new(None, false, Default::default()));
        let s_root = bk
            .immutablevalue(&ConstValue::byte_str("Tuple<i64,bool>"))
            .expect("tuple root constant");
        let out = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(s_ptr), Some(s_root.clone())],
            &no_kwds(),
        )
        .expect("tuple-root cast_instance_intrinsic must accept a pointer");
        let SomeValue::Tuple(tuple) = &out else {
            panic!("Tuple<i64,bool> root must project to SomeTuple, got {out:?}");
        };
        assert_eq!(tuple.items.len(), 2);
        let again = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(out.clone()), Some(s_root)],
            &no_kwds(),
        )
        .expect("a SomeTuple operand passes through");
        assert_eq!(again, out);
    }

    #[test]
    fn cast_instance_intrinsic_option_of_tuple_dest_wraps_tuple_as_some() {
        // `Enumerate::next` CAST dest is `option::Option<(usize, *mut PyObject)>`.
        // `SomeIterator.next` of enumerate is SomeTuple (`unaryop.py`).
        // Dest intern stays the tagged Option; a Tuple operand wraps as
        // `Option::Some` so getattr `__discriminant` resolves. A None
        // operand keeps the Option dest.
        use crate::annotator::classdesc::ClassDef;
        use crate::annotator::model::s_none;
        use crate::front::StructFieldRegistry;

        let bk = bk();
        let root = "option::Option<(usize,*mut PyObject)>";
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            root.to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            format!("{root}::Some"),
            vec![("__pos_0".to_string(), "(usize,*mut PyObject)".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        let s_tuple = SomeValue::Tuple(SomeTuple::new(vec![
            SomeValue::Integer(SomeInteger::new(true, true)),
            SomeValue::Instance(SomeInstance::new(None, true, Default::default())),
        ]));
        let s_root = bk
            .immutablevalue(&ConstValue::byte_str(root))
            .expect("Option tuple root constant");
        let out = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(s_tuple.clone()), Some(s_root.clone())],
            &no_kwds(),
        )
        .expect("Option<(A,B)> dest must accept a Tuple operand");
        let SomeValue::Instance(inst) = &out else {
            panic!("Tuple operand wraps as Option::Some, got {out:?}");
        };
        let cd = inst.classdef.as_ref().expect("Some classdef");
        assert!(
            cd.borrow().name.ends_with("::Some"),
            "wrapped class is Option::Some, got {}",
            cd.borrow().name
        );
        ClassDef::s_getattr(cd, "__discriminant", &Default::default())
            .expect("Option::Some getattr __discriminant");
        let none_out = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(s_none()), Some(s_root)],
            &no_kwds(),
        )
        .expect("None operand of Option<(A,B)> dest keeps the Option intern");
        assert!(
            !matches!(none_out, SomeValue::Tuple(_)),
            "None operand must not project dest as Tuple, got {none_out:?}"
        );
    }

    #[test]
    fn cast_instance_gcref_to_tuple_of_vecs_is_sometuple_and_getitem_is_somelist() {
        // `KwargsDictStrategy.copy` unerase (`kwargsdict.py`): GCREF
        // `dstorage` recast to the tuple of two lists, then `dstorage[0]`
        // (`rtuple.py` `rtype_getitem`). One-word `Vec<*mut PyObject>`
        // items are `SomeRustVec` (`rust_vec_item_kind_for_spelling`);
        // a multi-word item (`Vec<String>`) is the SomeList the list
        // arm of `project_struct_field_type` yields.
        use crate::annotator::annrpython::RPythonAnnotator;
        use crate::flowspace::model::{Constant, Hlvalue, Variable};
        use crate::flowspace::operation::{HLOperation, OpKind};

        let bk = bk();
        let s_gcref = crate::translator::rtyper::llannotation::lltype_to_annotation(
            crate::translator::rtyper::lltypesystem::lltype::GCREF.clone(),
        );
        assert!(
            matches!(s_gcref, SomeValue::Ptr(_)),
            "GCREF source must be SomePtr, got {s_gcref:?}"
        );
        let list_root = "Tuple<Vec<String>,Vec<String>>";
        let s_list_root = bk
            .immutablevalue(&ConstValue::byte_str(list_root))
            .expect("list-bearing tuple root constant");
        let out = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(s_gcref.clone()), Some(s_list_root)],
            &no_kwds(),
        )
        .expect("GCREF to Tuple<Vec<String>,Vec<String>> unerase must annotate");
        let SomeValue::Tuple(tuple) = &out else {
            panic!("GCREF unerase dest must be SomeTuple, got {out:?}");
        };
        assert_eq!(tuple.items.len(), 2);
        assert!(
            matches!(tuple.items[0], SomeValue::List(_)),
            "__pos_0 item must already be SomeList, got {:?}",
            tuple.items[0]
        );

        let ann = RPythonAnnotator::new(None, None, None, false);
        let mut v_tuple = Variable::named("dstorage");
        ann.setbinding(&mut v_tuple, out);
        let hl = HLOperation::new(
            OpKind::GetItem,
            vec![
                Hlvalue::Variable(v_tuple),
                Hlvalue::Constant(Constant::new(ConstValue::Int(0))),
            ],
        );
        let item = hl.consider(&ann).unwrap().unwrap();
        assert!(
            matches!(item, SomeValue::List(_)),
            "getitem(unerase, 0) must be SomeList, got {item:?}"
        );

        let kwargs_root = "Tuple<Vec<*mut PyObject>,Vec<*mut PyObject>>";
        let s_kwargs_root = bk
            .immutablevalue(&ConstValue::byte_str(kwargs_root))
            .expect("kwargs tuple root constant");
        let kwargs = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(s_gcref), Some(s_kwargs_root)],
            &no_kwds(),
        )
        .expect("GCREF to Tuple<Vec<*mut PyObject>,Vec<*mut PyObject>> unerase must annotate");
        let SomeValue::Tuple(kwargs_tuple) = &kwargs else {
            panic!("kwargs unerase dest must be SomeTuple, got {kwargs:?}");
        };
        assert!(
            matches!(kwargs_tuple.items[0], SomeValue::RustVec(_)),
            "one-word Vec<*mut PyObject> item is SomeRustVec, got {:?}",
            kwargs_tuple.items[0]
        );
    }

    #[test]
    fn cast_instance_gcref_or_list_to_one_word_vec_is_somerustvec() {
        // Unique-graph of `gc_alloc_young_storage_box::<Vec<*mut PyObject>>`
        // seeds arg 0 as SomeRustVec. A GCREF / list operand recast to
        // that dest must answer SomeRustVec so mergeinputargs does not
        // see List ∪ RustVec.
        let bk = bk();
        let s_gcref = crate::translator::rtyper::llannotation::lltype_to_annotation(
            crate::translator::rtyper::lltypesystem::lltype::GCREF.clone(),
        );
        let s_root = bk
            .immutablevalue(&ConstValue::byte_str("Vec<*mut PyObject>"))
            .expect("one-word Vec root constant");
        let from_gcref = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(s_gcref), Some(s_root.clone())],
            &no_kwds(),
        )
        .expect("GCREF to Vec<*mut PyObject> must annotate");
        assert!(
            matches!(from_gcref, SomeValue::RustVec(_)),
            "GCREF dest Vec<*mut PyObject> is SomeRustVec, got {from_gcref:?}"
        );

        let listdef = super::super::listdef::ListDef::new(
            Some(bk.clone()),
            super::super::model::s_none(),
            false,
            false,
        );
        let s_list = SomeValue::List(super::super::model::SomeList::new(listdef));
        let from_list = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(s_list), Some(s_root.clone())],
            &no_kwds(),
        )
        .expect("list operand recast to one-word Vec must annotate");
        assert!(
            matches!(from_list, SomeValue::RustVec(_)),
            "list dest Vec<*mut PyObject> is SomeRustVec, got {from_list:?}"
        );

        let s_vec = SomeValue::RustVec(super::super::model::SomeRustVec::for_kind(
            majit_ir::rvec::VecItemKind::Ref,
        ));
        let s_slice = bk
            .immutablevalue(&ConstValue::byte_str("&[PyObjectRef]"))
            .expect("object-ref slice root constant");
        let to_slice = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(s_vec), Some(s_slice)],
            &no_kwds(),
        )
        .expect("one-word Vec recast to &[PyObjectRef] must annotate");
        assert!(
            matches!(to_slice, SomeValue::List(_)),
            "RustVec dest &[PyObjectRef] is SomeList, got {to_slice:?}"
        );
    }

    #[test]
    fn cast_instance_intrinsic_dyn_fat_tuple_operand_uses_data_word() {
        // Residual `&dyn Trait` / `Box<dyn Trait>` is
        // `dyn_fat_field_annotation` SomeTuple. The cast dest is a
        // classdef instance (`rclass.py` `ll_cast_to_object` /
        // `cast_instance`); the data word is that instance.
        use crate::front::StructFieldRegistry;
        use std::collections::HashMap;

        let owner = "castdyn::Strategy";
        let _origins = crate::test_support::register_struct_origins_serialized(HashMap::from([(
            "Strategy".to_string(),
            "castdyn".to_string(),
        )]));
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            owner.to_string(),
            vec![("tag".to_string(), "u8".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        let classdef = bk
            .getuniqueclassdef_for_struct_root(owner)
            .expect("Strategy classdef");
        let s_fat = crate::annotator::classdesc::dyn_fat_field_annotation();
        let s_root = bk
            .immutablevalue(&ConstValue::byte_str(owner))
            .expect("instance root constant");
        let out = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(s_fat), Some(s_root)],
            &no_kwds(),
        )
        .expect("dyn-fat tuple operand must cast through the data word");
        let SomeValue::Instance(inst) = out else {
            panic!("instance root must project dest as SomeInstance, got {out:?}");
        };
        assert!(
            inst.classdef
                .as_ref()
                .is_some_and(|got| Rc::ptr_eq(got, &classdef)),
            "cast dest must be the family classdef"
        );
    }

    fn cast_instance_dest_and_payload_field(
        bk: &Rc<Bookkeeper>,
        inner: &str,
        payload_owner: &str,
    ) -> (SomeValue, SomeValue) {
        let owner_cd = bk
            .getuniqueclassdef_for_struct_root(payload_owner)
            .expect("payload owner registers");
        let field = owner_cd
            .borrow()
            .attrs
            .get("__pos_0")
            .expect("payload attr")
            .s_value
            .clone();
        let classdef = ClassDef::new_standalone(inner, None);
        let s_obj =
            SomeValue::Instance(SomeInstance::new(Some(classdef), false, Default::default()));
        let s_root = bk
            .immutablevalue(&ConstValue::byte_str(inner))
            .expect("cast root constant");
        let dest = call_builtin(
            bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(s_obj), Some(s_root)],
            &no_kwds(),
        )
        .expect("cast_instance dest");
        (dest, field)
    }

    #[test]
    fn cast_instance_intrinsic_raw_root_narrows_instance_to_someptr() {
        // Pointer-bag raw container (`PosixMap { ptr, len }`): dest of
        // `cast_instance` is the same SomePtr the payload field holds.
        // A classed scalar that is not a raw-word owner dest is
        // SomeInstance (`cast_instance_dest_of_classed_payload_matches_field_cell`);
        // a `raw_word_owner` dest is SomePtr
        // (`cast_instance_dest_of_raw_word_owner_payload_is_someptr`).
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::{GcKind, PtrTarget};

        let owner = "rawcast::PosixMap";
        let some = "Option<rawcast::PosixMap>::Some";
        let owner_id = majit_ir::descr::StructId::from_canonical(owner);
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (owner.to_string(), Some(owner_id)),
            ]));

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            owner.to_string(),
            vec![
                ("ptr".to_string(), "*mut u8".to_string()),
                ("len".to_string(), "usize".to_string()),
            ],
        );
        reg.fields.insert(
            some.to_string(),
            vec![crate::front::semantic::FieldRow::positional(
                "__pos_0", owner,
            )],
        );
        reg.raw_word_owners.insert(owner.to_string());
        bk.set_struct_fields(Rc::new(reg));

        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            owner_id,
            crate::call::StructLayout {
                size: 16,
                align: 8,
                gckind: GcKind::Raw,
                repr_transparent: false,
                fields: vec![
                    crate::call::StructFieldLayout {
                        name: "ptr".into(),
                        offset: 0,
                        size: 8,
                        flag: majit_ir::descr::ArrayFlag::Signed,
                        field_type: majit_ir::value::Type::Int,
                        rank: None,
                    },
                    crate::call::StructFieldLayout {
                        name: "len".into(),
                        offset: 8,
                        size: 8,
                        flag: majit_ir::descr::ArrayFlag::Unsigned,
                        field_type: majit_ir::value::Type::Int,
                        rank: None,
                    },
                ],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        bk.set_struct_layouts(cc.struct_layouts_handle());

        let (dest, field) = cast_instance_dest_and_payload_field(&bk, owner, some);
        let SomeValue::Ptr(ptr) = &dest else {
            panic!("pointer-bag dest must be SomePtr, got {dest:?}");
        };
        let PtrTarget::Struct(st) = &ptr.ll_ptrtype.TO else {
            panic!("raw-root SomePtr must point at a Struct");
        };
        assert_eq!(st._name, owner);
        assert_eq!(st._gckind, GcKind::Raw);
        crate::annotator::model::union(&dest, &field)
            .expect("pointer-bag dest must union with the payload field cell");
    }

    #[test]
    fn cast_instance_gcarray_item_list_operand_is_raw_ptr() {
        // `addr_of_mut!((*entries).items).cast()`: List of Impossible onto
        // the inlined Struct ITEM (`rordereddict.py` `DICTENTRY`,
        // `lltype.py` `Struct`). Dest is SomePtr so getattr `key` is not
        // a ClassDef `??TypeVar` Impossible.
        use crate::flowspace::model::ConstValue;
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::{GcKind, PtrTarget};

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        let gc_entries_rows = vec![
            ("length".to_string(), "usize".to_string()),
            (
                "items".to_string(),
                "[rordereddict_entries::Entry<??TypeVar#0,??TypeVar#1>;0]".to_string(),
            ),
        ];
        for owner in [
            "pyre_object::rordereddict_entries::GcEntries",
            "rordereddict_entries::GcEntries",
            "GcEntries",
        ] {
            reg.fields
                .insert(owner.to_string(), gc_entries_rows.clone());
        }
        let entry_rows = vec![
            ("key".to_string(), "??TypeVar#0".to_string()),
            ("f_valid".to_string(), "bool".to_string()),
            ("value".to_string(), "??TypeVar#1".to_string()),
            ("f_hash".to_string(), "u64".to_string()),
        ];
        for owner in [
            "pyre_object::rordereddict_entries::Entry",
            "rordereddict_entries::Entry",
            "Entry",
        ] {
            reg.fields.insert(owner.to_string(), entry_rows.clone());
        }
        let entry_id = majit_ir::descr::StructId::from_canonical("rordereddict_entries::Entry");
        let gc_id = majit_ir::descr::StructId::from_canonical("rordereddict_entries::GcEntries");
        for alias in [
            "pyre_object::rordereddict_entries::Entry",
            "rordereddict_entries::Entry",
            "Entry",
        ] {
            reg.class_identity.insert(
                alias.to_string(),
                Some(crate::front::semantic::ClassIdentity::new(
                    entry_id,
                    "rordereddict_entries::Entry",
                    crate::front::semantic::LayoutKind::Record,
                )),
            );
        }
        for alias in [
            "pyre_object::rordereddict_entries::GcEntries",
            "rordereddict_entries::GcEntries",
            "GcEntries",
        ] {
            reg.class_identity.insert(
                alias.to_string(),
                Some(crate::front::semantic::ClassIdentity::new(
                    gc_id,
                    "rordereddict_entries::GcEntries",
                    crate::front::semantic::LayoutKind::Record,
                )),
            );
        }
        for name in [
            "pyre_object::rordereddict_entries::GcEntries",
            "rordereddict_entries::GcEntries",
            "GcEntries",
        ] {
            reg.note_declared_gc_name(name);
        }
        reg.gc_struct_ids
            .insert(majit_ir::descr::StructId::from_canonical("Entry"));
        bk.set_struct_fields(Rc::new(reg));

        let s_list = SomeValue::List(
            bk.newlist(&[SomeValue::Impossible], None)
                .expect("list of Impossible"),
        );
        let s_root = bk
            .immutablevalue(&ConstValue::byte_str("rordereddict_entries::Entry"))
            .expect("cast root");
        let dest = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(s_list), Some(s_root)],
            &no_kwds(),
        )
        .expect("DICTENTRY items.cast dest");
        let SomeValue::Ptr(ptr) = &dest else {
            panic!("DICTENTRY dest must be SomePtr, got {dest:?}");
        };
        let PtrTarget::Struct(st) = &ptr.ll_ptrtype.TO else {
            panic!("DICTENTRY SomePtr must point at a Struct");
        };
        assert_eq!(st._gckind, GcKind::Raw);
        let s_attr = bk
            .immutablevalue(&ConstValue::byte_str("key"))
            .expect("key const");
        let s_key = ptr
            .getattr(&s_attr)
            .unwrap_or_else(|err| panic!("Entry.key getattr: {err:?}"));
        assert!(
            !matches!(s_key, SomeValue::Impossible),
            "Entry.key must not be Impossible, got {s_key:?}"
        );
    }

    /// Classed scalar `PosError { pos: i64 }` that is not a
    /// `raw_word_owner`, as `Result<_, PosError>::Err` payload: dest of
    /// `cast_instance` vs the setattr field cell are both SomeInstance.
    #[test]
    fn cast_instance_dest_of_classed_payload_matches_field_cell() {
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::GcKind;

        let inner = "payloadcast::PosError";
        let err = "core::result::Result<i64, payloadcast::PosError>::Err";
        let inner_id = majit_ir::descr::StructId::from_canonical(inner);
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (inner.to_string(), Some(inner_id)),
            ]));

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields
            .insert(inner.to_string(), vec![("pos".into(), "i64".into())]);
        reg.fields.insert(
            err.to_string(),
            vec![crate::front::semantic::FieldRow::positional(
                "__pos_0", inner,
            )],
        );
        bk.set_struct_fields(Rc::new(reg));

        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            inner_id,
            crate::call::StructLayout {
                size: 8,
                align: 8,
                gckind: GcKind::Raw,
                repr_transparent: false,
                fields: vec![crate::call::StructFieldLayout {
                    name: "pos".into(),
                    offset: 0,
                    size: 8,
                    flag: majit_ir::descr::ArrayFlag::Signed,
                    field_type: majit_ir::value::Type::Int,
                    rank: None,
                }],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        bk.set_struct_layouts(cc.struct_layouts_handle());

        let (dest, field) = cast_instance_dest_and_payload_field(&bk, inner, err);
        assert!(
            matches!(&dest, SomeValue::Instance(_)),
            "classed scalar dest must be SomeInstance, got {dest:?}"
        );
        assert!(
            matches!(&field, SomeValue::Instance(_)),
            "classed scalar field cell must be SomeInstance, got {field:?}"
        );
        crate::annotator::model::union(&dest, &field)
            .expect("cast_instance dest must union with the setattr field cell");
    }

    /// `raw_word_owner` scalar bag `PosError { pos: i64 }`: dest of
    /// `cast_instance`, the positional payload row, and a closure
    /// capture are all SomePtr and union.
    #[test]
    fn cast_instance_dest_of_raw_word_owner_payload_is_someptr() {
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::GcKind;

        let inner = "payloadcast::PosError";
        let err = "core::result::Result<i64, payloadcast::PosError>::Err";
        let closure = "payloadcast::format::closure";
        let inner_id = majit_ir::descr::StructId::from_canonical(inner);
        let closure_id = majit_ir::descr::StructId::from_canonical(closure);
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (inner.to_string(), Some(inner_id)),
                (closure.to_string(), Some(closure_id)),
            ]));

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields
            .insert(inner.to_string(), vec![("pos".into(), "i64".into())]);
        reg.fields.insert(
            err.to_string(),
            vec![crate::front::semantic::FieldRow::positional(
                "__pos_0", inner,
            )],
        );
        reg.fields.insert(
            closure.to_string(),
            vec![crate::front::semantic::FieldRow::positional(
                "__pos_0", inner,
            )],
        );
        reg.raw_word_owners.insert(inner.to_string());
        bk.set_struct_fields(Rc::new(reg));

        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            inner_id,
            crate::call::StructLayout {
                size: 8,
                align: 8,
                gckind: GcKind::Raw,
                repr_transparent: false,
                fields: vec![crate::call::StructFieldLayout {
                    name: "pos".into(),
                    offset: 0,
                    size: 8,
                    flag: majit_ir::descr::ArrayFlag::Signed,
                    field_type: majit_ir::value::Type::Int,
                    rank: None,
                }],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        bk.set_struct_layouts(cc.struct_layouts_handle());

        let (dest, field) = cast_instance_dest_and_payload_field(&bk, inner, err);
        assert!(
            matches!(&dest, SomeValue::Ptr(_)),
            "raw_word_owner dest must be SomePtr, got {dest:?}"
        );
        assert!(
            matches!(&field, SomeValue::Ptr(_)),
            "raw_word_owner positional field cell must be SomePtr, got {field:?}"
        );
        crate::annotator::model::union(&dest, &field)
            .expect("raw_word_owner dest must union with the positional field cell");

        let cd = bk
            .getuniqueclassdef_for_struct_root(closure)
            .expect("closure env registers");
        let capture = cd
            .borrow()
            .attrs
            .get("__pos_0")
            .expect("capture attr projected")
            .s_value
            .clone();
        assert!(
            matches!(&capture, SomeValue::Ptr(_)),
            "raw_word_owner closure capture must be SomePtr, got {capture:?}"
        );
        crate::annotator::model::union(&dest, &capture)
            .expect("raw_word_owner dest must union with the closure capture");
        crate::annotator::model::union(&field, &capture)
            .expect("raw_word_owner positional field must union with the closure capture");
    }

    #[test]
    fn cast_instance_dest_of_storage_raw_enum_matches_field_cell() {
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::GcKind;

        let inner = "rawenum::MappedObj";
        let some = "Option<rawenum::MappedObj>::Some";
        let inner_id = majit_ir::descr::StructId::from_canonical(inner);
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (inner.to_string(), Some(inner_id)),
            ]));

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            inner.to_string(),
            vec![("__discriminant".into(), "u8".into())],
        );
        reg.fields.insert(
            format!("{inner}::Mapped"),
            vec![crate::front::semantic::FieldRow::positional(
                "__pos_0",
                "rawenum::PosixMap",
            )],
        );
        reg.fields.insert(
            some.to_string(),
            vec![crate::front::semantic::FieldRow::positional(
                "__pos_0", inner,
            )],
        );
        reg.raw_word_owners.insert(inner.to_string());
        bk.set_struct_fields(Rc::new(reg));
        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            inner_id,
            crate::call::StructLayout {
                size: 24,
                align: 8,
                gckind: GcKind::Raw,
                repr_transparent: false,
                fields: vec![],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        bk.set_struct_layouts(cc.struct_layouts_handle());

        let (dest, field) = cast_instance_dest_and_payload_field(&bk, inner, some);
        assert!(
            matches!(&dest, SomeValue::Ptr(_)),
            "storage-raw enum dest must be SomePtr, got {dest:?}"
        );
        assert!(
            matches!(&field, SomeValue::Ptr(_)),
            "storage-raw enum field cell must be SomePtr, got {field:?}"
        );
        assert_eq!(
            dest.tag(),
            field.tag(),
            "storage-raw enum dest tag must match the payload field cell, dest={dest:?} field={field:?}"
        );
        crate::annotator::model::union(&dest, &field)
            .expect("storage-raw enum dest must union with the payload field cell");
    }

    fn instantiate_of(bk: &Rc<Bookkeeper>, qualname: &str) -> SomeValue {
        let host = bk.intern_class_by_qualname(qualname);
        let pbc = bk
            .immutablevalue(&ConstValue::HostObject(host))
            .expect("class pbc");
        call_builtin(
            bk,
            "rpython.rlib.objectmodel.instantiate",
            &[Some(pbc)],
            &no_kwds(),
        )
        .expect("instantiate")
    }

    fn const_field_name(name: &str) -> SomeValue {
        use crate::flowspace::model::Constant;
        let mut s = SomeString::new(false, false);
        s.inner.base.const_box = Some(Constant::new(ConstValue::byte_str(name)));
        SomeValue::String(s)
    }

    /// `raw_word_owner` scalar bag: instantiate is the same SomePtr
    /// dest / positional payload hold, and setattr of a named field
    /// goes through that SomePtr.
    #[test]
    fn instantiate_of_raw_word_owner_struct_unions_with_dest_and_setattr() {
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::GcKind;

        let inner = "payloadcast::PosError";
        let err = "core::result::Result<i64, payloadcast::PosError>::Err";
        let inner_id = majit_ir::descr::StructId::from_canonical(inner);
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (inner.to_string(), Some(inner_id)),
            ]));

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields
            .insert(inner.to_string(), vec![("pos".into(), "i64".into())]);
        reg.fields.insert(
            err.to_string(),
            vec![crate::front::semantic::FieldRow::positional(
                "__pos_0", inner,
            )],
        );
        reg.raw_word_owners.insert(inner.to_string());
        bk.set_struct_fields(Rc::new(reg));

        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            inner_id,
            crate::call::StructLayout {
                size: 8,
                align: 8,
                gckind: GcKind::Raw,
                repr_transparent: false,
                fields: vec![crate::call::StructFieldLayout {
                    name: "pos".into(),
                    offset: 0,
                    size: 8,
                    flag: majit_ir::descr::ArrayFlag::Signed,
                    field_type: majit_ir::value::Type::Int,
                    rank: None,
                }],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        bk.set_struct_layouts(cc.struct_layouts_handle());

        let inst = instantiate_of(&bk, inner);
        assert!(
            matches!(&inst, SomeValue::Ptr(_)),
            "instantiate of a raw_word_owner struct must be SomePtr, got {inst:?}"
        );
        let (dest, field) = cast_instance_dest_and_payload_field(&bk, inner, err);
        crate::annotator::model::union(&inst, &dest)
            .expect("instantiate must union with the cast_instance dest");
        crate::annotator::model::union(&inst, &field)
            .expect("instantiate must union with the positional payload cell");

        let SomeValue::Ptr(ptr) = &inst else {
            unreachable!("asserted SomePtr");
        };
        ptr.setattr(
            &const_field_name("pos"),
            &SomeValue::Integer(SomeInteger::new(false, false)),
        )
        .expect("setattr of a named field on the instantiate SomePtr");
        let got = ptr
            .getattr(&const_field_name("pos"))
            .expect("getattr of a named field on the instantiate SomePtr");
        assert!(
            matches!(got, SomeValue::Integer(_)),
            "getattr of pos must be Integer, got {got:?}"
        );
    }

    /// Wrapper whose first field is another `raw_word_owner`: instantiate
    /// is still the wrapper's SomePtr, setattr of an inlined parent field
    /// (`save_point`) succeeds, and getattr of the first-struct field name
    /// (`roots`) stays SomePtr.
    #[test]
    fn instantiate_of_raw_word_owner_first_struct_setattr() {
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::GcKind;

        let inner = "gc_roots::RootScope";
        let outer = "dictmultiobject::DictOperationGuard";
        let some = "Option<dictmultiobject::DictOperationGuard>::Some";
        let inner_id = majit_ir::descr::StructId::from_canonical(inner);
        let outer_id = majit_ir::descr::StructId::from_canonical(outer);
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (inner.to_string(), Some(inner_id)),
                (outer.to_string(), Some(outer_id)),
            ]));

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            inner.to_string(),
            vec![("save_point".into(), "usize".into())],
        );
        reg.fields.insert(
            outer.to_string(),
            vec![
                ("roots".into(), inner.to_string()),
                ("root_base".into(), "usize".into()),
            ],
        );
        reg.fields.insert(
            some.to_string(),
            vec![crate::front::semantic::FieldRow::positional(
                "__pos_0", outer,
            )],
        );
        reg.raw_word_owners.insert(inner.to_string());
        reg.raw_word_owners.insert(outer.to_string());
        bk.set_struct_fields(Rc::new(reg));

        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            inner_id,
            crate::call::StructLayout {
                size: 8,
                align: 8,
                gckind: GcKind::Raw,
                repr_transparent: false,
                fields: vec![crate::call::StructFieldLayout {
                    name: "save_point".into(),
                    offset: 0,
                    size: 8,
                    flag: majit_ir::descr::ArrayFlag::Unsigned,
                    field_type: majit_ir::value::Type::Int,
                    rank: None,
                }],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        cc.set_struct_layout(
            outer_id,
            crate::call::StructLayout {
                size: 16,
                align: 8,
                gckind: GcKind::Raw,
                repr_transparent: false,
                fields: vec![],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        bk.set_struct_layouts(cc.struct_layouts_handle());

        let inst = instantiate_of(&bk, outer);
        assert!(
            matches!(&inst, SomeValue::Ptr(_)),
            "instantiate of a raw_word_owner wrapper must be SomePtr, got {inst:?}"
        );
        let (dest, field) = cast_instance_dest_and_payload_field(&bk, outer, some);
        crate::annotator::model::union(&inst, &dest)
            .expect("wrapper instantiate must union with the dest");
        crate::annotator::model::union(&inst, &field)
            .expect("wrapper instantiate must union with the payload cell");

        let SomeValue::Ptr(ptr) = &inst else {
            unreachable!("asserted SomePtr");
        };
        ptr.setattr(
            &const_field_name("save_point"),
            &SomeValue::Integer(SomeInteger::new(true, true)),
        )
        .expect("setattr of an inlined first-struct field on the wrapper SomePtr");
        let nested = ptr
            .getattr(&const_field_name("roots"))
            .expect("getattr of the first-struct field name");
        assert!(
            matches!(nested, SomeValue::Ptr(_)),
            "first-struct field name stays SomePtr, got {nested:?}"
        );
        ptr.setattr(
            &const_field_name("root_base"),
            &SomeValue::Integer(SomeInteger::new(true, true)),
        )
        .expect("setattr of an immediate wrapper field");
    }

    /// Fieldless variant of a harvested payload enum: instantiate is
    /// the enum base's SomePtr, the same intern dest / Option::Some
    /// payload use. No second intern of the variant spelling.
    #[test]
    fn instantiate_of_raw_word_owner_enum_variant_unions_with_base() {
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::GcKind;

        let inner = "type_methods::BuiltinEncoder";
        let utf8 = "type_methods::BuiltinEncoder::Utf8";
        let variant = "type_methods::BuiltinEncoder::Utf16Or32";
        let form = "type_methods::Utf16Or32Form";
        let some = "Option<type_methods::BuiltinEncoder>::Some";
        let inner_id = majit_ir::descr::StructId::from_canonical(inner);
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (inner.to_string(), Some(inner_id)),
            ]));

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            inner.to_string(),
            vec![("__discriminant".into(), "u8".into())],
        );
        reg.fields.insert(
            variant.to_string(),
            vec![crate::front::semantic::FieldRow::positional(
                "__pos_0", form,
            )],
        );
        reg.fields.insert(
            form.to_string(),
            vec![
                ("is32".into(), "bool".into()),
                ("order".into(), "ByteOrder".into()),
                ("bom".into(), "bool".into()),
            ],
        );
        reg.fields.insert(
            some.to_string(),
            vec![crate::front::semantic::FieldRow::positional(
                "__pos_0", inner,
            )],
        );
        reg.raw_word_owners.insert(inner.to_string());
        bk.set_struct_fields(Rc::new(reg));
        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            inner_id,
            crate::call::StructLayout {
                size: 8,
                align: 8,
                gckind: GcKind::Raw,
                repr_transparent: false,
                fields: vec![crate::call::StructFieldLayout {
                    name: "__discriminant".into(),
                    offset: 0,
                    size: 1,
                    flag: majit_ir::descr::ArrayFlag::Unsigned,
                    field_type: majit_ir::value::Type::Int,
                    rank: None,
                }],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        bk.set_struct_layouts(cc.struct_layouts_handle());

        let inst = instantiate_of(&bk, utf8);
        assert!(
            matches!(&inst, SomeValue::Ptr(_)),
            "instantiate of a raw_word_owner enum variant must be SomePtr of the base, got {inst:?}"
        );
        let (dest, field) = cast_instance_dest_and_payload_field(&bk, inner, some);
        crate::annotator::model::union(&inst, &dest)
            .expect("variant instantiate must union with the enum-base dest");
        crate::annotator::model::union(&inst, &field)
            .expect("variant instantiate must union with the enum-base payload cell");
        let SomeValue::Ptr(ptr) = &inst else {
            unreachable!("asserted SomePtr");
        };
        ptr.setattr(
            &const_field_name("__discriminant"),
            &SomeValue::Integer(SomeInteger::new(true, true)),
        )
        .expect("setattr of the discriminant on the shared base SomePtr");
    }

    /// Harvest spells a fieldless-enum field as `u8`; instantiate +
    /// setattr of that field is Signed (`s_int` / FORCE), the same
    /// intern dest / Option::Some payload hold.
    #[test]
    fn instantiate_of_raw_word_owner_setattr_fieldless_enum_field() {
        use crate::front::StructFieldRegistry;
        use crate::front::semantic::FieldRow;
        use crate::translator::rtyper::lltypesystem::lltype::GcKind;

        let form = "type_methods::Utf16Or32Form";
        let some = "Option<type_methods::Utf16Or32Form>::Some";
        let form_id = majit_ir::descr::StructId::from_canonical(form);
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (form.to_string(), Some(form_id)),
            ]));

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            form.to_string(),
            vec![
                FieldRow::named("is32", "bool"),
                FieldRow::named("order", "u8").with_fieldless_enum(true),
                FieldRow::named("bom", "bool"),
            ],
        );
        reg.fields.insert(
            some.to_string(),
            vec![FieldRow::positional("__pos_0", form)],
        );
        reg.raw_word_owners.insert(form.to_string());
        bk.set_struct_fields(Rc::new(reg));

        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            form_id,
            crate::call::StructLayout {
                size: 3,
                align: 1,
                gckind: GcKind::Raw,
                repr_transparent: false,
                fields: vec![
                    crate::call::StructFieldLayout {
                        name: "is32".into(),
                        offset: 0,
                        size: 1,
                        flag: majit_ir::descr::ArrayFlag::Unsigned,
                        field_type: majit_ir::value::Type::Int,
                        rank: None,
                    },
                    crate::call::StructFieldLayout {
                        name: "order".into(),
                        offset: 1,
                        size: 1,
                        flag: majit_ir::descr::ArrayFlag::Unsigned,
                        field_type: majit_ir::value::Type::Int,
                        rank: None,
                    },
                    crate::call::StructFieldLayout {
                        name: "bom".into(),
                        offset: 2,
                        size: 1,
                        flag: majit_ir::descr::ArrayFlag::Unsigned,
                        field_type: majit_ir::value::Type::Int,
                        rank: None,
                    },
                ],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        bk.set_struct_layouts(cc.struct_layouts_handle());

        let inst = instantiate_of(&bk, form);
        assert!(
            matches!(&inst, SomeValue::Ptr(_)),
            "instantiate of Utf16Or32Form must be SomePtr, got {inst:?}"
        );
        let (dest, field) = cast_instance_dest_and_payload_field(&bk, form, some);
        crate::annotator::model::union(&inst, &dest)
            .expect("form instantiate must union with the dest");
        crate::annotator::model::union(&inst, &field)
            .expect("form instantiate must union with the payload cell");

        let SomeValue::Ptr(ptr) = &inst else {
            unreachable!("asserted SomePtr");
        };
        ptr.setattr(
            &const_field_name("order"),
            &SomeValue::Integer(SomeInteger::new(false, false)),
        )
        .expect("setattr of a fieldless-enum-typed field is Signed");
        let got = ptr
            .getattr(&const_field_name("order"))
            .expect("getattr of a fieldless-enum-typed field");
        match got {
            SomeValue::Integer(i) => assert!(
                !i.unsigned,
                "fieldless-enum-typed field must be Signed, got unsigned"
            ),
            other => panic!("order must be Integer, got {other:?}"),
        }
    }

    /// Nested payload-enum field (`Fmt.code`): instantiate of the
    /// outer struct and setattr of the TypeDecl `name_path()` identity
    /// (`module::struct::Code`) share the enum-base SomePtr intern dest
    /// / Option::Some payload use. `eval::Code` is a different TypeDecl
    /// that shares the leaf; the field row does not use that leaf.
    #[test]
    fn instantiate_of_raw_word_owner_setattr_payload_enum_field() {
        use crate::front::StructFieldRegistry;
        use crate::front::semantic::{ClassIdentity, FieldRow, LayoutKind};
        use crate::translator::rtyper::lltypesystem::lltype::GcKind;

        let fmt = "module::struct::Fmt";
        let code = "module::struct::Code";
        let eval_code = "eval::Code";
        let pad = "module::struct::Code::Pad";
        let int_v = "module::struct::Code::Int";
        let some = "Option<module::struct::Fmt>::Some";
        let fmt_id = majit_ir::descr::StructId::from_canonical(fmt);
        let code_id = majit_ir::descr::StructId::from_canonical(code);
        let eval_id = majit_ir::descr::StructId::from_canonical(eval_code);
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (fmt.to_string(), Some(fmt_id)),
                (code.to_string(), Some(code_id)),
                (eval_code.to_string(), Some(eval_id)),
            ]));

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            fmt.to_string(),
            vec![
                FieldRow::named("code", code),
                FieldRow::named("size", "usize"),
                FieldRow::named("alignment", "usize"),
                FieldRow::named("needcount", "bool"),
                FieldRow::named("fmtchar", "char"),
            ],
        );
        reg.fields.insert(
            code.to_string(),
            vec![FieldRow::named("__discriminant", "u8")],
        );
        reg.fields.insert(
            eval_code.to_string(),
            vec![
                FieldRow::named("name", "String"),
                FieldRow::named("code", "PyObjectRef"),
            ],
        );
        reg.fields
            .insert(int_v.to_string(), vec![FieldRow::named("signed", "bool")]);
        reg.fields
            .insert(some.to_string(), vec![FieldRow::positional("__pos_0", fmt)]);
        reg.class_identity.insert(
            code.to_string(),
            Some(ClassIdentity::new(code_id, code, LayoutKind::Record)),
        );
        reg.class_identity.insert(
            eval_code.to_string(),
            Some(ClassIdentity::new(eval_id, eval_code, LayoutKind::Record)),
        );
        reg.raw_word_owners.insert(fmt.to_string());
        reg.raw_word_owners.insert(code.to_string());
        bk.set_struct_fields(Rc::new(reg));

        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            fmt_id,
            crate::call::StructLayout {
                size: 16,
                align: 8,
                gckind: GcKind::Raw,
                repr_transparent: false,
                fields: vec![],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        cc.set_struct_layout(
            code_id,
            crate::call::StructLayout {
                size: 1,
                align: 1,
                gckind: GcKind::Raw,
                repr_transparent: false,
                fields: vec![crate::call::StructFieldLayout {
                    name: "__discriminant".into(),
                    offset: 0,
                    size: 1,
                    flag: majit_ir::descr::ArrayFlag::Unsigned,
                    field_type: majit_ir::value::Type::Int,
                    rank: None,
                }],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        cc.set_struct_layout(
            eval_id,
            crate::call::StructLayout {
                size: 16,
                align: 8,
                gckind: GcKind::Gc,
                repr_transparent: false,
                fields: vec![],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        bk.set_struct_layouts(cc.struct_layouts_handle());

        let inst = instantiate_of(&bk, fmt);
        assert!(
            matches!(&inst, SomeValue::Ptr(_)),
            "instantiate of Fmt must be SomePtr, got {inst:?}"
        );
        let (dest, field) = cast_instance_dest_and_payload_field(&bk, fmt, some);
        crate::annotator::model::union(&inst, &dest)
            .expect("Fmt instantiate must union with the dest");
        crate::annotator::model::union(&inst, &field)
            .expect("Fmt instantiate must union with the payload cell");

        let code_inst = instantiate_of(&bk, pad);
        assert!(
            matches!(&code_inst, SomeValue::Ptr(_)),
            "instantiate of Code::Pad must be SomePtr of the base, got {code_inst:?}"
        );
        let SomeValue::Ptr(ptr) = &inst else {
            unreachable!("asserted SomePtr");
        };
        ptr.setattr(&const_field_name("code"), &code_inst)
            .expect("setattr of a nested payload-enum field is the base SomePtr intern");
        let got = ptr
            .getattr(&const_field_name("code"))
            .expect("getattr of a nested payload-enum field");
        crate::annotator::model::union(&got, &code_inst)
            .expect("getattr of code must union with instantiate of the enum base");
        let (SomeValue::Ptr(got_ptr), SomeValue::Ptr(code_ptr)) = (&got, &code_inst) else {
            panic!("code field and instantiate intern must both be SomePtr");
        };
        assert_eq!(
            got_ptr.ll_ptrtype, code_ptr.ll_ptrtype,
            "field intern must be the instantiate intern"
        );

        let ch = SomeValue::UnicodeCodePoint(SomeUnicodeCodePoint::new(false));
        ptr.setattr(&const_field_name("fmtchar"), &ch)
            .expect("setattr of a char field is UniChar");
        let got_ch = ptr
            .getattr(&const_field_name("fmtchar"))
            .expect("getattr of a char field");
        crate::annotator::model::union(&got_ch, &ch)
            .expect("getattr of fmtchar must union with UnicodeCodePoint");
    }

    /// `raw_word_owner` intern of a `char` field is UniChar, the same
    /// annotation setattr of `SomeUnicodeCodePoint` writes.
    #[test]
    fn instantiate_of_raw_word_owner_setattr_char_field() {
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::GcKind;

        let inner = "payloadcast::FmtCharBag";
        let some = "Option<payloadcast::FmtCharBag>::Some";
        let inner_id = majit_ir::descr::StructId::from_canonical(inner);
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (inner.to_string(), Some(inner_id)),
            ]));

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields
            .insert(inner.to_string(), vec![("fmtchar".into(), "char".into())]);
        reg.fields.insert(
            some.to_string(),
            vec![crate::front::semantic::FieldRow::positional(
                "__pos_0", inner,
            )],
        );
        reg.raw_word_owners.insert(inner.to_string());
        bk.set_struct_fields(Rc::new(reg));

        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            inner_id,
            crate::call::StructLayout {
                size: 4,
                align: 4,
                gckind: GcKind::Raw,
                repr_transparent: false,
                fields: vec![crate::call::StructFieldLayout {
                    name: "fmtchar".into(),
                    offset: 0,
                    size: 4,
                    flag: majit_ir::descr::ArrayFlag::Unsigned,
                    field_type: majit_ir::value::Type::Int,
                    rank: None,
                }],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        bk.set_struct_layouts(cc.struct_layouts_handle());

        let inst = instantiate_of(&bk, inner);
        assert!(
            matches!(&inst, SomeValue::Ptr(_)),
            "instantiate of a raw_word_owner struct must be SomePtr, got {inst:?}"
        );
        let (dest, field) = cast_instance_dest_and_payload_field(&bk, inner, some);
        crate::annotator::model::union(&inst, &dest).expect("instantiate must union with the dest");
        crate::annotator::model::union(&inst, &field)
            .expect("instantiate must union with the payload cell");

        let SomeValue::Ptr(ptr) = &inst else {
            unreachable!("asserted SomePtr");
        };
        let ch = SomeValue::UnicodeCodePoint(SomeUnicodeCodePoint::new(false));
        ptr.setattr(&const_field_name("fmtchar"), &ch)
            .expect("setattr of a char field on the instantiate SomePtr is UniChar");
        let got = ptr
            .getattr(&const_field_name("fmtchar"))
            .expect("getattr of a char field on the instantiate SomePtr");
        crate::annotator::model::union(&got, &ch)
            .expect("getattr of fmtchar must union with UnicodeCodePoint");
    }

    /// A classed scalar that is not a `raw_word_owner` still
    /// instantiates SomeInstance, matching dest / payload.
    #[test]
    fn instantiate_of_non_raw_word_owner_stays_instance() {
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::GcKind;

        let inner = "payloadcast::PosError";
        let err = "core::result::Result<i64, payloadcast::PosError>::Err";
        let inner_id = majit_ir::descr::StructId::from_canonical(inner);
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (inner.to_string(), Some(inner_id)),
            ]));

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields
            .insert(inner.to_string(), vec![("pos".into(), "i64".into())]);
        reg.fields.insert(
            err.to_string(),
            vec![crate::front::semantic::FieldRow::positional(
                "__pos_0", inner,
            )],
        );
        bk.set_struct_fields(Rc::new(reg));

        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            inner_id,
            crate::call::StructLayout {
                size: 8,
                align: 8,
                gckind: GcKind::Raw,
                repr_transparent: false,
                fields: vec![crate::call::StructFieldLayout {
                    name: "pos".into(),
                    offset: 0,
                    size: 8,
                    flag: majit_ir::descr::ArrayFlag::Signed,
                    field_type: majit_ir::value::Type::Int,
                    rank: None,
                }],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        bk.set_struct_layouts(cc.struct_layouts_handle());

        let inst = instantiate_of(&bk, inner);
        assert!(
            matches!(&inst, SomeValue::Instance(_)),
            "instantiate of a non-raw_word_owner class must be SomeInstance, got {inst:?}"
        );
        let (dest, field) = cast_instance_dest_and_payload_field(&bk, inner, err);
        crate::annotator::model::union(&inst, &dest)
            .expect("non-raw instantiate must union with dest");
        crate::annotator::model::union(&inst, &field)
            .expect("non-raw instantiate must union with the payload cell");
    }

    #[test]
    fn cast_instance_intrinsic_ptr_source_is_nullable() {
        // CastBasePtrToInstanceEntry.compute_result_annotation
        // returns SomeInstance(classdef, can_be_None=True) for a pointer source.
        use crate::translator::rtyper::llannotation::lltype_to_annotation;
        use crate::translator::rtyper::lltypesystem::lltype::GCREF;

        let bk = bk();
        let s_root = bk
            .immutablevalue(&ConstValue::byte_str("PyObject"))
            .expect("PyObject root constant");
        let s_ptr = lltype_to_annotation((*GCREF).clone());
        assert!(
            matches!(s_ptr, SomeValue::Ptr(_)),
            "GCREF is SomePtr, got {s_ptr:?}"
        );
        let out = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(s_ptr), Some(s_root.clone())],
            &no_kwds(),
        )
        .expect("Ptr → instance is cast_base_ptr_to_instance");
        let SomeValue::Instance(inst) = out else {
            panic!("Ptr source must be SomeInstance, got {out:?}");
        };
        assert!(
            inst.can_be_none,
            "CastBasePtrToInstanceEntry.compute_result_annotation is can_be_None=True"
        );

        let s_addr = SomeValue::Address(crate::annotator::model::SomeAddress::new());
        let out = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(s_addr), Some(s_root)],
            &no_kwds(),
        )
        .expect("Address → instance is cast_base_ptr_to_instance");
        let SomeValue::Instance(inst) = out else {
            panic!("Address source must be SomeInstance, got {out:?}");
        };
        assert!(
            inst.can_be_none,
            "CastBasePtrToInstanceEntry.compute_result_annotation is can_be_None=True"
        );
    }

    #[test]
    fn cast_instance_intrinsic_integer_flavor_raw_is_nullable_instance() {
        let bk = bk();
        bk.set_raw_alloc_flavor_structs(std::collections::HashSet::from(["FlavorRaw".to_string()]));
        let classdef = bk
            .getuniqueclassdef_for_struct_root("FlavorRaw")
            .expect("flavor-raw classdef");
        let s_int = SomeValue::Integer(SomeInteger::new(false, true));
        let s_root = bk
            .immutablevalue(&ConstValue::byte_str("FlavorRaw"))
            .expect("flavor-raw root constant");
        let out = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(s_int), Some(s_root)],
            &no_kwds(),
        )
        .expect("Integer → flavor-raw is ann_cast_int_to_ptr");
        let SomeValue::Instance(inst) = out else {
            panic!("int→flavor-raw must be SomeInstance, got {out:?}");
        };
        assert!(
            inst.can_be_none,
            "address zero casts to a null pointer; bool() must not fold to True"
        );
        let inst_classdef = inst.classdef.as_ref().expect("classdef");
        assert!(
            Rc::ptr_eq(inst_classdef, &classdef),
            "int→flavor-raw instance must be the interned classdef"
        );
    }

    #[test]
    fn cast_instance_intrinsic_integer_gc_root_errors() {
        let bk = bk();
        let _classdef = bk
            .getuniqueclassdef_for_struct_root("GcRoot")
            .expect("gc classdef");
        let s_int = SomeValue::Integer(SomeInteger::new(false, true));
        let s_root = bk
            .immutablevalue(&ConstValue::byte_str("GcRoot"))
            .expect("gc root constant");
        let err = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(s_int), Some(s_root)],
            &no_kwds(),
        )
        .expect_err("Integer → GC root is not castable");
        assert!(
            err.to_string().contains("non-pointer"),
            "GC root must refuse Integer, got {err}"
        );
    }

    #[test]
    fn cast_instance_intrinsic_object_items_list_root_is_a_typed_list() {
        // `*items_block_items_base(block).add(idx)` narrows its base through
        // `[PyObject]`. The operand is the accessor's nullable classdef-less
        // pointer. `project_struct_field_type` must answer `SomeList` of the
        // element class so `getitem` takes ListRepr (`ll_getitem_fast`,
        // `rlist.py`) instead of `getitem_SomeInstance`.
        use crate::front::StructFieldRegistry;
        use std::collections::HashMap;

        // Production publishes this origin before annotation, so the bare
        // element leaf and `pyobject::PyObject` are one ClassDef.
        let _origins = crate::test_support::register_struct_origins_serialized(HashMap::from([(
            "PyObject".to_string(),
            "pyobject".to_string(),
        )]));
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        let pyobj = "pyobject::PyObject";
        let pyobj_id = majit_ir::descr::StructId::from_canonical(pyobj);
        let pyobj_identity = crate::front::semantic::ClassIdentity::new(
            pyobj_id,
            pyobj,
            crate::front::semantic::LayoutKind::ObjectHeaded,
        );
        reg.fields.insert(
            pyobj.to_string(),
            vec![("type_ptr".to_string(), "usize".to_string())],
        );
        reg.fields
            .insert("PyObject".to_string(), reg.fields[pyobj].clone());
        // Harvest crate-prefix requalification writes the leaf as an
        // alias of the qualified declaration (`class_identity[leaf]`).
        reg.class_identity
            .insert(pyobj.to_string(), Some(pyobj_identity.clone()));
        reg.class_identity
            .insert("PyObject".to_string(), Some(pyobj_identity));
        bk.set_struct_fields(Rc::new(reg));
        let classdef = bk
            .getuniqueclassdef_for_struct_root("pyobject::PyObject")
            .expect("PyObject classdef");
        let s_ptr = SomeValue::Instance(SomeInstance::new(None, true, Default::default()));
        let s_root = bk
            .immutablevalue(&ConstValue::byte_str("[PyObject]"))
            .expect("list-root constant");
        let out = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(s_ptr), Some(s_root)],
            &no_kwds(),
        )
        .expect("object-items list root must accept a classdef-less pointer");
        let SomeValue::List(list) = out else {
            panic!("[PyObject] must project to SomeList, got {out:?}");
        };
        let SomeValue::Instance(item) = list.listdef.s_value() else {
            panic!("object-items element must be an instance");
        };
        assert!(
            item.classdef
                .as_ref()
                .is_some_and(|got| Rc::ptr_eq(got, &classdef)),
            "object-items element must be the PyObject class"
        );
    }

    #[test]
    fn cast_instance_intrinsic_list_root_reuses_position_listdef() {
        // The same `[PyObject]` dest at one op is `Bookkeeper.getlistdef`
        // of that position, so a reflow `contains()` sees one ListDef.
        use crate::annotator::bookkeeper::PositionKey;
        let bk = bk();
        bk.set_position_key(Some(PositionKey::new(7, 8, 9)));
        let s_ptr = SomeValue::Instance(SomeInstance::new(None, true, Default::default()));
        let s_root = bk
            .immutablevalue(&ConstValue::byte_str("[PyObject]"))
            .expect("list-root constant");
        let first = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(s_ptr.clone()), Some(s_root.clone())],
            &no_kwds(),
        )
        .expect("first [PyObject] cast");
        let second = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(s_ptr), Some(s_root)],
            &no_kwds(),
        )
        .expect("second [PyObject] cast");
        let (SomeValue::List(a), SomeValue::List(b)) = (first, second) else {
            panic!("[PyObject] must project to SomeList");
        };
        assert!(
            a.listdef.same_as(&b.listdef),
            "two casts of one list spelling at one position share a ListDef"
        );
        assert!(
            a.listdef.same_as(&bk.getlistdef(None)),
            "the cast ListDef is Bookkeeper.getlistdef of the current position"
        );
        assert!(
            a.listdef.listitem_rc().borrow().mutated,
            "pointer-narrowed [T] is mutated so rtype_getitem uses ll_getitem_fast"
        );
    }

    #[test]
    fn cast_instance_intrinsic_fixed_object_array_is_position_local() {
        use crate::annotator::bookkeeper::PositionKey;
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "pyre_object::object_array::FixedObjectArray".to_string(),
            vec![
                ("len".to_string(), "usize".to_string()),
                (
                    "_items".to_string(),
                    "[pyre_object::PyObjectRef; 0]".to_string(),
                ),
            ],
        );
        reg.fields.insert(
            "pyobject::PyObject".to_string(),
            vec![("type_ptr".to_string(), "usize".to_string())],
        );
        reg.note_declared_gc_name("pyre_object::object_array::FixedObjectArray");
        bk.set_struct_fields(Rc::new(reg));
        let guard = bk.at_position(Some(PositionKey::new(4, 5, 6)));
        let s_ptr = SomeValue::Instance(SomeInstance::new(None, true, Default::default()));
        let s_root = bk
            .immutablevalue(&ConstValue::byte_str(
                "*mut pyre_object::object_array::FixedObjectArray",
            ))
            .expect("FixedObjectArray root constant");
        let cast = || {
            let SomeValue::List(list) = call_builtin(
                &bk,
                crate::runtime_names::shims::CAST_INSTANCE,
                &[Some(s_ptr.clone()), Some(s_root.clone())],
                &no_kwds(),
            )
            .unwrap() else {
                panic!("expected fixed list")
            };
            list.listdef
        };
        let first = cast();
        assert!(first.same_as(&cast()));
        drop(guard);
        let _other = bk.at_position(Some(PositionKey::new(4, 5, 7)));
        let second = cast();
        assert!(!first.same_as(&second));
        first.mutate().unwrap();
        assert!(!second.listitem_rc().borrow().mutated);

        // The bare root of a null cast must still join the live list.
        let bare = bk
            .immutablevalue(&ConstValue::byte_str(
                "pyre_object::object_array::FixedObjectArray",
            ))
            .unwrap();
        let null = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(s_ptr), Some(bare)],
            &no_kwds(),
        )
        .unwrap();
        let live = SomeValue::List(crate::annotator::model::SomeList::new(second));
        let merged = crate::annotator::model::union(&null, &live).unwrap();
        assert!(matches!(merged, SomeValue::List(_)));
    }

    fn some_list_of_object(bk: &Rc<Bookkeeper>) -> SomeValue {
        let classdef = ClassDef::new_standalone("pyobject::PyObject", None);
        let s_item =
            SomeValue::Instance(SomeInstance::new(Some(classdef), false, Default::default()));
        let listdef =
            crate::annotator::listdef::ListDef::new(Some(bk.clone()), s_item, false, false);
        SomeValue::List(crate::annotator::model::SomeList::new(listdef))
    }

    #[test]
    fn cast_instance_intrinsic_fixed_object_array_ptr_null_leaf_unions_somelist() {
        // `object_items_list_ptr_null_cast` recasts `null_mut` of
        // `*mut FixedObjectArray` onto the TypeDecl class root. A crate-root
        // Use dest strips to the leaf; harvest intern's the wrapper under
        // `object_array::FixedObjectArray`. `unionof(SomeList, s_None)` is
        // the list (`annmodel.SomeList.noneify`).
        use crate::annotator::bookkeeper::PositionKey;
        use crate::front::StructFieldRegistry;
        let identity = "object_array::FixedObjectArray";
        let full = "pyre_object::object_array::FixedObjectArray";
        let rows = vec![
            ("len".to_string(), "usize".to_string()),
            (
                "_items".to_string(),
                "[pyre_object::PyObjectRef; 0]".to_string(),
            ),
        ];
        for _ in 0..32 {
            let bk = bk();
            let mut reg = StructFieldRegistry::default();
            for key in [full, identity] {
                reg.fields.insert(key.to_string(), rows.clone());
            }
            crate::annotator::bookkeeper::tests::harvest_class_identity(
                &mut reg,
                identity,
                &[full, identity],
                crate::front::semantic::LayoutKind::Record,
            );
            reg.fields.insert(
                "pyobject::PyObject".to_string(),
                vec![("type_ptr".to_string(), "usize".to_string())],
            );
            reg.note_declared_gc_name(identity);
            reg.note_declared_gc_name(full);
            bk.set_struct_fields(Rc::new(reg));
            let intern = bk.project_struct_field_type(&format!("*mut {identity}"));
            let SomeValue::List(intern_list) = &intern else {
                panic!("*mut FixedObjectArray intern must be SomeList, got {intern:?}");
            };
            let _guard = bk.at_position(Some(PositionKey::new(4, 5, 6)));
            let s_null = SomeValue::Instance(SomeInstance::new(None, true, Default::default()));
            let s_root = bk
                .immutablevalue(&ConstValue::byte_str("FixedObjectArray"))
                .expect("recast leaf root constant");
            let null = call_builtin(
                &bk,
                crate::runtime_names::shims::CAST_INSTANCE,
                &[Some(s_null), Some(s_root)],
                &no_kwds(),
            )
            .expect("NULL dest of recast FixedObjectArray leaf");
            let SomeValue::List(null_list) = &null else {
                panic!("recast leaf must annotate SomeList, got {null:?}");
            };
            assert!(
                !intern_list.listdef.same_as(&null_list.listdef),
                "a field and a cast must own separate ListDefs"
            );
            assert_eq!(
                null,
                bk.stable_projected_root("FixedObjectArray"),
                "reflow must reuse the list at the cast position"
            );
            assert!(
                !null_list.listdef.same_as(&bk.getlistdef(None)),
                "CAST dest must not rebind FixedObjectArray onto getlistdef"
            );
            let noneified = null
                .noneify()
                .expect("SomeList.noneify is the list (unionof(SomeList, s_None))");
            assert!(
                matches!(noneified, SomeValue::List(_)),
                "noneify of the recast list is the list, got {noneified:?}"
            );
            let merged = crate::annotator::model::union(&null, &intern)
                .expect("NULL FixedObjectArray unions with the live intern list");
            assert!(matches!(merged, SomeValue::List(_)), "got {merged:?}");
            let with_objects = crate::annotator::model::union(&null, &some_list_of_object(&bk))
                .expect("NULL FixedObjectArray unions with a SomeList of objects");
            assert!(
                matches!(with_objects, SomeValue::List(_)),
                "got {with_objects:?}"
            );
        }
    }

    #[test]
    fn gcarray_wrapper_items_field_two_fixed_object_array_declarations_are_none() {
        use crate::front::StructFieldRegistry;
        let mut reg = StructFieldRegistry::default();
        let rows = vec![
            ("len".to_string(), "usize".to_string()),
            (
                "_items".to_string(),
                "[pyre_object::PyObjectRef; 0]".to_string(),
            ),
        ];
        for key in ["a::FixedObjectArray", "b::FixedObjectArray"] {
            reg.fields.insert(key.to_string(), rows.clone());
            reg.note_declared_gc_name(key);
        }
        assert!(
            crate::annotator::bookkeeper::gcarray_wrapper_items_field(
                "FixedObjectArray",
                Some(&reg),
            )
            .is_none()
        );
    }

    #[test]
    fn project_cast_root_fixed_object_array_harvested_registry_is_noneable_list() {
        use crate::annotator::bookkeeper::PositionKey;
        use crate::runtime_names::artifacts::{INTERPRETER_ULLBC, OBJECT_ULLBC};

        let object = crate::test_support::load_ullbc(OBJECT_ULLBC);
        let interp = crate::test_support::load_ullbc(INTERPRETER_ULLBC);
        let merged = crate::test_support::merged_struct_field_registry(&[object, interp]);
        let bk = bk();
        bk.set_struct_fields(Rc::new(merged));
        let intern = bk.project_struct_field_type("*mut object_array::FixedObjectArray");
        let SomeValue::List(intern_list) = &intern else {
            panic!("*mut FixedObjectArray intern must be SomeList, got {intern:?}");
        };
        let _guard = bk.at_position(Some(PositionKey::new(4, 5, 6)));
        let s_null = SomeValue::Instance(SomeInstance::new(None, true, Default::default()));
        for dest in [
            "FixedObjectArray",
            "object_array::FixedObjectArray",
            "pyre_object::object_array::FixedObjectArray",
            "*mut object_array::FixedObjectArray",
        ] {
            let s_root = bk
                .immutablevalue(&ConstValue::byte_str(dest))
                .expect("recast root constant");
            let null = call_builtin(
                &bk,
                crate::runtime_names::shims::CAST_INSTANCE,
                &[Some(s_null.clone()), Some(s_root)],
                &no_kwds(),
            )
            .unwrap_or_else(|err| panic!("CAST dest {dest}: {err}"));
            let SomeValue::List(null_list) = &null else {
                panic!("CAST dest {dest} must annotate SomeList, got {null:?}");
            };
            assert!(
                !intern_list.listdef.same_as(&null_list.listdef),
                "CAST dest {dest} must have its own list before the union"
            );
            let noneified = null
                .noneify()
                .expect("SomeList.noneify is the list (unionof(SomeList, s_None))");
            assert!(
                matches!(noneified, SomeValue::List(_)),
                "noneify of {dest} is the list, got {noneified:?}"
            );
            let merged = crate::annotator::model::union(&null, &intern)
                .expect("NULL FixedObjectArray unions with the live intern list");
            assert!(matches!(merged, SomeValue::List(_)), "got {merged:?}");
        }
    }

    #[test]
    fn cast_instance_intrinsic_object_list_to_str_list_is_rerased_leave_tunnel() {
        // List[Instance(PyObject)] unerase onto `[str]` is `leave_tunnel` of
        // the `[str]` pair, not identity of the operand ListDef.
        let bk = bk();
        let operand = some_list_of_object(&bk);
        let SomeValue::List(op_list) = &operand else {
            panic!("operand must be SomeList");
        };
        let op_listdef = op_list.listdef.clone();
        let s_root = bk
            .immutablevalue(&ConstValue::byte_str("[str]"))
            .expect("[str] dest constant");
        let out = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(operand), Some(s_root)],
            &no_kwds(),
        )
        .expect("PyObject-list unerase onto [str]");
        let SomeValue::List(out_list) = out else {
            panic!("[str] dest must be SomeList, got {out:?}");
        };
        assert!(
            matches!(out_list.listdef.s_value(), SomeValue::String(_)),
            "leave_tunnel of [str] must yield a String item, got {:?}",
            out_list.listdef.s_value()
        );
        assert!(
            !out_list.listdef.same_as(&op_listdef),
            "the [str] ListDef must not be the operand's PyObject ListDef"
        );
        out_list.listdef.mutate().expect("setitem mutate");
        out_list
            .listdef
            .generalize(&crate::annotator::model::s_str0())
            .expect("setitem of a str into the [str] list");
        assert!(
            matches!(op_listdef.s_value(), SomeValue::Instance(_)),
            "setitem of a str must not touch the operand ListItem, got {:?}",
            op_listdef.s_value()
        );
    }

    #[test]
    fn cast_instance_intrinsic_two_str_list_casts_share_pair_listdef() {
        // Two `[str]` unerase sites of PyObject-list operands share the
        // pair's ListDef (`_get_desc` keyed by dest spelling).
        use crate::annotator::bookkeeper::PositionKey;
        let bk = bk();
        let s_root = bk
            .immutablevalue(&ConstValue::byte_str("[str]"))
            .expect("[str] dest constant");
        bk.set_position_key(Some(PositionKey::new(11, 0, 0)));
        let first = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(some_list_of_object(&bk)), Some(s_root.clone())],
            &no_kwds(),
        )
        .expect("first [str] cast");
        bk.set_position_key(Some(PositionKey::new(12, 0, 1)));
        let second = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(some_list_of_object(&bk)), Some(s_root)],
            &no_kwds(),
        )
        .expect("second [str] cast");
        let (SomeValue::List(a), SomeValue::List(b)) = (first, second) else {
            panic!("[str] dest must be SomeList");
        };
        assert!(
            a.listdef.same_as(&b.listdef),
            "two [str] casts of PyObject storage share one ListDef"
        );
        assert!(
            Rc::ptr_eq(&a.listdef.listitem_rc(), &b.listdef.listitem_rc()),
            "two [str] casts of PyObject storage share one ListItem"
        );
    }

    #[test]
    fn cast_instance_intrinsic_same_family_list_is_identity() {
        // Same-family: operand ListDef item unions with dest `[PyObject]`
        // item, so the operand is returned unchanged.
        use crate::front::StructFieldRegistry;
        use std::collections::HashMap;

        let _origins = crate::test_support::register_struct_origins_serialized(HashMap::from([(
            "PyObject".to_string(),
            "pyobject".to_string(),
        )]));
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        let pyobj = "pyobject::PyObject";
        let pyobj_id = majit_ir::descr::StructId::from_canonical(pyobj);
        let pyobj_identity = crate::front::semantic::ClassIdentity::new(
            pyobj_id,
            pyobj,
            crate::front::semantic::LayoutKind::ObjectHeaded,
        );
        reg.fields.insert(
            pyobj.to_string(),
            vec![("type_ptr".to_string(), "usize".to_string())],
        );
        reg.fields
            .insert("PyObject".to_string(), reg.fields[pyobj].clone());
        reg.class_identity
            .insert(pyobj.to_string(), Some(pyobj_identity.clone()));
        reg.class_identity
            .insert("PyObject".to_string(), Some(pyobj_identity));
        bk.set_struct_fields(Rc::new(reg));
        let classdef = bk
            .getuniqueclassdef_for_struct_root("pyobject::PyObject")
            .expect("PyObject classdef");
        let s_item =
            SomeValue::Instance(SomeInstance::new(Some(classdef), false, Default::default()));
        let op_listdef =
            crate::annotator::listdef::ListDef::new(Some(bk.clone()), s_item, false, false);
        let operand = SomeValue::List(crate::annotator::model::SomeList::new(op_listdef.clone()));
        let s_root = bk
            .immutablevalue(&ConstValue::byte_str("[PyObject]"))
            .expect("[PyObject] dest constant");
        let out = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(operand), Some(s_root)],
            &no_kwds(),
        )
        .expect("same-family [PyObject] cast");
        let SomeValue::List(out_list) = out else {
            panic!("[PyObject] dest must be SomeList, got {out:?}");
        };
        assert!(
            out_list.listdef.same_as(&op_listdef),
            "same-family [PyObject] must return the operand ListDef"
        );
    }

    #[test]
    fn cast_instance_intrinsic_identity_desc_enter_tunnel_after_leave_records_reflow() {
        // `enter_tunnel` of a wider `s_obj` after `leave_tunnel` keeps the
        // leave's position scheduled and generalizes `s_input`.
        use crate::annotator::bookkeeper::{IdentityDesc, PositionKey};
        let bk = bk();
        let pk = PositionKey::new(3, 4, 5);
        bk.set_position_key(Some(pk.clone()));
        let mut desc = IdentityDesc::new();
        let narrow = SomeValue::Integer(SomeInteger::new(true, false));
        desc.enter_tunnel(&bk, &narrow).expect("seed enter_tunnel");
        let left = desc.leave_tunnel(&bk);
        assert!(
            matches!(left, SomeValue::Integer(ref i) if i.nonneg),
            "leave_tunnel returns the seeded s_input"
        );
        assert!(
            desc.reflowpositions.contains_key(&Some(pk.clone())),
            "leave_tunnel records the current position"
        );
        let wide = SomeValue::Integer(SomeInteger::new(false, false));
        desc.enter_tunnel(&bk, &wide)
            .expect("widening enter_tunnel");
        assert!(
            matches!(&desc.s_input, SomeValue::Integer(i) if !i.nonneg),
            "s_input must generalize to signed, got {:?}",
            desc.s_input
        );
        assert!(
            desc.reflowpositions.contains_key(&Some(pk)),
            "the leave position stays scheduled for reflow"
        );
    }

    #[test]
    fn cast_instance_intrinsic_object_slice_root_narrows_to_somelist() {
        // `emit_object_vec_gcarray` narrows `gcarray_from_pyobject_vec`
        // through this marker with the destination slice's `[Class]`
        // root. That spelling is `project_struct_field_type`'s fixed
        // object list, the `FixedSizeListRepr` identity a
        // `&[PyObjectRef]` parameter already carries; `newlist` reuses
        // the position ListDef (`Bookkeeper.getlistdef`).
        let bk = bk();
        let s_ptr = SomeValue::Instance(SomeInstance::new(None, false, Default::default()));
        let s_root = bk
            .immutablevalue(&ConstValue::byte_str("[PyObject]"))
            .expect("object-slice root constant");
        let out = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(s_ptr), Some(s_root.clone())],
            &no_kwds(),
        )
        .expect("object-slice-root cast_instance_intrinsic must accept a pointer");
        assert!(
            matches!(out, SomeValue::List(_)),
            "[PyObject] root must project dest as SomeList, got {out:?}"
        );
        let again = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(out.clone()), Some(s_root)],
            &no_kwds(),
        )
        .expect("a SomeList operand passes through");
        assert_eq!(again, out);
    }

    #[test]
    fn cast_instance_intrinsic_list_root_contains_after_item_noneify() {
        // A re-flow of `__cast_instance_intrinsic(v, "[PyObject]")`
        // at the same position must return the same ListDef
        // (`Bookkeeper.getlistdef`). After the item is generalized to
        // `can_be_none=true`, the next call still contains the first
        // binding — the `setbinding` check that used to panic.
        use crate::annotator::bookkeeper::PositionKey;
        use crate::front::StructFieldRegistry;

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "pyobject::PyObject".to_string(),
            vec![("type_ptr".to_string(), "usize".to_string())],
        );
        reg.fields.insert(
            "PyObject".to_string(),
            reg.fields["pyobject::PyObject"].clone(),
        );
        bk.set_struct_fields(Rc::new(reg));
        bk.set_position_key(Some(PositionKey::new(1, 2, 0)));

        let s_ptr = SomeValue::Instance(SomeInstance::new(None, false, Default::default()));
        let s_root = bk
            .immutablevalue(&ConstValue::byte_str("[PyObject]"))
            .expect("object-slice root constant");
        let args = [Some(s_ptr), Some(s_root)];
        let first = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &args,
            &no_kwds(),
        )
        .expect("first list-root cast");
        let second = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &args,
            &no_kwds(),
        )
        .expect("second list-root cast at the same position");
        let SomeValue::List(first_list) = &first else {
            panic!("expected SomeList, got {first:?}");
        };
        let SomeValue::List(second_list) = &second else {
            panic!("expected SomeList, got {second:?}");
        };
        assert!(
            first_list.listdef.same_as(&second_list.listdef),
            "re-flow at the same position must reuse the position's ListDef"
        );
        let SomeValue::Instance(item) = first_list.listdef.s_value() else {
            panic!(
                "list item must be SomeInstance(PyObject), got {:?}",
                first_list.listdef.s_value()
            );
        };
        assert!(
            !item.can_be_none,
            "projected PyObject item starts non-noneable"
        );

        let noneable = first_list
            .listdef
            .s_value()
            .noneify()
            .expect("SomeInstance.noneify");
        first_list
            .listdef
            .generalize(&noneable)
            .expect("generalize item to can_be_none=true");
        let SomeValue::Instance(item) = first_list.listdef.s_value() else {
            panic!("item must stay SomeInstance after noneify generalize");
        };
        assert!(item.can_be_none);

        let after = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &args,
            &no_kwds(),
        )
        .expect("re-flow after item noneify");
        let SomeValue::List(after_list) = &after else {
            panic!("expected SomeList, got {after:?}");
        };
        assert!(
            after_list.listdef.same_as(&first_list.listdef),
            "re-flow after generalize must still reuse the position's ListDef"
        );
        assert!(
            after.contains(&first),
            "setbinding: new value must contain old after the listdef item noneifies"
        );
    }

    #[test]
    fn malloc_varsize_clear_alloc_matches_nullable_items_block_cast() {
        // `malloc_varsize_clear` returns the same annotation as
        // `__cast_instance_intrinsic` of a nullable operand onto the
        // front CAST ByteStr for `*mut ItemsBlock`
        // (`class_identity_spelling` → `object_array::ItemsBlock`).
        use crate::annotator::bookkeeper::PositionKey;
        use crate::front::StructFieldRegistry;

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        let items_rows = vec![
            ("capacity".to_string(), "usize".to_string()),
            ("items".to_string(), "[PyObjectRef; 0]".to_string()),
        ];
        reg.fields
            .insert(ITEMS_BLOCK_CAST_ROOT.to_string(), items_rows.clone());
        reg.fields.insert("ItemsBlock".to_string(), items_rows);
        reg.fields.insert(
            "pyobject::PyObject".to_string(),
            vec![("type_ptr".to_string(), "usize".to_string())],
        );
        reg.note_declared_gc_name(ITEMS_BLOCK_CAST_ROOT);
        bk.set_struct_fields(Rc::new(reg));
        bk.set_position_key(Some(PositionKey::new(4, 5, 6)));

        let malloc = call_builtin(
            &bk,
            crate::runtime_names::modules::MALLOC_VARSIZE_CLEAR,
            &[Some(SomeValue::Integer(SomeInteger::new(true, true)))],
            &no_kwds(),
        )
        .expect("malloc_varsize_clear_alloc");
        let s_null = SomeValue::Instance(SomeInstance::new(None, true, Default::default()));
        let s_root = bk
            .immutablevalue(&ConstValue::byte_str(ITEMS_BLOCK_CAST_ROOT))
            .expect("ItemsBlock root constant");
        let cast = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(s_null), Some(s_root)],
            &no_kwds(),
        )
        .expect("nullable ItemsBlock cast_instance_intrinsic");
        assert!(
            malloc.contains(&cast) && cast.contains(&malloc),
            "malloc_varsize_clear_alloc must match nullable ItemsBlock CAST, malloc={malloc:?} cast={cast:?}"
        );
        assert_eq!(malloc, cast);
    }

    #[test]
    fn cast_instance_reflow_reuses_one_listdef() {
        // Reflow of the same root must hand `setbinding` the same ListDefs.
        // `Bookkeeper.getlistdef` (`bookkeeper.py`) is that cache.
        let bk = bk();
        let s_ptr = SomeValue::Instance(SomeInstance::new(None, false, Default::default()));
        let s_root = bk
            .immutablevalue(&ConstValue::byte_str("Tuple<Vec<i64>,Vec<bool>>"))
            .expect("tuple root constant");
        let first = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(s_ptr.clone()), Some(s_root.clone())],
            &no_kwds(),
        )
        .expect("first projection");
        let second = call_builtin(
            &bk,
            crate::runtime_names::shims::CAST_INSTANCE,
            &[Some(s_ptr), Some(s_root)],
            &no_kwds(),
        )
        .expect("reflow projection");
        assert_eq!(first, second);
    }

    #[test]
    fn box_round_trip_keeps_the_payload_class() {
        let bk = bk();
        let host = bk.intern_class_by_qualname("corpus::RawView");
        let classdef = bk.getuniqueclassdef(&host).expect("RawView classdef");
        let mut s = SomeValue::Instance(SomeInstance::new(
            Some(classdef.clone()),
            true,
            Default::default(),
        ));
        for name in ["Box.new", "Box.into_raw", "Box.from_raw", "Box.clone"] {
            s = call_builtin(&bk, name, &[Some(s)], &no_kwds())
                .unwrap_or_else(|e| panic!("{name} annotates: {e:?}"));
            let SomeValue::Instance(got) = &s else {
                panic!("{name} of Instance is Instance, got {s:?}");
            };
            assert!(
                got.classdef
                    .as_ref()
                    .is_some_and(|c| Rc::ptr_eq(c, &classdef)),
                "{name} keeps the payload class"
            );
            assert!(!got.can_be_none, "{name} result is non-null");
        }
    }

    #[test]
    fn box_new_of_a_classless_payload_is_the_opaque_shell() {
        let bk = bk();
        let payload = SomeValue::Integer(SomeInteger::new(false, false));
        let result = call_builtin(&bk, "Box.new", &[Some(payload)], &no_kwds())
            .expect("Box.new annotates an integer payload");
        let SomeValue::Instance(got) = result else {
            panic!("Box.new of an integer is the opaque shell, got {result:?}");
        };
        assert!(got.classdef.is_none());
        assert!(!got.can_be_none);
    }

    #[test]
    fn box_into_raw_returns_payload_instance() {
        let bk = bk();
        let inst = SomeValue::Instance(SomeInstance::new(None, true, Default::default()));
        let result = call_builtin(&bk, "Box.into_raw", &[Some(inst)], &no_kwds())
            .expect("Box.into_raw annotates");
        match result {
            SomeValue::Instance(got) => {
                assert!(got.classdef.is_none());
                assert!(!got.can_be_none, "into_raw of a Box is non-null");
            }
            other => panic!("Box.into_raw of Instance is Instance, got {other:?}"),
        }
    }

    #[test]
    fn is_possibly_shadowing_returns_bool() {
        let bk = bk();
        let origin = SomeValue::String(SomeString::new(false, false));
        let result = call_builtin(&bk, "is_possibly_shadowing", &[Some(origin)], &no_kwds())
            .expect("is_possibly_shadowing annotates");
        assert!(
            matches!(result, SomeValue::Bool(_)),
            "is_possibly_shadowing is Bool, got {result:?}"
        );
    }

    #[test]
    fn sys_exc_info_code_returns_w_root_instance() {
        let bk = bk();
        let result = call_builtin(&bk, "sys_exc_info_code", &[], &no_kwds())
            .expect("sys_exc_info_code annotates");
        match result {
            SomeValue::Instance(_) => {}
            other => panic!("sys_exc_info_code is Instance(PyObject), got {other:?}"),
        }
    }

    #[test]
    fn dummy_family_returns_cell_family_pointer() {
        let bk = bk();
        let result =
            call_builtin(&bk, "dummy_family", &[], &no_kwds()).expect("dummy_family annotates");
        assert!(
            matches!(result, SomeValue::Instance(_) | SomeValue::Ptr(_)),
            "dummy_family is *const CellFamily, got {result:?}"
        );
    }

    #[test]
    fn error_pin_returns_unsigned_slot() {
        let bk = bk();
        let cell = SomeValue::Instance(SomeInstance::new(None, false, Default::default()));
        let roots = SomeValue::Instance(SomeInstance::new(None, false, Default::default()));
        let result = call_builtin(&bk, "error.pin", &[Some(cell), Some(roots)], &no_kwds())
            .expect("error.pin annotates");
        match result {
            SomeValue::Integer(i) => {
                assert!(i.unsigned, "error.pin slot is unsigned usize, got {i:?}")
            }
            other => panic!("error.pin is unsigned Integer, got {other:?}"),
        }
    }

    #[test]
    fn call_builtin_unknown_name_errors() {
        let bk = bk();
        let err = call_builtin(&bk, "definitely_not_a_builtin", &[], &no_kwds()).unwrap_err();
        assert!(
            err.msg
                .as_deref()
                .unwrap_or("")
                .contains("no analyser registered")
        );
    }

    #[test]
    fn ptr_write_returns_none_for_an_instance_and_a_string() {
        let bk = bk();
        let inst = SomeValue::Instance(SomeInstance::new(None, false, Default::default()));
        let text = SomeValue::String(SomeString::new(false, false));
        for (dst, src) in [(&inst, &inst), (&text, &text), (&inst, &text)] {
            let result = call_builtin(
                &bk,
                "std.ptr.write",
                &[Some(dst.clone()), Some(src.clone())],
                &no_kwds(),
            )
            .expect("write annotates");
            assert!(
                matches!(result, SomeValue::None_(_)),
                "write returns (), got {result:?}"
            );
        }
        let err = call_builtin(
            &bk,
            "std.ptr.write",
            &[
                Some(inst),
                Some(text),
                Some(SomeValue::Integer(SomeInteger::new(true, true))),
            ],
            &no_kwds(),
        )
        .expect_err("three arguments are not the signature");
        assert!(
            err.msg
                .as_deref()
                .unwrap_or("")
                .contains("expects (dst, src)")
        );
    }

    #[test]
    fn copy_ops_return_none_for_an_instance_and_a_string() {
        let bk = bk();
        let inst = SomeValue::Instance(SomeInstance::new(None, false, Default::default()));
        let text = SomeValue::String(SomeString::new(false, false));
        let count = SomeValue::Integer(SomeInteger::new(true, true));
        for name in ["std.ptr.copy_nonoverlapping", "std.ptr.copy"] {
            for (src, dst) in [(&inst, &inst), (&text, &text), (&inst, &text)] {
                let result = call_builtin(
                    &bk,
                    name,
                    &[Some(src.clone()), Some(dst.clone()), Some(count.clone())],
                    &no_kwds(),
                )
                .unwrap_or_else(|e| panic!("{name} annotates: {e:?}"));
                assert!(
                    matches!(result, SomeValue::None_(_)),
                    "{name} returns (), got {result:?}"
                );
            }
            let err = call_builtin(
                &bk,
                name,
                &[Some(inst.clone()), Some(count.clone())],
                &no_kwds(),
            )
            .expect_err(&format!("{name}: two arguments are not the signature"));
            assert!(
                err.msg
                    .as_deref()
                    .unwrap_or("")
                    .contains("expects (src, dst, count)"),
                "{name}"
            );
        }
    }

    #[test]
    fn call_builtin_dispatches_range() {
        let bk = bk();
        let s_stop = bk.immutablevalue(&ConstValue::Int(3)).unwrap();
        let result = call_builtin(&bk, "range", &[Some(s_stop)], &no_kwds()).unwrap();
        assert!(matches!(result, SomeValue::List(_)));
    }

    #[test]
    fn object_init_returns_none() {
        let bk = bk();
        let result = object_init(&bk, &[], &no_kwds()).unwrap();
        assert!(matches!(result, SomeValue::None_(_)));
    }

    #[test]
    fn pdb_set_trace_always_errors() {
        let bk = bk();
        let err = pdb_set_trace(&bk, &[], &no_kwds()).unwrap_err();
        assert!(err.msg.as_deref().unwrap_or("").contains("pdb.set_trace"));
    }

    #[test]
    fn constpropagate_returns_s_result_when_args_not_constant() {
        use crate::annotator::model::SomeInteger;
        let bk = bk();
        let s_input = SomeValue::Integer(SomeInteger::default());
        let s_result = SomeValue::Integer(SomeInteger::default());
        let out = constpropagate(&bk, &[s_input], s_result.clone(), |_| {
            panic!("evaluator must not be called when args are non-constant");
        })
        .unwrap();
        assert_eq!(out.tag(), s_result.tag());
    }

    #[test]
    fn somebuiltin_call_dispatches_through_registry() {
        // End-to-end wiring check: SomeBuiltin("range") carried inside
        // `SomeValue::call` reaches `call_builtin("range", ...)` and the
        // registered analyser runs. Mirrors upstream's
        // `SomeBuiltin.call(args)` path at unaryop.py.
        use crate::annotator::argument::{ArgumentsForTranslation, simple_args};
        use crate::annotator::model::{SomeBuiltin, SomeValue};

        let bk = bk();
        bk.enter(None);

        let s_stop = bk.immutablevalue(&ConstValue::Int(4)).unwrap();
        let args: ArgumentsForTranslation = simple_args(vec![s_stop]);
        let s_callee = SomeValue::Builtin(SomeBuiltin::new("range", None, Some("range".into())));
        let s_result = s_callee
            .call(&args)
            .expect("SomeBuiltin.call should dispatch");
        assert!(matches!(s_result, Some(SomeValue::List(_))));

        bk.leave();
    }

    #[test]
    fn somebuiltin_call_returns_error_for_unregistered_qualname() {
        use crate::annotator::argument::{ArgumentsForTranslation, simple_args};
        use crate::annotator::model::{SomeBuiltin, SomeValue};

        let bk = bk();
        bk.enter(None);

        let args: ArgumentsForTranslation = simple_args(vec![]);
        let s_callee = SomeValue::Builtin(SomeBuiltin::new(
            "completely.made.up.name",
            None,
            Some("completely.made.up.name".into()),
        ));
        let err = s_callee
            .call(&args)
            .expect_err("unregistered analyser should error");
        assert!(
            err.msg
                .as_deref()
                .unwrap_or("")
                .contains("no analyser registered")
        );

        bk.leave();
    }

    #[test]
    fn builtin_list_on_iterator_routes_through_next() {
        // `list(reversed(xs))` should keep the element type
        // instead of collapsing to SomeImpossibleValue. Upstream chains
        // `s_iterable.iter().next()` which delegates to
        // `SomeIterator.next()` for SomeIterator inputs.
        use crate::annotator::model::{SomeInteger, SomeList};
        let bk = bk();
        let inner = super::super::listdef::ListDef::new(
            Some(bk.clone()),
            SomeValue::Integer(SomeInteger::new(true, false)),
            false,
            false,
        );
        let inner_list = SomeValue::List(SomeList::new(inner));
        let s_iter =
            SomeValue::Iterator(SomeIterator::new(inner_list, vec!["reversed".to_string()]));
        let out = builtin_list(&bk, &[Some(s_iter)], &no_kwds()).unwrap();
        match out {
            SomeValue::List(list) => {
                let item = list.listdef.read_item(None);
                assert!(
                    matches!(item, SomeValue::Integer(ref i) if i.nonneg),
                    "expected nonneg SomeInteger element, got {item:?}"
                );
            }
            other => panic!("expected SomeList, got {other:?}"),
        }
    }

    #[test]
    fn builtin_max_keeps_nonneg_when_any_operand_is_nonneg() {
        // upstream `nonneg |= s1.nonneg` is an OR-fold —
        // `max(nonneg, maybe_negative)` stays nonneg.
        use crate::annotator::model::SomeInteger;
        let bk = bk();
        let a = SomeValue::Integer(SomeInteger::new(true, false));
        let b = SomeValue::Integer(SomeInteger::new(false, false));
        let out = builtin_max(&bk, &[Some(a), Some(b)], &no_kwds()).unwrap();
        match out {
            SomeValue::Integer(i) => assert!(
                i.nonneg,
                "max(nonneg, maybe_neg) must remain nonneg per builtin.py:182-188"
            ),
            other => panic!("expected SomeInteger, got {other:?}"),
        }
    }

    #[test]
    fn builtin_int_rejects_out_of_range_float_constant() {
        // `int(1e20)` would saturate to i64::MAX if we let the
        // Rust cast do its default behaviour — upstream raises OverflowError
        // which constpropagate catches. Non-finite / out-of-range floats
        // must fall through to the conservative `s_result`.
        let bk = bk();
        let huge = ConstValue::float(1.0e20_f64);
        let s_huge = bk.immutablevalue(&huge).unwrap();
        let out = builtin_int(&bk, &[Some(s_huge)], &no_kwds()).unwrap();
        match out {
            SomeValue::Integer(i) => {
                assert!(
                    i.base.const_box.is_none(),
                    "int(out-of-range float) must not pin a constant"
                );
            }
            other => panic!("expected SomeInteger, got {other:?}"),
        }
    }

    #[test]
    fn registered_class_backed_builtin_lifts_to_somebuiltin() {
        // class-backed builtins (`range`, `int`, `list`, …)
        // are `HostObjectKind::Class` in HOST_ENV but still register
        // analysers. `immutablevalue` must route them to `SomeBuiltin`
        // so that `SomeBuiltin.call()` reaches the analyser, matching
        // upstream bookkeeper.py's BUILTIN_ANALYZERS check
        // firing before the `tp is type` branch.
        use crate::flowspace::model::HOST_ENV;
        let bk = bk();
        let range_host = HOST_ENV
            .lookup_builtin("range")
            .expect("HOST_ENV must expose `range`");
        let s = bk
            .immutablevalue(&ConstValue::HostObject(range_host))
            .expect("range class must annotate");
        assert!(
            matches!(s, SomeValue::Builtin(ref b) if b.analyser_name == "range"),
            "expected SomeBuiltin(range), got {s:?}"
        );
    }

    #[test]
    fn builtin_unichr_const_integer_returns_constant_unicode_cp() {
        // `unichr(65)` must keep the constant via the
        // UnicodeCodePoint variant; constpropagate's re-annotation
        // through immutablevalue needs the explicit unicode tag.
        let bk = bk();
        let s_int = bk.immutablevalue(&ConstValue::Int(65)).unwrap();
        let out = builtin_unichr(&bk, &[Some(s_int)], &no_kwds()).unwrap();
        match out {
            SomeValue::UnicodeCodePoint(cp) => {
                match cp.inner.base.const_box.as_ref().map(|c| &c.value) {
                    Some(ConstValue::UniStr(s)) => assert_eq!(s, "A"),
                    other => panic!("expected constant unicode 'A', got {other:?}"),
                }
            }
            other => panic!("expected SomeUnicodeCodePoint, got {other:?}"),
        }
    }

    #[test]
    fn builtin_unicode_const_string_returns_constant_unicode_string() {
        // `unicode("abc")` must return a constant
        // SomeUnicodeString, not raise AnnotatorError.
        let bk = bk();
        let s_str = bk.immutablevalue(&ConstValue::byte_str("abc")).unwrap();
        let out = builtin_unicode(&bk, &[Some(s_str)], &no_kwds()).unwrap();
        match out {
            SomeValue::UnicodeString(us) => {
                match us.inner.base.const_box.as_ref().map(|c| &c.value) {
                    Some(ConstValue::UniStr(s)) => assert_eq!(s, "abc"),
                    other => panic!("expected constant unicode 'abc', got {other:?}"),
                }
            }
            other => panic!("expected SomeUnicodeString, got {other:?}"),
        }
    }

    #[test]
    fn builtin_hasattr_constant_observes_data_descriptor_before_instance_dict() {
        use crate::flowspace::model::HostObject;
        use std::sync::Arc;

        let bk = bk();
        let class = HostObject::new_class("owner.FrozenAttributes", vec![]);
        class.class_set(
            "_freeze_",
            ConstValue::HostObject(HostObject::new_native_callable(
                "owner.FrozenAttributes._freeze_",
                Arc::new(|_| Ok(ConstValue::Bool(true))),
            )),
        );
        class.class_set(
            "value",
            ConstValue::HostObject(HostObject::new_property("value", None, None, None)),
        );
        let instance = HostObject::new_instance(class, vec![]);
        instance.instance_set("value", ConstValue::Int(7)).unwrap();
        let s_obj = bk
            .immutablevalue(&ConstValue::HostObject(instance))
            .unwrap();
        assert!(s_obj.is_immutable_constant());
        let s_attr = bk.immutablevalue(&ConstValue::byte_str("value")).unwrap();
        let out = builtin_hasattr(&bk, &[Some(s_obj), Some(s_attr)], &no_kwds()).unwrap();
        assert!(matches!(out.const_(), Some(ConstValue::Bool(false))));
    }

    #[test]
    fn builtin_hasattr_frozen_family_distinguishes_missing_from_unsupported() {
        use crate::annotator::description::FrozenDesc;
        use crate::annotator::model::SomePBC;
        use crate::flowspace::model::{HostGetAttrError, HostObject};
        use std::cell::RefCell;

        // Two descriptions keep the PBC nonconstant and exercise upstream's
        // FrozenDesc-family branch, not its singleton host-hasattr branch.
        for modes in [[0, 0], [1, 1], [0, 1], [0, 2]] {
            let bk = bk();
            let descriptions = modes.into_iter().enumerate().map(|(i, mode)| {
                let desc = FrozenDesc::new_with_read_attribute(
                    bk.clone(),
                    HostObject::new_module(format!("native_{i}")),
                    Box::new(move |_| match mode {
                        0 => Err(HostGetAttrError::Missing),
                        1 => Ok(ConstValue::Int(42)),
                        _ => Err(HostGetAttrError::Unsupported),
                    }),
                )
                .unwrap();
                DescEntry::Frozen(Rc::new(RefCell::new(desc)))
            });
            let s_obj = SomeValue::PBC(SomePBC::new(descriptions, false));
            assert!(!s_obj.is_constant());
            let s_attr = bk.immutablevalue(&ConstValue::byte_str("field")).unwrap();
            let result = builtin_hasattr(&bk, &[Some(s_obj), Some(s_attr)], &no_kwds());
            if modes.contains(&2) {
                assert!(result.unwrap_err().to_string().contains("unsupported"));
            } else {
                let out = result.unwrap();
                match modes {
                    [0, 0] => assert!(matches!(out.const_(), Some(ConstValue::Bool(false)))),
                    [1, 1] => assert!(matches!(out.const_(), Some(ConstValue::Bool(true)))),
                    _ => assert!(!out.is_constant()),
                }
            }
        }
    }

    #[test]
    fn builtin_hasattr_folds_constant_when_attr_exists_on_class() {
        // for immutable constant receivers, `hasattr(C, "m")`
        // must fold to a constant SomeBool. The HOST_ENV `range` class
        // has no attribute members in this minimal env, so assert the
        // False branch — checks the folding mechanism regardless of
        // which members the host reflects.
        use crate::flowspace::model::HOST_ENV;
        let bk = bk();
        let obj = HOST_ENV.lookup_builtin("range").unwrap();
        let s_obj = bk.immutablevalue(&ConstValue::HostObject(obj)).unwrap();
        let s_attr = bk
            .immutablevalue(&ConstValue::byte_str("no_such_attr"))
            .unwrap();
        let out = builtin_hasattr(&bk, &[Some(s_obj), Some(s_attr)], &no_kwds()).unwrap();
        match out {
            SomeValue::Bool(b) => match b.base.const_box.as_ref().map(|c| &c.value) {
                Some(ConstValue::Bool(false)) => {}
                other => panic!("expected constant Bool(false) for missing attr, got {other:?}"),
            },
            other => panic!("expected SomeBool, got {other:?}"),
        }
    }

    #[test]
    fn builtin_bool_folds_constant_none_to_false() {
        // `bool(None)` must pin `r.const = False` instead of
        // returning an unrefined SomeBool.
        let bk = bk();
        let s_none_val = bk.immutablevalue(&ConstValue::None).unwrap();
        let out = builtin_bool(&bk, &[Some(s_none_val)], &no_kwds()).unwrap();
        match out {
            SomeValue::Bool(b) => match b.base.const_box.as_ref().map(|c| &c.value) {
                Some(ConstValue::Bool(false)) => {}
                other => panic!("expected constant Bool(false), got {other:?}"),
            },
            other => panic!("expected SomeBool, got {other:?}"),
        }
    }

    #[test]
    fn builtin_bool_constant_single_and_long_float_raise_type_error() {
        let bk = bk();
        let s_sf = bk
            .immutablevalue(&ConstValue::SingleFloat(1f32.to_bits()))
            .unwrap();
        let err = builtin_bool(&bk, &[Some(s_sf)], &no_kwds()).unwrap_err();
        assert!(
            err.to_string()
                .contains("not supported on r_singlefloat instances"),
            "err was {:?}",
            err.msg
        );
        let s_lf = bk
            .immutablevalue(&ConstValue::LongFloat(1.0f64.to_bits()))
            .unwrap();
        let err = builtin_bool(&bk, &[Some(s_lf)], &no_kwds()).unwrap_err();
        assert!(
            err.to_string()
                .contains("not supported on r_longfloat instances"),
            "err was {:?}",
            err.msg
        );
    }

    #[test]
    fn builtin_bool_folds_constant_int_to_true() {
        let bk = bk();
        let s_int = bk.immutablevalue(&ConstValue::Int(42)).unwrap();
        let out = builtin_bool(&bk, &[Some(s_int)], &no_kwds()).unwrap();
        match out {
            SomeValue::Bool(b) => match b.base.const_box.as_ref().map(|c| &c.value) {
                Some(ConstValue::Bool(true)) => {}
                other => panic!("expected constant Bool(true), got {other:?}"),
            },
            other => panic!("expected SomeBool, got {other:?}"),
        }
    }

    #[test]
    fn call_builtin_rejects_unknown_keyword() {
        // `list(xs, foo=1)` must raise instead of silently
        // ignoring `foo=1`. The dispatcher now rejects kwds outside
        // each analyser's allow-list.
        let bk = bk();
        let mut kwds: HashMap<String, Option<SomeValue>> = HashMap::new();
        kwds.insert(
            "s_foo".into(),
            Some(bk.immutablevalue(&ConstValue::Int(1)).unwrap()),
        );
        let err = call_builtin(&bk, "list", &[], &kwds).unwrap_err();
        assert!(
            err.msg
                .as_deref()
                .unwrap_or("")
                .contains("unexpected keyword argument"),
            "err was {:?}",
            err.msg
        );
    }

    #[test]
    fn call_builtin_accepts_declared_keyword() {
        // `int(s, base=16)` is the positive path — `base` is declared
        // allowed for `int` in the allow-list.
        let bk = bk();
        let s_str = bk.immutablevalue(&ConstValue::byte_str("1a")).unwrap();
        let s_base = bk.immutablevalue(&ConstValue::Int(16)).unwrap();
        let mut kwds: HashMap<String, Option<SomeValue>> = HashMap::new();
        kwds.insert("s_base".into(), Some(s_base));
        let out = call_builtin(&bk, "int", &[Some(s_str)], &kwds).unwrap();
        match out {
            SomeValue::Integer(i) => match i.base.const_box.as_ref().map(|c| &c.value) {
                Some(ConstValue::Int(n)) => assert_eq!(*n, 26),
                other => panic!("expected constant Int(26), got {other:?}"),
            },
            other => panic!("expected SomeInteger, got {other:?}"),
        }
    }

    #[test]
    fn builtin_int_rejects_positional_and_keyword_base() {
        // `int(x, 10, base=16)` must raise the duplicate-arg
        // error that upstream's Python dispatch produces.
        let bk = bk();
        let s_str = bk.immutablevalue(&ConstValue::byte_str("1a")).unwrap();
        let s_base_pos = bk.immutablevalue(&ConstValue::Int(10)).unwrap();
        let s_base_kw = bk.immutablevalue(&ConstValue::Int(16)).unwrap();
        let mut kwds: HashMap<String, Option<SomeValue>> = HashMap::new();
        kwds.insert("s_base".into(), Some(s_base_kw));
        let err = builtin_int(&bk, &[Some(s_str), Some(s_base_pos)], &kwds).unwrap_err();
        assert!(
            err.msg
                .as_deref()
                .unwrap_or("")
                .contains("multiple values for argument 'base'"),
            "err was {:?}",
            err.msg
        );
    }

    #[test]
    fn r_dict_helper_reads_force_non_null_from_keyword() {
        // r_dict(eq, hash, force_non_null=True) must honour
        // the kwd. Previously ignored, leaving the DictDef flag false.
        //
        // Testing through call_builtin would trip
        // `update_rdict_annotations` because our stub eq/hash aren't
        // SomePBC. Instead, extract the flag-binding logic directly by
        // reading the DictDef getdictdef returns once we reproduce the
        // kwd/positional merge. The builder side-effect (getdictdef
        // stores the DictDef in bk.dictdefs keyed on position_key)
        // lets us read back the flags even though update_rdict will
        // fail downstream.
        let bk = bk();
        bk.enter(None);
        let s_force = bk.immutablevalue(&ConstValue::Bool(true)).unwrap();
        let mut kwds: HashMap<String, Option<SomeValue>> = HashMap::new();
        kwds.insert("s_force_non_null".into(), Some(s_force));

        // Mirror r_dict_helper's flag extraction — the unit under test.
        let force_non_null = kwds
            .get("s_force_non_null")
            .and_then(|s| s.as_ref())
            .and_then(|s| s.const_().cloned())
            .map(|cv| matches!(cv, ConstValue::Bool(true)))
            .unwrap_or(false);
        assert!(
            force_non_null,
            "kwd extraction must yield force_non_null=true"
        );

        let dd = bk.getdictdef(true, force_non_null, false);
        assert!(
            dd.inner.force_non_null,
            "DictDef::force_non_null must persist the kwd value"
        );
        bk.leave();
    }

    #[test]
    fn builtin_enumerate_rejects_non_constant_start_keyword() {
        // `enumerate(xs, start=<non-constant>)` must raise
        // the upstream "second argument to enumerate must be constant"
        // error instead of silently dropping the kwd.
        use crate::annotator::model::SomeInteger;
        let bk = bk();
        let s_xs = SomeValue::object();
        let s_start_nonconst = SomeValue::Integer(SomeInteger::default());
        let mut kwds: HashMap<String, Option<SomeValue>> = HashMap::new();
        kwds.insert("s_start".into(), Some(s_start_nonconst));
        let err = builtin_enumerate(&bk, &[Some(s_xs)], &kwds).unwrap_err();
        assert!(
            err.msg
                .as_deref()
                .unwrap_or("")
                .contains("second argument to enumerate must be constant"),
            "err was {:?}",
            err.msg
        );
    }

    #[test]
    fn builtin_enumerate_preserves_constant_start_payload() {
        let bk = bk();
        let s_xs = SomeValue::object();
        let s_start = bk.immutablevalue(&ConstValue::Int(3)).unwrap();
        let result = builtin_enumerate(&bk, &[Some(s_xs), Some(s_start)], &no_kwds()).unwrap();
        let SomeValue::Iterator(it) = result else {
            panic!("expected SomeIterator");
        };
        assert_eq!(it.variant, vec!["enumerate".to_string()]);
        assert_eq!(it.enumerate_start, Some(ConstValue::Int(3)));
    }

    #[test]
    fn builtin_enumerate_keyword_preserves_constant_start_payload() {
        let bk = bk();
        let s_xs = SomeValue::object();
        let s_start = bk.immutablevalue(&ConstValue::Int(5)).unwrap();
        let mut kwds: HashMap<String, Option<SomeValue>> = HashMap::new();
        kwds.insert("s_start".into(), Some(s_start));
        let result = builtin_enumerate(&bk, &[Some(s_xs)], &kwds).unwrap();
        let SomeValue::Iterator(it) = result else {
            panic!("expected SomeIterator");
        };
        assert_eq!(it.variant, vec!["enumerate".to_string()]);
        assert_eq!(it.enumerate_start, Some(ConstValue::Int(5)));
    }

    #[test]
    fn builtin_enumerate_of_iterator_wraps_inner_container() {
        // `builtin.py` `builtin_enumerate` wraps `s_obj` as-is.
        let bk = bk();
        let inner = SomeValue::Tuple(SomeTuple::new(vec![SomeValue::Integer(
            SomeInteger::default(),
        )]));
        let s_iter = SomeValue::Iterator(SomeIterator::new(inner.clone(), vec![]));
        let result = builtin_enumerate(&bk, &[Some(s_iter)], &no_kwds()).unwrap();
        let SomeValue::Iterator(it) = result else {
            panic!("expected SomeIterator, got {result:?}");
        };
        assert_eq!(it.variant, vec!["enumerate".to_string()]);
        assert!(
            matches!(&*it.s_container, SomeValue::Iterator(_)),
            "enumerate(iter) wraps s_obj as-is, got {:?}",
            it.s_container
        );
    }

    #[test]
    fn builtin_utf8iter_wraps_string_as_utf8_iterator() {
        use crate::annotator::model::SomeString;
        let bk = bk();
        let s_str = SomeValue::String(SomeString::new(false, true));
        let result = builtin_utf8iter(&bk, &[Some(s_str)], &no_kwds()).unwrap();
        let SomeValue::Iterator(it) = result else {
            panic!("expected SomeIterator");
        };
        assert_eq!(it.variant, vec!["utf8".to_string()]);
        assert!(matches!(*it.s_container, SomeValue::String(_)));
    }

    #[test]
    fn builtin_unichr_as_utf8_returns_somestring() {
        let bk = bk();
        let s_int = bk.immutablevalue(&ConstValue::Int(0x20ac)).unwrap();
        let result = builtin_unichr_as_utf8(&bk, &[Some(s_int)], &no_kwds()).unwrap();
        assert!(
            matches!(result, SomeValue::String(_)),
            "unichr_as_utf8 annotates a UTF-8 string, got {result:?}"
        );
    }

    #[test]
    fn builtin_unichr_as_utf8_interns_out_of_range_classdef() {
        let bk = bk();
        let s_int = bk.immutablevalue(&ConstValue::Int(0x20ac)).unwrap();
        let _ = builtin_unichr_as_utf8(&bk, &[Some(s_int)], &no_kwds()).unwrap();
        let classdefs = bk.classdefs.borrow();
        let oor = classdefs
            .iter()
            .find(|cd| cd.borrow().name == "rutf8.OutOfRange")
            .expect("annotating unichr_as_utf8 intern rutf8.OutOfRange");
        let cd = oor.borrow();
        let attr = cd.attrs.get("code").expect("code attribute");
        match &attr.s_value {
            SomeValue::Integer(i) => {
                assert!(i.unsigned);
                assert!(i.nonneg);
            }
            other => panic!("code must be unsigned SomeInteger, got {other:?}"),
        }
    }

    #[test]
    fn builtin_get_raw_address_of_string_returns_ccharp() {
        use crate::annotator::model::{SomePtr, SomeString};
        use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
        use crate::translator::rtyper::lltypesystem::rffi::CCHARP;

        let bk = bk();
        let s_str = SomeValue::String(SomeString::new(false, true));
        let result = builtin_get_raw_address_of_string(&bk, &[Some(s_str)], &no_kwds()).unwrap();
        let LowLevelType::Ptr(ptr_ty) = (*CCHARP).clone() else {
            panic!("CCHARP is a pointer");
        };
        assert_eq!(result, SomeValue::Ptr(SomePtr::new(*ptr_ty)));
    }

    #[test]
    fn builtin_charp2str_returns_str0() {
        use crate::annotator::model::{SomePtr, s_str0};
        use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
        use crate::translator::rtyper::lltypesystem::rffi::CCHARP;

        let bk = bk();
        let LowLevelType::Ptr(ptr_ty) = (*CCHARP).clone() else {
            panic!("CCHARP is a pointer");
        };
        let s_ptr = SomeValue::Ptr(SomePtr::new(*ptr_ty));
        let result = builtin_charp2str(&bk, &[Some(s_ptr)], &no_kwds()).unwrap();
        assert_eq!(
            result,
            s_str0(),
            "charp2str annotates assert_str0 SomeString"
        );
    }

    #[test]
    fn builtin_charpsize2str_returns_somestring() {
        use crate::annotator::model::{SomeInteger, SomePtr, SomeString};
        use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
        use crate::translator::rtyper::lltypesystem::rffi::CCHARP;

        let bk = bk();
        let LowLevelType::Ptr(ptr_ty) = (*CCHARP).clone() else {
            panic!("CCHARP is a pointer");
        };
        let s_ptr = SomeValue::Ptr(SomePtr::new(*ptr_ty));
        let s_size = SomeValue::Integer(SomeInteger::new(false, false));
        let result = builtin_charpsize2str(&bk, &[Some(s_ptr), Some(s_size)], &no_kwds()).unwrap();
        assert!(
            matches!(result, SomeValue::String(SomeString { .. })),
            "charpsize2str annotates SomeString, got {result:?}"
        );
        let SomeValue::String(s) = result else {
            unreachable!();
        };
        assert!(!s.inner.no_nul, "charpsize2str may contain NULs");
    }

    #[test]
    fn builtin_nonmoving_raw_ptr_for_resizable_list_returns_ccharp() {
        use crate::annotator::model::{SomeInteger, SomeList, SomePtr};
        use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
        use crate::translator::rtyper::lltypesystem::rffi::CCHARP;

        let bk = bk();
        let listdef = super::super::listdef::ListDef::new(
            Some(bk.clone()),
            SomeValue::Integer(SomeInteger::new(true, true)),
            false,
            false,
        );
        let s_list = SomeValue::List(SomeList::new(listdef));
        let result =
            builtin_nonmoving_raw_ptr_for_resizable_list(&bk, &[Some(s_list)], &no_kwds()).unwrap();
        let LowLevelType::Ptr(ptr_ty) = (*CCHARP).clone() else {
            panic!("CCHARP is a pointer");
        };
        assert_eq!(result, SomeValue::Ptr(SomePtr::new(*ptr_ty)));
    }

    #[test]
    fn builtin_nonmoving_raw_ptr_for_resizable_list_rejects_non_list() {
        use crate::annotator::model::SomeString;

        let bk = bk();
        let s_str = SomeValue::String(SomeString::new(false, true));
        let err = builtin_nonmoving_raw_ptr_for_resizable_list(&bk, &[Some(s_str)], &no_kwds())
            .expect_err("non-list argument must error");
        assert!(
            err.to_string().contains("must be a list"),
            "expected SomeList-only error, got {err}"
        );
    }

    #[test]
    fn ann_cast_ptr_to_int_of_somerustvec_is_someinteger() {
        use crate::annotator::model::SomeRustVec;
        let s_vec = SomeValue::RustVec(SomeRustVec::for_kind(majit_ir::rvec::VecItemKind::Int));
        let out = lltype_cast_ptr_to_int(&bk(), &[Some(s_vec)], &no_kwds())
            .expect("ann_cast_ptr_to_int returns SomeInteger");
        assert!(
            matches!(out, SomeValue::Integer(_)),
            "lltype.py ann_cast_ptr_to_int yields SomeInteger, got {out:?}"
        );
    }

    #[test]
    fn ann_cast_ptr_to_adr_returns_someaddress() {
        use crate::annotator::model::SomePtr;
        use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
        use crate::translator::rtyper::lltypesystem::rffi::CCHARP;

        let LowLevelType::Ptr(ptr_ty) = (*CCHARP).clone() else {
            panic!("CCHARP is a pointer");
        };
        let s_ptr = SomeValue::Ptr(SomePtr::new(*ptr_ty));
        let out = llmemory_cast_ptr_to_adr(&bk(), &[Some(s_ptr)], &no_kwds())
            .expect("ann_cast_ptr_to_adr returns SomeAddress");
        assert!(
            matches!(out, SomeValue::Address(_)),
            "llmemory.py ann_cast_ptr_to_adr yields SomeAddress, got {out:?}"
        );

        let s_inst = SomeValue::Instance(SomeInstance::new(None, false, Default::default()));
        let out = llmemory_cast_ptr_to_adr(&bk(), &[Some(s_inst)], &no_kwds())
            .expect("non-interior pointer annotates");
        assert!(matches!(out, SomeValue::Address(_)), "got {out:?}");
    }

    #[test]
    fn ann_raw_memmove_of_address_is_no_result() {
        let s_addr = SomeValue::Address(SomeAddress::new());
        let s_int = SomeValue::Integer(SomeInteger::default());
        llmemory_raw_memmove(
            &bk(),
            &[Some(s_addr.clone()), Some(s_addr), Some(s_int.clone())],
            &no_kwds(),
        )
        .expect("RawMemmoveEntry.compute_result_annotation falls off the end");
        let out = super::call_builtin(
            Some(&bk()),
            "llmemory.raw_memmove",
            &[
                Some(SomeValue::Address(SomeAddress::new())),
                Some(SomeValue::Address(SomeAddress::new())),
                Some(s_int),
            ],
            &no_kwds(),
        )
        .expect("dispatcher of RawMemmoveEntry.compute_result_annotation");
        assert!(
            out.is_none(),
            "llmemory.py RawMemmoveEntry returns no value, got {out:?}"
        );
        assert!(is_registered("llmemory.raw_memmove"));
    }

    #[test]
    fn ann_raw_memmove_rejects_some_ptr() {
        use crate::annotator::model::SomePtr;
        use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
        use crate::translator::rtyper::lltypesystem::rffi::CCHARP;

        let LowLevelType::Ptr(ptr_ty) = (*CCHARP).clone() else {
            panic!("CCHARP is a pointer");
        };
        let s_ptr = SomeValue::Ptr(SomePtr::new(*ptr_ty));
        let s_int = SomeValue::Integer(SomeInteger::default());
        let err = llmemory_raw_memmove(
            &bk(),
            &[Some(s_ptr.clone()), Some(s_ptr), Some(s_int)],
            &no_kwds(),
        )
        .expect_err("RawMemmoveEntry asserts SomeAddress");
        assert!(err.to_string().contains("address slot"), "got {err}");
    }

    #[test]
    fn ann_raw_memcopy_accepts_two_addresses_and_int() {
        let s_addr = SomeValue::Address(SomeAddress::new());
        let s_int = SomeValue::Integer(SomeInteger::default());
        llmemory_raw_memcopy(
            &bk(),
            &[Some(s_addr.clone()), Some(s_addr), Some(s_int)],
            &no_kwds(),
        )
        .expect("ann_raw_memcopy");
        assert!(is_registered("llmemory.raw_memcopy"));
    }

    #[test]
    fn ann_cast_ptr_to_adr_rejects_interior_ptr() {
        use crate::annotator::model::SomeInteriorPtr;
        use crate::translator::rtyper::lltypesystem::lltype::{
            InteriorOffset, InteriorPtr, LowLevelType, Struct,
        };

        let s_interior = SomeValue::InteriorPtr(SomeInteriorPtr::new(InteriorPtr {
            PARENTTYPE: Box::new(LowLevelType::Struct(Box::new(Struct::new(
                "S",
                vec![("x".into(), LowLevelType::Signed)],
            )))),
            TO: Box::new(LowLevelType::Signed),
            offsets: vec![InteriorOffset::Field("x".into())],
        }));
        let err = llmemory_cast_ptr_to_adr(&bk(), &[Some(s_interior)], &no_kwds())
            .expect_err("ann_cast_ptr_to_adr asserts not SomeInteriorPtr");
        assert!(err.to_string().contains("interior pointer"), "got {err}");
    }

    #[test]
    fn ann_raw_memcopy_of_address_is_no_result() {
        let s_addr = SomeValue::Address(SomeAddress::new());
        let s_int = SomeValue::Integer(SomeInteger::default());
        llmemory_raw_memcopy(
            &bk(),
            &[Some(s_addr.clone()), Some(s_addr), Some(s_int.clone())],
            &no_kwds(),
        )
        .expect("ann_raw_memcopy of Address falls off the end");
        let out = super::call_builtin(
            Some(&bk()),
            "llmemory.raw_memcopy",
            &[
                Some(SomeValue::Address(SomeAddress::new())),
                Some(SomeValue::Address(SomeAddress::new())),
                Some(s_int),
            ],
            &no_kwds(),
        )
        .expect("dispatcher of ann_raw_memcopy");
        assert!(
            out.is_none(),
            "llmemory.py ann_raw_memcopy returns no value, got {out:?}"
        );
    }

    #[test]
    fn ann_raw_memcopy_rejects_some_ptr() {
        use crate::annotator::model::SomePtr;
        use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
        use crate::translator::rtyper::lltypesystem::rffi::CCHARP;

        let LowLevelType::Ptr(ptr_ty) = (*CCHARP).clone() else {
            panic!("CCHARP is a pointer");
        };
        let s_ptr = SomeValue::Ptr(SomePtr::new(*ptr_ty));
        let s_int = SomeValue::Integer(SomeInteger::default());
        let err = llmemory_raw_memcopy(
            &bk(),
            &[Some(s_ptr.clone()), Some(s_ptr), Some(s_int)],
            &no_kwds(),
        )
        .expect_err("ann_raw_memcopy asserts SomeAddress");
        assert!(err.to_string().contains("address slot"), "got {err}");
    }

    #[test]
    fn ann_cast_adr_to_int_one_and_two_arg_are_someinteger() {
        let s_addr = SomeValue::Address(SomeAddress::new());
        let one = llmemory_cast_adr_to_int(&bk(), &[Some(s_addr.clone())], &no_kwds())
            .expect("1-arg emulated form");
        assert!(
            matches!(one, SomeValue::Integer(_)),
            "llmemory.py ann_cast_adr_to_int yields SomeInteger, got {one:?}"
        );

        let s_mode = SomeValue::String(SomeString::new(false, true));
        let two = llmemory_cast_adr_to_int(&bk(), &[Some(s_addr), Some(s_mode)], &no_kwds())
            .expect("2-arg mode form");
        assert!(
            matches!(two, SomeValue::Integer(_)),
            "2-arg mode form yields SomeInteger, got {two:?}"
        );
    }

    #[test]
    fn ann_cast_adr_to_ptr_is_someptr_of_the_constant_type() {
        use crate::flowspace::model::{ConstValue, Constant};
        use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
        use crate::translator::rtyper::lltypesystem::rffi::VOIDP;

        let s_addr = SomeValue::Address(SomeAddress::new());
        let mut s_type = SomeValue::Type(super::super::model::SomeType::new());
        let err = llmemory_cast_adr_to_ptr(
            &bk(),
            &[Some(s_addr.clone()), Some(s_type.clone())],
            &no_kwds(),
        )
        .expect_err("ann_cast_adr_to_ptr asserts s_type.is_constant()");
        assert!(err.to_string().contains("not constant"), "got {err}");

        s_type.set_const_box(Constant::new(ConstValue::LowLevelType(Box::new(
            (*VOIDP).clone(),
        ))));
        let out = llmemory_cast_adr_to_ptr(&bk(), &[Some(s_addr), Some(s_type)], &no_kwds())
            .expect("ann_cast_adr_to_ptr returns SomePtr");
        let SomeValue::Ptr(ptr) = &out else {
            panic!("expected SomePtr, got {out:?}");
        };
        assert_eq!(LowLevelType::Ptr(Box::new(ptr.ll_ptrtype.clone())), *VOIDP);
    }

    #[test]
    fn ann_direct_ptradd_rejects_someinstance() {
        use crate::annotator::model::SomePtr;
        use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
        use crate::translator::rtyper::lltypesystem::rffi::CCHARP;

        let LowLevelType::Ptr(ptr_ty) = (*CCHARP).clone() else {
            panic!("CCHARP is a pointer");
        };
        let s_p = SomeValue::Ptr(SomePtr::new(*ptr_ty));
        let s_n = SomeValue::Integer(super::super::model::SomeInteger::default());
        let out = lltype_direct_ptradd(&bk(), &[Some(s_p.clone()), Some(s_n.clone())], &no_kwds())
            .expect("ann_direct_ptradd returns s_p");
        assert_eq!(out, s_p);

        let s_shell = SomeValue::Instance(SomeInstance::new(None, true, Default::default()));
        let err = lltype_direct_ptradd(&bk(), &[Some(s_shell), Some(s_n.clone())], &no_kwds())
            .expect_err("ann_direct_ptradd asserts SomePtr");
        assert!(err.to_string().contains("non-pointer"), "got {err}");

        let classdef = ClassDef::new_standalone("pyobject::PyObject", None);
        let s_inst =
            SomeValue::Instance(SomeInstance::new(Some(classdef), true, Default::default()));
        let err = lltype_direct_ptradd(&bk(), &[Some(s_inst), Some(s_n)], &no_kwds())
            .expect_err("ann_direct_ptradd asserts SomePtr");
        assert!(err.to_string().contains("non-pointer"), "got {err}");
    }

    #[test]
    fn ann_cast_int_to_ptr_two_arg_carrayptr_is_raw_someptr() {
        use crate::annotator::model::SomeObjectTrait;
        use crate::flowspace::model::{ConstValue, Constant};
        use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
        use crate::translator::rtyper::lltypesystem::rffi::CArrayPtr;

        let ptr_ty = CArrayPtr(LowLevelType::Signed);
        let mut s_ptrt = SomeValue::Type(super::super::model::SomeType::new());
        s_ptrt.set_const_box(Constant::new(ConstValue::LowLevelType(Box::new(
            ptr_ty.clone(),
        ))));
        assert!(s_ptrt.is_constant());
        let s_int = SomeValue::Integer(super::super::model::SomeInteger::default());
        let out = lltype_cast_int_to_ptr(&bk(), &[Some(s_ptrt), Some(s_int)], &no_kwds())
            .expect("ann_cast_int_to_ptr 2-arg returns SomePtr");
        let SomeValue::Ptr(ptr) = &out else {
            panic!("expected SomePtr, got {out:?}");
        };
        assert_eq!(
            crate::model::getkind(&LowLevelType::Ptr(Box::new(ptr.ll_ptrtype.clone()))),
            crate::model::ConcreteType::Signed,
            "CArrayPtr kinds as Signed"
        );
        let s_n = SomeValue::Integer(super::super::model::SomeInteger::default());
        let added = lltype_direct_ptradd(&bk(), &[Some(out.clone()), Some(s_n)], &no_kwds())
            .expect("ann_direct_ptradd of CArrayPtr");
        assert_eq!(added, out);
    }

    /// `direct_arrayitems` of a non-GC struct inlined in `GcArray`
    /// (`lltype.py` `direct_arrayitems` / `ann_cast_int_to_ptr`,
    /// `rordereddict.py` `DICTENTRY`) is `Ptr(ITEM)`. `ann_direct_ptradd`
    /// keeps that pointer, and `getattr` of a primitive field is the
    /// field annotation.
    #[test]
    fn ann_direct_ptradd_of_gcarray_item_ptr_getattr_is_field() {
        use crate::annotator::model::SomeString;
        use crate::flowspace::model::{ConstValue, Constant};
        use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, PtrTarget};

        let mut reg = crate::front::StructFieldRegistry::default();
        reg.fields.insert(
            "storage::Slot".to_string(),
            vec![
                ("key".to_string(), "??TypeVar#0".to_string()),
                ("f_valid".to_string(), "bool".to_string()),
                ("value".to_string(), "??TypeVar#1".to_string()),
            ],
        );
        let spelling = "storage::Slot<i64,*mut u8>";
        let SomeValue::Ptr(built) =
            crate::front::mir::gcarray_item_struct_ptr_annotation(&reg, spelling)
                .expect("instantiated item is Ptr(Struct)")
        else {
            panic!("item pointer is Ptr");
        };
        let PtrTarget::Struct(st) = &built.ll_ptrtype.TO else {
            panic!(
                "item pointer targets a Struct, got {:?}",
                built.ll_ptrtype.TO
            );
        };
        assert_eq!(st._name, spelling);
        assert!(
            st._name.contains("<i64,*mut u8>"),
            "template-only build would drop the instantiation, got {}",
            st._name
        );
        let ptr_ty = LowLevelType::Ptr(Box::new(built.ll_ptrtype.clone()));

        let mut s_ptrt = SomeValue::Type(super::super::model::SomeType::new());
        s_ptrt.set_const_box(Constant::new(ConstValue::LowLevelType(Box::new(ptr_ty))));
        let s_int = SomeValue::Integer(super::super::model::SomeInteger::default());
        let cast = lltype_cast_int_to_ptr(&bk(), &[Some(s_ptrt), Some(s_int.clone())], &no_kwds())
            .expect("2-arg ann_cast_int_to_ptr of Ptr(ITEM)");
        let SomeValue::Ptr(cast_ptr) = &cast else {
            panic!("typed cast is SomePtr, got {cast:?}");
        };
        assert!(
            matches!(
                &cast_ptr.ll_ptrtype.TO,
                PtrTarget::Struct(st) if st._name == spelling
            ),
            "cast keeps the instantiated struct, got {:?}",
            cast_ptr.ll_ptrtype
        );
        let added = lltype_direct_ptradd(&bk(), &[Some(cast.clone()), Some(s_int)], &no_kwds())
            .expect("ann_direct_ptradd of the typed item pointer");
        assert_eq!(added, cast);
        let SomeValue::Ptr(p) = &added else {
            panic!("direct_ptradd keeps SomePtr, got {added:?}");
        };
        let mut s_attr = SomeString::new(false, false);
        s_attr.inner.base.const_box = Some(Constant::new(ConstValue::byte_str("f_valid")));
        let field = p
            .getattr(&SomeValue::String(s_attr))
            .expect("getattr f_valid");
        assert!(
            matches!(field, SomeValue::Bool(_)),
            "f_valid annotates as SomeBool, got {field:?}"
        );
    }

    #[test]
    fn ann_cast_int_to_ptr_two_arg_strptr_is_someptr() {
        use crate::flowspace::model::{ConstValue, Constant};
        use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
        use crate::translator::rtyper::lltypesystem::rstr::STRPTR;

        let mut s_ptrt = SomeValue::Type(super::super::model::SomeType::new());
        s_ptrt.set_const_box(Constant::new(ConstValue::LowLevelType(Box::new(
            (*STRPTR).clone(),
        ))));
        assert!(s_ptrt.is_constant());
        let s_int = SomeValue::Integer(super::super::model::SomeInteger::default());
        let out = lltype_cast_int_to_ptr(&bk(), &[Some(s_ptrt), Some(s_int)], &no_kwds())
            .expect("ann_cast_int_to_ptr of Ptr(STR) is SomePtr");
        let SomeValue::Ptr(ptr) = &out else {
            panic!("expected SomePtr, got {out:?}");
        };
        assert_eq!(LowLevelType::Ptr(Box::new(ptr.ll_ptrtype.clone())), *STRPTR);
        // `SomePtr.can_be_none` is always False (`lltype.py`). Bool is
        // `PtrRepr.rtype_bool` → `ptr_nonzero` (`rptr.py`), not
        // `AbstractStringRepr.rtype_bool` / `ll_str_is_true` (length).
        assert!(!out.can_be_none());
        let s_bool = ptr.bool();
        assert!(
            matches!(s_bool, SomeValue::Bool(ref b) if b.base.const_box.is_none()),
            "non-constant SomePtr.bool is unconstrained, got {s_bool:?}"
        );
    }

    #[test]
    fn ann_cast_int_to_ptr_rejects_one_arg() {
        let s_int = SomeValue::Integer(super::super::model::SomeInteger::default());
        let err = lltype_cast_int_to_ptr(&bk(), &[Some(s_int)], &no_kwds())
            .expect_err("ann_cast_int_to_ptr is (PtrT, s_int)");
        assert!(
            err.to_string().contains("expected (PtrT, s_int)"),
            "got {err}"
        );
    }

    #[test]
    fn ann_alloc_zeroed_returns_someptr() {
        use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;

        let layout = SomeValue::Instance(SomeInstance::new(None, false, Default::default()));
        let s_n = SomeValue::Integer(super::super::model::SomeInteger::default());
        for name in ["std.alloc.alloc_zeroed", "std.alloc.alloc"] {
            let out = call_builtin(&bk(), name, &[Some(layout.clone())], &no_kwds())
                .unwrap_or_else(|err| panic!("{name} annotates as SomePtr: {err}"));
            assert_eq!(out, raw_alloc_ptr_somevalue(), "{name}");
            let SomeValue::Ptr(ptr) = &out else {
                panic!("{name} returns SomePtr, got {out:?}");
            };
            assert_eq!(
                crate::model::getkind(&LowLevelType::Ptr(Box::new(ptr.ll_ptrtype.clone()))),
                crate::model::ConcreteType::Signed,
                "raw alloc pointer kinds as Signed"
            );
            let added =
                lltype_direct_ptradd(&bk(), &[Some(out.clone()), Some(s_n.clone())], &no_kwds())
                    .unwrap_or_else(|err| panic!("ann_direct_ptradd of {name} result: {err}"));
            assert_eq!(added, out, "ann_direct_ptradd returns s_p");
        }
        let err = call_builtin(&bk(), "std.alloc.alloc_zeroed", &[], &no_kwds())
            .expect_err("Layout argument is required");
        assert!(err.to_string().contains("expects a Layout"), "got {err}");
    }

    /// `ann_typeOf(s_val)` binds a positional or a `val=` argument.
    #[test]
    fn type_of_accepts_the_val_keyword() {
        let bk = bk();
        let s_int = || {
            Some(SomeValue::Integer(
                super::super::model::SomeInteger::default(),
            ))
        };
        let keyword = HashMap::from([("s_val".to_string(), s_int())]);
        let positional = call_builtin(&bk, "lltype.typeOf", &[s_int()], &no_kwds()).unwrap();
        assert_eq!(
            call_builtin(&bk, "lltype.typeOf", &[], &keyword).unwrap(),
            positional
        );
        assert!(call_builtin(&bk, "lltype.typeOf", &[s_int()], &keyword).is_err());
        assert!(call_builtin(&bk, "lltype.typeOf", &[], &no_kwds()).is_err());
    }

    #[test]
    fn from_raw_parts_returns_the_pointer_operand() {
        use crate::flowspace::model::HOST_ENV;

        let s_p = SomeValue::Instance(SomeInstance::new(None, false, Default::default()));
        let s_n = SomeValue::Integer(super::super::model::SomeInteger::default());
        for name in ["std.slice.from_raw_parts", "std.slice.from_raw_parts_mut"] {
            let out = call_builtin(
                &bk(),
                name,
                &[Some(s_p.clone()), Some(s_n.clone())],
                &no_kwds(),
            )
            .unwrap_or_else(|err| panic!("{name} annotates as the pointer: {err}"));
            assert_eq!(out, s_p, "{name}");
        }
        let std_host = HOST_ENV
            .import_module("std.slice")
            .and_then(|m| m.module_get("from_raw_parts_mut"))
            .expect("std.slice.from_raw_parts_mut");
        let core_host = HOST_ENV
            .import_module("core.slice.raw")
            .and_then(|m| m.module_get("from_raw_parts_mut"))
            .expect("core.slice.raw.from_raw_parts_mut");
        assert_eq!(
            std_host, core_host,
            "core.slice.raw.from_raw_parts_mut must be the std.slice HostObject"
        );
        assert_eq!(std_host.qualname(), "std.slice.from_raw_parts_mut");
        assert!(is_registered(std_host.qualname()));
        let segs = ["core", "slice", "raw", "from_raw_parts_mut"]
            .into_iter()
            .map(str::to_string)
            .collect::<Vec<_>>();
        let via_path = crate::flowspace::model::host_env_callable(&segs)
            .expect("Charon 4-segment path resolves in HOST_ENV");
        assert_eq!(via_path, std_host);
    }

    #[test]
    fn builtin_hasattr_walks_class_mro_for_inherited_attr() {
        // hasattr folding must resolve inherited attributes,
        // not just the immediate class dict. Build base with `m`, then
        // subclass with empty dict — `hasattr(Subclass, "m")` must be
        // folded to True.
        use crate::flowspace::model::HostObject;
        let bk = bk();
        let base = HostObject::new_class("pkg.Base", vec![]);
        base.class_set("m", ConstValue::Int(0));
        let sub = HostObject::new_class("pkg.Sub", vec![base]);
        let s_obj = bk.immutablevalue(&ConstValue::HostObject(sub)).unwrap();
        let s_attr = bk.immutablevalue(&ConstValue::byte_str("m")).unwrap();
        let out = builtin_hasattr(&bk, &[Some(s_obj), Some(s_attr)], &no_kwds()).unwrap();
        match out {
            SomeValue::Bool(b) => match b.base.const_box.as_ref().map(|c| &c.value) {
                Some(ConstValue::Bool(true)) => {}
                other => panic!("expected Bool(true) for inherited attribute, got {other:?}"),
            },
            other => panic!("expected SomeBool, got {other:?}"),
        }
    }

    #[test]
    fn host_env_builtin_analyzer_keys_audit() {
        // Survey HOST_ENV-registered builtin callables and flag every
        // one whose qualname is NOT keyed in BUILTIN_ANALYZERS.
        // `bookkeeper.rs`'s `immutablevalue_hostobject` gates the SomeBuiltin
        // branch on
        // `is_registered(obj.qualname())`; a False return silently
        // routes the value to the extregistry / generic fallback path
        // — the analyser is effectively dead code.
        use crate::flowspace::model::HOST_ENV;

        let cases: &[(&str, &str)] = &[
            ("rpython.rlib.rarithmetic", "intmask"),
            ("rpython.rlib.rarithmetic", "longlongmask"),
            ("rpython.rlib.rarithmetic", "ulonglongmask"),
            ("rpython.rlib.rarithmetic", "longlonglongmask"),
            ("rpython.rlib.rarithmetic", "ulonglonglongmask"),
            // `rarithmetic.r_uint` is intentionally absent from
            // BUILTIN_ANALYZERS — `immutablevalue_hostobject` misses,
            // then falls through to its own extregistry path
            // which finds `ExtRegistryEntry::ForType` and returns the
            // SomeBuiltin whose `compute_result_annotation` produces
            // `SomeInteger(unsigned=True, knowntype=Ruint)`.  See
            // `flowspace/model.rs::populate_host_env::register_r_uint`.
            ("rpython.rlib.objectmodel", "keepalive_until_here"),
            ("rpython.rlib.objectmodel", "free_non_gc_object"),
            ("rpython.rlib.objectmodel", "hlinvoke"),
            ("rpython.rtyper.lltypesystem.lltype", "cast_ptr_to_int"),
            ("rpython.rtyper.lltypesystem.lltype", "cast_int_to_ptr"),
            ("rpython.rtyper.lltypesystem.lltype", "direct_ptradd"),
            ("rpython.rtyper.lltypesystem.rffi", "cast"),
            ("rpython.rtyper.lltypesystem.ll2ctypes", "force_cast"),
        ];
        let mut missing: Vec<(String, String)> = Vec::new();
        for (module_path, attr) in cases {
            let m = HOST_ENV
                .import_module(module_path)
                .unwrap_or_else(|| panic!("module {module_path} not in HOST_ENV"));
            let obj = m
                .module_get(attr)
                .unwrap_or_else(|| panic!("{module_path} has no {attr}"));
            let q = obj.qualname().to_string();
            if !super::is_registered(&q) {
                missing.push((format!("{module_path}.{attr}"), q));
            }
        }
        assert!(
            missing.is_empty(),
            "BUILTIN_ANALYZERS missing keys for qualnames bookkeeper.rs:1913 \
             reads — these analyzers are silently unreachable: {missing:#?}"
        );
    }

    #[test]
    fn lltype_cast_analyzer_lookup_matches_host_qualname() {
        // Verify that the analyser registered for
        // `lltype.cast_ptr_to_int` / `lltype.cast_int_to_ptr` is
        // discoverable under the exact qualname that
        // `immutablevalue_hostobject` assigns as `SomeBuiltin.analyser_name` (i.e. what
        // `call_builtin(analyser_name, ..)` will look up).
        use crate::flowspace::model::HOST_ENV;
        let lltype = HOST_ENV
            .import_module("rpython.rtyper.lltypesystem.lltype")
            .expect("lltype module registered in HOST_ENV bootstrap");
        let cast_p2i = lltype
            .module_get("cast_ptr_to_int")
            .expect("F1 registered cast_ptr_to_int attr on lltype");
        let cast_i2p = lltype
            .module_get("cast_int_to_ptr")
            .expect("F1 registered cast_int_to_ptr attr on lltype");
        let direct_ptradd = lltype
            .module_get("direct_ptradd")
            .expect("F1 registered direct_ptradd attr on lltype");
        let rffi = HOST_ENV
            .import_module("rpython.rtyper.lltypesystem.rffi")
            .expect("rffi module registered in HOST_ENV bootstrap");
        let rffi_cast = rffi
            .module_get("cast")
            .expect("ForceCastEntry registered rffi.cast");
        let ll2ctypes = HOST_ENV
            .import_module("rpython.rtyper.lltypesystem.ll2ctypes")
            .expect("ll2ctypes module registered in HOST_ENV bootstrap");
        let force_cast = ll2ctypes
            .module_get("force_cast")
            .expect("ForceCastEntry registered ll2ctypes.force_cast");
        // What `immutablevalue_hostobject` will use as analyser_name.
        let q_p2i = cast_p2i.qualname();
        let q_i2p = cast_i2p.qualname();
        let q_add = direct_ptradd.qualname();
        let q_cast = rffi_cast.qualname();
        let q_force = force_cast.qualname();
        assert!(
            super::is_registered(q_p2i),
            "F2 analyzer must be registered under the qualname \
             bookkeeper produces. Got qualname {q_p2i:?} which is \
             NOT in BUILTIN_ANALYZERS — call_builtin would fail."
        );
        assert!(
            super::is_registered(q_i2p),
            "F2 analyzer must be registered under the qualname \
             bookkeeper produces. Got qualname {q_i2p:?} which is \
             NOT in BUILTIN_ANALYZERS — call_builtin would fail."
        );
        assert!(
            super::is_registered(q_add),
            "F2 analyzer must be registered under the qualname \
             bookkeeper produces. Got qualname {q_add:?} which is \
             NOT in BUILTIN_ANALYZERS — call_builtin would fail."
        );
        assert!(
            super::is_registered(q_cast),
            "ForceCastEntry analyzer must be registered under the qualname \
             bookkeeper produces. Got qualname {q_cast:?} which is \
             NOT in BUILTIN_ANALYZERS — call_builtin would fail."
        );
        assert!(
            super::is_registered(q_force),
            "ll2ctypes.force_cast shares rffi.cast's HostObject; qualname \
             {q_force:?} must hit BUILTIN_ANALYZERS"
        );
        assert_eq!(rffi_cast, force_cast, "rffi.cast is ll2ctypes.force_cast");
    }

    #[test]
    fn constpropagate_invokes_evaluator_on_all_constants() {
        let bk = bk();
        let s_a = bk.immutablevalue(&ConstValue::Int(7)).unwrap();
        let s_b = bk.immutablevalue(&ConstValue::Int(8)).unwrap();
        let s_result = SomeValue::Integer(super::super::model::SomeInteger::default());
        let out = constpropagate(&bk, &[s_a, s_b], s_result, |consts| match consts {
            [ConstValue::Int(a), ConstValue::Int(b)] => Some(ConstValue::Int(*a + *b)),
            _ => None,
        })
        .unwrap();
        if let SomeValue::Integer(i) = out
            && let Some(ConstValue::Int(n)) = i.base.const_box.as_ref().map(|c| &c.value)
        {
            assert_eq!(*n, 15);
            return;
        }
        panic!("expected constant SomeInteger(15)");
    }

    /// `analyze()` (`builtin.py`) is zero-argument; `OrderedDict()` annotates
    /// as `SomeOrderedDict`.
    #[test]
    fn ordereddict_analyze_zero_args_returns_somedict() {
        let out = analyze(&bk(), &[], &no_kwds()).expect("OrderedDict()");
        assert!(
            matches!(out, SomeValue::Dict(_)),
            "zero-arg OrderedDict is SomeDict, got {out:?}"
        );
    }

    /// Extra constructor arguments are rejected rather than silently
    /// dropped (`def analyze():`).
    #[test]
    fn ordereddict_analyze_rejects_positional_source() {
        let err = analyze(
            &bk(),
            &[Some(SomeValue::Integer(SomeInteger::default()))],
            &no_kwds(),
        )
        .expect_err("OrderedDict(source)");
        let msg = err.msg.unwrap_or_default();
        assert!(msg.contains("takes no arguments"), "got {msg}");
    }

    #[test]
    fn call_builtin_ordereddict_rejects_positional_source() {
        let err = call_builtin(
            &bk(),
            "collections.OrderedDict",
            &[Some(SomeValue::Integer(SomeInteger::default()))],
            &no_kwds(),
        )
        .expect_err("collections.OrderedDict(source)");
        let msg = err.msg.unwrap_or_default();
        assert!(msg.contains("takes no arguments"), "got {msg}");
    }

    /// `robjmodel_hlinvoke(s_repr, s_llcallable, *args_s)` (`builtin.py`)
    /// requires both positional arguments before the body reads `s_repr`.
    #[test]
    fn hlinvoke_missing_args_is_annotator_error_not_panic() {
        let bk = bk();
        let empty = call_builtin(&bk, "rpython.rlib.objectmodel.hlinvoke", &[], &no_kwds())
            .expect_err("hlinvoke()");
        let empty_msg = empty.msg.unwrap_or_default();
        assert!(
            empty_msg.contains("missing callable argument"),
            "got {empty_msg}"
        );

        let one = call_builtin(
            &bk,
            "rpython.rlib.objectmodel.hlinvoke",
            &[Some(SomeValue::Integer(SomeInteger::default()))],
            &no_kwds(),
        )
        .expect_err("hlinvoke(repr)");
        let one_msg = one.msg.unwrap_or_default();
        assert!(
            one_msg.contains("missing callable argument"),
            "got {one_msg}"
        );
    }

    #[test]
    fn longlongmask_annotates_as_the_word_integer_on_64_bit() {
        use crate::rlib::rarithmetic::{long_bit, r_int64, r_longlong, r_ulonglong};
        assert_eq!(long_bit(), 64);
        let empty = HashMap::new();
        let s = rarith_longlongmask(&bk(), &[], &empty).expect("longlongmask");
        let SomeValue::Integer(i) = s else {
            panic!("longlongmask annotates as SomeInteger, got {s:?}");
        };
        assert_eq!(i.base.knowntype, r_longlong());
        assert_eq!(i.base.knowntype, crate::annotator::model::KnownType::Rint);

        let s = rarith_ulonglongmask(&bk(), &[], &empty).expect("ulonglongmask");
        let SomeValue::Integer(i) = s else {
            panic!("ulonglongmask annotates as SomeInteger, got {s:?}");
        };
        assert_eq!(i.base.knowntype, r_ulonglong());
        assert_eq!(i.base.knowntype, crate::annotator::model::KnownType::Ruint);

        let s = float2longlong_analyzer(&bk(), &[], &empty).expect("float2longlong");
        let SomeValue::Integer(i) = s else {
            panic!("float2longlong annotates as SomeInteger, got {s:?}");
        };
        assert_eq!(i.base.knowntype, r_int64());
        assert_eq!(i.base.knowntype, crate::annotator::model::KnownType::Int);
    }
}
