//! RPython `rpython/rtyper/rbuiltin.py` — reprs for `SomeBuiltin`
//! / `SomeBuiltinMethod` annotations.
//!
//! Upstream dispatches every `SomeBuiltin(const)` to
//! [`BuiltinFunctionRepr`] (rbuiltin.py) and every
//! `SomeBuiltinMethod` to `BuiltinMethodRepr` (rbuiltin.py).
//! Both repr types carry no runtime value (the function / bound
//! receiver is known statically) — the calling hop dispatches into a
//! module-level `BUILTIN_TYPER` registry.
//!
//! ## Status of this port
//!
//! Only the narrow surface needed to lift `SomeBuiltin.rtyper_makerepr`
//! out of the `MissingRTypeOperation` fallback in
//! [`crate::translator::rtyper::rmodel::rtyper_makerepr`] is ported
//! today:
//!
//! * [`BuiltinFunctionRepr`] — stateless Void-typed repr that carries
//!   the builtin identifier (pyre: [`HostObject`]).
//! * [`somebuiltin_rtyper_makerepr`] — upstream `SomeBuiltin.
//!   rtyper_makerepr(self, rtyper)` dispatcher, factored into a free
//!   function so [`rmodel`] can route into it without an import cycle.
//!
//! ## Deferred
//!
//! * Concrete `rtype_method_<name>` overrides on each `Repr` subclass
//!   (e.g. `ListRepr.rtype_method_append`, `StringRepr.rtype_method_join`)
//!   — route through `Repr::rtype_method` once the `r<type>.py` ports
//!   land.
//! * `extregistry.specialize_call` (rbuiltin.py) — the
//!   [`crate::translator::rtyper::extregistry::ExtRegistryEntry`] type
//!   has `is_registered` / `lookup` wired for the `_ptr` entry only
//!   (via `_ptrEntry` at lltype.py, which does not override
//!   `specialize_call`, matching upstream `AttributeError` when this
//!   path is hit). The dispatch to `entry.specialize_call` for entry
//!   types whose upstream subclasses do override it (e.g. `llhelper`,
//!   `llmemory.*` family, `objectmodel.*` hints) is not ported yet;
//!   those entry types must first be added as new `ExtRegistryEntry`
//!   enum variants before `findbltintyper` can route them.

use indexmap::IndexMap;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::{Arc, OnceLock};

use crate::translator::rtyper::rrange::{
    rtype_builtin_enumerate, rtype_builtin_range, rtype_builtin_xrange,
};

use crate::annotator::model::{SomeBuiltin, SomeBuiltinMethod, SomeObjectTrait, SomeValue};
use crate::flowspace::model::{ConstValue, Constant, HOST_ENV, Hlvalue, HostObject};
use crate::translator::rtyper::error::TyperError;
use crate::translator::rtyper::extregistry::{self, ExtRegistryEntry};
use crate::translator::rtyper::lltypesystem::lloperation::ll_operations;
use crate::translator::rtyper::lltypesystem::lltype::{
    LowLevelType, signed_long_long, unsigned_long_long,
};
use crate::translator::rtyper::pairtype::ReprClassId;
use crate::translator::rtyper::rmodel::{RTypeResult, Repr, ReprState};
use crate::translator::rtyper::rtyper::{ConvertedTo, HighLevelOp, RPythonTyper};

/// RPython `BUILTIN_TYPER = {}` (rbuiltin.py).
///
/// Module-level registry mapping builtin callables to their
/// `rtype_builtin_*` specializer. Upstream populates this dict via
/// the `@typer_for(func)` decorator at module import time
/// (rbuiltin.py); the Rust port populates it via
/// [`typer_for`] calls from module initializers (to be wired when
/// the first concrete `@typer_for` port lands).
///
/// Keyed by [`HostObject`] because upstream uses the Python builtin
/// function object itself as the dict key (Python dict uses `id()`
/// for unhashable callables — Rust mirrors via
/// [`Arc::ptr_eq`]-based identity on [`HostObject`]).
static BUILTIN_TYPER: OnceLock<Mutex<HashMap<HostObject, BuiltinTyperFn>>> = OnceLock::new();

#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn builtin_typer_map() -> &'static Mutex<HashMap<HostObject, BuiltinTyperFn>> {
    BUILTIN_TYPER.get_or_init(|| {
        let mut map = HashMap::new();
        install_default_typers(&mut map);
        Mutex::new(map)
    })
}

/// Register the `@typer_for(...)` entries from upstream rbuiltin.py
/// that the Rust port has ported so far. Called once via the
/// [`BUILTIN_TYPER`] `OnceLock` initializer.
///
/// Each `(builtin_name, typer_fn)` pair mirrors one
/// `@typer_for(<python builtin>)` decorator in upstream. The Python
/// builtin is resolved via [`HOST_ENV::lookup_builtin`]; missing
/// entries are silently skipped so bootstrap stays robust when the
/// host environment is partially populated.
///
/// Module-qualified `@typer_for(<module>.<attr>)` entries (rarithmetic,
/// objectmodel, lltype) reach the registry via the separate
/// `module_entries` loop further down — `HOST_ENV.import_module
/// (...).module_get(<attr>)`.
///
/// Outstanding backlog from upstream rbuiltin.py — each batch needs its
/// own dependent infra (HOST_ENV entry, helper-graph registration hook,
/// inputarg coercion primitive, or `Repr` trait extension) before the
/// per-typer body can land:
///
///   * rbuiltin.py — `min` / `max` landed (`ll_min` / `ll_max`
///     helper graphs keyed per argument lltype).
///   * rbuiltin.py — `reversed` registered (`rtype_builtin_reversed`
///     via `Repr::newiter`).
///   * rbuiltin.py — `object.__init__` is trivial and landed.
///     `EnvironmentError.__init__` stores `errno` / `strerror` /
///     `filename` through `InstanceRepr::setfield`.
///     `WindowsError.__init__` stores `winerror` the same way.
///   * rbuiltin.py — `objectmodel.hlinvoke` landed (`rtype_hlinvoke`
///     plus `robjmodel_hlinvoke`).
///   * rbuiltin.py — `range` / `xrange` / `enumerate`
///     (delegate to ported `rrange.py`)
///   * rbuiltin.py — `lltype.malloc` / `free` family fully
///     landed (parse_kwds-driven flag plumbing for `flavor` / `zero` /
///     `track_allocation` / `add_memory_pressure` / `nonmovable`,
///     `malloc_varsize` opname switch on `nb_args == 2`).
///     `cast_pointer` / `cast_opaque_ptr` /
///     `length_of_simple_gcarray_from_opaque` / `direct_fieldptr` /
///     `direct_arrayitems` / `direct_ptradd` / `render_immortal` are
///     landed.  Outstanding: `cast_primitive` (rbuiltin.py, needs
///     `gen_cast` helper + the cast-table at `rbuiltin.py+`).
///   * rbuiltin.py — `llmemory.*` family (need `Address` /
///     `_fakeaddress` ports).  `cast_ptr_to_int` /
///     `cast_int_to_ptr` (rbuiltin.py) are ported —
///     frontend `expr as T` for `Ref↔Int` emits `Call { target:
///     FunctionPath { segments: ["rpython", "rtyper", "lltypesystem",
///     "lltype", "cast_*"], fun_decl_id: None }, args }`, routed through the
///     `flowspace_adapter` module-qualified HOST_ENV resolver to
///     `BuiltinFunctionRepr.rtype_simple_call → BUILTIN_TYPER →
///     rtype_cast_ptr_to_int / rtype_cast_int_to_ptr`.  The adapter
///     emits the 2-arg `simple_call(lltype.cast_int_to_ptr,
///     Constant(PTRTYPE), v_int)` shape; `rtype_cast_int_to_ptr`
///     takes `inputargs(Void, Signed)` and genops only `v_input`
///     (`rbuiltin.py`).
///     TODO: `InstanceRepr→PtrRepr` swap in
///     `rtype_cast_ptr_to_int` body awaits typed `&Foo` lift to
///     `SomePtr`.
///   * rbuiltin.py — `objectmodel.free_non_gc_object` landed
///     via `Repr::gc_flavor_str()` (default `None`, `InstanceRepr`
///     overrides) — the `std::any::Any` downcast that the original
///     port used is retired.  `keepalive_until_here` landed
///     (registry-shape).
///   * rbuiltin.py — `llmemory.cast_*_adr` family: two of
///     four landed (`cast_ptr_to_adr` / `cast_int_to_adr`).
///     `cast_adr_to_ptr` / `cast_adr_to_int` both blocked on
///     `raddress.AddressRepr` port — upstream asserts
///     `isinstance(hop.args_r[0], raddress.AddressRepr)` in both
///     bodies (rbuiltin.py, 667).  Free function `offsetof`
///     (rbuiltin.py) blocked on `Symbolic` offset value support
///     in `ConstValue` (upstream returns the `AddressOffset` instance
///     as a Signed constant; pyre's `ConstValue` enum has no
///     symbolic variant).
///   * rbuiltin.py — `objectmodel.instantiate` (PBC handling +
///     `rclass.rtype_new_instance`)
///   * rbuiltin.py — `OrderedDict` / `objectmodel.r_dict` /
///     `objectmodel.r_ordereddict` registered (`rtype_dict_constructor`
///     via `OrderedDictRepr::ll_newdict`; `custom_eq_hash` stores
///     `fnkeyeq` / `fnkeyhash`).
///   * rbuiltin.py — weakref family low-level path
///     (`weakref_create/deref`, `cast_ptr_to_weakrefptr`,
///     `cast_weakrefptr_to_ptr` — ported; high-level `BaseWeakRefRepr`
///     path + `weakref.ref` alias deferred)
///
/// Each batch is a natural stand-alone commit once its dependent
/// infra (HOST_ENV entry, helper-graph registration hook, `Repr`
/// trait method, or inputarg coercion primitive) lands.
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn install_default_typers(map: &mut HashMap<HostObject, BuiltinTyperFn>) {
    let entries: &[(&str, BuiltinTyperFn)] = &[
        // rbuiltin.py:172-176
        ("bool", rtype_builtin_bool),
        // rbuiltin.py:178-184
        ("int", rtype_builtin_int),
        // rbuiltin.py:186-189
        ("float", rtype_builtin_float),
        // rbuiltin.py:191-194
        ("chr", rtype_builtin_chr),
        // rbuiltin.py:196-199
        ("unichr", rtype_builtin_unichr),
        // rbuiltin.py:201-203
        ("unicode", rtype_builtin_unicode),
        // rbuiltin.py:205-207
        ("bytearray", rtype_builtin_bytearray),
        // rbuiltin.py:209-211
        ("list", rtype_builtin_list),
        // rrange.py:96-126 — `@typer_for(range)` / `@typer_for(xrange)`.
        ("range", rtype_builtin_range),
        ("xrange", rtype_builtin_xrange),
        // rbuiltin.py — `typer_for(enumerate)(rrange.rtype_builtin_enumerate)`.
        ("enumerate", rtype_builtin_enumerate),
        // rbuiltin.py:234-238
        ("min", rtype_builtin_min),
        // rbuiltin.py:246-250
        ("max", rtype_builtin_max),
        // rbuiltin.py `typer_for(reversed)`
        ("reversed", rtype_builtin_reversed),
        // Translator shim: `__majit_utf8iter` → HOST_ENV `utf8iter`.
        ("utf8iter", rtype_builtin_utf8iter),
        // Translator shim: `__majit_unichr_as_utf8` → HOST_ENV `unichr_as_utf8`.
        ("unichr_as_utf8", rtype_builtin_unichr_as_utf8),
        // Translator shim: `__majit_get_raw_address_of_string` → HOST_ENV
        // `get_raw_address_of_string` (`rffi.get_raw_address_of_string`).
        (
            "get_raw_address_of_string",
            rtype_builtin_get_raw_address_of_string,
        ),
        // Translator shim: `__majit_charp2str` → HOST_ENV `charp2str`
        // (`rffi.charp2str`).
        ("charp2str", rtype_builtin_charp2str),
        // Translator shim: `__majit_charpsize2str` → HOST_ENV `charpsize2str`
        // (`rffi.charpsize2str`).
        ("charpsize2str", rtype_builtin_charpsize2str),
        // Translator shim: `__majit_nonmoving_raw_ptr_for_resizable_list`
        // → `rgc.nonmoving_raw_ptr_for_resizable_list`.
        (
            "nonmoving_raw_ptr_for_resizable_list",
            rtype_builtin_nonmoving_raw_ptr_for_resizable_list,
        ),
        // rbuiltin.py:709-715
        ("hasattr", rtype_builtin_hasattr),
        // rbuiltin.py:264-267
        ("object.__init__", rtype_object__init__),
        // rbuiltin.py — `EnvironmentError.__init__` field stores.
        ("EnvironmentError.__init__", rtype_EnvironmentError__init__),
        // rbuiltin.py:286-297 — registered only when the host exposes
        // WindowsError.__init__; HOST_ENV lookup preserves that conditional.
        ("WindowsError.__init__", rtype_WindowsError__init__),
        // Pyre-internal front-end pointer-downcast narrow (#298).  Keyed
        // by the `__cast_instance_intrinsic` HOST_ENV singleton (same Arc the
        // adapter resolves the call's callable to), lowers to a
        // `cast_pointer` into the narrowed `InstanceRepr`.
        (
            crate::runtime_names::shims::CAST_INSTANCE,
            rtype_cast_instance_intrinsic,
        ),
        // The erasing twin (`p as *mut u8`).  Its annotator dropped the
        // pointee class, so `hop.r_result` is the classdef-less
        // `InstanceRepr` and the same `cast_pointer` body applies — this
        // time as the upcast direction of `pairtype(InstanceRepr,
        // InstanceRepr).convert_from_to`.
        (
            crate::runtime_names::shims::CAST_ADDRESS,
            rtype_cast_instance_intrinsic,
        ),
    ];
    for (name, typer) in entries {
        if let Some(host) = HOST_ENV.lookup_builtin(name) {
            map.insert(host, *typer);
        }
    }

    // Module-qualified `@typer_for(<module>.<attr>)` entries — RPython
    // resolves these via `from rpython.rlib import rarithmetic` plus
    // `rarithmetic.intmask` attribute lookup at decorator time.  The
    // Rust port mirrors the path by looking up the host module via
    // `HOST_ENV.import_module(...).module_get(<attr>)`.
    let module_entries: &[(&str, &str, BuiltinTyperFn)] = &[
        // rbuiltin.py:220-225
        ("rpython.rlib.rarithmetic", "intmask", rtype_intmask),
        (
            "rpython.rlib.rarithmetic",
            crate::runtime_names::shims::CAST_SIGNED_TO_UNSIGNED,
            rtype_cast_signed_to_unsigned,
        ),
        // rbuiltin.py:227-231
        (
            "rpython.rlib.rarithmetic",
            "longlongmask",
            rtype_longlongmask,
        ),
        (
            "rpython.rlib.rarithmetic",
            "ulonglongmask",
            rtype_ulonglongmask,
        ),
        (
            "rpython.rlib.rarithmetic",
            "longlonglongmask",
            rtype_longlonglongmask,
        ),
        (
            "rpython.rlib.rarithmetic",
            "ulonglonglongmask",
            rtype_ulonglonglongmask,
        ),
        // `rarithmetic.r_uint` dispatches via
        // `ExtRegistryEntry::ForType::specialize_call`
        // (rarithmetic.py), routed through
        // `BuiltinFunctionRepr::findbltintyper`
        // when the qualname-keyed BUILTIN_TYPER misses.  No
        // module_entries row is needed here.
        // rbuiltin.py
        (
            "rpython.rlib.objectmodel",
            "keepalive_until_here",
            rtype_keepalive_until_here,
        ),
        // rbuiltin.py:632-640
        (
            "rpython.rlib.objectmodel",
            "free_non_gc_object",
            rtype_free_non_gc_object,
        ),
        // rbuiltin.py
        ("rpython.rlib.objectmodel", "instantiate", rtype_instantiate),
        // rbuiltin.py `typer_for(objectmodel.hlinvoke)`
        ("rpython.rlib.objectmodel", "hlinvoke", rtype_hlinvoke),
        // rbuiltin.py `typer_for(objectmodel.r_dict)` /
        // `typer_for(objectmodel.r_ordereddict)`
        ("rpython.rlib.objectmodel", "r_dict", rtype_dict_constructor),
        (
            "rpython.rlib.objectmodel",
            "r_ordereddict",
            rtype_dict_constructor,
        ),
        // rbuiltin.py `typer_for(OrderedDict)` (`from collections import OrderedDict`)
        ("collections", "OrderedDict", rtype_dict_constructor),
        // rbuiltin.py — `rtype_const_result` is registered for
        // four upstream callables.  `front::mir` synthesises the
        // production dispatch path; these entries keep the registry
        // structurally aligned with upstream until M2.5g lands.
        (
            "rpython.rtyper.lltypesystem.lltype",
            "typeOf",
            rtype_const_result,
        ),
        (
            "rpython.rtyper.lltypesystem.lltype",
            "nullptr",
            rtype_const_result,
        ),
        (
            "rpython.rtyper.lltypesystem.lltype",
            "getRuntimeTypeInfo",
            rtype_const_result,
        ),
        (
            "rpython.rtyper.lltypesystem.lltype",
            "Ptr",
            rtype_const_result,
        ),
        // rbuiltin.py:559-563
        (
            "rpython.rtyper.lltypesystem.lltype",
            "identityhash",
            rtype_identity_hash,
        ),
        // rbuiltin.py:565-572
        (
            "rpython.rtyper.lltypesystem.lltype",
            "runtime_type_info",
            rtype_runtime_type_info,
        ),
        // rbuiltin.py:463-469
        (
            "rpython.rtyper.lltypesystem.lltype",
            "direct_ptradd",
            rtype_direct_ptradd,
        ),
        // rbuiltin.py:446-453
        (
            "rpython.rtyper.lltypesystem.lltype",
            "direct_fieldptr",
            rtype_direct_fieldptr,
        ),
        // rbuiltin.py:455-461
        (
            "rpython.rtyper.lltypesystem.lltype",
            "direct_arrayitems",
            rtype_direct_arrayitems,
        ),
        // rbuiltin.py:429-436
        (
            "rpython.rtyper.lltypesystem.lltype",
            "cast_opaque_ptr",
            rtype_cast_opaque_ptr,
        ),
        // rbuiltin.py:438-444
        (
            "rpython.rtyper.lltypesystem.lltype",
            "length_of_simple_gcarray_from_opaque",
            rtype_length_of_simple_gcarray_from_opaque,
        ),
        // rbuiltin.py:420-427
        (
            "rpython.rtyper.lltypesystem.lltype",
            "cast_pointer",
            rtype_cast_pointer,
        ),
        // `CastObjectToPtrEntry.specialize_call` (`annlowlevel.py`)
        // for the one-arg `cast_instance_to_base_ptr` form.
        (
            "rpython.rtyper.annlowlevel",
            "cast_instance_to_base_ptr",
            rtype_cast_instance_to_base_ptr,
        ),
        // rbuiltin.py:471-477
        (
            "rpython.rtyper.lltypesystem.lltype",
            "cast_primitive",
            rtype_cast_primitive,
        ),
        // rbuiltin.py:543-548
        (
            "rpython.rtyper.lltypesystem.lltype",
            "cast_ptr_to_int",
            rtype_cast_ptr_to_int,
        ),
        // rbuiltin.py:551-557
        (
            "rpython.rtyper.lltypesystem.lltype",
            "cast_int_to_ptr",
            rtype_cast_int_to_ptr,
        ),
        // `ForceCastEntry.specialize_call` (`ll2ctypes.py`); `rffi.cast`
        // is `ll2ctypes.force_cast` (`rffi.py`).
        ("rpython.rtyper.lltypesystem.rffi", "cast", rtype_force_cast),
        (
            "rpython.rtyper.lltypesystem.ll2ctypes",
            "force_cast",
            rtype_force_cast,
        ),
        // rbuiltin.py:403-410
        (
            "rpython.rtyper.lltypesystem.lltype",
            "render_immortal",
            rtype_render_immortal,
        ),
        // rbuiltin.py:387-401
        ("rpython.rtyper.lltypesystem.lltype", "free", rtype_free),
        // rbuiltin.py:349-385
        ("rpython.rtyper.lltypesystem.lltype", "malloc", rtype_malloc),
        // rbuiltin.py:651-657
        (
            "rpython.rtyper.lltypesystem.llmemory",
            "cast_ptr_to_adr",
            rtype_cast_ptr_to_adr,
        ),
        // rbuiltin.py:680-685
        (
            "rpython.rtyper.lltypesystem.llmemory",
            "cast_int_to_adr",
            rtype_cast_int_to_adr,
        ),
        // rbuiltin.py:659-665
        (
            "rpython.rtyper.lltypesystem.llmemory",
            "cast_adr_to_ptr",
            rtype_cast_adr_to_ptr,
        ),
        // rbuiltin.py:667-678
        (
            "rpython.rtyper.lltypesystem.llmemory",
            "cast_adr_to_int",
            rtype_cast_adr_to_int,
        ),
        // rbuiltin.py:577-585
        (
            "rpython.rtyper.lltypesystem.llmemory",
            "raw_malloc",
            rtype_raw_malloc,
        ),
        // rbuiltin.py:587-591
        (
            "rpython.rtyper.lltypesystem.llmemory",
            "raw_malloc_usage",
            rtype_raw_malloc_usage,
        ),
        // rbuiltin.py:593-600
        (
            "rpython.rtyper.lltypesystem.llmemory",
            "raw_free",
            rtype_raw_free,
        ),
        // rbuiltin.py:602-609
        (
            "rpython.rtyper.lltypesystem.llmemory",
            "raw_memcopy",
            rtype_raw_memcopy,
        ),
        // `llmemory.py` `RawMemmoveEntry.specialize_call`.
        (
            "rpython.rtyper.lltypesystem.llmemory",
            "raw_memmove",
            rtype_raw_memmove,
        ),
        // rbuiltin.py:611-618
        (
            "rpython.rtyper.lltypesystem.llmemory",
            "raw_memclear",
            rtype_raw_memclear,
        ),
        // rbuiltin.py:621-626
        (
            "rpython.rtyper.lltypesystem.llmemory",
            "offsetof",
            rtype_offsetof,
        ),
        // rbuiltin.py:744-758
        (
            "rpython.rtyper.lltypesystem.llmemory",
            "weakref_create",
            rtype_weakref_create,
        ),
        // rbuiltin.py rtype_weakref_deref
        (
            "rpython.rtyper.lltypesystem.llmemory",
            "weakref_deref",
            rtype_weakref_deref,
        ),
        // rbuiltin.py rtype_cast_ptr_to_weakrefptr
        (
            "rpython.rtyper.lltypesystem.llmemory",
            "cast_ptr_to_weakrefptr",
            rtype_cast_ptr_to_weakrefptr,
        ),
        // rbuiltin.py rtype_cast_weakrefptr_to_ptr
        (
            "rpython.rtyper.lltypesystem.llmemory",
            "cast_weakrefptr_to_ptr",
            rtype_cast_weakrefptr_to_ptr,
        ),
        // rbuiltin.py — `@typer_for(weakref.ref)`
        ("weakref", "ref", rtype_weakref_create),
        // `lltype.nullptr` analog for the Rust null-pointer builtins;
        // same four spellings as the `ptr_null_constant` analyzer
        // (annotator/builtin.rs).
        ("core.ptr", "null_mut", rtype_ptr_null),
        ("std.ptr", "null_mut", rtype_ptr_null),
        ("core.ptr", "null", rtype_ptr_null),
        ("std.ptr", "null", rtype_ptr_null),
        // Null `Option<fn>` — spelled `s_None`; untyped `SomePtr(FuncType)`.
        ("core.ptr", "null_fn", rtype_null_fn),
        // Raw-address niche `None` — `lltype.nullptr(T)` or `llmemory.NULL`.
        ("core.ptr", "null_raw", rtype_null_raw),
        // `core.ptr` shares the `std.ptr` attr instance (model.rs), so
        // one entry covers both spellings.
        ("std.ptr", "eq", rtype_ptr_eq),
        ("std.ptr", "copy_nonoverlapping", rtype_copy_nonoverlapping),
        ("std.ptr", "copy", rtype_copy),
        // `core.ptr` / `mut_ptr.<Impl>` share the `std.ptr.write` attr
        // instance (model.rs), so one entry covers every spelling.
        ("std.ptr", "write", rtype_ptr_write),
        // `std::alloc::alloc` / `alloc_zeroed` — residual `direct_call`
        // with `hop.r_result` (`PtrRepr` / `CCHARP`). `alloc::alloc`
        // shares the HOST_ENV callable.
        ("std.alloc", "alloc", rtype_std_alloc),
        ("std.alloc", "alloc_zeroed", rtype_std_alloc_zeroed),
        ("alloc.alloc", "alloc", rtype_std_alloc),
        ("alloc.alloc", "alloc_zeroed", rtype_std_alloc_zeroed),
        // `std::slice::from_raw_parts{,_mut}` — Charon
        // `core::slice::raw` shares the HOST_ENV callable.
        ("std.slice", "from_raw_parts", rtype_from_raw_parts),
        ("std.slice", "from_raw_parts_mut", rtype_from_raw_parts),
        // `pyre_object::lltype::malloc_raw` — raw (non-GC) typed alloc.
        // Lowers to a residual external `direct_call`.
        (
            crate::runtime_names::modules::OBJECT_LLTYPE,
            "malloc_raw",
            rtype_malloc_raw,
        ),
        (
            crate::runtime_names::modules::OBJECT_LLTYPE,
            "malloc_varsize_clear",
            rtype_malloc_varsize_clear,
        ),
        (
            crate::runtime_names::modules::OBJECT_LLTYPE,
            "malloc_varsize_str",
            rtype_malloc_varsize_str,
        ),
        // The GC siblings `fuse_boxing_alloc` left as calls.
        (
            crate::runtime_names::modules::OBJECT_LLTYPE,
            "malloc",
            rtype_malloc_of_value,
        ),
        (
            crate::runtime_names::modules::OBJECT_LLTYPE,
            "malloc_typed",
            rtype_malloc_of_value,
        ),
        (
            crate::runtime_names::modules::OBJECT_LLTYPE,
            "malloc_typed_managed",
            rtype_malloc_of_value,
        ),
        (
            crate::runtime_names::modules::OBJECT_LLTYPE,
            "malloc_typed_stable",
            rtype_malloc_of_value_nonmovable,
        ),
        (
            crate::runtime_names::modules::OBJECT_LLTYPE,
            "malloc_typed_young_nonmoving",
            rtype_malloc_of_value_nonmovable,
        ),
        // `majit_gc::header` varsize helpers (`malloc_varsize` +
        // `init_gc_object_immortal`). Residual `direct_call`, like
        // `malloc_raw`: no vtable to fuse into `NewWithVtable`.
        (
            crate::runtime_names::modules::GC_HEADER,
            "alloc_varsize_with_gc_header",
            rtype_alloc_varsize_gc_header_reclaimable,
        ),
        (
            crate::runtime_names::modules::GC_HEADER,
            "alloc_varsize_with_gc_header_zeroed",
            rtype_alloc_varsize_gc_header_reclaimable_zeroed,
        ),
        (
            crate::runtime_names::modules::GC_HEADER,
            "alloc_varsize_with_gc_header_immortal",
            rtype_alloc_varsize_gc_header_immortal,
        ),
        (
            crate::runtime_names::modules::GC_HEADER,
            "alloc_varsize_with_gc_header_immortal_zeroed",
            rtype_alloc_varsize_gc_header_immortal_zeroed,
        ),
        (
            crate::runtime_names::modules::GC_HEADER,
            "dealloc_varsize_with_gc_header",
            rtype_dealloc_varsize_gc_header,
        ),
    ];
    for (module_name, attr_name, typer) in module_entries {
        if let Some(host) = HOST_ENV
            .import_module(module_name)
            .and_then(|m| m.module_get(attr_name))
        {
            map.insert(host, *typer);
        }
    }
}

/// Signature of every `rtype_builtin_*` dispatcher in the
/// `BUILTIN_TYPER` registry.
///
/// Upstream typers have the signature `def rtype_builtin_xxx(hop,
/// **kwds_i)` (rbuiltin.py-onwards). The Rust port surfaces
/// `kwds_i` as an explicit `&HashMap<String, usize>` that maps
/// upstream `'i_<name>'` keys to their index in `hop.args_v`. Simple
/// calls pass an empty map; keyword-aware typers (e.g.
/// `rtype_malloc`) read specific keys.
pub type BuiltinTyperFn = fn(&HighLevelOp, &HashMap<String, usize>) -> RTypeResult;

/// RPython `typer_for(func)` decorator (rbuiltin.py).
///
/// ```python
/// def typer_for(func):
///     def wrapped(rtyper_func):
///         BUILTIN_TYPER[func] = rtyper_func
///         return rtyper_func
///     return wrapped
/// ```
///
/// The Rust port folds the two-stage decorator into a single
/// registration call — downstream modules invoke
/// `typer_for(host_obj, rtype_builtin_fn)` at startup.
pub fn typer_for(func: HostObject, rtyper_func: BuiltinTyperFn) {
    builtin_typer_map().lock().insert(func, rtyper_func);
}

/// Non-upstream helper: read-only registry lookup, used by
/// [`BuiltinFunctionRepr::findbltintyper`]. Kept separate so tests
/// can probe the registry without re-entering `findbltintyper`'s
/// fallback branches.
fn lookup_typer(func: &HostObject) -> Option<BuiltinTyperFn> {
    builtin_typer_map().lock().get(func).copied()
}

/// Qualname-keyed typer fallback for host callables that are Rust
/// associated functions rather than module-level functions, so they never
/// enter the `HostObject`-keyed `BUILTIN_TYPER` map built from `(module,
/// attr)` imports.  The four empty-string constructor spellings match the
/// annotator's qualname-keyed `string_constructor` registrations
/// (`annotator/builtin.rs` — `String.new` / `String.with_capacity` /
/// `Wtf8Buf.new` / `Wtf8Buf.with_capacity`), keeping the annotate and rtype
/// stages in agreement on the empty-`SomeString` shell.  It also carries
/// the rtyper twin of qualname-keyed annotator constants.
fn lookup_typer_by_qualname(qualname: &str) -> Option<BuiltinTyperFn> {
    match qualname {
        "String.new" | "String.with_capacity" | "Wtf8Buf.new" | "Wtf8Buf.with_capacity" => {
            Some(rtype_empty_string_ctor)
        }
        "gc_alloc_failed_pending"
        | "majit_gc.gc_alloc_failed_pending"
        | "gc_hook.gc_alloc_failed_pending"
        | "pyre_object.gc_hook.gc_alloc_failed_pending"
        | "majit_gc::gc_alloc_failed_pending"
        | "gc_hook::gc_alloc_failed_pending"
        | "pyre_object::gc_hook::gc_alloc_failed_pending" => Some(rtype_gc_alloc_failed_pending),
        // `malloc_raw::<T>` is `Box::into_raw(Box::new(value))` and
        // `into_raw` is the identity, so both allocate alike.
        "Box.new" => Some(rtype_malloc_raw),
        "Box.clone" => Some(rtype_box_clone),
        "Box.into_raw" | "boxed.Box.into_raw" | "Box.from_raw" => Some(rtype_box_into_raw),
        "is_possibly_shadowing"
        | "pyre_interpreter.importing.is_possibly_shadowing"
        | "pyre_interpreter::importing::is_possibly_shadowing" => Some(rtype_is_possibly_shadowing),
        "sys_exc_info_code"
        | "pyre_interpreter.function.sys_exc_info_code"
        | "pyre_interpreter::function::sys_exc_info_code" => Some(rtype_sys_exc_info_code),
        "dummy_family"
        | "pyre_object.nestedscope.dummy_family"
        | "pyre_object::nestedscope::dummy_family" => Some(rtype_dummy_family),
        "error.pin" | "pyre_interpreter.error.pin" | "pyre_interpreter::error::<Impl>::pin" => {
            Some(rtype_error_pin)
        }
        _ => None,
    }
}

/// RPython `class BuiltinFunctionRepr(Repr)` (rbuiltin.py).
///
/// Void-typed repr for a statically known Python builtin callable.
/// `lowleveltype = Void` because the builtin identifier is resolved
/// at typing-time via the `BUILTIN_TYPER` registry (not ported yet).
#[derive(Debug)]
pub struct BuiltinFunctionRepr {
    /// RPython `self.builtinfunc = builtinfunc` (rbuiltin.py).
    /// Carried as the pyre [`HostObject`] wrapping the Python builtin;
    /// future `findbltintyper` ports will read this to pick the
    /// right `rtype_builtin_*` dispatcher.
    pub builtinfunc: HostObject,
    state: ReprState,
    lltype: LowLevelType,
}

impl BuiltinFunctionRepr {
    /// RPython `BuiltinFunctionRepr.__init__(self, builtinfunc)`
    /// (rbuiltin.py).
    pub fn new(builtinfunc: HostObject) -> Self {
        BuiltinFunctionRepr {
            builtinfunc,
            state: ReprState::new(),
            lltype: LowLevelType::Void,
        }
    }

    /// RPython `BuiltinFunctionRepr.findbltintyper(self, rtyper)`
    /// (rbuiltin.py).
    ///
    /// ```python
    /// def findbltintyper(self, rtyper):
    ///     "Find the function to use to specialize calls to this built-in func."
    ///     try:
    ///         return BUILTIN_TYPER[self.builtinfunc]
    ///     except (KeyError, TypeError):
    ///         pass
    ///     if extregistry.is_registered(self.builtinfunc):
    ///         entry = extregistry.lookup(self.builtinfunc)
    ///         return entry.specialize_call
    ///     raise TyperError("don't know about built-in function %r" % (
    ///         self.builtinfunc,))
    /// ```
    ///
    /// Upstream accepts `rtyper` as a parameter but never reads it —
    /// the Rust port drops the arg. The `entry.specialize_call`
    /// attribute lookup is delegated to
    /// [`ExtRegistryEntry::specialize_call`], which mirrors upstream's
    /// per-subclass override pattern: subclasses that define
    /// `specialize_call` add an arm returning `Ok(typer_fn)`; subclasses
    /// that do not (e.g. `_ptrEntry` in `lltype.py`, the only
    /// registered variant today) yield the upstream `AttributeError`
    /// surface as a `TyperError`. `ExtRegistryEntry` (extregistry.py)
    /// defines no base `specialize_call`, so this is a per-arm decision.
    pub(crate) fn findbltintyper(&self) -> Result<BuiltinTyperFn, TyperError> {
        if let Some(f) = lookup_typer(&self.builtinfunc) {
            return Ok(f);
        }
        // Qualname fallback for Rust associated-function host callables
        // (`String::new`, `Wtf8Buf::new`, …) that are not module-level
        // functions, so they never enter the `(module, attr)`-imported
        // `BUILTIN_TYPER` map.  Mirrors the annotator's qualname-keyed
        // `BUILTIN_ANALYZERS` dispatch (`annotator/builtin.rs`) — the
        // rtyper twin of `string_constructor`.
        if let Some(f) = lookup_typer_by_qualname(self.builtinfunc.qualname()) {
            return Ok(f);
        }
        let as_const = ConstValue::HostObject(self.builtinfunc.clone());
        if extregistry::is_registered(&as_const) {
            let entry = extregistry::lookup(&as_const)
                .expect("extregistry::is_registered returned true but lookup returned None");
            return entry.specialize_call();
        }
        Err(TyperError::message(format!(
            "don't know about built-in function {:?}",
            self.builtinfunc
        )))
    }

    /// RPython `BuiltinFunctionRepr._call(self, hop2, **kwds_i)`
    /// (rbuiltin.py).
    ///
    /// ```python
    /// def _call(self, hop2, **kwds_i):
    ///     bltintyper = self.findbltintyper(hop2.rtyper)
    ///     hop2.llops._called_exception_is_here_or_cannot_occur = False
    ///     v_result = bltintyper(hop2, **kwds_i)
    ///     if not hop2.llops._called_exception_is_here_or_cannot_occur:
    ///         raise TyperError("missing hop.exception_cannot_occur() or "
    ///                          "hop.exception_is_here() in %s" % bltintyper)
    ///     return v_result
    /// ```
    ///
    fn _call(&self, hop2: &HighLevelOp, kwds_i: &HashMap<String, usize>) -> RTypeResult {
        // upstream `extregistry.lookup(self.builtinfunc).specialize_call`
        // returns a *bound method* whose `self` carries entry-instance
        // state. Rust's `BuiltinTyperFn` is a function pointer with no
        // capture, so marker entries (which need `meta` + `marker_kind`
        // to lower into `jit_marker(...)`) bypass the
        // `findbltintyper` → `BuiltinTyperFn` indirection and dispatch
        // through `ExtRegistryEntry::specialize_marker_call` directly.
        // The pre-typer `_called_exception_is_here_or_cannot_occur =
        // false` reset and the post-typer assertion stay intact so the
        // upstream contract on `hop.exception_cannot_occur()` /
        // `hop.exception_is_here()` is enforced identically.
        let as_const = ConstValue::HostObject(self.builtinfunc.clone());
        if extregistry::is_registered(&as_const)
            && let Some(entry) = extregistry::lookup(&as_const)
            && matches!(
                entry,
                ExtRegistryEntry::EnterLeaveMarker { .. } | ExtRegistryEntry::LoopHeader { .. }
            )
        {
            hop2.llops
                .borrow_mut()
                ._called_exception_is_here_or_cannot_occur = false;
            let v_result = entry.specialize_marker_call(hop2, kwds_i)?;
            let checked = hop2
                .llops
                .borrow()
                ._called_exception_is_here_or_cannot_occur;
            if !checked {
                return Err(TyperError::message(
                    "missing hop.exception_cannot_occur() or hop.exception_is_here() in marker \
                     specialize_call",
                ));
            }
            return Ok(v_result);
        }
        let bltintyper = self.findbltintyper()?;
        hop2.llops
            .borrow_mut()
            ._called_exception_is_here_or_cannot_occur = false;
        let v_result = bltintyper(hop2, kwds_i)?;
        let checked = hop2
            .llops
            .borrow()
            ._called_exception_is_here_or_cannot_occur;
        if !checked {
            return Err(TyperError::message(
                "missing hop.exception_cannot_occur() or hop.exception_is_here() in builtin typer",
            ));
        }
        Ok(v_result)
    }
}

impl Repr for BuiltinFunctionRepr {
    fn lowleveltype(&self) -> &LowLevelType {
        &self.lltype
    }

    fn state(&self) -> &ReprState {
        &self.state
    }

    fn class_name(&self) -> &'static str {
        "BuiltinFunctionRepr"
    }

    fn repr_class_id(&self) -> ReprClassId {
        ReprClassId::BuiltinFunctionRepr
    }

    /// RPython `BuiltinFunctionRepr.rtype_simple_call(self, hop)`
    /// (rbuiltin.py).
    ///
    /// ```python
    /// def rtype_simple_call(self, hop):
    ///     hop2 = hop.copy()
    ///     hop2.r_s_popfirstarg()
    ///     return self._call(hop2)
    /// ```
    fn rtype_simple_call(&self, hop: &HighLevelOp) -> RTypeResult {
        let hop2 = hop.copy();
        hop2.r_s_popfirstarg();
        self._call(&hop2, &HashMap::new())
    }

    /// RPython `BuiltinFunctionRepr.rtype_call_args(self, hop)`
    /// (rbuiltin.py).
    ///
    /// ```python
    /// def rtype_call_args(self, hop):
    ///     # calling a built-in function with keyword arguments:
    ///     # mostly for rpython.objectmodel.hint()
    ///     hop, kwds_i = call_args_expand(hop)
    ///
    ///     hop2 = hop.copy()
    ///     hop2.r_s_popfirstarg()
    ///     hop2.r_s_popfirstarg()
    ///     return self._call(hop2, **kwds_i)
    /// ```
    fn rtype_call_args(&self, hop: &HighLevelOp) -> RTypeResult {
        let (hop, kwds_i) = call_args_expand(hop)?;
        let hop2 = hop.copy();
        hop2.r_s_popfirstarg();
        hop2.r_s_popfirstarg();
        self._call(&hop2, &kwds_i)
    }
}

/// The call `bltintyper(hop2, **kwds_i)` of `BuiltinFunctionRepr._call` for a
/// typer whose only parameter is `hop`.
pub(super) fn takes_only_hop(
    typer: &str,
    kwds_i: &HashMap<String, usize>,
) -> Result<(), TyperError> {
    match kwds_i.keys().min() {
        None => Ok(()),
        Some(key) => Err(TyperError::message(format!(
            "TypeError: {typer}() got an unexpected keyword argument '{key}'"
        ))),
    }
}

/// RPython `call_args_expand(hop)` (rbuiltin.py).
///
/// ```python
/// def call_args_expand(hop):
///     hop = hop.copy()
///     from rpython.annotator.argument import ArgumentsForTranslation
///     arguments = ArgumentsForTranslation.fromshape(
///             hop.args_s[1].const, # shape
///             range(hop.nb_args-2))
///     assert arguments.w_stararg is None
///     keywords = arguments.keywords
///     # prefix keyword arguments with 'i_'
///     kwds_i = {}
///     for key in keywords:
///         kwds_i['i_' + key] = keywords[key]
///     return hop, kwds_i
/// ```
///
/// The Rust port short-circuits the `ArgumentsForTranslation.fromshape(
/// shape, range(N))` trick — upstream abuses `data_w=range(N)` to let
/// `fromshape` place integer indices into `keywords`. We compute the
/// same `i_<name> → index` map directly from the decoded
/// [`crate::flowspace::argument::CallShape`].
pub fn call_args_expand(
    hop: &HighLevelOp,
) -> Result<(HighLevelOp, HashMap<String, usize>), TyperError> {
    let hop = hop.copy();
    let shape_const = {
        let args_s = hop.args_s.borrow();
        if args_s.len() < 2 {
            return Err(TyperError::message(
                "call_args_expand: hop.args_s has fewer than 2 entries",
            ));
        }
        let Some(cv) = args_s[1].const_() else {
            return Err(TyperError::message(
                "call_args_expand: hop.args_s[1] is not a constant",
            ));
        };
        cv.clone()
    };
    let Some(shape) = crate::annotator::unaryop::decode_call_shape(&shape_const) else {
        return Err(TyperError::message(format!(
            "call_args_expand: hop.args_s[1].const does not decode as a CallShape: {shape_const:?}"
        )));
    };
    if shape.shape_star {
        return Err(TyperError::message(
            "call_args_expand: arguments.w_stararg is None assertion failed",
        ));
    }
    let mut kwds_i = HashMap::new();
    for (offset, key) in shape.shape_keys.iter().enumerate() {
        let idx = shape.shape_cnt + offset;
        kwds_i.insert(format!("i_{key}"), idx);
    }
    Ok((hop, kwds_i))
}

/// RPython `parse_kwds(hop, *argspec_i_r)` (rbuiltin.py).
///
/// ```python
/// def parse_kwds(hop, *argspec_i_r):
///     lst = [i for (i, r) in argspec_i_r if i is not None]
///     lst.sort()
///     if lst != range(hop.nb_args - len(lst), hop.nb_args):
///         raise TyperError("keyword args are expected to be at the end of "
///                          "the 'hop' arg list")
///     result = []
///     for i, r in argspec_i_r:
///         if i is not None:
///             if r is None:
///                 r = hop.args_r[i]
///             result.append(hop.inputarg(r, arg=i))
///         else:
///             result.append(None)
///     del hop.args_v[hop.nb_args - len(lst):]
///     return result
/// ```
///
/// Each `argspec_i_r` entry is `(Some(i), Some(r))` to extract arg `i`
/// converted into `r`, `(Some(i), None)` to use `hop.args_r[i]`, or
/// `(None, None)` for a placeholder (keyword argument not supplied).
///
/// The trailing `del hop.args_v[...]` truncates only `args_v` upstream
/// (asymmetry is upstream-faithful: `args_r` / `args_s` keep their
/// original lengths after keyword consumption).
#[expect(
    clippy::type_complexity,
    reason = "This is the literal nested tuple/list/dict/callable shape at an RPython parity boundary; a wrapper would change structural ownership, while a one-use alias would conceal the audited upstream shape"
)]
pub fn parse_kwds(
    hop: &HighLevelOp,
    argspec_i_r: &[(Option<usize>, Option<Arc<dyn Repr>>)],
) -> Result<Vec<Option<crate::flowspace::model::Hlvalue>>, TyperError> {
    let mut lst: Vec<usize> = argspec_i_r.iter().filter_map(|(i, _)| *i).collect();
    lst.sort();
    let nb_args = hop.nb_args();
    // upstream `if lst != range(hop.nb_args - len(lst), hop.nb_args)`.
    // When `len(lst) > nb_args`, Python's `range(negative, nb_args)`
    // produces values starting below zero — they never match `lst`'s
    // non-negative indices, so the comparison fails and the
    // `TyperError` below fires.  Surface the same TyperError before
    // performing the `usize` subtraction (which would underflow).
    let Some(tail_start) = nb_args.checked_sub(lst.len()) else {
        return Err(TyperError::message(
            "keyword args are expected to be at the end of the 'hop' arg list",
        ));
    };
    let expected: Vec<usize> = (tail_start..nb_args).collect();
    if lst != expected {
        return Err(TyperError::message(
            "keyword args are expected to be at the end of the 'hop' arg list",
        ));
    }
    let mut result: Vec<Option<crate::flowspace::model::Hlvalue>> =
        Vec::with_capacity(argspec_i_r.len());
    for (i_opt, r_opt) in argspec_i_r.iter() {
        if let Some(i) = *i_opt {
            let r_effective: Arc<dyn Repr> = match r_opt {
                Some(r) => r.clone(),
                None => hop.args_r.borrow()[i].clone().ok_or_else(|| {
                    TyperError::message("parse_kwds: hop.args_r[i] is None and no override given")
                })?,
            };
            let v = hop.inputarg(&r_effective, i)?;
            result.push(Some(v));
        } else {
            result.push(None);
        }
    }
    hop.args_v.borrow_mut().truncate(tail_start);
    Ok(result)
}

/// RPython `SomeBuiltin.rtyper_makerepr(self, rtyper)` (rbuiltin.py:
/// :23-27).
///
/// ```python
/// def rtyper_makerepr(self, rtyper):
///     if not self.is_constant():
///         raise TyperError("non-constant built-in function!")
///     return BuiltinFunctionRepr(self.const)
/// ```
///
/// Pyre's port delegates to [`BuiltinFunctionRepr::new`] after
/// asserting `is_constant()`. The [`HostObject`] carrier pulled off
/// `SomeBuiltin.base.const_box` is the pyre equivalent of the Python
/// builtin function object `self.const`.
pub fn somebuiltin_rtyper_makerepr(s_builtin: &SomeBuiltin) -> Result<Arc<dyn Repr>, TyperError> {
    let Some(const_box) = &s_builtin.base.const_box else {
        return Err(TyperError::message("non-constant built-in function!"));
    };
    let ConstValue::HostObject(host) = &const_box.value else {
        return Err(TyperError::message(format!(
            "SomeBuiltin.rtyper_makerepr: expected HostObject const, got {:?}",
            const_box.value
        )));
    };
    Ok(Arc::new(BuiltinFunctionRepr::new(host.clone())) as Arc<dyn Repr>)
}

/// RPython `class BuiltinMethodRepr(Repr)` (rbuiltin.py).
///
/// Bound builtin method repr — stores the receiver annotation and its
/// concrete repr; dispatches `rtype_simple_call` via the `self_repr`'s
/// `rtype_method_<methodname>` lookup.
#[derive(Debug)]
pub struct BuiltinMethodRepr {
    /// RPython `self.s_self = s_self` (rbuiltin.py). Shared
    /// [`Rc`] mirroring upstream's identity-preserved receiver
    /// annotation.
    pub s_self: Rc<SomeValue>,
    /// RPython `self.self_repr = rtyper.getrepr(s_self)` (rbuiltin.py).
    pub self_repr: Arc<dyn Repr>,
    /// RPython `self.methodname = methodname` (rbuiltin.py).
    pub methodname: String,
    state: ReprState,
    /// RPython `self.lowleveltype = self.self_repr.lowleveltype`
    /// (rbuiltin.py:120) — bound methods have no runtime identity
    /// separate from their receiver, so the lowleveltype mirrors the
    /// receiver's directly.
    lltype: LowLevelType,
}

impl BuiltinMethodRepr {
    /// RPython `BuiltinMethodRepr.__init__(self, rtyper, s_self,
    /// methodname)` (rbuiltin.py).
    pub fn new(
        rtyper: &RPythonTyper,
        s_self: Rc<SomeValue>,
        methodname: String,
    ) -> Result<Self, TyperError> {
        let self_repr = rtyper.getrepr(&s_self)?;
        let lltype = self_repr.lowleveltype().clone();
        Ok(BuiltinMethodRepr {
            s_self,
            self_repr,
            methodname,
            state: ReprState::new(),
            lltype,
        })
    }
}

impl Repr for BuiltinMethodRepr {
    fn lowleveltype(&self) -> &LowLevelType {
        &self.lltype
    }

    fn state(&self) -> &ReprState {
        &self.state
    }

    fn class_name(&self) -> &'static str {
        "BuiltinMethodRepr"
    }

    fn repr_class_id(&self) -> ReprClassId {
        ReprClassId::BuiltinMethodRepr
    }

    /// RPython `BuiltinMethodRepr.convert_const(self, obj)`
    /// (rbuiltin.py).
    ///
    /// ```python
    /// def convert_const(self, obj):
    ///     return self.self_repr.convert_const(obj.__self__)
    /// ```
    ///
    /// `obj` is a bound-method constant; `obj.__self__` is the
    /// receiver. The Rust port unwraps
    /// [`HostObject::bound_method_self`] and delegates to
    /// `self.self_repr.convert_const` on the receiver wrapped as
    /// [`ConstValue::HostObject`].
    fn convert_const(&self, value: &ConstValue) -> Result<Constant, TyperError> {
        let ConstValue::HostObject(host) = value else {
            return Err(TyperError::message(format!(
                "BuiltinMethodRepr.convert_const: expected HostObject bound method, got {value:?}"
            )));
        };
        let receiver = host.bound_method_self().ok_or_else(|| {
            TyperError::message(
                "BuiltinMethodRepr.convert_const: HostObject is not a bound method (no __self__)",
            )
        })?;
        self.self_repr
            .convert_const(&ConstValue::HostObject(receiver.clone()))
    }

    /// RPython `BuiltinMethodRepr.rtype_simple_call(self, hop)`
    /// (rbuiltin.py).
    ///
    /// ```python
    /// def rtype_simple_call(self, hop):
    ///     # methods: look up the rtype_method_xxx()
    ///     name = 'rtype_method_' + self.methodname
    ///     try:
    ///         bltintyper = getattr(self.self_repr, name)
    ///     except AttributeError:
    ///         raise TyperError("missing %s.%s" % (
    ///             self.self_repr.__class__.__name__, name))
    ///     # hack based on the fact that 'lowleveltype == self_repr.lowleveltype'
    ///     hop2 = hop.copy()
    ///     assert hop2.args_r[0] is self
    ///     if isinstance(hop2.args_v[0], Constant):
    ///         c = hop2.args_v[0].value    # get object from bound method
    ///         c = c.__self__
    ///         hop2.args_v[0] = Constant(c)
    ///     hop2.args_s[0] = self.s_self
    ///     hop2.args_r[0] = self.self_repr
    ///     return bltintyper(hop2)
    /// ```
    ///
    /// The `getattr(self.self_repr, 'rtype_method_' + methodname)`
    /// upstream lookup maps to the [`Repr::rtype_method`] trait method
    /// — each concrete `Repr` overrides `rtype_method` to route by
    /// `method_name`. The `assert hop2.args_r[0] is self` upstream
    /// identity check is dropped in Rust; arg0 rewriting is the
    /// observable effect.
    fn rtype_simple_call(&self, hop: &HighLevelOp) -> RTypeResult {
        use crate::flowspace::model::Hlvalue;

        let hop2 = hop.copy();
        // `hack based on the fact that lowleveltype == self_repr.lowleveltype`:
        // if args_v[0] is a Constant bound method, pull __self__ and
        // rebind.
        {
            let mut args_v = hop2.args_v.borrow_mut();
            if let Hlvalue::Constant(c) = &args_v[0]
                && let ConstValue::HostObject(host) = &c.value
                && let Some(receiver) = host.bound_method_self()
            {
                let new_const = Constant::new(ConstValue::HostObject(receiver.clone()));
                args_v[0] = Hlvalue::Constant(new_const);
            }
        }
        *hop2.args_s.borrow_mut().get_mut(0).ok_or_else(|| {
            TyperError::message("BuiltinMethodRepr.rtype_simple_call: hop.args_s is empty")
        })? = (*self.s_self).clone();
        *hop2.args_r.borrow_mut().get_mut(0).ok_or_else(|| {
            TyperError::message("BuiltinMethodRepr.rtype_simple_call: hop.args_r is empty")
        })? = Some(self.self_repr.clone());
        self.self_repr.rtype_method(&self.methodname, &hop2)
    }
}

/// RPython `SomeBuiltinMethod.rtyper_makerepr(self, rtyper)`
/// (rbuiltin.py).
///
/// ```python
/// def rtyper_makerepr(self, rtyper):
///     assert self.methodname is not None
///     result = BuiltinMethodRepr(rtyper, self.s_self, self.methodname)
///     return result
/// ```
///
/// `methodname` is a non-optional `String` in the Rust port, so the
/// `assert self.methodname is not None` is structurally enforced.
#[expect(
    clippy::arc_with_non_send_sync,
    reason = "Arc preserves shared runtime descriptor/JitCode identity while non-Send translator payload remains confined to the single-threaded build phase"
)]
pub fn somebuiltinmethod_rtyper_makerepr(
    s_method: &SomeBuiltinMethod,
    rtyper: &RPythonTyper,
) -> Result<Arc<dyn Repr>, TyperError> {
    let repr =
        BuiltinMethodRepr::new(rtyper, s_method.s_self.clone(), s_method.methodname.clone())?;
    Ok(Arc::new(repr) as Arc<dyn Repr>)
}

/// RPython `pairtype(BuiltinMethodRepr, BuiltinMethodRepr).convert_from_to`
/// (rbuiltin.py).
///
/// ```python
/// class __extend__(pairtype(BuiltinMethodRepr, BuiltinMethodRepr)):
///     def convert_from_to((r_from, r_to), v, llops):
///         # convert between two MethodReprs only if they are about the
///         # same methodname.
///         if r_from.methodname != r_to.methodname:
///             return NotImplemented
///         return llops.convertvar(v, r_from.self_repr, r_to.self_repr)
/// ```
///
/// Upstream's `NotImplemented` maps to `Ok(None)` — the pairtype
/// dispatcher ([`crate::translator::rtyper::pairtype::pair_convert_from_to`])
/// treats this as "keep walking `pair_mro`".
///
/// Downcasts `&dyn Repr` → `&dyn Any` → `&BuiltinMethodRepr` via the
/// `Any` supertrait on [`Repr`]. Returns `Ok(None)` if either side
/// isn't actually a [`BuiltinMethodRepr`] (defensive — callers guard
/// with `ReprClassId` but the cast keeps this robust to misuse).
pub fn pair_builtin_method_convert_from_to(
    r_from: &dyn Repr,
    r_to: &dyn Repr,
    v: &crate::flowspace::model::Hlvalue,
    llops: &mut crate::translator::rtyper::rtyper::LowLevelOpList,
) -> Result<Option<crate::flowspace::model::Hlvalue>, TyperError> {
    let any_from: &dyn std::any::Any = r_from;
    let any_to: &dyn std::any::Any = r_to;
    let Some(from) = any_from.downcast_ref::<BuiltinMethodRepr>() else {
        return Ok(None);
    };
    let Some(to) = any_to.downcast_ref::<BuiltinMethodRepr>() else {
        return Ok(None);
    };
    if from.methodname != to.methodname {
        return Ok(None);
    }
    llops
        .convertvar(v.clone(), from.self_repr.as_ref(), to.self_repr.as_ref())
        .map(Some)
}

/// Top-level dispatcher used by [`crate::translator::rtyper::rmodel::rtyper_makerepr`]
/// — routes `SomeBuiltin` and `SomeBuiltinMethod` to their respective
/// ports. Keeps the dispatch surface inside this module so the
/// rmodel-side arm is a one-liner.
pub fn dispatch_rtyper_makerepr(
    s: &SomeValue,
    rtyper: &RPythonTyper,
) -> Result<Arc<dyn Repr>, TyperError> {
    match s {
        SomeValue::Builtin(b) => somebuiltin_rtyper_makerepr(b),
        SomeValue::BuiltinMethod(m) => somebuiltinmethod_rtyper_makerepr(m, rtyper),
        other => Err(TyperError::message(format!(
            "rbuiltin::dispatch_rtyper_makerepr: unexpected SomeValue variant {other:?}"
        ))),
    }
}

// @typer_for(...) registrations — rbuiltin.py- onwards.
// Each function mirrors one upstream `@typer_for(<python builtin>)`
// decorated `rtype_builtin_*` body. Registration is driven by
// [`install_default_typers`] via the [`BUILTIN_TYPER`] OnceLock init.

pub(crate) fn arg_repr(hop: &HighLevelOp, index: usize) -> Result<Arc<dyn Repr>, TyperError> {
    hop.args_r
        .borrow()
        .get(index)
        .cloned()
        .flatten()
        .ok_or_else(|| {
            TyperError::message(format!(
                "builtin typer: hop.args_r[{index}] is None or out of range"
            ))
        })
}

/// RPython `@typer_for(bool) def rtype_builtin_bool(hop)`
/// (rbuiltin.py).
///
/// ```python
/// @typer_for(bool)
/// def rtype_builtin_bool(hop):
///     # not called any more?
///     assert hop.nb_args == 1
///     return hop.args_r[0].rtype_bool(hop)
/// ```
pub fn rtype_builtin_bool(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    if hop.nb_args() != 1 {
        return Err(TyperError::message(format!(
            "rtype_builtin_bool: expected nb_args == 1, got {}",
            hop.nb_args()
        )));
    }
    arg_repr(hop, 0)?.rtype_bool(hop)
}

/// RPython `@typer_for(int) def rtype_builtin_int(hop)`
/// (rbuiltin.py).
///
/// ```python
/// @typer_for(int)
/// def rtype_builtin_int(hop):
///     if isinstance(hop.args_s[0], annmodel.SomeString):
///         assert 1 <= hop.nb_args <= 2
///         return hop.args_r[0].rtype_int(hop)
///     assert hop.nb_args == 1
///     return hop.args_r[0].rtype_int(hop)
/// ```
///
/// The two branches call `rtype_int` identically; only the
/// `nb_args` assertion range differs. `SomeString` is matched on the
/// enum tag to match upstream's `isinstance` check.
pub fn rtype_builtin_int(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    let is_string = matches!(hop.args_s.borrow().first(), Some(SomeValue::String(_)));
    let nb = hop.nb_args();
    if is_string {
        if !(1..=2).contains(&nb) {
            return Err(TyperError::message(format!(
                "rtype_builtin_int: SomeString branch expects 1 <= nb_args <= 2, got {nb}"
            )));
        }
    } else if nb != 1 {
        return Err(TyperError::message(format!(
            "rtype_builtin_int: expected nb_args == 1, got {nb}"
        )));
    }
    arg_repr(hop, 0)?.rtype_int(hop)
}

/// RPython `@typer_for(float) def rtype_builtin_float(hop)`
/// (rbuiltin.py).
///
/// ```python
/// @typer_for(float)
/// def rtype_builtin_float(hop):
///     assert hop.nb_args == 1
///     return hop.args_r[0].rtype_float(hop)
/// ```
pub fn rtype_builtin_float(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    if hop.nb_args() != 1 {
        return Err(TyperError::message(format!(
            "rtype_builtin_float: expected nb_args == 1, got {}",
            hop.nb_args()
        )));
    }
    arg_repr(hop, 0)?.rtype_float(hop)
}

/// RPython `@typer_for(chr) def rtype_builtin_chr(hop)`
/// (rbuiltin.py).
///
/// ```python
/// @typer_for(chr)
/// def rtype_builtin_chr(hop):
///     assert hop.nb_args == 1
///     return hop.args_r[0].rtype_chr(hop)
/// ```
pub fn rtype_builtin_chr(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    if hop.nb_args() != 1 {
        return Err(TyperError::message(format!(
            "rtype_builtin_chr: expected nb_args == 1, got {}",
            hop.nb_args()
        )));
    }
    arg_repr(hop, 0)?.rtype_chr(hop)
}

/// RPython `@typer_for(unichr) def rtype_builtin_unichr(hop)`
/// (rbuiltin.py).
///
/// ```python
/// @typer_for(unichr)
/// def rtype_builtin_unichr(hop):
///     assert hop.nb_args == 1
///     return hop.args_r[0].rtype_unichr(hop)
/// ```
pub fn rtype_builtin_unichr(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    if hop.nb_args() != 1 {
        return Err(TyperError::message(format!(
            "rtype_builtin_unichr: expected nb_args == 1, got {}",
            hop.nb_args()
        )));
    }
    arg_repr(hop, 0)?.rtype_unichr(hop)
}

/// RPython `@typer_for(unicode) def rtype_builtin_unicode(hop)`
/// (rbuiltin.py).
///
/// ```python
/// @typer_for(unicode)
/// def rtype_builtin_unicode(hop):
///     return hop.args_r[0].rtype_unicode(hop)
/// ```
///
/// Upstream does not assert `nb_args`; both `unicode(x)` and
/// `unicode(x, encoding)` flow through the same dispatch.
pub fn rtype_builtin_unicode(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    arg_repr(hop, 0)?.rtype_unicode(hop)
}

/// RPython `@typer_for(bytearray) def rtype_builtin_bytearray(hop)`
/// (rbuiltin.py).
///
/// ```python
/// @typer_for(bytearray)
/// def rtype_builtin_bytearray(hop):
///     return hop.args_r[0].rtype_bytearray(hop)
/// ```
pub fn rtype_builtin_bytearray(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    arg_repr(hop, 0)?.rtype_bytearray(hop)
}

/// RPython `@typer_for(list) def rtype_builtin_list(hop)`
/// (rbuiltin.py).
///
/// ```python
/// @typer_for(list)
/// def rtype_builtin_list(hop):
///     return hop.args_r[0].rtype_bltn_list(hop)
/// ```
pub fn rtype_builtin_list(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    arg_repr(hop, 0)?.rtype_bltn_list(hop)
}

/// RPython `@typer_for(min) def rtype_builtin_min(hop)`
/// (rbuiltin.py).
///
/// ```python
/// @typer_for(min)
/// def rtype_builtin_min(hop):
///     v1, v2 = hop.inputargs(hop.r_result, hop.r_result)
///     hop.exception_cannot_occur()
///     return hop.gendirectcall(ll_min, v1, v2)
/// ```
pub fn rtype_builtin_min(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    rtype_builtin_min_max(hop, "ll_min")
}

/// RPython `def ll_min(i1, i2)` (rbuiltin.py).
pub fn ll_min<T: PartialOrd + Copy>(i1: T, i2: T) -> T {
    if i1 < i2 {
        return i1;
    }
    i2
}

/// RPython `@typer_for(max) def rtype_builtin_max(hop)`
/// (rbuiltin.py).
///
/// ```python
/// @typer_for(max)
/// def rtype_builtin_max(hop):
///     v1, v2 = hop.inputargs(hop.r_result, hop.r_result)
///     hop.exception_cannot_occur()
///     return hop.gendirectcall(ll_max, v1, v2)
/// ```
pub fn rtype_builtin_max(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    rtype_builtin_min_max(hop, "ll_max")
}

/// RPython `def ll_max(i1, i2)` (rbuiltin.py).
pub fn ll_max<T: PartialOrd + Copy>(i1: T, i2: T) -> T {
    if i1 > i2 {
        return i1;
    }
    i2
}

/// Shared body of `rtype_builtin_min` / `rtype_builtin_max` — the two
/// upstream functions differ only in the `ll_min` / `ll_max` helper
/// they `gendirectcall`.
fn rtype_builtin_min_max(hop: &HighLevelOp, helper_name: &str) -> RTypeResult {
    // Error text names the user-facing builtin (`min` / `max`), not the
    // internal `ll_*` helper that `gendirectcall` resolves below.
    let builtin = helper_name.strip_prefix("ll_").unwrap_or(helper_name);
    if hop.nb_args() != 2 {
        return Err(TyperError::message(format!(
            "{builtin}: expected nb_args == 2, got {}",
            hop.nb_args()
        )));
    }
    let r_result = {
        let r_result_borrow = hop.r_result.borrow();
        r_result_borrow
            .as_ref()
            .cloned()
            .ok_or_else(|| TyperError::message(format!("{builtin}: r_result missing")))?
    };
    let vlist = hop.inputargs(vec![
        ConvertedTo::Repr(r_result.as_ref()),
        ConvertedTo::Repr(r_result.as_ref()),
    ])?;
    hop.exception_cannot_occur()?;
    let llt = r_result.lowleveltype().clone();
    let llfunc =
        hop.rtyper
            .lowlevel_helper_function(helper_name, vec![llt.clone(), llt.clone()], llt)?;
    hop.gendirectcall(&llfunc, vlist)
}

/// RPython `@typer_for(rarithmetic.intmask) def rtype_intmask(hop)`
/// (rbuiltin.py).
///
/// ```python
/// @typer_for(rarithmetic.intmask)
/// def rtype_intmask(hop):
///     hop.exception_cannot_occur()
///     vlist = hop.inputargs(lltype.Signed)
///     return vlist[0]
/// ```
pub fn rtype_intmask(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    hop.exception_cannot_occur()?;
    let vlist = hop.inputargs(vec![ConvertedTo::LowLevelType(&LowLevelType::Signed)])?;
    Ok(vlist.into_iter().next())
}

/// RPython `@typer_for(rarithmetic.longlongmask) def rtype_longlongmask(hop)`
/// (rbuiltin.py).
///
/// ```python
/// @typer_for(rarithmetic.longlongmask)
/// def rtype_longlongmask(hop):
///     hop.exception_cannot_occur()
///     vlist = hop.inputargs(lltype.SignedLongLong)
///     return vlist[0]
/// ```
pub fn rtype_longlongmask(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    hop.exception_cannot_occur()?;
    let ty = signed_long_long();
    let vlist = hop.inputargs(vec![ConvertedTo::LowLevelType(&ty)])?;
    Ok(vlist.into_iter().next())
}

/// `inputargs` coerces the machine word to `SignedLongLongLong`.
pub fn rtype_longlonglongmask(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    hop.exception_cannot_occur()?;
    let vlist = hop.inputargs(vec![ConvertedTo::LowLevelType(
        &LowLevelType::SignedLongLongLong,
    )])?;
    Ok(vlist.into_iter().next())
}

pub fn rtype_ulonglonglongmask(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    hop.exception_cannot_occur()?;
    let vlist = hop.inputargs(vec![ConvertedTo::LowLevelType(
        &LowLevelType::UnsignedLongLongLong,
    )])?;
    Ok(vlist.into_iter().next())
}

pub fn rtype_ulonglongmask(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    hop.exception_cannot_occur()?;
    let ty = unsigned_long_long();
    let vlist = hop.inputargs(vec![ConvertedTo::LowLevelType(&ty)])?;
    Ok(vlist.into_iter().next())
}

/// RPython `ForTypeEntry(_about_ = r_uint).specialize_call(hop)`
/// (rarithmetic.py).
///
/// ```python
/// def specialize_call(self, hop):
///     v_result, = hop.inputargs(hop.r_result.lowleveltype)
///     hop.exception_cannot_occur()
///     return v_result
/// ```
///
/// The `r_uint` `Repr` has `lowleveltype == Unsigned`, so
/// `inputargs(hop.r_result.lowleveltype)` coerces the input to
/// Unsigned via `pair(SrcRepr, IntegerRepr<Unsigned>).convert_from_to`
/// emitting `cast_int_to_uint` / `cast_float_to_uint` /
/// `cast_bool_to_uint` per the source repr (rint.py,
/// rint.py, rbool.py).
///
/// TODO: upstream dispatch goes through
/// `extregistry._about_` lookup keyed on the class object; pyre keys
/// on the qualname-keyed BUILTIN_TYPER `module_entries` table because
/// no extregistry port exists yet.  Body is parity-correct — only
/// the dispatch lookup diverges.
pub(super) fn rtype_r_uint(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    let result_lltype = {
        let r_result_borrow = hop.r_result.borrow();
        let r_result = r_result_borrow
            .as_ref()
            .ok_or_else(|| TyperError::message("rtype_r_uint: r_result missing".to_string()))?;
        r_result.lowleveltype().clone()
    };
    let vlist = hop.inputargs(vec![ConvertedTo::LowLevelType(&result_lltype)])?;
    hop.exception_cannot_occur()?;
    Ok(vlist.into_iter().next())
}

/// rlib/jit.py — `Entry(_about_=we_are_jitted).\
/// specialize_call(self, hop)`:
///
/// ```python
/// def specialize_call(self, hop):
///     hop.exception_cannot_occur()
///     return hop.inputconst(lltype.Signed, _we_are_jitted)
/// ```
///
/// Emits the `_we_are_jitted` symbolic singleton
/// ([`crate::translator::backendopt::constfold::WE_ARE_JITTED_TAG_ID`])
/// as a `Constant`. pyre's `we_are_jitted() -> bool` annotates
/// `SomeBool`, so `r_result` is `Bool` (vs upstream's `Signed`); the
/// symbolic is stamped at the result repr's lltype. The genc
/// `replace_we_are_jitted` (→ `false`) and the JIT-codewriter
/// `fold_we_are_jitted_true` (→ `true`) both key on the `SpecTag`
/// identity, not the carrier lltype.
pub(super) fn rtype_we_are_jitted(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    let result_lltype = {
        let r_result_borrow = hop.r_result.borrow();
        let r_result = r_result_borrow.as_ref().ok_or_else(|| {
            TyperError::message("rtype_we_are_jitted: r_result missing".to_string())
        })?;
        r_result.lowleveltype().clone()
    };
    hop.exception_cannot_occur()?;
    let c = Constant::with_concretetype(
        ConstValue::SpecTag(crate::translator::backendopt::constfold::WE_ARE_JITTED_TAG_ID),
        result_lltype,
    );
    Ok(Some(Hlvalue::Constant(c)))
}

/// `objectmodel.py we_are_translated` `Entry.specialize_call`:
///
/// ```python
/// def specialize_call(self, hop):
///     hop.exception_cannot_occur()
///     return hop.inputconst(lltype.Bool, True)
/// ```
///
/// Twin of [`crate::annotator::builtin`]'s `gc_alloc_failed_pending_const`:
/// the `rpyexc_occurred` test `exceptiontransform.py` adds after a NULL
/// malloc does not exist in the graphs `task_pyjitpl_lltype` reads, so the
/// source-level test lowers to the constant `False`.
pub(super) fn rtype_gc_alloc_failed_pending(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    hop.exception_cannot_occur()?;
    Ok(Some(Hlvalue::Constant(HighLevelOp::inputconst(
        &LowLevelType::Bool,
        &ConstValue::Bool(false),
    )?)))
}

/// Residual `is_possibly_shadowing(origin) -> bool` (`importing.py`
/// `_PyModule_IsPossiblyShadowing`). Body reads a process-global
/// `SYS_PATH_0` static; looking inside lifts that path as a
/// FunctionPath with no CallRegistry entry. `dont_look_inside`.
pub fn rtype_is_possibly_shadowing(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    use crate::translator::rtyper::lltypesystem::lltype::{
        self, FuncType, functionptr_with_external_name,
    };
    use crate::translator::rtyper::rtyper::GenopResult;

    let r_arg = arg_repr(hop, 0)?;
    let r_result = hop.r_result.borrow().clone().ok_or_else(|| {
        TyperError::message("rtype_is_possibly_shadowing: r_result missing".to_string())
    })?;
    let funcptr = functionptr_with_external_name(
        FuncType {
            args: vec![r_arg.lowleveltype().clone()],
            result: r_result.lowleveltype().clone(),
            _id: Default::default(),
        },
        "is_possibly_shadowing",
        Some("is_possibly_shadowing".to_string()),
    );
    let funcptr_lltype = LowLevelType::Ptr(Box::new(lltype::typeOf(&funcptr)));
    hop.exception_cannot_occur()?;
    let v_func = HighLevelOp::inputconst(&funcptr_lltype, &ConstValue::LLPtr(Box::new(funcptr)))?;
    let mut vlist = vec![Hlvalue::Constant(v_func)];
    vlist.extend(hop.inputargs(vec![ConvertedTo::Repr(r_arg.as_ref())])?);
    Ok(hop.genop("direct_call", vlist, GenopResult::Repr(r_result)))
}

/// Residual `sys_exc_info_code() -> PyObjectRef` (`function.py`
/// `space._code_of_sys_exc_info`). Signature intern is the PyObject
/// instance (`signature.py` `annotationoftype`), not GCREF SomePtr.
pub fn rtype_sys_exc_info_code(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::translator::rtyper::lltypesystem::lltype::{
        self, FuncType, functionptr_with_external_name,
    };
    use crate::translator::rtyper::rtyper::GenopResult;

    let r_result = hop.r_result.borrow().clone().ok_or_else(|| {
        TyperError::message("rtype_sys_exc_info_code: r_result missing".to_string())
    })?;
    let funcptr = functionptr_with_external_name(
        FuncType {
            args: vec![],
            result: r_result.lowleveltype().clone(),
            _id: Default::default(),
        },
        "sys_exc_info_code",
        Some("sys_exc_info_code".to_string()),
    );
    let funcptr_lltype = LowLevelType::Ptr(Box::new(lltype::typeOf(&funcptr)));
    hop.exception_cannot_occur()?;
    let v_func = HighLevelOp::inputconst(&funcptr_lltype, &ConstValue::LLPtr(Box::new(funcptr)))?;
    Ok(hop.genop(
        "direct_call",
        vec![Hlvalue::Constant(v_func)],
        GenopResult::Repr(r_result),
    ))
}

/// Residual `dummy_family() -> *const CellFamily` (`nestedscope.py`
/// `CellFamily` dummy). Body reads `DUMMY_FAMILY` OnceLock.
/// `dont_look_inside`.
pub fn rtype_dummy_family(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::translator::rtyper::lltypesystem::lltype::{
        self, FuncType, functionptr_with_external_name,
    };
    use crate::translator::rtyper::rtyper::GenopResult;

    let r_result =
        hop.r_result.borrow().clone().ok_or_else(|| {
            TyperError::message("rtype_dummy_family: r_result missing".to_string())
        })?;
    let funcptr = functionptr_with_external_name(
        FuncType {
            args: vec![],
            result: r_result.lowleveltype().clone(),
            _id: Default::default(),
        },
        "dummy_family",
        Some("dummy_family".to_string()),
    );
    let funcptr_lltype = LowLevelType::Ptr(Box::new(lltype::typeOf(&funcptr)));
    hop.exception_cannot_occur()?;
    let v_func = HighLevelOp::inputconst(&funcptr_lltype, &ConstValue::LLPtr(Box::new(funcptr)))?;
    Ok(hop.genop(
        "direct_call",
        vec![Hlvalue::Constant(v_func)],
        GenopResult::Repr(r_result),
    ))
}

/// Residual `PyError::pin(&mut self, roots) -> usize` (`error.py`
/// / `shadowstack.py` `push_roots`). Looking inside unions intern
/// `MutRef<PyError>` with intern `PyErrorObject` (`binaryop.py`
/// `commonbase`). `dont_look_inside`.
pub fn rtype_error_pin(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::translator::rtyper::lltypesystem::lltype::{
        self, FuncType, functionptr_with_external_name,
    };
    use crate::translator::rtyper::rtyper::GenopResult;

    let r_self = arg_repr(hop, 0)?;
    let r_roots = arg_repr(hop, 1)?;
    let r_result = hop
        .r_result
        .borrow()
        .clone()
        .ok_or_else(|| TyperError::message("rtype_error_pin: r_result missing".to_string()))?;
    let funcptr = functionptr_with_external_name(
        FuncType {
            args: vec![
                r_self.lowleveltype().clone(),
                r_roots.lowleveltype().clone(),
            ],
            result: r_result.lowleveltype().clone(),
            _id: Default::default(),
        },
        "error.pin",
        Some("error.pin".to_string()),
    );
    let funcptr_lltype = LowLevelType::Ptr(Box::new(lltype::typeOf(&funcptr)));
    hop.exception_cannot_occur()?;
    let v_func = HighLevelOp::inputconst(&funcptr_lltype, &ConstValue::LLPtr(Box::new(funcptr)))?;
    let mut vlist = vec![Hlvalue::Constant(v_func)];
    vlist.extend(hop.inputargs(vec![
        ConvertedTo::Repr(r_self.as_ref()),
        ConvertedTo::Repr(r_roots.as_ref()),
    ])?);
    Ok(hop.genop("direct_call", vlist, GenopResult::Repr(r_result)))
}

/// RPython `rlib/nonconst.py specialize_call`
/// `EntryNonConstant.specialize_call(self, hop)`:
///
/// ```python
/// def specialize_call(self, hop):
///     hop.exception_cannot_occur()
///     return hop.inputarg(hop.r_result, arg=0)
/// ```
///
/// The whole of `NonConstant` is an annotation-time effect; at the low level
/// the argument is the result.
pub(super) fn rtype_non_constant(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    let r_result = {
        let borrow = hop.r_result.borrow();
        borrow
            .as_ref()
            .ok_or_else(|| TyperError::message("rtype_non_constant: r_result missing".to_string()))?
            .clone()
    };
    hop.exception_cannot_occur()?;
    Ok(Some(hop.inputarg(&r_result, 0)?))
}

/// `rlib/jit.py` `Entry(_about_=record_exact_value).specialize_call`:
///
/// ```python
/// r_common = hop.r_result    # from the union of the two annotations
/// v_inst = hop.inputarg(r_common, arg=0)
/// v_const_inst = hop.inputarg(r_common, arg=1)
/// hop.exception_is_here()
/// return hop.gendirectcall(ll_record_exact_value, v_inst, v_const_inst)
/// ```
pub(super) fn rtype_record_exact_value(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    let r_common = hop.r_result.borrow().clone().ok_or_else(|| {
        TyperError::message("rtype_record_exact_value: r_result missing".to_string())
    })?;
    let v_inst = hop.inputarg(&r_common, 0)?;
    let v_const_inst = hop.inputarg(&r_common, 1)?;
    hop.exception_is_here()?;
    let lltype = r_common.lowleveltype().clone();
    let helper = hop.rtyper.lowlevel_helper_function_with_builder(
        "ll_record_exact_value",
        vec![lltype.clone(), lltype.clone()],
        lltype.clone(),
        move |_rtyper, _args, _result| build_ll_record_exact_value_graph(lltype),
    )?;
    hop.gendirectcall(&helper, vec![v_inst, v_const_inst])
}

/// `rlib/jit.py`:
///
/// ```python
/// def ll_record_exact_value(ll_value, ll_const_value):
///     ll_assert(ll_value == ll_const_value, "record_exact_value called with two different arguments")
///     llop.jit_record_exact_value(lltype.Void, ll_value, ll_const_value)
///     return ll_const_value
/// ```
fn build_ll_record_exact_value_graph(
    lltype: LowLevelType,
) -> Result<crate::flowspace::pygraph::PyGraph, TyperError> {
    use crate::flowspace::model::{
        Block, BlockRefExt, FunctionGraph, GraphFunc, Link, SpaceOperation,
    };
    use crate::translator::rtyper::rtyper::{
        constant_with_lltype, helper_pygraph_from_graph, variable_with_lltype,
    };

    // Two `Void` operands carry no value: their equality is the constant True.
    let eq_op = match &lltype {
        LowLevelType::Void => None,
        lltype => Some(super::rlist::primitive_item_eq_op(lltype)?),
    };
    let is_bool = lltype == LowLevelType::Bool;
    let ll_value = variable_with_lltype("ll_value", lltype.clone());
    let ll_const_value = variable_with_lltype("ll_const_value", lltype.clone());
    let startblock = Block::shared(vec![
        Hlvalue::Variable(ll_value.clone()),
        Hlvalue::Variable(ll_const_value.clone()),
    ]);
    let mut graph = FunctionGraph::with_return_var(
        "ll_record_exact_value".to_string(),
        startblock.clone(),
        Hlvalue::Variable(variable_with_lltype("result", lltype)),
    );
    let void = || Hlvalue::Variable(variable_with_lltype("v", LowLevelType::Void));
    let operands = || {
        vec![
            Hlvalue::Variable(ll_value.clone()),
            Hlvalue::Variable(ll_const_value.clone()),
        ]
    };
    let same = match eq_op {
        Some(eq_op) => {
            let same = Hlvalue::Variable(variable_with_lltype("same", LowLevelType::Bool));
            let mut compared = operands();
            // `BoolRepr.as_int`: `_rtype_compare_template` compares integers.
            if is_bool {
                for operand in &mut compared {
                    let as_int = Hlvalue::Variable(variable_with_lltype("v", LowLevelType::Signed));
                    startblock.borrow_mut().operations.push(SpaceOperation::new(
                        "cast_bool_to_int",
                        vec![operand.clone()],
                        as_int.clone(),
                    ));
                    *operand = as_int;
                }
            }
            startblock.borrow_mut().operations.push(SpaceOperation::new(
                eq_op,
                compared,
                same.clone(),
            ));
            same
        }
        None => constant_with_lltype(ConstValue::Bool(true), LowLevelType::Bool),
    };
    startblock.borrow_mut().operations.extend([
        SpaceOperation::new(
            "debug_assert",
            vec![
                same,
                constant_with_lltype(
                    ConstValue::byte_str("record_exact_value called with two different arguments"),
                    LowLevelType::Void,
                ),
            ],
            void(),
        ),
        SpaceOperation::new("jit_record_exact_value", operands(), void()),
    ]);
    startblock.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(ll_const_value)],
            Some(graph.returnblock.clone()),
            None,
        )
        .into_ref(),
    ]);
    let func = GraphFunc::new(
        "ll_record_exact_value".to_string(),
        Constant::new(ConstValue::Dict(Default::default())),
    );
    graph.func = Some(func.clone());
    Ok(helper_pygraph_from_graph(
        graph,
        vec!["ll_value".to_string(), "ll_const_value".to_string()],
        func,
    ))
}

/// rlib/jit.py `Entry(_about_=hint).specialize_call`:
///
/// ```python
/// v = hop.inputarg(hop.args_r[0], arg=0)
/// c_hint = hop.inputconst(lltype.Void, hints)
/// hop.exception_cannot_occur()
/// return hop.genop('hint', [v, c_hint], resulttype=v.concretetype)
/// ```
fn rtype_hint_with(hop: &HighLevelOp, pairs: &[(&str, bool)]) -> RTypeResult {
    use crate::translator::rtyper::rtyper::GenopResult;

    let r_arg = hop
        .args_r
        .borrow()
        .first()
        .and_then(Clone::clone)
        .ok_or_else(|| TyperError::message("rtype_hint: missing argument repr".to_string()))?;
    let v = hop.inputarg(r_arg.as_ref(), 0)?;
    let result_lltype = match &v {
        Hlvalue::Variable(var) => var.concretetype().ok_or_else(|| {
            TyperError::message("rtype_hint: argument has no concretetype".to_string())
        })?,
        Hlvalue::Constant(c) => c.concretetype.clone().ok_or_else(|| {
            TyperError::message("rtype_hint: argument has no concretetype".to_string())
        })?,
    };
    let mut hints = IndexMap::new();
    for (key, value) in pairs {
        hints.insert(ConstValue::byte_str(*key), ConstValue::Bool(*value));
    }
    let c_hint = Constant::with_concretetype(
        ConstValue::Dict(std::sync::Arc::new(hints)),
        LowLevelType::Void,
    );
    hop.exception_cannot_occur()?;
    Ok(hop.genop(
        "hint",
        vec![v, Hlvalue::Constant(c_hint)],
        GenopResult::LLType(result_lltype),
    ))
}

pub(super) fn rtype_hint_access_directly(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    rtype_hint_with(hop, &[("access_directly", true)])
}

pub(super) fn rtype_hint_fresh_virtualizable(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    rtype_hint_with(
        hop,
        &[("access_directly", true), ("fresh_virtualizable", true)],
    )
}

pub(super) fn rtype_hint_no_access_directly(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    rtype_hint_with(hop, &[("access_directly", false)])
}

pub(super) fn rtype_hint_force_virtualizable(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    rtype_hint_with(hop, &[("force_virtualizable", true)])
}

pub(super) fn rtype_hint_promote(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    rtype_hint_with(hop, &[("promote", true)])
}

pub(super) fn rtype_hint_promote_string(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    rtype_hint_with(hop, &[("promote_string", true)])
}

pub(super) fn rtype_hint_promote_unicode(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    rtype_hint_with(hop, &[("promote_unicode", true)])
}

pub(super) fn rtype_hint_promote_or_string(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    rtype_hint_with(hop, &[("promote", true), ("promote_string", true)])
}

/// Rust source marker for RPython
/// `VirtualizableInstanceRepr.hook_access_field`.
///
/// Upstream emits `jit_force_virtualizable(vinst, cname, flags)`
/// directly. The source marker only names the live frame; this typer
/// appends Void `cname` and flags so the residual matches the 3-arg
/// hook. `jtransform.rewrite_op_jit_force_virtualizable` removes it
/// from looked-inside JIT graphs.
pub(super) fn rtype_jit_force_virtualizable(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    use crate::translator::rtyper::rtyper::GenopResult;

    let r_frame = hop
        .args_r
        .borrow()
        .first()
        .and_then(Clone::clone)
        .ok_or_else(|| {
            TyperError::message("rtype_jit_force_virtualizable: frame repr missing".to_string())
        })?;
    let mut vlist = hop.inputargs(vec![ConvertedTo::Repr(r_frame.as_ref())])?;
    hop.exception_cannot_occur()?;
    // `VirtualizableInstanceRepr.hook_access_field` emits
    // `jit_force_virtualizable(vinst, cname, cflags)`. The source marker
    // only names the live frame; synthesize the Void field name and
    // flags dict so `replace_force_virtualizable_with_call` can read
    // `op.args[-1].value.get('access_directly')` and
    // `rewrite_op_jit_force_virtualizable` can file `vable_flags`.
    vlist.push(Hlvalue::Constant(Constant::with_concretetype(
        ConstValue::byte_str(""),
        LowLevelType::Void,
    )));
    vlist.push(Hlvalue::Constant(Constant::with_concretetype(
        ConstValue::Dict(std::sync::Arc::new(indexmap::IndexMap::new())),
        LowLevelType::Void,
    )));
    // This is a call returning None, not an operation with an impossible
    // result. LowLevelOpList.genop(resulttype=lltype.Void) returns its Void
    // Variable, as ExtLoopHeader.specialize_call does for a source marker.
    // Omitting resulttype returns no Variable and makes translate_hl_to_ll
    // require s_ImpossibleValue instead of the marker's s_None annotation.
    Ok(hop.genop(
        "jit_force_virtualizable",
        vlist,
        GenopResult::LLType(LowLevelType::Void),
    ))
}

/// Rust source marker for RPython `InstanceRepr.hook_setfield`.
///
/// Upstream emits `jit_force_quasi_immutable(vinst, c_fieldname)`
/// during rtyping (`rclass.py`) and never annotates an invalidation
/// body. The source marker is an ordinary call; this typer specializes
/// it to that same llop. `jtransform.rewrite_op_jit_force_quasi_immutable`
/// rewrites the residual in looked-inside JIT graphs.
pub(super) fn rtype_jit_force_quasi_immutable(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    use crate::translator::rtyper::rtyper::GenopResult;

    let r_inst = hop
        .args_r
        .borrow()
        .first()
        .and_then(Clone::clone)
        .ok_or_else(|| {
            TyperError::message(
                "rtype_jit_force_quasi_immutable: instance repr missing".to_string(),
            )
        })?;
    let v_inst = hop.inputarg(&r_inst, 0)?;
    hop.exception_cannot_occur()?;
    // `InstanceRepr.hook_setfield` emits
    // `jit_force_quasi_immutable(vinst, c_fieldname)` with
    // `c_fieldname = inputconst(Void, 'mutate_' + fieldname)`.
    // Arg 1 must be that constant string.
    let fieldname = {
        let args_s = hop.args_s.borrow();
        let s1 = args_s.get(1).ok_or_else(|| {
            TyperError::message(
                "rtype_jit_force_quasi_immutable: field name missing; \
                 rclass.py InstanceRepr.hook_setfield always passes a constant"
                    .to_string(),
            )
        })?;
        let cv = s1.const_().ok_or_else(|| {
            TyperError::message(
                "rtype_jit_force_quasi_immutable: field name is not a constant string; \
                 rclass.py InstanceRepr.hook_setfield always passes a constant"
                    .to_string(),
            )
        })?;
        cv.as_text().map(str::to_string).ok_or_else(|| {
            TyperError::message(
                "rtype_jit_force_quasi_immutable: field name is not a constant string; \
                 rclass.py InstanceRepr.hook_setfield always passes a constant"
                    .to_string(),
            )
        })?
    };
    let c_fieldname = Hlvalue::Constant(Constant::with_concretetype(
        ConstValue::byte_str(fieldname),
        LowLevelType::Void,
    ));
    // hop.genop(resulttype=lltype.Void) returns its Void Variable.
    // `GenopResult::Void` is resulttype=None and returns no Variable,
    // which makes translate_hl_to_ll require s_ImpossibleValue instead
    // of the marker's s_None annotation. `rclass.py hook_setfield`
    // calls `llops.genop(..., resulttype=None)` because it is not a
    // hop specialize_call.
    Ok(hop.genop(
        "jit_force_quasi_immutable",
        vec![v_inst, c_fieldname],
        GenopResult::LLType(LowLevelType::Void),
    ))
}

/// `lloperation.py` `_LLOpEntry.specialize_call`.
///
/// `BuiltinFunctionRepr.rtype_simple_call` has already popped the
/// callable, so hop arg 0 is RESULTTYPE. Remaining args are the llop
/// operands (`hop.args_s[1:]`). The opname is the `SomeBuiltin.methodname`
/// stored on the callable (`ExtRegistryEntry::LLOp`), read back from
/// `spaceop.args[0]` after the pop.
pub(super) fn rtype_llop(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::translator::rtyper::rtyper::GenopResult;

    let opname = llop_opname_from_hop(hop)?;
    if hop.nb_args() < 1 {
        return Err(TyperError::message(format!(
            "rtype_llop {opname}: RESULTTYPE missing"
        )));
    }
    let mut args_v = Vec::new();
    for i in 1..hop.nb_args() {
        let s_arg = hop.args_s.borrow().get(i).cloned().ok_or_else(|| {
            TyperError::message(format!("rtype_llop {opname}: missing args_s[{i}]"))
        })?;
        let r_arg = hop
            .args_r
            .borrow()
            .get(i)
            .cloned()
            .flatten()
            .ok_or_else(|| {
                TyperError::message(format!("rtype_llop {opname}: missing args_r[{i}]"))
            })?;
        if s_arg.is_constant() {
            let cv = s_arg.const_().cloned().ok_or_else(|| {
                TyperError::message(format!(
                    "rtype_llop {opname}: args_s[{i}] is constant without const"
                ))
            })?;
            args_v.push(Hlvalue::Constant(HighLevelOp::inputconst(&r_arg, &cv)?));
        } else {
            args_v.push(hop.inputarg(&r_arg, i)?);
        }
    }
    let canraise = ll_operations()
        .get(opname)
        .map(|op| !op.canraise.is_empty())
        .ok_or_else(|| TyperError::message(format!("rtype_llop {opname}: not in LL_OPERATIONS")))?;
    if canraise {
        hop.exception_is_here()?;
    } else {
        hop.exception_cannot_occur()?;
    }
    let resulttype = hop
        .r_result
        .borrow()
        .as_ref()
        .map(|r| r.lowleveltype().clone());
    match resulttype {
        None | Some(LowLevelType::Void) => {
            let _ = hop.genop(opname, args_v, GenopResult::Void);
            let void_const = HighLevelOp::inputconst(&LowLevelType::Void, &ConstValue::None)?;
            Ok(Some(Hlvalue::Constant(void_const)))
        }
        Some(ll) => Ok(hop.genop(opname, args_v, GenopResult::LLType(ll))),
    }
}

fn llop_opname_from_hop(hop: &HighLevelOp) -> Result<&'static str, TyperError> {
    let callable = hop.spaceop.args.first().ok_or_else(|| {
        TyperError::message("rtype_llop: callable missing from spaceop.args after r_s_popfirstarg")
    })?;
    if let Hlvalue::Constant(c) = callable
        && let Some(ExtRegistryEntry::LLOp { opname }) = extregistry::lookup(&c.value)
    {
        return Ok(opname);
    }
    match hop.rtyper.binding(callable) {
        SomeValue::Builtin(sb) => {
            let name = sb.methodname.ok_or_else(|| {
                TyperError::message("rtype_llop: SomeBuiltin.methodname missing on the callable")
            })?;
            ll_operations()
                .get_key_value(name.as_str())
                .map(|(&key, _)| key)
                .ok_or_else(|| {
                    TyperError::message(format!("rtype_llop: {name} is not in LL_OPERATIONS"))
                })
        }
        other => Err(TyperError::message(format!(
            "rtype_llop: callable is not SomeBuiltin, got {:?}",
            other.tag()
        ))),
    }
}

/// `rlib/jit.py ConditionalCallEntry.specialize_call` for
/// `_jit_conditional_call`.
pub(super) fn rtype_jit_conditional_call(
    hop: &HighLevelOp,
    kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    rtype_conditional_call_entry(hop, kwds_i, false)
}

/// `rlib/jit.py ConditionalCallEntry.specialize_call` for
/// `_jit_conditional_call_value`.
pub(super) fn rtype_jit_conditional_call_value(
    hop: &HighLevelOp,
    kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    rtype_conditional_call_entry(hop, kwds_i, true)
}

/// `ConditionalCallEntry.specialize_call`. `is_value` is
/// `self.instance == _jit_conditional_call_value`.
///
/// ```python
/// if self.instance == _jit_conditional_call:
///     opname = 'jit_conditional_call'
///     COND = lltype.Bool
///     resulttype = None
/// elif self.instance == _jit_conditional_call_value:
///     opname = 'jit_conditional_call_value'
///     COND = hop.r_result
///     resulttype = hop.r_result.lowleveltype
/// args_v = hop.inputargs(COND, lltype.Void, *hop.args_r[2:])
/// args_v[1] = hop.args_r[1].get_concrete_llfn(...)
/// hop.exception_is_here()
/// return hop.genop(opname, args_v, resulttype=resulttype)
/// ```
///
/// Void `genop` uses `GenopResult::LLType(Void)` so
/// `translate_hl_to_ll` keeps a Void Variable for s_None. Flavour
/// `_i` vs `_r` comes from `hop.r_result.lowleveltype`.
fn rtype_conditional_call_entry(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
    is_value: bool,
) -> RTypeResult {
    use crate::translator::rtyper::rpbc::FunctionRepr;
    use crate::translator::rtyper::rtyper::GenopResult;

    if hop.nb_args() < 2 {
        return Err(TyperError::message(
            "ConditionalCallEntry.specialize_call: expected at least condition/value and function",
        ));
    }

    let r_result = hop.r_result.borrow().clone();
    let extra: Vec<Arc<dyn Repr>> = {
        let args_r = hop.args_r.borrow();
        args_r
            .iter()
            .skip(2)
            .map(|r| {
                r.clone().ok_or_else(|| {
                    TyperError::message(
                        "ConditionalCallEntry.specialize_call: missing extra-arg repr",
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?
    };

    let bool_ll = LowLevelType::Bool;
    let void_ll = LowLevelType::Void;
    if is_value && r_result.is_none() {
        return Err(TyperError::message(
            "ConditionalCallEntry.specialize_call: r_result missing",
        ));
    }
    let mut converted: Vec<ConvertedTo<'_>> = Vec::with_capacity(hop.nb_args());
    if is_value {
        converted.push(ConvertedTo::Repr(
            r_result.as_ref().expect("checked is_none").as_ref(),
        ));
    } else {
        converted.push(ConvertedTo::LowLevelType(&bool_ll));
    }
    converted.push(ConvertedTo::LowLevelType(&void_ll));
    for r in &extra {
        converted.push(ConvertedTo::Repr(r.as_ref()));
    }
    let mut args_v = hop.inputargs(converted)?;

    let s_fn = hop.args_s.borrow().get(1).cloned().ok_or_else(|| {
        TyperError::message("ConditionalCallEntry.specialize_call: missing function annotation")
    })?;
    args_v[1] = match s_fn {
        SomeValue::PBC(pbc) => {
            let fn_repr = FunctionRepr::new(&hop.rtyper, pbc.clone())?;
            let rest = hop.args_s.borrow()[2..].to_vec();
            fn_repr.get_concrete_llfn(&pbc, rest, hop.position_key.borrow().clone())?
        }
        SomeValue::Ptr(_) => {
            let r_fn = hop.args_r.borrow().get(1).and_then(Clone::clone);
            if let Some(r_fn) = r_fn {
                hop.inputarg(ConvertedTo::Repr(r_fn.as_ref()), 1)?
            } else {
                hop.args_v.borrow()[1].clone()
            }
        }
        other => {
            return Err(TyperError::message(format!(
                "ConditionalCallEntry.specialize_call: function arg should be SomePBC or SomePtr, got {other:?}"
            )));
        }
    };

    hop.exception_is_here()?;
    if is_value {
        Ok(hop.genop(
            "jit_conditional_call_value",
            args_v,
            GenopResult::LLType(r_result.expect("checked is_none").lowleveltype().clone()),
        ))
    } else {
        Ok(hop.genop(
            "jit_conditional_call",
            args_v,
            GenopResult::LLType(LowLevelType::Void),
        ))
    }
}

/// `BigInt::from(i64) -> BigInt` residual lowering, reached through
/// `BuiltinFunctionRepr.findbltintyper` →
/// `extregistry.lookup(BigInt.from).specialize_call`
/// ([`super::extregistry::ExtRegistryEntry::BigIntFrom`]).
///
/// Mirrors `extfunc.py ExternalFunctionRepr.rtype_simple_call`:
///
/// ```python
/// def rtype_simple_call(self, hop):
///     args_r = [rtyper.getrepr(s_arg) for s_arg in self.s_func.args_s]
///     r_result = rtyper.getrepr(self.s_func.s_result)
///     obj = self.get_funcptr(rtyper, args_r, r_result)
///     hop2 = hop.copy(); hop2.r_s_popfirstarg()
///     vlist = [hop2.inputconst(typeOf(obj), obj)] + hop2.inputargs(*args_r)
///     hop2.exception_is_here()
///     return hop2.genop('direct_call', vlist, r_result)
/// ```
///
/// The callee has already been popped off `hop` by
/// `BuiltinFunctionRepr._call` (`rbuiltin.py
/// rtype_simple_call` → `r_s_popfirstarg`), so `hop.args_r[0]` is the
/// `i64` source repr and `hop.r_result` is the classdef-less
/// `SomeInstance` result repr (root `InstanceRepr`, lltype
/// `Ptr(OBJECT)` — the opaque GcRef `bigint_from` projects to).  The
/// residual funcptr carries the conversion's true `(Signed) -> Ptr(OBJECT)`
/// signature; the result lltype is the opaque pointer, never a scalar.
///
/// `BigInt::from(i64)` is infallible, so `exception_cannot_occur` (vs the
/// generic external's `exception_is_here`): the cold long arm has no
/// exception edge off this conversion.
pub fn rtype_bigint_from(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::translator::rtyper::lltypesystem::lltype::{
        self, FuncType, functionptr_with_external_name,
    };
    use crate::translator::rtyper::rtyper::GenopResult;

    let r_arg = hop
        .args_r
        .borrow()
        .first()
        .cloned()
        .flatten()
        .ok_or_else(|| {
            TyperError::message("rtype_bigint_from: argument repr missing".to_string())
        })?;
    let arg_lltype = r_arg.lowleveltype().clone();
    let r_result =
        hop.r_result.borrow().clone().ok_or_else(|| {
            TyperError::message("rtype_bigint_from: r_result missing".to_string())
        })?;
    let result_lltype = r_result.lowleveltype().clone();

    // extfunc.py `get_funcptr` — `functionptr(FT, name,
    // _external_name=name, _callable=...)`.  `_callable` carries the host
    // callable's qualname (`BigInt.from`) for the llinterp/backend label.
    let funcptr = functionptr_with_external_name(
        FuncType {
            args: vec![arg_lltype],
            result: result_lltype,
            _id: Default::default(),
        },
        "bigint_from",
        Some("BigInt.from".to_string()),
    );
    let funcptr_lltype = LowLevelType::Ptr(Box::new(lltype::typeOf(&funcptr)));

    hop.exception_cannot_occur()?;

    // extfunc.py:62 — `vlist = [hop2.inputconst(typeOf(obj), obj)] +
    // hop2.inputargs(*args_r)`.
    let v_func = HighLevelOp::inputconst(&funcptr_lltype, &ConstValue::LLPtr(Box::new(funcptr)))?;
    let mut vlist = vec![Hlvalue::Constant(v_func)];
    vlist.extend(hop.inputargs(vec![ConvertedTo::Repr(r_arg.as_ref())])?);

    // extfunc.py — `hop2.genop('direct_call', vlist, r_result)`.
    Ok(hop.genop("direct_call", vlist, GenopResult::Repr(r_result)))
}

/// `rlib/longlong2float.py` — `Float2LongLongEntry.specialize_call`:
/// `hop.inputargs(lltype.Float)`, `hop.exception_cannot_occur()`,
/// `return hop.genop("convert_float_bytes_to_longlong", [v_float], SignedLongLong)`.
/// `SignedLongLong = build_number("SignedLongLong", r_longlong)` is
/// `Signed` when `r_longlong is r_int`.
pub fn rtype_float2longlong(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::translator::rtyper::rtyper::GenopResult;

    let vlist = hop.inputargs(vec![ConvertedTo::LowLevelType(&LowLevelType::Float)])?;
    hop.exception_cannot_occur()?;
    Ok(hop.genop(
        "convert_float_bytes_to_longlong",
        vlist,
        GenopResult::LLType(signed_long_long()),
    ))
}

/// `rlib/longlong2float.py` —
/// `LongLong2FloatEntry.specialize_call`.
pub fn rtype_longlong2float(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::translator::rtyper::rtyper::GenopResult;

    let ty = signed_long_long();
    let vlist = hop.inputargs(vec![ConvertedTo::LowLevelType(&ty)])?;
    hop.exception_cannot_occur()?;
    Ok(hop.genop(
        "convert_longlong_bytes_to_float",
        vlist,
        GenopResult::LLType(LowLevelType::Float),
    ))
}

/// `rgc.py` `AddMemoryPressureEntry.specialize_call`:
///
/// ```python
/// def specialize_call(self, hop):
///     v_size = hop.inputarg(lltype.Signed, 0)
///     if len(hop.args_v) == 2:
///         v_obj = hop.inputarg(hop.args_r[1], 1)
///         args = [v_size, v_obj]
///     else:
///         args = [v_size]
///     hop.exception_cannot_occur()
///     return hop.genop('gc_add_memory_pressure', args,
///                      resulttype=lltype.Void)
/// ```
pub(super) fn rtype_add_memory_pressure(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    use crate::translator::rtyper::rtyper::GenopResult;

    let v_size = hop.inputarg(ConvertedTo::LowLevelType(&LowLevelType::Signed), 0)?;
    let mut args = vec![v_size];
    match hop.nb_args() {
        1 => {}
        2 => {
            let r_obj = hop
                .args_r
                .borrow()
                .get(1)
                .cloned()
                .flatten()
                .ok_or_else(|| {
                    TyperError::message(
                        "rtype_add_memory_pressure: object repr missing (rgc.py \
                         AddMemoryPressureEntry.specialize_call hop.args_r[1])"
                            .to_string(),
                    )
                })?;
            args.push(hop.inputarg(&r_obj, 1)?);
        }
        n => {
            return Err(TyperError::message(format!(
                "rtype_add_memory_pressure: expected 1 or 2 args, got {n}"
            )));
        }
    }
    hop.exception_cannot_occur()?;
    // `s_None` annotation: `genop(..., resulttype=lltype.Void)` returns
    // the Void Variable (`AddMemoryPressureEntry.specialize_call`).
    Ok(hop.genop(
        "gc_add_memory_pressure",
        args,
        GenopResult::LLType(LowLevelType::Void),
    ))
}

/// `Box::into_raw(b: Box<T>) -> *mut T` and its inverse `Box::from_raw`.
/// The annotator already returned
/// the payload instance (`box_into_raw`); rtype is identity of that
/// instance (`lltype.malloc` flavor='raw' of a classed T).
pub fn rtype_box_into_raw(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    let r_result =
        hop.r_result.borrow().clone().ok_or_else(|| {
            TyperError::message("rtype_box_into_raw: r_result missing".to_string())
        })?;
    hop.exception_cannot_occur()?;
    let vlist = hop.inputargs(vec![ConvertedTo::Repr(r_result.as_ref())])?;
    Ok(vlist.into_iter().next())
}

/// `lltype::malloc_raw::<T>(value: T) -> *mut T` and `Box::new(value: T)`.
///
/// A struct payload is `rbuiltin.py` `rtype_malloc` with flavor `'raw'`.
///
/// Any other payload (an enum value, a `String`, a list) has no STRUCT whose
/// fields could be stored after a `malloc`. It lowers to a residual
/// `direct_call` carrying THIS callsite's monomorphic `(T-repr) -> Ptr`
/// signature — same shape as [`rtype_bigint_from`] /
/// `extfunc.py ExternalFunctionRepr.rtype_simple_call`. The native function
/// aborts when memory runs out, so that call raises nothing.
pub fn rtype_malloc_raw(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    rtype_raw_alloc_residual(hop, "malloc_raw")
}

/// `<Box<T> as Clone>::clone`: a second raw allocation of the payload the
/// argument points at.
fn rtype_box_clone(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    rtype_raw_alloc_residual(hop, "Box.clone")
}

fn rtype_raw_alloc_residual(hop: &HighLevelOp, name: &str) -> RTypeResult {
    use crate::translator::rtyper::lltypesystem::lltype::{
        self, FuncType, functionptr_with_external_name,
    };
    use crate::translator::rtyper::rtyper::GenopResult;

    let is_struct_value = matches!(
        hop.args_s.borrow().first(),
        Some(SomeValue::Instance(instance))
            if instance.classdef.as_ref().is_some_and(|classdef| {
                classdef.borrow().layout_kind() != crate::front::semantic::LayoutKind::Enum
            })
    );
    if is_struct_value {
        return malloc_and_store_value(
            hop,
            Some(crate::translator::rtyper::rclass::Flavor::Raw),
            false,
        );
    }

    let r_arg = hop
        .args_r
        .borrow()
        .first()
        .cloned()
        .flatten()
        .ok_or_else(|| TyperError::message(format!("{name}: argument repr missing")))?;
    let arg_lltype = r_arg.lowleveltype().clone();
    let r_result = hop
        .r_result
        .borrow()
        .clone()
        .ok_or_else(|| TyperError::message(format!("{name}: r_result missing")))?;
    let result_lltype = r_result.lowleveltype().clone();

    let funcptr = functionptr_with_external_name(
        FuncType {
            args: vec![arg_lltype],
            result: result_lltype,
            _id: Default::default(),
        },
        name,
        Some(name.to_string()),
    );
    let funcptr_lltype = LowLevelType::Ptr(Box::new(lltype::typeOf(&funcptr)));

    hop.exception_cannot_occur()?;

    let v_func = HighLevelOp::inputconst(&funcptr_lltype, &ConstValue::LLPtr(Box::new(funcptr)))?;
    let mut vlist = vec![Hlvalue::Constant(v_func)];
    vlist.extend(hop.inputargs(vec![ConvertedTo::Repr(r_arg.as_ref())])?);

    Ok(hop.genop("direct_call", vlist, GenopResult::Repr(r_result)))
}

/// `lltype::malloc[_typed[_managed]](value: T) -> *mut T`.
fn rtype_malloc_of_value(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    malloc_and_store_value(hop, None, false)
}

/// `lltype::malloc_typed_{stable,young_nonmoving}(value: T) -> *mut T`.
fn rtype_malloc_of_value_nonmovable(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    malloc_and_store_value(hop, None, true)
}

/// `rbuiltin.py` `rtype_malloc`: the `malloc` of STRUCT is the llop that
/// raises `MemoryError`; the stores of the fields follow it. `flavor` is
/// `None` where the class names it.
fn malloc_and_store_value(
    hop: &HighLevelOp,
    flavor: Option<crate::translator::rtyper::rclass::Flavor>,
    nonmovable: bool,
) -> RTypeResult {
    let SomeValue::Instance(instance) = hop.args_s.borrow()[0].clone() else {
        return Err(TyperError::message(
            "rtype_malloc: the value to allocate is not an instance",
        ));
    };
    let classdef = instance
        .classdef
        .ok_or_else(|| TyperError::message("rtype_malloc: unmallocable type"))?;
    let r_value = hop.args_r.borrow()[0]
        .clone()
        .ok_or_else(|| TyperError::message("rtype_malloc: argument repr missing"))?;
    let v_value = hop
        .inputargs(vec![ConvertedTo::Repr(r_value.as_ref())])?
        .remove(0);
    hop.has_implicit_exception("MemoryError");
    hop.exception_is_here()?;
    crate::translator::rtyper::rclass::rtype_new_instance_of_value(
        &hop.rtyper,
        &classdef,
        v_value,
        &mut hop.llops.borrow_mut(),
        flavor,
        nonmovable,
    )
    .map(Some)
}

/// `@typer_for(pyre_object.lltype.malloc_varsize_clear)` — `rbuiltin.py`
/// `rtype_malloc` varsize arm (`lltype.malloc(ARRAY, n, zero=True)`).
///
/// The ARRAY is the `TO` of `hop.r_result.lowleveltype()` (the Rust
/// spelling is `malloc_varsize_clear::<ItemsBlock>(n)`, one Signed arg).
/// Flags are `{flavor: gc, zero: true}`; the llop is `malloc_varsize`.
pub fn rtype_malloc_varsize_clear(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    use crate::translator::rtyper::lltypesystem::lltype::{GcKind, PtrTarget};

    let result_lltype = varsize_malloc_result_lltype(hop, "rtype_malloc_varsize_clear")?;
    let array_type = match &result_lltype {
        LowLevelType::Ptr(ptr) => match &ptr.TO {
            PtrTarget::Array(arr) if arr._gckind == GcKind::Gc => {
                Some(LowLevelType::Array(Box::new(arr.clone())))
            }
            _ => None,
        },
        _ => None,
    }
    .ok_or_else(|| {
        TyperError::message(format!(
            "rtype_malloc_varsize_clear: r_result.lowleveltype must be Ptr(GcArray), got {result_lltype:?}"
        ))
    })?;
    genop_gc_malloc_varsize(hop, array_type, true, result_lltype)
}

/// `@typer_for(pyre_object.lltype.malloc_varsize_str)` — `rbuiltin.py`
/// `rtype_malloc` varsize arm (`lltype.malloc(STR, n)`, `rstr.py`
/// `mallocstr`). Flags are `{flavor: gc}`.
fn rtype_malloc_varsize_str(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::translator::rtyper::lltypesystem::rstr::{STR, STRPTR};

    let result_lltype = varsize_malloc_result_lltype(hop, "rtype_malloc_varsize_str")?;
    if result_lltype != *STRPTR {
        return Err(TyperError::message(format!(
            "rtype_malloc_varsize_str: r_result.lowleveltype must be Ptr(STR), got {result_lltype:?}"
        )));
    }
    genop_gc_malloc_varsize(hop, STR.clone(), false, result_lltype)
}

fn varsize_malloc_result_lltype(hop: &HighLevelOp, name: &str) -> Result<LowLevelType, TyperError> {
    let r_result = hop.r_result.borrow();
    let r_result = r_result
        .as_ref()
        .ok_or_else(|| TyperError::message(format!("{name}: r_result missing")))?;
    Ok(r_result.lowleveltype().clone())
}

/// `rbuiltin.py` `rtype_malloc`: `flags = {'flavor': 'gc'}`, plus
/// `flags['zero'] = True`, and the `malloc_varsize` llop over them.
fn genop_gc_malloc_varsize(
    hop: &HighLevelOp,
    malloc_type: LowLevelType,
    zero: bool,
    result_lltype: LowLevelType,
) -> RTypeResult {
    use crate::flowspace::model::Hlvalue;
    use crate::translator::rtyper::rmodel::lowlevel_type_const;
    use crate::translator::rtyper::rtyper::GenopResult;

    let mut flags_map = IndexMap::new();
    flags_map.insert(
        ConstValue::ByteStr(b"flavor".to_vec()),
        ConstValue::ByteStr(b"gc".to_vec()),
    );
    if zero {
        flags_map.insert(
            ConstValue::ByteStr(b"zero".to_vec()),
            ConstValue::Bool(true),
        );
    }
    let cflags = HighLevelOp::inputconst(
        &LowLevelType::Void,
        &ConstValue::Dict(std::sync::Arc::new(flags_map)),
    )?;

    let v_n = hop.inputarg(ConvertedTo::LowLevelType(&LowLevelType::Signed), 0)?;
    let vlist = vec![
        lowlevel_type_const(malloc_type),
        Hlvalue::Constant(cflags),
        v_n,
    ];

    hop.has_implicit_exception("MemoryError");
    hop.exception_is_here()?;
    Ok(hop.genop("malloc_varsize", vlist, GenopResult::LLType(result_lltype)))
}

/// `@typer_for(majit_gc.header.alloc_varsize_with_gc_header)`.
fn rtype_alloc_varsize_gc_header_reclaimable(
    hop: &HighLevelOp,
    kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    rtype_alloc_varsize_gc_header(hop, kwds_i, "alloc_varsize_with_gc_header")
}

/// `@typer_for(majit_gc.header.alloc_varsize_with_gc_header_zeroed)`.
fn rtype_alloc_varsize_gc_header_reclaimable_zeroed(
    hop: &HighLevelOp,
    kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    rtype_alloc_varsize_gc_header(hop, kwds_i, "alloc_varsize_with_gc_header_zeroed")
}

/// `@typer_for(majit_gc.header.alloc_varsize_with_gc_header_immortal)`.
fn rtype_alloc_varsize_gc_header_immortal(
    hop: &HighLevelOp,
    kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    rtype_alloc_varsize_gc_header(hop, kwds_i, "alloc_varsize_with_gc_header_immortal")
}

/// `@typer_for(majit_gc.header.alloc_varsize_with_gc_header_immortal_zeroed)`.
fn rtype_alloc_varsize_gc_header_immortal_zeroed(
    hop: &HighLevelOp,
    kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    rtype_alloc_varsize_gc_header(hop, kwds_i, "alloc_varsize_with_gc_header_immortal_zeroed")
}

/// Residual `direct_call` for the varsize header allocators
/// (`malloc_varsize` + `init_gc_object_immortal`). Two positional
/// arguments (`payload_size`, `type_id`); result is `llmemory.GCREF`
/// (`history.py` `getkind` `'ref'`). Allocation failure returns null
/// rather than raising, so `exception_cannot_occur`.
fn rtype_alloc_varsize_gc_header(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
    external_name: &str,
) -> RTypeResult {
    use crate::translator::rtyper::lltypesystem::lltype::{
        self, FuncType, GCREF, functionptr_with_external_name,
    };
    use crate::translator::rtyper::rtyper::GenopResult;

    if hop.nb_args() != 2 {
        return Err(TyperError::message(format!(
            "{external_name}: expected 2 arguments, got {}",
            hop.nb_args()
        )));
    }
    let r_size = arg_repr(hop, 0)?;
    let r_tid = arg_repr(hop, 1)?;
    let result_lltype = GCREF.clone();
    let funcptr = functionptr_with_external_name(
        FuncType {
            args: vec![r_size.lowleveltype().clone(), r_tid.lowleveltype().clone()],
            result: result_lltype.clone(),
            _id: Default::default(),
        },
        external_name,
        Some(external_name.to_string()),
    );
    let funcptr_lltype = LowLevelType::Ptr(Box::new(lltype::typeOf(&funcptr)));

    hop.exception_cannot_occur()?;

    let v_func = HighLevelOp::inputconst(&funcptr_lltype, &ConstValue::LLPtr(Box::new(funcptr)))?;
    let mut vlist = vec![Hlvalue::Constant(v_func)];
    vlist.extend(hop.inputargs(vec![
        ConvertedTo::Repr(r_size.as_ref()),
        ConvertedTo::Repr(r_tid.as_ref()),
    ])?);

    Ok(hop.genop("direct_call", vlist, GenopResult::LLType(result_lltype)))
}

/// `@typer_for(majit_gc.header.dealloc_varsize_with_gc_header)` — void
/// residual `direct_call`, like `std.alloc.dealloc`.
fn rtype_dealloc_varsize_gc_header(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    use crate::translator::rtyper::lltypesystem::lltype::{
        self, FuncType, functionptr_with_external_name,
    };
    use crate::translator::rtyper::rtyper::GenopResult;

    if hop.nb_args() != 2 {
        return Err(TyperError::message(format!(
            "dealloc_varsize_with_gc_header: expected 2 arguments, got {}",
            hop.nb_args()
        )));
    }
    let r_payload = arg_repr(hop, 0)?;
    let r_size = arg_repr(hop, 1)?;
    let funcptr = functionptr_with_external_name(
        FuncType {
            args: vec![
                r_payload.lowleveltype().clone(),
                r_size.lowleveltype().clone(),
            ],
            result: LowLevelType::Void,
            _id: Default::default(),
        },
        "dealloc_varsize_with_gc_header",
        Some("dealloc_varsize_with_gc_header".to_string()),
    );
    let funcptr_lltype = LowLevelType::Ptr(Box::new(lltype::typeOf(&funcptr)));

    hop.exception_cannot_occur()?;

    let v_func = HighLevelOp::inputconst(&funcptr_lltype, &ConstValue::LLPtr(Box::new(funcptr)))?;
    let mut vlist = vec![Hlvalue::Constant(v_func)];
    vlist.extend(hop.inputargs(vec![
        ConvertedTo::Repr(r_payload.as_ref()),
        ConvertedTo::Repr(r_size.as_ref()),
    ])?);
    let _ = hop.genop("direct_call", vlist, GenopResult::Void);
    let void_const = HighLevelOp::inputconst(&LowLevelType::Void, &ConstValue::None)?;
    Ok(Some(Hlvalue::Constant(void_const)))
}

/// Residual `direct_call` for `std::alloc::alloc` / `alloc_zeroed`.
/// `ann_malloc` annotates the result as `SomePtr`; `hop.r_result` is
/// therefore `PtrRepr` (`CCHARP`), not `llmemory.Address`.
fn rtype_std_alloc(hop: &HighLevelOp, kwds_i: &HashMap<String, usize>) -> RTypeResult {
    rtype_std_alloc_raw(hop, kwds_i, "alloc")
}

fn rtype_std_alloc_zeroed(hop: &HighLevelOp, kwds_i: &HashMap<String, usize>) -> RTypeResult {
    rtype_std_alloc_raw(hop, kwds_i, "alloc_zeroed")
}

fn rtype_std_alloc_raw(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
    external_name: &str,
) -> RTypeResult {
    use crate::translator::rtyper::lltypesystem::lltype::{
        self, FuncType, functionptr_with_external_name,
    };
    use crate::translator::rtyper::rtyper::GenopResult;

    let r_arg = hop
        .args_r
        .borrow()
        .first()
        .cloned()
        .flatten()
        .ok_or_else(|| {
            TyperError::message(format!("rtype_{external_name}: argument repr missing"))
        })?;
    let arg_lltype = r_arg.lowleveltype().clone();
    let r_result =
        hop.r_result.borrow().clone().ok_or_else(|| {
            TyperError::message(format!("rtype_{external_name}: r_result missing"))
        })?;
    let result_lltype = r_result.lowleveltype().clone();

    let funcptr = functionptr_with_external_name(
        FuncType {
            args: vec![arg_lltype],
            result: result_lltype,
            _id: Default::default(),
        },
        external_name,
        Some(format!("std.alloc.{external_name}")),
    );
    let funcptr_lltype = LowLevelType::Ptr(Box::new(lltype::typeOf(&funcptr)));

    hop.exception_cannot_occur()?;

    let v_func = HighLevelOp::inputconst(&funcptr_lltype, &ConstValue::LLPtr(Box::new(funcptr)))?;
    let mut vlist = vec![Hlvalue::Constant(v_func)];
    vlist.extend(hop.inputargs(vec![ConvertedTo::Repr(r_arg.as_ref())])?);

    Ok(hop.genop("direct_call", vlist, GenopResult::Repr(r_result)))
}

/// `std::slice::from_raw_parts{,_mut}(p, n)` — the data word is `p`.
/// `EntryNonConstant.specialize_call` (`rlib/nonconst.py`) identity:
/// `hop.inputarg(hop.r_result, arg=0)`. The length is a window
/// companion or a residual consumer's operand, not this result.
fn rtype_from_raw_parts(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    let r_result = {
        let borrow = hop.r_result.borrow();
        borrow
            .as_ref()
            .ok_or_else(|| {
                TyperError::message("rtype_from_raw_parts: r_result missing".to_string())
            })?
            .clone()
    };
    hop.exception_cannot_occur()?;
    Ok(Some(hop.inputarg(&r_result, 0)?))
}

/// RPython `@typer_for(hasattr) def rtype_builtin_hasattr(hop)`
/// (rbuiltin.py).
///
/// ```python
/// @typer_for(hasattr)
/// def rtype_builtin_hasattr(hop):
///     hop.exception_cannot_occur()
///     if hop.s_result.is_constant():
///         return hop.inputconst(lltype.Bool, hop.s_result.const)
///     raise TyperError("hasattr is only suported on a constant")
/// ```
pub fn rtype_builtin_hasattr(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::annotator::model::SomeObjectTrait;
    use crate::flowspace::model::Hlvalue;

    hop.exception_cannot_occur()?;
    let const_val = {
        let s_result_borrow = hop.s_result.borrow();
        let s = s_result_borrow.as_ref().ok_or_else(|| {
            TyperError::message("rtype_builtin_hasattr: s_result missing".to_string())
        })?;
        if !s.is_constant() {
            return Err(TyperError::message(
                "hasattr is only suported on a constant".to_string(),
            ));
        }
        s.const_().cloned().ok_or_else(|| {
            TyperError::message(
                "rtype_builtin_hasattr: is_constant() true but const_() None".to_string(),
            )
        })?
    };
    let c = HighLevelOp::inputconst(&LowLevelType::Bool, &const_val)?;
    Ok(Some(Hlvalue::Constant(c)))
}

/// RPython `@typer_for(reversed) def rtype_builtin_reversed(hop)`
/// (rbuiltin.py).
///
/// ```python
/// def rtype_builtin_reversed(hop):
///     hop.exception_cannot_occur()
///     return hop.r_result.newiter(hop)
/// ```
pub fn rtype_builtin_reversed(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    hop.exception_cannot_occur()?;
    let r_result = hop
        .r_result
        .borrow()
        .clone()
        .ok_or_else(|| TyperError::message("rtype_builtin_reversed: r_result missing"))?;
    r_result.newiter(hop)
}

/// `utf8iter(s)` — the front's `__majit_utf8iter` spelling of
/// `Utf8StringIterator(s)` (`rutf8.py`).  Same shape as
/// `rtype_builtin_reversed`: the result repr's `newiter` mallocs the
/// iterator from the string operand.
pub fn rtype_builtin_utf8iter(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    hop.exception_cannot_occur()?;
    let r_result = hop
        .r_result
        .borrow()
        .clone()
        .ok_or_else(|| TyperError::message("rtype_builtin_utf8iter: r_result missing"))?;
    r_result.newiter(hop)
}

/// `unichr_as_utf8(code)` — the front's `__majit_unichr_as_utf8` spelling
/// of `rutf8.unichr_as_utf8(code, allow_surrogates=True)`.  The helper
/// graph encodes 1–4 UTF-8 bytes; `code > 0x10FFFF` raises
/// `rutf8.OutOfRange`.
pub fn rtype_builtin_unichr_as_utf8(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    use crate::translator::rtyper::lltypesystem::rstr::{
        STRPTR, build_ll_unichr_as_utf8_helper_graph,
    };

    let vlist = hop.inputargs(vec![ConvertedTo::LowLevelType(&LowLevelType::Signed)])?;
    hop.exception_is_here()?;
    let helper = hop.rtyper.lowlevel_helper_function_with_builder(
        "ll_unichr_as_utf8".to_string(),
        vec![LowLevelType::Signed],
        STRPTR.clone(),
        move |rtyper, _args, _result| {
            build_ll_unichr_as_utf8_helper_graph(rtyper, "ll_unichr_as_utf8")
        },
    )?;
    hop.gendirectcall(&helper, vlist)
}

/// `get_raw_address_of_string(s)` — the front's
/// `__majit_get_raw_address_of_string` spelling of
/// `rffi.py get_raw_address_of_string`.  The `string` argument is a
/// SomeString converted by `rstr.string_repr`.  Returns `CCHARP`.
pub fn rtype_builtin_get_raw_address_of_string(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    use crate::translator::rtyper::lltypesystem::rffi::{
        CCHARP, build_ll_get_raw_address_of_string_helper_graph,
    };
    use crate::translator::rtyper::lltypesystem::rstr::STRPTR;
    use crate::translator::rtyper::rstr::string_repr;

    let r_str = string_repr();
    let vlist = hop.inputargs(vec![ConvertedTo::Repr(r_str.as_ref())])?;
    hop.exception_cannot_occur()?;
    let helper = hop.rtyper.lowlevel_helper_function_with_builder(
        "ll_get_raw_address_of_string".to_string(),
        vec![STRPTR.clone()],
        (*CCHARP).clone(),
        move |_rtyper, _args, _result| {
            build_ll_get_raw_address_of_string_helper_graph("ll_get_raw_address_of_string")
        },
    )?;
    hop.gendirectcall(&helper, vlist)
}

/// `charp2str(cp)` — the front's `__majit_charp2str` spelling of
/// `rffi.py charp2str`. The `cp` argument is `CCHARP`. Returns `STR`.
pub fn rtype_builtin_charp2str(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::translator::rtyper::lltypesystem::rffi::{CCHARP, build_ll_charp2str_helper_graph};
    use crate::translator::rtyper::lltypesystem::rstr::STRPTR;
    use crate::translator::rtyper::rmodel::PtrRepr;

    let LowLevelType::Ptr(ccharp) = (*CCHARP).clone() else {
        return Err(TyperError::message("CCHARP is not a Ptr"));
    };
    let r_cp: Arc<dyn Repr> = Arc::new(PtrRepr::new(*ccharp));
    let vlist = hop.inputargs(vec![ConvertedTo::Repr(r_cp.as_ref())])?;
    hop.exception_is_here()?;
    let helper = hop.rtyper.lowlevel_helper_function_with_builder(
        "ll_charp2str".to_string(),
        vec![(*CCHARP).clone()],
        STRPTR.clone(),
        move |_rtyper, _args, _result| build_ll_charp2str_helper_graph("ll_charp2str"),
    )?;
    hop.gendirectcall(&helper, vlist)
}

/// `charpsize2str(cp, size)` — the front's `__majit_charpsize2str`
/// spelling of `rffi.py charpsize2str`. Returns `STR`.
pub fn rtype_builtin_charpsize2str(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    use crate::translator::rtyper::lltypesystem::rffi::{
        CCHARP, build_ll_charpsize2str_helper_graph,
    };
    use crate::translator::rtyper::lltypesystem::rstr::STRPTR;
    use crate::translator::rtyper::rmodel::PtrRepr;

    let LowLevelType::Ptr(ccharp) = (*CCHARP).clone() else {
        return Err(TyperError::message("CCHARP is not a Ptr"));
    };
    let r_cp: Arc<dyn Repr> = Arc::new(PtrRepr::new(*ccharp));
    let vlist = hop.inputargs(vec![
        ConvertedTo::Repr(r_cp.as_ref()),
        ConvertedTo::LowLevelType(&LowLevelType::Signed),
    ])?;
    hop.exception_is_here()?;
    let helper = hop.rtyper.lowlevel_helper_function_with_builder(
        "ll_charpsize2str".to_string(),
        vec![(*CCHARP).clone(), LowLevelType::Signed],
        STRPTR.clone(),
        move |_rtyper, _args, _result| build_ll_charpsize2str_helper_graph("ll_charpsize2str"),
    )?;
    hop.gendirectcall(&helper, vlist)
}

/// `nonmoving_raw_ptr_for_resizable_list(lst)` — the front's
/// `__majit_nonmoving_raw_ptr_for_resizable_list` spelling of
/// `rgc.nonmoving_raw_ptr_for_resizable_list`.
///
/// `ListRepr` (`Ptr(GcStruct "list" {length, items})`) reads `getfield("items")`
/// and advances past its GC array header (`ITEMS_BLOCK_ITEMS_OFFSET` or
/// `TYPED_ITEMS_BLOCK_ITEMS_OFFSET`) so `OptHeap` / `OptVirtualize` see the
/// real GC field read. Native header pointers (`FixedSizeListRepr`,
/// `RustVecRepr`, `PtrRepr`) keep `ll_vec_as_ptr(cast_ptr_to_int(header))`.
pub fn rtype_builtin_nonmoving_raw_ptr_for_resizable_list(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    use crate::translator::rtyper::lltypesystem::lltype::PtrTarget;
    use crate::translator::rtyper::lltypesystem::rffi::CCHARP;
    use crate::translator::rtyper::rint::signed_repr;
    use crate::translator::rtyper::rrustvec::{
        genop_helper_call, pair_rustvec_integer_convert_from_to,
    };
    use crate::translator::rtyper::rtyper::{GenopResult, void_field_const};

    let r_list = arg_repr(hop, 0)?;
    let list_ll = r_list.lowleveltype().clone();
    if r_list.repr_class_id() == ReprClassId::ListRepr {
        let LowLevelType::Ptr(ptr) = &list_ll else {
            return Err(TyperError::message(format!(
                "nonmoving_raw_ptr_for_resizable_list: ListRepr has non-Ptr lowleveltype {list_ll:?}"
            )));
        };
        let PtrTarget::Struct(list_struct) = &ptr.TO else {
            return Err(TyperError::message(format!(
                "nonmoving_raw_ptr_for_resizable_list: ListRepr target is not a Struct: {:?}",
                ptr.TO
            )));
        };
        let items_ll = list_struct._flds.get("items").cloned().ok_or_else(|| {
            TyperError::message(
                "nonmoving_raw_ptr_for_resizable_list: ListRepr struct lacks 'items' field",
            )
        })?;
        let base_off = match &items_ll {
            LowLevelType::Ptr(items_ptr) => match &items_ptr.TO {
                PtrTarget::Array(arr)
                    if matches!(
                        arr.OF,
                        LowLevelType::Signed | LowLevelType::Unsigned | LowLevelType::Float
                    ) =>
                {
                    8_i64
                }
                _ => crate::layout::target_word_size() as i64,
            },
            _ => crate::layout::target_word_size() as i64,
        };
        let v_list = hop.inputarg(&r_list, 0)?;
        hop.exception_cannot_occur()?;
        let v_items_arr = hop
            .genop(
                "getfield",
                vec![v_list, void_field_const("items")],
                GenopResult::LLType(items_ll),
            )
            .ok_or_else(|| {
                TyperError::message("nonmoving_raw_ptr_for_resizable_list: getfield returned void")
            })?;
        let v_arr_addr = hop
            .genop(
                "cast_ptr_to_int",
                vec![v_items_arr],
                GenopResult::LLType(LowLevelType::Signed),
            )
            .ok_or_else(|| {
                TyperError::message(
                    "nonmoving_raw_ptr_for_resizable_list: cast_ptr_to_int returned void",
                )
            })?;
        let v_data_addr = hop
            .genop(
                "int_add",
                vec![
                    v_arr_addr,
                    Hlvalue::Constant(Constant::with_concretetype(
                        ConstValue::Int(base_off),
                        LowLevelType::Signed,
                    )),
                ],
                GenopResult::LLType(LowLevelType::Signed),
            )
            .ok_or_else(|| {
                TyperError::message("nonmoving_raw_ptr_for_resizable_list: int_add returned void")
            })?;
        return Ok(hop.genop(
            "cast_int_to_ptr",
            vec![v_data_addr],
            GenopResult::LLType((*CCHARP).clone()),
        ));
    }
    if !matches!(list_ll, LowLevelType::Ptr(_)) {
        return Err(TyperError::message(format!(
            "nonmoving_raw_ptr_for_resizable_list: list repr lowleveltype {:?} has no raw header word",
            list_ll
        )));
    }
    let v_list = hop.inputarg(&r_list, 0)?;
    hop.exception_cannot_occur()?;
    let r_int = signed_repr();
    let v_header = {
        let mut llops = hop.llops.borrow_mut();
        pair_rustvec_integer_convert_from_to(r_list.as_ref(), r_int.as_ref(), &v_list, &mut llops)?
            .ok_or_else(|| {
                TyperError::message(
                    "nonmoving_raw_ptr_for_resizable_list: header word conversion failed",
                )
            })?
    };
    let v_items = genop_helper_call(
        hop,
        "majit_rlib::lltypesystem::rvec::ll_vec_as_ptr",
        vec![v_header],
        vec![LowLevelType::Signed],
        LowLevelType::Signed,
    )?
    .ok_or_else(|| {
        TyperError::message("nonmoving_raw_ptr_for_resizable_list: ll_vec_as_ptr returned void")
    })?;
    Ok(hop.genop(
        "cast_int_to_ptr",
        vec![v_items],
        GenopResult::LLType((*CCHARP).clone()),
    ))
}

/// The receiver of an exception `__init__` hop, as `InstanceRepr`.
///
/// `genop` refuses a raw `args_v` entry, so the self value is the
/// `inputarg` identity conversion.
fn hop_instance_self(
    hop: &HighLevelOp,
    what: &str,
) -> Result<
    (
        std::sync::Arc<crate::translator::rtyper::rclass::InstanceRepr>,
        Hlvalue,
    ),
    TyperError,
> {
    use crate::translator::rtyper::rclass::InstanceRepr;
    use crate::translator::rtyper::rtyper::ConvertedTo;

    if hop.nb_args() == 0 {
        return Err(TyperError::message(format!("{what}: missing self")));
    }
    let r_any = hop.args_r.borrow()[0]
        .clone()
        .ok_or_else(|| TyperError::message(format!("{what}: missing self repr")))?;
    let raw = std::sync::Arc::into_raw(r_any);
    if unsafe { (*raw).type_id() } != std::any::TypeId::of::<InstanceRepr>() {
        let _ = unsafe { std::sync::Arc::from_raw(raw) };
        return Err(TyperError::message(format!(
            "{what}: self is not an InstanceRepr"
        )));
    }
    let r_self = unsafe { std::sync::Arc::from_raw(raw as *const () as *const InstanceRepr) };
    let v_self = hop.inputarg(ConvertedTo::Repr(r_self.as_ref()), 0)?;
    Ok((r_self, v_self))
}

/// RPython `@typer_for(EnvironmentError.__init__) def
/// rtype_EnvironmentError__init__(hop)` (rbuiltin.py).
///
/// ```python
/// hop.exception_cannot_occur()
/// v_self = hop.args_v[0]
/// r_self = hop.args_r[0]
/// if hop.nb_args <= 2:
///     v_errno = hop.inputconst(lltype.Signed, 0)
///     if hop.nb_args == 2:
///         v_strerror = hop.inputarg(rstr.string_repr, arg=1)
///         r_self.setfield(v_self, 'strerror', v_strerror, hop.llops)
/// else:
///     v_errno = hop.inputarg(lltype.Signed, arg=1)
///     v_strerror = hop.inputarg(rstr.string_repr, arg=2)
///     r_self.setfield(v_self, 'strerror', v_strerror, hop.llops)
///     if hop.nb_args >= 4:
///         v_filename = hop.inputarg(rstr.string_repr, arg=3)
///         r_self.setfield(v_self, 'filename', v_filename, hop.llops)
/// r_self.setfield(v_self, 'errno', v_errno, hop.llops)
/// ```
#[allow(non_snake_case)]
pub fn rtype_EnvironmentError__init__(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    use crate::translator::rtyper::rstr::string_repr;
    use crate::translator::rtyper::rtyper::ConvertedTo;

    hop.exception_cannot_occur()?;
    let (r_self, v_self) = hop_instance_self(hop, "rtype_EnvironmentError__init__")?;
    let nb = hop.nb_args();
    let signed = LowLevelType::Signed;
    let (v_errno, v_strerror, v_filename) = if nb <= 2 {
        let v_errno = Hlvalue::Constant(HighLevelOp::inputconst(&signed, &ConstValue::Int(0))?);
        let v_strerror = if nb == 2 {
            let r_str = string_repr();
            Some(hop.inputarg(ConvertedTo::Repr(r_str.as_ref()), 1)?)
        } else {
            None
        };
        (v_errno, v_strerror, None)
    } else {
        let r_str = string_repr();
        let v_errno = hop.inputarg(ConvertedTo::from(&signed), 1)?;
        let v_strerror = hop.inputarg(ConvertedTo::Repr(r_str.as_ref()), 2)?;
        let v_filename = if nb >= 4 {
            Some(hop.inputarg(ConvertedTo::Repr(r_str.as_ref()), 3)?)
        } else {
            None
        };
        (v_errno, Some(v_strerror), v_filename)
    };
    let flags = crate::translator::rtyper::rclass::Flags::new();
    let mut llops = hop.llops.borrow_mut();
    if let Some(v_strerror) = v_strerror {
        r_self.setfield(
            v_self.clone(),
            "strerror",
            v_strerror,
            &mut llops,
            false,
            &flags,
        )?;
    }
    if let Some(v_filename) = v_filename {
        r_self.setfield(
            v_self.clone(),
            "filename",
            v_filename,
            &mut llops,
            false,
            &flags,
        )?;
    }
    r_self.setfield(v_self, "errno", v_errno, &mut llops, false, &flags)?;
    Ok(None)
}

/// RPython conditional `@typer_for(WindowsError.__init__) def
/// rtype_WindowsError__init__(hop)` (rbuiltin.py).
///
/// ```python
/// hop.exception_cannot_occur()
/// if hop.nb_args == 2:
///     raise TyperError("WindowsError() should not be called with "
///                      "a single argument")
/// if hop.nb_args >= 3:
///     v_self = hop.args_v[0]
///     r_self = hop.args_r[0]
///     v_error = hop.inputarg(lltype.Signed, arg=1)
///     r_self.setfield(v_self, 'winerror', v_error, hop.llops)
/// ```
#[allow(non_snake_case)]
pub fn rtype_WindowsError__init__(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    use crate::translator::rtyper::rtyper::ConvertedTo;

    hop.exception_cannot_occur()?;
    if hop.nb_args() == 2 {
        return Err(TyperError::message(
            "WindowsError() should not be called with a single argument",
        ));
    }
    if hop.nb_args() >= 3 {
        let (r_self, v_self) = hop_instance_self(hop, "rtype_WindowsError__init__")?;
        let signed = LowLevelType::Signed;
        let v_error = hop.inputarg(ConvertedTo::from(&signed), 1)?;
        let flags = crate::translator::rtyper::rclass::Flags::new();
        let mut llops = hop.llops.borrow_mut();
        r_self.setfield(v_self, "winerror", v_error, &mut llops, false, &flags)?;
    }
    Ok(None)
}

/// Pack a live `Repr` into `ConstValue::Repr`.
#[cfg(test)]
pub(crate) fn repr_const(
    repr: Arc<dyn crate::translator::rtyper::rmodel::Repr>,
) -> crate::flowspace::model::ConstValue {
    crate::flowspace::model::ConstValue::Repr(crate::flowspace::model::ReprConst::new(repr))
}

/// Inverse of [`repr_const`]. Clones the live `Arc`.
pub(crate) fn repr_from_const(
    value: &crate::flowspace::model::ConstValue,
) -> Option<Arc<dyn crate::translator::rtyper::rmodel::Repr>> {
    let crate::flowspace::model::ConstValue::Repr(repr) = value else {
        return None;
    };
    Some(repr.as_repr())
}

/// RPython `def rtype_hlinvoke(hop)` (rbuiltin.py).
pub fn rtype_hlinvoke(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::annotator::model::SomeValue;
    use crate::flowspace::argument::CallShape;

    let (_repr, s_repr) = hop.r_s_popfirstarg();
    let Some(const_value) = s_repr.const_() else {
        return Err(TyperError::message(
            "hlinvoke expects a constant repr as first argument",
        ));
    };
    let r_callable = repr_from_const(const_value)
        .ok_or_else(|| TyperError::message("hlinvoke expects a constant repr as first argument"))?;
    // `Repr.get_r_implfunc` returns the implementation function and how
    // many implicit arguments its signature carries. A method repr returns
    // a different function repr; a function repr returns itself.
    let (r_func, nimplicitarg) = r_callable.get_r_implfunc()?;
    let s_callable = r_callable
        .get_s_callable()
        .ok_or_else(|| TyperError::message("hlinvoke callable has no s_callable"))?;
    let nargs = hop.args_s.borrow().len();
    if nargs == 0 {
        return Err(TyperError::message("hlinvoke: missing callable argument"));
    }
    let nbargs = nargs - 1 + nimplicitarg;
    let shape = CallShape {
        shape_cnt: nbargs,
        shape_keys: Vec::new(),
        shape_star: false,
    };
    let s_sigs = r_func.get_s_signatures(&shape)?;
    if s_sigs.len() != 1 {
        return Err(TyperError::message(format!(
            "cannot hlinvoke callable {} with not uniform annotations: {s_sigs:?}",
            r_callable.repr_string()
        )));
    }
    let (sig_args, s_ret) = s_sigs[0].clone();
    let mut rinputs = Vec::with_capacity(sig_args.len());
    for s_obj in &sig_args {
        rinputs.push(hop.rtyper.getrepr(s_obj)?);
    }
    let rresult = hop.rtyper.getrepr(&s_ret)?;
    let sig_args = sig_args[nimplicitarg..].to_vec();
    let rinputs = rinputs.split_off(nimplicitarg);
    let mut new_args_r = vec![Some(Arc::clone(&r_callable))];
    for r_input in rinputs {
        new_args_r.push(Some(r_input));
    }
    {
        let hop_args_r = hop.args_r.borrow();
        for (i, r_new) in new_args_r.iter().enumerate() {
            let left = hop_args_r
                .get(i)
                .and_then(|r| r.as_ref())
                .map(|r| r.lowleveltype().clone());
            let right = r_new.as_ref().map(|r| r.lowleveltype().clone());
            assert!(
                left == right,
                "hlinvoke arg {i} lowleveltype {left:?} != {right:?}"
            );
        }
    }
    *hop.args_r.borrow_mut() = new_args_r;
    let mut new_args_s = vec![SomeValue::PBC(s_callable.clone())];
    new_args_s.extend(sig_args);
    *hop.args_s.borrow_mut() = new_args_s;
    *hop.s_result.borrow_mut() = Some(s_ret.clone());
    {
        let current = hop.r_result.borrow();
        let current_ll = current.as_ref().map(|r| r.lowleveltype().clone());
        assert!(
            current_ll.as_ref() == Some(rresult.lowleveltype()),
            "hlinvoke r_result lowleveltype {current_ll:?} != {:?}",
            rresult.lowleveltype()
        );
    }
    *hop.r_result.borrow_mut() = Some(rresult);
    hop.dispatch()
}

/// RPython `@typer_for(llmemory.offsetof) def rtype_offsetof(hop)`
/// (rbuiltin.py).
///
/// ```python
/// @typer_for(llmemory.offsetof)
/// def rtype_offsetof(hop):
///     TYPE, field = hop.inputargs(lltype.Void, lltype.Void)
///     hop.exception_cannot_occur()
///     return hop.inputconst(lltype.Signed,
///                           llmemory.offsetof(TYPE.value, field.value))
/// ```
///
/// `offsetof(TYPE, field)` is `FieldOffset(TYPE, field)` — a `Signed`
/// symbolic constant whose concrete byte value is resolved only at code
/// emission (`Signed._contains_value` accepts `AddressOffset`).
#[allow(non_snake_case)]
pub fn rtype_offsetof(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::translator::rtyper::lltypesystem::llmemory;

    let args = hop.inputargs(vec![
        ConvertedTo::LowLevelType(&LowLevelType::Void),
        ConvertedTo::LowLevelType(&LowLevelType::Void),
    ])?;
    hop.exception_cannot_occur()?;
    // `TYPE.value` — the struct lltype carried on the first Void constant.
    let Hlvalue::Constant(Constant {
        value: ConstValue::LowLevelType(TYPE),
        ..
    }) = &args[0]
    else {
        return Err(TyperError::message(
            "rtype_offsetof: first argument is not a constant TYPE",
        ));
    };
    // `field.value` — the field name carried on the second Void constant.
    let Hlvalue::Constant(Constant {
        value: ConstValue::ByteStr(field),
        ..
    }) = &args[1]
    else {
        return Err(TyperError::message(
            "rtype_offsetof: second argument is not a constant field name",
        ));
    };
    let field = String::from_utf8_lossy(field);
    let offset = llmemory::offsetof(TYPE, &field).map_err(TyperError::message)?;
    let c = HighLevelOp::inputconst(&LowLevelType::Signed, &ConstValue::address_offset(offset))?;
    Ok(Some(Hlvalue::Constant(c)))
}

/// RPython `@typer_for(objectmodel.instantiate) def rtype_instantiate`
/// (rbuiltin.py).
///
/// ```python
/// @typer_for(objectmodel.instantiate)
/// def rtype_instantiate(hop, i_nonmovable=None):
///     hop.exception_cannot_occur()
///     s_class = hop.args_s[0]
///     assert isinstance(s_class, annmodel.SomePBC)
///     v_nonmovable, = parse_kwds(hop, (i_nonmovable, None))
///     nonmovable = (i_nonmovable is not None and v_nonmovable.value)
///     if len(s_class.descriptions) != 1:
///         # instantiate() on a variable class
///         if nonmovable:
///             raise TyperError("instantiate(x, nonmovable=True) cannot be used "
///                              "if x is not a constant class")
///         vtypeptr, = hop.inputargs(rclass.get_type_repr(hop.rtyper))
///         r_class = hop.args_r[0]
///         return r_class._instantiate_runtime_class(hop, vtypeptr,
///                                                   hop.r_result.lowleveltype)
///     classdef = s_class.any_description().getuniqueclassdef()
///     return rclass.rtype_new_instance(hop.rtyper, classdef, hop.llops,
///                                      nonmovable=nonmovable)
/// ```
pub fn rtype_instantiate(hop: &HighLevelOp, kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::annotator::description::DescEntry;
    use crate::flowspace::model::Hlvalue;

    hop.exception_cannot_occur()?;
    let s_class = hop.args_s.borrow()[0].clone();
    let SomeValue::PBC(s_class) = s_class else {
        return Err(TyperError::message(
            "rtype_instantiate: the class argument is not a SomePBC",
        ));
    };
    let i_nonmovable = kwds_i.get("i_nonmovable").copied();
    let kw = parse_kwds(hop, &[(i_nonmovable, None)])?;
    let nonmovable = i_nonmovable.is_some()
        && matches!(
            kw.into_iter().next().flatten(),
            Some(Hlvalue::Constant(Constant {
                value: ConstValue::Bool(true),
                ..
            }))
        );
    if s_class.descriptions.len() != 1 {
        if nonmovable {
            return Err(TyperError::message(
                "instantiate(x, nonmovable=True) cannot be used if x is not a constant class",
            ));
        }
        let r_type = crate::translator::rtyper::rclass::get_type_repr(&hop.rtyper)?;
        let args = hop.inputargs(vec![ConvertedTo::Repr(r_type.as_ref())])?;
        let vtypeptr = args
            .into_iter()
            .next()
            .ok_or_else(|| TyperError::message("rtype_instantiate: missing type pointer"))?;
        let r_any = hop
            .args_r
            .borrow()
            .first()
            .cloned()
            .flatten()
            .ok_or_else(|| TyperError::message("rtype_instantiate: missing class repr"))?;
        let raw = std::sync::Arc::into_raw(r_any);
        if unsafe { (*raw).type_id() }
            != std::any::TypeId::of::<crate::translator::rtyper::rpbc::ClassesPBCRepr>()
        {
            let _ = unsafe { std::sync::Arc::from_raw(raw) };
            return Err(TyperError::message(
                "rtype_instantiate: class repr is not a ClassesPBCRepr",
            ));
        }
        let r_class = unsafe {
            std::sync::Arc::from_raw(
                raw as *const () as *const crate::translator::rtyper::rpbc::ClassesPBCRepr,
            )
        };
        let r_instance = hop
            .r_result
            .borrow()
            .as_ref()
            .ok_or_else(|| TyperError::message("rtype_instantiate: r_result missing"))?
            .lowleveltype()
            .clone();
        let v = r_class._instantiate_runtime_class(hop, vtypeptr, &r_instance)?;
        return Ok(Some(v));
    }
    let Some(DescEntry::Class(classdesc)) = s_class.any_description() else {
        return Err(TyperError::message(
            "rtype_instantiate: the class argument's description is not a ClassDesc",
        ));
    };
    let classdef = crate::annotator::classdesc::ClassDesc::getuniqueclassdef(classdesc)
        .map_err(|e| TyperError::message(e.to_string()))?;
    if let Some(v_raw) = rtype_instantiate_raw_malloc(hop) {
        return Ok(Some(v_raw));
    }
    let mut llops = hop.llops.borrow_mut();
    let v_instance = crate::translator::rtyper::rclass::rtype_new_instance(
        &hop.rtyper,
        Some(&classdef),
        &mut llops,
        None,
        nonmovable,
    )?;
    Ok(Some(v_instance))
}

/// `lltype.malloc(T, flavor='raw')` when instantiate annotated as
/// `SomePtr` of a Raw struct (`robjmodel_instantiate` of a
/// `raw_word_owner`). `hop.r_result` already carries that intern.
fn rtype_instantiate_raw_malloc(hop: &HighLevelOp) -> Option<Hlvalue> {
    use crate::flowspace::model::{ConstValue, Constant, Hlvalue};
    use crate::translator::rtyper::lltypesystem::lltype::{GcKind, LowLevelType, PtrTarget};
    use crate::translator::rtyper::rtyper::GenopResult;

    let lltype = hop.r_result.borrow().as_ref()?.lowleveltype().clone();
    let LowLevelType::Ptr(ptr) = &lltype else {
        return None;
    };
    let PtrTarget::Struct(st) = &ptr.TO else {
        return None;
    };
    if st._gckind != GcKind::Raw {
        return None;
    }
    let container = LowLevelType::Struct(Box::new(st.clone()));
    let ctype = Constant::with_concretetype(
        ConstValue::LowLevelType(Box::new(container)),
        LowLevelType::Void,
    );
    let mut flags_map = IndexMap::new();
    flags_map.insert(
        ConstValue::ByteStr(b"flavor".to_vec()),
        ConstValue::ByteStr(b"raw".to_vec()),
    );
    let cflags = HighLevelOp::inputconst(
        &LowLevelType::Void,
        &ConstValue::Dict(std::sync::Arc::new(flags_map)),
    )
    .ok()?;
    hop.genop(
        "malloc",
        vec![Hlvalue::Constant(ctype), Hlvalue::Constant(cflags)],
        GenopResult::LLType(lltype),
    )
}

/// RPython `@typer_for(OrderedDict)`, `objectmodel.r_dict`, and
/// `objectmodel.r_ordereddict` `def rtype_dict_constructor(...)`
/// (rbuiltin.py).
///
/// `i_force_non_null` and `i_simple_hash_eq` are ignored: when they
/// matter they have already been applied to `hop.r_result`.
pub fn rtype_dict_constructor(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::flowspace::model::{ConstValue, Hlvalue};
    use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
    use crate::translator::rtyper::lltypesystem::rordereddict::OrderedDictRepr;
    use crate::translator::rtyper::rtyper::GenopResult;

    hop.exception_cannot_occur()?;
    let r_result = hop
        .r_result
        .borrow()
        .clone()
        .ok_or_else(|| TyperError::message("rtype_dict_constructor: r_result missing"))?;
    let any_r: &dyn std::any::Any = r_result.as_ref();
    let r_dict = any_r.downcast_ref::<OrderedDictRepr>().ok_or_else(|| {
        TyperError::message("rtype_dict_constructor: hop.r_result is not an OrderedDictRepr")
    })?;
    let v_result = r_dict.ll_newdict(hop)?;
    if r_dict.base.custom_eq_hash {
        let (r_eqfn, r_hashfn) = r_dict.base.custom_eq_hash_repr.as_ref().ok_or_else(|| {
            TyperError::message("rtype_dict_constructor: custom_eq_hash reprs missing")
        })?;
        let v_eqfn = hop.inputarg(ConvertedTo::Repr(r_eqfn.as_ref()), 0)?;
        let v_hashfn = hop.inputarg(ConvertedTo::Repr(r_hashfn.as_ref()), 1)?;
        let v_dict = v_result.clone().ok_or_else(|| {
            TyperError::message("rtype_dict_constructor: ll_newdict returned no value")
        })?;
        if !matches!(r_eqfn.lowleveltype(), LowLevelType::Void) {
            let cname =
                HighLevelOp::inputconst(&LowLevelType::Void, &ConstValue::byte_str("fnkeyeq"))?;
            hop.genop(
                "setfield",
                vec![v_dict.clone(), Hlvalue::Constant(cname), v_eqfn],
                GenopResult::Void,
            );
        }
        if !matches!(r_hashfn.lowleveltype(), LowLevelType::Void) {
            let cname =
                HighLevelOp::inputconst(&LowLevelType::Void, &ConstValue::byte_str("fnkeyhash"))?;
            hop.genop(
                "setfield",
                vec![v_dict, Hlvalue::Constant(cname), v_hashfn],
                GenopResult::Void,
            );
        }
    }
    Ok(v_result)
}

/// RPython `@typer_for(lltype.identityhash) def rtype_identity_hash(hop)`
/// (rbuiltin.py).
///
/// ```python
/// @typer_for(lltype.identityhash)
/// def rtype_identity_hash(hop):
///     vlist = hop.inputargs(hop.args_r[0])
///     hop.exception_cannot_occur()
///     return hop.genop('gc_identityhash', vlist, resulttype=lltype.Signed)
/// ```
pub fn rtype_identity_hash(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::translator::rtyper::rtyper::GenopResult;

    let r_arg = arg_repr(hop, 0)?;
    let vlist = hop.inputargs(vec![ConvertedTo::Repr(r_arg.as_ref())])?;
    hop.exception_cannot_occur()?;
    Ok(hop.genop(
        "gc_identityhash",
        vlist,
        GenopResult::LLType(LowLevelType::Signed),
    ))
}

/// RPython `@typer_for(lltype.runtime_type_info) def rtype_runtime_type_info(hop)`
/// (rbuiltin.py).
///
/// ```python
/// @typer_for(lltype.runtime_type_info)
/// def rtype_runtime_type_info(hop):
///     assert isinstance(hop.args_r[0], rptr.PtrRepr)
///     vlist = hop.inputargs(hop.args_r[0])
///     hop.exception_cannot_occur()
///     return hop.genop('runtime_type_info', vlist,
///                      resulttype=hop.r_result.lowleveltype)
/// ```
///
pub fn rtype_runtime_type_info(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::translator::rtyper::rtyper::GenopResult;

    let r_arg = arg_repr(hop, 0)?;
    // upstream `assert isinstance(hop.args_r[0], rptr.PtrRepr)`
    if !matches!(r_arg.repr_class_id(), ReprClassId::PtrRepr) {
        return Err(TyperError::message(format!(
            "rtype_runtime_type_info: hop.args_r[0] must be PtrRepr, got {:?}",
            r_arg.repr_class_id()
        )));
    }
    let vlist = hop.inputargs(vec![ConvertedTo::Repr(r_arg.as_ref())])?;
    hop.exception_cannot_occur()?;
    let lltype = {
        let r_result_borrow = hop.r_result.borrow();
        r_result_borrow
            .as_ref()
            .ok_or_else(|| {
                TyperError::message("rtype_runtime_type_info: r_result missing".to_string())
            })?
            .lowleveltype()
            .clone()
    };
    Ok(hop.genop("runtime_type_info", vlist, GenopResult::LLType(lltype)))
}

/// RPython `@typer_for(lltype.cast_pointer) def rtype_cast_pointer(hop)`
/// (rbuiltin.py).
///
/// ```python
/// @typer_for(lltype.cast_pointer)
/// def rtype_cast_pointer(hop):
///     assert hop.args_s[0].is_constant()
///     assert isinstance(hop.args_r[1], rptr.PtrRepr)
///     v_type, v_input = hop.inputargs(lltype.Void, hop.args_r[1])
///     hop.exception_cannot_occur()
///     return hop.genop('cast_pointer', [v_input],
///                      resulttype=hop.r_result.lowleveltype)
/// ```
///
pub fn rtype_cast_pointer(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::annotator::model::SomeObjectTrait;
    use crate::translator::rtyper::rtyper::GenopResult;

    // upstream `assert hop.args_s[0].is_constant()`
    {
        let args_s = hop.args_s.borrow();
        let s0 = args_s.first().ok_or_else(|| {
            TyperError::message("rtype_cast_pointer: hop.args_s[0] missing".to_string())
        })?;
        if !s0.is_constant() {
            return Err(TyperError::message(
                "rtype_cast_pointer: hop.args_s[0] must be a constant".to_string(),
            ));
        }
    }
    let r_arg1 = arg_repr(hop, 1)?;
    // Upstream accepts pointer reprs. Typed host aggregates lift to an
    // instance or exact-record repr and emit the same cast_pointer op.
    if !matches!(
        r_arg1.repr_class_id(),
        ReprClassId::PtrRepr | ReprClassId::InstanceRepr | ReprClassId::RecordRepr
    ) {
        return Err(TyperError::message(format!(
            "rtype_cast_pointer: pointer-shaped repr required, got {:?}",
            r_arg1.repr_class_id()
        )));
    }
    let vlist = hop.inputargs(vec![
        ConvertedTo::LowLevelType(&LowLevelType::Void),
        ConvertedTo::Repr(r_arg1.as_ref()),
    ])?;
    hop.exception_cannot_occur()?;
    let v_input = vlist
        .into_iter()
        .nth(1)
        .ok_or_else(|| TyperError::message("rtype_cast_pointer: missing v_input".to_string()))?;
    let lltype = {
        let r_result_borrow = hop.r_result.borrow();
        r_result_borrow
            .as_ref()
            .ok_or_else(|| TyperError::message("rtype_cast_pointer: r_result missing".to_string()))?
            .lowleveltype()
            .clone()
    };
    Ok(hop.genop("cast_pointer", vec![v_input], GenopResult::LLType(lltype)))
}

/// `CastObjectToPtrEntry.specialize_call` (`annlowlevel.py`) for the
/// one-arg `cast_instance_to_base_ptr` form. `BuiltinFunctionRepr`
/// has already popped the callable, so `hop.args_r[0]` is the
/// instance. `NoneRepr` is `lltype.nullptr(PTR.TO)`; any other
/// argument is `cast_pointer` onto `hop.r_result`.
pub fn rtype_cast_instance_to_base_ptr(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    use crate::translator::rtyper::rtyper::GenopResult;

    hop.exception_cannot_occur()?;
    let r_arg = arg_repr(hop, 0)?;
    let lltype = {
        let r_result_borrow = hop.r_result.borrow();
        r_result_borrow
            .as_ref()
            .ok_or_else(|| {
                TyperError::message("rtype_cast_instance_to_base_ptr: r_result missing".to_string())
            })?
            .lowleveltype()
            .clone()
    };
    if r_arg.repr_class_id() == ReprClassId::NoneRepr {
        let LowLevelType::Ptr(ptr) = &lltype else {
            return Err(TyperError::message(format!(
                "rtype_cast_instance_to_base_ptr: result is not a Ptr, got {lltype:?}"
            )));
        };
        return Ok(Some(Hlvalue::Constant(Constant::with_concretetype(
            ConstValue::LLPtr(Box::new(ptr._defl())),
            lltype,
        ))));
    }
    if !matches!(r_arg.lowleveltype(), LowLevelType::Ptr(_)) {
        return Err(TyperError::message(format!(
            "rtype_cast_instance_to_base_ptr: argument lowleveltype is not a Ptr, got {:?}",
            r_arg.lowleveltype()
        )));
    }
    let v_arg = hop.inputarg(r_arg.as_ref(), 0)?;
    Ok(hop.genop("cast_pointer", vec![v_arg], GenopResult::LLType(lltype)))
}

/// `HLStrEntry.specialize_call` (`annlowlevel.py`): `exception_cannot_occur`
/// then `same_as` of `hop.inputargs(*hop.args_r)` onto
/// `hop.r_result.lowleveltype`. Both reprs are `Ptr(STR)`, or `Ptr(UNICODE)`
/// for `hlunicode`.
pub fn rtype_hlstr(hop: &HighLevelOp, kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::translator::rtyper::rtyper::GenopResult;

    takes_only_hop("specialize_call", kwds_i)?;
    hop.exception_cannot_occur()?;
    let r_arg = arg_repr(hop, 0)?;
    let lltype = {
        let r_result_borrow = hop.r_result.borrow();
        r_result_borrow
            .as_ref()
            .ok_or_else(|| TyperError::message("rtype_hlstr: r_result missing".to_string()))?
            .lowleveltype()
            .clone()
    };
    if r_arg.lowleveltype() != &lltype {
        return Err(TyperError::message(format!(
            "rtype_hlstr: argument lowleveltype {:?} != result {lltype:?}",
            r_arg.lowleveltype()
        )));
    }
    let mut vlist = hop.inputargs_source_reprs()?;
    if vlist.len() != 1 {
        return Err(TyperError::message(format!(
            "rtype_hlstr: expected one argument, got {}",
            vlist.len()
        )));
    }
    let v_ll_str = vlist.remove(0);
    Ok(hop.genop("same_as", vec![v_ll_str], GenopResult::LLType(lltype)))
}

/// `LLStrEntry.specialize_call` (`annlowlevel.py`): `exception_cannot_occur`
/// then `same_as` of `hop.inputarg(string_repr, 0)` onto
/// `hop.r_result.lowleveltype`. Both reprs are `Ptr(STR)`.
pub fn rtype_llstr(hop: &HighLevelOp, kwds_i: &HashMap<String, usize>) -> RTypeResult {
    takes_only_hop("specialize_call", kwds_i)?;
    rtype_llstr_entry(hop, crate::translator::rtyper::rstr::string_repr().as_ref())
}

/// `LLStrEntry.specialize_call` (`annlowlevel.py`) of `llunicode`, which
/// reads its argument through `unicode_repr`.
pub fn rtype_llunicode(hop: &HighLevelOp, kwds_i: &HashMap<String, usize>) -> RTypeResult {
    takes_only_hop("specialize_call", kwds_i)?;
    rtype_llstr_entry(
        hop,
        crate::translator::rtyper::rstr::unicode_repr().as_ref(),
    )
}

/// `BaseEntry.specialize_call` (`rlib/rstring.py`):
/// `hop.r_result.rtyper_new(hop)`.
pub(crate) fn rtype_builder_entry(
    hop: &HighLevelOp,
    kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    takes_only_hop("specialize_call", kwds_i)?;
    crate::translator::rtyper::lltypesystem::rbuilder::rtype_newstringbuilder(hop)
}

fn rtype_llstr_entry(hop: &HighLevelOp, r_str: &dyn Repr) -> RTypeResult {
    use crate::translator::rtyper::rtyper::GenopResult;

    hop.exception_cannot_occur()?;
    // `inputarg` of a `None` argument is `r_str.convert_const(None)`, a null
    // string pointer.
    if arg_repr(hop, 0)?.repr_class_id() == ReprClassId::NoneRepr {
        return Ok(Some(Hlvalue::Constant(
            r_str.convert_const(&ConstValue::None)?,
        )));
    }
    let v_ll_str = hop.inputarg(r_str, 0)?;
    let lltype = {
        let r_result_borrow = hop.r_result.borrow();
        r_result_borrow
            .as_ref()
            .ok_or_else(|| TyperError::message("rtype_llstr: r_result missing".to_string()))?
            .lowleveltype()
            .clone()
    };
    Ok(hop.genop("same_as", vec![v_ll_str], GenopResult::LLType(lltype)))
}

/// RPython `_cast_to_Signed` table (rbuiltin.py) — opname that
/// converts a primitive `t` value to lltype.Signed. `None` means
/// "already Signed, no-op". Returns `None` outright for primitives
/// that have no Signed counterpart.
fn cast_to_signed_opname(t: &LowLevelType) -> Option<Option<&'static str>> {
    match t {
        LowLevelType::Signed => Some(None),
        LowLevelType::Bool => Some(Some("cast_bool_to_int")),
        LowLevelType::Char => Some(Some("cast_char_to_int")),
        LowLevelType::UniChar => Some(Some("cast_unichar_to_int")),
        LowLevelType::Float => Some(Some("cast_float_to_int")),
        LowLevelType::Unsigned => Some(Some("cast_uint_to_int")),
        LowLevelType::SignedLongLong => Some(Some("truncate_longlong_to_int")),
        _ => None,
    }
}

/// RPython `_cast_from_Signed` table (rbuiltin.py) — opname
/// that converts an lltype.Signed value to primitive `t`. `None` means
/// "already Signed, no-op". Returns `None` outright for primitives
/// without a Signed source path.
fn cast_from_signed_opname(t: &LowLevelType) -> Option<Option<&'static str>> {
    match t {
        LowLevelType::Signed => Some(None),
        LowLevelType::Char => Some(Some("cast_int_to_char")),
        LowLevelType::UniChar => Some(Some("cast_int_to_unichar")),
        LowLevelType::Float => Some(Some("cast_int_to_float")),
        LowLevelType::Unsigned => Some(Some("cast_int_to_uint")),
        LowLevelType::SignedLongLong => Some(Some("cast_int_to_longlong")),
        _ => None,
    }
}

/// RPython `gen_cast(llops, TGT, v_value)` (rbuiltin.py).
/// Primitive → primitive arm routes through `Signed` using the
/// `_cast_to_Signed` + `_cast_from_Signed` tables. The Ptr↔Ptr,
/// Ptr↔Address, and Address↔Primitive arms upstream require lltype
/// machinery (`isinstance(TGT.TO, lltype.OpaqueType)`,
/// `cast_adr_to_int`) whose Rust ports are not yet on every call path;
/// each falls through to a fail-loud `TyperError` carrying the type
/// pair so a future port can flip the arm without retrofitting the
/// surface.
pub fn gen_cast(
    llops: &mut crate::translator::rtyper::rtyper::LowLevelOpList,
    tgt: &LowLevelType,
    v_value: Hlvalue,
) -> Result<Hlvalue, TyperError> {
    use crate::translator::rtyper::rtyper::GenopResult;
    let orig = hlvalue_concretetype_for_gen_cast(&v_value)?;
    // upstream `if ORIG == TGT: return v_value`
    if &orig == tgt {
        return Ok(v_value);
    }
    // upstream `if isinstance(TGT, Primitive) and isinstance(ORIG,
    // Primitive)` — primitive→primitive routes via Signed.
    if let (Some(to_signed), Some(from_signed)) =
        (cast_to_signed_opname(&orig), cast_from_signed_opname(tgt))
    {
        let mut current = v_value;
        if let Some(op) = to_signed {
            current = llops
                .genop(op, vec![current], GenopResult::LLType(LowLevelType::Signed))
                .map(Hlvalue::Variable)
                .ok_or_else(|| {
                    TyperError::message(format!("gen_cast: {op} unexpectedly returned void"))
                })?;
        }
        if let Some(op) = from_signed {
            current = llops
                .genop(op, vec![current], GenopResult::LLType(tgt.clone()))
                .map(Hlvalue::Variable)
                .ok_or_else(|| {
                    TyperError::message(format!("gen_cast: {op} unexpectedly returned void"))
                })?;
        }
        return Ok(current);
    }
    // rbuiltin.py:512 `elif ORIG is Signed and TGT is Bool`
    if matches!(&orig, LowLevelType::Signed) && matches!(tgt, LowLevelType::Bool) {
        return llops
            .genop(
                "int_is_true",
                vec![v_value],
                GenopResult::LLType(LowLevelType::Bool),
            )
            .map(Hlvalue::Variable)
            .ok_or_else(|| TyperError::message("gen_cast: int_is_true returned void".to_string()));
    }
    // rbuiltin.py:515 `else: return llops.genop('cast_primitive', ...)`
    // Both ORIG and TGT are primitives but not in the tables above.
    if orig.is_primitive() && tgt.is_primitive() {
        return llops
            .genop(
                "cast_primitive",
                vec![v_value],
                GenopResult::LLType(tgt.clone()),
            )
            .map(Hlvalue::Variable)
            .ok_or_else(|| {
                TyperError::message("gen_cast: cast_primitive returned void".to_string())
            });
    }
    // upstream `elif isinstance(TGT, lltype.Ptr): ...`
    if let LowLevelType::Ptr(tgt_ptr) = tgt {
        use crate::translator::rtyper::lltypesystem::lltype::PtrTarget;
        // Ptr->Ptr: cast_opaque_ptr when either side targets OpaqueType,
        // otherwise cast_pointer.
        if let LowLevelType::Ptr(orig_ptr) = &orig {
            let opname = if matches!(tgt_ptr.TO, PtrTarget::Opaque(_))
                || matches!(orig_ptr.TO, PtrTarget::Opaque(_))
            {
                "cast_opaque_ptr"
            } else {
                "cast_pointer"
            };
            return llops
                .genop(opname, vec![v_value], GenopResult::LLType(tgt.clone()))
                .map(Hlvalue::Variable)
                .ok_or_else(|| TyperError::message(format!("gen_cast: {opname} returned void")));
        }
        // Address->Ptr (`elif ORIG == llmemory.Address`).
        if matches!(&orig, LowLevelType::Address) {
            return llops
                .genop(
                    "cast_adr_to_ptr",
                    vec![v_value],
                    GenopResult::LLType(tgt.clone()),
                )
                .map(Hlvalue::Variable)
                .ok_or_else(|| {
                    TyperError::message("gen_cast: cast_adr_to_ptr returned void".to_string())
                });
        }
        // rbuiltin.py:524-527 Primitive->Ptr: cast through Signed, then cast_int_to_ptr.
        if orig.is_primitive() {
            let v_signed = gen_cast(llops, &LowLevelType::Signed, v_value)?;
            return llops
                .genop(
                    "cast_int_to_ptr",
                    vec![v_signed],
                    GenopResult::LLType(tgt.clone()),
                )
                .map(Hlvalue::Variable)
                .ok_or_else(|| {
                    TyperError::message("gen_cast: cast_int_to_ptr returned void".to_string())
                });
        }
    }
    // upstream `elif TGT == llmemory.Address and isinstance(ORIG, lltype.Ptr)`
    if matches!(tgt, LowLevelType::Address) && matches!(&orig, LowLevelType::Ptr(_)) {
        return llops
            .genop(
                "cast_ptr_to_adr",
                vec![v_value],
                GenopResult::LLType(tgt.clone()),
            )
            .map(Hlvalue::Variable)
            .ok_or_else(|| {
                TyperError::message("gen_cast: cast_ptr_to_adr returned void".to_string())
            });
    }
    // rbuiltin.py:528-539 `elif isinstance(TGT, Primitive):`
    // Ptr->Primitive and Address->Primitive route through Signed.
    if tgt.is_primitive() {
        if matches!(&orig, LowLevelType::Ptr(_)) {
            let v_signed = llops
                .genop(
                    "cast_ptr_to_int",
                    vec![v_value],
                    GenopResult::LLType(LowLevelType::Signed),
                )
                .map(Hlvalue::Variable)
                .ok_or_else(|| {
                    TyperError::message("gen_cast: cast_ptr_to_int returned void".to_string())
                })?;
            return gen_cast(llops, tgt, v_signed);
        }
        if matches!(&orig, LowLevelType::Address) {
            let v_signed = llops
                .genop(
                    "cast_adr_to_int",
                    vec![v_value],
                    GenopResult::LLType(LowLevelType::Signed),
                )
                .map(Hlvalue::Variable)
                .ok_or_else(|| {
                    TyperError::message("gen_cast: cast_adr_to_int returned void".to_string())
                })?;
            return gen_cast(llops, tgt, v_signed);
        }
    }
    Err(TyperError::message(format!(
        "gen_cast: don't know how to cast from {orig:?} to {tgt:?}"
    )))
}

/// `Hlvalue` concretetype extractor for [`gen_cast`]. Fails loud if
/// either Variable or Constant lacks a concretetype, matching
/// upstream's `v_value.concretetype` direct access semantics
/// (`rbuiltin.py`).
pub(crate) fn hlvalue_concretetype_for_gen_cast(
    value: &Hlvalue,
) -> Result<LowLevelType, TyperError> {
    match value {
        Hlvalue::Variable(v) => v.concretetype().ok_or_else(|| {
            TyperError::message("gen_cast: source Variable missing concretetype".to_string())
        }),
        Hlvalue::Constant(c) => c.concretetype.clone().ok_or_else(|| {
            TyperError::message("gen_cast: source Constant missing concretetype".to_string())
        }),
    }
}

/// RPython `@typer_for(lltype.cast_primitive) def rtype_cast_primitive(hop)`
/// (rbuiltin.py).
///
/// ```python
/// @typer_for(lltype.cast_primitive)
/// def rtype_cast_primitive(hop):
///     assert hop.args_s[0].is_constant()
///     TGT = hop.args_s[0].const
///     v_type, v_value = hop.inputargs(lltype.Void, hop.args_r[1])
///     hop.exception_cannot_occur()
///     return gen_cast(hop.llops, TGT, v_value)
/// ```
pub fn rtype_cast_primitive(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::annotator::model::SomeObjectTrait;

    {
        let args_s = hop.args_s.borrow();
        let s0 = args_s.first().ok_or_else(|| {
            TyperError::message("rtype_cast_primitive: hop.args_s[0] missing".to_string())
        })?;
        if !s0.is_constant() {
            return Err(TyperError::message(
                "rtype_cast_primitive: hop.args_s[0] must be a constant".to_string(),
            ));
        }
    }
    let r_arg1 = arg_repr(hop, 1)?;
    let vlist = hop.inputargs(vec![
        ConvertedTo::LowLevelType(&LowLevelType::Void),
        ConvertedTo::Repr(r_arg1.as_ref()),
    ])?;
    hop.exception_cannot_occur()?;
    let v_value = vlist
        .into_iter()
        .nth(1)
        .ok_or_else(|| TyperError::message("rtype_cast_primitive: missing v_value".to_string()))?;
    // rbuiltin.py `TGT = hop.args_s[0].const`
    let tgt = {
        let args_s = hop.args_s.borrow();
        let s0 = args_s.first().ok_or_else(|| {
            TyperError::message("rtype_cast_primitive: hop.args_s[0] missing".to_string())
        })?;
        let cv = s0.const_().ok_or_else(|| {
            TyperError::message("rtype_cast_primitive: hop.args_s[0] not constant".to_string())
        })?;
        match cv {
            ConstValue::LowLevelType(t) => Ok((**t).clone()),
            _ => Err(TyperError::message(
                "rtype_cast_primitive: TGT not a LowLevelType constant".to_string(),
            )),
        }?
    };
    let result = {
        let mut llops = hop.llops.borrow_mut();
        gen_cast(&mut llops, &tgt, v_value)?
    };
    Ok(Some(result))
}

/// RPython `@typer_for(llmemory.cast_ptr_to_adr) def rtype_cast_ptr_to_adr(hop)`
/// (rbuiltin.py).
///
/// ```python
/// @typer_for(llmemory.cast_ptr_to_adr)
/// def rtype_cast_ptr_to_adr(hop):
///     vlist = hop.inputargs(hop.args_r[0])
///     assert isinstance(vlist[0].concretetype, lltype.Ptr)
///     hop.exception_cannot_occur()
///     return hop.genop('cast_ptr_to_adr', vlist,
///                      resulttype=llmemory.Address)
/// ```
///
pub fn rtype_cast_ptr_to_adr(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::flowspace::model::Hlvalue;
    use crate::translator::rtyper::rtyper::GenopResult;

    let r_arg0 = arg_repr(hop, 0)?;
    let vlist = hop.inputargs(vec![ConvertedTo::Repr(r_arg0.as_ref())])?;
    // upstream `assert isinstance(vlist[0].concretetype, lltype.Ptr)`
    {
        let v0 = vlist.first().ok_or_else(|| {
            TyperError::message("rtype_cast_ptr_to_adr: inputargs returned empty list".to_string())
        })?;
        let concrete = match v0 {
            Hlvalue::Variable(var) => var.concretetype(),
            Hlvalue::Constant(c) => c.concretetype.clone(),
        };
        if !matches!(concrete, Some(LowLevelType::Ptr(_))) {
            return Err(TyperError::message(format!(
                "rtype_cast_ptr_to_adr: vlist[0].concretetype must be Ptr(...), got {concrete:?}"
            )));
        }
    }
    hop.exception_cannot_occur()?;
    Ok(hop.genop(
        "cast_ptr_to_adr",
        vlist,
        GenopResult::LLType(LowLevelType::Address),
    ))
}

/// RPython `@typer_for(getattr(object.__init__, 'im_func', object.__init__))`
/// `def rtype_object__init__(hop)` (rbuiltin.py).
///
/// ```python
/// @typer_for(getattr(object.__init__, 'im_func', object.__init__))
/// def rtype_object__init__(hop):
///     hop.exception_cannot_occur()
/// ```
///
/// Trivial body — only declares the call cannot raise; implicit None
/// return.  Upstream's `getattr(..., 'im_func', ...)` unwraps the
/// Python-2 bound-method `__init__` descriptor; pyre uses a single
/// `"object.__init__"` qualname key in HOST_ENV instead.
#[allow(non_snake_case)]
pub fn rtype_object__init__(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    hop.exception_cannot_occur()?;
    Ok(None)
}

/// RPython `@typer_for(llmemory.cast_int_to_adr) def rtype_cast_int_to_adr(hop)`
/// (rbuiltin.py).
///
/// ```python
/// @typer_for(llmemory.cast_int_to_adr)
/// def rtype_cast_int_to_adr(hop):
///     v_input, = hop.inputargs(lltype.Signed)
///     hop.exception_cannot_occur()
///     return hop.genop('cast_int_to_adr', [v_input],
///                      resulttype=llmemory.Address)
/// ```
pub fn rtype_cast_int_to_adr(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::translator::rtyper::rtyper::GenopResult;

    let vlist = hop.inputargs(vec![ConvertedTo::LowLevelType(&LowLevelType::Signed)])?;
    hop.exception_cannot_occur()?;
    Ok(hop.genop(
        "cast_int_to_adr",
        vlist,
        GenopResult::LLType(LowLevelType::Address),
    ))
}

/// rbuiltin.py:659-665
pub fn rtype_cast_adr_to_ptr(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::translator::rtyper::pairtype::ReprClassId;
    use crate::translator::rtyper::rtyper::GenopResult;

    let r0 = arg_repr(hop, 0)?;
    // rbuiltin.py rtype_cast_adr_to_ptr `assert isinstance(hop.args_r[0], AddressRepr)`
    if r0.repr_class_id() != ReprClassId::AddressRepr {
        return Err(TyperError::message(
            "cast_adr_to_ptr: args_r[0] must be AddressRepr",
        ));
    }
    let vlist = hop.inputargs(vec![
        ConvertedTo::Repr(r0.as_ref()),
        ConvertedTo::LowLevelType(&LowLevelType::Void),
    ])?;

    let target_type = {
        let args_s = hop.args_s.borrow();
        let s1 = args_s
            .get(1)
            .ok_or_else(|| TyperError::message("cast_adr_to_ptr: missing TYPE arg".to_string()))?;
        let cv = s1.const_().ok_or_else(|| {
            TyperError::message("cast_adr_to_ptr: TYPE arg not constant".to_string())
        })?;
        match cv {
            ConstValue::LowLevelType(t) => Ok((**t).clone()),
            _ => Err(TyperError::message(
                "cast_adr_to_ptr: TYPE arg not a LowLevelType constant".to_string(),
            )),
        }?
    };

    hop.exception_cannot_occur()?;
    Ok(hop.genop(
        "cast_adr_to_ptr",
        vec![vlist[0].clone()],
        GenopResult::LLType(target_type),
    ))
}

/// rbuiltin.py:667-678
pub fn rtype_cast_adr_to_int(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::translator::rtyper::pairtype::ReprClassId;
    use crate::translator::rtyper::rtyper::GenopResult;

    let r0 = arg_repr(hop, 0)?;
    // rbuiltin.py rtype_cast_adr_to_int `assert isinstance(hop.args_r[0], AddressRepr)`
    if r0.repr_class_id() != ReprClassId::AddressRepr {
        return Err(TyperError::message(
            "cast_adr_to_int: args_r[0] must be AddressRepr",
        ));
    }
    let adr = hop.inputarg(ConvertedTo::Repr(r0.as_ref()), 0)?;

    // rbuiltin.py `mode = hop.args_s[1].const`
    let mode = {
        let args_s = hop.args_s.borrow();
        if args_s.len() == 1 {
            "emulated".to_string()
        } else {
            let s1 = args_s
                .get(1)
                .ok_or_else(|| TyperError::message("cast_adr_to_int: missing mode arg"))?;
            let cv = s1
                .const_()
                .ok_or_else(|| TyperError::message("cast_adr_to_int: mode arg must be constant"))?;
            match cv {
                ConstValue::ByteStr(b) => String::from_utf8(b.clone())
                    .map_err(|_| TyperError::message("cast_adr_to_int: mode not valid UTF-8"))?,
                ConstValue::UniStr(s) => s.clone(),
                _ => {
                    return Err(TyperError::message(
                        "cast_adr_to_int: mode must be a string constant",
                    ));
                }
            }
        }
    };

    let c_mode = Hlvalue::Constant(Constant::with_concretetype(
        ConstValue::ByteStr(mode.into_bytes()),
        LowLevelType::Void,
    ));
    hop.exception_cannot_occur()?;
    Ok(hop.genop(
        "cast_adr_to_int",
        vec![adr, c_mode],
        GenopResult::LLType(LowLevelType::Signed),
    ))
}

/// RPython `@typer_for(llmemory.raw_malloc) def rtype_raw_malloc(hop, i_zero=None)`
/// (rbuiltin.py).
///
/// ```python
/// @typer_for(llmemory.raw_malloc)
/// def rtype_raw_malloc(hop, i_zero=None):
///     v_size = hop.inputarg(lltype.Signed, arg=0)
///     v_zero, = parse_kwds(hop, (i_zero, None))
///     if v_zero is None:
///         v_zero = hop.inputconst(lltype.Bool, False)
///     hop.exception_cannot_occur()
///     return hop.genop('raw_malloc', [v_size, v_zero],
///                      resulttype=llmemory.Address)
/// ```
pub fn rtype_raw_malloc(hop: &HighLevelOp, kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::flowspace::model::Hlvalue;
    use crate::translator::rtyper::rtyper::GenopResult;

    let i_zero = kwds_i.get("i_zero").copied();
    // upstream `v_size = hop.inputarg(lltype.Signed, arg=0)` — fetch the
    // positional size argument as Signed before parse_kwds truncates the
    // hop's args_v tail.
    let v_size = hop.inputarg(ConvertedTo::LowLevelType(&LowLevelType::Signed), 0)?;
    let kw = parse_kwds(hop, &[(i_zero, None)])?;
    let v_zero = match kw.into_iter().next().flatten() {
        Some(v) => v,
        None => Hlvalue::Constant(Constant::with_concretetype(
            ConstValue::Bool(false),
            LowLevelType::Bool,
        )),
    };
    hop.exception_cannot_occur()?;
    Ok(hop.genop(
        "raw_malloc",
        vec![v_size, v_zero],
        GenopResult::LLType(LowLevelType::Address),
    ))
}

/// RPython `@typer_for(llmemory.raw_malloc_usage) def rtype_raw_malloc_usage(hop)`
/// (rbuiltin.py).
///
/// ```python
/// @typer_for(llmemory.raw_malloc_usage)
/// def rtype_raw_malloc_usage(hop):
///     v_size, = hop.inputargs(lltype.Signed)
///     hop.exception_cannot_occur()
///     return hop.genop('raw_malloc_usage', [v_size], resulttype=lltype.Signed)
/// ```
pub fn rtype_raw_malloc_usage(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::translator::rtyper::rtyper::GenopResult;

    let vlist = hop.inputargs(vec![ConvertedTo::LowLevelType(&LowLevelType::Signed)])?;
    hop.exception_cannot_occur()?;
    Ok(hop.genop(
        "raw_malloc_usage",
        vlist,
        GenopResult::LLType(LowLevelType::Signed),
    ))
}

/// rbuiltin.py:593-600
pub fn rtype_raw_free(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::annotator::model::SomeValue;
    use crate::translator::rtyper::rtyper::GenopResult;

    let args_s = hop.args_s.borrow();
    if let Some(SomeValue::Address(s_addr)) = args_s.first()
        && s_addr.is_null_address()
    {
        return Err(TyperError::message(
            "raw_free(x) where x is the constant NULL",
        ));
    }
    drop(args_s);

    let vlist = hop.inputargs(vec![ConvertedTo::LowLevelType(&LowLevelType::Address)])?;
    hop.exception_cannot_occur()?;
    Ok(hop.genop("raw_free", vlist, GenopResult::Void))
}

/// rbuiltin.py:602-609
pub fn rtype_raw_memcopy(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::annotator::model::SomeValue;
    use crate::translator::rtyper::rtyper::GenopResult;

    let args_s = hop.args_s.borrow();
    for s_addr in args_s.iter().take(2) {
        if let SomeValue::Address(s) = s_addr
            && s.is_null_address()
        {
            return Err(TyperError::message("raw_memcopy() with a constant NULL"));
        }
    }
    drop(args_s);

    let vlist = hop.inputargs(vec![
        ConvertedTo::LowLevelType(&LowLevelType::Address),
        ConvertedTo::LowLevelType(&LowLevelType::Address),
        ConvertedTo::LowLevelType(&LowLevelType::Signed),
    ])?;
    hop.exception_cannot_occur()?;
    // `hop.genop(..., resulttype=None)` (`rbuiltin.py` `rtype_raw_memcopy`).
    Ok(hop.genop("raw_memcopy", vlist, GenopResult::Void))
}

/// `llmemory.py` `RawMemmoveEntry.specialize_call` — same Address /
/// Address / Signed operands as `rtype_raw_memcopy`, emitting
/// `raw_memmove` with `resulttype=None`. Pointer operands convert
/// through `cast_ptr_to_adr`.
pub fn rtype_raw_memmove(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::translator::rtyper::rtyper::GenopResult;

    let vlist = hop.inputargs(vec![
        ConvertedTo::LowLevelType(&LowLevelType::Address),
        ConvertedTo::LowLevelType(&LowLevelType::Address),
        ConvertedTo::LowLevelType(&LowLevelType::Signed),
    ])?;
    hop.exception_cannot_occur()?;
    Ok(hop.genop("raw_memmove", vlist, GenopResult::Void))
}

/// rbuiltin.py:611-618
pub fn rtype_raw_memclear(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::annotator::model::SomeValue;
    use crate::translator::rtyper::rtyper::GenopResult;

    let args_s = hop.args_s.borrow();
    if let Some(SomeValue::Address(s_addr)) = args_s.first()
        && s_addr.is_null_address()
    {
        return Err(TyperError::message(
            "raw_memclear(x, n) where x is the constant NULL",
        ));
    }
    drop(args_s);

    let vlist = hop.inputargs(vec![
        ConvertedTo::LowLevelType(&LowLevelType::Address),
        ConvertedTo::LowLevelType(&LowLevelType::Signed),
    ])?;
    hop.exception_cannot_occur()?;
    Ok(hop.genop("raw_memclear", vlist, GenopResult::Void))
}

/// rbuiltin.py:753/759/769/777 `assert hop.rtyper.getconfig().translation.rweakref`
fn assert_rweakref(hop: &HighLevelOp) -> Result<(), TyperError> {
    let rweakref = hop
        .rtyper
        .getconfig()
        .map(|c| c.translation.rweakref)
        .unwrap_or(true);
    if !rweakref {
        return Err(TyperError::message(
            "weakref operation requires translation.rweakref=True",
        ));
    }
    Ok(())
}

/// rbuiltin.py rtype_weakref_create
pub fn rtype_weakref_create(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::translator::rtyper::lltypesystem::lltype::WEAKREF_PTR;
    use crate::translator::rtyper::rtyper::GenopResult;
    use crate::translator::rtyper::rweakref::as_base_weakref_repr;

    let r0 = arg_repr(hop, 0)?;
    let vlist = hop.inputargs(vec![ConvertedTo::Repr(r0.as_ref())])?;
    hop.exception_cannot_occur()?;
    let r_result = hop.r_result.borrow();
    let base_weakref = r_result
        .as_ref()
        .and_then(|r| as_base_weakref_repr(r.as_ref()));
    if let Some(bwr) = base_weakref {
        // rbuiltin.py:751-752 high-level path via BaseWeakRefRepr._weakref_create
        bwr.weakref_create(hop, vlist.into_iter().next().unwrap())
    } else {
        // rbuiltin.py:754-757 low-level path
        assert_rweakref(hop)?;
        Ok(hop.genop(
            "weakref_create",
            vlist,
            GenopResult::LLType(WEAKREF_PTR.clone()),
        ))
    }
}

/// rbuiltin.py rtype_weakref_deref
pub fn rtype_weakref_deref(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::translator::rtyper::lltypesystem::lltype::WEAKREF_PTR;
    use crate::translator::rtyper::rtyper::GenopResult;

    assert_rweakref(hop)?;
    let r1 = arg_repr(hop, 1)?;
    // rbuiltin.py:762 `assert v_wref.concretetype == llmemory.WeakRefPtr`
    if r1.lowleveltype() != &*WEAKREF_PTR {
        return Err(TyperError::message(
            "weakref_deref: args_r[1] concretetype must be WeakRefPtr",
        ));
    }
    let vlist = hop.inputargs(vec![
        ConvertedTo::LowLevelType(&LowLevelType::Void),
        ConvertedTo::Repr(r1.as_ref()),
    ])?;

    let target_type = {
        let args_s = hop.args_s.borrow();
        let s0 = args_s
            .first()
            .ok_or_else(|| TyperError::message("weakref_deref: missing PTRTYPE arg"))?;
        let cv = s0
            .const_()
            .ok_or_else(|| TyperError::message("weakref_deref: PTRTYPE arg not constant"))?;
        match cv {
            ConstValue::LowLevelType(t) => Ok((**t).clone()),
            _ => Err(TyperError::message(
                "weakref_deref: PTRTYPE arg not a LowLevelType constant",
            )),
        }?
    };

    hop.exception_cannot_occur()?;
    Ok(hop.genop(
        "weakref_deref",
        vec![vlist[1].clone()],
        GenopResult::LLType(target_type),
    ))
}

/// rbuiltin.py rtype_cast_ptr_to_weakrefptr
pub fn rtype_cast_ptr_to_weakrefptr(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    use crate::translator::rtyper::lltypesystem::lltype::WEAKREF_PTR;
    use crate::translator::rtyper::rtyper::GenopResult;

    assert_rweakref(hop)?;
    let r0 = arg_repr(hop, 0)?;
    let vlist = hop.inputargs(vec![ConvertedTo::Repr(r0.as_ref())])?;
    hop.exception_cannot_occur()?;
    Ok(hop.genop(
        "cast_ptr_to_weakrefptr",
        vlist,
        GenopResult::LLType(WEAKREF_PTR.clone()),
    ))
}

/// rbuiltin.py rtype_cast_weakrefptr_to_ptr
pub fn rtype_cast_weakrefptr_to_ptr(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    use crate::translator::rtyper::lltypesystem::lltype::WEAKREF_PTR;
    use crate::translator::rtyper::rtyper::GenopResult;

    assert_rweakref(hop)?;
    let r1 = arg_repr(hop, 1)?;
    // rbuiltin.py:780 `assert v_wref.concretetype == llmemory.WeakRefPtr`
    if r1.lowleveltype() != &*WEAKREF_PTR {
        return Err(TyperError::message(
            "cast_weakrefptr_to_ptr: args_r[1] concretetype must be WeakRefPtr",
        ));
    }
    let vlist = hop.inputargs(vec![
        ConvertedTo::LowLevelType(&LowLevelType::Void),
        ConvertedTo::Repr(r1.as_ref()),
    ])?;

    let target_type = {
        let args_s = hop.args_s.borrow();
        let s0 = args_s
            .first()
            .ok_or_else(|| TyperError::message("cast_weakrefptr_to_ptr: missing PTRTYPE arg"))?;
        let cv = s0.const_().ok_or_else(|| {
            TyperError::message("cast_weakrefptr_to_ptr: PTRTYPE arg not constant")
        })?;
        match cv {
            ConstValue::LowLevelType(t) => Ok((**t).clone()),
            _ => Err(TyperError::message(
                "cast_weakrefptr_to_ptr: PTRTYPE arg not a LowLevelType constant",
            )),
        }?
    };

    hop.exception_cannot_occur()?;
    Ok(hop.genop(
        "cast_weakrefptr_to_ptr",
        vec![vlist[1].clone()],
        GenopResult::LLType(target_type),
    ))
}

/// RPython `@typer_for(lltype.malloc) def rtype_malloc(hop, i_flavor=None, ...)`
/// (rbuiltin.py).
///
/// Six keyword-index parameters: `flavor`, `immortal`, `zero`,
/// `track_allocation`, `add_memory_pressure`, `nonmovable`.  Each
/// supplied keyword extends the `flags` dict that becomes the second
/// `genop` argument.  `nb_args == 2` routes through `malloc_varsize`
/// with a second Signed `size` operand.
///
/// Upstream `nonmovable` stores the Hlvalue itself
/// (`flags['nonmovable'] = v_nonmovable`, rbuiltin.py), unlike every
/// other arm which reads `.value`.  `ConstValue::Dict` carries
/// `ConstValue` payloads only and cannot embed an `Hlvalue`, so the
/// line-by-line port is blocked on extending `ConstValue` with an
/// Hlvalue-bearing variant (a separate epic).  Production callers do
/// not pass `nonmovable=`; the kwarg arm surfaces a `TyperError`
/// rather than silently substitute a wrong-shape payload such as
/// `ConstValue::Bool(true)`, which would collapse the wrapped value
/// and lose the structural distinction between a Constant and a
/// Variable carrier.
pub fn rtype_malloc(hop: &HighLevelOp, kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::flowspace::model::Hlvalue;
    use crate::translator::rtyper::rmodel::impossible_repr;
    use crate::translator::rtyper::rtyper::GenopResult;

    use crate::annotator::model::SomeObjectTrait;

    let i_flavor = kwds_i.get("i_flavor").copied();
    let i_immortal = kwds_i.get("i_immortal").copied();
    let i_zero = kwds_i.get("i_zero").copied();
    let i_track_allocation = kwds_i.get("i_track_allocation").copied();
    let i_add_memory_pressure = kwds_i.get("i_add_memory_pressure").copied();
    let i_nonmovable = kwds_i.get("i_nonmovable").copied();

    // upstream `assert hop.args_s[0].is_constant()` (rbuiltin.py:352)
    {
        let args_s = hop.args_s.borrow();
        let s0 = args_s.first().ok_or_else(|| {
            TyperError::message("rtype_malloc: hop.args_s[0] missing".to_string())
        })?;
        if !s0.is_constant() {
            return Err(TyperError::message(
                "rtype_malloc: hop.args_s[0] must be a constant type marker".to_string(),
            ));
        }
    }
    // upstream: vlist = [hop.inputarg(lltype.Void, arg=0)]
    let v_first = hop.inputarg(ConvertedTo::LowLevelType(&LowLevelType::Void), 0)?;
    let mut vlist = vec![v_first];
    let mut opname = String::from("malloc");

    let _ = i_immortal; // upstream `i_immortal` is parse_kwds-only, never read from `flags`
    // upstream `(i_flavor, lltype.Void)` — `impossible_repr` is the
    // RPython `r_void = VoidRepr()` singleton (rmodel.py), the
    // Repr counterpart of `lltype.Void`; routing the flavor slot
    // through it pins the coercion to Void independent of `args_r[i]`.
    let r_void: Arc<dyn Repr> = impossible_repr();
    let kw = parse_kwds(
        hop,
        &[
            (i_flavor, Some(r_void.clone())),
            (i_immortal, None),
            (i_zero, None),
            (i_track_allocation, None),
            (i_add_memory_pressure, None),
            (i_nonmovable, None),
        ],
    )?;
    let v_flavor = &kw[0];
    let v_zero = &kw[2];
    let v_track_allocation = &kw[3];
    let v_add_memory_pressure = &kw[4];
    let v_nonmovable = &kw[5];

    // upstream `v_X.value` reads `.value` from the Hlvalue.  A
    // Constant carries `.value`; a Variable raises AttributeError.
    // Surface a TyperError matching the AttributeError instead of
    // silently dropping the flag — the former is observably the same
    // failure mode upstream, the latter is a silent shape divergence.
    let constant_value = |hl: &Hlvalue, slot: &str| -> Result<ConstValue, TyperError> {
        match hl {
            Hlvalue::Constant(c) => Ok(c.value.clone()),
            Hlvalue::Variable(_) => Err(TyperError::message(format!(
                "rtype_malloc: `{slot}=` keyword value must be a constant — \
                 upstream `v_{slot}.value` access raises AttributeError on a Variable"
            ))),
        }
    };

    let mut flags_map = IndexMap::new();
    // upstream: flags = {'flavor': 'gc'}
    flags_map.insert(
        ConstValue::ByteStr(b"flavor".to_vec()),
        ConstValue::ByteStr(b"gc".to_vec()),
    );
    if let Some(v) = v_flavor.as_ref() {
        flags_map.insert(
            ConstValue::ByteStr(b"flavor".to_vec()),
            constant_value(v, "flavor")?,
        );
    }
    if i_zero.is_some() {
        let v = v_zero.as_ref().ok_or_else(|| {
            TyperError::message("rtype_malloc: parse_kwds returned None for `zero` slot")
        })?;
        flags_map.insert(
            ConstValue::ByteStr(b"zero".to_vec()),
            constant_value(v, "zero")?,
        );
    }
    if i_track_allocation.is_some() {
        let v = v_track_allocation.as_ref().ok_or_else(|| {
            TyperError::message(
                "rtype_malloc: parse_kwds returned None for `track_allocation` slot",
            )
        })?;
        flags_map.insert(
            ConstValue::ByteStr(b"track_allocation".to_vec()),
            constant_value(v, "track_allocation")?,
        );
    }
    if i_add_memory_pressure.is_some() {
        let v = v_add_memory_pressure.as_ref().ok_or_else(|| {
            TyperError::message(
                "rtype_malloc: parse_kwds returned None for `add_memory_pressure` slot",
            )
        })?;
        flags_map.insert(
            ConstValue::ByteStr(b"add_memory_pressure".to_vec()),
            constant_value(v, "add_memory_pressure")?,
        );
    }
    if i_nonmovable.is_some() {
        // upstream `flags['nonmovable'] = v_nonmovable` (rbuiltin.py)
        // stores the Hlvalue itself — the only flag arm that does NOT
        // unwrap via `.value`.  `ConstValue::Dict` is keyed and valued
        // over `ConstValue` and cannot carry an `Hlvalue` payload, so
        // an exact-parity port requires extending `ConstValue` with an
        // Hlvalue-bearing variant (a separate epic).  Until then,
        // surface a `TyperError` rather than silently substituting a
        // wrong-shape payload (`ConstValue::Bool(true)` collapses the
        // wrapped value and loses the structural distinction between
        // a constant and a variable carrier).  Production callers do
        // not pass `nonmovable=`, so this never fires today; when one
        // does, the error names the missing carrier.
        let _ = v_nonmovable;
        return Err(TyperError::message(
            "rtype_malloc: `nonmovable=` keyword cannot be ported line-by-line — \
             upstream stores the Hlvalue in the flags dict but `ConstValue::Dict` \
             carries `ConstValue` payloads only.  Extending `ConstValue` with an \
             Hlvalue-bearing variant is a separate epic; until that lands, refuse \
             to silently substitute a wrong-shape payload."
                .to_string(),
        ));
    }
    let cflags = HighLevelOp::inputconst(
        &LowLevelType::Void,
        &ConstValue::Dict(std::sync::Arc::new(flags_map)),
    )?;
    vlist.push(Hlvalue::Constant(cflags));

    let nb_args = hop.nb_args();
    if !(1..=2).contains(&nb_args) {
        return Err(TyperError::message(format!(
            "rtype_malloc: assertion `1 <= nb_args <= 2` failed (nb_args={nb_args})"
        )));
    }
    if nb_args == 2 {
        let v_size = hop.inputarg(ConvertedTo::LowLevelType(&LowLevelType::Signed), 1)?;
        vlist.push(v_size);
        opname.push_str("_varsize");
    }

    let lltype = {
        let r_result_borrow = hop.r_result.borrow();
        r_result_borrow
            .as_ref()
            .ok_or_else(|| TyperError::message("rtype_malloc: r_result missing".to_string()))?
            .lowleveltype()
            .clone()
    };
    // upstream rbuiltin.py:383-384
    hop.has_implicit_exception("MemoryError");
    hop.exception_is_here()?;
    Ok(hop.genop(&opname, vlist, GenopResult::LLType(lltype)))
}

/// RPython `@typer_for(lltype.free) def rtype_free(hop, i_flavor, i_track_allocation=None)`
/// (rbuiltin.py).
///
/// ```python
/// @typer_for(lltype.free)
/// def rtype_free(hop, i_flavor, i_track_allocation=None):
///     vlist = [hop.inputarg(hop.args_r[0], arg=0)]
///     v_flavor, v_track_allocation = parse_kwds(hop,
///         (i_flavor, lltype.Void),
///         (i_track_allocation, None))
///     #
///     assert v_flavor is not None and v_flavor.value == 'raw'
///     flags = {'flavor': 'raw'}
///     if i_track_allocation is not None:
///         flags['track_allocation'] = v_track_allocation.value
///     vlist.append(hop.inputconst(lltype.Void, flags))
///     #
///     hop.exception_cannot_occur()
///     hop.genop('free', vlist)
/// ```
///
/// `i_flavor` is the required keyword index; absent or non-`'raw'`
/// flavor surfaces a `TyperError` matching the upstream assertion.
pub fn rtype_free(hop: &HighLevelOp, kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::flowspace::model::Hlvalue;
    use crate::translator::rtyper::rmodel::impossible_repr;
    use crate::translator::rtyper::rtyper::GenopResult;

    let i_flavor = kwds_i.get("i_flavor").copied().ok_or_else(|| {
        TyperError::message(
            "rtype_free: required `flavor` keyword not present in kwds_i".to_string(),
        )
    })?;
    let i_track_allocation = kwds_i.get("i_track_allocation").copied();
    let r_arg0 = arg_repr(hop, 0)?;
    let v_first = hop.inputarg(r_arg0.as_ref(), 0)?;
    let mut vlist = vec![v_first];
    // upstream `(i_flavor, lltype.Void)` — see `rtype_malloc` comment.
    let r_void: Arc<dyn Repr> = impossible_repr();
    let kw = parse_kwds(
        hop,
        &[(Some(i_flavor), Some(r_void)), (i_track_allocation, None)],
    )?;
    let v_flavor = kw[0].as_ref().ok_or_else(|| {
        TyperError::message(
            "rtype_free: parse_kwds returned None for required `flavor` slot".to_string(),
        )
    })?;
    let flavor_value = match v_flavor {
        Hlvalue::Constant(c) => &c.value,
        Hlvalue::Variable(_) => {
            return Err(TyperError::message(
                "rtype_free: `flavor` keyword must be a constant".to_string(),
            ));
        }
    };
    let flavor_is_raw = matches!(flavor_value, ConstValue::ByteStr(b) if b == b"raw")
        || matches!(flavor_value, ConstValue::UniStr(s) if s == "raw");
    if !flavor_is_raw {
        return Err(TyperError::message(format!(
            "rtype_free: assertion `v_flavor.value == 'raw'` failed (got {flavor_value:?})"
        )));
    }
    let mut flags_map = IndexMap::new();
    flags_map.insert(
        ConstValue::ByteStr(b"flavor".to_vec()),
        ConstValue::ByteStr(b"raw".to_vec()),
    );
    if i_track_allocation.is_some() {
        let v = kw.get(1).and_then(|slot| slot.as_ref()).ok_or_else(|| {
            TyperError::message(
                "rtype_free: parse_kwds returned None for `track_allocation` slot".to_string(),
            )
        })?;
        match v {
            Hlvalue::Constant(c) => {
                flags_map.insert(
                    ConstValue::ByteStr(b"track_allocation".to_vec()),
                    c.value.clone(),
                );
            }
            Hlvalue::Variable(_) => {
                return Err(TyperError::message(
                    "rtype_free: `track_allocation=` keyword value must be a constant — \
                     upstream `v_track_allocation.value` access raises AttributeError on a Variable"
                        .to_string(),
                ));
            }
        }
    }
    let cflags = HighLevelOp::inputconst(
        &LowLevelType::Void,
        &ConstValue::Dict(std::sync::Arc::new(flags_map)),
    )?;
    vlist.push(Hlvalue::Constant(cflags));
    hop.exception_cannot_occur()?;
    Ok(hop.genop("free", vlist, GenopResult::Void))
}

/// RPython `@typer_for(objectmodel.free_non_gc_object) def rtype_free_non_gc_object(hop)`
/// (rbuiltin.py).
///
/// ```python
/// @typer_for(objectmodel.free_non_gc_object)
/// def rtype_free_non_gc_object(hop):
///     hop.exception_cannot_occur()
///     vinst, = hop.inputargs(hop.args_r[0])
///     flavor = hop.args_r[0].gcflavor
///     assert flavor != 'gc'
///     flags = {'flavor': flavor}
///     cflags = hop.inputconst(lltype.Void, flags)
///     return hop.genop('free', [vinst, cflags])
/// ```
///
/// The `flags` Python dict is lowered to `ConstValue::Dict` keyed on
/// the byte-string `"flavor"` with the `Flavor::llflavor()` byte-string
/// as value, matching the runtime shape the `free` llop-handler reads.
pub fn rtype_free_non_gc_object(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    use crate::flowspace::model::Hlvalue;
    use crate::translator::rtyper::rtyper::GenopResult;

    hop.exception_cannot_occur()?;
    let r_arg0 = arg_repr(hop, 0)?;
    let vlist = hop.inputargs(vec![ConvertedTo::Repr(r_arg0.as_ref())])?;
    let vinst = vlist.into_iter().next().ok_or_else(|| {
        TyperError::message("rtype_free_non_gc_object: missing vinst".to_string())
    })?;
    // upstream: flavor = hop.args_r[0].gcflavor
    let flavor_str = r_arg0.gc_flavor_str().ok_or_else(|| {
        TyperError::message(
            "rtype_free_non_gc_object: args_r[0] has no gcflavor (not an InstanceRepr-shaped repr)"
                .to_string(),
        )
    })?;
    // upstream: assert flavor != 'gc'
    if flavor_str == "gc" {
        return Err(TyperError::message(
            "rtype_free_non_gc_object: assertion `flavor != 'gc'` failed".to_string(),
        ));
    }
    let mut flags_map = IndexMap::new();
    flags_map.insert(
        ConstValue::ByteStr(b"flavor".to_vec()),
        ConstValue::ByteStr(flavor_str.as_bytes().to_vec()),
    );
    let cflags = HighLevelOp::inputconst(
        &LowLevelType::Void,
        &ConstValue::Dict(std::sync::Arc::new(flags_map)),
    )?;
    Ok(hop.genop(
        "free",
        vec![vinst, Hlvalue::Constant(cflags)],
        GenopResult::Void,
    ))
}

/// RPython `@typer_for(lltype.cast_opaque_ptr) def rtype_cast_opaque_ptr(hop)`
/// (rbuiltin.py).
///
/// ```python
/// @typer_for(lltype.cast_opaque_ptr)
/// def rtype_cast_opaque_ptr(hop):
///     assert hop.args_s[0].is_constant()
///     assert isinstance(hop.args_r[1], rptr.PtrRepr)
///     v_type, v_input = hop.inputargs(lltype.Void, hop.args_r[1])
///     hop.exception_cannot_occur()
///     return hop.genop('cast_opaque_ptr', [v_input],
///                      resulttype=hop.r_result.lowleveltype)
/// ```
pub fn rtype_cast_opaque_ptr(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::annotator::model::SomeObjectTrait;
    use crate::translator::rtyper::rtyper::GenopResult;

    // upstream `assert hop.args_s[0].is_constant()`
    {
        let args_s = hop.args_s.borrow();
        let s0 = args_s.first().ok_or_else(|| {
            TyperError::message("rtype_cast_opaque_ptr: hop.args_s[0] missing".to_string())
        })?;
        if !s0.is_constant() {
            return Err(TyperError::message(
                "rtype_cast_opaque_ptr: hop.args_s[0] must be a constant".to_string(),
            ));
        }
    }
    let r_arg1 = arg_repr(hop, 1)?;
    // upstream `assert isinstance(hop.args_r[1], rptr.PtrRepr)`
    if !matches!(r_arg1.repr_class_id(), ReprClassId::PtrRepr) {
        return Err(TyperError::message(format!(
            "rtype_cast_opaque_ptr: hop.args_r[1] must be PtrRepr, got {:?}",
            r_arg1.repr_class_id()
        )));
    }
    let vlist = hop.inputargs(vec![
        ConvertedTo::LowLevelType(&LowLevelType::Void),
        ConvertedTo::Repr(r_arg1.as_ref()),
    ])?;
    hop.exception_cannot_occur()?;
    let v_input = vlist
        .into_iter()
        .nth(1)
        .ok_or_else(|| TyperError::message("rtype_cast_opaque_ptr: missing v_input".to_string()))?;
    let lltype = {
        let r_result_borrow = hop.r_result.borrow();
        r_result_borrow
            .as_ref()
            .ok_or_else(|| {
                TyperError::message("rtype_cast_opaque_ptr: r_result missing".to_string())
            })?
            .lowleveltype()
            .clone()
    };
    Ok(hop.genop(
        "cast_opaque_ptr",
        vec![v_input],
        GenopResult::LLType(lltype),
    ))
}

/// RPython `@typer_for(lltype.length_of_simple_gcarray_from_opaque)`
/// `def rtype_length_of_simple_gcarray_from_opaque(hop)`
/// (rbuiltin.py).
///
/// ```python
/// @typer_for(lltype.length_of_simple_gcarray_from_opaque)
/// def rtype_length_of_simple_gcarray_from_opaque(hop):
///     assert isinstance(hop.args_r[0], rptr.PtrRepr)
///     v_opaque_ptr, = hop.inputargs(hop.args_r[0])
///     hop.exception_cannot_occur()
///     return hop.genop('length_of_simple_gcarray_from_opaque', [v_opaque_ptr],
///                      resulttype=hop.r_result.lowleveltype)
/// ```
pub fn rtype_length_of_simple_gcarray_from_opaque(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    use crate::translator::rtyper::rtyper::GenopResult;

    let r_arg = arg_repr(hop, 0)?;
    // upstream `assert isinstance(hop.args_r[0], rptr.PtrRepr)` (rbuiltin.py:440)
    if !matches!(r_arg.repr_class_id(), ReprClassId::PtrRepr) {
        return Err(TyperError::message(format!(
            "rtype_length_of_simple_gcarray_from_opaque: hop.args_r[0] must be PtrRepr, got {:?}",
            r_arg.repr_class_id()
        )));
    }
    let vlist = hop.inputargs(vec![ConvertedTo::Repr(r_arg.as_ref())])?;
    hop.exception_cannot_occur()?;
    let lltype = {
        let r_result_borrow = hop.r_result.borrow();
        r_result_borrow
            .as_ref()
            .ok_or_else(|| {
                TyperError::message(
                    "rtype_length_of_simple_gcarray_from_opaque: r_result missing".to_string(),
                )
            })?
            .lowleveltype()
            .clone()
    };
    Ok(hop.genop(
        "length_of_simple_gcarray_from_opaque",
        vlist,
        GenopResult::LLType(lltype),
    ))
}

/// RPython `@typer_for(lltype.direct_fieldptr) def rtype_direct_fieldptr(hop)`
/// (rbuiltin.py).
///
/// ```python
/// @typer_for(lltype.direct_fieldptr)
/// def rtype_direct_fieldptr(hop):
///     assert isinstance(hop.args_r[0], rptr.PtrRepr)
///     assert hop.args_s[1].is_constant()
///     vlist = hop.inputargs(hop.args_r[0], lltype.Void)
///     hop.exception_cannot_occur()
///     return hop.genop('direct_fieldptr', vlist,
///                      resulttype=hop.r_result.lowleveltype)
/// ```
///
pub fn rtype_direct_fieldptr(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::annotator::model::SomeObjectTrait;
    use crate::translator::rtyper::rtyper::GenopResult;

    let r_arg = arg_repr(hop, 0)?;
    // upstream `assert isinstance(hop.args_r[0], rptr.PtrRepr)`
    if !matches!(r_arg.repr_class_id(), ReprClassId::PtrRepr) {
        return Err(TyperError::message(format!(
            "rtype_direct_fieldptr: hop.args_r[0] must be PtrRepr, got {:?}",
            r_arg.repr_class_id()
        )));
    }
    // upstream `assert hop.args_s[1].is_constant()`
    {
        let args_s = hop.args_s.borrow();
        let s1 = args_s.get(1).ok_or_else(|| {
            TyperError::message("rtype_direct_fieldptr: hop.args_s[1] missing".to_string())
        })?;
        if !s1.is_constant() {
            return Err(TyperError::message(
                "rtype_direct_fieldptr: hop.args_s[1] must be a constant".to_string(),
            ));
        }
    }
    let vlist = hop.inputargs(vec![
        ConvertedTo::Repr(r_arg.as_ref()),
        ConvertedTo::LowLevelType(&LowLevelType::Void),
    ])?;
    hop.exception_cannot_occur()?;
    let lltype = {
        let r_result_borrow = hop.r_result.borrow();
        r_result_borrow
            .as_ref()
            .ok_or_else(|| {
                TyperError::message("rtype_direct_fieldptr: r_result missing".to_string())
            })?
            .lowleveltype()
            .clone()
    };
    Ok(hop.genop("direct_fieldptr", vlist, GenopResult::LLType(lltype)))
}

/// RPython `@typer_for(lltype.direct_arrayitems) def rtype_direct_arrayitems(hop)`
/// (rbuiltin.py).
///
/// ```python
/// @typer_for(lltype.direct_arrayitems)
/// def rtype_direct_arrayitems(hop):
///     assert isinstance(hop.args_r[0], rptr.PtrRepr)
///     vlist = hop.inputargs(hop.args_r[0])
///     hop.exception_cannot_occur()
///     return hop.genop('direct_arrayitems', vlist,
///                      resulttype=hop.r_result.lowleveltype)
/// ```
pub fn rtype_direct_arrayitems(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::translator::rtyper::rtyper::GenopResult;

    let r_arg = arg_repr(hop, 0)?;
    // upstream `assert isinstance(hop.args_r[0], rptr.PtrRepr)`
    if !matches!(r_arg.repr_class_id(), ReprClassId::PtrRepr) {
        return Err(TyperError::message(format!(
            "rtype_direct_arrayitems: hop.args_r[0] must be PtrRepr, got {:?}",
            r_arg.repr_class_id()
        )));
    }
    let vlist = hop.inputargs(vec![ConvertedTo::Repr(r_arg.as_ref())])?;
    hop.exception_cannot_occur()?;
    let lltype = {
        let r_result_borrow = hop.r_result.borrow();
        r_result_borrow
            .as_ref()
            .ok_or_else(|| {
                TyperError::message("rtype_direct_arrayitems: r_result missing".to_string())
            })?
            .lowleveltype()
            .clone()
    };
    Ok(hop.genop("direct_arrayitems", vlist, GenopResult::LLType(lltype)))
}

/// RPython `@typer_for(lltype.direct_ptradd) def rtype_direct_ptradd(hop)`
/// (rbuiltin.py).
///
/// ```python
/// @typer_for(lltype.direct_ptradd)
/// def rtype_direct_ptradd(hop):
///     assert isinstance(hop.args_r[0], rptr.PtrRepr)
///     vlist = hop.inputargs(hop.args_r[0], lltype.Signed)
///     hop.exception_cannot_occur()
///     return hop.genop('direct_ptradd', vlist,
///                      resulttype=hop.r_result.lowleveltype)
/// ```
pub fn rtype_direct_ptradd(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::translator::rtyper::rtyper::GenopResult;

    let r_arg = arg_repr(hop, 0)?;
    // `assert isinstance(hop.args_r[0], rptr.PtrRepr)` (`rtype_direct_ptradd`).
    if r_arg.repr_class_id() != ReprClassId::PtrRepr {
        return Err(TyperError::message(format!(
            "rtype_direct_ptradd: hop.args_r[0] must be PtrRepr, got {:?}",
            r_arg.repr_class_id()
        )));
    }
    let vlist = hop.inputargs(vec![
        ConvertedTo::Repr(r_arg.as_ref()),
        ConvertedTo::LowLevelType(&LowLevelType::Signed),
    ])?;
    hop.exception_cannot_occur()?;
    let lltype = {
        let r_result_borrow = hop.r_result.borrow();
        r_result_borrow
            .as_ref()
            .ok_or_else(|| {
                TyperError::message("rtype_direct_ptradd: r_result missing".to_string())
            })?
            .lowleveltype()
            .clone()
    };
    Ok(hop.genop("direct_ptradd", vlist, GenopResult::LLType(lltype)))
}

/// RPython `@typer_for(objectmodel.keepalive_until_here) def rtype_keepalive_until_here(hop)`
/// (rbuiltin.py).
///
/// ```python
/// @typer_for(objectmodel.keepalive_until_here)
/// def rtype_keepalive_until_here(hop):
///     hop.exception_cannot_occur()
///     for v in hop.args_v:
///         hop.genop('keepalive', [v], resulttype=lltype.Void)
///     return hop.inputconst(lltype.Void, None)
/// ```
pub fn rtype_keepalive_until_here(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    use crate::flowspace::model::Hlvalue;
    use crate::translator::rtyper::rtyper::GenopResult;

    hop.exception_cannot_occur()?;
    let args_v: Vec<Hlvalue> = hop.args_v.borrow().clone();
    for v in args_v {
        let _ = hop.genop("keepalive", vec![v], GenopResult::Void);
    }
    let void_const = HighLevelOp::inputconst(&LowLevelType::Void, &ConstValue::None)?;
    Ok(Some(Hlvalue::Constant(void_const)))
}

/// RPython `@typer_for(lltype.render_immortal) def rtype_render_immortal(hop, i_track_allocation=None)`
/// (rbuiltin.py).
///
/// ```python
/// @typer_for(lltype.render_immortal)
/// def rtype_render_immortal(hop, i_track_allocation=None):
///     vlist = [hop.inputarg(hop.args_r[0], arg=0)]
///     v_track_allocation = parse_kwds(hop,
///         (i_track_allocation, None))
///     hop.exception_cannot_occur()
///     if i_track_allocation is None or v_track_allocation.value:
///         hop.genop('track_alloc_stop', vlist)
/// ```
///
/// Upstream quirk: `parse_kwds` returns a list, so `v_track_allocation`
/// is `[hlval]`, not the inner element.  The `or v_track_allocation.value`
/// branch raises `AttributeError` if `i_track_allocation` is `Some` —
/// production callers never supply the `track_allocation` keyword, so
/// the bug never surfaces upstream.  Pyre surfaces a `TyperError` in
/// the same case rather than silently emitting a Void constant, since
/// upstream observably fails the moment the keyword is supplied.
pub fn rtype_render_immortal(hop: &HighLevelOp, kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::translator::rtyper::rtyper::GenopResult;

    let i_track_allocation = kwds_i.get("i_track_allocation").copied();
    let r_arg0 = arg_repr(hop, 0)?;
    let v_first = hop.inputarg(r_arg0.as_ref(), 0)?;
    let vlist = vec![v_first];
    let _kw = parse_kwds(hop, &[(i_track_allocation, None)])?;
    hop.exception_cannot_occur()?;
    if i_track_allocation.is_some() {
        // upstream `v_track_allocation.value` is `list.value` → AttributeError.
        return Err(TyperError::message(
            "rtype_render_immortal: `track_allocation=` keyword triggers an \
             AttributeError upstream (parse_kwds returns a list, and the \
             upstream `v_track_allocation.value` access fails); production \
             callers never supply the keyword"
                .to_string(),
        ));
    }
    let _ = hop.genop("track_alloc_stop", vlist, GenopResult::Void);
    // upstream has no `return` — implicit `None`.
    Ok(None)
}

/// `std::ptr::eq(a, b)` — the Rust spelling of `a is b` over wrapped
/// objects (`baseobjspace::is_w`).  Identity comparison routes through
/// the full pairtype `rtype_is_` dispatch, exactly like an upstream
/// `is` operation: instance pairs of different classes take the
/// `pairtype(InstanceRepr, InstanceRepr)` common-base arm
/// (rclass.py) before the generic pointer body
/// (rmodel.py) emits `ptr_eq` with a Bool result and
/// constant-folds when the annotator proved the answer.
fn rtype_ptr_eq(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    hop.exception_cannot_occur()?;
    let r0 = arg_repr(hop, 0)?;
    let r1 = arg_repr(hop, 1)?;
    crate::translator::rtyper::pairtype::pair_rtype_is_(r0.as_ref(), r1.as_ref(), hop)
}

/// `std::ptr::copy_nonoverlapping(src, dst, count) -> ()`.
///
/// `count` is an element count. `llmemory.raw_memcopy` takes a byte
/// count (`llmemory.py` `raw_memcopy`). `rgc.ll_arraycopy` multiplies
/// `sizeof(TP.OF) * length` before that call. Scale by `sizeof` of
/// `src`'s pointee, then `cast_ptr_to_adr` so the llop sees `Address`
/// operands (`rtype_raw_memcopy`).
///
/// `BuiltinFunctionRepr.rtype_simple_call` has already popped the
/// callable, so the hop is `(src, dst, count)`.
///
/// `std_ptr_copy_nonoverlapping` returns `s_None`. `consider_op` binds
/// `s_ImpossibleValue` only when the analyzer returns nothing, and
/// `translate_no_return_value` accepts only that. Hand back the Void
/// constant after `raw_memcopy`, as `rtype_keepalive` does for
/// `immutablevalue(None)`.
fn rtype_copy_nonoverlapping(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    rtype_raw_move(hop, "copy_nonoverlapping", "raw_memcopy")
}

/// `std::ptr::copy(src, dst, count)`, the overlap-safe move
/// (`llmemory.py` `raw_memmove`, as `rgc.ll_arraymove` uses it); same
/// byte scaling and `Address` operands.
fn rtype_copy(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    rtype_raw_move(hop, "copy", "raw_memmove")
}

fn rtype_raw_move(hop: &HighLevelOp, name: &str, llop: &str) -> RTypeResult {
    use crate::flowspace::model::Hlvalue;
    use crate::translator::rtyper::rtyper::GenopResult;

    if hop.nb_args() != 3 {
        return Err(TyperError::message(format!(
            "{name}: expected 3 arguments, got {}",
            hop.nb_args()
        )));
    }
    let r0 = arg_repr(hop, 0)?;
    let r1 = arg_repr(hop, 1)?;
    let vlist = hop.inputargs(vec![
        ConvertedTo::Repr(r0.as_ref()),
        ConvertedTo::Repr(r1.as_ref()),
        ConvertedTo::LowLevelType(&LowLevelType::Signed),
    ])?;
    hop.exception_cannot_occur()?;
    let v_src = ptr_as_address(hop, vlist[0].clone(), r0.lowleveltype())?;
    let v_dst = ptr_as_address(hop, vlist[1].clone(), r1.lowleveltype())?;
    let v_nbytes = scale_copy_count(hop, r0.lowleveltype(), vlist[2].clone())?;
    let _ = hop.genop(llop, vec![v_src, v_dst, v_nbytes], GenopResult::Void);
    let void_const = HighLevelOp::inputconst(&LowLevelType::Void, &ConstValue::None)?;
    Ok(Some(Hlvalue::Constant(void_const)))
}

/// `std::ptr::write(dst, src) -> ()`.
///
/// The hop is `(dst, src)` after `BuiltinFunctionRepr.rtype_simple_call`
/// pops the callable. The declared pointee `T` of `dst: *mut T` chooses
/// the store: `llop.raw_store` (`rawstorage.py` `specialize_call`) for a
/// pointer / reference / integer word, and `llmemory.raw_memcopy` for a
/// struct or fixed-size array written by value. `r_src` being `Ptr` is
/// not that test — `*mut *mut W` and `*mut PyObjectRef` store the word,
/// while initialising fresh storage copies `sizeof(T)`. Read `T` from
/// the dst `SomePtr.ll_ptrtype.TO` (`lltype.py` `SomePtr`), or from
/// `r_dst` when that is `lltype.Ptr`. A raw `*mut usize` is an integer
/// address (`tyref_is_raw_pointer` banks it as `int`) and is a word
/// store.
///
/// Integer annotations collapse Rust widths (`scalar_value_type`:
/// `u8`/`u16`/`u32` → Unsigned). `jtransform.py` `rewrite_op_raw_store`
/// takes the descr from `op.args[2].concretetype` — the stored value's
/// lltype, which in RPython is the destination's declared width
/// (`rawstorage.py` `llop.raw_store` is typed by the destination).
/// Convert `src` with `hop.inputarg` of that lltype so the operand is
/// Char / `r_uchar`, `rffi.USHORT`, `rffi.UINT`, Signed, … rather than
/// a machine word.
///
/// `std_ptr_write` returns `s_None`. Hand back the Void constant after
/// the store, as `rtype_copy_nonoverlapping` does.
fn rtype_ptr_write(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::flowspace::model::Hlvalue;
    use crate::translator::rtyper::rtyper::GenopResult;

    if hop.nb_args() != 2 {
        return Err(TyperError::message(format!(
            "ptr::write: expected 2 arguments, got {}",
            hop.nb_args()
        )));
    }
    let r_dst = arg_repr(hop, 0)?;
    let r_src = arg_repr(hop, 1)?;
    let pointee = ptr_write_effective_pointee(hop, r_dst.as_ref())?;
    hop.exception_cannot_occur()?;
    if ptr_write_copies_pointee_by_value(pointee.as_ref()) {
        let v_dst = hop.inputarg(r_dst.as_ref(), 0)?;
        let v_src = hop.inputarg(r_src.as_ref(), 1)?;
        let v_dst = ptr_as_address(hop, v_dst, r_dst.lowleveltype())?;
        let v_src = ptr_as_address(hop, v_src, r_src.lowleveltype())?;
        let v_one = HighLevelOp::inputconst(&LowLevelType::Signed, &ConstValue::Int(1))?;
        let v_nbytes = scale_copy_count(hop, r_dst.lowleveltype(), Hlvalue::Constant(v_one))?;
        let _ = hop.genop(
            "raw_memcopy",
            vec![v_src, v_dst, v_nbytes],
            GenopResult::Void,
        );
    } else {
        let v_dst = hop.inputarg(r_dst.as_ref(), 0)?;
        let v_dst = dst_as_store_address(hop, v_dst, r_dst.lowleveltype())?;
        let v_zero = HighLevelOp::inputconst(&LowLevelType::Signed, &ConstValue::Int(0))?;
        let v_src = ptr_write_store_value(hop, r_src.as_ref(), pointee.as_ref())?;
        let _ = hop.genop(
            "raw_store",
            vec![v_dst, Hlvalue::Constant(v_zero), v_src],
            GenopResult::Void,
        );
    }
    let void_const = HighLevelOp::inputconst(&LowLevelType::Void, &ConstValue::None)?;
    Ok(Some(Hlvalue::Constant(void_const)))
}

/// Declared pointee `T` of `dst: *mut T`. Prefer the dst `SomePtr`'s
/// `ll_ptrtype.TO`; a `Ptr` repr without that annotation still has `TO`.
fn ptr_write_dst_pointee(hop: &HighLevelOp, r_dst: &dyn Repr) -> Option<LowLevelType> {
    let args_s = hop.args_s.borrow();
    if let Some(SomeValue::Ptr(p)) = args_s.first() {
        return Some(LowLevelType::from(p.ll_ptrtype.TO.clone()));
    }
    match r_dst.lowleveltype() {
        LowLevelType::Ptr(p) => Some(LowLevelType::from(p.TO.clone())),
        _ => None,
    }
}

/// Pointee `T` used to choose the store. A `nolength` Array is a C
/// pointer (`rffi.py` `CCHARP` / `UCHARP` / `USHORTP`); the write is
/// one item of `OF`, not the unsized Array. A varsize Array / Struct
/// cannot be sized here (`rgc.py` `ll_arraycopy` copies
/// `sizeof(TP.OF) * length`, and `ptr::write` has no length).
fn ptr_write_effective_pointee(
    hop: &HighLevelOp,
    r_dst: &dyn Repr,
) -> Result<Option<LowLevelType>, TyperError> {
    match ptr_write_dst_pointee(hop, r_dst) {
        Some(ll) => {
            let ll = ll.become_container();
            match ll {
                LowLevelType::Array(arr)
                    if arr._hints.get("nolength") == Some(&ConstValue::Bool(true)) =>
                {
                    Ok(Some(arr.OF.become_container()))
                }
                ref ll if ll._is_varsize() => Err(TyperError::message(format!(
                    "ptr::write: cannot size varsize pointee {}",
                    ll.short_name()
                ))),
                other => Ok(Some(other)),
            }
        }
        None => Ok(None),
    }
}

/// `T` is a struct or a `FixedSizeArray` copied by value (`sizeof(T)`).
fn ptr_write_copies_pointee_by_value(pointee: Option<&LowLevelType>) -> bool {
    matches!(
        pointee.map(LowLevelType::become_container).as_ref(),
        Some(LowLevelType::Struct(_)) | Some(LowLevelType::FixedSizeArray(_))
    )
}

/// Value operand of `raw_store`. Convert to the pointee's declared
/// primitive width (`hop.inputarg` of that lltype). Pointer / reference
/// stores keep the source repr (Address / Ptr, one word).
///
/// Char is `CharRepr`, so `pairtype(IntegerRepr, IntegerRepr)` does not
/// convert a collapsed integer annotation onto it; `rint.py`
/// `convert_from_to` generic arm is still `cast_primitive`.
fn ptr_write_store_value(
    hop: &HighLevelOp,
    r_src: &dyn Repr,
    pointee: Option<&LowLevelType>,
) -> Result<crate::flowspace::model::Hlvalue, TyperError> {
    use crate::translator::rtyper::rtyper::GenopResult;

    let Some(store_ll) = pointee else {
        return hop.inputarg(r_src, 1);
    };
    if hop.rtyper.getprimitiverepr(store_ll).is_err() {
        return hop.inputarg(r_src, 1);
    }
    match hop.inputarg(store_ll, 1) {
        Ok(v) => Ok(v),
        Err(err) => {
            if r_src.repr_class_id() == ReprClassId::IntegerRepr
                && matches!(store_ll, LowLevelType::Char | LowLevelType::UniChar)
            {
                let v = hop.inputarg(r_src, 1)?;
                hop.genop(
                    "cast_primitive",
                    vec![v],
                    GenopResult::LLType(store_ll.clone()),
                )
                .ok_or_else(|| TyperError::message("ptr::write: cast_primitive returned void"))
            } else {
                Err(err)
            }
        }
    }
}

/// Address operand of `raw_store`. A raw `*mut usize` is already an
/// integer address (`tyref_is_raw_pointer`); `cast_int_to_adr` is
/// `llmemory.cast_int_to_adr`.
fn dst_as_store_address(
    hop: &HighLevelOp,
    v: crate::flowspace::model::Hlvalue,
    ll: &LowLevelType,
) -> Result<crate::flowspace::model::Hlvalue, TyperError> {
    use crate::translator::rtyper::rtyper::GenopResult;

    match ll {
        LowLevelType::Address | LowLevelType::Ptr(_) => ptr_as_address(hop, v, ll),
        LowLevelType::Signed | LowLevelType::Unsigned => hop
            .genop(
                "cast_int_to_adr",
                vec![v],
                GenopResult::LLType(LowLevelType::Address),
            )
            .ok_or_else(|| TyperError::message("ptr::write: cast_int_to_adr returned void")),
        other => Err(TyperError::message(format!(
            "ptr::write: dst must be Ptr, Address, or an integer address, got {other:?}"
        ))),
    }
}

/// `cast_ptr_to_adr` when the operand is a `Ptr` (`raddress.py`
/// `pairtype(PtrRepr, AddressRepr).convert_from_to`). An `Address` is
/// already the llop's operand type (`rtype_raw_memcopy`).
fn ptr_as_address(
    hop: &HighLevelOp,
    v: crate::flowspace::model::Hlvalue,
    ll: &LowLevelType,
) -> Result<crate::flowspace::model::Hlvalue, TyperError> {
    use crate::translator::rtyper::rtyper::GenopResult;

    match ll {
        LowLevelType::Address => Ok(v),
        LowLevelType::Ptr(_) => hop
            .genop(
                "cast_ptr_to_adr",
                vec![v],
                GenopResult::LLType(LowLevelType::Address),
            )
            .ok_or_else(|| {
                TyperError::message("copy_nonoverlapping: cast_ptr_to_adr returned void")
            }),
        other => Err(TyperError::message(format!(
            "copy_nonoverlapping: src/dst must be Ptr or Address, got {other:?}"
        ))),
    }
}

/// Item whose `sizeof` scales `count`. `rgc.py` `ll_arraycopy` copies
/// `sizeof(TP.OF) * length`. Every Array — a `nolength` C pointer
/// (`rffi.py` `CCHARP`) included — sizes by `OF`. A varsize Struct
/// cannot be sized at `n=None` (`llmemory.py` `_sizeof_none`).
fn copy_nonoverlapping_item_type(pointee: &LowLevelType) -> Result<LowLevelType, TyperError> {
    let pointee = pointee.become_container();
    match pointee {
        LowLevelType::Array(arr) => Ok(arr.OF.become_container()),
        other if other._is_varsize() => Err(TyperError::message(format!(
            "copy_nonoverlapping: cannot size varsize pointee {}",
            other.short_name()
        ))),
        other => Ok(other),
    }
}

/// `rgc.ll_arraycopy`: `raw_memcopy(..., sizeof(TP.OF) * length)`.
fn scale_copy_count(
    hop: &HighLevelOp,
    src_ll: &LowLevelType,
    v_count: crate::flowspace::model::Hlvalue,
) -> Result<crate::flowspace::model::Hlvalue, TyperError> {
    use crate::flowspace::model::Hlvalue;
    use crate::translator::rtyper::lltypesystem::llmemory::sizeof;
    use crate::translator::rtyper::rtyper::GenopResult;

    let pointee = match src_ll {
        LowLevelType::Ptr(ptr) => LowLevelType::from(ptr.TO.clone()),
        LowLevelType::Address => LowLevelType::Char,
        other => {
            return Err(TyperError::message(format!(
                "copy_nonoverlapping: src must be a pointer, got {other:?}"
            )));
        }
    };
    let item = copy_nonoverlapping_item_type(&pointee)?;
    let size = sizeof(&item, None).map_err(TyperError::message)?;
    let c_size = HighLevelOp::inputconst(&LowLevelType::Signed, &size)?;
    hop.genop(
        "int_mul",
        vec![v_count, Hlvalue::Constant(c_size)],
        GenopResult::LLType(LowLevelType::Signed),
    )
    .ok_or_else(|| TyperError::message("copy_nonoverlapping: int_mul returned void"))
}

/// `std::ptr::null_mut::<T>()` / `null::<T>()` — the `lltype.nullptr`
/// analog (`rbuiltin.py` `rtype_const_result`) for the
/// `{core,std}.ptr.{null_mut,null}` host builtins.  Upstream routes
/// nullptr through `rtype_const_result` because its annotation is a
/// constant SomePtr; the pyre analyzer (`ptr_null_constant`) returns a
/// non-constant `SomeInstance(can_be_None=True)`, classed when the front
/// end spelled the GC pointee and classdef-less when unspelled, so the
/// value stays joinable with typed receivers of that class. The null
/// value is recovered here from the callable's definition:
/// `convert_const(None)` on the result repr is `null_instance()`
/// (`rclass.py` `InstanceRepr.convert_const` None arm). A spelling
/// constant is consumed at annotation; this typer ignores it.
///
/// A spelled `Ptr(GcArray)` wrapper annotates `SomePtr`
/// (`Bookkeeper::gcarray_wrapper_ptr_annotation`), so its result repr is
/// `PtrRepr` and the value is `nullptr(T)` itself (`rptr.py`), not an
/// instance's `None`.
fn rtype_ptr_null(hop: &HighLevelOp, kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::annotator::model::SomeValue;
    use crate::flowspace::model::Hlvalue;

    if matches!(&*hop.s_result.borrow(), Some(SomeValue::Ptr(_))) {
        return rtype_null_raw(hop, kwds_i);
    }

    hop.exception_cannot_occur()?;
    let r_result_borrow = hop.r_result.borrow();
    let r_result = r_result_borrow
        .as_ref()
        .ok_or_else(|| TyperError::message("rtype_ptr_null: r_result missing".to_string()))?;
    let c = crate::translator::rtyper::rmodel::inputconst(r_result.as_ref(), &ConstValue::None)?;
    Ok(Some(Hlvalue::Constant(c)))
}

/// `core.ptr.null_fn` — `lltype.nullptr(FuncType)` (`rptr.py`
/// `PtrRepr` over a function type). Untyped `ptr::null_fn()` annotates
/// `SomePtr`; a spelled `fn` / `Option<fn>` null is `s_None`
/// (`fn_null_constant`). A constant spelling argument is consumed at
/// annotation; `r_result` already carries that `FuncType` when the
/// annotation is `SomePtr`. Isolated `s_None` is `NoneRepr` Void;
/// `stamp_fn_ptr` stays on the dest (`setconcretetype` /
/// `translate_hl_to_ll`).
///
/// `ann_nullptr` is `immutablevalue`, so a constant annotation folds
/// through `rbuiltin.py` `rtype_const_result`. `history.getkind` of
/// `Ptr(FuncType)` is `'int'`; a Skip-path IntegerRepr is that bank
/// and the Constant is Signed 0.
fn rtype_null_fn(hop: &HighLevelOp, kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::annotator::model::SomeObjectTrait;
    use crate::flowspace::model::{ConstValue, Hlvalue};
    use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, PtrTarget, nullptr};

    hop.exception_cannot_occur()?;
    // `ann_nullptr` is `immutablevalue`; `rtype_const_result` folds that
    // constant when `r_result` is `Ptr(FuncType)`. A Skip-path IntegerRepr
    // (`history.getkind` of the same pointer is `'int'`) does not
    // `_contains_value` an `LLPtr`, so reconstruct Signed 0 below.
    let s_result_is_constant = hop
        .s_result
        .borrow()
        .as_ref()
        .is_some_and(|s| s.is_constant());
    if s_result_is_constant && let Ok(folded) = rtype_const_result(hop, kwds_i) {
        return Ok(folded);
    }
    let r_result_borrow = hop.r_result.borrow();
    let r_result = r_result_borrow
        .as_ref()
        .ok_or_else(|| TyperError::message("rtype_null_fn: r_result missing".to_string()))?;
    let ll = r_result.lowleveltype().clone();
    match &ll {
        LowLevelType::Ptr(ptr) => {
            let PtrTarget::Func(func) = &ptr.TO else {
                return Err(TyperError::message(format!(
                    "rtype_null_fn: result is not a function pointer, got {ll:?}"
                )));
            };
            let null =
                nullptr(LowLevelType::Func(Box::new(func.clone()))).map_err(TyperError::message)?;
            Ok(Some(Hlvalue::Constant(
                crate::flowspace::model::Constant::with_concretetype(
                    ConstValue::LLPtr(Box::new(null)),
                    ll,
                ),
            )))
        }
        LowLevelType::Signed | LowLevelType::Bool => Ok(Some(Hlvalue::Constant(
            crate::flowspace::model::Constant::with_concretetype(ConstValue::Int(0), ll),
        ))),
        LowLevelType::Unsigned => Ok(Some(Hlvalue::Constant(
            crate::flowspace::model::Constant::with_concretetype(ConstValue::UInt(0), ll),
        ))),
        _ => Err(TyperError::message(format!(
            "rtype_null_fn: result is not a pointer, got {ll:?}"
        ))),
    }
}

/// `core.ptr.null_raw` — `lltype.nullptr(T)` of a raw `Ptr` (`rptr.py`
/// `PtrRepr`), `lltype.nullptr(r_to.lowleveltype.TO)` of a flavor-raw
/// `InstanceRepr` (`rclass.py` / `rpbc.py` None → instance conversion),
/// or `llmemory.NULL` when the result is `Address` (`raddress.py`
/// `AddressRepr`). A constant class-root argument is consumed at
/// annotation (`raw_ptr_null_constant`); `r_result` already carries
/// that `Ptr` / `InstanceRepr` / `Address`. The `Ptr` arm covers both
/// `SomePtr(Ptr(Struct raw))` and a flavor-raw `InstanceRepr` whose
/// `lowleveltype` is `Ptr` to a raw struct.
fn rtype_null_raw(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::flowspace::model::{ConstValue, Hlvalue};
    use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, nullptr};

    hop.exception_cannot_occur()?;
    let r_result_borrow = hop.r_result.borrow();
    let r_result = r_result_borrow
        .as_ref()
        .ok_or_else(|| TyperError::message("rtype_null_raw: r_result missing".to_string()))?;
    let ll = r_result.lowleveltype().clone();
    match &ll {
        LowLevelType::Ptr(ptr) => {
            let null = nullptr(LowLevelType::from(ptr.TO.clone())).map_err(TyperError::message)?;
            Ok(Some(Hlvalue::Constant(
                crate::flowspace::model::Constant::with_concretetype(
                    ConstValue::LLPtr(Box::new(null)),
                    ll,
                ),
            )))
        }
        LowLevelType::Address => Ok(Some(Hlvalue::Constant(
            crate::flowspace::model::Constant::with_concretetype(
                ConstValue::LLAddress(
                    crate::translator::rtyper::lltypesystem::lltype::_address::Null,
                ),
                ll,
            ),
        ))),
        _ => Err(TyperError::message(format!(
            "rtype_null_raw: result is not a raw pointer or Address, got {ll:?}"
        ))),
    }
}

/// Empty-string constructors — `String::new()` / `String::with_capacity(n)`
/// / `Wtf8Buf::new()` / `Wtf8Buf::with_capacity(n)`.  The annotator's
/// `string_constructor` (`annotator/builtin.rs`) shells all four to an empty
/// `SomeString`, so the rtyper folds them to the interned empty `rpy_string`
/// constant (`ByteStr([])` → `StringRepr::convert_const` →
/// `const_str_cache_llstr`).  A capacity argument does not affect the empty
/// content and is dropped: the string value model is immutable, so a later
/// append yields a fresh string rather than mutating this initial value.
fn rtype_empty_string_ctor(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::flowspace::model::Hlvalue;

    hop.exception_cannot_occur()?;
    let r_result_borrow = hop.r_result.borrow();
    let r_result = r_result_borrow.as_ref().ok_or_else(|| {
        TyperError::message("rtype_empty_string_ctor: r_result missing".to_string())
    })?;
    let c = crate::translator::rtyper::rmodel::inputconst(
        r_result.as_ref(),
        &ConstValue::ByteStr(Vec::new()),
    )?;
    Ok(Some(Hlvalue::Constant(c)))
}

/// RPython `@typer_for(lltype.typeOf)` / `@typer_for(lltype.nullptr)` /
/// `@typer_for(lltype.getRuntimeTypeInfo)` / `@typer_for(lltype.Ptr)`
/// (rbuiltin.py). Single shared body — the result annotation
/// is constant by the time these typers fire, so the typed result is
/// just `inputconst(r_result.lowleveltype, s_result.const)`.
///
/// ```python
/// def rtype_const_result(hop):
///     hop.exception_cannot_occur()
///     return hop.inputconst(hop.r_result.lowleveltype, hop.s_result.const)
/// ```
///
/// Note on dispatch reach: `front::mir` synthesises most `lltype.*`
/// ops directly (no HostObject lookup on the production path).
/// Registration below mirrors upstream's
/// `BUILTIN_TYPER` shape structurally; dispatch flips on once the
/// M2.5g extern-Rust-helper walker lands.
pub fn rtype_const_result(hop: &HighLevelOp, kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::flowspace::model::Hlvalue;

    takes_only_hop("rtype_const_result", kwds_i)?;
    hop.exception_cannot_occur()?;
    let const_val = hop
        .s_result
        .borrow()
        .as_ref()
        .and_then(|s| s.const_().cloned())
        .ok_or_else(|| {
            TyperError::message("rtype_const_result: s_result is not a constant".to_string())
        })?;
    let lltype = {
        let r_result_borrow = hop.r_result.borrow();
        let r_result = r_result_borrow.as_ref().ok_or_else(|| {
            TyperError::message("rtype_const_result: r_result missing".to_string())
        })?;
        r_result.lowleveltype().clone()
    };
    let c = HighLevelOp::inputconst(&lltype, &const_val)?;
    Ok(Some(Hlvalue::Constant(c)))
}

/// Pointer reprs `rtype_cast_ptr_to_int` consumes without the InstanceRepr
/// swap: `PtrRepr` (`rptr.py`) and `RustVecRepr`, whose lowleveltype is
/// `Ptr(Struct(raw) "RustVec")`.
fn repr_is_ptr_to_int_origin(r: &dyn Repr) -> bool {
    matches!(
        r.repr_class_id(),
        ReprClassId::PtrRepr | ReprClassId::RustVecRepr
    )
}

/// RPython `@typer_for(lltype.cast_ptr_to_int)` (rbuiltin.py):
///
/// ```python
/// @typer_for(lltype.cast_ptr_to_int)
/// def rtype_cast_ptr_to_int(hop):
///     assert isinstance(hop.args_r[0], rptr.PtrRepr)
///     vlist = hop.inputargs(hop.args_r[0])
///     hop.exception_cannot_occur()
///     return hop.genop('cast_ptr_to_int', vlist,
///                      resulttype=lltype.Signed)
/// ```
///
/// Reached via `simple_call(lltype.cast_ptr_to_int, p) →
/// BuiltinFunctionRepr.rtype_simple_call → BUILTIN_TYPER[lltype.\
/// cast_ptr_to_int]` per `rbuiltin.py` registry pattern.
/// `front::mir` lowers `expr as i64` for a Ref-typed source into
/// `Call { target: FunctionPath { segments: ["rpython", "rtyper",
/// "lltypesystem", "lltype", "cast_ptr_to_int"], fun_decl_id: None },
/// args: [operand] }`,
/// picked up by the flowspace_adapter's module-qualified FunctionPath
/// resolver → HOST_ENV.import_module(...).module_get("cast_ptr_to_int")
/// → BUILTIN_TYPER lookup.
pub fn rtype_cast_ptr_to_int(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::flowspace::model::Hlvalue;
    use crate::translator::rtyper::rmodel::PtrRepr;
    use crate::translator::rtyper::rtyper::{ConvertedTo, GenopResult};

    // `cast_ptr_to_int` is a LOW-LEVEL op (emitted for `expr as i64`
    // on a Ref source, see the doc above): its operand must reach the
    // typer as a `PtrRepr`.  This block relabels a late-arriving
    // `InstanceRepr` operand to `PtrRepr` via its `concretetype`
    // (`InstanceRepr.lowleveltype` IS `Ptr(GcStruct(OBJECT))`,
    // rclass.py/477).  A low-level struct param whose annotation
    // already carries a `SomeValue::Ptr` lands as `PtrRepr` directly
    // (`rmodel.rs`'s `SomeValue::Ptr → PtrRepr`); the swap is
    // load-bearing for low-level operands that reach the typer as
    // `InstanceRepr` instead.
    //
    // Scope caveat (do NOT mis-read this as "drive every struct to
    // SomePtr"): RPython sets the annotation node by ORIGIN, not by
    // eventual LL type.  A value born in the lltype universe
    // (`lltype.malloc` / `GcStruct` / `rffi.CStruct`) is `SomePtr` from
    // annotation (`llannotation.py:185`, `lltype.py`); an  allow-line-citation
    // RPython class instance — and a host-struct method RECEIVER, which
    // is USED like one (classdef-mediated `getattr`/method dispatch,
    // `signature.py` `annotationoftype → SomeInstance`) — is
    // `SomeInstance(ClassDef)` at annotation and only lowered to
    // `Ptr(GcStruct(OBJECT))` at the rtyper.  `SomePtr.getattr` cannot
    // resolve a class-owned host method (PtrRepr → `_nofield`), so
    // annotating a receiver as `SomePtr` is lateral.  Narrowing a
    // receiver to a real `SomeInstance(ClassDef)` is a SEPARATE
    // convergence path (call-propagation / bind_self, gated on a
    // registered host ClassDef origin) — not this gate.
    //
    // Progression gate: once every `cast_ptr_to_int` OPERAND already
    // reaches the typer as a registered low-level `PtrRepr` (NOT that
    // every reachable struct lifts to SomePtr), the swap can be deleted
    // in favour of the line-by-line `rbuiltin.py` `rtype_cast_ptr_to_int` port below.
    let producer_set_someptr = matches!(
        hop.args_v.borrow()[0].clone(),
        Hlvalue::Variable(ref var) if matches!(
            var.annotation.borrow().as_deref(),
            Some(SomeValue::Ptr(_))
        )
    );
    let needs_swap = hop.args_r.borrow()[0]
        .as_ref()
        .is_some_and(|r| !repr_is_ptr_to_int_origin(r.as_ref()));
    if producer_set_someptr {
        debug_assert!(
            !needs_swap,
            "rtype_cast_ptr_to_int: producer-set SomePtr operand reached the typer \
             without args_r[0] resolving to PtrRepr (rtyper makerepr path broken; \
             see rmodel.rs:2545 SomeValue::Ptr → PtrRepr wiring)",
        );
    }
    if needs_swap {
        let v = hop.args_v.borrow()[0].clone();
        let concrete = match &v {
            Hlvalue::Variable(var) => var.concretetype(),
            Hlvalue::Constant(c) => c.concretetype.clone(),
        };
        let ptr = match concrete {
            Some(LowLevelType::Ptr(p)) => *p,
            other => {
                return Err(TyperError::message(format!(
                    "rtype_cast_ptr_to_int: operand concretetype must be Ptr(...) for \
                     late InstanceRepr→PtrRepr swap (typed-ref-someptr-followup-epic \
                     fallback path), got {other:?}"
                )));
            }
        };
        hop.args_r.borrow_mut()[0] = Some(Arc::new(PtrRepr::new(ptr)) as Arc<dyn Repr>);
    }

    let r_arg1 = arg_repr(hop, 0)?;
    // RPython `rbuiltin.py rtype_cast_ptr_to_int` asserts
    // `isinstance(hop.args_r[0], rptr.PtrRepr)`. `RustVecRepr`'s
    // lowleveltype is `Ptr(Struct(raw) "RustVec")`, the same pointer
    // origin.
    assert!(
        repr_is_ptr_to_int_origin(r_arg1.as_ref()),
        "rtype_cast_ptr_to_int: hop.args_r[0] must be a pointer repr after \
         InstanceRepr→PtrRepr relabel, got {:?}",
        r_arg1.repr_class_id()
    );
    let vlist = hop.inputargs(vec![ConvertedTo::Repr(r_arg1.as_ref())])?;
    hop.exception_cannot_occur()?;
    Ok(hop.genop(
        "cast_ptr_to_int",
        vlist,
        GenopResult::LLType(LowLevelType::Signed),
    ))
}

/// RPython `rtyper.py:478-481` — internal renaming op the rtyper
/// emits to copy a value into a fresh result variable while
/// preserving its lltype.  `front::mir` lowers identity /
/// source-type-unknown casts to `OpKind::UnaryOp { op: "same_as",
/// result_ty, .. }` so the target `ValueType` propagates through the
/// graph (RPython has no `expr as T` syntax — pyre adds it as a Rust
/// adaptation).  The
/// `unsimplify::split_block` Void-variable recreation
/// (unsimplify.rs) and the post-rtyper backendopt pipeline
/// (constfold / removenoops / storesink / inline) also generate
/// `same_as`.  Lift the operand's repr, inputargs through that repr.
pub fn rtype_same_as(hop: &HighLevelOp) -> RTypeResult {
    use crate::translator::rtyper::rtyper::GenopResult;

    let r_arg1 = arg_repr(hop, 0)?;
    let lltype = r_arg1.lowleveltype().clone();
    let vlist = hop.inputargs(vec![ConvertedTo::Repr(r_arg1.as_ref())])?;
    hop.exception_cannot_occur()?;
    Ok(hop.genop("same_as", vlist, GenopResult::LLType(lltype)))
}

/// RPython `rbuiltin.py @typer_for(lltype.cast_int_to_ptr)`.
///
/// ```python
/// @typer_for(lltype.cast_int_to_ptr)
/// def rtype_cast_int_to_ptr(hop):
///     assert hop.args_s[0].is_constant()
///     v_type, v_input = hop.inputargs(lltype.Void, lltype.Signed)
///     hop.exception_cannot_occur()
///     return hop.genop('cast_int_to_ptr', [v_input],
///                      resulttype=hop.r_result.lowleveltype)
/// ```
///
/// Upstream takes a 2-arg `simple_call(lltype.cast_int_to_ptr, T,
/// v_int)` shape — `args_s[0]` is the constant target type `T`
/// (Void-typed at LL, just a marker) and `args_s[1]` is the
/// integer value.  `rtype_cast_int_to_ptr` then calls
/// `hop.inputargs(lltype.Void, lltype.Signed)` (`rbuiltin.py`)
/// and genops only `v_input`.
///
/// A static whose Rust type is `usize` and which holds the address of a
/// prebuilt GC object is a constant of that object, a `GCREF`, so the cast of
/// its value to a GC pointer is `cast_opaque_ptr`.
pub fn rtype_cast_int_to_ptr(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::annotator::model::SomeObjectTrait;
    use crate::translator::rtyper::rtyper::{ConvertedTo, GenopResult};

    {
        let args_s = hop.args_s.borrow();
        let s0 = args_s.first().ok_or_else(|| {
            TyperError::message("rtype_cast_int_to_ptr: hop.args_s[0] missing".to_string())
        })?;
        if !s0.is_constant() {
            return Err(TyperError::message(
                "rtype_cast_int_to_ptr: hop.args_s[0] must be a constant".to_string(),
            ));
        }
    }
    let gcref = crate::translator::rtyper::lltypesystem::lltype::GCREF.clone();
    if *arg_repr(hop, 1)?.lowleveltype() == gcref {
        return rtype_cast_opaque_ptr(hop, _kwds_i);
    }
    let vlist = hop.inputargs(vec![
        ConvertedTo::LowLevelType(&LowLevelType::Void),
        ConvertedTo::LowLevelType(&LowLevelType::Signed),
    ])?;
    hop.exception_cannot_occur()?;
    let v_input = vlist
        .into_iter()
        .nth(1)
        .ok_or_else(|| TyperError::message("rtype_cast_int_to_ptr: missing v_input".to_string()))?;
    let lltype = {
        let r_result_borrow = hop.r_result.borrow();
        r_result_borrow
            .as_ref()
            .ok_or_else(|| {
                TyperError::message("rtype_cast_int_to_ptr: r_result missing".to_string())
            })?
            .lowleveltype()
            .clone()
    };
    Ok(hop.genop(
        "cast_int_to_ptr",
        vec![v_input],
        GenopResult::LLType(lltype),
    ))
}

/// `ForceCastEntry.specialize_call` (`ll2ctypes.py`):
/// `exception_cannot_occur`, `inputarg(args_r[1], 1)`,
/// `genop('force_cast', [v_arg], RESTYPE)`.
pub fn rtype_force_cast(hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
    use crate::translator::rtyper::rtyper::GenopResult;

    hop.exception_cannot_occur()?;
    let restype = lowleveltype_const_arg(hop, 0, "force_cast: RESTYPE")?;
    let r_arg = arg_repr(hop, 1)?;
    let v_arg = hop.inputarg(&r_arg, 1)?;
    Ok(hop.genop("force_cast", vec![v_arg], GenopResult::LLType(restype)))
}

/// The `LowLevelType` that argument `index` is annotated as a constant of.
fn lowleveltype_const_arg(
    hop: &HighLevelOp,
    index: usize,
    what: &str,
) -> Result<LowLevelType, TyperError> {
    use crate::annotator::model::SomeObjectTrait;

    let args_s = hop.args_s.borrow();
    let s_type = args_s
        .get(index)
        .ok_or_else(|| TyperError::message(format!("{what} is missing")))?;
    if !s_type.is_constant() {
        return Err(TyperError::message(format!("{what} is not constant")));
    }
    let Some(ConstValue::LowLevelType(ty)) = s_type.const_() else {
        return Err(TyperError::message(format!(
            "{what}.const is not a LowLevelType"
        )));
    };
    Ok((**ty).clone())
}

/// [`crate::runtime_names::shims::CAST_SIGNED_TO_UNSIGNED`]`(SRC, DST, x)`.
///
/// `rlist.py` `rtype_getitem` picks its helper on `hop.args_s[1].nonneg`, and
/// this picks the operation the same way. A non-negative `x` has no bit set
/// above `DST`, so it is `cast_int_to_uint`. Any other `x` goes through a `DST`
/// value: `jtransform.py` `Transformer._int_to_int_cast` turns that
/// `force_cast` into `int_and` with the mask of `DST`.
///
/// An unsigned annotation is always nonneg and says nothing about the `SRC`
/// value in the word, so it does not count.
fn rtype_cast_signed_to_unsigned(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    use crate::translator::rtyper::lltypesystem::rffi::size_and_sign;
    use crate::translator::rtyper::rint::getintegerrepr;
    use crate::translator::rtyper::rtyper::GenopResult;

    hop.exception_cannot_occur()?;
    let src = lowleveltype_const_arg(hop, 0, "cast_signed_to_unsigned: SRC")?;
    let dst = lowleveltype_const_arg(hop, 1, "cast_signed_to_unsigned: DST")?;
    let (src_size, src_unsigned) = size_and_sign(&src)?;
    let (dst_size, dst_unsigned) = size_and_sign(&dst)?;
    let (signed_size, _) = size_and_sign(&LowLevelType::Signed)?;
    if src_unsigned || !dst_unsigned || src_size != dst_size || src_size >= signed_size {
        return Err(TyperError::message(format!(
            "cast_signed_to_unsigned: {src:?} -> {dst:?} is not a same-width \
             signed to unsigned cast narrower than Signed"
        )));
    }
    let nonneg = matches!(
        hop.args_s.borrow().get(2),
        Some(crate::annotator::model::SomeValue::Integer(s_x)) if s_x.nonneg && !s_x.unsigned
    );
    let v_x = hop.inputarg(ConvertedTo::LowLevelType(&LowLevelType::Signed), 2)?;
    if nonneg {
        return Ok(hop.genop(
            "cast_int_to_uint",
            vec![v_x],
            GenopResult::LLType(LowLevelType::Unsigned),
        ));
    }
    let v_dst = hop
        .genop("force_cast", vec![v_x], GenopResult::LLType(dst.clone()))
        .ok_or_else(|| TyperError::message("cast_signed_to_unsigned: DST is Void"))?;
    hop.llops
        .borrow_mut()
        .convertvar(
            v_dst,
            getintegerrepr(&dst).as_ref(),
            getintegerrepr(&LowLevelType::Unsigned).as_ref(),
        )
        .map(Some)
}

/// Typer for both front-end pointer-cast markers — the
/// `__cast_instance_intrinsic` downcast narrow (#298) and the
/// `__cast_address_intrinsic` erasure.  Either way the annotator has already
/// decided the result's `InstanceRepr` (the target root, or the
/// classdef-less shell), so `hop.r_result` names the destination and the
/// call lowers to a `cast_pointer` of the pointer operand to that
/// lowleveltype.  This mirrors `pairtype(InstanceRepr,
/// InstanceRepr).convert_from_to` (rclass.py) — the same
/// `genop('cast_pointer', [v], resulttype=r_ins2.lowleveltype)` it emits
/// for the `r_ins1.classdef is None` (classdef-less → concrete) arm, run
/// in one direction by the narrow and the other by the erasure.
/// `args[0]` is the pointer operand; the narrow's `args[1]` is the
/// constant root name. The annotator peels a pointer
/// `#[repr(transparent)]` wrapper
/// (`Bookkeeper::peel_transparent_cast_root`); dest lltype is
/// `hop.r_result` (`rclass.py` `ll_cast_to_object` / `lltype.py`
/// `cast_pointer` of the same pointer).
pub fn rtype_cast_instance_intrinsic(
    hop: &HighLevelOp,
    _kwds_i: &HashMap<String, usize>,
) -> RTypeResult {
    use crate::translator::rtyper::rtuple::TupleRepr;
    use crate::translator::rtyper::rtyper::GenopResult;

    // Dead Result::Err CAST of a constant Ok payload
    // (`try_wrap_constant_enum_cast`). `translate_no_return_value`
    // (`rtyper.py`) sets Void when the typer returns None.
    if matches!(hop.s_result.borrow().as_ref(), Some(SomeValue::Impossible)) {
        hop.exception_cannot_occur()?;
        return Ok(None);
    }

    let r_result = rtype_cast_instance_dest_repr(hop)?;
    let result_lltype = r_result.lowleveltype().clone();
    // Validated operand extraction: a malformed call (wrong arity)
    // surfaces a `TyperError` here instead of panicking on a raw
    // `args_v[0]` index, matching the other typers in this module.
    let r_arg0 = arg_repr(hop, 0)?;
    let gcref = crate::translator::rtyper::lltypesystem::lltype::GCREF.clone();
    // `CastObjectToPtrEntry.specialize_call` (`annlowlevel.py`): a
    // `NoneRepr` operand is `lltype.nullptr(PTR.TO)`, and `rerased.py`
    // `_rtype_erase` yields the same for GCREF. A cast of the Void operand
    // would define its result from no value. Any other Void operand (an
    // empty tuple, a prebuilt constant) is not a pointer.
    if r_arg0.repr_class_id() == ReprClassId::NoneRepr
        && let LowLevelType::Ptr(dest) = &result_lltype
    {
        hop.exception_cannot_occur()?;
        return Ok(Some(Hlvalue::Constant(Constant::with_concretetype(
            ConstValue::LLPtr(Box::new(dest._defl())),
            result_lltype,
        ))));
    }
    // `assert isinstance(v_arg.concretetype, T)`.
    if r_arg0.lowleveltype() == &LowLevelType::Void && matches!(result_lltype, LowLevelType::Ptr(_))
    {
        return Err(TyperError::message(format!(
            "rtype_cast_instance_intrinsic: Void operand {} is not a pointer",
            r_arg0.repr_string()
        )));
    }
    // A `Char` is not a pointer. A one-character string reaches its `STR`
    // through `pairtype(AbstractCharRepr, AbstractStringRepr).convert_from_to`
    // (`rstr.py`), or `convert_const` when it is a literal.
    let r_arg0: Arc<dyn Repr> = if r_arg0.repr_class_id() == ReprClassId::CharRepr
        && matches!(result_lltype, LowLevelType::Ptr(_))
    {
        crate::translator::rtyper::rstr::string_repr()
    } else {
        r_arg0
    };
    let v_ptr = hop.inputarg(&r_arg0, 0)?;
    // `TupleRepr.convert_from_to` (`rtuple.py`) returns the value
    // unchanged when the two tuple reprs have the same lowleveltype.
    // Project the data word only when the destination is a different
    // representation — an instance dest, matching the annotator.
    if r_arg0.lowleveltype() == &result_lltype {
        hop.exception_cannot_occur()?;
        return Ok(Some(v_ptr));
    }
    // Residual fat `&dyn` / `Box<dyn>`: the hop operand is the two-word
    // tuple (`dyn_fat_field_annotation`). The identity check above is
    // `TupleRepr.convert_from_to`; this projection therefore runs only
    // for an instance destination. `rclass.py` `ll_cast_to_object` /
    // `cast_instance` take the instance word; `TupleRepr.getitem`
    // (`rtuple.py`) projects that data word. The residual Call's fat
    // argument stays whole (`front::dyn_fat`).
    let s0 = hop.args_s.borrow().first().cloned();
    let (r_arg0, v_ptr) = if s0
        .as_ref()
        .is_some_and(|s| crate::annotator::classdesc::dyn_fat_tuple_data_item(s).is_some())
    {
        let any_r: &dyn std::any::Any = r_arg0.as_ref();
        let r_tup = any_r.downcast_ref::<TupleRepr>().ok_or_else(|| {
            TyperError::message(
                "rtype_cast_instance_intrinsic: dyn-fat tuple operand is not TupleRepr",
            )
        })?;
        let index = crate::fat_ptr_layout::probe().word_index(false) as usize;
        let r_item = r_tup.external_items_r.get(index).cloned().ok_or_else(|| {
            TyperError::message(format!(
                "rtype_cast_instance_intrinsic: dyn-fat data index {index} out of range"
            ))
        })?;
        let v_data = {
            let mut llops = hop.llops.borrow_mut();
            r_tup.getitem(&mut llops, v_ptr, index)?
        };
        (r_item, v_data)
    } else {
        (r_arg0, v_ptr)
    };
    hop.exception_cannot_occur()?;
    if r_arg0.lowleveltype() == &result_lltype {
        return Ok(Some(v_ptr));
    }
    // Primitive → raw `Ptr` is `cast_int_to_ptr` (`rbuiltin.py` `gen_cast`).
    // Unsigned first `cast_uint_to_int`. A GC pointer to a raw dest is
    // not this arm (`lltype.castable` / `rgcref.py`).
    if matches!(
        r_arg0.lowleveltype(),
        LowLevelType::Signed | LowLevelType::Unsigned
    ) && let LowLevelType::Ptr(dest) = &result_lltype
        && dest._gckind() == crate::translator::rtyper::lltypesystem::lltype::GcKind::Raw
    {
        let mut llops = hop.llops.borrow_mut();
        return Ok(Some(gen_cast(&mut llops, &result_lltype, v_ptr)?));
    }
    // Unrelated raw owners share one address word. `cast_pointer` requires
    // a parent chain (`lltype.castable`); `rffi.cast` of a raw pointer is
    // `ForceCastEntry.specialize_call` (`ll2ctypes.py`), one `force_cast`.
    if let (LowLevelType::Ptr(cur), LowLevelType::Ptr(dest)) =
        (r_arg0.lowleveltype(), &result_lltype)
        && cur._gckind() == crate::translator::rtyper::lltypesystem::lltype::GcKind::Raw
        && dest._gckind() == crate::translator::rtyper::lltypesystem::lltype::GcKind::Raw
        && crate::translator::rtyper::lltypesystem::lltype::castable(dest, cur).is_err()
    {
        return Ok(hop.genop(
            "force_cast",
            vec![v_ptr],
            GenopResult::LLType(result_lltype),
        ));
    }
    // RPython `rmodel.externalvsinternal(..., gcref=True)` converts a
    // concrete GC pointer to/from llmemory.GCREF with `cast_opaque_ptr`
    // (`rgcref.py __extend__`).  The same marker also carries ordinary
    // class-pointer narrows, which remain `cast_pointer` per rclass.py.
    // `cast_pointer` is legal only between related structs: upstream decides
    // that with `castable(PTRTYPE, CURTYPE)` (`lltype.py`), which
    // raises `InvalidCast` for an unrelated pair.  An unrelated pair of GC
    // pointers is exactly the erasure RPython routes through
    // `llmemory.GCREF` — `pairtype(Repr, GCRefRepr).convert_from_to` casts
    // the source to GCREF and `pairtype(GCRefRepr, Repr).convert_from_to`
    // casts GCREF to the destination (`rgcref.py`).  Call those two
    // ported functions rather than re-emitting their ops, so a destination
    // that is not a GC pointer refuses here as it does upstream instead of
    // producing an invalid `cast_pointer`.
    if r_arg0.lowleveltype() != &gcref
        && result_lltype != gcref
        && let (LowLevelType::Ptr(cur), LowLevelType::Ptr(dest)) =
            (r_arg0.lowleveltype(), &result_lltype)
        && crate::translator::rtyper::lltypesystem::lltype::castable(dest, cur).is_err()
    {
        use crate::translator::rtyper::lltypesystem::rgcref::{
            GCRefRepr, pair_gcref_repr_convert_from_to, pair_repr_gcref_convert_from_to,
        };
        let r_gcref = GCRefRepr::make(r_arg0.clone(), &hop.rtyper.gcrefreprcache) as Arc<dyn Repr>;
        let mut llops = hop.llops.borrow_mut();
        let Some(v_gcref) =
            pair_repr_gcref_convert_from_to(r_arg0.as_ref(), r_gcref.as_ref(), &v_ptr, &mut llops)?
        else {
            return Err(TyperError::message(
                "rtype_cast_instance_intrinsic: conversion to GCREF produced no value",
            ));
        };
        let Some(v_result) = pair_gcref_repr_convert_from_to(
            r_gcref.as_ref(),
            r_result.as_ref(),
            &v_gcref,
            &mut llops,
        )?
        else {
            return Err(TyperError::message(format!(
                "rtype_cast_instance_intrinsic: {:?} is not castable from {:?} and \
                 pairtype(GCRefRepr, Repr).convert_from_to refuses a non-GC destination",
                result_lltype,
                r_arg0.lowleveltype(),
            )));
        };
        return Ok(Some(v_result));
    }
    let opname = if r_arg0.lowleveltype() == &gcref || result_lltype == gcref {
        "cast_opaque_ptr"
    } else {
        "cast_pointer"
    };
    Ok(hop.genop(opname, vec![v_ptr], GenopResult::LLType(result_lltype)))
}

/// Dest repr of `__cast_instance_intrinsic`.
///
/// `hop.r_result` is the annotator's intern. The analyser peels a
/// pointer `#[repr(transparent)]` wrapper
/// (`Bookkeeper::peel_transparent_cast_root`) before ClassDef lookup,
/// so this is already the inner (`rclass.py` `ll_cast_to_object`).
fn rtype_cast_instance_dest_repr(hop: &HighLevelOp) -> Result<Arc<dyn Repr>, TyperError> {
    hop.r_result
        .borrow()
        .as_ref()
        .cloned()
        .ok_or_else(|| TyperError::message("rtype_cast_instance_intrinsic: missing r_result"))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::annotator::model::{SomeBuiltin, SomeBuiltinMethod};
    use crate::flowspace::model::HostObject;
    use crate::test_support::rtyping::{
        called_function, empty_llops, initialized_rtyper, operation, typed_var,
    };
    use crate::translator::rtyper::debug::{rtype_ll_assert, rtype_ll_assert_not_none};

    fn host_bltin(name: &str) -> HostObject {
        HostObject::new_builtin_callable(name)
    }

    #[test]
    fn builtin_function_repr_has_void_lowleveltype() {
        let r = BuiltinFunctionRepr::new(host_bltin("len"));
        assert_eq!(r.lowleveltype(), &LowLevelType::Void);
        assert_eq!(r.class_name(), "BuiltinFunctionRepr");
        assert_eq!(r.repr_class_id(), ReprClassId::BuiltinFunctionRepr);
    }

    #[test]
    fn builtin_function_repr_convert_const_default_preserves_value_on_void() {
        // Upstream `Repr.convert_const` default (`rmodel.py`) keeps
        // the Python value; `Void._contains_value` (lltype.py)
        // accepts anything, so Void-typed reprs pass through the value
        // unchanged. No `BuiltinFunctionRepr.convert_const` override
        // exists upstream (rbuiltin.py).
        let r = BuiltinFunctionRepr::new(host_bltin("len"));
        let c = r.convert_const(&ConstValue::Int(42)).unwrap();
        assert_eq!(c.concretetype, Some(LowLevelType::Void));
        assert!(matches!(c.value, ConstValue::Int(42)));
    }

    #[test]
    fn somebuiltin_rtyper_makerepr_constant_branch_returns_builtin_function_repr() {
        let mut s = SomeBuiltin::new("len", None, None);
        // Populate `const_box` so `is_constant()` succeeds.
        s.base.const_box = Some(Constant::new(ConstValue::HostObject(host_bltin("len"))));
        let r = somebuiltin_rtyper_makerepr(&s).unwrap();
        assert_eq!(r.class_name(), "BuiltinFunctionRepr");
    }

    #[test]
    fn somebuiltin_rtyper_makerepr_non_constant_branch_errors() {
        // No const_box set → upstream raises `TyperError("non-constant built-in function!")`.
        let s = SomeBuiltin::new("len", None, None);
        let err = somebuiltin_rtyper_makerepr(&s).unwrap_err();
        assert!(err.to_string().contains("non-constant built-in function"));
    }

    fn dummy_rtyper() -> RPythonTyper {
        use crate::annotator::annrpython::RPythonAnnotator;
        let ann = RPythonAnnotator::new(None, None, None, false);
        RPythonTyper::new(&ann)
    }

    #[test]
    fn somebuiltinmethod_rtyper_makerepr_builds_builtin_method_repr_with_self_repr() {
        use crate::annotator::model::SomeInteger;
        let rtyper = dummy_rtyper();
        // s_self = SomeInteger → self_repr = IntegerRepr(Signed).
        let s_self = SomeValue::Integer(SomeInteger::new(false, false));
        let s_method = SomeBuiltinMethod::new("foo", s_self, "foo");
        let r = somebuiltinmethod_rtyper_makerepr(&s_method, &rtyper).unwrap();
        assert_eq!(r.class_name(), "BuiltinMethodRepr");
        assert_eq!(r.repr_class_id(), ReprClassId::BuiltinMethodRepr);
        // lowleveltype mirrors the receiver's repr (IntegerRepr → Signed).
        assert_eq!(r.lowleveltype(), &LowLevelType::Signed);
    }

    #[test]
    fn builtin_method_repr_convert_const_rejects_non_hostobject() {
        use crate::annotator::model::SomeInteger;
        let rtyper = dummy_rtyper();
        let s_self = SomeValue::Integer(SomeInteger::new(false, false));
        let repr = BuiltinMethodRepr::new(&rtyper, Rc::new(s_self), "foo".into()).unwrap();
        let err = repr.convert_const(&ConstValue::Int(42)).unwrap_err();
        assert!(err.to_string().contains("expected HostObject bound method"));
    }

    #[test]
    fn builtin_method_repr_convert_const_rejects_hostobject_not_bound_method() {
        use crate::annotator::model::SomeInteger;
        let rtyper = dummy_rtyper();
        let s_self = SomeValue::Integer(SomeInteger::new(false, false));
        let repr = BuiltinMethodRepr::new(&rtyper, Rc::new(s_self), "foo".into()).unwrap();
        // A plain builtin HostObject (not a bound method) → error.
        let err = repr
            .convert_const(&ConstValue::HostObject(host_bltin("len")))
            .unwrap_err();
        assert!(err.to_string().contains("HostObject is not a bound method"));
    }

    fn noop_typer(_hop: &HighLevelOp, _kwds_i: &HashMap<String, usize>) -> RTypeResult {
        Ok(None)
    }

    #[test]
    fn typer_for_registers_and_lookup_typer_reads_back() {
        let key = host_bltin("rbuiltin_test_registers_and_reads_back");
        assert!(lookup_typer(&key).is_none());
        typer_for(key.clone(), noop_typer);
        assert!(lookup_typer(&key).is_some());
    }

    #[test]
    fn findbltintyper_returns_registered_typer() {
        let key = host_bltin("rbuiltin_test_findbltintyper_returns_registered");
        typer_for(key.clone(), noop_typer);
        let repr = BuiltinFunctionRepr::new(key);
        let f = repr.findbltintyper().expect("typer found");
        // Function pointers compare by address — registered fn must
        // match `noop_typer`.
        assert!(std::ptr::eq(f as *const (), noop_typer as *const ()));
    }

    #[test]
    fn findbltintyper_unknown_host_raises_typererror() {
        // HostObject with no registry entry and not ConstValue::LLPtr
        // (so extregistry::is_registered returns false) → upstream
        // `TyperError("don't know about built-in function %r" % ...)`.
        let key = host_bltin("rbuiltin_test_findbltintyper_unknown_host");
        let repr = BuiltinFunctionRepr::new(key);
        let err = repr.findbltintyper().unwrap_err();
        assert!(
            err.to_string()
                .contains("don't know about built-in function")
        );
    }

    #[test]
    fn gc_alloc_failed_pending_rtypes_to_constant_false() {
        assert!(lookup_typer_by_qualname("gc_alloc_failed_pending").is_some());
        assert!(lookup_typer_by_qualname("pyre_object.gc_hook.gc_alloc_failed_pending").is_some());
    }

    #[test]
    fn lookup_typer_by_qualname_resolves_box_into_raw() {
        assert!(lookup_typer_by_qualname("Box.into_raw").is_some());
        assert!(lookup_typer_by_qualname("boxed.Box.into_raw").is_some());
        assert!(lookup_typer_by_qualname("Box.from_raw").is_some());
        assert!(lookup_typer_by_qualname("Box.new").is_some());
        assert!(lookup_typer_by_qualname("Box.clone").is_some());
        assert!(lookup_typer_by_qualname("is_possibly_shadowing").is_some());
        assert!(lookup_typer_by_qualname("sys_exc_info_code").is_some());
        assert!(lookup_typer_by_qualname("dummy_family").is_some());
        assert!(lookup_typer_by_qualname("error.pin").is_some());
    }

    pub(crate) fn dummy_hop() -> HighLevelOp {
        use crate::annotator::annrpython::RPythonAnnotator;
        use crate::flowspace::model::{SpaceOperation, Variable};
        use crate::flowspace::operation::OpKind;
        use crate::translator::rtyper::rtyper::RPythonTyper;
        use std::rc::Rc;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        let spaceop = SpaceOperation::new(
            OpKind::SimpleCall.opname(),
            Vec::new(),
            crate::flowspace::model::Hlvalue::Variable(Variable::new()),
        );
        let llops = empty_llops(&rtyper);
        HighLevelOp::new(rtyper.clone(), spaceop, Vec::new(), llops)
    }

    /// `f64::to_bits` rtypes through `convert_float_bytes_to_longlong`.
    /// `SignedLongLong is Signed` when `r_longlong is r_int`, so the
    /// result is `Signed` and the graph has no `llong_*` family.
    #[test]
    fn float2longlong_emits_no_longlong_ops_on_64_bit() {
        use crate::annotator::model::{SomeFloat, SomeValue};
        use crate::flowspace::model::Variable;
        use crate::translator::rtyper::rfloat::float_repr;

        assert_eq!(crate::rlib::rarithmetic::long_bit(), 64);
        let hop = dummy_hop();
        let v_float = Variable::named("f");
        v_float.set_concretetype(Some(LowLevelType::Float));
        hop.args_v.borrow_mut().push(Hlvalue::Variable(v_float));
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Float(SomeFloat::new()));
        hop.args_r.borrow_mut().push(Some(float_repr()));
        let result = rtype_float2longlong(&hop, &HashMap::new())
            .expect("rtype_float2longlong")
            .expect("result");
        let Hlvalue::Variable(v) = &result else {
            panic!("float2longlong result is a Variable, got {result:?}");
        };
        assert_eq!(v.concretetype(), Some(LowLevelType::Signed));
        let ops = hop.llops.borrow();
        assert!(
            !ops.ops.iter().any(|op| op.opname.starts_with("llong_")
                || op.opname == "cast_int_to_longlong"
                || op.opname == "truncate_longlong_to_int"),
            "64-bit float2longlong emitted longlong ops: {:?}",
            ops.ops
                .iter()
                .map(|op| op.opname.as_str())
                .collect::<Vec<_>>()
        );
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "convert_float_bytes_to_longlong");
        let Hlvalue::Variable(produced) = &ops.ops[0].result else {
            panic!(
                "convert_float_bytes_to_longlong result is a Variable, got {:?}",
                ops.ops[0].result
            );
        };
        assert_eq!(produced.concretetype(), Some(LowLevelType::Signed));
        assert_ne!(produced.concretetype(), Some(LowLevelType::SignedLongLong));
    }

    /// `ann_nullptr` `immutablevalue` folds through `rtype_const_result`
    /// when `r_result` is `Ptr(FuncType)`.
    #[test]
    fn rtype_null_fn_const_result_is_null_func_ptr() {
        use std::rc::Rc;

        use crate::annotator::bookkeeper::Bookkeeper;
        use crate::annotator::builtin::fn_null_constant;
        use crate::annotator::model::SomeObjectTrait;
        use crate::translator::rtyper::lltypesystem::lltype::PtrTarget;

        let hop = dummy_hop();
        hop.rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata");
        let s_result = fn_null_constant(&Rc::new(Bookkeeper::new()), &[], &HashMap::new())
            .expect("fn_null_constant");
        assert!(s_result.is_constant());
        let repr = hop.rtyper.getrepr(&s_result).expect("getrepr SomePtr");
        *hop.s_result.borrow_mut() = Some(s_result);
        *hop.r_result.borrow_mut() = Some(repr);
        let out = rtype_null_fn(&hop, &HashMap::new()).expect("rtype_null_fn");
        let Some(Hlvalue::Constant(c)) = out else {
            panic!("expected Constant, got {out:?}");
        };
        let ConstValue::LLPtr(ptr) = &c.value else {
            panic!("expected LLPtr, got {:?}", c.value);
        };
        assert!(!ptr.nonzero(), "nullptr must be null");
        let Some(LowLevelType::Ptr(ll_ptr)) = &c.concretetype else {
            panic!("concretetype must be Ptr, got {:?}", c.concretetype);
        };
        assert!(
            matches!(&ll_ptr.TO, PtrTarget::Func(_)),
            "nullptr(FUNC), got {:?}",
            ll_ptr.TO
        );
    }

    /// Skip-path IntegerRepr (`history.getkind` of `Ptr(FuncType)` is
    /// `'int'`): the Constant is Signed 0.
    #[test]
    fn rtype_null_fn_integer_repr_is_signed_zero() {
        use std::rc::Rc;

        use crate::annotator::bookkeeper::Bookkeeper;
        use crate::annotator::builtin::fn_null_constant;
        use crate::translator::rtyper::rint::signed_repr;

        let hop = dummy_hop();
        hop.rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata");
        let s_result = fn_null_constant(&Rc::new(Bookkeeper::new()), &[], &HashMap::new())
            .expect("fn_null_constant");
        *hop.s_result.borrow_mut() = Some(s_result);
        let r_int: Arc<dyn Repr> = signed_repr();
        *hop.r_result.borrow_mut() = Some(r_int);
        let out = rtype_null_fn(&hop, &HashMap::new()).expect("rtype_null_fn");
        let Some(Hlvalue::Constant(c)) = out else {
            panic!("expected Constant, got {out:?}");
        };
        assert!(
            matches!(c.value, ConstValue::Int(0)),
            "IntegerRepr nullptr is Signed 0, got {:?}",
            c.value
        );
        assert_eq!(c.concretetype.as_ref(), Some(&LowLevelType::Signed));
    }

    /// `rtype_null_raw` of a flavor-raw `InstanceRepr` is
    /// `lltype.nullptr(r_to.lowleveltype.TO)` (`rclass.py` None →
    /// instance conversion): an `LLPtr` null whose concretetype is a
    /// `Ptr` to a raw struct.
    #[test]
    fn rtype_null_raw_of_flavor_raw_instance_is_null_ptr_to_raw_struct() {
        use crate::annotator::classdesc::ClassDef;
        use crate::annotator::model::SomeInstance;
        use crate::translator::rtyper::lltypesystem::lltype::{GcKind, PtrTarget};

        let hop = dummy_hop();
        hop.rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata");
        let classdef = ClassDef::new_standalone("pkg.RawC", None);
        classdef
            .borrow()
            .classdesc
            .borrow()
            .pyobj
            .class_set("_alloc_flavor_", ConstValue::byte_str("raw"));
        let s_result = SomeValue::Instance(SomeInstance::new(
            Some(classdef),
            true,
            std::collections::BTreeMap::new(),
        ));
        let repr = hop.rtyper.getrepr(&s_result).expect("getrepr");
        Repr::setup(repr.as_ref()).expect("setup flavor-raw InstanceRepr");
        *hop.r_result.borrow_mut() = Some(repr);
        let out = rtype_null_raw(&hop, &HashMap::new()).expect("rtype_null_raw");
        let Some(Hlvalue::Constant(c)) = out else {
            panic!("expected LLPtr constant, got {out:?}");
        };
        let ConstValue::LLPtr(ptr) = &c.value else {
            panic!("expected LLPtr, got {:?}", c.value);
        };
        assert!(!ptr.nonzero(), "nullptr must be null");
        let Some(LowLevelType::Ptr(ll_ptr)) = &c.concretetype else {
            panic!("concretetype must be Ptr, got {:?}", c.concretetype);
        };
        let gckind = match &ll_ptr.TO {
            PtrTarget::Struct(body) => body._gckind,
            PtrTarget::ForwardReference(fwd) => {
                let resolved = fwd.resolved().expect("object_type resolved");
                let LowLevelType::Struct(body) = resolved else {
                    panic!("expected raw Struct, got {resolved:?}");
                };
                body._gckind
            }
            other => panic!("expected Ptr to raw struct, got {other:?}"),
        };
        assert_eq!(gckind, GcKind::Raw);
    }

    /// `ptr::null_mut::<GcEntries>()` of a `Ptr(GcArray)` annotated
    /// `SomePtr` is `nullptr(GcArray)`: `PtrRepr` has no `None`.
    #[test]
    fn rtype_ptr_null_of_a_gcarray_pointer_is_its_nullptr() {
        use crate::annotator::model::SomePtr;
        use crate::translator::rtyper::lltypesystem::lltype::{Array, Ptr, PtrTarget};

        let hop = dummy_hop();
        let ptr = Ptr {
            TO: PtrTarget::Array(Array::gc(LowLevelType::Signed)),
        };
        let s_result = SomeValue::Ptr(SomePtr::new(ptr.clone()));
        let repr = hop.rtyper.getrepr(&s_result).expect("getrepr");
        *hop.s_result.borrow_mut() = Some(s_result);
        *hop.r_result.borrow_mut() = Some(repr);
        let out = rtype_ptr_null(&hop, &HashMap::new()).expect("rtype_ptr_null");
        let Some(Hlvalue::Constant(c)) = out else {
            panic!("expected a constant, got {out:?}");
        };
        let ConstValue::LLPtr(value) = &c.value else {
            panic!("expected LLPtr, got {:?}", c.value);
        };
        assert!(!value.nonzero());
        assert_eq!(c.concretetype, Some(LowLevelType::Ptr(Box::new(ptr))));
    }

    /// `simple_call(get_raw_address_of_string, arg)` hop after
    /// `BuiltinFunctionRepr` has popped the callable.  `arg` is a
    /// SomeString variable or a byte-string constant; `rstr.string_repr`
    /// is the source repr (`rffi.py get_raw_address_of_string`).
    fn get_raw_address_of_string_hop(
        arg: Hlvalue,
    ) -> (
        std::rc::Rc<crate::annotator::annrpython::RPythonAnnotator>,
        HighLevelOp,
    ) {
        use crate::annotator::model::SomeString;
        use crate::flowspace::model::{SpaceOperation, Variable};
        use crate::translator::rtyper::rstr::string_repr;

        let (ann, rtyper) = initialized_rtyper();
        let llops = empty_llops(&rtyper);
        let hop = HighLevelOp::new(
            rtyper,
            SpaceOperation::new(
                "simple_call",
                Vec::new(),
                Hlvalue::Variable(Variable::new()),
            ),
            Vec::new(),
            llops,
        );
        let r_str: Arc<dyn Repr> = string_repr();
        hop.args_v.borrow_mut().push(arg);
        hop.args_s
            .borrow_mut()
            .push(SomeValue::String(SomeString::new(false, false)));
        hop.args_r.borrow_mut().push(Some(r_str));
        (ann, hop)
    }

    fn assert_get_raw_address_direct_call(hop: &HighLevelOp, result: &Hlvalue) {
        use crate::translator::rtyper::lltypesystem::rffi::CCHARP;

        let ops = hop.llops.borrow();
        assert!(ops._called_exception_is_here_or_cannot_occur);
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        assert_eq!(&ops.ops[0].result, result);
        let Hlvalue::Variable(v) = result else {
            panic!("direct_call result is a Variable, got {result:?}");
        };
        assert_eq!(v.concretetype(), Some((*CCHARP).clone()));
        assert_eq!(called_function(&ops.ops[0]), "ll_get_raw_address_of_string");
    }

    fn charp2str_hop() -> (
        std::rc::Rc<crate::annotator::annrpython::RPythonAnnotator>,
        HighLevelOp,
    ) {
        use crate::annotator::model::SomePtr;
        use crate::flowspace::model::{SpaceOperation, Variable};
        use crate::translator::rtyper::lltypesystem::rffi::CCHARP;
        use crate::translator::rtyper::rmodel::PtrRepr;

        let (ann, rtyper) = initialized_rtyper();
        let llops = empty_llops(&rtyper);
        let hop = HighLevelOp::new(
            rtyper,
            SpaceOperation::new(
                "simple_call",
                Vec::new(),
                Hlvalue::Variable(Variable::new()),
            ),
            Vec::new(),
            llops,
        );
        let LowLevelType::Ptr(ccharp) = (*CCHARP).clone() else {
            panic!("CCHARP is a pointer");
        };
        let v = Variable::named("cp");
        v.set_concretetype(Some((*CCHARP).clone()));
        hop.args_v.borrow_mut().push(Hlvalue::Variable(v));
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Ptr(SomePtr::new((*ccharp).clone())));
        hop.args_r
            .borrow_mut()
            .push(Some(Arc::new(PtrRepr::new(*ccharp)) as Arc<dyn Repr>));
        (ann, hop)
    }

    fn charpsize2str_hop() -> (
        std::rc::Rc<crate::annotator::annrpython::RPythonAnnotator>,
        HighLevelOp,
    ) {
        use crate::annotator::model::{SomeInteger, SomePtr};
        use crate::flowspace::model::{SpaceOperation, Variable};
        use crate::translator::rtyper::lltypesystem::rffi::CCHARP;
        use crate::translator::rtyper::rint::signed_repr;
        use crate::translator::rtyper::rmodel::PtrRepr;

        let (ann, rtyper) = initialized_rtyper();
        let llops = empty_llops(&rtyper);
        let hop = HighLevelOp::new(
            rtyper,
            SpaceOperation::new(
                "simple_call",
                Vec::new(),
                Hlvalue::Variable(Variable::new()),
            ),
            Vec::new(),
            llops,
        );
        let LowLevelType::Ptr(ccharp) = (*CCHARP).clone() else {
            panic!("CCHARP is a pointer");
        };
        let v_cp = Variable::named("cp");
        v_cp.set_concretetype(Some((*CCHARP).clone()));
        hop.args_v.borrow_mut().push(Hlvalue::Variable(v_cp));
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Ptr(SomePtr::new((*ccharp).clone())));
        hop.args_r
            .borrow_mut()
            .push(Some(Arc::new(PtrRepr::new(*ccharp)) as Arc<dyn Repr>));
        let v_size = Variable::named("size");
        v_size.set_concretetype(Some(LowLevelType::Signed));
        hop.args_v.borrow_mut().push(Hlvalue::Variable(v_size));
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Integer(SomeInteger::new(false, false)));
        hop.args_r.borrow_mut().push(Some(signed_repr()));
        (ann, hop)
    }

    fn assert_charp_str_direct_call(hop: &HighLevelOp, result: &Hlvalue, helper_name: &str) {
        use crate::translator::rtyper::lltypesystem::rstr::STRPTR;

        let ops = hop.llops.borrow();
        assert!(ops._called_exception_is_here_or_cannot_occur);
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        assert_eq!(&ops.ops[0].result, result);
        let Hlvalue::Variable(v) = result else {
            panic!("direct_call result is a Variable, got {result:?}");
        };
        assert_eq!(v.concretetype(), Some(STRPTR.clone()));
        assert_eq!(called_function(&ops.ops[0]), helper_name);
    }

    fn typer_calls_exception_cannot_occur(
        hop: &HighLevelOp,
        _kwds_i: &HashMap<String, usize>,
    ) -> RTypeResult {
        hop.exception_cannot_occur().unwrap();
        Ok(None)
    }

    #[test]
    fn call_returns_v_result_when_typer_calls_exception_cannot_occur() {
        let key = host_bltin("rbuiltin_test_call_returns_v_result");
        typer_for(key.clone(), typer_calls_exception_cannot_occur);
        let repr = BuiltinFunctionRepr::new(key);
        let hop = dummy_hop();
        let result = repr._call(&hop, &HashMap::new()).unwrap();
        assert!(result.is_none());
        // Flag was flipped to true by exception_cannot_occur (set back
        // to true after the initial `= false` reset in `_call`).
        assert!(hop.llops.borrow()._called_exception_is_here_or_cannot_occur);
    }

    #[test]
    fn call_errors_when_typer_skips_exception_guard() {
        let key = host_bltin("rbuiltin_test_call_errors_when_skipped");
        // `noop_typer` never calls exception_is_here/exception_cannot_occur.
        typer_for(key.clone(), noop_typer);
        let repr = BuiltinFunctionRepr::new(key);
        let hop = dummy_hop();
        let err = repr._call(&hop, &HashMap::new()).unwrap_err();
        assert!(
            err.to_string()
                .contains("missing hop.exception_cannot_occur()")
        );
    }

    #[test]
    #[allow(non_snake_case)]
    fn rtype_offsetof_folds_field_to_signed_symbolic_field_offset() {
        use crate::translator::rtyper::lltypesystem::llmemory::AddressOffset;
        use crate::translator::rtyper::lltypesystem::lltype::Struct;

        // A STR-like struct so `offsetof(TYPE, "chars")` resolves a field.
        let str_ty = LowLevelType::Struct(Box::new(Struct::new(
            "rpy_string",
            vec![
                ("hash".to_string(), LowLevelType::Signed),
                ("chars".to_string(), LowLevelType::Signed),
            ],
        )));

        // upstream `TYPE, field = hop.inputargs(lltype.Void, lltype.Void)` —
        // two Void constants carrying the struct type and the field name.
        let hop = dummy_hop();
        *hop.args_v.borrow_mut() = vec![
            Hlvalue::Constant(Constant::with_concretetype(
                ConstValue::LowLevelType(Box::new(str_ty.clone())),
                LowLevelType::Void,
            )),
            Hlvalue::Constant(Constant::with_concretetype(
                ConstValue::ByteStr(b"chars".to_vec()),
                LowLevelType::Void,
            )),
        ];

        let result = rtype_offsetof(&hop, &HashMap::new()).unwrap().unwrap();
        let Hlvalue::Constant(c) = result else {
            panic!("expected a Constant, got {result:?}");
        };
        // `hop.inputconst(lltype.Signed, ...)` — the carrier lltype is Signed.
        assert_eq!(c.concretetype, Some(LowLevelType::Signed));
        // The value is the symbolic `FieldOffset(rpy_string, 'chars')`.
        let ConstValue::AddressOffset(offset) = &c.value else {
            panic!("expected an AddressOffset, got {:?}", c.value);
        };
        let AddressOffset::FieldOffset(f) = &**offset else {
            panic!("expected a FieldOffset, got {offset:?}");
        };
        assert_eq!(f.fldname, "chars");
        assert_eq!(f.TYPE, str_ty);
    }

    #[test]
    fn rtype_simple_call_pops_first_arg_before_dispatching_typer() {
        use crate::flowspace::model::{Hlvalue, Variable};
        use std::sync::atomic::{AtomicUsize, Ordering};

        static NB_ARGS_AT_CALL: AtomicUsize = AtomicUsize::new(usize::MAX);
        fn record_nb_args_typer(
            hop: &HighLevelOp,
            _kwds_i: &HashMap<String, usize>,
        ) -> RTypeResult {
            NB_ARGS_AT_CALL.store(hop.nb_args(), Ordering::SeqCst);
            hop.exception_cannot_occur().unwrap();
            Ok(None)
        }

        let key = host_bltin("rbuiltin_test_rtype_simple_call_pops");
        typer_for(key.clone(), record_nb_args_typer);
        let repr = BuiltinFunctionRepr::new(key);
        let hop = dummy_hop();
        // Seed hop with a single arg (the builtin callable itself) so
        // rtype_simple_call -> r_s_popfirstarg leaves 0 args for the typer.
        hop.args_v
            .borrow_mut()
            .push(Hlvalue::Variable(Variable::new()));
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Builtin(SomeBuiltin::new("unused", None, None)));
        hop.args_r.borrow_mut().push(None);
        NB_ARGS_AT_CALL.store(usize::MAX, Ordering::SeqCst);
        repr.rtype_simple_call(&hop).unwrap();
        assert_eq!(NB_ARGS_AT_CALL.load(Ordering::SeqCst), 0);
        // Original hop is unaffected (upstream `hop.copy()` semantics).
        assert_eq!(hop.nb_args(), 1);
    }

    fn seed_hop_with_shape(
        hop: &HighLevelOp,
        shape_cnt: usize,
        shape_keys: &[&str],
        shape_star: bool,
        extra_args: usize,
    ) {
        use crate::annotator::model::{SomeInteger, SomeTuple};
        use crate::flowspace::model::{Constant, Hlvalue, Variable};

        // Position 0: the builtin callable itself (SomeValue::Builtin,
        // value unused here — just needs to exist for r_s_popfirstarg).
        hop.args_v
            .borrow_mut()
            .push(Hlvalue::Variable(Variable::new()));
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Builtin(SomeBuiltin::new("unused", None, None)));
        hop.args_r.borrow_mut().push(None);

        // Position 1: the shape constant — SomeTuple of
        // (Int(shape_cnt), Tuple(Str(...)), Bool(shape_star)).
        let shape_const = ConstValue::tuple(vec![
            ConstValue::Int(shape_cnt as i64),
            ConstValue::tuple(
                shape_keys
                    .iter()
                    .map(|k| ConstValue::byte_str(*k))
                    .collect(),
            ),
            ConstValue::Bool(shape_star),
        ]);
        let mut s_shape = SomeTuple::new(Vec::new());
        s_shape.base.const_box = Some(Constant::new(shape_const));
        hop.args_v
            .borrow_mut()
            .push(Hlvalue::Variable(Variable::new()));
        hop.args_s.borrow_mut().push(SomeValue::Tuple(s_shape));
        hop.args_r.borrow_mut().push(None);

        // Extra positions: placeholders, so hop.nb_args() reads as
        // expected by typers.
        for _ in 0..extra_args {
            hop.args_v
                .borrow_mut()
                .push(Hlvalue::Variable(Variable::new()));
            hop.args_s
                .borrow_mut()
                .push(SomeValue::Integer(SomeInteger::new(false, false)));
            hop.args_r.borrow_mut().push(None);
        }
    }

    #[test]
    fn call_args_expand_builds_kwds_i_from_shape_keys() {
        let hop = dummy_hop();
        // hint(x, category='foo') → shape_cnt=1, shape_keys=['category'].
        seed_hop_with_shape(&hop, 1, &["category"], false, 2);
        let (out_hop, kwds_i) = call_args_expand(&hop).unwrap();
        assert_eq!(kwds_i.len(), 1);
        // shape_cnt=1 → first keyword occupies index 1 (post-shape-header,
        // relative to the shape's own flatten).
        assert_eq!(kwds_i.get("i_category"), Some(&1));
        // hop is copied, not mutated.
        assert_eq!(out_hop.nb_args(), hop.nb_args());
    }

    #[test]
    fn call_args_expand_empty_keywords_yields_empty_kwds_i() {
        let hop = dummy_hop();
        seed_hop_with_shape(&hop, 2, &[], false, 2);
        let (_out_hop, kwds_i) = call_args_expand(&hop).unwrap();
        assert!(kwds_i.is_empty());
    }

    #[test]
    fn call_args_expand_rejects_stararg_shape() {
        let hop = dummy_hop();
        seed_hop_with_shape(&hop, 1, &[], true, 2);
        // HighLevelOp is not Debug, so `.unwrap_err()` won't compile —
        // pattern-match the Result manually.
        match call_args_expand(&hop) {
            Err(err) => assert!(err.to_string().contains("w_stararg is None")),
            Ok(_) => panic!("expected TyperError for shape_star=true"),
        }
    }

    #[test]
    fn typers_of_only_hop_reject_keywords() {
        for (typer, key) in [
            (rtype_hlstr as BuiltinTyperFn, "i_ll_str"),
            (rtype_llstr, "i_str"),
            (rtype_llunicode, "i_str"),
            (rtype_builder_entry, "i_init_size"),
            (rtype_const_result, "i_val"),
        ] {
            let err = typer(&dummy_hop(), &HashMap::from([(key.to_string(), 0)])).unwrap_err();
            assert!(err.to_string().contains(key), "{err}");
        }
    }

    #[test]
    fn rtype_call_args_forwards_kwds_i_and_pops_two_leading_args() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static LAST_CATEGORY_IDX: AtomicUsize = AtomicUsize::new(usize::MAX);
        static LAST_NB_ARGS: AtomicUsize = AtomicUsize::new(usize::MAX);

        fn kwds_observing_typer(hop: &HighLevelOp, kwds_i: &HashMap<String, usize>) -> RTypeResult {
            LAST_NB_ARGS.store(hop.nb_args(), Ordering::SeqCst);
            LAST_CATEGORY_IDX.store(
                kwds_i.get("i_category").copied().unwrap_or(usize::MAX),
                Ordering::SeqCst,
            );
            hop.exception_cannot_occur().unwrap();
            Ok(None)
        }

        let key = host_bltin("rbuiltin_test_rtype_call_args_forwards");
        typer_for(key.clone(), kwds_observing_typer);
        let repr = BuiltinFunctionRepr::new(key);
        let hop = dummy_hop();
        // hint(x, category='foo') → shape_cnt=1, shape_keys=['category'],
        // extra_args=2 so hop.nb_args()=4 → hop2.nb_args()=2 after the
        // two r_s_popfirstarg calls.
        seed_hop_with_shape(&hop, 1, &["category"], false, 2);
        LAST_CATEGORY_IDX.store(usize::MAX, Ordering::SeqCst);
        LAST_NB_ARGS.store(usize::MAX, Ordering::SeqCst);
        repr.rtype_call_args(&hop).unwrap();
        assert_eq!(LAST_NB_ARGS.load(Ordering::SeqCst), 2);
        assert_eq!(LAST_CATEGORY_IDX.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn parse_kwds_all_none_specs_yield_none_results_and_preserve_args_v() {
        use crate::annotator::model::SomeInteger;
        use crate::flowspace::model::{Hlvalue, Variable};
        let hop = dummy_hop();
        hop.args_v
            .borrow_mut()
            .push(Hlvalue::Variable(Variable::new()));
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Integer(SomeInteger::new(false, false)));
        hop.args_r.borrow_mut().push(None);

        let specs: Vec<(Option<usize>, Option<Arc<dyn Repr>>)> = vec![(None, None), (None, None)];
        let result = parse_kwds(&hop, &specs).unwrap();
        assert_eq!(result.len(), 2);
        assert!(result[0].is_none());
        assert!(result[1].is_none());
        // lst is empty → tail_start == nb_args, truncate is a no-op.
        assert_eq!(hop.nb_args(), 1);
    }

    #[test]
    fn parse_kwds_rejects_misordered_keyword_indices() {
        use crate::annotator::model::SomeInteger;
        use crate::flowspace::model::{Hlvalue, Variable};
        let hop = dummy_hop();
        for _ in 0..3 {
            hop.args_v
                .borrow_mut()
                .push(Hlvalue::Variable(Variable::new()));
            hop.args_s
                .borrow_mut()
                .push(SomeValue::Integer(SomeInteger::new(false, false)));
            hop.args_r.borrow_mut().push(None);
        }
        // nb_args=3, specify i=0 (should be 2) — lst=[0] must equal [2].
        let specs: Vec<(Option<usize>, Option<Arc<dyn Repr>>)> = vec![(Some(0), None)];
        match parse_kwds(&hop, &specs) {
            Err(err) => assert!(
                err.to_string()
                    .contains("keyword args are expected to be at the end")
            ),
            Ok(_) => panic!("expected parse_kwds to reject misordered keyword index"),
        }
    }

    #[test]
    fn parse_kwds_consumes_tail_args_and_truncates_args_v() {
        use crate::annotator::model::SomeInteger;
        use crate::flowspace::model::{Constant, Hlvalue, Variable};
        use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
        use crate::translator::rtyper::rint::IntegerRepr;

        let hop = dummy_hop();
        // nb_args = 2: [positional, keyword]. Seed the keyword as a
        // Hlvalue::Constant so inputarg takes the early-return path
        // (avoids convertvar wiring).
        hop.args_v
            .borrow_mut()
            .push(Hlvalue::Variable(Variable::new()));
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Integer(SomeInteger::new(false, false)));
        hop.args_r.borrow_mut().push(None);

        hop.args_v
            .borrow_mut()
            .push(Hlvalue::Constant(Constant::with_concretetype(
                ConstValue::Int(42),
                LowLevelType::Signed,
            )));
        let mut s_const = SomeInteger::new(false, false);
        s_const.base.const_box = Some(Constant::new(ConstValue::Int(42)));
        hop.args_s.borrow_mut().push(SomeValue::Integer(s_const));
        hop.args_r.borrow_mut().push(None);

        let r: Arc<dyn Repr> = Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int")));
        let specs: Vec<(Option<usize>, Option<Arc<dyn Repr>>)> = vec![(Some(1), Some(r.clone()))];
        let result = parse_kwds(&hop, &specs).unwrap();
        assert_eq!(result.len(), 1);
        assert!(result[0].is_some());
        // args_v truncated to 1 (tail_start = nb_args(2) - len(lst)(1)).
        assert_eq!(hop.args_v.borrow().len(), 1);
    }

    #[test]
    fn builtin_method_repr_rtype_simple_call_surfaces_missing_rtype_method() {
        use crate::annotator::model::SomeInteger;
        use crate::flowspace::model::{Hlvalue, Variable};
        let rtyper = dummy_rtyper();
        let s_self = SomeValue::Integer(SomeInteger::new(false, false));
        let repr = BuiltinMethodRepr::new(&rtyper, Rc::new(s_self), "foo".into()).unwrap();

        let hop = dummy_hop();
        // Seed args_v[0] with a Variable (non-constant) — no bound-method
        // unwrap path.
        hop.args_v
            .borrow_mut()
            .push(Hlvalue::Variable(Variable::new()));
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Integer(SomeInteger::new(false, false)));
        hop.args_r.borrow_mut().push(None);

        let err = repr.rtype_simple_call(&hop).unwrap_err();
        // IntegerRepr has no rtype_method_foo override → default trait
        // method raises the "missing <class>.rtype_method_<name>" error.
        let msg = err.to_string();
        assert!(msg.contains("rtype_method_foo"));
    }

    #[test]
    fn builtin_method_repr_rtype_simple_call_rewrites_constant_bound_method_arg0() {
        use crate::annotator::model::SomeInteger;
        use crate::flowspace::model::{Constant, Hlvalue};
        use crate::translator::rtyper::rmodel::Repr;

        // Observer repr to inspect args_v[0] after rtype_simple_call's
        // rewrite. Captures the constant via interior mutability.
        #[derive(Debug)]
        struct ObserverRepr {
            state: ReprState,
            lltype: LowLevelType,
            captured: parking_lot::Mutex<Option<ConstValue>>,
        }
        impl ObserverRepr {
            fn new() -> Arc<Self> {
                Arc::new(ObserverRepr {
                    state: ReprState::new(),
                    lltype: LowLevelType::Signed,
                    captured: parking_lot::Mutex::new(None),
                })
            }
        }
        impl Repr for ObserverRepr {
            fn lowleveltype(&self) -> &LowLevelType {
                &self.lltype
            }
            fn state(&self) -> &ReprState {
                &self.state
            }
            fn class_name(&self) -> &'static str {
                "ObserverRepr"
            }
            fn repr_class_id(&self) -> ReprClassId {
                ReprClassId::Repr
            }
            fn convert_const(&self, _v: &ConstValue) -> Result<Constant, TyperError> {
                Err(TyperError::message("ObserverRepr.convert_const unused"))
            }
            fn rtype_method(&self, _name: &str, hop: &HighLevelOp) -> RTypeResult {
                if let Hlvalue::Constant(c) = &hop.args_v.borrow()[0] {
                    *self.captured.lock() = Some(c.value.clone());
                }
                hop.exception_cannot_occur().unwrap();
                Ok(None)
            }
        }

        let observer: Arc<ObserverRepr> = ObserverRepr::new();
        let self_repr: Arc<dyn Repr> = observer.clone();
        let s_self = Rc::new(SomeValue::Integer(SomeInteger::new(false, false)));
        let repr = BuiltinMethodRepr {
            s_self: s_self.clone(),
            self_repr,
            methodname: "foo".into(),
            state: ReprState::new(),
            lltype: LowLevelType::Signed,
        };

        // Build a bound-method HostObject whose __self__ is an int-like
        // builtin-callable (unused — only identity matters for the
        // capture).
        let receiver = host_bltin("receiver_obj");
        let func = host_bltin("receiver_method");
        let origin_class = host_bltin("origin_class");
        let bound = HostObject::new_bound_method(
            "m.receiver_method",
            receiver.clone(),
            func,
            "foo",
            origin_class,
        );

        let hop = dummy_hop();
        hop.args_v
            .borrow_mut()
            .push(Hlvalue::Constant(Constant::new(ConstValue::HostObject(
                bound,
            ))));
        hop.args_s.borrow_mut().push((*s_self).clone());
        hop.args_r.borrow_mut().push(None);

        repr.rtype_simple_call(&hop).unwrap();

        // ObserverRepr captured the rewritten arg0: bound method's
        // HostObject was replaced by its __self__.
        let captured = observer.captured.lock().clone().unwrap();
        match captured {
            ConstValue::HostObject(h) => assert_eq!(h, receiver),
            other => panic!("expected rewritten HostObject, got {other:?}"),
        }
    }

    #[test]
    fn pair_builtin_method_convert_from_to_returns_none_when_methodnames_differ() {
        use crate::annotator::model::SomeInteger;
        use crate::flowspace::model::{Hlvalue, Variable};
        use crate::translator::rtyper::rtyper::LowLevelOpList;

        let rtyper = Rc::new(dummy_rtyper());
        let s_self = Rc::new(SomeValue::Integer(SomeInteger::new(false, false)));
        let from = BuiltinMethodRepr::new(&rtyper, s_self.clone(), "foo".into()).unwrap();
        let to = BuiltinMethodRepr::new(&rtyper, s_self, "bar".into()).unwrap();
        let mut llops = LowLevelOpList::new(rtyper.clone(), None);
        let v = Hlvalue::Variable(Variable::new());
        let result = pair_builtin_method_convert_from_to(&from, &to, &v, &mut llops).unwrap();
        // NotImplemented → Ok(None), pair_mro walker falls through.
        assert!(result.is_none());
    }

    #[test]
    fn pair_builtin_method_convert_from_to_same_methodname_delegates_to_self_repr_convertvar() {
        use crate::annotator::model::SomeInteger;
        use crate::flowspace::model::{Hlvalue, Variable};
        use crate::translator::rtyper::rtyper::LowLevelOpList;

        let rtyper = Rc::new(dummy_rtyper());
        let s_self = Rc::new(SomeValue::Integer(SomeInteger::new(false, false)));
        let from = BuiltinMethodRepr::new(&rtyper, s_self.clone(), "same".into()).unwrap();
        let to = BuiltinMethodRepr::new(&rtyper, s_self, "same".into()).unwrap();
        let mut llops = LowLevelOpList::new(rtyper.clone(), None);
        let v = Hlvalue::Variable(Variable::new());
        // Both self_reprs are IntegerRepr(Signed) → convertvar's
        // same-repr short-circuit returns orig_v unchanged.
        let result = pair_builtin_method_convert_from_to(&from, &to, &v, &mut llops)
            .unwrap()
            .expect("same-methodname path returns Some");
        match (&v, &result) {
            (Hlvalue::Variable(a), Hlvalue::Variable(b)) => assert_eq!(a, b),
            _ => panic!("expected Variable round-trip"),
        }
    }

    #[test]
    fn install_default_typers_registers_baseline_builtins_from_host_env() {
        // rbuiltin.py + 709-715 — `@typer_for(<builtin>)` entries
        // that reach the registry via the bare `lookup_builtin` path
        // (HOST_ENV `builtins` table).  `unichr` is `builtin_unichr`
        // (`SomeUnicodeCodePoint`).
        for name in [
            "bool",
            "int",
            "float",
            "chr",
            "unichr",
            "unicode",
            "bytearray",
            "list",
            "min",
            "max",
            "hasattr",
        ] {
            let host = HOST_ENV
                .lookup_builtin(name)
                .unwrap_or_else(|| panic!("HOST_ENV missing builtin {name}"));
            assert!(
                lookup_typer(&host).is_some(),
                "BUILTIN_TYPER missing entry for `{name}`"
            );
        }
    }

    /// The `@typer_for(<module>.<attr>)` rows of `rbuiltin.py` reach the
    /// registry via module-attribute lookup, not the bare `builtins` table.
    #[test]
    fn install_default_typers_registers_module_attributes() {
        for (module, attrs) in [
            ("rpython.rlib.rarithmetic", &["intmask", "longlongmask"][..]),
            (
                "rpython.rtyper.lltypesystem.lltype",
                &[
                    "direct_fieldptr",
                    "direct_arrayitems",
                    "cast_opaque_ptr",
                    "length_of_simple_gcarray_from_opaque",
                    "identityhash",
                    "runtime_type_info",
                    "direct_ptradd",
                    "cast_pointer",
                    "render_immortal",
                    "cast_primitive",
                    "malloc",
                    "free",
                ][..],
            ),
            (
                "rpython.rlib.objectmodel",
                &["keepalive_until_here", "free_non_gc_object", "hlinvoke"][..],
            ),
            (
                "rpython.rtyper.lltypesystem.llmemory",
                &[
                    "raw_malloc",
                    "raw_malloc_usage",
                    // `llmemory.py` `RawMemmoveEntry`.
                    "raw_memmove",
                    "cast_ptr_to_adr",
                    "cast_int_to_adr",
                ][..],
            ),
        ] {
            for attr in attrs {
                let host = HOST_ENV
                    .import_module(module)
                    .and_then(|m| m.module_get(attr))
                    .unwrap_or_else(|| panic!("HOST_ENV missing {module}.{attr}"));
                assert!(
                    lookup_typer(&host).is_some(),
                    "BUILTIN_TYPER missing entry for `{module}.{attr}`"
                );
            }
        }
    }

    #[test]
    fn install_default_typers_registers_const_result_typers_from_lltype_module() {
        // rbuiltin.py:412-418 — four upstream callables share the
        // `rtype_const_result` body.  Pin the registry hit for each.
        for attr in ["typeOf", "nullptr", "getRuntimeTypeInfo", "Ptr"] {
            let host = HOST_ENV
                .import_module("rpython.rtyper.lltypesystem.lltype")
                .and_then(|m| m.module_get(attr))
                .unwrap_or_else(|| panic!("HOST_ENV missing lltype.{attr}"));
            assert!(
                lookup_typer(&host).is_some(),
                "BUILTIN_TYPER missing entry for `lltype.{attr}`"
            );
        }
    }

    #[test]
    fn ptr_copy_typer_is_shared_by_core_and_std_ptr() {
        for attr in ["copy_nonoverlapping", "copy"] {
            let std_host = HOST_ENV
                .import_module("std.ptr")
                .and_then(|m| m.module_get(attr))
                .unwrap_or_else(|| panic!("HOST_ENV missing std.ptr.{attr}"));
            let core_host = HOST_ENV
                .import_module("core.ptr")
                .and_then(|m| m.module_get(attr))
                .unwrap_or_else(|| panic!("HOST_ENV missing core.ptr.{attr}"));
            assert_eq!(
                std_host, core_host,
                "core.ptr.{attr} must be the std.ptr HostObject"
            );
            assert_eq!(
                std_host.qualname(),
                format!("std.ptr.{attr}"),
                "std.ptr.{attr}"
            );
            assert!(
                lookup_typer(&std_host).is_some(),
                "BUILTIN_TYPER missing std.ptr.{attr}"
            );
            assert!(
                lookup_typer(&core_host).is_some(),
                "the shared HostObject must carry the typer ({attr})"
            );
        }
    }

    #[test]
    fn ptr_write_typer_is_shared_by_core_and_std_ptr() {
        let std_host = HOST_ENV
            .import_module("std.ptr")
            .and_then(|m| m.module_get("write"))
            .expect("HOST_ENV missing std.ptr.write");
        let core_host = HOST_ENV
            .import_module("core.ptr")
            .and_then(|m| m.module_get("write"))
            .expect("HOST_ENV missing core.ptr.write");
        let mut_ptr_host = HOST_ENV
            .import_module("core.ptr.mut_ptr.<Impl>")
            .and_then(|m| m.module_get("write"))
            .expect("HOST_ENV missing core.ptr.mut_ptr.<Impl>.write");
        assert_eq!(
            std_host, core_host,
            "core.ptr.write must be the std.ptr HostObject"
        );
        assert_eq!(std_host, mut_ptr_host);
        assert_eq!(std_host.qualname(), "std.ptr.write");
        assert!(
            lookup_typer(&std_host).is_some(),
            "BUILTIN_TYPER missing std.ptr.write"
        );
    }

    #[test]
    fn from_raw_parts_typer_is_shared_by_core_slice_raw_and_std_slice() {
        for attr in ["from_raw_parts", "from_raw_parts_mut"] {
            let std_host = HOST_ENV
                .import_module("std.slice")
                .and_then(|m| m.module_get(attr))
                .unwrap_or_else(|| panic!("HOST_ENV missing std.slice.{attr}"));
            let core_host = HOST_ENV
                .import_module("core.slice.raw")
                .and_then(|m| m.module_get(attr))
                .unwrap_or_else(|| panic!("HOST_ENV missing core.slice.raw.{attr}"));
            assert_eq!(
                std_host, core_host,
                "core.slice.raw.{attr} must be the std.slice HostObject"
            );
            assert_eq!(std_host.qualname(), format!("std.slice.{attr}"));
            assert!(
                lookup_typer(&std_host).is_some(),
                "BUILTIN_TYPER missing std.slice.{attr}"
            );
            assert!(
                lookup_typer(&core_host).is_some(),
                "the shared HostObject must carry the typer"
            );
        }
    }

    #[test]
    fn rtype_raw_copy_of_ccharp_emits_cast_ptr_to_adr() {
        use crate::annotator::annrpython::RPythonAnnotator;
        use crate::annotator::model::{SomeInteger, SomePtr, s_none};
        use crate::flowspace::model::Variable;
        use crate::translator::rtyper::lltypesystem::rffi::CCHARP;
        use crate::translator::rtyper::rmodel::PtrRepr;

        for (rtype, emitted) in [
            (rtype_raw_memcopy as BuiltinTyperFn, "raw_memcopy"),
            (rtype_raw_memmove, "raw_memmove"),
        ] {
            let ann = RPythonAnnotator::new(None, None, None, false);
            let rtyper = Rc::new(RPythonTyper::new(&ann));
            let LowLevelType::Ptr(ptr_ty) = (*CCHARP).clone() else {
                panic!("CCHARP is a pointer");
            };
            let r_ptr: Arc<dyn Repr> = Arc::new(PtrRepr::new(*ptr_ty.clone()));
            let r_signed = rtyper
                .getprimitiverepr(&LowLevelType::Signed)
                .expect("Signed primitive repr");
            let r_none = rtyper.getrepr(&s_none()).expect("s_None repr");
            let src = Variable::named("src");
            src.set_concretetype(Some((*CCHARP).clone()));
            let dest = Variable::named("dest");
            dest.set_concretetype(Some((*CCHARP).clone()));
            let size = Variable::named("size");
            size.set_concretetype(Some(LowLevelType::Signed));
            let result = Variable::named("copied");
            let llops = empty_llops(&rtyper);
            let hop = operation(
                &rtyper,
                &llops,
                "simple_call",
                vec![
                    Hlvalue::Variable(src),
                    Hlvalue::Variable(dest),
                    Hlvalue::Variable(size),
                ],
                Hlvalue::Variable(result),
            );
            hop.args_s.borrow_mut().extend([
                SomeValue::Ptr(SomePtr::new(*ptr_ty.clone())),
                SomeValue::Ptr(SomePtr::new(*ptr_ty)),
                SomeValue::Integer(SomeInteger::new(false, false)),
            ]);
            hop.args_r
                .borrow_mut()
                .extend([Some(r_ptr.clone()), Some(r_ptr), Some(r_signed)]);
            *hop.r_result.borrow_mut() = Some(r_none);
            let out = rtype(&hop, &HashMap::new())
                .expect("inputargs(Address, Address, Signed) of CCHARP");
            assert!(out.is_none(), "{emitted} has no resulttype, got {out:?}");
            let names: Vec<String> = llops
                .borrow()
                .ops
                .iter()
                .map(|op| op.opname.clone())
                .collect();
            assert_eq!(
                names
                    .iter()
                    .filter(|name| *name == "cast_ptr_to_adr")
                    .count(),
                2,
                "PtrRepr→AddressRepr is cast_ptr_to_adr (raddress.py), got {names:?}"
            );
            assert!(
                names.iter().any(|name| name == emitted),
                "{emitted} missing from {names:?}"
            );
        }
    }

    #[test]
    fn ptr_copy_s_none_simple_call_emits_its_raw_copy() {
        use crate::annotator::model::{SomeInstance, SomeInteger, s_none};
        use crate::flowspace::model::{SpaceOperation, Variable};

        for (function, emitted, other) in [
            ("copy_nonoverlapping", "raw_memcopy", "raw_memmove"),
            ("copy", "raw_memmove", "raw_memcopy"),
        ] {
            let host = HOST_ENV
                .import_module("std.ptr")
                .and_then(|m| m.module_get(function))
                .unwrap_or_else(|| panic!("HOST_ENV missing std.ptr.{function}"));
            let (ann, rtyper) = initialized_rtyper();

            // Instance / OBJECT is a fixed-size GcStruct. SomeString's STR
            // is varsize (`chars` array), so sizeof of that pointee errors.
            let src = Variable::named("src");
            src.annotation
                .replace(Some(Rc::new(SomeValue::Instance(SomeInstance::new(
                    None,
                    false,
                    Default::default(),
                )))));
            let dst = Variable::named("dst");
            dst.annotation
                .replace(Some(Rc::new(SomeValue::Instance(SomeInstance::new(
                    None,
                    false,
                    Default::default(),
                )))));
            let count = Variable::named("count");
            count
                .annotation
                .replace(Some(Rc::new(SomeValue::Integer(SomeInteger::new(
                    true, true,
                )))));
            let result = Variable::named("copied");
            result.annotation.replace(Some(Rc::new(s_none())));

            let spaceop = SpaceOperation::new(
                "simple_call".to_string(),
                vec![
                    Hlvalue::Constant(Constant::new(ConstValue::HostObject(host))),
                    Hlvalue::Variable(src.clone()),
                    Hlvalue::Variable(dst.clone()),
                    Hlvalue::Variable(count.clone()),
                ],
                Hlvalue::Variable(result.clone()),
            );
            let llops = empty_llops(&rtyper);
            let hop = HighLevelOp::new(rtyper.clone(), spaceop, Vec::new(), Rc::clone(&llops));
            hop.setup().expect("copy hop setup");
            // `setup_block_entry` stamps each input's concretetype before
            // `translate_hl_to_ll`. These operands are not block inputs.
            for var in [&src, &dst, &count] {
                let shell = ann.binding(&Hlvalue::Variable(var.clone()));
                let repr = rtyper.getrepr(&shell).expect("operand repr");
                var.set_concretetype(Some(repr.lowleveltype().clone()));
            }
            let mut varmapping = HashMap::new();
            rtyper
                .translate_hl_to_ll(&hop, &mut varmapping)
                .expect("s_None simple_call must agree with the void copy");
            let names: Vec<String> = llops
                .borrow()
                .ops
                .iter()
                .map(|op| op.opname.clone())
                .collect();
            assert!(
                names.iter().any(|name| name == emitted),
                "{emitted} missing from {names:?}"
            );
            assert!(
                !names.iter().any(|name| name == other),
                "{function} must not emit {other}, got {names:?}"
            );
            assert!(
                names.iter().any(|name| name == "int_mul"),
                "element count must scale by sizeof, missing int_mul in {names:?}"
            );
            assert!(
                names.iter().any(|name| name == "cast_ptr_to_adr"),
                "Ptr operands must convert to Address, missing cast_ptr_to_adr in {names:?}"
            );
            assert_eq!(result.concretetype(), Some(LowLevelType::Void));
        }
    }

    #[test]
    fn ptr_write_s_none_simple_call_emits_raw_memcopy() {
        use crate::annotator::model::{SomeInstance, s_none};
        use crate::flowspace::model::{SpaceOperation, Variable};

        let host = HOST_ENV
            .import_module("std.ptr")
            .and_then(|m| m.module_get("write"))
            .expect("HOST_ENV missing std.ptr.write");
        let (ann, rtyper) = initialized_rtyper();

        let dst = Variable::named("dst");
        dst.annotation
            .replace(Some(Rc::new(SomeValue::Instance(SomeInstance::new(
                None,
                false,
                Default::default(),
            )))));
        let src = Variable::named("src");
        src.annotation
            .replace(Some(Rc::new(SomeValue::Instance(SomeInstance::new(
                None,
                false,
                Default::default(),
            )))));
        let result = Variable::named("written");
        result.annotation.replace(Some(Rc::new(s_none())));

        let spaceop = SpaceOperation::new(
            "simple_call".to_string(),
            vec![
                Hlvalue::Constant(Constant::new(ConstValue::HostObject(host))),
                Hlvalue::Variable(dst.clone()),
                Hlvalue::Variable(src.clone()),
            ],
            Hlvalue::Variable(result.clone()),
        );
        let llops = empty_llops(&rtyper);
        let hop = HighLevelOp::new(rtyper.clone(), spaceop, Vec::new(), Rc::clone(&llops));
        hop.setup().expect("ptr::write hop setup");
        for var in [&dst, &src] {
            let shell = ann.binding(&Hlvalue::Variable(var.clone()));
            let repr = rtyper.getrepr(&shell).expect("operand repr");
            var.set_concretetype(Some(repr.lowleveltype().clone()));
        }
        let mut varmapping = HashMap::new();
        rtyper
            .translate_hl_to_ll(&hop, &mut varmapping)
            .expect("s_None simple_call must agree with the void write");
        let names: Vec<String> = llops
            .borrow()
            .ops
            .iter()
            .map(|op| op.opname.clone())
            .collect();
        assert!(
            names.iter().any(|name| name == "raw_memcopy"),
            "raw_memcopy missing from {names:?}"
        );
        assert!(
            names.iter().any(|name| name == "int_mul"),
            "count 1 must scale by sizeof, missing int_mul in {names:?}"
        );
        assert_eq!(result.concretetype(), Some(LowLevelType::Void));
    }

    #[test]
    fn ptr_write_of_an_integer_emits_raw_store() {
        use crate::annotator::model::{SomeInteger, s_none};
        use crate::flowspace::model::{SpaceOperation, Variable};

        let host = HOST_ENV
            .import_module("std.ptr")
            .and_then(|m| m.module_get("write"))
            .expect("HOST_ENV missing std.ptr.write");
        let (ann, rtyper) = initialized_rtyper();

        // `*mut usize` is an integer address (`tyref_is_raw_pointer`).
        let dst = Variable::named("dst");
        dst.annotation
            .replace(Some(Rc::new(SomeValue::Integer(SomeInteger::new(
                true, true,
            )))));
        let src = Variable::named("src");
        src.annotation
            .replace(Some(Rc::new(SomeValue::Integer(SomeInteger::new(
                true, true,
            )))));
        let result = Variable::named("written");
        result.annotation.replace(Some(Rc::new(s_none())));

        let spaceop = SpaceOperation::new(
            "simple_call".to_string(),
            vec![
                Hlvalue::Constant(Constant::new(ConstValue::HostObject(host))),
                Hlvalue::Variable(dst.clone()),
                Hlvalue::Variable(src.clone()),
            ],
            Hlvalue::Variable(result.clone()),
        );
        let llops = empty_llops(&rtyper);
        let hop = HighLevelOp::new(rtyper.clone(), spaceop, Vec::new(), Rc::clone(&llops));
        hop.setup().expect("ptr::write hop setup");
        for var in [&dst, &src] {
            let shell = ann.binding(&Hlvalue::Variable(var.clone()));
            let repr = rtyper.getrepr(&shell).expect("operand repr");
            var.set_concretetype(Some(repr.lowleveltype().clone()));
        }
        let mut varmapping = HashMap::new();
        rtyper
            .translate_hl_to_ll(&hop, &mut varmapping)
            .expect("integer ptr::write must store");
        let names: Vec<String> = llops
            .borrow()
            .ops
            .iter()
            .map(|op| op.opname.clone())
            .collect();
        assert!(
            names.iter().any(|name| name == "raw_store"),
            "raw_store missing from {names:?}"
        );
        assert!(
            !names.iter().any(|name| name == "raw_memcopy"),
            "primitive write is a store, not memcpy: {names:?}"
        );
        assert_eq!(result.concretetype(), Some(LowLevelType::Void));
    }

    #[test]
    fn ptr_write_of_a_pointer_word_emits_raw_store() {
        use crate::annotator::model::{SomeInstance, SomePtr, s_none};
        use crate::flowspace::model::{SpaceOperation, Variable};
        use crate::translator::rtyper::lltypesystem::lltype::{FuncType, Ptr, PtrTarget};

        let host = HOST_ENV
            .import_module("std.ptr")
            .and_then(|m| m.module_get("write"))
            .expect("HOST_ENV missing std.ptr.write");
        let (ann, rtyper) = initialized_rtyper();

        // Declared pointee T is a function-pointer word (`*mut fn()`).
        // `src` is an instance, so `r_src` is `Ptr` — the discriminator
        // that must not choose `raw_memcopy`. `ll_ptrtype.TO` is Func.
        let dst = Variable::named("dst");
        dst.annotation
            .replace(Some(Rc::new(SomeValue::Ptr(SomePtr::new(Ptr {
                TO: PtrTarget::Func(FuncType {
                    args: vec![],
                    result: LowLevelType::Void,
                    _id: Default::default(),
                }),
            })))));
        let src = Variable::named("src");
        src.annotation
            .replace(Some(Rc::new(SomeValue::Instance(SomeInstance::new(
                None,
                false,
                Default::default(),
            )))));
        let result = Variable::named("written");
        result.annotation.replace(Some(Rc::new(s_none())));

        let spaceop = SpaceOperation::new(
            "simple_call".to_string(),
            vec![
                Hlvalue::Constant(Constant::new(ConstValue::HostObject(host))),
                Hlvalue::Variable(dst.clone()),
                Hlvalue::Variable(src.clone()),
            ],
            Hlvalue::Variable(result.clone()),
        );
        let llops = empty_llops(&rtyper);
        let hop = HighLevelOp::new(rtyper.clone(), spaceop, Vec::new(), Rc::clone(&llops));
        hop.setup().expect("ptr::write hop setup");
        for var in [&dst, &src] {
            let shell = ann.binding(&Hlvalue::Variable(var.clone()));
            let repr = rtyper.getrepr(&shell).expect("operand repr");
            var.set_concretetype(Some(repr.lowleveltype().clone()));
        }
        let mut varmapping = HashMap::new();
        rtyper
            .translate_hl_to_ll(&hop, &mut varmapping)
            .expect("pointer-word ptr::write must store");
        let names: Vec<String> = llops
            .borrow()
            .ops
            .iter()
            .map(|op| op.opname.clone())
            .collect();
        assert!(
            names.iter().any(|name| name == "raw_store"),
            "raw_store missing from {names:?}"
        );
        assert!(
            !names.iter().any(|name| name == "raw_memcopy"),
            "a pointer-word write is a store even when r_src is Ptr: {names:?}"
        );
        assert_eq!(result.concretetype(), Some(LowLevelType::Void));
    }

    fn translate_ptr_write(
        dst_ann: SomeValue,
        src_ann: SomeValue,
    ) -> (
        Rc<std::cell::RefCell<crate::translator::rtyper::rtyper::LowLevelOpList>>,
        crate::flowspace::model::Variable,
        Result<(), TyperError>,
    ) {
        use crate::annotator::model::s_none;
        use crate::flowspace::model::{SpaceOperation, Variable};

        let host = HOST_ENV
            .import_module("std.ptr")
            .and_then(|m| m.module_get("write"))
            .expect("HOST_ENV missing std.ptr.write");
        let (ann, rtyper) = initialized_rtyper();

        let dst = Variable::named("dst");
        dst.annotation.replace(Some(Rc::new(dst_ann)));
        let src = Variable::named("src");
        src.annotation.replace(Some(Rc::new(src_ann)));
        let result = Variable::named("written");
        result.annotation.replace(Some(Rc::new(s_none())));

        let spaceop = SpaceOperation::new(
            "simple_call".to_string(),
            vec![
                Hlvalue::Constant(Constant::new(ConstValue::HostObject(host))),
                Hlvalue::Variable(dst.clone()),
                Hlvalue::Variable(src.clone()),
            ],
            Hlvalue::Variable(result.clone()),
        );
        let llops = empty_llops(&rtyper);
        let hop = HighLevelOp::new(rtyper.clone(), spaceop, Vec::new(), Rc::clone(&llops));
        hop.setup().expect("ptr::write hop setup");
        for var in [&dst, &src] {
            let shell = ann.binding(&Hlvalue::Variable(var.clone()));
            let repr = rtyper.getrepr(&shell).expect("operand repr");
            var.set_concretetype(Some(repr.lowleveltype().clone()));
        }
        let mut varmapping = HashMap::new();
        let translated = rtyper.translate_hl_to_ll(&hop, &mut varmapping);
        (llops, result, translated)
    }

    fn hlvalue_lltype(v: &Hlvalue) -> Option<LowLevelType> {
        match v {
            Hlvalue::Variable(var) => var.concretetype(),
            Hlvalue::Constant(c) => c.concretetype.clone(),
        }
    }

    fn raw_store_value_lltype(ops: &[crate::flowspace::model::SpaceOperation]) -> LowLevelType {
        let store = ops
            .iter()
            .find(|op| op.opname == "raw_store")
            .unwrap_or_else(|| panic!("raw_store missing from {ops:?}"));
        hlvalue_lltype(&store.args[2]).expect("raw_store value concretetype")
    }

    #[test]
    fn ptr_write_of_u8_stores_char_width() {
        use crate::annotator::model::{SomeInteger, SomePtr};
        use crate::translator::rtyper::lltypesystem::rffi::{self, CCHARP};

        // `*mut u8` annotates as `SomePtr(CCHARP)`. Integer annotations
        // collapse `u8` to Unsigned (`scalar_value_type`); the store
        // value must be Char (`jtransform.py` `rewrite_op_raw_store`
        // reads `op.args[2].concretetype`).
        let LowLevelType::Ptr(ccharp) = (*CCHARP).clone() else {
            panic!("CCHARP is a pointer");
        };
        let (llops, result, translated) = translate_ptr_write(
            SomeValue::Ptr(SomePtr::new((*ccharp).clone())),
            SomeValue::Integer(SomeInteger::new(true, true)),
        );
        translated.expect("u8 ptr::write must store");
        let ops = llops.borrow();
        let names: Vec<&str> = ops.ops.iter().map(|op| op.opname.as_str()).collect();
        assert!(
            names.contains(&"raw_store"),
            "raw_store missing from {names:?}"
        );
        assert!(
            !names.contains(&"raw_memcopy"),
            "primitive write is a store, not memcpy: {names:?}"
        );
        let value_ll = raw_store_value_lltype(&ops.ops);
        assert_eq!(
            rffi::sizeof(&value_ll).expect("sized store value"),
            ConstValue::Int(1)
        );
        assert!(
            !matches!(value_ll, LowLevelType::Signed | LowLevelType::Unsigned),
            "u8 store must not be a machine word, got {value_ll:?}"
        );
        assert_eq!(result.concretetype(), Some(LowLevelType::Void));
    }

    #[test]
    fn ptr_write_of_u16_and_u32_stores_declared_width() {
        use crate::annotator::model::{SomeInteger, SomePtr};
        use crate::translator::rtyper::lltypesystem::rffi::{self, UINTP, USHORTP};

        let src = SomeValue::Integer(SomeInteger::new(true, true));
        for (ptr_ty, width) in [((*USHORTP).clone(), 2i64), ((*UINTP).clone(), 4i64)] {
            let LowLevelType::Ptr(p) = ptr_ty else {
                panic!("expected pointer");
            };
            let (llops, result, translated) =
                translate_ptr_write(SomeValue::Ptr(SomePtr::new((*p).clone())), src.clone());
            translated.unwrap_or_else(|err| panic!("{width}-byte ptr::write must store: {err}"));
            let ops = llops.borrow();
            let names: Vec<&str> = ops.ops.iter().map(|op| op.opname.as_str()).collect();
            assert!(
                names.contains(&"raw_store"),
                "raw_store missing from {names:?}"
            );
            assert!(
                !names.contains(&"raw_memcopy"),
                "primitive write is a store, not memcpy: {names:?}"
            );
            let value_ll = raw_store_value_lltype(&ops.ops);
            assert_eq!(
                rffi::sizeof(&value_ll).expect("sized store value"),
                ConstValue::Int(width),
                "declared width {width}, got {value_ll:?}"
            );
            assert!(
                !matches!(value_ll, LowLevelType::Signed | LowLevelType::Unsigned),
                "collapsed integer width must not remain a machine word: {value_ll:?}"
            );
            assert_eq!(result.concretetype(), Some(LowLevelType::Void));
        }
    }

    #[test]
    fn ptr_write_array_arm_sizes_fixed_and_rejects_varsize() {
        use crate::annotator::model::{SomeInteger, SomePtr};
        use crate::translator::rtyper::lltypesystem::lltype::{
            Array, FixedSizeArray, Ptr, PtrTarget,
        };

        // FixedSizeArray is sized (`sizeof(T)`); `ptr::write` copies it.
        let fixed = SomeValue::Ptr(SomePtr::new(Ptr {
            TO: PtrTarget::FixedSizeArray(FixedSizeArray::new(LowLevelType::Signed, 4)),
        }));
        let (llops, result, translated) = translate_ptr_write(fixed.clone(), fixed);
        translated.expect("FixedSizeArray ptr::write copies sizeof(T)");
        let names: Vec<String> = llops
            .borrow()
            .ops
            .iter()
            .map(|op| op.opname.clone())
            .collect();
        assert!(
            names.iter().any(|name| name == "raw_memcopy"),
            "raw_memcopy missing from {names:?}"
        );
        assert!(
            !names.iter().any(|name| name == "raw_store"),
            "a sized array is memcpy, not a word store: {names:?}"
        );
        assert_eq!(result.concretetype(), Some(LowLevelType::Void));

        // A varsize Array has no length on this hop (`ptr::write` is
        // `(dst, src)`). `rgc.py` `ll_arraycopy` copies
        // `sizeof(TP.OF) * length`; fail with the pointee named.
        let varsize = SomeValue::Ptr(SomePtr::new(Ptr {
            TO: PtrTarget::Array(Array::new(LowLevelType::Signed)),
        }));
        let (_, _, translated) =
            translate_ptr_write(varsize, SomeValue::Integer(SomeInteger::new(true, true)));
        let err = translated.expect_err("varsize Array pointee cannot be sized");
        let msg = err.to_string();
        assert!(
            msg.contains("ptr::write"),
            "TyperError must name ptr::write: {msg}"
        );
        assert!(
            msg.contains("Array Signed"),
            "TyperError must name the pointee: {msg}"
        );
    }

    #[test]
    fn ptr_write_of_resolved_forward_reference_struct_copies_by_value() {
        use crate::annotator::model::SomePtr;
        use crate::translator::rtyper::lltypesystem::lltype::{
            ForwardReference, Ptr, PtrTarget, Struct,
        };

        // `ForwardReference.become` (`lltype.py`) makes the pointee a
        // Struct before `sizeof` / `raw_memcopy`. The enum variant stays
        // `ForwardReference` until `become_container`.
        let real = LowLevelType::Struct(Box::new(Struct::new(
            "S",
            vec![("x".into(), LowLevelType::Signed)],
        )));
        let fwd = ForwardReference::new();
        fwd.r#become(real.clone()).unwrap();
        let pointee = LowLevelType::ForwardReference(Box::new(fwd.clone()));
        assert!(
            ptr_write_copies_pointee_by_value(Some(&pointee)),
            "resolved ForwardReference Struct is copied by value"
        );
        let item = copy_nonoverlapping_item_type(&pointee).expect("sizeof path resolves");
        assert_eq!(item, real);

        let dst = SomeValue::Ptr(SomePtr::new(Ptr {
            TO: PtrTarget::ForwardReference(fwd),
        }));
        let (llops, result, translated) = translate_ptr_write(dst.clone(), dst);
        translated.expect("resolved ForwardReference struct ptr::write copies sizeof(T)");
        let names: Vec<String> = llops
            .borrow()
            .ops
            .iter()
            .map(|op| op.opname.clone())
            .collect();
        assert!(
            names.iter().any(|name| name == "raw_memcopy"),
            "raw_memcopy missing from {names:?}"
        );
        assert!(
            !names.iter().any(|name| name == "raw_store"),
            "a resolved ForwardReference Struct is memcpy, not a word store: {names:?}"
        );
        assert_eq!(result.concretetype(), Some(LowLevelType::Void));
    }

    #[test]
    fn copy_nonoverlapping_ccharp_scales_by_item_not_array() {
        use crate::annotator::model::{SomeInteger, SomePtr, s_none};
        use crate::flowspace::model::{SpaceOperation, Variable};
        use crate::translator::rtyper::lltypesystem::rffi::CCHARP;

        let host = HOST_ENV
            .import_module("std.ptr")
            .and_then(|m| m.module_get("copy_nonoverlapping"))
            .expect("HOST_ENV missing std.ptr.copy_nonoverlapping");
        let (ann, rtyper) = initialized_rtyper();

        // `CCHARP` is `Ptr(Array(Char, nolength))`. sizeof of the Array
        // itself errors (`_is_varsize`); the copy is `count` Char items.
        let LowLevelType::Ptr(ccharp) = (*CCHARP).clone() else {
            panic!("CCHARP is a pointer");
        };
        let src = Variable::named("src");
        src.annotation
            .replace(Some(Rc::new(SomeValue::Ptr(SomePtr::new(
                (*ccharp).clone(),
            )))));
        let dst = Variable::named("dst");
        dst.annotation
            .replace(Some(Rc::new(SomeValue::Ptr(SomePtr::new(
                (*ccharp).clone(),
            )))));
        let count = Variable::named("count");
        count
            .annotation
            .replace(Some(Rc::new(SomeValue::Integer(SomeInteger::new(
                true, true,
            )))));
        let result = Variable::named("copied");
        result.annotation.replace(Some(Rc::new(s_none())));

        let spaceop = SpaceOperation::new(
            "simple_call".to_string(),
            vec![
                Hlvalue::Constant(Constant::new(ConstValue::HostObject(host))),
                Hlvalue::Variable(src.clone()),
                Hlvalue::Variable(dst.clone()),
                Hlvalue::Variable(count.clone()),
            ],
            Hlvalue::Variable(result.clone()),
        );
        let llops = empty_llops(&rtyper);
        let hop = HighLevelOp::new(rtyper.clone(), spaceop, Vec::new(), Rc::clone(&llops));
        hop.setup().expect("copy_nonoverlapping hop setup");
        for var in [&src, &dst, &count] {
            let shell = ann.binding(&Hlvalue::Variable(var.clone()));
            let repr = rtyper.getrepr(&shell).expect("operand repr");
            var.set_concretetype(Some(repr.lowleveltype().clone()));
        }
        let mut varmapping = HashMap::new();
        rtyper
            .translate_hl_to_ll(&hop, &mut varmapping)
            .expect("CCHARP copy_nonoverlapping must scale by sizeof(Char)");
        let names: Vec<String> = llops
            .borrow()
            .ops
            .iter()
            .map(|op| op.opname.clone())
            .collect();
        assert!(
            names.iter().any(|name| name == "raw_memcopy"),
            "raw_memcopy missing from {names:?}"
        );
        assert!(
            names.iter().any(|name| name == "int_mul"),
            "element count must scale by sizeof(Char), missing int_mul in {names:?}"
        );
        assert!(
            names.iter().any(|name| name == "cast_ptr_to_adr"),
            "Ptr operands must convert to Address, missing cast_ptr_to_adr in {names:?}"
        );
        assert_eq!(result.concretetype(), Some(LowLevelType::Void));
    }

    #[test]
    fn install_default_typers_registers_rffi_cast() {
        // `ForceCastEntry` (`ll2ctypes.py`); `rffi.cast = force_cast`.
        let rffi = HOST_ENV
            .import_module("rpython.rtyper.lltypesystem.rffi")
            .and_then(|m| m.module_get("cast"))
            .expect("HOST_ENV missing rffi.cast");
        let force = HOST_ENV
            .import_module("rpython.rtyper.lltypesystem.ll2ctypes")
            .and_then(|m| m.module_get("force_cast"))
            .expect("HOST_ENV missing ll2ctypes.force_cast");
        assert!(
            lookup_typer(&rffi).is_some(),
            "BUILTIN_TYPER missing entry for `rffi.cast`"
        );
        assert_eq!(rffi, force, "rffi.cast is ll2ctypes.force_cast");
        assert!(
            lookup_typer(&force).is_some(),
            "BUILTIN_TYPER missing entry for `ll2ctypes.force_cast`"
        );
    }

    #[test]
    fn install_default_typers_registers_std_alloc_from_host_env() {
        for (module, attr) in [
            ("std.alloc", "alloc"),
            ("std.alloc", "alloc_zeroed"),
            ("alloc.alloc", "alloc"),
            ("alloc.alloc", "alloc_zeroed"),
        ] {
            let host = HOST_ENV
                .import_module(module)
                .and_then(|m| m.module_get(attr))
                .unwrap_or_else(|| panic!("HOST_ENV missing {module}.{attr}"));
            assert!(
                lookup_typer(&host).is_some(),
                "BUILTIN_TYPER missing entry for `{module}.{attr}`"
            );
        }
        let std_zeroed = HOST_ENV
            .import_module("std.alloc")
            .and_then(|m| m.module_get("alloc_zeroed"))
            .expect("std.alloc.alloc_zeroed");
        let alloc_zeroed = HOST_ENV
            .import_module("alloc.alloc")
            .and_then(|m| m.module_get("alloc_zeroed"))
            .expect("alloc.alloc.alloc_zeroed");
        assert_eq!(
            std_zeroed, alloc_zeroed,
            "alloc::alloc::alloc_zeroed shares the std.alloc HostObject"
        );
    }

    #[test]
    fn rtype_raw_memmove_accepts_constant_null_addresses() {
        use crate::annotator::model::{SomeInteger, SomeValue};
        use crate::flowspace::model::{ConstValue, Constant, Hlvalue};
        use crate::translator::rtyper::lltypesystem::llmemory::SomeAddress;
        use crate::translator::rtyper::lltypesystem::lltype::_address;
        use crate::translator::rtyper::rint::signed_repr;
        use crate::translator::rtyper::rmodel::address_repr;
        use std::sync::Arc;

        let hop = dummy_hop();
        let null = Constant::with_concretetype(
            ConstValue::LLAddress(_address::Null),
            LowLevelType::Address,
        );
        for _ in 0..2 {
            hop.args_v
                .borrow_mut()
                .push(Hlvalue::Constant(null.clone()));
            let mut s = SomeValue::Address(SomeAddress::new());
            s.set_const_box(null.clone());
            hop.args_s.borrow_mut().push(s);
            hop.args_r
                .borrow_mut()
                .push(Some(address_repr() as Arc<dyn Repr>));
        }
        hop.args_v
            .borrow_mut()
            .push(Hlvalue::Constant(Constant::with_concretetype(
                ConstValue::Int(0),
                LowLevelType::Signed,
            )));
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Integer(SomeInteger::new(false, false)));
        hop.args_r
            .borrow_mut()
            .push(Some(signed_repr() as Arc<dyn Repr>));

        rtype_raw_memmove(&hop, &HashMap::new())
            .expect("RawMemmoveEntry.specialize_call has no constant-NULL check");
        let llops = hop.llops.borrow();
        assert!(
            llops.ops.iter().any(|op| op.opname == "raw_memmove"),
            "raw_memmove missing from {:?}",
            llops.ops.iter().map(|op| &op.opname).collect::<Vec<_>>()
        );
    }

    #[test]
    fn install_default_typers_registers_object_init_qualname_builtin() {
        // rbuiltin.py — `@typer_for(object.__init__)`.
        let host = HOST_ENV
            .lookup_builtin("object.__init__")
            .expect("HOST_ENV missing `object.__init__` qualname builtin");
        assert!(
            lookup_typer(&host).is_some(),
            "BUILTIN_TYPER missing entry for `object.__init__`"
        );
    }

    pub(crate) fn assert_findbltintyper(host: HostObject, expected: BuiltinTyperFn, label: &str) {
        let f = BuiltinFunctionRepr::new(host)
            .findbltintyper()
            .unwrap_or_else(|e| panic!("{label}: findbltintyper: {e}"));
        assert!(
            std::ptr::eq(f as *const (), expected as *const ()),
            "{label} must resolve to the registered typer"
        );
    }

    #[test]
    fn findbltintyper_resolves_reversed() {
        // rbuiltin.py `typer_for(reversed)` — production dispatch is
        // `BuiltinFunctionRepr.findbltintyper`, not a direct typer call.
        let host = HOST_ENV
            .lookup_builtin("reversed")
            .expect("HOST_ENV missing builtin `reversed`");
        assert_findbltintyper(host, rtype_builtin_reversed, "reversed");
    }

    #[test]
    fn findbltintyper_resolves_hlinvoke_and_dict_constructors() {
        // rbuiltin.py `typer_for(objectmodel.hlinvoke)` /
        // `typer_for(objectmodel.r_dict)` /
        // `typer_for(objectmodel.r_ordereddict)` /
        // `typer_for(OrderedDict)`.
        let hlinvoke = HOST_ENV
            .import_module("rpython.rlib.objectmodel")
            .and_then(|m| m.module_get("hlinvoke"))
            .expect("HOST_ENV missing objectmodel.hlinvoke");
        assert_findbltintyper(hlinvoke, rtype_hlinvoke, "objectmodel.hlinvoke");
        for (module, attr, label) in [
            ("rpython.rlib.objectmodel", "r_dict", "objectmodel.r_dict"),
            (
                "rpython.rlib.objectmodel",
                "r_ordereddict",
                "objectmodel.r_ordereddict",
            ),
            ("collections", "OrderedDict", "collections.OrderedDict"),
        ] {
            let host = HOST_ENV
                .import_module(module)
                .and_then(|m| m.module_get(attr))
                .unwrap_or_else(|| panic!("HOST_ENV missing {label}"));
            assert_findbltintyper(host, rtype_dict_constructor, label);
        }
    }

    #[test]
    #[allow(non_snake_case)]
    fn findbltintyper_resolves_EnvironmentError_init() {
        // rbuiltin.py `typer_for(EnvironmentError.__init__)`.  The
        // HostObject must live in HOST_ENV; `install_default_typers`
        // skips names that `lookup_builtin` does not return.
        let host = HOST_ENV
            .lookup_builtin("EnvironmentError.__init__")
            .expect("HOST_ENV missing `EnvironmentError.__init__` qualname builtin");
        assert_findbltintyper(
            host,
            rtype_EnvironmentError__init__,
            "EnvironmentError.__init__",
        );
    }

    #[test]
    fn install_default_typers_registers_varsize_gc_header_allocs() {
        for leaf in [
            "alloc_varsize_with_gc_header",
            "alloc_varsize_with_gc_header_zeroed",
            "alloc_varsize_with_gc_header_immortal",
            "alloc_varsize_with_gc_header_immortal_zeroed",
            "dealloc_varsize_with_gc_header",
        ] {
            let host = HOST_ENV
                .import_module(crate::runtime_names::modules::GC_HEADER)
                .and_then(|m| m.module_get(leaf))
                .unwrap_or_else(|| panic!("HOST_ENV missing majit_gc.header.{leaf}"));
            assert!(
                lookup_typer(&host).is_some(),
                "BUILTIN_TYPER missing entry for `majit_gc.header.{leaf}`"
            );
        }
    }

    #[test]
    fn rtype_builtin_bool_rejects_nb_args_mismatch() {
        let hop = dummy_hop();
        // nb_args = 0 → should err.
        let err = rtype_builtin_bool(&hop, &HashMap::new()).unwrap_err();
        assert!(err.to_string().contains("rtype_builtin_bool"));
    }

    /// `rgc.py` `AddMemoryPressureEntry.specialize_call` genops
    /// `gc_add_memory_pressure` with a Signed size and the object arg,
    /// result Void.
    #[test]
    fn rtype_add_memory_pressure_emits_gc_add_memory_pressure_void_llop() {
        use crate::annotator::model::SomeInteger;
        use crate::flowspace::model::{Hlvalue, Variable};
        use crate::translator::rtyper::rint::IntegerRepr;

        let hop = dummy_hop();
        let size = Variable::named("v_size");
        size.set_concretetype(Some(LowLevelType::Signed));
        hop.args_v.borrow_mut().push(Hlvalue::Variable(size));
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Integer(SomeInteger::new(false, false)));
        let signed_repr: Arc<dyn Repr> =
            Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int")));
        hop.args_r.borrow_mut().push(Some(signed_repr.clone()));

        let obj = Variable::named("v_obj");
        obj.set_concretetype(Some(LowLevelType::Signed));
        hop.args_v.borrow_mut().push(Hlvalue::Variable(obj));
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Integer(SomeInteger::new(false, false)));
        hop.args_r.borrow_mut().push(Some(signed_repr));

        let result = rtype_add_memory_pressure(&hop, &HashMap::new())
            .unwrap()
            .expect("s_None specialize_call must return its Void Variable");

        let llops = hop.llops.borrow();
        let last = llops.ops.last().expect("gc_add_memory_pressure is emitted");
        assert_eq!(result, last.result);
        assert_eq!(last.opname, "gc_add_memory_pressure");
        assert_eq!(last.args.len(), 2, "specialize_call emits [v_size, v_obj]");
        match &last.args[0] {
            Hlvalue::Variable(v) => assert_eq!(v.concretetype(), Some(LowLevelType::Signed)),
            other => panic!("size must stay a Signed Variable, got {other:?}"),
        }
        match &last.args[1] {
            Hlvalue::Variable(v) => assert_eq!(v.concretetype(), Some(LowLevelType::Signed)),
            other => panic!("object must keep its source repr, got {other:?}"),
        }
        match &last.result {
            Hlvalue::Variable(v) => assert_eq!(v.concretetype(), Some(LowLevelType::Void)),
            other => panic!("result must be a Void Variable, got {other:?}"),
        }
        assert!(
            llops._called_exception_is_here_or_cannot_occur,
            "the typer must declare that add_memory_pressure cannot raise",
        );
    }

    #[test]
    fn rtype_add_memory_pressure_one_arg_omits_object() {
        use crate::annotator::model::SomeInteger;
        use crate::flowspace::model::{Hlvalue, Variable};
        use crate::translator::rtyper::rint::IntegerRepr;

        let hop = dummy_hop();
        let size = Variable::named("v_size");
        size.set_concretetype(Some(LowLevelType::Signed));
        hop.args_v.borrow_mut().push(Hlvalue::Variable(size));
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Integer(SomeInteger::new(false, false)));
        let signed_repr: Arc<dyn Repr> =
            Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int")));
        hop.args_r.borrow_mut().push(Some(signed_repr));

        rtype_add_memory_pressure(&hop, &HashMap::new())
            .unwrap()
            .expect("one-arg specialize_call still returns Void");
        let llops = hop.llops.borrow();
        let last = llops.ops.last().expect("gc_add_memory_pressure is emitted");
        assert_eq!(last.opname, "gc_add_memory_pressure");
        assert_eq!(last.args.len(), 1, "object=None form is [v_size] only");
        match &last.result {
            Hlvalue::Variable(v) => assert_eq!(v.concretetype(), Some(LowLevelType::Void)),
            other => panic!("result must be a Void Variable, got {other:?}"),
        }
    }

    /// `rtyper/debug.py Entry.specialize_call` genops void
    /// `debug_assert_not_none` and returns the input `v0`.
    #[test]
    fn rtype_ll_assert_not_none_emits_debug_assert_not_none_and_returns_v0() {
        use crate::annotator::model::SomeInteger;
        use crate::flowspace::model::Variable;
        use crate::translator::rtyper::rint::IntegerRepr;

        let hop = dummy_hop();
        let v0 = Variable::named("v0");
        v0.set_concretetype(Some(LowLevelType::Signed));
        hop.args_v.borrow_mut().push(Hlvalue::Variable(v0.clone()));
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Integer(SomeInteger::new(false, false)));
        let signed_repr: Arc<dyn Repr> =
            Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int")));
        hop.args_r.borrow_mut().push(Some(signed_repr));

        let result = rtype_ll_assert_not_none(&hop, &HashMap::new())
            .unwrap()
            .expect("specialize_call returns v0");
        assert_eq!(result, Hlvalue::Variable(v0));

        let llops = hop.llops.borrow();
        let last = llops.ops.last().expect("debug_assert_not_none is emitted");
        assert_eq!(last.opname, "debug_assert_not_none");
        assert_eq!(last.args.len(), 1);
        assert_eq!(last.args[0], result);
        match &last.result {
            Hlvalue::Variable(v) => assert_eq!(v.concretetype(), Some(LowLevelType::Void)),
            other => panic!("genop result must be Void, got {other:?}"),
        }
        assert!(
            llops._called_exception_is_here_or_cannot_occur,
            "specialize_call calls hop.exception_cannot_occur()",
        );
    }

    /// `Entry(_about_=ll_assert).specialize_call` genops a void
    /// `debug_assert` of the condition and the message, and returns None.
    #[test]
    fn rtype_ll_assert_emits_debug_assert_and_returns_none() {
        use crate::annotator::model::{SomeBool, SomeString};
        use crate::flowspace::model::Variable;

        let hop = dummy_hop();
        let condition = Variable::named("x");
        condition.set_concretetype(Some(LowLevelType::Bool));
        let message = Constant::new(ConstValue::byte_str("msg"));
        let mut s_message = SomeString::new(false, false);
        s_message.inner.base.const_box = Some(message.clone());
        *hop.args_v.borrow_mut() = vec![
            Hlvalue::Variable(condition.clone()),
            Hlvalue::Constant(message.clone()),
        ];
        *hop.args_s.borrow_mut() = vec![
            SomeValue::Bool(SomeBool::new()),
            SomeValue::String(s_message),
        ];
        *hop.args_r.borrow_mut() = vec![
            Some(crate::translator::rtyper::rbool::bool_repr()),
            Some(crate::translator::rtyper::rstr::string_repr()),
        ];

        let keyword = HashMap::from([("i_msg".to_string(), 1)]);
        assert!(rtype_ll_assert(&hop, &keyword).is_err());
        assert!(rtype_ll_assert_not_none(&hop, &keyword).is_err());
        assert!(rtype_ll_assert(&hop, &HashMap::new()).unwrap().is_none());
        let llops = hop.llops.borrow();
        let [op] = llops.ops.as_slice() else {
            panic!("one operation, got {:?}", llops.ops);
        };
        assert_eq!(op.opname, "debug_assert");
        assert_eq!(op.args[0], Hlvalue::Variable(condition));
        let Hlvalue::Constant(c_message) = &op.args[1] else {
            panic!("the message is a constant");
        };
        assert_eq!(c_message.value, message.value);
        assert_eq!(c_message.concretetype, Some(LowLevelType::Void));
        assert!(llops._called_exception_is_here_or_cannot_occur);
    }

    #[test]
    fn rtype_ll_assert_not_none_rejects_s_none() {
        let hop = dummy_hop();
        hop.args_s
            .borrow_mut()
            .push(crate::annotator::model::s_none());
        let err = rtype_ll_assert_not_none(&hop, &HashMap::new()).unwrap_err();
        assert!(
            err.to_string().contains("ll_assert_not_none(None)"),
            "got {err}"
        );
    }

    #[test]
    fn rtype_record_exact_value_calls_ll_record_exact_value() {
        use crate::annotator::model::SomeInteger;
        use crate::flowspace::model::Variable;
        use crate::translator::rtyper::rint::IntegerRepr;

        let ann = crate::annotator::annrpython::RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper.initialize_exceptiondata().unwrap();
        let hop = HighLevelOp::new(
            rtyper.clone(),
            crate::flowspace::model::SpaceOperation::new(
                "simple_call",
                Vec::new(),
                Hlvalue::Variable(Variable::new()),
            ),
            Vec::new(),
            empty_llops(&rtyper),
        );
        let signed_repr: Arc<dyn Repr> =
            Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int")));
        let args: Vec<Hlvalue> = ["v_value", "v_const"]
            .into_iter()
            .map(|name| {
                let v = Variable::named(name);
                v.set_concretetype(Some(LowLevelType::Signed));
                Hlvalue::Variable(v)
            })
            .collect();
        for v in &args {
            hop.args_v.borrow_mut().push(v.clone());
            hop.args_s
                .borrow_mut()
                .push(SomeValue::Integer(SomeInteger::new(false, false)));
            hop.args_r.borrow_mut().push(Some(signed_repr.clone()));
        }
        *hop.r_result.borrow_mut() = Some(signed_repr);

        let result = rtype_record_exact_value(&hop, &HashMap::new()).unwrap();
        let llops = hop.llops.borrow();
        let [call] = llops.ops.as_slice() else {
            panic!("one operation, got {:?}", llops.ops);
        };
        assert_eq!(call.opname, "direct_call");
        assert_eq!(&call.args[1..], args);
        assert_eq!(result.as_ref(), Some(&call.result));
        assert!(llops._called_exception_is_here_or_cannot_occur);
    }

    #[test]
    fn ll_record_exact_value_asserts_records_and_returns_the_constant() {
        for (lltype, eq_ops) in [
            (LowLevelType::Signed, vec!["int_eq"]),
            (
                LowLevelType::Bool,
                vec!["cast_bool_to_int", "cast_bool_to_int", "int_eq"],
            ),
            (
                crate::translator::rtyper::lltypesystem::rstr::STRPTR.clone(),
                vec!["ptr_eq"],
            ),
            (LowLevelType::Address, vec!["adr_eq"]),
            (LowLevelType::Void, vec![]),
        ] {
            let helper = build_ll_record_exact_value_graph(lltype).unwrap();
            let graph = helper.graph.borrow();
            let start = graph.startblock.borrow();
            let opnames: Vec<_> = start
                .operations
                .iter()
                .map(|op| op.opname.as_str())
                .collect();
            let expected: Vec<_> = eq_ops
                .into_iter()
                .chain(["debug_assert", "jit_record_exact_value"])
                .collect();
            assert_eq!(opnames, expected);
            assert_eq!(start.operations.last().unwrap().args, start.inputargs);
            let link = start.exits[0].borrow();
            assert_eq!(link.args, [Some(start.inputargs[1].clone())]);
        }
    }

    #[test]
    fn findbltintyper_resolves_record_exact_value_from_extregistry() {
        let host = HOST_ENV
            .import_module("majit_rlib.jit")
            .and_then(|m| m.module_get("record_exact_value"))
            .expect("HOST_ENV missing majit_rlib.jit.record_exact_value");
        assert_findbltintyper(
            host,
            rtype_record_exact_value,
            "majit_rlib.jit.record_exact_value",
        );
    }

    #[test]
    fn findbltintyper_resolves_ll_assert_not_none_from_extregistry() {
        let host = host_bltin("majit_rlib.debug.ll_assert_not_none");
        assert_findbltintyper(
            host,
            rtype_ll_assert_not_none,
            "majit_rlib.debug.ll_assert_not_none",
        );
        let host = host_bltin("majit_rlib.debug.ll_assert");
        assert_findbltintyper(host, rtype_ll_assert, "majit_rlib.debug.ll_assert");
        let qualified = HOST_ENV.import_module("majit_rlib.debug").unwrap();
        let bare = HOST_ENV.import_module("debug").unwrap();
        for name in ["ll_assert", "ll_assert_not_none"] {
            let member = bare.module_get(name).unwrap();
            assert_eq!(member, qualified.module_get(name).unwrap());
        }
    }

    #[test]
    fn findbltintyper_resolves_add_memory_pressure_from_extregistry() {
        let host = HOST_ENV
            .import_module(crate::runtime_names::modules::GC)
            .and_then(|m| m.module_get("add_memory_pressure"))
            .expect("HOST_ENV missing majit_gc.add_memory_pressure");
        assert_findbltintyper(
            host,
            rtype_add_memory_pressure,
            "majit_gc.add_memory_pressure",
        );
    }

    /// `rvirtualizable.py VirtualizableInstanceRepr.hook_access_field`
    /// emits the force for every redirected field.  Pyre spells that hook as a
    /// callable marker, so this typer is what each frame gateway's force
    /// resolves to, and its emitted shape is what `jtransform.py
    /// rewrite_op_jit_force_virtualizable` matches on when it deletes the op
    /// from a looked-inside graph.  A wrong arity, a lost repr conversion or a
    /// missing exception declaration would break every gateway silently.
    #[test]
    fn rtype_jit_force_virtualizable_emits_a_three_argument_void_llop() {
        use crate::annotator::model::SomeInteger;
        use crate::flowspace::model::{ConstValue, Hlvalue, Variable};
        use crate::translator::rtyper::rint::IntegerRepr;

        let hop = dummy_hop();
        let frame = Variable::named("v_frame");
        frame.set_concretetype(Some(LowLevelType::Signed));
        hop.args_v.borrow_mut().push(Hlvalue::Variable(frame));
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Integer(SomeInteger::new(false, false)));
        let frame_repr: Arc<dyn Repr> =
            Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int")));
        hop.args_r.borrow_mut().push(Some(frame_repr));

        // The marker returns None normally. Returning no Hlvalue here would
        // tell translate_hl_to_ll that the call never returns and reject the
        // annotator's s_None result at every descriptor gateway.
        let result = rtype_jit_force_virtualizable(&hop, &HashMap::new())
            .unwrap()
            .expect("a None-returning marker must return its Void Variable");

        let llops = hop.llops.borrow();
        let last = llops.ops.last().expect("the force llop is emitted");
        assert_eq!(result, last.result);
        assert_eq!(last.opname, "jit_force_virtualizable");
        assert_eq!(
            last.args.len(),
            3,
            "hook_access_field emits [vinst, cname, cflags]",
        );
        match &last.args[0] {
            Hlvalue::Variable(v) => assert_eq!(v.concretetype(), Some(LowLevelType::Signed)),
            other => panic!("the frame argument must stay a Variable, got {other:?}"),
        }
        match &last.args[1] {
            Hlvalue::Constant(c) => assert_eq!(c.concretetype, Some(LowLevelType::Void)),
            other => panic!("cname must be a Void constant, got {other:?}"),
        }
        match &last.args[2] {
            Hlvalue::Constant(c) => {
                assert_eq!(c.concretetype, Some(LowLevelType::Void));
                assert!(matches!(c.value, ConstValue::Dict(_)));
            }
            other => panic!("cflags must be a Void dict constant, got {other:?}"),
        }
        match &last.result {
            Hlvalue::Variable(v) => assert_eq!(v.concretetype(), Some(LowLevelType::Void)),
            other => panic!("the force result must be a Void Variable, got {other:?}"),
        }
        assert!(
            llops._called_exception_is_here_or_cannot_occur,
            "the typer must declare that the force cannot raise",
        );
    }

    /// `rclass.py InstanceRepr.hook_setfield` emits the llop for every
    /// quasi-immutable field write. Pyre spells that hook as a callable
    /// marker, so this typer is what each setter's force resolves to,
    /// and its emitted shape is what `jtransform.py
    /// rewrite_op_jit_force_quasi_immutable` matches on.
    #[test]
    fn rtype_jit_force_quasi_immutable_emits_a_two_argument_void_llop() {
        use crate::annotator::model::{SomeInteger, SomeString};
        use crate::flowspace::model::{ConstValue, Constant, Hlvalue, Variable};
        use crate::translator::rtyper::rint::IntegerRepr;

        let hop = dummy_hop();
        let inst = Variable::named("v_inst");
        inst.set_concretetype(Some(LowLevelType::Signed));
        hop.args_v.borrow_mut().push(Hlvalue::Variable(inst));
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Integer(SomeInteger::new(false, false)));
        let inst_repr: Arc<dyn Repr> =
            Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int")));
        hop.args_r.borrow_mut().push(Some(inst_repr));

        let mut s_field = SomeString::new(false, false);
        s_field.inner.base.const_box = Some(Constant::new(ConstValue::byte_str("mutate_closure")));
        hop.args_v
            .borrow_mut()
            .push(Hlvalue::Constant(Constant::new(ConstValue::byte_str(
                "mutate_closure",
            ))));
        hop.args_s.borrow_mut().push(SomeValue::String(s_field));
        hop.args_r.borrow_mut().push(None);

        let result = rtype_jit_force_quasi_immutable(&hop, &HashMap::new())
            .unwrap()
            .expect("a None-returning marker must return its Void Variable");

        let llops = hop.llops.borrow();
        let last = llops.ops.last().expect("the quasi-immut llop is emitted");
        assert_eq!(result, last.result);
        assert_eq!(last.opname, "jit_force_quasi_immutable");
        assert_eq!(
            last.args.len(),
            2,
            "hook_setfield emits [vinst, c_fieldname]",
        );
        match &last.args[0] {
            Hlvalue::Variable(v) => assert_eq!(v.concretetype(), Some(LowLevelType::Signed)),
            other => panic!("the instance argument must stay a Variable, got {other:?}"),
        }
        match &last.args[1] {
            Hlvalue::Constant(c) => {
                assert_eq!(c.concretetype, Some(LowLevelType::Void));
                assert_eq!(c.value.as_pystr(), Some("mutate_closure"));
            }
            other => panic!("c_fieldname must be a Void constant, got {other:?}"),
        }
        match &last.result {
            Hlvalue::Variable(v) => assert_eq!(v.concretetype(), Some(LowLevelType::Void)),
            other => panic!("the force result must be a Void Variable, got {other:?}"),
        }
        assert!(
            llops._called_exception_is_here_or_cannot_occur,
            "the typer must declare that the force cannot raise",
        );
    }

    /// `_LLOpEntry.specialize_call` genops the catalogued opname. Arg 0
    /// is RESULTTYPE (skipped); the remaining args are the llop operands.
    #[test]
    fn rtype_llop_emits_the_named_void_op() {
        use crate::annotator::model::SomeInteger;
        use crate::flowspace::model::{ConstValue, Constant, Hlvalue, Variable};
        use crate::translator::rtyper::rint::IntegerRepr;

        let mut hop = dummy_hop();
        hop.spaceop
            .args
            .push(Hlvalue::Constant(Constant::new(ConstValue::HostObject(
                HostObject::new_builtin_callable(
                    "rpython.rtyper.lltypesystem.lloperation.llop.gc_writebarrier_before_move",
                ),
            ))));

        hop.args_v
            .borrow_mut()
            .push(Hlvalue::Constant(Constant::new(ConstValue::LowLevelType(
                Box::new(LowLevelType::Void),
            ))));
        hop.args_s
            .borrow_mut()
            .push(crate::annotator::model::s_none());
        hop.args_r.borrow_mut().push(None);

        let array = Variable::named("v_array");
        array.set_concretetype(Some(LowLevelType::Signed));
        hop.args_v.borrow_mut().push(Hlvalue::Variable(array));
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Integer(SomeInteger::new(false, false)));
        let array_repr: Arc<dyn Repr> =
            Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int")));
        hop.args_r.borrow_mut().push(Some(array_repr));

        rtype_llop(&hop, &HashMap::new()).expect("rtype_llop");

        let llops = hop.llops.borrow();
        let last = llops.ops.last().expect("the named llop is emitted");
        assert_eq!(last.opname, "gc_writebarrier_before_move");
        assert_eq!(last.args.len(), 1, "one operand after RESULTTYPE");
        match &last.args[0] {
            Hlvalue::Variable(v) => assert_eq!(v.concretetype(), Some(LowLevelType::Signed)),
            other => panic!("the array argument must stay a Variable, got {other:?}"),
        }
        match &last.result {
            Hlvalue::Variable(v) => assert_eq!(v.concretetype(), Some(LowLevelType::Void)),
            other => panic!("the llop result must be Void, got {other:?}"),
        }
        assert!(
            llops._called_exception_is_here_or_cannot_occur,
            "the typer must declare whether the llop can raise",
        );
    }

    /// `_LLOpEntry.specialize_call` genops the catalogued opname. Arg 0
    /// is RESULTTYPE (skipped); the remaining args are the llop operands.
    #[test]
    fn rtype_llop_emits_the_named_bool_op() {
        use crate::annotator::model::SomeInteger;
        use crate::flowspace::model::{ConstValue, Constant, Hlvalue, Variable};
        use crate::translator::rtyper::rint::IntegerRepr;

        let mut hop = dummy_hop();
        hop.spaceop
            .args
            .push(Hlvalue::Constant(Constant::new(ConstValue::HostObject(
                HostObject::new_builtin_callable(
                    "rpython.rtyper.lltypesystem.lloperation.llop.gc_writebarrier_before_copy",
                ),
            ))));

        hop.args_v
            .borrow_mut()
            .push(Hlvalue::Constant(Constant::new(ConstValue::LowLevelType(
                Box::new(LowLevelType::Bool),
            ))));
        hop.args_s
            .borrow_mut()
            .push(crate::annotator::model::s_none());
        hop.args_r.borrow_mut().push(None);

        for i in 0..5 {
            let operand = Variable::named(&format!("v{i}"));
            operand.set_concretetype(Some(LowLevelType::Signed));
            hop.args_v.borrow_mut().push(Hlvalue::Variable(operand));
            hop.args_s
                .borrow_mut()
                .push(SomeValue::Integer(SomeInteger::new(false, false)));
            let operand_repr: Arc<dyn Repr> =
                Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int")));
            hop.args_r.borrow_mut().push(Some(operand_repr));
        }
        *hop.r_result.borrow_mut() =
            Some(crate::translator::rtyper::rbool::bool_repr() as Arc<dyn Repr>);

        rtype_llop(&hop, &HashMap::new()).expect("rtype_llop");

        let llops = hop.llops.borrow();
        let last = llops.ops.last().expect("the named llop is emitted");
        assert_eq!(last.opname, "gc_writebarrier_before_copy");
        assert_eq!(last.args.len(), 5, "five operands after RESULTTYPE");
        for arg in &last.args {
            match arg {
                Hlvalue::Variable(v) => assert_eq!(v.concretetype(), Some(LowLevelType::Signed)),
                other => panic!("each operand must stay a Variable, got {other:?}"),
            }
        }
        match &last.result {
            Hlvalue::Variable(v) => assert_eq!(v.concretetype(), Some(LowLevelType::Bool)),
            other => panic!("the llop result must be Bool, got {other:?}"),
        }
        assert!(
            llops._called_exception_is_here_or_cannot_occur,
            "the typer must declare whether the llop can raise",
        );
    }

    /// `ConditionalCallEntry.specialize_call` for
    /// `_jit_conditional_call_value` emits `jit_conditional_call_value`
    /// with args `(value, funcptr, arg)`. Flavour `_i` comes from
    /// `hop.r_result.lowleveltype` (`signed_repr()`).
    #[test]
    fn rtype_jit_conditional_call_value_emits_value_funcptr_arg() {
        use crate::annotator::model::SomeInteger;
        use crate::flowspace::model::{ConstValue, Constant, Hlvalue, Variable};
        use crate::translator::rtyper::lltypesystem::lltype::{FuncType, SomePtr, functionptr};
        use crate::translator::rtyper::rint::signed_repr;
        use crate::translator::rtyper::rmodel::PtrRepr;

        let hop = dummy_hop();
        let r_int: Arc<dyn Repr> = signed_repr();
        *hop.r_result.borrow_mut() = Some(r_int.clone());
        *hop.s_result.borrow_mut() = Some(SomeValue::Integer(SomeInteger::new(false, false)));

        let v_value = Variable::named("v_value");
        v_value.set_concretetype(Some(LowLevelType::Signed));
        hop.args_v.borrow_mut().push(Hlvalue::Variable(v_value));
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Integer(SomeInteger::new(false, false)));
        hop.args_r.borrow_mut().push(Some(r_int.clone()));

        let fptr = functionptr(
            FuncType {
                args: vec![LowLevelType::Signed],
                result: LowLevelType::Signed,
                _id: Default::default(),
            },
            "dummy_cond_call_fn",
            None,
            None::<String>,
        );
        let ptr_ty = fptr._TYPE.clone();
        let fptr_ll = LowLevelType::Ptr(Box::new(ptr_ty.clone()));
        let c_func = Constant::with_concretetype(ConstValue::LLPtr(Box::new(fptr)), fptr_ll);
        hop.args_v.borrow_mut().push(Hlvalue::Constant(c_func));
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Ptr(SomePtr::new(ptr_ty.clone())));
        hop.args_r
            .borrow_mut()
            .push(Some(Arc::new(PtrRepr::new(ptr_ty))));

        let v_arg = Variable::named("v_arg");
        v_arg.set_concretetype(Some(LowLevelType::Signed));
        hop.args_v.borrow_mut().push(Hlvalue::Variable(v_arg));
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Integer(SomeInteger::new(false, false)));
        hop.args_r.borrow_mut().push(Some(r_int));

        let result = rtype_jit_conditional_call_value(&hop, &HashMap::new())
            .unwrap()
            .expect("value helper returns a result Variable");

        let llops = hop.llops.borrow();
        let last = llops.ops.last().expect("the value llop is emitted");
        assert_eq!(result, last.result);
        assert_eq!(last.opname, "jit_conditional_call_value");
        assert_eq!(last.args.len(), 3, "args are (value, funcptr, arg)");
        match &last.args[0] {
            Hlvalue::Variable(v) => assert_eq!(v.concretetype(), Some(LowLevelType::Signed)),
            other => panic!("value must stay a Variable, got {other:?}"),
        }
        match &last.args[1] {
            Hlvalue::Constant(c) => {
                assert!(matches!(c.value, ConstValue::LLPtr(_)));
                assert!(matches!(c.concretetype, Some(LowLevelType::Ptr(_))));
            }
            other => panic!("funcptr must be a Constant, got {other:?}"),
        }
        match &last.args[2] {
            Hlvalue::Variable(v) => assert_eq!(v.concretetype(), Some(LowLevelType::Signed)),
            other => panic!("arg must stay a Variable, got {other:?}"),
        }
        match &last.result {
            Hlvalue::Variable(v) => assert_eq!(v.concretetype(), Some(LowLevelType::Signed)),
            other => panic!("value result must be Signed, got {other:?}"),
        }
        assert!(
            llops._called_exception_is_here_or_cannot_occur,
            "ConditionalCallEntry.specialize_call calls exception_is_here",
        );
    }

    /// Void twin of `rtype_jit_conditional_call_value_emits_value_funcptr_arg`.
    #[test]
    fn rtype_jit_conditional_call_emits_cond_funcptr_arg() {
        use crate::annotator::model::{SomeBool, SomeInteger, s_none};
        use crate::flowspace::model::{ConstValue, Constant, Hlvalue, Variable};
        use crate::translator::rtyper::lltypesystem::lltype::{FuncType, SomePtr, functionptr};
        use crate::translator::rtyper::rbool::bool_repr;
        use crate::translator::rtyper::rint::signed_repr;
        use crate::translator::rtyper::rmodel::PtrRepr;

        let hop = dummy_hop();
        *hop.s_result.borrow_mut() = Some(s_none());

        let r_bool: Arc<dyn Repr> = bool_repr();
        let v_cond = Variable::named("v_cond");
        v_cond.set_concretetype(Some(LowLevelType::Bool));
        hop.args_v.borrow_mut().push(Hlvalue::Variable(v_cond));
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Bool(SomeBool::default()));
        hop.args_r.borrow_mut().push(Some(r_bool));

        let fptr = functionptr(
            FuncType {
                args: vec![LowLevelType::Signed],
                result: LowLevelType::Void,
                _id: Default::default(),
            },
            "dummy_cond_call_void_fn",
            None,
            None::<String>,
        );
        let ptr_ty = fptr._TYPE.clone();
        let fptr_ll = LowLevelType::Ptr(Box::new(ptr_ty.clone()));
        let c_func = Constant::with_concretetype(ConstValue::LLPtr(Box::new(fptr)), fptr_ll);
        hop.args_v.borrow_mut().push(Hlvalue::Constant(c_func));
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Ptr(SomePtr::new(ptr_ty.clone())));
        hop.args_r
            .borrow_mut()
            .push(Some(Arc::new(PtrRepr::new(ptr_ty))));

        let r_int: Arc<dyn Repr> = signed_repr();
        let v_arg = Variable::named("v_arg");
        v_arg.set_concretetype(Some(LowLevelType::Signed));
        hop.args_v.borrow_mut().push(Hlvalue::Variable(v_arg));
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Integer(SomeInteger::new(false, false)));
        hop.args_r.borrow_mut().push(Some(r_int));

        let result = rtype_jit_conditional_call(&hop, &HashMap::new())
            .unwrap()
            .expect("void helper returns a Void Variable");

        let llops = hop.llops.borrow();
        let last = llops.ops.last().expect("the void llop is emitted");
        assert_eq!(result, last.result);
        assert_eq!(last.opname, "jit_conditional_call");
        assert_eq!(last.args.len(), 3, "args are (cond, funcptr, arg)");
        match &last.args[0] {
            Hlvalue::Variable(v) => assert_eq!(v.concretetype(), Some(LowLevelType::Bool)),
            other => panic!("condition must stay a Variable, got {other:?}"),
        }
        match &last.args[1] {
            Hlvalue::Constant(c) => {
                assert!(matches!(c.value, ConstValue::LLPtr(_)));
                assert!(matches!(c.concretetype, Some(LowLevelType::Ptr(_))));
            }
            other => panic!("funcptr must be a Constant, got {other:?}"),
        }
        match &last.result {
            Hlvalue::Variable(v) => assert_eq!(v.concretetype(), Some(LowLevelType::Void)),
            other => panic!("void result must be a Void Variable, got {other:?}"),
        }
        assert!(
            llops._called_exception_is_here_or_cannot_occur,
            "ConditionalCallEntry.specialize_call calls exception_is_here",
        );
    }

    #[test]
    fn rtype_builtin_int_non_string_branch_delegates_to_args_r_rtype_int() {
        use crate::annotator::model::SomeInteger;
        use crate::flowspace::model::Hlvalue;
        use crate::translator::rtyper::rint::IntegerRepr;

        let hop = dummy_hop();
        // Seed the variable with a concretetype so hop.genop's
        // assertion doesn't panic inside IntegerRepr::rtype_int.
        let var = typed_var(LowLevelType::Signed);
        hop.args_v.borrow_mut().push(Hlvalue::Variable(var));
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Integer(SomeInteger::new(false, false)));
        let int_repr: Arc<dyn Repr> = Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int")));
        hop.args_r.borrow_mut().push(Some(int_repr));

        // IntegerRepr::rtype_int is implemented — non-string branch
        // delegates and returns a variable.
        let result = rtype_builtin_int(&hop, &HashMap::new()).unwrap();
        assert!(result.is_some());
    }

    #[test]
    fn rtype_builtin_float_rejects_nb_args_2() {
        use crate::annotator::model::SomeInteger;
        use crate::flowspace::model::{Hlvalue, Variable};
        let hop = dummy_hop();
        for _ in 0..2 {
            hop.args_v
                .borrow_mut()
                .push(Hlvalue::Variable(Variable::new()));
            hop.args_s
                .borrow_mut()
                .push(SomeValue::Integer(SomeInteger::new(false, false)));
            hop.args_r.borrow_mut().push(None);
        }
        let err = rtype_builtin_float(&hop, &HashMap::new()).unwrap_err();
        assert!(err.to_string().contains("expected nb_args == 1"));
    }

    #[test]
    fn rtype_builtin_unichr_rejects_nb_args_mismatch() {
        let hop = dummy_hop();
        let err = rtype_builtin_unichr(&hop, &HashMap::new()).unwrap_err();
        assert!(err.to_string().contains("rtype_builtin_unichr"));
    }

    #[test]
    fn rtype_builtin_get_raw_address_of_string_converts_somestring_variable_via_string_repr() {
        use crate::translator::rtyper::rstr::string_repr;

        let r_str = string_repr();
        let v = typed_var(r_str.lowleveltype().clone());
        let (_ann, hop) = get_raw_address_of_string_hop(Hlvalue::Variable(v));
        let result = rtype_builtin_get_raw_address_of_string(&hop, &HashMap::new())
            .expect("rtype")
            .expect("direct_call result");
        assert_get_raw_address_direct_call(&hop, &result);
    }

    #[test]
    fn rtype_builtin_get_raw_address_of_string_converts_constant_string_via_string_repr() {
        use crate::translator::rtyper::rstr::string_repr;

        let (_ann, hop) = get_raw_address_of_string_hop(Hlvalue::Constant(
            Constant::with_concretetype(ConstValue::ByteStr(b"fmt".to_vec()), LowLevelType::Void),
        ));
        let result = rtype_builtin_get_raw_address_of_string(&hop, &HashMap::new())
            .expect("rtype")
            .expect("direct_call result");
        assert_get_raw_address_direct_call(&hop, &result);
        let ops = hop.llops.borrow();
        match &ops.ops[0].args[1] {
            Hlvalue::Constant(c) => {
                assert!(matches!(c.value, ConstValue::LLPtr(_)));
                assert_eq!(c.concretetype.as_ref(), Some(string_repr().lowleveltype()));
            }
            other => panic!("constant string must convert to an LLPtr, got {other:?}"),
        }
    }

    #[test]
    fn rtype_builtin_charp2str_direct_calls_ll_charp2str() {
        let (_ann, hop) = charp2str_hop();
        let result = rtype_builtin_charp2str(&hop, &HashMap::new())
            .expect("rtype")
            .expect("direct_call result");
        assert_charp_str_direct_call(&hop, &result, "ll_charp2str");
    }

    #[test]
    fn rtype_builtin_charpsize2str_direct_calls_ll_charpsize2str() {
        let (_ann, hop) = charpsize2str_hop();
        let result = rtype_builtin_charpsize2str(&hop, &HashMap::new())
            .expect("rtype")
            .expect("direct_call result");
        assert_charp_str_direct_call(&hop, &result, "ll_charpsize2str");
    }

    #[test]
    fn rtype_builtin_unicode_bytearray_list_delegate_to_default_stubs() {
        use crate::annotator::model::SomeInteger;
        use crate::flowspace::model::{Hlvalue, Variable};
        use crate::translator::rtyper::rint::IntegerRepr;

        type Rtype = fn(&HighLevelOp, &HashMap<String, usize>) -> RTypeResult;
        for (name, rtype, needle) in [
            ("unicode", rtype_builtin_unicode as Rtype, "unicode"),
            ("bytearray", rtype_builtin_bytearray as Rtype, "bytearray"),
            ("list", rtype_builtin_list as Rtype, "bltn_list"),
        ] {
            let hop = dummy_hop();
            hop.args_v
                .borrow_mut()
                .push(Hlvalue::Variable(Variable::new()));
            hop.args_s
                .borrow_mut()
                .push(SomeValue::Integer(SomeInteger::new(false, false)));
            let int_repr: Arc<dyn Repr> =
                Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int")));
            hop.args_r.borrow_mut().push(Some(int_repr));

            let err = rtype(&hop, &HashMap::new()).unwrap_err();
            assert!(err.is_missing_rtype_operation(), "{name}");
            assert!(
                err.to_string().contains(needle),
                "{name}: expected {needle} in {}",
                err
            );
        }
    }

    #[test]
    #[allow(non_snake_case)]
    fn rtype_EnvironmentError_init_stores_errno_zero_for_a_bare_self() {
        use crate::annotator::classdesc::{Attribute, ClassDef};
        use crate::annotator::model::{SomeInstance, SomeInteger};
        use crate::flowspace::model::Hlvalue;
        use crate::translator::rtyper::rclass::{Flavor, getinstancerepr};
        use crate::translator::rtyper::rmodel::Repr;

        let hop = dummy_hop();
        hop.rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata");
        let classdef = ClassDef::new_standalone("EnvironmentError", None);
        let mut errno = Attribute::new("errno");
        errno.s_value = SomeValue::Integer(SomeInteger::new(false, false));
        errno.readonly = false;
        classdef
            .borrow_mut()
            .attrs
            .insert("errno".to_string(), errno);
        let r_self = getinstancerepr(&hop.rtyper, Some(&classdef), Flavor::Gc).expect("repr");
        Repr::setup(r_self.as_ref()).expect("setup");
        let v_self = typed_var(r_self.lowleveltype().clone());
        let r_dyn: std::sync::Arc<dyn Repr> = r_self;
        hop.args_v.borrow_mut().push(Hlvalue::Variable(v_self));
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Instance(SomeInstance::new(
                Some(classdef),
                false,
                std::collections::BTreeMap::new(),
            )));
        hop.args_r.borrow_mut().push(Some(r_dyn));

        rtype_EnvironmentError__init__(&hop, &HashMap::new()).expect("rtype");
        let ops = hop.llops.borrow();
        let store = ops
            .ops
            .iter()
            .find(|op| op.opname == "setfield")
            .expect("errno setfield");
        assert_eq!(store.args.len(), 3);
        let Hlvalue::Constant(name) = &store.args[1] else {
            panic!("field name must be a constant");
        };
        assert_eq!(name.value, ConstValue::ByteStr(b"inst_errno".to_vec()));
        let Hlvalue::Constant(errno) = &store.args[2] else {
            panic!("errno must be a constant");
        };
        assert_eq!(errno.value, ConstValue::Int(0));
    }

    #[test]
    #[allow(non_snake_case)]
    fn rtype_WindowsError_init_stores_winerror_and_rejects_one_argument() {
        use crate::annotator::classdesc::{Attribute, ClassDef};
        use crate::annotator::model::{SomeInstance, SomeInteger};
        use crate::flowspace::model::{Constant, Hlvalue, Variable};
        use crate::translator::rtyper::rclass::{Flavor, getinstancerepr};
        use crate::translator::rtyper::rmodel::Repr;

        let bare = dummy_hop();
        bare.args_v.borrow_mut().extend([
            Hlvalue::Variable(Variable::new()),
            Hlvalue::Constant(Constant::with_concretetype(
                ConstValue::Int(1),
                LowLevelType::Signed,
            )),
        ]);
        let err = rtype_WindowsError__init__(&bare, &HashMap::new()).unwrap_err();
        assert!(
            err.to_string()
                .contains("WindowsError() should not be called with a single argument")
        );

        let hop = dummy_hop();
        hop.rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata");
        let classdef = ClassDef::new_standalone("WindowsError", None);
        let mut winerror = Attribute::new("winerror");
        winerror.s_value = SomeValue::Integer(SomeInteger::new(false, false));
        winerror.readonly = false;
        classdef
            .borrow_mut()
            .attrs
            .insert("winerror".to_string(), winerror);
        let r_self = getinstancerepr(&hop.rtyper, Some(&classdef), Flavor::Gc).expect("repr");
        Repr::setup(r_self.as_ref()).expect("setup");
        let v_self = typed_var(r_self.lowleveltype().clone());
        let r_dyn: std::sync::Arc<dyn Repr> = r_self;
        hop.args_v.borrow_mut().extend([
            Hlvalue::Variable(v_self),
            Hlvalue::Constant(Constant::with_concretetype(
                ConstValue::Int(7),
                LowLevelType::Signed,
            )),
            Hlvalue::Constant(Constant::with_concretetype(
                ConstValue::ByteStr(b"disk".to_vec()),
                LowLevelType::Void,
            )),
        ]);
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Instance(SomeInstance::new(
                Some(classdef),
                false,
                std::collections::BTreeMap::new(),
            )));
        hop.args_r.borrow_mut().push(Some(r_dyn));

        rtype_WindowsError__init__(&hop, &HashMap::new()).expect("rtype");
        let ops = hop.llops.borrow();
        let store = ops
            .ops
            .iter()
            .find(|op| op.opname == "setfield")
            .expect("winerror setfield");
        let Hlvalue::Constant(name) = &store.args[1] else {
            panic!("field name must be a constant");
        };
        assert_eq!(name.value, ConstValue::ByteStr(b"inst_winerror".to_vec()));
        let Hlvalue::Constant(code) = &store.args[2] else {
            panic!("winerror must be a constant");
        };
        assert_eq!(code.value, ConstValue::Int(7));
    }

    #[test]
    fn dispatch_routes_somebuiltin_to_function_repr_and_somebuiltinmethod_to_method_repr() {
        use crate::annotator::model::SomeInteger;
        let rtyper = dummy_rtyper();

        // SomeBuiltin — constant branch.
        let mut sb = SomeBuiltin::new("abs", None, None);
        sb.base.const_box = Some(Constant::new(ConstValue::HostObject(host_bltin("abs"))));
        let r = dispatch_rtyper_makerepr(&SomeValue::Builtin(sb), &rtyper).unwrap();
        assert_eq!(r.class_name(), "BuiltinFunctionRepr");

        // SomeBuiltinMethod — now ported.
        let s_self = SomeValue::Integer(SomeInteger::new(false, false));
        let sbm = SomeBuiltinMethod::new("foo", s_self, "foo");
        let r = dispatch_rtyper_makerepr(&SomeValue::BuiltinMethod(sbm), &rtyper).unwrap();
        assert_eq!(r.class_name(), "BuiltinMethodRepr");
    }

    fn objectptr_type() -> crate::translator::rtyper::lltypesystem::lltype::Ptr {
        match crate::translator::rtyper::rclass::OBJECTPTR.clone() {
            LowLevelType::Ptr(p) => *p,
            other => panic!("OBJECTPTR must be Ptr, got {other:?}"),
        }
    }

    #[test]
    fn rtype_instantiate_variable_class_indirect_calls_instantiate() {
        use crate::annotator::classdesc::ClassDef;
        use crate::annotator::description::DescEntry;
        use crate::annotator::model::SomePBC;
        use crate::flowspace::model::{ConstValue, GraphKey, Hlvalue};
        use crate::translator::rtyper::rclass::{CLASSTYPE, Flavor, OBJECTPTR, getinstancerepr};
        use crate::translator::rtyper::rmodel::Repr;
        use crate::translator::rtyper::rpbc::ClassesPBCRepr;

        let hop = dummy_hop();
        hop.rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata");
        let ann = crate::annotator::annrpython::RPythonAnnotator::new(None, None, None, false);
        let left = ClassDef::new_standalone("pkg.Left", None);
        let right = ClassDef::new_standalone("pkg.Right", None);
        crate::translator::rtyper::normalizecalls::create_instantiate_function(&ann, &left)
            .expect("left graph");
        crate::translator::rtyper::normalizecalls::create_instantiate_function(&ann, &right)
            .expect("right graph");
        let s_pbc = SomePBC::new(
            vec![
                DescEntry::Class(left.borrow().classdesc.clone()),
                DescEntry::Class(right.borrow().classdesc.clone()),
            ],
            false,
        );
        assert_eq!(s_pbc.descriptions.len(), 2);
        let r_class = ClassesPBCRepr::new(&hop.rtyper, s_pbc).expect("ClassesPBCRepr");
        let mut expected_graphs = Vec::new();
        for entry in r_class.s_pbc.descriptions.values() {
            let DescEntry::Class(desc) = entry else {
                panic!("class desc");
            };
            let classdef = crate::annotator::classdesc::ClassDesc::getuniqueclassdef(desc).unwrap();
            let graph = classdef.borrow().my_instantiate_graph.clone().unwrap();
            expected_graphs.push(GraphKey::of(&graph).as_usize());
        }
        let v_cls = typed_var(CLASSTYPE.clone());
        hop.args_v.borrow_mut().push(Hlvalue::Variable(v_cls));
        hop.args_s
            .borrow_mut()
            .push(crate::annotator::model::SomeValue::PBC(
                r_class.s_pbc.clone(),
            ));
        hop.args_r.borrow_mut().push(Some(
            std::sync::Arc::new(r_class) as std::sync::Arc<dyn Repr>
        ));
        let r_result = getinstancerepr(&hop.rtyper, None, Flavor::Gc).expect("object instance");
        Repr::setup(r_result.as_ref()).expect("setup object");
        *hop.r_result.borrow_mut() = Some(r_result as std::sync::Arc<dyn Repr>);

        let out = rtype_instantiate(&hop, &HashMap::new())
            .expect("rtype_instantiate")
            .expect("cast_pointer result");
        let ops = hop.llops.borrow();
        assert_eq!(ops.ops.len(), 3);
        assert_eq!(ops.ops[0].opname, "getfield");
        let Hlvalue::Constant(field) = &ops.ops[0].args[1] else {
            panic!("getfield name");
        };
        assert_eq!(field.value, ConstValue::byte_str("instantiate"));
        assert_eq!(ops.ops[1].opname, "indirect_call");
        let Hlvalue::Constant(graphs) = &ops.ops[1].args[1] else {
            panic!("c_graphs");
        };
        assert_eq!(graphs.value, ConstValue::graph_keys(expected_graphs));
        let Hlvalue::Variable(called) = &ops.ops[1].result else {
            panic!("indirect_call result");
        };
        assert_eq!(called.concretetype(), Some(OBJECTPTR.clone()));
        assert_eq!(ops.ops[2].opname, "cast_pointer");
        assert_eq!(ops.ops[2].result, out);
    }

    /// `rtype_malloc`: STRUCT and its flags travel on the `malloc`, which is
    /// the llop that raises; each field of the value is then stored.
    #[test]
    fn rtype_malloc_of_a_value_is_malloc_then_field_stores() {
        use crate::annotator::classdesc::ClassDef;
        use crate::annotator::model::{SomeInstance, SomeInteger};
        use crate::flowspace::model::{ConstValue, Hlvalue, Variable};
        use crate::translator::rtyper::rclass::{Flavor, getinstancerepr};
        use crate::translator::rtyper::rmodel::Repr;
        use crate::translator::rtyper::rtyper::LlopRaisingExceptions;
        use std::cell::RefCell;

        let object = crate::runtime_names::modules::OBJECT_LLTYPE;
        for (module, name, flavor, nonmovable) in [
            (object, "malloc", "gc", false),
            (object, "malloc_typed", "gc", false),
            (object, "malloc_typed_managed", "gc", false),
            (object, "malloc_typed_stable", "gc", true),
            (object, "malloc_typed_young_nonmoving", "gc", true),
            (object, "malloc_raw", "raw", false),
            ("Box", "new", "raw", false),
        ] {
            let mut hop = dummy_hop();
            hop.exceptionlinks
                .push(Rc::new(RefCell::new(crate::flowspace::model::Link::new(
                    vec![],
                    None,
                    None,
                ))));
            hop.rtyper
                .initialize_exceptiondata()
                .expect("initialize_exceptiondata");
            let classdef = ClassDef::new_standalone("mapdict.Node", None);
            {
                let mut cd = classdef.borrow_mut();
                cd.minid = Some(3);
                cd.maxid = Some(4);
                let mut attr = crate::annotator::classdesc::Attribute::new("order");
                attr.s_value = SomeValue::Integer(SomeInteger::new(false, false));
                attr.readonly = false;
                cd.attrs.insert("order".into(), attr);
            }
            let r_node =
                getinstancerepr(&hop.rtyper, Some(&classdef), Flavor::Gc).expect("instance repr");
            Repr::setup(r_node.as_ref()).expect("setup");
            let v_value = Variable::new();
            v_value.set_concretetype(Some(r_node.lowleveltype().clone()));
            hop.args_v
                .borrow_mut()
                .push(Hlvalue::Variable(v_value.clone()));
            hop.args_s
                .borrow_mut()
                .push(SomeValue::Instance(SomeInstance::new(
                    Some(classdef.clone()),
                    false,
                    Default::default(),
                )));
            hop.args_r
                .borrow_mut()
                .push(Some(r_node.clone() as Arc<dyn Repr>));
            *hop.r_result.borrow_mut() = Some(r_node.clone() as Arc<dyn Repr>);

            let callable = crate::flowspace::model::HOST_ENV
                .import_module(module)
                .and_then(|module| module.module_get(name))
                .unwrap_or_else(|| panic!("{name} is a host builtin"));
            let typer = BuiltinFunctionRepr::new(callable)
                .findbltintyper()
                .unwrap_or_else(|err| panic!("{name}: {err:?}"));
            let out = typer(&hop, &HashMap::new())
                .unwrap_or_else(|err| panic!("{name}: {err:?}"))
                .expect("the allocation has a result");

            let llops = hop.llops.borrow();
            let names: Vec<&str> = llops.ops.iter().map(|op| op.opname.as_str()).collect();
            assert_eq!(names[0], "malloc", "{name}");
            assert_eq!(names[names.len() - 2..], ["getfield", "setfield"], "{name}");
            assert_eq!(
                llops.llop_raising_exceptions,
                Some(LlopRaisingExceptions::Index(0)),
                "{name}"
            );
            assert_eq!(llops.ops[0].result, out, "{name}");
            let Hlvalue::Constant(flags) = &llops.ops[0].args[1] else {
                panic!("{name}: flags");
            };
            let flags = flags.value.dict_items().expect("flags dict");
            assert_eq!(
                flags.get(&ConstValue::byte_str("flavor")),
                Some(&ConstValue::byte_str(flavor)),
                "{name}"
            );
            assert_eq!(
                flags.contains_key(&ConstValue::byte_str("nonmovable")),
                nonmovable,
                "{name}"
            );
            let [.., load, store] = llops.ops.as_slice() else {
                panic!("{name}: field copy");
            };
            assert_eq!(load.args[0], Hlvalue::Variable(v_value), "{name}");
            assert_eq!(store.args[0], out, "{name}");
            assert_eq!(store.args[1], load.args[1], "{name}");
            assert_eq!(store.args[2], load.result, "{name}");
        }
    }

    #[test]
    fn rtype_instantiate_of_raw_ptr_result_emits_malloc_raw() {
        use crate::annotator::classdesc::ClassDef;
        use crate::annotator::description::DescEntry;
        use crate::annotator::model::SomePBC;
        use crate::flowspace::model::{ConstValue, Hlvalue};
        use crate::translator::rtyper::lltypesystem::lltype::{GcKind, Ptr, PtrTarget, Struct};
        use crate::translator::rtyper::rmodel::{PtrRepr, Repr};

        let hop = dummy_hop();
        hop.rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata");
        let classdef = ClassDef::new_standalone("rawinst::PosError", None);
        let s_pbc = SomePBC::new(
            vec![DescEntry::Class(classdef.borrow().classdesc.clone())],
            false,
        );
        hop.args_s
            .borrow_mut()
            .push(crate::annotator::model::SomeValue::PBC(s_pbc));
        let st = Struct::registry_fields(
            "rawinst::PosError",
            vec![("pos".into(), LowLevelType::Signed)],
            GcKind::Raw,
        );
        let ptr = Ptr {
            TO: PtrTarget::Struct(st),
        };
        let r_result: Arc<dyn Repr> = Arc::new(PtrRepr::new(ptr));
        *hop.r_result.borrow_mut() = Some(r_result);

        let out = rtype_instantiate(&hop, &HashMap::new())
            .expect("rtype_instantiate")
            .expect("malloc result");
        let ops = hop.llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "malloc");
        assert_eq!(ops.ops[0].result, out);
        let Hlvalue::Constant(flags) = &ops.ops[0].args[1] else {
            panic!("malloc flags");
        };
        let ConstValue::Dict(map) = &flags.value else {
            panic!("malloc flags dict, got {:?}", flags.value);
        };
        assert_eq!(
            map.get(&ConstValue::byte_str("flavor")),
            Some(&ConstValue::byte_str("raw"))
        );
    }

    #[test]
    fn rtype_malloc_varsize_clear_emits_malloc_varsize_zero() {
        use crate::annotator::model::SomeInteger;
        use crate::flowspace::model::{Hlvalue, Variable};
        use crate::translator::rtyper::lltypesystem::lltype::{Array, GcKind, Ptr, PtrTarget};
        use crate::translator::rtyper::rmodel::{PtrRepr, Repr};

        let hop = dummy_hop();
        hop.rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata");
        let signed = hop
            .rtyper
            .getprimitiverepr(&LowLevelType::Signed)
            .expect("Signed");
        let n = Variable::named("n");
        n.set_concretetype(Some(LowLevelType::Signed));
        hop.args_v.borrow_mut().push(Hlvalue::Variable(n));
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Integer(SomeInteger::new(false, false)));
        hop.args_r.borrow_mut().push(Some(signed));

        let ptr = Ptr {
            TO: PtrTarget::Array(Array::gc(LowLevelType::Signed)),
        };
        let r_result: Arc<dyn Repr> = Arc::new(PtrRepr::new(ptr));
        *hop.r_result.borrow_mut() = Some(r_result);

        let out = rtype_malloc_varsize_clear(&hop, &HashMap::new())
            .expect("rtype_malloc_varsize_clear")
            .expect("malloc_varsize result");
        let ops = hop.llops.borrow();
        assert!(ops._called_exception_is_here_or_cannot_occur);
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "malloc_varsize");
        assert_eq!(ops.ops[0].result, out);
        assert_eq!(ops.ops[0].args.len(), 3);

        let Hlvalue::Constant(array_const) = &ops.ops[0].args[0] else {
            panic!("malloc_varsize arg0 is the ARRAY const");
        };
        assert_eq!(array_const.concretetype, Some(LowLevelType::Void));
        let ConstValue::LowLevelType(array_ll) = &array_const.value else {
            panic!(
                "malloc_varsize arg0 value is LowLevelType, got {:?}",
                array_const.value
            );
        };
        match array_ll.as_ref() {
            LowLevelType::Array(arr) if arr._gckind == GcKind::Gc => {}
            other => panic!("ARRAY const must be GcArray, got {other:?}"),
        }

        let Hlvalue::Constant(flags) = &ops.ops[0].args[1] else {
            panic!("malloc_varsize flags");
        };
        let ConstValue::Dict(map) = &flags.value else {
            panic!("malloc_varsize flags dict, got {:?}", flags.value);
        };
        assert_eq!(
            map.get(&ConstValue::byte_str("flavor")),
            Some(&ConstValue::byte_str("gc"))
        );
        assert_eq!(
            map.get(&ConstValue::byte_str("zero")),
            Some(&ConstValue::Bool(true))
        );

        match &ops.ops[0].args[2] {
            Hlvalue::Variable(v) => assert_eq!(v.concretetype(), Some(LowLevelType::Signed)),
            other => panic!("size must stay a Signed Variable, got {other:?}"),
        }

        let Hlvalue::Variable(result) = &out else {
            panic!("malloc_varsize result is a Variable");
        };
        match result.concretetype() {
            Some(LowLevelType::Ptr(p)) => match &p.TO {
                PtrTarget::Array(arr) if arr._gckind == GcKind::Gc => {}
                other => panic!("result TO must be GcArray, got {other:?}"),
            },
            other => panic!("result lltype must be Ptr(GcArray), got {other:?}"),
        }
    }

    #[test]
    fn rtype_cast_instance_to_base_ptr_none_is_nullptr_constant() {
        use crate::annotator::model::s_none;
        use crate::translator::rtyper::rclass::OBJECTPTR;
        use crate::translator::rtyper::rmodel::{PtrRepr, Repr};
        use crate::translator::rtyper::rnone::none_repr;

        let hop = dummy_hop();
        hop.args_v
            .borrow_mut()
            .push(Hlvalue::Constant(Constant::with_concretetype(
                ConstValue::None,
                LowLevelType::Void,
            )));
        hop.args_s.borrow_mut().push(s_none());
        hop.args_r
            .borrow_mut()
            .push(Some(none_repr() as std::sync::Arc<dyn Repr>));
        let objectptr = OBJECTPTR.clone();
        let LowLevelType::Ptr(ptr) = &objectptr else {
            panic!("OBJECTPTR must be a Ptr");
        };
        *hop.r_result.borrow_mut() =
            Some(std::sync::Arc::new(PtrRepr::new((**ptr).clone())) as std::sync::Arc<dyn Repr>);

        let out = rtype_cast_instance_to_base_ptr(&hop, &HashMap::new())
            .expect("NoneRepr arm")
            .expect("null LLPtr constant");
        let Hlvalue::Constant(c) = out else {
            panic!("NoneRepr arm returns hop.inputconst(PTR, nullptr), got {out:?}");
        };
        assert_eq!(c.concretetype, Some(objectptr.clone()));
        let ConstValue::LLPtr(got) = &c.value else {
            panic!("NoneRepr arm is an LLPtr constant, got {:?}", c.value);
        };
        assert_eq!(**got, ptr._defl());
        assert!(
            hop.llops.borrow().ops.is_empty(),
            "NoneRepr arm emits no cast_pointer"
        );
    }

    #[test]
    fn rtype_cast_instance_to_base_ptr_instance_emits_cast_pointer() {
        use crate::annotator::classdesc::ClassDesc;
        use crate::annotator::description::DescEntry;
        use crate::annotator::model::SomeInstance;
        use crate::flowspace::model::Variable;
        use crate::translator::rtyper::rclass::{Flavor, OBJECTPTR, getinstancerepr};
        use crate::translator::rtyper::rmodel::{PtrRepr, Repr};

        use crate::flowspace::model::SpaceOperation;

        let (ann, rtyper) = initialized_rtyper();
        let llops = empty_llops(&rtyper);
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "simple_call".to_string(),
                Vec::new(),
                Hlvalue::Variable(Variable::new()),
            ),
            Vec::new(),
            llops,
        );
        let host = HostObject::new_class("CastInstToBasePtrArg", vec![]);
        let entry = ann.bookkeeper.getdesc(&host).unwrap();
        let DescEntry::Class(class_rc) = &entry else {
            panic!("expected Class desc");
        };
        let classdef = ClassDesc::getuniqueclassdef(class_rc).unwrap();
        let inst_repr =
            getinstancerepr(&hop.rtyper, Some(&classdef), Flavor::Gc).expect("instance repr");
        Repr::setup(inst_repr.as_ref()).expect("setup instance");
        let v_inst = typed_var(inst_repr.lowleveltype().clone());
        hop.args_v.borrow_mut().push(Hlvalue::Variable(v_inst));
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Instance(SomeInstance::new(
                Some(classdef),
                false,
                Default::default(),
            )));
        hop.args_r
            .borrow_mut()
            .push(Some(inst_repr as std::sync::Arc<dyn Repr>));
        let objectptr = OBJECTPTR.clone();
        let LowLevelType::Ptr(ptr) = &objectptr else {
            panic!("OBJECTPTR must be a Ptr");
        };
        *hop.r_result.borrow_mut() =
            Some(std::sync::Arc::new(PtrRepr::new((**ptr).clone())) as std::sync::Arc<dyn Repr>);

        let out = rtype_cast_instance_to_base_ptr(&hop, &HashMap::new())
            .expect("instance arm")
            .expect("cast_pointer result");
        let ops = hop.llops.borrow();
        assert!(
            ops.ops.iter().any(|op| op.opname == "cast_pointer"),
            "instance argument rtypes as cast_pointer, ops={:?}",
            ops.ops.iter().map(|op| &op.opname).collect::<Vec<_>>()
        );
        assert_eq!(ops.ops.last().map(|op| op.result.clone()), Some(out));
    }

    /// `LLStrEntry.specialize_call` (`annlowlevel.py`): `llstr` of a
    /// `SomeString` is `hop.inputarg(string_repr, 0)` then `same_as`.
    /// `convertvar` is identity for the `string_repr` singleton, so the
    /// `same_as` operand is that variable.
    #[test]
    fn rtype_llstr_string_repr_emits_same_as() {
        use crate::annotator::model::s_str0;
        use crate::flowspace::model::Hlvalue;
        use crate::translator::rtyper::lltypesystem::rstr::STRPTR;
        use crate::translator::rtyper::rmodel::{PtrRepr, Repr};
        use crate::translator::rtyper::rstr::string_repr;

        let hop = dummy_hop();
        let s_str = s_str0();
        let r_from = hop.rtyper.getrepr(&s_str).expect("StringRepr");
        let r_str = string_repr();
        assert!(
            Arc::ptr_eq(&(r_str.clone() as Arc<dyn Repr>), &r_from),
            "SomeString rtypes as the string_repr singleton"
        );
        let v = typed_var(r_str.lowleveltype().clone());
        hop.args_v.borrow_mut().push(Hlvalue::Variable(v.clone()));
        hop.args_s.borrow_mut().push(s_str);
        hop.args_r.borrow_mut().push(Some(r_from));
        let strptr = STRPTR.clone();
        let LowLevelType::Ptr(ptr) = &strptr else {
            panic!("STRPTR must be a Ptr");
        };
        *hop.r_result.borrow_mut() =
            Some(std::sync::Arc::new(PtrRepr::new((**ptr).clone())) as std::sync::Arc<dyn Repr>);

        let out = rtype_llstr(&hop, &HashMap::new())
            .expect("LLStrEntry.specialize_call")
            .expect("same_as result");
        let ops = hop.llops.borrow();
        assert_eq!(ops.ops.len(), 1, "identity convertvar emits no extra op");
        assert_eq!(ops.ops[0].opname, "same_as");
        assert_eq!(
            ops.ops[0].args.as_slice(),
            &[Hlvalue::Variable(v)],
            "same_as operand is the string_repr variable"
        );
        let Hlvalue::Variable(result) = &out else {
            panic!("same_as result is a Variable, got {out:?}");
        };
        assert_eq!(result.concretetype(), Some(strptr));
        assert_eq!(ops.ops[0].result, out);
    }

    /// `LLStrEntry.specialize_call` (`annlowlevel.py`) always
    /// `inputarg(string_repr, 0)`. `pairtype(PtrRepr, StringRepr)` has no
    /// `convert_from_to` (`rptr.py` defines it for `pairtype(PtrRepr, PtrRepr)`
    /// only). `pairtype(Repr, Repr).convert_from_to` returns `NotImplemented`
    /// (`rmodel.py`), so `llstr` of a `SomePtr(STRPTR)` is rejected.
    #[test]
    fn rtype_llstr_someptr_strptr_is_rejected() {
        use crate::annotator::model::SomePtr;
        use crate::flowspace::model::Hlvalue;
        use crate::translator::rtyper::lltypesystem::rstr::STRPTR;
        use crate::translator::rtyper::rmodel::{PtrRepr, Repr};

        let hop = dummy_hop();
        let strptr = STRPTR.clone();
        let LowLevelType::Ptr(ptr) = strptr.clone() else {
            panic!("STRPTR must be a Ptr");
        };
        let s_ptr = SomeValue::Ptr(SomePtr::new((*ptr).clone()));
        let r_ptr = hop.rtyper.getrepr(&s_ptr).expect("PtrRepr(STRPTR)");
        assert_eq!(r_ptr.class_name(), "PtrRepr");
        assert_eq!(r_ptr.lowleveltype(), &strptr);
        let v = typed_var(strptr);
        hop.args_v.borrow_mut().push(Hlvalue::Variable(v));
        hop.args_s.borrow_mut().push(s_ptr);
        hop.args_r.borrow_mut().push(Some(r_ptr));
        *hop.r_result.borrow_mut() =
            Some(std::sync::Arc::new(PtrRepr::new((*ptr).clone())) as Arc<dyn Repr>);

        let err = rtype_llstr(&hop, &HashMap::new())
            .expect_err("SomePtr(STRPTR) is not converted to string_repr");
        let text = err.to_string();
        assert!(
            text.contains("don't know how to convert") && text.contains("PtrRepr"),
            "pairtype(Repr, Repr).convert_from_to is NotImplemented, got {text}"
        );
        assert!(
            hop.llops.borrow().ops.is_empty(),
            "rejected llstr emits no same_as"
        );
    }

    #[test]
    fn rtype_llstr_emits_same_as() {
        use crate::annotator::model::{SomeString, SomeValue};
        use crate::translator::rtyper::lltypesystem::rstr::STRPTR;
        use crate::translator::rtyper::rmodel::Repr;
        use crate::translator::rtyper::rstr::string_repr;

        let hop = dummy_hop();
        let v_str = typed_var(STRPTR.clone());
        hop.args_v.borrow_mut().push(Hlvalue::Variable(v_str));
        hop.args_s
            .borrow_mut()
            .push(SomeValue::String(SomeString::new(true, false)));
        hop.args_r
            .borrow_mut()
            .push(Some(string_repr() as std::sync::Arc<dyn Repr>));
        *hop.r_result.borrow_mut() = Some(string_repr() as std::sync::Arc<dyn Repr>);

        let out = rtype_llstr(&hop, &HashMap::new())
            .expect("string arm")
            .expect("same_as result");
        let ops = hop.llops.borrow();
        assert!(
            ops.ops.iter().any(|op| op.opname == "same_as"),
            "llstr rtypes as same_as, ops={:?}",
            ops.ops.iter().map(|op| &op.opname).collect::<Vec<_>>()
        );
        assert_eq!(
            ops.ops.last().map(|op| op.result.clone()),
            Some(out.clone())
        );
        let Hlvalue::Variable(v) = &out else {
            panic!("same_as result is a Variable, got {out:?}");
        };
        assert_eq!(
            v.concretetype(),
            Some(STRPTR.clone()),
            "same_as result lltype is STRPTR"
        );
    }

    #[test]
    fn rtype_cast_instance_to_base_ptr_non_ptr_is_typererror() {
        use crate::annotator::model::SomeInteger;
        use crate::translator::rtyper::rclass::OBJECTPTR;
        use crate::translator::rtyper::rint::IntegerRepr;
        use crate::translator::rtyper::rmodel::{PtrRepr, Repr};

        let hop = dummy_hop();
        hop.args_v
            .borrow_mut()
            .push(Hlvalue::Constant(Constant::with_concretetype(
                ConstValue::Int(1),
                LowLevelType::Signed,
            )));
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Integer(SomeInteger::new(false, false)));
        hop.args_r
            .borrow_mut()
            .push(Some(
                std::sync::Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int")))
                    as std::sync::Arc<dyn Repr>,
            ));
        let objectptr = OBJECTPTR.clone();
        let LowLevelType::Ptr(ptr) = &objectptr else {
            panic!("OBJECTPTR must be a Ptr");
        };
        *hop.r_result.borrow_mut() =
            Some(std::sync::Arc::new(PtrRepr::new((**ptr).clone())) as std::sync::Arc<dyn Repr>);

        let err = rtype_cast_instance_to_base_ptr(&hop, &HashMap::new())
            .expect_err("non-Ptr argument is a TyperError");
        let msg = err.to_string();
        assert!(
            msg.contains("Ptr"),
            "TyperError names the Ptr assert, got {msg}"
        );
    }

    fn strptr_ptr_repr() -> std::sync::Arc<dyn crate::translator::rtyper::rmodel::Repr> {
        use crate::translator::rtyper::lltypesystem::rstr::STRPTR;
        use crate::translator::rtyper::rmodel::{PtrRepr, Repr};
        let LowLevelType::Ptr(ptr) = &*STRPTR else {
            panic!("STRPTR must be a Ptr");
        };
        std::sync::Arc::new(PtrRepr::new((**ptr).clone())) as std::sync::Arc<dyn Repr>
    }

    #[test]
    fn rtype_hlstr_specializes_to_one_same_as() {
        use crate::translator::rtyper::llannotation::lltype_to_annotation;
        use crate::translator::rtyper::lltypesystem::rstr::STRPTR;
        use crate::translator::rtyper::rmodel::Repr;
        use crate::translator::rtyper::rstr::string_repr;

        let hop = dummy_hop();
        let v_ll = typed_var(STRPTR.clone());
        hop.args_v.borrow_mut().push(Hlvalue::Variable(v_ll));
        hop.args_s
            .borrow_mut()
            .push(lltype_to_annotation(STRPTR.clone()));
        hop.args_r.borrow_mut().push(Some(strptr_ptr_repr()));
        *hop.r_result.borrow_mut() = Some(string_repr() as std::sync::Arc<dyn Repr>);

        let out = rtype_hlstr(&hop, &HashMap::new())
            .expect("HLStrEntry.specialize_call")
            .expect("same_as result");
        let ops = hop.llops.borrow();
        let same_as: Vec<_> = ops.ops.iter().filter(|op| op.opname == "same_as").collect();
        assert_eq!(
            same_as.len(),
            1,
            "hlstr rtypes as one same_as, ops={:?}",
            ops.ops.iter().map(|op| &op.opname).collect::<Vec<_>>()
        );
        assert_eq!(ops.ops.last().map(|op| op.result.clone()), Some(out));
    }

    #[test]
    fn rtype_llstr_specializes_to_one_same_as() {
        use crate::annotator::model::SomeString;
        use crate::translator::rtyper::lltypesystem::rstr::STRPTR;
        use crate::translator::rtyper::rmodel::Repr;
        use crate::translator::rtyper::rstr::string_repr;

        let hop = dummy_hop();
        let v_s = typed_var(STRPTR.clone());
        hop.args_v.borrow_mut().push(Hlvalue::Variable(v_s));
        hop.args_s
            .borrow_mut()
            .push(SomeValue::String(SomeString::new(true, false)));
        hop.args_r
            .borrow_mut()
            .push(Some(string_repr() as std::sync::Arc<dyn Repr>));
        *hop.r_result.borrow_mut() = Some(strptr_ptr_repr());

        let out = rtype_llstr(&hop, &HashMap::new())
            .expect("LLStrEntry.specialize_call")
            .expect("same_as result");
        let ops = hop.llops.borrow();
        let same_as: Vec<_> = ops.ops.iter().filter(|op| op.opname == "same_as").collect();
        assert_eq!(
            same_as.len(),
            1,
            "llstr rtypes as one same_as, ops={:?}",
            ops.ops.iter().map(|op| &op.opname).collect::<Vec<_>>()
        );
        assert_eq!(ops.ops.last().map(|op| op.result.clone()), Some(out));
    }

    #[test]
    fn rtype_builtin_reversed_calls_r_result_newiter() {
        use crate::flowspace::model::{Hlvalue, Variable};
        use crate::translator::rtyper::rmodel::Repr;
        use crate::translator::rtyper::rrange::{AbstractRangeRepr, RangeIteratorRepr};

        use crate::flowspace::model::SpaceOperation;

        let (_ann, rtyper) = initialized_rtyper();
        let llops = empty_llops(&rtyper);
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "simple_call",
                Vec::new(),
                Hlvalue::Variable(Variable::new()),
            ),
            Vec::new(),
            llops,
        );
        let r_rng = AbstractRangeRepr::new(1).expect("step-1 range");
        let iter = std::sync::Arc::new(RangeIteratorRepr::new(&r_rng).expect("range iterator"));
        let v_rng = typed_var(r_rng.lowleveltype().clone());
        hop.args_v.borrow_mut().push(Hlvalue::Variable(v_rng));
        hop.args_s
            .borrow_mut()
            .push(crate::annotator::model::SomeValue::Impossible);
        hop.args_r
            .borrow_mut()
            .push(Some(std::sync::Arc::new(r_rng) as std::sync::Arc<dyn Repr>));
        *hop.r_result.borrow_mut() = Some(iter as std::sync::Arc<dyn Repr>);

        let out = rtype_builtin_reversed(&hop, &HashMap::new())
            .expect("reversed")
            .expect("newiter result");
        let ops = hop.llops.borrow();
        assert!(ops._called_exception_is_here_or_cannot_occur);
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        assert_eq!(ops.ops[0].result, out);
        assert_eq!(called_function(&ops.ops[0]), "ll_rangeiter");
    }

    #[test]
    fn rtype_cast_ptr_to_int_with_ptrrepr_does_not_swap() {
        use crate::annotator::model::SomePtr;
        use crate::flowspace::model::{Hlvalue, Variable};
        use crate::translator::rtyper::rmodel::PtrRepr;
        use std::rc::Rc;

        let hop = dummy_hop();
        let ptr = objectptr_type();
        let var = Variable::named("p");
        var.set_concretetype(Some(LowLevelType::Ptr(Box::new(ptr.clone()))));
        var.annotation
            .replace(Some(Rc::new(SomeValue::Ptr(SomePtr::new(ptr.clone())))));
        hop.args_v.borrow_mut().push(Hlvalue::Variable(var));
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Ptr(SomePtr::new(ptr.clone())));
        let ptr_repr: Arc<dyn Repr> = Arc::new(PtrRepr::new(ptr));
        let args_r_before = Arc::as_ptr(&ptr_repr);
        hop.args_r.borrow_mut().push(Some(ptr_repr));

        let result = rtype_cast_ptr_to_int(&hop, &HashMap::new())
            .unwrap()
            .expect("cast_ptr_to_int returns a Signed variable");
        let args_r_after = hop.args_r.borrow()[0].as_ref().map(Arc::as_ptr);
        assert_eq!(
            args_r_after,
            Some(args_r_before),
            "orthodox PtrRepr must not be replaced by the InstanceRepr swap"
        );
        let llops = hop.llops.borrow();
        let last = llops.ops.last().expect("the llop is emitted");
        assert_eq!(result, last.result);
        assert_eq!(last.opname, "cast_ptr_to_int");
        match &last.result {
            Hlvalue::Variable(v) => assert_eq!(v.concretetype(), Some(LowLevelType::Signed)),
            other => panic!("expected Signed result, got {other:?}"),
        }
        assert!(
            llops._called_exception_is_here_or_cannot_occur,
            "rbuiltin.py rtype_cast_ptr_to_int calls exception_cannot_occur"
        );
    }

    #[test]
    fn rtype_cast_ptr_to_int_swaps_instancerepr_with_ptr_concretetype() {
        use crate::flowspace::model::{Hlvalue, Variable};
        use crate::translator::rtyper::rclass::{Flavor, getinstancerepr};

        let hop = dummy_hop();
        hop.rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata");
        let inst = getinstancerepr(&hop.rtyper, None, Flavor::Gc).expect("root InstanceRepr");
        let ptr = objectptr_type();
        let var = Variable::named("inst");
        var.set_concretetype(Some(LowLevelType::Ptr(Box::new(ptr))));
        hop.args_v.borrow_mut().push(Hlvalue::Variable(var));
        hop.args_s.borrow_mut().push(SomeValue::Instance(
            crate::annotator::model::SomeInstance::new(None, false, Default::default()),
        ));
        hop.args_r.borrow_mut().push(Some(inst as Arc<dyn Repr>));
        assert_eq!(
            hop.args_r.borrow()[0].as_ref().map(|r| r.repr_class_id()),
            Some(ReprClassId::InstanceRepr)
        );

        let result = rtype_cast_ptr_to_int(&hop, &HashMap::new())
            .unwrap()
            .expect("swap still emits cast_ptr_to_int");
        assert_eq!(
            hop.args_r.borrow()[0].as_ref().map(|r| r.repr_class_id()),
            Some(ReprClassId::PtrRepr),
            "the fallback relabels InstanceRepr to PtrRepr"
        );
        let llops = hop.llops.borrow();
        let last = llops.ops.last().expect("the llop is emitted");
        assert_eq!(result, last.result);
        assert_eq!(last.opname, "cast_ptr_to_int");
    }

    #[test]
    fn rtype_cast_ptr_to_int_with_rustvecrepr_does_not_swap() {
        use crate::annotator::model::SomeRustVec;
        use crate::flowspace::model::{Hlvalue, Variable};
        use majit_ir::rvec::VecItemKind;

        let hop = dummy_hop();
        hop.rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata");
        let s_vec = SomeValue::RustVec(SomeRustVec::for_kind(VecItemKind::Int));
        let r = hop.rtyper.getrepr(&s_vec).expect("RustVecRepr");
        assert_eq!(r.repr_class_id(), ReprClassId::RustVecRepr);
        assert!(
            matches!(r.lowleveltype(), LowLevelType::Ptr(_)),
            "RustVecRepr lowleveltype is Ptr"
        );
        let var = Variable::named("l");
        var.set_concretetype(Some(r.lowleveltype().clone()));
        var.annotation
            .replace(Some(std::rc::Rc::new(s_vec.clone())));
        hop.args_v.borrow_mut().push(Hlvalue::Variable(var));
        hop.args_s.borrow_mut().push(s_vec);
        hop.args_r.borrow_mut().push(Some(r));
        let args_r_before = hop.args_r.borrow()[0].as_ref().map(Arc::as_ptr);

        let result = rtype_cast_ptr_to_int(&hop, &HashMap::new())
            .unwrap()
            .expect("cast_ptr_to_int of RustVecRepr returns a Signed variable");
        let args_r_after = hop.args_r.borrow()[0].as_ref().map(Arc::as_ptr);
        assert_eq!(
            args_r_after, args_r_before,
            "RustVecRepr is a pointer repr; rtype_cast_ptr_to_int must not swap it"
        );
        let llops = hop.llops.borrow();
        let last = llops.ops.last().expect("the llop is emitted");
        assert_eq!(result, last.result);
        assert_eq!(last.opname, "cast_ptr_to_int");
        match &last.result {
            Hlvalue::Variable(v) => assert_eq!(v.concretetype(), Some(LowLevelType::Signed)),
            other => panic!("expected Signed result, got {other:?}"),
        }
        assert!(
            llops._called_exception_is_here_or_cannot_occur,
            "rbuiltin.py rtype_cast_ptr_to_int calls exception_cannot_occur"
        );
    }

    #[test]
    fn rtype_direct_ptradd_rejects_instancerepr() {
        use crate::translator::rtyper::rclass::{Flavor, getinstancerepr};

        let hop = dummy_hop();
        hop.rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata");
        let inst = getinstancerepr(&hop.rtyper, None, Flavor::Gc).expect("root InstanceRepr");
        hop.args_r.borrow_mut().push(Some(inst as Arc<dyn Repr>));
        let err = rtype_direct_ptradd(&hop, &HashMap::new()).expect_err("PtrRepr only");
        assert!(
            err.to_string().contains("must be PtrRepr"),
            "rtype_direct_ptradd asserts PtrRepr, got {err}"
        );
    }

    #[test]
    fn rtype_direct_ptradd_rejects_non_ptr_concretetype() {
        use crate::flowspace::model::{Hlvalue, Variable};
        use crate::translator::rtyper::rclass::{Flavor, getinstancerepr};

        let hop = dummy_hop();
        hop.rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata");
        let inst = getinstancerepr(&hop.rtyper, None, Flavor::Gc).expect("root InstanceRepr");
        let var = Variable::named("word");
        var.set_concretetype(Some(LowLevelType::Signed));
        hop.args_v.borrow_mut().push(Hlvalue::Variable(var));
        hop.args_r.borrow_mut().push(Some(inst as Arc<dyn Repr>));
        let err = rtype_direct_ptradd(&hop, &HashMap::new()).expect_err("Ptr concretetype");
        assert!(
            err.to_string().contains("must be PtrRepr"),
            "a non-pointer concretetype stays rejected, got {err}"
        );
    }

    #[test]
    fn rtype_direct_ptradd_rejects_classed_instance() {
        use crate::annotator::classdesc::ClassDef;
        use crate::flowspace::model::{Hlvalue, Variable};
        use crate::translator::rtyper::rclass::{Flavor, getinstancerepr};

        let hop = dummy_hop();
        hop.rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata");
        let classdef = ClassDef::new_standalone("pkg.Boxed", None);
        let inst =
            getinstancerepr(&hop.rtyper, Some(&classdef), Flavor::Gc).expect("classed instance");
        let var = Variable::named("obj");
        var.set_concretetype(Some(LowLevelType::Ptr(Box::new(objectptr_type()))));
        hop.args_v.borrow_mut().push(Hlvalue::Variable(var));
        hop.args_s.borrow_mut().push(SomeValue::Instance(
            crate::annotator::model::SomeInstance::new(None, false, Default::default()),
        ));
        hop.args_r.borrow_mut().push(Some(inst as Arc<dyn Repr>));
        let err = rtype_direct_ptradd(&hop, &HashMap::new()).expect_err("classed instance");
        assert!(
            err.to_string().contains("must be PtrRepr"),
            "a classed instance stays rejected, got {err}"
        );
    }

    #[test]
    fn alloc_zeroed_direct_ptradd_rtypes_ptrrepr_from_annotation() {
        use crate::annotator::bookkeeper::Bookkeeper;
        use crate::annotator::builtin::call_builtin;
        use crate::annotator::model::SomeInstance;
        use crate::flowspace::model::{ConstValue, Constant, Hlvalue, Variable};
        use std::rc::Rc;

        let hop = dummy_hop();
        hop.rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata");
        let bk = Rc::new(Bookkeeper::new());
        let layout = SomeValue::Instance(SomeInstance::new(None, false, Default::default()));
        let s_p = call_builtin(
            Some(&bk),
            "std.alloc.alloc_zeroed",
            &[Some(layout)],
            &HashMap::new(),
        )
        .expect("ann_malloc returns SomePtr")
        .expect("alloc_zeroed analyser returns a cell");
        assert!(
            matches!(s_p, SomeValue::Ptr(_)),
            "alloc_zeroed annotates as SomePtr, got {s_p:?}"
        );
        let r = hop
            .rtyper
            .getrepr(&s_p)
            .expect("SomePtr.rtyper_makerepr is PtrRepr");
        assert_eq!(
            r.repr_class_id(),
            ReprClassId::PtrRepr,
            "HighLevelOp::setup derives PtrRepr from the SomePtr annotation"
        );
        let var = Variable::named("base");
        var.set_concretetype(Some(r.lowleveltype().clone()));
        hop.args_v.borrow_mut().push(Hlvalue::Variable(var));
        hop.args_v
            .borrow_mut()
            .push(Hlvalue::Constant(Constant::with_concretetype(
                ConstValue::Int(1),
                LowLevelType::Signed,
            )));
        hop.args_s.borrow_mut().push(s_p);
        hop.args_r.borrow_mut().push(Some(r.clone()));
        *hop.r_result.borrow_mut() = Some(r);

        let result = rtype_direct_ptradd(&hop, &HashMap::new())
            .expect("PtrRepr from alloc_zeroed annotation is the rtype_direct_ptradd operand")
            .expect("direct_ptradd returns a pointer");
        let llops = hop.llops.borrow();
        let last = llops.ops.last().expect("the llop is emitted");
        assert_eq!(result, last.result);
        assert_eq!(last.opname, "direct_ptradd");
    }

    #[test]
    fn rtype_direct_ptradd_rejects_classdef_less_instance_with_ptr_concretetype() {
        use crate::flowspace::model::{ConstValue, Constant, Hlvalue, Variable};
        use crate::translator::rtyper::rclass::{Flavor, getinstancerepr};
        use crate::translator::rtyper::rmodel::PtrRepr;

        let hop = dummy_hop();
        hop.rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata");
        let inst = getinstancerepr(&hop.rtyper, None, Flavor::Gc).expect("root InstanceRepr");
        let ptr = objectptr_type();
        let var = Variable::named("base");
        var.set_concretetype(Some(LowLevelType::Ptr(Box::new(ptr.clone()))));
        hop.args_v.borrow_mut().push(Hlvalue::Variable(var));
        hop.args_v
            .borrow_mut()
            .push(Hlvalue::Constant(Constant::with_concretetype(
                ConstValue::Int(1),
                LowLevelType::Signed,
            )));
        hop.args_s.borrow_mut().push(SomeValue::Instance(
            crate::annotator::model::SomeInstance::new(None, false, Default::default()),
        ));
        hop.args_r.borrow_mut().push(Some(inst as Arc<dyn Repr>));
        let result_repr: Arc<dyn Repr> = Arc::new(PtrRepr::new(ptr));
        *hop.r_result.borrow_mut() = Some(result_repr);

        let err = rtype_direct_ptradd(&hop, &HashMap::new())
            .expect_err("classdef-less InstanceRepr is not PtrRepr");
        assert!(
            err.to_string().contains("must be PtrRepr"),
            "rtype_direct_ptradd asserts PtrRepr, got {err}"
        );
    }

    #[test]
    fn rtype_direct_ptradd_rejects_classdef_less_instance_without_ptr_result() {
        use crate::flowspace::model::{ConstValue, Constant, Hlvalue, Variable};
        use crate::translator::rtyper::rclass::{Flavor, getinstancerepr};

        let hop = dummy_hop();
        hop.rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata");
        let inst = getinstancerepr(&hop.rtyper, None, Flavor::Gc).expect("root InstanceRepr");
        let ptr = objectptr_type();
        let var = Variable::named("base");
        var.set_concretetype(Some(LowLevelType::Ptr(Box::new(ptr))));
        hop.args_v.borrow_mut().push(Hlvalue::Variable(var));
        hop.args_v
            .borrow_mut()
            .push(Hlvalue::Constant(Constant::with_concretetype(
                ConstValue::Int(1),
                LowLevelType::Signed,
            )));
        hop.args_s.borrow_mut().push(SomeValue::Instance(
            crate::annotator::model::SomeInstance::new(None, false, Default::default()),
        ));
        hop.args_r
            .borrow_mut()
            .push(Some(inst.clone() as Arc<dyn Repr>));
        *hop.r_result.borrow_mut() = Some(inst as Arc<dyn Repr>);

        let err =
            rtype_direct_ptradd(&hop, &HashMap::new()).expect_err("InstanceRepr is not PtrRepr");
        assert!(
            err.to_string().contains("must be PtrRepr"),
            "a classdef-less InstanceRepr stays rejected, got {err}"
        );
    }

    #[test]
    fn rtype_direct_ptradd_with_ptrrepr_emits_direct_ptradd() {
        use crate::annotator::model::SomePtr;
        use crate::flowspace::model::{ConstValue, Constant, Hlvalue, Variable};
        use crate::translator::rtyper::rmodel::PtrRepr;

        let hop = dummy_hop();
        hop.rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata");
        let ptr = objectptr_type();
        let var = Variable::named("base");
        var.set_concretetype(Some(LowLevelType::Ptr(Box::new(ptr.clone()))));
        hop.args_v.borrow_mut().push(Hlvalue::Variable(var));
        hop.args_v
            .borrow_mut()
            .push(Hlvalue::Constant(Constant::with_concretetype(
                ConstValue::Int(1),
                LowLevelType::Signed,
            )));
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Ptr(SomePtr::new(ptr.clone())));
        hop.args_r
            .borrow_mut()
            .push(Some(Arc::new(PtrRepr::new(ptr.clone())) as Arc<dyn Repr>));
        let result_repr: Arc<dyn Repr> = Arc::new(PtrRepr::new(ptr));
        *hop.r_result.borrow_mut() = Some(result_repr);

        let result = rtype_direct_ptradd(&hop, &HashMap::new())
            .expect("PtrRepr is the rtype_direct_ptradd operand")
            .expect("direct_ptradd returns a pointer");
        let llops = hop.llops.borrow();
        let last = llops.ops.last().expect("the llop is emitted");
        assert_eq!(result, last.result);
        assert_eq!(last.opname, "direct_ptradd");
    }

    #[test]
    fn rtype_force_cast_emits_force_cast() {
        // `ForceCastEntry.specialize_call` (`ll2ctypes.py`):
        // `genop('force_cast', [v_arg], RESTYPE)`.
        use crate::annotator::model::{SomePtr, SomeType};
        use crate::flowspace::model::{ConstValue, Constant, Hlvalue, Variable};
        use crate::translator::rtyper::lltypesystem::rffi::{CArrayPtr, CCHARP};
        use crate::translator::rtyper::rmodel::PtrRepr;

        let hop = dummy_hop();
        hop.rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata");
        let entry_ty = CArrayPtr(LowLevelType::Signed);
        let LowLevelType::Ptr(ccharp) = (*CCHARP).clone() else {
            panic!("CCHARP is a pointer");
        };
        let mut s_restype = SomeValue::Type(SomeType::new());
        s_restype.set_const_box(Constant::new(ConstValue::LowLevelType(Box::new(
            entry_ty.clone(),
        ))));
        hop.args_s.borrow_mut().push(s_restype);
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Ptr(SomePtr::new((*ccharp).clone())));
        hop.args_v
            .borrow_mut()
            .push(Hlvalue::Constant(Constant::with_concretetype(
                ConstValue::LowLevelType(Box::new(entry_ty.clone())),
                LowLevelType::Void,
            )));
        let var = Variable::named("p");
        var.set_concretetype(Some((*CCHARP).clone()));
        hop.args_v.borrow_mut().push(Hlvalue::Variable(var));
        hop.args_r.borrow_mut().push(None);
        hop.args_r
            .borrow_mut()
            .push(Some(Arc::new(PtrRepr::new(*ccharp)) as Arc<dyn Repr>));

        let result = rtype_force_cast(&hop, &HashMap::new())
            .expect("ForceCastEntry rtypes")
            .expect("force_cast returns a value");
        let llops = hop.llops.borrow();
        let last = llops.ops.last().expect("the llop is emitted");
        assert_eq!(last.opname, "force_cast");
        assert_eq!(result, last.result);
        let Hlvalue::Variable(v) = &last.result else {
            panic!("force_cast result is a Variable, got {:?}", last.result);
        };
        assert_eq!(v.concretetype(), Some(entry_ty));
        assert!(llops._called_exception_is_here_or_cannot_occur);
    }

    #[test]
    fn rtype_force_cast_gcref_emits_force_cast() {
        // `rffi.py` `cast` of a raw pointer to GCREF:
        // `ForceCastEntry.specialize_call` (`ll2ctypes.py`)
        // `genop('force_cast', [v_arg], GCREF)`.
        use crate::annotator::model::{SomePtr, SomeType};
        use crate::flowspace::model::{ConstValue, Constant, Hlvalue, Variable};
        use crate::translator::rtyper::lltypesystem::lltype::GCREF;
        use crate::translator::rtyper::lltypesystem::rffi::CCHARP;
        use crate::translator::rtyper::rmodel::PtrRepr;

        let hop = dummy_hop();
        hop.rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata");
        let LowLevelType::Ptr(ccharp) = (*CCHARP).clone() else {
            panic!("CCHARP is a pointer");
        };
        let mut s_restype = SomeValue::Type(SomeType::new());
        s_restype.set_const_box(Constant::new(ConstValue::LowLevelType(Box::new(
            (*GCREF).clone(),
        ))));
        hop.args_s.borrow_mut().push(s_restype);
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Ptr(SomePtr::new((*ccharp).clone())));
        hop.args_v
            .borrow_mut()
            .push(Hlvalue::Constant(Constant::with_concretetype(
                ConstValue::LowLevelType(Box::new((*GCREF).clone())),
                LowLevelType::Void,
            )));
        let var = Variable::named("p");
        var.set_concretetype(Some((*CCHARP).clone()));
        hop.args_v.borrow_mut().push(Hlvalue::Variable(var));
        hop.args_r.borrow_mut().push(None);
        hop.args_r
            .borrow_mut()
            .push(Some(Arc::new(PtrRepr::new(*ccharp)) as Arc<dyn Repr>));

        let result = rtype_force_cast(&hop, &HashMap::new())
            .expect("ForceCastEntry rtypes GCREF")
            .expect("force_cast returns a value");
        let llops = hop.llops.borrow();
        let last = llops.ops.last().expect("the llop is emitted");
        assert_eq!(last.opname, "force_cast");
        assert_eq!(result, last.result);
        let Hlvalue::Variable(v) = &last.result else {
            panic!("force_cast result is a Variable, got {:?}", last.result);
        };
        assert_eq!(v.concretetype(), Some((*GCREF).clone()));
        assert!(llops._called_exception_is_here_or_cannot_occur);
    }

    fn spill_struct_ptr() -> crate::translator::rtyper::lltypesystem::lltype::Ptr {
        use crate::translator::rtyper::lltypesystem::lltype::{Ptr, Struct};
        Ptr::from_container_type(LowLevelType::Struct(Box::new(Struct::new(
            "Tuple<i64>",
            vec![("item0".to_string(), LowLevelType::Signed)],
        ))))
        .expect("spill Struct")
    }

    #[test]
    fn rtype_force_cast_accepts_raw_malloc_someptr() {
        // `rffi.cast` / `ForceCastEntry`: malloc's SomePtr(Ptr(TYPE)) is
        // the source; dest is the callee's pointer arg (`CArrayPtr`).
        use crate::annotator::model::{SomePtr, SomeType};
        use crate::flowspace::model::{ConstValue, Constant, Hlvalue, Variable};
        use crate::translator::rtyper::lltypesystem::rffi::CArrayPtr;
        use crate::translator::rtyper::rmodel::PtrRepr;

        let hop = dummy_hop();
        hop.rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata");
        let src = spill_struct_ptr();
        let entry_ty = CArrayPtr(LowLevelType::Signed);
        let mut s_restype = SomeValue::Type(SomeType::new());
        s_restype.set_const_box(Constant::new(ConstValue::LowLevelType(Box::new(
            entry_ty.clone(),
        ))));
        hop.args_s.borrow_mut().push(s_restype);
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Ptr(SomePtr::new(src.clone())));
        hop.args_v
            .borrow_mut()
            .push(Hlvalue::Constant(Constant::with_concretetype(
                ConstValue::LowLevelType(Box::new(entry_ty.clone())),
                LowLevelType::Void,
            )));
        let var = Variable::named("p");
        var.set_concretetype(Some(LowLevelType::Ptr(Box::new(src.clone()))));
        hop.args_v.borrow_mut().push(Hlvalue::Variable(var));
        hop.args_r.borrow_mut().push(None);
        hop.args_r
            .borrow_mut()
            .push(Some(Arc::new(PtrRepr::new(src)) as Arc<dyn Repr>));

        let result = rtype_force_cast(&hop, &HashMap::new())
            .expect("ForceCastEntry rtypes a malloc SomePtr")
            .expect("force_cast returns a value");
        let llops = hop.llops.borrow();
        let last = llops.ops.last().expect("the llop is emitted");
        assert_eq!(last.opname, "force_cast");
        assert_eq!(result, last.result);
        let Hlvalue::Variable(v) = &last.result else {
            panic!("force_cast result is a Variable, got {:?}", last.result);
        };
        assert_eq!(v.concretetype(), Some(entry_ty));
        assert!(llops._called_exception_is_here_or_cannot_occur);
    }

    #[test]
    fn rtype_free_accepts_raw_malloc_someptr() {
        // `rbuiltin.py` `rtype_free`: `hop.inputarg(hop.args_r[0])` keeps
        // the malloc SomePtr's PtrRepr.
        use crate::annotator::model::SomePtr;
        use crate::flowspace::model::{ConstValue, Constant, Hlvalue, Variable};
        use crate::translator::rtyper::rmodel::PtrRepr;

        let hop = dummy_hop();
        hop.rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata");
        let src = spill_struct_ptr();
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Ptr(SomePtr::new(src.clone())));
        let var = Variable::named("p");
        var.set_concretetype(Some(LowLevelType::Ptr(Box::new(src.clone()))));
        hop.args_v.borrow_mut().push(Hlvalue::Variable(var));
        hop.args_r
            .borrow_mut()
            .push(Some(Arc::new(PtrRepr::new(src)) as Arc<dyn Repr>));

        hop.args_s.borrow_mut().push({
            let mut s = crate::annotator::model::SomeString::new(false, false);
            s.inner.base.const_box = Some(Constant::new(ConstValue::byte_str("raw")));
            SomeValue::String(s)
        });
        hop.args_v
            .borrow_mut()
            .push(Hlvalue::Constant(Constant::with_concretetype(
                ConstValue::byte_str("raw"),
                LowLevelType::Void,
            )));
        hop.args_r.borrow_mut().push(None);

        let mut kwds_i = HashMap::new();
        kwds_i.insert("i_flavor".to_string(), 1);
        let result = rtype_free(&hop, &kwds_i).expect("rtype_free of a malloc SomePtr");
        assert!(result.is_none(), "free genops Void, got {result:?}");
        let llops = hop.llops.borrow();
        let last = llops.ops.last().expect("the llop is emitted");
        assert_eq!(last.opname, "free");
        assert!(llops._called_exception_is_here_or_cannot_occur);
    }

    fn dict_constructor_hop() -> (
        std::rc::Rc<crate::annotator::annrpython::RPythonAnnotator>,
        HighLevelOp,
    ) {
        use crate::flowspace::model::{Hlvalue, SpaceOperation, Variable};

        let (ann, rtyper) = initialized_rtyper();
        let llops = empty_llops(&rtyper);
        let hop = HighLevelOp::new(
            rtyper,
            SpaceOperation::new(
                "simple_call",
                Vec::new(),
                Hlvalue::Variable(Variable::new()),
            ),
            Vec::new(),
            llops,
        );
        (ann, hop)
    }

    #[test]
    fn rtype_dict_constructor_calls_ll_newdict() {
        use crate::annotator::dictdef::DictDef;
        use crate::annotator::model::{SomeDict, SomeInteger, SomeString, SomeValue};
        use crate::translator::rtyper::rdict::somedict_rtyper_makerepr;

        let (ann, hop) = dict_constructor_hop();
        let _keep_ann = ann;
        let dictdef = DictDef::new(
            None,
            SomeValue::Integer(SomeInteger::default()),
            SomeValue::String(SomeString::new(false, false)),
            false,
            false,
            false,
        );
        let r_dict = somedict_rtyper_makerepr(&SomeDict::new(dictdef), &hop.rtyper).expect("dict");
        *hop.r_result.borrow_mut() = Some(r_dict);

        let out = rtype_dict_constructor(&hop, &HashMap::new())
            .expect("dict constructor")
            .expect("ll_newdict result");
        let ops = hop.llops.borrow();
        assert!(ops._called_exception_is_here_or_cannot_occur);
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        assert_eq!(ops.ops[0].result, out);
        let crate::flowspace::model::Hlvalue::Constant(func) = &ops.ops[0].args[0] else {
            panic!("direct_call arg0 is the helper");
        };
        let rendered = format!("{:?}", func.value);
        assert!(
            rendered.contains("ll_newdict"),
            "dict constructor must call ll_newdict, got {rendered}"
        );
    }

    #[test]
    fn rtype_dict_constructor_stores_custom_eq_hash_fields() {
        use crate::annotator::dictdef::DictDef;
        use crate::annotator::model::{SomeInteger, SomeString, SomeValue};
        use crate::flowspace::model::{ConstValue, Constant, Hlvalue};
        use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
        use crate::translator::rtyper::lltypesystem::rordereddict::OrderedDictRepr;
        use crate::translator::rtyper::rint::IntegerRepr;
        use crate::translator::rtyper::rmodel::Repr;

        let (ann, hop) = dict_constructor_hop();
        let _keep_ann = ann;
        let rtyper = hop.rtyper.clone();
        let key = rtyper
            .getrepr(&SomeValue::Integer(SomeInteger::default()))
            .expect("key");
        let value = rtyper
            .getrepr(&SomeValue::String(SomeString::new(false, false)))
            .expect("value");
        let eq = std::sync::Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int_")))
            as std::sync::Arc<dyn Repr>;
        let hash = std::sync::Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int_")))
            as std::sync::Arc<dyn Repr>;
        let dictdef = DictDef::new(
            None,
            SomeValue::Integer(SomeInteger::default()),
            SomeValue::String(SomeString::new(false, false)),
            true,
            false,
            false,
        );
        let r_dict = OrderedDictRepr::new(
            rtyper.self_rc().expect("rtyper rc"),
            key,
            value,
            dictdef,
            Some((eq, hash)),
            false,
            false,
        )
        .expect("ordered dict");
        *hop.r_result.borrow_mut() = Some(std::sync::Arc::new(r_dict) as std::sync::Arc<dyn Repr>);
        hop.args_v.borrow_mut().extend([
            Hlvalue::Constant(Constant::with_concretetype(
                ConstValue::Int(1),
                LowLevelType::Signed,
            )),
            Hlvalue::Constant(Constant::with_concretetype(
                ConstValue::Int(2),
                LowLevelType::Signed,
            )),
        ]);

        rtype_dict_constructor(&hop, &HashMap::new()).expect("custom dict constructor");
        let ops = hop.llops.borrow();
        assert!(ops._called_exception_is_here_or_cannot_occur);
        assert_eq!(ops.ops[0].opname, "direct_call");
        let fields: Vec<_> = ops
            .ops
            .iter()
            .filter(|op| op.opname == "setfield")
            .map(|op| {
                let Hlvalue::Constant(name) = &op.args[1] else {
                    panic!("field name");
                };
                name.value.clone()
            })
            .collect();
        assert_eq!(
            fields,
            vec![
                ConstValue::byte_str("fnkeyeq"),
                ConstValue::byte_str("fnkeyhash"),
            ]
        );
    }

    fn hlinvoke_function(
        ann: &std::rc::Rc<crate::annotator::annrpython::RPythonAnnotator>,
        rtyper: &std::rc::Rc<crate::translator::rtyper::rtyper::RPythonTyper>,
        with_signature: bool,
    ) -> std::sync::Arc<dyn crate::translator::rtyper::rmodel::Repr> {
        hlinvoke_function_n_args(ann, rtyper, with_signature, 0)
    }

    fn hlinvoke_function_n_args(
        ann: &std::rc::Rc<crate::annotator::annrpython::RPythonAnnotator>,
        rtyper: &std::rc::Rc<crate::translator::rtyper::rtyper::RPythonTyper>,
        with_signature: bool,
        n_args: usize,
    ) -> std::sync::Arc<dyn crate::translator::rtyper::rmodel::Repr> {
        use crate::annotator::description::{CallTableRow, DescEntry, FunctionDesc};
        use crate::annotator::model::{SomeInteger, SomePBC, SomeValue};
        use crate::flowspace::argument::Signature;
        use crate::flowspace::model::{Block, ConstValue, Constant, FunctionGraph, GraphFunc};
        use crate::flowspace::pygraph::PyGraph;
        use crate::translator::rtyper::rmodel::Repr;
        use crate::translator::rtyper::rpbc::FunctionRepr;
        use std::cell::{Cell, RefCell};
        use std::rc::Rc;

        let arg_names: Vec<String> = (0..n_args).map(|i| format!("a{i}")).collect();
        let fd = Rc::new(RefCell::new(FunctionDesc::new(
            ann.bookkeeper.clone(),
            None,
            "f",
            Signature::new(arg_names.clone(), None, None),
            None,
            None,
        )));
        if with_signature {
            let family = fd.borrow().base.getcallfamily().expect("callfamily");
            let func = GraphFunc::new("f", Constant::new(ConstValue::Dict(Default::default())));
            let inputs: Vec<crate::flowspace::model::Hlvalue> = (0..n_args)
                .map(|i| {
                    let v = crate::flowspace::model::Variable::named(format!("a{i}"));
                    *v.annotation.borrow_mut() =
                        Some(std::rc::Rc::new(SomeValue::Integer(SomeInteger::default())));
                    crate::flowspace::model::Hlvalue::Variable(v)
                })
                .collect();
            let graph = FunctionGraph::new("f", Block::shared(inputs));
            {
                let block = graph.returnblock.borrow();
                let crate::flowspace::model::Hlvalue::Variable(ret) = &block.inputargs[0] else {
                    panic!("return var");
                };
                *ret.annotation.borrow_mut() =
                    Some(std::rc::Rc::new(SomeValue::Integer(SomeInteger::default())));
            }
            let py = Rc::new(PyGraph {
                graph: Rc::new(RefCell::new(graph)),
                func,
                signature: RefCell::new(Signature::new(arg_names, None, None)),
                defaults: RefCell::new(None),
                access_directly: Cell::new(false),
            });
            let mut row = CallTableRow::new();
            row.insert(fd.borrow().base.identity, Rc::clone(&py));
            fd.borrow().cache.borrow_mut().insert(
                crate::annotator::description::GraphCacheKey::None,
                py.clone(),
            );
            family.borrow_mut().calltables.insert(
                crate::flowspace::argument::CallShape {
                    shape_cnt: n_args,
                    shape_keys: Vec::new(),
                    shape_star: false,
                },
                vec![row],
            );
        }
        let s_pbc = SomePBC::new(vec![DescEntry::function(fd)], false);
        FunctionRepr::new(rtyper, s_pbc).expect("function repr") as std::sync::Arc<dyn Repr>
    }

    #[test]
    fn rtype_hlinvoke_rejects_non_uniform_signatures() {
        use crate::annotator::model::{KnownType, SomeObject, SomeValue};
        use crate::flowspace::model::{ConstValue, Constant, Hlvalue};

        let (ann, hop) = dict_constructor_hop();
        let r_fn = hlinvoke_function(&ann, &hop.rtyper, false);
        let mut s_repr = SomeObject::new(KnownType::Object, true);
        s_repr.const_box = Some(Constant::new(repr_const(std::sync::Arc::clone(&r_fn))));
        hop.args_s
            .borrow_mut()
            .extend([SomeValue::Object(s_repr), SomeValue::Impossible]);
        hop.args_r.borrow_mut().extend([None, Some(r_fn)]);
        hop.args_v.borrow_mut().extend([
            Hlvalue::Constant(Constant::new(ConstValue::None)),
            Hlvalue::Constant(Constant::new(ConstValue::None)),
        ]);

        let err = rtype_hlinvoke(&hop, &HashMap::new()).expect_err("non-uniform");
        let msg = err.to_string();
        assert!(
            msg.contains("cannot hlinvoke"),
            "non-uniform signatures must fail like rbuiltin.py, got {msg}"
        );
    }

    #[test]
    fn rtype_hlinvoke_dispatches_the_callable_repr() {
        use crate::annotator::model::{KnownType, SomeInteger, SomeObject, SomeValue};
        use crate::flowspace::model::{ConstValue, Constant, Hlvalue};

        let (ann, hop) = dict_constructor_hop();
        let r_fn = hlinvoke_function(&ann, &hop.rtyper, true);
        let mut s_repr = SomeObject::new(KnownType::Object, true);
        s_repr.const_box = Some(Constant::new(repr_const(std::sync::Arc::clone(&r_fn))));
        hop.args_s
            .borrow_mut()
            .extend([SomeValue::Object(s_repr), SomeValue::Impossible]);
        hop.args_r
            .borrow_mut()
            .extend([None, Some(std::sync::Arc::clone(&r_fn))]);
        hop.args_v.borrow_mut().extend([
            Hlvalue::Constant(Constant::new(ConstValue::None)),
            Hlvalue::Constant(Constant::new(ConstValue::None)),
        ]);
        let r_int = hop
            .rtyper
            .getrepr(&SomeValue::Integer(SomeInteger::default()))
            .expect("int repr");
        *hop.r_result.borrow_mut() = Some(r_int);

        rtype_hlinvoke(&hop, &HashMap::new()).expect("hlinvoke dispatch");
        assert!(
            matches!(hop.args_s.borrow().first(), Some(SomeValue::PBC(_))),
            "hlinvoke rewrites args_s[0] to the callable PBC before dispatch"
        );
        assert!(
            std::sync::Arc::ptr_eq(
                hop.args_r.borrow()[0].as_ref().expect("callable repr"),
                &r_fn
            ),
            "hlinvoke installs s_repr.const as args_r[0]"
        );
        let ops = hop.llops.borrow();
        assert!(
            ops.ops.iter().any(|op| op.opname == "direct_call"),
            "dispatch of a constant function emits direct_call, ops={:?}",
            ops.ops
                .iter()
                .map(|op| op.opname.as_str())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn hlinvoke_annotates_and_rtypes_through_the_pipeline() {
        // Upstream `test_hlinvoke_simple` (`rtyper/test/test_rpbc.py`):
        // annotate `ll_h(R, f, x): return hlinvoke(R, f, x, 2)` then
        // `specialize_more_blocks`. The graph is a `simple_call` of the
        // HOST_ENV `objectmodel.hlinvoke` HostObject — not a hand-built
        // HighLevelOp.
        use crate::annotator::model::{SomeInteger, SomeValue};
        use crate::flowspace::model::{
            Block, BlockRefExt, ConstValue, Constant, FunctionGraph, Hlvalue, Link, SpaceOperation,
            Variable,
        };

        let (ann, rtyper) = initialized_rtyper();
        let r_fn = hlinvoke_function_n_args(&ann, &rtyper, true, 2);

        let hlinvoke = HOST_ENV
            .import_module("rpython.rlib.objectmodel")
            .and_then(|m| m.module_get("hlinvoke"))
            .expect("HOST_ENV missing objectmodel.hlinvoke");

        let x = Variable::named("x");
        let startblock = Block::shared(vec![Hlvalue::Variable(x.clone())]);
        let graph = FunctionGraph::new("ll_h", startblock.clone());
        let result = Variable::named("r");
        startblock.borrow_mut().operations.push(SpaceOperation::new(
            "simple_call",
            vec![
                Hlvalue::Constant(Constant::new(ConstValue::HostObject(hlinvoke))),
                Hlvalue::Constant(Constant::new(repr_const(std::sync::Arc::clone(&r_fn)))),
                Hlvalue::Constant(Constant::new(ConstValue::None)),
                Hlvalue::Variable(x),
                Hlvalue::Constant(Constant::new(ConstValue::Int(2))),
            ],
            Hlvalue::Variable(result.clone()),
        ));
        startblock.closeblock(vec![
            Link::new(
                vec![Hlvalue::Variable(result)],
                Some(graph.returnblock.clone()),
                None,
            )
            .into_ref(),
        ]);
        let graph = graph.into_ref();

        let annotated = ann
            .build_graph_types(
                &graph,
                &[Some(SomeValue::Integer(SomeInteger::default()))],
                true,
            )
            .expect("hlinvoke call must annotate");
        assert!(
            matches!(annotated, Some(SomeValue::Integer(_))),
            "robjmodel_hlinvoke result is lltype_to_annotation of the callable return, got {annotated:?}"
        );

        rtyper
            .specialize_more_blocks()
            .expect("hlinvoke call must rtype");
        let startblock = graph.borrow().startblock.clone();
        let ops = startblock.borrow().operations.clone();
        assert!(
            ops.iter().any(|op| op.opname == "direct_call"),
            "rtype_hlinvoke dispatch of a constant function emits direct_call, ops={:?}",
            ops.iter().map(|op| op.opname.as_str()).collect::<Vec<_>>()
        );
    }

    fn hop_with_dyn_fat_tuple_operand() -> (HighLevelOp, Arc<dyn Repr>, Hlvalue) {
        use crate::flowspace::model::{Hlvalue, Variable};

        let hop = dummy_hop();
        hop.rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata");
        let s_fat = crate::annotator::classdesc::dyn_fat_field_annotation();
        let r_fat = hop.rtyper.getrepr(&s_fat).expect("dyn-fat TupleRepr");
        let v = Variable::named("fat");
        v.set_concretetype(Some(r_fat.lowleveltype().clone()));
        let v_h = Hlvalue::Variable(v);
        hop.args_v.borrow_mut().push(v_h.clone());
        hop.args_s.borrow_mut().push(s_fat);
        hop.args_r.borrow_mut().push(Some(r_fat.clone()));
        (hop, r_fat, v_h)
    }

    #[test]
    fn rtype_cast_instance_intrinsic_impossible_result_is_none() {
        let hop = dummy_hop();
        hop.rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata");
        *hop.s_result.borrow_mut() = Some(SomeValue::Impossible);
        let out =
            rtype_cast_instance_intrinsic(&hop, &HashMap::new()).expect("Impossible s_result");
        assert!(
            out.is_none(),
            "Impossible s_result yields no value, got {out:?}"
        );
        assert!(
            hop.llops.borrow()._called_exception_is_here_or_cannot_occur,
            "rtype_cast_instance_intrinsic calls exception_cannot_occur"
        );
    }

    #[test]
    fn rtype_cast_instance_intrinsic_dyn_fat_tuple_to_same_tuple_is_identity() {
        // `TupleRepr.convert_from_to` (`rtuple.py`): same-lowleveltype
        // tuple dest returns the operand unchanged. The annotator's
        // `cast_instance_intrinsic` SomeTuple arm already passed the
        // tuple through.
        let (hop, r_fat, v_h) = hop_with_dyn_fat_tuple_operand();
        *hop.r_result.borrow_mut() = Some(r_fat);

        let out = rtype_cast_instance_intrinsic(&hop, &HashMap::new())
            .expect("same-tuple dest")
            .expect("identity result");
        assert_eq!(out, v_h, "same-tuple dest must yield the operand");
        let ops = hop.llops.borrow();
        assert!(
            ops.ops.iter().all(|op| op.opname != "getfield"
                && op.opname != "getitem"
                && op.opname != "cast_pointer"),
            "identity dest must not project or recast, ops={:?}",
            ops.ops
                .iter()
                .map(|op| op.opname.as_str())
                .collect::<Vec<_>>()
        );
        assert!(
            ops._called_exception_is_here_or_cannot_occur,
            "rtype_cast_instance_intrinsic calls exception_cannot_occur"
        );
    }

    #[test]
    fn rtype_cast_instance_intrinsic_dyn_fat_tuple_to_instance_emits_getitem() {
        // `rclass.py` `ll_cast_to_object` / `cast_instance` take the
        // instance word; `TupleRepr.getitem` (`rtuple.py`) projects it.
        use crate::translator::rtyper::rclass::{Flavor, getinstancerepr};

        let (hop, _r_fat, v_h) = hop_with_dyn_fat_tuple_operand();
        let r_inst = getinstancerepr(&hop.rtyper, None, Flavor::Gc).expect("root InstanceRepr");
        Repr::setup(r_inst.as_ref() as &dyn Repr).expect("setup object");
        *hop.r_result.borrow_mut() = Some(r_inst as Arc<dyn Repr>);

        let out = rtype_cast_instance_intrinsic(&hop, &HashMap::new())
            .expect("instance dest")
            .expect("projected data word");
        let ops = hop.llops.borrow();
        let getfield = ops
            .ops
            .iter()
            .find(|op| op.opname == "getfield")
            .expect("instance dest emits TupleRepr.getitem as getfield");
        assert_eq!(getfield.args[0], v_h, "getitem reads the fat tuple");
        let index = crate::fat_ptr_layout::probe().word_index(false);
        let expected_field = format!("item{index}");
        let Hlvalue::Constant(cname) = &getfield.args[1] else {
            panic!("getfield name is a Void constant");
        };
        assert_eq!(cname.value, ConstValue::byte_str(&expected_field));
        assert_eq!(out, getfield.result, "result is the projected data word");
        assert!(
            ops._called_exception_is_here_or_cannot_occur,
            "rtype_cast_instance_intrinsic calls exception_cannot_occur"
        );
    }

    #[test]
    fn rtype_cast_int_to_ptr_of_a_gcref_is_cast_opaque_ptr() {
        use crate::flowspace::model::{Constant, Hlvalue, Variable};
        use crate::translator::rtyper::llannotation::lltype_to_annotation;
        use crate::translator::rtyper::lltypesystem::lltype::GCREF;
        use crate::translator::rtyper::lltypesystem::rstr::STRPTR;

        for (source, opname) in [
            (GCREF.clone(), "cast_opaque_ptr"),
            (LowLevelType::Signed, "cast_int_to_ptr"),
        ] {
            let hop = dummy_hop();
            let ptrtype = Constant::with_concretetype(
                ConstValue::LowLevelType(Box::new(STRPTR.clone())),
                LowLevelType::Void,
            );
            let mut s_ptrtype = SomeValue::Type(crate::annotator::model::SomeType::new());
            s_ptrtype.set_const_box(ptrtype.clone());
            let s_input = lltype_to_annotation(source.clone());
            let v = Variable::named("addr");
            v.set_concretetype(Some(source));
            let r_ptrtype: std::sync::Arc<dyn Repr> =
                crate::translator::rtyper::rmodel::impossible_repr();
            let r_input = hop.rtyper.getrepr(&s_input).expect("source repr");
            *hop.args_v.borrow_mut() = vec![Hlvalue::Constant(ptrtype), Hlvalue::Variable(v)];
            *hop.args_s.borrow_mut() = vec![s_ptrtype, s_input];
            *hop.args_r.borrow_mut() = vec![Some(r_ptrtype), Some(r_input)];
            let r_result = hop
                .rtyper
                .getrepr(&lltype_to_annotation(STRPTR.clone()))
                .expect("Ptr(STR) repr");
            *hop.r_result.borrow_mut() = Some(r_result);

            rtype_cast_int_to_ptr(&hop, &HashMap::new()).expect("cast to Ptr(STR)");
            let ops = hop.llops.borrow();
            let opnames: Vec<&str> = ops.ops.iter().map(|op| op.opname.as_str()).collect();
            assert_eq!(opnames, [opname]);
        }
    }

    #[test]
    fn rtype_cast_instance_intrinsic_int_to_raw_emits_cast_int_to_ptr() {
        use crate::annotator::classdesc::ClassDef;
        use crate::annotator::model::{SomeInstance, SomeInteger};
        use crate::flowspace::model::{Hlvalue, Variable};
        use crate::translator::rtyper::rclass::{Flavor, getinstancerepr};

        for unsigned in [false, true] {
            let hop = dummy_hop();
            hop.rtyper
                .initialize_exceptiondata()
                .expect("initialize_exceptiondata");
            let s_int = SomeValue::Integer(SomeInteger::new(false, unsigned));
            let r_int = hop.rtyper.getrepr(&s_int).expect("IntegerRepr");
            let v = Variable::named("addr");
            v.set_concretetype(Some(r_int.lowleveltype().clone()));
            hop.args_v.borrow_mut().push(Hlvalue::Variable(v));
            hop.args_s.borrow_mut().push(s_int);
            hop.args_r.borrow_mut().push(Some(r_int));

            let classdef = ClassDef::new_standalone("pkg.RawC", None);
            classdef
                .borrow()
                .classdesc
                .borrow()
                .pyobj
                .class_set("_alloc_flavor_", ConstValue::byte_str("raw"));
            let s_result = SomeValue::Instance(SomeInstance::new(
                Some(classdef),
                false,
                std::collections::BTreeMap::new(),
            ));
            let r_result = hop.rtyper.getrepr(&s_result).expect("getrepr");
            Repr::setup(r_result.as_ref()).expect("setup flavor-raw InstanceRepr");
            *hop.r_result.borrow_mut() = Some(r_result);

            let _out = rtype_cast_instance_intrinsic(&hop, &HashMap::new())
                .expect("Integer → Raw")
                .expect("cast_int_to_ptr result");
            let ops = hop.llops.borrow();
            let opnames: Vec<&str> = ops.ops.iter().map(|op| op.opname.as_str()).collect();
            assert!(
                ops.ops.iter().any(|op| op.opname == "cast_int_to_ptr"),
                "Integer → Raw InstanceRepr emits cast_int_to_ptr, ops={:?}",
                opnames
            );
            if unsigned {
                let uint_to_int = ops
                    .ops
                    .iter()
                    .position(|op| op.opname == "cast_uint_to_int");
                let int_to_ptr = ops.ops.iter().position(|op| op.opname == "cast_int_to_ptr");
                assert!(
                    matches!((uint_to_int, int_to_ptr), (Some(u), Some(i)) if u < i),
                    "Unsigned Integer → Raw emits cast_uint_to_int before cast_int_to_ptr, ops={:?}",
                    opnames
                );
            }
            assert!(
                ops._called_exception_is_here_or_cannot_occur,
                "rtype_cast_instance_intrinsic calls exception_cannot_occur"
            );
            drop(ops);
        }

        let hop = dummy_hop();
        hop.rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata");
        let r_src = getinstancerepr(&hop.rtyper, None, Flavor::Gc).expect("classdef-less");
        Repr::setup(r_src.as_ref() as &dyn Repr).expect("setup object");
        let v = Variable::named("gcref");
        v.set_concretetype(Some(r_src.lowleveltype().clone()));
        hop.args_v.borrow_mut().push(Hlvalue::Variable(v));
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Instance(SomeInstance::new(
                None,
                false,
                std::collections::BTreeMap::new(),
            )));
        hop.args_r
            .borrow_mut()
            .push(Some(r_src as std::sync::Arc<dyn Repr>));

        let classdef = ClassDef::new_standalone("pkg.RawC2", None);
        classdef
            .borrow()
            .classdesc
            .borrow()
            .pyobj
            .class_set("_alloc_flavor_", ConstValue::byte_str("raw"));
        let s_result = SomeValue::Instance(SomeInstance::new(
            Some(classdef),
            false,
            std::collections::BTreeMap::new(),
        ));
        let r_result = hop.rtyper.getrepr(&s_result).expect("getrepr");
        Repr::setup(r_result.as_ref()).expect("setup flavor-raw InstanceRepr");
        *hop.r_result.borrow_mut() = Some(r_result);

        let err = rtype_cast_instance_intrinsic(&hop, &HashMap::new())
            .expect_err("GCREF → Raw must refuse");
        let msg = err.to_string();
        assert!(
            msg.contains("not castable") || msg.contains("refuses"),
            "GCREF → Raw must still error, got {msg}"
        );
    }

    #[test]
    fn rtype_cast_instance_intrinsic_between_unrelated_raw_structs_emits_force_cast() {
        use crate::annotator::classdesc::ClassDef;
        use crate::annotator::model::SomeInstance;
        use crate::flowspace::model::{Hlvalue, Variable};

        let hop = dummy_hop();
        hop.rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata");

        let src_classdef = ClassDef::new_standalone("pkg.RawSrc", None);
        src_classdef
            .borrow()
            .classdesc
            .borrow()
            .pyobj
            .class_set("_alloc_flavor_", ConstValue::byte_str("raw"));
        let s_src = SomeValue::Instance(SomeInstance::new(
            Some(src_classdef),
            false,
            std::collections::BTreeMap::new(),
        ));
        let r_src = hop.rtyper.getrepr(&s_src).expect("getrepr src");
        Repr::setup(r_src.as_ref()).expect("setup flavor-raw source InstanceRepr");
        let v = Variable::named("raw_src");
        v.set_concretetype(Some(r_src.lowleveltype().clone()));
        hop.args_v.borrow_mut().push(Hlvalue::Variable(v));
        hop.args_s.borrow_mut().push(s_src);
        hop.args_r.borrow_mut().push(Some(r_src));

        let dest_classdef = ClassDef::new_standalone("pkg.RawDst", None);
        dest_classdef
            .borrow()
            .classdesc
            .borrow()
            .pyobj
            .class_set("_alloc_flavor_", ConstValue::byte_str("raw"));
        let s_result = SomeValue::Instance(SomeInstance::new(
            Some(dest_classdef),
            false,
            std::collections::BTreeMap::new(),
        ));
        let r_result = hop.rtyper.getrepr(&s_result).expect("getrepr dest");
        Repr::setup(r_result.as_ref()).expect("setup flavor-raw dest InstanceRepr");
        let dest_lltype = r_result.lowleveltype().clone();
        *hop.r_result.borrow_mut() = Some(r_result);

        let out = rtype_cast_instance_intrinsic(&hop, &HashMap::new())
            .expect("Raw → unrelated Raw")
            .expect("force_cast result");
        let ops = hop.llops.borrow();
        let opnames: Vec<&str> = ops.ops.iter().map(|op| op.opname.as_str()).collect();
        assert_eq!(
            ops.ops.len(),
            1,
            "unrelated raw structs emit one force_cast, ops={opnames:?}"
        );
        assert_eq!(ops.ops[0].opname, "force_cast");
        assert_eq!(out, ops.ops[0].result);
        let Hlvalue::Variable(produced) = &ops.ops[0].result else {
            panic!(
                "force_cast result is a Variable, got {:?}",
                ops.ops[0].result
            );
        };
        assert_eq!(produced.concretetype(), Some(dest_lltype));
        assert!(
            ops._called_exception_is_here_or_cannot_occur,
            "rtype_cast_instance_intrinsic calls exception_cannot_occur"
        );
    }

    #[test]
    fn rtype_cast_instance_intrinsic_void_none_to_gcref_is_nullptr_const() {
        // `rerased.py` `_rtype_erase` Void arm: `NoneRepr` rtypes to
        // `inputconst(GCREF, nullptr(GCREF.TO))`.
        use crate::annotator::bookkeeper::gcref_ptr_annotation;
        use crate::annotator::model::s_none;
        use crate::flowspace::model::Hlvalue;
        use crate::translator::rtyper::lltypesystem::lltype::{GCREF, PtrTarget};
        use crate::translator::rtyper::pairtype::ReprClassId;

        let hop = dummy_hop();
        hop.rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata");
        let s_none = s_none();
        let r_none = hop.rtyper.getrepr(&s_none).expect("NoneRepr");
        assert_eq!(r_none.repr_class_id(), ReprClassId::NoneRepr);
        assert_eq!(r_none.lowleveltype(), &LowLevelType::Void);
        hop.args_s.borrow_mut().push(s_none);
        hop.args_r.borrow_mut().push(Some(r_none));
        let r_gcref = hop
            .rtyper
            .getrepr(&gcref_ptr_annotation())
            .expect("PtrRepr GCREF");
        *hop.r_result.borrow_mut() = Some(r_gcref);

        let out = rtype_cast_instance_intrinsic(&hop, &HashMap::new())
            .expect("Void → GCREF")
            .expect("nullptr constant");
        let Hlvalue::Constant(c) = out else {
            panic!("Void dest-GCREF must be inputconst, got {out:?}");
        };
        let ConstValue::LLPtr(ptr) = &c.value else {
            panic!("expected LLPtr nullptr, got {:?}", c.value);
        };
        assert!(!ptr.nonzero(), "nullptr(GCREF.TO) must be null");
        assert_eq!(c.concretetype.as_ref(), Some(&*GCREF));
        let Some(LowLevelType::Ptr(ll_ptr)) = &c.concretetype else {
            panic!("concretetype must be Ptr, got {:?}", c.concretetype);
        };
        assert!(
            matches!(&ll_ptr.TO, PtrTarget::Opaque(op) if op.tag == "GCREF"),
            "nullptr(GCREF.TO), got {:?}",
            ll_ptr.TO
        );
        let ops = hop.llops.borrow();
        assert!(
            ops.ops.iter().all(|op| op.opname != "cast_opaque_ptr"),
            "Void dest-GCREF must not emit cast_opaque_ptr, ops={:?}",
            ops.ops
                .iter()
                .map(|op| op.opname.as_str())
                .collect::<Vec<_>>()
        );
        assert!(
            ops._called_exception_is_here_or_cannot_occur,
            "rtype_cast_instance_intrinsic calls exception_cannot_occur"
        );
    }

    #[test]
    fn rtype_cast_instance_intrinsic_void_none_to_instance_is_nullptr_const() {
        use crate::annotator::model::s_none;
        use crate::flowspace::model::Hlvalue;
        use crate::translator::rtyper::rclass::{Flavor, getinstancerepr};

        let hop = dummy_hop();
        hop.rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata");
        let s_none = s_none();
        let r_none = hop.rtyper.getrepr(&s_none).expect("NoneRepr");
        hop.args_s.borrow_mut().push(s_none);
        hop.args_r.borrow_mut().push(Some(r_none));
        let r_inst = getinstancerepr(&hop.rtyper, None, Flavor::Gc).expect("root InstanceRepr");
        Repr::setup(r_inst.as_ref() as &dyn Repr).expect("setup object");
        let expected = r_inst.lowleveltype().clone();
        *hop.r_result.borrow_mut() = Some(r_inst as Arc<dyn Repr>);

        let out = rtype_cast_instance_intrinsic(&hop, &HashMap::new())
            .expect("Void → instance")
            .expect("nullptr constant");
        let Hlvalue::Constant(c) = out else {
            panic!("Void operand must be a constant, got {out:?}");
        };
        assert!(matches!(&c.value, ConstValue::LLPtr(ptr) if !ptr.nonzero()));
        assert_eq!(c.concretetype, Some(expected));
        let ops = hop.llops.borrow();
        assert!(ops.ops.is_empty(), "no cast of a Void operand");
        assert!(ops._called_exception_is_here_or_cannot_occur);
    }

    /// Only `NoneRepr` is the null pointer. An empty tuple is Void too, and
    /// casting it to a pointer is an error.
    #[test]
    fn rtype_cast_instance_intrinsic_refuses_a_void_operand_that_is_not_none() {
        use crate::annotator::model::SomeTuple;
        use crate::translator::rtyper::rclass::{Flavor, getinstancerepr};

        let hop = dummy_hop();
        hop.rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata");
        let s_empty = SomeValue::Tuple(SomeTuple::new(vec![]));
        let r_empty = hop.rtyper.getrepr(&s_empty).expect("TupleRepr");
        assert_eq!(r_empty.lowleveltype(), &LowLevelType::Void);
        hop.args_s.borrow_mut().push(s_empty);
        hop.args_r.borrow_mut().push(Some(r_empty));
        let r_inst = getinstancerepr(&hop.rtyper, None, Flavor::Gc).expect("root InstanceRepr");
        Repr::setup(r_inst.as_ref() as &dyn Repr).expect("setup object");
        *hop.r_result.borrow_mut() = Some(r_inst as Arc<dyn Repr>);

        let err = rtype_cast_instance_intrinsic(&hop, &HashMap::new())
            .expect_err("an empty tuple is not a null pointer");
        assert!(err.to_string().contains("not a pointer"), "{err}");
    }

    /// A one-character string is a `Char` value. Its GCREF is that of the
    /// one-character `STR`: `ll_chr2str` for a variable, the prebuilt string
    /// for a literal.
    #[test]
    fn rtype_cast_instance_intrinsic_converts_a_char_to_str_before_gcref() {
        use crate::annotator::bookkeeper::gcref_ptr_annotation;
        use crate::annotator::model::SomeChar;
        use crate::flowspace::model::Variable;
        use crate::translator::rtyper::lltypesystem::rstr::STRPTR;

        for literal in [false, true] {
            let (_ann, hop) = get_raw_address_of_string_hop(Hlvalue::Variable(Variable::new()));
            let mut s_char = SomeValue::Char(SomeChar::new(true));
            let r_char = hop.rtyper.getrepr(&s_char).expect("CharRepr");
            let arg = if literal {
                let quote = Constant::new(ConstValue::byte_str("'"));
                s_char.set_const_box(quote.clone());
                Hlvalue::Constant(quote)
            } else {
                let v = Variable::named("c");
                v.set_concretetype(Some(LowLevelType::Char));
                Hlvalue::Variable(v)
            };
            *hop.args_v.borrow_mut() = vec![arg];
            *hop.args_s.borrow_mut() = vec![s_char];
            *hop.args_r.borrow_mut() = vec![Some(r_char)];
            *hop.r_result.borrow_mut() = Some(
                hop.rtyper
                    .getrepr(&gcref_ptr_annotation())
                    .expect("PtrRepr GCREF"),
            );

            rtype_cast_instance_intrinsic(&hop, &HashMap::new())
                .expect("Char to GCREF")
                .expect("a GCREF value");
            let ops = hop.llops.borrow();
            let opnames: Vec<&str> = ops.ops.iter().map(|op| op.opname.as_str()).collect();
            let expected: &[&str] = if literal {
                &["cast_opaque_ptr"]
            } else {
                &["direct_call", "cast_opaque_ptr"]
            };
            assert_eq!(opnames, expected, "literal={literal}");
            let cast = ops.ops.last().expect("cast_opaque_ptr");
            let source = match &cast.args[0] {
                Hlvalue::Variable(v) => v.concretetype(),
                Hlvalue::Constant(c) => c.concretetype.clone(),
            };
            assert_eq!(source.as_ref(), Some(&*STRPTR), "literal={literal}");
        }
    }

    #[test]
    fn rtype_builtin_nonmoving_raw_ptr_for_resizable_list_dispatches_by_repr() {
        use crate::annotator::bookkeeper::Bookkeeper;
        use crate::annotator::listdef::ListDef;
        use crate::annotator::model::{SomeChar, SomeList};
        use crate::flowspace::model::{Hlvalue, Variable};

        let bk = Rc::new(Bookkeeper::new());

        // Resized ListRepr -> `getfield("items")`, `cast_ptr_to_int`, `int_add`, `cast_int_to_ptr`.
        let hop = dummy_hop();
        hop.rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata");
        let listdef_resized = ListDef::new(
            Some(bk.clone()),
            SomeValue::Char(SomeChar::new(false)),
            true,
            true,
        );
        let s_resized = SomeValue::List(SomeList::new(listdef_resized));
        let r_resized = hop.rtyper.getrepr(&s_resized).expect("ListRepr");
        let v_resized = Variable::named("resized");
        v_resized.set_concretetype(Some(r_resized.lowleveltype().clone()));
        hop.args_v.borrow_mut().push(Hlvalue::Variable(v_resized));
        hop.args_s.borrow_mut().push(s_resized);
        hop.args_r.borrow_mut().push(Some(r_resized));
        rtype_builtin_nonmoving_raw_ptr_for_resizable_list(&hop, &HashMap::new())
            .expect("ListRepr nonmoving_raw_ptr_for_resizable_list");
        let ops = hop.llops.borrow();
        let opnames: Vec<&str> = ops.ops.iter().map(|op| op.opname.as_str()).collect();
        assert_eq!(
            opnames,
            ["getfield", "cast_ptr_to_int", "int_add", "cast_int_to_ptr"]
        );
        let dbg = format!("{:?}", ops.ops);
        assert!(
            !dbg.contains("ll_vec_as_ptr"),
            "ListRepr must not emit ll_vec_as_ptr: {dbg}"
        );

        // FixedSizeListRepr -> `ll_vec_as_ptr`.
        let hop = dummy_hop();
        hop.rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata");
        let listdef_fixed = ListDef::new(
            Some(bk),
            SomeValue::Char(SomeChar::new(false)),
            false,
            false,
        );
        let s_fixed = SomeValue::List(SomeList::new(listdef_fixed));
        let r_fixed = hop.rtyper.getrepr(&s_fixed).expect("FixedSizeListRepr");
        let v_fixed = Variable::named("fixed");
        v_fixed.set_concretetype(Some(r_fixed.lowleveltype().clone()));
        hop.args_v.borrow_mut().push(Hlvalue::Variable(v_fixed));
        hop.args_s.borrow_mut().push(s_fixed);
        hop.args_r.borrow_mut().push(Some(r_fixed));
        rtype_builtin_nonmoving_raw_ptr_for_resizable_list(&hop, &HashMap::new())
            .expect("FixedSizeListRepr nonmoving_raw_ptr_for_resizable_list");
        let ops = hop.llops.borrow();
        let dbg = format!("{:?}", ops.ops);
        assert!(
            dbg.contains("ll_vec_as_ptr"),
            "FixedSizeListRepr must emit ll_vec_as_ptr: {dbg}"
        );
    }
}
