//! Arguments objects.
//!
//! Line-by-line port of `pypy/interpreter/argument.py:Arguments`.
//! Surface ported: struct + `new` (PyPy `__init__`) + `firstarg` +
//! `_combine_wrapped` + `_jit_few_keywords` + `fixedunpack` +
//! `unpack` + `replace_arguments` + `prepend` + `_match_signature` +
//! `_match_keywords` + `_collect_keyword_args` + `_parse` +
//! `parse_into_scope` + `parse_obj` + `frompacked` + `topacked`.
//!
//! Pyre's legacy `call::call_callable` surface still takes a flat
//! `&[PyObjectRef]`.  Callers that know the keyword layout route
//! through `Arguments::with_kw` before entering the profiled-builtin
//! path; callers with only a flat positional slice use
//! `Arguments::positional_only`.  Both shortcuts now delegate to `new`
//! so the PyPy `__init__` invariant chain runs once.

use pyre_object::{FixedObjectArray, PyObjectRef};
use rustpython_wtf8::{Wtf8, Wtf8Buf};

/// `Arguments._parse`: `scope_w = [None] * scopelen`.
///
/// `rlist.py` `_ll_alloc_and_clear` (`@jit.oopspec("newlist_clear(count)")`).
/// `alloc_frame_locals_array_clear` is that oopspec and returns the
/// `FixedObjectArray` used for `locals_cells_stack_w`, so `_parse` and
/// `parse_into_scope` share the arraydescr. `ll_new_items_array` is the
/// list-items `ItemsBlock` twin and is crate-private to pyre-object.
/// A refused allocation is `allocated_or_raise`: MemoryError is pending
/// and the helper returns null with no host fallback.
pub(crate) fn alloc_scope_array(scopelen: usize) -> Result<*mut FixedObjectArray, crate::PyError> {
    let arr = unsafe { crate::pyframe::alloc_frame_locals_array_clear(scopelen as i64) };
    if pyre_object::gc_hook::gc_alloc_failed_pending() && arr.is_null() {
        Err(crate::runtime_ops::fetch_memory_error())
    } else {
        Ok(arr)
    }
}

/// `descroperation.py get_and_call_function` `list(args_w)`.
///
/// `rlist.py` `_ll_alloc_and_clear` (`@jit.oopspec("newlist_clear(count)")`).
/// `alloc_object_array_young_nonmoving_clear` is that oopspec for a
/// fixed argument list whose holder is not a GC object, so `_parse`'s
/// `scope_w` and a looked-inside n>4 `args_w` share the arraydescr.
/// A refused allocation is `allocated_or_raise`: MemoryError is pending
/// and the helper returns null with no host fallback.
pub fn alloc_args_array(n: usize) -> Result<*mut FixedObjectArray, crate::PyError> {
    let arr =
        unsafe { pyre_object::object_array::alloc_object_array_young_nonmoving_clear(n as i64) };
    if pyre_object::gc_hook::gc_alloc_failed_pending() && arr.is_null() {
        Err(crate::runtime_ops::fetch_memory_error())
    } else {
        Ok(arr)
    }
}

/// The `%T` conversion `oefmt` applies, for the `*args` / `**kwargs` parity
/// messages ("Value after * must be an iterable, not %T" /
/// "Value after ** must be a mapping, not %T", no function-name prefix;
/// `_Py_Check_ArgsIterable` / `_PyEval_FormatKwargsError`) and for `text_w`'s
/// non-string TypeError ("expected str, got %T object"). Duplicate-keyword
/// and non-string-keyword text still uses `raise_type_error` /
/// `object_functionstr`.
use crate::error::{ArgErrClass, FmtArg, type_name_of};

/// `raise_type_error!(w_function, "msg", args)`.
///
/// `@specialize.arg(2)` makes `msg` a per-call-site constant, so
/// `"%s " + msg` folds per specialization. Both format strings are
/// `&'static str` known at the call site: `valuefmt` and
/// `concat!("%s ", valuefmt)`.
#[macro_export]
macro_rules! raise_type_error {
    ($w_function:expr, $valuefmt:literal, $args:expr $(,)?) => {
        $crate::argument::raise_type_error($w_function, $valuefmt, concat!("%s ", $valuefmt), $args)
    };
}

/// `argument.py` `raise_type_error`.
///
/// ```python
/// @specialize.arg(2)
/// def raise_type_error(space, w_function, msg, *args):
///     if w_function is None:
///         raise oefmt(space.w_TypeError, msg, *args)
///     msg = "%s " + msg
///     raise oefmt(space.w_TypeError, msg, space.object_functionstr(w_function), *args)
/// ```
///
/// A null `w_function` builds `oefmt(TypeError, valuefmt, args)`.
/// Otherwise the prefixed format is the per-call-site constant
/// (`@specialize.arg(2)`), and the first argument is
/// `object_functionstr(w_function)`. An error from that lookup is the
/// raised error.
///
/// The body is traced, as `argument.py` `raise_type_error` is (only
/// `@specialize.arg(2)`). `object_functionstr` runs eagerly, as the
/// argument of `oefmt` in `argument.py`. `crate::error::oefmt` still
/// formats at construction, where `OpErrFmt._compute_value` formats at
/// display (pre-existing `oefmt` difference).
pub fn raise_type_error(
    w_function: PyObjectRef,
    valuefmt: &'static str,
    prefixed_valuefmt: &'static str,
    args: &[FmtArg<'_>],
) -> crate::PyError {
    if w_function.is_null() {
        return type_error_oefmt(valuefmt, args);
    }
    // `object_functionstr` runs Python and can collect. The callable and
    // every `%R`/`%S`/`%T`/`%N` operand are caller-owned words; publish the
    // whole set before the first normalize and hand `oefmt` the slots' words.
    let mut objs = Vec::new();
    for arg in args {
        if let FmtArg::Obj(obj) = arg {
            objs.push(*obj);
        }
    }
    let roots = pyre_object::gc_roots::push_roots();
    let fn_slot = roots.publish(&[w_function]);
    let objs_base = roots.publish(&objs);
    roots.normalize(fn_slot, 1 + objs.len());
    match crate::baseobjspace::object_functionstr(roots.get(fn_slot)) {
        Ok(prefix) => {
            let mut fmt_args = Vec::with_capacity(1 + args.len());
            fmt_args.push(FmtArg::Bytes(prefix.as_bytes()));
            let mut obj_i = 0;
            for arg in args {
                match *arg {
                    FmtArg::Obj(_) => {
                        fmt_args.push(FmtArg::Obj(roots.get(objs_base + obj_i)));
                        obj_i += 1;
                    }
                    other => fmt_args.push(other),
                }
            }
            type_error_oefmt(prefixed_valuefmt, &fmt_args)
        }
        Err(err) => err,
    }
}

/// `oefmt(space.w_TypeError, "... %T ...", w_obj)`: the deferred `OpErrFmt`,
/// called through `majit_macros::split_valuefmt!`. The operand is an object
/// for `%T` and a `STR` for `%s`, as in [`crate::error::oefmt_one`].
pub(crate) fn type_error_oefmt_single_t(
    fmt_x0: pyre_object::gc_hook::GCREF,
    fmt_code: u8,
    xstring0: &'static str,
    xstring1: &'static str,
) -> crate::PyError {
    crate::error::oefmt_one(
        crate::PyErrorKind::TypeError,
        w_type_error(),
        fmt_x0,
        fmt_code,
        xstring0,
        xstring1,
    )
}

/// `space.w_TypeError`, null before the exception classes are registered.
fn w_type_error() -> PyObjectRef {
    pyre_object::interp_exceptions::lookup_exc_class_for_kind(
        pyre_object::interp_exceptions::ExcKind::TypeError,
    )
}

/// `oefmt` of the TypeError class. Before the exception classes are registered
/// the class is null and `oefmt` reports `RuntimeError`; the carrier stays
/// `TypeError`.
fn type_error_oefmt(valuefmt: &'static str, args: &[FmtArg<'_>]) -> crate::PyError {
    let w_type = w_type_error();
    let mut err = crate::error::oefmt(w_type, valuefmt, args);
    if w_type.is_null() {
        err.set_kind(crate::PyErrorKind::TypeError);
    }
    err
}

/// pypy/interpreter/argument.py `contains_w_names`.
///
/// ```python
/// def contains_w_names(w_key, keys_w):
///     for w_other in keys_w:
///         if w_other.eq_w(w_key):
///             return True
///     return False
/// ```
///
/// PyPy: `w_other.eq_w(w_key)` is the typed unicode method
/// `pypy/objspace/std/unicodeobject.py`:
///
/// ```python
/// def eq_w(self, w_other):
///     # shortcut for UnicodeDictStrategy
///     assert isinstance(w_other, W_UnicodeObject)
///     return self._utf8 == w_other._utf8
/// ```
///
/// Both arms in `argument.py` only feed string keys into this helper
/// (`_do_combine_starstarargs_wrapped` stamps `assert isinstance(w_key,
/// space.UnicodeObjectCls)` after `text_w`, and `keyword_names_w` is a
/// parallel string-typed list), so the typed dispatch reduces to byte
/// equality of the underlying utf8.
///
/// The identity test is the cheap shortcut PyPy gets from interned-string
/// identity. The typed fallback routes through `W_UnicodeObject.eq_w`; using
/// generic `space.eq_w` here would invoke Python-level `__eq__` on hand-built
/// Arguments and silently drift. Neither test allocates, so a caller's slice
/// stays valid across the call.
pub fn contains_w_names(w_key: PyObjectRef, keys_w: &[PyObjectRef]) -> bool {
    for i in 0..keys_w.len() {
        let w_other = keys_w[i];
        if w_other == w_key {
            return true;
        }
        unsafe {
            if pyre_object::is_str(w_other)
                && pyre_object::is_str(w_key)
                && pyre_object::w_str_eq_w(w_other, w_key)
            {
                return true;
            }
        }
    }
    false
}

/// pypy/interpreter/argument.py `_check_not_duplicate_kwargs`.
///
/// ```python
/// def _check_not_duplicate_kwargs(space, existingkeywords_w, keyword_names_w, keywords_w, w_function):
///     # looks quadratic, but the JIT should remove all of it nicely.
///     # Also, all the lists should be small
///     for w_key in keyword_names_w:
///         if contains_w_names(w_key, existingkeywords_w):
///             raise_type_error(space, w_function,
///                         "got multiple values for keyword argument '%S'",
///                         w_key)
/// ```
///
/// `keywords_w` is the parallel value list, kept in the signature for
/// upstream parity but unused in the duplicate check (only the names
/// matter).
///
/// `@jit.look_inside_iff(lambda ...:
///     jit.isconstant(len(keyword_names_w) and
///     jit.isconstant(existingkeywords_w)))`.
fn check_not_duplicate_kwargs_iff(
    existingkeywords_w: &[PyObjectRef],
    keyword_names_w: &[PyObjectRef],
    _keywords_w: &[PyObjectRef],
    _w_function: PyObjectRef,
) -> bool {
    let names_and_existing =
        keyword_names_w.len() != 0 && majit_rlib::jit::isconstant(existingkeywords_w);
    majit_rlib::jit::isconstant(&names_and_existing)
}

#[majit_macros::look_inside_iff(check_not_duplicate_kwargs_iff)]
pub fn check_not_duplicate_kwargs(
    existingkeywords_w: &[PyObjectRef],
    keyword_names_w: &[PyObjectRef],
    _keywords_w: &[PyObjectRef],
    w_function: PyObjectRef,
) -> Result<(), crate::PyError> {
    // argument.py `_check_not_duplicate_kwargs`: the `for w_key in
    // keyword_names_w` / `contains_w_names` loop lives on the
    // `unroll_safe` original (`look_inside_iff`).
    for i in 0..keyword_names_w.len() {
        let w_key = keyword_names_w[i];
        if contains_w_names(w_key, existingkeywords_w) {
            return Err(raise_type_error!(
                w_function,
                "got multiple values for keyword argument '%S'",
                &[FmtArg::Obj(w_key)],
            ));
        }
    }
    Ok(())
}

/// pypy/interpreter/argument.py `_do_combine_starstarargs_wrapped`.
///
/// ```python
/// def _do_combine_starstarargs_wrapped(space, keys_w, w_starstararg, keyword_names_w,
///         keywords_w, existingkeywords_w, is_dict, w_function):
///     i = 0
///     seen = {}
///     for w_key in keys_w:
///         try:
///             key = space.text_w(w_key)
///         except OperationError as e:
///             if e.match(space, space.w_TypeError):
///                 raise_type_error(space, w_function,
///                             "keywords must be strings, not '%T'",
///                             w_key)
///             raise
///         else:
///             if ((existingkeywords_w and
///                  contains_w_names(w_key, existingkeywords_w)) or
///                 key in seen
///             ):
///                 raise_type_error(space, w_function,
///                             "got multiple values for keyword argument '%S'",
///                             w_key)
///         seen[key] = None
///         assert isinstance(w_key, space.UnicodeObjectCls)
///         keyword_names_w[i] = w_key
///         if is_dict:
///             # issue 2435: bug-to-bug compatibility with cpython.
///             from pypy.objspace.descroperation import dict_getitem
///             w_descr = dict_getitem(space)
///             w_value = space.get_and_call_function(w_descr, w_starstararg, w_key)
///         else:
///             w_value = space.getitem(w_starstararg, w_key)
///         keywords_w[i] = w_value
///         i += 1
/// ```
///
/// `_do_combine_starstarargs_wrapped` — when `values_w` is `Some` (an exact
/// `dict`, or a `dict` subclass whose `__iter__` is still `dict.__iter__`),
/// the value for key `i` is `values_w[i]` from the caller's one walk of the
/// entries. The seen-set still records `text_w` (`key in seen`). When
/// `values_w` is `None`, the value is `space.getitem`, so a mapping's
/// `__getitem__` override runs.
///
/// `keyword_names_w` / `keywords_w` are the caller's two output lists
/// (`[None] * len(keys_w)` in `_combine_starstarargs_wrapped`), passed as
/// shadow-stack base indices of GC-visible ranges the caller reserved.
pub fn do_combine_starstarargs_wrapped(
    keys_w: &[PyObjectRef],
    w_starstararg: PyObjectRef,
    keyword_names_w: usize,
    keywords_w: usize,
    existingkeywords_w: Option<&[PyObjectRef]>,
    values_w: Option<&[PyObjectRef]>,
    w_function: PyObjectRef,
) -> Result<(), crate::PyError> {
    // The per-key value lookup below runs `__getitem__` when `values_w` is
    // None, so every turn is a collection point.
    // `gctransform/framework.py push_roots` stores every live GCREF before
    // that call; `pop_roots` / `expand_pop_roots` writes each one back.
    // `argument.py _do_combine_starstarargs_wrapped` writes
    // `keyword_names_w[i] = w_key` / `keywords_w[i] = w_value` into GC lists
    // the caller allocated and owns. Those lists are the two shadow-stack
    // ranges whose bases are `keyword_names_w` / `keywords_w`; this helper
    // fills slot `i` of each during the iteration and returns None. A stack
    // `RDict` is not a GC object; `entries_gc_ptr` / `indexes` are published
    // there and restored before each use (`RDict::entries_gc_ptr`).
    let _roots = pyre_object::gc_roots::push_roots();
    let existing_len = existingkeywords_w.map_or(0, |existing| existing.len());
    let n = keys_w.len();
    let has_values = values_w.is_some();
    let values_slice = values_w.unwrap_or(&[]);
    debug_assert!(!has_values || values_slice.len() == n);
    let root_base = pyre_object::gc_roots::publish_roots(&[w_starstararg, w_function]);
    let existing_base = pyre_object::gc_roots::publish_roots(existingkeywords_w.unwrap_or(&[]));
    let keys_base = pyre_object::gc_roots::publish_roots(keys_w);
    let values_base = pyre_object::gc_roots::publish_roots(values_slice);
    let seen_entries_slot = pyre_object::gc_roots::publish_roots(&[pyre_object::PY_NULL]);
    let seen_indexes_slot = pyre_object::gc_roots::publish_roots(&[pyre_object::PY_NULL]);
    pyre_object::gc_roots::normalize_roots(
        root_base,
        2 + existing_len + n + values_slice.len() + 2,
    );
    // `_do_combine_starstarargs_wrapped` `seen = {}` — RPython `{}` is
    // `SomeDict` of `text_w` (`_utf8`) → `None`. `StrKey` is that STR
    // (`celldict.py`); `contains_key` / `insert` are `key in seen` /
    // `seen[key] = None` (`ll_dict_contains` / `ll_dict_setitem`).
    let mut seen: pyre_object::rordereddict::RDict<
        pyre_object::celldict::StrKey,
        (),
        pyre_object::dictmultiobject::StrKeyBuildHasher,
    > = pyre_object::rordereddict::RDict::new();
    pyre_object::gc_roots::shadow_stack_set(seen_entries_slot, seen.entries_gc_ptr());
    seen.reload_indexes_root(seen_indexes_slot);
    let w_starstararg = || pyre_object::gc_roots::shadow_stack_get(root_base);
    let w_function = || pyre_object::gc_roots::shadow_stack_get(root_base + 1);
    let mut existing_now = vec![pyre_object::PY_NULL; existing_len];
    for i in 0..n {
        let w_key = pyre_object::gc_roots::shadow_stack_get(keys_base + i);
        // argument.py — `key = space.text_w(w_key)`; raise TypeError
        // if w_key is not a string.  `_PyStack_UnpackDict` reports this
        // without the callable's qualname or the offending key's type, where
        // argument.py formats `"keywords must be strings, not '%T'"`
        // through `raise_type_error`.
        if unsafe { !pyre_object::is_str(w_key) } {
            return Err(crate::PyError::type_error("keywords must be strings"));
        }
        // `space.text_w` preserves lone surrogates as WTF-8 bytes; the
        // copy can collect. `%S` formats the live key object, so this
        // buffer is only the collection point `argument.py` `text_w`
        // performs before `key in seen`.
        let _key = unsafe { pyre_object::w_str_get_wtf8(w_key).to_owned() };
        // `text_w` copies into an owned buffer and can collect.
        // `shadowstack.py` `expand_pop_roots` restores before the next use.
        let w_key = pyre_object::gc_roots::shadow_stack_get(keys_base + i);
        // `_do_combine_starstarargs_wrapped` — duplicate check against
        // existing kwargs + already-seen names in this iteration.
        let already_in_existing = existing_len != 0 && {
            pyre_object::gc_roots::shadow_stack_copy_range(existing_base, &mut existing_now);
            contains_w_names(w_key, &existing_now)
        };
        let seen_key = pyre_object::celldict::StrKey(unsafe {
            pyre_object::unicodeobject::w_str_storage(w_key)
        });
        seen.restore_from_roots(seen_entries_slot, seen_indexes_slot);
        if already_in_existing || seen.contains_key(&seen_key) {
            return Err(raise_type_error!(
                w_function(),
                "got multiple values for keyword argument '%S'",
                &[FmtArg::Obj(w_key)],
            ));
        }
        // `seen[key] = None` before the value lookup.
        seen.insert(seen_key, ());
        pyre_object::gc_roots::shadow_stack_set(seen_entries_slot, seen.entries_gc_ptr());
        seen.reload_indexes_root(seen_indexes_slot);
        // `seen.insert` can collect; the key is read back from its slot.
        let w_key = pyre_object::gc_roots::shadow_stack_get(keys_base + i);
        // argument.py — `keyword_names_w[i] = w_key`.
        pyre_object::gc_roots::shadow_stack_set(keyword_names_w + i, w_key);
        // argument.py — `space.getitem` when `values_w` is None. A str subclass
        // is probed as `w_key`; the WTF-8 `seen` key is the wrong probe.
        let w_value = if has_values {
            pyre_object::gc_roots::shadow_stack_get(values_base + i)
        } else {
            crate::baseobjspace::getitem(w_starstararg(), w_key)?
        };
        // argument.py — `keywords_w[i] = w_value`.
        pyre_object::gc_roots::shadow_stack_set(keywords_w + i, w_value);
    }
    Ok(())
}

/// pypy/interpreter/argument.py `_combine_starargs_wrapped`.
///
/// ```python
/// def _combine_starargs_wrapped(self, w_stararg, w_function=None):
///     # unpack the * arguments
///     space = self.space
///     try:
///         args_w = space.fixedview(w_stararg)
///     except OperationError as e:
///         if (e.match(space, space.w_TypeError) and
///                 not space.is_iterable(w_stararg)):
///             raise_type_error(space, w_function,
///                         "argument after * must be an iterable, not %T",
///                         w_stararg)
///         raise
///     self.arguments_w = self.arguments_w + args_w
/// ```
///
/// Operates on a borrowed `&mut Vec<PyObjectRef>` so the
/// `Arguments::_combine_wrapped` constructor flow can extend the
/// owned `self.arguments_w` Vec in place.
pub fn combine_starargs_wrapped(
    arguments_w: &mut Vec<PyObjectRef>,
    w_stararg: PyObjectRef,
    w_function: PyObjectRef,
) -> Result<(), crate::PyError> {
    // `fixedview` iterates the star argument, which runs Python — a generator
    // body or a subtype `__iter__`.  The words the caller already put in
    // `arguments_w` and these by-value parameters are native copies no root
    // walker updates, so they are published before the unpack and read back
    // after it.
    let _roots = pyre_object::gc_roots::push_roots();
    let args_base = pyre_object::gc_roots::publish_roots(&arguments_w[..]);
    let star_slot = pyre_object::gc_roots::publish_roots(&[w_stararg, w_function]);
    pyre_object::gc_roots::normalize_roots(args_base, arguments_w.len() + 2);
    match crate::baseobjspace::fixedview(pyre_object::gc_roots::shadow_stack_get(star_slot), -1) {
        Ok(args_w) => {
            pyre_object::gc_roots::shadow_stack_copy_range(args_base, &mut arguments_w[..]);
            // argument.py — `self.arguments_w = self.arguments_w + args_w`.
            arguments_w.extend(args_w);
            Ok(())
        }
        Err(mut e) => {
            // [3.15-spec] `_Py_Check_ArgsIterable` formats
            // "Value after * must be an iterable, not %.200s" with no
            // `object_functionstr` prefix. `raise_type_error` in
            // `argument.py` prefixes `"%s " + msg`. Evidence:
            // `lib-python/3/test/pickletester.py` `test_bad_newobj_ex_args`.
            // `raise_type_error` has `@specialize.arg(2)` and no `@jit.*`.
            let err_slot = e.pin(&_roots);
            if e.kind == crate::PyErrorKind::TypeError
                && !crate::baseobjspace::is_iterable(pyre_object::gc_roots::shadow_stack_get(
                    star_slot,
                ))
            {
                e.reload(&_roots, err_slot);
                Err(majit_macros::split_valuefmt!(
                    type_error_oefmt_single_t(),
                    "Value after * must be an iterable, not %T",
                    pyre_object::gc_roots::shadow_stack_get(star_slot)
                        as pyre_object::gc_hook::GCREF,
                ))
            } else {
                e.reload(&_roots, err_slot);
                Err(e)
            }
        }
    }
}

/// pypy/interpreter/argument.py `_combine_starstarargs_wrapped`.
///
/// ```python
/// def _combine_starstarargs_wrapped(self, w_starstararg, w_function=None):
///     # unpack the ** arguments
///     space = self.space
///     keyword_names_w, values_w = space.view_as_kwargs(w_starstararg)
///     if keyword_names_w is not None: # this path also taken for empty dicts
///         if self.keyword_names_w is None:
///             self.keyword_names_w = keyword_names_w
///             self.keywords_w = values_w
///         else:
///             _check_not_duplicate_kwargs(
///                 self.space, self.keyword_names_w, keyword_names_w, values_w,
///                 w_function)
///             self.keyword_names_w = self.keyword_names_w + keyword_names_w
///             self.keywords_w = self.keywords_w + values_w
///         return
///     is_dict = False
///     if space.isinstance_w(w_starstararg, space.w_dict):
///         w_st_iter = space.newtext("__iter__")
///         is_dict = space.is_w(
///                 space.findattr(space.type(w_starstararg), w_st_iter),
///                 space.findattr(space.w_dict, w_st_iter))
///         keys_w = space.unpackiterable(w_starstararg)
///     else:
///         try:
///             w_keys = space.call_method(w_starstararg, "keys")
///         except OperationError as e:
///             if e.match(space, space.w_AttributeError):
///                 raise_type_error(space, w_function,
///                             "argument after ** must be a mapping, not %T",
///                             w_starstararg)
///             raise
///         keys_w = space.unpackiterable(w_keys)
///     keywords_w = [None] * len(keys_w)
///     keyword_names_w = [None] * len(keys_w)
///     _do_combine_starstarargs_wrapped(...)
///     ...merge into self.keyword_names_w / self.keywords_w...
/// ```
///
/// `baseobjspace::view_as_kwargs` supplies a direct names-and-values view for
/// exact dicts whose keys are all strings. Other mappings use the `keys()` and
/// item-lookup path below, preserving mapping overrides and their exceptions.
pub fn combine_starstarargs_wrapped(
    keyword_names_out: &mut Vec<PyObjectRef>,
    keywords_out: &mut Vec<PyObjectRef>,
    w_starstararg: PyObjectRef,
    w_function: PyObjectRef,
) -> Result<(), crate::PyError> {
    // Deriving the key list reaches `__getattribute__` and the mapping's own
    // `keys()`, both of which run Python, and `w_starstararg` is read again
    // afterwards to fetch each value.  Publish the mapping and the callable so
    // that later read is of the live object, not the address they had on entry.
    let _roots = pyre_object::gc_roots::push_roots();
    let root_base = pyre_object::gc_roots::publish_roots(&[w_starstararg, w_function]);
    let names_base = pyre_object::gc_roots::publish_roots(&keyword_names_out[..]);
    let values_base = pyre_object::gc_roots::publish_roots(&keywords_out[..]);
    pyre_object::gc_roots::normalize_roots(
        root_base,
        2 + keyword_names_out.len() + keywords_out.len(),
    );
    // argument.py:109 — fast path via view_as_kwargs.  Both halves of
    // the tuple are `Option`; PyPy's base default is `(None, None)`
    // while the kwargsdict-aware override returns `(Some, Some)`.
    let (fast_names, fast_values) =
        crate::baseobjspace::view_as_kwargs(pyre_object::gc_roots::shadow_stack_get(root_base));
    if let Some(names) = fast_names {
        let values = fast_values
            .expect("baseobjspace.py:1159 view_as_kwargs returns matching Some/Some or None/None");
        pyre_object::gc_roots::shadow_stack_copy_range(names_base, &mut keyword_names_out[..]);
        pyre_object::gc_roots::shadow_stack_copy_range(values_base, &mut keywords_out[..]);
        // argument.py:111-119 — merge with optional duplicate check.
        if !keyword_names_out.is_empty() {
            check_not_duplicate_kwargs(
                keyword_names_out,
                &names,
                &values,
                pyre_object::gc_roots::shadow_stack_get(root_base + 1),
            )?;
        }
        keyword_names_out.extend(names);
        keywords_out.extend(values);
        return Ok(());
    }
    // argument.py:121-128 — slow path: derive keys list, dispatch on
    // dict-fast-path vs generic mapping.
    //
    // ```python
    // is_dict = False
    // if space.isinstance_w(w_starstararg, space.w_dict):
    //     w_st_iter = space.newtext("__iter__")
    //     # bug-to-bug compatibility: CPython ignores __getitem__
    //     # overrides in dict subclasses if there is no __iter__
    //     is_dict = space.is_w(
    //             space.findattr(space.type(w_starstararg), w_st_iter),
    //             space.findattr(space.w_dict, w_st_iter))
    // ```
    //
    // The double check (isinstance + `__iter__` identity) ensures a
    // dict subclass that overrides `__iter__` falls through to the
    // generic `__getitem__` path, while subclasses that don't override
    // it use the direct dict-storage bypass.
    let w_dict_type = crate::typedef::gettypeobject(&pyre_object::pyobject::DICT_TYPE);
    // `gettypeobject` returns null before `init_typeobjects()` runs
    // (early bootstrap or unit tests).  Fall back to the exact-type
    // `pyre_object::is_dict` check in that case — pyre has no dict
    // subclass yet, so the answer matches PyPy's
    // `isinstance_w(w_starstararg, w_dict)` for every reachable
    // input.  Once `init_typeobjects` always runs before this code
    // path, the fallback collapses to dead code.
    let is_dict = unsafe {
        let isinst = if w_dict_type.is_null() {
            pyre_object::is_dict(pyre_object::gc_roots::shadow_stack_get(root_base))
        } else {
            crate::baseobjspace::isinstance_w(
                pyre_object::gc_roots::shadow_stack_get(root_base),
                w_dict_type,
            )
        };
        if !isinst {
            false
        } else {
            // `argument.py` — `space.findattr(space.type(...),
            // w_st_iter)`: the `getattr` is issued on the type object
            // itself, going through the metaclass / descriptor lookup
            // chain, so a raising `__getattribute__` on the metaclass
            // surfaces here instead of reading as "no `__iter__`".
            let w_obj_type =
                crate::typedef::r#type(pyre_object::gc_roots::shadow_stack_get(root_base))
                    .map_or(pyre_object::PY_NULL, |p| p.as_ptr());
            let lhs = if w_obj_type.is_null() {
                None
            } else {
                crate::baseobjspace::findattr(w_obj_type, "__iter__")?
            };
            // `findattr` runs `__getattribute__`: the dict type is fetched
            // again and `lhs` is compared by identity after it.
            let mut lhs = lhs.unwrap_or(pyre_object::PY_NULL);
            let mut w_dict_type = crate::typedef::gettypeobject(&pyre_object::pyobject::DICT_TYPE);
            let rhs = if w_dict_type.is_null() {
                None
            } else {
                pyre_object::with_roots!(lhs, w_dict_type =>
                    crate::baseobjspace::findattr(w_dict_type, "__iter__"))?
            };
            // `space.is_w` is pointer identity.
            match (!lhs.is_null(), rhs) {
                (true, Some(b)) => crate::baseobjspace::is_w(lhs, b),
                (false, None) => true,
                _ => false,
            }
        }
    };
    let mut dict_values_w: Vec<PyObjectRef> = Vec::new();
    let keys_w: Vec<PyObjectRef> = if is_dict {
        // [3.15-spec] An exact dict, or a dict subclass that keeps `dict.__iter__`,
        // hands over its entries in one walk and no key is hashed again;
        // `_combine_starstarargs_wrapped` (`argument.py`) unpacks the keys and reads
        // each value back through `dict_getitem`, which runs a str subclass's
        // `__hash__` at the call site.  `_PyStack_UnpackDict` walks the entries.
        // Evidence: `test_functools.TestPartial.test_call_safety_against_reentrant_mutation`.
        // Neither `_combine_starstarargs_wrapped` nor `_do_combine_starstarargs_wrapped`
        // carries a `@jit.*` hint.
        let dict = crate::type_methods::resolve_dict_backing(
            pyre_object::gc_roots::shadow_stack_get(root_base),
        );
        let dict = pyre_object::gc_roots::pin_root(if dict.is_null() {
            pyre_object::gc_roots::shadow_stack_get(root_base)
        } else {
            dict
        });
        let items = unsafe { pyre_object::w_dict_items(dict) };
        let mut keys_w = Vec::with_capacity(items.len());
        dict_values_w.reserve(items.len());
        for (k, v) in items {
            keys_w.push(k);
            dict_values_w.push(v);
        }
        keys_w
    } else {
        // argument.py:131-138 — the `try` covers the whole
        // `space.call_method(w_starstararg, "keys")`, so an
        // AttributeError raised either while finding `keys` OR inside
        // the keys() call is converted to the mapping TypeError below.
        let w_keys_meth = match crate::baseobjspace::getattr_str(
            pyre_object::gc_roots::shadow_stack_get(root_base),
            "keys",
        ) {
            Ok(m) => m,
            Err(e) if e.kind == crate::PyErrorKind::AttributeError => {
                // [3.15-spec] `_PyEval_FormatKwargsError` formats
                // "Value after ** must be a mapping, not %T" with no
                // function-name prefix. `raise_type_error` in
                // `argument.py` prefixes `"%s " + msg`. Evidence:
                // `lib-python/3/test/pickletester.py` `test_bad_newobj_ex_args`.
                return Err(majit_macros::split_valuefmt!(
                    type_error_oefmt_single_t(),
                    "Value after ** must be a mapping, not %T",
                    pyre_object::gc_roots::shadow_stack_get(root_base)
                        as pyre_object::gc_hook::GCREF,
                ));
            }
            Err(e) => return Err(e),
        };
        let w_keys = match crate::call::call_function_impl_result(w_keys_meth, &[]) {
            Ok(w) => w,
            Err(e) if e.kind == crate::PyErrorKind::AttributeError => {
                return Err(majit_macros::split_valuefmt!(
                    type_error_oefmt_single_t(),
                    "Value after ** must be a mapping, not %T",
                    pyre_object::gc_roots::shadow_stack_get(root_base)
                        as pyre_object::gc_hook::GCREF,
                ));
            }
            Err(e) => return Err(e),
        };
        crate::baseobjspace::unpackiterable(w_keys, -1)?
    };
    // argument.py:140-144 — the caller allocates both output lists
    // (`keywords_w = [None] * len(keys_w)`, `keyword_names_w = [None] * len(keys_w)`)
    // as GC-visible storage it owns, then `_do_combine_starstarargs_wrapped`
    // fills them in place and returns None. Interpreter-level argument lists
    // are `Vec<PyObjectRef>` plus shadow-stack slots, so the two buffers are
    // contiguous ranges of nulls reserved inside this `push_roots` scope
    // (`gctransform/framework.py push_roots` / `pop_roots`) and passed as
    // base indices.
    pyre_object::gc_roots::shadow_stack_copy_range(names_base, &mut keyword_names_out[..]);
    pyre_object::gc_roots::shadow_stack_copy_range(values_base, &mut keywords_out[..]);
    let existing: Option<&[PyObjectRef]> = if keyword_names_out.is_empty() {
        None
    } else {
        Some(keyword_names_out.as_slice())
    };
    let n = keys_w.len();
    let nulls = vec![pyre_object::PY_NULL; n];
    let keywords_w = pyre_object::gc_roots::publish_roots(&nulls);
    let keyword_names_w = pyre_object::gc_roots::publish_roots(&nulls);
    do_combine_starstarargs_wrapped(
        &keys_w,
        pyre_object::gc_roots::shadow_stack_get(root_base),
        keyword_names_w,
        keywords_w,
        existing,
        if is_dict { Some(&dict_values_w) } else { None },
        pyre_object::gc_roots::shadow_stack_get(root_base + 1),
    )?;
    // argument.py:145-150 — merge into the running output buffers.
    pyre_object::gc_roots::shadow_stack_copy_range(names_base, &mut keyword_names_out[..]);
    pyre_object::gc_roots::shadow_stack_copy_range(values_base, &mut keywords_out[..]);
    let mut names_add = vec![pyre_object::PY_NULL; n];
    let mut values_add = vec![pyre_object::PY_NULL; n];
    pyre_object::gc_roots::shadow_stack_copy_range(keyword_names_w, &mut names_add);
    pyre_object::gc_roots::shadow_stack_copy_range(keywords_w, &mut values_add);
    keyword_names_out.extend(names_add);
    keywords_out.extend(values_add);
    Ok(())
}

/// `pypy/interpreter/argument.py class Arguments`.
///
/// PyPy fields (argument.py:34-53):
/// ```text
/// self.space            -- always available; pyre passes context implicitly
/// self.arguments_w      -- list[w_obj]
/// self.keyword_names_w  -- list[w_text] or None
/// self.keywords_w       -- list[w_obj]   or None
/// self._jit_few_keywords -- bool, JIT unroll hint (argument.py:50)
/// self.methodcall       -- bool flag (argument.py:53)
/// ```
///
/// `w_stararg`, `w_starstararg`, `w_function` are constructor inputs
/// that PyPy's `_combine_wrapped` (argument.py) expands into
/// `arguments_w` / `keyword_names_w` / `keywords_w` at construction
/// time.  They are NOT stored as instance state in PyPy — only their
/// expanded form is.
///
/// Owns its `arguments_w` / `keyword_names_w` / `keywords_w` Vec
/// storage line-by-line with PyPy: `__init__` assigns `self.arguments_w =
/// args_w` (a list), and `_combine_starargs_wrapped` /
/// `_combine_starstarargs_wrapped` mutate the list via `+= args_w`.
/// Pyre's earlier borrowed-slice shape forced star expansion to
/// happen at the call site (because the slice could not grow);
/// owning the Vec lets `_combine_wrapped` invoke
/// `combine_starargs_wrapped` / `combine_starstarargs_wrapped`
/// in-place, matching the upstream constructor flow.
///
/// Representation debt: PyPy's `Arguments.__init__` keeps references to
/// fixed-size RPython lists. This port still uses owned native Vec headers;
/// `new` consumes the caller's lists, while slice-based convenience wrappers
/// clone them. Convergence requires the shared fixed-size GC-list representation
/// selected by `make_sure_not_resized`, including aliasing and moving-GC roots.
pub struct Arguments {
    /// argument.py:36 `self.arguments_w = args_w`.
    pub arguments_w: Vec<PyObjectRef>,
    /// argument.py:38 `self.keyword_names_w = keyword_names_w` (`None` allowed).
    /// `_match_signature` indexes the `make_sure_not_resized` GcArray twins,
    /// not this Option, so a present-but-empty list stays distinct from None
    /// (`_jit_few_keywords` / `_combine_starstarargs_wrapped`).
    pub keyword_names_w: Option<Vec<PyObjectRef>>,
    /// argument.py:39 `self.keywords_w = keywords_w` (`None` allowed,
    /// must be parallel to `keyword_names_w` when present —
    /// argument.py `assert len(keywords_w) == len(keyword_names_w)`).
    pub keywords_w: Option<Vec<PyObjectRef>>,
    /// argument.py `__init__`: `self._jit_few_keywords = self.keyword_names_w
    /// is None or jit.isconstant(len(self.keyword_names_w))`.
    /// `unpack` reads it through `look_inside_iff`; `_match_keywords` /
    /// `_collect_keyword_args` take the same flag as `jiton` upstream.
    pub jit_few_keywords: bool,
    /// argument.py `self.methodcall = methodcall`.  Default `false`
    /// for the `positional_only` / `with_kw` shortcuts;
    /// `pyframe.py make_arguments` stores the CALL methodcall flag here
    /// so `_match_signature` can raise `ArgErrTooManyMethod`.
    pub methodcall: bool,
    /// `make_sure_not_resized(self.arguments_w)`: `_match_signature` indexes
    /// a `Ptr(GcArray(PyObjectRef))` (`GETFIELD` + `getarrayitem_gc`).
    pub arguments_w_gc: *mut pyre_object::FixedObjectArray,
    /// `make_sure_not_resized(self.keyword_names_w)` twin of `arguments_w_gc`.
    pub keyword_names_w_gc: *mut pyre_object::FixedObjectArray,
    /// `make_sure_not_resized(self.keywords_w)` twin of `arguments_w_gc`.
    pub keywords_w_gc: *mut pyre_object::FixedObjectArray,
}

/// Reload a pinned `make_sure_not_resized` twin from its shadow-stack slot.
/// `publish_roots` publishes the pointer; a collecting call
/// forwards the slot in place (`framework.py pop_roots`).
/// Always inlined so the caller is not a param_slots callee of this get
/// (`copy_shadow_range_to_vec`).
#[inline(always)]
fn gcarray_from_slot(slot: usize) -> *mut pyre_object::FixedObjectArray {
    pyre_object::gc_roots::shadow_stack_get(slot) as *mut pyre_object::FixedObjectArray
}

/// Expanded at each `_match_signature` site so the Gets stay in that
/// body. A helper that takes slot indices is ParamSlots and refuses
/// erase (`copy_shadow_range_to_vec`).
macro_rules! reload_gc_twins {
    ($args_slot:expr, $names_slot:expr, $keywords_slot:expr) => {
        (
            pyre_object::gc_roots::shadow_stack_get($args_slot)
                as *mut pyre_object::FixedObjectArray,
            pyre_object::gc_roots::shadow_stack_get($names_slot)
                as *mut pyre_object::FixedObjectArray,
            pyre_object::gc_roots::shadow_stack_get($keywords_slot)
                as *mut pyre_object::FixedObjectArray,
        )
    };
}

/// `setarrayitem` into the `_parse` / `parse_into_scope` `scope_w` array.
/// Reload from the root after every collecting call (`framework.py` `pop_roots`).
macro_rules! scope_store {
    ($scope_slot:expr, $index:expr, $value:expr) => {{
        let arr = pyre_object::gc_roots::shadow_stack_get($scope_slot)
            as *mut pyre_object::FixedObjectArray;
        unsafe { (*arr).set_ref($index, $value) };
    }};
}

/// `getarrayitem` of the `_parse` / `parse_into_scope` `scope_w` array.
///
/// `rlist.py` `ll_fixed_getitem_fast` / `UnwrapSpec_EmitRun.scopenext`
/// (`scope_w[n]`). Expanded at the load site so the Get stays in that
/// body (`reload_gc_twins`).
macro_rules! scope_load {
    ($scope_slot:expr, $index:expr) => {{
        let arr = pyre_object::gc_roots::shadow_stack_get($scope_slot)
            as *mut pyre_object::FixedObjectArray;
        unsafe { (*arr).as_slice()[$index] }
    }};
}
pub(crate) use scope_load;

/// `make_sure_not_resized` list stored as a raw pointer on this non-GC
/// `Arguments` struct. Empty is PyPy's `None` / `_ll_prebuilt_empty_array`.
/// Non-empty is `malloc_varsize` (`GcArray(OBJECTPTR)`), born young and
/// non-moving so the pointer stays valid across a later collection — a
/// moving nursery twin would leave a forwarded stub in the field.
/// `malloc_varsize` does not ask `threshold_reached`. A refused malloc
/// returns null with MemoryError pending. The items are the `n` published root
/// slots starting at `base`.
fn freeze_one_gc_array(base: usize, n: usize) -> *mut pyre_object::FixedObjectArray {
    if n == 0 {
        pyre_object::object_array::prebuilt_empty_object_array()
    } else {
        unsafe { pyre_object::object_array::alloc_mro_block_young_nonmoving_gc(base, n) }
    }
}

/// argument.py `unpack`: `@jit.look_inside_iff(lambda self: self._jit_few_keywords)`.
fn unpack_iff(arguments: &Arguments) -> bool {
    arguments.jit_few_keywords
}

impl Arguments {
    /// pypy/interpreter/argument.py `__init__` (full port).
    ///
    /// ```python
    /// def __init__(self, space, args_w, keyword_names_w=None,
    ///              keywords_w=None, w_stararg=None, w_starstararg=None,
    ///              methodcall=False, w_function=None):
    ///     self.space = space
    ///     assert isinstance(args_w, list)
    ///     self.arguments_w = args_w
    ///     self.keyword_names_w = keyword_names_w
    ///     self.keywords_w = keywords_w
    ///     if keyword_names_w is not None:
    ///         assert keywords_w is not None
    ///         assert len(keywords_w) == len(keyword_names_w)
    ///         make_sure_not_resized(self.keyword_names_w)
    ///         make_sure_not_resized(self.keywords_w)
    ///     make_sure_not_resized(self.arguments_w)
    ///     self._combine_wrapped(w_stararg, w_starstararg, w_function)
    ///     self._jit_few_keywords = self.keyword_names_w is None or jit.isconstant(len(self.keyword_names_w))
    ///     self.methodcall = methodcall
    /// ```
    ///
    /// `_jit_few_keywords` is a JIT-time elidability hint —
    /// `jit.isconstant(...)` is true when the trace recorder sees a
    /// fixed length.  `unpack`'s `look_inside_iff` reads that field.
    ///
    /// `space` is implicit in pyre (carried by call sites).
    /// `_combine_wrapped(w_stararg, w_starstararg, w_function)` runs
    /// the star expansion in-place against the owned list storage so that
    /// `Arguments::new(.., w_stararg=Some(w), ..)`
    /// behaves like PyPy's `Arguments(space, args_w, ..., w_stararg=w)`
    /// constructor (the helpers it depends on — `space.fixedview`,
    /// `space.view_as_kwargs`, `space.unpackiterable`,
    /// `space.is_iterable`, `space.call_method` — landed in
    /// Pre-B.1/Pre-B.2/Pre-B.3).  Returns a `PyError` propagated from
    /// the helpers when the star expansion fails (e.g. non-iterable
    /// `*` arg).
    pub fn new(
        mut args_w: Vec<PyObjectRef>,
        keyword_names_w: Option<Vec<PyObjectRef>>,
        keywords_w: Option<Vec<PyObjectRef>>,
        w_stararg: Option<PyObjectRef>,
        w_starstararg: Option<PyObjectRef>,
        methodcall: bool,
        w_function: Option<PyObjectRef>,
    ) -> Result<Self, crate::PyError> {
        // argument.py:40-44 — keyword_names_w / keywords_w invariant.
        if let (Some(names), Some(values)) = (&keyword_names_w, &keywords_w) {
            debug_assert_eq!(names.len(), values.len());
        } else {
            debug_assert!(
                keyword_names_w.is_none() && keywords_w.is_none(),
                "keyword_names_w and keywords_w must agree on Some/None"
            );
        }
        let n_args = args_w.len();
        let names_is_some = keyword_names_w.is_some();
        let jit_few_keywords = match &keyword_names_w {
            None => true,
            Some(names) => majit_rlib::jit::isconstant(&names.len()),
        };
        // argument.py `Arguments.__init__` stores its lists directly. The
        // words of an owned Vec are not roots, and a trace may allocate the
        // struct only where it escapes, after the Vecs are filled. Publish
        // them as one run (`shadowstack.py` `push_roots`) and fill the empty
        // struct from the slots.
        let _roots = pyre_object::gc_roots::push_roots();
        if let Some(names) = &keyword_names_w {
            args_w.extend_from_slice(names);
        }
        let n_kw = args_w.len() - n_args;
        if let Some(values) = &keywords_w {
            args_w.extend_from_slice(values);
        }
        let args_base = pyre_object::gc_roots::publish_roots(&args_w);
        let star_base = args_base + args_w.len();
        let has_star = w_stararg.is_some() || w_starstararg.is_some();
        if has_star {
            let _ = pyre_object::gc_roots::publish_roots(&[
                w_stararg.unwrap_or(pyre_object::PY_NULL),
                w_starstararg.unwrap_or(pyre_object::PY_NULL),
                w_function.unwrap_or(pyre_object::PY_NULL),
            ]);
            pyre_object::gc_roots::normalize_roots(star_base, 3);
        }
        let mut arguments = Self {
            arguments_w: Vec::new(),
            keyword_names_w: None,
            keywords_w: None,
            jit_few_keywords,
            methodcall,
            arguments_w_gc: std::ptr::null_mut(),
            keyword_names_w_gc: std::ptr::null_mut(),
            keywords_w_gc: std::ptr::null_mut(),
        };
        arguments.fill_and_freeze_from_shadow_pins(
            args_base,
            n_args,
            args_base + n_args,
            args_base + n_args + n_kw,
            n_kw,
            names_is_some,
        )?;
        if has_star {
            let w_stararg = if w_stararg.is_some() {
                Some(pyre_object::gc_roots::shadow_stack_get(star_base))
            } else {
                None
            };
            let w_starstararg = if w_starstararg.is_some() {
                Some(pyre_object::gc_roots::shadow_stack_get(star_base + 1))
            } else {
                None
            };
            let w_function = pyre_object::gc_roots::shadow_stack_get(star_base + 2);
            arguments._combine_wrapped(w_stararg, w_starstararg, w_function)?;
            // `_combine_wrapped` may grow `keyword_names_w`; recompute
            // `_jit_few_keywords` as `None or jit.isconstant(len(...))`.
            arguments.jit_few_keywords = match &arguments.keyword_names_w {
                None => true,
                Some(names) => majit_rlib::jit::isconstant(&names.len()),
            };
            arguments.freeze_gc_arrays()?;
        }
        Ok(arguments)
    }

    /// Allocate and publish the `make_sure_not_resized` GcArray twins and
    /// reload the owned Vecs from already-normalized shadow-stack runs.
    fn freeze_from_live_pins(
        &mut self,
        args_base: usize,
        n_args: usize,
        names_base: usize,
        n_names: usize,
        values_base: usize,
        n_values: usize,
        names_is_some: bool,
        values_is_some: bool,
    ) -> Result<(), crate::PyError> {
        let arguments_w_gc = freeze_one_gc_array(args_base, n_args);
        if arguments_w_gc.is_null() {
            return Err(crate::runtime_ops::fetch_memory_error());
        }
        let args_gc_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::publish_roots(&[arguments_w_gc as PyObjectRef]);
        let keyword_names_w_gc = freeze_one_gc_array(names_base, n_names);
        if keyword_names_w_gc.is_null() {
            return Err(crate::runtime_ops::fetch_memory_error());
        }
        let names_gc_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::publish_roots(&[keyword_names_w_gc as PyObjectRef]);
        let keywords_w_gc = freeze_one_gc_array(values_base, n_values);
        if keywords_w_gc.is_null() {
            return Err(crate::runtime_ops::fetch_memory_error());
        }
        let keywords_gc_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::publish_roots(&[keywords_w_gc as PyObjectRef]);
        // Each header was published before the next `alloc_mro_block_gc`;
        // one `normalize_published_run` before the slot reads.
        pyre_object::gc_roots::normalize_roots(args_gc_slot, 3);
        // A trace passes an `Arguments` that is a GC object and may be old, and the arrays are young.
        pyre_object::gc_hook::gc_store_write_barrier_if_owned(
            self as *mut Self as pyre_object::gc_hook::GCREF,
        );
        self.arguments_w_gc = gcarray_from_slot(args_gc_slot);
        self.keyword_names_w_gc = gcarray_from_slot(names_gc_slot);
        self.keywords_w_gc = gcarray_from_slot(keywords_gc_slot);
        self.arguments_w = (0..n_args)
            .map(|i| pyre_object::gc_roots::shadow_stack_get(args_base + i))
            .collect();
        self.keyword_names_w = if names_is_some {
            Some(
                (0..n_names)
                    .map(|i| pyre_object::gc_roots::shadow_stack_get(names_base + i))
                    .collect(),
            )
        } else {
            None
        };
        self.keywords_w = if values_is_some {
            Some(
                (0..n_values)
                    .map(|i| pyre_object::gc_roots::shadow_stack_get(values_base + i))
                    .collect(),
            )
        } else {
            None
        };
        Ok(())
    }

    /// Populate `arguments_w` / `keyword_names_w` / `keywords_w` and their
    /// `make_sure_not_resized` GcArray twins directly from already-pinned
    /// shadow-stack runs (`shadowstack.py` `push_roots` / `pop_roots`).
    ///
    /// Look-inside JIT callers must allocate an empty `Arguments` struct first
    /// (so `New(Arguments)` precedes any unrooted raw-`Vec` storage) and then
    /// invoke this residual initializer with the caller's live shadow pins.
    #[majit_macros::dont_look_inside]
    pub fn fill_and_freeze_from_shadow_pins(
        &mut self,
        args_base: usize,
        n_args: usize,
        names_base: usize,
        values_base: usize,
        n_kw: usize,
        names_is_some: bool,
    ) -> Result<(), crate::PyError> {
        let _roots = pyre_object::gc_roots::push_roots();
        if n_args > 0 {
            pyre_object::gc_roots::normalize_roots(args_base, n_args);
        }
        if n_kw > 0 {
            pyre_object::gc_roots::normalize_roots(names_base, n_kw);
            pyre_object::gc_roots::normalize_roots(values_base, n_kw);
        }
        self.freeze_from_live_pins(
            args_base,
            n_args,
            names_base,
            n_kw,
            values_base,
            n_kw,
            names_is_some,
            names_is_some,
        )
    }

    /// A minor collection updates the array and not the words of the `Vec`, so
    /// code that a trace calls reads the array; the caller roots the array if
    /// it keeps the slice across a collecting call.
    #[inline(always)]
    pub fn args_slice(&self) -> &[PyObjectRef] {
        unsafe { (*self.arguments_w_gc).as_slice() }
    }

    /// Keyword names from the GC array.
    #[inline(always)]
    pub fn keyword_names_slice(&self) -> &[PyObjectRef] {
        unsafe { (*self.keyword_names_w_gc).as_slice() }
    }

    /// Keyword values from the GC array.
    #[inline(always)]
    pub fn keywords_slice(&self) -> &[PyObjectRef] {
        unsafe { (*self.keywords_w_gc).as_slice() }
    }

    /// Dispatch keyword-bearing `Arguments` through `call_with_kwargs_in_ctx_impl`
    /// from Rust so look-inside traces do not emit sequential
    /// `gcarray_from_pyobject_vec` calls over unrooted raw Vecs.
    /// Uses explicit `Result<PyObjectRef, crate::PyError>` (not the `PyResult`
    /// alias) so `#[majit_macros::dont_look_inside]` emits the impl trampoline.
    #[majit_macros::dont_look_inside]
    pub fn call_function_with_kwargs(
        &self,
        func: PyObjectRef,
    ) -> Result<PyObjectRef, crate::PyError> {
        let methodcall = self.methodcall;
        let _roots = pyre_object::gc_roots::push_roots();
        let base = pyre_object::gc_roots::publish_roots(&[
            func,
            self.arguments_w_gc as PyObjectRef,
            self.keyword_names_w_gc as PyObjectRef,
            self.keywords_w_gc as PyObjectRef,
        ]);
        pyre_object::gc_roots::normalize_roots(base, 4);
        // The struct can move here and is not read again; the roots keep
        // the arrays alive while the callee uses the slices.
        crate::call::call_with_kwargs_in_ctx_impl(
            crate::call::getexecutioncontext(),
            pyre_object::gc_roots::shadow_stack_get(base),
            unsafe {
                (*(pyre_object::gc_roots::shadow_stack_get(base + 1)
                    as *mut pyre_object::FixedObjectArray))
                    .as_slice()
            },
            unsafe {
                (*(pyre_object::gc_roots::shadow_stack_get(base + 2)
                    as *mut pyre_object::FixedObjectArray))
                    .as_slice()
            },
            unsafe {
                (*(pyre_object::gc_roots::shadow_stack_get(base + 3)
                    as *mut pyre_object::FixedObjectArray))
                    .as_slice()
            },
            true,
            std::ptr::null_mut(),
            methodcall,
        )
    }

    /// Rebuild the `make_sure_not_resized` GcArray twins from the owned Vecs.
    /// The Vec words are published as one run before the first normalize
    /// (`framework.py` `push_roots`); each twin is published before the next
    /// malloc so a collecting allocation cannot drop a header this struct
    /// holds only as a raw pointer. A refused twin malloc leaves MemoryError
    /// pending (`allocated_or_raise`); this returns that error and does not
    /// leave a usable `Arguments` with a null list.
    #[majit_macros::dont_look_inside]
    pub fn freeze_gc_arrays(&mut self) -> Result<(), crate::PyError> {
        let names_is_some = self.keyword_names_w.is_some();
        let values_is_some = self.keywords_w.is_some();
        let names = self.keyword_names_w.as_deref().unwrap_or(&[]);
        let values = self.keywords_w.as_deref().unwrap_or(&[]);
        let n_args = self.arguments_w.len();
        let n_names = names.len();
        let n_values = values.len();
        if n_args == 0 && n_names == 0 && n_values == 0 {
            let empty = pyre_object::object_array::prebuilt_empty_object_array();
            self.arguments_w_gc = empty;
            self.keyword_names_w_gc = empty;
            self.keywords_w_gc = empty;
            return Ok(());
        }
        let _roots = pyre_object::gc_roots::push_roots();
        let args_base = pyre_object::gc_roots::publish_roots(&self.arguments_w);
        let names_base = pyre_object::gc_roots::publish_roots(names);
        let values_base = pyre_object::gc_roots::publish_roots(values);
        pyre_object::gc_roots::normalize_roots(args_base, n_args + n_names + n_values);
        self.freeze_from_live_pins(
            args_base,
            n_args,
            names_base,
            n_names,
            values_base,
            n_values,
            names_is_some,
            values_is_some,
        )
    }

    /// Owned-Vec constructor used by host callers (`inline_call`,
    /// `replace_arguments`, unit tests). `__init__` without star expansion.
    /// Look-inside JIT paths call `Arguments::from_owned_vecs(Vec::new(),
    /// None, None, ...)` first (allocating `New(Arguments)` with no unrooted
    /// raw Vecs) and then populate via `fill_and_freeze_from_shadow_pins`.
    pub fn from_owned_vecs(
        arguments_w: Vec<PyObjectRef>,
        keyword_names_w: Option<Vec<PyObjectRef>>,
        keywords_w: Option<Vec<PyObjectRef>>,
        jit_few_keywords: bool,
        methodcall: bool,
    ) -> Result<Self, crate::PyError> {
        let mut arguments = Self {
            arguments_w,
            keyword_names_w,
            keywords_w,
            jit_few_keywords,
            methodcall,
            arguments_w_gc: std::ptr::null_mut(),
            keyword_names_w_gc: std::ptr::null_mut(),
            keywords_w_gc: std::ptr::null_mut(),
        };
        arguments.freeze_gc_arrays()?;
        Ok(arguments)
    }

    /// pypy/interpreter/argument.py `_combine_wrapped`.
    ///
    /// ```python
    /// def _combine_wrapped(self, w_stararg, w_starstararg, w_function=None):
    ///     "unpack the *arg and **kwd into arguments_w and keywords_w"
    ///     if w_stararg is not None:
    ///         self._combine_starargs_wrapped(w_stararg, w_function)
    ///     if w_starstararg is not None:
    ///         self._combine_starstarargs_wrapped(w_starstararg, w_function)
    /// ```
    ///
    /// Routes through the free-fn helpers `combine_starargs_wrapped` /
    /// `combine_starstarargs_wrapped` defined above (Phase A.1) which
    /// operate on `&mut Vec<PyObjectRef>` storage in-place.
    /// Residual: star expansion walks Python and mutates the owned
    /// keyword Vecs in place.
    #[majit_macros::dont_look_inside]
    fn _combine_wrapped(
        &mut self,
        w_stararg: Option<PyObjectRef>,
        w_starstararg: Option<PyObjectRef>,
        w_function: PyObjectRef,
    ) -> Result<(), crate::PyError> {
        // argument.py `_combine_wrapped`: without either star, neither
        // arm runs Python and the native shadow-stack bracket is unnecessary.
        if w_stararg.is_none() && w_starstararg.is_none() {
            return Ok(());
        }
        // Unpacking `*` runs Python, so the mapping the `**` arm has yet to
        // read, the callable and the positional words the first arm leaves in
        // `arguments_w` are published here and read back where the second arm
        // uses them; none of the three sits in storage a root walker updates.
        let _roots = pyre_object::gc_roots::push_roots();
        let has_starstar = w_starstararg.is_some();
        let root_base = pyre_object::gc_roots::pin_roots(&[
            w_starstararg.unwrap_or(pyre_object::PY_NULL),
            w_function,
        ]);
        // argument.py — `if w_stararg is not None: self._combine_starargs_wrapped(...)`.
        if let Some(w_star) = w_stararg {
            let kw_names_base = self
                .keyword_names_w
                .as_deref()
                .map(pyre_object::gc_roots::publish_roots);
            let kw_values_base = self
                .keywords_w
                .as_deref()
                .map(pyre_object::gc_roots::publish_roots);
            if let Some(nb) = kw_names_base {
                let n_names = self
                    .keyword_names_w
                    .as_deref()
                    .map_or(0, <[PyObjectRef]>::len);
                let n_values = self.keywords_w.as_deref().map_or(0, <[PyObjectRef]>::len);
                pyre_object::gc_roots::normalize_roots(nb, n_names + n_values);
            } else if let Some(vb) = kw_values_base {
                let n_values = self.keywords_w.as_deref().map_or(0, <[PyObjectRef]>::len);
                pyre_object::gc_roots::normalize_roots(vb, n_values);
            }
            let w_function = pyre_object::gc_roots::shadow_stack_get(root_base + 1);
            combine_starargs_wrapped(&mut self.arguments_w, w_star, w_function)?;
            if let (Some(nb), Some(names)) = (kw_names_base, self.keyword_names_w.as_deref_mut()) {
                pyre_object::gc_roots::shadow_stack_copy_range(nb, names);
            }
            if let (Some(vb), Some(values)) = (kw_values_base, self.keywords_w.as_deref_mut()) {
                pyre_object::gc_roots::shadow_stack_copy_range(vb, values);
            }
        }
        // argument.py — `if w_starstararg is not None: self._combine_starstarargs_wrapped(...)`.
        // Materialize keyword_names_w / keywords_w as empty Vecs if the
        // field is currently None so the helper has a buffer to extend
        // (mirrors argument.py `if self.keyword_names_w is None:
        // self.keyword_names_w = keyword_names_w`).  Reassign Some after
        // the helper runs whether or not it produced any keys, mirroring
        // PyPy's unconditional `self.keyword_names_w = ...` after `**{}`.
        if has_starstar {
            let args_base = pyre_object::gc_roots::pin_roots(&self.arguments_w[..]);
            let mut names = self.keyword_names_w.take().unwrap_or_default();
            let mut values = self.keywords_w.take().unwrap_or_default();
            combine_starstarargs_wrapped(
                &mut names,
                &mut values,
                pyre_object::gc_roots::shadow_stack_get(root_base),
                pyre_object::gc_roots::shadow_stack_get(root_base + 1),
            )?;
            pyre_object::gc_roots::shadow_stack_copy_range(args_base, &mut self.arguments_w[..]);
            self.keyword_names_w = Some(names);
            self.keywords_w = Some(values);
        }
        Ok(())
    }

    /// pypy/interpreter/argument.py `__init__` (positional-only shortcut).
    ///
    /// Used for call surfaces that have only positional args (no
    /// kwargs, no star expansion).  Star expansion cannot fail; a
    /// refused twin malloc still raises MemoryError.
    #[inline]
    pub fn positional_only(args_w: &[PyObjectRef]) -> Result<Self, crate::PyError> {
        Self::new(args_w.to_vec(), None, None, None, None, false, None)
    }

    /// pypy/interpreter/argument.py `__init__` (positional + kwargs shortcut).
    ///
    /// `keyword_names_w` and `keywords_w` are parallel slices
    /// (argument.py `assert len(keywords_w) == len(keyword_names_w)`).
    /// Callers with both positional and kwargs (e.g. the
    /// `call.rs:call_with_kwargs` builtin path) use this to keep
    /// the kwargs separated from `arguments_w`, so `firstarg()`
    /// returns `arguments_w[0]` (or `None`) rather than surfacing
    /// the trailing kwargs dict that pyre's flat call surface
    /// otherwise appends to the merged slice.  Star expansion cannot
    /// fail; a refused twin malloc still raises MemoryError.
    #[inline]
    pub fn with_kw(
        args_w: &[PyObjectRef],
        keyword_names_w: &[PyObjectRef],
        keywords_w: &[PyObjectRef],
    ) -> Result<Self, crate::PyError> {
        Self::new(
            args_w.to_vec(),
            Some(keyword_names_w.to_vec()),
            Some(keywords_w.to_vec()),
            None,
            None,
            false,
            None,
        )
    }

    /// pypy/interpreter/argument.py `__init__` shortcut with the
    /// `methodcall` flag explicit.  Use when the caller has both kwargs
    /// and the `methodcall` flag (e.g. CALL_METHOD lowering); when
    /// methodcall is false, `with_kw` is the lighter alternative.
    /// Star expansion cannot fail; a refused twin malloc still raises
    /// MemoryError.
    #[inline]
    pub fn full(
        args_w: &[PyObjectRef],
        keyword_names_w: Option<&[PyObjectRef]>,
        keywords_w: Option<&[PyObjectRef]>,
        methodcall: bool,
    ) -> Result<Self, crate::PyError> {
        Self::new(
            args_w.to_vec(),
            keyword_names_w.map(|names| names.to_vec()),
            keywords_w.map(|values| values.to_vec()),
            None,
            None,
            methodcall,
            None,
        )
    }

    /// pypy/interpreter/argument.py `fixedunpack`.
    ///
    /// ```python
    /// def fixedunpack(self, argcount):
    ///     """The simplest argument parsing: get the 'argcount' arguments,
    ///     or raise a real ValueError if the length is wrong."""
    ///     if self.keyword_names_w:
    ///         raise ValueError("no keyword arguments expected")
    ///     if len(self.arguments_w) > argcount:
    ///         raise ValueError("too many arguments (%d expected)" % argcount)
    ///     elif len(self.arguments_w) < argcount:
    ///         raise ValueError("not enough arguments (%d expected)" % argcount)
    ///     return self.arguments_w
    /// ```
    ///
    /// Returns a borrowed slice instead of cloning (PyPy returns the
    /// list directly too — same borrow semantics as Python's list
    /// reference return).  Error variant carries the formatted PyPy
    /// message including `argcount` per argument.py:159-161.
    pub fn fixedunpack(&self, argcount: usize) -> Result<&[PyObjectRef], String> {
        if self
            .keyword_names_w
            .as_ref()
            .map(|s| !s.is_empty())
            .unwrap_or(false)
        {
            return Err("no keyword arguments expected".to_string());
        }
        if self.arguments_w.len() > argcount {
            return Err(format!("too many arguments ({argcount} expected)"));
        }
        if self.arguments_w.len() < argcount {
            return Err(format!("not enough arguments ({argcount} expected)"));
        }
        Ok(&self.arguments_w)
    }

    /// argument.py:164-168 — line-by-line port:
    /// ```python
    /// def firstarg(self):
    ///     "Return the first argument for inspection."
    ///     if self.arguments_w:
    ///         return self.arguments_w[0]
    ///     return None
    /// ```
    #[inline]
    pub fn firstarg(&self) -> Option<PyObjectRef> {
        match self.args_slice().first() {
            Some(&w) if !w.is_null() => Some(w),
            _ => None,
        }
    }

    /// pypy/interpreter/argument.py `unpack`.
    ///
    /// ```python
    /// @jit.look_inside_iff(lambda self: self._jit_few_keywords)
    /// def unpack(self): # slowish
    ///     "Return a ([w1,w2...], {'kw':w3...}) pair."
    ///     kwds_w = {}
    ///     if self.keyword_names_w:
    ///         for i in range(len(self.keyword_names_w)):
    ///             kwds_w[self.space.text_w(self.keyword_names_w[i])] = self.keywords_w[i]
    ///     return self.arguments_w, kwds_w
    /// ```
    ///
    /// PyPy returns a Python interpreter-level dict (RPython `{}`),
    /// whose semantics are: keys overwrite on duplicate (last-write-
    /// wins), no insertion-order guarantee.  Pyre returns a
    /// `HashMap<Wtf8Buf, PyObjectRef>` to preserve the overwrite
    /// behaviour exactly — abnormal/hand-built duplicate keyword
    /// names collapse to the last value as PyPy does.  `arguments_w`
    /// is cloned because the storage is owned (PyPy returns the list
    /// reference; Rust's borrow checker forbids returning `&Vec`
    /// alongside a freshly-built second value without lifetime
    /// gymnastics, and `unpack` is documented as "slowish").
    ///
    /// `space.text_w` / `W_UnicodeObject.text_w` returns `self._utf8`,
    /// so a lone surrogate stays in the buffer.  Routing the name
    /// through `str_utf8_w` would raise `UnicodeEncodeError` before
    /// any caller that unpacks then ignores `kwds_w`
    /// (`descr_new_base_exception`) or only tests emptiness
    /// (`W_OSError.descr_new`) could run.
    ///
    /// Returns `Err(PyError(TypeError))` if any keyword name is not a
    /// string — PyPy's `space.text_w(w_name)` raises TypeError in that
    /// case, and `unpack`'s upstream consumers propagate the error via
    /// `OperationError`.
    #[majit_macros::look_inside_iff(unpack_iff)]
    pub fn unpack(
        &self,
    ) -> Result<
        (
            Vec<PyObjectRef>,
            std::collections::HashMap<Wtf8Buf, PyObjectRef>,
        ),
        crate::PyError,
    > {
        // `text_w` / the result clone can collect. Publish every live list
        // before the first `normalize_roots` so a safepoint cannot rewrite
        // an unpinned sibling slice (`gc_roots::publish_roots`).
        let _roots = pyre_object::gc_roots::push_roots();
        let args_n = self.arguments_w.len();
        let args_base = pyre_object::gc_roots::publish_roots(&self.arguments_w);
        let (names_n, names_base, values_base) =
            match (self.keyword_names_w.as_deref(), self.keywords_w.as_deref()) {
                (Some(names), Some(values)) => {
                    let names_base = pyre_object::gc_roots::publish_roots(names);
                    let values_base = pyre_object::gc_roots::publish_roots(values);
                    (names.len(), Some(names_base), Some(values_base))
                }
                _ => (0, None, None),
            };
        pyre_object::gc_roots::normalize_roots(args_base, args_n);
        if let (Some(names_base), Some(values_base)) = (names_base, values_base) {
            pyre_object::gc_roots::normalize_roots(names_base, names_n);
            pyre_object::gc_roots::normalize_roots(values_base, names_n);
        }
        let mut kwds_w: std::collections::HashMap<Wtf8Buf, PyObjectRef> =
            std::collections::HashMap::new();
        if let (Some(names_base), Some(values_base)) = (names_base, values_base) {
            for i in 0..names_n {
                let w_name = pyre_object::gc_roots::shadow_stack_get(names_base + i);
                let w_value = pyre_object::gc_roots::shadow_stack_get(values_base + i);
                let key = unsafe {
                    if pyre_object::is_str(w_name) {
                        // argument.py `unpack` — `space.text_w(...)`.
                        // `W_UnicodeObject.text_w` returns `self._utf8`.
                        pyre_object::w_str_get_wtf8(w_name).to_owned()
                    } else {
                        // argument.py `unpack` — `space.text_w(...)`. PyPy's
                        // `_typed_unwrap_error` (baseobjspace.py)
                        // raises `TypeError("expected str, got %T object")`.
                        let tp = type_name_of(w_name);
                        return Err(crate::PyError::type_error(crate::display::wtf8_format!(
                            "expected str, got ",
                            tp,
                            " object",
                        )));
                    }
                };
                // argument.py `unpack` — `kwds_w[key] = ...` overwrites on duplicate.
                kwds_w.insert(key, w_value);
            }
        }
        let arguments_w = copy_shadow_range_to_vec(args_base, args_n);
        Ok((arguments_w, kwds_w))
    }

    /// pypy/interpreter/argument.py `replace_arguments`.
    ///
    /// ```python
    /// def replace_arguments(self, args_w):
    ///     "Return a new Arguments with a args_w as positional arguments."
    ///     return Arguments(self.space, args_w, self.keyword_names_w, self.keywords_w)
    /// ```
    ///
    /// PyPy invokes the bare 4-arg `Arguments(space, args_w,
    /// keyword_names_w, keywords_w)` constructor — `methodcall`
    /// defaults to `False` (argument.py:33).  Carrying
    /// `self.methodcall` forward would surface a stale "Did you
    /// forget 'self'" hint at the next signature mismatch.
    /// PyPy passes the existing keyword lists straight through (they
    /// are immutable list references in RPython); pyre clones the
    /// owned Vecs because the new instance needs its own storage.
    /// Star expansion cannot fail; a refused twin malloc still raises
    /// MemoryError.
    pub fn replace_arguments(&self, args_w: Vec<PyObjectRef>) -> Result<Self, crate::PyError> {
        let keyword_names_w = self
            .keyword_names_w
            .as_ref()
            .map(|_| self.keyword_names_slice().to_vec());
        let keywords_w = self
            .keywords_w
            .as_ref()
            .map(|_| self.keywords_slice().to_vec());
        // argument.py `replace_arguments` builds a new `Arguments`
        // through `__init__`, which recomputes `_jit_few_keywords`.
        let jit_few_keywords = match keyword_names_w.as_deref() {
            None => true,
            Some(names) => majit_rlib::jit::isconstant(&names.len()),
        };
        Self::from_owned_vecs(args_w, keyword_names_w, keywords_w, jit_few_keywords, false)
    }

    /// pypy/interpreter/argument.py `prepend`.
    ///
    /// ```python
    /// def prepend(self, w_firstarg):
    ///     "Return a new Arguments with a new argument inserted first."
    ///     return self.replace_arguments([w_firstarg] + self.arguments_w)
    /// ```
    /// Residual: rtyping the copied `GCREF` words has no primitive repr.
    #[majit_macros::dont_look_inside]
    pub fn prepend(&self, w_firstarg: PyObjectRef) -> Result<Self, crate::PyError> {
        let mut args_w = Vec::with_capacity(self.args_slice().len() + 1);
        args_w.push(w_firstarg);
        args_w.extend_from_slice(self.args_slice());
        self.replace_arguments(args_w)
    }

    /// pypy/interpreter/argument.py `_match_signature`.
    ///
    /// Parse positional + kwargs arguments against `signature`, filling
    /// `scope_w` (`FixedObjectArray` of length `signature.scope_length()`,
    /// or the frame's `locals_cells_stack_w`). `_parse` allocates it;
    /// `parse_into_scope` may pass the frame array.
    /// Raises `ArgErr` on a shape mismatch: a `PyError` whose
    /// [`crate::error::PyErrorObject::arg_err`] names the class. `parse_obj` /
    /// `parse_into_scope` catch it and raise `oefmt(space.w_TypeError, ...)`.
    ///
    /// Inputs (matching the upstream parameter names):
    /// - `w_firstarg`: optional implicit first arg (e.g. `self` for
    ///   bound methods); `PY_NULL` means absent.
    /// - `scope_w`: output `FixedObjectArray`, must be at least
    ///   `signature.scope_length()` long, pre-filled with `PY_NULL`.
    /// - `signature`: callee signature.
    /// - `defaults_w`: positional default values; empty when PyPy passes `None`.
    /// - `w_kw_defs`: keyword-only defaults dict, `PY_NULL` if absent.
    /// - `blindargs`: number of "blind" positional args from `prepend()`
    ///   (mostly 0; non-zero only for the bound-method dispatcher).
    /// `argument.py _match_signature` is `@jit.unroll_safe`.
    #[majit_macros::unroll_safe]
    pub fn match_signature(
        &self,
        w_firstarg: PyObjectRef,
        scope_w: *mut FixedObjectArray,
        signature: &crate::gateway::Signature,
        defaults_w: &[PyObjectRef],
        w_kw_defs: PyObjectRef,
        blindargs: usize,
    ) -> Result<(), crate::PyError> {
        let co_posonlyargcount = signature.posonlyargcount;
        let co_argcount = signature.num_argnames();
        let co_kwonlyargcount = signature.num_kwonlyargnames();
        let mut too_many_args = false;

        // argument.py `_match_signature` — put `w_firstarg` into the scope.
        // `[w_firstarg] + args_w` for `def meth(*args)` is a flag plus
        // an extra stararg element: a sibling `Vec<PyObjectRef>` local
        // unions with `upfront` (`UnionError: RustVec ∪ Integer`) and
        // `Option<Vec>::as_deref` has no ClassDef.
        let mut upfront: usize = 0;
        let prepend_first = !w_firstarg.is_null() && co_argcount == 0;
        if !w_firstarg.is_null() && co_argcount > 0 {
            upfront = 1;
        }
        // `make_sure_not_resized` twins (`GETFIELD` + `arraylen` /
        // `getarrayitem_gc`). Reading the owned Vecs first residualizes
        // `ll_vec_*` and clears the heapcache that a CALL_KW walker plants
        // on these fields. `_jit_few_keywords` / `methodcall` are write-once
        // (`Arguments.__init__`); load them with the twins.
        // Upstream `argument.py Arguments` is GC-managed and can keep
        // those GETFIELDs; the native box cannot.
        let arguments_w_gc = self.arguments_w_gc;
        let keyword_names_w_gc = self.keyword_names_w_gc;
        let keywords_w_gc = self.keywords_w_gc;
        let jit_few_keywords = self.jit_few_keywords;
        let methodcall = self.methodcall;
        let args_len = unsafe { (&*arguments_w_gc).len() };
        let names_len = unsafe { (&*keyword_names_w_gc).len() };
        let num_args = args_len + usize::from(prepend_first);
        let avail = num_args + upfront;
        // argument.py `_match_signature` — kwds count. Empty is PyPy's `None`.
        let num_kwds = names_len;

        // `w_kw_defs`, the keyword values, the leftover positionals that
        // become `*args`, the positional defaults and the `scope_w` array
        // are all read after the allocations below — the vararg tuple, the
        // dict itself, the keyword collection, the kwonly-default lookups —
        // and a `list` or `dict` among them moves under any of those.
        // `_match_signature` assigns `scope_w[i]` through `setarrayitem`
        // (`FixedObjectArray::set_ref`). Scalars and the array object are
        // pinned first (`ShadowStackFrameworkGCTransformer.push_roots`).
        // `erase_shadow_stack` aliases those pins so the jitcode sees
        // ordinary array ops; Close is `RootScope` Drop.
        let _roots = pyre_object::gc_roots::push_roots();
        let args_gc_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::publish_roots(&[
            arguments_w_gc as PyObjectRef,
            keyword_names_w_gc as PyObjectRef,
            keywords_w_gc as PyObjectRef,
            scope_w as PyObjectRef,
        ]);
        let names_gc_slot = args_gc_slot + 1;
        let keywords_gc_slot = args_gc_slot + 2;
        let scope_slot = args_gc_slot + 3;

        let has_kwarg = signature.has_kwarg();
        let defaults_len = defaults_w.len();
        // Per-word `publish_roots` then one `normalize_roots`: a slice
        // literal of mixed GcArray/PyObject words is not lowerable on this
        // look-inside path (`try_walker_descend_match_signature`). The four
        // arrays above are `publish_roots`. `shadowstack.py`
        // `push_roots` writes the whole livevar set before any query.
        let kw_defs_slot = pyre_object::gc_roots::publish_roots(&[w_kw_defs]);
        let firstarg_slot = pyre_object::gc_roots::publish_roots(&[w_firstarg]);
        let defaults_base = pyre_object::gc_roots::publish_roots(defaults_w);
        // Always a scalar publish: joining a slice base into this local on
        // the no-kwarg arm rebinds the special and refuses erase.
        let kwds_slot = pyre_object::gc_roots::publish_roots(&[pyre_object::PY_NULL]);
        pyre_object::gc_roots::normalize_roots(args_gc_slot, 7 + defaults_len);
        // Gets stay in this body: `gcarray_from_slot` is ParamSlots and
        // refuses erase (`copy_shadow_range_to_vec`).
        let (arguments_w_gc, mut keyword_names_w_gc, mut keywords_w_gc) =
            reload_gc_twins!(args_gc_slot, names_gc_slot, keywords_gc_slot);
        let w_kw_defs = pyre_object::gc_roots::shadow_stack_get(kw_defs_slot);

        // argument.py `_match_signature` — positional copy. Index the
        // `make_sure_not_resized` GcArray (`GETFIELD` + `getarrayitem_gc`)
        // so a CALL_KW walker's seeded `NEW_ARRAY` of red operands is what
        // the compiled loop reads. Store through `set_ref` after the array
        // is rooted (`framework.py` `pop_roots`).
        if upfront == 1 {
            scope_store!(
                scope_slot,
                0,
                pyre_object::gc_roots::shadow_stack_get(firstarg_slot)
            );
        }
        let mut input_argcount = upfront;
        if input_argcount < co_argcount {
            let take = num_args.min(co_argcount - upfront);
            for i in 0..take {
                let w_value = unsafe { (&*arguments_w_gc)[i] };
                scope_store!(scope_slot, i + input_argcount, w_value);
            }
            input_argcount += take;
        }

        // argument.py:222-236 — *vararg collection.
        let outcome: Result<(), crate::PyError> = 'done: {
            if signature.has_vararg() {
                let args_left = co_argcount - upfront;
                // argument.py — `assert args_left >= 0` always holds in
                // pyre (usize subtraction would have panicked above).
                let nstar = if num_args > args_left {
                    num_args - args_left
                } else {
                    0
                };
                let loc = co_argcount + co_kwonlyargcount;
                // argument.py:222-234 — `starargs_w` is `[]`, `args_w`, or
                // `args_w[args_left:]`, then `space.newtuple(starargs_w)`
                // (`tupleobject.py wraptuple` / `wraptuple2`).
                let w_stararg = starargs_newtuple(
                    arguments_w_gc,
                    args_left,
                    nstar,
                    prepend_first,
                    pyre_object::gc_roots::shadow_stack_get(firstarg_slot),
                );
                if pyre_object::gc_hook::gc_alloc_failed_pending() && w_stararg.is_null() {
                    break 'done Err(crate::runtime_ops::fetch_memory_error());
                }
                scope_store!(scope_slot, loc, w_stararg);
            } else if avail > co_argcount {
                too_many_args = true;
            }
            (_, keyword_names_w_gc, keywords_w_gc) =
                reload_gc_twins!(args_gc_slot, names_gc_slot, keywords_gc_slot);

            // argument.py:238-242 — **kwargs dict allocation.
            let kwarg_loc = co_argcount + co_kwonlyargcount + (signature.has_vararg() as usize);
            if has_kwarg {
                // `_match_signature` — `space.newdict(kwargs=True)`
                // (EmptyKwargsDictStrategy). An exact str key stays on
                // KwargsDictStrategy; a str subclass is not an exact str, so
                // `switch_to_correct_strategy` promotes to the object strategy
                // and `_collect_keyword_args` `setitem`s that same key.
                let w_new = pyre_object::dictmultiobject::w_dict_new_kwargs();
                pyre_object::gc_roots::shadow_stack_set(kwds_slot, w_new);
                scope_store!(scope_slot, kwarg_loc, w_new);
                (_, keyword_names_w_gc, keywords_w_gc) =
                    reload_gc_twins!(args_gc_slot, names_gc_slot, keywords_gc_slot);
            }

            // argument.py:244-271 — keyword arg matching.
            // `kwds_mapping = [0] * n` then fill -1. A `Vec<isize>` is rvec
            // raw malloc and does not virtualize; a fixed `[i64; N]` is
            // `do_fixed_newlist_clear` → `NewArrayClear` the optimizer
            // virtualizes (`[i64]` is the length-prefixed reader;
            // `[isize]` is headerless and Repeat stays residual).
            // `_match_keywords` indexes `keyword_names_w` itself
            // (`make_sure_not_resized` list), so the GcArray is passed
            // through — a copy would residual-malloc every CALL_KW.
            if num_kwds > 0 {
                let mapping_len = co_argcount + co_kwonlyargcount - input_argcount;
                // Keep both arms inline so the Open/Close stay this
                // function's. The cap-sized `[i64; N]` is `NewArrayClear`
                // and virtualizes; the longer `Vec` residual-mallocs and
                // is for signatures the JIT constant-folds off.
                if mapping_len > KWDS_MAPPING_CAP {
                    let mut mapping = vec![-1isize; mapping_len];
                    let num_remainingkwds = match match_keywords_vec(
                        signature,
                        blindargs,
                        co_posonlyargcount,
                        input_argcount,
                        keyword_names_w_gc,
                        &mut mapping,
                    ) {
                        Ok(n) => n,
                        Err(e) => break 'done Err(e),
                    };
                    if num_remainingkwds > 0 {
                        if has_kwarg {
                            let w_kwds = pyre_object::gc_roots::shadow_stack_get(kwds_slot);
                            let names = unsafe { (&*keyword_names_w_gc).as_slice() };
                            let keywords = unsafe { (&*keywords_w_gc).as_slice() };
                            if let Err(e) =
                                collect_keyword_args_vec(names, keywords, w_kwds, &mapping)
                            {
                                break 'done Err(e);
                            }
                            (_, keyword_names_w_gc, keywords_w_gc) =
                                reload_gc_twins!(args_gc_slot, names_gc_slot, keywords_gc_slot);
                        } else {
                            break 'done Err(unknown_kwds_err_vec(
                                keyword_names_w_gc,
                                &mapping,
                                num_remainingkwds,
                            ));
                        }
                    }
                    (_, keyword_names_w_gc, keywords_w_gc) =
                        reload_gc_twins!(args_gc_slot, names_gc_slot, keywords_gc_slot);
                    let mut j = 0usize;
                    for i in input_argcount..(input_argcount + mapping_len) {
                        let kwds_index = mapping[j];
                        j += 1;
                        if kwds_index >= 0 {
                            let w_value = unsafe { (&*keywords_w_gc)[kwds_index as usize] };
                            scope_store!(scope_slot, i, w_value);
                        }
                    }
                } else {
                    // `[i64; N]` Repeat is `NewArrayClear` only when it is
                    // never Unsize'd to a pair slice. `&mut mapping[..len]`
                    // (and rustc rewriting a counted fill into `<[T]>::fill`)
                    // allocates `ll_slice_buffer_*`, residualizes, and
                    // invalidates the heapcache the `_gc` GETFIELDs need.
                    let mut mapping = [0i64; KWDS_MAPPING_CAP];
                    {
                        let mut i = 0usize;
                        while i < mapping_len {
                            mapping[i] = -1;
                            i += 1;
                        }
                    }
                    let num_remainingkwds = match match_keywords(
                        signature,
                        blindargs,
                        co_posonlyargcount,
                        input_argcount,
                        keyword_names_w_gc,
                        &mut mapping,
                        mapping_len,
                        jit_few_keywords,
                    ) {
                        Ok(n) => n,
                        Err(e) => break 'done Err(e),
                    };
                    if num_remainingkwds > 0 {
                        if has_kwarg {
                            // argument.py:266-268 — collect overflow into **kwarg.
                            let w_kwds = pyre_object::gc_roots::shadow_stack_get(kwds_slot);
                            if let Err(e) = collect_keyword_args(
                                keyword_names_w_gc,
                                keywords_w_gc,
                                w_kwds,
                                &mapping,
                                mapping_len,
                                jit_few_keywords,
                            ) {
                                break 'done Err(e);
                            }
                            (_, keyword_names_w_gc, keywords_w_gc) =
                                reload_gc_twins!(args_gc_slot, names_gc_slot, keywords_gc_slot);
                        } else {
                            // argument.py:270-271 — ArgErrUnknownKwds.
                            break 'done Err(unknown_kwds_err(
                                keyword_names_w_gc,
                                &mapping,
                                mapping_len,
                                num_remainingkwds,
                            ));
                        }
                    }
                    // argument.py:273-287 — fill missing args from kwds.
                    if input_argcount < co_argcount + co_kwonlyargcount {
                        (_, keyword_names_w_gc, keywords_w_gc) =
                            reload_gc_twins!(args_gc_slot, names_gc_slot, keywords_gc_slot);
                        let mut j = 0usize;
                        for i in input_argcount..(co_argcount + co_kwonlyargcount) {
                            let kwds_index = mapping[j];
                            j += 1;
                            if kwds_index >= 0 {
                                let w_value = unsafe { (&*keywords_w_gc)[kwds_index as usize] };
                                scope_store!(scope_slot, i, w_value);
                            }
                        }
                    }
                }
            }

            let more_filling = input_argcount < co_argcount + co_kwonlyargcount;
            // `argument.py:274` `def_first = co_argcount - len(defaults_w)` is
            // signed: `defaults_w` longer than the positional parameters makes it
            // negative and `defnum = i - def_first` then names the tuple's tail.
            let mut def_first: isize = 0;
            if more_filling {
                def_first = co_argcount as isize - defaults_len as isize;
            }

            // argument.py `_match_signature`: count `kwonly_given` with
            // `scope_w[i] is not None` then `raise ArgErrTooMany` /
            // `ArgErrTooManyMethod`. The residual takes those integers so
            // `scope_w` does not escape (`_match_keywords` "must not take a
            // scope_w, to make the scope not escape").
            if too_many_args {
                let mut kwonly_given: usize = 0;
                for i in co_argcount..(co_argcount + co_kwonlyargcount) {
                    if !scope_load!(scope_slot, i).is_null() {
                        kwonly_given += 1;
                    }
                }
                break 'done Err(too_many_args_err(
                    signature,
                    defaults_len,
                    avail,
                    kwonly_given,
                    methodcall,
                ));
            }

            // argument.py:302-338 — fill defaults + collect missing names.
            // `argument.py` `Arguments._match_signature` appends
            // `signature.argnames[i]` onto a list of the missing count,
            // then `raise ArgErrMissing(missing_positional, True)` /
            // `ArgErrMissing(missing, False)`. pyre's `Signature.argnames`
            // is host `Cow<str>`, so the look-inside body boxes each name
            // (`w_str_from_storage(signature.argname_at(i))`) into a
            // `newlist_clear` array of length `missing_pos_n` /
            // `missing_kw_n`. A refused box is MemoryError
            // (`gc_alloc_failed_pending`), like an rstr allocation
            // failure. The residual takes that collection so `scope_w`
            // does not escape (`ArgErrMissing.__init__`).
            if more_filling {
                let mut missing_pos_n = 0usize;
                // argument.py:306-315 — posonly defaults.
                for i in input_argcount..co_argcount {
                    if !scope_load!(scope_slot, i).is_null() {
                        continue;
                    }
                    let defnum = (i as isize) - def_first;
                    if defnum >= 0 {
                        let w_default = pyre_object::gc_roots::shadow_stack_get(
                            defaults_base + defnum as usize,
                        );
                        scope_store!(scope_slot, i, w_default);
                    } else {
                        missing_pos_n += 1;
                    }
                }
                // [3.15-spec] `Python/ceval.c initialize_locals` raises
                // `missing_arguments` for positionals before it reads
                // `func_kwdefaults` ↔ pypy3 `_match_signature` fills the kwonly
                // defaults first (`space.finditem_str`), then raises
                // `ArgErrMissing(missing_positional, True)`. The lookup below follows
                // 3.15, so its order does too: a colliding key's `__eq__` must not
                // preempt the missing-positional TypeError.
                // measured: python3.15t 3.15.2 prints TypeError "missing 1 required
                // positional argument"; pypy3 prints RuntimeError from __eq__.
                //
                // [3.15-spec] `PyDict_GetItemRef(func->func_kwdefaults, varname, &def)`
                // (Python/ceval.c `initialize_locals`, read at v3.15.0 and v3.15.2) ↔ pypy3
                // `space.finditem_str`.  Storage-level
                // `getitem_str` on `resolve_dict_backing(w_kw_defs)`: a dict subclass
                // `__getitem__` / `__missing__` is never dispatched, while an error
                // from a colliding key's `__eq__` propagates.
                // measured: python3.15t 3.15.2 prints 1 / TypeError for a dict subclass
                // whose __getitem__ returns 999 / whose __missing__ returns 555; pypy3 prints 999 / 555
                let mut missing_kw_n = 0usize;
                if missing_pos_n == 0 {
                    for i in co_argcount..(co_argcount + co_kwonlyargcount) {
                        if !scope_load!(scope_slot, i).is_null() {
                            continue;
                        }
                        if w_kw_defs.is_null() {
                            missing_kw_n += 1;
                            continue;
                        }
                        // argument.py `_match_signature`:
                        // `w_def = self.space.finditem_str(w_kw_defs, name)`
                        // returns None on a miss and raises OperationError
                        // otherwise.
                        match kwdefaults_finditem_str_at(
                            pyre_object::gc_roots::shadow_stack_get(kw_defs_slot),
                            signature,
                            i,
                        ) {
                            Ok(Some(w_def)) => {
                                scope_store!(scope_slot, i, w_def);
                            }
                            Ok(None) => {
                                missing_kw_n += 1;
                            }
                            Err(err) => break 'done Err(err),
                        }
                    }
                }
                if missing_pos_n > 0 {
                    let names_w = match alloc_scope_array(missing_pos_n) {
                        Ok(p) => p,
                        Err(e) => break 'done Err(e),
                    };
                    let names_slot = pyre_object::gc_roots::pin_roots(&[names_w as PyObjectRef]);
                    let mut n = 0usize;
                    for i in input_argcount..co_argcount {
                        if !scope_load!(scope_slot, i).is_null() {
                            continue;
                        }
                        let defnum = (i as isize) - def_first;
                        if defnum >= 0 {
                            continue;
                        }
                        let w_name = pyre_object::w_str_from_storage(signature.argname_at(i));
                        if pyre_object::gc_hook::gc_alloc_failed_pending() && w_name.is_null() {
                            break 'done Err(crate::runtime_ops::fetch_memory_error());
                        }
                        let arr = pyre_object::gc_roots::shadow_stack_get(names_slot)
                            as *mut FixedObjectArray;
                        unsafe { (*arr).set_ref(n, w_name) };
                        n += 1;
                    }
                    break 'done Err(match_signature_missing_err(
                        pyre_object::gc_roots::shadow_stack_get(names_slot)
                            as *mut FixedObjectArray,
                        true,
                    ));
                }
                if missing_kw_n > 0 {
                    let names_w = match alloc_scope_array(missing_kw_n) {
                        Ok(p) => p,
                        Err(e) => break 'done Err(e),
                    };
                    let names_slot = pyre_object::gc_roots::pin_roots(&[names_w as PyObjectRef]);
                    let mut n = 0usize;
                    for i in co_argcount..(co_argcount + co_kwonlyargcount) {
                        if !scope_load!(scope_slot, i).is_null() {
                            continue;
                        }
                        let w_name = pyre_object::w_str_from_storage(signature.argname_at(i));
                        if pyre_object::gc_hook::gc_alloc_failed_pending() && w_name.is_null() {
                            break 'done Err(crate::runtime_ops::fetch_memory_error());
                        }
                        let arr = pyre_object::gc_roots::shadow_stack_get(names_slot)
                            as *mut FixedObjectArray;
                        unsafe { (*arr).set_ref(n, w_name) };
                        n += 1;
                    }
                    break 'done Err(match_signature_missing_err(
                        pyre_object::gc_roots::shadow_stack_get(names_slot)
                            as *mut FixedObjectArray,
                        false,
                    ));
                }
            }

            Ok(())
        };
        outcome
    }

    /// pypy/interpreter/argument.py `_parse`.
    ///
    /// ```python
    /// def _parse(self, w_firstarg, signature, defaults_w, w_kw_defs, blindargs=0):
    ///     scopelen = signature.scope_length()
    ///     scope_w = [None] * scopelen
    ///     self._match_signature(w_firstarg, scope_w, signature, defaults_w,
    ///                           w_kw_defs, blindargs)
    ///     return scope_w
    /// ```
    pub(crate) fn _parse(
        &self,
        w_firstarg: PyObjectRef,
        signature: &crate::gateway::Signature,
        defaults_w: &[PyObjectRef],
        w_kw_defs: PyObjectRef,
        blindargs: usize,
    ) -> Result<PyObjectRef, crate::PyError> {
        let _roots = pyre_object::gc_roots::push_roots();
        let base = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::publish_roots(&[
            self.arguments_w_gc as PyObjectRef,
            self.keyword_names_w_gc as PyObjectRef,
            self.keywords_w_gc as PyObjectRef,
        ]);
        let first_slot = pyre_object::gc_roots::publish_roots(&[w_firstarg]);
        let kw_defs_slot = pyre_object::gc_roots::publish_roots(&[w_kw_defs]);
        let ndef = defaults_w.len();
        let defaults_base = pyre_object::gc_roots::publish_roots(defaults_w);
        pyre_object::gc_roots::normalize_roots(base, 5 + ndef);
        let scopelen = signature.scope_length();
        // `newlist_clear` can collect. The twins are already published;
        // pin the array before `_match_signature`.
        let scope_w = alloc_scope_array(scopelen)?;
        let scope_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(scope_w as PyObjectRef);
        let defaults_now: Vec<PyObjectRef> = (0..ndef)
            .map(|i| pyre_object::gc_roots::shadow_stack_get(defaults_base + i))
            .collect();
        self.match_signature(
            pyre_object::gc_roots::shadow_stack_get(first_slot),
            pyre_object::gc_roots::shadow_stack_get(scope_slot) as *mut FixedObjectArray,
            signature,
            &defaults_now,
            pyre_object::gc_roots::shadow_stack_get(kw_defs_slot),
            blindargs,
        )?;
        Ok(pyre_object::gc_roots::shadow_stack_get(scope_slot))
    }

    /// pypy/interpreter/argument.py `parse_into_scope`.
    ///
    /// ```python
    /// def parse_into_scope(self, w_firstarg,
    ///                      scope_w, fnname, signature, defaults_w=None,
    ///                      w_kw_defs=None):
    ///     try:
    ///         self._match_signature(w_firstarg,
    ///                               scope_w, signature, defaults_w,
    ///                               w_kw_defs, 0)
    ///     except ArgErr as e:
    ///         raise oefmt(self.space.w_TypeError, "%s() %8", fnname, e.getmsg())
    ///     return signature.scope_length()
    /// ```
    /// `argument.py parse_into_scope` is look-inside: it calls
    /// `_match_signature` then names the function in an `ArgErr`.
    pub fn parse_into_scope(
        &self,
        w_firstarg: PyObjectRef,
        scope_w: *mut FixedObjectArray,
        fnname: &Wtf8,
        signature: &crate::gateway::Signature,
        defaults_w: &[PyObjectRef],
        w_kw_defs: PyObjectRef,
    ) -> Result<usize, crate::PyError> {
        match self.match_signature(w_firstarg, scope_w, signature, defaults_w, w_kw_defs, 0) {
            Ok(()) => Ok(signature.scope_length()),
            Err(e) => Err(parse_into_scope_except_arg_err(fnname, e)),
        }
    }

    /// pypy/interpreter/argument.py `parse_obj`.
    ///
    /// ```python
    /// def parse_obj(self, w_firstarg,
    ///               fnname, signature, defaults_w=None, w_kw_defs=None,
    ///               blindargs=0):
    ///     try:
    ///         return self._parse(w_firstarg, signature, defaults_w, w_kw_defs,
    ///                            blindargs)
    ///     except ArgErrUnknownKwds as e:
    ///         if (signature.posonlyargcount == signature.num_argnames() and
    ///                 signature.kwonlyargcount == 0):
    ///             raise oefmt(self.space.w_TypeError,
    ///                         "%s() takes no keyword arguments", fnname)
    ///         raise oefmt(self.space.w_TypeError, "%s() %8", fnname, e.getmsg())
    ///     except ArgErr as e:
    ///         raise oefmt(self.space.w_TypeError, "%s() %8", fnname, e.getmsg())
    /// ```
    pub fn parse_obj(
        &self,
        w_firstarg: PyObjectRef,
        fnname: &str,
        signature: &crate::gateway::Signature,
        defaults_w: &[PyObjectRef],
        w_kw_defs: PyObjectRef,
        blindargs: usize,
    ) -> Result<PyObjectRef, crate::PyError> {
        self._parse(w_firstarg, signature, defaults_w, w_kw_defs, blindargs)
            .map_err(|e| parse_obj_except_arg_err(fnname, signature, e))
    }

    /// pypy/interpreter/argument.py `frompacked`.
    ///
    /// ```python
    /// @staticmethod
    /// def frompacked(space, w_args=None, w_kwds=None):
    ///     """Convenience static method to build an Arguments
    ///        from a wrapped sequence and a wrapped dictionary."""
    ///     return Arguments(space, [], w_stararg=w_args, w_starstararg=w_kwds)
    /// ```
    pub fn frompacked(
        w_args: Option<PyObjectRef>,
        w_kwds: Option<PyObjectRef>,
    ) -> Result<Self, crate::PyError> {
        Self::new(Vec::new(), None, None, w_args, w_kwds, false, None)
    }

    /// pypy/interpreter/argument.py `topacked`.
    ///
    /// ```python
    /// def topacked(self):
    ///     """Express the Argument object as a pair of wrapped w_args, w_kwds."""
    ///     space = self.space
    ///     w_args = space.newtuple(self.arguments_w)
    ///     w_kwds = space.newdict()
    ///     if self.keyword_names_w is not None:
    ///         for i in range(len(self.keyword_names_w)):
    ///             w_key = self.keyword_names_w[i]
    ///             space.setitem(w_kwds, w_key, self.keywords_w[i])
    ///     return w_args, w_kwds
    /// ```
    pub fn topacked(&self) -> Result<(PyObjectRef, PyObjectRef), crate::PyError> {
        let w_args = pyre_object::w_tuple_new(self.arguments_w.clone());
        // Each `setitem` below hashes a key, can grow the dictionary's storage
        // and can run a subclass `__setitem__`, so every turn is a collection
        // point.  The dictionary moves under one, and the names and values sit
        // in native vectors no root walker updates, so the whole set is
        // published before `w_dict_new` (`shadowstack.py` `push_roots`) and
        // read back on the turn that uses it.  `w_args` is nursery-allocated
        // too, so it is read back at the return rather than carried across
        // the loop in a local.
        let _roots = pyre_object::gc_roots::push_roots();
        let names: &[PyObjectRef] = self.keyword_names_w.as_deref().unwrap_or(&[]);
        let values: &[PyObjectRef] = self.keywords_w.as_deref().unwrap_or(&[]);
        let npairs = if self.keyword_names_w.is_some() {
            names.len().min(values.len())
        } else {
            0
        };
        let mut pairs = Vec::with_capacity(npairs * 2);
        for i in 0..npairs {
            pairs.push(names[i]);
            pairs.push(values[i]);
        }
        let args_slot = pyre_object::gc_roots::publish_roots(&[w_args]);
        let pairs_base = pyre_object::gc_roots::publish_roots(&pairs);
        pyre_object::gc_roots::normalize_roots(args_slot, 1 + pairs.len());
        let kwds_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(pyre_object::dictmultiobject::w_dict_new());
        // argument.py `topacked`: `if self.keyword_names_w is not None`.
        if self.keyword_names_w.is_some() {
            for i in 0..npairs {
                let w_key = pyre_object::gc_roots::shadow_stack_get(pairs_base + 2 * i);
                let w_value = pyre_object::gc_roots::shadow_stack_get(pairs_base + 2 * i + 1);
                crate::baseobjspace::setitem(
                    pyre_object::gc_roots::shadow_stack_get(kwds_slot),
                    w_key,
                    w_value,
                )?;
            }
        }
        Ok((
            pyre_object::gc_roots::shadow_stack_get(args_slot),
            pyre_object::gc_roots::shadow_stack_get(kwds_slot),
        ))
    }
}

/// Capacity of the `_match_signature` stack `kwds_mapping`. A longer
/// mapping is a `Vec<isize>` in the same function so erase does not
/// see a ParamSlots callee.
const KWDS_MAPPING_CAP: usize = 64;

/// `argument.py` `_match_signature` `space.newtuple(starargs_w)`.
///
/// `starargs_w` is `[]` when there are no extra positionals, `args_w`
/// when `args_left == 0` (`don't need to copy if its the whole list`),
/// or `args_w[args_left:]`. Bound-method `def meth(*args)` prepends
/// `w_firstarg`. Length 1/2 use the word-ABI tuple residuals; every
/// other length is `wraptuple` of a `newlist_clear` items block
/// (`tupleobject.py wraptuple`).
///
/// No root bracket (`tuple_ll_newlist`): `_match_signature` already
/// pins `arguments_w` and `w_firstarg`. A nested `push_roots` is a
/// residual `root_scope_close` the CALL_KW walker would execute with a
/// virtualized guard.
#[inline(never)]
#[majit_macros::unroll_safe]
fn starargs_newtuple(
    arguments_w_gc: *mut pyre_object::FixedObjectArray,
    args_left: usize,
    nstar: usize,
    prepend_first: bool,
    w_firstarg: PyObjectRef,
) -> PyObjectRef {
    if nstar == 0 {
        let block = unsafe { crate::baseobjspace::tuple_ll_newlist(0) };
        if pyre_object::gc_hook::gc_alloc_failed_pending() && block.is_null() {
            return pyre_object::PY_NULL;
        }
        return unsafe {
            pyre_object::wraptuple(block as *mut pyre_object::object_array::ItemsBlock)
        };
    }
    if nstar == 1 {
        let item = if prepend_first {
            w_firstarg
        } else {
            unsafe { (&*arguments_w_gc)[args_left] }
        };
        return pyre_object::jit_w_tuple1(item);
    }
    if nstar == 2 {
        let a = if prepend_first {
            w_firstarg
        } else {
            unsafe { (&*arguments_w_gc)[args_left] }
        };
        // Bound-method `*args` prepends `w_firstarg`; `args_left` is 0
        // then, so the one extra positional is `arguments_w[0]`.
        let b = if prepend_first {
            unsafe { (&*arguments_w_gc)[args_left] }
        } else {
            unsafe { (&*arguments_w_gc)[args_left + 1] }
        };
        return pyre_object::wraptuple2(a, b);
    }
    if !prepend_first && args_left == 0 {
        return unsafe {
            pyre_object::wraptuple(arguments_w_gc as *mut pyre_object::object_array::ItemsBlock)
        };
    }
    starargs_newtuple_copy(arguments_w_gc, args_left, nstar, prepend_first, w_firstarg)
}

/// `args_w[args_left:]` (plus an optional prepend) into a fresh
/// `make_sure_not_resized` array, then `wraptuple`. Residual: the copy
/// is a runtime-length loop the CALL_KW walker constant-folds off for
/// the small arities [`starargs_newtuple`] handles.
#[majit_macros::dont_look_inside]
fn starargs_newtuple_copy(
    arguments_w_gc: *mut pyre_object::FixedObjectArray,
    args_left: usize,
    nstar: usize,
    prepend_first: bool,
    w_firstarg: PyObjectRef,
) -> PyObjectRef {
    let _roots = pyre_object::gc_roots::push_roots();
    let args_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::publish_roots(&[arguments_w_gc as PyObjectRef]);
    let first_slot = pyre_object::gc_roots::publish_roots(&[w_firstarg]);
    pyre_object::gc_roots::normalize_roots(args_slot, 2);
    let block = unsafe { crate::baseobjspace::tuple_ll_newlist(nstar as i64) };
    if pyre_object::gc_hook::gc_alloc_failed_pending() && block.is_null() {
        return pyre_object::PY_NULL;
    }
    let block_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(block as PyObjectRef);
    let mut i = 0usize;
    if prepend_first {
        unsafe {
            pyre_object::object_array::items_block_set_ref(
                pyre_object::gc_roots::shadow_stack_get(block_slot)
                    as *mut pyre_object::object_array::ItemsBlock,
                0,
                pyre_object::gc_roots::shadow_stack_get(first_slot),
            );
        }
        i = 1;
    }
    let skip = usize::from(prepend_first);
    while i < nstar {
        let src = gcarray_from_slot(args_slot);
        let item = unsafe { (&*src)[args_left + (i - skip)] };
        unsafe {
            pyre_object::object_array::items_block_set_ref(
                pyre_object::gc_roots::shadow_stack_get(block_slot)
                    as *mut pyre_object::object_array::ItemsBlock,
                i,
                item,
            );
        }
        i += 1;
    }
    unsafe {
        pyre_object::wraptuple(pyre_object::gc_roots::shadow_stack_get(block_slot)
            as *mut pyre_object::object_array::ItemsBlock)
    }
}

/// `argument.py` `_match_keywords` is
/// `@jit.look_inside_iff(lambda ... jiton: jiton)`.
fn match_keywords_jiton(
    _signature: &crate::gateway::Signature,
    _blindargs: usize,
    _co_posonlyargcount: usize,
    _input_argcount: usize,
    _keyword_names_w_gc: *mut pyre_object::FixedObjectArray,
    _kwds_mapping: &mut [i64; KWDS_MAPPING_CAP],
    _mapping_len: usize,
    jiton: bool,
) -> bool {
    jiton
}

/// pypy/interpreter/argument.py `_match_keywords`.
///
/// ```python
/// def _match_keywords(space, signature, blindargs, co_posonlyargcount,
///                     input_argcount, keyword_names_w, kwds_mapping, _):
///     num_kwds = num_remainingkwds = len(keyword_names_w)
///     wrong_posonly = None
///     for i in range(num_kwds):
///         w_name = keyword_names_w[i]
///         assert w_name is not None
///         j = signature.find_w_argname(w_name)
///         if 0 <= j < co_posonlyargcount:
///             if signature.has_kwarg():
///                 j = -1
///             else:
///                 if wrong_posonly is None:
///                     wrong_posonly = []
///                 wrong_posonly.append(signature.argnames[j])
///                 continue
///         if j < input_argcount:
///             if blindargs <= j:
///                 raise ArgErrMultipleValues(space.text_w(w_name))
///         else:
///             kwds_mapping[j - input_argcount] = i
///             num_remainingkwds -= 1
///     if wrong_posonly:
///         raise ArgErrPosonlyAsKwds(wrong_posonly)
///     return num_remainingkwds
/// ```
/// `argument.py` `_match_keywords` is `@jit.look_inside_iff(..., jiton)`.
/// The happy path is `Signature.find_w_argname` (`@jit.elidable`) plus
/// the mapping stores; `text_wtf8_w` lives only on the multiple-values
/// error arm, residualized below so the unrolled body records.
/// The jiton argument is `Arguments._jit_few_keywords`; CALL_KW passes
/// a bytecode-constant `nkw` so the iff looks inside.
#[majit_macros::look_inside_iff(match_keywords_jiton)]
pub fn match_keywords(
    signature: &crate::gateway::Signature,
    blindargs: usize,
    co_posonlyargcount: usize,
    input_argcount: usize,
    keyword_names_w_gc: *mut pyre_object::FixedObjectArray,
    kwds_mapping: &mut [i64; KWDS_MAPPING_CAP],
    _mapping_len: usize,
    _jiton: bool,
) -> Result<usize, crate::PyError> {
    let names = unsafe { &*keyword_names_w_gc };
    let num_kwds = names.len();
    let mut num_remainingkwds = num_kwds;
    let mut wrong_posonly = false;
    let mut i = 0usize;
    while i < num_kwds {
        let w_name = names[i];
        debug_assert!(!w_name.is_null(), "keyword_names_w[i] is None");
        let mut j = signature.find_w_argname(w_name);
        // argument.py:474-484 — posonly conflict.
        if j >= 0 && (j as usize) < co_posonlyargcount {
            if signature.has_kwarg() {
                j = -1;
            } else {
                wrong_posonly = true;
                i += 1;
                continue;
            }
        }
        if j < input_argcount as isize {
            // argument.py `_match_keywords` — multiple-values check. PyPy
            // raises `ArgErrMultipleValues(space.text_w(w_name))`; if
            // `w_name` is non-string (hand-built `Arguments::with_kw`),
            // `text_w` raises a TypeError that propagates through the
            // `_match_signature` caller as `OperationError`
            // (`baseobjspace.py` `_typed_unwrap_error`).
            if (blindargs as isize) <= j {
                return Err(match_keywords_multiple_values_err(w_name));
            }
        } else {
            kwds_mapping[(j - input_argcount as isize) as usize] = i as i64;
            num_remainingkwds -= 1;
        }
        i += 1;
    }
    if wrong_posonly {
        return Err(match_keywords_posonly_err(
            signature,
            names.as_slice(),
            co_posonlyargcount,
        ));
    }
    Ok(num_remainingkwds)
}

/// Residual `Vec<isize>` mapping for signatures longer than
/// [`KWDS_MAPPING_CAP`]. The JIT constant-folds that arm off.
#[majit_macros::dont_look_inside]
fn match_keywords_vec(
    signature: &crate::gateway::Signature,
    blindargs: usize,
    co_posonlyargcount: usize,
    input_argcount: usize,
    keyword_names_w_gc: *mut pyre_object::FixedObjectArray,
    kwds_mapping: &mut Vec<isize>,
) -> Result<usize, crate::PyError> {
    let names = unsafe { &*keyword_names_w_gc };
    let num_kwds = names.len();
    let mut num_remainingkwds = num_kwds;
    let mut wrong_posonly = false;
    // `find_w_argname` is unresolved from this residual. Names stay in the
    // slots this bracket published and are read back after each call.
    let _roots = pyre_object::gc_roots::push_roots();
    let names_base = pyre_object::gc_roots::pin_roots(names.as_slice());
    for i in 0..num_kwds {
        debug_assert!(
            !pyre_object::gc_roots::shadow_stack_get(names_base + i).is_null(),
            "keyword_names_w[i] is None"
        );
        let mut j =
            signature.find_w_argname(pyre_object::gc_roots::shadow_stack_get(names_base + i));
        let w_name = pyre_object::gc_roots::shadow_stack_get(names_base + i);
        if j >= 0 && (j as usize) < co_posonlyargcount {
            if signature.has_kwarg() {
                j = -1;
            } else {
                wrong_posonly = true;
                continue;
            }
        }
        if j < input_argcount as isize {
            if (blindargs as isize) <= j {
                return Err(match_keywords_multiple_values_err(w_name));
            }
        } else {
            kwds_mapping[(j - input_argcount as isize) as usize] = i as isize;
            num_remainingkwds -= 1;
        }
    }
    if wrong_posonly {
        let mut names_now = vec![pyre_object::PY_NULL; num_kwds];
        pyre_object::gc_roots::shadow_stack_copy_range(names_base, &mut names_now);
        return Err(match_keywords_posonly_err(
            signature,
            &names_now,
            co_posonlyargcount,
        ));
    }
    Ok(num_remainingkwds)
}

/// Residual: `str_utf8_w` / `w_str_from_wtf8_managed` hit unlowered
/// `is_ascii`. The happy path of `_match_keywords` does not take this arm.
#[majit_macros::dont_look_inside]
fn match_keywords_posonly_err(
    signature: &crate::gateway::Signature,
    keyword_names_w: &[PyObjectRef],
    co_posonlyargcount: usize,
) -> crate::PyError {
    let mut posonly_kwds: Vec<String> = Vec::new();
    for &w_name in keyword_names_w {
        let j = signature.find_w_argname(w_name);
        if j >= 0 && (j as usize) < co_posonlyargcount && !signature.has_kwarg() {
            posonly_kwds.push(signature.argnames[j as usize].as_ref().to_string());
        }
    }
    arg_err(ArgErr::PosonlyAsKwds { posonly_kwds })
}

/// Residual: `text_wtf8_w` hits unlowered `is_ascii`. The happy path of
/// `_match_keywords` does not take this arm.
#[majit_macros::dont_look_inside]
fn match_keywords_multiple_values_err(w_name: PyObjectRef) -> crate::PyError {
    if !w_name.is_null() && unsafe { pyre_object::is_str(w_name) } {
        // `ArgErrMultipleValues(space.text_w(w_name))`. `text_w`
        // returns the raw buffer, so a lone surrogate stays in the
        // TypeError; `str_utf8_w` would raise first.
        match crate::baseobjspace::text_wtf8_w(w_name) {
            Ok(name) => arg_err(ArgErr::MultipleValues {
                argname: name.to_wtf8_buf(),
            }),
            Err(err) => err,
        }
    } else {
        let tp = type_name_of(w_name);
        crate::PyError::type_error(crate::display::wtf8_format!(
            "expected str, got ",
            tp,
            " object",
        ))
    }
}

/// pypy/interpreter/argument.py `_collect_keyword_args`.
///
/// `argument.py` `_collect_keyword_args` is
/// `@jit.look_inside_iff(lambda ... jiton: jiton)`.
fn collect_keyword_args_jiton(
    _keyword_names_w_gc: *mut pyre_object::FixedObjectArray,
    _keywords_w_gc: *mut pyre_object::FixedObjectArray,
    _w_kwds: PyObjectRef,
    _kwds_mapping: &[i64; KWDS_MAPPING_CAP],
    _mapping_len: usize,
    jiton: bool,
) -> bool {
    jiton
}

/// `argument.py` `_collect_keyword_args(space, keyword_names_w, keywords_w, w_kwds, kwds_mapping, _)`
/// walks each index `i` of `keyword_names_w`. For each `i` it scans `kwds_mapping`;
/// if some slot `j` equals `i` the name is already bound and the scan stops.
/// Otherwise (`for`/`else`) it forwards the pair with
/// `space.setitem(w_kwds, keyword_names_w[i], keywords_w[i])`.
///
/// `kwds_mapping[k] == i` means slot `k` matched a real argname; this
/// helper walks the kwarg names and forwards every name that did NOT
/// match (i.e. did not appear in `kwds_mapping`) into the `**kwargs`
/// dict via `setitem`.
/// `argument.py` `_collect_keyword_args`. The CALL_KW site passes a
/// constant `nkw` so `jiton` is true and the body records `setitem`.
/// The two lists are the `make_sure_not_resized` GcArrays `_match_keywords`
/// already takes; `FixedObjectArray::as_slice` is an interior items
/// pointer, which `pin_roots_jit_abi` would read as a length-prefixed
/// array.
#[majit_macros::look_inside_iff(collect_keyword_args_jiton)]
pub fn collect_keyword_args(
    keyword_names_w_gc: *mut pyre_object::FixedObjectArray,
    keywords_w_gc: *mut pyre_object::FixedObjectArray,
    w_kwds: PyObjectRef,
    kwds_mapping: &[i64; KWDS_MAPPING_CAP],
    mapping_len: usize,
    _jiton: bool,
) -> Result<(), crate::PyError> {
    // Every `setitem` is a collection point, so the dictionary and the
    // lists it indexes are published before the first one and read back
    // at each turn.
    let _roots = pyre_object::gc_roots::push_roots();
    let names_gc_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::publish_roots(&[
        keyword_names_w_gc as PyObjectRef,
        keywords_w_gc as PyObjectRef,
        w_kwds,
    ]);
    let values_gc_slot = names_gc_slot + 1;
    let kwds_slot = names_gc_slot + 2;
    pyre_object::gc_roots::normalize_roots(names_gc_slot, 3);
    let n = unsafe {
        (*(pyre_object::gc_roots::shadow_stack_get(names_gc_slot)
            as *mut pyre_object::FixedObjectArray))
            .len()
    };
    let mut i = 0usize;
    while i < n {
        // argument.py `_collect_keyword_args`: `for j in kwds_mapping: if i == j: break`
        // else setitem. `kwds_mapping` is the parent's `[i64; N]` NewArrayClear
        // virtual; a residual `as_ptr` scan would read that virtual array as
        // real memory and miss every bound name.
        let mut found = false;
        let mut j = 0usize;
        while j < mapping_len {
            if kwds_mapping[j] == i as i64 {
                found = true;
                break;
            }
            j += 1;
        }
        if found {
            i += 1;
            continue;
        }
        // No collection point lies between these three reads and the
        // `setitem` that consumes them, so the words are not pinned again:
        // a `pin_root` per turn grows the published run inside the loop.
        let w_kwds = pyre_object::gc_roots::shadow_stack_get(kwds_slot);
        let w_key = unsafe {
            (&*(pyre_object::gc_roots::shadow_stack_get(names_gc_slot)
                as *mut pyre_object::FixedObjectArray))[i]
        };
        let w_value = unsafe {
            (&*(pyre_object::gc_roots::shadow_stack_get(values_gc_slot)
                as *mut pyre_object::FixedObjectArray))[i]
        };
        // `kwargsdict.py KwargsDictStrategy.setitem`: exact-str key on
        // kwargs / empty-kwargs stays on the parallel lists; otherwise
        // `switch_to_object_strategy` + `w_dict.setitem`.
        // argument.py `_collect_keyword_args`:
        // `space.setitem(w_kwds, w_key, keywords_w[i])`.
        let stored = unsafe {
            pyre_object::kwargsdict::w_dict_is_kwargs_or_empty_kwargs(w_kwds)
                && pyre_object::is_exact_type(w_key, &pyre_object::STR_TYPE)
        } && setitem_kwargs_dict(w_kwds, w_key, w_value);
        if !stored {
            if pyre_object::gc_hook::gc_alloc_failed_pending() {
                return Err(crate::runtime_ops::fetch_memory_error());
            }
            // The helper can collect: read the three words again.
            let w_kwds = pyre_object::gc_roots::shadow_stack_get(kwds_slot);
            let w_key = unsafe {
                (&*(pyre_object::gc_roots::shadow_stack_get(names_gc_slot)
                    as *mut pyre_object::FixedObjectArray))[i]
            };
            let w_value = unsafe {
                (&*(pyre_object::gc_roots::shadow_stack_get(values_gc_slot)
                    as *mut pyre_object::FixedObjectArray))[i]
            };
            setitem_kwargs_dict_general(w_kwds, w_key, w_value)?;
        }
        i += 1;
    }
    Ok(())
}

/// Residual overflow collect for a `Vec` mapping longer than
/// [`KWDS_MAPPING_CAP`].
#[majit_macros::dont_look_inside]
fn collect_keyword_args_vec(
    keyword_names_w: &[PyObjectRef],
    keywords_w: &[PyObjectRef],
    w_kwds: PyObjectRef,
    kwds_mapping: &[isize],
) -> Result<(), crate::PyError> {
    // Publish the dictionary and both lists before one `normalize_roots`
    // (`ShadowStackFrameworkGCTransformer.push_roots` writes the whole
    // livevar set before the safepoint).
    let nkw = keyword_names_w.len();
    let _roots = pyre_object::gc_roots::push_roots();
    let kwds_slot = pyre_object::gc_roots::publish_roots(&[w_kwds]);
    let names_base = pyre_object::gc_roots::publish_roots(keyword_names_w);
    let values_base = pyre_object::gc_roots::publish_roots(keywords_w);
    pyre_object::gc_roots::normalize_roots(kwds_slot, 1 + nkw + keywords_w.len());
    for i in 0..nkw {
        if kwds_mapping.contains(&(i as isize)) {
            continue;
        }
        let w_kwds = pyre_object::gc_roots::shadow_stack_get(kwds_slot);
        let w_key = pyre_object::gc_roots::shadow_stack_get(names_base + i);
        let w_value = pyre_object::gc_roots::shadow_stack_get(values_base + i);
        let stored = unsafe {
            pyre_object::kwargsdict::w_dict_is_kwargs_or_empty_kwargs(w_kwds)
                && pyre_object::is_exact_type(w_key, &pyre_object::STR_TYPE)
        } && setitem_kwargs_dict(w_kwds, w_key, w_value);
        if !stored {
            if pyre_object::gc_hook::gc_alloc_failed_pending() {
                return Err(crate::runtime_ops::fetch_memory_error());
            }
            // The helper can collect: read the three words again.
            setitem_kwargs_dict_general(
                pyre_object::gc_roots::shadow_stack_get(kwds_slot),
                pyre_object::gc_roots::shadow_stack_get(names_base + i),
                pyre_object::gc_roots::shadow_stack_get(values_base + i),
            )?;
        }
    }
    Ok(())
}

/// `argument.py _collect_keyword_args` `space.setitem(w_kwds, w_key,
/// keywords_w[i])` when `w_kwds` is still kwargs / empty-kwargs and
/// `w_key` is an exact str (`kwargsdict.py KwargsDictStrategy.setitem`
/// `is_correct_type` arm / `_setitem_correct_indirection`). Looking
/// inside `W_DictMultiObject.setitem` still aborts (classdef-less
/// `dstrategy.imp`). An append can raise MemoryError, so the residual
/// can raise (`call.py getcalldescr` `EF_CAN_RAISE`). One-word `bool` so
/// the residual ABI can record the call. `false` means the helper stored
/// nothing: either MemoryError is pending, which the caller raises, or
/// the dict is at the `_setitem_correct_indirection` size threshold and
/// the caller stores through [`setitem_kwargs_dict_general`]. Can
/// collect; the caller roots the three words.
#[majit_macros::dont_look_inside]
pub(crate) fn setitem_kwargs_dict(
    w_kwds: PyObjectRef,
    w_key: PyObjectRef,
    w_value: PyObjectRef,
) -> bool {
    unsafe { pyre_object::kwargsdict::w_dict_store_kwargs_str(w_kwds, w_key, w_value) }
}

/// `space.setitem(w_kwds, w_key, w_value)` for a key or dict that is not
/// the kwargs-str fast path (`KwargsDictStrategy.setitem` else-arm
/// `switch_to_object_strategy` + `w_dict.setitem`). A str-subclass keyword
/// (`f(**{StrSub('a'): 1})`) takes this residual. A store error is the
/// `Err` arm, matching `argument.py` `_collect_keyword_args` where
/// `space.setitem` raises `OperationError`.
#[majit_macros::dont_look_inside]
pub(crate) fn setitem_kwargs_dict_general(
    w_kwds: PyObjectRef,
    w_key: PyObjectRef,
    w_value: PyObjectRef,
) -> Result<(), crate::PyError> {
    unsafe {
        let _roots = pyre_object::gc_roots::push_roots();
        let base = pyre_object::gc_roots::pin_roots(&[w_kwds, w_key, w_value]);
        match pyre_object::w_dict_store_checked(
            pyre_object::gc_roots::shadow_stack_get(base),
            pyre_object::gc_roots::shadow_stack_get(base + 1),
            pyre_object::gc_roots::shadow_stack_get(base + 2),
        ) {
            Ok(()) => Ok(()),
            Err(_) => Err(crate::baseobjspace::take_pending_dict_key_error(
                pyre_object::gc_roots::shadow_stack_get(base + 1),
            )),
        }
    }
}

/// One-word residual ABI for [`setitem_kwargs_dict_general`].
/// `Result<(), PyError>` lowers to void (`call_trace_jit_abi`); `Err`
/// publishes through [`crate::runtime_ops::jit_publish_residual_error`].
pub(crate) fn setitem_kwargs_dict_general_jit_abi(
    w_kwds: PyObjectRef,
    w_key: PyObjectRef,
    w_value: PyObjectRef,
) -> i64 {
    match setitem_kwargs_dict_general(w_kwds, w_key, w_value) {
        Ok(()) => 0,
        Err(err) => crate::runtime_ops::jit_publish_residual_error(err),
    }
}

/// Native scan for `dont_look_inside` error builders (`unknown_kwds_err`).
/// `collect_keyword_args` inlines the same loop on the virtual `[i64; N]`;
/// this helper stays a `*const i64` word-ABI residual so Charon does not
/// type an array-ref as a two-word slice.
pub(crate) fn mapping_contains(mapping_ptr: *const i64, mapping_len: usize, target: i64) -> bool {
    let mut j = 0usize;
    while j < mapping_len {
        if unsafe { *mapping_ptr.add(j) } == target {
            return true;
        }
        j += 1;
    }
    false
}

/// One-word residual of `len(self.keyword_names_w)`.
#[majit_macros::dont_look_inside]
pub(crate) fn option_vec_len(v: &Option<Vec<PyObjectRef>>) -> usize {
    match v {
        Some(inner) => inner.len(),
        None => 0,
    }
}

/// Residual count of CALL_KW names so `call_args` does not getattr the
/// Vec in a look-inside caller.
#[majit_macros::dont_look_inside]
pub(crate) fn arguments_keyword_count(args: &Arguments) -> usize {
    option_vec_len(&args.keyword_names_w)
}

/// `except ArgErr as e: raise oefmt(self.space.w_TypeError, "%s() %8", fnname,
/// e.getmsg())` (`argument.py parse_into_scope`, `parse_obj`). Any other
/// error is returned unchanged.
pub fn parse_into_scope_except_arg_err(fnname: &Wtf8, err: crate::PyError) -> crate::PyError {
    if err.arg_err == ArgErrClass::NotArgErr {
        return err;
    }
    arg_err_type_error(fnname, err)
}

/// `parse_obj`'s `except ArgErr`: "takes no keyword arguments" when every
/// positional name is positional-only and there are no keyword-only names
/// (`Signature.num_posonlyargnames`).
pub(crate) fn parse_obj_except_arg_err(
    fnname: &str,
    signature: &crate::gateway::Signature,
    err: crate::PyError,
) -> crate::PyError {
    if err.arg_err == ArgErrClass::UnknownKwds
        && signature.num_posonlyargnames() == signature.num_argnames()
        && signature.num_kwonlyargnames() == 0
    {
        return crate::PyError::type_error(format!("{fnname}() takes no keyword arguments"));
    }
    parse_into_scope_except_arg_err(Wtf8::new(fnname), err)
}

/// Residual so the look-inside happy path does not format. The result is an
/// ordinary TypeError: its [`crate::error::PyErrorObject::arg_err`] is clear.
#[majit_macros::dont_look_inside]
fn arg_err_type_error(fnname: &Wtf8, err: crate::PyError) -> crate::PyError {
    crate::PyError::type_error(crate::display::wtf8_format!(
        fnname,
        "() ",
        arg_err_getmsg(&err)
    ))
}

/// `e.getmsg()` of an error [`arg_err`] raised.
fn arg_err_getmsg(err: &crate::PyError) -> Wtf8Buf {
    match err.display_message() {
        crate::error::DisplayMessage::Text(msg) => msg,
        crate::error::DisplayMessage::FromExcObject => unreachable!("arg_err sets the message"),
    }
}

/// The error `raise ArgErr...(...)` raises.
fn arg_err(e: ArgErr) -> crate::PyError {
    let mut err = crate::PyError::type_error(e.getmsg_wtf8());
    err.set_arg_err(e.class());
    err
}

/// `space.finditem_str(w_kw_defs, signature.argnames[i])`
/// (`argument.py _match_signature`). `&str` is two words, so the look-inside
/// kwonly loop cannot pass a rustc fat pointer; this wrapper only forwards.
///
/// Returns `Ok(Some(v))` on a hit, `Ok(None)` on a miss, `Err` when a
/// colliding key `__eq__` raises — the same three outcomes as
/// `baseobjspace::finditem_str` / `finditem_str_named`.
///
/// Calls, in order:
/// - `type_methods::resolve_dict_backing` (`type_methods.rs`)
/// - `dictmultiobject::is_module_dict` / `w_module_dict_is_object_strategy`
///   (`dictmultiobject.rs`); else `is_dict` / `is_frozendict` (`pyobject.rs`)
///   plus `W_DictObject.dstrategy.strategy_kind()` (`dictmultiobject.rs`)
/// - object strategy: [`kwdefaults_storage_lookup_str_at`]
/// - otherwise `Signature::argname_at` (`gateway.rs`) →
///   `unicodeobject::prebuilt_str_storage`, then identity
///   `utf8_payload_wtf8` + `as_str_unchecked` into
///   `baseobjspace::finditem_str` (`baseobjspace.rs`) →
///   `finditem_str_named` → `ModuleDictStrategy::getitem_str` (`celldict.rs`)
///   or `w_dict_get_strategy().getitem_str_hashed` (`dictmultiobject.rs`)
pub(crate) fn kwdefaults_finditem_str_at(
    w_dict: PyObjectRef,
    signature: &crate::gateway::Signature,
    index: usize,
) -> Result<Option<PyObjectRef>, crate::PyError> {
    let _roots = pyre_object::gc_roots::push_roots();
    let mapping_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(w_dict);
    let backing = crate::type_methods::resolve_dict_backing(
        pyre_object::gc_roots::shadow_stack_get(mapping_slot),
    );
    if backing.is_null() {
        return Ok(None);
    }
    let backing_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(backing);
    let backing = pyre_object::gc_roots::shadow_stack_get(backing_slot);
    let may_eq = unsafe {
        if pyre_object::dictmultiobject::is_module_dict(backing) {
            pyre_object::dictmultiobject::w_module_dict_is_object_strategy(backing)
        } else if pyre_object::is_dict(backing) || pyre_object::is_frozendict(backing) {
            (*(backing as *const pyre_object::W_DictObject))
                .dstrategy
                .strategy_kind()
                == pyre_object::StrategyKind::Object
        } else {
            false
        }
    };
    if may_eq {
        return kwdefaults_storage_lookup_str_at(backing, signature, index);
    }
    let name = unsafe {
        pyre_object::unicodeobject::as_str_unchecked(pyre_object::unicodeobject::utf8_payload_wtf8(
            signature.argname_at(index),
        ))
    };
    crate::baseobjspace::finditem_str(backing, name)
}

/// One-word residual ABI for [`kwdefaults_finditem_str_at`].
/// `finditem_str_named_word`: hit is the object, miss is NULL, `Err`
/// publishes through [`crate::runtime_ops::jit_publish_residual_error_ref`].
pub(crate) fn kwdefaults_finditem_str_at_jit_abi(
    w_dict: PyObjectRef,
    signature: &crate::gateway::Signature,
    index: usize,
) -> PyObjectRef {
    match kwdefaults_finditem_str_at(w_dict, signature, index) {
        Ok(Some(v)) => v,
        Ok(None) => pyre_object::PY_NULL,
        Err(err) => crate::runtime_ops::jit_publish_residual_error_ref(err),
    }
}

/// [3.15-spec] `PyDict_GetItemRef(func->func_kwdefaults, varname, &def)`
/// (Python/ceval.c `initialize_locals`, read at v3.15.0 and v3.15.2) ↔ pypy3
/// `space.finditem_str`.  Storage-level
/// `getitem_str` on `resolve_dict_backing(w_kw_defs)`: a dict subclass
/// `__getitem__` / `__missing__` is never dispatched, while an error from a
/// colliding key's `__eq__` propagates.
/// measured: python3.15t 3.15.2 prints 1 / TypeError for a dict subclass
/// whose __getitem__ returns 999 / whose __missing__ returns 555; pypy3 prints 999 / 555
#[majit_macros::dont_look_inside]
fn kwdefaults_storage_lookup_str(
    w_dict: PyObjectRef,
    name: &str,
) -> Result<Option<PyObjectRef>, crate::PyError> {
    let _roots = pyre_object::gc_roots::push_roots();
    let mapping_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(w_dict);
    let backing = crate::type_methods::resolve_dict_backing(
        pyre_object::gc_roots::shadow_stack_get(mapping_slot),
    );
    if backing.is_null() {
        return Ok(None);
    }
    let backing_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(backing);
    match unsafe {
        pyre_object::dictmultiobject::w_dict_getitem_str_checked(
            pyre_object::gc_roots::shadow_stack_get(backing_slot),
            name,
        )
    } {
        Ok(Some(v)) => Ok(Some(v)),
        Ok(None) => Ok(None),
        Err(_) => Err(crate::baseobjspace::take_pending_hash_error()),
    }
}

/// Residual of `kwdefaults_storage_lookup_str(w_dict, argnames[i])`.
/// `&str` is two words; the look-inside kwonly-defaults loop cannot
/// pass a rustc fat pointer. Same `Result<Option<PyObjectRef>, PyError>`
/// as [`crate::baseobjspace::finditem_str_named`].
#[majit_macros::dont_look_inside]
pub(crate) fn kwdefaults_storage_lookup_str_at(
    w_dict: PyObjectRef,
    signature: &crate::gateway::Signature,
    index: usize,
) -> Result<Option<PyObjectRef>, crate::PyError> {
    kwdefaults_storage_lookup_str(w_dict, signature.argnames[index].as_ref())
}

/// One-word residual ABI for [`kwdefaults_storage_lookup_str_at`].
/// Same mapping as [`kwdefaults_finditem_str_at_jit_abi`].
pub(crate) fn kwdefaults_storage_lookup_str_at_jit_abi(
    w_dict: PyObjectRef,
    signature: &crate::gateway::Signature,
    index: usize,
) -> PyObjectRef {
    match kwdefaults_storage_lookup_str_at(w_dict, signature, index) {
        Ok(Some(v)) => v,
        Ok(None) => pyre_object::PY_NULL,
        Err(err) => crate::runtime_ops::jit_publish_residual_error_ref(err),
    }
}

/// Residual `ArgErrUnknownKwds` builder. `Wtf8Buf::new` / `text_w` stay
/// off the look-inside happy path.
#[majit_macros::dont_look_inside]
fn unknown_kwds_err(
    keyword_names_w_gc: *mut pyre_object::FixedObjectArray,
    mapping: &[i64; KWDS_MAPPING_CAP],
    mapping_len: usize,
    num_remainingkwds: usize,
) -> crate::PyError {
    let keyword_names_w = unsafe { &*keyword_names_w_gc };
    let mut name = Wtf8Buf::new();
    if num_remainingkwds == 1 {
        let mut i = 0usize;
        while i < keyword_names_w.len() {
            let w_n = keyword_names_w[i];
            if !mapping_contains(mapping.as_ptr(), mapping_len, i as i64) {
                if unsafe { pyre_object::is_str(w_n) } {
                    name = unsafe { pyre_object::w_str_get_wtf8(w_n) }.to_wtf8_buf();
                } else {
                    let tp = type_name_of(w_n);
                    return crate::PyError::type_error(crate::display::wtf8_format!(
                        "expected str, got ",
                        tp,
                        " object"
                    ));
                }
                break;
            }
            i += 1;
        }
    }
    arg_err(ArgErr::UnknownKwds {
        num_kwds: num_remainingkwds,
        kwd_name: name,
    })
}

/// Residual `ArgErrUnknownKwds` for a `Vec` mapping longer than
/// [`KWDS_MAPPING_CAP`].
#[majit_macros::dont_look_inside]
fn unknown_kwds_err_vec(
    keyword_names_w_gc: *mut pyre_object::FixedObjectArray,
    mapping: &[isize],
    num_remainingkwds: usize,
) -> crate::PyError {
    let keyword_names_w = unsafe { (&*keyword_names_w_gc).as_slice() };
    let mut name = Wtf8Buf::new();
    if num_remainingkwds == 1 {
        for i in 0..keyword_names_w.len() {
            let w_n = keyword_names_w[i];
            if !mapping.contains(&(i as isize)) {
                if unsafe { pyre_object::is_str(w_n) } {
                    name = unsafe { pyre_object::w_str_get_wtf8(w_n) }.to_wtf8_buf();
                } else {
                    let tp = type_name_of(w_n);
                    return crate::PyError::type_error(crate::display::wtf8_format!(
                        "expected str, got ",
                        tp,
                        " object"
                    ));
                }
                break;
            }
        }
    }
    arg_err(ArgErr::UnknownKwds {
        num_kwds: num_remainingkwds,
        kwd_name: name,
    })
}

/// Residual `ArgErrTooMany` / `ArgErrTooManyMethod` builder.
/// `argument.py` `ArgErrTooMany.__init__(signature, num_defaults, given,
/// kwonly_given)`: `_match_signature` already counted `kwonly_given`.
#[majit_macros::dont_look_inside]
fn too_many_args_err(
    signature: &crate::gateway::Signature,
    num_defaults: usize,
    given: usize,
    kwonly_given: usize,
    methodcall: bool,
) -> crate::PyError {
    if methodcall {
        arg_err(ArgErr::TooManyMethod {
            signature: signature.clone(),
            num_defaults,
            given,
            kwonly_given,
        })
    } else {
        arg_err(ArgErr::TooMany {
            signature: signature.clone(),
            num_defaults,
            given,
            kwonly_given,
        })
    }
}

/// Residual `ArgErrMissing` builder.
/// `argument.py` `Arguments._match_signature` appends boxed
/// `signature.argnames[i]` then raises `ArgErrMissing(missing, positional)`.
/// This residual converts each boxed name (`w_str_get_value_opt` /
/// `w_str_get_wtf8`) for `ArgErrMissing.__init__`.
#[majit_macros::dont_look_inside]
fn match_signature_missing_err(names_w: *mut FixedObjectArray, positional: bool) -> crate::PyError {
    let n = if names_w.is_null() {
        0
    } else {
        unsafe { (*names_w).len() }
    };
    let mut missing: Vec<String> = Vec::new();
    for i in 0..n {
        let w_name = unsafe { (*names_w).as_slice()[i] };
        debug_assert!(!w_name.is_null(), "missing-name slot is boxed");
        if w_name.is_null() {
            continue;
        }
        if let Some(s) = unsafe { pyre_object::w_str_get_value_opt(w_name) } {
            missing.push(s.to_string());
        } else {
            missing.push(unsafe { pyre_object::w_str_get_wtf8(w_name) }.to_string());
        }
    }
    arg_err(ArgErr::Missing {
        missing,
        positional,
    })
}

/// Copy `n` shadow-stack words starting at `base`. A for-loop, not an
/// iterator adapter: RPython has no closures, and `_match_signature`
/// must stay a graph the two-phase prepass can annotate.
pub(crate) fn copy_object_slice(src: &[PyObjectRef]) -> Vec<PyObjectRef> {
    let n = src.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(src[i]);
    }
    out
}

/// Copy `n` shadow-stack words starting at `base`. A for-loop, not an
/// iterator adapter: RPython has no closures. Always inlined so the
/// caller is not a param_slots callee of this get-loop.
#[inline(always)]
fn copy_shadow_range_to_vec(base: usize, n: usize) -> Vec<PyObjectRef> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(pyre_object::gc_roots::shadow_stack_get(base + i));
    }
    out
}

/// `pypy/interpreter/argument.py` `class ArgErr(Exception)` and its
/// subclasses (`ArgErrMissing`, `ArgErrTooMany`,
/// `ArgErrTooManyMethod`, `ArgErrMultipleValues`, `ArgErrUnknownKwds`,
/// `ArgErrPosonlyAsKwds`). `class ArgErrTooManyMethod(ArgErrTooMany)`
/// is the one nesting override; every other variant's parent is the
/// base `ArgErr`.
#[allow(non_upper_case_globals)]
pub const _exception_class_ArgErr: &str = "TooManyMethod(TooMany)";

/// pypy/interpreter/argument.py — `ArgErr` exception hierarchy.
///
/// PyPy declares `class ArgErr(Exception)` with abstract `getmsg()`
/// and 6 concrete subclasses (`ArgErrMissing`, `ArgErrTooMany`,
/// `ArgErrTooManyMethod`, `ArgErrMultipleValues`, `ArgErrUnknownKwds`,
/// `ArgErrPosonlyAsKwds`).  `_match_signature` / `_parse` / `parse_obj`
/// raise these and the surrounding `try/except ArgErr` arms reformat
/// the message via `oefmt(space.w_TypeError, "%s() %8", fnname,
/// e.getmsg())`.
///
/// Pyre folds the class hierarchy into a Rust enum with payload-only
/// variants — the six error shapes carry exactly the upstream
/// constructor parameters and `getmsg()` runs the per-variant
/// formatting line-by-line.
#[derive(Debug, Clone)]
pub enum ArgErr {
    /// argument.py `ArgErrMissing(missing, positional)`.
    /// Names are the boxed missing argnames; getmsg reads them.
    Missing {
        missing: Vec<String>,
        positional: bool,
    },
    /// argument.py `ArgErrTooMany(signature, num_defaults, given, kwonly_given)`.
    /// The variant stores the upstream `signature`.
    TooMany {
        signature: crate::gateway::Signature,
        num_defaults: usize,
        given: usize,
        kwonly_given: usize,
    },
    /// argument.py `ArgErrTooManyMethod` — same fields as
    /// `TooMany`, with appended "did you forget self?" hint when the
    /// signature shape suggests a missing self parameter.
    /// The variant stores the upstream `signature`.
    TooManyMethod {
        signature: crate::gateway::Signature,
        num_defaults: usize,
        given: usize,
        kwonly_given: usize,
    },
    /// argument.py `ArgErrMultipleValues(argname)` — `argname` is
    /// `space.text_w(w_name)`, the raw buffer.
    MultipleValues { argname: Wtf8Buf },
    /// argument.py:607-627 `ArgErrUnknownKwds(space, num_remainingkwds,
    /// keyword_names_w, kwds_mapping)`.  PyPy's ctor walks the
    /// keyword_names_w list to extract a single offending name when
    /// `num_remainingkwds == 1`; pyre stores the resolved name string
    /// directly so the formatter can stay free of space refs.
    UnknownKwds { num_kwds: usize, kwd_name: Wtf8Buf },
    /// argument.py `ArgErrPosonlyAsKwds(posonly_kwds)`.
    PosonlyAsKwds { posonly_kwds: Vec<String> },
}

impl ArgErr {
    fn class(&self) -> ArgErrClass {
        match self {
            ArgErr::Missing { .. } => ArgErrClass::Missing,
            ArgErr::TooMany { .. } => ArgErrClass::TooMany,
            ArgErr::TooManyMethod { .. } => ArgErrClass::TooManyMethod,
            ArgErr::MultipleValues { .. } => ArgErrClass::MultipleValues,
            ArgErr::UnknownKwds { .. } => ArgErrClass::UnknownKwds,
            ArgErr::PosonlyAsKwds { .. } => ArgErrClass::PosonlyAsKwds,
        }
    }

    /// pypy/interpreter/argument.py `ArgErrMissing.getmsg`,
    /// :562-580 `ArgErrTooMany.getmsg`, :589-595
    /// `ArgErrTooManyMethod.getmsg`, :603-605
    /// `ArgErrMultipleValues.getmsg`, :620-627
    /// `ArgErrUnknownKwds.getmsg`, :635-640
    /// `ArgErrPosonlyAsKwds.getmsg` — line-by-line ports.
    /// Same text as [`Self::getmsg`], keeping a lone surrogate in the
    /// unexpected-keyword name and the multiple-values argument name
    /// (`text_w` returns the raw buffer).
    /// Residual: `StringBuilder.append` has no arm for a `String`.
    #[majit_macros::dont_look_inside]
    pub fn getmsg_wtf8(&self) -> Wtf8Buf {
        match self {
            ArgErr::MultipleValues { argname } => {
                let mut msg = Wtf8Buf::from("got multiple values for argument '");
                msg.push_wtf8(argname);
                msg.push_str("'");
                msg
            }
            ArgErr::UnknownKwds {
                num_kwds: 1,
                kwd_name,
            } => {
                let mut msg = Wtf8Buf::new();
                msg.push_str("got an unexpected keyword argument '");
                msg.push_wtf8(kwd_name);
                msg.push_str("'");
                msg
            }
            other => {
                let mut msg = Wtf8Buf::new();
                msg.push_str(&other.getmsg());
                msg
            }
        }
    }

    #[majit_macros::dont_look_inside]
    pub fn getmsg(&self) -> String {
        match self {
            ArgErr::Missing {
                missing,
                positional,
            } => {
                // argument.py ArgErrMissing.getmsg — comma-and-or-and join.
                let mut arguments_str = String::new();
                let n = missing.len();
                for i in 0..n {
                    let arg = missing.as_slice()[i].as_str();
                    if i == 0 {
                        // empty separator
                    } else if i == n - 1 {
                        if n == 2 {
                            arguments_str.push_str(" and ");
                        } else {
                            arguments_str.push_str(", and ");
                        }
                    } else {
                        arguments_str.push_str(", ");
                    }
                    arguments_str.push('\'');
                    arguments_str.push_str(arg);
                    arguments_str.push('\'');
                }
                let kind_str = if *positional {
                    "positional"
                } else {
                    "keyword-only"
                };
                let mut msg = String::new();
                msg.push_str("missing ");
                msg.push_str(&n.to_string());
                msg.push_str(" required ");
                msg.push_str(kind_str);
                msg.push_str(" argument");
                if n != 1 {
                    msg.push('s');
                }
                msg.push_str(": ");
                msg.push_str(&arguments_str);
                msg
            }
            ArgErr::TooMany {
                signature,
                num_defaults,
                given,
                kwonly_given,
            } => format_too_many(
                signature.num_argnames(),
                *num_defaults,
                *given,
                *kwonly_given,
            ),
            ArgErr::TooManyMethod {
                signature,
                num_defaults,
                given,
                kwonly_given,
            } => format_too_many_method(
                signature.num_argnames(),
                signature.argnames.first().map(|name| name.as_ref()),
                *num_defaults,
                *given,
                *kwonly_given,
            ),
            ArgErr::MultipleValues { argname } => {
                let mut msg = String::new();
                msg.push_str("got multiple values for argument '");
                msg.push_str(&argname.to_string());
                msg.push('\'');
                msg
            }
            ArgErr::UnknownKwds { num_kwds, kwd_name } => {
                if *num_kwds == 1 {
                    let mut msg = String::new();
                    msg.push_str("got an unexpected keyword argument '");
                    msg.push_str(&kwd_name.to_string());
                    msg.push('\'');
                    msg
                } else {
                    let mut msg = String::new();
                    msg.push_str("got ");
                    msg.push_str(&num_kwds.to_string());
                    msg.push_str(" unexpected keyword arguments");
                    msg
                }
            }
            ArgErr::PosonlyAsKwds { posonly_kwds } => {
                // argument.py ArgErrPosonlyAsKwds.getmsg — always the plural
                // wording, even for a single name.
                let mut names = String::new();
                for i in 0..posonly_kwds.len() {
                    if i > 0 {
                        names.push_str(", ");
                    }
                    names.push_str(posonly_kwds.as_slice()[i].as_str());
                }
                let mut msg = String::new();
                msg.push_str("got some positional-only arguments passed as keyword arguments: '");
                msg.push_str(&names);
                msg.push('\'');
                msg
            }
        }
    }
}

/// pypy/interpreter/argument.py `ArgErrTooMany.getmsg`.
pub(crate) fn format_too_many(
    num_args: usize,
    num_defaults: usize,
    given: usize,
    kwonly_given: usize,
) -> String {
    let mut takes_str = String::new();
    if num_defaults > 0 {
        takes_str.push_str("from ");
        takes_str.push_str(&(num_args as isize - num_defaults as isize).to_string());
        takes_str.push_str(" to ");
        takes_str.push_str(&num_args.to_string());
        takes_str.push_str(" positional arguments");
    } else {
        takes_str.push_str(&num_args.to_string());
        takes_str.push_str(" positional argument");
        if num_args != 1 {
            takes_str.push('s');
        }
    }
    let mut given_str = String::new();
    if kwonly_given > 0 {
        given_str.push_str(&given.to_string());
        given_str.push_str(" positional argument");
        if given != 1 {
            given_str.push('s');
        }
        given_str.push_str(" (and ");
        given_str.push_str(&kwonly_given.to_string());
        given_str.push_str(" keyword-only argument");
        if kwonly_given != 1 {
            given_str.push('s');
        }
        given_str.push_str(") were");
    } else {
        given_str.push_str(&given.to_string());
        given_str.push(' ');
        if given != 1 {
            given_str.push_str("were");
        } else {
            given_str.push_str("was");
        }
    }
    let mut msg = String::new();
    msg.push_str("takes ");
    msg.push_str(&takes_str);
    msg.push_str(" but ");
    msg.push_str(&given_str);
    msg.push_str(" given");
    msg
}

/// pypy/interpreter/argument.py `ArgErrTooManyMethod.getmsg`: `ArgErrTooMany.getmsg` plus the
/// forgotten-self hint when exactly one positional too many was given and the first parameter is not `self`.
pub(crate) fn format_too_many_method(
    num_args: usize,
    first_argname: Option<&str>,
    num_defaults: usize,
    given: usize,
    kwonly_given: usize,
) -> String {
    let mut msg = format_too_many(num_args, num_defaults, given, kwonly_given);
    let first_is_self = match first_argname {
        Some(name) => name == "self",
        None => false,
    };
    if given == num_args + 1 && (num_args == 0 || !first_is_self) {
        msg.push_str(". Did you forget 'self' in the function definition?");
    }
    msg
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scope_item(scope: *mut FixedObjectArray, index: usize) -> PyObjectRef {
        unsafe { (*scope).as_slice()[index] }
    }

    /// `argument.py raise_type_error`: `w_function is None` vs the
    /// function-prefixed arm (scalar fallback through `object_functionstr`).
    #[test]
    fn raise_type_error_with_and_without_function() {
        let err = raise_type_error!(pyre_object::PY_NULL, "boom", &[]);
        assert_eq!(err.kind, crate::PyErrorKind::TypeError);
        assert_eq!(err.message_text(), "boom");

        crate::typedef::init_typeobjects();
        let func = pyre_object::w_int_new(7);
        let err = raise_type_error!(func, "needs an iterable", &[]);
        assert_eq!(err.kind, crate::PyErrorKind::TypeError);
        assert_eq!(err.message_text(), "7 needs an iterable");
    }

    /// `argument.py ArgErr.getmsg` branches: missing, multiple, unknown,
    /// pos-only-as-kw, too-many, and the method self-hint.
    #[test]
    fn arg_err_getmsg_branches() {
        assert_eq!(
            ArgErr::Missing {
                missing: vec!["x".to_string()],
                positional: true,
            }
            .getmsg(),
            "missing 1 required positional argument: 'x'",
        );
        assert_eq!(
            ArgErr::Missing {
                missing: vec!["a".to_string(), "b".to_string()],
                positional: false,
            }
            .getmsg(),
            "missing 2 required keyword-only arguments: 'a' and 'b'",
        );
        assert_eq!(
            ArgErr::Missing {
                missing: vec!["a".to_string(), "b".to_string(), "c".to_string()],
                positional: true,
            }
            .getmsg(),
            "missing 3 required positional arguments: 'a', 'b', and 'c'",
        );
        assert_eq!(
            ArgErr::MultipleValues {
                argname: Wtf8Buf::from("kwarg"),
            }
            .getmsg(),
            "got multiple values for argument 'kwarg'"
        );
        assert_eq!(
            ArgErr::UnknownKwds {
                num_kwds: 1,
                kwd_name: Wtf8Buf::from("wibble"),
            }
            .getmsg(),
            "got an unexpected keyword argument 'wibble'"
        );
        assert_eq!(
            ArgErr::UnknownKwds {
                num_kwds: 3,
                kwd_name: Wtf8Buf::new(),
            }
            .getmsg(),
            "got 3 unexpected keyword arguments"
        );
        // Always the plural wording, regardless of `posonly_kwds` length.
        assert_eq!(
            ArgErr::PosonlyAsKwds {
                posonly_kwds: vec!["a".to_string()],
            }
            .getmsg(),
            "got some positional-only arguments passed as keyword arguments: 'a'",
        );
        assert_eq!(
            ArgErr::PosonlyAsKwds {
                posonly_kwds: vec!["x".to_string(), "y".to_string()],
            }
            .getmsg(),
            "got some positional-only arguments passed as keyword arguments: 'x, y'",
        );

        let too_many = ArgErr::TooMany {
            signature: crate::gateway::Signature::new(vec!["x"], None, None, 0, 0),
            num_defaults: 0,
            given: 2,
            kwonly_given: 0,
        };
        assert_eq!(
            too_many.getmsg(),
            "takes 1 positional argument but 2 were given"
        );
        let with_defaults = ArgErr::TooMany {
            signature: crate::gateway::Signature::new(vec!["a", "b", "c"], None, None, 0, 0),
            num_defaults: 1,
            given: 4,
            kwonly_given: 0,
        };
        assert_eq!(
            with_defaults.getmsg(),
            "takes from 2 to 3 positional arguments but 4 were given",
        );

        let hinted = ArgErr::TooManyMethod {
            signature: crate::gateway::Signature::new(vec!["x"], None, None, 0, 0),
            num_defaults: 0,
            given: 2,
            kwonly_given: 0,
        }
        .getmsg();
        assert!(hinted.starts_with("takes 1 positional argument but 2 were given"));
        assert!(hinted.contains("Did you forget 'self'"));
        let suppressed = ArgErr::TooManyMethod {
            signature: crate::gateway::Signature::new(vec!["self", "x"], None, None, 0, 0),
            num_defaults: 0,
            given: 3,
            kwonly_given: 0,
        }
        .getmsg();
        assert!(!suppressed.contains("Did you forget"));
    }

    /// pypy/interpreter/argument.py `contains_w_names` —
    /// string equality match.
    #[test]
    fn contains_w_names_string_match() {
        let names = vec![pyre_object::w_str_new("a"), pyre_object::w_str_new("b")];
        assert!(contains_w_names(pyre_object::w_str_new("a"), &names));
        assert!(contains_w_names(pyre_object::w_str_new("b"), &names));
        assert!(!contains_w_names(pyre_object::w_str_new("c"), &names));
    }

    /// `contains_w_names` compares keyword names without requiring a `&str`
    /// view.
    #[test]
    fn surrogate_keyword_name_matches() {
        let mut name = rustpython_wtf8::Wtf8Buf::new();
        name.push(rustpython_wtf8::CodePoint::from_u32(0xD800).unwrap());
        let w_name = pyre_object::w_str_from_wtf8(name.clone());
        let existing = vec![pyre_object::w_str_from_wtf8(name.clone())];
        let new = vec![w_name];
        let values: Vec<PyObjectRef> = vec![pyre_object::w_int_new(1)];

        assert!(contains_w_names(w_name, &existing));
        let err = check_not_duplicate_kwargs(&existing, &new, &values, pyre_object::PY_NULL)
            .expect_err("should raise TypeError on duplicate");
        assert_eq!(err.kind, crate::PyErrorKind::TypeError);
        assert!(err.message_text().contains("got multiple values"));
    }

    /// `_check_not_duplicate_kwargs`: overlap raises TypeError; disjoint passes.
    #[test]
    fn check_not_duplicate_kwargs_overlap_and_disjoint() {
        let values: Vec<PyObjectRef> = vec![pyre_object::w_int_new(1)];
        let err = check_not_duplicate_kwargs(
            &[pyre_object::w_str_new("a")],
            &[pyre_object::w_str_new("a")],
            &values,
            pyre_object::PY_NULL,
        )
        .expect_err("should raise TypeError on duplicate");
        assert_eq!(err.kind, crate::PyErrorKind::TypeError);
        assert!(err.message_text().contains("got multiple values"));
        assert!(err.message_text().contains("'a'"));
        check_not_duplicate_kwargs(
            &[pyre_object::w_str_new("a")],
            &[pyre_object::w_str_new("b")],
            &values,
            pyre_object::PY_NULL,
        )
        .expect("disjoint names should pass");
    }

    /// `_check_not_duplicate_kwargs` `'%S'` is `space.str(w_key)`, not `%T`.
    #[test]
    fn check_not_duplicate_kwargs_non_str_key_uses_str() {
        let w_key = pyre_object::w_int_new(7);
        let existing = vec![w_key];
        let new = vec![w_key];
        let values: Vec<PyObjectRef> = vec![pyre_object::w_int_new(1)];
        let err = check_not_duplicate_kwargs(&existing, &new, &values, pyre_object::PY_NULL)
            .expect_err("should raise TypeError on duplicate");
        assert_eq!(err.kind, crate::PyErrorKind::TypeError);
        let msg = err.message_text();
        assert!(msg.contains("got multiple values"));
        assert!(msg.contains("'7'"), "got {msg:?}");
    }

    /// pypy/interpreter/argument.py `_combine_starargs_wrapped`:
    /// list extension via fixedview.
    #[test]
    fn combine_starargs_wrapped_extends_from_list() {
        let mut args: Vec<PyObjectRef> = vec![pyre_object::w_int_new(1)];
        let stararg =
            pyre_object::w_list_new(vec![pyre_object::w_int_new(2), pyre_object::w_int_new(3)]);
        combine_starargs_wrapped(&mut args, stararg, pyre_object::PY_NULL)
            .expect("list star arg should expand");
        assert_eq!(args.len(), 3);
        unsafe {
            assert_eq!(pyre_object::w_int_get_value(args[0]), 1);
            assert_eq!(pyre_object::w_int_get_value(args[1]), 2);
            assert_eq!(pyre_object::w_int_get_value(args[2]), 3);
        }
    }

    /// `_Py_Check_ArgsIterable` — non-iterable star arg surfaces
    /// "Value after * must be an iterable".
    ///
    /// Rejecting the operand runs `space.iter`, whose `__iter__` probe is a
    /// type-MRO `lookup`; that lookup needs `init_typeobjects()` to have
    /// populated the W_TypeObject MRO, and its hash-hook install is what
    /// enters the runtime thread this test's method-cache probe needs a GIL
    /// from.
    #[test]
    fn combine_starargs_wrapped_non_iterable_raises() {
        crate::typedef::init_typeobjects();
        let mut args: Vec<PyObjectRef> = vec![];
        let stararg = pyre_object::w_int_new(42); // ints aren't iterable
        let err = combine_starargs_wrapped(&mut args, stararg, pyre_object::PY_NULL)
            .expect_err("int star arg should raise TypeError");
        assert_eq!(err.kind, crate::PyErrorKind::TypeError);
        assert!(
            err.message_text()
                .contains("Value after * must be an iterable")
        );
    }

    /// pypy/interpreter/argument.py:172-338 `match_signature` happy
    /// path: 2 positional args fill `def f(a, b): pass`.
    #[test]
    fn match_signature_positional_pass_through() {
        let sig = crate::gateway::Signature::new(vec!["a", "b"], None, None, 0, 0);
        let args = [pyre_object::w_int_new(1), pyre_object::w_int_new(2)];
        let arguments = Arguments::positional_only(&args).unwrap();
        let scope = alloc_scope_array(sig.scope_length()).expect("scope array");
        assert!(matches!(
            arguments.match_signature(
                pyre_object::PY_NULL,
                scope,
                &sig,
                &[],
                pyre_object::PY_NULL,
                0,
            ),
            Ok(())
        ));
        unsafe {
            assert_eq!(pyre_object::w_int_get_value(scope_item(scope, 0)), 1);
            assert_eq!(pyre_object::w_int_get_value(scope_item(scope, 1)), 2);
        }
    }

    fn assert_arg_err(err: &crate::PyError, class: ArgErrClass, msg: &str) {
        assert_eq!(err.kind, crate::PyErrorKind::TypeError);
        assert_eq!(err.arg_err, class);
        assert_eq!(arg_err_getmsg(err), Wtf8Buf::from(msg));
    }

    /// pypy/interpreter/argument.py:289-300 `match_signature` raises
    /// `ArgErrTooMany` when avail > co_argcount.
    #[test]
    fn match_signature_too_many_args_raises() {
        let sig = crate::gateway::Signature::new(vec!["a"], None, None, 0, 0);
        let args = [
            pyre_object::w_int_new(1),
            pyre_object::w_int_new(2),
            pyre_object::w_int_new(3),
        ];
        let arguments = Arguments::positional_only(&args).unwrap();
        let scope = alloc_scope_array(sig.scope_length()).expect("scope array");
        match arguments.match_signature(
            pyre_object::PY_NULL,
            scope,
            &sig,
            &[],
            pyre_object::PY_NULL,
            0,
        ) {
            Err(err) => assert_arg_err(
                &err,
                ArgErrClass::TooMany,
                "takes 1 positional argument but 3 were given",
            ),
            Ok(()) => panic!("expected TooMany"),
        }
    }

    /// pypy/interpreter/argument.py:335-336 `match_signature` raises
    /// `ArgErrMissing` for missing positional arguments.
    #[test]
    fn match_signature_missing_positional_raises() {
        let sig = crate::gateway::Signature::new(vec!["a", "b"], None, None, 0, 0);
        let args = [pyre_object::w_int_new(1)];
        let arguments = Arguments::positional_only(&args).unwrap();
        let scope = alloc_scope_array(sig.scope_length()).expect("scope array");
        match arguments.match_signature(
            pyre_object::PY_NULL,
            scope,
            &sig,
            &[],
            pyre_object::PY_NULL,
            0,
        ) {
            Err(err) => assert_arg_err(
                &err,
                ArgErrClass::Missing,
                "missing 1 required positional argument: 'b'",
            ),
            Ok(()) => panic!("expected Missing"),
        }
    }

    fn leaked_arg_names(prefix: &str, n: usize) -> Vec<&'static str> {
        (0..n)
            .map(|i| Box::leak(format!("{prefix}{i}").into_boxed_str()) as &'static str)
            .collect()
    }

    /// `_match_signature` / `ArgErrMissing.__init__` lists every missing name,
    /// including a slot past index 64, for positional and keyword-only args.
    #[test]
    fn match_signature_missing_args_past_64_lists_both_names() {
        for (prefix, kwonly, expected) in [
            (
                "a",
                0usize,
                "missing 2 required positional arguments: 'a0' and 'a68'",
            ),
            (
                "k",
                70usize,
                "missing 2 required keyword-only arguments: 'k0' and 'k68'",
            ),
        ] {
            crate::test_hooks::install_hash_hook();
            let names = leaked_arg_names(prefix, 70);
            let sig = crate::gateway::Signature::new(names.clone(), None, None, kwonly, 0);
            let mut kw_names = Vec::new();
            let mut kw_values = Vec::new();
            for (i, name) in names.iter().enumerate() {
                if i == 0 || i == 68 {
                    continue;
                }
                kw_names.push(pyre_object::w_str_new(name));
                kw_values.push(pyre_object::w_int_new(1));
            }
            let arguments = Arguments::with_kw(&[], &kw_names, &kw_values).unwrap();
            let scope = alloc_scope_array(sig.scope_length()).expect(prefix);
            match arguments.match_signature(
                pyre_object::PY_NULL,
                scope,
                &sig,
                &[],
                pyre_object::PY_NULL,
                0usize,
            ) {
                Err(err) => {
                    assert_eq!(err.kind, crate::PyErrorKind::TypeError, "{prefix}");
                    assert_eq!(err.arg_err, ArgErrClass::Missing, "{prefix}");
                    assert_eq!(
                        arg_err_getmsg(&err),
                        rustpython_wtf8::Wtf8Buf::from(expected),
                        "{prefix}"
                    );
                }
                Ok(()) => panic!("{prefix}: expected Missing"),
            }
        }
    }

    /// pypy/interpreter/argument.py:223-234 `match_signature` collects
    /// extra positional args into the *vararg slot.
    #[test]
    fn match_signature_collects_vararg() {
        let sig = crate::gateway::Signature::new(vec!["a"], Some("rest"), None, 0, 0);
        let args = [
            pyre_object::w_int_new(1),
            pyre_object::w_int_new(2),
            pyre_object::w_int_new(3),
        ];
        let arguments = Arguments::positional_only(&args).unwrap();
        let scope = alloc_scope_array(sig.scope_length()).expect("scope array");
        assert!(matches!(
            arguments.match_signature(
                pyre_object::PY_NULL,
                scope,
                &sig,
                &[],
                pyre_object::PY_NULL,
                0,
            ),
            Ok(())
        ));
        unsafe {
            assert_eq!(pyre_object::w_int_get_value(scope_item(scope, 0)), 1);
            // vararg lives at index 1 (after the named args).
            assert_eq!(pyre_object::w_tuple_len(scope_item(scope, 1)), 2);
        }
    }

    /// `_match_signature` with `kwargname` and one exact-str keyword that
    /// names no parameter: `newdict(kwargs=True)` stays KwargsDictStrategy.
    #[test]
    fn match_signature_exact_str_kwarg_uses_kwargs_strategy() {
        crate::test_hooks::install_hash_hook();
        let sig = crate::gateway::Signature::new(vec![], None, Some("kw"), 0, 0);
        let names = [pyre_object::w_str_new("a")];
        let values = [pyre_object::w_int_new(1)];
        let arguments = Arguments::with_kw(&[], &names, &values).unwrap();
        let scope = alloc_scope_array(sig.scope_length()).expect("scope array");
        assert!(matches!(
            arguments.match_signature(
                pyre_object::PY_NULL,
                scope,
                &sig,
                &[],
                pyre_object::PY_NULL,
                0,
            ),
            Ok(())
        ));
        unsafe {
            assert_eq!(
                pyre_object::dictmultiobject::w_dict_get_strategy(scope_item(scope, 0))
                    .strategy_kind(),
                pyre_object::dictmultiobject::StrategyKind::Kwargs
            );
        }
    }

    /// Same shape with a str-subclass keyword: `_collect_keyword_args`
    /// `setitem`s that object (`KwargsDictStrategy.setitem` else-arm),
    /// and the kwargs dict promotes to object strategy.
    #[test]
    fn match_signature_str_subclass_kwarg_keeps_key_on_object_strategy() {
        crate::test_hooks::install_hash_hook();
        let _roots = pyre_object::gc_roots::push_roots();
        let w_class = pyre_object::w_type_new("StrSub", pyre_object::PY_NULL, std::ptr::null_mut());
        let w_class = pyre_object::gc_roots::pin_root(w_class);
        let subclass =
            pyre_object::w_str_subclass_from_wtf8(rustpython_wtf8::Wtf8Buf::from("a"), w_class);
        let subclass_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(subclass);
        let sig = crate::gateway::Signature::new(vec![], None, Some("kw"), 0, 0);
        let values = [pyre_object::w_int_new(1)];
        let names = [pyre_object::gc_roots::shadow_stack_get(subclass_slot)];
        let arguments = Arguments::with_kw(&[], &names, &values).unwrap();
        let scope = alloc_scope_array(sig.scope_length()).expect("scope array");
        assert!(matches!(
            arguments.match_signature(
                pyre_object::PY_NULL,
                scope,
                &sig,
                &[],
                pyre_object::PY_NULL,
                0,
            ),
            Ok(())
        ));
        let subclass = pyre_object::gc_roots::shadow_stack_get(subclass_slot);
        unsafe {
            assert_eq!(
                pyre_object::dictmultiobject::w_dict_get_strategy(scope_item(scope, 0))
                    .strategy_kind(),
                pyre_object::dictmultiobject::StrategyKind::Object
            );
            let items = pyre_object::dictmultiobject::w_dict_items(scope_item(scope, 0));
            assert_eq!(items.len(), 1);
            assert!(std::ptr::eq(items[0].0, subclass));
            assert_eq!(pyre_object::w_int_get_value(items[0].1), 1);
        }
    }

    /// pypy/interpreter/argument.py _match_keywords `match_keywords` matches
    /// keyword names against argnames + writes mapping.
    #[test]
    fn match_keywords_assigns_index() {
        let sig = crate::gateway::Signature::new(vec!["a", "b"], None, None, 0, 0);
        let names = unsafe {
            pyre_object::object_array::alloc_mro_block_gc_young(&[pyre_object::w_str_new("b")])
        };
        let mut mapping = [-1i64; KWDS_MAPPING_CAP];
        let remaining = match match_keywords(&sig, 0, 0, 0, names, &mut mapping, 2, true) {
            Ok(n) => n,
            Err(err) => panic!("kwarg name match should succeed, got {err:?}"),
        };
        assert_eq!(remaining, 0);
        // 'b' is signature index 1, slot 1 (= 1 - input_argcount=0)
        assert_eq!(mapping[0], -1);
        assert_eq!(mapping[1], 0);
    }

    /// pypy/interpreter/argument.py:474-484 `match_keywords` flags
    /// posonly conflict via `ArgErrPosonlyAsKwds`.
    #[test]
    fn match_keywords_posonly_conflict() {
        let sig = crate::gateway::Signature::new(vec!["a", "b"], None, None, 0, 1);
        let names = unsafe {
            pyre_object::object_array::alloc_mro_block_gc_young(&[pyre_object::w_str_new("a")])
        };
        let mut mapping = [-1i64; KWDS_MAPPING_CAP];
        match match_keywords(&sig, 0, 1, 0, names, &mut mapping, 2, true) {
            Err(err) => assert_arg_err(
                &err,
                ArgErrClass::PosonlyAsKwds,
                "got some positional-only arguments passed as keyword arguments: 'a'",
            ),
            Ok(n) => panic!("expected PosonlyAsKwds, got {n}"),
        }
    }

    /// pypy/interpreter/argument.py `_combine_starstarargs_wrapped`:
    /// dict expansion fills parallel name/value buffers.
    #[test]
    fn combine_starstarargs_wrapped_dict_expansion() {
        crate::test_hooks::install_hash_hook();
        let mut names: Vec<PyObjectRef> = vec![];
        let mut values: Vec<PyObjectRef> = vec![];
        let dict = pyre_object::dictmultiobject::w_dict_new();
        unsafe {
            pyre_object::w_dict_setitem_str(dict, "x", pyre_object::w_int_new(10));
            pyre_object::w_dict_setitem_str(dict, "y", pyre_object::w_int_new(20));
        }
        combine_starstarargs_wrapped(&mut names, &mut values, dict, pyre_object::PY_NULL)
            .expect("dict expansion should succeed");
        assert_eq!(names.len(), 2);
        assert_eq!(values.len(), 2);
    }

    /// `_combine_starstarargs_wrapped` on a dict whose only key is a str
    /// subclass returns that same object in the names buffer, with its value.
    #[test]
    fn combine_starstarargs_wrapped_keeps_str_subclass_key() {
        crate::test_hooks::install_hash_hook();
        let _roots = pyre_object::gc_roots::push_roots();
        let w_class = pyre_object::w_type_new("StrSub", pyre_object::PY_NULL, std::ptr::null_mut());
        let w_class = pyre_object::gc_roots::pin_root(w_class);
        let subclass =
            pyre_object::w_str_subclass_from_wtf8(rustpython_wtf8::Wtf8Buf::from("a"), w_class);
        let subclass_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(subclass);
        let value = pyre_object::w_int_new(1);
        let value_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(value);
        let dict = pyre_object::dictmultiobject::w_dict_new();
        let dict_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(dict);
        unsafe {
            pyre_object::dictmultiobject::w_dict_store(
                pyre_object::gc_roots::shadow_stack_get(dict_slot),
                pyre_object::gc_roots::shadow_stack_get(subclass_slot),
                pyre_object::gc_roots::shadow_stack_get(value_slot),
            );
        }
        let mut names: Vec<PyObjectRef> = vec![];
        let mut values: Vec<PyObjectRef> = vec![];
        combine_starstarargs_wrapped(
            &mut names,
            &mut values,
            pyre_object::gc_roots::shadow_stack_get(dict_slot),
            pyre_object::PY_NULL,
        )
        .expect("str subclass key should expand");
        assert_eq!(names.len(), 1);
        assert_eq!(values.len(), 1);
        assert!(std::ptr::eq(
            names[0],
            pyre_object::gc_roots::shadow_stack_get(subclass_slot)
        ));
        assert!(std::ptr::eq(
            values[0],
            pyre_object::gc_roots::shadow_stack_get(value_slot)
        ));
    }

    /// pypy/interpreter/argument.py `__init__` with `w_stararg`:
    /// star-arg list extends `arguments_w` in-place (Phase A.3 routes
    /// through `combine_starargs_wrapped`).
    #[test]
    fn new_with_w_stararg_extends_arguments_w() {
        let pos = [pyre_object::w_int_new(1)];
        let stararg =
            pyre_object::w_list_new(vec![pyre_object::w_int_new(2), pyre_object::w_int_new(3)]);
        let arguments = Arguments::new(pos.to_vec(), None, None, Some(stararg), None, false, None)
            .expect("star expansion should succeed");
        assert_eq!(arguments.arguments_w.len(), 3);
        unsafe {
            assert_eq!(pyre_object::w_int_get_value(arguments.arguments_w[0]), 1);
            assert_eq!(pyre_object::w_int_get_value(arguments.arguments_w[1]), 2);
            assert_eq!(pyre_object::w_int_get_value(arguments.arguments_w[2]), 3);
        }
    }

    /// `f(**{StrSub('a'): 1})` into `def f(**kw)`: `_combine_starstarargs_wrapped`
    /// keeps the subclass name, `_collect_keyword_args` stores it
    /// (`KwargsDictStrategy.setitem` else-arm), and the value lands in `**kw`.
    #[test]
    fn match_signature_starstar_str_subclass_key_lands_in_kwarg_dict() {
        crate::test_hooks::install_hash_hook();
        let _roots = pyre_object::gc_roots::push_roots();
        let w_class = pyre_object::w_type_new("StrSub", pyre_object::PY_NULL, std::ptr::null_mut());
        let w_class = pyre_object::gc_roots::pin_root(w_class);
        let subclass =
            pyre_object::w_str_subclass_from_wtf8(rustpython_wtf8::Wtf8Buf::from("a"), w_class);
        let subclass_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(subclass);
        let value = pyre_object::w_int_new(1);
        let value_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(value);
        let dict = pyre_object::dictmultiobject::w_dict_new();
        let dict_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(dict);
        unsafe {
            pyre_object::dictmultiobject::w_dict_store(
                pyre_object::gc_roots::shadow_stack_get(dict_slot),
                pyre_object::gc_roots::shadow_stack_get(subclass_slot),
                pyre_object::gc_roots::shadow_stack_get(value_slot),
            );
        }
        let arguments = Arguments::new(
            Vec::new(),
            None,
            None,
            None,
            Some(pyre_object::gc_roots::shadow_stack_get(dict_slot)),
            false,
            None,
        )
        .expect("starstar expansion should succeed");
        let sig = crate::gateway::Signature::new(vec![], None, Some("kw"), 0, 0);
        let scope = alloc_scope_array(sig.scope_length()).expect("scope array");
        assert!(matches!(
            arguments.match_signature(
                pyre_object::PY_NULL,
                scope,
                &sig,
                &[],
                pyre_object::PY_NULL,
                0,
            ),
            Ok(())
        ));
        let subclass = pyre_object::gc_roots::shadow_stack_get(subclass_slot);
        unsafe {
            assert_eq!(
                pyre_object::dictmultiobject::w_dict_get_strategy(scope_item(scope, 0))
                    .strategy_kind(),
                pyre_object::dictmultiobject::StrategyKind::Object
            );
            let items = pyre_object::dictmultiobject::w_dict_items(scope_item(scope, 0));
            assert_eq!(items.len(), 1);
            assert!(std::ptr::eq(items[0].0, subclass));
            assert_eq!(pyre_object::w_int_get_value(items[0].1), 1);
        }
    }

    /// pypy/interpreter/argument.py `__init__` with `w_starstararg`:
    /// star-star dict expands into the kwargs Vecs (Phase A.3 routes
    /// through `combine_starstarargs_wrapped`).
    #[test]
    fn new_with_w_starstararg_fills_kwargs() {
        crate::test_hooks::install_hash_hook();
        let pos = [pyre_object::w_int_new(1)];
        let dict = pyre_object::dictmultiobject::w_dict_new();
        unsafe {
            pyre_object::w_dict_setitem_str(dict, "k", pyre_object::w_int_new(99));
        }
        let arguments = Arguments::new(pos.to_vec(), None, None, None, Some(dict), false, None)
            .expect("starstar expansion should succeed");
        assert_eq!(arguments.arguments_w.len(), 1);
        let names = arguments
            .keyword_names_w
            .as_ref()
            .expect("kwargs should be Some");
        let values = arguments
            .keywords_w
            .as_ref()
            .expect("kwargs should be Some");
        assert_eq!(names.len(), 1);
        assert_eq!(values.len(), 1);
        unsafe {
            assert_eq!(pyre_object::w_str_get_wtf8(names[0]), "k");
            assert_eq!(pyre_object::w_int_get_value(values[0]), 99);
        }
    }

    /// pypy/interpreter/argument.py `replace_arguments` —
    /// returns a new Arguments with replaced positional list,
    /// keyword names/values shared (cloned in pyre).
    #[test]
    fn replace_arguments_preserves_kwargs() {
        let pos = [pyre_object::w_int_new(1)];
        let names = [pyre_object::w_str_new("k")];
        let values = [pyre_object::w_int_new(99)];
        let arguments = Arguments::with_kw(&pos, &names, &values).unwrap();
        let new_pos = vec![pyre_object::w_int_new(2), pyre_object::w_int_new(3)];
        let replaced = arguments.replace_arguments(new_pos).unwrap();
        assert_eq!(replaced.arguments_w.len(), 2);
        unsafe {
            assert_eq!(pyre_object::w_int_get_value(replaced.arguments_w[0]), 2);
            assert_eq!(pyre_object::w_int_get_value(replaced.arguments_w[1]), 3);
        }
        let names = replaced.keyword_names_w.as_ref().expect("kwargs preserved");
        assert_eq!(names.len(), 1);
    }

    /// pypy/interpreter/argument.py `prepend` — `[w_firstarg] + args_w`.
    #[test]
    fn prepend_inserts_at_front() {
        let pos = [pyre_object::w_int_new(2), pyre_object::w_int_new(3)];
        let arguments = Arguments::positional_only(&pos).unwrap();
        let prepended = arguments.prepend(pyre_object::w_int_new(1)).unwrap();
        assert_eq!(prepended.arguments_w.len(), 3);
        unsafe {
            assert_eq!(pyre_object::w_int_get_value(prepended.arguments_w[0]), 1);
            assert_eq!(pyre_object::w_int_get_value(prepended.arguments_w[1]), 2);
            assert_eq!(pyre_object::w_int_get_value(prepended.arguments_w[2]), 3);
        }
    }

    /// pypy/interpreter/argument.py `unpack` — returns
    /// (positional list, kwds dict).
    #[test]
    fn unpack_returns_args_and_kwds() {
        let pos = [pyre_object::w_int_new(10)];
        let names = [pyre_object::w_str_new("k")];
        let values = [pyre_object::w_int_new(99)];
        let arguments = Arguments::with_kw(&pos, &names, &values).unwrap();
        let (args_w, kwds_w) = arguments.unpack().expect("string keys are valid");
        assert_eq!(args_w.len(), 1);
        unsafe {
            assert_eq!(pyre_object::w_int_get_value(args_w[0]), 10);
        }
        assert_eq!(kwds_w.len(), 1);
        let v = kwds_w.get(&Wtf8Buf::from("k")).expect("key 'k' present");
        unsafe {
            assert_eq!(pyre_object::w_int_get_value(*v), 99);
        }
    }

    /// pypy/interpreter/argument.py:71-74 — `kwds_w[key] = value`
    /// overwrites on duplicate (RPython interp-level dict semantics).
    /// Hand-built duplicate keyword names collapse to the last value,
    /// matching PyPy's behaviour on the same hand-built input.
    #[test]
    fn unpack_overwrites_duplicate_keys() {
        let pos: [PyObjectRef; 0] = [];
        let names = [pyre_object::w_str_new("dup"), pyre_object::w_str_new("dup")];
        let values = [pyre_object::w_int_new(1), pyre_object::w_int_new(2)];
        let arguments = Arguments::with_kw(&pos, &names, &values).unwrap();
        let (_, kwds_w) = arguments.unpack().expect("string keys are valid");
        assert_eq!(kwds_w.len(), 1, "duplicate keys must collapse");
        let v = kwds_w
            .get(&Wtf8Buf::from("dup"))
            .expect("key 'dup' present");
        unsafe {
            // last-write-wins → expected value 2 (not 1).
            assert_eq!(pyre_object::w_int_get_value(*v), 2);
        }
    }

    /// pypy/interpreter/argument.py:74 `space.text_w(w_name)` raises
    /// TypeError when the keyword name is not a string; `unpack`
    /// propagates.
    #[test]
    fn unpack_non_string_key_returns_err() {
        let pos: [PyObjectRef; 0] = [];
        let names = [pyre_object::w_int_new(7)];
        let values = [pyre_object::w_int_new(42)];
        let arguments = Arguments::with_kw(&pos, &names, &values).unwrap();
        match arguments.unpack() {
            Ok(_) => panic!("non-string keyword name should TypeError"),
            Err(err) => {
                assert_eq!(err.kind, crate::PyErrorKind::TypeError);
                // baseobjspace.py `_typed_unwrap_error`:
                // `expected str, got <T> object`.
                assert!(err.message_text().contains("expected str"));
            }
        }
    }

    /// `unpack` keeps a lone-surrogate keyword name as WTF-8
    /// (`W_UnicodeObject.text_w` returns `self._utf8`).
    #[test]
    fn unpack_keeps_surrogate_keyword_name() {
        let mut name = Wtf8Buf::new();
        name.push(rustpython_wtf8::CodePoint::from_u32(0xD800).unwrap());
        let pos: [PyObjectRef; 0] = [];
        let names = [pyre_object::w_str_from_wtf8(name.clone())];
        let values = [pyre_object::w_int_new(2)];
        let arguments = Arguments::with_kw(&pos, &names, &values).unwrap();
        let (_, kwds_w) = arguments.unpack().expect("surrogate names stay WTF-8");
        assert_eq!(kwds_w.len(), 1);
        let v = kwds_w.get(&name).expect("surrogate key present");
        unsafe {
            assert_eq!(pyre_object::w_int_get_value(*v), 2);
        }
    }

    /// argument.py `__init__`: `_jit_few_keywords` is true when
    /// `keyword_names_w is None`. When the list is present it is
    /// `jit.isconstant(len(keyword_names_w))`; residual `isconstant` is
    /// false, so a present names list is not "few" until a trace sees a
    /// constant length.
    #[test]
    fn jit_few_keywords_follows_keyword_names_presence() {
        let pos = [pyre_object::w_int_new(1)];
        let arguments = Arguments::positional_only(&pos).unwrap();
        assert!(arguments.jit_few_keywords);
        let replaced = arguments
            .replace_arguments(vec![pyre_object::w_int_new(2)])
            .unwrap();
        assert!(replaced.jit_few_keywords);

        let pos: [PyObjectRef; 0] = [];
        let names = [pyre_object::w_str_new("k")];
        let values = [pyre_object::w_int_new(1)];
        let arguments = Arguments::with_kw(&pos, &names, &values).unwrap();
        assert!(!arguments.jit_few_keywords);
        let replaced = arguments.replace_arguments(Vec::new()).unwrap();
        assert!(!replaced.jit_few_keywords);
    }

    /// argument.py `__init__`: a present-but-empty `keyword_names_w`
    /// (`keywords=[]` / after `**{}`) is not `None`, so residual
    /// `isconstant(len(...))` is false.
    #[test]
    fn jit_few_keywords_false_for_present_empty_names_at_interp() {
        let arguments = Arguments::new(
            Vec::new(),
            Some(Vec::new()),
            Some(Vec::new()),
            None,
            None,
            false,
            None,
        )
        .expect("empty keyword lists need no star expansion");
        assert!(arguments.keyword_names_w.is_some());
        assert!(!arguments.jit_few_keywords);
        let replaced = arguments.replace_arguments(Vec::new()).unwrap();
        assert!(replaced.keyword_names_w.is_some());
        assert!(!replaced.jit_few_keywords);
    }

    /// argument.py `_combine_starstarargs_wrapped`: `**{}` assigns a
    /// present empty list, not None.
    #[test]
    fn empty_starstararg_leaves_present_empty_names() {
        crate::test_hooks::install_hash_hook();
        let dict = pyre_object::dictmultiobject::w_dict_new();
        let arguments = Arguments::new(Vec::new(), None, None, None, Some(dict), false, None)
            .expect("empty dict starstar should succeed");
        assert_eq!(arguments.keyword_names_w.as_ref().map(|s| s.len()), Some(0));
        assert!(!arguments.jit_few_keywords);
    }

    /// pypy/interpreter/argument.py `parse_into_scope` happy
    /// path: matches signature, returns scope_length.
    #[test]
    fn parse_into_scope_happy_path() {
        let sig = crate::gateway::Signature::new(vec!["a", "b"], None, None, 0, 0);
        let pos = [pyre_object::w_int_new(1), pyre_object::w_int_new(2)];
        let arguments = Arguments::positional_only(&pos).unwrap();
        let scope = alloc_scope_array(sig.scope_length()).expect("scope array");
        let scopelen = arguments
            .parse_into_scope(
                pyre_object::PY_NULL,
                scope,
                Wtf8::new("f"),
                &sig,
                &[],
                pyre_object::PY_NULL,
            )
            .expect("happy path should succeed");
        assert_eq!(scopelen, 2);
        unsafe {
            assert_eq!(pyre_object::w_int_get_value(scope_item(scope, 0)), 1);
            assert_eq!(pyre_object::w_int_get_value(scope_item(scope, 1)), 2);
        }
    }

    /// pypy/interpreter/argument.py `parse_into_scope` shape
    /// mismatch surfaces as TypeError with `<fnname>() ` prefix.
    #[test]
    fn parse_into_scope_shape_error_formats_fnname_prefix() {
        let sig = crate::gateway::Signature::new(vec!["a"], None, None, 0, 0);
        let pos = [pyre_object::w_int_new(1), pyre_object::w_int_new(2)];
        let arguments = Arguments::positional_only(&pos).unwrap();
        let scope = alloc_scope_array(sig.scope_length()).expect("scope array");
        let err = arguments
            .parse_into_scope(
                pyre_object::PY_NULL,
                scope,
                Wtf8::new("myfn"),
                &sig,
                &[],
                pyre_object::PY_NULL,
            )
            .expect_err("too many args should TypeError");
        assert_eq!(err.kind, crate::PyErrorKind::TypeError);
        assert!(err.message_text().starts_with("myfn() "));
    }

    /// `PyCode.funcrun` passes `func.qualname`. A lone surrogate in that
    /// text is part of the TypeError, not a replacement character.
    #[test]
    fn parse_into_scope_keeps_a_surrogate_in_fnname() {
        let sig = crate::gateway::Signature::new(vec!["a"], None, None, 0, 0);
        let pos = [pyre_object::w_int_new(1), pyre_object::w_int_new(2)];
        let arguments = Arguments::positional_only(&pos).unwrap();
        let scope = alloc_scope_array(sig.scope_length()).expect("scope array");
        let mut fnname = Wtf8Buf::new();
        fnname.push_str("q");
        fnname.push(rustpython_wtf8::CodePoint::from_u32(0xDCFF).unwrap());
        let err = arguments
            .parse_into_scope(
                pyre_object::PY_NULL,
                scope,
                &fnname,
                &sig,
                &[],
                pyre_object::PY_NULL,
            )
            .expect_err("too many args should TypeError");
        let mut prefix = fnname.clone();
        prefix.push_str("() ");
        assert!(err.message_wtf8().starts_with(&prefix));
    }

    /// `argument.py` `parse_obj`: "takes no keyword arguments" only when
    /// `posonlyargcount == num_argnames()` and `kwonlyargcount == 0`.
    #[test]
    fn parse_obj_unknown_kwds_named_param_vs_all_posonly() {
        let names = [pyre_object::w_str_new("x")];
        let values = [pyre_object::w_int_new(1)];
        let arguments = Arguments::with_kw(&[], &names, &values).unwrap();

        let named = crate::gateway::Signature::new(vec!["a"], None, None, 0, 0);
        let err = arguments
            .parse_obj(
                pyre_object::PY_NULL,
                "f",
                &named,
                &[],
                pyre_object::PY_NULL,
                0,
            )
            .expect_err("unknown kwarg should TypeError");
        assert_eq!(err.kind, crate::PyErrorKind::TypeError);
        assert_eq!(
            err.message_text(),
            "f() got an unexpected keyword argument 'x'"
        );

        let posonly = crate::gateway::Signature::new(vec!["a"], None, None, 0, 1);
        let err = arguments
            .parse_obj(
                pyre_object::PY_NULL,
                "f",
                &posonly,
                &[],
                pyre_object::PY_NULL,
                0,
            )
            .expect_err("unknown kwarg should TypeError");
        assert_eq!(err.kind, crate::PyErrorKind::TypeError);
        assert_eq!(err.message_text(), "f() takes no keyword arguments");
    }

    /// `_match_keywords` raises `ArgErrMultipleValues(space.text_w(w_name))`.
    /// A lone surrogate in that name stays in the TypeError.
    #[test]
    fn parse_obj_multiple_values_keeps_surrogate_argname() {
        let mut name = Wtf8Buf::new();
        name.push(rustpython_wtf8::CodePoint::from_u32(0xD800).unwrap());
        let w_name = pyre_object::w_str_from_wtf8(name.clone());
        // `Signature.argnames` is `&str`, so `find_w_argname` cannot index a
        // lone-surrogate parameter. Drive the match arm with a UTF-8 name
        // passed both positionally and by keyword, and `text_w` on `w_name`
        // for the surrogate payload `getmsg_wtf8` keeps.
        let sig = crate::gateway::Signature::new(vec!["a"], None, None, 0, 0);
        let arguments = Arguments::with_kw(
            &[pyre_object::w_int_new(1)],
            &[pyre_object::w_str_from_wtf8(Wtf8Buf::from("a"))],
            &[pyre_object::w_int_new(2)],
        )
        .unwrap();
        let err = arguments
            .parse_obj(
                pyre_object::PY_NULL,
                "f",
                &sig,
                &[],
                pyre_object::PY_NULL,
                0,
            )
            .expect_err("duplicate binding should TypeError");
        assert_eq!(err.kind, crate::PyErrorKind::TypeError);
        assert!(
            err.message_text()
                .contains("got multiple values for argument"),
            "expected MultipleValues TypeError, got {}",
            err.message_text()
        );

        let argname = crate::baseobjspace::text_wtf8_w(w_name)
            .expect("text_w keeps a lone surrogate")
            .to_wtf8_buf();
        let msg = ArgErr::MultipleValues { argname }.getmsg_wtf8();
        let needle = b"got multiple values for argument";
        assert!(
            msg.as_bytes()
                .windows(needle.len())
                .any(|window| window == needle),
            "MultipleValues message should name the argument, got {msg:?}"
        );
        assert!(
            msg.as_bytes()
                .windows(name.as_bytes().len())
                .any(|window| window == name.as_bytes()),
            "lone surrogate should survive in the TypeError text"
        );
    }

    /// `parse_into_scope`'s `except ArgErr` names the function in an error of
    /// the residual builders, and leaves a TypeError of the program alone.
    #[test]
    fn except_arg_err_names_the_function_in_a_shape_error_only() {
        crate::typedef::init_typeobjects();
        crate::test_hooks::install_hash_hook();
        let fnname = Wtf8::new("f");
        let err = match_keywords_multiple_values_err(pyre_object::w_str_new("z"));
        assert_arg_err(
            &err,
            ArgErrClass::MultipleValues,
            "got multiple values for argument 'z'",
        );
        let named = parse_into_scope_except_arg_err(fnname, err);
        // The renamed error is an ordinary TypeError.
        assert_arg_err(
            &named,
            ArgErrClass::NotArgErr,
            "f() got multiple values for argument 'z'",
        );

        let other = crate::PyError::type_error("no comparison");
        let other = parse_into_scope_except_arg_err(fnname, other);
        assert_arg_err(&other, ArgErrClass::NotArgErr, "no comparison");
    }

    /// The builtin path finds the parameter an `ArgErr` names from the call's
    /// own arguments.
    #[test]
    fn builtin_arg_err_names_a_later_parameter() {
        crate::typedef::init_typeobjects();
        crate::test_hooks::install_hash_hook();
        let sig = crate::gateway::Signature::new(vec!["a", "b", "c"], None, None, 0, 0);
        let v = pyre_object::w_int_new(1);
        for (pos, kw, defaults, msg) in [
            (
                &[v, v][..],
                "b",
                &[v][..],
                "argument for f() given by name ('b') and position (2)",
            ),
            (&[v], "c", &[], "f() missing required argument 'b' (pos 2)"),
        ] {
            let err = crate::call::parse_builtin_signature(
                &sig,
                "f",
                pos,
                &[pyre_object::w_str_new(kw)],
                &[v],
                Some(defaults),
                pyre_object::PY_NULL,
            )
            .expect_err("the call does not bind");
            assert_arg_err(&err, ArgErrClass::NotArgErr, msg);
        }
    }

    /// pypy/interpreter/argument.py `frompacked` builds
    /// Arguments from packed star args.
    #[test]
    fn frompacked_expands_w_args() {
        let w_args =
            pyre_object::w_list_new(vec![pyre_object::w_int_new(1), pyre_object::w_int_new(2)]);
        let arguments = Arguments::frompacked(Some(w_args), None).expect("frompacked");
        assert_eq!(arguments.arguments_w.len(), 2);
    }

    /// pypy/interpreter/argument.py `topacked` round-trips
    /// arguments_w through newtuple + newdict.
    #[test]
    fn topacked_round_trips() {
        crate::test_hooks::install_hash_hook();
        let pos = [pyre_object::w_int_new(1), pyre_object::w_int_new(2)];
        let names = [pyre_object::w_str_new("k")];
        let values = [pyre_object::w_int_new(99)];
        let arguments = Arguments::with_kw(&pos, &names, &values).unwrap();
        let (w_args, w_kwds) = arguments.topacked().expect("topacked");
        unsafe {
            assert_eq!(pyre_object::w_tuple_len(w_args), 2);
            assert!(pyre_object::is_dict(w_kwds));
        }
    }

    /// A refused `alloc_mro_block_gc` leaves MemoryError pending; freeze
    /// returns that error instead of a usable `Arguments` with a null list.
    #[test]
    fn freeze_gc_arrays_returns_memory_error_when_gc_array_malloc_fails() {
        use std::cell::Cell;
        let _hook_lock = pyre_object::gc_hook::hook_test_guard();
        // `fetch_memory_error` builds `OperationError(w_MemoryError, w_None)`;
        // the class table is filled by `init_typeobjects`.
        crate::typedef::init_typeobjects();
        let _ctx = crate::PyExecutionContext::default();
        // The occurred hook is process-global; a per-thread flag keeps a
        // concurrently running test from reading this test's pending
        // MemoryError and treating its own allocation as failed.
        thread_local! {
            static PENDING: Cell<bool> = const { Cell::new(false) };
        }
        fn raise() {
            PENDING.with(|p| p.set(true));
        }
        fn occurred() -> bool {
            PENDING.with(Cell::get)
        }
        fn refuse_object_array(type_id: u32, payload_size: usize) -> pyre_object::gc_hook::GCREF {
            if type_id == pyre_object::object_array::PY_OBJECT_ARRAY_GC_TYPE_ID {
                return std::ptr::null_mut();
            }
            // `fetch_memory_error` mallocs the `PyError` wrapper through the
            // nursery hook while MemoryError is already pending. Fail only
            // the object-array request; every other type gets a headered
            // host block so that wrapper can be built.
            let header = majit_gc::header::GcHeader::SIZE;
            let total = header.saturating_add(payload_size.max(1));
            let layout =
                std::alloc::Layout::from_size_align(total, majit_gc::header::GcHeader::ALIGN)
                    .expect("object-array refuse-hook host layout");
            unsafe {
                let raw = std::alloc::alloc_zeroed(layout);
                if raw.is_null() {
                    std::alloc::handle_alloc_error(layout);
                }
                *(raw as *mut majit_gc::header::GcHeader) =
                    majit_gc::header::GcHeader::new(type_id);
                raw.add(header) as pyre_object::gc_hook::GCREF
            }
        }
        struct ClearRaise;
        impl Drop for ClearRaise {
            fn drop(&mut self) {
                majit_gc::set_active_raise_memory_error(None);
                majit_gc::set_active_exception_occurred(None);
            }
        }
        PENDING.with(|p| p.set(false));
        majit_gc::set_active_raise_memory_error(Some(raise));
        majit_gc::set_active_exception_occurred(Some(occurred));
        let _clear_raise = ClearRaise;
        let value = pyre_object::w_int_new(1);
        pyre_object::gc_hook::register_gc_alloc_stable_hook(refuse_object_array);
        pyre_object::gc_hook::register_gc_alloc_hook(refuse_object_array);
        let err = match Arguments::from_owned_vecs(vec![value], None, None, true, false) {
            Err(err) => err,
            Ok(_) => panic!("object-array malloc must fail"),
        };
        assert_eq!(err.kind, crate::PyErrorKind::MemoryError);
        pyre_object::gc_hook::clear_gc_alloc_stable_hook();
        pyre_object::gc_hook::clear_gc_alloc_hook();
        PENDING.with(|p| p.set(false));
        majit_gc::set_active_raise_memory_error(None);
        majit_gc::set_active_exception_occurred(None);
    }

    #[test]
    fn fill_and_freeze_from_shadow_pins_populates_vecs_and_gc_twins() {
        let _roots = pyre_object::gc_roots::push_roots();
        let a0 = pyre_object::w_int_new(11);
        let a1 = pyre_object::w_str_new("pos");
        let k0 = pyre_object::w_str_new("kw");
        let v0 = pyre_object::w_int_new(22);

        let args_base = pyre_object::gc_roots::pin_roots(&[a0, a1]);
        let names_base = pyre_object::gc_roots::pin_roots(&[k0]);
        let values_base = pyre_object::gc_roots::pin_roots(&[v0]);

        let mut no_kw = Arguments {
            arguments_w: Vec::new(),
            keyword_names_w: None,
            keywords_w: None,
            jit_few_keywords: true,
            methodcall: false,
            arguments_w_gc: std::ptr::null_mut(),
            keyword_names_w_gc: std::ptr::null_mut(),
            keywords_w_gc: std::ptr::null_mut(),
        };
        no_kw
            .fill_and_freeze_from_shadow_pins(args_base, 2, names_base, values_base, 0, false)
            .expect("empty-kwargs pin fill");
        assert_eq!(no_kw.arguments_w, vec![a0, a1]);
        assert!(no_kw.keyword_names_w.is_none());
        assert!(no_kw.keywords_w.is_none());
        unsafe {
            assert_eq!((*no_kw.arguments_w_gc).as_slice(), &[a0, a1]);
            assert_eq!((*no_kw.keyword_names_w_gc).len(), 0);
            assert_eq!((*no_kw.keywords_w_gc).len(), 0);
        }

        let mut with_kw = Arguments {
            arguments_w: Vec::new(),
            keyword_names_w: None,
            keywords_w: None,
            jit_few_keywords: true,
            methodcall: true,
            arguments_w_gc: std::ptr::null_mut(),
            keyword_names_w_gc: std::ptr::null_mut(),
            keywords_w_gc: std::ptr::null_mut(),
        };
        with_kw
            .fill_and_freeze_from_shadow_pins(args_base, 2, names_base, values_base, 1, true)
            .expect("with-kwargs pin fill");
        assert_eq!(with_kw.arguments_w, vec![a0, a1]);
        assert_eq!(with_kw.keyword_names_w.as_deref(), Some(&[k0][..]));
        assert_eq!(with_kw.keywords_w.as_deref(), Some(&[v0][..]));
        unsafe {
            assert_eq!((*with_kw.arguments_w_gc).as_slice(), &[a0, a1]);
            assert_eq!((*with_kw.keyword_names_w_gc).as_slice(), &[k0]);
            assert_eq!((*with_kw.keywords_w_gc).as_slice(), &[v0]);
        }
    }

    #[test]
    fn jit_trace_fnaddrs_binds_arguments_residual_methods() {
        let fnaddrs = crate::jit_fnaddr::jit_trace_fnaddrs();
        for suffix in [
            "::Arguments::fill_and_freeze_from_shadow_pins",
            "::Arguments::call_function_with_kwargs",
        ] {
            let entry = fnaddrs
                .iter()
                .find(|(path, _)| path.ends_with(suffix))
                .unwrap_or_else(|| panic!("missing jit_trace_fnaddrs binding for {suffix}"));
            assert_ne!(
                entry.1, 0,
                "jit_trace_fnaddrs binding for {suffix} must be nonzero"
            );
        }
    }

    /// Run `body` while nursery mallocs of `refused_type_id` fail. `setup`
    /// runs before the hook is installed. Other type ids get a headered
    /// host block so `fetch_memory_error` can still build the `PyError`
    /// wrapper.
    fn with_refused_type<S, R>(
        refused_type_id: u32,
        setup: impl FnOnce() -> S,
        body: impl FnOnce(S) -> R,
    ) -> R {
        use std::cell::Cell;
        let _hook_lock = pyre_object::gc_hook::hook_test_guard();
        crate::typedef::init_typeobjects();
        let _ctx = crate::PyExecutionContext::default();
        thread_local! {
            static PENDING: Cell<bool> = const { Cell::new(false) };
            static REFUSED: Cell<u32> = const { Cell::new(0) };
        }
        fn raise() {
            PENDING.with(|p| p.set(true));
        }
        fn occurred() -> bool {
            PENDING.with(Cell::get)
        }
        fn refuse(type_id: u32, payload_size: usize) -> pyre_object::gc_hook::GCREF {
            if type_id == REFUSED.with(Cell::get) {
                return std::ptr::null_mut();
            }
            let header = majit_gc::header::GcHeader::SIZE;
            let total = header.saturating_add(payload_size.max(1));
            let layout =
                std::alloc::Layout::from_size_align(total, majit_gc::header::GcHeader::ALIGN)
                    .expect("refuse-hook host layout");
            unsafe {
                let raw = std::alloc::alloc_zeroed(layout);
                if raw.is_null() {
                    std::alloc::handle_alloc_error(layout);
                }
                *(raw as *mut majit_gc::header::GcHeader) =
                    majit_gc::header::GcHeader::new(type_id);
                raw.add(header) as pyre_object::gc_hook::GCREF
            }
        }
        struct ClearRaise;
        impl Drop for ClearRaise {
            fn drop(&mut self) {
                majit_gc::set_active_raise_memory_error(None);
                majit_gc::set_active_exception_occurred(None);
            }
        }
        let prepared = setup();
        REFUSED.with(|c| c.set(refused_type_id));
        PENDING.with(|p| p.set(false));
        majit_gc::set_active_raise_memory_error(Some(raise));
        majit_gc::set_active_exception_occurred(Some(occurred));
        let _clear_raise = ClearRaise;
        pyre_object::gc_hook::register_gc_alloc_stable_hook(refuse);
        pyre_object::gc_hook::register_gc_alloc_hook(refuse);
        pyre_object::gc_hook::register_gc_alloc_collecting_hook(refuse);
        let result = body(prepared);
        pyre_object::gc_hook::clear_gc_alloc_collecting_hook();
        pyre_object::gc_hook::clear_gc_alloc_stable_hook();
        pyre_object::gc_hook::clear_gc_alloc_hook();
        PENDING.with(|p| p.set(false));
        REFUSED.with(|c| c.set(0));
        majit_gc::set_active_raise_memory_error(None);
        majit_gc::set_active_exception_occurred(None);
        result
    }

    /// `_parse` with empty positionals while mallocs of `refused_type_id`
    /// fail.
    fn parse_err_with_refused_type(
        refused_type_id: u32,
        sig: &crate::gateway::Signature,
    ) -> crate::PyError {
        with_refused_type(
            refused_type_id,
            || Arguments::positional_only(&[]).unwrap(),
            |arguments| match arguments._parse(
                pyre_object::PY_NULL,
                sig,
                &[],
                pyre_object::PY_NULL,
                0,
            ) {
                Err(err) => err,
                Ok(_) => panic!("malloc must fail with MemoryError"),
            },
        )
    }

    /// `ll_newlist` propagates a failed malloc: the refused items block is
    /// null with MemoryError pending, not a host block.
    #[test]
    fn tuple_items_alloc_returns_null_when_gc_array_malloc_fails() {
        let (is_null, pending) = with_refused_type(
            pyre_object::object_array::PY_OBJECT_ARRAY_GC_TYPE_ID,
            || (),
            |()| {
                let block = unsafe { crate::baseobjspace::tuple_ll_newlist(3) };
                (
                    block.is_null(),
                    pyre_object::gc_hook::gc_alloc_failed_pending(),
                )
            },
        );
        assert!(is_null);
        assert!(pending);
    }

    /// `MATCH_KEYS` builds its result tuple with `space.newtuple`, whose
    /// failed malloc raises MemoryError.
    #[test]
    fn match_keys_returns_memory_error_when_result_malloc_fails() {
        let result = with_refused_type(
            pyre_object::object_array::PY_OBJECT_ARRAY_GC_TYPE_ID,
            || (pyre_object::w_dict_new(), pyre_object::w_tuple_new(vec![])),
            |(subject, keys)| crate::opcode_ops::match_keys_value(subject, keys).map(|_| ()),
        );
        let err = result.expect_err("the result tuple malloc must fail");
        assert_eq!(err.kind, crate::PyErrorKind::MemoryError);
    }

    /// `descr_new_base_exception` stores `args_w` after building it, so a
    /// failed list malloc raises MemoryError before the instance exists.
    #[test]
    fn unicode_encode_error_new_returns_memory_error_when_args_malloc_fails() {
        let result = with_refused_type(
            pyre_object::object_array::PY_OBJECT_ARRAY_GC_TYPE_ID,
            || {
                [
                    pyre_object::interp_exceptions::lookup_exc_class_for_kind(
                        pyre_object::interp_exceptions::ExcKind::UnicodeEncodeError,
                    ),
                    pyre_object::w_str_new("ascii"),
                    pyre_object::w_str_new("x"),
                    pyre_object::w_int_new(0),
                    pyre_object::w_int_new(1),
                    pyre_object::w_str_new("reason"),
                ]
            },
            |args| {
                crate::builtins::__majit_wrap_exc_unicode_encode_error_descr_new(&args).map(|_| ())
            },
        );
        let err = result.expect_err("the args_w malloc must fail");
        assert_eq!(err.kind, crate::PyErrorKind::MemoryError);
    }

    /// `_parse` `scope_w = [None] * scopelen` is `_ll_malloc_varsize`
    /// (`allocated_or_raise`). A refused nursery array leaves MemoryError
    /// pending and returns that `PyError` instead of aborting.
    #[test]
    fn parse_scope_alloc_returns_memory_error_when_gc_array_malloc_fails() {
        let names = leaked_arg_names("p", 128);
        let sig = crate::gateway::Signature::new(names, None, None, 0, 0);
        let err = parse_err_with_refused_type(
            pyre_object::object_array::PY_OBJECT_ARRAY_GC_TYPE_ID,
            &sig,
        );
        assert_eq!(err.kind, crate::PyErrorKind::MemoryError);
    }

    /// `_match_signature` boxes each missing name with `w_str_from_storage`.
    /// A refused `W_UnicodeObject` malloc leaves MemoryError pending and
    /// returns that `PyError` instead of an empty name. The hook refuses
    /// only `W_UNICODE_GC_TYPE_ID`; object-array scope/names allocations
    /// still succeed.
    #[test]
    fn match_signature_missing_name_boxing_returns_memory_error_when_str_alloc_fails() {
        let sig = crate::gateway::Signature::new(vec!["a"], None, None, 0, 0);
        let err =
            parse_err_with_refused_type(pyre_object::unicodeobject::W_UNICODE_GC_TYPE_ID, &sig);
        assert_eq!(err.kind, crate::PyErrorKind::MemoryError);
    }

    /// `_collect_keyword_args`: a refused append raises MemoryError and stores nothing.
    #[test]
    fn collect_keyword_args_returns_memory_error_when_an_append_is_refused() {
        let (result, len) = with_refused_type(
            pyre_object::object_array::PY_OBJECT_ARRAY_GC_TYPE_ID,
            || {
                (
                    Arguments::with_kw(
                        &[],
                        &[pyre_object::w_str_new("a")],
                        &[pyre_object::w_int_new(1)],
                    )
                    .unwrap(),
                    pyre_object::dictmultiobject::w_dict_new_kwargs(),
                )
            },
            |(arguments, dict)| {
                (
                    collect_keyword_args(
                        arguments.keyword_names_w_gc,
                        arguments.keywords_w_gc,
                        dict,
                        &[-1; KWDS_MAPPING_CAP],
                        0,
                        false,
                    ),
                    unsafe { pyre_object::w_dict_len(dict) },
                )
            },
        );
        let err = result.expect_err("the append malloc must fail");
        assert_eq!(err.kind, crate::PyErrorKind::MemoryError);
        assert_eq!(len, 0);
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_interpreter__argument.rs"
    ));
}
