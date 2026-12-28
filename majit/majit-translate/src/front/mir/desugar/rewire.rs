//! Result/`map_err` / try-successor rewiring of core callees.
//!
//! Nested `(ptr, len)` 2-tuple items of a shaped tuple allocate and
//! field-write through the inner tuple's own owner
//! (`rtuple.py` `TupleRepr.newtuple` / `getitem_internal`).

use super::*;

/// `FunctionDesc.cachedgraph` copy: `{leaf}__spec_{readable}_{hash}`.
/// The template path is what the core-callee predicates match.
fn template_leaf_path(path: &str) -> std::borrow::Cow<'_, str> {
    let Some((parent, leaf)) = path.rsplit_once("::") else {
        return std::borrow::Cow::Borrowed(crate::front::clause_spec::template_callable_leaf(path));
    };
    let stem = crate::front::clause_spec::template_callable_leaf(leaf);
    if stem == leaf {
        std::borrow::Cow::Borrowed(path)
    } else {
        std::borrow::Cow::Owned(format!("{parent}::{stem}"))
    }
}

/// Method leaf of a `FunctionDesc.cachedgraph` specialization or residual instance.
fn template_method_leaf(name: &str) -> &str {
    crate::front::clause_spec::template_callable_leaf(name)
}

/// `core::result::<Impl>::map_err` / `std::result::Result::map_err`.
///
/// The leaf name `map_err` is not enough: an extension trait can publish
/// the same method on `Result` and Charon still emits `CallTarget::Method`.
/// Gate on the resolved callee path so a foreign `map_err` stays residual.
/// A specialized copy keeps that path with a `cachedgraph` leaf.
pub(in crate::front::mir) fn is_core_result_map_err_path(path: &str) -> bool {
    matches!(
        template_leaf_path(path)
            .split("::")
            .collect::<Vec<_>>()
            .as_slice(),
        ["core" | "std", "result", "<Impl>" | "Result", "map_err"]
            | ["result", "<Impl>" | "Result", "map_err"]
    )
}

pub(crate) fn is_core_clone_impls_clone_path(path: &str) -> bool {
    matches!(
        template_leaf_path(path)
            .split("::")
            .collect::<Vec<_>>()
            .as_slice(),
        ["core", "clone", "impls", "<Impl>", "clone"]
    )
}

/// `<Option<T> as core::clone::Clone>::clone`.
pub(crate) fn is_core_option_clone_path(path: &str) -> bool {
    matches!(
        template_leaf_path(path)
            .split("::")
            .collect::<Vec<_>>()
            .as_slice(),
        ["core", "option", "<Impl>", "clone"]
    )
}

pub(crate) fn is_core_default_path(path: &str) -> bool {
    matches!(
        template_leaf_path(path)
            .split("::")
            .collect::<Vec<_>>()
            .as_slice(),
        ["core", "default", "<Impl>", "default"] | ["core", "ptr", "mut_ptr", "<Impl>", "default"]
    )
}

/// `<T as core::hash::Hash>::hash`. The i64 impl is `s.write_i64(*self)`.
pub(crate) fn is_core_hash_hash_path(path: &str) -> bool {
    matches!(
        template_leaf_path(path)
            .split("::")
            .collect::<Vec<_>>()
            .as_slice(),
        ["core" | "std", "hash", "<Impl>", "hash"]
            | ["core" | "std", "hash", "impls", "<Impl>", "hash"]
            | ["core" | "std", "hash", "Hash", "hash"]
    )
}

/// `BuildHasher::build_hasher`. `BuildHasherDefault<H>` is `H::default()`.
pub(crate) fn is_core_build_hasher_build_hasher_path(path: &str) -> bool {
    matches!(
        template_leaf_path(path)
            .split("::")
            .collect::<Vec<_>>()
            .as_slice(),
        ["core" | "std", "hash", "<Impl>", "build_hasher"]
            | [
                "core" | "std",
                "hash",
                "BuildHasherDefault",
                "<Impl>",
                "build_hasher"
            ]
            | ["core" | "std", "hash", "BuildHasher", "build_hasher"]
    )
}

/// `Hasher::finish`. `IntKeyHasher::finish` is the identity of `write_i64`
/// (`rint.py` `ll_hash_int`).
pub(crate) fn is_core_hasher_finish_path(path: &str) -> bool {
    matches!(
        template_leaf_path(path)
            .split("::")
            .collect::<Vec<_>>()
            .as_slice(),
        ["core" | "std", "hash", "<Impl>", "finish"] | ["core" | "std", "hash", "Hasher", "finish"]
    )
}

/// `impl Default for String` in `alloc::string`. Distinct from
/// [`is_core_default_path`] and from the lookalike
/// `core::default::Default::default`.
pub(crate) fn is_alloc_string_default_path(path: &str) -> bool {
    matches!(
        template_leaf_path(path)
            .split("::")
            .collect::<Vec<_>>()
            .as_slice(),
        ["alloc", "string", "<Impl>" | "String", "default"]
    )
}

/// `String::new` / `alloc::string::<Impl>::new`. Empty rstr `STR`, same
/// cell as [`is_alloc_string_default_path`]. Distinct from `String::from`.
/// A builder-mode accumulator still uses `__majit_stringbuilder_new`.
pub(crate) fn is_alloc_string_new_path(path: &str) -> bool {
    matches!(
        template_leaf_path(path)
            .split("::")
            .collect::<Vec<_>>()
            .as_slice(),
        ["alloc", "string", "<Impl>" | "String", "new"]
    )
}

/// `<(A, B, …) as Default>::default` — Charon spells the tuple impl as
/// `core::tuple::<Impl>::default`. Distinct from [`is_core_default_path`]
/// (scalar / thin-pointer `core::default::<Impl>::default`).
pub(crate) fn is_core_tuple_default_path(path: &str) -> bool {
    matches!(
        template_leaf_path(path)
            .split("::")
            .collect::<Vec<_>>()
            .as_slice(),
        ["core", "tuple", "<Impl>", "default"]
    )
}

fn is_core_ptr_offset_impl_segment(seg: &str) -> bool {
    seg == "<Impl>" || seg.starts_with("{impl")
}

fn is_core_ptr_offset_path(path: &str, leaf: &str) -> bool {
    let owned = template_leaf_path(path);
    let parts: Vec<&str> = owned.split("::").collect();
    match parts.as_slice() {
        [
            "core" | "std",
            "ptr",
            "mut_ptr" | "const_ptr",
            impl_seg,
            method,
        ] if is_core_ptr_offset_impl_segment(impl_seg) && *method == leaf => true,
        _ => false,
    }
}

pub(in crate::front::mir) fn is_core_ptr_add_path(path: &str) -> bool {
    is_core_ptr_offset_path(path, "add")
}

pub(in crate::front::mir) fn is_core_ptr_sub_path(path: &str) -> bool {
    is_core_ptr_offset_path(path, "sub")
}

/// `<*mut T>::offset_from` / `<*const T>::offset_from`.
///
/// Charon `name_path` may keep the monomorph as a trailing Instantiated
/// segment (`offset_from::<*mut T>`); residual FunctionPath / fnaddr keys
/// use that spelling. Strip it the way [`is_core_ptr_write_path`] does.
pub(in crate::front::mir) fn is_core_ptr_offset_from_path(path: &str) -> bool {
    let path = match path.rsplit_once("::") {
        Some((parent, last)) if last.starts_with('<') && last.ends_with('>') => parent,
        _ => path,
    };
    matches!(
        path.split("::").collect::<Vec<_>>().as_slice(),
        [
            "core",
            "ptr",
            "mut_ptr" | "const_ptr",
            "<Impl>",
            "offset_from"
        ]
    )
}

pub(in crate::front::mir) fn is_core_ptr_write_path(path: &str) -> bool {
    // Charon `name_path` drops Instantiated (`write`); residual
    // FunctionPath / fnaddr keys keep the monomorph (`write::<usize>`).
    let path = match path.rsplit_once("::") {
        Some((parent, last)) if last.starts_with('<') && last.ends_with('>') => parent,
        _ => path,
    };
    let path = template_leaf_path(path);
    path.as_ref() == "core::ptr::write" || path.as_ref() == "core::ptr::mut_ptr::<Impl>::write"
}

pub(in crate::front::mir) fn is_alloc_vec_new_segments(segments: &[String]) -> bool {
    matches!(
        segments,
        [a, b, c, d]
            if a == "alloc"
                && b == "vec"
                && (c == "<Impl>" || c == "Vec")
                && crate::front::clause_spec::template_callable_leaf(d) == "new"
    )
}

pub(in crate::front::mir) fn is_core_option_method(path: &str, leaf: &str) -> bool {
    is_core_option_or_result_method(path, "option", "Option", leaf)
}

/// Leaf of a Method or a Regular FunctionPath. Combinator matching keys on
/// that leaf (`ok_or_else`) plus [`is_core_option_method`] for the path.
pub(in crate::front::mir) fn call_target_leaf(target: &CallTarget) -> Option<&str> {
    match target {
        CallTarget::Method { name, .. } => {
            Some(crate::front::clause_spec::template_callable_leaf(name))
        }
        CallTarget::FunctionPath { segments, .. } => call_template_leaf(segments),
        _ => None,
    }
}

/// `Option::ok_or_else` as `CallTarget::Method` or as Regular Fun
/// `core::option::<Impl>::ok_or_else` (`CallTarget::FunctionPath`).
pub(in crate::front::mir) fn call_is_option_ok_or_else(
    target: &CallTarget,
    nargs: usize,
    callee_name_path: Option<&str>,
) -> bool {
    if nargs != 2 {
        return false;
    }
    match target {
        CallTarget::Method { name, .. }
            if crate::front::clause_spec::template_callable_leaf(name) == "ok_or_else" =>
        {
            true
        }
        CallTarget::FunctionPath { segments, .. } => {
            let path = segments.join("::");
            is_core_option_method(&path, "ok_or_else")
                || callee_name_path.is_some_and(|p| is_core_option_method(p, "ok_or_else"))
        }
        _ => false,
    }
}

pub(in crate::front::mir) fn is_core_result_method(path: &str, leaf: &str) -> bool {
    is_core_option_or_result_method(path, "result", "Result", leaf)
}

/// `core::option::<Impl>::ok_or` / crate-stripped `option::<Impl>::ok_or`
/// / `core::option::Option::<Impl>::ok_or` (`name_path` keeps the ADT
/// and the `"<Impl>"` token) / the Charon impl-identity extra segment
/// `spec_segments` may stamp between owner and leaf. `DiscCombinator`
/// is the if/else RPython writes for these methods (`rbuiltin.py` has
/// no Option combinator callee). `path_without_impl_identity` drops
/// `"<impl …>"` so the four- and three-segment owners still match.
fn is_core_option_or_result_method(path: &str, module: &str, adt: &str, leaf: &str) -> bool {
    let segs = path_segments_respecting_angles(template_leaf_path(path).as_ref());
    match crate::front::mir::path_without_impl_identity(&segs).as_slice() {
        ["core" | "std", m, owner, method]
            if *m == module && (*owner == "<Impl>" || *owner == adt) && *method == leaf =>
        {
            true
        }
        ["core" | "std", m, adt_seg, "<Impl>", method]
            if *m == module && *adt_seg == adt && *method == leaf =>
        {
            true
        }
        [m, owner, method]
            if *m == module && (*owner == "<Impl>" || *owner == adt) && *method == leaf =>
        {
            true
        }
        [m, adt_seg, "<Impl>", method] if *m == module && *adt_seg == adt && *method == leaf => {
            true
        }
        _ => false,
    }
}

/// Option/Result methods whose body is a discriminant switch, optionally
/// calling a closure argument.  RPython never has these callees: the same
/// source is an if/else in the flow graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::front::mir) enum DiscCombinator {
    OptionFilter,
    /// `Option::ok_or(opt, err)`: `Some` rebuilds `Ok(payload)`, `None`
    /// rebuilds `Err(err)`.  The receiver tag follows the Option's
    /// representation (`emit_option_recv_tag`).
    OptionOkOr,
    /// `Option::ok_or_else(opt, f)`: `Some` rebuilds `Ok(payload)`, `None`
    /// calls the niladic `f` and rebuilds `Err(f())`.  The receiver tag
    /// follows the Option's representation (`emit_option_recv_tag`).
    OptionOkOrElse,
    /// `Option::map(opt, f)`: `None` rebuilds `None`, `Some` calls `f` on
    /// the payload and rebuilds `Some(f(x))`. A function item is a direct
    /// call (`if x is not None: f(x)`); a closure is `call_once`.
    OptionMap,
    /// `Option::and_then(opt, f)`: `None` rebuilds `None`, `Some` forwards
    /// `f(x)` as an Option.
    OptionAndThen,
    ResultMap,
    ResultAndThen,
    ResultUnwrapOrElse,
    ResultOrElse,
    ResultOk,
    ResultErr,
    ResultIsOk,
    ResultIsErr,
}

impl DiscCombinator {
    /// Combinator identity is the callee (`FlowContext.call_function`
    /// calls the actual `w_function`): `core::option` / `core::result`
    /// impl path, including the five-segment `<Impl>` identity spelling.
    pub(in crate::front::mir) fn from_method(
        name: &str,
        nargs: usize,
        callee_path: Option<&str>,
    ) -> Option<Self> {
        let path = callee_path.unwrap_or("");
        let name = template_method_leaf(name);
        match (name, nargs) {
            ("filter", 2) if is_core_option_method(path, "filter") => Some(Self::OptionFilter),
            ("ok_or", 2) if is_core_option_method(path, "ok_or") => Some(Self::OptionOkOr),
            ("ok_or_else", 2) if is_core_option_method(path, "ok_or_else") => {
                Some(Self::OptionOkOrElse)
            }
            ("map", 2) if is_core_option_method(path, "map") => Some(Self::OptionMap),
            ("and_then", 2) if is_core_option_method(path, "and_then") => Some(Self::OptionAndThen),
            ("map", 2) if is_core_result_method(path, "map") => Some(Self::ResultMap),
            ("and_then", 2) if is_core_result_method(path, "and_then") => Some(Self::ResultAndThen),
            ("unwrap_or_else", 2) if is_core_result_method(path, "unwrap_or_else") => {
                Some(Self::ResultUnwrapOrElse)
            }
            ("or_else", 2) if is_core_result_method(path, "or_else") => Some(Self::ResultOrElse),
            ("ok", 1) if is_core_result_method(path, "ok") => Some(Self::ResultOk),
            ("err", 1) if is_core_result_method(path, "err") => Some(Self::ResultErr),
            ("is_ok", 1) if is_core_result_method(path, "is_ok") => Some(Self::ResultIsOk),
            ("is_err", 1) if is_core_result_method(path, "is_err") => Some(Self::ResultIsErr),
            _ => None,
        }
    }

    pub(in crate::front::mir) fn needs_closure(self) -> bool {
        matches!(
            self,
            Self::OptionFilter
                | Self::OptionOkOrElse
                | Self::OptionMap
                | Self::OptionAndThen
                | Self::ResultMap
                | Self::ResultAndThen
                | Self::ResultUnwrapOrElse
                | Self::ResultOrElse
        )
    }

    pub(in crate::front::mir) fn method_name(self) -> &'static str {
        match self {
            Self::OptionFilter => "filter",
            Self::OptionOkOr => "ok_or",
            Self::OptionOkOrElse => "ok_or_else",
            Self::OptionMap => "map",
            Self::OptionAndThen => "and_then",
            Self::ResultMap => "map",
            Self::ResultAndThen => "and_then",
            Self::ResultUnwrapOrElse => "unwrap_or_else",
            Self::ResultOrElse => "or_else",
            Self::ResultOk => "ok",
            Self::ResultErr => "err",
            Self::ResultIsOk => "is_ok",
            Self::ResultIsErr => "is_err",
        }
    }
}

#[derive(Clone)]
pub(in crate::front::mir) struct DiscCombinatorSite {
    pub(in crate::front::mir) kind: DiscCombinator,
    pub(in crate::front::mir) result_var: Variable,
    /// The combinator call's arguments — locate the call once `result_exc`
    /// has renamed its result to the `Ok` payload.
    pub(in crate::front::mir) call_args: Vec<LinkArg>,
    pub(in crate::front::mir) recv_owner: String,
    pub(in crate::front::mir) recv_tag0_owner: String,
    pub(in crate::front::mir) recv_tag1_owner: String,
    pub(in crate::front::mir) payload0_ty: ValueType,
    pub(in crate::front::mir) payload1_ty: ValueType,
    pub(in crate::front::mir) payload0_class: Option<String>,
    pub(in crate::front::mir) payload1_class: Option<String>,
    pub(in crate::front::mir) payload0_is_raw_u8: bool,
    pub(in crate::front::mir) payload1_is_raw_u8: bool,
    pub(in crate::front::mir) result_owner: String,
    pub(in crate::front::mir) result_tag0_owner: String,
    pub(in crate::front::mir) result_tag1_owner: String,
    pub(in crate::front::mir) result_payload0_ty: ValueType,
    pub(in crate::front::mir) result_payload1_ty: ValueType,
    pub(in crate::front::mir) result_payload0_class: Option<String>,
    pub(in crate::front::mir) result_payload1_class: Option<String>,
    pub(in crate::front::mir) call_once_owner: String,
    /// The callable is this function item (no closure env): the arm calls it
    /// directly.
    pub(in crate::front::mir) fn_item_segments: Option<Vec<String>>,
    /// FunDecl identity stamped on that direct call (`call.py`
    /// `getfunctionptr(graph)`). Harvest `segments` stay for front-end
    /// matchers; `graphs_from` keys on this path.
    pub(in crate::front::mir) fn_item_resolved_path: Option<crate::parse::CallPath>,
    /// The function item is an ADT constructor: the arm builds this aggregate
    /// instead of calling it.
    pub(in crate::front::mir) fn_item_ctor: Option<AggregateShape>,
    pub(in crate::front::mir) args_tuple_suffix: String,
    pub(in crate::front::mir) gc_mut_ref_root: Option<String>,
    pub(in crate::front::mir) call_result_ty: ValueType,
    pub(in crate::front::mir) call_result_class: Option<String>,
    /// The receiver is a `Result<_, carrier>`.  Its `map`/`and_then` is
    /// rewritten into the if/else on the receiver before `result_exc` turns
    /// the carrier into exception edges, so the receiver call is caught and
    /// rewrapped like any other `match` on it, and the built `Ok`/`Err`
    /// shells reach the callee rule.
    pub(in crate::front::mir) carrier_recv: bool,
    /// Receiver is a one-word niche `Option` (nullable pointer). Its tag is
    /// a null test, and the `Some` payload is the pointer itself.
    pub(in crate::front::mir) recv_niche: bool,
    /// Receiver TyRef when it is a GC-inline `Option<Vec<_>>` whose tag is
    /// the cap niche (`tyref_is_option_of_inline_vec`).
    pub(in crate::front::mir) recv_ty: Option<TyRef>,
    /// Receiver is `Option<NonZero*>`: `None` is 0 and `Some` is the integer
    /// itself (`rint.py` `IntegerRepr.rtype_bool`).
    pub(in crate::front::mir) scalar_niche: bool,
    /// The combinator's result is that same nullable pointer.
    pub(in crate::front::mir) result_niche: bool,
    /// The combinator's result is an `Option<NonZero*>` word.
    pub(in crate::front::mir) result_scalar_niche: bool,
    /// `RustVecRepr.lowleveltype` of an `Option<Vec<T>>` result: both arms
    /// and their continuation hold that nullable header.
    pub(in crate::front::mir) result_rust_vec_lltype:
        Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType>,
    /// `None` narrowed to the payload class, when the null must share it
    /// (`option_niche_null_cast`).
    pub(in crate::front::mir) niche_null_cast: Option<(String, ValueType)>,
    /// Int-banked niche (`Option<fn>` / raw Address): `Some` is that
    /// int-bank null (`null_fn` / `null_raw`; `rnone.py` `rtype_is_None`).
    /// `None` is a ref-bank niche (`push_niche_null`).
    pub(in crate::front::mir) int_null: Option<crate::model::NicheIntNull>,
    /// The result Option has its own payload type: a mapping can change
    /// a GC pointer into a function pointer (`lltype.py` `nullptr`).
    pub(in crate::front::mir) result_int_null: Option<crate::model::NicheIntNull>,
    pub(in crate::front::mir) result_niche_null_cast: Option<(String, ValueType)>,
    /// Instance STRUCT of the receiver tag-0 variant (`Result::Ok`).
    pub(in crate::front::mir) recv_tag0_vsid: Option<majit_ir::descr::StructId>,
    /// Instance STRUCT of the receiver tag-1 variant (`Option::Some` /
    /// `Result::Err`).
    pub(in crate::front::mir) recv_tag1_vsid: Option<majit_ir::descr::StructId>,
    /// Instance STRUCT of the built result tag-0 variant (`Result::Ok`).
    pub(in crate::front::mir) result_tag0_vsid: Option<majit_ir::descr::StructId>,
    /// Instance STRUCT of the built result tag-1 variant (`Option::Some` /
    /// `Result::Err`).
    pub(in crate::front::mir) result_tag1_vsid: Option<majit_ir::descr::StructId>,
    /// Instance STRUCT of the built result `Option::None`.
    pub(in crate::front::mir) result_none_vsid: Option<majit_ir::descr::StructId>,
    /// The callable returns a scoped `Result<T, carrier>` and the combinator
    /// stores that value inside the outer shell. The call is synthesized
    /// after `rewire_result_exc_call_sites`, so it is absent from
    /// `result_exc_call_results`. `catch_and_rewrap` is the caller rule
    /// (`flowcontext.py` `guessexception`, `Link.last_exception`).
    pub(in crate::front::mir) stored_scoped_result: Option<StoredScopedResult>,
}

/// Scoped `Result` a disc-combinator arm keeps as data.
///
/// `suffix` / `payload_ty` / the variant STRUCTs are the same record
/// `ResultExcCall` carries into `catch_and_rewrap`. `payload_ty` is `T`
/// after `exceptiontransform.py` `transform_completely`.
#[derive(Clone)]
pub(in crate::front::mir) struct StoredScopedResult {
    pub(in crate::front::mir) suffix: String,
    pub(in crate::front::mir) payload_ty: ValueType,
    pub(in crate::front::mir) ok_vsid: Option<majit_ir::descr::StructId>,
    pub(in crate::front::mir) err_vsid: Option<majit_ir::descr::StructId>,
}

#[derive(Clone)]
pub(in crate::front::mir) struct ResultTrySite {
    pub(in crate::front::mir) branch_result_var: Variable,
    pub(in crate::front::mir) result_owner: String,
    pub(in crate::front::mir) ok_owner: String,
    pub(in crate::front::mir) err_owner: String,
    pub(in crate::front::mir) ok_ty: ValueType,
    pub(in crate::front::mir) err_ty: ValueType,
    pub(in crate::front::mir) ok_is_raw_u8: bool,
    pub(in crate::front::mir) err_is_raw_u8: bool,
    pub(in crate::front::mir) err_class: Option<String>,
    pub(in crate::front::mir) recv_err_ast: String,
    pub(in crate::front::mir) ok_vsid: Option<majit_ir::descr::StructId>,
    pub(in crate::front::mir) err_vsid: Option<majit_ir::descr::StructId>,
}

#[derive(Clone)]
pub(in crate::front::mir) struct ResultTryReturnOwners {
    pub(in crate::front::mir) result_owner: String,
    pub(in crate::front::mir) err_owner: String,
    pub(in crate::front::mir) err_ty: ValueType,
    pub(in crate::front::mir) err_ast: String,
    pub(in crate::front::mir) err_vsid: Option<majit_ir::descr::StructId>,
}

#[derive(Default, Debug, Clone)]
pub(in crate::front::mir) struct ResultTryStats {
    pub(in crate::front::mir) rewritten: usize,
}

/// How an `Rvalue::Aggregate` builds its value
/// ([`Lowering::aggregate_shape`]).
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum AggregateShape {
    /// A fieldless enum variant (or the reserved `None` of an
    /// `Option<fieldless enum>`) is its discriminant integer.
    Discriminant(i64),
    /// `None` of `Option<NonZeroU*>`: the unsigned zero, not a signed `ConstInt`.
    UnsignedZero,
    /// A zero-sized value: no constructor and no register.
    Void,
    /// `None` of a niche pointer `Option`: a null pointer.
    NicheNull,
    /// The value is operand `index` itself: a niche `Some`, an
    /// `UnsafeCell`, or (`transparent`) a `repr(transparent)` wrapper.
    Operand { index: usize, transparent: bool },
    /// A variant/struct/tuple constructor plus one `FieldWrite` per operand.
    Ctor(AggregateCtor),
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct AggregateCtor {
    pub(in crate::front::mir) target: CallTarget,
    pub(in crate::front::mir) result_owner: String,
    pub(in crate::front::mir) owner_id: Option<majit_ir::descr::StructId>,
    pub(in crate::front::mir) owner_path: Vec<String>,
    pub(in crate::front::mir) ctor_name: String,
    /// One row per operand.
    pub(in crate::front::mir) fields: Vec<AggregateField>,
    /// The destination is a by-value raw struct
    /// (`lltype.malloc(T, flavor='raw')`), not an interned GC instance
    /// (`tyref_interned_as_gc_instance` / `InstanceRepr.lowleveltype`).
    /// The annotator result is `SomePtr`; `history.py` `getkind` `'int'`
    /// is the JIT kind (`get_type_flag`). `raw` selects that malloc
    /// flavor so `rewrite_op_malloc` does not emit `new(GcStruct)`.
    pub(in crate::front::mir) raw: bool,
}

/// Mix-level conversion of a store into a harvested low-level struct
/// field (`annlowlevel.py` `LLStrEntry` / `CastObjectToPtrEntry`).
/// Classified from the instantiated field type and the row lltype, never
/// a type or field name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::front::mir) enum HarvestedLlptrKind {
    /// `rclass::OBJECTPTR`: `cast_instance_to_base_ptr`.
    ObjectPtr,
    /// `rstr.STRPTR`: `llstr`.
    StrPtr,
}

#[derive(Clone, Debug, PartialEq)]
pub(in crate::front::mir) struct AggregateField {
    pub(in crate::front::mir) name: String,
    /// Zero-sized: no slot, no write.
    pub(in crate::front::mir) void: bool,
    /// Mix-level store conversion. Set from the substituted field type
    /// (`aggregate_shape` / `constructor_fn_item_shape`).
    pub(in crate::front::mir) harvested_llptr: Option<HarvestedLlptrKind>,
    /// Instance root the stored value is narrowed to.
    pub(in crate::front::mir) narrow_root: Option<String>,
    /// Shared `&[u8]` field: store `{data, len}` via `FatData`/`FatLen`,
    /// not `pair_len_field_name`.
    pub(in crate::front::mir) window: bool,
    /// Fat `&dyn Trait` field: store `{data, vtable}` via `FatData`/`FatMeta`.
    /// `rclass.py` `OBJECT.typeptr`; `new_with_vtable` takes the class
    /// vtable as a prebuilt constant. The dest type of an `Unsize` to
    /// `dyn` decides this shape (`tyref_is_fat_dyn`).
    pub(in crate::front::mir) dyn_fat: bool,
    /// Harvested one-level `&[T]` / `*const [T]` pair field: pointer
    /// under `{field}` and length under `{field}.len`
    /// (`pair_len_field_name` / `register_ref_enum_instantiation_rows`).
    /// `&&[T]` / `&mut &[T]` is one pointer word (`tyref_pair_field_kind`;
    /// `rclass.py` `InstanceRepr.getfield` / `setfield`; `symbolic.py`
    /// `get_size`).
    pub(in crate::front::mir) pair_slice: bool,
    /// F1 `two_word_fat_struct` field that is not a u8 window
    /// (`Box<[T]>`, `UnsafeCell<Box<[T]>>`, FLAG_STRUCT `Option<&str>`).
    /// Length is `FatLen` of the same name (`rtuple.py` `rtype_getitem`).
    pub(in crate::front::mir) fat_struct: bool,
    /// Fat field whose representation is the retained list reference
    /// (`Box<[String]>`, `tyref_f1_fat_data_keeps_list_ref`). Length
    /// lives on that list (`rlist.py` `FixedSizeListRepr`); ctor and
    /// store write the list word and must not demand a separate length.
    pub(in crate::front::mir) list_ref: bool,
    /// Host-tagged `Option<*mut T>` field: store `{disc, payload}` as
    /// `{field}.__discriminant` at +0 and `{field}` at +word.
    pub(in crate::front::mir) tagged_raw_option: bool,
    /// Tagged `Option` of a word-sized integer: store `{disc, payload}` as
    /// `{field}.__discriminant` at +0 (`Int`) and `{field}` at +word
    /// (payload `ValueType`: `Int` when signed, `Unsigned` when unsigned).
    /// `Some(0)` is live, so the tag is copied from the Option object, not
    /// recovered from the payload. `None` is not this shape.
    pub(in crate::front::mir) tagged_int_option: Option<ValueType>,
    /// Declared field type is `*mut u8` / `*const u8` (`rffi.py` `CCHARP`).
    pub(in crate::front::mir) raw_u8: bool,
    /// Declared value type is `ValueType::Str` (`Ptr(STR)`). A by-value
    /// `String` attr of a marked exception class. The operand stays the
    /// rust-heap header; `jtransform` copies it when this write's type is
    /// `Str` and the operand is `{cap, ptr, len}`.
    pub(in crate::front::mir) str_value: bool,
    /// Declared value type is an unresized list of str
    /// (`Ptr(GcArray(GCREF))`). A by-value `Vec<String>` attr of a
    /// marked exception class. The operand stays the rust-heap header;
    /// `jtransform` runs `HighLevelOp.convertvar` when this write's type
    /// is that list and the operand is `{cap, ptr, len}`.
    pub(in crate::front::mir) list_of_str: bool,
    /// Class root of a by-value raw-flavor struct stored as `*mut T`.
    /// Presence selects the raw-owned move. The stored word is
    /// `ValueType::Unsigned`: `history.py getkind` of a raw `Ptr`
    /// (`rclass.py getgcflavor`) is `'int'`, and `descr.py get_type_flag`
    /// is `FLAG_UNSIGNED`. `None` keeps the declared field type, including
    /// a field that was already declared as that pointer.
    pub(in crate::front::mir) raw_owned_root: Option<String>,
    /// Declaring class of a marked exception-class field
    /// (`ClassDef.get_owner`). `None` keeps the constructor's result class.
    pub(in crate::front::mir) owner_root: Option<String>,
    /// Closure-env exclusive borrow of a primitive: the stored word is the
    /// raw cell address (`rdtoa.py` `strtod` `end_ptr`). `history.getkind`
    /// of a raw Ptr is `'int'`.
    pub(in crate::front::mir) cell_address: bool,
    /// Closure-env shared borrow of a primitive: FORCE seeds the attr as
    /// the peeled scalar (`closure_env_shared_word_value`). A cell
    /// address stored here is converted by `emit_cell_load`
    /// (`InstanceRepr.rtype_setattr` / `hop.inputargs`).
    pub(in crate::front::mir) peeled_shared_primitive: bool,
    /// Class identity of a by-value `lltype.Struct` field.
    ///
    /// `LLTypeMallocRemover.flatten` reads `FIELDTYPE = S._flds[name]`
    /// off the container. `flowin_op`'s `getsubstruct` arm then uses that
    /// STRUCT, not the untyped `Ref` a missing positional row would
    /// store. `None` is a scalar or a pointer word.
    pub(in crate::front::mir) by_value_struct: Option<String>,
    /// `Option<Vec<T>>` of a one-word item: the nullable `RustVec` header
    /// address (`rrustvec.rs rust_vec_lltype`). Stored as
    /// `FLAG_UNSIGNED` / `ValueType::Unsigned`; the value is its null.
    pub(in crate::front::mir) rust_vec_null: Option<crate::model::NicheIntNull>,
    /// Declared field register class from the Charon field TyRef
    /// (`raw_field_address_value_type` then `value_type_of`, the same stamp
    /// `emit_resolved_adt_field_write` uses; `tuple_field_value_type` of the
    /// spelling when that is still untyped). `rewrite_op_setfield` takes
    /// `RESULT = v_value.concretetype`; `InstanceRepr.rtype_setattr` /
    /// `Struct._flds[name]` is FIELDTYPE. `None` when the aggregate has no
    /// field TyRef (tuple/array placeholder).
    pub(in crate::front::mir) declared_value_type: Option<ValueType>,
    /// Register kind of this operand (`history.py` `getkind` of the
    /// item lltype). `rewrite_op_setfield` and
    /// `coerce_gcref_null_store` take the kind from the field
    /// (`CONST_NULL` vs `CONST_0`), not from a host `0`.
    pub(in crate::front::mir) ty: ValueType,
    /// Field lltype is a raw-flavored `Ptr` (`rclass.py getgcflavor`).
    /// Dual-gate stamps that `Ptr`; painting `Signed` first makes the
    /// annotator `SomeInteger`.
    pub(in crate::front::mir) skip_signed_paint: bool,
}

impl AggregateField {
    /// Dest stores `{ptr, len}` as two words: a u8 window, a harvested
    /// pair-slice, or an F1 `two_word_fat_struct` that is not the
    /// retained list (`rlist.py` `FixedSizeListRepr`).
    pub(in crate::front::mir) fn stores_ptr_len_pair(&self) -> bool {
        self.window || self.pair_slice || (self.fat_struct && !self.list_ref)
    }
}

/// Owner of a constructor `setfield`.
///
/// `InstanceRepr.setfield` resolves the attribute in the class that
/// declares it (`ClassDef.get_owner`). That class is the `owner_root`
/// when the aggregate is a marked variant. A different owner must not
/// reuse the variant's `StructId`: `fielddescrof` would retarget the
/// parent size descr to the variant. An unmarked field keeps the ctor.
fn ctor_field_write_owner(
    ctor: &AggregateCtor,
    field: &AggregateField,
) -> (String, Option<majit_ir::descr::StructId>) {
    match field.owner_root.as_deref() {
        Some(owner) if owner != ctor.result_owner.as_str() => (owner.to_string(), None),
        Some(owner) => (owner.to_string(), ctor.owner_id),
        None => (ctor.result_owner.clone(), ctor.owner_id),
    }
}

/// One-word ctor store: scalars, and the list word of a list-interned
/// `fat_struct` (`Box<[String]>`, `rlist.py` `FixedSizeListRepr`).
/// That list lives on FatData of `two_word_fat_struct`; a whole-value
/// STRUCT store is not a jitcode op (`history.py` `getkind`).
fn ctor_plain_field_desc(
    ctor: &AggregateCtor,
    field: &AggregateField,
) -> crate::model::FieldDescriptor {
    let (field_owner, field_owner_id) = ctor_field_write_owner(ctor, field);
    crate::model::FieldDescriptor {
        name: field.name.clone(),
        owner_root: Some(field_owner),
        owner_id: field_owner_id,
        // Built by value: the store is not a dereference of a
        // live container (`base_is_local_aggregate`).
        base_is_deref: Some(false),
        taken_by_address: false,
        inline_vec: false,
        vec_part: (field.fat_struct && field.list_ref)
            .then_some(crate::model::VecFieldPart::FatData),
        owner_declared_gc: None,
        owner_typeptr_hint: false,
        host_index: None,
        scalar_word: None,
        declared_fn_ptr: false,
    }
}

pub(in crate::front::mir) fn aggregate_ctor_result_bank(
    ctor: &AggregateCtor,
) -> (ValueType, crate::model::ConcreteType, Option<bool>) {
    if ctor.raw {
        (
            ValueType::Ref(None),
            crate::model::ConcreteType::Unknown,
            Some(false),
        )
    } else {
        (
            ValueType::Ref(Some(ctor.result_owner.clone())),
            crate::model::ConcreteType::Unknown,
            None,
        )
    }
}

/// Emit `ctor`'s constructor and field writes into `block` over the operand
/// values `args`, returning the constructed value.
///
/// `nest_pair_items` is the `as_chunks` dest shape: each pair item is a
/// nested `(ptr, len)` 2-tuple so the adapter rebuilds `newtuple`
/// (`rtuple.py` `TupleRepr.newtuple`) with the inner tuple's own owner.
/// A data tuple whose item is a word-item pair slice keeps
/// `{field, field.len}` on the parent.
pub(in crate::front::mir) fn emit_aggregate_ctor_with_pairs(
    graph: &mut FunctionGraph,
    block: BlockId,
    ctor: &AggregateCtor,
    args: &[Variable],
    pair_lens: &[Option<Variable>],
    nest_pair_items: bool,
) -> Result<Variable, LowerError> {
    if pair_lens.iter().all(Option::is_none) {
        return emit_aggregate_ctor(graph, block, ctor, args);
    }
    let (result_ty, concrete, owner_declared_gc) = aggregate_ctor_result_bank(ctor);
    let res = graph.alloc_value_var_with_type(concrete);
    graph.block_mut(block).operations.push(SpaceOperation {
        result: Some(res.clone()),
        kind: OpKind::Call {
            target: ctor.target.clone().with_allocated_struct_id(ctor.owner_id),
            args: Vec::new(),
            result_ty,
        },
    });
    for (i, field) in ctor.fields.iter().enumerate() {
        if field.void {
            continue;
        }
        let Some(value) = args.get(i) else {
            continue;
        };
        if let Some(Some(len)) = pair_lens.get(i) {
            // A shaped-tuple item that is not a word-item pair slice,
            // window, or fat dyn is itself a 2-tuple `(ptr, len)`.
            // `{field, field.len}` on the parent is four FieldWrites;
            // the adapter then cannot rebuild `newtuple`, so the dest
            // stays SomeInstance and `getitem` becomes getattr
            // `__getitem__`. Nested 2-tuples rebuild as `newtuple`
            // (`rtuple.py` `TupleRepr.newtuple`) of the inner tuple
            // type; `getitem_internal` then reads that item with
            // `resulttype = self.lltypes[index]`. A word-item pair
            // slice still stores `{field, field.len}` on the parent.
            if nest_pair_items
                && majit_ir::descr::is_shaped_tuple_name(&ctor.result_owner)
                && !field.pair_slice
                && !field.window
                && !field.dyn_fat
            {
                let inner_owner = nested_ptr_len_tuple_owner();
                let item = emit_two_word_tuple(
                    graph,
                    block,
                    inner_owner.clone(),
                    value.clone(),
                    len.clone(),
                )?;
                let (field_owner, field_owner_id) = ctor_field_write_owner(ctor, field);
                graph.block_mut(block).operations.push(SpaceOperation {
                    result: None,
                    kind: OpKind::FieldWrite {
                        base: res.clone(),
                        field: crate::model::FieldDescriptor::new(
                            field.name.clone(),
                            Some(field_owner),
                        )
                        .with_owner_id(field_owner_id)
                        .with_base_is_deref(false),
                        value: crate::model::LinkArg::Value(item),
                        ty: ValueType::Ref(Some(inner_owner)),
                    },
                });
                continue;
            }
            if field.dyn_fat {
                for (part, stored, ty) in [
                    (
                        crate::model::VecFieldPart::FatData,
                        value.clone(),
                        ValueType::Ref(None),
                    ),
                    (
                        crate::model::VecFieldPart::FatMeta,
                        len.clone(),
                        ValueType::Int,
                    ),
                ] {
                    let (field_owner, field_owner_id) = ctor_field_write_owner(ctor, field);
                    graph.block_mut(block).operations.push(SpaceOperation {
                        result: None,
                        kind: OpKind::FieldWrite {
                            base: res.clone(),
                            field: crate::model::FieldDescriptor::new(
                                field.name.clone(),
                                Some(field_owner),
                            )
                            .with_owner_id(field_owner_id)
                            .with_base_is_deref(false)
                            .with_vec_part(part),
                            value: crate::model::LinkArg::Value(stored),
                            ty,
                        },
                    });
                }
                continue;
            }
            if field.stores_ptr_len_pair() {
                let data = crate::model::LinkArg::Value(value.clone());
                let len = f1_len_or_null(
                    graph,
                    &data,
                    Some(crate::model::LinkArg::Value(len.clone())),
                )?;
                ctor_emit_fat_pair_field(
                    graph,
                    block,
                    ctor,
                    field,
                    res.clone(),
                    value.clone(),
                    len,
                );
                continue;
            }
            let len_name = pair_len_field_name(&field.name);
            let (field_owner, field_owner_id) = ctor_field_write_owner(ctor, field);
            for (name, stored) in [(field.name.clone(), value.clone()), (len_name, len.clone())] {
                let stored = field_store_value(stored, &ValueType::Unsigned);
                graph.block_mut(block).operations.push(SpaceOperation {
                    result: None,
                    kind: OpKind::FieldWrite {
                        base: res.clone(),
                        field: crate::model::FieldDescriptor::new(name, Some(field_owner.clone()))
                            .with_owner_id(field_owner_id)
                            .with_base_is_deref(false)
                            .with_owner_declared_gc(owner_declared_gc),
                        value: crate::model::LinkArg::Value(stored),
                        ty: ValueType::Unsigned,
                    },
                });
            }
            continue;
        }
        if field.stores_ptr_len_pair() {
            let data = crate::model::LinkArg::Value(value.clone());
            let len = f1_len_or_null(graph, &data, None).map_err(|err| {
                LowerError::Unsupported(format!(
                    "{err}; ctor {} field={} window={} pair_slice={} fat_struct={}",
                    ctor.result_owner, field.name, field.window, field.pair_slice, field.fat_struct
                ))
            })?;
            ctor_emit_fat_pair_field(graph, block, ctor, field, res.clone(), value.clone(), len);
            continue;
        }
        let (value, ty) = ctor_ccharp_field_store(graph, block, ctor, field, value)?;
        let value = if field.skip_signed_paint {
            value
        } else {
            field_store_value(value, &ty)
        };
        let field_desc = crate::model::FieldDescriptor {
            owner_declared_gc,
            ..ctor_plain_field_desc(ctor, field)
        };
        if field.tagged_raw_option {
            emit_tagged_raw_option_field_writes(
                graph,
                block,
                res.clone(),
                field_desc,
                crate::model::LinkArg::Value(value),
            )?;
            continue;
        }
        if let Some(payload_ty) = field.tagged_int_option.clone() {
            emit_tagged_int_option_field_writes(
                graph,
                block,
                res.clone(),
                field_desc,
                crate::model::LinkArg::Value(value),
                payload_ty,
            )?;
            continue;
        }
        graph.block_mut(block).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::FieldWrite {
                base: res.clone(),
                field: field_desc,
                value: crate::model::LinkArg::Value(value),
                ty,
            },
        });
    }
    Ok(res)
}

/// Two-word tuple `(first, second)` as `__pos_0` / `__pos_1` only, so
/// the adapter rebuilds `newtuple` (`rtuple.py` `TupleRepr.newtuple`)
/// of `owner`, the inner tuple's own GcStruct.
fn emit_two_word_tuple(
    graph: &mut FunctionGraph,
    block: BlockId,
    owner: String,
    first: Variable,
    second: Variable,
) -> Result<Variable, LowerError> {
    // `history.py` `getkind` of each item lltype: the length is Signed, the
    // pointer keeps the bank its producer stamped.
    let first_ty = match FunctionGraph::concretetype_of(&first) {
        crate::model::ConcreteType::Signed => ValueType::Int,
        _ => ValueType::Ref(None),
    };
    let field = |i: usize, ty: ValueType| AggregateField {
        name: format!("__pos_{i}"),
        void: false,
        harvested_llptr: None,
        narrow_root: None,
        window: false,
        dyn_fat: false,
        pair_slice: false,
        fat_struct: false,
        list_ref: false,
        tagged_raw_option: false,
        tagged_int_option: None,
        raw_u8: false,
        str_value: false,
        list_of_str: false,
        raw_owned_root: None,
        owner_root: None,
        cell_address: false,
        peeled_shared_primitive: false,
        by_value_struct: None,
        rust_vec_null: None,
        declared_value_type: None,
        ty,
        skip_signed_paint: false,
    };
    let ctor = AggregateCtor {
        target: CallTarget::synthetic_transparent_ctor(owner.clone()),
        result_owner: owner.clone(),
        owner_id: None,
        owner_path: Vec::new(),
        ctor_name: owner,
        fields: vec![field(0, first_ty), field(1, ValueType::Int)],
        raw: false,
    };
    emit_aggregate_ctor(graph, block, &ctor, &[first, second])
}

pub(in crate::front::mir) fn emit_aggregate_ctor(
    graph: &mut FunctionGraph,
    block: BlockId,
    ctor: &AggregateCtor,
    args: &[Variable],
) -> Result<Variable, LowerError> {
    let (result_ty, concrete, owner_declared_gc) = aggregate_ctor_result_bank(ctor);
    let res = graph.alloc_value_var_with_type(concrete);
    graph.block_mut(block).operations.push(SpaceOperation {
        result: Some(res.clone()),
        kind: OpKind::Call {
            target: ctor.target.clone().with_allocated_struct_id(ctor.owner_id),
            args: Vec::new(),
            result_ty,
        },
    });
    for (field, value) in ctor.fields.iter().zip(args) {
        if field.void {
            continue;
        }
        if field.stores_ptr_len_pair() {
            let data = crate::model::LinkArg::Value(value.clone());
            let len = f1_len_or_null(graph, &data, None).map_err(|err| {
                LowerError::Unsupported(format!(
                    "{err}; ctor {} field={} window={} pair_slice={} fat_struct={}",
                    ctor.result_owner, field.name, field.window, field.pair_slice, field.fat_struct
                ))
            })?;
            ctor_emit_fat_pair_field(graph, block, ctor, field, res.clone(), value.clone(), len);
            continue;
        }
        let (value, ty) = ctor_ccharp_field_store(graph, block, ctor, field, value)?;
        let value = if field.skip_signed_paint {
            value
        } else {
            field_store_value(value, &ty)
        };
        let field_desc = crate::model::FieldDescriptor {
            owner_declared_gc,
            ..ctor_plain_field_desc(ctor, field)
        };
        if field.tagged_raw_option {
            emit_tagged_raw_option_field_writes(
                graph,
                block,
                res.clone(),
                field_desc,
                crate::model::LinkArg::Value(value),
            )?;
            continue;
        }
        if let Some(payload_ty) = field.tagged_int_option.clone() {
            emit_tagged_int_option_field_writes(
                graph,
                block,
                res.clone(),
                field_desc,
                crate::model::LinkArg::Value(value),
                payload_ty,
            )?;
            continue;
        }
        graph.block_mut(block).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::FieldWrite {
                base: res.clone(),
                field: field_desc,
                value: crate::model::LinkArg::Value(value),
                ty,
            },
        });
    }
    Ok(res)
}

/// Two-word store of an F1 fat field: `FatData` then `FatLen` of the same
/// field name (`rtuple.py` `TupleRepr` items of `two_word_fat_struct`).
pub(in crate::front::mir) fn emit_fat_data_len_field_writes(
    graph: &mut FunctionGraph,
    block: BlockId,
    base: Variable,
    field: crate::model::FieldDescriptor,
    data: crate::model::LinkArg,
    len: crate::model::LinkArg,
    data_ty: ValueType,
) {
    let data = fat_data_store_arg(graph, data, &data_ty);
    graph.block_mut(block).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::FieldWrite {
            base: base.clone(),
            field: field
                .clone()
                .with_vec_part(crate::model::VecFieldPart::FatData),
            value: data,
            ty: data_ty,
        },
    });
    graph.block_mut(block).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::FieldWrite {
            base,
            field: field.with_vec_part(crate::model::VecFieldPart::FatLen),
            value: len,
            ty: ValueType::Int,
        },
    });
}

pub(in crate::front::mir) fn zero_len_link_arg() -> crate::model::LinkArg {
    crate::model::LinkArg::Const(crate::flowspace::model::Constant::new(
        crate::flowspace::model::ConstValue::Int(0),
    ))
}

/// Length of an F1 field write. Use `supplied` when the producer carried
/// both words (`rtuple.py` `TupleRepr.newtuple` / `rclass.py`
/// `InstanceRepr.setfield`). Zero only when the data operand is the
/// null/empty value. Otherwise fail rather than invent a length.
pub(crate) fn f1_len_or_null(
    graph: &FunctionGraph,
    data: &crate::model::LinkArg,
    supplied: Option<crate::model::LinkArg>,
) -> Result<crate::model::LinkArg, LowerError> {
    if let Some(len) = supplied {
        return Ok(len);
    }
    if operand_is_null_word(graph, data) {
        return Ok(zero_len_link_arg());
    }
    Err(LowerError::Unsupported(
        "F1 field write missing length of a nonempty fat pointer \
         (rtuple.py TupleRepr.newtuple / rclass.py InstanceRepr.setfield)"
            .to_string(),
    ))
}

pub(crate) fn operand_is_null_word(graph: &FunctionGraph, value: &crate::model::LinkArg) -> bool {
    match value {
        crate::model::LinkArg::Const(_) => link_arg_is_zero_word(value),
        crate::model::LinkArg::Value(var) => var_is_zero_word(graph, var),
    }
}

/// FatData of a Ref-kind F1 field (`Option<&str>`) is a pointer. A
/// ConstInt 0 operand is the null word (`ConstNone`), not an int-bank
/// store the optimizer would forward onto `GetfieldGcR`.
fn fat_data_store_arg(
    graph: &FunctionGraph,
    data: crate::model::LinkArg,
    data_ty: &ValueType,
) -> crate::model::LinkArg {
    if !matches!(data_ty, ValueType::Ref(_)) {
        return data;
    }
    let zero = match &data {
        crate::model::LinkArg::Const(_) => link_arg_is_zero_word(&data),
        crate::model::LinkArg::Value(var) => var_is_zero_word(graph, var),
    };
    if zero {
        crate::model::LinkArg::Const(crate::flowspace::model::Constant::new(
            crate::flowspace::model::ConstValue::None,
        ))
    } else {
        data
    }
}

pub(crate) fn var_is_zero_word(graph: &FunctionGraph, var: &Variable) -> bool {
    let var = peel_copy_var(graph, var);
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .any(|op| {
            op.result.as_ref() == Some(&var)
                && matches!(
                    &op.kind,
                    OpKind::ConstInt(0)
                        | OpKind::ConstUInt(0)
                        | OpKind::ConstNone
                        | OpKind::ConstBool(false)
                        | OpKind::ConstRefNull
                )
        })
}

pub(crate) fn link_arg_is_zero_word(value: &crate::model::LinkArg) -> bool {
    match value {
        crate::model::LinkArg::Const(constant) => matches!(
            &constant.value,
            crate::flowspace::model::ConstValue::Int(0)
                | crate::flowspace::model::ConstValue::UInt(0)
                | crate::flowspace::model::ConstValue::None
                | crate::flowspace::model::ConstValue::Bool(false)
        ),
        _ => false,
    }
}

fn ctor_emit_fat_pair_field(
    graph: &mut FunctionGraph,
    block: BlockId,
    ctor: &AggregateCtor,
    field: &AggregateField,
    base: Variable,
    data: Variable,
    len: crate::model::LinkArg,
) {
    let (field_owner, field_owner_id) = ctor_field_write_owner(ctor, field);
    let mut field_desc = crate::model::FieldDescriptor::new(field.name.clone(), Some(field_owner))
        .with_owner_id(field_owner_id)
        .with_base_is_deref(false);
    if field.window || ctor.raw {
        field_desc = field_desc.with_owner_declared_gc(Some(false));
    }
    let data_ty = f1_field_fat_data_value_type(field.list_ref);
    // Window and F1 `two_word_fat_struct` length live inside the same
    // field (`FatLen`; `rtuple.py` `rtype_getitem` of item1). Harvested
    // pair-slice length is the sibling `{field}.len` row.
    if field.window || field.fat_struct {
        emit_fat_data_len_field_writes(
            graph,
            block,
            base,
            field_desc,
            crate::model::LinkArg::Value(data),
            len,
            data_ty,
        );
        return;
    }
    let data = fat_data_store_arg(graph, crate::model::LinkArg::Value(data), &data_ty);
    graph.block_mut(block).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::FieldWrite {
            base: base.clone(),
            field: field_desc
                .clone()
                .with_vec_part(crate::model::VecFieldPart::FatData),
            value: data,
            ty: data_ty,
        },
    });
    let len_name = pair_len_field_name(&field.name);
    graph.block_mut(block).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::FieldWrite {
            base,
            field: crate::model::FieldDescriptor::new(len_name, field_desc.owner_root.clone())
                .with_owner_id(field_desc.owner_id)
                .with_base_is_deref(false),
            value: len,
            ty: ValueType::Int,
        },
    });
}

/// Write a host-tagged `Option<*mut T>` field as two word stores: the
/// discriminant at `{field}.__discriminant` and the overlay pointer under
/// the original name. `None` is disc 0 plus a null payload.
pub(in crate::front::mir) fn emit_tagged_raw_option_field_writes(
    graph: &mut FunctionGraph,
    block: BlockId,
    base: Variable,
    field: crate::model::FieldDescriptor,
    value: crate::model::LinkArg,
) -> Result<(), LowerError> {
    let payload = materialize_tagged_raw_option_payload(graph, block, value)?;
    let disc = graph.alloc_value_var();
    graph.push_niche_is_some(block, payload.clone(), None, None, disc.clone());
    let mut disc_field = field.clone();
    disc_field.name = tagged_raw_option_disc_field_name(&field.name);
    graph.block_mut(block).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::FieldWrite {
            base: base.clone(),
            field: disc_field,
            value: crate::model::LinkArg::Value(disc),
            ty: ValueType::Int,
        },
    });
    graph.block_mut(block).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::FieldWrite {
            base,
            field,
            value: crate::model::LinkArg::Value(payload),
            ty: ValueType::Ref(None),
        },
    });
    Ok(())
}

/// Write a tagged `Option` of a word-sized integer as two int stores:
/// `{field}.__discriminant` and the payload under the original name.
/// `None` is disc 0 plus payload 0. `Some(0)` copies disc 1 from the
/// Option object (`jtransform.py rewrite_op_setfield` would abort a
/// Ref store of that object into a raw owner).
pub(in crate::front::mir) fn emit_tagged_int_option_field_writes(
    graph: &mut FunctionGraph,
    block: BlockId,
    base: Variable,
    field: crate::model::FieldDescriptor,
    value: crate::model::LinkArg,
    payload_ty: ValueType,
) -> Result<(), LowerError> {
    let (disc, payload) =
        materialize_tagged_int_option_leaves(graph, block, value, payload_ty.clone())?;
    let mut disc_field = field.clone();
    disc_field.name = tagged_raw_option_disc_field_name(&field.name);
    graph.block_mut(block).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::FieldWrite {
            base: base.clone(),
            field: disc_field,
            value: crate::model::LinkArg::Value(disc),
            ty: ValueType::Int,
        },
    });
    graph.block_mut(block).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::FieldWrite {
            base,
            field,
            value: crate::model::LinkArg::Value(payload),
            ty: payload_ty,
        },
    });
    Ok(())
}

/// Inverse of [`emit_tagged_int_option_field_writes`]: load the two int
/// leaves and rebuild the Option object (`heaptracker.all_fielddescrs`
/// flatten / `InstanceRepr.getfield` of a nested STRUCT). A Ref load of
/// `{field}` would be the payload word, which is not a GC pointer.
pub(in crate::front::mir) fn emit_tagged_int_option_field_read(
    graph: &mut FunctionGraph,
    block: BlockId,
    base: Variable,
    field: crate::model::FieldDescriptor,
    option_owner: &str,
    payload_ty: ValueType,
) -> Variable {
    let mut disc_field = field.clone();
    disc_field.name = tagged_raw_option_disc_field_name(&field.name);
    let disc = graph
        .push_op_var(
            block,
            OpKind::FieldRead {
                base: base.clone(),
                field: disc_field,
                ty: ValueType::Int,
                pure: true,
            },
            true,
        )
        .expect("tagged int Option discriminant");
    let payload = graph
        .push_op_var(
            block,
            OpKind::FieldRead {
                base,
                field,
                ty: payload_ty.clone(),
                pure: true,
            },
            true,
        )
        .expect("tagged int Option payload");
    let some_owner = format!("{option_owner}::Some");
    crate::front::option_variant::emit_option_from_disc_and_payload(
        graph,
        block,
        option_owner,
        disc,
        Some((some_owner.as_str(), payload, payload_ty)),
        None,
    )
}

/// Leaf FieldDescriptors of a tagged two-word Option object when the
/// object's constructor is not in this block. `ScalarFieldWord` is the
/// leaf offset `heaptracker.all_fielddescrs` would record (`disc` at 0,
/// payload at one word). An `owner_root` from the object's class lets
/// `fielddescrof` `getattr` the STRUCT the way `write_option_fields`
/// does; without it the SizeDescr has an empty owner.
fn tagged_int_option_object_leaf(
    name: &str,
    offset: usize,
    width: crate::model::ScalarFieldWidth,
    owner: Option<String>,
) -> crate::model::FieldDescriptor {
    let word = crate::layout::target_word_size();
    let owner_id = owner
        .as_deref()
        .and_then(struct_id_from_enum_owner_spelling);
    crate::model::FieldDescriptor::new(name, owner)
        .with_owner_id(owner_id)
        .with_scalar_word(crate::model::ScalarFieldWord {
            offset,
            size: word,
            width,
        })
}

/// Discriminant of a tagged `Option<usize>`-shaped object already in
/// SSA: a `__discriminant` store (`SetDiscriminant` / `write_option_fields`),
/// or the language-fixed tag on a variant ctor leaf
/// (`option_variant_ctor_tag`, the same source `sum_variant_ctor` uses
/// when the Charon aggregate named `Some`/`None` and emitted no tag write).
enum TaggedIntOptionDisc {
    Ssa(Variable),
    Tag(i64),
}

fn graph_defining_op<'a>(
    graph: &'a FunctionGraph,
    var: &Variable,
) -> Option<&'a crate::model::SpaceOperation> {
    for block in &graph.blocks {
        for op in &block.operations {
            if op.result.as_ref() == Some(var) {
                return Some(op);
            }
        }
    }
    None
}

/// `InstanceRepr.setfield` of a nested STRUCT writes the leaf SSA
/// (`write_option_fields` already stored `__discriminant` / `__pos_0`).
/// A Charon `AggregateKind::Adt` `Some`/`None` ctor carries the tag on
/// the leaf (`option_ctor.rs` `option_variant_ctor_tag`) and only writes
/// `__pos_0`. A getfield round-trip of that object is not the rtyper
/// shape: `heaptracker.all_fielddescrs` flattens, and
/// `rewrite_op_setfield` would abort a Ref store of the object into a
/// raw owner.
fn tagged_int_option_leaves_from_constructed_object(
    graph: &FunctionGraph,
    obj: &Variable,
) -> Option<(TaggedIntOptionDisc, Option<Variable>)> {
    let obj = peel_cast_instance(graph, obj);
    let mut disc = None;
    let mut payload = None;
    for block in &graph.blocks {
        for op in &block.operations {
            let OpKind::FieldWrite {
                base,
                field,
                value: crate::model::LinkArg::Value(stored),
                ..
            } = &op.kind
            else {
                continue;
            };
            if base != &obj {
                continue;
            }
            if field.name == "__discriminant" {
                disc = Some(stored.clone());
            } else if field.name == "__pos_0" {
                payload = Some(stored.clone());
            }
        }
    }
    if let Some(d) = disc {
        return Some((TaggedIntOptionDisc::Ssa(d), payload));
    }
    let tag = graph_defining_op(graph, &obj).and_then(|op| match &op.kind {
        OpKind::Call { target, .. } => {
            crate::front::option_ctor::option_variant_ctor_tag(target).map(|(_, tag)| tag)
        }
        _ => None,
    })?;
    Some((TaggedIntOptionDisc::Tag(tag), payload))
}

/// Also reads through `getitem(newtuple(..), i)` (`rtuple.py` `getitem_internal`).
fn peel_cast_instance(graph: &FunctionGraph, obj: &Variable) -> Variable {
    let mut cur = obj.clone();
    for _ in 0..8 {
        let Some(op) = graph_defining_op(graph, &cur) else {
            break;
        };
        if let Some(item) = peel_newtuple_getitem(graph, op) {
            if item == cur {
                break;
            }
            cur = item;
            continue;
        }
        if crate::model::cast_instance_root(&op.kind).is_none() {
            break;
        }
        let OpKind::Call { args, .. } = &op.kind else {
            break;
        };
        let Some(crate::model::LinkArg::Value(inner)) = args.first() else {
            break;
        };
        if inner == &cur {
            break;
        }
        cur = inner.clone();
    }
    cur
}

fn peel_newtuple_getitem(
    graph: &FunctionGraph,
    op: &crate::model::SpaceOperation,
) -> Option<Variable> {
    let (base, index) = getitem_base_and_index(graph, &op.kind)?;
    if index < 0 {
        return None;
    }
    let i = index as usize;
    newtuple_item(graph, &base, i)
}

fn getitem_base_and_index(graph: &FunctionGraph, kind: &OpKind) -> Option<(Variable, i64)> {
    match kind {
        OpKind::FieldRead { base, field, .. } => {
            let index = pos_field_index(&field.name)?;
            if !is_tuple_getitem_base(graph, base, field) {
                return None;
            }
            Some((base.clone(), index))
        }
        OpKind::ArrayRead { base, index, .. } => {
            let index = variable_const_int(graph, index)?;
            Some((base.clone(), index))
        }
        OpKind::Call { target, args, .. } if call_target_is_getitem(target) => {
            let base = args.first()?.as_variable()?.clone();
            let index = linkarg_const_int(graph, args.get(1)?)?;
            Some((base, index))
        }
        _ => None,
    }
}

fn call_target_is_getitem(target: &CallTarget) -> bool {
    match target {
        CallTarget::Method { name, .. } => name == "getitem" || name == "__getitem__",
        CallTarget::FunctionPath { segments, .. } => matches!(
            segments.last().map(|s| s.as_str()),
            Some("getitem" | "__getitem__")
        ),
        _ => false,
    }
}

fn pos_field_index(name: &str) -> Option<i64> {
    name.strip_prefix("__pos_")?.parse().ok()
}

fn is_tuple_name(name: &str) -> bool {
    majit_ir::descr::is_shaped_tuple_name(name) || majit_ir::descr::is_ll_tuple_name(name)
}

fn is_tuple_getitem_base(
    graph: &FunctionGraph,
    base: &Variable,
    field: &crate::model::FieldDescriptor,
) -> bool {
    if field.owner_root.as_deref().is_some_and(is_tuple_name) {
        return true;
    }
    base_is_newtuple_or_tuple_owner(graph, base)
}

fn base_is_newtuple_or_tuple_owner(graph: &FunctionGraph, base: &Variable) -> bool {
    let Some(op) = graph_defining_op(graph, base) else {
        return false;
    };
    match &op.kind {
        OpKind::NewTuple { .. } => true,
        OpKind::Call {
            result_ty: ValueType::Ref(Some(owner)),
            ..
        }
        | OpKind::Input {
            ty: ValueType::Ref(Some(owner)),
            ..
        } => is_tuple_name(owner),
        _ => false,
    }
}

fn newtuple_item(graph: &FunctionGraph, base: &Variable, index: usize) -> Option<Variable> {
    let base_op = graph_defining_op(graph, base)?;
    if let OpKind::NewTuple { args } = &base_op.kind {
        return args.get(index).cloned();
    }
    // Adapter rebuilds ctor + FieldWrite `__pos_N` as `newtuple`.
    let name = format!("__pos_{index}");
    for block in &graph.blocks {
        for op in &block.operations {
            let OpKind::FieldWrite {
                base: write_base,
                field,
                value: crate::model::LinkArg::Value(stored),
                ..
            } = &op.kind
            else {
                continue;
            };
            if write_base == base && field.name == name {
                return Some(stored.clone());
            }
        }
    }
    None
}

fn variable_const_int(graph: &FunctionGraph, v: &Variable) -> Option<i64> {
    match &graph_defining_op(graph, v)?.kind {
        OpKind::ConstInt(i) => Some(*i),
        OpKind::ConstUInt(u) if *u <= i64::MAX as u64 => Some(*u as i64),
        _ => None,
    }
}

fn linkarg_const_int(graph: &FunctionGraph, arg: &crate::model::LinkArg) -> Option<i64> {
    match arg {
        crate::model::LinkArg::Value(v) => variable_const_int(graph, v),
        crate::model::LinkArg::Const(c) => match c.value {
            crate::flowspace::model::ConstValue::Int(i) => Some(i),
            crate::flowspace::model::ConstValue::UInt(u) if u <= i64::MAX as u64 => Some(u as i64),
            _ => None,
        },
    }
}

fn variable_is_none_like(graph: &FunctionGraph, v: &Variable) -> bool {
    for block in &graph.blocks {
        for op in &block.operations {
            if op.result.as_ref() != Some(v) {
                continue;
            }
            return matches!(
                &op.kind,
                OpKind::ConstNone | OpKind::ConstInt(0) | OpKind::ConstUInt(0)
            );
        }
    }
    false
}

fn tagged_int_option_enum_owner(graph: &FunctionGraph, obj: &Variable) -> Option<String> {
    let obj = peel_cast_instance(graph, obj);
    let op = graph_defining_op(graph, &obj)?;
    let owner = match &op.kind {
        OpKind::Call {
            result_ty: ValueType::Ref(Some(owner)),
            ..
        }
        | OpKind::Input {
            ty: ValueType::Ref(Some(owner)),
            ..
        } => owner.as_str(),
        _ => return None,
    };
    Some(
        owner
            .strip_suffix("::Some")
            .or_else(|| owner.strip_suffix("::None"))
            .unwrap_or(owner)
            .to_string(),
    )
}

fn materialize_tagged_int_option_leaves(
    graph: &mut FunctionGraph,
    block: BlockId,
    value: crate::model::LinkArg,
    payload_ty: ValueType,
) -> Result<(Variable, Variable), LowerError> {
    match value {
        crate::model::LinkArg::Value(v) => {
            if let Some((disc, payload)) =
                tagged_int_option_leaves_from_constructed_object(graph, &v)
            {
                let disc = match disc {
                    TaggedIntOptionDisc::Ssa(d) => d,
                    TaggedIntOptionDisc::Tag(tag) => graph
                        .push_op_var(block, OpKind::ConstInt(tag), true)
                        .expect("ConstInt"),
                };
                let payload = match payload {
                    Some(p) => p,
                    None => graph
                        .push_op_var(block, OpKind::ConstInt(0), true)
                        .expect("ConstInt"),
                };
                return Ok((disc, payload));
            }
            if variable_is_none_like(graph, &v) {
                let zero = graph
                    .push_op_var(block, OpKind::ConstInt(0), true)
                    .expect("ConstInt");
                return Ok((zero.clone(), zero));
            }
            let option_owner = tagged_int_option_enum_owner(graph, &v);
            let some_owner = option_owner.as_ref().map(|owner| format!("{owner}::Some"));
            let word = crate::layout::target_word_size();
            let payload_width = if matches!(payload_ty, ValueType::Int) {
                crate::model::ScalarFieldWidth::Signed
            } else {
                crate::model::ScalarFieldWidth::Unsigned
            };
            let disc = graph
                .push_op_var(
                    block,
                    OpKind::FieldRead {
                        base: v.clone(),
                        field: tagged_int_option_object_leaf(
                            "__discriminant",
                            0,
                            crate::model::ScalarFieldWidth::Signed,
                            option_owner,
                        ),
                        ty: ValueType::Int,
                        pure: true,
                    },
                    true,
                )
                .expect("tagged int Option discriminant");
            let payload = graph
                .push_op_var(
                    block,
                    OpKind::FieldRead {
                        base: v,
                        field: tagged_int_option_object_leaf(
                            "__pos_0",
                            word,
                            payload_width,
                            some_owner,
                        ),
                        ty: payload_ty,
                        pure: true,
                    },
                    true,
                )
                .expect("tagged int Option payload");
            Ok((disc, payload))
        }
        crate::model::LinkArg::Const(constant) => match &constant.value {
            crate::flowspace::model::ConstValue::None
            | crate::flowspace::model::ConstValue::Int(0)
            | crate::flowspace::model::ConstValue::UInt(0) => {
                let zero = graph
                    .push_op_var(block, OpKind::ConstInt(0), true)
                    .expect("ConstInt");
                Ok((zero.clone(), zero))
            }
            _ => Err(LowerError::Unsupported(
                "tagged int Option field store of a non-None constant".to_string(),
            )),
        },
    }
}

fn materialize_tagged_raw_option_payload(
    graph: &mut FunctionGraph,
    block: BlockId,
    value: crate::model::LinkArg,
) -> Result<Variable, LowerError> {
    match value {
        crate::model::LinkArg::Value(v) => Ok(v),
        crate::model::LinkArg::Const(constant) => match &constant.value {
            crate::flowspace::model::ConstValue::None
            | crate::flowspace::model::ConstValue::Int(0)
            | crate::flowspace::model::ConstValue::UInt(0) => Ok(graph
                .push_op_var(block, OpKind::ConstNone, true)
                .expect("ConstNone")),
            _ => Err(LowerError::Unsupported(
                "tagged raw Option field store of a non-null constant".to_string(),
            )),
        },
    }
}

/// Operand of a mix-level store into a harvested low-level struct field
/// (`annlowlevel.py` `LLStrEntry.specialize_call` /
/// `CastObjectToPtrEntry.specialize_call`). A Variable, or
/// `ConstValue::None` materialised as `ConstNone`. Any other Const is
/// not a high-level string / instance.
pub(in crate::front::mir) fn emit_harvested_llptr_store_operand(
    graph: &mut FunctionGraph,
    block: BlockId,
    value: LinkArg,
    field_name: &str,
    kind: HarvestedLlptrKind,
) -> Result<LinkArg, LowerError> {
    let (unsupported, expect_msg) = match kind {
        HarvestedLlptrKind::StrPtr => (
            format!("llstr of a non-None constant into harvested STRPTR field {field_name}"),
            "llstr defines a result",
        ),
        HarvestedLlptrKind::ObjectPtr => (
            format!(
                "cast_instance_to_base_ptr of a non-None constant into harvested OBJECTPTR field {field_name}"
            ),
            "cast_instance_to_base_ptr defines a result",
        ),
    };
    let operand = match value {
        LinkArg::Value(var) => var,
        LinkArg::Const(constant) => match &constant.value {
            crate::flowspace::model::ConstValue::None => graph
                .push_op_var(block, OpKind::ConstNone, true)
                .expect(expect_msg),
            _ => return Err(LowerError::Unsupported(unsupported)),
        },
    };
    let call = match kind {
        HarvestedLlptrKind::StrPtr => crate::model::llstr_call(operand),
        HarvestedLlptrKind::ObjectPtr => crate::model::cast_instance_to_base_ptr_call(operand),
    };
    Ok(LinkArg::Value(
        graph.push_op_var(block, call, true).expect(expect_msg),
    ))
}

/// Store a CCHARP operand as the int-banked field (`rffi.py` `CCHARP`).
/// `rptr.py` `PtrRepr.rtype_setattr` / `rtuple.py` `newtuple` take the
/// operand with `hop.inputarg` (converted to the field repr); a missing
/// conversion is a `TyperError`. CCHARP paints Unsigned only for a raw `*u8`
/// field. A `cast_instance` Ref retype would union `SomePtr` with
/// `SomeInstance`. A harvested `STRPTR` / `OBJECTPTR` field converts
/// through [`emit_harvested_llptr_store_operand`] first
/// (`InstanceRepr.rtype_setattr` / `HighLevelOp.inputargs`).
fn ctor_ccharp_field_store(
    graph: &mut FunctionGraph,
    block: BlockId,
    ctor: &AggregateCtor,
    field: &AggregateField,
    value: &Variable,
) -> Result<(Variable, ValueType), LowerError> {
    if field.cell_address {
        // Raw cell address. `history.getkind` of a raw Ptr is `'int'`.
        return Ok((value.clone(), ValueType::Int));
    }
    if let Some(null) = &field.rust_vec_null {
        // Nullable `RustVec` header. `history.getkind` of that raw Ptr
        // is `'int'`, and `hop.inputarg` converts the Void `None` to its
        // null.
        let stored = if value_is_void(value) {
            null.push(graph, block)
        } else {
            value.clone()
        };
        return Ok((stored, ValueType::Unsigned));
    }
    if field.list_of_str {
        // The operand stays the moved rust-heap header.
        // `HighLevelOp.convertvar` runs in `jtransform` before
        // `rewrite_op_setfield`.
        return Ok((
            value.clone(),
            ValueType::Ref(Some(crate::front::mir::RPY_LIST_OF_STR.to_string())),
        ));
    }
    if field.str_value {
        let stored = if graph_var_is_constant_null(graph, value) {
            intern_dest_typed_nullptr(graph, block, "str")
        } else {
            value.clone()
        };
        return Ok((stored, ValueType::Str));
    }
    if field.fat_struct && field.list_ref {
        // Interned list word (`rlist.py` `FixedSizeListRepr`).
        return Ok((value.clone(), f1_field_fat_data_value_type(true)));
    }
    if field.raw_owned_root.is_some() {
        // The operand stays the moved by-value struct. `jtransform`
        // boxes it before `rewrite_op_setfield`. The stored word is the
        // raw pointer: `history.py getkind` is `'int'` and
        // `descr.py get_type_flag` is `FLAG_UNSIGNED`
        // (`rclass.py getgcflavor`).
        return Ok((value.clone(), ValueType::Unsigned));
    }
    if ctor_field_is_raw_u8(ctor, field) {
        if value.concretetype().as_ref().is_some_and(lltype_is_ccharp) {
            return Ok((value.clone(), ValueType::Unsigned));
        }
        if ctor_operand_is_int_or_untyped(value) {
            stamp_as_ccharp(value);
            return Ok((value.clone(), ValueType::Unsigned));
        }
        return Err(LowerError::Unsupported(format!(
            "raw *u8 field {}.{} store of {:?} (PtrRepr.rtype_setattr / newtuple hop.inputarg)",
            ctor.result_owner,
            field.name,
            value.concretetype(),
        )));
    }
    if let Some(kind) = field.harvested_llptr {
        let wrapped = emit_harvested_llptr_store_operand(
            graph,
            block,
            LinkArg::Value(value.clone()),
            &field.name,
            kind,
        )?;
        let stored = wrapped
            .as_variable()
            .cloned()
            .expect("harvested llptr store materialises a Variable");
        return Ok((
            stored,
            positional_ctor_field_value_type(
                &ctor.result_owner,
                &field.name,
                field
                    .declared_value_type
                    .clone()
                    .unwrap_or_else(|| field.ty.clone()),
            ),
        ));
    }
    let (field_owner, _) = ctor_field_write_owner(ctor, field);
    if crate::codewriter::heaptracker::is_object_header_typeptr(&field_owner, &field.name) {
        // `jtransform.py is_typeptr_getset`: CLASSTYPE word, kind int.
        let stored = push_cast_ptr_to_int(graph, block, value.clone());
        return Ok((stored, ValueType::Int));
    }
    let dest_vt = positional_ctor_field_value_type(
        &ctor.result_owner,
        &field.name,
        field
            .declared_value_type
            .clone()
            .unwrap_or_else(|| field.ty.clone()),
    );
    let stored = match &field.narrow_root {
        Some(root)
            if nullptr_root_is_the_word_type(root) && graph_var_is_constant_null(graph, value) =>
        {
            intern_dest_typed_nullptr(graph, block, root)
        }
        Some(root) => {
            let narrowed = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            graph.block_mut(block).operations.push(SpaceOperation {
                result: Some(narrowed.clone()),
                kind: crate::model::cast_instance_call(root, value.clone()),
            });
            narrowed
        }
        None if str_dest_nullptr_root(&dest_vt).is_some()
            && graph_var_is_constant_null(graph, value) =>
        {
            intern_dest_typed_nullptr(graph, block, "str")
        }
        None => value.clone(),
    };
    // `S._flds[name]` is the inlined STRUCT (`flatten` / `getsubstruct`).
    // Missing intern plus a missing declared kind is `Ref` with no class,
    // which drops that identity before `flowin_op` can retarget
    // `prefix.rest`.
    if let Some(owner) = &field.by_value_struct {
        return Ok((stored, ValueType::Ref(Some(owner.clone()))));
    }
    Ok((stored, dest_vt))
}

/// A raw pointer as the Signed word a word cell or a `usize` formal holds.
///
/// `rbuiltin.py rtype_cast_ptr_to_int` of a nullptr is 0. An operand that
/// is already an integer stays that word.
pub(in crate::front::mir) fn raw_pointer_word(
    graph: &mut FunctionGraph,
    block: BlockId,
    value: &Variable,
) -> Variable {
    if let Some(ct) = value.concretetype() {
        // `try_getkind` maps raw pointers (including `Ptr(Struct(raw) "RustVec")`
        // stamped by `stamp_rust_vec_header`) to `Signed`, but the annotator
        // types those as `SomeRustVec` rather than `SomeInteger`. Emit
        // `cast_ptr_to_int` for any pointer (`rbuiltin.py
        // rtype_cast_ptr_to_int`).
        if !matches!(
            ct,
            crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Ptr(_)
        ) {
            match crate::model::try_getkind(&ct, true, true, true) {
                Ok(crate::model::ConcreteType::Signed) => return value.clone(),
                Ok(crate::model::ConcreteType::Void) => {
                    return graph
                        .push_op_var(block, OpKind::ConstInt(0), true)
                        .expect("ConstInt");
                }
                _ => {}
            }
        }
    }
    crate::front::mir::push_cast_ptr_to_int(graph, block, value.clone())
}

/// `value` is the Void constant `None` (`rnone.py` `NoneRepr`).
pub(in crate::front::mir) fn value_is_void(value: &Variable) -> bool {
    crate::model::FunctionGraph::concretetype_of(value) == crate::model::ConcreteType::Void
}

/// Untyped (`concretetype` missing) or int-kind (`history.py` `getkind` int).
fn ctor_operand_is_int_or_untyped(value: &Variable) -> bool {
    let Some(ct) = value.concretetype() else {
        return true;
    };
    crate::model::try_getkind(&ct, true, true, true)
        .is_ok_and(|kind| matches!(kind, crate::model::ConcreteType::Signed))
}

/// Tuple intern spelling `*mut u8` / `*const u8`, or a struct field whose
/// declared type is that raw byte pointer.
fn ctor_field_is_raw_u8(ctor: &AggregateCtor, field: &AggregateField) -> bool {
    if field.raw_u8 {
        return true;
    }
    positional_shape_metadata(&ctor.result_owner).is_some_and(|(rows, _)| {
        rows.iter()
            .any(|row| row.name == field.name && (row.ty == "*mut u8" || row.ty == "*const u8"))
    })
}

/// Field bank of a ctor write (`rtuple.py` `TupleRepr` / `rclass.py`
/// `InstanceRepr.rtype_setattr` FIELDTYPE / `Struct._flds`).
///
/// The write kind is the item lltype (`items_r[i].lowleveltype`,
/// [`tyref_aggregate_field_value_type`]); a named struct passes the
/// Charon-declared field type on [`AggregateField::declared_value_type`].
/// A spelling table `_ => Ref` overlay would paint a raw `Ptr`
/// (`*mut usize`) as `Ref` while the stored word is Signed. An ADT variant
/// (`Result<Wtf8Buf, E>::Ok.__pos_0`) declares its instantiated field kind,
/// not `Ref(None)`. The stored operand's kind is never consulted, so
/// setattr and getattr agree.
pub(in crate::front::mir) fn positional_ctor_field_value_type(
    result_owner: &str,
    field_name: &str,
    fallback: ValueType,
) -> ValueType {
    crate::virtualizable_decl::overlay_virtualizable_llfield_value_type(
        result_owner,
        field_name,
        fallback,
    )
}

/// Intern `__pos_N` FORCE from the constructor's item TyRef kinds
/// (`rtuple.py` `TupleRepr` `items_r[i].lowleveltype`). Shaped tuples
/// have no TypeDecl harvest; `_init_classdef` would otherwise seed
/// `positional_shape_forced_attributes` from the spelling table.
pub(in crate::front::mir) fn intern_positional_ctor_field_kinds<'a, I>(
    result_owner: &str,
    fields: I,
) where
    I: IntoIterator<Item = (&'a str, &'a ValueType)>,
{
    if !majit_ir::descr::is_shaped_tuple_name(result_owner)
        && !majit_ir::descr::is_shaped_array_name(result_owner)
    {
        return;
    }
    let kinds: Vec<(String, ValueType)> = fields
        .into_iter()
        .map(|(name, ty)| (name.to_string(), ty.clone()))
        .collect();
    if kinds.is_empty() {
        return;
    }
    crate::annotator::classdesc::register_struct_fields_with_layout(result_owner, &kinds, None);
}

/// Build `shape` in `block` from operand values already in hand — a call of
/// a constructor function item.  `Err` for a shape that has no operands to
/// build from.
pub(crate) fn emit_aggregate_value(
    graph: &mut FunctionGraph,
    block: BlockId,
    shape: &AggregateShape,
    args: &[Variable],
) -> Result<Variable, String> {
    match shape {
        AggregateShape::Discriminant(tag) => Ok(graph
            .push_op_var(block, OpKind::ConstInt(*tag), true)
            .expect("ConstInt produces a value")),
        AggregateShape::UnsignedZero => Ok(graph
            .push_op_var(block, OpKind::ConstUInt(0), true)
            .expect("ConstUInt produces a value")),
        AggregateShape::Operand { index, .. } => args
            .get(*index)
            .cloned()
            .ok_or_else(|| format!("constructor call has no operand {index}")),
        AggregateShape::Ctor(ctor) if ctor.fields.len() == args.len() => {
            emit_aggregate_ctor(graph, block, ctor, args).map_err(|e| e.to_string())
        }
        other => Err(format!("constructor call cannot build {other:?}")),
    }
}

#[cfg(test)]
pub(in crate::front::mir) fn rewire_disc_combinator_sites(
    graph: &mut FunctionGraph,
    sites: &[DiscCombinatorSite],
    spec: crate::ErrorCarrierSpec<'_>,
) -> usize {
    let mut unused = Vec::new();
    rewire_disc_combinator_sites_into(graph, sites, spec, &mut unused)
}

pub(in crate::front::mir) fn rewire_disc_combinator_sites_into(
    graph: &mut FunctionGraph,
    sites: &[DiscCombinatorSite],
    spec: crate::ErrorCarrierSpec<'_>,
    native_header_tag_sites: &mut Vec<(Variable, TyRef)>,
) -> usize {
    let rewritten = sites
        .iter()
        .filter(|site| {
            rewire_one_disc_combinator(graph, site, spec, native_header_tag_sites).is_ok()
        })
        .count();
    crate::front::result_exc::split_trailing_ops_off_canraise_blocks(graph);
    rewritten
}

pub(in crate::front::mir) fn rewire_one_disc_combinator(
    graph: &mut FunctionGraph,
    site: &DiscCombinatorSite,
    spec: crate::ErrorCarrierSpec<'_>,
    native_header_tag_sites: &mut Vec<(Variable, TyRef)>,
) -> Result<(), String> {
    match site.kind {
        DiscCombinator::ResultIsOk | DiscCombinator::ResultIsErr => {
            rewire_result_is_ok_err(graph, site)
        }
        _ => rewire_disc_combinator_diamond(graph, site, spec, native_header_tag_sites),
    }
}

fn record_inline_vec_option_tag(
    site: &DiscCombinatorSite,
    disc: &Variable,
    sink: &mut Vec<(Variable, TyRef)>,
) {
    if let Some(ty) = &site.recv_ty {
        sink.push((disc.clone(), clone_tyref(ty)));
    }
}

/// A `?` on the combinator's result reads the discriminant and switches on
/// it in the block of the call. `unsimplify.py` `split_block` moves those
/// ops and the switch to a successor, which leaves the call (and its
/// `cast_instance`) last in a block that ends in a plain goto. A
/// `LastException` block stays whole: its raising operation is the last.
fn split_after_combinator_call(graph: &mut FunctionGraph, a: usize, ci: usize) {
    let block = &graph.blocks[a];
    if matches!(block.exitswitch, Some(ExitSwitch::LastException)) {
        return;
    }
    let casts = block.operations[ci].result.as_ref().is_some_and(|result| {
        block
            .operations
            .get(ci + 1)
            .is_some_and(|op| crate::model::cast_instance_of(&op.kind, result).is_some())
    });
    let end = ci + 1 + usize::from(casts);
    if end == block.operations.len() && block.exitswitch.is_none() {
        return;
    }
    let block_id = block.id;
    crate::unsimplify::split_block(graph, block_id, end, None);
}

pub(in crate::front::mir) fn locate_combinator_call(
    graph: &mut FunctionGraph,
    site: &DiscCombinatorSite,
    method: &str,
    name: &str,
) -> Result<(usize, usize, Variable, Vec<Variable>), String> {
    // `result_exc` renames a can-raise call's result to its `Ok` payload
    // (`remint_call_as_payload`); the call then keeps only its arguments.
    let is_call = |op: &SpaceOperation| {
        op.result.as_ref() == Some(&site.result_var)
            || (!site.call_args.is_empty()
                && matches!(
                    &op.kind,
                    OpKind::Call { target, args, .. }
                        if call_target_leaf(target)
                            .is_some_and(|leaf| template_method_leaf(leaf) == method)
                            && *args == site.call_args
                ))
    };
    let a = graph
        .blocks
        .iter()
        .position(|block| block.operations.iter().any(is_call))
        .ok_or_else(|| format!("{name}: {method} result var has no producer block"))?;
    let ci = graph.blocks[a]
        .operations
        .iter()
        .position(is_call)
        .ok_or_else(|| format!("{name}: {method} call not found in block {a}"))?;
    split_after_combinator_call(graph, a, ci);
    let result_var = graph.blocks[a].operations[ci]
        .result
        .as_ref()
        .ok_or_else(|| format!("{name}: {method} call has no result"))?;
    let ops_len = graph.blocks[a].operations.len();
    let flow_result = if ci + 1 == ops_len {
        result_var.clone()
    } else if ci + 2 == ops_len {
        let cast = &graph.blocks[a].operations[ci + 1];
        match cast.result.as_ref() {
            Some(narrowed) if crate::model::cast_instance_of(&cast.kind, result_var).is_some() => {
                narrowed.clone()
            }
            _ => {
                return Err(format!(
                    "{name}: {method} call is not the last op of block {a}"
                ));
            }
        }
    } else {
        return Err(format!(
            "{name}: {method} call is not the last op of block {a}"
        ));
    };
    let args = match &graph.blocks[a].operations[ci].kind {
        OpKind::Call { target, args, .. }
            if call_target_leaf(target)
                .is_some_and(|leaf| template_method_leaf(leaf) == method) =>
        {
            args.iter().map(|arg| arg.clone().into_variable()).collect()
        }
        other => {
            return Err(format!(
                "{name}: {method} producer is not a method or FunctionPath call: {other:?}"
            ));
        }
    };
    Ok((a, ci, flow_result, args))
}

/// Ops `ci..=remove_upto` are the combinator call and, when it is
/// second-to-last, its trailing `cast_instance` (`locate_combinator_call`).
fn combinator_remove_upto(ops_len: usize, ci: usize) -> usize {
    if ci + 2 == ops_len { ci + 1 } else { ci }
}

/// Variables `FreshMallocs` will still accept after `ci..=remove_upto`
/// is deleted: every block inputarg and every remaining op result.
/// Extra-live can name a def from another block on this goto; those
/// stay.
fn combinator_surviving_vars(
    graph: &FunctionGraph,
    block_idx: usize,
    ci: usize,
    remove_upto: usize,
) -> std::collections::HashSet<Variable> {
    let mut defined = std::collections::HashSet::new();
    for (bi, block) in graph.blocks.iter().enumerate() {
        defined.extend(block.inputargs.iter().cloned());
        for (oi, op) in block.operations.iter().enumerate() {
            if bi == block_idx && (ci..=remove_upto).contains(&oi) {
                continue;
            }
            if let Some(v) = &op.result {
                defined.insert(v.clone());
            }
        }
    }
    defined
}

/// The combinator call and its trailing `cast_instance` are the same
/// value (`locate_combinator_call` `flow_result`). Map those results
/// onto `flow_result` so `carried` drops them. Any other exit arg
/// without a def is a front defect: decline, never rewrite it.
fn prepare_combinator_saved_exit(
    graph: &FunctionGraph,
    a: usize,
    ci: usize,
    flow_result: &Variable,
    name: &str,
    method: &str,
) -> Result<(Link, usize), String> {
    let remove_upto = combinator_remove_upto(graph.blocks[a].operations.len(), ci);
    let mut removed = std::collections::HashSet::new();
    for op in &graph.blocks[a].operations[ci..=remove_upto] {
        if let Some(v) = &op.result {
            removed.insert(v.clone());
        }
    }
    let mut saved_exit = graph.blocks[a].exits[0].clone();
    for arg in &mut saved_exit.args {
        if let LinkArg::Value(v) = arg
            && removed.contains(v)
        {
            *v = flow_result.clone();
        }
    }
    let defined = combinator_surviving_vars(graph, a, ci, remove_upto);
    for arg in &saved_exit.args {
        if let LinkArg::Value(v) = arg
            && *v != *flow_result
            && !defined.contains(v)
        {
            return Err(format!(
                "{name}: {method} exit carries undefined {}",
                v.name()
            ));
        }
    }
    Ok((saved_exit, remove_upto))
}

pub(in crate::front::mir) fn rewire_result_is_ok_err(
    graph: &mut FunctionGraph,
    site: &DiscCombinatorSite,
) -> Result<(), String> {
    let name = graph.name.clone();
    let method = site.kind.method_name();
    let (a, ci, flow_result, args) = locate_combinator_call(graph, site, method, &name)?;
    if args.len() != 1 {
        return Err(format!("{name}: {method} is not a one-arg call"));
    }
    if flow_result != site.result_var {
        return Err(format!("{name}: {method} carried a trailing cast"));
    }
    let recv = args[0].clone();
    let a_id = graph.blocks[a].id;
    graph.blocks[a].operations.truncate(ci);
    let disc = emit_enum_disc_read(
        graph,
        a_id,
        recv,
        &site.recv_owner,
        site.recv_tag0_vsid.or(site.recv_tag1_vsid),
    );
    let tag = graph
        .push_op_var(
            a_id,
            OpKind::ConstInt(if site.kind == DiscCombinator::ResultIsOk {
                0
            } else {
                1
            }),
            true,
        )
        .expect("ConstInt produces a value");
    graph.block_mut(a_id).operations.push(SpaceOperation {
        result: Some(site.result_var.clone()),
        kind: OpKind::BinOp {
            op: "eq".to_string(),
            lhs: disc,
            rhs: tag,
            result_ty: ValueType::Bool,
        },
    });
    Ok(())
}

pub(in crate::front::mir) fn rewire_disc_combinator_diamond(
    graph: &mut FunctionGraph,
    site: &DiscCombinatorSite,
    spec: crate::ErrorCarrierSpec<'_>,
    native_header_tag_sites: &mut Vec<(Variable, TyRef)>,
) -> Result<(), String> {
    let name = graph.name.clone();
    let method = site.kind.method_name();
    let (a, ci, flow_result, args) = locate_combinator_call(graph, site, method, &name)?;
    let recv = args
        .first()
        .cloned()
        .ok_or_else(|| format!("{name}: {method} missing receiver"))?;
    let extra = args.get(1).cloned();
    if site.kind == DiscCombinator::OptionFilter {
        return rewire_option_filter_diamond(
            graph,
            site,
            a,
            ci,
            recv,
            extra,
            flow_result,
            &name,
            native_header_tag_sites,
        );
    }
    let exception_lowered = matches!(graph.blocks[a].exitswitch, Some(ExitSwitch::LastException));
    let [exit] = graph.blocks[a].exits.as_slice() else {
        if exception_lowered && graph.blocks[a].exits.len() == 2 {
            return rewire_result_map_last_exception(
                graph,
                site,
                spec,
                (a, ci),
                recv,
                extra,
                flow_result,
            );
        }
        return Err(format!(
            "{name}: {method} block does not have a single exit"
        ));
    };
    if graph.blocks[a].exitswitch.is_some()
        || exit.exitcase.is_some()
        || exit.last_exception.is_some()
        || exit.last_exc_value.is_some()
    {
        return Err(format!("{name}: {method} exit is not a plain goto"));
    }
    let (saved_exit, remove_upto) =
        prepare_combinator_saved_exit(graph, a, ci, &flow_result, &name, method)?;
    let b_target = saved_exit.target;
    let mut carried: Vec<Variable> = Vec::new();
    for arg in &saved_exit.args {
        if let LinkArg::Value(v) = arg
            && *v != flow_result
            && !carried.contains(v)
        {
            carried.push(v.clone());
        }
    }

    let (then_is_tag1, then_needs_recv, then_needs_extra, else_needs_recv, else_needs_extra) =
        match site.kind {
            DiscCombinator::OptionFilter => unreachable!("filter has its own diamond"),
            DiscCombinator::OptionOkOr | DiscCombinator::OptionOkOrElse => {
                (true, true, false, false, true)
            }
            DiscCombinator::OptionMap | DiscCombinator::OptionAndThen => {
                (true, true, true, false, false)
            }
            DiscCombinator::ResultMap | DiscCombinator::ResultAndThen => {
                (false, true, true, true, false)
            }
            DiscCombinator::ResultUnwrapOrElse | DiscCombinator::ResultOrElse => {
                (false, true, false, true, true)
            }
            DiscCombinator::ResultOk => (false, true, false, false, false),
            DiscCombinator::ResultErr => (true, true, false, false, false),
            DiscCombinator::ResultIsOk | DiscCombinator::ResultIsErr => unreachable!(),
        };
    // A function-item callable is named, not threaded: only a closure env or
    // a plain value argument flows into the arm.
    let extra = extra.filter(|_| site.fn_item_segments.is_none());
    let mut then_sources = carried.clone();
    if then_needs_recv && !then_sources.contains(&recv) {
        then_sources.push(recv.clone());
    }
    if then_needs_extra
        && let Some(extra) = extra.as_ref()
        && !then_sources.contains(extra)
    {
        then_sources.push(extra.clone());
    }
    let mut else_sources = carried.clone();
    if else_needs_recv && !else_sources.contains(&recv) {
        else_sources.push(recv.clone());
    }
    if else_needs_extra
        && let Some(extra) = extra.as_ref()
        && !else_sources.contains(extra)
    {
        else_sources.push(extra.clone());
    }

    let (then_bb, then_inputs) = graph.create_block_with_arg_vars(then_sources.len());
    let (else_bb, else_inputs) = graph.create_block_with_arg_vars(else_sources.len());

    let then_value = build_disc_arm(
        graph,
        site,
        then_bb,
        &recv,
        &then_sources,
        &then_inputs,
        extra.as_ref(),
        true,
        &name,
    )?;
    close_disc_arm(
        graph,
        site,
        then_bb,
        &then_value,
        &then_sources,
        &then_inputs,
        &saved_exit,
        &flow_result,
        b_target,
        true,
        &name,
    )?;

    let else_value = build_disc_arm(
        graph,
        site,
        else_bb,
        &recv,
        &else_sources,
        &else_inputs,
        extra.as_ref(),
        false,
        &name,
    )?;
    close_disc_arm(
        graph,
        site,
        else_bb,
        &else_value,
        &else_sources,
        &else_inputs,
        &saved_exit,
        &flow_result,
        b_target,
        false,
        &name,
    )?;

    let a_id = graph.blocks[a].id;
    for _ in ci..=remove_upto {
        graph.blocks[a].operations.remove(ci);
    }
    // Option receivers switch on their representation
    // (`emit_option_recv_tag`). Result combinators fall through to
    // `__discriminant`.
    let disc = emit_option_recv_tag(graph, a_id, recv, site);
    record_inline_vec_option_tag(site, &disc, native_header_tag_sites);
    if then_is_tag1 {
        graph.set_branch(a_id, disc, then_bb, then_sources, else_bb, else_sources);
    } else {
        graph.set_branch(a_id, disc, else_bb, else_sources, then_bb, then_sources);
    }
    let _ = spec;
    Ok(())
}

pub(in crate::front::mir) fn rewire_option_filter_diamond(
    graph: &mut FunctionGraph,
    site: &DiscCombinatorSite,
    a: usize,
    ci: usize,
    recv: Variable,
    extra: Option<Variable>,
    flow_result: Variable,
    name: &str,
    native_header_tag_sites: &mut Vec<(Variable, TyRef)>,
) -> Result<(), String> {
    use crate::front::option_variant::emit_narrow;
    use crate::front::option_variant::{
        close_goto_mixed, emit_option_variant, map_source, reproduce_exit_args,
    };

    let env = match site.fn_item_segments {
        Some(_) => None,
        None => Some(extra.ok_or_else(|| format!("{name}: filter missing predicate"))?),
    };
    let [exit] = graph.blocks[a].exits.as_slice() else {
        return Err(format!("{name}: filter block does not have a single exit"));
    };
    if graph.blocks[a].exitswitch.is_some()
        || exit.exitcase.is_some()
        || exit.last_exception.is_some()
        || exit.last_exc_value.is_some()
    {
        return Err(format!("{name}: filter exit is not a plain goto"));
    }
    let (saved_exit, remove_upto) =
        prepare_combinator_saved_exit(graph, a, ci, &flow_result, name, "filter")?;
    let b_target = saved_exit.target;
    let mut carried: Vec<Variable> = Vec::new();
    for arg in &saved_exit.args {
        if let LinkArg::Value(v) = arg
            && *v != flow_result
            && !carried.contains(v)
        {
            carried.push(v.clone());
        }
    }

    let mut some_sources = carried.clone();
    if !some_sources.contains(&recv) {
        some_sources.push(recv.clone());
    }
    if let Some(env) = env.as_ref()
        && !some_sources.contains(env)
    {
        some_sources.push(env.clone());
    }
    let none_sources = carried.clone();
    let (some_bb, some_inputs) = graph.create_block_with_arg_vars(some_sources.len());
    let (none_bb, none_inputs) = graph.create_block_with_arg_vars(none_sources.len());

    // A niche result is the pointer or null. An aggregate `None` would make
    // the caller's null test read a live object. A scalar niche is the
    // integer 0 (`rint.py` `IntegerRepr.rtype_bool`).
    let none = emit_option_result_none(graph, none_bb, site);
    let none_args = reproduce_exit_args(
        &saved_exit,
        &flow_result,
        &none,
        &none_sources,
        &none_inputs,
        name,
    )?;
    stamp_scalar_overlay_dest(graph, site, b_target, &none, &none_args);
    close_goto_mixed(graph, none_bb, b_target, none_args);

    let recv_in = map_source(&some_sources, &some_inputs, &recv)
        .ok_or_else(|| format!("{name}: filter receiver not threaded"))?;
    let env_in = disc_callable_env(site, &some_sources, &some_inputs, env.as_ref(), name)?;
    // Niche `Some` is the option word itself. `__pos_0` would load a field
    // of that object (pointer) or of an integer (scalar).
    let payload = option_recv_payload(graph, some_bb, recv_in, site);
    let pred = emit_disc_callable(
        graph,
        some_bb,
        site,
        env_in,
        (
            payload.clone(),
            site.payload1_ty.clone(),
            site.payload1_class.clone(),
        ),
    )?;

    let mut keep_sources = some_inputs.clone();
    keep_sources.push(payload.clone());
    let (keep_bb, keep_inputs) = graph.create_block_with_arg_vars(keep_sources.len());
    let (drop_bb, drop_inputs) = graph.create_block_with_arg_vars(some_inputs.len());
    let keep_payload = keep_inputs
        .last()
        .cloned()
        .ok_or_else(|| format!("{name}: filter keep arm missing payload"))?;
    let keep_payload = emit_narrow(graph, keep_bb, keep_payload, &site.result_payload1_class);
    let some = if site.result_niche || site.result_scalar_niche {
        keep_payload
    } else {
        emit_option_variant(
            graph,
            keep_bb,
            &site.result_owner,
            1,
            Some((
                &site.result_tag1_owner,
                keep_payload,
                site.result_payload1_ty.clone(),
            )),
            site.result_tag1_vsid,
        )
    };
    let drop_none = emit_option_result_none(graph, drop_bb, site);

    let mut keep_exit = Vec::new();
    let mut drop_exit = Vec::new();
    for arg in &saved_exit.args {
        match arg {
            LinkArg::Const(c) => {
                keep_exit.push(LinkArg::Const(c.clone()));
                drop_exit.push(LinkArg::Const(c.clone()));
            }
            LinkArg::Value(v) if *v == flow_result => {
                keep_exit.push(LinkArg::Value(some.clone()));
                drop_exit.push(LinkArg::Value(drop_none.clone()));
            }
            LinkArg::Value(v) => {
                let in_some = map_source(&some_sources, &some_inputs, v)
                    .ok_or_else(|| format!("{name}: filter exit arg not threaded"))?;
                let in_keep = map_source(&keep_sources, &keep_inputs, &in_some)
                    .ok_or_else(|| format!("{name}: filter keep exit arg not threaded"))?;
                let in_drop = map_source(&some_inputs, &drop_inputs, &in_some)
                    .ok_or_else(|| format!("{name}: filter drop exit arg not threaded"))?;
                keep_exit.push(LinkArg::Value(in_keep));
                drop_exit.push(LinkArg::Value(in_drop));
            }
        }
    }
    stamp_scalar_overlay_dest(graph, site, b_target, &some, &keep_exit);
    stamp_scalar_overlay_dest(graph, site, b_target, &drop_none, &drop_exit);
    close_goto_mixed(graph, keep_bb, b_target, keep_exit);
    close_goto_mixed(graph, drop_bb, b_target, drop_exit);
    graph.set_branch(
        some_bb,
        pred,
        keep_bb,
        keep_sources,
        drop_bb,
        some_inputs.clone(),
    );

    let a_id = graph.blocks[a].id;
    for _ in ci..=remove_upto {
        graph.blocks[a].operations.remove(ci);
    }
    let disc = emit_option_recv_tag(graph, a_id, recv, site);
    record_inline_vec_option_tag(site, &disc, native_header_tag_sites);
    graph.set_branch(a_id, disc, some_bb, some_sources, none_bb, none_sources);
    Ok(())
}

/// The arm's closure env for `site`: the threaded `extra`, or `None` for a
/// function-item callable.
pub(in crate::front::mir) fn disc_callable_env(
    site: &DiscCombinatorSite,
    sources: &[Variable],
    inputs: &[Variable],
    extra: Option<&Variable>,
    name: &str,
) -> Result<Option<Variable>, String> {
    if site.fn_item_segments.is_some() {
        return Ok(None);
    }
    let method = site.kind.method_name();
    let extra = extra.ok_or_else(|| format!("{name}: {method} missing closure"))?;
    crate::front::option_variant::map_source(sources, inputs, extra)
        .map(Some)
        .ok_or_else(|| format!("{name}: {method} env not threaded"))
}

/// The arm stores a scoped-Result call as outer-shell data, so the call
/// block must not also build that shell. `catch_and_rewrap` needs the
/// call's own result on the block exit (`flowcontext.py` `guessexception`).
fn stores_scoped_call(site: &DiscCombinatorSite, is_then: bool) -> bool {
    site.fn_item_ctor.is_none()
        && site.stored_scoped_result.is_some()
        && matches!(
            (site.kind, is_then),
            (DiscCombinator::OptionMap, true)
                | (DiscCombinator::ResultMap, true)
                | (DiscCombinator::OptionOkOrElse, false)
        )
}

/// `produced` is the arm call, not a `Some`/`Ok`/`Err` shell the arm built.
fn produced_by_scoped_call(graph: &FunctionGraph, block: BlockId, produced: &Variable) -> bool {
    graph.block(block).operations.iter().any(|op| {
        op.result.as_ref() == Some(produced)
            && matches!(
                &op.kind,
                OpKind::Call { target, .. }
                    if !matches!(target, CallTarget::SyntheticTransparentCtor { .. })
            )
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "one diamond arm's produced value, its threaded inputs, and the saved continuation"
)]
fn close_disc_arm(
    graph: &mut FunctionGraph,
    site: &DiscCombinatorSite,
    call_bb: BlockId,
    produced: &Variable,
    sources: &[Variable],
    inputs: &[Variable],
    saved_exit: &Link,
    flow_result: &Variable,
    cont: BlockId,
    is_then: bool,
    name: &str,
) -> Result<(), String> {
    use crate::front::option_variant::{close_goto_mixed, reproduce_exit_args};

    if stores_scoped_call(site, is_then) {
        if !produced_by_scoped_call(graph, call_bb, produced) {
            return Err(format!("{name}: stored scoped result is not the arm call"));
        }
        return anchor_stored_scoped_result(
            graph,
            site,
            call_bb,
            produced,
            sources,
            inputs,
            saved_exit,
            flow_result,
            cont,
            name,
        );
    }
    let args = reproduce_exit_args(saved_exit, flow_result, produced, sources, inputs, name)?;
    stamp_scalar_overlay_dest(graph, site, cont, produced, &args);
    close_goto_mixed(graph, call_bb, cont, args);
    // Function-item `and_then(f)`: `f` is a `FunctionDesc` call
    // (`description.py`). After `exceptiontransform.py`
    // `create_exception_handling` the callee returns `T` and raises
    // (`flowspace/model.py` `Link.last_exception`). Carrier disc
    // combinators run before `rewire_result_exc_call_sites`, so this
    // synthesized FunctionPath is not in the ResultExcCall list.
    // `catch_and_rewrap` installs LastException with N=`Ok(raw)` and
    // E=`Err(last_exc_value)` (`except OperationError as e`).
    if is_then
        && site.kind == DiscCombinator::ResultAndThen
        && site.carrier_recv
        && site.fn_item_segments.is_some()
        && site.fn_item_ctor.is_none()
    {
        let suffix = result_shell_suffix(&site.result_owner);
        crate::front::result_exc::catch_and_rewrap(
            graph,
            call_bb.0,
            produced,
            suffix,
            &site.result_payload0_ty,
            site.result_tag0_vsid,
            site.result_tag1_vsid,
            None,
            &mut [],
        )?;
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "the stored Result is rebuilt on a join between the call block and the continuation"
)]
fn anchor_stored_scoped_result(
    graph: &mut FunctionGraph,
    site: &DiscCombinatorSite,
    call_bb: BlockId,
    raw: &Variable,
    sources: &[Variable],
    inputs: &[Variable],
    saved_exit: &Link,
    flow_result: &Variable,
    cont: BlockId,
    name: &str,
) -> Result<(), String> {
    use crate::front::option_variant::{
        close_goto_mixed, emit_narrow, emit_sum_variant, map_source, reproduce_exit_args,
    };

    let info = site
        .stored_scoped_result
        .as_ref()
        .ok_or_else(|| format!("{name}: stored scoped result missing"))?;
    let (variant, disc, variant_owner, payload_ty, vsid) = match site.kind {
        DiscCombinator::OptionMap => (
            "Some",
            1_i64,
            site.result_tag1_owner.as_str(),
            &site.result_payload1_ty,
            site.result_tag1_vsid,
        ),
        DiscCombinator::ResultMap => (
            "Ok",
            0,
            site.result_tag0_owner.as_str(),
            &site.result_payload0_ty,
            site.result_tag0_vsid,
        ),
        DiscCombinator::OptionOkOrElse => (
            "Err",
            1,
            site.result_tag1_owner.as_str(),
            &site.result_payload1_ty,
            site.result_tag1_vsid,
        ),
        _ => {
            return Err(format!("{name}: stored scoped result has no outer shell"));
        }
    };
    for arg in &saved_exit.args {
        if let LinkArg::Value(v) = arg
            && v != flow_result
            && map_source(sources, inputs, v).is_none()
        {
            return Err(format!("{name}: exit arg not threaded into diamond arm"));
        }
    }
    // The call block exits to a join that wraps the rebuilt Result in
    // the outer shell. `catch_and_rewrap` then splits the call exit into
    // normal `Ok(T)` and `except OperationError as e` →
    // `Err(last_exc_value)` (`flowcontext.py` `guessexception`).
    let mut exit_args: Vec<LinkArg> = inputs.iter().cloned().map(LinkArg::Value).collect();
    exit_args.push(LinkArg::Value(raw.clone()));
    let (join_bb, join_inputs) = graph.create_block_with_arg_vars(exit_args.len());
    let shell_in = join_inputs
        .last()
        .cloned()
        .ok_or_else(|| format!("{name}: stored scoped result join has no shell input"))?;
    let shell = emit_narrow(graph, join_bb, shell_in, &site.call_result_class);
    let stored = emit_sum_variant(
        graph,
        join_bb,
        &site.result_owner,
        variant,
        disc,
        Some((variant_owner, shell, payload_ty.clone())),
        vsid,
    );
    let args = reproduce_exit_args(
        saved_exit,
        flow_result,
        &stored,
        sources,
        &join_inputs,
        name,
    )?;
    stamp_scalar_overlay_dest(graph, site, cont, &stored, &args);
    close_goto_mixed(graph, join_bb, cont, args);
    close_goto_mixed(graph, call_bb, join_bb, exit_args);
    crate::front::result_exc::catch_and_rewrap(
        graph,
        call_bb.0,
        raw,
        &info.suffix,
        &info.payload_ty,
        info.ok_vsid,
        info.err_vsid,
        None,
        &mut [],
    )?;
    Ok(())
}

/// Instantiation suffix `catch_and_rewrap` keys the rebuilt `Ok`/`Err`
/// ClassDef with, taken from the combinator dest owner the diamond Err
/// arm already uses (`emit_sum_variant`).
fn result_shell_suffix(result_owner: &str) -> &str {
    let owner = result_owner
        .strip_suffix("::Ok")
        .or_else(|| result_owner.strip_suffix("::Err"))
        .unwrap_or(result_owner);
    let base = majit_ir::descr::strip_instantiation_suffix(owner);
    owner.strip_prefix(base).unwrap_or("")
}

/// Run `site`'s callable on `arg` in `block`: `call_once(env, (arg,))` for a
/// closure, a direct call for a function item, and the constructed aggregate
/// for a constructor function item.
pub(in crate::front::mir) fn emit_disc_callable(
    graph: &mut FunctionGraph,
    block: BlockId,
    site: &DiscCombinatorSite,
    env: Option<Variable>,
    arg: (Variable, ValueType, Option<String>),
) -> Result<Variable, String> {
    let result_ty = if site.kind == DiscCombinator::OptionFilter {
        ValueType::Bool
    } else {
        site.call_result_ty.clone()
    };
    crate::front::result_exc::emit_callable(
        graph,
        block,
        env,
        &site.call_once_owner,
        site.fn_item_segments.as_deref(),
        site.fn_item_resolved_path.as_ref(),
        site.fn_item_ctor.as_ref(),
        Some(crate::front::result_exc::ClosureArgsItem {
            value: arg.0,
            value_ty: site
                .gc_mut_ref_root
                .as_ref()
                .map(|root| ValueType::Ref(Some(root.clone())))
                .unwrap_or(arg.1),
            class_root: arg.2,
            gc_mut_ref_root: site.gc_mut_ref_root.clone(),
        }),
        result_ty,
        &site.args_tuple_suffix,
    )
}

pub(in crate::front::mir) fn build_disc_arm(
    graph: &mut FunctionGraph,
    site: &DiscCombinatorSite,
    block: BlockId,
    recv: &Variable,
    sources: &[Variable],
    inputs: &[Variable],
    extra: Option<&Variable>,
    is_then: bool,
    name: &str,
) -> Result<Variable, String> {
    use crate::front::option_variant::emit_narrow;
    use crate::front::option_variant::{emit_option_variant, emit_sum_variant, map_source};

    match (site.kind, is_then) {
        (DiscCombinator::OptionFilter, _) => unreachable!("filter has its own diamond"),
        (DiscCombinator::OptionOkOr, true) | (DiscCombinator::OptionOkOrElse, true) => {
            let recv = map_source(sources, inputs, recv)
                .ok_or_else(|| format!("{name}: ok_or receiver not threaded"))?;
            let payload = option_recv_payload(graph, block, recv, site);
            let payload = emit_narrow(graph, block, payload, &site.payload1_class);
            Ok(emit_sum_variant(
                graph,
                block,
                &site.result_owner,
                "Ok",
                0,
                Some((
                    &site.result_tag0_owner,
                    payload,
                    site.result_payload0_ty.clone(),
                )),
                site.result_tag0_vsid,
            ))
        }
        (DiscCombinator::OptionOkOr, false) => {
            let extra = extra.ok_or_else(|| format!("{name}: ok_or missing err value"))?;
            let err = map_source(sources, inputs, extra)
                .ok_or_else(|| format!("{name}: ok_or err not threaded"))?;
            let err = emit_narrow(graph, block, err, &site.result_payload1_class);
            Ok(emit_sum_variant(
                graph,
                block,
                &site.result_owner,
                "Err",
                1,
                Some((
                    &site.result_tag1_owner,
                    err,
                    site.result_payload1_ty.clone(),
                )),
                site.result_tag1_vsid,
            ))
        }
        (DiscCombinator::OptionOkOrElse, false) => {
            let env = disc_callable_env(site, sources, inputs, extra, name)?;
            let err = crate::front::result_exc::emit_callable(
                graph,
                block,
                env,
                &site.call_once_owner,
                site.fn_item_segments.as_deref(),
                site.fn_item_resolved_path.as_ref(),
                site.fn_item_ctor.as_ref(),
                None,
                site.call_result_ty.clone(),
                &site.args_tuple_suffix,
            )?;
            if stores_scoped_call(site, false) {
                return Ok(err);
            }
            let err = emit_narrow(graph, block, err, &site.call_result_class);
            Ok(emit_sum_variant(
                graph,
                block,
                &site.result_owner,
                "Err",
                1,
                Some((
                    &site.result_tag1_owner,
                    err,
                    site.result_payload1_ty.clone(),
                )),
                site.result_tag1_vsid,
            ))
        }
        (DiscCombinator::OptionMap, true) | (DiscCombinator::OptionAndThen, true) => {
            let recv = map_source(sources, inputs, recv)
                .ok_or_else(|| format!("{name}: Option receiver not threaded into Some arm"))?;
            let env = disc_callable_env(site, sources, inputs, extra, name)?;
            let payload = option_recv_payload(graph, block, recv, site);
            let mapped = emit_disc_callable(
                graph,
                block,
                site,
                env,
                (
                    payload,
                    site.payload1_ty.clone(),
                    site.payload1_class.clone(),
                ),
            )?;
            // The outer `Some` is built on the join after the call, which
            // receives the rebuilt Result. Building it here would store
            // the call's `T` (`exceptiontransform.py` `transform_completely`).
            if stores_scoped_call(site, true) {
                return Ok(mapped);
            }
            let mapped = emit_narrow(graph, block, mapped, &site.call_result_class);
            if site.kind == DiscCombinator::OptionAndThen {
                Ok(mapped)
            } else if site.result_niche || site.result_scalar_niche {
                Ok(mapped)
            } else {
                Ok(emit_option_variant(
                    graph,
                    block,
                    &site.result_owner,
                    1,
                    Some((
                        &site.result_tag1_owner,
                        mapped,
                        site.result_payload1_ty.clone(),
                    )),
                    site.result_tag1_vsid,
                ))
            }
        }
        (DiscCombinator::OptionMap, false) | (DiscCombinator::OptionAndThen, false) => {
            Ok(emit_option_result_none(graph, block, site))
        }
        (DiscCombinator::ResultMap, true) | (DiscCombinator::ResultAndThen, true) => {
            let recv = map_source(sources, inputs, recv)
                .ok_or_else(|| format!("{name}: Result receiver not threaded into Ok arm"))?;
            let env = disc_callable_env(site, sources, inputs, extra, name)?;
            let payload = emit_payload_read(
                graph,
                block,
                recv,
                &site.recv_tag0_owner,
                site.recv_tag0_vsid,
                site.payload0_ty.clone(),
                site.payload0_is_raw_u8,
            );
            let mapped = emit_disc_callable(
                graph,
                block,
                site,
                env,
                (
                    payload,
                    site.payload0_ty.clone(),
                    site.payload0_class.clone(),
                ),
            )?;
            if stores_scoped_call(site, true) {
                return Ok(mapped);
            }
            let mapped = emit_narrow(graph, block, mapped, &site.call_result_class);
            // `and_then(f)` forwards `f(t)` as a Result. A closure
            // `call_once` keeps that spelling; a constructor item already
            // builds the variant. A function-item is `FunctionDesc`
            // (`description.py`) called directly; the diamond wraps that
            // call with `catch_and_rewrap`.
            if site.kind == DiscCombinator::ResultAndThen {
                Ok(mapped)
            } else {
                Ok(emit_sum_variant(
                    graph,
                    block,
                    &site.result_owner,
                    "Ok",
                    0,
                    Some((
                        &site.result_tag0_owner,
                        mapped,
                        site.result_payload0_ty.clone(),
                    )),
                    site.result_tag0_vsid,
                ))
            }
        }
        (DiscCombinator::ResultMap, false) | (DiscCombinator::ResultAndThen, false) => {
            let recv = map_source(sources, inputs, recv)
                .ok_or_else(|| format!("{name}: Result receiver not threaded into Err arm"))?;
            let payload = emit_payload_read(
                graph,
                block,
                recv,
                &site.recv_tag1_owner,
                site.recv_tag1_vsid,
                site.payload1_ty.clone(),
                site.payload1_is_raw_u8,
            );
            let payload = emit_narrow(graph, block, payload, &site.payload1_class);
            Ok(emit_sum_variant(
                graph,
                block,
                &site.result_owner,
                "Err",
                1,
                Some((
                    &site.result_tag1_owner,
                    payload,
                    site.result_payload1_ty.clone(),
                )),
                site.result_tag1_vsid,
            ))
        }
        (DiscCombinator::ResultUnwrapOrElse, true) | (DiscCombinator::ResultOrElse, true) => {
            let recv = map_source(sources, inputs, recv)
                .ok_or_else(|| format!("{name}: Result receiver not threaded into Ok arm"))?;
            if site.kind == DiscCombinator::ResultOrElse {
                Ok(recv)
            } else {
                Ok(emit_payload_read(
                    graph,
                    block,
                    recv,
                    &site.recv_tag0_owner,
                    site.recv_tag0_vsid,
                    site.payload0_ty.clone(),
                    site.payload0_is_raw_u8,
                ))
            }
        }
        (DiscCombinator::ResultUnwrapOrElse, false) | (DiscCombinator::ResultOrElse, false) => {
            let recv = map_source(sources, inputs, recv)
                .ok_or_else(|| format!("{name}: Result receiver not threaded into Err arm"))?;
            let env = disc_callable_env(site, sources, inputs, extra, name)?;
            let payload = emit_payload_read(
                graph,
                block,
                recv,
                &site.recv_tag1_owner,
                site.recv_tag1_vsid,
                site.payload1_ty.clone(),
                site.payload1_is_raw_u8,
            );
            emit_disc_callable(
                graph,
                block,
                site,
                env,
                (
                    payload,
                    site.payload1_ty.clone(),
                    site.payload1_class.clone(),
                ),
            )
        }
        (DiscCombinator::ResultOk, true) => {
            let recv = map_source(sources, inputs, recv)
                .ok_or_else(|| format!("{name}: Result::ok receiver not threaded"))?;
            let payload = emit_payload_read(
                graph,
                block,
                recv,
                &site.recv_tag0_owner,
                site.recv_tag0_vsid,
                site.payload0_ty.clone(),
                site.payload0_is_raw_u8,
            );
            let payload = emit_narrow(graph, block, payload, &site.payload0_class);
            Ok(emit_option_variant(
                graph,
                block,
                &site.result_owner,
                1,
                Some((
                    &site.result_tag1_owner,
                    payload,
                    site.result_payload1_ty.clone(),
                )),
                site.result_tag1_vsid,
            ))
        }
        (DiscCombinator::ResultOk, false) => Ok(emit_option_variant(
            graph,
            block,
            &site.result_owner,
            0,
            None,
            site.result_none_vsid,
        )),
        (DiscCombinator::ResultErr, true) => {
            let recv = map_source(sources, inputs, recv)
                .ok_or_else(|| format!("{name}: Result::err receiver not threaded"))?;
            let payload = emit_payload_read(
                graph,
                block,
                recv,
                &site.recv_tag1_owner,
                site.recv_tag1_vsid,
                site.payload1_ty.clone(),
                site.payload1_is_raw_u8,
            );
            let payload = emit_narrow(graph, block, payload, &site.payload1_class);
            Ok(emit_option_variant(
                graph,
                block,
                &site.result_owner,
                1,
                Some((
                    &site.result_tag1_owner,
                    payload,
                    site.result_payload1_ty.clone(),
                )),
                site.result_tag1_vsid,
            ))
        }
        (DiscCombinator::ResultErr, false) => Ok(emit_option_variant(
            graph,
            block,
            &site.result_owner,
            0,
            None,
            site.result_none_vsid,
        )),
        (DiscCombinator::ResultIsOk | DiscCombinator::ResultIsErr, _) => unreachable!(),
    }
}

/// Rewrite a Result combinator whose call `result_exc` already made can-raise.
#[allow(clippy::too_many_arguments)]
pub(in crate::front::mir) fn rewire_result_map_last_exception(
    graph: &mut FunctionGraph,
    site: &DiscCombinatorSite,
    spec: crate::ErrorCarrierSpec<'_>,
    (a, ci): (usize, usize),
    recv: Variable,
    extra: Option<Variable>,
    flow_result: Variable,
) -> Result<(), String> {
    use crate::front::option_variant::map_source;

    // `result_exc` already turned this Result-returning combinator into a
    // can-raise site: the normal exit carries the `Ok` payload and the
    // exception exit receives the `Err`.  `map`'s callable returns that
    // payload; `and_then`'s returns the carrier `Result`, so it is itself a
    // can-raise call.  A constructor `and_then` builds a `Result` value the
    // raising form has no slot for, so it keeps the residual.
    let name = graph.name.clone();
    let method = site.kind.method_name();
    let raising_callable = match site.kind {
        DiscCombinator::ResultMap => false,
        DiscCombinator::ResultAndThen if site.fn_item_ctor.is_none() => true,
        _ => {
            return Err(format!("{name}: {method} LastException form left residual"));
        }
    };
    if ci + 1 != graph.blocks[a].operations.len() {
        return Err(format!("{name}: {method} is not the raising operation"));
    }
    let normal = graph.blocks[a]
        .exits
        .iter()
        .find(|link| link.exitcase.is_none())
        .cloned()
        .ok_or_else(|| format!("{name}: {method} has no normal exit"))?;
    let raise = graph.blocks[a]
        .exits
        .iter()
        .find(|link| link.exitcase.is_some())
        .cloned()
        .ok_or_else(|| format!("{name}: {method} has no exception exit"))?;
    // `flowcontext.py` `BlockRecorder.guessexception`: `last_exception`
    // is `Constant(case)` for a specific class; `last_exc_value` is
    // always a Variable.
    if raise.last_exception.is_none()
        || raise
            .last_exc_value
            .as_ref()
            .and_then(LinkArg::as_variable)
            .is_none()
    {
        return Err(format!(
            "{name}: {method} exception exit lacks its exception pair"
        ));
    }
    let arm = CombinatorArmExits {
        normal: &normal,
        raise: &raise,
        flow_result: &flow_result,
        raising_callable,
    };
    if drop_rebuilt_receiver_shell(graph, site, (a, ci), &recv, extra.as_ref(), &arm).is_ok() {
        return Ok(());
    }
    // The receiver stays a value.  Its `Err` arm raises the carrier the way a
    // `?` on it would; a local handler expecting the rebuilt shell is not
    // proven here.
    if raise.target != graph.exceptblock {
        return Err(format!("{name}: {method} LastException form left residual"));
    }
    let exc_vars = [&raise.last_exception, &raise.last_exc_value];
    let mut ok_sources: Vec<Variable> = Vec::new();
    let mut err_sources: Vec<Variable> = Vec::new();
    // A raising callable leaves the `Ok` arm on both exits.
    let ok_links: &[&Link] = if raising_callable {
        &[&normal, &raise]
    } else {
        &[&normal]
    };
    for (links, sources) in [
        (ok_links, &mut ok_sources),
        (&[&raise][..], &mut err_sources),
    ] {
        for arg in links.iter().flat_map(|link| &link.args) {
            if let LinkArg::Value(v) = arg
                && *v != flow_result
                && !exc_vars.iter().any(|e| e.as_ref() == Some(arg))
                && !sources.contains(v)
            {
                sources.push(v.clone());
            }
        }
    }
    if !ok_sources.contains(&recv) {
        ok_sources.push(recv.clone());
    }
    if site.fn_item_segments.is_none()
        && let Some(env) = extra.as_ref()
        && !ok_sources.contains(env)
    {
        ok_sources.push(env.clone());
    }
    if !err_sources.contains(&recv) {
        err_sources.push(recv.clone());
    }
    let (ok_bb, ok_inputs) = graph.create_block_with_arg_vars(ok_sources.len());
    let (err_bb, err_inputs) = graph.create_block_with_arg_vars(err_sources.len());

    // `Ok(x)` → `f(x)` on the normal exit.
    let recv_ok = map_source(&ok_sources, &ok_inputs, &recv)
        .ok_or_else(|| format!("{name}: {method} receiver not threaded into Ok arm"))?;
    let payload = emit_payload_read(
        graph,
        ok_bb,
        recv_ok,
        &site.recv_tag0_owner,
        site.recv_tag0_vsid,
        site.payload0_ty.clone(),
        site.payload0_is_raw_u8,
    );
    let env = disc_callable_env(site, &ok_sources, &ok_inputs, extra.as_ref(), &name)?;
    arm.close_with_callable(graph, site, ok_bb, env, payload, &|v| {
        map_source(&ok_sources, &ok_inputs, v)
    })?;

    // `Err(e)` → raise `e` on the exception exit.
    let recv_err = map_source(&err_sources, &err_inputs, &recv)
        .ok_or_else(|| format!("{name}: {method} receiver not threaded into Err arm"))?;
    let error = emit_payload_read(
        graph,
        err_bb,
        recv_err,
        &site.recv_tag1_owner,
        site.recv_tag1_vsid,
        site.payload1_ty.clone(),
        site.payload1_is_raw_u8,
    );
    crate::front::result_map_err::raise_carrier_on_exception_edge(
        graph,
        err_bb,
        error,
        &raise,
        &err_sources,
        &err_inputs,
        spec,
        &name,
    )?;

    let a_id = graph.blocks[a].id;
    graph.blocks[a].operations.truncate(ci);
    let disc = emit_enum_disc_read(
        graph,
        a_id,
        recv,
        &site.recv_owner,
        site.recv_tag0_vsid.or(site.recv_tag1_vsid),
    );
    graph.set_branch(a_id, disc, err_bb, err_sources, ok_bb, ok_sources);
    Ok(())
}

/// The two exits of a combinator call `result_exc` made can-raise.
pub(in crate::front::mir) struct CombinatorArmExits<'l> {
    pub(in crate::front::mir) normal: &'l Link,
    pub(in crate::front::mir) raise: &'l Link,
    /// The call's result on `normal`: the `Ok` payload.
    pub(in crate::front::mir) flow_result: &'l Variable,
    /// The callable itself raises the carrier's `Err` (`and_then`).
    pub(in crate::front::mir) raising_callable: bool,
}

impl CombinatorArmExits<'_> {
    /// Run the site's callable on `payload` at the end of `block` and leave on
    /// the normal exit with its result, remapping every other value through
    /// `remap`.  A raising callable is the block's can-raise operation: its
    /// exception exit is a copy of the combinator's, with a fresh exception
    /// pair.
    pub(in crate::front::mir) fn close_with_callable(
        &self,
        graph: &mut FunctionGraph,
        site: &DiscCombinatorSite,
        block: BlockId,
        env: Option<Variable>,
        payload: Variable,
        remap: &dyn Fn(&Variable) -> Option<Variable>,
    ) -> Result<(), String> {
        let name = graph.name.clone();
        let result_ty = if self.raising_callable {
            site.result_payload0_ty.clone()
        } else {
            site.call_result_ty.clone()
        };
        let value = crate::front::result_exc::emit_callable(
            graph,
            block,
            env,
            &site.call_once_owner,
            site.fn_item_segments.as_deref(),
            site.fn_item_resolved_path.as_ref(),
            site.fn_item_ctor.as_ref(),
            Some(crate::front::result_exc::ClosureArgsItem {
                value: payload,
                value_ty: site
                    .gc_mut_ref_root
                    .as_ref()
                    .map(|root| ValueType::Ref(Some(root.clone())))
                    .unwrap_or_else(|| site.payload0_ty.clone()),
                class_root: site.payload0_class.clone(),
                gc_mut_ref_root: site.gc_mut_ref_root.clone(),
            }),
            result_ty,
            &site.args_tuple_suffix,
        )
        .map_err(|msg| format!("{name}: {msg}"))?;
        let value = if self.raising_callable {
            value
        } else {
            crate::front::option_variant::emit_narrow(graph, block, value, &site.call_result_class)
        };
        let remap_arg = |arg: &LinkArg, fresh: &[(&Option<LinkArg>, &Variable)]| match arg {
            LinkArg::Value(v) if v == self.flow_result => Some(LinkArg::Value(value.clone())),
            LinkArg::Value(_) => fresh
                .iter()
                .find(|(slot, _)| slot.as_ref() == Some(arg))
                .map(|(_, var)| LinkArg::Value((*var).clone()))
                .or_else(|| arg.as_variable().and_then(remap).map(LinkArg::Value)),
            LinkArg::Const(c) => Some(LinkArg::Const(c.clone())),
        };
        let normal_args = self
            .normal
            .args
            .iter()
            .map(|arg| remap_arg(arg, &[]))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| format!("{name}: combinator normal exit arg not threaded"))?;
        let normal = Link::new_mixed(normal_args, self.normal.target, None);
        if !self.raising_callable {
            graph.set_control_flow_metadata(block, None, vec![normal]);
            return Ok(());
        }
        // `flowcontext.py` `BlockRecorder.guessexception` mints a
        // Variable extra per link; a Constant is shared by value and
        // is copied as is. Remint only `LinkArg::Value` and substitute
        // that same extra in the copied args.
        let etype = match &self.raise.last_exception {
            Some(LinkArg::Value(_)) => Some(graph.alloc_value_var()),
            _ => None,
        };
        let evalue = match &self.raise.last_exc_value {
            Some(LinkArg::Value(_)) => Some(graph.alloc_value_var()),
            _ => None,
        };
        let raise_args = {
            let mut fresh: Vec<(&Option<LinkArg>, &Variable)> = Vec::new();
            if let Some(v) = etype.as_ref() {
                fresh.push((&self.raise.last_exception, v));
            }
            if let Some(v) = evalue.as_ref() {
                fresh.push((&self.raise.last_exc_value, v));
            }
            self.raise
                .args
                .iter()
                .map(|arg| remap_arg(arg, &fresh))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| format!("{name}: combinator exception exit arg not threaded"))?
        };
        let mut raise = Link::new_mixed(raise_args, self.raise.target, self.raise.exitcase.clone());
        raise.llexitcase = self.raise.llexitcase.clone();
        raise.last_exception = match (&self.raise.last_exception, etype) {
            (Some(LinkArg::Value(_)), Some(v)) => Some(LinkArg::Value(v)),
            (other, _) => other.clone(),
        };
        raise.last_exc_value = match (&self.raise.last_exc_value, evalue) {
            (Some(LinkArg::Value(_)), Some(v)) => Some(LinkArg::Value(v)),
            (other, _) => other.clone(),
        };
        graph.set_control_flow_metadata(
            block,
            Some(ExitSwitch::LastException),
            vec![normal, raise],
        );
        Ok(())
    }
}

/// Drop the `Ok`/`Err` shells `result_exc::catch_and_rewrap` rebuilt for
/// the combinator's receiver alone.  The normal arm of the producing call
/// applies the callable to its payload; its exception arm forwards the caught
/// exception pair straight to the combinator's exception exit, so no carrier
/// round trip happens.  Every check runs before the first edit; `Err` leaves
/// the graph unchanged.
pub(in crate::front::mir) fn drop_rebuilt_receiver_shell(
    graph: &mut FunctionGraph,
    site: &DiscCombinatorSite,
    (a, ci): (usize, usize),
    recv: &Variable,
    env: Option<&Variable>,
    arm: &CombinatorArmExits<'_>,
) -> Result<(), String> {
    use crate::front::result_exc::{count_var_uses, delete_ops, result_ctor_kind, shell_build_ops};

    let block_a = &graph.blocks[a];
    let a_id = block_a.id;
    let only_use = |graph: &FunctionGraph, var: &Variable, ops: usize, links: usize| {
        let uses = count_var_uses(graph, var);
        uses.op_uses == ops && uses.link_uses == links
    };
    let Some(recv_pos) = block_a.inputargs.iter().position(|v| v == recv) else {
        return Err("receiver is not an inputarg of the combinator block".to_string());
    };
    if block_a.inputargs.iter().filter(|v| *v == recv).count() != 1 || !only_use(graph, recv, 1, 0)
    {
        return Err("receiver shell has another consumer".to_string());
    }
    // Only function-item defines the call alone reads may precede the call.
    let OpKind::Call {
        args: call_args, ..
    } = &block_a.operations[ci].kind
    else {
        return Err("combinator is not a call".to_string());
    };
    for op in &block_a.operations[..ci] {
        let OpKind::Call { target, args, .. } = &op.kind else {
            return Err("combinator block computes more than the call".to_string());
        };
        let define = args.is_empty() && crate::model::fn_const_segments(target).is_some();
        if !define
            || !op.result.as_ref().is_some_and(|r| {
                call_args.contains(&LinkArg::Value(r.clone())) && only_use(graph, r, 1, 0)
            })
        {
            return Err("combinator block computes more than the call".to_string());
        }
    }
    let env_pos = match (&site.fn_item_segments, env) {
        (None, Some(env)) => Some(
            block_a
                .inputargs
                .iter()
                .position(|v| v == env)
                .ok_or("closure env is not an inputarg of the combinator block")?,
        ),
        _ => None,
    };
    // Every value leaving the block is one of its inputargs (not the shell),
    // the call result, or the exception pair.
    for link in [arm.normal, arm.raise] {
        for arg in &link.args {
            if let LinkArg::Value(v) = arg
                && v != arm.flow_result
                && Some(arg) != link.last_exception.as_ref()
                && Some(arg) != link.last_exc_value.as_ref()
                && (v == recv || !block_a.inputargs.contains(v))
            {
                return Err("combinator exit carries a value the block computes".to_string());
            }
        }
    }
    let preds: Vec<usize> = graph
        .blocks
        .iter()
        .enumerate()
        .filter(|(_, block)| block.exits.iter().any(|link| link.target == a_id))
        .map(|(i, _)| i)
        .collect();
    let [p0, p1] = preds.as_slice() else {
        return Err("combinator block is not private to two rebuilt shells".to_string());
    };
    let shell_of = |block: usize| -> Result<(Variable, bool, Vec<LinkArg>), String> {
        let b = &graph.blocks[block];
        let [exit] = b.exits.as_slice() else {
            return Err(format!("shell block {block} has more than one exit"));
        };
        if b.exitswitch.is_some() || exit.exitcase.is_some() {
            return Err(format!("shell block {block} exit is not a plain goto"));
        }
        let Some(LinkArg::Value(shell)) = exit.args.get(recv_pos) else {
            return Err(format!("shell block {block} does not pass a shell"));
        };
        let is_err = b
            .operations
            .iter()
            .find(|op| op.result.as_ref() == Some(shell))
            .and_then(|op| match &op.kind {
                OpKind::Call { target, .. } => result_ctor_kind(target),
                _ => None,
            })
            .ok_or_else(|| format!("shell block {block} does not build a Result shell"))?;
        if !only_use(graph, shell, 1, 1) {
            return Err(format!("shell of block {block} has another consumer"));
        }
        Ok((shell.clone(), is_err, exit.args.clone()))
    };
    let (s0, err0, args0) = shell_of(*p0)?;
    let (s1, err1, args1) = shell_of(*p1)?;
    let ((n, ok_shell, n_args), (e, err_shell, e_args)) = match (err0, err1) {
        (false, true) => ((*p0, s0, args0), (*p1, s1, args1)),
        (true, false) => ((*p1, s1, args1), (*p0, s0, args0)),
        _ => return Err("predecessors are not one Ok and one Err shell".to_string()),
    };
    let payload_of = |block: usize, shell: &Variable| {
        graph.blocks[block]
            .operations
            .iter()
            .find_map(|op| match &op.kind {
                OpKind::FieldWrite {
                    base,
                    field,
                    value: LinkArg::Value(value),
                    ..
                } if base == shell && field.name == "__pos_0" => Some(value.clone()),
                _ => None,
            })
    };
    let ok_payload = payload_of(n, &ok_shell).ok_or("Ok shell has no payload")?;
    let err_payload = payload_of(e, &err_shell).ok_or("Err shell has no payload")?;
    // The Err arm is `catch_and_rewrap`'s handler: its last two inputargs are
    // the caught exception pair, and its carrier is that value or its
    // `from_exc_object` rebuild, read by nothing but the shell.
    let e_inputs = &graph.blocks[e].inputargs;
    let [.., caught_type, caught_value] = e_inputs.as_slice() else {
        return Err("Err shell block does not receive an exception pair".to_string());
    };
    let e_id = graph.blocks[e].id;
    let caught_by_producer = graph.blocks.iter().any(|block| {
        block.exits.iter().any(|link| {
            link.target == e_id
                && link.exitcase.is_some()
                && link.args.len() == e_inputs.len()
                && link.last_exception.as_ref() == link.args.get(e_inputs.len() - 2)
                && link.last_exc_value.as_ref() == link.args.last()
        })
    });
    if !caught_by_producer {
        return Err("Err shell block is not the producer's exception handler".to_string());
    }
    let mut err_build = shell_build_ops(graph, e, &err_shell, false)?;
    if err_payload != *caught_value {
        let rebuild = graph.blocks[e]
            .operations
            .iter()
            .position(|op| {
                op.result.as_ref() == Some(&err_payload)
                    && matches!(&op.kind, OpKind::Call { args, .. }
                        if args.len() == 1 && args[0] == LinkArg::Value(caught_value.clone()))
            })
            .ok_or("Err shell payload is not the caught exception")?;
        if !only_use(graph, &err_payload, 1, 0) {
            return Err("Err shell payload has another consumer".to_string());
        }
        err_build.push(rebuild);
        err_build.sort_unstable();
    }
    let ok_build = shell_build_ops(graph, n, &ok_shell, false)?;
    let a_inputs = graph.blocks[a].inputargs.clone();
    let via = |args: &[LinkArg], v: &Variable| {
        a_inputs
            .iter()
            .position(|input| input == v)
            .and_then(|i| args.get(i))
            .and_then(LinkArg::as_variable)
            .cloned()
    };
    let n_env = match env_pos {
        Some(pos) => Some(
            n_args
                .get(pos)
                .and_then(LinkArg::as_variable)
                .cloned()
                .ok_or("closure env reaches the Ok shell block as a constant")?,
        ),
        None => None,
    };
    let e_exit_args = arm
        .raise
        .args
        .iter()
        .map(|arg| match arg {
            _ if Some(arg) == arm.raise.last_exception.as_ref() => {
                Some(LinkArg::Value(caught_type.clone()))
            }
            _ if Some(arg) == arm.raise.last_exc_value.as_ref() => {
                Some(LinkArg::Value(caught_value.clone()))
            }
            LinkArg::Value(v) => via(&e_args, v).map(LinkArg::Value),
            LinkArg::Const(c) => Some(LinkArg::Const(c.clone())),
        })
        .collect::<Option<Vec<_>>>()
        .ok_or("combinator exception exit arg does not reach the Err shell block")?;
    let n_remap = |v: &Variable| via(&n_args, v);
    if arm
        .normal
        .args
        .iter()
        .chain(arm.raise.args.iter().filter(|_| arm.raising_callable))
        .filter_map(LinkArg::as_variable)
        .any(|v| {
            v != arm.flow_result
                && Some(&LinkArg::Value(v.clone())) != arm.raise.last_exception.as_ref()
                && Some(&LinkArg::Value(v.clone())) != arm.raise.last_exc_value.as_ref()
                && n_remap(v).is_none()
        })
    {
        return Err("combinator exit arg does not reach the Ok shell block".to_string());
    }

    // Every check has run.
    delete_ops(graph, n, ok_build);
    delete_ops(graph, e, err_build);
    let n_id = graph.blocks[n].id;
    arm.close_with_callable(graph, site, n_id, n_env, ok_payload, &n_remap)?;
    graph.set_control_flow_metadata(
        e_id,
        None,
        vec![Link::new_mixed(e_exit_args, arm.raise.target, None)],
    );
    Ok(())
}

/// Option receiver tag by the Option's own representation, shared by
/// `ok_or`, `ok_or_else`, and `filter`.
///
/// Pointer niche: `rnone.py` `rtype_is_None` via
/// [`FunctionGraph::push_niche_is_some`]. A switch-only use peels
/// `eq(is_none, false)` (`flowcontext.py FlowContext.not_` / `guessbool`)
/// so the closed block is `is_none` (`ptr_iszero`). Scalar
/// niche: `rint.py` `IntegerRepr.rtype_bool` (`int_is_true`) as `ne`
/// against 0. Aggregate: `__discriminant`.
pub(in crate::front::mir) fn emit_option_recv_tag(
    graph: &mut FunctionGraph,
    block: BlockId,
    recv: Variable,
    site: &DiscCombinatorSite,
) -> Variable {
    if site.recv_niche {
        emit_niche_some_tag(
            graph,
            block,
            recv,
            site.int_null.as_ref(),
            &site.niche_null_cast,
        )
    } else if site.scalar_niche {
        let disc = graph.alloc_value_var();
        let zero = graph.alloc_value_var();
        graph.block_mut(block).operations.push(SpaceOperation {
            result: Some(zero.clone()),
            kind: nonzero_option_zero(&site.recv_owner),
        });
        graph.block_mut(block).operations.push(SpaceOperation {
            result: Some(disc.clone()),
            kind: OpKind::BinOp {
                op: "ne".to_string(),
                lhs: recv,
                rhs: zero,
                result_ty: ValueType::Int,
            },
        });
        disc
    } else {
        emit_enum_disc_read(
            graph,
            block,
            recv,
            &site.recv_owner,
            site.recv_tag0_vsid.or(site.recv_tag1_vsid),
        )
    }
}

/// Niche payload is the option word. Aggregate `Some` is `__pos_0`.
pub(in crate::front::mir) fn option_recv_payload(
    graph: &mut FunctionGraph,
    block: BlockId,
    recv: Variable,
    site: &DiscCombinatorSite,
) -> Variable {
    if site.recv_niche || site.scalar_niche {
        recv
    } else {
        emit_payload_read(
            graph,
            block,
            recv,
            &site.recv_tag1_owner,
            site.recv_tag1_vsid,
            site.payload1_ty.clone(),
            site.payload1_is_raw_u8,
        )
    }
}

/// `Option<NonZero*>` dest is one Signed word; `Option<Vec<T>>` dest is one
/// `RustVec` header pointer. Stamp the arm value and the continuation phi
/// so flatten copies `int`, not an unwritten ref (`flatten.py`
/// `insert_renamings` is same-kind).
fn stamp_scalar_overlay_dest(
    graph: &FunctionGraph,
    site: &DiscCombinatorSite,
    target: crate::model::BlockId,
    overlay: &Variable,
    args: &[LinkArg],
) {
    if let Some(crate::model::NicheIntNull::FnPtr(Some(spelling))) = &site.result_int_null {
        // `llannotation.py` `lltype_to_annotation`: both arms and their
        // continuation carry the one selected Ptr(FuncType), not Integer.
        let apply = |var: &Variable| {
            FunctionGraph::copy_fn_ptr_concretetype(&site.result_var, var);
            if !var
                .concretetype()
                .as_ref()
                .is_some_and(FunctionGraph::lltype_is_fn_ptr)
            {
                crate::front::mir::stamp_fn_ptr_spelling(
                    var,
                    spelling,
                    crate::ErrorCarrierSpec::default(),
                );
            }
            let is_null = graph.blocks.iter().flat_map(|b| &b.operations).any(|op| {
                op.result.as_ref() == Some(var)
                    && matches!(&op.kind, OpKind::Call { target, .. }
                    if target.path_segments().as_deref() == Some(&["core", "ptr", "null_fn"][..]))
            });
            if !is_null
                && var.annotation.borrow().is_none()
                && let Some(ty) = var.concretetype()
            {
                *var.annotation.borrow_mut() = Some(std::rc::Rc::new(
                    crate::translator::rtyper::llannotation::lltype_to_annotation(ty),
                ));
            }
        };
        apply(overlay);
        for (arg, input) in args.iter().zip(&graph.block(target).inputargs) {
            if arg.as_variable() == Some(overlay) {
                apply(input);
            }
        }
        return;
    }
    let stamp = |var: &Variable| {
        if let Some(header) = &site.result_rust_vec_lltype {
            var.set_concretetype(Some(header.clone()));
        } else {
            FunctionGraph::set_concretetype_of_inline(var, crate::model::ConcreteType::Signed);
        }
    };
    if !site.result_scalar_niche && site.result_rust_vec_lltype.is_none() {
        return;
    }
    stamp(overlay);
    let block = graph.block(target);
    for (arg, input) in args.iter().zip(block.inputargs.iter()) {
        if arg
            .as_variable()
            .is_some_and(|var| var.id() == overlay.id())
        {
            stamp(input);
        }
    }
}

/// `None` of the combinator's result Option, by that Option's representation.
pub(in crate::front::mir) fn emit_option_result_none(
    graph: &mut FunctionGraph,
    block: BlockId,
    site: &DiscCombinatorSite,
) -> Variable {
    use crate::front::option_variant::emit_option_variant;
    if site.result_niche {
        emit_niche_null(
            graph,
            block,
            site.result_int_null.as_ref(),
            &site.result_niche_null_cast,
        )
    } else if site.result_scalar_niche {
        let zero = graph.alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        graph.block_mut(block).operations.push(SpaceOperation {
            result: Some(zero.clone()),
            kind: nonzero_option_zero(&site.result_owner),
        });
        zero
    } else {
        emit_option_variant(
            graph,
            block,
            &site.result_owner,
            0,
            None,
            site.result_none_vsid,
        )
    }
}

/// `Some` tag of a niche `Option`: `eq(is_(ptr, null), false)`.
///
/// `is_` is the null test. `ne` compares string and list values, so it is
/// not a discriminant. The `None` null shares the payload class when
/// `null_cast` is set (`push_niche_null_ptr`). `int_null` is the int-bank
/// null (`rnone.py` `rtype_is_None`); every other niche uses
/// [`FunctionGraph::push_niche_null`].
pub(in crate::front::mir) fn emit_niche_some_tag(
    graph: &mut FunctionGraph,
    block: BlockId,
    recv: Variable,
    int_null: Option<&crate::model::NicheIntNull>,
    null_cast: &Option<(String, ValueType)>,
) -> Variable {
    let disc = graph.alloc_value_var();
    graph.push_niche_is_some(block, recv, int_null, null_cast.as_ref(), disc.clone());
    disc
}

pub(in crate::front::mir) fn emit_niche_null(
    graph: &mut FunctionGraph,
    block: BlockId,
    int_null: Option<&crate::model::NicheIntNull>,
    null_cast: &Option<(String, ValueType)>,
) -> Variable {
    match int_null {
        Some(int_null) => int_null.push(graph, block),
        None => graph.push_niche_null(block, null_cast.as_ref()),
    }
}

/// Reproduce a diamond arm's goto args: the placeholder dest slot is
/// the arm's produced value, every other live Variable is re-sourced
/// from the arm's threaded inputarg (`option_variant::map_source`).
pub(in crate::front::mir) fn remap_diamond_goto_args(
    link_args: &[Variable],
    placeholder: &Variable,
    produced: &Variable,
    sources: &[Variable],
    inputs: &[Variable],
) -> Vec<Variable> {
    link_args
        .iter()
        .map(|v| {
            if v == placeholder {
                produced.clone()
            } else {
                crate::front::option_variant::map_source(sources, inputs, v)
                    .expect("diamond edge arg carried")
            }
        })
        .collect()
}

pub(crate) fn emit_enum_disc_read(
    graph: &mut FunctionGraph,
    block: BlockId,
    recv: Variable,
    owner: &str,
    owner_id: Option<majit_ir::descr::StructId>,
) -> Variable {
    let disc = graph.alloc_value_var();
    graph.block_mut(block).operations.push(SpaceOperation {
        result: Some(disc.clone()),
        kind: OpKind::FieldRead {
            base: recv,
            field: FieldDescriptor {
                name: "__discriminant".to_string(),
                owner_root: Some(owner.to_string()),
                owner_id,
                base_is_deref: None,
                taken_by_address: false,
                inline_vec: false,
                vec_part: None,
                owner_declared_gc: None,
                owner_typeptr_hint: false,
                host_index: None,
                scalar_word: None,
                declared_fn_ptr: false,
            },
            ty: ValueType::Int,
            pure: true,
        },
    });
    disc
}

pub(in crate::front::mir) fn emit_payload_read(
    graph: &mut FunctionGraph,
    block: BlockId,
    recv: Variable,
    owner: &str,
    owner_id: Option<majit_ir::descr::StructId>,
    ty: ValueType,
    field_is_raw_u8: bool,
) -> Variable {
    let payload = graph.alloc_value_var();
    graph.block_mut(block).operations.push(SpaceOperation {
        result: Some(payload.clone()),
        kind: OpKind::FieldRead {
            base: recv,
            field: FieldDescriptor {
                name: "__pos_0".to_string(),
                owner_root: Some(owner.to_string()),
                owner_id,
                base_is_deref: None,
                taken_by_address: false,
                inline_vec: false,
                vec_part: None,
                owner_declared_gc: None,
                owner_typeptr_hint: false,
                host_index: None,
                scalar_word: None,
                declared_fn_ptr: false,
            },
            ty: ty.clone(),
            pure: true,
        },
    });
    if field_is_raw_u8 {
        stamp_as_ccharp(&payload);
    }
    payload
}

/// Address of a tagged Option `Some` payload (`Option::as_ref` /
/// `as_mut` → `Option<&T>`). `rewrite_op_getsubstruct` is
/// `int_add(ptr, offsetof)` for `_gckind == raw`; `owner_declared_gc =
/// Some(false)` is the same raw owner `mark_place_address_of` records
/// for `BorrowAddress::RawEnumField`.
pub(in crate::front::mir) fn emit_payload_addr(
    graph: &mut FunctionGraph,
    block: BlockId,
    recv: Variable,
    owner: &str,
    owner_id: Option<majit_ir::descr::StructId>,
    ty: ValueType,
) -> Variable {
    let payload = graph.alloc_value_var();
    graph.block_mut(block).operations.push(SpaceOperation {
        result: Some(payload.clone()),
        kind: OpKind::FieldRead {
            base: recv,
            field: FieldDescriptor {
                name: "__pos_0".to_string(),
                owner_root: Some(owner.to_string()),
                owner_id,
                base_is_deref: None,
                taken_by_address: true,
                inline_vec: false,
                vec_part: None,
                owner_declared_gc: Some(false),
                owner_typeptr_hint: false,
                host_index: None,
                scalar_word: None,
                declared_fn_ptr: false,
            },
            ty,
            pure: true,
        },
    });
    payload
}

/// Two Charon type-decl layouts describe the same bits: size, alignment,
/// per-variant field offsets, and the discriminant encoding.
pub(in crate::front::mir) fn type_layouts_equal(
    a: &majit_charon_reader::ullbc::TypeLayout,
    b: &majit_charon_reader::ullbc::TypeLayout,
) -> bool {
    if a.size != b.size || a.align != b.align {
        return false;
    }
    if a.variant_layouts.len() != b.variant_layouts.len() {
        return false;
    }
    if a.variant_layouts
        .iter()
        .zip(&b.variant_layouts)
        .any(|(left, right)| left.field_offsets != right.field_offsets)
    {
        return false;
    }
    if a.discriminator != b.discriminator {
        return false;
    }
    let transparent = |layout: &majit_charon_reader::ullbc::TypeLayout| {
        layout.repr.as_ref().is_some_and(|repr| repr.transparent)
    };
    transparent(a) == transparent(b)
}

/// Replace a `Result::branch` call with `same_as` when the two type-decl
/// layouts are equal. A missing layout, or two layouts that differ, leaves
/// the call for [`lower_result_branch_to_control_flow`].
pub(in crate::front::mir) fn rewrite_result_branch_for_layouts(
    kind: OpKind,
    recv_layout: Option<&majit_charon_reader::ullbc::TypeLayout>,
    flow_layout: Option<&majit_charon_reader::ullbc::TypeLayout>,
) -> OpKind {
    let (Some(recv_layout), Some(flow_layout)) = (recv_layout, flow_layout) else {
        return kind;
    };
    if !type_layouts_equal(recv_layout, flow_layout) {
        return kind;
    }
    let OpKind::Call {
        target,
        args,
        result_ty,
    } = &kind
    else {
        return kind;
    };
    let CallTarget::Method {
        name,
        receiver_root,
        ..
    } = target
    else {
        return kind;
    };
    if crate::front::clause_spec::template_callable_leaf(name) != "branch"
        || !receiver_root.as_deref().is_some_and(|root| {
            majit_ir::descr::strip_instantiation_suffix(majit_ir::descr::class_root_leaf(root))
                == "Result"
        })
    {
        return kind;
    }
    let Some(operand) = args.first().and_then(LinkArg::as_variable).cloned() else {
        return kind;
    };
    OpKind::UnaryOp {
        op: "same_as".to_string(),
        operand,
        result_ty: result_ty.clone(),
    }
}

/// `Try::branch` on a `Result` that the diamond rewrites did not consume
/// and that was not already emitted as `same_as`.
///
/// Read the discriminant and build `Continue` or `Break`.
pub(in crate::front::mir) fn lower_result_branch_to_control_flow(graph: &mut FunctionGraph) {
    let mut sites = Vec::new();
    for (bi, block) in graph.blocks.iter().enumerate() {
        for (oi, op) in block.operations.iter().enumerate() {
            let OpKind::Call {
                target,
                args,
                result_ty,
            } = &op.kind
            else {
                continue;
            };
            let CallTarget::Method {
                name,
                receiver_root,
                branch_payloads,
                ..
            } = target
            else {
                continue;
            };
            if crate::front::clause_spec::template_callable_leaf(name) != "branch" {
                continue;
            }
            // The stamp comes from the receiver's type; `receiver_root` may be
            // the bare leaf `Result`.
            let Some(result_owner) = branch_payloads
                .as_ref()
                .and_then(|payloads| payloads.result_owner.clone())
                .or_else(|| receiver_root.clone())
                .filter(|owner| crate::front::result_exc::owner_is_core_result(owner))
            else {
                continue;
            };
            let Some(operand) = args.first().and_then(LinkArg::as_variable).cloned() else {
                continue;
            };
            let Some(result) = op.result.clone() else {
                continue;
            };
            sites.push((
                bi,
                oi,
                operand,
                result,
                result_ty.clone(),
                result_owner,
                branch_payloads.clone(),
            ));
        }
    }
    for (bi, oi, operand, result, result_ty, result_owner, payloads) in sites.into_iter().rev() {
        lower_result_branch_as_match(
            graph,
            BlockId(bi),
            oi,
            &operand,
            &result,
            &result_owner,
            &result_ty,
            payloads.as_ref(),
        );
    }
}

pub(in crate::front::mir) fn control_flow_owner(result_ty: &ValueType) -> String {
    match result_ty {
        ValueType::Ref(Some(owner)) if !owner.is_empty() => owner.clone(),
        _ => "core::ops::control_flow::ControlFlow".to_string(),
    }
}

/// STRUCT identity for a producer that already holds a module-qualified
/// owner spelling. A leaf (`ControlFlow::Continue`) hashes a different
/// template than `resolve_adt_field`; leave that to `owner_id: None`.
pub(in crate::front::mir) fn struct_id_from_enum_owner_spelling(
    owner: &str,
) -> Option<majit_ir::descr::StructId> {
    crate::front::option_variant::struct_id_from_enum_owner_spelling(owner)
}

pub(in crate::front::mir) fn push_enum_field_read(
    graph: &mut FunctionGraph,
    block: BlockId,
    base: Variable,
    owner: &str,
    owner_id: Option<majit_ir::descr::StructId>,
    field: &str,
    ty: ValueType,
    field_is_raw_u8: bool,
) -> Variable {
    let read = graph.alloc_value_var();
    graph.block_mut(block).operations.push(SpaceOperation {
        result: Some(read.clone()),
        kind: OpKind::FieldRead {
            base,
            field: FieldDescriptor {
                name: field.to_string(),
                owner_root: Some(owner.to_string()),
                owner_id,
                base_is_deref: None,
                taken_by_address: false,
                inline_vec: false,
                vec_part: None,
                owner_declared_gc: None,
                owner_typeptr_hint: false,
                host_index: None,
                scalar_word: None,
                declared_fn_ptr: false,
            },
            ty: ty.clone(),
            pure: true,
        },
    });
    if field_is_raw_u8 {
        stamp_as_ccharp(&read);
    }
    read
}

/// Replace one `Result::branch` call with a discriminant switch that builds
/// `ControlFlow::Continue` or `ControlFlow::Break`.
/// Register bank of one enum variant's payload, taken from that variant's
/// field on the type decl. A `TypeVar` field is the corresponding generic
/// argument of `ty`. Unit and other zero-sized payloads are `None`: the
/// match emits no read and no field for them.
pub(in crate::front::mir) fn adt_variant_payload_type(
    ty: &TyRef,
    variant: &str,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Option<ValueType> {
    let node = tyref_node(ty, llbc).and_then(|node| strip_ty_wrappers(node, llbc))?;
    let def_id = adt_node_def_id(node)?;
    let td = llbc.type_by_id(def_id)?;
    let TypeDeclKind::Enum(variants) = &td.kind else {
        return None;
    };
    let field = variants
        .iter()
        .find(|decl| decl.name == variant)?
        .fields
        .first()?;
    let concrete = substitute_typevar_field(&field.ty, node, llbc)?;
    if is_unit_type(&concrete, llbc)
        || (tyref_is_void_zst(&concrete, llbc)
            && !tyref_keeps_empty_class_instance(&concrete, llbc, tombstoned))
    {
        return None;
    }
    let value = tyref_enum_payload_value_type(
        &concrete,
        llbc,
        tombstoned,
        gc_struct_ids,
        raw_alloc_flavor_structs,
        struct_fields,
    );
    if value == ValueType::Void {
        None
    } else {
        Some(value)
    }
}

pub(in crate::front::mir) fn substitute_typevar_field(
    field_ty: &TyRef,
    owner_adt: &serde_json::Value,
    llbc: &Llbc,
) -> Option<TyRef> {
    let node = tyref_node(field_ty, llbc).and_then(|node| strip_ty_indirections(node, llbc))?;
    if let Some(index) = typevar_bound_index(node) {
        let arg = type_decl_ref_generics(owner_adt.get("Adt")?.as_object()?, llbc)?
            .get("types")?
            .as_array()?
            .get(index as usize)?;
        return serde_json::from_value(arg.clone()).ok();
    }
    Some(clone_tyref(field_ty))
}

/// Classed `Result` / `Result::Err` owner of a Break payload type, or
/// `None` when the type is not a Result intern. `Try::branch` on
/// `Result<T, E>` returns `ControlFlow<Result<Infallible, E>, T>`;
/// Break holds that Result, and the wrap must intern
/// `Result<Infallible, E>::Err` rather than the unsuffixed
/// `.branch()` receiver (`bookkeeper.py` `getuniqueclassdef`).
pub(super) fn classed_result_enum_owner(ty: &ValueType) -> Option<&str> {
    match ty {
        ValueType::Ref(Some(owner)) => {
            let enum_owner = owner.strip_suffix("::Err").unwrap_or(owner.as_str());
            crate::front::result_exc::owner_is_core_result(enum_owner).then_some(enum_owner)
        }
        _ => None,
    }
}

pub(in crate::front::mir) fn lower_result_branch_as_match(
    graph: &mut FunctionGraph,
    block: BlockId,
    op_idx: usize,
    operand: &Variable,
    result: &Variable,
    result_owner: &str,
    result_ty: &ValueType,
    payloads: Option<&crate::model::ResultBranchPayloads>,
) {
    use crate::front::option_variant::{emit_sum_variant, map_source};

    let cf_owner = control_flow_owner(result_ty);
    let mut prefix_defined = graph.block(block).inputargs.clone();
    for op in graph.block(block).operations.iter().take(op_idx) {
        if let Some(produced) = &op.result {
            prefix_defined.push(produced.clone());
        }
    }
    prefix_defined.retain(|var| var != result);
    if !prefix_defined.iter().any(|var| var == operand) {
        prefix_defined.push(operand.clone());
    }

    graph.block_mut(block).operations.remove(op_idx);
    let tail = graph.block_mut(block).operations.split_off(op_idx);
    let exitswitch = graph.block_mut(block).exitswitch.take();
    let exits = std::mem::take(&mut graph.block_mut(block).exits);

    let (cont, inputs) = graph.create_block_with_arg_vars(prefix_defined.len() + 1);
    let phi = inputs.last().expect("phi").clone();
    let mut remap_map: std::collections::HashMap<Variable, Variable> = prefix_defined
        .iter()
        .cloned()
        .zip(inputs.iter().cloned())
        .collect();
    remap_map.insert(result.clone(), phi);
    let remap = |var: &Variable| remap_map.get(var).cloned().unwrap_or_else(|| var.clone());
    graph.block_mut(cont).operations = tail
        .into_iter()
        .map(|op| SpaceOperation {
            result: op.result.clone(),
            kind: crate::inline::remap_op_kind(&op.kind, &remap),
        })
        .collect();
    graph.block_mut(cont).exitswitch = match exitswitch {
        Some(ExitSwitch::Value(var)) => Some(ExitSwitch::Value(remap(&var))),
        Some(ExitSwitch::Fused { opname, args }) => Some(ExitSwitch::Fused {
            opname,
            args: args.into_iter().map(|arg| remap(&arg)).collect(),
        }),
        other => other,
    };
    graph.block_mut(cont).exits = exits
        .into_iter()
        .map(|mut link| {
            for arg in &mut link.args {
                if let Some(var) = arg.as_variable()
                    && let Some(mapped) = remap_map.get(var)
                {
                    *arg = LinkArg::Value(mapped.clone());
                }
            }
            link
        })
        .collect();

    let disc = push_enum_field_read(
        graph,
        block,
        operand.clone(),
        result_owner,
        payloads
            .and_then(|p| p.ok_vsid)
            .or_else(|| struct_id_from_enum_owner_spelling(result_owner)),
        "__discriminant",
        ValueType::Int,
        false,
    );

    let mut arm_ids = Vec::new();
    let mut arm_sources = Vec::new();
    for (tag, flow_variant, result_variant) in [(0i64, "Continue", "Ok"), (1i64, "Break", "Err")] {
        let sources = prefix_defined.clone();
        let (arm, arm_inputs) = graph.create_block_with_arg_vars(sources.len());
        let operand_arm = map_source(&sources, &arm_inputs, operand).expect("operand threaded");
        let (read_ty, write_ty, result_vsid, flow_vsid) = match (tag, payloads) {
            (0, Some(payloads)) => (
                payloads.ok.clone(),
                payloads.continue_ty.clone(),
                payloads.ok_vsid,
                payloads.continue_vsid,
            ),
            (1, Some(payloads)) => (
                payloads.err.clone(),
                payloads.break_ty.clone(),
                payloads.err_vsid,
                payloads.break_vsid,
            ),
            // A call lowered without type decls keeps the reference bank the
            // match used before the decls were consulted.
            _ => (
                Some(ValueType::Ref(None)),
                Some(ValueType::Ref(None)),
                None,
                None,
            ),
        };
        let payload_owner = format!("{cf_owner}::{flow_variant}");
        let payload = match (read_ty, write_ty) {
            (Some(read_ty), Some(write_ty)) => {
                let read = push_enum_field_read(
                    graph,
                    arm,
                    operand_arm,
                    &format!("{result_owner}::{result_variant}"),
                    result_vsid.or_else(|| {
                        struct_id_from_enum_owner_spelling(&format!(
                            "{result_owner}::{result_variant}"
                        ))
                    }),
                    "__pos_0",
                    read_ty.clone(),
                    false,
                );
                // Kinds differ: `Break` holds `Result<Infallible, E>`, so
                // store `Err(e)` rather than the bare `E`. Intern the
                // wrap on the Break payload's classed Result, not the
                // unsuffixed `.branch()` receiver_root: rustc lays
                // `Result<Infallible, E>` out as `E`, and a residual
                // `Result::Err` then unions with `E` at
                // `ControlFlow::Break.__pos_0`.
                let (value, field_ty) = if tag == 1 && read_ty != write_ty {
                    let wrap_owner = classed_result_enum_owner(&write_ty).unwrap_or(result_owner);
                    let err_field = format!("{wrap_owner}::Err");
                    let wrapped = emit_sum_variant(
                        graph,
                        arm,
                        wrap_owner,
                        "Err",
                        1,
                        Some((err_field.as_str(), read, read_ty)),
                        payloads.and_then(|p| p.err_vsid),
                    );
                    (wrapped, write_ty)
                } else {
                    (read, write_ty)
                };
                Some((payload_owner, value, field_ty))
            }
            _ => None,
        };
        let built = emit_sum_variant(
            graph,
            arm,
            &cf_owner,
            flow_variant,
            tag,
            payload
                .as_ref()
                .map(|(owner, value, ty)| (owner.as_str(), value.clone(), ty.clone())),
            flow_vsid,
        );
        let mut args: Vec<Variable> = sources
            .iter()
            .map(|var| map_source(&sources, &arm_inputs, var).expect("prefix threaded"))
            .collect();
        args.push(built);
        graph.set_goto(arm, cont, args);
        arm_ids.push(arm);
        arm_sources.push(sources);
    }
    let break_sources = arm_sources.pop().expect("break");
    let continue_sources = arm_sources.pop().expect("continue");
    let break_arm = arm_ids.pop().expect("break");
    let continue_arm = arm_ids.pop().expect("continue");
    graph.set_branch(
        block,
        disc,
        break_arm,
        break_sources,
        continue_arm,
        continue_sources,
    );
}

pub(in crate::front::mir) fn rewire_result_try_call_sites(
    graph: &mut FunctionGraph,
    sites: &[ResultTrySite],
    return_owners: Option<ResultTryReturnOwners>,
) -> ResultTryStats {
    let mut stats = ResultTryStats::default();
    // `simplify.py` `all_passes` starts with `transform_dead_op_vars`, so a
    // link carries only what its target reads. The MIR front passes every live
    // local on every link: the `from_residual` block forwards the ControlFlow,
    // its tag and the residual payload to a successor that reads none of them.
    // Those have no counterpart at the Result producer, and one of them would
    // decline the site.
    crate::model::thread_undefined_op_operands(graph);
    crate::model::prune_dead_phis(graph);
    for site in sites {
        if rewire_one_result_try_site(graph, site, return_owners.as_ref()).is_ok() {
            stats.rewritten += 1;
        }
    }
    stats
}

pub(in crate::front::mir) fn rewire_one_result_try_site(
    graph: &mut FunctionGraph,
    site: &ResultTrySite,
    return_owners: Option<&ResultTryReturnOwners>,
) -> Result<(), String> {
    use crate::flowspace::model::Constant;
    use crate::front::option_variant::emit_narrow;
    use crate::front::option_variant::{emit_sum_variant, map_source};
    use crate::front::result_exc::{
        assert_block_pure_besides, assert_single_pred, back_substitute, collapse_pos0_read,
        diamond_forward_chain, locate_control_flow_question, unreachable_continue_target,
    };

    let name = graph.name.clone();
    let Some(return_owners) = return_owners else {
        return Err(format!("{name}: enclosing function does not return Result"));
    };
    if return_owners.err_ast != site.recv_err_ast {
        return Err(format!(
            "{name}: Result `?` FromResidual would convert {} into {}",
            site.recv_err_ast, return_owners.err_ast
        ));
    }
    if graph.blocks[graph.returnblock.0].inputargs.len() != 1 {
        return Err(format!(
            "{name}: Result-returning function returnblock is not unary"
        ));
    }

    let b = graph
        .blocks
        .iter()
        .position(|block| {
            block
                .operations
                .iter()
                .any(|op| op.result.as_ref() == Some(&site.branch_result_var))
        })
        .ok_or_else(|| format!("{name}: Result branch result var has no producer block"))?;
    let branch_idx = graph.blocks[b]
        .operations
        .iter()
        .position(|op| op.result.as_ref() == Some(&site.branch_result_var))
        .ok_or_else(|| format!("{name}: Result branch op not found in block {b}"))?;
    let res_b = match &graph.blocks[b].operations[branch_idx].kind {
        OpKind::Call {
            target: CallTarget::Method { name: m, .. },
            args,
            ..
        } if m == "branch" && args.len() == 1 => args[0].clone(),
        // Equal Result and ControlFlow layouts are emitted as `same_as`
        // of the Result operand. The diamond still reads that Result.
        OpKind::UnaryOp { op, operand, .. } if op == "same_as" => LinkArg::Value(operand.clone()),
        other => {
            return Err(format!(
                "{name}: Result branch producer is not a one-arg branch method call: {other:?}"
            ));
        }
    };
    assert_single_pred(graph, b, &name)?;
    // `tyref_to_value_type` paints split-eligible `ControlFlow<B, C>` as
    // `Ref(Some(root))`, so `lower_call` recasts the `branch` result to
    // that instantiation. Peel it so the diamond still matches.
    let (cf_forwarded, recast_b) =
        crate::front::result_exc::peel_recast_chain_from(graph, b, &site.branch_result_var);
    let mut recognized_b = vec![branch_idx];
    recognized_b.extend(&recast_b);
    assert_block_pure_besides(graph, b, &recognized_b, "branch", &name)?;

    let (a, res_a) = result_try_predecessor_carrying(graph, b, &res_b, &name)?;
    let question = locate_control_flow_question(graph, b, &cf_forwarded, &name)?;
    let c = question.disc_block;
    let cf_c = question.cf_at_disc.clone();
    if c != b {
        assert_single_pred(graph, c, &name)?;
        let recognized: Vec<usize> = question.disc_idx.into_iter().collect();
        assert_block_pure_besides(graph, c, &recognized, "discriminant", &name)?;
    }
    let continue_link = question.continue_link.clone();
    let break_link = question.break_link.clone();
    let cf_disc_var = question.disc_var.clone();
    let (e_block, residual_var) = result_try_verify_break_arm(graph, &break_link, &cf_c, &name)?;
    // The from_residual block still owns the original successor — the
    // RootScope close lives there, not in the residual call itself.
    // Jumping the rewritten Err arm at returnblock would skip that
    // chain.  Map the successor's args back to the Result producer; a
    // value that cannot be mapped declines the site.
    let (err_sources, err_specs, err_target) = result_try_err_successor(
        graph,
        a,
        &question.path,
        &break_link,
        e_block,
        &residual_var,
        &res_a,
        &name,
    )?;

    enum ContinueArg {
        Const(crate::flowspace::model::Constant),
        Payload,
        Mapped(Variable),
    }
    let mut continue_specs = Vec::new();
    let mut payload_positions = Vec::new();
    let mut ok_sources = Vec::new();
    if !ok_sources.contains(&res_a) {
        ok_sources.push(res_a.clone());
    }
    if let Some(continue_link) = &continue_link {
        continue_specs.reserve(continue_link.args.len());
        for (i, arg) in continue_link.args.iter().enumerate() {
            match arg {
                LinkArg::Const(cst) => continue_specs.push(ContinueArg::Const(cst.clone())),
                LinkArg::Value(v) if *v == cf_c => {
                    continue_specs.push(ContinueArg::Payload);
                    payload_positions.push(i);
                }
                LinkArg::Value(v) if cf_disc_var.as_ref() == Some(v) => {
                    continue_specs.push(ContinueArg::Const(Constant::new(ConstValue::Int(0))));
                }
                LinkArg::Value(v) => {
                    let v_a = back_substitute(
                        graph,
                        &diamond_forward_chain(a, &question.path),
                        v,
                        &name,
                    )?;
                    if !ok_sources.contains(&v_a) {
                        ok_sources.push(v_a.clone());
                    }
                    continue_specs.push(ContinueArg::Mapped(v_a));
                }
            }
        }
        if payload_positions.len() > 1 {
            return Err(format!(
                "{name}: ControlFlow value threaded into {} continue-arm slots",
                payload_positions.len()
            ));
        }
    }

    let (ok_bb, ok_inputs) = if continue_link.is_some() {
        graph.create_block_with_arg_vars(ok_sources.len())
    } else {
        (unreachable_continue_target(graph), Vec::new())
    };
    let (err_bb, err_inputs) = graph.create_block_with_arg_vars(err_sources.len());

    if let Some(continue_link) = &continue_link {
        let res_in_ok = map_source(&ok_sources, &ok_inputs, &res_a)
            .ok_or_else(|| format!("{name}: Result value not threaded into Ok arm"))?;
        let payload = emit_payload_read(
            graph,
            ok_bb,
            res_in_ok,
            &site.ok_owner,
            site.ok_vsid,
            site.ok_ty.clone(),
            site.ok_is_raw_u8,
        );
        let ok_link_args = continue_specs
            .iter()
            .map(|spec| match spec {
                ContinueArg::Const(cst) => Ok(LinkArg::Const(cst.clone())),
                ContinueArg::Payload => Ok(LinkArg::Value(payload.clone())),
                ContinueArg::Mapped(v_a) => map_source(&ok_sources, &ok_inputs, v_a)
                    .map(LinkArg::Value)
                    .ok_or_else(|| format!("{name}: continue arg not threaded into Ok arm")),
            })
            .collect::<Result<Vec<_>, _>>()?;
        graph.set_control_flow_metadata(
            ok_bb,
            None,
            vec![Link::new_mixed(ok_link_args, continue_link.target, None)],
        );
        for pos in payload_positions {
            collapse_pos0_read(graph, continue_link.target, pos, &name)?;
        }
    }

    let res_in_err = map_source(&err_sources, &err_inputs, &res_a)
        .ok_or_else(|| format!("{name}: Result value not threaded into Err arm"))?;
    // A unit error (`Result<T, ()>`) is a `lltype.Void` field:
    // `Struct._names_without_voids` gives it no slot, so the Err arm reads
    // nothing and the rebuilt `Err` stores nothing, as the source's own
    // `Err(())` constructor does (`adt_variant_payload_type`).
    let err_field = if site.err_ty == ValueType::Void {
        None
    } else {
        let err_payload = emit_payload_read(
            graph,
            err_bb,
            res_in_err,
            &site.err_owner,
            site.err_vsid,
            site.err_ty.clone(),
            site.err_is_raw_u8,
        );
        let err_payload = emit_narrow(graph, err_bb, err_payload, &site.err_class);
        Some((
            return_owners.err_owner.as_str(),
            err_payload,
            return_owners.err_ty.clone(),
        ))
    };
    let err_shell = emit_sum_variant(
        graph,
        err_bb,
        &return_owners.result_owner,
        "Err",
        1,
        err_field,
        return_owners.err_vsid,
    );
    let err_link_args = err_specs
        .iter()
        .map(|spec| match spec {
            ResultTryErrArg::Const(cst) => Ok(LinkArg::Const(cst.clone())),
            ResultTryErrArg::Shell => Ok(LinkArg::Value(err_shell.clone())),
            ResultTryErrArg::Mapped(v_a) => map_source(&err_sources, &err_inputs, v_a)
                .map(LinkArg::Value)
                .ok_or_else(|| format!("{name}: break-arm arg not threaded into Err arm")),
        })
        .collect::<Result<Vec<_>, _>>()?;
    graph.set_control_flow_metadata(
        err_bb,
        None,
        vec![Link::new_mixed(err_link_args, err_target, None)],
    );

    let a_id = graph.blocks[a].id;
    let disc = emit_enum_disc_read(
        graph,
        a_id,
        res_a,
        &site.result_owner,
        site.ok_vsid.or(site.err_vsid),
    );
    graph.set_control_flow_metadata(
        a_id,
        Some(ExitSwitch::Value(disc)),
        vec![
            Link::new_mixed(
                if continue_link.is_some() {
                    ok_sources.iter().cloned().map(LinkArg::Value).collect()
                } else {
                    Vec::new()
                },
                ok_bb,
                Some(ExitCase::Const(ConstValue::Int(0))),
            ),
            Link::new_mixed(
                err_sources.iter().cloned().map(LinkArg::Value).collect(),
                err_bb,
                Some(ExitCase::Const(ConstValue::Int(1))),
            ),
        ],
    );
    Ok(())
}

/// One arm of a literal-Result `?`: the block that builds the shell.
#[derive(Clone)]
struct LiteralResultArm {
    block: usize,
    shell: Variable,
    is_err: bool,
    /// Value written to `__pos_0`; `None` for `Ok(())`.
    payload: Option<LinkArg>,
    /// The ctor and its field writes.
    build_ops: Vec<usize>,
}

/// Ctor / field-write template of the first arm of one Result kind.
struct KindTemplate {
    build_ops: Vec<crate::model::SpaceOperation>,
    disc_const: Option<crate::model::SpaceOperation>,
    old_shell: Variable,
    old_payload: Option<LinkArg>,
}

fn remap_tracked_var(map: &[(Variable, Variable)], var: &Variable) -> Variable {
    map.iter()
        .rev()
        .find(|(from, _)| from == var)
        .map(|(_, to)| to.clone())
        .unwrap_or_else(|| var.clone())
}

fn hop_snap_without_slot(
    snap: &crate::front::result_exc::HopSnap,
) -> crate::front::result_exc::HopSnap {
    let mut inputargs = snap.inputargs.clone();
    inputargs.remove(snap.input_pos);
    let mut exit_args = snap.exit_args.clone();
    exit_args.remove(snap.exit_pos);
    crate::front::result_exc::HopSnap {
        input_pos: 0,
        exit_pos: 0,
        inputargs,
        ops: snap.ops.clone(),
        exit_args,
    }
}

fn block_head_forwards_result_unread(
    graph: &FunctionGraph,
    block: usize,
    branch_idx: usize,
    tracked: &Variable,
) -> bool {
    let body = &graph.blocks[block];
    if branch_idx > body.operations.len() {
        return false;
    }
    let mut defined = body.inputargs.clone();
    if !defined.iter().any(|var| var == tracked) {
        return false;
    }
    for op in &body.operations[..branch_idx] {
        let operands = crate::front::result_exc::op_operand_vars(&op.kind);
        if operands.iter().any(|var| var == tracked) {
            return false;
        }
        if operands
            .iter()
            .any(|var| !defined.iter().any(|known| known == var))
        {
            return false;
        }
        if let Some(result) = &op.result {
            defined.push(result.clone());
        }
    }
    true
}

fn collect_join_hops(
    graph: &FunctionGraph,
    b: usize,
    joined: &Variable,
    pos: usize,
    work_before: bool,
) -> Option<Vec<(usize, Variable)>> {
    let start = graph.startblock.0;
    let mut hops_rev: Vec<(usize, Variable)> = Vec::new();
    if work_before {
        hops_rev.push((b, joined.clone()));
    } else if crate::front::result_exc::reachable_predecessor_exits(graph, b).len() >= 2 {
        return None;
    }

    let mut current = b;
    let mut tracked_pos = pos;
    let mut visited = vec![b];
    loop {
        if current == start {
            return None;
        }
        let preds = crate::front::result_exc::reachable_predecessor_exits(graph, current);
        match preds.len() {
            0 => return None,
            n if n >= 2 => break,
            _ => {}
        }
        let (pred, exit_i) = preds[0];
        if pred == start || visited.iter().any(|&seen| seen == pred) {
            return None;
        }
        let tracked_in_pred = graph
            .blocks
            .get(pred)?
            .exits
            .get(exit_i)?
            .args
            .get(tracked_pos)?
            .as_variable()?
            .clone();
        if !crate::front::result_exc::block_forwards_result_unread(graph, pred, &tracked_in_pred) {
            return None;
        }
        let forwarded = graph.blocks[pred].exits[0]
            .args
            .iter()
            .filter(|arg| matches!(arg, LinkArg::Value(v) if v == &tracked_in_pred))
            .count();
        if forwarded != 1 {
            return None;
        }
        let new_pos = graph.blocks[pred]
            .inputargs
            .iter()
            .position(|var| var == &tracked_in_pred)?;
        hops_rev.push((pred, tracked_in_pred));
        visited.push(pred);
        current = pred;
        tracked_pos = new_pos;
    }
    if hops_rev.is_empty() {
        return None;
    }
    hops_rev.reverse();
    Some(hops_rev)
}

fn kind_template(graph: &FunctionGraph, arm: &LiteralResultArm) -> Option<KindTemplate> {
    let ops = &graph.blocks[arm.block].operations;
    let mut disc_const = None;
    for &idx in &arm.build_ops {
        let Some(op) = ops.get(idx) else {
            return None;
        };
        let OpKind::FieldWrite { field, value, .. } = &op.kind else {
            continue;
        };
        if field.name != "__discriminant" {
            continue;
        }
        match value {
            LinkArg::Const(_) => {}
            LinkArg::Value(var) => {
                let def = ops.iter().find(|op| op.result.as_ref() == Some(var))?;
                match &def.kind {
                    OpKind::ConstInt(_) | OpKind::ConstUInt(_) => {
                        disc_const = Some(def.clone());
                    }
                    _ => return None,
                }
            }
        }
    }
    Some(KindTemplate {
        build_ops: arm
            .build_ops
            .iter()
            .map(|&i| ops.get(i).cloned())
            .collect::<Option<Vec<_>>>()?,
        disc_const,
        old_shell: arm.shell.clone(),
        old_payload: arm.payload.clone(),
    })
}

fn first_variable_payload(arms: &[LiteralResultArm]) -> Option<Variable> {
    arms.iter()
        .find_map(|arm| arm.payload.as_ref().and_then(LinkArg::as_variable).cloned())
}

fn overlay_payload_types(
    graph: &FunctionGraph,
    ids: &[usize],
    snaps: &[crate::front::result_exc::HopSnap],
    tail: crate::model::BlockId,
    last_exit_pos: usize,
    src: Option<&Variable>,
) {
    for (id, snap) in ids.iter().zip(snaps.iter()) {
        let Some(slot) = graph.blocks[*id].inputargs.get(snap.input_pos) else {
            continue;
        };
        slot.set_concretetype(None);
        if let Some(src) = src {
            crate::front::result_exc::copy_concretetype(src, slot);
        }
    }
    if let Some(slot) = graph.blocks[tail.0].inputargs.get(last_exit_pos) {
        slot.set_concretetype(None);
        if let Some(src) = src {
            crate::front::result_exc::copy_concretetype(src, slot);
        }
    }
}

fn emit_kind_tail(
    graph: &mut FunctionGraph,
    tail: crate::model::BlockId,
    template: &KindTemplate,
    payload_input: Option<&Variable>,
    drop_pos0: bool,
) -> Variable {
    let new_shell = graph.alloc_value_var();
    crate::front::result_exc::copy_concretetype(&template.old_shell, &new_shell);
    let mut map = vec![(template.old_shell.clone(), new_shell.clone())];
    if let Some(disc) = &template.disc_const {
        let fresh = graph.alloc_value_var();
        if let Some(old) = &disc.result {
            crate::front::result_exc::copy_concretetype(old, &fresh);
            map.push((old.clone(), fresh.clone()));
        }
        graph.blocks[tail.0]
            .operations
            .push(crate::model::SpaceOperation {
                result: Some(fresh),
                kind: disc.kind.clone(),
            });
    }
    if let (Some(received), Some(LinkArg::Value(old))) = (payload_input, &template.old_payload) {
        map.push((old.clone(), received.clone()));
    }
    for op in &template.build_ops {
        if drop_pos0
            && let OpKind::FieldWrite { field, .. } = &op.kind
            && field.name == "__pos_0"
        {
            continue;
        }
        let mut kind = {
            let remap = |var: &Variable| remap_tracked_var(&map, var);
            crate::inline::remap_op_kind(&op.kind, &remap)
        };
        if let Some(received) = payload_input
            && let OpKind::FieldWrite { field, value, .. } = &mut kind
            && field.name == "__pos_0"
        {
            *value = LinkArg::Value(received.clone());
        }
        let result = if op.result.as_ref() == Some(&template.old_shell) {
            Some(new_shell.clone())
        } else if let Some(old) = &op.result {
            let fresh = graph.alloc_value_var();
            crate::front::result_exc::copy_concretetype(old, &fresh);
            map.push((old.clone(), fresh.clone()));
            Some(fresh)
        } else {
            None
        };
        graph.blocks[tail.0]
            .operations
            .push(crate::model::SpaceOperation { result, kind });
    }
    new_shell
}

fn tail_exit_args(
    tail_inputs: &[Variable],
    drop_slot: Option<usize>,
    replace_pos: usize,
    shell: Variable,
) -> Vec<LinkArg> {
    if let Some(pos) = drop_slot {
        let mut args: Vec<LinkArg> = tail_inputs.iter().cloned().map(LinkArg::Value).collect();
        args.insert(pos, LinkArg::Value(shell));
        args
    } else {
        tail_inputs
            .iter()
            .enumerate()
            .map(|(i, var)| {
                if i == replace_pos {
                    LinkArg::Value(shell.clone())
                } else {
                    LinkArg::Value(var.clone())
                }
            })
            .collect()
    }
}

fn split_one_literal_result_join(
    graph: &mut FunctionGraph,
    b: usize,
    spec: crate::ErrorCarrierSpec<'_>,
) -> bool {
    let branch_idx = graph.blocks.get(b).and_then(|block| {
        block.operations.iter().position(|op| {
            matches!(
                &op.kind,
                OpKind::Call { target: CallTarget::Method { name, .. }, .. } if name == "branch"
            )
        })
    });
    let Some(branch_idx) = branch_idx else {
        return false;
    };
    let joined = match &graph.blocks[b].operations[branch_idx].kind {
        OpKind::Call { args, .. } => match args.as_slice() {
            [LinkArg::Value(joined)] => joined.clone(),
            _ => return false,
        },
        _ => return false,
    };
    let Some(pos) = graph.blocks[b]
        .inputargs
        .iter()
        .position(|input| input == &joined)
    else {
        return false;
    };
    let work_before = branch_idx > 0;
    if work_before && !block_head_forwards_result_unread(graph, b, branch_idx, &joined) {
        return false;
    }
    let Some(hops) = collect_join_hops(graph, b, &joined, pos, work_before) else {
        return false;
    };
    let join = hops[0].0;
    let join_tracked = hops[0].1.clone();
    let Some(join_pos) = graph.blocks[join]
        .inputargs
        .iter()
        .position(|input| input == &join_tracked)
    else {
        return false;
    };
    let Some(arms) = literal_result_arms_at(graph, join, join_pos, spec) else {
        return false;
    };
    if !arms.iter().any(|arm| arm.is_err) || !arms.iter().any(|arm| !arm.is_err) {
        return false;
    }
    for arm in &arms {
        let uses = crate::front::result_exc::count_var_uses(graph, &arm.shell);
        if uses.link_uses != 1 || uses.op_uses + 1 != arm.build_ops.len() {
            return false;
        }
    }
    let ok_arms: Vec<LiteralResultArm> = arms.iter().filter(|arm| !arm.is_err).cloned().collect();
    let err_arms: Vec<LiteralResultArm> = arms.iter().filter(|arm| arm.is_err).cloned().collect();
    let Some(ok_template) = kind_template(graph, &ok_arms[0]) else {
        return false;
    };
    let Some(err_template) = kind_template(graph, &err_arms[0]) else {
        return false;
    };
    let drop_ok_payload = ok_arms.iter().all(|arm| arm.payload.is_none());
    let ok_payload_ty = first_variable_payload(&ok_arms);
    let err_payload_ty = first_variable_payload(&err_arms);

    let branch_target = if work_before {
        crate::unsimplify::split_block(graph, crate::model::BlockId(b), branch_idx, None)
    } else {
        crate::model::BlockId(b)
    };
    let snaps: Vec<crate::front::result_exc::HopSnap> = hops
        .iter()
        .map(|(block, tracked)| {
            crate::front::result_exc::snap_result_hop(graph, *block, tracked)
                .expect("join hop forwards the unread Result")
        })
        .collect();
    let last_exit_pos = snaps.last().expect("join hops are non-empty").exit_pos;

    let mut first_of: [Option<crate::model::BlockId>; 2] = [None, None];
    for is_err in [false, true] {
        let drop = !is_err && drop_ok_payload;
        let kind_snaps: Vec<crate::front::result_exc::HopSnap> = if drop {
            snaps.iter().map(hop_snap_without_slot).collect()
        } else {
            snaps.clone()
        };
        let n_tail = kind_snaps
            .last()
            .expect("join hops are non-empty")
            .exit_args
            .len();
        let (tail, tail_inputs) = graph.create_block_with_arg_vars(n_tail);
        let (first, ids) =
            crate::front::result_exc::clone_result_hops_chain(graph, &kind_snaps, tail);
        if !drop {
            overlay_payload_types(
                graph,
                &ids,
                &snaps,
                tail,
                last_exit_pos,
                if is_err {
                    err_payload_ty.as_ref()
                } else {
                    ok_payload_ty.as_ref()
                },
            );
        }
        let payload_input = if drop {
            None
        } else {
            tail_inputs.get(last_exit_pos).cloned()
        };
        let template = if is_err { &err_template } else { &ok_template };
        let shell = emit_kind_tail(graph, tail, template, payload_input.as_ref(), drop);
        let args = tail_exit_args(
            &tail_inputs,
            drop.then_some(last_exit_pos),
            last_exit_pos,
            shell,
        );
        graph.set_goto_mixed(tail, branch_target, args);
        first_of[usize::from(is_err)] = Some(first);
    }

    let ok_first = first_of[0].expect("Ok hop chain");
    let err_first = first_of[1].expect("Err hop chain");
    let mut payloads: Vec<Option<LinkArg>> = Vec::with_capacity(arms.len());
    for arm in &arms {
        if !arm.is_err && drop_ok_payload {
            payloads.push(None);
            continue;
        }
        match &arm.payload {
            Some(value) => payloads.push(Some(value.clone())),
            None => {
                let none = graph
                    .push_op_var(crate::model::BlockId(arm.block), OpKind::ConstNone, true)
                    .expect("ConstNone has a result");
                payloads.push(Some(LinkArg::Value(none)));
            }
        }
    }
    for (arm, payload) in arms.iter().zip(payloads) {
        let mut args = graph.blocks[arm.block].exits[0].args.clone();
        if !arm.is_err && drop_ok_payload {
            if join_pos < args.len() {
                args.remove(join_pos);
            }
        } else if let Some(payload) = payload
            && let Some(slot) = args.get_mut(join_pos)
        {
            *slot = payload;
        }
        let target = if arm.is_err { err_first } else { ok_first };
        graph.set_goto_mixed(crate::model::BlockId(arm.block), target, args);
        crate::front::result_exc::delete_ops(graph, arm.block, arm.build_ops.clone());
    }
    true
}

/// Give the blocks between a join of literal `Result` shells and its `?`
/// one copy per kind.
///
/// `flowcontext.py` `FinallyBlock.handle` runs the body once on the normal
/// path and once for the pending exception, then re-raises. The normal copy
/// carries the `Ok` payload and the other copy the exception value; each
/// rebuilds its shell just before `branch`, where
/// [`rewire_one_literal_result_question`] threads it.
fn split_literal_result_join_hops(
    graph: &mut FunctionGraph,
    spec: crate::ErrorCarrierSpec<'_>,
) -> usize {
    let n_blocks = graph.blocks.len();
    let mut split = 0usize;
    for b in 0..n_blocks {
        if split_one_literal_result_join(graph, b, spec) {
            split += 1;
        }
    }
    if split > 0 {
        crate::model::clear_unreachable_blocks(graph);
    }
    split
}

/// `(if p { Err(e) } else { Ok(v) })?` with both shells built in this graph.
///
/// `flowcontext.py` `RAISE_VARARGS` leaves the block at the raise and the
/// other arm falls through, so no sum value reaches a join. Each literal arm
/// is threaded to its side of the `?`: `Ok` to the continue block with the
/// payload, `Err` to the successor of `from_residual` with its own shell. The
/// latter is then a `return Err`, which `lower_result_exc_returns_for_sum`
/// raises together with the closes on that path.
///
/// Returns the number of rewritten sites. A site of another shape is left
/// unchanged.
pub(in crate::front::mir) fn rewire_literal_result_questions(
    graph: &mut FunctionGraph,
    spec: crate::ErrorCarrierSpec<'_>,
) -> usize {
    split_literal_result_join_hops(graph, spec);
    let mut rewritten = 0;
    for block in 0..graph.blocks.len() {
        let Some(branch_idx) = graph.blocks[block].operations.iter().position(|op| {
            matches!(
                &op.kind,
                OpKind::Call { target: CallTarget::Method { name, .. }, .. } if name == "branch"
            )
        }) else {
            continue;
        };
        let Some(arms) = literal_result_arms(graph, block, branch_idx, spec) else {
            continue;
        };
        match rewire_one_literal_result_question(graph, block, branch_idx, &arms) {
            Ok(()) => rewritten += 1,
            Err(msg) => crate::decline::record_reason(
                "result_exc::rewire_literal_result_questions",
                "site-left-as-branch",
                &msg,
                &graph.name,
            ),
        }
    }
    rewritten
}

/// The literal shells joined at `block` and read by its `branch`, or `None`
/// when a predecessor passes anything else.
fn literal_result_arms(
    graph: &FunctionGraph,
    block: usize,
    branch_idx: usize,
    spec: crate::ErrorCarrierSpec<'_>,
) -> Option<Vec<LiteralResultArm>> {
    let OpKind::Call { args, .. } = &graph.blocks[block].operations[branch_idx].kind else {
        return None;
    };
    let [LinkArg::Value(joined)] = args.as_slice() else {
        return None;
    };
    let pos = graph.blocks[block]
        .inputargs
        .iter()
        .position(|input| input == joined)?;
    literal_result_arms_at(graph, block, pos, spec)
}

fn literal_result_arms_at(
    graph: &FunctionGraph,
    join: usize,
    pos: usize,
    spec: crate::ErrorCarrierSpec<'_>,
) -> Option<Vec<LiteralResultArm>> {
    let incoming = crate::front::result_exc::reachable_predecessor_exits(graph, join);
    if incoming.len() < 2 {
        return None;
    }
    incoming
        .into_iter()
        .map(|(source, exit)| {
            let shell = graph.blocks[source].exits[exit].args.get(pos)?;
            literal_result_arm(graph, source, shell.as_variable()?, spec)
        })
        .collect()
}

fn literal_result_arm(
    graph: &FunctionGraph,
    block: usize,
    shell: &Variable,
    spec: crate::ErrorCarrierSpec<'_>,
) -> Option<LiteralResultArm> {
    use crate::front::result_exc::{
        op_operand_vars, result_ctor_carrier_spelling, result_ctor_kind, result_ok_payload_is_void,
    };
    let source = &graph.blocks[block];
    if source.exits.len() != 1 || source.exitswitch.is_some() {
        return None;
    }
    let ctor_idx = source
        .operations
        .iter()
        .position(|op| op.result.as_ref() == Some(shell))?;
    let OpKind::Call { target, args, .. } = &source.operations[ctor_idx].kind else {
        return None;
    };
    let is_err = result_ctor_kind(target)?;
    // `from_residual` converts between two error types through `From`; only
    // the carrier itself is raised unchanged.
    result_ctor_carrier_spelling(target, spec)?;
    if !args.is_empty() {
        return None;
    }
    let mut payload = None;
    let mut build_ops = vec![ctor_idx];
    for (idx, op) in source.operations.iter().enumerate() {
        if !op_operand_vars(&op.kind).contains(shell) {
            continue;
        }
        let OpKind::FieldWrite {
            base, field, value, ..
        } = &op.kind
        else {
            return None;
        };
        if base != shell || value.as_variable() == Some(shell) || field.vec_part.is_some() {
            return None;
        }
        match field.name.as_str() {
            "__discriminant" => {}
            "__pos_0" if payload.is_none() => payload = Some(value.clone()),
            _ => return None,
        }
        build_ops.push(idx);
    }
    if payload.is_none() && (is_err || !result_ok_payload_is_void(target)) {
        return None;
    }
    Some(LiteralResultArm {
        block,
        shell: shell.clone(),
        is_err,
        payload,
        build_ops,
    })
}

fn rewire_one_literal_result_question(
    graph: &mut FunctionGraph,
    b: usize,
    branch_idx: usize,
    arms: &[LiteralResultArm],
) -> Result<(), String> {
    use crate::front::result_exc::{
        assert_block_pure_besides, assert_single_pred, classify_pos0_carrier, collapse_pos0_read,
        copy_concretetype, count_var_uses, delete_ops, diamond_forward_chain,
        finally_cleanups_to_returnblock, locate_control_flow_question, map_continue_arm_args,
        peel_recast_chain_from, predecessor_exits, remap_var_uses_in_block,
    };

    let name = graph.name.clone();
    let branch = &graph.blocks[b].operations[branch_idx];
    let OpKind::Call { args, .. } = &branch.kind else {
        return Err(format!("{name}: block {b} lost its Result::branch"));
    };
    let joined = args
        .first()
        .and_then(LinkArg::as_variable)
        .cloned()
        .ok_or_else(|| format!("{name}: branch() argument is not a value"))?;
    let cf = branch
        .result
        .clone()
        .ok_or_else(|| format!("{name}: branch() without result var"))?;
    let (cf, recasts) = peel_recast_chain_from(graph, b, &cf);
    let question = locate_control_flow_question(graph, b, &cf, &name)?;
    let disc_block = question.disc_block;
    let mut recognized = vec![branch_idx];
    recognized.extend(recasts);
    if disc_block == b {
        recognized.extend(question.disc_idx);
    } else {
        assert_single_pred(graph, disc_block, &name)?;
        let disc_ops: Vec<usize> = question.disc_idx.into_iter().collect();
        assert_block_pure_besides(graph, disc_block, &disc_ops, "discriminant", &name)?;
    }
    assert_block_pure_besides(graph, b, &recognized, "branch", &name)?;
    let continue_link = question
        .continue_link
        .as_ref()
        .ok_or_else(|| format!("{name}: `?` in block {b} has no continue arm"))?;
    let continue_target = continue_link.target;

    // Both arms are described in the namespace of `b`, whose inputargs each
    // source link then resolves.
    let (continue_args, payload_slots, _) = map_continue_arm_args(
        graph,
        continue_link,
        &question.cf_at_disc,
        question.disc_var.as_ref(),
        &diamond_forward_chain(b, &question.path),
        &joined,
        &name,
    )?;
    for &slot in &payload_slots {
        if predecessor_exits(graph, continue_target.0).len() != 1 {
            return Err(format!(
                "{name}: `?` continue block {} is shared",
                continue_target.0
            ));
        }
        classify_pos0_carrier(graph, continue_target.0, slot, &name)?;
    }
    let (e_block, residual) =
        result_try_verify_break_arm(graph, &question.break_link, &question.cf_at_disc, &name)?;
    finally_cleanups_to_returnblock(graph, e_block, &residual)?;
    let (_, err_specs, err_target) = result_try_err_successor(
        graph,
        b,
        &question.path,
        &question.break_link,
        e_block,
        &residual,
        &joined,
        &name,
    )?;
    let err_args: Vec<LinkArg> = err_specs
        .into_iter()
        .map(|spec| match spec {
            ResultTryErrArg::Const(cst) => LinkArg::Const(cst),
            ResultTryErrArg::Shell => LinkArg::Value(joined.clone()),
            ResultTryErrArg::Mapped(var) => LinkArg::Value(var),
        })
        .collect();
    let inputs = graph.blocks[b].inputargs.clone();
    for arg in continue_args.iter().chain(&err_args) {
        if let LinkArg::Value(var) = arg
            && !inputs.contains(var)
        {
            return Err(format!(
                "{name}: `?` in block {b} passes on a value that block computes"
            ));
        }
    }

    let mut payload_ty = None;
    for arm in arms {
        let entry = graph.blocks[arm.block].exits[0].args.clone();
        let resolve = |arg: &LinkArg| match arg {
            LinkArg::Value(var) => {
                let pos = inputs.iter().position(|input| input == var);
                entry[pos.expect("checked against the inputargs")].clone()
            }
            LinkArg::Const(_) => arg.clone(),
        };
        let (target, args) = if arm.is_err {
            (err_target, err_args.iter().map(resolve).collect())
        } else {
            let mut args: Vec<LinkArg> = continue_args.iter().map(resolve).collect();
            for &slot in &payload_slots {
                args[slot] = match &arm.payload {
                    Some(value) => value.clone(),
                    None => LinkArg::Value(
                        graph
                            .push_op_var(BlockId(arm.block), OpKind::ConstNone, true)
                            .expect("ConstNone has a result"),
                    ),
                };
                payload_ty = payload_ty.or_else(|| {
                    args[slot]
                        .as_variable()
                        .filter(|value| value.concretetype().is_some())
                        .cloned()
                });
            }
            (continue_target, args)
        };
        graph.set_goto_mixed(BlockId(arm.block), target, args);
        let uses = count_var_uses(graph, &arm.shell);
        if uses.link_uses == 0 && uses.op_uses + 1 == arm.build_ops.len() {
            delete_ops(graph, arm.block, arm.build_ops.clone());
        }
    }
    for slot in payload_slots {
        // The slot held the `ControlFlow`; it now holds the payload. The
        // fresh input has no type, so the collapsed read stamps its own
        // (`model.py` `Variable.copy` keeps `concretetype`). A typed `Ok`
        // value is the link argument itself and takes precedence.
        let carrier = graph.blocks[continue_target.0].inputargs[slot].clone();
        let input = graph.alloc_value_var();
        graph.blocks[continue_target.0].inputargs[slot] = input.clone();
        remap_var_uses_in_block(graph, continue_target, &carrier, &input);
        collapse_pos0_read(graph, continue_target, slot, &name)?;
        if let Some(payload) = &payload_ty {
            copy_concretetype(payload, &input);
        }
    }
    crate::model::clear_unreachable_blocks(graph);
    Ok(())
}

pub(in crate::front::mir) fn result_try_predecessor_carrying(
    graph: &FunctionGraph,
    block: usize,
    var_in_block: &Variable,
    name: &str,
) -> Result<(usize, Variable), String> {
    let preds: Vec<usize> = graph
        .blocks
        .iter()
        .enumerate()
        .filter_map(|(i, b)| b.exits.iter().any(|l| l.target.0 == block).then_some(i))
        .collect();
    let [pred] = preds.as_slice() else {
        return Err(format!(
            "{name}: diamond block {block} has {} predecessors, expected 1",
            preds.len()
        ));
    };
    let pos = graph.blocks[block]
        .inputargs
        .iter()
        .position(|v| v == var_in_block)
        .ok_or_else(|| format!("{name}: branch receiver is not a block {block} inputarg"))?;
    let [link] = graph.blocks[*pred].exits.as_slice() else {
        return Err(format!(
            "{name}: Result-producing block {pred} has multiple exits"
        ));
    };
    match link.args.get(pos) {
        Some(LinkArg::Value(v)) => Ok((*pred, v.clone())),
        other => Err(format!(
            "{name}: predecessor arg at position {pos} is {other:?}, expected Value"
        )),
    }
}

pub(in crate::front::mir) fn result_try_verify_break_arm(
    graph: &FunctionGraph,
    break_link: &Link,
    cf_c: &Variable,
    name: &str,
) -> Result<(usize, Variable), String> {
    use crate::front::result_exc::{assert_block_pure_besides, peel_recast_chain_from};
    let pos = break_link
        .args
        .iter()
        .position(|a| matches!(a, LinkArg::Value(v) if v == cf_c))
        .ok_or_else(|| format!("{name}: break arm does not carry the ControlFlow value"))?;
    let e_block = break_link.target.0;
    let cf_e = graph.blocks[e_block]
        .inputargs
        .get(pos)
        .cloned()
        .ok_or_else(|| format!("{name}: break arm target lacks inputarg {pos}"))?;
    let ops = &graph.blocks[e_block].operations;
    let payload = ops.iter().enumerate().find_map(|(i, op)| match &op.kind {
        OpKind::FieldRead { base, field, .. } if *base == cf_e && field.name == "__pos_0" => {
            op.result.clone().map(|r| (i, r))
        }
        _ => None,
    });
    let Some((pos0_idx, payload_var)) = payload else {
        return Err(format!(
            "{name}: break arm block {e_block} lacks the __pos_0 residual read"
        ));
    };
    let residual = ops.iter().enumerate().find_map(|(i, op)| match &op.kind {
        OpKind::Call {
            target: CallTarget::Method { name: m, .. },
            args,
            ..
        } if m == "from_residual"
            && crate::front::result_exc::from_residual_arg_is_payload(ops, args, &payload_var) =>
        {
            op.result.clone().map(|r| (i, r))
        }
        _ => None,
    });
    let Some((from_residual_idx, residual_result)) = residual else {
        return Err(format!(
            "{name}: break arm block {e_block} lacks the from_residual call"
        ));
    };
    let (residual_var, recast_indices) = peel_recast_chain_from(graph, e_block, &residual_result);
    let mut recognized = vec![pos0_idx, from_residual_idx];
    if let OpKind::Call { args, .. } = &ops[from_residual_idx].kind
        && let [LinkArg::Value(arg)] = args.as_slice()
        && let Some(bridge) =
            crate::front::result_exc::payload_bridge_indices(ops, arg, &payload_var, 1)
    {
        recognized.extend(bridge);
    }
    recognized.extend(recast_indices);
    assert_block_pure_besides(graph, e_block, &recognized, "break arm", name)?;
    Ok((e_block, residual_var))
}

pub(in crate::front::mir) enum ResultTryErrArg {
    Const(crate::flowspace::model::Constant),
    Shell,
    Mapped(Variable),
}

/// Map the from_residual block's successor back to the Result producer.
///
/// The rewritten Err arm must land on that successor so a RootScope close
/// (or any other forwarded live value) still runs.  A value produced inside
/// the diamond that is not the residual itself cannot be mapped, and the
/// site stays residual rather than skipping the close.
pub(in crate::front::mir) fn result_try_err_successor(
    graph: &FunctionGraph,
    a: usize,
    path: &[usize],
    break_link: &Link,
    e_block: usize,
    residual_var: &Variable,
    res_a: &Variable,
    name: &str,
) -> Result<(Vec<Variable>, Vec<ResultTryErrArg>, BlockId), String> {
    use crate::front::result_exc::{back_substitute, diamond_forward_chain};
    let [e_exit] = graph.blocks[e_block].exits.as_slice() else {
        return Err(format!(
            "{name}: break arm block {e_block} does not have a single exit"
        ));
    };
    if graph.blocks[e_block].exitswitch.is_some()
        || e_exit.exitcase.is_some()
        || e_exit.last_exception.is_some()
        || e_exit.last_exc_value.is_some()
    {
        return Err(format!(
            "{name}: break arm block {e_block} exit is not a plain goto"
        ));
    }
    let err_target = e_exit.target;
    let mut err_sources = vec![res_a.clone()];
    let mut err_specs = Vec::with_capacity(e_exit.args.len());
    for arg in &e_exit.args {
        match arg {
            LinkArg::Const(cst) => err_specs.push(ResultTryErrArg::Const(cst.clone())),
            LinkArg::Value(v) if v == residual_var => err_specs.push(ResultTryErrArg::Shell),
            LinkArg::Value(v) => {
                let pos = graph.blocks[e_block]
                    .inputargs
                    .iter()
                    .position(|x| x == v)
                    .ok_or_else(|| {
                        format!(
                            "{name}: break-arm successor carries a value produced in \
                             block {e_block} that is not the residual"
                        )
                    })?;
                match break_link.args.get(pos) {
                    Some(LinkArg::Const(cst)) => {
                        err_specs.push(ResultTryErrArg::Const(cst.clone()));
                    }
                    Some(LinkArg::Value(cv)) => {
                        let v_a =
                            back_substitute(graph, &diamond_forward_chain(a, path), cv, name)?;
                        if !err_sources.contains(&v_a) {
                            err_sources.push(v_a.clone());
                        }
                        err_specs.push(ResultTryErrArg::Mapped(v_a));
                    }
                    other => {
                        return Err(format!(
                            "{name}: break-arm inputarg {pos} is {other:?}, expected a value"
                        ));
                    }
                }
            }
        }
    }
    if err_target == graph.returnblock
        && (err_specs.len() != 1 || !matches!(err_specs.first(), Some(ResultTryErrArg::Shell)))
    {
        return Err(format!(
            "{name}: break arm does not forward the residual as the unary return"
        ));
    }
    Ok((err_sources, err_specs, err_target))
}

#[cfg(test)]
mod tests;
