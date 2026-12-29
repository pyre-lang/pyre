//! Iterator adapters → the loop they denote.
//!
//! ## Positioning
//!
//! `Enumerate::next` / `StepBy::next` / `Wtf8CodePoints::next` are foreign
//! (`opacity: Foreign`, body `Opaque` in the extracted ULLBC) — the same
//! class as `core::slice::iter::<Impl>::next`, which `front::iter_next`
//! already rewrites at the *call site* into the native `next` op.  RPython
//! has no iterator adapters (`rlist.py` / `rrange.py` lower explicit loops),
//! so an adapter is the loop it denotes, not a residual callee and not a
//! new opcode.
//!
//! `Enumerate { iter, count }` is
//! ```text
//!     let a = self.iter.next()?;
//!     let i = self.count;
//!     self.count += 1;
//!     Some((i, a))
//! ```
//! (`core::iter::adapters::enumerate::Enumerate::next`) — over a list
//! iterator, RPython's `enumerate(lst)`.  This pass respells
//! `lst.iter().enumerate()` as `iter(__majit_enumerate(lst))`, drops the
//! Opaque constructor, and `front::iter_next` folds `Enumerate::next` into
//! the native `next` op yielding the `(index, item)` tuple the Some arm
//! reads (`rrange.py` `EnumerateIteratorRepr`).
//!
//! Fail-safe: a site whose inner iterator is not a list `iter` op, or
//! whose Option match is not the for-loop diamond, is left as the residual
//! call (census Skip).
//!
//! `Map::collect` is the same class of foreign adapter, but the predicate
//! lives on the **construction site**, not inside the polymorphic shim:
//! the caller holds a concrete closure ADT or a function item, so this
//! pass rewrites `map(it, f).collect()` into the loop it denotes.
//! A closure's inherent `call_mut` runs on a reborrow of the env; a
//! function item is a direct `Call(FunctionPath)` per element
//! (`FunctionReprBase.call`).  The inner iterator is a list `iter`, a
//! `Vec` `into_iter` (the same list sequence
//! `is_concrete_iter_constructor` already aliases onto `iter`), or an
//! exclusive Range.  `flowcontext.py` builds that loop over `iter` /
//! `next`; `rlist.py` `ll_append` pushes each mapped element.
//!
//! `Iterator::any` is the same construction-site combinator with an
//! early-exit CFG: `any(it, f)` is the loop `for x in it { if f(x) { return
//! true } }; false` (`rpython/annotator/unaryop.py` `SomeList.iter` /
//! `SomeIterator.next`, then the predicate).  The foreign default body is
//! Opaque and one residual stub is shared across instantiations, so this
//! pass rewrites at the call site — where `it` and `f` are concrete —
//! instead of letting `mergeinputargs` union unrelated iterator items.
//! `Iterator::all` is that loop with the two booleans exchanged.
//! `Iterator::find` / `Iterator::find_map` / `Iterator::position` are the
//! same loop with an `Option` result (`Some(x)` / the closure's `Option`
//! / `Some(i)` or `None`). `FilterMap::next` still stays residual.

use crate::flowspace::model::{ConstValue, Variable};
use crate::front::iter_next::{
    BackEdges, is_iter_op_segments, is_iterator_next_target, next_op_segments,
    originates_from_iter_op, stopiteration_exitcase, walk_back_to_source, walk_back_with,
};
use crate::front::option_variant::{
    close_goto_mixed, emit_narrow, emit_option_variant, reproduce_exit_args,
};
use crate::front::result_exc::{back_substitute, op_operand_vars};
use crate::model::{
    BlockId, CallTarget, ExitCase, ExitSwitch, FieldDescriptor, FunctionGraph, Link, LinkArg,
    NicheIntNull, OpKind, SpaceOperation, ValueType,
};

/// Recognised `Enumerate::next` residual — FunctionPath of the foreign
/// adapter impl, or a Method whose receiver leaf is `Enumerate`.
///
/// `Iterator::enumerate` at a concrete `slice::iter::Iter` is a
/// `TraitDefault` whose `call_target_segments` spell
/// `["slice", "iter", "Iter", "enumerate"]`. `Enumerate::next` is the
/// opaque impl method, spelled `iter::adapters::enumerate::Enumerate::next`
/// after crate-strip, or a Method whose owner leaf is `Enumerate`.
pub(crate) fn is_enumerate_next_target(target: &CallTarget) -> bool {
    match target {
        CallTarget::Method {
            name,
            receiver_root,
            ..
        } => name == "next" && receiver_root.as_deref().is_some_and(receiver_is_enumerate),
        CallTarget::FunctionPath { segments, .. } => {
            segments.last().map(String::as_str) == Some("next")
                && (adapter_path_ends_with(segments, "enumerate", "next")
                    || segments.iter().any(|s| enumerate_adapter_leaf(s)))
        }
        _ => false,
    }
}

/// `Iterator::enumerate(it)` / `it.enumerate()` — the constructor whose
/// result is the adapter the `next` site iterates.
pub(crate) fn is_enumerate_ctor_target(target: &CallTarget) -> bool {
    match target {
        CallTarget::Method { name, .. } => name == "enumerate",
        CallTarget::FunctionPath { segments, .. } => {
            segments.last().map(String::as_str) == Some("enumerate")
        }
        CallTarget::SyntheticTransparentCtor {
            name, owner_path, ..
        } => name_is_enumerate(name) || owner_path.last().is_some_and(|s| name_is_enumerate(s)),
        _ => false,
    }
}

/// `true` iff `path` names the `Enumerate` adapter ADT
/// (`core::iter::adapters::enumerate::Enumerate`).
pub(crate) fn is_enumerate_adapter_path(path: &str) -> bool {
    path.rsplit("::").next().is_some_and(enumerate_adapter_leaf)
}

fn receiver_is_enumerate(root: &str) -> bool {
    root.rsplit("::").next().is_some_and(enumerate_adapter_leaf)
}

fn name_is_enumerate(name: &str) -> bool {
    majit_ir::descr::class_root_leaf(name).split('<').next() == Some("Enumerate")
}

fn enumerate_adapter_leaf(leaf: &str) -> bool {
    majit_ir::descr::class_root_leaf(leaf).split('<').next() == Some("Enumerate")
}

fn adapter_path_ends_with(segments: &[String], adapter: &str, leaf: &str) -> bool {
    segments.last().map(String::as_str) == Some(leaf)
        && segments
            .windows(2)
            .any(|w| w[0] == "adapters" && w[1] == adapter)
}

fn field_write_value(graph: &FunctionGraph, base: &Variable, names: &[&str]) -> Option<Variable> {
    for op in graph.blocks.iter().flat_map(|b| &b.operations) {
        let OpKind::FieldWrite {
            base: write_base,
            field,
            value: LinkArg::Value(value),
            ..
        } = &op.kind
        else {
            continue;
        };
        if write_base == base && names.contains(&field.name.as_str()) {
            return Some(value.clone());
        }
    }
    None
}

/// Where `lst.iter().enumerate()` is built: the `enumerate` constructor
/// and the list `iter` op the backward walk from its operand reaches.
pub(crate) struct EnumerateSite {
    /// Block and op index of `e = enumerate(it)` / `Enumerate { .. }`.
    ctor_block: usize,
    ctor_op: usize,
    ctor_var: Variable,
    /// The iterator the constructor wraps, in scope in `ctor_block`.
    pub(crate) inner: Variable,
    /// Block and result of `it = core::slice::iter(lst)`.
    iter_block: usize,
    iter_var: Variable,
    container: Variable,
}

impl EnumerateSite {
    /// `v` as [`rewrite_enumerate_to_builtin`] leaves it: the constructor's
    /// value becomes the iterator it wrapped.
    pub(crate) fn renamed(&self, v: &Variable) -> Variable {
        if *v == self.ctor_var {
            self.inner.clone()
        } else {
            v.clone()
        }
    }
}

/// Locate the `enumerate` constructor behind `enum_var` and the list `iter`
/// op beneath it.  The inner iterator may only travel from the `iter` op to
/// the constructor: once the constructor is gone that value is the
/// enumerate iterator, so any other reader would see the wrong iterator.
/// Does not mutate.
pub(crate) fn locate_enumerate_site(
    graph: &FunctionGraph,
    edges: &BackEdges,
    enum_var: &Variable,
) -> Result<EnumerateSite, String> {
    let name = &graph.name;
    // `enum_var` is often the loop-header phi; the constructor lives on
    // the entry edge.  `next(&mut e)` may pass a `same_as` reborrow of
    // that phi; peel it so the walk sees the constructor, not the copy.
    let enum_var = peel_identity_var(graph, enum_var);
    let ctor_var = walk_back_with(graph, edges, &enum_var, |op| match &op.kind {
        OpKind::Call { target, .. } if is_enumerate_ctor_target(target) => op.result.clone(),
        _ => None,
    })
    .ok_or_else(|| format!("{name}: enumerate value has no constructor origin"))?;
    let (ctor_block, ctor_op) = producer_of(graph, &ctor_var)
        .ok_or_else(|| format!("{name}: enumerate constructor origin has no producer op"))?;
    let inner = match &graph.blocks[ctor_block].operations[ctor_op].kind {
        OpKind::Call { target, args, .. }
            if args.len() == 1
                && !matches!(target, CallTarget::SyntheticTransparentCtor { .. }) =>
        {
            args[0].clone().into_variable()
        }
        OpKind::Call {
            target: CallTarget::SyntheticTransparentCtor { .. },
            args,
            ..
        } if args.is_empty() => {
            let block = &graph.blocks[ctor_block];
            let mut inner = None;
            for op in &block.operations {
                let OpKind::FieldWrite {
                    base, field, value, ..
                } = &op.kind
                else {
                    continue;
                };
                if *base != ctor_var {
                    continue;
                }
                match (field.name.as_str(), value) {
                    ("iter" | "__pos_0", LinkArg::Value(v)) => inner = Some(v.clone()),
                    ("count" | "__pos_1", LinkArg::Const(c))
                        if matches!(c.value, ConstValue::Int(0)) => {}
                    ("count" | "__pos_1", LinkArg::Value(v))
                        if block.operations.iter().any(|op| {
                            op.result.as_ref() == Some(v) && matches!(op.kind, OpKind::ConstInt(0))
                        }) => {}
                    _ => {
                        return Err(format!(
                            "{name}: Enumerate aggregate writes {} other than iter/count 0",
                            field.name
                        ));
                    }
                }
            }
            inner.ok_or_else(|| format!("{name}: Enumerate aggregate has no iter field"))?
        }
        _ => {
            return Err(format!(
                "{name}: enumerate origin is not enumerate(it) or an Enumerate aggregate"
            ));
        }
    };
    let inner = peel_identity_var(graph, &inner);
    let iter_var = walk_back_with(graph, edges, &inner, |op| match &op.kind {
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } if args.len() == 1 && is_iter_op_segments(segments) => op.result.clone(),
        _ => None,
    })
    .ok_or_else(|| {
        format!("{name}: Enumerate inner iterator does not originate from an iter op")
    })?;
    let (iter_block, iter_op) = producer_of(graph, &iter_var)
        .ok_or_else(|| format!("{name}: iter op result has no producer"))?;
    let container = match &graph.blocks[iter_block].operations[iter_op].kind {
        OpKind::Call { args, .. } => args[0].clone().into_variable(),
        _ => unreachable!("walk matched a call"),
    };

    // The inner iterator may only travel from the `iter` op to the
    // constructor, and the adapter value only to the `Enumerate::next`
    // sites: once the constructor is gone both are the enumerate iterator.
    // `same_as` / recast copies are the reborrow `next(&mut e)` and a
    // TraitDefault receiver already peel; they must also be legal readers
    // so the closure matches `peel_identity_var`.
    let chain = forward_only_closure(
        graph,
        &iter_var,
        "the iterator enumerate wraps",
        |bi, oi, op| {
            is_identity_copy(&op.kind)
                || (bi == ctor_block
                    && (oi == ctor_op
                        || matches!(&op.kind, OpKind::FieldWrite { base, .. } if *base == ctor_var)))
        },
    )?;
    if !chain.contains(&inner) {
        return Err(format!(
            "{name}: enumerate's operand is not the iter op's value"
        ));
    }
    // The adapter value feeds the for-loop `next`, whatever spelling
    // rustc used (`Enumerate::next`, crate-stripped
    // `Enumerate::next`, or trait-dispatch `Iterator::next`).
    forward_only_closure(graph, &ctor_var, "the enumerate value", |bi, _, op| {
        is_identity_copy(&op.kind)
            || (bi == ctor_block
                && matches!(&op.kind, OpKind::FieldWrite { base, .. } if *base == ctor_var))
            || matches!(&op.kind, OpKind::Call { target, .. } if is_iterator_next_target(target))
    })?;
    Ok(EnumerateSite {
        ctor_block,
        ctor_op,
        ctor_var,
        inner,
        iter_block,
        iter_var,
        container,
    })
}

/// Forward closure of `start` along links.  A member may be read only by an
/// op `reader_ok` accepts (block, op index, op), is never switched on, and a
/// block slot holding one is fed members only.
fn forward_only_closure(
    graph: &FunctionGraph,
    start: &Variable,
    what: &str,
    reader_ok: impl Fn(usize, usize, &SpaceOperation) -> bool,
) -> Result<Vec<Variable>, String> {
    let name = &graph.name;
    let mut chain: Vec<Variable> = vec![start.clone()];
    let mut i = 0;
    while i < chain.len() {
        let v = chain[i].clone();
        i += 1;
        for (bi, block) in graph.blocks.iter().enumerate() {
            let defines = block.inputargs.contains(&v)
                || block
                    .operations
                    .iter()
                    .any(|op| op.result.as_ref() == Some(&v));
            if !defines {
                continue;
            }
            for (oi, op) in block.operations.iter().enumerate() {
                if op_operand_vars(&op.kind).contains(&v) {
                    if !reader_ok(bi, oi, op) {
                        return Err(format!(
                            "{name}: {what} is also read by op {oi} of block {bi}"
                        ));
                    }
                    if is_identity_copy(&op.kind)
                        && let Some(r) = op.result.clone()
                        && !chain.contains(&r)
                    {
                        chain.push(r);
                    }
                }
            }
            let switched = match &block.exitswitch {
                Some(ExitSwitch::Value(sw)) => *sw == v,
                Some(ExitSwitch::Fused { args, .. }) => args.contains(&v),
                _ => false,
            };
            if switched {
                return Err(format!("{name}: {what} is switched on in block {bi}"));
            }
            for link in &block.exits {
                for (p, arg) in link.args.iter().enumerate() {
                    if matches!(arg, LinkArg::Value(a) if *a == v) {
                        let slot = graph.blocks[link.target.0].inputargs[p].clone();
                        if !chain.contains(&slot) {
                            chain.push(slot);
                        }
                    }
                }
            }
        }
    }
    for block in &graph.blocks {
        for link in &block.exits {
            for (p, arg) in link.args.iter().enumerate() {
                let Some(slot) = graph.blocks[link.target.0].inputargs.get(p) else {
                    continue;
                };
                if chain.contains(slot) && !matches!(arg, LinkArg::Value(a) if chain.contains(a)) {
                    return Err(format!(
                        "{name}: a slot holding {what} is fed another value"
                    ));
                }
            }
        }
    }
    Ok(chain)
}

fn producer_of(graph: &FunctionGraph, var: &Variable) -> Option<(usize, usize)> {
    graph.blocks.iter().enumerate().find_map(|(bi, b)| {
        b.operations
            .iter()
            .position(|op| op.result.as_ref() == Some(var))
            .map(|oi| (bi, oi))
    })
}

/// `same_as` and `__cast_instance_intrinsic` alias their operand — the
/// reborrow `next(&mut e)` and a TraitDefault receiver already peel.
fn is_identity_copy(kind: &OpKind) -> bool {
    matches!(kind, OpKind::UnaryOp { op, .. } if op == "same_as")
        || crate::model::cast_instance_root(kind).is_some()
}

/// Follow a `same_as` / recast chain to the value it copies.  `next(&mut e)`
/// and a TraitDefault `enumerate` receiver may each be such a copy of the
/// constructor / `iter` result.
fn peel_identity_var(graph: &FunctionGraph, var: &Variable) -> Variable {
    let mut current = var.clone();
    let mut seen: Vec<Variable> = vec![current.clone()];
    loop {
        let Some((bi, oi)) = producer_of(graph, &current) else {
            break;
        };
        let kind = &graph.blocks[bi].operations[oi].kind;
        let next = if let OpKind::UnaryOp { op, operand, .. } = kind
            && op == "same_as"
        {
            operand.clone()
        } else if let OpKind::Call { args, .. } = kind
            && crate::model::cast_instance_root(kind).is_some()
            && let Some(arg) = args.first()
        {
            arg.clone().into_variable()
        } else {
            break;
        };
        // SSA copy chains are acyclic; `seen` only stops a cyclic graph
        // from hanging the walk.
        if seen.contains(&next) {
            break;
        }
        seen.push(next.clone());
        current = next;
    }
    current
}

/// Give `lst.iter().enumerate()` the flow-graph shape of RPython's
/// `enumerate(lst)`: `e = __majit_enumerate(lst); it = iter(e)`, with the
/// adapter constructor gone and its value renamed onto the iterator.
/// `builtin_enumerate` then types `e` as `SomeIterator(s_list,
/// "enumerate")`, `iter` of it is itself, and its `next` yields the
/// `(index, item)` tuple (`rrange.py` `EnumerateIteratorRepr`).
pub(crate) fn rewrite_enumerate_to_builtin(graph: &mut FunctionGraph, site: &EnumerateSite) {
    // Retire the constructor and, for an aggregate, its field writes.
    let ctor_var = site.ctor_var.clone();
    let mut oi = 0;
    graph.blocks[site.ctor_block].operations.retain(|op| {
        let keep = oi != site.ctor_op
            && !matches!(&op.kind, OpKind::FieldWrite { base, .. } if *base == ctor_var);
        oi += 1;
        keep
    });
    let inner = site.inner.clone();
    let rename = |v: &Variable| -> Variable {
        if *v == ctor_var {
            inner.clone()
        } else {
            v.clone()
        }
    };
    let block = &mut graph.blocks[site.ctor_block];
    for op in &mut block.operations {
        op.kind = crate::inline::remap_op_kind(&op.kind, &rename);
    }
    let (sw, exits) = crate::model::remap_control_flow_metadata_var(
        &block.exitswitch,
        &block.exits,
        rename,
        |b| b,
    );
    block.exitswitch = sw;
    block.exits = exits;

    // The iter op now walks the enumerate marker instead of the list.  The
    // removals above may have shifted it, so find it again.
    let marker = graph.alloc_value_var();
    let iter_op = graph.blocks[site.iter_block]
        .operations
        .iter()
        .position(|op| op.result.as_ref() == Some(&site.iter_var))
        .expect("the iter op survives the constructor's removal");
    if let OpKind::Call { args, .. } = &mut graph.blocks[site.iter_block].operations[iter_op].kind {
        args[0] = LinkArg::Value(marker.clone());
    }
    graph.blocks[site.iter_block].operations.insert(
        iter_op,
        SpaceOperation {
            result: Some(marker),
            kind: OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: vec![crate::runtime_names::shims::ENUMERATE.to_string()],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![site.container.clone()]),
                result_ty: ValueType::Ref(None),
            },
        },
    );
}

/// `SomeTuple(items)` (`annotator/model.py`) and `TupleRepr`
/// (`rtyper/rtuple.py`, chosen by `rtyper.getrepr`) are one shape per
/// item-repr list. The `(count, item)` tuple uses that shape as its owner.
pub(crate) fn enumerate_yield_owner(item_ty: &ValueType) -> String {
    let atom = match item_ty {
        ValueType::Str => "String",
        ValueType::Int => "isize",
        ValueType::Unsigned => "usize",
        ValueType::Float => "f64",
        ValueType::SingleFloat => "f32",
        ValueType::Bool => "bool",
        ValueType::Int128 => "i128",
        ValueType::UInt128 => "u128",
        ValueType::Ref(Some(root)) => root.as_str(),
        ValueType::Ref(None) => "Ptr",
        ValueType::StringBuilder => "StringBuilder",
        ValueType::Void => "()",
        ValueType::State => "State",
        ValueType::Unknown => "Unknown",
    };
    format!("Tuple<usize,{atom}>")
}

/// Paint the reads of the `(index, item)` tuple `base` in `block` with the
/// shape the enumerate `next` yields: `SomeTuple((nonneg int, item))`
/// (`annotator/unaryop.py` `SomeIterator.next`), the item being the list's
/// own item repr, as `ll_listnext` hands it back rather than a pointer to it.
pub(crate) fn paint_enumerate_tuple_reads(
    graph: &mut FunctionGraph,
    block: usize,
    base: &Variable,
    item_ty: &ValueType,
) {
    let owner = enumerate_yield_owner(item_ty);
    for op in &mut graph.blocks[block].operations {
        let OpKind::FieldRead {
            base: read_base,
            field,
            ty,
            ..
        } = &mut op.kind
        else {
            continue;
        };
        if read_base != base {
            continue;
        }
        match field.name.as_str() {
            "__pos_0" => *ty = ValueType::Unsigned,
            "__pos_1" => *ty = item_ty.clone(),
            _ => continue,
        }
        field.owner_root = Some(owner.clone());
    }
}

/// Look up an `Enumerate::next` residual and, if its inner iterator is a
/// list `iter` op, return where the adapter was built.  Does not mutate;
/// the caller validates the diamond first.
pub(crate) fn enumerate_list_inner(
    graph: &FunctionGraph,
    edges: &BackEdges,
    next_target: &CallTarget,
    enum_var: &Variable,
) -> Result<Option<EnumerateSite>, String> {
    // The for-loop `next` is `Enumerate::next` when rustc names the
    // adapter impl, and `Iterator::next` when it trait-dispatches.  Both
    // wrap the same constructor; locate from the iterator value, not the
    // callee spelling.  A named `Enumerate::next` whose inner is not a
    // list `iter` still declines (the residual keeps exhaustion).
    let known_enumerate_next = is_enumerate_next_target(next_target);
    if !known_enumerate_next && !is_iterator_next_target(next_target) {
        return Ok(None);
    }
    match locate_enumerate_site(graph, edges, enum_var) {
        Ok(site) => Ok(Some(site)),
        Err(err) if known_enumerate_next => Err(err),
        Err(_) => Ok(None),
    }
}

/// A recognized `Map::collect` construction site.  Types are resolved
/// while the receiver `Map<I, F>` and destination `Vec<U>` are still
/// MIR `TyRef`s; the post-pass only needs the closure's inherent
/// `call_once` owner, or the function-item path when `F` is a `FnDef`,
/// and the inner-item / collected-element kinds.
#[derive(Clone)]
pub(crate) struct MapCollectSite {
    /// The `collect` call result (the `Vec`) — locates block A.
    pub result_var: Variable,
    /// The closure env ADT `name_path` — the `call_once` inherent-method owner.
    pub call_once_owner: String,
    /// Function-item callee (`FnDef`): the loop body calls this path
    /// directly (`FunctionReprBase.call`). Empty `call_once_owner` plus
    /// `None` here is a decline.
    pub fn_item_segments: Option<Vec<String>>,
    /// The function item is an ADT constructor (`classdesc.py`
    /// `ClassDesc.pycall` / `rclass.py` `InstanceRepr.new_instance`):
    /// the loop body builds this aggregate instead of calling it.
    pub fn_item_ctor: Option<crate::front::mir::AggregateShape>,
    /// `it.collect()` with no `map`: the loop body pushes the item itself.
    pub collects_items: bool,
    /// `I::Item` projected to a [`ValueType`] — the `next` element and the
    /// `(x,)` args-tuple payload the synthesized `call_once` writes.
    pub payload_ty: ValueType,
    /// Concrete class of a reference payload, matching
    /// `InstanceRepr._setup_repr` (`rclass.py`) on the synthesized
    /// `(x,)` tuple field.
    pub payload_class_root: Option<String>,
    /// `<X>` suffix for the closure `Args` tuple `(payload,)`.
    pub args_tuple_suffix: String,
    pub gc_mut_ref_root: Option<String>,
    /// `F::Output` / `Vec<U>` element kind — the `call_once` result and
    /// the `Vec::push` item.
    pub call_result_ty: ValueType,
    /// Element kind recorded beside the synthesized `next` so
    /// `front::iter_next` can pick the list vs range answer.
    pub inner_item_ty: ValueType,
    /// Item kind when `Vec<U>` is a one-word header. `None` keeps the GC
    /// list `vec::Vec::{new,push}`.
    pub rust_vec_kind: Option<majit_ir::rvec::VecItemKind>,
    /// Field of a one-word struct item. The `Vec` stores that word, not
    /// the instance.
    pub rust_vec_word_field: Option<(FieldDescriptor, ValueType)>,
    /// Header lltype of that `Vec<U>`. Its item follows the spelling of `U`
    /// (`rint.py` `unsigned_repr` is only the machine-word unsigned).
    /// `call_result_ty` is Unsigned for every unsigned width.
    pub rust_vec_header: Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType>,
}

/// A recognized `Iterator::any(it, f)` / `Iterator::all(it, f)`
/// construction site. Types are
/// resolved while the receiver iterator and the predicate closure are
/// still MIR `TyRef`s; the post-pass only needs the closure's inherent
/// `call_once` owner and the inner-item kind.
#[derive(Clone)]
pub(crate) struct IteratorAnySite {
    /// The `any` / `all` call result (the `bool`) — locates block A.
    pub result_var: Variable,
    /// The predicate value that ends the loop, which is then the result:
    /// `true` for `any`, `false` for `all`. An exhausted iterator gives
    /// the other value.
    pub stop_on: bool,
    /// The closure env ADT `name_path` — the `call_once` inherent-method owner.
    pub call_once_owner: String,
    /// `I::Item` projected to a [`ValueType`] — the `next` element and the
    /// `(x,)` args-tuple payload the synthesized `call_mut` writes.
    pub payload_ty: ValueType,
    /// Concrete class of a reference payload, matching
    /// `InstanceRepr._setup_repr` (`rclass.py`) on the synthesized
    /// `(x,)` tuple field.
    pub payload_class_root: Option<String>,
    /// `<X>` suffix for the closure `Args` tuple `(payload,)`.
    pub args_tuple_suffix: String,
    pub gc_mut_ref_root: Option<String>,
    /// Element kind recorded beside the synthesized `next` so
    /// `front::iter_next` can pick the list vs range answer.
    pub inner_item_ty: ValueType,
}

/// `Iterator::find` returns `Option<Item>`; `find_map` returns the
/// closure's `Option<B>`; `position` returns `Option<usize>`
/// (`rpython/annotator/unaryop.py` `SomeIterator.next`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IteratorFindKind {
    Find,
    FindMap,
    Position,
}

/// A recognized `Iterator::find(it, f)` / `find_map(it, f)` /
/// `position(it, f)` construction site. Dest is `Option`, not `bool` —
/// do not reuse [`IteratorAnySite`].
#[derive(Clone)]
pub(crate) struct IteratorFindSite {
    pub result_var: Variable,
    pub kind: IteratorFindKind,
    pub call_once_owner: String,
    pub payload_ty: ValueType,
    pub payload_class_root: Option<String>,
    pub args_tuple_suffix: String,
    pub gc_mut_ref_root: Option<String>,
    pub inner_item_ty: ValueType,
    pub option_owner: String,
    pub some_owner: String,
    pub dest_payload_ty: ValueType,
    /// Destination `Option` as a [`ValueType`]. `find_map`'s `call_mut`
    /// result is this type; `find` still calls with `Bool`.
    pub call_result_ty: ValueType,
    pub niche: bool,
    pub niche_null_cast: Option<(String, ValueType)>,
    /// Int-bank null of a niche dest (`option_niche_int_null`). The
    /// `find_map` Some-test feeds this to `push_niche_is_some`.
    pub int_null: Option<NicheIntNull>,
    pub payload_narrow_root: Option<String>,
}

/// Residual `Iterator::find` / `Iterator::find_map` / `Iterator::position`
/// whose callee identity is the core trait method or a `core::` Iterator
/// impl (`trait_default_call_segments`). A same-named user function stays
/// a call (`operation.py` `SimpleCall.eval` / `SPECIAL_CASES`).
pub(crate) fn is_iterator_find_or_position_target(target: &CallTarget) -> Option<IteratorFindKind> {
    match target {
        CallTarget::Method {
            name,
            receiver_root: Some(root),
            ..
        } => {
            let kind = iterator_find_kind(name)?;
            owner_root_is_core_iterator(root).then_some(kind)
        }
        CallTarget::FunctionPath {
            segments,
            resolved_path,
            ..
        } => {
            let resolved = resolved_path.as_ref();
            ["find", "find_map", "position"]
                .into_iter()
                .find_map(|leaf| {
                    function_path_is_core_iterator_method(segments, resolved, leaf)
                        .then_some(leaf)
                        .and_then(iterator_find_kind)
                })
        }
        _ => None,
    }
}

/// A recognized `Iterator::position(it, f)` construction site. Types are
/// resolved while the receiver iterator and the predicate closure are
/// still MIR `TyRef`s; the post-pass only needs the closure's inherent
/// `call_once` owner, the inner-item kind, and the `Option<usize>` owners.
#[derive(Clone)]
pub(crate) struct IteratorPositionSite {
    /// The `position` call result (the `Option<usize>`) — locates block A.
    pub result_var: Variable,
    /// The closure env ADT `name_path` — the `call_once` inherent-method owner.
    pub call_once_owner: String,
    /// `I::Item` projected to a [`ValueType`] — the `next` element and the
    /// `(x,)` args-tuple payload the synthesized `call_mut` writes.
    pub payload_ty: ValueType,
    /// Concrete class of a reference payload, matching
    /// `InstanceRepr._setup_repr` (`rclass.py`) on the synthesized
    /// `(x,)` tuple field.
    pub payload_class_root: Option<String>,
    /// `<X>` suffix for the closure `Args` tuple `(payload,)`.
    pub args_tuple_suffix: String,
    pub gc_mut_ref_root: Option<String>,
    /// Element kind recorded beside the synthesized `next` so
    /// `front::iter_next` can pick the list vs range answer.
    pub inner_item_ty: ValueType,
    /// The `Option` enum root `name_path` — the Some/None ctor owner.
    pub option_owner: String,
    /// The `Option::Some` variant `name_path` — the `__pos_0` payload owner.
    pub some_owner: String,
    /// `Option<usize>` payload kind (`Unsigned` / `Int`).
    pub index_ty: ValueType,
    /// Instance STRUCT of the built `Some`.
    pub some_vsid: Option<majit_ir::descr::StructId>,
    /// Instance STRUCT of the built `None`.
    pub none_vsid: Option<majit_ir::descr::StructId>,
}

/// `true` iff `path` names the `Map` adapter ADT
/// (`core::iter::adapters::map::Map`). Crate-stripped
/// `iter::adapters::map::Map` is the same ADT.
pub(crate) fn is_map_adapter_path(path: &str) -> bool {
    let stripped = majit_ir::descr::strip_generic_args(path);
    let segs: Vec<&str> = stripped
        .split("::")
        .map(seg_ident)
        .filter(|s| !s.is_empty())
        .collect();
    peel_core_std_crate(&segs) == MAP_ADAPTER_SEGS
}

fn is_map_adapter_ctor(owner_path: &[String], name: &str) -> bool {
    let joined = if owner_path.is_empty() {
        name.to_string()
    } else {
        format!("{}::{name}", owner_path.join("::"))
    };
    is_map_adapter_path(&joined)
}

/// Residual `Map::collect` / `Iterator::collect` / `FromIterator::from_iter`
/// whose callee identity is that core operation or `Vec::from_iter`.
/// The capture site still proves the receiver is `Map` and the dest is
/// `Vec`. rustc may spell `(0..n).map(f).collect()` as `from_iter`.
pub(crate) fn is_map_collect_target(target: &CallTarget) -> bool {
    match target {
        CallTarget::Method {
            name,
            receiver_root: Some(root),
            ..
        } => matches!(name.as_str(), "collect" | "from_iter") && owner_root_is_core_collect(root),
        CallTarget::FunctionPath {
            segments,
            resolved_path,
            ..
        } => is_core_collect_segments(segments, resolved_path.as_ref()),
        _ => false,
    }
}

/// Residual `Iterator::any` / `slice::iter::Iter::any` whose callee
/// identity is the core trait method or a `core::` Iterator impl
/// (`trait_default_call_segments`). `["slice","iter","Iter","any"]` is
/// that crate-stripped spelling.
pub(crate) fn is_iterator_any_target(target: &CallTarget) -> bool {
    is_iterator_predicate_target(target, "any")
}

/// [`is_iterator_any_target`] for `Iterator::all`.
pub(crate) fn is_iterator_all_target(target: &CallTarget) -> bool {
    is_iterator_predicate_target(target, "all")
}

fn is_iterator_predicate_target(target: &CallTarget, leaf: &str) -> bool {
    match target {
        CallTarget::Method {
            name,
            receiver_root: Some(root),
            ..
        } => name == leaf && owner_root_is_core_iterator(root),
        CallTarget::FunctionPath {
            segments,
            resolved_path,
            ..
        } => function_path_is_core_iterator_method(segments, resolved_path.as_ref(), leaf),
        _ => false,
    }
}

/// Residual `Iterator::skip` / `slice::iter::IterMut::skip` whose callee
/// identity is the core trait method or a `core::` Iterator impl
/// (`trait_default_call_segments`). `["slice","iter","IterMut","skip"]` is
/// that crate-stripped spelling.
pub(crate) fn is_iterator_skip_target(target: &CallTarget) -> bool {
    match target {
        CallTarget::Method {
            name,
            receiver_root: Some(root),
            ..
        } => name == "skip" && owner_root_is_core_iterator(root),
        CallTarget::FunctionPath {
            segments,
            resolved_path,
            ..
        } => function_path_is_core_iterator_method(segments, resolved_path.as_ref(), "skip"),
        _ => false,
    }
}

/// `core::iter::traits::iterator::Iterator`, crate-stripped or with the
/// `core`/`std` prefix `name_path` keeps.
const ITERATOR_TRAIT_SEGS: &[&str] = &["iter", "traits", "iterator", "Iterator"];
/// `core::iter::traits::collect::FromIterator`, crate-stripped or with
/// the `core`/`std` prefix `name_path` keeps.
const FROMITERATOR_TRAIT_SEGS: &[&str] = &["iter", "traits", "collect", "FromIterator"];
/// `core::iter::adapters::map::Map`, crate-stripped or with the
/// `core`/`std` prefix `name_path` keeps.
const MAP_ADAPTER_SEGS: &[&str] = &["iter", "adapters", "map", "Map"];

fn peel_core_std_crate<'a, 'b>(segs: &'a [&'b str]) -> &'a [&'b str] {
    match segs.first().copied() {
        Some("core" | "std") => segs.get(1..).unwrap_or(&[]),
        _ => segs,
    }
}

fn iterator_find_kind(name: &str) -> Option<IteratorFindKind> {
    match name {
        "find" => Some(IteratorFindKind::Find),
        "find_map" => Some(IteratorFindKind::FindMap),
        "position" => Some(IteratorFindKind::Position),
        _ => None,
    }
}

fn seg_ident(s: &str) -> &str {
    s.split('<').next().unwrap_or(s)
}

fn is_core_trait_owner_segs(owner: &[&str], trait_segs: &[&str]) -> bool {
    peel_core_std_crate(owner) == trait_segs
}

fn is_iterator_trait_owner_segs(owner: &[&str]) -> bool {
    is_core_trait_owner_segs(owner, ITERATOR_TRAIT_SEGS)
}

fn is_from_iterator_trait_owner_segs(owner: &[&str]) -> bool {
    is_core_trait_owner_segs(owner, FROMITERATOR_TRAIT_SEGS)
}

/// Trait-impl identity for a `core`/`std` trait path (`trait_segs`).
/// Generic args on the trait are ignored.
fn is_core_trait_impl_identity(segment: &str, trait_segs: &[&str]) -> bool {
    let Some(inner) = segment
        .strip_prefix("<impl ")
        .and_then(|s| s.strip_suffix('>'))
    else {
        return false;
    };
    let trait_name = inner.split_once('<').map(|(head, _)| head).unwrap_or(inner);
    let segs: Vec<&str> = trait_name.split("::").filter(|s| !s.is_empty()).collect();
    is_core_trait_owner_segs(&segs, trait_segs)
}

/// Trait-impl identity for `core::iter::traits::iterator::Iterator`.
fn is_core_iterator_trait_impl_identity(segment: &str) -> bool {
    is_core_trait_impl_identity(segment, ITERATOR_TRAIT_SEGS)
}

/// Concrete `core::` Iterator impl owner (`slice::iter::Iter`,
/// `iter::{adapters,sources,range}::…`, exclusive Range, …),
/// crate-stripped or with a `core`/`std` prefix, or `Wtf8CodePoints`,
/// which overrides none of the adapter methods.
fn is_core_iterator_impl_owner_segs(owner: &[&str]) -> bool {
    let idents: Vec<&str> = owner
        .iter()
        .copied()
        .map(seg_ident)
        .filter(|s| !s.is_empty())
        .collect();
    let rest = peel_core_std_crate(&idents);
    match rest {
        ["slice", "iter", last] if matches!(*last, "Iter" | "IterMut" | "Iterator") => true,
        ["iter", "adapters" | "sources" | "range", ..] => true,
        ["option", "iter", ..] => true,
        ["ops", "range", ..] => true,
        ["array", "iter", ..] => true,
        ["result", "iter", ..] => true,
        ["str", "iter", ..] => true,
        ["Wtf8CodePoints"] | ["rustpython_wtf8", "Wtf8CodePoints"] => true,
        _ => false,
    }
}

fn owner_root_is_core_iterator(root: &str) -> bool {
    let stripped = majit_ir::descr::strip_generic_args(root);
    let segs: Vec<&str> = stripped.split("::").filter(|s| !s.is_empty()).collect();
    is_iterator_trait_owner_segs(&segs) || is_core_iterator_impl_owner_segs(&segs)
}

fn is_vec_from_iter_owner(owner: &[&str]) -> bool {
    let idents: Vec<&str> = owner
        .iter()
        .copied()
        .map(seg_ident)
        .filter(|s| !s.is_empty())
        .collect();
    matches!(idents.as_slice(), ["vec", "Vec"] | ["alloc", "vec", "Vec"])
}

fn owner_root_is_core_collect(root: &str) -> bool {
    if owner_root_is_core_iterator(root) {
        return true;
    }
    let stripped = majit_ir::descr::strip_generic_args(root);
    let segs: Vec<&str> = stripped.split("::").filter(|s| !s.is_empty()).collect();
    is_from_iterator_trait_owner_segs(&segs) || is_vec_from_iter_owner(&segs)
}

/// FunctionPath identity of `Iterator::{leaf}`: the trait method, a
/// crate-stripped / full `core::` impl (`trait_default_call_segments`),
/// or the trait-impl identity spelling Charon records.
fn is_core_iterator_method_segments(segments: &[String], leaf: &str) -> bool {
    if segments
        .last()
        .is_none_or(|s| crate::front::clause_spec::template_callable_leaf(s) != leaf)
    {
        return false;
    }
    if segments
        .iter()
        .filter(|s| crate::front::mir::is_trait_impl_identity_segment(s))
        .any(|s| !is_core_iterator_trait_impl_identity(s))
    {
        return false;
    }
    let segs = crate::front::mir::path_without_impl_identity(segments);
    if segs
        .last()
        .is_none_or(|s| crate::front::clause_spec::template_callable_leaf(s) != leaf)
    {
        return false;
    }
    let owner = &segs[..segs.len() - 1];
    is_iterator_trait_owner_segs(owner) || is_core_iterator_impl_owner_segs(owner)
}

/// Harvest `segments` are `trait_default_call_segments` display spelling.
/// `resolved_path` is the callable (`operation.py` `SimpleCall.eval` /
/// `SPECIAL_CASES`). When present and fully named, only that callable is
/// consulted. Charon's `FUN_DECL_IDENT` may stamp a `"<Impl>"` template
/// that does not name the impl's trait; that unresolved template falls
/// back to harvest.
fn function_path_callable_or_harvest(
    segments: &[String],
    resolved_path: Option<&crate::parse::CallPath>,
    pred: impl Fn(&[String]) -> bool,
) -> bool {
    let segs = match resolved_path {
        Some(path) if path.segments.iter().any(|s| s == "<Impl>") => segments,
        Some(path) => path.segments.as_slice(),
        None => segments,
    };
    pred(segs)
}

/// `Iterator::{leaf}` identity on a FunctionPath. When `resolved_path` is
/// present and fully named, its segments (crate prefix peeled, impl-identity
/// stripped by `is_core_iterator_method_segments`) are the callable; harvest
/// is not consulted. Charon `FUN_DECL_IDENT` may stamp a `"<Impl>"` template
/// that this predicate rejects; that unresolved template falls back to
/// harvest. `resolved_path == None` uses harvest only.
fn function_path_is_core_iterator_method(
    segments: &[String],
    resolved_path: Option<&crate::parse::CallPath>,
    leaf: &str,
) -> bool {
    function_path_callable_or_harvest(segments, resolved_path, |segs| {
        is_core_iterator_method_segments(segs, leaf)
    })
}

fn is_core_from_iter_segments(segments: &[String]) -> bool {
    if segments
        .last()
        .is_none_or(|s| crate::front::clause_spec::template_callable_leaf(s) != "from_iter")
    {
        return false;
    }
    if segments
        .iter()
        .filter(|s| crate::front::mir::is_trait_impl_identity_segment(s))
        .any(|s| !is_core_trait_impl_identity(s, FROMITERATOR_TRAIT_SEGS))
    {
        return false;
    }
    let segs = crate::front::mir::path_without_impl_identity(segments);
    let Some((_, owner)) = segs.split_last() else {
        return false;
    };
    is_from_iterator_trait_owner_segs(owner) || is_vec_from_iter_owner(owner)
}

fn is_core_collect_segments(
    segments: &[String],
    resolved_path: Option<&crate::parse::CallPath>,
) -> bool {
    function_path_is_core_iterator_method(segments, resolved_path, "collect")
        || function_path_is_core_iterator_method(segments, resolved_path, "from_iter")
        || function_path_callable_or_harvest(segments, resolved_path, is_core_from_iter_segments)
}

/// `Iterator::skip(it, n)` rewrites only when `it` originates from a
/// slice/list iterator constructor (`is_concrete_iter_constructor` /
/// `originates_from_iter_op` / `ll_listiter`, the same predicate the
/// `for`-desugar uses for `rlist.py` `ListIteratorRepr`). For such a
/// source, advancing at construction is observably identical to
/// `W_ISlice`'s deferred `_ignore_items` (`interp_itertools.py`
/// `W_ISlice.__init__` / `next_w` / `_ignore_items`): Rust's `&mut`/`&`
/// borrow held by `Iter`/`IterMut` forbids mutating the slice before the
/// first `next`, and the list iterator's `next` (`rlist.py` `ll_listnext`)
/// has no side effect. The rewrite always runs the n-step `next` loop at
/// the skip site (stopping at exhaustion) and makes the adapter
/// `same_as(it)`. Any other source stays the residual `Iterator::skip`
/// call.
///
/// The n-step body is `ListIteratorRepr.rtype_next` / `ll_listnext`
/// (`[__iter_next]` LastException, `stopiteration_exitcase`): exhaustion
/// is terminal (`W_ISlice._ignore_items` / `iterable = None`). Ops after
/// the skip call stay on `done` with `same_as(it)`, the same continuation
/// `Map::collect` / `Iterator::any` put on `done` (`reproduce_exit_args`).
/// A for-loop's back edge is the original continuation target and stays
/// a join.
pub(crate) fn rewrite_iterator_skip_calls(graph: &mut FunctionGraph) -> usize {
    let mut rewritten = 0;
    let mut declined: Vec<Variable> = Vec::new();
    loop {
        let site = graph.blocks.iter().find_map(|block| {
            block.operations.iter().enumerate().find_map(|(oi, op)| {
                let OpKind::Call { target, args, .. } = &op.kind else {
                    return None;
                };
                if !is_iterator_skip_target(target) || args.len() != 2 {
                    return None;
                }
                let result = op.result.clone()?;
                if declined.iter().any(|d| d == &result) {
                    return None;
                }
                let it = args[0].clone().into_variable();
                let n = args[1].clone().into_variable();
                Some((block.id, oi, result, it, n))
            })
        });
        let Some((block, oi, result, it, n)) = site else {
            break;
        };
        let last = graph.block(block).operations.len() == oi + 1;
        if last
            && matches!(
                graph.block(block).exitswitch,
                Some(ExitSwitch::LastException)
            )
        {
            declined.push(result);
            continue;
        }
        if !var_in_block_scope(graph, block.0, &it) || !var_in_block_scope(graph, block.0, &n) {
            declined.push(result);
            continue;
        }
        if !originates_from_iter_op(graph, &it) {
            declined.push(result);
            continue;
        }
        rewrite_one_iterator_skip(graph, block, oi, result, it, n);
        rewritten += 1;
    }
    rewritten
}

/// n-step `ll_listnext` loop at the skip site, then `same_as(it)` as the
/// adapter. Exhaustion during skip is terminal (`W_ISlice._ignore_items` /
/// `iterable = None`). Continuation ops stay on `done`.
fn rewrite_one_iterator_skip(
    graph: &mut FunctionGraph,
    block: BlockId,
    oi: usize,
    result: Variable,
    it: Variable,
    n: Variable,
) {
    let after_ops = graph.block(block).operations[oi + 1..].to_vec();
    let saved_exits = graph.block(block).exits.clone();
    let saved_switch = graph.block(block).exitswitch.clone();
    graph.block_mut(block).operations.truncate(oi + 1);
    graph.block_mut(block).operations.pop();

    let produced: std::collections::HashSet<Variable> = after_ops
        .iter()
        .filter_map(|op| op.result.clone())
        .collect();
    let mut extras: Vec<Variable> = Vec::new();
    let mut n_live = false;
    let consider = |v: &Variable, extras: &mut Vec<Variable>, n_live: &mut bool| {
        if v == &n {
            *n_live = true;
        }
        if v == &result || v == &it || v == &n || produced.contains(v) || extras.contains(v) {
            return;
        }
        extras.push(v.clone());
    };
    for op in &after_ops {
        for v in op_operand_vars(&op.kind) {
            consider(&v, &mut extras, &mut n_live);
        }
    }
    for exit in &saved_exits {
        for arg in &exit.args {
            if let LinkArg::Value(v) = arg {
                consider(v, &mut extras, &mut n_live);
            }
        }
        if let Some(LinkArg::Value(v)) = &exit.last_exception {
            consider(v, &mut extras, &mut n_live);
        }
        if let Some(LinkArg::Value(v)) = &exit.last_exc_value {
            consider(v, &mut extras, &mut n_live);
        }
    }

    let i0 = graph.alloc_value_var();
    graph.block_mut(block).operations.push(SpaceOperation {
        result: Some(i0.clone()),
        kind: OpKind::ConstInt(0),
    });

    let header_len = 3 + extras.len();
    let (header, header_ins) = graph.create_block_with_arg_vars(header_len);
    let (body, body_ins) = graph.create_block_with_arg_vars(header_len);
    let done_len = 1 + extras.len() + usize::from(n_live);
    let (done, done_ins) = graph.create_block_with_arg_vars(done_len);

    let mut prefix_goto = vec![it.clone(), n.clone(), i0];
    prefix_goto.extend(extras.iter().cloned());
    graph.set_goto(block, header, prefix_goto);

    let h_it = header_ins[0].clone();
    let h_n = header_ins[1].clone();
    let h_i = header_ins[2].clone();
    let h_extras = header_ins[3..].to_vec();
    let lt = graph.alloc_value_var();
    graph.block_mut(header).operations.push(SpaceOperation {
        result: Some(lt.clone()),
        kind: OpKind::BinOp {
            op: "lt".to_string(),
            lhs: h_i.clone(),
            rhs: h_n.clone(),
            result_ty: ValueType::Int,
        },
    });
    let mut body_args = vec![h_it.clone(), h_n.clone(), h_i.clone()];
    body_args.extend(h_extras.iter().cloned());
    let mut done_from_header = vec![h_it.clone()];
    done_from_header.extend(h_extras.iter().cloned());
    if n_live {
        done_from_header.push(h_n.clone());
    }
    graph.set_branch(header, lt, body, body_args, done, done_from_header);

    let b_it = body_ins[0].clone();
    let b_n = body_ins[1].clone();
    let b_i = body_ins[2].clone();
    let b_extras = body_ins[3..].to_vec();
    let one = graph.alloc_value_var();
    graph.block_mut(body).operations.push(SpaceOperation {
        result: Some(one.clone()),
        kind: OpKind::ConstInt(1),
    });
    let i_next = graph.alloc_value_var();
    graph.block_mut(body).operations.push(SpaceOperation {
        result: Some(i_next.clone()),
        kind: OpKind::BinOp {
            op: "add".to_string(),
            lhs: b_i,
            rhs: one,
            result_ty: ValueType::Int,
        },
    });
    // Unused: `ll_listnext` yields the item; `_ignore_items` discards it.
    // `ListIteratorRepr.rtype_next` types the result from the iterator
    // repr (`rlist.py`), so this `result_ty` is the GC-element spelling
    // the unused value carries until dead-code drop.
    let item = graph.alloc_value_var();
    graph.block_mut(body).operations.push(SpaceOperation {
        result: Some(item),
        kind: OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: next_op_segments(),
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: crate::model::call_args(vec![b_it.clone()]),
            result_ty: ValueType::Ref(None),
        },
    });
    let mut header_from_body = vec![b_it.clone(), b_n.clone(), i_next];
    header_from_body.extend(b_extras.iter().cloned());
    let mut done_from_body = vec![b_it.clone()];
    done_from_body.extend(b_extras.iter().cloned());
    if n_live {
        done_from_body.push(b_n.clone());
    }
    let catch_exitcase = stopiteration_exitcase();
    let last_exception =
        crate::model::last_exception_for_exitcase(&catch_exitcase, || graph.alloc_value_var());
    let stop_evalue = graph.alloc_value_var();
    let mut stopiter_link = Link::new_mixed(
        done_from_body.into_iter().map(LinkArg::Value).collect(),
        done,
        Some(catch_exitcase),
    )
    .with_llexitcase_from_exitcase();
    stopiter_link.last_exception = Some(last_exception);
    stopiter_link.last_exc_value = Some(LinkArg::Value(stop_evalue));
    graph.set_control_flow_metadata(
        body,
        Some(ExitSwitch::LastException),
        vec![
            Link::new_mixed(
                header_from_body.into_iter().map(LinkArg::Value).collect(),
                header,
                None,
            ),
            stopiter_link,
        ],
    );

    let d_it = done_ins[0].clone();
    let d_extras = done_ins[1..1 + extras.len()].to_vec();
    let d_n = n_live.then(|| done_ins.last().cloned().expect("n is live on done"));
    graph.block_mut(done).operations.push(SpaceOperation {
        result: Some(result.clone()),
        kind: OpKind::UnaryOp {
            op: "same_as".to_string(),
            operand: d_it.clone(),
            result_ty: ValueType::Ref(None),
        },
    });
    let remap = |var: &Variable| -> Variable {
        if var == &result {
            result.clone()
        } else if var == &it {
            d_it.clone()
        } else if var == &n {
            d_n.clone().expect("n is live on done")
        } else if let Some(idx) = extras.iter().position(|e| e == var) {
            d_extras[idx].clone()
        } else {
            var.clone()
        }
    };
    let moved_ops: Vec<SpaceOperation> = after_ops
        .iter()
        .map(|op| SpaceOperation {
            result: op.result.clone(),
            kind: crate::inline::remap_op_kind(&op.kind, &remap),
        })
        .collect();
    graph.block_mut(done).operations.extend(moved_ops);
    let mut moved_exits = saved_exits;
    for exit in &mut moved_exits {
        for arg in &mut exit.args {
            if let LinkArg::Value(var) = arg {
                *var = remap(var);
            }
        }
        if let Some(LinkArg::Value(var)) = &mut exit.last_exception {
            *var = remap(var);
        }
        if let Some(LinkArg::Value(var)) = &mut exit.last_exc_value {
            *var = remap(var);
        }
    }
    let moved_switch = saved_switch.map(|switch| match switch {
        ExitSwitch::Value(var) => ExitSwitch::Value(remap(&var)),
        ExitSwitch::LastException => ExitSwitch::LastException,
        ExitSwitch::Fused { opname, args } => ExitSwitch::Fused {
            opname,
            args: args.into_iter().map(|var| remap(&var)).collect(),
        },
    });
    graph.set_control_flow_metadata(done, moved_switch, moved_exits);
}

/// Residual `Iterator::map` whose callee identity is the core trait
/// method or a `core::` Iterator impl, or the `Map` adapter ADT
/// constructor. A same-named user function stays a call
/// (`operation.py` `SimpleCall.eval` / `SPECIAL_CASES`).
pub(crate) fn is_map_ctor_target(target: &CallTarget) -> bool {
    match target {
        CallTarget::Method {
            name,
            receiver_root: Some(root),
            ..
        } => name == "map" && owner_root_is_core_iterator(root),
        CallTarget::FunctionPath {
            segments,
            resolved_path,
            ..
        } => function_path_is_core_iterator_method(segments, resolved_path.as_ref(), "map"),
        CallTarget::SyntheticTransparentCtor {
            name, owner_path, ..
        } => is_map_adapter_ctor(owner_path, name),
        _ => false,
    }
}

fn originates_from_range_ctor(graph: &FunctionGraph, var: &Variable) -> bool {
    walk_back_to_source(graph, var, |op| match &op.kind {
        OpKind::Call {
            target:
                CallTarget::SyntheticTransparentCtor {
                    name, owner_path, ..
                },
            ..
        } if range_ctor_name(name)
            || owner_path.last().is_some_and(|leaf| range_ctor_name(leaf)) =>
        {
            Some(())
        }
        _ => None,
    })
    .is_some()
}

/// `Range` / `Range<usize>` — the aggregate capture in `front::mir` records
/// exclusive int ranges after stripping the per-instantiation suffix, and
/// this walk must see the same ctor or `map(it, f).collect()` leaves
/// `ops::range::Range::map` as an unregistered FunctionPath.
fn range_ctor_name(name: &str) -> bool {
    majit_ir::descr::class_root_leaf(name).split('<').next() == Some("Range")
}

fn inner_is_list_or_range(graph: &FunctionGraph, inner: &Variable) -> bool {
    originates_from_iter_op(graph, inner) || originates_from_range_ctor(graph, inner)
}

fn unique_predecessor(graph: &FunctionGraph, block: usize) -> Result<usize, String> {
    let mut found = None;
    for (i, b) in graph.blocks.iter().enumerate() {
        for link in &b.exits {
            if link.target.0 == block {
                if found.is_some() {
                    return Err(format!(
                        "{}: collect block {block} has multiple predecessors",
                        graph.name
                    ));
                }
                found = Some(i);
            }
        }
    }
    found.ok_or_else(|| format!("{}: collect block {block} has no predecessor", graph.name))
}

fn producer_in_block<'a>(
    graph: &'a FunctionGraph,
    block: usize,
    var: &Variable,
) -> Option<(usize, &'a SpaceOperation)> {
    graph.blocks[block]
        .operations
        .iter()
        .enumerate()
        .find(|(_, op)| op.result.as_ref() == Some(var))
}

struct MapCtor {
    block: usize,
    op_idx: usize,
    inner: Variable,
    env: Variable,
    mapped: Variable,
    aggregate: bool,
}

fn map_ctor_from_op(op: &SpaceOperation, op_idx: usize, block: usize) -> Option<MapCtor> {
    let OpKind::Call { target, args, .. } = &op.kind else {
        return None;
    };
    if !is_map_ctor_target(target) {
        return None;
    }
    if args.len() == 2 {
        Some(MapCtor {
            block,
            op_idx,
            inner: args[0].clone().into_variable(),
            env: args[1].clone().into_variable(),
            mapped: op.result.clone()?,
            aggregate: false,
        })
    } else if matches!(target, CallTarget::SyntheticTransparentCtor { .. }) {
        Some(MapCtor {
            block,
            op_idx,
            inner: Variable::new(),
            env: Variable::new(),
            mapped: op.result.clone()?,
            aggregate: true,
        })
    } else {
        None
    }
}

fn locate_map_ctor(
    graph: &FunctionGraph,
    collect_block: usize,
    mapped: &Variable,
) -> Result<MapCtor, String> {
    let name = graph.name.clone();
    if let Some((idx, op)) = producer_in_block(graph, collect_block, mapped)
        && let Some(mut ctor) = map_ctor_from_op(op, idx, collect_block)
    {
        if ctor.aggregate {
            ctor.inner = field_write_value(graph, &ctor.mapped, &["iter", "__pos_0"])
                .ok_or_else(|| format!("{name}: Map aggregate has no iter field write"))?;
            ctor.env = field_write_value(graph, &ctor.mapped, &["f", "__pos_1"])
                .ok_or_else(|| format!("{name}: Map aggregate has no closure field write"))?;
        }
        return Ok(ctor);
    }
    let m = unique_predecessor(graph, collect_block)?;
    let mapped_m = back_substitute(graph, &[(m, collect_block)], mapped, &name)?;
    let (idx, op) = producer_in_block(graph, m, &mapped_m).ok_or_else(|| {
        format!("{name}: Map adapter has no constructor in the collect predecessor")
    })?;
    let mut ctor = map_ctor_from_op(op, idx, m)
        .ok_or_else(|| format!("{name}: collect argument does not originate from map(it, f)"))?;
    if ctor.aggregate {
        ctor.inner = field_write_value(graph, &ctor.mapped, &["iter", "__pos_0"])
            .ok_or_else(|| format!("{name}: Map aggregate has no iter field write"))?;
        ctor.env = field_write_value(graph, &ctor.mapped, &["f", "__pos_1"])
            .ok_or_else(|| format!("{name}: Map aggregate has no closure field write"))?;
    }
    Ok(ctor)
}

fn var_in_block_scope(graph: &FunctionGraph, block: usize, var: &Variable) -> bool {
    graph.blocks[block].inputargs.iter().any(|v| v == var)
        || graph.blocks[block]
            .operations
            .iter()
            .any(|op| op.result.as_ref() == Some(var))
}

fn vec_helper_target(op: majit_ir::rvec::VecOp, kind: majit_ir::rvec::VecItemKind) -> CallTarget {
    CallTarget::function_path(majit_ir::rvec::vec_helper_path(op, kind).split("::"))
}

/// Stamp `rust_vec_lltype` on the synthesized collect accumulator.
///
/// `newrustvec_item_lltype` reads this header (`lltype.py` `malloc`).
/// The item spelling is the Vec's real item: `usize` / `u64` are
/// `r_uint` (`rint.py` `unsigned_repr`); a narrower unsigned stays
/// signed in the header, matching every other `Vec<T>` of that item.
fn stamp_collect_rust_vec(var: &Variable, site: &MapCollectSite) {
    if site.rust_vec_kind.is_none() || var.has_concretetype() {
        return;
    }
    if let Some(header) = site.result_var.concretetype()
        && crate::translator::rtyper::rrustvec::rust_vec_item_kind(&header).is_some()
    {
        var.set_concretetype(Some(header));
        return;
    }
    var.set_concretetype(site.rust_vec_header.clone());
}

fn vec_new_call(result: Variable, kind: Option<majit_ir::rvec::VecItemKind>) -> SpaceOperation {
    let (target, result_ty) = match kind {
        Some(kind) => (
            vec_helper_target(majit_ir::rvec::VecOp::NewEmpty, kind),
            ValueType::Int,
        ),
        None => (
            CallTarget::function_path(["vec", "Vec", "new"]),
            ValueType::Ref(None),
        ),
    };
    SpaceOperation {
        result: Some(result),
        kind: OpKind::Call {
            target,
            args: Vec::new(),
            result_ty,
        },
    }
}

/// `FnMut::call_mut(&mut env, (payload,))`. The receiver is a `same_as`
/// reborrow of the loop-carried env, so the iteration does not consume it.
fn emit_call_mut(
    graph: &mut FunctionGraph,
    block: BlockId,
    env: Variable,
    arg: Option<crate::front::result_exc::ClosureArgsItem>,
    call_owner: &str,
    result_ty: ValueType,
    args_tuple_suffix: &str,
) -> Result<Variable, String> {
    if let Some(item) = arg.as_ref()
        && let Some(root) = item.gc_mut_ref_root.as_ref()
        && item.value_ty != ValueType::Ref(Some(root.clone()))
    {
        return Err(
            "synthetic FnMut Args rewrites may only forward an existing MutRef cell".to_string(),
        );
    }
    let env_borrow = graph.alloc_value_var();
    graph.block_mut(block).operations.push(SpaceOperation {
        result: Some(env_borrow.clone()),
        kind: OpKind::UnaryOp {
            op: "same_as".to_string(),
            operand: env,
            result_ty: ValueType::Ref(None),
        },
    });
    let tuple_owner = if arg.is_some() {
        format!("Tuple{args_tuple_suffix}")
    } else {
        "Tuple".to_string()
    };
    let args_tuple = graph.alloc_value_var();
    graph.block_mut(block).operations.push(SpaceOperation {
        result: Some(args_tuple.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor(&tuple_owner),
            args: Vec::new(),
            result_ty: ValueType::Ref(Some(tuple_owner.clone())),
        },
    });
    if let Some(item) = arg.filter(|_| majit_ir::descr::is_shaped_tuple_name(&tuple_owner)) {
        let value = if item.gc_mut_ref_root.is_some() {
            item.value
        } else {
            emit_narrow(graph, block, item.value, &item.class_root)
        };
        graph.block_mut(block).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::FieldWrite {
                base: args_tuple.clone(),
                field: FieldDescriptor {
                    name: "__pos_0".to_string(),
                    owner_root: Some(tuple_owner.clone()),
                    owner_id: None,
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
                value: LinkArg::Value(value),
                ty: item.value_ty,
            },
        });
    }
    let call_result = graph.alloc_value_var();
    graph.block_mut(block).operations.push(SpaceOperation {
        result: Some(call_result.clone()),
        kind: OpKind::Call {
            target: CallTarget::method("call_mut", Some(call_owner.to_string())),
            args: crate::model::call_args(vec![env_borrow, args_tuple]),
            result_ty,
        },
    });
    Ok(call_result)
}

fn vec_push_call(
    result: Variable,
    out: Variable,
    item: Variable,
    kind: Option<majit_ir::rvec::VecItemKind>,
) -> SpaceOperation {
    let target = match kind {
        Some(kind) => vec_helper_target(majit_ir::rvec::VecOp::Append, kind),
        None => CallTarget::function_path(["vec", "Vec", "push"]),
    };
    SpaceOperation {
        result: Some(result),
        kind: OpKind::Call {
            target,
            args: crate::model::call_args(vec![out, item]),
            result_ty: ValueType::Void,
        },
    }
}

/// Rewrite every recorded `map(it, f).collect()` into
/// `out = <empty vec>(); loop { next(it) -> Some(x) => push(out, f(x)); None => break }`,
/// and `it.collect()` into the same loop with `push(out, x)`.
/// A one-word `Vec<U>` allocates with `ll_vec_newemptylist_*` and pushes
/// with `ll_vec_append_*`; every other element stays `vec::Vec::{new,push}`.
/// The synthesized `next` is returned so `front::range_iter` then
/// `front::iter_next` can fold it.  Fail-safe: a structural mismatch
/// leaves the residual `collect` (census Skip).
pub(crate) fn rewire_map_collect_sites(
    graph: &mut FunctionGraph,
    sites: &[MapCollectSite],
) -> Vec<(Variable, ValueType)> {
    let mut next_results = Vec::new();
    for site in sites {
        if site.call_once_owner.is_empty()
            && site.fn_item_segments.is_none()
            && site.fn_item_ctor.is_none()
            && !site.collects_items
        {
            continue;
        }
        match rewire_one_map_collect_site(graph, site) {
            Ok(next_opt) => next_results.push((next_opt, site.inner_item_ty.clone())),
            Err(decline) => {
                crate::decline::record_reason(
                    crate::decline::gate::ITER_ADAPTER,
                    "map-collect-site-declined",
                    &decline,
                    &graph.name,
                );
            }
        }
    }
    next_results
}

fn rewire_one_map_collect_site(
    graph: &mut FunctionGraph,
    site: &MapCollectSite,
) -> Result<Variable, String> {
    let name = graph.name.clone();
    let a = graph
        .blocks
        .iter()
        .position(|b| {
            b.operations
                .iter()
                .any(|op| op.result.as_ref() == Some(&site.result_var))
        })
        .ok_or_else(|| format!("{name}: Map::collect result var has no producer block"))?;
    let ci = graph.blocks[a]
        .operations
        .iter()
        .position(|op| op.result.as_ref() == Some(&site.result_var))
        .ok_or_else(|| format!("{name}: Map::collect call op not found in block {a}"))?;
    let ops_len = graph.blocks[a].operations.len();
    let (flow_result, _remove_upto) = if ci + 1 == ops_len {
        (site.result_var.clone(), ci)
    } else if ci + 2 == ops_len
        && crate::model::cast_instance_of(
            &graph.blocks[a].operations[ci + 1].kind,
            &site.result_var,
        )
        .is_some()
    {
        let narrowed = graph.blocks[a].operations[ci + 1]
            .result
            .clone()
            .ok_or_else(|| format!("{name}: Map::collect recast has no result"))?;
        (narrowed, ci + 1)
    } else {
        return Err(format!(
            "{name}: Map::collect call is not the last op of block {a}"
        ));
    };
    let mapped = match &graph.blocks[a].operations[ci].kind {
        OpKind::Call { args, .. } if args.len() == 1 => args[0].clone().into_variable(),
        other => {
            return Err(format!(
                "{name}: Map::collect producer op is not a 1-arg call: {other:?}"
            ));
        }
    };
    let [exit] = graph.blocks[a].exits.as_slice() else {
        return Err(format!(
            "{name}: Map::collect call block {a} does not have a single exit"
        ));
    };
    if exit.exitcase.is_some() || exit.last_exception.is_some() || exit.last_exc_value.is_some() {
        return Err(format!(
            "{name}: Map::collect call block {a} exit is not a plain goto"
        ));
    }
    let saved_exit = exit.clone();
    let b_target = saved_exit.target;
    let ctor = if site.collects_items {
        None
    } else {
        Some(locate_map_ctor(graph, a, &mapped)?)
    };
    let inner = ctor
        .as_ref()
        .map_or_else(|| mapped.clone(), |ctor| ctor.inner.clone());
    let env = ctor.as_ref().map(|ctor| ctor.env.clone());
    if !inner_is_list_or_range(graph, &inner) {
        return Err(format!(
            "{name}: Map inner iterator is neither a list iter nor an exclusive Range"
        ));
    }
    let emit_block = ctor.as_ref().map_or(a, |ctor| ctor.block);
    if !var_in_block_scope(graph, emit_block, &inner)
        || env
            .as_ref()
            .is_some_and(|env| !var_in_block_scope(graph, emit_block, env))
    {
        return Err(format!(
            "{name}: map(it, f) operands are not in scope at the constructor"
        ));
    }
    let mut carried: Vec<Variable> = Vec::new();
    for arg in &saved_exit.args {
        if let LinkArg::Value(v) = arg
            && *v != flow_result
            && !carried.contains(v)
        {
            carried.push(v.clone());
        }
    }
    let mut carried_at_emit: Vec<Variable> = Vec::new();
    if emit_block == a {
        carried_at_emit = carried.clone();
    } else {
        for v in &carried {
            // Keep a 1:1 slot with `carried` so `reproduce_exit_args` can
            // index `done` inputs by the same position.  Two A-scope
            // values may back-substitute to one M-scope var; collapsing
            // them here made `map_source` index past `done_inputs`.
            carried_at_emit.push(back_substitute(graph, &[(emit_block, a)], v, &name)?);
        }
    }
    for v in &carried_at_emit {
        if !var_in_block_scope(graph, emit_block, v) {
            return Err(format!(
                "{name}: collect continuation value is not in scope at the map constructor"
            ));
        }
    }
    // The constructor block's exit is redirected at the loop header and
    // block A is left with no predecessor, so any op in A before `collect`
    // would never run. A may hold only the collect call and the trailing
    // recast of its result already accepted above.
    if emit_block != a && ci != 0 {
        return Err(format!(
            "{name}: Map::collect block {a} is orphaned when the constructor \
             lives in block {emit_block}; an earlier op would not run"
        ));
    }

    // All structural validation passed; mutate the graph.

    if let Some(ctor) = &ctor {
        if ctor.aggregate {
            graph.blocks[emit_block].operations.retain(|op| {
                !matches!(
                    &op.kind,
                    OpKind::FieldWrite { base, .. } if *base == ctor.mapped
                )
            });
        }
        let ctor_idx = graph.blocks[emit_block]
            .operations
            .iter()
            .position(|op| op.result.as_ref() == Some(&ctor.mapped))
            .unwrap_or(ctor.op_idx);
        graph.blocks[emit_block].operations.remove(ctor_idx);
    }

    // Drop the collect call and a trailing recast of its result. When
    // the constructor is in an earlier block, A is orphaned; validation
    // already refused every other op in A. An assignment in the
    // constructor's own block is not in A and still runs.
    let ci = graph.blocks[a]
        .operations
        .iter()
        .position(|op| op.result.as_ref() == Some(&site.result_var))
        .ok_or_else(|| format!("{name}: Map::collect call vanished before removal"))?;
    let ops_len = graph.blocks[a].operations.len();
    let last = if ci + 1 < ops_len
        && crate::model::cast_instance_of(
            &graph.blocks[a].operations[ci + 1].kind,
            &site.result_var,
        )
        .is_some()
    {
        ci + 1
    } else {
        ci
    };
    for _ in ci..=last {
        graph.blocks[a].operations.remove(ci);
    }

    let out = graph.alloc_value_var();
    graph.blocks[emit_block]
        .operations
        .push(vec_new_call(out.clone(), site.rust_vec_kind));
    stamp_collect_rust_vec(&out, site);

    let mut header_sources = vec![inner.clone(), out.clone()];
    header_sources.extend(env.clone());
    for v in &carried_at_emit {
        if !header_sources.contains(v) {
            header_sources.push(v.clone());
        }
    }
    let (header, header_inputs) = graph.create_block_with_arg_vars(header_sources.len());
    let it_h = header_inputs[0].clone();

    let opt = graph.alloc_value_var();
    graph.block_mut(header).operations.push(SpaceOperation {
        result: Some(opt.clone()),
        kind: OpKind::Call {
            target: CallTarget::method("next", None),
            args: crate::model::call_args(vec![it_h]),
            result_ty: ValueType::Ref(None),
        },
    });

    let mut switch_sources = vec![opt.clone()];
    switch_sources.extend(header_inputs.iter().cloned());
    let (switch_bb, switch_inputs) = graph.create_block_with_arg_vars(switch_sources.len());
    let opt_c = switch_inputs[0].clone();
    let out_c = switch_inputs[2].clone();
    close_goto_mixed(
        graph,
        header,
        switch_bb,
        switch_sources.iter().cloned().map(LinkArg::Value).collect(),
    );

    let body_sources = switch_inputs.clone();
    let mut done_sources = Vec::with_capacity(1 + carried_at_emit.len());
    for v in &carried_at_emit {
        let idx = header_sources
            .iter()
            .position(|s| s == v)
            .expect("carried map-ctor values are header sources");
        done_sources.push(switch_inputs[1 + idx].clone());
    }
    done_sources.insert(0, out_c.clone());
    let (body_bb, body_inputs) = graph.create_block_with_arg_vars(body_sources.len());
    let (done_bb, done_inputs) = graph.create_block_with_arg_vars(done_sources.len());

    let disc = graph.alloc_value_var();
    graph.block_mut(switch_bb).operations.push(SpaceOperation {
        result: Some(disc.clone()),
        kind: OpKind::FieldRead {
            base: opt_c.clone(),
            field: FieldDescriptor::new("__discriminant", None),
            ty: ValueType::Int,
            pure: true,
        },
    });
    let none_link = Link::new_mixed(
        done_sources.iter().cloned().map(LinkArg::Value).collect(),
        done_bb,
        Some(ExitCase::Const(ConstValue::Int(0))),
    )
    .with_llexitcase_from_exitcase();
    let some_link = Link::new_mixed(
        body_sources.iter().cloned().map(LinkArg::Value).collect(),
        body_bb,
        Some(ExitCase::Const(ConstValue::Int(1))),
    )
    .with_llexitcase_from_exitcase();
    graph.set_control_flow_metadata(
        switch_bb,
        Some(ExitSwitch::Value(disc)),
        vec![none_link, some_link],
    );

    let opt_b = body_inputs[0].clone();
    let out_b = body_inputs[2].clone();
    let payload = graph.alloc_value_var();
    graph.block_mut(body_bb).operations.push(SpaceOperation {
        result: Some(payload.clone()),
        kind: OpKind::FieldRead {
            base: opt_b,
            field: FieldDescriptor::new("__pos_0", None),
            ty: site.payload_ty.clone(),
            pure: true,
        },
    });
    let mapped_arg = Some(crate::front::result_exc::ClosureArgsItem {
        value: payload.clone(),
        value_ty: site.payload_ty.clone(),
        class_root: site.payload_class_root.clone(),
        gc_mut_ref_root: site.gc_mut_ref_root.clone(),
    });
    let call_result = if env.is_none() {
        payload
    } else if site.fn_item_ctor.is_some() || site.fn_item_segments.is_some() {
        crate::front::result_exc::emit_callable(
            graph,
            body_bb,
            None,
            "",
            site.fn_item_segments.as_deref(),
            None,
            site.fn_item_ctor.as_ref(),
            mapped_arg,
            site.call_result_ty.clone(),
            &site.args_tuple_suffix,
        )?
    } else {
        emit_call_mut(
            graph,
            body_bb,
            body_inputs[3].clone(),
            mapped_arg,
            &site.call_once_owner,
            site.call_result_ty.clone(),
            &site.args_tuple_suffix,
        )?
    };
    let pushed = match &site.rust_vec_word_field {
        Some((field, ty)) => {
            let word = graph.alloc_value_var();
            graph.block_mut(body_bb).operations.push(SpaceOperation {
                result: Some(word.clone()),
                kind: OpKind::FieldRead {
                    base: call_result,
                    field: field.clone(),
                    ty: ty.clone(),
                    pure: false,
                },
            });
            word
        }
        None => call_result,
    };
    let push_result = graph.alloc_value_var();
    graph.block_mut(body_bb).operations.push(vec_push_call(
        push_result,
        out_b.clone(),
        pushed,
        site.rust_vec_kind,
    ));
    let body_back: Vec<LinkArg> = body_inputs
        .iter()
        .skip(1)
        .cloned()
        .map(LinkArg::Value)
        .collect();
    close_goto_mixed(graph, body_bb, header, body_back);

    let out_d = done_inputs[0].clone();
    if carried.len() != done_inputs.len().saturating_sub(1) {
        return Err(format!(
            "{name}: collect continuation arity {} != done extras {}",
            carried.len(),
            done_inputs.len().saturating_sub(1)
        ));
    }
    let done_link_args = reproduce_exit_args(
        &saved_exit,
        &flow_result,
        &out_d,
        &carried,
        &done_inputs[1..],
        &name,
    )?;
    close_goto_mixed(graph, done_bb, b_target, done_link_args);

    let emit_id = graph.blocks[emit_block].id;
    close_goto_mixed(
        graph,
        emit_id,
        header,
        header_sources.into_iter().map(LinkArg::Value).collect(),
    );
    Ok(opt)
}

/// Rewrite every recorded `any(it, f)` into
/// `loop { next(it) -> None => false; Some(x) => if f(x) { true } else continue }`,
/// and `all(it, f)` into
/// `loop { next(it) -> None => true; Some(x) => if f(x) continue else { false } }`.
/// The synthesized `next` is returned so `front::iter_next` can fold it.
/// Fail-safe: a structural mismatch leaves the residual call (census Skip).
pub(crate) fn rewire_iterator_any_sites(
    graph: &mut FunctionGraph,
    sites: &[IteratorAnySite],
) -> Vec<(Variable, ValueType)> {
    let mut next_results = Vec::new();
    for site in sites {
        if site.call_once_owner.is_empty() {
            continue;
        }
        match rewire_one_iterator_any_site(graph, site) {
            Ok(next_opt) => next_results.push((next_opt, site.inner_item_ty.clone())),
            Err(decline) => {
                crate::decline::record_reason(
                    crate::decline::gate::ITER_ADAPTER,
                    "iterator-any-site-declined",
                    &decline,
                    &graph.name,
                );
            }
        }
    }
    next_results
}

fn rewire_one_iterator_any_site(
    graph: &mut FunctionGraph,
    site: &IteratorAnySite,
) -> Result<Variable, String> {
    let name = graph.name.clone();
    let kind_label = if site.stop_on {
        "Iterator::any"
    } else {
        "Iterator::all"
    };
    let a = graph
        .blocks
        .iter()
        .position(|b| {
            b.operations
                .iter()
                .any(|op| op.result.as_ref() == Some(&site.result_var))
        })
        .ok_or_else(|| format!("{name}: {kind_label} result var has no producer block"))?;
    let ci = graph.blocks[a]
        .operations
        .iter()
        .position(|op| op.result.as_ref() == Some(&site.result_var))
        .ok_or_else(|| format!("{name}: {kind_label} call op not found in block {a}"))?;
    if ci + 1 != graph.blocks[a].operations.len() {
        return Err(format!(
            "{name}: {kind_label} call is not the last op of block {a}"
        ));
    }
    let (inner, env) = match &graph.blocks[a].operations[ci].kind {
        OpKind::Call { args, .. } if args.len() == 2 => (
            args[0].clone().into_variable(),
            args[1].clone().into_variable(),
        ),
        other => {
            return Err(format!(
                "{name}: {kind_label} producer op is not a 2-arg call: {other:?}"
            ));
        }
    };
    let [exit] = graph.blocks[a].exits.as_slice() else {
        return Err(format!(
            "{name}: {kind_label} call block {a} does not have a single exit"
        ));
    };
    if exit.exitcase.is_some() || exit.last_exception.is_some() || exit.last_exc_value.is_some() {
        return Err(format!(
            "{name}: {kind_label} call block {a} exit is not a plain goto"
        ));
    }
    let saved_exit = exit.clone();
    let b_target = saved_exit.target;
    if !inner_is_list_or_range(graph, &inner) {
        return Err(format!(
            "{name}: {kind_label} inner is neither a list iter nor an exclusive Range"
        ));
    }
    if !var_in_block_scope(graph, a, &inner) || !var_in_block_scope(graph, a, &env) {
        return Err(format!(
            "{name}: {kind_label} operands are not in scope at the call"
        ));
    }
    let mut carried: Vec<Variable> = Vec::new();
    for arg in &saved_exit.args {
        if let LinkArg::Value(v) = arg
            && *v != site.result_var
            && !carried.contains(v)
        {
            carried.push(v.clone());
        }
    }
    for v in &carried {
        if !var_in_block_scope(graph, a, v) {
            return Err(format!(
                "{name}: {kind_label} continuation value is not in scope at the call"
            ));
        }
    }

    graph.blocks[a].operations.remove(ci);

    let mut header_sources = vec![inner.clone(), env.clone()];
    for v in &carried {
        if !header_sources.contains(v) {
            header_sources.push(v.clone());
        }
    }
    let (header, header_inputs) = graph.create_block_with_arg_vars(header_sources.len());
    let it_h = header_inputs[0].clone();

    let opt = graph.alloc_value_var();
    graph.block_mut(header).operations.push(SpaceOperation {
        result: Some(opt.clone()),
        kind: OpKind::Call {
            target: CallTarget::method("next", None),
            args: crate::model::call_args(vec![it_h]),
            result_ty: ValueType::Ref(None),
        },
    });

    let mut switch_sources = vec![opt.clone()];
    switch_sources.extend(header_inputs.iter().cloned());
    let (switch_bb, switch_inputs) = graph.create_block_with_arg_vars(switch_sources.len());
    let opt_c = switch_inputs[0].clone();
    close_goto_mixed(
        graph,
        header,
        switch_bb,
        switch_sources.iter().cloned().map(LinkArg::Value).collect(),
    );

    let mut done_sources = Vec::with_capacity(carried.len());
    for v in &carried {
        let idx = header_sources
            .iter()
            .position(|s| s == v)
            .expect("carried values are header sources");
        done_sources.push(switch_inputs[1 + idx].clone());
    }
    let body_sources: Vec<Variable> = switch_inputs.clone();
    let (body_bb, body_inputs) = graph.create_block_with_arg_vars(body_sources.len());
    let (exhausted, exhausted_inputs) = graph.create_block_with_arg_vars(done_sources.len());
    let (stop, stop_inputs) = graph.create_block_with_arg_vars(done_sources.len());

    let disc = graph.alloc_value_var();
    graph.block_mut(switch_bb).operations.push(SpaceOperation {
        result: Some(disc.clone()),
        kind: OpKind::FieldRead {
            base: opt_c.clone(),
            field: FieldDescriptor::new("__discriminant", None),
            ty: ValueType::Int,
            pure: true,
        },
    });
    let none_link = Link::new_mixed(
        done_sources.iter().cloned().map(LinkArg::Value).collect(),
        exhausted,
        Some(ExitCase::Const(ConstValue::Int(0))),
    )
    .with_llexitcase_from_exitcase();
    let some_link = Link::new_mixed(
        body_sources.iter().cloned().map(LinkArg::Value).collect(),
        body_bb,
        Some(ExitCase::Const(ConstValue::Int(1))),
    )
    .with_llexitcase_from_exitcase();
    graph.set_control_flow_metadata(
        switch_bb,
        Some(ExitSwitch::Value(disc)),
        vec![none_link, some_link],
    );

    // Header sources are `[it, env, ...carried]`; the body prepends the
    // Option, so the slots are `[opt, it, env, ...carried]` — the same
    // layout `rewire_one_map_collect_site` uses (plus `out` there).
    let opt_b = body_inputs[0].clone();
    let it_b = body_inputs[1].clone();
    let env_b = body_inputs[2].clone();
    let payload = graph.alloc_value_var();
    graph.block_mut(body_bb).operations.push(SpaceOperation {
        result: Some(payload.clone()),
        kind: OpKind::FieldRead {
            base: opt_b,
            field: FieldDescriptor::new("__pos_0", None),
            ty: site.payload_ty.clone(),
            pure: true,
        },
    });
    let call_result = emit_call_mut(
        graph,
        body_bb,
        env_b.clone(),
        Some(crate::front::result_exc::ClosureArgsItem {
            value: payload,
            value_ty: site.payload_ty.clone(),
            class_root: site.payload_class_root.clone(),
            gc_mut_ref_root: site.gc_mut_ref_root.clone(),
        }),
        &site.call_once_owner,
        ValueType::Bool,
        &site.args_tuple_suffix,
    )?;
    let stop_args: Vec<Variable> = {
        let mut args = Vec::with_capacity(carried.len());
        for v in &carried {
            let idx = header_sources
                .iter()
                .position(|s| s == v)
                .expect("carried values are header sources");
            args.push(body_inputs[1 + idx].clone());
        }
        args
    };
    let mut continue_args = vec![it_b, env_b];
    continue_args.extend(body_inputs.iter().skip(3).cloned());
    let stop_exit = (stop, stop_args);
    let continue_exit = (header, continue_args);
    let ((true_bb, true_args), (false_bb, false_args)) = if site.stop_on {
        (stop_exit, continue_exit)
    } else {
        (continue_exit, stop_exit)
    };
    graph.set_branch(
        body_bb,
        call_result,
        true_bb,
        true_args,
        false_bb,
        false_args,
    );

    let exhausted_val = graph.alloc_value_var();
    graph.block_mut(exhausted).operations.push(SpaceOperation {
        result: Some(exhausted_val.clone()),
        kind: OpKind::ConstBool(!site.stop_on),
    });
    let exhausted_link_args = reproduce_exit_args(
        &saved_exit,
        &site.result_var,
        &exhausted_val,
        &carried,
        &exhausted_inputs,
        &name,
    )?;
    close_goto_mixed(graph, exhausted, b_target, exhausted_link_args);

    let stop_val = graph.alloc_value_var();
    graph.block_mut(stop).operations.push(SpaceOperation {
        result: Some(stop_val.clone()),
        kind: OpKind::ConstBool(site.stop_on),
    });
    let stop_link_args = reproduce_exit_args(
        &saved_exit,
        &site.result_var,
        &stop_val,
        &carried,
        &stop_inputs,
        &name,
    )?;
    close_goto_mixed(graph, stop, b_target, stop_link_args);

    let emit_id = graph.blocks[a].id;
    close_goto_mixed(
        graph,
        emit_id,
        header,
        header_sources.into_iter().map(LinkArg::Value).collect(),
    );
    Ok(opt)
}

/// Rewrite every recorded `find(it, f)` / `find_map(it, f)` /
/// `position(it, f)` into the loop they denote. `find` / `position` wrap
/// the item or index: `if f(x) { Some(x|i) } else continue`. `find_map`
/// is `loop { match it.next() { None => break None, Some(x) => { let r =
/// f(x); if r is Some { break r } } } }` — the closure's `Option` is the
/// dest value. Fail-safe: a structural mismatch leaves the residual
/// (census Skip).
pub(crate) fn rewire_iterator_find_sites(
    graph: &mut FunctionGraph,
    sites: &[IteratorFindSite],
) -> Vec<(Variable, ValueType)> {
    let mut next_results = Vec::new();
    for site in sites {
        if site.call_once_owner.is_empty() {
            continue;
        }
        match rewire_one_iterator_find_site(graph, site) {
            Ok(next_opt) => next_results.push((next_opt, site.inner_item_ty.clone())),
            Err(decline) => {
                crate::decline::record_reason(
                    crate::decline::gate::ITER_ADAPTER,
                    "iterator-find-site-declined",
                    &decline,
                    &graph.name,
                );
            }
        }
    }
    next_results
}

fn emit_find_option_result(
    graph: &mut FunctionGraph,
    block: BlockId,
    site: &IteratorFindSite,
    payload: Option<Variable>,
) -> Variable {
    if site.niche {
        match payload {
            None => crate::front::mir::emit_niche_null(
                graph,
                block,
                site.int_null.as_ref(),
                &site.niche_null_cast,
            ),
            Some(v) => emit_narrow(graph, block, v, &site.payload_narrow_root),
        }
    } else {
        match payload {
            None => emit_option_variant(graph, block, &site.option_owner, 0, None, None),
            Some(v) => emit_option_variant(
                graph,
                block,
                &site.option_owner,
                1,
                Some((&site.some_owner, v, site.dest_payload_ty.clone())),
                None,
            ),
        }
    }
}

/// Branch on `f(x)` being `Some`: a tagged dest reads the `Option`'s own
/// `__discriminant` (`next`'s read has no owner because `front::iter_next`
/// folds it); a niche dest uses `push_niche_is_some` with that type's
/// `int_null` / `cast`. `Some` takes
/// the closure result itself to `done_some`; `None` jumps back to `header`.
fn emit_find_map_result_branch(
    graph: &mut FunctionGraph,
    body_bb: BlockId,
    call_result: Variable,
    site: &IteratorFindSite,
    done_some: BlockId,
    some_args: Vec<Variable>,
    header: BlockId,
    continue_args: Vec<Variable>,
) {
    if site.niche {
        let is_some = graph.alloc_value_var();
        graph.push_niche_is_some(
            body_bb,
            call_result,
            site.int_null.as_ref(),
            site.niche_null_cast.as_ref(),
            is_some.clone(),
        );
        graph.set_branch(
            body_bb,
            is_some,
            done_some,
            some_args,
            header,
            continue_args,
        );
        return;
    }
    let disc = crate::front::mir::emit_enum_disc_read(
        graph,
        body_bb,
        call_result,
        &site.option_owner,
        None,
    );
    let none_link = Link::new_mixed(
        continue_args.into_iter().map(LinkArg::Value).collect(),
        header,
        Some(ExitCase::Const(ConstValue::Int(0))),
    )
    .with_llexitcase_from_exitcase();
    let some_link = Link::new_mixed(
        some_args.into_iter().map(LinkArg::Value).collect(),
        done_some,
        Some(ExitCase::Const(ConstValue::Int(1))),
    )
    .with_llexitcase_from_exitcase();
    graph.set_control_flow_metadata(
        body_bb,
        Some(ExitSwitch::Value(disc)),
        vec![none_link, some_link],
    );
}

fn rewire_one_iterator_find_site(
    graph: &mut FunctionGraph,
    site: &IteratorFindSite,
) -> Result<Variable, String> {
    let name = graph.name.clone();
    let kind_label = match site.kind {
        IteratorFindKind::Find => "Iterator::find",
        IteratorFindKind::FindMap => "Iterator::find_map",
        IteratorFindKind::Position => "Iterator::position",
    };
    let a = graph
        .blocks
        .iter()
        .position(|b| {
            b.operations
                .iter()
                .any(|op| op.result.as_ref() == Some(&site.result_var))
        })
        .ok_or_else(|| format!("{name}: {kind_label} result var has no producer block"))?;
    let ci = graph.blocks[a]
        .operations
        .iter()
        .position(|op| op.result.as_ref() == Some(&site.result_var))
        .ok_or_else(|| format!("{name}: {kind_label} call op not found in block {a}"))?;
    if ci + 1 != graph.blocks[a].operations.len() {
        return Err(format!(
            "{name}: {kind_label} call is not the last op of block {a}"
        ));
    }
    let (inner, env) = match &graph.blocks[a].operations[ci].kind {
        OpKind::Call { args, .. } if args.len() == 2 => (
            args[0].clone().into_variable(),
            args[1].clone().into_variable(),
        ),
        other => {
            return Err(format!(
                "{name}: {kind_label} producer op is not a 2-arg call: {other:?}"
            ));
        }
    };
    let [exit] = graph.blocks[a].exits.as_slice() else {
        return Err(format!(
            "{name}: {kind_label} call block {a} does not have a single exit"
        ));
    };
    if exit.exitcase.is_some() || exit.last_exception.is_some() || exit.last_exc_value.is_some() {
        return Err(format!(
            "{name}: {kind_label} call block {a} exit is not a plain goto"
        ));
    }
    let saved_exit = exit.clone();
    let b_target = saved_exit.target;
    if !inner_is_list_or_range(graph, &inner) {
        return Err(format!(
            "{name}: {kind_label} inner is neither a list iter nor an exclusive Range"
        ));
    }
    if !var_in_block_scope(graph, a, &inner) || !var_in_block_scope(graph, a, &env) {
        return Err(format!(
            "{name}: {kind_label} operands are not in scope at the call"
        ));
    }
    let mut carried: Vec<Variable> = Vec::new();
    for arg in &saved_exit.args {
        if let LinkArg::Value(v) = arg
            && *v != site.result_var
            && !carried.contains(v)
        {
            carried.push(v.clone());
        }
    }
    for v in &carried {
        if !var_in_block_scope(graph, a, v) {
            return Err(format!(
                "{name}: {kind_label} continuation value is not in scope at the call"
            ));
        }
    }

    graph.blocks[a].operations.remove(ci);

    let is_position = matches!(site.kind, IteratorFindKind::Position);
    let mut header_sources = vec![inner.clone(), env.clone()];
    if is_position {
        let zero = graph.alloc_value_var();
        graph.blocks[a].operations.push(SpaceOperation {
            result: Some(zero.clone()),
            kind: OpKind::ConstInt(0),
        });
        header_sources.push(zero);
    }
    for v in &carried {
        if !header_sources.contains(v) {
            header_sources.push(v.clone());
        }
    }
    let (header, header_inputs) = graph.create_block_with_arg_vars(header_sources.len());
    let it_h = header_inputs[0].clone();

    let opt = graph.alloc_value_var();
    graph.block_mut(header).operations.push(SpaceOperation {
        result: Some(opt.clone()),
        kind: OpKind::Call {
            target: CallTarget::method("next", None),
            args: crate::model::call_args(vec![it_h]),
            result_ty: ValueType::Ref(None),
        },
    });

    let mut switch_sources = vec![opt.clone()];
    switch_sources.extend(header_inputs.iter().cloned());
    let (switch_bb, switch_inputs) = graph.create_block_with_arg_vars(switch_sources.len());
    let opt_c = switch_inputs[0].clone();
    close_goto_mixed(
        graph,
        header,
        switch_bb,
        switch_sources.iter().cloned().map(LinkArg::Value).collect(),
    );

    let mut done_sources = Vec::with_capacity(carried.len());
    for v in &carried {
        let idx = header_sources
            .iter()
            .position(|s| s == v)
            .expect("carried find-call values are header sources");
        done_sources.push(switch_inputs[1 + idx].clone());
    }
    let body_sources: Vec<Variable> = switch_inputs.clone();
    let (body_bb, body_inputs) = graph.create_block_with_arg_vars(body_sources.len());
    let (done_none, done_none_inputs) = graph.create_block_with_arg_vars(done_sources.len());
    let (done_some, done_some_inputs) = graph.create_block_with_arg_vars(1 + carried.len());

    let disc = graph.alloc_value_var();
    graph.block_mut(switch_bb).operations.push(SpaceOperation {
        result: Some(disc.clone()),
        kind: OpKind::FieldRead {
            base: opt_c.clone(),
            field: FieldDescriptor::new("__discriminant", None),
            ty: ValueType::Int,
            pure: true,
        },
    });
    let none_link = Link::new_mixed(
        done_sources.iter().cloned().map(LinkArg::Value).collect(),
        done_none,
        Some(ExitCase::Const(ConstValue::Int(0))),
    )
    .with_llexitcase_from_exitcase();
    let some_link = Link::new_mixed(
        body_sources.iter().cloned().map(LinkArg::Value).collect(),
        body_bb,
        Some(ExitCase::Const(ConstValue::Int(1))),
    )
    .with_llexitcase_from_exitcase();
    graph.set_control_flow_metadata(
        switch_bb,
        Some(ExitSwitch::Value(disc)),
        vec![none_link, some_link],
    );

    let opt_b = body_inputs[0].clone();
    let it_b = body_inputs[1].clone();
    let env_b = body_inputs[2].clone();
    let payload = graph.alloc_value_var();
    graph.block_mut(body_bb).operations.push(SpaceOperation {
        result: Some(payload.clone()),
        kind: OpKind::FieldRead {
            base: opt_b,
            field: FieldDescriptor::new("__pos_0", None),
            ty: site.payload_ty.clone(),
            pure: true,
        },
    });
    let is_find_map = matches!(site.kind, IteratorFindKind::FindMap);
    let call_ty = if is_find_map {
        site.call_result_ty.clone()
    } else {
        ValueType::Bool
    };
    let call_result = emit_call_mut(
        graph,
        body_bb,
        env_b.clone(),
        Some(crate::front::result_exc::ClosureArgsItem {
            value: payload.clone(),
            value_ty: site.payload_ty.clone(),
            class_root: site.payload_class_root.clone(),
            gc_mut_ref_root: site.gc_mut_ref_root.clone(),
        }),
        &site.call_once_owner,
        call_ty,
        &site.args_tuple_suffix,
    )?;
    let some_payload = if is_find_map {
        call_result.clone()
    } else if is_position {
        body_inputs[3].clone()
    } else {
        payload
    };
    let mut true_args = vec![some_payload];
    for v in &carried {
        let idx = header_sources
            .iter()
            .position(|s| s == v)
            .expect("carried find-call values are header sources");
        true_args.push(body_inputs[1 + idx].clone());
    }
    let mut false_args = vec![it_b, env_b];
    if is_position {
        let counter = body_inputs[3].clone();
        let one = graph.alloc_value_var();
        graph.block_mut(body_bb).operations.push(SpaceOperation {
            result: Some(one.clone()),
            kind: OpKind::ConstInt(1),
        });
        let next_i = graph.alloc_value_var();
        graph.block_mut(body_bb).operations.push(SpaceOperation {
            result: Some(next_i.clone()),
            kind: OpKind::BinOp {
                op: "add".to_string(),
                lhs: counter,
                rhs: one,
                result_ty: site.dest_payload_ty.clone(),
            },
        });
        false_args.push(next_i);
        false_args.extend(body_inputs.iter().skip(4).cloned());
    } else {
        false_args.extend(body_inputs.iter().skip(3).cloned());
    }
    if is_find_map {
        emit_find_map_result_branch(
            graph,
            body_bb,
            call_result,
            site,
            done_some,
            true_args,
            header,
            false_args,
        );
    } else {
        graph.set_branch(
            body_bb,
            call_result,
            done_some,
            true_args,
            header,
            false_args,
        );
    }

    let none_val = emit_find_option_result(graph, done_none, site, None);
    let none_link_args = reproduce_exit_args(
        &saved_exit,
        &site.result_var,
        &none_val,
        &carried,
        &done_none_inputs,
        &name,
    )?;
    close_goto_mixed(graph, done_none, b_target, none_link_args);

    let some_val = if is_find_map {
        done_some_inputs[0].clone()
    } else {
        emit_find_option_result(graph, done_some, site, Some(done_some_inputs[0].clone()))
    };
    let some_carried_inputs = &done_some_inputs[1..];
    let some_link_args = reproduce_exit_args(
        &saved_exit,
        &site.result_var,
        &some_val,
        &carried,
        some_carried_inputs,
        &name,
    )?;
    close_goto_mixed(graph, done_some, b_target, some_link_args);

    let emit_id = graph.blocks[a].id;
    close_goto_mixed(
        graph,
        emit_id,
        header,
        header_sources.into_iter().map(LinkArg::Value).collect(),
    );
    Ok(opt)
}

/// Rewrite every recorded `position(it, f)` into
/// `i = 0; loop { next(it) -> None => None; Some(x) => if f(x) { Some(i) } else { i += 1; continue } }`.
/// The synthesized `next` is returned so `front::iter_next` can fold it.
/// Fail-safe: a structural mismatch leaves the residual `position` (census Skip).
pub(crate) fn rewire_iterator_position_sites(
    graph: &mut FunctionGraph,
    sites: &[IteratorPositionSite],
) -> Vec<(Variable, ValueType)> {
    let mut next_results = Vec::new();
    for site in sites {
        if site.call_once_owner.is_empty() {
            continue;
        }
        match rewire_one_iterator_position_site(graph, site) {
            Ok(next_opt) => next_results.push((next_opt, site.inner_item_ty.clone())),
            Err(decline) => {
                crate::decline::record_reason(
                    crate::decline::gate::ITER_ADAPTER,
                    "iterator-position-site-declined",
                    &decline,
                    &graph.name,
                );
            }
        }
    }
    next_results
}

fn rewire_one_iterator_position_site(
    graph: &mut FunctionGraph,
    site: &IteratorPositionSite,
) -> Result<Variable, String> {
    let name = graph.name.clone();
    let a = graph
        .blocks
        .iter()
        .position(|b| {
            b.operations
                .iter()
                .any(|op| op.result.as_ref() == Some(&site.result_var))
        })
        .ok_or_else(|| format!("{name}: Iterator::position result var has no producer block"))?;
    let ci = graph.blocks[a]
        .operations
        .iter()
        .position(|op| op.result.as_ref() == Some(&site.result_var))
        .ok_or_else(|| format!("{name}: Iterator::position call op not found in block {a}"))?;
    if ci + 1 != graph.blocks[a].operations.len() {
        return Err(format!(
            "{name}: Iterator::position call is not the last op of block {a}"
        ));
    }
    let (inner, env) = match &graph.blocks[a].operations[ci].kind {
        OpKind::Call { args, .. } if args.len() == 2 => (
            args[0].clone().into_variable(),
            args[1].clone().into_variable(),
        ),
        other => {
            return Err(format!(
                "{name}: Iterator::position producer op is not a 2-arg call: {other:?}"
            ));
        }
    };
    let [exit] = graph.blocks[a].exits.as_slice() else {
        return Err(format!(
            "{name}: Iterator::position call block {a} does not have a single exit"
        ));
    };
    if exit.exitcase.is_some() || exit.last_exception.is_some() || exit.last_exc_value.is_some() {
        return Err(format!(
            "{name}: Iterator::position call block {a} exit is not a plain goto"
        ));
    }
    let saved_exit = exit.clone();
    let b_target = saved_exit.target;
    if !inner_is_list_or_range(graph, &inner) {
        return Err(format!(
            "{name}: Iterator::position inner is neither a list iter nor an exclusive Range"
        ));
    }
    if !var_in_block_scope(graph, a, &inner) || !var_in_block_scope(graph, a, &env) {
        return Err(format!(
            "{name}: position(it, f) operands are not in scope at the call"
        ));
    }
    let mut carried: Vec<Variable> = Vec::new();
    for arg in &saved_exit.args {
        if let LinkArg::Value(v) = arg
            && *v != site.result_var
            && !carried.contains(v)
        {
            carried.push(v.clone());
        }
    }
    for v in &carried {
        if !var_in_block_scope(graph, a, v) {
            return Err(format!(
                "{name}: position continuation value is not in scope at the call"
            ));
        }
    }

    graph.blocks[a].operations.remove(ci);
    let emit_id = graph.blocks[a].id;
    let zero = graph.alloc_value_var();
    let zero_kind = match site.index_ty {
        ValueType::Unsigned => OpKind::ConstUInt(0),
        _ => OpKind::ConstInt(0),
    };
    graph.block_mut(emit_id).operations.push(SpaceOperation {
        result: Some(zero.clone()),
        kind: zero_kind,
    });

    let mut header_sources = vec![inner.clone(), env.clone(), zero.clone()];
    for v in &carried {
        if !header_sources.contains(v) {
            header_sources.push(v.clone());
        }
    }
    let (header, header_inputs) = graph.create_block_with_arg_vars(header_sources.len());
    let it_h = header_inputs[0].clone();

    let opt = graph.alloc_value_var();
    graph.block_mut(header).operations.push(SpaceOperation {
        result: Some(opt.clone()),
        kind: OpKind::Call {
            target: CallTarget::method("next", None),
            args: crate::model::call_args(vec![it_h]),
            result_ty: ValueType::Ref(None),
        },
    });

    let mut switch_sources = vec![opt.clone()];
    switch_sources.extend(header_inputs.iter().cloned());
    let (switch_bb, switch_inputs) = graph.create_block_with_arg_vars(switch_sources.len());
    let opt_c = switch_inputs[0].clone();
    close_goto_mixed(
        graph,
        header,
        switch_bb,
        switch_sources.iter().cloned().map(LinkArg::Value).collect(),
    );

    // Header sources are `[it, env, counter, ...carried]`; the body
    // prepends the Option, so the slots are `[opt, it, env, counter, ...carried]`.
    let mut done_none_sources = Vec::with_capacity(carried.len());
    for v in &carried {
        let idx = header_sources
            .iter()
            .position(|s| s == v)
            .expect("carried position-call values are header sources");
        done_none_sources.push(switch_inputs[1 + idx].clone());
    }
    let mut done_some_sources = vec![switch_inputs[3].clone()];
    done_some_sources.extend(done_none_sources.iter().cloned());
    let body_sources: Vec<Variable> = switch_inputs.clone();
    let (body_bb, body_inputs) = graph.create_block_with_arg_vars(body_sources.len());
    let (done_none, done_none_inputs) = graph.create_block_with_arg_vars(done_none_sources.len());
    let (done_some, done_some_inputs) = graph.create_block_with_arg_vars(done_some_sources.len());

    let disc = graph.alloc_value_var();
    graph.block_mut(switch_bb).operations.push(SpaceOperation {
        result: Some(disc.clone()),
        kind: OpKind::FieldRead {
            base: opt_c.clone(),
            field: FieldDescriptor::new("__discriminant", None),
            ty: ValueType::Int,
            pure: true,
        },
    });
    let none_link = Link::new_mixed(
        done_none_sources
            .iter()
            .cloned()
            .map(LinkArg::Value)
            .collect(),
        done_none,
        Some(ExitCase::Const(ConstValue::Int(0))),
    )
    .with_llexitcase_from_exitcase();
    let some_link = Link::new_mixed(
        body_sources.iter().cloned().map(LinkArg::Value).collect(),
        body_bb,
        Some(ExitCase::Const(ConstValue::Int(1))),
    )
    .with_llexitcase_from_exitcase();
    graph.set_control_flow_metadata(
        switch_bb,
        Some(ExitSwitch::Value(disc)),
        vec![none_link, some_link],
    );

    let opt_b = body_inputs[0].clone();
    let it_b = body_inputs[1].clone();
    let env_b = body_inputs[2].clone();
    let counter_b = body_inputs[3].clone();
    let payload = graph.alloc_value_var();
    graph.block_mut(body_bb).operations.push(SpaceOperation {
        result: Some(payload.clone()),
        kind: OpKind::FieldRead {
            base: opt_b,
            field: FieldDescriptor::new("__pos_0", None),
            ty: site.payload_ty.clone(),
            pure: true,
        },
    });
    let call_result = emit_call_mut(
        graph,
        body_bb,
        env_b.clone(),
        Some(crate::front::result_exc::ClosureArgsItem {
            value: payload,
            value_ty: site.payload_ty.clone(),
            class_root: site.payload_class_root.clone(),
            gc_mut_ref_root: site.gc_mut_ref_root.clone(),
        }),
        &site.call_once_owner,
        ValueType::Bool,
        &site.args_tuple_suffix,
    )?;
    let one = graph.alloc_value_var();
    let one_kind = match site.index_ty {
        ValueType::Unsigned => OpKind::ConstUInt(1),
        _ => OpKind::ConstInt(1),
    };
    graph.block_mut(body_bb).operations.push(SpaceOperation {
        result: Some(one.clone()),
        kind: one_kind,
    });
    let next_counter = graph.alloc_value_var();
    graph.block_mut(body_bb).operations.push(SpaceOperation {
        result: Some(next_counter.clone()),
        kind: OpKind::BinOp {
            op: "add".to_string(),
            lhs: counter_b.clone(),
            rhs: one,
            result_ty: site.index_ty.clone(),
        },
    });
    let mut true_args = vec![counter_b.clone()];
    for v in &carried {
        let idx = header_sources
            .iter()
            .position(|s| s == v)
            .expect("carried position-call values are header sources");
        true_args.push(body_inputs[1 + idx].clone());
    }
    let mut false_args = vec![it_b, env_b, next_counter];
    false_args.extend(body_inputs.iter().skip(4).cloned());
    graph.set_branch(
        body_bb,
        call_result,
        done_some,
        true_args,
        header,
        false_args,
    );

    let none_val = emit_option_variant(
        graph,
        done_none,
        &site.option_owner,
        0,
        None,
        site.none_vsid,
    );
    let none_link_args = reproduce_exit_args(
        &saved_exit,
        &site.result_var,
        &none_val,
        &carried,
        &done_none_inputs,
        &name,
    )?;
    close_goto_mixed(graph, done_none, b_target, none_link_args);

    let some_counter = done_some_inputs[0].clone();
    let some_val = emit_option_variant(
        graph,
        done_some,
        &site.option_owner,
        1,
        Some((&site.some_owner, some_counter, site.index_ty.clone())),
        site.some_vsid,
    );
    let some_link_args = reproduce_exit_args(
        &saved_exit,
        &site.result_var,
        &some_val,
        &carried,
        &done_some_inputs[1..],
        &name,
    )?;
    close_goto_mixed(graph, done_some, b_target, some_link_args);

    close_goto_mixed(
        graph,
        emit_id,
        header,
        header_sources.into_iter().map(LinkArg::Value).collect(),
    );
    Ok(opt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flowspace::model::{ConstValue, Variable};
    use crate::front::iter_next::{
        is_iter_next_segments, is_iter_op_segments, is_iterator_next_target,
        is_vec_into_iter_segments, originates_from_iter_op, rewire_next_call_sites,
        stopiteration_exitcase,
    };
    use crate::model::{ExitCase, ExitSwitch, Link, LinkArg};

    #[test]
    fn range_ctor_name_accepts_crate_stripped_and_bare_range() {
        assert!(range_ctor_name("ops::range::Range<usize>"));
        assert!(range_ctor_name("Range<usize>"));
        assert!(!range_ctor_name("ops::range::RangeInclusive<usize>"));
    }

    fn enumerate_next_target() -> CallTarget {
        CallTarget::function_path(
            ["core", "iter", "adapters", "enumerate", "<Impl>", "next"]
                .iter()
                .map(|s| (*s).to_string()),
        )
    }

    fn enumerate_ctor_target() -> CallTarget {
        CallTarget::function_path(
            [
                "core",
                "iter",
                "traits",
                "iterator",
                "Iterator",
                "enumerate",
            ]
            .iter()
            .map(|s| (*s).to_string()),
        )
    }

    /// Production TraitDefault spelling of `Iterator::enumerate` at
    /// `core::slice::iter::Iter` (`trait_default_call_segments` strips
    /// the crate and keys the owner ADT).
    fn slice_iter_enumerate_ctor_target() -> CallTarget {
        CallTarget::function_path(
            ["slice", "iter", "Iter", "enumerate"]
                .iter()
                .map(|s| (*s).to_string()),
        )
    }

    /// Crate-stripped opaque `Enumerate::next` impl method.
    fn enumerate_impl_next_target() -> CallTarget {
        CallTarget::function_path(
            ["iter", "adapters", "enumerate", "Enumerate", "next"]
                .iter()
                .map(|s| (*s).to_string()),
        )
    }

    /// Trait-dispatch `Iterator::next` on the Enumerate receiver.
    fn iterator_next_target() -> CallTarget {
        CallTarget::function_path(["Iterator", "next"].iter().map(|s| (*s).to_string()))
    }

    fn iter_target() -> CallTarget {
        CallTarget::function_path(["core", "slice", "iter"])
    }

    fn count_calls(g: &FunctionGraph, pred: impl Fn(&CallTarget) -> bool) -> usize {
        g.blocks
            .iter()
            .flat_map(|b| &b.operations)
            .filter(|op| matches!(&op.kind, OpKind::Call { target, .. } if pred(target)))
            .count()
    }

    fn call_result_tys(g: &FunctionGraph, pred: impl Fn(&CallTarget) -> bool) -> Vec<ValueType> {
        g.blocks
            .iter()
            .flat_map(|b| &b.operations)
            .filter_map(|op| match &op.kind {
                OpKind::Call {
                    target, result_ty, ..
                } if pred(target) => Some(result_ty.clone()),
                _ => None,
            })
            .collect()
    }

    fn is_enumerate_marker(t: &CallTarget) -> bool {
        matches!(
            t,
            CallTarget::FunctionPath { segments, .. }
                if segments == &[crate::runtime_names::shims::ENUMERATE.to_string()]
        )
    }

    fn next_result_ty(g: &FunctionGraph) -> ValueType {
        g.blocks
            .iter()
            .flat_map(|b| &b.operations)
            .find_map(|op| match &op.kind {
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    result_ty,
                    ..
                } if segments == &["__iter_next".to_string()] => Some(result_ty.clone()),
                _ => None,
            })
            .expect("native next op")
    }

    fn build_enumerate_diamond() -> (crate::model::FunctionGraph, Variable, Variable) {
        build_enumerate_diamond_with(enumerate_ctor_target(), enumerate_next_target())
    }

    fn build_enumerate_diamond_with(
        ctor: CallTarget,
        next: CallTarget,
    ) -> (crate::model::FunctionGraph, Variable, Variable) {
        let mut g = FunctionGraph::new("test_enumerate_next");
        let n = g.startblock;
        let container = g
            .push_op_var(
                n,
                OpKind::Call {
                    target: CallTarget::function_path(["some", "container", "make"]),
                    args: Vec::new(),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let it = g
            .push_op_var(
                n,
                OpKind::Call {
                    target: iter_target(),
                    args: crate::model::call_args(vec![container]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let enumer = g
            .push_op_var(
                n,
                OpKind::Call {
                    target: ctor,
                    args: crate::model::call_args(vec![it]),
                    result_ty: ValueType::Ref(Some("Enumerate".into())),
                },
                true,
            )
            .unwrap();

        let (h, h_args) = g.create_block_with_arg_vars(1);
        let enumer_h = h_args[0].clone();
        let opt = g
            .push_op_var(
                h,
                OpKind::Call {
                    target: next,
                    args: crate::model::call_args(vec![enumer_h.clone()]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();

        let (c, c_args) = g.create_block_with_arg_vars(2);
        let opt_c = c_args[0].clone();
        let enumer_c = c_args[1].clone();
        let disc = g
            .push_op_var(
                c,
                OpKind::FieldRead {
                    base: opt_c.clone(),
                    field: FieldDescriptor::new("__discriminant", None),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();

        let (some_t, some_args) = g.create_block_with_arg_vars(2);
        let some_opt = some_args[0].clone();
        g.push_op_var(
            some_t,
            OpKind::FieldRead {
                base: some_opt,
                field: FieldDescriptor::new("__pos_0", None),
                ty: ValueType::Ref(None),
                pure: false,
            },
            true,
        );
        g.set_return(some_t, None);

        let (none_t, _none_args) = g.create_block_with_arg_vars(1);
        g.set_return(none_t, None);

        g.set_goto(n, h, vec![enumer.clone()]);
        g.set_goto(h, c, vec![opt.clone(), enumer_h]);
        g.block_mut(c).exitswitch = Some(ExitSwitch::Value(disc));
        g.block_mut(c).exits = vec![
            Link::new_mixed(
                vec![LinkArg::Value(opt_c.clone())],
                none_t,
                Some(ExitCase::Const(ConstValue::Int(0))),
            )
            .with_prevblock(c),
            Link::new_mixed(
                vec![
                    LinkArg::Value(opt_c.clone()),
                    LinkArg::Value(enumer_c.clone()),
                ],
                some_t,
                Some(ExitCase::Const(ConstValue::Int(1))),
            )
            .with_prevblock(c),
        ];
        (g, opt, enumer)
    }

    #[test]
    fn enumerate_next_path_is_recognised() {
        assert!(is_enumerate_next_target(&enumerate_next_target()));
        assert!(is_enumerate_ctor_target(&enumerate_ctor_target()));
        assert!(is_enumerate_ctor_target(&slice_iter_enumerate_ctor_target()));
        assert!(is_enumerate_next_target(&enumerate_impl_next_target()));
        assert!(!is_enumerate_next_target(&iterator_next_target()));
        assert!(!is_enumerate_next_target(&iter_target()));
        assert!(is_enumerate_adapter_path(
            "core::iter::adapters::enumerate::Enumerate"
        ));
    }

    fn assert_enumerate_lowers_to_builtin(mut g: FunctionGraph, opt: Variable, item_ty: ValueType) {
        let rewritten = rewire_next_call_sites(&mut g, &[(opt, item_ty.clone())], None);
        assert_eq!(rewritten, 1, "the enumerate for-loop must fold");
        assert_eq!(
            count_calls(&g, is_enumerate_ctor_target),
            0,
            "Iterator::enumerate residual must be gone"
        );
        assert_eq!(
            count_calls(&g, is_enumerate_next_target),
            0,
            "Enumerate::next residual must be gone"
        );
        assert_eq!(
            count_calls(&g, is_iterator_next_target),
            0,
            "Iterator::next residual must be gone"
        );
        let marker_block = g
            .blocks
            .iter()
            .find(|b| {
                b.operations.iter().any(|op| {
                    matches!(&op.kind, OpKind::Call { target, .. } if is_enumerate_marker(target))
                })
            })
            .expect("__majit_enumerate(container)");
        let marker = marker_block
            .operations
            .iter()
            .find(
                |op| matches!(&op.kind, OpKind::Call { target, .. } if is_enumerate_marker(target)),
            )
            .and_then(|op| op.result.clone())
            .expect("__majit_enumerate result");
        assert!(
            marker_block.operations.iter().any(|op| matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    args,
                    ..
                } if is_iter_op_segments(segments)
                    && args == &crate::model::call_args(vec![marker.clone()])
            )),
            "the iter op walks the enumerate marker"
        );
        assert_eq!(
            next_result_ty(&g),
            ValueType::Ref(Some(enumerate_yield_owner(&item_ty))),
            "next yields the (index, item) tuple"
        );
        let adds = g
            .blocks
            .iter()
            .flat_map(|b| &b.operations)
            .filter(|op| matches!(&op.kind, OpKind::BinOp { op, .. } if op == "add"))
            .count();
        assert_eq!(adds, 0, "no count arithmetic in the front");
        assert_eq!(
            count_calls(&g, |t| matches!(
                t,
                CallTarget::SyntheticTransparentCtor { name, .. } if name.starts_with("Tuple<")
            )),
            0,
            "the tuple is next's result, not built on the Some arm"
        );
        assert!(
            matches!(
                g.blocks.iter().find(|b| {
                    b.operations.iter().any(|op| {
                        matches!(
                            &op.kind,
                            OpKind::Call {
                                target: CallTarget::FunctionPath { segments, .. },
                                ..
                            } if segments == &["__iter_next".to_string()]
                        )
                    })
                }),
                Some(b) if matches!(b.exitswitch, Some(ExitSwitch::LastException))
            ),
            "next closes with StopIteration"
        );
    }

    /// `for (i, x) in xs.iter().enumerate()` becomes RPython's
    /// `for (i, x) in enumerate(xs)`: `iter(__majit_enumerate(xs))` and a
    /// native `next` that yields the `(i, x)` tuple.  The Opaque
    /// `enumerate` / `Enumerate::next` residuals must not survive, and no
    /// count arithmetic or tuple construction is spelled out in the front.
    #[test]
    fn rewrite_lowers_enumerate_to_the_enumerate_builtin() {
        let (g, opt, _enumer) = build_enumerate_diamond();
        assert_enumerate_lowers_to_builtin(g, opt, ValueType::Ref(None));
    }

    /// Production `for (i, x) in slice.iter().enumerate()` as
    /// `format_missing_err` lowers it: `<[T]>::iter` in its own block,
    /// TraitDefault `["slice", "iter", "Iter", "enumerate"]` in the next,
    /// `Enumerate::next` plus an Option recast in the header, and a Some
    /// arm that recasts to `Option::Some` twice (once per field) before
    /// reading the tuple.
    fn build_production_slice_iter_enumerate() -> (FunctionGraph, Variable) {
        let mut g = FunctionGraph::new("test_production_slice_iter_enumerate");
        let n = g.startblock;
        let container = g
            .push_op_var(
                n,
                OpKind::Call {
                    target: CallTarget::function_path(["some", "container", "make"]),
                    args: Vec::new(),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let it = g
            .push_op_var(
                n,
                OpKind::Call {
                    target: CallTarget::function_path(["core", "slice", "<Impl>", "iter"]),
                    args: crate::model::call_args(vec![container]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();

        let (e, e_args) = g.create_block_with_arg_vars(1);
        let it_e = e_args[0].clone();
        let enumer = g
            .push_op_var(
                e,
                OpKind::Call {
                    target: slice_iter_enumerate_ctor_target(),
                    args: crate::model::call_args(vec![it_e]),
                    result_ty: ValueType::Ref(Some("Enumerate".into())),
                },
                true,
            )
            .unwrap();

        let (h, h_args) = g.create_block_with_arg_vars(1);
        let enumer_h = h_args[0].clone();
        let raw = g
            .push_op_var(
                h,
                OpKind::Call {
                    target: enumerate_impl_next_target(),
                    args: crate::model::call_args(vec![enumer_h.clone()]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let opt = g
            .push_op_var(
                h,
                crate::model::cast_instance_call_result(
                    "Option<(usize,str)>",
                    raw.clone(),
                    ValueType::Ref(Some("Option<(usize,str)>".into())),
                ),
                true,
            )
            .unwrap();

        let (c, c_args) = g.create_block_with_arg_vars(2);
        let opt_c = c_args[0].clone();
        let enumer_c = c_args[1].clone();
        let disc = g
            .push_op_var(
                c,
                OpKind::FieldRead {
                    base: opt_c.clone(),
                    field: FieldDescriptor::new("__discriminant", None),
                    ty: ValueType::Int,
                    pure: true,
                },
                true,
            )
            .unwrap();

        let (some_t, some_args) = g.create_block_with_arg_vars(2);
        let some_opt = some_args[0].clone();
        let some_root = "Option<(usize,str)>::Some";
        let n1 = g
            .push_op_var(
                some_t,
                crate::model::cast_instance_call_result(
                    some_root,
                    some_opt.clone(),
                    ValueType::Ref(Some(some_root.into())),
                ),
                true,
            )
            .unwrap();
        let t1 = g
            .push_op_var(
                some_t,
                OpKind::FieldRead {
                    base: n1,
                    field: FieldDescriptor::new("__pos_0", None),
                    ty: ValueType::Ref(None),
                    pure: false,
                },
                true,
            )
            .unwrap();
        g.push_op_var(
            some_t,
            OpKind::FieldRead {
                base: t1,
                field: FieldDescriptor::new("__pos_0", None),
                ty: ValueType::Unsigned,
                pure: false,
            },
            true,
        );
        let n2 = g
            .push_op_var(
                some_t,
                crate::model::cast_instance_call_result(
                    some_root,
                    some_opt,
                    ValueType::Ref(Some(some_root.into())),
                ),
                true,
            )
            .unwrap();
        let t2 = g
            .push_op_var(
                some_t,
                OpKind::FieldRead {
                    base: n2,
                    field: FieldDescriptor::new("__pos_0", None),
                    ty: ValueType::Ref(None),
                    pure: false,
                },
                true,
            )
            .unwrap();
        g.push_op_var(
            some_t,
            OpKind::FieldRead {
                base: t2,
                field: FieldDescriptor::new("__pos_1", None),
                ty: ValueType::Str,
                pure: false,
            },
            true,
        );
        g.set_return(some_t, None);

        let (none_t, _none_args) = g.create_block_with_arg_vars(1);
        g.set_return(none_t, None);

        g.set_goto(n, e, vec![it]);
        g.set_goto(e, h, vec![enumer]);
        g.set_goto(h, c, vec![opt, enumer_h]);
        g.block_mut(c).exitswitch = Some(ExitSwitch::Value(disc));
        g.block_mut(c).exits = vec![
            Link::new_mixed(
                vec![LinkArg::Value(opt_c.clone())],
                none_t,
                Some(ExitCase::Const(ConstValue::Int(0))),
            )
            .with_prevblock(c),
            Link::new_mixed(
                vec![
                    LinkArg::Value(opt_c.clone()),
                    LinkArg::Value(enumer_c.clone()),
                ],
                some_t,
                Some(ExitCase::Const(ConstValue::Int(1))),
            )
            .with_prevblock(c),
        ];
        (g, raw)
    }

    #[test]
    fn rewrite_lowers_slice_iter_enumerate_from_the_production_op_shape() {
        let (g, raw) = build_production_slice_iter_enumerate();
        assert_enumerate_lowers_to_builtin(g, raw, ValueType::Str);
    }

    /// The tuple's item is the base iterator's item kind.  A list of ints
    /// records `Int`; the Some arm's `.1` read must not stay `Ref`.
    #[test]
    fn enumerate_tuple_element_keeps_base_item_kind() {
        let (mut g, opt, _enumer) = build_enumerate_diamond();
        let (some, payload) = g
            .blocks
            .iter()
            .enumerate()
            .find_map(|(bi, block)| {
                block.operations.iter().find_map(|op| match &op.kind {
                    OpKind::FieldRead { field, .. } if field.name == "__pos_0" => {
                        Some((bi, op.result.clone().unwrap()))
                    }
                    _ => None,
                })
            })
            .expect("some arm");
        let some_id = g.blocks[some].id;
        g.push_op_var(
            some_id,
            OpKind::FieldRead {
                base: payload,
                field: FieldDescriptor::new("__pos_1", Some("Tuple<usize,i64>".into())),
                ty: ValueType::Ref(None),
                pure: false,
            },
            true,
        );
        let rewritten = rewire_next_call_sites(&mut g, &[(opt, ValueType::Int)], None);
        assert_eq!(rewritten, 1, "the enumerate for-loop must fold");
        assert_eq!(
            next_result_ty(&g),
            ValueType::Ref(Some("Tuple<usize,isize>".into()))
        );
        let reads: Vec<(Option<String>, ValueType)> = g.blocks[some]
            .operations
            .iter()
            .filter_map(|op| match &op.kind {
                OpKind::FieldRead { field, ty, .. } if field.name == "__pos_1" => {
                    Some((field.owner_root.clone(), ty.clone()))
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            reads,
            vec![(Some("Tuple<usize,isize>".to_string()), ValueType::Int)]
        );
    }

    /// An Enumerate whose inner iterator is not a list `iter` op stays
    /// residual — packing without the StopIteration diamond would drop
    /// exhaustion.
    #[test]
    fn rewrite_declines_enumerate_over_non_list_inner() {
        let mut g = FunctionGraph::new("test_enumerate_non_list");
        let n = g.startblock;
        let foreign = g
            .push_op_var(
                n,
                OpKind::Call {
                    target: CallTarget::function_path(["foreign", "chars"]),
                    args: Vec::new(),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let enumer = g
            .push_op_var(
                n,
                OpKind::Call {
                    target: enumerate_ctor_target(),
                    args: crate::model::call_args(vec![foreign]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let opt = g
            .push_op_var(
                n,
                OpKind::Call {
                    target: enumerate_next_target(),
                    args: crate::model::call_args(vec![enumer.clone()]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        g.set_return(n, Some(opt.clone()));
        let rewritten = rewire_next_call_sites(&mut g, &[(opt, ValueType::Ref(None))], None);
        assert_eq!(rewritten, 0, "non-list inner must decline");
        assert_eq!(
            count_calls(&g, is_enumerate_next_target),
            1,
            "Enumerate::next residual survives a decline"
        );
        assert_eq!(
            count_calls(&g, is_enumerate_ctor_target),
            1,
            "enumerate ctor is not rewritten on a decline"
        );
    }

    fn iterator_map_call_path() -> crate::parse::CallPath {
        crate::parse::CallPath::from_segments([
            "core", "iter", "traits", "iterator", "Iterator", "map",
        ])
    }

    fn map_ctor_target() -> CallTarget {
        CallTarget::function_path(
            ["core", "iter", "traits", "iterator", "Iterator", "map"]
                .iter()
                .map(|s| (*s).to_string()),
        )
    }

    fn vec_into_iter_map_ctor_target() -> CallTarget {
        CallTarget::function_path(["vec", "into_iter", "IntoIter", "map"])
            .with_resolved_path(iterator_map_call_path())
    }

    fn map_collect_target() -> CallTarget {
        CallTarget::function_path(
            ["iter", "adapters", "map", "Map", "collect"]
                .iter()
                .map(|s| (*s).to_string()),
        )
    }

    fn collect_site(result_var: Variable) -> MapCollectSite {
        MapCollectSite {
            result_var,
            call_once_owner: "test::closure".into(),
            fn_item_segments: None,
            fn_item_ctor: None,
            collects_items: false,
            payload_ty: ValueType::Int,
            payload_class_root: None,
            args_tuple_suffix: "<i64>".into(),
            gc_mut_ref_root: None,
            call_result_ty: ValueType::Ref(None),
            inner_item_ty: ValueType::Int,
            rust_vec_kind: None,
            rust_vec_word_field: None,
            rust_vec_header: None,
        }
    }

    /// `map(it, f).collect()` across two blocks — the Call-terminator
    /// shape Charon emits for an opaque `Iterator::map` then `collect`.
    fn build_map_collect_two_blocks() -> (FunctionGraph, Variable) {
        let mut g = FunctionGraph::new("test_map_collect");
        let n = g.startblock;
        let container = g
            .push_op_var(
                n,
                OpKind::Call {
                    target: CallTarget::function_path(["some", "container", "make"]),
                    args: Vec::new(),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let it = g
            .push_op_var(
                n,
                OpKind::Call {
                    target: iter_target(),
                    args: crate::model::call_args(vec![container]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let env = g.push_op_var(n, OpKind::ConstInt(7), true).unwrap();
        let mapped = g
            .push_op_var(
                n,
                OpKind::Call {
                    target: map_ctor_target(),
                    args: crate::model::call_args(vec![it, env]),
                    result_ty: ValueType::Ref(Some("Map".into())),
                },
                true,
            )
            .unwrap();

        let (a, a_args) = g.create_block_with_arg_vars(1);
        let mapped_a = a_args[0].clone();
        let collected = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: map_collect_target(),
                    args: crate::model::call_args(vec![mapped_a]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let (b, _b_args) = g.create_block_with_arg_vars(1);
        g.set_return(b, None);
        g.set_goto(n, a, vec![mapped.clone()]);
        g.set_goto(a, b, vec![collected.clone()]);
        (g, collected)
    }

    #[test]
    fn map_collect_path_is_recognised() {
        assert!(is_map_collect_target(&map_collect_target()));
        assert!(is_map_collect_target(&CallTarget::function_path([
            "iter",
            "traits",
            "collect",
            "FromIterator",
            "from_iter",
        ])));
        assert!(is_map_collect_target(&CallTarget::function_path([
            "alloc",
            "vec",
            "Vec",
            "from_iter",
        ])));
        assert!(is_map_collect_target(
            &CallTarget::function_path(["vec", "into_iter", "IntoIter", "collect"])
                .with_resolved_path(crate::parse::CallPath::from_segments([
                    "core", "iter", "traits", "iterator", "Iterator", "collect",
                ]))
        ));
        assert!(is_map_collect_target(
            &CallTarget::function_path(["alloc", "vec", "Vec", "from_iter"]).with_resolved_path(
                crate::parse::CallPath::from_segments([
                    "core",
                    "iter",
                    "traits",
                    "collect",
                    "FromIterator",
                    "from_iter",
                ])
            )
        ));
        assert!(is_map_ctor_target(&map_ctor_target()));
        assert!(is_map_ctor_target(&vec_into_iter_map_ctor_target()));
        assert!(is_map_ctor_target(&CallTarget::method(
            "map",
            Some("core::iter::traits::iterator::Iterator".into()),
        )));
        assert!(is_map_ctor_target(
            &CallTarget::synthetic_transparent_struct_ctor(
                vec![
                    "core".into(),
                    "iter".into(),
                    "adapters".into(),
                    "map".into(),
                ],
                "Map",
            )
        ));
        assert!(is_map_ctor_target(
            &CallTarget::synthetic_transparent_struct_ctor(
                vec!["iter".into(), "adapters".into(), "map".into()],
                "Map<I, F>",
            )
        ));
        assert!(is_map_adapter_path("core::iter::adapters::map::Map"));
        assert!(is_map_adapter_path("iter::adapters::map::Map"));
        assert!(!is_map_ctor_target(&CallTarget::method("map", None)));
        assert!(!is_map_ctor_target(&CallTarget::method(
            "map",
            Some("pyre_interpreter::foo::Bar".into()),
        )));
        assert!(!is_map_ctor_target(&CallTarget::function_path([
            "mycrate", "util", "map",
        ])));
        assert!(!is_map_ctor_target(&CallTarget::function_path([
            "vec",
            "into_iter",
            "IntoIter",
            "map",
        ])));
        assert!(!is_map_ctor_target(
            &CallTarget::function_path(["vec", "into_iter", "IntoIter", "map"]).with_resolved_path(
                crate::parse::CallPath::from_segments(["mycrate", "Foo", "map"])
            )
        ));
        assert!(!is_map_ctor_target(
            &CallTarget::synthetic_transparent_struct_ctor(vec!["mycrate".into()], "Map",)
        ));
        assert!(!is_map_ctor_target(&CallTarget::function_path([
            "iter", "Foo", "map",
        ])));
        assert!(!is_map_collect_target(&CallTarget::function_path([
            "iter", "Foo", "collect",
        ])));
        assert!(!is_map_collect_target(&CallTarget::function_path([
            "alloc",
            "vec",
            "Vec",
            "<impl core::clone::Clone>",
            "from_iter",
        ])));
        assert!(!is_map_collect_target(&iter_target()));
        assert!(!is_map_collect_target(&CallTarget::method("collect", None)));
        assert!(!is_map_collect_target(&CallTarget::function_path([
            "my_mod", "collect",
        ])));
        assert!(!is_map_collect_target(&CallTarget::function_path([
            "collections",
            "HashMap",
            "collect",
        ])));
        assert!(!is_map_adapter_path(
            "core::iter::adapters::filter_map::FilterMap"
        ));
        assert!(is_vec_into_iter_segments(&[
            "vec".into(),
            "<Impl>".into(),
            "into_iter".into(),
        ]));
        assert!(is_vec_into_iter_segments(&[
            "alloc".into(),
            "vec".into(),
            "<Impl>".into(),
            "into_iter".into(),
        ]));
        assert!(!is_vec_into_iter_segments(&[
            "hashbrown".into(),
            "HashMap".into(),
            "into_iter".into(),
        ]));
        assert!(
            !is_vec_into_iter_segments(&[
                "other".into(),
                "vec".into(),
                "Cursor".into(),
                "into_iter".into(),
            ]),
            "a path that only contains a vec segment is not alloc::vec::Vec"
        );
    }

    fn originates_from_into_iter_target(target: CallTarget) -> bool {
        let mut g = FunctionGraph::new("probe_into_iter");
        let n = g.startblock;
        let container = g.push_op_var(n, OpKind::ConstInt(0), true).unwrap();
        let it = g
            .push_op_var(
                n,
                OpKind::Call {
                    target,
                    args: crate::model::call_args(vec![container]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        originates_from_iter_op(&g, &it)
    }

    #[test]
    fn vec_into_iter_probe_rejects_other_vec_cursor() {
        assert!(originates_from_into_iter_target(vec_into_iter_target()));
        assert!(originates_from_into_iter_target(CallTarget::function_path(
            ["alloc", "vec", "<Impl>", "into_iter",]
        )));
        assert!(
            !originates_from_into_iter_target(CallTarget::function_path([
                "other",
                "vec",
                "Cursor",
                "into_iter",
            ])),
            "other::vec::Cursor::into_iter is not a list iterator"
        );
        assert!(originates_from_into_iter_target(CallTarget::method(
            "into_iter",
            Some("vec::Vec".into()),
        )));
        assert!(originates_from_into_iter_target(CallTarget::method(
            "into_iter",
            Some("alloc::vec::Vec".into()),
        )));
        assert!(originates_from_into_iter_target(CallTarget::method(
            "into_iter",
            Some("vec::Vec<i64>".into()),
        )));
        assert!(
            !originates_from_into_iter_target(CallTarget::method(
                "into_iter",
                Some("other::vec::Cursor".into()),
            )),
            "Method into_iter on other::vec::Cursor is not a list iterator"
        );
    }

    /// The `map` constructor is in the predecessor of the collect block.
    /// An assignment in the collect block would be orphaned when that
    /// predecessor's exit is redirected at the loop header, so the
    /// rewrite declines and the assignment stays reachable from the start.
    #[test]
    fn rewrite_keeps_an_assignment_before_map_collect() {
        let (mut g, collected) = build_map_collect_two_blocks();
        let collect_block = g
            .blocks
            .iter()
            .position(|block| {
                block.operations.iter().any(|op| {
                    matches!(
                        &op.kind,
                        OpKind::Call { target, .. } if is_map_collect_target(target)
                    )
                })
            })
            .expect("collect block");
        let kept = g.alloc_value_var();
        g.blocks[collect_block].operations.insert(
            0,
            SpaceOperation {
                result: Some(kept),
                kind: OpKind::ConstInt(11),
            },
        );
        let nexts = rewire_map_collect_sites(&mut g, &[collect_site(collected)]);
        assert!(
            nexts.is_empty(),
            "an assignment in the orphaned collect block must decline"
        );
        assert!(
            reachable_from_start(&g).iter().any(|block| {
                g.blocks[*block]
                    .operations
                    .iter()
                    .any(|op| matches!(op.kind, OpKind::ConstInt(11)))
            }),
            "the assignment before Map::collect stays reachable"
        );
        assert_eq!(
            count_calls(&g, is_map_collect_target),
            1,
            "Map::collect residual survives the decline"
        );
    }

    /// `xs.iter().map(f).collect()` becomes `Vec::new` + `next` +
    /// `call_once` + `Vec::push`.  The Opaque map/collect residuals
    /// must not survive, and the inner list iterator must be the
    /// `next` operand so `front::iter_next` can fold it.
    #[test]
    fn rewrite_lowers_map_collect_to_next_call_once_push() {
        let (mut g, collected) = build_map_collect_two_blocks();
        let nexts = rewire_map_collect_sites(&mut g, &[collect_site(collected)]);
        assert_eq!(nexts.len(), 1, "the map.collect chain must fold");
        assert_eq!(
            count_calls(&g, is_map_collect_target),
            0,
            "Map::collect residual must be gone"
        );
        assert_eq!(
            count_calls(&g, is_map_ctor_target),
            0,
            "Iterator::map residual must be gone"
        );
        assert_eq!(
            count_calls(&g, |t| matches!(
                t,
                CallTarget::FunctionPath { segments, .. }
                    if segments == &["vec".to_string(), "Vec".to_string(), "new".to_string()]
            )),
            1,
            "one Vec::new accumulator"
        );
        assert_eq!(
            count_calls(&g, |t| matches!(
                t,
                CallTarget::FunctionPath { segments, .. }
                    if segments == &["vec".to_string(), "Vec".to_string(), "push".to_string()]
            )),
            1,
            "one Vec::push on the Some arm"
        );
        assert_eq!(
            count_calls(
                &g,
                |t| matches!(t, CallTarget::Method { name, .. } if name == "call_mut")
            ),
            1,
            "the Some arm calls the closure through call_mut"
        );
        assert_eq!(
            count_calls(
                &g,
                |t| matches!(t, CallTarget::Method { name, .. } if name == "next")
            ),
            1,
            "synthesized next on the inner iterator"
        );
        let folded = rewire_next_call_sites(&mut g, &nexts, None);
        assert_eq!(folded, 1, "the synthesized next diamond must fold");
        assert_eq!(
            count_calls(&g, |t| matches!(
                t,
                CallTarget::FunctionPath { segments, .. } if segments == &["__iter_next".to_string()]
            )),
            1,
            "native next op on the inner list iterator"
        );
        assert!(
            matches!(
                g.blocks.iter().find(|b| {
                    b.operations.iter().any(|op| {
                        matches!(
                            &op.kind,
                            OpKind::Call {
                                target: CallTarget::FunctionPath { segments, .. },
                                ..
                            } if segments == &["__iter_next".to_string()]
                        )
                    })
                }),
                Some(b) if matches!(b.exitswitch, Some(ExitSwitch::LastException))
            ),
            "inner next closes with StopIteration"
        );
    }

    /// A one-word `Vec<U>` collect allocates the raw header and appends
    /// through `ll_vec_*`. The GC `vec::Vec::{new,push}` list stays the
    /// path when `rust_vec_kind` is absent.
    #[test]
    fn rewrite_lowers_word_vec_map_collect_to_ll_vec_helpers() {
        use majit_ir::rvec::{VecItemKind, VecOp, vec_helper_path};
        let (mut g, collected) = build_map_collect_two_blocks();
        let mut site = collect_site(collected);
        site.rust_vec_kind = Some(VecItemKind::Ref);
        let nexts = rewire_map_collect_sites(&mut g, &[site]);
        assert_eq!(nexts.len(), 1, "the map.collect chain must fold");
        let new_path = vec_helper_path(VecOp::NewEmpty, VecItemKind::Ref)
            .split("::")
            .map(str::to_string)
            .collect::<Vec<_>>();
        let append_path = vec_helper_path(VecOp::Append, VecItemKind::Ref)
            .split("::")
            .map(str::to_string)
            .collect::<Vec<_>>();
        assert_eq!(
            count_calls(&g, |t| matches!(
                t,
                CallTarget::FunctionPath { segments, .. } if segments == &new_path
            )),
            1,
            "one ll_vec_newemptylist_r accumulator"
        );
        assert_eq!(
            call_result_tys(&g, |t| matches!(
                t,
                CallTarget::FunctionPath { segments, .. } if segments == &new_path
            )),
            vec![ValueType::Int],
            "the raw header is an int"
        );
        assert_eq!(
            count_calls(&g, |t| matches!(
                t,
                CallTarget::FunctionPath { segments, .. } if segments == &append_path
            )),
            1,
            "one ll_vec_append_r on the Some arm"
        );
        assert_eq!(
            count_calls(&g, |t| matches!(
                t,
                CallTarget::FunctionPath { segments, .. }
                    if segments == &["vec".to_string(), "Vec".to_string(), "new".to_string()]
                        || segments == &["vec".to_string(), "Vec".to_string(), "push".to_string()]
            )),
            0,
            "a one-word collect does not allocate a GC list"
        );
    }

    /// An adapter whose inner iterator is not a list `iter` and not a
    /// Range stays residual — synthesizing `next` without the
    /// StopIteration diamond would drop exhaustion.
    #[test]
    fn rewrite_declines_map_collect_over_non_list_inner() {
        let mut g = FunctionGraph::new("test_map_collect_non_list");
        let n = g.startblock;
        let foreign = g
            .push_op_var(
                n,
                OpKind::Call {
                    target: CallTarget::function_path(["foreign", "chars"]),
                    args: Vec::new(),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let env = g.push_op_var(n, OpKind::ConstInt(7), true).unwrap();
        let mapped = g
            .push_op_var(
                n,
                OpKind::Call {
                    target: map_ctor_target(),
                    args: crate::model::call_args(vec![foreign, env]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let (a, a_args) = g.create_block_with_arg_vars(1);
        let mapped_a = a_args[0].clone();
        let collected = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: map_collect_target(),
                    args: crate::model::call_args(vec![mapped_a]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        g.set_goto(n, a, vec![mapped]);
        g.set_return(a, Some(collected.clone()));
        let nexts = rewire_map_collect_sites(&mut g, &[collect_site(collected)]);
        assert!(nexts.is_empty(), "non-list inner must decline");
        assert_eq!(
            count_calls(&g, is_map_collect_target),
            1,
            "Map::collect residual survives a decline"
        );
        assert_eq!(
            count_calls(&g, is_map_ctor_target),
            1,
            "Iterator::map residual survives a decline"
        );
    }

    /// Empty `call_once_owner` means the capture could not name a
    /// concrete closure ADT.  The rewrite must not guess a callee.
    #[test]
    fn rewrite_declines_when_closure_env_is_not_a_concrete_adt() {
        let (mut g, collected) = build_map_collect_two_blocks();
        let mut site = collect_site(collected);
        site.call_once_owner.clear();
        let nexts = rewire_map_collect_sites(&mut g, &[site]);
        assert!(nexts.is_empty(), "missing call_once owner must decline");
        assert_eq!(
            count_calls(&g, is_map_collect_target),
            1,
            "Map::collect residual survives a missing closure ADT"
        );
    }

    fn vec_into_iter_target() -> CallTarget {
        CallTarget::function_path(["vec", "<Impl>", "into_iter"])
    }

    fn fn_item_target() -> CallTarget {
        CallTarget::function_path(["test", "pin_slot"])
    }

    /// `xs.into_iter().map(named_fn).collect()` — Vec `IntoIter` inner,
    /// function-item callee. The loop calls the fn item per item
    /// (`FunctionReprBase.call`) and `ll_append`s into the result Vec.
    #[test]
    fn rewrite_lowers_vec_into_iter_fn_item_map_collect() {
        let mut g = FunctionGraph::new("test_vec_into_iter_fn_item_map_collect");
        let n = g.startblock;
        let container = g
            .push_op_var(
                n,
                OpKind::Call {
                    target: CallTarget::function_path(["some", "container", "make"]),
                    args: Vec::new(),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let it = g
            .push_op_var(
                n,
                OpKind::Call {
                    target: vec_into_iter_target(),
                    args: crate::model::call_args(vec![container]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let env = g.push_op_var(n, OpKind::ConstInt(7), true).unwrap();
        let mapped = g
            .push_op_var(
                n,
                OpKind::Call {
                    target: vec_into_iter_map_ctor_target(),
                    args: crate::model::call_args(vec![it, env]),
                    result_ty: ValueType::Ref(Some("Map".into())),
                },
                true,
            )
            .unwrap();
        let (a, a_args) = g.create_block_with_arg_vars(1);
        let mapped_a = a_args[0].clone();
        let collected = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: map_collect_target(),
                    args: crate::model::call_args(vec![mapped_a]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let (b, _b_args) = g.create_block_with_arg_vars(1);
        g.set_return(b, None);
        g.set_goto(n, a, vec![mapped.clone()]);
        g.set_goto(a, b, vec![collected.clone()]);

        let mut site = collect_site(collected);
        site.call_once_owner.clear();
        site.fn_item_segments = Some(vec!["test".into(), "pin_slot".into()]);
        let nexts = rewire_map_collect_sites(&mut g, &[site]);
        assert_eq!(
            nexts.len(),
            1,
            "Vec IntoIter + fn-item map.collect must fold"
        );
        assert_eq!(
            count_calls(&g, is_map_collect_target),
            0,
            "Map::collect residual must be gone"
        );
        assert_eq!(
            count_calls(&g, is_map_ctor_target),
            0,
            "IntoIter::map residual must be gone"
        );
        assert_eq!(
            count_calls(
                &g,
                |t| matches!(t, CallTarget::Method { name, .. } if name == "call_mut")
            ),
            0,
            "a function item is not called through call_mut"
        );
        assert_eq!(
            count_calls(&g, |t| *t == fn_item_target()),
            1,
            "the Some arm calls the function item directly"
        );
        let fn_item_args = g
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .find_map(|op| match &op.kind {
                OpKind::Call { target, args, .. } if *target == fn_item_target() => {
                    Some(args.len())
                }
                _ => None,
            })
            .expect("fn-item call");
        assert_eq!(fn_item_args, 1, "the fn item is called with the item");
        assert_eq!(
            count_calls(&g, |t| matches!(
                t,
                CallTarget::FunctionPath { segments, .. }
                    if segments == &["vec".to_string(), "Vec".to_string(), "push".to_string()]
            )),
            1,
            "one Vec::push on the Some arm"
        );
        assert_eq!(
            count_calls(
                &g,
                |t| matches!(t, CallTarget::Method { name, .. } if name == "next")
            ),
            1,
            "synthesized next on the Vec IntoIter"
        );
        let next_arg = g
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .find_map(|op| match &op.kind {
                OpKind::Call {
                    target: CallTarget::Method { name, .. },
                    args,
                    ..
                } if name == "next" => args.first().cloned(),
                _ => None,
            })
            .expect("synthesized next");
        assert!(
            originates_from_iter_op(&g, &next_arg.into_variable()),
            "Vec into_iter is a list-iterator origin"
        );
        let folded = rewire_next_call_sites(&mut g, &nexts, None);
        assert_eq!(folded, 1, "the synthesized next diamond must fold");
        assert_eq!(
            count_calls(&g, |t| matches!(
                t,
                CallTarget::FunctionPath { segments, .. } if segments == &["__iter_next".to_string()]
            )),
            1,
            "native next op on the Vec IntoIter"
        );
    }

    /// `.map(Wrapper).collect()` — a tuple-struct constructor function
    /// item has no graph (`AdtConstructor`). The loop body builds the
    /// aggregate (`constructor_fn_item_shape` / `ClassDesc.pycall`)
    /// instead of a direct `Call(FunctionPath)`.
    #[test]
    fn rewrite_lowers_vec_into_iter_constructor_fn_item_map_collect() {
        let mut g = FunctionGraph::new("test_vec_into_iter_ctor_fn_item_map_collect");
        let n = g.startblock;
        let container = g
            .push_op_var(
                n,
                OpKind::Call {
                    target: CallTarget::function_path(["some", "container", "make"]),
                    args: Vec::new(),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let it = g
            .push_op_var(
                n,
                OpKind::Call {
                    target: vec_into_iter_target(),
                    args: crate::model::call_args(vec![container]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let env = g.push_op_var(n, OpKind::ConstInt(7), true).unwrap();
        let mapped = g
            .push_op_var(
                n,
                OpKind::Call {
                    target: vec_into_iter_map_ctor_target(),
                    args: crate::model::call_args(vec![it, env]),
                    result_ty: ValueType::Ref(Some("Map".into())),
                },
                true,
            )
            .unwrap();
        let (a, a_args) = g.create_block_with_arg_vars(1);
        let mapped_a = a_args[0].clone();
        let collected = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: map_collect_target(),
                    args: crate::model::call_args(vec![mapped_a]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let (b, _b_args) = g.create_block_with_arg_vars(1);
        g.set_return(b, None);
        g.set_goto(n, a, vec![mapped.clone()]);
        g.set_goto(a, b, vec![collected.clone()]);

        let mut site = collect_site(collected);
        site.call_once_owner.clear();
        site.fn_item_segments = Some(vec!["test".into(), "Wrapper".into()]);
        site.fn_item_ctor = Some(crate::front::mir::AggregateShape::Operand {
            index: 0,
            transparent: true,
        });
        let nexts = rewire_map_collect_sites(&mut g, &[site]);
        assert_eq!(
            nexts.len(),
            1,
            "Vec IntoIter + constructor fn-item map.collect must fold"
        );
        assert_eq!(
            count_calls(&g, is_map_collect_target),
            0,
            "Map::collect residual must be gone"
        );
        assert_eq!(
            count_calls(
                &g,
                |t| matches!(t, CallTarget::Method { name, .. } if name == "call_mut")
            ),
            0,
            "a constructor function item is not called through call_mut"
        );
        assert_eq!(
            count_calls(&g, |t| matches!(
                t,
                CallTarget::FunctionPath { segments, .. }
                    if segments.last().map(String::as_str) == Some("Wrapper")
            )),
            0,
            "an AdtConstructor has no graph to call"
        );
        assert_eq!(
            count_calls(&g, |t| matches!(
                t,
                CallTarget::FunctionPath { segments, .. }
                    if segments == &["vec".to_string(), "Vec".to_string(), "push".to_string()]
            )),
            1,
            "one Vec::push on the Some arm"
        );
    }

    /// A `Vec<usize>` map-collect keeps `r_uint` through the mapped call
    /// and the accumulator. `newrustvec_item_lltype` reads the stamped
    /// header (`lltype.py` `malloc`); `usize` is `Unsigned` (`rint.py`
    /// `unsigned_repr`) so `ll_getitem` (`rlist.py`) yields `r_uint`.
    #[test]
    fn rewrite_keeps_unsigned_item_on_usize_map_collect() {
        use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
        use crate::translator::rtyper::rrustvec::rust_vec_item_lltype;
        use majit_ir::rvec::{VecItemKind, VecOp, vec_helper_path};

        let (mut g, collected) = build_map_collect_two_blocks();
        let mut site = collect_site(collected);
        site.call_once_owner.clear();
        site.fn_item_segments = Some(vec!["test".into(), "pin_slot".into()]);
        site.call_result_ty = ValueType::Unsigned;
        site.rust_vec_kind = Some(VecItemKind::Int);
        site.rust_vec_header = Some(int_vec_header("usize"));
        let nexts = rewire_map_collect_sites(&mut g, &[site]);
        assert_eq!(nexts.len(), 1, "usize map.collect must fold");
        assert_eq!(
            call_result_tys(&g, |t| *t == fn_item_target()),
            vec![ValueType::Unsigned],
            "the fn-item result stays Unsigned"
        );
        let new_path = vec_helper_path(VecOp::NewEmpty, VecItemKind::Int)
            .split("::")
            .map(str::to_string)
            .collect::<Vec<_>>();
        let header = g
            .blocks
            .iter()
            .flat_map(|b| &b.operations)
            .find_map(|op| match &op.kind {
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if segments == &new_path => op.result.clone(),
                _ => None,
            })
            .expect("ll_vec_newemptylist_i accumulator");
        let header_ty = header.concretetype().expect("the header is stamped");
        assert_eq!(
            rust_vec_item_lltype(&header_ty).expect("RustVec item lltype"),
            &LowLevelType::Unsigned,
            "Vec<usize> items stay Array(Unsigned)"
        );

        let (mut g, collected) = build_map_collect_two_blocks();
        let mut site = collect_site(collected);
        site.call_result_ty = ValueType::Unsigned;
        site.rust_vec_kind = Some(VecItemKind::Int);
        site.rust_vec_header = Some(int_vec_header("usize"));
        let nexts = rewire_map_collect_sites(&mut g, &[site]);
        assert_eq!(nexts.len(), 1, "closure usize map.collect must fold");
        let header = g
            .blocks
            .iter()
            .flat_map(|b| &b.operations)
            .find_map(|op| match &op.kind {
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if segments == &new_path => op.result.clone(),
                _ => None,
            })
            .expect("ll_vec_newemptylist_i accumulator");
        let header_ty = header.concretetype().expect("the header is stamped");
        assert_eq!(
            rust_vec_item_lltype(&header_ty).expect("RustVec item lltype"),
            &LowLevelType::Unsigned,
            "closure-path Vec<usize> items stay Array(Unsigned)"
        );
    }

    fn int_vec_header(item: &str) -> crate::translator::rtyper::lltypesystem::lltype::LowLevelType {
        crate::front::mir::rust_vec_header_lltype(
            majit_ir::rvec::VecItemKind::Int,
            Some(item),
            None,
            &Default::default(),
        )
    }

    /// `call_result_ty` is Unsigned for every unsigned width; the header
    /// follows the Vec's real item (`rint.py` `unsigned_repr` is only the
    /// machine-word unsigned).
    #[test]
    fn stamp_collect_rust_vec_uses_item_spelling_not_unsigned_guess() {
        use majit_ir::rvec::VecItemKind;
        let kind = VecItemKind::Int;
        let var = Variable::new();
        let mut site = collect_site(var.clone());
        site.call_result_ty = ValueType::Unsigned;
        site.rust_vec_kind = Some(kind);
        site.rust_vec_header = Some(int_vec_header("u32"));
        stamp_collect_rust_vec(&var, &site);
        assert_eq!(
            var.concretetype(),
            Some(int_vec_header("u32")),
            "Vec<u32> header follows the u32 item, not the Unsigned guess"
        );

        let var = Variable::new();
        let mut site = collect_site(var.clone());
        site.call_result_ty = ValueType::Unsigned;
        site.rust_vec_kind = Some(kind);
        site.rust_vec_header = Some(int_vec_header("usize"));
        stamp_collect_rust_vec(&var, &site);
        assert_eq!(
            var.concretetype(),
            Some(int_vec_header("usize")),
            "Vec<usize> header stays the machine-word unsigned"
        );
    }

    /// The collect continuation may forward several live values besides
    /// the Vec.  Each A-scope slot must keep a matching `done` input —
    /// collapsing duplicate M-scope images used to index past that vec
    /// inside `reproduce_exit_args`.
    #[test]
    fn rewrite_threads_extra_live_values_to_the_continuation() {
        let mut g = FunctionGraph::new("test_map_collect_carried");
        let n = g.startblock;
        let container = g
            .push_op_var(
                n,
                OpKind::Call {
                    target: CallTarget::function_path(["some", "container", "make"]),
                    args: Vec::new(),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let it = g
            .push_op_var(
                n,
                OpKind::Call {
                    target: iter_target(),
                    args: crate::model::call_args(vec![container]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let env = g.push_op_var(n, OpKind::ConstInt(7), true).unwrap();
        let extra = g.push_op_var(n, OpKind::ConstInt(9), true).unwrap();
        let mapped = g
            .push_op_var(
                n,
                OpKind::Call {
                    target: map_ctor_target(),
                    args: crate::model::call_args(vec![it, env]),
                    result_ty: ValueType::Ref(Some("Map".into())),
                },
                true,
            )
            .unwrap();

        let (a, a_args) = g.create_block_with_arg_vars(2);
        let mapped_a = a_args[0].clone();
        let extra_a = a_args[1].clone();
        let collected = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: map_collect_target(),
                    args: crate::model::call_args(vec![mapped_a]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let (b, _b_args) = g.create_block_with_arg_vars(2);
        g.set_return(b, None);
        g.set_goto(n, a, vec![mapped, extra]);
        g.set_goto(a, b, vec![collected.clone(), extra_a]);
        let nexts = rewire_map_collect_sites(&mut g, &[collect_site(collected)]);
        assert_eq!(
            nexts.len(),
            1,
            "extra live values must not decline the rewrite"
        );
        assert_eq!(
            count_calls(&g, is_map_collect_target),
            0,
            "Map::collect residual must be gone"
        );
    }

    fn reachable_from_start(g: &FunctionGraph) -> Vec<usize> {
        let mut seen = vec![false; g.blocks.len()];
        let mut stack = vec![g.startblock.0];
        while let Some(block) = stack.pop() {
            if seen.get(block).copied().unwrap_or(true) {
                continue;
            }
            seen[block] = true;
            for link in &g.blocks[block].exits {
                stack.push(link.target.0);
            }
        }
        seen.iter()
            .enumerate()
            .filter_map(|(i, on)| on.then_some(i))
            .collect()
    }

    /// `for _ in xs.iter().enumerate()` never reads the Some payload.
    /// The rewrite still folds, and the tuple carries the inner item type.
    #[test]
    fn rewrite_enumerate_unread_payload_packs_item_type() {
        let (mut g, opt, _) = build_enumerate_diamond();
        let some = g
            .blocks
            .iter()
            .position(|block| {
                block.operations.iter().any(|op| {
                    matches!(&op.kind, OpKind::FieldRead { field, .. } if field.name == "__pos_0")
                })
            })
            .expect("some arm");
        let some_id = g.blocks[some].id;
        g.blocks[some].operations.clear();
        g.set_return(some_id, None);
        let rewritten = rewire_next_call_sites(&mut g, &[(opt, ValueType::Int)], None);
        assert_eq!(rewritten, 1, "an unread Some payload still folds");
        assert_eq!(
            next_result_ty(&g),
            ValueType::Ref(Some("Tuple<usize,isize>".into())),
            "next yields the tuple of the inner item type"
        );
        assert_eq!(
            count_calls(&g, is_enumerate_next_target),
            0,
            "Enumerate::next residual must be gone"
        );
    }

    /// Two enumerate sites with different item types do not share a tuple owner.
    #[test]
    fn two_enumerate_item_types_keep_distinct_owners() {
        let mut g = FunctionGraph::new("two_enumerate_items");
        let mut bases = Vec::new();
        for _ in 0..2 {
            let (b, a) = g.create_block_with_arg_vars(1);
            g.push_op_var(
                b,
                OpKind::FieldRead {
                    base: a[0].clone(),
                    field: FieldDescriptor::new("__pos_1", None),
                    ty: ValueType::Ref(None),
                    pure: false,
                },
                true,
            );
            bases.push((b, a[0].clone()));
        }
        paint_enumerate_tuple_reads(&mut g, bases[0].0.0, &bases[0].1, &ValueType::Int);
        paint_enumerate_tuple_reads(&mut g, bases[1].0.0, &bases[1].1, &ValueType::Str);
        let owners: Vec<String> = g
            .blocks
            .iter()
            .flat_map(|b| &b.operations)
            .filter_map(|op| match &op.kind {
                OpKind::FieldRead { field, .. } if field.name == "__pos_1" => {
                    field.owner_root.clone()
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            owners,
            vec![
                "Tuple<usize,isize>".to_string(),
                "Tuple<usize,String>".to_string()
            ]
        );
    }

    /// A successor that reads `__pos_0` of the forwarded Option is a live
    /// use of the Some payload the fold does not rewrite: decline.
    #[test]
    fn rewrite_declines_forward_into_a_reading_successor() {
        let (mut g, opt, _) = build_enumerate_diamond();
        let some = g
            .blocks
            .iter()
            .position(|block| {
                block.operations.iter().any(|op| {
                    matches!(&op.kind, OpKind::FieldRead { field, .. } if field.name == "__pos_0")
                })
            })
            .expect("some arm");
        let carrier = g.blocks[some].inputargs[0].clone();
        let some_id = g.blocks[some].id;
        let (succ, succ_args) = g.create_block_with_arg_vars(1);
        g.push_op_var(
            succ,
            OpKind::FieldRead {
                base: succ_args[0].clone(),
                field: FieldDescriptor::new("__pos_0", None),
                ty: ValueType::Unsigned,
                pure: false,
            },
            true,
        )
        .unwrap();
        g.set_return(succ, None);
        g.block_mut(some_id).exits = vec![
            Link::new_mixed(vec![LinkArg::Value(carrier)], succ, None).with_prevblock(some_id),
        ];
        let rewritten = rewire_next_call_sites(&mut g, &[(opt, ValueType::Str)], None);
        assert_eq!(rewritten, 0, "a live forward of the payload must decline");
        assert_eq!(count_calls(&g, is_enumerate_ctor_target), 1);
        assert_eq!(count_calls(&g, is_enumerate_marker), 0);
    }

    /// An `Enumerate { iter, count: 0 }` aggregate built before the `iter`
    /// op in the same block: removing it must not shift the marker onto
    /// the wrong op.
    #[test]
    fn rewrite_handles_an_aggregate_built_before_the_iter_op() {
        let (mut g, opt, enumer) = build_enumerate_diamond();
        let n = g.startblock.0;
        let ops = std::mem::take(&mut g.blocks[n].operations);
        let (container_op, iter_op) = (ops[0].clone(), ops[1].clone());
        let container = container_op.result.clone().unwrap();
        let it = iter_op.result.clone().unwrap();
        g.blocks[n].operations = vec![
            container_op,
            SpaceOperation {
                result: Some(enumer.clone()),
                kind: OpKind::Call {
                    target: CallTarget::synthetic_transparent_struct_ctor(
                        vec!["Enumerate".to_string()],
                        "Enumerate",
                    ),
                    args: Vec::new(),
                    result_ty: ValueType::Ref(Some("Enumerate".into())),
                },
            },
            SpaceOperation {
                result: None,
                kind: OpKind::FieldWrite {
                    base: enumer.clone(),
                    field: FieldDescriptor::new("count", Some("Enumerate".into())),
                    value: LinkArg::from(ConstValue::Int(0)),
                    ty: ValueType::Unsigned,
                },
            },
            iter_op,
            SpaceOperation {
                result: None,
                kind: OpKind::FieldWrite {
                    base: enumer.clone(),
                    field: FieldDescriptor::new("iter", Some("Enumerate".into())),
                    value: LinkArg::Value(it.clone()),
                    ty: ValueType::Ref(None),
                },
            },
        ];
        let rewritten = rewire_next_call_sites(&mut g, &[(opt, ValueType::Int)], None);
        assert_eq!(rewritten, 1, "the aggregate enumerate folds");
        let ops = &g.blocks[n].operations;
        assert_eq!(ops.len(), 3, "{ops:#?}");
        let marker = ops[1].result.clone().unwrap();
        assert!(matches!(
            &ops[1].kind,
            OpKind::Call { target, args, .. }
                if is_enumerate_marker(target)
                    && args == &crate::model::call_args(vec![container])
        ));
        assert_eq!(ops[2].result.as_ref(), Some(&it));
        assert!(matches!(
            &ops[2].kind,
            OpKind::Call { target, args, .. }
                if *target == iter_target() && args == &crate::model::call_args(vec![marker])
        ));
        assert!(
            g.blocks[n].exits[0]
                .args
                .iter()
                .all(|a| !matches!(a, LinkArg::Value(v) if *v == enumer)),
            "the adapter value is renamed onto the iterator"
        );
    }

    /// Another reader of the adapter value would see the enumerate
    /// iterator after the rewrite: decline.
    #[test]
    fn rewrite_declines_an_enumerate_value_read_elsewhere() {
        let (mut g, opt, enumer) = build_enumerate_diamond();
        let n = g.startblock;
        g.push_op_var(
            n,
            OpKind::Call {
                target: CallTarget::function_path(["uses", "adapter"]),
                args: crate::model::call_args(vec![enumer]),
                result_ty: ValueType::Void,
            },
            false,
        );
        let rewritten = rewire_next_call_sites(&mut g, &[(opt, ValueType::Int)], None);
        assert_eq!(rewritten, 0, "a second reader must decline");
        assert_eq!(count_calls(&g, is_enumerate_ctor_target), 1);
        assert_eq!(count_calls(&g, is_enumerate_marker), 0);
    }

    /// `Enumerate::next` reading the constructor's value in its own block
    /// reads the renamed iterator afterwards.
    #[test]
    fn rewrite_renames_a_next_reading_the_constructor_value() {
        let (mut g, opt, _) = build_enumerate_diamond();
        let h = g
            .blocks
            .iter()
            .position(|b| {
                b.operations.iter().any(|op| {
                    matches!(&op.kind, OpKind::Call { target, .. } if is_enumerate_next_target(target))
                })
            })
            .expect("next block");
        let container = g.alloc_value_var();
        let it = g.alloc_value_var();
        let e = g.alloc_value_var();
        let mut prefix = vec![
            SpaceOperation {
                result: Some(container.clone()),
                kind: OpKind::Call {
                    target: CallTarget::function_path(["some", "container", "make"]),
                    args: Vec::new(),
                    result_ty: ValueType::Ref(None),
                },
            },
            SpaceOperation {
                result: Some(it.clone()),
                kind: OpKind::Call {
                    target: iter_target(),
                    args: crate::model::call_args(vec![container]),
                    result_ty: ValueType::Ref(None),
                },
            },
            SpaceOperation {
                result: Some(e.clone()),
                kind: OpKind::Call {
                    target: enumerate_ctor_target(),
                    args: crate::model::call_args(vec![it.clone()]),
                    result_ty: ValueType::Ref(None),
                },
            },
        ];
        for op in &mut g.blocks[h].operations {
            if let OpKind::Call { target, args, .. } = &mut op.kind
                && is_enumerate_next_target(target)
            {
                *args = crate::model::call_args(vec![e.clone()]);
            }
        }
        prefix.append(&mut g.blocks[h].operations);
        g.blocks[h].operations = prefix;
        let rewritten = rewire_next_call_sites(&mut g, &[(opt, ValueType::Int)], None);
        assert_eq!(rewritten, 1);
        let next_arg = g.blocks[h]
            .operations
            .iter()
            .find_map(|op| match &op.kind {
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    args,
                    ..
                } if segments == &["__iter_next".to_string()] => Some(args[0].clone()),
                _ => None,
            })
            .expect("native next");
        assert_eq!(next_arg, LinkArg::Value(it));
        assert!(
            g.blocks[h]
                .operations
                .iter()
                .all(|op| op.result.as_ref() != Some(&e)),
            "the constructor is gone"
        );
    }

    /// The `(i, x)` tuple forwarded to a successor keeps that successor's
    /// item reads on the old shape: decline.
    #[test]
    fn rewrite_declines_a_forwarded_tuple() {
        let (mut g, opt, _) = build_enumerate_diamond();
        let (some, payload) = g
            .blocks
            .iter()
            .enumerate()
            .find_map(|(bi, block)| {
                block.operations.iter().find_map(|op| match &op.kind {
                    OpKind::FieldRead { field, .. } if field.name == "__pos_0" => {
                        Some((bi, op.result.clone().unwrap()))
                    }
                    _ => None,
                })
            })
            .expect("some arm");
        let some_id = g.blocks[some].id;
        let (tail, _) = g.create_block_with_arg_vars(1);
        g.set_return(tail, None);
        g.set_goto(some_id, tail, vec![payload]);
        let rewritten = rewire_next_call_sites(&mut g, &[(opt, ValueType::Int)], None);
        assert_eq!(rewritten, 0, "a forwarded tuple must decline");
        assert_eq!(count_calls(&g, is_enumerate_marker), 0);
    }

    /// A merge successor has another predecessor that still passes the old
    /// payload. Painting its `__pos_N` reads would retarget that edge too.
    #[test]
    fn rewrite_declines_forward_into_merge_successor() {
        let (mut g, opt, _) = build_enumerate_diamond();
        let some = g
            .blocks
            .iter()
            .position(|block| {
                block.operations.iter().any(|op| {
                    matches!(&op.kind, OpKind::FieldRead { field, .. } if field.name == "__pos_0")
                })
            })
            .expect("some arm");
        let carrier = g.blocks[some].inputargs[0].clone();
        let some_id = g.blocks[some].id;
        let (succ, succ_args) = g.create_block_with_arg_vars(1);
        g.push_op_var(
            succ,
            OpKind::FieldRead {
                base: succ_args[0].clone(),
                field: FieldDescriptor::new("__pos_0", None),
                ty: ValueType::Unsigned,
                pure: false,
            },
            true,
        )
        .unwrap();
        g.set_return(succ, None);
        let (other, _) = g.create_block_with_arg_vars(0);
        let other_val = g.alloc_value_var();
        g.block_mut(other).exits = vec![
            Link::new_mixed(vec![LinkArg::Value(other_val)], succ, None).with_prevblock(other),
        ];
        g.block_mut(some_id).exits = vec![
            Link::new_mixed(vec![LinkArg::Value(carrier)], succ, None).with_prevblock(some_id),
        ];
        let rewritten = rewire_next_call_sites(&mut g, &[(opt, ValueType::Str)], None);
        assert_eq!(rewritten, 0, "a merge successor must decline");
        assert_eq!(count_calls(&g, is_enumerate_ctor_target), 1);
    }

    /// Switching on the forwarded slot is a use of the old payload shape.
    #[test]
    fn rewrite_declines_successor_switching_on_forwarded_slot() {
        let (mut g, opt, _) = build_enumerate_diamond();
        let some = g
            .blocks
            .iter()
            .position(|block| {
                block.operations.iter().any(|op| {
                    matches!(&op.kind, OpKind::FieldRead { field, .. } if field.name == "__pos_0")
                })
            })
            .expect("some arm");
        let carrier = g.blocks[some].inputargs[0].clone();
        let some_id = g.blocks[some].id;
        let (succ, succ_args) = g.create_block_with_arg_vars(1);
        let received = succ_args[0].clone();
        g.push_op_var(
            succ,
            OpKind::FieldRead {
                base: received.clone(),
                field: FieldDescriptor::new("__pos_0", None),
                ty: ValueType::Unsigned,
                pure: false,
            },
            true,
        )
        .unwrap();
        g.set_return(succ, None);
        g.block_mut(succ).exitswitch = Some(ExitSwitch::Value(received));
        g.block_mut(some_id).exits = vec![
            Link::new_mixed(vec![LinkArg::Value(carrier)], succ, None).with_prevblock(some_id),
        ];
        let rewritten = rewire_next_call_sites(&mut g, &[(opt, ValueType::Str)], None);
        assert_eq!(
            rewritten, 0,
            "an exitswitch on the forwarded slot must decline"
        );
        assert_eq!(count_calls(&g, is_enumerate_ctor_target), 1);
    }

    /// A Some arm that uses the payload slot for something other than
    /// `__pos_0` declines before the enumerate constructor is rewritten.
    #[test]
    fn rewrite_declines_enumerate_payload_used_outside_pos0() {
        let (mut g, opt, _) = build_enumerate_diamond();
        for block in &mut g.blocks {
            for op in &mut block.operations {
                if let OpKind::FieldRead { base, field, .. } = &op.kind
                    && field.name == "__pos_0"
                {
                    let base = base.clone();
                    op.kind = OpKind::Call {
                        target: CallTarget::function_path(["uses", "payload"]),
                        args: crate::model::call_args(vec![base]),
                        result_ty: ValueType::Ref(None),
                    };
                }
            }
        }
        let rewritten = rewire_next_call_sites(&mut g, &[(opt, ValueType::Ref(None))], None);
        assert_eq!(rewritten, 0, "a non-__pos_0 payload use must decline");
        assert_eq!(
            count_calls(&g, is_enumerate_ctor_target),
            1,
            "enumerate ctor is not rewritten on a decline"
        );
        assert_eq!(
            count_calls(&g, is_enumerate_marker),
            0,
            "the enumerate marker is not installed on a decline"
        );
    }

    /// A `__pos_0` read plus a forward of the same carrier is still a
    /// second reference. The rewrite must decline before the constructor
    /// is replaced.
    #[test]
    fn rewrite_declines_enumerate_payload_forwarded_beside_pos0() {
        let (mut g, opt, _) = build_enumerate_diamond();
        let some = g
            .blocks
            .iter()
            .position(|block| {
                block.operations.iter().any(|op| {
                    matches!(&op.kind, OpKind::FieldRead { field, .. } if field.name == "__pos_0")
                })
            })
            .expect("some arm");
        let carrier = g.blocks[some].inputargs[0].clone();
        g.blocks[some].exits[0].args.push(LinkArg::Value(carrier));
        let rewritten = rewire_next_call_sites(&mut g, &[(opt, ValueType::Ref(None))], None);
        assert_eq!(
            rewritten, 0,
            "forwarding the carrier beside __pos_0 must decline"
        );
        assert_eq!(
            count_calls(&g, is_enumerate_ctor_target),
            1,
            "enumerate ctor is not rewritten on a decline"
        );
        assert_eq!(
            count_calls(&g, is_enumerate_marker),
            0,
            "the enumerate marker is not installed on a decline"
        );
    }

    /// A carrier forwarded beside `__pos_0` into a slot no block ever reads
    /// is a dead chain: it is pruned and the enumerate fold goes ahead.
    #[test]
    fn rewrite_prunes_enumerate_payload_forwarded_into_a_dead_slot() {
        let (mut g, opt, _) = build_enumerate_diamond();
        let some = g
            .blocks
            .iter()
            .position(|block| {
                block.operations.iter().any(|op| {
                    matches!(&op.kind, OpKind::FieldRead { field, .. } if field.name == "__pos_0")
                })
            })
            .expect("some arm");
        let carrier = g.blocks[some].inputargs[0].clone();
        let (tail, _tail_args) = g.create_block_with_arg_vars(1);
        g.set_return(tail, None);
        let some_id = g.blocks[some].id;
        g.set_goto(some_id, tail, vec![carrier]);
        let rewritten = rewire_next_call_sites(&mut g, &[(opt, ValueType::Ref(None))], None);
        assert_eq!(
            rewritten, 1,
            "a dead forward of the carrier must not decline"
        );
        assert!(
            g.block(tail).inputargs.is_empty(),
            "the dead slot is pruned from the successor"
        );
        assert!(
            g.blocks[some].exits.iter().all(|link| link.args.is_empty()),
            "the forwarding link drops the pruned slot"
        );
        assert_eq!(count_calls(&g, is_enumerate_ctor_target), 0);
    }

    /// A trailing recast is accepted only when it recasts the collect result.
    #[test]
    fn rewrite_declines_recast_of_a_different_value_after_collect() {
        let (mut g, collected) = build_map_collect_two_blocks();
        let collect_block = g
            .blocks
            .iter()
            .position(|block| {
                block.operations.iter().any(|op| {
                    matches!(
                        &op.kind,
                        OpKind::Call { target, .. } if is_map_collect_target(target)
                    )
                })
            })
            .expect("collect block");
        let other = g.alloc_value_var();
        let narrowed = g.alloc_value_var();
        g.blocks[collect_block].operations.push(SpaceOperation {
            result: Some(narrowed),
            kind: OpKind::Call {
                target: CallTarget::function_path(["__cast_instance_intrinsic"]),
                args: vec![
                    LinkArg::from(other),
                    LinkArg::from(ConstValue::byte_str("Vec")),
                ],
                result_ty: ValueType::Ref(Some("Vec".into())),
            },
        });
        let nexts = rewire_map_collect_sites(&mut g, &[collect_site(collected)]);
        assert!(
            nexts.is_empty(),
            "a recast of some other value must decline"
        );
        assert_eq!(
            count_calls(&g, is_map_collect_target),
            1,
            "Map::collect residual survives a foreign recast"
        );
    }

    /// `(0..n).map(move |_| owned.len()).collect()` reuses one closure.
    /// `FnOnce::call_once` moves the env; the header then reads that moved
    /// value. `FnMut::call_mut` takes a reborrow (`same_as` of the
    /// loop-carried env) and the back edge carries the original env.
    #[test]
    fn map_collect_calls_closure_through_call_mut_reborrow() {
        let (mut g, collected) = build_map_collect_two_blocks();
        let nexts = rewire_map_collect_sites(&mut g, &[collect_site(collected)]);
        assert_eq!(nexts.len(), 1, "the map.collect chain must fold");
        let (name, args) = g
            .blocks
            .iter()
            .flat_map(|b| &b.operations)
            .find_map(|op| match &op.kind {
                OpKind::Call {
                    target: CallTarget::Method { name, .. },
                    args,
                    ..
                } if name == "call_once" || name == "call_mut" => {
                    Some((name.clone(), args.clone()))
                }
                _ => None,
            })
            .expect("the loop body must call the closure");
        assert_eq!(
            name, "call_mut",
            "the closure is FnMut, reused each iteration"
        );
        let receiver = args[0].clone().into_variable();
        let env = g
            .blocks
            .iter()
            .flat_map(|b| &b.operations)
            .find_map(|op| match (&op.kind, &op.result) {
                (OpKind::UnaryOp { op, operand, .. }, Some(result))
                    if op == "same_as" && result == &receiver =>
                {
                    Some(operand.clone())
                }
                _ => None,
            })
            .expect("call_mut receiver must be a reborrow of the loop env");
        assert_ne!(receiver, env, "the reborrow is not the loop-carried env");
        let threads_original = g.blocks.iter().any(|b| {
            b.exits.iter().any(|link| {
                link.args
                    .iter()
                    .any(|arg| matches!(arg, LinkArg::Value(v) if v == &env))
                    && link
                        .args
                        .iter()
                        .all(|arg| !matches!(arg, LinkArg::Value(v) if v == &receiver))
            })
        });
        assert!(
            threads_original,
            "the loop header must carry the original env, not the reborrow"
        );
    }

    /// `(0..n).map(f).collect()` — Charon spells the exclusive range as
    /// `Range<usize>`, matching `front::mir`'s aggregate capture which
    /// strips the suffix. A literal `"Range"` probe left `Range::map` as
    /// an unregistered FunctionPath (`call_args_and_c_profile_args`).
    #[test]
    fn rewrite_lowers_suffixed_range_map_collect() {
        let mut g = FunctionGraph::new("test_range_map_collect");
        let n = g.startblock;
        let range = g
            .push_op_var(
                n,
                OpKind::Call {
                    target: CallTarget::synthetic_transparent_ctor_with_owner(
                        vec!["core".to_string(), "ops".to_string(), "range".to_string()],
                        "Range<usize>".to_string(),
                    ),
                    args: Vec::new(),
                    result_ty: ValueType::Ref(Some("core::ops::range::Range".into())),
                },
                true,
            )
            .unwrap();
        let env = g.push_op_var(n, OpKind::ConstInt(7), true).unwrap();
        let mapped = g
            .push_op_var(
                n,
                OpKind::Call {
                    target: CallTarget::function_path(["ops", "range", "Range", "map"]),
                    args: crate::model::call_args(vec![range, env]),
                    result_ty: ValueType::Ref(Some("Map".into())),
                },
                true,
            )
            .unwrap();
        let collected = g
            .push_op_var(
                n,
                OpKind::Call {
                    target: map_collect_target(),
                    args: crate::model::call_args(vec![mapped]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let (ret, _) = g.create_block_with_arg_vars(1);
        g.set_return(ret, None);
        g.set_goto(n, ret, vec![collected.clone()]);
        let nexts = rewire_map_collect_sites(&mut g, &[collect_site(collected)]);
        assert_eq!(nexts.len(), 1, "Range<usize>.map.collect must fold");
        assert_eq!(
            count_calls(&g, is_map_ctor_target),
            0,
            "Range::map residual must be gone"
        );
    }

    fn iterator_any_target() -> CallTarget {
        CallTarget::function_path(
            ["slice", "iter", "Iter", "any"]
                .iter()
                .map(|s| (*s).to_string()),
        )
    }

    /// Production `trait_default_call_segments` spelling of
    /// `Iterator::any` on `slice::iter::Iter` — the crate-stripped path
    /// plus the impl-identity segment Charon records.
    fn iterator_any_production_target() -> CallTarget {
        CallTarget::function_path(
            [
                "slice",
                "iter",
                "Iter",
                "<impl core::iter::traits::iterator::Iterator<core::slice::iter::Iter<v0>>>",
                "any",
            ]
            .iter()
            .map(|s| (*s).to_string()),
        )
    }

    /// Production `identity_segments` / `FUN_DECL_IDENT` spelling of the
    /// `impl Iterator for slice::iter::Iter` method. `resolved_path` is
    /// this walk; harvest `segments` stay `slice::iter::Iter::any`.
    fn iterator_any_identity_segments_target() -> CallTarget {
        CallTarget::FunctionPath {
            segments: ["slice", "iter", "Iter", "any"]
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            resolved_path: Some(crate::parse::CallPath::from_segments([
                "core",
                "slice",
                "iter",
                "<Impl>",
                "<impl core::iter::traits::iterator::Iterator<core::slice::iter::Iter<v0>>>",
                "any",
            ])),
            fun_decl_id: None,
            generic_rust_args: Vec::new(),
            specialization: crate::parse::GraphSpecialization::Regular,
            is_closure_body: false,
        }
    }

    fn iterator_any_site(result_var: Variable) -> IteratorAnySite {
        IteratorAnySite {
            result_var,
            stop_on: true,
            call_once_owner: "test::closure".into(),
            payload_ty: ValueType::Int,
            payload_class_root: None,
            args_tuple_suffix: "<i64>".into(),
            gc_mut_ref_root: None,
            inner_item_ty: ValueType::Int,
        }
    }

    /// `it.any(f)` across two blocks — the Call-terminator shape Charon
    /// emits for an opaque `Iterator::any`.
    fn build_iterator_any_two_blocks() -> (FunctionGraph, Variable) {
        let mut g = FunctionGraph::new("test_iterator_any");
        let n = g.startblock;
        let container = g
            .push_op_var(
                n,
                OpKind::Call {
                    target: CallTarget::function_path(["some", "container", "make"]),
                    args: Vec::new(),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let it = g
            .push_op_var(
                n,
                OpKind::Call {
                    target: iter_target(),
                    args: crate::model::call_args(vec![container]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let env = g.push_op_var(n, OpKind::ConstInt(7), true).unwrap();
        let (a, a_args) = g.create_block_with_arg_vars(2);
        let it_a = a_args[0].clone();
        let env_a = a_args[1].clone();
        let found = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: iterator_any_target(),
                    args: crate::model::call_args(vec![it_a, env_a]),
                    result_ty: ValueType::Bool,
                },
                true,
            )
            .unwrap();
        let (b, _b_args) = g.create_block_with_arg_vars(1);
        g.set_return(b, None);
        g.set_goto(n, a, vec![it.clone(), env.clone()]);
        g.set_goto(a, b, vec![found.clone()]);
        (g, found)
    }

    #[test]
    fn iterator_any_path_is_recognised() {
        assert!(is_iterator_any_target(&iterator_any_target()));
        assert!(is_iterator_any_target(&iterator_any_production_target()));
        assert!(is_iterator_any_target(&CallTarget::function_path([
            "core", "iter", "traits", "iterator", "Iterator", "any",
        ])));
        assert!(is_iterator_any_target(&CallTarget::method(
            "any",
            Some("core::iter::traits::iterator::Iterator".into()),
        )));
        assert!(!is_iterator_any_target(&CallTarget::method("any", None)));
        assert!(!is_iterator_any_target(&CallTarget::function_path([
            "my_mod", "any",
        ])));
        assert!(!is_iterator_any_target(&map_collect_target()));
        assert!(!is_iterator_any_target(&iter_target()));
        assert!(!is_map_collect_target(&iterator_any_target()));
        assert!(
            is_iterator_any_target(&iterator_any_identity_segments_target()),
            "FUN_DECL_IDENT slice::iter::<Impl>::<impl Iterator<Iter>>::any is Iterator::any"
        );
    }

    fn iterator_skip_harvest_target() -> CallTarget {
        CallTarget::function_path(
            ["slice", "iter", "IterMut", "skip"]
                .iter()
                .map(|s| (*s).to_string()),
        )
    }

    fn iterator_skip_identity_target() -> CallTarget {
        CallTarget::FunctionPath {
            segments: ["slice", "iter", "IterMut", "skip"]
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            resolved_path: Some(crate::parse::CallPath::from_segments([
                "core", "iter", "traits", "iterator", "Iterator", "skip",
            ])),
            fun_decl_id: None,
            generic_rust_args: Vec::new(),
            specialization: crate::parse::GraphSpecialization::Regular,
            is_closure_body: false,
        }
    }

    fn iterator_skip_placeholder_target() -> CallTarget {
        CallTarget::FunctionPath {
            segments: ["slice", "iter", "IterMut", "skip"]
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            resolved_path: Some(crate::parse::CallPath::from_segments([
                "core", "iter", "traits", "iterator", "<Impl>", "skip",
            ])),
            fun_decl_id: None,
            generic_rust_args: Vec::new(),
            specialization: crate::parse::GraphSpecialization::Regular,
            is_closure_body: false,
        }
    }

    #[test]
    fn iterator_skip_path_is_recognised() {
        assert!(
            is_iterator_skip_target(&iterator_skip_harvest_target()),
            "unpack_int harvest [slice, iter, IterMut, skip]"
        );
        assert!(is_iterator_skip_target(&iterator_skip_identity_target()));
        assert!(is_iterator_skip_target(&iterator_skip_placeholder_target()));
        assert!(!is_iterator_skip_target(&CallTarget::method("skip", None)));
        assert!(!is_iterator_skip_target(&iter_target()));
        assert!(!is_iterator_any_target(&iterator_skip_harvest_target()));
    }

    #[test]
    fn iterator_skip_requires_core_iterator_identity() {
        assert!(!is_iterator_skip_target(&CallTarget::function_path(
            ["mycrate", "<impl Iterator>", "skip"]
                .iter()
                .map(|s| (*s).to_string())
        )));
        assert!(!is_iterator_skip_target(&CallTarget::function_path(
            [
                "slice",
                "iter",
                "Iter",
                "<impl mycrate::iter::Iterator>",
                "skip",
            ]
            .iter()
            .map(|s| (*s).to_string())
        )));
    }

    fn harvest_core_resolved_other_trait(leaf: &str) -> CallTarget {
        CallTarget::function_path(["slice", "iter", "Iter", leaf]).with_resolved_path(
            crate::parse::CallPath::from_segments(["mycrate", "OtherTrait", leaf]),
        )
    }

    /// Display harvest of `slice::iter::Iter::{leaf}` must not accept a
    /// conflicting fully named callable (`SimpleCall.eval` / `SPECIAL_CASES`).
    #[test]
    fn display_harvest_does_not_override_resolved_callable() {
        assert!(!is_iterator_any_target(&harvest_core_resolved_other_trait(
            "any"
        )));
        assert!(!is_map_ctor_target(&harvest_core_resolved_other_trait(
            "map"
        )));
        assert!(!is_map_collect_target(&harvest_core_resolved_other_trait(
            "collect"
        )));
        assert!(!is_iterator_skip_target(
            &harvest_core_resolved_other_trait("skip")
        ));
        assert!(
            is_iterator_find_or_position_target(&harvest_core_resolved_other_trait("position"))
                .is_none()
        );
        assert!(
            is_iterator_find_or_position_target(&harvest_core_resolved_other_trait("find_map"))
                .is_none()
        );
    }

    fn slice_iter_fun_decl_ident_target(leaf: &str) -> CallTarget {
        CallTarget::function_path([
            "slice",
            "iter",
            "Iter",
            "<impl core::iter::traits::iterator::Iterator<core::slice::iter::Iter<v0>>>",
            leaf,
        ])
        .with_resolved_path(crate::parse::CallPath::from_segments([
            "core",
            "slice",
            "iter",
            "<Impl>",
            "<impl core::iter::traits::iterator::Iterator<core::slice::iter::Iter<v0>>>",
            leaf,
        ]))
    }

    /// `FUN_DECL_IDENT` stamps `"<Impl>"` in place of Self; harvest names
    /// the `slice::iter::Iter` impl. That unresolved template falls back
    /// to harvest.
    #[test]
    fn unresolved_impl_template_falls_back_to_harvest() {
        assert!(is_iterator_any_target(&slice_iter_fun_decl_ident_target(
            "any"
        )));
        assert_eq!(
            is_iterator_find_or_position_target(&slice_iter_fun_decl_ident_target("find")),
            Some(IteratorFindKind::Find)
        );
        assert_eq!(
            is_iterator_find_or_position_target(&slice_iter_fun_decl_ident_target("position")),
            Some(IteratorFindKind::Position)
        );
        assert_eq!(
            is_iterator_find_or_position_target(&slice_iter_fun_decl_ident_target("find_map")),
            Some(IteratorFindKind::FindMap)
        );
        assert!(is_iterator_skip_target(&iterator_skip_placeholder_target()));
    }

    fn iterator_next_path_target() -> CallTarget {
        CallTarget::function_path(
            ["core", "iter", "traits", "iterator", "Iterator", "next"]
                .iter()
                .map(|s| (*s).to_string()),
        )
    }

    fn skip_adapter_next_target() -> CallTarget {
        // FUN_DECL_IDENT `core::iter::adapters::skip::<Impl>::<impl
        // Iterator<Skip<v0>>>::next`.
        CallTarget::function_path([
                "core",
                "iter",
                "adapters",
                "skip",
                "<Impl>",
                "<impl core::iter::traits::iterator::Iterator<core::iter::adapters::skip::Skip<v0>>>",
                "next",
            ]
            .iter()
            .map(|s| (*s).to_string()))
    }

    fn iterator_count_target() -> CallTarget {
        CallTarget::function_path(
            ["core", "iter", "traits", "iterator", "Iterator", "count"]
                .iter()
                .map(|s| (*s).to_string()),
        )
    }

    /// Slice-source `it.skip(n)` whose dest is only `count()`ed.
    fn build_skip_count_graph(skip_n: i64) -> FunctionGraph {
        let mut g = FunctionGraph::new("test_iterator_skip_count");
        let start = g.startblock;
        let container = g.push_op_var(start, OpKind::ConstInt(0), true).unwrap();
        let it = g
            .push_op_var(
                start,
                OpKind::Call {
                    target: iter_target(),
                    args: crate::model::call_args(vec![container]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let n = g
            .push_op_var(start, OpKind::ConstInt(skip_n), true)
            .unwrap();
        let skipped = g
            .push_op_var(
                start,
                OpKind::Call {
                    target: iterator_skip_harvest_target(),
                    args: crate::model::call_args(vec![it, n]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let counted = g
            .push_op_var(
                start,
                OpKind::Call {
                    target: iterator_count_target(),
                    args: crate::model::call_args(vec![skipped]),
                    result_ty: ValueType::Unsigned,
                },
                true,
            )
            .unwrap();
        g.set_return(start, Some(counted));
        g
    }

    /// `it.skip(n)` then `for x in dest { body }`. `next` is
    /// `Skip::next` (the unpack for-loop spelling).
    fn build_skip_for_loop(
        consume: bool,
        skip_n: i64,
        write_fill: bool,
    ) -> (FunctionGraph, Variable) {
        let mut g = FunctionGraph::new("test_iterator_skip_for");
        let start = g.startblock;
        let container = g.push_op_var(start, OpKind::ConstInt(0), true).unwrap();
        let it = g
            .push_op_var(
                start,
                OpKind::Call {
                    target: iter_target(),
                    args: crate::model::call_args(vec![container]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        if consume {
            let _ = g
                .push_op_var(
                    start,
                    OpKind::Call {
                        target: iterator_next_path_target(),
                        args: crate::model::call_args(vec![it.clone()]),
                        result_ty: ValueType::Int,
                    },
                    true,
                )
                .unwrap();
        }
        let n = g
            .push_op_var(start, OpKind::ConstInt(skip_n), true)
            .unwrap();
        let skipped = g
            .push_op_var(
                start,
                OpKind::Call {
                    target: iterator_skip_harvest_target(),
                    args: crate::model::call_args(vec![it, n]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let fill = g.push_op_var(start, OpKind::ConstInt(0xff), true).unwrap();

        let (h, h_args) = g.create_block_with_arg_vars(2);
        let s_h = h_args[0].clone();
        let fill_h = h_args[1].clone();
        let opt = g
            .push_op_var(
                h,
                OpKind::Call {
                    target: skip_adapter_next_target(),
                    args: crate::model::call_args(vec![s_h.clone()]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();

        let (c, c_args) = g.create_block_with_arg_vars(3);
        let opt_c = c_args[0].clone();
        let s_c = c_args[1].clone();
        let fill_c = c_args[2].clone();
        let disc = g
            .push_op_var(
                c,
                OpKind::FieldRead {
                    base: opt_c.clone(),
                    field: FieldDescriptor::new("__discriminant", None),
                    ty: ValueType::Int,
                    pure: true,
                },
                true,
            )
            .unwrap();

        let (some_t, some_args) = g.create_block_with_arg_vars(3);
        let some_opt = some_args[0].clone();
        let s_body = some_args[1].clone();
        let fill_body = some_args[2].clone();
        let elem = g
            .push_op_var(
                some_t,
                OpKind::FieldRead {
                    base: some_opt,
                    field: FieldDescriptor::new("__pos_0", None),
                    ty: ValueType::Int,
                    pure: true,
                },
                true,
            )
            .unwrap();
        if write_fill {
            g.block_mut(some_t).operations.push(SpaceOperation {
                result: None,
                kind: OpKind::FieldWrite {
                    base: elem,
                    field: FieldDescriptor::new("item", None),
                    value: LinkArg::Value(fill_body.clone()),
                    ty: ValueType::Int,
                },
            });
        }
        g.set_goto(some_t, h, vec![s_body, fill_body]);

        let (none_t, _) = g.create_block_with_arg_vars(0);
        g.set_return(none_t, None);

        g.set_goto(start, h, vec![skipped, fill]);
        g.set_goto(h, c, vec![opt.clone(), s_h, fill_h]);
        g.block_mut(c).exitswitch = Some(ExitSwitch::Value(disc));
        g.block_mut(c).exits = vec![
            Link::new_mixed(
                Vec::new(),
                none_t,
                Some(ExitCase::Const(ConstValue::Int(0))),
            )
            .with_prevblock(c),
            Link::new_mixed(
                vec![
                    LinkArg::Value(opt_c),
                    LinkArg::Value(s_c),
                    LinkArg::Value(fill_c),
                ],
                some_t,
                Some(ExitCase::Const(ConstValue::Int(1))),
            )
            .with_prevblock(c),
        ];
        (g, opt)
    }

    fn assert_operands_defined(graph: &FunctionGraph) {
        for block in &graph.blocks {
            if block.dead {
                continue;
            }
            for op in &block.operations {
                for var in op_operand_vars(&op.kind) {
                    assert!(
                        graph.variable_defined_in_block(block.id, &var),
                        "{}: operand {} used before definition in {:?}",
                        graph.name,
                        var.name(),
                        block.id
                    );
                }
            }
            if let Some(ExitSwitch::Value(v)) = &block.exitswitch {
                assert!(
                    graph.variable_defined_in_block(block.id, v),
                    "{}: exitswitch used before definition in {:?}",
                    graph.name,
                    block.id
                );
            }
            for (ei, link) in block.exits.iter().enumerate() {
                for arg in &link.args {
                    if Some(arg) == link.last_exception.as_ref()
                        || Some(arg) == link.last_exc_value.as_ref()
                    {
                        continue;
                    }
                    if let LinkArg::Value(v) = arg {
                        assert!(
                            graph.variable_defined_in_block(block.id, v),
                            "{}: link[{ei}] arg {} used before definition in {:?}",
                            graph.name,
                            v.name(),
                            block.id
                        );
                    }
                }
            }
        }
    }

    /// Integer the graph returns: `count()` of the skip dest after the
    /// n-step advance at the skip site.
    fn eval_returned_int(graph: &FunctionGraph, items: &[i64]) -> i64 {
        let mut vals: std::collections::HashMap<Variable, i64> = std::collections::HashMap::new();
        let mut iters: std::collections::HashMap<Variable, usize> =
            std::collections::HashMap::new();
        let mut bi = graph.startblock;
        let mut steps = 0usize;
        loop {
            steps += 1;
            assert!(steps < 10_000, "eval_returned_int walked too long");
            if bi == graph.returnblock {
                panic!("returnblock has no incoming value in this walk");
            }
            let block = graph.block(bi);
            let mut raised = false;
            for op in &block.operations {
                match &op.kind {
                    OpKind::ConstInt(n) => {
                        vals.insert(op.result.clone().unwrap(), *n);
                    }
                    OpKind::ConstUInt(n) => {
                        vals.insert(op.result.clone().unwrap(), *n as i64);
                    }
                    OpKind::BinOp {
                        op: name, lhs, rhs, ..
                    } => {
                        let l = *vals.get(lhs).unwrap_or(&0);
                        let r = *vals.get(rhs).unwrap_or(&0);
                        let v = match name.as_str() {
                            "lt" => i64::from(l < r),
                            "add" => l.wrapping_add(r),
                            _ => panic!("unexpected binop {name}"),
                        };
                        vals.insert(op.result.clone().unwrap(), v);
                    }
                    OpKind::UnaryOp {
                        op: name, operand, ..
                    } if name == "bool" => {
                        let v = *vals.get(operand).unwrap_or(&0);
                        vals.insert(op.result.clone().unwrap(), i64::from(v != 0));
                    }
                    OpKind::UnaryOp {
                        op: name, operand, ..
                    } if name == "same_as" => {
                        let dest = op.result.clone().unwrap();
                        if let Some(pos) = iters.get(operand).copied() {
                            iters.insert(dest.clone(), pos);
                        }
                        if let Some(v) = vals.get(operand).copied() {
                            vals.insert(dest.clone(), v);
                        }
                        vals.entry(dest).or_insert(0);
                    }
                    OpKind::Call { target, args, .. } => {
                        let dest = op.result.clone().unwrap();
                        if let CallTarget::FunctionPath { segments, .. } = target {
                            if is_iter_op_segments(segments) {
                                iters.insert(dest, 0);
                                continue;
                            }
                            if is_iter_next_segments(segments) || is_iterator_next_target(target) {
                                let it = args[0].clone().into_variable();
                                let pos = iters.get(&it).copied().unwrap_or(0);
                                if pos >= items.len() {
                                    raised = true;
                                    break;
                                }
                                vals.insert(dest, items[pos]);
                                iters.insert(it, pos + 1);
                                continue;
                            }
                            if segments.last().map(String::as_str) == Some("count") {
                                let it = args[0].clone().into_variable();
                                let pos = iters.get(&it).copied().unwrap_or(0);
                                let remaining = items.len().saturating_sub(pos) as i64;
                                vals.insert(dest, remaining);
                                continue;
                            }
                        }
                    }
                    _ => {}
                }
            }
            if block.exits.is_empty() {
                panic!("block {:?} has no exits", bi);
            }
            let link = if matches!(block.exitswitch, Some(ExitSwitch::LastException)) {
                if raised {
                    block
                        .exits
                        .iter()
                        .find(|l| l.last_exception.is_some())
                        .unwrap_or(&block.exits[1])
                } else {
                    &block.exits[0]
                }
            } else if let Some(ExitSwitch::Value(cond)) = &block.exitswitch {
                let take_true = vals.get(cond).copied().unwrap_or(0) != 0;
                if take_true {
                    &block.exits[1]
                } else {
                    &block.exits[0]
                }
            } else {
                &block.exits[0]
            };
            if link.target == graph.returnblock {
                let LinkArg::Value(v) = &link.args[0] else {
                    panic!("return has no value arg");
                };
                return *vals.get(v).expect("returned int is defined");
            }
            for (i, arg) in link.args.iter().enumerate() {
                if let LinkArg::Value(v) = arg {
                    let input = &graph.block(link.target).inputargs[i];
                    if let Some(pos) = iters.get(v).copied() {
                        iters.insert(input.clone(), pos);
                    }
                    if let Some(val) = vals.get(v).copied() {
                        vals.insert(input.clone(), val);
                    }
                }
            }
            bi = link.target;
        }
    }

    /// Yields of the skip adapter: `__iter_next` / `next` after the dest
    /// `same_as` (`_ignore_items` runs before that `same_as`).
    fn adapter_yields(graph: &FunctionGraph, items: &[i64]) -> Vec<i64> {
        let mut vals: std::collections::HashMap<Variable, i64> = std::collections::HashMap::new();
        let mut iters: std::collections::HashMap<Variable, usize> =
            std::collections::HashMap::new();
        let mut dest_ready = false;
        let mut yielded = Vec::new();
        let mut bi = graph.startblock;
        let mut steps = 0usize;
        loop {
            steps += 1;
            assert!(steps < 10_000, "adapter_yields walked too long");
            if bi == graph.returnblock {
                return yielded;
            }
            let block = graph.block(bi);
            let mut raised = false;
            for op in &block.operations {
                match &op.kind {
                    OpKind::ConstInt(n) => {
                        vals.insert(op.result.clone().unwrap(), *n);
                    }
                    OpKind::ConstUInt(n) => {
                        vals.insert(op.result.clone().unwrap(), *n as i64);
                    }
                    OpKind::BinOp {
                        op: name, lhs, rhs, ..
                    } => {
                        let l = *vals.get(lhs).unwrap_or(&0);
                        let r = *vals.get(rhs).unwrap_or(&0);
                        let v = match name.as_str() {
                            "lt" => i64::from(l < r),
                            "add" => l.wrapping_add(r),
                            _ => panic!("unexpected binop {name}"),
                        };
                        vals.insert(op.result.clone().unwrap(), v);
                    }
                    OpKind::UnaryOp {
                        op: name, operand, ..
                    } if name == "bool" => {
                        let v = *vals.get(operand).unwrap_or(&0);
                        vals.insert(op.result.clone().unwrap(), i64::from(v != 0));
                    }
                    OpKind::UnaryOp {
                        op: name, operand, ..
                    } if name == "same_as" => {
                        let dest = op.result.clone().unwrap();
                        if let Some(pos) = iters.get(operand).copied() {
                            iters.insert(dest.clone(), pos);
                        }
                        if let Some(v) = vals.get(operand).copied() {
                            vals.insert(dest.clone(), v);
                        }
                        vals.entry(dest).or_insert(0);
                        dest_ready = true;
                    }
                    OpKind::Call { target, args, .. } => {
                        let Some(dest) = op.result.clone() else {
                            continue;
                        };
                        if let CallTarget::FunctionPath { segments, .. } = target {
                            if is_iter_op_segments(segments) {
                                iters.insert(dest, 0);
                                continue;
                            }
                            if is_iter_next_segments(segments) || is_iterator_next_target(target) {
                                let it = args[0].clone().into_variable();
                                let pos = iters.get(&it).copied().unwrap_or(0);
                                if pos >= items.len() {
                                    raised = true;
                                    break;
                                }
                                let item = items[pos];
                                vals.insert(dest, item);
                                iters.insert(it, pos + 1);
                                if dest_ready {
                                    yielded.push(item);
                                }
                                continue;
                            }
                        }
                    }
                    OpKind::FieldRead { base, .. } => {
                        if let Some(v) = vals.get(base).copied() {
                            vals.insert(op.result.clone().unwrap(), v);
                        }
                    }
                    _ => {}
                }
            }
            if block.exits.is_empty() {
                panic!("block {:?} has no exits", bi);
            }
            let link = if matches!(block.exitswitch, Some(ExitSwitch::LastException)) {
                if raised {
                    block
                        .exits
                        .iter()
                        .find(|l| l.last_exception.is_some())
                        .unwrap_or(&block.exits[1])
                } else {
                    &block.exits[0]
                }
            } else if let Some(ExitSwitch::Value(cond)) = &block.exitswitch {
                let take_true = vals.get(cond).copied().unwrap_or(0) != 0;
                if take_true {
                    &block.exits[1]
                } else {
                    &block.exits[0]
                }
            } else {
                &block.exits[0]
            };
            if link.target == graph.returnblock {
                return yielded;
            }
            for (i, arg) in link.args.iter().enumerate() {
                if let LinkArg::Value(v) = arg {
                    let input = &graph.block(link.target).inputargs[i];
                    if let Some(pos) = iters.get(v).copied() {
                        iters.insert(input.clone(), pos);
                    }
                    if let Some(val) = vals.get(v).copied() {
                        vals.insert(input.clone(), val);
                    }
                }
            }
            bi = link.target;
        }
    }

    fn assert_skip_dest_same_as_iter(g: &FunctionGraph) {
        assert_eq!(
            count_calls(g, is_iterator_skip_target),
            0,
            "Iterator::skip residual must be gone"
        );
        assert_eq!(
            count_calls(
                g,
                |t| matches!(t, CallTarget::FunctionPath { segments, .. } if segments == &["__getslice_rangefrom".to_string()])
            ),
            0,
            "skip must not copy a suffix slice"
        );
        let skipped = g
            .blocks
            .iter()
            .flat_map(|b| &b.operations)
            .find_map(|space| match &space.kind {
                OpKind::UnaryOp { op, operand, .. } if op == "same_as" => {
                    Some((space.result.clone()?, operand.clone()))
                }
                _ => None,
            });
        let (dest, operand) = skipped.expect("skip dest is same_as(it)");
        assert!(
            originates_from_iter_op(g, &dest),
            "same_as dest still originates from iter"
        );
        assert!(originates_from_iter_op(g, &operand));
    }

    fn native_iter_next_count(g: &FunctionGraph) -> usize {
        g.blocks
            .iter()
            .flat_map(|b| &b.operations)
            .filter(|op| {
                matches!(
                    &op.kind,
                    OpKind::Call {
                        target: CallTarget::FunctionPath { segments, .. },
                        ..
                    } if is_iter_next_segments(segments)
                )
            })
            .count()
    }

    /// Slice-source skip whose adapter is only `count()`ed keeps the
    /// count: the source is advanced at the skip site before the use
    /// (`ll_listnext` has no side effect; `W_ISlice._ignore_items` is
    /// observably the same).
    #[test]
    fn skip_count_on_slice_source_advances_before_use() {
        let mut g = build_skip_count_graph(1);
        assert_eq!(rewrite_iterator_skip_calls(&mut g), 1);
        assert_operands_defined(&g);
        assert_skip_dest_same_as_iter(&g);
        assert!(
            native_iter_next_count(&g) >= 1,
            "skip advances at the skip site"
        );
        let stopiter = g
            .blocks
            .iter()
            .flat_map(|block| &block.exits)
            .find(|link| link.exitcase == Some(stopiteration_exitcase()))
            .expect("except StopIteration");
        let last_exception = stopiter
            .last_exception
            .as_ref()
            .expect("StopIteration last_exception extra");
        let ExitCase::Const(cv) = stopiter.exitcase.as_ref().expect("StopIteration exitcase")
        else {
            panic!("StopIteration exitcase is Const");
        };
        match last_exception {
            LinkArg::Const(c) => assert_eq!(
                &c.value, cv,
                "StopIteration last_exception is Constant(case)"
            ),
            other => panic!("StopIteration last_exception is Constant(case), got {other:?}"),
        }
        assert_eq!(eval_returned_int(&g, &[10, 20, 30]), 2);
        assert_eq!(
            count_calls(&g, |t| matches!(
                t,
                CallTarget::FunctionPath { segments, .. }
                    if segments.last().map(String::as_str) == Some("count")
            )),
            1,
            "count residual stays"
        );
    }

    /// A source that is not a slice/list iterator constructor keeps the
    /// residual `Iterator::skip` call.
    #[test]
    fn skip_on_opaque_iterator_param_keeps_residual() {
        let mut g = FunctionGraph::new("test_iterator_skip_opaque");
        let start = g.startblock;
        let it = g.alloc_value_var();
        g.block_mut(start).inputargs.push(it.clone());
        let n = g.push_op_var(start, OpKind::ConstInt(1), true).unwrap();
        let skipped = g
            .push_op_var(
                start,
                OpKind::Call {
                    target: iterator_skip_harvest_target(),
                    args: crate::model::call_args(vec![it, n]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        g.set_return(start, Some(skipped));
        assert!(
            !originates_from_iter_op(&g, &g.block(start).inputargs[0]),
            "param is not a list iterator"
        );
        assert_eq!(rewrite_iterator_skip_calls(&mut g), 0);
        assert_eq!(
            count_calls(&g, is_iterator_skip_target),
            1,
            "opaque skip must keep its call"
        );
    }

    #[test]
    fn skip_after_consuming_one_yields_the_rest() {
        let (mut g, opt) = build_skip_for_loop(true, 1, false);
        assert_eq!(rewrite_iterator_skip_calls(&mut g), 1);
        assert_operands_defined(&g);
        assert_skip_dest_same_as_iter(&g);
        let folded = rewire_next_call_sites(&mut g, &[(opt, ValueType::Int)], None);
        assert_eq!(folded, 1, "the skip for-loop next must fold");
        assert_operands_defined(&g);
        assert_eq!(adapter_yields(&g, &[10, 20, 30]), vec![30]);
    }

    #[test]
    fn skip_past_the_end_yields_nothing() {
        let (mut g, opt) = build_skip_for_loop(false, 10, false);
        assert_eq!(rewrite_iterator_skip_calls(&mut g), 1);
        assert_operands_defined(&g);
        let folded = rewire_next_call_sites(&mut g, &[(opt, ValueType::Int)], None);
        assert_eq!(folded, 1, "the skip for-loop next must fold");
        assert_eq!(adapter_yields(&g, &[10, 20, 30]), Vec::<i64>::new());
    }

    /// An `impl Iterator` override of `skip` keeps its call.
    #[test]
    fn iterator_skip_override_keeps_its_call() {
        let mut g = FunctionGraph::new("test_iterator_skip_override");
        let start = g.startblock;
        let container = g.push_op_var(start, OpKind::ConstInt(0), true).unwrap();
        let it = g
            .push_op_var(
                start,
                OpKind::Call {
                    target: iter_target(),
                    args: crate::model::call_args(vec![container]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let n = g.push_op_var(start, OpKind::ConstInt(1), true).unwrap();
        let skipped = g
            .push_op_var(
                start,
                OpKind::Call {
                    target: CallTarget::function_path(
                        ["mycrate", "<impl Iterator>", "skip"]
                            .iter()
                            .map(|s| (*s).to_string()),
                    ),
                    args: crate::model::call_args(vec![it, n]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        g.set_return(start, Some(skipped));
        assert_eq!(rewrite_iterator_skip_calls(&mut g), 0);
        assert_eq!(
            g.blocks
                .iter()
                .flat_map(|b| &b.operations)
                .filter(|op| matches!(
                    &op.kind,
                    OpKind::Call {
                        target: CallTarget::FunctionPath { segments, .. },
                        ..
                    } if segments.last().map(String::as_str) == Some("skip")
                ))
                .count(),
            1,
            "overridden skip must keep its call"
        );
    }

    /// `for b in le.iter_mut().skip(size) { *b = fill }` (`unpack_int`).
    #[test]
    fn unpack_int_iter_mut_skip_fill_loop_lowers() {
        let (mut g, opt) = build_skip_for_loop(false, 2, true);
        assert_eq!(rewrite_iterator_skip_calls(&mut g), 1);
        assert_operands_defined(&g);
        assert_skip_dest_same_as_iter(&g);
        assert!(
            g.blocks.iter().any(|b| {
                b.operations.iter().any(|op| {
                    matches!(
                        &op.kind,
                        OpKind::FieldWrite { field, .. } if field.name == "item"
                    )
                })
            }),
            "the loop body writes fill"
        );
        let folded = rewire_next_call_sites(&mut g, &[(opt, ValueType::Int)], None);
        assert_eq!(folded, 1, "unpack skip for-loop next must fold");
        assert_operands_defined(&g);
        assert_eq!(
            count_calls(&g, is_iterator_skip_target),
            0,
            "IterMut::skip residual must be gone"
        );
        assert!(
            native_iter_next_count(&g) >= 1,
            "ignore and/or the for-loop use __iter_next"
        );
        assert_eq!(adapter_yields(&g, &[10, 20, 30, 40]), vec![30, 40]);
    }

    /// `xs.iter().any(f)` becomes `next` + `call_mut` + a bool early-exit
    /// (`SomeList.iter` / `SomeIterator.next`, then the predicate). The
    /// Opaque `any` residual must not survive, and the inner list
    /// iterator must be the `next` operand so `front::iter_next` can
    /// fold it.
    #[test]
    fn rewrite_lowers_iterator_any_to_next_call_mut_bool_branch() {
        let (mut g, found) = build_iterator_any_two_blocks();
        let nexts = rewire_iterator_any_sites(&mut g, &[iterator_any_site(found)]);
        assert_eq!(nexts.len(), 1, "the any chain must fold");
        assert_eq!(
            count_calls(&g, is_iterator_any_target),
            0,
            "Iterator::any residual must be gone"
        );
        assert_eq!(
            count_calls(
                &g,
                |t| matches!(t, CallTarget::Method { name, .. } if name == "call_mut")
            ),
            1,
            "the Some arm calls the closure through call_mut"
        );
        assert_eq!(
            count_calls(
                &g,
                |t| matches!(t, CallTarget::Method { name, .. } if name == "next")
            ),
            1,
            "synthesized next on the inner iterator"
        );
        // `FnMut::call_mut(&mut env, (x,))` — the receiver is a same_as
        // of the predicate closure, not of the list iterator.
        let call_mut_recv = g
            .blocks
            .iter()
            .flat_map(|b| &b.operations)
            .find_map(|space| match &space.kind {
                OpKind::Call {
                    target: CallTarget::Method { name, .. },
                    args,
                    ..
                } if name == "call_mut" => args.first().cloned(),
                _ => None,
            })
            .expect("call_mut present");
        let recv_var = call_mut_recv.into_variable();
        let env_operand = g
            .blocks
            .iter()
            .flat_map(|b| &b.operations)
            .find_map(|space| match (&space.result, &space.kind) {
                (Some(res), OpKind::UnaryOp { op, operand, .. })
                    if op == "same_as" && res == &recv_var =>
                {
                    Some(operand.clone())
                }
                _ => None,
            })
            .expect("call_mut receiver is a same_as reborrow of the env");
        assert!(
            !originates_from_iter_op(&g, &env_operand),
            "call_mut env is the closure, not the list iterator"
        );
        let next_arg = g
            .blocks
            .iter()
            .flat_map(|b| &b.operations)
            .find_map(|space| match &space.kind {
                OpKind::Call {
                    target: CallTarget::Method { name, .. },
                    args,
                    ..
                } if name == "next" => args.first().cloned(),
                _ => None,
            })
            .expect("synthesized next present");
        assert!(
            originates_from_iter_op(&g, &next_arg.into_variable()),
            "synthesized next runs on the inner list iterator"
        );
        let bools: Vec<bool> = g
            .blocks
            .iter()
            .flat_map(|b| &b.operations)
            .filter_map(|op| match &op.kind {
                OpKind::ConstBool(b) => Some(*b),
                _ => None,
            })
            .collect();
        assert!(bools.contains(&true), "None/true arms emit ConstBool(true)");
        assert!(
            bools.contains(&false),
            "None/false arms emit ConstBool(false)"
        );
        assert!(
            g.blocks.iter().any(|b| {
                matches!(b.exitswitch, Some(ExitSwitch::Value(_)))
                    && b.exits
                        .iter()
                        .any(|l| matches!(l.exitcase, Some(ExitCase::Bool(true))))
                    && b.exits
                        .iter()
                        .any(|l| matches!(l.exitcase, Some(ExitCase::Bool(false))))
            }),
            "predicate closes with a bool early-exit"
        );
        let folded = rewire_next_call_sites(&mut g, &nexts, None);
        assert_eq!(folded, 1, "the synthesized next diamond must fold");
        assert_eq!(
            count_calls(&g, |t| matches!(
                t,
                CallTarget::FunctionPath { segments, .. } if segments == &["__iter_next".to_string()]
            )),
            1,
            "native next op on the inner list iterator"
        );
    }

    /// `all` ends the loop on a false predicate with `false`, goes back to
    /// the header on a true one, and is `true` on an exhausted iterator.
    #[test]
    fn rewrite_lowers_iterator_all_to_the_loop_that_stops_on_false() {
        let path = |leaf: &str| CallTarget::function_path(["ops", "range", "Range", leaf]);
        assert!(is_iterator_all_target(&path("all")));
        assert!(!is_iterator_all_target(&path("any")));
        assert!(!is_iterator_any_target(&path("all")));

        for stop_on in [true, false] {
            let (mut g, found) = build_iterator_any_two_blocks();
            let site = IteratorAnySite {
                stop_on,
                ..iterator_any_site(found)
            };
            assert_eq!(rewire_iterator_any_sites(&mut g, &[site]).len(), 1);
            let const_bool = |id: BlockId| {
                g.block(id).operations.iter().find_map(|op| match op.kind {
                    OpKind::ConstBool(value) => Some(value),
                    _ => None,
                })
            };
            let target = |case: ExitCase| {
                g.blocks
                    .iter()
                    .flat_map(|b| &b.exits)
                    .find(|link| link.exitcase.as_ref() == Some(&case))
                    .map(|link| link.target)
                    .expect("switch exit")
            };
            assert_eq!(
                const_bool(target(ExitCase::Bool(stop_on))),
                Some(stop_on),
                "the predicate value {stop_on} is the result"
            );
            assert_eq!(
                const_bool(target(ExitCase::Bool(!stop_on))),
                None,
                "the other predicate value goes back to the header"
            );
            assert_eq!(
                const_bool(target(ExitCase::Const(ConstValue::Int(0)))),
                Some(!stop_on),
                "an exhausted iterator gives the other value"
            );
        }
    }

    /// An adapter whose inner iterator is not a list `iter` and not a
    /// Range stays residual — synthesizing `next` without the
    /// StopIteration diamond would drop exhaustion. Unrelated `any`
    /// spelling is unchanged.
    #[test]
    fn rewrite_declines_iterator_any_over_non_list_inner() {
        let mut g = FunctionGraph::new("test_iterator_any_non_list");
        let n = g.startblock;
        let foreign = g
            .push_op_var(
                n,
                OpKind::Call {
                    target: CallTarget::function_path(["foreign", "chars"]),
                    args: Vec::new(),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let env = g.push_op_var(n, OpKind::ConstInt(7), true).unwrap();
        let found = g
            .push_op_var(
                n,
                OpKind::Call {
                    target: iterator_any_target(),
                    args: crate::model::call_args(vec![foreign, env]),
                    result_ty: ValueType::Bool,
                },
                true,
            )
            .unwrap();
        g.set_return(n, Some(found.clone()));
        let nexts = rewire_iterator_any_sites(&mut g, &[iterator_any_site(found)]);
        assert!(nexts.is_empty(), "non-list inner must decline");
        assert_eq!(
            count_calls(&g, is_iterator_any_target),
            1,
            "Iterator::any residual survives a decline"
        );
    }

    fn iterator_find_target() -> CallTarget {
        CallTarget::function_path(
            ["slice", "iter", "Iter", "find"]
                .iter()
                .map(|s| (*s).to_string()),
        )
    }

    fn iterator_find_production_target() -> CallTarget {
        CallTarget::function_path(
            [
                "slice",
                "iter",
                "Iter",
                "<impl core::iter::traits::iterator::Iterator<core::slice::iter::Iter<v0>>>",
                "find",
            ]
            .iter()
            .map(|s| (*s).to_string()),
        )
    }

    fn iterator_find_site(result_var: Variable) -> IteratorFindSite {
        IteratorFindSite {
            result_var,
            kind: IteratorFindKind::Find,
            call_once_owner: "test::closure".into(),
            payload_ty: ValueType::Int,
            payload_class_root: None,
            args_tuple_suffix: "<i64>".into(),
            gc_mut_ref_root: None,
            inner_item_ty: ValueType::Int,
            option_owner: "core::option::Option".into(),
            some_owner: "core::option::Option::Some".into(),
            dest_payload_ty: ValueType::Int,
            call_result_ty: ValueType::Ref(None),
            niche: false,
            niche_null_cast: None,
            int_null: None,
            payload_narrow_root: None,
        }
    }

    fn build_iterator_find_two_blocks() -> (FunctionGraph, Variable) {
        let mut g = FunctionGraph::new("test_iterator_find");
        let n = g.startblock;
        let container = g
            .push_op_var(
                n,
                OpKind::Call {
                    target: CallTarget::function_path(["some", "container", "make"]),
                    args: Vec::new(),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let it = g
            .push_op_var(
                n,
                OpKind::Call {
                    target: iter_target(),
                    args: crate::model::call_args(vec![container]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let env = g.push_op_var(n, OpKind::ConstInt(7), true).unwrap();
        let (a, a_args) = g.create_block_with_arg_vars(2);
        let it_a = a_args[0].clone();
        let env_a = a_args[1].clone();
        let found = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: iterator_find_target(),
                    args: crate::model::call_args(vec![it_a, env_a]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let (b, _b_args) = g.create_block_with_arg_vars(1);
        g.set_return(b, None);
        g.set_goto(n, a, vec![it.clone(), env.clone()]);
        g.set_goto(a, b, vec![found.clone()]);
        (g, found)
    }

    #[test]
    fn iterator_find_path_is_recognised() {
        assert_eq!(
            is_iterator_find_or_position_target(&iterator_find_target()),
            Some(IteratorFindKind::Find)
        );
        assert_eq!(
            is_iterator_find_or_position_target(&iterator_find_production_target()),
            Some(IteratorFindKind::Find)
        );
        assert_eq!(
            is_iterator_find_or_position_target(&CallTarget::function_path([
                "core", "iter", "traits", "iterator", "Iterator", "find",
            ])),
            Some(IteratorFindKind::Find)
        );
        assert_eq!(
            is_iterator_find_or_position_target(&CallTarget::function_path([
                "core", "iter", "traits", "iterator", "Iterator", "find_map",
            ])),
            Some(IteratorFindKind::FindMap)
        );
        assert_eq!(
            is_iterator_find_or_position_target(&CallTarget::function_path([
                "iter", "traits", "iterator", "Iterator", "position",
            ])),
            Some(IteratorFindKind::Position)
        );
        assert_eq!(
            is_iterator_find_or_position_target(&CallTarget::function_path([
                "core", "slice", "iter", "Iter", "find",
            ])),
            Some(IteratorFindKind::Find)
        );
        assert_eq!(
            is_iterator_find_or_position_target(&CallTarget::function_path([
                "slice", "iter", "Iter", "find_map",
            ])),
            Some(IteratorFindKind::FindMap)
        );
        assert_eq!(
            is_iterator_find_or_position_target(&CallTarget::method(
                "position",
                Some("core::iter::traits::iterator::Iterator".into()),
            )),
            Some(IteratorFindKind::Position)
        );
        assert!(
            is_iterator_find_or_position_target(&CallTarget::method("position", None)).is_none()
        );
        assert!(
            is_iterator_find_or_position_target(
                &CallTarget::method("find", Some("MyType".into()),)
            )
            .is_none()
        );
        assert!(
            is_iterator_find_or_position_target(&CallTarget::function_path(["my_mod", "find"]))
                .is_none()
        );
        assert!(
            is_iterator_find_or_position_target(&CallTarget::function_path([
                "core", "str", "<Impl>", "find",
            ]))
            .is_none()
        );
        assert!(
            is_iterator_find_or_position_target(&CallTarget::function_path([
                "user",
                "MyIter",
                "<impl core::iter::traits::iterator::Iterator<user::MyIter>>",
                "find",
            ]))
            .is_none()
        );
        assert!(is_iterator_find_or_position_target(&iterator_any_target()).is_none());
        assert!(!is_iterator_any_target(&iterator_find_target()));
    }

    #[test]
    fn rewrite_lowers_iterator_find_to_next_call_mut() {
        let (mut g, found) = build_iterator_find_two_blocks();
        let nexts = rewire_iterator_find_sites(&mut g, &[iterator_find_site(found)]);
        assert_eq!(nexts.len(), 1, "the find chain must fold");
        assert_eq!(
            count_calls(&g, |t| is_iterator_find_or_position_target(t).is_some()),
            0,
            "Iterator::find residual must be gone"
        );
        assert_eq!(
            count_calls(
                &g,
                |t| matches!(t, CallTarget::Method { name, .. } if name == "call_mut")
            ),
            1,
            "the Some arm calls the closure through call_mut"
        );
        assert_eq!(
            count_calls(
                &g,
                |t| matches!(t, CallTarget::Method { name, .. } if name == "next")
            ),
            1,
            "synthesized next on the inner iterator"
        );
    }

    fn iterator_find_map_target() -> CallTarget {
        CallTarget::function_path(
            ["slice", "iter", "Iter", "find_map"]
                .iter()
                .map(|s| (*s).to_string()),
        )
    }

    fn iterator_find_map_site(result_var: Variable, niche: bool) -> IteratorFindSite {
        let dest_ty = if niche {
            ValueType::Ref(Some("Pointee".into()))
        } else {
            ValueType::Ref(Some("core::option::Option".into()))
        };
        IteratorFindSite {
            result_var,
            kind: IteratorFindKind::FindMap,
            call_once_owner: "test::closure".into(),
            payload_ty: ValueType::Int,
            payload_class_root: None,
            args_tuple_suffix: "<i64>".into(),
            gc_mut_ref_root: None,
            inner_item_ty: ValueType::Int,
            option_owner: "core::option::Option".into(),
            some_owner: "core::option::Option::Some".into(),
            dest_payload_ty: ValueType::Int,
            call_result_ty: dest_ty.clone(),
            niche,
            niche_null_cast: niche.then(|| ("Pointee".into(), dest_ty)),
            int_null: None,
            payload_narrow_root: niche.then(|| "Pointee".into()),
        }
    }

    fn build_iterator_find_map_two_blocks() -> (FunctionGraph, Variable) {
        let mut g = FunctionGraph::new("test_iterator_find_map");
        let n = g.startblock;
        let container = g
            .push_op_var(
                n,
                OpKind::Call {
                    target: CallTarget::function_path(["some", "container", "make"]),
                    args: Vec::new(),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let it = g
            .push_op_var(
                n,
                OpKind::Call {
                    target: iter_target(),
                    args: crate::model::call_args(vec![container]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let env = g.push_op_var(n, OpKind::ConstInt(7), true).unwrap();
        let (a, a_args) = g.create_block_with_arg_vars(2);
        let it_a = a_args[0].clone();
        let env_a = a_args[1].clone();
        let found = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: iterator_find_map_target(),
                    args: crate::model::call_args(vec![it_a, env_a]),
                    result_ty: ValueType::Ref(Some("core::option::Option".into())),
                },
                true,
            )
            .unwrap();
        let (b, _b_args) = g.create_block_with_arg_vars(1);
        g.set_return(b, None);
        g.set_goto(n, a, vec![it.clone(), env.clone()]);
        g.set_goto(a, b, vec![found.clone()]);
        (g, found)
    }

    fn option_ctor_count(g: &FunctionGraph, variant: &str) -> usize {
        g.blocks
            .iter()
            .flat_map(|b| &b.operations)
            .filter(|op| {
                matches!(
                    &op.kind,
                    OpKind::Call {
                        target: CallTarget::SyntheticTransparentCtor { name, .. },
                        ..
                    } if name == variant
                )
            })
            .count()
    }

    fn discriminant_read_count(g: &FunctionGraph) -> usize {
        g.blocks
            .iter()
            .flat_map(|b| &b.operations)
            .filter(|op| {
                matches!(
                    &op.kind,
                    OpKind::FieldRead { field, .. } if field.name == "__discriminant"
                )
            })
            .count()
    }

    fn call_mut_result(g: &FunctionGraph) -> Variable {
        g.blocks
            .iter()
            .flat_map(|b| &b.operations)
            .find_map(|op| match &op.kind {
                OpKind::Call {
                    target: CallTarget::Method { name, .. },
                    ..
                } if name == "call_mut" => op.result.clone(),
                _ => None,
            })
            .expect("call_mut result")
    }

    fn value_feeds_block(g: &FunctionGraph, src: &Variable, dest: BlockId) -> bool {
        let mut pending = vec![src.clone()];
        let mut seen: Vec<Variable> = Vec::new();
        while let Some(v) = pending.pop() {
            if seen.iter().any(|s| s == &v) {
                continue;
            }
            seen.push(v.clone());
            for block in &g.blocks {
                for exit in &block.exits {
                    for (i, arg) in exit.args.iter().enumerate() {
                        let LinkArg::Value(arg_v) = arg else {
                            continue;
                        };
                        if arg_v != &v {
                            continue;
                        }
                        if exit.target == dest {
                            return true;
                        }
                        if let Some(input) = g.block(exit.target).inputargs.get(i) {
                            pending.push(input.clone());
                        }
                    }
                }
            }
        }
        false
    }

    /// Tagged `find_map` dest: residual gone, one `next`, one `call_mut`,
    /// no `Option::Some` ctor, exactly one `Option::None` ctor, and the
    /// closure result itself reaches the continuation.
    #[test]
    fn rewrite_lowers_iterator_find_map_tagged_to_next_call_mut() {
        let (mut g, found) = build_iterator_find_map_two_blocks();
        let cont = g
            .blocks
            .iter()
            .find(|b| {
                b.operations
                    .iter()
                    .any(|op| op.result.as_ref() == Some(&found))
            })
            .and_then(|b| b.exits.first().map(|e| e.target))
            .expect("find_map call has a continuation");
        let nexts = rewire_iterator_find_sites(&mut g, &[iterator_find_map_site(found, false)]);
        assert_eq!(nexts.len(), 1, "the find_map chain must fold");
        assert_eq!(
            count_calls(&g, |t| is_iterator_find_or_position_target(t)
                == Some(IteratorFindKind::FindMap)),
            0,
            "Iterator::find_map residual must be gone"
        );
        assert_eq!(
            count_calls(
                &g,
                |t| matches!(t, CallTarget::Method { name, .. } if name == "call_mut")
            ),
            1,
            "the Some arm calls the closure through call_mut"
        );
        assert_eq!(
            count_calls(
                &g,
                |t| matches!(t, CallTarget::Method { name, .. } if name == "next")
            ),
            1,
            "synthesized next on the inner iterator"
        );
        assert_eq!(
            option_ctor_count(&g, "Some"),
            0,
            "find_map does not rebuild Option::Some around the closure result"
        );
        assert_eq!(
            option_ctor_count(&g, "None"),
            1,
            "exhausted arm emits Option::None"
        );
        assert_eq!(
            discriminant_read_count(&g),
            2,
            "tagged dest switches on next and on the closure Option"
        );
        assert!(
            g.blocks
                .iter()
                .flat_map(|b| &b.operations)
                .any(|op| matches!(
                    &op.kind,
                    OpKind::FieldRead { base, field, .. }
                        if *base == call_mut_result(&g)
                            && field.name == "__discriminant"
                            && field.owner_root.as_deref() == Some("core::option::Option")
                )),
            "the closure Option's tag is read off its own class"
        );
        let call_tys = call_result_tys(
            &g,
            |t| matches!(t, CallTarget::Method { name, .. } if name == "call_mut"),
        );
        assert_eq!(
            call_tys,
            vec![ValueType::Ref(Some("core::option::Option".into()))],
            "call_mut result is the dest Option"
        );
        let r = call_mut_result(&g);
        assert!(
            value_feeds_block(&g, &r, cont),
            "the closure result reaches the continuation"
        );
    }

    /// Niche dest: None and the Some-test both use the niche null.
    #[test]
    fn rewrite_lowers_iterator_find_map_niche_uses_niche_null() {
        let (mut g, found) = build_iterator_find_map_two_blocks();
        let nexts = rewire_iterator_find_sites(&mut g, &[iterator_find_map_site(found, true)]);
        assert_eq!(nexts.len(), 1, "the find_map chain must fold");
        assert_eq!(
            count_calls(&g, |t| is_iterator_find_or_position_target(t)
                == Some(IteratorFindKind::FindMap)),
            0,
            "Iterator::find_map residual must be gone"
        );
        assert_eq!(
            option_ctor_count(&g, "Some"),
            0,
            "niche dest does not build Option::Some"
        );
        assert_eq!(
            option_ctor_count(&g, "None"),
            0,
            "niche dest does not build Option::None"
        );
        assert_eq!(
            count_calls(&g, |t| matches!(
                t,
                CallTarget::FunctionPath { segments, .. }
                    if segments.as_slice() == ["core", "ptr", "null_mut"]
            )),
            1,
            "exhausted arm emits the niche null"
        );
        let has_is = g.blocks.iter().flat_map(|b| &b.operations).any(|op| {
            matches!(
                &op.kind,
                OpKind::BinOp { op, .. } if op == "is_"
            )
        });
        assert!(has_is, "Some-test is push_niche_is_some (is_ against null)");
        assert_eq!(
            discriminant_read_count(&g),
            1,
            "only next's tagged Option reads __discriminant"
        );
        let has_const_none = g
            .blocks
            .iter()
            .flat_map(|b| &b.operations)
            .any(|op| matches!(op.kind, OpKind::ConstNone));
        assert!(has_const_none, "niche Some-test compares against ConstNone");
    }

    /// A user function named `find_map` stays a residual Call.
    /// The exhausted arm of an address-niche dest builds the same typed null
    /// the `Some` test compares with (`lltype.py` `nullptr(T)`).
    #[test]
    fn rewrite_lowers_iterator_find_map_address_niche_to_its_typed_null() {
        let (mut g, opt) = build_iterator_find_map_two_blocks();
        let mut site = iterator_find_map_site(opt, true);
        let int_null = crate::model::NicheIntNull::RawAddress(None);
        site.int_null = Some(int_null.clone());
        assert_eq!(rewire_iterator_find_sites(&mut g, &[site]).len(), 1);

        let mut expected = FunctionGraph::new("expected_null");
        let start = expected.startblock;
        int_null.push(&mut expected, start);
        let shape = |ops: &[crate::model::SpaceOperation]| {
            ops.iter()
                .filter_map(|op| match &op.kind {
                    OpKind::Call {
                        target, result_ty, ..
                    } => Some(format!("{target:?} {result_ty:?}")),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        let wanted = shape(&expected.blocks[start.0].operations);
        assert!(!wanted.is_empty(), "the typed null is a call");
        let exhausted = g
            .blocks
            .iter()
            .filter(|block| block.exits.len() == 1 && shape(&block.operations) == wanted)
            .count();
        assert_eq!(exhausted, 1, "one arm builds exactly the typed null");
    }

    #[test]
    fn user_fn_named_find_map_is_not_recognised() {
        assert!(
            is_iterator_find_or_position_target(&CallTarget::function_path(["my_mod", "find_map"]))
                .is_none(),
            "leaf name find_map is not Iterator::find_map"
        );
    }

    fn iterator_position_target() -> CallTarget {
        CallTarget::function_path(
            ["slice", "iter", "Iter", "position"]
                .iter()
                .map(|s| (*s).to_string()),
        )
    }

    fn iterator_position_production_target() -> CallTarget {
        CallTarget::function_path(
            [
                "slice",
                "iter",
                "Iter",
                "<impl core::iter::traits::iterator::Iterator<core::slice::iter::Iter<v0>>>",
                "position",
            ]
            .iter()
            .map(|s| (*s).to_string()),
        )
    }

    fn iterator_position_identity_segments_target() -> CallTarget {
        CallTarget::FunctionPath {
            segments: ["slice", "iter", "Iter", "position"]
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            resolved_path: Some(crate::parse::CallPath::from_segments([
                "core",
                "slice",
                "iter",
                "<Impl>",
                "<impl core::iter::traits::iterator::Iterator<core::slice::iter::Iter<v0>>>",
                "position",
            ])),
            fun_decl_id: None,
            generic_rust_args: Vec::new(),
            specialization: crate::parse::GraphSpecialization::Regular,
            is_closure_body: false,
        }
    }

    fn iterator_position_site(result_var: Variable) -> IteratorPositionSite {
        IteratorPositionSite {
            result_var,
            call_once_owner: "test::closure".into(),
            payload_ty: ValueType::Int,
            payload_class_root: None,
            args_tuple_suffix: "<i64>".into(),
            gc_mut_ref_root: None,
            inner_item_ty: ValueType::Int,
            option_owner: "core::option::Option".into(),
            some_owner: "core::option::Option::Some".into(),
            index_ty: ValueType::Unsigned,
            some_vsid: None,
            none_vsid: None,
        }
    }

    fn build_iterator_position_two_blocks() -> (FunctionGraph, Variable) {
        let mut g = FunctionGraph::new("test_iterator_position");
        let n = g.startblock;
        let container = g
            .push_op_var(
                n,
                OpKind::Call {
                    target: CallTarget::function_path(["some", "container", "make"]),
                    args: Vec::new(),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let it = g
            .push_op_var(
                n,
                OpKind::Call {
                    target: iter_target(),
                    args: crate::model::call_args(vec![container]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let env = g.push_op_var(n, OpKind::ConstInt(7), true).unwrap();
        let (a, a_args) = g.create_block_with_arg_vars(2);
        let it_a = a_args[0].clone();
        let env_a = a_args[1].clone();
        let found = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: iterator_position_target(),
                    args: crate::model::call_args(vec![it_a, env_a]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let (b, _b_args) = g.create_block_with_arg_vars(1);
        g.set_return(b, None);
        g.set_goto(n, a, vec![it.clone(), env.clone()]);
        g.set_goto(a, b, vec![found.clone()]);
        (g, found)
    }

    #[test]
    fn iterator_position_path_is_recognised() {
        assert_eq!(
            is_iterator_find_or_position_target(&iterator_position_target()),
            Some(IteratorFindKind::Position)
        );
        assert_eq!(
            is_iterator_find_or_position_target(&iterator_position_production_target()),
            Some(IteratorFindKind::Position)
        );
        assert!(
            is_iterator_find_or_position_target(&CallTarget::method("position", None)).is_none()
        );
        assert!(
            is_iterator_find_or_position_target(&CallTarget::function_path(["user", "position"]))
                .is_none()
        );
        assert!(is_iterator_find_or_position_target(&iterator_any_target()).is_none());
        assert!(!is_iterator_any_target(&iterator_position_target()));
        assert_eq!(
            is_iterator_find_or_position_target(&iterator_position_identity_segments_target()),
            Some(IteratorFindKind::Position),
            "FUN_DECL_IDENT slice::iter::<Impl>::<impl Iterator<Iter>>::position is Iterator::position"
        );
    }

    /// A user function named `position` stays a residual Call.
    #[test]
    fn user_fn_named_position_stays_a_normal_call() {
        let target = CallTarget::function_path(["user", "position"]);
        assert!(
            is_iterator_find_or_position_target(&target).is_none(),
            "leaf name position is not Iterator::position"
        );
        let mut g = FunctionGraph::new("user_position");
        let n = g.startblock;
        let it = g.push_op_var(n, OpKind::ConstInt(0), true).unwrap();
        let env = g.push_op_var(n, OpKind::ConstInt(1), true).unwrap();
        let found = g
            .push_op_var(
                n,
                OpKind::Call {
                    target,
                    args: crate::model::call_args(vec![it, env]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        g.set_return(n, Some(found));
        let nexts = rewire_iterator_position_sites(&mut g, &[]);
        assert!(
            nexts.is_empty(),
            "capture does not fire for a user fn named position"
        );
        assert_eq!(
            count_calls(&g, |t| is_iterator_find_or_position_target(t)
                == Some(IteratorFindKind::Position)),
            0,
            "user fn named position is not Iterator::position"
        );
        assert_eq!(
            count_calls(&g, |t| matches!(
                t,
                CallTarget::FunctionPath { segments, .. }
                    if segments.as_slice() == ["user", "position"]
            )),
            1,
            "user fn named position stays a normal call"
        );
    }

    /// `xs.iter().position(f)` becomes `next` + `call_mut` + an
    /// `Option<usize>` early-exit (`SomeList.iter` / `SomeIterator.next`,
    /// then the predicate). The Opaque `position` residual must not
    /// survive.
    #[test]
    fn rewrite_lowers_iterator_position_to_next_call_mut_option() {
        let (mut g, found) = build_iterator_position_two_blocks();
        let nexts = rewire_iterator_position_sites(&mut g, &[iterator_position_site(found)]);
        assert_eq!(nexts.len(), 1, "the position chain must fold");
        assert_eq!(
            count_calls(&g, |t| is_iterator_find_or_position_target(t)
                == Some(IteratorFindKind::Position)),
            0,
            "Iterator::position residual must be gone"
        );
        assert_eq!(
            count_calls(
                &g,
                |t| matches!(t, CallTarget::Method { name, .. } if name == "call_mut")
            ),
            1,
            "the Some arm calls the closure through call_mut"
        );
        assert_eq!(
            count_calls(
                &g,
                |t| matches!(t, CallTarget::Method { name, .. } if name == "next")
            ),
            1,
            "synthesized next on the inner iterator"
        );
        let has_some = g.blocks.iter().flat_map(|b| &b.operations).any(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::SyntheticTransparentCtor { name, .. },
                    ..
                } if name == "Some"
            )
        });
        let has_none = g.blocks.iter().flat_map(|b| &b.operations).any(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::SyntheticTransparentCtor { name, .. },
                    ..
                } if name == "None"
            )
        });
        assert!(has_some, "found arm emits Option::Some");
        assert!(has_none, "exhausted arm emits Option::None");
    }
}
