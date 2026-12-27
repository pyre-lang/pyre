//! JIT inlining policy.
//!
//! Translated from `rpython/jit/codewriter/policy.py`.
//!
//! `JitPolicy` decides which graphs the codewriter should "look inside"
//! and inline-trace.  RPython models this as a base class with a virtual
//! `look_inside_function`; subclasses (e.g. `StopAtXPolicy`) override that
//! one method.  In Rust we use a trait + state struct so subclasses share
//! the bookkeeping fields.
//!
//! ## Subclasses
//!
//! `pypy/module/pypyjit/policy.py` `PyPyJitPolicy` overrides
//! `look_inside_function` to reject whole interpreter modules by
//! `func.__module__`.  Its pyre port lives beside the interpreter
//! (`pyre-interpreter/src/module/pypyjit/policy.rs`) and reaches the
//! translator through `analyze_multiple_pipeline_from_llbc_with_modules`'s
//! `policy` argument, the way `targetpypystandalone.py jitpolicy` hands it to
//! `apply_jit`.  It reads the module off `graph.func.module`
//! ([`crate::model::FuncEffects::module`]), which the front end stamps from
//! each function's Charon name. `_elidable_function_`, `_jit_look_inside_`
//! and `_jit_unroll_safe_` are the same object's fields.
//!
//! A callee with no registered graph never reaches this policy:
//! `call.py guess_call_kind` answers `'residual'` for a funcobj without a
//! graph, and `find_all_graphs` only enqueues callees that have one.  In pyre
//! that covers every body outside the lowered crate set (Rust stdlib,
//! unextracted crates).  The contract is pinned by
//! `tests/interpreter_lowering/test_phase_d_find_all_graphs_parity.rs::
//! find_all_graphs_leaves_unregistered_targets_as_residual`.

use std::collections::HashSet;

use crate::flowspace::model::ConstValue;
use crate::model::{Block, BlockId, FunctionGraph, LinkArg, OpKind, ValueType};

/// policy.py: shared mutable state and the default classifier.
///
/// `JitPolicy.__init__` initializes:
///   - `self.unsafe_loopy_graphs = set()`
///   - `self.supports_floats = False`
///   - `self.supports_longlong = False`
///   - `self.supports_singlefloats = False`
///   - `self.jithookiface = jithookiface`
#[derive(Debug, Clone, Default)]
pub struct JitPolicyState {
    pub unsafe_loopy_graphs: HashSet<String>,
    /// Graphs refused by `interior_ptr::escaping_field_address`. Each one is
    /// reported once.
    pub escaping_field_address_graphs: HashSet<String>,
    pub supports_floats: bool,
    pub supports_longlong: bool,
    pub supports_singlefloats: bool,
    /// policy.py:16: optional `jithookiface`.  Pyre does not yet expose
    /// JIT hooks, so this stays as a marker placeholder.
    pub jithookiface: Option<()>,
}

impl JitPolicyState {
    /// policy.py:11-16: constructor.
    pub fn new() -> Self {
        Self::default()
    }

    /// policy.py:18-19
    pub fn set_supports_floats(&mut self, flag: bool) {
        self.supports_floats = flag;
    }

    /// policy.py:21-22
    pub fn set_supports_longlong(&mut self, flag: bool) {
        self.supports_longlong = flag;
    }

    /// policy.py:24-25
    pub fn set_supports_singlefloats(&mut self, flag: bool) {
        self.supports_singlefloats = flag;
    }

    /// policy.py `dump_unsafe_loops`.
    ///
    /// ```python
    /// def dump_unsafe_loops(self):
    ///     f = udir.join("unsafe-loops.txt").open('w')
    ///     strs = [str(graph) for graph in self.unsafe_loopy_graphs]
    ///     strs.sort()
    ///     for graph in strs:
    ///         print(graph, file=f)
    ///     f.close()
    /// ```
    ///
    /// RPython's `udir` is the translator's per-run temp directory.
    /// [`Self::dump_unsafe_loops_to_udir`] writes `udir/unsafe-loops.txt`.
    /// Tests pass an explicit path.
    pub fn dump_unsafe_loops(&self, path: &std::path::Path) -> std::io::Result<()> {
        use std::io::Write;
        let mut strs: Vec<&String> = self.unsafe_loopy_graphs.iter().collect();
        strs.sort();
        let mut f = std::fs::File::create(path)?;
        for graph in strs {
            writeln!(f, "{}", graph)?;
        }
        Ok(())
    }

    /// `udir.join("unsafe-loops.txt")`.
    pub fn dump_unsafe_loops_to_udir(&self) -> std::io::Result<()> {
        self.dump_unsafe_loops(&crate::tool::udir::udir().join("unsafe-loops.txt"))
    }
}

/// `JitPolicy` interface.
///
/// policy.py:10 `class JitPolicy`. `look_inside_function` is the only
/// upstream method designed for subclassing; everything else is a default
/// implementation calling it.
pub trait JitPolicy {
    fn state(&self) -> &JitPolicyState;
    fn state_mut(&mut self) -> &mut JitPolicyState;

    /// policy.py — return `True` for every function by default.
    /// `StopAtXPolicy` overrides this.
    ///
    /// Upstream passes `graph.func`. The function object's attributes this
    /// policy reads live on [`crate::model::FuncEffects`]: `elidable`,
    /// `jit_look_inside`, `unroll_safe`, and `module`.
    fn look_inside_function(&self, _func: &FunctionGraph) -> bool {
        true
    }

    /// Capture `look_inside_function` for helpers minted after
    /// `find_all_graphs`. `policy.py look_inside_graph` delegates to the
    /// policy in use; a late `alloc_and_set` family must see that override
    /// rather than this default `true`.
    fn snapshot_look_inside_function(&self) -> Box<dyn Fn(&FunctionGraph) -> bool> {
        Box::new(|_func| true)
    }

    /// policy.py `_reject_function(func)`.
    ///
    /// `_elidable_function_` is always opaque. So is a function whose
    /// module starts with `rpython.rtyper.module.` — the helpers under
    /// `majit_translate::translator::rtyper::module::`. `ll_math` lives
    /// under `lltypesystem.module` and is not in that prefix.
    /// `func.__module__ or '?'` is `'?'` when the attribute is missing
    /// or empty, and `'?'` does not match the prefix.
    fn _reject_function(&self, func: &FunctionGraph) -> bool {
        if func.func.elidable {
            return true;
        }
        let module = func
            .func
            .module
            .as_deref()
            .filter(|module| !module.is_empty())
            .unwrap_or("?");
        module.starts_with("majit_translate::translator::rtyper::module::")
    }

    /// Header-only fast pre-check (`look_inside_graph` without body inspection).
    ///
    /// Returns `false` when `specialize:memo`, `dont_look_inside`, `elidable`,
    /// `_reject_function`, or `look_inside_function` already rules the callee
    /// out before building its `LazyGraph` body.
    fn look_inside_header(&mut self, header: &FunctionGraph) -> bool {
        if header.has_specialize_memo_hint() {
            record_look_inside_decline("specialize-memo", header);
            return false;
        }
        if let Some(reason) = see_function_decline_reason(self, header) {
            record_look_inside_decline(reason, header);
            return false;
        }
        true
    }

    /// policy.py `look_inside_graph(graph)`.
    ///
    /// `func._jit_look_inside_` overrides everything; otherwise we
    /// combine `look_inside_function` and `_reject_function`.  Loops
    /// disqualify a graph unless it is `_jit_unroll_safe_`.  A
    /// reject due to loops is recorded in `unsafe_loopy_graphs`.
    ///
    /// A codewriter [`FunctionGraph`] always carries `func`. The
    /// `AttributeError` arm (see the function, skip `unroll_safe`) is
    /// the flow-graph case with no func object, which this type does
    /// not represent.
    fn look_inside_graph(&mut self, graph: &FunctionGraph) -> bool {
        // `specialize.py memo` / `MemoDesc.pycall` evaluate the host
        // callable and never `recursivecall` the original body, so that
        // graph is not in `translator.graphs`. Harvested LLBC still has
        // it; declining is `funcobj.graph is None` for `call.py
        // find_all_graphs`. `_jit_look_inside_` cannot override this:
        // the Mutex/HashMap body is not a JIT graph.
        if graph.has_specialize_memo_hint() {
            record_look_inside_decline("specialize-memo", graph);
            return false;
        }
        // A looked-inside body that skipped a local user `Drop` would
        // record the constructor stores and never the destructor. Refuse
        // the graph so the compiled `Drop::drop` runs as a residual call.
        if graph
            .notes
            .iter()
            .any(|note| note == crate::decline::UNLOWERED_USER_DROP)
        {
            record_look_inside_decline("unlowered-user-drop", graph);
            return false;
        }
        // An integer is no GC root: a collection would leave the address of
        // a moved array dangling (`rffi.py` `get_nonmovingbuffer_ll`).
        // Likewise an address-pair slice at a place with no Repr for it.
        // Both are the value-type clause of `res` below
        // (`contains_unsupported_variable_type`).
        let slice_decline = slice_repr_decline(graph);
        // A `Drop::drop` body is an ordinary graph. `FinallyBlock.handle`
        // records the finally body as traced ops; the same `_jit_look_inside_`,
        // loop / `_jit_unroll_safe_`, and `dont_look_inside` rules below
        // decide (`policy.py` `JitPolicy.look_inside_graph`).
        let mut contains_loop = !find_backedges(graph).is_empty();
        let header_decline = see_function_decline_reason(self, graph);
        let see_function = header_decline.is_none();
        contains_loop = contains_loop && !graph.func.unroll_safe;

        // The address of a GC object's field passed to a residual call: no
        // word of the graph holds it. Like an unsupported variable type, it
        // refuses a function the policy would otherwise see.
        let field_address_escapes = graph
            .notes
            .iter()
            .any(|note| note == crate::decline::ESCAPING_GC_FIELD_ADDRESS);
        // The address of an element field that leaves the graph has no
        // word for the field (`InteriorPtrRepr.lowleveltype`), so it counts
        // as an unsupported variable type: the compiled body runs as a
        // residual call.
        let escape = if see_function {
            crate::codewriter::interior_ptr::escaping_field_address(graph)
        } else {
            None
        };
        if let Some(escape) = &escape
            && self
                .state_mut()
                .escaping_field_address_graphs
                .insert(graph.name.clone())
        {
            eprintln!(
                "[escaping-field-address] graph={} field={} use={}",
                graph.name, escape.field, escape.used_by
            );
        }

        let res = see_function
            && !field_address_escapes
            && slice_decline.is_none()
            && !contains_unsupported_variable_type(
                graph,
                self.state().supports_floats,
                self.state().supports_longlong,
                self.state().supports_singlefloats,
            )
            && escape.is_none();
        if res && contains_loop {
            self.state_mut()
                .unsafe_loopy_graphs
                .insert(graph.name.clone());
        }
        let res = res && !contains_loop;
        // policy.py:71-83 `access_directly` virtualizable safety gate.
        //
        // RPython raises `ValueError("access_directly on a function which
        // we don't see ...")` when three conditions meet:
        //   - `see_function` is True (annotator determined the function is
        //     part of the JIT-visible graph set),
        //   - `res` is False (loops or unsupported types mean
        //     `look_inside_graph` decided not to trace into it),
        //   - `graph.access_directly` is True (`specialize.py
        //     default_specialize` set this on the `(AccessDirect, key)`
        //     copy `cachedgraph` built for a flagged argument).
        //
        // Turning the call into a residual call while the function
        // accesses a virtualizable would silently desynchronise the
        // virtualizable from the JIT's view; upstream therefore aborts
        // translation loudly. The flag lives only on that copy; a regular
        // graph of the same function that `look_inside_graph` declines
        // stays residual without panicking. `cutover::check_access_directly_sanity`
        // asserts that no graph outside the JIT graph set carries the flag.
        if see_function && !res && graph.access_directly {
            panic!(
                "access_directly on a function which we don't see: {}",
                graph.name
            );
        }
        // A `false` here is the policy's refusal to let this callee become
        // a JitCode, and it reaches the caller as a bare `bool` — four
        // structurally different clauses collapsed into one answer.
        // `unsafe_loopy_graphs` already records ONE of them (and only when
        // `res` was still true at that point), so it cannot stand in for
        // the rest.  Re-derive which clause refused; guarded on the census
        // so the extra predicate calls never run on the decision path they
        // measure.
        if !res {
            let reason = if let Some(reason) = header_decline.or(slice_decline) {
                reason
            } else if field_address_escapes {
                "escaping-gc-field-address"
            } else if escape.is_some() {
                "escaping-field-address"
            } else if contains_loop {
                "loop-without-unroll_safe"
            } else {
                "unsupported-variable-type"
            };
            record_look_inside_decline(reason, graph);
        }
        res
    }
}

/// The clause of `look_inside_graph`'s `see_function` that refuses `graph`,
/// if any. `_jit_look_inside_` overrides the policy in both directions.
pub(crate) fn see_function_decline_reason(
    policy: &(impl JitPolicy + ?Sized),
    graph: &FunctionGraph,
) -> Option<&'static str> {
    let see_function = if let Some(flag) = graph.func.jit_look_inside {
        flag
    } else {
        policy.look_inside_function(graph) && !policy._reject_function(graph)
    };
    if see_function {
        return None;
    }
    Some(if graph.func.jit_look_inside == Some(false) {
        "dont_look_inside-hint"
    } else if graph.func.elidable {
        "elidable-hint"
    } else if policy._reject_function(graph) {
        "rtyper-module"
    } else {
        "look_inside_function-said-no"
    })
}

/// The note of an address-pair slice in `graph` at a place with no Repr
/// for it.
pub(crate) fn slice_repr_decline(graph: &FunctionGraph) -> Option<&'static str> {
    [
        crate::decline::MOVING_ARRAY_ADDRESS,
        crate::decline::ADDRESS_PAIR_WITHOUT_REPR,
    ]
    .into_iter()
    .find(|reason| graph.notes.iter().any(|note| note == reason))
}

/// The note for which `look_inside_graph` refuses `graph` whatever calls it:
/// the compiled body has to run. A caller's own policy check comes before the
/// marked callees are spliced into it, so such a graph is not inlined either.
pub(crate) fn compiled_body_decline(graph: &FunctionGraph) -> Option<&'static str> {
    [
        crate::decline::UNLOWERED_USER_DROP,
        crate::decline::ESCAPING_GC_FIELD_ADDRESS,
    ]
    .into_iter()
    .find(|reason| graph.notes.iter().any(|note| note == reason))
    .or_else(|| slice_repr_decline(graph))
}

fn record_look_inside_decline(reason: &'static str, graph: &FunctionGraph) {
    if crate::decline::enabled() {
        crate::decline::record(
            crate::decline::gate::LOOK_INSIDE_GRAPH,
            reason,
            format_args!(
                "{}",
                graph
                    .source_identity
                    .as_deref()
                    .unwrap_or(graph.name.as_str())
            ),
        );
    }
}

/// Default policy: equivalent to instantiating `JitPolicy()` in RPython.
#[derive(Debug, Clone, Default)]
pub struct DefaultJitPolicy {
    pub state: JitPolicyState,
}

impl DefaultJitPolicy {
    pub fn new() -> Self {
        Self {
            state: JitPolicyState::new(),
        }
    }
}

impl JitPolicy for DefaultJitPolicy {
    fn state(&self) -> &JitPolicyState {
        &self.state
    }
    fn state_mut(&mut self) -> &mut JitPolicyState {
        &mut self.state
    }
}

/// policy.py `class StopAtXPolicy(JitPolicy)`.
///
/// Excludes a fixed list of function names from inlining.  Used by
/// translator tests that need to JIT-compile one half of a graph and
/// keep the other half opaque.
#[derive(Debug, Clone, Default)]
pub struct StopAtXPolicy {
    pub state: JitPolicyState,
    /// policy.py: `self.funcs = funcs` — list of opaque names.
    pub funcs: Vec<String>,
}

impl StopAtXPolicy {
    pub fn new(funcs: Vec<String>) -> Self {
        Self {
            state: JitPolicyState::new(),
            funcs,
        }
    }
}

impl JitPolicy for StopAtXPolicy {
    fn state(&self) -> &JitPolicyState {
        &self.state
    }
    fn state_mut(&mut self) -> &mut JitPolicyState {
        &mut self.state
    }
    /// policy.py: `return func not in self.funcs`.
    fn look_inside_function(&self, func: &FunctionGraph) -> bool {
        !self.funcs.iter().any(|f| f == &func.name)
    }

    fn snapshot_look_inside_function(&self) -> Box<dyn Fn(&FunctionGraph) -> bool> {
        let funcs = self.funcs.clone();
        Box::new(move |func| !funcs.iter().any(|f| f == &func.name))
    }
}

/// `policy.py contains_unsupported_variable_type(graph, ...)`.
///
/// ```python
/// def contains_unsupported_variable_type(graph, supports_floats,
///                                               supports_longlong,
///                                               supports_singlefloats):
///     getkind = history.getkind
///     try:
///         for block in graph.iterblocks():
///             for v in block.inputargs:
///                 getkind(v.concretetype, ...)
///             for op in block.operations:
///                 for v in op.args:
///                     getkind(v.concretetype, ...)
///                 v = op.result
///                 getkind(v.concretetype, ...)
///     except NotImplementedError as e:
///         log.WARNING('%s, ignoring graph' % (e,))
///         log.WARNING('  %s' % (graph,))
///         return True
///     return False
/// ```
///
/// Upstream reaches every value's type through `v.concretetype` and calls
/// [`crate::model::try_getkind`] on `block.inputargs`, `op.args` and
/// `op.result`. At `find_all_graphs` that cell is usually still unset.
/// The width the codewriter later reads lives on the [`ValueType`] an
/// [`OpKind`] declares, so the same `getkind` rules are applied there
/// ([`value_type_has_kind`], [`collect_declared_value_types`]) over the
/// startblock-reachable closure `graph.iterblocks()` yields. A set
/// `concretetype` is asked as well, including link constants.
///
/// A `true` result is the `NotImplementedError` that residualizes the
/// graph. `look_inside_graph` records it as `"unsupported-variable-type"`.
pub fn contains_unsupported_variable_type(
    graph: &FunctionGraph,
    supports_floats: bool,
    supports_longlong: bool,
    supports_singlefloats: bool,
) -> bool {
    // `iterblocks()` parity (`rpython/flowspace/model.py`): the
    // startblock-reachable closure over `Block.exits`, id-keyed because
    // block ids need not be index-aligned with `blocks` storage order.
    let by_id: std::collections::HashMap<BlockId, &Block> =
        graph.blocks.iter().map(|b| (b.id, b)).collect();
    let mut block_seen: HashSet<BlockId> = HashSet::new();
    let mut stack = vec![graph.startblock];
    let mut declared: Vec<&ValueType> = Vec::new();
    while let Some(bid) = stack.pop() {
        if !block_seen.insert(bid) {
            continue;
        }
        let Some(block) = by_id.get(&bid) else {
            continue;
        };
        if block.inputargs.iter().any(|var| {
            variable_concretetype_refused(
                var,
                supports_floats,
                supports_longlong,
                supports_singlefloats,
            )
        }) {
            return true;
        }
        for op in &block.operations {
            if indirect_call_abi_reject(graph, &op.kind).is_some() {
                return true;
            }
            declared.clear();
            collect_declared_value_types(&op.kind, &mut declared);
            if declared.iter().any(|ty| {
                !value_type_has_kind(
                    ty,
                    supports_floats,
                    supports_longlong,
                    supports_singlefloats,
                )
            }) {
                return true;
            }
            if crate::inline::op_variable_refs(&op.kind).iter().any(|var| {
                variable_concretetype_refused(
                    var,
                    supports_floats,
                    supports_longlong,
                    supports_singlefloats,
                )
            }) {
                return true;
            }
            if op.result.as_ref().is_some_and(|var| {
                variable_concretetype_refused(
                    var,
                    supports_floats,
                    supports_longlong,
                    supports_singlefloats,
                )
            }) {
                return true;
            }
        }
        if block.exits.iter().flat_map(|link| &link.args).any(|arg| {
            link_arg_refused(
                arg,
                supports_floats,
                supports_longlong,
                supports_singlefloats,
            )
        }) {
            return true;
        }
        stack.extend(block.exits.iter().rev().map(|e| e.target));
    }
    false
}

/// Why `getkind(funcptr.concretetype)` has no answer for an indirect call.
///
/// Upstream every `Ptr(FuncType)` has one C ABI, so `pyjitpl.py`
/// `do_residual_or_indirect_call` may residual-call any pointer its
/// `bytecode_for_address` misses. A Rust pointer has the ABI of its declared
/// types; one that neither a word call nor the call stub of its type reaches
/// has no register kind. The family does not matter: a member without a
/// jitcode misses as well, and the blackhole calls the pointer without a
/// lookup. A constant callee is exempt. Its `getfunctionptr` is the published
/// word adapter.
fn indirect_call_abi_reject(graph: &FunctionGraph, kind: &OpKind) -> Option<&'static str> {
    let OpKind::IndirectCall {
        funcptr,
        args,
        signature,
        ..
    } = kind
    else {
        return None;
    };
    let arg_words = args
        .iter()
        .filter(|arg| FunctionGraph::concretetype_of(arg) != crate::model::ConcreteType::Void)
        .count();
    let reject =
        crate::fnaddr_publication::fn_ptr_residual(signature.as_deref(), arg_words).err()?;
    crate::codewriter::jtransform::fn_const_target_for_var(graph, funcptr, 0)
        .is_none()
        .then_some(reject)
}

fn variable_concretetype_refused(
    var: &crate::flowspace::model::Variable,
    supports_floats: bool,
    supports_longlong: bool,
    supports_singlefloats: bool,
) -> bool {
    var.concretetype().is_some_and(|ty| {
        crate::model::try_getkind(
            &ty,
            supports_floats,
            supports_longlong,
            supports_singlefloats,
        )
        .is_err()
    })
}

fn link_arg_refused(
    arg: &LinkArg,
    supports_floats: bool,
    supports_longlong: bool,
    supports_singlefloats: bool,
) -> bool {
    match arg {
        LinkArg::Value(var) => variable_concretetype_refused(
            var,
            supports_floats,
            supports_longlong,
            supports_singlefloats,
        ),
        LinkArg::Const(constant) => {
            if matches!(
                constant.value,
                ConstValue::Int128(_) | ConstValue::UInt128(_) | ConstValue::Long(_)
            ) {
                return true;
            }
            if matches!(constant.value, ConstValue::Float(_)) && !supports_floats {
                return true;
            }
            constant.concretetype.as_ref().is_some_and(|ty| {
                crate::model::try_getkind(
                    ty,
                    supports_floats,
                    supports_longlong,
                    supports_singlefloats,
                )
                .is_err()
            })
        }
    }
}

/// Whether `history.py getkind(TYPE, ...)` has a register kind for a
/// [`ValueType`], or raises `NotImplementedError` on it.
///
/// `Float` needs `supports_floats`. `SingleFloat` needs
/// `supports_singlefloats` and then banks as an int. `Int128` /
/// `UInt128` are 16 bytes; `supports_longlong` only rescues a primitive
/// whose width is exactly 8, and no [`ValueType`] is that case (`Int`
/// is word-sized). On a 64-bit host an 8-byte `SignedLongLong`
/// concretetype is `Signed` even when `supports_longlong` is false —
/// that check lives in [`crate::model::try_getkind`], not here.
fn value_type_has_kind(
    ty: &ValueType,
    supports_floats: bool,
    supports_longlong: bool,
    supports_singlefloats: bool,
) -> bool {
    let _ = supports_longlong;
    match ty {
        ValueType::Int128 | ValueType::UInt128 => false,
        ValueType::SingleFloat => supports_singlefloats,
        ValueType::Float => supports_floats,
        ValueType::Int
        | ValueType::Unsigned
        | ValueType::Bool
        | ValueType::State
        | ValueType::Ref(_)
        | ValueType::Str
        | ValueType::StringBuilder
        | ValueType::Unknown
        | ValueType::Void => true,
    }
}

/// Append the [`ValueType`]s one operation declares to `out`.
///
/// Two surfaces declare one.  Most variants carry it in a `ty` /
/// `item_ty` / `result_ty` field, which is what the `value_type_to_kind`
/// copies read.  The `ConstInt128` / `ConstUInt128` variants carry no
/// such field — the width is in the variant name and the payload is a
/// Rust literal — but they are the op form of upstream's
/// `Constant(value, SignedLongLongLong)` operand, which `policy.py:96-98`
/// reaches through `op.args` and refuses like any other value.  They
/// report the type they materialise, so a graph holding a 128-bit
/// literal is refused here instead of panicking later in
/// `assembler.rs`'s opname formation.
///
/// The match is exhaustive and deliberately carries no wildcard arm: an
/// `OpKind` variant added with a `ValueType` field has to be classified
/// here, and until it is the crate does not compile.  A wildcard would
/// let a new carrier of a 128-bit type pass the policy gate and reach
/// `value_type_to_kind`, which panics rather than declining.
pub fn collect_declared_value_types<'a>(kind: &'a OpKind, out: &mut Vec<&'a ValueType>) {
    // The 128-bit constant variants have no `ValueType` field to borrow
    // from, and `ValueType` owns a `String` so it cannot be promoted to a
    // `&'static` from a `const`.  Name the two shapes once instead.
    static INT128: ValueType = ValueType::Int128;
    static UINT128: ValueType = ValueType::UInt128;
    static SINGLEFLOAT: ValueType = ValueType::SingleFloat;
    static FLOAT: ValueType = ValueType::Float;
    static GCREF: ValueType = ValueType::Ref(None);

    match kind {
        // The type of the value the op reads or writes.
        OpKind::Input { ty, .. }
        | OpKind::ConstSymbolic { ty, .. }
        | OpKind::FieldRead { ty, .. }
        | OpKind::FieldWrite { ty, .. }
        | OpKind::InteriorPtrExpose { ty, .. }
        | OpKind::VableFieldRead { ty, .. }
        | OpKind::VableFieldWrite { ty, .. }
        | OpKind::LoadStatic { ty, .. } => out.push(ty),

        // The element type of the array or interior field addressed.
        OpKind::NewArray { item_ty, .. }
        | OpKind::NewArrayClear { item_ty, .. }
        | OpKind::NewListClear { item_ty, .. }
        | OpKind::ArrayRead { item_ty, .. }
        | OpKind::ArrayWrite { item_ty, .. }
        | OpKind::RawLoad { item_ty, .. }
        | OpKind::RawStore { item_ty, .. }
        | OpKind::GcLoadIndexed { item_ty, .. }
        | OpKind::InteriorFieldRead { item_ty, .. }
        | OpKind::InteriorFieldWrite { item_ty, .. }
        | OpKind::VableArrayRead { item_ty, .. }
        | OpKind::VableArrayWrite { item_ty, .. }
        | OpKind::VableArrayLen { item_ty, .. } => out.push(item_ty),
        OpKind::LoadThroughPtr { raw: Some(raw), .. } => out.push(&raw.item_ty),
        OpKind::LoadThroughPtr { raw: None, .. } => out.push(&GCREF),

        // The declared type of the op's result.
        OpKind::Call { result_ty, .. }
        | OpKind::IndirectCall { result_ty, .. }
        | OpKind::BinOp { result_ty, .. }
        | OpKind::UnaryOp { result_ty, .. }
        | OpKind::IsInstance { result_ty, .. } => out.push(result_ty),

        // `policy.py:96-98`'s `for v in op.args: getkind(v.concretetype)`
        // over a `Constant` of the 16-byte primitive.
        OpKind::ConstInt128(_) => out.push(&INT128),
        OpKind::ConstUInt128(_) => out.push(&UINT128),
        // Likewise `Constant(value, SingleFloat)`.  This is the only way
        // the walk sees an `f32` literal: the variant declares no
        // `ValueType` field, and the literal's own type channel is not
        // one this walk reads.
        OpKind::ConstSingleFloat(_) => out.push(&SINGLEFLOAT),
        // `Constant(value, Float)`.
        OpKind::ConstFloat(_) => out.push(&FLOAT),

        // No value type declared.  The remaining constant variants carry
        // a Rust literal whose kind is fixed by the variant name, and the
        // call variants downstream of `jtransform` carry a `result_kind`
        // char that `value_type_to_kind` already produced.
        OpKind::ConstInt(_)
        | OpKind::ConstFnAddr { .. }
        | OpKind::ConstVtable { .. }
        | OpKind::ConstUInt(_)
        | OpKind::ConstBool(_)
        | OpKind::ConstStr(_)
        | OpKind::ConstInternedStr(_)
        | OpKind::ConstRef(_)
        | OpKind::ConstPrebuilt { .. }
        | OpKind::ConstRefNull
        | OpKind::ConstNone
        | OpKind::ConstRefAddr(_)
        | OpKind::New { .. }
        | OpKind::NewWithVtable { .. }
        | OpKind::RawMalloc { .. }
        | OpKind::RawFree { .. }
        | OpKind::ArrayLen { .. }
        | OpKind::GuardTrue { .. }
        | OpKind::GuardFalse { .. }
        | OpKind::GuardValue { .. }
        | OpKind::GuardClass { .. }
        | OpKind::VableForce { .. }
        | OpKind::Hint { .. }
        | OpKind::CallElidable { .. }
        | OpKind::CallResidual { .. }
        | OpKind::CallMayForce { .. }
        | OpKind::InlineCall { .. }
        | OpKind::RecursiveCall { .. }
        | OpKind::JitDebug { .. }
        | OpKind::AssertGreen { .. }
        | OpKind::CurrentTraceLength
        | OpKind::IsConstant { .. }
        | OpKind::IsVirtual { .. }
        | OpKind::ConditionalCall { .. }
        | OpKind::ConditionalCallValue { .. }
        | OpKind::RecordKnownResult { .. }
        | OpKind::RecordQuasiImmutField { .. }
        | OpKind::JitForceQuasiImmutable { .. }
        | OpKind::Live { .. }
        | OpKind::JitMergePoint { .. }
        | OpKind::LoopHeader { .. }
        | OpKind::Abort { .. }
        | OpKind::NewTuple { .. }
        | OpKind::NewList { .. }
        | OpKind::GetSlice { .. }
        | OpKind::ExtendWithCharp { .. }
        | OpKind::StoreThroughPtr { .. }
        | OpKind::LoweredBlackholeOp { .. } => {}
    }
}

/// `rpython.translator.backendopt.support.find_backedges(graph)`.
///
/// Standard DFS classification: edges from a block back to an ancestor
/// in the current DFS stack are back edges.  Returns the list of back
/// edges as `(from_block, to_block)` pairs.
///
/// Walks the startblock-reachable, non-`dead` closure — the same
/// `iterblocks()` set `contains_unsupported_variable_type` uses.
/// Charon keeps unreachable BBs (orphan `on_unwind` chains) and `dead`
/// stubs in `graph.blocks`; RPython's flow graph never contains them.

fn find_backedges(graph: &FunctionGraph) -> Vec<(usize, usize)> {
    let by_id: std::collections::HashMap<BlockId, &Block> = graph
        .blocks
        .iter()
        .filter(|b| !b.dead)
        .map(|b| (b.id, b))
        .collect();
    let mut backedges = Vec::new();
    let mut seen: HashSet<BlockId> = HashSet::new();
    let mut seeing: HashSet<BlockId> = HashSet::new();
    if !by_id.contains_key(&graph.startblock) {
        return backedges;
    }
    seen.insert(graph.startblock);
    find_backedges_dfs(
        &by_id,
        graph.startblock,
        &mut seen,
        &mut seeing,
        &mut backedges,
    );
    backedges
}

fn find_backedges_dfs(
    by_id: &std::collections::HashMap<BlockId, &Block>,
    block_id: BlockId,
    seen: &mut HashSet<BlockId>,
    seeing: &mut HashSet<BlockId>,
    backedges: &mut Vec<(usize, usize)>,
) {
    seeing.insert(block_id);
    let Some(block) = by_id.get(&block_id) else {
        seeing.remove(&block_id);
        return;
    };
    // `iterblocks` derives the successor set from `Block.exits` only;
    // final blocks (`exits == ()`) have no outgoing targets. Skip a
    // `dead` / missing target — it is a Charon CFG artefact, not a
    // source-level back-edge.
    for target in block.exits.iter().map(|link| link.target) {
        if !by_id.contains_key(&target) {
            continue;
        }
        if seen.contains(&target) {
            if seeing.contains(&target) {
                backedges.push((block_id.0, target.0));
            }
        } else {
            seen.insert(target);
            find_backedges_dfs(by_id, target, seen, seeing, backedges);
        }
    }
    seeing.remove(&block_id);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::FunctionGraph;

    fn make_func(name: &str, hints: Vec<&str>) -> FunctionGraph {
        let mut graph = FunctionGraph::new(name);
        for hint in hints {
            graph.push_hint(hint);
        }
        graph
    }

    #[test]
    fn default_look_inside_function_returns_true() {
        let policy = DefaultJitPolicy::new();
        let f = make_func("foo", vec![]);
        assert!(policy.look_inside_function(&f));
    }

    #[test]
    fn elidable_hint_rejects_function() {
        let policy = DefaultJitPolicy::new();
        let f = make_func("foo", vec!["elidable"]);
        assert!(policy._reject_function(&f));
    }

    #[test]
    fn look_inside_hints_override_default() {
        // test_policy.py `test_dont_look_inside`.
        let mut policy = DefaultJitPolicy::new();
        for hint in ["jit_look_inside=false", "dont_look_inside"] {
            assert!(
                !policy.look_inside_graph(&make_func("foo", vec![hint])),
                "{hint}"
            );
        }
    }

    #[test]
    fn stop_at_x_policy_excludes_named_funcs() {
        let policy = StopAtXPolicy::new(vec!["stop_me".into()]);
        let stop = make_func("stop_me", vec![]);
        let other = make_func("other", vec![]);
        assert!(!policy.look_inside_function(&stop));
        assert!(policy.look_inside_function(&other));
    }

    /// Late mint reads this snapshot, not a fresh default policy.
    #[test]
    fn stop_at_x_snapshot_look_inside_function_matches_live() {
        let policy = StopAtXPolicy::new(vec!["stop_me".into()]);
        let snap = policy.snapshot_look_inside_function();
        let stop = make_func("stop_me", vec![]);
        let other = make_func("other", vec![]);
        assert_eq!(snap(&stop), policy.look_inside_function(&stop));
        assert_eq!(snap(&other), policy.look_inside_function(&other));
        assert!(!snap(&stop));
        assert!(snap(&other));
    }

    /// `policy.py:71-83`: a graph the codewriter refuses to look inside must
    /// not be `access_directly`. Pins the carrier as well as the gate: the
    /// flag reaches here on the `FunctionGraph`.
    #[test]
    #[should_panic(expected = "access_directly on a function which we don't see")]
    fn access_directly_on_a_loopy_graph_aborts() {
        let mut policy = DefaultJitPolicy::new();
        let mut g = FunctionGraph::new("loopy");
        let entry = g.startblock;
        g.set_goto(entry, entry, Vec::new());
        g.access_directly = true;
        policy.look_inside_graph(&g);
    }

    /// The refusal of an escaping GC field address goes through the same gate.
    #[test]
    #[should_panic(expected = "access_directly on a function which we don't see")]
    fn access_directly_on_a_graph_with_an_escaping_field_address_aborts() {
        let mut g = FunctionGraph::new("escaping");
        g.notes
            .push(crate::decline::ESCAPING_GC_FIELD_ADDRESS.to_string());
        g.access_directly = true;
        DefaultJitPolicy::new().look_inside_graph(&g);
    }

    /// An address-pair slice with no Repr declines the graph through the same
    /// gate.
    #[test]
    #[should_panic(expected = "access_directly on a function which we don't see")]
    fn access_directly_on_a_graph_without_a_slice_repr_aborts() {
        let mut g = FunctionGraph::new("slice");
        g.notes
            .push(crate::decline::ADDRESS_PAIR_WITHOUT_REPR.to_string());
        assert!(!DefaultJitPolicy::new().look_inside_graph(&g));
        g.access_directly = true;
        DefaultJitPolicy::new().look_inside_graph(&g);
    }

    /// The same graph without the flag is an ordinary decline, not an abort.
    #[test]
    fn a_loopy_graph_without_the_flag_only_declines() {
        let mut policy = DefaultJitPolicy::new();
        let mut g = FunctionGraph::new("loopy");
        let entry = g.startblock;
        g.set_goto(entry, entry, Vec::new());
        assert!(!policy.look_inside_graph(&g));
    }

    /// `policy.py`: a graph holding a value `history.getkind`
    /// refuses is refused here, not carried to the codewriter — where
    /// `value_type_to_kind` panics rather than declining.
    #[test]
    fn a_128_bit_result_type_is_unsupported() {
        let mut g = FunctionGraph::new("wide");
        let entry = g.startblock;
        g.push_op_var(entry, OpKind::input("x", ValueType::Int128), true);
        assert!(contains_unsupported_variable_type(&g, true, true, true));
    }

    /// The 128-bit constants declare their width through the variant
    /// name rather than a `ValueType` field, and are refused all the
    /// same — `policy.py:96-98` reaches upstream's equivalent
    /// `Constant(value, SignedLongLongLong)` through `op.args`.
    #[test]
    fn a_128_bit_constant_is_unsupported() {
        let mut g = FunctionGraph::new("wide_const");
        let entry = g.startblock;
        g.push_op_var(entry, OpKind::ConstUInt128(1), true);
        assert!(contains_unsupported_variable_type(&g, true, true, true));
    }

    #[test]
    fn a_128_bit_link_constant_is_unsupported() {
        let mut g = FunctionGraph::new("wide_link_const");
        let entry = g.startblock;
        let (target, _) = g.create_block_with_arg_vars(1);
        g.block_mut(entry).exits = vec![
            crate::model::Link::new_mixed(
                vec![LinkArg::Const(crate::flowspace::model::Constant::new(
                    ConstValue::UInt128(1),
                ))],
                target,
                None,
            )
            .with_prevblock(entry),
        ];
        assert!(contains_unsupported_variable_type(&g, true, true, true));
    }

    /// `history.py:58-61`: a singlefloat is refused unless the CPU
    /// supports one, and pyre's effective answer is the base backend's
    /// `False` (`backend/model.py:20`) because `warmspot.py:250` has no
    /// port. The flag is honoured rather than hardcoded, so both answers
    /// are asserted here — the `true` leg is what upstream's x86 gets
    /// (`backend/x86/runner.py`), and reaching it in pyre would need
    /// the singlefloat casts first.
    #[test]
    fn a_singlefloat_is_unsupported_unless_the_cpu_supports_one() {
        let mut g = FunctionGraph::new("narrow_float");
        let entry = g.startblock;
        g.push_op_var(entry, OpKind::input("x", ValueType::SingleFloat), true);
        assert!(contains_unsupported_variable_type(&g, true, true, false));
        assert!(!contains_unsupported_variable_type(&g, true, true, true));
    }

    /// The `f32` literal is the carrier with no `ValueType` field
    /// anywhere on its path — it declares none, and nothing else in a
    /// literal-only graph declares one either. `policy.py:96-98` reaches
    /// upstream's `Constant(value, SingleFloat)` through `op.args`, and
    /// this is how the walk reaches its op form.
    #[test]
    fn a_singlefloat_constant_is_unsupported() {
        let mut g = FunctionGraph::new("narrow_float_const");
        let entry = g.startblock;
        g.push_op_var(entry, OpKind::ConstSingleFloat(1.0f32.to_bits()), true);
        assert!(contains_unsupported_variable_type(&g, true, true, false));
    }

    /// Word-sized values keep their kinds. `Float` needs `supports_floats`.
    #[test]
    fn ordinary_value_types_are_supported() {
        let mut g = FunctionGraph::new("narrow");
        let entry = g.startblock;
        for ty in [
            ValueType::Int,
            ValueType::Unsigned,
            ValueType::Bool,
            ValueType::Float,
            ValueType::Void,
            ValueType::Ref(None),
        ] {
            g.push_op_var(entry, OpKind::input("x", ty), true);
        }
        assert!(!contains_unsupported_variable_type(&g, true, true, true));
        assert!(contains_unsupported_variable_type(&g, false, false, false));

        let mut ints = FunctionGraph::new("ints");
        ints.push_op_var(ints.startblock, OpKind::input("x", ValueType::Int), true);
        assert!(!contains_unsupported_variable_type(
            &ints, false, false, false
        ));
    }

    /// One indirect call through a pointer of this `FUNC` with `arity`
    /// operands.
    fn indirect_call_graph(
        signature: Option<crate::pipeline::FnPtrSignature>,
        arity: usize,
    ) -> FunctionGraph {
        let mut g = FunctionGraph::new("indirect");
        let entry = g.startblock;
        let mut input = |name: &str, ty| {
            g.push_op_var(
                entry,
                OpKind::Input {
                    name: name.into(),
                    ty,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .expect("an input has a result")
        };
        let funcptr = input("f", ValueType::Int);
        let args = (0..arity)
            .map(|index| input(&format!("a{index}"), ValueType::Ref(None)))
            .collect();
        g.push_op_var(
            entry,
            OpKind::IndirectCall {
                funcptr,
                args,
                graphs: None,
                family_key: None,
                signature: signature.map(Box::new),
                result_ty: ValueType::Ref(None),
            },
            true,
        );
        g
    }

    fn object_ptr() -> crate::pipeline::TyShape {
        crate::pipeline::TyShape::RawPtr {
            mutable: true,
            sized: true,
            pointee: Box::new(crate::pipeline::TyShape::adt(
                "pyre_object::pyobject::PyObject",
                Vec::new(),
            )),
        }
    }

    fn rust_fn(
        inputs: Vec<crate::pipeline::TyShape>,
        output: crate::pipeline::TyShape,
    ) -> Option<crate::pipeline::FnPtrSignature> {
        Some(crate::pipeline::FnPtrSignature {
            abi: "Rust".into(),
            is_unsafe: false,
            inputs,
            exception_transformed: matches!(
                &output,
                crate::pipeline::TyShape::Adt { path, .. } if path == "core::result::Result"
            ),
            output,
        })
    }

    fn result_ty(err: &str) -> crate::pipeline::TyShape {
        crate::pipeline::TyShape::adt(
            "core::result::Result",
            vec![object_ptr(), crate::pipeline::TyShape::adt(err, Vec::new())],
        )
    }

    /// `fn(Ref) -> Result<Ref, PyError>` returns the tag first. The call stub
    /// of its type returns the peeled `Ref`.
    #[test]
    fn an_indirect_call_returning_a_pyerror_result_is_supported_through_a_stub() {
        use crate::fnaddr_publication::{FnPtrResidual, fn_ptr_residual};

        let signature = rust_fn(
            vec![object_ptr()],
            result_ty("pyre_interpreter::error::PyError"),
        );
        assert_eq!(
            fn_ptr_residual(signature.as_ref(), 1),
            Ok(FnPtrResidual::Stub)
        );
        let g = indirect_call_graph(signature, 1);
        assert!(!contains_unsupported_variable_type(&g, true, true, true));
    }

    /// The stub passes the funcptr word before the operands. A signature the
    /// residual-call table cannot place with that word has no stub.
    #[test]
    fn a_stub_signature_counts_the_funcptr_word() {
        use crate::fnaddr_publication::{FnPtrResidual, fn_ptr_residual};
        use crate::pipeline::TyShape;

        let residual = |inputs: Vec<TyShape>| {
            let arity = inputs.len();
            let signature = rust_fn(inputs, result_ty("pyre_interpreter::error::PyError"));
            fn_ptr_residual(signature.as_ref(), arity)
        };
        let floats = |n| vec![TyShape::Float { bits: 64 }; n];
        assert_eq!(residual(floats(5)), Ok(FnPtrResidual::Stub));
        assert_eq!(residual(floats(6)), Err("stub-width"));
        assert_eq!(residual(vec![object_ptr(); 15]), Ok(FnPtrResidual::Stub));
        assert_eq!(residual(vec![object_ptr(); 16]), Err("stub-width"));
    }

    /// `f64` operands and results pass in the float bank natively as well.
    #[test]
    fn an_indirect_call_of_a_float_function_is_a_word_call() {
        use crate::fnaddr_publication::{FnPtrResidual, fn_ptr_residual};
        use crate::pipeline::TyShape;

        let float = || TyShape::Float { bits: 64 };
        let signature = rust_fn(vec![float(), float()], float());
        assert_eq!(
            fn_ptr_residual(signature.as_ref(), 2),
            Ok(FnPtrResidual::WordAbi)
        );
    }

    /// A pointer with a calling convention other than the default is no word
    /// call, whatever its types are.
    #[test]
    fn an_indirect_call_of_another_calling_convention_is_unsupported() {
        use crate::fnaddr_publication::{FnPtrResidual, fn_ptr_residual};
        use crate::pipeline::TyShape;

        for (abi, residual) in [
            ("C", Ok(FnPtrResidual::WordAbi)),
            ("Vectorcall", Err("call-conv")),
        ] {
            let mut signature = rust_fn(vec![object_ptr()], TyShape::Unit);
            signature.as_mut().unwrap().abi = abi.to_string();
            assert_eq!(fn_ptr_residual(signature.as_ref(), 1), residual, "{abi}");
            let g = indirect_call_graph(signature, 1);
            assert_eq!(
                contains_unsupported_variable_type(&g, true, true, true),
                residual.is_err(),
                "{abi}"
            );
        }
    }

    /// A program without an error carrier keeps the `Result` whole. No stub
    /// returns its tagged native form in a register.
    #[test]
    fn an_indirect_call_returning_an_untransformed_result_is_unsupported() {
        let mut signature = rust_fn(
            vec![object_ptr()],
            result_ty("pyre_interpreter::error::PyError"),
        );
        signature.as_mut().unwrap().exception_transformed = false;
        assert!(!crate::fnaddr_publication::fn_ptr_result_is_transformed(
            signature.as_ref().unwrap()
        ));
        let g = indirect_call_graph(signature, 1);
        assert!(contains_unsupported_variable_type(&g, true, true, true));
    }

    /// `exceptiontransform.py` peels no other `Result`: its tagged native
    /// form has no stub.
    #[test]
    fn an_indirect_call_returning_another_result_is_unsupported() {
        let g = indirect_call_graph(
            rust_fn(vec![object_ptr()], result_ty("alloc::string::String")),
            1,
        );
        assert!(contains_unsupported_variable_type(&g, true, true, true));
    }

    /// `Option` of a wide tuple is returned through a hidden pointer.
    #[test]
    fn an_indirect_call_returning_a_wide_option_is_unsupported() {
        use crate::pipeline::TyShape;
        let usize_ty = TyShape::Int {
            signed: false,
            bits: 64,
            pointer_sized: true,
        };
        let view = TyShape::adt(
            "core::option::Option",
            vec![TyShape::Tuple {
                elems: vec![
                    object_ptr(),
                    usize_ty.clone(),
                    usize_ty.clone(),
                    TyShape::adt("alloc::string::String", Vec::new()),
                    usize_ty.clone(),
                    TyShape::adt("alloc::vec::Vec", vec![usize_ty]),
                ],
            }],
        );
        let g = indirect_call_graph(rust_fn(vec![object_ptr()], view), 1);
        assert!(contains_unsupported_variable_type(&g, true, true, true));
    }

    #[test]
    fn an_indirect_call_through_a_word_pointer_is_supported() {
        let word = crate::pipeline::TyShape::Int {
            signed: true,
            bits: 64,
            pointer_sized: false,
        };
        let c_words = crate::pipeline::FnPtrSignature {
            abi: "C".into(),
            is_unsafe: false,
            inputs: vec![word.clone()],
            output: word,
            exception_transformed: false,
        };
        let g = indirect_call_graph(Some(c_words), 1);
        assert!(!contains_unsupported_variable_type(&g, true, true, true));
        let g = indirect_call_graph(rust_fn(vec![object_ptr()], object_ptr()), 1);
        assert!(!contains_unsupported_variable_type(&g, true, true, true));
    }

    /// The declared parameters must be the operands the calldescr passes.
    #[test]
    fn an_indirect_call_with_another_operand_count_is_unsupported() {
        let g = indirect_call_graph(rust_fn(vec![object_ptr()], object_ptr()), 2);
        assert!(contains_unsupported_variable_type(&g, true, true, true));
    }

    #[test]
    fn an_indirect_call_without_a_signature_is_unsupported() {
        let g = indirect_call_graph(None, 1);
        assert!(contains_unsupported_variable_type(&g, true, true, true));
    }

    /// The gate that consumes it: a graph the codewriter cannot give a
    /// register kind is declined rather than reaching
    /// `value_type_to_kind`.
    #[test]
    fn look_inside_graph_declines_a_128_bit_graph() {
        let mut policy = DefaultJitPolicy::new();
        let mut g = FunctionGraph::new("wide");
        let entry = g.startblock;
        g.push_op_var(entry, OpKind::input("x", ValueType::UInt128), true);
        assert!(!policy.look_inside_graph(&g));
    }

    /// `&mut entries[i].value` is the `{ptr, index}` pair of
    /// `InteriorPtrRepr.lowleveltype`. A store through it names the field in
    /// `setinteriorfield`; a callee that receives the pair cannot name it, so
    /// the graph is refused. The address is followed through `same_as` and a
    /// link argument. The refusal is part of `res`, so an `access_directly`
    /// graph aborts on it.
    #[test]
    fn look_inside_graph_declines_a_field_address_passed_to_a_call() {
        use crate::flowspace::model::Variable;
        use crate::model::{ArrayGcKind, CallTarget, FieldDescriptor};

        let store_value = |use_address: &dyn Fn(Variable, Variable) -> OpKind| {
            let mut g = FunctionGraph::new("store_value");
            let entry = g.startblock;
            let input = |g: &mut FunctionGraph, name: &str, ty: ValueType| {
                g.push_op_var(entry, OpKind::input(name, ty), true).unwrap()
            };
            let entries = input(&mut g, "entries", ValueType::Ref(None));
            let index = input(&mut g, "i", ValueType::Int);
            let value = input(&mut g, "v", ValueType::Ref(None));
            let element = g
                .push_op_var(
                    entry,
                    OpKind::ArrayRead {
                        base: entries,
                        index,
                        item_ty: ValueType::Ref(None),
                        array_type_id: None,
                        array: None,
                        nolength: false,
                        gckind: ArrayGcKind::Gc,
                        pure: false,
                        taken_by_address: false,
                    },
                    true,
                )
                .unwrap();
            let address = g
                .push_op_var(
                    entry,
                    OpKind::InteriorPtrExpose {
                        base: element,
                        field: FieldDescriptor::new("value", Some("Entry".into())),
                        ty: ValueType::Ref(None),
                    },
                    true,
                )
                .unwrap();
            let renamed = g
                .push_op_var(
                    entry,
                    OpKind::UnaryOp {
                        op: "same_as".into(),
                        operand: address,
                        result_ty: ValueType::Ref(None),
                    },
                    true,
                )
                .unwrap();
            let (next, args) = g.create_block_with_arg_vars(2);
            g.set_goto(entry, next, vec![renamed, value]);
            g.push_op_var(next, use_address(args[0].clone(), args[1].clone()), false);
            g.set_return(next, None);
            g
        };
        let stored = store_value(&|ptr, value| OpKind::StoreThroughPtr {
            ptr,
            value,
            raw: None,
        });
        let mut passed = store_value(&|ptr, value| OpKind::Call {
            target: CallTarget::function_path(["replace"]),
            args: vec![ptr.into(), value.into()],
            result_ty: ValueType::Void,
        });
        let mut policy = DefaultJitPolicy::new();
        assert!(policy.look_inside_graph(&stored));
        assert!(!policy.look_inside_graph(&passed));

        passed.access_directly = true;
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            policy.look_inside_graph(&passed)
        }));
        assert!(
            panicked.is_err(),
            "an access_directly graph must not turn residual"
        );
    }

    #[test]
    fn unroll_safe_disables_loop_rejection() {
        let mut policy = DefaultJitPolicy::new();
        // Build a graph with a self-loop on block 0.
        let mut g = FunctionGraph::new("loopy");
        let entry = g.startblock;
        g.set_goto(entry, entry, Vec::new());
        // Without `unroll_safe`, the loop disqualifies the graph.
        assert!(!policy.look_inside_graph(&g));
        assert!(policy.state().unsafe_loopy_graphs.contains("loopy"));

        // With `unroll_safe`, the loop is ignored.
        let mut unroll_safe = g;
        unroll_safe.push_hint("unroll_safe");
        assert!(policy.look_inside_graph(&unroll_safe));
    }

    #[test]
    fn specialize_memo_is_not_a_jit_graph() {
        // `MemoDesc.pycall` does not recursivecall the original body
        // (`specialize.py memo`); `find_all_graphs` must not enter it.
        let mut policy = DefaultJitPolicy::new();
        let f = make_func("getorbuild", vec!["specialize:memo"]);
        assert!(!policy.look_inside_graph(&f));
        let mut forced = make_func("getorbuild", vec!["specialize:memo"]);
        forced.func.jit_look_inside = Some(true);
        assert!(!policy.look_inside_graph(&forced));
    }

    #[test]
    fn user_drop_method_follows_ordinary_look_inside_graph() {
        // `policy.py` `JitPolicy.look_inside_graph`: a Drop body with no
        // loop is looked inside; `_jit_look_inside_` is the only override.
        let mut policy = DefaultJitPolicy::new();
        let mut f = make_func("drop", vec![]);
        assert!(policy.look_inside_graph(&f));
        f.func.jit_look_inside = Some(false);
        assert!(!policy.look_inside_graph(&f));
        f.func.jit_look_inside = Some(true);
        assert!(policy.look_inside_graph(&f));
    }

    #[test]
    fn jit_look_inside_hint_overrides_subclass_to_true() {
        // test_policy.py `test_look_inside`.
        struct NoPolicy(JitPolicyState);
        impl JitPolicy for NoPolicy {
            fn state(&self) -> &JitPolicyState {
                &self.0
            }
            fn state_mut(&mut self) -> &mut JitPolicyState {
                &mut self.0
            }
            fn look_inside_function(&self, _: &FunctionGraph) -> bool {
                false
            }
        }
        let mut policy = NoPolicy(JitPolicyState::new());
        let h1 = make_func("h1", vec![]);
        let h2 = make_func("h2", vec!["jit_look_inside"]);
        assert!(!policy.look_inside_graph(&h1));
        assert!(policy.look_inside_graph(&h2));
    }

    #[test]
    fn dump_unsafe_loops_writes_sorted_names() {
        let mut state = JitPolicyState::new();
        state.unsafe_loopy_graphs.insert("zeta".into());
        state.unsafe_loopy_graphs.insert("alpha".into());
        state.unsafe_loopy_graphs.insert("mu".into());
        let tmp = tempfile::NamedTempFile::new().expect("tmpfile");
        let path = tmp.path();
        state.dump_unsafe_loops(path).expect("write");
        let body = std::fs::read_to_string(path).expect("read");
        assert_eq!(body, "alpha\nmu\nzeta\n");
    }

    #[test]
    fn find_backedges_detects_self_loop() {
        let mut g = FunctionGraph::new("loop");
        let entry = g.startblock;
        g.set_goto(entry, entry, Vec::new());
        let edges = find_backedges(&g);
        assert_eq!(edges, vec![(entry.0, entry.0)]);
    }

    /// Harvested `unroll_safe` lands on `FunctionGraph.hints`.
    #[test]
    fn unroll_safe_on_graph_hints_opts_in_a_loop() {
        let mut policy = DefaultJitPolicy::new();
        let mut g = FunctionGraph::new("loopy");
        let entry = g.startblock;
        g.set_goto(entry, entry, Vec::new());
        g.push_hint("unroll_safe");
        assert!(policy.look_inside_graph(&g));
    }

    /// `iterblocks()` never yields a block the startblock cannot reach.
    /// A self-loop on an orphan Charon BB is not a source-level loop.
    #[test]
    fn find_backedges_ignores_unreachable_self_loop() {
        let mut g = FunctionGraph::new("linear");
        let entry = g.startblock;
        let sink = g.create_block();
        g.set_goto(entry, sink, Vec::new());
        let orphan = g.create_block();
        g.set_goto(orphan, orphan, Vec::new());
        assert!(find_backedges(&g).is_empty());
        let mut policy = DefaultJitPolicy::new();
        assert!(policy.look_inside_graph(&g));
    }

    /// A `dead` stub (orphan `on_unwind` cleanup) may still have a
    /// residual self-edge. `iterblocks` never sees it.
    #[test]
    fn find_backedges_ignores_dead_block_self_loop() {
        let mut g = FunctionGraph::new("dead_loop");
        let entry = g.startblock;
        let dead = g.create_block();
        g.set_goto(entry, dead, Vec::new());
        g.set_goto(dead, dead, Vec::new());
        g.block_mut(dead).dead = true;
        assert!(find_backedges(&g).is_empty());
        let mut policy = DefaultJitPolicy::new();
        assert!(policy.look_inside_graph(&g));
    }

    /// `rpython.rtyper.module.` is
    /// `majit_translate::translator::rtyper::module::`. `ll_math` is under
    /// `lltypesystem.module` and stays visible. An empty module is `'?'`.
    #[test]
    fn rtyper_module_prefix_rejects_and_ll_math_does_not() {
        let policy = DefaultJitPolicy::new();
        let mut helper = FunctionGraph::new("ll_os");
        helper.func.module = Some("majit_translate::translator::rtyper::module::ll_os".to_string());
        assert!(policy._reject_function(&helper));

        let mut ll_math = FunctionGraph::new("ll_math_sqrt");
        ll_math.func.module =
            Some("majit_translate::translator::rtyper::lltypesystem::module::ll_math".to_string());
        assert!(!policy._reject_function(&ll_math));

        let mut empty = FunctionGraph::new("no_mod");
        empty.func.module = Some(String::new());
        assert!(!policy._reject_function(&empty));
        assert!(!policy._reject_function(&FunctionGraph::new("absent")));
    }

    /// The first `_jit_look_inside_` token wins, matching the old scan.
    #[test]
    fn the_first_look_inside_hint_wins() {
        let mut policy = DefaultJitPolicy::new();
        let mut g = FunctionGraph::new("h");
        g.push_hint("jit_look_inside");
        g.push_hint("dont_look_inside");
        assert_eq!(g.func.jit_look_inside, Some(true));
        assert!(policy.look_inside_graph(&g));
    }

    #[test]
    fn a_float_constant_needs_supports_floats() {
        let mut g = FunctionGraph::new("float_const");
        g.push_op_var(g.startblock, OpKind::ConstFloat(1.0f64.to_bits()), true);
        assert!(contains_unsupported_variable_type(&g, false, true, true));
        assert!(!contains_unsupported_variable_type(&g, true, true, true));
    }

    #[test]
    fn a_float_link_constant_needs_supports_floats() {
        let mut g = FunctionGraph::new("float_link");
        let entry = g.startblock;
        let (target, _) = g.create_block_with_arg_vars(1);
        g.block_mut(entry).exits = vec![
            crate::model::Link::new_mixed(
                vec![LinkArg::Const(crate::flowspace::model::Constant::new(
                    ConstValue::float(1.0),
                ))],
                target,
                None,
            )
            .with_prevblock(entry),
        ];
        assert!(contains_unsupported_variable_type(&g, false, true, true));
        assert!(!contains_unsupported_variable_type(&g, true, true, true));
    }

    /// `getkind` on a 128-bit concretetype raises. The policy residualizes
    /// the graph instead of panicking.
    #[test]
    fn a_128_bit_concretetype_is_unsupported() {
        use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
        let mut g = FunctionGraph::new("wide_ct");
        let var = crate::flowspace::model::Variable::named("v");
        var.set_concretetype(Some(LowLevelType::SignedLongLongLong));
        g.block_mut(g.startblock).inputargs.push(var);
        assert!(contains_unsupported_variable_type(&g, true, true, true));
        let mut policy = DefaultJitPolicy::new();
        assert!(!policy.look_inside_graph(&g));
    }

    /// On 64-bit, `sizeof(SignedLongLong) == sizeof(Signed)`, so
    /// `supports_longlong == false` does not refuse it.
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn signed_long_long_concretetype_is_signed_on_64_bit() {
        let mut g = FunctionGraph::new("ll");
        let var = crate::flowspace::model::Variable::named("v");
        var.set_concretetype(Some(
            crate::translator::rtyper::lltypesystem::lltype::signed_long_long(),
        ));
        g.block_mut(g.startblock).inputargs.push(var);
        assert!(!contains_unsupported_variable_type(&g, true, false, true));
    }

    #[test]
    fn look_inside_header_rejects_header_hints_and_keeps_loops() {
        let mut policy = DefaultJitPolicy::new();

        let dont = make_func("dont", vec!["dont_look_inside"]);
        assert!(!policy.look_inside_header(&dont));

        let elid = make_func("elid", vec!["elidable"]);
        assert!(!policy.look_inside_header(&elid));

        let memo = make_func("memo", vec!["specialize:memo"]);
        assert!(!policy.look_inside_header(&memo));

        let mut rtyper = make_func("rtyper_helper", vec![]);
        rtyper.func.module = Some("majit_translate::translator::rtyper::module::foo".into());
        assert!(!policy.look_inside_header(&rtyper));

        let mut loopy = make_func("loopy", vec![]);
        let entry = loopy.startblock;
        loopy.set_goto(entry, entry, Vec::new());
        assert!(policy.look_inside_header(&loopy));
        assert!(!policy.look_inside_graph(&loopy));
    }
}
