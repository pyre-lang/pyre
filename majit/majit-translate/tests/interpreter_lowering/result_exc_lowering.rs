//! Result-of-PyError → exception-link lowering: production-LLBC
//! regression tests for `front::result_exc`.

use crate::common;

use common::{
    INTERPRETER_LLBC, MODULE_LLBC, OBJECT_LLBC, RLIB_LLBC, load_llbc,
    lower_named_with_static_addrs, own_context, with_llbc_link_state, with_shared_lowering,
};
use majit_charon_reader::Llbc;
use majit_charon_reader::ullbc::FunDecl;
use majit_ir::descr::{ExtraEffect, OopSpecIndex};
use majit_ir::value::Type;
use majit_translate::annotator::bookkeeper::Bookkeeper;
use majit_translate::codewriter::call::{AnalysisCache, CallControl};
use majit_translate::codewriter::codewriter::CodeWriter;
use majit_translate::codewriter::jitcode::JitCode;
use majit_translate::codewriter::jtransform::{Transformer, transform_graph};
use majit_translate::front::llbc_hints::fun_decl_for_name;
use majit_translate::front::mir::{
    LowerContext, RootStackState, erased_root_bracket_guards, lower_fun_decl_with_static_addrs,
};
use majit_translate::model::{
    CallTarget, ConcreteType, ExitCase, ExitSwitch, FunctionGraph, LinkArg, OpKind, SpaceOperation,
    ValueType, cast_instance_root, is_core_ptr_null_call,
};
use majit_translate::{CallPath, ErrorCarrierSpec, GraphTransformConfig, HostStaticAddrs};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

/// Load `pyre-interpreter.ullbc` once and share it across every test.
///
/// The corpus is ~224MB on disk and its parsed `serde_json` form is
/// several GB resident.  Loading it per test means the four tests here
/// — run concurrently by the default test harness — each hold a full
/// parse resident at the same time, several times the runner's RAM on
/// the 16GB CI hosts; the resulting OOM/swap-thrash gets the job killed
/// (Linux), where a developer machine with more headroom only runs
/// slowly.  `Llbc` is read-only after `load`, so a single shared parse
/// behind `common::load_llbc` is sufficient, and `lower_function` only
/// borrows it.
/// The carrier the pass under test lowers, spelled the way the production
/// driver spells it (`pyre-jit-trace/build/prepass.rs`).  `majit-translate`
/// names no carrier of its own, so a test that expects `Result<T, PyError>`
/// to become exception links has to declare it.
const ERROR_CARRIER: ErrorCarrierSpec<'static> = ErrorCarrierSpec {
    carrier_path: "pyre_interpreter::error::PyError",
    carrier_class: "",
    carrier_wrappers: &[],
    to_exc_object: Some(&["pyre_interpreter", "error", "pyerror_to_exc_object"]),
    from_exc_object: Some(("PyError", "from_exc_object")),
};

fn carrier_addrs() -> HostStaticAddrs<'static> {
    HostStaticAddrs {
        error_carrier: ERROR_CARRIER,
        ..Default::default()
    }
}

fn lower_function(
    llbc: &'static Llbc,
    function_name: &str,
) -> Result<majit_translate::model::FunctionGraph, majit_translate::front::mir::LowerError> {
    lower_named_with_static_addrs(llbc, function_name, carrier_addrs())
}

fn lower_decl(
    llbc: &'static Llbc,
    fd: &FunDecl,
) -> Result<majit_translate::model::FunctionGraph, majit_translate::front::mir::LowerError> {
    with_shared_lowering(llbc, |context| {
        lower_fun_decl_with_static_addrs(context, fd, carrier_addrs())
    })
}

/// [`lower_function`], then the codewriter's conversion of the carrier's
/// exception edges into the runtime exception value
/// (`codewriter::error_carrier_edges`): the raise paths the JitCode holds.
fn lower_function_to_runtime_edges(
    llbc: &'static Llbc,
    function_name: &str,
) -> Result<majit_translate::model::FunctionGraph, majit_translate::front::mir::LowerError> {
    let mut graph = lower_function(llbc, function_name)?;
    majit_translate::codewriter::error_carrier_edges::lower_error_carrier_edges(
        &mut graph,
        &majit_translate::OwnedErrorCarrierSpec::own(ERROR_CARRIER),
    );
    Ok(graph)
}

fn interp() -> &'static Llbc {
    load_llbc(INTERPRETER_LLBC)
}

/// Run `f` with the crates the product driver translates before the interpreter
/// published as dependencies that leave the root stack alone
/// (`set_root_stack_effects`). Lowering one artefact links none of them, so
/// every foreign opaque callee would be charged otherwise.
fn with_quiet_dependencies<R>(
    llbc: &'static Llbc,
    f: impl FnOnce(&LowerContext<'static>) -> R,
) -> R {
    with_llbc_link_state(llbc, || {
        llbc.set_root_stack_effects(
            vec![
                "pyre_object".into(),
                "core".into(),
                "alloc".into(),
                "std".into(),
                "majit_rlib".into(),
            ],
            Vec::new(),
        );
        f(&own_context(llbc))
    })
}

fn optional_module() -> &'static Llbc {
    load_llbc(MODULE_LLBC)
}

/// The error type is `MarshalError`: a `Result<_, PyError>` is the error
/// carrier, and the front end removes its `Ok` payload write.
#[test]
fn vec_ok_payload_field_is_int() {
    let g = lower_function(
        interp(),
        "pyre_interpreter::module::marshal::<Impl>::placeholder_elements",
    )
    .expect("lower placeholder_elements");
    let writes: Vec<(String, String, String)> = g
        .blocks
        .iter()
        .flat_map(|b| b.operations.iter())
        .filter_map(|op| match &op.kind {
            OpKind::FieldWrite {
                field, ty, value, ..
            } if field.name == "__pos_0"
                && field
                    .owner_root
                    .as_deref()
                    .is_some_and(|o| o.contains("Result") && o.contains("Ok")) =>
            {
                Some((
                    field.owner_root.clone().unwrap_or_default(),
                    format!("{ty:?}"),
                    format!("{value:?}"),
                ))
            }
            _ => None,
        })
        .collect();
    assert!(!writes.is_empty(), "no Ok payload write in the graph");
    for (owner, ty, value) in &writes {
        assert!(
            ty == "Int" || ty == "Unsigned",
            "placeholder_elements {owner}.__pos_0 ty={ty} value={value}; \
             RustVecRepr.lowleveltype is raw Ptr, getkind int"
        );
    }
}

/// True for either residual that rewinds a root bracket: the reference
/// close, and the word-ABI bridge whose argument is the guard's save_point
/// word.
fn is_close_leaf(s: &str) -> bool {
    s == "root_scope_close_word" || s == "root_scope_close"
}

/// A lowered `RootScope` drop closes the scope by value
/// (`root_scope_close_word`, `shadowstack.py` `pop_roots`).
fn is_root_scope_close(op: &OpKind) -> bool {
    matches!(op,
        OpKind::Call { target: CallTarget::FunctionPath { segments, .. }, .. }
            if segments.last().map(String::as_str).is_some_and(is_close_leaf)
                || (segments.last().map(String::as_str) == Some("drop_in_place")
                    && segments.iter().any(|s| s == "RootScope")))
}

fn leftover_root_ops(graph: &FunctionGraph) -> Vec<&str> {
    graph
        .blocks
        .iter()
        .flat_map(|b| b.operations.iter())
        .filter_map(|op| {
            let OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } = &op.kind
            else {
                return None;
            };
            let leaf = segments.last()?.as_str();
            if is_root_scope_close(&op.kind)
                || matches!(
                    leaf,
                    "push_roots"
                        | "pin_roots"
                        | "pin_root"
                        | "shadow_stack_get"
                        | "shadow_stack_set"
                        | "shadow_stack_len"
                )
            {
                Some(leaf)
            } else {
                None
            }
        })
        .collect()
}

/// `PinnedResult::reload` reads `roots` / `base` off a raw stack struct and
/// matches `&mut PyResult`. `fielddescrof` now panics on a fabricated slot
/// (`descr.py get_field_descr`), so this graph must assemble with real
/// layout rows rather than `getfield_raw_r`.
#[test]
fn pinned_result_reload_assembles() {
    let name = "pyre_interpreter::executioncontext::<Impl>::reload";
    let graph = lower_function(interp(), name).expect("lower reload");
    let path = CallPath::from_segments(["pyre_interpreter", "executioncontext", "reload"]);
    let mut callcontrol = CallControl::new();
    callcontrol.set_struct_fields(with_shared_lowering(interp(), |ctx| {
        ctx.struct_field_registry()
    }));
    callcontrol.register_function_graph(path.clone(), graph.clone());
    let mut codewriter = CodeWriter::new();
    let jitcode = std::sync::Arc::new(JitCode::new("reload"));
    codewriter.transform_graph_to_jitcode(
        &graph,
        &path,
        &mut callcontrol,
        &GraphTransformConfig::default(),
        &jitcode,
        false,
        0,
    );
}

#[test]
fn trace_unit_result_declares_void_return() {
    // `call_result.is_err()` keeps a Result<(),PyError> disc-prep hop
    // (collapse of that is_err switch would drop the later `?`).
    // The callee rule still stamps FUNC.RESULT = void.
    let graph = lower_function(
        interp(),
        "pyre_interpreter::executioncontext::<Impl>::_trace",
    )
    .expect("lower _trace");
    {
        eprintln!("TRACE nblocks={}", graph.blocks.len());
        let mut dests: HashMap<majit_translate::flowspace::model::Variable, Vec<String>> =
            HashMap::new();
        let mut recast_roots: HashSet<String> = HashSet::new();
        let mut field_owners: HashSet<String> = HashSet::new();
        for (bi, block) in graph.blocks.iter().enumerate() {
            if let Some(op) = block.operations.get(1) {
                let dest = op
                    .result
                    .as_ref()
                    .map(|v| v.name())
                    .unwrap_or_else(|| "-".into());
                let kind = match &op.kind {
                    OpKind::FieldRead { field, .. } => {
                        format!(
                            "FieldRead {}::{}",
                            field.owner_root.as_deref().unwrap_or("?"),
                            field.name
                        )
                    }
                    OpKind::Call { target, .. } => format!("Call {target}"),
                    OpKind::Input {
                        name,
                        ty,
                        class_root,
                        ..
                    } => {
                        format!("Input {name} ty={ty:?} class={class_root:?}")
                    }
                    other => format!("{other:?}"),
                };
                let kind = if kind.len() > 180 {
                    format!("{}…", &kind[..180])
                } else {
                    kind
                };
                eprintln!("TRACE bb{bi} op1 dest={dest} {kind}");
            }
            for (oi, op) in block.operations.iter().enumerate() {
                if let Some(dest) = &op.result {
                    dests
                        .entry(dest.clone())
                        .or_default()
                        .push(format!("bb{bi} op{oi}"));
                }
                if let OpKind::FieldRead { field, .. } = &op.kind {
                    if let Some(owner) = field.owner_root.as_deref() {
                        field_owners.insert(owner.to_string());
                    }
                    if field.name == "__discriminant" {
                        eprintln!(
                            "TRACE disc bb{bi} op{oi} dest={} owner={}",
                            op.result
                                .as_ref()
                                .map(|v| v.name())
                                .unwrap_or_else(|| "-".into()),
                            field.owner_root.as_deref().unwrap_or("?")
                        );
                        if oi > 0 {
                            let prev = &block.operations[oi - 1];
                            eprintln!(
                                "TRACE disc-prev bb{bi} op{} dest={} {prev:?}",
                                oi - 1,
                                prev.result
                                    .as_ref()
                                    .map(|v| v.name())
                                    .unwrap_or_else(|| "-".into())
                            );
                        }
                    }
                }
                if let OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    args,
                    ..
                } = &op.kind
                    && segments.last().map(String::as_str) == Some("__cast_instance_intrinsic")
                {
                    for arg in args {
                        if let LinkArg::Const(c) = arg
                            && let Some(s) = c.value.as_pystr()
                        {
                            recast_roots.insert(s.to_string());
                        }
                    }
                    eprintln!(
                        "TRACE cast bb{bi} op{oi} dest={} args={args:?}",
                        op.result
                            .as_ref()
                            .map(|v| v.name())
                            .unwrap_or_else(|| "-".into())
                    );
                }
            }
        }
        for (dest, sites) in &dests {
            if sites.len() > 1 {
                eprintln!("TRACE dest-reuse {} {sites:?}", dest.name());
            }
        }
        let fields = with_shared_lowering(interp(), |ctx| ctx.struct_field_registry());
        let bk = Rc::new(Bookkeeper::new());
        bk.set_struct_fields(Rc::new(fields));
        bk.set_exception_carrier("error::PyErrorObject");
        bk.alias_exception_carrier_handle("pyre_interpreter::error::PyError");
        let mut roots: Vec<String> = recast_roots.into_iter().chain(field_owners).collect();
        roots.sort();
        roots.dedup();
        for root in &roots {
            let host = bk.intern_class_by_qualname(root);
            let projected = bk.project_struct_field_type(root);
            let transparent = bk.transparent_scalar_annotation(root);
            let classdef = bk
                .getuniqueclassdef_for_struct_root(root)
                .ok()
                .map(|cd| cd.borrow().name.clone());
            let proj = format!("{projected:?}");
            let proj = if proj.len() > 120 {
                format!("{}…", &proj[..120])
            } else {
                proj
            };
            eprintln!(
                "TRACE intern {root:?} host={} classdef={classdef:?} transparent={} proj={proj}",
                host.qualname(),
                transparent
                    .as_ref()
                    .map(|s| format!("{s:?}"))
                    .unwrap_or_else(|| "-".into())
            );
        }
    }
    assert_eq!(
        graph.return_type.as_deref(),
        Some("()"),
        "_trace: Result<(), PyError> callee must declare FUNC.RESULT = void"
    );
    let n_except = graph
        .blocks
        .iter()
        .flat_map(|b| &b.exits)
        .filter(|l| l.target == graph.exceptblock)
        .count();
    assert!(n_except > 0, "_trace must raise through exceptblock");
    for pred in graph.predecessors(graph.exceptblock) {
        for link in &graph.blocks[pred.0].exits {
            if link.target != graph.exceptblock {
                continue;
            }
            let Some(LinkArg::Value(evalue)) = link.args.get(1) else {
                continue;
            };
            let kind = graph.blocks.iter().find_map(|block| {
                block
                    .operations
                    .iter()
                    .find_map(|op| (op.result.as_ref() == Some(evalue)).then_some(&op.kind))
            });
            match kind {
                Some(OpKind::FieldRead { field, .. }) => {
                    let owner = field.owner_root.as_deref().unwrap_or("");
                    assert!(
                        !owner.ends_with("::Break"),
                        "_trace exceptblock pred {} raises Break.__pos_0 ({owner})",
                        pred.0
                    );
                }
                Some(OpKind::Call {
                    target:
                        CallTarget::SyntheticTransparentCtor {
                            name, owner_path, ..
                        },
                    ..
                }) => {
                    let owner = owner_path.join("::");
                    assert!(
                        !(name == "Err" && owner.contains("Result")),
                        "_trace exceptblock pred {} raises Result ADT {owner}::{name}",
                        pred.0
                    );
                }
                _ => {}
            }
        }
    }
}

#[test]
fn unit_result_callee_declares_void_return() {
    // A `Result<(), PyError>` scoped callee returns void after the
    // exception-link lowering, so `front::mir` stamps `return_type =
    // "()"` (`FUNC.RESULT = void`); the codewriter then collapses the
    // returnblock to a genuine void return post-annotation.  Without the
    // stamp the call descriptor would read `r` for the `Ref`-typed unit
    // `()` shell.  Covered: the callee-rule `Ok(())` (`store_local_value`)
    // and the tail-forward `f(...)?` (`store_fast` / `store_fast_store_fast`).
    for name in [
        "pyre_interpreter::eval::<Impl>::store_local_value",
        "pyre_interpreter::eval::<Impl>::send_value",
        "pyre_interpreter::pyopcode::OpcodeStepExecutor::store_fast",
        "pyre_interpreter::pyopcode::OpcodeStepExecutor::store_fast_store_fast",
        "pyre_interpreter::executioncontext::<Impl>::_trace",
    ] {
        let g = lower_function(interp(), name).expect("lower");
        assert_eq!(
            g.return_type.as_deref(),
            Some("()"),
            "{name}: Result<(), PyError> callee must declare FUNC.RESULT = void"
        );
    }

    // A non-unit `Result<T, PyError>` callee is not void-widened:
    // `pop_value` returns `Result<PyObjectRef, PyError>`, so it carries
    // no void stamp and keeps its single ref return variable.
    let pv = lower_function(interp(), "pyre_interpreter::eval::<Impl>::pop_value")
        .expect("lower pop_value");
    assert_ne!(
        pv.return_type.as_deref(),
        Some("()"),
        "pop_value returns a value, not void"
    );
    assert_eq!(
        pv.block(pv.returnblock).inputargs.len(),
        1,
        "pop_value returns a value; its returnblock keeps the return var"
    );
}

/// A wrapper whose every return is `return f(...)` — no `Ok`/`Err` shell of
/// its own — must still retype those calls to the payload.
///
/// `is_true` is that shape: `if …  { return is_true_slot(obj); }
/// is_true_lookup(obj)`.  Both callees are scoped `Result<bool, PyError>`
/// graphs the exception-link lowering transforms into plain `bool` returns,
/// so the value each call hands back is the payload — but `front::mir` types
/// every aggregate `Ref`, and a tail forward has no `__pos_0` read for the
/// diamond arm's `collapse_pos0_read` to narrow through.  Left `Ref`, the
/// disagreement lands on both sides of this graph: the calls emit
/// `inline_call_r_r` against callees that `int_return`, and the returnblock
/// inherits the `Ref` so `graph_result_kind` reports `r` to every `?`-site
/// caller whose own diamond narrowed to `bool`.
///
/// Assert the call ops themselves, not the return kind: the returnblock's
/// `ConcreteType` is coloured later by the rtyper, so this pass's output is
/// the declared `result_ty` on the two `Call`s.
#[test]
fn a_tail_forwarding_wrapper_retypes_its_calls_to_the_payload() {
    let graph =
        lower_function(interp(), "pyre_interpreter::baseobjspace::is_true").expect("lower is_true");
    let mut forwarded = 0usize;
    for block in &graph.blocks {
        for op in &block.operations {
            let OpKind::Call {
                target, result_ty, ..
            } = &op.kind
            else {
                continue;
            };
            let CallTarget::FunctionPath { segments, .. } = target else {
                continue;
            };
            let Some(leaf) = segments.last() else {
                continue;
            };
            if leaf != "is_true_slot" && leaf != "is_true_lookup" {
                continue;
            }
            forwarded += 1;
            assert_eq!(
                *result_ty,
                majit_translate::model::ValueType::Bool,
                "{leaf}: a tail-forwarded scoped callee hands back its `bool` \
                 payload, so the call must declare it -- not the `Result` shell \
                 (`Ref`, which is what this reads before the retype)"
            );
        }
    }
    assert_eq!(
        forwarded, 2,
        "is_true tail-forwards both is_true_slot and is_true_lookup"
    );
}

/// `contains` returns `Result<bool, PyError>`. A literal `Err` that shares
/// the root-scope continue with tail-forwarded `contains_slot` / `is_true`
/// must raise; projecting `Err.__pos_0` into that phi made the CFG return
/// kind `r` against `FUNC.RESULT=i` (`call.py` `get_jitcode_calldescr`).
#[test]
fn contains_err_does_not_join_the_bool_return() {
    use majit_translate::model::{ConcreteType, FunctionGraph, LinkArg, ValueType};
    let graph = lower_function(interp(), "pyre_interpreter::baseobjspace::contains")
        .unwrap_or_else(|e| panic!("lower contains: {e}"));
    let mut bool_returns = 0usize;
    for block in &graph.blocks {
        for link in &block.exits {
            if link.target != graph.returnblock {
                continue;
            }
            assert_eq!(link.args.len(), 1, "bool return has one arg");
            let LinkArg::Value(var) = &link.args[0] else {
                panic!("return arg is a value");
            };
            assert_ne!(
                FunctionGraph::concretetype_of(var),
                ConcreteType::GcRef,
                "CFG return kind must be the bool payload (`i`), not a GC ref"
            );
            let producer = graph.blocks.iter().find_map(|src| {
                src.operations
                    .iter()
                    .find(|op| op.result.as_ref() == Some(var))
            });
            if let Some(OpKind::FieldRead { field, .. }) = producer.map(|op| &op.kind) {
                let owner = field.owner_root.as_deref().unwrap_or("");
                assert!(
                    !(field.name == "__pos_0" && owner.ends_with("::Err")),
                    "Err payload reaches returnblock via {owner}"
                );
            }
            if let Some(OpKind::Call { result_ty, .. }) = producer.map(|op| &op.kind) {
                assert_eq!(result_ty, &ValueType::Bool, "tail-forwarded call is bool");
                bool_returns += 1;
            }
        }
    }
    assert!(
        bool_returns >= 1,
        "contains must return the bool payload of a scoped callee"
    );
}

/// `getindex_w_index` is `try: int_w(...) except OperationError` spelled as a
/// `match` on `Result<i64, PyError>`. The returnblock inputarg and every link
/// into it are the unwrapped `i64` (`exceptiontransform.py`
/// `transform_completely`), never the shell's `Ref`.
#[test]
fn getindex_w_returnblock_is_the_unwrapped_int() {
    use majit_translate::model::{ConcreteType, FunctionGraph};
    for name in ["getindex_w_index", "getindex_w_written"] {
        let graph = lower_function(interp(), &format!("pyre_interpreter::baseobjspace::{name}"))
            .unwrap_or_else(|e| panic!("lower {name}: {e}"));
        let returned = &graph.block(graph.returnblock).inputargs[0];
        assert_eq!(
            FunctionGraph::concretetype_of(returned),
            ConcreteType::Signed,
            "{name}: returnblock inputarg"
        );
        let mut returns = 0usize;
        for link in graph.blocks.iter().flat_map(|block| &block.exits) {
            if link.target != graph.returnblock {
                continue;
            }
            let LinkArg::Value(var) = &link.args[0] else {
                panic!("{name}: return arg is a value");
            };
            assert_eq!(
                FunctionGraph::concretetype_of(var),
                ConcreteType::Signed,
                "{name}: returned value"
            );
            returns += 1;
        }
        assert!(returns >= 1, "{name} returns");
    }
}

/// `_check_len_result` returns `Result<i64, PyError>`: two `?` calls and a
/// literal `Err` inside a root bracket, then the tail call
/// `getindex_w_index(w_int)`. Every link into the returnblock carries that
/// call's `i64`, so the CFG return kind is `FUNC.RESULT=i`
/// (`call.py` `get_jitcode_calldescr`).
#[test]
fn check_len_result_returns_the_tail_call_payload() {
    use majit_translate::model::{ConcreteType, FunctionGraph, LinkArg, ValueType};
    let graph = lower_function(
        interp(),
        "pyre_interpreter::baseobjspace::_check_len_result",
    )
    .unwrap_or_else(|e| panic!("lower _check_len_result: {e}"));
    let mut returns = 0usize;
    for block in &graph.blocks {
        for link in &block.exits {
            if link.target != graph.returnblock {
                continue;
            }
            assert_eq!(link.args.len(), 1, "i64 return has one arg");
            let LinkArg::Value(var) = &link.args[0] else {
                panic!("return arg is a value");
            };
            assert_eq!(
                FunctionGraph::concretetype_of(var),
                ConcreteType::Signed,
                "CFG return kind must be the i64 payload"
            );
            match return_producer(&graph, var) {
                Some(OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    result_ty,
                    ..
                }) if segments.last().map(String::as_str) == Some("getindex_w_index") => {
                    assert_eq!(*result_ty, ValueType::Int, "tail call result type");
                }
                other => panic!("return {var:?} is not getindex_w_index's i64: {other:?}"),
            }
            returns += 1;
        }
    }
    assert!(returns >= 1, "_check_len_result returns");
}

/// `classmethod_def` returns `Result<*mut CPyMethodDef, PyError>`. A
/// `match is_null()` true arm is a literal `Err` via `PyError::new`; the
/// false arm is `Ok(raw ptr)`. Recasting that pointer onto the pointee
/// class painted GcRef on the CFG return against `FUNC.RESULT=i`
/// (`call.py` `get_jitcode_calldescr`). The Err arm must raise; the Ok
/// payload keeps the raw-pointer int kind.
///
/// `cpyext` is compiled on these two systems only.
#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
fn literal_err_arm_does_not_join_the_raw_pointer_return() {
    use majit_translate::model::{ConcreteType, FunctionGraph, LinkArg};
    let graph = lower_function(
        interp(),
        "pyre_interpreter::cpyext::typeobject::classmethod_def",
    )
    .unwrap_or_else(|e| panic!("lower classmethod_def: {e}"));
    let mut except_links = 0usize;
    let mut return_links = 0usize;
    for block in &graph.blocks {
        for op in &block.operations {
            if let Some(root) = cast_instance_root(&op.kind) {
                assert!(
                    !root.contains("CPyMethodDef"),
                    "raw *mut CPyMethodDef recast onto {root}"
                );
            }
        }
        for link in &block.exits {
            if link.target == graph.exceptblock {
                except_links += 1;
            }
            if link.target != graph.returnblock {
                continue;
            }
            return_links += 1;
            assert_eq!(link.args.len(), 1, "raw-pointer return has one arg");
            let LinkArg::Value(var) = &link.args[0] else {
                panic!("return arg is a value");
            };
            assert_ne!(
                FunctionGraph::concretetype_of(var),
                ConcreteType::GcRef,
                "CFG return kind must be the raw-pointer payload (`i`), not a GC ref"
            );
            let producer = graph.blocks.iter().find_map(|src| {
                src.operations
                    .iter()
                    .find(|op| op.result.as_ref() == Some(var))
            });
            if let Some(OpKind::FieldRead { field, .. }) = producer.map(|op| &op.kind) {
                let owner = field.owner_root.as_deref().unwrap_or("");
                assert!(
                    !(field.name == "__pos_0" && owner.ends_with("::Err")),
                    "Err payload reaches returnblock via {owner}"
                );
            }
            if let Some(kind) = producer.map(|op| &op.kind)
                && let Some(root) = cast_instance_root(kind)
            {
                panic!("raw-pointer return is recast onto {root}");
            }
        }
    }
    for var in &graph.block(graph.returnblock).inputargs {
        let ty = FunctionGraph::concretetype_of(var);
        assert_ne!(
            ty,
            ConcreteType::GcRef,
            "returnblock inputarg must not be a GC ref"
        );
        assert_eq!(
            ty,
            ConcreteType::Signed,
            "raw-pointer payload is int (`history.getkind` of a raw Ptr)"
        );
    }
    assert!(
        except_links >= 1,
        "literal Err arm must raise towards exceptblock"
    );
    assert!(
        return_links >= 1,
        "Ok arm must reach returnblock with the raw pointer"
    );
}

/// `alloc_pyerror_object` stores `null_mut()` into GCREF fields
/// (`message`, `fmt_x0`) as `lltype.nullptr(FIELDTYPE.TO)` and
/// `&PYERROR_TYPE` into `PyObject.ob_type` (`jtransform.py`
/// `is_typeptr_getset`: CLASSTYPE int, write dropped).
#[test]
fn alloc_pyerror_object_null_gcref_fields_recast() {
    let graph = lower_function(interp(), "pyre_interpreter::error::alloc_pyerror_object")
        .unwrap_or_else(|e| panic!("lower alloc_pyerror_object: {e}"));
    let ops = || graph.blocks.iter().flat_map(|block| &block.operations);
    // The one narrow onto `PyType` is the class constant itself
    // (`emit_const_ref_addr_maybe_instance`), read by `get_instantiate`.
    let recasts_a_constant = |kind: &OpKind| {
        let OpKind::Call { args, .. } = kind else {
            return false;
        };
        let Some(LinkArg::Value(operand)) = args.first() else {
            return false;
        };
        ops().any(|op| {
            op.result.as_ref() == Some(operand) && matches!(op.kind, OpKind::ConstRefAddr(_))
        })
    };
    assert!(
        ops()
            .filter(|op| {
                cast_instance_root(&op.kind)
                    .is_some_and(|root| majit_ir::descr::class_root_leaf(root) == "PyType")
            })
            .all(|op| recasts_a_constant(&op.kind)),
        "typeptr is not recast onto PyType; graph={}",
        graph.dump()
    );
    let mut dest_typed_nulls = 0usize;
    for block in &graph.blocks {
        for op in &block.operations {
            let OpKind::FieldWrite { field, value, .. } = &op.kind else {
                continue;
            };
            if field.name != "message" && field.name != "fmt_x0" {
                continue;
            }
            let LinkArg::Value(var) = value else {
                continue;
            };
            let producer = graph.blocks.iter().find_map(|src| {
                src.operations
                    .iter()
                    .find(|o| o.result.as_ref() == Some(var))
            });
            let is_null = producer.is_some_and(|o| {
                matches!(o.kind, OpKind::ConstRefNull) || is_core_ptr_null_call(&o.kind)
            });
            let dest_typed = FunctionGraph::concretetype_of(var) == ConcreteType::GcRef;
            if is_null && dest_typed {
                dest_typed_nulls += 1;
            }
        }
    }
    assert!(
        dest_typed_nulls >= 2,
        "GCREF fields store dest-typed nullptr; graph={}",
        graph.dump()
    );
    for block in &graph.blocks {
        for op in &block.operations {
            let OpKind::FieldWrite { field, ty, .. } = &op.kind else {
                continue;
            };
            if field.name == "ob_type"
                && field
                    .owner_root
                    .as_deref()
                    .is_some_and(|owner| majit_ir::descr::class_root_leaf(owner) == "PyObject")
            {
                assert_eq!(
                    ty,
                    &ValueType::Int,
                    "typeptr store is CLASSTYPE int; graph={}",
                    graph.dump()
                );
            }
        }
    }
}

/// The catch-and-rewrap fallback rebuilds the shell from the call's result,
/// which means that result IS the payload — so the call has to be retyped
/// like the diamond and tail-forward arms do.
///
/// `int_w` is `Result<i64, PyError>`; its consumers here match on the shell
/// by hand rather than through `?`, so the site takes `catch_and_rewrap`.
/// Left `Ref`, the call is emitted as `inline_call_*_r` against a callee that
/// `int_return`s (the returned value then has no destination in the int
/// bank), and the `Ok` shell the rewrite builds is handed a register the
/// caller never wrote.
#[test]
fn a_rewrapped_call_site_retypes_its_call_to_the_payload() {
    for name in [
        "pyre_interpreter::baseobjspace::getindex_w_index",
        "pyre_interpreter::baseobjspace::index_int_w_preserve_negative",
    ] {
        let graph = lower_function(interp(), name).expect("lower");
        let mut seen = 0usize;
        for block in &graph.blocks {
            for op in &block.operations {
                let OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    result_ty,
                    ..
                } = &op.kind
                else {
                    continue;
                };
                if segments.last().map(String::as_str) != Some("int_w") {
                    continue;
                }
                seen += 1;
                assert_eq!(
                    *result_ty,
                    majit_translate::model::ValueType::Int,
                    "{name}: the rewrap rebuilds `Ok(r)` from the call result, so \
                     the call declares int_w's `i64` payload -- not the `Result` \
                     shell (`Ref`, which is what this reads before the retype)"
                );
            }
        }
        assert!(seen >= 1, "{name} calls int_w");
    }
}

/// `getindex_w` is `try: int_w(...) except OperationError`, spelled as a
/// hand-written `match` on `with_roots!(w_index => int_w(w_index))`. The
/// restore hops sit between the call and the discriminant; collapsing
/// them must still drop the rebuilt `Result` shell so the rtyper sees
/// the unwrapped `int` / caught `PyError`.
#[test]
fn getindex_w_match_does_not_rebuild_a_result_shell() {
    let graph = lower_function(interp(), "pyre_interpreter::baseobjspace::getindex_w")
        .unwrap_or_else(|e| panic!("lower: {e}"));
    for block in &graph.blocks {
        for op in &block.operations {
            match &op.kind {
                OpKind::FieldRead { field, .. } if field.name == "__discriminant" => {
                    let owner = field.owner_root.as_deref().unwrap_or("");
                    assert!(
                        !owner.contains("Result"),
                        "Result discriminant still read: {owner}"
                    );
                }
                OpKind::Call {
                    target: CallTarget::SyntheticTransparentCtor { owner_path, .. },
                    ..
                } => {
                    let owner = owner_path.join("::");
                    assert!(
                        !owner.contains("Result"),
                        "Result shell ctor still built: {owner}"
                    );
                }
                _ => {}
            }
        }
    }
}

/// `int_w`'s hand-written `match` is `getindex_w`'s
/// `try/except OperationError`: the normal edge returns the `int`, and the
/// handler reads `PyError.kind`. The rebuilt `Result` shell must not survive
/// into the rtyper — its `__discriminant` read is the unbound arg that
/// phase B skips on `_check_len_result`.
#[test]
fn check_len_result_match_does_not_rebuild_a_result_shell() {
    let graph = lower_function(
        interp(),
        "pyre_interpreter::baseobjspace::_check_len_result",
    )
    .expect("lower");
    for block in &graph.blocks {
        for op in &block.operations {
            match &op.kind {
                OpKind::FieldRead { field, .. } if field.name == "__discriminant" => {
                    let owner = field.owner_root.as_deref().unwrap_or("");
                    assert!(
                        !owner.contains("Result"),
                        "Result discriminant still read: {owner}"
                    );
                }
                OpKind::Call {
                    target: CallTarget::SyntheticTransparentCtor { owner_path, .. },
                    ..
                } => {
                    let owner = owner_path.join("::");
                    assert!(
                        !owner.contains("Result"),
                        "Result shell ctor still built: {owner}"
                    );
                }
                _ => {}
            }
        }
    }
}

#[test]
fn payload_less_intermediate_result_does_not_decline_the_callee() {
    // `getitem_str` matches on `i64::try_from(&rbigint)`, whose `Err` wraps a
    // zero-sized error and so writes no `__pos_0`.  That shell is consumed in
    // the graph and never reaches `returnblock`; the callee's own
    // `Result<_, PyError>` returns must still lower.
    let graph = lower_function(interp(), "pyre_interpreter::baseobjspace::getitem_str")
        .expect("lower getitem_str");
    for block in &graph.blocks {
        for op in &block.operations {
            if let OpKind::Call {
                target: CallTarget::SyntheticTransparentCtor { owner_path, .. },
                ..
            } = &op.kind
            {
                let owner = owner_path.join("::");
                assert!(
                    !owner.contains("PyError"),
                    "PyError Result shell ctor still built: {owner}"
                );
            }
        }
    }
    // Its literal-message `IndexError` stays the carrier: a raise edge
    // does not convert through `to_exc_object`.
    let (fused, materialise, ctors) =
        raise_path_calls("pyre_interpreter::baseobjspace::getitem_str");
    assert_eq!(
        fused, 0,
        "getitem_str's literal IndexError stays the carrier"
    );
    assert_eq!(materialise, 0, "getitem_str raise has no to_exc_object");
    assert!(ctors > 0, "getitem_str keeps the IndexError constructor");
}

#[test]
fn list_append_underflow_lowers_to_raise_links() {
    let llbc = interp();
    // `opcode_list_append`'s `depth == 0` arm returns
    // `Err(stack_underflow_error(..))` directly.
    let graph = lower_function_to_runtime_edges(llbc, "opcode_list_append")
        .expect("lower opcode_list_append");
    let mut result_ctors = 0usize;
    let mut to_exc_object_calls = 0usize;
    let mut except_links = 0usize;
    for b in &graph.blocks {
        for op in &b.operations {
            match &op.kind {
                OpKind::Call {
                    target: CallTarget::SyntheticTransparentCtor { owner_path, .. },
                    ..
                } if owner_path.last().map(String::as_str) == Some("Result") => {
                    result_ctors += 1;
                }
                // The raise site reaches the materialisation through the
                // published free function, not the method: its body must stay
                // opaque to the codewriter so the GC-root, exception-object
                // and WTF-8 machinery under it does not land in this graph.
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if segments.last().map(String::as_str) == Some("pyerror_to_exc_object") => {
                    to_exc_object_calls += 1
                }
                _ => {}
            }
        }
        for link in &b.exits {
            if link.target == graph.exceptblock {
                except_links += 1;
            }
        }
    }
    assert_eq!(result_ctors, 0, "Result shells must be gone");
    assert_eq!(
        to_exc_object_calls, 0,
        "Err arm raises the OperationError carrier"
    );
    assert!(except_links >= 1, "Err arm raises towards exceptblock");
    eprintln!(
        "opcode_list_append: to_exc_object={to_exc_object_calls} except_links={except_links}"
    );
}

#[test]
fn pop_value_caller_gets_lastexception_exits() {
    let llbc = interp();
    // The SFSF chain's free-fn body pops twice via `?`
    // (pyopcode.rs `opcode_store_fast_store_fast`).
    let graph = lower_function(llbc, "opcode_store_fast_store_fast").expect("lower caller");
    eprintln!("caller graph = {}", graph.name);
    let lastexc_blocks = graph
        .blocks
        .iter()
        .filter(|b| matches!(b.exitswitch, Some(ExitSwitch::LastException)))
        .count();
    let branch_calls = graph
        .blocks
        .iter()
        .flat_map(|b| b.operations.iter())
        .filter(|op| {
            matches!(&op.kind, OpKind::Call { target: CallTarget::Method { name, .. }, .. } if name == "branch")
        })
        .count();
    eprintln!("caller: lastexc_blocks={lastexc_blocks} branch_calls={branch_calls}");
    assert!(
        lastexc_blocks >= 1,
        "pop_value call sites get LastException exits"
    );
}

/// Count Result-shell ctors (`SyntheticTransparentCtor` with owner
/// `core::result::Result`) in a lowered graph.
fn count_result_ctors(graph: &majit_translate::model::FunctionGraph) -> usize {
    graph
        .blocks
        .iter()
        .flat_map(|b| b.operations.iter())
        .filter(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::SyntheticTransparentCtor { owner_path, .. },
                    ..
                } if owner_path.last().is_some_and(|leaf| {
                    majit_ir::descr::strip_instantiation_suffix(majit_ir::descr::class_root_leaf(
                        leaf,
                    )) == "Result"
                })
            )
        })
        .count()
}

#[test]
fn count_result_ctors_counts_suffixed_shells() {
    use majit_translate::model::{FunctionGraph, ValueType};
    let mut graph = FunctionGraph::new("suffixed_result_shell");
    let entry = graph.startblock;
    graph
        .push_op_var(
            entry,
            OpKind::Call {
                target: CallTarget::synthetic_transparent_ctor_with_owner(
                    vec![
                        "core".into(),
                        "result".into(),
                        "Result<Tuple,PyError>".into(),
                    ],
                    "Ok",
                ),
                args: Vec::new(),
                result_ty: ValueType::Ref(None),
            },
            true,
        )
        .expect("ctor");
    assert_eq!(
        count_result_ctors(&graph),
        1,
        "Result<Tuple,PyError> is still a Result shell"
    );
}

#[test]
fn execute_wrapper_family_lowers_to_raise_links() {
    let llbc = interp();
    // The arm wrapper's `Ok(StepResult::Continue)` shell must be gone
    // and the `?` on the scoped `store_fast_store_fast` method must be
    // a LastException diamond.
    let graph = lower_function(
        llbc,
        "pyre_interpreter::pyopcode::execute_store_fast_store_fast",
    )
    .expect("lower wrapper");
    assert_eq!(
        count_result_ctors(&graph),
        0,
        "wrapper Result shells must be gone"
    );
    let lastexc_blocks = graph
        .blocks
        .iter()
        .filter(|b| matches!(b.exitswitch, Some(ExitSwitch::LastException)))
        .count();
    assert!(lastexc_blocks >= 1, "wrapper `?` gets LastException exits");
}

/// Facet A firing guard — the jd1 drain-loop `match next()` fusion.
///
/// `unpackiterable_portal`'s StopIteration drain loop is a
/// hand-written `match next() { Ok(w) => append, Err(e) => { let (stop, e)
/// = e.matches_stop_iteration_keep(); if stop { break } return Err(e) } }`.
/// Lowered naively it materialises a `Result` shell and leaves the PyError
/// predicate on its Err arm behind a discriminant switch. `try_fuse_drain_match`
/// (`front::result_exc`) replaces that shell with a `LastException`
/// exception edge catching the carrier (`except OperationError as e`) whose
/// handler runs the same predicate on the caught carrier.
///
/// The fusion is FAIL-SAFE: on any shape it does not recognise it silently
/// falls back to `catch_and_rewrap`, leaving the source predicate on the
/// shell's Err arm. That silent decline is invisible to the default
/// (non-jd1) drain path yet reintroduces the Result shell the jd1 walk cannot
/// consume. This lowers the real drain and asserts every predicate call sits
/// in a carrier handler reading the caught value, so a decline fails loud.
#[test]
fn unpackiterable_drain_match_fuses_to_kind_test() {
    let llbc = interp();
    let graph = lower_function(
        llbc,
        "pyre_interpreter::baseobjspace::unpackiterable_portal",
    )
    .expect("lower unpackiterable_portal");
    assert!(
        graph.blocks.iter().flat_map(|b| &b.operations).any(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::Method {
                        name,
                        receiver_root: Some(root),
                        ..
                    },
                    ..
                } if name == "jit_merge_point" && root == "UnpackIterableJitDriver"
            )
        }),
        "jit_merge_point must stay a Method on the driver receiver"
    );

    // (block, caught value) for every `except OperationError as e` handler.
    let handlers: Vec<(usize, majit_translate::flowspace::model::Variable)> = graph
        .blocks
        .iter()
        .flat_map(|b| b.exits.iter())
        .filter(|link| link.exitcase == Some(ExitCase::ErrorCarrier))
        .filter_map(|link| {
            let caught = link.last_exc_value.as_ref()?.as_variable()?;
            let pos = link
                .args
                .iter()
                .position(|arg| arg.as_variable() == Some(caught))?;
            Some((
                link.target.0,
                graph.blocks[link.target.0].inputargs[pos].clone(),
            ))
        })
        .collect();
    let is_predicate = |op: &majit_translate::model::SpaceOperation| {
        let OpKind::Call { target, .. } = &op.kind else {
            return false;
        };
        let leaf = match target {
            CallTarget::Method { name, .. } => Some(name.as_str()),
            CallTarget::FunctionPath { segments, .. } => segments.last().map(String::as_str),
            _ => None,
        };
        matches!(
            leaf,
            Some("matches_stop_iteration") | Some("matches_stop_iteration_keep")
        )
    };
    // The handler runs the keep (or bool) predicate on the caught carrier
    // and may recast that carrier first. The predicate still reads that
    // carrier, not a second error value.
    let reads_caught = |block: usize, caught: &majit_translate::flowspace::model::Variable| {
        let mut images = vec![caught.clone()];
        for op in &graph.blocks[block].operations {
            let OpKind::Call { target, args, .. } = &op.kind else {
                continue;
            };
            let (Some(result), Some(arg)) =
                (&op.result, args.first().and_then(|a| a.as_variable()))
            else {
                continue;
            };
            if !images.iter().any(|image| image == arg) {
                continue;
            }
            let leaf = match target {
                CallTarget::FunctionPath { segments, .. } => segments.last().map(String::as_str),
                _ => None,
            };
            if leaf == Some("__cast_instance_intrinsic") {
                images.push(result.clone());
            }
        }
        graph.blocks[block].operations.iter().any(|op| {
            is_predicate(op)
                && matches!(&op.kind, OpKind::Call { args, .. }
                    if args.first()
                        .and_then(|a| a.as_variable())
                        .is_some_and(|arg| images.iter().any(|image| image == arg)))
        })
    };
    let fused_predicates = handlers
        .iter()
        .filter(|(block, caught)| reads_caught(*block, caught))
        .count();
    assert!(
        fused_predicates >= 1,
        "drain fusion must run the StopIteration predicate on the caught carrier \
         (0 = recognizer silently declined to catch_and_rewrap → the \
         Result shell and source predicate remain on the jd1 walk)"
    );
    // Elimination signal: a predicate outside a carrier handler survives
    // only on the decline path.
    let stray_predicates = graph
        .blocks
        .iter()
        .enumerate()
        .filter(|(bi, _)| !handlers.iter().any(|(h, _)| h == bi))
        .flat_map(|(_, b)| b.operations.iter())
        .filter(|op| is_predicate(op))
        .count();
    assert_eq!(
        stray_predicates, 0,
        "the source Err-arm predicate must be gone after the drain fusion"
    );

    // keep returns `(bool, carrier)`; the bool switch may sit on the
    // handler or on its unique successor after the pair is unpacked.
    let reraise = handlers
        .iter()
        .find_map(|(block, _)| {
            let block = &graph.blocks[*block];
            block
                .exits
                .iter()
                .find(|link| link.exitcase == Some(ExitCase::Bool(false)))
                .or_else(|| {
                    let [link] = block.exits.as_slice() else {
                        return None;
                    };
                    graph.blocks[link.target.0]
                        .exits
                        .iter()
                        .find(|link| link.exitcase == Some(ExitCase::Bool(false)))
                })
        })
        .expect("fused predicate has a reraise edge");
    assert!(
        reraise.target.0 < graph.blocks.len()
            && handlers.iter().all(|(h, _)| *h != reraise.target.0),
        "reraise target must exist and must not be the handler block itself"
    );

    let exc_kind_calls = graph
        .blocks
        .iter()
        .flat_map(|b| b.operations.iter())
        .filter(|op| {
            matches!(
                &op.kind,
                OpKind::Call { target: CallTarget::FunctionPath { segments, .. }, .. }
                    if segments.last().map(String::as_str) == Some("exc_kind_discriminant")
            )
        })
        .count();
    assert_eq!(
        exc_kind_calls, 0,
        "the fused handler must not reintroduce the flat exception-kind test"
    );

    // The fused next() call site carries a LastException exit.
    let lastexc_blocks = graph
        .blocks
        .iter()
        .filter(|b| matches!(b.exitswitch, Some(ExitSwitch::LastException)))
        .count();
    assert!(
        lastexc_blocks >= 1,
        "the drain next() site must become a LastException exception-edge"
    );

    // A closure residual is `Method { name: "call",
    // receiver_root: Some("closure" | "closure#N") }`, which the codewriter
    // mints as `target:closure.call` — a hash `jit_trace_fnaddrs` cannot bind,
    // so `refuse_reachable_symbolic_residuals` aborts the jd1 walk.
    let closure_calls: Vec<String> = graph
        .blocks
        .iter()
        .flat_map(|b| b.operations.iter())
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                target:
                    CallTarget::Method {
                        name,
                        receiver_root: Some(receiver),
                        ..
                    },
                ..
            } if name == "call" && receiver.starts_with("closure") => {
                Some(format!("{receiver}.{name}"))
            }
            _ => None,
        })
        .collect();
    assert!(
        closure_calls.is_empty(),
        "unpackiterable_portal must not residualize `||` closures: {closure_calls:?}"
    );
    let leftover = leftover_root_ops(&graph);
    assert!(
        leftover.is_empty(),
        "unpackiterable_portal's root brackets must be erased, so its reds are the objects: {leftover:?}"
    );

    eprintln!(
        "drain fusion: fused_predicate={fused_predicates} \
         stray_predicate={stray_predicates} exc_kind_discriminant={exc_kind_calls} \
         lastexc_blocks={lastexc_blocks} leftover_root_ops={leftover:?}"
    );
}

#[test]
fn list_extend_drain_match_fuses_to_kind_test() {
    let llbc = interp();
    let graph = lower_function(llbc, "pyre_interpreter::type_methods::list_extend_portal")
        .expect("lower list_extend_portal");
    assert!(
        graph.blocks.iter().flat_map(|b| &b.operations).any(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::Method {
                        name,
                        receiver_root: Some(root),
                        ..
                    },
                    ..
                } if name == "jit_merge_point" && root == "ListExtendJitDriver"
            )
        }),
        "jit_merge_point must stay a Method on the driver receiver"
    );

    let handlers: Vec<(usize, majit_translate::flowspace::model::Variable)> = graph
        .blocks
        .iter()
        .flat_map(|b| b.exits.iter())
        .filter(|link| link.exitcase == Some(ExitCase::ErrorCarrier))
        .filter_map(|link| {
            let caught = link.last_exc_value.as_ref()?.as_variable()?;
            let pos = link
                .args
                .iter()
                .position(|arg| arg.as_variable() == Some(caught))?;
            Some((
                link.target.0,
                graph.blocks[link.target.0].inputargs[pos].clone(),
            ))
        })
        .collect();
    let is_predicate = |op: &majit_translate::model::SpaceOperation| {
        let OpKind::Call { target, .. } = &op.kind else {
            return false;
        };
        let leaf = match target {
            CallTarget::Method { name, .. } => Some(name.as_str()),
            CallTarget::FunctionPath { segments, .. } => segments.last().map(String::as_str),
            _ => None,
        };
        matches!(
            leaf,
            Some("matches_stop_iteration") | Some("matches_stop_iteration_keep")
        )
    };
    let fused_predicates = handlers
        .iter()
        .filter(|(block, caught)| {
            graph.blocks[*block].operations.iter().any(|op| {
                is_predicate(op)
                    && matches!(&op.kind, OpKind::Call { args, .. }
                        if args.first()
                            .and_then(|a| a.as_variable())
                            .is_some_and(|arg| *arg == *caught))
            })
        })
        .count();
    assert!(
        fused_predicates >= 1,
        "list_extend drain fusion must run the StopIteration predicate on the caught carrier"
    );
    let stray_predicates = graph
        .blocks
        .iter()
        .enumerate()
        .filter(|(bi, _)| !handlers.iter().any(|(h, _)| h == bi))
        .flat_map(|(_, b)| b.operations.iter())
        .filter(|op| is_predicate(op))
        .count();
    assert_eq!(
        stray_predicates, 0,
        "the source Err-arm predicate must be gone after the drain fusion"
    );
    let closure_calls: Vec<String> = graph
        .blocks
        .iter()
        .flat_map(|b| b.operations.iter())
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                target:
                    CallTarget::Method {
                        name,
                        receiver_root: Some(receiver),
                        ..
                    },
                ..
            } if name == "call" && receiver.starts_with("closure") => {
                Some(format!("{receiver}.{name}"))
            }
            _ => None,
        })
        .collect();
    assert!(
        closure_calls.is_empty(),
        "list_extend_portal must not residualize `||` closures: {closure_calls:?}"
    );
    let leftover = leftover_root_ops(&graph);
    assert!(
        leftover.is_empty(),
        "list_extend_portal's root brackets must be erased, so its reds are the objects: {leftover:?}"
    );
}

/// `core::result::Result` / `result::Result`, including `::Ok` / `::Err`.
/// An `Option<Result<…>>` owner is not this spelling.
fn owner_is_result_shell(owner: &str) -> bool {
    let owner = owner
        .strip_suffix("::Ok")
        .or_else(|| owner.strip_suffix("::Err"))
        .unwrap_or(owner);
    let base = owner.split('<').next().unwrap_or(owner);
    matches!(
        base,
        "core::result::Result" | "std::result::Result" | "result::Result"
    )
}

fn leftover_result_shell_ops(graph: &majit_translate::model::FunctionGraph) -> Vec<String> {
    let mut leftover = Vec::new();
    for (bi, block) in graph.blocks.iter().enumerate() {
        for (oi, op) in block.operations.iter().enumerate() {
            match &op.kind {
                OpKind::FieldRead { field, .. }
                    if field.name == "__discriminant"
                        && field
                            .owner_root
                            .as_deref()
                            .is_some_and(owner_is_result_shell) =>
                {
                    leftover.push(format!(
                        "b{bi}.{oi} FieldRead disc {} gc={:?}",
                        field.owner_root.as_deref().unwrap_or(""),
                        field.owner_declared_gc
                    ));
                }
                OpKind::New { owner, .. } if owner_is_result_shell(owner) => {
                    leftover.push(format!("b{bi}.{oi} New {owner}"));
                }
                _ => {}
            }
        }
    }
    leftover
}

/// `list_extend_portal`'s `if let Some(result) = jit_merge_point(...)`
/// must not leave a Result `__discriminant` FieldRead. That getfield
/// is of a host niche tag (`read_int_at_mem(0x1)`). The marker is
/// Void (`ExtEnterLeaveMarker.jit_merge_point`); Ok/Err of a Result
/// the graph built are raise links (`result_exc`).
#[test]
fn list_extend_portal_has_no_leftover_result_exc_shell() {
    let graph = lower_function(
        interp(),
        "pyre_interpreter::type_methods::list_extend_portal",
    )
    .expect("lower list_extend_portal");
    let leftover = leftover_result_shell_ops(&graph);
    assert!(
        leftover.is_empty(),
        "list_extend_portal leftover Result shell ops: {leftover:?}"
    );
}

#[test]
fn update_set_drain_match_fuses_to_kind_test() {
    let llbc = interp();
    let graph = lower_function(
        llbc,
        "pyre_interpreter::objspace::std::setobject::update_set_portal",
    )
    .expect("lower update_set_portal");
    assert!(
        graph.blocks.iter().flat_map(|b| &b.operations).any(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::Method {
                        name,
                        receiver_root: Some(root),
                        ..
                    },
                    ..
                } if name == "jit_merge_point" && root == "UpdateSetJitDriver"
            )
        }),
        "jit_merge_point must stay a Method on the driver receiver"
    );

    let handlers: Vec<(usize, majit_translate::flowspace::model::Variable)> = graph
        .blocks
        .iter()
        .flat_map(|b| b.exits.iter())
        .filter(|link| link.exitcase == Some(ExitCase::ErrorCarrier))
        .filter_map(|link| {
            let caught = link.last_exc_value.as_ref()?.as_variable()?;
            let pos = link
                .args
                .iter()
                .position(|arg| arg.as_variable() == Some(caught))?;
            Some((
                link.target.0,
                graph.blocks[link.target.0].inputargs[pos].clone(),
            ))
        })
        .collect();
    let is_predicate = |op: &majit_translate::model::SpaceOperation| {
        let OpKind::Call { target, .. } = &op.kind else {
            return false;
        };
        let leaf = match target {
            CallTarget::Method { name, .. } => Some(name.as_str()),
            CallTarget::FunctionPath { segments, .. } => segments.last().map(String::as_str),
            _ => None,
        };
        matches!(
            leaf,
            Some("matches_stop_iteration") | Some("matches_stop_iteration_keep")
        )
    };
    let fused_predicates = handlers
        .iter()
        .filter(|(block, caught)| {
            graph.blocks[*block].operations.iter().any(|op| {
                is_predicate(op)
                    && matches!(&op.kind, OpKind::Call { args, .. }
                        if args.first()
                            .and_then(|a| a.as_variable())
                            .is_some_and(|arg| *arg == *caught))
            })
        })
        .count();
    assert!(
        fused_predicates >= 1,
        "update_set drain fusion must run the StopIteration predicate on the caught carrier"
    );
    let stray_predicates = graph
        .blocks
        .iter()
        .enumerate()
        .filter(|(bi, _)| !handlers.iter().any(|(h, _)| h == bi))
        .flat_map(|(_, b)| b.operations.iter())
        .filter(|op| is_predicate(op))
        .count();
    assert_eq!(
        stray_predicates, 0,
        "the source Err-arm predicate must be gone after the drain fusion"
    );
    let closure_calls: Vec<String> = graph
        .blocks
        .iter()
        .flat_map(|b| b.operations.iter())
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                target:
                    CallTarget::Method {
                        name,
                        receiver_root: Some(receiver),
                        ..
                    },
                ..
            } if name == "call" && receiver.starts_with("closure") => {
                Some(format!("{receiver}.{name}"))
            }
            _ => None,
        })
        .collect();
    assert!(
        closure_calls.is_empty(),
        "update_set_portal must not residualize `||` closures: {closure_calls:?}"
    );
}

/// `update_set_portal`'s `if let Some(result) = jit_merge_point(...)`
/// must not leave a Result `__discriminant` FieldRead. That getfield
/// is of a host niche tag (`read_int_at_mem(0x1)`). The marker is
/// Void (`ExtEnterLeaveMarker.jit_merge_point`); Ok/Err of a Result
/// the graph built are raise links (`result_exc`).
#[test]
fn update_set_portal_has_no_leftover_result_exc_shell() {
    let graph = lower_function(
        interp(),
        "pyre_interpreter::objspace::std::setobject::update_set_portal",
    )
    .expect("lower update_set_portal");
    let leftover = leftover_result_shell_ops(&graph);
    assert!(
        leftover.is_empty(),
        "update_set_portal leftover Result shell ops: {leftover:?}"
    );
}

/// `filter_jitdriver_portal`'s merge-point reds are the Python objects
/// `w_iterable` and `w_predicate`. The root bracket is erased, and the
/// `if let Some(exit) = jit_merge_point(...)` must not leave a Result
/// `__discriminant` FieldRead.
#[test]
fn filter_portal_reds_are_objects() {
    let graph = lower_function(
        interp(),
        "pyre_interpreter::baseobjspace::filter_jitdriver_portal",
    )
    .expect("lower filter_jitdriver_portal");
    let leftover_roots = leftover_root_ops(&graph);
    assert!(
        leftover_roots.is_empty(),
        "filter_jitdriver_portal's root brackets must be erased, so its reds are the objects: {leftover_roots:?}"
    );
    let leftover_shell = leftover_result_shell_ops(&graph);
    assert!(
        leftover_shell.is_empty(),
        "filter_jitdriver_portal leftover Result shell ops: {leftover_shell:?}"
    );
}

/// `unpack_into_w_portal`'s merge-point reds are the Python objects
/// `w_gen` and `w_list`. The root bracket is erased, and the
/// `if let Some(exit) = jit_merge_point(...)` must not leave a Result
/// `__discriminant` FieldRead.
#[test]
fn unpack_into_portal_reds_are_objects() {
    let graph = lower_function(
        interp(),
        "pyre_interpreter::baseobjspace::unpack_into_w_portal",
    )
    .expect("lower unpack_into_w_portal");
    let leftover_roots = leftover_root_ops(&graph);
    assert!(
        leftover_roots.is_empty(),
        "unpack_into_w_portal's root brackets must be erased, so its reds are the objects: {leftover_roots:?}"
    );
    let leftover_shell = leftover_result_shell_ops(&graph);
    assert!(
        leftover_shell.is_empty(),
        "unpack_into_w_portal leftover Result shell ops: {leftover_shell:?}"
    );
}

/// `unpackiterable_portal`'s `if let Some(exit) = jit_merge_point(...)`
/// must not leave a Result `__discriminant` FieldRead. That getfield
/// is of a host niche tag (`read_int_at_mem(0x1)`). The marker is
/// Void (`ExtEnterLeaveMarker.jit_merge_point`); Ok/Err of a Result
/// the graph built are raise links (`result_exc`).
#[test]
fn unpackiterable_portal_has_no_leftover_result_exc_shell() {
    let graph = lower_function(
        interp(),
        "pyre_interpreter::baseobjspace::unpackiterable_portal",
    )
    .expect("lower unpackiterable_portal");
    let leftover = leftover_result_shell_ops(&graph);
    assert!(
        leftover.is_empty(),
        "unpackiterable_portal leftover Result shell ops: {leftover:?}"
    );
}

fn call_target_leaf(target: &CallTarget) -> String {
    match target {
        CallTarget::FunctionPath { segments, .. } => segments.last().cloned().unwrap_or_default(),
        CallTarget::Method { name, .. } => name.clone(),
        other => format!("{other:?}"),
    }
}

/// `execute_opcode_step`'s `Instruction::ForIter` arm is `return execute_for_iter(...)`:
/// a scoped Result tail-forward.  That call must carry `LastException` so a
/// StopIteration from `iter_next` / `space.next` becomes `catch_exception`
/// (`flatten.py make_exception_link`) rather than the portal's abort arm.
#[test]
fn execute_for_iter_tail_forward_gets_lastexception_exits() {
    let graph = lower_function(interp(), "execute_opcode_step").expect("lower execute_opcode_step");
    let call_block = graph
        .blocks
        .iter()
        .find(|b| {
            b.operations.iter().any(|op| {
                matches!(
                    &op.kind,
                    OpKind::Call { target, .. }
                        if call_target_leaf(target) == "execute_for_iter"
                )
            })
        })
        .expect("execute_opcode_step calls execute_for_iter");
    assert!(
        matches!(call_block.exitswitch, Some(ExitSwitch::LastException)),
        "FOR_ITER tail-forward must get LastException exits"
    );
    assert!(
        call_block
            .exits
            .iter()
            .any(|link| link.last_exception.is_some() && link.last_exc_value.is_some()),
        "FOR_ITER tail-forward exception link carries last_exception/last_exc_value"
    );
}

#[test]
fn eval_loop_custom_match_gets_catch_and_rewrap() {
    let llbc = interp();
    let graph = lower_function(llbc, "pyre_interpreter::eval::eval_loop").expect("lower eval_loop");
    // The execute_opcode_step call block must carry LastException exits.
    let call_block = graph
        .blocks
        .iter()
        .find(|b| {
            b.operations.iter().any(|op| {
                matches!(
                    &op.kind,
                    OpKind::Call { target: CallTarget::FunctionPath { segments, .. }, .. }
                        if segments.last().map(String::as_str) == Some("execute_opcode_step")
                )
            })
        })
        .expect("eval_loop calls execute_opcode_step");
    assert!(
        matches!(call_block.exitswitch, Some(ExitSwitch::LastException)),
        "custom-match call site gets catch-and-rewrap LastException exits"
    );
    // `except OperationError as e`: the call block catches the carrier.
    assert!(
        call_block
            .exits
            .iter()
            .any(|link| link.exitcase == Some(ExitCase::ErrorCarrier)),
        "custom-match call site catches the error carrier"
    );
    // At runtime the exception arm re-binds the caught value into the
    // PyError domain before rebuilding the Err shell.
    let graph = lower_function_to_runtime_edges(llbc, "pyre_interpreter::eval::eval_loop")
        .expect("lower eval_loop");
    let from_exc_calls = graph
        .blocks
        .iter()
        .flat_map(|b| b.operations.iter())
        .filter(|op| {
            matches!(
                &op.kind,
                OpKind::Call { target: CallTarget::FunctionPath { segments, .. }, .. }
                    if segments.last().map(String::as_str) == Some("from_exc_object")
            )
        })
        .count();
    assert!(
        from_exc_calls >= 1,
        "rewrap exception arm binds PyError::from_exc_object(last_exc_value)"
    );
}

/// Count the raise-path calls in `name`'s lowered graph: fused, unfused
/// materialisations, and surviving `PyError` constructors.
fn raise_path_calls(name: &str) -> (usize, usize, usize) {
    raise_path_calls_in(interp(), name)
}

/// The same count against a named artefact, for a wrapper whose module is not
/// in `pyre-interpreter`.
fn raise_path_calls_in(llbc: &'static Llbc, name: &str) -> (usize, usize, usize) {
    let graph = lower_function_to_runtime_edges(llbc, name)
        .unwrap_or_else(|e| panic!("lower {name}: {e:?}"));
    let (mut fused, mut materialise, mut ctors) = (0, 0, 0);
    for block in &graph.blocks {
        for op in &block.operations {
            let OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } = &op.kind
            else {
                continue;
            };
            match segments.last().map(String::as_str) {
                Some("pyerror_type_error_to_exc_object")
                | Some("pyerror_zero_division_to_exc_object")
                | Some("pyerror_value_error_to_exc_object")
                | Some("pyerror_index_error_to_exc_object") => fused += 1,
                Some("pyerror_to_exc_object") => materialise += 1,
                // `pin` / `reload` / `from_exc_object` live on `PyError` but
                // they are the root-slot and rewrap helpers, not a raise
                // constructor.  Counting them as ctors inflates a formatted
                // `type_error` site that also pins across `is_iterable`.
                Some("pin" | "reload" | "from_exc_object") => {}
                // OperationError(w_type, w_value) already carries its lazy
                // value. It is not an eager message-taking PyError ctor.
                Some("from_type_and_value") => {}
                Some(_) if segments.len() >= 2 && segments[segments.len() - 2] == "PyError" => {
                    ctors += 1
                }
                _ => {}
            }
        }
    }
    (fused, materialise, ctors)
}

#[test]
fn constant_message_raise_sites_fuse_their_constructor() {
    // `list_to_tuple_value` refuses a non-list with a literal message, which
    // is the whole of its raise path. The raise stays in the carrier
    // domain: the `PyError` constructor remains and there is no
    // `to_exc_object` conversion to fuse.
    let (fused, materialise, ctors) =
        raise_path_calls("pyre_interpreter::opcode_ops::list_to_tuple_value");
    assert_eq!(fused, 0, "a raise stays in the carrier domain");
    assert!(ctors > 0, "the literal-message constructor remains");
    assert_eq!(materialise, 0, "no to_exc_object on a raise edge");
}

#[test]
fn negative_shift_value_error_fuses_its_constructor() {
    // `descr_lshift` / `descr_rshift` raise `PyError::value_error` with the
    // literal "negative shift count" before `rbigint.lshift` / `rbigint.rshift`.
    // The raise stays that carrier constructor; there is no `to_exc_object`.
    for name in [
        "pyre_interpreter::objspace::descroperation::long_lshift",
        "pyre_interpreter::objspace::descroperation::long_rshift",
        "pyre_interpreter::objspace::descroperation::int_lshift",
        "pyre_interpreter::objspace::descroperation::int_rshift",
    ] {
        let (fused, materialise, ctors) = raise_path_calls(name);
        let graph = lower_function_to_runtime_edges(interp(), name).expect("lower");
        let leftover: Vec<String> = graph
            .blocks
            .iter()
            .flat_map(|b| b.operations.iter())
            .filter_map(|op| match &op.kind {
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if segments.last().map(String::as_str) == Some("pyerror_to_exc_object") => {
                    Some(segments.join("::"))
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            fused, 0,
            "{name}: literal ValueError stays the carrier (fused={fused})"
        );
        assert_eq!(materialise, 0, "{name}: no to_exc_object on a raise edge");
        assert!(ctors > 0, "{name}: PyError::value_error remains");
        assert!(
            leftover.is_empty(),
            "{name}: raise stays the carrier: {leftover:?}"
        );
    }
}

#[test]
fn gateway_wrapper_refusals_all_residualize() {
    // A generated wrapper words none of its own refusals: the receiver test
    // and the two arity tests each call a `dont_look_inside` helper, whose
    // `Result` return carries the refusal out on its own exception link. So
    // the wrapper is left with no constructor to fuse and nothing to
    // materialise, and the formatting stays out of its JitCode.
    //
    // `receiver_mismatch` is the one that has to be asked for by name: it
    // reports a runtime receiver type, so unlike its two neighbours it could
    // never have been a literal, and left transparent it put one
    // materialisation in the wrapper per call site.
    // A qualifying 0..=4 builtin unpacks in `__fastfunc_*` and leaves
    // `__majit_wrap_*` as a trampoline with no refusals. These two keep
    // the slice body: `TextIOWrapper.reconfigure` is `#[kwonly]`,
    // `deque.maxlen` is a getter (properties never qualify).
    for (llbc, name) in [
        (interp(), "__majit_wrap_reconfigure"),
        (interp(), "__majit_wrap_maxlen"),
        (interp(), "__fastfunc_getvalue"),
    ] {
        let (fused, materialise, ctors) = raise_path_calls_in(llbc, name);
        assert_eq!((fused, materialise, ctors), (0, 0, 0), "{name}");
        let graph = lower_function(llbc, name).expect("lower");
        let residuals = graph
            .blocks
            .iter()
            .flat_map(|b| b.operations.iter())
            .filter(|op| {
                matches!(
                    &op.kind,
                    OpKind::Call { target: CallTarget::FunctionPath { segments, .. }, .. }
                        if matches!(
                            segments.last().map(String::as_str),
                            Some("receiver_mismatch")
                                | Some("method_arity_failure")
                                | Some("method_noarg_failure")
                        )
                )
            })
            .count();
        assert!(residuals > 0, "{name}: the refusals must survive as calls");
    }
}

#[test]
fn truediv_zero_division_fuses_its_constructor() {
    // `_truediv` / `_float_truediv` raise `PyError::zero_division` with a
    // literal message. The raise stays that carrier; there is no
    // `to_exc_object` conversion to fuse.
    for name in [
        "pyre_interpreter::objspace::descroperation::_truediv",
        "pyre_interpreter::objspace::descroperation::_float_truediv",
    ] {
        let (fused, materialise, ctors) = raise_path_calls(name);
        assert_eq!(
            fused, 0,
            "{name}: literal ZeroDivisionError stays the carrier (fused={fused}, materialise={materialise}, ctors={ctors})"
        );
        assert!(ctors > 0, "{name}: PyError constructor remains");
        assert_eq!(materialise, 0, "{name}: no to_exc_object on a raise edge");
        let graph = lower_function_to_runtime_edges(interp(), name)
            .unwrap_or_else(|e| panic!("lower {name}: {e:?}"));
        let raise_exists = graph.blocks.iter().any(|block| {
            block
                .exits
                .iter()
                .any(|link| link.target == graph.exceptblock)
        });
        assert!(raise_exists, "{name}: raise path must exist");
    }
}

#[test]
fn exact_int_zero_division_raise_sites_raise_a_lazy_noargs_carrier() {
    // `int_floordiv` and `int_mod` raise ZeroDivisionError through
    // `oefmt_noargs`, the lazy no-args carrier intobject.py `_floordiv` /
    // `_mod` build with `oefmt`. `error.py oefmt` / `OperationError.setup`
    // malloc the carrier; `pyopcode.py FOR_ITER` `e.match` reads `e.w_type`
    // and `handle_operation_error` is the sole `normalize_exception`.
    for name in ["int_floordiv", "int_mod"] {
        let graph = lower_function_to_runtime_edges(interp(), name)
            .unwrap_or_else(|e| panic!("lower {name}: {e:?}"));
        assert!(
            graph
                .blocks
                .iter()
                .flat_map(|b| &b.operations)
                .any(|op| matches!(
                    &op.kind,
                    OpKind::Call { target: CallTarget::FunctionPath { segments, .. }, .. }
                        if segments.last().is_some_and(|leaf| leaf == "oefmt_noargs")
                )),
            "{name}: the raise site calls oefmt_noargs"
        );
        let (fused, materialise, ctors) = raise_path_calls(name);
        assert_eq!(fused, 0, "{name}: no fused materialiser");
        assert_eq!(ctors, 0, "{name}: no PyError constructor may survive");
        assert_eq!(
            materialise, 0,
            "{name}: looked-inside oefmt_noargs stays a carrier"
        );
    }
}

#[test]
fn formatted_message_raise_sites_keep_the_two_call_form() {
    // `list_extend_value` words its non-iterable refusal with `format!`.
    // The raise stays the `PyError::type_error` constructor; there is no
    // `to_exc_object` conversion. Other OperationError constructors
    // (`error.py OperationError.setup`) stay the carrier.
    let (fused, materialise, ctors) = raise_path_calls("list_extend_value");
    assert_eq!(fused, 0, "a formatted message stays the carrier");
    assert!(
        ctors > 0,
        "the fixture must still raise through a constructor"
    );
    assert_eq!(materialise, 0, "no to_exc_object on a raise edge");
}

/// `list_extend_value` is `Ok(_) / Err(e) if pred(x) / Err(_)`. Drain fuse
/// treats the Err edge as the exception link and leaves the guard as
/// ordinary flow (`flowcontext.py` `FlowContext.guessexception`).
#[test]
fn list_extend_value_guarded_err_lowers() {
    let graph = lower_function(interp(), "pyre_interpreter::opcode_ops::list_extend_value")
        .unwrap_or_else(|e| panic!("lower list_extend_value: {e}"));
    assert_eq!(count_result_ctors(&graph), 0, "Result shells must be gone");
    let discs = graph
        .blocks
        .iter()
        .flat_map(|b| b.operations.iter())
        .filter(|op| {
            matches!(
                &op.kind,
                OpKind::FieldRead { field, .. }
                    if field.name == "__discriminant"
                        && field.owner_root.as_deref().is_some_and(|o| o.contains("Result"))
            )
        })
        .count();
    assert_eq!(discs, 0, "the Result match is fused away");
    let lastexc = graph
        .blocks
        .iter()
        .filter(|b| matches!(b.exitswitch, Some(ExitSwitch::LastException)))
        .count();
    assert!(lastexc >= 1, "the call site is a LastException diamond");
    let raises = graph
        .blocks
        .iter()
        .filter(|b| b.exits.iter().any(|l| l.target == graph.exceptblock))
        .count();
    assert!(
        raises >= 2,
        "guarded re-raise and the new raise both reach exceptblock, got {raises}"
    );
}

#[test]
fn list_append_underflow_keeps_its_unfused_materialisation() {
    // `opcode_list_append` raises through
    // `shared_opcode::stack_underflow_error`. That helper returns the
    // OperationError carrier; `pyopcode.py FOR_ITER` `e.match` reads
    // `e.w_type` and `handle_operation_error` is the sole
    // `normalize_exception`.
    assert_eq!(raise_path_calls("opcode_list_append"), (0, 0, 0));
}

/// Family C: the dual-gate slot on always-`Err` `__new__` wrappers is
/// the `result::Result<*mut PyObject,PyError>::Ok.__pos_0` extract, not the
/// returnblock inputarg.
/// The annotator never follows that arm (`links_followed`).  Indices
/// move when the wrapper changes crates, so the test looks for the
/// field rather than a frozen var number.
#[test]
fn wrap_new_always_err_ok_payload_is_result_fieldread() {
    for name in [
        // varargs `__new__`: wrap keeps the always-Err body
        "pyre_module::module::_hashlib::hash_state_class::__majit_wrap___new__",
        // arity-1 always-Err body moved into `__fastfunc___new__`
        "pyre_module::module::_ssl::ssl_session_methods::__fastfunc___new__",
    ] {
        let g =
            lower_function(optional_module(), name).unwrap_or_else(|e| panic!("lower {name}: {e}"));
        let field = g.blocks.iter().find_map(|block| {
            block.operations.iter().find_map(|op| match &op.kind {
                OpKind::FieldRead { field, .. }
                    if field.name == "__pos_0"
                        && field.owner_root.as_deref()
                            == Some("result::Result<*mut PyObject,PyError>::Ok") =>
                {
                    Some(field)
                }
                _ => None,
            })
        });
        assert!(
            field.is_some(),
            "{name}: family C slot must be the unfollowed Ok payload"
        );
    }
}

/// `finditem_str_named` / `load_attr_cached` / `store_attr_cached` each
/// collect a scoped Result call on the `if not we_are_jitted()`
/// interpreter arm.  The front folds `we_are_jitted()` to
/// `ConstBool(true)` and `fold_constant_exitswitch` clears that arm,
/// so the collected var has no producer; the live arm still lowers.
#[test]
fn finditem_str_named_and_attr_cached_lower() {
    let mut named = None;
    for name in [
        "pyre_interpreter::baseobjspace::finditem_str_named",
        "pyre_interpreter::eval::<Impl>::load_attr_cached",
        "pyre_interpreter::eval::<Impl>::store_attr_cached",
    ] {
        let graph = lower_function(interp(), name).unwrap_or_else(|err| panic!("{name}: {err}"));
        assert_eq!(
            count_result_ctors(&graph),
            0,
            "{name}: Result shells must be gone"
        );
        if name.ends_with("finditem_str_named") {
            named = Some(graph);
        }
    }
    let named = named.expect("finditem_str_named lowered");
    let leaves: Vec<String> = named
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter())
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => segments.last().cloned(),
            _ => None,
        })
        .collect();
    assert!(
        leaves.iter().any(|leaf| leaf == "finditem_str_generic"),
        "jitted-false arm is gone; the generic tail-forward stays: {leaves:?}"
    );
    assert!(
        leaves
            .iter()
            .all(|leaf| leaf != "finditem_str_shortcut_interp"),
        "we_are_jitted ConstBool(true) clears the interpreter shortcut: {leaves:?}"
    );
}
#[test]
fn a_payload_less_err_shell_of_an_inlined_callee_is_left_materialised() {
    // `from_utf8`'s `Err(Utf8Error)` is built field by field and consumed in
    // the body; it never reaches `returnblock`, so the callee rule skips it
    // like the other consumed intermediates.
    lower_function(
        interp(),
        "pyre_interpreter::baseobjspace::module_miss_error",
    )
    .expect("module_miss_error lowers under the carrier");
}

#[test]
fn jit_publish_residual_error_ref_raises_the_carrier() {
    // `jit_publish_residual_error_ref` is the residual-ABI spelling of
    // `rpyexc_raise` + `error_constant` (`exceptiontransform.py`
    // `transform_jump_to_except_block`). Looking inside it must close
    // on `exceptblock`, not residual-call the unpublished publisher.
    let graph = lower_function(
        interp(),
        "pyre_interpreter::runtime_ops::jit_publish_residual_error_ref",
    )
    .expect("jit_publish_residual_error_ref lowers");
    let calls_publisher = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .any(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if segments.last().is_some_and(|leaf| {
                    matches!(
                        leaf.as_str(),
                        "jit_publish_residual_error"
                            | "jit_publish_residual_error_ref"
                            | "jit_publish_exception"
                            | "publish_residual"
                    )
                })
            )
        });
    assert!(
        !calls_publisher,
        "publisher call must become a raise: {graph:#?}"
    );
    let to_exc = graph.blocks.iter().flat_map(|block| &block.operations).any(
        |op| matches!(&op.kind, OpKind::Call { target: CallTarget::FunctionPath { segments, .. }, .. } if segments.last().map(String::as_str) == Some("pyerror_to_exc_object")),
    );
    assert!(!to_exc, "a raise stays in the carrier domain: {graph:#?}");
    let to_exc_results: Vec<_> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if segments.last().map(String::as_str) == Some("pyerror_to_exc_object") => {
                op.result.clone()
            }
            _ => None,
        })
        .collect();
    let raise_evalues: Vec<_> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.exits)
        .filter(|link| link.target == graph.exceptblock)
        .filter_map(|link| link.args.get(1).and_then(LinkArg::as_variable).cloned())
        .collect();
    assert!(
        !raise_evalues.is_empty(),
        "the carrier must raise to exceptblock: {graph:#?}"
    );
    assert!(
        raise_evalues
            .iter()
            .all(|evalue| !to_exc_results.contains(evalue)),
        "exceptblock evalue stays the carrier: {graph:#?}"
    );
}

#[test]
fn jit_publish_residual_error_ref_raises_the_runtime_exception() {
    // `error.py OperationError` is raised as itself. `pyopcode.py FOR_ITER`
    // `e.match` reads `e.w_type`; `handle_operation_error` is the sole
    // `normalize_exception`. The residual publisher's argument is that
    // carrier (`exceptiontransform.py` `transform_jump_to_except_block`).
    let graph = lower_function_to_runtime_edges(
        interp(),
        "pyre_interpreter::runtime_ops::jit_publish_residual_error_ref",
    )
    .expect("jit_publish_residual_error_ref lowers to runtime edges");
    let to_exc = graph.blocks.iter().flat_map(|block| &block.operations).any(
        |op| matches!(&op.kind, OpKind::Call { target: CallTarget::FunctionPath { segments, .. }, .. } if segments.last().map(String::as_str) == Some("pyerror_to_exc_object")),
    );
    assert!(
        !to_exc,
        "carrier raise stays the OperationError: {graph:#?}"
    );
    let to_exc_results: Vec<_> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if segments.last().map(String::as_str) == Some("pyerror_to_exc_object") => {
                op.result.clone()
            }
            _ => None,
        })
        .collect();
    let raise_evalues: Vec<_> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.exits)
        .filter(|link| link.target == graph.exceptblock)
        .filter_map(|link| link.args.get(1).and_then(LinkArg::as_variable).cloned())
        .collect();
    assert!(
        !raise_evalues.is_empty(),
        "the carrier must raise to exceptblock: {graph:#?}"
    );
    assert!(
        raise_evalues
            .iter()
            .all(|evalue| !to_exc_results.contains(evalue)),
        "exceptblock evalue stays the carrier: {graph:#?}"
    );
    let from_exc = graph.blocks.iter().flat_map(|block| &block.operations).any(
        |op| matches!(&op.kind, OpKind::Call { target: CallTarget::FunctionPath { segments, .. }, .. } if segments.last().map(String::as_str) == Some("from_exc_object")),
    );
    let binds_caught_carrier = graph.blocks.iter().any(|block| {
        block.exits.iter().any(|link| {
            link.catches_all_exceptions()
                && link
                    .last_exc_value
                    .as_ref()
                    .and_then(LinkArg::as_variable)
                    .is_some_and(|caught| {
                        link.args
                            .iter()
                            .any(|arg| arg.as_variable() == Some(caught))
                    })
        })
    });
    assert!(
        from_exc || !binds_caught_carrier,
        "catch reconstruction still calls from_exc_object: {graph:#?}"
    );
}

#[test]
fn a_dont_look_inside_by_value_adt_return_declares_its_class() {
    let graph = lower_function(interp(), "pyre_interpreter::call::take_call_error")
        .expect("take_call_error lowers");
    assert_eq!(
        graph.return_class_root.as_deref(),
        Some("Option<PyError>"),
        "Option<PyError> is rustc's pointer niche (`PyError` wraps NonNull); \
         dont_look_inside seeds the nullable payload stamp, not the tagged \
         Option enum class. rclass.py InstanceRepr.convert_const(None) is \
         null_instance."
    );
}

#[test]
fn a_formatd_residual_declares_a_string_and_keeps_its_host_formatter_call() {
    for path in [
        "pyre_interpreter::display::jit_format_float_repr_rstr",
        "pyre_interpreter::typedef::jit_format_complex_component_repr_rstr",
    ] {
        let graph = lower_function(interp(), path).expect("formatd residual lowers");
        assert!(
            graph.return_is_str,
            "{path}: the `*mut Utf8Str` result is the `SomeString` a stub returns"
        );
        let calls_itself = graph
            .blocks
            .iter()
            .flat_map(|block| block.operations.iter())
            .any(|op| {
                matches!(
                    &op.kind,
                    OpKind::Call {
                        target: CallTarget::FunctionPath { segments, .. },
                        ..
                    } if segments.join("::") == path
                )
            });
        assert!(
            !calls_itself,
            "{path}: the wrapper must not be retargeted onto itself"
        );
    }
}

#[test]
fn result_map_of_some_builds_the_option_instead_of_a_fn_const() {
    let graph = lower_function(
        interp(),
        "pyre_interpreter::display::exception_kind_str_wtf8",
    )
    .expect("exception_kind_str_wtf8 lowers");
    let ops: Vec<&OpKind> = graph
        .blocks
        .iter()
        .flat_map(|b| &b.operations)
        .map(|op| &op.kind)
        .collect();
    let fn_consts: Vec<_> = ops
        .iter()
        .filter_map(|kind| match kind {
            OpKind::Call { target, .. } => majit_translate::model::fn_const_segments(target),
            _ => None,
        })
        .collect();
    assert!(
        fn_consts.iter().all(|segments| {
            segments.last().map(String::as_str) == Some("w_none")
                && segments.iter().any(|s| s == "noneobject")
        }),
        "`.map(Some)` leaves no Some function-item define: {fn_consts:?}"
    );
    assert_eq!(
        fn_consts.len(),
        3,
        "three `unwrap_or_else(w_none)` keep the function item, got {fn_consts:?}"
    );
    let unwrap_or_else_calls = ops
        .iter()
        .filter(|kind| match kind {
            OpKind::Call {
                target: CallTarget::Method { name, .. },
                ..
            } => name == "unwrap_or_else",
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => {
                segments.last().map(String::as_str) == Some("unwrap_or_else")
                    && segments.iter().any(|s| s == "option")
            }
            _ => false,
        })
        .count();
    assert_eq!(
        unwrap_or_else_calls, 3,
        "caller keeps three regular calls to the core unwrap_or_else body, got {unwrap_or_else_calls}"
    );
    assert!(
        !ops.iter().any(|kind| matches!(kind,
            OpKind::Call { target: CallTarget::Method { name, .. }, .. } if name == "map")),
        "`.map(Some)` leaves no residual Result::map"
    );
}

fn is_pyerror_handle_root(root: &str) -> bool {
    matches!(root.rsplit("::").next(), Some("PyError" | "PyErrorObject"))
}

/// `PyError(make_pyerror(...))` is one pointer word. Value typing keeps
/// the wrapper class (`tyref_transparent_inner_value_type` is None for a
/// transparent GC handle), so construction recasts through
/// `retag_error_carrier` rather than instantiate+setattr of `__pos_0`.
fn assert_pyerror_wrap_is_one_word(graph: &majit_translate::model::FunctionGraph, name: &str) {
    let mut pos0_writes = Vec::new();
    let mut ctor_owners = Vec::new();
    let mut handle_retags = Vec::new();
    for op in graph.blocks.iter().flat_map(|block| &block.operations) {
        match &op.kind {
            OpKind::FieldWrite { field, .. }
                if field.name == "__pos_0"
                    && field
                        .owner_root
                        .as_deref()
                        .is_some_and(is_pyerror_handle_root) =>
            {
                pos0_writes.push(field.owner_root.clone());
            }
            OpKind::Call {
                target:
                    CallTarget::SyntheticTransparentCtor {
                        name: ctor_name,
                        owner_path,
                        ..
                    },
                ..
            } if is_pyerror_handle_root(ctor_name)
                || owner_path
                    .iter()
                    .any(|segment| is_pyerror_handle_root(segment)) =>
            {
                ctor_owners.push(format!("{}::{ctor_name}", owner_path.join("::")));
            }
            kind => {
                if let Some(root) = cast_instance_root(kind)
                    && is_pyerror_handle_root(root)
                {
                    handle_retags.push(root.to_string());
                }
            }
        }
    }
    assert!(
        pos0_writes.is_empty(),
        "{name}: PyError construction must not setattr __pos_0: {pos0_writes:?}"
    );
    assert!(
        ctor_owners.is_empty(),
        "{name}: PyError construction must not instantiate the handle: {ctor_owners:?}"
    );
    assert!(
        !handle_retags.is_empty(),
        "{name}: PyError construction recasts the pointer onto the PyError carrier class, got {handle_retags:?}"
    );
}

#[test]
fn pyerror_new_is_one_word_retag() {
    let name = "pyre_interpreter::error::<Impl>::new";
    let graph = lower_function(interp(), name).expect("lower PyError::new");
    assert_pyerror_wrap_is_one_word(&graph, name);
}

fn assert_no_pyerror_pos0_write(graph: &majit_translate::model::FunctionGraph, name: &str) {
    let mut pos0_writes = Vec::new();
    for op in graph.blocks.iter().flat_map(|block| &block.operations) {
        if let OpKind::FieldWrite { field, .. } = &op.kind
            && field.name == "__pos_0"
            && field
                .owner_root
                .as_deref()
                .is_some_and(is_pyerror_handle_root)
        {
            pos0_writes.push(field.owner_root.clone());
        }
    }
    assert!(
        pos0_writes.is_empty(),
        "{name}: PyError payload store is an SSA rebind (`shadowstack.py` \
         `expand_pop_roots`), not setattr of __pos_0: {pos0_writes:?}"
    );
}

/// `PyError::reload` writes `self.0 = roots.get(slot)`. That is
/// `shadowstack.py expand_pop_roots` / `expand_one_pop_roots`
/// `gc_restore_root` of the GCREF local.
#[test]
fn pyerror_reload_does_not_setattr_pos0() {
    let name = "pyre_interpreter::error::<Impl>::reload";
    let graph = lower_function(interp(), name).expect("lower PyError::reload");
    assert_no_pyerror_pos0_write(&graph, name);
}

/// `PyError::normalize_exception` reloads the `&mut self` handle after
/// the GCREF-ABI body. After `shadow_stack_erase` identity-forwards the
/// reload, the leftover MutRef cell store is the erased
/// `shadowstack.py` `expand_pop_roots` restore of a cell-held handle
/// and is replayed on the Err edge so the wrapper lowers.
#[test]
fn pyerror_normalize_exception_lowers_across_handle_reload_cleanup() {
    let name = "pyre_interpreter::error::<Impl>::normalize_exception";
    let graph = lower_function(interp(), name).expect("lower PyError::normalize_exception");
    assert!(
        graph_is_look_inside(&graph),
        "{name}: expected a real look-inside graph, jit_look_inside={:?} hints={:?}",
        graph.func.jit_look_inside,
        graph.hints
    );
    assert!(
        graph.blocks.iter().any(|block| block
            .exits
            .iter()
            .any(|link| link.target == graph.exceptblock)),
        "{name}: expected an exceptional edge"
    );
    assert!(
        graph.blocks.iter().any(|block| block
            .exits
            .iter()
            .any(|link| link.target == graph.returnblock)),
        "{name}: expected a normal return edge"
    );
    let shells: Vec<_> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::SyntheticTransparentCtor { name, .. },
                ..
            } if name == "Ok" || name == "Err" => Some(name.clone()),
            _ => None,
        })
        .collect();
    assert!(
        shells.is_empty(),
        "{name}: Result Ok/Err shells must be rewritten, got {shells:?}"
    );
    assert_no_pyerror_pos0_write(&graph, name);
    let cell_args: Vec<bool> = graph
        .block(graph.startblock)
        .operations
        .iter()
        .filter_map(|op| match &op.kind {
            OpKind::Input {
                ty,
                class_root,
                param: Some(_),
                ..
            } if !matches!(ty, ValueType::Void) => Some(
                class_root
                    .as_deref()
                    .is_some_and(|root| root.starts_with("MutRef<")),
            ),
            _ => None,
        })
        .collect();
    assert_eq!(
        cell_args,
        vec![true, false],
        "{name}: MutRef self then space, got {cell_args:?}"
    );
}

fn graph_is_look_inside(graph: &majit_translate::model::FunctionGraph) -> bool {
    graph.func.jit_look_inside != Some(false)
        && !graph.hints.iter().any(|hint| hint == "dont_look_inside")
        && !graph.blocks.is_empty()
}

fn is_lookup_exceptiontable_leaf(leaf: &str) -> bool {
    leaf == "w_code_lookup_exceptiontable"
}

fn is_normalize_exception_leaf(leaf: &str) -> bool {
    matches!(
        leaf,
        "normalize_exception"
            | "pyerror_normalize_exception"
            | "operation_error_normalize_exception"
    )
}

fn block_succs(graph: &majit_translate::model::FunctionGraph) -> Vec<Vec<usize>> {
    let mut succs = vec![Vec::new(); graph.blocks.len()];
    for (src, block) in graph.blocks.iter().enumerate() {
        for link in &block.exits {
            succs[src].push(link.target.0);
        }
    }
    succs
}

fn first_block_with_leaf(
    graph: &majit_translate::model::FunctionGraph,
    pred: impl Fn(&str) -> bool,
) -> Option<usize> {
    graph.blocks.iter().position(|block| {
        block.operations.iter().any(
            |op| matches!(&op.kind, OpKind::Call { target, .. } if pred(&call_target_leaf(target))),
        )
    })
}

fn graph_reachable(graph: &majit_translate::model::FunctionGraph, from: usize, to: usize) -> bool {
    if from == to {
        return true;
    }
    let succs = block_succs(graph);
    let mut stack = vec![from];
    let mut visited = HashSet::new();
    while let Some(bi) = stack.pop() {
        if !visited.insert(bi) {
            continue;
        }
        if bi == to {
            return true;
        }
        stack.extend(succs.get(bi).into_iter().flatten().copied());
    }
    false
}

fn path_reaches_return_without_normalize(graph: &majit_translate::model::FunctionGraph) -> bool {
    let start = graph.startblock.0;
    let returnblock = graph.returnblock.0;
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); graph.blocks.len()];
    for (src, block) in graph.blocks.iter().enumerate() {
        for link in &block.exits {
            succs[src].push(link.target.0);
        }
    }
    let mut stack = vec![(start, false)];
    let mut visited: HashSet<(usize, bool)> = HashSet::new();
    while let Some((bi, mut normalize_seen)) = stack.pop() {
        if !visited.insert((bi, normalize_seen)) {
            continue;
        }
        let Some(block) = graph.blocks.get(bi) else {
            continue;
        };
        for op in &block.operations {
            let OpKind::Call { target, .. } = &op.kind else {
                continue;
            };
            if is_normalize_exception_leaf(&call_target_leaf(target)) {
                normalize_seen = true;
            }
        }
        if bi == returnblock && !normalize_seen {
            return true;
        }
        for &succ in &succs[bi] {
            stack.push((succ, normalize_seen));
        }
    }
    false
}

fn graph_has_call_leaf(graph: &majit_translate::model::FunctionGraph, want: &str) -> bool {
    graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| {
            matches!(&op.kind, OpKind::Call { target, .. } if call_target_leaf(target) == want)
        })
    })
}

fn count_call_leaves(graph: &majit_translate::model::FunctionGraph, want: &str) -> usize {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter(|op| {
            matches!(&op.kind, OpKind::Call { target, .. } if call_target_leaf(target) == want)
        })
        .count()
}

/// Inlined `reload` / `pin` in `handle_generator_error` used to
/// `SetfieldGc` `error::PyError.__pos_0` onto the carrier after
/// `new_with_vtable` stamped `PYERROR_TYPE`.
#[test]
fn handle_generator_error_does_not_setattr_pyerror_pos0() {
    for name in [
        "pyre_interpreter::eval::handle_generator_error",
        "pyre_interpreter::eval::handle_bytecode_record_context",
        "pyre_interpreter::eval::handle_operation_error_unwind",
    ] {
        let graph = lower_function(interp(), name).expect("lower handler");
        assert_no_pyerror_pos0_write(&graph, name);
        assert!(
            graph_is_look_inside(&graph),
            "{name}: expected a real look-inside graph, jit_look_inside={:?} hints={:?}",
            graph.func.jit_look_inside,
            graph.hints
        );
    }
}

#[test]
fn operation_error_unwind_is_look_inside_and_looks_up_before_normalize() {
    let name = "pyre_interpreter::eval::handle_operation_error_unwind";
    let graph = lower_function(interp(), name).expect("lower handle_operation_error_unwind");
    assert!(
        graph_is_look_inside(&graph),
        "{name}: expected a real look-inside graph, jit_look_inside={:?} hints={:?}",
        graph.func.jit_look_inside,
        graph.hints
    );
    assert!(
        graph_has_call_leaf(&graph, "w_code_lookup_exceptiontable"),
        "{name}: expected a w_code_lookup_exceptiontable call"
    );
    assert!(
        graph.blocks.iter().any(|block| {
            block.operations.iter().any(|op| {
                matches!(
                    &op.kind,
                    OpKind::Call { target, .. }
                        if is_normalize_exception_leaf(&call_target_leaf(target))
                )
            })
        }),
        "{name}: expected a normalize_exception call in the found-handler arm"
    );
    // `last_instr < 0` and the lookup call merge before the `if let Some`
    // switch, so a CFG walk from start over-approximates a path to normalize
    // that never called lookup. Closest checkable form: lookup reaches the
    // found-handler `dropvaluesuntil`, that reaches normalize, and the
    // no-handler `set_frame_finished_execution` arm never reaches normalize.
    let lookup_bi =
        first_block_with_leaf(&graph, is_lookup_exceptiontable_leaf).expect("lookup block");
    let drop_bi = first_block_with_leaf(&graph, |leaf| leaf == "dropvaluesuntil")
        .expect("found-handler dropvaluesuntil");
    let norm_bi =
        first_block_with_leaf(&graph, is_normalize_exception_leaf).expect("normalize block");
    let finished_bi = first_block_with_leaf(&graph, |leaf| leaf == "set_frame_finished_execution")
        .expect("no-handler set_frame_finished_execution");
    assert!(
        graph_reachable(&graph, lookup_bi, drop_bi),
        "{name}: w_code_lookup_exceptiontable must reach dropvaluesuntil"
    );
    assert!(
        graph_reachable(&graph, drop_bi, norm_bi),
        "{name}: dropvaluesuntil (Some handler arm) must reach normalize_exception"
    );
    assert!(
        !graph_reachable(&graph, finished_bi, norm_bi),
        "{name}: no-handler set_frame_finished_execution must not reach normalize_exception"
    );
    assert!(
        path_reaches_return_without_normalize(&graph),
        "{name}: the no-handler-to-return path must not call normalize_exception"
    );
}

#[test]
fn handle_bytecode_record_context_calls_operationerror_without_materialising() {
    let name = "pyre_interpreter::eval::handle_bytecode_record_context";
    let graph = lower_function(interp(), name).expect("lower handle_bytecode_record_context");
    assert_eq!(
        count_call_leaves(&graph, "record_context"),
        1,
        "{name}: expected exactly one record_context call leaf"
    );
    for forbidden in ["to_exc_object", "pyerror_to_exc_object", "exc_cell_w_value"] {
        assert_eq!(
            count_call_leaves(&graph, forbidden),
            0,
            "{name}: must not call {forbidden}"
        );
    }
}

/// `Option<PyError>` is the handle word with a null niche, so `Some.0` of it
/// is that word (`resolve_place` reads it as identity). Writing `*err` back
/// after `err.reload` through `match &mut operr { Some(err) => .. }` must
/// rebind the word, not store into `__pos_0` of the tagged `Option` shell:
/// on the handle word that offset is `PyErrorObject.ob_header.w_class`.
#[test]
fn eval_frame_plain_with_resume_does_not_setattr_niche_option_pos0() {
    let name = "pyre_interpreter::eval::eval_frame_plain_with_resume";
    let graph = lower_function(interp(), name).expect("lower eval_frame_plain_with_resume");
    let mut pos0_writes = Vec::new();
    for op in graph.blocks.iter().flat_map(|block| &block.operations) {
        if let OpKind::FieldWrite { field, .. } = &op.kind
            && field.name == "__pos_0"
            && field
                .owner_root
                .as_deref()
                .is_some_and(|root| root.starts_with("option::Option<PyError>"))
        {
            pos0_writes.push(field.owner_root.clone());
        }
    }
    assert!(
        pos0_writes.is_empty(),
        "{name}: a niche Option<PyError> payload store is an SSA rebind, \
         not setattr of __pos_0: {pos0_writes:?}"
    );
}

#[test]
fn pyerror_attribute_error_delegates_without_handle_ctor() {
    let name = "pyre_interpreter::error::<Impl>::attribute_error";
    let graph = lower_function(interp(), name).expect("lower PyError::attribute_error");
    assert!(
        graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .any(|op| matches!(
                &op.kind,
                OpKind::Call { target: CallTarget::FunctionPath { segments, .. }, .. }
                    if segments.ends_with(&["PyError".into(), "new".into()])
            )),
        "{name} delegates to PyError::new"
    );
    for op in graph.blocks.iter().flat_map(|block| &block.operations) {
        match &op.kind {
            OpKind::FieldWrite { field, .. }
                if field.name == "__pos_0"
                    && field
                        .owner_root
                        .as_deref()
                        .is_some_and(is_pyerror_handle_root) =>
            {
                panic!("{name}: PyError construction must not setattr __pos_0");
            }
            OpKind::Call {
                target:
                    CallTarget::SyntheticTransparentCtor {
                        name: ctor_name,
                        owner_path,
                        ..
                    },
                ..
            } if is_pyerror_handle_root(ctor_name)
                || owner_path
                    .iter()
                    .any(|segment| is_pyerror_handle_root(segment)) =>
            {
                panic!("{name}: PyError construction must not instantiate the handle");
            }
            _ => {}
        }
    }
}

/// `ll_math.py ll_math_sqrt` raises `ValueError("math domain error")` in
/// the raising block. The raise stays that carrier constructor; there is
/// no `to_exc_object` conversion to fuse.
#[test]
fn ll_math_sqrt_fuses_literal_domain_error() {
    let name = "pyre_interpreter::objspace::descroperation::ll_math_sqrt";
    let (fused, materialise, ctors) = raise_path_calls(name);
    let graph = lower_function_to_runtime_edges(interp(), name).expect("lower");
    let leftover: Vec<String> = graph
        .blocks
        .iter()
        .flat_map(|b| b.operations.iter())
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if segments.last().map(String::as_str) == Some("pyerror_to_exc_object") => {
                Some(segments.join("::"))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        fused, 0,
        "{name}: literal domain error stays the carrier (fused={fused})"
    );
    assert!(ctors > 0, "{name}: the domain-error constructor remains");
    assert_eq!(materialise, 0, "{name}: no to_exc_object on a raise edge");
    assert!(
        leftover.is_empty(),
        "{name}: raise stays the carrier: {leftover:?}"
    );
}

fn call_path_leaf(op: &OpKind) -> Option<(String, String)> {
    match op {
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            ..
        } => {
            let path = segments.join("::");
            let leaf = segments.last().cloned().unwrap_or_default();
            let unspecialized = leaf
                .split("__spec_")
                .next()
                .unwrap_or(leaf.as_str())
                .to_string();
            Some((path, unspecialized))
        }
        _ => None,
    }
}

fn leftover_symbolic_oefmt_helpers(graph: &majit_translate::model::FunctionGraph) -> Vec<String> {
    graph
        .blocks
        .iter()
        .flat_map(|b| b.operations.iter())
        .filter_map(|op| {
            let (path, unspecialized) = call_path_leaf(&op.kind)?;
            let hits = matches!(
                unspecialized.as_str(),
                "make_pyerror"
                    | "value_error"
                    | "oefmt"
                    | "oefmt_single_t"
                    | "oefmt_single_s"
                    | "push_roots"
                    | "kind_of_canonical_exc_class"
                    | "FMT_PTR"
                    | "FMT_LEN"
                    | "decompose_valuefmt"
                    | "prebuilt_str_storage"
            ) || (unspecialized == "from" && path.contains("String"))
                || (unspecialized == "as_ptr" && path.contains("str"))
                || (unspecialized == "len" && path.contains("core::str"));
            hits.then_some(path)
        })
        .collect()
}

/// `math1`'s `except ValueError: raise oefmt(..., "%s", repr)` is looked
/// inside (`error.py oefmt` / `OpErrFmt.__init__`). `String::from`,
/// `make_pyerror`, and `oefmt_single_t` (`push_roots` / `str::as_ptr` /
/// `kind_of_canonical_exc_class`) are symbolic fnaddrs; any one after
/// `ll_math_sqrt`'s domain residual refuses the `__majit_wrap_math_sqrt`
/// descent (`summarize_body_blockers_with` `blocker_after_effect`).
#[test]
fn sqrt_translate_ll_error_has_no_string_from_or_make_pyerror() {
    let name = "sqrt_translate_ll_error";
    let graph = lower_function(optional_module(), name).expect("lower");
    let leftover = leftover_symbolic_oefmt_helpers(&graph);
    assert!(
        leftover.is_empty(),
        "{name}: OpErrFmt.__init__ must not leave oefmt_single_t / push_roots / str::as_ptr: {leftover:?}"
    );
}

/// `oefmt_one` is `get_operrcls2.OpErrFmt.__init__`: malloc + setfield.
/// Walking `oefmt_single_t` after `formatd` is the `push_roots` blocker
/// that residualises `math.sqrt` as `CallMayForceR`.
#[test]
fn oefmt_one_is_operrfmt_init_without_oefmt_single_t() {
    let name = "oefmt_one";
    let graph = lower_function(interp(), name).expect("lower");
    let leftover = leftover_symbolic_oefmt_helpers(&graph);
    assert!(
        leftover.is_empty(),
        "{name}: must tail-call make_pyerror_deferred_t, not oefmt_single_t: {leftover:?}"
    );
}

fn return_producer<'a>(
    graph: &'a majit_translate::model::FunctionGraph,
    var: &majit_translate::flowspace::model::Variable,
) -> Option<&'a OpKind> {
    let mut current = var.clone();
    let mut seen = Vec::new();
    loop {
        if seen.iter().any(|found| found == &current) {
            return None;
        }
        seen.push(current.clone());
        if let Some(kind) = graph.blocks.iter().find_map(|block| {
            block
                .operations
                .iter()
                .find_map(|op| (op.result.as_ref() == Some(&current)).then_some(&op.kind))
        }) {
            match kind {
                OpKind::UnaryOp { op, operand, .. } if op == "same_as" => {
                    current = operand.clone();
                }
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    args,
                    ..
                } if segments.last().map(String::as_str) == Some("__cast_instance_intrinsic") => {
                    let Some(src) = args.first().and_then(LinkArg::as_variable) else {
                        return Some(kind);
                    };
                    current = src.clone();
                }
                other => return Some(other),
            }
            continue;
        }
        // A frame-exit cleanup block rebinds the returned word onto its
        // inputarg. One predecessor passing one value is that word.
        let src = single_inputarg_source(graph, &current)?;
        current = src;
    }
}

/// The value a single predecessor passes into `var` when `var` is an inputarg
/// of exactly one block. A merge, a missing link arg, or a second binding is
/// not one producer.
fn single_inputarg_source(
    graph: &majit_translate::model::FunctionGraph,
    var: &majit_translate::flowspace::model::Variable,
) -> Option<majit_translate::flowspace::model::Variable> {
    let mut source = None;
    for (bi, block) in graph.blocks.iter().enumerate() {
        let Some(pos) = block.inputargs.iter().position(|input| input == var) else {
            continue;
        };
        if source.is_some() {
            return None;
        }
        let mut incoming = Vec::new();
        for pred in &graph.blocks {
            for link in &pred.exits {
                if link.target.0 == bi {
                    incoming.push(link);
                }
            }
        }
        let [link] = incoming.as_slice() else {
            return None;
        };
        let src = link.args.get(pos)?.as_variable()?.clone();
        source = Some(src);
    }
    source
}

/// `space.index_w` returns the `Some` payload of `Option<Result<i64, PyError>>`.
/// That shell is `Ref`; the scalar callee must forward `Ok`'s `i64` instead.
/// `lower_function` does not stamp `FUNC.RESULT` (registration does), so this
/// asserts the CFG return, not `return_type`.
#[test]
fn space_index_w_returns_ok_i64() {
    use majit_translate::model::{LinkArg, ValueType};
    let g = lower_function(interp(), "pyre_interpreter::builtins::space_index_w")
        .unwrap_or_else(|e| panic!("lower: {e}"));
    let mut ok_returns = 0usize;
    for block in &g.blocks {
        for link in &block.exits {
            if link.target != g.returnblock {
                continue;
            }
            assert_eq!(link.args.len(), 1, "scalar return has one arg");
            let LinkArg::Value(var) = &link.args[0] else {
                panic!("return arg is a value");
            };
            let Some(OpKind::FieldRead { field, ty, .. }) = return_producer(&g, var) else {
                panic!("return {var:?} is not a field read");
            };
            let owner = field.owner_root.as_deref().unwrap_or("");
            assert_eq!(field.name, "__pos_0", "owner {owner}");
            assert!(
                owner.ends_with("::Ok") && owner.contains("Result<i64,PyError>"),
                "return owner {owner}"
            );
            assert!(
                !owner.ends_with("::Some"),
                "Option shell still reaches returnblock: {owner}"
            );
            assert_eq!(ty, &ValueType::Int, "Ok payload ty {ty:?}");
            ok_returns += 1;
        }
    }
    assert_eq!(
        ok_returns, 1,
        "joined as_index_value successes return Ok's i64"
    );
}

/// `getindex_w_index` is `space_index(index)?` followed by a `match` on
/// `with_roots!(index => int_w(w_index))`. Restore hops sit between the
/// rebuilt shells and the discriminant; collapsing them forwards `int_w`'s
/// `i64` to the Ok arm, so the function return is that call. The `?` on
/// `space_index` is an exception exit of that call (`shadow_stack_erase`
/// takes the `with_roots!` bracket out, so the callee raises instead of
/// returning a Result shell). Reminting it to `i64` would make the CFG
/// return `void` while `FUNC.RESULT` is `i` (`func_result_kind`,
/// `history.getkind`). The two `int_w` `Err` arms raise the
/// `error.py OperationError` carrier.
#[test]
fn getindex_w_index_from_residual_raises() {
    use majit_translate::model::{LinkArg, ValueType};
    let path = "pyre_interpreter::baseobjspace::getindex_w_index";
    let g =
        lower_function_to_runtime_edges(interp(), path).unwrap_or_else(|e| panic!("lower: {e}"));
    let mut reachable = vec![false; g.blocks.len()];
    let mut stack = vec![g.startblock.0];
    while let Some(block) = stack.pop() {
        if block >= reachable.len() || reachable[block] {
            continue;
        }
        reachable[block] = true;
        for link in &g.blocks[block].exits {
            stack.push(link.target.0);
        }
    }
    let mut ok_returns = 0usize;
    let mut exc_materialisers = 0usize;
    let mut space_index_raises = false;
    for (bi, block) in g.blocks.iter().enumerate() {
        if !reachable[bi] {
            continue;
        }
        let space_index_here = block.operations.iter().any(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if segments.last().map(String::as_str) == Some("space_index")
            )
        });
        for op in &block.operations {
            if let OpKind::Call { target, .. } = &op.kind {
                match target {
                    CallTarget::Method { name, .. } if name == "from_residual" => {
                        panic!("reachable from_residual still returns a value");
                    }
                    CallTarget::FunctionPath { segments, .. }
                        if segments.last().map(String::as_str) == Some("pyerror_to_exc_object") =>
                    {
                        exc_materialisers += 1;
                    }
                    _ => {}
                }
            }
        }
        for link in &block.exits {
            if space_index_here && link.target == g.exceptblock {
                space_index_raises = true;
            }
            if link.target != g.returnblock {
                continue;
            }
            assert_eq!(link.args.len(), 1, "scalar return has one arg");
            let LinkArg::Value(var) = &link.args[0] else {
                panic!("return arg is a value");
            };
            match return_producer(&g, var) {
                Some(OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    result_ty,
                    ..
                }) if segments.last().map(String::as_str) == Some("int_w") => {
                    assert_eq!(*result_ty, ValueType::Int, "int_w result_ty {result_ty:?}");
                }
                other => panic!("return {var:?} is not int_w's i64: {other:?}"),
            }
            ok_returns += 1;
        }
    }
    assert_eq!(ok_returns, 1, "{path}");
    assert!(
        space_index_raises,
        "space_index ? is an exception exit of that call"
    );
    assert_eq!(
        exc_materialisers, 0,
        "int_w Err arms raise the OperationError carrier"
    );
    let mut raised_overflow_rewrite = false;
    let mut raised_except_link = false;
    for (bi, block) in g.blocks.iter().enumerate() {
        if !reachable[bi] {
            continue;
        }
        for op in &block.operations {
            let OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } = &op.kind
            else {
                continue;
            };
            if segments.last().map(String::as_str) == Some("new")
                && segments.iter().any(|s| s == "PyError")
            {
                raised_overflow_rewrite = true;
            }
            if segments.last().map(String::as_str) == Some("from_exc_object") {
                raised_except_link = true;
            }
        }
        for link in &block.exits {
            if link.target == g.exceptblock && link.last_exc_value.is_some() {
                raised_except_link = true;
            }
        }
    }
    assert!(
        raised_overflow_rewrite,
        "OverflowError arm raises PyError::new"
    );
    assert!(
        raised_except_link,
        "an int_w Err arm raises the LastException payload"
    );
}

/// After remint, the unique return-edge of `getindex_w_index` already
/// carries `int_w`'s `i64`. `exceptiontransform.py` `transform_completely`
/// puts that `T` on the returnblock inputarg as well (`call.py`
/// `getcalldescr` needs RESULT == FUNC.RESULT).
#[test]
fn getindex_w_index_returnblock_is_the_int_payload() {
    use majit_translate::model::{ConcreteType, FunctionGraph, LinkArg};
    let path = "pyre_interpreter::baseobjspace::getindex_w_index";
    let graph = lower_function(interp(), path).unwrap_or_else(|e| panic!("lower: {e}"));
    let return_slot = &graph.blocks[graph.returnblock.0].inputargs[0];
    assert_eq!(
        FunctionGraph::concretetype_of(return_slot),
        ConcreteType::Signed,
        "returnblock inputarg is the int payload, not the Result shell"
    );
    let mut return_edges = 0usize;
    for block in &graph.blocks {
        for link in &block.exits {
            if link.target != graph.returnblock {
                continue;
            }
            return_edges += 1;
            assert_eq!(link.args.len(), 1, "scalar return has one arg");
            let LinkArg::Value(var) = &link.args[0] else {
                panic!("return arg is a value");
            };
            assert_eq!(
                FunctionGraph::concretetype_of(var),
                ConcreteType::Signed,
                "link into returnblock carries the int payload"
            );
        }
    }
    assert_eq!(return_edges, 1, "{path} has one return edge");
}

/// `eval_loop` uses `decode_instruction_forward(code, pc)?`. The callee's
/// error is `BytecodeCorruption` and the function returns `PyError` through
/// `impl From<BytecodeCorruption> for PyError`. `FromResidual::from_residual`
/// is `Err(From::from(e))`, so the raised carrier is that `from` result.
/// `error.py OperationError` is raised as itself; `pyopcode.py FOR_ITER`
/// `e.match` / `handle_operation_error` normalize later.
#[test]
fn eval_loop_converts_bytecode_corruption_before_raising() {
    use majit_translate::model::LinkArg;
    let path = "pyre_interpreter::eval::eval_loop";
    let g =
        lower_function_to_runtime_edges(interp(), path).unwrap_or_else(|e| panic!("lower: {e}"));
    let mut reachable = vec![false; g.blocks.len()];
    let mut stack = vec![g.startblock.0];
    while let Some(block) = stack.pop() {
        if block >= reachable.len() || reachable[block] {
            continue;
        }
        reachable[block] = true;
        for link in &g.blocks[block].exits {
            stack.push(link.target.0);
        }
    }
    let mut converted = false;
    let mut saw_corruption = false;
    for (bi, block) in g.blocks.iter().enumerate() {
        if !reachable[bi] {
            continue;
        }
        for op in &block.operations {
            if matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::Method { name, .. },
                    ..
                } if name == "from_residual"
            ) {
                panic!("reachable from_residual still returns a value at block {bi}");
            }
            if matches!(
                &op.kind,
                OpKind::FieldRead { field, .. }
                    if field.owner_root.as_deref().is_some_and(|owner| {
                        owner.contains("BytecodeCorruption")
                    })
            ) {
                saw_corruption = true;
            }
            let OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                args,
                ..
            } = &op.kind
            else {
                continue;
            };
            if segments.last().map(String::as_str) == Some("pyerror_to_exc_object") {
                let Some(arg) = args.first().and_then(LinkArg::as_variable) else {
                    continue;
                };
                if let Some(OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                }) = return_producer(&g, arg)
                    && segments.last().map(String::as_str) == Some("from")
                    && segments.iter().any(|seg| seg == "PyError")
                {
                    panic!("{path}: BytecodeCorruption From::from must raise the carrier");
                }
                continue;
            }
            if segments.last().map(String::as_str) != Some("from")
                || !segments.iter().any(|seg| seg == "PyError")
                || !segments
                    .iter()
                    .any(|seg| seg.starts_with("<impl ") && seg.ends_with('>'))
            {
                continue;
            }
            assert!(
                !args.is_empty(),
                "BytecodeCorruption is a named empty class; From::from receives the instance"
            );
            converted = true;
        }
    }
    assert!(
        saw_corruption,
        "{path}: the residual owner must name BytecodeCorruption"
    );
    assert!(
        converted,
        "{path}: BytecodeCorruption from_residual must raise From::from"
    );
}

/// `encode_ascii` is `Result<Vec<u8>, PyError>`. The residual stub must
/// project the Ok payload as a byte list, not a classdef-less `ref`
/// that `List ∪ Instance` cannot merge at `encode_object`'s return.
#[test]
fn encode_ascii_residual_returns_a_byte_list() {
    let g = lower_function(interp(), "pyre_interpreter::codec_engine::encode_ascii")
        .expect("encode_ascii lowers");
    let root = g.return_container_root.as_deref().unwrap_or("");
    assert!(
        root.contains("Vec<u8>") || root.contains("[u8]"),
        "encode_ascii Result<Vec<u8>> stub must be a byte list, got {root:?}"
    );
}

/// `interp_sre.py FLAG_NAMES` is a prebuilt list. The NamedConst
/// `SRE_FLAG_NAMES: [&str; 9]` must fold to `__const_str_array`, not a
/// residual accessor Call the registry cannot bind.
#[test]
fn sre_flag_names_folds_to_a_str_list() {
    let g = lower_function(
        interp(),
        "pyre_interpreter::module::_sre::interp_sre::sre_pattern_flag_tail",
    )
    .expect("sre_pattern_flag_tail lowers");
    let mut residual = 0usize;
    let mut tables = Vec::new();
    for op in g.blocks.iter().flat_map(|block| &block.operations) {
        let OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            ..
        } = &op.kind
        else {
            continue;
        };
        if segments.last().map(String::as_str) == Some("SRE_FLAG_NAMES") {
            residual += 1;
        }
        if segments.first().map(String::as_str) == Some("__const_str_array") {
            tables.push(segments.clone());
        }
    }
    assert_eq!(
        residual, 0,
        "sre_pattern_flag_tail left an SRE_FLAG_NAMES accessor"
    );
    assert!(
        tables.iter().any(|segments| {
            segments.len() == 10 && segments[1] == "re.TEMPLATE" && segments[9] == "re.ASCII"
        }),
        "sre_pattern_flag_tail must bake FLAG_NAMES, got {tables:?}"
    );
}

/// `flag_items.join("|")` is `<[String]>::join`. The front rewrites it
/// to `sep.join(items)` (`unaryop.py` `method_join`).
#[test]
fn sre_pattern_flag_tail_slice_join_lowers_to_str_join() {
    let g = lower_function(
        interp(),
        "pyre_interpreter::module::_sre::interp_sre::sre_pattern_flag_tail",
    )
    .expect("sre_pattern_flag_tail lowers");
    let mut residual = 0usize;
    let mut method_join = 0usize;
    for op in g.blocks.iter().flat_map(|block| &block.operations) {
        match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => {
                let n = segments.len();
                if n >= 3
                    && segments[n - 3] == "slice"
                    && segments[n - 2] == "<Impl>"
                    && segments[n - 1] == "join"
                {
                    residual += 1;
                }
            }
            OpKind::Call {
                target:
                    CallTarget::Method {
                        name,
                        receiver_root,
                        ..
                    },
                ..
            } if name == "join" && receiver_root.as_deref() == Some("str") => {
                method_join += 1;
            }
            _ => {}
        }
    }
    assert_eq!(
        residual, 0,
        "sre_pattern_flag_tail left alloc::slice::<Impl>::join"
    );
    assert!(
        method_join >= 1,
        "sre_pattern_flag_tail must emit str.join, got {method_join}"
    );
}

/// `sre_match_repr_str` pins `m` then calls `m.get()`. The pin word is
/// an integer, so `get` is a FunDecl call, not `CallTarget::Method`.
#[test]
fn sre_match_repr_str_rooted_object_get_is_direct_call() {
    let g = lower_function(
        interp(),
        "pyre_interpreter::module::_sre::interp_sre::sre_match_repr_str",
    )
    .expect("sre_match_repr_str lowers");
    let mut method_get = 0usize;
    let mut fun_get = 0usize;
    for op in g.blocks.iter().flat_map(|block| &block.operations) {
        match &op.kind {
            OpKind::Call {
                target: CallTarget::Method { name, .. },
                ..
            } if name == "get" => {
                method_get += 1;
            }
            OpKind::Call {
                target:
                    CallTarget::FunctionPath {
                        segments,
                        fun_decl_id,
                        ..
                    },
                ..
            } if segments.last().map(String::as_str) == Some("get") && fun_decl_id.is_some() => {
                fun_get += 1;
            }
            _ => {}
        }
    }
    assert_eq!(
        method_get, 0,
        "sre_match_repr_str left CallTarget::Method get"
    );
    assert!(
        fun_get >= 1,
        "sre_match_repr_str must call get as a FunDecl, got {fun_get}"
    );
}

fn leftover_ok_or_else(graph: &majit_translate::model::FunctionGraph) -> usize {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::Method { name, .. },
                ..
            } if name == "ok_or_else" => true,
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if segments.last().map(String::as_str) == Some("ok_or_else") => true,
            _ => false,
        })
        .count()
}

fn assert_no_ok_or_else(graph: &majit_translate::model::FunctionGraph, name: &str) {
    assert_eq!(
        leftover_ok_or_else(graph),
        0,
        "{name} left a foreign Option::ok_or_else call"
    );
}

/// Tail-return `opt.ok_or_else(|| E)`: the residual Method is gone.
#[test]
fn lookup_dunder_import_ok_or_else_is_lowered() {
    let graph =
        lower_function(interp(), "lookup_dunder_import").expect("lookup_dunder_import lowers");
    assert_no_ok_or_else(&graph, "lookup_dunder_import");
}

/// Tail-return `opt.ok_or_else(named_fn)`: the function-item callable is a
/// direct `Call(FunctionPath)`, not a residual Method.
#[test]
fn try_new_buffer_ok_or_else_is_lowered() {
    let graph = lower_function(interp(), "try_new_buffer").expect("try_new_buffer lowers");
    assert_no_ok_or_else(&graph, "try_new_buffer");
}

/// `args.first().copied().ok_or_else(...)?` gateway: the foreign combinator
/// is gone even when the `?` diamond is not the private from_residual shape
/// the fused try-site requires.
#[test]
fn iobase_writelines_ok_or_else_is_lowered() {
    let graph = lower_function(interp(), "iobase_writelines").expect("iobase_writelines lowers");
    assert_no_ok_or_else(&graph, "iobase_writelines");
}

/// Tail-return niche `Option<&mut W_MMap>::ok_or_else`.
#[test]
fn mmap_this_ok_or_else_is_lowered() {
    let graph = lower_function(optional_module(), "mmap_this").expect("mmap_this lowers");
    assert_no_ok_or_else(&graph, "mmap_this");
}

/// Tail-return `queue_pop_front(...).ok_or_else(empty_error)`.
#[test]
fn simplequeue_get_ok_or_else_is_lowered() {
    let graph =
        lower_function(optional_module(), "simplequeue_get").expect("simplequeue_get lowers");
    assert_no_ok_or_else(&graph, "simplequeue_get");
}

/// `checked_add(1).ok_or(MemoryError)?`: the error value is already built,
/// and the `?` consumes the rebuilt shell on the exception edge.
#[test]
fn str2charp_ok_or_is_lowered() {
    let graph = lower_function(load_llbc(RLIB_LLBC), "str2charp").expect("str2charp lowers");
    let residual = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .any(|op| {
            matches!(
                &op.kind,
                majit_translate::model::OpKind::Call {
                    target: majit_translate::model::CallTarget::Method { name, .. },
                    ..
                } if name == "ok_or"
            )
        });
    assert!(!residual, "ok_or stays a call; graph={}", graph.dump());
}

/// `opt.ok_or_else(|| E).and_then(...)` — the Result is a combinator
/// consumer, not a `?` diamond.
#[test]
fn create_new_dict_ok_or_else_is_lowered() {
    let graph = lower_function(interp(), "create_new_dict").expect("create_new_dict lowers");
    assert_no_ok_or_else(&graph, "create_new_dict");
}

fn producer_op<'a>(
    graph: &'a majit_translate::model::FunctionGraph,
    var: &majit_translate::flowspace::model::Variable,
) -> Option<&'a majit_translate::model::SpaceOperation> {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .find(|op| op.result.as_ref() == Some(var))
}

fn value_type_is_payload(ty: &majit_translate::model::ValueType) -> bool {
    use majit_translate::model::ValueType;
    match ty {
        ValueType::Str | ValueType::StringBuilder => true,
        ValueType::Ref(Some(s)) => {
            s.contains("PyObject") || s.contains("string::String") || s.contains("&str")
        }
        _ => false,
    }
}

/// A merged continue whose one predecessor is a payload (PyObject / Str)
/// and another is unit `ConstNone` is the census `X ∪ Void` shape
/// (`annrpython.py` `follow_link`; `rnone.py` `NoneRepr` is only None).
fn payload_phi_joined_with_constnone(graph: &majit_translate::model::FunctionGraph) -> Vec<String> {
    use majit_translate::model::{LinkArg, OpKind};
    let mut hits = Vec::new();
    for (bi, block) in graph.blocks.iter().enumerate() {
        let mut preds = Vec::new();
        for src in &graph.blocks {
            for link in &src.exits {
                if link.target.0 == bi {
                    preds.push(link);
                }
            }
        }
        if preds.len() < 2 {
            continue;
        }
        for slot in 0..block.inputargs.len() {
            let mut saw_constnone = false;
            let mut saw_payload = false;
            for link in &preds {
                let Some(arg) = link.args.get(slot) else {
                    continue;
                };
                let LinkArg::Value(v) = arg else {
                    continue;
                };
                let Some(op) = producer_op(graph, v) else {
                    continue;
                };
                match &op.kind {
                    OpKind::ConstNone => saw_constnone = true,
                    OpKind::Call { result_ty, .. } | OpKind::IndirectCall { result_ty, .. }
                        if value_type_is_payload(result_ty) =>
                    {
                        saw_payload = true;
                    }
                    OpKind::FieldRead { ty, .. } if value_type_is_payload(ty) => {
                        saw_payload = true;
                    }
                    _ => {}
                }
            }
            if saw_constnone && saw_payload {
                hits.push(format!("bb{bi} slot{slot}"));
            }
        }
    }
    hits
}

fn assert_no_payload_constnone_phi(graph: &majit_translate::model::FunctionGraph, name: &str) {
    let hits = payload_phi_joined_with_constnone(graph);
    assert!(
        hits.is_empty(),
        "{name} merged a payload with ConstNone: {hits:?}"
    );
}

/// `Some(f) => f(..)` fn-pointer `Result<PyObjectRef, PyError>` merged with
/// the named `unpackiterable_portal` call. The hook is `Call(__dyn_call)`.
#[test]
fn unpack_portal_runner_dyn_call_return_carries_payload() {
    let graph =
        lower_function(interp(), "unpack_portal_runner").expect("unpack_portal_runner lowers");
    assert_no_payload_constnone_phi(&graph, "unpack_portal_runner");
    let rb = graph.returnblock.0;
    assert!(
        !graph.blocks[rb].inputargs.is_empty(),
        "unpack_portal_runner returnblock is void"
    );
}

/// `ExecutionContext::enter` stores `f_backref` / `topframeref` as field
/// operations. Source translation erases `gc_store_write_barrier`; a
/// residual `try_gc_write_barrier`, `bh_probe_note_gc_store`, or
/// `pin_frame_across_topframeref_barrier` would allocate the callee frame.
#[test]
fn executioncontext_enter_has_no_frame_forcing_barrier_calls() {
    let graph = lower_function(
        interp(),
        "pyre_interpreter::executioncontext::<Impl>::enter",
    )
    .expect("lower ExecutionContext::enter");
    for leaf in [
        "try_gc_write_barrier",
        "gc_store_write_barrier",
        "bh_probe_note_gc_store",
        "pin_frame_across_topframeref_barrier",
    ] {
        assert_eq!(
            count_call_leaves(&graph, leaf),
            0,
            "enter must not call {leaf}"
        );
    }
}

/// Tail-return `opt.ok_or_else(err_fn)` as FunctionPath
/// `core::option::<Impl>::ok_or_else`.
#[test]
fn simplequeue_get_ok_or_else_return_carries_payload() {
    let graph =
        lower_function(optional_module(), "simplequeue_get").expect("simplequeue_get lowers");
    assert_no_ok_or_else(&graph, "simplequeue_get");
    assert_no_payload_constnone_phi(&graph, "simplequeue_get");
}

#[test]
fn get_attr_ok_or_else_return_carries_payload() {
    let graph = lower_function(optional_module(), "get_attr").expect("get_attr lowers");
    assert_no_ok_or_else(&graph, "get_attr");
    assert_no_payload_constnone_phi(&graph, "get_attr");
}

/// `args.get(1).copied().ok_or_else(...)?` in `struct::iter_unpack`: Regular
/// FunctionPath `core::option::<Impl>::ok_or_else` consumed by `?`. The
/// try-site rewrite fuses it (`exceptiontransform.py` `transform_completely`);
/// a leftover `from_residual` getattr / `ControlFlow` Break is the
/// annotate-skip that dual-recording the combinator used to leave.
#[test]
fn iter_unpack_ok_or_else_try_is_lowered() {
    let graph = lower_function(
        interp(),
        "pyre_interpreter::module::struct::<Impl>::iter_unpack",
    )
    .expect("iter_unpack lowers");
    assert_no_ok_or_else(&graph, "iter_unpack");
    assert_no_from_residual_break(&graph, "iter_unpack");
    assert_no_payload_constnone_phi(&graph, "iter_unpack");
}

fn leftover_from_residual_break(graph: &majit_translate::model::FunctionGraph) -> Vec<String> {
    let mut reachable = vec![false; graph.blocks.len()];
    let mut stack = vec![graph.startblock.0];
    while let Some(block) = stack.pop() {
        if block >= reachable.len() || reachable[block] {
            continue;
        }
        reachable[block] = true;
        for link in &graph.blocks[block].exits {
            stack.push(link.target.0);
        }
    }
    let mut hits = Vec::new();
    for (bi, block) in graph.blocks.iter().enumerate() {
        if !reachable[bi] {
            continue;
        }
        for op in &block.operations {
            match &op.kind {
                OpKind::Call {
                    target: CallTarget::Method { name, .. },
                    ..
                } if name == "from_residual" => {
                    hits.push(format!("bb{bi} Call Method from_residual"));
                }
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if segments.last().map(String::as_str) == Some("from_residual") => {
                    hits.push(format!("bb{bi} Call FunctionPath from_residual"));
                }
                OpKind::Call {
                    target:
                        CallTarget::SyntheticTransparentCtor {
                            name, owner_path, ..
                        },
                    ..
                } if name == "Break"
                    && owner_path.iter().any(|seg| seg.contains("ControlFlow")) =>
                {
                    hits.push(format!("bb{bi} ControlFlow Break ctor"));
                }
                OpKind::FieldRead { field, .. } if field.name == "from_residual" => {
                    hits.push(format!("bb{bi} getattr from_residual"));
                }
                _ => {}
            }
        }
    }
    hits
}

fn assert_no_from_residual_break(graph: &majit_translate::model::FunctionGraph, name: &str) {
    let hits = leftover_from_residual_break(graph);
    assert!(
        hits.is_empty(),
        "{name} left from_residual / ControlFlow Break: {hits:?}"
    );
}

/// `str_utf8_w(x)?` `Result<&str>` joined with an `Option<&str>` Some arm.
#[test]
fn reconfigure_encoding_join_carries_str() {
    let graph = lower_function(interp(), "reconfigure").expect("reconfigure lowers");
    assert_no_payload_constnone_phi(&graph, "reconfigure");
    let has_str_utf8 = graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    result_ty: majit_translate::model::ValueType::Str,
                    ..
                } if segments.last().map(String::as_str) == Some("str_utf8_w")
            )
        })
    });
    assert!(has_str_utf8, "reconfigure lost reminted str_utf8_w");
}

fn path_from_graph_name(name: &str) -> CallPath {
    CallPath::from_segments(name.split("::").filter(|s| !s.is_empty()))
}

fn call_leaf(target: &CallTarget) -> String {
    match target {
        CallTarget::FunctionPath { segments, .. } => segments.last().cloned().unwrap_or_default(),
        CallTarget::Method { name, .. } => name.clone(),
        other => format!("{other:?}"),
    }
}

fn graph_summarize(graph: &majit_translate::model::FunctionGraph) -> String {
    let except_exits = graph
        .blocks
        .iter()
        .flat_map(|block| block.exits.iter())
        .filter(|link| link.target == graph.exceptblock)
        .count();
    let mut lines = vec![format!(
        "name={} return_type={:?} hints={:?} cannot_raise={} canraise={} except_exits={}",
        graph.name,
        graph.return_type,
        graph.hints,
        graph.func.cannot_raise_assertion,
        graph.func.canraise,
        except_exits,
    )];
    for block in &graph.blocks {
        let switch = match &block.exitswitch {
            Some(ExitSwitch::LastException) => " LastException".to_string(),
            Some(other) => format!(" {other:?}"),
            None => String::new(),
        };
        for op in &block.operations {
            if let OpKind::Call { target, .. } = &op.kind {
                lines.push(format!(
                    "  b{} call {}{switch}",
                    block.id.0,
                    call_leaf(target),
                ));
            }
        }
    }
    lines.join("\n")
}

fn extraeffect_of(
    cc: &CallControl,
    graph: &majit_translate::model::FunctionGraph,
    arg_types: Vec<Type>,
    result_type: Type,
) -> Result<ExtraEffect, String> {
    let path = path_from_graph_name(&graph.name);
    let target = CallTarget::from_call_path(&path);
    let op = SpaceOperation {
        result: None,
        kind: OpKind::Call {
            target,
            args: majit_translate::model::call_args(
                arg_types
                    .iter()
                    .map(|_| majit_translate::flowspace::model::Variable::default()),
            ),
            result_ty: majit_translate::model::ValueType::Int,
        },
    };
    let mut cache = AnalysisCache::default();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        cc.getcalldescr(
            &op,
            arg_types,
            result_type,
            OopSpecIndex::None,
            None,
            &mut cache,
            None,
            None,
        )
    }));
    match result {
        Ok(descr) => Ok(descr.extra_info.extraeffect),
        Err(payload) => {
            let msg = payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_string()))
                .unwrap_or_else(|| "getcalldescr panicked".to_string());
            Err(msg)
        }
    }
}

fn dump_insn_text(line: &str) -> &str {
    let text = line.trim();
    text.split_once(char::is_whitespace)
        .map(|(_, rest)| rest.trim())
        .unwrap_or(text)
}

/// True when some `catch_exception L` target residual-calls and `ref_return`s
/// without rebuilding a Result shell (`switch` on `__discriminant`).
fn catch_arm_ref_returns_residual(dump: &str) -> bool {
    let mut labels: std::collections::BTreeMap<String, String> = std::collections::BTreeMap::new();
    let mut current: Option<String> = None;
    let mut buf = String::new();
    let flush = |current: &mut Option<String>,
                 buf: &mut String,
                 labels: &mut std::collections::BTreeMap<String, String>| {
        if let Some(name) = current.take() {
            labels.insert(name, std::mem::take(buf));
        }
    };
    for line in dump.lines() {
        let text = dump_insn_text(line);
        if text == "---" {
            flush(&mut current, &mut buf, &mut labels);
            continue;
        }
        if let Some(name) = text.strip_suffix(':')
            && name.starts_with('L')
            && name[1..].chars().all(|c| c.is_ascii_digit())
        {
            flush(&mut current, &mut buf, &mut labels);
            current = Some(name.to_string());
            continue;
        }
        if current.is_some() {
            buf.push_str(text);
            buf.push('\n');
        }
    }
    flush(&mut current, &mut buf, &mut labels);
    dump.lines()
        .filter_map(|line| {
            dump_insn_text(line)
                .strip_prefix("catch_exception ")
                .map(str::trim)
        })
        .any(|target| {
            let Some(body) = labels.get(target) else {
                return false;
            };
            (body.contains("residual_call") || body.contains("pow_ovf2long"))
                && body.contains("ref_return")
                && !body.contains("switch")
                && !body.contains("reraise")
        })
}

fn jitcode_dump_of(
    cc: &mut CallControl,
    graph: &majit_translate::model::FunctionGraph,
) -> Result<String, String> {
    let path = path_from_graph_name(&graph.name);
    let jitcode = std::sync::Arc::new(JitCode::new(graph.name.clone()));
    let mut codewriter = CodeWriter::new();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        codewriter.transform_graph_to_jitcode(
            graph,
            &path,
            cc,
            &GraphTransformConfig::default(),
            &jitcode,
            false,
            0,
        );
    }));
    match result {
        Ok(()) => Ok(jitcode.dump()),
        Err(payload) => {
            let msg = payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_string()))
                .unwrap_or_else(|| "transform_graph_to_jitcode panicked".to_string());
            Err(msg)
        }
    }
}

/// `int_pow` must lower `match int_pow_nomod { Ok => w_int_new, Err => pow_ovf2long }`
/// to descr_pow's `try: _pow except OverflowError: return _pow_ovf2long`.
/// The look_inside_iff trampoline residual is the raise channel of that try
/// (`ovfcheck` / `Result::Err`), so its calldescr is CanRaise and a
/// `catch_exception` targets the ovf2long arm.
#[test]
fn int_pow_trampoline_residual_is_canraise_with_catch_to_ovf2long() {
    let llbc = interp();
    let names = [
        "int_pow",
        "int_pow_nomod",
        "int_pow_nomod_trampoline",
        "_orig_int_pow_nomod",
        "__majit_call_target_int_pow_nomod",
        "__majit_call_target_int_pow_nomod_trampoline",
        "pow_ovf2long",
    ];
    let mut graphs = Vec::new();
    for name in names {
        match lower_function(llbc, name) {
            Ok(graph) => {
                eprintln!("=== graph {name} ===\n{}", graph_summarize(&graph));
                graphs.push((name, graph));
            }
            Err(err) => eprintln!("=== graph {name} MISSING: {err:?} ==="),
        }
    }

    let mut cc = CallControl::new();
    cc.set_struct_fields(with_shared_lowering(llbc, |ctx| {
        ctx.struct_field_registry()
    }));
    for (_, graph) in &graphs {
        cc.register_function_graph(path_from_graph_name(&graph.name), graph.clone());
    }

    let two_ints = vec![Type::Int, Type::Int];
    let two_refs = vec![Type::Ref, Type::Ref];
    for (name, graph) in &graphs {
        let (args, result) = if *name == "int_pow" {
            (two_refs.clone(), Type::Ref)
        } else if *name == "pow_ovf2long" {
            (two_ints.clone(), Type::Ref)
        } else {
            (two_ints.clone(), Type::Int)
        };
        match extraeffect_of(&cc, graph, args, result) {
            Ok(ee) => eprintln!("extraeffect {name} = {ee:?}"),
            Err(err) => eprintln!("extraeffect {name} FAIL: {err}"),
        }
    }

    let int_pow = graphs
        .iter()
        .find(|(name, _)| *name == "int_pow")
        .map(|(_, g)| g)
        .expect("int_pow lowers");
    let nomod_call = int_pow.blocks.iter().find(|block| {
        block.operations.iter().any(|op| {
            matches!(
                &op.kind,
                OpKind::Call { target, .. }
                    if call_leaf(target).contains("int_pow_nomod")
            )
        })
    });
    if let Some(block) = nomod_call {
        assert!(
            matches!(block.exitswitch, Some(ExitSwitch::LastException)),
            "int_pow's int_pow_nomod call must be LastException (descr_pow try/except); \
             switch={:?} dump=\n{}",
            block.exitswitch,
            int_pow.dump()
        );
        let follow_call = |start: usize| -> String {
            let mut id = start;
            for _ in 0..int_pow.blocks.len() {
                let body = &int_pow.blocks[id];
                for op in &body.operations {
                    if let OpKind::Call { target, .. } = &op.kind {
                        return call_leaf(target);
                    }
                }
                match body.exits.as_slice() {
                    [link] if body.exitswitch.is_none() => id = link.target.0,
                    _ => break,
                }
            }
            format!("no-call-in-b{id}")
        };
        let exc = block
            .exits
            .iter()
            .find(|link| link.last_exception.is_some())
            .unwrap_or_else(|| panic!("nomod call has an exception exit: {}", int_pow.dump()));
        let exc_leaf = follow_call(exc.target.0);
        assert!(
            exc_leaf.contains("pow_ovf2long"),
            "exception edge must skip the Result match and reach pow_ovf2long, got {exc_leaf}: {}",
            int_pow.dump()
        );
        let ok = block
            .exits
            .iter()
            .find(|link| link.last_exception.is_none())
            .unwrap_or_else(|| panic!("nomod call has a normal exit: {}", int_pow.dump()));
        let ok_leaf = follow_call(ok.target.0);
        assert!(
            ok_leaf.contains("w_int_new"),
            "normal edge must skip the Result match and reach w_int_new, got {ok_leaf}: {}",
            int_pow.dump()
        );
    } else {
        panic!(
            "int_pow does not call int_pow_nomod; dump=\n{}",
            int_pow.dump()
        );
    }

    let trampoline_adapter = graphs
        .iter()
        .find(|(name, _)| *name == "__majit_call_target_int_pow_nomod_trampoline")
        .map(|(_, g)| g);
    if let Some(adapter) = trampoline_adapter {
        let ee = extraeffect_of(&cc, adapter, two_ints, Type::Int)
            .unwrap_or_else(|err| panic!("adapter getcalldescr: {err}"));
        assert!(
            ee > ExtraEffect::CannotRaise,
            "int_pow_nomod_trampoline adapter extraeffect must be CanRaise \
             (Result::Err is its raise channel), got {ee:?}"
        );
    }

    let mut int_pow_runtime = int_pow.clone();
    majit_translate::codewriter::error_carrier_edges::lower_error_carrier_edges(
        &mut int_pow_runtime,
        &majit_translate::OwnedErrorCarrierSpec::own(ERROR_CARRIER),
    );
    let mut dump_cc = CallControl::new();
    dump_cc.set_struct_fields(with_shared_lowering(llbc, |ctx| {
        ctx.struct_field_registry()
    }));
    for (name, graph) in &graphs {
        if *name == "int_pow" {
            dump_cc.register_function_graph(
                path_from_graph_name(&int_pow_runtime.name),
                int_pow_runtime.clone(),
            );
        } else {
            dump_cc.register_function_graph(path_from_graph_name(&graph.name), graph.clone());
        }
    }
    match jitcode_dump_of(&mut dump_cc, &int_pow_runtime) {
        Ok(dump) => {
            eprintln!("=== int_pow jitcode ===\n{dump}");
            assert!(
                dump.contains("catch_exception"),
                "int_pow jitcode must catch the nomod overflow into pow_ovf2long: {dump}"
            );
            assert!(
                catch_arm_ref_returns_residual(&dump),
                "int_pow catch arm must residual-call the ovf2long recovery and ref_return \
                 (descr_pow except OverflowError: return _pow_ovf2long), got {dump}"
            );
        }
        Err(err) => panic!("int_pow jitcode FAIL: {err}"),
    }
    if let Some((_, wrapper)) = graphs.iter().find(|(name, _)| *name == "int_pow_nomod") {
        match jitcode_dump_of(&mut dump_cc, wrapper) {
            Ok(dump) => eprintln!("=== int_pow_nomod jitcode ===\n{dump}"),
            Err(err) => eprintln!("int_pow_nomod jitcode FAIL: {err}"),
        }
    }
    if let Some((_, trampoline)) = graphs
        .iter()
        .find(|(name, _)| *name == "int_pow_nomod_trampoline")
    {
        match jitcode_dump_of(&mut dump_cc, trampoline) {
            Ok(dump) => eprintln!("=== int_pow_nomod_trampoline jitcode ===\n{dump}"),
            Err(err) => eprintln!("int_pow_nomod_trampoline jitcode FAIL: {err}"),
        }
    }
}
/// RecursionDepthGuard Drop is a residual Call on every `?` / return
/// (`FinallyBlock.handle`). Projecting `Ok(Wtf8Buf)` through that
/// forwarding block must keep the payload `Str`, not classless `Ref(None)`.
#[test]
fn base_exception_str_wtf8_annotates_after_user_drop() {
    let graph = lower_function(
        interp(),
        "pyre_interpreter::display::base_exception_str_wtf8",
    )
    .expect("lower base_exception_str_wtf8");
    majit_translate::translator::rtyper::legacy_annotator::annotate(&graph);
}

/// `with_roots!(descr, obj, w_name, value => set(descr, obj, value))` is a
/// `pin_roots(&[descr, obj, w_name, value])` run. Charon spells the Unsize as
/// `Rvalue::Cast`; `RootBracketPlan` must still answer the restore so the
/// receiver local is not residual-swapped with the value (`flowspace`
/// `Constant` / `gctransform` `pin_src`).
#[test]
fn object_setattr_erases_with_roots_pin_run() {
    let path = "pyre_interpreter::baseobjspace::object_setattr";
    let llbc = interp();
    let fd = llbc
        .iter_fun_decls()
        .find(|fd| fd.item_meta.name_path() == path)
        .unwrap_or_else(|| panic!("{path} present in the shipped LLBC"));
    let body = fd
        .unstructured()
        .unwrap_or_else(|| panic!("{path} has an unstructured body"));
    let (erased, graph) = with_quiet_dependencies(llbc, |context| {
        let root_stack_state = RootStackState::new(llbc);
        (
            erased_root_bracket_guards(context, fd, &body, &root_stack_state),
            lower_fun_decl_with_static_addrs(context, fd, carrier_addrs()),
        )
    });
    assert!(
        erased.contains(&38),
        "{path}: first with_roots!(descr, obj, w_name, value => set(descr, obj, value)) \
         (local 38) not erased; erased={erased:?}"
    );
    // Later brackets (`is_true` of `__abstractmethods__`, descriptor
    // lookup) may still residualize: those callees can pin. Lowering
    // the body must succeed once the first
    // `with_roots!(descr, obj, w_name, value => set(descr, obj, value))` is
    // answered from SSA.
    let graph = graph.unwrap_or_else(|e| panic!("lower {path}: {e}"));
    let mut promoted = Vec::new();
    for block in &graph.blocks {
        for op in &block.operations {
            let OpKind::Call { target, .. } = &op.kind else {
                continue;
            };
            let dump = match target {
                CallTarget::FunctionPath { segments, .. } => segments.join("::"),
                CallTarget::Method {
                    name,
                    resolved_path,
                    ..
                } => {
                    format!("{name} path={resolved_path:?}")
                }
                other => format!("{other:?}"),
            };
            if dump.contains("promoted_const") {
                promoted.push(dump);
            }
        }
    }
    if !promoted.is_empty() {
        use majit_charon_reader::ullbc::{CallFunc, CallKind, FunId, StmtKind, TermKind};
        let mut dump = format!("residual promoted_const: {}\n", promoted.join("\n"));
        dump.push_str("--- object_setattr calls to promoted_const ---\n");
        for (bb_idx, bb) in body.body().iter().enumerate() {
            let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc) else {
                continue;
            };
            let callee = match &call.func {
                CallFunc::Regular(reg) => match &reg.kind {
                    CallKind::Fun(FunId::Regular { id }) => {
                        let path = llbc
                            .fn_by_id(*id)
                            .map(|f| f.item_meta.name_path())
                            .unwrap_or_else(|| format!("fun#{id}"));
                        let promoted = llbc.fn_by_id(*id).is_some_and(|f| {
                            f.item_meta.name.last().is_some_and(|seg| {
                                matches!(
                                    seg,
                                    majit_charon_reader::ullbc::NameSeg::Builtin { kind, .. }
                                        if kind == "PromotedConst"
                                )
                            })
                        });
                        format!("{path} id={id} promoted={promoted} kind={:?}", reg.kind)
                    }
                    other => format!("kind={other:?}"),
                },
                other => format!("func={other:?}"),
            };
            if callee.contains("promoted_const") || callee.contains("PromotedConst") {
                dump.push_str(&format!("bb{bb_idx} {callee} nargs={}\n", call.args.len()));
            }
        }
        for fd in llbc.iter_fun_decls() {
            let p = fd.item_meta.name_path();
            if !(p.contains("object_setattr") && p.contains("promoted_const")) {
                continue;
            }
            dump.push_str(&format!("--- {p} ---\n"));
            let Some(body) = fd.unstructured() else {
                dump.push_str("no body\n");
                continue;
            };
            for (bb_idx, bb) in body.body().iter().enumerate() {
                for (si, stmt) in bb.statements.iter().enumerate() {
                    let kind = match stmt.stmt_kind_ref() {
                        Ok(
                            StmtKind::StorageLive(_)
                            | StmtKind::StorageDead(_)
                            | StmtKind::Borrowck(_),
                        ) => {
                            continue;
                        }
                        Ok(other) => format!("{other:?}"),
                        Err(_) => format!("unparsed {}", stmt.kind_value()),
                    };
                    dump.push_str(&format!(
                        "bb{bb_idx}.{si} {}\n",
                        kind.chars().take(400).collect::<String>()
                    ));
                }
                match bb.term_ref(llbc) {
                    Ok(TermKind::Call {
                        call,
                        target,
                        on_unwind,
                    }) => {
                        dump.push_str(&format!(
                            "bb{bb_idx} CALL nargs={} target={target} unwind={on_unwind} dest={:?}\n",
                            call.args.len(),
                            call.dest.kind
                        ));
                    }
                    Ok(other) => dump.push_str(&format!(
                        "bb{bb_idx} TERM {}\n",
                        format!("{other:?}").chars().take(300).collect::<String>()
                    )),
                    Err(_) => dump.push_str(&format!(
                        "bb{bb_idx} TERM-raw {}\n",
                        bb.terminator.kind_value()
                    )),
                }
            }
            dump.push_str(&format!(
                "term_kind_value={} const_meta={:?}\n",
                body.body()[0].terminator.kind_value(),
                {
                    let mut found = None;
                    for stmt in &body.body()[0].statements {
                        if let Ok(StmtKind::Assign(
                            _,
                            majit_charon_reader::ullbc::Rvalue::Use(
                                majit_charon_reader::ullbc::Operand::Const(v),
                                _,
                            ),
                        )) = stmt.stmt_kind_ref()
                        {
                            found = Some(format!(
                                "literal={:?} kind={:?}",
                                llbc.const_expr_literal(v)
                                    .map(|l| format!("{l}").chars().take(240).collect::<String>()),
                                llbc.const_expr_kind(v)
                                    .map(|k| format!("{k}").chars().take(240).collect::<String>()),
                            ));
                        }
                    }
                    found
                }
            ));
        }
        panic!("{path}: {dump}");
    }
    let mut method_pin_roots = Vec::new();
    for block in &graph.blocks {
        for op in &block.operations {
            let OpKind::Call { target, args, .. } = &op.kind else {
                continue;
            };
            let dump = match target {
                CallTarget::FunctionPath { segments, .. } => segments.join("::"),
                CallTarget::Method {
                    name,
                    resolved_path,
                    ..
                } => format!("{name} path={resolved_path:?}"),
                other => format!("{other:?}"),
            };
            if dump.contains("RootScope") && dump.contains("pin_roots") {
                method_pin_roots.push(format!("{dump} nargs={}", args.len()));
            }
        }
    }
    assert!(
        method_pin_roots.is_empty(),
        "{path}: method pin_roots must retarget to free pin_roots:\n{}",
        method_pin_roots.join("\n")
    );
    let mut leftover_pin_roots = 0usize;
    for block in &graph.blocks {
        for op in &block.operations {
            let OpKind::Call { target, args, .. } = &op.kind else {
                continue;
            };
            let CallTarget::FunctionPath { segments, .. } = target else {
                continue;
            };
            if segments.last().map(String::as_str) != Some("pin_roots") {
                continue;
            }
            leftover_pin_roots += 1;
            assert_eq!(
                segments.as_slice(),
                ["pyre_object", "gc_roots", "pin_roots"],
                "{path}: leftover pin_roots must be the free helper: {}",
                segments.join("::")
            );
            assert_eq!(
                args.len(),
                1,
                "{path}: free pin_roots is one GcArray word, got {}",
                args.len()
            );
        }
    }
    let transformed = transform_graph(&graph, &GraphTransformConfig::default()).graph;
    let mut array_news = Vec::new();
    for block in &transformed.blocks {
        for op in &block.operations {
            if let OpKind::NewArrayClear { array_type_id, .. } = &op.kind {
                array_news.push(array_type_id.clone());
            }
        }
    }
    // A body whose every bracket is erased keeps no `pin_roots` and so no
    // array; only a leftover pin carries one.
    assert!(
        leftover_pin_roots == 0
            || array_news.iter().any(|id| {
                id.as_deref() == Some(majit_translate::front::mir::OBJECT_REF_GCARRAY_TYPE_ID)
            }),
        "{path}: with_roots array must become NewArrayClear of object GcArray, got {array_news:?}"
    );
}

/// The `get_and_call_function` slow tail publishes then normalizes. Method
/// `RootScope::publish` is two Ref words; the bound helper is the 3-word
/// pair ABI. The front retargets it to free `publish_roots` over the
/// length-prefixed GcArray (`rlist.py` `GcArray(OBJECTPTR)`), the same
/// split `pin_roots` already takes. The descriptor-bracket erasure may
/// then drop the call; no method-shaped publish survives either way.
#[test]
fn get_and_call_function_publish_retargets_to_publish_roots() {
    let path = "pyre_interpreter::baseobjspace::get_and_call_function_slow";
    let llbc = interp();
    let fd = fun_decl_for_name(llbc, path).unwrap_or_else(|| panic!("{path} in the shipped LLBC"));
    let graph = with_quiet_dependencies(llbc, |context| {
        lower_fun_decl_with_static_addrs(context, fd, carrier_addrs())
    })
    .unwrap_or_else(|e| panic!("lower {path}: {e}"));
    let mut method_publish = Vec::new();
    for block in &graph.blocks {
        for op in &block.operations {
            let OpKind::Call { target, args, .. } = &op.kind else {
                continue;
            };
            let dump = match target {
                CallTarget::FunctionPath { segments, .. } => segments.join("::"),
                CallTarget::Method {
                    name,
                    resolved_path,
                    ..
                } => format!("{name} path={resolved_path:?}"),
                other => format!("{other:?}"),
            };
            if dump.contains("RootScope") && dump.contains("publish") {
                method_publish.push(format!("{dump} nargs={}", args.len()));
            }
            if let CallTarget::FunctionPath { segments, .. } = target
                && segments.last().map(String::as_str) == Some("publish_roots")
            {
                assert_eq!(
                    segments.as_slice(),
                    ["pyre_object", "gc_roots", "publish_roots"],
                    "{path}: leftover publish_roots must be the free helper: {}",
                    segments.join("::")
                );
                assert_eq!(
                    args.len(),
                    1,
                    "{path}: free publish_roots is one GcArray word, got {}",
                    args.len()
                );
            }
        }
    }
    assert!(
        method_publish.is_empty(),
        "{path}: method publish must retarget to free publish_roots:\n{}",
        method_publish.join("\n")
    );
}

/// `call_valuestack` does `args.reverse()`
/// on `Vec<PyObjectRef>`. rustc inlines that to `<[T]>::reverse`; the
/// FunDecl is opaque, so the front must retarget it to `ll_vec_reverse_*`
/// (`rlist.py ll_reverse`).
#[test]
fn call_valuestack_reverse_is_ll_vec_reverse() {
    check_vec_reverse_helper("pyre_interpreter::baseobjspace::call_valuestack");
}

/// `argument_factory` does `args.extend_from_slice(_arguments)` on
/// `&[PyObjectRef]`. The slice is a GcArray, not a pair; expand to
/// `(items, length)` and retarget to `ll_vec_extend_from_slice_r`
/// (`rlist.py ll_extend` / `rrustvec.rs` `VecOp::ExtendFromSlice`).
#[test]
fn argument_factory_extend_from_slice_is_ll_vec_extend() {
    let path = "pyre_interpreter::pyframe::<Impl>::argument_factory";
    let graph = lower_function(interp(), path).unwrap_or_else(|e| panic!("lower {path}: {e}"));
    let mut leftover = Vec::new();
    let mut helpers = Vec::new();
    for block in &graph.blocks {
        for op in &block.operations {
            let OpKind::Call { target, args, .. } = &op.kind else {
                continue;
            };
            match target {
                CallTarget::FunctionPath { segments, .. }
                    if segments.last().map(String::as_str) == Some("extend_from_slice") =>
                {
                    leftover.push(format!("{} nargs={}", segments.join("::"), args.len()));
                }
                CallTarget::FunctionPath { segments, .. }
                    if segments
                        .last()
                        .is_some_and(|leaf| leaf.starts_with("ll_vec_extend")) =>
                {
                    helpers.push((segments.join("::"), args.len()));
                }
                _ => {}
            }
        }
    }
    assert!(
        leftover.is_empty(),
        "{path}: extend_from_slice must retarget to ll_vec_extend_*:\n{}",
        leftover.join("\n")
    );
    // Object-slice `extend_from_slice` is `rlist.py ll_extend` with `l2`
    // the GcArray word (`VecOp::Extend`, two args). A pair-spliced `&[T]`
    // is `VecOp::ExtendFromSlice` (three args).
    assert!(
        helpers.iter().any(|(name, n)| {
            (name.ends_with("ll_vec_extend_r") && *n == 2)
                || (name.ends_with("ll_vec_extend_from_slice_r") && *n == 3)
        }),
        "{path}: expected ll_vec_extend_r/2 or ll_vec_extend_from_slice_r/3, got {helpers:?}"
    );
}

fn check_vec_reverse_helper(path: &str) {
    let graph = lower_function(interp(), path).unwrap_or_else(|e| panic!("lower {path}: {e}"));
    let mut calls = Vec::new();
    for block in &graph.blocks {
        for op in &block.operations {
            let OpKind::Call { target, args, .. } = &op.kind else {
                continue;
            };
            calls.push(match target {
                CallTarget::FunctionPath {
                    segments,
                    fun_decl_id,
                    ..
                } => format!(
                    "FunctionPath {} nargs={} fun_decl_id={fun_decl_id:?}",
                    segments.join("::"),
                    args.len()
                ),
                CallTarget::Method {
                    name,
                    receiver_root,
                    resolved_path,
                    fun_decl_id,
                    ..
                } => format!(
                    "Method {name} root={receiver_root:?} path={resolved_path:?} nargs={} fun_decl_id={fun_decl_id:?}",
                    args.len()
                ),
                other => format!("{other:?} nargs={}", args.len()),
            });
        }
    }
    let dump = calls.join("\n");
    assert!(
        !dump.contains("core::slice::<Impl>::reverse"),
        "{path}: slice reverse must not residualize:\n{dump}"
    );
    assert!(
        dump.contains("ll_vec_reverse"),
        "{path}: expected ll_vec_reverse helper:\n{dump}"
    );
}

/// `get_and_call_function_0_other` passes `&[]` into `call_function_impl_result`.
/// That slice is the length-prefixed object GcArray (`rlist.py` `GcArray(OBJECTPTR)`);
/// `do_fixed_newlist_clear` allocates it with `new_array_clear(0)`.
#[test]
fn an_empty_object_slice_is_a_cleared_object_gcarray() {
    let path = "pyre_interpreter::baseobjspace::get_and_call_function_0_other";
    let graph = lower_function(interp(), path).unwrap_or_else(|e| panic!("lower {path}: {e}"));
    let transformed = transform_graph(&graph, &GraphTransformConfig::default()).graph;
    assert!(
        transformed
            .blocks
            .iter()
            .flat_map(|b| &b.operations)
            .any(|op| {
                matches!(
                    &op.kind,
                    OpKind::NewArrayClear {
                        array_type_id: Some(id),
                        ..
                    } if id.as_str() == majit_translate::front::mir::OBJECT_REF_GCARRAY_TYPE_ID
                )
            }),
        "{path}: `&[]` must be new_array_clear(0) of the object GcArray"
    );
}

/// `Ok(0)` of an `Int` Result payload is `CONST_0` (`history.py`), not
/// `ConstRefNull`. `readinto_impl` returns `Result<i64, PyError>`;
/// `classify_callable` returns `Result<CallableKind, PyError>` whose
/// fieldless enum discriminant 0 is the same `CONST_0`.
#[test]
fn result_ok_zero_stays_int() {
    for (name, path) in [
        ("readinto_impl", "buffered_random::<Impl>::readinto_impl"),
        (
            "classify_callable",
            "pyre_interpreter::runtime_ops::classify_callable",
        ),
    ] {
        let graph =
            lower_function(interp(), path).unwrap_or_else(|e| panic!("{name}: lower {path}: {e}"));
        let transformed = transform_graph(&graph, &GraphTransformConfig::default()).graph;
        let mut null_returns = 0usize;
        for block in &transformed.blocks {
            for link in &block.exits {
                if link.target != transformed.returnblock {
                    continue;
                }
                for arg in &link.args {
                    let Some(var) = arg.as_variable() else {
                        continue;
                    };
                    if transformed
                        .blocks
                        .iter()
                        .flat_map(|b| &b.operations)
                        .any(|op| {
                            op.result.as_ref() == Some(var)
                                && matches!(op.kind, OpKind::ConstRefNull)
                        })
                    {
                        null_returns += 1;
                    }
                }
            }
        }
        assert_eq!(
            null_returns, 0,
            "{path}: Ok(0) must not return ConstRefNull"
        );
    }
}

/// `prepare_frame_resume` reads `PyFrame.w_yielding_from` (a GCREF) and
/// stores `PY_NULL`. A null Ref is `ConstPtr(NULL)` (`history.py`
/// `CONST_NULL`); an Int 0 in that slot is what `make_equal_to` later
/// equates a `GetfieldGcR` to.
#[test]
fn yielding_from_null_store_is_const_ptr_null() {
    let path = "pyre_interpreter::eval::prepare_frame_resume";
    let graph = lower_function(interp(), path).unwrap_or_else(|e| panic!("lower {path}: {e}"));
    let transformed = transform_graph(&graph, &GraphTransformConfig::default()).graph;
    let writes: Vec<_> = transformed
        .blocks
        .iter()
        .flat_map(|b| &b.operations)
        .filter(|op| {
            matches!(
                &op.kind,
                OpKind::FieldWrite { field, .. } if field.name == "w_yielding_from"
            )
        })
        .map(|op| &op.kind)
        .collect();
    assert!(
        !writes.is_empty(),
        "{path}: expected a w_yielding_from store: {writes:?}"
    );
    for kind in &writes {
        let OpKind::FieldWrite { value, ty, .. } = kind else {
            continue;
        };
        assert!(
            matches!(ty, majit_translate::model::ValueType::Ref(_)),
            "{path}: w_yielding_from store kind must be Ref: {kind:?}"
        );
        assert!(
            !majit_translate::model::link_arg_is_int_zero(&transformed, value),
            "{path}: null Ref store must not keep Int 0: {kind:?}"
        );
    }
}

/// `WritableBuffer::acquire` constructs a struct of depth-word / slot /
/// address scalars. A Ref stored into that Int base is `setfield_raw_r`
/// (`jtransform.py` `rewrite_op_setfield`).
#[test]
fn acquire_does_not_store_ref_into_raw_struct() {
    use majit_translate::model::{ConcreteType, FunctionGraph, LinkArg};
    let path = "pyre_interpreter::builtins::<Impl>::acquire";
    let graph = lower_function(interp(), path).unwrap_or_else(|e| panic!("lower {path}: {e}"));
    let mut raw_r = Vec::new();
    for op in graph.blocks.iter().flat_map(|b| b.operations.iter()) {
        let OpKind::FieldWrite {
            base,
            field,
            value,
            ty,
        } = &op.kind
        else {
            continue;
        };
        let base_kind = FunctionGraph::concretetype_of(base);
        let value_kind = match value {
            LinkArg::Value(var) => FunctionGraph::concretetype_of(var),
            LinkArg::Const(_) => continue,
        };
        let value_is_ref = matches!(value_kind, ConcreteType::GcRef | ConcreteType::Unknown)
            || matches!(ty, ValueType::Ref(_) | ValueType::Str);
        if base_kind == ConcreteType::Signed && value_is_ref {
            raw_r.push(format!(
                "{}.{} base={base_kind:?} ty={ty:?} value={value_kind:?}",
                field.owner_root.as_deref().unwrap_or("?"),
                field.name,
            ));
        }
    }
    assert!(
        raw_r.is_empty(),
        "{path} setfield_raw_r candidates: {raw_r:?}"
    );
    let transformed = transform_graph(&graph, &GraphTransformConfig::default()).graph;
    let mut raw_r = Vec::new();
    for op in transformed.blocks.iter().flat_map(|b| b.operations.iter()) {
        let OpKind::FieldWrite {
            base,
            field,
            value,
            ty,
        } = &op.kind
        else {
            continue;
        };
        let base_kind = FunctionGraph::concretetype_of(base);
        let value_kind = match value {
            LinkArg::Value(var) => FunctionGraph::concretetype_of(var),
            LinkArg::Const(_) => continue,
        };
        let value_is_ref = matches!(value_kind, ConcreteType::GcRef | ConcreteType::Unknown)
            || matches!(ty, ValueType::Ref(_) | ValueType::Str);
        if base_kind == ConcreteType::Signed && value_is_ref {
            raw_r.push(format!(
                "{}.{} base={base_kind:?} ty={ty:?} value={value_kind:?}",
                field.owner_root.as_deref().unwrap_or("?"),
                field.name,
            ));
        }
    }
    assert!(
        raw_r.is_empty(),
        "{path} post-transform setfield_raw_r candidates: {raw_r:?}"
    );
}

/// `readinto_impl` captures `&mut WritableBuffer`. There is no
/// `_alloc_flavor_WritableBuffer`, so the annotator keeps classdef-less
/// `SomePtr` (`Ref(None)`), the same fallthrough
/// [`tyref_to_value_type_with`] uses for an unharvested raw struct.
/// The local is still a pointer word: not a Signed address, and no
/// `cast_int_to_ptr`. Dual-gate Int banking needs the flavor stamp
/// (`CodeObject`); this capture does not have one.
#[test]
fn readinto_impl_closure_writable_buffer_capture_is_ptr() {
    use majit_translate::model::{ConcreteType, FunctionGraph, LinkArg};
    let path = "pyre_interpreter::module::_io::interp_bufferedio::<Impl>::readinto_impl";
    let graph = lower_function(interp(), path).unwrap_or_else(|e| panic!("lower {path}: {e}"));
    let mut writes = Vec::new();
    let mut saw_cast_int_to_ptr = false;
    for op in graph.blocks.iter().flat_map(|b| b.operations.iter()) {
        if let OpKind::Call { target, .. } = &op.kind
            && let CallTarget::FunctionPath { segments, .. } = target
            && segments.last().map(String::as_str) == Some("cast_int_to_ptr")
        {
            saw_cast_int_to_ptr = true;
        }
        let OpKind::FieldWrite {
            field, value, ty, ..
        } = &op.kind
        else {
            continue;
        };
        let Some(owner) = field.owner_root.as_deref() else {
            continue;
        };
        if field.name != "__pos_1" || !owner.contains("readinto_impl") || !owner.contains("closure")
        {
            continue;
        }
        let value_kind = match value {
            LinkArg::Value(var) => FunctionGraph::concretetype_of(var),
            LinkArg::Const(_) => continue,
        };
        writes.push((owner.to_string(), ty.clone(), value_kind));
    }
    assert!(
        !writes.is_empty(),
        "{path}: expected closure __pos_1 FieldWrite"
    );
    for (owner, ty, value_kind) in &writes {
        assert!(
            matches!(ty, ValueType::Ref(_)),
            "{owner}.__pos_1 ty={ty:?}; a WritableBuffer capture is a pointer field"
        );
        assert_ne!(
            *value_kind,
            ConcreteType::Signed,
            "{owner}.__pos_1 value={value_kind:?}; \
             the local is Ptr(WritableBuffer), not a Signed address"
        );
    }
    assert!(
        !saw_cast_int_to_ptr,
        "{path}: the local is already Ptr(T); no cast_int_to_ptr"
    );
}

/// `bare_super_frame_layout` captures `&CodeObject`. `_alloc_flavor_CodeObject`
/// / `rclass.py getgcflavor` makes that pointer a raw-flavored `Ptr`.
/// Front FieldWrite ty stays `Ref(Some("bytecode::UnverifiedCodeObject<ConstantData>"))`;
/// `rewrite_op_setfield` banks Int.
#[test]
fn bare_super_frame_layout_closure_code_capture_is_raw_ptr_int_kind() {
    use majit_translate::model::{ConcreteType, FunctionGraph, LinkArg};
    let path = "pyre_interpreter::builtins::bare_super_frame_layout";
    let graph = lower_function(interp(), path).unwrap_or_else(|e| panic!("lower {path}: {e}"));
    let mut writes = Vec::new();
    let mut saw_cast_int_to_ptr = false;
    for op in graph.blocks.iter().flat_map(|b| b.operations.iter()) {
        if let OpKind::Call { target, .. } = &op.kind
            && let CallTarget::FunctionPath { segments, .. } = target
            && segments.last().map(String::as_str) == Some("cast_int_to_ptr")
        {
            saw_cast_int_to_ptr = true;
        }
        let OpKind::FieldWrite {
            field, value, ty, ..
        } = &op.kind
        else {
            continue;
        };
        let Some(owner) = field.owner_root.as_deref() else {
            continue;
        };
        if !owner.contains("bare_super_frame_layout") || !owner.contains("closure") {
            continue;
        }
        let value_kind = match value {
            LinkArg::Value(var) => FunctionGraph::concretetype_of(var),
            LinkArg::Const(_) => continue,
        };
        writes.push((
            owner.to_string(),
            field.name.clone(),
            ty.clone(),
            value_kind,
        ));
    }
    assert!(!writes.is_empty(), "{path}: expected closure FieldWrite");
    assert!(
        writes.iter().any(|(_, _, ty, _)| matches!(
            ty,
            ValueType::Ref(Some(root)) if root == "bytecode::UnverifiedCodeObject<ConstantData>"
        )),
        "{path}: expected a raw-Ptr CodeObject capture; writes={writes:?}"
    );
    for (owner, name, ty, value_kind) in &writes {
        if !matches!(ty, ValueType::Ref(Some(root)) if root == "bytecode::UnverifiedCodeObject<ConstantData>")
        {
            continue;
        }
        assert_ne!(
            *value_kind,
            ConcreteType::Signed,
            "{owner}.{name} ty={ty:?} value={value_kind:?}; annotator keeps the CodeObject pointer"
        );
    }
    assert!(
        !saw_cast_int_to_ptr,
        "{path}: no cast_int_to_ptr of the CodeObject capture"
    );
    let config = GraphTransformConfig::default();
    let mut cc = CallControl::new();
    cc.raw_alloc_flavor_structs
        .insert("bytecode::UnverifiedCodeObject".to_string());
    let transformed = Transformer::new(&config)
        .with_callcontrol(&mut cc)
        .transform(&graph)
        .graph;
    let mut banked = false;
    for op in transformed.blocks.iter().flat_map(|b| b.operations.iter()) {
        let OpKind::FieldWrite { field, ty, .. } = &op.kind else {
            continue;
        };
        let Some(owner) = field.owner_root.as_deref() else {
            continue;
        };
        if !owner.contains("bare_super_frame_layout") || !owner.contains("closure") {
            continue;
        }
        if matches!(ty, ValueType::Int | ValueType::Unsigned) {
            banked = true;
        }
    }
    assert!(
        banked,
        "{path}: rewrite_op_setfield banks the raw Ptr Int; writes={writes:?}"
    );
}

/// `_orig_parse_format` pushes `(Fmt, usize)` units. `Fmt` stores the
/// payload enum `Code`, so it is a class instance (`getkind` ref), not
/// a raw `Ptr`. `Tuple<Fmt,usize>::__pos_0` must use that bank;
/// `getfield_raw_r` is refused (`jtransform.py` `rewrite_op_getfield`).
#[test]
fn orig_parse_format_fmt_tuple_field_is_not_int_into_ref() {
    let path = "pyre_interpreter::module::struct::_orig_parse_format";
    let graph = lower_function(interp(), path).unwrap_or_else(|e| panic!("lower {path}: {e}"));
    let writes: Vec<(String, String, String)> = graph
        .blocks
        .iter()
        .flat_map(|b| b.operations.iter())
        .filter_map(|op| match &op.kind {
            OpKind::FieldWrite {
                field, ty, value, ..
            } if field.name == "__pos_0"
                && field
                    .owner_root
                    .as_deref()
                    .is_some_and(|o| o.contains("Tuple") && o.contains("Fmt")) =>
            {
                Some((
                    field.owner_root.clone().unwrap_or_default(),
                    format!("{ty:?}"),
                    format!("{value:?}"),
                ))
            }
            _ => None,
        })
        .collect();
    assert!(
        !writes.is_empty(),
        "{path}: expected Tuple<Fmt,usize>::__pos_0 FieldWrite"
    );
    for (owner, ty, value) in &writes {
        assert!(
            ty.starts_with("Ref"),
            "{path} {owner}.__pos_0 ty={ty} value={value}; \
             payload-enum field makes the struct a class instance"
        );
    }
    let _transformed = transform_graph(&graph, &GraphTransformConfig::default()).graph;
}

fn call_targets_push_roots(target: &CallTarget) -> bool {
    match target {
        CallTarget::FunctionPath { segments, .. } => {
            segments.iter().any(|s| s == "push_roots") && segments.iter().any(|s| s == "gc_roots")
        }
        _ => false,
    }
}

/// `push_roots` returns `RootScope`, the save_point word (`history.py`
/// `getkind` of a raw `Ptr` is `'int'`). FUNC.RESULT and any remaining
/// call dest share that bank (`call.py` `RESULT == FUNC.RESULT`).
#[test]
fn push_roots_result_is_int() {
    use majit_translate::model::ValueType;
    // `dir_names_update` publishes a `Vec` whose length is a runtime value,
    // so its bracket is not a compile-time offset and stays a call.
    let callers = [
        "pyre_interpreter::builtins::dir_names_update",
        "pyre_interpreter::call::call_function_impl_result",
        "pyre_interpreter::call::call_function_impl",
        "pyre_interpreter::call::call_function_impl_raw",
    ];
    let mut calls = 0usize;
    for path in callers {
        let graph = lower_function(interp(), path).unwrap_or_else(|e| panic!("lower {path}: {e}"));
        for op in graph.blocks.iter().flat_map(|b| b.operations.iter()) {
            let OpKind::Call {
                target, result_ty, ..
            } = &op.kind
            else {
                continue;
            };
            if !call_targets_push_roots(target) {
                continue;
            }
            calls += 1;
            assert!(
                matches!(result_ty, ValueType::Int | ValueType::Unsigned),
                "{path} push_roots result_ty={result_ty:?}; \
                 RootScope getkind is the save_point word (FUNC.RESULT u64)"
            );
        }
        let _transformed = transform_graph(&graph, &GraphTransformConfig::default()).graph;
    }
    let callee = "pyre_object::gc_roots::push_roots";
    if let Ok(graph) = lower_function(interp(), callee) {
        let token = graph.return_type.as_deref().unwrap_or("");
        assert!(
            token == "i64"
                || token == "u64"
                || token == "isize"
                || token == "usize"
                || token.starts_with("raw:"),
            "{callee} return_type={token:?}; RootScope FUNC.RESULT is int"
        );
        calls += 1;
        let _transformed = transform_graph(&graph, &GraphTransformConfig::default()).graph;
    }
    assert!(
        calls >= 1,
        "expected a push_roots call dest or the push_roots graph"
    );
}

fn call_targets_root_scope_new(target: &CallTarget) -> bool {
    match target {
        CallTarget::FunctionPath { segments, .. } => {
            segments.last().is_some_and(|s| s == "new") && segments.iter().any(|s| s == "RootScope")
        }
        CallTarget::Method {
            name,
            receiver_root,
            ..
        } => {
            name == "new"
                && receiver_root
                    .as_deref()
                    .is_some_and(|root| root.ends_with("::RootScope") || root == "RootScope")
        }
        _ => false,
    }
}

/// `local_fn("…gc_roots::<Impl>::new")` returns the first inherent `new`
/// in the module (`RootStack::new`). The save_point constructor is the
/// one whose body writes that field.
fn root_scope_new_decl(llbc: &Llbc) -> Option<&majit_charon_reader::ullbc::FunDecl> {
    llbc.iter_fun_decls().find(|fd| {
        fd.item_meta.name_path().ends_with("::new")
            && fd
                .item_meta
                .source_text
                .as_deref()
                .is_some_and(|s| s.contains("save_point: shadow_stack_len()"))
    })
}

fn lower_root_scope_new(llbc: &'static Llbc) -> Option<majit_translate::model::FunctionGraph> {
    let fd = root_scope_new_decl(llbc)?;
    Some(lower_decl(llbc, fd).unwrap_or_else(|e| panic!("lower RootScope::new: {e}")))
}

/// `RootScope::new` constructs the save_point word (`CFG i`). FUNC.RESULT
/// shares that bank (`call.py` `get_jitcode_calldescr`; `rtyper` `getrepr`
/// → `lowleveltype`; `getkind`).
#[test]
fn gc_roots_new_result_is_int() {
    use majit_translate::model::ValueType;
    let mut graphs = 0usize;
    if let Some(graph) = lower_root_scope_new(interp()) {
        assert_root_scope_new_func_result(&graph.name, &graph);
        graphs += 1;
        let _transformed = transform_graph(&graph, &GraphTransformConfig::default()).graph;
    }
    if std::path::Path::new(OBJECT_LLBC).is_file() {
        let object = load_llbc(OBJECT_LLBC);
        if let Some(graph) = lower_root_scope_new(object) {
            assert_root_scope_new_func_result(&graph.name, &graph);
            graphs += 1;
            let _transformed = transform_graph(&graph, &GraphTransformConfig::default()).graph;
        }
    }
    let callers = [
        "pyre_object::gc_roots::push_roots",
        "pyre_interpreter::call::call_function_impl_result",
    ];
    for path in callers {
        let Ok(graph) = lower_function(interp(), path) else {
            continue;
        };
        for op in graph.blocks.iter().flat_map(|b| b.operations.iter()) {
            let OpKind::Call {
                target, result_ty, ..
            } = &op.kind
            else {
                continue;
            };
            if !call_targets_root_scope_new(target) {
                continue;
            }
            graphs += 1;
            assert!(
                matches!(result_ty, ValueType::Int),
                "{path} RootScope::new result_ty={result_ty:?}; \
                 RootScope getkind is the save_point word"
            );
        }
    }
    assert!(
        graphs >= 1,
        "expected RootScope::new FUNC.RESULT, a CFG graph, or a call dest"
    );
}

fn assert_root_scope_new_func_result(callee: &str, graph: &majit_translate::model::FunctionGraph) {
    let token = graph.return_type.as_deref().unwrap_or("");
    if token == "i64"
        || token == "u64"
        || token == "isize"
        || token == "usize"
        || token.starts_with("raw:")
    {
        return;
    }
    // look-inside: FUNC.RESULT is the CFG save_point word (`shadow_stack_len`).
    let word = graph.blocks.iter().flat_map(|b| &b.operations).any(|op| {
        matches!(
            &op.kind,
            OpKind::Call {
                result_ty: ValueType::Int | ValueType::Unsigned,
                ..
            }
        )
    });
    assert!(
        word,
        "{callee} return_type={token:?}; RootScope FUNC.RESULT is int"
    );
}

/// A raw struct field read with a Ref result is `getfield_raw_r`, which
/// `jtransform.py rewrite_op_getfield` refuses unless the field is
/// immutable. `index_c_int_w::<Impl>::call_once` captures a callable
/// in a closure env; that owner is a class instance (`src: Closure`),
/// so the load is `getfield_gc_r`.
#[test]
fn index_c_int_w_call_once_has_no_mutable_getfield_raw_r() {
    use majit_translate::model::{ConcreteType, FunctionGraph, ValueType};
    let llbc = interp();
    let mut raw_ref = Vec::new();
    let mut call_once = 0usize;
    for fd in llbc.iter_fun_decls() {
        let path = fd.item_meta.name_path();
        if !path.contains("index_c_int_w") || !path.ends_with("call_once") {
            continue;
        }
        let graph = lower_decl(llbc, fd).unwrap_or_else(|e| panic!("lower {path}: {e}"));
        call_once += 1;
        let mut check = |label: &str, graph: &FunctionGraph| {
            for op in graph.blocks.iter().flat_map(|b| b.operations.iter()) {
                let OpKind::FieldRead {
                    base,
                    field,
                    ty,
                    pure,
                    ..
                } = &op.kind
                else {
                    continue;
                };
                let base_ct = FunctionGraph::concretetype_of(base);
                let result_ct = op.result.as_ref().map(FunctionGraph::concretetype_of);
                let result_is_ref = matches!(ty, ValueType::Ref(_) | ValueType::Str)
                    || result_ct == Some(ConcreteType::GcRef);
                let owner_raw =
                    field.owner_declared_gc == Some(false) || base_ct == ConcreteType::Signed;
                if owner_raw && result_is_ref && !*pure {
                    raw_ref.push(format!(
                        "{label} {path} {}.{} ty={ty:?} declared_gc={:?} base_ct={base_ct:?}",
                        field.owner_root.as_deref().unwrap_or("?"),
                        field.name,
                        field.owner_declared_gc,
                    ));
                }
            }
        };
        check("lower", &graph);
        // `call_once` direct-calls the closure's `call` body, which has no
        // `getfunctionptr` of its own: it must be a candidate graph.
        let mut cc = CallControl::new();
        for op in graph.blocks.iter().flat_map(|b| b.operations.iter()) {
            let OpKind::Call { target, .. } = &op.kind else {
                continue;
            };
            let CallTarget::FunctionPath { segments, .. } = target else {
                continue;
            };
            if !target.is_closure_body() {
                continue;
            }
            let leaf = segments.last().expect("closure body path");
            let body = llbc
                .iter_fun_decls()
                .find(|fd| {
                    let path = fd.item_meta.name_path();
                    path.contains("index_c_int_w") && path.ends_with(&format!("::{leaf}"))
                })
                .unwrap_or_else(|| panic!("no FunDecl for closure body {target}"));
            let body = lower_decl(llbc, body).unwrap_or_else(|e| panic!("lower {target}: {e}"));
            check("closure", &body);
            let body_path = CallPath::from_segments(segments.clone());
            cc.register_function_graph(body_path.clone(), body);
            cc.add_candidate_graph(body_path);
        }
        let transformed = Transformer::new(&GraphTransformConfig::default())
            .with_callcontrol(&mut cc)
            .transform(&graph)
            .graph;
        check("xform", &transformed);
    }
    assert!(
        call_once >= 1,
        "expected index_c_int_w::<Impl>::call_once in interpreter LLBC"
    );
    assert!(raw_ref.is_empty(), "mutable getfield_raw_r: {raw_ref:?}");
}

/// `PositionCookie::unpack` returns `Result<Self, PyError>`. After
/// result_exc the success type is the cookie, a by-value raw struct:
/// annotator `SomePtr` (`rclass.py` getgcflavor), `history.py` `getkind`
/// `'int'` at FUNC.RESULT (`call.py` `get_jitcode_calldescr`).
#[test]
fn unpack_raw_struct_func_result_matches_cfg() {
    use majit_translate::model::{ConcreteType, FunctionGraph};
    let llbc = interp();
    let mut seen = 0usize;
    for fd in llbc.iter_fun_decls() {
        let path = fd.item_meta.name_path();
        if !path.contains("interp_textio") || !path.ends_with("unpack") {
            continue;
        }
        let graph = lower_decl(llbc, fd).unwrap_or_else(|e| panic!("lower {path}: {e}"));
        seen += 1;
        let check = |label: &str, graph: &FunctionGraph| {
            let cfg = match graph.block(graph.returnblock).inputargs.first() {
                None => 'v',
                Some(arg) => match FunctionGraph::concretetype_of(arg) {
                    ConcreteType::Signed => 'i',
                    ConcreteType::GcRef => 'r',
                    ConcreteType::Float => 'f',
                    ConcreteType::Void => 'v',
                    ConcreteType::Unknown => panic!("{label} {path}: returnblock unresolved"),
                },
            };
            assert_eq!(
                cfg, 'r',
                "{label} {path}: annotator of a raw-flavored Ptr is SomePtr, got {cfg}"
            );
            if let Some(token) = graph.return_type.as_deref() {
                assert!(
                    token == "i64" || token == "u64",
                    "{label} {path}: FUNC.RESULT={token:?}; raw struct getkind is int"
                );
            }
        };
        check("lower", &graph);
        let transformed = transform_graph(&graph, &GraphTransformConfig::default()).graph;
        check("xform", &transformed);
    }
    assert!(
        seen >= 1,
        "expected interp_textio::<Impl>::unpack in interpreter LLBC"
    );
}

/// `stage_ioctl` builds `scoped_alloc_buffer` and returns
/// `Result<(i32, Vec<u8>, bool), PyError>`. A Ref store into a raw
/// (Int) owner is `setfield_raw_r`, which `jtransform.py`
/// `rewrite_op_setfield` refuses.
#[cfg(unix)]
#[test]
fn stage_ioctl_has_no_setfield_raw_r() {
    use majit_translate::model::{ConcreteType, FunctionGraph, ValueType};
    let llbc = optional_module();
    let mut raw_ref = Vec::new();
    let mut seen = 0usize;
    for fd in llbc.iter_fun_decls() {
        let path = fd.item_meta.name_path();
        if !path.contains("interp_fcntl") || !path.ends_with("stage_ioctl") {
            continue;
        }
        let graph = lower_decl(llbc, fd).unwrap_or_else(|e| panic!("lower {path}: {e}"));
        seen += 1;
        let mut check = |label: &str, graph: &FunctionGraph| {
            for op in graph.blocks.iter().flat_map(|b| b.operations.iter()) {
                let OpKind::FieldWrite {
                    base,
                    field,
                    ty,
                    value,
                } = &op.kind
                else {
                    continue;
                };
                let base_ct = FunctionGraph::concretetype_of(base);
                let value_ct = match value {
                    LinkArg::Value(var) => format!("{:?}", FunctionGraph::concretetype_of(var)),
                    LinkArg::Const(_) => "const".to_string(),
                };
                let value_is_ref = match value {
                    LinkArg::Value(var) => {
                        FunctionGraph::concretetype_of(var) == ConcreteType::GcRef
                    }
                    LinkArg::Const(_) => matches!(ty, ValueType::Ref(_) | ValueType::Str),
                };
                let ty_is_ref = matches!(ty, ValueType::Ref(_) | ValueType::Str);
                let owner_raw =
                    field.owner_declared_gc == Some(false) || base_ct == ConcreteType::Signed;
                if owner_raw && (value_is_ref || ty_is_ref) {
                    raw_ref.push(format!(
                        "{label} {path} {}.{} ty={ty:?} declared_gc={:?} base_ct={base_ct:?} value={value_ct}",
                        field.owner_root.as_deref().unwrap_or("?"),
                        field.name,
                        field.owner_declared_gc,
                    ));
                }
            }
        };
        check("lower", &graph);
        let transformed = transform_graph(&graph, &GraphTransformConfig::default()).graph;
        check("xform", &transformed);
    }
    assert!(
        seen >= 1,
        "expected interp_fcntl::stage_ioctl in pyre-module LLBC"
    );
    assert!(raw_ref.is_empty(), "setfield_raw_r: {raw_ref:?}");
}

/// Production CallControl for `stack_base`: lib.rs clones
/// `program.raw_alloc_flavor_structs` (harvest intern key
/// `bytecode::CodeObject`) onto CallControl before any graph is
/// transformed. `transform_graph_to_jitcode` then
/// `.with_callcontrol(callcontrol)`.
#[test]
fn stack_base_production_callcontrol_harvest_contains_codeobject() {
    use majit_translate::front::llbc_hints::harvest_alloc_flavor_raw_from_llbcs;

    let llbc = interp();
    let harvest = harvest_alloc_flavor_raw_from_llbcs(std::slice::from_ref(llbc));
    let mut cc = CallControl::new();
    cc.raw_alloc_flavor_structs = harvest;
    assert!(
        cc.raw_alloc_flavor_structs
            .contains("bytecode::UnverifiedCodeObject"),
        "lib.rs clone of production harvest must contain intern key; keys={:?}",
        cc.raw_alloc_flavor_structs
    );
    let config = GraphTransformConfig::default();
    let stack_path = "pyre_interpreter::pyframe::<Impl>::stack_base";
    let stack =
        lower_function(llbc, stack_path).unwrap_or_else(|e| panic!("lower {stack_path}: {e}"));
    let _ = Transformer::new(&config)
        .with_callcontrol(&mut cc)
        .transform(&stack);
    assert!(
        cc.raw_alloc_flavor_structs
            .contains("bytecode::UnverifiedCodeObject"),
        "harvest remains on CallControl through stack_base transform"
    );
}

/// `stack_base` calls `code` (`&CodeObject`). Front result_ty is the
/// Instantiated class root; both the call-result cell and `code`'s returnblock
/// go through `valuetype_to_concrete_for_legacy` (`history.getkind` int).
#[test]
fn stack_base_code_call_result_is_raw_ptr_int_kind() {
    use majit_translate::front::llbc_hints::harvest_alloc_flavor_raw_from_llbcs;
    use majit_translate::model::{ConcreteType, FunctionGraph};

    fn target_is_code(target: &CallTarget) -> bool {
        match target {
            CallTarget::FunctionPath { segments, .. } => {
                segments.last().is_some_and(|s| s == "code")
            }
            CallTarget::Method { name, .. } => name == "code",
            _ => false,
        }
    }

    let llbc = interp();
    let harvest = harvest_alloc_flavor_raw_from_llbcs(std::slice::from_ref(llbc));
    assert!(
        harvest.contains("bytecode::UnverifiedCodeObject"),
        "harvest keys={harvest:?}"
    );

    let stack_path = "pyre_interpreter::pyframe::<Impl>::stack_base";
    let code_path = "pyre_interpreter::pyframe::<Impl>::code";
    let stack =
        lower_function(llbc, stack_path).unwrap_or_else(|e| panic!("lower {stack_path}: {e}"));
    let code = lower_function(llbc, code_path).unwrap_or_else(|e| panic!("lower {code_path}: {e}"));

    let mut code_calls = 0usize;
    let mut code_result = None;
    for op in stack.blocks.iter().flat_map(|b| b.operations.iter()) {
        let OpKind::Call {
            target, result_ty, ..
        } = &op.kind
        else {
            continue;
        };
        if !target_is_code(target) {
            continue;
        }
        code_calls += 1;
        let ValueType::Ref(Some(name)) = result_ty else {
            panic!("{stack_path} call {target} result_ty={result_ty:?}");
        };
        assert_eq!(
            name, "bytecode::UnverifiedCodeObject<ConstantData>",
            "{stack_path} call {target} result_ty={result_ty:?}"
        );
        assert!(
            harvest.contains(majit_ir::descr::strip_generic_args(name).as_ref()),
            "{stack_path} intern key {name} missing from harvest={harvest:?}"
        );
        let ct = op
            .result
            .as_ref()
            .map(FunctionGraph::concretetype_of)
            .unwrap_or(ConcreteType::Unknown);
        assert_eq!(
            ct,
            ConcreteType::Signed,
            "{stack_path} call {target} result cell={ct:?}"
        );
        code_result = op.result.clone();
    }
    assert_eq!(code_calls, 1, "{stack_path}: expected one call to code");
    let code_result = code_result.expect("{stack_path} call to code has a result cell");

    let rb = &code.blocks[code.returnblock.0];
    assert_eq!(rb.inputargs.len(), 1, "{code_path} returnblock arity");
    assert_eq!(
        FunctionGraph::concretetype_of(&rb.inputargs[0]),
        ConcreteType::Signed,
        "{code_path} returnblock cell"
    );

    let config = GraphTransformConfig::default();
    let mut cc = CallControl::new();
    cc.raw_alloc_flavor_structs = harvest.clone();
    let stack_x = Transformer::new(&config)
        .with_callcontrol(&mut cc)
        .transform(&stack)
        .graph;
    let mut rewritten = Vec::new();
    let mut code_kind = None;
    for op in stack_x.blocks.iter().flat_map(|b| b.operations.iter()) {
        let kind = match &op.kind {
            OpKind::InlineCall { result_kind, .. } | OpKind::CallResidual { result_kind, .. } => {
                *result_kind
            }
            _ => continue,
        };
        let ct = op
            .result
            .as_ref()
            .map(FunctionGraph::concretetype_of)
            .unwrap_or(ConcreteType::Unknown);
        rewritten.push(format!(
            "kind={kind} ct={ct:?} same_result={}",
            op.result.as_ref() == Some(&code_result)
        ));
        if op.result.as_ref() == Some(&code_result) {
            code_kind = Some((kind, ct));
        }
    }
    let (kind, ct) = code_kind.unwrap_or_else(|| {
        panic!("{stack_path}: code() call missing after rewrite: {rewritten:?}")
    });
    assert_eq!(
        (kind, ct),
        ('i', ConcreteType::Signed),
        "{stack_path}: code() rewrite {rewritten:?}"
    );

    fn target_is_stack_base(target: &CallTarget) -> bool {
        match target {
            CallTarget::FunctionPath { segments, .. } => {
                segments.last().is_some_and(|s| s == "stack_base")
            }
            CallTarget::Method { name, .. } => name == "stack_base",
            _ => false,
        }
    }
    // `stack_base` returns `usize`. A caller Call keeps a typed result
    // Variable (`jtransform.py handle_regular_call` `reskind =
    // getkind(op.result.concretetype)[0]`), even when the dest is unused.
    for caller_path in [
        "pyre_interpreter::eval::<Impl>::call",
        "pyre_interpreter::eval::<Impl>::reraise",
        "pyre_interpreter::eval::walk_depth",
        "pyre_interpreter::pyframe::<Impl>::_check_stack_index",
        "pyre_interpreter::pyframe::<Impl>::peekvalue_maybe_none",
        "pyre_interpreter::pyframe::report_stack_underflow",
    ] {
        let graph = lower_function(llbc, caller_path)
            .unwrap_or_else(|e| panic!("lower {caller_path}: {e}"));
        let mut n = 0usize;
        let mut call_path = None;
        for op in graph.blocks.iter().flat_map(|b| b.operations.iter()) {
            let OpKind::Call {
                target, result_ty, ..
            } = &op.kind
            else {
                continue;
            };
            if !target_is_stack_base(target) {
                continue;
            }
            n += 1;
            let result = op
                .result
                .as_ref()
                .unwrap_or_else(|| panic!("{caller_path} call {target} dropped dest"));
            assert!(
                matches!(result_ty, ValueType::Unsigned | ValueType::Int),
                "{caller_path} call {target} result_ty={result_ty:?}"
            );
            assert_eq!(
                FunctionGraph::concretetype_of(result),
                ConcreteType::Signed,
                "{caller_path} call {target} result cell"
            );
            if call_path.is_none() {
                call_path = Some(target.clone());
            }
        }
        assert!(n >= 1, "{caller_path}: expected a Call to stack_base");
        if caller_path == "pyre_interpreter::eval::<Impl>::call" {
            let target = call_path.expect("eval::call stack_base target");
            let path = match &target {
                CallTarget::FunctionPath { segments, .. } => {
                    majit_translate::CallPath::from_segments(segments.iter().map(String::as_str))
                }
                CallTarget::Method {
                    name,
                    receiver_root,
                    resolved_path,
                    ..
                } => resolved_path.clone().unwrap_or_else(|| {
                    majit_translate::CallPath::for_impl_method(
                        receiver_root.as_deref().unwrap_or("PyFrame"),
                        name,
                    )
                }),
                other => panic!("eval::call stack_base target {other}"),
            };
            let mut cc = CallControl::new();
            cc.raw_alloc_flavor_structs = harvest.clone();
            cc.register_function_graph(path.clone(), stack.clone());
            cc.add_candidate_graph(path);
            let rewritten = Transformer::new(&config)
                .with_callcontrol(&mut cc)
                .transform(&graph)
                .graph;
            let mut inline = Vec::new();
            for op in rewritten.blocks.iter().flat_map(|b| b.operations.iter()) {
                let OpKind::InlineCall {
                    jitcode,
                    result_kind,
                    ..
                } = &op.kind
                else {
                    continue;
                };
                if jitcode.name != "stack_base" {
                    continue;
                }
                let ct = op
                    .result
                    .as_ref()
                    .map(FunctionGraph::concretetype_of)
                    .unwrap_or(ConcreteType::Unknown);
                inline.push((*result_kind, ct, op.result.is_some()));
            }
            assert_eq!(
                inline.as_slice(),
                &[('i', ConcreteType::Signed, true)],
                "eval::call look-inside stack_base: {inline:?}"
            );
        }
    }
}

/// `walk_depth` uses `stack_base`'s `usize`. The assembled caller must
/// encode `inline_call_*_i` with a resulttypes `'i'` dest
/// (`jtransform.py rewrite_call` `reskind`, `assembler.py` `>` argcode).
#[test]
fn stack_base_walk_depth_assembler_encodes_int_dest() {
    use majit_translate::codewriter::codewriter::CodeWriter;
    use majit_translate::codewriter::jitcode::JitCode;
    use majit_translate::front::llbc_hints::harvest_alloc_flavor_raw_from_llbcs;
    use majit_translate::insns::{BC_INLINE_CALL_IR_I, BC_INLINE_CALL_R_I};
    use majit_translate::model::{ConcreteType, FunctionGraph};

    fn target_is_stack_base(target: &CallTarget) -> bool {
        match target {
            CallTarget::FunctionPath { segments, .. } => {
                segments.last().is_some_and(|s| s == "stack_base")
            }
            CallTarget::Method { name, .. } => name == "stack_base",
            _ => false,
        }
    }

    let llbc = interp();
    let harvest = harvest_alloc_flavor_raw_from_llbcs(std::slice::from_ref(llbc));
    let stack_path_s = "pyre_interpreter::pyframe::<Impl>::stack_base";
    let caller_path_s = "pyre_interpreter::eval::walk_depth";
    let stack =
        lower_function(llbc, stack_path_s).unwrap_or_else(|e| panic!("lower {stack_path_s}: {e}"));
    let graph = lower_function(llbc, caller_path_s)
        .unwrap_or_else(|e| panic!("lower {caller_path_s}: {e}"));

    let mut stack_target = None;
    for op in graph.blocks.iter().flat_map(|b| b.operations.iter()) {
        let OpKind::Call {
            target, result_ty, ..
        } = &op.kind
        else {
            continue;
        };
        if !target_is_stack_base(target) {
            continue;
        }
        let result = op
            .result
            .as_ref()
            .unwrap_or_else(|| panic!("{caller_path_s} dropped dest"));
        assert!(
            matches!(result_ty, ValueType::Unsigned | ValueType::Int),
            "{caller_path_s} result_ty={result_ty:?}"
        );
        assert_eq!(
            FunctionGraph::concretetype_of(result),
            ConcreteType::Signed,
            "{caller_path_s} result cell"
        );
        stack_target = Some(target.clone());
        break;
    }
    let target = stack_target.expect("{caller_path_s} Call to stack_base");
    let stack_path = match &target {
        CallTarget::FunctionPath { segments, .. } => {
            majit_translate::CallPath::from_segments(segments.iter().map(String::as_str))
        }
        CallTarget::Method {
            name,
            receiver_root,
            resolved_path,
            ..
        } => resolved_path.clone().unwrap_or_else(|| {
            majit_translate::CallPath::for_impl_method(
                receiver_root.as_deref().unwrap_or("PyFrame"),
                name,
            )
        }),
        other => panic!("{caller_path_s} stack_base target {other}"),
    };
    let caller_path =
        majit_translate::CallPath::from_segments(["pyre_interpreter", "eval", "walk_depth"]);
    let config = GraphTransformConfig::default();
    let mut cc = CallControl::new();
    cc.raw_alloc_flavor_structs = harvest;
    cc.register_function_graph(stack_path.clone(), stack);
    cc.add_candidate_graph(stack_path);
    cc.register_function_graph(caller_path.clone(), graph.clone());
    let mut codewriter = CodeWriter::new();
    let jitcode = std::sync::Arc::new(JitCode::new("walk_depth"));
    codewriter.transform_graph_to_jitcode(
        &graph,
        &caller_path,
        &mut cc,
        &config,
        &jitcode,
        false,
        0,
    );
    let body = jitcode.body();
    let has_i = body.code.contains(&BC_INLINE_CALL_R_I) || body.code.contains(&BC_INLINE_CALL_IR_I);
    assert!(
        has_i,
        "{caller_path_s} must encode inline_call_*_i; code={:?} resulttypes={:?}",
        body.code, body.resulttypes
    );
    assert!(
        body.resulttypes
            .as_ref()
            .is_some_and(|types| types.values().any(|&k| k == 'i')),
        "{caller_path_s} resulttypes must record int dest: {:?}",
        body.resulttypes
    );
}

/// `fresh_alloc_or_memory_error!(..)?` applies `?` to a join of a literal
/// `Err` and a literal `Ok`. Each arm goes straight to its side of the `?`:
/// `Ok` continues with the payload, `Err` raises. A `Result::branch` left on
/// the join has no graph, and the annotator then blocks every `pow` caller.
#[test]
fn question_mark_on_a_literal_result_join_has_no_branch() {
    for name in ["complex_powi", "float_pow_impl"] {
        let graph = lower_function(interp(), name).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        let leftover: Vec<String> = graph
            .blocks
            .iter()
            .flat_map(|block| block.operations.iter().map(move |op| (block.id, op)))
            .filter_map(|(id, op)| match &op.kind {
                OpKind::Call {
                    target: CallTarget::Method { name, .. },
                    ..
                } if name == "branch" || name == "from_residual" => Some(format!("{id:?} {name}")),
                _ => None,
            })
            .collect();
        assert!(leftover.is_empty(), "{name} keeps {leftover:?}");
        assert_eq!(count_result_ctors(&graph), 0, "{name} keeps a Result shell");
        let raises = graph
            .blocks
            .iter()
            .flat_map(|block| &block.exits)
            .filter(|link| link.target == graph.exceptblock)
            .count();
        assert!(raises >= 2, "{name} raises on {raises} links");
    }
}

fn pyerror_struct_ctor_names(graph: &majit_translate::model::FunctionGraph) -> Vec<String> {
    graph
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter())
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                target:
                    CallTarget::SyntheticTransparentCtor {
                        name, is_struct, ..
                    },
                ..
            } if *is_struct && (name.contains("PyError") && !name.contains("PyErrorObject")) => {
                Some(name.clone())
            }
            _ => None,
        })
        .collect()
}

/// `PyError(ptr)` is one pointer word (`retag_error_carrier`). A named-struct
/// `New` of `error::PyError.__pos_0` is a second object; residual callees
/// (`wrap_set_element_hash_error_raw`, `pyerror_to_exc_object`) take the
/// payload (`*mut PyErrorObject`).
#[test]
fn from_exc_object_does_not_malloc_the_handle() {
    let graph = lower_function(interp(), "from_exc_object")
        .unwrap_or_else(|e| panic!("lower from_exc_object: {e}"));
    let ctors = pyerror_struct_ctor_names(&graph);
    assert!(
        ctors.is_empty(),
        "from_exc_object allocated a PyError wrapper: {ctors:?}"
    );
    let residual = graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if segments.last().map(String::as_str) == Some("pyerror_from_exc_object")
            )
        })
    });
    assert!(residual, "from_exc_object lost pyerror_from_exc_object");
}

/// `wrap_set_element_hash_error` peels `as_raw` into
/// `wrap_set_element_hash_error_raw` and rewraps with `from_raw`. Both
/// ends are the payload word; a `New` of the handle would pass the
/// wrapper to the residual.
#[test]
fn wrap_set_element_hash_error_does_not_malloc_the_handle() {
    let graph = lower_function(
        interp(),
        "pyre_interpreter::baseobjspace::wrap_set_element_hash_error",
    )
    .unwrap_or_else(|e| panic!("lower wrap_set_element_hash_error: {e}"));
    let ctors = pyerror_struct_ctor_names(&graph);
    assert!(
        ctors.is_empty(),
        "wrap_set_element_hash_error allocated a PyError wrapper: {ctors:?}"
    );
    let raw = graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if segments
                    .last()
                    .map(String::as_str)
                    == Some("wrap_set_element_hash_error_raw")
            )
        })
    });
    assert!(
        raw,
        "wrap_set_element_hash_error lost wrap_set_element_hash_error_raw"
    );
}

/// Closure bodies `|| fastfunc(w1, ..)` of `BuiltinCodeN.fastcall_N`.
fn gateway_fastcall_bodies() -> Vec<(
    String,
    Result<majit_translate::model::FunctionGraph, String>,
)> {
    let llbc = interp();
    let ids: Vec<u64> = llbc
        .iter_type_decls()
        .filter_map(|td| {
            let majit_charon_reader::TypeDeclSrc::Closure(info) = &td.src else {
                return None;
            };
            let name = td.item_meta.name_path_str();
            (name.contains("gateway::builtin_code_fastcall_")).then_some(info.closure_body_id)?
        })
        .collect();
    with_shared_lowering(llbc, |ctx| {
        ids.iter()
            .map(|id| {
                let fd = llbc.fn_by_id(*id).expect("closure body FunDecl");
                let lowered = majit_translate::front::mir::lower_fun_decl_with_static_addrs(
                    ctx,
                    fd,
                    HostStaticAddrs {
                        error_carrier: ERROR_CARRIER,
                        ..Default::default()
                    },
                )
                .map_err(|err| err.to_string());
                (fd.item_meta.name_path_str().to_string(), lowered)
            })
            .collect()
    })
}

/// `gateway.py` `BuiltinCode2.fastcall_2`: `self.fastfunc_2(w1, w2)`. The
/// closure body tail-returns that `indirect_call`, and the captured function
/// pointer is a raw word (`history.py` `getkind`), never a GC reference. A
/// body that fails to lower leaves the call without a graph, and the
/// read/write analyzer then answers `bottom_result` for it.
#[test]
fn gateway_fastcall_closure_calls_its_captured_fastfunc() {
    let bodies = gateway_fastcall_bodies();
    assert_eq!(bodies.len(), 5, "fastcall_0..4 each own one closure body");
    for (name, lowered) in bodies {
        let graph = lowered.unwrap_or_else(|err| panic!("{name}: {err}"));
        let ops = || graph.blocks.iter().flat_map(|block| &block.operations);
        let captured = ops()
            .find_map(|op| match &op.kind {
                OpKind::FieldRead { field, ty, .. } if field.name == "__pos_0" => {
                    assert_eq!(*ty, majit_translate::model::ValueType::Int, "{name}");
                    op.result.clone()
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("{name}: no read of the captured pointer"));
        assert!(
            ops().any(|op| matches!(
                &op.kind,
                OpKind::IndirectCall { funcptr, .. } if *funcptr == captured
            )),
            "{name}: the captured pointer is not the called funcptr"
        );
    }
}

/// `iterobject.py` `W_StringIterObject.descr_next` calls
/// `self.getitem_fn(w_seq, index)`. The getter returns the harvested field's
/// function set, so the call is `SomePBC.call` and its sequence argument
/// stays the instance the element functions are annotated with.
#[test]
fn string_iter_next_passes_the_instance_to_its_getitem_fn() {
    let graph =
        lower_function(interp(), "string_iter_descr_next").expect("string_iter_descr_next lowers");
    let casts = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter(|op| {
            matches!(&op.kind, OpKind::Call { target, .. }
                if target.path_segments().as_deref().and_then(<[_]>::last).copied()
                    == Some("cast_instance_to_base_ptr"))
        })
        .count();
    assert_eq!(casts, 0, "a function-set call takes instance arguments");
}

#[test]
fn a_string_builder_attribute_is_one_field() {
    // `rutf8.py` `Utf8StringBuilder.__init__`: `self._s = StringBuilder(size)`.
    let graph = lower_function(load_llbc(OBJECT_LLBC), "pyre_object::rutf8::<Impl>::new")
        .expect("lower Utf8StringBuilder::new");
    let fields: Vec<&str> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match &op.kind {
            OpKind::FieldRead { field, .. } | OpKind::FieldWrite { field, .. } => {
                Some(field.name.as_str())
            }
            _ => None,
        })
        .collect();
    assert_eq!(fields, ["_s", "_lgt"], "the builder is stored whole");
}

/// `Result<Option<Wtf8Buf>, PyError>` after exceptiontransform is a
/// nullable STR. `Ok(None)` is `lltype.nullptr(STR)`
/// (`StringRepr.convert_const(None)`), not classdef-less `ConstRefNull`.
/// CodeWriter `dual_gate_publish_concretetypes` annotates with the
/// carrier-named bookkeeper (`set_exception_carrier`).
#[test]
fn exception_kind_str_wtf8_annotates_dest_typed_str_null() {
    let graph = lower_function(
        interp(),
        "pyre_interpreter::display::exception_kind_str_wtf8",
    )
    .expect("lower exception_kind_str_wtf8");
    assert!(
        graph.return_is_str,
        "exceptiontransform leaves a nullable STR return"
    );
    let strptr = &*majit_translate::translator::rtyper::lltypesystem::rstr::STRPTR;
    let dest_typed_nulls = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter(|op| {
            let is_null =
                matches!(op.kind, OpKind::ConstRefNull) || is_core_ptr_null_call(&op.kind);
            is_null
                && op.result.as_ref().is_some_and(|v| {
                    FunctionGraph::concretetype_of(v) == ConcreteType::GcRef
                        && v.concretetype().as_ref() == Some(strptr)
                })
        })
        .count();
    assert!(
        dest_typed_nulls >= 1,
        "Ok(None) interned as nullptr(STR); dest_typed_nulls={dest_typed_nulls}"
    );
    let fields = with_shared_lowering(interp(), |ctx| ctx.struct_field_registry());
    let bk = Rc::new(Bookkeeper::new());
    bk.set_struct_fields(Rc::new(fields));
    bk.set_exception_carrier(ERROR_CARRIER.carrier_path);
    majit_translate::translator::rtyper::legacy_annotator::annotate_with_bookkeeper(
        &graph,
        Some(&bk),
    );
}

/// `rtuple.py` `TUPLE_TYPE` is a `GcStruct`: a closure's argument tuple that
/// holds an rstr `STR` pointer is a GC owner, so reading its item is
/// `getfield_gc_r`. A raw owner would make it `getfield_raw_r`, which
/// `jtransform.py` `rewrite_op_getfield` refuses.
#[test]
fn closure_argument_tuple_of_a_str_pointer_is_a_gc_owner() {
    use majit_translate::model::FieldDescriptor;
    use majit_translate::translator::rtyper::lltypesystem::lltype::GcKind;

    let owner = "Tuple<*mut unicodeobject::Utf8Str>";
    let mut graph = FunctionGraph::new("call_once");
    let args = graph.alloc_value_var();
    graph.push_inputarg_var(graph.startblock, args.clone());
    let block = graph
        .push_op_var(
            graph.startblock,
            OpKind::FieldRead {
                base: args,
                field: FieldDescriptor::new("__pos_0", Some(owner.into())),
                ty: ValueType::Ref(None),
                pure: false,
            },
            true,
        )
        .unwrap();
    graph.set_return(graph.startblock, Some(block));
    let mut cc = CallControl::new();
    cc.set_struct_fields(with_shared_lowering(load_llbc(OBJECT_LLBC), |ctx| {
        ctx.struct_field_registry()
    }));
    assert_eq!(cc.declared_gckind_for(owner), Some(GcKind::Gc));
    assert_eq!(cc.declared_gckind_for("Tuple<isize>"), Some(GcKind::Raw));
    let transformed =
        majit_translate::jtransform::Transformer::new(&GraphTransformConfig::default())
            .with_callcontrol(&mut cc)
            .transform(&graph);
    let ops: Vec<_> = transformed
        .graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .collect();
    assert!(
        ops.iter().any(
            |op| matches!(&op.kind, OpKind::FieldRead { field, .. } if field.name == "__pos_0")
        ),
        "the closure reads its argument\n{}",
        transformed.graph.dump()
    );
    assert!(
        !ops.iter().any(|op| matches!(op.kind, OpKind::Abort { .. })),
        "the argument tuple is a GC owner\n{}",
        transformed.graph.dump()
    );
}

/// `interp_iobase.py` `with self.lock:` around a body that raises.
/// `with_lock` returns the body's `Result` unchanged and drops its
/// `BufferedLockGuard` on the way out (`flowcontext.py`
/// `FinallyBlock.handle`). The body call stays the last operation of its
/// block (`Block.raising_op`), and the edge it raises on drops the guard.
#[test]
fn buffered_with_lock_releases_the_lock_on_the_raise_edge() {
    let graph = lower_function(
        interp(),
        "pyre_interpreter::module::_io::buffered_writer::<Impl>::with_lock",
    )
    .expect("with_lock lowers");
    let leaf = |op: &SpaceOperation| match &op.kind {
        OpKind::Call { target, .. } => call_target_leaf(target),
        _ => String::new(),
    };
    let body_block = graph
        .blocks
        .iter()
        .find(|block| block.operations.iter().any(|op| leaf(op) == "call_once"))
        .expect("with_lock calls its body");
    assert_eq!(
        body_block.operations.last().map(leaf).as_deref(),
        Some("call_once"),
        "the raising call is not the last operation: {:#?}",
        body_block.operations
    );
    let raise_link = body_block
        .exits
        .iter()
        .find(|link| link.last_exc_value.is_some())
        .expect("the body call has an exception link");
    let raise = &graph.blocks[raise_link.target.0];
    assert!(
        raise
            .operations
            .iter()
            .any(|op| matches!(leaf(op).as_str(), "drop" | "drop_in_place")),
        "the raise edge leaves the lock held: {:#?}",
        raise.operations
    );
}

// A pending error replaces the map lookup result before the object lock
// is released. Both the locked and unlocked paths must return the payload.
#[test]
fn mapdict_result_after_pending_error_check() {
    let graph = lower_function(
        interp(),
        "pyre_interpreter::objspace::std::mapdict::instance_node_getdictvalue_checked",
    )
    .unwrap();
    let mut returns = 0;
    for block in graph.iterblocks() {
        for link in &block.exits {
            if link.target == graph.returnblock {
                returns += 1;
                let value = link.args[0].as_variable().expect("lookup result");
                assert!(
                    matches!(return_producer(&graph, value), Some(OpKind::FieldRead { field, .. }) if field.name == "__pos_0"),
                    "block {:?} returned the Result shell instead of its payload",
                    block.id
                );
            }
        }
    }
    assert!(returns > 0);
}

/// The item store of a `&mut [u8]` over a native
/// `Vec<u8>` header goes through the `Vec`'s data pointer. The header read as
/// a GC list gives an items address that is off by the array header.
#[test]
fn bytearray_setitem_stores_one_byte_through_the_vec_data_pointer() {
    let graph = lower_named_with_static_addrs(
        load_llbc(OBJECT_LLBC),
        "w_bytearray_setitem",
        carrier_addrs(),
    )
    .expect("w_bytearray_setitem lowers");
    let ops: Vec<_> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .collect();
    let stores: Vec<_> = ops
        .iter()
        .filter_map(|op| match &op.kind {
            OpKind::RawStore { itemsize, .. } => Some(*itemsize),
            _ => None,
        })
        .collect();
    assert_eq!(stores, [1], "{}", graph.dump());
    assert!(
        !ops.iter()
            .any(|op| matches!(op.kind, OpKind::ArrayWrite { .. })),
        "{}",
        graph.dump()
    );
    let leaves: Vec<_> = ops
        .iter()
        .filter_map(|op| match &op.kind {
            OpKind::Call { target, .. } => target.path_segments()?.last().map(|s| s.to_string()),
            _ => None,
        })
        .collect();
    assert!(
        leaves.iter().any(|leaf| leaf == "ll_vec_as_ptr"),
        "{leaves:?}"
    );
    assert!(
        !leaves.iter().any(|leaf| leaf.contains("nonmoving_raw_ptr")),
        "{leaves:?}"
    );
}

/// A hash call followed by `rpyexc_occurred()` leaves its block through
/// `c_last_exception`, and the test is gone.
#[test]
fn key_hash_callbacks_leave_through_an_exception_exit() {
    let llbc = load_llbc(OBJECT_LLBC);
    for name in [
        "hash_key_checked",
        "object_key_for_checked",
        "object_key_for",
        "hash_item_space_checked",
        "hash_item_space",
    ] {
        let graph = lower_named_with_static_addrs(llbc, name, carrier_addrs())
            .unwrap_or_else(|err| panic!("{name} lowers: {err:?}"));
        let leaf = |kind: &OpKind| match kind {
            OpKind::Call { target, .. } => target.path_segments()?.last().map(|s| s.to_string()),
            _ => None,
        };
        let hashes: Vec<_> = graph
            .blocks
            .iter()
            .filter(|block| {
                block.operations.last().is_some_and(|op| {
                    matches!(
                        leaf(&op.kind).as_deref(),
                        Some("space_hash_w" | "ll_keyhash_custom")
                    )
                })
            })
            .collect();
        let [hash] = hashes.as_slice() else {
            panic!("{name}: one block ends in the hash call: {}", graph.dump());
        };
        assert_eq!(hash.exitswitch, Some(ExitSwitch::LastException), "{name}");
        assert!(
            hash.exits.iter().any(|link| link.catches_all_exceptions()),
            "{name}"
        );
        assert!(
            !graph
                .blocks
                .iter()
                .flat_map(|block| &block.operations)
                .any(|op| leaf(&op.kind).as_deref() == Some("rpyexc_occurred")),
            "{name}: {}",
            graph.dump()
        );
    }
}
