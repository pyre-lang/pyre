//! A lowered root bracket closes, in the crate that owns the guard and in a
//! crate that only imports it.
//!
//! The `Drop` of a `RootScope` is the bracket's `pop_roots`: it rewinds the
//! shadow stack to the length the matching `push_roots` captured. A lowering
//! that forwards past that terminator leaves the bracket open, and the slots
//! it pinned stay reachable for the life of the thread — every later
//! collection walks them, so a loop that opens one per iteration turns a
//! constant root set into a growing one.
//!
//! The close is spelled as a call taking the guard's save_point word rather
//! than a reference or two field reads, because a crate that imports
//! `RootScope` sees an opaque stub with no fields. Reading the fields would
//! confine the close to `pyre-object`, which is why `pyre_interpreter` is
//! checked here and not just `pyre_object`. The residual argument is Int so
//! the jitcode has no `cast_int_to_ptr` before the close.
//!
//! Two things make the close conditional on more than the `Drop` arm existing,
//! and each has a fixture below. The guard has to reach the dropping block:
//! liveness counts a `Drop` place as a use only because the close reads it, and
//! without that the binding survives only when the dropping block happens to be
//! lowered right after the defining one. And the guard has to be one this body
//! still owns: a drop the artefact stamps `Conditional` runs under an
//! initialisation flag it does not carry, so a guard the body moves out of
//! keeps its bracket open rather than rewinding a stack its new owner holds.
//!
//! A third case owes no close at all. `erased_root_bracket_guards` names the
//! brackets the lowering takes out of the jitcode entirely: those open nothing
//! and pin nothing, so there is no shadow stack to rewind. Every assertion here
//! is stated over the brackets that survive that pass, which is why the
//! fixtures below are bodies whose brackets it keeps.

use crate::common::{
    INTERPRETER_LLBC, JIT_LLBC, MODULE_LLBC, OBJECT_LLBC, artifacts_present, interpreter_llbc,
    load_llbc, module_llbc, object_llbc, object_root_stack_touching_paths, own_context,
    shared_context, with_llbc_link_read, with_llbc_link_state, with_llbc_link_state_many,
    with_llbc_link_write, with_shared_lowering, with_shared_lowering_many,
};
use majit_charon_reader::Llbc;
use majit_charon_reader::ullbc::{
    CallFunc, CallKind, FunId, JsonVal, Operand, PlaceKind, SwitchTargets, TermKind, TyRef,
    TypeDeclKind, Unstructured,
};
use majit_translate::CallPath;
use majit_translate::call::CallControl;
use majit_translate::codewriter::jtransform::{GraphTransformConfig, Transformer};
use majit_translate::front::mir::{
    LowerContext, RootStackState, apply_published_structs, discover_stack_param_slots_fns,
    erased_root_bracket_guards, harvest_published_structs, lower_fun_decl,
    lower_fun_decl_with_root_stack, lower_fun_decl_with_static_addrs,
    lower_fun_decl_with_static_addrs_and_root_stack, shadow_stack_erase_status,
};
use majit_translate::model::{CallFuncPtr, CallTarget, FunctionGraph, LinkArg, OpKind, ValueType};
use majit_translate::{ErrorCarrierSpec, HostStaticAddrs};
use std::sync::OnceLock;

/// The `PyError` carrier the product prepass configures
/// (`PYRE_ERROR_CARRIER`).
const ERROR_CARRIER: ErrorCarrierSpec<'static> = ErrorCarrierSpec {
    carrier_path: "pyre_interpreter::error::PyError",
    carrier_class: "error::PyErrorObject",
    carrier_wrappers: &[],
    to_exc_object: Some(&["pyre_interpreter", "error", "pyerror_to_exc_object"]),
    from_exc_object: Some(("PyError", "from_exc_object")),
};

fn fun_decl_named<'a>(llbc: &'a Llbc, leaf: &str) -> &'a majit_charon_reader::FunDecl {
    let suffix = format!("::{leaf}");
    llbc.iter_local_fns()
        .find(|fd| fd.item_meta.name_path_str().ends_with(&suffix))
        .unwrap_or_else(|| panic!("{leaf} present in the shipped LLBC"))
}

fn lower_fun(llbc: &Llbc, context: &LowerContext<'_>, leaf: &str) -> FunctionGraph {
    lower_fun_decl(context, fun_decl_named(llbc, leaf))
        .unwrap_or_else(|e| panic!("lower {leaf}: {e:?}"))
}

/// Body-carrying FunDecls from defining crates so an Opaque import of a
/// wrapper is a regular call into that crate's graph, matching the merged
/// program (`StructFieldRegistry::foreign_callables`).
fn extras_for(llbc: &'static Llbc) -> Vec<&'static Llbc> {
    match llbc.crate_name() {
        "pyre_interpreter" => vec![object_llbc()],
        "pyre_module" => vec![object_llbc(), interpreter_llbc()],
        _ => Vec::new(),
    }
}

fn context_with_extras(llbc: &'static Llbc, extras: &[&Llbc]) -> LowerContext<'static> {
    let mut context = own_context(llbc);
    for extra in extras {
        context.note_loaded_crate_bodies(extra);
    }
    context
}

/// Linked context with other crates' bodies noted. Separate from
/// `with_shared_lowering`'s bare cache: tests that use that helper must
/// not see the extras.
fn cached_linked_context(llbc: &'static Llbc) -> &'static LowerContext<'static> {
    match llbc.crate_name() {
        "pyre_interpreter" => {
            static SLOT: OnceLock<LowerContext<'static>> = OnceLock::new();
            SLOT.get_or_init(|| context_with_extras(llbc, &extras_for(llbc)))
        }
        "pyre_module" => {
            static SLOT: OnceLock<LowerContext<'static>> = OnceLock::new();
            SLOT.get_or_init(|| context_with_extras(llbc, &extras_for(llbc)))
        }
        other => panic!("linked LowerContext is per interpreter/module artefact, got {other}"),
    }
}

/// `with_shared_lowering`'s cached context does not record other crates'
/// bodies. Note them on a local context; the cached value is `&'static`
/// and not `Clone`.
fn with_linked_lowering<R>(llbc: &'static Llbc, f: impl FnOnce(&LowerContext<'_>) -> R) -> R {
    let extras = extras_for(llbc);
    if extras.is_empty() {
        with_shared_lowering(llbc, f)
    } else {
        // Empty snapshot list: `LowerContext::new` publishes stack effects
        // that must survive this helper, matching `ensure_link_baseline`.
        with_llbc_link_write(std::iter::empty::<&Llbc>(), || {
            let _ = cached_linked_context(llbc);
        });
        with_llbc_link_read(std::iter::once(llbc), || f(cached_linked_context(llbc)))
    }
}

fn lower_named(llbc: &'static Llbc, leaf: &str) -> FunctionGraph {
    with_linked_lowering(llbc, |ctx| lower_fun(llbc, ctx, leaf))
}

/// Same class-static bucket the production driver stamps
/// (`jit_fnaddr.rs jit_static_pytype_addrs`). `fuse_boxing_alloc` needs
/// a constant `ob_type` address to emit `NewWithVtable`; an empty
/// `HostStaticAddrs.pytypes` leaves `&LIST_TYPE` as a residual call.
fn lower_named_with_pytypes(
    llbc: &'static Llbc,
    leaf: &str,
    pytypes: &[(&str, i64)],
) -> FunctionGraph {
    with_linked_lowering(llbc, |ctx| {
        lower_fun_decl_with_static_addrs(
            ctx,
            fun_decl_named(llbc, leaf),
            HostStaticAddrs {
                pytypes,
                ..Default::default()
            },
        )
        .unwrap_or_else(|e| panic!("lower {leaf}: {e:?}"))
    })
}

/// True for either residual that rewinds a root bracket: the reference
/// close, and the word-ABI bridge whose argument is the guard's save_point
/// word.
fn is_close_leaf(s: &str) -> bool {
    s == "root_scope_close_word" || s == "root_scope_close"
}

/// Count calls whose path ends with `leaf`, over every block of the graph.
/// A request for `root_scope_close` also counts the word-ABI close leaf.
fn calls_to(graph: &FunctionGraph, leaf: &str) -> usize {
    graph
        .blocks
        .iter()
        .flat_map(|b| b.operations.iter())
        .filter(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => segments.last().is_some_and(|s| {
                if leaf == "root_scope_close" {
                    is_close_leaf(s)
                } else {
                    s == leaf
                }
            }),
            _ => false,
        })
        .count()
}

/// Calls that open, fill, read or close a root bracket.
const ROOT_BRACKET_LEAVES: &[&str] = &[
    "push_roots",
    "pin_root",
    "pin_roots",
    "pin_block",
    "publish",
    "publish_roots",
    "normalize",
    "normalize_roots",
    "shadow_stack_len",
    "shadow_stack_get",
    "shadow_stack_set",
    "shadow_stack_copy_range",
    "root_scope_close",
];

/// No call of a root bracket, nor of an `also` leaf, is left in the graph.
#[track_caller]
fn assert_no_root_bracket(graph: &FunctionGraph, name: &str, also: &[&str]) {
    let left: Vec<_> = ROOT_BRACKET_LEAVES
        .iter()
        .chain(also)
        .filter(|leaf| calls_to(graph, leaf) != 0)
        .collect();
    assert!(left.is_empty(), "{name} still calls {left:?}");
}

/// Run `f` on the interpreter artefact after pyre-object's root-stack effects
/// are published on it, the order the production driver uses.
fn with_object_effects(f: impl FnOnce(&'static Llbc, &LowerContext<'_>)) {
    if !artifacts_present(&[OBJECT_LLBC, INTERPRETER_LLBC]) {
        return;
    }
    let object = load_llbc(OBJECT_LLBC);
    let interpreter = load_llbc(INTERPRETER_LLBC);
    with_llbc_link_state(interpreter, || {
        let touching = object_root_stack_touching_paths().to_vec();
        interpreter.set_root_stack_effects(vec![object.crate_name().to_string()], touching);
        f(interpreter, &context_with_extras(interpreter, &[object]));
    });
}

/// `with_object_effects` for pyre-module, which also sees the interpreter's.
fn with_module_effects(f: impl FnOnce(&'static Llbc, &LowerContext<'_>)) {
    let object = load_llbc(OBJECT_LLBC);
    let interpreter = load_llbc(INTERPRETER_LLBC);
    let module = load_llbc(MODULE_LLBC);
    with_llbc_link_state_many(&[object, interpreter, module], || {
        let mut crates = Vec::new();
        let mut touching = Vec::new();
        for llbc in [object, interpreter, module] {
            llbc.set_root_stack_effects(crates.clone(), touching.clone());
            touching.extend(majit_translate::front::mir::harvest_root_stack_touching_paths(llbc));
            crates.push(llbc.crate_name().to_string());
        }
        f(module, &context_with_extras(module, &[object, interpreter]));
    });
}

fn assert_bracket_closes(llbc: &'static Llbc, leaf: &str) {
    let graph = lower_named(llbc, leaf);
    let opened = calls_to(&graph, "push_roots");
    let closed = calls_to(&graph, "root_scope_close_word");
    assert!(
        opened > 0,
        "{leaf} is the fixture for a lowered root bracket, but it opens none"
    );
    assert!(
        closed > 0,
        "{leaf} opens {opened} root bracket(s) and closes none: every slot the \
         bracket pins stays reachable for the life of the thread"
    );
}

#[test]
fn bracket_closes_for_each_caller_shape() {
    let cases: &[(&str, fn() -> &'static Llbc, &str)] = &[
        ("owns_guard", object_llbc, "w_tuple_items_copy_as_vec"),
        // `dir_names_update` publishes a `Vec` whose length is a runtime
        // value and reads the names dict from its caller's slot. Neither is
        // an offset from the depth the body opens at, so its bracket stays.
        ("imports_guard", interpreter_llbc, "dir_names_update"),
        // `pin_roots(args)` plus `get(base + i)` (cffi `do_call`,
        // `do_call_fargs`) is a compile-time offset bracket that
        // leftover-slice erasure takes out. `mmap_audit_new` loops
        // `pin_root` of a fresh `w_int_new` per value -- each allocation
        // must see the earlier ones rooted, so the run cannot be one
        // `pin_roots` -- the depth is not a compile-time offset and the
        // imported-crate close stays.
        ("module", module_llbc, "mmap_audit_new"),
    ];
    for (name, load, leaf) in cases {
        let llbc = load();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            assert_bracket_closes(llbc, leaf);
        }));
        if let Err(payload) = result {
            let msg = if let Some(s) = payload.downcast_ref::<String>() {
                s.clone()
            } else if let Some(s) = payload.downcast_ref::<&str>() {
                (*s).to_string()
            } else {
                "assertion failed".to_string()
            };
            panic!("case {name}: {msg}");
        }
    }
}

/// Residual `push_roots` returns the guard as its save_point Int. The close
/// takes that word as Int (`root_scope_close_word`); a Ref argument would
/// make jtransform insert `cast_int_to_ptr` of a non-GC word.
#[test]
fn close_takes_the_guard_word_as_int() {
    let cases: &[(&str, fn() -> &'static Llbc, &str)] = &[
        ("owns_guard", object_llbc, "w_tuple_items_copy_as_vec"),
        ("imports_guard", interpreter_llbc, "dir_names_update"),
        ("runtime_pin_loop", interpreter_llbc, "tuple_concat"),
    ];
    for (name, load, leaf) in cases {
        let llbc = load();
        let graph = lower_named(llbc, leaf);
        let mut found = 0usize;
        for op in graph.blocks.iter().flat_map(|b| &b.operations) {
            let OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                args,
                ..
            } = &op.kind
            else {
                continue;
            };
            if !segments
                .last()
                .is_some_and(|s| s == "root_scope_close_word")
            {
                continue;
            }
            found += 1;
            assert_eq!(args.len(), 1, "{name}/{leaf}: close has one arg");
            let arg = args[0]
                .as_variable()
                .unwrap_or_else(|| panic!("{name}/{leaf}: close arg is a variable"));
            let from_cast = graph.blocks.iter().flat_map(|b| &b.operations).any(|prev| {
                prev.result.as_ref() == Some(arg)
                    && match &prev.kind {
                        OpKind::UnaryOp { op, .. } => op == "cast_int_to_ptr",
                        OpKind::Call {
                            target: CallTarget::FunctionPath { segments, .. },
                            ..
                        } => segments.last().is_some_and(|s| s == "cast_int_to_ptr"),
                        _ => false,
                    }
            });
            assert!(
                !from_cast,
                "{name}/{leaf}: close arg is produced by cast_int_to_ptr"
            );
        }
        assert!(
            found > 0,
            "{name}/{leaf} is the fixture for a surviving root bracket, but it closes none"
        );
    }
}

/// Production copies the defining crate's field list onto an importer's
/// Opaque wrapper. The copy has to keep the unique scalar-word field so
/// identity can fire (`tyref_transparent_inner_value_type`).
#[test]
fn published_wrapper_on_jit_artefact_keeps_scalar_word_field() {
    if !artifacts_present(&[OBJECT_LLBC, JIT_LLBC]) {
        return;
    }
    let object = Llbc::load(OBJECT_LLBC).expect("load object llbc");
    let mut jit = Llbc::load(JIT_LLBC).expect("load jit llbc");
    let rows = harvest_published_structs(&object);
    let harvested = rows
        .iter()
        .filter(|row| row.path.ends_with("RootScope"))
        .map(|row| {
            (
                row.path.clone(),
                row.fields
                    .iter()
                    .map(|f| (f.name.clone(), format!("{}", f.ty)))
                    .collect::<Vec<_>>(),
            )
        })
        .collect::<Vec<_>>();
    apply_published_structs(&mut jit, &rows);
    let td = jit
        .iter_type_decls()
        .find(|td| td.item_meta.name_path().ends_with("::RootScope"))
        .expect("jit artefact names the wrapper");
    let fields = match &td.kind {
        TypeDeclKind::Struct(fields) => fields
            .iter()
            .map(|f| (f.name.clone(), format!("{:?}", f.ty)))
            .collect::<Vec<_>>(),
        other => {
            panic!(
                "jit wrapper after publish is {other:?}, harvested={harvested:?}, published={}",
                td.published_struct_copy
            )
        }
    };
    assert!(
        td.published_struct_copy,
        "jit wrapper is a published copy; harvested={harvested:?} fields={fields:?}"
    );
    assert!(
        td.is_repr_transparent(),
        "jit wrapper keeps repr(transparent); fields={fields:?}"
    );
    // The importer can already name PhantomData, in which case publishing
    // remaps the portable Path onto its local def id. Re-harvest to check
    // the resolved identity rather than requiring one particular encoding.
    let published = harvest_published_structs(&jit);
    let wrapper = published
        .iter()
        .find(|row| row.path.ends_with("::RootScope"))
        .expect("published wrapper remains a struct");
    let marker = wrapper
        .fields
        .iter()
        .find(|field| field.name.as_deref() == Some("_not_send"));
    let Some(marker) = marker else {
        panic!("published wrapper has no marker field; fields={fields:?}");
    };
    let ty = marker.ty.to_string();
    assert!(
        ty.contains("PhantomData") && ty.contains("Path"),
        "jit published marker resolves to PhantomData; marker={ty}, fields={fields:?}"
    );
}

/// A body whose guard is dropped several blocks away from where it is bound.
/// The binding reaches that block only through the drop block's `inputargs`,
/// which liveness supplies only because a `Drop` place counts as a use.
///
/// Stated over every body that has such a drop rather than against named
/// fixtures: the shapes the erasure keeps are not the ones it keeps tomorrow,
/// and a fixture list that goes empty asserts nothing while still passing.
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "release-only census over whole artefacts; run with `cargo test --release -p majit-translate --test interpreter_lowering`"
)]
fn bracket_closes_when_the_drop_is_not_adjacent_to_the_binding() {
    let llbc = object_llbc();
    with_shared_lowering(llbc, |context| {
        let mut bodies = 0usize;
        let root_stack_state = RootStackState::new(llbc);
        for fd in llbc.iter_local_fns() {
            let Some(body) = fd.unstructured() else {
                continue;
            };
            let erased = erased_root_bracket_guards(context, fd, &body, &root_stack_state);
            let moved = moved_out_locals(&body);
            let opens = opener_blocks(llbc, &body);
            let distant = guard_drop_sites(llbc, &body).any(|(bb, local)| {
                !moved.contains(&local)
                    && !erased.contains(&(local as usize))
                    && opens.get(&local).is_some_and(|open| *open != bb)
            });
            if !distant {
                continue;
            }
            bodies += 1;
            let Ok(graph) = lower_fun_decl_with_root_stack(context, fd, &root_stack_state) else {
                continue;
            };
            assert!(
                reachable_closes(&graph) > 0,
                "{} drops a surviving guard in a block that does not bind it and              lowers no close",
                fd.item_meta.name_path_str()
            );
        }
        assert!(
            bodies > 10,
            "only {bodies} bodies drop a surviving guard away from its binding; the          fixture population is too small to prove anything"
        );
    });
}

/// `local -> block` for each guard a `push_roots` call binds in this body.
fn opener_blocks(llbc: &Llbc, body: &Unstructured) -> std::collections::HashMap<u64, usize> {
    let mut out = std::collections::HashMap::new();
    for (i, bb) in body.body().iter().enumerate() {
        let Ok(TermKind::Call { call, .. }) = bb.term(llbc) else {
            continue;
        };
        let PlaceKind::Local(local) = call.dest.kind else {
            continue;
        };
        if ty_is_root_scope(llbc, &call.dest.ty) {
            out.insert(local, i);
        }
    }
    out
}

/// A bracket left open must belong to a guard the body moved out of, or to one
/// the erasure took out of the jitcode.
///
/// From the move onward the bracket is the new owner's, and rewinding it at
/// the moved-from local's `Drop` would truncate a shadow stack that owner is
/// still using — `DictOperationGuard::new` pins before it moves, so those pins
/// are what the rewind would drop. Charon stamps such a drop `Conditional`:
/// the destructor runs only if the place still holds a value, and the flag
/// that decides it is not in the artefact. "This body never moves the guard"
/// is the only proof of definite initialisation available, so a guard without
/// it keeps its bracket open.
///
/// An erased guard is the other way a drop lowers no close, and it is not a
/// retention: the bracket publishes nothing, so there is no slot to rewind.
///
/// Stated over every body that drops a guard rather than against named
/// fixtures: any other function that stops closing is the regression this
/// guards against, whatever it is called.
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "release-only census over whole artefacts; run with `cargo test --release -p majit-translate --test interpreter_lowering`"
)]
fn only_a_moved_out_or_erased_guard_keeps_its_bracket_open() {
    let llbc = object_llbc();
    with_shared_lowering(llbc, |context| {
        let mut dropping = 0usize;
        let root_stack_state = RootStackState::new(llbc);
        let mut left_open: Vec<String> = Vec::new();
        let mut moved_out = 0usize;
        for fd in llbc.iter_local_fns() {
            let Some(body) = fd.unstructured() else {
                continue;
            };
            if guard_drop_sites(llbc, &body).next().is_none() {
                continue;
            }
            dropping += 1;
            let Ok(graph) = lower_fun_decl_with_root_stack(context, fd, &root_stack_state) else {
                continue;
            };
            if calls_to(&graph, "root_scope_close_word") > 0 {
                continue;
            }
            let name = fd.item_meta.name_path().to_string();
            let moved = moved_out_locals(&body);
            let erased = erased_root_bracket_guards(context, fd, &body, &root_stack_state);
            let excused = guard_drop_sites(llbc, &body)
                .any(|(_, local)| moved.contains(&local) || erased.contains(&(local as usize)));
            assert!(
                excused,
                "{name} drops a root-bracket guard, lowers no close for it, and neither \
             moves the guard out nor has it erased: every slot the bracket pins \
             stays reachable for the life of the thread"
            );
            if guard_drop_sites(llbc, &body).any(|(_, local)| moved.contains(&local)) {
                moved_out += 1;
            }
            left_open.push(name);
        }
        assert!(
            dropping > 100,
            "only {dropping} bodies drop a guard; the artefact looks wrong, so a pass \
         here would prove nothing"
        );
        assert!(
            moved_out > 0,
            "no function left a bracket open by moving its guard out, so that case has \
         no live fixture and this test asserted nothing about it"
        );
    });
}

/// The locals this body moves out of.
fn moved_out_locals(body: &Unstructured) -> std::collections::HashSet<u64> {
    let mut moved = std::collections::HashSet::new();
    let mut stack: Vec<&serde_json::Value> = Vec::new();
    for bb in body.body() {
        stack.extend(bb.statements.iter().map(|st| st.kind_value()));
        stack.push(bb.terminator.kind_value());
    }
    while let Some(node) = stack.pop() {
        match node {
            serde_json::Value::Object(map) => {
                if let Some(local) = map
                    .get("Move")
                    .and_then(|place| place.get("kind"))
                    .and_then(|kind| kind.get("Local"))
                    .and_then(serde_json::Value::as_u64)
                {
                    moved.insert(local);
                }
                stack.extend(map.values());
            }
            serde_json::Value::Array(items) => stack.extend(items),
            _ => {}
        }
    }
    moved
}

/// Whether `ty` resolves to the root-bracket guard's own ADT.
fn ty_is_root_scope(llbc: &Llbc, ty: &TyRef) -> bool {
    let TyRef::Dedup { id } = ty else {
        return false;
    };
    llbc.dedup_to_adt_def_id(*id)
        .and_then(|def_id| llbc.type_by_id(def_id))
        .is_some_and(|decl| {
            decl.item_meta
                .name_path_str()
                .ends_with("gc_roots::RootScope")
        })
}

/// Most of the brackets that survive the erasure must actually close.
///
/// The per-fixture tests above pin named shapes; this pins the aggregate, so a
/// rewrite that starts bypassing the block a close sits in shows up as a
/// coverage drop rather than as silence. A rewrite that redirects a block's
/// exits deletes whatever the bypassed chain carried, and the close is not
/// exempt — measured, three bodies here lose one that way.
///
/// Both artefacts are counted. The erasure answers most of `pyre-object`'s
/// brackets, so that crate alone no longer carries a population large enough
/// for this to prove anything.
///
/// Each body lowers with the carrier the product build passes: the `Result`
/// rewrites that turn an `Err` return into a raise only run in full with it.
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "release-only census over whole artefacts; run with `cargo test --release -p majit-translate --test interpreter_lowering`"
)]
fn nearly_every_dropped_bracket_closes() {
    let object = object_llbc();
    let interpreter = interpreter_llbc();
    let object_ctx = shared_context(object);
    with_llbc_link_write(std::iter::empty::<&Llbc>(), || {
        let _ = cached_linked_context(interpreter);
    });
    with_llbc_link_read([object, interpreter], || {
        let interpreter_ctx = cached_linked_context(interpreter);
        let llbcs: [&'static Llbc; 2] = [object, interpreter];
        let ctxs: [&LowerContext<'static>; 2] = [object_ctx, interpreter_ctx];
        let mut work: Vec<(
            &'static Llbc,
            &LowerContext<'_>,
            &majit_charon_reader::ullbc::FunDecl,
            usize,
        )> = Vec::new();
        for (i, llbc) in llbcs.iter().enumerate() {
            let context = ctxs[i];
            let root_stack_state = RootStackState::new(llbc);
            for fd in llbc.iter_local_fns() {
                let Some(body) = fd.unstructured() else {
                    continue;
                };
                let want = owed_closes(context, llbc, fd, &body, &root_stack_state);
                if want == 0 {
                    continue;
                }
                work.push((*llbc, context, fd, want));
            }
        }
        let bodies = work.len();
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(work.len().max(1));
        let chunk = work.len().div_ceil(threads).max(1);
        let results = std::thread::scope(|scope| {
            let handles: Vec<_> = work
                .chunks(chunk)
                .map(|slice| {
                    scope.spawn(move || {
                        let mut closed = 0usize;
                        let mut short = Vec::new();
                        let mut unlowered = Vec::new();
                        for &(llbc, context, fd, want) in slice {
                            let state = RootStackState::new(llbc);
                            let addrs = HostStaticAddrs {
                                error_carrier: ERROR_CARRIER,
                                ..Default::default()
                            };
                            let graph = match lower_fun_decl_with_static_addrs_and_root_stack(
                                context, fd, addrs, &state,
                            ) {
                                Ok(graph) => graph,
                                Err(error) => {
                                    unlowered
                                        .push(format!("{}: {error}", fd.item_meta.name_path()));
                                    continue;
                                }
                            };
                            if reachable_closes(&graph) >= want {
                                closed += 1;
                            } else {
                                short.push(fd.item_meta.name_path().to_string());
                            }
                        }
                        (closed, short, unlowered)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("census worker"))
                .collect::<Vec<_>>()
        });
        let closed: usize = results.iter().map(|(c, ..)| *c).sum();
        let (short, unlowered): (Vec<_>, Vec<_>) =
            results.into_iter().map(|(_, s, u)| (s, u)).unzip();
        let (short, unlowered) = (short.concat(), unlowered.concat());
        assert!(
            bodies > 100,
            "only {bodies} bodies drop a surviving guard; the artefact looks wrong, so \
         a pass here would prove nothing"
        );
        assert!(
            closed * 100 >= bodies * 95,
            "only {closed} of {bodies} guard-dropping bodies close every bracket they \
         drop; short: {short:?}; not lowered: {unlowered:#?}"
        );
    });
}

/// The closes a body owes: one per drop of an unmoved, unerased guard, counting
/// only the drops the front lowers. A cleanup-only drop is not one of them —
/// the front does not follow `on_unwind`.
fn owed_closes(
    context: &LowerContext<'_>,
    llbc: &Llbc,
    fd: &majit_charon_reader::ullbc::FunDecl,
    body: &Unstructured,
    root_stack_state: &RootStackState,
) -> usize {
    let moved = moved_out_locals(body);
    let erased = erased_root_bracket_guards(context, fd, body, root_stack_state);
    let live = reachable_without_unwind(llbc, body);
    guard_drop_sites(llbc, body)
        .filter(|(bb, local)| {
            live[*bb] && !moved.contains(local) && !erased.contains(&(*local as usize))
        })
        .count()
}

/// `(block, local)` for every drop of a root-bracket guard, moved or not.
fn guard_drop_sites<'a>(
    llbc: &'a Llbc,
    body: &'a Unstructured,
) -> impl Iterator<Item = (usize, u64)> + 'a {
    body.body().iter().enumerate().filter_map(move |(i, bb)| {
        let Ok(TermKind::Drop { place, .. }) = bb.term(llbc) else {
            return None;
        };
        let PlaceKind::Local(local) = place.kind else {
            return None;
        };
        ty_is_root_scope(llbc, &place.ty).then_some((i, local))
    })
}

/// Trailing-segment suffix, matching `Llbc::local_fn`.
fn name_path_ends_with(path: &str, suffix: &str) -> bool {
    path == suffix || path.ends_with(&format!("::{suffix}"))
}

/// Locals whose Call dest the MIR front folds to a constant bool
/// (`jit::we_are_jitted` → true, `majit_gc::gc_alloc_failed_pending` → false).
fn folded_switch_bools(llbc: &Llbc, body: &Unstructured) -> Vec<Option<bool>> {
    let mut folded = Vec::new();
    for bb in body.body() {
        let Ok(TermKind::Call { call, .. }) = bb.term(llbc) else {
            continue;
        };
        let PlaceKind::Local(n) = call.dest.kind else {
            continue;
        };
        let CallFunc::Regular(reg) = &call.func else {
            continue;
        };
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            continue;
        };
        let Some(decl) = llbc.fn_by_id(*id) else {
            continue;
        };
        let path = decl.item_meta.name_path_str();
        let value = if name_path_ends_with(&path, "jit::we_are_jitted") {
            true
        } else if name_path_ends_with(&path, "majit_gc::gc_alloc_failed_pending") {
            false
        } else {
            continue;
        };
        let idx = n as usize;
        if idx >= folded.len() {
            folded.resize(idx + 1, None);
        }
        folded[idx] = Some(value);
    }
    folded
}

/// Whether a `SwitchInt` arm scalar is the integer 0. `None` if the JSON
/// is not a scalar we can read.
fn switch_int_arm_is_zero(scalar: &JsonVal) -> Option<bool> {
    if let Some(b) = scalar.get("Bool").and_then(serde_json::Value::as_bool) {
        return Some(!b);
    }
    let inner = scalar.get("Scalar").or_else(|| scalar.get("Integer"))?;
    let obj = inner.as_object()?;
    for payload in obj.values() {
        let value = match payload {
            serde_json::Value::Array(items) if items.len() >= 2 => &items[1],
            other => other,
        };
        if let Some(n) = value.as_i64() {
            return Some(n == 0);
        }
        if let Some(n) = value.as_u64() {
            return Some(n == 0);
        }
        if let Some(text) = value.as_str() {
            return text.parse::<i128>().ok().map(|n| n == 0);
        }
        if let Some(b) = value.as_bool() {
            return Some(!b);
        }
    }
    None
}

/// Target of the 0 arm, or `default` when every readable arm is nonzero.
/// `None` when no 0 arm is visible and at least one scalar is unreadable.
fn switch_int_zero_target(arms: &[(JsonVal, u64)], default: u64) -> Option<u64> {
    let mut zero = None;
    let mut unreadable = false;
    for (scalar, target) in arms {
        match switch_int_arm_is_zero(scalar) {
            Some(true) => zero = Some(*target),
            Some(false) => {}
            None => unreadable = true,
        }
    }
    if let Some(target) = zero {
        Some(target)
    } else if unreadable {
        None
    } else {
        Some(default)
    }
}

/// MIR blocks reachable from the entry without taking an unwind edge.
/// Blocks reachable only through the constant arm the MIR front folds away
/// (`gc_alloc_failed_pending()` is `false`, `we_are_jitted()` is `true`) owe
/// no close, because the lowered graph does not contain them.
fn reachable_without_unwind(llbc: &Llbc, body: &Unstructured) -> Vec<bool> {
    let folded = folded_switch_bools(llbc, body);
    let mut seen = vec![false; body.body().len()];
    let mut stack = vec![0usize];
    while let Some(b) = stack.pop() {
        if b >= seen.len() || seen[b] {
            continue;
        }
        seen[b] = true;
        let Ok(term) = body.body()[b].term(llbc) else {
            continue;
        };
        match term {
            TermKind::Goto { target }
            | TermKind::Call { target, .. }
            | TermKind::Assert { target, .. }
            | TermKind::Drop { target, .. } => stack.push(target as usize),
            TermKind::Switch { discr, targets } => {
                let folded_discr = match &discr {
                    Operand::Copy(place) | Operand::Move(place) => match place.kind {
                        PlaceKind::Local(n) => folded.get(n as usize).copied().flatten(),
                        _ => None,
                    },
                    _ => None,
                };
                match targets {
                    SwitchTargets::If(then_bb, else_bb) => match folded_discr {
                        Some(true) => stack.push(then_bb as usize),
                        Some(false) => stack.push(else_bb as usize),
                        None => stack.extend([then_bb as usize, else_bb as usize]),
                    },
                    SwitchTargets::SwitchInt(_, arms, default) => match folded_discr {
                        Some(true) => stack.push(default as usize),
                        Some(false) => match switch_int_zero_target(&arms, default) {
                            Some(target) => stack.push(target as usize),
                            None => {
                                stack.extend(arms.into_iter().map(|(_, t)| t as usize));
                                stack.push(default as usize);
                            }
                        },
                        None => {
                            stack.extend(arms.into_iter().map(|(_, t)| t as usize));
                            stack.push(default as usize);
                        }
                    },
                }
            }
            _ => {}
        }
    }
    seen
}

/// Closes in blocks the lowered graph can still reach. A close in a block a
/// rewrite orphaned is one the function no longer runs.
fn reachable_closes(graph: &FunctionGraph) -> usize {
    let mut seen = vec![false; graph.blocks.len()];
    let mut stack = vec![graph.startblock.0];
    let mut found = 0usize;
    while let Some(b) = stack.pop() {
        if b >= graph.blocks.len() || seen[b] {
            continue;
        }
        seen[b] = true;
        found += graph.blocks[b]
            .operations
            .iter()
            .filter(|op| {
                matches!(&op.kind,
                    OpKind::Call { target: CallTarget::FunctionPath { segments, .. }, .. }
                        if segments.last().is_some_and(|s| is_close_leaf(s)))
            })
            .count();
        stack.extend(graph.blocks[b].exits.iter().map(|e| e.target.0));
    }
    found
}

/// A bracket whose slots are all constant offsets from the body's own depth
/// leaves no shadow-stack call in the lowered graph, so a walk of the body
/// records its operations instead of a residual `push_roots`.
#[test]
fn a_constant_offset_bracket_is_scalar_replaced() {
    for name in [
        "w_range_iter_one_arg_new",
        "ll_listslice_inner",
        "ll_listslice_int",
        "install_ascii_items",
        "format_int_decimal",
    ] {
        assert_no_root_bracket(&lower_named(object_llbc(), name), name, &["base"]);
    }
    for name in [
        "eval_slice_index",
        // Pins across `tuple_iter_descr_next`.
        "zip_two_tuple_next",
        // Batch-publishes the operands and calls `eval_slice_index`, which is
        // stack-sensitive.
        "binary_slice_values_inner",
        // Pins its arguments one by one, then allocates.
        "createframe_obj",
        "get_and_call_function",
        "get_and_call_function_slow",
    ] {
        assert_no_root_bracket(&lower_named(interpreter_llbc(), name), name, &[]);
    }
}

/// `funccall_flat_from_args` pins 2..=6 slots per `match nargs` arm, so
/// the join after that match is `AtMerge`. A later `match nargs` with
/// matching suffix gets is the same scrutinee (`constfold.constant_diffuse`
/// / `rewire_link_for_known_exitswitch`). `set_add_value` is inlined by
/// BUILD_SET (`flatten.rs inline_call_targets::SET_ADD`).
#[test]
fn a_bracket_pinned_per_match_arm_is_scalar_replaced() {
    let llbc = interpreter_llbc();
    with_llbc_link_state(llbc, || {
        for (name, also) in [
            ("funccall_flat_from_args", "get"),
            ("set_add_value", "base"),
        ] {
            let fd = fun_decl_named(llbc, name);
            let body = fd.unstructured().expect("an unstructured body");
            assert_eq!(
                shadow_stack_erase_status(llbc, fd, &body),
                Ok(true),
                "{name}"
            );
            assert_no_root_bracket(&lower_named(llbc, name), name, &[also]);
        }
    });
}

/// A body that opens, pins, and closes on every return is depth-neutral, so
/// a caller can erase its own bracket around the call.
#[test]
fn a_body_that_closes_on_every_return_is_depth_neutral() {
    for (llbc, name) in [
        (object_llbc(), "::ll_listslice_inner"),
        (interpreter_llbc(), "::eval_slice_index"),
    ] {
        with_llbc_link_state(llbc, || {
            majit_translate::front::mir::ensure_stack_sensitive_fns(llbc);
            let names = majit_translate::front::mir::discover_depth_neutral_fns(llbc);
            assert!(
                names
                    .iter()
                    .any(|id| id.split('|').next().is_some_and(|n| n.ends_with(name))),
                "{name} must be depth-neutral, got {names:?}"
            );
        });
    }
}

/// The linked translation publishes `pyre-object`'s sensitive set onto
/// the interpreter artefact. Inner still erases: its object callees that
/// open-and-close a `RootScope` are depth-neutral, not a name exemption.
/// Harvested strings are `scope_owner_identity`.
#[test]
fn binary_slice_values_inner_erases_with_linked_object_sensitive_set() {
    let object = load_llbc(OBJECT_LLBC);
    let interpreter = load_llbc(INTERPRETER_LLBC);
    with_llbc_link_state(object, || {
        with_llbc_link_state(interpreter, || {
            let context = context_with_extras(interpreter, &[object]);
            let (mut sensitive, mut leaves, mut params, mut ret_idx, mut observes, mut neutral) =
                majit_translate::front::mir::discover_stack_fn_effects(object);
            object.register_stack_sensitive_fns(sensitive.iter().cloned());
            object.register_stack_observes_fns(observes.iter().cloned());
            object.register_stack_leaves_above_fns(leaves.iter().cloned());
            object.register_stack_param_slots_fns(params.iter().cloned());
            object.register_stack_returns_index_fns(ret_idx.iter().cloned());
            object.register_stack_depth_neutral_fns(neutral.iter().cloned());
            interpreter.register_stack_sensitive_fns(sensitive.iter().cloned());
            interpreter.register_stack_observes_fns(observes.iter().cloned());
            interpreter.register_stack_depth_neutral_fns(neutral.iter().cloned());
            interpreter.register_stack_leaves_above_fns(leaves.iter().cloned());
            interpreter.register_stack_param_slots_fns(params.iter().cloned());
            interpreter.register_stack_returns_index_fns(ret_idx.iter().cloned());
            let (sens, more_leaves, more_params, more_ret, more_observes, more_neutral) =
                majit_translate::front::mir::discover_stack_fn_effects(interpreter);
            sensitive.extend(sens);
            observes.extend(more_observes);
            leaves.extend(more_leaves);
            params.extend(more_params);
            ret_idx.extend(more_ret);
            neutral.extend(more_neutral);
            interpreter.register_stack_sensitive_fns(sensitive);
            interpreter.register_stack_observes_fns(observes);
            interpreter.register_stack_leaves_above_fns(leaves);
            interpreter.register_stack_param_slots_fns(params);
            interpreter.register_stack_returns_index_fns(ret_idx);
            interpreter.register_stack_depth_neutral_fns(neutral);
            interpreter.mark_stack_sensitive_fns_complete();
            let graph = lower_fun(interpreter, &context, "binary_slice_values_inner");
            assert_no_root_bracket(&graph, "binary_slice_values_inner", &[]);
        })
    });
}

/// `scope_owner_identity` splits the `<Impl>` homonyms that
/// `ItemMeta::name_path` collapses. `GraphAnalyzer.analyze_direct_call`
/// / `DependencyTracker` key by graph, never by a rendered name.
#[test]
fn stack_effect_identity_splits_impl_homonyms() {
    use majit_translate::front::mir::scope_owner_identity;
    let object = object_llbc();
    assert_scope_owner_identity_injective(object, "pyre-object");
    let get_ids: Vec<String> = object
        .iter_local_fns()
        .filter(|fd| fd.body.is_some())
        .filter(|fd| {
            let path = fd.item_meta.name_path_str();
            path.ends_with("::get") && path.contains("gc_roots::<Impl>")
        })
        .map(|fd| scope_owner_identity(object, fd))
        .collect();
    let mut unique = get_ids.clone();
    unique.sort();
    unique.dedup();
    assert_eq!(
        unique.len(),
        get_ids.len(),
        "gc_roots::<Impl>::get identities must be injective, got {get_ids:?}"
    );
    let root_scope = unique
        .iter()
        .find(|id| {
            id.starts_with("pyre_object::gc_roots::<impl pyre_object::gc_roots::RootScope>::get|")
        })
        .cloned();
    let rooted_items = unique
        .iter()
        .find(|id| {
            id.starts_with("pyre_object::gc_roots::<impl pyre_object::gc_roots::RootedItems>::get|")
        })
        .cloned();
    let rooted_once = unique
        .iter()
        .find(|id| {
            id.starts_with(
                "pyre_object::gc_roots::<impl pyre_object::gc_roots::RootedOnceRef>::get|",
            )
        })
        .cloned();
    assert!(
        root_scope.is_some(),
        "missing RootScope identity in {unique:?}"
    );
    assert!(
        rooted_items.is_some(),
        "missing RootedItems identity in {unique:?}"
    );
    assert!(
        rooted_once.is_some(),
        "missing RootedOnceRef identity in {unique:?}"
    );
    assert_ne!(root_scope, rooted_items);
    assert_ne!(root_scope, rooted_once);
    assert_ne!(rooted_items, rooted_once);
    let interpreter = interpreter_llbc();
    assert_scope_owner_identity_injective(interpreter, "pyre-interpreter");
    assert_scope_owner_identity_injective(module_llbc(), "pyre-module");
    let release_ids: Vec<String> = interpreter
        .iter_local_fns()
        .filter(|fd| fd.body.is_some())
        .filter(|fd| {
            let path = fd.item_meta.name_path_str();
            path.ends_with("::release") && path.contains("baseobjspace::<Impl>")
        })
        .map(|fd| scope_owner_identity(interpreter, fd))
        .collect();
    let mut unique_release = release_ids.clone();
    unique_release.sort();
    unique_release.dedup();
    assert_eq!(
        unique_release.len(),
        release_ids.len(),
        "baseobjspace::<Impl>::release identities must be injective, got {release_ids:?}"
    );
    let simple_buf = unique_release
        .iter()
        .find(|id| {
            id.starts_with(
                "pyre_interpreter::baseobjspace::<impl pyre_interpreter::baseobjspace::SimpleBufferBytes>::release|",
            )
        })
        .cloned();
    let lock = unique_release
        .iter()
        .find(|id| {
            id.starts_with(
                "pyre_interpreter::baseobjspace::<impl pyre_interpreter::baseobjspace::Lock>::release|",
            )
        })
        .cloned();
    assert!(
        simple_buf.is_some(),
        "missing SimpleBufferBytes identity in {unique_release:?}"
    );
    assert!(
        lock.is_some(),
        "missing Lock identity in {unique_release:?}"
    );
    assert_ne!(simple_buf, lock);
    let saturating: Vec<String> = object
        .iter_local_fns()
        .filter(|fd| fd.body.is_some())
        .filter(|fd| fd.item_meta.name_path_str().ends_with("::saturating_add"))
        .map(|fd| scope_owner_identity(object, fd))
        .collect();
    let mut unique_sat = saturating.clone();
    unique_sat.sort();
    unique_sat.dedup();
    assert_eq!(
        unique_sat.len(),
        saturating.len(),
        "saturating_add identities must be injective, got {saturating:?}"
    );
    assert!(
        saturating.len() >= 2,
        "expected at least two saturating_add bodies, got {saturating:?}"
    );
    assert!(
        unique_sat
            .iter()
            .any(|id| id.starts_with("core::num::<impl usize>::saturating_add|")),
        "missing usize saturating_add in {unique_sat:?}"
    );
    assert!(
        unique_sat
            .iter()
            .any(|id| id.starts_with("core::num::<impl i64>::saturating_add|")),
        "missing i64 saturating_add in {unique_sat:?}"
    );
    let drops: Vec<String> = object
        .iter_local_fns()
        .filter(|fd| fd.body.is_some())
        .filter(|fd| {
            let path = fd.item_meta.name_path_str();
            path.ends_with("::drop_in_place") || path.contains("drop_in_place")
        })
        .map(|fd| scope_owner_identity(object, fd))
        .collect();
    let mut unique_drops = drops.clone();
    unique_drops.sort();
    unique_drops.dedup();
    assert_eq!(
        unique_drops.len(),
        drops.len(),
        "drop_in_place identities must be injective, got {drops:?}"
    );
    assert!(
        unique_drops
            .iter()
            .any(|id| id.starts_with("core::ptr::drop_in_place|")),
        "missing core::ptr::drop_in_place in {unique_drops:?}"
    );
    assert!(
        unique_drops
            .iter()
            .any(|id| id.contains("::<impl ") && id.contains("::drop_in_place|")),
        "missing impl drop_in_place in {unique_drops:?}"
    );
    let cell_checks: Vec<String> = interpreter
        .iter_local_fns()
        .filter(|fd| fd.body.is_some())
        .filter(|fd| {
            let path = fd.item_meta.name_path_str();
            path == "pyre_interpreter::call::_" || path.starts_with("pyre_interpreter::call::_#")
        })
        .map(|fd| scope_owner_identity(interpreter, fd))
        .collect();
    let mut unique_cell_checks = cell_checks.clone();
    unique_cell_checks.sort();
    unique_cell_checks.dedup();
    assert_eq!(
        unique_cell_checks.len(),
        cell_checks.len(),
        "call `_` identities must be injective, got {cell_checks:?}"
    );
    assert!(
        unique_cell_checks
            .iter()
            .any(|id| id.starts_with("pyre_interpreter::call::_|")),
        "missing call::_ in {unique_cell_checks:?}"
    );
    assert!(
        unique_cell_checks
            .iter()
            .any(|id| id.starts_with("pyre_interpreter::call::_#1|")),
        "missing call::_#1 in {unique_cell_checks:?}"
    );
    let extern_root_scope: Vec<String> = interpreter
        .iter_fun_decls()
        .filter(|fd| {
            let path = fd.item_meta.name_path_str();
            path.contains("gc_roots::<Impl>") && path.ends_with("::get")
        })
        .map(|fd| scope_owner_identity(interpreter, fd))
        .filter(|id| id.contains("RootScope"))
        .collect();
    let Some(local) = root_scope.as_ref() else {
        panic!("RootScope::get local identity missing");
    };
    assert!(
        extern_root_scope.iter().any(|id| id == local),
        "extern RootScope::get {extern_root_scope:?} must equal defining {local}"
    );
    eprintln!("identity RootScope::get = {local}");
    eprintln!(
        "identity RootedItems::get = {}",
        rooted_items.as_deref().unwrap_or("-")
    );
    eprintln!(
        "identity RootedOnceRef::get = {}",
        rooted_once.as_deref().unwrap_or("-")
    );
    eprintln!(
        "identity SimpleBufferBytes::release = {}",
        simple_buf.as_deref().unwrap_or("-")
    );
    eprintln!(
        "identity Lock::release = {}",
        lock.as_deref().unwrap_or("-")
    );
    for (i, id) in saturating.iter().take(2).enumerate() {
        eprintln!("identity saturating_add[{i}] = {id}");
    }
    for (i, id) in drops.iter().take(2).enumerate() {
        eprintln!("identity drop_in_place[{i}] = {id}");
    }
    for (i, id) in cell_checks.iter().take(2).enumerate() {
        eprintln!("identity call::_[{i}] = {id}");
    }
    eprintln!("identity RootScope::get extern = {local}");
}

fn assert_scope_owner_identity_injective(llbc: &Llbc, crate_label: &str) {
    use std::collections::BTreeMap;
    let mut groups: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    for fd in llbc.iter_local_fns().filter(|fd| fd.body.is_some()) {
        let identity = majit_translate::front::mir::scope_owner_identity(llbc, fd);
        let segs = format!("{:?}", fd.item_meta.name);
        groups
            .entry(identity)
            .or_default()
            .push((fd.item_meta.name_path(), segs));
    }
    let collisions: Vec<(String, Vec<(String, String)>)> = groups
        .into_iter()
        .filter(|(_, names)| names.len() > 1)
        .collect();
    if !collisions.is_empty() {
        eprintln!(
            "{crate_label} scope_owner_identity collision groups: {}",
            collisions.len()
        );
        for (identity, names) in &collisions {
            eprintln!("{crate_label} collision identity={identity}");
            for (name, segs) in names {
                eprintln!("{crate_label} collision body name={name} segs={segs}");
            }
        }
    }
    assert!(
        collisions.is_empty(),
        "{crate_label} scope_owner_identity collisions: {} groups",
        collisions.len()
    );
}

/// `|| shadow_stack_get(len)` after `pin_root` is a RootSlotGetter
/// closure. Publishing other crates' root-stack effects lets
/// `analyze_root_brackets` erase the bracket; the callee is the closure
/// `call`, not a `gc_roots` leaf, so lowering answers it from `get_sites`.
#[test]
fn a_captured_len_getter_lowers_once_root_stack_effects_are_published() {
    let object = load_llbc(OBJECT_LLBC);
    let interpreter = load_llbc(INTERPRETER_LLBC);
    with_llbc_link_state(interpreter, || {
        let mut crates = vec![object.crate_name().to_string()];
        let mut touching = object_root_stack_touching_paths().to_vec();
        crates.push(interpreter.crate_name().to_string());
        touching
            .extend(majit_translate::front::mir::harvest_root_stack_touching_paths(interpreter));
        interpreter.set_root_stack_effects(crates, touching);
        let context = context_with_extras(interpreter, &[object]);
        let graph = lower_fun(interpreter, &context, "type_get_annotations");
        assert!(
            !graph.blocks.is_empty(),
            "a captured-len getter must lower once root-stack effects are published"
        );
    });
}

/// `wrap_set_element_hash_error` reads `err.message_wtf8()` through
/// `PyError.0` (the GCREF handle). That field is not a slot index, so
/// harvest must not classify the body as ParamSlots.
#[test]
fn wrap_set_element_hash_error_is_not_param_slots() {
    let llbc = interpreter_llbc();
    let hits = discover_stack_param_slots_fns(llbc);
    let wrap = hits
        .iter()
        .filter(|(path, _)| path.ends_with("wrap_set_element_hash_error"))
        .collect::<Vec<_>>();
    assert!(
        wrap.is_empty(),
        "wrap_set_element_hash_error must not harvest as ParamSlots: {wrap:?}"
    );
}

fn residual_vec_rangefrom_index(kind: &OpKind) -> bool {
    let OpKind::Call {
        target:
            CallTarget::FunctionPath {
                segments,
                generic_rust_args,
                ..
            },
        ..
    } = kind
    else {
        return false;
    };
    let joined = segments.join("::");
    let gens = generic_rust_args.join(",");
    (joined.contains("RangeFrom") || gens.contains("RangeFrom"))
        && (segments.last().is_some_and(|s| s == "index") || joined.contains("::index"))
        && (joined.contains("Vec") || joined.contains("vec::"))
}

fn leftover_unsuffixed_getslice_rangefrom(kind: &OpKind) -> bool {
    let OpKind::Call {
        target: CallTarget::FunctionPath { segments, .. },
        ..
    } = kind
    else {
        return false;
    };
    segments.first().map(String::as_str) == Some("__getslice_rangefrom") && segments.len() < 2
}

fn residual_dict_operation_guard_ctor(kind: &OpKind) -> bool {
    match kind {
        OpKind::Call {
            target:
                CallTarget::SyntheticTransparentCtor {
                    name, owner_path, ..
                },
            ..
        } => {
            name.contains("DictOperationGuard")
                || owner_path.iter().any(|s| s.contains("DictOperationGuard"))
        }
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            ..
        } => {
            let joined = segments.join("::");
            joined.contains("DictOperationGuard") && joined.contains("synthetic-transparent-ctor")
        }
        _ => false,
    }
}

/// ULLBC terminator whose callee is `Vec::index` of a `RangeFrom`.
fn body_calls_vec_rangefrom_index(llbc: &Llbc, body: &Unstructured) -> bool {
    for bb in body.body() {
        let Ok(TermKind::Call { call, .. }) = bb.term(llbc) else {
            continue;
        };
        let CallFunc::Regular(reg) = &call.func else {
            continue;
        };
        let path = match &reg.kind {
            CallKind::Fun(FunId::Regular { id }) => llbc
                .fn_by_id(*id)
                .map(|fd| fd.item_meta.name_path())
                .unwrap_or_default(),
            _ => String::new(),
        };
        let gens = reg.generics.to_string();
        if (path.contains("RangeFrom") || gens.contains("RangeFrom"))
            && (path.contains("::index") || path.ends_with("index") || gens.contains("index"))
            && (path.contains("Vec") || path.contains("vec::") || gens.contains("Vec"))
        {
            return true;
        }
    }
    false
}

/// `Vec<*mut PyObject>[k..]` is `l[start:]` (`ll_listslice_startonly`).
/// An Int-banked header must not remain a residual `Vec::index` RangeFrom.
#[test]
fn object_vec_rangefrom_index_is_getslice_not_residual() {
    let llbcs: Vec<&'static Llbc> = vec![object_llbc(), interpreter_llbc()];
    assert!(
        !llbcs.is_empty(),
        "object or interpreter LLBC must be present"
    );
    with_shared_lowering_many(&llbcs, |ctxs| {
        let mut work: Vec<(
            &'static LowerContext<'static>,
            &majit_charon_reader::ullbc::FunDecl,
        )> = Vec::new();
        for (i, llbc) in llbcs.iter().enumerate() {
            let context = ctxs[i];
            for fd in llbc.iter_local_fns() {
                let Some(body) = fd.unstructured() else {
                    continue;
                };
                // `args.get(1..)` slices an object array from a start index.
                let known = fd.item_meta.name_path().ends_with("::struct_descr_new");
                if known || body_calls_vec_rangefrom_index(llbc, &body) {
                    work.push((context, fd));
                }
            }
        }
        assert!(
            !work.is_empty(),
            "no Vec::index RangeFrom callsite in object/interpreter LLBC"
        );
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(work.len().max(1));
        let chunk = work.len().div_ceil(threads).max(1);
        let hits = std::thread::scope(|scope| {
            let handles: Vec<_> =
                work.chunks(chunk)
                    .map(|slice| {
                        scope.spawn(move || {
                            let mut hits = Vec::new();
                            for &(context, fd) in slice {
                                let Ok(graph) = lower_fun_decl(context, fd) else {
                                    continue;
                                };
                                if graph.blocks.iter().flat_map(|block| &block.operations).any(
                                    |op| {
                                        residual_vec_rangefrom_index(&op.kind)
                                            || leftover_unsuffixed_getslice_rangefrom(&op.kind)
                                    },
                                ) {
                                    hits.push(fd.item_meta.name_path().to_string());
                                }
                            }
                            hits
                        })
                    })
                    .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().expect("rangefrom worker"))
                .collect::<Vec<_>>()
        });
        assert!(
            hits.is_empty(),
            "Vec::index RangeFrom of an object-pointer Vec must lower to a suffixed getslice, residual in {hits:?}"
        );
    });
}

/// jtransform mints `ll_listslice_startonly` from the suffixed marker.
/// A bare `__getslice_rangefrom` has no array identity and stays residual.
#[test]
fn object_vec_rangefrom_jtransform_rewrites_getslice_marker() {
    let llbc = interpreter_llbc();
    // `args.get(1..)` over `&[PyObjectRef]`.
    let lowered = lower_named(llbc, "struct_descr_new");
    let markers: Vec<_> = lowered
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter(|op| {
            matches!(&op.kind,
                OpKind::Call { target: CallTarget::FunctionPath { segments, .. }, .. }
                    if segments.first().map(String::as_str) == Some("__getslice_rangefrom")
                        && segments.len() == 2)
        })
        .cloned()
        .collect();
    let [marker] = markers.as_slice() else {
        panic!("expected one getslice marker with the object-array suffix, got {markers:?}");
    };
    // The marker alone: the body also calls two instances of
    // `Option::unwrap_or`, which one symbolic path cannot name.
    let mut graph = FunctionGraph::new("getslice_marker");
    let start = graph.startblock;
    for var in majit_translate::inline::op_variable_refs(&marker.kind) {
        graph.push_inputarg_var(start, var);
    }
    graph.block_mut(start).operations.push(marker.clone());
    graph.set_return(start, marker.result.clone());
    let mut cc = CallControl::new();
    let config = GraphTransformConfig::default();
    let mut transformer = Transformer::new(&config).with_callcontrol(&mut cc);
    let out = transformer.transform(&graph);
    let leftover: Vec<String> = out
        .graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if segments.first().map(String::as_str) == Some("__getslice_rangefrom") => {
                Some(segments.join("::"))
            }
            _ => None,
        })
        .collect();
    assert!(
        leftover.is_empty(),
        "jtransform must mint ll_listslice_startonly, leftover {leftover:?}"
    );
}

/// A raw `DictOperationGuard` ctor is Int SROA / a dummy, not a residual
/// fnaddr. `new0`..`new3` are looked inside; the leftover empty-arg ctor
/// is what pickle traced as a symbolic path.
#[test]
fn dict_operation_guard_ctor_is_not_a_residual_fnaddr() {
    let llbc = object_llbc();
    with_shared_lowering(llbc, |context| {
        let mut hits = Vec::new();
        for fd in llbc.iter_local_fns() {
            let path = fd.item_meta.name_path();
            if !path.contains("DictOperationGuard") {
                continue;
            }
            let Ok(graph) = lower_fun_decl(context, fd) else {
                continue;
            };
            if graph
                .blocks
                .iter()
                .flat_map(|block| &block.operations)
                .any(|op| residual_dict_operation_guard_ctor(&op.kind))
            {
                hits.push(path.to_string());
            }
        }
        assert!(
            hits.is_empty(),
            "DictOperationGuard ctor must not remain a residual call: {hits:?}"
        );
    });
}

/// `int_ll_newlist` is `@oopspec("newlist(length)")`. After jtransform the
/// call in `ll_listslice_int` is `new_array` of
/// `LIST_INT_ITEMS_ARRAY`, not a residual Call.
#[test]
fn ll_listslice_int_newlist_becomes_new_array() {
    let llbc = object_llbc();
    let graph = lower_named(llbc, "ll_listslice_int");
    let mut cc = CallControl::new();
    for op in graph.blocks.iter().flat_map(|b| &b.operations) {
        let OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            ..
        } = &op.kind
        else {
            continue;
        };
        if segments.last().is_some_and(|s| s == "int_ll_newlist") {
            cc.mark_oopspec(
                CallPath::from_segments(segments.iter().map(String::as_str)),
                "newlist(length)".to_string(),
            );
        }
    }
    let config = GraphTransformConfig::default();
    let mut transformer = Transformer::new(&config).with_callcontrol(&mut cc);
    let out = transformer.transform(&graph);
    let kinds: Vec<String> = out
        .graph
        .blocks
        .iter()
        .flat_map(|b| &b.operations)
        .filter_map(|op| match &op.kind {
            OpKind::NewArray { .. } => Some("NewArray".to_string()),
            OpKind::NewArrayClear { .. } => Some("NewArrayClear".to_string()),
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => Some(format!(
                "Call:{}",
                segments.last().cloned().unwrap_or_default()
            )),
            OpKind::CallResidual { .. } => Some("CallResidual".to_string()),
            _ => None,
        })
        .collect();
    let new_arrays = kinds.iter().filter(|k| *k == "NewArray").count();
    assert!(
        new_arrays > 0,
        "int_ll_newlist oopspec must become NewArray, ops={kinds:?} notes={:?}",
        out.notes
    );
    assert_eq!(
        calls_to(&out.graph, "int_ll_newlist"),
        0,
        "int_ll_newlist must not remain a residual call after newlist(length) rewrite"
    );
}

/// The public `ll_list_int_resize_hint_really` is the look_inside_iff
/// wrapper (`iff` / trampoline / `_orig_*`). `newlist(length)` lives in
/// the `_orig_` body, which is the graph a constant-capacity grow inlines.
/// After jtransform that call is `new_array`, and the `try_gc_write_barrier`
/// before `int_set_items` is the gctransform `ll_writebarrier` that must
/// not survive as a residual (a residual call forces the virtual list on
/// `list_append_subscr_fresh`).
#[test]
fn ll_list_int_resize_hint_really_newlist_becomes_new_array() {
    let llbc = object_llbc();
    let graph = lower_named(llbc, "_orig_ll_list_int_resize_hint_really");
    let mut pre_calls: Vec<String> = Vec::new();
    let mut newlist_result_tys: Vec<String> = Vec::new();
    let mut cc = CallControl::new();
    for op in graph.blocks.iter().flat_map(|b| &b.operations) {
        let OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            result_ty,
            ..
        } = &op.kind
        else {
            continue;
        };
        let Some(leaf) = segments.last() else {
            continue;
        };
        pre_calls.push(leaf.clone());
        if leaf == "int_ll_newlist" {
            newlist_result_tys.push(format!("{result_ty:?}"));
        }
        let spec = match leaf.as_str() {
            "int_ll_newlist" => Some("newlist(length)"),
            "ll_list_int_set_items" => Some("list.int_set_items(l, items)"),
            "ll_list_int_items" => Some("list.int_items(l)"),
            "ll_list_int_set_len" => Some("list.int_set_len(l, n)"),
            "ll_list_int_length" => Some("list.int_len(l)"),
            _ => None,
        };
        if let Some(spec) = spec {
            cc.mark_oopspec(
                CallPath::from_segments(segments.iter().map(String::as_str)),
                spec.to_string(),
            );
        }
    }
    let config = GraphTransformConfig::default();
    let mut transformer = Transformer::new(&config).with_callcontrol(&mut cc);
    let out = transformer.transform(&graph);
    let kinds: Vec<String> = out
        .graph
        .blocks
        .iter()
        .flat_map(|b| &b.operations)
        .filter_map(|op| match &op.kind {
            OpKind::NewArray { .. } => Some("NewArray".to_string()),
            OpKind::NewArrayClear { .. } => Some("NewArrayClear".to_string()),
            OpKind::FieldWrite { field, .. } => Some(format!("FieldWrite:{}", field.name)),
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => Some(format!(
                "Call:{}",
                segments.last().cloned().unwrap_or_default()
            )),
            OpKind::CallResidual {
                funcptr: CallFuncPtr::Value(fp),
                ..
            } => {
                let path = out
                    .graph
                    .blocks
                    .iter()
                    .flat_map(|b| &b.operations)
                    .find_map(|def| {
                        if def.result.as_ref() == Some(fp) {
                            match &def.kind {
                                OpKind::ConstFnAddr { path, .. } => Some(path.clone()),
                                _ => None,
                            }
                        } else {
                            None
                        }
                    })
                    .unwrap_or_else(|| "unknown".into());
                Some(format!("CallResidual:{path}"))
            }
            OpKind::CallResidual { .. } => Some("CallResidual".to_string()),
            _ => None,
        })
        .collect();
    assert!(
        kinds.iter().any(|k| k == "NewArray"),
        "int_ll_newlist oopspec must become NewArray, pre_calls={pre_calls:?} \
         newlist_result_tys={newlist_result_tys:?} ops={kinds:?} notes={:?}",
        out.notes
    );
    assert_eq!(
        calls_to(&out.graph, "int_ll_newlist"),
        0,
        "int_ll_newlist must not remain a residual call after newlist(length) rewrite"
    );
    assert_eq!(
        calls_to(&out.graph, "try_gc_write_barrier") + calls_to(&out.graph, "list_write_barrier"),
        0,
        "the barrier before int_set_items must drop, pre_calls={pre_calls:?} \
         ops={kinds:?} notes={:?}",
        out.notes
    );
    assert!(
        kinds
            .iter()
            .all(|k| { !k.contains("list_write_barrier") && !k.contains("try_gc_write_barrier") }),
        "write barrier must not survive as CallResidual, pre_calls={pre_calls:?} \
         ops={kinds:?} notes={:?}",
        out.notes
    );
}

/// Production `apply_harvested_funcobj_hints` is what the codewriter
/// consults for `newlist(length)`. The sibling test injects
/// `mark_oopspec` on the exact CallPath; this one only stamps harvested
/// `oopspec:` tokens, which is the path `list_append_subscr_fresh` takes.
#[test]
fn harvested_int_ll_newlist_oopspec_becomes_new_array() {
    let llbc = object_llbc();
    let harvested =
        majit_translate::front::llbc_hints::harvest_hints_from_llbcs(std::slice::from_ref(llbc));
    let newlist_keys: Vec<(String, Vec<String>)> = harvested
        .iter()
        .filter(|(k, hints)| {
            k.contains("int_ll_newlist") || hints.iter().any(|h| h.starts_with("oopspec:newlist"))
        })
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let graph = lower_named(llbc, "_orig_ll_list_int_resize_hint_really");
    let mut cc = CallControl::new();
    for (path_str, hints) in &harvested {
        if hints.iter().all(|h| !h.starts_with("oopspec:")) {
            continue;
        }
        // `apply_harvested_funcobj_hints` / `free_function_alias_paths`
        // register the crate-stripped harvest key and the defining-crate
        // spelling the callsite uses (`pyre_object::listobject::…`).
        let stripped: Vec<&str> = path_str.split("::").collect();
        cc.mark_decorator_hints(&CallPath::from_segments(stripped.iter().copied()), hints);
        let mut crate_prefixed = vec!["pyre_object"];
        crate_prefixed.extend(stripped.iter().copied());
        cc.mark_decorator_hints(&CallPath::from_segments(crate_prefixed), hints);
    }
    let mut oopspec_hits: Vec<String> = Vec::new();
    let mut newlist_result_tys: Vec<String> = Vec::new();
    for op in graph.blocks.iter().flat_map(|b| &b.operations) {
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
        if *leaf == "int_ll_newlist" {
            newlist_result_tys.push(format!("{result_ty:?}"));
            oopspec_hits.push(format!(
                "{} -> {:?}",
                segments.join("::"),
                cc.get_oopspec(target)
            ));
        }
    }
    let config = GraphTransformConfig::default();
    let mut transformer = Transformer::new(&config).with_callcontrol(&mut cc);
    let out = transformer.transform(&graph);
    let kinds: Vec<String> = out
        .graph
        .blocks
        .iter()
        .flat_map(|b| &b.operations)
        .filter_map(|op| match &op.kind {
            OpKind::NewArray { .. } => Some("NewArray".to_string()),
            OpKind::NewArrayClear { .. } => Some("NewArrayClear".to_string()),
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => Some(format!(
                "Call:{}",
                segments.last().cloned().unwrap_or_default()
            )),
            OpKind::CallResidual { .. } => Some("CallResidual".to_string()),
            _ => None,
        })
        .collect();
    assert!(
        kinds.iter().any(|k| k == "NewArray"),
        "harvested newlist(length) must become NewArray, newlist_keys={newlist_keys:?} \
         oopspec_hits={oopspec_hits:?} newlist_result_tys={newlist_result_tys:?} \
         ops={kinds:?} notes={:?}",
        out.notes
    );
}

/// `gil.py GILThreadLocals.gil_ready` is a harvested `_alloc_flavor_ = raw`
/// `static mut`. The Global emits an Address-stamped ConstRefAddr and
/// `__cast_instance_intrinsic` onto the class root so getattr of
/// `gil_ready` annotates; the instance pointer is int-kinded
/// (`descr.py get_type_flag` of a raw Ptr).
#[test]
fn orig_gil_ready_word_static_is_int_banked_address() {
    let llbc = object_llbc();
    let harvested = majit_translate::front::llbc_hints::harvest_alloc_flavor_raw_from_llbcs(
        std::slice::from_ref(llbc),
    );
    assert!(
        harvested.iter().any(|s| s.contains("GilReadyState")),
        "harvested flavor set must include GilReadyState, got {harvested:?}"
    );
    let graph = with_shared_lowering(llbc, |ctx| {
        lower_fun_decl_with_static_addrs(
            ctx,
            fun_decl_named(llbc, "gil_ready_word"),
            HostStaticAddrs {
                refs: &[("gil_ready::GIL_READY_STATE", 0x1111)],
                ..Default::default()
            },
        )
        .unwrap_or_else(|e| panic!("lower gil_ready_word: {e:?}"))
    });
    let mut const_ref = Vec::new();
    let mut casts = 0usize;
    let mut cast_kind = None;
    for op in graph.blocks.iter().flat_map(|b| &b.operations) {
        match &op.kind {
            OpKind::ConstRefAddr(addr) => {
                let ct = op.result.as_ref().map(FunctionGraph::concretetype_of);
                let ll = op.result.as_ref().and_then(|v| v.concretetype());
                const_ref.push((*addr, ct, ll));
            }
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                result_ty,
                ..
            } if segments.last().map(String::as_str) == Some("__cast_instance_intrinsic") => {
                casts += 1;
                cast_kind = Some((
                    op.result.as_ref().map(FunctionGraph::concretetype_of),
                    result_ty.clone(),
                ));
            }
            _ => {}
        }
    }
    assert_eq!(
        const_ref
            .iter()
            .map(|(addr, _, _)| *addr)
            .collect::<Vec<_>>(),
        vec![0x1111],
        "gil_ready_word must load GIL_READY_STATE as ConstRefAddr: {const_ref:?} graph={graph:?}"
    );
    assert!(
        const_ref.iter().any(|(_, ct, ll)| {
            *ct == Some(majit_translate::ConcreteType::Signed)
                && matches!(
                    ll,
                    Some(majit_translate::translator::rtyper::lltypesystem::lltype::LowLevelType::Address)
                )
        }),
        "GIL_READY_STATE address word must be llmemory.Address, got {const_ref:?} graph={graph:?}"
    );
    assert_eq!(
        casts, 1,
        "raw-flavor STRUCT static wraps as the class instance: {graph:?}"
    );
    assert_eq!(
        cast_kind,
        Some((
            Some(majit_translate::ConcreteType::Signed),
            majit_translate::ValueType::Int
        )),
        "raw instance pointer is int-kinded: {graph:?}"
    );
}

/// `jtransform.py rewrite_op_getfield` of `gil_ready?` is
/// `-live-` + `record_quasiimmut_field` + `getfield_*_pure`. A residual
/// Call of the static field would leave the sub-walk with a symbolic
/// fnaddr (`get_jitcode_shell_falls_back_to_symbolic_fnaddr`).
#[test]
fn orig_gil_ready_word_transforms_to_quasiimmut_field_read() {
    let llbc = object_llbc();
    let ranks = majit_translate::front::llbc_hints::harvest_immutable_fields_from_llbcs(
        std::slice::from_ref(llbc),
    );
    assert!(
        ranks.get("GilReadyState").is_some_and(|fields| {
            fields
                .iter()
                .any(|(name, rank)| name == "gil_ready" && rank.is_quasi_immutable())
        }),
        "harvested _immutable_fields_ for GilReadyState: {:?}",
        ranks.get("GilReadyState")
    );
    let flavors = majit_translate::front::llbc_hints::harvest_alloc_flavor_raw_from_llbcs(
        std::slice::from_ref(llbc),
    );
    let graph = with_shared_lowering(llbc, |ctx| {
        lower_fun_decl_with_static_addrs(
            ctx,
            fun_decl_named(llbc, "gil_ready_word"),
            HostStaticAddrs {
                refs: &[("gil_ready::GIL_READY_STATE", 0x1111)],
                ..Default::default()
            },
        )
        .unwrap_or_else(|e| panic!("lower gil_ready_word: {e:?}"))
    });
    assert!(
        graph
            .blocks
            .iter()
            .flat_map(|b| &b.operations)
            .any(|op| matches!(
                &op.kind,
                OpKind::FieldRead { field, .. } if field.name == "gil_ready"
            )),
        "gil_ready_word front graph must FieldRead gil_ready: {graph:?}"
    );
    let mut cc = CallControl::new();
    for (owner, fields) in &ranks {
        for (name, rank) in fields {
            cc.set_layout_field_rank(owner, name, *rank);
        }
    }
    cc.raw_alloc_flavor_structs = flavors;
    let out = Transformer::new(&GraphTransformConfig::default())
        .with_callcontrol(&mut cc)
        .transform(&graph);
    let kinds: Vec<String> = out
        .graph
        .blocks
        .iter()
        .flat_map(|b| &b.operations)
        .map(|op| match &op.kind {
            OpKind::RecordQuasiImmutField {
                field,
                mutate_field,
                ..
            } => {
                format!("RecordQuasiImmutField:{}:{}", field.name, mutate_field.name)
            }
            OpKind::FieldRead { field, pure, .. } => {
                format!("FieldRead:{}:pure={pure}", field.name)
            }
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => format!("Call:{}", segments.join("::")),
            OpKind::CallResidual { .. } => "CallResidual".to_string(),
            OpKind::ConstRefAddr(_) => "ConstRefAddr".to_string(),
            OpKind::Live { .. } => "Live".to_string(),
            other => format!("{other:?}"),
        })
        .collect();
    assert!(
        kinds
            .iter()
            .any(|k| k == "RecordQuasiImmutField:gil_ready:mutate_gil_ready"),
        "rewrite_op_getfield must emit record_quasiimmut_field for gil_ready?: {kinds:?}"
    );
    assert!(
        kinds.iter().any(|k| k == "FieldRead:gil_ready:pure=true"),
        "quasi-immut gil_ready read must be getfield_*_pure: {kinds:?}"
    );
    assert!(
        !kinds.iter().any(|k| k.starts_with("CallResidual")
            || (k.starts_with("Call:") && !k.contains("__cast_instance_intrinsic"))),
        "gil_ready_word must not residualize the static field read: {kinds:?}"
    );
}

/// `MapDictStrategy::nth_key` / `nth_value` copy `*const AbstractAttribute`
/// items. `rlist.py` `ll_getitem_fast` reads the item, not its slot.
#[test]
fn mapdict_nth_key_and_value_lower_copied_pointer_items() {
    let llbc = interpreter_llbc();
    for leaf in ["nth_key", "nth_value"] {
        let suffix = format!("::{leaf}");
        let fds: Vec<_> = llbc
            .iter_local_fns()
            .filter(|fd| {
                let path = fd.item_meta.name_path_str();
                path.contains("mapdict")
                    && !path.contains("::map_dict_class::")
                    && path.ends_with(&suffix)
            })
            .collect();
        assert!(
            !fds.is_empty(),
            "mapdict {leaf} present in the shipped LLBC"
        );
        for fd in fds {
            let path = fd.item_meta.name_path_str();
            let graph = with_shared_lowering(llbc, |ctx| {
                lower_fun_decl_with_static_addrs(ctx, fd, HostStaticAddrs::default())
                    .unwrap_or_else(|e| panic!("lower {path}: {e:?}"))
            });
            assert!(
                calls_to(&graph, "ll_slice_getitem_fast_r") > 0,
                "{path} must call ll_slice_getitem_fast_r"
            );
        }
    }
}

/// `_orig_ll_list_int_resize_hint_really` is the look_inside body the
/// LIST_EXTEND unroll walks. Its `int_ll_newlist` must become `new_array`
/// the same way `ll_listslice_int` does; a residual call aborts
/// the helper subwalk at that pc.
#[test]
fn orig_ll_list_int_resize_hint_really_newlist_becomes_new_array() {
    let llbc = object_llbc();
    let hints =
        majit_translate::front::llbc_hints::harvest_hints_from_llbcs(std::slice::from_ref(llbc));
    let harvested: Vec<(String, Vec<String>)> = hints
        .iter()
        .filter(|(k, _)| k.contains("int_ll_newlist") || k.contains("ll_list_int_resize_hint"))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let graph = lower_named(llbc, "_orig_ll_list_int_resize_hint_really");
    let mut call_shapes = Vec::new();
    let mut cc = CallControl::new();
    for op in graph.blocks.iter().flat_map(|b| &b.operations) {
        let OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            result_ty,
            ..
        } = &op.kind
        else {
            continue;
        };
        if segments.last().is_some_and(|s| s == "int_ll_newlist") {
            let ct = op
                .result
                .as_ref()
                .and_then(|v| v.concretetype())
                .map(|t| format!("{t:?}"));
            call_shapes.push((segments.join("::"), format!("{result_ty:?}"), ct));
            cc.mark_oopspec(
                CallPath::from_segments(segments.iter().map(String::as_str)),
                "newlist(length)".to_string(),
            );
        }
    }
    let config = GraphTransformConfig::default();
    let mut transformer = Transformer::new(&config).with_callcontrol(&mut cc);
    let out = transformer.transform(&graph);
    let kinds: Vec<String> = out
        .graph
        .blocks
        .iter()
        .flat_map(|b| &b.operations)
        .filter_map(|op| match &op.kind {
            OpKind::NewArray { .. } => Some("NewArray".to_string()),
            OpKind::NewArrayClear { .. } => Some("NewArrayClear".to_string()),
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => Some(format!(
                "Call:{}",
                segments.last().cloned().unwrap_or_default()
            )),
            OpKind::CallResidual { .. } => Some("CallResidual".to_string()),
            _ => None,
        })
        .collect();
    let new_arrays = kinds.iter().filter(|k| *k == "NewArray").count();
    assert!(
        new_arrays > 0,
        "int_ll_newlist in _orig_ll_list_int_resize_hint_really must become NewArray, \
         harvested={harvested:?} call_shapes={call_shapes:?} ops={kinds:?} notes={:?}",
        out.notes
    );
    assert_eq!(
        calls_to(&out.graph, "int_ll_newlist"),
        0,
        "int_ll_newlist must not remain a residual call after newlist(length) rewrite; \
         harvested={harvested:?} call_shapes={call_shapes:?}"
    );
    assert_eq!(
        calls_to(&out.graph, "list_write_barrier"),
        0,
        "list_write_barrier must not remain a residual; the items setfield \
         takes COND_CALL_GC_WB from rewrite.py; \
         harvested={harvested:?} call_shapes={call_shapes:?} ops={kinds:?}"
    );

    // Dual-gate Skip kind-collapses the result to OBJECTPTR. The Call's
    // result_ty still names TypedItemsBlock; recover the ARRAY from that
    // spelling, the way `newlist_clear` recovers FixedObjectArray.
    let collapsed = lower_named(llbc, "_orig_ll_list_int_resize_hint_really");
    let mut cc = CallControl::new();
    for op in collapsed.blocks.iter().flat_map(|b| &b.operations) {
        let OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            ..
        } = &op.kind
        else {
            continue;
        };
        if segments.last().is_some_and(|s| s == "int_ll_newlist") {
            cc.mark_oopspec(
                CallPath::from_segments(segments.iter().map(String::as_str)),
                "newlist(length)".to_string(),
            );
            if let Some(result) = &op.result {
                result.set_concretetype(None);
            }
        }
    }
    let mut transformer = Transformer::new(&config).with_callcontrol(&mut cc);
    let out = transformer.transform(&collapsed);
    let collapsed_new_arrays = out
        .graph
        .blocks
        .iter()
        .flat_map(|b| &b.operations)
        .filter(|op| matches!(op.kind, OpKind::NewArray { .. }))
        .count();
    assert!(
        collapsed_new_arrays > 0,
        "kind-collapsed TypedItemsBlock result must still become NewArray, \
         call_shapes={call_shapes:?} notes={:?}",
        out.notes
    );
}

/// `from_storage_and_strategy` is `instantiate` plus field stores.
/// `w_list_adopt_int_items` is that cluster: `malloc_typed_managed` fuses
/// to `NewWithVtable`, and the live Integer storage is the oopspec
/// `list.int_set_items` / `list.int_set_len` pair. The class address is
/// the production `pyobject::LIST_TYPE` row (`jit_static_pytype_addrs`).
#[test]
fn w_list_adopt_int_items_fuses_to_new_with_vtable() {
    let llbc = object_llbc();
    const LIST_TYPE_ADDR: i64 = 0x00C0_FFEE;
    let graph = lower_named_with_pytypes(
        llbc,
        "w_list_adopt_int_items",
        &[("pyobject::LIST_TYPE", LIST_TYPE_ADDR)],
    );
    let kinds: Vec<String> = graph
        .blocks
        .iter()
        .flat_map(|b| &b.operations)
        .map(|op| match &op.kind {
            OpKind::NewWithVtable { owner, .. } => format!("NewWithVtable:{owner}"),
            OpKind::New { owner, .. } => format!("New:{owner}"),
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => format!("Call:{}", segments.last().cloned().unwrap_or_default()),
            OpKind::FieldWrite { field, .. } => format!("FieldWrite:{}", field.name),
            other => format!("{other:?}")
                .split('(')
                .next()
                .unwrap_or("op")
                .to_string(),
        })
        .collect();
    let nwv = kinds
        .iter()
        .filter(|k| k.starts_with("NewWithVtable:") && k.contains("W_ListObject"))
        .count();
    assert_eq!(
        nwv, 1,
        "adopt must record new_with_vtable of W_ListObject, ops={kinds:?}"
    );
    assert_eq!(
        calls_to(&graph, "malloc_typed_managed"),
        0,
        "malloc_typed_managed must fuse rather than stay residual"
    );
    assert_eq!(
        calls_to(&graph, "ll_list_int_set_items") + calls_to(&graph, "ll_list_int_set_len"),
        2,
        "live Integer storage is the oopspec set_items / set_len pair"
    );
}

fn assert_newlist_oopspec_becomes_array(fn_leaf: &str, newlist_leaf: &str, oopspec: &str) {
    let llbc = object_llbc();
    let graph = lower_named(llbc, fn_leaf);
    let mut cc = CallControl::new();
    for op in graph.blocks.iter().flat_map(|b| &b.operations) {
        let OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            ..
        } = &op.kind
        else {
            continue;
        };
        if segments.last().is_some_and(|s| s == newlist_leaf) {
            cc.mark_oopspec(
                CallPath::from_segments(segments.iter().map(String::as_str)),
                oopspec.to_string(),
            );
        }
    }
    let config = GraphTransformConfig::default();
    let mut transformer = Transformer::new(&config).with_callcontrol(&mut cc);
    let out = transformer.transform(&graph);
    let kinds: Vec<String> = out
        .graph
        .blocks
        .iter()
        .flat_map(|b| &b.operations)
        .filter_map(|op| match &op.kind {
            OpKind::NewArray { .. } => Some("NewArray".to_string()),
            OpKind::NewArrayClear { .. } => Some("NewArrayClear".to_string()),
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => Some(format!(
                "Call:{}",
                segments.last().cloned().unwrap_or_default()
            )),
            OpKind::CallResidual { .. } => Some("CallResidual".to_string()),
            _ => None,
        })
        .collect();
    let want = if oopspec.starts_with("newlist_clear") {
        "NewArrayClear"
    } else {
        "NewArray"
    };
    let hits = kinds.iter().filter(|k| *k == want).count();
    assert!(
        hits > 0,
        "{newlist_leaf} oopspec must become {want} in {fn_leaf}, ops={kinds:?} notes={:?}",
        out.notes
    );
    assert_eq!(
        calls_to(&out.graph, newlist_leaf),
        0,
        "{newlist_leaf} must not remain a residual call after {oopspec} rewrite"
    );
}

fn assert_adopt_fuses_to_new_with_vtable(leaf: &str, set_items: &str, set_len: &str) {
    let llbc = object_llbc();
    const LIST_TYPE_ADDR: i64 = 0x00C0_FFEE;
    let graph = lower_named_with_pytypes(llbc, leaf, &[("pyobject::LIST_TYPE", LIST_TYPE_ADDR)]);
    let kinds: Vec<String> = graph
        .blocks
        .iter()
        .flat_map(|b| &b.operations)
        .map(|op| match &op.kind {
            OpKind::NewWithVtable { owner, .. } => format!("NewWithVtable:{owner}"),
            OpKind::New { owner, .. } => format!("New:{owner}"),
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => format!("Call:{}", segments.last().cloned().unwrap_or_default()),
            OpKind::FieldWrite { field, .. } => format!("FieldWrite:{}", field.name),
            other => format!("{other:?}")
                .split('(')
                .next()
                .unwrap_or("op")
                .to_string(),
        })
        .collect();
    let nwv = kinds
        .iter()
        .filter(|k| k.starts_with("NewWithVtable:") && k.contains("W_ListObject"))
        .count();
    assert_eq!(
        nwv, 1,
        "adopt must record new_with_vtable of W_ListObject in {leaf}, ops={kinds:?}"
    );
    assert_eq!(
        calls_to(&graph, "malloc_typed_managed"),
        0,
        "malloc_typed_managed must fuse rather than stay residual in {leaf}"
    );
    assert_eq!(
        calls_to(&graph, set_items) + calls_to(&graph, set_len),
        2,
        "live storage is the oopspec set_items / set_len pair in {leaf}"
    );
}

/// [`ll_copy_int`] records `newlist(length)` of the Signed ARRAY.
#[test]
fn ll_copy_int_newlist_becomes_new_array() {
    assert_newlist_oopspec_becomes_array("ll_copy_int", "int_ll_newlist", "newlist(length)");
}

/// [`ll_copy_float`] records `newlist(length)` of the Float ARRAY.
#[test]
fn ll_copy_float_newlist_becomes_new_array() {
    assert_newlist_oopspec_becomes_array("ll_copy_float", "float_ll_newlist", "newlist(length)");
}

/// [`ll_copy_items`] records `newlist_clear(count)` of the object ARRAY.
#[test]
fn ll_copy_items_newlist_becomes_new_array_clear() {
    assert_newlist_oopspec_becomes_array(
        "ll_copy_items",
        "ll_new_items_array",
        "newlist_clear(count)",
    );
}

/// [`ll_extend_int`] roots both lists across resize; the bracket is erased.
#[test]
fn ll_extend_int_leaves_no_residual_root_calls() {
    assert_no_root_bracket(
        &lower_named(object_llbc(), "ll_extend_int"),
        "ll_extend_int",
        &[],
    );
}

/// [`ll_extend_float`] roots both lists across resize; the bracket is erased.
#[test]
fn ll_extend_float_leaves_no_residual_root_calls() {
    assert_no_root_bracket(
        &lower_named(object_llbc(), "ll_extend_float"),
        "ll_extend_float",
        &[],
    );
}

/// [`ll_extend_items`] roots both lists across resize; the bracket is erased.
#[test]
fn ll_extend_items_leaves_no_residual_root_calls() {
    assert_no_root_bracket(
        &lower_named(object_llbc(), "ll_extend_items"),
        "ll_extend_items",
        &[],
    );
}

/// [`ll_mul_int`] records `newlist(length)` of the Signed ARRAY.
#[test]
fn ll_mul_int_newlist_becomes_new_array() {
    assert_newlist_oopspec_becomes_array("ll_mul_int", "int_ll_newlist", "newlist(length)");
}

#[test]
fn w_list_adopt_float_items_fuses_to_new_with_vtable() {
    assert_adopt_fuses_to_new_with_vtable(
        "w_list_adopt_float_items",
        "ll_list_float_set_items",
        "ll_list_float_set_len",
    );
}

#[test]
fn w_list_adopt_object_items_fuses_to_new_with_vtable() {
    let llbc = object_llbc();
    const LIST_TYPE_ADDR: i64 = 0x00C0_FFEE;
    let graph = lower_named_with_pytypes(
        llbc,
        "w_list_adopt_object_items",
        &[("pyobject::LIST_TYPE", LIST_TYPE_ADDR)],
    );
    let kinds: Vec<String> = graph
        .blocks
        .iter()
        .flat_map(|b| &b.operations)
        .map(|op| match &op.kind {
            OpKind::NewWithVtable { owner, .. } => format!("NewWithVtable:{owner}"),
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => format!("Call:{}", segments.last().cloned().unwrap_or_default()),
            other => format!("{other:?}")
                .split('(')
                .next()
                .unwrap_or("op")
                .to_string(),
        })
        .collect();
    let nwv = kinds
        .iter()
        .filter(|k| k.starts_with("NewWithVtable:") && k.contains("W_ListObject"))
        .count();
    assert_eq!(
        nwv, 1,
        "adopt must record new_with_vtable of W_ListObject, ops={kinds:?}"
    );
    assert_eq!(
        calls_to(&graph, "malloc_typed_managed"),
        0,
        "malloc_typed_managed must fuse rather than stay residual"
    );
    assert_eq!(
        calls_to(&graph, "ll_list_obj_set_len"),
        1,
        "Object storage stores length through ll_list_obj_set_len"
    );
}

#[test]
fn w_list_adopt_bytes_items_fuses_to_new_with_vtable() {
    assert_adopt_fuses_to_new_with_vtable(
        "w_list_adopt_bytes_items",
        "ll_list_bytes_set_items",
        "ll_list_bytes_set_len",
    );
}

#[test]
fn w_list_adopt_ascii_items_fuses_to_new_with_vtable() {
    assert_adopt_fuses_to_new_with_vtable(
        "w_list_adopt_ascii_items",
        "ll_list_ascii_set_items",
        "ll_list_ascii_set_len",
    );
}

/// Upstream `ShadowStackFrameworkGCTransformer.push_roots` / `pop_roots` run
/// after `make_jitcodes`, so the codewriter never sees these brackets once
/// pyre-object's root-stack effects are known.
#[test]
fn a_bracket_is_erased_with_the_object_effects_published() {
    with_object_effects(|interpreter, context| {
        for name in [
            // One bracket nested in another.
            "zip_two_tuple_next",
            // Free `pin_root` calls onto a `shadow_stack_len` base. Scalar
            // replacement refuses the body for `__index__`; `RootBracketPlan`
            // erases the bracket.
            "slice_unpack",
            // Closures capture the `pin_roots` index.
            "long_rshift",
            // Pins the incoming slice, then one more slot.
            "__majit_wrap_dict_descr_keys",
            "baseobjspace::isinstance",
        ] {
            assert_no_root_bracket(&lower_fun(interpreter, context, name), name, &[]);
        }
        // `handle_bytecode_except_operation_error` passes the carrier straight
        // to `operation_error_record_context`, so it has no bracket of its own.
        for (name, expected) in [
            ("error::pyerror_from_exc_object", "erased"),
            ("eval::handle_bytecode_except_operation_error", "no-bracket"),
            ("eval::handle_operation_error_attach_tb", "erased"),
            ("pytraceback::w_pytraceback_for_frame", "erased"),
            ("pytraceback::record_application_traceback", "erased"),
            // Reads the pinned arguments back through closures.
            ("importing::dunder_import_inner", "erased"),
            ("call::call_function_impl_result", "erased"),
            ("baseobjspace::getattr_type_and_dict", "erased"),
            ("baseobjspace::getdictvalue_via_dict", "no-bracket"),
            ("mapdict::instance_node_getdictvalue_checked", "erased"),
        ] {
            let outcome = majit_translate::front::mir::shadow_stack_erase_named(
                interpreter,
                &format!("::{name}"),
            );
            assert_eq!(outcome, expected, "{name}");
            assert_no_root_bracket(&lower_fun(interpreter, context, name), name, &[]);
        }
    });
}

/// `FrameBox::new_placed` closes with `drop(frame_root)`, which Charon spells as
/// `_t = Move(guard); core::mem::drop(Move(_t))`. Production harvests
/// pyre-object's root-stack effects before lowering the interpreter, the
/// same order `lib.rs` uses; that Call is Close of the watched Guard so
/// the bracket is not a residual `push_roots`.
#[test]
fn frame_box_new_erases_the_explicit_drop_root_bracket() {
    with_object_effects(|interpreter, context| {
        let fd = interpreter
            .iter_local_fns()
            .find(|fd| {
                fd.item_meta
                    .source_text
                    .as_deref()
                    .is_some_and(|text| text.starts_with("fn new_placed(mut frame: PyFrame"))
            })
            .expect("FrameBox::new_placed");
        let graph = lower_fun_decl(context, fd)
            .unwrap_or_else(|e| panic!("lower FrameBox::new_placed: {e:?}"));
        assert_no_root_bracket(&graph, "FrameBox::new_placed", &["get", "drop"]);
    });
}

/// `__majit_wrap_cdata_call` pins the incoming `&[PyObjectRef]` and copies
/// the tail through `shadow_stack_copy_range`. Production harvests
/// pyre-object's root-stack effects before lowering pyre-module, the same
/// order `lib.rs` uses; the incoming-slice plan must erase that bracket so
/// the walker is not left with a residual `push_roots` at wrap pc=41.
/// `W_CData.call` (`cdataobj.py descr_call`) passes `args_w` through, so a
/// callee that opens its own bracket (`W_CTypeFunc._call`) must not keep
/// wrap's pins in the jitcode.
#[test]
fn wrap_cdata_call_erases_the_incoming_slice_bracket() {
    with_module_effects(|module, context| {
        let graph = lower_fun(module, context, "__majit_wrap_cdata_call");
        assert_no_root_bracket(&graph, "__majit_wrap_cdata_call", &[]);
        assert!(
            calls_to(&graph, "copy_object_slice_range_into_vec") > 0,
            "wrap must rewrite copy_range to copy_object_slice_range_into_vec"
        );
        assert!(
            calls_to(&graph, "call") > 0,
            "wrap must still reach ctypefunc::call"
        );
        assert!(
            calls_to(&graph, "ll_vec_alloc_and_set_r") > 0,
            "wrap must allocate the rest-args vec"
        );
        assert!(
            calls_to(&graph, "ll_vec_free_r") > 0,
            "wrap must free the rest-args vec; drop elaboration keeps the \
         definitely-init Drop of rest and rewrite_op_free frees that header"
        );
    });
}

fn callee_leaf<'a>(
    llbc: &'a Llbc,
    call: &majit_charon_reader::ullbc::CallPayload,
) -> Option<&'a str> {
    let CallFunc::Regular(reg) = &call.func else {
        return None;
    };
    let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
        return None;
    };
    llbc.fn_by_id(*id)?
        .item_meta
        .name_path_str()
        .rsplit("::")
        .next()
}

/// FunDecl ids of `FrameLocalsRoot::new`: the inherent `new` whose body
/// calls `register_frame_locals_slot`. Tests may name that helper; the
/// erase pass itself keys only `gc_hook`.
fn frame_locals_root_new_ids(llbc: &Llbc) -> Vec<u64> {
    llbc.iter_fun_decls()
        .filter(|fd| {
            fd.item_meta.name_path().ends_with("::new")
                && fd.unstructured().is_some_and(|body| {
                    body.body().iter().any(|bb| {
                        matches!(
                            bb.term_ref(llbc),
                            Ok(TermKind::Call { call, .. })
                                if callee_leaf(llbc, &call) == Some("register_frame_locals_slot")
                        )
                    })
                })
        })
        .map(|fd| fd.def_id)
        .collect()
}

fn call_fun_decl_id(target: &CallTarget) -> Option<u64> {
    target.fun_decl_id()
}

fn calls_to_frame_locals_root_new(graph: &FunctionGraph, ids: &[u64]) -> usize {
    graph
        .blocks
        .iter()
        .flat_map(|b| b.operations.iter())
        .filter(|op| match &op.kind {
            OpKind::Call { target, .. } => {
                call_fun_decl_id(target).is_some_and(|id| ids.contains(&id))
            }
            _ => false,
        })
        .count()
}

/// `call_user_function_resolved` keeps the callee's locals rooted through a
/// RAII guard over its local `FrameBox`. The frame is already an SSA Ref in
/// this graph, so the opener is not a jitcode op (`shadowstack.py`
/// `push_roots` / `pop_roots` run after `make_jitcodes`).
#[test]
fn a_call_erases_the_locals_root_registration_of_its_frame() {
    let llbc = interpreter_llbc();
    let ids = frame_locals_root_new_ids(llbc);
    assert!(
        !ids.is_empty(),
        "interpreter LLBC must contain FrameLocalsRoot::new"
    );
    let graph = lower_named(llbc, "call_user_function_resolved");
    assert_eq!(
        calls_to_frame_locals_root_new(&graph, &ids),
        0,
        "the call still calls FrameLocalsRoot::new"
    );
    for leaf in [
        "register_frame_locals_slot",
        "try_gc_add_root",
        "unregister_frame_locals_slot",
        "try_gc_remove_root",
    ] {
        assert_eq!(
            calls_to(&graph, leaf),
            0,
            "the call still calls {leaf} after the root erase"
        );
    }
}

/// `into_generator_named` takes the `FrameBox` by value and reads the frame
/// back through a `FrameAnchor`: the word is a livevar of the graph
/// (`pyframe.py` `initialize_as_generator`), so no root op reaches the
/// jitcode. Its MemoryError path spells `drop(_root); drop(_frame_roots)`
/// before the scope-exit `Drop`s of the same two guards, which the other
/// return path still has to run.
#[test]
fn into_generator_named_erases_its_frame_roots() {
    let llbc = interpreter_llbc();
    let ids = frame_locals_root_new_ids(llbc);
    assert!(
        !ids.is_empty(),
        "interpreter LLBC must contain FrameLocalsRoot::new"
    );
    let graph = lower_named(llbc, "into_generator_named");
    assert_eq!(
        calls_to_frame_locals_root_new(&graph, &ids),
        0,
        "into_generator_named still calls FrameLocalsRoot::new"
    );
    for leaf in [
        "push_roots",
        "pin_root",
        "shadow_stack_get",
        "root_scope_close",
        "root_scope_close_word",
        "register_frame_locals_slot",
        "unregister_frame_locals_slot",
        "drop",
    ] {
        assert_eq!(
            calls_to(&graph, leaf),
            0,
            "into_generator_named still calls {leaf}"
        );
    }
    assert!(
        graph.notes.is_empty(),
        "into_generator_named must lower without a decline: {:?}",
        graph.notes
    );
    // The erasure is decided on the body whose conditional drops are split,
    // so the guards of the source body owe no close either.
    let owed = with_linked_lowering(llbc, |context| {
        let fd = fun_decl_named(llbc, "into_generator_named");
        let body = fd.unstructured().expect("into_generator_named body");
        owed_closes(context, llbc, fd, &body, &RootStackState::new(llbc))
    });
    assert_eq!(owed, 0, "an erased guard is counted as an unclosed bracket");
}

/// `do_call` `n == 1` pins `args_w[0]` with `base()` + `pin_root` + `get(base)`.
/// The pin temporary is `StorageDead` before the get, so erasure rewrites
/// the get as `getarrayitem` of the incoming list. `n > 1` is
/// `pin_roots(args_w)` plus `get(args_slot + i)`: leftover-slice erasure
/// takes that bracket out the same way (`cdataobj.py descr_call` /
/// `pyframe.py Frame.__init__` livevars).
#[test]
fn do_call_erases_the_n1_incoming_elem_bracket() {
    with_module_effects(|module, context| {
        let graph = lower_fun(module, context, "do_call");
        assert_no_root_bracket(&graph, "do_call", &["base"]);
        let array_reads = graph
            .blocks
            .iter()
            .flat_map(|b| b.operations.iter())
            .filter(|op| matches!(op.kind, OpKind::ArrayRead { .. }))
            .count();
        assert!(
            array_reads > 0,
            "get(base) / get(args_slot + i) must rewrite to getarrayitem of args_w"
        );
    });
}

/// Every variable that carries the result of a call to `leaf`, or a field
/// read from it, followed across links.
fn variables_from_call(
    graph: &FunctionGraph,
    leaf: &str,
) -> Vec<majit_translate::flowspace::model::Variable> {
    let mut found = Vec::new();
    loop {
        let before = found.len();
        for block in &graph.blocks {
            for op in &block.operations {
                let carries = match &op.kind {
                    OpKind::Call {
                        target: CallTarget::FunctionPath { segments, .. },
                        ..
                    } => segments.last().is_some_and(|s| s == leaf),
                    OpKind::FieldRead { base, .. } => found.contains(base),
                    _ => false,
                };
                if let Some(result) = op.result.as_ref()
                    && carries
                    && !found.contains(result)
                {
                    found.push(result.clone());
                }
            }
            for link in &block.exits {
                let inputargs = &graph.block(link.target).inputargs;
                for (arg, input) in link.args.iter().zip(inputargs) {
                    if arg.as_variable().is_some_and(|v| found.contains(v))
                        && !found.contains(input)
                    {
                        found.push(input.clone());
                    }
                }
            }
        }
        if found.len() == before {
            return found;
        }
    }
}

/// `w_code_frame_stores_global` publishes `[obj, w_globals]`, then on the
/// miss path calls `publish_code_slot_store_rooting` which returns an owned
/// nested `RootScope`. The leftover is that dest (and ParamSlots methods
/// of it), so scalar replacement takes the outer bracket out. The nested
/// scope is open when the helper returns, so this body drops it: each close
/// it keeps rewinds the helper's save point and no other.
#[test]
fn w_code_frame_stores_global_erases_the_outer_root_bracket() {
    with_object_effects(|interpreter, context| {
        let graph = lower_fun(interpreter, context, "w_code_frame_stores_global");
        for leaf in ["push_roots", "pin_roots", "publish"] {
            assert_eq!(calls_to(&graph, leaf), 0, "{leaf}");
        }
        assert!(
            calls_to(&graph, "publish_code_slot_store_rooting") > 0,
            "the nested owned-scope helper keeps its own bracket"
        );
        let nested = variables_from_call(&graph, "publish_code_slot_store_rooting");
        let closes: Vec<_> = graph
            .blocks
            .iter()
            .flat_map(|b| b.operations.iter())
            .filter_map(|op| match &op.kind {
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    args,
                    ..
                } if segments.last().is_some_and(|s| is_close_leaf(s)) => Some(args),
                _ => None,
            })
            .collect();
        assert!(
            !closes.is_empty(),
            "the scope publish_code_slot_store_rooting returned is never closed"
        );
        for args in closes {
            assert!(
                args.first()
                    .and_then(|arg| arg.as_variable())
                    .is_some_and(|v| nested.contains(v)),
                "a close names a scope other than the nested one: {args:?}"
            );
        }
    });
}

/// Residual `publish_quasi_immut_cas` takes the owner plus two field offsets
/// (`rewrite_op_jit_force_quasi_immutable` / `make_invalidation_function`).
/// Interior addresses stay inside the opaque helper, so `publish_code_w_globals`
/// has no `cast_int_to_ptr` and the callee formals are `r,i,i,r,r`.
#[test]
fn publish_code_w_globals_has_no_cast_int_to_ptr() {
    with_object_effects(|interpreter, context| {
        let graph = lower_fun(interpreter, context, "publish_code_w_globals");
        let ops: Vec<_> = graph.blocks.iter().flat_map(|b| &b.operations).collect();
        assert!(
            calls_to(&graph, "cast_int_to_ptr") == 0
                && !ops.iter().any(
                    |op| matches!(&op.kind, OpKind::UnaryOp { op, .. } if op == "cast_int_to_ptr")
                ),
            "no cast_int_to_ptr: {}",
            graph.dump()
        );
        let cas_args: Vec<_> = ops
            .iter()
            .filter_map(|op| match &op.kind {
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    args,
                    ..
                } if segments
                    .last()
                    .is_some_and(|leaf| leaf == "publish_quasi_immut_cas") =>
                {
                    Some(args)
                }
                _ => None,
            })
            .collect();
        // Offset words are Variables, so `call_arg_vars` keeps them.
        assert!(
            matches!(cas_args[..], [args] if args.len() == 5
                && args.iter().all(|arg| matches!(arg, LinkArg::Value(_)))),
            "owner, two offsets, expected, value: {cas_args:?}"
        );
        let object = object_llbc();
        let object_ctx = shared_context(object);
        let callee = lower_fun(object, object_ctx, "publish_quasi_immut_cas");
        let formals = callee.block(callee.startblock).operations.iter();
        let classes: String = formals
            .map_while(|op| match &op.kind {
                OpKind::Input { ty, .. } => Some(match ty {
                    ValueType::Int | ValueType::Bool | ValueType::Unsigned => 'i',
                    ValueType::Ref(_) | ValueType::Str | ValueType::StringBuilder => 'r',
                    _ => '?',
                }),
                _ => None,
            })
            .collect();
        assert_eq!(classes, "riirr", "callee formals: {}", callee.dump());
    });
}

/// `_check_not_duplicate_kwargs` passes `existingkeywords_w` itself to
/// `contains_w_names`, which does not allocate: the looked-inside body opens
/// no root bracket and builds no copy of the names. The public
/// `look_inside_iff` name is a trampoline; the body is
/// `_orig_check_not_duplicate_kwargs`.
#[test]
fn check_not_duplicate_kwargs_reads_the_existing_names_without_a_copy() {
    with_object_effects(|interpreter, context| {
        let graph = lower_fun(interpreter, context, "_orig_check_not_duplicate_kwargs");
        assert_eq!(calls_to(&graph, "contains_w_names"), 1, "{}", graph.dump());
        for leaf in ["push_roots", "publish", "alloc_args_array"] {
            assert_eq!(calls_to(&graph, leaf), 0, "{leaf}: {}", graph.dump());
        }
        let stores = graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .filter(|op| {
                matches!(
                    &op.kind,
                    OpKind::ArrayWrite { array_type_id: Some(id), .. }
                        if id == "majit::object_ref_gcarray"
                )
            })
            .count();
        assert_eq!(stores, 0, "{}", graph.dump());
    });
}

/// Traced `notify_w_class_mutated_then` is `rclass.py`
/// `InstanceRepr.hook_setfield`: `jit_force_quasi_immutable`, then the
/// store. The JIT front folds `we_are_jitted()` to true, so the
/// interpreter arm `publish_quasi_immut_ptr` (addresses of the mutate
/// word and the value slot) is absent. What remains is the owner-bound
/// residual `notify_w_class_mutated` (`quasiimmut.py`
/// `make_invalidation_function` `_invalidate_now`, no field address) and
/// an ordinary `setfield` of `w_class`.
#[test]
fn quasi_immutable_traced_store_is_residual_invalidation_and_setfield() {
    use majit_translate::model::ValueType;
    let graph = lower_named(object_llbc(), "notify_w_class_mutated_then");
    assert_eq!(
        calls_to(&graph, "publish_quasi_immut_ptr"),
        0,
        "interpreter publication must not be in the traced graph: {}",
        graph.dump()
    );
    let invalidations: Vec<_> = graph
        .blocks
        .iter()
        .flat_map(|b| &b.operations)
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                args,
                ..
            } if segments
                .last()
                .is_some_and(|s| s == "notify_w_class_mutated") =>
            {
                Some(args.len())
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        invalidations,
        vec![0],
        "owner-bound invalidation is one residual call with no field address: {}",
        graph.dump()
    );
    let writes: Vec<_> = graph
        .blocks
        .iter()
        .flat_map(|b| &b.operations)
        .filter_map(|op| match &op.kind {
            OpKind::FieldWrite { field, ty, .. } if field.name == "w_class" => {
                Some((field.taken_by_address, ty.clone()))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        writes.len(),
        1,
        "one ordinary setfield of w_class: {}",
        graph.dump()
    );
    assert!(
        writes
            .iter()
            .all(|(address, ty)| !*address && matches!(ty, ValueType::Ref(_))),
        "w_class store is the value, not a slot address: {}",
        graph.dump()
    );
    let address_reads: Vec<_> = graph
        .blocks
        .iter()
        .flat_map(|b| &b.operations)
        .filter_map(|op| match &op.kind {
            OpKind::FieldRead { field, .. }
                if field.taken_by_address
                    && (field.name == "w_class" || field.name == "w_class_watchers") =>
            {
                Some(field.name.clone())
            }
            _ => None,
        })
        .collect();
    assert!(
        address_reads.is_empty(),
        "no interior pointer of the watcher or the class slot: {address_reads:?}\n{}",
        graph.dump()
    );
}

/// The portal's cached-slot handle is gctransform-level (`gc_enter_roots_frame`
/// after `warmspot.py` `make_jitcodes`). The erase pass takes it out of
/// `eval_loop_jit` by looking through wrapper bodies, without naming them.
#[test]
fn eval_loop_jit_erases_the_cached_slot_handle() {
    if !artifacts_present(&[JIT_LLBC]) {
        return;
    }
    let llbc = load_llbc(JIT_LLBC);
    // The portal body is `eval_loop_jit`. The erase pass looks through
    // wrapper bodies (`FrameView::reload`, `reload_loop_frame`) without
    // naming them (`warmspot.py` `gc_enter_roots_frame`).
    let fd = llbc
        .iter_fun_decls()
        .find(|fd| fd.item_meta.name_path().ends_with("::eval_loop_jit"))
        .unwrap_or_else(|| panic!("eval_loop_jit present in pyre-jit.ullbc"));
    let body = fd
        .unstructured()
        .unwrap_or_else(|| panic!("{} has an unstructured body", fd.item_meta.name_path()));
    match shadow_stack_erase_status(llbc, fd, &body) {
        Ok(true) => {}
        other => panic!(
            "{} must erase the cached-slot handle, got {other:?}",
            fd.item_meta.name_path()
        ),
    }
}
