//! `KwargsDictStrategy::length` is `kwargs_storage(w_dict).0.len()`.
//!
//! A one-word-item `Vec` field is the three-word header in the parent
//! (`rlist.py` LIST `("length", Signed)`). The `.len()` must be a
//! `VecFieldPart::Len` getfield of that parent, not `ll_vec_length` of
//! the first header word (the data pointer) plus `raw_load` at +16.

use crate::common;

use common::{
    INTERPRETER_LLBC, OBJECT_LLBC,
    build_semantic_program_from_llbcs_with_static_addrs_and_function_names, load_llbc,
    lower_function,
};
use majit_charon_reader::Llbc;
use majit_translate::HostStaticAddrs;
use majit_translate::model::{
    CallTarget, FunctionGraph, OpKind, ValueType, VecFieldPart, cast_instance_root,
};

fn object_llbc() -> &'static Llbc {
    load_llbc(OBJECT_LLBC)
}

fn graph_calls_gcarray_copy(graph: &FunctionGraph) -> bool {
    graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => segments.last().map(String::as_str) == Some("gcarray_from_pyobject_vec"),
            _ => false,
        })
    })
}

/// `&kwargs_storage(obj).0` is a Vec field borrow, not a slice Deref that
/// copies through `gcarray_from_pyobject_vec`.
#[test]
fn kwargs_key_at_does_not_copy_through_gcarray() {
    let llbc = object_llbc();
    for name in ["w_dict_kwargs_key_at", "w_dict_kwargs_value_at"] {
        let graph = lower_function(llbc, name).unwrap_or_else(|e| panic!("lower {name}: {e:?}"));
        assert!(
            !graph_calls_gcarray_copy(&graph),
            "{name} must not residualize gcarray_from_pyobject_vec\n{}",
            graph.dump()
        );
    }
}

fn is_ll_vec_length(target: &CallTarget) -> bool {
    match target {
        CallTarget::FunctionPath { segments, .. } => segments.last().is_some_and(|leaf| {
            leaf == "ll_vec_length_r" || leaf == "ll_vec_length_i" || leaf == "ll_vec_length_f"
        }),
        _ => false,
    }
}

#[test]
fn kwargs_length_reads_the_inline_len_word() {
    let llbc = object_llbc();
    let graph = lower_function(llbc, "kwargsdict::<Impl>::length")
        .expect("lower kwargsdict::<Impl>::length");
    if let Ok(path) = std::env::var("DUMP_KWARGS_LENGTH") {
        std::fs::write(&path, graph.dump()).expect("write kwargs length dump");
    }
    assert_inline_len_of_pos0(&graph);
}

/// `kwargs_getitem_correct_indirection` is `for i in 0..keys_w.len()`.
/// The Len retarget must keep the whole-field `__pos_0` read: that field
/// also feeds the index (`retarget_fat_operand` keeps a shared fat
/// field whole for the same reason).
#[test]
fn kwargs_getitem_keeps_the_whole_field_and_reads_len() {
    let llbc = object_llbc();
    let graph = lower_function(llbc, "_orig_kwargs_getitem_correct_indirection")
        .expect("lower _orig_kwargs_getitem_correct_indirection");
    if let Ok(path) = std::env::var("DUMP_KWARGS_GETITEM") {
        std::fs::write(&path, graph.dump()).expect("write kwargs getitem dump");
    }
    assert_inline_len_of_pos0(&graph);
    assert_whole_field_of_pos0(&graph);
    assert_defined_link_args(&graph);
}

/// `KwargsDictStorage::default` is `(Vec::new(), Vec::new())`.
/// `core::tuple::<Impl>::default` is not in CallRegistry; the front
/// end emits `TupleRepr.newtuple`: a shaped Tuple constructor plus
/// one setfield per empty `vec::Vec::new`.
#[test]
fn kwargs_get_empty_storage_is_newtuple_of_empty_vecs() {
    let llbc = object_llbc();
    let graph = lower_function(llbc, "kwargsdict::<Impl>::get_empty_storage")
        .expect("lower kwargsdict::<Impl>::get_empty_storage");
    if let Ok(path) = std::env::var("DUMP_KWARGS_GET_EMPTY_STORAGE") {
        std::fs::write(&path, graph.dump()).expect("write kwargs get_empty_storage dump");
    }
    let ops: Vec<_> = graph
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter())
        .collect();
    let tuple_default_calls = ops
        .iter()
        .filter(|op| {
            matches!(
                &op.kind,
                OpKind::Call { target, .. } if is_core_tuple_default_call(target)
            )
        })
        .count();
    let newtuples = ops
        .iter()
        .filter(|op| matches!(&op.kind, OpKind::NewTuple { .. }))
        .count();
    let tuple_ctors = ops
        .iter()
        .filter(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::SyntheticTransparentCtor { name, .. },
                    ..
                } if majit_ir::descr::is_shaped_tuple_name(name)
            )
        })
        .count();
    let pos_writes = ops
        .iter()
        .filter(|op| {
            matches!(
                &op.kind,
                OpKind::FieldWrite { field, .. }
                    if field.name == "__pos_0" || field.name == "__pos_1"
            )
        })
        .count();
    let vec_news = ops
        .iter()
        .filter(|op| matches!(&op.kind, OpKind::Call { target, .. } if is_vec_new_call(target)))
        .count();
    assert_eq!(
        tuple_default_calls,
        0,
        "tuple Default must not remain a residual CallRegistry miss\n{}",
        graph.dump()
    );
    assert_eq!(
        newtuples,
        0,
        "raw NewTuple must not survive; TupleRepr.newtuple is ctor + setfield\n{}",
        graph.dump()
    );
    assert!(
        tuple_ctors > 0,
        "empty kwargs storage is a shaped Tuple constructor\n{}",
        graph.dump()
    );
    assert!(
        pos_writes >= 2,
        "each tuple item is a setfield of the empty vec\n{}",
        graph.dump()
    );
    assert!(
        vec_news >= 2,
        "each tuple element default is the RustVecRepr NewEmpty helper\n{}",
        graph.dump()
    );
}

/// `gc_alloc_nursery_storage_box` is one `dont_look_inside` body
/// (`monomorphize: false`). Every `get_empty_storage` young-box call
/// goes through an `__inst_` copy (`annlowlevel.specialize` /
/// `getfunctionptr`); kwargs Tuple storage is the one boxed shape.
#[test]
fn gc_alloc_nursery_storage_box_gets_one_residual_per_storage_shape() {
    let llbc = object_llbc();
    let program = build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        &[llbc],
        HostStaticAddrs::default(),
        &[
            "kwargsdict",
            "dictmultiobject",
            "gc_storage",
            "identitydict",
        ],
        &["get_empty_storage"],
    )
    .expect("lower get_empty_storage callers");

    let mut inst_leaves = std::collections::BTreeSet::new();
    let mut unspecialized = 0usize;
    for function in &program.functions {
        if function.name.rsplit("::").next() != Some("get_empty_storage") {
            continue;
        }
        for op in function
            .graph()
            .blocks
            .iter()
            .flat_map(|block| block.operations.iter())
        {
            let OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } = &op.kind
            else {
                continue;
            };
            let Some(leaf) = segments.last() else {
                continue;
            };
            if leaf == "gc_alloc_nursery_storage_box" {
                unspecialized += 1;
            } else if leaf.starts_with("gc_alloc_nursery_storage_box__inst_") {
                inst_leaves.insert(leaf.clone());
            }
        }
    }
    if let Ok(dir) = std::env::var("DUMP_EMPTY_STORAGE") {
        let _ = std::fs::create_dir_all(&dir);
        for function in &program.functions {
            if function.graph().name.rsplit("::").next() != Some("get_empty_storage") {
                continue;
            }
            let graph = function.graph();
            let mut dump = graph.dump();
            dump.push_str(&format!(
                "\n=== header return_type={:?} return_class_root={:?} returnblock={:?} ===\n",
                graph.return_type, graph.return_class_root, graph.returnblock
            ));
            dump.push_str("=== exits ===\n");
            for block in &graph.blocks {
                for (i, link) in block.exits.iter().enumerate() {
                    dump.push_str(&format!(
                        "  Block {} exit[{i}] -> {} args={:?} case={:?}\n",
                        block.id.0, link.target.0, link.args, link.exitcase
                    ));
                }
            }
            dump.push_str("\n=== iter_variables ===\n");
            for (pos, var) in graph.iter_variables().iter().enumerate() {
                dump.push_str(&format!(
                    "v{pos}: name={:?} id={} renamed={}\n",
                    graph.value_name_for(var),
                    var.id(),
                    var.renamed()
                ));
            }
            let leaf = graph.name.replace([':', '<', '>', ' '], "_");
            let path = std::path::Path::new(&dir).join(format!("{leaf}.dump"));
            std::fs::write(&path, dump).expect("write get_empty_storage dump");
        }
    }
    let mut gcref_recasts = 0usize;
    let mut gcrefopaque_roots = std::collections::BTreeSet::new();
    for function in &program.functions {
        if function.graph().name.rsplit("::").next() != Some("get_empty_storage") {
            continue;
        }
        for op in function
            .graph()
            .blocks
            .iter()
            .flat_map(|block| block.operations.iter())
        {
            let Some(root) = cast_instance_root(&op.kind) else {
                continue;
            };
            if root == "GCREF" {
                gcref_recasts += 1;
            } else if root.contains("GCREFOpaque") {
                gcrefopaque_roots.insert(root.to_string());
            }
        }
    }
    assert!(
        gcrefopaque_roots.is_empty(),
        "get_empty_storage dest GCREF recast must not intern GCREFOpaque, got {gcrefopaque_roots:?}"
    );
    assert!(
        gcref_recasts >= 1,
        "get_empty_storage dest GCREF recast must keep the GCREF spelling, got {gcref_recasts}"
    );
    assert_eq!(
        unspecialized, 0,
        "get_empty_storage must not call the unspecialized residual; inst leaves={inst_leaves:?}"
    );
    assert!(
        !inst_leaves.is_empty(),
        "kwargs storage is the one boxed shape, got {inst_leaves:?}"
    );
}

/// `specialize.py` `specialize_argtype`: the `__inst_` copy of
/// `gc_alloc_nursery_storage_box` (`dont_look_inside`, `*mut T`) carries
/// the residual token of the substituted kwargs storage output. The
/// generic template stays `None`. kwargs storage is unrooted `ref`.
#[test]
fn gc_alloc_nursery_storage_box_inst_gets_substituted_return_token() {
    let llbc = object_llbc();
    let program = build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        &[llbc],
        HostStaticAddrs::default(),
        &[
            "kwargsdict",
            "dictmultiobject",
            "gc_storage",
            "identitydict",
        ],
        &["get_empty_storage", "gc_alloc_nursery_storage_box"],
    )
    .expect("lower get_empty_storage callers and nursery-box residual");

    let names: Vec<&str> = program.functions.iter().map(|f| f.name.as_str()).collect();
    let generic = program
        .functions
        .iter()
        .find(|f| f.name.rsplit("::").next() == Some("gc_alloc_nursery_storage_box"));
    if let Some(generic) = generic {
        assert!(
            generic.return_class_root.is_none() && generic.graph().return_class_root.is_none(),
            "generic *mut T has no class root; token={:?} root={:?}; names={names:?}",
            generic.return_type,
            generic.return_class_root
        );
    }
    let inst = program.functions.iter().find(|f| {
        f.name
            .rsplit("::")
            .next()
            .is_some_and(|leaf| leaf.starts_with("gc_alloc_nursery_storage_box__inst_"))
    });
    // Unrooted `ref` keeps the template stub (`materialize_residual_inst`).
    let subject = inst.or(generic).expect(&format!(
        "kwargs storage residual is an __inst_ subject or the generic template; names={names:?}"
    ));
    assert_eq!(
        subject.return_type.as_deref(),
        Some("ref"),
        "substituted kwargs storage is ref; names={names:?}"
    );
}

fn is_core_tuple_default_call(target: &CallTarget) -> bool {
    match target {
        CallTarget::FunctionPath { segments, .. } => {
            segments.join("::") == "core::tuple::<Impl>::default"
        }
        _ => false,
    }
}

/// The `RustVecRepr` `NewEmpty` helper an ordinary `Vec::new()` of
/// one-word items lowers to (`rust_vec_std_call`), not the `newlist`
/// spelling `vec::Vec::new`.
fn is_vec_new_call(target: &CallTarget) -> bool {
    match target {
        CallTarget::FunctionPath { segments, .. } => matches!(
            majit_ir::rvec::vec_helper_for_path(&segments.join("::")),
            Some((majit_ir::rvec::VecOp::NewEmpty, _))
        ),
        _ => false,
    }
}

fn assert_inline_len_of_pos0(graph: &FunctionGraph) {
    let ops = graph
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter());
    let mut len_reads = 0usize;
    let mut ll_vec_length = 0usize;
    for op in ops {
        match &op.kind {
            OpKind::FieldRead { field, .. }
                if field.vec_part == Some(VecFieldPart::Len)
                    && (field.name == "__pos_0" || field.name == "0") =>
            {
                len_reads += 1;
            }
            OpKind::Call { target, .. } if is_ll_vec_length(target) => {
                ll_vec_length += 1;
            }
            _ => {}
        }
    }
    assert!(
        len_reads > 0,
        "kwargs length must read the parent+len word (`rlist.ll_length`)\n{}",
        graph.dump()
    );
    assert_eq!(
        ll_vec_length,
        0,
        "kwargs length must not call ll_vec_length of the first Vec word\n{}",
        graph.dump()
    );
}

fn assert_whole_field_of_pos0(graph: &FunctionGraph) {
    let kept = graph
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter())
        .any(|op| {
            matches!(
                &op.kind,
                OpKind::FieldRead { field, .. }
                    if (field.name == "__pos_0" || field.name == "0")
                        && field.vec_part.is_none()
            )
        });
    assert!(
        kept,
        "getitem must keep the whole-field `__pos_0` read for later index/gcarray\n{}",
        graph.dump()
    );
}

/// `has_kwarg` / `has_vararg` getattr the host-niche first word of
/// `Option<Cow<str>>` (`signature.py` `has_kwarg`). The annotator sees
/// `getattr` + `is None`; jtransform loads `GETFIELD_RAW_I`.
#[test]
fn has_kwarg_and_has_vararg_read_host_niche_word() {
    let llbc = load_llbc(INTERPRETER_LLBC);
    for name in ["has_kwarg", "has_vararg"] {
        let graph = lower_function(llbc, name).unwrap_or_else(|e| panic!("lower {name}: {e:?}"));
        let has_niche = graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .any(|op| {
                matches!(
                    &op.kind,
                    OpKind::FieldRead {
                        field,
                        ty: ValueType::Str,
                        ..
                    } if field.vec_part == Some(VecFieldPart::HostNicheWord)
                )
            });
        assert!(
            has_niche,
            "{name} must getattr the host-niche string-option word\n{}",
            graph.dump()
        );
    }
}

fn assert_defined_link_args(graph: &FunctionGraph) {
    use majit_translate::model::LinkArg;
    let mut defined = std::collections::HashSet::new();
    for block in &graph.blocks {
        for input in &block.inputargs {
            defined.insert(input.id());
        }
        for op in &block.operations {
            if let Some(result) = &op.result {
                defined.insert(result.id());
            }
        }
    }
    for (bi, block) in graph.blocks.iter().enumerate() {
        for (ei, link) in block.exits.iter().enumerate() {
            for (ai, arg) in link.args.iter().enumerate() {
                let LinkArg::Value(var) = arg else {
                    continue;
                };
                assert!(
                    defined.contains(&var.id()),
                    "undefined link arg block {bi} exit {ei} slot {ai}: {var:?}\n{}",
                    graph.dump()
                );
            }
        }
    }
}
