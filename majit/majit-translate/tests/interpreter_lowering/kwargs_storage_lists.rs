//! `KwargsDictStrategy` storage is a `tuple2` of two `rlist.py` LISTs
//! (`kwargsdict.py get_empty_storage`): reading one is a `getfield` of the
//! tuple, then `length` / `items` of the list.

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

/// `keys_w[i]` reads the item in place, not a copy of the list.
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

/// `len(self.unerase(w_dict.dstorage)[0])`: `tuple.item0`, then `l.length`.
#[test]
fn kwargs_length_reads_the_list_length_field() {
    let llbc = object_llbc();
    for name in [
        "w_dict_kwargs_len",
        "_orig_kwargs_getitem_correct_indirection",
    ] {
        let graph = lower_function(llbc, name).unwrap_or_else(|e| panic!("lower {name}: {e:?}"));
        assert!(
            reads_field(&graph, &["__pos_0", "0"]),
            "{name} must read the first list of the tuple\n{}",
            graph.dump()
        );
        assert_defined_link_args(&graph);
    }
    let graph = lower_function(llbc, "rlist::ll_length").expect("lower rlist::ll_length");
    assert!(
        reads_field(&graph, &["length"]),
        "ll_length is a getfield of `length`\n{}",
        graph.dump()
    );
}

/// `([], [])` is two `ll_newemptylist` calls and one `tuple2` constructor.
#[test]
fn kwargs_get_empty_storage_is_newtuple_of_two_empty_lists() {
    let llbc = object_llbc();
    let graph = lower_function(llbc, "kwargsdict::<Impl>::get_empty_storage")
        .expect("lower kwargsdict::<Impl>::get_empty_storage");
    let ops: Vec<_> = graph
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter())
        .collect();
    let empty_lists = ops
        .iter()
        .filter(|op| {
            matches!(
                &op.kind,
                OpKind::Call { target: CallTarget::FunctionPath { segments, .. }, .. }
                    if segments.last().map(String::as_str) == Some("ll_newemptylist")
            )
        })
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
    assert_eq!(empty_lists, 2, "{}", graph.dump());
    assert_eq!(tuple_ctors, 1, "{}", graph.dump());
}

fn reads_field(graph: &FunctionGraph, names: &[&str]) -> bool {
    graph
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter())
        .any(|op| {
            matches!(
                &op.kind,
                OpKind::FieldRead { field, .. } if names.contains(&field.name.as_str())
            )
        })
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
