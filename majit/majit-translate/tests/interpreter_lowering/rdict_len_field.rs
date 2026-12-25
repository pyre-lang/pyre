//! A residual call to a generic `dont_look_inside` helper must name the
//! instantiation's own funcptr (`annlowlevel.specialize` /
//! `getfunctionptr`). Identity-keyed and module-str-keyed look-inside
//! wrappers therefore residualize under distinct `__inst_` suffixes.
//!
//! `lower_function` has no `SpecQueue`, so this fixture builds the
//! program (`FunctionDesc.cachedgraph` copies) from the two lookup
//! roots that reach `ll_dict_lookup_trampoline`. Dump graphs when
//! `DUMP_RDICT_LEN` is set.
//!
//! `IdentityDictStrategy::length` is `identity_storage(w_dict).len()`.
//! `ModuleDictStrategy::length` is `len(self.unerase(w_dict.dstorage))`
//! (`celldict.py`). `ModuleDictStorage` is an `RDict` alias (`erase({})`),
//! so that `len` is `RDict::len` / `ll_dict_len`.
//! `rordereddict.rtype_len` / `ll_dict_len` emit
//! `getfield(d, "num_live_items")` when the table has no custom eq/hash, so
//! the identity `dicttable` (`mark_dict_non_null`) and the module-dict
//! table length are that header word, not `ll_vec_length` of the first
//! storage word.

use crate::common;

use std::collections::HashSet;

use common::{OBJECT_LLBC, load_llbc, lower_function, shared_context, with_shared_lowering};
use majit_charon_reader::Llbc;
use majit_translate::front::mir::lower_fun_decl;
use majit_translate::model::{CallTarget, FunctionGraph, OpKind};
use majit_translate::{HostStaticAddrs, SemanticProgram};

fn object_llbc() -> &'static Llbc {
    load_llbc(OBJECT_LLBC)
}

fn dump_if_requested(name: &str, graph: &FunctionGraph) {
    let Ok(dir) = std::env::var("DUMP_RDICT_LEN") else {
        return;
    };
    let path = std::path::Path::new(&dir).join(format!("{name}.txt"));
    std::fs::create_dir_all(&dir).ok();
    std::fs::write(&path, graph.dump()).expect("write residual inst dump");
}

fn inst_leaves(graph: &FunctionGraph) -> Vec<String> {
    let mut leaves = Vec::new();
    for op in graph
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter())
    {
        let OpKind::Call { target, .. } = &op.kind else {
            continue;
        };
        let CallTarget::FunctionPath { segments, .. } = target else {
            continue;
        };
        let Some(leaf) = segments.last() else {
            continue;
        };
        if leaf.contains("__inst_") {
            leaves.push(leaf.clone());
        }
    }
    leaves
}

fn program_inst_leaves(program: &SemanticProgram) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for f in &program.functions {
        let graph = f.graph();
        dump_if_requested(&f.name, graph);
        for leaf in inst_leaves(graph) {
            out.push((f.name.clone(), leaf));
        }
    }
    out
}

fn find_inst_leaf<'a>(leaves: &'a [(String, String)], needle: &str) -> Option<&'a str> {
    leaves
        .iter()
        .find(|(_, leaf)| leaf.contains(needle))
        .map(|(_, leaf)| leaf.as_str())
}

pub(crate) fn check_identity_and_module_lookup_residualize_distinct_instantiations(
    program: &SemanticProgram,
) {
    let leaves = program_inst_leaves(program);
    let identity_leaf = find_inst_leaf(&leaves, "IdentityKey").unwrap_or_else(|| {
        panic!(
            "identity instantiation must residualize a distinct __inst_ path\nleaves={leaves:?}\nspecs={:?}",
            program
                .functions
                .iter()
                .filter(|f| f.name.contains("__spec_"))
                .map(|f| f.name.as_str())
                .collect::<Vec<_>>()
        )
    });
    let module_leaf = find_inst_leaf(&leaves, "StrKey").unwrap_or_else(|| {
        panic!(
            "module-str instantiation must residualize a distinct __inst_ path\nleaves={leaves:?}\nspecs={:?}",
            program
                .functions
                .iter()
                .filter(|f| f.name.contains("__spec_"))
                .map(|f| f.name.as_str())
                .collect::<Vec<_>>()
        )
    });
    assert_ne!(
        identity_leaf, module_leaf,
        "distinct instantiations must not share a residual funcptr\nidentity={identity_leaf}\nmodule={module_leaf}"
    );
}

fn is_ll_vec_length(target: &CallTarget) -> bool {
    match target {
        CallTarget::FunctionPath { segments, .. } => segments.last().is_some_and(|leaf| {
            leaf == "ll_vec_length_r" || leaf == "ll_vec_length_i" || leaf == "ll_vec_length_f"
        }),
        _ => false,
    }
}

fn callee_fun_decl_ids(graph: &FunctionGraph) -> Vec<u64> {
    graph
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter())
        .filter_map(|op| match &op.kind {
            OpKind::Call { target, .. } => target.fun_decl_id(),
            _ => None,
        })
        .collect()
}

fn count_length_ops(graph: &FunctionGraph, live_reads: &mut usize, ll_vec_length: &mut usize) {
    for op in graph
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter())
    {
        match &op.kind {
            OpKind::FieldRead { field, .. } if field.name == "num_live_items" => {
                *live_reads += 1;
            }
            OpKind::Call { target, .. } if is_ll_vec_length(target) => {
                *ll_vec_length += 1;
            }
            _ => {}
        }
    }
}

/// `IdentityDictStrategy::length` and `ModuleDictStrategy::length` read
/// `num_live_items` (`rordereddict.rtype_len` / `ll_dict_len`).
#[test]
fn length_reads_num_live_items() {
    let llbc = object_llbc();
    for (name, path, dump_name, owner) in [
        (
            "identity",
            "identitydict::<Impl>::length",
            "identitydict_length",
            "identitydict",
        ),
        // Storage `len` used to live on `ModuleDictStorage` (`celldict::<Impl>::len`).
        (
            "module dict",
            "celldict::<Impl>::length",
            "celldict_length",
            "celldict",
        ),
    ] {
        with_shared_lowering(llbc, |context| {
            let graph =
                lower_function(llbc, path).unwrap_or_else(|e| panic!("lower {path}: {e:?}"));
            dump_if_requested(dump_name, &graph);
            let mut live_reads = 0usize;
            let mut ll_vec_length = 0usize;
            count_length_ops(&graph, &mut live_reads, &mut ll_vec_length);
            let mut seen = HashSet::new();
            let mut pending = callee_fun_decl_ids(&graph);
            let mut dumps = vec![graph.dump()];
            while let Some(id) = pending.pop() {
                if !seen.insert(id) {
                    continue;
                }
                let Some(fd) = llbc.fn_by_id(id) else {
                    continue;
                };
                let callee_path = fd.item_meta.name_path_str();
                if !(callee_path.contains("rordereddict") || callee_path.contains(owner)) {
                    continue;
                }
                let Ok(callee) = lower_fun_decl(context, fd) else {
                    continue;
                };
                count_length_ops(&callee, &mut live_reads, &mut ll_vec_length);
                pending.extend(callee_fun_decl_ids(&callee));
                dumps.push(callee.dump());
            }
            let dump = dumps.join("\n--- callee ---\n");
            assert!(
                live_reads > 0,
                "{name} length must getfield num_live_items (`rordereddict.rtype_len`) somewhere in its call chain\n{dump}"
            );
            assert_eq!(
                ll_vec_length, 0,
                "{name} length must not call ll_vec_length of the first storage word\n{dump}"
            );
        });
    }
}

/// `RDict::lookup`, `next_valid_slot` and `prev_valid_slot` cast an `isize`
/// slot to `usize` after testing `i < 0`. The annotator makes the slot nonneg
/// there, so on wasm32, where an `isize` is narrower than `Signed`, the cast is
/// `cast_int_to_uint` and the JitCode has no `0xffff_ffff` mask. The one in
/// `lookup` stays when the graph is not rtyped (`Transformer` always masks), so
/// this also checks that these bodies reach the rtyped spine.
///
/// The target is read once per process, so the pipeline runs in a child. No
/// helper address is bound.
#[test]
#[ignore = "runs the helper pipeline over two LLBC artifacts as wasm32"]
fn wasm32_slot_casts_after_a_sign_test_have_no_mask() {
    use majit_translate::{AnalyzeConfig, CallPath, GraphTransformConfig, PipelineConfig};

    const TARGET: &str = "wasm32-unknown-unknown";
    if std::env::var("TARGET").as_deref() != Ok(TARGET) {
        let sidecar = |llbc: &str| llbc.replace(".ullbc", &format!(".{TARGET}.layouts.ullbc"));
        let llbcs = [
            common::RLIB_LLBC.to_string(),
            OBJECT_LLBC.to_string(),
            sidecar(common::RLIB_LLBC),
            sidecar(OBJECT_LLBC),
        ];
        for path in &llbcs {
            assert!(std::path::Path::new(path).is_file(), "{path} is missing");
        }
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "rdict_len_field::wasm32_slot_casts_after_a_sign_test_have_no_mask",
                "--ignored",
                "--nocapture",
            ])
            .env("TARGET", TARGET)
            // Anything but TARGET: the pair decides whether this is a cross target.
            .env("HOST", "host")
            .env("CARGO_CFG_TARGET_POINTER_WIDTH", "32")
            .env("CARGO_CFG_TARGET_ARCH", "wasm32")
            .env("CARGO_CFG_TARGET_OS", "unknown")
            .env("CARGO_CFG_TARGET_ENV", "")
            .env(
                "MAJIT_MIR_FRONTEND_LLBC",
                std::env::join_paths(&llbcs).expect("LLBC path list"),
            )
            .output()
            .expect("run the pipeline as wasm32");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "the wasm32 run failed:\n{stdout}{}",
            String::from_utf8_lossy(&output.stderr),
        );
        return;
    }

    let check = || {
        let roots = [
            ["dictmultiobject", "w_dict_lookup_int_strategy"].as_slice(),
            &["dictmultiobject", "w_dict_lookup_bytes_strategy"],
            &["dictmultiobject", "w_dict_items_int_strategy"],
            &["celldict", "ModuleDictStrategy", "prev_entry_slot"],
        ]
        .map(|segments| CallPath::from_segments(segments.iter().map(|s| (*s).to_string())));
        let config = AnalyzeConfig {
            pipeline: PipelineConfig {
                transform: GraphTransformConfig::default(),
                jit_drivers: vec![],
                helper_graphs: vec![],
                register_trait_families: vec![],
                builtin_graphs: vec![],
            },
        };
        let result = majit_translate::analyze_helper_pipeline_with_modules(
            &["rordereddict", "dictmultiobject", "celldict"],
            &roots,
            &config,
            &[],
            &[],
            HostStaticAddrs::default(),
        );
        for name in [
            "RDict::lookup__spec_i64_",
            "RDict::lookup__spec_BytesKey_",
            "RDict::next_valid_slot__spec_",
            "RDict::prev_valid_slot__spec_",
        ] {
            let dumps: Vec<_> = result
                .jitcodes_by_path
                .iter()
                .filter(|(path, _)| path.segments.join("::").contains(name))
                .map(|(_, jitcode)| jitcode.dump())
                .collect();
            assert!(!dumps.is_empty(), "no JitCode of {name}");
            for dump in dumps {
                assert!(!dump.contains("$4294967295"), "{name} masks:\n{dump}");
            }
        }
    };
    std::thread::Builder::new()
        .stack_size(1 << 30)
        .spawn(check)
        .expect("spawn the pipeline thread")
        .join()
        .expect("the pipeline thread");
}

/// `ll_keyeq_custom` / `ll_keyhash_custom` read the callback pair off the
/// table (`rordereddict.py`), so every object-keyed `get_empty_storage` body
/// lowers and stores it: the annotator learns the two fields from that store.
#[test]
fn object_keyed_empty_storage_stores_its_callbacks() {
    let llbc = object_llbc();
    let mut owners = std::collections::BTreeSet::new();
    with_shared_lowering(llbc, |context| {
        for fd in llbc.iter_local_fns() {
            let path = fd.item_meta.name_path_str();
            if path.rsplit("::").next() != Some("get_empty_storage") {
                continue;
            }
            let graph =
                lower_fun_decl(context, fd).unwrap_or_else(|e| panic!("lower {path}: {e:?}"));
            for op in graph.blocks.iter().flat_map(|block| &block.operations) {
                if let OpKind::FieldWrite { field, .. } = &op.kind
                    && matches!(
                        field.name.as_str(),
                        "hash_builder.fnkeyeq" | "hash_builder.fnkeyhash"
                    )
                {
                    owners.insert((
                        field.owner_root.clone().unwrap_or_default(),
                        field.name.clone(),
                    ));
                }
            }
        }
    });
    for value in ["()", "*mut PyObject"] {
        for callback in ["fnkeyeq", "fnkeyhash"] {
            assert!(
                owners.iter().any(|(owner, field)| {
                    owner.contains(&format!("<ObjectKey,{value},"))
                        && field == &format!("hash_builder.{callback}")
                }),
                "no store of {callback} for value type {value}: {owners:?}"
            );
        }
    }
}

/// Every object-keyed table holds the same callback pair, so the annotator
/// sees one function per field. The table is a native struct whose two words
/// compiled code reads, so the assembled `get_empty_storage` still stores both.
///
/// The pipeline takes its LLBC set from the environment, so it runs in a child.
#[test]
#[ignore = "runs the helper pipeline over two LLBC artifacts"]
fn object_keyed_empty_storage_jitcode_stores_a_single_callback_pair() {
    use majit_translate::jitcode::ConstIRelocKind;
    use majit_translate::{AnalyzeConfig, CallPath, GraphTransformConfig, PipelineConfig};

    const LLBC_ENV: &str = "MAJIT_MIR_FRONTEND_LLBC";
    if std::env::var_os(LLBC_ENV).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "rdict_len_field::object_keyed_empty_storage_jitcode_stores_a_single_callback_pair",
                "--ignored",
                "--nocapture",
            ])
            .env(
                LLBC_ENV,
                std::env::join_paths([common::RLIB_LLBC, OBJECT_LLBC]).expect("LLBC path list"),
            )
            .output()
            .expect("run the pipeline");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "the pipeline run failed:\n{stdout}{}",
            String::from_utf8_lossy(&output.stderr),
        );
        return;
    }

    let check = || {
        let roots = [
            ["dictmultiobject", "ObjectDictStrategy", "get_empty_storage"],
            ["setobject", "ObjectSetStrategy", "get_empty_storage"],
        ]
        .map(|segments| CallPath::from_segments(segments.map(str::to_string)));
        let config = AnalyzeConfig {
            pipeline: PipelineConfig {
                transform: GraphTransformConfig::default(),
                jit_drivers: vec![],
                helper_graphs: vec![],
                register_trait_families: vec![],
                builtin_graphs: vec![],
            },
        };
        let result = majit_translate::analyze_helper_pipeline_with_modules(
            &[
                "rordereddict",
                "dictmultiobject",
                "setobject",
                "dict_callbacks",
            ],
            &roots,
            &config,
            &[],
            &[],
            HostStaticAddrs::default(),
        );
        let mut stores = 0;
        for (path, jitcode) in result.jitcodes_by_path.iter() {
            if path.last_segment() != Some("get_empty_storage") {
                continue;
            }
            stores += 1;
            let relocs = &jitcode.body().reloc_consts_i;
            for callback in ["space_eq_w", "space_hash_w"] {
                assert!(
                    relocs.iter().any(|reloc| matches!(
                        &reloc.kind,
                        ConstIRelocKind::FnAddr { path, .. }
                            if path.rsplit("::").next() == Some(callback)
                    )),
                    "{} stores no {callback}: {relocs:?}\n{}",
                    path.segments.join("::"),
                    jitcode.dump(),
                );
            }
        }
        assert_eq!(stores, roots.len());
    };
    std::thread::Builder::new()
        .stack_size(1 << 30)
        .spawn(check)
        .expect("spawn the pipeline thread")
        .join()
        .expect("the pipeline thread");
}

/// `jit_raw_memcopy` takes signed words. `copy_nonoverlapping` between two
/// items blocks computes `items[0]` as an unsigned address, which has to be
/// converted like a cast pointer: a second caller with the other signedness
/// would be a `UnionError` on the helper's inputs.
#[test]
fn items_block_copy_passes_signed_addresses() {
    assert_raw_memcopy_addresses("object_array::grow_instance_items_block", "intmask");
}

/// A `*const u8` that `<*const u8>::add` produced is a `Ptr`
/// (`lltype.direct_ptradd`), whatever word its declared type maps to, so its
/// address is a `cast_ptr_to_int`.
#[test]
fn byte_pointer_copy_passes_signed_addresses() {
    assert_raw_memcopy_addresses("lowlevel_string::copy_string_contents", "cast_ptr_to_int");
}

fn assert_raw_memcopy_addresses(function: &str, address_producer: &str) {
    let llbc = object_llbc();
    let context = shared_context(llbc);
    let fd = llbc
        .iter_local_fns()
        .find(|fd| fd.item_meta.name_path_str().ends_with(function))
        .unwrap_or_else(|| panic!("{function} present in the shipped LLBC"));
    let graph = lower_fun_decl(context, fd).unwrap_or_else(|e| panic!("lower {function}: {e:?}"));
    let ops: Vec<_> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .collect();
    let leaf_and_args = |kind: &OpKind| match kind {
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } => Some((segments.last().cloned().unwrap_or_default(), args.clone())),
        _ => None,
    };
    let copies: Vec<_> = ops
        .iter()
        .filter_map(|op| leaf_and_args(&op.kind))
        .filter(|(leaf, _)| leaf == "jit_raw_memcopy")
        .collect();
    assert_eq!(copies.len(), 1, "one block copy; ops={ops:?}");
    for arg in &copies[0].1[..2] {
        let addr = arg.as_variable().expect("a computed address");
        let producer = ops
            .iter()
            .find(|op| op.result.as_ref() == Some(addr))
            .and_then(|op| leaf_and_args(&op.kind));
        assert!(
            producer
                .as_ref()
                .is_some_and(|(leaf, _)| leaf == address_producer),
            "the address must be a signed word; producer={producer:?}"
        );
    }
}
