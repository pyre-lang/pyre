use crate::common;

use std::collections::HashSet;

use common::{
    INTERPRETER_LLBC, MODULE_LLBC, OBJECT_LLBC, RLIB_LLBC,
    build_semantic_program_from_llbcs_with_static_addrs_and_function_names, load_llbc,
    lower_function, lower_named, lower_named_with_static_addrs, with_llbc_link_state,
};
use majit_charon_reader::Llbc;
use majit_translate::{
    CallPath,
    ErrorCarrierSpec,
    FunctionGraph,
    HeuristicLayoutProvider,
    HostStaticAddrs,
    LayoutProvider,
    SemanticProgram,
    annotator::classdesc::register_struct_fields_with_layout,
    codewriter::{
        CodeWriter,
        call::CallControl,
        jtransform::{GraphTransformConfig, Transformer, transform_graph},
    },
    flowspace::argument::Signature,
    // build_semantic_* on shared artefacts goes through common.
    model::{
        ArrayGcKind, CallTarget, ConcreteType, ExitSwitch, LinkArg, OpKind, ValueType,
        VecFieldPart, getkind,
    },
    translator::rtyper::{
        legacy_annotator, legacy_resolve,
        lltypesystem::{
            lltype::{LowLevelType, PtrTarget},
            rstr::STRPTR,
        },
    },
};

const ERROR_CARRIER: ErrorCarrierSpec<'static> = ErrorCarrierSpec {
    carrier_path: "pyre_interpreter::error::PyError",
    carrier_class: "",
    carrier_wrappers: &[],
    to_exc_object: Some(&["pyre_interpreter", "error", "pyerror_to_exc_object"]),
    from_exc_object: Some(("PyError", "from_exc_object")),
};

/// Interpreter graphs lowered once with the default static addresses
/// and checked by the helpers it calls.
#[test]
fn default_address_graphs() {
    let interpreter_llbc = load_llbc(INTERPRETER_LLBC);
    let object_llbc = load_llbc(OBJECT_LLBC);
    let program = build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        &[interpreter_llbc, object_llbc],
        HostStaticAddrs::default(),
        &[
            "importing",
            "descroperation",
            "pycode",
            "baseobjspace",
            "shared_opcode",
            "eval",
            "pyopcode",
        ],
        &[
            "dunder_import_absolute_head",
            "pin_free_builtin_ord",
            "compare_slot_rest",
            "w_code_get_ptr",
            "w_code_addr2line",
            // Called by `w_code_addr2line`; its annotation needs the callee.
            "w_code_firstlineno_raw",
            "w_code_filename_obj",
            "code_filename_bytes",
            "is_coroutine",
            "dunder_import_inner",
            "eval_loop",
        ],
    )
    .expect("lower the default-address graphs");
    check_dunder_import_lowers_str_find_and_slice_to_rpython_ops(&program);
    check_bytes_ordering_leaves_ll_strcmp_to_w_bytes_object_methods(&program);
    check_dunder_import_inner_erases_pin_roots(&program);
    check_pycode_code_ptr_is_raw_int_kind(&program);
}

/// `dunder_import_absolute_head` is the empty-fromlist arm that holds
/// `modulename.find('.')` and `modulename[:dotindex]` on a `Ptr(STR)`
/// (`rstr.py` `LLHelpers.ll_find_char` / `ll_stringslice_startstop`);
/// `dunder_import` itself delegates to it and carries neither call.
fn check_dunder_import_lowers_str_find_and_slice_to_rpython_ops(program: &SemanticProgram) {
    let function = program
        .functions
        .iter()
        .find(|f| f.name == "dunder_import_absolute_head")
        .expect("dunder_import_absolute_head graph");

    assert_eq!(
        program
            .struct_fields
            .field_type("W_TupleObject", "wrappeditems"),
        Some("[*mut PyObject]"),
        "PyPy tuple storage must project as GcArray(OBJECTPTR), not ItemsBlock"
    );
    let data_layout = program.struct_fields.field_type("W_BytesObject", "data");
    assert!(
        matches!(
            data_layout,
            Some("*const BytesBlock") | Some("*const Utf8Str")
        ),
        "W_BytesObject.data is rstr.STR (`W_BytesObject._value`), a Ptr(STR); Charon spells the BytesBlock alias as Utf8Str, got {data_layout:?}"
    );

    let ops = function
        .graph()
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .collect::<Vec<_>>();
    assert!(
        ops.iter().any(|op| matches!(
            &op.kind,
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if segments.last().map(String::as_str) == Some("ll_stringslice_startstop")
        )),
        "dotted head is rstr LLHelpers.ll_stringslice_startstop of the name STR"
    );
    assert!(
        ops.iter().any(|op| matches!(
            &op.kind,
            OpKind::Call {
                target: CallTarget::Method { name, .. },
                ..
            } if name == "find"
        )),
        "dot search is the STR find method (rstr LLHelpers.ll_find_char)"
    );
    assert!(!ops.iter().any(|op| matches!(
        &op.kind,
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            ..
        } if segments.starts_with(&["core".to_string(), "str".to_string()])
            && matches!(segments.last().map(String::as_str), Some("find" | "index"))
    )));
}

/// Tuple length is `ll_fixed_length` on `wrappeditems`, the fixed list.
/// It must not call `items_block_capacity`, which also receives the
/// resizable list's `ll_items` pointer.
#[test]
fn tuple_len_reads_the_fixed_list_not_the_items_block() {
    let llbc = load_llbc(OBJECT_LLBC);
    let program = build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        &[llbc],
        HostStaticAddrs::default(),
        &["tupleobject"],
        &["w_tuple_len"],
    )
    .expect("lower tupleobject::w_tuple_len");
    let function = program
        .functions
        .iter()
        .find(|f| f.name == "w_tuple_len")
        .expect("w_tuple_len graph");
    let ops = function
        .graph()
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .collect::<Vec<_>>();
    assert!(
        ops.iter().any(|op| matches!(
            &op.kind,
            OpKind::ArrayLen {
                array_type_id: Some(id),
                array: _,
                nolength: false,
                gckind: ArrayGcKind::Gc,
                ..
            } if id == "majit::object_ref_gcarray"
        )),
        "wrappeditems length is arraylen on the fixed list"
    );
    assert!(
        !ops.iter().any(|op| matches!(
            &op.kind,
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if segments.last().map(String::as_str) == Some("items_block_capacity")
        )),
        "the fixed list must not enter items_block_capacity"
    );
}

/// Tuple item read is `getarrayitem_gc` on `wrappeditems`
/// (`rlist.py` `ll_getitem_fast` / `FixedSizeListRepr`). The
/// `items_block_items_base` accessor aliases to that array header.
#[test]
fn tuple_getitem_reads_the_fixed_list_not_the_items_block() {
    let llbc = load_llbc(OBJECT_LLBC);
    let program = build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        std::slice::from_ref(llbc),
        HostStaticAddrs::default(),
        &["tupleobject"],
        &["w_tuple_getitem_known"],
    )
    .expect("lower tupleobject::w_tuple_getitem_known");
    let function = program
        .functions
        .iter()
        .find(|f| f.name == "w_tuple_getitem_known")
        .expect("w_tuple_getitem_known graph");
    let ops = function
        .graph()
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .collect::<Vec<_>>();
    assert!(
        ops.iter().any(|op| matches!(
            &op.kind,
            OpKind::ArrayRead {
                array_type_id: Some(id),
                array: _,
                ..
            } if id == "majit::object_ref_gcarray"
        )),
        "wrappeditems item is getarrayitem on the fixed list"
    );
    assert!(
        !ops.iter().any(|op| matches!(
            &op.kind,
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if segments.last().map(String::as_str) == Some("items_block_items_base")
        )),
        "the fixed list must not enter items_block_items_base"
    );
}

/// `W_BytesObject.descr_lt` compares the two `STR` payloads
/// (`rstr.py` `LLHelpers.ll_strcmp` / `stroruni.cmp`). The exact-bytes arms
/// read `&BYTES_TYPE`, and the rtyper declines a graph that reads a static
/// type object, which leaves a `stroruni.cmp` operand without `Ptr(STR)`.
/// So the arms call the `W_BytesObject.descr_*` methods, which own the
/// `ll_strcmp` / `ll_streq` call, and never a slice helper.
fn check_bytes_ordering_leaves_ll_strcmp_to_w_bytes_object_methods(program: &SemanticProgram) {
    for name in ["pin_free_builtin_ord", "compare_slot_rest"] {
        let function = program
            .functions
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("{name} graph"));
        let ops = function
            .graph()
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .collect::<Vec<_>>();
        assert!(
            !ops.iter().any(|op| matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if matches!(
                    segments.last().map(String::as_str),
                    Some("jit_ll_strcmp" | "w_bytes_data")
                )
            )),
            "{name} must not call jit_ll_strcmp or w_bytes_data"
        );
    }
}

/// `ll_list_obj_capacity` is `len(l.items)` on the resizable list's
/// `ItemsBlock` header. That header is not a fixed-list GcArray, so the
/// call stays.
#[test]
fn list_items_capacity_stays_on_the_items_block() {
    let llbc = load_llbc(OBJECT_LLBC);
    let program = build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        &[llbc],
        HostStaticAddrs::default(),
        &["listobject"],
        &["ll_list_obj_capacity"],
    )
    .expect("lower listobject::ll_list_obj_capacity");
    let function = program
        .functions
        .iter()
        .find(|f| f.name == "ll_list_obj_capacity")
        .expect("ll_list_obj_capacity graph");
    let ops = function
        .graph()
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .collect::<Vec<_>>();
    assert!(
        ops.iter().any(|op| matches!(
            &op.kind,
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if segments.last().map(String::as_str) == Some("items_block_capacity")
        )),
        "ItemsBlock capacity stays a call"
    );
    assert!(
        !ops.iter()
            .any(|op| matches!(&op.kind, OpKind::ArrayLen { .. })),
        "the items header is not ll_fixed_length"
    );
}

/// `PyCode.code_ptr` is a leaked `CodeObject` address. `history.getkind` of
/// a `Ptr` whose `TO._gckind == 'raw'` is `"int"`; a generic `*const ()`
/// rule would also bank `Function.code` / `PyFrame.pycode`.
fn check_pycode_code_ptr_is_raw_int_kind(program: &SemanticProgram) {
    let spelling = program
        .struct_fields
        .field_type("PyCode", "code_ptr")
        .expect("PyCode.code_ptr harvested");
    // `field_row_struct_identity` intern's a raw-pointer field as
    // `lltype.py` `Ptr` of the TypeDecl identity (`class_identity_spelling`
    // / `intern_adt_type_decl_identity`), so a unique-leaf `CodeObject`
    // harvest is `*const bytecode::UnverifiedCodeObject<…>` when the pointee carries
    // type args.
    let pointee = spelling.strip_prefix("*const ").unwrap_or(spelling);
    let leaf = pointee.split('<').next().unwrap_or(pointee);
    assert!(
        leaf == "UnverifiedCodeObject" || leaf.ends_with("::UnverifiedCodeObject"),
        "PyCode.code_ptr spelling must intern UnverifiedCodeObject, got {spelling}"
    );
    let w_code = program
        .functions
        .iter()
        .find(|f| f.name == "w_code_get_ptr")
        .expect("w_code_get_ptr graph");
    let code_ptr_result = w_code
        .graph()
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .find_map(|op| match &op.kind {
            OpKind::FieldRead { field, .. } if field.name == "code_ptr" => {
                Some(op.result.clone().expect("code_ptr FieldRead result"))
            }
            _ => None,
        })
        .expect("w_code_get_ptr reads PyCode.code_ptr");

    let filename = program
        .functions
        .iter()
        .find(|f| f.name == "w_code_filename_obj")
        .expect("w_code_filename_obj graph");
    assert!(
        filename
            .graph()
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .any(|op| matches!(
                &op.kind,
                OpKind::FieldRead { field, .. } if field.name == "w_filename"
            )),
        "w_code_filename_obj reads PyCode.w_filename"
    );
    assert!(
        !filename
            .graph()
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .any(|op| matches!(
                &op.kind,
                OpKind::FieldRead { field, .. } if field.name == "code_ptr"
            )),
        "w_code_filename_obj does not load code_ptr; w_filename is realized at construction"
    );

    // Same annotation as the two-phase prepass (`dual_gate_publish_concretetypes`).
    // A `*const CodeObject` value that is dereferenced must not annotate as
    // SomeInteger, or `getattr` of `flags` / `varnames` skips the graph.
    {
        let mut entries: Vec<_> = program.struct_field_attrs.iter().collect();
        entries.sort_by(|a, b| a.0.cmp(b.0));
        for (qualified, fields) in entries {
            let layout_pairs: Option<Vec<(String, String)>> =
                program.struct_fields.fields.get(qualified).map(|rows| {
                    rows.iter()
                        .map(|row| (row.name.clone(), row.ty.clone()))
                        .collect()
                });
            register_struct_fields_with_layout(qualified, fields, layout_pairs.as_deref());
        }
    }
    let is_coroutine = program
        .functions
        .iter()
        .find(|f| f.name == "is_coroutine" && f.module_path == "baseobjspace")
        .expect("baseobjspace::is_coroutine graph");
    // Intern keys are `canonical_struct_name` of the crate-stripped TypeDecl
    // path (`bytecode::UnverifiedCodeObject`). Production publishes struct_origins
    // before annotation; do the same so a bare `UnverifiedCodeObject` intern lands
    // on that identity.
    majit_ir::descr::register_struct_origins(program.struct_origins.clone());
    let mut callcontrol = CallControl::new();
    callcontrol.set_known_struct_names(program.known_struct_names.clone());
    callcontrol.set_struct_fields(program.struct_fields.clone());
    callcontrol.set_enum_variant_by_discriminant(program.enum_variant_by_discriminant.clone());
    callcontrol.raw_alloc_flavor_structs = program.raw_alloc_flavor_structs.clone();
    // `_offset2lineno` is `dont_look_inside`; production registers it as a
    // signature-only residual stub (`collect_policy_opaque_fn_stubs_from_llbc`).
    // The filtered test lowering has no stub harvest, so install the i32
    // return here before the first dual-gate builds the registry.
    callcontrol.unsafe_fn_stubs.push((
        vec![
            "pyre_interpreter".into(),
            "pycode".into(),
            "_offset2lineno".into(),
        ],
        Signature::new(vec!["w_code".into(), "addrq".into()], None, None),
        Some("i64".into()),
        None,
        None,
        None,
        None,
    ));
    for func in &program.functions {
        let path = if func.module_path.is_empty() {
            CallPath::from_segments([func.name.as_str()])
        } else {
            CallPath::from_segments([func.module_path.as_str(), func.name.as_str()])
        };
        callcontrol.register_function_graph(path, func.graph().clone());
    }
    let mut cw = CodeWriter::new();
    let skip = cw
        .dual_gate_skip_reason(is_coroutine.graph(), &callcontrol)
        .expect("dual-gate of is_coroutine");
    if let Some(reason) = skip.as_deref() {
        assert!(
            !reason.contains("on Integer") && !reason.contains("CodeObject) ∪ Integer"),
            "is_coroutine must not annotate *const CodeObject as SomeInteger: {reason}"
        );
    }

    let addr2line = program
        .functions
        .iter()
        .find(|f| f.name == "w_code_addr2line")
        .expect("w_code_addr2line graph");
    cw.dual_gate_publish_concretetypes(
        w_code.graph(),
        &mut callcontrol,
        &CallPath::from_segments(["w_code_get_ptr"]),
    );
    cw.dual_gate_publish_concretetypes(
        addr2line.graph(),
        &mut callcontrol,
        &CallPath::from_segments(["w_code_addr2line"]),
    );

    let bk = callcontrol.bookkeeper().expect("dual-gate bookkeeper");
    let classdef = bk
        .getuniqueclassdef_for_struct_root("UnverifiedCodeObject")
        .expect("UnverifiedCodeObject classdef");
    let flavor = classdef
        .borrow()
        .classdesc
        .borrow()
        .pyobj
        .class_get("_alloc_flavor_");
    assert_eq!(
        flavor.as_ref().and_then(|v| v.as_text()).as_deref(),
        Some("raw"),
        "getgcflavor reads _alloc_flavor_ = raw off the CodeObject classdesc"
    );

    assert_eq!(
        FunctionGraph::concretetype_of(&code_ptr_result),
        ConcreteType::Signed,
        "FieldRead of PyCode.code_ptr has kind 'i'"
    );
    let rewritten = transform_graph(addr2line.graph(), &GraphTransformConfig::default());
    for op in rewritten
        .graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
    {
        let dump = format!("{:?}", op.kind);
        assert!(
            !dump.contains("ptr_iszero") && !dump.contains("ptr_nonzero"),
            "w_code_addr2line must lower the null test as an int op: {dump}"
        );
    }

    fn run_legacy(graph: &FunctionGraph, raw: &HashSet<String>) {
        for var in graph.iter_variables() {
            *var.annotation.borrow_mut() = None;
            *var.concretetype.borrow_mut() = None;
        }
        legacy_annotator::annotate(graph);
        legacy_resolve::resolve_types(graph, raw);
    }

    let filename_bytes = program
        .functions
        .iter()
        .find(|f| f.name == "code_filename_bytes")
        .expect("code_filename_bytes graph");
    let filename_bytes_graph = filename_bytes.graph();
    let filename_bytes_code_ptr = filename_bytes_graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .find_map(|op| match &op.kind {
            OpKind::FieldRead { field, .. } if field.name == "code_ptr" => {
                Some(op.result.clone().expect("code_ptr FieldRead result"))
            }
            _ => None,
        })
        .expect("code_filename_bytes reads PyCode.code_ptr");
    run_legacy(filename_bytes_graph, &program.raw_alloc_flavor_structs);
    assert_eq!(
        FunctionGraph::concretetype_of(&filename_bytes_code_ptr),
        ConcreteType::Signed,
        "legacy resolve of code_filename_bytes code_ptr FieldRead is Signed"
    );

    run_legacy(filename_bytes_graph, &HashSet::new());
    assert_eq!(
        FunctionGraph::concretetype_of(&filename_bytes_code_ptr),
        ConcreteType::GcRef,
        "empty harvest cannot int-bank at the legacy layer"
    );
}

fn production_addrs() -> HostStaticAddrs<'static> {
    HostStaticAddrs {
        error_carrier: ERROR_CARRIER,
        ..Default::default()
    }
}

/// `utf8_error_handler` and `do_warn_explicit` each contain a `?` whose
/// Continue arm is `unreachable!()`. After simplify prunes that Panic arm,
/// the ControlFlow `__discriminant` read is gone; the front end must still
/// lower both graphs.
#[test]
fn utf8_error_handler_and_do_warn_explicit_lower_question_sites() {
    let interpreter_llbc = load_llbc(INTERPRETER_LLBC);
    let addrs = production_addrs();
    for name in [
        "pyre_interpreter::typedef::utf8_error_handler",
        "pyre_interpreter::module::_warnings::do_warn_explicit",
    ] {
        match lower_named_with_static_addrs(interpreter_llbc, name, addrs) {
            Ok(graph) => {
                assert!(!graph.blocks.is_empty(), "{name} lowered to an empty graph");
            }
            Err(err) => {
                let msg = err.to_string();
                assert!(
                    !msg.contains("unsupported MIR")
                        && !msg.contains("lacks the ControlFlow __discriminant read"),
                    "{name} failed to lower: {msg}"
                );
                panic!("{name} failed to lower: {msg}");
            }
        }
    }
}

fn check_utf8_error_handler_and_do_warn_explicit_have_graphs(program: &SemanticProgram) {
    for name in ["utf8_error_handler", "do_warn_explicit"] {
        let function = program
            .functions
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("{name} graph was not produced"));
        assert!(!function.graph().blocks.is_empty(), "{name} graph is empty");
    }
}

fn residual_function_paths(graph: &FunctionGraph) -> Vec<&[String]> {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => Some(segments.as_slice()),
            _ => None,
        })
        .collect()
}

/// Interpreter graphs lowered once with the production static addresses
/// and checked by the helpers it calls.
#[test]
fn production_address_graphs() {
    let interpreter_llbc = load_llbc(INTERPRETER_LLBC);
    let object_llbc = load_llbc(OBJECT_LLBC);
    let program = build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        &[interpreter_llbc, object_llbc],
        production_addrs(),
        &[
            "display",
            "module::_sre::interp_sre",
            "type_methods",
            "error",
            "eval",
            "typedef",
            "module::_warnings",
            "pyopcode",
            "pyframe",
            "pycode",
            "gc_roots",
            "unicodeobject",
        ],
        &[
            "sre_pattern_flag_tail",
            "unknown_code_point_display",
            "unicode_decode_error_str",
            "oefmt",
            "write_unraisable_first_line",
            "dict_merge",
            "utf8_error_handler",
            "do_warn_explicit",
            "load_name_from_code",
            "w_code_const",
            "code_constants",
            "pyobject_from_constant",
            "realize_code_constant",
            "w_code_qualname_obj",
            "w_code_get_ptr",
            "publish_code_slot_store_rooting",
            "push_roots",
            "pin_root",
            "root_scope_close",
            "w_str_new",
        ],
    )
    .expect("lower the production-address graphs");
    check_default_spec_lower_hex_collapses_to_mod_pct_x(&program);
    check_oefmt_has_no_residual_vec_index(&program);
    check_oefmt_expected_fmt_arg_args_come_from_unichr_or_char_const(&program);
    check_raising_op_result_does_not_flow_into_exception_link(&program);
    check_utf8_error_handler_and_do_warn_explicit_have_graphs(&program);
    check_execute_store_name_names_index_is_raw_item_address(&program);
    check_w_code_const_constants_index_is_raw_item_address(&program);
    check_w_code_qualname_obj_get_ptr_call_result_is_raw_int(&program);
}

/// Raw cells that nothing reads, or that only a fmt `Argument::new_*`
/// takes. A local's cell is read by a `raw_load` or by another call.
fn raw_mallocs_without_a_reader(graph: &majit_translate::model::FunctionGraph) -> usize {
    use majit_translate::model::LinkArg;
    let ops = || graph.blocks.iter().flat_map(|block| &block.operations);
    ops()
        .filter(|op| matches!(op.kind, OpKind::RawMalloc { .. }))
        .filter(|malloc| {
            let mut names = vec![malloc.result.clone().expect("RawMalloc result")];
            let mut next = 0;
            while next < names.len() {
                let name = names[next].clone();
                next += 1;
                for exit in graph.blocks.iter().flat_map(|block| &block.exits) {
                    let target = graph
                        .blocks
                        .iter()
                        .find(|block| block.id == exit.target)
                        .expect("link target");
                    for (arg, input) in exit.args.iter().zip(&target.inputargs) {
                        if matches!(arg, LinkArg::Value(v) if *v == name) && !names.contains(input)
                        {
                            names.push(input.clone());
                        }
                    }
                }
            }
            !ops().any(|op| match &op.kind {
                OpKind::Call { target, args, .. } => {
                    let is_fmt_argument = matches!(
                        target,
                        CallTarget::FunctionPath { segments, .. }
                            if segments.iter().any(|segment| segment == "Argument")
                    );
                    !is_fmt_argument
                        && args
                            .iter()
                            .filter_map(|arg| arg.as_variable())
                            .any(|arg| names.contains(arg))
                }
                OpKind::RawLoad { base, .. } => names.contains(base),
                _ => false,
            })
        })
        .count()
}

/// Default-spec `{:x}` (`sre_pattern_flag_tail`, `unknown_code_point_display`)
/// collapses to `'%x' % r_uint`; proven-u8 `{:02x}` (`unicode_decode_error_str`)
/// stays the nibble lookup. No `alloc::fmt::format` and no 16-nibble unroll.
fn check_default_spec_lower_hex_collapses_to_mod_pct_x(program: &SemanticProgram) {
    let names = [
        "sre_pattern_flag_tail",
        "unknown_code_point_display",
        "unicode_decode_error_str",
    ];
    let mut found = Vec::new();
    let mut leftover_fmt = Vec::new();
    let mut leftover_spill = Vec::new();
    let mut missing_pct_x = Vec::new();
    let mut unrolled = Vec::new();
    for function in &program.functions {
        if !names.contains(&function.name.as_str()) {
            continue;
        }
        found.push(function.name.clone());
        let graph = function.graph();
        let paths = residual_function_paths(graph);
        if paths.iter().any(|segments| {
            segments.len() >= 2
                && segments[segments.len() - 2..] == ["fmt".to_string(), "format".to_string()]
        }) {
            leftover_fmt.push(function.name.clone());
        }
        if raw_mallocs_without_a_reader(graph) > 0 {
            leftover_spill.push(function.name.clone());
        }
        let getslice = paths
            .iter()
            .filter(|segments| segments.last().map(String::as_str) == Some("__getslice_rangeto"))
            .count();
        if getslice > 2 {
            unrolled.push(format!("{}:{getslice}", function.name));
        }
        let has_pct_x_mod = graph.blocks.iter().any(|block| {
            block.operations.iter().any(|op| {
                let OpKind::BinOp { op: name, lhs, .. } = &op.kind else {
                    return false;
                };
                if name != "mod" {
                    return false;
                }
                graph.blocks.iter().any(|b| {
                    b.operations.iter().any(|prod| {
                        prod.result.as_ref().map(|r| r.id()) == Some(lhs.id())
                            && matches!(
                                &prod.kind,
                                OpKind::Call {
                                    target: CallTarget::FunctionPath { segments, .. },
                                    ..
                                } if segments.as_slice()
                                    == ["__str_const".to_string(), "%x".to_string()]
                            )
                    })
                })
            })
        });
        if matches!(
            function.name.as_str(),
            "sre_pattern_flag_tail" | "unknown_code_point_display"
        ) && !has_pct_x_mod
        {
            missing_pct_x.push(function.name.clone());
        }
    }
    for name in names {
        assert!(
            found.iter().any(|n| n == name),
            "{name} was not lowered, got {found:?}"
        );
    }
    assert!(
        leftover_fmt.is_empty(),
        "alloc::fmt::format must be consumed, leftover {leftover_fmt:?}"
    );
    assert!(
        leftover_spill.is_empty(),
        "collapsed Argument::new_* must delete its call-scoped cell, leftover {leftover_spill:?}"
    );
    assert!(
        missing_pct_x.is_empty(),
        "default-spec {{:x}} must become BinOp mod of __str_const(\"%x\"), missing {missing_pct_x:?}"
    );
    assert!(
        unrolled.is_empty(),
        "hex collapse must not unroll digits: {unrolled:?}"
    );

    // `transform_graph_to_jitcode` folds `__str_const` to `ConstStr`
    // before jtransform. The leftover `'%x' % r_uint` must become
    // `jit_ll_int2hex`, not `int_mod` over a Ptr/ref.
    for function in &program.functions {
        if !matches!(
            function.name.as_str(),
            "sre_pattern_flag_tail" | "unknown_code_point_display"
        ) {
            continue;
        }
        let mut graph = function.graph().clone();
        for block in graph.blocks.iter_mut() {
            for op in block.operations.iter_mut() {
                let OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    args,
                    ..
                } = &op.kind
                else {
                    continue;
                };
                if args.is_empty() && segments.len() == 2 && segments[0] == "__str_const" {
                    op.kind = OpKind::ConstStr(segments[1].as_bytes().to_vec());
                }
            }
        }
        let rewritten = transform_graph(&graph, &GraphTransformConfig::default());
        for op in rewritten
            .graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
        {
            let OpKind::BinOp {
                op: name, lhs, rhs, ..
            } = &op.kind
            else {
                continue;
            };
            if name != "mod" && name != "int_mod" {
                continue;
            }
            let lhs_ct = FunctionGraph::concretetype_of(lhs);
            let rhs_ct = FunctionGraph::concretetype_of(rhs);
            assert!(
                lhs_ct != ConcreteType::GcRef && rhs_ct != ConcreteType::GcRef,
                "{}: string-format mod must not survive jtransform as int_mod \
                 with a Ptr/ref operand ({name} lhs={lhs_ct:?} rhs={rhs_ct:?})",
                function.name
            );
        }
        let has_hex_residual = rewritten.graph.blocks.iter().any(|block| {
            block.operations.iter().any(|op| {
                matches!(
                    &op.kind,
                    OpKind::CallResidual {
                        result_kind: 'r',
                        args_i,
                        args_r,
                        args_f,
                        ..
                    } if !args_i.is_empty() && args_r.is_empty() && args_f.is_empty()
                )
            })
        });
        assert!(
            has_hex_residual,
            "{}: '%x' % n must lower to a jit_ll_int2hex residual after ConstStr fold",
            function.name
        );
    }
}

/// Scalar `Vec::index` is intercepted in `lower_call`; a `Range*` index is
/// rewritten by `front::slice_index` (`rtype_getitem` / `rtype_getslice`).
/// After #2470 the residual spelling is the trait-impl identity path
/// (`trait_impl_identity_path`), and the recognizer must still intercept it.
fn check_oefmt_has_no_residual_vec_index(program: &SemanticProgram) {
    let function = program
        .functions
        .iter()
        .find(|f| f.name == "oefmt")
        .expect("oefmt graph");
    let leftover: Vec<&[String]> = residual_function_paths(function.graph())
        .into_iter()
        .filter(|segments| {
            matches!(
                segments.last().map(String::as_str),
                Some("index" | "index_mut")
            ) && segments.iter().any(|seg| seg == "Vec")
        })
        .collect();
    assert!(
        leftover.is_empty(),
        "Vec index must be intercepted, leftover {leftover:#?}"
    );

    // Bytes arm: `Wtf8::from_bytes(value)` of `FmtArg::Bytes` is a window
    // pair (`TupleRepr.getitem` of SomeTuple([SomePtr(CCHARP), SomeInteger])),
    // rewritten to `rutf8.check_utf8` (`rutf8.py check_utf8` /
    // `unicodehelper.py str_decode_utf8`).
    let graph = function.graph();
    let paths = residual_function_paths(graph);
    assert!(
        !paths
            .iter()
            .any(|segments| segments.ends_with(&["Wtf8".to_string(), "from_bytes".to_string()])),
        "checked Wtf8::from_bytes must not remain a residual: {paths:#?}"
    );
    let mut check_utf8_window = false;
    for block in &graph.blocks {
        for op in &block.operations {
            let OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                args,
                ..
            } = &op.kind
            else {
                continue;
            };
            if !segments.ends_with(&["rutf8".to_string(), "check_utf8".to_string()]) {
                continue;
            }
            if args.len() >= 3 {
                check_utf8_window = true;
                break;
            }
            for arg in args {
                let LinkArg::Value(var) = arg else {
                    continue;
                };
                for (kind, _) in root_producers(graph, var) {
                    if let OpKind::FieldRead { field, .. } = &kind
                        && matches!(
                            field.vec_part,
                            Some(VecFieldPart::FatData | VecFieldPart::FatLen)
                        )
                    {
                        check_utf8_window = true;
                    }
                }
            }
        }
    }
    assert!(
        check_utf8_window,
        "oefmt Bytes arm must call rutf8::check_utf8 with a window pair"
    );
}

/// `flowspace/model.py` `checkgraph`: a canraise block's exception link
/// (`c_last_exception` exits[1..]) must not carry the last, raising,
/// operation's result. That result is undefined on the exception edge;
/// the exception values travel in `last_exception` / `last_exc_value`
/// (`flowcontext.py` `guessexception`).
fn check_raising_op_result_does_not_flow_into_exception_link(program: &SemanticProgram) {
    let mut found = Vec::new();
    let mut violations = Vec::new();
    for function in &program.functions {
        if function.name != "write_unraisable_first_line" && function.name != "dict_merge" {
            continue;
        }
        found.push(format!(
            "{}::{}@{}",
            function.module_path,
            function.name,
            function.self_ty_root.as_deref().unwrap_or("-")
        ));
        let graph = function.graph();
        for (bi, block) in graph.blocks.iter().enumerate() {
            if !matches!(block.exitswitch, Some(ExitSwitch::LastException)) {
                continue;
            }
            let Some(last_op) = block.operations.last() else {
                continue;
            };
            let Some(last_res) = last_op.result.as_ref() else {
                continue;
            };
            for (ei, link) in block.exits.iter().enumerate().skip(1) {
                for (ai, arg) in link.args.iter().enumerate() {
                    if matches!(arg, LinkArg::Value(v) if v == last_res) {
                        violations.push(format!(
                            "{}::{} block {bi} last={:?} result={last_res:?} \
                             exc_exit[{ei}].args[{ai}]={arg:?}",
                            function.module_path, function.name, last_op.kind,
                        ));
                    }
                }
            }
        }
    }
    assert!(
        found
            .iter()
            .any(|s| s.contains("write_unraisable_first_line")),
        "write_unraisable_first_line was not lowered, got {found:?}"
    );
    assert!(
        found.iter().any(|s| s.contains("dict_merge")),
        "dict_merge was not lowered, got {found:?}"
    );
    assert!(
        violations.is_empty(),
        "raising operation result cannot flow into exception link: {violations:#?}"
    );
}

/// `oefmt` calls `expected_fmt_arg` with
/// `formats[i].chars().next().unwrap()`. A Rust `char` is `UniChar`
/// (`builtin_unichr` / `IntegerRepr.rtype_unichr`); an int code point from
/// `Utf8StringIterator.next` (`rutf8.py`) is not. Call-site arguments
/// must be the `as char` unichr op, a char constant, a `FieldRead` of
/// `__pos_0`, a regular call of the extracted Option unwrap body (the
/// helper's Int result is already a UniChar; the None arm is implicit
/// AssertionError pruned by `remove_assertion_errors`),
/// or mergeinputargs unions Integer with UnicodeCodePoint.
fn check_oefmt_expected_fmt_arg_args_come_from_unichr_or_char_const(program: &SemanticProgram) {
    let function = program
        .functions
        .iter()
        .find(|f| f.name == "oefmt")
        .expect("oefmt graph");
    let graph = function.graph();

    let mut calls = 0;
    let mut bad = Vec::new();
    for (bi, block) in graph.blocks.iter().enumerate() {
        for (oi, op) in block.operations.iter().enumerate() {
            let OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                args,
                ..
            } = &op.kind
            else {
                continue;
            };
            if segments.last().map(String::as_str) != Some("expected_fmt_arg") {
                continue;
            }
            calls += 1;
            let Some(arg) = args.first() else {
                bad.push(format!("block {bi} op {oi}: call has no argument"));
                continue;
            };
            let roots = root_producers(graph, arg);
            if roots.is_empty() {
                bad.push(format!(
                    "block {bi} op {oi}: arg {arg:?} has no producer; {op:?}"
                ));
                continue;
            }
            for (kind, var) in &roots {
                if !is_char_producing_op(kind) {
                    bad.push(format!(
                        "block {bi} op {oi}: arg {arg:?} root {var:?} is {kind:?}"
                    ));
                }
            }
        }
    }
    // The one site is the mismatch panic of the format walk.
    assert_eq!(calls, 1, "oefmt must call expected_fmt_arg once");
    assert!(
        bad.is_empty(),
        "expected_fmt_arg args must be unichr or a char constant: {bad:#?}"
    );
}

fn is_char_producing_op(kind: &OpKind) -> bool {
    match kind {
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            ..
        } if segments.len() == 1 && segments[0] == "__majit_unichr" => true,
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            result_ty,
            ..
        } if *result_ty == ValueType::Int
            && segments.iter().any(|s| s == "option")
            && segments
                .last()
                .is_some_and(|s| s == "unwrap" || s.starts_with("unwrap__spec_")) =>
        {
            true
        }
        OpKind::Call {
            target:
                CallTarget::Method {
                    name,
                    resolved_path,
                    ..
                },
            result_ty,
            ..
        } if *result_ty == ValueType::Int
            && (name == "unwrap" || name.starts_with("unwrap__spec_"))
            && resolved_path
                .as_ref()
                .is_none_or(|p| p.segments.iter().any(|s| s == "option")) =>
        {
            true
        }
        OpKind::ConstInt(_) => true,
        OpKind::FieldRead { field, .. } if field.name == "__pos_0" => true,
        _ => false,
    }
}

fn root_producers(
    graph: &FunctionGraph,
    start: &majit_translate::flowspace::model::Variable,
) -> Vec<(OpKind, majit_translate::flowspace::model::Variable)> {
    use majit_translate::flowspace::model::Variable;
    let mut seen: HashSet<Variable> = HashSet::new();
    let mut stack = vec![start.clone()];
    let mut roots = Vec::new();
    while let Some(var) = stack.pop() {
        if !seen.insert(var.clone()) {
            continue;
        }
        let mut found_op = false;
        for block in &graph.blocks {
            for op in &block.operations {
                if op.result.as_ref() == Some(&var) {
                    found_op = true;
                    roots.push((op.kind.clone(), var.clone()));
                }
            }
            for (slot, input) in block.inputargs.iter().enumerate() {
                if input != &var {
                    continue;
                }
                for pred in &graph.blocks {
                    for link in &pred.exits {
                        if link.target != block.id {
                            continue;
                        }
                        if let Some(LinkArg::Value(src)) = link.args.get(slot) {
                            stack.push(src.clone());
                        }
                    }
                }
            }
        }
        if !found_op && stack.is_empty() && roots.is_empty() {
            // Keep walking predecessor slots already queued.
        }
    }
    roots
}

/// `charpsize2str` residual-calls `rstr.py` `copy_raw_to_string`
/// (`rffi.py` `charpsize2str`). `str2charp` residual-calls
/// `rstr.py` `copy_string_to_raw`. `raw_malloc` is `libc::malloc`
/// (`rffi.py` `VOIDP`) then `p.cast()`; VOIDP → CCHARP is Ptr → Ptr
/// (`rbuiltin.py` `gen_cast`), emitted as `rffi.cast` (`ll2ctypes.py`
/// `ForceCastEntry`).
#[test]
fn charpsize2str_and_str2charp_copy_through_rstr_raw() {
    use majit_translate::translator::rtyper::lltypesystem::rffi::CCHARP;

    let llbc = load_llbc(RLIB_LLBC);
    let charpsize = lower_named(llbc, "charpsize2str").expect("lower charpsize2str");
    let str2charp = lower_named(llbc, "str2charp").expect("lower str2charp");
    let raw_malloc = lower_native_raw_malloc(llbc);

    assert!(
        call_leaves(&charpsize).contains(&"copy_raw_to_string"),
        "charpsize2str residual-calls copy_raw_to_string (`rffi.py` `charpsize2str`); leaves={:?}",
        call_leaves(&charpsize)
    );
    assert!(
        !call_leaves(&charpsize).contains(&"ll_vec_as_ptr"),
        "charpsize2str does not go through ll_vec_as_ptr"
    );
    assert!(
        call_leaves(&str2charp).contains(&"copy_string_to_raw"),
        "str2charp residual-calls copy_string_to_raw (`rffi.py` `str2charp`); leaves={:?}",
        call_leaves(&str2charp)
    );

    let ret = graph_return_value(&raw_malloc).expect("raw_malloc returns a value");
    let ret_roots = root_producers(&raw_malloc, &ret);
    let wrap = ret_roots.iter().find_map(|(kind, _)| match kind {
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } if segments.last().map(String::as_str) == Some("cast") && args.len() == 2 => {
            assert!(
                matches!(&args[0], LinkArg::Const(c)
                    if matches!(&c.value, majit_translate::flowspace::model::ConstValue::LowLevelType(ty)
                        if **ty == *CCHARP)),
                "rffi.str2charp allocation must be cast to CCHARP, got {:?}",
                args[0]
            );
            args.get(1).and_then(LinkArg::as_variable).cloned()
        }
        _ => None,
    });
    let wrap = wrap.expect(&format!(
        "raw_malloc return is 2-arg rffi.cast to CCHARP; ret_roots={ret_roots:?} leaves={:?}",
        call_leaves(&raw_malloc)
    ));
    let malloc_roots = root_producers(&raw_malloc, &wrap);
    assert!(
        malloc_roots
            .iter()
            .any(|(kind, _)| call_path_leaf(kind) == Some("malloc")),
        "CCHARP wrap addr roots at libc::malloc; malloc_roots={malloc_roots:?}"
    );

    for graph in [&charpsize, &str2charp, &raw_malloc] {
        for var in graph.iter_variables() {
            *var.annotation.borrow_mut() = None;
            *var.concretetype.borrow_mut() = None;
        }
        legacy_annotator::annotate(graph);
    }
}

fn call_path_leaf(kind: &OpKind) -> Option<&str> {
    match kind {
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            ..
        } => segments.last().map(String::as_str),
        _ => None,
    }
}

/// `dunder_import_inner` pins `w_name` then reloads it after a collecting
/// residual (`reload_import`). CapturePlusArg of that pin dest is Get of
/// the slot local (`shadowstack.py` `push_roots`); residual `get` of the
/// pin dest would read leftover ROOT_STACK slot 0.
fn count_gc_leaves(graph: &FunctionGraph) -> (usize, usize) {
    let mut pin_roots = 0usize;
    let mut get = 0usize;
    for op in graph.blocks.iter().flat_map(|b| &b.operations) {
        match call_path_leaf(&op.kind) {
            Some("pin_roots") => pin_roots += 1,
            Some("shadow_stack_get") => get += 1,
            _ => {}
        }
    }
    (pin_roots, get)
}

fn check_dunder_import_inner_erases_pin_roots(program: &SemanticProgram) {
    let function = program
        .functions
        .iter()
        .find(|f| f.name == "dunder_import_inner")
        .expect("dunder_import_inner graph");
    let (pin_roots, get) = count_gc_leaves(function.graph());
    assert_eq!(
        (pin_roots, get),
        (0, 0),
        "dunder_import_inner residual pin_roots={pin_roots} shadow_stack_get={get}"
    );
}

#[test]
fn dunder_import_inner_erases_pin_roots() {
    // Production prepass publishes object effects before interpreter
    // bodies (`lib.rs` `set_root_stack_effects`). That is the graph the
    // crashing bridge looks inside.
    let object = load_llbc(OBJECT_LLBC);
    let interpreter = load_llbc(INTERPRETER_LLBC);
    let graph = with_llbc_link_state(interpreter, || {
        let (sens, leaves, params, ret_idx, observes, neutrals) =
            majit_translate::front::mir::discover_stack_fn_effects(object);
        interpreter.register_stack_sensitive_fns(sens);
        interpreter.register_stack_leaves_above_fns(leaves);
        interpreter.register_stack_param_slots_fns(params);
        interpreter.register_stack_returns_index_fns(ret_idx);
        interpreter.register_stack_observes_fns(observes);
        interpreter.register_stack_depth_neutral_fns(neutrals);
        let touching = majit_translate::front::mir::harvest_root_stack_touching_paths(object);
        interpreter.set_root_stack_effects(vec![object.crate_name().to_string()], touching);
        majit_translate::front::mir::mark_foreign_scope_owners(
            interpreter,
            &majit_translate::front::mir::harvest_scope_owning_identities(object),
        );
        let erase_named = majit_translate::front::mir::shadow_stack_erase_named(
            interpreter,
            "::dunder_import_inner",
        );
        assert_eq!(
            erase_named, "erased",
            "dunder_import_inner CapturePlusArg of pin dest must erase"
        );
        lower_function(interpreter, "dunder_import_inner")
            .expect("lower dunder_import_inner with published effects")
    });
    let (pin_p, get_p) = count_gc_leaves(&graph);
    assert_eq!(
        (pin_p, get_p),
        (0, 0),
        "published-effects dunder_import_inner residual pin_roots={pin_p} shadow_stack_get={get_p}"
    );
}

fn call_leaves(graph: &FunctionGraph) -> Vec<&str> {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| call_path_leaf(&op.kind))
        .collect()
}

fn graph_return_value(
    graph: &FunctionGraph,
) -> Option<majit_translate::flowspace::model::Variable> {
    graph
        .blocks
        .iter()
        .find(|block| block.id == graph.returnblock)
        .and_then(|block| block.inputargs.first().cloned())
}

/// Host `raw_malloc`: `libc::malloc` then `p.cast()` (`#[cfg(not(target_arch
/// = "wasm32"))]`). The wasm body uses `std::alloc::alloc`.
fn lower_native_raw_malloc(llbc: &'static Llbc) -> FunctionGraph {
    let graph = lower_named(llbc, "raw_malloc").expect("lower raw_malloc");
    assert_eq!(
        graph.name.as_str(),
        "majit_rlib::rffi::buffer::raw_malloc",
        "raw_malloc graph is the rffi buffer helper"
    );
    assert!(
        call_leaves(&graph).contains(&"malloc"),
        "native raw_malloc calls libc::malloc; leaves={:?}",
        call_leaves(&graph)
    );
    graph
}

/// Production `getcalldescr` panics in `w_code_qualname_obj` calling
/// residual `w_code_get_ptr`: FUNC.RESULT Int, caller cell GCREF.
/// A flavor-raw `*const CodeObject` result is `rclass.py getgcflavor`
/// raw `Ptr`, `history.getkind` int. Publish that cell.
fn check_w_code_qualname_obj_get_ptr_call_result_is_raw_int(program: &SemanticProgram) {
    {
        let mut entries: Vec<_> = program.struct_field_attrs.iter().collect();
        entries.sort_by(|a, b| a.0.cmp(b.0));
        for (qualified, fields) in entries {
            let layout_pairs: Option<Vec<(String, String)>> =
                program.struct_fields.fields.get(qualified).map(|rows| {
                    rows.iter()
                        .map(|row| (row.name.clone(), row.ty.clone()))
                        .collect()
                });
            register_struct_fields_with_layout(qualified, fields, layout_pairs.as_deref());
        }
    }
    majit_ir::descr::register_struct_origins(program.struct_origins.clone());

    let mut callcontrol = CallControl::new();
    callcontrol.set_known_struct_names(program.known_struct_names.clone());
    callcontrol.set_struct_fields(program.struct_fields.clone());
    callcontrol.set_enum_variant_by_discriminant(program.enum_variant_by_discriminant.clone());
    callcontrol.raw_alloc_flavor_structs = program.raw_alloc_flavor_structs.clone();
    callcontrol.unsafe_fn_stubs = program.unsafe_fn_stubs.clone();
    callcontrol.foreign_opaque_method_externals = program.foreign_opaque_method_externals.clone();

    let crate_prefix = |module: &str| -> &'static str {
        match module {
            "gc_roots" | "unicodeobject" => "pyre_object",
            _ => "pyre_interpreter",
        }
    };
    let mut qualname_path = None;
    let mut get_ptr_path = None;
    let mut qualname_graph = None;
    let mut get_ptr_return_type = None;
    let mut get_ptr_hints = None;
    for func in &program.functions {
        let mut graph = func.graph().clone();
        if let Some(rt) = &func.return_type {
            graph = graph.with_return_type(rt.clone());
        }
        let mut paths = Vec::new();
        if func.module_path.is_empty() {
            paths.push(CallPath::from_segments([func.name.as_str()]));
        } else {
            paths.push(CallPath::from_segments([
                func.module_path.as_str(),
                func.name.as_str(),
            ]));
            paths.push(CallPath::from_segments([
                crate_prefix(&func.module_path),
                func.module_path.as_str(),
                func.name.as_str(),
            ]));
        }
        if let Some(owner) = func.self_ty_root.as_deref() {
            paths.push(CallPath::for_impl_method(owner, &func.name));
        }
        for path in paths {
            if func.name == "w_code_qualname_obj" && path.segments.len() == 3 {
                qualname_path = Some(path.clone());
                qualname_graph = Some(graph.clone());
            }
            if func.name == "w_code_get_ptr" && path.segments.len() == 3 {
                get_ptr_path = Some(path.clone());
                get_ptr_return_type = func.return_type.clone();
                get_ptr_hints = Some(func.hints.clone());
            }
            if func.hints.is_empty() {
                callcontrol.register_function_graph(path, graph.clone());
            } else {
                callcontrol.register_function_graph_with_hints(
                    path,
                    graph.clone(),
                    func.hints.clone(),
                );
            }
        }
    }
    let qualname_path = qualname_path.expect("pyre_interpreter::pycode::w_code_qualname_obj");
    let get_ptr_path = get_ptr_path.expect("pyre_interpreter::pycode::w_code_get_ptr");
    let qualname_graph = qualname_graph.expect("w_code_qualname_obj graph");
    callcontrol.add_candidate_graph(qualname_path.clone());

    let mut cw = CodeWriter::new();
    cw.run_two_phase_prepass(&callcontrol);
    let (published, _) =
        cw.dual_gate_publish_concretetypes(&qualname_graph, &mut callcontrol, &qualname_path);
    let is_match = published.is_some();

    let declared_kind = callcontrol.declared_return_kind(&get_ptr_path);
    let (result_ty, dest, dest_ll, dest_ann, dest_kind) = qualname_graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .find_map(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                result_ty,
                ..
            } if segments.last().map(String::as_str) == Some("w_code_get_ptr") => {
                let dest = op.result.as_ref().expect("get_ptr dest").clone();
                let dest_ll = dest.concretetype();
                let dest_kind = dest_ll.as_ref().map(getkind);
                let dest_ann = dest.annotation.borrow().as_ref().map(|s| format!("{s:?}"));
                Some((result_ty.clone(), dest, dest_ll, dest_ann, dest_kind))
            }
            _ => None,
        })
        .expect("w_code_qualname_obj calls w_code_get_ptr");
    let (twin_ll, twin_ann, twin_kind) = published
        .as_ref()
        .and_then(|(twins, ..)| twins.get(&dest))
        .map(|twin| {
            let twin_ll = twin.concretetype();
            let twin_kind = twin_ll.as_ref().map(getkind);
            let twin_ann = twin.annotation.borrow().as_ref().map(|s| format!("{s:?}"));
            (twin_ll, twin_ann, twin_kind)
        })
        .unwrap_or((None, Some("<dest not in twins>".into()), None));

    assert_eq!(
        dest_kind,
        Some(ConcreteType::Signed),
        "w_code_get_ptr dest must be getkind int (rclass.py getgcflavor raw). \
         match={is_match} declared_kind={declared_kind:?} \
         result_ty={result_ty:?} get_ptr_return_type={get_ptr_return_type:?} \
         get_ptr_hints={get_ptr_hints:?} harvest_codeobject={} \
         dest_ll={dest_ll:?} dest_ann={dest_ann:?} \
         twin_ll={twin_ll:?} twin_ann={twin_ann:?} twin_kind={twin_kind:?}",
        program
            .raw_alloc_flavor_structs
            .iter()
            .any(|k| k.contains("CodeObject")),
    );
}

/// Install `CallControl` layouts the same way `lib.rs` does after
/// `derive_program_metadata`: heuristic rows, then `apply_exact_layout`
/// from `program.exact_layouts`.
fn install_semantic_layouts(callcontrol: &mut CallControl, program: &SemanticProgram) {
    majit_ir::descr::register_struct_ids(program.struct_ids.clone());
    majit_ir::descr::register_struct_origins(program.struct_origins.clone());
    let pair_fields: std::collections::HashMap<String, Vec<(String, String)>> =
        program.struct_fields.fields.clone().into();
    let provider = HeuristicLayoutProvider::from_struct_fields(
        &pair_fields,
        &program.known_struct_names,
        &program.immutable_fields,
        &program.raw_alloc_flavor_structs,
    );
    let mut names: Vec<_> = pair_fields.keys().cloned().collect();
    names.sort();
    for struct_name in names {
        let Some(sid) = majit_ir::descr::struct_id_for_name(&struct_name) else {
            continue;
        };
        let exact = program.exact_layouts.get(&sid);
        let layout = match exact {
            Some(exact) => {
                provider.get_struct_layout_exact(&struct_name, &exact.field_offsets, exact.size)
            }
            None => provider.get_struct_layout(&struct_name),
        };
        if let Some(layout) = layout {
            callcontrol.set_struct_layout(sid, layout);
        }
    }
}

/// `code.names[idx].as_str()` is a borrow of a by-value String item
/// in the host `Box<[String]>` / `Vec<String>` FatData region. Place
/// Index is the raw item ADDRESS: `rptr.py` InteriorPtrRepr
/// `direct_ptradd` of the names items pointer by the unscaled index,
/// item size `sizeof` the three-word String header. A one-word
/// `ArrayRead` of a `Vec<String>` item would load only the UTF-8 data
/// pointer (`get_type_flag("String")` is FLAG_POINTER). `Repr.rtype_str`
/// then copies that header. jtransform `rewrite_op_direct_ptradd`
/// (`jtransform.py rewrite_op_getarraysubstruct` returns
/// `rewrite_op_direct_ptradd`) is `int_mul` by that size plus
/// `int_add`, kind `'i'`.
fn check_execute_store_name_names_index_is_raw_item_address(program: &SemanticProgram) {
    let function = program
        .functions
        .iter()
        .find(|f| f.name == "load_name_from_code")
        .expect("load_name_from_code graph");

    let ops: Vec<_> = function
        .graph()
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .collect();
    let dump: Vec<String> = ops
        .iter()
        .filter_map(|op| match &op.kind {
            OpKind::ArrayRead {
                item_ty,
                array_type_id,
                nolength,
                taken_by_address,
                ..
            } => Some(format!(
                "ArrayRead item_ty={item_ty:?} array_type_id={array_type_id:?} \
                 nolength={nolength} taken_by_address={taken_by_address}"
            )),
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                args,
                result_ty,
            } if segments.last().map(String::as_str) == Some("direct_ptradd") => Some(format!(
                "direct_ptradd args={args:?} result_ty={result_ty:?} dest_ct={:?}",
                op.result.as_ref().and_then(|v| v.concretetype())
            )),
            OpKind::FieldRead { field, ty, .. }
                if field.name == "names"
                    && matches!(
                        field.vec_part,
                        Some(majit_translate::model::VecFieldPart::FatData)
                            | Some(majit_translate::model::VecFieldPart::FatLen)
                    ) =>
            {
                Some(format!(
                    "FieldRead names vec_part={:?} ty={ty:?}",
                    field.vec_part
                ))
            }
            OpKind::UnaryOp {
                op: uop, result_ty, ..
            } if uop == "str" => Some(format!(
                "UnaryOp str result_ty={result_ty:?} dest_ct={:?}",
                op.result.as_ref().and_then(|v| v.concretetype())
            )),
            _ => None,
        })
        .collect();

    let vec_string_reads: Vec<_> = ops
        .iter()
        .filter(|op| match &op.kind {
            OpKind::ArrayRead { array_type_id, .. } => {
                array_type_id.as_deref() == Some("Vec<String>")
            }
            _ => false,
        })
        .collect();
    assert!(
        vec_string_reads.is_empty(),
        "names[idx] is not a one-word ArrayRead of a Vec<String> item. dump={dump:?}"
    );

    // `co_names` is a `Names<String>` newtype over the boxed slice: the
    // items pointer is the result of `Names::as_slice` on the `names` field.
    let names_fields: HashSet<_> = ops
        .iter()
        .filter_map(|op| match &op.kind {
            OpKind::FieldRead { field, .. } if field.name == "names" => op.result.clone(),
            _ => None,
        })
        .collect();
    fn item_ptr_aliases(
        graph: &FunctionGraph,
        root: &majit_translate::flowspace::model::Variable,
    ) -> HashSet<majit_translate::flowspace::model::Variable> {
        let mut set = HashSet::new();
        set.insert(root.clone());
        loop {
            let before = set.len();
            for block in &graph.blocks {
                for op in &block.operations {
                    let Some(dest) = op.result.as_ref() else {
                        continue;
                    };
                    if set.contains(dest) {
                        continue;
                    }
                    let follows = match &op.kind {
                        OpKind::UnaryOp {
                            op: uop, operand, ..
                        } if uop == "same_as" => set.contains(operand),
                        OpKind::Call {
                            target: CallTarget::FunctionPath { segments, .. },
                            args,
                            ..
                        } if matches!(
                            segments.last().map(String::as_str),
                            Some("cast_ptr_to_int" | "cast_int_to_ptr" | "cast")
                        ) =>
                        {
                            args.iter()
                                .any(|a| a.as_variable().is_some_and(|v| set.contains(v)))
                        }
                        _ => false,
                    };
                    if follows {
                        set.insert(dest.clone());
                    }
                }
                for link in &block.exits {
                    let Some(succ) = graph.blocks.iter().find(|b| b.id == link.target) else {
                        continue;
                    };
                    for (i, arg) in link.args.iter().enumerate() {
                        let Some(v) = arg.as_variable() else {
                            continue;
                        };
                        if !set.contains(v) {
                            continue;
                        }
                        if let Some(inp) = succ.inputargs.get(i) {
                            set.insert(inp.clone());
                        }
                    }
                }
            }
            if set.len() == before {
                break;
            }
        }
        set
    }
    let names_items = ops.iter().find_map(|op| match &op.kind {
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } if segments
            .last()
            .is_some_and(|leaf| leaf.starts_with("as_slice"))
            && args
                .iter()
                .any(|a| a.as_variable().is_some_and(|v| names_fields.contains(v))) =>
        {
            op.result.clone()
        }
        _ => None,
    });
    let names_items = names_items
        .unwrap_or_else(|| panic!("Names::as_slice result is the items pointer. dump={dump:?}"));

    let item_bytes = 3 * majit_translate::layout::target_word_size() as usize;
    fn is_string_header_items_ptr(ty: &LowLevelType, item_bytes: usize) -> bool {
        let LowLevelType::Ptr(ptr) = ty else {
            return false;
        };
        let PtrTarget::Array(arr) = &ptr.TO else {
            return false;
        };
        match &arr.OF {
            LowLevelType::FixedSizeArray(fsa) => {
                fsa.length == item_bytes && matches!(fsa.OF, LowLevelType::Char)
            }
            _ => false,
        }
    }

    let aliases = item_ptr_aliases(function.graph(), &names_items);
    let ptradds: Vec<_> = ops
        .iter()
        .filter(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                args,
                ..
            } if segments.last().map(String::as_str) == Some("direct_ptradd") => args
                .first()
                .and_then(|a| a.as_variable())
                .is_some_and(|base| aliases.contains(base)),
            _ => false,
        })
        .collect();
    assert_eq!(
        ptradds.len(),
        1,
        "names[idx] is direct_ptradd of the names items pointer. dump={dump:?}"
    );
    let ptradd = ptradds[0];
    match &ptradd.kind {
        OpKind::Call { args, .. } => {
            let index = args
                .get(1)
                .and_then(|a| a.as_variable())
                .expect("direct_ptradd count");
            assert_eq!(
                FunctionGraph::concretetype_of(index),
                ConcreteType::Signed,
                "direct_ptradd count is the unscaled index. dump={dump:?}"
            );
        }
        other => panic!("expected direct_ptradd, got {other:?}"),
    }
    let ptradd_ty = ptradd.result.as_ref().and_then(|v| v.concretetype());
    assert!(
        ptradd_ty
            .as_ref()
            .is_some_and(|ty| is_string_header_items_ptr(ty, item_bytes)),
        "direct_ptradd item is sizeof(String header)={item_bytes}. dest_ct={ptradd_ty:?} dump={dump:?}"
    );

    let ptradd_result = ptradd.result.as_ref().expect("direct_ptradd result");
    let header = ops.iter().find_map(|op| match &op.kind {
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } if segments.last().map(String::as_str) == Some("cast_int_to_ptr")
            && args.iter().any(|a| a.as_variable() == Some(ptradd_result)) =>
        {
            op.result.clone()
        }
        _ => None,
    });
    let header = header.unwrap_or_else(|| {
        panic!("interior pointer recasts into the String header. dump={dump:?}")
    });
    let conversions: Vec<_> = ops
        .iter()
        .filter(|op| {
            matches!(
                &op.kind,
                OpKind::UnaryOp { op: uop, result_ty, operand, .. }
                    if uop == "str" && *result_ty == ValueType::Str && operand == &header
            )
        })
        .collect();
    assert_eq!(
        conversions.len(),
        1,
        "as_str of the interior &String is UnaryOp str. dump={dump:?}"
    );
    let produced = conversions[0].result.as_ref().expect("str() result");
    assert_eq!(
        produced.concretetype().as_ref(),
        Some(&*STRPTR),
        "rtype_str of the header is Ptr(STR). dump={dump:?}"
    );

    let saw_names_len = ops.iter().any(|op| match &op.kind {
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } => {
            segments.last().is_some_and(|leaf| leaf.starts_with("len"))
                && args
                    .iter()
                    .any(|a| a.as_variable().is_some_and(|v| names_fields.contains(v)))
        }
        _ => false,
    });
    assert!(
        saw_names_len,
        "the index bounds-checks against `Names::len` of the names field. dump={dump:?}"
    );
    let saw_lt = ops.iter().any(|op| {
        matches!(
            &op.kind,
            OpKind::BinOp { op, .. } if op == "lt"
        )
    });
    // `as_slice()[idx]` indexes a slice returned by a call, not a fat-box
    // field, so no `guard_item_index` arm is emitted: the only bounds test
    // is the source's own `idx < code.names.len()`.
    assert!(saw_lt, "the source's `idx < names.len()` test is kept");

    let mut callcontrol = CallControl::new();
    callcontrol.set_known_struct_names(program.known_struct_names.clone());
    callcontrol.set_struct_fields(program.struct_fields.clone());
    callcontrol.raw_alloc_flavor_structs = program.raw_alloc_flavor_structs.clone();
    install_semantic_layouts(&mut callcontrol, &program);

    let config = GraphTransformConfig::default();
    let probe_graph = majit_translate::model::copygraph(function.graph());
    let rewritten = Transformer::new(&config)
        .with_callcontrol(&mut callcontrol)
        .transform(&probe_graph);

    let rewrite_dump: Vec<String> = rewritten
        .graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match &op.kind {
            OpKind::ArrayRead {
                array_type_id,
                nolength,
                taken_by_address,
                item_ty,
                ..
            } => Some(format!(
                "ArrayRead id={array_type_id:?} nolength={nolength} \
                 taken={taken_by_address} item={item_ty:?}"
            )),
            OpKind::BinOp {
                op: bin, result_ty, ..
            } => Some(format!(
                "BinOp {bin} result_ty={result_ty:?} dest={:?}",
                op.result.as_ref().map(FunctionGraph::concretetype_of)
            )),
            OpKind::ConstInt(n) => Some(format!("ConstInt {n}")),
            OpKind::FieldRead { field, ty, .. } => Some(format!(
                "getfield {}.{} ty={ty:?} dest={:?}",
                field.owner_root.as_deref().unwrap_or("?"),
                field.name,
                op.result.as_ref().map(FunctionGraph::concretetype_of)
            )),
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if segments.last().map(String::as_str) == Some("direct_ptradd") => {
                Some("leftover direct_ptradd".into())
            }
            _ => None,
        })
        .collect();

    let word = item_bytes as i64;
    let saw_mul_24 = rewritten.graph.blocks.iter().any(|block| {
        let ops = &block.operations;
        ops.windows(2).any(|pair| {
            matches!(&pair[0].kind, OpKind::ConstInt(n) if *n == word)
                && matches!(
                    &pair[1].kind,
                    OpKind::BinOp { op, result_ty, .. }
                        if op == "int_mul" && *result_ty == ValueType::Int
                )
        })
    });
    assert!(
        saw_mul_24,
        "rewrite_op_direct_ptradd is int_mul by sizeof(String header)={word}. dump={rewrite_dump:?}"
    );
    let saw_int_add = rewritten.graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| match &op.kind {
            OpKind::BinOp {
                op: bin, result_ty, ..
            } if bin == "int_add" && *result_ty == ValueType::Int => op
                .result
                .as_ref()
                .is_some_and(|v| FunctionGraph::concretetype_of(v) == ConcreteType::Signed),
            _ => false,
        })
    });
    assert!(
        saw_int_add,
        "rewrite_op_direct_ptradd is int_add kind 'i'. dump={rewrite_dump:?}"
    );
    let leftover_gc_item = rewritten.graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| match &op.kind {
            OpKind::ArrayRead { nolength, .. } => !nolength,
            _ => false,
        })
    });
    assert!(
        !leftover_gc_item,
        "no getarrayitem_gc after rewrite. dump={rewrite_dump:?}"
    );
    let leftover_vec_string = rewritten.graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| match &op.kind {
            OpKind::ArrayRead { array_type_id, .. } => {
                array_type_id.as_deref() == Some("Vec<String>")
            }
            _ => false,
        })
    });
    assert!(
        !leftover_vec_string,
        "no one-word ArrayRead of a Vec<String> item after rewrite. dump={rewrite_dump:?}"
    );
    let leftover_ptradd = rewritten.graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => segments.last().map(String::as_str) == Some("direct_ptradd"),
            _ => false,
        })
    });
    assert!(
        !leftover_ptradd,
        "direct_ptradd is rewritten, not residual. dump={rewrite_dump:?}"
    );
    let leftover_raw_r = rewritten.graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| match &op.kind {
            OpKind::FieldRead {
                field, ty, pure, ..
            } if field.owner_declared_gc == Some(false)
                && matches!(ty, ValueType::Ref(_))
                && !*pure
                && !field.taken_by_address =>
            {
                true
            }
            _ => false,
        })
    });
    assert!(
        !leftover_raw_r,
        "no getfield_raw_r leftover. dump={rewrite_dump:?}"
    );
}

/// `w_code_const` indexes `code_constants` (`from_raw_parts` of
/// `Constants` FatData / FatLen) as `&constants[idx]`. rustc does not
/// inline `code_constants`, so the Index is of that Call dest: the item
/// address is `direct_ptradd` of the slice's data word, recast to
/// `ConstantData`. `rewrite_op_direct_ptradd` scales the index
/// (`int_mul` sizeof(ConstantData) + `int_add`, kind `'i'`).
///
/// `co_consts_w` is a `FixedObjectArray`; `load_atomic` is
/// `ll_getitem_fast` (`rlist.py`) of that length-prefixed list and stays
/// `getarrayitem_gc` after rewrite.
fn check_w_code_const_constants_index_is_raw_item_address(program: &SemanticProgram) {
    let function = program
        .functions
        .iter()
        .find(|f| f.name == "w_code_const")
        .expect("w_code_const graph");

    let ops_dump: Vec<String> = function
        .graph()
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match &op.kind {
            OpKind::ArrayRead {
                item_ty,
                array_type_id,
                nolength,
                taken_by_address,
                ..
            } => Some(format!(
                "ArrayRead item_ty={item_ty:?} array_type_id={array_type_id:?} \
                 nolength={nolength} taken_by_address={taken_by_address}"
            )),
            OpKind::ArrayLen {
                array_type_id,
                nolength,
                ..
            } => Some(format!(
                "ArrayLen array_type_id={array_type_id:?} nolength={nolength}"
            )),
            OpKind::FieldRead { field, ty, .. } => Some(format!(
                "FieldRead {}.{} vec_part={:?} ty={ty:?} dest={:?}",
                field.owner_root.as_deref().unwrap_or("?"),
                field.name,
                field.vec_part,
                op.result.as_ref().map(FunctionGraph::concretetype_of)
            )),
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => Some(format!("Call {}", segments.join("::"))),
            _ => None,
        })
        .collect();
    let array_dump = ops_dump.clone();
    let code_constants_dump: Vec<String> = program
        .functions
        .iter()
        .find(|f| f.name == "code_constants")
        .map(|f| {
            f.graph()
                .blocks
                .iter()
                .flat_map(|block| &block.operations)
                .map(|op| match &op.kind {
                    OpKind::ArrayRead {
                        item_ty,
                        array_type_id,
                        nolength,
                        taken_by_address,
                        ..
                    } => format!(
                        "ArrayRead item_ty={item_ty:?} array_type_id={array_type_id:?} \
                         nolength={nolength} taken_by_address={taken_by_address}"
                    ),
                    OpKind::ArrayLen {
                        array_type_id,
                        nolength,
                        ..
                    } => format!("ArrayLen array_type_id={array_type_id:?} nolength={nolength}"),
                    OpKind::FieldRead { field, ty, .. } => format!(
                        "FieldRead {}.{} vec_part={:?} ty={ty:?}",
                        field.owner_root.as_deref().unwrap_or("?"),
                        field.name,
                        field.vec_part
                    ),
                    OpKind::Call {
                        target: CallTarget::FunctionPath { segments, .. },
                        ..
                    } => format!("Call {}", segments.join("::")),
                    other => format!("{other:?}"),
                })
                .collect()
        })
        .unwrap_or_else(|| vec!["<no code_constants graph>".to_string()]);
    let front_ops = || {
        function
            .graph()
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
    };
    let item_addresses = front_ops()
        .filter(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if segments.last().is_some_and(|leaf| leaf == "direct_ptradd")
            )
        })
        .count();
    assert_eq!(
        item_addresses, 1,
        "`&constants[idx]` is one `direct_ptradd`. \
         dump={array_dump:?} code_constants={code_constants_dump:?}"
    );
    assert!(
        !front_ops().any(|op| matches!(
            &op.kind,
            OpKind::ArrayRead { array_type_id: Some(id), .. } if id.contains("ConstantData")
        )),
        "the borrowed item is an address, not a load. dump={array_dump:?}"
    );
    assert!(
        front_ops().any(|op| {
            majit_translate::model::cast_instance_root(&op.kind) == Some("bytecode::ConstantData")
        }),
        "borrowed ConstantData item. dump={array_dump:?}"
    );

    let mut callcontrol = CallControl::new();
    callcontrol.set_known_struct_names(program.known_struct_names.clone());
    callcontrol.set_struct_fields(program.struct_fields.clone());
    callcontrol.raw_alloc_flavor_structs = program.raw_alloc_flavor_structs.clone();
    install_semantic_layouts(&mut callcontrol, &program);

    // The slice holds Rust values, so the stride is the host size. The
    // STRUCT size is that of the `{tag, payload}` GcStruct.
    let item_bytes = majit_ir::descr::struct_id_for_name("bytecode::ConstantData")
        .and_then(|sid| program.exact_layouts.get(&sid))
        .and_then(|exact| exact.host.as_ref())
        .map(|host| host.size as i64)
        .expect("ConstantData Charon layout after --include");

    let config = GraphTransformConfig::default();
    let probe_graph = majit_translate::model::copygraph(function.graph());
    let rewritten = Transformer::new(&config)
        .with_callcontrol(&mut callcontrol)
        .transform(&probe_graph);

    let rewrite_dump: Vec<String> = rewritten
        .graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match &op.kind {
            OpKind::ArrayRead {
                array_type_id,
                nolength,
                taken_by_address,
                item_ty,
                ..
            } => Some(format!(
                "ArrayRead id={array_type_id:?} nolength={nolength} \
                 taken={taken_by_address} item={item_ty:?}"
            )),
            OpKind::BinOp {
                op: bin, result_ty, ..
            } => Some(format!(
                "BinOp {bin} result_ty={result_ty:?} dest={:?}",
                op.result.as_ref().map(FunctionGraph::concretetype_of)
            )),
            OpKind::ConstInt(n) => Some(format!("ConstInt {n}")),
            OpKind::FieldRead { field, ty, .. } => Some(format!(
                "getfield {}.{} ty={ty:?} dest={:?}",
                field.owner_root.as_deref().unwrap_or("?"),
                field.name,
                op.result.as_ref().map(FunctionGraph::concretetype_of)
            )),
            _ => None,
        })
        .collect();

    let saw_mul = rewritten.graph.blocks.iter().any(|block| {
        let ops = &block.operations;
        ops.windows(2).any(|pair| {
            matches!(&pair[0].kind, OpKind::ConstInt(n) if *n == item_bytes)
                && matches!(
                    &pair[1].kind,
                    OpKind::BinOp { op, result_ty, .. }
                        if op == "int_mul" && *result_ty == ValueType::Int
                )
        })
    });
    assert!(
        saw_mul,
        "getarraysubstruct is int_mul by sizeof(ConstantData)={item_bytes}. \
         dump={rewrite_dump:?}"
    );
    let saw_int_add = rewritten.graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| match &op.kind {
            OpKind::BinOp {
                op: bin, result_ty, ..
            } if bin == "int_add" && *result_ty == ValueType::Int => op
                .result
                .as_ref()
                .is_some_and(|v| FunctionGraph::concretetype_of(v) == ConcreteType::Signed),
            _ => false,
        })
    });
    assert!(
        saw_int_add,
        "getarraysubstruct is int_add kind 'i'. dump={rewrite_dump:?}"
    );
    let leftover_constants_gc_item = rewritten.graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| match &op.kind {
            OpKind::ArrayRead {
                nolength,
                array_type_id,
                ..
            } => {
                !*nolength
                    && array_type_id.as_deref()
                        != Some(majit_translate::front::mir::OBJECT_REF_GCARRAY_TYPE_ID)
            }
            _ => false,
        })
    });
    assert!(
        !leftover_constants_gc_item,
        "constants index is not leftover getarrayitem_gc. dump={rewrite_dump:?}"
    );
    let saw_consts_w_getitem = rewritten.graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| match &op.kind {
            OpKind::ArrayRead {
                array_type_id,
                nolength,
                taken_by_address,
                ..
            } => {
                array_type_id.as_deref()
                    == Some(majit_translate::front::mir::OBJECT_REF_GCARRAY_TYPE_ID)
                    && !*nolength
                    && !*taken_by_address
            }
            _ => false,
        })
    });
    assert!(
        saw_consts_w_getitem,
        "co_consts_w load_atomic is ll_getitem_fast. dump={rewrite_dump:?}"
    );
    let leftover_raw_r = rewritten.graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| match &op.kind {
            OpKind::FieldRead {
                field, ty, pure, ..
            } if field.owner_declared_gc == Some(false)
                && matches!(ty, ValueType::Ref(_))
                && !*pure
                && !field.taken_by_address =>
            {
                true
            }
            _ => false,
        })
    });
    assert!(
        !leftover_raw_r,
        "no getfield_raw_r leftover. dump={rewrite_dump:?}"
    );
}

fn cc_nested_u8_array_id(id: &str) -> bool {
    let id = id.trim();
    id.starts_with("[[u8;1];") || id.starts_with("[[u8; 1];")
}

fn nccs_from_nested_u8_array_id(id: &str) -> Option<u64> {
    let id = id.trim();
    let rest = id
        .strip_prefix("[[u8;1];")
        .or_else(|| id.strip_prefix("[[u8; 1];"))?;
    rest.trim_end_matches(']').trim().parse().ok()
}

/// `interp_termios.tcgetattr` reads `t.cc[vmin][0] as i64`. `cc` is
/// `[[u8; 1]; NCCS]`: the outer item is ContainerType, so the Index is
/// `getarraysubstruct` (`int_mul` sizeof(`[u8;1]`) + `int_add`, kind `'i'`),
/// and the inner `[0]` is `getarrayitem_raw_i`.
// The termios module is built on unix only, so its LLBC has no such body elsewhere.
#[cfg(unix)]
#[test]
fn interp_termios_tcgetattr_cc_index_is_getarraysubstruct() {
    let llbc = load_llbc(MODULE_LLBC);
    let graph =
        lower_named(llbc, "interp_termios::tcgetattr").expect("lower interp_termios::tcgetattr");

    let array_dump: Vec<String> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match &op.kind {
            OpKind::ArrayRead {
                item_ty,
                array_type_id,
                nolength,
                taken_by_address,
                ..
            } => Some(format!(
                "ArrayRead item_ty={item_ty:?} array_type_id={array_type_id:?} \
                 nolength={nolength} taken_by_address={taken_by_address}"
            )),
            _ => None,
        })
        .collect();

    let mut saw_outer = false;
    let mut nccs: Option<u64> = None;
    for op in graph.blocks.iter().flat_map(|block| &block.operations) {
        let OpKind::ArrayRead {
            array_type_id,
            nolength,
            taken_by_address,
            ..
        } = &op.kind
        else {
            continue;
        };
        let Some(id) = array_type_id.as_deref() else {
            continue;
        };
        if !cc_nested_u8_array_id(id) {
            continue;
        }
        saw_outer = true;
        if nccs.is_none() {
            nccs = nccs_from_nested_u8_array_id(id);
        }
        assert!(
            *nolength,
            "cc items region is headerless. dump={array_dump:?}"
        );
        assert!(
            *taken_by_address,
            "`t.cc[vmin][0]` outer Index is the item address. dump={array_dump:?}"
        );
    }
    assert!(
        saw_outer,
        "tcgetattr must ArrayRead [[u8;1];NCCS]. dump={array_dump:?}"
    );
    let nccs = nccs.expect("[[u8;1];NCCS] ArrayRead id has NCCS");
    assert!(
        graph.blocks.iter().any(|block| {
            block
                .operations
                .iter()
                .any(|op| matches!(&op.kind, OpKind::ConstUInt(n) if *n == nccs))
        }),
        "Unsize of `&[[u8;1];NCCS]` length is NCCS={nccs}. dump={array_dump:?}"
    );
    let make_cc_args: Vec<usize> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                args,
                ..
            } if segments.last().map(String::as_str) == Some("make_cc_bytes") => Some(args.len()),
            _ => None,
        })
        .collect();
    assert_eq!(
        make_cc_args.as_slice(),
        &[2],
        "`make_cc_bytes(&[[u8;1]])` is {{ptr, len}}. dump={array_dump:?} args={make_cc_args:?}"
    );

    let config = GraphTransformConfig::default();
    let rewritten = Transformer::new(&config).transform(&graph);
    let rewrite_dump: Vec<String> = rewritten
        .graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match &op.kind {
            OpKind::ArrayRead {
                array_type_id,
                nolength,
                taken_by_address,
                item_ty,
                ..
            } => Some(format!(
                "ArrayRead id={array_type_id:?} nolength={nolength} \
                 taken={taken_by_address} item={item_ty:?}"
            )),
            OpKind::BinOp {
                op: bin, result_ty, ..
            } => Some(format!(
                "BinOp {bin} result_ty={result_ty:?} dest={:?}",
                op.result.as_ref().map(FunctionGraph::concretetype_of)
            )),
            OpKind::ConstInt(n) => Some(format!("ConstInt {n}")),
            _ => None,
        })
        .collect();

    let saw_mul = rewritten.graph.blocks.iter().any(|block| {
        let ops = &block.operations;
        ops.windows(2).any(|pair| {
            matches!(&pair[0].kind, OpKind::ConstInt(1))
                && matches!(
                    &pair[1].kind,
                    OpKind::BinOp { op, result_ty, .. }
                        if op == "int_mul" && *result_ty == ValueType::Int
                )
        })
    });
    assert!(
        saw_mul,
        "getarraysubstruct is int_mul by sizeof([u8;1])=1. dump={rewrite_dump:?}"
    );
    let saw_int_add = rewritten.graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| match &op.kind {
            OpKind::BinOp {
                op: bin, result_ty, ..
            } if bin == "int_add" && *result_ty == ValueType::Int => op
                .result
                .as_ref()
                .is_some_and(|v| FunctionGraph::concretetype_of(v) == ConcreteType::Signed),
            _ => false,
        })
    });
    assert!(
        saw_int_add,
        "getarraysubstruct is int_add kind 'i'. dump={rewrite_dump:?}"
    );
    let saw_inner = rewritten.graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| {
            matches!(
                &op.kind,
                OpKind::ArrayRead {
                    nolength: true,
                    taken_by_address: false,
                    item_ty: ValueType::Unsigned,
                    ..
                }
            )
        })
    });
    assert!(
        saw_inner,
        "inner [0] is getarrayitem_raw_i. dump={rewrite_dump:?}"
    );
    let leftover_raw_r = rewritten.graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| {
            matches!(
                &op.kind,
                OpKind::ArrayRead {
                    item_ty: ValueType::Ref(_),
                    taken_by_address: false,
                    ..
                }
            )
        })
    });
    assert!(
        !leftover_raw_r,
        "no getarrayitem_raw_r leftover. dump={rewrite_dump:?}"
    );
    let leftover_gc_item = rewritten.graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| match &op.kind {
            OpKind::ArrayRead { nolength, .. } => !nolength,
            _ => false,
        })
    });
    assert!(
        !leftover_gc_item,
        "no getarrayitem_gc after rewrite. dump={rewrite_dump:?}"
    );
}

#[test]
fn native_vec_header_and_by_value_vec_lower_distinctly() {
    let object_llbc = load_llbc(OBJECT_LLBC);
    let interpreter_llbc = load_llbc(INTERPRETER_LLBC);

    let ba_data = lower_named(object_llbc, "w_bytearray_data").expect("lower w_bytearray_data");
    let ba_data_leaves = call_leaves(&ba_data);
    assert!(
        ba_data_leaves.contains(&"ll_vec_as_ptr") && ba_data_leaves.contains(&"ll_vec_as_len"),
        "w_bytearray_data (*mut Vec<u8>) must use ll_vec_as_ptr/ll_vec_as_len; leaves={ba_data_leaves:?}"
    );
    assert!(
        !ba_data_leaves.contains(&"__majit_nonmoving_raw_ptr_for_resizable_list")
            && !ba_data_leaves.contains(&"__len"),
        "w_bytearray_data (*mut Vec<u8>) must not treat native header as ListRepr; leaves={ba_data_leaves:?}"
    );

    let ba_sync =
        lower_named(object_llbc, "w_bytearray_sync_alloc").expect("lower w_bytearray_sync_alloc");
    let ba_sync_leaves = call_leaves(&ba_sync);
    assert!(
        ba_sync_leaves.contains(&"ll_vec_as_len"),
        "w_bytearray_sync_alloc (*mut Vec<u8>) must read ll_vec_as_len; leaves={ba_sync_leaves:?}"
    );
    assert!(
        !ba_sync_leaves.contains(&"__len"),
        "w_bytearray_sync_alloc must not read GC ListRepr __len; leaves={ba_sync_leaves:?}"
    );

    let ba_find = lower_named(object_llbc, "w_bytearray_find").expect("lower w_bytearray_find");
    let ba_find_leaves = call_leaves(&ba_find);
    assert!(
        ba_find_leaves.contains(&"ll_vec_as_ptr") && ba_find_leaves.contains(&"ll_vec_as_len"),
        "w_bytearray_find (*mut Vec<u8>) must use ll_vec_as_ptr/ll_vec_as_len; leaves={ba_find_leaves:?}"
    );
    assert!(
        !ba_find_leaves.contains(&"__majit_nonmoving_raw_ptr_for_resizable_list")
            && !ba_find_leaves.contains(&"__len"),
        "w_bytearray_find must not use GC ListRepr ops; leaves={ba_find_leaves:?}"
    );

    let arr_bytes = lower_named(object_llbc, "w_array_bytes").expect("lower w_array_bytes");
    let arr_bytes_leaves = call_leaves(&arr_bytes);
    assert!(
        arr_bytes_leaves.contains(&"ll_vec_as_ptr") && arr_bytes_leaves.contains(&"ll_vec_as_len"),
        "w_array_bytes (*mut Vec<u8>) must use ll_vec_as_ptr/ll_vec_as_len; leaves={arr_bytes_leaves:?}"
    );
    assert!(
        !arr_bytes_leaves.contains(&"__len"),
        "w_array_bytes must not use GC ListRepr __len; leaves={arr_bytes_leaves:?}"
    );

    let concat =
        lower_named(interpreter_llbc, "bytes_concat_mixed").expect("lower bytes_concat_mixed");
    let concat_leaves = call_leaves(&concat);
    assert!(
        !concat_leaves.contains(&"ll_vec_as_ptr") && !concat_leaves.contains(&"ll_vec_as_len"),
        "bytes_concat_mixed owns by-value Vec<u8> (GC ListRepr); leaves={concat_leaves:?}"
    );

    let dict_prog = build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        &[object_llbc],
        HostStaticAddrs::default(),
        &["dictmultiobject"],
        &["nth_key"],
    )
    .expect("lower dictmultiobject::nth_key");
    let nth_key = dict_prog
        .functions
        .iter()
        .find(|f| f.name == "nth_key" && f.module_path.contains("DictStrategy"))
        .expect("DictStrategy::nth_key graph");
    let nth_key_leaves = call_leaves(nth_key.graph());
    assert!(
        !nth_key_leaves.contains(&"ll_vec_as_ptr") && !nth_key_leaves.contains(&"ll_vec_as_len"),
        "DictStrategy::nth_key owns by-value Vec (GC ListRepr), never ll_vec_as_len; leaves={nth_key_leaves:?}"
    );
}

/// builtin.py builtin_enumerate keeps the sequence for SomeIterator.next.
/// The buffer address alone has no item type or length.
#[test]
fn enumerate_module_parts_keeps_the_list_header() {
    let graph = lower_function(load_llbc(INTERPRETER_LLBC), "absolute_import").unwrap();
    let mut found = false;
    for op in graph.blocks.iter().flat_map(|block| &block.operations) {
        let OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } = &op.kind
        else {
            continue;
        };
        if segments.last().map(String::as_str) != Some("__majit_enumerate") {
            continue;
        }
        let LinkArg::Value(receiver) = &args[0] else {
            panic!("expected an iterable")
        };
        let roots = root_producers(&graph, receiver);
        assert!(!roots.is_empty());
        for (producer, _) in roots {
            assert!(
                matches!(&producer, OpKind::Call { target: CallTarget::FunctionPath { segments, .. }, .. } if segments.last().map(String::as_str) == Some("split_module_name")),
                "unexpected enumerate receiver: {producer:?}"
            );
        }
        found = true;
    }
    assert!(found, "absolute_import must enumerate the module parts");
}

/// The first join receives the full prefix Vec. The error paths pass
/// subslices and must not inherit the full prefix's length.
#[test]
fn join_module_name_receives_the_prefix_list() {
    let graph = lower_function(load_llbc(INTERPRETER_LLBC), "absolute_import").unwrap();
    let mut whole = 0;
    let mut sliced = 0;
    for op in graph.blocks.iter().flat_map(|block| &block.operations) {
        let OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } = &op.kind
        else {
            continue;
        };
        if segments.last().map(String::as_str) != Some("join_module_name") {
            continue;
        }
        let LinkArg::Value(receiver) = &args[0] else {
            panic!("expected list")
        };
        let roots = root_producers(&graph, receiver);
        assert!(!roots.is_empty());
        for (producer, _) in roots {
            let OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } = &producer
            else {
                panic!("unexpected prefix {producer:?}")
            };
            match segments.last().map(String::as_str) {
                Some("ll_vec_newemptylist_r") => whole += 1,
                Some("index" | "__getslice" | "__getslice_rangeto") => sliced += 1,
                _ => panic!("unexpected prefix producer: {segments:?}"),
            }
        }
    }
    assert_eq!(whole, 1);
    assert_eq!(sliced, 2);
}
