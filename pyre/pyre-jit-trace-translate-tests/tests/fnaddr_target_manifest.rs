#[path = "../../pyre-jit-trace/build/fnaddr_adapters.rs"]
mod fnaddr_adapters;

use majit_translate::pipeline::{GraphIdentity, SymbolicFnaddrTarget, SymbolicTargetDecl, TyShape};

fn write_summary(targets: &[SymbolicFnaddrTarget]) -> String {
    static SEQUENCE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let directory = std::env::temp_dir().join(format!(
        "fnaddr-manifest-{}-{}-{}",
        std::process::id(),
        SEQUENCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&directory).unwrap();
    fnaddr_adapters::write_generated_fnaddr_adapters(directory.to_str().unwrap(), targets, &[]);
    let summary =
        std::fs::read_to_string(directory.join("generated_fnaddr_adapters.summary.txt")).unwrap();
    std::fs::remove_dir_all(&directory).unwrap();
    summary
}

#[test]
fn target_decl_emits_adapter_and_absent_host_decl_is_skipped() {
    let portable = SymbolicFnaddrTarget {
        path: "portable".to_string(),
        abi: Some(">w".to_string()),
        exception_transformed: false,
        decl: Some(SymbolicTargetDecl {
            public: true,
            is_local: true,
            is_generic: false,
            is_method: false,
            is_unsafe: false,
            inputs: Vec::new(),
            inputs_copy: Vec::new(),
            output: TyShape::Bool,
            impl_self_ty: None,
            impl_trait: None,
            impl_type_argc: 0,
            owner_source_file: None,
            owner_module_path: None,
            registered_external: false,
            registered_external_owner: None,
            leaves_caller_roots: false,
        }),
        decl_path: Some("pyre_object::portable".to_string()),
        cell_args: Vec::new(),
        identity: GraphIdentity {
            owner_artifact: "pyre_object".to_string(),
            decl: Some(1),
            owner_source_file: Some("pyre/pyre-object/src/bytesobject.rs".to_string()),
            owner_module_path: Some(vec!["pyre_object".to_string(), "bytesobject".to_string()]),
            ..GraphIdentity::default()
        },
        ..Default::default()
    };
    let absent = SymbolicFnaddrTarget {
        path: "host_only".to_string(),
        abi: Some(">w".to_string()),
        exception_transformed: false,
        decl: None,
        decl_path: None,
        cell_args: Vec::new(),
        ..Default::default()
    };
    let summary = write_summary(&[portable, absent]);
    assert!(
        summary.contains("1 emitted, 1 skipped (no-decl=1)"),
        "{summary}"
    );
    assert!(summary.contains("host_only no-decl"), "{summary}");
    assert!(!summary.contains("cross-target"), "{summary}");
}

/// `PyError::pin` leaves its slot on the caller's bracket; an adapter bracket
/// under it would truncate that slot on return.
#[test]
fn pyerror_pin_adapter_opens_no_root_bracket() {
    let pyerror = TyShape::Adt {
        path: "pyre_interpreter::error::PyError".to_string(),
        args: Vec::new(),
        unsized_pointee_field: false,
    };
    let target = SymbolicFnaddrTarget {
        path: "error::PyError::pin".to_string(),
        abi: Some("ww>w".to_string()),
        exception_transformed: false,
        decl: Some(SymbolicTargetDecl {
            public: true,
            is_local: true,
            is_generic: false,
            is_method: true,
            is_unsafe: false,
            inputs: vec![
                TyShape::Ref {
                    mutable: true,
                    sized: true,
                    pointee: Box::new(pyerror),
                },
                TyShape::BorrowedScalarAdt {
                    mutable: false,
                    path: "pyre_object::gc_roots::RootScope".to_string(),
                },
            ],
            inputs_copy: Vec::new(),
            output: TyShape::Int {
                signed: false,
                bits: 64,
                pointer_sized: true,
            },
            impl_self_ty: None,
            impl_trait: None,
            impl_type_argc: 0,
            owner_source_file: Some("pyre/pyre-interpreter/src/error.rs".to_string()),
            owner_module_path: Some(vec!["pyre_interpreter".to_string(), "error".to_string()]),
            registered_external: false,
            registered_external_owner: None,
            leaves_caller_roots: false,
        }),
        decl_path: Some("pyre_interpreter::error::PyError::pin".to_string()),
        cell_args: Vec::new(),
        ..Default::default()
    };
    let generated = fnaddr_adapters::emit_adapter_source(
        &target,
        "super::PyError::pin",
        "pyre_interpreter",
        &[],
    );
    assert!(generated.contains("PyError::pin("), "{generated}");
    assert!(generated.contains("let mut __fnaddr_a0"), "{generated}");
    assert!(!generated.contains("push_roots()"), "{generated}");
}

fn word_ptr() -> TyShape {
    TyShape::RawPtr {
        mutable: true,
        sized: true,
        pointee: Box::new(TyShape::Other),
    }
}

fn shared_slice(item: TyShape) -> TyShape {
    TyShape::Ref {
        mutable: false,
        sized: false,
        pointee: Box::new(TyShape::Slice {
            elem: Box::new(item),
        }),
    }
}

fn public_target(
    path: &str,
    abi: &str,
    inputs: Vec<TyShape>,
    output: TyShape,
) -> SymbolicFnaddrTarget {
    SymbolicFnaddrTarget {
        path: path.to_string(),
        abi: Some(abi.to_string()),
        exception_transformed: false,
        decl: Some(SymbolicTargetDecl {
            public: true,
            is_local: true,
            is_generic: false,
            is_method: false,
            is_unsafe: false,
            inputs,
            inputs_copy: Vec::new(),
            output,
            impl_self_ty: None,
            impl_trait: None,
            impl_type_argc: 0,
            owner_source_file: None,
            owner_module_path: None,
            registered_external: false,
            registered_external_owner: None,
            leaves_caller_roots: false,
        }),
        decl_path: Some(path.to_string()),
        cell_args: Vec::new(),
        ..Default::default()
    }
}

#[test]
fn word_slice_param_emits_gcarray_copy_adapter() {
    let target = public_target(
        "pyre_interpreter::call::call_builtin_code_positional",
        "ww>w",
        vec![word_ptr(), shared_slice(word_ptr())],
        TyShape::Bool,
    );
    let summary = write_summary(&[target]);
    assert!(
        summary.contains("0 emitted, 1 skipped (path=1)"),
        "{summary}"
    );
    assert!(
        summary.contains("call_builtin_code_positional path"),
        "{summary}"
    );
}

#[test]
fn pyerror_refs_use_shared_handles_and_mutable_native_slots() {
    let error_ref = |mutable| TyShape::Ref {
        mutable,
        sized: true,
        pointee: Box::new(TyShape::Adt {
            path: "pyre_interpreter::error::PyError".to_string(),
            args: Vec::new(),
            unsized_pointee_field: false,
        }),
    };
    let target = public_target(
        "pyre_interpreter::takes_error_refs_and_items",
        "www>v",
        vec![error_ref(false), shared_slice(word_ptr()), error_ref(true)],
        TyShape::Unit,
    );
    let summary = write_summary(&[target]);
    assert!(
        summary.contains("0 emitted, 1 skipped (path=1)"),
        "{summary}"
    );
    assert!(
        summary.contains("takes_error_refs_and_items path"),
        "{summary}"
    );
}

#[test]
fn fat_layout_adt_arg_is_skipped() {
    let holder = TyShape::Ref {
        mutable: false,
        sized: true,
        pointee: Box::new(TyShape::adt_fat("fixture::HolderStr", Vec::new())),
    };
    let target = public_target(
        "pyre_interpreter::takes_fat_holder",
        "w>v",
        vec![holder],
        TyShape::Unit,
    );
    let summary = write_summary(&[target]);
    assert!(
        summary.contains("0 emitted, 1 skipped (arg-fat-layout=1)"),
        "{summary}"
    );
    assert!(
        summary.contains("takes_fat_holder arg-fat-layout"),
        "{summary}"
    );
}

#[test]
fn tagged_option_raw_ptr_emits_two_word_adapter() {
    let opt = TyShape::Adt {
        path: "core::option::Option".to_string(),
        args: vec![word_ptr()],
        unsized_pointee_field: false,
    };
    let target = public_target(
        "pyre_interpreter::takes_tagged_option",
        "ww>v",
        vec![opt],
        TyShape::Unit,
    );
    let summary = write_summary(&[target]);
    // Option<RawPtr> is one-word OptionNonNull; a two-word ABI is arity.
    assert!(
        summary.contains("0 emitted, 1 skipped (arity=1)"),
        "{summary}"
    );
    assert!(
        summary.contains("takes_tagged_option arity source-vs-abi"),
        "{summary}"
    );
}

#[test]
fn tagged_option_raw_ptr_one_word_abi_is_arity() {
    let opt = TyShape::Adt {
        path: "core::option::Option".to_string(),
        args: vec![word_ptr()],
        unsized_pointee_field: false,
    };
    let target = public_target(
        "pyre_interpreter::takes_tagged_option_one_word",
        "w>v",
        vec![opt],
        TyShape::Unit,
    );
    let summary = write_summary(&[target]);
    // Option<RawPtr> is not OptionNonNull; one word is arg-enum-by-value.
    assert!(
        summary.contains("0 emitted, 1 skipped (arg-shape=1 arg-enum-by-value=1)"),
        "{summary}"
    );
    assert!(
        summary.contains("takes_tagged_option_one_word arg-shape arg-enum-by-value"),
        "{summary}"
    );
}

#[test]
fn str_and_dyn_params_are_skipped() {
    let str_target = public_target(
        "pyre_object::takes_str",
        "w>w",
        vec![TyShape::Ref {
            mutable: false,
            sized: false,
            pointee: Box::new(TyShape::Str),
        }],
        TyShape::Bool,
    );
    let dyn_target = public_target(
        "pyre_object::takes_dyn",
        "w>w",
        vec![TyShape::Ref {
            mutable: false,
            sized: false,
            pointee: Box::new(TyShape::Dyn),
        }],
        TyShape::Bool,
    );
    let summary = write_summary(&[str_target, dyn_target]);
    // `&str` now plans (path skip without identity); `&dyn` is arg-unsized.
    assert!(
        summary.contains("0 emitted, 2 skipped (arg-shape=1 arg-unsized=1 path=1)"),
        "{summary}"
    );
    assert!(summary.contains("pyre_object::takes_str path"), "{summary}");
    assert!(
        summary.contains("pyre_object::takes_dyn arg-shape arg-unsized"),
        "{summary}"
    );
}

#[test]
fn byte_slice_param_is_skipped() {
    let target = public_target(
        "pyre_object::takes_bytes",
        "w>w",
        vec![shared_slice(TyShape::Int {
            signed: false,
            bits: 8,
            pointer_sized: false,
        })],
        TyShape::Bool,
    );
    let summary = write_summary(&[target]);
    // `&[u8]` now plans as GcArraySlice; missing identity is a path skip.
    assert!(
        summary.contains("0 emitted, 1 skipped (path=1)"),
        "{summary}"
    );
    assert!(
        summary.contains("pyre_object::takes_bytes path"),
        "{summary}"
    );
}

#[test]
fn borrowed_scalar_adt_reconstructs_from_the_payload_word() {
    let shared = public_target(
        "pyre_object::gc_roots::RootScope::base",
        "w>w",
        vec![TyShape::BorrowedScalarAdt {
            mutable: false,
            path: "pyre_object::gc_roots::RootScope".to_string(),
        }],
        TyShape::Int {
            signed: false,
            bits: 64,
            pointer_sized: true,
        },
    );
    let exclusive = public_target(
        "pyre_object::gc_roots::root_scope_close",
        "w>v",
        vec![TyShape::BorrowedScalarAdt {
            mutable: true,
            path: "pyre_object::gc_roots::RootScope".to_string(),
        }],
        TyShape::Unit,
    );
    let shared_src = fnaddr_adapters::emit_adapter_source(
        &shared,
        "::pyre_object::gc_roots::RootScope::base",
        "pyre_object",
        &[],
    );
    let exclusive_src = fnaddr_adapters::emit_adapter_source(
        &exclusive,
        "::pyre_object::gc_roots::root_scope_close",
        "pyre_object",
        &[],
    );
    assert!(
        shared_src.contains("::pyre_object::gc_roots::RootScope::base"),
        "{shared_src}"
    );
    assert!(
        exclusive_src.contains("::pyre_object::gc_roots::root_scope_close"),
        "{exclusive_src}"
    );
    assert!(
        shared_src.contains("transmute_copy::<usize, crate::gc_roots::RootScope>(&__w)"),
        "{shared_src}"
    );
    assert!(shared_src.contains("&__scalar_0"), "{shared_src}");
    assert!(
        !shared_src.contains("JitWordArg::from_reg(a0)"),
        "{shared_src}"
    );
    assert!(
        exclusive_src.contains("transmute_copy::<usize, crate::gc_roots::RootScope>(&__w)"),
        "{exclusive_src}"
    );
    assert!(exclusive_src.contains("&mut __scalar_0"), "{exclusive_src}");
    assert!(
        !exclusive_src.contains("JitWordArg::from_reg(a0)"),
        "{exclusive_src}"
    );
}

#[test]
fn owned_word_vec_result_emits_native_header_conversion() {
    let target = public_target(
        "pyre_interpreter::native_slice_copy",
        "w>w",
        vec![shared_slice(word_ptr())],
        TyShape::Adt {
            path: "alloc::vec::Vec".into(),
            args: vec![word_ptr()],
            unsized_pointee_field: false,
        },
    );
    let summary = write_summary(&[target]);
    assert!(
        summary.contains("0 emitted, 1 skipped (ret-shape=1)"),
        "{summary}"
    );
    assert!(
        summary.contains("native_slice_copy ret-shape vec-non-object"),
        "{summary}"
    );
}

fn registered_external_target(
    path: &str,
    inputs: Vec<TyShape>,
    output: TyShape,
    registered: bool,
) -> SymbolicFnaddrTarget {
    SymbolicFnaddrTarget {
        path: path.to_string(),
        abi: Some("w>w".to_string()),
        exception_transformed: false,
        decl: Some(SymbolicTargetDecl {
            public: true,
            is_local: false,
            is_generic: false,
            is_method: false,
            is_unsafe: false,
            inputs,
            inputs_copy: Vec::new(),
            output,
            impl_self_ty: None,
            impl_trait: None,
            impl_type_argc: 0,
            owner_source_file: None,
            owner_module_path: None,
            registered_external: registered,
            registered_external_owner: registered.then(|| "pyre_interpreter".to_string()),
            leaves_caller_roots: false,
        }),
        decl_path: Some(path.to_string()),
        cell_args: Vec::new(),
        ..Default::default()
    }
}

#[test]
fn registered_external_is_decimal_emits_absolute_call_in_interpreter() {
    let target = registered_external_target(
        "rustpython_unicode::classify::is_decimal",
        vec![TyShape::Char],
        TyShape::Bool,
        true,
    );
    let summary = write_summary(&[target.clone()]);
    assert!(summary.contains("1 emitted, 0 skipped"), "{summary}");
    let src = fnaddr_adapters::emit_adapter_source(
        &target,
        "::rustpython_unicode::classify::is_decimal",
        "pyre_interpreter",
        &[],
    );
    assert!(
        src.contains("::rustpython_unicode::classify::is_decimal("),
        "{src}"
    );
}

#[test]
fn unmarked_foreign_is_decimal_skips_not_local() {
    let target = registered_external_target(
        "rustpython_unicode::classify::is_decimal",
        vec![TyShape::Char],
        TyShape::Bool,
        false,
    );
    let summary = write_summary(&[target]);
    assert!(
        summary.contains("0 emitted, 1 skipped (not-local=1)"),
        "{summary}"
    );
    assert!(
        summary.contains("rustpython_unicode::classify::is_decimal not-local"),
        "{summary}"
    );
}

#[test]
fn registered_external_simple_lowercase_emits_absolute_call() {
    let target = registered_external_target(
        "rustpython_unicode::case::simple_lowercase",
        vec![TyShape::Char],
        TyShape::Char,
        true,
    );
    let summary = write_summary(&[target.clone()]);
    assert!(summary.contains("1 emitted, 0 skipped"), "{summary}");
    let src = fnaddr_adapters::emit_adapter_source(
        &target,
        "::rustpython_unicode::case::simple_lowercase",
        "pyre_interpreter",
        &[],
    );
    assert!(
        src.contains("::rustpython_unicode::case::simple_lowercase("),
        "{src}"
    );
}
