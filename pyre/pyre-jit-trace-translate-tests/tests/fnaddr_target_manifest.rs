#[path = "../../pyre-jit-trace/build/fnaddr_adapters.rs"]
mod fnaddr_adapters;

use majit_translate::pipeline::{
    SymbolicFnaddrTarget, SymbolicTargetDecl, TyShape, UnsizedPointee,
};

#[test]
fn target_decl_emits_adapter_and_absent_host_decl_is_skipped() {
    let directory = std::env::temp_dir().join(format!(
        "fnaddr-manifest-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&directory).unwrap();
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
            output: TyShape::Bool,
        }),
        decl_path: Some("pyre_object::portable".to_string()),
        cell_args: Vec::new(),
    };
    let absent = SymbolicFnaddrTarget {
        path: "host_only".to_string(),
        abi: Some(">w".to_string()),
        exception_transformed: false,
        decl: None,
        decl_path: None,
        cell_args: Vec::new(),
    };
    fnaddr_adapters::write_generated_fnaddr_adapters(
        directory.to_str().unwrap(),
        &[portable, absent],
    );
    let generated =
        std::fs::read_to_string(directory.join("generated_fnaddr_adapters.rs")).unwrap();
    let summary =
        std::fs::read_to_string(directory.join("generated_fnaddr_adapters.summary.txt")).unwrap();
    assert!(generated.contains("::pyre_object::portable"));
    assert!(!generated.contains("host_only"));
    assert!(summary.contains("1 emitted, 1 skipped (no-decl=1)"));
    assert!(summary.contains("host_only no-decl"));
    assert!(!summary.contains("cross-target"));
    std::fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn cell_adapter_publishes_every_root_before_unpacking_handles() {
    let directory = std::env::temp_dir().join(format!(
        "fnaddr-cell-roots-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&directory).unwrap();
    let pyerror = || TyShape::Adt {
        path: "pyre_interpreter::error::PyError".to_string(),
        args: Vec::new(),
    };
    let cell_ref = || TyShape::Ref {
        mutable: true,
        sized: true,
        pointee: Box::new(pyerror()),
    };
    let target = SymbolicFnaddrTarget {
        path: "pyre_interpreter::two_cell_args".to_string(),
        abi: Some("ww>v".to_string()),
        exception_transformed: false,
        decl: Some(SymbolicTargetDecl {
            public: true,
            is_local: true,
            is_generic: false,
            is_method: false,
            is_unsafe: false,
            inputs: vec![cell_ref(), cell_ref()],
            output: TyShape::Unit,
        }),
        decl_path: None,
        cell_args: vec![true, true],
    };
    fnaddr_adapters::write_generated_fnaddr_adapters(directory.to_str().unwrap(), &[target]);
    let generated =
        std::fs::read_to_string(directory.join("generated_fnaddr_adapters.rs")).unwrap();
    let publish = generated.find("adapter_roots.pin_roots(&[").unwrap();
    let second_root = generated
        .find("a1 as usize as ::pyre_object::PyObjectRef")
        .unwrap();
    let first_unpack = generated.find("let mut a0_h").unwrap();
    assert!(publish < second_root);
    assert!(second_root < first_unpack);
    assert!(generated.contains("adapter_root_base + 0"));
    assert!(generated.contains("adapter_root_base + 1"));
    std::fs::remove_dir_all(&directory).unwrap();
}

/// `PyError::pin` leaves its slot on the caller's bracket; an adapter bracket
/// under it would truncate that slot on return.
#[test]
fn pyerror_pin_adapter_opens_no_root_bracket() {
    let directory = std::env::temp_dir().join(format!(
        "fnaddr-pin-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&directory).unwrap();
    let pyerror = TyShape::Adt {
        path: "pyre_interpreter::error::PyError".to_string(),
        args: Vec::new(),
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
            output: TyShape::Int {
                signed: false,
                bits: 64,
            },
        }),
        decl_path: Some("pyre_interpreter::error::PyError::pin".to_string()),
        cell_args: Vec::new(),
    };
    fnaddr_adapters::write_generated_fnaddr_adapters(directory.to_str().unwrap(), &[target]);
    let generated =
        std::fs::read_to_string(directory.join("generated_fnaddr_adapters.rs")).unwrap();
    assert!(generated.contains("PyError::pin("), "{generated}");
    assert!(generated.contains("let mut a0_h"), "{generated}");
    assert!(!generated.contains("push_roots()"), "{generated}");
    std::fs::remove_dir_all(&directory).unwrap();
}

fn word_ptr() -> TyShape {
    TyShape::RawPtr {
        mutable: true,
        sized: true,
        pointee: UnsizedPointee::None,
    }
}

fn shared_slice(item: TyShape) -> TyShape {
    TyShape::Ref {
        mutable: false,
        sized: false,
        pointee: Box::new(TyShape::Slice {
            item: Box::new(item),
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
            output,
        }),
        decl_path: Some(path.to_string()),
        cell_args: Vec::new(),
    }
}

fn generate(targets: &[SymbolicFnaddrTarget]) -> (String, String) {
    static SEQUENCE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let directory = std::env::temp_dir().join(format!(
        "fnaddr-manifest-shapes-{}-{}-{}",
        std::process::id(),
        SEQUENCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&directory).unwrap();
    fnaddr_adapters::write_generated_fnaddr_adapters(directory.to_str().unwrap(), targets);
    let generated =
        std::fs::read_to_string(directory.join("generated_fnaddr_adapters.rs")).unwrap();
    let summary =
        std::fs::read_to_string(directory.join("generated_fnaddr_adapters.summary.txt")).unwrap();
    std::fs::remove_dir_all(&directory).unwrap();
    (generated, summary)
}

#[test]
fn word_slice_param_emits_gcarray_copy_adapter() {
    let target = public_target(
        "pyre_interpreter::call::call_builtin_code_positional",
        "ww>w",
        vec![word_ptr(), shared_slice(word_ptr())],
        TyShape::Bool,
    );
    let (generated, summary) = generate(&[target]);
    assert!(generated.contains("::pyre_interpreter::call::call_builtin_code_positional"));
    assert!(generated.contains(
        "let __gcarray_1 = ::pyre_interpreter::jit_word_adapter::gcarray_copy_items(a1);"
    ));
    assert!(generated.contains("&__gcarray_1[..]"));
    assert!(generated.contains("::pyre_interpreter::jit_word_adapter::JitWordArg::from_reg(a0)"));
    assert!(summary.contains("1 emitted, 0 skipped"));
}

#[test]
fn pyerror_refs_use_shared_handles_and_mutable_native_slots() {
    let error_ref = |mutable| TyShape::Ref {
        mutable,
        sized: true,
        pointee: Box::new(TyShape::Adt {
            path: "pyre_interpreter::error::PyError".to_string(),
            args: Vec::new(),
        }),
    };
    let target = public_target(
        "pyre_interpreter::takes_error_refs_and_items",
        "www>v",
        vec![error_ref(false), shared_slice(word_ptr()), error_ref(true)],
        TyShape::Unit,
    );
    let (generated, summary) = generate(&[target]);
    assert!(generated.contains("let a0_h = unsafe { <::pyre_interpreter::error::PyError as ::pyre_interpreter::jit_word_adapter::JitWordArg>::from_reg("));
    assert!(generated.contains("&a0_h,"));
    assert!(generated.contains("&__gcarray_1[..]"));
    assert!(generated.contains("let mut a2_h = unsafe { <::pyre_interpreter::error::PyError as ::pyre_interpreter::jit_word_adapter::JitWordArg>::from_reg("));
    assert!(generated.contains("&mut a2_h,"));
    assert!(summary.contains("1 emitted, 0 skipped"));
}

#[test]
fn tagged_option_raw_ptr_emits_two_word_adapter() {
    let opt = TyShape::Adt {
        path: "core::option::Option".to_string(),
        args: vec![word_ptr()],
    };
    let target = public_target(
        "pyre_interpreter::takes_tagged_option",
        "ww>v",
        vec![opt],
        TyShape::Unit,
    );
    let (generated, summary) = generate(&[target]);
    assert!(generated.contains("::pyre_interpreter::takes_tagged_option"));
    assert!(generated.contains("if a0 == 0 { None } else { Some(unsafe { ::pyre_interpreter::jit_word_adapter::JitWordArg::from_reg(a1) }) }"));
    assert!(summary.contains("1 emitted, 0 skipped"));
}

#[test]
fn tagged_option_raw_ptr_one_word_abi_is_arity() {
    let opt = TyShape::Adt {
        path: "core::option::Option".to_string(),
        args: vec![word_ptr()],
    };
    let target = public_target(
        "pyre_interpreter::takes_tagged_option_one_word",
        "w>v",
        vec![opt],
        TyShape::Unit,
    );
    let (generated, summary) = generate(&[target]);
    assert!(!generated.contains("takes_tagged_option_one_word"));
    assert!(summary.contains("0 emitted, 1 skipped (arity=1)"));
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
    let (generated, summary) = generate(&[str_target, dyn_target]);
    assert!(!generated.contains("takes_str"));
    assert!(!generated.contains("takes_dyn"));
    assert!(!generated.contains("gcarray_copy_items"));
    assert!(summary.contains("0 emitted, 2 skipped (arg-shape=2)"));
    assert!(summary.contains("pyre_object::takes_str arg-shape"));
    assert!(summary.contains("pyre_object::takes_dyn arg-shape"));
}

#[test]
fn byte_slice_param_is_skipped() {
    let target = public_target(
        "pyre_object::takes_bytes",
        "w>w",
        vec![shared_slice(TyShape::Int {
            signed: false,
            bits: 8,
        })],
        TyShape::Bool,
    );
    let (generated, summary) = generate(&[target]);
    assert!(!generated.contains("takes_bytes"));
    assert!(!generated.contains("gcarray_copy_items"));
    assert!(summary.contains("0 emitted, 1 skipped (arg-shape=1)"));
    assert!(summary.contains("pyre_object::takes_bytes arg-shape"));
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
    let (generated, summary) = generate(&[shared, exclusive]);
    assert!(generated.contains("unsafe fn __borrow_scalar_word<T>"));
    assert!(generated.contains("unsafe fn __borrow_scalar_word_mut<T>"));
    assert!(generated.contains("::pyre_object::gc_roots::RootScope::base"));
    assert!(generated.contains("let mut __word_0 = a0 as usize;"));
    assert!(
        generated.contains("__borrow_scalar_word::<::pyre_object::gc_roots::RootScope>(&__word_0)")
    );
    assert!(
        generated.contains(
            "__borrow_scalar_word_mut::<::pyre_object::gc_roots::RootScope>(&mut __word_0)"
        )
    );
    assert!(
        !generated.contains("JitWordArg::from_reg(a0)"),
        "payload-word &RootScope must not dereference the register as an address: {generated}"
    );
    assert!(summary.contains("2 emitted, 0 skipped"));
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
        },
    );
    let (generated, summary) = generate(&[target]);
    assert!(summary.contains("1 emitted, 0 skipped"), "{summary}");
    assert!(generated.contains("JitWordRet::into_reg"));
    assert!(generated.contains("gcarray_copy_items(a0)"));
    assert!(generated.contains("::pyre_interpreter::native_slice_copy"));
}
