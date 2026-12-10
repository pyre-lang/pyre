#[path = "../../pyre-jit-trace/build/fnaddr_adapters.rs"]
mod fnaddr_adapters;

use majit_translate::pipeline::{SymbolicFnaddrTarget, SymbolicTargetDecl, TyShape};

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
