//! Byte layout of `rustpython_compiler_core::bytecode::UnverifiedCodeObject`
//! and of `bytecode::CodeObject`.
//!
//! `CodeObject` is `repr(transparent)` over `UnverifiedCodeObject`, so each
//! field has the same offset in both, and the wrapped value is at 0.
//! Charon's `field_offsets` for this struct stay unresolved (`chosen`
//! null), so `layout_for_target` records nothing and the heuristic sizes
//! every `Box<_>` as one word. The real layout is `repr(Rust)`.
//! `offset_of` measures it when this crate is compiled for the target
//! (`target_word_size` equals `size_of::<usize>()`). A wasm32 prepass
//! still runs on the host, where that equality fails; the table below is
//! a wasm32-wasip1 measurement of the same compiler-core revision and is
//! used only then.

use crate::front::semantic::{ExactFieldMap, ExactLayout};

pub fn exact_layout_for(canonical_name: &str) -> Option<ExactLayout> {
    // `descr.py get_field_descr` / `llmemory.offsetof` read the real
    // STRUCT. `CodeObject` is `repr(transparent)` over
    // `UnverifiedCodeObject`, so each field has the same offset in both,
    // and the wrapped value is at 0. A generic instantiation
    // (`UnverifiedCodeObject<ConstantData>` / `CodeObject<ConstantData>`)
    // is that same host layout; the bare leaf is not this type.
    let stripped = majit_ir::descr::strip_generic_args(canonical_name);
    let wrapper = match stripped.as_ref() {
        "bytecode::UnverifiedCodeObject" => false,
        "bytecode::CodeObject" => true,
        _ => return None,
    };
    let word = crate::layout::target_word_size();
    let host_word = std::mem::size_of::<usize>();
    let mut layout = if word == host_word {
        Some(host_layout())
    } else if word == 4 && host_word == 8 {
        wasm32_layout()
    } else {
        None
    }?;
    if wrapper {
        layout.field_offsets.insert("__pos_0".to_string(), 0);
    }
    Some(layout)
}

fn host_layout() -> ExactLayout {
    use rustpython_compiler_core::bytecode::UnverifiedCodeObject;
    use std::mem::{align_of, offset_of, size_of};
    layout_from(
        size_of::<UnverifiedCodeObject>() as u64,
        align_of::<UnverifiedCodeObject>() as u64,
        &[
            (
                "instructions",
                offset_of!(UnverifiedCodeObject, instructions) as u64,
            ),
            (
                "locations",
                offset_of!(UnverifiedCodeObject, locations) as u64,
            ),
            ("flags", offset_of!(UnverifiedCodeObject, flags) as u64),
            (
                "posonlyarg_count",
                offset_of!(UnverifiedCodeObject, posonlyarg_count) as u64,
            ),
            (
                "arg_count",
                offset_of!(UnverifiedCodeObject, arg_count) as u64,
            ),
            (
                "kwonlyarg_count",
                offset_of!(UnverifiedCodeObject, kwonlyarg_count) as u64,
            ),
            (
                "source_path",
                offset_of!(UnverifiedCodeObject, source_path) as u64,
            ),
            (
                "first_line_number",
                offset_of!(UnverifiedCodeObject, first_line_number) as u64,
            ),
            (
                "max_stackdepth",
                offset_of!(UnverifiedCodeObject, max_stackdepth) as u64,
            ),
            (
                "obj_name",
                offset_of!(UnverifiedCodeObject, obj_name) as u64,
            ),
            (
                "qualname",
                offset_of!(UnverifiedCodeObject, qualname) as u64,
            ),
            (
                "constants",
                offset_of!(UnverifiedCodeObject, constants) as u64,
            ),
            ("names", offset_of!(UnverifiedCodeObject, names) as u64),
            (
                "varnames",
                offset_of!(UnverifiedCodeObject, varnames) as u64,
            ),
            (
                "cellvars",
                offset_of!(UnverifiedCodeObject, cellvars) as u64,
            ),
            (
                "freevars",
                offset_of!(UnverifiedCodeObject, freevars) as u64,
            ),
            (
                "localspluskinds",
                offset_of!(UnverifiedCodeObject, localspluskinds) as u64,
            ),
            (
                "linetable",
                offset_of!(UnverifiedCodeObject, linetable) as u64,
            ),
            (
                "exceptiontable",
                offset_of!(UnverifiedCodeObject, exceptiontable) as u64,
            ),
        ],
    )
}

/// wasm32-wasip1 `offset_of` of `UnverifiedCodeObject` at compiler-core
/// `86c7fa20c4dd`. Used only when this process's pointer is wider than
/// the target. `first_line_number` follows the `u32` counts here and
/// precedes `flags` on a 64-bit host, so the table is not a scaled copy.
fn wasm32_layout() -> Option<ExactLayout> {
    const FIELDS: &[(&str, u64)] = &[
        ("instructions", 36),
        ("locations", 60),
        ("flags", 132),
        ("posonlyarg_count", 136),
        ("arg_count", 140),
        ("kwonlyarg_count", 144),
        ("source_path", 0),
        ("first_line_number", 148),
        ("max_stackdepth", 152),
        ("obj_name", 12),
        ("qualname", 24),
        ("constants", 68),
        ("names", 76),
        ("varnames", 84),
        ("cellvars", 92),
        ("freevars", 100),
        ("localspluskinds", 108),
        ("linetable", 116),
        ("exceptiontable", 124),
    ];
    const SIZE: u64 = 156;
    const ALIGN: u64 = 4;
    Some(layout_from(SIZE, ALIGN, FIELDS))
}

fn layout_from(size: u64, align: u64, fields: &[(&str, u64)]) -> ExactLayout {
    let mut field_offsets = ExactFieldMap::default();
    for (name, offset) in fields {
        field_offsets.insert((*name).to_string(), *offset);
    }
    ExactLayout {
        size: Some(size),
        align: Some(align),
        field_offsets,
        host: None,
    }
}

#[cfg(test)]
mod tests {
    use super::exact_layout_for;
    use rustpython_compiler_core::bytecode::UnverifiedCodeObject;
    use std::mem::{offset_of, size_of};

    #[test]
    fn host_codeobject_offsets_match_offset_of() {
        let Some(layout) = exact_layout_for("bytecode::UnverifiedCodeObject") else {
            panic!("native word must record UnverifiedCodeObject");
        };
        assert_eq!(layout.size, Some(size_of::<UnverifiedCodeObject>() as u64));
        let varnames = layout.field_offsets["varnames"];
        assert_eq!(varnames, offset_of!(UnverifiedCodeObject, varnames) as u64);
        assert_eq!(
            layout.field_offsets["localspluskinds"],
            offset_of!(UnverifiedCodeObject, localspluskinds) as u64
        );
        assert_eq!(
            layout.field_offsets["freevars"],
            offset_of!(UnverifiedCodeObject, freevars) as u64
        );
        let size = layout.size.unwrap();
        let mut seen = std::collections::HashSet::new();
        for (name, offset) in &layout.field_offsets {
            assert!(*offset < size, "{name} {offset} >= {size}");
            assert!(seen.insert(*offset), "duplicate offset {offset} ({name})");
        }
        // The one-word heuristic places `varnames` at 0x60, which is a
        // length word inside `CodeUnits` (instruction count), not this field.
        if size_of::<usize>() == 8 {
            assert_ne!(varnames, 0x60);
        }
    }

    #[test]
    fn wasm32_codeobject_table_is_the_measured_layout() {
        let layout = super::wasm32_layout().expect("wasm32 table");
        assert_eq!(layout.size, Some(156));
        assert_eq!(layout.align, Some(4));
        assert_eq!(layout.field_offsets.len(), 19);
        assert_eq!(layout.field_offsets["varnames"], 84);
        assert_eq!(layout.field_offsets["localspluskinds"], 108);
        assert_eq!(layout.field_offsets["freevars"], 100);
        assert_eq!(layout.field_offsets["source_path"], 0);
        assert_eq!(layout.field_offsets["first_line_number"], 148);
        assert_eq!(layout.field_offsets["flags"], 132);
        let mut seen = std::collections::HashSet::new();
        for (name, offset) in &layout.field_offsets {
            assert!(*offset < 156, "{name} {offset}");
            assert!(seen.insert(*offset), "duplicate offset {offset} ({name})");
        }
        if size_of::<usize>() == 8 {
            let host_line = offset_of!(UnverifiedCodeObject, first_line_number) as u64;
            assert_ne!(
                layout.field_offsets["first_line_number"],
                host_line / 2,
                "wasm field order is not the host order scaled by word size"
            );
        }
    }

    #[test]
    fn other_structs_are_not_this_probe() {
        assert!(exact_layout_for("CodeObject").is_none());
        assert!(exact_layout_for("bytecode::CodeFlags").is_none());
        let instantiated = exact_layout_for("bytecode::UnverifiedCodeObject<ConstantData>")
            .expect("instantiation is the probed STRUCT");
        let template = exact_layout_for("bytecode::UnverifiedCodeObject").expect("template");
        assert_eq!(instantiated.size, template.size);
        assert_eq!(
            instantiated.field_offsets["localspluskinds"],
            template.field_offsets["localspluskinds"]
        );
        assert!(exact_layout_for("CodeObject<ConstantData>").is_none());
    }

    #[test]
    fn codeobject_has_the_layout_of_the_value_it_wraps() {
        use rustpython_compiler_core::bytecode::CodeObject;
        let inner = exact_layout_for("bytecode::UnverifiedCodeObject")
            .expect("native word must record UnverifiedCodeObject");
        for name in ["bytecode::CodeObject", "bytecode::CodeObject<ConstantData>"] {
            let Some(layout) = exact_layout_for(name) else {
                panic!("native word must record CodeObject");
            };
            assert_eq!(layout.size, Some(size_of::<CodeObject>() as u64));
            assert_eq!(layout.field_offsets["__pos_0"], 0);
            for (field, offset) in &inner.field_offsets {
                assert_eq!(layout.field_offsets[field], *offset, "{name} {field}");
            }
        }
    }
}
