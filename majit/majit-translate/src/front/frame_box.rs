//! `FrameBox` is the `PyFrame` instance in a lowered graph.
//!
//! `baseobjspace.py createframe` returns the malloc'd `W_Root` (`PyFrame`).
//! `function.py Function.funccall` does `return new_frame.run`. There is no
//! wrapper object. pyre's `FrameBox` is a host RAII handle (`ptr` plus
//! `OwnerRootGuard`) so the native build can pin the frame until
//! `execute_frame` links it. The JIT already erases `OwnerRootGuard`; the
//! handle around it is the same `PyFrame` instance [`FrameAnchor`] paints
//! (`ValueType::Ref` of [`FRAME_CLASS_ROOT`]).
//!
//! Construction `FrameBox { ptr, owner_root, borrowed }` takes the operand
//! [`frame_ptr`](ErasedTyRef::IDENTITY_ACCESSORS) reads: `owner_root` when
//! that operand is syntactically `Option::Some(..)`, `ptr` when it is
//! syntactically `Option::None`. A field read of `ptr` or `owner_root` is
//! that instance. `deref` / `deref_mut` / `frame_ptr` are the word. Drop is
//! nothing: a GC frame is reclaimed by reachability (`pyframe.py class
//! PyFrame(W_Root)`; `executioncontext.py leave` frees nothing).
//!
//! A callee that still runs as Rust observes the real two-word layout. A
//! pointer to the handle passed to such a callee declines the graph the
//! same way a pointer to `OwnerRootGuard` does.

use majit_charon_reader::Llbc;
use majit_charon_reader::ullbc::{
    FunDecl, Operand, PlaceKind, Rvalue, TyRef, TypeDeclKind, Unstructured,
};

use super::frame_anchor::FRAME_CLASS_ROOT;
use super::{LowerError, defining_assign, type_decl_ref_adt_id};

/// Charon declaration leaf of the handle. Matched with the `pyframe`
/// parent so a user type of the same leaf stays a struct.
const LEAF: &str = "FrameBox";
const PARENT: &str = "pyframe";

pub(crate) fn is_frame_box_path(path: &str) -> bool {
    let Some((parent, leaf)) = path.rsplit_once("::") else {
        return false;
    };
    leaf == LEAF && parent.rsplit("::").next() == Some(PARENT)
}

pub(in crate::front::mir) fn owner_is_frame_box(owner: &str) -> bool {
    is_frame_box_path(owner)
}

fn type_id_is_frame_box(id: u64, llbc: &Llbc) -> bool {
    llbc.type_by_id(id)
        .is_some_and(|td| is_frame_box_path(&td.item_meta.name_path()))
}

pub(super) fn type_node_is_frame_box(node: &serde_json::Value, llbc: &Llbc) -> bool {
    let Some(node) = super::strip_ty_indirections(node, llbc) else {
        return false;
    };
    super::adt_node_def_id(node).is_some_and(|id| type_id_is_frame_box(id, llbc))
}

pub(super) fn tyref_is_frame_box(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(mut node) = super::tyref_node(ty, llbc) else {
        return false;
    };
    for _ in 0..8 {
        let Some(stripped) = super::strip_ty_indirections(node, llbc) else {
            return false;
        };
        if type_node_is_frame_box(stripped, llbc) {
            return true;
        }
        let Some(obj) = stripped.as_object() else {
            return false;
        };
        let inner = if let Some(arr) = obj.get("Ref").and_then(serde_json::Value::as_array) {
            arr.get(1)
        } else {
            obj.get("RawPtr")
                .and_then(serde_json::Value::as_array)
                .and_then(|arr| arr.first())
        };
        let Some(inner) = inner else {
            return false;
        };
        node = inner;
    }
    false
}

/// The erased lowering of a Rust TyRef.
///
/// FrameBox is the `PyFrame` instance (`createframe` / `SomeInstance(PyFrame)`).
/// Other types are unchanged (`None`). The lifted path (Aggregate Operand,
/// field identity, drop) and the residual stub (`dont_look_inside_return_token`
/// / `dont_look_inside_return_class_root`) both consult this before they
/// classify the type, so a future erased type cannot diverge between them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ErasedTyRef {
    /// The `PyFrame` instance. Class root is [`FRAME_CLASS_ROOT`].
    FrameInstance { class_root: &'static str },
}

impl ErasedTyRef {
    /// Accessors that ARE the erased word. Call lowering aliases dest to
    /// arg0 for these names once; there is no per-callee arm.
    pub(crate) const IDENTITY_ACCESSORS: &'static [&'static str] =
        &["deref", "deref_mut", "frame_ptr"];

    pub(crate) fn class_root(self) -> &'static str {
        match self {
            Self::FrameInstance { class_root } => class_root,
        }
    }

    pub(crate) fn identity_accessors(self) -> &'static [&'static str] {
        Self::IDENTITY_ACCESSORS
    }
}

/// True when a formal or the return is the handle, including
/// `Result<FrameBox, _>`, or the FunDecl is a `FrameBox` inherent item.
/// After lowering those words are the frame `Ref`; the host function still
/// takes or returns the two-word handle. Keep `fnaddr` symbolic so
/// `bhimpl_inline_call_*` interprets the jitcode (`blackhole.py` when
/// `fnaddr` is missing).
pub(crate) fn fun_decl_erased_frame_box_abi(fd: &FunDecl, llbc: &Llbc) -> bool {
    let path = fd.item_meta.name_path();
    if path
        .rsplit_once("::")
        .is_some_and(|(owner, _)| is_frame_box_path(owner))
    {
        return true;
    }
    tyref_carries_erased_frame_box(&fd.signature.output, llbc)
        || fd
            .signature
            .inputs
            .iter()
            .any(|ty| tyref_carries_erased_frame_box(ty, llbc))
}

fn tyref_carries_erased_frame_box(ty: &TyRef, llbc: &Llbc) -> bool {
    if tyref_is_frame_box(ty, llbc) {
        return true;
    }
    crate::front::result_exc::tyref_result_ok(ty, llbc)
        .is_some_and(|ok| tyref_is_frame_box(&ok, llbc))
}

pub(crate) fn erased_tyref_lowering(ty: &TyRef, llbc: &Llbc) -> Option<ErasedTyRef> {
    if tyref_is_frame_box(ty, llbc) {
        Some(ErasedTyRef::FrameInstance {
            class_root: FRAME_CLASS_ROOT,
        })
    } else {
        None
    }
}

/// `ptr` and `owner_root` both store the `PyFrame` instance after the
/// handle is erased. Either projection is that word.
pub(super) fn field_is_frame_gcref(name: &str) -> bool {
    name == "ptr" || name == "owner_root"
}

/// Operand of a `FrameBox { ptr, owner_root, borrowed }` Aggregate that
/// `frame_ptr()` reads.
///
/// [`ErasedTyRef::IDENTITY_ACCESSORS`] (`deref` / `deref_mut` / `frame_ptr`)
/// ARE the erased word. Construction yields that same word: `owner_root`
/// when the operand is syntactically `Option::Some(..)`, `ptr` when it is
/// syntactically `Option::None`. The erased word IS what `frame_ptr()`
/// returns (`g.get().0 as *mut PyFrame` vs `self.ptr`).
///
/// "Syntactically" means a constant `None`, or a local whose single
/// defining statement in this body is an `Aggregate` of `Option`'s `Some`
/// / `None` variant. A phi, a call result, a parameter, or multiple
/// assignments is [`LowerError::Unsupported`]. Never guess, and never
/// fall back to `ptr`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ConstructionOperand {
    /// `owner_root: Some(..)` — the erased `OwnerRootGuard` word.
    OwnerRoot { index: usize },
    /// `owner_root: None` — the `*mut PyFrame` operand.
    Ptr { index: usize },
}

impl ConstructionOperand {
    pub(crate) fn index(self) -> usize {
        match self {
            Self::OwnerRoot { index } | Self::Ptr { index } => index,
        }
    }
}

/// [`ConstructionOperand`] of a FrameBox Aggregate. See that type's doc
/// for the identity-accessor rule.
pub(crate) fn construction_operand(
    dest_ty: &TyRef,
    llbc: &Llbc,
    operands: &[Operand],
    body: &Unstructured,
) -> Result<ConstructionOperand, LowerError> {
    let owner_idx = struct_field_index(dest_ty, llbc, "owner_root").ok_or_else(|| {
        LowerError::Unsupported(
            "FrameBox owner_root operand is neither Some(..) nor None (no owner_root field)"
                .to_string(),
        )
    })?;
    let ptr_idx = struct_field_index(dest_ty, llbc, "ptr").ok_or_else(|| {
        LowerError::Unsupported(
            "FrameBox owner_root operand is neither Some(..) nor None (no ptr field)".to_string(),
        )
    })?;
    let owner_op = operands.get(owner_idx).ok_or_else(|| {
        LowerError::Unsupported(format!(
            "FrameBox owner_root operand is neither Some(..) nor None (missing operand {owner_idx})"
        ))
    })?;
    match owner_root_option_shape(llbc, body, owner_op)? {
        OwnerRootShape::Some => Ok(ConstructionOperand::OwnerRoot { index: owner_idx }),
        OwnerRootShape::None => Ok(ConstructionOperand::Ptr { index: ptr_idx }),
    }
}

fn struct_field_index(ty: &TyRef, llbc: &Llbc, name: &str) -> Option<usize> {
    let node = super::tyref_node(ty, llbc)?;
    let node = super::strip_ty_indirections(node, llbc)?;
    let id = super::adt_node_def_id(node)?;
    let td = llbc.type_by_id(id)?;
    let TypeDeclKind::Struct(fields) = &td.kind else {
        return None;
    };
    fields
        .iter()
        .position(|field| field.name.as_deref() == Some(name))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OwnerRootShape {
    Some,
    None,
}

fn owner_root_option_shape(
    llbc: &Llbc,
    body: &Unstructured,
    operand: &Operand,
) -> Result<OwnerRootShape, LowerError> {
    match operand {
        Operand::Const(value) => const_option_shape(llbc, value),
        Operand::Copy(place) | Operand::Move(place) => {
            let PlaceKind::Local(local) = place.kind else {
                return Err(unsupported_owner_root());
            };
            match defining_assign(llbc, body, local as usize) {
                Some(Rvalue::Aggregate(kind, _)) => match option_aggregate_variant(llbc, kind) {
                    Some("Some") => Ok(OwnerRootShape::Some),
                    Some("None") => Ok(OwnerRootShape::None),
                    _ => Err(unsupported_owner_root()),
                },
                _ => Err(unsupported_owner_root()),
            }
        }
    }
}

fn const_option_shape(
    llbc: &Llbc,
    value: &serde_json::Value,
) -> Result<OwnerRootShape, LowerError> {
    if let Some(kind) = llbc.const_expr_kind(value)
        && let Some(variant) = option_aggregate_variant(llbc, &kind)
    {
        return match variant {
            "Some" => Ok(OwnerRootShape::Some),
            "None" => Ok(OwnerRootShape::None),
            _ => Err(unsupported_owner_root()),
        };
    }
    Err(unsupported_owner_root())
}

fn option_aggregate_variant<'a>(llbc: &'a Llbc, kind: &serde_json::Value) -> Option<&'a str> {
    let adt = kind.get("Adt")?.as_array()?;
    let head = adt.first()?;
    let type_id = match head.as_u64() {
        Some(id) => id,
        None => type_decl_ref_adt_id(head.as_object()?)?,
    };
    let td = llbc.type_by_id(type_id)?;
    if td.item_meta.name_path_str() != "core::option::Option" {
        return None;
    }
    let TypeDeclKind::Enum(variants) = &td.kind else {
        return None;
    };
    let variant_idx = adt.get(1).and_then(serde_json::Value::as_u64)? as usize;
    Some(variants.get(variant_idx)?.name.as_str())
}

fn unsupported_owner_root() -> LowerError {
    LowerError::Unsupported(
        "FrameBox owner_root operand is neither Some(..) nor None ...".to_string(),
    )
}

#[cfg(test)]
pub(crate) fn frame_box_tyref_fixture() -> (Llbc, TyRef) {
    named_struct_ty(&["pyre_interpreter", "pyframe", "FrameBox"])
}

#[cfg(test)]
fn named_struct_ty(path: &[&str]) -> (Llbc, TyRef) {
    let llbc = super::tests::llbc_with_types(
        "fixture",
        vec![super::tests::type_decl_struct(0, path, Vec::new())],
        Vec::new(),
    );
    (llbc, super::tests::adt_ty(0))
}

#[cfg(test)]
mod tests {
    use crate::test_support::mir_json;
    use majit_charon_reader::ullbc::{Operand, TyRef, Unstructured};

    use super::{
        ConstructionOperand, ErasedTyRef, FRAME_CLASS_ROOT, LowerError, construction_operand,
        erased_tyref_lowering, field_is_frame_gcref, is_frame_box_path, named_struct_ty,
        owner_is_frame_box, tyref_carries_erased_frame_box,
    };

    #[test]
    fn frame_box_path_needs_the_pyframe_parent() {
        assert!(is_frame_box_path("pyre_interpreter::pyframe::FrameBox"));
        assert!(is_frame_box_path("pyframe::FrameBox"));
        assert!(owner_is_frame_box("pyframe::FrameBox"));
        assert!(!is_frame_box_path("other::FrameBox"));
        assert!(!is_frame_box_path("FrameBox"));
    }

    #[test]
    fn result_and_direct_frame_box_are_erased_host_abi() {
        let (llbc, ty) = named_struct_ty(&["pyre_interpreter", "pyframe", "FrameBox"]);
        assert!(tyref_carries_erased_frame_box(&ty, &llbc));
        let (llbc, ty) = named_struct_ty(&["pyframe", "FrameBox"]);
        assert!(tyref_carries_erased_frame_box(&ty, &llbc));
        let (llbc, ty) = named_struct_ty(&["other", "FrameBox"]);
        assert!(!tyref_carries_erased_frame_box(&ty, &llbc));
        let (llbc, ty) = named_struct_ty(&["pyre_interpreter", "pyframe", "PyFrame"]);
        assert!(!tyref_carries_erased_frame_box(&ty, &llbc));
    }

    #[test]
    fn both_handle_fields_are_the_gcref_word() {
        assert!(field_is_frame_gcref("ptr"));
        assert!(field_is_frame_gcref("owner_root"));
        assert!(!field_is_frame_gcref("pycode"));
    }

    #[test]
    fn erased_tyref_lowering_frame_box_is_pyframe_instance() {
        let want = Some(ErasedTyRef::FrameInstance {
            class_root: FRAME_CLASS_ROOT,
        });
        let (llbc, ty) = named_struct_ty(&["pyre_interpreter", "pyframe", "FrameBox"]);
        let erased = erased_tyref_lowering(&ty, &llbc);
        assert_eq!(erased, want);
        assert_eq!(
            erased.unwrap().identity_accessors(),
            ErasedTyRef::IDENTITY_ACCESSORS
        );
        let (llbc, ty) = named_struct_ty(&["pyframe", "FrameBox"]);
        assert_eq!(erased_tyref_lowering(&ty, &llbc), want);
        assert_eq!(
            super::super::lltype::tyref_to_field_layout_string(
                &ty,
                &llbc,
                &Default::default(),
                &Default::default(),
                None,
            ),
            super::super::frame_anchor::JIT_FRAME_PTR_FIELD,
            "a field that holds the handle is the frame pointer",
        );
        let (llbc, ty) = named_struct_ty(&["other", "FrameBox"]);
        assert_eq!(erased_tyref_lowering(&ty, &llbc), None);
        let (llbc, ty) = named_struct_ty(&["pyre_interpreter", "pyframe", "FrameLocalsRoot"]);
        assert_eq!(erased_tyref_lowering(&ty, &llbc), None);
        let (llbc, ty) = named_struct_ty(&["pyre_jit", "eval", "FrameRoot"]);
        assert_eq!(erased_tyref_lowering(&ty, &llbc), None);
    }

    fn span() -> serde_json::Value {
        serde_json::json!({"data": {
            "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
        }})
    }

    fn field(name: &str, ty: serde_json::Value) -> serde_json::Value {
        serde_json::json!({"name": name, "ty": ty, "attr_info": null})
    }

    fn construction_fixture() -> (majit_charon_reader::Llbc, TyRef, serde_json::Value) {
        let generics = mir_json::no_generics();
        let frame_adt = serde_json::json!({
            "Adt": {"id": 1, "generics": generics, "builtin": null}
        });
        let guard_adt = serde_json::json!({
            "Adt": {"id": 3, "generics": mir_json::no_generics(), "builtin": null},
        });
        let ptr_ty = serde_json::json!({"RawPtr": [frame_adt, "Mut"]});
        let option_ty = serde_json::json!({
            "Adt": {"id": 2, "generics": {
                "regions": [],
                "types": [guard_adt],
                "const_generics": [],
                "trait_refs": []
            }, "builtin": null}
        });
        let bool_ty = serde_json::json!({"Scalar": "Bool"});
        let frame_box = super::super::tests::type_decl_struct(
            0,
            &["pyre_interpreter", "pyframe", "FrameBox"],
            vec![
                field("ptr", ptr_ty),
                field("owner_root", option_ty.clone()),
                field("borrowed", bool_ty),
            ],
        );
        let pyframe = super::super::tests::type_decl_struct(
            1,
            &["pyre_interpreter", "pyframe", "PyFrame"],
            Vec::new(),
        );
        let option = super::super::tests::option_enum(2);
        let guard = super::super::tests::type_decl_struct(
            3,
            &["majit_gc", "shadow_stack", "OwnerRootGuard"],
            Vec::new(),
        );
        let llbc = super::super::tests::llbc_with_types(
            "fixture",
            vec![frame_box, pyframe, option, guard],
            Vec::new(),
        );
        let dest_ty = super::super::tests::adt_ty(0);
        (llbc, dest_ty, option_ty)
    }

    fn operand(v: serde_json::Value) -> Operand {
        serde_json::from_value(v).expect("operand JSON parses")
    }

    fn body_from_assign(
        local: u64,
        rvalue: serde_json::Value,
        ty: serde_json::Value,
    ) -> Unstructured {
        let span = span();
        serde_json::from_value(serde_json::json!({
            "span": span,
            "locals": {"arg_count": 0, "locals": [
                {"index": 0, "name": null, "span": span, "ty": ty},
                {"index": local, "name": "owner_root", "span": span, "ty": ty}
            ]},
            "body": [mir_json::block(
                &span,
                serde_json::json!([{
                    "span": span,
                    "kind": {"Assign": [
                        {"kind": {"Local": local}, "ty": ty},
                        rvalue
                    ]}
                }]),
                "Return",
            )],
        }))
        .expect("Unstructured parses")
    }

    fn dummy_operands(owner: Operand) -> Vec<Operand> {
        let ptr = operand(serde_json::json!({"Const": [
            {"Integer": {"Unsigned": ["Usize", "0"]}},
            {"RawPtr": [{"Adt": {"id": 1, "generics": {
                "regions": [], "types": [], "const_generics": [], "trait_refs": []
            }, "builtin": null}}, "Mut"]}
        ]}));
        let borrowed = operand(serde_json::json!({"Const": [
            {"Bool": false},
            {"Scalar": "Bool"}
        ]}));
        vec![ptr, owner, borrowed]
    }

    #[test]
    fn construction_operand_some_is_owner_root() {
        let (llbc, dest_ty, option_ty) = construction_fixture();
        let owner_local = 2u64;
        let body = body_from_assign(
            owner_local,
            serde_json::json!({"Aggregate": [
                {"Adt": [2, 1, null]},
                [{"Move": {"kind": {"Local": 4}, "ty": option_ty}}]
            ]}),
            option_ty.clone(),
        );
        let operands = dummy_operands(operand(serde_json::json!({
            "Move": {"kind": {"Local": owner_local}, "ty": option_ty}
        })));
        assert_eq!(
            construction_operand(&dest_ty, &llbc, &operands, &body).expect("Some"),
            ConstructionOperand::OwnerRoot { index: 1 }
        );
    }

    #[test]
    fn construction_operand_none_is_ptr() {
        let (llbc, dest_ty, option_ty) = construction_fixture();
        let owner_local = 2u64;
        let body = body_from_assign(
            owner_local,
            serde_json::json!({"Aggregate": [
                {"Adt": [2, 0, null]},
                []
            ]}),
            option_ty.clone(),
        );
        let operands = dummy_operands(operand(serde_json::json!({
            "Move": {"kind": {"Local": owner_local}, "ty": option_ty}
        })));
        assert_eq!(
            construction_operand(&dest_ty, &llbc, &operands, &body).expect("None"),
            ConstructionOperand::Ptr { index: 0 }
        );
    }

    #[test]
    fn construction_operand_parameter_is_unsupported() {
        let (llbc, dest_ty, option_ty) = construction_fixture();
        let span = span();
        let body: Unstructured = serde_json::from_value(serde_json::json!({
            "span": span,
            "locals": {"arg_count": 1, "locals": [
                {"index": 0, "name": null, "span": span, "ty": option_ty},
                {"index": 1, "name": "owner_root", "span": span, "ty": option_ty}
            ]},
            "body": [mir_json::block(&span, serde_json::json!([]), "Return")],
        }))
        .expect("Unstructured parses");
        let operands = dummy_operands(operand(serde_json::json!({
            "Move": {"kind": {"Local": 1}, "ty": option_ty}
        })));
        match construction_operand(&dest_ty, &llbc, &operands, &body) {
            Err(LowerError::Unsupported(msg)) => {
                assert!(
                    msg.contains("neither Some(..) nor None"),
                    "unexpected unsupported: {msg}"
                );
            }
            other => panic!("expected Unsupported, got {other:?}"),
        }
    }
}
