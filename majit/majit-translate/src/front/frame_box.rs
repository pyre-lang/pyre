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
//! Construction `FrameBox { ptr, owner_root, borrowed }` takes the `ptr`
//! operand (`*mut PyFrame` → `Instance(PyFrame)`). A field read of `ptr`
//! or `owner_root` is that instance. `deref` / `deref_mut` / `frame_ptr`
//! are the word. Drop is nothing: a GC frame is reclaimed by reachability
//! (`pyframe.py class PyFrame(W_Root)`; `executioncontext.py leave` frees
//! nothing).
//!
//! A callee that still runs as Rust observes the real two-word layout. A
//! pointer to the handle passed to such a callee declines the graph the
//! same way a pointer to `OwnerRootGuard` does.

use majit_charon_reader::Llbc;
use majit_charon_reader::ullbc::{TyRef, TypeDeclKind};

use super::frame_anchor::FRAME_CLASS_ROOT;

/// Charon declaration leaf of the handle. Matched with the `pyframe`
/// parent so a user type of the same leaf stays a struct.
const LEAF: &str = "FrameBox";
const PARENT: &str = "pyframe";

pub(super) fn is_frame_box_path(path: &str) -> bool {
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

fn tyref_is_frame_box(ty: &TyRef, llbc: &Llbc) -> bool {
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

/// Operand of the Aggregate that is already the `PyFrame` livevar.
///
/// `ptr` is declared `*mut PyFrame` and annotates `Instance(PyFrame)`.
/// `owner_root` is `Option<OwnerRootGuard>` (a GCREF word by declaration);
/// never take it — that union is `Instance(PyFrame) ∪ Ptr(GCREF)`.
pub(super) fn gcref_operand_index(ty: &TyRef, llbc: &Llbc) -> Option<usize> {
    let node = super::tyref_node(ty, llbc)?;
    let node = super::strip_ty_indirections(node, llbc)?;
    let id = super::adt_node_def_id(node)?;
    let td = llbc.type_by_id(id)?;
    let TypeDeclKind::Struct(fields) = &td.kind else {
        return None;
    };
    fields
        .iter()
        .position(|field| field.name.as_deref() == Some("ptr"))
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
    use super::{
        ErasedTyRef, FRAME_CLASS_ROOT, erased_tyref_lowering, field_is_frame_gcref,
        is_frame_box_path, named_struct_ty, owner_is_frame_box,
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
        let (llbc, ty) = named_struct_ty(&["other", "FrameBox"]);
        assert_eq!(erased_tyref_lowering(&ty, &llbc), None);
        let (llbc, ty) = named_struct_ty(&["pyre_interpreter", "pyframe", "FrameLocalsRoot"]);
        assert_eq!(erased_tyref_lowering(&ty, &llbc), None);
        let (llbc, ty) = named_struct_ty(&["pyre_jit", "eval", "FrameRoot"]);
        assert_eq!(erased_tyref_lowering(&ty, &llbc), None);
    }
}
