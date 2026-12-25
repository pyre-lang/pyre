//! Transparent one-field std wrappers and scalar Copy combinators as
//! identity / zero, not residual calls.
//!
//! RPython has no `Cell` / `Ref` / `MutexGuard` / `Box` / `AtomicUsize`
//! types: the field *is* the value.  Charon still emits residual
//! `FunctionPath` / `Method` calls to those bodies (Opaque in the LLBC),
//! and every caller then dies at `translate_op` with an unregistered
//! `CallRegistry` miss.  A pointer cast or a transparent one-field
//! layout is `same_as`.  `Cell::set` is a field store of that word
//! (`setfield` on the owning struct).  `Cell::get` of a struct field
//! is that field's value read in `lower_call` (`is_cell_get` /
//! `address_field_read_of`).  A payload that sits beside other fields
//! is a field read.
//! An opaque layout stays a residual call.  `Default` on a machine-word
//! integer / bool is a typed zero.
//!
//! `core::mem::replace` / `swap` / `take` are not rewritten here.  The
//! front models `&mut T` as the referent value (`Rvalue::Ref` aliases
//! the place's Variable), so the call's first argument is the old `T`,
//! not the slot.  The write needs the borrowed place, recorded on
//! `Lowering::atomic_ref_place` and applied in `lower_call`
//! (`try_lower_mem_exchange`): a read of that place, then a store of
//! the new value.  That is `old = a[i]; a[i] = new`
//! (`getarrayitem_gc`/`setarrayitem_gc` or `getfield_gc`/`setfield_gc`).

use crate::flowspace::model::Variable;
use crate::front::semantic::{FieldRow, StructFieldRegistry};
use crate::model::{CallTarget, FieldDescriptor, OpKind, ValueType};

fn path_has(segments: &[String], needle: &str) -> bool {
    segments.iter().any(|s| s.as_str() == needle)
}

fn is_std_crate(name: &str) -> bool {
    // `sync::...` is the std lock path with the `std::` prefix already peeled.
    // `cell::...` is the same peel for `core::cell` (`FOREIGN_STDLIB_EXTERNALS`
    // keys `cell::Cell::get`).
    matches!(name, "core" | "std" | "alloc" | "sync" | "cell")
}

fn is_std_fn_path(segments: &[String]) -> bool {
    segments.first().is_some_and(|seg| is_std_crate(seg))
}

fn is_std_type_path(path: Option<&str>) -> bool {
    path.is_some_and(|p| p.split("::").next().is_some_and(is_std_crate))
}

/// `core::cell::...` or Charon dropping the `core::` crate prefix
/// (`cell::Cell::get`, the same spelling `FOREIGN_STDLIB_EXTERNALS` keys).
/// User and nestedscope `Cell` keep a crate prefix and stay residual.
pub(crate) fn is_std_cell_module_path(path: &str) -> bool {
    path.starts_with("core::cell::")
        || path.starts_with("std::cell::")
        || path.starts_with("cell::Cell::")
        || path.starts_with("cell::<Impl>::")
}

/// Type spelling of `core::cell::{Ref, RefMut, RefCell}` (and the
/// `std::cell` re-export), including the crate-stripped intern key
/// `cell::RefCell<T>`. Same identity `tyref_is_std_cell_wrapper`
/// reads off the TypeDecl path. A user type that shares a leaf name
/// does not match.
pub(crate) fn is_std_cell_wrapper_path(path: &str) -> bool {
    let template = majit_ir::descr::strip_generic_args(path.trim());
    let segs: Vec<&str> = template.split("::").collect();
    let Some((leaf, prefix)) = segs.split_last() else {
        return false;
    };
    if !matches!(*leaf, "Ref" | "RefMut" | "RefCell") {
        return false;
    }
    matches!(prefix, ["core", "cell"] | ["std", "cell"] | ["cell"])
}

/// Layout-present std cell: the harvested intern rows of this identity
/// hold T inline in `value`.
///
/// `bookkeeper.py` `Bookkeeper.getuniqueclassdef` keys one ClassDef on
/// the class. The cell-vs-payload verdict is that identity (crate-stripped
/// decl path plus instantiation) plus those rows, not the TypeDecl kind
/// of the artefact that happens to mention the type. A `RefCell` whose
/// `value` is `UnsafeCell<T>` / T intern's as the cell class. A `Ref` /
/// `RefMut` whose `value` is `NonNull<T>`, or a spelling no artefact
/// published rows for, occupies T's bank.
pub(crate) fn std_cell_layout_present(spelling: &str, reg: Option<&StructFieldRegistry>) -> bool {
    is_std_cell_wrapper_path(spelling)
        && intern_rows_hold_std_cell_payload_inline(reg.and_then(|r| r.intern_field_rows(spelling)))
}

/// `true` when intern rows include a `value` field that is T itself,
/// not a pointer to T.
pub(crate) fn intern_rows_hold_std_cell_payload_inline(rows: Option<&[FieldRow]>) -> bool {
    rows.is_some_and(|rows| {
        rows.iter().any(|row| {
            row.name == "value"
                && !row.is_rustc_pointer_niche
                && !crate::front::mir::is_rustc_pointer_niche_spelling(&row.ty)
                && !registry_ty_is_raw_ptr(&row.ty)
        })
    })
}

/// Field-registry encoding of a Charon `RawPtr` node. A marker ADT
/// wrapping a pointer is a different constructor. Harvest of a one-word
/// `Vec` paints `*mut Vec<item>` (`annotation_struct_field_type` /
/// `project_rust_vec`); that spelling is the list itself
/// (`rlist.py` `ListRepr`), not a Charon RawPtr to T.
pub(crate) fn registry_ty_is_raw_ptr(ty: &str) -> bool {
    let t = ty.trim();
    if !(t.starts_with("*mut ") || t.starts_with("*const ")) {
        return false;
    }
    !majit_ir::descr::is_list_container_spelling(t)
}

fn path_leaf(path: Option<&str>) -> Option<&str> {
    path.map(|p| p.rsplit("::").next().unwrap_or(p))
}

fn function_leaf(segments: &[String]) -> Option<&str> {
    segments.last().map(String::as_str)
}

pub(crate) fn is_identity_wrapper_target(
    target: &CallTarget,
    receiver_path: Option<&str>,
    dest_path: Option<&str>,
    receiver_is_thin_box: bool,
) -> bool {
    // TYPE-based: `core::cell::Ref` / `RefMut` `Deref` / `DerefMut`,
    // and `RefCell::borrow` / `borrow_mut`. `spec_segments` peels the
    // crate, so the FunctionPath is `cell::<Impl>::borrow` /
    // `cell::Ref::<impl Deref<Ref<v0>>>::deref` and `is_std_fn_path`
    // (first segment `core`/`std`/`alloc`/`sync`) misses it. The owner
    // TypeDecl is Opaque, so `impl_method_owner` also declines
    // `CallTarget::Method`.
    if is_std_cell_ref_deref_target(target, receiver_path)
        || is_std_cell_refcell_borrow_target(target, receiver_path)
        || is_std_os_path_deref_target(target)
    {
        return true;
    }
    match target {
        CallTarget::Method {
            name,
            receiver_root,
            ..
        } => {
            if !is_std_type_path(receiver_root.as_deref()) && !is_std_type_path(receiver_path) {
                return false;
            }
            matches!(
                (name.as_str(), path_leaf(receiver_root.as_deref())),
                (
                    "deref" | "deref_mut",
                    Some("Ref") | Some("RefMut") | Some("MutexGuard")
                ) | ("borrow" | "borrow_mut" | "get_mut", Some("RefCell"))
            )
        }
        CallTarget::FunctionPath { segments, .. } => {
            let leaf = function_leaf(segments);
            // `boxed::Box::as_mut` is the decl path after `alloc` is peeled.
            // It is not a std-crate prefix, so the Box-method check runs
            // before the std-path gate.
            if is_builtin_box_as_ref_or_mut_path(segments) {
                return receiver_is_thin_box;
            }
            // `cell::Ref::deref` / `cell::RefCell::borrow` after `core`
            // is peeled, same as `boxed::Box::as_mut` after `alloc`.
            if is_peeled_ref_or_guard_deref_path(segments)
                || is_peeled_refcell_borrow_path(segments)
            {
                return true;
            }
            // `mem::manually_drop::ManuallyDrop::new` after `std`/`core` is
            // peeled. `bookkeeper` already strips `ManuallyDrop<T>` to `T`,
            // so the constructor is identity on that value.
            if is_manually_drop_new_path(segments) {
                return true;
            }
            if !is_std_fn_path(segments) {
                return false;
            }
            let recv = path_leaf(receiver_path);
            let dest = path_leaf(dest_path);
            match leaf {
                Some("new")
                    if dest == Some("Cell")
                        || path_has(segments, "Cell") && !path_has(segments, "RefCell") =>
                {
                    true
                }
                Some("new") if dest == Some("Rc") || path_has(segments, "Rc") => false,
                Some("new") if path_has(segments, "atomic") => true,
                Some("deref" | "deref_mut")
                    if matches!(recv, Some("Ref") | Some("RefMut") | Some("MutexGuard"))
                        || path_has(segments, "MutexGuard")
                        || path_has(segments, "RefMut")
                        || (path_has(segments, "Ref") && !path_has(segments, "RefCell")) =>
                {
                    true
                }
                Some("borrow" | "borrow_mut" | "get_mut")
                    if recv == Some("RefCell") || path_has(segments, "RefCell") =>
                {
                    true
                }
                _ => false,
            }
        }
        _ => false,
    }
}

/// `core::cell::Ref` / `RefMut` (and the `std::cell` re-export).
/// `RefCell` is a different ADT.
fn is_std_cell_ref_adt(path: Option<&str>) -> bool {
    matches!(
        path,
        Some("core::cell::Ref")
            | Some("core::cell::RefMut")
            | Some("std::cell::Ref")
            | Some("std::cell::RefMut")
    )
}

/// Trait-impl identity of `Deref` / `DerefMut` for a std `Ref` / `RefMut`.
///
/// `render_trait_impl` spells
/// `core::ops::deref::Deref<core::cell::Ref<v0>>`. `RefCell` does not
/// match: `core::cell::Ref<` / `Ref>` is not a prefix of `RefCell`.
fn impl_identity_is_std_cell_ref_deref(segment: &str) -> bool {
    let Some(identity) = segment
        .strip_prefix("<impl ")
        .and_then(|s| s.strip_suffix('>'))
    else {
        return false;
    };
    if !(identity.starts_with("core::ops::deref::Deref")
        || identity.starts_with("std::ops::deref::Deref"))
    {
        return false;
    }
    const ADTS: &[&str] = &[
        "core::cell::Ref<",
        "core::cell::Ref>",
        "core::cell::RefMut<",
        "core::cell::RefMut>",
        "std::cell::Ref<",
        "std::cell::Ref>",
        "std::cell::RefMut<",
        "std::cell::RefMut>",
    ];
    ADTS.iter().any(|needle| identity.contains(needle))
}

/// Trait-impl identity of `Deref` / `DerefMut` for a std path/ffi string
/// (`PathBuf` / `Path` / `OsString` / `OsStr`). `PathBuf` is matched
/// before `Path` so the longer ADT wins.
fn impl_identity_is_std_os_path_deref(segment: &str) -> bool {
    let Some(identity) = segment
        .strip_prefix("<impl ")
        .and_then(|s| s.strip_suffix('>'))
    else {
        return false;
    };
    if !(identity.starts_with("core::ops::deref::Deref")
        || identity.starts_with("std::ops::deref::Deref"))
    {
        return false;
    }
    const ADTS: &[&str] = &[
        "std::path::PathBuf",
        "path::PathBuf",
        "std::ffi::os_str::OsString",
        "std::ffi::OsString",
        "os_str::OsString",
        "std::path::Path",
        "path::Path",
        "std::ffi::os_str::OsStr",
        "std::ffi::OsStr",
        "os_str::OsStr",
    ];
    ADTS.iter().any(|needle| identity.contains(needle))
}

/// `Deref::deref` on `std::path::PathBuf` / `Path` / `OsString` / `OsStr`.
///
/// Callee identity is the std `Deref` / `DerefMut` impl segment
/// (`FlowContext.call_function` calls the actual `w_function`). A
/// `deref` leaf on a path/str receiver is not enough.
fn is_std_os_path_deref_target(target: &CallTarget) -> bool {
    let deref_leaf = match target {
        CallTarget::FunctionPath { segments, .. } => {
            matches!(function_leaf(segments), Some("deref" | "deref_mut"))
        }
        CallTarget::Method { name, .. } => matches!(name.as_str(), "deref" | "deref_mut"),
        _ => false,
    };
    if !deref_leaf {
        return false;
    }
    match target {
        CallTarget::FunctionPath {
            segments,
            resolved_path,
            ..
        } => {
            let segs = resolved_path
                .as_ref()
                .map(|path| path.segments.as_slice())
                .unwrap_or(segments);
            segs.iter().any(|s| impl_identity_is_std_os_path_deref(s))
        }
        CallTarget::Method { resolved_path, .. } => resolved_path.as_ref().is_some_and(|path| {
            path.segments
                .iter()
                .any(|s| impl_identity_is_std_os_path_deref(s))
        }),
        _ => false,
    }
}

/// `Deref::deref` / `DerefMut::deref_mut` on `core::cell::Ref` / `RefMut`.
///
/// Keyed on the ADT path and on the trait-impl identity Charon records
/// for that `Self`, not on a peeled `cell` crate prefix.
fn is_std_cell_ref_deref_target(target: &CallTarget, receiver_path: Option<&str>) -> bool {
    let deref_leaf = match target {
        CallTarget::FunctionPath { segments, .. } => {
            matches!(function_leaf(segments), Some("deref" | "deref_mut"))
        }
        CallTarget::Method { name, .. } => matches!(name.as_str(), "deref" | "deref_mut"),
        _ => false,
    };
    if !deref_leaf {
        return false;
    }
    if is_std_cell_ref_adt(receiver_path) {
        return true;
    }
    match target {
        CallTarget::FunctionPath { segments, .. } => segments
            .iter()
            .any(|s| impl_identity_is_std_cell_ref_deref(s)),
        CallTarget::Method { receiver_root, .. } => is_std_cell_ref_adt(receiver_root.as_deref()),
        _ => false,
    }
}

/// `core::cell::RefCell` (and the `std::cell` re-export).
fn is_std_cell_refcell_adt(path: Option<&str>) -> bool {
    matches!(
        path,
        Some("core::cell::RefCell") | Some("std::cell::RefCell")
    )
}

/// Inherent-impl identity of `borrow` / `borrow_mut` for a std `RefCell`.
///
/// `core::cell::<Impl>::borrow` peels to `<Impl>`; the ADT is in the
/// rendered trait-impl form when Charon keeps it.
fn impl_identity_is_std_cell_refcell(segment: &str) -> bool {
    let Some(identity) = segment
        .strip_prefix("<impl ")
        .and_then(|s| s.strip_suffix('>'))
    else {
        return false;
    };
    const ADTS: &[&str] = &[
        "core::cell::RefCell<",
        "core::cell::RefCell>",
        "std::cell::RefCell<",
        "std::cell::RefCell>",
    ];
    ADTS.iter().any(|needle| identity.contains(needle))
}

/// Std `Cell::new`. The constructor's dest is the payload word
/// (`tyref_std_cell_payload_value_type`); `RefCell::new` is a different
/// ADT and stays a call when opaque.
fn is_std_cell_new_target(target: &CallTarget, dest_path: Option<&str>) -> bool {
    if !function_leaf_is(target, "new") {
        return false;
    }
    if path_leaf(dest_path) == Some("RefCell") {
        return false;
    }
    match target {
        CallTarget::FunctionPath { segments, .. } => {
            if !is_std_fn_path(segments) {
                return false;
            }
            path_leaf(dest_path) == Some("Cell")
                || (path_has(segments, "Cell") && !path_has(segments, "RefCell"))
        }
        _ => false,
    }
}

/// `RefCell::borrow` / `borrow_mut`. `try_borrow` / `try_borrow_mut`
/// return `Result` and stay residual calls.
///
/// Keyed on the ADT path and on the impl identity Charon records for
/// that `Self`, not on a peeled `cell` crate prefix.
fn is_std_cell_refcell_borrow_target(target: &CallTarget, receiver_path: Option<&str>) -> bool {
    let borrow_leaf = match target {
        CallTarget::FunctionPath { segments, .. } => {
            matches!(function_leaf(segments), Some("borrow" | "borrow_mut"))
        }
        CallTarget::Method { name, .. } => matches!(name.as_str(), "borrow" | "borrow_mut"),
        _ => false,
    };
    if !borrow_leaf {
        return false;
    }
    if is_std_cell_refcell_adt(receiver_path) {
        return true;
    }
    match target {
        CallTarget::FunctionPath { segments, .. } => {
            path_has(segments, "RefCell")
                || segments
                    .iter()
                    .any(|s| impl_identity_is_std_cell_refcell(s))
        }
        CallTarget::Method { receiver_root, .. } => {
            is_std_cell_refcell_adt(receiver_root.as_deref())
        }
        _ => false,
    }
}

/// The concrete `Copy` impls, spelled in full — the same items
/// [`crate::front::mir::is_core_clone_impls_clone_path`] /
/// [`crate::front::mir::is_core_default_path`] recognise on the
/// `RegularCall` route. Both routes call those predicates.
///
/// A leaf-name match would also take `core::clone::<Impl>::clone` and
/// `core::default::Default::default`, which are the blanket impl and the
/// trait item. Charon does not monomorphise them, so the destination
/// width these folds read describes the declaration and not the
/// instantiation, and folding either one answers for every `T` a caller
/// might have instantiated. A method spelling carries no module path at
/// all, so it can never be shown to be one of these items.
pub(crate) fn is_clone_target(target: &CallTarget) -> bool {
    match target {
        CallTarget::FunctionPath { segments, .. } => {
            crate::front::mir::is_core_clone_impls_clone_path(&segments.join("::"))
        }
        _ => false,
    }
}

pub(crate) fn is_default_target(target: &CallTarget) -> bool {
    match target {
        CallTarget::FunctionPath { segments, .. } => {
            crate::front::mir::is_core_default_path(&segments.join("::"))
        }
        _ => false,
    }
}

/// Machine-word integer / bool `Copy` — the only `Clone::clone` /
/// `Default::default` instantiations with one uniform answer.
pub(crate) fn is_scalar_copy_width(
    dest_int_atom: Option<&str>,
    dest_uint_atom: Option<&str>,
    dest_is_bool: bool,
) -> bool {
    dest_is_bool
        || dest_int_atom.is_some_and(crate::front::checked_arith::is_ovf_width_int_atom)
        || dest_uint_atom.is_some_and(crate::front::checked_arith_uint::is_word_sized_uint_atom)
}

/// Rewrite a residual std wrapper call when its low-level type says how.
///
/// `rewrite_op_cast_pointer` forwards to `rewrite_op_same_as`: a pointer
/// cast is identity. A one-field struct whose payload bank equals the
/// wrapper's is that same identity. Any other visible payload is a field
/// read (`getfield`) of `value` / `data`, or of the sole field when the
/// banks differ. An opaque layout declines — aliasing the wrapper register
/// would read the guard, not the payload (`InstanceRepr.getfield`) — except
/// when `banks_agree` and the wrapper *is* the payload: std `Ref`/`RefMut`
/// deref, `RefCell` borrow, std path/ffi-string `Deref`, or `Cell::new`.
/// Those ADTs type as T (`tyref_std_cell_payload_value_type` / `s_Str0`).
/// `MutexGuard` deref keeps the call.
///
/// `banks_agree` is the caller's verdict that the wrapper and the
/// destination occupy the same register bank (`flatten.py getkind`).
/// It gates the identity arm only.
pub(crate) fn lower_std_primitive_op(
    op_kind: OpKind,
    receiver_path: Option<&str>,
    dest_path: Option<&str>,
    dest_int_atom: Option<&str>,
    dest_uint_atom: Option<&str>,
    dest_is_bool: bool,
    banks_agree: bool,
    layout: Option<&[(String, ValueType)]>,
    receiver_is_thin_box: bool,
) -> OpKind {
    let OpKind::Call {
        target,
        args,
        result_ty,
    } = &op_kind
    else {
        return op_kind;
    };
    if args.len() == 2 && is_std_cell_method(target, receiver_path, "set") {
        let Some(base) = args[0].as_variable().cloned() else {
            return op_kind;
        };
        let (name, field_ty) = match layout.and_then(|fields| fields.first()) {
            Some((name, field_ty)) => (name.as_str(), field_ty.clone()),
            None => ("value", ValueType::Unknown),
        };
        return cell_word_write(
            base,
            name,
            cell_field_owner(receiver_path),
            args[1].clone(),
            field_ty,
        );
    }
    if args.len() == 1
        && is_identity_wrapper_target(target, receiver_path, dest_path, receiver_is_thin_box)
    {
        let Some(operand) = args[0].as_variable().cloned() else {
            return op_kind;
        };
        let owner = if function_leaf_is(target, "new") {
            dest_path
        } else {
            receiver_path
        };
        // `Box::as_ref` / `Box::as_mut` are a pointer cast whatever the
        // layout is.
        if banks_agree && is_box_as_ref_or_mut(target, receiver_is_thin_box) {
            return same_as(operand, result_ty.clone());
        }
        // `ManuallyDrop<T>` is `repr(transparent)` over `T`. The dest
        // layout after peeling is `T`'s fields, not a one-field wrapper.
        if banks_agree && is_manually_drop_new(target) {
            return same_as(operand, result_ty.clone());
        }
        if let Some(fields) = layout {
            if fields.len() == 1 {
                let (name, field_ty) = &fields[0];
                if banks_agree && same_value_bank(field_ty, result_ty) {
                    return same_as(operand, result_ty.clone());
                }
                if !function_leaf_is(target, "new") {
                    return payload_field_read(operand, name, owner, result_ty.clone());
                }
                // `Cell<T>` is `repr(transparent)` over `UnsafeCell<T>`, itself
                // `repr(transparent)` over `T`: the cell word is the payload
                // whatever bank the `UnsafeCell` field reads as, the Opaque
                // arm's verdict below.
                if banks_agree && is_std_cell_new_target(target, dest_path) {
                    return same_as(operand, result_ty.clone());
                }
                return op_kind;
            }
            if !function_leaf_is(target, "new")
                && let Some((name, _)) = fields
                    .iter()
                    .find(|(name, _)| name == "value" || name == "data")
            {
                // Layout-present `Ref` / `RefMut`: `value` is `NonNull<T>`,
                // so the wrapper occupies T's bank
                // (`tyref_std_cell_payload_value_type`). Deref is identity
                // when the banks agree, same as the Opaque arm.
                if is_std_cell_ref_deref_target(target, receiver_path) {
                    if banks_agree {
                        return same_as(operand, result_ty.clone());
                    }
                    return op_kind;
                }
                return payload_field_read(operand, name, owner, result_ty.clone());
            }
            return op_kind;
        }
        // Opaque wrappers have no field list (`TypeDeclKind::Opaque`).
        // Identity only when the wrapper word *is* the payload: `Ref` /
        // `RefMut` deref, `RefCell` borrow (`tyref_std_cell_payload_value_type`),
        // std path/ffi-string Deref (`rpath.py` `_posix_rnormpath` `s_Str0`),
        // `Cell::new`, or the opaque foreign `lock_api::mutex::MutexGuard`
        // (`parking_lot`; RPython has no lock cell, `jtransform.py`
        // `rewrite_op_same_as`). Std `MutexGuard` deref is a field access
        // (`InstanceRepr.getfield`).
        let payload_is_wrapper = is_std_cell_ref_deref_target(target, receiver_path)
            || is_std_cell_refcell_borrow_target(target, receiver_path)
            || is_std_os_path_deref_target(target)
            || is_std_cell_new_target(target, dest_path)
            || is_mutex_guard_deref_target(target, receiver_path);
        if banks_agree && payload_is_wrapper {
            return same_as(operand, result_ty.clone());
        }
        return op_kind;
    }
    if args.len() == 1
        && is_clone_target(target)
        && is_scalar_copy_width(dest_int_atom, dest_uint_atom, dest_is_bool)
    {
        let Some(operand) = args[0].as_variable().cloned() else {
            return op_kind;
        };
        return OpKind::UnaryOp {
            op: "same_as".to_string(),
            operand,
            result_ty: result_ty.clone(),
        };
    }
    if args.is_empty() && is_default_target(target) {
        if dest_int_atom.is_some_and(crate::front::checked_arith::is_ovf_width_int_atom) {
            return OpKind::ConstInt(0);
        }
        if dest_uint_atom.is_some_and(crate::front::checked_arith_uint::is_word_sized_uint_atom) {
            return OpKind::ConstUInt(0);
        }
        if dest_is_bool {
            return OpKind::ConstBool(false);
        }
    }
    op_kind
}

fn is_core_cell_impl_leaf(segments: &[String], leaf: &str) -> bool {
    let parts: Vec<&str> = segments.iter().map(String::as_str).collect();
    matches!(
        parts.as_slice(),
        ["core", "cell", "<Impl>", l] | ["std", "cell", "<Impl>", l] if *l == leaf
    )
}

fn is_std_cell_method(target: &CallTarget, receiver_path: Option<&str>, leaf: &str) -> bool {
    match target {
        CallTarget::Method {
            name,
            receiver_root,
            ..
        } => {
            name == leaf
                && path_leaf(receiver_root.as_deref()) == Some("Cell")
                && is_std_type_path(receiver_root.as_deref().or(receiver_path))
        }
        CallTarget::FunctionPath { segments, .. } => {
            function_leaf(segments) == Some(leaf)
                && is_std_fn_path(segments)
                && !path_has(segments, "RefCell")
                && (path_has(segments, "Cell")
                    || is_core_cell_impl_leaf(segments, leaf)
                    || path_leaf(receiver_path) == Some("Cell") && is_std_type_path(receiver_path))
        }
        _ => false,
    }
}

fn cell_field_owner(receiver_path: Option<&str>) -> Option<&str> {
    receiver_path
        .filter(|path| is_std_type_path(Some(path)))
        .or(Some("core::cell::Cell"))
}

fn function_leaf_is(target: &CallTarget, leaf: &str) -> bool {
    match target {
        CallTarget::FunctionPath { segments, .. } => function_leaf(segments) == Some(leaf),
        CallTarget::Method { name, .. } => name == leaf,
        _ => false,
    }
}

/// `core::mem::manually_drop::ManuallyDrop::new` / the `std` twin /
/// the prefix-peeled `mem::manually_drop::ManuallyDrop::new`.
///
/// `repr(transparent)` over `T`; `bookkeeper` already projects
/// `ManuallyDrop<T>` as `T`. RPython has no such wrapper: the
/// constructor is `same_as` of the payload (`jtransform.py
/// rewrite_op_same_as`).
pub(crate) fn is_manually_drop_new_path(segments: &[String]) -> bool {
    if segments.last().map(String::as_str) != Some("new") {
        return false;
    }
    if !segments
        .iter()
        .any(|s| s == "ManuallyDrop" || s == "manually_drop")
    {
        return false;
    }
    matches!(
        segments.first().map(String::as_str),
        Some("core" | "std" | "mem")
    )
}

fn is_manually_drop_new(target: &CallTarget) -> bool {
    match target {
        CallTarget::FunctionPath { segments, .. } => is_manually_drop_new_path(segments),
        _ => false,
    }
}

/// Inherent `alloc::boxed::Box::as_ref` / `as_mut`.
///
/// `impl_method_owner_for_fundecl` records the owner ADT path plus the
/// leaf (`boxed::Box::as_mut` once `alloc` is peeled, or the full
/// `alloc::boxed::Box::as_mut`). A free function whose leaf is `as_mut`
/// is a different decl and stays a call. The receiver still has to be
/// a thin Box (`receiver_is_thin_box`).
fn is_builtin_box_as_ref_or_mut_path(segments: &[String]) -> bool {
    let parts: Vec<&str> = segments.iter().map(String::as_str).collect();
    matches!(
        parts.as_slice(),
        ["alloc", "boxed", "Box", "as_ref" | "as_mut"] | ["boxed", "Box", "as_ref" | "as_mut"]
    )
}

/// `cell::Ref::deref` / `MutexGuard::deref` after the std-crate prefix
/// is stripped from the FunctionPath.
fn is_peeled_ref_or_guard_deref_path(segments: &[String]) -> bool {
    matches!(function_leaf(segments), Some("deref" | "deref_mut"))
        && (path_has(segments, "MutexGuard")
            || (path_has(segments, "Ref") && !path_has(segments, "RefCell")))
}

/// `lock_api::mutex::MutexGuard::deref` / `deref_mut`, including the peeled
/// `mutex::MutexGuard::<impl DerefMut<lock_api::mutex::MutexGuard<v0,v1>>>`
/// path Charon emits for `parking_lot`. Std `sync::poison::mutex::MutexGuard`
/// stays a call / field read (`InstanceRepr.getfield`).
fn is_mutex_guard_deref_target(target: &CallTarget, receiver_path: Option<&str>) -> bool {
    let is_lock_api_recv = receiver_path.is_some_and(|p| p.contains("lock_api"));
    match target {
        CallTarget::FunctionPath { segments, .. } => {
            is_peeled_ref_or_guard_deref_path(segments)
                && path_has(segments, "MutexGuard")
                && (is_lock_api_recv || segments.iter().any(|s| s.contains("lock_api")))
        }
        CallTarget::Method {
            name,
            receiver_root,
            ..
        } => {
            matches!(name.as_str(), "deref" | "deref_mut")
                && path_leaf(receiver_root.as_deref().or(receiver_path)) == Some("MutexGuard")
                && (is_lock_api_recv
                    || receiver_root
                        .as_deref()
                        .is_some_and(|r| r.contains("lock_api")))
        }
        _ => false,
    }
}

/// `cell::RefCell::borrow` after `core` is peeled. The body is
/// Unstructured; FieldRead of `value` is the payload beside the flag.
fn is_peeled_refcell_borrow_path(segments: &[String]) -> bool {
    matches!(
        function_leaf(segments),
        Some("borrow" | "borrow_mut" | "get_mut")
    ) && path_has(segments, "RefCell")
}

pub(crate) fn is_refcell_borrow_target(target: &CallTarget) -> bool {
    match target {
        CallTarget::FunctionPath { segments, .. } => is_peeled_refcell_borrow_path(segments),
        CallTarget::Method {
            name,
            receiver_root,
            ..
        } => {
            matches!(name.as_str(), "borrow" | "borrow_mut" | "get_mut")
                && path_leaf(receiver_root.as_deref()) == Some("RefCell")
        }
        _ => false,
    }
}

pub(crate) fn is_ref_deref_target(target: &CallTarget) -> bool {
    match target {
        CallTarget::FunctionPath { segments, .. } => {
            matches!(function_leaf(segments), Some("deref" | "deref_mut"))
                && path_has(segments, "Ref")
                && !path_has(segments, "RefCell")
        }
        CallTarget::Method {
            name,
            receiver_root,
            ..
        } => {
            matches!(name.as_str(), "deref" | "deref_mut")
                && path_leaf(receiver_root.as_deref()) == Some("Ref")
        }
        _ => false,
    }
}

fn is_box_as_ref_or_mut(target: &CallTarget, receiver_is_thin_box: bool) -> bool {
    if !receiver_is_thin_box {
        return false;
    }
    match target {
        CallTarget::FunctionPath { segments, .. } => is_builtin_box_as_ref_or_mut_path(segments),
        _ => false,
    }
}

/// Inherent `core::option::Option::as_deref` / `as_deref_mut`.
///
/// `ItemMeta::name_path` renders the inherent impl segment as `<Impl>`
/// (`core::option::<Impl>::as_deref_mut`). `impl_method_owner_for_fundecl`
/// resolves that impl's owner ADT and emits `option::Option::as_deref_mut`.
/// A path that merely contains an `option` segment is not this item.
fn is_option_as_deref_path(segments: &[String]) -> bool {
    let parts: Vec<&str> = segments.iter().map(String::as_str).collect();
    matches!(
        parts.as_slice(),
        ["core", "option", "<Impl>", "as_deref" | "as_deref_mut"]
            | ["option", "Option", "as_deref" | "as_deref_mut"]
            | ["core", "option", "Option", "as_deref" | "as_deref_mut"]
            | [
                "core",
                "option",
                "Option",
                "<Impl>",
                "as_deref" | "as_deref_mut"
            ]
    )
}

fn is_option_as_deref(target: &CallTarget, decl_is_option_deref: bool) -> bool {
    if decl_is_option_deref {
        return true;
    }
    match target {
        CallTarget::FunctionPath { segments, .. } => is_option_as_deref_path(segments),
        _ => false,
    }
}

/// `Option::as_deref` / `as_deref_mut` on a null-niche `Option<Box<T>>`
/// (or `Option<&T>` / `Option<&mut T>`). The option word is the payload
/// pointer and `None` is null, so the returned `Option<&T>` is that word.
/// `rmodel.py` nullable pointer (`can_be_none`). A non-niche option stays
/// a residual call: its payload is not the option word.
///
/// `decl_is_option_deref` is the call-site verdict from the callee
/// `FunDecl`: `impl_method_owner_for_fundecl` names
/// `option::Option::as_deref` / `as_deref_mut`. A `CallTarget::Method`
/// keeps only the leaf, so the decl verdict is what identifies that
/// spelling. A `FunctionPath` is identified by `is_option_as_deref_path`.
pub(crate) fn lower_niche_option_deref(
    op_kind: OpKind,
    niche_option_ptr: bool,
    decl_is_option_deref: bool,
) -> OpKind {
    if !niche_option_ptr {
        return op_kind;
    }
    let OpKind::Call {
        target,
        args,
        result_ty,
    } = &op_kind
    else {
        return op_kind;
    };
    if !is_option_as_deref(target, decl_is_option_deref) {
        return op_kind;
    }
    let Some(operand) = args.first().and_then(|arg| arg.as_variable()).cloned() else {
        return op_kind;
    };
    same_as(operand, result_ty.clone())
}

fn same_as(operand: Variable, result_ty: ValueType) -> OpKind {
    OpKind::UnaryOp {
        op: "same_as".to_string(),
        operand,
        result_ty,
    }
}

fn payload_field_read(
    operand: Variable,
    name: &str,
    owner: Option<&str>,
    result_ty: ValueType,
) -> OpKind {
    OpKind::FieldRead {
        base: operand,
        field: FieldDescriptor::new(name, owner.map(str::to_string)),
        ty: result_ty,
        pure: true,
    }
}

fn cell_word_write(
    base: Variable,
    name: &str,
    owner: Option<&str>,
    value: crate::model::LinkArg,
    ty: ValueType,
) -> OpKind {
    OpKind::FieldWrite {
        base,
        field: FieldDescriptor::new(name, owner.map(str::to_string)),
        value,
        ty,
    }
}

/// Real JIT banks only. Non-value kinds never compare equal, so an unknown
/// payload cannot become `same_as`.
fn same_value_bank(lhs: &ValueType, rhs: &ValueType) -> bool {
    fn bank(ty: &ValueType) -> Option<u8> {
        match ty {
            ValueType::Int | ValueType::Unsigned | ValueType::Bool => Some(0),
            ValueType::Ref(_) | ValueType::Str | ValueType::StringBuilder => Some(1),
            ValueType::Float => Some(2),
            ValueType::Void
            | ValueType::State
            | ValueType::Unknown
            | ValueType::Int128
            | ValueType::UInt128
            | ValueType::SingleFloat => None,
        }
    }
    matches!((bank(lhs), bank(rhs)), (Some(a), Some(b)) if a == b)
}

/// `(self_ty, borrowed)` is a core/alloc `Borrow` view whose method body
/// is not extracted: `<T as Borrow<T>>`, `<&T as Borrow<T>>`,
/// `<&mut T as Borrow<T>>`, `<String as Borrow<str>>`,
/// `<Vec<T> as Borrow<[T]>>`.
pub(crate) fn is_identity_borrow_pair(
    self_ty: &serde_json::Value,
    borrowed: &serde_json::Value,
    llbc: &majit_charon_reader::Llbc,
) -> bool {
    let self_ty = peel_ty(self_ty, llbc, 0);
    let borrowed = peel_ty(borrowed, llbc, 0);
    if ref_pointee(self_ty, "Shared").is_some_and(|pointee| ty_eq(pointee, borrowed, llbc))
        || ref_pointee(self_ty, "Mut").is_some_and(|pointee| ty_eq(pointee, borrowed, llbc))
    {
        return true;
    }
    if ty_eq(self_ty, borrowed, llbc) {
        return true;
    }
    if is_named_adt(self_ty, llbc, "alloc::string::String") && is_builtin(borrowed, "Str") {
        return true;
    }
    vec_elem(self_ty, llbc)
        .is_some_and(|elem| slice_elem(borrowed, llbc).is_some_and(|item| ty_eq(elem, item, llbc)))
}

fn peel_ty<'a>(
    v: &'a serde_json::Value,
    llbc: &'a majit_charon_reader::Llbc,
    depth: usize,
) -> &'a serde_json::Value {
    if depth > 8 {
        return v;
    }
    let Some(obj) = v.as_object() else {
        return v;
    };
    if let Some(id) = obj.get("Deduplicated").and_then(serde_json::Value::as_u64) {
        return llbc
            .dedup_body(id)
            .map(|body| peel_ty(body, llbc, depth + 1))
            .unwrap_or(v);
    }
    if let Some(arr) = obj.get("Value").and_then(serde_json::Value::as_array)
        && arr.len() == 2
    {
        return peel_ty(&arr[1], llbc, depth + 1);
    }
    v
}

fn ty_eq(
    lhs: &serde_json::Value,
    rhs: &serde_json::Value,
    llbc: &majit_charon_reader::Llbc,
) -> bool {
    peel_ty(lhs, llbc, 0) == peel_ty(rhs, llbc, 0)
}

fn ref_pointee<'a>(node: &'a serde_json::Value, kind: &str) -> Option<&'a serde_json::Value> {
    let arr = node.get("Ref")?.as_array()?;
    if arr.get(2).and_then(serde_json::Value::as_str) != Some(kind) {
        return None;
    }
    arr.get(1)
}

fn is_builtin(node: &serde_json::Value, name: &str) -> bool {
    node.get("Adt")
        .and_then(crate::front::mir::type_decl_ref_builtin)
        == Some(name)
}

fn is_named_adt(node: &serde_json::Value, llbc: &majit_charon_reader::Llbc, path: &str) -> bool {
    let Some(id) = node
        .get("Adt")
        .and_then(serde_json::Value::as_object)
        .and_then(crate::front::mir::type_decl_ref_adt_id)
    else {
        return false;
    };
    llbc.type_by_id(id)
        .is_some_and(|td| td.item_meta.name_path_str() == path)
}

fn vec_elem<'a>(
    node: &'a serde_json::Value,
    llbc: &'a majit_charon_reader::Llbc,
) -> Option<&'a serde_json::Value> {
    if !is_named_adt(node, llbc, "alloc::vec::Vec") {
        return None;
    }
    node.pointer("/Adt/generics/types/0")
}

fn slice_elem<'a>(
    node: &'a serde_json::Value,
    llbc: &'a majit_charon_reader::Llbc,
) -> Option<&'a serde_json::Value> {
    let elem = node.get("Slice")?.as_array()?.first()?;
    Some(peel_ty(elem, llbc, 0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ValueType, call_args};

    fn path(segments: &[&str]) -> CallTarget {
        CallTarget::FunctionPath {
            segments: segments.iter().map(|s| s.to_string()).collect(),
            resolved_path: None,
            fun_decl_id: None,
            generic_rust_args: Vec::new(),
            specialization: crate::parse::GraphSpecialization::Regular,
            is_closure_body: false,
        }
    }

    fn call(target: CallTarget, args: Vec<Variable>, result_ty: ValueType) -> OpKind {
        OpKind::Call {
            target,
            args: call_args(args),
            result_ty,
        }
    }

    fn dummy_var() -> Variable {
        let mut g = crate::model::FunctionGraph::new("std_identity_dummy");
        g.push_op_var(g.startblock, OpKind::ConstInt(1), true)
            .unwrap()
    }

    #[test]
    fn a_cross_bank_wrapper_member_stays_residual() {
        // `Cell::get(&Cell<T>) -> T` is a load: the receiver is in the
        // ref bank and the result in the int bank.  Aliasing it spells
        // `int_same_as/r>i`, which the blackhole leaves unwired.
        let v = dummy_var();
        let get = lower_std_primitive_op(
            call(
                path(&["core", "cell", "Cell", "get"]),
                vec![v.clone()],
                ValueType::Int,
            ),
            Some("core::cell::Cell"),
            None,
            Some("I64"),
            None,
            false,
            false,
            None,
            false,
        );
        assert!(
            matches!(get, OpKind::Call { .. }),
            "a cross-bank wrapper member must keep its residual call"
        );
    }

    #[test]
    fn atomic_new_is_identity_and_cell_get_stays_a_call() {
        let v = dummy_var();
        let get = lower_std_primitive_op(
            call(
                path(&["core", "cell", "Cell", "get"]),
                vec![v.clone()],
                ValueType::Int,
            ),
            Some("core::cell::Cell"),
            None,
            Some("I64"),
            None,
            false,
            true,
            Some(&[("value".into(), ValueType::Int)]),
            false,
        );
        assert!(
            matches!(get, OpKind::Call { .. }),
            "a Cell read is a place read handled in lower_call, not a by-value wrapper payload"
        );

        let new = lower_std_primitive_op(
            call(
                path(&["core", "sync", "atomic", "<Impl>", "new"]),
                vec![v.clone()],
                ValueType::Unsigned,
            ),
            None,
            Some("core::sync::atomic::AtomicUsize"),
            None,
            Some("Usize"),
            false,
            true,
            Some(&[("v".into(), ValueType::Unsigned)]),
            false,
        );
        assert!(
            matches!(new, OpKind::UnaryOp { ref op, .. } if op == "same_as"),
            "AtomicUsize::new is identity on the inner usize"
        );
    }

    #[test]
    fn charon_short_cell_get_stays_a_call() {
        let v = dummy_var();
        let get = lower_std_primitive_op(
            call(
                path(&["cell", "Cell", "get"]),
                vec![v.clone()],
                ValueType::Int,
            ),
            Some("cell::Cell"),
            None,
            Some("I64"),
            None,
            false,
            true,
            Some(&[("value".into(), ValueType::Int)]),
            false,
        );
        assert!(
            matches!(get, OpKind::Call { .. }),
            "a Charon-short Cell read is a place read handled in lower_call, not a by-value wrapper payload"
        );
    }

    #[test]
    fn cell_impl_get_and_set_are_the_inner_word() {
        let v = dummy_var();
        let stored = dummy_var();
        let set = lower_std_primitive_op(
            call(
                path(&["core", "cell", "Cell", "set"]),
                vec![v.clone(), stored.clone()],
                ValueType::Void,
            ),
            Some("core::cell::Cell"),
            None,
            None,
            None,
            false,
            false,
            Some(&[("value".into(), ValueType::Unsigned)]),
            false,
        );
        match set {
            OpKind::FieldWrite {
                base,
                field,
                value,
                ty,
            } => {
                assert_eq!(base, v);
                assert_eq!(field.name, "value");
                assert_eq!(value.as_variable(), Some(&stored));
                assert_eq!(ty, ValueType::Unsigned);
            }
            other => panic!("Cell::set must be a field store, got {other:?}"),
        }
    }

    #[test]
    fn user_cell_get_stays_a_call() {
        let v = dummy_var();
        let get = lower_std_primitive_op(
            call(path(&["my_crate", "Cell", "get"]), vec![v], ValueType::Int),
            Some("my_crate::Cell"),
            None,
            Some("I64"),
            None,
            false,
            true,
            Some(&[
                ("value".into(), ValueType::Int),
                ("flag".into(), ValueType::Bool),
            ]),
            false,
        );
        assert!(
            matches!(&get, OpKind::Call { .. }),
            "a user Cell::get must not become a field read, got {get:?}"
        );
    }

    #[test]
    fn cell_new_uses_dest_leaf_when_impl_is_erased() {
        let v = dummy_var();
        let lowered = lower_std_primitive_op(
            call(
                path(&["core", "cell", "<Impl>", "new"]),
                vec![v.clone()],
                ValueType::Int,
            ),
            None,
            Some("core::cell::Cell"),
            None,
            None,
            false,
            true,
            Some(&[("value".into(), ValueType::Int)]),
            false,
        );
        assert!(matches!(
            lowered,
            OpKind::UnaryOp { ref op, .. } if op == "same_as"
        ));

        let refcell = lower_std_primitive_op(
            call(
                path(&["core", "cell", "<Impl>", "new"]),
                vec![v],
                ValueType::Ref(None),
            ),
            None,
            Some("core::cell::RefCell"),
            None,
            None,
            false,
            true,
            None,
            false,
        );
        assert!(
            matches!(refcell, OpKind::Call { .. }),
            "RefCell::new is not a one-field identity"
        );
    }

    #[test]
    fn opaque_rc_new_is_not_identity() {
        let v = dummy_var();
        for segs in [
            &["rc", "Rc", "new"][..],
            &["alloc", "rc", "Rc", "new"][..],
            &["alloc", "rc", "<Impl>", "new"][..],
        ] {
            let lowered = lower_std_primitive_op(
                call(path(segs), vec![v.clone()], ValueType::Ref(None)),
                None,
                Some("alloc::rc::Rc"),
                None,
                None,
                false,
                true,
                None,
                false,
            );
            assert!(
                matches!(&lowered, OpKind::Call { .. }),
                "Rc::new is allocation (`rclass.py` ClassRepr), got {lowered:?} for {segs:?}"
            );
        }
    }

    #[test]
    fn opaque_cell_new_is_identity_when_banks_agree() {
        let v = dummy_var();
        for segs in [
            &["core", "cell", "Cell", "new"][..],
            &["cell", "Cell", "new"][..],
            &["core", "cell", "<Impl>", "new"][..],
        ] {
            let lowered = lower_std_primitive_op(
                call(path(segs), vec![v.clone()], ValueType::Int),
                None,
                Some("core::cell::Cell"),
                None,
                None,
                false,
                true,
                None,
                false,
            );
            assert!(
                matches!(&lowered, OpKind::UnaryOp { op, .. } if op == "same_as"),
                "Opaque Cell::new is the payload word, got {lowered:?} for {segs:?}"
            );
        }
    }

    /// A layout-present `Cell<bool>` lists `value: UnsafeCell<bool>`, a field
    /// that does not read as the payload's bank. `Cell::new` is still the
    /// payload word.
    #[test]
    fn layout_cell_new_is_identity_when_banks_agree() {
        let v = dummy_var();
        let lowered = lower_std_primitive_op(
            call(
                path(&["cell", "Cell", "new"]),
                vec![v.clone()],
                ValueType::Bool,
            ),
            None,
            Some("core::cell::Cell"),
            None,
            None,
            true,
            true,
            Some(&[("value".into(), ValueType::Ref(None))]),
            false,
        );
        assert!(
            matches!(&lowered, OpKind::UnaryOp { op, .. } if op == "same_as"),
            "layout-present Cell::new is the payload word, got {lowered:?}"
        );
    }

    #[test]
    fn opaque_pathbuf_deref_is_identity_when_banks_agree() {
        let v = dummy_var();
        let harvest = path(&[
            "path",
            "PathBuf",
            "<impl core::ops::deref::Deref<std::path::PathBuf>>",
            "deref",
        ]);
        let lowered = lower_std_primitive_op(
            call(harvest, vec![v.clone()], ValueType::Str),
            Some("std::path::PathBuf"),
            None,
            None,
            None,
            false,
            true,
            None,
            false,
        );
        assert!(
            matches!(&lowered, OpKind::UnaryOp { op, .. } if op == "same_as"),
            "Opaque PathBuf Deref is s_Str0, got {lowered:?}"
        );
        let by_identity = lower_std_primitive_op(
            call(
                path(&[
                    "path",
                    "PathBuf",
                    "<impl core::ops::deref::Deref<std::path::PathBuf>>",
                    "deref",
                ]),
                vec![v.clone()],
                ValueType::Str,
            ),
            None,
            None,
            None,
            None,
            false,
            true,
            None,
            false,
        );
        assert!(
            matches!(&by_identity, OpKind::UnaryOp { op, .. } if op == "same_as"),
            "Deref<std::path::PathBuf> identity aliases without receiver_path, got {by_identity:?}"
        );
        let leaf_only = lower_std_primitive_op(
            call(
                path(&["path", "PathBuf", "deref"]),
                vec![v.clone()],
                ValueType::Str,
            ),
            Some("std::path::PathBuf"),
            None,
            None,
            None,
            false,
            true,
            None,
            false,
        );
        assert!(
            matches!(&leaf_only, OpKind::Call { .. }),
            "a deref leaf on a PathBuf receiver without the std Deref impl identity stays Call, got {leaf_only:?}"
        );
        let method_with_impl = lower_std_primitive_op(
            call(
                CallTarget::method("deref", Some("std::path::PathBuf".into())).with_resolved_path(
                    crate::parse::CallPath::from_segments([
                        "path",
                        "PathBuf",
                        "<impl core::ops::deref::Deref<std::path::PathBuf>>",
                        "deref",
                    ]),
                ),
                vec![v.clone()],
                ValueType::Str,
            ),
            Some("std::path::PathBuf"),
            None,
            None,
            None,
            false,
            true,
            None,
            false,
        );
        assert!(
            matches!(&method_with_impl, OpKind::UnaryOp { op, .. } if op == "same_as"),
            "Method deref with std Deref impl identity is same_as, got {method_with_impl:?}"
        );
    }

    #[test]
    fn manually_drop_new_is_identity_after_std_prefix_peel() {
        let v = dummy_var();
        // Dest layout is the inner `T` after `bookkeeper` peels
        // `ManuallyDrop<T>` — many fields, not a one-field wrapper.
        let inner_layout = [
            ("ob_header".into(), ValueType::Ref(None)),
            ("pycode".into(), ValueType::Ref(None)),
        ];
        for segs in [
            &["mem", "manually_drop", "ManuallyDrop", "new"][..],
            &["core", "mem", "manually_drop", "ManuallyDrop", "new"][..],
            &["std", "mem", "manually_drop", "ManuallyDrop", "new"][..],
        ] {
            let lowered = lower_std_primitive_op(
                call(path(segs), vec![v.clone()], ValueType::Ref(None)),
                None,
                Some("pyre_interpreter::pyframe::PyFrame"),
                None,
                None,
                false,
                true,
                Some(&inner_layout),
                false,
            );
            assert!(
                matches!(lowered, OpKind::UnaryOp { ref op, .. } if op == "same_as"),
                "ManuallyDrop::new {segs:?} is same_as of the payload, got {lowered:?}"
            );
        }

        let user = lower_std_primitive_op(
            call(
                path(&["my_crate", "ManuallyDrop", "new"]),
                vec![v],
                ValueType::Ref(None),
            ),
            None,
            Some("my_crate::ManuallyDrop"),
            None,
            None,
            false,
            true,
            Some(&inner_layout),
            false,
        );
        assert!(
            matches!(user, OpKind::Call { .. }),
            "a user ManuallyDrop::new stays a call, got {user:?}"
        );
    }

    #[test]
    fn box_as_ref_and_mutex_guard_deref_are_identity() {
        let v = dummy_var();
        let as_ref = lower_std_primitive_op(
            call(
                path(&["alloc", "boxed", "Box", "as_ref"]),
                vec![v.clone()],
                ValueType::Ref(None),
            ),
            Some("alloc::boxed::Box"),
            None,
            None,
            None,
            false,
            true,
            None,
            true,
        );
        assert!(matches!(
            as_ref,
            OpKind::UnaryOp { ref op, .. } if op == "same_as"
        ));

        let multi = lower_std_primitive_op(
            call(
                path(&["alloc", "boxed", "Box", "as_ref"]),
                vec![v.clone()],
                ValueType::Ref(None),
            ),
            Some("alloc::boxed::Box"),
            None,
            None,
            None,
            false,
            true,
            Some(&[
                ("0".into(), ValueType::Ref(None)),
                ("1".into(), ValueType::Ref(None)),
            ]),
            true,
        );
        assert!(
            matches!(multi, OpKind::UnaryOp { ref op, .. } if op == "same_as"),
            "Box::as_ref stays a pointer cast when the layout is not one field"
        );

        let as_mut = lower_std_primitive_op(
            call(
                path(&["alloc", "boxed", "Box", "as_mut"]),
                vec![v.clone()],
                ValueType::Ref(None),
            ),
            Some("alloc::boxed::Box"),
            None,
            None,
            None,
            false,
            true,
            None,
            true,
        );
        assert!(matches!(
            as_mut,
            OpKind::UnaryOp { ref op, .. } if op == "same_as"
        ));
        let peeled = lower_std_primitive_op(
            call(
                path(&["boxed", "Box", "as_mut"]),
                vec![v.clone()],
                ValueType::Ref(None),
            ),
            Some("boxed::Box"),
            None,
            None,
            None,
            false,
            true,
            None,
            true,
        );
        assert!(
            matches!(peeled, OpKind::UnaryOp { ref op, .. } if op == "same_as"),
            "boxed::Box::as_mut is the same pointer cast as alloc::boxed::Box::as_mut, got {peeled:?}"
        );
        let user_box = lower_std_primitive_op(
            call(
                path(&["my_crate", "Box", "as_mut"]),
                vec![v.clone()],
                ValueType::Ref(None),
            ),
            Some("my_crate::Box"),
            None,
            None,
            None,
            false,
            true,
            None,
            false,
        );
        assert!(
            matches!(user_box, OpKind::Call { .. }),
            "a user type named Box::as_mut is not the alloc Box pointer cast, got {user_box:?}"
        );
        let my_box = lower_std_primitive_op(
            call(
                path(&["my_crate", "MyBox", "as_mut"]),
                vec![v.clone()],
                ValueType::Ref(None),
            ),
            Some("my_crate::MyBox"),
            None,
            None,
            None,
            false,
            true,
            None,
            false,
        );
        assert!(
            matches!(my_box, OpKind::Call { .. }),
            "MyBox::as_mut is not rewritten, got {my_box:?}"
        );
        let peeled_without_type = lower_std_primitive_op(
            call(
                path(&["boxed", "Box", "as_mut"]),
                vec![v.clone()],
                ValueType::Ref(None),
            ),
            Some("boxed::Box"),
            None,
            None,
            None,
            false,
            true,
            None,
            false,
        );
        assert!(
            matches!(peeled_without_type, OpKind::Call { .. }),
            "boxed:: spelling without the Box ADT stays a call, got {peeled_without_type:?}"
        );
        let helper_as_mut = lower_std_primitive_op(
            call(
                path(&["helper", "as_mut"]),
                vec![v.clone()],
                ValueType::Ref(None),
            ),
            Some("alloc::boxed::Box"),
            None,
            None,
            None,
            false,
            true,
            None,
            true,
        );
        assert!(
            matches!(helper_as_mut, OpKind::Call { .. }),
            "helper::as_mut on a Box stays a call, got {helper_as_mut:?}"
        );

        let as_deref_mut = lower_niche_option_deref(
            call(
                path(&["core", "option", "<Impl>", "as_deref_mut"]),
                vec![v.clone()],
                ValueType::Ref(None),
            ),
            true,
            false,
        );
        match as_deref_mut {
            OpKind::UnaryOp {
                ref op,
                ref operand,
                ..
            } => {
                assert_eq!(op, "same_as");
                assert_eq!(operand, &v);
            }
            other => {
                panic!("niche Option<Box<T>>::as_deref_mut is the pointer word, got {other:?}")
            }
        }
        let as_deref = lower_niche_option_deref(
            call(
                path(&["option", "Option", "as_deref"]),
                vec![v.clone()],
                ValueType::Ref(None),
            ),
            true,
            false,
        );
        assert!(matches!(
            as_deref,
            OpKind::UnaryOp { ref op, .. } if op == "same_as"
        ));
        // `CallTarget::Method` keeps the leaf. The fold runs only when the
        // callee decl is `option::Option::as_deref`.
        let method_leaf = lower_niche_option_deref(
            call(
                CallTarget::method("as_deref_mut", Some("Option".into())),
                vec![v.clone()],
                ValueType::Ref(None),
            ),
            true,
            false,
        );
        assert!(
            matches!(method_leaf, OpKind::Call { .. }),
            "an Option leaf without the decl path stays a call, got {method_leaf:?}"
        );
        let method_decl = lower_niche_option_deref(
            call(
                CallTarget::method("as_deref_mut", Some("Option".into())),
                vec![v.clone()],
                ValueType::Ref(None),
            ),
            true,
            true,
        );
        assert!(
            matches!(method_decl, OpKind::UnaryOp { ref op, .. } if op == "same_as"),
            "the decl-identified Option::as_deref_mut is the pointer word, got {method_decl:?}"
        );
        let foreign_option = lower_niche_option_deref(
            call(
                path(&["my_crate", "option", "as_deref_mut"]),
                vec![v.clone()],
                ValueType::Ref(None),
            ),
            true,
            false,
        );
        assert!(
            matches!(foreign_option, OpKind::Call { .. }),
            "my_crate::option::as_deref_mut stays a call, got {foreign_option:?}"
        );
        let tagged = lower_niche_option_deref(
            call(
                path(&["core", "option", "Option", "as_deref_mut"]),
                vec![v.clone()],
                ValueType::Ref(None),
            ),
            false,
            false,
        );
        assert!(
            matches!(tagged, OpKind::Call { .. }),
            "a non-niche Option::as_deref_mut stays a call"
        );

        let deref = lower_std_primitive_op(
            call(
                CallTarget::method("deref", Some("MutexGuard".into())),
                vec![v.clone()],
                ValueType::Ref(Some("Vec".into())),
            ),
            Some("sync::poison::mutex::MutexGuard"),
            None,
            None,
            None,
            false,
            true,
            Some(&[
                ("data".into(), ValueType::Ref(Some("Vec".into()))),
                ("poison".into(), ValueType::Ref(None)),
            ]),
            false,
        );
        match deref {
            OpKind::FieldRead { field, base, .. } => {
                assert_eq!(field.name, "data");
                assert_eq!(base, v);
            }
            other => panic!("expected a field read of MutexGuard.data, got {other:?}"),
        }

        let opaque = lower_std_primitive_op(
            call(
                CallTarget::method("deref", Some("MutexGuard".into())),
                vec![v.clone()],
                ValueType::Ref(Some("Vec".into())),
            ),
            Some("sync::poison::mutex::MutexGuard"),
            None,
            None,
            None,
            false,
            true,
            None,
            false,
        );
        assert!(
            matches!(opaque, OpKind::Call { .. }),
            "opaque MutexGuard deref keeps the call (`InstanceRepr.getfield`), got {opaque:?}"
        );
    }

    #[test]
    fn ref_deref_aliases_the_payload_when_value_is_a_pointer() {
        let v = dummy_var();
        let layout = [
            ("value".into(), ValueType::Ref(Some("Vec".into()))),
            ("borrow".into(), ValueType::Ref(None)),
        ];
        let deref = lower_std_primitive_op(
            call(
                path(&["core", "cell", "Ref", "deref"]),
                vec![v.clone()],
                ValueType::Ref(Some("Vec".into())),
            ),
            Some("core::cell::Ref"),
            None,
            None,
            None,
            false,
            true,
            Some(&layout),
            false,
        );
        match deref {
            OpKind::UnaryOp {
                ref op,
                ref operand,
                ..
            } => {
                assert_eq!(op, "same_as");
                assert_eq!(operand, &v);
            }
            other => panic!("layout-present Ref::deref is the inner value, got {other:?}"),
        }

        let peeled = lower_std_primitive_op(
            call(
                path(&[
                    "cell",
                    "Ref",
                    "<impl core::ops::deref::Deref<core::cell::Ref<v0>>>",
                    "deref",
                ]),
                vec![v.clone()],
                ValueType::Ref(Some("Vec".into())),
            ),
            Some("core::cell::Ref"),
            None,
            None,
            None,
            false,
            true,
            Some(&layout),
            false,
        );
        match peeled {
            OpKind::UnaryOp {
                ref op,
                ref operand,
                ..
            } => {
                assert_eq!(op, "same_as");
                assert_eq!(operand, &v);
            }
            other => panic!("peeled cell::Ref::deref is the inner value, got {other:?}"),
        }

        let disagree = lower_std_primitive_op(
            call(
                path(&["core", "cell", "Ref", "deref"]),
                vec![v],
                ValueType::Ref(Some("Vec".into())),
            ),
            Some("core::cell::Ref"),
            None,
            None,
            None,
            false,
            false,
            Some(&layout),
            false,
        );
        assert!(
            matches!(disagree, OpKind::Call { .. }),
            "layout-present Ref::deref keeps the residual Call when banks disagree, got {disagree:?}"
        );
    }

    #[test]
    fn refcell_borrow_reads_value_field_not_the_flag() {
        let v = dummy_var();
        let layout = [
            ("borrow".into(), ValueType::Int),
            ("value".into(), ValueType::Ref(Some("Vec".into()))),
        ];
        let borrow = lower_std_primitive_op(
            call(
                path(&["cell", "RefCell", "borrow"]),
                vec![v.clone()],
                ValueType::Ref(Some("Vec".into())),
            ),
            Some("core::cell::RefCell"),
            None,
            None,
            None,
            false,
            true,
            Some(&layout),
            false,
        );
        match borrow {
            OpKind::FieldRead { field, base, .. } => {
                assert_eq!(field.name, "value");
                assert_eq!(base, v);
            }
            other => panic!("peeled cell::RefCell::borrow should read value, got {other:?}"),
        }

        let borrow_mut = lower_std_primitive_op(
            call(
                path(&["core", "cell", "RefCell", "borrow_mut"]),
                vec![v.clone()],
                ValueType::Ref(Some("Vec".into())),
            ),
            Some("core::cell::RefCell"),
            None,
            None,
            None,
            false,
            true,
            Some(&layout),
            false,
        );
        match borrow_mut {
            OpKind::FieldRead { field, base, .. } => {
                assert_eq!(field.name, "value");
                assert_eq!(base, v);
            }
            other => panic!("RefCell::borrow_mut should read value, got {other:?}"),
        }
    }

    #[test]
    fn trait_impl_ref_deref_aliases_the_borrowed_value() {
        // Charon + `spec_segments`: crate prefix peeled, trait-impl
        // identity between owner and leaf. `core::cell::Ref` is Opaque
        // in the artefact, so there is no `value` field to project.
        let v = dummy_var();
        let trait_impl = path(&[
            "cell",
            "Ref",
            "<impl core::ops::deref::Deref<core::cell::Ref<v0>>>",
            "deref",
        ]);
        let deref = lower_std_primitive_op(
            call(
                trait_impl,
                vec![v.clone()],
                ValueType::Ref(Some("Vec".into())),
            ),
            Some("core::cell::Ref"),
            None,
            None,
            None,
            false,
            true,
            None,
            false,
        );
        match deref {
            OpKind::UnaryOp {
                ref op,
                ref operand,
                ..
            } => {
                assert_eq!(op, "same_as");
                assert_eq!(operand, &v);
            }
            other => panic!("opaque Ref::deref is the inner value, got {other:?}"),
        }

        // The impl identity names the ADT even when the receiver path
        // is missing (`adt_path_of_tyref` declined).
        let by_identity = lower_std_primitive_op(
            call(
                path(&[
                    "cell",
                    "Ref",
                    "<impl core::ops::deref::Deref<core::cell::Ref<v0>>>",
                    "deref",
                ]),
                vec![v.clone()],
                ValueType::Ref(Some("Vec".into())),
            ),
            None,
            None,
            None,
            None,
            false,
            true,
            None,
            false,
        );
        assert!(
            matches!(by_identity, OpKind::UnaryOp { ref op, .. } if op == "same_as"),
            "Deref<core::cell::Ref<_>> identity aliases without receiver_path, got {by_identity:?}"
        );

        let deref_mut = lower_std_primitive_op(
            call(
                path(&[
                    "cell",
                    "RefMut",
                    "<impl core::ops::deref::DerefMut<core::cell::RefMut<v0>>>",
                    "deref_mut",
                ]),
                vec![v.clone()],
                ValueType::Ref(Some("Vec".into())),
            ),
            Some("core::cell::RefMut"),
            None,
            None,
            None,
            false,
            true,
            None,
            false,
        );
        assert!(
            matches!(deref_mut, OpKind::UnaryOp { ref op, .. } if op == "same_as"),
            "opaque RefMut::deref_mut is the inner value, got {deref_mut:?}"
        );

        // `tyref_std_cell_payload_value_type` maps `Ref<T>` to T, so the
        // caller reports `banks_agree`. A mismatched bank stays a Call;
        // the identity arm does not bypass that gate.
        let disagree = lower_std_primitive_op(
            call(
                path(&[
                    "cell",
                    "Ref",
                    "<impl core::ops::deref::Deref<core::cell::Ref<v0>>>",
                    "deref",
                ]),
                vec![v.clone()],
                ValueType::Ref(Some("Vec".into())),
            ),
            Some("core::cell::Ref"),
            None,
            None,
            None,
            false,
            false,
            None,
            false,
        );
        assert!(
            matches!(disagree, OpKind::Call { .. }),
            "opaque Ref::deref keeps the residual Call when banks disagree, got {disagree:?}"
        );

        let lock_api = lower_std_primitive_op(
            call(
                path(&[
                    "mutex",
                    "MutexGuard",
                    "<impl core::ops::deref::DerefMut<lock_api::mutex::MutexGuard<v0,v1>>>",
                    "deref_mut",
                ]),
                vec![v.clone()],
                ValueType::Ref(Some("HashSet".into())),
            ),
            None,
            None,
            None,
            None,
            false,
            true,
            None,
            false,
        );
        assert!(
            matches!(lock_api, OpKind::UnaryOp { ref op, .. } if op == "same_as"),
            "opaque lock_api MutexGuard::deref_mut is the inner value, got {lock_api:?}"
        );

        let lock_disagree = lower_std_primitive_op(
            call(
                path(&[
                    "mutex",
                    "MutexGuard",
                    "<impl core::ops::deref::DerefMut<lock_api::mutex::MutexGuard<v0,v1>>>",
                    "deref_mut",
                ]),
                vec![v.clone()],
                ValueType::Ref(Some("HashSet".into())),
            ),
            None,
            None,
            None,
            None,
            false,
            false,
            None,
            false,
        );
        assert!(
            matches!(lock_disagree, OpKind::Call { .. }),
            "opaque MutexGuard::deref_mut keeps the residual Call when banks disagree, got {lock_disagree:?}"
        );
    }

    #[test]
    fn refcell_borrow_then_ref_deref_aliases_the_inner_value() {
        let v = dummy_var();
        let inner = ValueType::Ref(Some("Vec".into()));
        let borrow = lower_std_primitive_op(
            call(
                path(&["cell", "<Impl>", "borrow"]),
                vec![v.clone()],
                inner.clone(),
            ),
            Some("core::cell::RefCell"),
            Some("core::cell::Ref"),
            None,
            None,
            false,
            true,
            None,
            false,
        );
        match borrow {
            OpKind::UnaryOp {
                ref op,
                ref operand,
                ..
            } => {
                assert_eq!(op, "same_as");
                assert_eq!(operand, &v);
            }
            other => panic!("opaque RefCell::borrow is the inner value, got {other:?}"),
        }

        let deref = lower_std_primitive_op(
            call(
                path(&[
                    "cell",
                    "Ref",
                    "<impl core::ops::deref::Deref<core::cell::Ref<v0>>>",
                    "deref",
                ]),
                vec![v.clone()],
                inner.clone(),
            ),
            Some("core::cell::Ref"),
            None,
            None,
            None,
            false,
            true,
            None,
            false,
        );
        match deref {
            OpKind::UnaryOp {
                ref op,
                ref operand,
                ..
            } => {
                assert_eq!(op, "same_as");
                assert_eq!(operand, &v);
            }
            other => panic!("Ref::deref after borrow aliases the inner value, got {other:?}"),
        }

        let borrow_mut = lower_std_primitive_op(
            call(
                path(&["cell", "<Impl>", "borrow_mut"]),
                vec![v.clone()],
                inner,
            ),
            Some("core::cell::RefCell"),
            Some("core::cell::RefMut"),
            None,
            None,
            false,
            true,
            None,
            false,
        );
        assert!(
            matches!(borrow_mut, OpKind::UnaryOp { ref op, .. } if op == "same_as"),
            "opaque RefCell::borrow_mut is the inner value, got {borrow_mut:?}"
        );

        let try_borrow = lower_std_primitive_op(
            call(
                path(&["cell", "<Impl>", "try_borrow"]),
                vec![v],
                ValueType::Ref(Some("Vec".into())),
            ),
            Some("core::cell::RefCell"),
            None,
            None,
            None,
            false,
            true,
            None,
            false,
        );
        assert!(
            matches!(try_borrow, OpKind::Call { .. }),
            "try_borrow returns Result and stays a call, got {try_borrow:?}"
        );
    }

    #[test]
    fn unrelated_deref_impl_stays_a_call() {
        let v = dummy_var();
        let user = lower_std_primitive_op(
            call(
                path(&[
                    "my_crate",
                    "Wrapper",
                    "<impl core::ops::deref::Deref<my_crate::Wrapper>>",
                    "deref",
                ]),
                vec![v.clone()],
                ValueType::Ref(Some("Vec".into())),
            ),
            Some("my_crate::Wrapper"),
            None,
            None,
            None,
            false,
            true,
            None,
            false,
        );
        assert!(
            matches!(user, OpKind::Call { .. }),
            "a user Deref impl is not the std Ref identity, got {user:?}"
        );

        let refcell = lower_std_primitive_op(
            call(
                path(&[
                    "cell",
                    "RefCell",
                    "<impl core::ops::deref::Deref<core::cell::RefCell<v0>>>",
                    "deref",
                ]),
                vec![v],
                ValueType::Ref(Some("Vec".into())),
            ),
            Some("core::cell::RefCell"),
            None,
            None,
            None,
            false,
            true,
            None,
            false,
        );
        assert!(
            matches!(refcell, OpKind::Call { .. }),
            "RefCell is not Ref, got {refcell:?}"
        );
    }

    #[test]
    fn word_sized_clone_and_default_lower_to_identity_and_zero() {
        let v = dummy_var();
        let clone = lower_std_primitive_op(
            call(
                path(&["core", "clone", "impls", "<Impl>", "clone"]),
                vec![v.clone()],
                ValueType::Int,
            ),
            None,
            None,
            Some("I64"),
            None,
            false,
            true,
            None,
            false,
        );
        assert!(matches!(
            clone,
            OpKind::UnaryOp { ref op, .. } if op == "same_as"
        ));

        let default_i = lower_std_primitive_op(
            call(
                path(&["core", "default", "<Impl>", "default"]),
                vec![],
                ValueType::Int,
            ),
            None,
            None,
            Some("I64"),
            None,
            false,
            true,
            None,
            false,
        );
        assert!(matches!(default_i, OpKind::ConstInt(0)));

        let default_u = lower_std_primitive_op(
            call(
                path(&["core", "default", "<Impl>", "default"]),
                vec![],
                ValueType::Unsigned,
            ),
            None,
            None,
            None,
            Some("Usize"),
            false,
            true,
            None,
            false,
        );
        assert!(matches!(default_u, OpKind::ConstUInt(0)));

        let default_bool = lower_std_primitive_op(
            call(
                path(&["core", "default", "<Impl>", "default"]),
                vec![],
                ValueType::Bool,
            ),
            None,
            None,
            None,
            None,
            true,
            true,
            None,
            false,
        );
        assert!(matches!(default_bool, OpKind::ConstBool(false)));
    }

    #[test]
    fn adt_clone_default_and_mem_replace_stay_residual() {
        let v = dummy_var();
        let clone_adt = lower_std_primitive_op(
            call(
                CallTarget::method("clone", Some("W_ListObject".into())),
                vec![v.clone()],
                ValueType::Ref(Some("W_ListObject".into())),
            ),
            Some("pyre_object::listobject::W_ListObject"),
            Some("pyre_object::listobject::W_ListObject"),
            None,
            None,
            false,
            true,
            None,
            false,
        );
        assert!(matches!(clone_adt, OpKind::Call { .. }));

        let tuple_default = lower_std_primitive_op(
            call(
                path(&["core", "tuple", "<Impl>", "default"]),
                vec![],
                ValueType::Ref(None),
            ),
            None,
            Some("Tuple"),
            None,
            None,
            false,
            true,
            None,
            false,
        );
        assert!(matches!(tuple_default, OpKind::Call { .. }));

        let replace = call(
            path(&["core", "mem", "replace"]),
            vec![v.clone(), dummy_var()],
            ValueType::Int,
        );
        let replace = lower_std_primitive_op(
            replace,
            None,
            None,
            Some("I64"),
            None,
            false,
            true,
            None,
            false,
        );
        assert!(
            matches!(replace, OpKind::Call { .. }),
            "replace cannot lower without the borrowed Place"
        );
    }

    #[test]
    fn i32_clone_is_not_word_sized_copy() {
        let v = dummy_var();
        let clone = lower_std_primitive_op(
            call(
                path(&["core", "clone", "impls", "<Impl>", "clone"]),
                vec![v],
                ValueType::Int,
            ),
            None,
            None,
            Some("I32"),
            None,
            false,
            true,
            None,
            false,
        );
        assert!(
            matches!(clone, OpKind::Call { .. }),
            "i32 is not the machine-word Copy width"
        );
    }

    /// The blanket impl and the trait item share the leaf name with the
    /// concrete `Copy` impls and arrive at the machine word width, so a
    /// leaf-name match folds them too. `mir.rs` guards the same pair
    /// through `lower_function`; this pins the predicate itself.
    #[test]
    fn the_blanket_clone_and_the_default_trait_item_stay_residual() {
        let v = dummy_var();
        let blanket = lower_std_primitive_op(
            call(
                path(&["core", "clone", "<Impl>", "clone"]),
                vec![v],
                ValueType::Int,
            ),
            None,
            None,
            Some("I64"),
            None,
            false,
            true,
            None,
            false,
        );
        assert!(
            matches!(blanket, OpKind::Call { .. }),
            "core::clone::<Impl>::clone is not the impls identity"
        );

        let trait_item = lower_std_primitive_op(
            call(
                path(&["core", "default", "Default", "default"]),
                vec![],
                ValueType::Int,
            ),
            None,
            None,
            Some("I64"),
            None,
            false,
            true,
            None,
            false,
        );
        assert!(
            matches!(trait_item, OpKind::Call { .. }),
            "Default::default names no impl to read a zero from"
        );
    }

    #[test]
    fn clone_and_default_targets_use_the_regular_call_predicates() {
        let clone_impl = path(&["core", "clone", "impls", "<Impl>", "clone"]);
        let blanket = path(&["core", "clone", "<Impl>", "clone"]);
        let default_impl = path(&["core", "default", "<Impl>", "default"]);
        let ptr_default = path(&["core", "ptr", "mut_ptr", "<Impl>", "default"]);
        let trait_item = path(&["core", "default", "Default", "default"]);
        assert!(is_clone_target(&clone_impl));
        assert!(!is_clone_target(&blanket));
        assert!(is_default_target(&default_impl));
        assert!(is_default_target(&ptr_default));
        assert!(!is_default_target(&trait_item));
        assert_eq!(
            is_clone_target(&clone_impl),
            crate::front::mir::is_core_clone_impls_clone_path("core::clone::impls::<Impl>::clone")
        );
        assert_eq!(
            is_default_target(&ptr_default),
            crate::front::mir::is_core_default_path("core::ptr::mut_ptr::<Impl>::default")
        );
    }

    #[test]
    fn accepts_core_std_and_charon_short_cell_get() {
        for path in [
            "core::cell::Cell::get",
            "std::cell::Cell::get",
            "cell::Cell::get",
            "cell::Cell::<Impl>::get",
            "cell::<Impl>::get",
            "core::cell::<Impl>::get",
        ] {
            assert!(is_std_cell_module_path(path), "{path}");
        }
    }

    #[test]
    fn rejects_user_and_nestedscope_cell() {
        for path in [
            "fixture::Cell::get",
            "my_crate::Cell::get",
            "pyre_object::nestedscope::Cell::get",
            "pyre_object::nestedscope::w_cell_get",
        ] {
            assert!(!is_std_cell_module_path(path), "{path}");
        }
    }

    #[test]
    fn wrapper_path_accepts_std_cell_class_spellings() {
        for path in [
            "core::cell::RefCell",
            "std::cell::RefCell<Vec<*mut X>>",
            "cell::RefCell<Hidden>",
            "core::cell::Ref",
            "cell::RefMut<T>",
        ] {
            assert!(is_std_cell_wrapper_path(path), "{path}");
        }
    }

    #[test]
    fn wrapper_path_rejects_user_holder_and_other_cell_types() {
        for path in [
            "Holder<T>",
            "Holder<HolderPayload>",
            "fixture::RefCell<T>",
            "core::cell::UnsafeCell<T>",
            "core::cell::Cell<T>",
            "cell::Cell<T>",
        ] {
            assert!(!is_std_cell_wrapper_path(path), "{path}");
        }
    }

    #[test]
    fn layout_present_reads_intern_rows_of_the_nominal_identity() {
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "cell::RefCell".to_string(),
            vec![
                FieldRow::named("borrow", "i64"),
                FieldRow::named("value", "cell::UnsafeCell<Vec<i64>>"),
            ],
        );
        reg.fields.insert(
            "cell::Ref".to_string(),
            vec![
                FieldRow::named("value", "NonNull<Vec<i64>>"),
                FieldRow::named("borrow", "i64"),
            ],
        );
        assert!(
            std_cell_layout_present("cell::RefCell<Vec<i64>>", Some(&reg)),
            "harvested inline value intern's as the cell class"
        );
        assert!(
            !std_cell_layout_present("cell::Ref<Vec<i64>>", Some(&reg)),
            "pointer-valued value occupies T's bank"
        );
        assert!(
            !std_cell_layout_present("cell::RefCell<Vec<i64>>", None),
            "no artefact published rows: peel"
        );
        assert!(!std_cell_layout_present(
            "fixture::RefCell<Vec<i64>>",
            Some(&reg)
        ));
        let mut raw = FieldRow::named("value", "*mut i64");
        raw.is_rustc_pointer_niche = false;
        assert!(!intern_rows_hold_std_cell_payload_inline(Some(&[
            FieldRow::named("borrow", "i64"),
            raw,
        ])));
        assert!(
            intern_rows_hold_std_cell_payload_inline(Some(&[
                FieldRow::named("borrow", "i64"),
                FieldRow::named("value", "*mut Vec<i64>"),
            ])),
            "Vec header-pointer harvest is T inline"
        );
        let mut niche = FieldRow::named("value", "i64");
        niche.is_rustc_pointer_niche = true;
        assert!(!intern_rows_hold_std_cell_payload_inline(Some(&[niche])));
        assert!(intern_rows_hold_std_cell_payload_inline(Some(&[
            FieldRow::named("borrow", "i64"),
            FieldRow::named("value", "Vec<i64>"),
        ])));
        assert!(!intern_rows_hold_std_cell_payload_inline(None));
    }
}
