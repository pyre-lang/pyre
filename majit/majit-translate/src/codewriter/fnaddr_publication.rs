//! Conversion policy for generated `getfunctionptr(graph)` adapters.
//!
//! Upstream: `rpython/jit/codewriter/call.py` `CallControl.get_jitcode_calldescr`
//! (adapter formal ABI is the calldescr) and
//! `rpython/translator/exceptiontransform.py`
//! `ExceptionTransformer.create_exception_handling` (a raised error is stored
//! in the exception cell and the graph returns a class-specific sentinel).
//!
//! Plan construction counts *lowered* slots: an erased ZST/unit source
//! parameter occupies no calldescr character; a method receiver occupies one;
//! a fat pair return plants one trailing `ret_len_slot` (`flowcontext.rs`
//! `ret_len_slot_local` / `views.rs` `ret_len_slot_index`) that is not a
//! source parameter. Rust source parameter count is not compared to the ABI
//! string.

use crate::front::mir::frame_box::is_frame_box_path;
use crate::model::{GraphIdentity, LoweredSignature, SourceParamSlot};
use crate::pipeline::{FnPtrSignature, SymbolicFnaddrTarget, SymbolicTargetDecl, TyShape};

/// Charon `item_meta.name_path()` for these ADTs.
const RESULT_PATH: &str = "core::result::Result";
const OPTION_PATH: &str = "core::option::Option";
const NONNULL_PATH: &str = "core::ptr::non_null::NonNull";
const LAYOUT_PATH: &str = "core::alloc::layout::Layout";
const ALLOC_LAYOUT_PATH: &str = "alloc::layout::Layout";
const PYERROR_PATH: &str = "pyre_interpreter::error::PyError";

/// Element of a reconstructed slice, GcArray, or `Vec`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SliceElem {
    /// Primitive rust item (`u8`, `i64`, …).
    Primitive(&'static str),
    /// Boxed Python object (`PyObjectRef` / `*mut PyObject`).
    Object,
    /// Fat `&str` rebuilt from a `(ptr, len)` pair.
    Str,
    /// Fat `&Wtf8` rebuilt from a `(ptr, len)` pair.
    Wtf8,
}

/// One source-parameter conversion. Erased parameters emit `()` and consume
/// no adapter formal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArgConversion {
    Word,
    /// Function pointer (`FnPtr`). `history.py` `getkind`: raw
    /// `Ptr(FuncType)` is `"int"`, one word. The adapter transmutes the
    /// register; `JitWordArg` cannot name every HRTB fn-pointer type.
    FnPtr,
    F64,
    GcRef {
        rooted: bool,
    },
    RawPtr,
    NonNull,
    OptionNonNull,
    /// One rstr `STR` Ref word → `&str` / `&Wtf8`. `copy_owned` when the
    /// callee (or a sibling pin) may collect: copy into `String`/`Wtf8Buf`
    /// before the call and pass a borrow of that local.
    Str {
        wtf8: bool,
        copy_owned: bool,
    },
    /// One length-prefixed `GcArray` Ref word → `&[T]`.
    GcArraySlice {
        elem: SliceElem,
        copy_owned: bool,
    },
    /// Two Int words `(ptr, len)` → `&[T]` / `&mut [T]` / fat `&str`.
    /// GC-element raw slices are rejected at plan time.
    RawSlice {
        elem: SliceElem,
        mutable: bool,
    },
    /// One fixed-size-list Ref word → `&[T; N]` / `&mut [T; N]`, or the array
    /// read out of it.
    FixedArray {
        elem: SliceElem,
        by_ref: bool,
        mutable: bool,
    },
    /// A `Wtf8Buf` is built from one STR word; a `String` is moved out of
    /// the raw header (`ResultConversion::StringHeader`), which is then freed.
    OwnedStr {
        wtf8: bool,
    },
    /// By-value `Vec<T>` from a GcArray Ref (`gcarray`) or an rrustvec header.
    OwnedVec {
        elem: SliceElem,
        gcarray: bool,
    },
    /// ZST / unit: no calldescr slot.
    Erased,
    /// Payload word of a one-word `#[repr(transparent)]` ADT whose native
    /// form is `&T` / `&mut T` (`TyShape::BorrowedScalarAdt`). The adapter
    /// rebuilds a local `T` from the register and passes a reference.
    /// `gc` follows calldescr class `'r'`: pin that slot and rebuild from
    /// the reloaded word.
    BorrowedScalarAdt {
        mutable: bool,
        gc: bool,
        path: String,
    },
    /// Nullable `Option<&PyError>` / `Option<&mut PyError>` encoded as a single
    /// handle word (`0` = `None`). Reconstructs a local `Option<PyError>` and
    /// passes `.as_ref()` / `.as_mut()`.
    OptionPyErrorRef {
        mutable: bool,
    },
    /// Frame word of `eval::FrameAnchor` (`is_anchor_path`). The register is
    /// the frame pointer, not an address of the host `{depth}` layout. The
    /// adapter rebuilds a native anchor with `from_raw` and passes `&` /
    /// `&mut` / the value.
    FrameAnchorWord {
        by_ref: bool,
        mutable: bool,
        path: String,
    },
    /// `self` by ref or value. Inner is Word- or GcRef-shaped.
    Receiver {
        by_ref: bool,
        mutable: bool,
        inner: Box<ArgConversion>,
    },
    /// Fieldless Copy enum lowered as an Int discriminant (`getkind` `'i'`).
    /// The adapter writes the native-endian bytes of that word into `T`.
    EnumFromInt,
    /// Inverse of [`ResultConversion::RtypedInstance`]: a GC shell `'r'`
    /// whose fields the adapter reads at baked FieldDescr offsets to rebuild
    /// a Copy native value. Layouts attach at generate time. `rust_path` is
    /// the Charon type path the adapter spells as the `rtyped_rebuild_copy`
    /// turbofish (`*mut T`, not `*mut _`).
    RtypedInstance {
        intern_owner: String,
        shape: RtypedShape,
        rust_path: String,
    },
}

/// Result conversion. `ExceptionTransformed` never appears in the extern
/// signature: the adapter matches `Result`, publishes the error, and returns
/// the descriptor-class sentinel. Native Rust aggregates never appear in
/// the `extern "C"` formals; the body projects onto the calldescr word.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResultConversion {
    Void,
    Word,
    /// Function pointer (`FnPtr`). `history.py` `getkind`: raw
    /// `Ptr(FuncType)` is `"int"`, one word.
    FnPtr,
    F64,
    GcRef,
    /// `Option<GcRef/NonNull/&T/PyError>` as one word. None is the null
    /// pointer (`rpython/rtyper/rnone.py`, `rmodel.py` "None as null pointer").
    OptionNiche,
    /// Graph already encodes `Option<inner>` in one word. `none_word` is
    /// the None sentinel that lowering recorded (`rnone.py` null STR for
    /// `tyref_is_option_of_string_value`); never invented here. `some` is
    /// the payload conversion (STR construction for Option of string).
    OptionScalar {
        none_word: i64,
        some: Box<ResultConversion>,
    },
    /// Owned `Vec<T>` boxed as a GC list (`rlist.py`), for a graph whose
    /// calldescr result is a Ref.
    VecToGcList {
        elem: SliceElem,
    },
    /// Owned `Vec<T>` moved into a raw three-word header, for a graph whose
    /// calldescr result is an Int: `RustVecRepr` represents the vector by
    /// that header's address, and `ll_vec_free_*` releases it.
    VecHeader,
    /// Owned `String` moved into a raw three-word header, the word a
    /// `#[dont_look_inside]` trampoline returns (`helper_return_to_i64`).
    /// `jtransform.py` `handle_residual_call` reads a residual `String`
    /// result as that header, whichever entry published the callee.
    StringHeader,
    /// `Wtf8Buf` / `&str` / `&Wtf8` boxed as `STR`, and an owned `String`
    /// inside an `Option` or an rtyped shell.
    StringToStr {
        wtf8: bool,
        owned: bool,
    },
    /// `Arc<T>` as an opaque handle word. The adapter transfers the
    /// callee's strong ref with `Arc::into_raw`; the graph/cache owner
    /// holds identity and does not drop that ref. Do not clone (a second
    /// strong ref the cache never reclaims) and do not `from_raw` here.
    ArcHandle,
    /// `FrameBox` as the `PyFrame` it lowers to
    /// (`front::mir::frame_box`). `baseobjspace.py` `createframe` returns
    /// the frame itself; the adapter releases the host handle with
    /// `FrameBox::into_instance`.
    FrameInstance,
    /// Discriminant word of a fieldless enum (`TyShape::FieldlessEnum`).
    EnumToInt,
    /// Fat slice/`str`/`Wtf8` return: the data pointer is the result word;
    /// length is stored through the trailing `ret_len_slot` (`rvec.py`
    /// `ll_slice_len_slot_store`, `majit-macros` pair return).
    SliceOut {
        elem: SliceElem,
    },
    /// Fat `dyn Trait` return: data pointer is the result word; vtable /
    /// metadata is stored through `ret_len_slot` (`ll_dyn_meta_slot_store`).
    FatDynOut,
    /// Interned tagged enum shell, record, or tuple instance (`InstanceRepr` /
    /// `RecordRepr` / `TupleRepr` / `new_instance` / `newtuple`). `intern_owner`
    /// is the crate-stripped class spelling the codewriter interned
    /// (`option::Option<usize>`, `call::RecursionDepthGuard`,
    /// `Tuple<usize,*mut PyFrame>`). Layout (`cache_key`, field descrs) is
    /// filled at generate time from `canonical_layouts`.
    RtypedInstance {
        intern_owner: String,
        shape: RtypedShape,
    },
    ExceptionTransformed {
        ok: Box<ResultConversion>,
        /// Peeled Ok calldescr class: `'i'` → 0, `'r'` → null, `'f'` → 0.0,
        /// `'v'` → void.
        class: char,
    },
}

/// Shape of a [`ResultConversion::RtypedInstance`]. Nested payloads that
/// are themselves interned shells recurse as `RtypedInstance`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RtypedShape {
    Option {
        some: Box<ResultConversion>,
    },
    Result {
        ok: Box<ResultConversion>,
        err: Box<ResultConversion>,
    },
    Tuple {
        elems: Vec<ResultConversion>,
    },
    /// `RecordRepr` STRUCT: named / tuple-struct fields, no `__discriminant`.
    Record,
}

/// Ordered ABI-slot indices of GcRef arguments to pin across the call.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RootPlan {
    pub slots: Vec<usize>,
}

/// One source parameter together with how the reconstructed value is passed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedArg {
    pub conversion: ArgConversion,
    /// `Some(mutable)` when the source type is `&PyError` / `&mut PyError`.
    /// The residual word is the handle itself, so the adapter reconstructs
    /// `PyError` and passes a reference to that local.
    pub pyerror_ref: Option<bool>,
}

/// Word/f64 adapter plan whose formals match the calldescr ABI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdapterPlan {
    pub args: Vec<PlannedArg>,
    pub result: ResultConversion,
    pub roots: RootPlan,
    pub arg_abi: String,
    pub result_abi: char,
}

/// `calldescr_abi_for_path`: argument chars, `>`, result char (`w`/`f`/`v`).
pub fn parse_abi(abi: &str) -> Option<(&str, char)> {
    let (args, rest) = abi.split_once('>')?;
    let mut chars = rest.chars();
    let result = chars.next()?;
    if chars.next().is_some() {
        return None;
    }
    if !matches!(result, 'w' | 'f' | 'v') {
        return None;
    }
    if !args.chars().all(|c| matches!(c, 'w' | 'f')) {
        return None;
    }
    Some((args, result))
}

pub fn is_pyerror_adt(ty: &TyShape) -> bool {
    matches!(ty, TyShape::Adt { path, .. } if path == PYERROR_PATH)
}

fn is_nonnull_adt(ty: &TyShape) -> bool {
    matches!(ty,
        TyShape::Adt { path, args,
 .. }
            if path == NONNULL_PATH
                && args.len() == 1
                && !matches!(args.first(), Some(TyShape::Other)))
}

/// Charon names `Layout` at `core::alloc::layout::Layout`. rustc re-exports
/// `core::alloc::Layout` with private fields, so a Record adapter cannot
/// project `value.0` / `value.1`. Same class as [`is_nonnull_adt`]: a std
/// ADT that is not a GC `RecordRepr`.
fn is_layout_adt(ty: &TyShape) -> bool {
    matches!(ty, TyShape::Adt { path, .. } if path == LAYOUT_PATH || path == ALLOC_LAYOUT_PATH)
}

fn is_option_nonnull(ty: &TyShape) -> bool {
    match ty {
        TyShape::Adt { path, args, .. } if path == OPTION_PATH && args.len() == 1 => {
            is_nonnull_adt(&args[0])
        }
        _ => false,
    }
}

fn is_result_adt(ty: &TyShape) -> Option<(&TyShape, &TyShape)> {
    match ty {
        TyShape::Adt { path, args, .. } if path == RESULT_PATH && args.len() == 2 => {
            Some((&args[0], &args[1]))
        }
        _ => None,
    }
}

fn option_inner(ty: &TyShape) -> Option<&TyShape> {
    match ty {
        TyShape::Adt { path, args, .. } if path == OPTION_PATH && args.len() == 1 => args.first(),
        _ => None,
    }
}

fn is_arc_adt(ty: &TyShape) -> bool {
    matches!(ty, TyShape::Adt { path, args,
 .. } if path_leaf_eq(path, "Arc") && !args.is_empty())
}

fn is_str_ref(ty: &TyShape) -> bool {
    matches!(
        ty,
        TyShape::Ref {
            pointee,
            ..
        } if matches!(pointee.as_ref(), TyShape::Str) || is_wtf8_adt(pointee)
    )
}

/// Element of a GC list copy: a `PyObject` pointer word. A sized
/// `RawPtr` of another ADT is a different pointer type.
fn is_gc_tuple_elem(ty: &TyShape) -> bool {
    match ty {
        TyShape::RawPtr {
            sized: true,
            pointee,
            ..
        }
        | TyShape::Ref {
            sized: true,
            pointee,
            ..
        } => matches!(
            pointee.as_ref(),
            TyShape::Adt { path, .. } if adt_leaf(path) == "PyObject"
        ),
        TyShape::Adt { path, .. } if adt_leaf(path) == "PyObject" => true,
        t if is_nonnull_adt(t) => match t {
            TyShape::Adt { args, .. } => args.first().is_some_and(is_gc_tuple_elem),
            _ => false,
        },
        _ => false,
    }
}

/// Pointer-niche Option payload: None is a null word.
fn is_option_niche_payload(ty: &TyShape) -> bool {
    match ty {
        TyShape::RawPtr { sized: true, .. } => true,
        TyShape::Ref { sized: true, .. } => true,
        t if is_nonnull_adt(t) || is_pyerror_adt(t) || is_gc_object_adt(t) => true,
        _ => false,
    }
}

/// `Option` argument the graph carries as its nullable payload pointer.
/// rustc has no niche in `*mut T`, so the host `Option<*mut T>` is a tag
/// plus the payload, and the adapter rebuilds it from the pointer word.
/// Which payloads the graph carries that way is
/// `option_of_thin_raw_ptr_spelling`'s answer: a scalar, `c_void` or
/// pointer pointee keeps the tag, and a pointee without a spelling is not
/// known to be thin. `history.py` `getkind` paints a `Ptr` to a gc
/// container as `"ref"` and one to a raw container as `"int"`. A sized
/// `Ref` is the pointer word only when `is_gc_object_ptr` holds.
fn is_option_pointer_word(ty: &TyShape) -> bool {
    match option_inner(ty) {
        Some(TyShape::RawPtr { sized: true, .. }) => intern_owner_of(ty)
            .is_some_and(|owner| crate::front::result_exc::option_of_thin_raw_ptr_spelling(&owner)),
        Some(inner @ TyShape::Ref { sized: true, .. }) => is_gc_object_ptr(inner),
        _ => false,
    }
}

/// Option of an rstr `STR` value (`tyref_is_option_of_string_value`).
/// None is the null STR (`StringRepr.convert_const(None)` / `rnone.py`).
fn is_option_str_payload(ty: &TyShape) -> bool {
    is_string_adt(ty) || is_wtf8buf_adt(ty) || is_str_ref(ty)
}

/// Option of a tuple/array/slice/vec/struct. Not a one-word scalar.
fn is_option_aggregate_payload(ty: &TyShape) -> bool {
    match ty {
        TyShape::Tuple { .. } | TyShape::Array { .. } | TyShape::Slice { .. } => true,
        t if vec_elem(t).is_some() => true,
        TyShape::Adt { .. }
            if !is_string_adt(ty)
                && !is_wtf8buf_adt(ty)
                && !is_nonnull_adt(ty)
                && !is_pyerror_adt(ty)
                && !is_gc_object_adt(ty)
                && !is_arc_adt(ty) =>
        {
            true
        }
        _ => false,
    }
}

/// Crate-stripped intern owner (`Bookkeeper::intern_class_key`).
/// Outer Option/Result use `option::Option` / `result::Result`; type
/// arguments use the TypeDecl leaf (`Option`, `DictKeyError`, `PyObject`)
/// and spell nested tuples as Rust `(A,B)` (the interned Option/Result
/// payload), not `Tuple<A,B>` (the standalone STRUCT intern).
pub fn intern_owner_of(ty: &TyShape) -> Option<String> {
    if let Some(inner) = option_inner(ty) {
        return Some(format!("option::Option<{}>", intern_arg_spelling(inner)?));
    }
    if let Some((ok, err)) = is_result_adt(ty) {
        return Some(format!(
            "result::Result<{},{}>",
            intern_arg_spelling(ok)?,
            intern_arg_spelling(err)?
        ));
    }
    if let TyShape::Tuple { elems } = ty {
        let parts: Option<Vec<String>> = elems.iter().map(intern_tuple_elem_spelling).collect();
        return Some(format!("Tuple<{}>", parts?.join(",")));
    }
    if is_record_adt(ty) {
        return intern_record_spelling(ty);
    }
    None
}

fn intern_tuple_elem_spelling(ty: &TyShape) -> Option<String> {
    if matches!(ty, TyShape::Tuple { .. }) {
        intern_owner_of(ty)
    } else {
        intern_arg_spelling(ty)
    }
}

fn intern_record_spelling(ty: &TyShape) -> Option<String> {
    let TyShape::Adt { path, args, .. } = ty else {
        return None;
    };
    let head = crate_stripped_class_key(path);
    if args.is_empty() {
        Some(head)
    } else {
        let parts: Option<Vec<String>> = args.iter().map(intern_arg_spelling).collect();
        Some(format!("{head}<{}>", parts?.join(",")))
    }
}

/// `Bookkeeper::intern_class_key` crate-strip: drop the cargo crate head.
fn crate_stripped_class_key(path: &str) -> String {
    const CRATE_HEADS: &[&str] = &[
        "pyre_interpreter",
        "pyre_object",
        "majit_rlib",
        "pyre_module",
        "pyre_jit",
        "core",
        "alloc",
        "std",
    ];
    let mut segs = path.split("::").filter(|s| !s.is_empty());
    let Some(head) = segs.next() else {
        return path.to_string();
    };
    if !CRATE_HEADS.contains(&head) {
        return path.to_string();
    }
    let rest: Vec<&str> = segs.collect();
    if rest.is_empty() {
        head.to_string()
    } else {
        rest.join("::")
    }
}

fn is_owned_heap_adt(ty: &TyShape) -> bool {
    match ty {
        TyShape::Adt { path, .. } => matches!(
            adt_leaf(path),
            "Box"
                | "Vec"
                | "String"
                | "Arc"
                | "Rc"
                | "Mutex"
                | "RwLock"
                | "RefCell"
                | "Cell"
                | "UnsafeCell"
        ),
        _ => false,
    }
}

/// Record/struct ADT that `RecordRepr` mallocs. Option/Result/list/STR/Arc
/// have their own conversions; a `Box`/`Mutex` return is not a GC shell.
pub(crate) fn is_record_adt(ty: &TyShape) -> bool {
    match ty {
        TyShape::Adt { path, .. }
            if path != OPTION_PATH
                && path != RESULT_PATH
                && !is_nonnull_adt(ty)
                && !is_pyerror_adt(ty)
                && !is_arc_adt(ty)
                && !is_string_adt(ty)
                && !is_wtf8buf_adt(ty)
                && !is_wtf8_adt(ty)
                && vec_elem(ty).is_none()
                && !is_gc_object_adt(ty)
                && !is_owned_heap_adt(ty)
                && !is_closure_adt(ty)
                && !is_layout_adt(ty) =>
        {
            true
        }
        _ => false,
    }
}

/// Record leaves whose destructor the adapter would `ManuallyDrop`.
///
/// `emit_place_drop` lowers `RootScope` to `root_scope_close_word` of the
/// native save-point word. User `Drop` is `lower_drop_as_glue_call`
/// (`Drop::drop` / `drop_in_place`); `look_inside_graph` refuses
/// `unlowered-user-drop`. `RecursionDepthGuard` writes `recursion_state_set`,
/// the arrays call `dealloc_typed_items_block`, `EvalActivationGuard` calls
/// `note_eval_activation_exit`. Residual callers receive a GC `RecordRepr`
/// shell; those destructor graphs exist as their own jitcodes (`nested-fn`)
/// and do not run against that shell. `RootedItems` / `RootedSlotStore` have
/// no `Drop` impl; they own a `RootScope` field whose close is the native
/// word, not a pop from the shell.
fn drop_unowned_record_leaf(leaf: &str) -> bool {
    matches!(
        leaf,
        "RecursionDepthGuard"
            | "EvalActivationGuard"
            | "IntArray"
            | "BytesArray"
            | "FloatArray"
            | "UnicodeArray"
            | "RootScope"
            | "RootedItems"
            | "RootedSlotStore"
    )
}

/// True when a record result would be boxed with `ManuallyDrop` while no
/// translated caller drops the returned shell. [`plan_adapter`] rejects
/// these as `ret-shape` / `rtyped-drop-unowned`.
pub fn record_result_is_drop_unowned(ty: &TyShape) -> bool {
    match ty {
        TyShape::Adt { path, .. } if is_record_adt(ty) => drop_unowned_record_leaf(adt_leaf(path)),
        _ => false,
    }
}

/// The host handle a lowered graph holds as the `PyFrame` pointer.
pub(crate) fn is_frame_box_adt(ty: &TyShape) -> bool {
    matches!(ty, TyShape::Adt { path, .. } if is_frame_box_path(path))
}

/// Record argument whose native `Drop` would free storage the GC shell still
/// names (`PyFrame::free_owned_contents`, the drop-unowned result leaves).
fn record_arg_is_drop(ty: &TyShape) -> bool {
    match ty {
        TyShape::Adt { path, .. } => {
            let leaf = adt_leaf(path);
            drop_unowned_record_leaf(leaf) || matches!(leaf, "PyFrame" | "FrameBox")
        }
        _ => false,
    }
}

/// Payload that can be rebuilt by copying FieldDescr bits into a `Copy` native
/// value. A `&T` / `&mut T` would reinterpret the shell layout as the native
/// type; owned heap / Drop records would alias storage the collector owns.
fn arg_payload_rebuildable(ty: &TyShape) -> bool {
    if is_unit(ty) || is_scalar_int_ty(ty) || matches!(ty, TyShape::Float { bits: 64 }) {
        return true;
    }
    if matches!(ty, TyShape::RawPtr { sized: true, .. }) {
        return true;
    }
    if is_nonnull_adt(ty) || is_option_nonnull(ty) {
        return true;
    }
    if matches!(ty, TyShape::Ref { .. }) {
        return false;
    }
    if is_owned_heap_adt(ty)
        || is_string_adt(ty)
        || is_wtf8buf_adt(ty)
        || is_arc_adt(ty)
        || is_pyerror_adt(ty)
        || is_wtf8_adt(ty)
        || is_closure_adt(ty)
    {
        return false;
    }
    if is_record_adt(ty) {
        return !record_arg_is_drop(ty);
    }
    if let Some(inner) = option_inner(ty) {
        return arg_payload_rebuildable(inner);
    }
    if let Some((ok, err)) = is_result_adt(ty) {
        return arg_payload_rebuildable(ok) && arg_payload_rebuildable(err);
    }
    if let TyShape::Tuple { elems } = ty {
        return !elems.is_empty() && elems.iter().all(arg_payload_rebuildable);
    }
    false
}

fn rtyped_arg_instance(ty: &TyShape, shape: RtypedShape) -> Result<ArgConversion, &'static str> {
    let intern_owner = intern_owner_of(ty).ok_or("arg-adt")?;
    let rust_path = rust_ty_path(ty).ok_or("arg-adt")?;
    if ptr_elem_unspelled(&rust_path) {
        return Err("arg-adt");
    }
    Ok(ArgConversion::RtypedInstance {
        intern_owner,
        shape,
        rust_path,
    })
}

/// Fieldless Copy enum as `'i'`, or a Copy rtyped shell as `'r'`.
fn classify_aggregate_arg(
    ty: &TyShape,
    class: Option<char>,
    is_copy: bool,
) -> Result<ArgConversion, &'static str> {
    if matches!(class, Some('i')) && is_record_adt(ty) && !is_tagged_enum_adt(ty) {
        if is_copy {
            return Ok(ArgConversion::EnumFromInt);
        }
        return Err(arg_shape_of(ty, class, false));
    }
    if matches!(class, Some('r')) {
        if let Some(conv) = try_rtyped_arg(ty, is_copy) {
            return conv;
        }
    }
    Err(arg_shape_of(ty, class, false))
}

/// Generic `RecordRepr` whose type args are shell-rebuildable. Native Drop
/// of the rebuilt value runs on the storage box (`gc_alloc_storage_box`),
/// not on the shell. Leaf `!Copy` records (`NumberStringParser`: borrowed
/// `&str`) stay `arg-record-by-value`.
fn record_shell_rebuildable(ty: &TyShape) -> bool {
    if ty_has_fat_native_layout(ty) {
        return false;
    }
    match ty {
        TyShape::Adt { args, .. } if !args.is_empty() => args.iter().all(arg_payload_rebuildable),
        _ => false,
    }
}

fn try_rtyped_arg(ty: &TyShape, is_copy: bool) -> Option<Result<ArgConversion, &'static str>> {
    // `rtyped_rebuild_copy` / nested payload loads need T: Copy, including a
    // Result Err. A non-Copy Result (non-Copy Err included) stays
    // `arg-enum-by-value` so the adapter does not bit-copy the Err.
    if record_arg_is_drop(ty) {
        return None;
    }
    if !is_copy {
        if is_record_adt(ty) && record_shell_rebuildable(ty) {
            return Some(rtyped_arg_instance(ty, RtypedShape::Record));
        }
        return None;
    }
    if let Some(inner) = option_inner(ty) {
        if !arg_payload_rebuildable(inner) {
            return None;
        }
        let some = classify_rtyped_payload(inner).ok()?;
        if !is_rtyped_payload(&some) || (matches!(some, ResultConversion::Void) && !is_unit(inner))
        {
            return None;
        }
        return Some(rtyped_arg_instance(
            ty,
            RtypedShape::Option {
                some: Box::new(some),
            },
        ));
    }
    if let Some((ok, err)) = is_result_adt(ty) {
        if !arg_payload_rebuildable(ok) || !arg_payload_rebuildable(err) {
            return None;
        }
        let ok_conv = classify_rtyped_payload(ok).ok()?;
        let err_conv = classify_rtyped_payload(err).ok()?;
        if !is_rtyped_payload(&ok_conv) || !is_rtyped_payload(&err_conv) {
            return None;
        }
        return Some(rtyped_arg_instance(
            ty,
            RtypedShape::Result {
                ok: Box::new(ok_conv),
                err: Box::new(err_conv),
            },
        ));
    }
    if let TyShape::Tuple { elems } = ty {
        if elems.is_empty() || !elems.iter().all(arg_payload_rebuildable) {
            return None;
        }
        let mut convs = Vec::with_capacity(elems.len());
        for elem in elems {
            let conv = classify_rtyped_payload(elem).ok()?;
            if !is_rtyped_payload(&conv) {
                return None;
            }
            convs.push(conv);
        }
        return Some(rtyped_arg_instance(ty, RtypedShape::Tuple { elems: convs }));
    }
    if is_record_adt(ty) {
        return Some(rtyped_arg_instance(ty, RtypedShape::Record));
    }
    None
}

/// Rust name of a [`TyShape::Int`]. `usize`/`isize` are named by the
/// declaration, not by the width they have on the artefact's target.
fn int_spelling(signed: bool, bits: u32, pointer_sized: bool) -> Option<&'static str> {
    Some(match (signed, pointer_sized, bits) {
        (true, true, _) => "isize",
        (false, true, _) => "usize",
        (true, false, 8) => "i8",
        (false, false, 8) => "u8",
        (true, false, 16) => "i16",
        (false, false, 16) => "u16",
        (true, false, 32) => "i32",
        (false, false, 32) => "u32",
        (true, false, 64) => "i64",
        (false, false, 64) => "u64",
        _ => return None,
    })
}

fn intern_arg_spelling(ty: &TyShape) -> Option<String> {
    match ty {
        TyShape::Unit => Some("()".to_string()),
        TyShape::Bool => Some("bool".to_string()),
        TyShape::Char => Some("char".to_string()),
        TyShape::Str => Some("str".to_string()),
        TyShape::Int {
            signed,
            bits,
            pointer_sized,
        } => int_spelling(*signed, *bits, *pointer_sized).map(str::to_string),
        TyShape::Float { bits: 64 } => Some("f64".to_string()),
        TyShape::Float { bits: 32 } => Some("f32".to_string()),
        TyShape::RawPtr {
            mutable,
            sized: true,
            pointee,
        } => intern_ptr_spelling(if *mutable { "*mut " } else { "*const " }, pointee),
        TyShape::Ref {
            mutable,
            sized: true,
            pointee,
        } => intern_ptr_spelling(if *mutable { "&mut " } else { "&" }, pointee),
        TyShape::Tuple { elems } => intern_paren_tuple_spelling(elems),
        TyShape::Adt { path, args, .. } if path == OPTION_PATH && args.len() == 1 => {
            Some(format!("Option<{}>", intern_arg_spelling(&args[0])?))
        }
        TyShape::Adt { path, args, .. } if path == RESULT_PATH && args.len() == 2 => Some(format!(
            "Result<{},{}>",
            intern_arg_spelling(&args[0])?,
            intern_arg_spelling(&args[1])?
        )),
        TyShape::Adt { path, args, .. } => {
            let head = adt_leaf(path);
            if args.is_empty() {
                Some(head.to_string())
            } else {
                let parts: Option<Vec<String>> = args.iter().map(intern_arg_spelling).collect();
                Some(format!("{head}<{}>", parts?.join(",")))
            }
        }
        _ => None,
    }
}

/// Option/Result type-argument spelling of a Rust tuple (`(A,B)`), matching
/// interned class keys such as `option::Option<(*mut PyObject,*mut PyObject)>`.
fn intern_paren_tuple_spelling(elems: &[TyShape]) -> Option<String> {
    let parts: Option<Vec<String>> = elems.iter().map(intern_arg_spelling).collect();
    let parts = parts?;
    if parts.len() == 1 {
        Some(format!("({},)", parts[0]))
    } else {
        Some(format!("({})", parts.join(",")))
    }
}

/// `prefix` is the declared pointer spelling, the one
/// `pointer_wrapper_spelling_prefixes` gives the same type in an interned
/// class key.
fn intern_ptr_spelling(prefix: &str, pointee: &TyShape) -> Option<String> {
    match pointee {
        TyShape::Adt { path, args, .. } if args.is_empty() => {
            Some(format!("{prefix}{}", adt_leaf(path)))
        }
        other => Some(format!("{prefix}{}", intern_arg_spelling(other)?)),
    }
}

/// Charon-qualified Rust spelling of `ty` for a `rtyped_rebuild_copy::<T>`
/// turbofish. Lifetimes are erased in [`TyShape`]; a type that still cannot
/// be named (unsized, `Other`) is `None` and classify rejects as `arg-adt`.
fn rust_ty_path(ty: &TyShape) -> Option<String> {
    match ty {
        TyShape::RawPtr {
            mutable,
            sized: true,
            pointee,
        } => {
            let kw = if *mutable { "mut" } else { "const" };
            Some(format!("*{kw} {}", rust_ty_path(pointee)?))
        }
        TyShape::Ref {
            mutable,
            sized: true,
            pointee,
        } => {
            if *mutable {
                Some(format!("&mut {}", rust_ty_path(pointee)?))
            } else {
                Some(format!("&{}", rust_ty_path(pointee)?))
            }
        }
        TyShape::Tuple { elems } => {
            let parts: Option<Vec<String>> = elems.iter().map(rust_ty_path).collect();
            let parts = parts?;
            if parts.len() == 1 {
                Some(format!("({},)", parts[0]))
            } else {
                Some(format!("({})", parts.join(",")))
            }
        }
        TyShape::Adt { path, args, .. } if args.is_empty() => Some(path.clone()),
        TyShape::Adt { path, args, .. } => {
            let parts: Option<Vec<String>> = args.iter().map(rust_ty_path).collect();
            Some(format!("{path}<{}>", parts?.join(",")))
        }
        other => intern_arg_spelling(other),
    }
}

/// Production fills [`SymbolicTargetDecl::inputs_copy`] from Charon `Copy`
/// impls. Unit tests that leave it empty fall back to a structural check
/// that treats unknown ADTs as not Copy.
fn param_is_copy(decl: &SymbolicTargetDecl, i: usize, ty: &TyShape) -> bool {
    decl.inputs_copy
        .get(i)
        .copied()
        .unwrap_or_else(|| ty_is_copy_structural(ty))
}

fn ty_is_copy_structural(ty: &TyShape) -> bool {
    match ty {
        TyShape::Unit | TyShape::Bool | TyShape::Char => true,
        TyShape::Int { .. } | TyShape::Float { .. } | TyShape::FnPtr => true,
        TyShape::RawPtr { .. } => true,
        TyShape::Ref { mutable: false, .. } => true,
        TyShape::BorrowedScalarAdt { mutable: false, .. } => true,
        TyShape::Ref { mutable: true, .. } | TyShape::BorrowedScalarAdt { mutable: true, .. } => {
            false
        }
        TyShape::Tuple { elems } => !elems.is_empty() && elems.iter().all(ty_is_copy_structural),
        TyShape::Adt { path, args, .. } if path == OPTION_PATH || path == RESULT_PATH => {
            !args.is_empty() && args.iter().all(ty_is_copy_structural)
        }
        TyShape::Adt { .. }
        | TyShape::Str
        | TyShape::Slice { .. }
        | TyShape::Array { .. }
        | TyShape::Dyn
        | TyShape::TypeVar { .. }
        | TyShape::FieldlessEnum { .. }
        | TyShape::Other => false,
    }
}

fn is_rtyped_payload(result: &ResultConversion) -> bool {
    matches!(
        result,
        ResultConversion::Void
            | ResultConversion::Word
            | ResultConversion::FnPtr
            | ResultConversion::F64
            | ResultConversion::GcRef
            | ResultConversion::OptionNiche
            | ResultConversion::OptionScalar { .. }
            | ResultConversion::StringToStr { .. }
            | ResultConversion::RtypedInstance { .. }
    )
}

fn rtyped_instance(ty: &TyShape, shape: RtypedShape) -> Result<ResultConversion, &'static str> {
    let intern_owner = intern_owner_of(ty).ok_or("ret-shape")?;
    Ok(ResultConversion::RtypedInstance {
        intern_owner,
        shape,
    })
}

/// Payload of an interned Option/Result/tuple. Uses the payload's own
/// representation, not the outer calldescr class (the shell is a GCREF).
fn classify_rtyped_payload(ty: &TyShape) -> Result<ResultConversion, &'static str> {
    // `ResultConversion::FrameInstance` hands a frame back only as the whole
    // result. No shell field carries one.
    if is_frame_box_adt(ty) {
        return Err("ret-shape");
    }
    if let Some(inner) = option_inner(ty) {
        if is_option_niche_payload(inner) {
            return Ok(ResultConversion::OptionNiche);
        }
        if is_option_str_payload(inner) {
            let some = classify_rtyped_payload(inner)?;
            return Ok(ResultConversion::OptionScalar {
                none_word: 0,
                some: Box::new(some),
            });
        }
        let some = classify_rtyped_payload(inner)?;
        if !is_rtyped_payload(&some) || (matches!(some, ResultConversion::Void) && !is_unit(inner))
        {
            return Err("ret-shape");
        }
        return rtyped_instance(
            ty,
            RtypedShape::Option {
                some: Box::new(some),
            },
        );
    }
    if let Some((ok, err)) = is_result_adt(ty) {
        let ok = classify_rtyped_payload(ok)?;
        let err = classify_rtyped_payload(err)?;
        if !is_rtyped_payload(&ok) || !is_rtyped_payload(&err) {
            return Err("ret-shape");
        }
        return rtyped_instance(
            ty,
            RtypedShape::Result {
                ok: Box::new(ok),
                err: Box::new(err),
            },
        );
    }
    if let TyShape::Tuple { elems } = ty {
        if elems.is_empty() {
            return Err("ret-shape");
        }
        let mut convs = Vec::with_capacity(elems.len());
        for elem in elems {
            // A graph reads a `String` item, or the `Some` of an
            // `Option<String>` item, as the native header
            // (`positional_item_value_type`), so the shell cannot hold a
            // converted `STR` there.
            if is_string_adt(option_inner(elem).unwrap_or(elem)) {
                return Err("ret-shape");
            }
            let conv = classify_rtyped_payload(elem)?;
            if !is_rtyped_payload(&conv) {
                return Err("ret-shape");
            }
            convs.push(conv);
        }
        return rtyped_instance(ty, RtypedShape::Tuple { elems: convs });
    }
    if is_unit(ty) {
        return Ok(ResultConversion::Void);
    }
    if matches!(ty, TyShape::Float { bits: 64 }) {
        return Ok(ResultConversion::F64);
    }
    if is_scalar_int_ty(ty) {
        return Ok(ResultConversion::Word);
    }
    if matches!(
        ty,
        TyShape::RawPtr { sized: true, .. } | TyShape::Ref { sized: true, .. }
    ) {
        return Ok(ResultConversion::GcRef);
    }
    if is_nonnull_adt(ty) {
        return Ok(ResultConversion::GcRef);
    }
    if is_pyerror_adt(ty) {
        return Ok(ResultConversion::Word);
    }
    if is_string_adt(ty) {
        return Ok(ResultConversion::StringToStr {
            wtf8: false,
            owned: true,
        });
    }
    if is_wtf8buf_adt(ty) {
        return Ok(ResultConversion::StringToStr {
            wtf8: true,
            owned: true,
        });
    }
    if is_str_ref(ty) {
        let wtf8 = match ty {
            TyShape::Ref { pointee, .. } => is_wtf8_adt(pointee),
            _ => false,
        };
        return Ok(ResultConversion::StringToStr { wtf8, owned: false });
    }
    if matches!(ty, TyShape::Adt { args, .. } if args.is_empty())
        && !is_gc_object_adt(ty)
        && !is_arc_adt(ty)
        && !is_string_adt(ty)
        && !is_wtf8buf_adt(ty)
    {
        return Ok(ResultConversion::Void);
    }
    Err("ret-shape")
}

/// Word-sized calldescr class. `'i'` is what an unlowered `Vec`/`String`
/// graph records (`getkind` of the native owner): its callers read the word
/// as the address of the native header. A `Vec` under `'i'` is moved into
/// that raw header ([`ResultConversion::VecHeader`]), and a `String` under
/// any class ([`ResultConversion::StringHeader`]); [`gc_result_class`]
/// admits no GC list/STR/`TUPLE` (`rlist.py` / `rstr.py` / `rtuple.py`) for
/// `'i'`.
fn is_word_result_class(class: char) -> bool {
    matches!(class, 'i' | 'r' | 'S')
}

fn result_allocates_gc_object(result: &ResultConversion) -> bool {
    match result {
        ResultConversion::VecToGcList { .. }
        | ResultConversion::StringToStr { .. }
        | ResultConversion::RtypedInstance { .. } => true,
        ResultConversion::OptionScalar { some, .. } => result_allocates_gc_object(some),
        ResultConversion::ExceptionTransformed { ok, .. } => result_allocates_gc_object(ok),
        _ => false,
    }
}

/// The class of the register that receives `result`. A GC object goes to a
/// Ref register only: `getkind` of a GC pointer is `'ref'`, and an int
/// register is neither forwarded nor kept alive by a collection.
fn gc_result_class(
    result: &ResultConversion,
    lowered: Option<&LoweredSignature>,
    inferred: char,
) -> Result<char, &'static str> {
    let gc = result_allocates_gc_object(result);
    match lowered.map(|signature| signature.result) {
        Some('r') => Ok('r'),
        Some(_) if gc => Err("ret-shape"),
        Some(class) => Ok(class),
        None if gc => Ok('r'),
        None => Ok(inferred),
    }
}

fn peeled_result_ty(ty: &TyShape) -> &TyShape {
    match is_result_adt(ty) {
        Some((ok, err)) if is_pyerror_adt(err) => ok,
        _ => ty,
    }
}

/// Whether the residual entry of a callee returning `output` stores the
/// length (or vtable) word through the caller's `ret_len_slot`. The other
/// two-word results have no conversion ([`plan_adapter`] refuses them), so
/// no residual entry writes the slot.
pub fn residual_result_stores_ret_len(output: &TyShape) -> bool {
    fat_pair_result(peeled_result_ty(output)).is_ok()
}

/// GC list/tuple/STR constructors live in `pyre_object`.
pub fn result_needs_gc_ctor(result: &ResultConversion) -> bool {
    match result {
        ResultConversion::VecToGcList { .. }
        | ResultConversion::StringToStr { .. }
        | ResultConversion::RtypedInstance { .. } => true,
        ResultConversion::OptionScalar { some, .. } => result_needs_gc_ctor(some),
        ResultConversion::ExceptionTransformed { ok, .. } => result_needs_gc_ctor(ok),
        _ => false,
    }
}

/// `JitWordRet for PyError` is interpreter-only.
pub fn result_needs_pyerror_word(result: &ResultConversion, output: &TyShape) -> bool {
    fn has_niche(result: &ResultConversion) -> bool {
        match result {
            ResultConversion::OptionNiche => true,
            ResultConversion::OptionScalar { some, .. } => has_niche(some),
            ResultConversion::RtypedInstance { shape, .. } => match shape {
                RtypedShape::Option { some } => has_niche(some),
                RtypedShape::Result { ok, err } => has_niche(ok) || has_niche(err),
                RtypedShape::Tuple { elems } => elems.iter().any(has_niche),
                RtypedShape::Record => false,
            },
            ResultConversion::ExceptionTransformed { ok, .. } => has_niche(ok),
            _ => false,
        }
    }
    if !has_niche(result) {
        return false;
    }
    option_inner(peeled_result_ty(output)).is_some_and(is_pyerror_adt)
}

/// How a non-PyError `Result` Err is lowered: interned `Result<T,E>::Ok`/`Err`
/// class (`exceptiontransform.py` does not peel these graphs;
/// `result_exc::tyref_is_result_of_carrier` is PyError-only), a scalar hole,
/// or a unit marker whose exception is already in the rpyexc cell.
/// `From<E> for PyError` is only `BytecodeCorruption`; none of these Err
/// types have a conversion the callee graph contains.
fn result_err_reject_detail(err: &TyShape) -> &'static str {
    if is_unit(err) {
        "result-err-unit"
    } else if is_scalar_int_ty(err) {
        "result-err-scalar"
    } else if is_string_adt(err) || is_wtf8buf_adt(err) || is_str_ref(err) {
        "result-err-string"
    } else if is_gc_tuple_elem(err) {
        "result-err-object"
    } else if is_dict_key_error_adt(err) {
        "result-err-unit-marker"
    } else if matches!(err, TyShape::Adt { .. }) {
        "result-err-tagged"
    } else {
        "result-err-not-pyerror"
    }
}

fn is_dict_key_error_adt(ty: &TyShape) -> bool {
    matches!(ty, TyShape::Adt { path, args,
 .. } if path_leaf_eq(path, "DictKeyError") && args.is_empty())
}

/// Sub-reason when [`plan_adapter`] returns `ret-shape`.
pub fn result_reject_detail(ty: &TyShape) -> &'static str {
    match is_result_adt(ty) {
        Some((_, err)) if !is_pyerror_adt(err) => return result_err_reject_detail(err),
        Some(_) | None => {}
    }
    let inner = peeled_result_ty(ty);
    if let Some(payload) = option_inner(inner) {
        if is_option_aggregate_payload(payload) {
            "option-aggregate"
        } else {
            "option-not-one-word"
        }
    } else if vec_elem(inner).is_some_and(is_gc_tuple_elem) {
        "vec-not-ref"
    } else if vec_elem(inner).is_some() {
        "vec-non-object"
    } else if matches!(inner, TyShape::Tuple { elems } if !elems.is_empty() && elems.iter().all(is_gc_tuple_elem))
    {
        "tuple-not-ref"
    } else if matches!(inner, TyShape::Tuple { .. }) {
        "tuple-not-gc"
    } else if is_arc_adt(inner) {
        "arc-not-handle"
    } else if is_string_adt(inner) || is_wtf8buf_adt(inner) || is_str_ref(inner) {
        "string-not-str"
    } else if is_scalar_int_ty(inner) {
        "int-as-ref"
    } else if record_result_is_drop_unowned(inner) {
        "rtyped-drop-unowned"
    } else {
        "aggregate"
    }
}

/// Sub-reason when [`plan_adapter`] returns `arity`.
pub fn arity_reject_detail(target: &SymbolicFnaddrTarget) -> &'static str {
    let Some(decl) = target.decl.as_ref() else {
        return "source-vs-abi";
    };
    let source_params = target
        .lowered
        .as_ref()
        .and_then(|signature| signature.source_params.as_deref());
    if source_params == Some(&[]) && !decl.inputs.is_empty() {
        return "reconstructed";
    }
    if target.identity.synthetic.is_some() {
        return "reconstructed";
    }
    "source-vs-abi"
}

/// Sub-reason when [`plan_adapter`] returns `arg-shape`. First failing
/// source parameter, then a flattened-ABI mismatch after a successful
/// per-param classify.
pub fn arg_reject_detail(target: &SymbolicFnaddrTarget) -> &'static str {
    match plan_args_for_target(target) {
        Err(detail) if detail.starts_with("arg-") => detail,
        Err(_) => "arg-shape",
        Ok(_) => "arg-abi-mismatch",
    }
}

fn plan_args_for_target(target: &SymbolicFnaddrTarget) -> Result<Vec<PlannedArg>, &'static str> {
    let decl = target.decl.as_ref().ok_or("no-decl")?;
    let lowered = target.lowered.as_ref();
    let source_params = lowered.and_then(|signature| signature.source_params.as_deref());
    let collecting = target.exception_transformed
        || lowered
            .map(|signature| signature.exception_transformed)
            .unwrap_or(false);
    let lowered_classes = lowered.map(|signature| signature.args.as_slice());
    plan_args(decl, source_params, lowered_classes, collecting)
}

fn is_closure_adt(ty: &TyShape) -> bool {
    match ty {
        TyShape::Adt { path, .. } => {
            is_closure_spelling(path)
                || path.contains("ops::function::Fn")
                || matches!(adt_leaf(path), "Fn" | "FnMut" | "FnOnce")
        }
        TyShape::Ref { pointee, .. } | TyShape::RawPtr { pointee, .. } => is_closure_adt(pointee),
        _ => false,
    }
}

fn is_tagged_enum_adt(ty: &TyShape) -> bool {
    option_inner(ty).is_some() || is_result_adt(ty).is_some()
}

/// Precise `arg-*` class of a source parameter the adapter cannot convert.
fn arg_shape_of(ty: &TyShape, class: Option<char>, fat: bool) -> &'static str {
    if fat {
        if matches!(class, Some('f') | Some('L')) {
            return "arg-fat-float";
        }
        match ty {
            TyShape::Ref {
                pointee,
                sized: false,
                ..
            }
            | TyShape::RawPtr {
                pointee,
                sized: false,
                ..
            } => match pointee.as_ref() {
                TyShape::Slice { elem } if is_gc_slice_elem(elem) => "arg-gc-raw-slice",
                TyShape::Other => "arg-dyn",
                t if is_closure_adt(t) => "arg-closure",
                _ => "arg-fat",
            },
            _ => "arg-fat",
        }
    } else if matches!(class, Some('f') | Some('L')) && !matches!(ty, TyShape::Float { bits: 64 }) {
        "arg-float-class"
    } else if is_closure_adt(ty) {
        "arg-closure"
    } else if is_tagged_enum_adt(ty) {
        "arg-enum-by-value"
    } else {
        match ty {
            TyShape::Float { bits: 64 } => "arg-float-as-word",
            TyShape::Float { .. } => "arg-float",
            TyShape::Bool | TyShape::Char | TyShape::Int { bits: 1..=64, .. } | TyShape::FnPtr
                if matches!(class, Some('r')) =>
            {
                "arg-int-as-ref"
            }
            TyShape::Int { bits, .. } if *bits > 64 => "arg-wide-int",
            TyShape::Tuple { .. } => "arg-tuple",
            TyShape::Array { .. } => "arg-array",
            TyShape::Slice { .. } => "arg-slice",
            TyShape::Str => "arg-str-by-value",
            TyShape::Dyn => "arg-dyn",
            TyShape::Other | TyShape::TypeVar { .. } => "arg-other",
            TyShape::Ref {
                mutable: true,
                sized: false,
                pointee,
                ..
            } => {
                if matches!(pointee.as_ref(), TyShape::Str) || is_wtf8_adt(pointee) {
                    "arg-mut-str"
                } else if matches!(pointee.as_ref(), TyShape::Slice { .. }) {
                    "arg-mut-slice"
                } else if matches!(pointee.as_ref(), TyShape::Other) {
                    "arg-dyn"
                } else {
                    "arg-mut-unsized"
                }
            }
            TyShape::Ref {
                sized: false,
                pointee,
                ..
            }
            | TyShape::RawPtr {
                sized: false,
                pointee,
                ..
            } => {
                if matches!(pointee.as_ref(), TyShape::Other) {
                    "arg-dyn"
                } else if is_closure_adt(pointee) {
                    "arg-closure"
                } else {
                    "arg-unsized"
                }
            }
            TyShape::Ref {
                mutable,
                sized: true,
                pointee,
                ..
            } => arg_ref_shape(pointee, *mutable),
            t if is_arc_adt(t) => "arg-arc",
            t if is_wtf8_adt(t) => "arg-wtf8",
            t if is_pyerror_adt(t) => "arg-pyerror",
            t if record_arg_is_drop(t) => "arg-record-drop",
            t if is_record_adt(t) && matches!(class, Some('i')) => "arg-enum-by-value",
            t if is_record_adt(t) => "arg-record-by-value",
            t if is_owned_heap_adt(t) => "arg-owned-heap",
            TyShape::Adt { .. } => "arg-adt",
            _ => "arg-shape",
        }
    }
}

fn arg_ref_shape(pointee: &TyShape, mutable: bool) -> &'static str {
    if is_pyerror_adt(pointee) {
        "arg-pyerror-ref"
    } else if is_closure_adt(pointee) {
        "arg-closure"
    } else if is_tagged_enum_adt(pointee) {
        if mutable {
            "arg-mut-ref-enum"
        } else {
            "arg-ref-to-enum"
        }
    } else if is_record_adt(pointee) {
        if mutable {
            "arg-mut-ref-to-record"
        } else {
            "arg-ref-to-record"
        }
    } else if is_scalar_int_ty(pointee) || matches!(pointee, TyShape::Float { .. } | TyShape::Unit)
    {
        if mutable {
            "arg-mut-ref-scalar"
        } else {
            "arg-ref-scalar"
        }
    } else if mutable {
        "arg-mut-ref"
    } else {
        "arg-ref"
    }
}

fn pyerror_ref_mutability(ty: &TyShape) -> Option<bool> {
    match ty {
        TyShape::Ref {
            mutable, pointee, ..
        } if is_pyerror_adt(pointee) => Some(*mutable),
        _ => None,
    }
}

fn is_unit(ty: &TyShape) -> bool {
    matches!(ty, TyShape::Unit)
}

fn source_slot_occupied(slot: &SourceParamSlot) -> usize {
    match slot {
        SourceParamSlot::Erased => 0,
        SourceParamSlot::Fat { .. } => 2,
        SourceParamSlot::Receiver { .. } | SourceParamSlot::Word { .. } => 1,
    }
}

/// Unsized `&T` / `*T` (`[T]`, `str`, `dyn Trait`, Length-newtype ADT).
/// A STR-view `&str` is the same TyShape and stays one word when the
/// calldescr has no extra slot (`ret_len_slot_index` of a transparent
/// STR-pointer wrapper).
fn is_unsized_ptr_or_ref(ty: &TyShape) -> bool {
    matches!(
        ty,
        TyShape::Ref { sized: false, .. } | TyShape::RawPtr { sized: false, .. }
    )
}

/// Native ADT (by value or behind `&`/`&mut`) whose layout includes a
/// ref/ptr/Box to an unsized pointee. The rtyped GC box is one word;
/// `JitWordArg for &T` would read a fat pointer from that box.
pub fn ty_has_fat_native_layout(ty: &TyShape) -> bool {
    match ty {
        TyShape::Adt {
            unsized_pointee_field: true,
            ..
        } => true,
        TyShape::Ref { pointee, .. } => ty_has_fat_native_layout(pointee),
        TyShape::Tuple { elems } => elems.iter().any(ty_has_fat_native_layout),
        _ => false,
    }
}

fn fat_pair_pointee(ty: &TyShape) -> Option<&TyShape> {
    match ty {
        TyShape::Ref {
            sized: false,
            pointee,
            ..
        }
        | TyShape::RawPtr {
            sized: false,
            pointee,
            ..
        } => Some(pointee.as_ref()),
        _ => None,
    }
}

fn fat_pair_result(ty: &TyShape) -> Result<ResultConversion, &'static str> {
    let Some(pointee) = fat_pair_pointee(ty) else {
        return Err("ret-shape");
    };
    match pointee {
        TyShape::Slice { elem } => Ok(ResultConversion::SliceOut {
            elem: slice_elem(elem).map_err(|_| "ret-shape")?,
        }),
        TyShape::Str => Ok(ResultConversion::SliceOut {
            elem: SliceElem::Str,
        }),
        t if is_wtf8_adt(t) => Ok(ResultConversion::SliceOut {
            elem: SliceElem::Wtf8,
        }),
        TyShape::Dyn | TyShape::Other | TyShape::Adt { .. } => Ok(ResultConversion::FatDynOut),
        _ => Err("ret-shape"),
    }
}

/// Leaf of a Charon `name_path()` (`W_ListObject`, `PyObject`, …).
fn adt_leaf(path: &str) -> &str {
    path.rsplit("::").next().unwrap_or(path)
}

/// Python-object GC header: `PyObject` or a `W_*` boxed instance. `ObjSpace`,
/// `BufferView`, and array/strategy structs are not this; `pin_roots` takes
/// `PyObjectRef` (`opcode_ops::jit_baseobjspace_setattr_via`).
fn is_gc_object_adt(ty: &TyShape) -> bool {
    match ty {
        TyShape::Adt { path, .. } => {
            let leaf = adt_leaf(path);
            leaf == "PyObject" || leaf.starts_with("W_")
        }
        _ => false,
    }
}

/// Word the shadow stack may hold as `PyObjectRef`. `RawPtr` is `PyObjectRef`
/// (`*mut PyObject`); a `Ref`/`NonNull` is only when its pointee is a boxed
/// instance. Class `'r'` on `&ObjSpace` is still a word, not a pin.
fn is_gc_object_ptr(ty: &TyShape) -> bool {
    match ty {
        TyShape::RawPtr { sized: true, .. } => true,
        TyShape::Ref {
            sized: true,
            pointee,
            ..
        } => is_gc_object_adt(pointee),
        t if is_nonnull_adt(t) => match t {
            TyShape::Adt { args, .. } => args.first().is_some_and(is_gc_object_ptr),
            _ => false,
        },
        t if is_option_nonnull(t) => match t {
            TyShape::Adt { args, .. } => args.first().is_some_and(is_gc_object_ptr),
            _ => false,
        },
        _ => is_gc_object_adt(ty),
    }
}

fn is_ref(ty: &TyShape) -> bool {
    matches!(ty, TyShape::Ref { .. })
}

fn ref_mutable(ty: &TyShape) -> bool {
    matches!(ty, TyShape::Ref { mutable: true, .. })
}

fn path_leaf_eq(path: &str, leaf: &str) -> bool {
    adt_leaf(path) == leaf
}

fn is_wtf8_adt(ty: &TyShape) -> bool {
    matches!(ty, TyShape::Adt { path, .. } if path_leaf_eq(path, "Wtf8"))
}

fn is_wtf8buf_adt(ty: &TyShape) -> bool {
    matches!(ty, TyShape::Adt { path, .. } if path_leaf_eq(path, "Wtf8Buf"))
}

fn is_string_adt(ty: &TyShape) -> bool {
    match ty {
        TyShape::Adt { path, .. } => {
            path == "alloc::string::String" || path.ends_with("::string::String")
        }
        _ => false,
    }
}

fn vec_elem(ty: &TyShape) -> Option<&TyShape> {
    match ty {
        // `Vec<T, A = Global>` records the allocator as a second type
        // argument; the graph element is the first.
        TyShape::Adt { path, args, .. } if path_leaf_eq(path, "Vec") && !args.is_empty() => {
            args.first()
        }
        _ => None,
    }
}

fn is_gc_slice_elem(ty: &TyShape) -> bool {
    match ty {
        TyShape::RawPtr {
            pointee,
            sized: true,
            ..
        } => is_gc_object_adt(pointee),
        TyShape::Ref {
            pointee,
            sized: true,
            ..
        } => is_gc_object_adt(pointee),
        t if is_nonnull_adt(t) => match t {
            TyShape::Adt { args, .. } => args.first().is_some_and(is_gc_slice_elem),
            _ => false,
        },
        _ => is_gc_object_adt(ty),
    }
}

fn slice_elem(ty: &TyShape) -> Result<SliceElem, &'static str> {
    if is_gc_slice_elem(ty) {
        return Ok(SliceElem::Object);
    }
    match ty {
        TyShape::Bool => Ok(SliceElem::Primitive("bool")),
        TyShape::Int {
            signed,
            bits,
            pointer_sized,
        } => int_spelling(*signed, *bits, *pointer_sized)
            .map(SliceElem::Primitive)
            .ok_or("arg-slice-elem"),
        TyShape::Float { bits: 64 } => Ok(SliceElem::Primitive("f64")),
        TyShape::RawPtr { sized: true, .. } | TyShape::Ref { sized: true, .. } => {
            Ok(SliceElem::Primitive("*const ()"))
        }
        t if is_nonnull_adt(t) => Ok(SliceElem::Primitive("*const ()")),
        _ => Err("arg-slice-elem"),
    }
}

fn planned(conversion: ArgConversion) -> PlannedArg {
    PlannedArg {
        conversion,
        pyerror_ref: None,
    }
}

fn calldescr_class_to_abi_char(c: char) -> Option<char> {
    match c {
        'i' | 'r' | 'S' => Some('w'),
        'f' | 'L' => Some('f'),
        'v' => None,
        _ => Some('w'),
    }
}

fn conversion_abi(conversion: &ArgConversion) -> &'static str {
    match conversion {
        ArgConversion::Erased => "",
        ArgConversion::F64 => "f",
        ArgConversion::RawSlice { .. } => "ww",
        ArgConversion::Receiver { inner, .. } => conversion_abi(inner),
        ArgConversion::Word
        | ArgConversion::FnPtr
        | ArgConversion::BorrowedScalarAdt { .. }
        | ArgConversion::FrameAnchorWord { .. }
        | ArgConversion::GcRef { .. }
        | ArgConversion::RawPtr
        | ArgConversion::NonNull
        | ArgConversion::OptionNonNull
        | ArgConversion::Str { .. }
        | ArgConversion::GcArraySlice { .. }
        | ArgConversion::FixedArray { .. }
        | ArgConversion::OwnedStr { .. }
        | ArgConversion::OwnedVec { .. }
        | ArgConversion::EnumFromInt
        | ArgConversion::OptionPyErrorRef { .. }
        | ArgConversion::RtypedInstance { .. } => "w",
    }
}

fn conversion_abi_char(conversion: &ArgConversion) -> Option<char> {
    conversion_abi(conversion).chars().next()
}

fn conversion_slots(conversion: &ArgConversion) -> usize {
    conversion_abi(conversion).len()
}

fn mark_copy_owned(conversion: &mut ArgConversion) {
    match conversion {
        ArgConversion::Str { copy_owned, .. } | ArgConversion::GcArraySlice { copy_owned, .. } => {
            *copy_owned = true;
        }
        ArgConversion::Receiver { inner, .. } => mark_copy_owned(inner),
        _ => {}
    }
}

fn classify_str(
    mutable: bool,
    wtf8: bool,
    fat: bool,
    collecting: bool,
) -> Result<PlannedArg, &'static str> {
    if mutable {
        return Err("arg-mut-str");
    }
    if fat {
        return Ok(planned(ArgConversion::RawSlice {
            elem: if wtf8 {
                SliceElem::Wtf8
            } else {
                SliceElem::Str
            },
            mutable: false,
        }));
    }
    Ok(planned(ArgConversion::Str {
        wtf8,
        copy_owned: collecting,
    }))
}

fn classify_slice(
    elem: &TyShape,
    mutable: bool,
    fat: bool,
    collecting: bool,
) -> Result<PlannedArg, &'static str> {
    if fat {
        if is_gc_slice_elem(elem) {
            return Err("arg-gc-raw-slice");
        }
        let elem = slice_elem(elem)?;
        return Ok(planned(ArgConversion::RawSlice { elem, mutable }));
    }
    if mutable {
        return Err("arg-mut-slice");
    }
    let elem = slice_elem(elem)?;
    let object_elems = matches!(elem, SliceElem::Object);
    Ok(planned(ArgConversion::GcArraySlice {
        elem,
        copy_owned: collecting || object_elems,
    }))
}

fn classify_buffer_arg(
    ty: &TyShape,
    class: Option<char>,
    fat: bool,
    collecting: bool,
) -> Option<Result<PlannedArg, &'static str>> {
    match ty {
        TyShape::Ref {
            mutable, pointee, ..
        } => match pointee.as_ref() {
            TyShape::Str => Some(classify_str(*mutable, false, fat, collecting)),
            t if is_wtf8_adt(t) => Some(classify_str(*mutable, true, fat, collecting)),
            TyShape::Slice { elem } => Some(classify_slice(elem, *mutable, fat, collecting)),
            TyShape::Array { elem } if !fat => match slice_elem(elem) {
                Ok(elem) => Some(Ok(planned(ArgConversion::FixedArray {
                    elem,
                    by_ref: true,
                    mutable: *mutable,
                }))),
                Err(err) => Some(Err(err)),
            },
            TyShape::Other if matches!(ty, TyShape::Ref { sized: false, .. }) => {
                Some(Err("arg-dyn"))
            }
            _ => None,
        },
        t if !fat && is_string_adt(t) => Some(Ok(planned(ArgConversion::OwnedStr { wtf8: false }))),
        t if !fat && is_wtf8buf_adt(t) => Some(Ok(planned(ArgConversion::OwnedStr { wtf8: true }))),
        t if !fat => vec_elem(t).map(|elem| {
            slice_elem(elem).map(|elem| {
                planned(ArgConversion::OwnedVec {
                    elem,
                    gcarray: matches!(class, Some('r')),
                })
            })
        }),
        _ => None,
    }
}

fn classify_occupied(
    ty: &TyShape,
    class: Option<char>,
    collecting: bool,
    is_copy: bool,
) -> Result<PlannedArg, &'static str> {
    if ty_has_fat_native_layout(ty) {
        return Err("arg-fat-layout");
    }
    if let Some(planned) = classify_buffer_arg(ty, class, false, collecting) {
        let planned = planned?;
        if let Some(class) = class
            && let Some(want) = calldescr_class_to_abi_char(class)
            && conversion_abi(&planned.conversion)
                != match want {
                    'f' => "f",
                    _ => "w",
                }
        {
            return Err("arg-abi-mismatch");
        }
        return Ok(planned);
    }
    classify_shape(ty, class, is_copy)
}

fn classify_fat(ty: &TyShape, data: char, collecting: bool) -> Result<PlannedArg, &'static str> {
    if matches!(data, 'f' | 'L') {
        return Err("arg-fat-float");
    }
    match classify_buffer_arg(ty, Some(data), true, collecting) {
        Some(planned) => planned,
        None => Err(arg_shape_of(ty, Some(data), true)),
    }
}

fn wrap_receiver(planned: PlannedArg, ty: &TyShape) -> PlannedArg {
    // `BorrowedScalarAdt` and `FrameAnchorWord` already rebuild the native
    // form from the register word; wrapping as `Receiver` would hide that
    // from emit.
    if matches!(
        planned.conversion,
        ArgConversion::Erased
            | ArgConversion::BorrowedScalarAdt { .. }
            | ArgConversion::FrameAnchorWord { .. }
    ) {
        return planned;
    }
    PlannedArg {
        conversion: ArgConversion::Receiver {
            by_ref: is_ref(ty),
            mutable: ref_mutable(ty),
            inner: Box::new(planned.conversion),
        },
        pyerror_ref: planned.pyerror_ref,
    }
}

fn frame_anchor_conversion(ty: &TyShape) -> Option<ArgConversion> {
    match ty {
        TyShape::Ref {
            mutable, pointee, ..
        } => match pointee.as_ref() {
            TyShape::Adt { path, .. } if crate::front::mir::frame_anchor::is_anchor_path(path) => {
                Some(ArgConversion::FrameAnchorWord {
                    by_ref: true,
                    mutable: *mutable,
                    path: path.clone(),
                })
            }
            _ => None,
        },
        TyShape::Adt { path, .. } if crate::front::mir::frame_anchor::is_anchor_path(path) => {
            Some(ArgConversion::FrameAnchorWord {
                by_ref: false,
                mutable: false,
                path: path.clone(),
            })
        }
        _ => None,
    }
}

fn classify_shape(
    ty: &TyShape,
    class: Option<char>,
    is_copy: bool,
) -> Result<PlannedArg, &'static str> {
    if is_unit(ty) {
        return Ok(PlannedArg {
            conversion: ArgConversion::Erased,
            pyerror_ref: None,
        });
    }
    if ty_has_fat_native_layout(ty) {
        return Err("arg-fat-layout");
    }
    if let Some(conversion) = frame_anchor_conversion(ty) {
        if let Some(class) = class
            && let Some(want) = calldescr_class_to_abi_char(class)
            && conversion_abi_char(&conversion) != Some(want)
        {
            return Err("arg-abi-mismatch");
        }
        return Ok(PlannedArg {
            conversion,
            pyerror_ref: None,
        });
    }
    let pyerror_ref = pyerror_ref_mutability(ty);
    if matches!(class, Some('f') | Some('L')) {
        return match ty {
            TyShape::Float { bits: 64 } => Ok(PlannedArg {
                conversion: ArgConversion::F64,
                pyerror_ref: None,
            }),
            _ => Err(arg_shape_of(ty, class, false)),
        };
    }
    let wants_gcref = matches!(class, Some('r'));
    let conversion = match ty {
        TyShape::Bool | TyShape::Char if !wants_gcref => ArgConversion::Word,
        TyShape::Int { bits, .. } if *bits <= 64 && !wants_gcref => ArgConversion::Word,
        TyShape::FnPtr if !wants_gcref => ArgConversion::FnPtr,
        // No calldescr names a class: the declared type does
        // ([`fn_ptr_stub_target`]).
        TyShape::Float { bits: 64 } if class.is_none() => ArgConversion::F64,
        TyShape::Float { bits: 64 } => return Err("arg-float-as-word"),
        TyShape::RawPtr { sized: true, .. } => {
            if wants_gcref && is_gc_object_ptr(ty) {
                ArgConversion::GcRef { rooted: true }
            } else if wants_gcref {
                ArgConversion::GcRef { rooted: false }
            } else {
                ArgConversion::RawPtr
            }
        }
        TyShape::Ref { sized: true, .. } => {
            if wants_gcref {
                ArgConversion::GcRef {
                    rooted: is_gc_object_ptr(ty),
                }
            } else {
                ArgConversion::Word
            }
        }
        // Payload word, not an address (`history.py` `getkind` of a raw
        // `Ptr` / `llmemory.Address`). Native form is still `&T` / `&mut T`.
        // Adapter ABI stays `w` for both `'i'` and `'r'`
        // (`calldescr_class_to_abi_char`); `gc` selects pin + reload.
        TyShape::BorrowedScalarAdt { mutable, path } => ArgConversion::BorrowedScalarAdt {
            mutable: *mutable,
            gc: wants_gcref,
            path: path.clone(),
        },
        t if is_nonnull_adt(t) => {
            if wants_gcref && is_gc_object_ptr(t) {
                ArgConversion::GcRef { rooted: true }
            } else if wants_gcref {
                ArgConversion::GcRef { rooted: false }
            } else {
                ArgConversion::NonNull
            }
        }
        t if is_option_nonnull(t) => {
            if wants_gcref && is_gc_object_ptr(t) {
                ArgConversion::GcRef { rooted: true }
            } else if wants_gcref {
                ArgConversion::GcRef { rooted: false }
            } else {
                ArgConversion::OptionNonNull
            }
        }
        t if option_inner(t).and_then(pyerror_ref_mutability).is_some() => {
            let mutable = option_inner(t)
                .and_then(pyerror_ref_mutability)
                .expect("checked pyerror_ref_mutability");
            ArgConversion::OptionPyErrorRef { mutable }
        }
        t if is_option_pointer_word(t) => ArgConversion::GcRef {
            rooted: wants_gcref && option_inner(t).is_some_and(is_gc_object_ptr),
        },
        // Any other raw-pointer payload is not the nullable word in the
        // graph; the function gets no adapter.
        t if matches!(option_inner(t), Some(TyShape::RawPtr { .. })) => {
            return Err(arg_shape_of(ty, class, false));
        }
        _ => classify_aggregate_arg(ty, class, is_copy)?,
    };
    if let Some(class) = class
        && let Some(want) = calldescr_class_to_abi_char(class)
        && conversion_abi_char(&conversion) != Some(want)
    {
        return Err("arg-abi-mismatch");
    }
    Ok(PlannedArg {
        conversion,
        pyerror_ref,
    })
}

fn plan_args(
    decl: &SymbolicTargetDecl,
    source_params: Option<&[SourceParamSlot]>,
    lowered_classes: Option<&[char]>,
    collecting: bool,
) -> Result<Vec<PlannedArg>, &'static str> {
    let inputs = &decl.inputs;
    let mut class_iter = lowered_classes.unwrap_or(&[]).iter().copied();
    let overlay = source_params.filter(|params| params.len() == inputs.len());
    let mut planned = Vec::with_capacity(inputs.len());
    for (i, ty) in inputs.iter().enumerate() {
        let is_copy = param_is_copy(decl, i, ty);
        let arg = if let Some(params) = overlay {
            match &params[i] {
                SourceParamSlot::Erased => PlannedArg {
                    conversion: ArgConversion::Erased,
                    pyerror_ref: None,
                },
                SourceParamSlot::Receiver { class } => wrap_receiver(
                    classify_occupied(ty, Some(*class), collecting, is_copy)?,
                    ty,
                ),
                SourceParamSlot::Word { class } => {
                    classify_occupied(ty, Some(*class), collecting, is_copy)?
                }
                SourceParamSlot::Fat { data, .. } => classify_fat(ty, *data, collecting)?,
            }
        } else {
            let class = if is_unit(ty) { None } else { class_iter.next() };
            let mut arg = classify_occupied(ty, class, collecting, is_copy)?;
            if i == 0 && decl.is_method {
                arg = wrap_receiver(arg, ty);
            }
            arg
        };
        planned.push(arg);
    }
    Ok(planned)
}

fn gcref_rooted(conversion: &ArgConversion) -> bool {
    match conversion {
        ArgConversion::GcRef { rooted: true }
        | ArgConversion::RtypedInstance { .. }
        | ArgConversion::BorrowedScalarAdt { gc: true, .. }
        | ArgConversion::OptionPyErrorRef { .. }
        | ArgConversion::GcArraySlice {
            elem: SliceElem::Object,
            ..
        }
        | ArgConversion::OwnedVec {
            elem: SliceElem::Object,
            gcarray: true,
        } => true,
        ArgConversion::Receiver { inner, .. } => gcref_rooted(inner),
        _ => false,
    }
}

fn root_plan(args: &[PlannedArg]) -> RootPlan {
    let mut slots = Vec::new();
    let mut abi_slot = 0usize;
    for arg in args {
        let n = conversion_slots(&arg.conversion);
        if gcref_rooted(&arg.conversion) {
            slots.push(abi_slot);
        }
        abi_slot += n;
    }
    RootPlan { slots }
}

fn result_abi_char(result: &ResultConversion) -> char {
    match result {
        ResultConversion::Void => 'v',
        ResultConversion::F64 => 'f',
        ResultConversion::Word
        | ResultConversion::FnPtr
        | ResultConversion::GcRef
        | ResultConversion::OptionNiche
        | ResultConversion::OptionScalar { .. }
        | ResultConversion::VecToGcList { .. }
        | ResultConversion::VecHeader
        | ResultConversion::StringHeader
        | ResultConversion::StringToStr { .. }
        | ResultConversion::ArcHandle
        | ResultConversion::FrameInstance
        | ResultConversion::EnumToInt
        | ResultConversion::SliceOut { .. }
        | ResultConversion::FatDynOut
        | ResultConversion::RtypedInstance { .. } => 'w',
        ResultConversion::ExceptionTransformed { ok, .. } => result_abi_char(ok),
    }
}

/// Bool / Char / integer width that lowers to one int calldescr slot.
/// A `'r'` calldescr on this FunDecl result stores the scalar bits as a
/// GCREF (`TypeIdCell::get` → `u32` tid written into `W_MemoryView.view`).
fn is_scalar_int_ty(ty: &TyShape) -> bool {
    match ty {
        TyShape::Bool | TyShape::Char => true,
        TyShape::Int { bits, .. } => *bits <= 64,
        // `history.py` `getkind`: raw `Ptr(FuncType)` is `"int"`.
        TyShape::FnPtr => true,
        _ => false,
    }
}

fn infer_result_class(ty: &TyShape) -> char {
    match ty {
        TyShape::Unit => 'v',
        TyShape::Float { bits: 64 } => 'f',
        TyShape::RawPtr { sized: true, .. } | TyShape::Ref { sized: true, .. } => 'r',
        t if is_nonnull_adt(t) || is_option_nonnull(t) => 'r',
        t if option_inner(t).is_some_and(is_option_niche_payload) => 'r',
        t if option_inner(t).is_some_and(is_option_str_payload) => 'r',
        t if is_string_adt(t) || is_wtf8buf_adt(t) || is_str_ref(t) => 'r',
        TyShape::Tuple { elems } if !elems.is_empty() && elems.iter().all(is_gc_tuple_elem) => 'r',
        t if is_arc_adt(t) => 'i',
        _ => 'i',
    }
}

fn classify_result(ty: &TyShape, class: char) -> Result<ResultConversion, &'static str> {
    if ty_has_fat_native_layout(ty) {
        return Err("ret-fat-layout");
    }
    if let Some(inner) = option_inner(ty) {
        if is_option_niche_payload(inner) && matches!(class, 'r' | 'i' | 'S') {
            return Ok(ResultConversion::OptionNiche);
        }
        // `tyref_is_option_of_string_value` paints Option of STR as
        // `ValueType::Str`. None is the null STR (`rnone.py`); Some is
        // the commit-6 STR construction. Integer Option is a tagged
        // GC instance (`option_integer_instantiations_paint_distinct_class_roots`)
        // and has no one-word sentinel here.
        if is_word_result_class(class) {
            if is_option_str_payload(inner) {
                return Ok(ResultConversion::OptionScalar {
                    none_word: 0,
                    some: Box::new(classify_rtyped_payload(inner)?),
                });
            }
            if let Ok(some) = classify_rtyped_payload(inner) {
                if is_rtyped_payload(&some)
                    && !(matches!(some, ResultConversion::Void) && !is_unit(inner))
                {
                    return rtyped_instance(
                        ty,
                        RtypedShape::Option {
                            some: Box::new(some),
                        },
                    );
                }
            }
        }
        return Err("ret-shape");
    }
    if is_string_adt(ty) && is_word_result_class(class) {
        return Ok(ResultConversion::StringHeader);
    }
    if is_wtf8buf_adt(ty) && is_word_result_class(class) {
        return Ok(ResultConversion::StringToStr {
            wtf8: true,
            owned: true,
        });
    }
    if is_str_ref(ty) && is_word_result_class(class) {
        let wtf8 = match ty {
            TyShape::Ref { pointee, .. } => is_wtf8_adt(pointee),
            _ => false,
        };
        return Ok(ResultConversion::StringToStr { wtf8, owned: false });
    }
    if let Some(elem) = vec_elem(ty) {
        if is_gc_tuple_elem(elem) {
            if class == 'i' {
                return Ok(ResultConversion::VecHeader);
            }
            if is_word_result_class(class) {
                return Ok(ResultConversion::VecToGcList {
                    elem: SliceElem::Object,
                });
            }
        }
        return Err("ret-shape");
    }
    if let TyShape::Tuple { .. } = ty {
        if is_word_result_class(class) {
            if let Ok(conv) = classify_rtyped_payload(ty) {
                return Ok(conv);
            }
        }
        return Err("ret-shape");
    }
    if is_arc_adt(ty) {
        if class == 'i' {
            return Ok(ResultConversion::ArcHandle);
        }
        return Err("ret-shape");
    }
    match ty {
        TyShape::Unit if class == 'v' => Ok(ResultConversion::Void),
        TyShape::Float { bits: 64 } if class == 'f' || class == 'L' => Ok(ResultConversion::F64),
        TyShape::RawPtr { sized: true, .. } | TyShape::Ref { sized: true, .. } if class == 'r' => {
            Ok(ResultConversion::GcRef)
        }
        t if is_nonnull_adt(t) && class == 'r' => Ok(ResultConversion::GcRef),
        TyShape::Bool | TyShape::Char if class != 'r' => Ok(ResultConversion::Word),
        TyShape::FieldlessEnum { .. } if class == 'i' => Ok(ResultConversion::EnumToInt),
        TyShape::Int { bits, .. } if *bits <= 64 && class != 'r' => Ok(ResultConversion::Word),
        TyShape::FnPtr if class != 'r' => Ok(ResultConversion::FnPtr),
        TyShape::RawPtr { sized: true, .. } | TyShape::Ref { sized: true, .. } => {
            Ok(ResultConversion::Word)
        }
        t if is_nonnull_adt(t) || is_pyerror_adt(t) => Ok(ResultConversion::Word),
        t if is_record_adt(t) && is_word_result_class(class) => {
            if record_result_is_drop_unowned(t) {
                return Err("ret-shape");
            }
            if is_frame_box_adt(t) {
                return Ok(ResultConversion::FrameInstance);
            }
            rtyped_instance(t, RtypedShape::Record)
        }
        _ => Err("ret-shape"),
    }
}

fn plan_result(
    decl: &SymbolicTargetDecl,
    lowered: Option<&LoweredSignature>,
    exception_transformed: bool,
    result_abi: char,
    fat_pair: bool,
) -> Result<ResultConversion, &'static str> {
    let transformed = exception_transformed
        || lowered
            .map(|signature| signature.exception_transformed)
            .unwrap_or(false);
    let mut ret = &decl.output;
    if ty_has_fat_native_layout(ret) {
        return Err("ret-fat-layout");
    }
    if transformed {
        let Some((ok, err)) = is_result_adt(ret) else {
            return Err("ret-shape");
        };
        // Only the carrier peel (`tyref_is_result_of_carrier`). A non-PyError
        // Err is a tagged Result instance, a scalar, or a unit marker; the
        // adapter does not invent `From<E> for PyError`.
        if !is_pyerror_adt(err) {
            return Err("ret-shape");
        }
        ret = ok;
        let class = lowered
            .map(|signature| signature.result)
            .unwrap_or_else(|| infer_result_class(ret));
        let ok = if fat_pair {
            fat_pair_result(ret)?
        } else {
            classify_result(ret, class)?
        };
        let class = gc_result_class(&ok, lowered, class)?;
        let result = ResultConversion::ExceptionTransformed {
            ok: Box::new(ok),
            class,
        };
        if result_abi_char(&result) != result_abi {
            return Err("ret-shape");
        }
        return Ok(result);
    }
    if fat_pair {
        let result = fat_pair_result(ret)?;
        if result_abi_char(&result) != result_abi {
            return Err("ret-shape");
        }
        return Ok(result);
    }
    if let Some((_, err)) = is_result_adt(ret) {
        if is_pyerror_adt(err) {
            return Err("ret-shape");
        }
        let class = lowered
            .map(|signature| signature.result)
            .unwrap_or_else(|| infer_result_class(ret));
        if !is_word_result_class(class) {
            return Err("ret-shape");
        }
        let result = classify_rtyped_payload(ret)?;
        gc_result_class(&result, lowered, class)?;
        if result_abi_char(&result) != result_abi {
            return Err("ret-shape");
        }
        return Ok(result);
    }
    let class = lowered
        .map(|signature| signature.result)
        .unwrap_or_else(|| infer_result_class(ret));
    let result = classify_result(ret, class)?;
    gc_result_class(&result, lowered, class)?;
    if result_abi_char(&result) != result_abi {
        return Err("ret-shape");
    }
    Ok(result)
}

/// Build the adapter conversion plan, or a first-failing skip bucket
/// (`no-abi` / `no-decl` / `arity` / `arg-shape` / `ret-shape`).
pub fn plan_adapter(target: &SymbolicFnaddrTarget) -> Result<AdapterPlan, &'static str> {
    let Some(abi) = target.abi.as_deref() else {
        return Err("no-abi");
    };
    let Some((arg_abi, result_abi)) = parse_abi(abi) else {
        return Err("no-abi");
    };
    let Some(decl) = target.decl.as_ref() else {
        return Err("no-decl");
    };
    let lowered = target.lowered.as_ref();
    let source_params = lowered.and_then(|signature| signature.source_params.as_deref());
    let overlay_ok = source_params.is_some_and(|params| params.len() == decl.inputs.len());
    let occupied = match source_params {
        Some(params) if params.is_empty() && !decl.inputs.is_empty() => 0,
        Some(params) => params.iter().map(source_slot_occupied).sum(),
        None => decl.inputs.iter().filter(|ty| !is_unit(ty)).count(),
    };
    let collecting = target.exception_transformed
        || lowered
            .map(|signature| signature.exception_transformed)
            .unwrap_or(false);
    let peeled = if collecting {
        peeled_result_ty(&decl.output)
    } else {
        &decl.output
    };
    let extra = arg_abi.len().saturating_sub(occupied);
    let fat_pair = overlay_ok && extra == 1 && is_unsized_ptr_or_ref(peeled);
    let out_slots = usize::from(fat_pair);
    if occupied + out_slots != arg_abi.len() {
        return Err("arity");
    }
    if let Some(signature) = lowered
        && occupied + out_slots != signature.args.len()
    {
        return Err("arity");
    }
    let lowered_classes = lowered.map(|signature| signature.args.as_slice());
    let mut args = match plan_args(decl, source_params, lowered_classes, collecting) {
        Ok(args) => args,
        Err("arg-fat-layout") => return Err("arg-fat-layout"),
        Err(detail) if detail.starts_with("arg-") => return Err("arg-shape"),
        Err(reason) => return Err(reason),
    };
    let mut flattened = String::new();
    for arg in &args {
        flattened.push_str(conversion_abi(&arg.conversion));
    }
    if out_slots == 1 {
        flattened.push('w');
    }
    if flattened.len() != arg_abi.len() {
        return Err("arity");
    }
    if flattened != arg_abi {
        return Err("arg-shape");
    }
    let result = plan_result(
        decl,
        lowered,
        target.exception_transformed,
        result_abi,
        fat_pair,
    )?;
    let roots = root_plan(&args);
    if !roots.slots.is_empty() {
        for arg in &mut args {
            mark_copy_owned(&mut arg.conversion);
        }
    }
    Ok(AdapterPlan {
        args,
        result,
        roots,
        arg_abi: arg_abi.to_string(),
        result_abi,
    })
}

/// `exceptiontransform.py create_exception_handling`: the call returns `T` of
/// a `Result<T, E>` whose `E` is the program's error carrier
/// (`FnPtrSignature::exception_transformed`).
pub fn fn_ptr_result_is_transformed(signature: &FnPtrSignature) -> bool {
    fn_ptr_transformed_payload(signature).is_some()
}

fn fn_ptr_transformed_payload(signature: &FnPtrSignature) -> Option<&TyShape> {
    signature
        .exception_transformed
        .then(|| is_result_adt(&signature.output))
        .flatten()
        .map(|(ok, _)| ok)
}

/// Whether `FUNC.RESULT` of a pointer of type `signature` is Void: it returns
/// `()`, or a `Result<(), E>` that `exceptiontransform.py` peels.
pub fn fn_ptr_result_is_void(signature: &FnPtrSignature) -> bool {
    is_unit(fn_ptr_transformed_payload(signature).unwrap_or(&signature.output))
}

/// [`SymbolicFnaddrTarget`] of the call stub for a function pointer of type
/// `signature`. The pointer names no graph, so without a calldescr
/// (`lowered`) the classes come from the declared types: one float slot per
/// `f64`, no slot per unit, one word for the rest.
/// `exceptiontransform.py` peels a `Result<T, E>` of the error carrier.
pub fn fn_ptr_stub_target(
    path: String,
    signature: &FnPtrSignature,
    lowered: Option<LoweredSignature>,
) -> SymbolicFnaddrTarget {
    let payload = fn_ptr_transformed_payload(signature);
    let transformed = payload.is_some();
    let output = payload.unwrap_or(&signature.output);
    let abi = match &lowered {
        Some(lowered) => crate::call::lowered_signature_abi(lowered),
        None => {
            let mut abi: String = signature
                .inputs
                .iter()
                .filter(|ty| !is_unit(ty))
                .map(|ty| match ty {
                    TyShape::Float { bits: 64 } => 'f',
                    _ => 'w',
                })
                .collect();
            abi.push('>');
            abi.push(match infer_result_class(output) {
                'v' => 'v',
                'f' => 'f',
                _ => 'w',
            });
            abi
        }
    };
    SymbolicFnaddrTarget {
        identity: GraphIdentity {
            synthetic: Some(path.clone()),
            ..GraphIdentity::default()
        },
        path,
        abi: Some(abi),
        lowered,
        exception_transformed: transformed,
        decl: Some(SymbolicTargetDecl {
            public: true,
            is_local: false,
            is_generic: false,
            is_method: false,
            is_unsafe: signature.is_unsafe,
            inputs: signature.inputs.clone(),
            inputs_copy: Vec::new(),
            output: signature.output.clone(),
            impl_self_ty: None,
            impl_trait: None,
            impl_type_argc: 0,
            owner_source_file: None,
            owner_module_path: None,
            registered_external: false,
            registered_external_owner: None,
            leaves_caller_roots: false,
        }),
        fn_ptr: Some(signature.clone()),
        ..Default::default()
    }
}

/// Whether a call with the calldescr's words is the native call: every
/// conversion of `plan` leaves its register as it is.
pub fn fn_ptr_plan_is_word_abi(signature: &FnPtrSignature, plan: &AdapterPlan) -> bool {
    plan.args
        .iter()
        .all(|arg| arg.pyerror_ref.is_none() && arg_conversion_is_identity(&arg.conversion))
        && match &plan.result {
            ResultConversion::Void
            | ResultConversion::Word
            | ResultConversion::FnPtr
            | ResultConversion::F64
            | ResultConversion::GcRef => {
                !result_needs_pyerror_word(&plan.result, &signature.output)
            }
            // `Option<*mut T>` has no niche: its native form is a tag word
            // and the pointer.
            ResultConversion::OptionNiche => option_inner(&signature.output)
                .is_some_and(|inner| is_nonnull_adt(inner) || is_ref(inner)),
            _ => false,
        }
}

/// TupleRepr of GC pointer items (`rtuple.py` `TUPLE_TYPE`). Native
/// `view_as_kwargs` is `(*mut FixedObjectArray, *mut FixedObjectArray)`;
/// residual of that pair is one GCREF (`residual_gc_ptr_pair_to_word`).
fn stub_result_is_gc_tuple(result: &ResultConversion) -> bool {
    match result {
        ResultConversion::RtypedInstance {
            shape: RtypedShape::Tuple { elems },
            ..
        } => {
            !elems.is_empty()
                && elems
                    .iter()
                    .all(|elem| matches!(elem, ResultConversion::GcRef))
        }
        _ => false,
    }
}

/// [`AdapterPlan`] of the call stub `target`
/// (`descr.py CallDescr.create_call_stub`), for a [`fn_ptr_stub_target`].
///
/// The stub is written beside the interpreter's adapters, so it covers the
/// conversions those emit without a graph's layouts. The caller's calldescr
/// already names the stub: an `Err` here means the pointer has none.
pub fn plan_fn_ptr_stub(target: &SymbolicFnaddrTarget) -> Result<AdapterPlan, &'static str> {
    let signature = target.fn_ptr.as_ref().ok_or("no-signature")?;
    fn_ptr_rust_type(signature).ok_or("unspelled-type")?;
    let plan = plan_adapter(target)?;
    if !plan.args.iter().all(|arg| {
        arg.pyerror_ref.is_none()
            && (arg_conversion_is_identity(&arg.conversion)
                || matches!(arg.conversion, ArgConversion::Str { .. }))
    }) {
        return Err("arg-shape");
    }
    let result = match &plan.result {
        ResultConversion::ExceptionTransformed { ok, .. } => ok,
        result => result,
    };
    (matches!(
        result,
        ResultConversion::Void
            | ResultConversion::Word
            | ResultConversion::F64
            | ResultConversion::GcRef
            | ResultConversion::OptionNiche
            | ResultConversion::EnumToInt
    ) || stub_result_is_gc_tuple(result))
    .then_some(plan)
    .ok_or("ret-shape")
}

/// Source spelling of the function-pointer type, paths crate-qualified.
pub fn fn_ptr_rust_type(signature: &FnPtrSignature) -> Option<String> {
    fn spell(ty: &TyShape) -> Option<String> {
        match ty {
            TyShape::Unit => Some("()".to_string()),
            TyShape::FieldlessEnum { path } => Some(path.clone()),
            TyShape::Ref {
                mutable: false,
                sized: false,
                pointee,
            } if matches!(pointee.as_ref(), TyShape::Str) => Some("&str".to_string()),
            TyShape::RawPtr {
                mutable,
                sized: true,
                pointee,
            } => {
                let kw = if *mutable { "mut" } else { "const" };
                Some(format!("*{kw} {}", spell(pointee)?))
            }
            TyShape::Adt { path, args, .. } if !args.is_empty() => {
                let args: Option<Vec<String>> = args.iter().map(spell).collect();
                Some(format!("{path}<{}>", args?.join(", ")))
            }
            TyShape::Tuple { .. } => rust_ty_path(ty),
            ty => rust_ty_path(ty),
        }
    }
    let inputs: Option<Vec<String>> = signature.inputs.iter().map(spell).collect();
    let unsafety = if signature.is_unsafe { "unsafe " } else { "" };
    let abi = match signature.abi.as_str() {
        "Rust" => "",
        "C" => "extern \"C\" ",
        _ => return None,
    };
    Some(format!(
        "{unsafety}{abi}fn({}) -> {}",
        inputs?.join(", "),
        spell(&signature.output)?
    ))
}

fn arg_conversion_is_identity(conversion: &ArgConversion) -> bool {
    match conversion {
        ArgConversion::Word
        | ArgConversion::FnPtr
        | ArgConversion::F64
        | ArgConversion::GcRef { .. }
        | ArgConversion::RawPtr
        | ArgConversion::NonNull
        | ArgConversion::OptionNonNull
        | ArgConversion::Erased => true,
        ArgConversion::Receiver { inner, .. } => arg_conversion_is_identity(inner),
        _ => false,
    }
}

/// How a residual call reaches a function pointer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FnPtrResidual {
    /// The native call is the word call.
    WordAbi,
    /// Through the call stub of its type ([`plan_fn_ptr_stub`]).
    Stub,
}

/// How a residual call with `arg_words` non-void operands reaches a pointer of
/// this `FUNC`, or why it cannot.
pub fn fn_ptr_residual(
    signature: Option<&FnPtrSignature>,
    arg_words: usize,
) -> Result<FnPtrResidual, &'static str> {
    let signature = signature.ok_or("no-signature")?;
    // `descr.py CallDescr.create_call_stub` asserts `FFI_DEFAULT_ABI`; both
    // the word call and the stub are `extern "C"`.
    if !matches!(signature.abi.as_str(), "Rust" | "C") {
        return Err("call-conv");
    }
    let target = fn_ptr_stub_target(String::new(), signature, None);
    let plan = plan_adapter(&target)?;
    if plan.arg_abi.len() != arg_words {
        return Err("arity");
    }
    if fn_ptr_plan_is_word_abi(signature, &plan) {
        return Ok(FnPtrResidual::WordAbi);
    }
    let plan = plan_fn_ptr_stub(&target)?;
    // The stub takes the funcptr word before the operands.
    let classes: String = std::iter::once('i')
        .chain(
            plan.arg_abi
                .chars()
                .map(|c| if c == 'f' { 'f' } else { 'i' }),
        )
        .collect();
    if !majit_jitcode::codewriter::jitcode::call_classes_dispatchable(&classes) {
        return Err("stub-width");
    }
    Ok(FnPtrResidual::Stub)
}

/// Why a generic instance cannot be spelled as a source call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenericSkip {
    EmptyInstanceArgs,
    ClosureType,
    OpaqueImplTrait,
    Unspellable,
    /// `str` / `[T]` / `dyn Trait` as a fn type arg makes `&Q` a fat pointer;
    /// `JitWordArg` only converts `&T` where `T: Sized`.
    Unsized,
}

impl GenericSkip {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::EmptyInstanceArgs => "empty-instance-args",
            Self::ClosureType => "closure-type",
            Self::OpaqueImplTrait => "opaque-impl-trait",
            Self::Unspellable => "unspellable",
            Self::Unsized => "unsized",
        }
    }
}

/// Why a path row cannot be called from the owner fragment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallPathError {
    Generic(GenericSkip),
    ClosureUnnameable,
    NestedFn,
    Unnameable,
}

impl CallPathError {
    pub fn bucket(self) -> &'static str {
        match self {
            Self::Generic(_) => "generic",
            Self::ClosureUnnameable => "closure-unnameable",
            Self::NestedFn => "nested-fn",
            Self::Unnameable => "path",
        }
    }

    pub fn detail(self) -> Option<&'static str> {
        match self {
            Self::Generic(skip) => Some(skip.as_str()),
            Self::ClosureUnnameable | Self::NestedFn | Self::Unnameable => None,
        }
    }
}

/// `rtyped_rebuild_copy::<T>` spelling. `payload_index` is `None` for a
/// Record/Tuple (the whole type) and `Some(i)` for Option/Result payload `i`.
/// An untyped `*mut _` / `*const _` is `arg-adt`.
pub fn spell_rtyped_copy_ty(
    rust_path: &str,
    owner_crate: &str,
    payload_index: Option<usize>,
) -> Result<String, &'static str> {
    let spelled = match spell_instance_arg(rust_path, owner_crate) {
        Ok(path) if !path.is_empty() => path,
        _ => return Err("arg-adt"),
    };
    if ptr_elem_unspelled(&spelled) {
        return Err("arg-adt");
    }
    let Some(index) = payload_index else {
        return Ok(spelled);
    };
    let args = generic_args_of(&spelled).ok_or("arg-adt")?;
    let inner = args
        .get(index)
        .copied()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("arg-adt")?;
    if ptr_elem_unspelled(inner) {
        return Err("arg-adt");
    }
    Ok(inner.to_string())
}

fn ptr_elem_unspelled(ty: &str) -> bool {
    let t = ty.trim();
    t == "_" || t.contains("*mut _") || t.contains("*const _")
}

fn generic_args_of(ty: &str) -> Option<Vec<&str>> {
    let ty = ty.trim();
    let open = ty.find('<')?;
    if !ty.ends_with('>') {
        return None;
    }
    Some(crate::front::mir::split_top_level_type_args(
        &ty[open + 1..ty.len() - 1],
    ))
}

/// The integer named `spelling`; the inverse of [`int_spelling`].
fn int_shape(spelling: &str) -> Option<TyShape> {
    let (signed, bits, pointer_sized) = match spelling {
        "i8" => (true, 8, false),
        "i16" => (true, 16, false),
        "i32" => (true, 32, false),
        "i64" => (true, 64, false),
        "isize" => (true, usize::BITS, true),
        "u8" => (false, 8, false),
        "u16" => (false, 16, false),
        "u32" => (false, 32, false),
        "u64" => (false, 64, false),
        "usize" => (false, usize::BITS, true),
        _ => return None,
    };
    Some(TyShape::Int {
        signed,
        bits,
        pointer_sized,
    })
}

/// Parse a Charon-rendered `instance_args` spelling into a [`TyShape`].
/// Lifetimes are dropped. Bound[0, i] substitution uses this so a residual
/// `__inst_` graph sees the monomorph's argument types (`substituted_signature`).
pub fn ty_shape_from_instance_arg(arg: &str) -> TyShape {
    let t = arg.trim();
    if t.is_empty() {
        return TyShape::Other;
    }
    if t == "()" {
        return TyShape::Unit;
    }
    match t {
        "bool" => return TyShape::Bool,
        "char" => return TyShape::Char,
        "str" => return TyShape::Str,
        "f32" => return TyShape::Float { bits: 32 },
        "f64" => return TyShape::Float { bits: 64 },
        _ => {}
    }
    if let Some(int) = int_shape(t) {
        return int;
    }
    if let Some(pointee) = t.strip_prefix("*mut ") {
        let inner = ty_shape_from_instance_arg(pointee);
        let sized = !is_unsized_spelling(pointee);
        return TyShape::RawPtr {
            mutable: true,
            sized,
            pointee: Box::new(inner),
        };
    }
    if let Some(pointee) = t.strip_prefix("*const ") {
        let inner = ty_shape_from_instance_arg(pointee);
        let sized = !is_unsized_spelling(pointee);
        return TyShape::RawPtr {
            mutable: false,
            sized,
            pointee: Box::new(inner),
        };
    }
    if let Some(pointee) = t.strip_prefix("&mut ") {
        let inner = ty_shape_from_instance_arg(pointee);
        let sized = !is_unsized_spelling(pointee);
        return TyShape::Ref {
            mutable: true,
            sized,
            pointee: Box::new(inner),
        };
    }
    if let Some(pointee) = t.strip_prefix('&') {
        let pointee = pointee.trim_start();
        let inner = ty_shape_from_instance_arg(pointee);
        let sized = !is_unsized_spelling(pointee);
        return TyShape::Ref {
            mutable: false,
            sized,
            pointee: Box::new(inner),
        };
    }
    if t.starts_with('(') && t.ends_with(')') {
        let inner = &t[1..t.len() - 1];
        let parts = crate::front::mir::split_top_level_type_args(inner);
        if parts.is_empty() {
            return TyShape::Unit;
        }
        return TyShape::Tuple {
            elems: parts.into_iter().map(ty_shape_from_instance_arg).collect(),
        };
    }
    if let Some(open) = t.find('<')
        && t.ends_with('>')
    {
        let path = t[..open].to_string();
        let args = crate::front::mir::split_top_level_type_args(&t[open + 1..t.len() - 1]);
        let args = args
            .into_iter()
            .filter(|part| !part.trim().starts_with('\''))
            .map(ty_shape_from_instance_arg)
            .collect();
        return TyShape::adt(path, args);
    }
    TyShape::adt(t, Vec::new())
}

/// Convert one Charon-rendered instance arg to a Rust type/const spelling
/// usable in `owner_crate`. Lifetimes are erased. Owner-crate ADT paths
/// become `crate::…`; foreign crates keep their full path.
pub fn spell_instance_arg(arg: &str, owner_crate: &str) -> Result<String, GenericSkip> {
    let t = arg.trim();
    if t.is_empty() {
        return Err(GenericSkip::Unspellable);
    }
    if t.starts_with('{') {
        return spell_const_json(t);
    }
    if is_closure_spelling(t) {
        return Err(GenericSkip::ClosureType);
    }
    if t.contains("impl ") || t.starts_with("impl ") {
        return Err(GenericSkip::OpaqueImplTrait);
    }
    rewrite_type(t, owner_crate, false)
}

/// First-failing unnameable reason visible from the display/decl path
/// alone (`closure` segments, `drop_in_place`, promoted-const leaves).
pub fn unnameable_call_reason(decl_path: &str, display_path: &str) -> Option<&'static str> {
    if is_closure_spelling(decl_path) || is_closure_spelling(display_path) {
        return Some("closure-unnameable");
    }
    let leaf = path_leaf(decl_path);
    if leaf == "drop_in_place"
        || is_screaming_snake(leaf)
        || is_explicit_drop_method(decl_path, display_path)
    {
        return Some("nested-fn");
    }
    None
}

/// `Drop::drop` is E0040 from any caller; same compiler glue as `drop_in_place`.
fn is_explicit_drop_method(decl_path: &str, display_path: &str) -> bool {
    let leaf = path_leaf(decl_path);
    if leaf != "drop" && !leaf.starts_with("drop__spec") {
        return false;
    }
    [decl_path, display_path].iter().any(|path| {
        path.contains("drop::Drop") || path.contains("ops::Drop") || path.contains("::Drop<")
    })
}

/// Source-call path for an adapter body: `super::item::<T>`,
/// `super::Type::<T>::method`, or `<Type as Trait>::method`.
pub fn adapter_call_path(
    owner_crate: &str,
    owner_module: &[String],
    decl_path: &str,
    display_path: &str,
    decl: &SymbolicTargetDecl,
    instance_args: &[String],
    instance_type_argc: usize,
) -> Result<String, CallPathError> {
    if is_closure_spelling(decl_path) || is_closure_spelling(display_path) {
        return Err(CallPathError::ClosureUnnameable);
    }
    let method_leaf = path_leaf(decl_path);
    if method_leaf == "drop_in_place"
        || is_screaming_snake(method_leaf)
        || is_explicit_drop_method(decl_path, display_path)
    {
        return Err(CallPathError::NestedFn);
    }
    if decl.is_generic && instance_args.is_empty() {
        return Err(CallPathError::Generic(GenericSkip::EmptyInstanceArgs));
    }
    let spelled_args: Result<Vec<String>, GenericSkip> = instance_args
        .iter()
        .map(|arg| spell_instance_arg(arg, owner_crate))
        .collect();
    let spelled_args = spelled_args.map_err(CallPathError::Generic)?;
    let spelled_args: Vec<String> = spelled_args
        .into_iter()
        .filter(|arg| !arg.is_empty())
        .collect();
    if spelled_args.iter().any(|arg| is_unsized_spelling(arg)) {
        return Err(CallPathError::Generic(GenericSkip::Unsized));
    }
    let type_argc = instance_type_argc.min(spelled_args.len());
    let type_args = &spelled_args[..type_argc];
    let const_args = &spelled_args[type_argc..];
    let mut impl_argc = decl.impl_type_argc.min(type_args.len());
    if impl_argc == 0 {
        if let Some(self_ty) = decl.impl_self_ty.as_deref() {
            impl_argc = type_var_token_argc(self_ty).min(type_args.len());
        }
    }
    let impl_types = &type_args[..impl_argc];
    let fn_types = &type_args[impl_argc..];
    let mut fn_args: Vec<&str> = fn_types.iter().map(String::as_str).collect();
    fn_args.extend(const_args.iter().map(String::as_str));

    if decl.is_method || decl.impl_self_ty.is_some() || decl.impl_trait.is_some() {
        return method_call_path(
            owner_crate,
            owner_module,
            decl_path,
            display_path,
            decl,
            impl_types,
            &fn_args,
        );
    }
    let item = free_fn_call_path(owner_crate, owner_module, decl_path)?;
    Ok(append_turbofish(item, &fn_args))
}

fn is_closure_spelling(s: &str) -> bool {
    s.split("::").any(|seg| {
        let ident = seg.split('<').next().unwrap_or(seg);
        ident == "closure" || ident.starts_with("closure#")
    })
}

fn is_screaming_snake(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
        && s.chars().any(|c| c.is_ascii_uppercase())
}

fn path_leaf(path: &str) -> &str {
    path.rsplit("::").next().unwrap_or(path)
}

fn append_turbofish(item: String, args: &[&str]) -> String {
    if args.is_empty() {
        item
    } else {
        format!("{item}::<{}>", args.join(", "))
    }
}

pub(crate) fn type_to_turbofish_expr(ty: &str) -> String {
    match ty.split_once('<') {
        Some((head, rest)) if rest.ends_with('>') => format!("{head}::<{rest}"),
        _ => ty.to_string(),
    }
}

pub(crate) fn substitute_type_vars(template: &str, args: &[String]) -> String {
    let mut out = String::new();
    let bytes = template.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'v' && (i == 0 || !is_ident_continue(bytes[i - 1] as char)) {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + 1 && (j == bytes.len() || !is_ident_continue(bytes[j] as char)) {
                if let Ok(idx) = template[i + 1..j].parse::<usize>()
                    && let Some(arg) = args.get(idx)
                {
                    out.push_str(arg);
                    i = j;
                    continue;
                }
            }
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

fn is_ident_continue(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

fn method_call_path(
    owner_crate: &str,
    owner_module: &[String],
    decl_path: &str,
    display_path: &str,
    decl: &SymbolicTargetDecl,
    impl_types: &[String],
    fn_args: &[&str],
) -> Result<String, CallPathError> {
    let method_leaf = path_leaf(decl_path);
    if !is_rust_ident(method_leaf) {
        return Err(CallPathError::Unnameable);
    }
    let method = rust_path_seg(method_leaf);
    let self_ty = decl
        .impl_self_ty
        .as_deref()
        .or_else(|| display_impl_self_ty(display_path))
        .or_else(|| display_impl_self_ty(decl_path));
    let Some(self_ty) = self_ty else {
        return Err(CallPathError::Unnameable);
    };
    let substituted = substitute_type_vars(self_ty, impl_types);
    let spelled_self = rewrite_type(&substituted, owner_crate, false)
        .or_else(|_| rewrite_type(&substituted, owner_crate, true))
        .map_err(CallPathError::Generic)?;
    if contains_type_var_token(&spelled_self) {
        return Err(CallPathError::Generic(GenericSkip::Unspellable));
    }
    if is_unsized_spelling(&spelled_self) {
        return Err(CallPathError::Generic(GenericSkip::Unsized));
    }
    let local_self = relativize_item_type(&spelled_self, owner_crate, owner_module);
    if let Some(trait_ty) = decl.impl_trait.as_deref() {
        let trait_sub = substitute_type_vars(trait_ty, impl_types);
        let spelled_trait = rewrite_type(&trait_sub, owner_crate, false)
            .or_else(|_| rewrite_type(&trait_sub, owner_crate, true))
            .map_err(CallPathError::Generic)?;
        if contains_type_var_token(&spelled_trait) {
            return Err(CallPathError::Generic(GenericSkip::Unspellable));
        }
        let local_trait = relativize_item_type(&spelled_trait, owner_crate, owner_module);
        let local_trait = public_trait_path(&strip_trait_self_arg(&local_trait, &local_self));
        let trait_path = local_trait.split('<').next().unwrap_or(&local_trait);
        if method == "drop" && path_leaf(trait_path) == "Drop" {
            return Err(CallPathError::NestedFn);
        }
        let ufcs = format!("<{local_self} as {local_trait}>::{method}");
        return Ok(append_turbofish(ufcs, fn_args));
    }
    let expr = type_to_turbofish_expr(&local_self);
    Ok(append_turbofish(format!("{expr}::{method}"), fn_args))
}

fn display_impl_self_ty(path: &str) -> Option<&str> {
    if let Some(at) = path.find("::<impl ") {
        let prefix = &path[..at];
        return prefix.rsplit("::").next().filter(|s| is_rust_ident(s));
    }
    if let Some(at) = path.find("::<Impl>") {
        let prefix = &path[..at];
        let leaf = prefix.rsplit("::").next()?;
        if is_rust_ident(leaf) && leaf.chars().next().is_some_and(|c| c.is_ascii_uppercase()) {
            return Some(leaf);
        }
        return None;
    }
    None
}

fn free_fn_call_path(
    owner_crate: &str,
    owner_module: &[String],
    decl_path: &str,
) -> Result<String, CallPathError> {
    let segs: Vec<&str> = decl_path.split("::").filter(|s| !s.is_empty()).collect();
    if segs.is_empty() {
        return Err(CallPathError::Unnameable);
    }
    let ident_segs: Vec<&str> = segs
        .iter()
        .copied()
        .filter(|seg| *seg != "<Impl>" && !seg.starts_with("<impl"))
        .collect();
    if ident_segs.iter().any(|seg| !is_rust_ident(seg)) {
        return Err(CallPathError::Unnameable);
    }
    if ident_segs.len() >= 3
        && ident_segs[ident_segs.len() - 2]
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_lowercase() || c == '_')
        && ident_segs[ident_segs.len() - 2] != owner_crate
        && !owner_module
            .iter()
            .any(|m| m == ident_segs[ident_segs.len() - 2])
    {
        // `module::outer_fn::inner` — nested function, not nameable.
        let parent = ident_segs[ident_segs.len() - 2];
        if parent.contains('_') || parent.chars().all(|c| c.is_ascii_lowercase()) {
            return Err(CallPathError::NestedFn);
        }
    }
    relative_item_path(owner_crate, owner_module, &ident_segs)
}

fn relative_item_path(
    owner_crate: &str,
    owner_module: &[String],
    segs: &[&str],
) -> Result<String, CallPathError> {
    if segs.len() <= 1 {
        return Err(CallPathError::Unnameable);
    }
    if segs[0] != owner_crate {
        return Err(CallPathError::Unnameable);
    }
    if segs.len() > owner_module.len()
        && owner_module
            .iter()
            .zip(segs.iter())
            .all(|(want, got)| want == *got)
    {
        let rest = &segs[owner_module.len()..];
        if rest.is_empty() || rest.len() > 2 {
            return Err(CallPathError::Unnameable);
        }
        let mut out = String::from("super");
        for seg in rest {
            out.push_str("::");
            out.push_str(rust_path_seg(seg).as_str());
        }
        return Ok(out);
    }
    let mut out = String::from("crate");
    for seg in &segs[1..] {
        out.push_str("::");
        out.push_str(rust_path_seg(seg).as_str());
    }
    Ok(out)
}

/// Whether a pointer to the type spelled `ty` has two words.
pub fn is_unsized_spelling(ty: &str) -> bool {
    let t = ty.trim();
    if t == "str" || t.starts_with("dyn ") {
        return true;
    }
    if let Some(inner) = t.strip_prefix('[')
        && let Some(inner) = inner.strip_suffix(']')
    {
        return !inner.contains(';');
    }
    false
}

fn is_primitive_path(path: &str) -> bool {
    matches!(
        path,
        "i8" | "i16"
            | "i32"
            | "i64"
            | "i128"
            | "isize"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "u128"
            | "usize"
            | "f32"
            | "f64"
            | "bool"
            | "char"
            | "str"
            | "()"
    )
}

fn relativize_item_type(ty: &str, owner_crate: &str, owner_module: &[String]) -> String {
    let (path, args) = match ty.split_once('<') {
        Some((path, rest)) => (path, Some(format!("<{rest}"))),
        None => (ty, None),
    };
    let segs: Vec<&str> = path.split("::").filter(|s| !s.is_empty()).collect();
    if segs.len() == 1 {
        if is_primitive_path(segs[0]) {
            return match args {
                Some(args) => format!("{}{args}", segs[0]),
                None => segs[0].to_string(),
            };
        }
        let rewritten = format!("super::{}", rust_path_seg(segs[0]));
        return match args {
            Some(args) => format!("{rewritten}{args}"),
            None => rewritten,
        };
    }
    if segs.first() != Some(&owner_crate) && segs.first() != Some(&"crate") {
        return ty.to_string();
    }
    let rest = &segs[1..];
    let rewritten = if rest.len() + 1 >= owner_module.len()
        && owner_module.first() == Some(&owner_crate.to_string())
        && rest
            .iter()
            .zip(owner_module.iter().skip(1))
            .all(|(got, want)| *got == want.as_str())
        && rest.len() >= owner_module.len().saturating_sub(1)
    {
        let after = owner_module.len().saturating_sub(1);
        let mut out = String::from("super");
        for seg in &rest[after..] {
            out.push_str("::");
            out.push_str(rust_path_seg(seg).as_str());
        }
        out
    } else {
        let mut out = String::from("crate");
        for seg in rest {
            out.push_str("::");
            out.push_str(rust_path_seg(seg).as_str());
        }
        out
    };
    match args {
        Some(args) => format!("{rewritten}{args}"),
        None => rewritten,
    }
}

fn is_rust_ident(seg: &str) -> bool {
    let mut chars = seg.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn spell_const_json(raw: &str) -> Result<String, GenericSkip> {
    let value: serde_json::Value =
        serde_json::from_str(raw).map_err(|_| GenericSkip::Unspellable)?;
    match value {
        serde_json::Value::Object(map) if map.len() == 1 => {
            if let Some(b) = map.get("Bool").and_then(serde_json::Value::as_bool) {
                return Ok(if b { "true" } else { "false" }.to_string());
            }
            Err(GenericSkip::Unspellable)
        }
        serde_json::Value::Bool(b) => Ok(if b { "true" } else { "false" }.to_string()),
        serde_json::Value::Number(n) => Ok(n.to_string()),
        _ => Err(GenericSkip::Unspellable),
    }
}

fn rewrite_type(src: &str, owner_crate: &str, allow_type_var: bool) -> Result<String, GenericSkip> {
    let mut p = TyParser {
        s: src,
        i: 0,
        owner_crate,
        allow_type_var,
    };
    let out = p.parse_ty()?;
    p.skip_ws();
    if p.i != p.s.len() {
        return Err(GenericSkip::Unspellable);
    }
    Ok(out)
}

struct TyParser<'a> {
    s: &'a str,
    i: usize,
    owner_crate: &'a str,
    allow_type_var: bool,
}

impl<'a> TyParser<'a> {
    fn peek(&self) -> Option<char> {
        self.s[self.i..].chars().next()
    }

    fn bump(&mut self) {
        if let Some(c) = self.peek() {
            self.i += c.len_utf8();
        }
    }

    fn skip_ws(&mut self) {
        while self.peek().is_some_and(|c| c.is_whitespace()) {
            self.bump();
        }
    }

    fn starts_with(&self, s: &str) -> bool {
        self.s[self.i..].starts_with(s)
    }

    fn skip_lifetime(&mut self) -> Result<(), GenericSkip> {
        if self.peek() != Some('\'') {
            return Err(GenericSkip::Unspellable);
        }
        self.bump();
        let _ = self.parse_ident()?;
        Ok(())
    }

    fn parse_ty(&mut self) -> Result<String, GenericSkip> {
        self.skip_ws();
        match self.peek() {
            Some('\'') => {
                // A lifetime in type-arg position is erased.
                self.skip_lifetime()?;
                self.skip_ws();
                if self.peek().is_none() || matches!(self.peek(), Some(',') | Some('>') | Some(')'))
                {
                    return Ok(String::new());
                }
                self.parse_ty()
            }
            Some('*') => {
                self.bump();
                self.skip_ws();
                let kw = self.parse_ident()?;
                if kw != "mut" && kw != "const" {
                    return Err(GenericSkip::Unspellable);
                }
                let inner = self.parse_ty()?;
                Ok(format!("*{kw} {inner}"))
            }
            Some('&') => {
                self.bump();
                self.skip_ws();
                if self.peek() == Some('\'') {
                    self.skip_lifetime()?;
                    self.skip_ws();
                }
                let mutable = if self.starts_with("mut")
                    && self.s[self.i + 3..]
                        .chars()
                        .next()
                        .is_none_or(|c| !is_ident_continue(c))
                {
                    self.i += 3;
                    self.skip_ws();
                    true
                } else {
                    false
                };
                let inner = self.parse_ty()?;
                if mutable {
                    Ok(format!("&mut {inner}"))
                } else {
                    Ok(format!("&{inner}"))
                }
            }
            Some('(') => self.parse_tuple(),
            Some('[') => self.parse_array(),
            Some('{') => Err(GenericSkip::Unspellable),
            _ => self.parse_path(),
        }
    }

    fn parse_tuple(&mut self) -> Result<String, GenericSkip> {
        self.bump();
        self.skip_ws();
        if self.peek() == Some(')') {
            self.bump();
            return Ok("()".to_string());
        }
        let mut elems = Vec::new();
        loop {
            elems.push(self.parse_ty()?);
            self.skip_ws();
            match self.peek() {
                Some(',') => {
                    self.bump();
                    self.skip_ws();
                    if self.peek() == Some(')') {
                        self.bump();
                        return Ok(format!("({},)", elems.join(", ")));
                    }
                }
                Some(')') => {
                    self.bump();
                    if elems.len() == 1 {
                        return Ok(format!("({},)", elems[0]));
                    }
                    return Ok(format!("({})", elems.join(", ")));
                }
                _ => return Err(GenericSkip::Unspellable),
            }
        }
    }

    fn parse_array(&mut self) -> Result<String, GenericSkip> {
        self.bump();
        let elem = self.parse_ty()?;
        self.skip_ws();
        if self.peek() == Some(';') {
            self.bump();
            self.skip_ws();
            let start = self.i;
            while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                self.bump();
            }
            if start == self.i {
                return Err(GenericSkip::Unspellable);
            }
            let len = &self.s[start..self.i];
            self.skip_ws();
            if self.peek() != Some(']') {
                return Err(GenericSkip::Unspellable);
            }
            self.bump();
            return Ok(format!("[{elem}; {len}]"));
        }
        if self.peek() != Some(']') {
            return Err(GenericSkip::Unspellable);
        }
        self.bump();
        Ok(format!("[{elem}]"))
    }

    fn parse_ident(&mut self) -> Result<String, GenericSkip> {
        self.skip_ws();
        let start = self.i;
        let Some(first) = self.peek() else {
            return Err(GenericSkip::Unspellable);
        };
        if !(first.is_ascii_alphabetic() || first == '_') {
            return Err(GenericSkip::Unspellable);
        }
        self.bump();
        while self.peek().is_some_and(is_ident_continue) {
            self.bump();
        }
        Ok(self.s[start..self.i].to_string())
    }

    fn parse_const_arg(&mut self) -> Result<String, GenericSkip> {
        self.skip_ws();
        if self.peek() == Some('-') {
            self.bump();
            let rest = self.parse_const_arg()?;
            return Ok(format!("-{rest}"));
        }
        if self.peek().is_some_and(|c| c.is_ascii_digit()) {
            let start = self.i;
            while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                self.bump();
            }
            return Ok(self.s[start..self.i].to_string());
        }
        let ident = self.parse_ident()?;
        if ident == "true" || ident == "false" {
            return Ok(ident);
        }
        Err(GenericSkip::Unspellable)
    }

    fn parse_path(&mut self) -> Result<String, GenericSkip> {
        if self.starts_with("dyn") {
            let after = self.i + 3;
            let next = self.s.get(after..).and_then(|s| s.chars().next());
            if next.is_none_or(|c| !is_ident_continue(c)) {
                self.i = after;
                self.skip_ws();
                // `dyn Trait` is not a nameable adapter type arg.
                return Err(GenericSkip::Unspellable);
            }
        }
        let mut segs = vec![self.parse_ident()?];
        while self.starts_with("::") {
            self.i += 2;
            segs.push(self.parse_ident()?);
        }
        for seg in &segs {
            if seg.contains('#') {
                return Err(GenericSkip::Unspellable);
            }
            if *seg == "closure" || seg.starts_with("closure") && seg.contains('#') {
                return Err(GenericSkip::ClosureType);
            }
            if *seg == "impl" {
                return Err(GenericSkip::OpaqueImplTrait);
            }
        }
        if segs.len() == 1 {
            let ident = &segs[0];
            if is_type_var(ident) {
                if self.allow_type_var {
                    return self.with_generics(ident.clone());
                }
                return Err(GenericSkip::Unspellable);
            }
        }
        let rewritten = rewrite_path_segs(&segs, self.owner_crate)?;
        self.with_generics(rewritten)
    }

    fn with_generics(&mut self, head: String) -> Result<String, GenericSkip> {
        self.skip_ws();
        if self.peek() != Some('<') {
            return Ok(head);
        }
        self.bump();
        let mut args = Vec::new();
        loop {
            self.skip_ws();
            if self.peek() == Some('>') {
                self.bump();
                break;
            }
            if self.peek() == Some('\'') {
                self.skip_lifetime()?;
            } else if self.peek().is_some_and(|c| c.is_ascii_digit() || c == '-') {
                args.push(self.parse_const_arg()?);
            } else {
                let ty = self.parse_ty()?;
                if !ty.is_empty() {
                    args.push(ty);
                }
            }
            self.skip_ws();
            match self.peek() {
                Some(',') => {
                    self.bump();
                }
                Some('>') => {
                    self.bump();
                    break;
                }
                _ => return Err(GenericSkip::Unspellable),
            }
        }
        while args
            .last()
            .is_some_and(|arg| is_default_global_allocator(arg))
        {
            args.pop();
        }
        if args.is_empty() {
            Ok(head)
        } else {
            Ok(format!("{head}<{}>", args.join(", ")))
        }
    }
}

fn is_default_global_allocator(ty: &str) -> bool {
    matches!(
        ty,
        "alloc::alloc::Global" | "std::alloc::Global" | "core::alloc::Global"
    )
}

fn is_type_var(ident: &str) -> bool {
    ident.len() >= 2 && ident.starts_with('v') && ident[1..].chars().all(|c| c.is_ascii_digit())
}

pub(crate) fn type_var_token_argc(s: &str) -> usize {
    let mut max: Option<usize> = None;
    for_each_type_var_token(s, |idx| {
        max = Some(max.map_or(idx, |m| m.max(idx)));
    });
    max.map(|m| m + 1).unwrap_or(0)
}

fn contains_type_var_token(s: &str) -> bool {
    let mut found = false;
    for_each_type_var_token(s, |_| found = true);
    found
}

fn for_each_type_var_token(s: &str, mut visit: impl FnMut(usize)) {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'v' && (i == 0 || !is_ident_continue(bytes[i - 1] as char)) {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + 1 && (j == bytes.len() || !is_ident_continue(bytes[j] as char)) {
                if let Ok(idx) = s[i + 1..j].parse::<usize>() {
                    visit(idx);
                }
                i = j;
                continue;
            }
        }
        i += 1;
    }
}

/// Charon names traits at their defining module (`core::ops::drop::Drop`,
/// `core::ops::deref::DerefMut`). rustc re-exports them from `core::ops`.
/// Collapse the private module when it is a lowercase ident under `ops`.
fn public_trait_path(trait_ty: &str) -> String {
    let (path, args) = match trait_ty.split_once('<') {
        Some((path, rest)) => (path, Some(format!("<{rest}"))),
        None => (trait_ty, None),
    };
    let mut segs: Vec<&str> = path.split("::").filter(|s| !s.is_empty()).collect();
    // `core::ops::drop::Drop` → `core::ops::Drop`,
    // `core::ops::deref::DerefMut` → `core::ops::DerefMut`. Do not collapse
    // `core::borrow::Borrow` (`core::Borrow` is not a path).
    if segs.len() >= 4 {
        let parent = segs[segs.len() - 2];
        let grand = segs[segs.len() - 3];
        if grand == "ops"
            && parent
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_lowercase())
        {
            segs.remove(segs.len() - 2);
        }
    }
    let collapsed = segs.join("::");
    match args {
        Some(args) => format!("{collapsed}{args}"),
        None => collapsed,
    }
}

/// Charon puts Self first on a trait's type args. UFCS is
/// `<Self as Trait<Rest>>`.
fn strip_trait_self_arg(trait_ty: &str, self_ty: &str) -> String {
    let Some((path, rest)) = trait_ty.split_once('<') else {
        return trait_ty.to_string();
    };
    if !rest.ends_with('>') {
        return trait_ty.to_string();
    }
    let inner = &rest[..rest.len() - 1];
    let args = split_top_level_args(inner);
    if args.is_empty() {
        return trait_ty.to_string();
    }
    let first = args[0].trim();
    let self_ident = last_type_ident(self_ty);
    let first_ident = last_type_ident(first);
    let is_self = first == self_ty
        || first.ends_with(self_ty)
        || self_ty.ends_with(first)
        || (!self_ident.is_empty() && self_ident == first_ident);
    if !is_self {
        return trait_ty.to_string();
    }
    if args.len() == 1 {
        path.to_string()
    } else {
        format!(
            "{path}<{}>",
            args[1..]
                .iter()
                .map(|arg| arg.trim())
                .collect::<Vec<_>>()
                .join(", ")
        )
    }
}

fn last_type_ident(ty: &str) -> &str {
    let path = ty.split('<').next().unwrap_or(ty).trim();
    path.rsplit("::").next().unwrap_or(path)
}

fn split_top_level_args(inner: &str) -> Vec<&str> {
    let mut args = Vec::new();
    let mut start = 0;
    let mut depth: usize = 0;
    for (i, c) in inner.char_indices() {
        match c {
            '<' | '(' | '[' => depth += 1,
            '>' | ')' | ']' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                args.push(&inner[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    args.push(&inner[start..]);
    args
}

/// Charon names `Layout` at `core::alloc::layout::Layout`. The `layout`
/// module is private; rustc re-exports `Layout` / `LayoutError` from
/// `core::alloc` (`pub use self::layout::{Layout, LayoutError}`).
fn collapse_private_alloc_layout_module(segs: &mut Vec<String>) {
    if segs.len() >= 3 {
        let parent = segs.len() - 2;
        if segs[parent] == "layout" && segs[parent - 1] == "alloc" {
            segs.remove(parent);
        }
    }
}

/// Host crates link `std`, which re-exports `alloc`. Charon names the
/// `alloc` crate; rustc does not inject it as an implicit extern, so a
/// turbofish `::<alloc::string::String>` fails in the include. Collapsed
/// `alloc::layout::Layout` is `std::alloc::Layout`.
fn rewrite_alloc_crate_head(segs: &mut Vec<String>) {
    if segs.first().map(String::as_str) != Some("alloc") {
        return;
    }
    if segs.len() == 2 && matches!(segs[1].as_str(), "Layout" | "LayoutError") {
        segs[0] = "std".to_string();
        segs.insert(1, "alloc".to_string());
        return;
    }
    segs[0] = "std".to_string();
}

/// Charon names `CString` at `alloc::ffi::c_str::CString`. The `c_str`
/// module is private; rustc re-exports `CString` from `ffi`
/// (`pub use self::c_str::CString`).
fn collapse_private_ffi_c_str_module(segs: &mut Vec<String>) {
    if segs.len() >= 3 {
        let parent = segs.len() - 2;
        if segs[parent] == "c_str" && segs[parent - 1] == "ffi" {
            segs.remove(parent);
        }
    }
}

/// Charon names `HashMap` at `std::collections::hash::map::HashMap`.
/// `std::collections::hash` is private; the public modules are `hash_map`
/// and `hash_set` (`pub use hash_map::HashMap`).
fn collapse_private_collections_hash_module(segs: &mut Vec<String>) {
    if segs.len() < 4 {
        return;
    }
    for i in 0..segs.len() - 3 {
        if segs[i] == "collections"
            && segs[i + 1] == "hash"
            && matches!(segs[i + 2].as_str(), "map" | "set")
        {
            let joined = format!("hash_{}", segs[i + 2]);
            segs[i + 1] = joined;
            segs.remove(i + 2);
            return;
        }
    }
}

fn rewrite_path_segs(segs: &[String], owner_crate: &str) -> Result<String, GenericSkip> {
    if segs.is_empty() {
        return Err(GenericSkip::Unspellable);
    }
    let mut segs = segs.to_vec();
    collapse_private_alloc_layout_module(&mut segs);
    collapse_private_ffi_c_str_module(&mut segs);
    collapse_private_collections_hash_module(&mut segs);
    rewrite_alloc_crate_head(&mut segs);
    if segs[0] == owner_crate {
        let mut out = String::from("crate");
        for seg in &segs[1..] {
            out.push_str("::");
            out.push_str(rust_path_seg(seg).as_str());
        }
        return Ok(out);
    }
    let head = crate_import_name(&segs[0]);
    let mut out = rust_path_seg(head);
    for seg in &segs[1..] {
        out.push_str("::");
        out.push_str(rust_path_seg(seg).as_str());
    }
    Ok(out)
}

/// Cargo `[dependencies]` names that differ from Charon's crate ident.
fn crate_import_name(name: &str) -> &str {
    match name {
        "rustpython_sre_engine" => "sre_engine",
        "rustpython_ruff_text_size" => "ruff_text_size",
        other => other,
    }
}

fn rust_path_seg(seg: &str) -> String {
    // `crate`/`self`/`Self`/`super` are path keywords and cannot be raw idents.
    if is_rust_keyword(seg) && !matches!(seg, "crate" | "self" | "Self" | "super") {
        format!("r#{seg}")
    } else {
        seg.to_string()
    }
}

fn is_rust_keyword(seg: &str) -> bool {
    matches!(
        seg,
        "abstract"
            | "as"
            | "async"
            | "await"
            | "become"
            | "box"
            | "break"
            | "const"
            | "continue"
            | "crate"
            | "do"
            | "dyn"
            | "else"
            | "enum"
            | "extern"
            | "false"
            | "final"
            | "fn"
            | "for"
            | "gen"
            | "if"
            | "impl"
            | "in"
            | "let"
            | "loop"
            | "macro"
            | "match"
            | "mod"
            | "move"
            | "mut"
            | "override"
            | "priv"
            | "pub"
            | "ref"
            | "return"
            | "self"
            | "Self"
            | "static"
            | "struct"
            | "super"
            | "trait"
            | "true"
            | "try"
            | "type"
            | "typeof"
            | "unsafe"
            | "unsized"
            | "use"
            | "virtual"
            | "where"
            | "while"
            | "yield"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::SymbolicTargetDecl;

    fn int64() -> TyShape {
        TyShape::Int {
            signed: true,
            bits: 64,
            pointer_sized: false,
        }
    }

    fn raw_ptr() -> TyShape {
        TyShape::RawPtr {
            mutable: true,
            sized: true,
            pointee: Box::new(TyShape::Adt {
                path: "pyre_object::pyobject::PyObject".to_string(),
                args: Vec::new(),
                unsized_pointee_field: false,
            }),
        }
    }

    fn u8_ty() -> TyShape {
        TyShape::Int {
            signed: false,
            bits: 8,
            pointer_sized: false,
        }
    }

    fn str_ref() -> TyShape {
        TyShape::Ref {
            mutable: false,
            sized: false,
            pointee: Box::new(TyShape::Str),
        }
    }

    fn slice_ref(elem: TyShape) -> TyShape {
        TyShape::Ref {
            mutable: false,
            sized: false,
            pointee: Box::new(TyShape::Slice {
                elem: Box::new(elem),
            }),
        }
    }

    fn wtf8buf() -> TyShape {
        TyShape::Adt {
            path: "rustpython_wtf8::Wtf8Buf".to_string(),
            args: Vec::new(),
            unsized_pointee_field: false,
        }
    }

    fn wtf8_ref() -> TyShape {
        TyShape::Ref {
            mutable: false,
            sized: false,
            pointee: Box::new(TyShape::Adt {
                path: "rustpython_wtf8::Wtf8".to_string(),
                args: Vec::new(),
                unsized_pointee_field: false,
            }),
        }
    }

    fn usize_ty() -> TyShape {
        TyShape::Int {
            signed: false,
            bits: 64,
            pointer_sized: true,
        }
    }

    fn option_scalar_str(wtf8: bool, owned: bool) -> ResultConversion {
        ResultConversion::OptionScalar {
            none_word: 0,
            some: Box::new(ResultConversion::StringToStr { wtf8, owned }),
        }
    }

    fn pyerror() -> TyShape {
        TyShape::adt(PYERROR_PATH, Vec::new())
    }

    fn result_of(ok: TyShape) -> TyShape {
        result_of_err(ok, pyerror())
    }

    fn result_of_err(ok: TyShape, err: TyShape) -> TyShape {
        TyShape::adt(RESULT_PATH, vec![ok, err])
    }

    fn adt_leaf_ty(path: &str) -> TyShape {
        TyShape::adt(path, Vec::new())
    }

    fn decl(inputs: Vec<TyShape>, output: TyShape, is_method: bool) -> SymbolicTargetDecl {
        SymbolicTargetDecl {
            public: true,
            is_local: true,
            is_generic: false,
            is_method,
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
        }
    }

    fn target(
        abi: &str,
        decl: SymbolicTargetDecl,
        lowered: LoweredSignature,
        exception_transformed: bool,
    ) -> SymbolicFnaddrTarget {
        SymbolicFnaddrTarget {
            path: "example::item".to_string(),
            abi: Some(abi.to_string()),
            lowered: Some(lowered),
            exception_transformed,
            decl: Some(decl),
            ..Default::default()
        }
    }

    #[test]
    fn erased_arg_consumes_no_slot() {
        let plan = plan_adapter(&target(
            "w>w",
            decl(vec![TyShape::Unit, int64()], int64(), false),
            LoweredSignature {
                args: vec!['i'],
                result: 'i',
                exception_transformed: false,
                source_params: Some(vec![
                    SourceParamSlot::Erased,
                    SourceParamSlot::Word { class: 'i' },
                ]),
            },
            false,
        ))
        .expect("erased unit plus one word");
        assert_eq!(
            plan.args
                .iter()
                .map(|arg| arg.conversion.clone())
                .collect::<Vec<_>>(),
            vec![ArgConversion::Erased, ArgConversion::Word]
        );
        assert_eq!(plan.arg_abi, "w");
        assert_eq!(plan.result, ResultConversion::Word);
        assert!(plan.roots.slots.is_empty());
    }

    #[test]
    fn receiver_method_consumes_one_slot() {
        let recv = TyShape::Ref {
            mutable: false,
            sized: true,
            pointee: Box::new(TyShape::Adt {
                path: "example::W_Owner".to_string(),
                args: Vec::new(),
                unsized_pointee_field: false,
            }),
        };
        let plan = plan_adapter(&target(
            "ww>v",
            decl(vec![recv, int64()], TyShape::Unit, true),
            LoweredSignature {
                args: vec!['r', 'i'],
                result: 'v',
                exception_transformed: false,
                source_params: Some(vec![
                    SourceParamSlot::Receiver { class: 'r' },
                    SourceParamSlot::Word { class: 'i' },
                ]),
            },
            false,
        ))
        .expect("receiver plus word");
        match &plan.args[0].conversion {
            ArgConversion::Receiver {
                by_ref,
                mutable,
                inner,
            } => {
                assert!(*by_ref);
                assert!(!*mutable);
                assert_eq!(inner.as_ref(), &ArgConversion::GcRef { rooted: true });
            }
            other => panic!("expected Receiver, got {other:?}"),
        }
        assert_eq!(plan.args[1].conversion, ArgConversion::Word);
        assert_eq!(plan.roots.slots, vec![0]);
        assert_eq!(plan.result, ResultConversion::Void);
    }

    #[test]
    fn borrowed_scalar_adt_is_payload_word_not_address() {
        let scope = |mutable| TyShape::BorrowedScalarAdt {
            mutable,
            path: "pyre_object::gc_roots::RootScope".to_string(),
        };
        let shared = plan_adapter(&target(
            "w>w",
            decl(vec![scope(false)], usize_ty(), true),
            LoweredSignature {
                args: vec!['i'],
                result: 'i',
                exception_transformed: false,
                source_params: Some(vec![SourceParamSlot::Receiver { class: 'i' }]),
            },
            false,
        ))
        .expect("RootScope::base receiver");
        assert_eq!(
            shared.args[0].conversion,
            ArgConversion::BorrowedScalarAdt {
                mutable: false,
                gc: false,
                path: "pyre_object::gc_roots::RootScope".to_string(),
            }
        );
        assert_eq!(shared.arg_abi, "w");
        assert_eq!(shared.result_abi, 'w');
        assert!(shared.roots.slots.is_empty());

        let exclusive = plan_adapter(&target(
            "w>v",
            decl(vec![scope(true)], TyShape::Unit, false),
            LoweredSignature {
                args: vec!['i'],
                result: 'v',
                exception_transformed: false,
                source_params: Some(vec![SourceParamSlot::Word { class: 'i' }]),
            },
            false,
        ))
        .expect("exclusive BorrowedScalarAdt arg");
        assert_eq!(
            exclusive.args[0].conversion,
            ArgConversion::BorrowedScalarAdt {
                mutable: true,
                gc: false,
                path: "pyre_object::gc_roots::RootScope".to_string(),
            }
        );
        assert_eq!(exclusive.arg_abi, "w");
        assert_eq!(exclusive.result_abi, 'v');
    }

    #[test]
    fn borrowed_transparent_gc_wrapper_is_class_r_and_pinned() {
        let key = TyShape::BorrowedScalarAdt {
            mutable: false,
            path: "dictmultiobject::ObjectKey".to_string(),
        };
        let plan = plan_adapter(&target(
            "w>w",
            decl(vec![key], usize_ty(), false),
            LoweredSignature {
                args: vec!['r'],
                result: 'i',
                exception_transformed: false,
                source_params: Some(vec![SourceParamSlot::Word { class: 'r' }]),
            },
            false,
        ))
        .expect("ObjectKey-shaped payload word");
        assert_eq!(
            plan.args[0].conversion,
            ArgConversion::BorrowedScalarAdt {
                mutable: false,
                gc: true,
                path: "dictmultiobject::ObjectKey".to_string(),
            }
        );
        assert_eq!(plan.arg_abi, "w");
        assert_eq!(plan.result_abi, 'w');
        assert_eq!(plan.roots.slots, vec![0]);
    }

    #[test]
    fn borrowed_fieldless_enum_is_class_i_unpinned() {
        let tag = TyShape::BorrowedScalarAdt {
            mutable: false,
            path: "fixture::FieldlessEnum".to_string(),
        };
        let plan = plan_adapter(&target(
            "w>w",
            decl(vec![tag], usize_ty(), false),
            LoweredSignature {
                args: vec!['i'],
                result: 'i',
                exception_transformed: false,
                source_params: Some(vec![SourceParamSlot::Word { class: 'i' }]),
            },
            false,
        ))
        .expect("fieldless-enum payload word");
        assert_eq!(
            plan.args[0].conversion,
            ArgConversion::BorrowedScalarAdt {
                mutable: false,
                gc: false,
                path: "fixture::FieldlessEnum".to_string(),
            }
        );
        assert_eq!(plan.arg_abi, "w");
        assert_eq!(plan.result_abi, 'w');
        assert!(plan.roots.slots.is_empty());
    }

    #[test]
    fn frame_anchor_ref_is_frame_word_not_address() {
        let recv = TyShape::Ref {
            mutable: false,
            sized: true,
            pointee: Box::new(TyShape::Adt {
                path: "eval::FrameAnchor".to_string(),
                args: Vec::new(),
                unsized_pointee_field: false,
            }),
        };
        let plan = plan_adapter(&target(
            "w>v",
            decl(vec![recv], TyShape::Unit, true),
            LoweredSignature {
                args: vec!['r'],
                result: 'v',
                exception_transformed: false,
                source_params: Some(vec![SourceParamSlot::Receiver { class: 'r' }]),
            },
            false,
        ))
        .expect("&FrameAnchor receiver");
        assert_eq!(
            plan.args[0].conversion,
            ArgConversion::FrameAnchorWord {
                by_ref: true,
                mutable: false,
                path: "eval::FrameAnchor".to_string(),
            }
        );
        assert_eq!(plan.arg_abi, "w");
        assert_eq!(plan.result_abi, 'v');
        assert!(plan.roots.slots.is_empty());
    }

    #[test]
    fn non_object_receiver_is_not_pinned() {
        let recv = TyShape::Ref {
            mutable: false,
            sized: true,
            pointee: Box::new(TyShape::Adt {
                path: "pyre_interpreter::baseobjspace::ObjSpace".to_string(),
                args: Vec::new(),
                unsized_pointee_field: false,
            }),
        };
        let plan = plan_adapter(&target(
            "w>w",
            decl(vec![recv], int64(), true),
            LoweredSignature {
                args: vec!['r'],
                result: 'i',
                exception_transformed: false,
                source_params: Some(vec![SourceParamSlot::Receiver { class: 'r' }]),
            },
            false,
        ))
        .expect("ObjSpace receiver is a word");
        match &plan.args[0].conversion {
            ArgConversion::Receiver { inner, .. } => {
                assert_eq!(inner.as_ref(), &ArgConversion::GcRef { rooted: false });
            }
            other => panic!("expected Receiver, got {other:?}"),
        }
        assert!(plan.roots.slots.is_empty());
    }

    #[test]
    fn result_gcref_pyerror_is_exception_transformed() {
        let plan = plan_adapter(&target(
            "w>w",
            decl(vec![raw_ptr()], result_of(raw_ptr()), false),
            LoweredSignature {
                args: vec!['r'],
                result: 'r',
                exception_transformed: true,
                source_params: Some(vec![SourceParamSlot::Word { class: 'r' }]),
            },
            true,
        ))
        .expect("Result<GcRef, PyError>");
        assert_eq!(
            plan.result,
            ResultConversion::ExceptionTransformed {
                ok: Box::new(ResultConversion::GcRef),
                class: 'r',
            }
        );
        assert_eq!(
            plan.args[0].conversion,
            ArgConversion::GcRef { rooted: true }
        );
        assert_eq!(plan.roots.slots, vec![0]);
    }

    #[test]
    fn result_i64_pyerror_is_exception_transformed() {
        let plan = plan_adapter(&target(
            ">w",
            decl(Vec::new(), result_of(int64()), false),
            LoweredSignature {
                args: Vec::new(),
                result: 'i',
                exception_transformed: true,
                source_params: Some(Vec::new()),
            },
            true,
        ))
        .expect("Result<i64, PyError>");
        assert_eq!(
            plan.result,
            ResultConversion::ExceptionTransformed {
                ok: Box::new(ResultConversion::Word),
                class: 'i',
            }
        );
        assert!(plan.args.is_empty());
        assert!(plan.roots.slots.is_empty());
    }

    #[test]
    fn arity_mismatch_is_rejected() {
        let err = plan_adapter(&target(
            "w>w",
            decl(vec![int64(), int64()], int64(), false),
            LoweredSignature {
                args: vec!['i'],
                result: 'i',
                exception_transformed: false,
                source_params: Some(vec![
                    SourceParamSlot::Word { class: 'i' },
                    SourceParamSlot::Word { class: 'i' },
                ]),
            },
            false,
        ))
        .expect_err("two source words vs one ABI char");
        assert_eq!(err, "arity");
    }

    fn typeidcell_ref() -> TyShape {
        TyShape::Ref {
            mutable: false,
            sized: true,
            pointee: Box::new(TyShape::Adt {
                path: "pyre_object::lltype::TypeIdCell".to_string(),
                args: Vec::new(),
                unsized_pointee_field: false,
            }),
        }
    }

    fn u32_ty() -> TyShape {
        TyShape::Int {
            signed: false,
            bits: 32,
            pointer_sized: false,
        }
    }

    /// `TypeIdCell::get(&self) -> u32` with a Ref calldescr: the adapter
    /// would return the GC tid as a GCREF (`memoryview.view == 0x2`).
    #[test]
    fn typeidcell_get_ref_calldescr_is_int_as_ref() {
        let output = u32_ty();
        let err = plan_adapter(&target(
            "w>w",
            decl(vec![typeidcell_ref()], output.clone(), true),
            LoweredSignature {
                args: vec!['r'],
                result: 'r',
                exception_transformed: false,
                source_params: Some(vec![SourceParamSlot::Receiver { class: 'r' }]),
            },
            false,
        ))
        .expect_err("u32 result is not a GCREF");
        assert_eq!(err, "ret-shape");
        assert_eq!(result_reject_detail(&output), "int-as-ref");
    }

    /// `history.py` `getkind`: raw `Ptr(FuncType)` is `"int"`, one `w` word.
    #[test]
    fn fnptr_result_is_one_int_word() {
        let plan = plan_adapter(&target(
            ">w",
            decl(Vec::new(), TyShape::FnPtr, false),
            LoweredSignature {
                args: Vec::new(),
                result: 'i',
                exception_transformed: false,
                source_params: Some(Vec::new()),
            },
            false,
        ))
        .expect("function-pointer result is one int word");
        assert_eq!(plan.result, ResultConversion::FnPtr);
        assert_eq!(plan.result_abi, 'w');
    }

    #[test]
    fn other_result_stays_ret_shape() {
        let err = plan_adapter(&target(
            ">w",
            decl(Vec::new(), TyShape::Other, false),
            LoweredSignature {
                args: Vec::new(),
                result: 'i',
                exception_transformed: false,
                source_params: Some(Vec::new()),
            },
            false,
        ))
        .expect_err("Never / TraitType stay unpublished");
        assert_eq!(err, "ret-shape");
    }

    #[test]
    fn typeidcell_get_int_calldescr_is_word() {
        let plan = plan_adapter(&target(
            "w>w",
            decl(vec![typeidcell_ref()], u32_ty(), true),
            LoweredSignature {
                args: vec!['r'],
                result: 'i',
                exception_transformed: false,
                source_params: Some(vec![SourceParamSlot::Receiver { class: 'r' }]),
            },
            false,
        ))
        .expect("u32 result with 'i' is a word");
        assert_eq!(plan.result, ResultConversion::Word);
    }

    #[test]
    fn bool_result_with_ref_calldescr_is_int_as_ref() {
        let err = plan_adapter(&target(
            "w>w",
            decl(vec![raw_ptr()], TyShape::Bool, false),
            LoweredSignature {
                args: vec!['r'],
                result: 'r',
                exception_transformed: false,
                source_params: Some(vec![SourceParamSlot::Word { class: 'r' }]),
            },
            false,
        ))
        .expect_err("bool result is not a GCREF");
        assert_eq!(err, "ret-shape");
        assert_eq!(result_reject_detail(&TyShape::Bool), "int-as-ref");
    }

    #[test]
    fn scalar_int_arg_with_ref_calldescr_is_arg_shape() {
        let err = plan_adapter(&target(
            "w>w",
            decl(vec![int64()], int64(), false),
            LoweredSignature {
                args: vec!['r'],
                result: 'i',
                exception_transformed: false,
                source_params: Some(vec![SourceParamSlot::Word { class: 'r' }]),
            },
            false,
        ))
        .expect_err("i64 argument is not a GCREF");
        assert_eq!(err, "arg-shape");
        assert_eq!(
            arg_reject_detail(&target(
                "w>w",
                decl(vec![int64()], int64(), false),
                LoweredSignature {
                    args: vec!['r'],
                    result: 'i',
                    exception_transformed: false,
                    source_params: Some(vec![SourceParamSlot::Word { class: 'r' }]),
                },
                false,
            )),
            "arg-int-as-ref"
        );
    }

    #[test]
    fn fat_pointer_source_param_stays_arity() {
        let err = plan_adapter(&target(
            "ww>w",
            decl(vec![TyShape::Other], int64(), false),
            LoweredSignature {
                args: vec!['i', 'i'],
                result: 'i',
                exception_transformed: false,
                source_params: None,
            },
            false,
        ))
        .expect_err("one fat source param vs two ABI chars");
        assert_eq!(err, "arity");
    }

    fn owner_recv() -> TyShape {
        TyShape::Ref {
            mutable: false,
            sized: true,
            pointee: Box::new(TyShape::Adt {
                path: "example::W_Owner".to_string(),
                args: Vec::new(),
                unsized_pointee_field: false,
            }),
        }
    }

    fn dyn_ref() -> TyShape {
        TyShape::Ref {
            mutable: false,
            sized: false,
            pointee: Box::new(TyShape::Other),
        }
    }

    fn dyn_raw_ptr() -> TyShape {
        TyShape::RawPtr {
            mutable: false,
            sized: false,
            pointee: Box::new(TyShape::Other),
        }
    }

    /// `bytes_like_data` / `w_bytearray_data`: FunDecl one source word,
    /// calldescr `ww>w` from `ret_len_slot` (`flowcontext.rs`).
    #[test]
    fn slice_return_consumes_ret_len_slot() {
        let plan = plan_adapter(&target(
            "ww>w",
            decl(vec![raw_ptr()], slice_ref(u8_ty()), false),
            LoweredSignature {
                args: vec!['r', 'i'],
                result: 'i',
                exception_transformed: false,
                source_params: Some(vec![SourceParamSlot::Word { class: 'r' }]),
            },
            false,
        ))
        .expect("slice return plants ret_len_slot");
        assert_eq!(plan.args.len(), 1);
        assert_eq!(
            plan.args[0].conversion,
            ArgConversion::GcRef { rooted: true }
        );
        assert_eq!(
            plan.result,
            ResultConversion::SliceOut {
                elem: SliceElem::Primitive("u8"),
            }
        );
        assert_eq!(plan.arg_abi, "ww");
        assert_eq!(plan.result_abi, 'w');
    }

    /// [`residual_result_stores_ret_len`] and [`plan_adapter`] answer from
    /// one conversion: a result the first refuses gets no adapter.
    #[test]
    fn a_result_without_a_length_store_has_no_adapter() {
        let option_slice = TyShape::Adt {
            path: "core::option::Option".to_string(),
            args: vec![slice_ref(u8_ty())],
            unsized_pointee_field: false,
        };
        let aggregate_slice = slice_ref(TyShape::Adt {
            path: "example::Wide".to_string(),
            args: Vec::new(),
            unsized_pointee_field: false,
        });
        for (output, stores) in [
            (slice_ref(u8_ty()), true),
            (dyn_ref(), true),
            (
                TyShape::Ref {
                    mutable: false,
                    sized: false,
                    pointee: Box::new(TyShape::Dyn),
                },
                true,
            ),
            (option_slice, false),
            (aggregate_slice, false),
        ] {
            assert_eq!(
                residual_result_stores_ret_len(&output),
                stores,
                "{output:?}"
            );
            let plan = plan_adapter(&target(
                "ww>w",
                decl(vec![raw_ptr()], output.clone(), false),
                LoweredSignature {
                    args: vec!['r', 'i'],
                    result: 'i',
                    exception_transformed: false,
                    source_params: Some(vec![SourceParamSlot::Word { class: 'r' }]),
                },
                false,
            ));
            assert_eq!(plan.is_ok(), stores, "{output:?}: {plan:?}");
        }
    }

    #[test]
    fn method_slice_return_consumes_ret_len_slot() {
        let plan = plan_adapter(&target(
            "ww>w",
            decl(vec![owner_recv()], slice_ref(u8_ty()), true),
            LoweredSignature {
                args: vec!['r', 'i'],
                result: 'i',
                exception_transformed: false,
                source_params: Some(vec![SourceParamSlot::Receiver { class: 'r' }]),
            },
            false,
        ))
        .expect("method slice return plants ret_len_slot");
        match &plan.args[0].conversion {
            ArgConversion::Receiver { inner, .. } => {
                assert_eq!(inner.as_ref(), &ArgConversion::GcRef { rooted: true });
            }
            other => panic!("expected Receiver, got {other:?}"),
        }
        assert_eq!(
            plan.result,
            ResultConversion::SliceOut {
                elem: SliceElem::Primitive("u8"),
            }
        );
    }

    #[test]
    fn fat_dyn_return_consumes_ret_len_slot() {
        let plan = plan_adapter(&target(
            "ww>w",
            decl(vec![raw_ptr()], dyn_ref(), false),
            LoweredSignature {
                args: vec!['r', 'i'],
                result: 'i',
                exception_transformed: false,
                source_params: Some(vec![SourceParamSlot::Word { class: 'r' }]),
            },
            false,
        ))
        .expect("fat dyn return plants ret_len_slot");
        assert_eq!(plan.result, ResultConversion::FatDynOut);
        assert_eq!(plan.arg_abi, "ww");
    }

    #[test]
    fn canonical_dyn_raw_ptr_return_consumes_ret_len_slot() {
        let plan = plan_adapter(&target(
            "ww>w",
            decl(vec![raw_ptr()], dyn_raw_ptr(), false),
            LoweredSignature {
                args: vec!['r', 'i'],
                result: 'i',
                exception_transformed: false,
                source_params: Some(vec![SourceParamSlot::Word { class: 'r' }]),
            },
            false,
        ))
        .expect("*const dyn Trait plants ret_len_slot");
        assert_eq!(plan.result, ResultConversion::FatDynOut);
    }

    /// STR-view `&str` is one word when the calldescr has no extra slot
    /// (`ret_len_slot_index` of a transparent STR-pointer wrapper).
    #[test]
    fn str_ref_result_without_ret_len_slot_is_string_to_str() {
        let plan = plan_adapter(&target(
            "w>w",
            decl(vec![raw_ptr()], str_ref(), false),
            LoweredSignature {
                args: vec!['r'],
                result: 'r',
                exception_transformed: false,
                source_params: Some(vec![SourceParamSlot::Word { class: 'r' }]),
            },
            false,
        ))
        .expect("&str without ret_len_slot is STR");
        assert_eq!(
            plan.result,
            ResultConversion::StringToStr {
                wtf8: false,
                owned: false,
            }
        );
        assert_eq!(plan.arg_abi, "w");
    }

    /// Reconstructed portal graph: `cheap_source_params` saw only untagged
    /// Inputs and recorded `source_params: []` against a nonempty FunDecl.
    #[test]
    fn empty_source_params_vs_fundecl_is_reconstructed_arity() {
        let target = target(
            "www>w",
            decl(vec![raw_ptr(), raw_ptr(), raw_ptr()], raw_ptr(), false),
            LoweredSignature {
                args: vec!['r', 'r', 'r'],
                result: 'r',
                exception_transformed: true,
                source_params: Some(Vec::new()),
            },
            true,
        );
        let err = plan_adapter(&target).expect_err("portal reconstruction");
        assert_eq!(err, "arity");
        assert_eq!(arity_reject_detail(&target), "reconstructed");
    }

    #[test]
    fn slice_return_without_extra_abi_slot_is_arity() {
        let err = plan_adapter(&target(
            "w>w",
            decl(vec![raw_ptr()], slice_ref(u8_ty()), false),
            LoweredSignature {
                args: vec!['r'],
                result: 'i',
                exception_transformed: false,
                source_params: Some(vec![SourceParamSlot::Word { class: 'r' }]),
            },
            false,
        ))
        .expect_err("slice FunDecl vs one-word calldescr");
        assert_eq!(err, "ret-shape");
    }

    /// Fat `&[u8]` argument without a trusted overlay stays arity. Expanding
    /// it to two words would guess (`&str` is one STR word).
    #[test]
    fn fat_arg_without_overlay_is_reconstructed_arity() {
        let mut target = target(
            "www>w",
            decl(
                vec![owner_recv(), slice_ref(u8_ty())],
                result_of(int64()),
                true,
            ),
            LoweredSignature {
                args: vec!['r', 'i', 'i'],
                result: 'i',
                exception_transformed: true,
                source_params: None,
            },
            true,
        );
        target.identity.synthetic = Some("write_bytes".to_string());
        let err = plan_adapter(&target).expect_err("fat arg without overlay");
        assert_eq!(err, "arity");
        assert_eq!(arity_reject_detail(&target), "reconstructed");
    }

    #[test]
    fn str_word_is_rstr_payload() {
        let plan = plan_adapter(&target(
            "ww>w",
            decl(vec![raw_ptr(), str_ref()], result_of(raw_ptr()), false),
            LoweredSignature {
                args: vec!['r', 'r'],
                result: 'r',
                exception_transformed: true,
                source_params: Some(vec![
                    SourceParamSlot::Word { class: 'r' },
                    SourceParamSlot::Word { class: 'r' },
                ]),
            },
            true,
        ))
        .expect("&str is one STR word");
        assert_eq!(
            plan.args[1].conversion,
            ArgConversion::Str {
                wtf8: false,
                copy_owned: true,
            }
        );
        assert_eq!(plan.arg_abi, "ww");
        assert_eq!(plan.roots.slots, vec![0]);
    }

    #[test]
    fn object_gcarray_slice_is_one_ref_word() {
        let plan = plan_adapter(&target(
            "ww>w",
            decl(
                vec![raw_ptr(), slice_ref(raw_ptr())],
                result_of(raw_ptr()),
                false,
            ),
            LoweredSignature {
                args: vec!['r', 'r'],
                result: 'r',
                exception_transformed: true,
                source_params: Some(vec![
                    SourceParamSlot::Word { class: 'r' },
                    SourceParamSlot::Word { class: 'r' },
                ]),
            },
            true,
        ))
        .expect("&[PyObjectRef] is one GcArray word");
        assert_eq!(
            plan.args[1].conversion,
            ArgConversion::GcArraySlice {
                elem: SliceElem::Object,
                copy_owned: true,
            }
        );
        assert_eq!(plan.roots.slots, vec![0, 1]);
    }

    #[test]
    fn raw_byte_slice_is_ptr_len_pair() {
        let plan = plan_adapter(&target(
            "ww>v",
            decl(vec![slice_ref(u8_ty())], TyShape::Unit, false),
            LoweredSignature {
                args: vec!['i', 'i'],
                result: 'v',
                exception_transformed: false,
                source_params: Some(vec![SourceParamSlot::Fat {
                    data: 'i',
                    len: 'i',
                }]),
            },
            false,
        ))
        .expect("&[u8] (ptr, len) pair");
        assert_eq!(
            plan.args[0].conversion,
            ArgConversion::RawSlice {
                elem: SliceElem::Primitive("u8"),
                mutable: false,
            }
        );
        assert!(plan.roots.slots.is_empty());
    }

    #[test]
    fn owned_wtf8buf_is_one_str_word() {
        let plan = plan_adapter(&target(
            "w>w",
            decl(vec![wtf8buf()], raw_ptr(), false),
            LoweredSignature {
                args: vec!['r'],
                result: 'r',
                exception_transformed: false,
                source_params: Some(vec![SourceParamSlot::Word { class: 'r' }]),
            },
            false,
        ))
        .expect("Wtf8Buf is one STR word");
        assert_eq!(
            plan.args[0].conversion,
            ArgConversion::OwnedStr { wtf8: true }
        );
        assert!(plan.roots.slots.is_empty());
    }

    #[test]
    fn gc_element_raw_slice_is_rejected() {
        let err = plan_adapter(&target(
            "ww>v",
            decl(vec![slice_ref(raw_ptr())], TyShape::Unit, false),
            LoweredSignature {
                args: vec!['i', 'i'],
                result: 'v',
                exception_transformed: false,
                source_params: Some(vec![SourceParamSlot::Fat {
                    data: 'i',
                    len: 'i',
                }]),
            },
            false,
        ))
        .expect_err("GC-element raw slice");
        assert_eq!(err, "arg-shape");
        assert_eq!(
            arg_reject_detail(&target(
                "ww>v",
                decl(vec![slice_ref(raw_ptr())], TyShape::Unit, false),
                LoweredSignature {
                    args: vec!['i', 'i'],
                    result: 'v',
                    exception_transformed: false,
                    source_params: Some(vec![SourceParamSlot::Fat {
                        data: 'i',
                        len: 'i',
                    }]),
                },
                false,
            )),
            "arg-gc-raw-slice"
        );
    }

    fn arg_shape_target(
        abi: &str,
        input: TyShape,
        slot: SourceParamSlot,
        arg_class: char,
        result: char,
    ) -> SymbolicFnaddrTarget {
        target(
            abi,
            decl(vec![input], int64(), false),
            LoweredSignature {
                args: vec![arg_class],
                result,
                exception_transformed: false,
                source_params: Some(vec![slot]),
            },
            false,
        )
    }

    fn arg_shape_target_copy(
        abi: &str,
        input: TyShape,
        slot: SourceParamSlot,
        arg_class: char,
        result: char,
    ) -> SymbolicFnaddrTarget {
        let mut t = arg_shape_target(abi, input, slot, arg_class, result);
        if let Some(decl) = t.decl.as_mut() {
            decl.inputs_copy = vec![true; decl.inputs.len()];
        }
        t
    }

    fn assert_arg_shape(t: SymbolicFnaddrTarget, detail: &str) {
        assert_eq!(plan_adapter(&t).expect_err(detail), "arg-shape");
        assert_eq!(arg_reject_detail(&t), detail);
    }

    fn fat_adt_ref(path: &str) -> TyShape {
        TyShape::Ref {
            mutable: false,
            sized: true,
            pointee: Box::new(TyShape::adt_fat(path, Vec::new())),
        }
    }

    #[test]
    fn fat_layout_adt_arg_is_refused() {
        for path in [
            "fixture::HolderStr",
            "fixture::HolderSlice",
            "fixture::HolderWtf8",
        ] {
            let err = plan_adapter(&arg_shape_target(
                "w>w",
                fat_adt_ref(path),
                SourceParamSlot::Word { class: 'r' },
                'r',
                'i',
            ));
            assert_eq!(err, Err("arg-fat-layout"), "{path}");
        }
        let by_value = plan_adapter(&arg_shape_target(
            "w>w",
            TyShape::adt_fat("fixture::HolderStr", Vec::new()),
            SourceParamSlot::Word { class: 'r' },
            'r',
            'i',
        ));
        assert_eq!(by_value, Err("arg-fat-layout"));
    }

    #[test]
    fn thin_ptr_adt_arg_is_not_fat_layout() {
        let u64_ref = TyShape::Ref {
            mutable: false,
            sized: true,
            pointee: Box::new(TyShape::Int {
                signed: false,
                bits: 64,
                pointer_sized: false,
            }),
        };
        assert_ne!(
            plan_adapter(&arg_shape_target(
                "w>w",
                u64_ref,
                SourceParamSlot::Word { class: 'i' },
                'i',
                'i',
            )),
            Err("arg-fat-layout")
        );
        assert_ne!(
            plan_adapter(&arg_shape_target(
                "w>w",
                raw_ptr(),
                SourceParamSlot::Word { class: 'r' },
                'r',
                'i',
            )),
            Err("arg-fat-layout")
        );
        assert_ne!(
            plan_adapter(&arg_shape_target(
                "w>w",
                TyShape::adt("fixture::HolderU64", Vec::new()),
                SourceParamSlot::Word { class: 'r' },
                'r',
                'i',
            )),
            Err("arg-fat-layout")
        );
    }

    #[test]
    fn fat_layout_adt_result_is_refused() {
        let err = plan_adapter(&target(
            ">w",
            decl(vec![], fat_adt_ref("fixture::HolderStr"), false),
            LoweredSignature {
                args: vec![],
                result: 'r',
                exception_transformed: false,
                source_params: Some(vec![]),
            },
            false,
        ));
        assert_eq!(err, Err("ret-fat-layout"));
    }

    #[test]
    fn adt_leaf_arg_is_arg_shape() {
        for (path, detail) in [
            ("pyre_interpreter::pyframe::PyFrame", "arg-record-drop"),
            (
                "majit_rlib::rbigint::NumberStringParser",
                "arg-record-by-value",
            ),
            (
                "pyre_interpreter::baseobjspace::delattr_str::closure",
                "arg-closure",
            ),
        ] {
            assert_arg_shape(
                arg_shape_target(
                    "w>w",
                    adt_leaf_ty(path),
                    SourceParamSlot::Word { class: 'r' },
                    'r',
                    'i',
                ),
                detail,
            );
        }
    }

    #[test]
    fn option_raw_ptr_arg_is_gcref_word() {
        let plan = plan_adapter(&arg_shape_target(
            "w>w",
            option_of(raw_ptr()),
            SourceParamSlot::Word { class: 'r' },
            'r',
            'i',
        ))
        .expect("option raw ptr arg");
        match &plan.args[0].conversion {
            ArgConversion::GcRef { rooted: true } => {}
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn gcarray_raw_ptr_arg_is_gcref_word() {
        let ty = TyShape::RawPtr {
            mutable: true,
            sized: true,
            pointee: Box::new(TyShape::adt(
                "pyre_object::object_array::FixedObjectArray",
                Vec::new(),
            )),
        };
        let plan = plan_adapter(&arg_shape_target(
            "w>w",
            ty.clone(),
            SourceParamSlot::Word { class: 'r' },
            'r',
            'i',
        ))
        .expect("gcarray raw ptr arg");
        match &plan.args[0].conversion {
            ArgConversion::GcRef { rooted: true } => {}
            other => panic!("{other:?}"),
        }
        let plan = plan_adapter(&arg_shape_target(
            "w>w",
            option_of(ty),
            SourceParamSlot::Word { class: 'r' },
            'r',
            'i',
        ))
        .expect("option gcarray raw ptr arg");
        match &plan.args[0].conversion {
            ArgConversion::GcRef { rooted: true } => {}
            other => panic!("{other:?}"),
        }
    }

    fn option_of_raw_ptr_to(pointee: TyShape) -> TyShape {
        option_of(TyShape::RawPtr {
            mutable: true,
            sized: true,
            pointee: Box::new(pointee),
        })
    }

    #[test]
    fn option_raw_ptr_to_named_adt_arg_is_pointer_word_in_both_banks() {
        for (class, rooted) in [('r', true), ('i', false)] {
            let plan = plan_adapter(&arg_shape_target_copy(
                "w>w",
                option_of_raw_ptr_to(TyShape::adt("fixture::RawBox", Vec::new())),
                SourceParamSlot::Word { class },
                class,
                'i',
            ))
            .expect("option raw ptr to a named ADT");
            match &plan.args[0].conversion {
                ArgConversion::GcRef { rooted: got } => assert_eq!(*got, rooted, "{class}"),
                other => panic!("{other:?}"),
            }
        }
    }

    /// The graph keeps the tag of these Options, or cannot name the
    /// pointee, so neither bank carries the nullable payload pointer.
    #[test]
    fn option_raw_ptr_arg_without_thin_adt_pointee_is_skipped() {
        for pointee in [
            TyShape::Other,
            TyShape::adt("core::ffi::c_void", Vec::new()),
            u8_ty(),
            raw_ptr(),
        ] {
            for class in ['r', 'i'] {
                assert_arg_shape(
                    arg_shape_target_copy(
                        "w>w",
                        option_of_raw_ptr_to(pointee.clone()),
                        SourceParamSlot::Word { class },
                        class,
                        'i',
                    ),
                    "arg-enum-by-value",
                );
            }
        }
    }

    #[test]
    fn spell_rtyped_copy_ty_collapses_private_alloc_layout_module() {
        assert_eq!(
            spell_rtyped_copy_ty("core::alloc::layout::Layout", "pyre_object", None).unwrap(),
            "core::alloc::Layout"
        );
        assert_eq!(
            spell_instance_arg("core::alloc::layout::LayoutError", "pyre_object").unwrap(),
            "core::alloc::LayoutError"
        );
        assert_eq!(
            spell_instance_arg("alloc::layout::Layout", "pyre_object").unwrap(),
            "std::alloc::Layout"
        );
    }

    #[test]
    fn spell_instance_arg_rewrites_alloc_crate_to_std() {
        assert_eq!(
            spell_instance_arg("alloc::string::String", "pyre_interpreter").unwrap(),
            "std::string::String"
        );
        assert_eq!(
            spell_instance_arg("alloc::vec::Vec<u8>", "pyre_object").unwrap(),
            "std::vec::Vec<u8>"
        );
        assert_eq!(
            spell_instance_arg("alloc::alloc::Global", "pyre_object").unwrap(),
            "std::alloc::Global"
        );
    }

    #[test]
    fn spell_instance_arg_collapses_private_collections_hash_and_drops_global() {
        assert_eq!(
            spell_instance_arg(
                "std::collections::hash::map::HashMap<u8, alloc::ffi::c_str::CString, core::hash::BuildHasherDefault<u32>, alloc::alloc::Global>",
                "pyre_interpreter",
            )
            .unwrap(),
            "std::collections::hash_map::HashMap<u8, std::ffi::CString, core::hash::BuildHasherDefault<u32>>"
        );
        assert_eq!(
            spell_instance_arg(
                "std::collections::hash::set::HashSet<usize, core::hash::BuildHasherDefault<u8>, alloc::alloc::Global>",
                "pyre_object",
            )
            .unwrap(),
            "std::collections::hash_set::HashSet<usize, core::hash::BuildHasherDefault<u8>>"
        );
        assert_eq!(
            spell_instance_arg("alloc::vec::Vec<u8, alloc::alloc::Global>", "pyre_object").unwrap(),
            "std::vec::Vec<u8>"
        );
        assert_eq!(
            spell_instance_arg("Box<[usize], alloc::alloc::Global>", "pyre_object").unwrap(),
            "Box<[usize]>"
        );
    }

    #[test]
    fn public_trait_path_collapses_deref_mut() {
        assert_eq!(
            public_trait_path("core::ops::deref::DerefMut"),
            "core::ops::DerefMut"
        );
        assert_eq!(
            public_trait_path("core::ops::drop::Drop"),
            "core::ops::Drop"
        );
        assert_eq!(
            public_trait_path("core::borrow::Borrow<str>"),
            "core::borrow::Borrow<str>"
        );
    }

    #[test]
    fn spell_rtyped_copy_ty_rejects_untyped_ptr() {
        assert_eq!(
            spell_rtyped_copy_ty("*mut _", "pyre_object", None),
            Err("arg-adt")
        );
        assert_eq!(
            spell_rtyped_copy_ty("core::option::Option<*const _>", "pyre_object", Some(0)),
            Err("arg-adt")
        );
    }

    #[test]
    fn option_usize_arg_is_rtyped_instance() {
        let plan = plan_adapter(&arg_shape_target(
            "w>w",
            option_of(usize_ty()),
            SourceParamSlot::Word { class: 'r' },
            'r',
            'i',
        ))
        .expect("option usize arg");
        match &plan.args[0].conversion {
            ArgConversion::RtypedInstance {
                intern_owner,
                shape: RtypedShape::Option { some },
                rust_path,
            } => {
                assert_eq!(intern_owner, "option::Option<usize>");
                assert_eq!(some.as_ref(), &ResultConversion::Word);
                assert_eq!(rust_path, "core::option::Option<usize>");
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn fieldless_enum_int_arg_is_enum_from_int() {
        let plan = plan_adapter(&arg_shape_target_copy(
            "w>w",
            adt_leaf_ty("pyre_interpreter::objspace::descroperation::CompareOp"),
            SourceParamSlot::Word { class: 'i' },
            'i',
            'i',
        ))
        .expect("fieldless enum arg");
        assert_eq!(plan.args[0].conversion, ArgConversion::EnumFromInt);
    }

    #[test]
    fn noncopy_enum_int_arg_is_arg_enum_by_value() {
        assert_arg_shape(
            arg_shape_target(
                "w>w",
                adt_leaf_ty("pyre_object::setobject::SetUpdateError"),
                SourceParamSlot::Word { class: 'i' },
                'i',
                'i',
            ),
            "arg-enum-by-value",
        );
    }

    #[test]
    fn layout_arg_is_arg_adt() {
        assert_arg_shape(
            arg_shape_target_copy(
                "w>w",
                adt_leaf_ty(LAYOUT_PATH),
                SourceParamSlot::Word { class: 'r' },
                'r',
                'i',
            ),
            "arg-adt",
        );
        assert_arg_shape(
            arg_shape_target_copy(
                "w>w",
                adt_leaf_ty(ALLOC_LAYOUT_PATH),
                SourceParamSlot::Word { class: 'r' },
                'r',
                'i',
            ),
            "arg-adt",
        );
    }

    #[test]
    fn layout_result_is_ret_shape() {
        let output = adt_leaf_ty(LAYOUT_PATH);
        let err = plan_adapter(&target(
            "w>w",
            decl(vec![int64()], output.clone(), false),
            LoweredSignature {
                args: vec!['i'],
                result: 'i',
                exception_transformed: false,
                source_params: Some(vec![SourceParamSlot::Word { class: 'i' }]),
            },
            false,
        ))
        .expect_err("Layout fields are private");
        assert_eq!(err, "ret-shape");
    }

    #[test]
    fn copy_record_arg_is_rtyped_instance() {
        let plan = plan_adapter(&arg_shape_target_copy(
            "w>w",
            adt_leaf_ty("pyre_object::dictmultiobject::ObjectKey"),
            SourceParamSlot::Word { class: 'r' },
            'r',
            'i',
        ))
        .expect("ObjectKey arg");
        match &plan.args[0].conversion {
            ArgConversion::RtypedInstance {
                intern_owner,
                shape: RtypedShape::Record,
                rust_path,
            } => {
                assert_eq!(intern_owner, "dictmultiobject::ObjectKey");
                assert_eq!(rust_path, "pyre_object::dictmultiobject::ObjectKey");
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn generic_noncopy_record_arg_is_rtyped_instance() {
        let ty = TyShape::adt(
            "pyre_object::rordereddict::RDict",
            vec![
                adt_leaf_ty("pyre_object::dictmultiobject::ObjectKey"),
                TyShape::Unit,
                adt_leaf_ty("pyre_object::dictmultiobject::ObjectKeyBuildHasher"),
            ],
        );
        assert_eq!(
            intern_owner_of(&ty).as_deref(),
            Some("rordereddict::RDict<ObjectKey,(),ObjectKeyBuildHasher>")
        );
        let plan = plan_adapter(&arg_shape_target(
            "w>w",
            ty,
            SourceParamSlot::Word { class: 'r' },
            'r',
            'i',
        ))
        .expect("RDict arg");
        match &plan.args[0].conversion {
            ArgConversion::RtypedInstance {
                intern_owner,
                shape: RtypedShape::Record,
                rust_path,
            } => {
                assert_eq!(
                    intern_owner,
                    "rordereddict::RDict<ObjectKey,(),ObjectKeyBuildHasher>"
                );
                assert_eq!(
                    rust_path,
                    "pyre_object::rordereddict::RDict<pyre_object::dictmultiobject::ObjectKey,(),pyre_object::dictmultiobject::ObjectKeyBuildHasher>"
                );
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn ty_shape_from_instance_arg_parses_generic_rdict() {
        let ty = ty_shape_from_instance_arg(
            "pyre_object::rordereddict::RDict<pyre_object::dictmultiobject::ObjectKey,(),pyre_object::dictmultiobject::ObjectKeyBuildHasher>",
        );
        match ty {
            TyShape::Adt { path, args, .. } => {
                assert_eq!(path, "pyre_object::rordereddict::RDict");
                assert_eq!(args.len(), 3);
                assert!(matches!(
                    &args[0],
                    TyShape::Adt { path, args, .. }
                        if path == "pyre_object::dictmultiobject::ObjectKey" && args.is_empty()
                ));
                assert!(matches!(args[1], TyShape::Unit));
                assert!(matches!(
                    &args[2],
                    TyShape::Adt { path, args, .. }
                        if path == "pyre_object::dictmultiobject::ObjectKeyBuildHasher"
                            && args.is_empty()
                ));
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn noncopy_result_err_arg_is_arg_enum_by_value() {
        assert_arg_shape(
            arg_shape_target(
                "w>w",
                result_of_err(
                    int64(),
                    adt_leaf_ty("pyre_object::setobject::SetUpdateError"),
                ),
                SourceParamSlot::Word { class: 'r' },
                'r',
                'i',
            ),
            "arg-enum-by-value",
        );
    }

    #[test]
    fn tuple_arg_is_rtyped_instance() {
        let plan = plan_adapter(&arg_shape_target(
            "w>w",
            TyShape::Tuple {
                elems: vec![int64(), int64()],
            },
            SourceParamSlot::Word { class: 'r' },
            'r',
            'i',
        ))
        .expect("tuple arg");
        match &plan.args[0].conversion {
            ArgConversion::RtypedInstance {
                intern_owner,
                shape: RtypedShape::Tuple { elems },
                rust_path,
            } => {
                assert_eq!(intern_owner, "Tuple<i64,i64>");
                assert_eq!(
                    elems.as_slice(),
                    &[ResultConversion::Word, ResultConversion::Word]
                );
                assert_eq!(rust_path, "(i64,i64)");
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn option_mut_ref_arg_is_arg_enum_by_value() {
        let inner = TyShape::Ref {
            mutable: true,
            sized: true,
            pointee: Box::new(adt_leaf_ty("pyre_interpreter::error::OperationError")),
        };
        assert_arg_shape(
            arg_shape_target(
                "w>w",
                option_of(inner),
                SourceParamSlot::Word { class: 'r' },
                'r',
                'i',
            ),
            "arg-enum-by-value",
        );
    }

    #[test]
    fn dyn_ref_arg_is_arg_dyn() {
        assert_arg_shape(
            arg_shape_target(
                "w>w",
                dyn_ref(),
                SourceParamSlot::Word { class: 'r' },
                'r',
                'i',
            ),
            "arg-dyn",
        );
    }

    #[test]
    fn mut_str_arg_is_arg_mut_str() {
        let ty = TyShape::Ref {
            mutable: true,
            sized: false,
            pointee: Box::new(TyShape::Str),
        };
        assert_arg_shape(
            arg_shape_target("w>v", ty, SourceParamSlot::Word { class: 'r' }, 'r', 'v'),
            "arg-mut-str",
        );
    }

    fn option_of(inner: TyShape) -> TyShape {
        TyShape::Adt {
            path: OPTION_PATH.to_string(),
            args: vec![inner],
            unsized_pointee_field: false,
        }
    }

    fn vec_of(elem: TyShape) -> TyShape {
        TyShape::Adt {
            path: "alloc::vec::Vec".to_string(),
            args: vec![elem, TyShape::adt("alloc::alloc::Global", Vec::new())],
            unsized_pointee_field: false,
        }
    }

    fn arc_of(inner: TyShape) -> TyShape {
        TyShape::Adt {
            path: "alloc::sync::Arc".to_string(),
            args: vec![inner],
            unsized_pointee_field: false,
        }
    }

    fn string_ty() -> TyShape {
        TyShape::Adt {
            path: "alloc::string::String".to_string(),
            args: Vec::new(),
            unsized_pointee_field: false,
        }
    }

    #[test]
    fn option_gcref_result_is_option_niche() {
        let plan = plan_adapter(&target(
            "w>w",
            decl(vec![raw_ptr()], option_of(raw_ptr()), false),
            LoweredSignature {
                args: vec!['r'],
                result: 'r',
                exception_transformed: false,
                source_params: Some(vec![SourceParamSlot::Word { class: 'r' }]),
            },
            false,
        ))
        .expect("Option<GcRef> is a nullable word");
        assert_eq!(plan.result, ResultConversion::OptionNiche);
    }

    #[test]
    fn option_pyerror_result_is_option_niche() {
        let plan = plan_adapter(&target(
            ">w",
            decl(Vec::new(), option_of(pyerror()), false),
            LoweredSignature {
                args: Vec::new(),
                result: 'i',
                exception_transformed: false,
                source_params: Some(Vec::new()),
            },
            false,
        ))
        .expect("Option<PyError> uses the NonNull niche");
        assert_eq!(plan.result, ResultConversion::OptionNiche);
    }

    #[test]
    fn option_pyerror_ref_arg_is_option_pyerror_ref() {
        let opt_mut_err = option_of(TyShape::Ref {
            mutable: true,
            sized: true,
            pointee: Box::new(pyerror()),
        });
        let plan = plan_adapter(&target(
            "w>v",
            decl(vec![opt_mut_err], TyShape::Unit, false),
            LoweredSignature {
                args: vec!['r'],
                result: 'v',
                exception_transformed: false,
                source_params: Some(vec![SourceParamSlot::Word { class: 'r' }]),
            },
            false,
        ))
        .expect("Option<&mut PyError> plans as OptionPyErrorRef");
        assert_eq!(
            plan.args[0].conversion,
            ArgConversion::OptionPyErrorRef { mutable: true }
        );
        assert_eq!(plan.roots.slots, vec![0]);
    }

    #[test]
    fn option_integer_results_are_rtyped_instances() {
        let cases: [(&str, fn() -> TyShape, &str); 2] = [
            ("i64", int64, "option::Option<i64>"),
            // Tagged GC Option instance
            // (`option_integer_instantiations_paint_distinct_class_roots`); no
            // recorded one-word sentinel. `ll_dict_lookup` `-1` lives on the
            // isize twin.
            ("usize", usize_ty, "option::Option<usize>"),
        ];
        for (name, inner, intern_owner) in cases {
            let ty = option_of(inner());
            let plan = plan_adapter(&target(
                ">w",
                decl(Vec::new(), ty.clone(), false),
                LoweredSignature {
                    args: Vec::new(),
                    result: 'r',
                    exception_transformed: false,
                    source_params: Some(Vec::new()),
                },
                false,
            ))
            .unwrap_or_else(|e| panic!("Option<{name}> is a tagged GC instance: {e}"));
            assert_eq!(
                plan.result,
                ResultConversion::RtypedInstance {
                    intern_owner: intern_owner.to_string(),
                    shape: RtypedShape::Option {
                        some: Box::new(ResultConversion::Word),
                    },
                },
                "{name}"
            );
            assert_eq!(result_reject_detail(&ty), "option-not-one-word", "{name}");
        }
    }

    #[test]
    fn option_tuple_result_is_rtyped_instance() {
        let ty = option_of(TyShape::Tuple {
            elems: vec![raw_ptr(), raw_ptr()],
        });
        let plan = plan_adapter(&target(
            "ww>w",
            decl(vec![raw_ptr(), raw_ptr()], ty.clone(), false),
            LoweredSignature {
                args: vec!['r', 'r'],
                result: 'r',
                exception_transformed: false,
                source_params: Some(vec![
                    SourceParamSlot::Word { class: 'r' },
                    SourceParamSlot::Word { class: 'r' },
                ]),
            },
            false,
        ))
        .expect("Option of a GC tuple is a nested rtyped shell");
        assert_eq!(
            plan.result,
            ResultConversion::RtypedInstance {
                intern_owner: "option::Option<(*mut PyObject,*mut PyObject)>".to_string(),
                shape: RtypedShape::Option {
                    some: Box::new(ResultConversion::RtypedInstance {
                        intern_owner: "Tuple<*mut PyObject,*mut PyObject>".to_string(),
                        shape: RtypedShape::Tuple {
                            elems: vec![ResultConversion::GcRef, ResultConversion::GcRef],
                        },
                    }),
                },
            }
        );
        assert_eq!(result_reject_detail(&ty), "option-aggregate");
    }

    #[test]
    fn option_string_results_are_option_scalar_str() {
        let cases: [(&str, fn() -> TyShape, bool, bool); 4] = [
            ("Wtf8Buf", wtf8buf, true, true),
            ("String", string_ty, false, true),
            ("&Wtf8", wtf8_ref, true, false),
            ("&str", str_ref, false, false),
        ];
        for (name, inner, wtf8, owned) in cases {
            let plan = plan_adapter(&target(
                "w>w",
                decl(vec![raw_ptr()], option_of(inner()), false),
                LoweredSignature {
                    args: vec!['r'],
                    result: 'r',
                    exception_transformed: false,
                    source_params: Some(vec![SourceParamSlot::Word { class: 'r' }]),
                },
                false,
            ))
            .unwrap_or_else(|e| panic!("Option<{name}> is a nullable STR: {e}"));
            assert_eq!(plan.result, option_scalar_str(wtf8, owned), "{name}");
        }
    }

    #[test]
    fn result_option_wtf8buf_pyerror_composes() {
        let plan = plan_adapter(&target(
            "w>w",
            decl(vec![raw_ptr()], result_of(option_of(wtf8buf())), false),
            LoweredSignature {
                args: vec!['r'],
                result: 'r',
                exception_transformed: true,
                source_params: Some(vec![SourceParamSlot::Word { class: 'r' }]),
            },
            true,
        ))
        .expect("Result<Option<Wtf8Buf>, PyError> is a nullable STR");
        assert_eq!(
            plan.result,
            ResultConversion::ExceptionTransformed {
                ok: Box::new(option_scalar_str(true, true)),
                class: 'r',
            }
        );
    }

    #[test]
    fn vec_of_i64_result_is_rejected() {
        let err = plan_adapter(&target(
            "w>w",
            decl(vec![raw_ptr()], vec_of(int64()), false),
            LoweredSignature {
                args: vec!['r'],
                result: 'r',
                exception_transformed: false,
                source_params: Some(vec![SourceParamSlot::Word { class: 'r' }]),
            },
            false,
        ))
        .expect_err("Vec<i64> is not a GC object list");
        assert_eq!(err, "ret-shape");
        assert_eq!(result_reject_detail(&vec_of(int64())), "vec-non-object");
    }

    #[test]
    fn vec_of_objects_result_is_gc_list() {
        let plan = plan_adapter(&target(
            "w>w",
            decl(vec![raw_ptr()], vec_of(raw_ptr()), false),
            LoweredSignature {
                args: vec!['r'],
                result: 'r',
                exception_transformed: false,
                source_params: Some(vec![SourceParamSlot::Word { class: 'r' }]),
            },
            false,
        ))
        .expect("Vec<PyObjectRef> boxes as a GC list");
        assert_eq!(
            plan.result,
            ResultConversion::VecToGcList {
                elem: SliceElem::Object,
            }
        );
    }

    #[test]
    fn vec_of_objects_i_word_is_a_raw_header() {
        let plan = plan_adapter(&target(
            "w>w",
            decl(vec![raw_ptr()], vec_of(raw_ptr()), false),
            LoweredSignature {
                args: vec!['r'],
                result: 'i',
                exception_transformed: false,
                source_params: Some(vec![SourceParamSlot::Word { class: 'r' }]),
            },
            false,
        ))
        .expect("Vec<PyObjectRef> moves into a raw header");
        assert_eq!(plan.result, ResultConversion::VecHeader);
    }

    #[test]
    fn result_vec_of_objects_i_word_is_a_raw_header() {
        let plan = plan_adapter(&target(
            "w>w",
            decl(vec![raw_ptr()], result_of(vec_of(raw_ptr())), false),
            LoweredSignature {
                args: vec!['r'],
                result: 'i',
                exception_transformed: true,
                source_params: Some(vec![SourceParamSlot::Word { class: 'r' }]),
            },
            true,
        ))
        .expect("Result<Vec<PyObjectRef>, PyError> moves into a raw header");
        assert_eq!(
            plan.result,
            ResultConversion::ExceptionTransformed {
                ok: Box::new(ResultConversion::VecHeader),
                class: 'i',
            }
        );
    }

    /// An int register is not a GC root, so a collection between the call and
    /// the next use of the word would leave it naming moved memory.
    #[test]
    fn gc_object_result_needs_a_ref_register() {
        let list = || ResultConversion::VecToGcList {
            elem: SliceElem::Object,
        };
        let plan = |output: TyShape, result: char, exception_transformed: bool| {
            plan_adapter(&target(
                "w>w",
                decl(vec![raw_ptr()], output, false),
                LoweredSignature {
                    args: vec!['r'],
                    result,
                    exception_transformed,
                    source_params: Some(vec![SourceParamSlot::Word { class: 'r' }]),
                },
                exception_transformed,
            ))
            .map(|plan| plan.result)
        };
        assert_eq!(plan(vec_of(raw_ptr()), 'r', false), Ok(list()));
        assert_eq!(
            plan(result_of(vec_of(raw_ptr())), 'r', true),
            Ok(ResultConversion::ExceptionTransformed {
                ok: Box::new(list()),
                class: 'r',
            })
        );
        for output in [option_of(int64()), wtf8buf()] {
            assert!(plan(output.clone(), 'r', false).is_ok(), "{output:?}");
            assert_eq!(
                plan(output.clone(), 'i', false),
                Err("ret-shape"),
                "{output:?}"
            );
            assert_eq!(
                plan(result_of(output.clone()), 'i', true),
                Err("ret-shape"),
                "{output:?}"
            );
        }
    }

    #[test]
    fn wtf8buf_result_is_string_to_str() {
        let plan = plan_adapter(&target(
            "w>w",
            decl(vec![raw_ptr()], result_of(wtf8buf()), false),
            LoweredSignature {
                args: vec!['r'],
                result: 'r',
                exception_transformed: true,
                source_params: Some(vec![SourceParamSlot::Word { class: 'r' }]),
            },
            true,
        ))
        .expect("Result<Wtf8Buf, PyError> boxes as STR");
        assert_eq!(
            plan.result,
            ResultConversion::ExceptionTransformed {
                ok: Box::new(ResultConversion::StringToStr {
                    wtf8: true,
                    owned: true,
                }),
                class: 'r',
            }
        );
    }

    #[test]
    fn mixed_pointer_tuple_result_is_rtyped_instance() {
        let other = TyShape::RawPtr {
            mutable: false,
            sized: true,
            pointee: Box::new(TyShape::Adt {
                path: "mapdict::AbstractAttribute".to_string(),
                args: Vec::new(),
                unsized_pointee_field: false,
            }),
        };
        let ty = TyShape::Tuple {
            elems: vec![usize_ty(), other],
        };
        let plan = plan_adapter(&target(
            ">w",
            decl(Vec::new(), ty.clone(), false),
            LoweredSignature {
                args: Vec::new(),
                result: 'r',
                exception_transformed: false,
                source_params: Some(Vec::new()),
            },
            false,
        ))
        .expect("mixed (usize, *const T) tuple is an interned Tuple instance");
        assert_eq!(
            plan.result,
            ResultConversion::RtypedInstance {
                intern_owner: "Tuple<usize,*const AbstractAttribute>".to_string(),
                shape: RtypedShape::Tuple {
                    elems: vec![ResultConversion::Word, ResultConversion::GcRef],
                },
            }
        );
        assert_eq!(result_reject_detail(&ty), "tuple-not-gc");
    }

    #[test]
    fn record_result_is_rtyped_instance() {
        let ty = adt_leaf_ty("pyre_interpreter::call::DescrCallLivevars");
        let plan = plan_adapter(&target(
            ">w",
            decl(Vec::new(), ty.clone(), false),
            LoweredSignature {
                args: Vec::new(),
                result: 'r',
                exception_transformed: false,
                source_params: Some(Vec::new()),
            },
            false,
        ))
        .expect("dropless records box as interned RecordRepr instances");
        assert_eq!(
            plan.result,
            ResultConversion::RtypedInstance {
                intern_owner: "call::DescrCallLivevars".to_string(),
                shape: RtypedShape::Record,
            }
        );
        assert_eq!(result_reject_detail(&ty), "aggregate");
    }

    /// `baseobjspace.py` `createframe` returns the `PyFrame`: a `FrameBox`
    /// result is that pointer, never a record shell of the handle's fields.
    #[test]
    fn frame_box_result_is_the_frame_instance() {
        let plan_for = |path: &str| {
            plan_adapter(&target(
                ">w",
                decl(Vec::new(), adt_leaf_ty(path), false),
                LoweredSignature {
                    args: Vec::new(),
                    result: 'r',
                    exception_transformed: false,
                    source_params: Some(Vec::new()),
                },
                false,
            ))
            .expect("plan")
            .result
        };
        assert_eq!(
            plan_for("pyre_interpreter::pyframe::FrameBox"),
            ResultConversion::FrameInstance
        );
        assert!(matches!(
            plan_for("other::FrameBox"),
            ResultConversion::RtypedInstance { .. }
        ));
        let frame = || adt_leaf_ty("pyre_interpreter::pyframe::FrameBox");
        let pyerror = adt_leaf_ty("pyre_interpreter::error::PyError");
        for carrier in [
            TyShape::adt("core::option::Option", vec![frame()]),
            TyShape::adt("core::result::Result", vec![frame(), pyerror]),
        ] {
            assert_eq!(classify_result(&carrier, 'r'), Err("ret-shape"));
        }
    }

    fn reject_drop_unowned_record(path: &str, intern_owner: &str) {
        let ty = adt_leaf_ty(path);
        let err = plan_adapter(&target(
            ">w",
            decl(Vec::new(), ty.clone(), false),
            LoweredSignature {
                args: Vec::new(),
                result: 'r',
                exception_transformed: false,
                source_params: Some(Vec::new()),
            },
            false,
        ))
        .expect_err("Drop / RootScope-bearing record is unpublished");
        assert_eq!(err, "ret-shape");
        assert_eq!(result_reject_detail(&ty), "rtyped-drop-unowned");
        assert!(record_result_is_drop_unowned(&ty), "{intern_owner}");
        assert_eq!(intern_owner_of(&ty).as_deref(), Some(intern_owner));
    }

    #[test]
    fn drop_record_result_is_rtyped_drop_unowned() {
        reject_drop_unowned_record(
            "pyre_interpreter::call::RecursionDepthGuard",
            "call::RecursionDepthGuard",
        );
        reject_drop_unowned_record(
            "pyre_object::gc_interp::EvalActivationGuard",
            "gc_interp::EvalActivationGuard",
        );
        reject_drop_unowned_record("pyre_object::int_array::IntArray", "int_array::IntArray");
        reject_drop_unowned_record(
            "pyre_object::bytes_array::BytesArray",
            "bytes_array::BytesArray",
        );
        reject_drop_unowned_record(
            "pyre_object::float_array::FloatArray",
            "float_array::FloatArray",
        );
        reject_drop_unowned_record(
            "pyre_object::unicode_array::UnicodeArray",
            "unicode_array::UnicodeArray",
        );
        reject_drop_unowned_record(
            "pyre_object::gc_roots::RootedItems",
            "gc_roots::RootedItems",
        );
        reject_drop_unowned_record(
            "pyre_interpreter::pycode::RootedSlotStore",
            "pycode::RootedSlotStore",
        );
        reject_drop_unowned_record("pyre_object::gc_roots::RootScope", "gc_roots::RootScope");
    }

    fn word_ints() -> [(&'static str, TyShape); 4] {
        let int = |signed, pointer_sized| TyShape::Int {
            signed,
            bits: 64,
            pointer_sized,
        };
        [
            ("usize", int(false, true)),
            ("u64", int(false, false)),
            ("isize", int(true, true)),
            ("i64", int(true, false)),
        ]
    }

    #[test]
    fn intern_owner_of_names_the_declared_integer() {
        for (name, int) in word_ints() {
            assert_eq!(
                intern_owner_of(&option_of(TyShape::Tuple {
                    elems: vec![raw_ptr(), int.clone(), raw_ptr()],
                })),
                Some(format!(
                    "option::Option<(*mut PyObject,{name},*mut PyObject)>"
                ))
            );
            assert_eq!(rust_ty_path(&int).as_deref(), Some(name));
        }
    }

    /// `usize` and `u64` are one register and two pointer types.
    #[test]
    fn a_function_pointer_type_names_the_declared_integer() {
        for (name, int) in word_ints() {
            let signature = FnPtrSignature {
                abi: "Rust".to_string(),
                is_unsafe: false,
                inputs: vec![int.clone()],
                output: int,
                exception_transformed: false,
            };
            assert_eq!(
                fn_ptr_rust_type(&signature),
                Some(format!("fn({name}) -> {name}"))
            );
        }
    }

    #[test]
    fn instance_arg_integer_keeps_its_declared_name() {
        for name in [
            "i8", "i16", "i32", "i64", "isize", "u8", "u16", "u32", "u64", "usize",
        ] {
            let shape = ty_shape_from_instance_arg(name);
            assert_eq!(rust_ty_path(&shape).as_deref(), Some(name));
        }
    }

    #[test]
    fn slice_element_is_the_declared_integer() {
        for (name, int) in word_ints() {
            assert_eq!(slice_elem(&int), Ok(SliceElem::Primitive(name)));
        }
    }

    #[test]
    fn intern_owner_of_option_tuple_uses_paren_spelling() {
        let ty = option_of(TyShape::Tuple {
            elems: vec![raw_ptr(), raw_ptr()],
        });
        assert_eq!(
            intern_owner_of(&ty).as_deref(),
            Some("option::Option<(*mut PyObject,*mut PyObject)>")
        );
    }

    #[test]
    fn tuple_of_gcrefs_result_is_rtyped_instance() {
        let ty = TyShape::Tuple {
            elems: vec![raw_ptr(), raw_ptr()],
        };
        let plan = plan_adapter(&target(
            ">w",
            decl(Vec::new(), ty, false),
            LoweredSignature {
                args: Vec::new(),
                result: 'r',
                exception_transformed: false,
                source_params: Some(Vec::new()),
            },
            false,
        ))
        .expect("tuple of GC refs is an interned Tuple instance");
        assert_eq!(
            plan.result,
            ResultConversion::RtypedInstance {
                intern_owner: "Tuple<*mut PyObject,*mut PyObject>".to_string(),
                shape: RtypedShape::Tuple {
                    elems: vec![ResultConversion::GcRef, ResultConversion::GcRef],
                },
            }
        );
    }

    /// Native `view_as_kwargs` is a pair of GC arrays; the call stub of that
    /// FUNC packs them as one TupleRepr GCREF (`descr.py`
    /// `CallDescr.create_call_stub`, `residual_gc_ptr_pair_to_word`).
    #[test]
    fn a_fn_ptr_returning_a_gc_tuple_is_called_through_its_stub() {
        let array = TyShape::RawPtr {
            mutable: true,
            sized: true,
            pointee: Box::new(TyShape::adt(
                "pyre_object::object_array::FixedObjectArray",
                Vec::new(),
            )),
        };
        let strategy = TyShape::Ref {
            mutable: false,
            sized: true,
            pointee: Box::new(TyShape::adt(
                "pyre_object::dictstrategy::DictStrategy",
                Vec::new(),
            )),
        };
        let signature = FnPtrSignature {
            abi: "Rust".to_string(),
            is_unsafe: true,
            inputs: vec![strategy, raw_ptr()],
            output: TyShape::Tuple {
                elems: vec![array.clone(), array.clone()],
            },
            exception_transformed: false,
        };
        assert_eq!(
            fn_ptr_rust_type(&signature).as_deref(),
            Some(
                "unsafe fn(&pyre_object::dictstrategy::DictStrategy, \
                 *mut pyre_object::pyobject::PyObject) -> \
                 (*mut pyre_object::object_array::FixedObjectArray,\
                 *mut pyre_object::object_array::FixedObjectArray)"
            )
        );
        assert_eq!(
            fn_ptr_residual(Some(&signature), 2),
            Ok(FnPtrResidual::Stub)
        );
        let intern = intern_owner_of(&signature.output);
        assert_eq!(
            intern.as_deref(),
            Some("Tuple<*mut FixedObjectArray,*mut FixedObjectArray>")
        );
    }

    #[test]
    fn arc_handle_is_i_word() {
        let plan = plan_adapter(&target(
            "w>w",
            decl(vec![raw_ptr()], arc_of(raw_ptr()), false),
            LoweredSignature {
                args: vec!['r'],
                result: 'i',
                exception_transformed: false,
                source_params: Some(vec![SourceParamSlot::Word { class: 'r' }]),
            },
            false,
        ))
        .expect("Arc is an opaque i-word handle");
        assert_eq!(plan.result, ResultConversion::ArcHandle);
    }

    #[test]
    fn arc_as_gc_ref_class_is_rejected() {
        let err = plan_adapter(&target(
            "w>w",
            decl(vec![raw_ptr()], arc_of(raw_ptr()), false),
            LoweredSignature {
                args: vec!['r'],
                result: 'r',
                exception_transformed: false,
                source_params: Some(vec![SourceParamSlot::Word { class: 'r' }]),
            },
            false,
        ))
        .expect_err("Arc is not a GC pointer");
        assert_eq!(err, "ret-shape");
        assert_eq!(result_reject_detail(&arc_of(raw_ptr())), "arc-not-handle");
    }

    #[test]
    fn result_option_gcref_pyerror_composes() {
        let plan = plan_adapter(&target(
            "ww>w",
            decl(
                vec![raw_ptr(), raw_ptr()],
                result_of(option_of(raw_ptr())),
                false,
            ),
            LoweredSignature {
                args: vec!['r', 'r'],
                result: 'r',
                exception_transformed: true,
                source_params: Some(vec![
                    SourceParamSlot::Word { class: 'r' },
                    SourceParamSlot::Word { class: 'r' },
                ]),
            },
            true,
        ))
        .expect("Result<Option<GcRef>, PyError>");
        assert_eq!(
            plan.result,
            ResultConversion::ExceptionTransformed {
                ok: Box::new(ResultConversion::OptionNiche),
                class: 'r',
            }
        );
    }

    fn accept_untransformed_result(
        abi: &str,
        output: TyShape,
        intern_owner: &str,
        ok: ResultConversion,
        err: ResultConversion,
        detail: &str,
    ) {
        let plan = plan_adapter(&target(
            abi,
            decl(Vec::new(), output.clone(), false),
            LoweredSignature {
                args: Vec::new(),
                result: 'r',
                exception_transformed: false,
                source_params: Some(Vec::new()),
            },
            false,
        ))
        .expect("non-PyError Result is an interned tagged shell");
        assert_eq!(
            plan.result,
            ResultConversion::RtypedInstance {
                intern_owner: intern_owner.to_string(),
                shape: RtypedShape::Result {
                    ok: Box::new(ok),
                    err: Box::new(err),
                },
            }
        );
        assert_eq!(result_reject_detail(&output), detail);
    }

    #[test]
    fn result_dict_key_error_is_unit_marker() {
        // Interned Result<…,DictKeyError>::Ok; rpyexc cell already holds
        // the instance. Caller take_pending_dict_key_error fetches it.
        accept_untransformed_result(
            ">w",
            result_of_err(
                option_of(raw_ptr()),
                adt_leaf_ty("pyre_object::dictmultiobject::DictKeyError"),
            ),
            "result::Result<Option<*mut PyObject>,DictKeyError>",
            ResultConversion::OptionNiche,
            ResultConversion::Void,
            "result-err-unit-marker",
        );
    }

    #[test]
    fn result_unit_err_is_unit() {
        accept_untransformed_result(
            ">w",
            result_of_err(raw_ptr(), TyShape::Unit),
            "result::Result<*mut PyObject,()>",
            ResultConversion::GcRef,
            ResultConversion::Void,
            "result-err-unit",
        );
    }

    #[test]
    fn result_wtf8buf_err_is_string() {
        // unicode_err_int_slot: Err is "%s" interpolation, not a raise.
        accept_untransformed_result(
            ">w",
            result_of_err(int64(), wtf8buf()),
            "result::Result<i64,Wtf8Buf>",
            ResultConversion::Word,
            ResultConversion::StringToStr {
                wtf8: true,
                owned: true,
            },
            "result-err-string",
        );
    }

    #[test]
    fn result_usize_err_is_scalar() {
        // Both arms carry one unsigned word.
        accept_untransformed_result(
            ">w",
            result_of_err(usize_ty(), usize_ty()),
            "result::Result<usize,usize>",
            ResultConversion::Word,
            ResultConversion::Word,
            "result-err-scalar",
        );
    }

    #[test]
    fn result_i32_err_is_scalar() {
        // handle_posix_error / set_inheritable: Err is errno.
        accept_untransformed_result(
            ">w",
            result_of_err(
                int64(),
                TyShape::Int {
                    signed: true,
                    bits: 32,
                    pointer_sized: false,
                },
            ),
            "result::Result<i64,i32>",
            ResultConversion::Word,
            ResultConversion::Word,
            "result-err-scalar",
        );
    }

    #[test]
    fn result_gc_object_err_is_object() {
        // publish_code_w_globals: Err is the CAS previous value.
        accept_untransformed_result(
            ">w",
            result_of_err(TyShape::Unit, raw_ptr()),
            "result::Result<(),*mut PyObject>",
            ResultConversion::Void,
            ResultConversion::GcRef,
            "result-err-object",
        );
    }

    #[test]
    fn result_memory_error_is_tagged() {
        // Interned Result<Vec<u8>,MemoryError>::Ok. Callers map via
        // get_converted_unexpected_exception; the callee graph does not.
        accept_untransformed_result(
            ">w",
            result_of_err(raw_ptr(), adt_leaf_ty("majit_rlib::rffi::MemoryError")),
            "result::Result<*mut PyObject,MemoryError>",
            ResultConversion::GcRef,
            ResultConversion::Void,
            "result-err-tagged",
        );
    }

    #[test]
    fn result_rbigint_error_is_tagged() {
        accept_untransformed_result(
            ">w",
            result_of_err(raw_ptr(), adt_leaf_ty("majit_rlib::rbigint::RBigIntError")),
            "result::Result<*mut PyObject,RBigIntError>",
            ResultConversion::GcRef,
            ResultConversion::Void,
            "result-err-tagged",
        );
    }

    #[test]
    fn result_float_pow_error_is_tagged() {
        // Domain is a complex-promotion sentinel, not a raise. Calldescr
        // is ff>w (shell word), not ff>f.
        accept_untransformed_result(
            ">w",
            result_of_err(
                TyShape::Float { bits: 64 },
                adt_leaf_ty("pyre_interpreter::objspace::descroperation::FloatPowError"),
            ),
            "result::Result<f64,FloatPowError>",
            ResultConversion::F64,
            ResultConversion::Void,
            "result-err-tagged",
        );
    }

    #[test]
    fn result_check_error_is_tagged() {
        accept_untransformed_result(
            ">w",
            result_of_err(int64(), adt_leaf_ty("pyre_object::rutf8::CheckError")),
            "result::Result<i64,CheckError>",
            ResultConversion::Word,
            ResultConversion::Void,
            "result-err-tagged",
        );
    }

    #[test]
    fn result_io_error_is_tagged() {
        accept_untransformed_result(
            ">w",
            result_of_err(TyShape::Unit, adt_leaf_ty("std::io::error::Error")),
            "result::Result<(),Error>",
            ResultConversion::Void,
            ResultConversion::Void,
            "result-err-tagged",
        );
    }

    #[test]
    fn result_unit_error_is_tagged() {
        for (err_path, intern_owner) in [
            (
                "pyre_interpreter::rsocket::CSocketError",
                "result::Result<(),CSocketError>",
            ),
            (
                "pyre_interpreter::rtermios::OsError",
                "result::Result<(),OsError>",
            ),
            (
                "pyre_object::setobject::SetUpdateError",
                "result::Result<(),SetUpdateError>",
            ),
        ] {
            accept_untransformed_result(
                ">w",
                result_of_err(TyShape::Unit, adt_leaf_ty(err_path)),
                intern_owner,
                ResultConversion::Void,
                ResultConversion::Void,
                "result-err-tagged",
            );
        }
    }

    #[test]
    fn result_string_to_int_error_is_tagged() {
        accept_untransformed_result(
            ">w",
            result_of_err(
                raw_ptr(),
                adt_leaf_ty("pyre_interpreter::builtins::StringToIntError"),
            ),
            "result::Result<*mut PyObject,StringToIntError>",
            ResultConversion::GcRef,
            ResultConversion::Void,
            "result-err-tagged",
        );
    }

    #[test]
    fn result_option_usize_pyerror_composes() {
        let plan = plan_adapter(&target(
            ">w",
            decl(Vec::new(), result_of(option_of(usize_ty())), false),
            LoweredSignature {
                args: Vec::new(),
                result: 'r',
                exception_transformed: true,
                source_params: Some(Vec::new()),
            },
            true,
        ))
        .expect("Result<Option<usize>, PyError> peels then boxes the Option");
        assert_eq!(
            plan.result,
            ResultConversion::ExceptionTransformed {
                ok: Box::new(ResultConversion::RtypedInstance {
                    intern_owner: "option::Option<usize>".to_string(),
                    shape: RtypedShape::Option {
                        some: Box::new(ResultConversion::Word),
                    },
                }),
                class: 'r',
            }
        );
    }

    #[test]
    fn result_dict_key_error_stays_rejected_when_flagged_transformed() {
        let output = result_of_err(
            option_of(raw_ptr()),
            adt_leaf_ty("pyre_object::dictmultiobject::DictKeyError"),
        );
        let err = plan_adapter(&target(
            ">w",
            decl(Vec::new(), output.clone(), false),
            LoweredSignature {
                args: Vec::new(),
                result: 'r',
                exception_transformed: true,
                source_params: Some(Vec::new()),
            },
            true,
        ))
        .expect_err("DictKeyError is not a carrier peel");
        assert_eq!(err, "ret-shape");
        assert_eq!(result_reject_detail(&output), "result-err-unit-marker");
    }

    /// `interpolant_is_rust_heap_string` takes a `String` item of a tuple for
    /// the native header; a published callee must not return a `STR` there.
    #[test]
    fn tuple_with_an_owned_string_item_is_not_published() {
        let plan = |item: TyShape| {
            let output = TyShape::Tuple {
                elems: vec![usize_ty(), item],
            };
            plan_adapter(&target(
                ">w",
                decl(Vec::new(), output, false),
                LoweredSignature {
                    args: Vec::new(),
                    result: 'r',
                    exception_transformed: false,
                    source_params: Some(Vec::new()),
                },
                false,
            ))
        };
        for item in [string_ty(), option_of(string_ty())] {
            assert_eq!(plan(item.clone()).err(), Some("ret-shape"), "{item:?}");
        }
        for item in [wtf8buf(), option_of(wtf8buf())] {
            assert!(plan(item.clone()).is_ok(), "{item:?}");
        }
    }

    /// The error carrier is the one the program declares
    /// (`FnPtrSignature::exception_transformed`), not a type name.
    #[test]
    fn fn_ptr_result_of_another_error_carrier_is_peeled() {
        let signature = |transformed| FnPtrSignature {
            abi: "Rust".into(),
            is_unsafe: false,
            inputs: Vec::new(),
            output: result_of_err(TyShape::Unit, TyShape::adt("vm::VmError", Vec::new())),
            exception_transformed: transformed,
        };
        assert!(fn_ptr_result_is_transformed(&signature(true)));
        assert!(fn_ptr_result_is_void(&signature(true)));
        assert!(!fn_ptr_result_is_transformed(&signature(false)));
        assert!(!fn_ptr_result_is_void(&signature(false)));
    }

    #[test]
    fn string_result_is_raw_header() {
        let plan = plan_adapter(&target(
            "w>w",
            decl(vec![raw_ptr()], string_ty(), false),
            LoweredSignature {
                args: vec!['r'],
                result: 'r',
                exception_transformed: false,
                source_params: Some(vec![SourceParamSlot::Word { class: 'r' }]),
            },
            false,
        ))
        .expect("String is one header word");
        assert_eq!(plan.result, ResultConversion::StringHeader);
    }

    fn generic_decl(
        is_method: bool,
        impl_self_ty: Option<&str>,
        impl_type_argc: usize,
    ) -> SymbolicTargetDecl {
        trait_decl(true, is_method, impl_self_ty, None, impl_type_argc)
    }

    fn trait_decl(
        is_generic: bool,
        is_method: bool,
        impl_self_ty: Option<&str>,
        impl_trait: Option<&str>,
        impl_type_argc: usize,
    ) -> SymbolicTargetDecl {
        SymbolicTargetDecl {
            public: true,
            is_local: true,
            is_generic,
            is_method,
            is_unsafe: false,
            inputs: Vec::new(),
            inputs_copy: Vec::new(),
            output: int64(),
            impl_self_ty: impl_self_ty.map(str::to_string),
            impl_trait: impl_trait.map(str::to_string),
            impl_type_argc,
            owner_source_file: None,
            owner_module_path: None,
            registered_external: false,
            registered_external_owner: None,
            leaves_caller_roots: false,
        }
    }

    #[test]
    fn turbofish_fn_generic() {
        let path = adapter_call_path(
            "pyre_object",
            &["pyre_object".into(), "lltype".into()],
            "pyre_object::lltype::malloc_raw",
            "lltype::malloc_raw",
            &generic_decl(false, None, 0),
            &["u8".into()],
            1,
        )
        .expect("fn generic spells");
        assert_eq!(path, "super::malloc_raw::<u8>");
    }

    #[test]
    fn turbofish_impl_generic() {
        let path = adapter_call_path(
            "majit_rlib",
            &["majit_rlib".into(), "cache".into()],
            "majit_rlib::cache::Cache::getorbuild",
            "cache::Cache::getorbuild",
            &generic_decl(true, Some("majit_rlib::cache::Cache<v0, v1>"), 2),
            &[
                "u8".into(),
                "i64".into(),
                "majit_rlib::cache::MyBuilder".into(),
            ],
            3,
        )
        .expect("impl generic spells");
        assert_eq!(
            path,
            "super::Cache::<u8, i64>::getorbuild::<crate::cache::MyBuilder>"
        );
    }

    #[test]
    fn turbofish_foreign_crate_type_arg() {
        let spelled = spell_instance_arg(
            "core::hash::BuildHasherDefault<pyre_object::dictmultiobject::IntKeyHasher>",
            "pyre_object",
        )
        .expect("foreign crate arg");
        assert_eq!(
            spelled,
            "core::hash::BuildHasherDefault<crate::dictmultiobject::IntKeyHasher>"
        );
        let nested = spell_instance_arg(
            "pyre_object::rordereddict::RDict<pyre_object::dictmultiobject::BytesKey>",
            "pyre_object",
        )
        .expect("nested crate path");
        assert_eq!(
            nested,
            "crate::rordereddict::RDict<crate::dictmultiobject::BytesKey>"
        );
        let already = spell_instance_arg("crate::dictmultiobject::BytesKey", "pyre_object")
            .expect("crate is a path keyword");
        assert_eq!(already, "crate::dictmultiobject::BytesKey");
    }

    #[test]
    fn reject_closure_type_arg() {
        let err = spell_instance_arg(
            "pyre_interpreter::builtins::try_vec_with_capacity::closure<v0>",
            "pyre_interpreter",
        )
        .expect_err("closure type arg");
        assert_eq!(err, GenericSkip::ClosureType);
    }

    #[test]
    fn erase_lifetime_in_type_arg() {
        let spelled =
            spell_instance_arg("core::cell::Ref<'a, u8>", "pyre_object").expect("lifetime erased");
        assert_eq!(spelled, "core::cell::Ref<u8>");
    }

    #[test]
    fn drop_trait_method_is_nested_fn() {
        let err = adapter_call_path(
            "majit_rlib",
            &[
                "majit_rlib".into(),
                "rffi".into(),
                "buffer".into(),
            ],
            "majit_rlib::rffi::buffer::scoped_nonmovingbuffer::drop",
            "rffi::buffer::scoped_nonmovingbuffer::<impl core::ops::drop::Drop<majit_rlib::rffi::buffer::scoped_nonmovingbuffer>>::drop",
            &trait_decl(
                false,
                true,
                Some("majit_rlib::rffi::buffer::scoped_nonmovingbuffer"),
                Some("core::ops::drop::Drop<majit_rlib::rffi::buffer::scoped_nonmovingbuffer>"),
                0,
            ),
            &[],
            0,
        )
        .expect_err("Drop::drop is E0040");
        assert_eq!(err, CallPathError::NestedFn);
    }

    #[test]
    fn turbofish_trait_deref_mut_collapses_private_ops_module() {
        let path = adapter_call_path(
            "pyre_interpreter",
            &[
                "pyre_interpreter".into(),
                "cpyext".into(),
                "address_table".into(),
            ],
            "pyre_interpreter::cpyext::address_table::AddressTableGuard::deref_mut",
            "cpyext::address_table::AddressTableGuard::<impl core::ops::deref::DerefMut<pyre_interpreter::cpyext::address_table::AddressTableGuard<v0>>>::deref_mut",
            &trait_decl(
                true,
                true,
                Some("pyre_interpreter::cpyext::address_table::AddressTableGuard<v0>"),
                Some(
                    "core::ops::deref::DerefMut<pyre_interpreter::cpyext::address_table::AddressTableGuard<v0>>",
                ),
                1,
            ),
            &["std::collections::hash::set::HashSet<usize, core::hash::BuildHasherDefault<pyre_interpreter::cpyext::address_table::AddressHasher>, alloc::alloc::Global>".into()],
            1,
        )
        .expect("DerefMut UFCS");
        assert_eq!(
            path,
            "<super::AddressTableGuard<std::collections::hash_set::HashSet<usize, core::hash::BuildHasherDefault<crate::cpyext::address_table::AddressHasher>>> as core::ops::DerefMut>::deref_mut"
        );
    }

    #[test]
    fn turbofish_trait_partial_eq_keeps_rhs() {
        let path = adapter_call_path(
            "pyre_object",
            &["pyre_object".into(), "dictmultiobject".into()],
            "pyre_object::dictmultiobject::BytesKey::eq",
            "dictmultiobject::BytesKey::<impl core::cmp::PartialEq>::eq",
            &trait_decl(
                false,
                true,
                Some("pyre_object::dictmultiobject::BytesKey"),
                Some(
                    "core::cmp::PartialEq<pyre_object::dictmultiobject::BytesKey, pyre_object::dictmultiobject::BytesKey>",
                ),
                0,
            ),
            &[],
            0,
        )
        .expect("PartialEq UFCS");
        assert_eq!(
            path,
            "<super::BytesKey as core::cmp::PartialEq<crate::dictmultiobject::BytesKey>>::eq"
        );
    }

    #[test]
    fn turbofish_trait_on_primitive_self() {
        let path = adapter_call_path(
            "pyre_object",
            &["pyre_object".into(), "rordereddict".into()],
            "pyre_object::rordereddict::i64::direct_compare",
            "rordereddict::<Impl>::<impl pyre_object::rordereddict::DirectCompare<i64>>::direct_compare",
            &trait_decl(
                false,
                true,
                Some("i64"),
                Some("pyre_object::rordereddict::DirectCompare"),
                0,
            ),
            &[],
            0,
        )
        .expect("primitive Self UFCS");
        assert_eq!(path, "<i64 as super::DirectCompare>::direct_compare");
    }

    #[test]
    fn turbofish_trait_on_unit_self() {
        let path = adapter_call_path(
            "pyre_object",
            &["pyre_object".into(), "rordereddict_entries".into()],
            "pyre_object::rordereddict_entries::gc_word",
            "rordereddict_entries::<Impl>::<impl pyre_object::rordereddict_entries::GcRefOffsets<()>>::gc_word",
            &trait_decl(
                false,
                true,
                Some("()"),
                Some("pyre_object::rordereddict_entries::GcRefOffsets"),
                0,
            ),
            &[],
            0,
        )
        .expect("unit Self UFCS");
        assert_eq!(path, "<() as super::GcRefOffsets>::gc_word");
    }

    #[test]
    fn turbofish_trait_borrow_keeps_module() {
        let path = adapter_call_path(
            "pyre_object",
            &["pyre_object".into(), "celldict".into()],
            "pyre_object::celldict::StrKey::borrow",
            "celldict::StrKey::<impl core::borrow::Borrow<pyre_object::celldict::StrKey,str>>::borrow",
            &trait_decl(
                false,
                true,
                Some("pyre_object::celldict::StrKey"),
                Some("core::borrow::Borrow<pyre_object::celldict::StrKey, str>"),
                0,
            ),
            &[],
            0,
        )
        .expect("Borrow UFCS");
        assert_eq!(path, "<super::StrKey as core::borrow::Borrow<str>>::borrow");
    }

    #[test]
    fn reject_unsized_fn_type_arg() {
        let err = adapter_call_path(
            "pyre_object",
            &["pyre_object".into(), "rordereddict".into()],
            "pyre_object::rordereddict::ll_dict_lookup",
            "rordereddict::ll_dict_lookup",
            &generic_decl(false, None, 0),
            &[
                "pyre_object::celldict::StrKey".into(),
                "*mut pyre_object::pyobject::PyObject".into(),
                "core::hash::BuildHasherDefault<pyre_object::dictmultiobject::StrKeyHasher>".into(),
                "str".into(),
            ],
            4,
        )
        .expect_err("unsized Q is not a JitWordArg");
        assert_eq!(err, CallPathError::Generic(GenericSkip::Unsized));
    }

    #[test]
    fn keyword_method_is_raw_ident() {
        let path = adapter_call_path(
            "pyre_interpreter",
            &["pyre_interpreter".into(), "error".into()],
            "pyre_interpreter::error::PyError::async",
            "error::PyError::async",
            &trait_decl(
                false,
                true,
                Some("pyre_interpreter::error::PyError"),
                None,
                0,
            ),
            &[],
            0,
        )
        .expect("keyword method");
        assert_eq!(path, "super::PyError::r#async");
    }

    #[test]
    fn keyword_free_fn_is_raw_ident() {
        let path = adapter_call_path(
            "pyre_interpreter",
            &["pyre_interpreter".into(), "typedef".into()],
            "pyre_interpreter::typedef::type",
            "typedef::type",
            &trait_decl(false, false, None, None, 0),
            &[],
            0,
        )
        .expect("keyword free fn");
        assert_eq!(path, "super::r#type");
    }

    #[test]
    fn crate_alias_sre_engine_in_ufcs() {
        let path = adapter_call_path(
            "pyre_interpreter",
            &[
                "pyre_interpreter".into(),
                "module".into(),
                "_sre".into(),
                "interp_sre".into(),
            ],
            "pyre_interpreter::module::_sre::interp_sre::Utf8Drive::adjust_cursor",
            "module::_sre::interp_sre::Utf8Drive::<impl rustpython_sre_engine::string::StrDrive>::adjust_cursor",
            &trait_decl(
                false,
                true,
                Some("pyre_interpreter::module::_sre::interp_sre::Utf8Drive"),
                Some(
                    "rustpython_sre_engine::string::StrDrive<pyre_interpreter::module::_sre::interp_sre::Utf8Drive>",
                ),
                0,
            ),
            &[],
            0,
        )
        .expect("sre_engine alias");
        assert_eq!(
            path,
            "<super::Utf8Drive as sre_engine::string::StrDrive>::adjust_cursor"
        );
    }
}
