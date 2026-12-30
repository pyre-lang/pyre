//! Address-taking of locals: raw scalar spills, `&mut` GC-ref cells, and address escape.

use super::desugar::call::cell_method_of_call;
use super::*;
use majit_charon_reader::ullbc::{FunDecl, TypeDeclKind};
use std::collections::HashMap;

/// Widest primitive one raw scalar cell holds.
pub(in crate::front::mir) const RAW_SCALAR_SPILL_BYTES: usize = 8;
/// Char-varsize cell for a primitive whose address is taken as a raw
/// scalar pointer: a local's storage scope, or one call. `jtransform.py` `_rewrite_raw_malloc`
/// emits `OS_RAW_MALLOC_VARSIZE_CHAR`; `virtualize.py`
/// `make_virtual_raw_memory` deletes it in traces. The same TYPE as
/// `ll_slice_len_slot_new`.
pub(in crate::front::mir) const RAW_SCALAR_CELL_OWNER: &str = "Array(Char)";
/// SSA name prefix stamped on a spill-cell pointer and on copy-out
/// results (`reload_raw_scalar_addresses`). `split_ops_after_raising`
/// recognizes that trailing bundle as `finally` cleanup
/// (`rdtoa.strtod` / `FinallyBlock.handle`).
const RAW_SCALAR_SPILL_VAR: &str = "raw_scalar_spill";
const RAW_SCALAR_CLEANUP_VAR: &str = "raw_scalar_cleanup";

fn mark_raw_scalar_spill_var(var: &Variable) {
    let mut tagged = var.clone();
    tagged.rename(RAW_SCALAR_SPILL_VAR);
}

fn mark_raw_scalar_cleanup_var(var: &Variable) {
    let mut tagged = var.clone();
    tagged.rename(RAW_SCALAR_CLEANUP_VAR);
}

pub(in crate::front::mir) struct RawScalarBorrowSpill {
    pub(in crate::front::mir) fun_id: u64,
    pub(in crate::front::mir) index: usize,
    pub(in crate::front::mir) copy_out: bool,
    /// Rust `&T` / `&mut T` whose residual ABI is a pointer. An
    /// inspectable callee that does not stash the address still uses
    /// this flag; the cell's lifetime is the source's storage scope
    /// (`scoped_alloc`), not the `&T` spelling. A raw `*const T` is
    /// not this.
    pub(in crate::front::mir) call_scoped: bool,
    pub(in crate::front::mir) item_ty: ValueType,
    pub(in crate::front::mir) itemsize: usize,
    pub(in crate::front::mir) is_item_signed: bool,
}

pub(in crate::front::mir) struct RawScalarReload {
    pub(in crate::front::mir) ptr: Variable,
    pub(in crate::front::mir) copy_out: bool,
    /// Per-call cell. A function-scoped one is freed at `StorageDead` / function exit instead.
    pub(in crate::front::mir) free: bool,
    /// Borrowed place, after peeling `&mut *p` reborrows. `None` when
    /// the borrow temporary has more than one referent. Aliases of one
    /// place share `ptr`.
    pub(in crate::front::mir) place: Option<Place>,
    pub(in crate::front::mir) item_ty: ValueType,
    pub(in crate::front::mir) itemsize: usize,
    pub(in crate::front::mir) is_item_signed: bool,
}

/// One raw address covering every argument that borrows the same place.
pub(in crate::front::mir) struct RawScalarAddressGroup {
    pub(in crate::front::mir) indices: Vec<usize>,
    pub(in crate::front::mir) word: Variable,
    pub(in crate::front::mir) place: Option<Place>,
    pub(in crate::front::mir) copy_out: bool,
    pub(in crate::front::mir) item_ty: ValueType,
    pub(in crate::front::mir) itemsize: usize,
    pub(in crate::front::mir) is_item_signed: bool,
}

/// Where an address-sized integer's bits came from.
pub(in crate::front::mir) enum SpillAddressSource {
    /// `const_expr_literal` integer. The bits are not a spill address.
    Constant,
    /// The bits name this place.
    Place(Place),
    /// A parameter, a call result, arithmetic, or a projection whose
    /// stored operand is not one place.
    Unknown,
}

/// Construct an empty one-field `MutRef` cell of class `root` (`rclass.py` `InstanceRepr.new_instance`).
pub(in crate::front::mir) fn emit_mut_ref_cell_ctor(
    graph: &mut FunctionGraph,
    bb: BlockId,
    root: &str,
) -> Variable {
    let cell = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
    let root_owned = root.to_string();
    graph.block_mut(bb).operations.push(SpaceOperation {
        result: Some(cell.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_struct_ctor(Vec::new(), root_owned.clone()),
            args: Vec::new(),
            result_ty: ValueType::Ref(Some(root_owned)),
        },
    });
    cell
}

/// Store `value` into the `value` field of a `MutRef` cell (`rclass.py` `InstanceRepr.setfield`).
pub(in crate::front::mir) fn emit_mut_ref_cell_store(
    graph: &mut FunctionGraph,
    bb: BlockId,
    cell: Variable,
    root: &str,
    value: Variable,
) {
    graph.block_mut(bb).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::FieldWrite {
            base: cell,
            field: FieldDescriptor::new("value", Some(root.to_string())),
            value: LinkArg::Value(value),
            ty: ValueType::Ref(None),
        },
    });
}

/// `raw_malloc_varsize_char(itemsize)` as `OpKind::RawMalloc` with TYPE
/// `CArray(Char)`, the shape `_rewrite_raw_malloc` rewrites to
/// `OS_RAW_MALLOC_VARSIZE_CHAR`.
pub(in crate::front::mir) fn emit_raw_cell_malloc(
    graph: &mut FunctionGraph,
    bb: BlockId,
    itemsize: usize,
) -> Variable {
    use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
    use crate::translator::rtyper::lltypesystem::rffi::CArray;
    let length = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
    graph.block_mut(bb).operations.push(SpaceOperation {
        result: Some(length.clone()),
        kind: OpKind::ConstUInt(itemsize as u64),
    });
    // `lltype.malloc(flavor='raw')` is an address integer.
    // `Unknown` maps `getkind` to `'r'` (`assembler.py` `raw_store` base).
    let ptr = graph.alloc_value_var_with_type(crate::model::ConcreteType::Signed);
    graph.block_mut(bb).operations.push(SpaceOperation {
        result: Some(ptr.clone()),
        kind: OpKind::raw_malloc_with_flags(
            RAW_SCALAR_CELL_OWNER,
            Some(LowLevelType::Array(Box::new(CArray(LowLevelType::Char)))),
            false,
            true,
            false,
            Vec::new(),
            Some(length),
        ),
    });
    mark_raw_scalar_spill_var(&ptr);
    ptr
}

/// Fixed-size `lltype.malloc(STRUCT, flavor='raw')` for a by-value C
/// struct local (`lltype.py` `scoped_alloc` / `ScopedAlloc`). TYPE is
/// left empty so the annotator looks up the registered STRUCT; length
/// is absent so `_rewrite_raw_malloc` takes the fixed-size owner path.
pub(in crate::front::mir) fn emit_raw_struct_cell_malloc(
    graph: &mut FunctionGraph,
    bb: BlockId,
    owner: String,
    zero: bool,
) -> Variable {
    let ptr = graph.alloc_value_var_with_type(crate::model::ConcreteType::Signed);
    graph.block_mut(bb).operations.push(SpaceOperation {
        result: Some(ptr.clone()),
        kind: OpKind::raw_malloc_with_flags(owner, None, zero, true, false, Vec::new(), None),
    });
    ptr
}

pub(in crate::front::mir) fn emit_raw_cell_store(
    graph: &mut FunctionGraph,
    bb: BlockId,
    ptr: Variable,
    value: Variable,
    item_ty: ValueType,
    itemsize: usize,
    is_item_signed: bool,
) {
    let offset = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
    graph.block_mut(bb).operations.push(SpaceOperation {
        result: Some(offset.clone()),
        kind: OpKind::ConstInt(0),
    });
    graph.block_mut(bb).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::RawStore {
            base: ptr,
            offset,
            value,
            item_ty,
            itemsize,
            is_item_signed,
        },
    });
}

pub(in crate::front::mir) fn emit_raw_cell_load(
    graph: &mut FunctionGraph,
    bb: BlockId,
    ptr: Variable,
    item_ty: ValueType,
    itemsize: usize,
    is_item_signed: bool,
) -> Variable {
    let offset = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
    graph.block_mut(bb).operations.push(SpaceOperation {
        result: Some(offset.clone()),
        kind: OpKind::ConstInt(0),
    });
    let loaded = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
    graph.block_mut(bb).operations.push(SpaceOperation {
        result: Some(loaded.clone()),
        kind: OpKind::RawLoad {
            base: ptr,
            offset,
            item_ty,
            itemsize,
            is_item_signed,
        },
    });
    loaded
}

/// Load the pointee of a scalar-address binding. Exposed interior is
/// `LoadThroughPtr` (`InteriorPtrRepr` / `_interior_ptr_type_with_index`);
/// a raw address is `rewrite_op_raw_load`.
pub(in crate::front::mir) fn emit_scalar_address_load(
    graph: &mut FunctionGraph,
    bb: BlockId,
    ptr: Variable,
    item_ty: ValueType,
    itemsize: usize,
    is_item_signed: bool,
    kind: ScalarAddressKind,
) -> Variable {
    match kind {
        ScalarAddressKind::Interior => {
            let loaded_ct = if matches!(item_ty, ValueType::Int | ValueType::Unsigned) {
                crate::model::ConcreteType::Signed
            } else {
                crate::model::ConcreteType::Unknown
            };
            let loaded = graph.alloc_value_var_with_type(loaded_ct);
            graph.block_mut(bb).operations.push(SpaceOperation {
                result: Some(loaded.clone()),
                kind: OpKind::LoadThroughPtr {
                    ptr,
                    raw: Some(RawWordDescr {
                        item_ty,
                        itemsize,
                        is_item_signed,
                    }),
                },
            });
            loaded
        }
        ScalarAddressKind::Raw => {
            emit_raw_cell_load(graph, bb, ptr, item_ty, itemsize, is_item_signed)
        }
    }
}

/// Store through a scalar-address binding. Exposed interior is
/// `StoreThroughPtr`; a raw address is `rewrite_op_raw_store`.
pub(in crate::front::mir) fn emit_scalar_address_store(
    graph: &mut FunctionGraph,
    bb: BlockId,
    ptr: Variable,
    value: Variable,
    item_ty: ValueType,
    itemsize: usize,
    is_item_signed: bool,
    kind: ScalarAddressKind,
) {
    match kind {
        ScalarAddressKind::Interior => {
            graph.block_mut(bb).operations.push(SpaceOperation {
                result: None,
                kind: OpKind::StoreThroughPtr {
                    ptr,
                    value,
                    raw: Some(RawWordDescr {
                        item_ty,
                        itemsize,
                        is_item_signed,
                    }),
                },
            });
        }
        ScalarAddressKind::Raw => {
            emit_raw_cell_store(graph, bb, ptr, value, item_ty, itemsize, is_item_signed);
        }
    }
}

fn push_cast_int_to_ptr(graph: &mut FunctionGraph, bb: BlockId, arg: Variable) -> Variable {
    // Restored GC handle. `Unknown` makes `get_value_kind_var` report
    // `'r'` too, but align then treats the cell as a soft leftover and
    // can pull a sibling int operand into the ref bank.
    // `rbuiltin.py` `rtype_cast_int_to_ptr`.
    let result = graph.alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
    graph.block_mut(bb).operations.push(SpaceOperation {
        result: Some(result.clone()),
        kind: cast_int_to_ptr_call(arg),
    });
    result
}

pub(in crate::front::mir) fn emit_raw_cell_free(
    graph: &mut FunctionGraph,
    bb: BlockId,
    ptr: Variable,
) {
    graph.block_mut(bb).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::RawFree { ptr },
    });
}

/// Function-local primitive scalars whose address is passed as a raw
/// scalar pointer. One Char-varsize cell each, for the local's storage
/// scope (`scoped_alloc`).
pub(in crate::front::mir) struct CellScalarPlan {
    pub(in crate::front::mir) locals: bit_set::BitSet,
    pub(in crate::front::mir) descr: Vec<Option<CellDescr>>,
    pub(in crate::front::mir) has_storage_live: bit_set::BitSet,
}

/// Storage of a [`CellScalarPlan`] local. The pointer is the value
/// (`rpython/rtyper/llannotation.py` `SomePtr.union`).
#[derive(Clone, Debug, PartialEq)]
pub(in crate::front::mir) enum CellDescr {
    /// Char-varsize raw word cell (`lltype.py` `ScopedAlloc`).
    Raw {
        item_ty: ValueType,
        itemsize: usize,
        is_item_signed: bool,
    },
    /// One-field GC cell holding a reference; `root` is the `MutRef<..>` class root.
    GcRef { root: String },
    /// By-value raw C struct whose address is passed to C
    /// (`lltype.py` `scoped_alloc` of a STRUCT). `owner` / `owner_id`
    /// are the same spellings field ops of this type already use.
    RawStruct {
        owner: String,
        owner_id: majit_ir::descr::StructId,
        zero: bool,
    },
}

/// What one assignment of a `&mut` GC local borrows, shared by
/// [`Lowering::seed_conflicting_borrow_referents`] and
/// [`compute_gc_cell_locals`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::front::mir) enum GcMutRefAssignSource {
    Word,
    Cell,
    Whole(usize),
    Alias(usize),
    Other,
}

/// Classify `dest = rvalue` for a `&mut` GC local. `is_cell_reborrow` is
/// [`Lowering::reborrow_cell_param`] at seed, and Deref-of-param at
/// promotion.
pub(in crate::front::mir) fn classify_gc_mut_ref_assign_source(
    rvalue: &Rvalue,
    gc_mut_ref_locals: &bit_set::BitSet,
    gc_mut_ref_params: &std::collections::HashSet<usize>,
    is_cell_reborrow: impl Fn(&Place) -> bool,
    niche_payload_owner: impl Fn(&Place) -> Option<usize>,
) -> GcMutRefAssignSource {
    let alias = whole_local_copy_source(rvalue)
        .or_else(|| atomic_pure_reborrow_source(rvalue))
        .filter(|source| gc_mut_ref_locals.contains(*source));
    match (alias, borrowed_place_referent(rvalue)) {
        (Some(alias), _) => GcMutRefAssignSource::Alias(alias),
        (None, None) => GcMutRefAssignSource::Word,
        (None, Some(place))
            if matches!(
                rvalue,
                Rvalue::Ref { kind, .. } if borrow_kind_is_exclusive(kind)
            ) && is_cell_reborrow(&place) =>
        {
            GcMutRefAssignSource::Cell
        }
        (None, Some(place)) => match (niche_payload_owner(&place), &place.kind) {
            (Some(owner), _) => GcMutRefAssignSource::Whole(owner),
            (None, PlaceKind::Local(local)) if !gc_mut_ref_params.contains(&(*local as usize)) => {
                GcMutRefAssignSource::Whole(*local as usize)
            }
            _ => GcMutRefAssignSource::Other,
        },
    }
}

/// Residual `&T` of a parameter or field: one Char-varsize cell for the
/// enclosing function (`ScopedAlloc` of caller storage). Slot is filled
/// when the extra local is numbered.
pub(in crate::front::mir) struct FunctionScopeCellPlan {
    pub(in crate::front::mir) place: Place,
    pub(in crate::front::mir) itemsize: usize,
}

/// Numbered extra slot for a [`FunctionScopeCellPlan`].
pub(in crate::front::mir) struct FunctionScopeCell {
    pub(in crate::front::mir) slot: usize,
    pub(in crate::front::mir) place: Place,
}

/// FunDecl paths that carry an `oopspec:jit.*` marker const.
/// jtransform rewrites those calls to a box query (`jit.isconstant`)
/// instead of the rustc `&T` pointer ABI. `ordereddict.lookup` still
/// residual-executes the trampoline and is not in this set.
pub(in crate::front::mir) fn oopspec_fn_paths(llbc: &Llbc) -> &std::collections::HashSet<String> {
    llbc_derived(llbc)
        .oopspec_fn_paths
        .get_or_init(|| collect_oopspec_fn_paths(llbc))
}

fn collect_oopspec_fn_paths(llbc: &Llbc) -> std::collections::HashSet<String> {
    let mut out = std::collections::HashSet::new();
    for gd in llbc.iter_global_decls() {
        let path = gd.item_meta.name_path_stripped().to_string();
        let Some((module, leaf)) = path.rsplit_once("::") else {
            continue;
        };
        let Some(fn_leaf) = leaf.strip_prefix("oopspec_") else {
            continue;
        };
        let Some(spec) = crate::front::llbc_hints::global_marker_str(llbc, gd) else {
            continue;
        };
        if !spec.starts_with("jit.") {
            continue;
        }
        out.insert(format!("{module}::{fn_leaf}"));
        // Body-local marker: `<fn_path>::oopspec_<leaf>` — `module` is
        // already the function path.
        out.insert(module.to_string());
    }
    out
}

/// Membership of artefact-local `oopspec:jit.*` paths plus the program set.
#[derive(Clone, Copy)]
pub(in crate::front::mir) struct OopspecFns<'a> {
    local: &'a std::collections::HashSet<String>,
    program: &'a std::collections::HashSet<String>,
}

impl<'a> OopspecFns<'a> {
    pub(in crate::front::mir) fn new(
        local: &'a std::collections::HashSet<String>,
        program: &'a std::collections::HashSet<String>,
    ) -> Self {
        Self { local, program }
    }

    pub(in crate::front::mir) fn contains(&self, path: &str) -> bool {
        self.local.contains(path) || self.program.contains(path)
    }
}

fn fun_decl_has_oopspec(fd: &FunDecl, oopspec_fns: &OopspecFns<'_>) -> bool {
    oopspec_fns.contains(fd.item_meta.name_path_stripped())
}

pub(in crate::front::mir) fn call_substituted_inputs(
    fd: &FunDecl,
    generics: &serde_json::Value,
    llbc: &Llbc,
) -> Option<Vec<TyRef>> {
    let (types, consts) = crate::front::clause_spec::concrete_type_args(generics, llbc)?;
    Some(
        crate::front::clause_spec::substituted_signature(&fd.signature, llbc, &types, &consts)
            .inputs,
    )
}

/// Substituted formals of a direct `FunId::Regular` call. Empty for a
/// trait or function-pointer call, which keep the actual's existing
/// binding (`FieldInterior` / `ScalarAddress` / `One`).
pub(in crate::front::mir) fn regular_call_substituted_inputs(
    func: &CallFunc,
    llbc: &Llbc,
) -> Vec<TyRef> {
    let CallFunc::Regular(reg) = func else {
        return Vec::new();
    };
    let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
        return Vec::new();
    };
    let Some(fd) = llbc.fn_by_id(*id) else {
        return Vec::new();
    };
    call_substituted_inputs(fd, &reg.generics, llbc).unwrap_or_else(|| fd.signature.inputs.clone())
}

/// Declared `&T` / `&mut T` of a residual copy word, or `&TypeVar` that
/// a residual generic still spells. A raw pointer is the other path.
fn declared_residual_scalar_ref(
    declared: &TyRef,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> bool {
    if tyref_is_raw_pointer(declared, llbc) {
        return false;
    }
    if tyref_is_ref_of_residual_scalar_word(declared, llbc, gc_struct_ids) {
        return true;
    }
    tyref_peel_one_ref_node(declared, llbc)
        .is_some_and(|pointee| tyref_is_type_var(&TyRef::Other(pointee.clone().into()), llbc))
}

/// Residual `&T` of a copy word is the ADDRESS of that word
/// (`ResidualSlot` for `&T`; `history.py` `getkind` of a raw `Ptr`).
/// [`raw_scalar_borrow_spills`] stores the word in a cell and passes
/// that address; [`pygraph_initial_block`] / `Lowering` stamp the same
/// kind on the residual graph header so `getcalldescr` (`FUNC.ARGS`)
/// matches `FunctionReprBase.call`.
pub(in crate::front::mir) fn residual_shared_ref_arg_kind(
    ty: &TyRef,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> Option<ValueType> {
    declared_residual_scalar_ref(ty, llbc, gc_struct_ids).then_some(ValueType::Int)
}

/// Host publication for a residual dict key taken as the lltype word.
///
/// `register_rdict_key_word_inst` binds these four FunDecl paths to
/// `ll_dict_hash_of` / `ll_dict_lookup_trampoline_word` /
/// `ll_dict_lookup_store_trampoline_word` /
/// `ll_dict_contains_trampoline_word`, which take `K` by value
/// (`rordereddict.py` `ll_dict_lookup` / `d.keyhash(key)`). A path
/// missing here passes the address of the key where the word is read, and
/// the lookup misses every key. One-word keys (i64, BytesKey / StrKey /
/// ObjectKey / IdentityKey / IdentitySetKey as Ptr(STR) / OBJECTPTR) use
/// that ABI. A generic residual `&i64`
/// (`ResidualSlot` for `&T`) is not this.
fn residual_word_key_callee(fd: &FunDecl) -> bool {
    let path = fd.item_meta.name_path_str();
    let leaf = path.rsplit("::").next().unwrap_or(path);
    let leaf = leaf.split("__spec_").next().unwrap_or(leaf);
    matches!(
        leaf,
        "ll_dict_hash_of"
            | "ll_dict_lookup_trampoline"
            | "ll_dict_lookup_store_trampoline"
            | "ll_dict_contains_trampoline"
    )
}

/// Residual shared `&K` of a primitive integer is the key word itself
/// when the callee is a `_word` trampoline.
///
/// `rordereddict.py` `ll_dict_lookup` / `ll_call_lookup_function` and
/// `ll_keyhash` / `d.keyhash(key)` take the lltype value, never a
/// pointer to a `lltype.malloc(flavor='raw')` temporary. After
/// per-instantiation `DICTENTRY` layout the substituted `&i64` matches
/// [`residual_shared_ref_arg_kind`] and would otherwise spill; the
/// published `ll_dict_hash_of` / `ll_dict_lookup_trampoline_word`
/// take that word. A `&mut` out-parameter still spills. A transparent
/// GCREF wrapper (`BytesKey` / `StrKey`) is Ptr(STR), not a residual
/// scalar word (`residual_scalar_word_descr` refuses the peel), so the
/// graph already passes the GCREF; it is not this integer-key path.
fn residual_shared_integer_key_is_word(
    fd: &FunDecl,
    declared: &TyRef,
    passed: &TyRef,
    passed_ref: bool,
    passed_value: bool,
    llbc: &Llbc,
) -> bool {
    if !residual_word_key_callee(fd) {
        return false;
    }
    if ref_kind_is_mut(declared, llbc) {
        return false;
    }
    let Some(declared_pointee) = tyref_peel_one_ref_node(declared, llbc) else {
        return false;
    };
    let declared_ty = TyRef::Other(declared_pointee.clone().into());
    if !tyref_is_integer_scalar(&declared_ty, llbc) && !tyref_is_type_var(&declared_ty, llbc) {
        return false;
    }
    if passed_value {
        return tyref_is_integer_scalar(passed, llbc);
    }
    if passed_ref {
        return tyref_peel_one_ref_node(passed, llbc)
            .is_some_and(|node| tyref_is_integer_scalar(&TyRef::Other(node.clone().into()), llbc));
    }
    false
}

/// One-word Copy value the residual ABI can store in a raw scalar
/// cell: a Charon primitive, or a `repr(transparent)` handle of one
/// word. A Charon `&` / `*const` is an address and is not this.
fn tyref_is_residual_scalar_word(
    ty: &TyRef,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> bool {
    residual_scalar_word_descr(ty, llbc, gc_struct_ids).is_some()
}

fn tyref_is_ref_of_residual_scalar_word(
    ty: &TyRef,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> bool {
    if tyref_is_raw_pointer(ty, llbc) {
        return false;
    }
    tyref_peel_one_ref_node(ty, llbc).is_some_and(|pointee| {
        tyref_is_residual_scalar_word(&TyRef::Other(pointee.clone().into()), llbc, gc_struct_ids)
    })
}

fn residual_scalar_word_descr(
    ty: &TyRef,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> Option<(ValueType, usize, bool)> {
    if tyref_is_raw_pointer(ty, llbc) || output_type_is_ref(ty, llbc) {
        return None;
    }
    // Same primitive / transparent-primitive node as the cell descr
    // (`tyref_primitive_or_transparent_primitive_node`): instance
    // generics are substituted and nested wrappers peel. A `Wrap<i64>`
    // capture is then a Char-varsize cell like `Wrap(i64)`.
    if let Some(descr) = function_local_primitive_cell_descr(ty, llbc, gc_struct_ids)
        .filter(|(_, size, _)| *size > 0 && *size <= RAW_SCALAR_SPILL_BYTES)
    {
        return Some(descr);
    }
    let node = strip_ty_indirections(tyref_node(ty, llbc)?, llbc)?;
    if json_ty_is_copy_scalar(node, llbc) {
        return json_ty_raw_store_descr(node, llbc, gc_struct_ids)
            .filter(|(_, size, _)| *size > 0 && *size <= RAW_SCALAR_SPILL_BYTES);
    }
    let obj = node.as_object()?;
    if !obj.contains_key("Adt") {
        return None;
    }
    if let Some((index, _)) = tyref_transparent_nonzst_field(ty, llbc) {
        let decl = llbc.type_by_id(adt_node_def_id(node)?)?;
        if let TypeDeclKind::Struct(fields) = &decl.kind
            && let Some(field) = fields.get(index)
        {
            if let Some(descr) = residual_scalar_word_descr(&field.ty, llbc, gc_struct_ids) {
                return Some(descr);
            }
            // A Charon `&` / `*const` is an address (`getkind` of a
            // GCREF wrapper is `'ref'`). The outer gate already
            // refuses those types; peeling them back into an int word
            // would `raw_store` a GCREF.
            if tyref_is_raw_pointer(&field.ty, llbc) || output_type_is_ref(&field.ty, llbc) {
                return None;
            }
            let field_node = tyref_node(&field.ty, llbc)?;
            if json_ty_is_copy_scalar(field_node, llbc)
                && json_ty_byte_size(field_node, llbc)
                    == Some(crate::layout::target_word_size() as i64)
            {
                return Some((ValueType::Int, crate::layout::target_word_size(), false));
            }
        }
    }
    None
}

fn residual_arg_store_descr(
    ty: &TyRef,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> Option<(ValueType, usize, bool)> {
    json_ty_raw_store_descr(tyref_node(ty, llbc)?, llbc, gc_struct_ids)
        .or_else(|| residual_scalar_word_descr(ty, llbc, gc_struct_ids))
}

/// `&mut *const T` / `&mut *mut T` word that fits the existing Char-varsize
/// cell (`rffi.py` `CCHARPP` / `lltype.malloc(flavor='raw')`).
fn mut_raw_pointer_slot_spill_descr(
    ty: &TyRef,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> Option<(ValueType, usize, bool)> {
    let descr = tyref_mut_raw_pointer_slot_descr(ty, llbc, gc_struct_ids)?;
    (descr.1 > 0 && descr.1 <= RAW_SCALAR_SPILL_BYTES).then_some(descr)
}

/// Thin raw-pointer local whose bits live in a Char-varsize cell
/// (`rffi.py` `CCHARPP` item).
fn raw_pointer_word_cell_descr(
    ty: &TyRef,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> Option<(ValueType, usize, bool)> {
    let node = strip_ty_indirections(tyref_node(ty, llbc)?, llbc)?;
    let node_cow = type_node_peel_aliases_subst(node, llbc);
    let node = node_cow.as_deref().unwrap_or(node);
    if !node
        .as_object()
        .is_some_and(|obj| obj.contains_key("RawPtr"))
    {
        return None;
    }
    json_ty_raw_store_descr(node, llbc, gc_struct_ids)
        .filter(|(_, size, _)| *size > 0 && *size <= RAW_SCALAR_SPILL_BYTES)
}

/// Residual rustc `&T` of a copy word. An oopspec callee is rewritten
/// by `jtransform.py` `handle_builtin_call` and keeps the word.
fn residual_scalar_ref_callee(
    llbc: &Llbc,
    fd: &FunDecl,
    dont_look_inside: &std::collections::HashSet<String>,
    oopspec_fns: &OopspecFns<'_>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> bool {
    fun_decl_is_residual(llbc, fd, dont_look_inside, struct_fields)
        && !fun_decl_has_oopspec(fd, oopspec_fns)
        && !is_inlined_mem_exchange_path(fd.item_meta.name_path_str())
}

pub(in crate::front::mir) fn collect_cell_scalar_locals(
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    immutable_fields: &ImmutableFieldsTable,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    tombstoned_leaves: &std::collections::HashSet<String>,
    body: &Unstructured,
    arg_count: usize,
    forward: &[bool],
    dont_look_inside: &std::collections::HashSet<String>,
    oopspec_fns: &OopspecFns<'_>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> CellScalarPlan {
    let n_locals = body.locals.locals.len();
    let mut locals = bit_set::BitSet::with_capacity(n_locals);
    let mut descr = vec![None; n_locals];
    for (bb_idx, block) in body.body().iter().enumerate() {
        if !forward.get(bb_idx).copied().unwrap_or(false) {
            continue;
        }
        let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc) else {
            continue;
        };
        let CallFunc::Regular(reg) = &call.func else {
            continue;
        };
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            continue;
        };
        let Some(fd) = llbc.fn_by_id(*id) else {
            continue;
        };
        let subst_inputs = call_substituted_inputs(fd, &reg.generics, llbc);
        let inputs = subst_inputs
            .as_deref()
            .unwrap_or(fd.signature.inputs.as_slice());
        let residual_ref_callee =
            residual_scalar_ref_callee(llbc, fd, dont_look_inside, oopspec_fns, struct_fields);
        for (index, declared) in inputs.iter().enumerate() {
            if mut_raw_pointer_slot_spill_descr(declared, llbc, gc_struct_ids).is_some() {
                let Some(arg) = call.args.get(index) else {
                    continue;
                };
                let Some(passed) = operand_tyref(arg) else {
                    continue;
                };
                if mut_raw_pointer_slot_spill_descr(passed, llbc, gc_struct_ids).is_none() {
                    continue;
                }
                let Some(place) =
                    body_resolved_borrow_place(body, forward, operand_local(Some(arg)), llbc)
                else {
                    continue;
                };
                let PlaceKind::Local(id) = place.kind else {
                    continue;
                };
                bind_function_local_raw_pointer_cell(
                    &mut locals,
                    &mut descr,
                    body,
                    arg_count,
                    id as usize,
                    llbc,
                    gc_struct_ids,
                );
                continue;
            }
            let residual_ref = residual_ref_callee
                && residual_shared_ref_arg_kind(declared, llbc, gc_struct_ids).is_some();
            if raw_scalar_address_value_type(declared, llbc).is_none() && !residual_ref {
                continue;
            }
            let Some(arg) = call.args.get(index) else {
                continue;
            };
            let Some(passed) = operand_tyref(arg) else {
                continue;
            };
            let passed_ref = tyref_is_ref_of_residual_scalar_word(passed, llbc, gc_struct_ids);
            let passed_value = tyref_is_residual_scalar_word(passed, llbc, gc_struct_ids);
            if residual_ref {
                if !passed_ref && !passed_value {
                    continue;
                }
                if residual_shared_integer_key_is_word(
                    fd,
                    declared,
                    passed,
                    passed_ref,
                    passed_value,
                    llbc,
                ) {
                    continue;
                }
            } else if !passed_ref && !tyref_is_raw_ptr_of_primitive(passed, llbc) {
                continue;
            }
            let param_node = if residual_ref {
                tyref_peel_one_ref_node(declared, llbc)
            } else {
                tyref_peel_one_raw_ptr_node(declared, llbc)
            };
            let Some(param_node) = param_node else {
                continue;
            };
            let arg_node = if passed_ref {
                tyref_peel_one_ref_node(passed, llbc)
            } else if residual_ref && passed_value {
                tyref_node(passed, llbc).and_then(|node| strip_ty_indirections(node, llbc))
            } else {
                tyref_peel_one_raw_ptr_node(passed, llbc)
            };
            let Some(arg_node) = arg_node else {
                continue;
            };
            let param_pointee = TyRef::Other(param_node.clone().into());
            let arg_pointee = TyRef::Other(arg_node.clone().into());
            let arg_store = residual_arg_store_descr(&arg_pointee, llbc, gc_struct_ids);
            let Some((_, itemsize, _)) =
                residual_arg_store_descr(&param_pointee, llbc, gc_struct_ids)
                    .or_else(|| arg_store.clone())
            else {
                continue;
            };
            let Some((_, arg_size, _)) = arg_store else {
                continue;
            };
            if itemsize == 0 || itemsize > RAW_SCALAR_SPILL_BYTES || arg_size != itemsize {
                continue;
            }
            let Some(place) =
                body_resolved_borrow_place(body, forward, operand_local(Some(arg)), llbc)
            else {
                continue;
            };
            let PlaceKind::Local(id) = place.kind else {
                continue;
            };
            bind_function_local_primitive_cell(
                &mut locals,
                &mut descr,
                body,
                arg_count,
                id as usize,
                llbc,
                gc_struct_ids,
            );
        }
    }
    // One-level `*mut bool` / `*mut GCREF` (`rffi.py` `CArrayPtr`) of a
    // function-local. Every call actual of that type, direct or
    // through a fn pointer, is the cell address the callee's `CArrayPtr`
    // formal reads (`input_param_value_type`). `Rvalue::RawPtr` of that
    // cell is the `rffi.cast` producer (`rawstorage.py`).
    for (bb_idx, block) in body.body().iter().enumerate() {
        if !forward.get(bb_idx).copied().unwrap_or(false) {
            continue;
        }
        for stmt in &block.statements {
            let Ok(StmtKind::Assign(dest, rvalue)) = stmt.stmt_kind_ref() else {
                continue;
            };
            if !matches!(rvalue, Rvalue::RawPtr { .. }) {
                continue;
            }
            if tyref_cell_pointer_lltype(&dest.ty, llbc).is_none() {
                continue;
            }
            let Some(place) = borrowed_place_referent(rvalue) else {
                continue;
            };
            let peeled = body_concrete_borrow_place(body, forward, place);
            let PlaceKind::Local(id) = peeled.kind else {
                continue;
            };
            bind_function_local_primitive_cell(
                &mut locals,
                &mut descr,
                body,
                arg_count,
                id as usize,
                llbc,
                gc_struct_ids,
            );
        }
        let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc) else {
            continue;
        };
        for arg in &call.args {
            let Some(passed) = operand_tyref(arg) else {
                continue;
            };
            if tyref_cell_pointer_lltype(passed, llbc).is_none() {
                continue;
            }
            let Some(place) =
                body_resolved_borrow_place(body, forward, operand_local(Some(arg)), llbc)
            else {
                continue;
            };
            let PlaceKind::Local(id) = place.kind else {
                continue;
            };
            bind_function_local_primitive_cell(
                &mut locals,
                &mut descr,
                body,
                arg_count,
                id as usize,
                llbc,
                gc_struct_ids,
            );
        }
    }
    // Exclusive borrow of a function-local primitive stored into a
    // closure-env aggregate (`Rvalue::Aggregate`, `TypeDeclSrc::Closure`).
    // The callee writes through that address (`rewrite_op_raw_store`);
    // the parent must use the same Char-varsize cell (`rdtoa.py`
    // `strtod` `end_ptr`). A shared `&P` capture stays the peeled
    // scalar (`closure_env_shared_word_value`).
    for (bb_idx, block) in body.body().iter().enumerate() {
        if !forward.get(bb_idx).copied().unwrap_or(false) {
            continue;
        }
        for stmt in &block.statements {
            let Ok(StmtKind::Assign(dest, rvalue)) = stmt.stmt_kind_ref() else {
                continue;
            };
            let Rvalue::Aggregate(_, operands) = rvalue else {
                continue;
            };
            if !tyref_is_closure_env(&dest.ty, llbc) {
                continue;
            }
            for op in operands {
                let Some(passed) = operand_tyref(op) else {
                    continue;
                };
                if !pointer_kind_is_mut(passed, llbc, "Ref", 2) {
                    continue;
                }
                if !tyref_is_ref_of_residual_scalar_word(passed, llbc, gc_struct_ids) {
                    continue;
                }
                let Some(place) =
                    body_resolved_borrow_place(body, forward, operand_local(Some(op)), llbc)
                else {
                    continue;
                };
                let PlaceKind::Local(id) = place.kind else {
                    continue;
                };
                bind_closure_captured_cell_local(
                    &mut locals,
                    &mut descr,
                    body,
                    id as usize,
                    llbc,
                    gc_struct_ids,
                );
            }
        }
    }
    collect_raw_struct_cells(
        llbc,
        gc_struct_ids,
        immutable_fields,
        raw_alloc_flavor_structs,
        tombstoned_leaves,
        body,
        arg_count,
        forward,
        &mut locals,
        &mut descr,
    );
    let mut has_storage_live = bit_set::BitSet::with_capacity(n_locals);
    for block in body.body() {
        for stmt in &block.statements {
            let Ok(StmtKind::StorageLive(local)) = stmt.stmt_kind_ref() else {
                continue;
            };
            let local = *local as usize;
            if locals.contains(local) {
                has_storage_live.insert(local);
            }
        }
    }
    CellScalarPlan {
        locals,
        descr,
        has_storage_live,
    }
}

/// By-value raw C struct whose `RawPtr` is passed to C, or which is moved
/// into a call as its address (`lltype.py` `scoped_alloc` of a STRUCT).
/// All of (a)–(e) must hold; otherwise the local keeps today's lowering.
fn collect_raw_struct_cells(
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    immutable_fields: &ImmutableFieldsTable,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    tombstoned_leaves: &std::collections::HashSet<String>,
    body: &Unstructured,
    arg_count: usize,
    forward: &[bool],
    locals: &mut bit_set::BitSet,
    descr: &mut [Option<CellDescr>],
) {
    let n_locals = body.locals.locals.len();
    let mut candidates = bit_set::BitSet::with_capacity(n_locals);
    for (bb_idx, block) in body.body().iter().enumerate() {
        if !forward.get(bb_idx).copied().unwrap_or(false) {
            continue;
        }
        for stmt in &block.statements {
            let Ok(StmtKind::Assign(_, rvalue)) = stmt.stmt_kind_ref() else {
                continue;
            };
            let Rvalue::RawPtr { place, .. } = rvalue else {
                continue;
            };
            let peeled = body_concrete_borrow_place(body, forward, clone_place(place));
            let PlaceKind::Local(id) = peeled.kind else {
                continue;
            };
            candidates.insert(id as usize);
        }
        let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc) else {
            continue;
        };
        // `lltype.scoped_alloc(STRUCT, zero=True)`: the zeroed STRUCT has no
        // other storage, whoever takes its address.
        if let PlaceKind::Local(id) = call.dest.kind
            && call_is_mem_zeroed(llbc, call)
        {
            candidates.insert(id as usize);
        }
        for arg in &call.args {
            if let Operand::Move(place) = arg
                && let PlaceKind::Local(id) = place.kind
                && struct_argument_is_its_address(&place.ty, llbc)
            {
                candidates.insert(id as usize);
            }
        }
    }
    if candidates.is_empty() {
        return;
    }
    let loop_headers = mir_cfg_loop_headers(llbc, body);
    let need_dom = loop_headers.iter().any(|&h| h);
    let dom = need_dom.then(|| block_dominators(llbc, body));
    let mut storage_lives = vec![Vec::new(); n_locals];
    for (bb, block) in body.body().iter().enumerate() {
        for stmt in &block.statements {
            if let Ok(StmtKind::StorageLive(id)) = stmt.stmt_kind_ref() {
                let id = *id as usize;
                if id < n_locals {
                    storage_lives[id].push(bb);
                }
            }
        }
    }
    for id in &candidates {
        if locals.contains(id) {
            continue;
        }
        if id == 0 || id <= arg_count {
            continue;
        }
        let Some(decl) = body.locals.locals.get(id) else {
            continue;
        };
        // The malloc and every field access through it are of one STRUCT, so
        // they have one `_gckind`.
        if !tyref_is_raw_struct_value(&decl.ty, llbc, gc_struct_ids)
            || container_declared_gc(
                &decl.ty,
                llbc,
                gc_struct_ids,
                immutable_fields,
                raw_alloc_flavor_structs,
            ) != Some(false)
        {
            continue;
        }
        let Some(zero) = raw_struct_cell_zero_flag(
            llbc,
            body,
            forward,
            id,
            &loop_headers,
            dom.as_deref(),
            &storage_lives[id],
        ) else {
            continue;
        };
        let Some((owner, owner_id)) = raw_struct_cell_owner(&decl.ty, llbc, tombstoned_leaves)
        else {
            continue;
        };
        locals.insert(id);
        descr[id] = Some(CellDescr::RawStruct {
            owner,
            owner_id,
            zero,
        });
    }
}

/// Class root and layout identity of a cell's STRUCT. `ScopedAlloc`
/// allocates exactly `T`: a generic instance whose class root does not
/// name its arguments has no TYPE to look up, and is no cell.
fn raw_struct_cell_owner(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<(String, majit_ir::descr::StructId)> {
    let node = tyref_node(ty, llbc).and_then(|n| strip_ty_indirections(n, llbc))?;
    let node = type_node_peel_aliases(node, llbc)?;
    let head = node.get("Adt")?.as_object()?;
    let td = llbc.type_by_id(type_decl_ref_adt_id(head)?)?;
    let name_path = td.item_meta.name_path_str();
    let adt = concrete_instantiation_adt(Some(head), tyref_adt_map(ty, llbc), llbc)?;
    let owner = adt_use_class_root(&name_path, adt, llbc, tombstoned);
    let template =
        majit_ir::descr::StructId::from_canonical(&decl_path_for_tombstone(&name_path, tombstoned));
    let owner_id = concrete_adt_struct_id(template, Some(adt), llbc, tombstoned);
    if owner_id != template && owner == class_identity_spelling(&name_path, tombstoned) {
        return None;
    }
    Some((owner, owner_id))
}

/// A struct wider than two words is passed to a call as the address of the
/// caller's storage.
fn struct_argument_is_its_address(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_node(ty, llbc)
        .and_then(|node| json_ty_byte_size(node, llbc))
        .is_some_and(|size| size > 2 * crate::layout::target_word_size() as i64)
}

/// `N` of a `[T; N]` whose length is a literal.
pub(in crate::front::mir) fn tyref_array_length(ty: &TyRef, llbc: &Llbc) -> Option<usize> {
    let node = strip_ty_indirections(tyref_node(ty, llbc)?, llbc)?;
    let length = node.get("Array")?.as_array()?.get(1)?;
    charon_array_len_to_string(length, llbc).parse().ok()
}

/// `ty` is `[T; N]`, or a by-value struct that inlines one at any depth.
fn tyref_holds_inline_array(ty: &TyRef, llbc: &Llbc) -> bool {
    if tyref_array_item(ty, llbc).is_some() {
        return true;
    }
    tyref_node(ty, llbc)
        .and_then(|node| type_node_peel_aliases(node, llbc))
        .and_then(adt_node_def_id)
        .and_then(|id| llbc.type_by_id(id))
        .and_then(|td| type_decl_struct_fields(td, llbc))
        .is_some_and(|fields| {
            fields.iter().any(|field| {
                tyref_holds_inline_array(&tyref_subst_bound_typevar(&field.ty, ty, llbc), llbc)
            })
        })
}

/// `core::mem::zeroed`: `lltype.malloc(STRUCT, flavor='raw', zero=True)`
/// when it is the unique whole-value assignment of a raw struct cell.
pub(in crate::front::mir) fn call_is_mem_zeroed(llbc: &Llbc, call: &CallPayload) -> bool {
    let CallFunc::Regular(reg) = &call.func else {
        return false;
    };
    regular_call_name_path(reg, llbc)
        .is_some_and(|path| matches!(path.as_str(), "core::mem::zeroed" | "std::mem::zeroed"))
}

fn operand_is_whole_local(op: &Operand, id: usize) -> bool {
    match op {
        Operand::Copy(p) | Operand::Move(p) => {
            matches!(p.kind, PlaceKind::Local(i) if i as usize == id)
        }
        Operand::Const(_) => false,
    }
}

fn rvalue_reads_whole_local(rvalue: &Rvalue, id: usize) -> bool {
    match rvalue {
        Rvalue::Use(op, _) => operand_is_whole_local(op, id),
        Rvalue::Aggregate(_, ops) => ops.iter().any(|op| operand_is_whole_local(op, id)),
        Rvalue::BinaryOp(_, a, b) => operand_is_whole_local(a, id) || operand_is_whole_local(b, id),
        Rvalue::UnaryOp(_, op) | Rvalue::Cast(_, op, _) | Rvalue::ShallowInitBox(op, _) => {
            operand_is_whole_local(op, id)
        }
        Rvalue::Repeat { operand, .. } => operand_is_whole_local(operand, id),
        Rvalue::Ref { .. }
        | Rvalue::RawPtr { .. }
        | Rvalue::Len(_)
        | Rvalue::Discriminant(_)
        | Rvalue::NullaryOp(_, _)
        | Rvalue::Unknown => false,
    }
}

fn rvalue_is_candidate_address(
    body: &Unstructured,
    forward: &[bool],
    rvalue: &Rvalue,
    candidate: usize,
    address_locals: &bit_set::BitSet,
) -> bool {
    if let Some(place) = borrowed_place_referent(rvalue) {
        let peeled = body_concrete_borrow_place(body, forward, place);
        if matches!(peeled.kind, PlaceKind::Local(i) if i as usize == candidate) {
            return true;
        }
    }
    match rvalue {
        Rvalue::Use(op, _) | Rvalue::Cast(_, op, _) => {
            operand_local(Some(op)).is_some_and(|l| address_locals.contains(l))
        }
        Rvalue::UnaryOp(_, operand) => {
            operand_local(Some(operand)).is_some_and(|l| address_locals.contains(l))
        }
        _ => false,
    }
}

fn dest_escapes_cell_scope(dest: &Place) -> bool {
    match &dest.kind {
        PlaceKind::Local(0) => true,
        PlaceKind::Local(_) => false,
        PlaceKind::Global { .. } | PlaceKind::Projection(..) | PlaceKind::Unknown => true,
    }
}

/// Unique whole-value assignment is `Aggregate` or `mem::zeroed`, not
/// inside a loop that `StorageLive` sits outside of, and the local is
/// never copied as a whole value and its address does not escape. A move
/// into a call that takes the address is no copy.
fn raw_struct_cell_zero_flag(
    llbc: &Llbc,
    body: &Unstructured,
    forward: &[bool],
    id: usize,
    loop_headers: &[bool],
    dom: Option<&[bit_set::BitSet]>,
    storage_lives: &[usize],
) -> Option<bool> {
    let mut n_allowed = 0usize;
    let mut zero = false;
    let mut assign_bb = None;
    let mut other_whole = false;
    let mut whole_read = false;
    let mut address_locals = bit_set::BitSet::with_capacity(body.locals.locals.len());
    let mut changed = true;
    while changed {
        changed = false;
        for (bb_idx, block) in body.body().iter().enumerate() {
            if !forward.get(bb_idx).copied().unwrap_or(false) {
                continue;
            }
            for stmt in &block.statements {
                let Ok(StmtKind::Assign(dest, rvalue)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                if !rvalue_is_candidate_address(body, forward, rvalue, id, &address_locals) {
                    continue;
                }
                let PlaceKind::Local(n) = dest.kind else {
                    continue;
                };
                if n as usize != 0 && address_locals.insert(n as usize) {
                    changed = true;
                }
            }
        }
    }
    let mut address_escapes = false;
    for (bb_idx, block) in body.body().iter().enumerate() {
        if !forward.get(bb_idx).copied().unwrap_or(false) {
            continue;
        }
        for stmt in &block.statements {
            let Ok(StmtKind::Assign(dest, rvalue)) = stmt.stmt_kind_ref() else {
                continue;
            };
            if rvalue_reads_whole_local(rvalue, id) {
                whole_read = true;
            }
            if dest_escapes_cell_scope(dest)
                && rvalue_is_candidate_address(body, forward, rvalue, id, &address_locals)
            {
                address_escapes = true;
            }
            let PlaceKind::Local(dest_id) = dest.kind else {
                continue;
            };
            if dest_id as usize != id {
                continue;
            }
            match rvalue {
                Rvalue::Aggregate(_, _) => {
                    n_allowed += 1;
                    assign_bb = Some(bb_idx);
                }
                _ => other_whole = true,
            }
        }
        match block.term_ref(llbc) {
            Ok(TermKind::Call { call, .. }) => {
                for arg in &call.args {
                    if operand_is_whole_local(arg, id)
                        && !matches!(arg, Operand::Move(place)
                            if struct_argument_is_its_address(&place.ty, llbc))
                    {
                        whole_read = true;
                    }
                }
                if let PlaceKind::Local(dest_id) = call.dest.kind
                    && dest_id as usize == id
                {
                    if call_is_mem_zeroed(llbc, call) {
                        n_allowed += 1;
                        zero = true;
                        assign_bb = Some(bb_idx);
                    } else {
                        other_whole = true;
                    }
                }
            }
            Ok(TermKind::Switch { discr, .. }) => {
                if operand_is_whole_local(discr, id) {
                    whole_read = true;
                }
            }
            _ => {}
        }
    }
    if n_allowed != 1 || other_whole || whole_read || address_escapes {
        return None;
    }
    let assign_bb = assign_bb?;
    if zero && raw_struct_cell_used_before(llbc, body, forward, id, assign_bb) {
        return None;
    }
    let live_blocks: Vec<usize> = if storage_lives.is_empty() {
        vec![0]
    } else {
        storage_lives.to_vec()
    };
    if let Some(dom) = dom {
        for (h, is_header) in loop_headers.iter().enumerate() {
            if !*is_header {
                continue;
            }
            let header_doms_assign = dom.get(assign_bb).is_some_and(|d| d.contains(h));
            let header_doms_live = live_blocks
                .iter()
                .all(|&l| dom.get(l).is_some_and(|d| d.contains(h)));
            if header_doms_assign && !header_doms_live {
                return None;
            }
        }
    }
    Some(zero)
}

/// Some path from the storage of local `id` to the terminator of
/// `assign_bb` names the local. The malloc is then not the place of a
/// `mem::zeroed` assignment: `llmemory.py` `raw_memclear` clears what was
/// written before it.
fn raw_struct_cell_used_before(
    llbc: &Llbc,
    body: &Unstructured,
    forward: &[bool],
    id: usize,
    assign_bb: usize,
) -> bool {
    let watched: bit_set::BitSet = std::iter::once(id).collect();
    let mut preds = vec![Vec::new(); body.body().len()];
    for bb in (0..body.body().len()).filter(|&bb| forward.get(bb).copied().unwrap_or(false)) {
        for succ in block_normal_successors(llbc, body, bb) {
            preds[succ].push(bb);
        }
    }
    let mut seen = bit_set::BitSet::with_capacity(body.body().len());
    let mut work = vec![assign_bb];
    while let Some(bb) = work.pop() {
        if !seen.insert(bb) {
            continue;
        }
        let block = &body.body()[bb];
        if bb != assign_bb && mentions_local(block.terminator.kind_value(), &watched) {
            return true;
        }
        let mut stored = false;
        for stmt in block.statements.iter().rev() {
            if matches!(stmt.stmt_kind_ref(), Ok(StmtKind::StorageLive(live)) if *live as usize == id)
            {
                stored = true;
                break;
            }
            if mentions_local(stmt.kind_value(), &watched) {
                return true;
            }
        }
        if !stored {
            work.extend(preds[bb].iter().copied());
        }
    }
    false
}

fn bind_function_local_primitive_cell(
    locals: &mut bit_set::BitSet,
    descr: &mut [Option<CellDescr>],
    body: &Unstructured,
    arg_count: usize,
    id: usize,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) {
    // Residual `&T` of a parameter stays a function-scope spill
    // (`collect_function_scope_spill_cells`). A closure capture of that
    // same argument is [`bind_closure_captured_cell_local`].
    if id <= arg_count {
        return;
    }
    bind_cell_scalar_local(
        locals,
        descr,
        body,
        id,
        llbc,
        gc_struct_ids,
        primitive_scalar_cell_descr,
    );
}

/// Function-local `*const T` / `*mut T` whose address is taken as
/// `&mut *const T` (`rffi.py` `CCHARPP` cell of one pointer word).
fn bind_function_local_raw_pointer_cell(
    locals: &mut bit_set::BitSet,
    descr: &mut [Option<CellDescr>],
    body: &Unstructured,
    arg_count: usize,
    id: usize,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) {
    if id <= arg_count {
        return;
    }
    bind_cell_scalar_local(
        locals,
        descr,
        body,
        id,
        llbc,
        gc_struct_ids,
        raw_pointer_word_cell_descr,
    );
}

/// Exclusive capture of a by-value primitive, or of a `repr(transparent)`
/// wrapper of one, including a function argument (`rdtoa.py` `strtod`
/// `end_ptr`). Local 0 is the return slot.
fn bind_closure_captured_cell_local(
    locals: &mut bit_set::BitSet,
    descr: &mut [Option<CellDescr>],
    body: &Unstructured,
    id: usize,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) {
    if id == 0 {
        return;
    }
    bind_cell_scalar_local(
        locals,
        descr,
        body,
        id,
        llbc,
        gc_struct_ids,
        function_local_primitive_cell_descr,
    );
}

fn bind_cell_scalar_local(
    locals: &mut bit_set::BitSet,
    descr: &mut [Option<CellDescr>],
    body: &Unstructured,
    id: usize,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    cell_descr_of: impl FnOnce(
        &TyRef,
        &Llbc,
        &std::collections::HashSet<majit_ir::descr::StructId>,
    ) -> Option<(ValueType, usize, bool)>,
) {
    if locals.contains(id) {
        return;
    }
    let Some(decl) = body.locals.locals.get(id) else {
        return;
    };
    let Some((item_ty, itemsize, is_item_signed)) = cell_descr_of(&decl.ty, llbc, gc_struct_ids)
    else {
        return;
    };
    locals.insert(id);
    descr[id] = Some(CellDescr::Raw {
        item_ty,
        itemsize,
        is_item_signed,
    });
}

pub(in crate::front::mir) fn primitive_scalar_cell_descr(
    ty: &TyRef,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> Option<(ValueType, usize, bool)> {
    if !tyref_is_primitive_scalar(ty, llbc) {
        return None;
    }
    tyref_node(ty, llbc).and_then(|node| json_ty_raw_store_descr(node, llbc, gc_struct_ids))
}

/// Char-varsize cell descr of a function-local primitive, or of a
/// `repr(transparent)` wrapper whose unique field is that primitive.
/// A transparent GCREF newtype is not a primitive and stays out.
/// The same descr `rewrite_op_raw_load` / `rewrite_op_raw_store` use
/// for a cell-address pointee (`tyref_primitive_or_transparent_primitive_node`).
pub(in crate::front::mir) fn function_local_primitive_cell_descr(
    ty: &TyRef,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> Option<(ValueType, usize, bool)> {
    tyref_primitive_or_transparent_primitive_node(ty, llbc)
        .and_then(|node| json_ty_raw_store_descr(&node, llbc, gc_struct_ids))
}

/// Residual `&T` of a parameter or field: one Char-varsize cell for the
/// enclosing function, freed on every modeled exit (`scoped_alloc` of
/// caller storage). A function-local primitive already in `cell_locals`
/// keeps that local's storage scope. A `Cell` method that
/// [`Lowering::lower_call`] folds to a field op passes no address, so its
/// receiver gets no cell.
pub(in crate::front::mir) fn collect_function_scope_spill_cells(
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    body: &Unstructured,
    arg_count: usize,
    forward: &[bool],
    dont_look_inside: &std::collections::HashSet<String>,
    oopspec_fns: &OopspecFns<'_>,
    cell_locals: &bit_set::BitSet,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Vec<FunctionScopeCellPlan> {
    let mut out = Vec::new();
    for (bb_idx, block) in body.body().iter().enumerate() {
        if !forward.get(bb_idx).copied().unwrap_or(false) {
            continue;
        }
        let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc) else {
            continue;
        };
        let CallFunc::Regular(reg) = &call.func else {
            continue;
        };
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            continue;
        };
        let Some(fd) = llbc.fn_by_id(*id) else {
            continue;
        };
        if call_is_cell_field_op(llbc, body, forward, reg, &call.args, &call.dest.ty) {
            continue;
        }
        let subst_inputs = call_substituted_inputs(fd, &reg.generics, llbc);
        let inputs = subst_inputs
            .as_deref()
            .unwrap_or(fd.signature.inputs.as_slice());
        let residual_ref_callee =
            residual_scalar_ref_callee(llbc, fd, dont_look_inside, oopspec_fns, struct_fields);
        for (index, declared) in inputs.iter().enumerate() {
            if let Some((_, itemsize, _)) =
                mut_raw_pointer_slot_spill_descr(declared, llbc, gc_struct_ids)
            {
                let Some(arg) = call.args.get(index) else {
                    continue;
                };
                let Some(passed) = operand_tyref(arg) else {
                    continue;
                };
                if mut_raw_pointer_slot_spill_descr(passed, llbc, gc_struct_ids).is_none() {
                    continue;
                }
                let Some(place) = body_spill_source_place(
                    body,
                    forward,
                    operand_local(Some(arg)),
                    arg_count,
                    llbc,
                ) else {
                    continue;
                };
                if place_is_planned_cell(&place, cell_locals) {
                    continue;
                }
                if out
                    .iter()
                    .any(|cell: &FunctionScopeCellPlan| places_alias(&cell.place, &place))
                {
                    continue;
                }
                out.push(FunctionScopeCellPlan { place, itemsize });
                continue;
            }
            let residual_ref = residual_ref_callee
                && residual_shared_ref_arg_kind(declared, llbc, gc_struct_ids).is_some();
            if raw_scalar_address_value_type(declared, llbc).is_none() && !residual_ref {
                continue;
            }
            let Some(arg) = call.args.get(index) else {
                continue;
            };
            let Some(passed) = operand_tyref(arg) else {
                continue;
            };
            let passed_ref = tyref_is_ref_of_residual_scalar_word(passed, llbc, gc_struct_ids);
            let passed_value = tyref_is_residual_scalar_word(passed, llbc, gc_struct_ids);
            if residual_ref {
                if !passed_ref && !passed_value {
                    continue;
                }
                if residual_shared_integer_key_is_word(
                    fd,
                    declared,
                    passed,
                    passed_ref,
                    passed_value,
                    llbc,
                ) {
                    continue;
                }
            } else if !passed_ref {
                let residual_raw_value = residual_ref_callee && passed_value;
                if !residual_raw_value {
                    continue;
                }
            }
            let residual_value = residual_ref_callee && passed_value && !passed_ref;
            if !residual_ref && !residual_value {
                continue;
            }
            let param_node = if residual_ref {
                tyref_peel_one_ref_node(declared, llbc)
            } else {
                tyref_peel_one_raw_ptr_node(declared, llbc)
            };
            let Some(param_node) = param_node else {
                continue;
            };
            let arg_node = if passed_ref {
                tyref_peel_one_ref_node(passed, llbc)
            } else if residual_value {
                tyref_node(passed, llbc).and_then(|node| strip_ty_indirections(node, llbc))
            } else {
                tyref_peel_one_raw_ptr_node(passed, llbc)
            };
            let Some(arg_node) = arg_node else {
                continue;
            };
            let param_pointee = TyRef::Other(param_node.clone().into());
            let arg_pointee = TyRef::Other(arg_node.clone().into());
            let arg_store = residual_arg_store_descr(&arg_pointee, llbc, gc_struct_ids);
            let Some((_, itemsize, _)) =
                residual_arg_store_descr(&param_pointee, llbc, gc_struct_ids)
                    .or_else(|| arg_store.clone())
            else {
                continue;
            };
            let Some((_, arg_size, _)) = arg_store else {
                continue;
            };
            if itemsize == 0 || itemsize > RAW_SCALAR_SPILL_BYTES || arg_size != itemsize {
                continue;
            }
            let Some(place) =
                body_spill_source_place(body, forward, operand_local(Some(arg)), arg_count, llbc)
            else {
                continue;
            };
            if place_is_planned_cell(&place, cell_locals) {
                continue;
            }
            if out
                .iter()
                .any(|cell: &FunctionScopeCellPlan| places_alias(&cell.place, &place))
            {
                continue;
            }
            out.push(FunctionScopeCellPlan { place, itemsize });
        }
    }
    out
}

/// Whether [`Lowering::lower_call`] folds the call to a field op:
/// [`cell_method_of_call`] on a receiver whose one definition borrows a
/// field place. [`Lowering::records_atomic_ref_place`] keeps that place
/// (or `InteriorPtrRepr` does), so [`Lowering::mem_slot`] answers it.
/// A `&Cell` parameter has no field place and the call stays.
fn call_is_cell_field_op(
    llbc: &Llbc,
    body: &Unstructured,
    forward: &[bool],
    reg: &RegularCall,
    args: &[Operand],
    dest_ty: &TyRef,
) -> bool {
    let value = args.get(1);
    let value_const_ty = value.and_then(|op| const_operand_tyref(op, llbc));
    let value_ty = value.and_then(operand_tyref).or(value_const_ty.as_ref());
    if cell_method_of_call(llbc, reg, args.len(), value_ty, dest_ty).is_none() {
        return false;
    }
    let Some(local) = operand_local(args.first()) else {
        return false;
    };
    !compute_multi_assigned_locals(llbc, body).contains(&local)
        && body
            .body()
            .iter()
            .zip(forward)
            .filter(|(_, reached)| **reached)
            .flat_map(|(block, _)| &block.statements)
            .any(|stmt| {
                matches!(
                    stmt.stmt_kind_ref(),
                    Ok(StmtKind::Assign(dest, Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. }))
                        if matches!(dest.kind, PlaceKind::Local(index) if index as usize == local)
                            && matches!(
                                &place.kind,
                                PlaceKind::Projection(_, elem) if projection_is_named_field(elem)
                            )
                )
            })
}

fn place_is_planned_cell(place: &Place, cell_locals: &bit_set::BitSet) -> bool {
    match &place.kind {
        PlaceKind::Local(id) => cell_locals.contains(*id as usize),
        PlaceKind::Projection(inner, _) => place_is_planned_cell(inner, cell_locals),
        PlaceKind::Global { .. } | PlaceKind::Unknown => false,
    }
}

/// Blocks that keep a cell pointer live. A local with no `StorageLive`
/// is live on every forward-reached block. Otherwise the scope is the
/// DFS from each `StorageLive` that stops at `StorageDead` (that block
/// is in scope; its successors are not). A back-edge to a loop header
/// that `StorageLive` does not dominate stays out: the pointer is
/// malloc'd at `StorageLive`, so a preheader such as bb0 has none.
pub(in crate::front::mir) fn cell_scope_extra_live(
    llbc: &Llbc,
    body: &Unstructured,
    plan: &CellScalarPlan,
    forward: &[bool],
) -> Vec<Vec<usize>> {
    let n_blocks = body.body().len();
    let mut extra = vec![Vec::new(); n_blocks];
    let is_raw = |local: usize| {
        matches!(
            plan.descr.get(local).and_then(Option::as_ref),
            Some(CellDescr::Raw { .. } | CellDescr::RawStruct { .. })
        )
    };
    let need_dom = plan
        .locals
        .iter()
        .any(|local| is_raw(local) && plan.has_storage_live.contains(local));
    let dom = need_dom.then(|| block_dominators(llbc, body));
    for local in &plan.locals {
        if !is_raw(local) {
            continue;
        }
        if plan.has_storage_live.contains(local) {
            let dom = dom
                .as_deref()
                .expect("StorageLive cells compute dominators");
            for bb in cell_storage_scope_blocks(llbc, body, local, n_blocks, dom).iter() {
                extra[bb].push(local);
            }
        } else {
            for (bb, reached) in forward.iter().enumerate() {
                if *reached {
                    extra[bb].push(local);
                }
            }
        }
    }
    extra
}

fn cell_storage_scope_blocks(
    llbc: &Llbc,
    body: &Unstructured,
    local: usize,
    n_blocks: usize,
    dom: &[bit_set::BitSet],
) -> bit_set::BitSet {
    let mut lives = Vec::new();
    let mut deads = bit_set::BitSet::with_capacity(n_blocks);
    for (bb, block) in body.body().iter().enumerate() {
        for stmt in &block.statements {
            match stmt.stmt_kind_ref() {
                Ok(StmtKind::StorageLive(id)) if *id as usize == local => lives.push(bb),
                Ok(StmtKind::StorageDead(id)) if *id as usize == local => {
                    deads.insert(bb);
                }
                _ => {}
            }
        }
    }
    let mut seen = bit_set::BitSet::with_capacity(n_blocks);
    let mut scope = bit_set::BitSet::with_capacity(n_blocks);
    let mut stack = lives.clone();
    while let Some(bb) = stack.pop() {
        if !seen.insert(bb) {
            continue;
        }
        if !lives
            .iter()
            .any(|&live| dom.get(bb).is_some_and(|d| d.contains(live)))
        {
            continue;
        }
        scope.insert(bb);
        if deads.contains(bb) {
            continue;
        }
        for succ in successor_blocks(llbc, body, bb, true) {
            stack.push(succ);
        }
    }
    scope
}

fn body_resolved_borrow_place(
    body: &Unstructured,
    forward: &[bool],
    arg_local: Option<usize>,
    llbc: &Llbc,
) -> Option<Place> {
    let local = arg_local?;
    let place = if let Some(place) = body_argument_borrow_place(body, forward, local) {
        place
    } else {
        body_pointer_place_of_local(body, forward, local, 0, llbc)?
    };
    Some(body_concrete_borrow_place(body, forward, place))
}

/// Place a residual `&T` names. A parameter with no `Ref` assign is the
/// parameter local itself (caller storage, no `StorageLive`).
fn body_spill_source_place(
    body: &Unstructured,
    forward: &[bool],
    arg_local: Option<usize>,
    arg_count: usize,
    llbc: &Llbc,
) -> Option<Place> {
    if let Some(place) = body_resolved_borrow_place(body, forward, arg_local, llbc) {
        return Some(place);
    }
    let local = arg_local?;
    if local == 0 || local > arg_count {
        return None;
    }
    let decl = body.locals.locals.get(local)?;
    Some(Place {
        kind: PlaceKind::Local(local as u64),
        ty: clone_tyref(&decl.ty),
    })
}

/// `&raw mut *_r` where `_r = &mut x` is `x`, the same peel
/// [`Lowering::concrete_borrow_place`] does from `atomic_ref_place`.
fn body_concrete_borrow_place(body: &Unstructured, forward: &[bool], mut place: Place) -> Place {
    for _ in 0..8 {
        let PlaceKind::Projection(inner, elem) = &place.kind else {
            break;
        };
        let ProjectionElem::Atom(name) = elem else {
            break;
        };
        if name != "Deref" {
            break;
        }
        let PlaceKind::Local(local) = inner.kind else {
            break;
        };
        let Some(next) = body_argument_borrow_place(body, forward, local as usize) else {
            break;
        };
        place = next;
    }
    place
}

fn body_argument_borrow_place(
    body: &Unstructured,
    forward: &[bool],
    local: usize,
) -> Option<Place> {
    body_argument_borrow_place_at(body, forward, local, 0)
}

/// Immediate referent of a borrow rvalue, a `PtrToPtr` of one
/// (`&mut x as *mut T`), or a copy of a local that names one.
/// Mirrors [`Lowering::rvalue_borrow_origin`] so `collect_cell_scalar_locals`
/// sees the same function-local as the call-site spill (`rffi.scoped_alloc`).
fn body_rvalue_borrow_origin(
    body: &Unstructured,
    forward: &[bool],
    rvalue: &Rvalue,
    depth: u8,
) -> Option<Place> {
    if let Some(place) = borrowed_place_referent(rvalue) {
        return Some(place);
    }
    match rvalue {
        Rvalue::Use(op, _) => body_operand_borrow_origin(body, forward, op, depth),
        Rvalue::Cast(kind, op, _) if cast_kind_is_ptr_to_ptr(kind) => {
            body_operand_borrow_origin(body, forward, op, depth)
        }
        Rvalue::UnaryOp(op, operand) if unary_op_is_cast(op) && cast_kind_is_ptr_to_ptr(op) => {
            body_operand_borrow_origin(body, forward, operand, depth)
        }
        _ => None,
    }
}

fn body_operand_borrow_origin(
    body: &Unstructured,
    forward: &[bool],
    op: &Operand,
    depth: u8,
) -> Option<Place> {
    match op {
        Operand::Copy(place) | Operand::Move(place) => {
            let PlaceKind::Local(id) = place.kind else {
                return None;
            };
            body_argument_borrow_place_at(body, forward, id as usize, depth + 1)
        }
        Operand::Const(_) => None,
    }
}

fn body_peel_deref_borrow(body: &Unstructured, forward: &[bool], place: Place, depth: u8) -> Place {
    if depth >= 8 {
        return place;
    }
    let PlaceKind::Projection(inner, ProjectionElem::Atom(name)) = &place.kind else {
        return place;
    };
    if name != "Deref" {
        return place;
    }
    let PlaceKind::Local(id) = inner.kind else {
        return place;
    };
    match body_argument_borrow_place_at(body, forward, id as usize, depth + 1) {
        Some(next) => next,
        None => place,
    }
}

fn body_argument_borrow_place_at(
    body: &Unstructured,
    forward: &[bool],
    local: usize,
    depth: u8,
) -> Option<Place> {
    if depth > 8 {
        return None;
    }
    let mut found = None;
    for (bb_idx, block) in body.body().iter().enumerate() {
        if !forward.get(bb_idx).copied().unwrap_or(false) {
            continue;
        }
        for stmt in &block.statements {
            let Ok(StmtKind::Assign(dest, rvalue)) = stmt.stmt_kind_ref() else {
                continue;
            };
            let PlaceKind::Local(index) = dest.kind else {
                continue;
            };
            if index as usize != local {
                continue;
            }
            let Some(place) = body_rvalue_borrow_origin(body, forward, rvalue, depth) else {
                continue;
            };
            let place = body_peel_deref_borrow(body, forward, place, depth);
            if found.is_some() {
                return None;
            }
            found = Some(place);
        }
    }
    found
}

fn body_pointer_place_of_local(
    body: &Unstructured,
    forward: &[bool],
    local: usize,
    depth: u8,
    llbc: &Llbc,
) -> Option<Place> {
    if depth > 8 {
        return None;
    }
    let mut found = None;
    for (bb_idx, block) in body.body().iter().enumerate() {
        if !forward.get(bb_idx).copied().unwrap_or(false) {
            continue;
        }
        for stmt in &block.statements {
            let Ok(StmtKind::Assign(dest, rvalue)) = stmt.stmt_kind_ref() else {
                continue;
            };
            let PlaceKind::Local(index) = dest.kind else {
                continue;
            };
            if index as usize != local {
                continue;
            }
            let place =
                body_rvalue_pointer_place(body, forward, rvalue, depth, Some(&dest.ty), llbc)?;
            if found.is_some() {
                return None;
            }
            found = Some(place);
        }
    }
    found
}

fn body_rvalue_pointer_place(
    body: &Unstructured,
    forward: &[bool],
    rvalue: &Rvalue,
    depth: u8,
    dest_ty: Option<&TyRef>,
    llbc: &Llbc,
) -> Option<Place> {
    match rvalue {
        Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => Some(place.clone()),
        Rvalue::Use(op, _) => body_operand_pointer_place(body, forward, op, depth, llbc),
        Rvalue::Cast(kind, op, target_ty)
            if cast_preserves_spill_address(kind, Some(target_ty), llbc) =>
        {
            body_operand_pointer_place(body, forward, op, depth, llbc)
        }
        Rvalue::UnaryOp(op, operand)
            if unary_op_is_cast(op) && cast_preserves_spill_address(op, dest_ty, llbc) =>
        {
            body_operand_pointer_place(body, forward, operand, depth, llbc)
        }
        _ => None,
    }
}

fn body_operand_pointer_place(
    body: &Unstructured,
    forward: &[bool],
    op: &Operand,
    depth: u8,
    llbc: &Llbc,
) -> Option<Place> {
    match op {
        Operand::Copy(place) | Operand::Move(place) => {
            let PlaceKind::Local(id) = place.kind else {
                return None;
            };
            body_pointer_place_of_local(body, forward, id as usize, depth + 1, llbc)
        }
        Operand::Const(_) => None,
    }
}

impl<'a> Lowering<'a> {
    /// A GC reference behind `&mut` lives in a one-field GC cell for the
    /// duration of the borrow. Copy-in/copy-out is exact because the borrow
    /// is exclusive and does not outlive the call. Raw memory cannot hold a
    /// GC reference.
    ///
    /// The pointee has to lower to `ValueType::Ref`, and it has to be a thin
    /// pointer (raw, borrowed, or a transparent newtype of one) whose target
    /// also lowers to `Ref`.
    pub(in crate::front::mir) fn mut_ref_cell_root(&self, pointee: &TyRef) -> Option<String> {
        mut_ref_cell_root_of(
            pointee,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
            self.struct_fields,
        )
    }

    pub(in crate::front::mir) fn gc_mut_ref_param_root(&self, local: usize) -> Option<String> {
        if !self.gc_mut_ref_params.contains(&local) {
            return None;
        }
        self.gc_mut_ref_cell_root_of_ty(&self.body.locals.locals.get(local)?.ty)
    }

    /// Class root of the `MutRef` cell the word of `local` is here. What the
    /// local borrows at this point decides; `gc_mut_ref_params` describes one
    /// assignment.
    pub(in crate::front::mir) fn gc_mut_ref_cell_root(&self, local: usize) -> Option<String> {
        match self.borrow_referents.get(local).and_then(Option::as_ref) {
            Some(BorrowReferent::Cell) => {
                self.gc_mut_ref_cell_root_of_ty(&self.body.locals.locals.get(local)?.ty)
            }
            Some(BorrowReferent::Place { .. } | BorrowReferent::Conflict) => None,
            Some(BorrowReferent::SelfWord) | None => self.gc_mut_ref_param_root(local),
        }
    }

    pub(in crate::front::mir) fn gc_mut_ref_cell_root_of_ty(&self, ty: &TyRef) -> Option<String> {
        tyref_gc_mut_ref_cell_root(
            ty,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
            self.struct_fields,
        )
    }

    pub(in crate::front::mir) fn deref_cell_param_local(&self, place: &Place) -> Option<usize> {
        let local = deref_of_local(place)?;
        self.gc_mut_ref_cell_root(local).map(|_| local)
    }

    /// `&mut *p` where `p` is a cell, or a temp whose borrow peels to one.
    pub(in crate::front::mir) fn reborrow_cell_param(&self, place: &Place) -> Option<usize> {
        // Nested mutable references share the innermost cell. An exclusive
        // reborrow keeps its pointer (`rclass.py` `InstanceRepr`); only a
        // value read loads `value`. Do not treat an aggregate field as its
        // base local: that field has its own cell-valued binding.
        let mut current = place;
        while let PlaceKind::Projection(inner, ProjectionElem::Atom(name)) = &current.kind
            && name == "Deref"
        {
            if let Some(cell) = self.deref_cell_param_local(current)
                && self.mut_ref_cell_root(&place.ty).is_some_and(|root| {
                    self.gc_mut_ref_cell_root(cell).as_deref() == Some(root.as_str())
                })
            {
                return Some(cell);
            }
            current = inner;
        }
        let PlaceKind::Projection(inner, elem) = &place.kind else {
            return None;
        };
        if !matches!(elem, ProjectionElem::Atom(name) if name == "Deref") {
            return None;
        }
        let PlaceKind::Local(local) = &inner.kind else {
            return None;
        };
        let recorded = self.atomic_ref_place.get(&(*local as usize))?;
        let followed = self.concrete_borrow_place(recorded.clone());
        self.deref_cell_param_local(&followed)
    }

    pub(in crate::front::mir) fn defined_local(
        &self,
        mir_bb: usize,
        local: usize,
    ) -> Result<Variable, LowerError> {
        self.local_var
            .get(local)
            .and_then(Clone::clone)
            .ok_or_else(|| {
                LowerError::Unsupported(format!(
                    "bb{mir_bb}: read of MIR local {local} before any Assign — \
                     uninitialised local, not yet supported"
                ))
            })?
            .one()
    }

    pub(in crate::front::mir) fn is_cell_local(&self, local: usize) -> bool {
        self.cell_locals.contains(local)
    }

    pub(in crate::front::mir) fn is_raw_cell_local(&self, local: usize) -> bool {
        matches!(
            self.cell_descr(local),
            Some(CellDescr::Raw { .. } | CellDescr::RawStruct { .. })
        )
    }

    pub(in crate::front::mir) fn is_raw_struct_cell_local(&self, local: usize) -> bool {
        matches!(self.cell_descr(local), Some(CellDescr::RawStruct { .. }))
    }

    pub(in crate::front::mir) fn field_access_base_is_deref(&self, inner: &Place) -> bool {
        if inner.is_deref_projection() {
            return true;
        }
        match inner.kind {
            PlaceKind::Local(id) if self.is_raw_struct_cell_local(id as usize) => true,
            _ => false,
        }
    }

    pub(in crate::front::mir) fn gc_cell_root(&self, local: usize) -> Option<&str> {
        match self.cell_descr(local)? {
            CellDescr::GcRef { root } => Some(root.as_str()),
            CellDescr::Raw { .. } | CellDescr::RawStruct { .. } => None,
        }
    }

    fn tyref_is_ref_banked(&self, ty: &TyRef) -> bool {
        matches!(
            tyref_to_value_type_with(
                ty,
                self.llbc,
                self.tombstoned_leaves,
                self.gc_struct_ids,
                &self.raw_alloc_flavor_structs,
                self.struct_fields,
            ),
            ValueType::Ref(_)
        )
    }

    fn local_is_ref_banked(&self, local: usize) -> bool {
        self.body
            .locals
            .locals
            .get(local)
            .is_some_and(|decl| self.tyref_is_ref_banked(&decl.ty))
    }

    fn place_is_ref_banked(&self, place: &Place) -> bool {
        self.tyref_is_ref_banked(&place.ty)
    }

    fn local_decl_is_residual_scalar_word(&self, local: usize) -> bool {
        self.body.locals.locals.get(local).is_some_and(|decl| {
            tyref_is_residual_scalar_word(&decl.ty, self.llbc, self.gc_struct_ids)
        })
    }

    fn local_decl_is_thin_raw_pointer(&self, local: usize) -> bool {
        self.body.locals.locals.get(local).is_some_and(|decl| {
            raw_pointer_word_cell_descr(&decl.ty, self.llbc, self.gc_struct_ids).is_some()
        })
    }

    fn cast_gc_ref_word_to_int(&mut self, bb: BlockId, value: Variable) -> Variable {
        if FunctionGraph::concretetype_of(&value) == crate::model::ConcreteType::GcRef {
            push_cast_ptr_to_int(&mut self.graph, bb, value)
        } else {
            value
        }
    }

    /// PTRTYPE of a thin `*const T` / `*mut T` whose bits live in a
    /// Char-varsize word cell (`rffi.py` `CCHARPP` item). Same lltype
    /// the existing raw-pointer lowering of that place stamps
    /// (`stamp_raw_u8_ccharp`, `dest_overlay_ptr_lltype`,
    /// `lltype_for_direct_ptradd_pointer`).
    fn thin_raw_pointer_place_lltype(
        &self,
        ty: &TyRef,
    ) -> Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType> {
        use crate::translator::rtyper::lltypesystem::lltype::GcKind;
        use crate::translator::rtyper::lltypesystem::rffi::{CCHARP, VOIDP, VOIDPP};
        if raw_pointer_word_cell_descr(ty, self.llbc, self.gc_struct_ids).is_none() {
            return None;
        }
        if tyref_is_raw_u8_ptr(ty, self.llbc) {
            return Some((*CCHARP).clone());
        }
        if tyref_is_raw_c_void_pp(ty, self.llbc) {
            return Some((*VOIDPP).clone());
        }
        if tyref_is_raw_c_void_ptr(ty, self.llbc) {
            return Some((*VOIDP).clone());
        }
        if let Some(t) = tyref_cell_pointer_lltype(ty, self.llbc) {
            return Some(t);
        }
        if let Some(t) = self.dest_overlay_ptr_lltype(ty, GcKind::Raw) {
            return Some(t);
        }
        let pointee = tyref_peel_one_raw_ptr_through_aliases(ty, self.llbc)
            .or_else(|| tyref_peel_one_raw_ptr_node(ty, self.llbc))?;
        let size = json_ty_byte_size(pointee, self.llbc)?;
        if size <= 0 {
            return None;
        }
        Some(lltype_for_direct_ptradd_pointer(
            None,
            &super::item_lltype_for_size(size),
        ))
    }

    /// Copy-in of a thin raw pointer into a word cell: `cast_ptr_to_int`
    /// (`raw_pointer_word` / `rbuiltin.py`
    /// `rtype_cast_ptr_to_int`) so the cell holds a Signed word.
    fn raw_pointer_word_store_operand(
        &mut self,
        bb: BlockId,
        value: Variable,
        place_ty: &TyRef,
    ) -> Variable {
        if self.thin_raw_pointer_place_lltype(place_ty).is_none() {
            return value;
        }
        super::raw_pointer_word(&mut self.graph, bb, &value)
    }

    /// Copy-out of a thin raw pointer word: typed `cast_int_to_ptr`
    /// onto the place's pointer lltype (`lltype.py` `ann_cast_int_to_ptr`,
    /// the `Some.__pos_0` recast). Other scalar cells keep the loaded word.
    fn recast_raw_pointer_word_to_place(
        &mut self,
        bb: BlockId,
        loaded: Variable,
        place_ty: &TyRef,
    ) -> Variable {
        let Some(ptr_ty) = self.thin_raw_pointer_place_lltype(place_ty) else {
            return loaded;
        };
        super::emit_dest_typed_cast_int_to_ptr(&mut self.graph, bb, loaded, ptr_ty)
    }

    fn raw_cell_copy_in_word(
        &mut self,
        bb: BlockId,
        word: Variable,
        place: Option<&Place>,
    ) -> Variable {
        if let Some(place) = place {
            if self.thin_raw_pointer_place_lltype(&place.ty).is_some() {
                return self.raw_pointer_word_store_operand(bb, word, &place.ty);
            }
            if self.place_is_ref_banked(place) {
                return self.cast_gc_ref_word_to_int(bb, word);
            }
        }
        word
    }

    pub(in crate::front::mir) fn cell_descr(&self, local: usize) -> Option<&CellDescr> {
        self.cell_descr.get(local).and_then(Option::as_ref)
    }

    /// `x`, or `&raw mut *_r` / `&mut *_r` whose recorded referent is `x`.
    pub(in crate::front::mir) fn cell_local_of_address_place(
        &self,
        place: &Place,
    ) -> Option<usize> {
        let peeled = self.concrete_borrow_place(place.clone());
        match peeled.kind {
            PlaceKind::Local(id) if self.is_raw_cell_local(id as usize) => Some(id as usize),
            _ => None,
        }
    }

    pub(in crate::front::mir) fn variable_is_cell_ptr(&self, var: &Variable) -> bool {
        self.cell_local_of_ptr(var).is_some()
    }

    pub(in crate::front::mir) fn cell_local_of_ptr(&self, var: &Variable) -> Option<usize> {
        self.cell_locals.iter().find(|&local| {
            self.is_raw_cell_local(local)
                && self
                    .local_var
                    .get(local)
                    .and_then(|slot| slot.as_ref())
                    .and_then(|value| value.one().ok())
                    .is_some_and(|ptr| ptr == *var)
        })
    }

    /// `(*env).flag` whose declared type is an exclusive borrow of a
    /// primitive: the field word is the cell address
    /// (`closure_env_field_is_cell_address`).
    pub(in crate::front::mir) fn closure_env_cell_address_field_pointee(
        &self,
        place: &Place,
    ) -> Result<Option<TyRef>, LowerError> {
        let PlaceKind::Projection(inner, ProjectionElem::Tagged(v)) = &place.kind else {
            return Ok(None);
        };
        let Some(field_payload) = v.as_object().and_then(|m| m.get("Field")) else {
            return Ok(None);
        };
        if !tyref_is_closure_env(&inner.ty, self.llbc) {
            return Ok(None);
        }
        let Some((_, _, field_ty, _, _)) = self.resolve_adt_field(&inner.ty, field_payload)? else {
            return Ok(None);
        };
        let Some(pointee) = closure_env_field_is_cell_address(true, &field_ty, self.llbc) else {
            return Ok(None);
        };
        Ok(Some(TyRef::Other(pointee.into())))
    }

    /// Exclusive reborrow `&mut *(*env).flag`: the field already holds
    /// the cell address (`reborrow_cell_param` of a cell parameter).
    pub(in crate::front::mir) fn exclusive_reborrow_cell_address_inner(
        &self,
        place: &Place,
    ) -> Result<Option<Place>, LowerError> {
        let PlaceKind::Projection(inner, elem) = &place.kind else {
            return Ok(None);
        };
        if !matches!(elem, ProjectionElem::Atom(name) if name == "Deref") {
            return Ok(None);
        }
        if self
            .closure_env_cell_address_field_pointee(inner)?
            .is_none()
        {
            return Ok(None);
        }
        Ok(Some(clone_place(inner)))
    }

    /// Place whose representation is a cell address: a function-local
    /// cell, a cell parameter (`reborrow_cell_param`), or a closure-env
    /// cell-address field.
    pub(in crate::front::mir) fn place_is_cell_address_repr(
        &self,
        place: &Place,
    ) -> Result<bool, LowerError> {
        self.place_is_cell_address_repr_at(place, true)
    }

    /// `follow_recorded_borrow` is one hop through `atomic_ref_place` /
    /// `concrete_borrow_place` (the latter already walks Deref at most
    /// 8 times). The recursive call passes `false`, so a Local-to-Local
    /// cycle in `atomic_ref_place` cannot loop.
    fn place_is_cell_address_repr_at(
        &self,
        place: &Place,
        follow_recorded_borrow: bool,
    ) -> Result<bool, LowerError> {
        if self.cell_local_of_address_place(place).is_some()
            || self.reborrow_cell_param(place).is_some()
            || self
                .closure_env_cell_address_field_pointee(place)?
                .is_some()
            || self.exclusive_reborrow_cell_address_inner(place)?.is_some()
        {
            return Ok(true);
        }
        let PlaceKind::Local(i) = &place.kind else {
            return Ok(false);
        };
        let i = *i as usize;
        if follow_recorded_borrow && let Some(recorded) = self.atomic_ref_place.get(&i) {
            // `Rvalue::Ref` keeps the cell address only for an exclusive
            // reborrow (`exclusive_reborrow_cell_address_inner`). A shared
            // `&P` already holds the loaded word; following its referent
            // would `RawLoad` that integer as a pointer
            // (`rewrite_op_raw_load`).
            if tyref_exclusive_borrow_primitive_pointee(&place.ty, self.llbc).is_some() {
                let followed = self.concrete_borrow_place(recorded.clone());
                if self.place_is_cell_address_repr_at(&followed, false)? {
                    return Ok(true);
                }
            }
        }
        if !follow_recorded_borrow {
            return Ok(false);
        }
        Ok(self
            .local_var
            .get(i)
            .and_then(|slot| slot.as_ref())
            .and_then(|value| value.one().ok())
            .is_some_and(|var| self.variable_is_cell_ptr(&var)))
    }

    pub(in crate::front::mir) fn operand_is_cell_address_repr(
        &self,
        op: &Operand,
    ) -> Result<bool, LowerError> {
        match op {
            Operand::Copy(place) | Operand::Move(place) => self.place_is_cell_address_repr(place),
            Operand::Const(_) => Ok(false),
        }
    }

    fn operand_names_cell_address(&self, op: &Operand) -> bool {
        match op {
            Operand::Copy(place) | Operand::Move(place) => self.place_names_cell_address(place),
            Operand::Const(_) => false,
        }
    }

    fn place_names_cell_address(&self, place: &Place) -> bool {
        match &place.kind {
            PlaceKind::Local(i) => {
                let i = *i as usize;
                if self.is_raw_cell_local(i) {
                    return false;
                }
                if let Some(recorded) = self.atomic_ref_place.get(&i)
                    && matches!(
                        recorded.kind,
                        PlaceKind::Local(id) if self.is_raw_cell_local(id as usize)
                    )
                {
                    return true;
                }
                self.local_var
                    .get(i)
                    .and_then(|slot| slot.as_ref())
                    .and_then(|value| value.one().ok())
                    .is_some_and(|var| self.variable_is_cell_ptr(&var))
            }
            _ => false,
        }
    }

    pub(in crate::front::mir) fn rvalue_names_cell_address(&self, rvalue: &Rvalue) -> bool {
        if let Some(place) = borrowed_place_referent(rvalue) {
            return self.cell_local_of_address_place(&place).is_some();
        }
        match rvalue {
            Rvalue::Use(op, _) | Rvalue::Cast(_, op, _) => self.operand_names_cell_address(op),
            Rvalue::UnaryOp(op, operand)
                if unary_op_is_cast(op) && cast_preserves_spill_address(op, None, self.llbc) =>
            {
                self.operand_names_cell_address(operand)
            }
            _ => false,
        }
    }

    /// The cell pointer stored into a heap field, a global, or the
    /// return slot would outlive `StorageDead` / `raw_free`.
    pub(in crate::front::mir) fn cell_address_escapes_scope(
        &self,
        dest: &Place,
        rvalue: &Rvalue,
    ) -> bool {
        if !self.rvalue_names_cell_address(rvalue) {
            return false;
        }
        match &dest.kind {
            PlaceKind::Local(0) => true,
            PlaceKind::Local(_) => false,
            PlaceKind::Global { .. } | PlaceKind::Projection(..) | PlaceKind::Unknown => true,
        }
    }

    pub(in crate::front::mir) fn emit_cell_malloc_bind(
        &mut self,
        mir_bb: usize,
        local: usize,
    ) -> Result<(), LowerError> {
        match self.cell_descr(local).cloned() {
            Some(CellDescr::Raw { itemsize, .. }) => {
                let bb = self.emit_bb(mir_bb);
                let ptr = emit_raw_cell_malloc(&mut self.graph, bb, itemsize);
                self.local_var[local] = Some(LocalValue::One(ptr));
                Ok(())
            }
            Some(CellDescr::RawStruct { owner, zero, .. }) => {
                let bb = self.emit_bb(mir_bb);
                let ptr = emit_raw_struct_cell_malloc(&mut self.graph, bb, owner, zero);
                self.local_var[local] = Some(LocalValue::One(ptr));
                Ok(())
            }
            _ => Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: cell local {local} has no raw-cell descr"
            ))),
        }
    }

    /// Bind `value` to `local` (`flowcontext.py` `STORE_FAST`). A cell local keeps its cell pointer; the cell
    /// takes the value.
    pub(in crate::front::mir) fn bind_local_word(
        &mut self,
        mir_bb: usize,
        local: usize,
        value: Variable,
    ) -> Result<(), LowerError> {
        if self.is_cell_local(local) {
            return self.emit_cell_store(mir_bb, local, value);
        }
        self.local_var[local] = Some(LocalValue::One(value));
        Ok(())
    }

    pub(in crate::front::mir) fn emit_cell_store(
        &mut self,
        mir_bb: usize,
        local: usize,
        value: Variable,
    ) -> Result<(), LowerError> {
        match self.cell_descr(local).cloned() {
            Some(CellDescr::GcRef { root }) => {
                let cell = self.defined_local(mir_bb, local)?;
                let bb = self.emit_bb(mir_bb);
                emit_mut_ref_cell_store(&mut self.graph, bb, cell, &root, value);
                Ok(())
            }
            Some(CellDescr::Raw {
                item_ty,
                itemsize,
                is_item_signed,
            }) => {
                let ptr = self.defined_local(mir_bb, local)?;
                let place_ty = self.mir_local_ty(local);
                let bb = self.emit_bb(mir_bb);
                let value = if let Some(ty) = place_ty.as_ref()
                    && self.thin_raw_pointer_place_lltype(ty).is_some()
                {
                    self.raw_pointer_word_store_operand(bb, value, ty)
                } else if self.local_is_ref_banked(local) {
                    self.cast_gc_ref_word_to_int(bb, value)
                } else {
                    value
                };
                emit_raw_cell_store(
                    &mut self.graph,
                    bb,
                    ptr,
                    value,
                    item_ty,
                    itemsize,
                    is_item_signed,
                );
                Ok(())
            }
            Some(CellDescr::RawStruct {
                owner, owner_id, ..
            }) => Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: whole-value store of raw struct cell {local} ({owner} {owner_id:?})"
            ))),
            None => Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: cell local {local} has no scalar descr"
            ))),
        }
    }

    pub(in crate::front::mir) fn emit_cell_load(
        &mut self,
        mir_bb: usize,
        local: usize,
    ) -> Result<Variable, LowerError> {
        match self.cell_descr(local).cloned() {
            Some(CellDescr::GcRef { root }) => {
                let cell = self.defined_local(mir_bb, local)?;
                Ok(self.emit_gc_mut_ref_field_read(mir_bb, cell, &root))
            }
            Some(CellDescr::Raw {
                item_ty,
                itemsize,
                is_item_signed,
            }) => {
                let ptr = self.defined_local(mir_bb, local)?;
                let place_ty = self.mir_local_ty(local);
                let bb = self.emit_bb(mir_bb);
                let loaded =
                    emit_raw_cell_load(&mut self.graph, bb, ptr, item_ty, itemsize, is_item_signed);
                if let Some(ty) = place_ty.as_ref()
                    && self.thin_raw_pointer_place_lltype(ty).is_some()
                {
                    Ok(self.recast_raw_pointer_word_to_place(bb, loaded, ty))
                } else if self.local_is_ref_banked(local) {
                    Ok(push_cast_int_to_ptr(&mut self.graph, bb, loaded))
                } else {
                    Ok(loaded)
                }
            }
            // [`raw_struct_cell_zero_flag`] leaves one whole-value use, the
            // call argument, and that is the address.
            Some(CellDescr::RawStruct { .. }) => self.defined_local(mir_bb, local),
            None => Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: cell local {local} has no scalar descr"
            ))),
        }
    }

    /// Store each aggregate field through the raw struct cell pointer
    /// (`(*p).field = v`), the same op `p: *mut STRUCT` already emits.
    pub(in crate::front::mir) fn emit_raw_struct_cell_aggregate(
        &mut self,
        mir_bb: usize,
        local: usize,
        operands: Vec<Operand>,
    ) -> Result<(), LowerError> {
        let dest_ty = self.mir_local_ty(local).ok_or_else(|| {
            LowerError::Unsupported(format!(
                "bb{mir_bb}: raw struct cell {local} has no declared type"
            ))
        })?;
        for (i, op) in operands.into_iter().enumerate() {
            let payload = serde_json::json!([null, i]);
            let field_ty = match self.resolve_adt_field(&dest_ty, &payload)? {
                Some((_, _, ty, _, _)) => ty,
                None => {
                    return Err(LowerError::Unsupported(format!(
                        "bb{mir_bb}: raw struct cell {local} field {i} has no Adt field"
                    )));
                }
            };
            let inner = Place {
                kind: PlaceKind::Local(local as u64),
                ty: clone_tyref(&dest_ty),
            };
            let elem = ProjectionElem::Tagged(serde_json::json!({"Field": [null, i]}).into());
            if tyref_holds_inline_array(&field_ty, self.llbc) {
                let (Operand::Copy(src) | Operand::Move(src)) = op else {
                    return Err(LowerError::Unsupported(format!(
                        "bb{mir_bb}: raw struct cell {local} field {i} is a constant container"
                    )));
                };
                let dest = Place {
                    kind: PlaceKind::Projection(Box::new(inner), elem),
                    ty: field_ty,
                };
                self.emit_raw_container_copy(mir_bb, &dest, &src)?;
                continue;
            }
            let value = self.resolve_operand(mir_bb, op)?;
            self.emit_projection_write(
                mir_bb,
                inner,
                elem,
                crate::model::LinkArg::Value(value),
                &field_ty,
                None,
            )?;
        }
        Ok(())
    }

    /// `rffi.py` `_get_structcopy_fn`: every field of `dest` that is no
    /// container is `setattr(dest, name, getattr(src, name))`, and a
    /// container field recurses. `rptr.py` `PtrRepr.rtype_setattr` has no
    /// store of a container. A `FixedSizeArray` is a `Struct` of `item0`,
    /// `item1`, .. (`lltype.py`).
    fn emit_raw_container_copy(
        &mut self,
        mir_bb: usize,
        dest: &Place,
        src: &Place,
    ) -> Result<(), LowerError> {
        for (elem, ty) in self.container_parts(mir_bb, &dest.ty)? {
            let part = |base: &Place| Place {
                kind: PlaceKind::Projection(
                    Box::new(clone_place(base)),
                    clone_projection_elem(&elem),
                ),
                ty: clone_tyref(&ty),
            };
            if tyref_is_container_type(&ty, self.llbc) {
                self.emit_raw_container_copy(mir_bb, &part(dest), &part(src))?;
                continue;
            }
            let value = self.resolve_place(mir_bb, part(src))?;
            self.emit_projection_write(
                mir_bb,
                clone_place(dest),
                elem,
                crate::model::LinkArg::Value(value),
                &ty,
                None,
            )?;
        }
        Ok(())
    }

    /// `STRUCT._flds` of the inline array or struct `ty`, each as the
    /// projection that names it and its declared type.
    fn container_parts(
        &self,
        mir_bb: usize,
        ty: &TyRef,
    ) -> Result<Vec<(ProjectionElem, TyRef)>, LowerError> {
        if let Some(item_ty) = tyref_array_item(ty, self.llbc) {
            let length = tyref_array_length(ty, self.llbc).ok_or_else(|| {
                LowerError::Unsupported(format!("bb{mir_bb}: inline array of unknown length"))
            })?;
            return Ok((0..length)
                .map(|i| {
                    let index = serde_json::json!([
                        {"Integer": {"Unsigned": ["Usize", i.to_string()]}},
                        {"Scalar": {"Integer": {"Unsigned": "Usize"}}},
                    ]);
                    let elem = serde_json::json!({
                        "Index": {"offset": {"Const": index}, "from_end": false}
                    });
                    (ProjectionElem::Tagged(elem.into()), clone_tyref(&item_ty))
                })
                .collect());
        }
        let count = tyref_node(ty, self.llbc)
            .and_then(|node| type_node_peel_aliases(node, self.llbc))
            .and_then(adt_node_def_id)
            .and_then(|id| self.llbc.type_by_id(id))
            .and_then(|td| type_decl_struct_fields(td, self.llbc))
            .map(|fields| fields.len())
            .ok_or_else(|| {
                LowerError::Unsupported(format!("bb{mir_bb}: inline container is no struct"))
            })?;
        (0..count)
            .map(|i| {
                let payload = serde_json::json!([null, i]);
                let (_, _, field_ty, _, _) =
                    self.resolve_adt_field(ty, &payload)?.ok_or_else(|| {
                        LowerError::Unsupported(format!(
                            "bb{mir_bb}: inline struct field {i} has no Adt field"
                        ))
                    })?;
                let elem = serde_json::json!({"Field": payload});
                Ok((ProjectionElem::Tagged(elem.into()), field_ty))
            })
            .collect()
    }

    pub(in crate::front::mir) fn emit_cell_free(
        &mut self,
        mir_bb: usize,
        local: usize,
    ) -> Result<(), LowerError> {
        let Some(ptr) = self
            .local_var
            .get(local)
            .and_then(|slot| slot.as_ref())
            .and_then(|value| value.one().ok())
        else {
            return Ok(());
        };
        let bb = self.emit_bb(mir_bb);
        emit_raw_cell_free(&mut self.graph, bb, ptr);
        self.local_var[local] = None;
        Ok(())
    }

    pub(in crate::front::mir) fn free_bound_cells(
        &mut self,
        mir_bb: usize,
    ) -> Result<(), LowerError> {
        let locals: Vec<usize> = self
            .cell_locals
            .iter()
            .filter(|&local| self.is_raw_cell_local(local))
            .collect();
        for local in locals {
            self.emit_cell_free(mir_bb, local)?;
        }
        let slots: Vec<usize> = self
            .function_scope_cells
            .iter()
            .map(|cell| cell.slot)
            .collect();
        for slot in slots {
            self.emit_cell_free(mir_bb, slot)?;
        }
        Ok(())
    }

    /// Residual `&T` of a parameter or field: the extra Char-varsize cell
    /// that lives until function exit.
    fn function_scope_cell_for(&self, group: &RawScalarAddressGroup) -> Option<&FunctionScopeCell> {
        let place = group.place.as_ref()?;
        self.function_scope_cells
            .iter()
            .find(|cell| places_alias(&cell.place, place))
    }

    fn group_spill_outlives_call(&self, group: &RawScalarAddressGroup) -> bool {
        self.group_place_is_cell(group) || self.function_scope_cell_for(group).is_some()
    }

    /// Place a residual `&T` names. A parameter with no `Ref` assign is
    /// the parameter local (`scoped_alloc` of caller storage).
    fn spill_source_place(&self, arg_local: Option<usize>) -> Option<Place> {
        if let Some(place) = self.resolved_borrow_place(arg_local) {
            return Some(place);
        }
        let local = arg_local?;
        if local == 0 || local > self.arg_count {
            return None;
        }
        let decl = self.body.locals.locals.get(local)?;
        Some(Place {
            kind: PlaceKind::Local(local as u64),
            ty: clone_tyref(&decl.ty),
        })
    }

    fn group_place_is_cell(&self, group: &RawScalarAddressGroup) -> bool {
        if let Some(place) = group.place.as_ref()
            && self.cell_local_of_address_place(place).is_some()
        {
            return true;
        }
        self.variable_is_cell_ptr(&group.word)
    }

    /// A GC reference behind `&mut` lives in a one-field GC cell for the
    /// duration of the borrow. Copy-in/copy-out is exact because the borrow
    /// is exclusive and does not outlive the call. Raw memory cannot hold a
    /// GC reference, so `*p` reads the cell's `value` field.
    pub(in crate::front::mir) fn emit_gc_mut_ref_field_read(
        &mut self,
        mir_bb: usize,
        base: Variable,
        root: &str,
    ) -> Variable {
        let bb_id = self.emit_bb(mir_bb);
        let loaded = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(loaded.clone()),
            kind: OpKind::FieldRead {
                base,
                field: FieldDescriptor::new("value", Some(root.to_string())),
                ty: ValueType::Ref(None),
                pure: false,
            },
        });
        loaded
    }

    /// A GC reference behind `&mut` lives in a one-field GC cell for the
    /// duration of the borrow. Copy-in/copy-out is exact because the borrow
    /// is exclusive and does not outlive the call. Raw memory cannot hold a
    /// GC reference, so the caller writes the local into the cell and passes
    /// the cell.
    pub(in crate::front::mir) fn emit_gc_mut_ref_cell(
        &mut self,
        mir_bb: usize,
        root: &str,
        value: Variable,
    ) -> Variable {
        let bb_id = self.emit_bb(mir_bb);
        let cell = emit_mut_ref_cell_ctor(&mut self.graph, bb_id, root);
        emit_mut_ref_cell_store(&mut self.graph, bb_id, cell.clone(), root, value);
        cell
    }

    pub(in crate::front::mir) fn gc_mut_ref_signature(
        &self,
        func: &CallFunc,
        call_arg_tys: &[Option<TyRef>],
    ) -> Option<(Option<u64>, Vec<(usize, String)>)> {
        match func {
            CallFunc::Regular(reg) => {
                let id = regular_call_fun_decl_id(&reg.kind)?;
                let fd = self.llbc.fn_by_id(id)?;
                // A residual call takes the native address of the word
                // (`unwrap_residual_gc_mut_ref`). An Opaque import whose
                // defining graph is loaded is regular: wrap so
                // `FunctionDesc.pycall` sees the cell (`expand_pop_roots`).
                //
                // A one-level pointer to a GCREF word (`*mut GCREF` /
                // `&mut GCREF`) is the extra-root *slot*:
                // `collect_and_reserve` (`incminimark.py`) traces `*root`,
                // so that residual receives the MutRef cell.
                if fun_decl_is_residual(self.llbc, fd, self.dont_look_inside, self.struct_fields) {
                    let mut cells = Vec::new();
                    for (index, ty) in fd.signature.inputs.iter().enumerate() {
                        let root = tyref_gcref_slot_cell_root(ty, self.llbc).or_else(|| {
                            if !tyref_is_type_var(ty, self.llbc) {
                                return None;
                            }
                            call_arg_tys
                                .get(index)
                                .and_then(Option::as_ref)
                                .and_then(|arg_ty| tyref_gcref_slot_cell_root(arg_ty, self.llbc))
                        });
                        let Some(root) = root else {
                            continue;
                        };
                        cells.push((index, root));
                    }
                    if cells.is_empty() {
                        return None;
                    }
                    return Some((Some(id), cells));
                }
                let mut cells = Vec::new();
                for (index, ty) in fd.signature.inputs.iter().enumerate() {
                    let cell_root = |ty: &TyRef| {
                        tyref_gc_mut_ref_cell_root(
                            ty,
                            self.llbc,
                            self.tombstoned_leaves,
                            self.gc_struct_ids,
                            &self.raw_alloc_flavor_structs,
                            self.struct_fields,
                        )
                        .or_else(|| {
                            tyref_option_gc_mut_ref_cell_root(
                                ty,
                                self.llbc,
                                self.tombstoned_leaves,
                                self.gc_struct_ids,
                                &self.raw_alloc_flavor_structs,
                                self.struct_fields,
                            )
                        })
                    };
                    let root = cell_root(ty).or_else(|| {
                        if !tyref_is_type_var(ty, self.llbc) {
                            return None;
                        }
                        call_arg_tys
                            .get(index)
                            .and_then(Option::as_ref)
                            .and_then(cell_root)
                    });
                    let Some(root) = root else {
                        continue;
                    };
                    cells.push((index, root));
                }
                if cells.is_empty() {
                    None
                } else {
                    Some((Some(id), cells))
                }
            }
            // A `dyn Trait` / unknown callee has no fun-decl inputs. Wrapping
            // from operand types alone also wraps `AtomicPtr::from_ptr` of
            // `PyCode.w_globals`, which must stay a `FieldRead` so Acquire
            // load folds to `record_quasiimmut_field`.
            CallFunc::Dynamic(..) | CallFunc::Unknown => None,
        }
    }

    pub(in crate::front::mir) fn call_target_is_fun(
        &self,
        target: &CallTarget,
        fun_id: u64,
    ) -> bool {
        if target.fun_decl_id() == Some(fun_id) {
            return true;
        }
        if target.fun_decl_id().is_some() {
            return false;
        }
        let Some(decl_path) = self
            .llbc
            .fn_by_id(fun_id)
            .map(|fd| fd.item_meta.name_path_str())
        else {
            return false;
        };
        match target {
            CallTarget::FunctionPath { segments, .. } => path_names_decl(&decl_path, segments),
            CallTarget::Method {
                resolved_path: Some(path),
                ..
            } => path_names_decl(&decl_path, &path.segments),
            _ => false,
        }
    }

    fn callee_formal_is_option_gc_mut_ref(&self, fun_id: u64, index: usize) -> bool {
        self.llbc.fn_by_id(fun_id).is_some_and(|fd| {
            fd.signature.inputs.get(index).is_some_and(|ty| {
                tyref_option_gc_mut_ref_cell_root(
                    ty,
                    self.llbc,
                    self.tombstoned_leaves,
                    self.gc_struct_ids,
                    &self.raw_alloc_flavor_structs,
                    self.struct_fields,
                )
                .is_some()
            })
        })
    }

    /// `Option<&mut T>` of a GC handle is already the nullable MutRef
    /// cell (`gc_mut_ref_input_stamp`). A constructed `None` / `Some`
    /// dest of that type is the cell, even before provenance inherit
    /// records it.
    fn local_option_gc_mut_ref_cell(&self, local: usize) -> bool {
        self.body.locals.locals.get(local).is_some_and(|decl| {
            tyref_option_gc_mut_ref_cell_root(
                &decl.ty,
                self.llbc,
                self.tombstoned_leaves,
                self.gc_struct_ids,
                &self.raw_alloc_flavor_structs,
                self.struct_fields,
            )
            .is_some()
        })
    }

    /// `CellParam` only when the local already holds a MutRef cell.
    /// A `&mut T` GC local or a by-value GC ADT that is not yet a cell
    /// is `WholeLocal` so `install_gc_mut_ref_call` wraps it
    /// (`emit_gc_mut_ref_cell`). Shared `&T` stays out: it is a pointer,
    /// not a cell payload.
    pub(in crate::front::mir) fn classify_gc_mut_ref_arg(
        &self,
        arg_local: Option<usize>,
        operand: Option<&Operand>,
    ) -> Result<GcMutRefArg, LowerError> {
        if let Some(local) = arg_local {
            if self.gc_cell_root(local).is_some() || self.gc_mut_ref_cell_root(local).is_some() {
                return Ok(GcMutRefArg::CellParam(local));
            }
            if self.gc_mut_ref_params.contains(&local)
                || self.gc_mut_ref_option_params.contains(&local)
                || self.local_option_gc_mut_ref_cell(local)
            {
                return Ok(GcMutRefArg::CellParam(local));
            }
            if let Some(recorded) = self.atomic_ref_place.get(&local).cloned() {
                let followed = self.concrete_borrow_place(recorded);
                if let PlaceKind::Local(slot) = &followed.kind {
                    let slot = *slot as usize;
                    if self.gc_mut_ref_params.contains(&slot) {
                        return Ok(GcMutRefArg::CellParam(slot));
                    }
                    return Ok(GcMutRefArg::WholeLocal(slot));
                }
                if let Some(cell) = self.deref_cell_param_local(&followed) {
                    return Ok(GcMutRefArg::CellParam(cell));
                }
                if self.mut_ref_cell_root(&followed.ty).is_some() {
                    return Ok(GcMutRefArg::Place {
                        place: followed,
                        locals: Vec::new(),
                    });
                }
                return Err(gc_mut_ref_not_whole_local());
            }
            if let Some(arg) = self.gc_mut_ref_arg_from_local_ty(local) {
                return Ok(arg);
            }
            return Err(gc_mut_ref_not_whole_local());
        }
        // A tuple-field projection of `&mut T` has no bare local. Ordinary
        // call lowering of `f(args.0)` still wraps that place as a cell.
        if let Some(Operand::Copy(place) | Operand::Move(place)) = operand {
            let followed = self.concrete_borrow_place(clone_place(place));
            if let Some(cell) = self.deref_cell_param_local(&followed) {
                return Ok(GcMutRefArg::CellParam(cell));
            }
            if self.place_is_gc_mut_ref_cell(&followed) {
                return Ok(GcMutRefArg::CellPlace(followed));
            }
            if tyref_gc_mut_ref_cell_root(
                &followed.ty,
                self.llbc,
                self.tombstoned_leaves,
                self.gc_struct_ids,
                &self.raw_alloc_flavor_structs,
                self.struct_fields,
            )
            .is_some()
                || self.mut_ref_cell_root(&followed.ty).is_some()
            {
                return Ok(GcMutRefArg::Place {
                    place: followed,
                    locals: Vec::new(),
                });
            }
        }
        Err(gc_mut_ref_not_whole_local())
    }

    /// What `local` borrows at this point, for a source the caller copies or
    /// reborrows. The word of an unreassigned cell local is that cell.
    fn borrow_referent_of_local(&self, local: usize) -> BorrowReferent {
        match self.borrow_referents.get(local).and_then(Option::as_ref) {
            Some(BorrowReferent::SelfWord) | None => {
                if self.gc_mut_ref_params.contains(&local)
                    && !self.reassigned_locals.contains(local)
                {
                    BorrowReferent::Cell
                } else {
                    BorrowReferent::SelfWord
                }
            }
            Some(referent) => referent.clone(),
        }
    }

    /// The referent `dest = rvalue` gives a `&mut` GC local.
    pub(in crate::front::mir) fn borrow_referent_of_rvalue(
        &self,
        dest: usize,
        rvalue: &Rvalue,
    ) -> BorrowReferent {
        // A copy and a reborrow alias the same place
        // (`InteriorPtrRepr` / `PtrRepr`: the reborrow is that pointer).
        if let Some(source) =
            whole_local_copy_source(rvalue).or_else(|| atomic_pure_reborrow_source(rvalue))
            && self.gc_mut_ref_locals.contains(source)
        {
            return self.borrow_referent_of_local(source);
        }
        let Some(borrowed) = borrowed_place_referent(rvalue) else {
            return BorrowReferent::SelfWord;
        };
        if let Rvalue::Ref { kind, .. } = rvalue
            && borrow_kind_is_exclusive(kind)
            && self.reborrow_cell_param(&borrowed).is_some()
        {
            return BorrowReferent::Cell;
        }
        if let Rvalue::Ref { kind, .. } = rvalue
            && borrow_kind_is_exclusive(kind)
            && let PlaceKind::Local(local) = borrowed.kind
            && self.gc_cell_root(local as usize).is_some()
        {
            return BorrowReferent::Cell;
        }
        let place = self.concrete_borrow_place(borrowed);
        let names_cell = match &place.kind {
            PlaceKind::Local(local) => self.gc_mut_ref_params.contains(&(*local as usize)),
            _ => self.deref_cell_param_local(&place).is_some(),
        };
        if names_cell {
            // The cell is another local's word. `atomic_ref_place` still
            // names that local for a borrow with one assignment.
            return if self.reassigned_locals.contains(dest) {
                BorrowReferent::Conflict
            } else {
                BorrowReferent::SelfWord
            };
        }
        if let PlaceKind::Local(_) = place.kind {
            return BorrowReferent::Place {
                place,
                locals: Vec::new(),
            };
        }
        // The payload word of a niche `Option` is the local itself.
        if let Some(owner) = self.niche_option_some_payload_owner(&place) {
            return self.whole_local_referent(owner);
        }
        if let Some(source) = deref_of_local(&place)
            && self.gc_mut_ref_locals.contains(source)
        {
            return self.borrow_referent_of_local(source);
        }
        if self.mut_ref_cell_root(&place.ty).is_none() {
            return BorrowReferent::SelfWord;
        }
        let mut locals: Vec<CapturedLocal> = Vec::new();
        for local in place_read_locals(&place) {
            if !self.borrow_captures_local(&place, local)
                || locals.iter().any(|captured| captured.local == local)
            {
                continue;
            }
            let Some(captured) = self.captured_local(local) else {
                return BorrowReferent::Conflict;
            };
            locals.push(captured);
        }
        BorrowReferent::Place { place, locals }
    }

    /// Record what `dest` borrows from here on. The fallback lowering has no
    /// block state, so there a second, different referent is `Conflict` for
    /// good.
    pub(in crate::front::mir) fn record_borrow_referent(
        &mut self,
        dest: usize,
        referent: BorrowReferent,
    ) {
        if !self.gc_mut_ref_locals.contains(dest) {
            return;
        }
        let Some(slot) = self.borrow_referents.get_mut(dest) else {
            return;
        };
        let referent = match slot.take() {
            Some(current) if !self.in_framestate && !current.same(&referent) => {
                BorrowReferent::Conflict
            }
            _ => referent,
        };
        *slot = Some(referent);
    }

    fn whole_local_referent(&self, local: usize) -> BorrowReferent {
        BorrowReferent::Place {
            place: Place {
                kind: PlaceKind::Local(local as u64),
                ty: clone_tyref(&self.body.locals.locals[local].ty),
            },
            locals: Vec::new(),
        }
    }

    /// `value` was stored to the place `referent` names. Every `&mut` GC
    /// local that borrows the place holds its word, so each one now holds
    /// `value` (`r = &mut a; f(&mut *r); *r`).
    pub(in crate::front::mir) fn refresh_borrow_words(
        &mut self,
        referent: &BorrowReferent,
        value: &Variable,
    ) {
        if !matches!(referent, BorrowReferent::Place { .. }) {
            return;
        }
        for (local, borrowed) in self.borrow_referents.iter().enumerate() {
            if borrowed.as_ref().is_some_and(|b| b.same(referent))
                && let Some(LocalValue::One(word)) = self.local_var[local].as_mut()
            {
                *word = value.clone();
            }
        }
    }

    /// `Conflict` for every `&mut` GC local whose assignments do not all
    /// borrow the same place. The fallback lowering walks each block once
    /// and never sees a back edge's referent, so it decides this up front.
    /// `Err` when one assignment borrows a cell and another does not: a read
    /// cannot tell which kind of word the local holds.
    pub(in crate::front::mir) fn seed_conflicting_borrow_referents(
        &mut self,
    ) -> Result<(), LowerError> {
        let n_locals = self.borrow_referents.len();
        let ambiguous: Vec<usize> = self
            .gc_mut_ref_locals
            .iter()
            .filter(|local| *local < n_locals && self.reassigned_locals.contains(*local))
            .collect();
        if ambiguous.is_empty() {
            return Ok(());
        }
        let mut sources: Vec<Vec<GcMutRefAssignSource>> = vec![Vec::new(); n_locals];
        for param in 1..=(self.body.locals.arg_count as usize) {
            if self.gc_mut_ref_locals.contains(param) {
                sources[param].push(if self.gc_mut_ref_params.contains(&param) {
                    GcMutRefAssignSource::Cell
                } else {
                    GcMutRefAssignSource::Word
                });
            }
        }
        // `FlowContext.build_flow` records only the blocks it reaches.
        for mir_bb in self.model_rpo() {
            let block = &self.body.body()[mir_bb];
            for stmt in &block.statements {
                let Ok(StmtKind::Assign(dest, rvalue)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                let PlaceKind::Local(dest) = dest.kind else {
                    continue;
                };
                let dest = dest as usize;
                if !self.gc_mut_ref_locals.contains(dest) {
                    continue;
                }
                sources[dest].push(classify_gc_mut_ref_assign_source(
                    rvalue,
                    &self.gc_mut_ref_locals,
                    &self.gc_mut_ref_params,
                    |place| self.reborrow_cell_param(place).is_some(),
                    |place| self.niche_option_some_payload_owner(place),
                ));
            }
            if let Ok(TermKind::Call { call, .. }) = block.term_ref(self.llbc)
                && let PlaceKind::Local(dest) = call.dest.kind
                && self.gc_mut_ref_locals.contains(dest as usize)
            {
                sources[dest as usize].push(GcMutRefAssignSource::Word);
            }
        }
        // Follow single-definition aliases to what they borrow. A chain
        // longer than the locals is a cycle.
        let resolve = |mut source: GcMutRefAssignSource| {
            for _ in 0..n_locals {
                let GcMutRefAssignSource::Alias(local) = source else {
                    return match source {
                        GcMutRefAssignSource::Whole(local)
                            if self.gc_cell_root(local).is_some() =>
                        {
                            GcMutRefAssignSource::Cell
                        }
                        other => other,
                    };
                };
                let [only] = sources[local].as_slice() else {
                    return GcMutRefAssignSource::Other;
                };
                source = *only;
            }
            GcMutRefAssignSource::Other
        };
        let mut seeds = Vec::new();
        for local in ambiguous {
            let found: Vec<GcMutRefAssignSource> = sources[local]
                .iter()
                .filter(|source| **source != GcMutRefAssignSource::Alias(local))
                .map(|source| resolve(*source))
                .collect();
            let Some(first) = found.first() else {
                continue;
            };
            if found.iter().all(|source| source == first) {
                match first {
                    GcMutRefAssignSource::Other => seeds.push((local, BorrowReferent::Conflict)),
                    GcMutRefAssignSource::Cell => seeds.push((local, BorrowReferent::Cell)),
                    _ => {}
                }
                continue;
            }
            if found.contains(&GcMutRefAssignSource::Cell) {
                return Err(LowerError::Unsupported(format!(
                    "local {local} merges a MutRef cell with another borrow"
                )));
            }
            seeds.push((local, BorrowReferent::Conflict));
        }
        for (local, referent) in seeds {
            self.borrow_referents[local] = Some(referent);
        }
        Ok(())
    }

    /// [`Self::classify_gc_mut_ref_arg`] of the place the argument local
    /// borrows on every path that reaches this call.
    fn classify_borrowed_gc_mut_ref_arg(
        &self,
        mir_bb: usize,
        arg_local: Option<usize>,
        operand: Option<&Operand>,
    ) -> Result<GcMutRefArg, LowerError> {
        let Some(local) = arg_local.filter(|local| self.gc_mut_ref_locals.contains(*local)) else {
            return self.classify_gc_mut_ref_arg(arg_local, operand);
        };
        // `atomic_ref_place` and `gc_mut_ref_params` describe a reassigned
        // local's other assignments too.
        let reassigned = self.reassigned_locals.contains(local);
        let class = match self.borrow_referents.get(local).and_then(Option::as_ref) {
            Some(BorrowReferent::Conflict) => Err(merged_borrow_error(mir_bb, local)),
            Some(BorrowReferent::Place { place, locals }) => Ok(match place.kind {
                PlaceKind::Local(slot) => GcMutRefArg::WholeLocal(slot as usize),
                _ => GcMutRefArg::Place {
                    place: place.clone(),
                    locals: locals.clone(),
                },
            }),
            Some(BorrowReferent::Cell) if reassigned => Ok(GcMutRefArg::CellParam(local)),
            Some(BorrowReferent::SelfWord) | None if reassigned => self
                .gc_mut_ref_arg_from_local_ty(local)
                .ok_or_else(gc_mut_ref_not_whole_local),
            _ => self.classify_gc_mut_ref_arg(arg_local, operand),
        }?;
        if self.is_field_interior_local(local) && !matches!(class, GcMutRefArg::Place { .. }) {
            // The word is the parent pointer, not the field.
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: GC reference argument local {local} is an interior pointer with no recorded place"
            )));
        }
        Ok(class)
    }

    /// The class of a GC `&mut` item when its closure Args tuple is built
    /// (`rtuple.py` `TupleRepr.newtuple`).
    pub(in crate::front::mir) fn classify_fn_family_args_item(
        &self,
        mir_bb: usize,
        operand: &Operand,
    ) -> Result<GcMutRefArg, LowerError> {
        let arg_local = operand_local(Some(operand));
        let class = self.classify_borrowed_gc_mut_ref_arg(mir_bb, arg_local, Some(operand))?;
        // A call result says nothing about the storage it borrows, and a
        // reassigned local does not even name one call.
        if let GcMutRefArg::WholeLocal(local) = &class
            && arg_local == Some(*local)
            && self.gc_mut_ref_locals.contains(*local)
            && self.reassigned_locals.contains(*local)
        {
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: Fn-family Args item local {local} is a multi-assigned borrow with no known referent"
            )));
        }
        Ok(class)
    }

    /// The value a store to `place` resolves `local` with has to be the one
    /// it held at the borrow. The storage a place starts in cannot be
    /// replaced while it is borrowed; a pointer it goes through and an index
    /// can.
    fn borrow_captures_local(&self, place: &Place, local: usize) -> bool {
        self.reassigned_locals.contains(local)
            && (place_root_is_dereferenced(place) || place_root_local(place) != Some(local))
    }

    /// Every local `place` reads, with the value it held at the borrow
    /// (`at_borrow`) or holds here. The call that copies the cell out may be
    /// in a block none of them reaches.
    pub(in crate::front::mir) fn capture_place_locals(
        &self,
        place: &Place,
        at_borrow: &[CapturedLocal],
    ) -> Vec<CapturedLocal> {
        let mut captured: Vec<CapturedLocal> = Vec::new();
        for local in place_read_locals(place) {
            if captured.iter().any(|seen| seen.local == local) {
                continue;
            }
            captured.extend(
                at_borrow
                    .iter()
                    .find(|borrowed| borrowed.local == local)
                    .cloned()
                    .or_else(|| self.captured_local(local)),
            );
        }
        captured
    }

    /// `local` as it is here.
    fn captured_local(&self, local: usize) -> Option<CapturedLocal> {
        Some(CapturedLocal {
            local,
            value: self.local_var.get(local).cloned().flatten()?,
            referent: self.borrow_referents.get(local).cloned().flatten(),
        })
    }

    /// Run `f` with `locals` bound to the values captured at a borrow
    /// (`rtuple.py` `TupleRepr.newtuple` for an Args tuple). `finish`
    /// threads those Variables to this block (`ssa.py` `SSA_to_SSI`).
    pub(in crate::front::mir) fn with_captured_locals<T>(
        &mut self,
        mir_bb: usize,
        locals: &[CapturedLocal],
        f: impl FnOnce(&mut Self) -> Result<T, LowerError>,
    ) -> Result<T, LowerError> {
        if locals.is_empty() {
            return f(self);
        }
        self.captured_borrow_locals_used = true;
        let mut live: Vec<(&CapturedLocal, Option<LocalValue>, Option<BorrowReferent>)> =
            Vec::with_capacity(locals.len());
        for captured in locals {
            let local = captured.local;
            // `m[i][i]` names `i` twice.
            if live.iter().any(|(seen, _, _)| seen.local == local) {
                continue;
            }
            let value = self.local_var[local].replace(captured.value.clone());
            // The word is read and stored through the way it was at the
            // borrow (`rptr.py` `PtrRepr`: the repr belongs to the value).
            let referent =
                std::mem::replace(&mut self.borrow_referents[local], captured.referent.clone());
            live.push((captured, value, referent));
        }
        let result = f(self);
        let mut lost = None;
        for (captured, value, referent) in live {
            let local = captured.local;
            let still_captured = same_referent(referent.as_ref(), captured.referent.as_ref())
                && value
                    .as_ref()
                    .is_some_and(|value| value.same_words(&captured.value));
            self.borrow_referents[local] = referent;
            let now = self.local_var[local].as_ref();
            let unchanged = now.is_some_and(|now| now.same_words(&captured.value));
            if !unchanged {
                if still_captured {
                    // The local still holds the captured value, so the new
                    // binding is its value too.
                    continue;
                }
                // `refresh_borrow_words` rebound the captured word after the
                // store to the local it borrows. That local has the value.
                let stored_to_owner = match &captured.referent {
                    Some(BorrowReferent::Place { place, .. }) => match place.kind {
                        PlaceKind::Local(owner) => {
                            locals.iter().all(|other| other.local != owner as usize)
                                && self.local_var[owner as usize]
                                    .as_ref()
                                    .zip(now)
                                    .is_some_and(|(owner, now)| owner.same_words(now))
                        }
                        _ => false,
                    },
                    _ => false,
                };
                if self.gc_mut_ref_locals.contains(local) && !stored_to_owner {
                    lost = Some(local);
                }
            }
            self.local_var[local] = value;
        }
        let result = result?;
        if let Some(local) = lost {
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: store through a borrow rebinds local {local}, which was reassigned after the borrow"
            )));
        }
        Ok(result)
    }

    /// Whole-local wrap when the local is `&mut T` of a GC handle, or a
    /// by-value GC ADT (`attribute_error_with_context`'s `PyError`).
    /// `pointer_target_json` excludes a shared `&T`.
    fn gc_mut_ref_arg_from_local_ty(&self, local: usize) -> Option<GcMutRefArg> {
        let ty = &self.body.locals.locals.get(local)?.ty;
        if tyref_gc_mut_ref_cell_root(
            ty,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
            self.struct_fields,
        )
        .is_some()
        {
            return Some(GcMutRefArg::WholeLocal(local));
        }
        if tyref_is_raw_or_borrowed_pointer(ty, self.llbc) {
            return None;
        }
        mut_ref_cell_root_of(
            ty,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
            self.struct_fields,
        )
        .is_some()
        .then_some(GcMutRefArg::WholeLocal(local))
    }

    /// Wrap each GC `&mut` argument in its `MutRef` cell and return the
    /// copy-outs. `rewrites_binding_args` says that
    /// [`Self::rewrite_look_inside_binding_args`] replaces the arguments of
    /// this call by their bindings.
    pub(in crate::front::mir) fn install_gc_mut_ref_call(
        &mut self,
        mir_bb: usize,
        op_kind: &mut OpKind,
        sig: &Option<(Option<u64>, Vec<(usize, String)>)>,
        arg_locals: &[Option<usize>],
        arg_operands: &[Operand],
        resolved_args: &[Variable],
        rewrites_binding_args: bool,
    ) -> Result<Vec<GcMutRefCopy>, LowerError> {
        let plan = {
            let Some((fun_id, cells)) = sig else {
                return self.unwrap_residual_gc_mut_ref(mir_bb, op_kind, arg_locals, resolved_args);
            };
            let OpKind::Call { target, args, .. } = &*op_kind else {
                return Ok(Vec::new());
            };
            if let Some(fun_id) = fun_id
                && !self.call_target_is_fun(target, *fun_id)
            {
                return Ok(Vec::new());
            }
            if args.len() != resolved_args.len() {
                return Ok(Vec::new());
            }
            let mut plan = Vec::new();
            for (index, root) in cells {
                let Some(arg) = args.get(*index).and_then(LinkArg::as_variable) else {
                    continue;
                };
                let option_formal =
                    fun_id.is_some_and(|id| self.callee_formal_is_option_gc_mut_ref(id, *index));
                if !option_formal && arg != &resolved_args[*index] {
                    continue;
                }
                let operand = arg_operands.get(*index);
                let arg_local = arg_locals.get(*index).copied().flatten().or_else(|| {
                    if !option_formal {
                        return None;
                    }
                    let (Operand::Copy(place) | Operand::Move(place)) = operand? else {
                        return None;
                    };
                    option_some_payload_local(place)
                });
                // The specialised callee takes the parent pointer and stores
                // the field itself (`InteriorPtrRepr` `rtype_setattr`). A
                // copy-out would store the old value over it.
                if rewrites_binding_args
                    && arg_local.is_some_and(|local| self.is_field_interior_local(local))
                {
                    continue;
                }
                let class = self.classify_borrowed_gc_mut_ref_arg(mir_bb, arg_local, operand)?;
                plan.push((*index, root.clone(), class));
            }
            plan
        };
        let cell_args: Vec<usize> = plan.iter().map(|(index, ..)| *index).collect();
        let mut copies = Vec::new();
        let mut replacements = Vec::new();
        for (index, root, class) in plan {
            match class {
                GcMutRefArg::WholeLocal(local) => {
                    if self.gc_cell_root(local).is_some() {
                        let Some(current) = self.local_var.get(local).and_then(Clone::clone) else {
                            return Err(LowerError::Unsupported(format!(
                                "bb{mir_bb}: GC reference cell {local} before its definition"
                            )));
                        };
                        replacements.push((index, current.one()?));
                    } else {
                        let Some(current) = self.local_var.get(local).and_then(Clone::clone) else {
                            return Err(gc_mut_ref_not_whole_local());
                        };
                        let cell = self.emit_gc_mut_ref_cell(mir_bb, &root, current.one()?);
                        copies.push(GcMutRefCopy::Local {
                            cell: cell.clone(),
                            root,
                            local,
                        });
                        replacements.push((index, cell));
                    }
                }
                GcMutRefArg::CellParam(local) => {
                    let Some(current) = self.local_var.get(local).and_then(Clone::clone) else {
                        return Err(LowerError::Unsupported(format!(
                            "bb{mir_bb}: GC reference cell {local} before its definition"
                        )));
                    };
                    replacements.push((index, current.one()?));
                }
                GcMutRefArg::Place { place, locals } => {
                    let current = self.with_captured_locals(mir_bb, &locals, |this| {
                        this.resolve_place(mir_bb, clone_place(&place))
                    })?;
                    let cell = self.emit_gc_mut_ref_cell(mir_bb, &root, current);
                    copies.push(GcMutRefCopy::Place {
                        cell: cell.clone(),
                        root,
                        place,
                        locals,
                    });
                    replacements.push((index, cell));
                }
                GcMutRefArg::CellPlace(_) => {}
            }
        }
        let OpKind::Call { target, args, .. } = op_kind else {
            return Ok(copies);
        };
        for (index, cell) in replacements {
            args[index] = LinkArg::Value(cell);
        }
        if let Some(call_abi) = target.call_abi_mut() {
            call_abi.cell_args = cell_args;
        }
        Ok(copies)
    }

    pub(in crate::front::mir) fn call_passes_fn_family_args_tuple(
        &self,
        func: &CallFunc,
        arg_operands: &[Operand],
    ) -> bool {
        let CallFunc::Regular(reg) = func else {
            return false;
        };
        if arg_operands.len() != 2 {
            return false;
        }
        if regular_call_is_fn_family(reg, self.llbc) {
            return true;
        }
        operand_local(arg_operands.get(1))
            .is_some_and(|local| self.fn_family_args_tuples.contains(local))
    }

    pub(in crate::front::mir) fn install_gc_mut_ref_fn_family_args_call(
        &mut self,
        mir_bb: usize,
        func: &CallFunc,
        op_kind: &mut OpKind,
        arg_operands: &[Operand],
        resolved_args: &[Variable],
    ) -> Result<Vec<GcMutRefCopy>, LowerError> {
        if !self.call_passes_fn_family_args_tuple(func, arg_operands) {
            return Ok(Vec::new());
        }
        let tuple_local = operand_local(arg_operands.get(1));
        let OpKind::Call { args, .. } = op_kind else {
            return Ok(Vec::new());
        };
        let Some(tuple_value) = args.get(1).and_then(LinkArg::as_variable).cloned() else {
            return Ok(Vec::new());
        };
        if resolved_args.get(1) != Some(&tuple_value) {
            return Ok(Vec::new());
        }

        let tuple_ty = operand_tyref(&arg_operands[1]).ok_or_else(|| {
            LowerError::Unsupported(format!(
                "bb{mir_bb}: Fn-family Args operand has no tuple type"
            ))
        })?;
        let src_cell_fields = self.operand_tuple_cell_fields(&arg_operands[1]);
        let src_suffix = if !src_cell_fields.is_empty() {
            tyref_tuple_suffix_with_cell_mask(tuple_ty, self.llbc, &src_cell_fields)
        } else {
            tyref_tuple_suffix(tuple_ty, self.llbc)
        };
        let suffix = tyref_closure_args_tuple_suffix(tuple_ty, self.llbc);
        if suffix == src_suffix {
            let captures = match self
                .operand_tuple_cell_provenance(&arg_operands[1])
                .copy_outs
            {
                FnFamilyArgsCopyOuts::Built(captures) => captures,
                FnFamilyArgsCopyOuts::None => return Ok(Vec::new()),
                FnFamilyArgsCopyOuts::Conflict => {
                    return Err(LowerError::Unsupported(format!(
                        "bb{mir_bb}: Fn-family Args tuple merges tuples that wrap different GC &mut items"
                    )));
                }
            };
            let mut copies = Vec::new();
            for capture in captures.iter().cloned() {
                // Stored as a MutRef cell in `tuple_value` — read the
                // captured cell from the tuple (`rtuple.py`
                // `TupleRepr.getitem_internal`).
                let FnFamilyArgsCapture {
                    index,
                    root,
                    target,
                } = capture;
                let cell = self.graph.alloc_value_var();
                let bb_id = self.emit_bb(mir_bb);
                self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                    result: Some(cell.clone()),
                    kind: OpKind::FieldRead {
                        base: tuple_value.clone(),
                        field: FieldDescriptor::new(
                            format!("__pos_{index}"),
                            Some(format!("Tuple{src_suffix}")),
                        ),
                        ty: ValueType::Ref(Some(root.clone())),
                        pure: false,
                    },
                });
                copies.push(match target {
                    FnFamilyArgsCopyTarget::Local(local) => {
                        GcMutRefCopy::Local { cell, root, local }
                    }
                    FnFamilyArgsCopyTarget::Place { place, locals } => GcMutRefCopy::Place {
                        cell,
                        root,
                        place,
                        locals,
                    },
                });
            }
            return Ok(copies);
        }
        if !tuple_local.is_some_and(|local| self.fn_family_args_tuples.contains(local)) {
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: Fn-family Args tuple requires Tuple{suffix} but its construction operands are unavailable (source Tuple{src_suffix})"
            )));
        }
        Err(LowerError::Unsupported(format!(
            "bb{mir_bb}: Fn-family Args tuple Tuple{src_suffix} was not built with the closure Args cell repr Tuple{suffix}"
        )))
    }

    /// Residual / `dont_look_inside` callees take the pointer word. A caller
    /// that already holds a cell unwraps `value` and passes that pointer.
    /// The callee writes through the pointer; it does not assign the word.
    pub(in crate::front::mir) fn unwrap_residual_gc_mut_ref(
        &mut self,
        mir_bb: usize,
        op_kind: &mut OpKind,
        arg_locals: &[Option<usize>],
        resolved_args: &[Variable],
    ) -> Result<Vec<GcMutRefCopy>, LowerError> {
        let OpKind::Call { args, .. } = &*op_kind else {
            return Ok(Vec::new());
        };
        if args.len() != resolved_args.len() {
            return Ok(Vec::new());
        }
        let mut plan = Vec::new();
        for (index, arg) in args.iter().enumerate() {
            let Some(arg) = arg.as_variable() else {
                continue;
            };
            if arg != &resolved_args[index] {
                continue;
            }
            let arg_local = arg_locals.get(index).copied().flatten();
            if let Ok(GcMutRefArg::CellParam(local)) =
                self.classify_borrowed_gc_mut_ref_arg(mir_bb, arg_local, None)
            {
                let Some(root) = self.gc_mut_ref_cell_root(local) else {
                    continue;
                };
                plan.push((index, root, local));
            }
        }
        let copies = Vec::new();
        let mut replacements = Vec::new();
        for (index, root, local) in plan {
            let Some(cell) = self.local_var.get(local).and_then(Clone::clone) else {
                return Err(LowerError::Unsupported(format!(
                    "bb{mir_bb}: GC reference cell {local} before its definition"
                )));
            };
            let word = self.emit_gc_mut_ref_field_read(mir_bb, cell.one()?, &root);
            replacements.push((index, word));
        }
        let OpKind::Call { args, .. } = op_kind else {
            return Ok(copies);
        };
        for (index, word) in replacements {
            args[index] = LinkArg::Value(word);
        }
        Ok(copies)
    }

    fn copy_out_gc_mut_ref_place(
        &mut self,
        mir_bb: usize,
        loaded: Variable,
        place: &Place,
    ) -> Result<(), LowerError> {
        // A niche `Option<Ref>` local is the payload word itself
        // (`resolve_place` reads `Some.0` as identity), so the
        // payload comes back by rebinding that local. The tagged
        // `Option::Some.__pos_0` field sits one word into the
        // shell; on the payload word it names a field of the
        // payload object.
        if let Some(owner) = self.niche_option_some_payload_owner(place) {
            self.bind_local_word(mir_bb, owner, loaded)?;
            return Ok(());
        }
        let PlaceKind::Projection(inner, elem) = &place.kind else {
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: GC reference copy-out place is not a projection"
            )));
        };
        // `expand_pop_roots` reloads the root into the same
        // field it came from. The cell holds the handle word
        // `resolve_place` copied in; `InstanceRepr.setfield`
        // writes that one field. A GC handle dest_ty is a Ptr
        // (`tyref_by_value_struct_decl`), so this is one
        // FieldWrite of the variant payload, not a leaf-copy
        // through the handle's inner field.
        self.emit_projection_write(
            mir_bb,
            clone_place(inner),
            elem.clone(),
            LinkArg::Value(loaded),
            &place.ty,
            None,
        )
    }

    pub(in crate::front::mir) fn copy_out_gc_mut_ref(
        &mut self,
        mir_bb: usize,
        copies: &[GcMutRefCopy],
    ) -> Result<(), LowerError> {
        for copy in copies {
            match copy {
                GcMutRefCopy::Local { cell, root, local } => {
                    let loaded = self.emit_gc_mut_ref_field_read(mir_bb, cell.clone(), root);
                    if self.gc_cell_root(*local).is_some() {
                        self.emit_cell_store(mir_bb, *local, loaded)?;
                    } else {
                        self.local_var[*local] = Some(LocalValue::One(loaded.clone()));
                        self.refresh_borrow_words(&self.whole_local_referent(*local), &loaded);
                    }
                }
                GcMutRefCopy::Place {
                    cell,
                    root,
                    place,
                    locals,
                } => {
                    let loaded = self.emit_gc_mut_ref_field_read(mir_bb, cell.clone(), root);
                    self.with_captured_locals(mir_bb, locals, |this| {
                        this.copy_out_gc_mut_ref_place(mir_bb, loaded.clone(), place)
                    })?;
                    // An Args item captures more locals than its borrow does.
                    let referent = BorrowReferent::Place {
                        place: place.clone(),
                        locals: locals
                            .iter()
                            .filter(|captured| self.borrow_captures_local(place, captured.local))
                            .cloned()
                            .collect(),
                    };
                    self.refresh_borrow_words(&referent, &loaded);
                }
            }
        }
        Ok(())
    }

    /// The local a `Some` payload place of a niche `Option<Ref>` names:
    /// the `Option` local itself, or the local `r` borrows for `*r`. A cell
    /// local holds an address, not the word, and is not one.
    pub(in crate::front::mir) fn niche_option_some_payload_owner(
        &self,
        place: &Place,
    ) -> Option<usize> {
        let base = option_some_payload_base_place(place)?;
        let PlaceKind::Local(local) = base.kind else {
            return None;
        };
        let owner = if self.tyref_is_niche_option_ptr(&base.ty) {
            local as usize
        } else {
            let borrowed = self.resolved_borrow_place(Some(local as usize))?;
            match borrowed.kind {
                PlaceKind::Local(owner) if self.tyref_is_niche_option_ptr(&borrowed.ty) => {
                    owner as usize
                }
                _ => return None,
            }
        };
        (!self.is_cell_local(owner)).then_some(owner)
    }

    /// A by-value multi-word argument is the address of its storage.
    /// RPython never passes a struct by value: a GcStruct is a pointer
    /// (`'r'`), a non-GC Struct is `Ptr` (`'i'`). Kind comes from
    /// `GcType` / size, not the type's name.
    pub(in crate::front::mir) fn pass_by_value_multiword_as_addr(
        &mut self,
        mir_bb: usize,
        func: &CallFunc,
        args: &mut [Variable],
    ) {
        let CallFunc::Regular(reg) = func else {
            return;
        };
        let Some(id) = regular_call_fun_decl_id(&reg.kind) else {
            return;
        };
        let Some(fd) = self.llbc.fn_by_id(id) else {
            return;
        };
        // Regular callees keep the classed-instance Ref bank. Only a
        // residual ABI (dont_look_inside / no body) passes a raw
        // multi-word value as an address integer.
        if !fun_decl_is_residual(self.llbc, fd, self.dont_look_inside, self.struct_fields) {
            return;
        }
        // `CallTarget::Method` getattr's the leaf off args[0]
        // (`unaryop.py` `SomeInstance.getattr`). Recasting that
        // receiver to int makes `SomeInteger.getattr` fail
        // (`allocated_or_raise` on `GcAllocOutcome`). Keep the classed
        // instance; a `dont_look_inside` method is already FunctionPath
        // (`unspecialized_fun_segments`) and still recasts. Other
        // residual multi-word args stay addresses
        // (`rbuiltin.py` `rtype_cast_ptr_to_int`).
        let skip_receiver = self.impl_method_owner(fd).is_some()
            && !fun_decl_is_dont_look_inside(self.llbc, fd, self.dont_look_inside);
        let bb_id = self.block_id[mir_bb];
        for (index, ty) in fd.signature.inputs.iter().enumerate() {
            if skip_receiver && index == 0 {
                continue;
            }
            let Some(kind) = pass_by_value_multiword_kind(ty, self.llbc) else {
                continue;
            };
            let Some(arg) = args.get_mut(index) else {
                continue;
            };
            if matches!(kind, ValueType::Int) {
                *arg = push_cast_ptr_to_int(&mut self.graph, bb_id, arg.clone());
            }
        }
    }

    /// Parameters where the callee wants a raw address and the operand
    /// is a borrow of the pointee word.
    ///
    /// `history.py` `getkind` banks every raw `Ptr` as `int`, and
    /// [`pygraph_initial_block`] already records that parameter as
    /// `Int`. `Rvalue::Ref` / `RawPtr` of a primitive aliases the
    /// scalar, so the call would pass the word where the callee
    /// dereferences an address (`*hash_out = digest`).
    ///
    /// An `&` / `&mut` of a primitive is spilled. A raw pointer to a
    /// primitive is spilled when [`resolved_borrow_place`] names a
    /// bare local of primitive type (`&raw mut x`,
    /// `&raw mut *(&mut x)`, `&mut x as *mut T`). That cell is
    /// `rffi.scoped_alloc` / `lltype.malloc(flavor='raw')`:
    /// `lltype.scoped_alloc` is `lltype.malloc(flavor='raw')` plus
    /// `free(flavor='raw')`, and the codewriter residualizes it
    /// (`jtransform.py` `_rewrite_raw_malloc`) so the optimizer can
    /// virtualize it (`virtualraw` / `VirtualRawBuffer`). A raw
    /// pointer that does not resolve to such a local (a parameter, a
    /// field, a call result, `*p` of a pointer parameter) is left
    /// alone; [`attach_aliasing_raw_arguments`] still passes the
    /// spill address when that pointer names a place spilled by
    /// another argument. An `&mut i64` parameter of a look-inside
    /// callee is the word on both sides and is left alone. A look-inside
    /// `&mut *const T` / `&mut *mut T` is a `CCHARPP` raw cell
    /// (`rffi.py` `CCHARPP`, `lltype.malloc(flavor='raw')`): the
    /// pointer word is copied in and the cell address is passed.
    /// A residual callee's `&T` of a copy word is a pointer in the residual
    /// ABI (`ResidualSlot` for `&T`), so the aliased word is stored
    /// in the same cell and the address is passed, except a shared
    /// `&K` of a primitive integer on a `_word` trampoline:
    /// `ll_dict_lookup` / `ll_keyhash` take the key itself
    /// (`residual_shared_integer_key_is_word`).
    /// A callee with an `oopspec:jit.*` hint is skipped: jtransform
    /// rewrites that call to a box query. A byte pointer is the
    /// int-kinded address (`rffi.CCHARP` / `history.py` `getkind`).
    pub(in crate::front::mir) fn raw_scalar_borrow_spills(
        &self,
        func: &CallFunc,
        arg_tys: &[Option<TyRef>],
        arg_locals: &[Option<usize>],
    ) -> Vec<RawScalarBorrowSpill> {
        let CallFunc::Regular(reg) = func else {
            return Vec::new();
        };
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return Vec::new();
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return Vec::new();
        };
        let subst_inputs = call_substituted_inputs(fd, &reg.generics, self.llbc);
        let inputs = subst_inputs
            .as_deref()
            .unwrap_or(fd.signature.inputs.as_slice());
        let residual_ref_callee = residual_scalar_ref_callee(
            self.llbc,
            fd,
            self.dont_look_inside,
            &self.oopspec_fns,
            self.struct_fields,
        );
        let mut spills = Vec::new();
        for (index, declared) in inputs.iter().enumerate() {
            if let Some((item_ty, itemsize, is_item_signed)) =
                mut_raw_pointer_slot_spill_descr(declared, self.llbc, self.gc_struct_ids)
            {
                let Some(passed) = arg_tys.get(index).and_then(Option::as_ref) else {
                    continue;
                };
                let Some((arg_ty, arg_size, _)) =
                    mut_raw_pointer_slot_spill_descr(passed, self.llbc, self.gc_struct_ids)
                else {
                    continue;
                };
                if arg_size != itemsize || arg_ty != item_ty {
                    continue;
                }
                let copy_out =
                    ref_kind_is_mut(declared, self.llbc) && ref_kind_is_mut(passed, self.llbc);
                spills.push(RawScalarBorrowSpill {
                    fun_id: *id,
                    index,
                    copy_out,
                    call_scoped: true,
                    item_ty,
                    itemsize,
                    is_item_signed,
                });
                continue;
            }
            let residual_ref = residual_ref_callee
                && residual_shared_ref_arg_kind(declared, self.llbc, self.gc_struct_ids).is_some();
            if raw_scalar_address_value_type(declared, self.llbc).is_none() && !residual_ref {
                continue;
            }
            let Some(passed) = arg_tys.get(index).and_then(Option::as_ref) else {
                continue;
            };
            let passed_ref =
                tyref_is_ref_of_residual_scalar_word(passed, self.llbc, self.gc_struct_ids);
            let passed_value = tyref_is_residual_scalar_word(passed, self.llbc, self.gc_struct_ids);
            // Residual `&T` / `*const T`: the aliased word (a `&i64`
            // parameter banked as Int, a specialized `i64` local, or a
            // one-word Copy ADT) is stored in a cell and the address
            // is passed. A look-inside `&T` is the word on both sides
            // and is left alone. A residual shared `&K` of a primitive
            // integer on a `_word` trampoline is that word
            // (`ll_dict_lookup` / `ll_keyhash`).
            if residual_ref {
                if !passed_ref && !passed_value {
                    continue;
                }
                if residual_shared_integer_key_is_word(
                    fd,
                    declared,
                    passed,
                    passed_ref,
                    passed_value,
                    self.llbc,
                ) {
                    continue;
                }
            } else if !passed_ref {
                let residual_raw_value = residual_ref_callee && passed_value;
                if !residual_raw_value
                    && (!tyref_is_raw_ptr_of_primitive(passed, self.llbc)
                        || !self.raw_ptr_arg_is_bare_primitive_local(
                            arg_locals.get(index).copied().flatten(),
                        ))
                {
                    continue;
                }
            }
            let residual_value = residual_ref_callee && passed_value && !passed_ref;
            let param_node = if residual_ref {
                tyref_peel_one_ref_node(declared, self.llbc)
            } else {
                tyref_peel_one_raw_ptr_node(declared, self.llbc)
            };
            let Some(param_node) = param_node else {
                continue;
            };
            let arg_node = if passed_ref {
                tyref_peel_one_ref_node(passed, self.llbc)
            } else if residual_value {
                tyref_node(passed, self.llbc)
                    .and_then(|node| strip_ty_indirections(node, self.llbc))
            } else {
                tyref_peel_one_raw_ptr_node(passed, self.llbc)
            };
            let Some(arg_node) = arg_node else {
                continue;
            };
            let param_pointee = TyRef::Other(param_node.clone().into());
            let arg_pointee = TyRef::Other(arg_node.clone().into());
            let arg_descr = self.raw_word_descr(&arg_pointee).or_else(|| {
                residual_scalar_word_descr(&arg_pointee, self.llbc, self.gc_struct_ids)
            });
            let Some((item_ty, itemsize, is_item_signed)) = self
                .raw_word_descr(&param_pointee)
                .or_else(|| {
                    residual_scalar_word_descr(&param_pointee, self.llbc, self.gc_struct_ids)
                })
                .or_else(|| arg_descr.clone())
            else {
                continue;
            };
            let Some((arg_ty, arg_size, _)) = arg_descr else {
                continue;
            };
            // The cell is `raw_malloc_varsize_char(itemsize)`. A wider pointee (128-bit) never reaches
            // [`raw_scalar_address_value_type`].
            if itemsize == 0
                || itemsize > RAW_SCALAR_SPILL_BYTES
                || arg_size != itemsize
                || arg_ty != item_ty
            {
                continue;
            }
            let copy_out = if residual_ref {
                !passed_value
                    && ref_kind_is_mut(declared, self.llbc)
                    && ref_kind_is_mut(passed, self.llbc)
            } else if residual_value {
                false
            } else {
                raw_ptr_kind_is_mut(declared, self.llbc)
                    && if passed_ref {
                        ref_kind_is_mut(passed, self.llbc)
                    } else {
                        raw_ptr_kind_is_mut(passed, self.llbc)
                    }
            };
            spills.push(RawScalarBorrowSpill {
                fun_id: *id,
                index,
                copy_out,
                call_scoped: residual_ref || residual_value,
                item_ty,
                itemsize,
                is_item_signed,
            });
        }
        spills
    }

    /// Residual `&T` / `&mut T` / `*const T` / `*mut T` of a copy scalar
    /// cannot take a field interior. `jtransform.py` has no
    /// `rewrite_op_direct_fieldptr`; the JIT rejects `direct_fieldptr`
    /// (`rbuiltin.py` `rtype_direct_fieldptr` exists for the interpreter
    /// only). Look-inside (`fun_decl_is_residual` false) and inlined
    /// `mem::replace` / `swap` / `take` (`is_inlined_mem_exchange_path`)
    /// stay off this refusal (`residual_scalar_ref_callee`).
    ///
    /// `&mut T` / `*mut T` of a GC reference still lowers, because the
    /// annotation of the interior merges with the other callers'
    /// (`FunctionDesc.pycall`). Its word is the parent pointer or the field
    /// value, never the field's address (`rptr.py` `InteriorPtrRepr`), so the
    /// graph is noted for `look_inside_graph` to refuse. A GCREF slot is
    /// passed as a `MutRef` cell instead ([`Self::gc_mut_ref_signature`]).
    ///
    /// `&T` / `*const T` of a GC reference has the same word, but many callees
    /// only read the value and are lowered to operations that take
    /// that value (`Clone::clone`, `slice::contains`, `slice::from_ref`).
    /// The callee's FunDecl id is returned, and the graph is noted once the
    /// call itself is emitted ([`Self::note_gc_field_address_of_call`]).
    pub(in crate::front::mir) fn refuse_residual_interior_scalar_ptr(
        &mut self,
        mir_bb: usize,
        func: &CallFunc,
        arg_locals: &[Option<usize>],
    ) -> Result<Option<u64>, LowerError> {
        let CallFunc::Regular(reg) = func else {
            return Ok(None);
        };
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return Ok(None);
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return Ok(None);
        };
        if !residual_scalar_ref_callee(
            self.llbc,
            fd,
            self.dont_look_inside,
            &self.oopspec_fns,
            self.struct_fields,
        ) {
            return Ok(None);
        }
        let subst_inputs = call_substituted_inputs(fd, &reg.generics, self.llbc);
        let inputs = subst_inputs
            .as_deref()
            .unwrap_or(fd.signature.inputs.as_slice());
        // The view is lowered as the field value itself, not as a call.
        let atomic_view = self.is_atomic_from_ptr_identity(reg);
        let mut gc_field_address_escapes = false;
        let mut shared_gc_field_address = false;
        for (index, declared) in inputs.iter().enumerate() {
            let Some(local) = arg_locals.get(index).copied().flatten() else {
                continue;
            };
            if !self.is_field_interior_local(local) {
                continue;
            }
            let residual_ref =
                residual_shared_ref_arg_kind(declared, self.llbc, self.gc_struct_ids).is_some();
            let residual_raw = raw_scalar_address_value_type(declared, self.llbc).is_some()
                || tyref_is_raw_ptr_of_primitive(declared, self.llbc);
            if residual_ref || residual_raw {
                return Err(LowerError::Unsupported(format!(
                    "bb{mir_bb}: residual scalar pointer of an interior (direct_fieldptr unsupported by jtransform)"
                )));
            }
            if !atomic_view
                && tyref_gcref_slot_cell_root(declared, self.llbc).is_none()
                && self.tyref_is_mut_pointer_to_gc_reference(declared)
            {
                gc_field_address_escapes = true;
            }
            shared_gc_field_address |= self.tyref_is_shared_address_of_gc_reference(declared);
        }
        if gc_field_address_escapes {
            self.note_escaping_gc_field_address();
        }
        Ok(shared_gc_field_address.then_some(*id))
    }

    fn note_escaping_gc_field_address(&mut self) {
        let note = crate::decline::ESCAPING_GC_FIELD_ADDRESS;
        if !self.graph.notes.iter().any(|existing| existing == note) {
            self.graph.notes.push(note.to_string());
        }
    }

    /// Notes the graph when `op_kind` still calls `callee`, the FunDecl id
    /// [`Self::refuse_residual_interior_scalar_ptr`] returned. An operation
    /// that replaced the call takes the field value and needs no address.
    pub(in crate::front::mir) fn note_gc_field_address_of_call(
        &mut self,
        callee: Option<u64>,
        op_kind: &OpKind,
    ) {
        if callee.is_some()
            && let OpKind::Call { target, .. } = op_kind
            && target.fun_decl_id() == callee
        {
            self.note_escaping_gc_field_address();
        }
    }

    /// `&T` / `*const T` that travels as the address of a GC reference. `&T`
    /// of a one-word wrapper such as `PyError` travels as the payload word
    /// (`TyShape::BorrowedScalarAdt`), so there `T` has to be a pointer
    /// itself; `*const T` is an address for every `T`.
    fn tyref_is_shared_address_of_gc_reference(&self, ty: &TyRef) -> bool {
        if tyref_mut_ref_pointee(ty, self.llbc).is_some() || raw_ptr_kind_is_mut(ty, self.llbc) {
            return false;
        }
        tyref_peel_one_raw_ptr_node(ty, self.llbc)
            .or_else(|| {
                tyref_peel_one_ref_node(ty, self.llbc).filter(|node| {
                    node.as_object()
                        .is_some_and(|ty| ty.contains_key("RawPtr") || ty.contains_key("Ref"))
                })
            })
            .is_some_and(|node| {
                self.mut_ref_cell_root(&TyRef::Other(node.clone().into()))
                    .is_some()
            })
    }

    /// `&mut T` / `*mut T` whose `T` is a GC reference.
    fn tyref_is_mut_pointer_to_gc_reference(&self, ty: &TyRef) -> bool {
        tyref_mut_ref_pointee(ty, self.llbc)
            .or_else(|| {
                raw_ptr_kind_is_mut(ty, self.llbc)
                    .then(|| tyref_peel_one_raw_ptr_node(ty, self.llbc))
                    .flatten()
                    .map(|node| TyRef::Other(node.clone().into()))
            })
            .is_some_and(|pointee| self.mut_ref_cell_root(&pointee).is_some())
    }

    /// Kind `'r'`: `lltype.GCREF` / `Ptr(GcStruct)`, or a niche
    /// `Option<P>` whose payload is that kind. Nullable `llmemory.GCREF`
    /// is kind `'r'` (`history.py` `getkind`) and cannot hold a
    /// `rffi.scoped_alloc` / `lltype.malloc(flavor='raw')` address.
    fn tyref_is_nullable_gcref(&self, ty: &TyRef) -> bool {
        if tyref_is_gc_reference(ty, self.llbc, self.struct_fields) {
            return true;
        }
        if !self.tyref_is_niche_option_ptr(ty) {
            return false;
        }
        let Some(payload) = tyref_node(ty, self.llbc)
            .and_then(|node| node.as_object())
            .and_then(|m| m.get("Adt"))
            .and_then(|a| a.as_object())
            .and_then(|a| type_decl_ref_generics(a, self.llbc))
            .and_then(|g| g.get("types"))
            .and_then(|t| t.get(0))
        else {
            return false;
        };
        tyref_is_gc_reference(
            &TyRef::Other(payload.clone().into()),
            self.llbc,
            self.struct_fields,
        )
    }

    /// Store the aliased word into a fresh raw address and pass that
    /// address. Borrows of one place share the address. A copied local
    /// is a different place (`let y = x` still aliases the word, and
    /// `&x` with `&y` stay two addresses). The malloc is
    /// `OpKind::RawMalloc` so `_rewrite_raw_malloc` emits the fixed-size
    /// residual; a direct call of `ll_raw_malloc_fixedsize` would look
    /// inside the helper. A pointer or reference in the result can be this
    /// address: a payload, a field, or an opaque body whose layout is not
    /// zero-sized. The call is left unlowered and the spill is not freed.
    /// A generic argument counts when a field stores it.
    pub(in crate::front::mir) fn install_raw_scalar_address_call(
        &mut self,
        mir_bb: usize,
        op_kind: &mut OpKind,
        spills: &[RawScalarBorrowSpill],
        arg_locals: &[Option<usize>],
        arg_operands: &[Operand],
        resolved_args: &[Variable],
        dest_ty: &TyRef,
    ) -> Result<Vec<RawScalarReload>, LowerError> {
        if spills.is_empty() {
            return Ok(Vec::new());
        }
        let fun_id = spills[0].fun_id;
        let groups = {
            let OpKind::Call { target, args, .. } = &*op_kind else {
                return Ok(Vec::new());
            };
            if !self.call_target_is_fun(target, fun_id) || args.len() != resolved_args.len() {
                return Ok(Vec::new());
            }
            let mut groups: Vec<RawScalarAddressGroup> = Vec::new();
            for spill in spills {
                if spill.fun_id != fun_id {
                    continue;
                }
                let Some(arg) = args.get(spill.index).and_then(LinkArg::as_variable) else {
                    continue;
                };
                if arg != &resolved_args[spill.index] {
                    continue;
                }
                let arg_local = arg_locals.get(spill.index).copied().flatten();
                let place = if spill.call_scoped {
                    self.spill_source_place(arg_local)
                } else {
                    self.resolved_borrow_place(arg_local)
                };
                if let Some(group) = groups.iter_mut().find(|group| {
                    raw_scalar_groups_share(
                        group,
                        place.as_ref(),
                        &spill.item_ty,
                        spill.itemsize,
                        spill.is_item_signed,
                    )
                }) {
                    group.indices.push(spill.index);
                    group.copy_out |= spill.copy_out;
                    continue;
                }
                groups.push(RawScalarAddressGroup {
                    indices: vec![spill.index],
                    word: resolved_args[spill.index].clone(),
                    place,
                    copy_out: spill.copy_out,
                    item_ty: spill.item_ty.clone(),
                    itemsize: spill.itemsize,
                    is_item_signed: spill.is_item_signed,
                });
            }
            groups
        };
        let mut groups = groups;
        let mut tracked = spills
            .iter()
            .filter(|spill| spill.fun_id == fun_id)
            .map(|spill| RawScalarBorrowSpill {
                fun_id: spill.fun_id,
                index: spill.index,
                copy_out: spill.copy_out,
                call_scoped: spill.call_scoped,
                item_ty: spill.item_ty.clone(),
                itemsize: spill.itemsize,
                is_item_signed: spill.is_item_signed,
            })
            .collect::<Vec<_>>();
        if !groups.is_empty() {
            // Residual `&T` materialises a call-scoped cell from the
            // aliased word. Sibling arguments (`&mut Formatter`, a GC
            // object) cannot name that cell: it does not exist until
            // this call. The raw-pointer alias walk treats any other
            // reference as a possible packing of the address.
            let alias_indices = if tracked.iter().all(|spill| spill.call_scoped) {
                Vec::new()
            } else {
                self.attach_aliasing_raw_arguments(
                    fun_id,
                    &mut groups,
                    arg_locals,
                    arg_operands,
                    mir_bb,
                )?
            };
            let template = tracked.first().map(|spill| RawScalarBorrowSpill {
                fun_id: spill.fun_id,
                index: spill.index,
                copy_out: false,
                call_scoped: spill.call_scoped,
                item_ty: spill.item_ty.clone(),
                itemsize: spill.itemsize,
                is_item_signed: spill.is_item_signed,
            });
            if let Some(template) = template {
                for index in alias_indices {
                    tracked.push(RawScalarBorrowSpill {
                        fun_id: template.fun_id,
                        index,
                        copy_out: false,
                        call_scoped: template.call_scoped,
                        item_ty: template.item_ty.clone(),
                        itemsize: template.itemsize,
                        is_item_signed: template.is_item_signed,
                    });
                }
            } else if !alias_indices.is_empty() {
                return Err(LowerError::Unsupported(format!(
                    "bb{mir_bb}: raw scalar spill address would escape through an unspilled raw argument"
                )));
            }
        }
        if !groups.is_empty() {
            // A function-local primitive cell and a function-scope
            // extra slot outlive the call (`scoped_alloc`). An
            // uninspectable callee is not itself a refusal then. A
            // result type that can hold the address, a store this walk
            // classified, or a return of the address still is.
            let scope_group = groups
                .iter()
                .all(|group| self.group_spill_outlives_call(group));
            // A `dont_look_inside` body is residual: walking it classifies
            // every unmodeled statement as a leak (`Unknown` → `escapes`).
            // When the spilled cell outlives the call (`scope_group`), treat
            // a `dont_look_inside` helper as opaque (`uninspectable`) rather
            // than walking its body. When `!scope_group`, still inspect an
            // available MIR body so clean `dont_look_inside` callees (such
            // as an empty body) are not rejected before reflow.
            let verdict = match self.llbc.fn_by_id(fun_id) {
                Some(fd)
                    if scope_group
                        && fun_decl_is_dont_look_inside(self.llbc, fd, self.dont_look_inside) =>
                {
                    SpillAddressVerdict {
                        returned: false,
                        leaked: false,
                        uninspectable: true,
                    }
                }
                _ => callee_returns_spill_address(self.llbc, fun_id, &tracked),
            };
            // Residual `&T` still uses the narrow dest-type walk
            // (`identity(&x)`). A raw `*const T` uses the full walk.
            // Uninspectable is a refusal only when no cell outlives
            // the call: an opaque helper may stash a residual `&T`.
            let call_scoped = tracked.iter().all(|spill| spill.call_scoped);
            let result_escapes = if call_scoped {
                self.call_scoped_spill_result_escapes(dest_ty)
            } else {
                self.raw_scalar_spill_result_escapes(dest_ty)
            };
            let holders: Vec<&str> = [
                (result_escapes, "type"),
                (verdict.returned, "returned"),
                (verdict.leaked, "leaked"),
                (!scope_group && verdict.uninspectable, "opaque"),
            ]
            .into_iter()
            .filter_map(|(holds, holder)| holds.then_some(holder))
            .collect();
            if !holders.is_empty() {
                return Err(LowerError::Unsupported(format!(
                    "bb{mir_bb}: raw scalar spill address would escape through the call result ({})",
                    holders.join(", ")
                )));
            }
        }
        let bb_id = self.emit_bb(mir_bb);
        let mut reloads = Vec::new();
        let mut replacements = Vec::new();
        for group in groups {
            if self.group_place_is_cell(&group) {
                let ptr = if let Some(local) = group
                    .place
                    .as_ref()
                    .and_then(|place| self.cell_local_of_address_place(place))
                {
                    self.defined_local(mir_bb, local)?
                } else {
                    group.word.clone()
                };
                for index in group.indices {
                    replacements.push((index, ptr.clone()));
                }
                continue;
            }
            if let Some(slot) = self.function_scope_cell_for(&group).map(|cell| cell.slot) {
                let Some(ptr) = self
                    .local_var
                    .get(slot)
                    .and_then(|bound| bound.as_ref())
                    .and_then(|value| value.one().ok())
                else {
                    return Err(LowerError::Unsupported(format!(
                        "bb{mir_bb}: function-scope raw cell is unbound"
                    )));
                };
                let word = self.raw_cell_copy_in_word(bb_id, group.word, group.place.as_ref());
                emit_raw_cell_store(
                    &mut self.graph,
                    bb_id,
                    ptr.clone(),
                    word,
                    group.item_ty.clone(),
                    group.itemsize,
                    group.is_item_signed,
                );
                for index in group.indices {
                    replacements.push((index, ptr.clone()));
                }
                reloads.push(RawScalarReload {
                    ptr,
                    copy_out: group.copy_out,
                    free: false,
                    place: group.place,
                    item_ty: group.item_ty,
                    itemsize: group.itemsize,
                    is_item_signed: group.is_item_signed,
                });
                continue;
            }
            let ptr = emit_raw_cell_malloc(&mut self.graph, bb_id, group.itemsize);
            let word = self.raw_cell_copy_in_word(bb_id, group.word, group.place.as_ref());
            emit_raw_cell_store(
                &mut self.graph,
                bb_id,
                ptr.clone(),
                word,
                group.item_ty.clone(),
                group.itemsize,
                group.is_item_signed,
            );
            for index in group.indices {
                replacements.push((index, ptr.clone()));
            }
            reloads.push(RawScalarReload {
                ptr,
                copy_out: group.copy_out,
                free: true,
                place: group.place,
                item_ty: group.item_ty,
                itemsize: group.itemsize,
                is_item_signed: group.is_item_signed,
            });
        }
        let OpKind::Call { args, .. } = op_kind else {
            return Ok(reloads);
        };
        for (index, ptr) in replacements {
            args[index] = LinkArg::Value(ptr);
        }
        Ok(reloads)
    }

    /// The spill is freed on this block. The call result is that address
    /// when a raw pointer or a reference occurs anywhere the caller
    /// receives it: the result itself, an `Option` or `Result` payload,
    /// a tuple or array element, a struct or enum field, or an opaque
    /// body. `identity(&x) -> *const i64` would then deref a freed
    /// allocation. A status word (`hash_out` returns `i64`) is not this
    /// address, at any nesting depth. A type already queued is not walked
    /// again; its first visit already queued every payload.
    ///
    /// `dont_look_inside_return_token` projects `Result<T, E>` through
    /// `T` when `E` is the error carrier. That `Err` rides
    /// `BH_LAST_EXC_VALUE` and is not the call result.
    /// [`tyref_is_zero_sized`] is a body that stores nothing, so its
    /// generic arguments are not this address. A field's `TypeVar` is
    /// replaced through the types nested inside that field.
    /// `PhantomData<T>` has no such field. A `TypeVar` with no argument
    /// stays unclassified. A `TypeVar` inside a generic argument is the
    /// caller's variable and stays unknown. A callee that casts this
    /// address into its return slot returns the same bits as an
    /// integer, and so does a callee with no body, a call whose callee
    /// returns those bits, a store of those bits through a pointer, a
    /// store into a global, a reload through a reference to the pointer
    /// (`q = &p; *q`), and a drop whose glue can publish them. `*p`
    /// loads the pointee. `*q` loads a value selected by the address
    /// when `q` was computed from it. `*p = clean` writes that pointee
    /// when `p` is still the spill pointer. `q = &p; *q = clean`
    /// overwrites that local. A store through a pointer computed from
    /// the address escapes. A callee that returns `p == null` leaves
    /// that condition for the caller's switch.
    /// A comparison of the spill pointer with a null constant, returned
    /// as a status, stays a status. A copy, `&*p`, and a cast whose
    /// destination holds every address bit still name that pointer.
    /// `(p as usize) & MASK == 0` reads its low bits, and `p as usize as
    /// u8` keeps only that byte, so neither comparison does. A comparison with any other value does
    /// not either: the spill address is not the pointer that value still
    /// names. A discriminant of a place that carries the address reads
    /// those bits back: `((p as usize >> k) & 3) as u8` is a four-variant
    /// tag. A discriminant of a comparison stays that comparison.
    /// `Len` of a fixed array is that array's const generic. `Len` of
    /// a slice is the length recorded for the slice
    /// (`rvalue_length_metadata`), so the payload's address stays out
    /// of the length. A slice with no recorded length stays unlowered.
    /// Two or more comparisons in one aggregate can encode the address.
    /// A switch or an
    /// assertion on `p == null` takes the same edge after the spill
    /// moves. `p < 0` does not. Arithmetic that consumes a comparison,
    /// a store of it through a pointer or into a global, and an `Index`
    /// on that store can
    /// rebuild the address. An `Index` offset carries the comparison
    /// onto the selected element too. Separate field or constant-index
    /// stores of those comparisons add up on the place. A store through
    /// an index that is not a constant counts as many slots. Drop glue
    /// receives that count with the pointer. A call result written
    /// through a pointer or into a global publishes that address at any
    /// depth. A whole-local assignment replaces the address that local
    /// held. A field of an aggregate keeps only that field's address.
    /// A field of that field keeps only that leaf.
    /// A copy or move of that aggregate keeps those fields.
    /// A field of a union carries every field's address. An indirect
    /// call through a tainted function pointer leaves the call unlowered.
    /// A statement, rvalue, or place this walk cannot classify does too.
    /// `Nop` does not carry the address. `SetDiscriminant` does not
    /// when its place is independent of the address. `NullaryOp`
    /// names a type.
    /// Kind `'r'` (`lltype.GCREF` / `Ptr(GcStruct)` / a niche
    /// `Option<P>` of that kind) cannot hold a
    /// `rffi.scoped_alloc` / `lltype.malloc(flavor='raw')` address, even
    /// when the layout is `*mut T`. A primitive `*mut u64` is not that
    /// kind.
    /// Residual `&T` can only publish the cell as the call result when
    /// that result is a pointer to a copy scalar. Any other reference
    /// (`&str`, a GC object) is a different word. An unclassified
    /// payload is not that pointer: the callee cannot name the cell
    /// without a scalar-pointer return type.
    fn call_scoped_spill_result_escapes(&self, ty: &TyRef) -> bool {
        let mut pending = vec![clone_tyref(ty)];
        let mut seen = Vec::new();
        while let Some(ty) = pending.pop() {
            let key = spill_ty_identity(&ty);
            if seen.iter().any(|seen| seen == &key) {
                continue;
            }
            seen.push(key);
            if self.tyref_is_nullable_gcref(&ty) {
                continue;
            }
            if raw_scalar_address_value_type(&ty, self.llbc).is_some()
                || tyref_is_ref_of_primitive(&ty, self.llbc)
            {
                return true;
            }
            match spill_address_payloads(&ty, self.llbc, self.static_addrs.error_carrier) {
                SpillPayloads::Unclassified => {}
                SpillPayloads::Types(types) => pending.extend(types),
            }
        }
        false
    }

    pub(in crate::front::mir) fn raw_scalar_spill_result_escapes(&self, ty: &TyRef) -> bool {
        let mut pending = vec![clone_tyref(ty)];
        let mut seen = Vec::new();
        while let Some(ty) = pending.pop() {
            let key = spill_ty_identity(&ty);
            if seen.iter().any(|seen| seen == &key) {
                continue;
            }
            seen.push(key);
            if self.tyref_is_nullable_gcref(&ty) {
                continue;
            }
            if tyref_is_raw_pointer(&ty, self.llbc) {
                // A thin scalar raw pointer (`*mut i64`) and a raw
                // byte pointer (`rffi.CCHARP`) can be the relocated
                // slot (`rffi.scoped_alloc` of Signed; `history.py`
                // `getkind` of a raw `Ptr` is `'int'`). A GC pointer
                // (`*mut PyObject`, `llmemory.GCREF`) is not this slot.
                if raw_scalar_address_value_type(&ty, self.llbc).is_some() {
                    return true;
                }
                continue;
            }
            if output_type_is_ref(&ty, self.llbc) {
                return true;
            }
            match spill_address_payloads(&ty, self.llbc, self.static_addrs.error_carrier) {
                SpillPayloads::Unclassified => return true,
                SpillPayloads::Types(types) => pending.extend(types),
            }
        }
        false
    }

    /// A raw parameter that is not a spill still names an address.
    /// When that address is the spilled place, pass the spill pointer:
    /// `*p = 1; return *q` stays one word. An address-sized integer
    /// whose [`pointer_place_of_local`] names that place is the same
    /// pointer (`type_holds_full_address`): `q = &mut x as *mut i64 as
    /// usize` is passed the spill pointer, and that integer does not
    /// copy the pointee back. A `&T` / `&mut T` (a Charon `Ref`, not a
    /// raw pointer) is judged like a raw pointer by its pointee, never
    /// as an address-sized integer: a reference to a non-scalar cannot
    /// name the `&prim` spill through its declared type. A field
    /// projection is that integer when its stored operand names a
    /// place (`constant_field_path`, `spill_address_source`). An
    /// integer literal (`const_expr_literal`) stays the caller's
    /// value. The pointee word itself (`hash` beside `&mut keyhash`)
    /// and a plain integer that was never a pointer (`hash_known`)
    /// stay the caller's value: they hold the scalar, not its address.
    /// A raw pointer whose declared type is not a thin scalar address
    /// (`*mut PyObject`) cannot be `q` for this word. A `*mut i64`
    /// with no referent still leaves the call unlowered, and so does a
    /// call result, arithmetic, or `pair.0` whose operand is not a
    /// single place. A pointer or integer that covers the spilled
    /// place leaves the call unlowered. Only a thin scalar pointer
    /// shares the copy-out. A pointer or that integer packed into a
    /// tuple, struct, enum, or array is still the caller's place
    /// (`local_hides_spill_alias`): the aggregate is not rewritten, so
    /// the call stays unlowered. A field that names another place
    /// stays, and so does a tuple of integer literals. A tuple of
    /// address-sized integers this walk cannot trace stays unlowered.
    /// A projected store is part of the same value. An aggregate whose
    /// type can hold a pointer and whose operands this walk cannot see
    /// stays unlowered. A pointer to such an aggregate is the same
    /// check on the pointee.
    ///
    /// A spill of a function-local primitive is `rffi.scoped_alloc` /
    /// `lltype.malloc(flavor='raw')`: one cell for the storage scope.
    /// A sibling address-sized integer or raw pointer with
    /// [`SpillAddressSource::Unknown`], a constant, or a by-value copy
    /// of the local cannot name that cell and is passed as itself. A
    /// parameter is caller storage. An extra in-scope address of the
    /// same local is still that cell.
    pub(in crate::front::mir) fn attach_aliasing_raw_arguments(
        &self,
        fun_id: u64,
        groups: &mut [RawScalarAddressGroup],
        arg_locals: &[Option<usize>],
        arg_operands: &[Operand],
        mir_bb: usize,
    ) -> Result<Vec<usize>, LowerError> {
        let Some(fd) = self.llbc.fn_by_id(fun_id) else {
            return Ok(Vec::new());
        };
        let fresh_cell = groups.iter().all(|group| {
            self.group_place_is_cell(group) || self.spill_group_is_fresh_cell(group, arg_locals)
        });
        let mut attached = Vec::new();
        for (index, declared) in fd.signature.inputs.iter().enumerate() {
            if groups.iter().any(|group| group.indices.contains(&index)) {
                continue;
            }
            let raw = tyref_is_raw_pointer(declared, self.llbc);
            // A Charon `Ref` (`&T` / `&mut T`) is judged by its pointee
            // like a raw pointer, not as an address-sized integer.
            let is_ref = !raw && tyref_peel_one_ref_node(declared, self.llbc).is_some();
            // `usize` / `u64` can be the spilled address with the pointer
            // bits still intact. A narrower integer cannot name it.
            let address_int = !raw && !is_ref && type_holds_full_address(declared, self.llbc);
            let arg_local = arg_locals.get(index).copied().flatten();
            let op = arg_operands.get(index);
            // `rffi.scoped_alloc`: a by-value copy of the fresh cell is
            // the word, not a pointer-as-integer to the local.
            if fresh_cell
                && !raw
                && let Some(Operand::Copy(place) | Operand::Move(place)) = op
                && groups.iter().any(|group| {
                    group
                        .place
                        .as_ref()
                        .is_some_and(|group_place| places_alias(group_place, place))
                })
            {
                continue;
            }
            if !raw && !address_int {
                let hides = match arg_local {
                    Some(local) => self.local_hides_spill_alias(local, groups, 0),
                    None => self.raw_scalar_spill_result_escapes(declared),
                };
                if hides {
                    return Err(self.unspilled_raw_argument(mir_bb));
                }
                continue;
            }
            let Some(op) = op else {
                return Err(self.unspilled_raw_argument(mir_bb));
            };
            // A literal is not the spilled address. A place this walk
            // cannot name (`pair.0`, a parameter, a call result) stays
            // unlowered unless the spill is a fresh cell, in which case
            // that operand cannot name the cell. `spill_address_source`
            // follows a field when its stored operand names one place.
            let place = match self.spill_address_source(op, 0) {
                SpillAddressSource::Constant if !raw && !is_ref => continue,
                SpillAddressSource::Place(place) => place,
                // A copy of the digest (`keyhash: i64`) is address-sized
                // but is the word, not a pointer to the spilled place.
                SpillAddressSource::Unknown if !raw && self.operand_is_primitive_use_copy(op) => {
                    continue;
                }
                // `*mut PyObject` cannot name this primitive spill cell.
                // A `*mut i64` parameter with no referent still might.
                SpillAddressSource::Unknown
                    if raw && raw_scalar_address_value_type(declared, self.llbc).is_none() =>
                {
                    continue;
                }
                SpillAddressSource::Constant | SpillAddressSource::Unknown => {
                    if fresh_cell {
                        continue;
                    }
                    return Err(self.unspilled_raw_argument(mir_bb));
                }
            };
            let mut exact = None;
            let mut covered = false;
            for (group_index, group) in groups.iter().enumerate() {
                let Some(group_place) = group.place.as_ref() else {
                    covered = true;
                    continue;
                };
                if places_alias(group_place, &place) {
                    if exact.is_some() {
                        covered = true;
                    }
                    exact = Some(group_index);
                } else if place_extends(group_place, &place) || place_extends(&place, group_place) {
                    covered = true;
                }
            }
            if covered {
                return Err(self.unspilled_raw_argument(mir_bb));
            }
            let Some(group_index) = exact else {
                // `q = &pair` names `pair`, not the spilled word. A field
                // of `pair` can still be that word. A sibling pointer
                // cannot name a function-local primitive cell
                // (`spill_group_is_fresh_cell`).
                if !fresh_cell && self.place_payload_hides_spill_alias(&place, groups, 0) {
                    return Err(self.unspilled_raw_argument(mir_bb));
                }
                continue;
            };
            if raw {
                // A slice or a GC pointer carries more than this word.
                // A raw byte pointer (`rffi.CCHARP`) is the int-kinded
                // address (`history.py` `getkind`).
                if raw_scalar_address_value_type(declared, self.llbc).is_none() {
                    return Err(self.unspilled_raw_argument(mir_bb));
                }
                if raw_ptr_kind_is_mut(declared, self.llbc) {
                    groups[group_index].copy_out = true;
                }
            }
            groups[group_index].indices.push(index);
            attached.push(index);
        }
        Ok(attached)
    }

    pub(in crate::front::mir) fn unspilled_raw_argument(&self, mir_bb: usize) -> LowerError {
        LowerError::Unsupported(format!(
            "bb{mir_bb}: raw scalar spill address would escape through an unspilled raw argument"
        ))
    }

    /// `rffi.scoped_alloc` / `lltype.malloc(flavor='raw')` is a function-local
    /// cell. A parameter is caller storage. A field or unresolved place is
    /// not a fresh cell. An extra in-scope address of the same local is
    /// still that cell.
    fn spill_group_is_fresh_cell(
        &self,
        group: &RawScalarAddressGroup,
        _arg_locals: &[Option<usize>],
    ) -> bool {
        let Some(place) = group.place.as_ref() else {
            return false;
        };
        let PlaceKind::Local(id) = place.kind else {
            return false;
        };
        let id = id as usize;
        id > self.arg_count
            && (self.local_decl_is_primitive(id) || self.local_decl_is_residual_scalar_word(id))
    }

    /// `pair = (q,)` with `q` naming the spilled place. The aggregate
    /// still holds the caller's address, so the call cannot be spilled.
    /// A field that names another place does not. An integer literal
    /// does not (`const_expr_literal`). An address-sized integer this
    /// walk cannot trace does (`spill_address_source`): a parameter, a
    /// call result, or `pair.0` with no single stored place. Depth
    /// above 8 is the same bound as [`pointer_place_of_local`].
    pub(in crate::front::mir) fn local_hides_spill_alias(
        &self,
        local: usize,
        groups: &[RawScalarAddressGroup],
        depth: u8,
    ) -> bool {
        let Some(ty) = self.mir_local_ty(local) else {
            return true;
        };
        // A GC reference is kind `'ref'` (`history.py` `getkind` on
        // `llmemory.GCREF`), never a raw scalar's address, so it cannot
        // carry the spilled cell; `raw_scalar_spill_result_escapes` makes
        // the same exemption.
        if self.tyref_is_nullable_gcref(&ty) {
            return false;
        }
        if depth > 8 {
            return self.raw_scalar_spill_result_escapes(&ty);
        }
        if self.projected_store_hides_spill_alias(local, groups, depth + 1) {
            return true;
        }
        if self.local_is_call_dest(local) && self.raw_scalar_spill_result_escapes(&ty) {
            return true;
        }
        let mut saw = false;
        for (bb_idx, block) in self.body.body().iter().enumerate() {
            if !self.forward_reached[bb_idx] {
                continue;
            }
            for stmt in &block.statements {
                let Ok(StmtKind::Assign(dest, rvalue)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                let PlaceKind::Local(id) = dest.kind else {
                    continue;
                };
                if id as usize != local {
                    continue;
                }
                saw = true;
                if self.rvalue_hides_spill_alias(rvalue, &ty, groups, depth + 1) {
                    return true;
                }
            }
        }
        if !saw {
            return self.raw_scalar_spill_result_escapes(&ty);
        }
        false
    }

    pub(in crate::front::mir) fn mir_local_ty(&self, local: usize) -> Option<TyRef> {
        self.body
            .locals
            .locals
            .iter()
            .find(|decl| decl.index as usize == local)
            .map(|decl| clone_tyref(&decl.ty))
    }

    fn call_dests(&self) -> &CallDestLocals {
        self.call_dest_locals.get_or_init(|| {
            let mut dests = bit_set::BitSet::new();
            let mut unique: Vec<Option<(RegularCall, Vec<Operand>)>> = Vec::new();
            for (bb_idx, block) in self.body.body().iter().enumerate() {
                if !self.forward_reached[bb_idx] {
                    continue;
                }
                if let Ok(TermKind::Call { call, .. }) = block.term_ref(self.llbc)
                    && let PlaceKind::Local(id) = call.dest.kind
                {
                    let local = id as usize;
                    if dests.contains(local) {
                        if local < unique.len() {
                            unique[local] = None;
                        }
                    } else if let CallFunc::Regular(reg) = &call.func {
                        if unique.len() <= local {
                            unique.resize_with(local + 1, || None);
                        }
                        unique[local] = Some((reg.clone(), call.args.clone()));
                    }
                    dests.insert(local);
                }
            }
            CallDestLocals { dests, unique }
        })
    }

    fn local_is_call_dest(&self, local: usize) -> bool {
        self.call_dests().dests.contains(local)
    }

    /// Single argument of a unique `is_ptr_identity_cast` that writes
    /// `local`. Every other call destination stays unnamed.
    fn ptr_identity_cast_operand(&self, local: usize) -> Option<Operand> {
        let (reg, args) = self.call_dests().unique.get(local)?.as_ref()?;
        if args.len() == 1 && self.is_ptr_identity_cast(reg) {
            Some(args[0].clone())
        } else {
            None
        }
    }

    /// `pair.0 = q` after `pair` was built. The field write is the value
    /// the call passes.
    pub(in crate::front::mir) fn projected_store_hides_spill_alias(
        &self,
        local: usize,
        groups: &[RawScalarAddressGroup],
        depth: u8,
    ) -> bool {
        for (bb_idx, block) in self.body.body().iter().enumerate() {
            if !self.forward_reached[bb_idx] {
                continue;
            }
            for stmt in &block.statements {
                let Ok(StmtKind::Assign(dest, rvalue)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                if !matches!(dest.kind, PlaceKind::Projection(..)) {
                    continue;
                }
                if place_root_local(dest) != Some(local) {
                    continue;
                }
                let field_ty = clone_tyref(&dest.ty);
                if self.rvalue_hides_spill_alias(rvalue, &field_ty, groups, depth) {
                    return true;
                }
            }
        }
        false
    }

    pub(in crate::front::mir) fn rvalue_hides_spill_alias(
        &self,
        rvalue: &Rvalue,
        result_ty: &TyRef,
        groups: &[RawScalarAddressGroup],
        depth: u8,
    ) -> bool {
        match rvalue {
            Rvalue::Aggregate(_, operands) => operands
                .iter()
                .any(|op| self.operand_hides_spill_alias(op, groups, depth)),
            Rvalue::Repeat { operand, .. } => {
                self.operand_hides_spill_alias(operand, groups, depth)
            }
            Rvalue::Use(operand, _) => self.operand_hides_spill_alias(operand, groups, depth),
            Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
                self.referenced_place_hides_spill_alias(place, groups, depth)
            }
            Rvalue::Cast(kind, operand, target_ty)
                if cast_preserves_spill_address(kind, Some(target_ty), self.llbc) =>
            {
                self.operand_hides_spill_alias(operand, groups, depth)
            }
            Rvalue::UnaryOp(op, operand)
                if unary_op_is_cast(op)
                    && cast_preserves_spill_address(op, Some(result_ty), self.llbc) =>
            {
                self.operand_hides_spill_alias(operand, groups, depth)
            }
            _ => self.raw_scalar_spill_result_escapes(result_ty),
        }
    }

    pub(in crate::front::mir) fn operand_hides_spill_alias(
        &self,
        op: &Operand,
        groups: &[RawScalarAddressGroup],
        depth: u8,
    ) -> bool {
        let place = match op {
            Operand::Const(_) => return false,
            Operand::Copy(place) | Operand::Move(place) => place,
        };
        let raw = tyref_is_raw_pointer(&place.ty, self.llbc);
        let address_int = !raw && type_holds_full_address(&place.ty, self.llbc);
        if raw || address_int {
            match self.spill_address_source(op, depth) {
                SpillAddressSource::Constant => return false,
                SpillAddressSource::Unknown => return true,
                SpillAddressSource::Place(named) => {
                    if spill_place_aliases(&named, groups) {
                        return true;
                    }
                    return self.place_payload_hides_spill_alias(&named, groups, depth);
                }
            }
        }
        match &place.kind {
            PlaceKind::Local(id) => self.local_hides_spill_alias(*id as usize, groups, depth),
            _ => self.raw_scalar_spill_result_escapes(&place.ty),
        }
    }

    /// Place named by an address-sized integer, a raw pointer, or a
    /// `&T` / `&mut T` operand. A reference is judged by its pointee
    /// like a raw pointer: a `&T` to a non-scalar cannot name the
    /// `&prim` spill through its declared type. A literal is
    /// [`SpillAddressSource::Constant`]. A field is the place stored in
    /// that field (`constant_field_path`). Depth above 8 is the same
    /// bound as [`pointer_place_of_local`].
    pub(in crate::front::mir) fn spill_address_source(
        &self,
        op: &Operand,
        depth: u8,
    ) -> SpillAddressSource {
        if depth > 8 {
            return SpillAddressSource::Unknown;
        }
        match op {
            Operand::Const(value) => {
                if self.const_is_integer_literal(value) || self.const_is_trait_const(value) {
                    SpillAddressSource::Constant
                } else {
                    SpillAddressSource::Unknown
                }
            }
            Operand::Copy(place) | Operand::Move(place) => self.place_address_source(place, depth),
        }
    }

    pub(in crate::front::mir) fn const_is_integer_literal(
        &self,
        value: &serde_json::Value,
    ) -> bool {
        self.llbc
            .const_expr_literal(value)
            .is_some_and(|literal| literal.get("Scalar").is_some())
    }

    /// A `TraitConst` is a type-level value (`T::SIZE`), not the address
    /// of a spilled local. The selected impl's literal is folded later
    /// (`resolved_trait_const_op`); an unresolved `Clause` is the same
    /// bits for this walk.
    fn const_is_trait_const(&self, value: &serde_json::Value) -> bool {
        self.llbc
            .const_expr_kind(value)
            .and_then(|kind| kind.as_object().map(|obj| obj.contains_key("TraitConst")))
            .unwrap_or(false)
    }

    pub(in crate::front::mir) fn place_address_source(
        &self,
        place: &Place,
        depth: u8,
    ) -> SpillAddressSource {
        if depth > 8 {
            return SpillAddressSource::Unknown;
        }
        match &place.kind {
            PlaceKind::Local(id) => {
                let local = *id as usize;
                if self.local_has_projected_store(local) {
                    return SpillAddressSource::Unknown;
                }
                if self.local_is_call_dest(local) {
                    // A pointer cast is the same address (`lltype.cast_pointer`,
                    // `rffi.cast`). The dest names the place its operand names.
                    if let Some(arg) = self.ptr_identity_cast_operand(local) {
                        return self.spill_address_source(&arg, depth + 1);
                    }
                    return SpillAddressSource::Unknown;
                }
                if let Some(named) = self.pointer_place_of_local(local, 0) {
                    return self.named_place(named);
                }
                self.local_address_source(local, depth + 1)
            }
            PlaceKind::Projection(_, _) => {
                let Some((root, path)) = constant_field_path(place, self.llbc) else {
                    return SpillAddressSource::Unknown;
                };
                if path.is_empty() {
                    return self.local_address_source(root as usize, depth + 1);
                }
                self.field_address_source(root as usize, &path, depth + 1)
            }
            PlaceKind::Global { .. } | PlaceKind::Unknown => SpillAddressSource::Unknown,
        }
    }

    pub(in crate::front::mir) fn named_place(&self, place: Place) -> SpillAddressSource {
        SpillAddressSource::Place(self.concrete_borrow_place(place))
    }

    /// Whole-local assigns of `local`. A call result and a projected
    /// store are not a single place.
    pub(in crate::front::mir) fn local_address_source(
        &self,
        local: usize,
        depth: u8,
    ) -> SpillAddressSource {
        if depth > 8 || self.local_is_call_dest(local) || self.local_has_projected_store(local) {
            return SpillAddressSource::Unknown;
        }
        let mut found = None;
        let mut saw = false;
        for (bb_idx, block) in self.body.body().iter().enumerate() {
            if !self.forward_reached[bb_idx] {
                continue;
            }
            for stmt in &block.statements {
                let Ok(StmtKind::Assign(dest, rvalue)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                let PlaceKind::Local(id) = dest.kind else {
                    continue;
                };
                if id as usize != local {
                    continue;
                }
                saw = true;
                found = merge_address_source(
                    found,
                    self.rvalue_address_source(rvalue, depth + 1, Some(&dest.ty)),
                );
                if matches!(found, Some(SpillAddressSource::Unknown)) {
                    return SpillAddressSource::Unknown;
                }
            }
        }
        if !saw {
            return SpillAddressSource::Unknown;
        }
        found.unwrap_or(SpillAddressSource::Unknown)
    }

    pub(in crate::front::mir) fn local_has_projected_store(&self, local: usize) -> bool {
        self.projected_store_roots
            .get_or_init(|| {
                compute_projected_store_roots(self.llbc, self.body, &self.forward_reached)
            })
            .contains(local)
    }

    /// Operand stored at `path` inside `root`. A call that writes `root`
    /// hides every field: the statement assigns are not ordered against
    /// that call. A store of a child of `path` hides the field too.
    pub(in crate::front::mir) fn field_address_source(
        &self,
        root: usize,
        path: &[usize],
        depth: u8,
    ) -> SpillAddressSource {
        if depth > 8 {
            return SpillAddressSource::Unknown;
        }
        if path.is_empty() {
            return self.local_address_source(root, depth);
        }
        if self.local_is_call_dest(root) {
            return SpillAddressSource::Unknown;
        }
        let mut found = None;
        for (bb_idx, block) in self.body.body().iter().enumerate() {
            if !self.forward_reached[bb_idx] {
                continue;
            }
            for stmt in &block.statements {
                let Ok(StmtKind::Assign(dest, rvalue)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                if let PlaceKind::Local(id) = dest.kind {
                    if id as usize != root {
                        continue;
                    }
                    found = merge_address_source(
                        found,
                        self.rvalue_field_source(rvalue, path, depth + 1, Some(&dest.ty)),
                    );
                    if matches!(found, Some(SpillAddressSource::Unknown)) {
                        return SpillAddressSource::Unknown;
                    }
                    continue;
                }
                if place_root_local(dest) != Some(root) {
                    continue;
                }
                let Some((stored_root, stored_path)) = constant_field_path(dest, self.llbc) else {
                    return SpillAddressSource::Unknown;
                };
                if stored_root as usize != root {
                    continue;
                }
                let stored_path = stored_path.as_slice();
                let next = if stored_path == path {
                    self.rvalue_address_source(rvalue, depth + 1, Some(&dest.ty))
                } else if path.starts_with(stored_path) {
                    self.rvalue_field_source(
                        rvalue,
                        &path[stored_path.len()..],
                        depth + 1,
                        Some(&dest.ty),
                    )
                } else if stored_path.starts_with(path) {
                    return SpillAddressSource::Unknown;
                } else {
                    continue;
                };
                found = merge_address_source(found, next);
                if matches!(found, Some(SpillAddressSource::Unknown)) {
                    return SpillAddressSource::Unknown;
                }
            }
        }
        found.unwrap_or(SpillAddressSource::Unknown)
    }

    pub(in crate::front::mir) fn rvalue_address_source(
        &self,
        rvalue: &Rvalue,
        depth: u8,
        dest_ty: Option<&TyRef>,
    ) -> SpillAddressSource {
        if depth > 8 {
            return SpillAddressSource::Unknown;
        }
        match rvalue {
            Rvalue::Use(op, _) => self.spill_address_source(op, depth + 1),
            Rvalue::Cast(kind, op, target_ty)
                if cast_preserves_spill_address(kind, Some(target_ty), self.llbc) =>
            {
                self.spill_address_source(op, depth + 1)
            }
            Rvalue::UnaryOp(op, operand)
                if unary_op_is_cast(op) && cast_preserves_spill_address(op, dest_ty, self.llbc) =>
            {
                self.spill_address_source(operand, depth + 1)
            }
            Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
                self.named_place(place.clone())
            }
            _ => SpillAddressSource::Unknown,
        }
    }

    pub(in crate::front::mir) fn rvalue_field_source(
        &self,
        rvalue: &Rvalue,
        path: &[usize],
        depth: u8,
        dest_ty: Option<&TyRef>,
    ) -> SpillAddressSource {
        if depth > 8 {
            return SpillAddressSource::Unknown;
        }
        if path.is_empty() {
            return self.rvalue_address_source(rvalue, depth, dest_ty);
        }
        match rvalue {
            Rvalue::Aggregate(_, operands) => {
                let Some(op) = operands.get(path[0]) else {
                    return SpillAddressSource::Unknown;
                };
                self.operand_field_source(op, &path[1..], depth + 1)
            }
            Rvalue::Repeat { operand, .. } => {
                self.operand_field_source(operand, &path[1..], depth + 1)
            }
            Rvalue::Use(op, _) => self.operand_field_source(op, path, depth + 1),
            Rvalue::Cast(kind, op, target_ty)
                if cast_preserves_spill_address(kind, Some(target_ty), self.llbc) =>
            {
                self.operand_field_source(op, path, depth + 1)
            }
            Rvalue::UnaryOp(op, operand)
                if unary_op_is_cast(op) && cast_preserves_spill_address(op, dest_ty, self.llbc) =>
            {
                self.operand_field_source(operand, path, depth + 1)
            }
            _ => SpillAddressSource::Unknown,
        }
    }

    pub(in crate::front::mir) fn operand_field_source(
        &self,
        op: &Operand,
        path: &[usize],
        depth: u8,
    ) -> SpillAddressSource {
        if depth > 8 {
            return SpillAddressSource::Unknown;
        }
        if path.is_empty() {
            return self.spill_address_source(op, depth);
        }
        let place = match op {
            Operand::Copy(place) | Operand::Move(place) => place,
            Operand::Const(_) => return SpillAddressSource::Unknown,
        };
        let Some((root, mut place_path)) = constant_field_path(place, self.llbc) else {
            return SpillAddressSource::Unknown;
        };
        place_path.extend_from_slice(path);
        self.field_address_source(root as usize, &place_path, depth + 1)
    }

    /// `q = &raw mut x` names `x`. `x` aliasing a spill is the packed
    /// alias. The pointee can itself hold another such pointer.
    pub(in crate::front::mir) fn referenced_place_hides_spill_alias(
        &self,
        place: &Place,
        groups: &[RawScalarAddressGroup],
        depth: u8,
    ) -> bool {
        if spill_place_aliases(place, groups) {
            return true;
        }
        self.place_payload_hides_spill_alias(place, groups, depth)
    }

    pub(in crate::front::mir) fn place_payload_hides_spill_alias(
        &self,
        place: &Place,
        groups: &[RawScalarAddressGroup],
        depth: u8,
    ) -> bool {
        match &place.kind {
            PlaceKind::Local(id) => {
                let local = *id as usize;
                // A whole local that is one pointer or scalar word is the
                // named slot (`&mut rooted_class`). It does not pack the
                // spilled field the way `pair` does in `q = &pair`.
                if let Some(ty) = self.mir_local_ty(local)
                    && (tyref_is_raw_pointer(&ty, self.llbc)
                        || tyref_is_primitive_scalar(&ty, self.llbc))
                {
                    return self.projected_store_hides_spill_alias(local, groups, depth + 1);
                }
                self.local_hides_spill_alias(local, groups, depth)
            }
            _ => self.raw_scalar_spill_result_escapes(&place.ty),
        }
    }

    /// Place a raw or borrowed local names, following one cast or copy.
    /// `None` when the local is a parameter, was assigned twice, or the
    /// assignment is not an address.
    pub(in crate::front::mir) fn pointer_place_of_local(
        &self,
        local: usize,
        depth: u8,
    ) -> Option<Place> {
        if depth > 8 {
            return None;
        }
        if let Some(place) = self.atomic_ref_place.get(&local) {
            return Some(self.concrete_borrow_place(clone_place(place)));
        }
        let mut found = None;
        for (bb_idx, block) in self.body.body().iter().enumerate() {
            if !self.forward_reached[bb_idx] {
                continue;
            }
            for stmt in &block.statements {
                let Ok(StmtKind::Assign(dest, rvalue)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                let PlaceKind::Local(index) = dest.kind else {
                    continue;
                };
                if index as usize != local {
                    continue;
                }
                let place = self.rvalue_pointer_place(rvalue, depth, Some(&dest.ty))?;
                if found.is_some() {
                    return None;
                }
                found = Some(place);
            }
        }
        found.map(|place| self.concrete_borrow_place(place))
    }

    pub(in crate::front::mir) fn rvalue_pointer_place(
        &self,
        rvalue: &Rvalue,
        depth: u8,
        dest_ty: Option<&TyRef>,
    ) -> Option<Place> {
        match rvalue {
            Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => Some(place.clone()),
            Rvalue::Use(op, _) => self.operand_pointer_place(op, depth),
            Rvalue::Cast(kind, op, target_ty)
                if cast_preserves_spill_address(kind, Some(target_ty), self.llbc) =>
            {
                self.operand_pointer_place(op, depth)
            }
            Rvalue::UnaryOp(op, operand)
                if unary_op_is_cast(op) && cast_preserves_spill_address(op, dest_ty, self.llbc) =>
            {
                self.operand_pointer_place(operand, depth)
            }
            _ => None,
        }
    }

    pub(in crate::front::mir) fn operand_pointer_place(
        &self,
        op: &Operand,
        depth: u8,
    ) -> Option<Place> {
        match op {
            Operand::Copy(place) | Operand::Move(place) => {
                let PlaceKind::Local(id) = place.kind else {
                    return None;
                };
                self.pointer_place_of_local(id as usize, depth + 1)
            }
            Operand::Const(_) => None,
        }
    }

    /// Place a borrow temporary names, after peeling `&mut *p`.
    /// `None` when that temporary is missing or was assigned more than once.
    /// A `Cast` / `UnaryOp` that preserves the address (`&mut x as *mut T`)
    /// is [`pointer_place_of_local`].
    pub(in crate::front::mir) fn resolved_borrow_place(
        &self,
        arg_local: Option<usize>,
    ) -> Option<Place> {
        let local = arg_local?;
        if let Some(place) = self.argument_borrow_place(local) {
            return Some(self.concrete_borrow_place(place));
        }
        self.pointer_place_of_local(local, 0)
    }

    /// `q` names a primitive local: `&raw mut x`, `&raw mut *(&mut x)`,
    /// or `&mut x as *mut T`. A parameter, a field, a call result, or
    /// `*p` of a pointer parameter does not.
    pub(in crate::front::mir) fn raw_ptr_arg_is_bare_primitive_local(
        &self,
        arg_local: Option<usize>,
    ) -> bool {
        let Some(place) = self.resolved_borrow_place(arg_local) else {
            return false;
        };
        matches!(
            place.kind,
            PlaceKind::Local(id) if self.local_decl_is_primitive(id as usize)
        )
    }

    pub(in crate::front::mir) fn emit_raw_scalar_word_load(
        &mut self,
        mir_bb: usize,
        reload: &RawScalarReload,
    ) -> Variable {
        let bb_id = self.emit_bb(mir_bb);
        let offset = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(offset.clone()),
            kind: OpKind::ConstInt(0),
        });
        mark_raw_scalar_cleanup_var(&offset);
        let loaded = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(loaded.clone()),
            kind: OpKind::RawLoad {
                base: reload.ptr.clone(),
                offset,
                item_ty: reload.item_ty.clone(),
                itemsize: reload.itemsize,
                is_item_signed: reload.is_item_signed,
            },
        });
        mark_raw_scalar_cleanup_var(&loaded);
        loaded
    }

    /// Read a mutable raw out-parameter back into the borrowed place,
    /// then free the spill. A field or element projection is written
    /// with `emit_projection_write`. A borrow temporary with more than
    /// one referent is not written back. A shared borrow or a `*const`
    /// parameter is not written back.
    ///
    /// Copy-out / free is a `finally` bundle (`rdtoa.strtod`,
    /// `FinallyBlock.handle`): `split_ops_after_raising` clones the
    /// tagged trailing ops onto every LastException successor.
    pub(in crate::front::mir) fn reload_raw_scalar_addresses(
        &mut self,
        mir_bb: usize,
        reloads: &[RawScalarReload],
    ) -> Result<(), LowerError> {
        for reload in reloads {
            if reload.copy_out
                && let Some(place) = reload.place.clone()
            {
                let ty = clone_tyref(&place.ty);
                match place.kind {
                    PlaceKind::Local(index) => {
                        let index = index as usize;
                        // A Charon primitive, or a residual one-word handle.
                        // Both are the residual copy-word the spill cell holds.
                        let writable = index < self.local_var.len()
                            && (self.local_decl_is_primitive(index)
                                || self.local_decl_is_residual_scalar_word(index)
                                || self.local_decl_is_thin_raw_pointer(index));
                        if !writable {
                            return Err(LowerError::Unsupported(format!(
                                "bb{mir_bb}: raw scalar out-parameter write-back is not a primitive local"
                            )));
                        }
                        let loaded = self.emit_raw_scalar_word_load(mir_bb, reload);
                        // A cell local's register is the cell address
                        // (`scoped_alloc`). Writing the payload back into
                        // that register would mix the GC handle with the
                        // raw pointer. The cell holds the word; `emit_cell_load`
                        // recasts a thin raw pointer on use.
                        if self.is_cell_local(index) {
                            self.emit_cell_store(mir_bb, index, loaded)?;
                        } else {
                            let bb_id = self.emit_bb(mir_bb);
                            let loaded = self.recast_raw_pointer_word_to_place(bb_id, loaded, &ty);
                            mark_raw_scalar_cleanup_var(&loaded);
                            let loaded = if self.thin_raw_pointer_place_lltype(&ty).is_none()
                                && self.local_is_ref_banked(index)
                            {
                                let recast = push_cast_int_to_ptr(&mut self.graph, bb_id, loaded);
                                mark_raw_scalar_cleanup_var(&recast);
                                recast
                            } else {
                                loaded
                            };
                            self.local_var[index] = Some(LocalValue::One(loaded));
                        }
                    }
                    PlaceKind::Projection(inner, elem) => {
                        let loaded = self.emit_raw_scalar_word_load(mir_bb, reload);
                        let bb_id = self.emit_bb(mir_bb);
                        let loaded = self.recast_raw_pointer_word_to_place(bb_id, loaded, &ty);
                        mark_raw_scalar_cleanup_var(&loaded);
                        self.emit_projection_write(
                            mir_bb,
                            *inner,
                            elem,
                            LinkArg::Value(loaded),
                            &ty,
                            None,
                        )?;
                    }
                    PlaceKind::Global { .. } | PlaceKind::Unknown => {
                        return Err(LowerError::Unsupported(format!(
                            "bb{mir_bb}: raw scalar out-parameter write-back is not a primitive local or a projection"
                        )));
                    }
                }
            }
            if !reload.free {
                continue;
            }
            let bb_id = self.emit_bb(mir_bb);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: None,
                kind: OpKind::RawFree {
                    ptr: reload.ptr.clone(),
                },
            });
        }
        Ok(())
    }

    pub(in crate::front::mir) fn argument_borrow_place(&self, local: usize) -> Option<Place> {
        self.argument_borrow_place_at(local, 0)
    }

    pub(in crate::front::mir) fn argument_borrow_place_at(
        &self,
        local: usize,
        depth: u8,
    ) -> Option<Place> {
        if depth > 8 {
            return None;
        }
        if let Some(place) = self.atomic_ref_place.get(&local) {
            return Some(self.peel_deref_borrow(clone_place(place), depth));
        }
        let mut found = None;
        for (bb_idx, block) in self.body.body().iter().enumerate() {
            if !self.forward_reached[bb_idx] {
                continue;
            }
            for stmt in &block.statements {
                let Ok(StmtKind::Assign(dest, rvalue)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                let PlaceKind::Local(index) = dest.kind else {
                    continue;
                };
                if index as usize != local {
                    continue;
                }
                let Some(place) = self.rvalue_borrow_origin(rvalue, depth) else {
                    continue;
                };
                let place = self.peel_deref_borrow(place, depth);
                if found.is_some() {
                    return None;
                }
                found = Some(place);
            }
        }
        found
    }

    /// Immediate referent of a borrow rvalue, a `PtrToPtr` of one, or a
    /// copy of a local that names one.
    pub(in crate::front::mir) fn rvalue_borrow_origin(
        &self,
        rvalue: &Rvalue,
        depth: u8,
    ) -> Option<Place> {
        if let Some(place) = borrowed_place_referent(rvalue) {
            return Some(place);
        }
        match rvalue {
            Rvalue::Use(op, _) => self.operand_borrow_origin(op, depth),
            Rvalue::Cast(kind, op, _) if cast_kind_is_ptr_to_ptr(kind) => {
                self.operand_borrow_origin(op, depth)
            }
            Rvalue::UnaryOp(op, operand) if unary_op_is_cast(op) && cast_kind_is_ptr_to_ptr(op) => {
                self.operand_borrow_origin(operand, depth)
            }
            _ => None,
        }
    }

    pub(in crate::front::mir) fn operand_borrow_origin(
        &self,
        op: &Operand,
        depth: u8,
    ) -> Option<Place> {
        match op {
            Operand::Copy(place) | Operand::Move(place) => {
                let PlaceKind::Local(id) = place.kind else {
                    return None;
                };
                self.argument_borrow_place_at(id as usize, depth + 1)
            }
            Operand::Const(_) => None,
        }
    }

    /// `&raw mut (*_t)` names `_t`'s borrowed place.
    pub(in crate::front::mir) fn peel_deref_borrow(&self, place: Place, depth: u8) -> Place {
        if depth >= 8 {
            return place;
        }
        let PlaceKind::Projection(inner, ProjectionElem::Atom(name)) = &place.kind else {
            return place;
        };
        if name != "Deref" {
            return place;
        }
        let PlaceKind::Local(id) = inner.kind else {
            return place;
        };
        match self.argument_borrow_place_at(id as usize, depth + 1) {
            Some(next) => next,
            None => place,
        }
    }

    /// Copy of a primitive local that is not a pointer and not a
    /// parameter. `keyhash` passed beside `&mut keyhash as *mut i64` is
    /// this word. An incoming `usize` parameter is not.
    pub(in crate::front::mir) fn operand_is_primitive_use_copy(&self, op: &Operand) -> bool {
        let place = match op {
            Operand::Copy(place) | Operand::Move(place) => place,
            Operand::Const(_) => return false,
        };
        let PlaceKind::Local(id) = place.kind else {
            return false;
        };
        self.local_is_primitive_use_copy(id as usize)
    }

    pub(in crate::front::mir) fn local_is_primitive_use_copy(&self, local: usize) -> bool {
        if local == 0 || local <= self.body.locals.arg_count as usize {
            return false;
        }
        if self.local_is_call_dest(local) {
            return false;
        }
        if self.pointer_place_of_local(local, 0).is_some() {
            return false;
        }
        let Some(ty) = self.mir_local_ty(local) else {
            return false;
        };
        if !tyref_is_primitive_scalar(&ty, self.llbc) {
            return false;
        }
        let mut saw = false;
        for (bb_idx, block) in self.body.body().iter().enumerate() {
            if !self.forward_reached[bb_idx] {
                continue;
            }
            for stmt in &block.statements {
                let Ok(StmtKind::Assign(dest, rvalue)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                let PlaceKind::Local(index) = dest.kind else {
                    continue;
                };
                if index as usize != local {
                    continue;
                }
                match rvalue {
                    Rvalue::Use(_, _) => saw = true,
                    _ => return false,
                }
            }
        }
        saw
    }
}

/// Payloads of `ty` the caller receives as this value.
///
/// [`SpillPayloads::Unclassified`] is a wrapper whose payload did not
/// parse, or an opaque body whose layout does not prove it stores
/// nothing, so the address may still be inside. An alias whose target
/// is not a type contributes no payload. `dont_look_inside_return_token`
/// projects `Result<T, E>` through `T` when `E` is the error carrier.
/// A generic argument is a payload when a field's type is that argument.
pub(in crate::front::mir) enum SpillPayloads {
    Types(Vec<TyRef>),
    Unclassified,
}

pub(in crate::front::mir) fn spill_ty_identity(ty: &TyRef) -> String {
    match ty {
        TyRef::Dedup { id } => format!("#{id}"),
        TyRef::Inline { value: (id, _) } => format!("*{id}"),
        TyRef::Other(value) => value.to_string(),
    }
}

pub(in crate::front::mir) fn spill_one_payload(slot: Option<&serde_json::Value>) -> SpillPayloads {
    match slot.and_then(|slot| serde_json::from_value(slot.clone()).ok()) {
        Some(ty) => SpillPayloads::Types(vec![ty]),
        None => SpillPayloads::Unclassified,
    }
}

pub(in crate::front::mir) fn spill_payloads_from_slots(
    slots: &[serde_json::Value],
) -> SpillPayloads {
    let mut types = Vec::with_capacity(slots.len());
    for slot in slots {
        let Ok(ty) = serde_json::from_value(slot.clone()) else {
            return SpillPayloads::Unclassified;
        };
        types.push(ty);
    }
    SpillPayloads::Types(types)
}

pub(in crate::front::mir) fn spill_address_payloads(
    ty: &TyRef,
    llbc: &Llbc,
    spec: crate::ErrorCarrierSpec<'_>,
) -> SpillPayloads {
    // A `TypeVar` whose argument was not substituted still names a
    // payload. `Option<T>` reaches that `T` after the `Option` peel.
    if tyref_is_type_var(ty, llbc) {
        return SpillPayloads::Unclassified;
    }
    // The carrier's `Err` is not the call result. A nested
    // `Result<T, Carrier>` is the same ABI for that `Err`.
    if crate::front::result_exc::tyref_lowers_as_result_exc(ty, llbc, spec) {
        return match crate::front::result_exc::tyref_result_ok(ty, llbc) {
            Some(ok) => SpillPayloads::Types(vec![ok]),
            None => SpillPayloads::Unclassified,
        };
    }
    if crate::front::result_exc::tyref_is_result(ty, llbc)
        && let Some(ok) = crate::front::result_exc::tyref_result_ok(ty, llbc)
        && let Some(err) = crate::front::result_exc::tyref_result_err(ty, llbc)
    {
        return SpillPayloads::Types(vec![ok, err]);
    }
    if crate::front::result_exc::tyref_is_option(ty, llbc)
        && let Some(payload) = crate::front::result_exc::tyref_option_payload(ty, llbc)
    {
        return SpillPayloads::Types(vec![payload]);
    }
    let Some(node) = tyref_node(ty, llbc).and_then(|node| strip_ty_indirections(node, llbc)) else {
        return SpillPayloads::Types(Vec::new());
    };
    if node.get("Array").is_some() || node.get("Slice").is_some() {
        let key = if node.get("Array").is_some() {
            "Array"
        } else {
            "Slice"
        };
        return spill_one_payload(
            node.get(key)
                .and_then(serde_json::Value::as_array)
                .and_then(|arr| arr.first()),
        );
    }
    let Some(adt_value) = node.get("Adt") else {
        return SpillPayloads::Types(Vec::new());
    };
    let Some(adt) = adt_value.as_object() else {
        return SpillPayloads::Unclassified;
    };
    // Tuple elements are the generic arguments, and each one is stored.
    if type_decl_ref_builtin(adt_value) == Some("Tuple") {
        let Some(slots) = type_decl_ref_generics(adt, llbc)
            .and_then(|generics| generics.get("types"))
            .and_then(serde_json::Value::as_array)
        else {
            return SpillPayloads::Unclassified;
        };
        return spill_payloads_from_slots(slots);
    }
    // No nominal body: `str` and the other builtins carry no address.
    let Some(id) = type_decl_ref_adt_id(adt) else {
        return SpillPayloads::Types(Vec::new());
    };
    let Some(decl) = llbc.type_by_id(id) else {
        return SpillPayloads::Unclassified;
    };
    // Size 0 stores nothing. `PhantomData<T>` is this, and so is an
    // opaque marker whose layout says the same. `T` is not a field.
    if tyref_is_zero_sized(ty, llbc) {
        return SpillPayloads::Types(Vec::new());
    }
    if decl.published_struct_copy {
        return SpillPayloads::Unclassified;
    }
    match &decl.kind {
        TypeDeclKind::Struct(fields) | TypeDeclKind::Union(fields) => {
            spill_substituted_fields(fields, node, llbc)
        }
        TypeDeclKind::Enum(variants) => {
            let mut types = Vec::new();
            for variant in variants {
                match spill_substituted_fields(&variant.fields, node, llbc) {
                    SpillPayloads::Unclassified => return SpillPayloads::Unclassified,
                    SpillPayloads::Types(fields) => types.extend(fields),
                }
            }
            SpillPayloads::Types(types)
        }
        TypeDeclKind::Alias(body) => {
            let aliased = if let Ok(aliased) = serde_json::from_value(body.clone()) {
                Some(aliased)
            } else if let Some(aliased) = body.get("aliased_ty")
                && let Ok(aliased) = serde_json::from_value(aliased.clone())
            {
                Some(aliased)
            } else {
                None
            };
            match aliased {
                Some(aliased) => match substitute_spill_typevars(&aliased, node, llbc) {
                    Some(ty) => SpillPayloads::Types(vec![ty]),
                    None => SpillPayloads::Unclassified,
                },
                None => SpillPayloads::Types(Vec::new()),
            }
        }
        // The field list is absent. A generic argument is the pointee of
        // `NonNull<i64>`, not proof that the word itself is a scalar.
        TypeDeclKind::Opaque | TypeDeclKind::Unknown => SpillPayloads::Unclassified,
    }
}

/// Field types of `fields`, with every `TypeVar` inside the field
/// replaced by the argument on `owner`. A missing argument leaves the
/// stored type unknown.
pub(in crate::front::mir) fn spill_substituted_fields(
    fields: &[majit_charon_reader::ullbc::FieldDecl],
    owner: &serde_json::Value,
    llbc: &Llbc,
) -> SpillPayloads {
    let mut types = Vec::with_capacity(fields.len());
    for field in fields {
        let Some(ty) = substitute_spill_typevars(&field.ty, owner, llbc) else {
            return SpillPayloads::Unclassified;
        };
        types.push(ty);
    }
    SpillPayloads::Types(types)
}

/// `ty` with each depth-0 `TypeVar` replaced by `owner`'s generic
/// argument. `Option<T>` stores `T` inside the `Option`, so the
/// substitution walks the field. A missing argument, a free variable,
/// or a nested binder is [`None`]: the payload is still unknown.
/// A `TypeVar` inside the looked-up argument is the caller's variable
/// and is not replaced again.
pub(in crate::front::mir) fn substitute_spill_typevars(
    ty: &TyRef,
    owner: &serde_json::Value,
    llbc: &Llbc,
) -> Option<TyRef> {
    substitute_typevars(ty, owner, llbc, true)
}

/// Field-kind substitution: a nested TypeVar in the looked-up argument
/// (Vec's allocator, a trait ref) does not make the argument unknown.
/// A root TypeVar is still unknown. `RustVecRepr.lowleveltype` is a raw
/// `Ptr`, so `Result<Vec<T>, E>::Ok.__pos_0` is `'int'` (`history.py`
/// `getkind`) for every item type T.
pub(in crate::front::mir) fn substitute_field_typevars(
    ty: &TyRef,
    owner: &serde_json::Value,
    llbc: &Llbc,
) -> Option<TyRef> {
    substitute_typevars(ty, owner, llbc, false)
}

/// Call-site generics as the `Adt` owner `substitute_field_typevars`
/// reads (`instantiate_adt_field_ty`). `reg.generics` is the
/// `types`/`const_generics` object, not an `Adt` node.
pub(in crate::front::mir) fn substitute_fun_output_typevars(
    output: &TyRef,
    generics: &serde_json::Value,
    llbc: &Llbc,
) -> Option<TyRef> {
    let owner = serde_json::json!({ "Adt": { "generics": generics } });
    substitute_field_typevars(output, &owner, llbc)
}

pub(in crate::front::mir) fn substitute_typevars(
    ty: &TyRef,
    owner: &serde_json::Value,
    llbc: &Llbc,
    nested_typevar_unknown: bool,
) -> Option<TyRef> {
    let node = tyref_node(ty, llbc)?;
    let value = substitute_spill_value(
        node,
        owner,
        llbc,
        &mut Vec::new(),
        0,
        nested_typevar_unknown,
    )?;
    Some(TyRef::Other(value.into()))
}

/// Whether `node` is a TypeVar after peeling `Deduplicated` / `Value`.
/// Nested TypeVars (a Vec allocator, a trait ref) are not this.
pub(in crate::front::mir) fn argument_root_is_typevar(
    node: &serde_json::Value,
    llbc: &Llbc,
) -> bool {
    strip_ty_indirections(node, llbc).is_none_or(|stripped| stripped.get("TypeVar").is_some())
}

/// `arg` was copied out of an aggregate's generic arguments, so it is
/// already in the caller's scope. A `TypeVar` there names the caller's
/// binder, not the aggregate's. `Deduplicated` bodies are resolved. A
/// cycle, a missing body, or a walk deeper than 32 stays unknown.
pub(in crate::front::mir) fn spill_argument_carries_typevar(
    node: &serde_json::Value,
    llbc: &Llbc,
    dedup_stack: &mut Vec<u64>,
    depth: u32,
) -> bool {
    if depth > 32 {
        return true;
    }
    if let Some(id) = node.get("Deduplicated").and_then(serde_json::Value::as_u64) {
        if dedup_stack.contains(&id) {
            return true;
        }
        dedup_stack.push(id);
        let found = match llbc.dedup_body(id) {
            Some(body) => spill_argument_carries_typevar(body, llbc, dedup_stack, depth + 1),
            None => true,
        };
        dedup_stack.pop();
        return found;
    }
    if node.get("TypeVar").is_some() {
        return true;
    }
    if let Some(items) = node.as_array() {
        return items
            .iter()
            .any(|item| spill_argument_carries_typevar(item, llbc, dedup_stack, depth + 1));
    }
    if let Some(obj) = node.as_object() {
        return obj
            .values()
            .any(|value| spill_argument_carries_typevar(value, llbc, dedup_stack, depth + 1));
    }
    false
}

pub(in crate::front::mir) fn substitute_spill_value(
    node: &serde_json::Value,
    owner: &serde_json::Value,
    llbc: &Llbc,
    dedup_stack: &mut Vec<u64>,
    depth: u32,
    nested_typevar_unknown: bool,
) -> Option<serde_json::Value> {
    if depth > 32 {
        return None;
    }
    if let Some(id) = node.get("Deduplicated").and_then(serde_json::Value::as_u64) {
        if dedup_stack.contains(&id) {
            return None;
        }
        dedup_stack.push(id);
        let body = llbc.dedup_body(id)?;
        let replaced = substitute_spill_value(
            body,
            owner,
            llbc,
            dedup_stack,
            depth + 1,
            nested_typevar_unknown,
        );
        dedup_stack.pop();
        return replaced;
    }
    if node.get("TypeVar").is_some() {
        let bound = node.get("TypeVar")?.get("Bound")?.as_array()?;
        let binder = bound.first()?.as_u64()?;
        let index = typevar_bound_index(node)?;
        if binder != 0 {
            return None;
        }
        let arg = type_decl_ref_generics(owner.get("Adt")?.as_object()?, llbc)?
            .get("types")?
            .as_array()?
            .get(index as usize)?;
        if nested_typevar_unknown {
            if spill_argument_carries_typevar(arg, llbc, &mut Vec::new(), 0) {
                return None;
            }
        } else if argument_root_is_typevar(arg, llbc) {
            return None;
        }
        return Some(arg.clone());
    }
    if let Some(items) = node.as_array() {
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            out.push(substitute_spill_value(
                item,
                owner,
                llbc,
                dedup_stack,
                depth + 1,
                nested_typevar_unknown,
            )?);
        }
        return Some(serde_json::Value::Array(out));
    }
    if let Some(obj) = node.as_object() {
        let mut out = serde_json::Map::new();
        for (key, value) in obj {
            out.insert(
                key.clone(),
                substitute_spill_value(
                    value,
                    owner,
                    llbc,
                    dedup_stack,
                    depth + 1,
                    nested_typevar_unknown,
                )?,
            );
        }
        return Some(serde_json::Value::Object(out));
    }
    Some(node.clone())
}

/// The callee returns the spill address as a scalar. `p as usize` is a
/// cast of the pointer parameter into the return slot, and
/// `usize as *const i64` reads those bits back (`getkind` banks a raw
/// `Ptr` as `int`). A comparison of the spill pointer with a null
/// constant, such as `p == null`, is a status when it is returned. A
/// copy, `&*p`, and a cast whose destination holds every address bit
/// still name that pointer. `(p as usize) & MASK == 0` reads its low
/// bits, and `p as usize as u8` keeps only that byte, so neither
/// comparison does. A
/// comparison with any other value does not either: the spill address
/// is not the pointer that value still names. A discriminant of a place
/// that carries the address reads those bits back: `((p as usize >> k) &
/// 3) as u8` is a four-variant tag. A discriminant of a comparison stays
/// that comparison. `Len` of a fixed array is that array's const
/// generic. `Len` of a slice is the length recorded for the slice
/// (`rvalue_length_metadata`), so the payload's address stays out of
/// the length. A slice with no recorded length stays unlowered. Two
/// or more comparisons in one aggregate can
/// encode the address. A switch or an assertion on `p == null` takes
/// the same edge after the spill moves. `p < 0` does not. Arithmetic
/// that consumes a comparison,
/// a store of it through a pointer or into a global, and an `Index` on
/// that store can rebuild the address. An `Index` offset carries the
/// comparison onto the selected element too. Separate field or
/// constant-index stores of those comparisons add up on the place.
/// A store through an index that is not a constant counts as many
/// slots. Drop glue receives that count with the pointer.
/// A call result written through a pointer or into a global publishes
/// that address at any depth. A whole-local assignment replaces the
/// address that local held. A field of an aggregate keeps only that
/// field's address. A field of that field keeps only that leaf.
/// A field that still holds the spill pointer dereferences as that
/// pointer. A constant index selects that element.
/// A copy or move of that aggregate keeps those fields.
/// A copy or move of a field keeps that field's fields.
/// A field of a union carries every field's address.
/// An indirect call through a tainted function pointer leaves the call
/// unlowered.
/// A statement, rvalue, or place this walk cannot classify does too.
/// `Nop` does not carry the address. `SetDiscriminant` does not when
/// its place is independent of the address. `NullaryOp` names a type.
/// A call writes that address when its callee returns it, and a store
/// of those bits through a pointer or into a global does too.
/// `q = &p; *q` reloads the same bits; `*p` loads the pointee.
/// `*q` loads a value selected by the address when `q` was computed
/// from it. `*p = clean` writes that pointee when `p` is still the
/// spill pointer. `q = &p; *q = clean` overwrites that local. A store
/// through a pointer computed from the address escapes. A callee that
/// returns `p == null` leaves that condition for the caller's switch.
/// A callee that returns `p < 0` stays unlowered.
/// A raw argument that names the spilled place is relocated with it,
/// and so is an address-sized integer whose provenance is that place
/// (`attach_aliasing_raw_arguments`, `type_holds_full_address`,
/// `pointer_place_of_local`). A raw argument whose referent is
/// unknown, or a raw argument or integer that covers that place, stays
/// unlowered. An integer literal keeps the caller's value
/// (`const_expr_literal`). An address-sized integer this walk cannot
/// place stays unlowered (`spill_address_source`), including `pair.0`,
/// a parameter, and a call result. A pointer or address-sized integer
/// packed into a tuple,
/// struct, enum, or array still names the caller's place
/// (`local_hides_spill_alias`), so that call stays unlowered. A field
/// that names another place stays.
/// `&*p` rebuilds the address. A local keeps every depth assigned to
/// it, so `q = p as *const *const i64` and `q = &p` both remain and
/// `*q` can reload the address. `q = &bits` while `bits` is still
/// clean keeps that name (`mark_local_address`), so a later store of
/// the address into `bits` is visible through `*q`. `pair = (q,)` keeps
/// that name on the field (`FieldSlot::referent`), so `*pair.0` sees the
/// same store. `q = &pair.0` names that field (`place_referent`), so a
/// later store into the leaf is visible through `*q`. `read(q)` lifts
/// those depths onto the parameter (`address_through_referent`). Drop
/// glue receives a pointer to the dropped place (`drop_in_place`) and
/// sees a field referent lifted from that place (`dropped_address`).
/// A null check in that place is still a null check in the glue. A callee
/// with no unstructured body is uninspectable, so that call stays
/// unlowered unless the spill is a fresh cell whose result is kind `'r'`.
/// `lltype.GCREF` / `Ptr(GcStruct)` cannot hold a
/// `rffi.scoped_alloc` / `lltype.malloc(flavor='raw')` address; that
/// exemption does not cover a store this walk classified.
pub(in crate::front::mir) fn callee_returns_spill_address(
    llbc: &Llbc,
    fun_id: u64,
    spills: &[RawScalarBorrowSpill],
) -> SpillAddressVerdict {
    let entry: Vec<LocalAddress> = spills
        .iter()
        .filter(|spill| spill.fun_id == fun_id)
        .map(|spill| {
            let mut local = plain_local(spill.index as u64 + 1, 1, 0);
            // Pointee stores through this parameter update the spill.
            // A pointer computed from it is a different destination.
            // `attach_aliasing_raw_arguments` lists a raw parameter
            // that names this place, so `*q` reads the relocated word.
            local.direct = true;
            local
        })
        .collect();
    if entry.is_empty() {
        return SpillAddressVerdict {
            returned: false,
            leaked: false,
            uninspectable: false,
        };
    }
    let escape = function_address_escape(llbc, fun_id, &entry, &mut AddressEscapeWalk::new());
    // `p == null` is the same branch after the spill moves. `p < 0` is
    // not: the sign can see the address bits. Several null checks stay
    // that branch. A comparison that is not one can encode the address.
    SpillAddressVerdict {
        returned: escape.return_bits & 1 != 0 || (escape.condition > 0 && !escape.invariant),
        leaked: escape.escapes,
        uninspectable: escape.opaque || escape.opaque_child,
    }
}

/// Split of [`AddressEscape`] for a spilled call. `returned` is bit 0 of
/// the return slot, or a comparison that can encode the address.
/// `leaked` is a store this walk classified. `uninspectable` is a
/// missing body, recursion, a `fn_by_id` miss, or a nested unclassified
/// call.
pub(in crate::front::mir) struct SpillAddressVerdict {
    returned: bool,
    leaked: bool,
    uninspectable: bool,
}

#[derive(Clone, PartialEq, Debug)]
pub(in crate::front::mir) struct AddressEscape {
    /// Bit `n` is set when `n` dereferences of the return slot yield the
    /// address. Bit 0 means the slot holds those bits. A local keeps
    /// every depth assigned to it.
    pub(in crate::front::mir) return_bits: u64,
    /// How many address-derived comparisons the return slot carries.
    /// One `==` / `!=` with zero still frees the spill. `p < 0` does
    /// not. Two or more encode the address when one of them is not a
    /// null check.
    pub(in crate::front::mir) condition: u8,
    /// The address was stored through a pointer, into a global, or by
    /// another statement this walk classified. The caller can observe
    /// those bits without reading the return slot. A call with no body
    /// to inspect is [`Self::opaque`] / [`Self::opaque_child`], not this.
    pub(in crate::front::mir) escapes: bool,
    /// This function has no unstructured body, is already on `stack`,
    /// or `fn_by_id` missed it.
    pub(in crate::front::mir) opaque: bool,
    /// A nested call in a walked body is unclassified: `CallKind::Ptr` /
    /// `Trait` / `Other`, a dynamic target, or `Unknown`.
    pub(in crate::front::mir) opaque_child: bool,
    /// `condition` is `==` / `!=` with zero. The caller's switch can
    /// use it. `p < 0` is not. Several null checks stay invariant.
    pub(in crate::front::mir) invariant: bool,
    /// The return slot is still the spill pointer. `returned == null`
    /// is the same branch after the spill moves. An aggregate is not.
    pub(in crate::front::mir) direct: bool,
    /// The return value is an aggregate on every path. The caller reads
    /// one field (`(p as usize, 0).1`) from these slots. Empty when a
    /// path returned a scalar, so the caller keeps the folded bits.
    pub(in crate::front::mir) split: bool,
    pub(in crate::front::mir) slots: Vec<FieldSlot>,
}

/// A place a raw pointer names. An empty `path` is `local`.
/// `[0, 1]` is `local.0.1`.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(in crate::front::mir) struct AddressReferent {
    pub(in crate::front::mir) local: u64,
    pub(in crate::front::mir) path: Vec<usize>,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(in crate::front::mir) struct FieldSlot {
    pub(in crate::front::mir) index: usize,
    pub(in crate::front::mir) bits: u64,
    pub(in crate::front::mir) condition: u8,
    /// This field's comparisons are `==` / `!=` with zero.
    pub(in crate::front::mir) invariant: bool,
    /// Fields of this field. Empty when the field is a scalar.
    pub(in crate::front::mir) slots: Vec<FieldSlot>,
    /// This field is still the spill pointer. A copy of that pointer
    /// keeps it. An offset stored in the field does not, so `*field`
    /// then reads a value selected by the address.
    pub(in crate::front::mir) direct: bool,
    /// `*field` reads this place. An empty path names a local.
    /// `[0, 1]` names `local.0.1`. `pair = (q,)` keeps `q`'s name here
    /// when `q` does not yet hold the address. `q = &pair.0` records
    /// that field, so a later store into the leaf is visible through
    /// `*field`.
    pub(in crate::front::mir) referent: Option<AddressReferent>,
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub(in crate::front::mir) struct LocalAddress {
    pub(in crate::front::mir) local: u64,
    pub(in crate::front::mir) bits: u64,
    /// `0` none, `1` one comparison, [`SPILL_CONDITION_MANY`] two or more.
    pub(in crate::front::mir) condition: u8,
    /// `condition` is `==` / `!=` with zero. `p < 0` is not: its sign
    /// can see the address bits.
    pub(in crate::front::mir) invariant: bool,
    /// `slots` names each aggregate field. Projections of other locals
    /// still read `bits` and `condition`.
    pub(in crate::front::mir) split: bool,
    pub(in crate::front::mir) slots: Vec<FieldSlot>,
    /// This local is still the spill pointer. A copy, `&*p`, and a cast
    /// whose destination holds every address bit keep it. Arithmetic
    /// and `p as u8` do not. `*local = clean` updates its pointee, and
    /// `local == 0` is a null check.
    pub(in crate::front::mir) direct: bool,
    /// `*this` writes this place. `&p` names `p`. `&pair.0` names that
    /// field. A copy keeps the path. A cast keeps it when the
    /// destination pointee still covers the source. Absent on the spill
    /// pointer itself: `*p` writes the pointee. Present with zero
    /// address bits when the name was taken before the place held the
    /// address. A later store into that place is then visible through
    /// `*this`.
    pub(in crate::front::mir) referent: Option<AddressReferent>,
    /// Length of a slice value or a slice pointer. `Unsize` records a
    /// const length (`rvalue_length_metadata`). A copy keeps it. `Len`
    /// of a fixed array does not read this: that length is the array
    /// type. Absent when this walk did not see a length, and `Len` of
    /// that slice then stays unlowered.
    pub(in crate::front::mir) length: Option<AddressValue>,
}

pub(in crate::front::mir) fn plain_local(local: u64, bits: u64, condition: u8) -> LocalAddress {
    LocalAddress {
        local,
        bits,
        condition,
        invariant: false,
        split: false,
        slots: Vec::new(),
        direct: false,
        referent: None,
        length: None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(in crate::front::mir) struct AddressValue {
    pub(in crate::front::mir) bits: u64,
    /// `0` none, `1` one comparison, [`SPILL_CONDITION_MANY`] two or more.
    pub(in crate::front::mir) condition: u8,
    pub(in crate::front::mir) overflows: bool,
    /// `condition` is `==` / `!=` with zero.
    pub(in crate::front::mir) invariant: bool,
}

/// `p == null` takes the same branch after the spill moves. `p < 0`
/// does not: its sign can see the address bits. A value that still
/// holds those bits is not a branch condition.
pub(in crate::front::mir) fn control_depends_on_address(value: &AddressValue) -> bool {
    value.overflows || value.bits != 0 || (value.condition > 0 && !value.invariant)
}

pub(in crate::front::mir) fn unclassified_address_escape() -> AddressEscape {
    AddressEscape {
        return_bits: 0,
        condition: 0,
        escapes: false,
        opaque: true,
        opaque_child: false,
        invariant: false,
        direct: false,
        split: false,
        slots: Vec::new(),
    }
}

pub(in crate::front::mir) fn clean_address_escape() -> AddressEscape {
    AddressEscape {
        return_bits: 0,
        condition: 0,
        escapes: false,
        opaque: false,
        opaque_child: false,
        invariant: false,
        direct: false,
        split: false,
        slots: Vec::new(),
    }
}

/// `q = &p` is one step above `p`. Deeper than this is unclassified.
pub(in crate::front::mir) const SPILL_REF_DEPTH_LIMIT: u8 = 32;

/// Two address-derived comparisons are enough to encode the address.
pub(in crate::front::mir) const SPILL_CONDITION_MANY: u8 = 2;

/// One top-level address-escape walk: the recursion stack, a memo of
/// finished callee results, and the lowest cycle cut-off still open.
pub(in crate::front::mir) struct AddressEscapeWalk {
    stack: Vec<u64>,
    /// Results of finished callee walks, keyed by callee and entry state.
    memo: HashMap<(u64, Vec<LocalAddress>), AddressEscape>,
    /// Smallest `stack` index a cycle cut-off hit while the frames above it were open.
    cut_floor: usize,
    #[cfg(test)]
    memo_enabled: bool,
    #[cfg(test)]
    walk_counts: HashMap<u64, usize>,
}

impl AddressEscapeWalk {
    pub(in crate::front::mir) fn new() -> Self {
        Self {
            stack: Vec::new(),
            memo: HashMap::new(),
            cut_floor: usize::MAX,
            #[cfg(test)]
            memo_enabled: true,
            #[cfg(test)]
            walk_counts: HashMap::new(),
        }
    }

    #[cfg(test)]
    pub(in crate::front::mir) fn without_memo() -> Self {
        let mut walk = Self::new();
        walk.memo_enabled = false;
        walk
    }

    #[cfg(test)]
    pub(in crate::front::mir) fn walk_count(&self, fun_id: u64) -> usize {
        self.walk_counts.get(&fun_id).copied().unwrap_or(0)
    }

    fn memo_enabled(&self) -> bool {
        #[cfg(test)]
        {
            self.memo_enabled
        }
        #[cfg(not(test))]
        {
            true
        }
    }
}

pub(in crate::front::mir) fn function_address_escape(
    llbc: &Llbc,
    fun_id: u64,
    entry: &[LocalAddress],
    walk: &mut AddressEscapeWalk,
) -> AddressEscape {
    if let Some(i) = walk.stack.iter().position(|&id| id == fun_id) {
        walk.cut_floor = walk.cut_floor.min(i);
        return unclassified_address_escape();
    }
    let key = (fun_id, entry.to_vec());
    if walk.memo_enabled()
        && let Some(cached) = walk.memo.get(&key)
    {
        return cached.clone();
    }
    let Some(fd) = llbc.fn_by_id(fun_id) else {
        let escape = unclassified_address_escape();
        if walk.memo_enabled() {
            walk.memo.insert(key, escape.clone());
        }
        return escape;
    };
    let Some(body) = fd.unstructured() else {
        let escape = unclassified_address_escape();
        if walk.memo_enabled() {
            walk.memo.insert(key, escape.clone());
        }
        return escape;
    };
    let my_index = walk.stack.len();
    let saved = walk.cut_floor;
    walk.cut_floor = usize::MAX;
    walk.stack.push(fun_id);
    #[cfg(test)]
    {
        *walk.walk_counts.entry(fun_id).or_insert(0) += 1;
    }
    let escape = unstructured_address_escape(llbc, &body, entry, walk);
    walk.stack.pop();
    let seen = walk.cut_floor;
    if walk.memo_enabled() && seen >= my_index {
        walk.memo.insert(key, escape.clone());
    }
    walk.cut_floor = if seen < my_index {
        saved.min(seen)
    } else {
        saved
    };
    escape
}

pub(in crate::front::mir) fn unstructured_address_escape(
    llbc: &Llbc,
    body: &Unstructured,
    entry: &[LocalAddress],
    walk: &mut AddressEscapeWalk,
) -> AddressEscape {
    let mut projections = Vec::new();
    let mut escapes = false;
    let mut opaque_child = false;
    let n = body.body().len();
    if n == 0 {
        return clean_address_escape();
    }
    let mut incoming = vec![Vec::new(); n];
    incoming[0] = entry.to_vec();
    // Block 0 reaches its successors. A return above the assignment
    // is reached only after that edge is joined.
    let mut reached = vec![false; n];
    reached[0] = true;
    // The state at each `Return` after that block's statements. The
    // summary reads this once the join has settled.
    let mut returned_at = vec![None; n];
    let mut changed = true;
    let forward_blocks = forward_reachable_mask(llbc, body);
    while changed {
        changed = false;
        for (index, block) in body.body().iter().enumerate() {
            if !forward_blocks[index] {
                continue;
            }
            let mut depths = incoming[index].clone();
            for stmt in &block.statements {
                match stmt.stmt_kind_ref() {
                    Ok(StmtKind::Assign(place, rvalue)) => {
                        let value = rvalue_address(rvalue, &depths, llbc);
                        record_stored_address(
                            llbc,
                            &mut depths,
                            place,
                            value,
                            Some(rvalue),
                            &mut projections,
                            &mut escapes,
                        );
                    }
                    Ok(StmtKind::Assert(assert)) => {
                        let value = operand_address(&assert.cond, &depths, llbc);
                        if control_depends_on_address(&value) {
                            escapes = true;
                        }
                    }
                    Ok(StmtKind::StorageLive(_))
                    | Ok(StmtKind::StorageDead(_))
                    | Ok(StmtKind::PlaceMention(_))
                    | Ok(StmtKind::Borrowck(_)) => {}
                    // `SetDiscriminant`'s payload is not a unit, so the
                    // typed kind is `Err`. The raw key still names it.
                    Ok(StmtKind::Unknown) | Err(_)
                        if statement_cannot_carry_address(stmt.kind_value(), &depths, llbc) => {}
                    Ok(StmtKind::Unknown) | Err(_) => escapes = true,
                }
            }
            match block.term_ref(llbc) {
                Ok(TermKind::Call {
                    call,
                    target,
                    on_unwind,
                }) => {
                    let escape = call_address_escape(llbc, call, &depths, walk);
                    if escape.escapes {
                        escapes = true;
                    }
                    if escape.opaque || escape.opaque_child {
                        opaque_child = true;
                    }
                    record_stored_address(
                        llbc,
                        &mut depths,
                        &call.dest,
                        AddressValue {
                            bits: escape.return_bits,
                            condition: escape.condition,
                            overflows: false,
                            // The callee's `p == null` is the same branch
                            // here. `p < 0` is not.
                            invariant: escape.invariant,
                        },
                        None,
                        &mut projections,
                        &mut escapes,
                    );
                    // `q = inner(p)` has no rvalue, so the store above
                    // keeps neither `inner`'s fields nor `direct`.
                    // `(p as usize, 0).1` would otherwise inherit bit 0,
                    // and `q == null` would look derived.
                    if let PlaceKind::Local(id) = &call.dest.kind
                        && let Some(slot) = depths.iter_mut().find(|slot| slot.local == *id)
                    {
                        if escape.split {
                            let (bits, condition) = fold_slots(&escape.slots);
                            let invariant = folded_invariant(&escape.slots);
                            slot.invariant = merged_invariant(
                                slot.condition,
                                slot.invariant,
                                condition,
                                invariant,
                            );
                            slot.bits |= bits;
                            slot.condition = slot.condition.max(condition);
                            slot.split = true;
                            slot.slots = escape.slots.clone();
                            slot.direct = false;
                            slot.referent = None;
                            slot.length = None;
                        } else if escape.direct && !slot.split && slot.bits & 1 != 0 {
                            slot.direct = true;
                        }
                    }
                    changed |= join_reached(
                        &mut reached,
                        index,
                        &mut incoming,
                        *target,
                        &depths,
                        &mut escapes,
                    );
                    changed |= join_reached(
                        &mut reached,
                        index,
                        &mut incoming,
                        *on_unwind,
                        &depths,
                        &mut escapes,
                    );
                }
                Ok(TermKind::Drop {
                    place,
                    fn_ptr,
                    target,
                    on_unwind,
                }) => {
                    let value = dropped_address(place, &depths, llbc);
                    if value.overflows {
                        escapes = true;
                    }
                    if value.bits != 0 || value.condition > 0 {
                        let escape = drop_address_escape(
                            llbc,
                            fn_ptr,
                            value.bits,
                            value.condition,
                            value.invariant,
                            walk,
                        );
                        if escape.return_bits & 1 != 0 || escape.escapes || escape.condition > 1 {
                            escapes = true;
                        }
                        if escape.opaque || escape.opaque_child {
                            opaque_child = true;
                        }
                    }
                    changed |= join_reached(
                        &mut reached,
                        index,
                        &mut incoming,
                        *target,
                        &depths,
                        &mut escapes,
                    );
                    changed |= join_reached(
                        &mut reached,
                        index,
                        &mut incoming,
                        *on_unwind,
                        &depths,
                        &mut escapes,
                    );
                }
                Ok(TermKind::Switch { discr, targets }) => {
                    let value = operand_address(discr, &depths, llbc);
                    if control_depends_on_address(&value) {
                        escapes = true;
                    }
                    let successors: Vec<u64> = match targets {
                        SwitchTargets::If(then_bb, else_bb) => vec![*then_bb, *else_bb],
                        SwitchTargets::SwitchInt(_, arms, default) => {
                            let mut successors: Vec<u64> = arms.iter().map(|(_, bb)| *bb).collect();
                            successors.push(*default);
                            successors
                        }
                    };
                    for target in successors {
                        changed |= join_reached(
                            &mut reached,
                            index,
                            &mut incoming,
                            target,
                            &depths,
                            &mut escapes,
                        );
                    }
                }
                Ok(TermKind::Goto { target }) => {
                    changed |= join_reached(
                        &mut reached,
                        index,
                        &mut incoming,
                        *target,
                        &depths,
                        &mut escapes,
                    );
                }
                Ok(TermKind::Assert {
                    assert,
                    target,
                    on_unwind,
                }) => {
                    let value = operand_address(&assert.cond, &depths, llbc);
                    if control_depends_on_address(&value) {
                        escapes = true;
                    }
                    changed |= join_reached(
                        &mut reached,
                        index,
                        &mut incoming,
                        *target,
                        &depths,
                        &mut escapes,
                    );
                    changed |= join_reached(
                        &mut reached,
                        index,
                        &mut incoming,
                        *on_unwind,
                        &depths,
                        &mut escapes,
                    );
                }
                Ok(TermKind::Return) => returned_at[index] = Some(depths),
                Ok(TermKind::UnwindResume)
                | Ok(TermKind::UnwindTerminate)
                | Ok(TermKind::Abort(_))
                | Ok(TermKind::Panic { .. })
                | Ok(TermKind::UndefinedBehavior) => {}
                Ok(TermKind::Unknown) | Err(_) => escapes = true,
            }
        }
    }
    // `all_direct &=` during the walk sticks at false when block 1 is
    // visited before block 2 stores `_0 = p`. Fold the saved states
    // after `incoming` has stopped changing.
    let mut saw_return = false;
    let mut return_bits = 0;
    let mut return_condition = 0;
    let mut return_invariant = false;
    let mut all_split = true;
    let mut all_direct = true;
    let mut have_slots = false;
    let mut return_slots = Vec::new();
    for (index, saved) in returned_at.iter().enumerate() {
        if !reached[index] {
            continue;
        }
        let Some(depths) = saved else {
            continue;
        };
        saw_return = true;
        let returned = depths.iter().find(|slot| slot.local == 0);
        let (bits, condition, invariant, this_direct, lifted) = match returned {
            Some(local) if local.split => {
                // `return (q, 0)` still names `bits` through `q`. Lift
                // that name into the field before the slots leave this
                // function.
                let (lifted, overflows) = lift_referent_slots(&local.slots, depths);
                if overflows {
                    escapes = true;
                }
                let (bits, condition) = fold_slots(&lifted);
                (
                    bits,
                    condition,
                    folded_invariant(&lifted),
                    false,
                    Some(lifted),
                )
            }
            Some(local) => (
                local.bits,
                local.condition,
                local.invariant,
                local.direct && local.bits & 1 != 0,
                None,
            ),
            None => (0, 0, false, false, None),
        };
        return_invariant =
            merged_invariant(return_condition, return_invariant, condition, invariant);
        return_bits |= bits;
        return_condition = return_condition.max(condition);
        all_direct &= this_direct;
        match lifted {
            Some(lifted) if all_split => {
                if !have_slots {
                    return_slots = lifted;
                    have_slots = true;
                } else {
                    merge_nested_slots(&mut return_slots, &lifted);
                }
            }
            _ => {
                all_split = false;
                return_slots.clear();
            }
        }
    }
    AddressEscape {
        return_bits,
        condition: return_condition,
        escapes,
        opaque: false,
        opaque_child,
        invariant: return_invariant,
        direct: saw_return && all_direct,
        split: saw_return && all_split && have_slots,
        slots: if saw_return && all_split && have_slots {
            return_slots
        } else {
            Vec::new()
        },
    }
}

pub(in crate::front::mir) fn join_reached(
    reached: &mut [bool],
    source: usize,
    incoming: &mut [Vec<LocalAddress>],
    target: u64,
    depths: &[LocalAddress],
    escapes: &mut bool,
) -> bool {
    // `RPythonAnnotator.addpendingblock` schedules a block the first
    // time it is reached, even when the incoming facts are unchanged.
    // A jump back to a block that already ran this pass must run again,
    // or a later `Return` stays out of the summary.
    let mut newly_reached = false;
    if reached.get(source).copied() == Some(true)
        && let Some(flag) = reached.get_mut(target as usize)
        && !*flag
    {
        *flag = true;
        newly_reached = true;
    }
    let joined = join_incoming(incoming, target, depths, escapes);
    joined || newly_reached
}

pub(in crate::front::mir) fn record_stored_address(
    llbc: &Llbc,
    depths: &mut Vec<LocalAddress>,
    place: &Place,
    value: AddressValue,
    rvalue: Option<&Rvalue>,
    projections: &mut Vec<(u64, String)>,
    escapes: &mut bool,
) {
    let index = place_index_address(place, depths, llbc);
    if value.overflows || index.overflows {
        *escapes = true;
    }
    // `*p = clean` updates the pointee when `p` is still the spill
    // pointer. A pointer computed from that address selects another
    // destination, so the stored constant publishes the bits.
    if store_through_derived_pointer(place, depths, llbc) {
        *escapes = true;
    }
    // `PlaceKind::Unknown` has no local to update. The value is stored
    // where this walk cannot follow it.
    let exported = place_stores_through_pointer(place)
        || place_rooted_at_global(place)
        || spill_place_root_local(place).is_none();
    if exported
        && (value.bits != 0 || value.condition > 0 || index.bits != 0 || index.condition > 0)
    {
        *escapes = true;
    }
    // `q = &p; *q = null` writes `p`. The dereference has no local of
    // its own (`spill_place_root_local`). Read the referent first: the
    // store below can remove `p` from `depths`.
    let referent = dereference_referent(place, depths, llbc);
    // `aliases[i] = q` is not one leaf (`constant_field_path`).
    // `mark_local_address` clears the split slots and returns while
    // `q` still holds no address bits, so the referent is dropped.
    // A later store into the place `q` names is then invisible
    // through `*aliases[i]`.
    if untracked_projection_carries_referent(llbc, depths, place, rvalue) {
        *escapes = true;
    }
    mark_local_address(llbc, depths, place, value, rvalue, projections);
    if let Some(referent) = &referent {
        store_through_referent(
            llbc,
            depths,
            referent,
            value,
            rvalue,
            projections,
            &place.ty,
            escapes,
        );
    }
}

/// `*q = value` writes the place `q` names. An empty path is that
/// local (`mark_local_address`). A field path updates that leaf
/// (`write_field_path`) and leaves its siblings alone. A tainted store
/// into a place this walk no longer tracks publishes the address.
pub(in crate::front::mir) fn store_through_referent(
    llbc: &Llbc,
    depths: &mut Vec<LocalAddress>,
    referent: &AddressReferent,
    value: AddressValue,
    rvalue: Option<&Rvalue>,
    projections: &mut Vec<(u64, String)>,
    place_ty: &TyRef,
    escapes: &mut bool,
) {
    if referent.path.is_empty() {
        let local_place = Place {
            kind: PlaceKind::Local(referent.local),
            ty: place_ty.clone(),
        };
        mark_local_address(llbc, depths, &local_place, value, rvalue, projections);
        return;
    }
    let field_direct = value.bits & 1 != 0
        && rvalue.is_some_and(|rv| rvalue_is_direct_pointer(rv, depths, llbc, Some(place_ty)));
    let field_referent = rvalue.and_then(|rv| rvalue_referent(rv, depths, llbc, Some(place_ty)));
    if depths
        .iter()
        .any(|slot| slot.local == referent.local && slot.split)
    {
        if let Some(slot) = depths.iter_mut().find(|slot| slot.local == referent.local) {
            write_field_path(slot, &referent.path, &value, field_direct, field_referent);
        }
        return;
    }
    if value.bits != 0 || value.condition > 0 {
        *escapes = true;
    }
}

pub(in crate::front::mir) fn join_incoming(
    incoming: &mut [Vec<LocalAddress>],
    target: u64,
    depths: &[LocalAddress],
    escapes: &mut bool,
) -> bool {
    let Some(slot) = incoming.get_mut(target as usize) else {
        *escapes = true;
        return false;
    };
    join_locals(slot, depths)
}

pub(in crate::front::mir) fn join_locals(
    dst: &mut Vec<LocalAddress>,
    src: &[LocalAddress],
) -> bool {
    let mut grew = false;
    for value in src {
        if value.bits == 0
            && value.condition == 0
            && !value.split
            && value.referent.is_none()
            && value.length.is_none()
        {
            continue;
        }
        if let Some(slot) = dst.iter_mut().find(|slot| slot.local == value.local) {
            grew |= merge_local(slot, value);
        } else {
            dst.push(value.clone());
            grew = true;
        }
    }
    // `q = &p` on one path and no `q` on another. A later `*q = null`
    // must not clear `p` on the path that still returns it.
    for slot in dst.iter_mut() {
        let present = src.iter().any(|value| value.local == slot.local);
        if slot.referent.is_some() && !present {
            slot.referent = None;
            grew = true;
        }
        // One path built the slice and the other left the local
        // untouched. The length from the first path is not the length
        // on the second, so `Len` stays unlowered.
        if slot.length.is_some() && !present {
            slot.length = None;
            grew = true;
        }
    }
    grew
}

pub(in crate::front::mir) fn depth_bits(depths: &[LocalAddress], local: u64) -> u64 {
    depths
        .iter()
        .find(|slot| slot.local == local)
        .map(|slot| slot.bits)
        .unwrap_or(0)
}

pub(in crate::front::mir) fn local_condition(depths: &[LocalAddress], local: u64) -> u8 {
    depths
        .iter()
        .find(|slot| slot.local == local)
        .map(|slot| slot.condition)
        .unwrap_or(0)
}

pub(in crate::front::mir) fn local_invariant(depths: &[LocalAddress], local: u64) -> bool {
    depths
        .iter()
        .find(|slot| slot.local == local)
        .is_some_and(|slot| slot.invariant)
}

pub(in crate::front::mir) fn fold_slots(slots: &[FieldSlot]) -> (u64, u8) {
    let mut bits = 0;
    let mut condition = 0u8;
    for slot in slots {
        bits |= slot.bits;
        condition = condition
            .saturating_add(slot.condition)
            .min(SPILL_CONDITION_MANY);
    }
    (bits, condition)
}

/// True when every comparison in `slots` is a null check. No comparison
/// is not a null check.
pub(in crate::front::mir) fn folded_invariant(slots: &[FieldSlot]) -> bool {
    let mut saw = false;
    for slot in slots {
        if slot.condition == 0 {
            continue;
        }
        if !slot.invariant {
            return false;
        }
        saw = true;
    }
    saw
}

pub(in crate::front::mir) fn field_is_tainted(field: &FieldSlot) -> bool {
    field.bits != 0
        || field.condition > 0
        || field.referent.is_some()
        || field.slots.iter().any(field_is_tainted)
}

/// Both comparisons must be null checks. A path that did not compare
/// leaves the other path's flag in place.
pub(in crate::front::mir) fn merged_invariant(
    left_cond: u8,
    left_inv: bool,
    right_cond: u8,
    right_inv: bool,
) -> bool {
    match (left_cond > 0, right_cond > 0) {
        (true, true) => left_inv && right_inv,
        (true, false) => left_inv,
        (false, true) => right_inv,
        (false, false) => false,
    }
}

pub(in crate::front::mir) fn merge_nested_slots(
    dst: &mut Vec<FieldSlot>,
    src: &[FieldSlot],
) -> bool {
    let mut grew = false;
    for field in src {
        if let Some(found) = dst.iter_mut().find(|slot| slot.index == field.index) {
            grew |= merge_field(found, field);
        } else {
            dst.push(field.clone());
            grew = true;
        }
    }
    grew
}

pub(in crate::front::mir) fn merge_field(dst: &mut FieldSlot, src: &FieldSlot) -> bool {
    let bits = dst.bits | src.bits;
    let condition = dst.condition.max(src.condition);
    let invariant = merged_invariant(dst.condition, dst.invariant, src.condition, src.invariant);
    // One side stored a scalar over the field. The leaf split is gone,
    // so a later nested read uses the whole field.
    let slots_changed = if dst.slots.is_empty() || src.slots.is_empty() {
        let cleared = !dst.slots.is_empty();
        dst.slots.clear();
        cleared
    } else {
        merge_nested_slots(&mut dst.slots, &src.slots)
    };
    // A direct pointer joined with an offset pointer is an offset.
    let direct = dst.direct && src.direct;
    let referent = merged_referent(&dst.referent, &src.referent);
    let changed = dst.bits != bits
        || dst.condition != condition
        || dst.invariant != invariant
        || dst.direct != direct
        || dst.referent != referent
        || slots_changed;
    dst.bits = bits;
    dst.condition = condition;
    dst.invariant = invariant;
    dst.direct = direct;
    dst.referent = referent;
    changed
}

pub(in crate::front::mir) fn merge_local(dst: &mut LocalAddress, src: &LocalAddress) -> bool {
    if dst.split && src.split {
        let mut grew = false;
        for field in &src.slots {
            if let Some(found) = dst.slots.iter_mut().find(|slot| slot.index == field.index) {
                grew |= merge_field(found, field);
            } else {
                dst.slots.push(field.clone());
                grew = true;
            }
        }
        let (bits, condition) = fold_slots(&dst.slots);
        let invariant = folded_invariant(&dst.slots);
        // Report the referent once, while it is still set. A split
        // local is not a reference to one place.
        grew |= dst.bits != bits
            || dst.condition != condition
            || dst.invariant != invariant
            || dst.direct
            || dst.referent.is_some()
            || dst.length.is_some();
        dst.bits = bits;
        dst.condition = condition;
        dst.invariant = invariant;
        dst.direct = false;
        dst.referent = None;
        // A split aggregate is not one slice, so its length metadata
        // would describe a value this local no longer is.
        dst.length = None;
        return grew;
    }
    let bits = dst.bits | src.bits;
    let condition = dst.condition.max(src.condition);
    let invariant = merged_invariant(dst.condition, dst.invariant, src.condition, src.invariant);
    // A split source stays split on the next pass. Counting it here
    // reports a change after this local has already collapsed.
    // A derived pointer joined with the spill pointer is derived.
    let direct = dst.direct && src.direct;
    let referent = merged_referent(&dst.referent, &src.referent);
    let length = merged_length(dst.length, src.length);
    let changed = dst.bits != bits
        || dst.condition != condition
        || dst.invariant != invariant
        || dst.split
        || dst.direct != direct
        || dst.referent != referent
        || dst.length != length;
    dst.bits = bits;
    dst.condition = condition;
    dst.invariant = invariant;
    dst.split = false;
    dst.slots.clear();
    dst.direct = direct;
    dst.referent = referent;
    dst.length = length;
    changed
}

/// Both paths recorded a length. A path with no length drops it: `Len`
/// would otherwise treat one path's const length as the other's.
pub(in crate::front::mir) fn merged_length(
    left: Option<AddressValue>,
    right: Option<AddressValue>,
) -> Option<AddressValue> {
    match (left, right) {
        (Some(left), Some(right)) => Some(AddressValue {
            bits: left.bits | right.bits,
            condition: left.condition.max(right.condition),
            overflows: left.overflows || right.overflows,
            invariant: merged_invariant(
                left.condition,
                left.invariant,
                right.condition,
                right.invariant,
            ),
        }),
        _ => None,
    }
}

/// Both paths name the same local and the same field path. A path that
/// names another place, or none, drops the referent: `*q` then no
/// longer has one place to write.
pub(in crate::front::mir) fn merged_referent(
    left: &Option<AddressReferent>,
    right: &Option<AddressReferent>,
) -> Option<AddressReferent> {
    match (left, right) {
        (Some(left), Some(right)) if left == right => Some(left.clone()),
        _ => None,
    }
}

pub(in crate::front::mir) fn decl_is_union(llbc: &Llbc, id: u64) -> bool {
    matches!(
        llbc.type_by_id(id).map(|decl| &decl.kind),
        Some(TypeDeclKind::Union(_))
    )
}

pub(in crate::front::mir) fn tyref_is_union(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_node(ty, llbc)
        .and_then(inline_adt_def_id)
        .is_some_and(|id| decl_is_union(llbc, id))
}

pub(in crate::front::mir) fn aggregate_kind_is_union(
    kind: &serde_json::Value,
    llbc: &Llbc,
) -> bool {
    let Some(head) = kind
        .as_object()
        .and_then(|obj| obj.get("Adt"))
        .and_then(|adt| adt.as_array())
        .and_then(|adt| adt.first())
    else {
        return false;
    };
    let Some(id) = head
        .as_u64()
        .or_else(|| head.as_object().and_then(type_decl_ref_adt_id))
    else {
        return false;
    };
    decl_is_union(llbc, id)
}

pub(in crate::front::mir) fn aggregate_slots(
    rvalue: Option<&Rvalue>,
    place: &Place,
    depths: &[LocalAddress],
    llbc: &Llbc,
) -> Option<Vec<FieldSlot>> {
    let Rvalue::Aggregate(kind, ops) = rvalue? else {
        return None;
    };
    // Union fields occupy one address. A per-field slot would let the
    // other field read as clean. The operands' referent is folded onto
    // the local (`rvalue_referent`); a field read uses that one name
    // (`union_folded_referent`).
    if tyref_is_union(&place.ty, llbc) || aggregate_kind_is_union(kind, llbc) {
        return None;
    }
    Some(
        ops.iter()
            .enumerate()
            .map(|(index, op)| {
                let value = operand_address(op, depths, llbc);
                FieldSlot {
                    index,
                    bits: value.bits,
                    condition: value.condition,
                    invariant: value.invariant,
                    slots: operand_nested_slots(op, depths, llbc),
                    direct: operand_is_direct_pointer(op, depths, llbc) && value.bits & 1 != 0,
                    // `pair = (q,)` while `q` names `bits` and `bits` is
                    // still clean. The field keeps that name, so `*pair.0`
                    // sees a later store into `bits`.
                    referent: operand_referent(op, depths, llbc),
                }
            })
            .collect(),
    )
}

pub(in crate::front::mir) fn write_field_path(
    slot: &mut LocalAddress,
    path: &[usize],
    value: &AddressValue,
    direct: bool,
    referent: Option<AddressReferent>,
) -> bool {
    if path.is_empty() {
        return false;
    }
    let changed = write_slot_path(&mut slot.slots, path, value, direct, referent);
    let (bits, condition) = fold_slots(&slot.slots);
    let invariant = folded_invariant(&slot.slots);
    let folded = slot.bits != bits || slot.condition != condition || slot.invariant != invariant;
    slot.bits = bits;
    slot.condition = condition;
    slot.invariant = invariant;
    changed || folded
}

pub(in crate::front::mir) fn write_slot_path(
    slots: &mut Vec<FieldSlot>,
    path: &[usize],
    value: &AddressValue,
    direct: bool,
    referent: Option<AddressReferent>,
) -> bool {
    let Some((&index, rest)) = path.split_first() else {
        return false;
    };
    if rest.is_empty() {
        return write_leaf_slot(slots, index, value, direct, referent);
    }
    if let Some(field) = slots.iter_mut().find(|field| field.index == index) {
        let changed = write_slot_path(&mut field.slots, rest, value, direct, referent);
        refold_field(field);
        return changed;
    }
    let mut field = FieldSlot {
        index,
        bits: 0,
        condition: 0,
        invariant: false,
        slots: Vec::new(),
        direct: false,
        referent: None,
    };
    let changed = write_slot_path(&mut field.slots, rest, value, direct, referent);
    refold_field(&mut field);
    slots.push(field);
    changed
}

pub(in crate::front::mir) fn refold_field(field: &mut FieldSlot) {
    if field.slots.is_empty() {
        return;
    }
    let (bits, condition) = fold_slots(&field.slots);
    field.bits = bits;
    field.condition = condition;
    field.invariant = folded_invariant(&field.slots);
    field.direct = false;
    field.referent = None;
}

pub(in crate::front::mir) fn write_leaf_slot(
    slots: &mut Vec<FieldSlot>,
    index: usize,
    value: &AddressValue,
    direct: bool,
    referent: Option<AddressReferent>,
) -> bool {
    if let Some(field) = slots.iter_mut().find(|field| field.index == index) {
        let changed = field.bits != value.bits
            || field.condition != value.condition
            || field.invariant != value.invariant
            || field.direct != direct
            || field.referent != referent
            || !field.slots.is_empty();
        field.bits = value.bits;
        field.condition = value.condition;
        field.invariant = value.invariant;
        field.direct = direct;
        field.referent = referent;
        // A scalar store replaces the aggregate that field held.
        field.slots.clear();
        return changed;
    }
    slots.push(FieldSlot {
        index,
        bits: value.bits,
        condition: value.condition,
        invariant: value.invariant,
        slots: Vec::new(),
        direct,
        referent,
    });
    true
}

pub(in crate::front::mir) fn copied_aggregate_slots(
    rvalue: Option<&Rvalue>,
    depths: &[LocalAddress],
    llbc: &Llbc,
) -> Option<Vec<FieldSlot>> {
    let Rvalue::Use(op, _) = rvalue? else {
        return None;
    };
    let place = match op {
        Operand::Copy(place) | Operand::Move(place) => place,
        Operand::Const(_) => return None,
    };
    // `let inner = outer.0` where `outer.0` is `(p as usize, 0)`.
    // The folded bits of that field would taint the clean element.
    let slots = nested_slots_of_place(place, depths, llbc)?;
    if slots.is_empty() { None } else { Some(slots) }
}

pub(in crate::front::mir) fn mark_local_address(
    llbc: &Llbc,
    depths: &mut Vec<LocalAddress>,
    place: &Place,
    value: AddressValue,
    rvalue: Option<&Rvalue>,
    projections: &mut Vec<(u64, String)>,
) -> bool {
    let index = place_index_address(place, depths, llbc);
    let mut value = value;
    if index.bits != 0
        || index.condition > 0
        || (place_index_is_dynamic(place) && value.condition > 0)
    {
        // A dynamic slot can select more than one comparison.
        value.condition = SPILL_CONDITION_MANY;
        value.invariant = false;
    }
    let Some(dest) = spill_place_root_local(place) else {
        return false;
    };
    if matches!(place.kind, PlaceKind::Local(_)) {
        projections.retain(|(id, _)| *id != dest);
        let slots = aggregate_slots(rvalue, place, depths, llbc)
            .or_else(|| copied_aggregate_slots(rvalue, depths, llbc))
            .or_else(|| repeat_slots(rvalue, depths, llbc));
        let split = slots.is_some();
        let slots = slots.unwrap_or_default();
        let invariant = if split {
            folded_invariant(&slots)
        } else {
            value.invariant
        };
        let tainted = value.bits != 0 || value.condition > 0 || slots.iter().any(field_is_tainted);
        let direct = !split
            && value.bits & 1 != 0
            && rvalue.is_some_and(|rv| rvalue_is_direct_pointer(rv, depths, llbc, Some(&place.ty)));
        // `q = &bits` while `bits` is still clean. Dropping `q` before
        // `rvalue_referent` records the name would make a later
        // `bits = p as usize` invisible through `*q`.
        // A tuple is not one referent. `pair = (q,)` records `q`'s name
        // on field 0 (`aggregate_slots`). A clean aggregate stays
        // split so `q = &pair.0` can name that leaf (`place_referent`).
        let referent = if split {
            None
        } else {
            rvalue.and_then(|rv| rvalue_referent(rv, depths, llbc, Some(&place.ty)))
        };
        // `s = &array as &[T]` is clean apart from this length. Dropping
        // `s` would make `Len(*s)` look untracked.
        let length = if split {
            None
        } else {
            rvalue.and_then(|rv| rvalue_length_metadata(rv, depths, llbc))
        };
        if !tainted && referent.is_none() && !split && length.is_none() {
            let removed = depths.iter().any(|slot| slot.local == dest);
            depths.retain(|slot| slot.local != dest);
            return removed;
        }
        if let Some(slot) = depths.iter_mut().find(|slot| slot.local == dest) {
            let changed = slot.bits != value.bits
                || slot.condition != value.condition
                || slot.invariant != invariant
                || slot.split != split
                || slot.slots != slots
                || slot.direct != direct
                || slot.referent != referent
                || slot.length != length;
            slot.bits = value.bits;
            slot.condition = value.condition;
            slot.invariant = invariant;
            slot.split = split;
            slot.slots = slots;
            slot.direct = direct;
            slot.referent = referent;
            slot.length = length;
            return changed;
        }
        depths.push(LocalAddress {
            local: dest,
            bits: value.bits,
            condition: value.condition,
            invariant,
            split,
            slots,
            direct,
            referent,
            length,
        });
        return true;
    }
    let field_direct = value.bits & 1 != 0
        && rvalue.is_some_and(|rv| rvalue_is_direct_pointer(rv, depths, llbc, Some(&place.ty)));
    let field_referent = rvalue.and_then(|rv| rvalue_referent(rv, depths, llbc, Some(&place.ty)));
    let field_path = constant_field_path(place, llbc);
    if depths.iter().any(|slot| slot.local == dest && slot.split) {
        if let Some((root, path)) = &field_path
            && *root == dest
            && !path.is_empty()
            && let Some(slot) = depths.iter_mut().find(|slot| slot.local == dest)
        {
            // `outer.0.0 = 0` updates that leaf and refolds its parents.
            // Collapsing the tree would keep the old folded address.
            return write_field_path(slot, path, &value, field_direct, field_referent);
        }
        if let Some(slot) = depths.iter_mut().find(|slot| slot.local == dest) {
            slot.split = false;
            slot.slots.clear();
            slot.length = None;
        }
    }
    if value.condition > 0 {
        let count = note_projected_condition(projections, dest, projection_key(place));
        value.condition = value.condition.max(count);
    }
    if value.bits == 0 && value.condition == 0 {
        return false;
    }
    if let Some(slot) = depths.iter_mut().find(|slot| slot.local == dest) {
        let added = value.bits & !slot.bits;
        let added_condition = value.condition > slot.condition;
        let invariant = merged_invariant(
            slot.condition,
            slot.invariant,
            value.condition,
            value.invariant,
        );
        let changed_invariant = slot.invariant != invariant;
        let cleared_direct = slot.direct;
        let cleared_referent = slot.referent.is_some();
        let cleared_length = slot.length.is_some();
        slot.bits |= value.bits;
        slot.condition = slot.condition.max(value.condition);
        slot.invariant = invariant;
        slot.split = false;
        slot.slots.clear();
        slot.direct = false;
        slot.referent = None;
        slot.length = None;
        return added != 0
            || added_condition
            || cleared_direct
            || changed_invariant
            || cleared_referent
            || cleared_length;
    }
    let mut local = plain_local(dest, value.bits, value.condition);
    local.invariant = value.invariant;
    depths.push(local);
    true
}

pub(in crate::front::mir) fn indirect_target_address(
    func: &CallFunc,
    depths: &[LocalAddress],
    llbc: &Llbc,
) -> AddressValue {
    match func {
        CallFunc::Dynamic(op, _) => operand_address(op, depths, llbc),
        CallFunc::Regular(reg) => match &reg.kind {
            CallKind::Ptr(value) => value_address(value, depths, 0, llbc),
            _ => AddressValue {
                bits: 0,
                condition: 0,
                overflows: false,
                invariant: false,
            },
        },
        CallFunc::Unknown => AddressValue {
            bits: 0,
            condition: 0,
            overflows: false,
            invariant: false,
        },
    }
}

pub(in crate::front::mir) fn value_address(
    value: &serde_json::Value,
    depths: &[LocalAddress],
    depth: u8,
    llbc: &Llbc,
) -> AddressValue {
    if depth > 8 {
        return AddressValue {
            bits: 0,
            condition: 0,
            overflows: true,
            invariant: false,
        };
    }
    if let Ok(op) = serde_json::from_value::<Operand>(value.clone()) {
        return operand_address(&op, depths, llbc);
    }
    if let Ok(place) = serde_json::from_value::<Place>(value.clone()) {
        return place_address(&place, depths, llbc);
    }
    let mut bits = 0;
    let mut condition = 0;
    let mut overflows = false;
    let mut saw_condition = false;
    let mut invariant = true;
    let children: Vec<&serde_json::Value> = match value {
        serde_json::Value::Array(items) => items.iter().collect(),
        serde_json::Value::Object(map) => map.values().collect(),
        _ => {
            return AddressValue {
                bits: 0,
                condition: 0,
                overflows: false,
                invariant: false,
            };
        }
    };
    for child in children {
        let value = value_address(child, depths, depth + 1, llbc);
        bits |= value.bits;
        condition = condition.max(value.condition);
        overflows |= value.overflows;
        if value.condition > 0 {
            saw_condition = true;
            invariant &= value.invariant;
        }
    }
    AddressValue {
        bits,
        condition,
        overflows,
        invariant: saw_condition && invariant && !overflows,
    }
}

/// Field slots of an aggregate passed by value. Empty when the operand
/// is a scalar. The callee reads `.1` of `(p as usize, 0)` as zero.
/// A field referent is lifted onto that field and the caller's local
/// id is dropped (`lift_referent_slots`).
pub(in crate::front::mir) fn operand_split_slots(
    op: &Operand,
    depths: &[LocalAddress],
    llbc: &Llbc,
) -> Option<(Vec<FieldSlot>, bool)> {
    let place = match op {
        Operand::Copy(place) | Operand::Move(place) => place,
        Operand::Const(_) => return None,
    };
    let slots = nested_slots_of_place(place, depths, llbc)?;
    if slots.is_empty() {
        None
    } else {
        Some(lift_referent_slots(&slots, depths))
    }
}

/// The callee's `*pair.0` shifts these bits. The caller's local id is
/// not a local in the callee.
pub(in crate::front::mir) fn lift_referent_slots(
    slots: &[FieldSlot],
    depths: &[LocalAddress],
) -> (Vec<FieldSlot>, bool) {
    let mut overflows = false;
    let lifted = slots
        .iter()
        .map(|slot| {
            let (field, field_overflows) = lift_referent_field(slot, depths);
            overflows |= field_overflows;
            field
        })
        .collect();
    (lifted, overflows)
}

pub(in crate::front::mir) fn lift_referent_field(
    slot: &FieldSlot,
    depths: &[LocalAddress],
) -> (FieldSlot, bool) {
    let (slots, mut overflows) = lift_referent_slots(&slot.slots, depths);
    let mut bits = slot.bits;
    let mut condition = slot.condition;
    let mut invariant = slot.invariant;
    let mut direct = slot.direct && slot.referent.is_none();
    // `((q,),)` lifts `q` into the inner field. The outer field still
    // has its pre-lift bits (`fold_slots` would then see zero), so
    // refold the lifted children before the caller's fold.
    if !slots.is_empty() {
        let (folded_bits, folded_condition) = fold_slots(&slots);
        bits = folded_bits;
        condition = folded_condition;
        invariant = folded_invariant(&slots);
        direct = false;
    }
    if let Some(referent) = &slot.referent {
        let lifted = lift_referent_value(
            AddressValue {
                bits,
                condition,
                overflows: false,
                invariant,
            },
            referent,
            depths,
        );
        bits = lifted.bits;
        condition = lifted.condition;
        invariant = lifted.invariant;
        overflows |= lifted.overflows;
    }
    (
        FieldSlot {
            index: slot.index,
            bits,
            condition,
            invariant,
            slots,
            direct,
            referent: None,
        },
        overflows,
    )
}

/// `aliases[i] = q` does not name one element. A constant `Field` or
/// `Index` on a split local updates that leaf (`write_field_path`).
/// Anything else clears the slots (`mark_local_address`) and would
/// drop a referent that still holds no address bits.
pub(in crate::front::mir) fn untracked_projection_carries_referent(
    llbc: &Llbc,
    depths: &[LocalAddress],
    place: &Place,
    rvalue: Option<&Rvalue>,
) -> bool {
    if matches!(place.kind, PlaceKind::Local(_)) {
        return false;
    }
    let Some(dest) = spill_place_root_local(place) else {
        return false;
    };
    if let Some((root, path)) = constant_field_path(place, llbc)
        && root == dest
        && !path.is_empty()
        && depths.iter().any(|slot| slot.local == dest && slot.split)
    {
        return false;
    }
    let stored =
        rvalue.is_some_and(|rv| rvalue_carries_referent(rv, depths, llbc, Some(&place.ty)));
    let cleared = depths
        .iter()
        .any(|slot| slot.local == dest && slot.split && slots_have_referent(&slot.slots));
    stored || cleared
}

/// `q` itself, or a value that nests `q`. A cast that keeps the name
/// is already `rvalue_referent`.
pub(in crate::front::mir) fn rvalue_carries_referent(
    rvalue: &Rvalue,
    depths: &[LocalAddress],
    llbc: &Llbc,
    dest_ty: Option<&TyRef>,
) -> bool {
    if rvalue_referent(rvalue, depths, llbc, dest_ty).is_some() {
        return true;
    }
    match rvalue {
        Rvalue::Use(op, _) | Rvalue::Repeat { operand: op, .. } => {
            operand_referent(op, depths, llbc).is_some()
                || slots_have_referent(&operand_nested_slots(op, depths, llbc))
        }
        Rvalue::Aggregate(_, ops) => !matches!(
            fold_operand_referents(ops, depths, llbc),
            FoldedReferent::None
        ),
        _ => false,
    }
}

/// `q` names `bits` or `pair.0` and stores none of its address bits.
/// The callee receives `q`, one dereference above that place
/// (`referent_value`, `lift_address_bits`). The caller's path stays
/// behind.
pub(in crate::front::mir) fn address_through_referent(
    op: &Operand,
    value: AddressValue,
    depths: &[LocalAddress],
    llbc: &Llbc,
) -> AddressValue {
    let Some(referent) = operand_referent(op, depths, llbc) else {
        return value;
    };
    lift_referent_value(value, &referent, depths)
}

/// One dereference above `referent`'s current value. The caller's path
/// is not a local in the callee.
pub(in crate::front::mir) fn lift_referent_value(
    value: AddressValue,
    referent: &AddressReferent,
    depths: &[LocalAddress],
) -> AddressValue {
    let referred = referent_value(depths, referent);
    let (lifted, overflows) = lift_address_bits(referred.bits);
    let condition = if value.condition > 0 && referred.condition > 0 {
        value
            .condition
            .saturating_add(referred.condition)
            .min(SPILL_CONDITION_MANY)
    } else {
        value.condition.max(referred.condition)
    };
    AddressValue {
        bits: value.bits | lifted,
        condition,
        overflows: value.overflows || referred.overflows || overflows,
        invariant: merged_invariant(
            value.condition,
            value.invariant,
            referred.condition,
            referred.invariant,
        ),
    }
}

pub(in crate::front::mir) fn call_address_escape(
    llbc: &Llbc,
    call: &CallPayload,
    depths: &[LocalAddress],
    walk: &mut AddressEscapeWalk,
) -> AddressEscape {
    let mut arg_overflows = false;
    let entry: Vec<LocalAddress> = call
        .args
        .iter()
        .enumerate()
        .filter_map(|(index, op)| {
            // `q = &bits` while `bits` is clean leaves `q` with no
            // address bits. `bits = p as usize; read(q)` still passes
            // that address, one step above `bits`.
            let mut value = operand_address(op, depths, llbc);
            value = address_through_referent(op, value, depths, llbc);
            let split = operand_split_slots(op, depths, llbc);
            if let Some((_, overflows)) = &split {
                arg_overflows |= *overflows;
            }
            arg_overflows |= value.overflows;
            let slot_tainted = split
                .as_ref()
                .is_some_and(|(slots, _)| slots.iter().any(field_is_tainted));
            (value.bits != 0 || value.condition > 0 || slot_tainted).then_some({
                let mut local = plain_local(index as u64 + 1, value.bits, value.condition);
                local.direct = operand_is_direct_pointer(op, depths, llbc) && value.bits & 1 != 0;
                local.invariant = value.invariant;
                // `(p as usize, 0).1` is zero in the callee. The slots
                // describe that value. A referent names a caller local
                // and stays behind; `address_through_referent` and
                // `lift_referent_slots` already lifted its depths.
                if let Some((slots, _)) = split {
                    local.split = true;
                    local.slots = slots;
                    local.direct = false;
                }
                local
            })
        })
        .collect();
    if arg_overflows {
        return unclassified_address_escape();
    }
    // `fn_table[p == null]()` has no tainted argument. The selected
    // pointer still carries the address (`CallFunc::Dynamic`,
    // `CallKind::Ptr`).
    let target = indirect_target_address(&call.func, depths, llbc);
    if target.bits != 0 || target.condition > 0 || target.overflows {
        return unclassified_address_escape();
    }
    if entry.is_empty() {
        return clean_address_escape();
    }
    let CallFunc::Regular(reg) = &call.func else {
        return unclassified_address_escape();
    };
    match &reg.kind {
        CallKind::Fun(FunId::Regular { id }) => function_address_escape(llbc, *id, &entry, walk),
        CallKind::Fun(FunId::Other(_))
        | CallKind::Trait(_)
        | CallKind::Ptr(_)
        | CallKind::Unknown => unclassified_address_escape(),
    }
}

/// `drop(wrapper)` sees a field that names `bits` (`FieldSlot::referent`).
/// `fold_slots` leaves that name out of `wrapper`'s bits, so the gate
/// lifts it (`lift_referent_slots`) before `drop_in_place`. A parent
/// refolds the lifted child (`lift_referent_field`), so `((q,),)`
/// carries the same bits as `(q,)`. The place's own referent is a
/// different pointer and is lifted again (`lift_referent_value`).
pub(in crate::front::mir) fn dropped_address(
    place: &Place,
    depths: &[LocalAddress],
    llbc: &Llbc,
) -> AddressValue {
    let mut value = place_address(place, depths, llbc);
    if let Some(slots) = nested_slots_of_place(place, depths, llbc) {
        let (lifted, overflows) = lift_referent_slots(&slots, depths);
        let (bits, condition) = fold_slots(&lifted);
        let invariant = folded_invariant(&lifted);
        let merged = merged_invariant(value.condition, value.invariant, condition, invariant);
        value.bits |= bits;
        value.condition = value.condition.max(condition);
        value.invariant = merged;
        value.overflows |= overflows;
    }
    if let Some(referent) = reference_referent(place, depths, llbc) {
        value = lift_referent_value(value, &referent, depths);
    }
    value
}

/// `drop_in_place` receives a pointer to the dropped place, one step
/// above each depth that place can hold. Comparisons in the place are
/// on that pointer, so glue can publish them.
pub(in crate::front::mir) fn drop_address_escape(
    llbc: &Llbc,
    fn_ptr: &RegularCall,
    bits: u64,
    condition: u8,
    invariant: bool,
    walk: &mut AddressEscapeWalk,
) -> AddressEscape {
    let (entry_bits, overflow) = lift_address_bits(bits);
    if overflow {
        return unclassified_address_escape();
    }
    if entry_bits == 0 && condition == 0 {
        return clean_address_escape();
    }
    match &fn_ptr.kind {
        CallKind::Fun(FunId::Regular { id }) => {
            let mut local = plain_local(1, entry_bits, condition);
            // `p == null` takes the same branch in the glue. `p < 0`
            // does not: `plain_local` would drop that distinction.
            local.invariant = invariant;
            function_address_escape(llbc, *id, &[local], walk)
        }
        CallKind::Fun(FunId::Other(_))
        | CallKind::Trait(_)
        | CallKind::Ptr(_)
        | CallKind::Unknown => unclassified_address_escape(),
    }
}

/// `SAVED = bits` and `SAVED.field = bits` write a global.
pub(in crate::front::mir) fn place_rooted_at_global(place: &Place) -> bool {
    match &place.kind {
        PlaceKind::Global { .. } => true,
        PlaceKind::Projection(base, _) => place_rooted_at_global(base),
        _ => false,
    }
}

/// `*p = x` and `(*p).field = x` write through a pointer.
pub(in crate::front::mir) fn place_stores_through_pointer(place: &Place) -> bool {
    match &place.kind {
        PlaceKind::Projection(_, elem) if projection_is_deref(elem) => true,
        PlaceKind::Projection(base, _) => place_stores_through_pointer(base),
        _ => false,
    }
}

/// `q = p` keeps the spill pointer. A cast keeps it when the
/// destination holds every address bit, and so does `&*p`. Arithmetic
/// and `p as u8` do not: `*q` then reads a value selected by those bits.
pub(in crate::front::mir) fn rvalue_is_direct_pointer(
    rvalue: &Rvalue,
    depths: &[LocalAddress],
    llbc: &Llbc,
    dest_ty: Option<&TyRef>,
) -> bool {
    match rvalue {
        Rvalue::Use(op, _) => operand_is_direct_pointer(op, depths, llbc),
        Rvalue::Cast(kind, op, target_ty) => {
            operand_is_direct_pointer(op, depths, llbc)
                && cast_preserves_spill_address(kind, Some(target_ty), llbc)
        }
        Rvalue::UnaryOp(op, operand) if unary_op_is_cast(op) => {
            operand_is_direct_pointer(operand, depths, llbc)
                && cast_preserves_spill_address(op, dest_ty, llbc)
        }
        Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
            reborrow_of_direct(place, depths, llbc)
        }
        _ => false,
    }
}

/// `p as usize` and `p as *const u8` still name the spill allocation.
/// `p as u8` keeps the low byte. A float, `Unsize`, and a cast this
/// walk cannot classify do not preserve the address.
pub(in crate::front::mir) fn cast_preserves_spill_address(
    kind: &serde_json::Value,
    target_ty: Option<&TyRef>,
    llbc: &Llbc,
) -> bool {
    let kind = kind.get("Cast").unwrap_or(kind);
    let from_pair = cast_pair_dest(kind)
        .map(|ty| json_type_holds_full_address(ty, llbc) || scalar_ty_holds_full_address(ty));
    let from_target = target_ty.map(|ty| type_holds_full_address(ty, llbc));
    match (from_pair, from_target) {
        (Some(pair), Some(target)) => pair && target,
        (Some(proven), None) | (None, Some(proven)) => {
            proven && (from_pair.is_some() || cast_kind_is_address_cast(kind))
        }
        (None, None) => false,
    }
}

/// Dest type of a dest-only `CastKind` (`Remove the target types of casts`).
/// `RawPtr` / `PtrWithExposedProvenance` carry a `Ty`; `Scalar` a `ScalarTy`.
pub(in crate::front::mir) fn cast_pair_dest(
    kind: &serde_json::Value,
) -> Option<&serde_json::Value> {
    let obj = kind.as_object()?;
    obj.get("RawPtr")
        .or_else(|| obj.get("Scalar"))
        .or_else(|| obj.get("PtrWithExposedProvenance"))
}

/// Integer `ScalarTy` at least as wide as the target word.
pub(in crate::front::mir) fn scalar_ty_holds_full_address(ty: &serde_json::Value) -> bool {
    let Some(int) = ty.get("Integer") else {
        return false;
    };
    let Some(name) = int
        .get("Signed")
        .or_else(|| int.get("Unsigned"))
        .and_then(serde_json::Value::as_str)
    else {
        return false;
    };
    int_scalar_width_covers_word(name, crate::layout::target_word_size())
}

/// Integer storage at least as wide as the pointer (`rbuiltin.py` `gen_cast`
/// preserves the value through primitive widening).
pub(in crate::front::mir) fn int_scalar_width_covers_word(name: &str, word: usize) -> bool {
    let width = match name {
        "I8" | "U8" => 1,
        "I16" | "U16" => 2,
        "I32" | "U32" => 4,
        "I64" | "U64" => 8,
        "I128" | "U128" => 16,
        "Isize" | "Usize" => word,
        _ => return false,
    };
    width >= word
}

pub(in crate::front::mir) fn cast_kind_is_address_cast(kind: &serde_json::Value) -> bool {
    kind.as_str().is_some_and(|tag| {
        matches!(
            tag,
            "Scalar" | "RawPtr" | "PtrExposeProvenance" | "PtrWithExposedProvenance"
        )
    }) || kind.as_object().is_some_and(|obj| {
        obj.contains_key("Scalar")
            || obj.contains_key("RawPtr")
            || obj.contains_key("PtrExposeProvenance")
            || obj.contains_key("PtrWithExposedProvenance")
    })
}

/// `Rvalue::Cast("PtrToPtr", …)` or a `UnaryOp` `{"Cast": "PtrToPtr"}`.
/// rustc may coerce `&mut T` to `*mut T` with this cast.
pub(in crate::front::mir) fn cast_kind_is_ptr_to_ptr(kind: &serde_json::Value) -> bool {
    let kind = kind.get("Cast").unwrap_or(kind);
    kind.as_str() == Some("PtrToPtr")
        || kind
            .as_object()
            .is_some_and(|obj| obj.contains_key("PtrToPtr"))
}

/// A thin pointer is one word. An integer holds the address when it is
/// at least that wide. `target_word_size` is the pointer width.
pub(in crate::front::mir) fn type_holds_full_address(ty: &TyRef, llbc: &Llbc) -> bool {
    let word = crate::layout::target_word_size() as u64;
    let Some(size) = tyref_exact_layout_size(ty, llbc) else {
        return false;
    };
    if size < word {
        return false;
    }
    let Some(obj) = tyref_node(ty, llbc)
        .and_then(|node| strip_ty_indirections(node, llbc))
        .and_then(serde_json::Value::as_object)
    else {
        return false;
    };
    if obj.contains_key("RawPtr") || obj.contains_key("Ref") {
        return size == word;
    }
    obj.get("Scalar")
        .and_then(serde_json::Value::as_object)
        .is_some_and(|scalar| scalar.contains_key("Integer"))
}

pub(in crate::front::mir) fn json_type_holds_full_address(
    ty: &serde_json::Value,
    llbc: &Llbc,
) -> bool {
    serde_json::from_value::<TyRef>(ty.clone()).is_ok_and(|ty| type_holds_full_address(&ty, llbc))
}

/// `&*p` names the spill allocation again. `&p` names the local that
/// holds the pointer.
pub(in crate::front::mir) fn reborrow_of_direct(
    place: &Place,
    depths: &[LocalAddress],
    llbc: &Llbc,
) -> bool {
    let PlaceKind::Projection(base, elem) = &place.kind else {
        return false;
    };
    projection_is_deref(elem) && local_is_direct_pointer(base, depths, llbc)
}

pub(in crate::front::mir) fn operand_is_direct_pointer(
    op: &Operand,
    depths: &[LocalAddress],
    llbc: &Llbc,
) -> bool {
    let place = match op {
        Operand::Copy(place) | Operand::Move(place) => place,
        Operand::Const(_) => return false,
    };
    local_is_direct_pointer(place, depths, llbc)
}

/// A bare local, or a field / constant index whose slot is still the
/// spill pointer. `*pair.0` then loads the pointee. An offset stored in
/// the field does not qualify.
pub(in crate::front::mir) fn local_is_direct_pointer(
    place: &Place,
    depths: &[LocalAddress],
    llbc: &Llbc,
) -> bool {
    if let PlaceKind::Local(id) = &place.kind {
        return depths
            .iter()
            .any(|slot| slot.local == *id && slot.direct && !slot.split && slot.bits & 1 != 0);
    }
    let Some((root, path)) = constant_field_path(place, llbc) else {
        return false;
    };
    if path.is_empty() {
        return false;
    }
    lookup_field_path(depths, root, &path).is_some_and(|field| field.direct && field.bits & 1 != 0)
}

/// `&p` names `p` even when `p` holds nothing yet. `&pair.0` and
/// `&arr[0]` name that field (`constant_field_path`). `&*q` names the
/// same place `q` does. `&*p` on the spill pointer names no local.
pub(in crate::front::mir) fn place_referent(
    place: &Place,
    depths: &[LocalAddress],
    llbc: &Llbc,
) -> Option<AddressReferent> {
    match &place.kind {
        PlaceKind::Local(id) => Some(AddressReferent {
            local: *id,
            path: Vec::new(),
        }),
        PlaceKind::Projection(base, elem) if projection_is_deref(elem) => {
            reference_referent(base, depths, llbc)
        }
        _ => {
            let (root, path) = constant_field_path(place, llbc)?;
            if path.is_empty() {
                None
            } else {
                Some(AddressReferent { local: root, path })
            }
        }
    }
}

/// The place a bare reference names. `pair.0` names the same place
/// when that field recorded it (`nested_field_address`).
pub(in crate::front::mir) fn reference_referent(
    place: &Place,
    depths: &[LocalAddress],
    llbc: &Llbc,
) -> Option<AddressReferent> {
    match &place.kind {
        PlaceKind::Local(id) => depths
            .iter()
            .find(|slot| slot.local == *id)
            .and_then(|slot| slot.referent.clone()),
        // `pair.0` names the same place `q` did when `pair = (q,)`.
        PlaceKind::Projection(_, _) => {
            if let Some(referent) =
                nested_field_address(place, depths, llbc).and_then(|field| field.referent.clone())
            {
                return Some(referent);
            }
            // `u.q` overlaps every field. The union local holds one
            // folded referent (`rvalue_referent`).
            union_folded_referent(place, depths, llbc)
        }
        _ => None,
    }
}

/// The value `referent` names now. An empty path is that local. A
/// field path is that leaf's stored bits, not one more dereference.
/// A path this walk no longer tracks overflows: a later read would
/// miss a store into the leaf.
pub(in crate::front::mir) fn referent_value(
    depths: &[LocalAddress],
    referent: &AddressReferent,
) -> AddressValue {
    if referent.path.is_empty() {
        return AddressValue {
            bits: depth_bits(depths, referent.local),
            condition: local_condition(depths, referent.local),
            overflows: false,
            invariant: local_invariant(depths, referent.local),
        };
    }
    match lookup_field_path(depths, referent.local, &referent.path) {
        Some(field) => AddressValue {
            bits: field.bits,
            condition: field.condition,
            overflows: false,
            invariant: field.invariant,
        },
        None => AddressValue {
            bits: 0,
            condition: 0,
            overflows: true,
            invariant: false,
        },
    }
}

pub(in crate::front::mir) fn operand_referent(
    op: &Operand,
    depths: &[LocalAddress],
    llbc: &Llbc,
) -> Option<AddressReferent> {
    match op {
        Operand::Copy(place) | Operand::Move(place) => reference_referent(place, depths, llbc),
        Operand::Const(_) => None,
    }
}

/// `q = &p` and `r = q` name `p`. `q as *mut u64` keeps that when the
/// pointee still covers `p`. `q as *mut u8` does not: a byte store
/// leaves the rest of `p` holding the address.
pub(in crate::front::mir) fn rvalue_referent(
    rvalue: &Rvalue,
    depths: &[LocalAddress],
    llbc: &Llbc,
    dest_ty: Option<&TyRef>,
) -> Option<AddressReferent> {
    match rvalue {
        Rvalue::Use(op, _) => operand_referent(op, depths, llbc),
        Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
            place_referent(place, depths, llbc)
        }
        Rvalue::Cast(kind, op, target_ty)
            if cast_preserves_spill_address(kind, Some(target_ty), llbc)
                && cast_covers_referent_pointee(op, Some(target_ty), kind, llbc) =>
        {
            operand_referent(op, depths, llbc)
        }
        Rvalue::UnaryOp(op, operand)
            if unary_op_is_cast(op)
                && cast_preserves_spill_address(op, dest_ty, llbc)
                && cast_covers_referent_pointee(operand, dest_ty, op, llbc) =>
        {
            operand_referent(operand, depths, llbc)
        }
        // `U { q }` keeps `q`'s name on the local. Per-field slots would
        // show the other field as clean (`aggregate_slots`).
        Rvalue::Aggregate(kind, ops) if aggregate_kind_is_union(kind, llbc) => {
            match fold_operand_referents(ops, depths, llbc) {
                FoldedReferent::One(referent) => Some(referent),
                FoldedReferent::None | FoldedReferent::Overflow => None,
            }
        }
        _ => None,
    }
}

/// Past this, `[q; N]` stays unlowered when `q` names a place.
/// `repeat_slots` would otherwise copy that referent onto every index.
pub(in crate::front::mir) const REPEAT_SLOT_LIMIT: usize = 32;

pub(in crate::front::mir) enum FoldedReferent {
    None,
    One(AddressReferent),
    Overflow,
}

/// One shared name, or [`FoldedReferent::Overflow`] when the operands
/// name more than one place or hide a name inside a field.
pub(in crate::front::mir) fn fold_operand_referents(
    ops: &[Operand],
    depths: &[LocalAddress],
    llbc: &Llbc,
) -> FoldedReferent {
    let mut found = None;
    for op in ops {
        if slots_have_referent(&operand_nested_slots(op, depths, llbc)) {
            return FoldedReferent::Overflow;
        }
        let Some(referent) = operand_referent(op, depths, llbc) else {
            continue;
        };
        match &found {
            None => found = Some(referent),
            Some(prev) if prev == &referent => {}
            Some(_) => return FoldedReferent::Overflow,
        }
    }
    match found {
        Some(referent) => FoldedReferent::One(referent),
        None => FoldedReferent::None,
    }
}

pub(in crate::front::mir) fn slots_have_referent(slots: &[FieldSlot]) -> bool {
    slots
        .iter()
        .any(|slot| slot.referent.is_some() || slots_have_referent(&slot.slots))
}

/// `[q; N]` when `N` is a literal up to [`REPEAT_SLOT_LIMIT`].
pub(in crate::front::mir) fn repeat_element_count(
    llbc: &Llbc,
    count: &serde_json::Value,
) -> Option<usize> {
    let decoded = decode_constant(llbc, count).ok()?;
    let n = match const_lit_from_decoded(decoded)? {
        ConstLit::UInt(n) => n,
        ConstLit::Int(n) if n >= 0 => n as u64,
        _ => return None,
    };
    let n = usize::try_from(n).ok()?;
    if n > REPEAT_SLOT_LIMIT {
        return None;
    }
    Some(n)
}

/// Each element of `[q; N]` keeps `q`'s referent (`operand_referent`).
/// `*aliases[i]` then sees a later store into that place.
pub(in crate::front::mir) fn repeat_slots(
    rvalue: Option<&Rvalue>,
    depths: &[LocalAddress],
    llbc: &Llbc,
) -> Option<Vec<FieldSlot>> {
    let Rvalue::Repeat {
        operand: op, count, ..
    } = rvalue?
    else {
        return None;
    };
    let n = repeat_element_count(llbc, count)?;
    let value = operand_address(op, depths, llbc);
    let referent = operand_referent(op, depths, llbc);
    let nested = operand_nested_slots(op, depths, llbc);
    let direct = operand_is_direct_pointer(op, depths, llbc) && value.bits & 1 != 0;
    Some(
        (0..n)
            .map(|index| FieldSlot {
                index,
                bits: value.bits,
                condition: value.condition,
                invariant: value.invariant,
                slots: nested.clone(),
                direct,
                referent: referent.clone(),
            })
            .collect(),
    )
}

pub(in crate::front::mir) fn place_projection_root(place: &Place) -> &Place {
    let mut current = place;
    while let PlaceKind::Projection(base, _) = &current.kind {
        current = base;
    }
    current
}

/// A field of a union local that is not split. Every field shares the
/// referent recorded for the whole value (`rvalue_referent`).
pub(in crate::front::mir) fn union_folded_referent(
    place: &Place,
    depths: &[LocalAddress],
    llbc: &Llbc,
) -> Option<AddressReferent> {
    let root = place_projection_root(place);
    let PlaceKind::Local(id) = &root.kind else {
        return None;
    };
    if !tyref_is_union(&root.ty, llbc) {
        return None;
    }
    let (_, path) = constant_field_path(place, llbc)?;
    if path.is_empty() {
        return None;
    }
    let slot = depths.iter().find(|slot| slot.local == *id)?;
    if slot.split {
        return None;
    }
    slot.referent.clone()
}

/// A store through the cast result replaces the referenced local only
/// when the destination pointee is at least as wide as the source
/// pointee. `*mut u8` does not cover a `u64`. An integer cast has no
/// pointee, so it does not name the local.
pub(in crate::front::mir) fn cast_covers_referent_pointee(
    op: &Operand,
    target_ty: Option<&TyRef>,
    kind: &serde_json::Value,
    llbc: &Llbc,
) -> bool {
    let src_ty = match op {
        Operand::Copy(place) | Operand::Move(place) => &place.ty,
        Operand::Const(_) => return false,
    };
    let parsed_dst;
    let dst_ty = if let Some(ty) = target_ty {
        ty
    } else {
        // `UnaryOp` carries dest-only `{"Cast": {"RawPtr": dest_ty}}`.
        let kind = kind.get("Cast").unwrap_or(kind);
        let Some(json) = cast_pair_dest(kind) else {
            return false;
        };
        let Ok(ty) = serde_json::from_value::<TyRef>(json.clone()) else {
            return false;
        };
        parsed_dst = ty;
        &parsed_dst
    };
    let Some(src_pointee) = pointer_pointee_ty(src_ty, llbc) else {
        return false;
    };
    let Some(dst_pointee) = pointer_pointee_ty(dst_ty, llbc) else {
        return false;
    };
    let Some(src_size) = tyref_exact_layout_size(&src_pointee, llbc) else {
        return false;
    };
    let Some(dst_size) = tyref_exact_layout_size(&dst_pointee, llbc) else {
        return false;
    };
    dst_size >= src_size
}

/// One `Ref` or `RawPtr` layer. `*mut *mut u8` yields `*mut u8`.
pub(in crate::front::mir) fn pointer_pointee_ty(ty: &TyRef, llbc: &Llbc) -> Option<TyRef> {
    let node = strip_ty_indirections(tyref_node(ty, llbc)?, llbc)?;
    let obj = node.as_object()?;
    let pointee = if let Some(parts) = obj.get("RawPtr").and_then(serde_json::Value::as_array) {
        parts.first()?
    } else {
        let parts = obj.get("Ref").and_then(serde_json::Value::as_array)?;
        parts.get(1)?
    };
    serde_json::from_value(pointee.clone()).ok()
}

/// `*q` writes the place `q` names. `(*q).field` and `**r` do not: the
/// referent is one dereference of a pointer.
pub(in crate::front::mir) fn dereference_referent(
    place: &Place,
    depths: &[LocalAddress],
    llbc: &Llbc,
) -> Option<AddressReferent> {
    let PlaceKind::Projection(base, elem) = &place.kind else {
        return None;
    };
    if !projection_is_deref(elem) {
        return None;
    }
    reference_referent(base, depths, llbc)
}

/// The destination address was computed from the spill address. Bit 0
/// of the pointer is that address. `q = &p` holds it one step down, so
/// `*q = clean` overwrites the local. `*p = clean` on the spill pointer
/// itself is the pointee update.
pub(in crate::front::mir) fn store_through_derived_pointer(
    place: &Place,
    depths: &[LocalAddress],
    llbc: &Llbc,
) -> bool {
    match &place.kind {
        PlaceKind::Projection(base, elem) if projection_is_deref(elem) => {
            let ptr = place_address(base, depths, llbc);
            // A higher bit is the address after another dereference.
            // `place_address` already shifted the nested dereference.
            let derived = !local_is_direct_pointer(base, depths, llbc)
                && (ptr.bits & 1 != 0 || ptr.condition > 0 || ptr.overflows);
            derived || store_through_derived_pointer(base, depths, llbc)
        }
        PlaceKind::Projection(base, _) => store_through_derived_pointer(base, depths, llbc),
        _ => false,
    }
}

pub(in crate::front::mir) fn clean_address_value() -> AddressValue {
    AddressValue {
        bits: 0,
        condition: 0,
        overflows: false,
        invariant: false,
    }
}

pub(in crate::front::mir) fn overflow_address_value() -> AddressValue {
    AddressValue {
        bits: 0,
        condition: 0,
        overflows: true,
        invariant: false,
    }
}

pub(in crate::front::mir) enum SpillLenKind {
    Array,
    Slice,
}

/// `{"Array": [elem, len, ..]}` or `{"Slice": [elem, ..]}`.
pub(in crate::front::mir) fn spill_len_kind(ty: &TyRef, llbc: &Llbc) -> Option<SpillLenKind> {
    let node = strip_ty_indirections(tyref_node(ty, llbc)?, llbc)?;
    let obj = node.as_object()?;
    if obj.contains_key("Array") {
        Some(SpillLenKind::Array)
    } else if obj.contains_key("Slice") {
        Some(SpillLenKind::Slice)
    } else {
        None
    }
}

/// The place `Len` reads, or one pointer whose pointee is that place.
/// `[T; N]` and `&[T; N]` are the const length. `[T]` and `&[T]` are
/// the slice length.
pub(in crate::front::mir) fn place_spill_len_kind(
    place: &Place,
    llbc: &Llbc,
) -> Option<SpillLenKind> {
    spill_len_kind(&place.ty, llbc).or_else(|| {
        let pointee = pointer_pointee_ty(&place.ty, llbc)?;
        spill_len_kind(&pointee, llbc)
    })
}

/// Fat-pointer length lives on the pointer. `Len(*q)` reads `q`.
/// A field of an aggregate has no length slot, so that `Len` stays
/// unlowered.
pub(in crate::front::mir) fn place_length_metadata(
    place: &Place,
    depths: &[LocalAddress],
) -> Option<AddressValue> {
    let slot_place = match &place.kind {
        PlaceKind::Projection(base, elem) if projection_is_deref(elem) => base.as_ref(),
        _ => place,
    };
    let PlaceKind::Local(id) = &slot_place.kind else {
        return None;
    };
    depths
        .iter()
        .find(|slot| slot.local == *id)
        .and_then(|slot| slot.length)
}

/// `Len` of a fixed array is the const generic, including when an
/// element holds the spill address. `Len` of a slice is the length
/// recorded for that slice (`rvalue_length_metadata`). The payload's
/// address is not the length. Any other place stays unlowered: `Len`
/// is only defined for slices and arrays.
pub(in crate::front::mir) fn len_address(
    place: &Place,
    depths: &[LocalAddress],
    llbc: &Llbc,
) -> AddressValue {
    match place_spill_len_kind(place, llbc) {
        Some(SpillLenKind::Array) => clean_address_value(),
        Some(SpillLenKind::Slice) => {
            place_length_metadata(place, depths).unwrap_or_else(overflow_address_value)
        }
        None => overflow_address_value(),
    }
}

/// `Unsize` to a slice carries a const length. `&[T; N]` does too. A
/// copy of a slice pointer keeps the length already recorded on it.
/// A cast that is not `Unsize`, and a slice this walk never saw a
/// length for, record nothing.
pub(in crate::front::mir) fn rvalue_length_metadata(
    rvalue: &Rvalue,
    depths: &[LocalAddress],
    llbc: &Llbc,
) -> Option<AddressValue> {
    match rvalue {
        Rvalue::UnaryOp(op, _) if unary_op_is_cast(op) && cast_is_unsize(op) => {
            Some(clean_address_value())
        }
        Rvalue::Cast(kind, _, _) if cast_is_unsize(kind) => Some(clean_address_value()),
        Rvalue::Use(op, _) => operand_length_metadata(op, depths),
        Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
            ref_length_metadata(place, depths, llbc)
        }
        _ => None,
    }
}

pub(in crate::front::mir) fn operand_length_metadata(
    op: &Operand,
    depths: &[LocalAddress],
) -> Option<AddressValue> {
    match op {
        Operand::Copy(place) | Operand::Move(place) => place_length_metadata(place, depths),
        Operand::Const(_) => None,
    }
}

pub(in crate::front::mir) fn ref_length_metadata(
    place: &Place,
    depths: &[LocalAddress],
    llbc: &Llbc,
) -> Option<AddressValue> {
    match spill_len_kind(&place.ty, llbc) {
        Some(SpillLenKind::Array) => Some(clean_address_value()),
        Some(SpillLenKind::Slice) => place_length_metadata(place, depths),
        None => None,
    }
}

/// `{"Cast": {"Unsize": [src, dst, length]}}` or a bare `"Unsize"`.
/// The length operand is a const generic.
pub(in crate::front::mir) fn cast_is_unsize(kind: &serde_json::Value) -> bool {
    let kind = kind.get("Cast").unwrap_or(kind);
    kind.as_str().is_some_and(|tag| tag == "Unsize")
        || kind
            .as_object()
            .is_some_and(|obj| obj.contains_key("Unsize"))
}

pub(in crate::front::mir) fn rvalue_address(
    rvalue: &Rvalue,
    depths: &[LocalAddress],
    llbc: &Llbc,
) -> AddressValue {
    match rvalue {
        Rvalue::Use(op, _) | Rvalue::UnaryOp(_, op) | Rvalue::Cast(_, op, _) => {
            operand_address(op, depths, llbc)
        }
        Rvalue::BinaryOp(op, lhs, rhs) if binop_is_comparison(op) => {
            let left = operand_address(lhs, depths, llbc);
            let right = operand_address(rhs, depths, llbc);
            let mut overflows = left.overflows || right.overflows;
            // `install_raw_scalar_address_call` rewrites the spilled
            // borrow and leaves an already-raw pointer alone. `p == q`
            // then answers false where the interpreter answered true.
            // A null constant compares equal to neither address.
            // `(p as usize) & MASK == 0` reads the low bits of whichever
            // address this call used.
            if (left.bits != 0 || right.bits != 0)
                && !comparison_with_null(lhs, rhs, &left, &right, depths, llbc)
            {
                overflows = true;
            }
            let condition = u8::from(
                !overflows
                    && (left.bits != 0
                        || right.bits != 0
                        || left.condition > 0
                        || right.condition > 0),
            );
            // Ordering against zero can see the sign of the address.
            // Only `==` / `!=` stay the same branch after the spill moves.
            // A comparison of statuses stays invariant when each status is.
            let invariant = condition > 0
                && if left.bits != 0 || right.bits != 0 {
                    comparison_with_null(lhs, rhs, &left, &right, depths, llbc)
                        && binop_is_equality(op)
                } else {
                    (left.condition == 0 || left.invariant)
                        && (right.condition == 0 || right.invariant)
                };
            AddressValue {
                bits: 0,
                condition,
                overflows,
                invariant,
            }
        }
        Rvalue::BinaryOp(_, lhs, rhs) => {
            let left = operand_address(lhs, depths, llbc);
            let right = operand_address(rhs, depths, llbc);
            // `p == null` is 0 or 1 on either address. Adding it does
            // not rebuild the spill address. `p < 0` can, so that sum
            // stays tainted.
            let relocates = (left.condition > 0 && !left.invariant)
                || (right.condition > 0 && !right.invariant);
            AddressValue {
                bits: left.bits | right.bits | u64::from(relocates),
                condition: 0,
                overflows: left.overflows || right.overflows,
                invariant: false,
            }
        }
        Rvalue::Aggregate(kind, ops) => {
            let mut bits = 0;
            let mut condition: u8 = 0;
            let mut overflows = false;
            let mut saw_condition = false;
            let mut invariant = true;
            for op in ops {
                let value = operand_address(op, depths, llbc);
                bits |= value.bits;
                condition = condition
                    .saturating_add(value.condition)
                    .min(SPILL_CONDITION_MANY);
                overflows |= value.overflows;
                if value.condition > 0 {
                    saw_condition = true;
                    invariant &= value.invariant;
                }
            }
            // Two union operands that name different places, or a union
            // operand whose fields name a place, have no single referent
            // (`fold_operand_referents`).
            if aggregate_kind_is_union(kind, llbc)
                && matches!(
                    fold_operand_referents(ops, depths, llbc),
                    FoldedReferent::Overflow
                )
            {
                overflows = true;
            }
            AddressValue {
                bits,
                condition,
                overflows,
                invariant: saw_condition && invariant && !overflows,
            }
        }
        Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
            ref_address(place, depths, llbc)
        }
        Rvalue::Repeat {
            operand: op, count, ..
        } => {
            let mut value = operand_address(op, depths, llbc);
            // `[q; N]` copies `q`. A count this walk can name stores
            // `q`'s referent on each element (`repeat_slots`). An
            // unknown count would drop that name.
            let named = repeat_element_count(llbc, count).is_some();
            let hidden = operand_referent(op, depths, llbc).is_some()
                || slots_have_referent(&operand_nested_slots(op, depths, llbc));
            if hidden && !named {
                value.overflows = true;
            }
            value
        }
        Rvalue::ShallowInitBox(op, _) => operand_address(op, depths, llbc),
        Rvalue::Discriminant(place) => {
            let value = place_address(place, depths, llbc);
            // `((p as usize >> k) & 3) as u8` is a four-variant tag. Its
            // discriminant reads those address bits back. A comparison
            // stored in the place is still one bit.
            let status = value.bits == 0;
            AddressValue {
                bits: 0,
                condition: if status { value.condition } else { 0 },
                overflows: value.overflows || value.bits != 0,
                invariant: status && value.invariant,
            }
        }
        Rvalue::Len(place) => len_address(place, depths, llbc),
        Rvalue::NullaryOp(_, _) => AddressValue {
            bits: 0,
            condition: 0,
            overflows: false,
            invariant: false,
        },
        Rvalue::Unknown => AddressValue {
            bits: 0,
            condition: 0,
            overflows: true,
            invariant: false,
        },
    }
}

/// `SetDiscriminant` writes a variant index. `Nop` has no operands.
/// The typed kind of `SetDiscriminant` is an error because its payload
/// is not a unit; the raw key is what names it. The place still
/// selects where that index is written. `CopyNonOverlapping` and any
/// other key can copy the address.
pub(in crate::front::mir) fn statement_cannot_carry_address(
    kind: &serde_json::Value,
    depths: &[LocalAddress],
    llbc: &Llbc,
) -> bool {
    if kind.as_str() == Some("Nop") {
        return true;
    }
    let Some(obj) = kind.as_object() else {
        return false;
    };
    if obj.len() != 1 {
        return false;
    }
    match obj.keys().next().map(String::as_str) {
        Some("Nop") => true,
        Some("SetDiscriminant") => {
            set_discriminant_place_is_independent(obj.get("SetDiscriminant"), depths, llbc)
        }
        _ => false,
    }
}

/// The variant index is not the address. The place must not be chosen
/// by it. A local, a global, and `*p` on the spill pointer are fixed.
/// A pointer computed from the address, an index that carries it, or a
/// place this walk cannot name is not.
pub(in crate::front::mir) fn set_discriminant_place_is_independent(
    payload: Option<&serde_json::Value>,
    depths: &[LocalAddress],
    llbc: &Llbc,
) -> bool {
    let Some(place_json) = payload
        .and_then(serde_json::Value::as_array)
        .and_then(|items| items.first())
    else {
        return false;
    };
    let Ok(place) = serde_json::from_value::<Place>(place_json.clone()) else {
        return false;
    };
    if matches!(place.kind, PlaceKind::Unknown)
        || store_through_derived_pointer(&place, depths, llbc)
    {
        return false;
    }
    let index = place_index_address(&place, depths, llbc);
    index.bits == 0 && index.condition == 0 && !index.overflows
}

/// `&*p` keeps depth 0 when `p` holds the address. `&place` is one
/// dereference above every depth `place` can hold.
pub(in crate::front::mir) fn ref_address(
    place: &Place,
    depths: &[LocalAddress],
    llbc: &Llbc,
) -> AddressValue {
    let mut bits = 0;
    if let PlaceKind::Projection(base, elem) = &place.kind
        && projection_is_deref(elem)
        && place_address(base, depths, llbc).bits & 1 != 0
    {
        bits |= 1;
    }
    let value = place_address(place, depths, llbc);
    let (lifted, overflows) = lift_address_bits(value.bits);
    AddressValue {
        bits: bits | lifted,
        condition: value.condition,
        overflows: overflows || value.overflows,
        invariant: value.invariant,
    }
}

pub(in crate::front::mir) fn lift_address_bits(bits: u64) -> (u64, bool) {
    let overflows = bits & (1 << SPILL_REF_DEPTH_LIMIT) != 0;
    let kept = bits & !(1 << SPILL_REF_DEPTH_LIMIT);
    (kept << 1, overflows)
}

pub(in crate::front::mir) fn binop_is_comparison(op: &serde_json::Value) -> bool {
    matches!(
        binop_label(op).ok().as_deref(),
        Some("eq" | "ne" | "lt" | "le" | "gt" | "ge")
    )
}

/// `==` and `!=` with zero do not read the address bits. Ordering does.
pub(in crate::front::mir) fn binop_is_equality(op: &serde_json::Value) -> bool {
    matches!(binop_label(op).ok().as_deref(), Some("eq" | "ne"))
}

/// One side is still the spill pointer. The other is a constant zero.
/// A copy, `&*p`, and a cast whose destination holds every address bit
/// keep that pointer. `(p as usize) & MASK` and `p as usize as u8` do
/// not: comparing either with zero reads the address bits.
/// `const_expr_literal` resolves a `Deduplicated` body. An unparsed
/// constant is not zero, and neither is a second pointer operand.
pub(in crate::front::mir) fn comparison_with_null(
    lhs: &Operand,
    rhs: &Operand,
    left: &AddressValue,
    right: &AddressValue,
    depths: &[LocalAddress],
    llbc: &Llbc,
) -> bool {
    let left_is_pointer = operand_is_direct_pointer(lhs, depths, llbc) && left.condition == 0;
    let right_is_pointer = operand_is_direct_pointer(rhs, depths, llbc) && right.condition == 0;
    match (left_is_pointer, right_is_pointer) {
        (true, false) => {
            right.bits == 0 && right.condition == 0 && const_operand_is_zero(rhs, llbc)
        }
        (false, true) => left.bits == 0 && left.condition == 0 && const_operand_is_zero(lhs, llbc),
        _ => false,
    }
}

pub(in crate::front::mir) fn const_operand_is_zero(op: &Operand, llbc: &Llbc) -> bool {
    let Operand::Const(value) = op else {
        return false;
    };
    llbc.const_expr_literal(value)
        .is_some_and(|literal| scalar_literal_is_zero(&literal))
}

pub(in crate::front::mir) fn scalar_literal_is_zero(literal: &serde_json::Value) -> bool {
    let Some(scalar) = literal.get("Scalar").and_then(serde_json::Value::as_object) else {
        return false;
    };
    scalar.values().any(|payload| {
        payload
            .as_array()
            .and_then(|items| items.get(1))
            .is_some_and(json_number_is_zero)
    })
}

pub(in crate::front::mir) fn json_number_is_zero(value: &serde_json::Value) -> bool {
    if value.as_i64() == Some(0) || value.as_u64() == Some(0) {
        return true;
    }
    value.as_str().and_then(|text| text.parse::<i128>().ok()) == Some(0)
}

pub(in crate::front::mir) fn operand_address(
    op: &Operand,
    depths: &[LocalAddress],
    llbc: &Llbc,
) -> AddressValue {
    match op {
        Operand::Copy(place) | Operand::Move(place) => place_address(place, depths, llbc),
        Operand::Const(_) => AddressValue {
            bits: 0,
            condition: 0,
            overflows: false,
            invariant: false,
        },
    }
}

pub(in crate::front::mir) fn operand_nested_slots(
    op: &Operand,
    depths: &[LocalAddress],
    llbc: &Llbc,
) -> Vec<FieldSlot> {
    let place = match op {
        Operand::Copy(place) | Operand::Move(place) => place,
        Operand::Const(_) => return Vec::new(),
    };
    nested_slots_of_place(place, depths, llbc).unwrap_or_default()
}

pub(in crate::front::mir) fn nested_slots_of_place(
    place: &Place,
    depths: &[LocalAddress],
    llbc: &Llbc,
) -> Option<Vec<FieldSlot>> {
    let (root, path) = constant_field_path(place, llbc)?;
    if path.is_empty() {
        let local = depths
            .iter()
            .find(|slot| slot.local == root && slot.split)?;
        return Some(local.slots.clone());
    }
    Some(lookup_field_path(depths, root, &path)?.slots)
}

/// `Local` plus `Field` or a constant `Index`. A dynamic index and
/// `Deref` are not a stable leaf. The path is root to leaf. An empty
/// path is the local.
pub(in crate::front::mir) fn constant_field_path(
    place: &Place,
    llbc: &Llbc,
) -> Option<(u64, Vec<usize>)> {
    fn walk(place: &Place, path: &mut Vec<usize>, llbc: &Llbc) -> Option<u64> {
        match &place.kind {
            PlaceKind::Local(id) => Some(*id),
            PlaceKind::Projection(base, elem) => {
                let index = projection_slot_index(elem, llbc)?;
                let root = walk(base, path, llbc)?;
                path.push(index);
                Some(root)
            }
            _ => None,
        }
    }
    let mut path = Vec::new();
    let root = walk(place, &mut path, llbc)?;
    Some((root, path))
}

pub(in crate::front::mir) fn lookup_field_path(
    depths: &[LocalAddress],
    root: u64,
    path: &[usize],
) -> Option<FieldSlot> {
    let local = depths
        .iter()
        .find(|slot| slot.local == root && slot.split)?;
    let mut indexes = path.iter();
    let first = indexes.next()?;
    let mut current = local.slots.iter().find(|slot| slot.index == *first)?;
    for index in indexes {
        current = current.slots.iter().find(|slot| slot.index == *index)?;
    }
    Some(current.clone())
}

pub(in crate::front::mir) fn nested_field_address(
    place: &Place,
    depths: &[LocalAddress],
    llbc: &Llbc,
) -> Option<FieldSlot> {
    let (root, path) = constant_field_path(place, llbc)?;
    if path.is_empty() {
        return None;
    }
    lookup_field_path(depths, root, &path)
}

/// A `Field` or a constant `Index` selects one aggregate operand.
/// The index is a `usize` literal (`const_expr_literal`) or the bare
/// number the fixtures spell.
pub(in crate::front::mir) fn projection_slot_index(
    elem: &ProjectionElem,
    llbc: &Llbc,
) -> Option<usize> {
    let ProjectionElem::Tagged(value) = elem else {
        return None;
    };
    let obj = value.as_object()?;
    if let Some(field) = obj.get("Field") {
        if let Some(index) = field.as_u64() {
            return Some(index as usize);
        }
        return field
            .as_array()?
            .last()?
            .as_u64()
            .map(|index| index as usize);
    }
    let index = obj.get("Index")?;
    if index.get("from_end").and_then(serde_json::Value::as_bool) == Some(true) {
        return None;
    }
    let offset = index.get("offset")?;
    let Operand::Const(expr) = serde_json::from_value::<Operand>(offset.clone()).ok()? else {
        return None;
    };
    const_operand_index(llbc, &expr).map(|index| index as usize)
}

/// `{"Const": 1}` in a fixture, or a `ConstantExpr` integer literal.
pub(in crate::front::mir) fn const_operand_index(
    llbc: &Llbc,
    expr: &serde_json::Value,
) -> Option<u64> {
    if let Some(index) = expr.as_u64() {
        return Some(index);
    }
    let literal = llbc.const_expr_literal(expr)?;
    let scalar = literal.get("Scalar")?;
    let pair = scalar
        .get("Unsigned")
        .or_else(|| scalar.get("Signed"))?
        .as_array()?;
    let value: i128 = pair.get(1)?.as_str()?.parse().ok()?;
    u64::try_from(value).ok()
}

/// Bit 0 is the address. A dereference shifts the set down, so depth 0
/// becomes the pointee and depth `n` reloads depth `n - 1`. An `Index`
/// offset is part of the value: its address bits and its comparison
/// join the element's.
pub(in crate::front::mir) fn place_address(
    place: &Place,
    depths: &[LocalAddress],
    llbc: &Llbc,
) -> AddressValue {
    match &place.kind {
        PlaceKind::Local(id) => AddressValue {
            bits: depth_bits(depths, *id),
            condition: local_condition(depths, *id),
            overflows: false,
            invariant: local_invariant(depths, *id),
        },
        PlaceKind::Projection(base, elem) if projection_is_deref(elem) => {
            // `q = &p` names `p`. `q = &pair.0` names that field. `*q`
            // is that place's current value, so a store through `q` is
            // visible here. A pointer computed from the address has no
            // referent.
            if let Some(referent) = reference_referent(base, depths, llbc) {
                return referent_value(depths, &referent);
            }
            let inner = place_address(base, depths, llbc);
            // `*p` loads the pointee. `*q` loads a value chosen by the
            // address when `q` was computed from it. Shifting bit 0 off
            // would report that load as clean.
            let derived = !local_is_direct_pointer(base, depths, llbc) && inner.bits & 1 != 0;
            AddressValue {
                bits: inner.bits >> 1,
                condition: inner.condition,
                overflows: inner.overflows || derived,
                invariant: inner.invariant,
            }
        }
        PlaceKind::Projection(base, elem) => {
            if let Some(field) = nested_field_address(place, depths, llbc) {
                let index = projection_index_address(elem, depths, llbc);
                return AddressValue {
                    bits: field.bits | index.bits,
                    condition: field.condition.max(index.condition),
                    overflows: index.overflows,
                    invariant: merged_invariant(
                        field.condition,
                        field.invariant,
                        index.condition,
                        index.invariant,
                    ),
                };
            }
            let inner = place_address(base, depths, llbc);
            let index = projection_index_address(elem, depths, llbc);
            AddressValue {
                bits: inner.bits | index.bits,
                condition: inner.condition.max(index.condition),
                overflows: inner.overflows || index.overflows,
                invariant: merged_invariant(
                    inner.condition,
                    inner.invariant,
                    index.condition,
                    index.invariant,
                ),
            }
        }
        PlaceKind::Global { .. } => AddressValue {
            bits: 0,
            condition: 0,
            overflows: false,
            invariant: false,
        },
        PlaceKind::Unknown => AddressValue {
            bits: 0,
            condition: 0,
            overflows: true,
            invariant: false,
        },
    }
}

/// `Index { offset, from_end }` reads `offset`. `Offset { bytes, .. }`
/// reads `bytes` the same way. A comparison used as that operand stays
/// a condition on the element. An operand that does not decode is the
/// address.
pub(in crate::front::mir) fn projection_index_address(
    elem: &ProjectionElem,
    depths: &[LocalAddress],
    llbc: &Llbc,
) -> AddressValue {
    let ProjectionElem::Tagged(v) = elem else {
        return AddressValue {
            bits: 0,
            condition: 0,
            overflows: false,
            invariant: false,
        };
    };
    let Some(obj) = v.as_object() else {
        return AddressValue {
            bits: 0,
            condition: 0,
            overflows: false,
            invariant: false,
        };
    };
    let operand = if let Some(index) = obj.get("Index") {
        index.get("offset")
    } else if let Some(offset) = obj.get("Offset") {
        offset.get("bytes")
    } else {
        return AddressValue {
            bits: 0,
            condition: 0,
            overflows: false,
            invariant: false,
        };
    };
    let Some(offset) = operand else {
        return AddressValue {
            bits: 1,
            condition: 0,
            overflows: true,
            invariant: false,
        };
    };
    match serde_json::from_value::<Operand>(offset.clone()) {
        Ok(op) => operand_address(&op, depths, llbc),
        Err(_) => AddressValue {
            bits: 1,
            condition: 0,
            overflows: true,
            invariant: false,
        },
    }
}

/// Every `Index` offset on `place`, ignoring the value stored there.
pub(in crate::front::mir) fn place_index_address(
    place: &Place,
    depths: &[LocalAddress],
    llbc: &Llbc,
) -> AddressValue {
    match &place.kind {
        PlaceKind::Projection(base, elem) => {
            let inner = place_index_address(base, depths, llbc);
            let index = projection_index_address(elem, depths, llbc);
            AddressValue {
                bits: inner.bits | index.bits,
                condition: inner.condition.max(index.condition),
                overflows: inner.overflows || index.overflows,
                invariant: merged_invariant(
                    inner.condition,
                    inner.invariant,
                    index.condition,
                    index.invariant,
                ),
            }
        }
        _ => AddressValue {
            bits: 0,
            condition: 0,
            overflows: false,
            invariant: false,
        },
    }
}

/// An `Index` whose offset is not a constant can select a different
/// slot each time the store runs.
pub(in crate::front::mir) fn place_index_is_dynamic(place: &Place) -> bool {
    match &place.kind {
        PlaceKind::Projection(base, elem) => {
            index_offset_is_dynamic(elem) || place_index_is_dynamic(base)
        }
        _ => false,
    }
}

pub(in crate::front::mir) fn index_offset_is_dynamic(elem: &ProjectionElem) -> bool {
    let ProjectionElem::Tagged(value) = elem else {
        return false;
    };
    let Some(index) = value.as_object().and_then(|obj| obj.get("Index")) else {
        return false;
    };
    let Some(offset) = index.get("offset") else {
        return true;
    };
    !matches!(
        serde_json::from_value::<Operand>(offset.clone()),
        Ok(Operand::Const(_))
    )
}

/// Distinct field and constant-index stores. A repeated walk of the
/// same projection does not count twice.
pub(in crate::front::mir) fn note_projected_condition(
    notes: &mut Vec<(u64, String)>,
    local: u64,
    key: String,
) -> u8 {
    if !notes
        .iter()
        .any(|(seen, seen_key)| *seen == local && seen_key == &key)
    {
        notes.push((local, key));
    }
    notes
        .iter()
        .filter(|(seen, _)| *seen == local)
        .count()
        .min(usize::from(SPILL_CONDITION_MANY)) as u8
}

pub(in crate::front::mir) fn projection_key(place: &Place) -> String {
    match &place.kind {
        PlaceKind::Projection(base, elem) => {
            let here = match elem {
                ProjectionElem::Atom(label) => label.clone(),
                ProjectionElem::Tagged(value) => value.to_string(),
            };
            format!("{}/{}", projection_key(base), here)
        }
        PlaceKind::Local(id) => id.to_string(),
        PlaceKind::Global { id, .. } => format!("g{id}"),
        PlaceKind::Unknown => "unknown".to_string(),
    }
}

/// The local under `place`, stopping at a dereference. `*p` has no
/// local to update: the store writes the pointee.
pub(in crate::front::mir) fn spill_place_root_local(place: &Place) -> Option<u64> {
    match &place.kind {
        PlaceKind::Local(id) => Some(*id),
        PlaceKind::Projection(base, elem) if !projection_is_deref(elem) => {
            spill_place_root_local(base)
        }
        _ => None,
    }
}

pub(in crate::front::mir) fn projection_is_deref(elem: &ProjectionElem) -> bool {
    match elem {
        ProjectionElem::Atom(label) => label == "Deref",
        ProjectionElem::Tagged(value) => {
            value.as_str() == Some("Deref")
                || value
                    .as_object()
                    .is_some_and(|obj| obj.contains_key("Deref"))
        }
    }
}

/// `output`, or the `Ok` payload of a `Result<T, PyError>`, is a raw
/// scalar address. Any other `Result` stays the ADT
/// [`dont_look_inside_return_token`] leaves whole.
pub(in crate::front::mir) fn output_is_raw_scalar_address(
    output: &TyRef,
    llbc: &Llbc,
    spec: crate::ErrorCarrierSpec<'_>,
) -> bool {
    if raw_scalar_address_value_type(output, llbc).is_some() {
        return true;
    }
    if let Some(ok) = crate::front::result_exc::result_exc_projected_ok(output, llbc, spec) {
        return raw_scalar_address_value_type(&ok, llbc).is_some();
    }
    false
}

/// `output`, or the `Ok` payload of a `Result<T, PyError>`, is a raw
/// address word: a primitive scalar pointer, or a declared-Raw ADT
/// pointer (`raw_ptr_node_is_declared_raw` / `declared_raw_adt_node`).
/// Ordinary looked-inside functions skip the `i64` FUNC.RESULT stamp
/// for these.
pub(in crate::front::mir) fn output_is_raw_address_word(
    output: &TyRef,
    llbc: &Llbc,
    spec: crate::ErrorCarrierSpec<'_>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) -> bool {
    if output_is_raw_scalar_address(output, llbc, spec) {
        return true;
    }
    let payload = crate::front::result_exc::result_exc_projected_ok(output, llbc, spec);
    let kind_src = payload.as_ref().unwrap_or(output);
    ty_is_raw_address(kind_src, llbc, gc_struct_ids, raw_alloc_flavor_structs)
}

/// `output`, or the `Ok` payload of a `Result<T, PyError>`, is a
/// `(ptr, len)` pair slice (`&[i64]`, `&mut [PyObjectRef]`, …). The
/// residual token is the pointer word (`u64`); a looked-inside body
/// that folds to a GcArray (`IntArray::as_slice` / `ll_items`) answers
/// `ref` on the CFG instead.
pub(in crate::front::mir) fn output_is_pair_slice(
    output: &TyRef,
    llbc: &Llbc,
    spec: crate::ErrorCarrierSpec<'_>,
) -> bool {
    let ty = if crate::front::result_exc::tyref_is_result_of_carrier(output, llbc, spec) {
        crate::front::result_exc::tyref_result_ok(output, llbc)
    } else {
        None
    };
    let ty = ty.as_ref().unwrap_or(output);
    tyref_pair_slice_item_kind(ty, llbc).is_some_and(|kind| PAIR_SLICE_ITEM_KINDS.contains(&kind))
}

/// `ty` itself is a Charon primitive scalar, not a pointer to one.
pub(in crate::front::mir) fn tyref_is_primitive_scalar(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_node(ty, llbc)
        .and_then(|node| strip_ty_indirections(node, llbc))
        .is_some_and(|node| json_ty_is_copy_scalar(node, llbc))
}

pub(in crate::front::mir) fn borrowed_place_referent(rvalue: &Rvalue) -> Option<Place> {
    let place = match rvalue {
        Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => place,
        _ => return None,
    };
    Some(place.clone())
}

/// Charon's `Place` carries a `TyRef`, which is not `Clone` (see
/// [`clone_tyref`]); this is the same by-hand deep copy for a whole place.
pub(in crate::front::mir) fn clone_place(p: &Place) -> Place {
    Place {
        kind: match &p.kind {
            PlaceKind::Local(i) => PlaceKind::Local(*i),
            PlaceKind::Projection(inner, elem) => {
                PlaceKind::Projection(Box::new(clone_place(inner)), clone_projection_elem(elem))
            }
            PlaceKind::Global { generics, id } => PlaceKind::Global {
                generics: generics.clone(),
                id: *id,
            },
            PlaceKind::Unknown => PlaceKind::Unknown,
        },
        ty: clone_tyref(&p.ty),
    }
}

pub(in crate::front::mir) fn clone_projection_elem(e: &ProjectionElem) -> ProjectionElem {
    match e {
        ProjectionElem::Atom(s) => ProjectionElem::Atom(s.clone()),
        ProjectionElem::Tagged(v) => ProjectionElem::Tagged(v.clone()),
    }
}

/// Same borrowed place, ignoring the place's type. A `Use` copy is a
/// different local even when it aliases the word. An unresolved borrow
/// does not alias another unresolved borrow.
pub(in crate::front::mir) fn raw_scalar_groups_share(
    group: &RawScalarAddressGroup,
    place: Option<&Place>,
    item_ty: &ValueType,
    itemsize: usize,
    is_item_signed: bool,
) -> bool {
    let (Some(group_place), Some(place)) = (group.place.as_ref(), place) else {
        return false;
    };
    places_alias(group_place, place)
        && group.item_ty == *item_ty
        && group.itemsize == itemsize
        && group.is_item_signed == is_item_signed
}

pub(in crate::front::mir) fn merge_address_source(
    found: Option<SpillAddressSource>,
    next: SpillAddressSource,
) -> Option<SpillAddressSource> {
    match (found, next) {
        (None, next) => Some(next),
        (Some(SpillAddressSource::Constant), SpillAddressSource::Constant) => {
            Some(SpillAddressSource::Constant)
        }
        (Some(SpillAddressSource::Place(prev)), SpillAddressSource::Place(next)) => {
            if places_alias(&prev, &next) {
                Some(SpillAddressSource::Place(prev))
            } else {
                Some(SpillAddressSource::Unknown)
            }
        }
        _ => Some(SpillAddressSource::Unknown),
    }
}

/// `place` is one spilled place, or a projection of one. A group with
/// no place covers every pointer: its referent was not a single borrow.
pub(in crate::front::mir) fn spill_place_aliases(
    place: &Place,
    groups: &[RawScalarAddressGroup],
) -> bool {
    let mut exact = false;
    let mut covered = false;
    for group in groups {
        let Some(group_place) = group.place.as_ref() else {
            covered = true;
            continue;
        };
        if places_alias(group_place, place) {
            exact = true;
        } else if place_extends(group_place, place) || place_extends(place, group_place) {
            covered = true;
        }
    }
    exact || covered
}

pub(in crate::front::mir) fn places_alias(a: &Place, b: &Place) -> bool {
    match (&a.kind, &b.kind) {
        (PlaceKind::Local(left), PlaceKind::Local(right)) => left == right,
        (
            PlaceKind::Projection(left_inner, left_elem),
            PlaceKind::Projection(right_inner, right_elem),
        ) => places_alias(left_inner, right_inner) && projection_elems_alias(left_elem, right_elem),
        (PlaceKind::Global { id: left, .. }, PlaceKind::Global { id: right, .. }) => left == right,
        _ => false,
    }
}

/// A store through `local` has no single place to go to.
pub(in crate::front::mir) fn merged_borrow_error(mir_bb: usize, local: usize) -> LowerError {
    LowerError::Unsupported(format!(
        "bb{mir_bb}: GC reference argument local {local} merges borrows of different places"
    ))
}

/// `inner` is `outer` plus at least one field or index.
/// `place_extends` of `pair` and `pair.word` is true. Those pointers
/// have different widths, so they do not share a spill address.
pub(in crate::front::mir) fn place_extends(outer: &Place, inner: &Place) -> bool {
    match &inner.kind {
        PlaceKind::Projection(base, _) => places_alias(outer, base) || place_extends(outer, base),
        _ => false,
    }
}

pub(in crate::front::mir) fn projection_elems_alias(
    a: &ProjectionElem,
    b: &ProjectionElem,
) -> bool {
    match (a, b) {
        (ProjectionElem::Atom(left), ProjectionElem::Atom(right)) => left == right,
        (ProjectionElem::Tagged(left), ProjectionElem::Tagged(right)) => left == right,
        _ => false,
    }
}

pub(in crate::front::mir) fn clone_tyref(ty: &TyRef) -> TyRef {
    match ty {
        TyRef::Dedup { id } => TyRef::Dedup { id: *id },
        TyRef::Inline { value: (id, v) } => TyRef::Inline {
            value: (*id, v.clone()),
        },
        TyRef::Other(v) => TyRef::Other((v.clone()).into()),
    }
}

#[cfg(test)]
mod tests;
